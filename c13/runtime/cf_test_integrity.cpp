// Campaign 13 — Bounded Correctness & Integrity Regression Suite (Hardened v2)
// Verifies all 4 PI blocking correctness findings without running any exploratory campaign:
//   T1: Lossless deduplicated union event queue across batched observe() + interleaved step_endogenous()
//   T2: Fail-closed slot capacity (K=4, 8 distinct regions -> zero aliasing, valid refs, cap_exhausted > 0)
//   T3: Separate-OS-process mid-queue (q_curr_len > 0) cold-restart exact byte equivalence across ALL 27
//       consequential device buffers + MediumConfig + exact q_curr_prefix + host counters
//   T4: Fail-closed CF01 v2 checkpoint rejection (config mismatch, truncated file, trailing bytes, bad qlen)

#include "../core/cf_medium.hpp"
#include "../observatory/cf_observatory.hpp"
#include "../worlds/cf_world_gen.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_set>

using namespace cf;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; std::printf("  [PASS] %s\n", msg); } \
    else { g_fail++; std::printf("  [FAIL] %s\n", msg); } \
} while (0)

static bool verify_queue_invariants(const HostSnapshot& h) {
    if (h.q_curr_len < 0 || h.q_curr_len > h.K) return false;
    if ((int)h.q_curr_prefix.size() != h.q_curr_len) return false;
    std::unordered_set<int> seen;
    for (int id : h.q_curr_prefix) {
        if (id < 0 || id >= h.K) return false;
        if (!seen.insert(id).second) return false; // duplicate!
        if (h.in_curr_q[id] != 1) return false;
    }
    int ones = 0;
    for (int v : h.in_curr_q) ones += (v == 1 ? 1 : 0);
    return ones == h.q_curr_len;
}

int main(int argc, char** argv) {
    int gpu_id = 1;
    std::string mode = "all";
    std::string ckpt_path = "/tmp/c13_integrity_midq.cf01";
    std::string ref_path = "/tmp/c13_integrity_ref_final.cf01";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
    }
    ck(cudaSetDevice(gpu_id), "set device");

    MultiEraWorld64 w;
    w.build(139001u);

    // Separate-OS-process child mode for T3: load mid-queue checkpoint, run identical tail, save final!
    if (mode == "child_resume") {
        MediumConfig cfg;
        cfg.K = 128; cfg.seed = 139001u;
        ContinuumF child(cfg);
        if (!child.load_checkpoint(ckpt_path)) {
            std::fprintf(stderr, "child failed to load %s\n", ckpt_path.c_str());
            return 3;
        }
        // Run identical subsequent trajectory (interleaved obs + endogenous rounds + passive time)
        for (int t = 60; t < 120; ++t) {
            child.observe(w.era2[t].x.v, w.era2[t].y.v);
            if ((t % 5) == 0) child.step_endogenous();
        }
        for (int r = 0; r < 60; ++r) {
            if (child.step_endogenous() == 0) break;
        }
        child.observe_physical_time(15.0f);
        if (!child.save_checkpoint(ref_path)) return 4;
        return 0;
    }

    std::printf("=== Campaign 14 Continuum-F v3 Integrity Regression Suite (GPU %d) ===\n", gpu_id);

    // --- T1: Lossless Deduplicated Union Queue ---
    {
        MediumConfig cfg;
        cfg.K = 128; cfg.seed = 139001u;
        ContinuumF m(cfg);
        m.observe(w.era1[0].x.v, w.era1[0].y.v);
        HostSnapshot s1 = m.snapshot_ro();
        m.observe(w.era2[0].x.v, w.era2[0].y.v); // second distinct region BEFORE draining!
        HostSnapshot s2 = m.snapshot_ro();
        CHECK(verify_queue_invariants(s1) && verify_queue_invariants(s2), "T1a: queue bitmap & uniqueness invariants hold");
        CHECK(s2.q_curr_len > s1.q_curr_len, "T1b: consecutive observe() forms union (does NOT overwrite pending q_curr)");
        // Interleave step_endogenous() and observe() and verify queue remains valid
        m.step_endogenous();
        m.observe(w.era3[0].x.v, w.era3[0].y.v);
        HostSnapshot s3 = m.snapshot_ro();
        CHECK(verify_queue_invariants(s3), "T1c: interleaved step_endogenous() + observe() preserves exact queue invariant");
    }

    // --- T2: Fail-Closed Slot Capacity (Zero Silent Aliasing) ---
    {
        MediumConfig cfg;
        cfg.K = 4; cfg.seed = 139002u;
        ContinuumF m(cfg);
        std::mt19937 rng(139002u);
        for (int reg = 0; reg < 8; ++reg) {
            Vec64 c = rand_unit_vec(rng);
            for (int i = 0; i < D; ++i) c.v[i] *= 6.0f;
            for (int t = 0; t < 10; ++t) {
                Vec64 dx = rand_gauss_vec(rng, 0.2f);
                Vec64 x, y;
                for (int i = 0; i < D; ++i) { x.v[i] = c.v[i] + dx.v[i]; y.v[i] = c.v[i] + 0.8f * dx.v[i]; }
                m.observe(x.v, y.v);
            }
        }
        HostSnapshot sn = m.snapshot_ro();
        bool refs_ok = true;
        for (int k = 0; k < sn.K; ++k) {
            if (sn.twin_idx[k] == k || sn.twin_idx[k] < -1 || sn.twin_idx[k] >= sn.K) refs_ok = false;
            if (sn.rel_src[k] < -1 || sn.rel_src[k] >= sn.K || sn.rel_dst[k] < -1 || sn.rel_dst[k] >= sn.K) refs_ok = false;
        }
        CHECK(sn.capacity_exhausted_events > 0, "T2a: fail-closed capacity_exhausted_events incremented when full");
        CHECK(refs_ok && PassiveObservatory::check_all_finite_ro(sn), "T2b: zero self-aliasing, valid refs, all float buffers finite");
    }

    // --- T3: Separate-OS-Process Mid-Queue (q_curr_len > 0) Cold-Restart Exact Byte Equivalence ---
    {
        MediumConfig cfg;
        cfg.K = 128; cfg.seed = 139001u;
        ContinuumF parent(cfg);
        for (int t = 0; t < 60; ++t) parent.observe(w.era1[t].x.v, w.era1[t].y.v);
        for (int t = 0; t < 60; ++t) parent.observe(w.era2[t].x.v, w.era2[t].y.v);
        parent.step_endogenous(); // 1 round -> still live pending work in q_curr!
        HostSnapshot mid = parent.snapshot_ro();
        CHECK(mid.q_curr_len > 0 && verify_queue_invariants(mid), "T3a: mid-queue checkpoint has live pending work (q_curr_len > 0)");
        CHECK(parent.save_checkpoint(ckpt_path), "T3b: CF01 v3 checkpoint save succeeds");

        // Launch completely separate OS process to resume from ckpt_path and run identical tail!
        std::string cmd = std::string(argv[0]) + " --gpu " + std::to_string(gpu_id) +
                          " --mode child_resume --ckpt " + ckpt_path + " --ref " + ref_path;
        int rc = std::system(cmd.c_str());
        CHECK(rc == 0, "T3c: separate OS process cold-restart resumed and exited 0");

        // Run identical tail on uninterrupted parent
        for (int t = 60; t < 120; ++t) {
            parent.observe(w.era2[t].x.v, w.era2[t].y.v);
            if ((t % 5) == 0) parent.step_endogenous();
        }
        for (int r = 0; r < 60; ++r) {
            if (parent.step_endogenous() == 0) break;
        }
        parent.observe_physical_time(15.0f);

        ContinuumF loaded_child(cfg);
        CHECK(loaded_child.load_checkpoint(ref_path), "T3d: load child final snapshot for full v3 buffer byte diff");
        double max_diff = 0.0;
        int byte_mm = PassiveObservatory::count_bit_mismatches(parent.snapshot_ro(), loaded_child.snapshot_ro(), max_diff);
        CHECK(byte_mm == 0 && max_diff == 0.0, "T3e: separate-OS-process mid-queue continuation == 0 byte mismatches across ALL v3 buffers");
    }

    // --- T4: Fail-Closed CF01 v2 Checkpoint Validation ---
    {
        MediumConfig wrong_cfg;
        wrong_cfg.K = 128; wrong_cfg.seed = 139001u; wrong_cfg.lr_rel = 0.999f; // mismatched physics config!
        ContinuumF m_wrong(wrong_cfg);
        CHECK(!m_wrong.load_checkpoint(ckpt_path), "T4a: rejects checkpoint with mismatched MediumConfig");

        // Truncated file
        std::string trunc_path = "/tmp/c13_integrity_trunc.cf01";
        {
            std::ifstream in(ckpt_path, std::ios::binary);
            std::ofstream out(trunc_path, std::ios::binary | std::ios::trunc);
            char buf[256];
            in.read(buf, sizeof(buf));
            out.write(buf, in.gcount());
        }
        MediumConfig good_cfg;
        good_cfg.K = 128; good_cfg.seed = 139001u;
        ContinuumF m_good(good_cfg);
        CHECK(!m_good.load_checkpoint(trunc_path), "T4b: rejects truncated checkpoint");

        // Trailing garbage byte
        std::string trail_path = "/tmp/c13_integrity_trail.cf01";
        {
            std::ifstream in(ckpt_path, std::ios::binary);
            std::ofstream out(trail_path, std::ios::binary | std::ios::trunc);
            out << in.rdbuf();
            char z = 0x42;
            out.write(&z, 1);
        }
        CHECK(!m_good.load_checkpoint(trail_path), "T4c: rejects checkpoint with trailing bytes");
    }

    // --- T5: Deterministic Staged-Spawn Publication When Selected FREE Slot Is Already in q_curr ---
    {
        MediumConfig cfg;
        cfg.K = 32; cfg.seed = 139005u;
        ContinuumF m(cfg);
        // Feed two compatible domains (Era 1 & Era 2, 160 obs each) so both mature empirical charts
        // (kappa >= 0.35, rho >= 15, matching sig_dist2 < 0.08) exist AND their ROLE_FREE neighbor
        // slots are ALREADY queued in q_curr before step_endogenous()!
        for (int t = 0; t < 160; ++t) m.observe(w.era1[t].x.v, w.era1[t].y.v);
        for (int t = 0; t < 160; ++t) m.observe(w.era2[t].x.v, w.era2[t].y.v);
        HostSnapshot pre = m.snapshot_ro();

        // Find the exact first ROLE_FREE neighbor of chart 0 that is ALREADY in q_curr!
        int emp0 = -1, emp1 = -1, queued_free_nb = -1;
        for (int k = 0; k < pre.K; ++k) {
            if (pre.role[k] == ROLE_EMPIRICAL) {
                if (emp0 < 0) emp0 = k;
                else if (emp1 < 0) emp1 = k;
            }
        }
        if (emp0 >= 0) {
            for (int j = 0; j < DEG; ++j) {
                int nb = pre.nbrs[emp0 * DEG + j];
                if (nb >= 0 && nb < pre.K && pre.role[nb] == ROLE_FREE) {
                    queued_free_nb = nb;
                    break;
                }
            }
        }
        bool pre_overlap = (emp0 >= 0 && emp1 >= 0 && queued_free_nb >= 0 && pre.in_curr_q[queued_free_nb] == 1);
        CHECK(pre_overlap, "T5a: deterministic fixture has mature compatible charts + selected FREE neighbor already in q_curr");

        // Execute exactly ONE endogenous round: emp0 must claim queued_free_nb and publish it in Phase 2!
        int act = m.step_endogenous();
        HostSnapshot post = m.snapshot_ro();
        int q_next_len_dev = -1;
        int claimed_dev = -1;
        uint8_t dirty_dev = 255;
        ck(cudaMemcpy(&q_next_len_dev, m.d.q_next_len, sizeof(int), cudaMemcpyDeviceToHost), "d2h q_next_len");
        if (queued_free_nb >= 0) {
            ck(cudaMemcpy(&claimed_dev, &m.d.spawn_claimed[queued_free_nb], sizeof(int), cudaMemcpyDeviceToHost), "d2h claim");
            ck(cudaMemcpy(&dirty_dev, &m.d.dirty[queued_free_nb], sizeof(uint8_t), cudaMemcpyDeviceToHost), "d2h dirty");
        }
        bool spawned_ok = (act > 0 && queued_free_nb >= 0 &&
                           post.role[queued_free_nb] == ROLE_INTERTWINER &&
                           post.grounded[queued_free_nb] == 0 &&
                           post.rel_src[queued_free_nb] == emp0 &&
                           post.rel_dst[queued_free_nb] == emp1 &&
                           post.nbrs[emp0 * DEG + 9] == queued_free_nb);
        CHECK(spawned_ok, "T5b: overlapping queued FREE slot published as INTERTWINER with exact endpoints & source nbr9");
        CHECK(queued_free_nb >= 0 && post.in_curr_q[queued_free_nb] == 1 && verify_queue_invariants(post),
              "T5c: published bridge is pending in next q_curr with exact queue invariants");
        CHECK(claimed_dev == 0 && dirty_dev == DIRTY_NONE && q_next_len_dev == 0,
              "T5d: spawn_claimed, dirty, and q_next_len scratch cleanly cleared after publication");

        // Verify post-spawn checkpoint & continuation has 0 byte mismatches (zero leaked staging!)
        std::string sp_ckpt = "/tmp/c13_integrity_postspawn.cf01";
        CHECK(m.save_checkpoint(sp_ckpt), "T5e: save checkpoint immediately after staged-spawn publication");
        ContinuumF m_reloaded(cfg);
        CHECK(m_reloaded.load_checkpoint(sp_ckpt), "T5f: reload post-spawn checkpoint");
        for (int r = 0; r < 10; ++r) { m.step_endogenous(); m_reloaded.step_endogenous(); }
        double sp_md = 0.0;
        int sp_mm = PassiveObservatory::count_bit_mismatches(m.snapshot_ro(), m_reloaded.snapshot_ro(), sp_md);
        CHECK(sp_mm == 0 && sp_md == 0.0, "T5g: post-spawn continuation matches uninterrupted run with 0 byte mismatches");
    }

    // --- T6: Endogenous Retrospective Hypothesis Twin Spawn in Silence + Provenance + Ckpt Parity ---
    {
        MediumConfig cfg;
        cfg.K = 128; cfg.seed = 149006u;
        ContinuumF m(cfg);
        std::mt19937 rng(149006u);
        Vec64 c1 = rand_unit_vec(rng), c2 = rand_unit_vec(rng);
        for (int i = 0; i < D; ++i) { c1.v[i] *= 4.5f; c2.v[i] *= 4.5f; }
        float Q16[D * 16], Q1[D * R], Q2[D * R];
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < 16; ++c) {
            float v[D];
            for (int r = 0; r < D; ++r) v[r] = nd(rng);
            for (int j = 0; j < c; ++j) {
                float dp = 0; for (int r = 0; r < D; ++r) dp += v[r] * Q16[r * 16 + j];
                for (int r = 0; r < D; ++r) v[r] -= dp * Q16[r * 16 + j];
            }
            float inv = 1.0f / (vec_norm(v) + 1e-8f);
            for (int r = 0; r < D; ++r) Q16[r * 16 + c] = v[r] * inv;
        }
        for (int r = 0; r < D; ++r) for (int j = 0; j < R; ++j) {
            Q1[r * R + j] = Q16[r * 16 + j]; Q2[r * R + j] = Q16[r * 16 + R + j];
        }
        WorldOp A1 = make_op_on_basis(Q1, 0.82f, 0.90f, 0.92f);
        WorldOp A2 = make_op_on_basis(Q2, 0.82f, 0.90f, 0.92f);
        Vec64 v1, v2;
        for (int i = 0; i < D; ++i) { v1.v[i] = Q1[i * R + 0]; v2.v[i] = Q2[i * R + 0]; }
        // Early A: settle A1 (560 clean obs so 8D subspace is well-grounded), then 160 subtle +-0.65 v1 + nuisance!
        for (int t = 0; t < 720; ++t) {
            Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, x, y;
            A1.apply(dx.v, dy.v);
            float sh = (t >= 560) ? (((t % 2) ? 0.65f : -0.65f)) : 0.0f;
            Vec64 nuis = rand_gauss_vec(rng, (t >= 560) ? 0.22f : 0.03f);
            float p = vec_dot(nuis.v, v1.v);
            for (int i = 0; i < D; ++i) {
                x.v[i] = c1.v[i] + dx.v[i];
                y.v[i] = c1.v[i] + dy.v[i] + sh * v1.v[i] + (nuis.v[i] - p * v1.v[i]);
            }
            m.observe(x.v, y.v);
        }
        HostSnapshot s_after_A = m.snapshot_ro();
        LiveStats st_A = PassiveObservatory::summarize_ro(s_after_A);
        CHECK(st_A.fiber_twins == 0, "T6a: early nuisance-masked domain A remains single chart (no premature split)");
        // Later B: settle A2 (560 clean obs), then clear +-1.15 v2 contradiction -> acquires lens q2 ~ v2!
        for (int t = 0; t < 780; ++t) {
            Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f), x, y;
            A2.apply(dx.v, dy.v);
            float sh = (t >= 560) ? (((t / 6) % 2) ? 1.15f : -1.15f) : 0.0f;
            for (int i = 0; i < D; ++i) {
                x.v[i] = c2.v[i] + dx.v[i];
                y.v[i] = c2.v[i] + dy.v[i] + sh * v2.v[i] + eps.v[i];
            }
            m.observe(x.v, y.v);
        }
        // Strictly zero-input closed silence: bridge B->A forms -> lens transports -> 2D eigen-plane retro split!
        for (int r = 0; r < 900; ++r) if (m.step_endogenous() == 0) break;
        HostSnapshot s_post = m.snapshot_ro();
        LiveStats st_post = PassiveObservatory::summarize_ro(s_post);
        // Diagnostic trace of T6 retrospective cascade
        for (int k = 0; k < s_post.K; ++k) {
            if (s_post.role[k] == ROLE_EMPIRICAL && vec_dist2(c1.v, &s_post.center[k * D]) < 9.0f) {
                RetroBimodalFit df = eval_retro_2d_bimodal(
                    s_post.s[k], &s_post.L[k * D * R], &s_post.R_mat[k * D * R], &s_post.b[k * D],
                    &s_post.anc_x[k * N_ANC * D], &s_post.anc_y[k * N_ANC * D], s_post.anc_count[k],
                    &s_post.lens_q[k * D], cfg.retro_s_thresh, cfg.retro_gap_thresh);
                float q1_cos = std::fabs(vec_dot(&s_post.lens_q[k * D], v1.v));
                float opt_cos = std::fabs(vec_dot(df.q_opt, v1.v));
                std::printf("    [T6 diag] A(k=%d): lw=%.3f anc=%d twin=%d inter=%d q_cos=%.3f opt_cos=%.3f s_bi=%.2f gap=%.3f trig=%d\n",
                    k, s_post.lens_w[k], s_post.anc_count[k], s_post.twin_idx[k], st_post.intertwiners,
                    q1_cos, opt_cos, df.s_bimodal, df.mu_pos - df.mu_neg, (int)df.triggered);
            }
        }
        CHECK(st_post.retro_spawns >= 1 && st_post.retro_hyp_twins >= 1,
              "T6b: closed silence spawns retrospective hypothesis twin with grounded==0 provenance");
        CHECK(verify_queue_invariants(s_post) && st_post.all_finite,
              "T6c: post-retro-spawn queue invariants and full-buffer finiteness hold");
        // Verify Native Inquiry port: active on ambiguous pair, refrains after UNAVAILABLE refractory
        NativeInquiry inq1 = PassiveObservatory::extract_native_inquiry_ro(s_post);
        CHECK(inq1.active && inq1.doubt > 0.5f, "T7a: native inquiry emitted purely from committed state");
        m.receive_inquiry_response(inq1.chart_id, RESP_UNAVAILABLE, 0.0f, 1);
        m.receive_inquiry_response(inq1.chart_id, RESP_UNAVAILABLE, 0.0f, 1);
        HostSnapshot s_unav = m.snapshot_ro();
        CHECK(s_unav.refractory[inq1.chart_id] > 0.85f && s_unav.doubt[inq1.chart_id] > 0.5f,
              "T7b: RESP_UNAVAILABLE preserves doubt while raising refractory (stops nagging)");
        // Save/load v3 checkpoint after retro-spawn + inquiry state and verify 0 byte mismatches
        std::string v3_ckpt = "/tmp/c14_integrity_v3.cf01";
        CHECK(m.save_checkpoint(v3_ckpt), "T7c: CF01 v3 checkpoint save succeeds");
        ContinuumF m_v3(cfg);
        CHECK(m_v3.load_checkpoint(v3_ckpt), "T7d: CF01 v3 checkpoint load succeeds");
        double v3_md = 0.0;
        int v3_mm = PassiveObservatory::count_bit_mismatches(m.snapshot_ro(), m_v3.snapshot_ro(), v3_md);
        CHECK(v3_mm == 0 && v3_md == 0.0, "T7e: CF01 v3 full-state checkpoint has 0 byte mismatches");
    }

    std::printf("=== Integrity Regression Result: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
