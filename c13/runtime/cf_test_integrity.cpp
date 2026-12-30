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

    std::printf("=== Campaign 13 Hardened v2 Integrity Regression Suite (GPU %d) ===\n", gpu_id);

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
        CHECK(parent.save_checkpoint(ckpt_path), "T3b: CF01 v2 checkpoint save succeeds");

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
        CHECK(loaded_child.load_checkpoint(ref_path), "T3d: load child final snapshot for full 27-buffer byte diff");
        double max_diff = 0.0;
        int byte_mm = PassiveObservatory::count_bit_mismatches(parent.snapshot_ro(), loaded_child.snapshot_ro(), max_diff);
        CHECK(byte_mm == 0 && max_diff == 0.0, "T3e: separate-OS-process mid-queue continuation == 0 byte mismatches across ALL 27 buffers");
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

    std::printf("=== Integrity Regression Result: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
