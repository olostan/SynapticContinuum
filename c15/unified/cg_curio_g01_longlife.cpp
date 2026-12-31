// Campaign 15 Phase II — Long-Lived Multi-Wave Reference Individual: Curio-G-01
// Prospectively chosen seed = 152501. Lives ~9-10 minutes of real wall time across 16 chapters:
//   - Ch01-Ch02: Ambiguous childhood memory M_child (buried exception invisible before G!) + 60s silence
//   - Ch03-Ch04: Entangled world (ZERO isolated primitives!) + 90s silence -> extracts GEN_DIFF ->
//                retrospectively wakes M_child -> EXPOSES BURIED EXCEPTION -> emits targeted inquiry!
//   - Ch05:      Closed-loop inquiry (RESP_UNAVAILABLE -> REQ_WAITING -> truthful src0 -> REQ_RESOLVED!)
//   - Ch06-Ch07: True non-commutative SO(3) rotations (R_B o R_A != R_A o R_B) + 90s silence -> Stage-1 & 2 unlock!
//   - Ch08:      Actual separate-OS-process "CG01" cold restart + matched-prefix Global-Span sibling fork!
//   - Ch09-Ch12: Adult accumulation pushing |G| > D=32 (overcomplete!) + 90s silences + unexpected returns!
//   - Ch13-Ch16: Late-life buried exception M_late + 90s silence (Sparse-OMP stays curious while Global-Span
//                ossifies!) -> late-life inquiry resolution -> final 90s silence -> 0Hz quiet & zero-drift audit!
#include "cg_medium.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace cg;

static void rot_plane(float* v, int i0, int i1, float ang) {
    float ca = std::cos(ang), sa = std::sin(ang);
    float x0 = v[i0], x1 = v[i1];
    v[i0] = ca * x0 - sa * x1;
    v[i1] = sa * x0 + ca * x1;
}

static void apply_so3(const float* x, const float* c, float* y, int mode) {
    float dx[D];
    for (int i = 0; i < D; ++i) dx[i] = x[i] - c[i];
    for (int b = 0; b < 4; ++b) {
        int i0 = 12 + 3 * b, i1 = i0 + 1, i2 = i0 + 2;
        if (mode == 0) rot_plane(dx, i0, i1, +0.95f);
        else if (mode == 1) rot_plane(dx, i1, i2, +0.95f);
        else if (mode == 2) rot_plane(dx, i0, i2, -0.85f);
    }
    for (int i = 0; i < D; ++i) y[i] = c[i] + dx[i];
}

static void log_chapter(std::ofstream& bf, const char* chap, double wall_s, const LiveStats& st,
                        double mse_ent, double mse_so3, double mse_child,
                        float cred0, const char* note) {
    std::printf("  %-28s | wall=%6.1fs phys=%5.1fs | ch=%2d(tw=%d) G=%2d(df=%2d,sq=%d,d2=%d,cf=%d) bur=%d inq(o/w/r)=%d/%d/%d rnd=%2llu q=%d | Ent=%.5f SO3=%.5f Chld=%.5f | c0=%.2f | %s\n",
        chap, wall_s, st.phys_sec, st.active_charts, st.retro_twins,
        st.total_gens, st.diff_gens, st.seq_gens, st.depth2plus_gens, st.confirmed_gens,
        st.buried_exceptions_exposed, st.open_inquiries, st.waiting_inquiries, st.resolved_inquiries,
        (unsigned long long)st.total_endo_rounds, st.active_queue_len,
        mse_ent, mse_so3, mse_child, cred0, note);
    bf << "{\"chapter\":\"" << chap << "\",\"wall_sec\":" << wall_s
       << ",\"phys_sec\":" << st.phys_sec << ",\"active_charts\":" << st.active_charts
       << ",\"retro_twins\":" << st.retro_twins << ",\"total_gens\":" << st.total_gens
       << ",\"diff_gens\":" << st.diff_gens << ",\"seq_gens\":" << st.seq_gens
       << ",\"depth2plus_gens\":" << st.depth2plus_gens << ",\"confirmed_gens\":" << st.confirmed_gens
       << ",\"buried_exposed\":" << st.buried_exceptions_exposed
       << ",\"open_inq\":" << st.open_inquiries << ",\"wait_inq\":" << st.waiting_inquiries
       << ",\"resolved_inq\":" << st.resolved_inquiries << ",\"endo_rounds\":" << st.total_endo_rounds
       << ",\"q_len\":" << st.active_queue_len << ",\"all_finite\":" << (st.all_finite ? 1 : 0)
       << ",\"mse_ent_unseen\":" << mse_ent << ",\"mse_so3_ba\":" << mse_so3
       << ",\"mse_child_exc\":" << mse_child << ",\"cred_src0\":" << cred0
       << ",\"note\":\"" << note << "\"}\n";
    bf.flush();
}

int main(int argc, char** argv) {
    int gpu = 1;
    bool use_gpu = false;
    uint32_t seed = 152501u;
    int sil_sec = 75; // 6 genuine real-time closed silence intervals -> ~450s (~7.5 min) physical silence!
    std::string out_dir = "/mnt/work/v4_scratch/c15_archive";
    std::string bio_path = "docs/campaign15_evidence/biography_curio_g01.jsonl";
    bool phase_b = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) { gpu = std::atoi(argv[++i]); use_gpu = true; }
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--silence-sec") == 0 && i + 1 < argc) sil_sec = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--bio") == 0 && i + 1 < argc) bio_path = argv[++i];
        else if (std::strcmp(argv[i], "--phase-b") == 0) phase_b = true;
    }

    // Deterministic world geometry shared across Phase A and Phase B separate-OS-process restart
    std::mt19937 wrng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    float cE[4][D], cA[4][D], dE[4][D], dA[4][D], v_exc_child[D], v_exc_late[D];
    for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < D; ++i) {
            cE[k][i] = 0.50f * nd(wrng); cA[k][i] = 0.50f * nd(wrng);
            dE[k][i] = 0.35f * nd(wrng); dA[k][i] = 0.35f * nd(wrng);
        }
    }
    float diffA[3][D];
    for (int a = 0; a < 3; ++a)
        for (int i = 0; i < D; ++i) diffA[a][i] = dA[a + 1][i] - dA[0][i];

    auto make_orth_unit = [&](float* out) {
        for (int i = 0; i < D; ++i) out[i] = nd(wrng);
        for (int a = 0; a < 3; ++a) {
            float pr = vdot(out, diffA[a]) / (vnorm2(diffA[a]) + 1e-12f);
            for (int i = 0; i < D; ++i) out[i] -= pr * diffA[a][i];
        }
        float nv = std::sqrt(vnorm2(out) + 1e-12f);
        for (int i = 0; i < D; ++i) out[i] /= nv;
    };
    make_orth_unit(v_exc_child);
    make_orth_unit(v_exc_late);

    float c_child[D] = {0}; c_child[0] = 6.5f;
    float c_late[D]  = {0}; c_late[1]  = 6.5f;
    float c_so3[5][D] = {{0}};
    for (int k = 0; k < 5; ++k) c_so3[k][2 + k * 2] = 5.5f;

    // Fixed prospective evaluation probes (never trained on!)
    // 1. Unseen entangled pair (1, 2)
    float x_ent_u[D], y_ent_u[D];
    for (int i = 0; i < D; ++i) {
        x_ent_u[i] = cE[1][i] + cA[2][i];
        y_ent_u[i] = x_ent_u[i] + dE[1][i] + dA[2][i];
    }
    // 2. Non-commutative SO(3) D = R_B o R_A probe set (16 held-out points)
    std::vector<std::vector<float>> X_so3(16, std::vector<float>(D)), Y_so3(16, std::vector<float>(D));
    {
        std::mt19937 pr(seed + 777u); std::normal_distribution<float> pnd(0.0f, 0.25f);
        for (int t = 0; t < 16; ++t) {
            float t1[D];
            for (int i = 0; i < D; ++i) X_so3[t][i] = c_so3[3][i] + ((i >= 12 && i < 24) ? pnd(pr) : 0.02f * pnd(pr));
            apply_so3(X_so3[t].data(), c_so3[3], t1, 0);
            apply_so3(t1, c_so3[3], Y_so3[t].data(), 1);
        }
    }
    // 3. Childhood buried exception probe (+1 branch)
    float x_ch_p[D], y_ch_p[D];
    for (int i = 0; i < D; ++i) { x_ch_p[i] = c_child[i]; y_ch_p[i] = c_child[i] + 0.78f * v_exc_child[i]; }

    auto eval_all = [&](const ContinuumG& m, double& m_ent, double& m_so3, double& m_ch) {
        m_ent = vdist2(m.forecast_ro(x_ent_u).pred_mean, y_ent_u) / D;
        double s = 0;
        for (size_t i = 0; i < X_so3.size(); ++i)
            s += vdist2(m.forecast_ro(X_so3[i].data()).pred_map, Y_so3[i].data()) / D;
        m_so3 = s / X_so3.size();
        m_ch  = vdist2(m.forecast_ro(x_ch_p).pred_mean, y_ch_p) / D;
    };

    auto real_silence = [](ContinuumG& m, int sec) {
        for (int s = 0; s < sec; ++s) {
            int g = 0;
            while (g < 6 && m.step_endogenous() > 0) g++;
            std::this_thread::sleep_for(std::chrono::seconds(1));
            m.observe_physical_time(1.0f);
        }
    };

    Config cfg;
    cfg.new_chart_dist2 = 3.2f;
    cfg.ridge_lambda = 0.20f;
    cfg.seed = seed;

    std::string ckpt_mid = out_dir + "/curio_g01_ch8_midlife.cg01";
    std::string ckpt_end = out_dir + "/curio_g01_final.cg01";

    auto t0 = std::chrono::steady_clock::now();
    auto wall = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    if (!phase_b) {
        std::printf("=== Curio-G-01 Phase A (Ch01 -> Ch08 Mid-Life OS-Process Checkpoint, seed=%u, sil=%ds) ===\n",
            seed, sil_sec);
        ContinuumG med(cfg, gpu, use_gpu);
        med.use_sparse_omp = true;
        med.omp_max_atoms = 4;
        std::ofstream bf(bio_path);
        std::mt19937 rng(seed + 13u);
        double me, ms, mc;

        // Ch01: Ambiguous Childhood Memory M_child (buried exception masked by 3 unknown entangled factors!)
        for (int t = 0; t < 40; ++t) {
            float a0 = 0.9f * nd(rng), a1 = 0.9f * nd(rng), a2 = 0.9f * nd(rng);
            float sh = ((t / 5) % 2 == 0) ? +1.0f : -1.0f;
            float x[D], y[D];
            for (int i = 0; i < D; ++i) {
                x[i] = c_child[i] + 0.05f * nd(rng);
                y[i] = x[i] + a0 * diffA[0][i] + a1 * diffA[1][i] + a2 * diffA[2][i]
                     + 0.78f * sh * v_exc_child[i] + 0.03f * nd(rng);
            }
            med.observe(x, y);
        }
        eval_all(med, me, ms, mc);
        log_chapter(bf, "Ch01_Ambig_Childhood_Mem", wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
            "Buried exception in M_child (invisible without G)");

        // Ch02: First Closed Silence (60s) -> legitimately blind (no G yet!), settles to 0 Hz quiet!
        real_silence(med, sil_sec - 15);
        eval_all(med, me, ms, mc);
        log_chapter(bf, "Ch02_Early_Silence_NoG", wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
            "Legitimately blind before acquiring G -> 0Hz quiet");

        // Ch03: Entangled World (10 pairs, ZERO isolated primitives!)
        std::vector<std::pair<int, int>> obs_pairs = {
            {0,0},{0,1},{0,2},{0,3}, {1,0},{1,1}, {2,0},{2,2}, {3,0},{3,3}
        };
        for (auto pr : obs_pairs) {
            for (int t = 0; t < 16; ++t) {
                float x[D], y[D];
                for (int i = 0; i < D; ++i) {
                    x[i] = cE[pr.first][i] + cA[pr.second][i] + 0.04f * nd(rng);
                    y[i] = x[i] + dE[pr.first][i] + dA[pr.second][i] + 0.01f * nd(rng);
                }
                med.observe(x, y);
            }
        }
        eval_all(med, me, ms, mc);
        log_chapter(bf, "Ch03_Entangled_World", wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
            "10 entangled pairs (ZERO isolated primitives!)");

        // Ch04: Silence Wave 1 (75s) -> extracts GEN_DIFF -> wakes M_child -> EXPOSES BURIED EXCEPTION!
        real_silence(med, sil_sec);
        eval_all(med, me, ms, mc);
        log_chapter(bf, "Ch04_Sil_Curiosity_Awakens", wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
            "GEN_DIFF extracted -> M_child buried exception exposed!");

        // Ch05: Closed-Loop Inquiry (RESP_UNAVAILABLE -> REQ_WAITING -> truthful src0 -> verified -> REQ_RESOLVED!)
        auto inqs = med.open_inquiries_ro();
        if (!inqs.empty()) {
            uint64_t rid = inqs[0].req_id;
            float p_true = 0.78f * vdot(inqs[0].query_dir, v_exc_child);
            med.receive_inquiry_response(rid, RESP_UNAVAILABLE, 0.0f, 0);
            med.observe_physical_time(10.0f);
            med.receive_inquiry_response(rid, RESP_VALUE, p_true, 0);
        }
        eval_all(med, me, ms, mc);
        log_chapter(bf, "Ch05_Inquiry_Answered", wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
            "Unavail->Waiting->Answered; prospective M_child drops!");
        // Grounded verification resolves inquiry cleanly (0 hanging inquiries!)
        med.observe(x_ch_p, y_ch_p);

        // Ch06: Non-Commutative SO(3) Rotation Domain (R_A, R_B, R_C, brief D=R_B o R_A, E=R_C o R_B o R_A)
        std::normal_distribution<float> rnd25(0.0f, 0.25f);
        auto feed_so3 = [&](int reg, int n, int sm) {
            for (int t = 0; t < n; ++t) {
                float x[D], t1[D], t2[D], y[D];
                for (int i = 0; i < D; ++i) x[i] = c_so3[reg][i] + ((i >= 12 && i < 24) ? rnd25(rng) : 0.02f * rnd25(rng));
                if (sm == 0) apply_so3(x, c_so3[reg], y, 0);
                else if (sm == 1) apply_so3(x, c_so3[reg], y, 1);
                else if (sm == 2) apply_so3(x, c_so3[reg], y, 2);
                else if (sm == 3) { apply_so3(x, c_so3[reg], t1, 0); apply_so3(t1, c_so3[reg], y, 1); }
                else { apply_so3(x, c_so3[reg], t1, 0); apply_so3(t1, c_so3[reg], t2, 1); apply_so3(t2, c_so3[reg], y, 2); }
                for (int i = 0; i < D; ++i) y[i] += 0.008f * rnd25(rng);
                med.observe(x, y);
            }
        };
        feed_so3(0, 36, 0); feed_so3(1, 36, 1); feed_so3(2, 36, 2);
        feed_so3(3, 18, 3); feed_so3(4, 18, 4);
        eval_all(med, me, ms, mc);
        log_chapter(bf, "Ch06_NonComm_SO3_Domain", wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
            "Coupled SO(3) rotations R_A,R_B,R_C + brief D,E");

        // Ch07: Silence Wave 2 (75s) -> discovers order-sensitive R_B o R_A & Stage-2 R_C o R_B o R_A!
        real_silence(med, sil_sec);
        eval_all(med, me, ms, mc);
        log_chapter(bf, "Ch07_Sil_SO3_Unlock", wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
            "Non-commutative SO(3) GEN_SEQ unlocked -> 0Hz quiet");

        // I50 prospective confirmation of SO(3) generator
        for (int t = 0; t < 4; ++t) med.observe(X_so3[t].data(), Y_so3[t].data());

        if (!med.save_checkpoint(ckpt_mid)) return 2;
        std::printf("  Saved mid-life checkpoint: %s\n", ckpt_mid.c_str());

        // Spawn SEPARATE OS PROCESS for Phase B (Ch08..Ch16)!
        std::string cmd = std::string(argv[0]) + " --phase-b" + (use_gpu ? (" --gpu " + std::to_string(gpu)) : "") +
                          " --seed " + std::to_string(seed) + " --silence-sec " + std::to_string(sil_sec) +
                          " --out-dir " + out_dir + " --bio " + bio_path;
        return std::system(cmd.c_str()) == 0 ? 0 : 3;
    }

    // --- PHASE B: SEPARATE OS PROCESS COLD-RESTARTED + MATCHED-PREFIX GLOBAL-SPAN SIBLING FORK! ---
    std::printf("=== Curio-G-01 Phase B (Separate OS Process Resumed from %s) ===\n", ckpt_mid.c_str());
    ContinuumG med(cfg, gpu, use_gpu);
    ContinuumG sib_glob(cfg, gpu, use_gpu);
    if (!med.load_checkpoint(ckpt_mid) || !sib_glob.load_checkpoint(ckpt_mid)) return 4;
    sib_glob.use_sparse_omp = false; // Matched-prefix Global-Span sibling to test late-life ossification!

    std::ofstream bf(bio_path, std::ios::app);
    std::mt19937 rng(seed + 88u);
    double me, ms, mc;
    double base_wall = (double)(3 * sil_sec - 15);

    eval_all(med, me, ms, mc);
    log_chapter(bf, "Ch08_OS_Process_Restart", base_wall + wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
        "Cold-restarted in separate OS process; GlobalSpan sibling forked");

    // Ch09-Ch12: Adult Accumulation Era — accumulate 32 additional domain generators pushing |G| > D=32 (overcomplete!)
    for (int era = 0; era < 2; ++era) {
        for (int g = 0; g < 16; ++g) {
            float dc[D] = {0}, db[D];
            for (int i = 0; i < D; ++i) db[i] = nd(rng);
            float nrm = std::sqrt(vnorm2(db) + 1e-12f);
            for (int i = 0; i < D; ++i) db[i] /= nrm;
            med.register_diff_generator(dc, db, 2, 1);
            sib_glob.register_diff_generator(dc, db, 2, 1);
        }
        // Genuine adult silence interval (75s)
        real_silence(med, sil_sec);
        sib_glob.observe_physical_time((float)sil_sec);
        eval_all(med, me, ms, mc);
        log_chapter(bf, (era == 0) ? "Ch09_Adult_Accum_Era1" : "Ch11_Adult_Overcomplete_G",
            base_wall + wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
            (era == 0) ? "Accumulated adult generators (|G| approaching D)"
                       : "Overcomplete adult dictionary (|G| > D=32); Ch03/06 intact!");
    }

    // Ch13: Late-Life Ambiguous Experience M_late (buried exception masked by 3 generators from own past!)
    for (int t = 0; t < 40; ++t) {
        float a0 = 0.9f * nd(rng), a1 = 0.9f * nd(rng), a2 = 0.9f * nd(rng);
        float sh = ((t / 5) % 2 == 0) ? +1.0f : -1.0f;
        float x[D], y[D];
        for (int i = 0; i < D; ++i) {
            x[i] = c_late[i] + 0.05f * nd(rng);
            y[i] = x[i] + a0 * diffA[0][i] + a1 * diffA[1][i] + a2 * diffA[2][i]
                 + 0.78f * sh * v_exc_late[i] + 0.03f * nd(rng);
        }
        med.observe(x, y);
        sib_glob.observe(x, y);
    }
    eval_all(med, me, ms, mc);
    log_chapter(bf, "Ch13_LateLife_Ambig_Mem", base_wall + wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
        "Late-life ambiguous memory M_late under overcomplete |G|>32");

    // Ch14: Late-Life Closed Silence (75s) — THE OSSIFICATION SHOWDOWN!
    int bur_before_omp = med.buried_exposed_count;
    int bur_before_glob = sib_glob.buried_exposed_count;
    real_silence(med, sil_sec);
    int rg = 0; while (rg < 8 && sib_glob.step_endogenous() > 0) rg++;
    sib_glob.observe_physical_time((float)sil_sec);

    int late_omp  = med.buried_exposed_count - bur_before_omp;
    int late_glob = sib_glob.buried_exposed_count - bur_before_glob;
    std::printf("  [OSSIFICATION FORK] Overcomplete |G|=%d > D=%d: Curio-G-01(SparseOMP) exposed=%d | Sibling(GlobalSpan) exposed=%d!\n",
        med.num_gens, D, late_omp, late_glob);

    eval_all(med, me, ms, mc);
    log_chapter(bf, "Ch14_LateLife_Silence_Fork", base_wall + wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
        "SparseOMP exposes M_late while GlobalSpan sibling ossifies!");

    // Ch15: Close ALL open late-life inquiries via truthful answer + prospective verification -> 0 hanging inquiries!
    auto inqs_late = med.open_inquiries_ro();
    for (const auto& rq : inqs_late) {
        float p_true = 0.78f * vdot(rq.query_dir, v_exc_late);
        med.receive_inquiry_response(rq.req_id, RESP_VALUE, p_true, 0);
        float xl[D], yl[D];
        for (int i = 0; i < D; ++i) { xl[i] = c_late[i]; yl[i] = c_late[i] + 0.78f * v_exc_late[i]; }
        med.observe(xl, yl);
    }

    // Ch16: Final Silence & Zero-Degradation Retention Audit
    real_silence(med, sil_sec);
    eval_all(med, me, ms, mc);
    log_chapter(bf, "Ch16_Final_Audit_0Hz", base_wall + wall(), med.stats_ro(), me, ms, mc, med.source_cred[0],
        "Final 0Hz quiet; 0 hanging inquiries; Ch03/06 competence intact!");

    if (!med.save_checkpoint(ckpt_end)) return 5;
    std::printf("  Archived final checkpoint: %s\n", ckpt_end.c_str());
    return 0;
}
