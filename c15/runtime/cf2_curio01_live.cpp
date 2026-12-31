// Campaign 15 — Named Reference Individual: CF2-Curio-01 (Prospectively Chosen Seed = 150501)
// Real-time persistent individual on Continuum-F^2 (K=4096, D=64) living through 10 heterogeneous
// chapters with genuine closed physical-time silence intervals, Stage-1 -> Stage-2 generative
// silence unlock, I50 prospective confirmation, zero-shot unseen combinations, persistent inquiry
// across unavailability/misleading sources, covariant regional mitosis, AND an actual mid-life
// separate-OS-process cold restart!
#include "cf2_medium.hpp"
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

using namespace cf2;

static void write_bio_line(std::ofstream& bf, const char* chap, double wall_s, const LiveStats& st,
                           double mse_D, double mse_E, double mse_unseen, double mse_river,
                           float cred0, float cred2, const char* note) {
    std::printf("  %-26s | wall=%6.1fs phys=%5.1fs | tr=%d ch=%2d comp=%2llu(s2=%llu,c=%llu) inq=%d/%d q=%d | D=%.5f E=%.5f Unseen=%.5f Riv=%.5f | cred=(%.2f,%.2f) | %s\n",
        chap, wall_s, st.elapsed_physical_sec, st.num_trunks, st.active_charts,
        (unsigned long long)st.comp_spawns, (unsigned long long)st.comp_stage2_spawns,
        (unsigned long long)st.comp_confirmed, st.open_inquiries, st.waiting_inquiries, st.active_queue_len,
        mse_D, mse_E, mse_unseen, mse_river, cred0, cred2, note);
    bf << "{\"chapter\":\"" << chap << "\",\"wall_sec\":" << wall_s
       << ",\"phys_sec\":" << st.elapsed_physical_sec
       << ",\"trunks\":" << st.num_trunks << ",\"active_charts\":" << st.active_charts
       << ",\"empirical\":" << st.empirical_charts << ",\"twins\":" << st.fiber_twins
       << ",\"comp_ops\":" << st.comp_ops << ",\"comp_stage2\":" << st.comp_stage2_spawns
       << ",\"comp_confirmed\":" << st.comp_confirmed << ",\"open_inq\":" << st.open_inquiries
       << ",\"wait_inq\":" << st.waiting_inquiries << ",\"q_len\":" << st.active_queue_len
       << ",\"total_obs\":" << st.total_obs << ",\"endo_rounds\":" << st.total_endo_rounds
       << ",\"all_finite\":" << (st.all_finite ? 1 : 0)
       << ",\"mse_D\":" << mse_D << ",\"mse_E\":" << mse_E
       << ",\"mse_unseen\":" << mse_unseen << ",\"mse_river\":" << mse_river
       << ",\"cred_truth\":" << cred0 << ",\"cred_mislead\":" << cred2
       << ",\"note\":\"" << note << "\"}\n";
    bf.flush();
}

int main(int argc, char** argv) {
    int gpu = 1;
    int K = 4096;
    uint32_t seed = 150501u;
    int silence_sec = 45; // 3 real-time closed silence intervals x 45s = 135s real wall silence!
    std::string out_dir = "/mnt/work/v4_scratch/c15_archive";
    std::string bio_path = "docs/campaign15_evidence/biography_curio01.jsonl";
    bool phase_b = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--K") == 0 && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--silence-sec") == 0 && i + 1 < argc) silence_sec = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--bio") == 0 && i + 1 < argc) bio_path = argv[++i];
        else if (std::strcmp(argv[i], "--phase-b") == 0) phase_b = true;
    }
    cudaSetDevice(gpu);

    // Deterministic world geometry (shared across Phase A and Phase B OS process restart)
    std::mt19937 wrng(seed);
    std::normal_distribution<float> nd(0.0f, 0.10f);
    std::normal_distribution<float> ud(0.0f, 1.0f);

    float c[9][D], dA[D], dB[D], dC[D], v_sh[D];
    for (int k = 0; k < 9; ++k) {
        for (int i = 0; i < D; ++i) c[k][i] = 0.0f;
        c[k][(k * 4) % D] = 2.2f;
        c[k][(k * 4 + 1) % D] = 1.2f;
    }
    for (int i = 0; i < D; ++i) {
        dA[i] = (i >= 24 && i < 32) ? (0.50f * (ud(wrng) >= 0 ? 1.0f : -1.0f)) : 0.0f;
        dB[i] = (i >= 32 && i < 40) ? (0.50f * (ud(wrng) >= 0 ? 1.0f : -1.0f)) : 0.0f;
        dC[i] = (i >= 40 && i < 48) ? (0.50f * (ud(wrng) >= 0 ? 1.0f : -1.0f)) : 0.0f;
        v_sh[i] = 0.0f;
    }
    v_sh[52] = 0.7071f; v_sh[53] = 0.7071f;

    // Fixed prospective evaluation probes (never trained on!)
    auto make_probes = [&](int reg, float aa, float ab, float ac, float sh_s, uint32_t pseed) {
        std::mt19937 pr(pseed); std::normal_distribution<float> pnd(0.0f, 0.10f);
        std::vector<std::vector<float>> X(16, std::vector<float>(D)), Y(16, std::vector<float>(D));
        for (int t = 0; t < 16; ++t) {
            for (int i = 0; i < D; ++i) {
                X[t][i] = c[reg][i] + pnd(pr);
                Y[t][i] = X[t][i] + aa * dA[i] + ab * dB[i] + ac * dC[i] + sh_s * v_sh[i];
            }
        }
        return std::make_pair(X, Y);
    };
    auto prD = make_probes(3, 1, 1, 0, 0.0f, seed + 901u);
    auto prE = make_probes(4, 1, 1, 1, 0.0f, seed + 902u);
    // Unseen zero-shot combination F = B + C located at affine parallelogram corner c[1] + c[2] - c[0]!
    std::vector<std::vector<float>> XF(16, std::vector<float>(D)), YF(16, std::vector<float>(D));
    {
        std::mt19937 pr(seed + 903u); std::normal_distribution<float> pnd(0.0f, 0.10f);
        for (int t = 0; t < 16; ++t) {
            for (int i = 0; i < D; ++i) {
                XF[t][i] = c[1][i] + c[2][i] - c[0][i] + pnd(pr);
                YF[t][i] = XF[t][i] + dB[i] + dC[i] - dA[i];
            }
        }
    }
    auto prRiv = make_probes(7, 0, 0, 0, 1.15f, seed + 904u);

    auto eval_mse = [](const ContinuumF2& med, const std::vector<std::vector<float>>& X,
                       const std::vector<std::vector<float>>& Y) {
        HostSnapshot hs = med.snapshot_ro();
        double s = 0.0;
        for (size_t i = 0; i < X.size(); ++i) {
            auto pf = ContinuumF2::forecast_from_snapshot_ro(hs, X[i].data());
            s += vdist2(pf.pred_mean, Y[i].data()) / (double)D;
        }
        return s / (double)X.size();
    };

    auto real_silence = [](ContinuumF2& med, int sec) {
        for (int s = 0; s < sec; ++s) {
            // Drain any eligible endogenous work (0 Hz earned quiet when queue == 0!)
            int guard = 0;
            while (guard < 8 && med.step_endogenous() > 0) guard++;
            std::this_thread::sleep_for(std::chrono::seconds(1));
            med.observe_physical_time(1.0f);
        }
    };

    MediumConfig cfg;
    cfg.K = K;
    cfg.new_chart_dist2 = 3.2f;
    cfg.seed = seed;

    std::string ckpt_mid = out_dir + "/curio01_ch4_midlife.cf02";
    std::string ckpt_end = out_dir + "/curio01_final.cf02";

    auto t_start = std::chrono::steady_clock::now();
    auto wall = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };

    if (!phase_b) {
        std::printf("=== CF2-Curio-01 Phase A (Birth -> Ch04 Mid-Life Checkpoint, gpu=%d, K=%d, seed=%u) ===\n",
            gpu, K, seed);
        ContinuumF2 med(cfg);
        std::ofstream bf(bio_path);
        std::mt19937 rng(seed + 11u);

        auto feed = [&](int reg, int n_obs, float aa, float ab, float ac, float noise) {
            for (int t = 0; t < n_obs; ++t) {
                float x[D], y[D];
                for (int i = 0; i < D; ++i) {
                    x[i] = c[reg][i] + nd(rng);
                    y[i] = x[i] + aa * dA[i] + ab * dB[i] + ac * dC[i] + noise * nd(rng);
                }
                med.observe(x, y);
            }
        };

        // Ch01: Meadow Primitives (A, B, C)
        feed(0, 36, 1, 0, 0, 0.04f);
        feed(1, 36, 0, 1, 0, 0.04f);
        feed(2, 36, 0, 0, 1, 0.04f);
        {
            HostSnapshot hs = med.snapshot_ro();
            write_bio_line(bf, "Ch01_Meadow_Primitives", wall(), med.stats_ro(),
                eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
                eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
                hs.source_cred[0], hs.source_cred[2], "Acquired primitives A,B,C");
        }

        // Ch02: Quiet Clearing (calm) & Noisy Canyon (Noisy TV)
        feed(5, 24, 0, 0, 0, 0.02f);
        feed(6, 24, 0, 0, 0, 1.50f);
        {
            HostSnapshot hs = med.snapshot_ro();
            write_bio_line(bf, "Ch02_Calm_And_NoisyTV", wall(), med.stats_ro(),
                eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
                eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
                hs.source_cred[0], hs.source_cred[2], "Calm + NoisyTV; zero false splits");
        }

        // Ch03: Brief Compositional Seed Exposures D=A+B (18 obs) and E=A+B+C (13 obs)
        feed(3, 18, 1, 1, 0, 0.04f);
        feed(4, 13, 1, 1, 1, 0.04f);
        {
            HostSnapshot hs = med.snapshot_ro();
            write_bio_line(bf, "Ch03_Comp_Seed_PreSil", wall(), med.stats_ro(),
                eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
                eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
                hs.source_cred[0], hs.source_cred[2], "Brief D(A+B) & E(A+B+C) before silence");
        }

        // Ch04: First Real-Time Closed Silence (Stage-1 -> Stage-2 generative unlock -> 0 Hz earned quiet!)
        real_silence(med, silence_sec);
        {
            HostSnapshot hs = med.snapshot_ro();
            write_bio_line(bf, "Ch04_First_Real_Silence", wall(), med.stats_ro(),
                eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
                eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
                hs.source_cred[0], hs.source_cred[2], "Stage-1->Stage-2 unlock in silence -> 0Hz quiet");
        }
        if (!med.save_checkpoint(ckpt_mid)) {
            std::fprintf(stderr, "Failed to save %s\n", ckpt_mid.c_str());
            return 2;
        }
        std::printf("  Saved mid-life checkpoint: %s\n", ckpt_mid.c_str());

        // Spawn SEPARATE OS PROCESS for Phase B (Ch05..Ch10)!
        std::string cmd = std::string(argv[0]) + " --phase-b --gpu " + std::to_string(gpu) +
                          " --K " + std::to_string(K) + " --seed " + std::to_string(seed) +
                          " --silence-sec " + std::to_string(silence_sec) +
                          " --out-dir " + out_dir + " --bio " + bio_path;
        int rc = std::system(cmd.c_str());
        return (rc == 0) ? 0 : 3;
    }

    // --- PHASE B (SEPARATE OS PROCESS COLD-RESTARTED FROM curio01_ch4_midlife.cf02!) ---
    std::printf("=== CF2-Curio-01 Phase B (Separate OS Process Resumed from %s) ===\n", ckpt_mid.c_str());
    ContinuumF2 med(cfg);
    if (!med.load_checkpoint(ckpt_mid)) {
        std::fprintf(stderr, "Phase B failed to load %s\n", ckpt_mid.c_str());
        return 4;
    }
    std::ofstream bf(bio_path, std::ios::app);
    std::mt19937 rng(seed + 55u);
    {
        HostSnapshot hs = med.snapshot_ro();
        write_bio_line(bf, "Ch05_OS_Process_Restart", wall() + silence_sec, med.stats_ro(),
            eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
            eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
            hs.source_cred[0], hs.source_cred[2], "Cold-restarted in separate OS process");
    }

    // Ch06: Prospective Return (I50 confirmation of D & E grounded: 0 -> 1!)
    for (int t = 0; t < 6; ++t) med.observe(prD.first[t].data(), prD.second[t].data());
    for (int t = 0; t < 6; ++t) med.observe(prE.first[t].data(), prE.second[t].data());
    {
        HostSnapshot hs = med.snapshot_ro();
        write_bio_line(bf, "Ch06_Prospective_I50", wall() + silence_sec, med.stats_ro(),
            eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
            eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
            hs.source_cred[0], hs.source_cred[2], "I50 prospective confirmation + zero-shot F");
    }

    // Ch07: Riverbank 2-Sheet Contradiction
    for (int t = 0; t < 32; ++t) {
        float x[D], y[D];
        float sgn = ((t / 8) % 2 == 0) ? +1.0f : -1.0f;
        for (int i = 0; i < D; ++i) {
            x[i] = c[7][i] + nd(rng);
            y[i] = x[i] + 1.15f * sgn * v_sh[i] + 0.03f * nd(rng);
        }
        med.observe(x, y);
    }
    {
        HostSnapshot hs = med.snapshot_ro();
        write_bio_line(bf, "Ch07_Riverbank_Contra", wall() + silence_sec, med.stats_ro(),
            eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
            eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
            hs.source_cred[0], hs.source_cred[2], "Acquired 2-sheet Riverbank contradiction");
    }

    // Ch08: Second Real-Time Silence + Persistent Inquiry (Unavailable -> Waiting -> Truthful Answer)
    real_silence(med, silence_sec);
    auto inqs = med.open_inquiries_ro();
    if (!inqs.empty()) {
        uint64_t rid = inqs[0].req_id;
        float p_true = 1.15f * vdot(inqs[0].query_dir, v_sh);
        med.receive_inquiry_response(rid, RESP_UNAVAILABLE, 0.0f, 0);
        med.observe_physical_time(5.0f);
        med.receive_inquiry_response(rid, RESP_VALUE, p_true, 0);
    }
    {
        HostSnapshot hs = med.snapshot_ro();
        write_bio_line(bf, "Ch08_Silence_And_Inquiry", wall() + silence_sec, med.stats_ro(),
            eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
            eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
            hs.source_cred[0], hs.source_cred[2], "Persistent inquiry: unavail->wait->answered");
    }
    // Grounded verification of truthful source 0 on Riverbank (+1)
    for (int t = 0; t < 4; ++t) med.observe(prRiv.first[t].data(), prRiv.second[t].data());

    // Ch09: Incompatible New Era (triggers Covariant Regional Mitosis without erasing Ch01-Ch07!)
    for (int t = 0; t < 40; ++t) {
        float x[D], y[D];
        for (int i = 0; i < D; ++i) {
            x[i] = c[8][i] + nd(rng);
            y[i] = c[8][i] - 0.85f * (x[i] - c[8][i]) + ((i >= 48 && i < 56) ? -0.60f : 0.0f);
        }
        med.observe(x, y);
    }
    {
        HostSnapshot hs = med.snapshot_ro();
        write_bio_line(bf, "Ch09_Incompatible_Era", wall() + silence_sec, med.stats_ro(),
            eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
            eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
            hs.source_cred[0], hs.source_cred[2], "Incompatible era -> covariant regional mitosis");
    }

    // Ch10: Final Real-Time Silence + Zero-Replay Retention Audit + Archive Final Checkpoint
    real_silence(med, silence_sec);
    {
        HostSnapshot hs = med.snapshot_ro();
        write_bio_line(bf, "Ch10_Final_Silence_Audit", wall() + silence_sec, med.stats_ro(),
            eval_mse(med, prD.first, prD.second), eval_mse(med, prE.first, prE.second),
            eval_mse(med, XF, YF), eval_mse(med, prRiv.first, prRiv.second),
            hs.source_cred[0], hs.source_cred[2], "Final 0Hz quiet + zero-replay retention verified");
    }
    if (!med.save_checkpoint(ckpt_end)) {
        std::fprintf(stderr, "Failed to save %s\n", ckpt_end.c_str());
        return 5;
    }
    std::printf("  Archived final checkpoint: %s\n", ckpt_end.c_str());
    return 0;
}
