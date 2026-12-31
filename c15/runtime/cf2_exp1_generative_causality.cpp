// Campaign 15 — Experiment 1: Generative Causality in Pure Silence + Calibrated Nulls (n=16 seeds)
// Matched-prefix sibling forks (loaded from identical pre-silence "CF02" checkpoint!):
//   FULL_CF2 vs NO_COMP_REUSE vs NO_COMP_SILENCE vs PASSIVE_ONLY vs NO_SILENCE
// Regimes:
//   R1A: Additive Depth-2 Compositional Unlock (A,B,C -> D=A+B [Stage 1] -> E=A+B+C [Stage 2])
//   R1B: Non-Additive Sequential Operator Composition (R_B o R_A)
//   Nulls: NOISY_TV, FLAT, INCOMPAT_NONLINEAR (verifying sequential alpha-spending & earned quiet!)
#include "cf2_medium.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace cf2;

static void apply_rot(const float* in, float* out, const float* center,
                      int p0, int np, float ang) {
    for (int i = 0; i < D; ++i) out[i] = in[i];
    float ca = std::cos(ang), sa = std::sin(ang);
    for (int p = p0; p < p0 + np && 2 * p + 1 < D; ++p) {
        float dx0 = in[2 * p] - center[2 * p];
        float dx1 = in[2 * p + 1] - center[2 * p + 1];
        out[2 * p]     = center[2 * p]     + ca * dx0 - sa * dx1;
        out[2 * p + 1] = center[2 * p + 1] + sa * dx0 + ca * dx1;
    }
}

struct ArmResult {
    double mse_D = 0.0;
    double mse_E = 0.0;
    int rnds = 0;
    uint64_t comp_spawns = 0;
    uint64_t stage2_spawns = 0;
    uint64_t comp_confirmed = 0;
    int final_q = 0;
};

static double eval_prospective_mse(const ContinuumF2& med, const std::vector<std::vector<float>>& X,
                                   const std::vector<std::vector<float>>& Y) {
    HostSnapshot hs = med.snapshot_ro();
    double s = 0.0;
    for (size_t i = 0; i < X.size(); ++i) {
        auto pf = ContinuumF2::forecast_from_snapshot_ro(hs, X[i].data());
        s += vdist2(pf.pred_map, Y[i].data()) / (double)D;
    }
    return s / (double)X.size();
}

int main(int argc, char** argv) {
    int gpu = 0;
    int n_seeds = 16;
    std::string out_json = "docs/campaign15_evidence/c15_exp1_generative_causality.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) n_seeds = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
    }
    cudaSetDevice(gpu);
    std::printf("=== Campaign 15 Exp 1: Generative Causality in Pure Silence (gpu=%d, n=%d seeds) ===\n", gpu, n_seeds);

    const char* arm_names[5] = {"FULL_CF2", "NO_COMP_REUSE", "NO_COMP_SILENCE", "PASSIVE_ONLY", "NO_SILENCE"};
    ArmResult sum_r1a[5];
    int r1a_stage2_seeds[5] = {0};

    // --- REGIME 1A: Additive Depth-2 Unlock (A, B, C -> D=A+B -> E=A+B+C) ---
    for (int seed = 0; seed < n_seeds; ++seed) {
        std::mt19937 rng(155001u + seed * 101u);
        std::normal_distribution<float> nd(0.0f, 0.11f);
        std::normal_distribution<float> ud(0.0f, 1.0f);

        float c[5][D], dA[D], dB[D], dC[D];
        for (int k = 0; k < 5; ++k) {
            for (int i = 0; i < D; ++i) c[k][i] = 0.0f;
            c[k][k * 4] = 2.1f;
            c[k][k * 4 + 1] = 1.2f;
        }
        // Random orthogonal-ish displacement directions per seed
        for (int i = 0; i < D; ++i) {
            dA[i] = (i >= 24 && i < 32) ? (0.50f * (ud(rng) >= 0 ? 1.0f : -1.0f)) : 0.0f;
            dB[i] = (i >= 32 && i < 40) ? (0.50f * (ud(rng) >= 0 ? 1.0f : -1.0f)) : 0.0f;
            dC[i] = (i >= 40 && i < 48) ? (0.50f * (ud(rng) >= 0 ? 1.0f : -1.0f)) : 0.0f;
        }

        MediumConfig base_cfg;
        base_cfg.K = 128;
        base_cfg.new_chart_dist2 = 3.2f;
        base_cfg.seed = 155001u + seed;

        ContinuumF2 prefix(base_cfg);
        auto feed = [&](int reg, int n_obs, float aa, float ab, float ac) {
            for (int t = 0; t < n_obs; ++t) {
                float x[D], y[D];
                for (int i = 0; i < D; ++i) {
                    x[i] = c[reg][i] + nd(rng);
                    y[i] = x[i] + aa * dA[i] + ab * dB[i] + ac * dC[i] + 0.04f * nd(rng);
                }
                prefix.observe(x, y);
            }
        };
        feed(0, 36, 1, 0, 0);
        feed(1, 36, 0, 1, 0);
        feed(2, 36, 0, 0, 1);
        feed(3, 18, 1, 1, 0); // D = A + B
        feed(4, 13, 1, 1, 1); // E = A + B + C (brief exposure -> unconverged locally!)

        std::string ckpt = "/tmp/c15_exp1_prefix.cf02";
        prefix.save_checkpoint(ckpt);

        // Fresh held-out prospective evaluation sets for D and E
        std::vector<std::vector<float>> XD(16, std::vector<float>(D)), YD(16, std::vector<float>(D));
        std::vector<std::vector<float>> XE(16, std::vector<float>(D)), YE(16, std::vector<float>(D));
        for (int t = 0; t < 16; ++t) {
            for (int i = 0; i < D; ++i) {
                XD[t][i] = c[3][i] + nd(rng);
                YD[t][i] = XD[t][i] + dA[i] + dB[i] + 0.04f * nd(rng);
                XE[t][i] = c[4][i] + nd(rng);
                YE[t][i] = XE[t][i] + dA[i] + dB[i] + dC[i] + 0.04f * nd(rng);
            }
        }

        for (int arm = 0; arm < 5; ++arm) {
            ContinuumF2 sib(base_cfg);
            sib.load_checkpoint(ckpt);
            if (arm == 1) sib.cfg.enable_comp_reuse = false;
            if (arm == 2) sib.cfg.enable_comp_silence = false;

            int rnds = 0;
            if (arm <= 2) {
                while (rnds < 20 && sib.step_endogenous() > 0) rnds++;
                sib.observe_physical_time(30.0f);
            } else if (arm == 3) {
                // PASSIVE_ONLY: equalized 30s passive physical time, 0 endogenous rounds
                sib.observe_physical_time(30.0f);
            }
            // arm == 4: NO_SILENCE (0 rounds, 0s)

            double mD = eval_prospective_mse(sib, XD, YD);
            double mE = eval_prospective_mse(sib, XE, YE);
            LiveStats st_sil = sib.stats_ro();
            uint64_t i50_c = 0;

            // Fresh prospective I50 external confirmation on FULL_CF2
            if (arm == 0) {
                for (int t = 0; t < 6; ++t) sib.observe(XD[t].data(), YD[t].data());
                for (int t = 0; t < 6; ++t) sib.observe(XE[t].data(), YE[t].data());
                i50_c = sib.stats_ro().comp_confirmed;
            }

            sum_r1a[arm].mse_D += mD;
            sum_r1a[arm].mse_E += mE;
            sum_r1a[arm].rnds += rnds;
            sum_r1a[arm].comp_spawns += st_sil.comp_spawns;
            sum_r1a[arm].stage2_spawns += st_sil.comp_stage2_spawns;
            sum_r1a[arm].comp_confirmed += i50_c;
            sum_r1a[arm].final_q += st_sil.active_queue_len;
            if (st_sil.comp_stage2_spawns >= 1) r1a_stage2_seeds[arm]++;
        }
    }

    std::printf("\n--- Regime 1A: Additive Depth-2 Unlock (A,B,C -> D=A+B -> E=A+B+C, n=%d) ---\n", n_seeds);
    for (int arm = 0; arm < 5; ++arm) {
        std::printf("  %-16s | D_MSE=%.5f E_MSE=%.5f | comp=%.2f stage2=%.2f (%2d/%2d seeds) | I50_conf=%.2f | rnds=%.2f q=%d\n",
            arm_names[arm], sum_r1a[arm].mse_D / n_seeds, sum_r1a[arm].mse_E / n_seeds,
            (double)sum_r1a[arm].comp_spawns / n_seeds, (double)sum_r1a[arm].stage2_spawns / n_seeds,
            r1a_stage2_seeds[arm], n_seeds, (double)sum_r1a[arm].comp_confirmed / n_seeds,
            (double)sum_r1a[arm].rnds / n_seeds, sum_r1a[arm].final_q);
    }

    // --- REGIME 1B: Non-Additive Sequential Rotation Composition (R_B o R_A) ---
    int r1b_full_disc = 0, r1b_seq_chosen = 0;
    double r1b_mse_full = 0.0, r1b_mse_nosil = 0.0;
    for (int seed = 0; seed < n_seeds; ++seed) {
        std::mt19937 rng(156001u + seed * 131u);
        std::normal_distribution<float> nd(0.0f, 0.20f);
        float c[3][D];
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < D; ++i) c[k][i] = 0.0f;
            c[k][k * 4] = 2.6f;
        }
        MediumConfig cfg; cfg.K = 128; cfg.new_chart_dist2 = 5.0f; cfg.seed = 156001u + seed;
        ContinuumF2 med(cfg);
        auto feed_rot = [&](int reg, int n_obs, bool do_a, bool do_b) {
            for (int t = 0; t < n_obs; ++t) {
                float x[D], tmp[D], y[D];
                for (int i = 0; i < D; ++i) x[i] = c[reg][i] + ((i >= 16 && i < 32) ? nd(rng) : 0.04f * nd(rng));
                for (int i = 0; i < D; ++i) tmp[i] = x[i];
                if (do_a) apply_rot(x, tmp, c[reg], 8, 4, 0.85f);
                for (int i = 0; i < D; ++i) y[i] = tmp[i];
                if (do_b) apply_rot(tmp, y, c[reg], 10, 4, -0.85f); // overlapping planes -> non-commutative!
                med.observe(x, y);
            }
        };
        feed_rot(0, 60, true, false);
        feed_rot(1, 60, false, true);
        feed_rot(2, 18, true, true); // D = R_B o R_A

        std::vector<std::vector<float>> XD(16, std::vector<float>(D)), YD(16, std::vector<float>(D));
        for (int t = 0; t < 16; ++t) {
            float tmp[D];
            for (int i = 0; i < D; ++i) XD[t][i] = c[2][i] + ((i >= 16 && i < 32) ? nd(rng) : 0.04f * nd(rng));
            apply_rot(XD[t].data(), tmp, c[2], 8, 4, 0.85f);
            apply_rot(tmp, YD[t].data(), c[2], 10, 4, -0.85f);
        }
        r1b_mse_nosil += eval_prospective_mse(med, XD, YD);
        int r = 0; while (r < 12 && med.step_endogenous() > 0) r++;
        r1b_mse_full += eval_prospective_mse(med, XD, YD);
        HostSnapshot hs = med.snapshot_ro();
        if (hs.comp_spawns >= 1) r1b_full_disc++;
        for (int k = 0; k < hs.K; ++k)
            if (hs.role[k] == ROLE_COMP_OP && hs.comp_mode[k] == COMP_SEQUENTIAL) { r1b_seq_chosen++; break; }
    }
    std::printf("\n--- Regime 1B: Non-Additive Sequential Rotation Composition (R_B o R_A, n=%d) ---\n", n_seeds);
    std::printf("  NO_SILENCE MSE=%.5f -> FULL_CF2 MSE=%.5f | discovered=%d/%d | COMP_SEQUENTIAL chosen=%d/%d\n",
        r1b_mse_nosil / n_seeds, r1b_mse_full / n_seeds, r1b_full_disc, n_seeds, r1b_seq_chosen, n_seeds);

    // --- THREE CALIBRATED NULLS (NOISY_TV, FLAT, INCOMPAT_NONLINEAR) ---
    const char* null_names[3] = {"NOISY_TV_NULL", "FLAT_NULL", "INCOMPAT_NONLINEAR_NULL"};
    int null_fp[3] = {0}, null_q[3] = {0};
    double null_rnds[3] = {0};
    for (int nc = 0; nc < 3; ++nc) {
        for (int seed = 0; seed < n_seeds; ++seed) {
            std::mt19937 rng(157001u + nc * 1000u + seed * 73u);
            std::normal_distribution<float> nd(0.0f, 0.11f);
            float c[4][D], dA[D], dB[D];
            for (int k = 0; k < 4; ++k) { for (int i = 0; i < D; ++i) c[k][i] = 0.0f; c[k][k * 4] = 2.1f; }
            for (int i = 0; i < D; ++i) {
                dA[i] = (i >= 24 && i < 32) ? 0.50f : 0.0f;
                dB[i] = (i >= 32 && i < 40) ? 0.50f : 0.0f;
            }
            MediumConfig cfg; cfg.K = 128; cfg.new_chart_dist2 = 3.2f; cfg.seed = 157001u + nc * 100 + seed;
            ContinuumF2 med(cfg);
            for (int t = 0; t < 36; ++t) {
                float x[D], y[D];
                for (int i = 0; i < D; ++i) { x[i] = c[0][i] + nd(rng); y[i] = x[i] + dA[i] + 0.04f * nd(rng); }
                med.observe(x, y);
            }
            for (int t = 0; t < 36; ++t) {
                float x[D], y[D];
                for (int i = 0; i < D; ++i) { x[i] = c[1][i] + nd(rng); y[i] = x[i] + dB[i] + 0.04f * nd(rng); }
                med.observe(x, y);
            }
            for (int t = 0; t < 20; ++t) {
                float x[D], y[D];
                for (int i = 0; i < D; ++i) {
                    x[i] = c[2][i] + nd(rng);
                    if (nc == 0) y[i] = x[i] + 1.8f * nd(rng); // NOISY_TV
                    else if (nc == 1) y[i] = x[i] + 0.02f * nd(rng); // FLAT
                    else y[i] = x[i] + ((i == 50) ? 0.8f * std::sin(4.0f * (x[2] - c[2][2])) : 0.0f) + 0.04f * nd(rng);
                }
                med.observe(x, y);
            }
            int r = 0; while (r < 12 && med.step_endogenous() > 0) r++;
            LiveStats st = med.stats_ro();
            if (st.comp_spawns > 0) null_fp[nc]++;
            null_q[nc] += st.active_queue_len;
            null_rnds[nc] += r;
        }
    }
    std::printf("\n--- Calibrated Null Controls (Sequential Alpha-Spending + Earned Quiet, n=%d) ---\n", n_seeds);
    for (int nc = 0; nc < 3; ++nc) {
        std::printf("  %-24s | FalseComp=%2d/%2d | mean_rnds=%.2f | final_q=%d\n",
            null_names[nc], null_fp[nc], n_seeds, null_rnds[nc] / n_seeds, null_q[nc]);
    }

    // Write structured JSON evidence
    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c15_exp1_generative_causality\",\n  \"n_seeds\": " << n_seeds << ",\n";
    jf << "  \"regime_1a_additive_depth2\": {\n";
    for (int arm = 0; arm < 5; ++arm) {
        jf << "    \"" << arm_names[arm] << "\": {\"mse_D\": " << sum_r1a[arm].mse_D / n_seeds
           << ", \"mse_E\": " << sum_r1a[arm].mse_E / n_seeds
           << ", \"comp_spawns\": " << (double)sum_r1a[arm].comp_spawns / n_seeds
           << ", \"stage2_spawns\": " << (double)sum_r1a[arm].stage2_spawns / n_seeds
           << ", \"stage2_seeds\": " << r1a_stage2_seeds[arm]
           << ", \"i50_confirmed\": " << (double)sum_r1a[arm].comp_confirmed / n_seeds
           << ", \"mean_rnds\": " << (double)sum_r1a[arm].rnds / n_seeds
           << ", \"final_q\": " << sum_r1a[arm].final_q << "}" << (arm < 4 ? ",\n" : "\n");
    }
    jf << "  },\n  \"regime_1b_sequential_rot\": {\"nosil_mse\": " << r1b_mse_nosil / n_seeds
       << ", \"full_mse\": " << r1b_mse_full / n_seeds
       << ", \"discovered\": " << r1b_full_disc << ", \"seq_chosen\": " << r1b_seq_chosen << "},\n";
    jf << "  \"calibrated_nulls\": {\n";
    for (int nc = 0; nc < 3; ++nc) {
        jf << "    \"" << null_names[nc] << "\": {\"false_comp\": " << null_fp[nc]
           << ", \"mean_rnds\": " << null_rnds[nc] / n_seeds
           << ", \"final_q\": " << null_q[nc] << "}" << (nc < 2 ? ",\n" : "\n");
    }
    jf << "  }\n}\n";
    std::printf("Wrote %s\n", out_json.c_str());
    return 0;
}
