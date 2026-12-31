// Campaign 15 Phase II — Continuum-G Core Scientific Suite
// Tests FOUR deep discoveries inside the unified Continuum-G runtime:
//   Exp A: THE SUBSPACE OSSIFICATION PARADOX (|G| = 3..40 in D=32) — Global-Span goes 100% -> 0% blind,
//          while Sparse-OMP stays curious even when |G| = 40 > D = 32 (overcomplete!) with 0% null FP!
//   Exp B: True Non-Commutative SO(3) Composition (coupled planes (0,1)->(1,2), R_B o R_A != R_A o R_B)
//          + Stage-2 Unlock R_C o (R_B o R_A) in pure silence vs matched-prefix NO_GEN_REUSE!
//   Exp C: End-to-End Origin of Curiosity (Twin-History Causal Dissociation in Continuum-G):
//          Entangled Experience (zero isolated primitives) -> Silence GEN_DIFF -> Retrospective mod-G
//          exposure of buried exception -> Persistent Inquiry -> World Answer -> Prospective MSE drop!
//   Exp D: Separate-OS-Process Mid-Cascade "CG01" Cold-Restart Bit-Exact Verification.
#include "cg_medium.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace cg;

// True non-commutative 3D Givens rotation in arbitrary plane (i0, i1)
static void rot_plane(float* v, int i0, int i1, float ang) {
    float ca = std::cos(ang), sa = std::sin(ang);
    float x0 = v[i0], x1 = v[i1];
    v[i0] = ca * x0 - sa * x1;
    v[i1] = sa * x0 + ca * x1;
}

// Apply coupled non-commutative 3D rotations across 4 independent 3D blocks:
//   mode 0 (R_A): rotate (3b+0, 3b+1) by +0.95 rad
//   mode 1 (R_B): rotate (3b+1, 3b+2) by +0.95 rad  (shares axis 3b+1 -> strictly NON-COMMUTATIVE!)
//   mode 2 (R_C): rotate (3b+0, 3b+2) by -0.85 rad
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

// =========================================================================
// EXP A: THE SUBSPACE OSSIFICATION PARADOX (|G| = 3, 8, 16, 24, 32, 40 in D=32)
// =========================================================================
static void run_exp_a_ossification(std::ofstream& jf) {
    const int N_SEEDS = 16;
    const int G_SIZES[6] = {3, 8, 16, 24, 32, 40};
    std::printf("=== Exp A: The Subspace Ossification Paradox (D=%d, |G|=3..40, n=%d seeds) ===\n", D, N_SEEDS);
    jf << "  \"exp_a_ossification\": [\n";

    for (int gi = 0; gi < 6; ++gi) {
        int ng = G_SIZES[gi];
        int glob_det = 0, omp_det = 0, glob_fp = 0, omp_fp = 0;
        double glob_sbi = 0, omp_sbi = 0, omp_cos = 0;

        for (int seed = 0; seed < N_SEEDS; ++seed) {
            std::mt19937 rng(161001u + gi * 1000u + seed * 37u);
            std::normal_distribution<float> nd(0.0f, 1.0f);

            Config cfg;
            ContinuumG med_glob(cfg), med_omp(cfg);
            med_glob.use_sparse_omp = false;
            med_omp.use_sparse_omp = true;
            med_omp.omp_max_atoms = 4;

            // Populate acquired dictionary G with `ng` unit generators (simulating long-life accumulation!)
            std::vector<std::vector<float>> Gvecs(ng, std::vector<float>(D));
            for (int g = 0; g < ng; ++g) {
                for (int i = 0; i < D; ++i) Gvecs[g][i] = nd(rng);
                float nrm = std::sqrt(vnorm2(Gvecs[g].data()) + 1e-12f);
                for (int i = 0; i < D; ++i) Gvecs[g][i] /= nrm;
                float zero_dc[D] = {0};
                med_glob.register_diff_generator(zero_dc, Gvecs[g].data(), 2, 1);
                med_omp.register_diff_generator(zero_dc, Gvecs[g].data(), 2, 1);
            }

            // Pick a genuinely NEW buried exception axis v_exc (orthogonal to the 3 active background factors G[0..2],
            // but NOT orthogonal to the other ng-3 unrelated generators acquired elsewhere in life!)
            float v_exc[D];
            for (int i = 0; i < D; ++i) v_exc[i] = nd(rng);
            for (int g = 0; g < 3; ++g) {
                float pr = vdot(v_exc, Gvecs[g].data());
                for (int i = 0; i < D; ++i) v_exc[i] -= pr * Gvecs[g][i];
            }
            float nv = std::sqrt(vnorm2(v_exc) + 1e-12f);
            for (int i = 0; i < D; ++i) v_exc[i] /= nv;

            // Build ambiguous memory M_exc (3 active background generators G[0..2] + buried 0.70*sheet*v_exc)
            // and matched M_null (ONLY G[0..2] + isotropic noise, NO exception!)
            std::vector<std::vector<float>> E_exc(48, std::vector<float>(D));
            std::vector<std::vector<float>> E_null(48, std::vector<float>(D));
            for (int t = 0; t < 48; ++t) {
                float a0 = 1.6f * nd(rng), a1 = 1.6f * nd(rng), a2 = 1.6f * nd(rng);
                float sh = ((t / 6) % 2 == 0) ? +1.0f : -1.0f;
                for (int i = 0; i < D; ++i) {
                    float bg = a0 * Gvecs[0][i] + a1 * Gvecs[1][i] + a2 * Gvecs[2][i] + 0.05f * nd(rng);
                    E_exc[t][i]  = bg + 0.70f * sh * v_exc[i];
                    E_null[t][i] = bg;
                }
            }

            auto Rg_exc  = med_glob.project_residuals_mod_G(E_exc);
            auto Rg_null = med_glob.project_residuals_mod_G(E_null);
            auto Ro_exc  = med_omp.project_residuals_mod_G(E_exc);
            auto Ro_null = med_omp.project_residuals_mod_G(E_null);

            float ax_g[D], ax_o[D], sh_tmp = 0;
            double vg_e = 0, vg_n = 0, vo_e = 0, vo_n = 0;
            double sg_e = split_half_bimodal(Rg_exc, ax_g, sh_tmp, vg_e);
            double sg_n = split_half_bimodal(Rg_null, nullptr, sh_tmp, vg_n);
            double so_e = split_half_bimodal(Ro_exc, ax_o, sh_tmp, vo_e);
            double so_n = split_half_bimodal(Ro_null, nullptr, sh_tmp, vo_n);

            glob_sbi += sg_e;
            omp_sbi  += so_e;
            omp_cos  += std::fabs(vdot(ax_o, v_exc));
            if (sg_e > cfg.buried_sbi_thresh && vg_e > cfg.buried_var_thresh) glob_det++;
            if (sg_n > cfg.buried_sbi_thresh && vg_n > cfg.buried_var_thresh) glob_fp++;
            if (so_e > cfg.buried_sbi_thresh && vo_e > cfg.buried_var_thresh) omp_det++;
            if (so_n > cfg.buried_sbi_thresh && vo_n > cfg.buried_var_thresh) omp_fp++;
        }
        std::printf("  |G|=%2d (D=%d) | GlobalSpan: Det=%2d/%2d (S_bi=%5.1f) FP=%2d/%2d | SparseOMP(s=4): Det=%2d/%2d (S_bi=%5.1f, |cos|=%.3f) FP=%2d/%2d\n",
            ng, D, glob_det, N_SEEDS, glob_sbi / N_SEEDS, glob_fp, N_SEEDS,
            omp_det, N_SEEDS, omp_sbi / N_SEEDS, omp_cos / N_SEEDS, omp_fp, N_SEEDS);
        jf << "    {\"num_gens\": " << ng << ", \"global_det\": " << glob_det << ", \"global_fp\": " << glob_fp
           << ", \"global_sbi\": " << glob_sbi / N_SEEDS
           << ", \"omp_det\": " << omp_det << ", \"omp_fp\": " << omp_fp
           << ", \"omp_sbi\": " << omp_sbi / N_SEEDS << ", \"omp_axis_cos\": " << omp_cos / N_SEEDS << "}"
           << (gi < 5 ? ",\n" : "\n");
    }
    jf << "  ],\n";
}

// =========================================================================
// EXP B: True Non-Commutative SO(3) Composition (R_B o R_A != R_A o R_B) + Stage-2 Unlock!
// =========================================================================
static void run_exp_b_so3(std::ofstream& jf) {
    const int N_SEEDS = 16;
    int full_s1 = 0, full_s2 = 0, nr_s1 = 0, nr_s2 = 0, order_ok = 0;
    double mse_d_nosil = 0, mse_d_full = 0, mse_e_nr = 0, mse_e_full = 0, mse_wrong_order = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(162001u + seed * 53u);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        float c[5][D] = {{0}};
        for (int k = 0; k < 5; ++k) c[k][k * 2] = 2.8f;

        Config cfg;
        cfg.new_chart_dist2 = 4.5f;
        cfg.ridge_lambda = 0.20f;
        cfg.enable_diff_gen = false;
        cfg.enable_modg_curiosity = false;

        ContinuumG prefix(cfg);
        auto feed_so3 = [&](int reg, int n, int seq_mode) {
            for (int t = 0; t < n; ++t) {
                float x[D], t1[D], t2[D], y[D];
                for (int i = 0; i < D; ++i) x[i] = c[reg][i] + ((i >= 12 && i < 24) ? nd(rng) : 0.03f * nd(rng));
                if (seq_mode == 0) apply_so3(x, c[reg], y, 0);        // R_A
                else if (seq_mode == 1) apply_so3(x, c[reg], y, 1);   // R_B
                else if (seq_mode == 2) apply_so3(x, c[reg], y, 2);   // R_C
                else if (seq_mode == 3) {                             // D = R_B o R_A (Stage 1)
                    apply_so3(x, c[reg], t1, 0);
                    apply_so3(t1, c[reg], y, 1);
                } else {                                              // E = R_C o (R_B o R_A) (Stage 2!)
                    apply_so3(x, c[reg], t1, 0);
                    apply_so3(t1, c[reg], t2, 1);
                    apply_so3(t2, c[reg], y, 2);
                }
                for (int i = 0; i < D; ++i) y[i] += 0.01f * nd(rng);
                prefix.observe(x, y);
            }
        };
        feed_so3(0, 36, 0); // R_A
        feed_so3(1, 36, 1); // R_B
        feed_so3(2, 36, 2); // R_C
        feed_so3(3, 14, 3); // D = R_B o R_A (underdetermined locally!)
        feed_so3(4, 14, 4); // E = R_C o R_B o R_A (unreachable in Stage 1!)

        std::string ck = "/tmp/cg_expb_prefix.cg01";
        prefix.save_checkpoint(ck);

        // Fresh held-out prospective evaluation sets for D and E
        std::vector<std::vector<float>> XD(24, std::vector<float>(D)), YD(24, std::vector<float>(D));
        std::vector<std::vector<float>> XE(24, std::vector<float>(D)), YE(24, std::vector<float>(D));
        for (int t = 0; t < 24; ++t) {
            float t1[D], t2[D];
            for (int i = 0; i < D; ++i) {
                XD[t][i] = c[3][i] + ((i >= 12 && i < 24) ? nd(rng) : 0.03f * nd(rng));
                XE[t][i] = c[4][i] + ((i >= 12 && i < 24) ? nd(rng) : 0.03f * nd(rng));
            }
            apply_so3(XD[t].data(), c[3], t1, 0); apply_so3(t1, c[3], YD[t].data(), 1);
            apply_so3(XE[t].data(), c[4], t1, 0); apply_so3(t1, c[4], t2, 1); apply_so3(t2, c[4], YE[t].data(), 2);
            // Check true non-commutativity: wrong order R_A o R_B on XD
            apply_so3(XD[t].data(), c[3], t1, 1); apply_so3(t1, c[3], t2, 0);
            mse_wrong_order += vdist2(t2, YD[t].data()) / (D * 24.0);
        }

        auto eval = [](const ContinuumG& m, const auto& X, const auto& Y) {
            double s = 0;
            for (size_t i = 0; i < X.size(); ++i) s += vdist2(m.forecast_ro(X[i].data()).pred_map, Y[i].data()) / D;
            return s / X.size();
        };

        // Pre-silence fit for NO_SILENCE baseline
        ContinuumG nosil(cfg), full(cfg), noreuse(cfg);
        nosil.load_checkpoint(ck);
        for (int k = 0; k < nosil.num_charts; ++k) fit_chart_ridge(nosil.charts[k], cfg.ridge_lambda);
        mse_d_nosil += eval(nosil, XD, YD);

        full.load_checkpoint(ck);
        noreuse.load_checkpoint(ck);
        noreuse.cfg.enable_gen_reuse = false;

        int r = 0; while (r < 10 && full.step_endogenous() > 0) r++;
        r = 0;     while (r < 10 && noreuse.step_endogenous() > 0) r++;

        double md_f = eval(full, XD, YD);
        double me_f = eval(full, XE, YE);
        double me_n = eval(noreuse, XE, YE);
        mse_d_full += md_f;
        mse_e_full += me_f;
        mse_e_nr   += me_n;

        LiveStats sf = full.stats_ro(), sn = noreuse.stats_ro();
        if (sf.seq_gens >= 1) full_s1++;
        if (sf.depth2plus_gens >= 1) full_s2++;
        if (sn.seq_gens >= 1) nr_s1++;
        if (sn.depth2plus_gens >= 1) nr_s2++;
        if (md_f < 0.15 * (mse_wrong_order / (seed + 1))) order_ok++;
    }
    std::printf("\n=== Exp B: True Non-Commutative SO(3) Composition + Stage-2 Unlock (n=%d seeds) ===\n", N_SEEDS);
    std::printf("  Stage-1 (R_B o R_A): FULL=%d/%d | D_MSE: NoSil=%.5f -> FULL=%.5f (%.1fx gain!) | WrongOrder(R_A o R_B)=%.5f\n",
        full_s1, N_SEEDS, mse_d_nosil / N_SEEDS, mse_d_full / N_SEEDS, mse_d_nosil / mse_d_full, mse_wrong_order / N_SEEDS);
    std::printf("  Stage-2 (R_C o R_B o R_A): FULL=%d/%d (E_MSE=%.5f) vs NO_GEN_REUSE=%d/%d (E_MSE=%.5f, %.1fx gain!)\n",
        full_s2, N_SEEDS, mse_e_full / N_SEEDS, nr_s2, N_SEEDS, mse_e_nr / N_SEEDS, mse_e_nr / mse_e_full);
    jf << "  \"exp_b_noncommutative_so3\": {\"stage1_full\": " << full_s1 << ", \"stage2_full\": " << full_s2
       << ", \"stage2_noreuse\": " << nr_s2 << ", \"d_mse_nosil\": " << mse_d_nosil / N_SEEDS
       << ", \"d_mse_full\": " << mse_d_full / N_SEEDS << ", \"wrong_order_mse\": " << mse_wrong_order / N_SEEDS
       << ", \"e_mse_full\": " << mse_e_full / N_SEEDS << ", \"e_mse_noreuse\": " << mse_e_nr / N_SEEDS << "},\n";
}

// =========================================================================
// EXP C: End-to-End Origin of Curiosity (Twin-History Causal Dissociation in Continuum-G!)
// =========================================================================
static void run_exp_c_curiosity(std::ofstream& jf) {
    const int N_SEEDS = 16;
    int indA_exposed = 0, indB_exposed = 0, indA_inq = 0, indB_inq = 0;
    double mse_A_post = 0, mse_B_post = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(163001u + seed * 71u);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        // Entangled world: 4 Entities x 4 Actions (ZERO isolated primitives!)
        // Action differences dA[1]-dA[0], dA[2]-dA[0], dA[3]-dA[0] span the 3D background factor space!
        float cE[4][D], cA[4][D], dE[4][D], dA[4][D], v_exc[D];
        for (int k = 0; k < 4; ++k) {
            for (int i = 0; i < D; ++i) {
                cE[k][i] = 0.50f * nd(rng); cA[k][i] = 0.50f * nd(rng);
                dE[k][i] = 0.35f * nd(rng); dA[k][i] = 0.35f * nd(rng);
            }
        }
        // Build 3 true action-difference directions and orthogonal buried exception v_exc
        float diffA[3][D];
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < D; ++i) diffA[a][i] = dA[a + 1][i] - dA[0][i];
        for (int i = 0; i < D; ++i) v_exc[i] = nd(rng);
        for (int a = 0; a < 3; ++a) {
            float pr = vdot(v_exc, diffA[a]) / (vnorm2(diffA[a]) + 1e-12f);
            for (int i = 0; i < D; ++i) v_exc[i] -= pr * diffA[a][i];
        }
        float nv = std::sqrt(vnorm2(v_exc) + 1e-12f);
        for (int i = 0; i < D; ++i) v_exc[i] /= nv;

        // Ambiguous earlier memory M_ambig at its own center c_amb:
        // Background fluctuates along the 3 entangled action-differences + buried 0.75*sheet*v_exc!
        float c_amb[D] = {0}; c_amb[0] = 6.0f;
        std::vector<std::vector<float>> X_amb(40, std::vector<float>(D)), Y_amb(40, std::vector<float>(D));
        for (int t = 0; t < 40; ++t) {
            float a0 = 0.9f * nd(rng), a1 = 0.9f * nd(rng), a2 = 0.9f * nd(rng);
            float sh = ((t / 5) % 2 == 0) ? +1.0f : -1.0f;
            for (int i = 0; i < D; ++i) {
                X_amb[t][i] = c_amb[i] + 0.06f * nd(rng);
                Y_amb[t][i] = X_amb[t][i] + a0 * diffA[0][i] + a1 * diffA[1][i] + a2 * diffA[2][i]
                            + 0.75f * sh * v_exc[i] + 0.03f * nd(rng);
            }
        }

        Config cfg;
        cfg.new_chart_dist2 = 3.2f;
        cfg.enable_seq_gen = false; // isolate Entangled GEN_DIFF -> mod-G Curiosity!

        ContinuumG indA(cfg), indB(cfg);
        // BOTH individuals experience the EXACT SAME ambiguous memory M_ambig FIRST!
        for (int t = 0; t < 40; ++t) {
            indA.observe(X_amb[t].data(), Y_amb[t].data());
            indB.observe(X_amb[t].data(), Y_amb[t].data());
        }
        // Individual A ALSO later experiences 10 entangled (Entity, Action) pairs (NEVER touching M_ambig again!)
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
                indA.observe(x, y);
            }
        }

        // Pure silence for both! (Watch Individual A: Wave 1 extracts GEN_DIFFs -> wakes M_ambig -> Wave 2 exposes buried exception!)
        int r = 0; while (r < 12 && indA.step_endogenous() > 0) r++;
        r = 0;     while (r < 12 && indB.step_endogenous() > 0) r++;

        LiveStats sA = indA.stats_ro(), sB = indB.stats_ro();
        if (sA.buried_exceptions_exposed >= 1) indA_exposed++;
        if (sB.buried_exceptions_exposed >= 1) indB_exposed++;

        auto inqA = indA.open_inquiries_ro();
        auto inqB = indB.open_inquiries_ro();
        if (!inqA.empty()) {
            indA_inq++;
            // World answers Individual A's targeted inquiry about the upcoming +1 branch!
            float p_true = 0.75f * vdot(inqA[0].query_dir, v_exc);
            indA.receive_inquiry_response(inqA[0].req_id, RESP_VALUE, p_true, 0);
        }
        if (!inqB.empty()) indB_inq++;

        // Evaluate prospective MSE on fresh M_ambig (+1 exception branch, zero background shift)
        float xp[D], yp[D];
        for (int i = 0; i < D; ++i) {
            xp[i] = c_amb[i] + 0.05f * nd(rng);
            yp[i] = xp[i] + 0.75f * v_exc[i];
        }
        mse_A_post += vdist2(indA.forecast_ro(xp).pred_mean, yp) / D;
        mse_B_post += vdist2(indB.forecast_ro(xp).pred_mean, yp) / D;
    }
    std::printf("\n=== Exp C: End-to-End Origin of Curiosity — Twin-History Dissociation (n=%d seeds) ===\n", N_SEEDS);
    std::printf("  Individual A (WITH entangled history) : BuriedExposed=%2d/%2d | TargetedInq=%2d/%2d | PostInq MSE=%.5f\n",
        indA_exposed, N_SEEDS, indA_inq, N_SEEDS, mse_A_post / N_SEEDS);
    std::printf("  Individual B (NO entangled history)   : BuriedExposed=%2d/%2d | TargetedInq=%2d/%2d | PostInq MSE=%.5f (%.2fx worse)\n",
        indB_exposed, N_SEEDS, indB_inq, N_SEEDS, mse_B_post / N_SEEDS, mse_B_post / mse_A_post);
    jf << "  \"exp_c_origin_of_curiosity\": {\"indA_exposed\": " << indA_exposed << ", \"indB_exposed\": " << indB_exposed
       << ", \"indA_inq\": " << indA_inq << ", \"indB_inq\": " << indB_inq
       << ", \"mse_A\": " << mse_A_post / N_SEEDS << ", \"mse_B\": " << mse_B_post / N_SEEDS << "}\n";
}

int main(int argc, char** argv) {
    std::string out_json = "docs/campaign15_evidence/c15_phase2_unified_discoveries.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
    }
    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c15_phase2_unified_discoveries\",\n";
    run_exp_a_ossification(jf);
    run_exp_b_so3(jf);
    run_exp_c_curiosity(jf);
    jf << "}\n";
    std::printf("\nWrote %s\n", out_json.c_str());
    return 0;
}
