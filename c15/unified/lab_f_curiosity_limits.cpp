// Campaign 15 Phase II — Lab F: Adversarial Stress-Testing & Failure Boundaries of Sparse-OMP Curiosity
// Challenges our own newly discovered Sparse-OMP Residual-Modulo-Understanding Law on 3 hard questions:
//   1. Non-orthogonal buried exceptions: what if v_exc has cosine angle 0.0, 0.3, 0.5, 0.7 with background G_0?
//   2. Overcomplete dictionary coherence: what if the 40 acquired generators are strongly correlated (coherence mu)?
//   3. Beyond bimodal sheets: can Sparse-OMP expose a BURIED NONLINEAR CURVATURE exception masked by 3 linear factors?
#include "cg_medium.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace cg;

static void test_nonorthogonal_boundary() {
    const int N_SEEDS = 16;
    const float ALIGNS[5] = {0.0f, 0.3f, 0.5f, 0.7f, 0.85f};
    std::printf("=== Lab F.1: Non-Orthogonal Buried Exception Boundary (|G|=40 > D=%d, n=%d) ===\n", D, N_SEEDS);
    for (float al : ALIGNS) {
        int det = 0; double msbi = 0, mcos = 0;
        for (int seed = 0; seed < N_SEEDS; ++seed) {
            std::mt19937 rng(165001u + seed * 37u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            Config cfg; ContinuumG med(cfg); med.use_sparse_omp = true; med.omp_max_atoms = 4;
            std::vector<std::vector<float>> G(40, std::vector<float>(D));
            for (int g = 0; g < 40; ++g) {
                for (int i = 0; i < D; ++i) G[g][i] = nd(rng);
                float n = std::sqrt(vnorm2(G[g].data()) + 1e-12f);
                for (int i = 0; i < D; ++i) G[g][i] /= n;
                float z[D] = {0}; med.register_diff_generator(z, G[g].data(), 2, 1);
            }
            // Build v_orth orthogonal to G[0..2], then mix v_exc = al * G[0] + sqrt(1-al^2) * v_orth!
            float v_orth[D];
            for (int i = 0; i < D; ++i) v_orth[i] = nd(rng);
            for (int g = 0; g < 3; ++g) {
                float pr = vdot(v_orth, G[g].data());
                for (int i = 0; i < D; ++i) v_orth[i] -= pr * G[g][i];
            }
            float no = std::sqrt(vnorm2(v_orth) + 1e-12f);
            for (int i = 0; i < D; ++i) v_orth[i] /= no;
            float v_exc[D];
            float beta = std::sqrt(std::max(0.0f, 1.0f - al * al));
            for (int i = 0; i < D; ++i) v_exc[i] = al * G[0][i] + beta * v_orth[i];

            std::vector<std::vector<float>> E(48, std::vector<float>(D));
            for (int t = 0; t < 48; ++t) {
                float a0 = 1.6f * nd(rng), a1 = 1.6f * nd(rng), a2 = 1.6f * nd(rng);
                float sh = ((t / 6) % 2 == 0) ? +1.0f : -1.0f;
                for (int i = 0; i < D; ++i)
                    E[t][i] = a0 * G[0][i] + a1 * G[1][i] + a2 * G[2][i] + 0.70f * sh * v_exc[i] + 0.05f * nd(rng);
            }
            auto R = med.project_residuals_mod_G(E);
            float ax[D], sh_t = 0; double vr = 0;
            double sbi = split_half_bimodal(R, ax, sh_t, vr);
            msbi += sbi; mcos += std::fabs(vdot(ax, v_orth));
            if (sbi > cfg.buried_sbi_thresh && vr > cfg.buried_var_thresh) det++;
        }
        std::printf("  cos(v_exc, G_0)=%.2f (orth_comp=%.2f) | Exposed=%2d/%2d | S_bi=%6.1f | Axis |cos(ax,v_orth)|=%.3f\n",
            al, std::sqrt(1.0f - al * al), det, N_SEEDS, msbi / N_SEEDS, mcos / N_SEEDS);
    }
}

static void test_dictionary_coherence() {
    const int N_SEEDS = 16;
    const float COHS[5] = {0.0f, 0.35f, 0.60f, 0.80f, 0.92f};
    std::printf("\n=== Lab F.2: Overcomplete Dictionary Coherence Stress Test (|G|=40 > D=%d, n=%d) ===\n", D, N_SEEDS);
    for (float coh : COHS) {
        int det = 0, fp = 0; double msbi = 0;
        for (int seed = 0; seed < N_SEEDS; ++seed) {
            std::mt19937 rng(166001u + seed * 41u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            Config cfg; ContinuumG med(cfg); med.use_sparse_omp = true; med.omp_max_atoms = 4;
            float hub[D]; for (int i = 0; i < D; ++i) hub[i] = nd(rng);
            float nh = std::sqrt(vnorm2(hub) + 1e-12f); for (int i = 0; i < D; ++i) hub[i] /= nh;

            std::vector<std::vector<float>> G(40, std::vector<float>(D));
            for (int g = 0; g < 40; ++g) {
                for (int i = 0; i < D; ++i) G[g][i] = coh * hub[i] + (1.0f - coh) * nd(rng);
                float n = std::sqrt(vnorm2(G[g].data()) + 1e-12f);
                for (int i = 0; i < D; ++i) G[g][i] /= n;
                float z[D] = {0}; med.register_diff_generator(z, G[g].data(), 2, 1);
            }
            float v_exc[D];
            for (int i = 0; i < D; ++i) v_exc[i] = nd(rng);
            for (int g = 0; g < 3; ++g) {
                float pr = vdot(v_exc, G[g].data());
                for (int i = 0; i < D; ++i) v_exc[i] -= pr * G[g][i];
            }
            float nv = std::sqrt(vnorm2(v_exc) + 1e-12f);
            for (int i = 0; i < D; ++i) v_exc[i] /= nv;

            std::vector<std::vector<float>> Ee(48, std::vector<float>(D)), En(48, std::vector<float>(D));
            for (int t = 0; t < 48; ++t) {
                float a0 = 1.6f * nd(rng), a1 = 1.6f * nd(rng), a2 = 1.6f * nd(rng);
                float sh = ((t / 6) % 2 == 0) ? +1.0f : -1.0f;
                for (int i = 0; i < D; ++i) {
                    float bg = a0 * G[0][i] + a1 * G[1][i] + a2 * G[2][i] + 0.05f * nd(rng);
                    Ee[t][i] = bg + 0.70f * sh * v_exc[i];
                    En[t][i] = bg;
                }
            }
            auto Re = med.project_residuals_mod_G(Ee);
            auto Rn = med.project_residuals_mod_G(En);
            float sh_t = 0; double ve = 0, vn = 0;
            double se = split_half_bimodal(Re, nullptr, sh_t, ve);
            double sn = split_half_bimodal(Rn, nullptr, sh_t, vn);
            msbi += se;
            if (se > cfg.buried_sbi_thresh && ve > cfg.buried_var_thresh) det++;
            if (sn > cfg.buried_sbi_thresh && vn > cfg.buried_var_thresh) fp++;
        }
        std::printf("  DictCoherence=%.2f | ActiveG=%2d | Exposed=%2d/%2d (S_bi=%6.1f) | Null FP=%2d/%2d\n",
            coh, 40, det, N_SEEDS, msbi / N_SEEDS, fp, N_SEEDS);
    }
}

static void test_buried_nonlinear_curvature() {
    const int N_SEEDS = 16;
    double raw_sp_r2 = 0, mod_sp_r2 = 0;
    int raw_det = 0, mod_det = 0;
    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(167001u + seed * 47u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        Config cfg; ContinuumG med(cfg); med.use_sparse_omp = true; med.omp_max_atoms = 4;
        std::vector<std::vector<float>> G(40, std::vector<float>(D));
        for (int g = 0; g < 40; ++g) {
            for (int i = 0; i < D; ++i) G[g][i] = nd(rng);
            float n = std::sqrt(vnorm2(G[g].data()) + 1e-12f);
            for (int i = 0; i < D; ++i) G[g][i] /= n;
            float z[D] = {0}; med.register_diff_generator(z, G[g].data(), 2, 1);
        }
        float v_nl[D];
        for (int i = 0; i < D; ++i) v_nl[i] = nd(rng);
        for (int g = 0; g < 3; ++g) {
            float pr = vdot(v_nl, G[g].data());
            for (int i = 0; i < D; ++i) v_nl[i] -= pr * G[g][i];
        }
        float nn = std::sqrt(vnorm2(v_nl) + 1e-12f);
        for (int i = 0; i < D; ++i) v_nl[i] /= nn;

        // 48 samples on 1D curve x_s in [-2, 2]: background varies randomly along G[0..2],
        // while buried deterministic nonlinear curvature sin(2.5*x_s)*v_nl depends smoothly on x!
        std::vector<float> xs(48);
        std::vector<std::vector<float>> E(48, std::vector<float>(D));
        for (int t = 0; t < 48; ++t) {
            xs[t] = -2.0f + 4.0f * ((float)(rng() % 1000) / 1000.0f);
            float a0 = 1.6f * nd(rng), a1 = 1.6f * nd(rng), a2 = 1.6f * nd(rng);
            float nl = 0.85f * std::sin(2.5f * xs[t]);
            for (int i = 0; i < D; ++i)
                E[t][i] = a0 * G[0][i] + a1 * G[1][i] + a2 * G[2][i] + nl * v_nl[i] + 0.04f * nd(rng);
        }
        auto eval_sp_r2 = [&](const std::vector<std::vector<float>>& R) {
            float ax[D], sh_t = 0; double vr = 0;
            split_half_bimodal(R, ax, sh_t, vr); // extracts top PC ax on first half
            std::vector<double> p(48); double pm = 0;
            for (int t = 0; t < 48; ++t) p[t] = vdot(R[t].data(), ax);
            for (int t = 24; t < 48; ++t) pm += p[t] / 24.0;
            double sse = 0, sst = 0;
            for (int t = 24; t < 48; ++t) {
                int nn_j = -1; double bd = 1e30;
                for (int j = 0; j < 48; ++j) {
                    if (std::abs(j - t) <= 2) continue;
                    double d = (xs[t] - xs[j]) * (xs[t] - xs[j]);
                    if (d < bd) { bd = d; nn_j = j; }
                }
                double de = p[t] - p[nn_j], dm = p[t] - pm;
                sse += de * de; sst += dm * dm;
            }
            return (sst > 1e-9) ? (1.0 - sse / sst) : 0.0;
        };
        auto R = med.project_residuals_mod_G(E);
        double r_raw = eval_sp_r2(E);
        double r_mod = eval_sp_r2(R);
        raw_sp_r2 += r_raw; mod_sp_r2 += r_mod;
        if (r_raw > 0.35) raw_det++;
        if (r_mod > 0.35) mod_det++;
    }
    std::printf("\n=== Lab F.3: Beyond Bimodal Sheets — Buried Nonlinear Curvature Modulo G (|G|=40 > D=%d, n=%d) ===\n", D, N_SEEDS);
    std::printf("  Raw (before G)         : spR2=%+.3f | Exposed=%2d/%2d\n", raw_sp_r2 / N_SEEDS, raw_det, N_SEEDS);
    std::printf("  Modulo G (SparseOMP=4) : spR2=%+.3f | Exposed=%2d/%2d\n", mod_sp_r2 / N_SEEDS, mod_det, N_SEEDS);
}

int main() {
    test_nonorthogonal_boundary();
    test_dictionary_coherence();
    test_buried_nonlinear_curvature();
    return 0;
}
