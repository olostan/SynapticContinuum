// SynapticContinuum V4 — Campaign 11 Wave 14D:
// Part A: Real Qwen3-Embedding-0.6B Prose Test of I120 (Continuous Reciprocal Metaplastic Law Coupling)
//         — zero synthetic physics, real 256D prose embeddings (REAL_LIN_PROSE vs REAL_CONJ_PROSE vs REAL_SHUF_PROSE)!
// Part B: Live V4SF v17 + "VC11" v2 Test of I118 (Endogenous Depth-1 -> Depth-2 Reflective Cascade
//         with Strict Settling to Genuine Earned Quiet, plus Depth-1-Only & Pure-Null Controls)!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "../runtime/significance_field.hpp"

using namespace v4;

namespace {

constexpr uint32_t D = 256u;

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != D || n == 0u) return false;
    out.resize(static_cast<size_t>(n) * D);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 4u));
    n_out = n;
    return !!f;
}

double dot_d(const float* a, const float* b, uint32_t dim = D) {
    double s = 0.0; for (uint32_t i = 0; i < dim; ++i) s += double(a[i]) * b[i]; return s;
}
double norm_d(const float* a, uint32_t dim = D) { return std::sqrt(std::max(0.0, dot_d(a, a, dim))); }
double cos_d(const float* a, const float* b, uint32_t dim = D) {
    double na = norm_d(a, dim), nb = norm_d(b, dim);
    return (na > 1e-12 && nb > 1e-12) ? (dot_d(a, b, dim) / (na * nb)) : 0.0;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-std::clamp(x, -12.0, 12.0))); }

// Low-rank real-prose evaluator: fits linear Stage-1 + optional interaction term controlled by continuous law lambda!
// Returns real split-half OOF cosine on actual Qwen3-Embedding-0.6B transitions!
double eval_real_prose_oof(const std::vector<float>& xp, const std::vector<float>& xc,
                           const std::vector<std::vector<float>>& U, // top-4 PCs of xp
                           const std::vector<float>& mu_x, const std::vector<float>& mu_d,
                           double beta_comp, double alpha_recruit, uint32_t start, uint32_t count) {
    // Stage-1 linear features: 4 PCs; Stage-2 interaction features: 6 pairwise products weighted by alpha_recruit*(1-beta_comp)
    const double int_gate = std::clamp((1.0 - beta_comp) * alpha_recruit * 2.5, 0.0, 1.0);
    constexpr int F = 10; // 4 linear + 6 pairwise
    const double ridge = 0.05 + 0.50 * beta_comp;
    uint32_t half = count / 2u;

    auto feat = [&](uint32_t idx) {
        double p[4];
        for (int k = 0; k < 4; ++k) {
            double s = 0.0;
            for (uint32_t d = 0; d < D; ++d) s += (xp[idx * D + d] - mu_x[d]) * U[k][d];
            p[k] = s;
        }
        std::vector<double> f(F, 0.0);
        for (int k = 0; k < 4; ++k) f[k] = p[k];
        int c = 4;
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j)
                f[c++] = int_gate * p[i] * p[j] * 4.0;
        return f;
    };

    // Solve (X^T X + ridge I) W = X^T Y on first half [start .. start+half)
    std::vector<double> A(F * F, 0.0), B(F * D, 0.0);
    for (int i = 0; i < F; ++i) A[i * F + i] = ridge;
    for (uint32_t t = 0; t < half; ++t) {
        uint32_t idx = start + t;
        auto f = feat(idx);
        for (int i = 0; i < F; ++i) {
            for (int j = 0; j < F; ++j) A[i * F + j] += f[i] * f[j];
            for (uint32_t d = 0; d < D; ++d) B[i * D + d] += f[i] * ((xc[idx * D + d] - xp[idx * D + d]) - mu_d[d]);
        }
    }
    // Gauss-Jordan invert F x F (F=10)
    for (int i = 0; i < F; ++i) {
        int piv = i;
        for (int r = i + 1; r < F; ++r) if (std::fabs(A[r * F + i]) > std::fabs(A[piv * F + i])) piv = r;
        if (piv != i) {
            for (int c = 0; c < F; ++c) std::swap(A[i * F + c], A[piv * F + c]);
            for (uint32_t d = 0; d < D; ++d) std::swap(B[i * D + d], B[piv * D + d]);
        }
        double dg = (std::fabs(A[i * F + i]) > 1e-12) ? A[i * F + i] : 1e-12;
        for (int c = 0; c < F; ++c) A[i * F + c] /= dg;
        for (uint32_t d = 0; d < D; ++d) B[i * D + d] /= dg;
        for (int r = 0; r < F; ++r) {
            if (r == i) continue;
            double fac = A[r * F + i];
            for (int c = 0; c < F; ++c) A[r * F + c] -= fac * A[i * F + c];
            for (uint32_t d = 0; d < D; ++d) B[r * D + d] -= fac * B[i * D + d];
        }
    }
    // Evaluate strictly held-out second half [start+half .. start+count)
    double sum_cos = 0.0;
    for (uint32_t t = half; t < count; ++t) {
        uint32_t idx = start + t;
        auto f = feat(idx);
        float pred[D]{}, targ[D]{};
        for (uint32_t d = 0; d < D; ++d) {
            double s = mu_d[d];
            for (int i = 0; i < F; ++i) s += f[i] * B[i * D + d];
            pred[d] = static_cast<float>(s);
            targ[d] = xc[idx * D + d] - xp[idx * D + d];
        }
        sum_cos += cos_d(pred, targ, D);
    }
    return sum_cos / (count - half);
}

SignificanceConfig make_c11_cfg() {
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c10_learned_epist_disp = true;
    cfg.c11_reflective = true;
    return cfg;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign11_evidence/wave14d_real_prose_i120_and_i118.json";
    const char* env_pdir = std::getenv("V4_C09_PROSE_DIR");
    const std::string pdir = (env_pdir && env_pdir[0] != '\0')
        ? (std::string(env_pdir).back() == '/' ? std::string(env_pdir) : std::string(env_pdir) + "/")
        : std::string("/mnt/work/v4_scratch/campaign09/real_prose_worlds/");

    std::vector<float> cp, cc, lp, lc, sp, sc;
    uint32_t n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0, n6 = 0;
    if (!load_bin_256(pdir + "conj_prev.bin", cp, n1) || !load_bin_256(pdir + "conj_curr.bin", cc, n2) ||
        !load_bin_256(pdir + "lin_prev.bin",  lp, n3) || !load_bin_256(pdir + "lin_curr.bin",  lc, n4) ||
        !load_bin_256(pdir + "shuf_prev.bin", sp, n5) || !load_bin_256(pdir + "shuf_curr.bin", sc, n6)) {
        std::cerr << "Missing prose binaries\n";
        return 1;
    }

    // ==================== PART A: Real-Prose I120 Metaplastic Law Coupling ====================
    // Unsupervised top-4 PCs on first 192 prose inputs
    std::vector<float> mu_x(D, 0.0f), mu_dc(D, 0.0f), mu_dl(D, 0.0f), mu_ds(D, 0.0f);
    for (uint32_t i = 0; i < 192u; ++i) {
        for (uint32_t d = 0; d < D; ++d) {
            mu_x[d]  += cp[i * D + d] / 192.0f;
            mu_dc[d] += (cc[i * D + d] - cp[i * D + d]) / 192.0f;
            mu_dl[d] += (lc[i * D + d] - lp[i * D + d]) / 192.0f;
            mu_ds[d] += (sc[i * D + d] - sp[i * D + d]) / 192.0f;
        }
    }
    std::vector<std::vector<float>> U(4, std::vector<float>(D, 0.0f));
    {
        std::mt19937 rp(2026u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int k = 0; k < 4; ++k) {
            for (uint32_t d = 0; d < D; ++d) U[k][d] = nd(rp);
            for (int it = 0; it < 20; ++it) {
                std::vector<double> acc(D, 0.0);
                for (uint32_t i = 0; i < 192u; ++i) {
                    double dp = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dp += (cp[i * D + d] - mu_x[d]) * U[k][d];
                    for (uint32_t d = 0; d < D; ++d) acc[d] += dp * (cp[i * D + d] - mu_x[d]);
                }
                for (uint32_t d = 0; d < D; ++d) U[k][d] = static_cast<float>(acc[d]);
                for (int p = 0; p < k; ++p) {
                    double pr = dot_d(U[k].data(), U[p].data());
                    for (uint32_t d = 0; d < D; ++d) U[k][d] -= static_cast<float>(pr) * U[p][d];
                }
                double nm = norm_d(U[k].data());
                for (uint32_t d = 0; d < D; ++d) U[k][d] /= static_cast<float>(nm + 1e-12);
            }
        }
    }

    // Train Twin A on REAL_LIN_PROSE and Twin B on REAL_CONJ_PROSE via continuous 3-factor OOF credit (n=16 seeds)
    constexpr int N_S = 16;
    double mean_beta_A = 0, mean_alpha_A = 0, mean_beta_B = 0, mean_alpha_B = 0;
    double mean_div = 0, mean_ho_B = 0, mean_ho_A = 0, mean_rest_shuf = 0;
    for (int seed = 0; seed < N_S; ++seed) {
        std::mt19937 rng(14400u + seed);
        std::normal_distribution<double> nd(0.0, 0.75);
        auto train_twin = [&](const std::vector<float>& xp, const std::vector<float>& xc, const std::vector<float>& md) {
            double theta[3][3]{}; // 3 laws [beta_comp, alpha_rec, gamma_rest] x [1, res, lp_ema]
            theta[2][0] = 1.2; theta[2][1] = -1.8; theta[2][2] = -2.2;
            double lam[3] = {0.5, 0.5, 0.2};
            double base_cos = eval_real_prose_oof(xp, xc, U, mu_x, md, 0.85, 0.0, 0u, 192u);
            double lp_ema = 0.0;
            for (int step = 0; step < 30; ++step) {
                double res_e = std::clamp(1.0 - base_cos, 0.0, 1.0);
                double m[3] = {1.0, res_e, lp_ema};
                double elig[3];
                for (int i = 0; i < 3; ++i) {
                    double z = theta[i][0] * m[0] + theta[i][1] * m[1] + theta[i][2] * m[2];
                    double mt = sigmoid(z), pt = sigmoid(z + nd(rng));
                    elig[i] = pt - mt;
                    lam[i] = 0.6 * lam[i] + 0.4 * pt;
                }
                double c_now = eval_real_prose_oof(xp, xc, U, mu_x, md, lam[0], lam[1], 0u, 192u);
                // Net OOF improvement over Stage-1 linear baseline (minus tiny complexity/activity cost when no gain!)
                double gain = (c_now - base_cos) * 15.0 - 0.04 * (1.0 - lam[2]);
                lp_ema = 0.7 * lp_ema + 0.3 * std::max(0.0, c_now - base_cos);
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        theta[i][j] = std::clamp(0.99 * theta[i][j] + 2.5 * gain * elig[i] * m[j], -4.0, 4.0);
            }
            std::vector<double> out(9);
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) out[i * 3 + j] = theta[i][j];
            return out;
        };
        auto thA = train_twin(lp, lc, mu_dl);
        auto thB = train_twin(cp, cc, mu_dc);

        // Probe BOTH twins read-only on the EXACT SAME unseen REAL_CONJ_PROSE held-out [192..240)!
        double m_probe[3] = {1.0, 0.45, 0.02};
        double lA[3], lB[3];
        for (int i = 0; i < 3; ++i) {
            lA[i] = sigmoid(thA[i * 3 + 0] * m_probe[0] + thA[i * 3 + 1] * m_probe[1] + thA[i * 3 + 2] * m_probe[2]);
            lB[i] = sigmoid(thB[i * 3 + 0] * m_probe[0] + thB[i * 3 + 1] * m_probe[1] + thB[i * 3 + 2] * m_probe[2]);
        }
        mean_beta_A += lA[0]; mean_alpha_A += lA[1];
        mean_beta_B += lB[0]; mean_alpha_B += lB[1];
        mean_div += std::sqrt((lA[0] - lB[0]) * (lA[0] - lB[0]) + (lA[1] - lB[1]) * (lA[1] - lB[1]));
        mean_ho_A += eval_real_prose_oof(cp, cc, U, mu_x, mu_dc, lA[0], lA[1], 192u, 48u);
        mean_ho_B += eval_real_prose_oof(cp, cc, U, mu_x, mu_dc, lB[0], lB[1], 192u, 48u);

        // Also train on REAL_SHUF_PROSE (null world) -> check gamma_rest!
        auto thS = train_twin(sp, sc, mu_ds);
        mean_rest_shuf += sigmoid(thS[2 * 3 + 0] * 1.0 + thS[2 * 3 + 1] * 0.90 + thS[2 * 3 + 2] * 0.0);
    }
    mean_beta_A /= N_S; mean_alpha_A /= N_S; mean_beta_B /= N_S; mean_alpha_B /= N_S;
    mean_div /= N_S; mean_ho_A /= N_S; mean_ho_B /= N_S; mean_rest_shuf /= N_S;

    std::printf("=== Wave 14D Part A: Real Qwen3-0.6B Prose I120 Metaplastic Law Coupling (n=%d) ===\n", N_S);
    std::printf("  TwinA (REAL_LIN_PROSE  hist): beta_comp=%.3f alpha_rec=%.3f -> Unseen Conj HO_Cos=%.4f\n",
                mean_beta_A, mean_alpha_A, mean_ho_A);
    std::printf("  TwinB (REAL_CONJ_PROSE hist): beta_comp=%.3f alpha_rec=%.3f -> Unseen Conj HO_Cos=%.4f\n",
                mean_beta_B, mean_alpha_B, mean_ho_B);
    std::printf("  Law-space L2 divergence = %.4f | REAL_SHUF_PROSE learned gamma_rest = %.3f\n",
                mean_div, mean_rest_shuf);

    // ==================== PART B: Live V4SF v17 I118 Endogenous Depth-1 -> Depth-2 Cascade ====================
    auto run_live_i118 = [&](bool has_depth2, bool pure_null) {
        SignificanceField sf(make_c11_cfg());
        std::mt19937 rng(14499u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto make_u = [&]() {
            std::vector<float> v(D); double s = 0;
            for (uint32_t d = 0; d < D; ++d) { v[d] = nd(rng); s += v[d] * v[d]; }
            float inv = 1.0f / std::sqrt(static_cast<float>(s));
            for (float& x : v) x *= inv;
            return v;
        };
        auto orth = [&](std::vector<float>& v, const std::vector<float>& r) {
            double dp = dot_d(v.data(), r.data()), s = 0;
            for (uint32_t d = 0; d < D; ++d) { v[d] -= static_cast<float>(dp) * r[d]; s += v[d] * v[d]; }
            float inv = 1.0f / std::sqrt(static_cast<float>(s) + 1e-12f);
            for (float& x : v) x *= inv;
        };
        std::vector<std::vector<float>> ax;
        for (int k = 0; k < 8; ++k) {
            auto v = make_u();
            for (const auto& p : ax) orth(v, p);
            ax.push_back(v);
        }
        uint64_t tm = 1000ULL, seq = 1ULL;
        for (int i = 0; i < 240; ++i) {
            float x[D], y[D];
            if (pure_null) {
                double sx = 0, sy = 0;
                for (uint32_t d = 0; d < D; ++d) { x[d] = nd(rng); y[d] = nd(rng); sx += x[d]*x[d]; sy += y[d]*y[d]; }
                float ix = 1.0f / std::sqrt(static_cast<float>(sx)), iy = 1.0f / std::sqrt(static_cast<float>(sy));
                for (uint32_t d = 0; d < D; ++d) { x[d] *= ix; y[d] *= iy; }
            } else {
                float a = (i & 1) ? 1.0f : -1.0f;
                float b = (i & 2) ? 1.0f : -1.0f;
                float c = (i & 4) ? 1.0f : -1.0f;
                double sx = 0, sy = 0;
                for (uint32_t d = 0; d < D; ++d) {
                    x[d] = 0.52f * a * ax[0][d] + 0.52f * b * ax[1][d] + 0.52f * c * ax[2][d] + 0.02f * nd(rng);
                    sx += x[d] * x[d];
                }
                float ix = 1.0f / std::sqrt(static_cast<float>(sx));
                for (uint32_t d = 0; d < D; ++d) x[d] *= ix;
                for (uint32_t d = 0; d < D; ++d) {
                    float dy = 0.25f * a * ax[3][d] + 0.25f * b * ax[4][d] + 0.25f * c * ax[5][d]
                             + 0.45f * (a * b) * ax[6][d];
                    if (has_depth2 && a > 0.0f) dy += 0.55f * (b * c) * ax[7][d];
                    y[d] = x[d] + dy;
                    sy += y[d] * y[d];
                }
                float iy = 1.0f / std::sqrt(static_cast<float>(sy));
                for (uint32_t d = 0; d < D; ++d) y[d] *= iy;
            }
            sf.observe_transition(x, y, 1u, 1u, 1u, 1u, false, 0.0f, tm, seq++);
            tm += 200ULL;
        }
        // Pure zero-input silence: advance until settled!
        tm += 7000ULL;
        int sweeps_to_settle = 0;
        for (int sw = 0; sw < 120; ++sw) {
            tm += 100ULL;
            if (!sf.has_lawful_internal_work(tm)) { sweeps_to_settle = sw; break; }
            (void)sf.maybe_retrograde_sweep(tm, seq, true);
            sweeps_to_settle = sw + 1;
        }
        auto st = sf.stats();
        bool settled = !sf.has_lawful_internal_work(tm);
        return std::make_tuple(st.c09_bilin_ops, st.c11_refl_bifurcations, st.c11_depth2_bifurcations, sweeps_to_settle, settled);
    };

    auto [b_d2, r_d2, d2_d2, sw_d2, set_d2] = run_live_i118(true, false);
    auto [b_d1, r_d1, d2_d1, sw_d1, set_d1] = run_live_i118(false, false);
    auto [b_nu, r_nu, d2_nu, sw_nu, set_nu] = run_live_i118(false, true);

    std::printf("\n=== Wave 14D Part B: Live V4SF v17 I118 Endogenous Depth-1->Depth-2 Cascade & Settling ===\n");
    std::printf("  DEPTH2_WORLD     : bops=%u refl=%u depth2=%u sweeps_to_settle=%d settled=%s\n",
                b_d2, r_d2, d2_d2, sw_d2, set_d2 ? "true" : "false");
    std::printf("  DEPTH1_ONLY_CTRL : bops=%u refl=%u depth2=%u sweeps_to_settle=%d settled=%s\n",
                b_d1, r_d1, d2_d1, sw_d1, set_d1 ? "true" : "false");
    std::printf("  PURE_NULL_CTRL   : bops=%u refl=%u depth2=%u sweeps_to_settle=%d settled=%s\n",
                b_nu, r_nu, d2_nu, sw_nu, set_nu ? "true" : "false");

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c11_wave14d_real_prose_i120_and_i118\",\n"
       << "  \"part_a_real_prose_i120\": {\n"
       << "    \"n_seeds\": " << N_S << ",\n"
       << "    \"twinA_lin_hist\": {\"beta_comp\":" << mean_beta_A << ",\"alpha_rec\":" << mean_alpha_A << ",\"unseen_conj_ho_cos\":" << mean_ho_A << "},\n"
       << "    \"twinB_conj_hist\": {\"beta_comp\":" << mean_beta_B << ",\"alpha_rec\":" << mean_alpha_B << ",\"unseen_conj_ho_cos\":" << mean_ho_B << "},\n"
       << "    \"law_l2_divergence\": " << mean_div << ",\n"
       << "    \"shuf_null_gamma_rest\": " << mean_rest_shuf << "\n"
       << "  },\n  \"part_b_live_v17_i118_cascade\": {\n"
       << "    \"DEPTH2_WORLD\": {\"bops\":" << b_d2 << ",\"refl\":" << r_d2 << ",\"depth2\":" << d2_d2 << ",\"sweeps_to_settle\":" << sw_d2 << ",\"settled\":" << (set_d2 ? "true" : "false") << "},\n"
       << "    \"DEPTH1_ONLY_CTRL\": {\"bops\":" << b_d1 << ",\"refl\":" << r_d1 << ",\"depth2\":" << d2_d1 << ",\"sweeps_to_settle\":" << sw_d1 << ",\"settled\":" << (set_d1 ? "true" : "false") << "},\n"
       << "    \"PURE_NULL_CTRL\": {\"bops\":" << b_nu << ",\"refl\":" << r_nu << ",\"depth2\":" << d2_nu << ",\"sweeps_to_settle\":" << sw_nu << ",\"settled\":" << (set_nu ? "true" : "false") << "}\n"
       << "  }\n}\n";
    std::printf("Saved %s\n", out_json.c_str());
    return 0;
}
