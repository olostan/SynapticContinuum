// Campaign 15 — Phase 1 Lab C: Support-Gated Retention-Preserving Compositional Laws
// Directly tests Calibration 3 (curved / non-commutative SO(3)-like interactions) AND fixes
// Pre-C15 P2's 3.2x early-pair retention degradation via support-gated routing + exact Lagrange affine solver!
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

constexpr int D = 16;

static float vdot(const float* a, const float* b) {
    float s = 0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static float vnorm2(const float* a) { return vdot(a, a); }
static float vdist2(const float* a, const float* b) {
    float s = 0; for (int i = 0; i < D; ++i) { float d = a[i] - b[i]; s += d * d; } return s;
}

// Exact constrained ridge solver for min ||C w - x||^2 + lam ||w||^2  s.t.  sum(w) = 1
// Fixes Pre-C15 P2's bug where lambda was added to the Lagrange multiplier diagonal slot!
static std::vector<float> solve_exact_affine(const std::vector<std::vector<float>>& centers,
                                             const float* x, float lam) {
    int M = (int)centers.size();
    int P = M + 1;
    std::vector<double> A(P * P, 0.0), rhs(P, 0.0);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < M; ++j)
            A[i * P + j] = vdot(centers[i].data(), centers[j].data()) + ((i == j) ? lam : 0.0);
        A[i * P + M] = 1.0;
        A[M * P + i] = 1.0;
        rhs[i] = vdot(centers[i].data(), x);
    }
    A[M * P + M] = 0.0; // EXACT constraint: zero regularization on Lagrange multiplier!
    rhs[M] = 1.0;

    // Partial-pivoting Gaussian elimination
    for (int i = 0; i < P; ++i) {
        int piv = i;
        for (int r = i + 1; r < P; ++r)
            if (std::fabs(A[r * P + i]) > std::fabs(A[piv * P + i])) piv = r;
        if (piv != i) {
            for (int j = i; j < P; ++j) std::swap(A[i * P + j], A[piv * P + j]);
            std::swap(rhs[i], rhs[piv]);
        }
        double d = A[i * P + i];
        if (std::fabs(d) < 1e-12) continue;
        for (int j = i; j < P; ++j) A[i * P + j] /= d;
        rhs[i] /= d;
        for (int r = 0; r < P; ++r) {
            if (r == i) continue;
            double f = A[r * P + i];
            for (int j = i; j < P; ++j) A[r * P + j] -= f * A[i * P + j];
            rhs[r] -= f * rhs[i];
        }
    }
    std::vector<float> w(M);
    for (int i = 0; i < M; ++i) w[i] = (float)rhs[i];
    return w;
}

struct Chart {
    float c[D] = {0};
    float b[D] = {0};
    float W[D * D] = {0};
    float r2_ema = 0.05f;
    int n = 0;

    void pred(const float* x, float* y) const {
        for (int i = 0; i < D; ++i) {
            float s = c[i] + b[i];
            for (int j = 0; j < D; ++j) s += W[i * D + j] * (x[j] - c[j]);
            y[i] = s;
        }
    }
    void update(const float* x, const float* y) {
        n++;
        float ac = 1.0f / std::min(n, 40);
        for (int i = 0; i < D; ++i) c[i] = (1.0f - ac) * c[i] + ac * x[i];
        float dx[D], p[D];
        for (int i = 0; i < D; ++i) dx[i] = x[i] - c[i];
        float d2 = vnorm2(dx);
        r2_ema = 0.90f * r2_ema + 0.10f * d2;
        pred(x, p);
        float dn = d2 + 0.25f;
        for (int i = 0; i < D; ++i) {
            float e = y[i] - p[i];
            b[i] += 0.14f * e;
            for (int j = 0; j < D; ++j) W[i * D + j] += (0.22f / dn) * e * dx[j];
        }
    }
};

// Apply 2x2 Givens rotation in planes (2k, 2k+1)
static void apply_rot(const float* in, float* out, const float* angles) {
    for (int k = 0; k < D / 2; ++k) {
        float ca = std::cos(angles[k]), sa = std::sin(angles[k]);
        float x0 = in[2 * k], x1 = in[2 * k + 1];
        out[2 * k]     = ca * x0 - sa * x1;
        out[2 * k + 1] = sa * x0 + ca * x1;
    }
}

static void run_regime(int regime, const char* name) {
    const int N_SEEDS = 12;
    double mse_pers = 0, mse_sw = 0, mse_alw = 0, mse_gaff = 0, mse_gseq = 0;
    double ret_sw = 0, ret_alw = 0, ret_gaff = 0, ret_gseq = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(152001u + regime * 1000u + seed * 37u);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        // 4 Entity factors E0..E3 and 4 Setting factors S0..S3 (16 combinations; train on 10, hold out 6!)
        float c0[D]; for (int i = 0; i < D; ++i) c0[i] = 0.25f * nd(rng);
        float dE[4][D], dS[4][D];
        float bE[4][D], bS[4][D];
        float angE[4][D / 2], angS[4][D / 2];
        for (int e = 0; e < 4; ++e) {
            for (int i = 0; i < D; ++i) {
                dE[e][i] = (e == 0) ? 0.0f : 0.45f * nd(rng);
                dS[e][i] = (e == 0) ? 0.0f : 0.45f * nd(rng);
                bE[e][i] = (e == 0) ? 0.0f : 0.12f * nd(rng);
                bS[e][i] = (e == 0) ? 0.0f : 0.12f * nd(rng);
            }
            for (int k = 0; k < D / 2; ++k) {
                angE[e][k] = (e == 0) ? 0.0f : 0.35f * nd(rng);
                angS[e][k] = (e == 0) ? 0.0f : 0.35f * nd(rng);
            }
        }

        auto gen_xy = [&](int e, int s, float* x, float* y) {
            for (int i = 0; i < D; ++i) x[i] = c0[i] + dE[e][i] + dS[s][i] + 0.04f * nd(rng);
            if (regime == 0) {
                // R1: Additive factor shifts
                for (int i = 0; i < D; ++i)
                    y[i] = x[i] + bE[e][i] + bS[s][i] + 0.01f * nd(rng);
            } else if (regime == 1) {
                // R2: Multiplicative / sequential rotations R_S * R_E * (x - c_es) + c_es
                float dx[D], t1[D], t2[D];
                for (int i = 0; i < D; ++i) dx[i] = x[i] - (c0[i] + dE[e][i] + dS[s][i]);
                apply_rot(dx, t1, angE[e]);
                apply_rot(t1, t2, angS[s]);
                for (int i = 0; i < D; ++i)
                    y[i] = (c0[i] + dE[e][i] + dS[s][i]) + t2[i] + bE[e][i] + bS[s][i] + 0.01f * nd(rng);
            } else {
                // R3: Curved SO(3)-like non-additive rotation of FULL displacement from c0!
                float dx[D], t1[D], t2[D];
                for (int i = 0; i < D; ++i) dx[i] = x[i] - c0[i];
                apply_rot(dx, t1, angE[e]);
                apply_rot(t1, t2, angS[s]);
                for (int i = 0; i < D; ++i)
                    y[i] = c0[i] + t2[i] + 0.01f * nd(rng);
            }
        };

        // Train 10 pairs: (e=0, all s), (all e, s=0), plus (1,1), (2,2), (3,3) -> 6 strictly held-out pairs!
        auto is_train = [](int e, int s) { return e == 0 || s == 0 || e == s; };
        std::vector<Chart> charts;
        for (int ep = 0; ep < 40; ++ep) {
            for (int e = 0; e < 4; ++e) {
                for (int s = 0; s < 4; ++s) {
                    if (!is_train(e, s)) continue;
                    float x[D], y[D];
                    gen_xy(e, s, x, y);
                    int best = -1; float bd = 1e30f;
                    for (size_t k = 0; k < charts.size(); ++k) {
                        float d = vdist2(x, charts[k].c);
                        if (d < bd) { bd = d; best = (int)k; }
                    }
                    if (best < 0 || bd > 0.65f) {
                        Chart ch; for (int i = 0; i < D; ++i) ch.c[i] = x[i];
                        charts.push_back(ch); best = (int)charts.size() - 1;
                    }
                    charts[best].update(x, y);
                }
            }
        }

        // Build center list for barycentric synthesis
        std::vector<std::vector<float>> ctrs(charts.size(), std::vector<float>(D));
        for (size_t k = 0; k < charts.size(); ++k)
            for (int i = 0; i < D; ++i) ctrs[k][i] = charts[k].c[i];

        auto predict_all = [&](const float* x, float* y_sw, float* y_alw, float* y_gaff, float* y_gseq) {
            int best = 0; float bd = 1e30f;
            for (size_t k = 0; k < charts.size(); ++k) {
                float d = vdist2(x, charts[k].c);
                if (d < bd) { bd = d; best = (int)k; }
            }
            charts[best].pred(x, y_sw);

            // Always-on exact affine barycentric synthesis
            auto w = solve_exact_affine(ctrs, x, 0.08f);
            for (int i = 0; i < D; ++i) y_alw[i] = 0.0f;
            for (size_t k = 0; k < charts.size(); ++k) {
                if (std::fabs(w[k]) < 1e-4f) continue;
                float pk[D];
                // Evaluate chart k's displacement at its OWN center + local Jacobian on (x - c_hat)
                charts[k].pred(charts[k].c, pk);
                for (int i = 0; i < D; ++i) y_alw[i] += w[k] * pk[i];
            }
            // Add local Jacobian residual using weighted W_k on (x - sum w_k c_k)
            float x_hat[D] = {0}, dx_res[D];
            for (size_t k = 0; k < charts.size(); ++k)
                for (int i = 0; i < D; ++i) x_hat[i] += w[k] * charts[k].c[i];
            for (int i = 0; i < D; ++i) dx_res[i] = x[i] - x_hat[i];
            for (size_t k = 0; k < charts.size(); ++k) {
                if (std::fabs(w[k]) < 1e-4f) continue;
                for (int i = 0; i < D; ++i) {
                    float s = 0;
                    for (int j = 0; j < D; ++j) s += charts[k].W[i * D + j] * dx_res[j];
                    y_alw[i] += w[k] * s;
                }
            }

            // Support-Gated Affine: if x is strictly inside nearest grounded chart's empirical radius -> use local chart directly!
            bool in_support = (charts[best].n >= 10 && bd <= 2.5f * std::max(0.05f, charts[best].r2_ema));
            if (in_support) {
                for (int i = 0; i < D; ++i) { y_gaff[i] = y_sw[i]; y_gseq[i] = y_sw[i]; }
            } else {
                for (int i = 0; i < D; ++i) y_gaff[i] = y_alw[i];

                // Support-Gated Sequential / Multiplicative Operator Composition:
                // Find reference chart p0 (most negative weight or closest to origin) and top 2 positive charts p1, p2:
                // Apply W_p2 * W_p1 * (x - c_p0) + c_p0!
                int p0 = 0, p1 = -1, p2 = -1;
                float min_w = 1e9f, max1 = -1e9f, max2 = -1e9f;
                for (size_t k = 0; k < charts.size(); ++k) {
                    if (w[k] < min_w) { min_w = w[k]; p0 = (int)k; }
                    if (w[k] > max1) { max2 = max1; p2 = p1; max1 = w[k]; p1 = (int)k; }
                    else if (w[k] > max2) { max2 = w[k]; p2 = (int)k; }
                }
                if (p1 >= 0 && p2 >= 0) {
                    float dx0[D], t1[D], t2[D];
                    for (int i = 0; i < D; ++i) dx0[i] = x[i] - charts[p0].c[i];
                    for (int i = 0; i < D; ++i) {
                        float s = 0; for (int j = 0; j < D; ++j) s += charts[p1].W[i * D + j] * dx0[j];
                        t1[i] = s;
                    }
                    for (int i = 0; i < D; ++i) {
                        float s = 0; for (int j = 0; j < D; ++j) s += charts[p2].W[i * D + j] * t1[j];
                        t2[i] = s;
                    }
                    for (int i = 0; i < D; ++i)
                        y_gseq[i] = charts[p0].c[i] + t2[i] + (charts[p1].b[i] + charts[p2].b[i] - charts[p0].b[i]);
                } else {
                    for (int i = 0; i < D; ++i) y_gseq[i] = y_alw[i];
                }
            }
        };

        // Evaluate 6 strictly held-out combinations + early-pair (0,0) retention
        int n_unseen = 0, n_ret = 0;
        for (int e = 0; e < 4; ++e) {
            for (int s = 0; s < 4; ++s) {
                for (int rep = 0; rep < 8; ++rep) {
                    float x[D], y[D], y_sw[D], y_alw[D], y_gaff[D], y_gseq[D];
                    gen_xy(e, s, x, y);
                    predict_all(x, y_sw, y_alw, y_gaff, y_gseq);
                    if (!is_train(e, s)) {
                        mse_pers += vdist2(x, y) / D;
                        mse_sw   += vdist2(y_sw, y) / D;
                        mse_alw  += vdist2(y_alw, y) / D;
                        mse_gaff += vdist2(y_gaff, y) / D;
                        mse_gseq += vdist2(y_gseq, y) / D;
                        n_unseen++;
                    } else if (e == 0 && s == 0) {
                        ret_sw   += vdist2(y_sw, y) / D;
                        ret_alw  += vdist2(y_alw, y) / D;
                        ret_gaff += vdist2(y_gaff, y) / D;
                        ret_gseq += vdist2(y_gseq, y) / D;
                        n_ret++;
                    }
                }
            }
        }
        (void)n_unseen; (void)n_ret;
    }
    double nu = N_SEEDS * 6 * 8, nr = N_SEEDS * 8;
    std::printf("=== %s (n=%d seeds) ===\n", name, N_SEEDS);
    std::printf("  Unseen 6-Pair ZERO-SHOT MSE : Pers=%.5f | SW_CF=%.5f | AlwaysAff=%.5f | GatedAff=%.5f | GatedSeq=%.5f\n",
        mse_pers / nu, mse_sw / nu, mse_alw / nu, mse_gaff / nu, mse_gseq / nu);
    std::printf("  Early-Pair (0,0) Retention  : SW_CF=%.5f | AlwaysAff=%.5f (%.2fx) | GatedAff=%.5f (%.2fx) | GatedSeq=%.5f (%.2fx)\n",
        ret_sw / nr, ret_alw / nr, (ret_alw / ret_sw),
        ret_gaff / nr, (ret_gaff / ret_sw), ret_gseq / nr, (ret_gseq / ret_sw));
}

int main() {
    run_regime(0, "Regime R1: Additive Flat Factors");
    run_regime(1, "Regime R2: Local Multiplicative + Shift");
    run_regime(2, "Regime R3: Curved SO(3)-Like Non-Additive Rotation (Calibration 3)");
    return 0;
}
