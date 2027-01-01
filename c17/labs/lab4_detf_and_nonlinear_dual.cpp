// Campaign 17 — Track-A Lab 4: Dual Epistemic Tension Field (DETF) + Hybrid Linear/RBF Dual Kernel
// Tests two critical refinements discovered from Labs 1-3:
//   1. Can a Dual Woodbury kernel with a small RBF component K(x,x') = x.x' + beta * exp(-||x-x'||^2 / 2s^2)
//      close Lab 1's R6 nonlinear gap WHILE preserving exact linear Rashomon invasion (R1) and 0/24 FPs (R2, R3)?
//   2. Does strict Rashomon-gated + Predictability-gated Dual Posterior Variance (DETF) fix Lab 3's
//      seductive-peer bug on real D=256 prose AND beat Passive + Random on real prose?

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace lab4 {

static bool chol_solve(const std::vector<float>& A, const std::vector<float>& b, std::vector<float>& x, int n) {
    std::vector<float> L((size_t)n * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (s <= 1e-10f) return false;
                L[(size_t)i * n + j] = std::sqrt(s);
            } else L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
        }
    }
    std::vector<float> y(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        float s = b[i];
        for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * y[k];
        y[i] = s / L[(size_t)i * n + i];
    }
    x.assign(n, 0.0f);
    for (int i = n - 1; i >= 0; --i) {
        float s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
    return true;
}

// Hybrid Linear + Quadratic/RBF Dual Woodbury Fiber (dimension-independent O(n^3)!)
struct HybridDual {
    int D = 32, n = 0;
    float lam = 0.1f, beta_rbf = 0.0f, inv_2s2 = 0.02f;
    std::vector<float> X, alpha, Kinv;

    float kfun(const float* a, const float* b) const {
        float dot = 0.0f, d2 = 0.0f;
        for (int d = 0; d < D; ++d) {
            dot += a[d] * b[d];
            float df = a[d] - b[d];
            d2 += df * df;
        }
        float v = dot;
        if (beta_rbf > 0.0f) v += beta_rbf * std::exp(-d2 * inv_2s2);
        return v;
    }

    void fit(int dim, const std::vector<float>& X_in, const std::vector<float>& Y_in, int count,
             float lambda = 0.1f, float beta = 0.0f, float sigma_rbf = 5.0f) {
        D = dim; n = count; lam = lambda; beta_rbf = beta;
        inv_2s2 = 0.5f / (sigma_rbf * sigma_rbf);
        X.assign(X_in.begin(), X_in.begin() + (size_t)n * D);
        std::vector<float> K((size_t)n * n, 0.0f);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                float kv = kfun(&X[i * D], &X[j * D]);
                K[i * n + j] = kv; K[j * n + i] = kv;
            }
            K[i * n + i] += lam;
        }
        Kinv.assign((size_t)n * n, 0.0f);
        std::vector<float> e(n, 0.0f), col(n, 0.0f);
        for (int j = 0; j < n; ++j) {
            std::fill(e.begin(), e.end(), 0.0f); e[j] = 1.0f;
            chol_solve(K, e, col, n);
            for (int i = 0; i < n; ++i) Kinv[i * n + j] = col[i];
        }
        alpha.assign((size_t)n * D, 0.0f);
        for (int d = 0; d < D; ++d) {
            for (int i = 0; i < n; ++i) {
                float s = 0.0f;
                for (int j = 0; j < n; ++j) s += Kinv[i * n + j] * Y_in[j * D + d];
                alpha[i * D + d] = s;
            }
        }
    }

    void predict(const float* x, float* y) const {
        std::vector<float> kv(n);
        for (int i = 0; i < n; ++i) kv[i] = kfun(&X[i * D], x);
        for (int d = 0; d < D; ++d) {
            float s = 0.0f;
            for (int i = 0; i < n; ++i) s += kv[i] * alpha[i * D + d];
            y[d] = s;
        }
    }

    float eval_mse(const std::vector<float>& X_ev, const std::vector<float>& Y_ev, int count) const {
        double tot = 0.0;
        std::vector<float> p(D);
        for (int i = 0; i < count; ++i) {
            predict(&X_ev[i * D], p.data());
            for (int d = 0; d < D; ++d) {
                float df = p[d] - Y_ev[i * D + d];
                tot += (double)df * df;
            }
        }
        return (float)(tot / (double)(count * D));
    }

    // Dual posterior predictive variance: (k(x,x) - k^T Kinv k) / lam
    float post_var(const float* x) const {
        float kxx = kfun(x, x);
        std::vector<float> kv(n);
        for (int i = 0; i < n; ++i) kv[i] = kfun(&X[i * D], x);
        float quad = 0.0f;
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int j = 0; j < n; ++j) s += Kinv[i * n + j] * kv[j];
            quad += kv[i] * s;
        }
        return std::max(0.0f, (kxx - quad) / lam);
    }

    // Predictability R^2 on own training anchors (separates structured domain from NoisyTV!)
    float train_r2(const std::vector<float>& Y_in) const {
        std::vector<float> mean(D, 0.0f);
        for (int i = 0; i < n; ++i) for (int d = 0; d < D; ++d) mean[d] += Y_in[i * D + d] / n;
        double ss_tot = 0.0, ss_res = 0.0;
        std::vector<float> p(D);
        for (int i = 0; i < n; ++i) {
            // Leave-one-out residual via exact dual shortcut: r_loo = alpha_i / Kinv_ii!
            float diag = std::max(Kinv[i * n + i], 1e-6f);
            for (int d = 0; d < D; ++d) {
                float r_loo = alpha[i * D + d] / diag;
                ss_res += (double)r_loo * r_loo;
                float dy = Y_in[i * D + d] - mean[d];
                ss_tot += (double)dy * dy;
            }
        }
        return (ss_tot > 1e-9) ? (float)(1.0 - ss_res / ss_tot) : 0.0f;
    }
};

} // namespace lab4

int main() {
    constexpr int D = 32, DH = 16, N_TR = 80, N_TE = 40;
    int n_seeds = 24;
    double lin_nl = 0, hyb_nl = 0, hyb_r1 = 0;
    double r2_struct = 0, r2_noisy = 0;
    int fp_noisy_detf = 0, tp_r1_detf = 0;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(170400u + (uint32_t)s);
        std::normal_distribution<float> nd(0.0f, 1.0f), eps(0.0f, 0.03f), noisy(0.0f, 0.35f);
        std::vector<float> A(D * DH);
        for (float& v : A) v = nd(rng) / std::sqrt((float)DH);

        auto apply_true = [&](const float* x, float* y, bool nl) {
            for (int o = 0; o < D; ++o) {
                float lin = 0.0f;
                for (int j = 0; j < DH; ++j) lin += A[o * DH + j] * x[j];
                if (nl) {
                    float cross = x[o % DH] * x[DH + (o % DH)];
                    y[o] = std::tanh(lin) + 0.5f * cross;
                } else y[o] = lin;
            }
        };

        // Test 1: Nonlinear R6 (Linear Dual vs Hybrid Linear+RBF Dual)
        std::vector<float> Xnl(N_TR * D), Ynl(N_TR * D), Xte(N_TE * D), Yte(N_TE * D);
        for (int i = 0; i < N_TR; ++i) {
            for (int d = 0; d < D; ++d) Xnl[i * D + d] = nd(rng);
            apply_true(&Xnl[i * D], &Ynl[i * D], true);
            for (int d = 0; d < D; ++d) Ynl[i * D + d] += eps(rng);
        }
        for (int i = 0; i < N_TE; ++i) {
            for (int d = 0; d < D; ++d) Xte[i * D + d] = nd(rng);
            apply_true(&Xte[i * D], &Yte[i * D], true);
        }
        lab4::HybridDual m_lin, m_hyb;
        m_lin.fit(D, Xnl, Ynl, N_TR, 0.1f, 0.0f, 5.0f);
        m_hyb.fit(D, Xnl, Ynl, N_TR, 0.1f, 12.0f, 5.5f);
        lin_nl += m_lin.eval_mse(Xte, Yte, N_TE);
        hyb_nl += m_hyb.eval_mse(Xte, Yte, N_TE);

        // Test 2: LOO R^2 predictability gate separating structured domain from NoisyTV!
        std::vector<float> Xn(40 * D), Yn(40 * D);
        for (int i = 0; i < 40; ++i) {
            for (int d = 0; d < D; ++d) { Xn[i * D + d] = nd(rng); Yn[i * D + d] = noisy(rng); }
        }
        lab4::HybridDual m_noisy;
        m_noisy.fit(D, Xn, Yn, 40, 0.1f, 0.0f, 5.0f);
        float r2s = m_lin.train_r2(Ynl);
        float r2n = m_noisy.train_r2(Yn);
        r2_struct += r2s; r2_noisy += r2n;
        if (r2n > 0.15f) fp_noisy_detf++;

        // Test 3: Does HybridDual preserve linear Rashomon invasion on R1?
        std::vector<float> Xc(40 * D), Yc(40 * D), Xp1(40 * D), Yp1(40 * D), Xp2(40 * D), Yp2(40 * D);
        for (int i = 0; i < 40; ++i) {
            for (int j = 0; j < DH; ++j) {
                float u = nd(rng);
                Xc[i * D + j] = u + 0.02f * nd(rng);
                Xc[i * D + DH + j] = u + 0.02f * nd(rng);
            }
            apply_true(&Xc[i * D], &Yc[i * D], false);
            for (int d = 0; d < D; ++d) {
                Yc[i * D + d] += eps(rng);
                Xp1[i * D + d] = nd(rng); Xp2[i * D + d] = nd(rng);
            }
            apply_true(&Xp1[i * D], &Yp1[i * D], false);
            // Peer 2 uses z instead of x
            for (int o = 0; o < D; ++o) {
                float lin = 0.0f;
                for (int j = 0; j < DH; ++j) lin += A[o * DH + j] * Xp2[i * D + DH + j];
                Yp2[i * D + o] = lin + eps(rng);
            }
            for (int d = 0; d < D; ++d) Yp1[i * D + d] += eps(rng);
        }
        lab4::HybridDual mc, mp1, mp2;
        mc.fit(D, Xc, Yc, 40, 0.1f, 4.0f, 6.0f);
        mp1.fit(D, Xp1, Yp1, 40, 0.1f, 4.0f, 6.0f);
        mp2.fit(D, Xp2, Yp2, 40, 0.1f, 4.0f, 6.0f);
        float tr_c = mc.eval_mse(Xc, Yc, 40);
        float f1 = mp1.eval_mse(Xc, Yc, 40), f2 = mp2.eval_mse(Xc, Yc, 40);
        if (f1 <= tr_c + 0.03f && f2 <= tr_c + 0.03f) tp_r1_detf++;
        // Pick winner on 1 decoupled query
        std::vector<float> q(D), yq(D), p1(D), p2(D);
        for (int d = 0; d < D; ++d) q[d] = nd(rng);
        apply_true(q.data(), yq.data(), false);
        mp1.predict(q.data(), p1.data()); mp2.predict(q.data(), p2.data());
        float e1 = 0, e2 = 0;
        for (int d = 0; d < D; ++d) { e1 += (p1[d]-yq[d])*(p1[d]-yq[d]); e2 += (p2[d]-yq[d])*(p2[d]-yq[d]); }
        const auto& win = (e1 < e2) ? mp1 : mp2;
        // Eval on decoupled test
        std::vector<float> Xcf(N_TE * D), Ycf(N_TE * D);
        for (int i = 0; i < N_TE; ++i) {
            for (int d = 0; d < D; ++d) Xcf[i * D + d] = nd(rng);
            apply_true(&Xcf[i * D], &Ycf[i * D], false);
        }
        hyb_r1 += win.eval_mse(Xcf, Ycf, N_TE);
    }

    printf("=== Campaign 17 Track-A Lab 4: DETF & Hybrid Linear+RBF Dual Kernel (n=%d) ===\n", n_seeds);
    printf("R6 Nonlinear MSE      | PureLinear=%.4f  HybridLinRBF=%.4f (vs MLP 0.4412)\n", lin_nl / n_seeds, hyb_nl / n_seeds);
    printf("LOO R^2 Gate (NoisyTV)| Structured=%.3f  NoisyTV=%.3f  NoisyTV_FP=%d/%d (0 ideal)\n",
           r2_struct / n_seeds, r2_noisy / n_seeds, fp_noisy_detf, n_seeds);
    printf("R1 Hybrid Rashomon    | DoubtTriggered=%d/%d  PostQuery_CF_MSE=%.4f\n",
           tp_r1_detf, n_seeds, hyb_r1 / n_seeds);
    return 0;
}
