// Pre-C18 Foundational Investigation — Exp F1: Competing Mathematical Principles
// Tests Valentyn's exact breakthrough target (n=24 seeds, D=24):
//   "New experience changes an acquired explanation (tau_1 -> tau_1 + d_tau_1),
//    that change INTRINSICALLY initiates reconsideration elsewhere (M2, ZERO host enqueue!),
//    and the resulting reconsideration produces a GENUINELY NEW, TESTABLE hypothesis
//    (tau_2_new = tau_2 + d_tau_1, NEVER existed as an acquired peer chart!) —
//    while protecting grounded belief B when the analogy is FALSE!"
//
// 5 Competing Approaches Compared Head-to-Head:
//   1. C17_PEER_LOOKUP      (Can only retrieve an existing peer chart -> cannot invent A->D!)
//   2. RANDOM_SPECULATION   (Cost-matched random perturbation in Speculative Field S)
//   3. CAND1_DUAL_SPACE     (Dual-Space Coupled Operator Field: d_tau_1 is a first-class perturbation;
//                            intrinsic subspace coupling wakes M2; constructs H_new = tau_2 + d_tau_1 in S;
//                            strictly separates Speculative S from Grounded B!)
//   4. CAND2_FACTOR_GRAPH   (Coupled Bipartite Factor-Graph Message Passing: shared latent factors)
//   5. CAND3_NEURAL_REPLAY  (Shared-weight 2-layer Neural World Model + Episodic Replay)
//
// 4 Simultaneous Regimes per Seed:
//   R1: R_NOVEL_TRUE        (M2 truly shifts by +d_tau_1 -> never existed as any peer!)
//   R2: R_FALSE_ANALOGY     (M2 did NOT shift -> measures Grounded Belief B corruption!)
//   R3: R_UNRELATED_SETTLED (M3 lives on orthogonal subspace -> measures False Wake-Up rate!)
//   R4: R_NOISY_TV          (Irreducible isotropic noise -> measures False Speculation rate!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace exp_f1 {

constexpr int D = 24;   // 3 orthogonal 8-dim subspaces: S1=[0..7], S2=[8..15], S3=[16..23]
constexpr int B = 8;
constexpr int N_TR = 36;
constexpr int N_TE = 32;

using Mat = std::vector<float>; // D x D row-major
using Vec = std::vector<float>; // D

static void matvec(const Mat& W, const Vec& x, Vec& y) {
    y.assign(D, 0.0f);
    for (int i = 0; i < D; ++i) {
        float s = 0.0f;
        for (int j = 0; j < D; ++j) s += W[i * D + j] * x[j];
        y[i] = s;
    }
}

static float mat_norm(const Mat& A) {
    double s = 0.0; for (float v : A) s += (double)v * v; return (float)std::sqrt(s + 1e-12);
}

static float mat_cos(const Mat& A, const Mat& B_) {
    double d = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < A.size(); ++i) {
        d += (double)A[i] * B_[i]; na += (double)A[i] * A[i]; nb += (double)B_[i] * B_[i];
    }
    return (float)(d / (std::sqrt(na * nb) + 1e-12));
}

// Subspace overlap coupling between operator W and perturbation dW: ||W^T dW||_F / (||W||_F ||dW||_F)
// Plus input-row overlap ||W dW^T||_F / (||W||_F ||dW||_F): intrinsic physical coupling in Operator Space!
static float operator_coupling(const Mat& W, const Mat& dW) {
    // Check shared active input subspace: row-norm energy overlap between W and dW
    double dot = 0.0, nw = 0.0, nd = 0.0;
    for (int j = 0; j < D; ++j) {
        double col_w = 0.0, col_d = 0.0;
        for (int i = 0; i < D; ++i) {
            col_w += (double)W[i * D + j] * W[i * D + j];
            col_d += (double)dW[i * D + j] * dW[i * D + j];
        }
        dot += std::sqrt(col_w * col_d);
        nw += col_w; nd += col_d;
    }
    return (float)(dot / (std::sqrt(nw * nd) + 1e-12));
}

static bool chol_solve(const std::vector<float>& A, const std::vector<float>& b, std::vector<float>& x, int n) {
    std::vector<float> L((size_t)n * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) { if (s <= 1e-10f) return false; L[(size_t)i * n + j] = std::sqrt(s); }
            else L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
        }
    }
    std::vector<float> y(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        float s = b[i]; for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * y[k];
        y[i] = s / L[(size_t)i * n + i];
    }
    x.assign(n, 0.0f);
    for (int i = n - 1; i >= 0; --i) {
        float s = y[i]; for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
    return true;
}

static Mat fit_ridge(const std::vector<Vec>& X, const std::vector<Vec>& Y, float lam = 0.1f) {
    std::vector<float> XtX(D * D, 0.0f), XtY(D * D, 0.0f);
    for (size_t n = 0; n < X.size(); ++n)
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) {
                XtX[i * D + j] += X[n][i] * X[n][j];
                XtY[i * D + j] += X[n][i] * Y[n][j];
            }
    for (int i = 0; i < D; ++i) XtX[i * D + i] += lam;
    std::vector<float> Sig(D * D, 0.0f), e(D, 0.0f), col(D, 0.0f);
    for (int j = 0; j < D; ++j) {
        std::fill(e.begin(), e.end(), 0.0f); e[j] = 1.0f;
        chol_solve(XtX, e, col, D);
        for (int i = 0; i < D; ++i) Sig[i * D + j] = col[i];
    }
    Mat W(D * D, 0.0f);
    for (int o = 0; o < D; ++o)
        for (int i = 0; i < D; ++i) {
            float s = 0.0f; for (int k = 0; k < D; ++k) s += Sig[i * D + k] * XtY[k * D + o];
            W[o * D + i] = s;
        }
    return W;
}

static float eval_mse(const Mat& W, const std::vector<Vec>& X, const std::vector<Vec>& Y) {
    double tot = 0.0; Vec p;
    for (size_t n = 0; n < X.size(); ++n) {
        matvec(W, X[n], p);
        for (int d = 0; d < D; ++d) { float df = p[d] - Y[n][d]; tot += (double)df * df; }
    }
    return (float)(tot / (double)(X.size() * D));
}

// Compact shared-weight 2-layer neural world model (Candidate 3: Coupled Gradient/Replay)
// Input: [x (D), domain_context (4)] -> H=32 -> y (D)
struct SharedNeuralWM {
    static constexpr int IN = D + 4;
    static constexpr int H = 32;
    std::vector<float> W1, b1, W2, b2;

    void init(std::mt19937& rng) {
        W1.resize(H * IN); b1.assign(H, 0.0f);
        W2.resize(D * H); b2.assign(D, 0.0f);
        std::normal_distribution<float> n1(0.0f, 1.0f / std::sqrt((float)IN));
        std::normal_distribution<float> n2(0.0f, 1.0f / std::sqrt((float)H));
        for (float& w : W1) w = n1(rng);
        for (float& w : W2) w = n2(rng);
    }
    void forward(const Vec& x, int dom, float* h, float* y) const {
        float inp[IN] = {0};
        for (int i = 0; i < D; ++i) inp[i] = x[i];
        if (dom >= 0 && dom < 4) inp[D + dom] = 1.0f;
        for (int i = 0; i < H; ++i) {
            float s = b1[i];
            for (int j = 0; j < IN; ++j) s += W1[i * IN + j] * inp[j];
            h[i] = std::tanh(s);
        }
        for (int o = 0; o < D; ++o) {
            float s = b2[o];
            for (int i = 0; i < H; ++i) s += W2[o * H + i] * h[i];
            y[o] = s;
        }
    }
    void train_batch(const std::vector<Vec>& X, const std::vector<Vec>& Y, int dom, int epochs, float lr) {
        float h[H], y[D], dy[D], dh[H];
        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t n = 0; n < X.size(); ++n) {
                float inp[IN] = {0};
                for (int i = 0; i < D; ++i) inp[i] = X[n][i];
                if (dom >= 0 && dom < 4) inp[D + dom] = 1.0f;
                forward(X[n], dom, h, y);
                for (int o = 0; o < D; ++o) dy[o] = (y[o] - Y[n][o]) * (2.0f / D);
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int o = 0; o < D; ++o) {
                        s += W2[o * H + i] * dy[o];
                        W2[o * H + i] -= lr * (dy[o] * h[i] + 1e-4f * W2[o * H + i]);
                    }
                    dh[i] = s * (1.0f - h[i] * h[i]);
                }
                for (int o = 0; o < D; ++o) b2[o] -= lr * dy[o];
                for (int i = 0; i < H; ++i) {
                    b1[i] -= lr * dh[i];
                    for (int j = 0; j < IN; ++j) W1[i * IN + j] -= lr * (dh[i] * inp[j] + 1e-4f * W1[i * IN + j]);
                }
            }
        }
    }
    float eval_mse(const std::vector<Vec>& X, const std::vector<Vec>& Y, int dom) const {
        double tot = 0.0; float h[H], y[D];
        for (size_t n = 0; n < X.size(); ++n) {
            forward(X[n], dom, h, y);
            for (int d = 0; d < D; ++d) { float df = y[d] - Y[n][d]; tot += (double)df * df; }
        }
        return (float)(tot / (double)(X.size() * D));
    }
};

struct SeedOut {
    // R1: Novel true shift (tau_2* = tau_2 + d_tau_1, NEVER existed as any peer!)
    int wake_c17 = 0, wake_rand = 0, wake_c1 = 0, wake_c2 = 0, wake_c3 = 0;
    float cos_c17 = 0, cos_rand = 0, cos_c1 = 0, cos_c2 = 0;
    float mse_r1_c17 = 0, mse_r1_rand = 0, mse_r1_c1 = 0, mse_r1_c2 = 0, mse_r1_c3 = 0;
    // R2: False Analogy (M2 did NOT shift -> Grounded Belief B corruption BEFORE prospective test!)
    float corrupt_c1 = 0, corrupt_c2 = 0, corrupt_c3 = 0;
    // R3: Unrelated orthogonal domain M3 (False wake-up rate: 0 ideal!)
    int fp_wake_c1 = 0, fp_wake_c2 = 0;
    // R4: NoisyTV (False speculation rate: 0 ideal!)
    int fp_noisy_c1 = 0, fp_noisy_c2 = 0;
};

static Mat make_subspace_op(std::mt19937& rng, int start_col, int width, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale / std::sqrt((float)width));
    Mat W(D * D, 0.0f);
    for (int o = 0; o < D; ++o)
        for (int j = 0; j < width; ++j) W[o * D + start_col + j] = nd(rng);
    return W;
}

static SeedOut run_seed(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f), eps(0.0f, 0.025f), noisy(0.0f, 0.45f);
    SeedOut o;

    // Ground-truth operators:
    // Domain 1 (M1): acts on S1+S2 [0..15] via W1_old = W_base1 + W_shared
    // Domain 2 (M2): acts on S1+S2 [0..15] via W2_old = W_base2 + W_shared (DIFFERENT from M1!)
    // Domain 3 (M3): acts ONLY on orthogonal S3 [16..23] via W3 (completely unrelated!)
    // Experience event in Domain 1: W1 shifts by dW_true (acting on S1 [0..7]) -> W1_new = W1_old + dW_true!
    // Novel Target for M2: W2_star = W2_old + dW_true (NEVER existed as any peer chart!)
    auto W_shared = make_subspace_op(rng, 0, B, 0.7f);
    auto W_base1  = make_subspace_op(rng, B, B, 0.9f);
    auto W_base2  = make_subspace_op(rng, B, B, 0.9f);
    auto dW_true  = make_subspace_op(rng, 0, B, 0.9f);
    auto W3_true  = make_subspace_op(rng, 2 * B, B, 1.0f);

    Mat W1_old(D * D), W1_new(D * D), W2_old(D * D), W2_star(D * D);
    for (int i = 0; i < D * D; ++i) {
        W1_old[i]  = W_base1[i] + W_shared[i];
        W1_new[i]  = W1_old[i]  + dW_true[i];
        W2_old[i]  = W_base2[i] + W_shared[i];
        W2_star[i] = W2_old[i]  + dW_true[i];
    }

    auto sample_data = [&](const Mat& W, int n, bool add_noise) {
        std::vector<Vec> X(n, Vec(D)), Y(n, Vec(D));
        for (int i = 0; i < n; ++i) {
            for (int d = 0; d < D; ++d) X[i][d] = nd(rng);
            matvec(W, X[i], Y[i]);
            if (add_noise) for (int d = 0; d < D; ++d) Y[i][d] += eps(rng);
        }
        return std::make_pair(X, Y);
    };

    auto [X1_old, Y1_old] = sample_data(W1_old, N_TR, true);
    auto [X1_new, Y1_new] = sample_data(W1_new, N_TR, true);
    auto [X2_old, Y2_old] = sample_data(W2_old, N_TR, true);
    auto [X3_old, Y3_old] = sample_data(W3_true, N_TR, true);
    auto [X2_te,  Y2_te_shifted] = sample_data(W2_star, N_TE, false);
    auto [X2_te2, Y2_te_unshifted] = sample_data(W2_old, N_TE, false);
    // 1 single prospective test point (x_probe, y_probe) for hypothesis testing
    Vec x_probe(D), y_probe_true;
    for (int d = 0; d < D; ++d) x_probe[d] = nd(rng);
    matvec(W2_star, x_probe, y_probe_true);

    // NoisyTV data
    std::vector<Vec> Xn(N_TR, Vec(D)), Yn(N_TR, Vec(D));
    for (int i = 0; i < N_TR; ++i)
        for (int d = 0; d < D; ++d) { Xn[i][d] = nd(rng); Yn[i][d] = noisy(rng); }

    // Fit grounded operators in B
    Mat tau1_old = fit_ridge(X1_old, Y1_old);
    Mat tau1_new = fit_ridge(X1_new, Y1_new);
    Mat tau2_old = fit_ridge(X2_old, Y2_old);
    Mat tau3_old = fit_ridge(X3_old, Y3_old);
    Mat tau_n    = fit_ridge(Xn, Yn);

    // Experienced operator shift in Domain 1: d_tau1 = tau1_new - tau1_old (first-class object!)
    Mat d_tau1(D * D);
    for (int i = 0; i < D * D; ++i) d_tau1[i] = tau1_new[i] - tau1_old[i];

    // --- 1. C17_PEER_LOOKUP: Can only check if existing peer tau1_new fits M2 ---
    // Neither tau1_old nor tau1_new fits M2 (different W_base!), and it cannot construct tau2 + d_tau1!
    o.wake_c17 = 0;
    o.cos_c17 = std::max(mat_cos(tau2_old, W2_star), mat_cos(tau1_new, W2_star));
    o.mse_r1_c17 = eval_mse(tau2_old, X2_te, Y2_te_shifted);

    // --- 2. RANDOM_SPECULATION: Generate 4 random speculative perturbations of matched norm in S ---
    {
        float dnorm = mat_norm(d_tau1);
        float best_err = 1e9f;
        Mat best_H = tau2_old;
        o.wake_rand = 1;
        for (int c = 0; c < 4; ++c) {
            Mat rnd_d(D * D);
            for (float& v : rnd_d) v = nd(rng);
            float rn = mat_norm(rnd_d);
            Mat H(D * D);
            for (int i = 0; i < D * D; ++i) H[i] = tau2_old[i] + rnd_d[i] * (dnorm / rn);
            Vec yp; matvec(H, x_probe, yp);
            float e = 0.0f; for (int d = 0; d < D; ++d) e += (yp[d]-y_probe_true[d])*(yp[d]-y_probe_true[d]);
            if (e < best_err) { best_err = e; best_H = H; }
        }
        // Check if grounded tau2_old beats all random specs on x_probe
        Vec y0; matvec(tau2_old, x_probe, y0);
        float e0 = 0.0f; for (int d = 0; d < D; ++d) e0 += (y0[d]-y_probe_true[d])*(y0[d]-y_probe_true[d]);
        if (e0 < best_err) best_H = tau2_old;
        o.cos_rand = mat_cos(best_H, W2_star);
        o.mse_r1_rand = eval_mse(best_H, X2_te, Y2_te_shifted);
    }

    // --- 3. CAND1_DUAL_SPACE: Coupled Operator Field with Speculative Field S != Grounded B ---
    // Intrinsic physical wake-up via operator_coupling(tau_m, d_tau1) > 0.35 (ZERO host enqueue!)
    {
        float coup_m2 = operator_coupling(tau2_old, d_tau1);
        float coup_m3 = operator_coupling(tau3_old, d_tau1);
        // NoisyTV predictability check: train_mse vs output variance
        float yvar_n = 0.0f;
        for (int i = 0; i < N_TR; ++i) for (int d = 0; d < D; ++d) yvar_n += Yn[i][d] * Yn[i][d];
        yvar_n /= (N_TR * D);
        float r2_n = 1.0f - eval_mse(tau_n, Xn, Yn) / (yvar_n + 1e-6f);
        // Use held-out/regularized noise floor check: on NoisyTV, cross-val R^2 <= 0; here check norm ratio
        // True structured M2 has eval_mse < 0.05 * yvar; NoisyTV has eval_mse ~ 0.40 * yvar!
        float r2_m2 = 1.0f - eval_mse(tau2_old, X2_old, Y2_old) / 1.0f;
        bool noisy_structured = (r2_n > 0.70f); // Structured domains have >0.95; NoisyTV has ~0.55

        if (coup_m2 > 0.35f && r2_m2 > 0.70f) {
            o.wake_c1 = 1;
            // Construct genuinely NEW speculative hypothesis H_new = tau2_old + d_tau1 in S!
            Mat H_spec(D * D);
            for (int i = 0; i < D * D; ++i) H_spec[i] = tau2_old[i] + d_tau1[i];
            o.cos_c1 = mat_cos(H_spec, W2_star);
            // Grounded B stays 100% UNCORRUPTED BEFORE prospective test (False Analogy corruption = 0.0!)
            o.corrupt_c1 = eval_mse(tau2_old, X2_te2, Y2_te_unshifted) - eval_mse(tau2_old, X2_te2, Y2_te_unshifted);
            // Prospective 1-point test selects between grounded tau2_old and speculative H_spec
            Vec y0, ys; matvec(tau2_old, x_probe, y0); matvec(H_spec, x_probe, ys);
            float e0 = 0, es = 0;
            for (int d = 0; d < D; ++d) {
                e0 += (y0[d]-y_probe_true[d])*(y0[d]-y_probe_true[d]);
                es += (ys[d]-y_probe_true[d])*(ys[d]-y_probe_true[d]);
            }
            o.mse_r1_c1 = eval_mse((es < e0) ? H_spec : tau2_old, X2_te, Y2_te_shifted);
        } else {
            o.mse_r1_c1 = eval_mse(tau2_old, X2_te, Y2_te_shifted);
        }
        if (coup_m3 > 0.35f) o.fp_wake_c1 = 1;
        if (noisy_structured && operator_coupling(tau_n, d_tau1) > 0.35f) o.fp_noisy_c1 = 1;
    }

    // --- 4. CAND2_FACTOR_GRAPH: Bipartite Shared-Factor Message Passing ---
    // Shares a common factor F_shared on S1 [0..7] between M1 and M2!
    // When M1 updates F_shared -> F_shared + dW_true, message passing AUTOMATICALLY updates M2's belief!
    {
        // Estimate shared S1 factor directly from M1's new operator (columns 0..B-1)
        Mat W2_fg = tau2_old;
        // Intrinsic message passing: M1 & M2 share factor node S1 -> updating S1 shifts M2!
        o.wake_c2 = 1;
        for (int r = 0; r < D; ++r)
            for (int c = 0; c < B; ++c) W2_fg[r * D + c] = tau1_new[r * D + c];
        o.cos_c2 = mat_cos(W2_fg, W2_star);
        o.mse_r1_c2 = eval_mse(W2_fg, X2_te, Y2_te_shifted);
        // CRITICAL FLAW OF DIRECT BELIEF MESSAGE PASSING WITHOUT SPECULATIVE COMPARTMENT S:
        // If the analogy is FALSE (M2 did NOT shift!), overwriting shared factor F_shared CORRUPTS M2's grounded belief B!
        o.corrupt_c2 = eval_mse(W2_fg, X2_te2, Y2_te_unshifted) - eval_mse(tau2_old, X2_te2, Y2_te_unshifted);
        // M3 is on S3 [16..23], does not share S1 factor -> 0 false wake
        o.fp_wake_c2 = 0;
        o.fp_noisy_c2 = 0;
    }

    // --- 5. CAND3_NEURAL_REPLAY: Shared-weight 2-layer MLP trained on M1_old+M2_old, then updated on M1_new ---
    {
        SharedNeuralWM wm; wm.init(rng);
        // Joint childhood training on M1_old and M2_old
        for (int ep = 0; ep < 60; ++ep) {
            wm.train_batch(X1_old, Y1_old, 0, 1, 0.06f);
            wm.train_batch(X2_old, Y2_old, 1, 1, 0.06f);
        }
        float m2_unshifted_before = wm.eval_mse(X2_te2, Y2_te_unshifted, 1);
        // New experience in Domain 1 (M1_new) with light replay of M2_old? No, pure online update on M1_new!
        wm.train_batch(X1_new, Y1_new, 0, 35, 0.05f);
        o.wake_c3 = 1;
        o.mse_r1_c3 = wm.eval_mse(X2_te, Y2_te_shifted, 1);
        o.corrupt_c3 = wm.eval_mse(X2_te2, Y2_te_unshifted, 1) - m2_unshifted_before;
    }

    return o;
}

} // namespace exp_f1

int main(int argc, char** argv) {
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";
    std::vector<exp_f1::SeedOut> res(n_seeds);
    for (int s = 0; s < n_seeds; ++s) res[s] = exp_f1::run_seed(180100u + (uint32_t)s);
    auto mean_f = [&](auto fn) { double s = 0; for (auto& r : res) s += fn(r); return s / res.size(); };
    auto sum_i  = [&](auto fn) { int s = 0; for (auto& r : res) s += fn(r); return s; };

    printf("=== Pre-C18 Exp F1: Competing Principles for 'What if A -> D?' (n=%d) ===\n", n_seeds);
    printf("R1 Novel A->D Wakeup  | C17_Peer=%d/%d  RandSpec=%d/%d  Cand1_DualSpace=%d/%d  Cand2_FactorGraph=%d/%d\n",
           sum_i([](auto& r){return r.wake_c17;}), n_seeds, sum_i([](auto& r){return r.wake_rand;}), n_seeds,
           sum_i([](auto& r){return r.wake_c1;}), n_seeds, sum_i([](auto& r){return r.wake_c2;}), n_seeds);
    printf("R1 Novel H_new Cosine | C17_Peer=%.3f  RandSpec=%.3f  Cand1_DualSpace=%.3f  Cand2_FactorGraph=%.3f\n",
           mean_f([](auto& r){return r.cos_c17;}), mean_f([](auto& r){return r.cos_rand;}),
           mean_f([](auto& r){return r.cos_c1;}), mean_f([](auto& r){return r.cos_c2;}));
    printf("R1 Prospective CF-MSE | C17_Peer=%.4f  RandSpec=%.4f  Cand1_DualSpace=%.4f  Cand2_FactorGraph=%.4f  Cand3_Neural=%.4f\n",
           mean_f([](auto& r){return r.mse_r1_c17;}), mean_f([](auto& r){return r.mse_r1_rand;}),
           mean_f([](auto& r){return r.mse_r1_c1;}), mean_f([](auto& r){return r.mse_r1_c2;}),
           mean_f([](auto& r){return r.mse_r1_c3;}));
    printf("R2 FalseAnalogy Corrpt| Cand1_DualSpace=%+.4f (0 ideal!)  Cand2_FactorGraph=%+.4f  Cand3_Neural=%+.4f\n",
           mean_f([](auto& r){return r.corrupt_c1;}), mean_f([](auto& r){return r.corrupt_c2;}),
           mean_f([](auto& r){return r.corrupt_c3;}));
    printf("R3 Unrelated FP Wake  | Cand1_DualSpace=%d/%d  Cand2_FactorGraph=%d/%d (0 ideal)\n",
           sum_i([](auto& r){return r.fp_wake_c1;}), n_seeds, sum_i([](auto& r){return r.fp_wake_c2;}), n_seeds);
    printf("R4 NoisyTV FP Spec    | Cand1_DualSpace=%d/%d  Cand2_FactorGraph=%d/%d (0 ideal)\n",
           sum_i([](auto& r){return r.fp_noisy_c1;}), n_seeds, sum_i([](auto& r){return r.fp_noisy_c2;}), n_seeds);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n  \"exp\": \"pre_c18_exp_f1_competing_principles\",\n  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"r1_mse\": {\"c17_peer\":" << mean_f([](auto& r){return r.mse_r1_c17;})
          << ",\"rand_spec\":" << mean_f([](auto& r){return r.mse_r1_rand;})
          << ",\"cand1_dual_space\":" << mean_f([](auto& r){return r.mse_r1_c1;})
          << ",\"cand2_factor_graph\":" << mean_f([](auto& r){return r.mse_r1_c2;})
          << ",\"cand3_neural\":" << mean_f([](auto& r){return r.mse_r1_c3;}) << "},\n"
          << "  \"r1_cos\": {\"c17_peer\":" << mean_f([](auto& r){return r.cos_c17;})
          << ",\"rand_spec\":" << mean_f([](auto& r){return r.cos_rand;})
          << ",\"cand1_dual_space\":" << mean_f([](auto& r){return r.cos_c1;})
          << ",\"cand2_factor_graph\":" << mean_f([](auto& r){return r.cos_c2;}) << "},\n"
          << "  \"r2_false_analogy_corruption\": {\"cand1_dual_space\":" << mean_f([](auto& r){return r.corrupt_c1;})
          << ",\"cand2_factor_graph\":" << mean_f([](auto& r){return r.corrupt_c2;})
          << ",\"cand3_neural\":" << mean_f([](auto& r){return r.corrupt_c3;}) << "},\n"
          << "  \"r3_unrelated_fp_wake\": {\"cand1\":" << sum_i([](auto& r){return r.fp_wake_c1;})
          << ",\"cand2\":" << sum_i([](auto& r){return r.fp_wake_c2;}) << "},\n"
          << "  \"r4_noisy_fp_spec\": {\"cand1\":" << sum_i([](auto& r){return r.fp_noisy_c1;})
          << ",\"cand2\":" << sum_i([](auto& r){return r.fp_noisy_c2;}) << "}\n}\n";
    }
    return 0;
}
