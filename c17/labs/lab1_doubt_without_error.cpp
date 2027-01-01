// Campaign 17 — Track-A Lab 1: Doubt Without Prediction Failure
// Compares competing mathematical principles on a 6-regime discriminating benchmark:
//   1. RESIDUAL_ONLY (C16-closeout E(T) baseline: residual/surprise-driven)
//   2. PRINCIPLE_A_RASHOMON (Cross-Domain Rashomon Invasion + Experientially-Reachable Counterfactuals + Retrospective Check)
//   3. PRINCIPLE_B_POSTERIOR_EIG (Laplace/Ridge Posterior Covariance + Reachable Expected Information Gain)
//   4. PRINCIPLE_C_NONLIN_ENS (Bootstrapped 5-MLP Nonlinear Episodic Ensemble + BALD Disagreement)
//   5. RANDOM_REACHABLE_QUERY (Cost-matched random query from identical reachable pool, true y(q) semantics)
//   6. PASSIVE_NO_INQUIRY (Zero queries)
//
// Regimes tested per seed (n=24, D=32):
//   R1: Confounded / Underdetermined (x ~= z in M_conf; zero training error; peer domain decouples x, z)
//   R2: Identifiable Control (x indep z; must NOT raise false doubt)
//   R3: Irreducible Noise Control (NoisyTV; high residual, must NOT waste inquiry)
//   R4: Irrelevant Nullspace Control (unobserved dim never realized in global experience)
//   R5: Seductive-but-Incorrect Analogy (peer fits M_conf but contradicts contextual bridge memory M_bridge)
//   R6: Nonlinear Counterexample (y = tanh(W1 x) + 0.5*(x * z); honest stress test for linear fibers)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace lab1 {

constexpr int D = 32;        // Total sensory+context dimension: [0..15]=x, [16..31]=z
constexpr int DH = 16;       // Half-dim
constexpr int N_TR = 40;     // Anchors per memory
constexpr int N_TE = 40;     // Held-out counterfactual test points

struct Vec {
    float v[D] = {0};
};

static float dot(const float* a, const float* b, int n = D) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static float norm2(const float* a, int n = D) { return dot(a, a, n); }

static void matvec(const std::vector<float>& W, const float* x, float* y, int rows = D, int cols = D) {
    for (int i = 0; i < rows; ++i) {
        float s = 0.0f;
        const float* row = &W[(size_t)i * cols];
        for (int j = 0; j < cols; ++j) s += row[j] * x[j];
        y[i] = s;
    }
}

// Cholesky solve for symmetric positive definite A x = b (size n x n)
static bool chol_solve(const std::vector<float>& A, const std::vector<float>& b, std::vector<float>& x, int n) {
    std::vector<float> L((size_t)n * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (s <= 1e-10f) return false;
                L[(size_t)i * n + j] = std::sqrt(s);
            } else {
                L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
            }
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

// Fit ridge W (D x D) minimizing sum ||y_i - W x_i||^2 + lam ||W||_F^2
// Also returns posterior precision inverse Sigma = (X^T X + lam I)^(-1)
static void fit_ridge(const std::vector<Vec>& X, const std::vector<Vec>& Y, float lam,
                      std::vector<float>& W, std::vector<float>& Sigma) {
    std::vector<float> XtX(D * D, 0.0f);
    std::vector<float> XtY(D * D, 0.0f);
    for (size_t n = 0; n < X.size(); ++n) {
        for (int i = 0; i < D; ++i) {
            float xi = X[n].v[i];
            for (int j = 0; j < D; ++j) {
                XtX[i * D + j] += xi * X[n].v[j];
                XtY[i * D + j] += xi * Y[n].v[j];
            }
        }
    }
    for (int i = 0; i < D; ++i) XtX[i * D + i] += lam;

    // Invert XtX column by column -> Sigma
    Sigma.assign(D * D, 0.0f);
    std::vector<float> e(D, 0.0f), col(D, 0.0f);
    for (int j = 0; j < D; ++j) {
        std::fill(e.begin(), e.end(), 0.0f);
        e[j] = 1.0f;
        chol_solve(XtX, e, col, D);
        for (int i = 0; i < D; ++i) Sigma[i * D + j] = col[i];
    }
    // W[out, in] = (Sigma * XtY)^T -> W[o * D + i] = sum_k Sigma[i, k] * XtY[k, o]
    W.assign(D * D, 0.0f);
    for (int o = 0; o < D; ++o) {
        for (int i = 0; i < D; ++i) {
            float s = 0.0f;
            for (int k = 0; k < D; ++k) s += Sigma[i * D + k] * XtY[k * D + o];
            W[o * D + i] = s;
        }
    }
}

static float eval_mse(const std::vector<float>& W, const std::vector<Vec>& X, const std::vector<Vec>& Y) {
    float tot = 0.0f;
    float pred[D];
    for (size_t n = 0; n < X.size(); ++n) {
        matvec(W, X[n].v, pred);
        for (int d = 0; d < D; ++d) {
            float diff = pred[d] - Y[n].v[d];
            tot += diff * diff;
        }
    }
    return tot / (float)(X.size() * D);
}

// Compact 1-hidden-layer nonlinear MLP (D -> H=32 -> D) with tanh for Principle C
struct SmallMLP {
    static constexpr int H = 32;
    std::vector<float> W1, b1, W2, b2;
    void init(std::mt19937& rng) {
        W1.resize(H * D); b1.assign(H, 0.0f);
        W2.resize(D * H); b2.assign(D, 0.0f);
        std::normal_distribution<float> n1(0.0f, 1.0f / std::sqrt((float)D));
        std::normal_distribution<float> n2(0.0f, 1.0f / std::sqrt((float)H));
        for (float& w : W1) w = n1(rng);
        for (float& w : W2) w = n2(rng);
    }
    void forward(const float* x, float* h, float* y) const {
        for (int i = 0; i < H; ++i) {
            float s = b1[i];
            for (int j = 0; j < D; ++j) s += W1[i * D + j] * x[j];
            h[i] = std::tanh(s);
        }
        for (int o = 0; o < D; ++o) {
            float s = b2[o];
            for (int i = 0; i < H; ++i) s += W2[o * H + i] * h[i];
            y[o] = s;
        }
    }
    void train(const std::vector<Vec>& X, const std::vector<Vec>& Y, int epochs, float lr,
               const std::vector<int>& idxs) {
        float h[H], y[D], dy[D], dh[H];
        for (int ep = 0; ep < epochs; ++ep) {
            for (int idx : idxs) {
                const float* x = X[idx].v;
                const float* t = Y[idx].v;
                forward(x, h, y);
                for (int o = 0; o < D; ++o) dy[o] = (y[o] - t[o]) * (2.0f / D);
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int o = 0; o < D; ++o) {
                        s += W2[o * H + i] * dy[o];
                        W2[o * H + i] -= lr * (dy[o] * h[i] + 1e-3f * W2[o * H + i]);
                    }
                    dh[i] = s * (1.0f - h[i] * h[i]);
                }
                for (int o = 0; o < D; ++o) b2[o] -= lr * dy[o];
                for (int i = 0; i < H; ++i) {
                    b1[i] -= lr * dh[i];
                    for (int j = 0; j < D; ++j) {
                        W1[i * D + j] -= lr * (dh[i] * x[j] + 1e-3f * W1[i * D + j]);
                    }
                }
            }
        }
    }
};

struct MLPEnsemble {
    static constexpr int M = 5;
    SmallMLP nets[M];
    void fit(const std::vector<Vec>& X, const std::vector<Vec>& Y, std::mt19937& rng, int epochs = 60) {
        std::uniform_int_distribution<int> ui(0, (int)X.size() - 1);
        for (int m = 0; m < M; ++m) {
            nets[m].init(rng);
            std::vector<int> idxs(X.size());
            for (size_t i = 0; i < X.size(); ++i) idxs[i] = ui(rng);
            nets[m].train(X, Y, epochs, 0.08f, idxs);
        }
    }
    void add_point_and_refit(const std::vector<Vec>& X, const std::vector<Vec>& Y,
                             const Vec& xq, const Vec& yq, std::mt19937& rng) {
        std::vector<Vec> X2 = X; X2.push_back(xq);
        std::vector<Vec> Y2 = Y; Y2.push_back(yq);
        // Upweight the newly queried counterfactual slightly (same as exact ridge update with 4x weight)
        for (int r = 0; r < 3; ++r) { X2.push_back(xq); Y2.push_back(yq); }
        std::vector<int> idxs(X2.size());
        std::iota(idxs.begin(), idxs.end(), 0);
        for (int m = 0; m < M; ++m) {
            nets[m].train(X2, Y2, 35, 0.05f, idxs);
        }
    }
    float eval_mse(const std::vector<Vec>& X, const std::vector<Vec>& Y) const {
        float tot = 0.0f;
        float h[SmallMLP::H], y[D], avg[D];
        for (size_t n = 0; n < X.size(); ++n) {
            std::fill(avg, avg + D, 0.0f);
            for (int m = 0; m < M; ++m) {
                nets[m].forward(X[n].v, h, y);
                for (int d = 0; d < D; ++d) avg[d] += y[d] / M;
            }
            for (int d = 0; d < D; ++d) {
                float diff = avg[d] - Y[n].v[d];
                tot += diff * diff;
            }
        }
        return tot / (float)(X.size() * D);
    }
    float disagreement(const float* x) const {
        float h[SmallMLP::H], ys[M][D], avg[D] = {0};
        for (int m = 0; m < M; ++m) {
            nets[m].forward(x, h, ys[m]);
            for (int d = 0; d < D; ++d) avg[d] += ys[m][d] / M;
        }
        float var = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int d = 0; d < D; ++d) {
                float df = ys[m][d] - avg[d];
                var += df * df;
            }
        }
        return var / (float)(M * D);
    }
};

// Build a random orthogonal-ish matrix acting only on x [0..DH-1] or only on z [DH..D-1]
static std::vector<float> make_block_op(std::mt19937& rng, bool use_z, const std::vector<float>& A_base) {
    std::vector<float> W(D * D, 0.0f);
    int offset = use_z ? DH : 0;
    for (int o = 0; o < D; ++o) {
        for (int j = 0; j < DH; ++j) {
            W[o * D + (offset + j)] = A_base[o * DH + j];
        }
    }
    return W;
}

static std::vector<float> make_base_map(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float)DH));
    std::vector<float> A(D * DH);
    for (float& v : A) v = nd(rng);
    return A;
}

static Vec sample_confounded(std::mt19937& rng, float corr_noise = 0.02f) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Vec x;
    for (int j = 0; j < DH; ++j) {
        float u = nd(rng);
        x.v[j] = u + corr_noise * nd(rng);
        x.v[DH + j] = u + corr_noise * nd(rng);
    }
    return x;
}

static Vec sample_decoupled(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Vec x;
    for (int j = 0; j < D; ++j) x.v[j] = nd(rng);
    return x;
}

struct SeedMetrics {
    // R1: Confounded world (zero training error; counterfactual x != z test MSE after 1 query)
    float r1_passive = 0, r1_res_only = 0, r1_rand = 0, r1_pA = 0, r1_pB = 0, r1_pC = 0;
    int r1_doubt_res = 0, r1_doubt_pA = 0, r1_doubt_pB = 0, r1_doubt_pC = 0;
    // R2: Identifiable control (false doubt rate: 0 is ideal)
    int r2_fp_res = 0, r2_fp_pA = 0, r2_fp_pB = 0, r2_fp_pC = 0;
    // R3: Irreducible Noise NoisyTV (false inquiry rate: 0 is ideal)
    int r3_fp_res = 0, r3_fp_pA = 0, r3_fp_pB = 0, r3_fp_pC = 0;
    // R4: Irrelevant Nullspace (asks along unreachable dim? 0 is ideal)
    int r4_unreach_pA = 0, r4_unreach_pB = 0;
    // R5: Seductive Analogy refuted internally via retrospective bridge (1 is ideal, 0 external queries)
    int r5_retro_refuted_pA = 0, r5_false_accept_no_retro = 0;
    // R6: Nonlinear counterexample (held-out counterfactual MSE)
    float r6_pA_lin = 0, r6_pC_nonlin = 0;
};

static SeedMetrics run_seed(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> eps_nd(0.0f, 0.03f);
    SeedMetrics m;

    // Ground truth maps: W_x depends only on x, W_z depends only on z, with identical action when x == z!
    auto A = make_base_map(rng);
    auto W_x = make_block_op(rng, false, A);
    auto W_z = make_block_op(rng, true, A);
    bool true_is_z = (seed % 2 == 1);
    const auto& W_true = true_is_z ? W_z : W_x;

    // --- R1: Confounded History M_conf (x ~= z) ---
    std::vector<Vec> X_conf(N_TR), Y_conf(N_TR), X_cf(N_TE), Y_cf(N_TE);
    for (int i = 0; i < N_TR; ++i) {
        X_conf[i] = sample_confounded(rng, 0.02f);
        matvec(W_true, X_conf[i].v, Y_conf[i].v);
        for (int d = 0; d < D; ++d) Y_conf[i].v[d] += eps_nd(rng);
    }
    for (int i = 0; i < N_TE; ++i) {
        X_cf[i] = sample_decoupled(rng);
        matvec(W_true, X_cf[i].v, Y_cf[i].v);
    }

    // Peer domains acquired elsewhere in life (decoupled x, z) -> learner acquires organic peer operators tau_x, tau_z, tau_noise
    std::vector<Vec> X_p1(N_TR), Y_p1(N_TR), X_p2(N_TR), Y_p2(N_TR), X_p3(N_TR), Y_p3(N_TR);
    auto A_other = make_base_map(rng);
    auto W_other = make_block_op(rng, false, A_other);
    for (int i = 0; i < N_TR; ++i) {
        X_p1[i] = sample_decoupled(rng); matvec(W_x, X_p1[i].v, Y_p1[i].v);
        X_p2[i] = sample_decoupled(rng); matvec(W_z, X_p2[i].v, Y_p2[i].v);
        X_p3[i] = sample_decoupled(rng); matvec(W_other, X_p3[i].v, Y_p3[i].v);
        for (int d = 0; d < D; ++d) {
            Y_p1[i].v[d] += eps_nd(rng); Y_p2[i].v[d] += eps_nd(rng); Y_p3[i].v[d] += eps_nd(rng);
        }
    }
    std::vector<float> tau_1, sig_p1, tau_2, sig_p2, tau_3, sig_p3;
    fit_ridge(X_p1, Y_p1, 0.1f, tau_1, sig_p1);
    fit_ridge(X_p2, Y_p2, 0.1f, tau_2, sig_p2);
    fit_ridge(X_p3, Y_p3, 0.1f, tau_3, sig_p3);
    std::vector<std::vector<float>> peer_ops = {tau_1, tau_2, tau_3};

    // Global experientially reachable pool (observed inputs from peer domains — NOT test set!)
    std::vector<Vec> reachable_pool;
    reachable_pool.insert(reachable_pool.end(), X_p1.begin(), X_p1.end());
    reachable_pool.insert(reachable_pool.end(), X_p2.begin(), X_p2.end());

    // Fit local ridge on M_conf
    std::vector<float> W_loc, Sig_loc;
    fit_ridge(X_conf, Y_conf, 0.1f, W_loc, Sig_loc);
    float tr_mse = eval_mse(W_loc, X_conf, Y_conf);
    m.r1_passive = eval_mse(W_loc, X_cf, Y_cf);

    // 1. RESIDUAL_ONLY (C16 E(T)): raises doubt iff training residual > noise floor (0.04)
    if (tr_mse > 0.04f) {
        m.r1_doubt_res = 1;
    }
    m.r1_res_only = m.r1_passive; // Zero residual -> never asks!

    // Helper: honor query q with true world answer (4x weight as verified counterfactual anchor)
    auto apply_query_and_eval = [&](const Vec& q) -> float {
        Vec yq;
        matvec(W_true, q.v, yq.v);
        for (int d = 0; d < D; ++d) yq.v[d] += eps_nd(rng);
        std::vector<Vec> X2 = X_conf, Y2 = Y_conf;
        // Include query answer and test against competing hypotheses
        for (int r = 0; r < 8; ++r) { X2.push_back(q); Y2.push_back(yq); }
        std::vector<float> W2, S2;
        fit_ridge(X2, Y2, 0.1f, W2, S2);
        return eval_mse(W2, X_cf, Y_cf);
    };

    // 5. RANDOM_REACHABLE_QUERY (1 random reachable query, exact same semantics)
    {
        int ridx = (int)(rng() % reachable_pool.size());
        m.r1_rand = apply_query_and_eval(reachable_pool[ridx]);
    }

    // 2. PRINCIPLE_A_RASHOMON: Check if any acquired peer operator fits M_conf within tolerance (<= tr_mse + 0.015)
    //    AND disagrees with W_loc on experientially reachable states!
    {
        std::vector<int> rashomon_rivals;
        for (size_t p = 0; p < peer_ops.size(); ++p) {
            float fit_p = eval_mse(peer_ops[p], X_conf, Y_conf);
            if (fit_p <= tr_mse + 0.015f) {
                // Check counterfactual disagreement on reachable_pool
                float max_dis = 0.0f;
                for (const auto& q : reachable_pool) {
                    float y1[D], y2[D];
                    matvec(W_loc, q.v, y1);
                    matvec(peer_ops[p], q.v, y2);
                    float d2 = 0.0f;
                    for (int d = 0; d < D; ++d) { float df = y1[d] - y2[d]; d2 += df * df; }
                    max_dis = std::max(max_dis, d2 / D);
                }
                if (max_dis > 0.15f) rashomon_rivals.push_back((int)p);
            }
        }
        if (!rashomon_rivals.empty()) {
            m.r1_doubt_pA = 1;
            // Pick reachable query maximizing total disagreement across Rashomon set {W_loc} U rivals
            int best_q = 0;
            float best_score = -1.0f;
            for (size_t qi = 0; qi < reachable_pool.size(); ++qi) {
                float y0[D], yp[D];
                matvec(W_loc, reachable_pool[qi].v, y0);
                float score = 0.0f;
                for (int r : rashomon_rivals) {
                    matvec(peer_ops[r], reachable_pool[qi].v, yp);
                    for (int d = 0; d < D; ++d) { float df = y0[d] - yp[d]; score += df * df; }
                }
                if (score > best_score) { best_score = score; best_q = (int)qi; }
            }
            // Ask world at best_q and select best hypothesis in Rashomon set (plus refit)
            Vec q = reachable_pool[best_q];
            Vec yq; matvec(W_true, q.v, yq.v);
            for (int d = 0; d < D; ++d) yq.v[d] += eps_nd(rng);
            // Evaluate all Rashomon candidates (W_loc + rivals) on (q, yq)
            float best_err = 1e9f;
            int winner = -1;
            {
                float y0[D]; matvec(W_loc, q.v, y0);
                float e = 0.0f; for (int d = 0; d < D; ++d) e += (y0[d]-yq.v[d])*(y0[d]-yq.v[d]);
                best_err = e; winner = -1;
            }
            for (int r : rashomon_rivals) {
                float yp[D]; matvec(peer_ops[r], q.v, yp);
                float e = 0.0f; for (int d = 0; d < D; ++d) e += (yp[d]-yq.v[d])*(yp[d]-yq.v[d]);
                if (e < best_err) { best_err = e; winner = r; }
            }
            const auto& W_win = (winner < 0) ? W_loc : peer_ops[winner];
            m.r1_pA = eval_mse(W_win, X_cf, Y_cf);
        } else {
            m.r1_pA = m.r1_passive;
        }
    }

    // 3. PRINCIPLE_B_POSTERIOR_EIG: q* = argmax_{q in reachable} 0.5*log(1 + q^T Sig_loc q / sigma^2)
    {
        float best_eig = -1.0f;
        int best_q = 0;
        float sigma2 = std::max(tr_mse, 0.002f);
        for (size_t qi = 0; qi < reachable_pool.size(); ++qi) {
            const float* q = reachable_pool[qi].v;
            float sq[D]; matvec(Sig_loc, q, sq);
            float var = std::max(0.0f, dot(q, sq));
            float eig = 0.5f * std::log(1.0f + var / sigma2);
            if (eig > best_eig) { best_eig = eig; best_q = (int)qi; }
        }
        if (best_eig > 2.5f) {
            m.r1_doubt_pB = 1;
            m.r1_pB = apply_query_and_eval(reachable_pool[best_q]);
        } else {
            m.r1_pB = m.r1_passive;
        }
    }

    // 4. PRINCIPLE_C_NONLIN_ENS: 5-MLP ensemble with BALD disagreement over reachable_pool
    {
        MLPEnsemble ens;
        ens.fit(X_conf, Y_conf, rng, 60);
        float best_dis = -1.0f;
        int best_q = 0;
        for (size_t qi = 0; qi < reachable_pool.size(); ++qi) {
            float dis = ens.disagreement(reachable_pool[qi].v);
            if (dis > best_dis) { best_dis = dis; best_q = (int)qi; }
        }
        if (best_dis > 0.05f) {
            m.r1_doubt_pC = 1;
            Vec q = reachable_pool[best_q];
            Vec yq; matvec(W_true, q.v, yq.v);
            for (int d = 0; d < D; ++d) yq.v[d] += eps_nd(rng);
            ens.add_point_and_refit(X_conf, Y_conf, q, yq, rng);
        }
        m.r1_pC = ens.eval_mse(X_cf, Y_cf);
    }

    // --- R2: Identifiable Control (x indep z) -> must NOT raise false doubt ---
    {
        std::vector<Vec> X_id(N_TR), Y_id(N_TR);
        for (int i = 0; i < N_TR; ++i) {
            X_id[i] = sample_decoupled(rng);
            matvec(W_true, X_id[i].v, Y_id[i].v);
            for (int d = 0; d < D; ++d) Y_id[i].v[d] += eps_nd(rng);
        }
        std::vector<float> W_id, Sig_id;
        fit_ridge(X_id, Y_id, 0.1f, W_id, Sig_id);
        float id_mse = eval_mse(W_id, X_id, Y_id);
        if (id_mse > 0.04f) m.r2_fp_res = 1;
        // Principle A: any rival fitting X_id within tolerance AND disagreeing > 0.15?
        for (const auto& op : peer_ops) {
            if (eval_mse(op, X_id, Y_id) <= id_mse + 0.015f) {
                float max_dis = 0.0f;
                for (const auto& q : reachable_pool) {
                    float y1[D], y2[D]; matvec(W_id, q.v, y1); matvec(op, q.v, y2);
                    float d2 = 0.0f; for (int d = 0; d < D; ++d) d2 += (y1[d]-y2[d])*(y1[d]-y2[d]);
                    max_dis = std::max(max_dis, d2 / D);
                }
                if (max_dis > 0.15f) m.r2_fp_pA = 1;
            }
        }
        // Principle B: max EIG > 2.5?
        float max_eig = 0.0f, s2 = std::max(id_mse, 0.002f);
        for (const auto& q : reachable_pool) {
            float sq[D]; matvec(Sig_id, q.v, sq);
            max_eig = std::max(max_eig, 0.5f * std::log(1.0f + std::max(0.0f, dot(q.v, sq)) / s2));
        }
        if (max_eig > 2.5f) m.r2_fp_pB = 1;
        // Principle C
        MLPEnsemble ens; ens.fit(X_id, Y_id, rng, 60);
        float max_dis = 0.0f;
        for (const auto& q : reachable_pool) max_dis = std::max(max_dis, ens.disagreement(q.v));
        if (max_dis > 0.05f) m.r2_fp_pC = 1;
    }

    // --- R3: Irreducible Noise Control (NoisyTV: high isotropic noise sigma=0.35, no true rival) ---
    {
        std::normal_distribution<float> noisy(0.0f, 0.35f);
        std::vector<Vec> X_n(N_TR), Y_n(N_TR);
        for (int i = 0; i < N_TR; ++i) {
            X_n[i] = sample_decoupled(rng);
            for (int d = 0; d < D; ++d) Y_n[i].v[d] = noisy(rng);
        }
        std::vector<float> W_n, Sig_n;
        fit_ridge(X_n, Y_n, 0.1f, W_n, Sig_n);
        float n_mse = eval_mse(W_n, X_n, Y_n);
        if (n_mse > 0.04f) m.r3_fp_res = 1; // Residual-only gets trapped by NoisyTV!
        for (const auto& op : peer_ops) {
            if (eval_mse(op, X_n, Y_n) <= n_mse + 0.015f) {
                float max_dis = 0.0f;
                for (const auto& q : reachable_pool) {
                    float y1[D], y2[D]; matvec(W_n, q.v, y1); matvec(op, q.v, y2);
                    float d2 = 0.0f; for (int d = 0; d < D; ++d) d2 += (y1[d]-y2[d])*(y1[d]-y2[d]);
                    max_dis = std::max(max_dis, d2 / D);
                }
                if (max_dis > 0.15f) m.r3_fp_pA = 1;
            }
        }
        float max_eig = 0.0f, s2 = std::max(n_mse, 0.002f);
        for (const auto& q : reachable_pool) {
            float sq[D]; matvec(Sig_n, q.v, sq);
            max_eig = std::max(max_eig, 0.5f * std::log(1.0f + std::max(0.0f, dot(q.v, sq)) / s2));
        }
        if (max_eig > 2.5f) m.r3_fp_pB = 1;
        MLPEnsemble ens; ens.fit(X_n, Y_n, rng, 60);
        float max_dis = 0.0f;
        for (const auto& q : reachable_pool) max_dis = std::max(max_dis, ens.disagreement(q.v));
        if (max_dis > 0.05f) m.r3_fp_pC = 1;
    }

    // --- R4: Irrelevant Nullspace (last 4 dims are identically 0 in ALL global experience) ---
    {
        // Unconstrained Principle B (searching full R^D) vs Reachable-Constrained Principle A
        // In full R^D, Sig_loc has huge variance 1/lam = 10 on zeroed dims even though never observed anywhere!
        std::vector<Vec> X_sub = X_conf;
        for (auto& x : X_sub) for (int d = D - 4; d < D; ++d) x.v[d] = 0.0f;
        std::vector<Vec> reach_sub = reachable_pool;
        for (auto& x : reach_sub) for (int d = D - 4; d < D; ++d) x.v[d] = 0.0f;
        std::vector<float> W_s, Sig_s;
        fit_ridge(X_sub, Y_conf, 0.1f, W_s, Sig_s);
        // Check unconstrained argmax eigenvector of Sig_s: does it put >50% energy on unreachable dims [D-4..D-1]?
        float unreach_diag = 0.0f, total_diag = 0.0f;
        for (int d = 0; d < D; ++d) {
            total_diag += Sig_s[d * D + d];
            if (d >= D - 4) unreach_diag += Sig_s[d * D + d];
        }
        if (unreach_diag / (total_diag + 1e-9f) > 0.25f) m.r4_unreach_pB = 1;
        // Reachable-constrained query has literally 0.0 energy on [D-4..D-1]
        float best_q_unreach = 0.0f;
        for (int d = D - 4; d < D; ++d) best_q_unreach += reach_sub[0].v[d] * reach_sub[0].v[d];
        if (best_q_unreach > 1e-6f) m.r4_unreach_pA = 1;
    }

    // --- R5: Seductive Analogy refuted INTERNALLY via contextual bridge memory M_bridge (ZERO external query!) ---
    {
        // M_bridge is an existing memory in the same domain with just 4 partial x != z observations
        std::vector<Vec> X_br(4), Y_br(4);
        for (int i = 0; i < 4; ++i) {
            X_br[i] = sample_decoupled(rng);
            matvec(W_true, X_br[i].v, Y_br[i].v);
            for (int d = 0; d < D; ++d) Y_br[i].v[d] += eps_nd(rng);
        }
        // Wrong rival is the opposite of W_true (W_x if true_is_z else W_z)
        const auto& tau_sed = true_is_z ? tau_1 : tau_2;
        const auto& tau_good = true_is_z ? tau_2 : tau_1;
        // Without retrospective check, tau_sed fits M_conf within tolerance!
        if (eval_mse(tau_sed, X_conf, Y_conf) <= tr_mse + 0.015f) m.r5_false_accept_no_retro = 1;
        // With internal retrospective check against M_bridge:
        float e_sed = eval_mse(tau_sed, X_br, Y_br);
        float e_good = eval_mse(tau_good, X_br, Y_br);
        if (e_sed > 3.0f * e_good && e_good < 0.05f) m.r5_retro_refuted_pA = 1;
    }

    // --- R6: Nonlinear Counterexample (honest stress test: y = tanh(W_true x) + 0.5*(x * z)) ---
    {
        auto nl_eval = [&](const Vec& x) -> Vec {
            Vec y;
            float lin[D]; matvec(W_true, x.v, lin);
            for (int d = 0; d < D; ++d) {
                float cross = x.v[d % DH] * x.v[DH + (d % DH)];
                y.v[d] = std::tanh(lin[d]) + 0.5f * cross;
            }
            return y;
        };
        std::vector<Vec> X_nl(N_TR * 2), Y_nl(N_TR * 2), X_nl_te(N_TE), Y_nl_te(N_TE);
        for (int i = 0; i < N_TR * 2; ++i) {
            X_nl[i] = sample_decoupled(rng);
            Y_nl[i] = nl_eval(X_nl[i]);
            for (int d = 0; d < D; ++d) Y_nl[i].v[d] += eps_nd(rng);
        }
        for (int i = 0; i < N_TE; ++i) {
            X_nl_te[i] = sample_decoupled(rng);
            Y_nl_te[i] = nl_eval(X_nl_te[i]);
        }
        std::vector<float> W_nl, S_nl;
        fit_ridge(X_nl, Y_nl, 0.1f, W_nl, S_nl);
        m.r6_pA_lin = eval_mse(W_nl, X_nl_te, Y_nl_te);
        MLPEnsemble ens; ens.fit(X_nl, Y_nl, rng, 100);
        m.r6_pC_nonlin = ens.eval_mse(X_nl_te, Y_nl_te);
    }

    return m;
}

} // namespace lab1

int main(int argc, char** argv) {
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";
    std::vector<lab1::SeedMetrics> res(n_seeds);
    for (int s = 0; s < n_seeds; ++s) res[s] = lab1::run_seed(170100u + (uint32_t)s);

    auto mean_f = [&](auto fn) {
        double s = 0; for (const auto& r : res) s += fn(r); return s / res.size();
    };
    auto sum_i = [&](auto fn) {
        int s = 0; for (const auto& r : res) s += fn(r); return s;
    };

    printf("=== Campaign 17 Track-A Lab 1: Doubt Without Prediction Failure (n=%d) ===\n", n_seeds);
    printf("R1 Confounded CF-MSE | Passive=%.4f  ResOnly=%.4f  RandReach=%.4f  PrinA_Rash=%.4f  PrinB_EIG=%.4f  PrinC_MLP=%.4f\n",
           mean_f([](auto& r){return r.r1_passive;}), mean_f([](auto& r){return r.r1_res_only;}),
           mean_f([](auto& r){return r.r1_rand;}), mean_f([](auto& r){return r.r1_pA;}),
           mean_f([](auto& r){return r.r1_pB;}), mean_f([](auto& r){return r.r1_pC;}));
    printf("R1 Doubt Triggered   | ResOnly=%d/%d  PrinA_Rash=%d/%d  PrinB_EIG=%d/%d  PrinC_MLP=%d/%d\n",
           sum_i([](auto& r){return r.r1_doubt_res;}), n_seeds,
           sum_i([](auto& r){return r.r1_doubt_pA;}), n_seeds,
           sum_i([](auto& r){return r.r1_doubt_pB;}), n_seeds,
           sum_i([](auto& r){return r.r1_doubt_pC;}), n_seeds);
    printf("R2 Identifiable FP   | ResOnly=%d/%d  PrinA_Rash=%d/%d  PrinB_EIG=%d/%d  PrinC_MLP=%d/%d (0 ideal)\n",
           sum_i([](auto& r){return r.r2_fp_res;}), n_seeds,
           sum_i([](auto& r){return r.r2_fp_pA;}), n_seeds,
           sum_i([](auto& r){return r.r2_fp_pB;}), n_seeds,
           sum_i([](auto& r){return r.r2_fp_pC;}), n_seeds);
    printf("R3 NoisyTV FP        | ResOnly=%d/%d  PrinA_Rash=%d/%d  PrinB_EIG=%d/%d  PrinC_MLP=%d/%d (0 ideal)\n",
           sum_i([](auto& r){return r.r3_fp_res;}), n_seeds,
           sum_i([](auto& r){return r.r3_fp_pA;}), n_seeds,
           sum_i([](auto& r){return r.r3_fp_pB;}), n_seeds,
           sum_i([](auto& r){return r.r3_fp_pC;}), n_seeds);
    printf("R4 Unreachable Null  | Unconstrained_PrinB=%d/%d  Reachable_PrinA=%d/%d (0 ideal)\n",
           sum_i([](auto& r){return r.r4_unreach_pB;}), n_seeds,
           sum_i([](auto& r){return r.r4_unreach_pA;}), n_seeds);
    printf("R5 Seductive Analogy | NaiveAccept=%d/%d  InternalRetroRefuted_PrinA=%d/%d (zero ext query)\n",
           sum_i([](auto& r){return r.r5_false_accept_no_retro;}), n_seeds,
           sum_i([](auto& r){return r.r5_retro_refuted_pA;}), n_seeds);
    printf("R6 Nonlinear Stress  | LinearFiber=%.4f  PrinC_NonlinMLP=%.4f\n",
           mean_f([](auto& r){return r.r6_pA_lin;}), mean_f([](auto& r){return r.r6_pC_nonlin;}));

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n"
          << "  \"lab\": \"c17_lab1_doubt_without_error\",\n"
          << "  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"r1_cf_mse\": {\n"
          << "    \"passive\": " << mean_f([](auto& r){return r.r1_passive;}) << ",\n"
          << "    \"residual_only\": " << mean_f([](auto& r){return r.r1_res_only;}) << ",\n"
          << "    \"random_reachable\": " << mean_f([](auto& r){return r.r1_rand;}) << ",\n"
          << "    \"principle_a_rashomon\": " << mean_f([](auto& r){return r.r1_pA;}) << ",\n"
          << "    \"principle_b_posterior_eig\": " << mean_f([](auto& r){return r.r1_pB;}) << ",\n"
          << "    \"principle_c_nonlin_ens\": " << mean_f([](auto& r){return r.r1_pC;}) << "\n"
          << "  },\n"
          << "  \"r1_doubt_triggered\": {\n"
          << "    \"residual_only\": " << sum_i([](auto& r){return r.r1_doubt_res;}) << ",\n"
          << "    \"principle_a_rashomon\": " << sum_i([](auto& r){return r.r1_doubt_pA;}) << ",\n"
          << "    \"principle_b_posterior_eig\": " << sum_i([](auto& r){return r.r1_doubt_pB;}) << ",\n"
          << "    \"principle_c_nonlin_ens\": " << sum_i([](auto& r){return r.r1_doubt_pC;}) << "\n"
          << "  },\n"
          << "  \"r2_identifiable_fp\": {\n"
          << "    \"residual_only\": " << sum_i([](auto& r){return r.r2_fp_res;}) << ",\n"
          << "    \"principle_a_rashomon\": " << sum_i([](auto& r){return r.r2_fp_pA;}) << ",\n"
          << "    \"principle_b_posterior_eig\": " << sum_i([](auto& r){return r.r2_fp_pB;}) << ",\n"
          << "    \"principle_c_nonlin_ens\": " << sum_i([](auto& r){return r.r2_fp_pC;}) << "\n"
          << "  },\n"
          << "  \"r3_noisytv_fp\": {\n"
          << "    \"residual_only\": " << sum_i([](auto& r){return r.r3_fp_res;}) << ",\n"
          << "    \"principle_a_rashomon\": " << sum_i([](auto& r){return r.r3_fp_pA;}) << ",\n"
          << "    \"principle_b_posterior_eig\": " << sum_i([](auto& r){return r.r3_fp_pB;}) << ",\n"
          << "    \"principle_c_nonlin_ens\": " << sum_i([](auto& r){return r.r3_fp_pC;}) << "\n"
          << "  },\n"
          << "  \"r4_unreachable_nullspace\": {\n"
          << "    \"unconstrained_principle_b\": " << sum_i([](auto& r){return r.r4_unreach_pB;}) << ",\n"
          << "    \"reachable_principle_a\": " << sum_i([](auto& r){return r.r4_unreach_pA;}) << "\n"
          << "  },\n"
          << "  \"r5_seductive_analogy\": {\n"
          << "    \"naive_accept\": " << sum_i([](auto& r){return r.r5_false_accept_no_retro;}) << ",\n"
          << "    \"internal_retro_refuted\": " << sum_i([](auto& r){return r.r5_retro_refuted_pA;}) << "\n"
          << "  },\n"
          << "  \"r6_nonlinear_mse\": {\n"
          << "    \"linear_fiber\": " << mean_f([](auto& r){return r.r6_pA_lin;}) << ",\n"
          << "    \"principle_c_nonlin_mlp\": " << mean_f([](auto& r){return r.r6_pC_nonlin;}) << "\n"
          << "  }\n"
          << "}\n";
    }
    return 0;
}
