// Campaign 09 Wave 12 (I85) — Retroactive Re-Interpretation of Past Experience
// ("Aha! Era 1 Meant Something Else!")
//
// Scientific Hypothesis (I85):
//   Unlike forward transfer (Era 1 -> Era 2) or preservation (Era 1 survives Era 2),
//   test BACKWARD / RETROACTIVE RE-INTERPRETATION with ZERO new external input
//   during Era-2 silence (n=32 O(64)-rotated seeds, D=64):
//
//   1. Era 1 (Ambiguous Past Experience, N1=240):
//        d_E1(x) = a1 * p1 * u1 + b_retro * (p1 * p2) * u_retro + eps
//      where p1 = <v1, x>, p2 = <v2, x>, a1 = 0.85, b_retro = 1.25.
//      v2 has ZERO linear signal in Era 1 (and third Gaussian moments vanish),
//      so Era-1 Stage-1 discovers ONLY v1 (S1_E1 = 1) and Stage-2 discovers ZERO
//      conjunctive laws (S2_E1 = 0). Era-1 episodic buffer Buf_E1 is stored.
//
//   2. Era 2 (New Domain Acquires the Missing Lens, N2=240):
//        d_E2(x) = a2 * p2 * u2 + a3 * p3 * u3 + eps
//      where a2 = 0.90, a3 = 0.72, and ZERO occurrences of u_retro * (p1 * p2).
//      During Era-2 silence, Stage-1 acquires v2 and v3, expanding the
//      cumulative functional lens to Phi_cum = {v1, v2, v3}.
//
//   3. Retroactive Re-Interpretation During Era-2 Silence (ZERO New External Input):
//      Re-project stored Era-1 buffer Buf_E1 through newly acquired Phi_cum = {v1, v2, v3},
//      apply exact Modified Gram-Schmidt OLS residualization R_res _|_ span(1, Phi_cum),
//      rectangular Ginibre spectral gate (1.50x), and deflated split-half OOF t-gate (t >= 2.5).
//      Predicts retroactive unlock of u_retro * (p1 * p2) even though Era-1 alone saw 0
//      and Era-2 alone never contained u_retro.
//
//   4. Bonus Cross-Era Bridge Unlock (Retroactive Commutator):
//      u_retro is coupled to Era-2's input channel v3 via
//        u_retro = s_bridge * ALPHA_BRIDGE * v3 + sqrt(1 - ALPHA_BRIDGE^2) * u_perp,
//      with random s_bridge in {-1, +1} per seed (still strictly orthogonal to v1, v2, u1, u2, u3).
//      Zero-oracle selection picks m* = argmax_{m in E2} |<v_m_hat, u_retro_hat>|
//      and synthesizes the never-observed 2-hop Era-1 -> Era-2 causal chain purely during silence.
//
// Honest Baselines (n=32 paired seeds, identical observation budget):
//   1. RETRO_REINTERP_I85    : Re-projects Buf_E1 through newly expanded Phi_cum.
//   2. FORWARD_ONLY_NO_RETRO : Stage-2 on Era-1 w/ E1 lens & Era-2 w/ E2 lens only.
//   3. SHAM_ERA2_LENS        : Re-projects Buf_E1 through {v1_hat, v_rand1, v_rand2}.
//   4. RAW_QUADRATIC_ERA1    : Full 2,080D x (x) x dual/primal ridge on Buf_E1.
//   5. ONLINE_MLP_SEQUENTIAL : 2-layer tanh MLP (64->64->64, Adam) trained Era 1 -> Era 2.
//
// Null Controls (n=32 seeds):
//   1. LINEAR_ONLY_ERA1      : Era 1 has only v1 -> u1 (no u_retro); Era 2 has v2->u2, v3->u3.
//   2. PURE_NULL_ERA1        : Era 1 is isotropic Gaussian noise; Era 2 has v2->u2, v3->u3.
//
// Build (CPU, OpenMP, zero CUDA):
//   g++ -O3 -std=c++17 -fopenmp v4/apps/v4_eval_c09_wave12_retro_reinterp.cpp \
//     -o /tmp/v4_eval_c09_wave12_retro_reinterp

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int D = 64;
constexpr int NUM_SEEDS = 32;
constexpr int N1 = 240;
constexpr int N2 = 240;
constexpr int N_TEST = 240;
constexpr int P_RAW_QUAD = D * (D + 1) / 2; // 2080

constexpr int MAX_S1_OPS = 6;
constexpr int MAX_S2_OPS = 2;

// World amplitudes
constexpr double A1 = 0.85;
constexpr double B_RETRO = 1.25;
constexpr double A2 = 0.90;
constexpr double A3 = 0.72;
constexpr double ALPHA_BRIDGE = 0.65; // <v3, u_retro> = +-0.65 (5.2 sigma in R^64)
constexpr double NOISE_STD = 0.15;

// Canonical V4SF Stage-1 and Stage-2 gating thresholds
constexpr double GINIBRE_MULT_S1 = 1.28;
constexpr double OOF_Z_THRESH_S1 = 3.5;
constexpr double RECT_GIN_MULT_S2 = 1.50;
constexpr double OOF_T_THRESH_S2 = 2.5;
constexpr double BRIDGE_Z_THRESH = 3.0; // 3.0 / sqrt(D) = 0.375

using VecD = std::array<double, D>;

struct Mat {
    int rows = 0;
    int cols = 0;
    std::vector<double> data;

    Mat() = default;
    Mat(int r, int c, double val = 0.0) : rows(r), cols(c), data(static_cast<size_t>(r) * c, val) {}

    double& operator()(int r, int c) { return data[static_cast<size_t>(r) * cols + c]; }
    double operator()(int r, int c) const { return data[static_cast<size_t>(r) * cols + c]; }
};

inline double dotD(const VecD& a, const VecD& b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

inline double normD(const VecD& a) {
    return std::sqrt(std::max(0.0, dotD(a, a)));
}

inline VecD normalizeD(const VecD& a) {
    VecD r{};
    double n = normD(a);
    if (n > 1e-12) {
        double inv = 1.0 / n;
        for (int i = 0; i < D; ++i) r[i] = a[i] * inv;
    }
    return r;
}

inline double dotVec(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double normVec(const std::vector<double>& a) {
    return std::sqrt(std::max(0.0, dotVec(a, a)));
}

inline void normalizeInPlace(std::vector<double>& a) {
    double n = normVec(a);
    if (n > 1e-12) {
        double inv = 1.0 / n;
        for (double& v : a) v *= inv;
    }
}

inline VecD randGaussD(std::mt19937_64& rng, double sigma = 1.0) {
    std::normal_distribution<double> nd(0.0, sigma);
    VecD r{};
    for (int i = 0; i < D; ++i) r[i] = nd(rng);
    return r;
}

std::vector<VecD> randOrthonormalBasis(std::mt19937_64& rng, int count,
                                       const std::vector<VecD>& existing = {}) {
    std::vector<VecD> basis;
    basis.reserve(count);
    while (static_cast<int>(basis.size()) < count) {
        VecD w = randGaussD(rng, 1.0);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& b : existing) {
                double p = dotD(w, b);
                for (int d = 0; d < D; ++d) w[d] -= p * b[d];
            }
            for (const auto& b : basis) {
                double p = dotD(w, b);
                for (int d = 0; d < D; ++d) w[d] -= p * b[d];
            }
        }
        if (normD(w) < 1e-8) continue;
        basis.push_back(normalizeD(w));
    }
    return basis;
}

// Symmetric Jacobi eigendecomposition (descending eigenvalues).
void jacobiEigenSymmetric(Mat A, std::vector<double>& evals, Mat& evecs, int max_sweeps = 60) {
    const int n = A.rows;
    evecs = Mat(n, n, 0.0);
    for (int i = 0; i < n; ++i) evecs(i, i) = 1.0;

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += A(p, q) * A(p, q);
        if (std::sqrt(off) < 1e-11) break;

        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A(p, q);
                if (std::abs(apq) < 1e-13) continue;
                double app = A(p, p);
                double aqq = A(q, q);
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                A(p, p) = app - t * apq;
                A(q, q) = aqq + t * apq;
                A(p, q) = 0.0;
                A(q, p) = 0.0;

                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    double akp = A(k, p);
                    double akq = A(k, q);
                    A(k, p) = c * akp - s * akq;
                    A(p, k) = A(k, p);
                    A(k, q) = s * akp + c * akq;
                    A(q, k) = A(k, q);
                }
                for (int k = 0; k < n; ++k) {
                    double vkp = evecs(k, p);
                    double vkq = evecs(k, q);
                    evecs(k, p) = c * vkp - s * vkq;
                    evecs(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }

    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return A(a, a) > A(b, b); });

    evals.resize(n);
    Mat sorted_v(n, n, 0.0);
    for (int j = 0; j < n; ++j) {
        evals[j] = A(idx[j], idx[j]);
        for (int i = 0; i < n; ++i) sorted_v(i, j) = evecs(i, idx[j]);
    }
    evecs = std::move(sorted_v);
}

struct SVDResult {
    std::vector<double> sigma;
    Mat U;
    Mat V;
};

SVDResult computeSVD(const Mat& M, int max_k) {
    const int R = M.rows;
    const int C = M.cols;
    const int K = std::min({R, C, max_k});
    SVDResult res;
    res.sigma.assign(K, 0.0);
    res.U = Mat(R, K, 0.0);
    res.V = Mat(C, K, 0.0);

    if (C <= R) {
        Mat G(C, C, 0.0);
        for (int i = 0; i < C; ++i) {
            for (int j = i; j < C; ++j) {
                double s = 0.0;
                for (int r = 0; r < R; ++r) s += M(r, i) * M(r, j);
                G(i, j) = s;
                G(j, i) = s;
            }
        }
        std::vector<double> evals;
        Mat evecs;
        jacobiEigenSymmetric(G, evals, evecs);
        for (int k = 0; k < K; ++k) {
            double sig = std::sqrt(std::max(0.0, evals[k]));
            res.sigma[k] = sig;
            for (int c = 0; c < C; ++c) res.V(c, k) = evecs(c, k);
            if (sig > 1e-12) {
                double inv = 1.0 / sig;
                for (int r = 0; r < R; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < C; ++c) s += M(r, c) * res.V(c, k);
                    res.U(r, k) = s * inv;
                }
            }
        }
    } else {
        Mat G(R, R, 0.0);
        for (int i = 0; i < R; ++i) {
            for (int j = i; j < R; ++j) {
                double s = 0.0;
                for (int c = 0; c < C; ++c) s += M(i, c) * M(j, c);
                G(i, j) = s;
                G(j, i) = s;
            }
        }
        std::vector<double> evals;
        Mat evecs;
        jacobiEigenSymmetric(G, evals, evecs);
        for (int k = 0; k < K; ++k) {
            double sig = std::sqrt(std::max(0.0, evals[k]));
            res.sigma[k] = sig;
            for (int r = 0; r < R; ++r) res.U(r, k) = evecs(r, k);
            if (sig > 1e-12) {
                double inv = 1.0 / sig;
                for (int c = 0; c < C; ++c) {
                    double s = 0.0;
                    for (int r = 0; r < R; ++r) s += M(r, c) * res.U(r, k);
                    res.V(c, k) = s * inv;
                }
            }
        }
    }
    return res;
}

// Gaussian elimination with partial pivoting for A * X = B
Mat solveLinear(Mat A, Mat B) {
    const int n = A.rows;
    const int m = B.cols;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::abs(A(col, col));
        for (int r = col + 1; r < n; ++r) {
            if (std::abs(A(r, col)) > best) {
                best = std::abs(A(r, col));
                piv = r;
            }
        }
        if (piv != col) {
            for (int c = col; c < n; ++c) std::swap(A(col, c), A(piv, c));
            for (int c = 0; c < m; ++c) std::swap(B(col, c), B(piv, c));
        }
        double diag = A(col, col);
        if (std::abs(diag) < 1e-14) continue;
        double inv = 1.0 / diag;
        for (int c = col; c < n; ++c) A(col, c) *= inv;
        for (int c = 0; c < m; ++c) B(col, c) *= inv;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = A(r, col);
            if (f == 0.0) continue;
            for (int c = col; c < n; ++c) A(r, c) -= f * A(col, c);
            for (int c = 0; c < m; ++c) B(r, c) -= f * B(col, c);
        }
    }
    return B;
}

double flatCos(const std::vector<VecD>& a, const std::vector<VecD>& b) {
    double num = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        for (int d = 0; d < D; ++d) {
            num += a[i][d] * b[i][d];
            na += a[i][d] * a[i][d];
            nb += b[i][d] * b[i][d];
        }
    }
    double den = std::sqrt(std::max(0.0, na)) * std::sqrt(std::max(0.0, nb));
    return (den > 1e-12) ? (num / den) : 0.0;
}

enum class Era1Type { HIDDEN_CONJ, LINEAR_ONLY, PURE_NULL };

struct World {
    VecD v1{}, v2{}, v3{}, u1{}, u2{}, u3{}, u_retro{};
    double s_bridge = 1.0;
    double j_true = 0.0; // <v3, u_retro> = s_bridge * ALPHA_BRIDGE

    std::vector<VecD> x_e1, d_e1;
    std::vector<VecD> x_e2, d_e2;
    std::vector<VecD> x_test;
    std::vector<VecD> retro_true_test;  // b_retro * (p1 * p2) * u_retro
    std::vector<VecD> chain2_true_test; // a3 * b_retro * j_true * (p1 * p2) * u3
};

World generateWorld(uint64_t seed, Era1Type e1_type) {
    std::mt19937_64 rng(seed);
    World w;
    auto basis = randOrthonormalBasis(rng, 7);
    w.v1 = basis[0];
    w.v2 = basis[1];
    w.v3 = basis[2];
    w.u1 = basis[3];
    w.u2 = basis[4];
    w.u3 = basis[5];
    VecD u_perp = basis[6];

    std::uniform_int_distribution<int> coin(0, 1);
    w.s_bridge = coin(rng) ? 1.0 : -1.0;
    const double perp_scale = std::sqrt(std::max(0.0, 1.0 - ALPHA_BRIDGE * ALPHA_BRIDGE));
    for (int d = 0; d < D; ++d) {
        w.u_retro[d] = w.s_bridge * ALPHA_BRIDGE * w.v3[d] + perp_scale * u_perp[d];
    }
    w.u_retro = normalizeD(w.u_retro);
    w.j_true = dotD(w.v3, w.u_retro);

    // Era 1 buffer (Buf_E1)
    w.x_e1.resize(N1);
    w.d_e1.resize(N1);
    for (int i = 0; i < N1; ++i) {
        VecD x = randGaussD(rng, 1.0);
        VecD eps = randGaussD(rng, e1_type == Era1Type::PURE_NULL ? 1.0 : NOISE_STD);
        VecD d{};
        if (e1_type == Era1Type::PURE_NULL) {
            d = eps;
        } else {
            double p1 = dotD(w.v1, x);
            double p2 = dotD(w.v2, x);
            double br = (e1_type == Era1Type::HIDDEN_CONJ) ? B_RETRO : 0.0;
            for (int k = 0; k < D; ++k) {
                d[k] = A1 * p1 * w.u1[k] + br * (p1 * p2) * w.u_retro[k] + eps[k];
            }
        }
        w.x_e1[i] = x;
        w.d_e1[i] = d;
    }

    // Era 2 buffer (Buf_E2): ZERO occurrences of u_retro * (p1 * p2)
    w.x_e2.resize(N2);
    w.d_e2.resize(N2);
    for (int i = 0; i < N2; ++i) {
        VecD x = randGaussD(rng, 1.0);
        VecD eps = randGaussD(rng, NOISE_STD);
        double p2 = dotD(w.v2, x);
        double p3 = dotD(w.v3, x);
        VecD d{};
        for (int k = 0; k < D; ++k) {
            d[k] = A2 * p2 * w.u2[k] + A3 * p3 * w.u3[k] + eps[k];
        }
        w.x_e2[i] = x;
        w.d_e2[i] = d;
    }

    // Held-out test probes for evaluating retroactive unlock & 2-hop chain
    w.x_test.resize(N_TEST);
    w.retro_true_test.resize(N_TEST);
    w.chain2_true_test.resize(N_TEST);
    for (int i = 0; i < N_TEST; ++i) {
        VecD x = randGaussD(rng, 1.0);
        double p1 = dotD(w.v1, x);
        double p2 = dotD(w.v2, x);
        double prod = p1 * p2;
        w.x_test[i] = x;
        for (int k = 0; k < D; ++k) {
            w.retro_true_test[i][k] = B_RETRO * prod * w.u_retro[k];
            w.chain2_true_test[i][k] = A3 * B_RETRO * w.j_true * prod * w.u3[k];
        }
    }
    return w;
}

// ============================================================================
// Stage-1 Bilinear SVD + Ginibre + Split-Half OOF
// ============================================================================

struct Stage1Op {
    VecD u{};
    VecD v{};
    double sigma = 0.0;
    double gain = 0.0;
};

Mat crossCovUnit(const std::vector<VecD>& targets, const std::vector<std::vector<double>>& feats,
                 int start_idx, int end_idx) {
    const int F = static_cast<int>(feats[0].size());
    Mat C(D, F, 0.0);
    const int cnt = end_idx - start_idx;
    if (cnt <= 0) return C;
    for (int i = start_idx; i < end_idx; ++i) {
        double nt = normD(targets[i]);
        double nf = normVec(feats[i]);
        if (nt < 1e-12 || nf < 1e-12) continue;
        double it = 1.0 / nt;
        double inf = 1.0 / nf;
        for (int r = 0; r < D; ++r) {
            double tr = targets[i][r] * it;
            for (int c = 0; c < F; ++c) {
                C(r, c) += tr * (feats[i][c] * inf);
            }
        }
    }
    double inv_n = 1.0 / static_cast<double>(cnt);
    for (double& v : C.data) v *= inv_n;
    return C;
}

double splitHalfZScore(const VecD& u, const std::vector<double>& v,
                       const std::vector<VecD>& targets, const std::vector<std::vector<double>>& feats,
                       int start_idx, int end_idx) {
    const int cnt = end_idx - start_idx;
    if (cnt < 4) return 0.0;
    double sum = 0.0, sum2 = 0.0;
    int valid = 0;
    for (int i = start_idx; i < end_idx; ++i) {
        double nt = normD(targets[i]);
        double nf = normVec(feats[i]);
        if (nt < 1e-12 || nf < 1e-12) continue;
        double pu = dotD(u, targets[i]) / nt;
        double pv = dotVec(v, feats[i]) / nf;
        double z = pu * pv;
        sum += z;
        sum2 += z * z;
        ++valid;
    }
    if (valid < 4) return 0.0;
    double mean = sum / valid;
    double var = std::max(1e-12, sum2 / valid - mean * mean);
    double se = std::sqrt(var / valid);
    return mean / se;
}

std::vector<Stage1Op> fitStage1(const std::vector<VecD>& xs, const std::vector<VecD>& ds) {
    const int N = static_cast<int>(xs.size());
    const int half = N / 2;

    std::vector<std::vector<double>> x_feats(N, std::vector<double>(D, 0.0));
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) x_feats[i][d] = xs[i][d];

    Mat C_full = crossCovUnit(ds, x_feats, 0, N);
    Mat C_halfA = crossCovUnit(ds, x_feats, 0, half);

    SVDResult svd_full = computeSVD(C_full, MAX_S1_OPS);
    SVDResult svd_A = computeSVD(C_halfA, MAX_S1_OPS);

    const double ginibre_null = 2.0 / std::sqrt(static_cast<double>(N) * D);
    const double gate = GINIBRE_MULT_S1 * ginibre_null;

    std::vector<Stage1Op> ops;
    for (int k = 0; k < static_cast<int>(svd_full.sigma.size()); ++k) {
        if (svd_full.sigma[k] < gate) continue;
        VecD uA{}, vA{};
        std::vector<double> vA_vec(D, 0.0);
        for (int d = 0; d < D; ++d) {
            uA[d] = svd_A.U(d, k);
            vA[d] = svd_A.V(d, k);
            vA_vec[d] = vA[d];
        }
        double z_oof = splitHalfZScore(uA, vA_vec, ds, x_feats, half, N);
        if (z_oof < OOF_Z_THRESH_S1) continue;

        Stage1Op op;
        for (int d = 0; d < D; ++d) {
            op.u[d] = svd_full.U(d, k);
            op.v[d] = svd_full.V(d, k);
        }
        op.u = normalizeD(op.u);
        op.v = normalizeD(op.v);
        op.sigma = svd_full.sigma[k];
        ops.push_back(op);
    }

    // Fit scalar gains via ridge OLS: d ~ sum_m gain_m * u_m * <v_m, x>
    const int M = static_cast<int>(ops.size());
    if (M > 0) {
        Mat G(M, M, 0.0);
        Mat rhs(M, 1, 0.0);
        for (int m = 0; m < M; ++m) G(m, m) = 1e-3 * N;
        for (int i = 0; i < N; ++i) {
            std::vector<double> pv(M), pu(M);
            for (int m = 0; m < M; ++m) {
                pv[m] = dotD(ops[m].v, xs[i]);
                pu[m] = dotD(ops[m].u, ds[i]);
            }
            for (int a = 0; a < M; ++a) {
                rhs(a, 0) += pv[a] * pu[a];
                for (int b = 0; b < M; ++b) {
                    G(a, b) += pv[a] * pv[b] * dotD(ops[a].u, ops[b].u);
                }
            }
        }
        Mat g = solveLinear(G, rhs);
        for (int m = 0; m < M; ++m) ops[m].gain = g(m, 0);
    }
    return ops;
}

// ============================================================================
// Exact MGS OLS Residualization + Stage-2 Meta-Phi (Canonical V4SF v13.1/I84)
//   - R_res _|_ span(1, Phi) via Modified Gram-Schmidt
//   - Rectangular Ginibre gate: 1.50 * (sqrt(D) + sqrt(P_dim)) / sqrt(Nv * D * P_dim)
//   - Deflated split-half OOF t-gate: t_oof >= 2.5
// ============================================================================

struct Stage2Op {
    VecD u{};
    std::vector<double> w; // unit vector in standardized P_dim space
    double sigma = 0.0;
    double rect_mp_ratio = 0.0;
    double t_oof = 0.0;
    double gain = 0.0; // OLS amplitude in standardized (unnormalized-row) P_dim space
};

struct Stage2Result {
    std::vector<Stage2Op> ops;
    std::vector<double> p_mean, p_std;
    std::vector<VecD> lens;
};

std::vector<double> buildPairwiseFromPhi(const std::vector<double>& phi) {
    const int M = static_cast<int>(phi.size());
    std::vector<double> p;
    p.reserve(static_cast<size_t>(M * (M + 1) / 2));
    for (int a = 0; a < M; ++a)
        for (int b = a; b < M; ++b)
            p.push_back(phi[a] * phi[b]);
    return p;
}

// Residualize D_raw against span(1, Phi) using Modified Gram-Schmidt (2 passes).
std::vector<VecD> mgsResidualize(const std::vector<VecD>& ds,
                                 const std::vector<std::vector<double>>& phis) {
    const int N = static_cast<int>(ds.size());
    const int M = phis.empty() ? 0 : static_cast<int>(phis[0].size());
    const int K_lin = 1 + M;

    std::vector<std::vector<double>> Q_lin;
    Q_lin.reserve(K_lin);
    for (int col = 0; col < K_lin; ++col) {
        std::vector<double> q(N, 0.0);
        if (col == 0) {
            for (int i = 0; i < N; ++i) q[i] = 1.0;
        } else {
            int m = col - 1;
            for (int i = 0; i < N; ++i) q[i] = phis[i][m];
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& prev_q : Q_lin) {
                double dp = dotVec(q, prev_q);
                for (int i = 0; i < N; ++i) q[i] -= dp * prev_q[i];
            }
        }
        double n = normVec(q);
        if (n > 1e-10) {
            double inv = 1.0 / n;
            for (double& v : q) v *= inv;
            Q_lin.push_back(std::move(q));
        }
    }

    std::vector<VecD> res(N);
    for (int d = 0; d < D; ++d) {
        std::vector<double> col_d(N, 0.0);
        for (int i = 0; i < N; ++i) col_d[i] = ds[i][d];
        for (const auto& q : Q_lin) {
            double dp = dotVec(col_d, q);
            for (int i = 0; i < N; ++i) col_d[i] -= dp * q[i];
        }
        for (int i = 0; i < N; ++i) res[i][d] = col_d[i];
    }
    return res;
}

Stage2Result runStage2OnBuffer(const std::vector<VecD>& xs, const std::vector<VecD>& ds,
                               const std::vector<VecD>& lens) {
    Stage2Result out;
    out.lens = lens;
    const int M = static_cast<int>(lens.size());
    if (M < 2) return out;
    const int N = static_cast<int>(xs.size());
    const int P_dim = M * (M + 1) / 2;
    if (N < 24 || P_dim < 3) return out;

    // Project buffer through lens Phi
    std::vector<std::vector<double>> phis(N, std::vector<double>(M, 0.0));
    for (int i = 0; i < N; ++i)
        for (int m = 0; m < M; ++m) phis[i][m] = dotD(lens[m], xs[i]);

    // Exact MGS OLS residualization: R_res _|_ span(1, Phi)
    std::vector<VecD> R_raw = mgsResidualize(ds, phis);

    // Row-normalized residual directions for Ginibre SVD
    std::vector<VecD> R_unit(N);
    for (int i = 0; i < N; ++i) R_unit[i] = normalizeD(R_raw[i]);

    // Build pairwise products P_std (centered/standardized) and P_unit (row-normalized)
    std::vector<std::vector<double>> P_raw(N);
    out.p_mean.assign(P_dim, 0.0);
    out.p_std.assign(P_dim, 0.0);
    for (int i = 0; i < N; ++i) {
        P_raw[i] = buildPairwiseFromPhi(phis[i]);
        for (int p = 0; p < P_dim; ++p) out.p_mean[p] += P_raw[i][p] / N;
    }
    for (int i = 0; i < N; ++i) {
        for (int p = 0; p < P_dim; ++p) {
            double df = P_raw[i][p] - out.p_mean[p];
            out.p_std[p] += df * df / N;
        }
    }
    for (int p = 0; p < P_dim; ++p) out.p_std[p] = std::sqrt(out.p_std[p]) + 1e-8;

    std::vector<std::vector<double>> P_std(N, std::vector<double>(P_dim, 0.0));
    std::vector<std::vector<double>> P_unit(N, std::vector<double>(P_dim, 0.0));
    for (int i = 0; i < N; ++i) {
        for (int p = 0; p < P_dim; ++p) {
            P_std[i][p] = (P_raw[i][p] - out.p_mean[p]) / out.p_std[p];
            P_unit[i][p] = P_std[i][p];
        }
        normalizeInPlace(P_unit[i]);
    }

    // Cross-covariance C2 [D x P_dim] on full buffer and earlier half (for deflated OOF)
    const int nA = N / 2;
    Mat C2(D, P_dim, 0.0);
    Mat C2_A(D, P_dim, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) {
            double rd = R_unit[i][d] / N;
            for (int p = 0; p < P_dim; ++p) C2(d, p) += rd * P_unit[i][p];
        }
        if (i < nA) {
            for (int d = 0; d < D; ++d) {
                double rd = R_unit[i][d] / nA;
                for (int p = 0; p < P_dim; ++p) C2_A(d, p) += rd * P_unit[i][p];
            }
        }
    }

    const double rect_gin = (std::sqrt(static_cast<double>(D)) + std::sqrt(static_cast<double>(P_dim))) /
                            std::sqrt(static_cast<double>(N) * D * P_dim);
    const double gate2 = RECT_GIN_MULT_S2 * rect_gin;

    for (int k = 0; k < MAX_S2_OPS; ++k) {
        SVDResult svd = computeSVD(C2, 1);
        double sig2 = svd.sigma[0];
        if (sig2 < gate2) break;

        VecD u_m{};
        std::vector<double> w_p(P_dim, 0.0);
        for (int d = 0; d < D; ++d) u_m[d] = svd.U(d, 0);
        for (int p = 0; p < P_dim; ++p) w_p[p] = svd.V(p, 0);
        u_m = normalizeD(u_m);
        normalizeInPlace(w_p);

        // Deflated split-half OOF t-test (matches canonical significance_field.cpp I84)
        SVDResult svdA = computeSVD(C2_A, 1);
        double sigA = svdA.sigma[0];
        VecD uA{};
        std::vector<double> wA(P_dim, 0.0);
        for (int d = 0; d < D; ++d) uA[d] = svdA.U(d, 0);
        for (int p = 0; p < P_dim; ++p) wA[p] = svdA.V(p, 0);
        uA = normalizeD(uA);
        normalizeInPlace(wA);

        double sumB = 0.0, sumB2 = 0.0;
        int nB = 0;
        for (int i = nA; i < N; ++i) {
            double prod = dotD(R_unit[i], uA) * dotVec(P_unit[i], wA);
            sumB += prod;
            sumB2 += prod * prod;
            ++nB;
        }
        double meanB = (nB > 1) ? (sumB / nB) : 0.0;
        double varB = (nB > 1) ? std::max(1e-12, sumB2 / nB - meanB * meanB) : 1.0;
        double t_oof = meanB / std::sqrt(varB / std::max(1, nB));
        if (t_oof < OOF_T_THRESH_S2) break;

        // Deflate both C2_A and C2 so rank k>=1 is validated strictly against its own residual
        for (int d = 0; d < D; ++d) {
            for (int p = 0; p < P_dim; ++p) {
                C2_A(d, p) -= sigA * uA[d] * wA[p];
                C2(d, p) -= sig2 * u_m[d] * w_p[p];
            }
        }

        // Fit exact OLS gain on unnormalized-row R_raw and standardized P_std (gauge-invariant pair!)
        double num = 0.0, den = 0.0;
        for (int i = 0; i < N; ++i) {
            double q = dotVec(P_std[i], w_p);
            double r = dotD(R_raw[i], u_m);
            num += q * r;
            den += q * q;
        }
        double gain = (den > 1e-12) ? (num / den) : 0.0;

        Stage2Op op;
        op.u = u_m;
        op.w = std::move(w_p);
        op.sigma = sig2;
        op.rect_mp_ratio = sig2 / std::max(1e-12, rect_gin);
        op.t_oof = t_oof;
        op.gain = gain;
        out.ops.push_back(std::move(op));
    }
    return out;
}

std::vector<VecD> predictStage2(const Stage2Result& m, const std::vector<VecD>& xs) {
    std::vector<VecD> preds(xs.size(), VecD{});
    if (m.ops.empty()) return preds;
    const int L = static_cast<int>(m.lens.size());
    const int P_dim = L * (L + 1) / 2;
    for (size_t i = 0; i < xs.size(); ++i) {
        std::vector<double> phi(L, 0.0);
        for (int l = 0; l < L; ++l) phi[l] = dotD(m.lens[l], xs[i]);
        std::vector<double> pr = buildPairwiseFromPhi(phi);
        for (int p = 0; p < P_dim; ++p) pr[p] = (pr[p] - m.p_mean[p]) / m.p_std[p];
        for (const auto& op : m.ops) {
            double q = dotVec(pr, op.w) * op.gain;
            for (int d = 0; d < D; ++d) preds[i][d] += q * op.u[d];
        }
    }
    return preds;
}

// Evaluate best matching Stage-2 op axis cosine against true u_retro
double evalRetroAxisCos(const Stage2Result& m, const VecD& u_retro_true, int* best_idx = nullptr) {
    double best = 0.0;
    int bi = -1;
    for (size_t i = 0; i < m.ops.size(); ++i) {
        double c = std::abs(dotD(m.ops[i].u, u_retro_true));
        if (c > best) {
            best = c;
            bi = static_cast<int>(i);
        }
    }
    if (best_idx) *best_idx = bi;
    return best;
}

// Zero-oracle cross-era commutator bridge evaluation
struct BridgeEval {
    bool detected = false;     // |J_{m*}| > BRIDGE_Z_THRESH / sqrt(D)
    bool right_op = false;     // selected Era-2 op corresponds to v3 (not v2)
    bool sign_acc = false;     // detected && right_op && chain_cos > 0.50
    double j_max = 0.0;        // max_m |<v_m, u_retro_hat>|
    double j_null = 0.0;       // |<v_other, u_retro_hat>| (specificity control)
    bool null_fp = false;      // j_null > BRIDGE_Z_THRESH / sqrt(D)
    double chain_cos = 0.0;    // gauge-invariant 2-hop chain flat cosine
};

BridgeEval evalRetroBridge(const Stage2Result& m, const std::vector<Stage1Op>& e2_ops,
                           const World& w) {
    BridgeEval be;
    if (m.ops.empty() || e2_ops.empty()) return be;

    int bi = -1;
    evalRetroAxisCos(m, w.u_retro, &bi);
    if (bi < 0) return be;
    const auto& rop = m.ops[bi];
    const double j_thresh = BRIDGE_Z_THRESH / std::sqrt(static_cast<double>(D));

    // Zero-oracle operator selection: pick Era-2 op with largest |<v_m, u_retro_hat>|
    int m_star = -1;
    double best_j = -1.0;
    for (size_t m_idx = 0; m_idx < e2_ops.size(); ++m_idx) {
        double j = std::abs(dotD(e2_ops[m_idx].v, rop.u));
        if (j > best_j) {
            best_j = j;
            m_star = static_cast<int>(m_idx);
        }
    }
    if (m_star < 0) return be;
    be.j_max = best_j;
    be.detected = (best_j > j_thresh);

    // Specificity check: which learned Era-2 op corresponds to true v3 vs v2?
    int true_v3_idx = -1, true_v2_idx = -1;
    double best_v3 = 0.0, best_v2 = 0.0;
    for (size_t m_idx = 0; m_idx < e2_ops.size(); ++m_idx) {
        double c3 = std::abs(dotD(e2_ops[m_idx].v, w.v3));
        double c2 = std::abs(dotD(e2_ops[m_idx].v, w.v2));
        if (c3 > best_v3) { best_v3 = c3; true_v3_idx = static_cast<int>(m_idx); }
        if (c2 > best_v2) { best_v2 = c2; true_v2_idx = static_cast<int>(m_idx); }
    }
    be.right_op = (m_star == true_v3_idx);
    if (true_v2_idx >= 0 && true_v2_idx != true_v3_idx) {
        be.j_null = std::abs(dotD(e2_ops[true_v2_idx].v, rop.u));
        be.null_fp = (be.j_null > j_thresh);
    }

    // Gauge-invariant predicted 2-hop chain displacement on held-out x_test
    const auto& op2 = e2_ops[m_star];
    double j_signed = dotD(op2.v, rop.u);
    const int L = static_cast<int>(m.lens.size());
    const int P_dim = L * (L + 1) / 2;
    std::vector<VecD> pred_2hop(w.x_test.size(), VecD{});
    for (size_t i = 0; i < w.x_test.size(); ++i) {
        std::vector<double> phi(L, 0.0);
        for (int l = 0; l < L; ++l) phi[l] = dotD(m.lens[l], w.x_test[i]);
        std::vector<double> pr = buildPairwiseFromPhi(phi);
        for (int p = 0; p < P_dim; ++p) pr[p] = (pr[p] - m.p_mean[p]) / m.p_std[p];
        double coeff = op2.gain * j_signed * (rop.gain * dotVec(pr, rop.w));
        for (int d = 0; d < D; ++d) pred_2hop[i][d] = coeff * op2.u[d];
    }
    be.chain_cos = flatCos(pred_2hop, w.chain2_true_test);
    be.sign_acc = (be.detected && be.right_op && be.chain_cos > 0.50);
    return be;
}

// ============================================================================
// Baseline 4: RAW_QUADRATIC_ERA1 (Full 2,080D x (x) x Ridge on Buf_E1)
// ============================================================================

std::vector<double> buildFullRawQuad2080(const VecD& x) {
    std::vector<double> f;
    f.reserve(P_RAW_QUAD);
    for (int a = 0; a < D; ++a) {
        for (int b = a; b < D; ++b) {
            f.push_back(x[a] * x[b]);
        }
    }
    return f;
}

struct RawQuadResult {
    double axis_cos = 0.0;
    double pred_cos = 0.0;
    double best_lam = 0.0;
};

RawQuadResult runRawQuadraticEra1(const World& w, const std::vector<VecD>& e1_lens) {
    // Residualize Era-1 targets against Stage-1 linear span(1, e1_lens) — same advantage as I85!
    std::vector<std::vector<double>> phis(N1, std::vector<double>(e1_lens.size(), 0.0));
    for (int i = 0; i < N1; ++i)
        for (size_t m = 0; m < e1_lens.size(); ++m) phis[i][m] = dotD(e1_lens[m], w.x_e1[i]);
    std::vector<VecD> R_e1 = mgsResidualize(w.d_e1, phis);

    // Explicit 2080D standardized quadratic features on Buf_E1
    Mat F_tr(N1, P_RAW_QUAD, 0.0);
    std::vector<double> mean(P_RAW_QUAD, 0.0), sd(P_RAW_QUAD, 0.0);
    for (int i = 0; i < N1; ++i) {
        auto f = buildFullRawQuad2080(w.x_e1[i]);
        for (int p = 0; p < P_RAW_QUAD; ++p) {
            F_tr(i, p) = f[p];
            mean[p] += f[p] / N1;
        }
    }
    for (int i = 0; i < N1; ++i) {
        for (int p = 0; p < P_RAW_QUAD; ++p) {
            double df = F_tr(i, p) - mean[p];
            sd[p] += df * df / N1;
        }
    }
    for (int p = 0; p < P_RAW_QUAD; ++p) sd[p] = std::sqrt(sd[p]) + 1e-8;
    for (int i = 0; i < N1; ++i)
        for (int p = 0; p < P_RAW_QUAD; ++p)
            F_tr(i, p) = (F_tr(i, p) - mean[p]) / sd[p];

    Mat F_te(N_TEST, P_RAW_QUAD, 0.0);
    for (int i = 0; i < N_TEST; ++i) {
        auto f = buildFullRawQuad2080(w.x_test[i]);
        for (int p = 0; p < P_RAW_QUAD; ++p) F_te(i, p) = (f[p] - mean[p]) / sd[p];
    }

    // Kernel matrix K_tr = F_tr * F_tr^T / P_RAW_QUAD, K_te = F_te * F_tr^T / P_RAW_QUAD
    const double inv_p = 1.0 / P_RAW_QUAD;
    Mat K_tr(N1, N1, 0.0);
    for (int i = 0; i < N1; ++i) {
        for (int j = i; j < N1; ++j) {
            double s = 0.0;
            for (int p = 0; p < P_RAW_QUAD; ++p) s += F_tr(i, p) * F_tr(j, p);
            s *= inv_p;
            K_tr(i, j) = s;
            K_tr(j, i) = s;
        }
    }
    Mat K_te(N_TEST, N1, 0.0);
    for (int i = 0; i < N_TEST; ++i) {
        for (int j = 0; j < N1; ++j) {
            double s = 0.0;
            for (int p = 0; p < P_RAW_QUAD; ++p) s += F_te(i, p) * F_tr(j, p);
            K_te(i, j) = s * inv_p;
        }
    }

    Mat R_mat(N1, D, 0.0);
    for (int i = 0; i < N1; ++i)
        for (int d = 0; d < D; ++d) R_mat(i, d) = R_e1[i][d];

    // Honest 2-fold CV ridge lambda selection on Buf_E1 (zero test-set leakage)
    const int half = N1 / 2;
    const double lams[] = {0.01, 0.1, 0.5, 1.0, 5.0};
    double best_cv_lam = 1.0;
    double best_cv_mse = 1e30;
    Mat K_aa(half, half, 0.0), K_ba(N1 - half, half, 0.0), R_a(half, D, 0.0);
    for (int i = 0; i < half; ++i) {
        for (int j = 0; j < half; ++j) K_aa(i, j) = K_tr(i, j);
        for (int d = 0; d < D; ++d) R_a(i, d) = R_mat(i, d);
    }
    for (int i = 0; i < N1 - half; ++i)
        for (int j = 0; j < half; ++j) K_ba(i, j) = K_tr(half + i, j);

    for (double lam : lams) {
        Mat A_aa = K_aa;
        for (int i = 0; i < half; ++i) A_aa(i, i) += lam;
        Mat alpha_a = solveLinear(A_aa, R_a);
        double mse = 0.0;
        for (int i = 0; i < N1 - half; ++i) {
            for (int d = 0; d < D; ++d) {
                double s = 0.0;
                for (int j = 0; j < half; ++j) s += K_ba(i, j) * alpha_a(j, d);
                double err = s - R_mat(half + i, d);
                mse += err * err;
            }
        }
        if (mse < best_cv_mse) {
            best_cv_mse = mse;
            best_cv_lam = lam;
        }
    }

    RawQuadResult best;
    best.best_lam = best_cv_lam;
    Mat A = K_tr;
    for (int i = 0; i < N1; ++i) A(i, i) += best_cv_lam;
    Mat alpha = solveLinear(A, R_mat);
    std::vector<VecD> pred(N_TEST, VecD{});
    for (int i = 0; i < N_TEST; ++i) {
        for (int d = 0; d < D; ++d) {
            double s = 0.0;
            for (int j = 0; j < N1; ++j) s += K_te(i, j) * alpha(j, d);
            pred[i][d] = s;
        }
    }
    best.pred_cos = flatCos(pred, w.retro_true_test);
    Mat Pmat(D, N_TEST, 0.0);
    for (int i = 0; i < N_TEST; ++i)
        for (int d = 0; d < D; ++d) Pmat(d, i) = pred[i][d];
    SVDResult svd = computeSVD(Pmat, 1);
    VecD u_hat{};
    for (int d = 0; d < D; ++d) u_hat[d] = svd.U(d, 0);
    best.axis_cos = std::abs(dotD(normalizeD(u_hat), w.u_retro));
    return best;
}

// ============================================================================
// Baseline 5: ONLINE_MLP_SEQUENTIAL (2-layer tanh MLP, 64->64->64, Adam)
// ============================================================================

struct MLPResult {
    double e1_pred_cos = 0.0;
    double e1_axis_cos = 0.0;
    double e2_pred_cos = 0.0;
    double e2_axis_cos = 0.0;
    double e2_chain_cos = 0.0;
};

struct AdamParam {
    std::vector<double> w, g, m, v;
    explicit AdamParam(size_t n) : w(n, 0.0), g(n, 0.0), m(n, 0.0), v(n, 0.0) {}
    void zeroGrad() { std::fill(g.begin(), g.end(), 0.0); }
    void step(double lr, int t, double wd = 1e-4) {
        const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
        const double bc1 = 1.0 - std::pow(b1, t);
        const double bc2 = 1.0 - std::pow(b2, t);
        for (size_t i = 0; i < w.size(); ++i) {
            double gi = g[i] + wd * w[i];
            m[i] = b1 * m[i] + (1.0 - b1) * gi;
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
            double mh = m[i] / bc1;
            double vh = v[i] / bc2;
            w[i] -= lr * mh / (std::sqrt(vh) + eps);
        }
    }
};

MLPResult runSequentialMLP(const World& w, uint64_t seed) {
    constexpr int H = 64;
    std::mt19937_64 rng(seed ^ 0xA1B2C3D4ULL);
    std::normal_distribution<double> nd(0.0, 1.0);

    AdamParam W1(H * D), b1(H), W2(D * H), b2(D);
    double s1 = std::sqrt(1.0 / D);
    double s2 = std::sqrt(1.0 / H);
    for (double& x : W1.w) x = nd(rng) * s1;
    for (double& x : W2.w) x = nd(rng) * s2;

    auto forward = [&](const VecD& x, std::array<double, H>& h, VecD& y) {
        for (int i = 0; i < H; ++i) {
            double z = b1.w[i];
            for (int j = 0; j < D; ++j) z += W1.w[i * D + j] * x[j];
            h[i] = std::tanh(z);
        }
        for (int o = 0; o < D; ++o) {
            double z = b2.w[o];
            for (int i = 0; i < H; ++i) z += W2.w[o * H + i] * h[i];
            y[o] = z;
        }
    };

    int t_step = 0;
    auto trainEra = [&](const std::vector<VecD>& xs, const std::vector<VecD>& ds,
                        int epochs, int batch_size, double lr) {
        std::vector<int> order(xs.size());
        std::iota(order.begin(), order.end(), 0);
        for (int ep = 0; ep < epochs; ++ep) {
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t start = 0; start < order.size(); start += batch_size) {
                size_t end = std::min(order.size(), start + batch_size);
                double inv_b = 1.0 / static_cast<double>(end - start);
                W1.zeroGrad(); b1.zeroGrad(); W2.zeroGrad(); b2.zeroGrad();
                for (size_t bi = start; bi < end; ++bi) {
                    int idx = order[bi];
                    const VecD& x = xs[idx];
                    const VecD& target = ds[idx];
                    std::array<double, H> h{};
                    VecD y{};
                    forward(x, h, y);
                    std::array<double, H> dh{};
                    for (int o = 0; o < D; ++o) {
                        double dy = 2.0 * (y[o] - target[o]) * inv_b / D;
                        b2.g[o] += dy;
                        for (int i = 0; i < H; ++i) {
                            W2.g[o * H + i] += dy * h[i];
                            dh[i] += dy * W2.w[o * H + i];
                        }
                    }
                    for (int i = 0; i < H; ++i) {
                        double dz = dh[i] * (1.0 - h[i] * h[i]);
                        b1.g[i] += dz;
                        for (int j = 0; j < D; ++j) W1.g[i * D + j] += dz * x[j];
                    }
                }
                ++t_step;
                W1.step(lr, t_step);
                b1.step(lr, t_step);
                W2.step(lr, t_step);
                b2.step(lr, t_step);
            }
        }
    };

    auto evalConj = [&](double& pred_cos, double& axis_cos) {
        std::vector<VecD> preds(N_TEST);
        Mat Pmat(D, N_TEST, 0.0);
        for (int i = 0; i < N_TEST; ++i) {
            std::array<double, H> h{};
            VecD y{};
            forward(w.x_test[i], h, y);
            // Subtract true Era-1 linear term? Even better: measure pure cosine on retro_true_test
            // after removing linear projection on v1 (via empirical OLS on test outputs)
            preds[i] = y;
        }
        // Remove linear v1 component from predictions so MLP is evaluated strictly on conjunctive term
        double v1_norm = 0.0;
        VecD lin_coef{};
        for (int i = 0; i < N_TEST; ++i) {
            double p1 = dotD(w.v1, w.x_test[i]);
            v1_norm += p1 * p1;
            for (int d = 0; d < D; ++d) lin_coef[d] += p1 * preds[i][d];
        }
        if (v1_norm > 1e-12)
            for (int d = 0; d < D; ++d) lin_coef[d] /= v1_norm;
        for (int i = 0; i < N_TEST; ++i) {
            double p1 = dotD(w.v1, w.x_test[i]);
            for (int d = 0; d < D; ++d) {
                preds[i][d] -= p1 * lin_coef[d];
                Pmat(d, i) = preds[i][d];
            }
        }
        pred_cos = flatCos(preds, w.retro_true_test);
        SVDResult svd = computeSVD(Pmat, 1);
        VecD u_hat{};
        for (int d = 0; d < D; ++d) u_hat[d] = svd.U(d, 0);
        axis_cos = std::abs(dotD(normalizeD(u_hat), w.u_retro));
    };

    MLPResult res;
    trainEra(w.x_e1, w.d_e1, 120, 60, 3e-3);
    evalConj(res.e1_pred_cos, res.e1_axis_cos);

    trainEra(w.x_e2, w.d_e2, 120, 60, 3e-3);
    evalConj(res.e2_pred_cos, res.e2_axis_cos);

    // 2-hop rollout test for MLP: f_E2(x + retro_true_or_pred) - f_E2(x)
    // Wait: use MLP's own linear-removed Era-2 output? Since it forgot Era-1, chain_cos ~ 0.
    std::vector<VecD> pred_2hop(N_TEST, VecD{});
    for (int i = 0; i < N_TEST; ++i) {
        std::array<double, H> h{};
        VecD y0{}, y1{}, x_shifted{};
        forward(w.x_test[i], h, y0);
        for (int d = 0; d < D; ++d) x_shifted[d] = w.x_test[i][d] + y0[d];
        forward(x_shifted, h, y1);
        for (int d = 0; d < D; ++d) pred_2hop[i][d] = y1[d] - y0[d];
    }
    res.e2_chain_cos = flatCos(pred_2hop, w.chain2_true_test);
    return res;
}

// ============================================================================
// Per-Seed Evaluation Record & Aggregation
// ============================================================================

struct SeedMetrics {
    int s1_e1 = 0, s2_e1 = 0, s1_e2 = 0, s2_e2 = 0, phi_cum_dim = 0;

    // RETRO_REINTERP_I85
    int retro_unlocked = 0;
    double retro_axis_cos = 0.0;
    double retro_pred_cos = 0.0;
    double retro_mp_ratio = 0.0;
    double retro_t_oof = 0.0;
    double v1_align = 0.0, v2_align = 0.0, v3_align = 0.0;
    double sham_max_ov_v2 = 0.0;
    double q_form_cos = 0.0; // cosine between learned Q_hat in x-space and true sym(v1 v2^T)
    BridgeEval retro_bridge;

    // FORWARD_ONLY_NO_RETRO
    int fwd_unlocked = 0;
    double fwd_axis_cos = 0.0;
    double fwd_pred_cos = 0.0;
    int fwd_bridge_acc = 0;
    double fwd_chain_cos = 0.0;

    // SHAM_ERA2_LENS
    int sham_unlocked = 0;
    double sham_axis_cos = 0.0;
    double sham_pred_cos = 0.0;
    int sham_bridge_acc = 0;
    double sham_chain_cos = 0.0;

    // RAW_QUADRATIC_ERA1
    RawQuadResult rawq;

    // ONLINE_MLP_SEQUENTIAL
    MLPResult mlp;

    // Null controls
    int null_linear_fp = 0;
    int null_linear_e1_fp = 0;
    int null_iso_fp = 0;
    int null_iso_e1_fp = 0;
};

struct SummaryStats {
    double mean = 0.0, sd = 0.0;
};

SummaryStats summarize(const std::vector<double>& v) {
    SummaryStats s;
    if (v.empty()) return s;
    double sum = 0.0;
    for (double x : v) sum += x;
    s.mean = sum / v.size();
    double var = 0.0;
    for (double x : v) var += (x - s.mean) * (x - s.mean);
    s.sd = std::sqrt(var / std::max<size_t>(1, v.size()));
    return s;
}

std::vector<VecD> mergeLenses(const std::vector<Stage1Op>& e1_ops,
                              const std::vector<Stage1Op>& e2_ops) {
    std::vector<VecD> lens;
    for (const auto& op : e1_ops) lens.push_back(op.v);
    for (const auto& op : e2_ops) {
        bool dup = false;
        for (const auto& ex : lens) {
            if (std::abs(dotD(op.v, ex)) >= 0.80) { dup = true; break; }
        }
        if (!dup) lens.push_back(op.v);
    }
    return lens;
}

} // namespace

int main(int argc, char** argv) {
    const std::string json_out = (argc > 1)
        ? argv[1]
        : "/home/olostan/code/SynapticContinuum/docs/campaign09_evidence/wave12_retro_reinterp.json";

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<SeedMetrics> metrics(NUM_SEEDS);

#ifdef _OPENMP
    int n_threads = omp_get_max_threads();
#else
    int n_threads = 1;
#endif
    std::cout << "Wave 12 (I85) Retroactive Re-Interpretation | D=" << D
              << " N1=" << N1 << " N2=" << N2 << " seeds=" << NUM_SEEDS
              << " threads=" << n_threads << std::endl;

#pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < NUM_SEEDS; ++s) {
        const uint64_t seed = 20261228ULL + static_cast<uint64_t>(s) * 9973ULL;
        SeedMetrics m;

        // --------------------------------------------------------------------
        // Main World: Hidden Conjunctive Era 1 + Missing Lens Era 2
        // --------------------------------------------------------------------
        World w = generateWorld(seed, Era1Type::HIDDEN_CONJ);

        // Era-1 silence: Stage-1 & Stage-2 on Buf_E1 alone
        auto e1_ops = fitStage1(w.x_e1, w.d_e1);
        std::vector<VecD> e1_lens;
        for (const auto& op : e1_ops) e1_lens.push_back(op.v);
        auto e1_s2 = runStage2OnBuffer(w.x_e1, w.d_e1, e1_lens);
        m.s1_e1 = static_cast<int>(e1_ops.size());
        m.s2_e1 = static_cast<int>(e1_s2.ops.size());

        // Era-2 silence: Stage-1 & Stage-2 on Buf_E2 alone
        auto e2_ops = fitStage1(w.x_e2, w.d_e2);
        std::vector<VecD> e2_lens;
        for (const auto& op : e2_ops) e2_lens.push_back(op.v);
        auto e2_s2 = runStage2OnBuffer(w.x_e2, w.d_e2, e2_lens);
        m.s1_e2 = static_cast<int>(e2_ops.size());
        m.s2_e2 = static_cast<int>(e2_s2.ops.size());

        // Cumulative functional lens Phi_cum = deduplicated(E1 U E2)
        auto phi_cum = mergeLenses(e1_ops, e2_ops);
        m.phi_cum_dim = static_cast<int>(phi_cum.size());

        // Arm 1: RETRO_REINTERP_I85 (re-project Buf_E1 through Phi_cum, ZERO new input!)
        auto retro_s2 = runStage2OnBuffer(w.x_e1, w.d_e1, phi_cum);
        m.retro_unlocked = static_cast<int>(retro_s2.ops.size());
        for (const auto& op : e1_ops) m.v1_align = std::max(m.v1_align, std::abs(dotD(op.v, w.v1)));
        for (const auto& op : e2_ops) {
            m.v2_align = std::max(m.v2_align, std::abs(dotD(op.v, w.v2)));
            m.v3_align = std::max(m.v3_align, std::abs(dotD(op.v, w.v3)));
        }
        if (!retro_s2.ops.empty()) {
            int bi = -1;
            m.retro_axis_cos = evalRetroAxisCos(retro_s2, w.u_retro, &bi);
            auto retro_pred = predictStage2(retro_s2, w.x_test);
            m.retro_pred_cos = flatCos(retro_pred, w.retro_true_test);
            m.retro_mp_ratio = retro_s2.ops[bi].rect_mp_ratio;
            m.retro_t_oof = retro_s2.ops[bi].t_oof;
            m.retro_bridge = evalRetroBridge(retro_s2, e2_ops, w);

            // Compute exact symmetric quadratic-form cosine in R^{64 x 64}:
            //   Q_hat = sum_{a<=b} (w_p / p_std) * sym(phi_a phi_b^T)  vs  Q_true = sym(v1 v2^T)
            const int L = static_cast<int>(retro_s2.lens.size());
            const auto& rop = retro_s2.ops[bi];
            Mat Q_hat(D, D, 0.0), Q_true(D, D, 0.0);
            int pidx = 0;
            for (int a = 0; a < L; ++a) {
                for (int b = a; b < L; ++b) {
                    double coef = rop.w[pidx] / retro_s2.p_std[pidx];
                    ++pidx;
                    double mult = (a == b) ? coef : (0.5 * coef);
                    for (int i = 0; i < D; ++i) {
                        for (int j = 0; j < D; ++j) {
                            Q_hat(i, j) += mult * (retro_s2.lens[a][i] * retro_s2.lens[b][j]
                                                 + retro_s2.lens[b][i] * retro_s2.lens[a][j]);
                        }
                    }
                }
            }
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    Q_true(i, j) = 0.5 * (w.v1[i] * w.v2[j] + w.v2[i] * w.v1[j]);
            double num = 0.0, n1 = 0.0, n2 = 0.0;
            for (size_t k = 0; k < Q_hat.data.size(); ++k) {
                num += Q_hat.data[k] * Q_true.data[k];
                n1 += Q_hat.data[k] * Q_hat.data[k];
                n2 += Q_true.data[k] * Q_true.data[k];
            }
            double den = std::sqrt(n1) * std::sqrt(n2);
            m.q_form_cos = (den > 1e-12) ? (std::abs(num) / den) : 0.0;
        }

        // Arm 2: FORWARD_ONLY_NO_RETRO (E1 s2 on E1 lens + E2 s2 on E2 lens)
        m.fwd_unlocked = m.s2_e1 + m.s2_e2;
        if (!e1_s2.ops.empty() || !e2_s2.ops.empty()) {
            double c1 = evalRetroAxisCos(e1_s2, w.u_retro);
            double c2 = evalRetroAxisCos(e2_s2, w.u_retro);
            m.fwd_axis_cos = std::max(c1, c2);
            auto p1 = predictStage2(e1_s2, w.x_test);
            auto p2 = predictStage2(e2_s2, w.x_test);
            for (int i = 0; i < N_TEST; ++i)
                for (int d = 0; d < D; ++d) p1[i][d] += p2[i][d];
            m.fwd_pred_cos = flatCos(p1, w.retro_true_test);
            if (!e2_s2.ops.empty()) {
                auto fbe = evalRetroBridge(e2_s2, e2_ops, w);
                m.fwd_bridge_acc = fbe.sign_acc ? 1 : 0;
                m.fwd_chain_cos = fbe.chain_cos;
            }
        }

        // Arm 3: SHAM_ERA2_LENS ({v1_hat, v_rand1, v_rand2}, exact same dim as Phi_cum!)
        std::mt19937_64 sham_rng(seed ^ 0x5A5A5A5AULL);
        int extra_dims = std::max(0, m.phi_cum_dim - static_cast<int>(e1_lens.size()));
        auto sham_extra = randOrthonormalBasis(sham_rng, extra_dims, e1_lens);
        std::vector<VecD> sham_lens = e1_lens;
        for (const auto& v : sham_extra) {
            sham_lens.push_back(v);
            m.sham_max_ov_v2 = std::max(m.sham_max_ov_v2, std::abs(dotD(v, w.v2)));
        }
        auto sham_s2 = runStage2OnBuffer(w.x_e1, w.d_e1, sham_lens);
        m.sham_unlocked = static_cast<int>(sham_s2.ops.size());
        if (!sham_s2.ops.empty()) {
            m.sham_axis_cos = evalRetroAxisCos(sham_s2, w.u_retro);
            auto sham_pred = predictStage2(sham_s2, w.x_test);
            m.sham_pred_cos = flatCos(sham_pred, w.retro_true_test);
            auto sbe = evalRetroBridge(sham_s2, e2_ops, w);
            m.sham_bridge_acc = sbe.sign_acc ? 1 : 0;
            m.sham_chain_cos = sbe.chain_cos;
        }

        // Arm 4: RAW_QUADRATIC_ERA1 (full 2,080D x (x) x ridge on Buf_E1)
        m.rawq = runRawQuadraticEra1(w, e1_lens);

        // Arm 5: ONLINE_MLP_SEQUENTIAL (2-layer tanh Adam MLP, Era 1 -> Era 2)
        m.mlp = runSequentialMLP(w, seed);

        // --------------------------------------------------------------------
        // Null Control 1: LINEAR_ONLY_ERA1 (zero hidden u_retro in Era 1)
        // --------------------------------------------------------------------
        World w_lin = generateWorld(seed + 1000000ULL, Era1Type::LINEAR_ONLY);
        auto l_e1 = fitStage1(w_lin.x_e1, w_lin.d_e1);
        auto l_e2 = fitStage1(w_lin.x_e2, w_lin.d_e2);
        std::vector<VecD> l_e1_lens;
        for (const auto& op : l_e1) l_e1_lens.push_back(op.v);
        auto l_s2_e1 = runStage2OnBuffer(w_lin.x_e1, w_lin.d_e1, l_e1_lens);
        auto l_phi = mergeLenses(l_e1, l_e2);
        auto l_retro = runStage2OnBuffer(w_lin.x_e1, w_lin.d_e1, l_phi);
        m.null_linear_e1_fp = l_s2_e1.ops.empty() ? 0 : 1;
        m.null_linear_fp = l_retro.ops.empty() ? 0 : 1;

        // --------------------------------------------------------------------
        // Null Control 2: PURE_NULL_ERA1 (isotropic Gaussian noise in Era 1)
        // --------------------------------------------------------------------
        World w_iso = generateWorld(seed + 2000000ULL, Era1Type::PURE_NULL);
        auto i_e1 = fitStage1(w_iso.x_e1, w_iso.d_e1);
        auto i_e2 = fitStage1(w_iso.x_e2, w_iso.d_e2);
        std::vector<VecD> i_e1_lens;
        for (const auto& op : i_e1) i_e1_lens.push_back(op.v);
        auto i_s2_e1 = runStage2OnBuffer(w_iso.x_e1, w_iso.d_e1, i_e1_lens);
        auto i_phi = mergeLenses(i_e1, i_e2);
        auto i_retro = runStage2OnBuffer(w_iso.x_e1, w_iso.d_e1, i_phi);
        m.null_iso_e1_fp = i_s2_e1.ops.empty() ? 0 : 1;
        m.null_iso_fp = i_retro.ops.empty() ? 0 : 1;

        metrics[s] = std::move(m);
    }

    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // Aggregate statistics
    auto collect = [&](auto fn) {
        std::vector<double> v;
        v.reserve(NUM_SEEDS);
        for (const auto& m : metrics) v.push_back(static_cast<double>(fn(m)));
        return summarize(v);
    };
    auto countIf = [&](auto fn) {
        int c = 0;
        for (const auto& m : metrics) if (fn(m)) ++c;
        return c;
    };

    auto s1_e1 = collect([](const SeedMetrics& m) { return m.s1_e1; });
    auto s2_e1 = collect([](const SeedMetrics& m) { return m.s2_e1; });
    auto s1_e2 = collect([](const SeedMetrics& m) { return m.s1_e2; });
    auto s2_e2 = collect([](const SeedMetrics& m) { return m.s2_e2; });
    auto phi_dim = collect([](const SeedMetrics& m) { return m.phi_cum_dim; });

    int retro_hits = countIf([](const SeedMetrics& m) { return m.retro_unlocked > 0; });
    auto retro_axis = collect([](const SeedMetrics& m) { return m.retro_axis_cos; });
    auto retro_pred = collect([](const SeedMetrics& m) { return m.retro_pred_cos; });
    auto retro_mp = collect([](const SeedMetrics& m) { return m.retro_mp_ratio; });
    auto retro_t = collect([](const SeedMetrics& m) { return m.retro_t_oof; });
    auto v1_al = collect([](const SeedMetrics& m) { return m.v1_align; });
    auto v2_al = collect([](const SeedMetrics& m) { return m.v2_align; });
    auto v3_al = collect([](const SeedMetrics& m) { return m.v3_align; });
    auto q_cos = collect([](const SeedMetrics& m) { return m.q_form_cos; });
    auto sham_ov_all = collect([](const SeedMetrics& m) { return m.sham_max_ov_v2; });
    double sham_ov_hit_sum = 0.0; int sham_ov_hit_n = 0;
    double sham_ov_miss_sum = 0.0; int sham_ov_miss_n = 0;
    for (const auto& mm : metrics) {
        if (mm.sham_unlocked > 0) { sham_ov_hit_sum += mm.sham_max_ov_v2; ++sham_ov_hit_n; }
        else { sham_ov_miss_sum += mm.sham_max_ov_v2; ++sham_ov_miss_n; }
    }
    double sham_ov_hit = sham_ov_hit_n ? sham_ov_hit_sum / sham_ov_hit_n : 0.0;
    double sham_ov_miss = sham_ov_miss_n ? sham_ov_miss_sum / sham_ov_miss_n : 0.0;
    int br_det = countIf([](const SeedMetrics& m) { return m.retro_bridge.detected; });
    int br_right = countIf([](const SeedMetrics& m) { return m.retro_bridge.right_op; });
    int br_acc = countIf([](const SeedMetrics& m) { return m.retro_bridge.sign_acc; });
    int br_null_fp = countIf([](const SeedMetrics& m) { return m.retro_bridge.null_fp; });
    auto br_jmax = collect([](const SeedMetrics& m) { return m.retro_bridge.j_max; });
    auto br_jnull = collect([](const SeedMetrics& m) { return m.retro_bridge.j_null; });
    auto br_chain = collect([](const SeedMetrics& m) { return m.retro_bridge.chain_cos; });

    int fwd_hits = countIf([](const SeedMetrics& m) { return m.fwd_unlocked > 0; });
    auto fwd_axis = collect([](const SeedMetrics& m) { return m.fwd_axis_cos; });
    auto fwd_pred = collect([](const SeedMetrics& m) { return m.fwd_pred_cos; });
    int fwd_br = countIf([](const SeedMetrics& m) { return m.fwd_bridge_acc > 0; });
    auto fwd_chain = collect([](const SeedMetrics& m) { return m.fwd_chain_cos; });

    int sham_hits = countIf([](const SeedMetrics& m) { return m.sham_unlocked > 0; });
    auto sham_axis = collect([](const SeedMetrics& m) { return m.sham_axis_cos; });
    auto sham_pred = collect([](const SeedMetrics& m) { return m.sham_pred_cos; });
    int sham_br = countIf([](const SeedMetrics& m) { return m.sham_bridge_acc > 0; });
    auto sham_chain = collect([](const SeedMetrics& m) { return m.sham_chain_cos; });

    auto rawq_axis = collect([](const SeedMetrics& m) { return m.rawq.axis_cos; });
    auto rawq_pred = collect([](const SeedMetrics& m) { return m.rawq.pred_cos; });

    auto mlp_e1_axis = collect([](const SeedMetrics& m) { return m.mlp.e1_axis_cos; });
    auto mlp_e1_pred = collect([](const SeedMetrics& m) { return m.mlp.e1_pred_cos; });
    auto mlp_e2_axis = collect([](const SeedMetrics& m) { return m.mlp.e2_axis_cos; });
    auto mlp_e2_pred = collect([](const SeedMetrics& m) { return m.mlp.e2_pred_cos; });
    auto mlp_e2_chain = collect([](const SeedMetrics& m) { return m.mlp.e2_chain_cos; });

    int lin_fp = countIf([](const SeedMetrics& m) { return m.null_linear_fp > 0; });
    int lin_e1_fp = countIf([](const SeedMetrics& m) { return m.null_linear_e1_fp > 0; });
    int iso_fp = countIf([](const SeedMetrics& m) { return m.null_iso_fp > 0; });
    int iso_e1_fp = countIf([](const SeedMetrics& m) { return m.null_iso_e1_fp > 0; });

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "\n=== CAMPAIGN 09 WAVE 12 (I85): RETROACTIVE RE-INTERPRETATION (n=" << NUM_SEEDS << ") ===\n";
    std::cout << "Stage-1 Preconditions: S1_E1=" << s1_e1.mean << " (sd " << s1_e1.sd << ")"
              << " | S2_E1=" << s2_e1.mean
              << " | S1_E2=" << s1_e2.mean << " (sd " << s1_e2.sd << ")"
              << " | S2_E2=" << s2_e2.mean
              << " | |Phi_cum|=" << phi_dim.mean << "\n\n";

    std::cout << "Arm                      | Unlock | RetroAxisCos | RetroPredCos | BridgeAcc | ChainCos\n";
    std::cout << "-------------------------+--------+--------------+--------------+-----------+---------\n";
    std::cout << "RETRO_REINTERP_I85       | " << std::setw(2) << retro_hits << "/32  | "
              << std::setw(12) << retro_axis.mean << " | " << std::setw(12) << retro_pred.mean
              << " | " << std::setw(2) << br_acc << "/32     | " << std::setw(8) << br_chain.mean << "\n";
    std::cout << "FORWARD_ONLY_NO_RETRO    | " << std::setw(2) << fwd_hits << "/32  | "
              << std::setw(12) << fwd_axis.mean << " | " << std::setw(12) << fwd_pred.mean
              << " | " << std::setw(2) << fwd_br << "/32     | " << std::setw(8) << fwd_chain.mean << "\n";
    std::cout << "SHAM_ERA2_LENS           | " << std::setw(2) << sham_hits << "/32  | "
              << std::setw(12) << sham_axis.mean << " | " << std::setw(12) << sham_pred.mean
              << " | " << std::setw(2) << sham_br << "/32     | " << std::setw(8) << sham_chain.mean << "\n";
    std::cout << "RAW_QUADRATIC_ERA1 (2080)|  n/a   | "
              << std::setw(12) << rawq_axis.mean << " | " << std::setw(12) << rawq_pred.mean
              << " |   n/a     |   n/a\n";
    std::cout << "ONLINE_MLP_SEQ (after E1)|  n/a   | "
              << std::setw(12) << mlp_e1_axis.mean << " | " << std::setw(12) << mlp_e1_pred.mean
              << " |   n/a     |   n/a\n";
    std::cout << "ONLINE_MLP_SEQ (after E2)|  n/a   | "
              << std::setw(12) << mlp_e2_axis.mean << " | " << std::setw(12) << mlp_e2_pred.mean
              << " |   n/a     | " << std::setw(8) << mlp_e2_chain.mean << "\n\n";

    std::cout << "I85 Retroactive Diagnostics:\n"
              << "  rect_mp_ratio = " << retro_mp.mean << " (sd " << retro_mp.sd << ")\n"
              << "  t_oof         = " << retro_t.mean << " (sd " << retro_t.sd << ")\n"
              << "  Q_form_cos    = " << q_cos.mean << " (sd " << q_cos.sd << ")  [exact R^64x64 sym(v1 v2^T)]\n"
              << "  Lens align    = v1:" << v1_al.mean << " v2:" << v2_al.mean << " v3:" << v3_al.mean << "\n"
              << "  Sham |<vr,v2>|= all:" << sham_ov_all.mean << " hit(" << sham_ov_hit_n << "):" << sham_ov_hit
              << " miss(" << sham_ov_miss_n << "):" << sham_ov_miss << "\n"
              << "  Bridge det    = " << br_det << "/32 | right_op(v3)=" << br_right << "/32"
              << " | SignAcc=" << br_acc << "/32 | NullFP(v2)=" << br_null_fp << "/32\n"
              << "  |J_max(v3)|   = " << br_jmax.mean << " (true " << ALPHA_BRIDGE << ")"
              << " | |J_null(v2)| = " << br_jnull.mean << "\n\n";

    std::cout << "Null Controls (SpurRetro false positives):\n"
              << "  LINEAR_ONLY_ERA1 : E1=" << lin_e1_fp << "/32 | Retro=" << lin_fp << "/32"
              << " (SpurRetro=" << static_cast<double>(lin_fp) / NUM_SEEDS << ")\n"
              << "  PURE_NULL_ERA1   : E1=" << iso_e1_fp << "/32 | Retro=" << iso_fp << "/32"
              << " (SpurRetro=" << static_cast<double>(iso_fp) / NUM_SEEDS << ")\n";
    std::cout << "Wall time: " << std::setprecision(2) << wall_s << " s\n";

    // Write structured JSON report
    std::filesystem::path out_path(json_out);
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path());
    std::ofstream jf(json_out);
    jf << std::fixed << std::setprecision(6);
    jf << "{\n"
       << "  \"experiment\": \"c09_wave12_retro_reinterp\",\n"
       << "  \"idea\": \"I85\",\n"
       << "  \"config\": {\n"
       << "    \"D\": " << D << ",\n"
       << "    \"num_seeds\": " << NUM_SEEDS << ",\n"
       << "    \"N1\": " << N1 << ",\n"
       << "    \"N2\": " << N2 << ",\n"
       << "    \"N_test\": " << N_TEST << ",\n"
       << "    \"a1\": " << A1 << ",\n"
       << "    \"b_retro\": " << B_RETRO << ",\n"
       << "    \"a2\": " << A2 << ",\n"
       << "    \"a3\": " << A3 << ",\n"
       << "    \"alpha_bridge_true\": " << ALPHA_BRIDGE << ",\n"
       << "    \"noise_std\": " << NOISE_STD << ",\n"
       << "    \"ginibre_mult_s1\": " << GINIBRE_MULT_S1 << ",\n"
       << "    \"oof_z_thresh_s1\": " << OOF_Z_THRESH_S1 << ",\n"
       << "    \"rect_gin_mult_s2\": " << RECT_GIN_MULT_S2 << ",\n"
       << "    \"oof_t_thresh_s2\": " << OOF_T_THRESH_S2 << ",\n"
       << "    \"bridge_z_thresh\": " << BRIDGE_Z_THRESH << ",\n"
       << "    \"wall_seconds\": " << wall_s << ",\n"
       << "    \"omp_threads\": " << n_threads << "\n"
       << "  },\n"
       << "  \"preconditions\": {\n"
       << "    \"S1_E1_mean\": " << s1_e1.mean << ", \"S1_E1_sd\": " << s1_e1.sd << ",\n"
       << "    \"S2_E1_mean\": " << s2_e1.mean << ",\n"
       << "    \"S1_E2_mean\": " << s1_e2.mean << ", \"S1_E2_sd\": " << s1_e2.sd << ",\n"
       << "    \"S2_E2_mean\": " << s2_e2.mean << ",\n"
       << "    \"Phi_cum_dim_mean\": " << phi_dim.mean << "\n"
       << "  },\n"
       << "  \"arms\": {\n"
       << "    \"RETRO_REINTERP_I85\": {\n"
       << "      \"unlock_count\": " << retro_hits << ",\n"
       << "      \"unlock_rate\": " << static_cast<double>(retro_hits) / NUM_SEEDS << ",\n"
       << "      \"retro_axis_cos_mean\": " << retro_axis.mean << ", \"retro_axis_cos_sd\": " << retro_axis.sd << ",\n"
       << "      \"retro_pred_cos_mean\": " << retro_pred.mean << ", \"retro_pred_cos_sd\": " << retro_pred.sd << ",\n"
       << "      \"q_form_cos_mean\": " << q_cos.mean << ", \"q_form_cos_sd\": " << q_cos.sd << ",\n"
       << "      \"lens_v1_align_mean\": " << v1_al.mean << ", \"lens_v2_align_mean\": " << v2_al.mean << ", \"lens_v3_align_mean\": " << v3_al.mean << ",\n"
       << "      \"rect_mp_ratio_mean\": " << retro_mp.mean << ", \"rect_mp_ratio_sd\": " << retro_mp.sd << ",\n"
       << "      \"t_oof_mean\": " << retro_t.mean << ", \"t_oof_sd\": " << retro_t.sd << ",\n"
       << "      \"bridge_detected_count\": " << br_det << ",\n"
       << "      \"bridge_right_op_count\": " << br_right << ",\n"
       << "      \"bridge_sign_acc_count\": " << br_acc << ",\n"
       << "      \"bridge_sign_acc_rate\": " << static_cast<double>(br_acc) / NUM_SEEDS << ",\n"
       << "      \"bridge_null_fp_count\": " << br_null_fp << ",\n"
       << "      \"bridge_null_fp_rate\": " << static_cast<double>(br_null_fp) / NUM_SEEDS << ",\n"
       << "      \"j_max_mean\": " << br_jmax.mean << ", \"j_max_sd\": " << br_jmax.sd << ",\n"
       << "      \"j_null_mean\": " << br_jnull.mean << ", \"j_null_sd\": " << br_jnull.sd << ",\n"
       << "      \"chain2_cos_mean\": " << br_chain.mean << ", \"chain2_cos_sd\": " << br_chain.sd << "\n"
       << "    },\n"
       << "    \"FORWARD_ONLY_NO_RETRO\": {\n"
       << "      \"unlock_count\": " << fwd_hits << ",\n"
       << "      \"unlock_rate\": " << static_cast<double>(fwd_hits) / NUM_SEEDS << ",\n"
       << "      \"retro_axis_cos_mean\": " << fwd_axis.mean << ", \"retro_axis_cos_sd\": " << fwd_axis.sd << ",\n"
       << "      \"retro_pred_cos_mean\": " << fwd_pred.mean << ", \"retro_pred_cos_sd\": " << fwd_pred.sd << ",\n"
       << "      \"bridge_sign_acc_count\": " << fwd_br << ",\n"
       << "      \"bridge_sign_acc_rate\": " << static_cast<double>(fwd_br) / NUM_SEEDS << "\n"
       << "    },\n"
       << "    \"SHAM_ERA2_LENS\": {\n"
       << "      \"unlock_count\": " << sham_hits << ",\n"
       << "      \"unlock_rate\": " << static_cast<double>(sham_hits) / NUM_SEEDS << ",\n"
       << "      \"retro_axis_cos_mean\": " << sham_axis.mean << ", \"retro_axis_cos_sd\": " << sham_axis.sd << ",\n"
       << "      \"retro_pred_cos_mean\": " << sham_pred.mean << ", \"retro_pred_cos_sd\": " << sham_pred.sd << ",\n"
       << "      \"max_overlap_v2_all_mean\": " << sham_ov_all.mean << ",\n"
       << "      \"max_overlap_v2_unlocked_mean\": " << sham_ov_hit << ",\n"
       << "      \"max_overlap_v2_missed_mean\": " << sham_ov_miss << ",\n"
       << "      \"bridge_sign_acc_count\": " << sham_br << ",\n"
       << "      \"bridge_sign_acc_rate\": " << static_cast<double>(sham_br) / NUM_SEEDS << ",\n"
       << "      \"chain2_cos_mean\": " << sham_chain.mean << ", \"chain2_cos_sd\": " << sham_chain.sd << "\n"
       << "    },\n"
       << "    \"RAW_QUADRATIC_ERA1\": {\n"
       << "      \"feature_dim\": " << P_RAW_QUAD << ",\n"
       << "      \"retro_axis_cos_mean\": " << rawq_axis.mean << ", \"retro_axis_cos_sd\": " << rawq_axis.sd << ",\n"
       << "      \"retro_pred_cos_mean\": " << rawq_pred.mean << ", \"retro_pred_cos_sd\": " << rawq_pred.sd << "\n"
       << "    },\n"
       << "    \"ONLINE_MLP_SEQUENTIAL\": {\n"
       << "      \"after_e1_axis_cos_mean\": " << mlp_e1_axis.mean << ", \"after_e1_axis_cos_sd\": " << mlp_e1_axis.sd << ",\n"
       << "      \"after_e1_pred_cos_mean\": " << mlp_e1_pred.mean << ", \"after_e1_pred_cos_sd\": " << mlp_e1_pred.sd << ",\n"
       << "      \"after_e2_axis_cos_mean\": " << mlp_e2_axis.mean << ", \"after_e2_axis_cos_sd\": " << mlp_e2_axis.sd << ",\n"
       << "      \"after_e2_pred_cos_mean\": " << mlp_e2_pred.mean << ", \"after_e2_pred_cos_sd\": " << mlp_e2_pred.sd << ",\n"
       << "      \"after_e2_chain2_cos_mean\": " << mlp_e2_chain.mean << ", \"after_e2_chain2_cos_sd\": " << mlp_e2_chain.sd << "\n"
       << "    }\n"
       << "  },\n"
       << "  \"null_controls\": {\n"
       << "    \"LINEAR_ONLY_ERA1\": {\n"
       << "      \"e1_fp_count\": " << lin_e1_fp << ",\n"
       << "      \"retro_fp_count\": " << lin_fp << ",\n"
       << "      \"SpurRetro\": " << static_cast<double>(lin_fp) / NUM_SEEDS << "\n"
       << "    },\n"
       << "    \"PURE_NULL_ERA1\": {\n"
       << "      \"e1_fp_count\": " << iso_e1_fp << ",\n"
       << "      \"retro_fp_count\": " << iso_fp << ",\n"
       << "      \"SpurRetro\": " << static_cast<double>(iso_fp) / NUM_SEEDS << "\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
    jf.close();
    std::cout << "Saved JSON to " << json_out << "\n";
    return 0;
}
