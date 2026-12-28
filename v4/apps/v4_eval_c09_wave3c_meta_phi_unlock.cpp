// Campaign 09 Wave 3C — Meta-Phi Self-Referential Second-Order Unlock (I79)
//
// Hypothesis (I79 — Developmental Precondition Unlock):
//   In an O(64)-rotated world (D=64, n=32 seeds, N_obs=240 observed transitions):
//     Delta(x) = a1 * u1 * <v1, x> + a2 * u2 * <v2, x>
//              + am * u_meta * (<v1, x> * <v2, x>) + eps
//   Because <v1, x> and <v2, x> are independent zero-mean Gaussians, the
//   conjunctive term (<v1, x> * <v2, x>) has EXACTLY ZERO linear correlation
//   with EVERY direction in raw x-space.
//
//   Stage 1 (Silence Gen-1):
//     Ginibre-gated + split-half cross-fitted bilinear SVD extracts {(u_m, v_m)}
//     and grows acquired functional coordinates Phi^(1)(x) in R^(2M).
//   Stage 2 (Silence Gen-2, zero new external input):
//     Computes Gen-1 residual r_i = Delta_i - Delta_hat^(1)_i, forms compact
//     centered pairwise products P(x_i) = {phi_a(x_i) * phi_b(x_i)}_{a<=b}
//     (only 2M*(2M+1)/2 = 10 dims for M=2!), and runs Ginibre-gated + split-half
//     cross-fitted cross-covariance SVD between r_i and P(x_i).
//
// Arms (n=32 paired O(64)-rotated seeds, exact same N_obs=240 data):
//   1. META_PHI_I79         : Stage 1 Gen-1 bilinear -> Stage 2 Phi^(1) x Phi^(1) SVD
//   2. BILINEAR_GEN1_ONLY   : Stage 1 only (no Meta-Phi)
//   3. SHAM_PHI_STAGE2      : Stage 2 run on random orthonormal sham Phi of dim 2M
//   4. RAW_QUADRATIC_RIDGE  : Exact kernel ridge on raw x (x) x (2080D, N_obs=240)
//   5. ONLINE_MLP_2LAYER    : 2-layer tanh MLP (hidden=64, Adam) on same N_obs=240
//   6. LINEAR_ONLY_WORLD    : META_PHI_I79 on world with zero conjunctive u_meta
//   7. NULL_ISOTROPIC       : META_PHI_I79 on pure isotropic Gaussian noise
//
// Self-contained C++20 (zero libz / CUDA dependency; runs on lenobox CPU).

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

namespace {

constexpr int D = 64;
constexpr int NUM_SEEDS = 32;
constexpr int N_OBS = 240;
constexpr int N_TEST = 240;
constexpr int MAX_STAGE1_OPS = 6;
constexpr int MAX_STAGE2_OPS = 4;

// True world amplitudes (slightly distinct a1/a2 for cleaner SVD ordering,
// though P(x) = Phi^(1) x Phi^(1) is strictly O(2)-rotation invariant anyway).
constexpr double ALPHA_1 = 1.00;
constexpr double ALPHA_2 = 0.85;
constexpr double ALPHA_META = 0.90;
constexpr double NOISE_STD = 0.15;

// Statistical gating thresholds (Ginibre spectral edge + split-half cross-fit)
constexpr double GINIBRE_MULT_S1 = 1.28;
constexpr double GINIBRE_MULT_S2 = 1.28;
constexpr double OOF_Z_THRESH_S1 = 3.5;
constexpr double OOF_Z_THRESH_S2 = 3.5;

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

// Haar-style orthonormal basis subset via modified Gram-Schmidt (2 passes).
std::vector<VecD> randOrthonormalBasis(std::mt19937_64& rng, int count) {
    std::vector<VecD> basis;
    basis.reserve(count);
    for (int i = 0; i < count; ++i) {
        VecD w = randGaussD(rng, 1.0);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& b : basis) {
                double p = dotD(w, b);
                for (int d = 0; d < D; ++d) w[d] -= p * b[d];
            }
        }
        if (normD(w) < 1e-8) {
            --i;
            continue;
        }
        basis.push_back(normalizeD(w));
    }
    return basis;
}

// Symmetric Jacobi eigendecomposition: A = V * diag(evals) * V^T
// Sorted in descending order of eigenvalues.
void jacobiEigenSymmetric(Mat A, std::vector<double>& evals, Mat& evecs, int max_sweeps = 60) {
    const int n = A.rows;
    evecs = Mat(n, n, 0.0);
    for (int i = 0; i < n; ++i) evecs(i, i) = 1.0;

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                off += A(p, q) * A(p, q);
            }
        }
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

// SVD of M (rows R x cols C) via Gram matrix eigen-decomposition (handles R >= C or R < C).
struct SVDResult {
    std::vector<double> sigma;
    Mat U; // R x K
    Mat V; // C x K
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
            double ev = std::max(0.0, evals[k]);
            double sig = std::sqrt(ev);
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
            double ev = std::max(0.0, evals[k]);
            double sig = std::sqrt(ev);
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

// Solve linear system A * X = B (A is n x n SPD, B is n x m) via Gaussian elimination with partial pivoting.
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

struct World {
    VecD v1{}, v2{}, u1{}, u2{}, u_meta{};
    std::vector<VecD> x_train, d_train;
    std::vector<VecD> x_test, d_test;
    std::vector<VecD> conj_sign_test;   // u_meta * sign(<v1,x><v2,x>)
    std::vector<VecD> conj_cont_test;   // u_meta * (<v1,x><v2,x>)
};

enum class WorldType { CONJUNCTIVE, LINEAR_ONLY, NULL_ISOTROPIC };

World generateWorld(uint64_t seed, WorldType type) {
    std::mt19937_64 rng(seed);
    World w;
    auto basis = randOrthonormalBasis(rng, 5);
    w.v1 = basis[0];
    w.v2 = basis[1];
    w.u1 = basis[2];
    w.u2 = basis[3];
    w.u_meta = basis[4];

    auto sampleSplit = [&](int N, std::vector<VecD>& xs, std::vector<VecD>& ds,
                           std::vector<VecD>* cs_sign, std::vector<VecD>* cs_cont) {
        xs.resize(N);
        ds.resize(N);
        if (cs_sign) cs_sign->resize(N);
        if (cs_cont) cs_cont->resize(N);
        for (int i = 0; i < N; ++i) {
            VecD x = randGaussD(rng, 1.0);
            VecD eps = randGaussD(rng, type == WorldType::NULL_ISOTROPIC ? 1.0 : NOISE_STD);
            VecD d{};
            if (type == WorldType::NULL_ISOTROPIC) {
                d = eps;
            } else {
                double p1 = dotD(w.v1, x);
                double p2 = dotD(w.v2, x);
                double prod = p1 * p2;
                double sgn = (prod >= 0.0) ? 1.0 : -1.0;
                double am = (type == WorldType::CONJUNCTIVE) ? ALPHA_META : 0.0;
                for (int k = 0; k < D; ++k) {
                    d[k] = ALPHA_1 * p1 * w.u1[k] + ALPHA_2 * p2 * w.u2[k]
                         + am * prod * w.u_meta[k] + eps[k];
                }
                if (cs_sign) {
                    for (int k = 0; k < D; ++k) (*cs_sign)[i][k] = sgn * w.u_meta[k];
                }
                if (cs_cont) {
                    for (int k = 0; k < D; ++k) (*cs_cont)[i][k] = prod * w.u_meta[k];
                }
            }
            xs[i] = x;
            ds[i] = d;
        }
    };

    sampleSplit(N_OBS, w.x_train, w.d_train, nullptr, nullptr);
    sampleSplit(N_TEST, w.x_test, w.d_test, &w.conj_sign_test, &w.conj_cont_test);
    return w;
}

// Compute flattened cosine across all test transitions (N_TEST * D)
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

// Helper: cross-covariance matrix C = (1/N) sum_i u_hat_i * f_hat_i^T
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

// Cross-fitted split-half z-score for a candidate pair (u, v) on rows [start_idx, end_idx)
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

struct Stage1Op {
    VecD u{};
    VecD v{};
    double sigma = 0.0;
    double gain = 0.0;
};

struct Stage2Op {
    VecD u{};
    std::vector<double> w;
    double sigma = 0.0;
    double gain = 0.0;
};

struct MetaPhiModel {
    std::vector<Stage1Op> s1_ops;
    std::vector<Stage2Op> s2_ops;
    // Standardization stats for Phi^(1) and pairwise products P(x)
    std::vector<double> phi_mean, phi_std;
    std::vector<double> p_mean, p_std;
    // Optional sham basis (when testing SHAM_PHI_STAGE2)
    std::vector<VecD> sham_basis;
    bool use_sham = false;
};

std::vector<double> buildPhiRaw(const VecD& x, const std::vector<Stage1Op>& ops,
                                bool use_sham, const std::vector<VecD>& sham_basis) {
    if (use_sham) {
        std::vector<double> phi(sham_basis.size(), 0.0);
        for (size_t i = 0; i < sham_basis.size(); ++i) phi[i] = dotD(sham_basis[i], x);
        return phi;
    }
    std::vector<double> phi;
    phi.reserve(2 * ops.size());
    for (const auto& op : ops) {
        phi.push_back(dotD(op.v, x));
        phi.push_back(dotD(op.u, x));
    }
    return phi;
}

std::vector<double> buildPairwise(const std::vector<double>& phi) {
    const size_t K = phi.size();
    std::vector<double> p;
    p.reserve(K * (K + 1) / 2);
    for (size_t a = 0; a < K; ++a) {
        for (size_t b = a; b < K; ++b) {
            p.push_back(phi[a] * phi[b]);
        }
    }
    return p;
}

// Run Stage 1 (Ginibre-gated + split-half cross-fitted bilinear SVD)
std::vector<Stage1Op> fitStage1(const std::vector<VecD>& xs, const std::vector<VecD>& ds) {
    const int N = static_cast<int>(xs.size());
    const int half = N / 2;

    std::vector<std::vector<double>> x_feats(N, std::vector<double>(D, 0.0));
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) x_feats[i][d] = xs[i][d];
    }

    // Full cross-covariance and half-A cross-covariance for out-of-fold validation
    Mat C_full = crossCovUnit(ds, x_feats, 0, N);
    Mat C_halfA = crossCovUnit(ds, x_feats, 0, half);

    SVDResult svd_full = computeSVD(C_full, MAX_STAGE1_OPS);
    SVDResult svd_A = computeSVD(C_halfA, MAX_STAGE1_OPS);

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

    // Fit scalar gains {gain_m} by small-ridge least squares on observed (x, d):
    //   d_hat = sum_m gain_m * u_m * <v_m, x>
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
            for (int m = 0; m < M; ++m) {
                rhs(m, 0) += pv[m] * pu[m];
                for (int j = 0; j < M; ++j) {
                    G(m, j) += pv[m] * pv[j] * dotD(ops[m].u, ops[j].u);
                }
            }
        }
        Mat sol = solveLinear(G, rhs);
        for (int m = 0; m < M; ++m) ops[m].gain = sol(m, 0);
    }
    return ops;
}

VecD predictStage1(const VecD& x, const std::vector<Stage1Op>& ops) {
    VecD out{};
    for (const auto& op : ops) {
        double c = op.gain * dotD(op.v, x);
        for (int d = 0; d < D; ++d) out[d] += c * op.u[d];
    }
    return out;
}

// Run Stage 2 (Meta-Phi: Ginibre-gated + split-half cross-fitted residual SVD on P(x))
void fitStage2(MetaPhiModel& model, const std::vector<VecD>& xs, const std::vector<VecD>& ds,
               std::mt19937_64& rng) {
    const int N = static_cast<int>(xs.size());
    const int half = N / 2;
    const int M1 = static_cast<int>(model.s1_ops.size());
    if (M1 == 0) return;

    if (model.use_sham) {
        model.sham_basis = randOrthonormalBasis(rng, 2 * M1);
    }

    // 1. Compute Gen-1 residuals r_i = d_i - d_hat^(1)_i
    std::vector<VecD> res(N);
    for (int i = 0; i < N; ++i) {
        VecD p1 = predictStage1(xs[i], model.s1_ops);
        for (int d = 0; d < D; ++d) res[i][d] = ds[i][d] - p1[d];
    }

    // 2. Build & standardize Phi^(1)(x) using observed training samples only
    const int K_phi = 2 * M1;
    std::vector<std::vector<double>> phis(N);
    model.phi_mean.assign(K_phi, 0.0);
    model.phi_std.assign(K_phi, 1.0);
    for (int i = 0; i < N; ++i) {
        phis[i] = buildPhiRaw(xs[i], model.s1_ops, model.use_sham, model.sham_basis);
        for (int k = 0; k < K_phi; ++k) model.phi_mean[k] += phis[i][k];
    }
    for (int k = 0; k < K_phi; ++k) model.phi_mean[k] /= N;
    for (int k = 0; k < K_phi; ++k) {
        double v = 0.0;
        for (int i = 0; i < N; ++i) {
            double diff = phis[i][k] - model.phi_mean[k];
            v += diff * diff;
        }
        model.phi_std[k] = std::max(1e-6, std::sqrt(v / N));
    }
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < K_phi; ++k) {
            phis[i][k] = (phis[i][k] - model.phi_mean[k]) / model.phi_std[k];
        }
    }

    // 3. Build & standardize compact pairwise product features P(x) = {phi_a * phi_b}_{a<=b}
    const int K_P = K_phi * (K_phi + 1) / 2;
    std::vector<std::vector<double>> P_raw(N);
    model.p_mean.assign(K_P, 0.0);
    model.p_std.assign(K_P, 1.0);
    for (int i = 0; i < N; ++i) {
        P_raw[i] = buildPairwise(phis[i]);
        for (int k = 0; k < K_P; ++k) model.p_mean[k] += P_raw[i][k];
    }
    for (int k = 0; k < K_P; ++k) model.p_mean[k] /= N;
    for (int k = 0; k < K_P; ++k) {
        double v = 0.0;
        for (int i = 0; i < N; ++i) {
            double diff = P_raw[i][k] - model.p_mean[k];
            v += diff * diff;
        }
        model.p_std[k] = std::max(1e-6, std::sqrt(v / N));
    }
    std::vector<std::vector<double>> P(N, std::vector<double>(K_P, 0.0));
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < K_P; ++k) {
            P[i][k] = (P_raw[i][k] - model.p_mean[k]) / model.p_std[k];
        }
    }

    // 4. Rectangular Ginibre-gated + split-half cross-fitted cross-covariance SVD
    Mat C_full = crossCovUnit(res, P, 0, N);
    Mat C_halfA = crossCovUnit(res, P, 0, half);
    SVDResult svd_full = computeSVD(C_full, std::min(MAX_STAGE2_OPS, K_P));
    SVDResult svd_A = computeSVD(C_halfA, std::min(MAX_STAGE2_OPS, K_P));

    const double ginibre_null = (std::sqrt(static_cast<double>(D)) + std::sqrt(static_cast<double>(K_P)))
                              / std::sqrt(static_cast<double>(N) * D * K_P);
    const double gate = GINIBRE_MULT_S2 * ginibre_null;

    for (int k = 0; k < static_cast<int>(svd_full.sigma.size()); ++k) {
        if (svd_full.sigma[k] < gate) continue;

        VecD uA{};
        std::vector<double> wA(K_P, 0.0);
        for (int d = 0; d < D; ++d) uA[d] = svd_A.U(d, k);
        for (int j = 0; j < K_P; ++j) wA[j] = svd_A.V(j, k);

        double z_oof = splitHalfZScore(uA, wA, res, P, half, N);
        if (z_oof < OOF_Z_THRESH_S2) continue;

        Stage2Op op;
        op.w.resize(K_P, 0.0);
        for (int d = 0; d < D; ++d) op.u[d] = svd_full.U(d, k);
        for (int j = 0; j < K_P; ++j) op.w[j] = svd_full.V(j, k);
        op.u = normalizeD(op.u);
        normalizeInPlace(op.w);
        op.sigma = svd_full.sigma[k];
        model.s2_ops.push_back(op);
    }

    // 5. Fit scalar gains {beta_k} on standardized P(x)
    const int M2 = static_cast<int>(model.s2_ops.size());
    if (M2 > 0) {
        Mat G(M2, M2, 0.0);
        Mat rhs(M2, 1, 0.0);
        for (int m = 0; m < M2; ++m) G(m, m) = 1e-2 * N;
        for (int i = 0; i < N; ++i) {
            std::vector<double> pw(M2), pu(M2);
            for (int m = 0; m < M2; ++m) {
                pw[m] = dotVec(model.s2_ops[m].w, P[i]);
                pu[m] = dotD(model.s2_ops[m].u, res[i]);
            }
            for (int m = 0; m < M2; ++m) {
                rhs(m, 0) += pw[m] * pu[m];
                for (int j = 0; j < M2; ++j) {
                    G(m, j) += pw[m] * pw[j] * dotD(model.s2_ops[m].u, model.s2_ops[j].u);
                }
            }
        }
        Mat sol = solveLinear(G, rhs);
        for (int m = 0; m < M2; ++m) model.s2_ops[m].gain = sol(m, 0);
    }
}

VecD predictStage2(const VecD& x, const MetaPhiModel& model) {
    VecD out{};
    if (model.s2_ops.empty()) return out;
    std::vector<double> phi = buildPhiRaw(x, model.s1_ops, model.use_sham, model.sham_basis);
    for (size_t k = 0; k < phi.size(); ++k) {
        phi[k] = (phi[k] - model.phi_mean[k]) / model.phi_std[k];
    }
    std::vector<double> p = buildPairwise(phi);
    for (size_t k = 0; k < p.size(); ++k) {
        p[k] = (p[k] - model.p_mean[k]) / model.p_std[k];
    }
    for (const auto& op : model.s2_ops) {
        double c = op.gain * dotVec(op.w, p);
        for (int d = 0; d < D; ++d) out[d] += c * op.u[d];
    }
    return out;
}

// Baseline 4: Exact Kernel Ridge Regression on raw quadratic features x (x) x (2080D)
// Note: K(x, y) = <phi_quad(x), phi_quad(y)> = (<x, y>^2) for symmetric second-order tensor
// (with diagonal weighted by 1 and off-diagonal by sqrt(2), which is exact ||x x^T||_F!).
// Here we also include linear terms via K(x, y) = <x, y> + 0.5 * <x, y>^2 so the baseline
// gets the FULL benefit of both Gen-1 linear AND Gen-2 quadratic features!
std::vector<VecD> runRawQuadraticRidge(const World& w, std::vector<VecD>& pred_conj_out) {
    const int N = static_cast<int>(w.x_train.size());
    const int NT = static_cast<int>(w.x_test.size());

    // Build exact linear+quadratic kernel matrix K (N x N)
    Mat K(N, N, 0.0);
    double diag_sum = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = i; j < N; ++j) {
            double ip = dotD(w.x_train[i], w.x_train[j]);
            double val = ip + 0.5 * ip * ip;
            K(i, j) = val;
            K(j, i) = val;
        }
        diag_sum += K(i, i);
    }
    const double lambda = 0.5 * (diag_sum / N);
    for (int i = 0; i < N; ++i) K(i, i) += lambda;

    Mat Y(N, D, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) Y(i, d) = w.d_train[i][d];
    }
    Mat alpha = solveLinear(K, Y); // N x D

    // Also fit pure linear ridge on train to isolate the quadratic residual prediction
    Mat K_lin(N, N, 0.0);
    double lin_diag = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = i; j < N; ++j) {
            double ip = dotD(w.x_train[i], w.x_train[j]);
            K_lin(i, j) = ip;
            K_lin(j, i) = ip;
        }
        lin_diag += K_lin(i, i);
    }
    for (int i = 0; i < N; ++i) K_lin(i, i) += 0.5 * (lin_diag / N);
    Mat alpha_lin = solveLinear(K_lin, Y);

    std::vector<VecD> preds(NT);
    pred_conj_out.resize(NT);
    for (int t = 0; t < NT; ++t) {
        VecD pf{}, pl{};
        for (int i = 0; i < N; ++i) {
            double ip = dotD(w.x_test[t], w.x_train[i]);
            double kf = ip + 0.5 * ip * ip;
            for (int d = 0; d < D; ++d) {
                pf[d] += kf * alpha(i, d);
                pl[d] += ip * alpha_lin(i, d);
            }
        }
        preds[t] = pf;
        for (int d = 0; d < D; ++d) pred_conj_out[t][d] = pf[d] - pl[d];
    }
    return preds;
}

// Baseline 5: 2-layer tanh MLP (D=64 -> H=64 -> D=64) trained with Adam on N_obs=240
std::vector<VecD> runOnlineMLP(const World& w, uint64_t seed, std::vector<VecD>& pred_conj_out) {
    constexpr int H = 64;
    constexpr int EPOCHS = 180;
    constexpr double LR = 0.004;
    constexpr double WD = 1e-3;
    constexpr double B1 = 0.9;
    constexpr double B2 = 0.999;
    constexpr double EPS = 1e-8;

    const int N = static_cast<int>(w.x_train.size());
    const int NT = static_cast<int>(w.x_test.size());
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);

    // Xavier init
    double s1 = std::sqrt(2.0 / (D + H));
    double s2 = std::sqrt(2.0 / (H + D));
    std::normal_distribution<double> nd1(0.0, s1), nd2(0.0, s2);

    std::vector<double> W1(H * D), b1(H, 0.0), W2(D * H), b2(D, 0.0);
    for (double& v : W1) v = nd1(rng);
    for (double& v : W2) v = nd2(rng);

    std::vector<double> mW1(W1.size(), 0.0), vW1(W1.size(), 0.0);
    std::vector<double> mb1(b1.size(), 0.0), vb1(b1.size(), 0.0);
    std::vector<double> mW2(W2.size(), 0.0), vW2(W2.size(), 0.0);
    std::vector<double> mb2(b2.size(), 0.0), vb2(b2.size(), 0.0);

    std::vector<double> gW1(W1.size()), gb1(b1.size()), gW2(W2.size()), gb2(b2.size());
    std::vector<double> h(H), y(D), dh(H), dy(D);

    auto adamStep = [&](std::vector<double>& p, const std::vector<double>& g,
                        std::vector<double>& m, std::vector<double>& v, double bc1, double bc2) {
        for (size_t i = 0; i < p.size(); ++i) {
            double gi = g[i] + WD * p[i];
            m[i] = B1 * m[i] + (1.0 - B1) * gi;
            v[i] = B2 * v[i] + (1.0 - B2) * gi * gi;
            double mhat = m[i] / bc1;
            double vhat = v[i] / bc2;
            p[i] -= LR * mhat / (std::sqrt(vhat) + EPS);
        }
    };

    int step = 0;
    const double invN = 1.0 / N;
    for (int ep = 0; ep < EPOCHS; ++ep) {
        std::fill(gW1.begin(), gW1.end(), 0.0);
        std::fill(gb1.begin(), gb1.end(), 0.0);
        std::fill(gW2.begin(), gW2.end(), 0.0);
        std::fill(gb2.begin(), gb2.end(), 0.0);

        for (int n = 0; n < N; ++n) {
            const VecD& x = w.x_train[n];
            const VecD& tgt = w.d_train[n];
            for (int j = 0; j < H; ++j) {
                double z = b1[j];
                const int off = j * D;
                for (int d = 0; d < D; ++d) z += W1[off + d] * x[d];
                h[j] = std::tanh(z);
            }
            for (int o = 0; o < D; ++o) {
                double z = b2[o];
                const int off = o * H;
                for (int j = 0; j < H; ++j) z += W2[off + j] * h[j];
                y[o] = z;
                dy[o] = (y[o] - tgt[o]) * invN;
                gb2[o] += dy[o];
                for (int j = 0; j < H; ++j) gW2[off + j] += dy[o] * h[j];
            }
            for (int j = 0; j < H; ++j) {
                double s = 0.0;
                for (int o = 0; o < D; ++o) s += W2[o * H + j] * dy[o];
                double dz = s * (1.0 - h[j] * h[j]);
                gb1[j] += dz;
                const int off = j * D;
                for (int d = 0; d < D; ++d) gW1[off + d] += dz * x[d];
            }
        }
        ++step;
        double bc1 = 1.0 - std::pow(B1, step);
        double bc2 = 1.0 - std::pow(B2, step);
        adamStep(W1, gW1, mW1, vW1, bc1, bc2);
        adamStep(b1, gb1, mb1, vb1, bc1, bc2);
        adamStep(W2, gW2, mW2, vW2, bc1, bc2);
        adamStep(b2, gb2, mb2, vb2, bc1, bc2);
    }

    auto forward = [&](const VecD& x) -> VecD {
        VecD out{};
        for (int j = 0; j < H; ++j) {
            double z = b1[j];
            const int off = j * D;
            for (int d = 0; d < D; ++d) z += W1[off + d] * x[d];
            h[j] = std::tanh(z);
        }
        for (int o = 0; o < D; ++o) {
            double z = b2[o];
            const int off = o * H;
            for (int j = 0; j < H; ++j) z += W2[off + j] * h[j];
            out[o] = z;
        }
        return out;
    };

    // Isolate the nonlinear residual by subtracting the odd/linear component:
    //   f_even(x) = 0.5 * (f(x) + f(-x))  -- exact parity decomposition for tanh MLP!
    std::vector<VecD> preds(NT);
    pred_conj_out.resize(NT);
    for (int t = 0; t < NT; ++t) {
        VecD x_neg{};
        for (int d = 0; d < D; ++d) x_neg[d] = -w.x_test[t][d];
        VecD fp = forward(w.x_test[t]);
        VecD fn = forward(x_neg);
        preds[t] = fp;
        for (int d = 0; d < D; ++d) pred_conj_out[t][d] = 0.5 * (fp[d] + fn[d]);
    }
    return preds;
}

// Compute alignment with true u_meta from a model's predicted conjunctive residual vectors
double conjDirCosFromPreds(const std::vector<VecD>& conj_preds, const VecD& u_meta) {
    VecD mean_abs_proj{};
    double total_e = 0.0;
    for (const auto& p : conj_preds) {
        total_e += dotD(p, p);
    }
    if (total_e < 1e-12) return 0.0;
    // Fraction of conjunctive prediction energy lying along true u_meta (sqrt -> cosine)
    double meta_e = 0.0;
    for (const auto& p : conj_preds) {
        double c = dotD(p, u_meta);
        meta_e += c * c;
    }
    (void)mean_abs_proj;
    return std::sqrt(std::clamp(meta_e / total_e, 0.0, 1.0));
}

struct Stat {
    double mean = 0.0;
    double std = 0.0;
};

Stat calcStat(const std::vector<double>& v) {
    Stat s;
    if (v.empty()) return s;
    double sum = 0.0;
    for (double x : v) sum += x;
    s.mean = sum / v.size();
    double var = 0.0;
    for (double x : v) {
        double d = x - s.mean;
        var += d * d;
    }
    s.std = std::sqrt(var / v.size());
    return s;
}

struct ArmMetrics {
    std::vector<double> meta_op_cos;
    std::vector<double> conj_pred_cos;   // vs u_meta * sign(<v1,x><v2,x>)
    std::vector<double> conj_cont_cos;   // vs u_meta * (<v1,x><v2,x>)
    std::vector<double> full_trans_cos;
    std::vector<double> stage1_ops;
    std::vector<double> stage2_ops;
    double wall_ms = 0.0;
};

std::string fmtStat(const Stat& s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"mean\": " << s.mean << ", \"std\": " << s.std << "}";
    return oss.str();
}

} // namespace

int main() {
    auto t_total0 = std::chrono::steady_clock::now();

    ArmMetrics m_meta, m_gen1, m_sham, m_qridge, m_mlp, m_linworld, m_null;

    // 1. META_PHI_I79, BILINEAR_GEN1_ONLY, SHAM_PHI_STAGE2, RAW_QUADRATIC_RIDGE, ONLINE_MLP_2LAYER
    double t_meta = 0.0, t_gen1 = 0.0, t_sham = 0.0, t_qridge = 0.0, t_mlp = 0.0;
    double t_lin = 0.0, t_null = 0.0;

    for (int s = 0; s < NUM_SEEDS; ++s) {
        const uint64_t seed = 2026093001ULL + static_cast<uint64_t>(s) * 7919ULL;
        World w = generateWorld(seed, WorldType::CONJUNCTIVE);

        // --- BILINEAR_GEN1_ONLY ---
        auto t0 = std::chrono::steady_clock::now();
        std::vector<Stage1Op> s1_ops = fitStage1(w.x_train, w.d_train);
        std::vector<VecD> p_gen1(N_TEST), zero_conj(N_TEST);
        for (int i = 0; i < N_TEST; ++i) p_gen1[i] = predictStage1(w.x_test[i], s1_ops);
        auto t1 = std::chrono::steady_clock::now();
        t_gen1 += std::chrono::duration<double, std::milli>(t1 - t0).count();

        m_gen1.stage1_ops.push_back(static_cast<double>(s1_ops.size()));
        m_gen1.stage2_ops.push_back(0.0);
        m_gen1.meta_op_cos.push_back(0.0);
        m_gen1.conj_pred_cos.push_back(flatCos(zero_conj, w.conj_sign_test));
        m_gen1.conj_cont_cos.push_back(flatCos(zero_conj, w.conj_cont_test));
        m_gen1.full_trans_cos.push_back(flatCos(p_gen1, w.d_test));

        // --- META_PHI_I79 ---
        t0 = std::chrono::steady_clock::now();
        MetaPhiModel meta_model;
        meta_model.s1_ops = s1_ops;
        meta_model.use_sham = false;
        std::mt19937_64 rng_meta(seed ^ 0x1111ULL);
        fitStage2(meta_model, w.x_train, w.d_train, rng_meta);
        std::vector<VecD> p_meta_conj(N_TEST), p_meta_full(N_TEST);
        for (int i = 0; i < N_TEST; ++i) {
            p_meta_conj[i] = predictStage2(w.x_test[i], meta_model);
            for (int d = 0; d < D; ++d) p_meta_full[i][d] = p_gen1[i][d] + p_meta_conj[i][d];
        }
        t1 = std::chrono::steady_clock::now();
        t_meta += std::chrono::duration<double, std::milli>(t1 - t0).count();

        double best_meta_cos = 0.0;
        for (const auto& op : meta_model.s2_ops) {
            best_meta_cos = std::max(best_meta_cos, std::abs(dotD(op.u, w.u_meta)));
        }
        m_meta.stage1_ops.push_back(static_cast<double>(meta_model.s1_ops.size()));
        m_meta.stage2_ops.push_back(static_cast<double>(meta_model.s2_ops.size()));
        m_meta.meta_op_cos.push_back(best_meta_cos);
        m_meta.conj_pred_cos.push_back(flatCos(p_meta_conj, w.conj_sign_test));
        m_meta.conj_cont_cos.push_back(flatCos(p_meta_conj, w.conj_cont_test));
        m_meta.full_trans_cos.push_back(flatCos(p_meta_full, w.d_test));

        // --- SHAM_PHI_STAGE2 ---
        t0 = std::chrono::steady_clock::now();
        MetaPhiModel sham_model;
        sham_model.s1_ops = s1_ops;
        sham_model.use_sham = true;
        std::mt19937_64 rng_sham(seed ^ 0x5A5AULL);
        fitStage2(sham_model, w.x_train, w.d_train, rng_sham);
        std::vector<VecD> p_sham_conj(N_TEST), p_sham_full(N_TEST);
        for (int i = 0; i < N_TEST; ++i) {
            p_sham_conj[i] = predictStage2(w.x_test[i], sham_model);
            for (int d = 0; d < D; ++d) p_sham_full[i][d] = p_gen1[i][d] + p_sham_conj[i][d];
        }
        t1 = std::chrono::steady_clock::now();
        t_sham += std::chrono::duration<double, std::milli>(t1 - t0).count();

        double best_sham_cos = 0.0;
        for (const auto& op : sham_model.s2_ops) {
            best_sham_cos = std::max(best_sham_cos, std::abs(dotD(op.u, w.u_meta)));
        }
        m_sham.stage1_ops.push_back(static_cast<double>(sham_model.s1_ops.size()));
        m_sham.stage2_ops.push_back(static_cast<double>(sham_model.s2_ops.size()));
        m_sham.meta_op_cos.push_back(best_sham_cos);
        m_sham.conj_pred_cos.push_back(flatCos(p_sham_conj, w.conj_sign_test));
        m_sham.conj_cont_cos.push_back(flatCos(p_sham_conj, w.conj_cont_test));
        m_sham.full_trans_cos.push_back(flatCos(p_sham_full, w.d_test));

        // --- RAW_QUADRATIC_RIDGE ---
        t0 = std::chrono::steady_clock::now();
        std::vector<VecD> p_qr_conj;
        std::vector<VecD> p_qr_full = runRawQuadraticRidge(w, p_qr_conj);
        t1 = std::chrono::steady_clock::now();
        t_qridge += std::chrono::duration<double, std::milli>(t1 - t0).count();

        m_qridge.stage1_ops.push_back(0.0);
        m_qridge.stage2_ops.push_back(0.0);
        m_qridge.meta_op_cos.push_back(conjDirCosFromPreds(p_qr_conj, w.u_meta));
        m_qridge.conj_pred_cos.push_back(flatCos(p_qr_conj, w.conj_sign_test));
        m_qridge.conj_cont_cos.push_back(flatCos(p_qr_conj, w.conj_cont_test));
        m_qridge.full_trans_cos.push_back(flatCos(p_qr_full, w.d_test));

        // --- ONLINE_MLP_2LAYER ---
        t0 = std::chrono::steady_clock::now();
        std::vector<VecD> p_mlp_conj;
        std::vector<VecD> p_mlp_full = runOnlineMLP(w, seed, p_mlp_conj);
        t1 = std::chrono::steady_clock::now();
        t_mlp += std::chrono::duration<double, std::milli>(t1 - t0).count();

        m_mlp.stage1_ops.push_back(0.0);
        m_mlp.stage2_ops.push_back(0.0);
        m_mlp.meta_op_cos.push_back(conjDirCosFromPreds(p_mlp_conj, w.u_meta));
        m_mlp.conj_pred_cos.push_back(flatCos(p_mlp_conj, w.conj_sign_test));
        m_mlp.conj_cont_cos.push_back(flatCos(p_mlp_conj, w.conj_cont_test));
        m_mlp.full_trans_cos.push_back(flatCos(p_mlp_full, w.d_test));

        // --- LINEAR_ONLY_WORLD (Control 1: no over-triggering!) ---
        World w_lin = generateWorld(seed + 100000ULL, WorldType::LINEAR_ONLY);
        t0 = std::chrono::steady_clock::now();
        MetaPhiModel lin_model;
        lin_model.s1_ops = fitStage1(w_lin.x_train, w_lin.d_train);
        std::mt19937_64 rng_lin(seed ^ 0x2222ULL);
        fitStage2(lin_model, w_lin.x_train, w_lin.d_train, rng_lin);
        t1 = std::chrono::steady_clock::now();
        t_lin += std::chrono::duration<double, std::milli>(t1 - t0).count();
        m_linworld.stage1_ops.push_back(static_cast<double>(lin_model.s1_ops.size()));
        m_linworld.stage2_ops.push_back(static_cast<double>(lin_model.s2_ops.size()));

        // --- NULL_ISOTROPIC (Control 2: pure isotropic noise!) ---
        World w_null = generateWorld(seed + 200000ULL, WorldType::NULL_ISOTROPIC);
        t0 = std::chrono::steady_clock::now();
        MetaPhiModel null_model;
        null_model.s1_ops = fitStage1(w_null.x_train, w_null.d_train);
        std::mt19937_64 rng_null(seed ^ 0x3333ULL);
        fitStage2(null_model, w_null.x_train, w_null.d_train, rng_null);
        t1 = std::chrono::steady_clock::now();
        t_null += std::chrono::duration<double, std::milli>(t1 - t0).count();
        m_null.stage1_ops.push_back(static_cast<double>(null_model.s1_ops.size()));
        m_null.stage2_ops.push_back(static_cast<double>(null_model.s2_ops.size()));
    }

    m_meta.wall_ms = t_meta;
    m_gen1.wall_ms = t_gen1;
    m_sham.wall_ms = t_sham;
    m_qridge.wall_ms = t_qridge;
    m_mlp.wall_ms = t_mlp;
    m_linworld.wall_ms = t_lin;
    m_null.wall_ms = t_null;

    auto t_total1 = std::chrono::steady_clock::now();
    double total_wall_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();

    auto printArm = [&](const std::string& name, const ArmMetrics& m) {
        std::cout << std::left << std::setw(22) << name
                  << " | S1=" << std::fixed << std::setprecision(2) << calcStat(m.stage1_ops).mean
                  << " S2=" << calcStat(m.stage2_ops).mean
                  << " | MetaOpCos=" << std::setprecision(4) << calcStat(m.meta_op_cos).mean << "+-" << calcStat(m.meta_op_cos).std
                  << " | ConjSign=" << calcStat(m.conj_pred_cos).mean << "+-" << calcStat(m.conj_pred_cos).std
                  << " | ConjCont=" << calcStat(m.conj_cont_cos).mean << "+-" << calcStat(m.conj_cont_cos).std
                  << " | Full=" << calcStat(m.full_trans_cos).mean << "+-" << calcStat(m.full_trans_cos).std
                  << " | " << std::setprecision(1) << m.wall_ms << "ms\n";
    };

    std::cout << "=== Campaign 09 Wave 3C: Meta-Phi Second-Order Unlock (I79) ===\n";
    std::cout << "D=" << D << " n_seeds=" << NUM_SEEDS << " N_obs=" << N_OBS << " N_test=" << N_TEST << "\n";
    printArm("META_PHI_I79", m_meta);
    printArm("BILINEAR_GEN1_ONLY", m_gen1);
    printArm("SHAM_PHI_STAGE2", m_sham);
    printArm("RAW_QUADRATIC_RIDGE", m_qridge);
    printArm("ONLINE_MLP_2LAYER", m_mlp);
    std::cout << "LINEAR_ONLY_WORLD      | SpurS1=" << std::fixed << std::setprecision(4)
              << calcStat(m_linworld.stage1_ops).mean << " +- " << calcStat(m_linworld.stage1_ops).std
              << " | SpurS2=" << calcStat(m_linworld.stage2_ops).mean << " +- " << calcStat(m_linworld.stage2_ops).std
              << " | " << std::setprecision(1) << m_linworld.wall_ms << "ms\n";
    std::cout << "NULL_ISOTROPIC         | SpurS1=" << std::fixed << std::setprecision(4)
              << calcStat(m_null.stage1_ops).mean << " +- " << calcStat(m_null.stage1_ops).std
              << " | SpurS2=" << calcStat(m_null.stage2_ops).mean << " +- " << calcStat(m_null.stage2_ops).std
              << " | " << std::setprecision(1) << m_null.wall_ms << "ms\n";
    std::cout << "Total wall_ms: " << std::fixed << std::setprecision(2) << total_wall_ms << "\n";

    // Write compact JSON
    std::filesystem::create_directories("docs/campaign09_evidence");
    std::ofstream jf("docs/campaign09_evidence/wave3c_meta_phi_unlock.json");
    auto writeArmJson = [&](const std::string& name, const ArmMetrics& m, bool comma) {
        jf << "    \"" << name << "\": {\n"
           << "      \"Stage1Ops\": " << fmtStat(calcStat(m.stage1_ops)) << ",\n"
           << "      \"Stage2Ops\": " << fmtStat(calcStat(m.stage2_ops)) << ",\n"
           << "      \"MetaOpCos\": " << fmtStat(calcStat(m.meta_op_cos)) << ",\n"
           << "      \"ConjPredCos\": " << fmtStat(calcStat(m.conj_pred_cos)) << ",\n"
           << "      \"ConjContCos\": " << fmtStat(calcStat(m.conj_cont_cos)) << ",\n"
           << "      \"FullTransCos\": " << fmtStat(calcStat(m.full_trans_cos)) << ",\n"
           << "      \"wall_ms\": " << std::fixed << std::setprecision(2) << m.wall_ms << "\n"
           << "    }" << (comma ? "," : "") << "\n";
    };

    jf << "{\n"
       << "  \"experiment\": \"c09_wave3c_meta_phi_unlock\",\n"
       << "  \"D\": " << D << ",\n"
       << "  \"n_seeds\": " << NUM_SEEDS << ",\n"
       << "  \"N_obs\": " << N_OBS << ",\n"
       << "  \"N_test\": " << N_TEST << ",\n"
       << "  \"alpha1\": " << ALPHA_1 << ",\n"
       << "  \"alpha2\": " << ALPHA_2 << ",\n"
       << "  \"alpha_meta\": " << ALPHA_META << ",\n"
       << "  \"noise_std\": " << NOISE_STD << ",\n"
       << "  \"ginibre_mult_s1\": " << GINIBRE_MULT_S1 << ",\n"
       << "  \"ginibre_mult_s2\": " << GINIBRE_MULT_S2 << ",\n"
       << "  \"oof_z_thresh_s1\": " << OOF_Z_THRESH_S1 << ",\n"
       << "  \"oof_z_thresh_s2\": " << OOF_Z_THRESH_S2 << ",\n"
       << "  \"mlp_config\": {\"hidden\": 64, \"epochs\": 180, \"lr\": 0.004, \"weight_decay\": 0.001, \"optimizer\": \"adam\"},\n"
       << "  \"arms\": {\n";
    writeArmJson("META_PHI_I79", m_meta, true);
    writeArmJson("BILINEAR_GEN1_ONLY", m_gen1, true);
    writeArmJson("SHAM_PHI_STAGE2", m_sham, true);
    writeArmJson("RAW_QUADRATIC_RIDGE", m_qridge, true);
    writeArmJson("ONLINE_MLP_2LAYER", m_mlp, false);
    jf << "  },\n"
       << "  \"controls\": {\n"
       << "    \"LinearWorld_SpurStage1\": " << fmtStat(calcStat(m_linworld.stage1_ops)) << ",\n"
       << "    \"LinearWorld_SpurStage2\": " << fmtStat(calcStat(m_linworld.stage2_ops)) << ",\n"
       << "    \"NullWorld_SpurS1\": " << fmtStat(calcStat(m_null.stage1_ops)) << ",\n"
       << "    \"NullWorld_SpurS2\": " << fmtStat(calcStat(m_null.stage2_ops)) << "\n"
       << "  },\n"
       << "  \"developmental_unlock\": {\n"
       << "    \"Stage0_ConjPredCos\": 0.0,\n"
       << "    \"Stage1_ConjPredCos\": " << std::fixed << std::setprecision(4) << calcStat(m_gen1.conj_pred_cos).mean << ",\n"
       << "    \"Stage2_ConjPredCos\": " << std::fixed << std::setprecision(4) << calcStat(m_meta.conj_pred_cos).mean << ",\n"
       << "    \"Stage2_ConjContCos\": " << std::fixed << std::setprecision(4) << calcStat(m_meta.conj_cont_cos).mean << "\n"
       << "  },\n"
       << "  \"total_wall_ms\": " << std::fixed << std::setprecision(2) << total_wall_ms << "\n"
       << "}\n";
    jf.close();

    return 0;
}
