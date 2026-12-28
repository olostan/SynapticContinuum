// Campaign 09 Wave 5B — Recursive Developmental Ladder (I81)
// Phi^(1) -> Phi^(2) -> Phi^(3) & Cross-Level Commutators J^(1 -> 2)
//
// Scientific Question (I81):
//   "Can an acquired way of understanding become the foundation for developing
//    another way of understanding — recursively across 3 levels, with zero new
//    external data?"
//
// World (O(64)-rotated, D=64, n=32 paired seeds, N_obs=320, N_test=240):
//   Depth 1 (linear/bilinear, 3 orthonormal pairs (u_m, v_m)):
//     T^(1)(x) = sum_{m=1}^3 alpha_m * u_m * <v_m, x>
//     with <v_2, u_1> = 0.65 so T_1 pushes states into the Depth-2 regime!
//   Depth 2 (quadratic conjunctive, zero marginal linear correlation):
//     T^(2)(x) = beta_2 * u^(2) * (<v_1, x> * <v_2, x>)
//   Depth 3 (cubic 3-way conditional, zero marginal linear & quadratic corr):
//     T^(3)(x) = beta_3 * u^(3) * (<v_1, x> * <v_2, x> * <v_3, x>)
//     where u^(3) is orthogonal to u_1, u_2, u_3, u^(2).
//     In raw 64D space, symmetric cubic monomials live in C(64+2, 3) = 45,760D.
//
// Candidate (RECURSIVE_PHI_I81 — zero new external data across 3 silence stages):
//   Stage 1 (Silence Depth 1):
//     Rectangular Ginibre-gated + split-half cross-fitted bilinear SVD extracts
//     {(u_m, v_m)}, forming Phi^(1)(x) = [<v_1,x>, ..., <v_M1,x>] in R^{M1}.
//   Stage 2 (Silence Depth 2):
//     On Gen-1 residual r^(1)_i, same Ginibre-gated SVD on compact symmetric
//     pairwise products P^(2)(x) = Phi^(1) (x) Phi^(1) (6D for M1=3) extracts
//     (u^(2), w^(2)). Promotes phi^(2)(x) = <w^(2), P^(2)(x)> into coordinates.
//   Stage 3 (Silence Depth 3):
//     On Gen-2 residual r^(2)_i, same Ginibre-gated SVD on cross-level product
//     P^(3)(x) = phi^(2)(x) * Phi^(1)(x) (only 3D for M1=3!) extracts T^(3).
//   Cross-Level Commutator J^(1 -> 2):
//     J^(1 -> 2)_m = E_x[ |phi^(2)(x + gamma * u_m)| - |phi^(2)(x)| ]
//     Tests whether Stage-2's acquired regime identifies T_1 as its top unlocker.
//
// Arms & Controls (n=32 paired seeds):
//   1. RECURSIVE_PHI_I81  : Full Depth 1 -> 2 -> 3 + J^(1 -> 2)
//   2. DEPTH2_ONLY        : Stops at Stage 2 (measures exact Depth-3 lift)
//   3. SHAM_PHI_DEPTH3    : Replaces acquired phi^(2) with random quadratic in Phi^(1)
//   4. ONLINE_MLP_3LAYER  : 3-layer tanh MLP (64->64->64->64, Adam) on same N_obs=320
//   5. DEPTH2_ONLY_WORLD  : Control 1 (beta_3 = 0) -> expect SpurS3 = 0.000
//   6. NULL_ISOTROPIC     : Control 2 (pure noise) -> expect SpurS1/S2/S3 = 0.000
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
constexpr int N_OBS = 320;
constexpr int N_TEST = 240;

constexpr int MAX_STAGE1_OPS = 6;
constexpr int MAX_STAGE2_OPS = 4;
constexpr int MAX_STAGE3_OPS = 3;

// World generative parameters
constexpr double ALIGN_V2_U1 = 0.65;
constexpr double ALPHA_1 = 1.05;
constexpr double ALPHA_2 = 0.90;
constexpr double ALPHA_3 = 0.78;
constexpr double BETA_2 = 0.90;
constexpr double BETA_3 = 0.90;
constexpr double NOISE_STD = 0.15;

// Cross-level commutator probe magnitude
constexpr double COMM_GAMMA = 1.0;

// Statistical gating thresholds (rectangular Ginibre/MP edge + split-half OOF z)
constexpr double GINIBRE_MULT_S1 = 1.28;
constexpr double GINIBRE_MULT_S2 = 1.28;
constexpr double GINIBRE_MULT_S3 = 1.28;
constexpr double OOF_Z_THRESH_S1 = 3.5;
constexpr double OOF_Z_THRESH_S2 = 3.5;
constexpr double OOF_Z_THRESH_S3 = 3.5;

// 3-layer tanh MLP baseline config
constexpr int MLP_H1 = 64;
constexpr int MLP_H2 = 64;
constexpr int MLP_EPOCHS = 140;
constexpr double MLP_LR = 0.004;
constexpr double MLP_WD = 0.001;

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

// Symmetric Jacobi eigendecomposition: A = V * diag(evals) * V^T (descending evals)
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

enum class WorldType { DEPTH3_FULL, DEPTH2_ONLY, NULL_ISOTROPIC };

struct World {
    VecD v1{}, v2{}, v3{};
    VecD u1{}, u2{}, u3{};
    VecD u_d2{}, u_d3{};
    std::vector<VecD> x_train, d_train;
    std::vector<VecD> x_test, d_test;
    std::vector<VecD> d2_test, d3_test;
};

World generateWorld(uint64_t seed, WorldType type) {
    std::mt19937_64 rng(seed);
    World w;
    auto basis = randOrthonormalBasis(rng, 8);
    w.v1 = basis[0];
    w.v2 = basis[1];
    w.v3 = basis[2];

    // u1 aligns partially with v2 (<v2, u1> = 0.65), orthogonal to v1, v3, u2, u3, u_d2, u_d3
    const double perp = std::sqrt(std::max(0.0, 1.0 - ALIGN_V2_U1 * ALIGN_V2_U1));
    for (int d = 0; d < D; ++d) {
        w.u1[d] = ALIGN_V2_U1 * w.v2[d] + perp * basis[3][d];
    }
    w.u1 = normalizeD(w.u1);
    w.u2 = basis[4];
    w.u3 = basis[5];
    w.u_d2 = basis[6];
    w.u_d3 = basis[7];

    auto sampleSplit = [&](int N, std::vector<VecD>& xs, std::vector<VecD>& ds,
                           std::vector<VecD>* d2_out, std::vector<VecD>* d3_out) {
        xs.resize(N);
        ds.resize(N);
        if (d2_out) d2_out->resize(N);
        if (d3_out) d3_out->resize(N);
        for (int i = 0; i < N; ++i) {
            VecD x = randGaussD(rng, 1.0);
            VecD eps = randGaussD(rng, type == WorldType::NULL_ISOTROPIC ? 1.0 : NOISE_STD);
            VecD d{};
            if (type == WorldType::NULL_ISOTROPIC) {
                d = eps;
            } else {
                double p1 = dotD(w.v1, x);
                double p2 = dotD(w.v2, x);
                double p3 = dotD(w.v3, x);
                double q12 = p1 * p2;
                double c123 = p1 * p2 * p3;
                double b3 = (type == WorldType::DEPTH3_FULL) ? BETA_3 : 0.0;
                for (int k = 0; k < D; ++k) {
                    d[k] = ALPHA_1 * p1 * w.u1[k]
                         + ALPHA_2 * p2 * w.u2[k]
                         + ALPHA_3 * p3 * w.u3[k]
                         + BETA_2 * q12 * w.u_d2[k]
                         + b3 * c123 * w.u_d3[k]
                         + eps[k];
                }
                if (d2_out) {
                    for (int k = 0; k < D; ++k) (*d2_out)[i][k] = BETA_2 * q12 * w.u_d2[k];
                }
                if (d3_out) {
                    for (int k = 0; k < D; ++k) (*d3_out)[i][k] = b3 * c123 * w.u_d3[k];
                }
            }
            xs[i] = x;
            ds[i] = d;
        }
    };

    sampleSplit(N_OBS, w.x_train, w.d_train, nullptr, nullptr);
    sampleSplit(N_TEST, w.x_test, w.d_test, &w.d2_test, &w.d3_test);
    return w;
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

// Unit-normalized cross-covariance C = (1/N) sum_i t_hat_i * f_hat_i^T
Mat crossCovUnit(const std::vector<VecD>& targets,
                 const std::vector<std::vector<double>>& feats,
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

// Exact rectangular Ginibre / Marchenko-Pastur spectral edge for unit-normalized crossCovUnit
inline double rectGinibreEdge(int N, int rows_D, int cols_F) {
    return (std::sqrt(static_cast<double>(rows_D)) + std::sqrt(static_cast<double>(cols_F)))
           / std::sqrt(static_cast<double>(N) * rows_D * cols_F);
}

double splitHalfZScore(const VecD& u, const std::vector<double>& v,
                       const std::vector<VecD>& targets,
                       const std::vector<std::vector<double>>& feats,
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

struct FactoredOp {
    VecD u{};
    std::vector<double> w;
    double sigma = 0.0;
    double gain = 0.0;
};

struct FeatureScaler {
    std::vector<double> mean;
    std::vector<double> inv_std;

    void fit(const std::vector<std::vector<double>>& X) {
        const int N = static_cast<int>(X.size());
        const int F = static_cast<int>(X[0].size());
        mean.assign(F, 0.0);
        inv_std.assign(F, 1.0);
        for (int i = 0; i < N; ++i) {
            for (int f = 0; f < F; ++f) mean[f] += X[i][f];
        }
        for (int f = 0; f < F; ++f) mean[f] /= N;
        for (int f = 0; f < F; ++f) {
            double v = 0.0;
            for (int i = 0; i < N; ++i) {
                double d = X[i][f] - mean[f];
                v += d * d;
            }
            double sd = std::max(1e-6, std::sqrt(v / N));
            inv_std[f] = 1.0 / sd;
        }
    }

    std::vector<double> transform(const std::vector<double>& x) const {
        const size_t F = mean.size();
        std::vector<double> out(F, 0.0);
        for (size_t f = 0; f < F; ++f) out[f] = (x[f] - mean[f]) * inv_std[f];
        return out;
    }
};

struct RecursivePhiModel {
    std::vector<Stage1Op> s1_ops;
    std::vector<FactoredOp> s2_ops;
    std::vector<FactoredOp> s3_ops;

    FeatureScaler phi1_scaler;
    FeatureScaler p2_scaler;
    FeatureScaler p3_scaler;

    // Promoted Stage-2 coordinate weight (either learned s2_ops[0].w or sham random vector)
    std::vector<double> phi2_w;
    double phi2_mean = 0.0;
    double phi2_inv_std = 1.0;

    // Cross-level commutator J^(1 -> 2)_m
    std::vector<double> comm_1_to_2;
    int comm_top1_idx = -1;
};

std::vector<double> evalPhi1Raw(const VecD& x, const std::vector<Stage1Op>& ops) {
    std::vector<double> phi(ops.size(), 0.0);
    for (size_t m = 0; m < ops.size(); ++m) {
        phi[m] = dotD(ops[m].v, x);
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

double evalPhi2Raw(const RecursivePhiModel& model, const VecD& x) {
    auto phi1 = model.phi1_scaler.transform(evalPhi1Raw(x, model.s1_ops));
    auto p2 = model.p2_scaler.transform(buildPairwise(phi1));
    return dotVec(model.phi2_w, p2);
}

double evalPhi2Std(const RecursivePhiModel& model, const VecD& x) {
    return (evalPhi2Raw(model, x) - model.phi2_mean) * model.phi2_inv_std;
}

std::vector<double> buildCrossLevelP3Raw(const RecursivePhiModel& model, const VecD& x) {
    auto phi1 = model.phi1_scaler.transform(evalPhi1Raw(x, model.s1_ops));
    double phi2 = evalPhi2Std(model, x);
    std::vector<double> p3(phi1.size(), 0.0);
    for (size_t m = 0; m < phi1.size(); ++m) p3[m] = phi2 * phi1[m];
    return p3;
}

// Generic Ginibre-gated + split-half cross-fitted SVD operator discovery + ridge gain fit
std::vector<FactoredOp> fitFactoredStage(
    const std::vector<VecD>& targets,
    const std::vector<std::vector<double>>& feats,
    int max_ops,
    double ginibre_mult,
    double oof_z_thresh) {
    const int N = static_cast<int>(targets.size());
    const int half = N / 2;
    const int F = static_cast<int>(feats[0].size());

    Mat C_full = crossCovUnit(targets, feats, 0, N);
    Mat C_halfA = crossCovUnit(targets, feats, 0, half);

    const int K = std::min({D, F, max_ops});
    SVDResult svd_full = computeSVD(C_full, K);
    SVDResult svd_A = computeSVD(C_halfA, K);

    const double edge = rectGinibreEdge(N, D, F);
    const double gate = ginibre_mult * edge;

    std::vector<FactoredOp> ops;
    for (int k = 0; k < static_cast<int>(svd_full.sigma.size()); ++k) {
        if (svd_full.sigma[k] < gate) continue;

        VecD uA{};
        std::vector<double> wA(F, 0.0);
        for (int d = 0; d < D; ++d) uA[d] = svd_A.U(d, k);
        for (int f = 0; f < F; ++f) wA[f] = svd_A.V(f, k);

        double z_oof = splitHalfZScore(uA, wA, targets, feats, half, N);
        if (z_oof < oof_z_thresh) continue;

        FactoredOp op;
        op.w.assign(F, 0.0);
        for (int d = 0; d < D; ++d) op.u[d] = svd_full.U(d, k);
        for (int f = 0; f < F; ++f) op.w[f] = svd_full.V(f, k);
        op.u = normalizeD(op.u);
        normalizeInPlace(op.w);
        op.sigma = svd_full.sigma[k];
        ops.push_back(std::move(op));
    }

    // Fit scalar gains via small-ridge least squares on (feats, targets)
    const int M = static_cast<int>(ops.size());
    if (M > 0) {
        Mat G(M, M, 0.0);
        Mat rhs(M, 1, 0.0);
        for (int m = 0; m < M; ++m) G(m, m) = 1e-3 * N;
        for (int i = 0; i < N; ++i) {
            std::vector<double> pw(M), pu(M);
            for (int m = 0; m < M; ++m) {
                pw[m] = dotVec(ops[m].w, feats[i]);
                pu[m] = dotD(ops[m].u, targets[i]);
            }
            for (int m = 0; m < M; ++m) {
                rhs(m, 0) += pw[m] * pu[m];
                for (int j = 0; j < M; ++j) {
                    G(m, j) += pw[m] * pw[j] * dotD(ops[m].u, ops[j].u);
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

VecD predictFactoredOps(const std::vector<double>& feat, const std::vector<FactoredOp>& ops) {
    VecD out{};
    for (const auto& op : ops) {
        double c = op.gain * dotVec(op.w, feat);
        for (int d = 0; d < D; ++d) out[d] += c * op.u[d];
    }
    return out;
}

RecursivePhiModel fitRecursivePhi(
    const std::vector<VecD>& xs,
    const std::vector<VecD>& ds,
    bool run_stage3,
    bool use_sham_phi2,
    std::mt19937_64& rng) {
    const int N = static_cast<int>(xs.size());
    RecursivePhiModel model;

    // --- Stage 1: Bilinear SVD on raw x ---
    std::vector<std::vector<double>> x_feats(N, std::vector<double>(D, 0.0));
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) x_feats[i][d] = xs[i][d];
    }
    auto s1_factored = fitFactoredStage(ds, x_feats, MAX_STAGE1_OPS, GINIBRE_MULT_S1, OOF_Z_THRESH_S1);
    for (const auto& op : s1_factored) {
        Stage1Op s1;
        s1.u = op.u;
        for (int d = 0; d < D; ++d) s1.v[d] = op.w[d];
        s1.v = normalizeD(s1.v);
        s1.sigma = op.sigma;
        s1.gain = op.gain;
        model.s1_ops.push_back(s1);
    }

    const int M1 = static_cast<int>(model.s1_ops.size());
    if (M1 == 0) return model;

    // Gen-1 residuals
    std::vector<VecD> r1(N);
    for (int i = 0; i < N; ++i) {
        VecD p1 = predictStage1(xs[i], model.s1_ops);
        for (int d = 0; d < D; ++d) r1[i][d] = ds[i][d] - p1[d];
    }

    // Build & standardize Phi^(1)(x)
    std::vector<std::vector<double>> phi1_raw(N);
    for (int i = 0; i < N; ++i) phi1_raw[i] = evalPhi1Raw(xs[i], model.s1_ops);
    model.phi1_scaler.fit(phi1_raw);
    std::vector<std::vector<double>> phi1(N);
    for (int i = 0; i < N; ++i) phi1[i] = model.phi1_scaler.transform(phi1_raw[i]);

    // --- Stage 2: Compact Phi^(1) (x) Phi^(1) SVD on Gen-1 residual ---
    std::vector<std::vector<double>> p2_raw(N);
    for (int i = 0; i < N; ++i) p2_raw[i] = buildPairwise(phi1[i]);
    model.p2_scaler.fit(p2_raw);
    std::vector<std::vector<double>> p2(N);
    for (int i = 0; i < N; ++i) p2[i] = model.p2_scaler.transform(p2_raw[i]);

    model.s2_ops = fitFactoredStage(r1, p2, MAX_STAGE2_OPS, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
    if (model.s2_ops.empty()) return model;

    // Promote acquired Stage-2 coordinate phi^(2)(x) (or random quadratic sham)
    const int K_P2 = static_cast<int>(p2[0].size());
    if (use_sham_phi2) {
        std::normal_distribution<double> nd(0.0, 1.0);
        model.phi2_w.assign(K_P2, 0.0);
        for (int k = 0; k < K_P2; ++k) model.phi2_w[k] = nd(rng);
        normalizeInPlace(model.phi2_w);
    } else {
        model.phi2_w = model.s2_ops[0].w;
    }

    // Standardize promoted phi^(2) on training inputs only
    double m2 = 0.0;
    std::vector<double> phi2_raw_vals(N, 0.0);
    for (int i = 0; i < N; ++i) {
        phi2_raw_vals[i] = dotVec(model.phi2_w, p2[i]);
        m2 += phi2_raw_vals[i];
    }
    m2 /= N;
    double v2 = 0.0;
    for (int i = 0; i < N; ++i) {
        double diff = phi2_raw_vals[i] - m2;
        v2 += diff * diff;
    }
    model.phi2_mean = m2;
    model.phi2_inv_std = 1.0 / std::max(1e-6, std::sqrt(v2 / N));

    // --- Cross-Level Commutator J^(1 -> 2)_m = E_x[ |phi^(2)(x + gamma*u_m)| - |phi^(2)(x)| ] ---
    if (!use_sham_phi2) {
        model.comm_1_to_2.assign(M1, 0.0);
        std::vector<double> base_abs(N, 0.0);
        for (int i = 0; i < N; ++i) base_abs[i] = std::abs(evalPhi2Std(model, xs[i]));

        double best_j = -1e18;
        int best_m = -1;
        for (int m = 0; m < M1; ++m) {
            double acc = 0.0;
            for (int i = 0; i < N; ++i) {
                VecD xp{};
                for (int d = 0; d < D; ++d) xp[d] = xs[i][d] + COMM_GAMMA * model.s1_ops[m].u[d];
                acc += std::abs(evalPhi2Std(model, xp)) - base_abs[i];
            }
            model.comm_1_to_2[m] = acc / N;
            if (model.comm_1_to_2[m] > best_j) {
                best_j = model.comm_1_to_2[m];
                best_m = m;
            }
        }
        model.comm_top1_idx = best_m;
    }

    if (!run_stage3) return model;

    // Gen-2 residuals
    std::vector<VecD> r2(N);
    for (int i = 0; i < N; ++i) {
        VecD p2_pred = predictFactoredOps(p2[i], model.s2_ops);
        for (int d = 0; d < D; ++d) r2[i][d] = r1[i][d] - p2_pred[d];
    }

    // --- Stage 3: Cross-level interaction P^(3)(x) = phi^(2)(x) * Phi^(1)(x) (only 3D!) ---
    std::vector<std::vector<double>> p3_raw(N);
    for (int i = 0; i < N; ++i) p3_raw[i] = buildCrossLevelP3Raw(model, xs[i]);
    model.p3_scaler.fit(p3_raw);
    std::vector<std::vector<double>> p3(N);
    for (int i = 0; i < N; ++i) p3[i] = model.p3_scaler.transform(p3_raw[i]);

    model.s3_ops = fitFactoredStage(r2, p3, MAX_STAGE3_OPS, GINIBRE_MULT_S3, OOF_Z_THRESH_S3);
    return model;
}

VecD predictRecursiveS3(const RecursivePhiModel& model, const VecD& x) {
    if (model.s3_ops.empty()) return VecD{};
    auto p3 = model.p3_scaler.transform(buildCrossLevelP3Raw(model, x));
    return predictFactoredOps(p3, model.s3_ops);
}

VecD predictRecursiveFull(const RecursivePhiModel& model, const VecD& x) {
    VecD out = predictStage1(x, model.s1_ops);
    if (!model.s2_ops.empty()) {
        auto phi1 = model.phi1_scaler.transform(evalPhi1Raw(x, model.s1_ops));
        auto p2 = model.p2_scaler.transform(buildPairwise(phi1));
        VecD pred2 = predictFactoredOps(p2, model.s2_ops);
        for (int d = 0; d < D; ++d) out[d] += pred2[d];
    }
    if (!model.s3_ops.empty()) {
        VecD pred3 = predictRecursiveS3(model, x);
        for (int d = 0; d < D; ++d) out[d] += pred3[d];
    }
    return out;
}

// 3-layer tanh MLP (64 -> 64 -> 64 -> 64) trained with Adam on N_obs=320 transitions
struct MLP3 {
    std::vector<double> W1, b1, W2, b2, W3, b3;

    MLP3(std::mt19937_64& rng) {
        auto init = [&](std::vector<double>& W, int in_d, int out_d) {
            W.resize(static_cast<size_t>(in_d) * out_d);
            double sd = std::sqrt(1.0 / in_d);
            std::normal_distribution<double> nd(0.0, sd);
            for (double& v : W) v = nd(rng);
        };
        init(W1, D, MLP_H1);
        b1.assign(MLP_H1, 0.0);
        init(W2, MLP_H1, MLP_H2);
        b2.assign(MLP_H2, 0.0);
        init(W3, MLP_H2, D);
        b3.assign(D, 0.0);
    }

    VecD forward(const VecD& x) const {
        std::array<double, MLP_H1> h1{};
        for (int j = 0; j < MLP_H1; ++j) {
            double s = b1[j];
            for (int i = 0; i < D; ++i) s += W1[static_cast<size_t>(i) * MLP_H1 + j] * x[i];
            h1[j] = std::tanh(s);
        }
        std::array<double, MLP_H2> h2{};
        for (int j = 0; j < MLP_H2; ++j) {
            double s = b2[j];
            for (int i = 0; i < MLP_H1; ++i) s += W2[static_cast<size_t>(i) * MLP_H2 + j] * h1[i];
            h2[j] = std::tanh(s);
        }
        VecD out{};
        for (int j = 0; j < D; ++j) {
            double s = b3[j];
            for (int i = 0; i < MLP_H2; ++i) s += W3[static_cast<size_t>(i) * D + j] * h2[i];
            out[j] = s;
        }
        return out;
    }
};

std::vector<VecD> trainAndEvalMLP3(const World& w, std::mt19937_64& rng) {
    MLP3 net(rng);
    const int N = static_cast<int>(w.x_train.size());

    auto zeroLike = [](const std::vector<double>& v) { return std::vector<double>(v.size(), 0.0); };
    std::vector<double> mW1 = zeroLike(net.W1), vW1 = zeroLike(net.W1);
    std::vector<double> mb1 = zeroLike(net.b1), vb1 = zeroLike(net.b1);
    std::vector<double> mW2 = zeroLike(net.W2), vW2 = zeroLike(net.W2);
    std::vector<double> mb2 = zeroLike(net.b2), vb2 = zeroLike(net.b2);
    std::vector<double> mW3 = zeroLike(net.W3), vW3 = zeroLike(net.W3);
    std::vector<double> mb3 = zeroLike(net.b3), vb3 = zeroLike(net.b3);

    std::vector<double> gW1(net.W1.size()), gb1(net.b1.size());
    std::vector<double> gW2(net.W2.size()), gb2(net.b2.size());
    std::vector<double> gW3(net.W3.size()), gb3(net.b3.size());

    auto adamUpdate = [&](std::vector<double>& p, const std::vector<double>& g,
                          std::vector<double>& m, std::vector<double>& v,
                          double b1c, double b2c, bool decay) {
        constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
        for (size_t i = 0; i < p.size(); ++i) {
            double grad = g[i] + (decay ? MLP_WD * p[i] : 0.0);
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad;
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad * grad;
            double mhat = m[i] / b1c;
            double vhat = v[i] / b2c;
            p[i] -= MLP_LR * mhat / (std::sqrt(vhat) + eps);
        }
    };

    const double invN = 1.0 / static_cast<double>(N);
    std::array<double, MLP_H1> h1{}, dh1{};
    std::array<double, MLP_H2> h2{}, dh2{};
    VecD dy{};

    for (int ep = 1; ep <= MLP_EPOCHS; ++ep) {
        std::fill(gW1.begin(), gW1.end(), 0.0);
        std::fill(gb1.begin(), gb1.end(), 0.0);
        std::fill(gW2.begin(), gW2.end(), 0.0);
        std::fill(gb2.begin(), gb2.end(), 0.0);
        std::fill(gW3.begin(), gW3.end(), 0.0);
        std::fill(gb3.begin(), gb3.end(), 0.0);

        for (int n = 0; n < N; ++n) {
            const VecD& x = w.x_train[n];
            const VecD& y = w.d_train[n];

            for (int j = 0; j < MLP_H1; ++j) {
                double s = net.b1[j];
                for (int i = 0; i < D; ++i) s += net.W1[static_cast<size_t>(i) * MLP_H1 + j] * x[i];
                h1[j] = std::tanh(s);
            }
            for (int j = 0; j < MLP_H2; ++j) {
                double s = net.b2[j];
                for (int i = 0; i < MLP_H1; ++i) s += net.W2[static_cast<size_t>(i) * MLP_H2 + j] * h1[i];
                h2[j] = std::tanh(s);
            }
            for (int j = 0; j < D; ++j) {
                double s = net.b3[j];
                for (int i = 0; i < MLP_H2; ++i) s += net.W3[static_cast<size_t>(i) * D + j] * h2[i];
                dy[j] = (s - y[j]) * invN;
                gb3[j] += dy[j];
            }
            for (int i = 0; i < MLP_H2; ++i) {
                double grad_h2 = 0.0;
                double hi = h2[i];
                for (int j = 0; j < D; ++j) {
                    double dj = dy[j];
                    gW3[static_cast<size_t>(i) * D + j] += hi * dj;
                    grad_h2 += net.W3[static_cast<size_t>(i) * D + j] * dj;
                }
                dh2[i] = grad_h2 * (1.0 - hi * hi);
                gb2[i] += dh2[i];
            }
            for (int i = 0; i < MLP_H1; ++i) {
                double grad_h1 = 0.0;
                double hi = h1[i];
                for (int j = 0; j < MLP_H2; ++j) {
                    double dj = dh2[j];
                    gW2[static_cast<size_t>(i) * MLP_H2 + j] += hi * dj;
                    grad_h1 += net.W2[static_cast<size_t>(i) * MLP_H2 + j] * dj;
                }
                dh1[i] = grad_h1 * (1.0 - hi * hi);
                gb1[i] += dh1[i];
            }
            for (int i = 0; i < D; ++i) {
                double xi = x[i];
                for (int j = 0; j < MLP_H1; ++j) {
                    gW1[static_cast<size_t>(i) * MLP_H1 + j] += xi * dh1[j];
                }
            }
        }

        double b1c = 1.0 - std::pow(0.9, ep);
        double b2c = 1.0 - std::pow(0.999, ep);
        adamUpdate(net.W1, gW1, mW1, vW1, b1c, b2c, true);
        adamUpdate(net.b1, gb1, mb1, vb1, b1c, b2c, false);
        adamUpdate(net.W2, gW2, mW2, vW2, b1c, b2c, true);
        adamUpdate(net.b2, gb2, mb2, vb2, b1c, b2c, false);
        adamUpdate(net.W3, gW3, mW3, vW3, b1c, b2c, true);
        adamUpdate(net.b3, gb3, mb3, vb3, b1c, b2c, false);
    }

    std::vector<VecD> preds(w.x_test.size());
    for (size_t i = 0; i < w.x_test.size(); ++i) preds[i] = net.forward(w.x_test[i]);
    return preds;
}

struct StatSummary {
    double mean = 0.0;
    double std = 0.0;
};

StatSummary summarize(const std::vector<double>& vals) {
    StatSummary s;
    if (vals.empty()) return s;
    double sum = 0.0;
    for (double v : vals) sum += v;
    s.mean = sum / vals.size();
    double sq = 0.0;
    for (double v : vals) {
        double d = v - s.mean;
        sq += d * d;
    }
    s.std = std::sqrt(sq / vals.size());
    return s;
}

struct ArmMetrics {
    std::vector<double> s1_ops, s2_ops, s3_ops;
    std::vector<double> d2_axis_cos, d3_axis_cos;
    std::vector<double> d3_pred_cos, full_trans_cos;
    std::vector<double> cross_comm_top1_acc;
    double wall_ms = 0.0;
};

double bestAxisCos(const VecD& target, const std::vector<FactoredOp>& ops) {
    double best = 0.0;
    for (const auto& op : ops) {
        best = std::max(best, std::abs(dotD(target, op.u)));
    }
    return best;
}

std::string jsonStat(const StatSummary& s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"mean\": " << s.mean << ", \"std\": " << s.std << "}";
    return oss.str();
}

void printArm(const std::string& name, const ArmMetrics& m, bool show_comm = false) {
    auto s1 = summarize(m.s1_ops);
    auto s2 = summarize(m.s2_ops);
    auto s3 = summarize(m.s3_ops);
    auto d2a = summarize(m.d2_axis_cos);
    auto d3a = summarize(m.d3_axis_cos);
    auto d3p = summarize(m.d3_pred_cos);
    auto ft = summarize(m.full_trans_cos);
    std::cout << std::fixed << std::setprecision(4)
              << "  " << std::left << std::setw(20) << name
              << " Ops=" << s1.mean << "/" << s2.mean << "/" << s3.mean
              << " D2Axis=" << d2a.mean << "±" << d2a.std
              << " D3Axis=" << d3a.mean << "±" << d3a.std
              << " D3Pred=" << d3p.mean << "±" << d3p.std
              << " Full=" << ft.mean << "±" << ft.std;
    if (show_comm && !m.cross_comm_top1_acc.empty()) {
        auto cc = summarize(m.cross_comm_top1_acc);
        std::cout << " CommTop1=" << cc.mean;
    }
    std::cout << " (" << std::setprecision(1) << m.wall_ms << " ms)\n";
}

} // namespace

int main() {
    auto t0_all = std::chrono::steady_clock::now();

    std::cout << "=== Campaign 09 Wave 5B: Recursive Developmental Ladder (I81) ===\n";
    std::cout << "D=" << D << ", n_seeds=" << NUM_SEEDS
              << ", N_obs=" << N_OBS << ", N_test=" << N_TEST
              << ", <v2,u1>=" << ALIGN_V2_U1
              << ", alphas=(" << ALPHA_1 << "," << ALPHA_2 << "," << ALPHA_3 << ")"
              << ", betas=(" << BETA_2 << "," << BETA_3 << ")"
              << ", noise=" << NOISE_STD << "\n\n";

    ArmMetrics m_rec, m_d2only, m_sham, m_mlp;
    std::vector<double> d2world_s1, d2world_s2, d2world_s3;
    std::vector<double> null_s1, null_s2, null_s3;

    double wall_rec = 0.0, wall_d2 = 0.0, wall_sham = 0.0, wall_mlp = 0.0;

    for (int s = 0; s < NUM_SEEDS; ++s) {
        const uint64_t world_seed = 0xC0905B00ULL + static_cast<uint64_t>(s) * 9973ULL;
        World w = generateWorld(world_seed, WorldType::DEPTH3_FULL);

        // 1. RECURSIVE_PHI_I81
        {
            auto t0 = std::chrono::steady_clock::now();
            std::mt19937_64 rng(world_seed ^ 0x1111ULL);
            RecursivePhiModel model = fitRecursivePhi(w.x_train, w.d_train, true, false, rng);
            std::vector<VecD> pred_full(N_TEST), pred_d3(N_TEST);
            for (int i = 0; i < N_TEST; ++i) {
                pred_full[i] = predictRecursiveFull(model, w.x_test[i]);
                pred_d3[i] = predictRecursiveS3(model, w.x_test[i]);
            }
            wall_rec += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();

            m_rec.s1_ops.push_back(static_cast<double>(model.s1_ops.size()));
            m_rec.s2_ops.push_back(static_cast<double>(model.s2_ops.size()));
            m_rec.s3_ops.push_back(static_cast<double>(model.s3_ops.size()));
            m_rec.d2_axis_cos.push_back(bestAxisCos(w.u_d2, model.s2_ops));
            m_rec.d3_axis_cos.push_back(bestAxisCos(w.u_d3, model.s3_ops));
            m_rec.d3_pred_cos.push_back(flatCos(pred_d3, w.d3_test));
            m_rec.full_trans_cos.push_back(flatCos(pred_full, w.d_test));

            // Check whether cross-level commutator J^(1->2) identifies true T_1
            double hit = 0.0;
            if (model.comm_top1_idx >= 0 && model.comm_top1_idx < static_cast<int>(model.s1_ops.size())) {
                const VecD& top_u = model.s1_ops[model.comm_top1_idx].u;
                double c1 = std::abs(dotD(top_u, w.u1));
                double c2 = std::abs(dotD(top_u, w.u2));
                double c3 = std::abs(dotD(top_u, w.u3));
                if (c1 > c2 && c1 > c3 && c1 > 0.7) hit = 1.0;
            }
            m_rec.cross_comm_top1_acc.push_back(hit);
        }

        // 2. DEPTH2_ONLY
        {
            auto t0 = std::chrono::steady_clock::now();
            std::mt19937_64 rng(world_seed ^ 0x2222ULL);
            RecursivePhiModel model = fitRecursivePhi(w.x_train, w.d_train, false, false, rng);
            std::vector<VecD> pred_full(N_TEST);
            for (int i = 0; i < N_TEST; ++i) {
                pred_full[i] = predictRecursiveFull(model, w.x_test[i]);
            }
            wall_d2 += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0).count();

            m_d2only.s1_ops.push_back(static_cast<double>(model.s1_ops.size()));
            m_d2only.s2_ops.push_back(static_cast<double>(model.s2_ops.size()));
            m_d2only.s3_ops.push_back(0.0);
            m_d2only.d2_axis_cos.push_back(bestAxisCos(w.u_d2, model.s2_ops));
            m_d2only.d3_axis_cos.push_back(0.0);
            m_d2only.d3_pred_cos.push_back(0.0);
            m_d2only.full_trans_cos.push_back(flatCos(pred_full, w.d_test));
        }

        // 3. SHAM_PHI_DEPTH3
        {
            auto t0 = std::chrono::steady_clock::now();
            std::mt19937_64 rng(world_seed ^ 0x3333ULL);
            RecursivePhiModel model = fitRecursivePhi(w.x_train, w.d_train, true, true, rng);
            std::vector<VecD> pred_full(N_TEST), pred_d3(N_TEST);
            for (int i = 0; i < N_TEST; ++i) {
                pred_full[i] = predictRecursiveFull(model, w.x_test[i]);
                pred_d3[i] = predictRecursiveS3(model, w.x_test[i]);
            }
            wall_sham += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();

            m_sham.s1_ops.push_back(static_cast<double>(model.s1_ops.size()));
            m_sham.s2_ops.push_back(static_cast<double>(model.s2_ops.size()));
            m_sham.s3_ops.push_back(static_cast<double>(model.s3_ops.size()));
            m_sham.d2_axis_cos.push_back(bestAxisCos(w.u_d2, model.s2_ops));
            m_sham.d3_axis_cos.push_back(bestAxisCos(w.u_d3, model.s3_ops));
            m_sham.d3_pred_cos.push_back(flatCos(pred_d3, w.d3_test));
            m_sham.full_trans_cos.push_back(flatCos(pred_full, w.d_test));
        }

        // 4. ONLINE_MLP_3LAYER
        {
            auto t0 = std::chrono::steady_clock::now();
            std::mt19937_64 rng(world_seed ^ 0x4444ULL);
            std::vector<VecD> preds = trainAndEvalMLP3(w, rng);
            wall_mlp += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();

            m_mlp.s1_ops.push_back(0.0);
            m_mlp.s2_ops.push_back(0.0);
            m_mlp.s3_ops.push_back(0.0);
            m_mlp.d2_axis_cos.push_back(0.0);
            m_mlp.d3_axis_cos.push_back(0.0);
            m_mlp.d3_pred_cos.push_back(flatCos(preds, w.d3_test));
            m_mlp.full_trans_cos.push_back(flatCos(preds, w.d_test));
        }

        // 5. Control 1: DEPTH2_ONLY_WORLD (beta_3 = 0)
        {
            World w2 = generateWorld(world_seed ^ 0x5555ULL, WorldType::DEPTH2_ONLY);
            std::mt19937_64 rng(world_seed ^ 0x5555ULL);
            RecursivePhiModel model = fitRecursivePhi(w2.x_train, w2.d_train, true, false, rng);
            d2world_s1.push_back(static_cast<double>(model.s1_ops.size()));
            d2world_s2.push_back(static_cast<double>(model.s2_ops.size()));
            d2world_s3.push_back(static_cast<double>(model.s3_ops.size()));
        }

        // 6. Control 2: NULL_ISOTROPIC
        {
            World wn = generateWorld(world_seed ^ 0x6666ULL, WorldType::NULL_ISOTROPIC);
            std::mt19937_64 rng(world_seed ^ 0x6666ULL);
            RecursivePhiModel model = fitRecursivePhi(wn.x_train, wn.d_train, true, false, rng);
            null_s1.push_back(static_cast<double>(model.s1_ops.size()));
            null_s2.push_back(static_cast<double>(model.s2_ops.size()));
            null_s3.push_back(static_cast<double>(model.s3_ops.size()));
        }
    }

    m_rec.wall_ms = wall_rec;
    m_d2only.wall_ms = wall_d2;
    m_sham.wall_ms = wall_sham;
    m_mlp.wall_ms = wall_mlp;

    printArm("RECURSIVE_PHI_I81", m_rec, true);
    printArm("DEPTH2_ONLY", m_d2only, false);
    printArm("SHAM_PHI_DEPTH3", m_sham, false);
    printArm("ONLINE_MLP_3LAYER", m_mlp, false);

    auto c_d2w_s1 = summarize(d2world_s1);
    auto c_d2w_s2 = summarize(d2world_s2);
    auto c_d2w_s3 = summarize(d2world_s3);
    auto c_null_s1 = summarize(null_s1);
    auto c_null_s2 = summarize(null_s2);
    auto c_null_s3 = summarize(null_s3);

    double total_wall_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0_all).count();

    std::cout << "\nControls (n=" << NUM_SEEDS << "):\n"
              << std::fixed << std::setprecision(4)
              << "  DEPTH2_ONLY_WORLD    Ops=" << c_d2w_s1.mean << " / " << c_d2w_s2.mean
              << " / SpurS3=" << c_d2w_s3.mean << "\n"
              << "  NULL_ISOTROPIC       SpurS1=" << c_null_s1.mean
              << " / SpurS2=" << c_null_s2.mean
              << " / SpurS3=" << c_null_s3.mean << "\n"
              << "\nTotal wall time: " << std::setprecision(2) << total_wall_ms << " ms\n";

    // Write compact JSON evidence
    std::filesystem::create_directories("docs/campaign09_evidence");
    const std::string out_path = "docs/campaign09_evidence/wave5b_recursive_depth3.json";
    std::ofstream ofs(out_path);
    auto writeArmJson = [&](const std::string& name, const ArmMetrics& m, bool is_last, bool has_comm) {
        ofs << "    \"" << name << "\": {\n"
            << "      \"S1_Ops\": " << jsonStat(summarize(m.s1_ops)) << ",\n"
            << "      \"S2_Ops\": " << jsonStat(summarize(m.s2_ops)) << ",\n"
            << "      \"S3_Ops\": " << jsonStat(summarize(m.s3_ops)) << ",\n"
            << "      \"D2_AxisCos\": " << jsonStat(summarize(m.d2_axis_cos)) << ",\n"
            << "      \"D3_AxisCos\": " << jsonStat(summarize(m.d3_axis_cos)) << ",\n"
            << "      \"D3_PredCos\": " << jsonStat(summarize(m.d3_pred_cos)) << ",\n"
            << "      \"FullTransCos\": " << jsonStat(summarize(m.full_trans_cos)) << ",\n";
        if (has_comm) {
            ofs << "      \"CrossComm_Top1Acc\": " << jsonStat(summarize(m.cross_comm_top1_acc)) << ",\n";
        }
        ofs << std::fixed << std::setprecision(2)
            << "      \"wall_ms\": " << m.wall_ms << "\n"
            << "    }" << (is_last ? "\n" : ",\n");
    };

    ofs << "{\n"
        << "  \"experiment\": \"c09_wave5b_recursive_depth3\",\n"
        << "  \"D\": " << D << ",\n"
        << "  \"n_seeds\": " << NUM_SEEDS << ",\n"
        << "  \"N_obs\": " << N_OBS << ",\n"
        << "  \"N_test\": " << N_TEST << ",\n"
        << "  \"align_v2_u1\": " << ALIGN_V2_U1 << ",\n"
        << "  \"alphas\": [" << ALPHA_1 << ", " << ALPHA_2 << ", " << ALPHA_3 << "],\n"
        << "  \"betas\": [" << BETA_2 << ", " << BETA_3 << "],\n"
        << "  \"noise_std\": " << NOISE_STD << ",\n"
        << "  \"comm_gamma\": " << COMM_GAMMA << ",\n"
        << "  \"ginibre_mult\": [" << GINIBRE_MULT_S1 << ", " << GINIBRE_MULT_S2 << ", " << GINIBRE_MULT_S3 << "],\n"
        << "  \"oof_z_thresh\": [" << OOF_Z_THRESH_S1 << ", " << OOF_Z_THRESH_S2 << ", " << OOF_Z_THRESH_S3 << "],\n"
        << "  \"mlp_config\": {\"layers\": 3, \"hidden\": [" << MLP_H1 << ", " << MLP_H2 << "], \"epochs\": " << MLP_EPOCHS
        << ", \"lr\": " << MLP_LR << ", \"weight_decay\": " << MLP_WD << ", \"optimizer\": \"adam\"},\n"
        << "  \"arms\": {\n";
    writeArmJson("RECURSIVE_PHI_I81", m_rec, false, true);
    writeArmJson("DEPTH2_ONLY", m_d2only, false, false);
    writeArmJson("SHAM_PHI_DEPTH3", m_sham, false, false);
    writeArmJson("ONLINE_MLP_3LAYER", m_mlp, true, false);
    ofs << "  },\n"
        << "  \"controls\": {\n"
        << "    \"Depth2World_S1\": " << jsonStat(c_d2w_s1) << ",\n"
        << "    \"Depth2World_S2\": " << jsonStat(c_d2w_s2) << ",\n"
        << "    \"Depth2World_SpurS3\": " << jsonStat(c_d2w_s3) << ",\n"
        << "    \"Null_SpurS1\": " << jsonStat(c_null_s1) << ",\n"
        << "    \"Null_SpurS2\": " << jsonStat(c_null_s2) << ",\n"
        << "    \"Null_SpurS3\": " << jsonStat(c_null_s3) << "\n"
        << "  },\n"
        << std::fixed << std::setprecision(2)
        << "  \"total_wall_ms\": " << total_wall_ms << "\n"
        << "}\n";
    ofs.close();
    std::cout << "Wrote " << out_path << "\n";
    return 0;
}
