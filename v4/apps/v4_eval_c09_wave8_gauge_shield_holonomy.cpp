// Campaign 09 Wave 8 — Recursive Gauge-Shielded Covariant Tower & Multi-Era Holonomy Lab (I82)
//
// Scientific Question (I82):
//   "When a recursive 3-level hierarchy (Phi^(1) -> Phi^(2) -> Phi^(3)) undergoes
//    repeated internal coordinate reorganizations across 4 eras with ZERO Era-1
//    raw replay, does covariant transport of Level-2 alone gauge-shield Level-3?
//    When Level-2 itself rotates, does recursive transport via R^(2)+ preserve
//    the degree-4 law? And does self-monitored cumulative transport loss tau_cum
//    predict true ground-truth retention and closed-loop holonomy curvature?"
//
// World (O(64)-rotated, D=64, n=32 paired seeds, ZERO Era-1 replay after Era 1):
//   Level 1 (linear/bilinear, orthonormal (u_m, v_m)):
//     Load-bearing: v1, v2, v3  |  Era-1 distractor: v_idle  |  Era-4 novel: v_new
//   Level 2 (quadratic conjunctive, zero linear correlation):
//     Q^(2)_1(x) = b21 * u^(2)_1 * (<v1, x> * <v2, x>)
//     Q^(2)_2(x) = b22 * u^(2)_2 * (<v2, x> * <v3, x>)
//   Level 3 (recursive degree-4 compositional law on Level-2 outputs):
//     Q^(3)(x)   = b3  * u^(3)   * ( (<v1,x>*<v2,x>) * (<v2,x>*<v3,x>) )
//                = b3  * u^(3)   * ( <v1,x> * <v2,x>^2 * <v3,x> )
//
// 4-Era Lifelong Reorganization (ZERO Era-1 raw replay after Era 1):
//   Era 1: Discover Phi^(1), Phi^(2), Phi^(3) from silence (M_cap = 4 slots).
//   Era 2: Level-1 rotates +35 deg in (v1, v2). Transport Q^(2) via R^(1)+ ONLY;
//          do NOT touch Q^(3). Tests GAUGE SHIELDING (D3_Retain_E2).
//   Era 3: Level-1 rotates another +35 deg (70 deg cumulative) AND Level-2's own
//          basis rotates +35 deg (re-discovered from Era-3 data with unequal gains).
//          Transport Q^(2) via R^(1)+ AND transport Q^(3) via R^(2)+.
//   Era 4: Level-1 rotates another +35 deg (105 deg cumulative) AND novel v_new
//          arrives under finite capacity M_cap=4, forcing eviction of 1 of 5 ops.
//          Load-bearing eviction (via transport loss tau^(1)) recycles v_idle,
//          admits v_new, and preserves the Level-2/3 tower.
//
// Closed-Loop Holonomy & Self-Monitored Curvature:
//   Loop: +35 deg, +35 deg, -35 deg, -35 deg returning to exact Era-1 frame.
//   (a) Invertible regime (M_cap = 4 >= rank): Hol_Loop_Invertible ~ 0.
//   (b) Lossy regime (1 load-bearing dim projected out mid-loop): non-zero curvature.
//   Self-monitored sweep across 7 regimes (invertible, idle_drop, proj_30/45/60deg,
//   drop_1d, drop_2d) computes tau_cum = 1 - prod_t (1 - tau_t) strictly from internal
//   R^+ residuals and measures Pearson r with ground-truth Era-1 D2/D3 retention.
//
// Arms (all zero Era-1 replay, n=32 seeds):
//   1. GAUGE_SHIELD_I82    : Recursive covariant transport (R^(1)+, R^(2)+) + load-bearing eviction
//   2. L2_ONLY_NO_L3_XPORT : Transports Q^(2) via R^(1)+ & load-bearing eviction, skips R^(2)+ on Q^(3)
//   3. NO_TRANSPORT_NAIVE  : Updates basis with no transport + bottom-up singular-value eviction
//   4. FREEZE_AND_APPEND   : Freezes Era-1 basis (capacity M_cap=4 full -> Era-4 ossification)
//   5. 3LAYER_MLP_EWC      : 3-layer tanh MLP (64->64->64->64, Adam) + online diagonal Fisher EWC
//
// Null Controls (n=32 seeds):
//   - DEPTH2_ONLY_WORLD : b3 = 0 -> verify SpurS3 == 0.000
//   - PURE_NULL         : isotropic Gaussian noise -> verify SpurS1 == SpurS2 == SpurS3 == 0.000
//
// Build (CPU, OpenMP, zero CUDA/libz):
//   g++ -O3 -std=c++17 -fopenmp v4/apps/v4_eval_c09_wave8_gauge_shield_holonomy.cpp \
//     -o /tmp/v4_eval_c09_wave8_gauge_shield_holonomy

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
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int D = 64;
constexpr int NUM_SEEDS = 32;
constexpr int N_ERA1 = 360;
constexpr int N_ERA2 = 320;
constexpr int N_ERA3 = 320;
constexpr int N_ERA4 = 320;
constexpr int N_LOOP = 320;
constexpr int N_TEST = 240;

constexpr int M_CAP = 4;
constexpr int MAX_STAGE1_OPS = 6;
constexpr int MAX_STAGE2_OPS = 4;
constexpr int MAX_STAGE3_OPS = 2;

constexpr double PI = 3.14159265358979323846;
constexpr double THETA1_DEG = 35.0;
constexpr double THETA2_DEG = 35.0;
constexpr double THETA1_RAD = THETA1_DEG * PI / 180.0;
constexpr double THETA2_RAD = THETA2_DEG * PI / 180.0;

// Signal amplitudes across 4 eras
constexpr double E1_A1 = 0.90, E1_A2 = 0.90, E1_A3 = 0.90, E1_AIDLE = 1.15;
constexpr double E1_B21 = 1.15, E1_B22 = 0.90;
constexpr double E1_B3 = 1.15;

constexpr double E2_A1 = 1.00, E2_A2 = 0.86, E2_A3 = 0.74, E2_AIDLE = 1.12;
constexpr double E3_A1 = 1.00, E3_A2 = 0.86, E3_A3 = 0.74, E3_AIDLE = 1.12;
constexpr double E3_B21 = 1.20, E3_B22 = 0.85;

// Era 4: novel operator arrives with stronger amplitude than load-bearing modes
constexpr double E4_A1 = 0.76, E4_A2 = 0.70, E4_A3 = 0.64, E4_AIDLE = 1.00, E4_ANEW = 1.25;

constexpr double NOISE_STD = 0.14;
constexpr double TRANSPORT_LAM = 1e-3;
constexpr double RIDGE_LAM_QUAD = 1e-2;

// Statistical gating (exact rectangular Ginibre/MP edge + held-out cross-cov alignment z)
constexpr double GINIBRE_MULT_S1 = 1.28;
constexpr double GINIBRE_MULT_S2 = 1.45;
constexpr double GINIBRE_MULT_S3 = 1.45;
constexpr double OOF_Z_THRESH_S1 = 3.5;
constexpr double OOF_Z_THRESH_S2 = 5.0;
constexpr double OOF_Z_THRESH_S3 = 4.5;

// 3-layer tanh MLP + online diagonal Fisher EWC baseline
constexpr int MLP_H1 = 64;
constexpr int MLP_H2 = 64;
constexpr int MLP_EPOCHS = 140;
constexpr double MLP_LR = 0.004;
constexpr double MLP_WD = 0.001;
constexpr double EWC_LAMBDA = 40.0;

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
    while (static_cast<int>(basis.size()) < count) {
        VecD w = randGaussD(rng, 1.0);
        for (int pass = 0; pass < 2; ++pass) {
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

Mat matMul(const Mat& A, const Mat& B) {
    Mat C(A.rows, B.cols, 0.0);
    for (int i = 0; i < A.rows; ++i) {
        for (int k = 0; k < A.cols; ++k) {
            double aik = A(i, k);
            for (int j = 0; j < B.cols; ++j) {
                C(i, j) += aik * B(k, j);
            }
        }
    }
    return C;
}

Mat matT(const Mat& A) {
    Mat T(A.cols, A.rows, 0.0);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < A.cols; ++j)
            T(j, i) = A(i, j);
    return T;
}

Mat matSub(const Mat& A, const Mat& B) {
    Mat C(A.rows, A.cols, 0.0);
    for (size_t i = 0; i < A.data.size(); ++i) C.data[i] = A.data[i] - B.data[i];
    return C;
}

double frobNormSq(const Mat& A) {
    double s = 0.0;
    for (double v : A.data) s += v * v;
    return s;
}

double frobNorm(const Mat& A) {
    return std::sqrt(std::max(0.0, frobNormSq(A)));
}

double frobInner(const Mat& A, const Mat& B) {
    double s = 0.0;
    for (size_t i = 0; i < A.data.size(); ++i) s += A.data[i] * B.data[i];
    return s;
}

double matTrace(const Mat& A) {
    double s = 0.0;
    int n = std::min(A.rows, A.cols);
    for (int i = 0; i < n; ++i) s += A(i, i);
    return s;
}

void symmetrizeInPlace(Mat& A) {
    const int n = A.rows;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double avg = 0.5 * (A(i, j) + A(j, i));
            A(i, j) = avg;
            A(j, i) = avg;
        }
    }
}

Mat removeTrace(const Mat& Q) {
    Mat out = Q;
    int n = Q.rows;
    if (n <= 0) return out;
    double mean_diag = matTrace(Q) / static_cast<double>(n);
    for (int i = 0; i < n; ++i) out(i, i) -= mean_diag;
    return out;
}

Mat scaleMat(const Mat& Q, double s) {
    Mat out = Q;
    for (double& v : out.data) v *= s;
    return out;
}

Mat normalizeFrobUnitVar(const Mat& Q) {
    // Trace-free symmetric matrix normalized so Var(x^T Q x) = 2 ||Q||_F^2 = 1 for x ~ N(0, I).
    Mat Qt = removeTrace(Q);
    symmetrizeInPlace(Qt);
    double n = frobNorm(Qt);
    if (n < 1e-12) return Qt;
    return scaleMat(Qt, 1.0 / (std::sqrt(2.0) * n));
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

Mat invertSmall(const Mat& A) {
    const int n = A.rows;
    Mat I(n, n, 0.0);
    for (int i = 0; i < n; ++i) I(i, i) = 1.0;
    return solveLinear(A, I);
}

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
                double app = A(p, p), aqq = A(q, q);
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
                    double akp = A(k, p), akq = A(k, q);
                    A(k, p) = c * akp - s * akq; A(p, k) = A(k, p);
                    A(k, q) = s * akp + c * akq; A(q, k) = A(k, q);
                }
                for (int k = 0; k < n; ++k) {
                    double vkp = evecs(k, p), vkq = evecs(k, q);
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
    const int R = M.rows, C = M.cols;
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
                G(i, j) = s; G(j, i) = s;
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
                G(i, j) = s; G(j, i) = s;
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

// ============================================================================
// Covariant transport helpers
// ============================================================================

Mat dampedPseudoInv(const Mat& R, double lam) {
    // R is M_new x M_old -> R^+ is M_old x M_new
    const int M_old = R.cols;
    Mat Rt = matT(R);
    Mat RtR = matMul(Rt, R);
    for (int i = 0; i < M_old; ++i) RtR(i, i) += lam;
    Mat inv = invertSmall(RtR);
    return matMul(inv, Rt);
}

Mat transportQuadWithRplus(const Mat& Q_old, const Mat& Rplus) {
    Mat Q_new = matMul(matMul(matT(Rplus), Q_old), Rplus);
    symmetrizeInPlace(Q_new);
    return Q_new;
}

// Exact closed-form Gaussian cosine discrepancy tau in [0, 1] for a list of quadratic forms.
// Uses E[(x^T A x)(x^T B x)] = 2 <A, B>_F for x ~ N(0, I), so it detects BOTH:
//   (a) rank-drop projection loss (||R^T Q_new R|| < ||Q_old||), AND
//   (b) non-isometric metric/noise amplification (||Q_new|| > ||Q_old|| when sigma_min(R) < 1).
double transportLossList(const Mat& R, const std::vector<Mat>& Q_old, const std::vector<Mat>& Q_new) {
    double num = 0.0, n_old = 0.0, n_new = 0.0;
    Mat Rt = matT(R);
    for (size_t k = 0; k < Q_old.size(); ++k) {
        Mat Qb = matMul(matMul(Rt, Q_new[k]), R);
        num += frobInner(Q_old[k], Qb);
        n_old += frobNormSq(Q_old[k]);
        n_new += frobNormSq(Q_new[k]);
    }
    double den = std::sqrt(std::max(0.0, n_old)) * std::sqrt(std::max(0.0, n_new));
    if (den < 1e-14) return 1.0;
    double rho = std::min(1.0, std::max(0.0, num / den));
    return 1.0 - rho;
}

// Relative direction drift in [0, sqrt(2)] (invariant to isotropic finite-sample R^+ norm inflation)
double relativeDirDriftList(const std::vector<Mat>& Q_a, const std::vector<Mat>& Q_b) {
    double acc = 0.0;
    int cnt = 0;
    for (size_t k = 0; k < Q_a.size() && k < Q_b.size(); ++k) {
        double na = frobNorm(Q_a[k]);
        double nb = frobNorm(Q_b[k]);
        if (na < 1e-12) continue;
        Mat Qa = scaleMat(Q_a[k], 1.0 / na);
        Mat Qb = (nb > 1e-12) ? scaleMat(Q_b[k], 1.0 / nb) : Mat(Q_a[k].rows, Q_a[k].cols, 0.0);
        acc += frobNormSq(matSub(Qa, Qb));
        ++cnt;
    }
    return (cnt > 0) ? std::sqrt(acc / cnt) : 0.0;
}

// Mean Frobenius norm ratio ||Q_end||_F / ||Q_0||_F (diagnoses raw iterated R^+ scale inflation)
double meanNormRatioList(const std::vector<Mat>& Q_a, const std::vector<Mat>& Q_b) {
    double acc = 0.0;
    int cnt = 0;
    for (size_t k = 0; k < Q_a.size() && k < Q_b.size(); ++k) {
        double na = frobNorm(Q_a[k]);
        if (na < 1e-12) continue;
        acc += frobNorm(Q_b[k]) / na;
        ++cnt;
    }
    return (cnt > 0) ? (acc / cnt) : 1.0;
}

Mat computeR_fromBasis(const Mat& V_old, const Mat& V_new) {
    return matMul(matT(V_new), V_old); // M_new x M_old
}

// Level-2 transition matrix R^(2) from Frobenius inner products of trace-free unit-var Q^(2) forms
// For x ~ N(0, I), E[(x^T A x)(x^T B x)] = 2 <A, B>_F
Mat computeR2_fromQBasis(const std::vector<Mat>& Q_old_norm, const std::vector<Mat>& Q_new_norm) {
    const int M_old = static_cast<int>(Q_old_norm.size());
    const int M_new = static_cast<int>(Q_new_norm.size());
    Mat R2(M_new, M_old, 0.0);
    for (int j = 0; j < M_new; ++j) {
        for (int k = 0; k < M_old; ++k) {
            R2(j, k) = 2.0 * frobInner(Q_new_norm[j], Q_old_norm[k]);
        }
    }
    return R2;
}

// 2-pass MGS orthonormalization of a list of symmetric matrices in 2*Frobenius inner product
std::vector<Mat> orthonormalizeQBasis(const std::vector<Mat>& Qs) {
    std::vector<Mat> out;
    out.reserve(Qs.size());
    for (const auto& q_raw : Qs) {
        Mat q = removeTrace(q_raw);
        symmetrizeInPlace(q);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& b : out) {
                double p = 2.0 * frobInner(q, b);
                for (size_t i = 0; i < q.data.size(); ++i) q.data[i] -= p * b.data[i];
            }
        }
        double n = frobNorm(q);
        if (n < 1e-8) continue;
        out.push_back(scaleMat(q, 1.0 / (std::sqrt(2.0) * n)));
    }
    return out;
}

// Evaluate centered quadratic form: phi^T Q phi - Tr(Q)
double evalCenteredQuad(const std::vector<double>& phi, const Mat& Q) {
    const int M = Q.rows;
    double s = 0.0;
    for (int i = 0; i < M; ++i) {
        double pi = phi[i];
        s -= Q(i, i);
        for (int j = 0; j < M; ++j) s += pi * Q(i, j) * phi[j];
    }
    return s;
}

std::vector<double> projectBasis(const VecD& x, const Mat& V) {
    const int M = V.cols;
    std::vector<double> phi(M, 0.0);
    for (int m = 0; m < M; ++m) {
        double s = 0.0;
        for (int d = 0; d < D; ++d) s += V(d, m) * x[d];
        phi[m] = s;
    }
    return phi;
}

std::vector<double> evalQBasis(const std::vector<double>& phi, const std::vector<Mat>& Q_basis) {
    std::vector<double> out(Q_basis.size(), 0.0);
    for (size_t k = 0; k < Q_basis.size(); ++k) {
        out[k] = evalCenteredQuad(phi, Q_basis[k]);
    }
    return out;
}

std::vector<double> matVecMul(const Mat& A, const std::vector<double>& x) {
    std::vector<double> y(A.rows, 0.0);
    for (int i = 0; i < A.rows; ++i) {
        double s = 0.0;
        for (int j = 0; j < A.cols; ++j) s += A(i, j) * x[j];
        y[i] = s;
    }
    return y;
}

void symVecToMat(const std::vector<double>& c, int M, Mat& Q) {
    Q = Mat(M, M, 0.0);
    int idx = 0;
    for (int a = 0; a < M; ++a) {
        for (int b = a; b < M; ++b) {
            if (a == b) {
                Q(a, a) = c[idx];
            } else {
                Q(a, b) = 0.5 * c[idx];
                Q(b, a) = 0.5 * c[idx];
            }
            ++idx;
        }
    }
}

std::vector<double> centeredPairwise(const std::vector<double>& phi) {
    const int M = static_cast<int>(phi.size());
    std::vector<double> p;
    p.reserve(M * (M + 1) / 2);
    for (int a = 0; a < M; ++a) {
        for (int b = a; b < M; ++b) {
            double v = phi[a] * phi[b];
            if (a == b) v -= 1.0;
            p.push_back(v);
        }
    }
    return p;
}

// ============================================================================
// Exact Ginibre/MP gated + split-half OOF cross-fitted discovery
// ============================================================================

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

// RMS-normalized cross-covariance C = (1/N) sum_i (t_i / rms_t) * (f_i / rms_f)^T.
// Unlike per-sample unit-normalization, RMS normalization avoids sign-skew bias on
// skewed higher-order polynomials such as chi^2_1 terms p1*(p2^2 - 1)*p3 while
// preserving the exact rectangular Ginibre/Marchenko-Pastur spectral edge.
Mat crossCovRMS(const std::vector<VecD>& targets,
                const std::vector<std::vector<double>>& feats,
                int start_idx, int end_idx) {
    const int F = static_cast<int>(feats[0].size());
    Mat C(D, F, 0.0);
    const int cnt = end_idx - start_idx;
    if (cnt <= 0) return C;
    double st2 = 0.0, sf2 = 0.0;
    for (int i = start_idx; i < end_idx; ++i) {
        st2 += dotD(targets[i], targets[i]);
        sf2 += dotVec(feats[i], feats[i]);
    }
    double rms_t = std::sqrt(std::max(1e-24, st2 / cnt));
    double rms_f = std::sqrt(std::max(1e-24, sf2 / cnt));
    double scale = 1.0 / (static_cast<double>(cnt) * rms_t * rms_f);
    for (int i = start_idx; i < end_idx; ++i) {
        for (int r = 0; r < D; ++r) {
            double tr = targets[i][r] * scale;
            for (int c = 0; c < F; ++c) {
                C(r, c) += tr * feats[i][c];
            }
        }
    }
    return C;
}

inline double rectGinibreEdge(int N, int rows_D, int cols_F) {
    return (std::sqrt(static_cast<double>(rows_D)) + std::sqrt(static_cast<double>(cols_F)))
           / std::sqrt(static_cast<double>(N) * rows_D * cols_F);
}

// Exact held-out split-half cross-covariance alignment z-score:
// Tests the Half-A singular pair (uA, wA) against the independent Half-B RMS cross-covariance C_B.
// Under any zero-mean null (even heavy-tailed), uA^T C_B wA has mean 0 and variance ~ 1/(nB * D * F),
// avoiding BOTH per-sample unit-norm skewness bias AND kurtosis variance explosion.
double splitHalfOOFAlignZ(const VecD& uA, const std::vector<double>& wA,
                          const Mat& C_B, int nB) {
    const int F = C_B.cols;
    double proj = 0.0;
    for (int d = 0; d < D; ++d) {
        double row = 0.0;
        for (int f = 0; f < F; ++f) row += C_B(d, f) * wA[f];
        proj += uA[d] * row;
    }
    return proj * std::sqrt(static_cast<double>(nB) * D * F);
}

struct DiscoveredOp {
    VecD u{};
    std::vector<double> w;
    double sigma = 0.0;
};

std::vector<DiscoveredOp> discoverFactoredOps(
    const std::vector<VecD>& targets,
    const std::vector<std::vector<double>>& feats,
    int max_ops, double ginibre_mult, double oof_z_thresh,
    bool use_rms_cov = false) {
    std::vector<DiscoveredOp> ops;
    if (targets.empty() || feats.empty() || feats[0].empty()) return ops;
    const int N = static_cast<int>(targets.size());
    const int half = N / 2;
    const int F = static_cast<int>(feats[0].size());
    const int K = std::min({D, F, max_ops});

    Mat C_full = use_rms_cov ? crossCovRMS(targets, feats, 0, N)
                             : crossCovUnit(targets, feats, 0, N);
    Mat C_halfA = use_rms_cov ? crossCovRMS(targets, feats, 0, half)
                              : crossCovUnit(targets, feats, 0, half);
    Mat C_halfB = use_rms_cov ? crossCovRMS(targets, feats, half, N)
                              : crossCovUnit(targets, feats, half, N);
    SVDResult svd_full = computeSVD(C_full, K);
    SVDResult svd_A = computeSVD(C_halfA, K);

    const double gate = ginibre_mult * rectGinibreEdge(N, D, F);
    for (int k = 0; k < static_cast<int>(svd_full.sigma.size()); ++k) {
        if (svd_full.sigma[k] < gate) continue;
        VecD uA{};
        std::vector<double> wA(F, 0.0);
        for (int d = 0; d < D; ++d) uA[d] = svd_A.U(d, k);
        for (int f = 0; f < F; ++f) wA[f] = svd_A.V(f, k);
        uA = normalizeD(uA);
        normalizeInPlace(wA);
        if (splitHalfOOFAlignZ(uA, wA, C_halfB, N - half) < oof_z_thresh) continue;

        DiscoveredOp op;
        op.w.assign(F, 0.0);
        for (int d = 0; d < D; ++d) op.u[d] = svd_full.U(d, k);
        for (int f = 0; f < F; ++f) op.w[f] = svd_full.V(f, k);
        op.u = normalizeD(op.u);
        normalizeInPlace(op.w);
        op.sigma = svd_full.sigma[k];
        ops.push_back(std::move(op));
    }
    return ops;
}

// Compute linear Stage-1 basis V (D x M), sigmas, and linear residuals R_res
struct Stage1Fit {
    Mat V; // D x M
    std::vector<double> sigmas;
    std::vector<VecD> residuals;
};

Stage1Fit fitStage1(const std::vector<VecD>& X, const std::vector<VecD>& Y, int max_ops) {
    const int N = static_cast<int>(X.size());
    std::vector<std::vector<double>> x_feats(N, std::vector<double>(D, 0.0));
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) x_feats[i][d] = X[i][d];

    auto ops = discoverFactoredOps(Y, x_feats, max_ops, GINIBRE_MULT_S1, OOF_Z_THRESH_S1);
    const int M = static_cast<int>(ops.size());
    Stage1Fit fit;
    fit.V = Mat(D, M, 0.0);
    fit.sigmas.resize(M, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < D; ++d) fit.V(d, m) = ops[m].w[d];
        fit.sigmas[m] = ops[m].sigma;
    }
    // 2-pass MGS orthonormalization of columns of V
    for (int m = 0; m < M; ++m) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < m; ++j) {
                double p = 0.0;
                for (int d = 0; d < D; ++d) p += fit.V(d, m) * fit.V(d, j);
                for (int d = 0; d < D; ++d) fit.V(d, m) -= p * fit.V(d, j);
            }
        }
        double n = 0.0;
        for (int d = 0; d < D; ++d) n += fit.V(d, m) * fit.V(d, m);
        n = std::sqrt(std::max(1e-24, n));
        for (int d = 0; d < D; ++d) fit.V(d, m) /= n;
    }

    // Regress Y onto phi = V^T x to obtain clean residual r1
    fit.residuals = Y;
    if (M > 0) {
        double invN = 1.0 / static_cast<double>(N);
        Mat G(M, M, 0.0);
        Mat YP(D, M, 0.0);
        for (int i = 0; i < N; ++i) {
            auto phi = projectBasis(X[i], fit.V);
            for (int m1 = 0; m1 < M; ++m1) {
                for (int m2 = m1; m2 < M; ++m2) G(m1, m2) += phi[m1] * phi[m2];
                for (int d = 0; d < D; ++d) YP(d, m1) += Y[i][d] * phi[m1];
            }
        }
        for (int m1 = 0; m1 < M; ++m1) {
            G(m1, m1) = G(m1, m1) * invN + 1e-4;
            for (int m2 = m1 + 1; m2 < M; ++m2) {
                G(m2, m1) = G(m1, m2) * invN;
                G(m1, m2) = G(m2, m1);
            }
            for (int d = 0; d < D; ++d) YP(d, m1) *= invN;
        }
        Mat U_coef = matMul(YP, invertSmall(G)); // D x M
        for (int i = 0; i < N; ++i) {
            auto phi = projectBasis(X[i], fit.V);
            for (int m = 0; m < M; ++m)
                for (int d = 0; d < D; ++d)
                    fit.residuals[i][d] -= U_coef(d, m) * phi[m];
        }
    }
    return fit;
}

// Fit symmetric quadratic matrix Q (M x M) predicting y_i = <u, r_i> from centered pairwise phi_i
Mat fitQuadRidge(const std::vector<std::vector<double>>& Pmat,
                 const std::vector<VecD>& R_res,
                 const VecD& u, int M, double lam) {
    const int N = static_cast<int>(Pmat.size());
    const int P = M * (M + 1) / 2;
    Mat A(P, P, 0.0);
    Mat b(P, 1, 0.0);
    double invN = 1.0 / static_cast<double>(N);
    for (int i = 0; i < N; ++i) {
        double y = dotD(u, R_res[i]);
        const auto& pi = Pmat[i];
        for (int p = 0; p < P; ++p) {
            b(p, 0) += pi[p] * y;
            for (int q = p; q < P; ++q) A(p, q) += pi[p] * pi[q];
        }
    }
    for (int p = 0; p < P; ++p) {
        A(p, p) = A(p, p) * invN + lam;
        b(p, 0) *= invN;
        for (int q = p + 1; q < P; ++q) {
            A(q, p) = A(p, q) * invN;
            A(p, q) = A(q, p);
        }
    }
    Mat sol = solveLinear(A, b);
    std::vector<double> c(P, 0.0);
    for (int p = 0; p < P; ++p) c[p] = sol(p, 0);
    Mat Q;
    symVecToMat(c, M, Q);
    return Q;
}

struct QuadStageFit {
    std::vector<VecD> u_list;
    std::vector<Mat> Q_raw;    // full gain Q predicting u^T r
    std::vector<Mat> Q_norm;   // trace-free unit-variance orthonormal basis for next level
    std::vector<double> sigmas;
    std::vector<VecD> residuals;
};

QuadStageFit fitQuadStage(const std::vector<std::vector<double>>& phis,
                          const std::vector<VecD>& R_res,
                          int max_ops, double ginibre_mult, double oof_z_thresh) {
    QuadStageFit fit;
    if (phis.empty() || phis[0].empty()) {
        fit.residuals = R_res;
        return fit;
    }
    const int N = static_cast<int>(phis.size());
    const int M = static_cast<int>(phis[0].size());
    std::vector<std::vector<double>> Pmat(N);
    for (int i = 0; i < N; ++i) Pmat[i] = centeredPairwise(phis[i]);

    // Standardize pairwise features ONLY for SVD spike detection (equalizes diagonal
    // variance 2/8 vs off-diagonal variance 1/3 for huge Stage-3 SNR boost), while
    // fitting Q via ridge regression on unscaled Pmat so Q stays covariant!
    const int F = static_cast<int>(Pmat[0].size());
    std::vector<double> f_mean(F, 0.0), f_inv_std(F, 1.0);
    for (int i = 0; i < N; ++i)
        for (int f = 0; f < F; ++f) f_mean[f] += Pmat[i][f];
    for (int f = 0; f < F; ++f) f_mean[f] /= N;
    for (int f = 0; f < F; ++f) {
        double v = 0.0;
        for (int i = 0; i < N; ++i) {
            double df = Pmat[i][f] - f_mean[f];
            v += df * df;
        }
        f_inv_std[f] = 1.0 / std::max(1e-6, std::sqrt(v / N));
    }
    std::vector<std::vector<double>> Pstd(N, std::vector<double>(F, 0.0));
    for (int i = 0; i < N; ++i)
        for (int f = 0; f < F; ++f)
            Pstd[i][f] = (Pmat[i][f] - f_mean[f]) * f_inv_std[f];

    auto ops = discoverFactoredOps(R_res, Pstd, max_ops, ginibre_mult, oof_z_thresh, true);
    fit.residuals = R_res;
    for (const auto& op : ops) {
        Mat Q = fitQuadRidge(Pmat, R_res, op.u, M, RIDGE_LAM_QUAD);
        fit.u_list.push_back(op.u);
        fit.Q_raw.push_back(Q);
        fit.sigmas.push_back(op.sigma);
    }
    fit.Q_norm = orthonormalizeQBasis(fit.Q_raw);

    // Subtract Stage predictions from residual
    for (size_t k = 0; k < fit.u_list.size(); ++k) {
        for (int i = 0; i < N; ++i) {
            double qv = evalCenteredQuad(phis[i], fit.Q_raw[k]);
            for (int d = 0; d < D; ++d) fit.residuals[i][d] -= qv * fit.u_list[k][d];
        }
    }
    return fit;
}

// ============================================================================
// 4-Era Causal World & Helpers
// ============================================================================

enum class WorldType { DEPTH3_FULL, DEPTH2_ONLY, NULL_ISOTROPIC };

struct EraData {
    std::vector<VecD> x, d;
};

struct World {
    VecD v1{}, v2{}, v3{}, v_idle{}, v_new{};
    VecD u1{}, u2{}, u3{}, u_idle{}, u_new{};
    VecD u2_1{}, u2_2{}, u3_out{};

    EraData e1, e2, e3, e4;
    std::array<EraData, 4> loop_eras; // +35, +35, -35, -35

    std::vector<VecD> x_test;
    std::vector<VecD> d2_test;
    std::vector<VecD> d3_test;
    std::vector<VecD> d_new_e4_test;
};

inline VecD linComb(double a, const VecD& x, double b, const VecD& y) {
    VecD r{};
    for (int d = 0; d < D; ++d) r[d] = a * x[d] + b * y[d];
    return r;
}

void rotatePair(const VecD& a, const VecD& b, double theta, VecD& a_out, VecD& b_out) {
    double c = std::cos(theta), s = std::sin(theta);
    a_out = linComb(c, a, s, b);
    b_out = linComb(-s, a, c, b);
}

EraData sampleEra(std::mt19937_64& rng, int N, WorldType type,
                  const VecD& va, const VecD& vb, const VecD& vc, const VecD& vidle, const VecD* vnew,
                  const VecD& ua, const VecD& ub, const VecD& uc, const VecD& uidle, const VecD* unew,
                  double aa, double ab, double ac, double aidle, double anew,
                  const VecD& u2a, const VecD& u2b, double b2a, double b2b, double theta_l2,
                  const VecD& v1_phys, const VecD& v2_phys, const VecD& v3_phys,
                  const VecD& u3_out, double b3) {
    EraData ed;
    ed.x.resize(N);
    ed.d.resize(N);
    double c2 = std::cos(theta_l2), s2 = std::sin(theta_l2);
    VecD u2a_rot = linComb(c2, u2a, s2, u2b);
    VecD u2b_rot = linComb(-s2, u2a, c2, u2b);

    for (int i = 0; i < N; ++i) {
        VecD x = randGaussD(rng, 1.0);
        VecD eps = randGaussD(rng, type == WorldType::NULL_ISOTROPIC ? 1.0 : NOISE_STD);
        VecD d = eps;
        if (type != WorldType::NULL_ISOTROPIC) {
            double pa = dotD(va, x);
            double pb = dotD(vb, x);
            double pc = dotD(vc, x);
            double pid = dotD(vidle, x);
            double pnew = vnew ? dotD(*vnew, x) : 0.0;

            double p1p = dotD(v1_phys, x);
            double p2p = dotD(v2_phys, x);
            double p3p = dotD(v3_phys, x);

            double q12 = p1p * p2p;
            double q23 = p2p * p3p;
            double q12r = c2 * q12 + s2 * q23;
            double q23r = -s2 * q12 + c2 * q23;
            // Pure centered degree-4 Hermite component of (p1*p2)*(p2*p3):
            //   p1*(p2^2 - 1)*p3 = q12*q23 - p1*p3
            // Strictly zero correlation with ALL linear & quadratic monomials in R^64,
            // while correlating at rho = sqrt(2/3) = 0.8165 with phi2_1 * phi2_2!
            double d4 = (type == WorldType::DEPTH3_FULL) ? (p1p * (p2p * p2p - 1.0) * p3p) : 0.0;

            for (int k = 0; k < D; ++k) {
                d[k] += aa * pa * ua[k] + ab * pb * ub[k] + ac * pc * uc[k] + aidle * pid * uidle[k];
                if (vnew && unew) d[k] += anew * pnew * (*unew)[k];
                d[k] += b2a * q12r * u2a_rot[k] + b2b * q23r * u2b_rot[k];
                if (type == WorldType::DEPTH3_FULL) d[k] += b3 * d4 * u3_out[k];
            }
        }
        ed.x[i] = x;
        ed.d[i] = d;
    }
    return ed;
}

World generateWorld(uint64_t seed, WorldType type) {
    std::mt19937_64 rng(seed);
    auto b = randOrthonormalBasis(rng, 13);
    World w;
    w.v1 = b[0]; w.v2 = b[1]; w.v3 = b[2]; w.v_idle = b[3]; w.v_new = b[4];
    w.u1 = b[5]; w.u2 = b[6]; w.u3 = b[7]; w.u_idle = b[8]; w.u_new = b[9];
    w.u2_1 = b[10]; w.u2_2 = b[11]; w.u3_out = b[12];

    VecD v1_e2, v2_e2, v1_e3, v2_e3, v1_e4, v2_e4;
    rotatePair(w.v1, w.v2, THETA1_RAD, v1_e2, v2_e2);
    rotatePair(w.v1, w.v2, 2.0 * THETA1_RAD, v1_e3, v2_e3);
    rotatePair(w.v1, w.v2, 3.0 * THETA1_RAD, v1_e4, v2_e4);

    // Era 1
    w.e1 = sampleEra(rng, N_ERA1, type,
                     w.v1, w.v2, w.v3, w.v_idle, nullptr,
                     w.u1, w.u2, w.u3, w.u_idle, nullptr,
                     E1_A1, E1_A2, E1_A3, E1_AIDLE, 0.0,
                     w.u2_1, w.u2_2, E1_B21, E1_B22, 0.0,
                     w.v1, w.v2, w.v3, w.u3_out, E1_B3);
    // Era 2: L1 rotated +35 deg, L2 untouched
    w.e2 = sampleEra(rng, N_ERA2, type,
                     v1_e2, v2_e2, w.v3, w.v_idle, nullptr,
                     w.u1, w.u2, w.u3, w.u_idle, nullptr,
                     E2_A1, E2_A2, E2_A3, E2_AIDLE, 0.0,
                     w.u2_1, w.u2_2, E1_B21, E1_B22, 0.0,
                     w.v1, w.v2, w.v3, w.u3_out, E1_B3);
    // Era 3: L1 rotated +70 deg, L2 rotated +35 deg (distinct gains so SVD uniquely tracks rotated basis)
    w.e3 = sampleEra(rng, N_ERA3, type,
                     v1_e3, v2_e3, w.v3, w.v_idle, nullptr,
                     w.u1, w.u2, w.u3, w.u_idle, nullptr,
                     E3_A1, E3_A2, E3_A3, E3_AIDLE, 0.0,
                     w.u2_1, w.u2_2, E3_B21, E3_B22, THETA2_RAD,
                     w.v1, w.v2, w.v3, w.u3_out, E1_B3);
    // Era 4: L1 rotated +105 deg, L2 remains in Era-3 basis, novel v_new arrives
    w.e4 = sampleEra(rng, N_ERA4, type,
                     v1_e4, v2_e4, w.v3, w.v_idle, &w.v_new,
                     w.u1, w.u2, w.u3, w.u_idle, &w.u_new,
                     E4_A1, E4_A2, E4_A3, E4_AIDLE, E4_ANEW,
                     w.u2_1, w.u2_2, E3_B21, E3_B22, THETA2_RAD,
                     w.v1, w.v2, w.v3, w.u3_out, E1_B3);

    // Closed-loop holonomy eras: +35, +35, -35, -35 (cumulative: 35, 70, 35, 0)
    const double loop_angles[4] = {THETA1_RAD, 2.0 * THETA1_RAD, THETA1_RAD, 0.0};
    for (int t = 0; t < 4; ++t) {
        VecD vl1, vl2;
        rotatePair(w.v1, w.v2, loop_angles[t], vl1, vl2);
        w.loop_eras[t] = sampleEra(rng, N_LOOP, type,
                                   vl1, vl2, w.v3, w.v_idle, nullptr,
                                   w.u1, w.u2, w.u3, w.u_idle, nullptr,
                                   E2_A1, E2_A2, E2_A3, E2_AIDLE, 0.0,
                                   w.u2_1, w.u2_2, E1_B21, E1_B22, 0.0,
                                   w.v1, w.v2, w.v3, w.u3_out, E1_B3);
    }

    // Held-out test split (evaluated strictly against true Era-1 D2, D3, and Era-4 novel operator)
    w.x_test.resize(N_TEST);
    w.d2_test.resize(N_TEST);
    w.d3_test.resize(N_TEST);
    w.d_new_e4_test.resize(N_TEST);
    for (int i = 0; i < N_TEST; ++i) {
        VecD x = randGaussD(rng, 1.0);
        double p1 = dotD(w.v1, x);
        double p2 = dotD(w.v2, x);
        double p3 = dotD(w.v3, x);
        double pnew = dotD(w.v_new, x);
        double q12 = p1 * p2;
        double q23 = p2 * p3;
        double d4 = p1 * (p2 * p2 - 1.0) * p3;
        w.x_test[i] = x;
        for (int k = 0; k < D; ++k) {
            w.d2_test[i][k] = E1_B21 * q12 * w.u2_1[k] + E1_B22 * q23 * w.u2_2[k];
            w.d3_test[i][k] = (type == WorldType::DEPTH3_FULL ? E1_B3 : 0.0) * d4 * w.u3_out[k];
            w.d_new_e4_test[i][k] = E4_ANEW * pnew * w.u_new[k];
        }
    }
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

double subspaceCaptureCos(const VecD& target, const Mat& V) {
    double s2 = 0.0;
    for (int m = 0; m < V.cols; ++m) {
        double p = 0.0;
        for (int d = 0; d < D; ++d) p += target[d] * V(d, m);
        s2 += p * p;
    }
    return std::sqrt(std::min(1.0, std::max(0.0, s2)));
}

double bestAxisCos(const VecD& target, const std::vector<VecD>& list) {
    double best = 0.0;
    for (const auto& u : list) best = std::max(best, std::abs(dotD(target, u)));
    return best;
}

Mat removeColumn(const Mat& V, int drop_col) {
    Mat out(V.rows, V.cols - 1, 0.0);
    int jc = 0;
    for (int j = 0; j < V.cols; ++j) {
        if (j == drop_col) continue;
        for (int r = 0; r < V.rows; ++r) out(r, jc) = V(r, j);
        ++jc;
    }
    return out;
}

Mat selectFirstKCols(const Mat& V, int K) {
    int k = std::min(K, V.cols);
    Mat out(V.rows, k, 0.0);
    for (int j = 0; j < k; ++j)
        for (int r = 0; r < V.rows; ++r) out(r, j) = V(r, j);
    return out;
}

// Compute D2 and D3 predictions on x_test given current Level-1 basis V,
// current Level-2 normalized basis Q2_basis, readout map L2_readout (M2_orig x M2_curr),
// original u2_orig, Q3_curr (M2_curr x M2_curr), and original u3_orig.
std::pair<double, double> evalTowerRetention(
    const World& w,
    const Mat& V_curr,
    const std::vector<Mat>& Q2_raw_in_V,     // used directly when L2 basis is current
    const std::vector<VecD>& u2_orig,
    const std::vector<Mat>& Q2_norm_curr,
    const Mat& L2_pullback,                  // maps phi2_curr -> phi2_orig (size M2_orig x M2_curr)
    const Mat& Q3_curr,
    const std::vector<VecD>& u3_orig,
    bool use_Q2_raw_direct) {
    if (V_curr.cols == 0 || Q2_raw_in_V.empty() && Q2_norm_curr.empty()) return {0.0, 0.0};
    std::vector<VecD> pred2(N_TEST), pred3(N_TEST);
    for (int i = 0; i < N_TEST; ++i) {
        auto phi1 = projectBasis(w.x_test[i], V_curr);
        if (use_Q2_raw_direct) {
            for (size_t k = 0; k < Q2_raw_in_V.size() && k < u2_orig.size(); ++k) {
                double qv = evalCenteredQuad(phi1, Q2_raw_in_V[k]);
                for (int d = 0; d < D; ++d) pred2[i][d] += qv * u2_orig[k][d];
            }
        } else if (!Q2_norm_curr.empty() && L2_pullback.rows > 0) {
            auto phi2_curr = evalQBasis(phi1, Q2_norm_curr);
            auto phi2_orig = matVecMul(L2_pullback, phi2_curr);
            // Predict original D2 outputs from mapped Level-2 coordinates
            for (int k = 0; k < L2_pullback.rows && k < static_cast<int>(u2_orig.size()); ++k) {
                for (int d = 0; d < D; ++d) pred2[i][d] += phi2_orig[k] * u2_orig[k][d];
            }
        }

        if (!u3_orig.empty() && Q3_curr.rows > 0 && !Q2_norm_curr.empty() &&
            Q3_curr.rows == static_cast<int>(Q2_norm_curr.size())) {
            auto phi2_curr = evalQBasis(phi1, Q2_norm_curr);
            double q3v = evalCenteredQuad(phi2_curr, Q3_curr);
            for (int d = 0; d < D; ++d) pred3[i][d] = q3v * u3_orig[0][d];
        }
    }
    return {flatCos(pred2, w.d2_test), flatCos(pred3, w.d3_test)};
}

// Also compute residual of Era-3 given V_e3 (reusing linear regression helper)
std::vector<VecD> computeLinearResidualWithBasis(const EraData& ed, const Mat& V) {
    const int N = static_cast<int>(ed.x.size());
    const int M = V.cols;
    std::vector<VecD> res = ed.d;
    if (M == 0) return res;
    double invN = 1.0 / static_cast<double>(N);
    Mat G(M, M, 0.0);
    Mat YP(D, M, 0.0);
    for (int i = 0; i < N; ++i) {
        auto phi = projectBasis(ed.x[i], V);
        for (int m1 = 0; m1 < M; ++m1) {
            for (int m2 = m1; m2 < M; ++m2) G(m1, m2) += phi[m1] * phi[m2];
            for (int d = 0; d < D; ++d) YP(d, m1) += ed.d[i][d] * phi[m1];
        }
    }
    for (int m1 = 0; m1 < M; ++m1) {
        G(m1, m1) = G(m1, m1) * invN + 1e-4;
        for (int m2 = m1 + 1; m2 < M; ++m2) {
            G(m2, m1) = G(m1, m2) * invN;
            G(m1, m2) = G(m2, m1);
        }
        for (int d = 0; d < D; ++d) YP(d, m1) *= invN;
    }
    Mat U_coef = matMul(YP, invertSmall(G));
    for (int i = 0; i < N; ++i) {
        auto phi = projectBasis(ed.x[i], V);
        for (int m = 0; m < M; ++m)
            for (int d = 0; d < D; ++d)
                res[i][d] -= U_coef(d, m) * phi[m];
    }
    return res;
}

// Re-discover Level-2 basis on a new era's data using basis V
QuadStageFit discoverL2OnEra(const EraData& ed, const Mat& V) {
    auto r1 = computeLinearResidualWithBasis(ed, V);
    std::vector<std::vector<double>> phis(ed.x.size());
    for (size_t i = 0; i < ed.x.size(); ++i) phis[i] = projectBasis(ed.x[i], V);
    return fitQuadStage(phis, r1, MAX_STAGE2_OPS, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
}

// Select which existing slot to evict when capacity M_CAP is exceeded:
// first protect (lock in) the most novel direction (lowest overlap with V_prev),
// then among the remaining slots drop the one minimizing Level-2 transport loss tau^(1).
int chooseEvictLoadBearing(const Mat& V_prev, const Mat& V_cand, const std::vector<Mat>& Q2_prev) {
    if (V_cand.cols <= M_CAP) return -1;
    // Identify novel incoming direction (minimum projection norm onto V_prev)
    int novel_col = 0;
    double min_ov = 1e18;
    for (int m = 0; m < V_cand.cols; ++m) {
        double ov2 = 0.0;
        for (int p = 0; p < V_prev.cols; ++p) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += V_cand(d, m) * V_prev(d, p);
            ov2 += dot * dot;
        }
        if (ov2 < min_ov) {
            min_ov = ov2;
            novel_col = m;
        }
    }
    int best_drop = -1;
    double best_loss = 1e18;
    for (int drop = 0; drop < V_cand.cols; ++drop) {
        if (drop == novel_col) continue;
        Mat V_sub = removeColumn(V_cand, drop);
        Mat R = computeR_fromBasis(V_prev, V_sub);
        Mat Rp = dampedPseudoInv(R, TRANSPORT_LAM);
        std::vector<Mat> Q_new;
        Q_new.reserve(Q2_prev.size());
        for (const auto& q : Q2_prev) Q_new.push_back(transportQuadWithRplus(q, Rp));
        double loss = transportLossList(R, Q2_prev, Q_new);
        if (loss < best_loss) {
            best_loss = loss;
            best_drop = drop;
        }
    }
    return best_drop;
}

int chooseEvictMinSigma(const std::vector<double>& sigmas) {
    int best = 0;
    for (size_t i = 1; i < sigmas.size(); ++i) {
        if (sigmas[i] < sigmas[best]) best = static_cast<int>(i);
    }
    return best;
}

// Check if dropped column in V_cand is the idle distractor
double isIdleDropped(const Mat& V_cand, int drop_col, const VecD& v_idle) {
    if (drop_col < 0 || drop_col >= V_cand.cols) return 0.0;
    int best_idle = 0;
    double best_c = -1.0;
    for (int m = 0; m < V_cand.cols; ++m) {
        double p = 0.0;
        for (int d = 0; d < D; ++d) p += v_idle[d] * V_cand(d, m);
        if (std::abs(p) > best_c) {
            best_c = std::abs(p);
            best_idle = m;
        }
    }
    return (drop_col == best_idle && best_c > 0.6) ? 1.0 : 0.0;
}

// Pad or slice a square matrix Q to match size M x M (for NAIVE_NO_TRANSPORT)
Mat adaptQuadNaive(const Mat& Q, int M) {
    Mat out(M, M, 0.0);
    int k = std::min(M, Q.rows);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j)
            out(i, j) = Q(i, j);
    return out;
}

// ============================================================================
// 3-Layer tanh MLP + Online Diagonal Fisher EWC Baseline
// ============================================================================

struct MLP3 {
    std::vector<double> W1, b1, W2, b2, W3, b3;
    std::vector<double> mW1, vW1, mb1, vb1, mW2, vW2, mb2, vb2, mW3, vW3, mb3, vb3;
    std::vector<double> FW1, Fb1, FW2, Fb2, FW3, Fb3;
    std::vector<double> tW1, tb1, tW2, tb2, tW3, tb3;
    int step_t = 0;

    explicit MLP3(std::mt19937_64& rng) {
        auto init = [&](std::vector<double>& W, int in_d, int out_d) {
            W.resize(static_cast<size_t>(in_d) * out_d);
            std::normal_distribution<double> nd(0.0, std::sqrt(1.0 / in_d));
            for (double& v : W) v = nd(rng);
        };
        init(W1, D, MLP_H1); b1.assign(MLP_H1, 0.0);
        init(W2, MLP_H1, MLP_H2); b2.assign(MLP_H2, 0.0);
        init(W3, MLP_H2, D); b3.assign(D, 0.0);

        auto z = [](const std::vector<double>& v) { return std::vector<double>(v.size(), 0.0); };
        mW1 = z(W1); vW1 = z(W1); mb1 = z(b1); vb1 = z(b1);
        mW2 = z(W2); vW2 = z(W2); mb2 = z(b2); vb2 = z(b2);
        mW3 = z(W3); vW3 = z(W3); mb3 = z(b3); vb3 = z(b3);
        FW1 = z(W1); Fb1 = z(b1); FW2 = z(W2); Fb2 = z(b2); FW3 = z(W3); Fb3 = z(b3);
        tW1 = W1; tb1 = b1; tW2 = W2; tb2 = b2; tW3 = W3; tb3 = b3;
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

    void trainEra(const EraData& ed, bool use_ewc) {
        const int N = static_cast<int>(ed.x.size());
        const double invN = 1.0 / static_cast<double>(N);
        std::fill(mW1.begin(), mW1.end(), 0.0); std::fill(vW1.begin(), vW1.end(), 0.0);
        std::fill(mb1.begin(), mb1.end(), 0.0); std::fill(vb1.begin(), vb1.end(), 0.0);
        std::fill(mW2.begin(), mW2.end(), 0.0); std::fill(vW2.begin(), vW2.end(), 0.0);
        std::fill(mb2.begin(), mb2.end(), 0.0); std::fill(vb2.begin(), vb2.end(), 0.0);
        std::fill(mW3.begin(), mW3.end(), 0.0); std::fill(vW3.begin(), vW3.end(), 0.0);
        std::fill(mb3.begin(), mb3.end(), 0.0); std::fill(vb3.begin(), vb3.end(), 0.0);
        step_t = 0;

        std::vector<double> gW1(W1.size()), gb1(b1.size());
        std::vector<double> gW2(W2.size()), gb2(b2.size());
        std::vector<double> gW3(W3.size()), gb3(b3.size());
        std::array<double, MLP_H1> h1{}, dh1{};
        std::array<double, MLP_H2> h2{}, dh2{};
        VecD dy{};

        auto adam = [&](std::vector<double>& p, const std::vector<double>& g,
                        std::vector<double>& m, std::vector<double>& v,
                        const std::vector<double>& F, const std::vector<double>& th,
                        double b1c, double b2c, bool decay) {
            constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
            for (size_t i = 0; i < p.size(); ++i) {
                double grad = g[i] + (decay ? MLP_WD * p[i] : 0.0);
                if (use_ewc) grad += EWC_LAMBDA * F[i] * (p[i] - th[i]);
                m[i] = beta1 * m[i] + (1.0 - beta1) * grad;
                v[i] = beta2 * v[i] + (1.0 - beta2) * grad * grad;
                p[i] -= MLP_LR * (m[i] / b1c) / (std::sqrt(v[i] / b2c) + eps);
            }
        };

        for (int ep = 1; ep <= MLP_EPOCHS; ++ep) {
            std::fill(gW1.begin(), gW1.end(), 0.0); std::fill(gb1.begin(), gb1.end(), 0.0);
            std::fill(gW2.begin(), gW2.end(), 0.0); std::fill(gb2.begin(), gb2.end(), 0.0);
            std::fill(gW3.begin(), gW3.end(), 0.0); std::fill(gb3.begin(), gb3.end(), 0.0);

            for (int n = 0; n < N; ++n) {
                const VecD& x = ed.x[n];
                const VecD& y = ed.d[n];
                for (int j = 0; j < MLP_H1; ++j) {
                    double s = b1[j];
                    for (int i = 0; i < D; ++i) s += W1[static_cast<size_t>(i) * MLP_H1 + j] * x[i];
                    h1[j] = std::tanh(s);
                }
                for (int j = 0; j < MLP_H2; ++j) {
                    double s = b2[j];
                    for (int i = 0; i < MLP_H1; ++i) s += W2[static_cast<size_t>(i) * MLP_H2 + j] * h1[i];
                    h2[j] = std::tanh(s);
                }
                for (int j = 0; j < D; ++j) {
                    double s = b3[j];
                    for (int i = 0; i < MLP_H2; ++i) s += W3[static_cast<size_t>(i) * D + j] * h2[i];
                    dy[j] = (s - y[j]) * invN;
                    gb3[j] += dy[j];
                }
                for (int i = 0; i < MLP_H2; ++i) {
                    double grad_h2 = 0.0, hi = h2[i];
                    for (int j = 0; j < D; ++j) {
                        double dj = dy[j];
                        gW3[static_cast<size_t>(i) * D + j] += hi * dj;
                        grad_h2 += W3[static_cast<size_t>(i) * D + j] * dj;
                    }
                    dh2[i] = grad_h2 * (1.0 - hi * hi);
                    gb2[i] += dh2[i];
                }
                for (int i = 0; i < MLP_H1; ++i) {
                    double grad_h1 = 0.0, hi = h1[i];
                    for (int j = 0; j < MLP_H2; ++j) {
                        double dj = dh2[j];
                        gW2[static_cast<size_t>(i) * MLP_H2 + j] += hi * dj;
                        grad_h1 += W2[static_cast<size_t>(i) * MLP_H2 + j] * dj;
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
            ++step_t;
            double b1c = 1.0 - std::pow(0.9, step_t);
            double b2c = 1.0 - std::pow(0.999, step_t);
            adam(W1, gW1, mW1, vW1, FW1, tW1, b1c, b2c, true);
            adam(b1, gb1, mb1, vb1, Fb1, tb1, b1c, b2c, false);
            adam(W2, gW2, mW2, vW2, FW2, tW2, b1c, b2c, true);
            adam(b2, gb2, mb2, vb2, Fb2, tb2, b1c, b2c, false);
            adam(W3, gW3, mW3, vW3, FW3, tW3, b1c, b2c, true);
            adam(b3, gb3, mb3, vb3, Fb3, tb3, b1c, b2c, false);
        }
    }

    void accumulateFisher(const EraData& ed) {
        const int N = static_cast<int>(ed.x.size());
        const double invN = 1.0 / static_cast<double>(N);
        std::array<double, MLP_H1> h1{}, dh1{};
        std::array<double, MLP_H2> h2{}, dh2{};
        VecD dy{};

        for (int n = 0; n < N; ++n) {
            const VecD& x = ed.x[n];
            const VecD& y = ed.d[n];
            for (int j = 0; j < MLP_H1; ++j) {
                double s = b1[j];
                for (int i = 0; i < D; ++i) s += W1[static_cast<size_t>(i) * MLP_H1 + j] * x[i];
                h1[j] = std::tanh(s);
            }
            for (int j = 0; j < MLP_H2; ++j) {
                double s = b2[j];
                for (int i = 0; i < MLP_H1; ++i) s += W2[static_cast<size_t>(i) * MLP_H2 + j] * h1[i];
                h2[j] = std::tanh(s);
            }
            for (int j = 0; j < D; ++j) {
                double s = b3[j];
                for (int i = 0; i < MLP_H2; ++i) s += W3[static_cast<size_t>(i) * D + j] * h2[i];
                dy[j] = s - y[j];
                Fb3[j] += dy[j] * dy[j] * invN;
            }
            for (int i = 0; i < MLP_H2; ++i) {
                double grad_h2 = 0.0, hi = h2[i];
                for (int j = 0; j < D; ++j) {
                    double dj = dy[j];
                    double g = hi * dj;
                    FW3[static_cast<size_t>(i) * D + j] += g * g * invN;
                    grad_h2 += W3[static_cast<size_t>(i) * D + j] * dj;
                }
                dh2[i] = grad_h2 * (1.0 - hi * hi);
                Fb2[i] += dh2[i] * dh2[i] * invN;
            }
            for (int i = 0; i < MLP_H1; ++i) {
                double grad_h1 = 0.0, hi = h1[i];
                for (int j = 0; j < MLP_H2; ++j) {
                    double dj = dh2[j];
                    double g = hi * dj;
                    FW2[static_cast<size_t>(i) * MLP_H2 + j] += g * g * invN;
                    grad_h1 += W2[static_cast<size_t>(i) * MLP_H2 + j] * dj;
                }
                dh1[i] = grad_h1 * (1.0 - hi * hi);
                Fb1[i] += dh1[i] * dh1[i] * invN;
            }
            for (int i = 0; i < D; ++i) {
                double xi = x[i];
                for (int j = 0; j < MLP_H1; ++j) {
                    double g = xi * dh1[j];
                    FW1[static_cast<size_t>(i) * MLP_H1 + j] += g * g * invN;
                }
            }
        }
        tW1 = W1; tb1 = b1; tW2 = W2; tb2 = b2; tW3 = W3; tb3 = b3;
    }

    std::vector<VecD> predictAll(const std::vector<VecD>& xs) const {
        std::vector<VecD> out(xs.size());
        for (size_t i = 0; i < xs.size(); ++i) out[i] = forward(xs[i]);
        return out;
    }
};

// ============================================================================
// Statistics & JSON Helpers
// ============================================================================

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

double pearsonCorr(const std::vector<double>& x, const std::vector<double>& y) {
    const size_t n = std::min(x.size(), y.size());
    if (n < 2) return 0.0;
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; ++i) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    double num = 0.0, dx2 = 0.0, dy2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dx = x[i] - mx, dy = y[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    double den = std::sqrt(dx2 * dy2);
    return (den > 1e-12) ? (num / den) : 0.0;
}

std::string jsonStat(const StatSummary& s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"mean\": " << s.mean << ", \"std\": " << s.std << "}";
    return oss.str();
}

struct SeedResult {
    // 5 arms: 0=GAUGE_SHIELD_I82, 1=L2_ONLY_NO_L3_XPORT, 2=NO_TRANSPORT_NAIVE,
    //         3=FREEZE_AND_APPEND, 4=3LAYER_MLP_EWC
    double d2_ret[5][4]{};
    double d3_ret[5][4]{};
    double new_cap_e4[5]{};
    double idle_recycled[5]{};
    double arm_wall_ms[5]{};

    double s1_ops_e1 = 0, s2_ops_e1 = 0, s3_ops_e1 = 0;
    double d2_axis_cos_e1 = 0, d3_axis_cos_e1 = 0;
    double r1_overlap_e2 = 0, r1_overlap_e3 = 0, r1_overlap_e4 = 0, r2_overlap_e3 = 0;
    double tau_cum_e1_to_e4 = 0;

    // Closed-loop holonomy (noisy SVD loop + exact-frame loop)
    double hol_loop_inv = 0, hol_raw_scale_inv = 1, hol_d2_drop_inv = 0, hol_d3_drop_inv = 0;
    double hol_loop_lossy = 0, hol_d2_drop_lossy = 0, hol_d3_drop_lossy = 0;
    double hol_exact_inv = 0, hol_exact_lossy = 0;
    // 7 self-monitored regimes (exact-frame geometric sweep + noisy-SVD sweep)
    double sweep_tau[7]{};
    double sweep_d2[7]{};
    double sweep_d3[7]{};
    double exact_tau[7]{};
    double exact_d2[7]{};
    double exact_d3[7]{};

    // Null controls
    double d2w_s1 = 0, d2w_s2 = 0, d2w_s3 = 0;
    double null_s1 = 0, null_s2 = 0, null_s3 = 0;
};

// Apply a single-axis perturbation to the middle basis of the loop for the self-monitored curvature sweep
// Mode: 0=invertible, 1=drop_idle, 2=proj_30deg, 3=proj_45deg, 4=proj_60deg, 5=drop_1d, 6=drop_2d
Mat perturbBasisForRegime(const Mat& V_full, const VecD& v1, const VecD& v2, const VecD& v_idle, int regime) {
    if (regime == 0) return V_full;
    auto findClosestCol = [&](const VecD& target) -> int {
        int best = 0;
        double best_c = -1.0;
        for (int m = 0; m < V_full.cols; ++m) {
            double p = 0.0;
            for (int d = 0; d < D; ++d) p += target[d] * V_full(d, m);
            if (std::abs(p) > best_c) { best_c = std::abs(p); best = m; }
        }
        return best;
    };
    if (regime == 1) {
        return removeColumn(V_full, findClosestCol(v_idle));
    }
    if (regime == 5) {
        return removeColumn(V_full, findClosestCol(v1));
    }
    if (regime == 6) {
        int c1 = findClosestCol(v1);
        Mat V1 = removeColumn(V_full, c1);
        // find closest col to v2 in V1
        int best = 0;
        double best_c = -1.0;
        for (int m = 0; m < V1.cols; ++m) {
            double p = 0.0;
            for (int d = 0; d < D; ++d) p += v2[d] * V1(d, m);
            if (std::abs(p) > best_c) { best_c = std::abs(p); best = m; }
        }
        return removeColumn(V1, best);
    }
    // Partial angular loss: rotate the v1-aligned column out of V_full into an orthogonal direction
    double alpha_deg = (regime == 2) ? 30.0 : (regime == 3 ? 45.0 : 60.0);
    double alpha = alpha_deg * PI / 180.0;
    int c1 = findClosestCol(v1);
    VecD col_v1{};
    for (int d = 0; d < D; ++d) col_v1[d] = V_full(d, c1);
    // Construct unit vector orthogonal to all columns of V_full
    VecD orth{};
    for (int d = 0; d < D; ++d) orth[d] = (d == 0) ? 1.0 : 0.0;
    // Pick a deterministic unit direction not in span(V_full)
    for (int cand = 0; cand < D; ++cand) {
        VecD e{};
        e[cand] = 1.0;
        for (int pass = 0; pass < 2; ++pass) {
            for (int m = 0; m < V_full.cols; ++m) {
                double p = 0.0;
                for (int d = 0; d < D; ++d) p += e[d] * V_full(d, m);
                for (int d = 0; d < D; ++d) e[d] -= p * V_full(d, m);
            }
        }
        if (normD(e) > 0.3) { orth = normalizeD(e); break; }
    }
    Mat V_pert = V_full;
    VecD tilted = linComb(std::cos(alpha), col_v1, std::sin(alpha), orth);
    tilted = normalizeD(tilted);
    for (int d = 0; d < D; ++d) V_pert(d, c1) = tilted[d];
    return V_pert;
}

double relativeFrobDriftList(const std::vector<Mat>& Q_a, const std::vector<Mat>& Q_b) {
    double num = 0.0, den = 0.0;
    for (size_t k = 0; k < Q_a.size(); ++k) {
        num += frobNormSq(matSub(Q_a[k], Q_b[k]));
        den += frobNormSq(Q_a[k]);
    }
    return (den > 1e-12) ? std::sqrt(num / den) : 0.0;
}

SeedResult runSeed(int s) {
    SeedResult sr;
    const uint64_t world_seed = 0xC0908000ULL + static_cast<uint64_t>(s) * 9973ULL;
    World w = generateWorld(world_seed, WorldType::DEPTH3_FULL);

    // ------------------------------------------------------------------------
    // Shared Era-1 discovery (identical starting point for all structural arms)
    // ------------------------------------------------------------------------
    auto t0 = std::chrono::steady_clock::now();
    Stage1Fit s1_e1 = fitStage1(w.e1.x, w.e1.d, M_CAP);
    Mat V_e1 = s1_e1.V;
    std::vector<std::vector<double>> phi1_e1(N_ERA1);
    for (int i = 0; i < N_ERA1; ++i) phi1_e1[i] = projectBasis(w.e1.x[i], V_e1);
    QuadStageFit s2_e1 = fitQuadStage(phi1_e1, s1_e1.residuals, MAX_STAGE2_OPS, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
    std::vector<std::vector<double>> phi2_e1(N_ERA1);
    for (int i = 0; i < N_ERA1; ++i) phi2_e1[i] = evalQBasis(phi1_e1[i], s2_e1.Q_norm);
    QuadStageFit s3_e1 = fitQuadStage(phi2_e1, s2_e1.residuals, MAX_STAGE3_OPS, GINIBRE_MULT_S3, OOF_Z_THRESH_S3);
    double e1_disc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    sr.s1_ops_e1 = static_cast<double>(V_e1.cols);
    sr.s2_ops_e1 = static_cast<double>(s2_e1.u_list.size());
    sr.s3_ops_e1 = static_cast<double>(s3_e1.u_list.size());
    sr.d2_axis_cos_e1 = 0.5 * (bestAxisCos(w.u2_1, s2_e1.u_list) + bestAxisCos(w.u2_2, s2_e1.u_list));
    sr.d3_axis_cos_e1 = bestAxisCos(w.u3_out, s3_e1.u_list);

    Mat Q3_e1 = s3_e1.Q_raw.empty() ? Mat() : s3_e1.Q_raw[0];
    std::vector<VecD> u2_orig = s2_e1.u_list;
    std::vector<VecD> u3_orig = s3_e1.u_list;
    // Note: E1_B21/E1_B22 in Q2_raw vs normalized Q2_norm. Compute scale vector s2_gain[k] so
    // phi2_orig_raw[k] = s2_gain[k] * phi2_norm[k] when pulling back to predict original D2 output!
    std::vector<double> s2_gain(s2_e1.Q_raw.size(), 1.0);
    for (size_t k = 0; k < s2_e1.Q_raw.size(); ++k) {
        if (k < s2_e1.Q_norm.size()) {
            s2_gain[k] = 2.0 * frobInner(s2_e1.Q_raw[k], s2_e1.Q_norm[k]);
        }
    }
    Mat L2_id(static_cast<int>(s2_e1.Q_norm.size()), static_cast<int>(s2_e1.Q_norm.size()), 0.0);
    for (int k = 0; k < L2_id.rows; ++k) L2_id(k, k) = s2_gain[k];

    auto e1_ret = evalTowerRetention(w, V_e1, s2_e1.Q_raw, u2_orig, s2_e1.Q_norm, L2_id, Q3_e1, u3_orig, true);
    for (int a = 0; a < 4; ++a) {
        sr.d2_ret[a][0] = e1_ret.first;
        sr.d3_ret[a][0] = e1_ret.second;
    }

    // Re-discover Stage-1 bases for Eras 2, 3, 4 (shared across adaptive arms, ZERO Era-1 replay)
    Stage1Fit s1_e2 = fitStage1(w.e2.x, w.e2.d, M_CAP);
    Stage1Fit s1_e3 = fitStage1(w.e3.x, w.e3.d, M_CAP);
    Stage1Fit s1_e4 = fitStage1(w.e4.x, w.e4.d, MAX_STAGE1_OPS);

    // Diagnostic subspace overlaps
    sr.r1_overlap_e2 = subspaceCaptureCos(w.v1, s1_e2.V);
    {
        VecD v1_2, v2_2, v1_3, v2_3, v1_4, v2_4;
        rotatePair(w.v1, w.v2, THETA1_RAD, v1_2, v2_2);
        rotatePair(w.v1, w.v2, 2.0 * THETA1_RAD, v1_3, v2_3);
        rotatePair(w.v1, w.v2, 3.0 * THETA1_RAD, v1_4, v2_4);
        sr.r1_overlap_e2 = std::abs(dotD(w.v1, v1_2));
        sr.r1_overlap_e3 = std::abs(dotD(w.v1, v1_3));
        sr.r1_overlap_e4 = std::abs(dotD(w.v1, v1_4));
    }

    // ========================================================================
    // ARM 0: GAUGE_SHIELD_I82
    // ========================================================================
    {
        auto ta = std::chrono::steady_clock::now();
        double tau_surv = 1.0;

        // Era 2: L1 rotates +35 deg -> transport Q2 ONLY, do NOT touch Q3!
        Mat R1_e2 = computeR_fromBasis(V_e1, s1_e2.V);
        Mat R1p_e2 = dampedPseudoInv(R1_e2, TRANSPORT_LAM);
        std::vector<Mat> Q2_raw_e2, Q2_norm_e2;
        for (const auto& q : s2_e1.Q_raw) Q2_raw_e2.push_back(transportQuadWithRplus(q, R1p_e2));
        for (const auto& q : s2_e1.Q_norm) Q2_norm_e2.push_back(transportQuadWithRplus(q, R1p_e2));
        double tau_e2 = transportLossList(R1_e2, s2_e1.Q_norm, Q2_norm_e2);
        tau_surv *= (1.0 - tau_e2);

        auto ret_e2 = evalTowerRetention(w, s1_e2.V, Q2_raw_e2, u2_orig, Q2_norm_e2, L2_id, Q3_e1, u3_orig, true);
        sr.d2_ret[0][1] = ret_e2.first;
        sr.d3_ret[0][1] = ret_e2.second;

        // Era 3: L1 rotates another +35 deg (70 deg cum) AND L2 rotates +35 deg
        Mat R1_e3 = computeR_fromBasis(s1_e2.V, s1_e3.V);
        Mat R1p_e3 = dampedPseudoInv(R1_e3, TRANSPORT_LAM);
        std::vector<Mat> Q2_raw_e3_pre, Q2_norm_e3_pre;
        for (const auto& q : Q2_raw_e2) Q2_raw_e3_pre.push_back(transportQuadWithRplus(q, R1p_e3));
        for (const auto& q : Q2_norm_e2) Q2_norm_e3_pre.push_back(transportQuadWithRplus(q, R1p_e3));
        double tau_e3_l1 = transportLossList(R1_e3, Q2_norm_e2, Q2_norm_e3_pre);
        tau_surv *= (1.0 - tau_e3_l1);

        // Re-discover Level-2 basis from Era-3 observations (rotated by +35 deg!)
        QuadStageFit s2_e3 = discoverL2OnEra(w.e3, s1_e3.V);
        // Normalize transported Q2_norm_e3_pre to exact unit-variance before computing R^(2)
        // so finite-sample R^+ scale inflation never violates orthonormality / Cauchy-Schwarz.
        std::vector<Mat> Q2_norm_e3_unit = orthonormalizeQBasis(Q2_norm_e3_pre);
        Mat R2_e3 = computeR2_fromQBasis(Q2_norm_e3_unit, s2_e3.Q_norm);
        Mat R2p_e3 = dampedPseudoInv(R2_e3, TRANSPORT_LAM);
        Mat Q3_e3 = (Q3_e1.rows > 0 && R2p_e3.rows == Q3_e1.rows)
                        ? transportQuadWithRplus(Q3_e1, R2p_e3)
                        : Mat();
        // Level-2 pullback maps phi2_e3 -> phi2_e1 (scaled by s2_gain for predicting original D2)
        Mat L2_pull_e3 = (R2p_e3.rows == L2_id.rows) ? matMul(L2_id, R2p_e3) : Mat();
        // Diagnostic R2 overlap (expected ~cos(35 deg) = 0.8192 for genuine 35-deg Level-2 rotation)
        if (R2_e3.rows >= 2 && R2_e3.cols >= 2) {
            sr.r2_overlap_e3 = 0.5 * (std::abs(R2_e3(0, 0)) + std::abs(R2_e3(1, 1)));
        }
        // Self-monitored L2->L3 loss
        if (Q3_e1.rows > 0 && Q3_e3.rows > 0) {
            double tau_e3_l2 = transportLossList(R2_e3, {Q3_e1}, {Q3_e3});
            tau_surv *= (1.0 - tau_e3_l2);
        }

        auto ret_e3 = evalTowerRetention(w, s1_e3.V, Q2_raw_e3_pre, u2_orig, s2_e3.Q_norm, L2_pull_e3, Q3_e3, u3_orig, false);
        sr.d2_ret[0][2] = ret_e3.first;
        sr.d3_ret[0][2] = ret_e3.second;

        // Era 4: L1 rotates another +35 deg (105 deg cum) AND v_new arrives under M_CAP=4
        int drop_col = chooseEvictLoadBearing(s1_e3.V, s1_e4.V, s2_e3.Q_norm);
        sr.idle_recycled[0] = isIdleDropped(s1_e4.V, drop_col, w.v_idle);
        Mat V_e4 = (drop_col >= 0) ? removeColumn(s1_e4.V, drop_col) : s1_e4.V;
        Mat R1_e4 = computeR_fromBasis(s1_e3.V, V_e4);
        Mat R1p_e4 = dampedPseudoInv(R1_e4, TRANSPORT_LAM);
        std::vector<Mat> Q2_norm_e4;
        for (const auto& q : s2_e3.Q_norm) Q2_norm_e4.push_back(transportQuadWithRplus(q, R1p_e4));
        double tau_e4 = transportLossList(R1_e4, s2_e3.Q_norm, Q2_norm_e4);
        tau_surv *= (1.0 - tau_e4);
        sr.tau_cum_e1_to_e4 = 1.0 - tau_surv;

        // Q3_e3 untouched in Era 4 — gauge shielded by transported Q2_norm_e4!
        auto ret_e4 = evalTowerRetention(w, V_e4, {}, u2_orig, Q2_norm_e4, L2_pull_e3, Q3_e3, u3_orig, false);
        sr.d2_ret[0][3] = ret_e4.first;
        sr.d3_ret[0][3] = ret_e4.second;
        sr.new_cap_e4[0] = subspaceCaptureCos(w.v_new, V_e4);
        sr.arm_wall_ms[0] = e1_disc_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();

        // ====================================================================
        // ARM 1: L2_ONLY_NO_L3_XPORT (transports Q2 via R^(1)+, skips R^(2)+ on Q3)
        // ====================================================================
        auto tb = std::chrono::steady_clock::now();
        sr.d2_ret[1][1] = ret_e2.first;
        sr.d3_ret[1][1] = ret_e2.second; // Era 2 hasn't rotated L2 yet
        // Era 3: uses rotated s2_e3.Q_norm, pulls back L2 normally, but does NOT transport Q3_e1!
        auto ret_e3_nl3 = evalTowerRetention(w, s1_e3.V, {}, u2_orig, s2_e3.Q_norm, L2_pull_e3, Q3_e1, u3_orig, false);
        sr.d2_ret[1][2] = ret_e3_nl3.first;
        sr.d3_ret[1][2] = ret_e3_nl3.second;
        // Era 4: same load-bearing eviction & Q2 transport, still untransported Q3_e1
        auto ret_e4_nl3 = evalTowerRetention(w, V_e4, {}, u2_orig, Q2_norm_e4, L2_pull_e3, Q3_e1, u3_orig, false);
        sr.d2_ret[1][3] = ret_e4_nl3.first;
        sr.d3_ret[1][3] = ret_e4_nl3.second;
        sr.new_cap_e4[1] = sr.new_cap_e4[0];
        sr.idle_recycled[1] = sr.idle_recycled[0];
        sr.arm_wall_ms[1] = e1_disc_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
    }

    // ========================================================================
    // ARM 2: NO_TRANSPORT_NAIVE (no covariant transport + min-sigma eviction)
    // ========================================================================
    {
        auto ta = std::chrono::steady_clock::now();
        std::vector<Mat> Q2_n_e2, Q2_r_e2;
        for (const auto& q : s2_e1.Q_raw) Q2_r_e2.push_back(adaptQuadNaive(q, s1_e2.V.cols));
        for (const auto& q : s2_e1.Q_norm) Q2_n_e2.push_back(adaptQuadNaive(q, s1_e2.V.cols));
        auto ret_e2 = evalTowerRetention(w, s1_e2.V, Q2_r_e2, u2_orig, Q2_n_e2, L2_id, Q3_e1, u3_orig, true);
        sr.d2_ret[2][1] = ret_e2.first;
        sr.d3_ret[2][1] = ret_e2.second;

        std::vector<Mat> Q2_n_e3, Q2_r_e3;
        for (const auto& q : s2_e1.Q_raw) Q2_r_e3.push_back(adaptQuadNaive(q, s1_e3.V.cols));
        for (const auto& q : s2_e1.Q_norm) Q2_n_e3.push_back(adaptQuadNaive(q, s1_e3.V.cols));
        auto ret_e3 = evalTowerRetention(w, s1_e3.V, Q2_r_e3, u2_orig, Q2_n_e3, L2_id, Q3_e1, u3_orig, true);
        sr.d2_ret[2][2] = ret_e3.first;
        sr.d3_ret[2][2] = ret_e3.second;

        // Era 4: bottom-up singular-value eviction (keeps highest sigma, evicts lowest sigma)
        int drop_naive = (s1_e4.V.cols > M_CAP) ? chooseEvictMinSigma(s1_e4.sigmas) : -1;
        sr.idle_recycled[2] = isIdleDropped(s1_e4.V, drop_naive, w.v_idle);
        Mat V_e4_n = (drop_naive >= 0) ? removeColumn(s1_e4.V, drop_naive) : s1_e4.V;
        std::vector<Mat> Q2_n_e4, Q2_r_e4;
        for (const auto& q : s2_e1.Q_raw) Q2_r_e4.push_back(adaptQuadNaive(q, V_e4_n.cols));
        for (const auto& q : s2_e1.Q_norm) Q2_n_e4.push_back(adaptQuadNaive(q, V_e4_n.cols));
        auto ret_e4 = evalTowerRetention(w, V_e4_n, Q2_r_e4, u2_orig, Q2_n_e4, L2_id, Q3_e1, u3_orig, true);
        sr.d2_ret[2][3] = ret_e4.first;
        sr.d3_ret[2][3] = ret_e4.second;
        sr.new_cap_e4[2] = subspaceCaptureCos(w.v_new, V_e4_n);
        sr.arm_wall_ms[2] = e1_disc_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    }

    // ========================================================================
    // ARM 3: FREEZE_AND_APPEND (capacity M_CAP=4 full -> cannot admit v_new in Era 4)
    // ========================================================================
    {
        auto ta = std::chrono::steady_clock::now();
        for (int e = 1; e < 4; ++e) {
            sr.d2_ret[3][e] = e1_ret.first;
            sr.d3_ret[3][e] = e1_ret.second;
        }
        sr.idle_recycled[3] = 0.0;
        sr.new_cap_e4[3] = subspaceCaptureCos(w.v_new, V_e1);
        sr.arm_wall_ms[3] = e1_disc_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    }

    // ========================================================================
    // ARM 4: 3LAYER_MLP_EWC (64->64->64->64, sequential Era 1->2->3->4 + online Fisher)
    // ========================================================================
    {
        auto ta = std::chrono::steady_clock::now();
        std::mt19937_64 rng(world_seed ^ 0x4444ULL);
        MLP3 net(rng);

        net.trainEra(w.e1, false);
        auto p1 = net.predictAll(w.x_test);
        sr.d2_ret[4][0] = flatCos(p1, w.d2_test);
        sr.d3_ret[4][0] = flatCos(p1, w.d3_test);
        net.accumulateFisher(w.e1);

        net.trainEra(w.e2, true);
        auto p2 = net.predictAll(w.x_test);
        sr.d2_ret[4][1] = flatCos(p2, w.d2_test);
        sr.d3_ret[4][1] = flatCos(p2, w.d3_test);
        net.accumulateFisher(w.e2);

        net.trainEra(w.e3, true);
        auto p3 = net.predictAll(w.x_test);
        sr.d2_ret[4][2] = flatCos(p3, w.d2_test);
        sr.d3_ret[4][2] = flatCos(p3, w.d3_test);
        net.accumulateFisher(w.e3);

        net.trainEra(w.e4, true);
        auto p4 = net.predictAll(w.x_test);
        sr.d2_ret[4][3] = flatCos(p4, w.d2_test);
        sr.d3_ret[4][3] = flatCos(p4, w.d3_test);
        sr.new_cap_e4[4] = flatCos(p4, w.d_new_e4_test);
        sr.idle_recycled[4] = 0.0;
        sr.arm_wall_ms[4] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    }

    // ========================================================================
    // Closed-Loop Holonomy (+35, +35, -35, -35) & Self-Monitored Curvature Sweep
    // ========================================================================
    // (A) Exact-frame loop (noiseless SO(2) rotations inside span(V_e1)) verifies exact closure
    auto buildRotatedV = [&](const Mat& V0, double ang_rad) -> Mat {
        Mat Vr = V0;
        if (V0.cols < 2) return Vr;
        double c = std::cos(ang_rad), s = std::sin(ang_rad);
        for (int d = 0; d < D; ++d) {
            double a = V0(d, 0), b = V0(d, 1);
            Vr(d, 0) = c * a + s * b;
            Vr(d, 1) = -s * a + c * b;
        }
        return Vr;
    };
    const double exact_angles[4] = {THETA1_RAD, 2.0 * THETA1_RAD, THETA1_RAD, 0.0};
    for (int regime = 0; regime < 7; ++regime) {
        Mat V_prev = V_e1;
        std::vector<Mat> Qr = s2_e1.Q_raw;
        std::vector<Mat> Qn = s2_e1.Q_norm;
        double tau_surv = 1.0;
        for (int t = 0; t < 4; ++t) {
            Mat V_t = buildRotatedV(V_e1, exact_angles[t]);
            if (t == 1) V_t = perturbBasisForRegime(V_t, w.v1, w.v2, w.v_idle, regime);
            Mat R = computeR_fromBasis(V_prev, V_t);
            Mat Rp = dampedPseudoInv(R, TRANSPORT_LAM);
            std::vector<Mat> Qr_next, Qn_next;
            for (const auto& q : Qr) Qr_next.push_back(transportQuadWithRplus(q, Rp));
            for (const auto& q : Qn) Qn_next.push_back(transportQuadWithRplus(q, Rp));
            double tau_t = transportLossList(R, Qn, Qn_next);
            tau_surv *= (1.0 - tau_t);
            V_prev = V_t;
            Qr = std::move(Qr_next);
            Qn = std::move(Qn_next);
        }
        auto ret_ex = evalTowerRetention(w, V_e1, Qr, u2_orig, Qn, L2_id, Q3_e1, u3_orig, true);
        sr.exact_tau[regime] = 1.0 - tau_surv;
        sr.exact_d2[regime] = ret_ex.first;
        sr.exact_d3[regime] = ret_ex.second;
        if (regime == 0) sr.hol_exact_inv = relativeDirDriftList(s2_e1.Q_norm, Qn);
        else if (regime == 5) sr.hol_exact_lossy = relativeDirDriftList(s2_e1.Q_norm, Qn);
    }

    // (B) Noisy SVD loop (realistic Era-discovered bases, zero replay) & 7-regime curvature sweep
    std::array<Mat, 4> V_loop;
    for (int t = 0; t < 4; ++t) {
        V_loop[t] = fitStage1(w.loop_eras[t].x, w.loop_eras[t].d, M_CAP).V;
    }

    for (int regime = 0; regime < 7; ++regime) {
        Mat V_prev = V_e1;
        std::vector<Mat> Q2_raw_cur = s2_e1.Q_raw;
        std::vector<Mat> Q2_norm_cur = s2_e1.Q_norm;
        double tau_surv = 1.0;

        for (int t = 0; t < 4; ++t) {
            Mat V_t = (t == 1) ? perturbBasisForRegime(V_loop[t], w.v1, w.v2, w.v_idle, regime)
                               : V_loop[t];
            Mat R = computeR_fromBasis(V_prev, V_t);
            Mat Rp = dampedPseudoInv(R, TRANSPORT_LAM);
            std::vector<Mat> Q2_raw_next, Q2_norm_next;
            for (const auto& q : Q2_raw_cur) Q2_raw_next.push_back(transportQuadWithRplus(q, Rp));
            for (const auto& q : Q2_norm_cur) Q2_norm_next.push_back(transportQuadWithRplus(q, Rp));
            double tau_t = transportLossList(R, Q2_norm_cur, Q2_norm_next);
            tau_surv *= (1.0 - tau_t);

            V_prev = V_t;
            Q2_raw_cur = std::move(Q2_raw_next);
            Q2_norm_cur = std::move(Q2_norm_next);
        }

        // Bring back to exact V_e1 frame so holonomy drift is directly comparable elementwise
        Mat R_close = computeR_fromBasis(V_prev, V_e1);
        Mat Rp_close = dampedPseudoInv(R_close, TRANSPORT_LAM);
        std::vector<Mat> Q2_norm_end, Q2_raw_end;
        for (const auto& q : Q2_norm_cur) Q2_norm_end.push_back(transportQuadWithRplus(q, Rp_close));
        for (const auto& q : Q2_raw_cur) Q2_raw_end.push_back(transportQuadWithRplus(q, Rp_close));

        auto ret_end = evalTowerRetention(w, V_e1, Q2_raw_end, u2_orig, Q2_norm_end, L2_id, Q3_e1, u3_orig, true);
        sr.sweep_tau[regime] = 1.0 - tau_surv;
        sr.sweep_d2[regime] = ret_end.first;
        sr.sweep_d3[regime] = ret_end.second;

        if (regime == 0) {
            sr.hol_loop_inv = relativeDirDriftList(s2_e1.Q_norm, Q2_norm_end);
            sr.hol_raw_scale_inv = meanNormRatioList(s2_e1.Q_norm, Q2_norm_end);
            sr.hol_d2_drop_inv = e1_ret.first - ret_end.first;
            sr.hol_d3_drop_inv = e1_ret.second - ret_end.second;
        } else if (regime == 5) {
            sr.hol_loop_lossy = relativeDirDriftList(s2_e1.Q_norm, Q2_norm_end);
            sr.hol_d2_drop_lossy = e1_ret.first - ret_end.first;
            sr.hol_d3_drop_lossy = e1_ret.second - ret_end.second;
        }
    }

    // ========================================================================
    // Null Controls
    // ========================================================================
    {
        World w2 = generateWorld(world_seed ^ 0x5555ULL, WorldType::DEPTH2_ONLY);
        Stage1Fit f1 = fitStage1(w2.e1.x, w2.e1.d, M_CAP);
        std::vector<std::vector<double>> p1(N_ERA1);
        for (int i = 0; i < N_ERA1; ++i) p1[i] = projectBasis(w2.e1.x[i], f1.V);
        QuadStageFit f2 = fitQuadStage(p1, f1.residuals, MAX_STAGE2_OPS, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
        std::vector<std::vector<double>> p2(N_ERA1);
        for (int i = 0; i < N_ERA1; ++i) p2[i] = evalQBasis(p1[i], f2.Q_norm);
        QuadStageFit f3 = fitQuadStage(p2, f2.residuals, MAX_STAGE3_OPS, GINIBRE_MULT_S3, OOF_Z_THRESH_S3);
        sr.d2w_s1 = static_cast<double>(f1.V.cols);
        sr.d2w_s2 = static_cast<double>(f2.u_list.size());
        sr.d2w_s3 = static_cast<double>(f3.u_list.size());
    }
    {
        World wn = generateWorld(world_seed ^ 0x6666ULL, WorldType::NULL_ISOTROPIC);
        Stage1Fit f1 = fitStage1(wn.e1.x, wn.e1.d, M_CAP);
        sr.null_s1 = static_cast<double>(f1.V.cols);
        if (f1.V.cols > 0) {
            std::vector<std::vector<double>> p1(N_ERA1);
            for (int i = 0; i < N_ERA1; ++i) p1[i] = projectBasis(wn.e1.x[i], f1.V);
            QuadStageFit f2 = fitQuadStage(p1, f1.residuals, MAX_STAGE2_OPS, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
            sr.null_s2 = static_cast<double>(f2.u_list.size());
            if (!f2.Q_norm.empty()) {
                std::vector<std::vector<double>> p2(N_ERA1);
                for (int i = 0; i < N_ERA1; ++i) p2[i] = evalQBasis(p1[i], f2.Q_norm);
                QuadStageFit f3 = fitQuadStage(p2, f2.residuals, MAX_STAGE3_OPS, GINIBRE_MULT_S3, OOF_Z_THRESH_S3);
                sr.null_s3 = static_cast<double>(f3.u_list.size());
            }
        }
    }

    return sr;
}

} // namespace

int main() {
    auto t0_all = std::chrono::steady_clock::now();

    const char* ARM_NAMES[5] = {
        "GAUGE_SHIELD_I82",
        "L2_ONLY_NO_L3_XPORT",
        "NO_TRANSPORT_NAIVE",
        "FREEZE_AND_APPEND",
        "3LAYER_MLP_EWC"
    };
    const char* REGIME_NAMES[7] = {
        "invertible", "idle_drop", "proj_30deg", "proj_45deg", "proj_60deg", "drop_1d", "drop_2d"
    };

    std::cout << "=== Campaign 09 Wave 8: Recursive Gauge-Shielded Tower & Holonomy (I82) ===\n";
    std::cout << "D=" << D << ", n_seeds=" << NUM_SEEDS
              << ", M_cap=" << M_CAP
              << ", theta1=" << THETA1_DEG << " deg, theta2=" << THETA2_DEG << " deg"
              << ", noise=" << NOISE_STD;
#ifdef _OPENMP
    std::cout << ", omp_threads=" << omp_get_max_threads();
#endif
    std::cout << "\n\n";

    std::vector<SeedResult> results(NUM_SEEDS);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < NUM_SEEDS; ++s) {
        results[s] = runSeed(s);
    }

    double total_wall_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0_all).count();

    // Aggregate metrics
    auto col = [&](auto fn) {
        std::vector<double> v;
        v.reserve(NUM_SEEDS);
        for (const auto& r : results) v.push_back(fn(r));
        return summarize(v);
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Era-1 Discovery Diagnostics:\n"
              << "  Ops E1 (S1/S2/S3): " << col([](const auto& r){ return r.s1_ops_e1; }).mean
              << " / " << col([](const auto& r){ return r.s2_ops_e1; }).mean
              << " / " << col([](const auto& r){ return r.s3_ops_e1; }).mean
              << " | D2Axis=" << col([](const auto& r){ return r.d2_axis_cos_e1; }).mean
              << " | D3Axis=" << col([](const auto& r){ return r.d3_axis_cos_e1; }).mean
              << " | R2_diag_E3=" << col([](const auto& r){ return r.r2_overlap_e3; }).mean
              << "\n\n";

    std::cout << "4-Era Lifelong Reorganization (zero Era-1 replay after Era 1):\n";
    for (int a = 0; a < 5; ++a) {
        auto d2e1 = col([=](const auto& r){ return r.d2_ret[a][0]; });
        auto d2e2 = col([=](const auto& r){ return r.d2_ret[a][1]; });
        auto d2e3 = col([=](const auto& r){ return r.d2_ret[a][2]; });
        auto d2e4 = col([=](const auto& r){ return r.d2_ret[a][3]; });
        auto d3e1 = col([=](const auto& r){ return r.d3_ret[a][0]; });
        auto d3e2 = col([=](const auto& r){ return r.d3_ret[a][1]; });
        auto d3e3 = col([=](const auto& r){ return r.d3_ret[a][2]; });
        auto d3e4 = col([=](const auto& r){ return r.d3_ret[a][3]; });
        auto nc = col([=](const auto& r){ return r.new_cap_e4[a]; });
        auto ir = col([=](const auto& r){ return r.idle_recycled[a]; });
        std::cout << "  " << std::left << std::setw(20) << ARM_NAMES[a]
                  << " D2=[" << d2e1.mean << "," << d2e2.mean << "," << d2e3.mean << "," << d2e4.mean << "]"
                  << " D3=[" << d3e1.mean << "," << d3e2.mean << "," << d3e3.mean << "," << d3e4.mean << "]"
                  << " NewE4=" << nc.mean
                  << " IdleRec=" << ir.mean << "\n";
    }

    // Closed-loop holonomy & Pearson correlation (both exact-frame and noisy-SVD sweeps)
    std::vector<double> all_tau, all_d2, all_d3;
    std::vector<double> ex_tau, ex_d2, ex_d3;
    for (int s = 0; s < NUM_SEEDS; ++s) {
        for (int reg = 0; reg < 7; ++reg) {
            all_tau.push_back(results[s].sweep_tau[reg]);
            all_d2.push_back(results[s].sweep_d2[reg]);
            all_d3.push_back(results[s].sweep_d3[reg]);
            ex_tau.push_back(results[s].exact_tau[reg]);
            ex_d2.push_back(results[s].exact_d2[reg]);
            ex_d3.push_back(results[s].exact_d3[reg]);
        }
    }
    double r_tau_d2 = pearsonCorr(all_tau, all_d2);
    double r_tau_d3 = pearsonCorr(all_tau, all_d3);
    double r_ex_d2 = pearsonCorr(ex_tau, ex_d2);
    double r_ex_d3 = pearsonCorr(ex_tau, ex_d3);

    auto h_inv = col([](const auto& r){ return r.hol_loop_inv; });
    auto h_raw = col([](const auto& r){ return r.hol_raw_scale_inv; });
    auto h_d2i = col([](const auto& r){ return r.hol_d2_drop_inv; });
    auto h_d3i = col([](const auto& r){ return r.hol_d3_drop_inv; });
    auto h_los = col([](const auto& r){ return r.hol_loop_lossy; });
    auto h_d2l = col([](const auto& r){ return r.hol_d2_drop_lossy; });
    auto h_d3l = col([](const auto& r){ return r.hol_d3_drop_lossy; });
    auto h_ex_i = col([](const auto& r){ return r.hol_exact_inv; });
    auto h_ex_l = col([](const auto& r){ return r.hol_exact_lossy; });
    auto tau_4e = col([](const auto& r){ return r.tau_cum_e1_to_e4; });

    std::cout << "\nClosed-Loop Holonomy (+35, +35, -35, -35 deg):\n"
              << "  Exact-frame Invert:   Hol=" << h_ex_i.mean << "±" << h_ex_i.std
              << " | Exact Lossy (1D): Hol=" << h_ex_l.mean << "±" << h_ex_l.std << "\n"
              << "  Noisy-SVD Invert:     DirHol=" << h_inv.mean << "±" << h_inv.std
              << " | RawR+_Scale=" << h_raw.mean << "x"
              << " | D2_drop=" << h_d2i.mean << " | D3_drop=" << h_d3i.mean << "\n"
              << "  Noisy-SVD Lossy (1D): DirHol=" << h_los.mean << "±" << h_los.std
              << " | D2_drop=" << h_d2l.mean << " | D3_drop=" << h_d3l.mean << "\n"
              << "  Self-Monitored Tau (E1->E4): " << tau_4e.mean << "±" << tau_4e.std << "\n"
              << "  Self-Monitored Curvature Sweep (n=" << all_tau.size() << " pairs):\n";
    for (int reg = 0; reg < 7; ++reg) {
        auto ts = col([=](const auto& r){ return r.sweep_tau[reg]; });
        auto d2s = col([=](const auto& r){ return r.sweep_d2[reg]; });
        auto d3s = col([=](const auto& r){ return r.sweep_d3[reg]; });
        std::cout << "    " << std::left << std::setw(12) << REGIME_NAMES[reg]
                  << " tau_cum=" << ts.mean << "±" << ts.std
                  << " D2=" << d2s.mean << "±" << d2s.std
                  << " D3=" << d3s.mean << "±" << d3s.std << "\n";
    }
    std::cout << "  Noisy-SVD Pearson r(tau_cum, D2/D3) = " << r_tau_d2 << " / " << r_tau_d3 << "\n"
              << "  Exact-Frame Curvature Sweep (n=" << ex_tau.size() << " pairs):\n";
    for (int reg = 0; reg < 7; ++reg) {
        auto ts = col([=](const auto& r){ return r.exact_tau[reg]; });
        auto d2s = col([=](const auto& r){ return r.exact_d2[reg]; });
        auto d3s = col([=](const auto& r){ return r.exact_d3[reg]; });
        std::cout << "    " << std::left << std::setw(12) << REGIME_NAMES[reg]
                  << " tau_cum=" << ts.mean << "±" << ts.std
                  << " D2=" << d2s.mean << "±" << d2s.std
                  << " D3=" << d3s.mean << "±" << d3s.std << "\n";
    }
    std::cout << "  Exact-Frame Pearson r(tau_cum, D2/D3) = " << r_ex_d2 << " / " << r_ex_d3 << "\n";

    auto d2w_s1 = col([](const auto& r){ return r.d2w_s1; });
    auto d2w_s2 = col([](const auto& r){ return r.d2w_s2; });
    auto d2w_s3 = col([](const auto& r){ return r.d2w_s3; });
    auto n_s1 = col([](const auto& r){ return r.null_s1; });
    auto n_s2 = col([](const auto& r){ return r.null_s2; });
    auto n_s3 = col([](const auto& r){ return r.null_s3; });

    std::cout << "\nNull Controls (n=" << NUM_SEEDS << "):\n"
              << "  DEPTH2_ONLY_WORLD    Ops=" << d2w_s1.mean << " / " << d2w_s2.mean
              << " / SpurS3=" << d2w_s3.mean << "\n"
              << "  PURE_NULL            SpurS1=" << n_s1.mean
              << " / SpurS2=" << n_s2.mean
              << " / SpurS3=" << n_s3.mean << "\n"
              << "\nTotal wall time: " << std::setprecision(2) << total_wall_ms << " ms\n";

    // Write JSON evidence
    std::filesystem::create_directories("docs/campaign09_evidence");
    const std::string out_path = "docs/campaign09_evidence/wave8_gauge_shield_holonomy.json";
    std::ofstream ofs(out_path);
    ofs << "{\n"
        << "  \"experiment\": \"c09_wave8_gauge_shield_holonomy\",\n"
        << "  \"hypothesis\": \"I82\",\n"
        << "  \"host\": \"lenobox (CPU, 12 OpenMP threads)\",\n"
        << "  \"D\": " << D << ",\n"
        << "  \"n_seeds\": " << NUM_SEEDS << ",\n"
        << "  \"N_eras\": [" << N_ERA1 << ", " << N_ERA2 << ", " << N_ERA3 << ", " << N_ERA4 << "],\n"
        << "  \"N_loop\": " << N_LOOP << ",\n"
        << "  \"N_test\": " << N_TEST << ",\n"
        << "  \"M_cap\": " << M_CAP << ",\n"
        << "  \"theta1_deg\": " << THETA1_DEG << ",\n"
        << "  \"theta2_deg\": " << THETA2_DEG << ",\n"
        << "  \"noise_std\": " << NOISE_STD << ",\n"
        << "  \"transport_lam\": " << TRANSPORT_LAM << ",\n"
        << "  \"ginibre_mult\": [" << GINIBRE_MULT_S1 << ", " << GINIBRE_MULT_S2 << ", " << GINIBRE_MULT_S3 << "],\n"
        << "  \"oof_z_thresh\": [" << OOF_Z_THRESH_S1 << ", " << OOF_Z_THRESH_S2 << ", " << OOF_Z_THRESH_S3 << "],\n"
        << "  \"mlp_ewc_config\": {\"layers\": 3, \"hidden\": [" << MLP_H1 << ", " << MLP_H2 << "], \"epochs\": "
        << MLP_EPOCHS << ", \"lr\": " << MLP_LR << ", \"weight_decay\": " << MLP_WD
        << ", \"ewc_lambda\": " << EWC_LAMBDA << ", \"optimizer\": \"adam\"},\n"
        << "  \"arms\": {\n";
    for (int a = 0; a < 5; ++a) {
        double wall_sum = 0.0;
        for (const auto& r : results) wall_sum += r.arm_wall_ms[a];
        ofs << "    \"" << ARM_NAMES[a] << "\": {\n";
        for (int e = 0; e < 4; ++e) {
            ofs << "      \"D2_Retain_E" << (e + 1) << "\": " << jsonStat(col([=](const auto& r){ return r.d2_ret[a][e]; })) << ",\n";
        }
        for (int e = 0; e < 4; ++e) {
            ofs << "      \"D3_Retain_E" << (e + 1) << "\": " << jsonStat(col([=](const auto& r){ return r.d3_ret[a][e]; })) << ",\n";
        }
        ofs << "      \"NewCap_E4\": " << jsonStat(col([=](const auto& r){ return r.new_cap_e4[a]; })) << ",\n"
            << "      \"IdleRecycled_E4\": " << jsonStat(col([=](const auto& r){ return r.idle_recycled[a]; })) << ",\n"
            << std::fixed << std::setprecision(2)
            << "      \"wall_sum_ms\": " << wall_sum << "\n"
            << "    }" << (a == 4 ? "\n" : ",\n");
    }
    ofs << "  },\n"
        << "  \"holonomy\": {\n"
        << "    \"Hol_Exact_Invertible\": " << jsonStat(h_ex_i) << ",\n"
        << "    \"Hol_Exact_Lossy\": " << jsonStat(h_ex_l) << ",\n"
        << "    \"Hol_Loop_Invertible\": " << jsonStat(h_inv) << ",\n"
        << "    \"Hol_RawRplus_ScaleRatio_Inv\": " << jsonStat(h_raw) << ",\n"
        << "    \"Hol_D2_Drop_Invertible\": " << jsonStat(h_d2i) << ",\n"
        << "    \"Hol_D3_Drop_Invertible\": " << jsonStat(h_d3i) << ",\n"
        << "    \"Hol_Loop_Lossy\": " << jsonStat(h_los) << ",\n"
        << "    \"Hol_D2_Drop_Lossy\": " << jsonStat(h_d2l) << ",\n"
        << "    \"Hol_D3_Drop_Lossy\": " << jsonStat(h_d3l) << ",\n"
        << "    \"SelfMon_Tau_E1_to_E4\": " << jsonStat(tau_4e) << ",\n"
        << std::fixed << std::setprecision(4)
        << "    \"Pearson_r_Tau_vs_D2Retain\": " << r_tau_d2 << ",\n"
        << "    \"Pearson_r_Tau_vs_D3Retain\": " << r_tau_d3 << ",\n"
        << "    \"Exact_Pearson_r_Tau_vs_D2Retain\": " << r_ex_d2 << ",\n"
        << "    \"Exact_Pearson_r_Tau_vs_D3Retain\": " << r_ex_d3 << ",\n"
        << "    \"Exact_SelfMon_Sweep\": {\n";
    for (int reg = 0; reg < 7; ++reg) {
        ofs << "      \"" << REGIME_NAMES[reg] << "\": {"
            << "\"tau_cum\": " << jsonStat(col([=](const auto& r){ return r.exact_tau[reg]; })) << ", "
            << "\"D2_Retain\": " << jsonStat(col([=](const auto& r){ return r.exact_d2[reg]; })) << ", "
            << "\"D3_Retain\": " << jsonStat(col([=](const auto& r){ return r.exact_d3[reg]; }))
            << "}" << (reg == 6 ? "\n" : ",\n");
    }
    ofs << "    },\n"
        << "    \"SelfMon_Sweep\": {\n";
    for (int reg = 0; reg < 7; ++reg) {
        ofs << "      \"" << REGIME_NAMES[reg] << "\": {"
            << "\"tau_cum\": " << jsonStat(col([=](const auto& r){ return r.sweep_tau[reg]; })) << ", "
            << "\"D2_Retain\": " << jsonStat(col([=](const auto& r){ return r.sweep_d2[reg]; })) << ", "
            << "\"D3_Retain\": " << jsonStat(col([=](const auto& r){ return r.sweep_d3[reg]; }))
            << "}" << (reg == 6 ? "\n" : ",\n");
    }
    ofs << "    }\n"
        << "  },\n"
        << "  \"diagnostics\": {\n"
        << "    \"S1_Ops_E1\": " << jsonStat(col([](const auto& r){ return r.s1_ops_e1; })) << ",\n"
        << "    \"S2_Ops_E1\": " << jsonStat(col([](const auto& r){ return r.s2_ops_e1; })) << ",\n"
        << "    \"S3_Ops_E1\": " << jsonStat(col([](const auto& r){ return r.s3_ops_e1; })) << ",\n"
        << "    \"D2_AxisCos_E1\": " << jsonStat(col([](const auto& r){ return r.d2_axis_cos_e1; })) << ",\n"
        << "    \"D3_AxisCos_E1\": " << jsonStat(col([](const auto& r){ return r.d3_axis_cos_e1; })) << ",\n"
        << "    \"R1_ExactCos_E2\": " << jsonStat(col([](const auto& r){ return r.r1_overlap_e2; })) << ",\n"
        << "    \"R1_ExactCos_E3\": " << jsonStat(col([](const auto& r){ return r.r1_overlap_e3; })) << ",\n"
        << "    \"R1_ExactCos_E4\": " << jsonStat(col([](const auto& r){ return r.r1_overlap_e4; })) << ",\n"
        << "    \"R2_DiagAbs_E3\": " << jsonStat(col([](const auto& r){ return r.r2_overlap_e3; })) << "\n"
        << "  },\n"
        << "  \"controls\": {\n"
        << "    \"Depth2World_S1\": " << jsonStat(d2w_s1) << ",\n"
        << "    \"Depth2World_S2\": " << jsonStat(d2w_s2) << ",\n"
        << "    \"Depth2World_SpurS3\": " << jsonStat(d2w_s3) << ",\n"
        << "    \"Null_SpurS1\": " << jsonStat(n_s1) << ",\n"
        << "    \"Null_SpurS2\": " << jsonStat(n_s2) << ",\n"
        << "    \"Null_SpurS3\": " << jsonStat(n_s3) << "\n"
        << "  },\n"
        << std::fixed << std::setprecision(2)
        << "  \"total_wall_ms\": " << total_wall_ms << "\n"
        << "}\n";
    ofs.close();
    std::cout << "Wrote " << out_path << "\n";
    return 0;
}
