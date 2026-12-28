// Campaign 09 Wave 9 — Polar / Procrustes Isometric Parallel Transport Across 20 Eras (I83)
//
// Scientific Discovery Driving Wave 9 (I83):
//   In Wave 8 (I82), recursive gauge shielding worked: transporting Level-2 Q^(2)
//   via R^(1)+ automatically shielded Level-3 Q^(3), and recursive R^(2)+ preserved
//   Level-3 when Level-2 rotated. However, under finite-sample SVD overlap
//   (sigma(R_t) ~ 0.81 < 1), iterating raw pseudoinverse transport (R_t^+)^T Q R_t^+
//   caused exponential scale blowup (7.69x in just 5 noisy steps) and corrupted
//   self-monitored curvature (invertible tau_cum = 0.8090).
//
// Mathematical Hypothesis (I83 — Polar / Procrustes Partial Isometry):
//   Given empirical transition overlap R_t = V_new^T V_old = U Sigma V^T (SVD),
//   define the Polar / Procrustes partial isometry:
//     P_t = U_keep V_keep^T   (retaining singular values sigma_i > sigma_cut = 0.25)
//   so phi_old ≈ P_t^T phi_new, and quadratic forms transform as:
//     Q_new = P_t Q_old P_t^T.
//   Because P_t is a partial isometry (P_t^T P_t = Pi_keep = V_keep V_keep^T,
//   spectral norm <= 1.000):
//     1. Zero exponential scale blowup across T = 20 consecutive eras (665 deg
//        monotone rotation / 700 deg closed loop, ZERO Era-1 raw replay):
//          ||Q_T||_F / ||Q_1||_F <= 1.000 (exact 1.000 on rank-preserving steps!).
//     2. Exact preservation of trace-freeness and Gram matrix of Level-2 basis
//        on orthogonal transitions without emergency renormalization.
//     3. Sharper Grassmannian self-monitored curvature:
//          tau_grass,t = 1 - ||Pi_keep Q_old Pi_keep||_F^2 / ||Q_old||_F^2
//        which stays ~0.0 across invertible 20-era rotations and idle drops, and
//        spikes cleanly on genuine load-bearing subspace loss.
//
// Experimental Protocol (D=64, O(64)-rotated, n=32 paired seeds, M_cap=4, ZERO replay):
//   1. 20-Era Lifelong Marathon (T=20 eras):
//      - Level-1 rotates +35 deg EVERY era (665 deg cumulative by Era 20)
//      - Level-2 rotates +35 deg at Eras 5, 10, 15 (105 deg cumulative)
//      - Novel operator v_new arrives at Era 20 under M_cap=4
//      - 4 arms: POLAR_ISOMETRIC_I83, RAW_PINV_I80, NO_TRANSPORT_NAIVE, FREEZE_AND_APPEND
//      - Reports trajectories at Eras [1, 2, 5, 10, 15, 20]:
//        D2_Retain, D3_Retain, ScaleRatio_Q2, ScaleRatio_Q3, NewCap_E20, IdleRec_E20.
//   2. 20-Era Closed-Loop Holonomy (+35 deg x 10, -35 deg x 10 = 700 deg path):
//      - POLAR_ISOMETRIC_I83 vs RAW_PINV_I80 on identical noisy-SVD bases
//      - 7-regime Grassmannian curvature sweep:
//        invertible_20era, idle_drop, proj_30, proj_45, proj_60, drop_1d, drop_2d
//      - Reports Pearson r(tau_grass, D2_Retain) and r(tau_grass, D3_Retain),
//        plus diagnostic comparisons with forward spectral loss and raw R^+ tau.
//   3. Clean Null Controls (n=32):
//      - PURE_NULL: SpurS1 == SpurS2 == SpurS3 == 0.0000
//      - DEPTH2_ONLY_WORLD: SpurS3 == 0.0000 (0/32 false positives)
//
// Build (CPU, OpenMP, zero CUDA):
//   g++ -O3 -std=c++17 -fopenmp v4/apps/v4_eval_c09_wave9_polar_isometric_20era.cpp \
//     -o /tmp/v4_eval_c09_wave9_polar_isometric_20era

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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
constexpr int T_ERAS = 20;
constexpr int T_LOOP = 20; // 10 steps +35 deg, 10 steps -35 deg (700 deg total path)
constexpr int N_REPORT_ERAS = 6;
constexpr std::array<int, N_REPORT_ERAS> REPORT_IDX = {0, 1, 4, 9, 14, 19}; // Eras 1,2,5,10,15,20

constexpr int N_ERA1 = 360;
constexpr int N_ERA = 320;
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

// Signal amplitudes across 20 eras
constexpr double E1_A1 = 0.90, E1_A2 = 0.90, E1_A3 = 0.90, E1_AIDLE = 1.15;
constexpr double E1_B21 = 1.15, E1_B22 = 0.90;
constexpr double E1_B3 = 1.15;

constexpr double EMID_A1 = 1.00, EMID_A2 = 0.86, EMID_A3 = 0.74, EMID_AIDLE = 1.12;
constexpr double EROT_B21 = 1.20, EROT_B22 = 0.85; // unequal gains so SVD uniquely tracks L2

// Era 20: novel operator arrives with stronger amplitude than load-bearing modes
constexpr double E20_A1 = 0.76, E20_A2 = 0.70, E20_A3 = 0.64, E20_AIDLE = 1.00, E20_ANEW = 1.25;

constexpr double NOISE_STD = 0.14;
constexpr double TRANSPORT_LAM = 1e-3;
constexpr double POLAR_SIGMA_CUT = 0.25;
constexpr double RIDGE_LAM_QUAD = 1e-2;

// Statistical gating (exact rectangular Ginibre/MP edge + held-out cross-cov alignment z)
constexpr double GINIBRE_MULT_S1 = 1.28;
constexpr double GINIBRE_MULT_S2 = 1.45;
constexpr double GINIBRE_MULT_S3 = 1.45;
constexpr double OOF_Z_THRESH_S1 = 3.5;
constexpr double OOF_Z_THRESH_S2 = 5.0;
constexpr double DEFAULT_OOF_Z_THRESH_S3 = 4.8; // Calibrated for 0/32 DEPTH2_ONLY false positives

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
// Polar / Procrustes Isometric Parallel Transport (I83) & Raw Pinv (I80)
// ============================================================================

struct PolarTransport {
    Mat P;             // M_new x M_old: P = U_keep * V_keep^T (partial isometry)
    Mat Pt;            // M_old x M_new: P^T = V_keep * U_keep^T (pullback phi_old ≈ P^T phi_new)
    Mat Pi_keep;       // M_old x M_old: V_keep * V_keep^T (orthogonal projector onto retained subspace)
    int rank_keep = 0;
    std::vector<double> sigmas;
};

PolarTransport computePolarTransport(const Mat& R, double sigma_cut = POLAR_SIGMA_CUT) {
    // R is M_new x M_old such that phi_new ≈ R * phi_old.
    // SVD: R = U Sigma V^T -> P = U_keep V_keep^T, Q_new = P Q_old P^T.
    const int M_new = R.rows;
    const int M_old = R.cols;
    const int K = std::min(M_new, M_old);
    SVDResult svd = computeSVD(R, K);

    PolarTransport pt;
    pt.sigmas = svd.sigma;
    pt.P = Mat(M_new, M_old, 0.0);
    pt.Pt = Mat(M_old, M_new, 0.0);
    pt.Pi_keep = Mat(M_old, M_old, 0.0);

    for (int k = 0; k < K; ++k) {
        if (svd.sigma[k] <= sigma_cut) continue;
        ++pt.rank_keep;
        for (int r = 0; r < M_new; ++r) {
            double urk = svd.U(r, k);
            for (int c = 0; c < M_old; ++c) {
                double vck = svd.V(c, k);
                pt.P(r, c) += urk * vck;
                pt.Pt(c, r) += vck * urk;
            }
        }
        for (int i = 0; i < M_old; ++i) {
            double vik = svd.V(i, k);
            for (int j = 0; j < M_old; ++j) {
                pt.Pi_keep(i, j) += vik * svd.V(j, k);
            }
        }
    }
    return pt;
}

Mat transportQuadWithPolar(const Mat& Q_old, const PolarTransport& pt) {
    // Exact partial-isometry congruence: Q_new = P Q_old P^T (||Q_new||_F <= ||Q_old||_F).
    Mat Q_new = matMul(matMul(pt.P, Q_old), pt.Pt);
    symmetrizeInPlace(Q_new);
    return Q_new;
}

// Grassmannian subspace loss (I83):
//   tau_grass = 1 - ||Pi_keep Q_old Pi_keep||_F^2 / ||Q_old||_F^2
// Zero on invertible rotations (even across 20 eras) and orthogonal idle drops;
// spikes cleanly on genuine load-bearing subspace loss.
double grassmannLossList(const PolarTransport& pt, const std::vector<Mat>& Q_old) {
    double num = 0.0, den = 0.0;
    for (const auto& q : Q_old) {
        Mat qp = matMul(matMul(pt.Pi_keep, q), pt.Pi_keep);
        num += frobNormSq(qp);
        den += frobNormSq(q);
    }
    if (den < 1e-14) return 1.0;
    double ratio = std::min(1.0, std::max(0.0, num / den));
    return 1.0 - ratio;
}

// Forward spectral subspace contraction loss (diagnostic comparison):
//   tau_fwd = 1 - ||R Q_old R^T||_F^2 / ||Q_old||_F^2
// Never uses R^+ (so zero scale explosion), while varying smoothly with angular tilts cos^2(alpha).
double forwardSubspaceLossList(const Mat& R, const std::vector<Mat>& Q_old) {
    Mat Rt = matT(R);
    double num = 0.0, den = 0.0;
    for (const auto& q : Q_old) {
        Mat qr = matMul(matMul(R, q), Rt);
        num += frobNormSq(qr);
        den += frobNormSq(q);
    }
    if (den < 1e-14) return 1.0;
    double ratio = std::min(1.0, std::max(0.0, num / den));
    return 1.0 - ratio;
}

// Raw damped pseudoinverse baseline (Wave 5A/8 law, I80)
Mat dampedPseudoInv(const Mat& R, double lam) {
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

double transportLossListRaw(const Mat& R, const std::vector<Mat>& Q_old, const std::vector<Mat>& Q_new) {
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
    double z_oof = 0.0;
};

struct DiscoveryResult {
    std::vector<DiscoveredOp> ops;
    double max_cand_z = -1e9;
};

DiscoveryResult discoverFactoredOps(
    const std::vector<VecD>& targets,
    const std::vector<std::vector<double>>& feats,
    int max_ops, double ginibre_mult, double oof_z_thresh,
    bool use_rms_cov = false) {
    DiscoveryResult dr;
    if (targets.empty() || feats.empty() || feats[0].empty()) return dr;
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
        double z = splitHalfOOFAlignZ(uA, wA, C_halfB, N - half);
        dr.max_cand_z = std::max(dr.max_cand_z, z);
        if (z < oof_z_thresh) continue;

        DiscoveredOp op;
        op.w.assign(F, 0.0);
        for (int d = 0; d < D; ++d) op.u[d] = svd_full.U(d, k);
        for (int f = 0; f < F; ++f) op.w[f] = svd_full.V(f, k);
        op.u = normalizeD(op.u);
        normalizeInPlace(op.w);
        op.sigma = svd_full.sigma[k];
        op.z_oof = z;
        dr.ops.push_back(std::move(op));
    }
    return dr;
}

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

    auto dr = discoverFactoredOps(Y, x_feats, max_ops, GINIBRE_MULT_S1, OOF_Z_THRESH_S1);
    const auto& ops = dr.ops;
    const int M = static_cast<int>(ops.size());
    Stage1Fit fit;
    fit.V = Mat(D, M, 0.0);
    fit.sigmas.resize(M, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < D; ++d) fit.V(d, m) = ops[m].w[d];
        fit.sigmas[m] = ops[m].sigma;
    }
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
        Mat U_coef = matMul(YP, invertSmall(G));
        for (int i = 0; i < N; ++i) {
            auto phi = projectBasis(X[i], fit.V);
            for (int m = 0; m < M; ++m)
                for (int d = 0; d < D; ++d)
                    fit.residuals[i][d] -= U_coef(d, m) * phi[m];
        }
    }
    return fit;
}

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
    std::vector<Mat> Q_raw;
    std::vector<Mat> Q_norm;
    std::vector<double> sigmas;
    std::vector<double> z_oofs;
    double max_cand_z = -1e9;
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

    auto dr = discoverFactoredOps(R_res, Pstd, max_ops, ginibre_mult, oof_z_thresh, true);
    fit.max_cand_z = dr.max_cand_z;
    fit.residuals = R_res;
    for (const auto& op : dr.ops) {
        Mat Q = fitQuadRidge(Pmat, R_res, op.u, M, RIDGE_LAM_QUAD);
        fit.u_list.push_back(op.u);
        fit.Q_raw.push_back(Q);
        fit.sigmas.push_back(op.sigma);
        fit.z_oofs.push_back(op.z_oof);
    }
    fit.Q_norm = orthonormalizeQBasis(fit.Q_raw);

    for (size_t k = 0; k < fit.u_list.size(); ++k) {
        for (int i = 0; i < N; ++i) {
            double qv = evalCenteredQuad(phis[i], fit.Q_raw[k]);
            for (int d = 0; d < D; ++d) fit.residuals[i][d] -= qv * fit.u_list[k][d];
        }
    }
    return fit;
}

// ============================================================================
// 20-Era Lifelong World & Helpers
// ============================================================================

enum class WorldType { DEPTH3_FULL, DEPTH2_ONLY, NULL_ISOTROPIC };

struct EraData {
    std::vector<VecD> x, d;
};

struct World {
    VecD v1{}, v2{}, v3{}, v_idle{}, v_new{};
    VecD u1{}, u2{}, u3{}, u_idle{}, u_new{};
    VecD u2_1{}, u2_2{}, u3_out{};

    std::array<EraData, T_ERAS> eras;
    std::array<EraData, T_LOOP> loop_eras; // +35 x 10, -35 x 10

    std::vector<VecD> x_test;
    std::vector<VecD> d2_test;
    std::vector<VecD> d3_test;
    std::vector<VecD> d_new_e20_test;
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

// Level-2 rotation step index: 0 for E1..E4, 1 for E5..E9, 2 for E10..E14, 3 for E15..E20
inline int l2StepForEra(int e) {
    if (e < 4) return 0;
    if (e < 9) return 1;
    if (e < 14) return 2;
    return 3;
}

inline bool isL2RotationEra(int e) {
    return (e == 4 || e == 9 || e == 14); // Eras 5, 10, 15 (1-indexed)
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

World generateWorld(uint64_t seed, WorldType type, bool generate_all_eras = true) {
    std::mt19937_64 rng(seed);
    auto b = randOrthonormalBasis(rng, 13);
    World w;
    w.v1 = b[0]; w.v2 = b[1]; w.v3 = b[2]; w.v_idle = b[3]; w.v_new = b[4];
    w.u1 = b[5]; w.u2 = b[6]; w.u3 = b[7]; w.u_idle = b[8]; w.u_new = b[9];
    w.u2_1 = b[10]; w.u2_2 = b[11]; w.u3_out = b[12];

    // Era 1 (always generated)
    w.eras[0] = sampleEra(rng, N_ERA1, type,
                          w.v1, w.v2, w.v3, w.v_idle, nullptr,
                          w.u1, w.u2, w.u3, w.u_idle, nullptr,
                          E1_A1, E1_A2, E1_A3, E1_AIDLE, 0.0,
                          w.u2_1, w.u2_2, E1_B21, E1_B22, 0.0,
                          w.v1, w.v2, w.v3, w.u3_out, E1_B3);

    if (!generate_all_eras) return w;

    // Eras 2..20: +35 deg Level-1 rotation every era (up to 665 deg at Era 20)
    // Level-2 rotates +35 deg at Eras 5, 10, 15; novel v_new arrives at Era 20
    for (int e = 1; e < T_ERAS; ++e) {
        VecD va, vb;
        rotatePair(w.v1, w.v2, static_cast<double>(e) * THETA1_RAD, va, vb);
        int l2_step = l2StepForEra(e);
        double theta_l2 = static_cast<double>(l2_step) * THETA2_RAD;
        double b21 = (l2_step == 0) ? E1_B21 : EROT_B21;
        double b22 = (l2_step == 0) ? E1_B22 : EROT_B22;
        bool is_e20 = (e == T_ERAS - 1);
        w.eras[e] = sampleEra(rng, N_ERA, type,
                              va, vb, w.v3, w.v_idle, is_e20 ? &w.v_new : nullptr,
                              w.u1, w.u2, w.u3, w.u_idle, is_e20 ? &w.u_new : nullptr,
                              is_e20 ? E20_A1 : EMID_A1,
                              is_e20 ? E20_A2 : EMID_A2,
                              is_e20 ? E20_A3 : EMID_A3,
                              is_e20 ? E20_AIDLE : EMID_AIDLE,
                              is_e20 ? E20_ANEW : 0.0,
                              w.u2_1, w.u2_2, b21, b22, theta_l2,
                              w.v1, w.v2, w.v3, w.u3_out, E1_B3);
    }

    // 20-step closed-loop holonomy eras: +35 x 10 (1..10), -35 x 10 (11..20 -> 0 deg)
    for (int t = 0; t < T_LOOP; ++t) {
        int step_k = (t < T_LOOP / 2) ? (t + 1) : (T_LOOP - 1 - t); // 1..10, 9..0
        VecD vl1, vl2;
        rotatePair(w.v1, w.v2, static_cast<double>(step_k) * THETA1_RAD, vl1, vl2);
        w.loop_eras[t] = sampleEra(rng, N_LOOP, type,
                                   vl1, vl2, w.v3, w.v_idle, nullptr,
                                   w.u1, w.u2, w.u3, w.u_idle, nullptr,
                                   EMID_A1, EMID_A2, EMID_A3, EMID_AIDLE, 0.0,
                                   w.u2_1, w.u2_2, E1_B21, E1_B22, 0.0,
                                   w.v1, w.v2, w.v3, w.u3_out, E1_B3);
    }

    // Held-out test split (strictly true Era-1 D2, D3, and Era-20 novel operator)
    w.x_test.resize(N_TEST);
    w.d2_test.resize(N_TEST);
    w.d3_test.resize(N_TEST);
    w.d_new_e20_test.resize(N_TEST);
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
            w.d_new_e20_test[i][k] = E20_ANEW * pnew * w.u_new[k];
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
    return (den > 1e-12 && std::isfinite(den) && std::isfinite(num)) ? (num / den) : 0.0;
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

std::pair<double, double> evalTowerRetention(
    const World& w,
    const Mat& V_curr,
    const std::vector<Mat>& Q2_raw_in_V,
    const std::vector<VecD>& u2_orig,
    const std::vector<Mat>& Q2_norm_curr,
    const Mat& L2_pullback,
    const Mat& Q3_curr,
    const std::vector<VecD>& u3_orig,
    bool use_Q2_raw_direct) {
    if (V_curr.cols == 0 || (Q2_raw_in_V.empty() && Q2_norm_curr.empty())) return {0.0, 0.0};
    std::vector<VecD> pred2(N_TEST), pred3(N_TEST);
    for (int i = 0; i < N_TEST; ++i) {
        auto phi1 = projectBasis(w.x_test[i], V_curr);
        if (use_Q2_raw_direct) {
            for (size_t k = 0; k < Q2_raw_in_V.size() && k < u2_orig.size(); ++k) {
                double qv = evalCenteredQuad(phi1, Q2_raw_in_V[k]);
                for (int d = 0; d < D; ++d) pred2[i][d] += qv * u2_orig[k][d];
            }
        } else if (!Q2_norm_curr.empty() && L2_pullback.rows > 0 &&
                   L2_pullback.cols == static_cast<int>(Q2_norm_curr.size())) {
            auto phi2_curr = evalQBasis(phi1, Q2_norm_curr);
            auto phi2_orig = matVecMul(L2_pullback, phi2_curr);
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

QuadStageFit discoverL2OnEra(const EraData& ed, const Mat& V) {
    auto r1 = computeLinearResidualWithBasis(ed, V);
    std::vector<std::vector<double>> phis(ed.x.size());
    for (size_t i = 0; i < ed.x.size(); ++i) phis[i] = projectBasis(ed.x[i], V);
    return fitQuadStage(phis, r1, MAX_STAGE2_OPS, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
}

int findNovelCol(const Mat& V_prev, const Mat& V_cand) {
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
    return novel_col;
}

int chooseEvictPolar(const Mat& V_prev, const Mat& V_cand, const std::vector<Mat>& Q2_prev) {
    if (V_cand.cols <= M_CAP) return -1;
    int novel_col = findNovelCol(V_prev, V_cand);
    int best_drop = -1;
    double best_loss = 1e18;
    for (int drop = 0; drop < V_cand.cols; ++drop) {
        if (drop == novel_col) continue;
        Mat V_sub = removeColumn(V_cand, drop);
        Mat R = computeR_fromBasis(V_prev, V_sub);
        PolarTransport pt = computePolarTransport(R, POLAR_SIGMA_CUT);
        double loss = grassmannLossList(pt, Q2_prev);
        // Tie-break using forward spectral loss when Grassmannian loss is ~equal
        double tie = forwardSubspaceLossList(R, Q2_prev);
        double score = loss + 1e-3 * tie;
        if (score < best_loss) {
            best_loss = score;
            best_drop = drop;
        }
    }
    return best_drop;
}

int chooseEvictRawPinv(const Mat& V_prev, const Mat& V_cand, const std::vector<Mat>& Q2_prev) {
    if (V_cand.cols <= M_CAP) return -1;
    int novel_col = findNovelCol(V_prev, V_cand);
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
        double loss = transportLossListRaw(R, Q2_prev, Q_new);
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

Mat adaptQuadNaive(const Mat& Q, int M) {
    Mat out(M, M, 0.0);
    int k = std::min(M, Q.rows);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j)
            out(i, j) = Q(i, j);
    return out;
}

// Perturbation regimes for 20-era closed-loop curvature sweep
// 0=invertible_20era, 1=idle_drop, 2=proj_30, 3=proj_45, 4=proj_60, 5=drop_1d, 6=drop_2d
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
    if (regime == 1) return removeColumn(V_full, findClosestCol(v_idle));
    if (regime == 5) return removeColumn(V_full, findClosestCol(v1));
    if (regime == 6) {
        int c1 = findClosestCol(v1);
        Mat V1 = removeColumn(V_full, c1);
        int best = 0;
        double best_c = -1.0;
        for (int m = 0; m < V1.cols; ++m) {
            double p = 0.0;
            for (int d = 0; d < D; ++d) p += v2[d] * V1(d, m);
            if (std::abs(p) > best_c) { best_c = std::abs(p); best = m; }
        }
        return removeColumn(V1, best);
    }
    double alpha_deg = (regime == 2) ? 30.0 : (regime == 3 ? 45.0 : 60.0);
    double alpha = alpha_deg * PI / 180.0;
    int c1 = findClosestCol(v1);
    VecD col_v1{};
    for (int d = 0; d < D; ++d) col_v1[d] = V_full(d, c1);
    VecD orth{};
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
    VecD tilted = normalizeD(linComb(std::cos(alpha), col_v1, std::sin(alpha), orth));
    for (int d = 0; d < D; ++d) V_pert(d, c1) = tilted[d];
    return V_pert;
}

// ============================================================================
// Statistics & JSON Helpers
// ============================================================================

struct StatSummary {
    double mean = 0.0;
    double std = 0.0;
    double min_v = 0.0;
    double max_v = 0.0;
};

StatSummary summarize(const std::vector<double>& vals) {
    StatSummary s;
    if (vals.empty()) return s;
    s.min_v = vals[0];
    s.max_v = vals[0];
    double sum = 0.0;
    for (double v : vals) {
        sum += v;
        if (v < s.min_v) s.min_v = v;
        if (v > s.max_v) s.max_v = v;
    }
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

std::string jsonStat(const StatSummary& s, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec)
        << "{\"mean\": " << s.mean << ", \"std\": " << s.std << "}";
    return oss.str();
}

struct SeedResult {
    // 4 arms: 0=POLAR_ISOMETRIC_I83, 1=RAW_PINV_I80, 2=NO_TRANSPORT_NAIVE, 3=FREEZE_AND_APPEND
    double d2_ret[4][N_REPORT_ERAS]{};
    double d3_ret[4][N_REPORT_ERAS]{};
    double scale_q2[4][N_REPORT_ERAS]{};
    double scale_q3[4][N_REPORT_ERAS]{};
    double new_cap_e20[4]{};
    double idle_rec_e20[4]{};
    double arm_wall_ms[4]{};

    double s1_ops_e1 = 0, s2_ops_e1 = 0, s3_ops_e1 = 0;
    double d2_axis_cos_e1 = 0, d3_axis_cos_e1 = 0;
    double s3_max_z_full = 0, s3_max_z_d2w = 0, s3_max_z_null = 0;
    double polar_ortho_err = 0, polar_contract_viol = 0, polar_equiv_err = 0;
    double polar_tau_grass_e1_to_e20 = 0;
    double raw_pinv_tau_e1_to_e20 = 0;
    double polar_tau_grass_e1_to_e19 = 0;

    // 20-step closed-loop holonomy (10x +35 deg, 10x -35 deg)
    double hol_polar_dir = 0, hol_polar_scale = 1, hol_polar_d2_drop = 0, hol_polar_d3_drop = 0;
    double hol_raw_dir = 0, hol_raw_scale = 1, hol_raw_d2_drop = 0, hol_raw_d3_drop = 0;
    double hol_exact_inv = 0, hol_exact_lossy = 0, hol_exact_scale = 1;

    // 7-regime curvature sweep (noisy 20-step loop)
    double sweep_tau_grass[7]{};
    double sweep_tau_fwd[7]{};
    double sweep_tau_raw[7]{};
    double sweep_d2_polar[7]{};
    double sweep_d3_polar[7]{};
    double sweep_d2_raw[7]{};
    double sweep_d3_raw[7]{};

    // Null controls
    double d2w_s1 = 0, d2w_s2 = 0, d2w_s3 = 0;
    double null_s1 = 0, null_s2 = 0, null_s3 = 0;
};

SeedResult runSeed(int s, double oof_z_s3) {
    SeedResult sr;
    const uint64_t world_seed = 0xC0909000ULL + static_cast<uint64_t>(s) * 9973ULL;
    World w = generateWorld(world_seed, WorldType::DEPTH3_FULL, true);

    // ------------------------------------------------------------------------
    // Shared Era-1 discovery
    // ------------------------------------------------------------------------
    auto t0 = std::chrono::steady_clock::now();
    Stage1Fit s1_e1 = fitStage1(w.eras[0].x, w.eras[0].d, M_CAP);
    Mat V_e1 = s1_e1.V;
    std::vector<std::vector<double>> phi1_e1(N_ERA1);
    for (int i = 0; i < N_ERA1; ++i) phi1_e1[i] = projectBasis(w.eras[0].x[i], V_e1);
    QuadStageFit s2_e1 = fitQuadStage(phi1_e1, s1_e1.residuals, MAX_STAGE2_OPS, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
    std::vector<std::vector<double>> phi2_e1(N_ERA1);
    for (int i = 0; i < N_ERA1; ++i) phi2_e1[i] = evalQBasis(phi1_e1[i], s2_e1.Q_norm);
    QuadStageFit s3_e1 = fitQuadStage(phi2_e1, s2_e1.residuals, MAX_STAGE3_OPS, GINIBRE_MULT_S3, oof_z_s3);
    double e1_disc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    sr.s1_ops_e1 = static_cast<double>(V_e1.cols);
    sr.s2_ops_e1 = static_cast<double>(s2_e1.u_list.size());
    sr.s3_ops_e1 = static_cast<double>(s3_e1.u_list.size());
    sr.s3_max_z_full = s3_e1.max_cand_z;
    sr.d2_axis_cos_e1 = 0.5 * (bestAxisCos(w.u2_1, s2_e1.u_list) + bestAxisCos(w.u2_2, s2_e1.u_list));
    sr.d3_axis_cos_e1 = bestAxisCos(w.u3_out, s3_e1.u_list);

    Mat Q3_e1 = s3_e1.Q_raw.empty() ? Mat() : s3_e1.Q_raw[0];
    std::vector<VecD> u2_orig = s2_e1.u_list;
    std::vector<VecD> u3_orig = s3_e1.u_list;
    std::vector<double> s2_gain(s2_e1.Q_raw.size(), 1.0);
    for (size_t k = 0; k < s2_e1.Q_raw.size(); ++k) {
        if (k < s2_e1.Q_norm.size()) s2_gain[k] = 2.0 * frobInner(s2_e1.Q_raw[k], s2_e1.Q_norm[k]);
    }
    Mat L2_id(static_cast<int>(s2_e1.Q_norm.size()), static_cast<int>(s2_e1.Q_norm.size()), 0.0);
    for (int k = 0; k < L2_id.rows; ++k) L2_id(k, k) = s2_gain[k];

    auto e1_ret = evalTowerRetention(w, V_e1, s2_e1.Q_raw, u2_orig, s2_e1.Q_norm, L2_id, Q3_e1, u3_orig, true);
    for (int a = 0; a < 4; ++a) {
        sr.d2_ret[a][0] = e1_ret.first;
        sr.d3_ret[a][0] = e1_ret.second;
        sr.scale_q2[a][0] = 1.0;
        sr.scale_q3[a][0] = 1.0;
    }

    // Shared Stage-1 discovery across Eras 2..20 (ZERO Era-1 raw replay)
    std::array<Stage1Fit, T_ERAS> s1_eras;
    s1_eras[0] = s1_e1;
    for (int e = 1; e < T_ERAS; ++e) {
        int max_ops = (e == T_ERAS - 1) ? MAX_STAGE1_OPS : M_CAP;
        s1_eras[e] = fitStage1(w.eras[e].x, w.eras[e].d, max_ops);
    }

    // Helper: check if era index e is in REPORT_IDX
    auto reportSlot = [](int e) -> int {
        for (int idx = 0; idx < N_REPORT_ERAS; ++idx) {
            if (REPORT_IDX[idx] == e) return idx;
        }
        return -1;
    };

    // ========================================================================
    // ARM 0: POLAR_ISOMETRIC_I83
    // ========================================================================
    {
        auto ta = std::chrono::steady_clock::now();
        Mat V_prev = V_e1;
        std::vector<Mat> Q2_raw_cur = s2_e1.Q_raw;
        std::vector<Mat> Q2_norm_cur = s2_e1.Q_norm;
        std::vector<Mat> Q2_tracked = s2_e1.Q_norm; // continuously transported, NEVER renormalized
        Mat Q3_cur = Q3_e1;
        Mat L2_pull = L2_id;
        bool use_q2_raw = true;
        double tau_grass_surv = 1.0;
        double max_ortho_err = 0.0, max_viol = 0.0, max_equiv_err = 0.0;

        for (int e = 1; e < T_ERAS; ++e) {
            Mat V_cur = s1_eras[e].V;
            if (e == T_ERAS - 1) {
                int drop_col = chooseEvictPolar(V_prev, V_cur, Q2_norm_cur);
                sr.idle_rec_e20[0] = isIdleDropped(V_cur, drop_col, w.v_idle);
                if (drop_col >= 0) V_cur = removeColumn(V_cur, drop_col);
                sr.new_cap_e20[0] = subspaceCaptureCos(w.v_new, V_cur);
            }

            Mat R1 = computeR_fromBasis(V_prev, V_cur);
            PolarTransport P1 = computePolarTransport(R1, POLAR_SIGMA_CUT);

            // Algebraic sanity checks: P^T P == Pi_keep and ||P Q P^T||_F <= ||Q||_F
            Mat PtP_err = matSub(matMul(P1.Pt, P1.P), P1.Pi_keep);
            max_ortho_err = std::max(max_ortho_err, frobNorm(PtP_err));

            double tau_step = grassmannLossList(P1, Q2_tracked);
            tau_grass_surv *= (1.0 - tau_step);

            std::vector<Mat> Q2_tracked_next;
            Q2_tracked_next.reserve(Q2_tracked.size());
            for (const auto& q : Q2_tracked) {
                Mat qn = transportQuadWithPolar(q, P1);
                double viol = std::max(0.0, frobNorm(qn) - frobNorm(q));
                max_viol = std::max(max_viol, viol);
                Q2_tracked_next.push_back(std::move(qn));
            }
            Q2_tracked = std::move(Q2_tracked_next);

            std::vector<Mat> Q2_norm_next;
            Q2_norm_next.reserve(Q2_norm_cur.size());
            for (const auto& q : Q2_norm_cur) Q2_norm_next.push_back(transportQuadWithPolar(q, P1));
            std::vector<Mat> Q2_raw_next;
            if (use_q2_raw) {
                Q2_raw_next.reserve(Q2_raw_cur.size());
                for (const auto& q : Q2_raw_cur) Q2_raw_next.push_back(transportQuadWithPolar(q, P1));
            }

            if (isL2RotationEra(e)) {
                // Re-discover rotated Level-2 basis from current era data only
                QuadStageFit s2_cur = discoverL2OnEra(w.eras[e], V_cur);
                if (!s2_cur.Q_norm.empty()) {
                    // Exact polar transport preserves trace-freeness & orthonormality
                    Mat R2 = computeR2_fromQBasis(Q2_norm_next, s2_cur.Q_norm);
                    PolarTransport P2 = computePolarTransport(R2, POLAR_SIGMA_CUT);
                    if (Q3_cur.rows > 0 && P2.P.cols == Q3_cur.rows) {
                        double tau_l2 = grassmannLossList(P2, {Q3_cur});
                        tau_grass_surv *= (1.0 - tau_l2);
                        Q3_cur = transportQuadWithPolar(Q3_cur, P2);
                    }
                    if (L2_pull.cols == P2.Pt.rows) {
                        L2_pull = matMul(L2_pull, P2.Pt);
                    }
                    Q2_norm_cur = std::move(s2_cur.Q_norm);
                    use_q2_raw = false;
                } else {
                    Q2_norm_cur = std::move(Q2_norm_next);
                }
            } else {
                Q2_norm_cur = std::move(Q2_norm_next);
                if (use_q2_raw) Q2_raw_cur = std::move(Q2_raw_next);
            }

            if (e == T_ERAS - 2) sr.polar_tau_grass_e1_to_e19 = 1.0 - tau_grass_surv;
            // Equivalence check on Era 2 using exact test vector
            if (e == 1 && !Q2_tracked.empty() && !s2_e1.Q_norm.empty()) {
                auto phi_o = projectBasis(w.x_test[0], V_prev);
                auto phi_n = matVecMul(P1.P, phi_o);
                double vo = evalCenteredQuad(phi_o, s2_e1.Q_norm[0]);
                double vn = evalCenteredQuad(phi_n, Q2_tracked[0]);
                max_equiv_err = std::max(max_equiv_err, std::abs(vo - vn));
            }

            V_prev = V_cur;
            int rs = reportSlot(e);
            if (rs >= 0) {
                auto ret = evalTowerRetention(w, V_cur, Q2_raw_cur, u2_orig, Q2_norm_cur, L2_pull, Q3_cur, u3_orig, use_q2_raw);
                sr.d2_ret[0][rs] = ret.first;
                sr.d3_ret[0][rs] = ret.second;
                sr.scale_q2[0][rs] = meanNormRatioList(s2_e1.Q_norm, Q2_tracked);
                sr.scale_q3[0][rs] = (Q3_e1.rows > 0 && Q3_cur.rows > 0)
                                         ? meanNormRatioList({Q3_e1}, {Q3_cur})
                                         : 1.0;
            }
        }
        sr.polar_ortho_err = max_ortho_err;
        sr.polar_contract_viol = max_viol;
        sr.polar_equiv_err = max_equiv_err;
        sr.polar_tau_grass_e1_to_e20 = 1.0 - tau_grass_surv;
        sr.arm_wall_ms[0] = e1_disc_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    }

    // ========================================================================
    // ARM 1: RAW_PINV_I80 (Wave 5A/8 damped pseudoinverse law)
    // ========================================================================
    {
        auto ta = std::chrono::steady_clock::now();
        Mat V_prev = V_e1;
        std::vector<Mat> Q2_raw_cur = s2_e1.Q_raw;
        std::vector<Mat> Q2_norm_cur = s2_e1.Q_norm;
        std::vector<Mat> Q2_tracked = s2_e1.Q_norm; // continuously transported, NEVER renormalized
        Mat Q3_cur = Q3_e1;
        Mat L2_pull = L2_id;
        bool use_q2_raw = true;
        double tau_raw_surv = 1.0;

        for (int e = 1; e < T_ERAS; ++e) {
            Mat V_cur = s1_eras[e].V;
            if (e == T_ERAS - 1) {
                int drop_col = chooseEvictRawPinv(V_prev, V_cur, Q2_norm_cur);
                sr.idle_rec_e20[1] = isIdleDropped(V_cur, drop_col, w.v_idle);
                if (drop_col >= 0) V_cur = removeColumn(V_cur, drop_col);
                sr.new_cap_e20[1] = subspaceCaptureCos(w.v_new, V_cur);
            }

            Mat R1 = computeR_fromBasis(V_prev, V_cur);
            Mat R1p = dampedPseudoInv(R1, TRANSPORT_LAM);

            std::vector<Mat> Q2_tracked_next;
            Q2_tracked_next.reserve(Q2_tracked.size());
            for (const auto& q : Q2_tracked) Q2_tracked_next.push_back(transportQuadWithRplus(q, R1p));
            tau_raw_surv *= (1.0 - transportLossListRaw(R1, Q2_tracked, Q2_tracked_next));
            Q2_tracked = std::move(Q2_tracked_next);

            std::vector<Mat> Q2_norm_next;
            Q2_norm_next.reserve(Q2_norm_cur.size());
            for (const auto& q : Q2_norm_cur) Q2_norm_next.push_back(transportQuadWithRplus(q, R1p));
            std::vector<Mat> Q2_raw_next;
            if (use_q2_raw) {
                Q2_raw_next.reserve(Q2_raw_cur.size());
                for (const auto& q : Q2_raw_cur) Q2_raw_next.push_back(transportQuadWithRplus(q, R1p));
            }

            if (isL2RotationEra(e)) {
                QuadStageFit s2_cur = discoverL2OnEra(w.eras[e], V_cur);
                if (!s2_cur.Q_norm.empty()) {
                    // Wave 8 normalized copy so R2 doesn't instantaneously overflow on scale blowup
                    std::vector<Mat> Q2_unit = orthonormalizeQBasis(Q2_norm_next);
                    Mat R2 = computeR2_fromQBasis(Q2_unit, s2_cur.Q_norm);
                    Mat R2p = dampedPseudoInv(R2, TRANSPORT_LAM);
                    if (Q3_cur.rows > 0 && R2p.rows == Q3_cur.rows) {
                        Mat Q3_next = transportQuadWithRplus(Q3_cur, R2p);
                        tau_raw_surv *= (1.0 - transportLossListRaw(R2, {Q3_cur}, {Q3_next}));
                        Q3_cur = std::move(Q3_next);
                    }
                    if (L2_pull.cols == R2p.rows) {
                        L2_pull = matMul(L2_pull, R2p);
                    }
                    Q2_norm_cur = std::move(s2_cur.Q_norm);
                    use_q2_raw = false;
                } else {
                    Q2_norm_cur = std::move(Q2_norm_next);
                }
            } else {
                Q2_norm_cur = std::move(Q2_norm_next);
                if (use_q2_raw) Q2_raw_cur = std::move(Q2_raw_next);
            }

            V_prev = V_cur;
            int rs = reportSlot(e);
            if (rs >= 0) {
                auto ret = evalTowerRetention(w, V_cur, Q2_raw_cur, u2_orig, Q2_norm_cur, L2_pull, Q3_cur, u3_orig, use_q2_raw);
                sr.d2_ret[1][rs] = ret.first;
                sr.d3_ret[1][rs] = ret.second;
                sr.scale_q2[1][rs] = meanNormRatioList(s2_e1.Q_norm, Q2_tracked);
                sr.scale_q3[1][rs] = (Q3_e1.rows > 0 && Q3_cur.rows > 0)
                                         ? meanNormRatioList({Q3_e1}, {Q3_cur})
                                         : 1.0;
            }
        }
        sr.raw_pinv_tau_e1_to_e20 = 1.0 - tau_raw_surv;
        sr.arm_wall_ms[1] = e1_disc_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    }

    // ========================================================================
    // ARM 2: NO_TRANSPORT_NAIVE
    // ========================================================================
    {
        auto ta = std::chrono::steady_clock::now();
        for (int idx = 1; idx < N_REPORT_ERAS; ++idx) {
            int e = REPORT_IDX[idx];
            Mat V_cur = s1_eras[e].V;
            if (e == T_ERAS - 1) {
                int drop_naive = (V_cur.cols > M_CAP) ? chooseEvictMinSigma(s1_eras[e].sigmas) : -1;
                sr.idle_rec_e20[2] = isIdleDropped(V_cur, drop_naive, w.v_idle);
                if (drop_naive >= 0) V_cur = removeColumn(V_cur, drop_naive);
                sr.new_cap_e20[2] = subspaceCaptureCos(w.v_new, V_cur);
            }
            std::vector<Mat> Q2_r, Q2_n;
            for (const auto& q : s2_e1.Q_raw) Q2_r.push_back(adaptQuadNaive(q, V_cur.cols));
            for (const auto& q : s2_e1.Q_norm) Q2_n.push_back(adaptQuadNaive(q, V_cur.cols));
            auto ret = evalTowerRetention(w, V_cur, Q2_r, u2_orig, Q2_n, L2_id, Q3_e1, u3_orig, true);
            sr.d2_ret[2][idx] = ret.first;
            sr.d3_ret[2][idx] = ret.second;
            sr.scale_q2[2][idx] = 1.0;
            sr.scale_q3[2][idx] = 1.0;
        }
        sr.arm_wall_ms[2] = e1_disc_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    }

    // ========================================================================
    // ARM 3: FREEZE_AND_APPEND (frozen Era-1 basis -> Era-20 ossification)
    // ========================================================================
    {
        auto ta = std::chrono::steady_clock::now();
        for (int idx = 1; idx < N_REPORT_ERAS; ++idx) {
            sr.d2_ret[3][idx] = e1_ret.first;
            sr.d3_ret[3][idx] = e1_ret.second;
            sr.scale_q2[3][idx] = 1.0;
            sr.scale_q3[3][idx] = 1.0;
        }
        sr.idle_rec_e20[3] = 0.0;
        sr.new_cap_e20[3] = subspaceCaptureCos(w.v_new, V_e1);
        sr.arm_wall_ms[3] = e1_disc_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    }

    // ========================================================================
    // 20-Era Closed-Loop Holonomy (+35 deg x 10, -35 deg x 10 = 700 deg path)
    // ========================================================================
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

    // Exact-frame 20-step loop check (invertible vs drop_1d)
    for (int mode = 0; mode < 2; ++mode) {
        Mat V_prev = V_e1;
        std::vector<Mat> Qn = s2_e1.Q_norm;
        for (int t = 0; t < T_LOOP; ++t) {
            int step_k = (t < T_LOOP / 2) ? (t + 1) : (T_LOOP - 1 - t);
            Mat V_t = buildRotatedV(V_e1, static_cast<double>(step_k) * THETA1_RAD);
            if (mode == 1 && t == 9) V_t = perturbBasisForRegime(V_t, w.v1, w.v2, w.v_idle, 5);
            Mat R = computeR_fromBasis(V_prev, V_t);
            PolarTransport P = computePolarTransport(R, POLAR_SIGMA_CUT);
            std::vector<Mat> Qn_next;
            for (const auto& q : Qn) Qn_next.push_back(transportQuadWithPolar(q, P));
            V_prev = V_t;
            Qn = std::move(Qn_next);
        }
        if (mode == 0) {
            sr.hol_exact_inv = relativeDirDriftList(s2_e1.Q_norm, Qn);
            sr.hol_exact_scale = meanNormRatioList(s2_e1.Q_norm, Qn);
        } else {
            sr.hol_exact_lossy = relativeDirDriftList(s2_e1.Q_norm, Qn);
        }
    }

    // Noisy-SVD 20-step loop & 7-regime Grassmannian curvature sweep
    std::array<Mat, T_LOOP> V_loop;
    for (int t = 0; t < T_LOOP; ++t) {
        V_loop[t] = fitStage1(w.loop_eras[t].x, w.loop_eras[t].d, M_CAP).V;
    }

    for (int regime = 0; regime < 7; ++regime) {
        // Polar Isometry (I83)
        Mat Vp_prev = V_e1;
        std::vector<Mat> Qp_raw = s2_e1.Q_raw;
        std::vector<Mat> Qp_norm = s2_e1.Q_norm;
        double tau_g_surv = 1.0;
        double tau_f_surv = 1.0;

        // Raw Pseudoinverse (I80)
        Mat Vr_prev = V_e1;
        std::vector<Mat> Qr_raw = s2_e1.Q_raw;
        std::vector<Mat> Qr_norm = s2_e1.Q_norm;
        double tau_r_surv = 1.0;

        for (int t = 0; t < T_LOOP; ++t) {
            Mat V_t = (t == 9) ? perturbBasisForRegime(V_loop[t], w.v1, w.v2, w.v_idle, regime)
                               : V_loop[t];

            // Polar step
            Mat Rp = computeR_fromBasis(Vp_prev, V_t);
            PolarTransport P = computePolarTransport(Rp, POLAR_SIGMA_CUT);
            tau_g_surv *= (1.0 - grassmannLossList(P, Qp_norm));
            tau_f_surv *= (1.0 - forwardSubspaceLossList(Rp, Qp_norm));
            std::vector<Mat> Qp_raw_n, Qp_norm_n;
            for (const auto& q : Qp_raw) Qp_raw_n.push_back(transportQuadWithPolar(q, P));
            for (const auto& q : Qp_norm) Qp_norm_n.push_back(transportQuadWithPolar(q, P));
            Vp_prev = V_t;
            Qp_raw = std::move(Qp_raw_n);
            Qp_norm = std::move(Qp_norm_n);

            // Raw pinv step
            Mat Rr = computeR_fromBasis(Vr_prev, V_t);
            Mat Rr_inv = dampedPseudoInv(Rr, TRANSPORT_LAM);
            std::vector<Mat> Qr_raw_n, Qr_norm_n;
            for (const auto& q : Qr_raw) Qr_raw_n.push_back(transportQuadWithRplus(q, Rr_inv));
            for (const auto& q : Qr_norm) Qr_norm_n.push_back(transportQuadWithRplus(q, Rr_inv));
            tau_r_surv *= (1.0 - transportLossListRaw(Rr, Qr_norm, Qr_norm_n));
            Vr_prev = V_t;
            Qr_raw = std::move(Qr_raw_n);
            Qr_norm = std::move(Qr_norm_n);
        }

        // Close loop back to exact V_e1 frame
        Mat Rp_close = computeR_fromBasis(Vp_prev, V_e1);
        PolarTransport P_close = computePolarTransport(Rp_close, POLAR_SIGMA_CUT);
        tau_g_surv *= (1.0 - grassmannLossList(P_close, Qp_norm));
        tau_f_surv *= (1.0 - forwardSubspaceLossList(Rp_close, Qp_norm));
        std::vector<Mat> Qp_raw_end, Qp_norm_end;
        for (const auto& q : Qp_raw) Qp_raw_end.push_back(transportQuadWithPolar(q, P_close));
        for (const auto& q : Qp_norm) Qp_norm_end.push_back(transportQuadWithPolar(q, P_close));

        Mat Rr_close = computeR_fromBasis(Vr_prev, V_e1);
        Mat Rr_close_inv = dampedPseudoInv(Rr_close, TRANSPORT_LAM);
        std::vector<Mat> Qr_raw_end, Qr_norm_end;
        for (const auto& q : Qr_raw) Qr_raw_end.push_back(transportQuadWithRplus(q, Rr_close_inv));
        for (const auto& q : Qr_norm) Qr_norm_end.push_back(transportQuadWithRplus(q, Rr_close_inv));
        tau_r_surv *= (1.0 - transportLossListRaw(Rr_close, Qr_norm, Qr_norm_end));

        auto ret_p = evalTowerRetention(w, V_e1, Qp_raw_end, u2_orig, Qp_norm_end, L2_id, Q3_e1, u3_orig, true);
        auto ret_r = evalTowerRetention(w, V_e1, Qr_raw_end, u2_orig, Qr_norm_end, L2_id, Q3_e1, u3_orig, true);

        sr.sweep_tau_grass[regime] = 1.0 - tau_g_surv;
        sr.sweep_tau_fwd[regime] = 1.0 - tau_f_surv;
        sr.sweep_tau_raw[regime] = 1.0 - tau_r_surv;
        sr.sweep_d2_polar[regime] = ret_p.first;
        sr.sweep_d3_polar[regime] = ret_p.second;
        sr.sweep_d2_raw[regime] = ret_r.first;
        sr.sweep_d3_raw[regime] = ret_r.second;

        if (regime == 0) {
            sr.hol_polar_dir = relativeDirDriftList(s2_e1.Q_norm, Qp_norm_end);
            sr.hol_polar_scale = meanNormRatioList(s2_e1.Q_norm, Qp_norm_end);
            sr.hol_polar_d2_drop = e1_ret.first - ret_p.first;
            sr.hol_polar_d3_drop = e1_ret.second - ret_p.second;

            sr.hol_raw_dir = relativeDirDriftList(s2_e1.Q_norm, Qr_norm_end);
            sr.hol_raw_scale = meanNormRatioList(s2_e1.Q_norm, Qr_norm_end);
            sr.hol_raw_d2_drop = e1_ret.first - ret_r.first;
            sr.hol_raw_d3_drop = e1_ret.second - ret_r.second;
        }
    }

    // ========================================================================
    // Null Controls (calibrated Stage-3 z_OOF threshold)
    // ========================================================================
    {
        World w2 = generateWorld(world_seed ^ 0x5555ULL, WorldType::DEPTH2_ONLY, false);
        Stage1Fit f1 = fitStage1(w2.eras[0].x, w2.eras[0].d, M_CAP);
        std::vector<std::vector<double>> p1(N_ERA1);
        for (int i = 0; i < N_ERA1; ++i) p1[i] = projectBasis(w2.eras[0].x[i], f1.V);
        QuadStageFit f2 = fitQuadStage(p1, f1.residuals, MAX_STAGE2_OPS, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
        std::vector<std::vector<double>> p2(N_ERA1);
        for (int i = 0; i < N_ERA1; ++i) p2[i] = evalQBasis(p1[i], f2.Q_norm);
        QuadStageFit f3 = fitQuadStage(p2, f2.residuals, MAX_STAGE3_OPS, GINIBRE_MULT_S3, oof_z_s3);
        sr.d2w_s1 = static_cast<double>(f1.V.cols);
        sr.d2w_s2 = static_cast<double>(f2.u_list.size());
        sr.d2w_s3 = static_cast<double>(f3.u_list.size());
        sr.s3_max_z_d2w = f3.max_cand_z;
    }
    {
        World wn = generateWorld(world_seed ^ 0x6666ULL, WorldType::NULL_ISOTROPIC, false);
        Stage1Fit f1 = fitStage1(wn.eras[0].x, wn.eras[0].d, M_CAP);
        sr.null_s1 = static_cast<double>(f1.V.cols);
        sr.s3_max_z_null = -1e9;
        if (f1.V.cols > 0) {
            std::vector<std::vector<double>> p1(N_ERA1);
            for (int i = 0; i < N_ERA1; ++i) p1[i] = projectBasis(wn.eras[0].x[i], f1.V);
            QuadStageFit f2 = fitQuadStage(p1, f1.residuals, MAX_STAGE2_OPS, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
            sr.null_s2 = static_cast<double>(f2.u_list.size());
            if (!f2.Q_norm.empty()) {
                std::vector<std::vector<double>> p2(N_ERA1);
                for (int i = 0; i < N_ERA1; ++i) p2[i] = evalQBasis(p1[i], f2.Q_norm);
                QuadStageFit f3 = fitQuadStage(p2, f2.residuals, MAX_STAGE3_OPS, GINIBRE_MULT_S3, oof_z_s3);
                sr.null_s3 = static_cast<double>(f3.u_list.size());
                sr.s3_max_z_null = f3.max_cand_z;
            }
        }
    }

    return sr;
}

} // namespace

int main(int argc, char** argv) {
    double oof_z_s3 = DEFAULT_OOF_Z_THRESH_S3;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--z-s3") oof_z_s3 = std::stod(argv[i + 1]);
    }

    auto t0_all = std::chrono::steady_clock::now();

    const char* ARM_NAMES[4] = {
        "POLAR_ISOMETRIC_I83",
        "RAW_PINV_I80",
        "NO_TRANSPORT_NAIVE",
        "FREEZE_AND_APPEND"
    };
    const char* REGIME_NAMES[7] = {
        "invertible_20era", "idle_drop", "proj_30", "proj_45", "proj_60", "drop_1d", "drop_2d"
    };
    const int ERA_LABELS[N_REPORT_ERAS] = {1, 2, 5, 10, 15, 20};

    std::cout << "=== Campaign 09 Wave 9: Polar/Procrustes Isometric Transport Across 20 Eras (I83) ===\n";
    std::cout << "D=" << D << ", n_seeds=" << NUM_SEEDS
              << ", T_eras=" << T_ERAS
              << ", M_cap=" << M_CAP
              << ", sigma_cut=" << POLAR_SIGMA_CUT
              << ", theta1=" << THETA1_DEG << " deg/era (665 deg cum)"
              << ", L2_rot=E5/E10/E15 (+35 deg each)"
              << ", z_OOF_S3=" << oof_z_s3;
#ifdef _OPENMP
    std::cout << ", omp_threads=" << omp_get_max_threads();
#endif
    std::cout << "\n\n";

    std::vector<SeedResult> results(NUM_SEEDS);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < NUM_SEEDS; ++s) {
        results[s] = runSeed(s, oof_z_s3);
    }

    double total_wall_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0_all).count();

    auto col = [&](auto fn) {
        std::vector<double> v;
        v.reserve(NUM_SEEDS);
        for (const auto& r : results) v.push_back(fn(r));
        return summarize(v);
    };

    std::cout << std::fixed << std::setprecision(4);
    auto ortho_err = col([](const auto& r){ return r.polar_ortho_err; });
    auto viol_err = col([](const auto& r){ return r.polar_contract_viol; });
    auto eq_err = col([](const auto& r){ return r.polar_equiv_err; });
    std::cout << "Algebraic Sanity & Era-1 Discovery:\n"
              << "  Ops E1 (S1/S2/S3): " << col([](const auto& r){ return r.s1_ops_e1; }).mean
              << " / " << col([](const auto& r){ return r.s2_ops_e1; }).mean
              << " / " << col([](const auto& r){ return r.s3_ops_e1; }).mean
              << " | D2Axis=" << col([](const auto& r){ return r.d2_axis_cos_e1; }).mean
              << " | D3Axis=" << col([](const auto& r){ return r.d3_axis_cos_e1; }).mean << "\n"
              << "  Polar max||P^TP - Pi||_F=" << std::scientific << std::setprecision(2) << ortho_err.max_v
              << " | max(||PQP^T||-||Q||)=" << viol_err.max_v
              << " | max|phi^TQP - phi0^TQ0|=" << eq_err.max_v << std::fixed << std::setprecision(4) << "\n\n";

    std::cout << "20-Era Lifelong Marathon (checkpoints E1, E2, E5, E10, E15, E20; ZERO replay):\n";
    for (int a = 0; a < 4; ++a) {
        std::cout << "  " << ARM_NAMES[a] << ":\n";
        std::cout << "    D2_Retain:  [";
        for (int i = 0; i < N_REPORT_ERAS; ++i)
            std::cout << (i ? ", " : "") << col([=](const auto& r){ return r.d2_ret[a][i]; }).mean;
        std::cout << "]\n    D3_Retain:  [";
        for (int i = 0; i < N_REPORT_ERAS; ++i)
            std::cout << (i ? ", " : "") << col([=](const auto& r){ return r.d3_ret[a][i]; }).mean;
        std::cout << "]\n    Scale_Q2:   [";
        for (int i = 0; i < N_REPORT_ERAS; ++i) {
            double m = col([=](const auto& r){ return r.scale_q2[a][i]; }).mean;
            if (m > 1000.0) std::cout << (i ? ", " : "") << std::scientific << std::setprecision(2) << m << std::fixed << std::setprecision(4);
            else std::cout << (i ? ", " : "") << m;
        }
        std::cout << "]\n    Scale_Q3:   [";
        for (int i = 0; i < N_REPORT_ERAS; ++i)
            std::cout << (i ? ", " : "") << col([=](const auto& r){ return r.scale_q3[a][i]; }).mean;
        std::cout << "] | NewE20=" << col([=](const auto& r){ return r.new_cap_e20[a]; }).mean
                  << " | IdleRecE20=" << col([=](const auto& r){ return r.idle_rec_e20[a]; }).mean << "\n";
    }

    auto h_ex_i = col([](const auto& r){ return r.hol_exact_inv; });
    auto h_ex_s = col([](const auto& r){ return r.hol_exact_scale; });
    auto h_ex_l = col([](const auto& r){ return r.hol_exact_lossy; });
    auto hp_d = col([](const auto& r){ return r.hol_polar_dir; });
    auto hp_s = col([](const auto& r){ return r.hol_polar_scale; });
    auto hp_d2 = col([](const auto& r){ return r.hol_polar_d2_drop; });
    auto hp_d3 = col([](const auto& r){ return r.hol_polar_d3_drop; });
    auto hr_d = col([](const auto& r){ return r.hol_raw_dir; });
    auto hr_s = col([](const auto& r){ return r.hol_raw_scale; });
    auto hr_d2 = col([](const auto& r){ return r.hol_raw_d2_drop; });
    auto hr_d3 = col([](const auto& r){ return r.hol_raw_d3_drop; });
    auto tg_e19 = col([](const auto& r){ return r.polar_tau_grass_e1_to_e19; });
    auto tg_e20 = col([](const auto& r){ return r.polar_tau_grass_e1_to_e20; });
    auto tr_e20 = col([](const auto& r){ return r.raw_pinv_tau_e1_to_e20; });

    std::cout << "\n20-Era Closed-Loop Holonomy (+35 x 10, -35 x 10 = 700 deg path):\n"
              << "  Exact Invertible:  Hol=" << h_ex_i.mean << "±" << h_ex_i.std
              << " | Scale=" << h_ex_s.mean << " | Exact Lossy(1D)=" << h_ex_l.mean << "\n"
              << "  POLAR_ISOMETRIC:   DirHol=" << hp_d.mean << "±" << hp_d.std
              << " | Scale=" << hp_s.mean << "±" << hp_s.std
              << " | D2_drop=" << hp_d2.mean << " | D3_drop=" << hp_d3.mean << "\n"
              << "  RAW_PINV_I80:      DirHol=" << hr_d.mean << "±" << hr_d.std
              << " | Scale=" << std::scientific << std::setprecision(2) << hr_s.mean << "±" << hr_s.std
              << std::fixed << std::setprecision(4)
              << " | D2_drop=" << hr_d2.mean << " | D3_drop=" << hr_d3.mean << "\n"
              << "  Marathon Tau_grass E1->E19=" << tg_e19.mean << " | E1->E20=" << tg_e20.mean
              << " | RawTau E1->E20=" << tr_e20.mean << "\n";

    std::vector<double> all_tg, all_tf, all_tr, all_d2p, all_d3p, all_d2r, all_d3r;
    for (int s = 0; s < NUM_SEEDS; ++s) {
        for (int reg = 0; reg < 7; ++reg) {
            all_tg.push_back(results[s].sweep_tau_grass[reg]);
            all_tf.push_back(results[s].sweep_tau_fwd[reg]);
            all_tr.push_back(results[s].sweep_tau_raw[reg]);
            all_d2p.push_back(results[s].sweep_d2_polar[reg]);
            all_d3p.push_back(results[s].sweep_d3_polar[reg]);
            all_d2r.push_back(results[s].sweep_d2_raw[reg]);
            all_d3r.push_back(results[s].sweep_d3_raw[reg]);
        }
    }
    double r_tg_d2 = pearsonCorr(all_tg, all_d2p);
    double r_tg_d3 = pearsonCorr(all_tg, all_d3p);
    double r_tf_d2 = pearsonCorr(all_tf, all_d2p);
    double r_tf_d3 = pearsonCorr(all_tf, all_d3p);
    double r_tr_d2 = pearsonCorr(all_tr, all_d2r);
    double r_tr_d3 = pearsonCorr(all_tr, all_d3r);

    std::cout << "\n7-Regime Grassmannian Curvature Sweep (n=" << all_tg.size() << " pairs):\n";
    for (int reg = 0; reg < 7; ++reg) {
        auto tg = col([=](const auto& r){ return r.sweep_tau_grass[reg]; });
        auto tf = col([=](const auto& r){ return r.sweep_tau_fwd[reg]; });
        auto tr = col([=](const auto& r){ return r.sweep_tau_raw[reg]; });
        auto d2p = col([=](const auto& r){ return r.sweep_d2_polar[reg]; });
        auto d3p = col([=](const auto& r){ return r.sweep_d3_polar[reg]; });
        std::cout << "  " << std::left << std::setw(18) << REGIME_NAMES[reg]
                  << " tau_grass=" << tg.mean << "±" << tg.std
                  << " tau_fwd=" << tf.mean
                  << " tau_raw=" << tr.mean
                  << " D2p=" << d2p.mean << " D3p=" << d3p.mean << "\n";
    }
    std::cout << "  Pearson r(tau_grass, D2/D3) = " << r_tg_d2 << " / " << r_tg_d3 << "\n"
              << "  Pearson r(tau_fwd,   D2/D3) = " << r_tf_d2 << " / " << r_tf_d3 << "\n"
              << "  Pearson r(tau_raw,   D2/D3) = " << r_tr_d2 << " / " << r_tr_d3 << "\n";

    auto d2w_s1 = col([](const auto& r){ return r.d2w_s1; });
    auto d2w_s2 = col([](const auto& r){ return r.d2w_s2; });
    auto d2w_s3 = col([](const auto& r){ return r.d2w_s3; });
    auto n_s1 = col([](const auto& r){ return r.null_s1; });
    auto n_s2 = col([](const auto& r){ return r.null_s2; });
    auto n_s3 = col([](const auto& r){ return r.null_s3; });
    auto zd2w = col([](const auto& r){ return r.s3_max_z_d2w; });
    auto zfull = col([](const auto& r){ return r.s3_max_z_full; });
    int d2w_fp_cnt = 0;
    for (const auto& r : results) if (r.d2w_s3 > 0) ++d2w_fp_cnt;

    std::cout << "\nNull Controls (n=" << NUM_SEEDS << ", z_OOF_S3=" << oof_z_s3 << "):\n"
              << "  DEPTH2_ONLY_WORLD  Ops=" << d2w_s1.mean << " / " << d2w_s2.mean
              << " / SpurS3=" << d2w_s3.mean << " (" << d2w_fp_cnt << "/" << NUM_SEEDS << " FP)"
              << " | max_z_d2w=" << zd2w.max_v << "\n"
              << "  DEPTH3_FULL        max_z_full mean=" << zfull.mean << " min=" << zfull.min_v << "\n"
              << "  PURE_NULL          SpurS1=" << n_s1.mean
              << " / SpurS2=" << n_s2.mean
              << " / SpurS3=" << n_s3.mean << "\n"
              << "\nTotal wall time: " << std::setprecision(2) << total_wall_ms << " ms\n";

    // Write JSON evidence
    std::filesystem::create_directories("docs/campaign09_evidence");
    const std::string out_path = "docs/campaign09_evidence/wave9_polar_isometric_20era.json";
    std::ofstream ofs(out_path);
    ofs << "{\n"
        << "  \"experiment\": \"c09_wave9_polar_isometric_20era\",\n"
        << "  \"hypothesis\": \"I83\",\n"
        << "  \"host\": \"lenobox (CPU, 12 OpenMP threads)\",\n"
        << "  \"D\": " << D << ",\n"
        << "  \"n_seeds\": " << NUM_SEEDS << ",\n"
        << "  \"T_eras\": " << T_ERAS << ",\n"
        << "  \"T_loop\": " << T_LOOP << ",\n"
        << "  \"checkpoint_eras\": [1, 2, 5, 10, 15, 20],\n"
        << "  \"N_era1\": " << N_ERA1 << ",\n"
        << "  \"N_era\": " << N_ERA << ",\n"
        << "  \"N_loop\": " << N_LOOP << ",\n"
        << "  \"N_test\": " << N_TEST << ",\n"
        << "  \"M_cap\": " << M_CAP << ",\n"
        << "  \"polar_sigma_cut\": " << POLAR_SIGMA_CUT << ",\n"
        << "  \"theta1_deg_per_era\": " << THETA1_DEG << ",\n"
        << "  \"cumulative_l1_deg_e20\": " << (T_ERAS - 1) * THETA1_DEG << ",\n"
        << "  \"l2_rotation_eras\": [5, 10, 15],\n"
        << "  \"theta2_deg_per_rot\": " << THETA2_DEG << ",\n"
        << "  \"noise_std\": " << NOISE_STD << ",\n"
        << "  \"transport_lam\": " << TRANSPORT_LAM << ",\n"
        << "  \"ginibre_mult\": [" << GINIBRE_MULT_S1 << ", " << GINIBRE_MULT_S2 << ", " << GINIBRE_MULT_S3 << "],\n"
        << "  \"oof_z_thresh\": [" << OOF_Z_THRESH_S1 << ", " << OOF_Z_THRESH_S2 << ", " << oof_z_s3 << "],\n"
        << "  \"arms\": {\n";
    for (int a = 0; a < 4; ++a) {
        double wall_sum = 0.0;
        for (const auto& r : results) wall_sum += r.arm_wall_ms[a];
        ofs << "    \"" << ARM_NAMES[a] << "\": {\n";
        auto emitSeries = [&](const char* key, auto fn, int prec = 4) {
            ofs << "      \"" << key << "\": {";
            for (int i = 0; i < N_REPORT_ERAS; ++i) {
                ofs << "\"E" << ERA_LABELS[i] << "\": " << jsonStat(col([=](const auto& r){ return fn(r, i); }), prec)
                    << (i + 1 < N_REPORT_ERAS ? ", " : "");
            }
            ofs << "},\n";
        };
        emitSeries("D2_Retain", [a](const SeedResult& r, int i){ return r.d2_ret[a][i]; });
        emitSeries("D3_Retain", [a](const SeedResult& r, int i){ return r.d3_ret[a][i]; });
        emitSeries("ScaleRatio_Q2", [a](const SeedResult& r, int i){ return r.scale_q2[a][i]; }, (a == 1 ? 2 : 6));
        emitSeries("ScaleRatio_Q3", [a](const SeedResult& r, int i){ return r.scale_q3[a][i]; }, 6);
        ofs << "      \"NewCap_E20\": " << jsonStat(col([=](const auto& r){ return r.new_cap_e20[a]; })) << ",\n"
            << "      \"IdleRec_E20\": " << jsonStat(col([=](const auto& r){ return r.idle_rec_e20[a]; })) << ",\n"
            << std::fixed << std::setprecision(2)
            << "      \"wall_sum_ms\": " << wall_sum << "\n"
            << "    }" << (a == 3 ? "\n" : ",\n");
    }
    ofs << "  },\n"
        << "  \"holonomy_20era\": {\n"
        << "    \"Exact_Invertible_DirHol\": " << jsonStat(h_ex_i, 6) << ",\n"
        << "    \"Exact_Invertible_ScaleRatio\": " << jsonStat(h_ex_s, 6) << ",\n"
        << "    \"Exact_Lossy_1D_DirHol\": " << jsonStat(h_ex_l, 4) << ",\n"
        << "    \"POLAR_ISOMETRIC_I83\": {\n"
        << "      \"DirHol\": " << jsonStat(hp_d, 4) << ",\n"
        << "      \"ScaleRatio\": " << jsonStat(hp_s, 6) << ",\n"
        << "      \"D2_drop\": " << jsonStat(hp_d2, 4) << ",\n"
        << "      \"D3_drop\": " << jsonStat(hp_d3, 4) << "\n"
        << "    },\n"
        << "    \"RAW_PINV_I80\": {\n"
        << "      \"DirHol\": " << jsonStat(hr_d, 4) << ",\n"
        << "      \"ScaleRatio\": " << jsonStat(hr_s, 2) << ",\n"
        << "      \"D2_drop\": " << jsonStat(hr_d2, 4) << ",\n"
        << "      \"D3_drop\": " << jsonStat(hr_d3, 4) << "\n"
        << "    },\n"
        << "    \"Marathon_TauGrass_E1_to_E19\": " << jsonStat(tg_e19, 6) << ",\n"
        << "    \"Marathon_TauGrass_E1_to_E20\": " << jsonStat(tg_e20, 4) << ",\n"
        << "    \"Marathon_RawTau_E1_to_E20\": " << jsonStat(tr_e20, 4) << ",\n"
        << std::fixed << std::setprecision(4)
        << "    \"Pearson_r_TauGrass_vs_D2Retain\": " << r_tg_d2 << ",\n"
        << "    \"Pearson_r_TauGrass_vs_D3Retain\": " << r_tg_d3 << ",\n"
        << "    \"Pearson_r_TauFwd_vs_D2Retain\": " << r_tf_d2 << ",\n"
        << "    \"Pearson_r_TauFwd_vs_D3Retain\": " << r_tf_d3 << ",\n"
        << "    \"Pearson_r_TauRaw_vs_D2Retain\": " << r_tr_d2 << ",\n"
        << "    \"Pearson_r_TauRaw_vs_D3Retain\": " << r_tr_d3 << ",\n"
        << "    \"Curvature_Sweep\": {\n";
    for (int reg = 0; reg < 7; ++reg) {
        ofs << "      \"" << REGIME_NAMES[reg] << "\": {"
            << "\"tau_grass\": " << jsonStat(col([=](const auto& r){ return r.sweep_tau_grass[reg]; })) << ", "
            << "\"tau_fwd\": " << jsonStat(col([=](const auto& r){ return r.sweep_tau_fwd[reg]; })) << ", "
            << "\"tau_raw\": " << jsonStat(col([=](const auto& r){ return r.sweep_tau_raw[reg]; })) << ", "
            << "\"D2_Retain_Polar\": " << jsonStat(col([=](const auto& r){ return r.sweep_d2_polar[reg]; })) << ", "
            << "\"D3_Retain_Polar\": " << jsonStat(col([=](const auto& r){ return r.sweep_d3_polar[reg]; })) << ", "
            << "\"D2_Retain_Raw\": " << jsonStat(col([=](const auto& r){ return r.sweep_d2_raw[reg]; })) << ", "
            << "\"D3_Retain_Raw\": " << jsonStat(col([=](const auto& r){ return r.sweep_d3_raw[reg]; }))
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
        << std::scientific << std::setprecision(3)
        << "    \"Polar_Max_Ortho_Err\": " << ortho_err.max_v << ",\n"
        << "    \"Polar_Max_Contraction_Violation\": " << viol_err.max_v << ",\n"
        << "    \"Polar_Max_Equivalence_Err\": " << eq_err.max_v << "\n"
        << "  },\n"
        << "  \"controls\": {\n"
        << "    \"Depth2World_S1\": " << jsonStat(d2w_s1) << ",\n"
        << "    \"Depth2World_S2\": " << jsonStat(d2w_s2) << ",\n"
        << "    \"Depth2World_SpurS3\": " << jsonStat(d2w_s3) << ",\n"
        << "    \"Depth2World_FP_Count\": " << d2w_fp_cnt << ",\n"
        << std::fixed << std::setprecision(4)
        << "    \"Depth2World_MaxCandZ\": " << zd2w.max_v << ",\n"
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
