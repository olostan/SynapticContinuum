// Campaign 09 Wave 13 — Inter-Individual Polar Grafting & Geometric "Developmental Readiness" (I86)
//
// Scientific Hypothesis (I86):
//   Waves 5A/8/9 (I80/I83) used Polar/Procrustes partial-isometry transport
//     P = U_keep V_keep^T,   Q_new = P Q_old P^T
//   within a single individual across time. Here we test INTER-INDIVIDUAL
//   CONCEPT GRAFTING WITH ZERO SHARED MEMORIES OR RAW DATA (n=32 O(64)-rotated
//   paired seeds, D=64):
//     - Individual A (Teacher / Donor) experiences World A (N_A=280) and
//       discovers Stage-1 basis V_A = span(v1, v2, v3) and Stage-2 conjunctive
//       Meta-Phi operator (u_meta,A, Q_A^(2)) encoding b_meta * u_meta * (<v1,x><v2,x>).
//     - Individual B (Recipient) grows up from an independent RNG stream (N_B=280)
//       with ZERO exposure to the conjunctive rule and ZERO shared raw data with A,
//       under 5 developmental regimes:
//         1_READY_ROT40      : span(v1,v2) rotated 40 deg + v4    (fully ready)
//         2_PARTIAL_TILT35   : v1, cos(35)v2+sin(35)v4, v5        (partially ready)
//         3_PARTIAL_TILT65   : v1, cos(65)v2+sin(65)v4, v5        (steeply tilted)
//         4_UNREADY_MISSING_1: v1, v4, v5                         (missing v2)
//         5_UNREADY_DISJOINT : v4, v5, v6                         (orthogonal world)
//     - Scope assumption: shared ambient sensor/output space R^64, independent
//       internal Stage-1 coordinate frames (V_A vs V_B), zero raw experience exchange.
//
// Pre-graft readiness scores computed strictly from (V_A, V_B, Q_A^(2)):
//   R_{B<-A} = V_B^T V_A = U Sigma V^T
//   P_{B<-A} = U_keep V_keep^T  (sigma_k > sigma_cut),  Pi_keep = V_keep V_keep^T
//   Readiness_grass_025 = 1 - tau_grass_025 = ||Pi_keep Q_A Pi_keep||_F^2 / ||Q_A||_F^2  (sigma_cut=0.25, Wave 9)
//   Readiness_grass_050 = 1 - tau_grass_050 (sigma_cut=0.50)
//   Readiness_smooth    = ||R^T P Q_A P^T R||_F / ||Q_A||_F  (parameter-free spectral overlap)
//   Readiness_fwd       = ||R Q_A R^T||_F^2 / ||Q_A||_F^2    (Wave 9 forward quadratic overlap)
//
// Build (CPU, OpenMP, zero CUDA):
//   g++ -O3 -std=c++17 -fopenmp v4/apps/v4_eval_c09_wave13_inter_indiv_graft.cpp -o /tmp/v4_eval_c09_wave13_inter_indiv_graft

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
constexpr int NUM_REGIMES = 5;

constexpr int N_A = 280;
constexpr int N_B = 280;
constexpr int N_TEST = 240;
constexpr int N_SHOT = 5;

constexpr double PI = 3.14159265358979323846;

constexpr double A1 = 1.00, A2 = 0.90, A3 = 0.80;
constexpr double B_META = 1.15;
constexpr double NOISE_STD = 0.14;

constexpr double POLAR_SIGMA_CUT = 0.25;        // Exact Wave 9 constant
constexpr double POLAR_SIGMA_CUT_STRICT = 0.50; // Diagnostic stricter cutoff
constexpr double RAW_PINV_LAM = 1e-3;
constexpr double RIDGE_LAM_QUAD = 1e-2;
constexpr double FT_RIDGE_LAM = 1.0;
constexpr double FT_RIDGE_LAM_SHRINK = 10.0;
constexpr double TAU_GATE_THRESH = 0.35;

// Exact rectangular Ginibre/MP edge + split-half OOF cross-fitted discovery (Wave 9)
constexpr double GINIBRE_MULT_S1 = 1.28;
constexpr double GINIBRE_MULT_S2 = 1.45;
constexpr double OOF_Z_THRESH_S1 = 3.5;
constexpr double OOF_Z_THRESH_S2 = 5.0;

constexpr std::array<const char*, NUM_REGIMES> REGIME_NAMES = {
    "1_READY_ROT40",
    "2_PARTIAL_TILT35",
    "3_PARTIAL_TILT65",
    "4_UNREADY_MISSING_1",
    "5_UNREADY_DISJOINT"
};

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

inline VecD linComb(double a, const VecD& x, double b, const VecD& y) {
    VecD r{};
    for (int d = 0; d < D; ++d) r[d] = a * x[d] + b * y[d];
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

Mat randOrthoMat(std::mt19937_64& rng, int m) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat O(m, m, 0.0);
    for (int c = 0; c < m; ++c) {
        for (int r = 0; r < m; ++r) O(r, c) = nd(rng);
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < c; ++j) {
                double p = 0.0;
                for (int r = 0; r < m; ++r) p += O(r, c) * O(r, j);
                for (int r = 0; r < m; ++r) O(r, c) -= p * O(r, j);
            }
        }
        double n = 0.0;
        for (int r = 0; r < m; ++r) n += O(r, c) * O(r, c);
        n = std::sqrt(std::max(1e-24, n));
        for (int r = 0; r < m; ++r) O(r, c) /= n;
    }
    return O;
}

Mat matMul(const Mat& A, const Mat& B) {
    Mat C(A.rows, B.cols, 0.0);
    for (int i = 0; i < A.rows; ++i) {
        for (int k = 0; k < A.cols; ++k) {
            double aik = A(i, k);
            for (int j = 0; j < B.cols; ++j) C(i, j) += aik * B(k, j);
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

Mat matAdd(const Mat& A, const Mat& B) {
    Mat C(A.rows, A.cols, 0.0);
    for (size_t i = 0; i < A.data.size(); ++i) C.data[i] = A.data[i] + B.data[i];
    return C;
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
    if (K <= 0) return res;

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
// Polar / Procrustes Partial-Isometry Grafting (I86) & Raw Pinv (I80)
// ============================================================================

struct PolarTransport {
    Mat P;       // M_B x M_A: U_keep V_keep^T
    Mat Pt;      // M_A x M_B: V_keep U_keep^T
    Mat Pi_keep; // M_A x M_A: V_keep V_keep^T
    int rank_keep = 0;
    std::vector<double> sigmas;
};

PolarTransport computePolarTransport(const Mat& R, double sigma_cut) {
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

Mat transportQuadWithPolar(const Mat& Q_A, const PolarTransport& pt) {
    Mat Q_B = matMul(matMul(pt.P, Q_A), pt.Pt);
    symmetrizeInPlace(Q_B);
    return Q_B;
}

Mat dampedPseudoInv(const Mat& R, double lam) {
    const int M_old = R.cols;
    Mat Rt = matT(R);
    Mat RtR = matMul(Rt, R);
    for (int i = 0; i < M_old; ++i) RtR(i, i) += lam;
    return matMul(invertSmall(RtR), Rt);
}

Mat transportQuadWithRplus(const Mat& Q_A, const Mat& Rplus) {
    Mat Q_B = matMul(matMul(matT(Rplus), Q_A), Rplus);
    symmetrizeInPlace(Q_B);
    return Q_B;
}

double computeReadinessGrass(const PolarTransport& pt, const Mat& Q_A) {
    double den = frobNormSq(Q_A);
    if (den < 1e-14) return 0.0;
    Mat qp = matMul(matMul(pt.Pi_keep, Q_A), pt.Pi_keep);
    return std::min(1.0, std::max(0.0, frobNormSq(qp) / den));
}

double computeReadinessSmooth(const Mat& R, const PolarTransport& pt, const Mat& Q_A) {
    double den = frobNorm(Q_A);
    if (den < 1e-14) return 0.0;
    Mat Q_B = transportQuadWithPolar(Q_A, pt);
    Mat Rt = matT(R);
    Mat back = matMul(matMul(Rt, Q_B), R);
    return std::min(1.0, std::max(0.0, frobNorm(back) / den));
}

double computeReadinessFwd(const Mat& R, const Mat& Q_A) {
    double den = frobNormSq(Q_A);
    if (den < 1e-14) return 0.0;
    Mat qr = matMul(matMul(R, Q_A), matT(R));
    return std::min(1.0, std::max(0.0, frobNormSq(qr) / den));
}

// ============================================================================
// Feature & Discovery Helpers (Exact Wave 9 Pipeline)
// ============================================================================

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
            for (int c = 0; c < F; ++c) C(r, c) += tr * (feats[i][c] * inf);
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
            for (int c = 0; c < F; ++c) C(r, c) += tr * feats[i][c];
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
    std::vector<VecD> residuals;
};

Stage1Fit fitStage1(const std::vector<VecD>& X, const std::vector<VecD>& Y, int max_ops) {
    const int N = static_cast<int>(X.size());
    std::vector<std::vector<double>> x_feats(N, std::vector<double>(D, 0.0));
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) x_feats[i][d] = X[i][d];

    auto dr = discoverFactoredOps(Y, x_feats, max_ops, GINIBRE_MULT_S1, OOF_Z_THRESH_S1);
    const int M = static_cast<int>(dr.ops.size());
    Stage1Fit fit;
    fit.V = Mat(D, M, 0.0);
    for (int m = 0; m < M; ++m)
        for (int d = 0; d < D; ++d) fit.V(d, m) = dr.ops[m].w[d];

    // Re-orthonormalize V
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

Mat fitQuadRidgeScalar(const std::vector<std::vector<double>>& Pmat,
                       const std::vector<double>& y,
                       int M, double lam) {
    const int N = static_cast<int>(Pmat.size());
    const int P = M * (M + 1) / 2;
    Mat A(P, P, 0.0);
    Mat b(P, 1, 0.0);
    double invN = 1.0 / static_cast<double>(N);
    for (int i = 0; i < N; ++i) {
        const auto& pi = Pmat[i];
        double yi = y[i];
        for (int p = 0; p < P; ++p) {
            b(p, 0) += pi[p] * yi;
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

Mat fitQuadRidgeMultiOut(const std::vector<std::vector<double>>& Pmat,
                         const std::vector<VecD>& Y, double lam) {
    // Returns W of size P x D minimizing ||P W - Y||_F^2 / N + lam ||W||_F^2
    const int N = static_cast<int>(Pmat.size());
    const int P = static_cast<int>(Pmat[0].size());
    Mat A(P, P, 0.0);
    Mat B(P, D, 0.0);
    double invN = 1.0 / static_cast<double>(N);
    for (int i = 0; i < N; ++i) {
        const auto& pi = Pmat[i];
        for (int p = 0; p < P; ++p) {
            for (int q = p; q < P; ++q) A(p, q) += pi[p] * pi[q];
            for (int d = 0; d < D; ++d) B(p, d) += pi[p] * Y[i][d];
        }
    }
    for (int p = 0; p < P; ++p) {
        A(p, p) = A(p, p) * invN + lam;
        for (int q = p + 1; q < P; ++q) {
            A(q, p) = A(p, q) * invN;
            A(p, q) = A(q, p);
        }
        for (int d = 0; d < D; ++d) B(p, d) *= invN;
    }
    return solveLinear(A, B);
}

struct QuadStageFit {
    std::vector<VecD> u_list;
    std::vector<Mat> Q_raw;
    std::vector<double> sigmas;
    std::vector<double> z_oofs;
};

QuadStageFit fitQuadStage(const std::vector<std::vector<double>>& phis,
                          const std::vector<VecD>& R_res,
                          int max_ops, double ginibre_mult, double oof_z_thresh) {
    QuadStageFit fit;
    if (phis.empty() || phis[0].empty()) return fit;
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
    for (const auto& op : dr.ops) {
        std::vector<double> y(N, 0.0);
        for (int i = 0; i < N; ++i) y[i] = dotD(op.u, R_res[i]);
        Mat Q = fitQuadRidgeScalar(Pmat, y, M, RIDGE_LAM_QUAD);
        fit.u_list.push_back(op.u);
        fit.Q_raw.push_back(Q);
        fit.sigmas.push_back(op.sigma);
        fit.z_oofs.push_back(op.z_oof);
    }
    return fit;
}

// ============================================================================
// Compact 2-Layer Tanh MLP (CPU, Adam) for Honest Transfer Baselines
// ============================================================================

struct TinyMLP {
    int in_d = 0, hid_d = 0, out_d = 0;
    std::vector<double> W1, b1, W2, b2;
    std::vector<double> mW1, vW1, mb1, vb1, mW2, vW2, mb2, vb2;
    int t_step = 0;

    void init(int in_, int hid_, int out_, std::mt19937_64& rng) {
        in_d = in_; hid_d = hid_; out_d = out_;
        W1.assign(static_cast<size_t>(hid_) * in_, 0.0);
        b1.assign(hid_, 0.0);
        W2.assign(static_cast<size_t>(out_) * hid_, 0.0);
        b2.assign(out_, 0.0);
        std::normal_distribution<double> n1(0.0, 1.0 / std::sqrt(static_cast<double>(in_)));
        std::normal_distribution<double> n2(0.0, 1.0 / std::sqrt(static_cast<double>(hid_)));
        for (double& w : W1) w = n1(rng);
        for (double& w : W2) w = n2(rng);
        resetOpt();
    }

    void resetOpt() {
        mW1.assign(W1.size(), 0.0); vW1.assign(W1.size(), 0.0);
        mb1.assign(b1.size(), 0.0); vb1.assign(b1.size(), 0.0);
        mW2.assign(W2.size(), 0.0); vW2.assign(W2.size(), 0.0);
        mb2.assign(b2.size(), 0.0); vb2.assign(b2.size(), 0.0);
        t_step = 0;
    }

    void forwardOne(const std::vector<double>& x, std::vector<double>& h, std::vector<double>& y) const {
        h.resize(hid_d);
        y.resize(out_d);
        for (int j = 0; j < hid_d; ++j) {
            double s = b1[j];
            const size_t off = static_cast<size_t>(j) * in_d;
            for (int i = 0; i < in_d; ++i) s += W1[off + i] * x[i];
            h[j] = std::tanh(s);
        }
        for (int k = 0; k < out_d; ++k) {
            double s = b2[k];
            const size_t off = static_cast<size_t>(k) * hid_d;
            for (int j = 0; j < hid_d; ++j) s += W2[off + j] * h[j];
            y[k] = s;
        }
    }

    void trainAdam(const std::vector<std::vector<double>>& X,
                   const std::vector<VecD>& Y,
                   int epochs, double lr, double wd) {
        const int N = static_cast<int>(X.size());
        if (N <= 0) return;
        std::vector<double> gW1(W1.size()), gb1(b1.size()), gW2(W2.size()), gb2(b2.size());
        std::vector<double> h(hid_d), y(out_d), dh(hid_d), dy(out_d);
        const double invN = 1.0 / static_cast<double>(N);
        const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;

        for (int ep = 0; ep < epochs; ++ep) {
            std::fill(gW1.begin(), gW1.end(), 0.0);
            std::fill(gb1.begin(), gb1.end(), 0.0);
            std::fill(gW2.begin(), gW2.end(), 0.0);
            std::fill(gb2.begin(), gb2.end(), 0.0);

            for (int i = 0; i < N; ++i) {
                forwardOne(X[i], h, y);
                for (int k = 0; k < out_d; ++k) {
                    dy[k] = (y[k] - Y[i][k]) * invN;
                    gb2[k] += dy[k];
                }
                std::fill(dh.begin(), dh.end(), 0.0);
                for (int k = 0; k < out_d; ++k) {
                    double dyk = dy[k];
                    const size_t off = static_cast<size_t>(k) * hid_d;
                    for (int j = 0; j < hid_d; ++j) {
                        gW2[off + j] += dyk * h[j];
                        dh[j] += W2[off + j] * dyk;
                    }
                }
                for (int j = 0; j < hid_d; ++j) {
                    double ds = dh[j] * (1.0 - h[j] * h[j]);
                    gb1[j] += ds;
                    const size_t off = static_cast<size_t>(j) * in_d;
                    for (int c = 0; c < in_d; ++c) gW1[off + c] += ds * X[i][c];
                }
            }

            ++t_step;
            double bc1 = 1.0 - std::pow(beta1, t_step);
            double bc2 = 1.0 - std::pow(beta2, t_step);
            auto stepVec = [&](std::vector<double>& p, const std::vector<double>& g,
                               std::vector<double>& m, std::vector<double>& v, bool decay) {
                for (size_t i = 0; i < p.size(); ++i) {
                    double gi = g[i] + (decay ? wd * p[i] : 0.0);
                    m[i] = beta1 * m[i] + (1.0 - beta1) * gi;
                    v[i] = beta2 * v[i] + (1.0 - beta2) * gi * gi;
                    double mh = m[i] / bc1;
                    double vh = v[i] / bc2;
                    p[i] -= lr * mh / (std::sqrt(vh) + eps);
                }
            };
            stepVec(W1, gW1, mW1, vW1, true);
            stepVec(b1, gb1, mb1, vb1, false);
            stepVec(W2, gW2, mW2, vW2, true);
            stepVec(b2, gb2, mb2, vb2, false);
        }
    }

    std::vector<VecD> predict(const std::vector<std::vector<double>>& X) const {
        std::vector<VecD> out(X.size());
        std::vector<double> h, y;
        for (size_t i = 0; i < X.size(); ++i) {
            forwardOne(X[i], h, y);
            for (int k = 0; k < D; ++k) out[i][k] = y[k];
        }
        return out;
    }
};

// ============================================================================
// Evaluation & Statistics Helpers
// ============================================================================

struct PredMetrics {
    double cos = 0.0;
    double r2 = 0.0;
};

PredMetrics evalPreds(const std::vector<VecD>& pred, const std::vector<VecD>& target) {
    double num = 0.0, np = 0.0, nt = 0.0, sse = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        for (int d = 0; d < D; ++d) {
            double p = pred[i][d];
            double t = target[i][d];
            if (!std::isfinite(p)) return {0.0, -10.0};
            num += p * t;
            np += p * p;
            nt += t * t;
            double e = p - t;
            sse += e * e;
        }
    }
    double den = std::sqrt(std::max(0.0, np)) * std::sqrt(std::max(0.0, nt));
    double c = (den > 1e-12 && std::isfinite(den) && std::isfinite(num)) ? (num / den) : 0.0;
    double r2 = (nt > 1e-12 && std::isfinite(sse)) ? (1.0 - sse / nt) : 0.0;
    return {c, r2};
}

std::vector<VecD> evalQuadConcept(const std::vector<VecD>& X, const Mat& V,
                                  const Mat& Q, const VecD& u_meta) {
    std::vector<VecD> out(X.size());
    for (size_t i = 0; i < X.size(); ++i) {
        auto phi = projectBasis(X[i], V);
        double qv = evalCenteredQuad(phi, Q);
        for (int d = 0; d < D; ++d) out[i][d] = qv * u_meta[d];
    }
    return out;
}

double subspaceOverlapMeanCos(const Mat& V, const std::vector<VecD>& true_axes) {
    // Average singular value of V^T [true_axes]
    const int K = static_cast<int>(true_axes.size());
    if (V.cols == 0 || K == 0) return 0.0;
    Mat S(V.cols, K, 0.0);
    for (int i = 0; i < V.cols; ++i)
        for (int k = 0; k < K; ++k) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += V(d, i) * true_axes[k][d];
            S(i, k) = s;
        }
    SVDResult svd = computeSVD(S, std::min(V.cols, K));
    double sum = 0.0;
    for (double sg : svd.sigma) sum += sg;
    return sum / static_cast<double>(K);
}

struct Stat {
    double mean = 0.0;
    double std = 0.0;
    double min_v = 0.0;
    double max_v = 0.0;
};

Stat summarize(const std::vector<double>& v) {
    Stat s;
    if (v.empty()) return s;
    double sum = 0.0;
    s.min_v = v[0];
    s.max_v = v[0];
    for (double x : v) {
        sum += x;
        s.min_v = std::min(s.min_v, x);
        s.max_v = std::max(s.max_v, x);
    }
    s.mean = sum / static_cast<double>(v.size());
    double var = 0.0;
    for (double x : v) {
        double d = x - s.mean;
        var += d * d;
    }
    s.std = std::sqrt(var / static_cast<double>(v.size()));
    return s;
}

double pearsonR(const std::vector<double>& x, const std::vector<double>& y) {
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

std::vector<double> rankVec(const std::vector<double>& x) {
    const size_t n = x.size();
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return x[a] < x[b]; });
    std::vector<double> r(n, 0.0);
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j + 1 < n && std::abs(x[idx[j + 1]] - x[idx[i]]) < 1e-12) ++j;
        double avg_rank = 0.5 * static_cast<double>(i + j);
        for (size_t k = i; k <= j; ++k) r[idx[k]] = avg_rank;
        i = j + 1;
    }
    return r;
}

double spearmanRho(const std::vector<double>& x, const std::vector<double>& y) {
    return pearsonR(rankVec(x), rankVec(y));
}

struct GateStats {
    double auroc = 0.0;
    double precision = 0.0;
    double recall = 0.0;
    double f1 = 0.0;
    double far = 0.0;
    double frr = 0.0;
    int tp = 0, fp = 0, tn = 0, fn = 0;
};

GateStats evalGate(const std::vector<double>& readiness,
                   const std::vector<int>& label_ready,
                   double accept_thresh) {
    GateStats g;
    int pos = 0, neg = 0;
    for (size_t i = 0; i < readiness.size(); ++i) {
        bool pred = (readiness[i] >= accept_thresh);
        if (label_ready[i] == 1) {
            ++pos;
            if (pred) ++g.tp; else ++g.fn;
        } else {
            ++neg;
            if (pred) ++g.fp; else ++g.tn;
        }
    }
    g.precision = (g.tp + g.fp > 0) ? static_cast<double>(g.tp) / (g.tp + g.fp) : 0.0;
    g.recall = (pos > 0) ? static_cast<double>(g.tp) / pos : 0.0;
    g.f1 = (g.precision + g.recall > 0.0) ? (2.0 * g.precision * g.recall / (g.precision + g.recall)) : 0.0;
    g.far = (neg > 0) ? static_cast<double>(g.fp) / neg : 0.0;
    g.frr = (pos > 0) ? static_cast<double>(g.fn) / pos : 0.0;

    // Exact Mann-Whitney AUROC (higher readiness -> positive)
    double conc = 0.0;
    for (size_t i = 0; i < readiness.size(); ++i) {
        if (label_ready[i] != 1) continue;
        for (size_t j = 0; j < readiness.size(); ++j) {
            if (label_ready[j] != 0) continue;
            if (readiness[i] > readiness[j]) conc += 1.0;
            else if (std::abs(readiness[i] - readiness[j]) < 1e-12) conc += 0.5;
        }
    }
    g.auroc = (pos > 0 && neg > 0) ? (conc / (static_cast<double>(pos) * neg)) : 0.0;
    return g;
}

std::string jsonStat(const Stat& s, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec)
        << "{\"mean\": " << s.mean << ", \"std\": " << s.std << "}";
    return oss.str();
}

std::string jsonGate(const GateStats& g) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"auroc\": " << g.auroc
        << ", \"precision\": " << g.precision
        << ", \"recall\": " << g.recall
        << ", \"f1\": " << g.f1
        << ", \"far\": " << g.far
        << ", \"frr\": " << g.frr
        << ", \"tp\": " << g.tp
        << ", \"fp\": " << g.fp
        << ", \"tn\": " << g.tn
        << ", \"fn\": " << g.fn << "}";
    return oss.str();
}

// ============================================================================
// Per-Seed Result Container
// ============================================================================

struct RegimeResult {
    int b_s1_ops = 0;
    int b_s2_spur_ops = 0;
    double b_subspace_cos = 0.0;
    double sigma_1 = 0.0, sigma_2 = 0.0, sigma_3 = 0.0;
    int rank_keep_025 = 0, rank_keep_050 = 0;

    // Pre-graft readiness scores
    double r_grass_025 = 0.0;
    double r_grass_050 = 0.0;
    double r_smooth = 0.0;
    double r_fwd = 0.0;

    // Algebraic invariants
    double ortho_err = 0.0;
    double contraction_viol = 0.0;

    // Zero-shot metrics
    PredMetrics polar_025, polar_050, polar_gated_smooth, polar_gated_050;
    PredMetrics naive_raw, sham, raw_pinv;
    double scale_polar_025 = 0.0, scale_polar_050 = 0.0, scale_raw_pinv = 0.0;

    // Bonus 5-shot metrics (evaluated on READY_ROT40 & PARTIAL_TILT35)
    PredMetrics ft_polar_5shot;
    PredMetrics ft_polar_5shot_shrink;
    PredMetrics ft_cold_known_u_5shot;
    PredMetrics ft_cold_full_5shot;
    PredMetrics mlp_latent_0shot;
    PredMetrics mlp_latent_5shot;
    PredMetrics mlp_cold_5shot;
    PredMetrics mlp_ambient_0shot;
    PredMetrics mlp_ambient_5shot;
};

struct SeedResult {
    int a_s1_ops = 0;
    int a_s2_ops = 0;
    double a_subspace_cos = 0.0;
    double a_axis_cos = 0.0;
    PredMetrics a_self;
    std::array<RegimeResult, NUM_REGIMES> reg;
};

SeedResult runSeed(int seed_idx) {
    const uint64_t base_seed = 0xC091386000000000ULL + static_cast<uint64_t>(seed_idx) * 100003ULL;
    std::mt19937_64 rng_world(base_seed + 1);
    std::mt19937_64 rng_a(base_seed + 2);
    std::mt19937_64 rng_test(base_seed + 3);
    std::mt19937_64 rng_shot(base_seed + 4);
    std::mt19937_64 rng_mlp_a(base_seed + 5);

    auto basis = randOrthonormalBasis(rng_world, 13);
    const VecD v1 = basis[0], v2 = basis[1], v3 = basis[2];
    const VecD v4 = basis[3], v5 = basis[4], v6 = basis[5];
    const VecD u1 = basis[6], u2 = basis[7], u3 = basis[8];
    const VecD u4 = basis[9], u5 = basis[10], u6 = basis[11];
    const VecD u_meta = basis[12];

    SeedResult sr;

    // ------------------------------------------------------------------------
    // Individual A (Teacher / Donor) — grows up independently in World A
    // ------------------------------------------------------------------------
    std::vector<VecD> X_A(N_A), Y_A(N_A);
    for (int i = 0; i < N_A; ++i) {
        VecD x = randGaussD(rng_a, 1.0);
        VecD d = randGaussD(rng_a, NOISE_STD);
        double p1 = dotD(v1, x), p2 = dotD(v2, x), p3 = dotD(v3, x);
        double q12 = p1 * p2;
        for (int k = 0; k < D; ++k) {
            d[k] += A1 * p1 * u1[k] + A2 * p2 * u2[k] + A3 * p3 * u3[k]
                    + B_META * q12 * u_meta[k];
        }
        X_A[i] = x;
        Y_A[i] = d;
    }

    Stage1Fit s1_A = fitStage1(X_A, Y_A, 4);
    sr.a_s1_ops = s1_A.V.cols;
    sr.a_subspace_cos = subspaceOverlapMeanCos(s1_A.V, {v1, v2, v3});

    std::vector<std::vector<double>> Phi_A(N_A);
    for (int i = 0; i < N_A; ++i) Phi_A[i] = projectBasis(X_A[i], s1_A.V);

    QuadStageFit s2_A = fitQuadStage(Phi_A, s1_A.residuals, 2, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
    sr.a_s2_ops = static_cast<int>(s2_A.u_list.size());

    // Select strongest Stage-2 operator (if any)
    VecD u_meta_A{};
    Mat Q_A(s1_A.V.cols, s1_A.V.cols, 0.0);
    bool a_valid = (s1_A.V.cols > 0 && !s2_A.u_list.empty());
    if (a_valid) {
        int best = 0;
        for (size_t k = 1; k < s2_A.sigmas.size(); ++k) {
            if (s2_A.sigmas[k] > s2_A.sigmas[best]) best = static_cast<int>(k);
        }
        u_meta_A = s2_A.u_list[best];
        Q_A = s2_A.Q_raw[best];
        sr.a_axis_cos = std::abs(dotD(u_meta_A, u_meta));
    }

    // ------------------------------------------------------------------------
    // Held-out conjunctive test split & 5-shot split (independent RNG)
    // ------------------------------------------------------------------------
    std::vector<VecD> X_test(N_TEST), d_meta_test(N_TEST);
    for (int i = 0; i < N_TEST; ++i) {
        VecD x = randGaussD(rng_test, 1.0);
        double q12 = dotD(v1, x) * dotD(v2, x);
        X_test[i] = x;
        for (int k = 0; k < D; ++k) d_meta_test[i][k] = B_META * q12 * u_meta[k];
    }

    std::vector<VecD> X_shot(N_SHOT), Y_shot(N_SHOT);
    for (int i = 0; i < N_SHOT; ++i) {
        VecD x = randGaussD(rng_shot, 1.0);
        VecD eps = randGaussD(rng_shot, NOISE_STD);
        double q12 = dotD(v1, x) * dotD(v2, x);
        X_shot[i] = x;
        for (int k = 0; k < D; ++k) Y_shot[i][k] = B_META * q12 * u_meta[k] + eps[k];
    }

    std::vector<std::vector<double>> X_test_vec(N_TEST, std::vector<double>(D));
    for (int i = 0; i < N_TEST; ++i)
        for (int d = 0; d < D; ++d) X_test_vec[i][d] = X_test[i][d];
    std::vector<std::vector<double>> X_shot_vec(N_SHOT, std::vector<double>(D));
    for (int i = 0; i < N_SHOT; ++i)
        for (int d = 0; d < D; ++d) X_shot_vec[i][d] = X_shot[i][d];

    if (a_valid) {
        sr.a_self = evalPreds(evalQuadConcept(X_test, s1_A.V, Q_A, u_meta_A), d_meta_test);
    }

    // Train Donor A's MLP baselines on A's exact Stage-1 residuals (same supervision as Q_A!)
    TinyMLP mlp_lat_A;
    if (s1_A.V.cols > 0) {
        mlp_lat_A.init(s1_A.V.cols, 32, D, rng_mlp_a);
        mlp_lat_A.trainAdam(Phi_A, s1_A.residuals, 200, 0.01, 1e-3);
    }
    std::vector<std::vector<double>> X_A_vec(N_A, std::vector<double>(D));
    for (int i = 0; i < N_A; ++i)
        for (int d = 0; d < D; ++d) X_A_vec[i][d] = X_A[i][d];
    TinyMLP mlp_amb_A;
    mlp_amb_A.init(D, 64, D, rng_mlp_a);
    mlp_amb_A.trainAdam(X_A_vec, s1_A.residuals, 150, 0.005, 1e-3);

    // ------------------------------------------------------------------------
    // Individual B (Recipient) across 5 developmental regimes
    //   ZERO shared raw data with A; ZERO exposure to u_meta * (<v1,x><v2,x>)
    // ------------------------------------------------------------------------
    for (int reg = 0; reg < NUM_REGIMES; ++reg) {
        RegimeResult& rr = sr.reg[reg];
        std::mt19937_64 rng_b(base_seed + 100 + static_cast<uint64_t>(reg) * 31ULL);

        VecD w1{}, w2{}, w3{};
        VecD o1 = u1, o2 = u2, o3 = u3;
        if (reg == 0) {
            // 1_READY_ROT40: span(v1, v2) rotated by 40 deg + v4
            double th = 40.0 * PI / 180.0;
            w1 = linComb(std::cos(th), v1, std::sin(th), v2);
            w2 = linComb(-std::sin(th), v1, std::cos(th), v2);
            w3 = v4;
            o3 = u4;
        } else if (reg == 1) {
            // 2_PARTIAL_TILT35: v1, cos(35)v2 + sin(35)v4, v5
            double th = 35.0 * PI / 180.0;
            w1 = v1;
            w2 = linComb(std::cos(th), v2, std::sin(th), v4);
            w3 = v5;
            o3 = u5;
        } else if (reg == 2) {
            // 3_PARTIAL_TILT65: v1, cos(65)v2 + sin(65)v4, v5
            double th = 65.0 * PI / 180.0;
            w1 = v1;
            w2 = linComb(std::cos(th), v2, std::sin(th), v4);
            w3 = v5;
            o3 = u5;
        } else if (reg == 3) {
            // 4_UNREADY_MISSING_1: v1, v4, v5 (missing prerequisite v2)
            w1 = v1;
            w2 = v4;
            w3 = v5;
            o2 = u4;
            o3 = u5;
        } else {
            // 5_UNREADY_DISJOINT: v4, v5, v6 (completely orthogonal world)
            w1 = v4;
            w2 = v5;
            w3 = v6;
            o1 = u4;
            o2 = u5;
            o3 = u6;
        }

        // Sample B's independent developmental experience (PURELY linear Stage-1!)
        std::vector<VecD> X_B(N_B), Y_B(N_B);
        for (int i = 0; i < N_B; ++i) {
            VecD x = randGaussD(rng_b, 1.0);
            VecD d = randGaussD(rng_b, NOISE_STD);
            double q1 = dotD(w1, x), q2 = dotD(w2, x), q3 = dotD(w3, x);
            for (int k = 0; k < D; ++k) {
                d[k] += A1 * q1 * o1[k] + A2 * q2 * o2[k] + A3 * q3 * o3[k];
            }
            X_B[i] = x;
            Y_B[i] = d;
        }

        Stage1Fit s1_B = fitStage1(X_B, Y_B, 4);
        rr.b_s1_ops = s1_B.V.cols;
        rr.b_subspace_cos = subspaceOverlapMeanCos(s1_B.V, {w1, w2, w3});

        // Sanity check: B discovers ZERO spurious Stage-2 operators on its own experience
        std::vector<std::vector<double>> Phi_B(N_B);
        for (int i = 0; i < N_B; ++i) Phi_B[i] = projectBasis(X_B[i], s1_B.V);
        QuadStageFit s2_B_check = fitQuadStage(Phi_B, s1_B.residuals, 2, GINIBRE_MULT_S2, OOF_Z_THRESH_S2);
        rr.b_s2_spur_ops = static_cast<int>(s2_B_check.u_list.size());

        if (!a_valid || s1_B.V.cols == 0) continue;

        const int M_A = s1_A.V.cols;
        const int M_B = s1_B.V.cols;
        const double norm_QA = std::max(1e-12, frobNorm(Q_A));

        // --------------------------------------------------------------------
        // Zero-Memory Cross-Individual Polar Grafting (I86)
        //   Input: ONLY (V_A, u_meta_A, Q_A) and B's own V_B.
        // --------------------------------------------------------------------
        Mat R = matMul(matT(s1_B.V), s1_A.V); // M_B x M_A
        PolarTransport pt_025 = computePolarTransport(R, POLAR_SIGMA_CUT);
        PolarTransport pt_050 = computePolarTransport(R, POLAR_SIGMA_CUT_STRICT);

        rr.sigma_1 = (pt_025.sigmas.size() > 0) ? pt_025.sigmas[0] : 0.0;
        rr.sigma_2 = (pt_025.sigmas.size() > 1) ? pt_025.sigmas[1] : 0.0;
        rr.sigma_3 = (pt_025.sigmas.size() > 2) ? pt_025.sigmas[2] : 0.0;
        rr.rank_keep_025 = pt_025.rank_keep;
        rr.rank_keep_050 = pt_050.rank_keep;

        // Algebraic checks on partial isometry P^T P == Pi_keep
        Mat PtP = matMul(pt_025.Pt, pt_025.P);
        rr.ortho_err = frobNorm(matSub(PtP, pt_025.Pi_keep));

        // Pre-graft developmental readiness scores
        rr.r_grass_025 = computeReadinessGrass(pt_025, Q_A);
        rr.r_grass_050 = computeReadinessGrass(pt_050, Q_A);
        rr.r_smooth = computeReadinessSmooth(R, pt_025, Q_A);
        rr.r_fwd = computeReadinessFwd(R, Q_A);

        // Grafted operators
        Mat Q_B_025 = transportQuadWithPolar(Q_A, pt_025);
        Mat Q_B_050 = transportQuadWithPolar(Q_A, pt_050);
        rr.scale_polar_025 = frobNorm(Q_B_025) / norm_QA;
        rr.scale_polar_050 = frobNorm(Q_B_050) / norm_QA;
        rr.contraction_viol = std::max(0.0, rr.scale_polar_025 - 1.0);

        // Raw damped pseudoinverse baseline (Wave 5A/8 law)
        Mat Rplus = dampedPseudoInv(R, RAW_PINV_LAM);
        Mat Q_B_rawpinv = transportQuadWithRplus(Q_A, Rplus);
        rr.scale_raw_pinv = frobNorm(Q_B_rawpinv) / norm_QA;

        // Naive raw transplant (copies Q_A directly into B's unaligned slot indices)
        Mat Q_B_naive(M_B, M_B, 0.0);
        int mc = std::min(M_A, M_B);
        for (int i = 0; i < mc; ++i)
            for (int j = 0; j < mc; ++j)
                Q_B_naive(i, j) = Q_A(i, j);

        // Sham graft: random orthogonal rotation of Q_B_naive (norm-matched)
        Mat O_sham = randOrthoMat(rng_b, M_B);
        Mat Q_B_sham = matMul(matMul(O_sham, Q_B_naive), matT(O_sham));
        symmetrizeInPlace(Q_B_sham);

        // Zero-shot evaluation on held-out conjunctive test set
        rr.polar_025 = evalPreds(evalQuadConcept(X_test, s1_B.V, Q_B_025, u_meta_A), d_meta_test);
        rr.polar_050 = evalPreds(evalQuadConcept(X_test, s1_B.V, Q_B_050, u_meta_A), d_meta_test);
        rr.polar_gated_smooth = (1.0 - rr.r_smooth <= TAU_GATE_THRESH) ? rr.polar_025 : PredMetrics{0.0, 0.0};
        rr.polar_gated_050 = (1.0 - rr.r_grass_050 <= TAU_GATE_THRESH) ? rr.polar_050 : PredMetrics{0.0, 0.0};
        rr.naive_raw = evalPreds(evalQuadConcept(X_test, s1_B.V, Q_B_naive, u_meta_A), d_meta_test);
        rr.sham = evalPreds(evalQuadConcept(X_test, s1_B.V, Q_B_sham, u_meta_A), d_meta_test);
        rr.raw_pinv = evalPreds(evalQuadConcept(X_test, s1_B.V, Q_B_rawpinv, u_meta_A), d_meta_test);

        // --------------------------------------------------------------------
        // Bonus: 5-Shot Post-Graft Fine-Tuning vs Cold B & Online MLP Transfer
        // --------------------------------------------------------------------
        if (reg == 0 || reg == 1) {
            std::vector<std::vector<double>> Phi_shot(N_SHOT), P_shot(N_SHOT);
            std::vector<double> y_shot_u(N_SHOT), y_shot_res(N_SHOT);
            for (int i = 0; i < N_SHOT; ++i) {
                Phi_shot[i] = projectBasis(X_shot[i], s1_B.V);
                P_shot[i] = centeredPairwise(Phi_shot[i]);
                double yu = dotD(u_meta_A, Y_shot[i]);
                double q0 = evalCenteredQuad(Phi_shot[i], Q_B_025);
                y_shot_u[i] = yu;
                y_shot_res[i] = yu - q0;
            }
            // 1. POLAR_GRAFT_I86 + 5-shot residual ridge (lam=1.0 and strongly regularized lam=10.0)
            Mat dQ = fitQuadRidgeScalar(P_shot, y_shot_res, M_B, FT_RIDGE_LAM);
            Mat Q_ft = matAdd(Q_B_025, dQ);
            symmetrizeInPlace(Q_ft);
            rr.ft_polar_5shot = evalPreds(evalQuadConcept(X_test, s1_B.V, Q_ft, u_meta_A), d_meta_test);

            Mat dQ_s = fitQuadRidgeScalar(P_shot, y_shot_res, M_B, FT_RIDGE_LAM_SHRINK);
            Mat Q_ft_s = matAdd(Q_B_025, dQ_s);
            symmetrizeInPlace(Q_ft_s);
            rr.ft_polar_5shot_shrink = evalPreds(evalQuadConcept(X_test, s1_B.V, Q_ft_s, u_meta_A), d_meta_test);

            // 2. Cold B 5-shot with known donor u_meta_A (fair same-output baseline)
            Mat Q_cold = fitQuadRidgeScalar(P_shot, y_shot_u, M_B, FT_RIDGE_LAM);
            rr.ft_cold_known_u_5shot = evalPreds(evalQuadConcept(X_test, s1_B.V, Q_cold, u_meta_A), d_meta_test);

            // 3. Cold B 5-shot full multi-output quadratic ridge (no u_meta_A oracle)
            Mat W_cold_full = fitQuadRidgeMultiOut(P_shot, Y_shot, FT_RIDGE_LAM);
            std::vector<VecD> pred_cold_full(N_TEST);
            for (int i = 0; i < N_TEST; ++i) {
                auto p = centeredPairwise(projectBasis(X_test[i], s1_B.V));
                for (int d = 0; d < D; ++d) {
                    double s = 0.0;
                    for (size_t k = 0; k < p.size(); ++k) s += p[k] * W_cold_full(static_cast<int>(k), d);
                    pred_cold_full[i][d] = s;
                }
            }
            rr.ft_cold_full_5shot = evalPreds(pred_cold_full, d_meta_test);

            // 4. Unaligned latent MLP transfer (A's Phi_A->32->D weights applied to Phi_B)
            std::vector<std::vector<double>> Phi_test_B(N_TEST);
            for (int i = 0; i < N_TEST; ++i) Phi_test_B[i] = projectBasis(X_test[i], s1_B.V);
            if (M_A == M_B) {
                TinyMLP mlp_lat_ft = mlp_lat_A;
                rr.mlp_latent_0shot = evalPreds(mlp_lat_ft.predict(Phi_test_B), d_meta_test);
                mlp_lat_ft.resetOpt();
                mlp_lat_ft.trainAdam(Phi_shot, Y_shot, 40, 0.002, 0.05);
                rr.mlp_latent_5shot = evalPreds(mlp_lat_ft.predict(Phi_test_B), d_meta_test);
            }

            // 5. Cold B latent MLP trained from scratch on 5 shots (regularized)
            std::mt19937_64 rng_mlp_b(base_seed + 500 + reg);
            TinyMLP mlp_cold;
            mlp_cold.init(M_B, 32, D, rng_mlp_b);
            mlp_cold.trainAdam(Phi_shot, Y_shot, 40, 0.002, 0.05);
            rr.mlp_cold_5shot = evalPreds(mlp_cold.predict(Phi_test_B), d_meta_test);

            // 6. Honest ambient MLP baseline (raw 64-D X_A -> 64 -> 64, 0-shot & 5-shot)
            TinyMLP mlp_amb_ft = mlp_amb_A;
            rr.mlp_ambient_0shot = evalPreds(mlp_amb_ft.predict(X_test_vec), d_meta_test);
            mlp_amb_ft.resetOpt();
            mlp_amb_ft.trainAdam(X_shot_vec, Y_shot, 40, 0.002, 0.05);
            rr.mlp_ambient_5shot = evalPreds(mlp_amb_ft.predict(X_test_vec), d_meta_test);
        }
    }

    return sr;
}

} // namespace

int main() {
    auto t0 = std::chrono::steady_clock::now();

    std::vector<SeedResult> results(NUM_SEEDS);
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < NUM_SEEDS; ++s) {
        results[s] = runSeed(s);
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = omp_get_max_threads();
    #endif

    // Donor A summary
    auto colA = [&](auto fn) {
        std::vector<double> v; v.reserve(NUM_SEEDS);
        for (const auto& r : results) v.push_back(fn(r));
        return summarize(v);
    };
    auto colR = [&](int reg, auto fn) {
        std::vector<double> v; v.reserve(NUM_SEEDS);
        for (const auto& r : results) v.push_back(fn(r.reg[reg]));
        return summarize(v);
    };

    // Across all 5 * 32 = 160 recipient instances
    std::vector<double> all_r_grass_025, all_r_grass_050, all_r_smooth, all_r_fwd;
    std::vector<double> all_pred_cos, all_pred_r2;
    std::vector<double> all_pred_cos_050, all_pred_r2_050;
    std::vector<double> all_ortho_err, all_contr_viol;

    // Gating datasets
    std::vector<double> clean_rg025, clean_rg050, clean_rsmooth, clean_rfwd;
    std::vector<int> clean_lbl; // READY={0,1}, UNREADY={3,4} (n=128)
    std::vector<double> full_rg025, full_rg050, full_rsmooth, full_rfwd;
    std::vector<int> full_lbl;  // READY={0,1}, NOT_READY={2,3,4} (n=160)

    for (int reg = 0; reg < NUM_REGIMES; ++reg) {
        for (int s = 0; s < NUM_SEEDS; ++s) {
            const auto& rr = results[s].reg[reg];
            all_r_grass_025.push_back(rr.r_grass_025);
            all_r_grass_050.push_back(rr.r_grass_050);
            all_r_smooth.push_back(rr.r_smooth);
            all_r_fwd.push_back(rr.r_fwd);
            all_pred_cos.push_back(rr.polar_025.cos);
            all_pred_r2.push_back(rr.polar_025.r2);
            all_pred_cos_050.push_back(rr.polar_050.cos);
            all_pred_r2_050.push_back(rr.polar_050.r2);
            all_ortho_err.push_back(rr.ortho_err);
            all_contr_viol.push_back(rr.contraction_viol);

            full_rg025.push_back(rr.r_grass_025);
            full_rg050.push_back(rr.r_grass_050);
            full_rsmooth.push_back(rr.r_smooth);
            full_rfwd.push_back(rr.r_fwd);
            full_lbl.push_back((reg == 0 || reg == 1) ? 1 : 0);

            if (reg != 2) {
                clean_rg025.push_back(rr.r_grass_025);
                clean_rg050.push_back(rr.r_grass_050);
                clean_rsmooth.push_back(rr.r_smooth);
                clean_rfwd.push_back(rr.r_fwd);
                clean_lbl.push_back((reg == 0 || reg == 1) ? 1 : 0);
            }
        }
    }

    const double accept_thresh = 1.0 - TAU_GATE_THRESH; // 0.65 (i.e. tau <= 0.35)
    auto gate_clean_025 = evalGate(clean_rg025, clean_lbl, accept_thresh);
    auto gate_clean_050 = evalGate(clean_rg050, clean_lbl, accept_thresh);
    auto gate_clean_smooth = evalGate(clean_rsmooth, clean_lbl, accept_thresh);
    auto gate_clean_fwd = evalGate(clean_rfwd, clean_lbl, accept_thresh);

    auto gate_full_025 = evalGate(full_rg025, full_lbl, accept_thresh);
    auto gate_full_050 = evalGate(full_rg050, full_lbl, accept_thresh);
    auto gate_full_smooth = evalGate(full_rsmooth, full_lbl, accept_thresh);
    auto gate_full_fwd = evalGate(full_rfwd, full_lbl, accept_thresh);

    auto ortho_stat = summarize(all_ortho_err);
    auto contr_stat = summarize(all_contr_viol);

    int total_b_spur = 0;
    for (int reg = 0; reg < NUM_REGIMES; ++reg)
        for (int s = 0; s < NUM_SEEDS; ++s)
            total_b_spur += results[s].reg[reg].b_s2_spur_ops;

    // ------------------------------------------------------------------------
    // Console Summary
    // ------------------------------------------------------------------------
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== Campaign 09 Wave 13 (I86): Inter-Individual Polar Grafting ===\n";
    std::cout << "Seeds=" << NUM_SEEDS << " D=" << D << " N_A=" << N_A << " N_B=" << N_B
              << " N_test=" << N_TEST << " Threads=" << n_threads
              << " Wall=" << std::setprecision(1) << wall_ms << " ms\n" << std::setprecision(4);
    std::cout << "Donor A: S1=" << colA([](const auto& r){ return r.a_s1_ops; }).mean
              << " S2=" << colA([](const auto& r){ return r.a_s2_ops; }).mean
              << " SubCos=" << colA([](const auto& r){ return r.a_subspace_cos; }).mean
              << " AxisCos=" << colA([](const auto& r){ return r.a_axis_cos; }).mean
              << " SelfCos=" << colA([](const auto& r){ return r.a_self.cos; }).mean
              << " SelfR2=" << colA([](const auto& r){ return r.a_self.r2; }).mean
              << " | B_SpurS2=" << total_b_spur << "/" << (NUM_REGIMES * NUM_SEEDS) << "\n\n";

    std::cout << std::left << std::setw(21) << "Regime"
              << std::right << std::setw(8) << "sig1,2"
              << std::setw(8) << "tg025"
              << std::setw(8) << "tg050"
              << std::setw(8) << "tSmth"
              << std::setw(9) << "Pol025"
              << std::setw(9) << "PolR2"
              << std::setw(9) << "Pol050"
              << std::setw(9) << "Naive"
              << std::setw(9) << "Sham"
              << std::setw(9) << "Pinv"
              << std::setw(10) << "PinvScl" << "\n";
    for (int reg = 0; reg < NUM_REGIMES; ++reg) {
        std::cout << std::left << std::setw(21) << REGIME_NAMES[reg]
                  << std::right << std::setprecision(2)
                  << std::setw(4) << colR(reg, [](const auto& x){ return x.sigma_1; }).mean
                  << "," << std::setw(3) << colR(reg, [](const auto& x){ return x.sigma_2; }).mean
                  << std::setprecision(3)
                  << std::setw(8) << (1.0 - colR(reg, [](const auto& x){ return x.r_grass_025; }).mean)
                  << std::setw(8) << (1.0 - colR(reg, [](const auto& x){ return x.r_grass_050; }).mean)
                  << std::setw(8) << (1.0 - colR(reg, [](const auto& x){ return x.r_smooth; }).mean)
                  << std::setw(9) << colR(reg, [](const auto& x){ return x.polar_025.cos; }).mean
                  << std::setw(9) << colR(reg, [](const auto& x){ return x.polar_025.r2; }).mean
                  << std::setw(9) << colR(reg, [](const auto& x){ return x.polar_050.cos; }).mean
                  << std::setw(9) << colR(reg, [](const auto& x){ return x.naive_raw.cos; }).mean
                  << std::setw(9) << colR(reg, [](const auto& x){ return x.sham.cos; }).mean
                  << std::setw(9) << colR(reg, [](const auto& x){ return x.raw_pinv.cos; }).mean
                  << std::setw(10) << std::setprecision(2)
                  << colR(reg, [](const auto& x){ return x.scale_raw_pinv; }).mean << "\n";
    }

    std::cout << std::setprecision(4) << "\nReadiness Predictivity (n=" << all_pred_cos.size() << "):\n"
              << "  r(Readiness_grass_025, Graft_PredCos) = " << pearsonR(all_r_grass_025, all_pred_cos)
              << "  rho = " << spearmanRho(all_r_grass_025, all_pred_cos) << "\n"
              << "  r(Readiness_grass_050, Graft_PredCos) = " << pearsonR(all_r_grass_050, all_pred_cos)
              << "  (vs Pol050: " << pearsonR(all_r_grass_050, all_pred_cos_050) << ")\n"
              << "  r(Readiness_smooth,    Graft_PredCos) = " << pearsonR(all_r_smooth, all_pred_cos)
              << "  rho = " << spearmanRho(all_r_smooth, all_pred_cos)
              << "  r(vs R2) = " << pearsonR(all_r_smooth, all_pred_r2) << "\n"
              << "  r(Readiness_fwd,       Graft_PredCos) = " << pearsonR(all_r_fwd, all_pred_cos)
              << "  rho = " << spearmanRho(all_r_fwd, all_pred_cos) << "\n";

    std::cout << "\nReadiness-Gated Admission (tau <= 0.35):\n"
              << "  Clean ({ROT40,TILT35} vs {MISS1,DISJOINT}, n=128):\n"
              << "    tau_grass_025: AUROC=" << gate_clean_025.auroc << " P=" << gate_clean_025.precision
              << " R=" << gate_clean_025.recall << " F1=" << gate_clean_025.f1 << "\n"
              << "    tau_grass_050: AUROC=" << gate_clean_050.auroc << " P=" << gate_clean_050.precision
              << " R=" << gate_clean_050.recall << " F1=" << gate_clean_050.f1 << "\n"
              << "    tau_smooth:    AUROC=" << gate_clean_smooth.auroc << " P=" << gate_clean_smooth.precision
              << " R=" << gate_clean_smooth.recall << " F1=" << gate_clean_smooth.f1 << "\n"
              << "  All-5 ({ROT40,TILT35} vs {TILT65,MISS1,DISJOINT}, n=160):\n"
              << "    tau_grass_025: AUROC=" << gate_full_025.auroc << " P=" << gate_full_025.precision
              << " R=" << gate_full_025.recall << " F1=" << gate_full_025.f1 << "\n"
              << "    tau_grass_050: AUROC=" << gate_full_050.auroc << " P=" << gate_full_050.precision
              << " R=" << gate_full_050.recall << " F1=" << gate_full_050.f1 << "\n"
              << "    tau_smooth:    AUROC=" << gate_full_smooth.auroc << " P=" << gate_full_smooth.precision
              << " R=" << gate_full_smooth.recall << " F1=" << gate_full_smooth.f1 << "\n";

    std::cout << "\n5-Shot Post-Graft Adaptation (Cos / R2):\n";
    for (int reg = 0; reg < 2; ++reg) {
        std::cout << "  " << REGIME_NAMES[reg] << ":\n"
                  << "    Polar_0shot:       " << colR(reg, [](const auto& x){ return x.polar_025.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.polar_025.r2; }).mean << "\n"
                  << "    Polar_5shot_lam1:  " << colR(reg, [](const auto& x){ return x.ft_polar_5shot.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.ft_polar_5shot.r2; }).mean << "\n"
                  << "    Polar_5shot_lam10: " << colR(reg, [](const auto& x){ return x.ft_polar_5shot_shrink.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.ft_polar_5shot_shrink.r2; }).mean << "\n"
                  << "    ColdB_5shot_u:     " << colR(reg, [](const auto& x){ return x.ft_cold_known_u_5shot.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.ft_cold_known_u_5shot.r2; }).mean << "\n"
                  << "    ColdB_5shot_full:  " << colR(reg, [](const auto& x){ return x.ft_cold_full_5shot.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.ft_cold_full_5shot.r2; }).mean << "\n"
                  << "    MLP_latent_0shot:  " << colR(reg, [](const auto& x){ return x.mlp_latent_0shot.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.mlp_latent_0shot.r2; }).mean << "\n"
                  << "    MLP_latent_5shot:  " << colR(reg, [](const auto& x){ return x.mlp_latent_5shot.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.mlp_latent_5shot.r2; }).mean << "\n"
                  << "    MLP_cold_5shot:    " << colR(reg, [](const auto& x){ return x.mlp_cold_5shot.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.mlp_cold_5shot.r2; }).mean << "\n"
                  << "    MLP_ambient_0shot: " << colR(reg, [](const auto& x){ return x.mlp_ambient_0shot.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.mlp_ambient_0shot.r2; }).mean << "\n"
                  << "    MLP_ambient_5shot: " << colR(reg, [](const auto& x){ return x.mlp_ambient_5shot.cos; }).mean
                  << " / " << colR(reg, [](const auto& x){ return x.mlp_ambient_5shot.r2; }).mean << "\n";
    }

    // ------------------------------------------------------------------------
    // Write JSON Artifact
    // ------------------------------------------------------------------------
    const std::string out_path = "/home/olostan/code/SynapticContinuum/docs/campaign09_evidence/wave13_inter_indiv_graft.json";
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());
    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "Failed to write " << out_path << "\n";
        return 1;
    }

    ofs << "{\n"
        << "  \"experiment\": \"c09_wave13_inter_indiv_graft\",\n"
        << "  \"hypothesis\": \"I86\",\n"
        << "  \"host\": \"x299 (CPU, " << n_threads << " OpenMP threads)\",\n"
        << "  \"D\": " << D << ",\n"
        << "  \"n_seeds\": " << NUM_SEEDS << ",\n"
        << "  \"N_A\": " << N_A << ",\n"
        << "  \"N_B\": " << N_B << ",\n"
        << "  \"N_test\": " << N_TEST << ",\n"
        << "  \"N_shot\": " << N_SHOT << ",\n"
        << "  \"noise_std\": " << std::fixed << std::setprecision(3) << NOISE_STD << ",\n"
        << "  \"polar_sigma_cut\": " << POLAR_SIGMA_CUT << ",\n"
        << "  \"polar_sigma_cut_strict\": " << POLAR_SIGMA_CUT_STRICT << ",\n"
        << "  \"tau_gate_thresh\": " << TAU_GATE_THRESH << ",\n"
        << "  \"raw_pinv_lam\": " << RAW_PINV_LAM << ",\n"
        << "  \"ft_ridge_lam\": " << FT_RIDGE_LAM << ",\n"
        << "  \"ft_ridge_lam_shrink\": " << FT_RIDGE_LAM_SHRINK << ",\n"
        << "  \"scope_note\": \"Shared ambient sensor/output space R^64; zero shared raw memories or conjunctive examples; independent Stage-1 basis discovery.\",\n"
        << "  \"donor_A\": {\n"
        << "    \"S1_ops\": " << jsonStat(colA([](const auto& r){ return r.a_s1_ops; })) << ",\n"
        << "    \"S2_ops\": " << jsonStat(colA([](const auto& r){ return r.a_s2_ops; })) << ",\n"
        << "    \"SubspaceCos\": " << jsonStat(colA([](const auto& r){ return r.a_subspace_cos; })) << ",\n"
        << "    \"AxisCos_u_meta\": " << jsonStat(colA([](const auto& r){ return r.a_axis_cos; })) << ",\n"
        << "    \"Self_PredCos\": " << jsonStat(colA([](const auto& r){ return r.a_self.cos; })) << ",\n"
        << "    \"Self_R2\": " << jsonStat(colA([](const auto& r){ return r.a_self.r2; })) << "\n"
        << "  },\n"
        << "  \"recipient_regimes\": {\n";

    for (int reg = 0; reg < NUM_REGIMES; ++reg) {
        int acc_g025 = 0, acc_g050 = 0, acc_sm = 0, acc_fwd = 0;
        for (int s = 0; s < NUM_SEEDS; ++s) {
            const auto& rr = results[s].reg[reg];
            if (rr.r_grass_025 >= accept_thresh) ++acc_g025;
            if (rr.r_grass_050 >= accept_thresh) ++acc_g050;
            if (rr.r_smooth >= accept_thresh) ++acc_sm;
            if (rr.r_fwd >= accept_thresh) ++acc_fwd;
        }
        ofs << "    \"" << REGIME_NAMES[reg] << "\": {\n"
            << "      \"B_S1_ops\": " << jsonStat(colR(reg, [](const auto& x){ return x.b_s1_ops; })) << ",\n"
            << "      \"B_SubspaceCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.b_subspace_cos; })) << ",\n"
            << "      \"B_SpurS2_ops\": " << jsonStat(colR(reg, [](const auto& x){ return x.b_s2_spur_ops; })) << ",\n"
            << "      \"sigmas\": ["
            << jsonStat(colR(reg, [](const auto& x){ return x.sigma_1; })) << ", "
            << jsonStat(colR(reg, [](const auto& x){ return x.sigma_2; })) << ", "
            << jsonStat(colR(reg, [](const auto& x){ return x.sigma_3; })) << "],\n"
            << "      \"rank_keep_025\": " << jsonStat(colR(reg, [](const auto& x){ return x.rank_keep_025; })) << ",\n"
            << "      \"rank_keep_050\": " << jsonStat(colR(reg, [](const auto& x){ return x.rank_keep_050; })) << ",\n"
            << "      \"tau_grass_025\": " << jsonStat(colR(reg, [](const auto& x){ return 1.0 - x.r_grass_025; })) << ",\n"
            << "      \"tau_grass_050\": " << jsonStat(colR(reg, [](const auto& x){ return 1.0 - x.r_grass_050; })) << ",\n"
            << "      \"tau_smooth\": " << jsonStat(colR(reg, [](const auto& x){ return 1.0 - x.r_smooth; })) << ",\n"
            << "      \"tau_fwd\": " << jsonStat(colR(reg, [](const auto& x){ return 1.0 - x.r_fwd; })) << ",\n"
            << "      \"Readiness_grass_025\": " << jsonStat(colR(reg, [](const auto& x){ return x.r_grass_025; })) << ",\n"
            << "      \"Readiness_grass_050\": " << jsonStat(colR(reg, [](const auto& x){ return x.r_grass_050; })) << ",\n"
            << "      \"Readiness_smooth\": " << jsonStat(colR(reg, [](const auto& x){ return x.r_smooth; })) << ",\n"
            << "      \"Readiness_fwd\": " << jsonStat(colR(reg, [](const auto& x){ return x.r_fwd; })) << ",\n"
            << std::fixed << std::setprecision(4)
            << "      \"accept_rate_tau035\": {\"tau_grass_025\": " << (static_cast<double>(acc_g025) / NUM_SEEDS)
            << ", \"tau_grass_050\": " << (static_cast<double>(acc_g050) / NUM_SEEDS)
            << ", \"tau_smooth\": " << (static_cast<double>(acc_sm) / NUM_SEEDS)
            << ", \"tau_fwd\": " << (static_cast<double>(acc_fwd) / NUM_SEEDS) << "},\n"
            << "      \"POLAR_GRAFT_I86_025\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_025.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_025.r2; }))
            << ", \"ScaleRatio\": " << jsonStat(colR(reg, [](const auto& x){ return x.scale_polar_025; })) << "},\n"
            << "      \"POLAR_GRAFT_I86_050\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_050.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_050.r2; }))
            << ", \"ScaleRatio\": " << jsonStat(colR(reg, [](const auto& x){ return x.scale_polar_050; })) << "},\n"
            << "      \"POLAR_GRAFT_GATED_SMOOTH\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_gated_smooth.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_gated_smooth.r2; })) << "},\n"
            << "      \"POLAR_GRAFT_GATED_050\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_gated_050.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_gated_050.r2; })) << "},\n"
            << "      \"NAIVE_RAW_TRANSPLANT\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.naive_raw.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.naive_raw.r2; })) << "},\n"
            << "      \"SHAM_GRAFT\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.sham.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.sham.r2; })) << "},\n"
            << "      \"RAW_PINV_GRAFT\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.raw_pinv.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.raw_pinv.r2; }))
            << ", \"ScaleRatio\": " << jsonStat(colR(reg, [](const auto& x){ return x.scale_raw_pinv; }), 2) << "},\n"
            << "      \"COLD_B_NO_GRAFT\": {\"PredCos\": {\"mean\": 0.0000, \"std\": 0.0000}, \"R2\": {\"mean\": 0.0000, \"std\": 0.0000}}\n"
            << "    }" << (reg == NUM_REGIMES - 1 ? "\n" : ",\n");
    }

    ofs << "  },\n"
        << "  \"readiness_predictivity_n160\": {\n"
        << std::fixed << std::setprecision(4)
        << "    \"Readiness_grass_025\": {\"pearson_r_vs_cos\": " << pearsonR(all_r_grass_025, all_pred_cos)
        << ", \"spearman_rho_vs_cos\": " << spearmanRho(all_r_grass_025, all_pred_cos)
        << ", \"pearson_r_vs_r2\": " << pearsonR(all_r_grass_025, all_pred_r2) << "},\n"
        << "    \"Readiness_grass_050\": {\"pearson_r_vs_cos025\": " << pearsonR(all_r_grass_050, all_pred_cos)
        << ", \"pearson_r_vs_cos050\": " << pearsonR(all_r_grass_050, all_pred_cos_050)
        << ", \"spearman_rho_vs_cos050\": " << spearmanRho(all_r_grass_050, all_pred_cos_050)
        << ", \"pearson_r_vs_r2_050\": " << pearsonR(all_r_grass_050, all_pred_r2_050) << "},\n"
        << "    \"Readiness_smooth\": {\"pearson_r_vs_cos\": " << pearsonR(all_r_smooth, all_pred_cos)
        << ", \"spearman_rho_vs_cos\": " << spearmanRho(all_r_smooth, all_pred_cos)
        << ", \"pearson_r_vs_r2\": " << pearsonR(all_r_smooth, all_pred_r2) << "},\n"
        << "    \"Readiness_fwd\": {\"pearson_r_vs_cos\": " << pearsonR(all_r_fwd, all_pred_cos)
        << ", \"spearman_rho_vs_cos\": " << spearmanRho(all_r_fwd, all_pred_cos)
        << ", \"pearson_r_vs_r2\": " << pearsonR(all_r_fwd, all_pred_r2) << "}\n"
        << "  },\n"
        << "  \"admission_gate_tau_le_035\": {\n"
        << "    \"clean_READY_vs_UNREADY_n128\": {\n"
        << "      \"tau_grass_025\": " << jsonGate(gate_clean_025) << ",\n"
        << "      \"tau_grass_050\": " << jsonGate(gate_clean_050) << ",\n"
        << "      \"tau_smooth\": " << jsonGate(gate_clean_smooth) << ",\n"
        << "      \"tau_fwd\": " << jsonGate(gate_clean_fwd) << "\n"
        << "    },\n"
        << "    \"all5_READY_vs_NOTREADY_n160\": {\n"
        << "      \"tau_grass_025\": " << jsonGate(gate_full_025) << ",\n"
        << "      \"tau_grass_050\": " << jsonGate(gate_full_050) << ",\n"
        << "      \"tau_smooth\": " << jsonGate(gate_full_smooth) << ",\n"
        << "      \"tau_fwd\": " << jsonGate(gate_full_fwd) << "\n"
        << "    }\n"
        << "  },\n"
        << "  \"five_shot_adaptation\": {\n";

    for (int reg = 0; reg < 2; ++reg) {
        ofs << "    \"" << REGIME_NAMES[reg] << "\": {\n"
            << "      \"POLAR_GRAFT_0SHOT\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_025.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.polar_025.r2; })) << "},\n"
            << "      \"POLAR_GRAFT_5SHOT_LAM1\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.ft_polar_5shot.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.ft_polar_5shot.r2; })) << "},\n"
            << "      \"POLAR_GRAFT_5SHOT_LAM10\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.ft_polar_5shot_shrink.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.ft_polar_5shot_shrink.r2; })) << "},\n"
            << "      \"COLD_B_5SHOT_KNOWN_U\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.ft_cold_known_u_5shot.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.ft_cold_known_u_5shot.r2; })) << "},\n"
            << "      \"COLD_B_5SHOT_FULL_QUAD\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.ft_cold_full_5shot.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.ft_cold_full_5shot.r2; })) << "},\n"
            << "      \"MLP_UNALIGNED_LATENT_0SHOT\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_latent_0shot.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_latent_0shot.r2; })) << "},\n"
            << "      \"MLP_UNALIGNED_LATENT_5SHOT\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_latent_5shot.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_latent_5shot.r2; })) << "},\n"
            << "      \"MLP_COLD_B_5SHOT\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_cold_5shot.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_cold_5shot.r2; })) << "},\n"
            << "      \"MLP_AMBIENT_0SHOT\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_ambient_0shot.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_ambient_0shot.r2; })) << "},\n"
            << "      \"MLP_AMBIENT_5SHOT\": {\"PredCos\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_ambient_5shot.cos; }))
            << ", \"R2\": " << jsonStat(colR(reg, [](const auto& x){ return x.mlp_ambient_5shot.r2; })) << "}\n"
            << "    }" << (reg == 1 ? "\n" : ",\n");
    }

    ofs << "  },\n"
        << "  \"diagnostics\": {\n"
        << "    \"B_Total_SpurS2_FP\": " << total_b_spur << ",\n"
        << std::scientific << std::setprecision(3)
        << "    \"Polar_Max_Ortho_Err\": " << ortho_stat.max_v << ",\n"
        << "    \"Polar_Max_Contraction_Violation\": " << contr_stat.max_v << "\n"
        << "  },\n"
        << std::fixed << std::setprecision(2)
        << "  \"total_wall_ms\": " << wall_ms << "\n"
        << "}\n";
    ofs.close();
    std::cout << "\nWrote " << out_path << "\n";
    return 0;
}
