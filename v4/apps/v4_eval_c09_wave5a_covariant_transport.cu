// Campaign 09 Wave 5A — Covariant Representational Transport (I80)
//
// Scientific Question (I80):
//   "How might an individual's acquired representations remain meaningful as
//    its organization itself changes?"
//
// Crucible: O(64)-rotated 3-Era lifelong developmental benchmark
//   D = 64, n = 32 independent seeds, N_1 = 240, N_2 = 240, N_test = 240.
//   ZERO raw Era-1 data replay in Era 2 or Era 3!
//
//   Era 1 (Initial Development):
//     Delta_1(x) = a1*u1*<v1,x> + a2*u2*<v2,x>
//                + am1*u_meta1*(<v1,x>*<v2,x>) + eps
//     Extracts Stage-1 basis V_1 in R^{64x2} (Phi_1 = V_1^T x) and Stage-2
//     symmetric bilinear form Q_1 in R^{2x2} with output direction u_meta1.
//
//   Era 2 (Organizational Evolution, ZERO Era-1 replay):
//     v1' = cos(35 deg)*v1 + sin(35 deg)*v2
//     v2' = -sin(35 deg)*v1 + cos(35 deg)*v2
//     Delta_2(x) = a1'*u1*<v1',x> + a2'*u2*<v2',x> + a3*u3*<v3,x>
//                + ac*u_cross*(<v1,x>*<v3,x>) + eps
//     Stage-1 basis rotates and expands V_1 -> V_2 in R^{64x3}.
//     Cross-era conjunctive law T^(2)_{1x2} couples Era-1 v1 with Era-2 v3.
//
//   Held-Out Tests (zero raw Era-1 replay):
//     1. Era1_Retain     : cosine on u_meta1 * (<v1,x>*<v2,x>) after Era 2
//     2. CrossEra_Unlock : cosine on u_cross * (<v1,x>*<v3,x>) after Era 2
//     3. SlotEvict_Protect (hard capacity cap M_cap = 3):
//        Existing slots hold {v1 (load-bearing, a=0.55),
//                             v2 (load-bearing, a=0.55),
//                             v_idle (no Stage-2 load, a=0.90)}.
//        A strong new Era-3 direction v_new (a=1.10) arrives.
//        Measure BOTH Era1_Retain (protection of v1,v2) AND NewSlot_Capture
//        (ability to recycle v_idle to admit v_new).
//
// 5 Competing Arms (paired on exact same O(64)-rotated data per seed):
//   1. COVARIANT_TRANSPORT_I80 : R = V_2^T V_1, R+ = (R^T R + lam I)^-1 R^T,
//                                Q_new = (R+)^T Q_old R+; eviction uses
//                                transport loss ||Q_old - R^T Q_new R||_F.
//   2. FREEZE_AND_APPEND       : Freezes V_1 verbatim, appends orthogonal
//                                residual from Era 2. Strong honest baseline!
//   3. ANCHOR_REGROUND         : Keeps K_anc=16 compressed Era-1 anchors
//                                (x_a, q_a = phi1(x_a)^T Q1 phi1(x_a)) and
//                                re-fits Q_new in Phi_2 via ridge regression.
//   4. NAIVE_NO_TRANSPORT      : V_1 -> V_2 with raw untransported Q_1 indices;
//                                bottom-up singular-value eviction.
//   5. ONLINE_MLP_EWC          : 2-layer tanh MLP (64->64->64, Adam) trained
//                                sequentially Era 1 -> Era 2 (and Era 3) with
//                                diagonal Fisher EWC penalty.
//
// Build:
//   PATH=/usr/local/cuda-13.5/bin:$PATH nvcc -O3 -std=c++20 -arch=sm_86 \
//     v4/apps/v4_eval_c09_wave5a_covariant_transport.cu \
//     -o /tmp/v4_eval_c09_wave5a_covariant_transport
// Run:
//   CUDA_VISIBLE_DEVICES=0 /tmp/v4_eval_c09_wave5a_covariant_transport

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
constexpr int N_ERA1 = 240;
constexpr int N_ERA2 = 240;
constexpr int N_ERA3 = 240;
constexpr int N_TEST = 240;
constexpr int K_ANC = 16;
constexpr int M_CAP = 3;

constexpr double THETA_DEG = 35.0;
constexpr double THETA_RAD = THETA_DEG * 3.14159265358979323846 / 180.0;

constexpr double ALPHA_1 = 1.00;
constexpr double ALPHA_2 = 0.85;
constexpr double ALPHA_META1 = 0.90;

constexpr double ALPHA_1P = 1.00;
constexpr double ALPHA_2P = 0.80;
constexpr double ALPHA_3 = 0.95;
constexpr double ALPHA_CROSS = 0.90;

constexpr double ALPHA_EVICT_LOAD = 0.55;
constexpr double ALPHA_EVICT_IDLE = 0.90;
constexpr double ALPHA_EVICT_NEW = 1.10;

constexpr double NOISE_STD = 0.15;
constexpr double TRANSPORT_LAM = 1e-3;
constexpr double RIDGE_LAM_S2 = 1e-2;
constexpr double RIDGE_LAM_ANC = 1e-2;

// MLP + EWC hyperparameters
constexpr int MLP_H = 64;
constexpr int MLP_EPOCHS = 180;
constexpr float MLP_LR = 0.004f;
constexpr float MLP_WD = 0.001f;
constexpr float EWC_LAMBDA = 40.0f;

constexpr int NUM_ARMS = 5;
const char* ARM_NAMES[NUM_ARMS] = {
    "COVARIANT_TRANSPORT_I80",
    "FREEZE_AND_APPEND",
    "ANCHOR_REGROUND",
    "NAIVE_NO_TRANSPORT",
    "ONLINE_MLP_EWC"
};

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                    \
                     __FILE__, __LINE__, cudaGetErrorString(err));           \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

struct VecD {
    double v[D];
};

inline double dotD(const double* a, const double* b, int n = D) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double normD(const double* a, int n = D) {
    return std::sqrt(std::max(0.0, dotD(a, a, n)));
}

inline void normalizeD(double* a, int n = D) {
    double nm = normD(a, n);
    if (nm > 1e-12) {
        double inv = 1.0 / nm;
        for (int i = 0; i < n; ++i) a[i] *= inv;
    }
}

struct Mat {
    int rows = 0;
    int cols = 0;
    std::vector<double> data;
    Mat() = default;
    Mat(int r, int c, double val = 0.0) : rows(r), cols(c), data(static_cast<size_t>(r) * c, val) {}
    double& operator()(int r, int c) { return data[static_cast<size_t>(r) * cols + c]; }
    double operator()(int r, int c) const { return data[static_cast<size_t>(r) * cols + c]; }
};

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

double frobNorm(const Mat& A) {
    double s = 0.0;
    for (double x : A.data) s += x * x;
    return std::sqrt(s);
}

Mat matSub(const Mat& A, const Mat& B) {
    Mat C(A.rows, A.cols, 0.0);
    for (size_t i = 0; i < A.data.size(); ++i) C.data[i] = A.data[i] - B.data[i];
    return C;
}

// Gauss-Jordan linear solve for small n x n symmetric positive-definite matrices.
bool solveLinear(Mat A, std::vector<double> b, std::vector<double>& x) {
    int n = A.rows;
    x.assign(n, 0.0);
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::abs(A(col, col));
        for (int r = col + 1; r < n; ++r) {
            if (std::abs(A(r, col)) > best) {
                best = std::abs(A(r, col));
                piv = r;
            }
        }
        if (best < 1e-14) return false;
        if (piv != col) {
            for (int j = col; j < n; ++j) std::swap(A(col, j), A(piv, j));
            std::swap(b[col], b[piv]);
        }
        double inv = 1.0 / A(col, col);
        for (int j = col; j < n; ++j) A(col, j) *= inv;
        b[col] *= inv;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = A(r, col);
            for (int j = col; j < n; ++j) A(r, j) -= f * A(col, j);
            b[r] -= f * b[col];
        }
    }
    x = b;
    return true;
}

Mat invertSmall(const Mat& A) {
    int n = A.rows;
    Mat inv(n, n, 0.0);
    for (int j = 0; j < n; ++j) {
        std::vector<double> e(n, 0.0), col;
        e[j] = 1.0;
        solveLinear(A, e, col);
        for (int i = 0; i < n; ++i) inv(i, j) = col[i];
    }
    return inv;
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
    Mat sv(n, n, 0.0);
    for (int j = 0; j < n; ++j) {
        evals[j] = A(idx[j], idx[j]);
        for (int i = 0; i < n; ++i) sv(i, j) = evecs(i, idx[j]);
    }
    evecs = std::move(sv);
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
        for (int i = 0; i < C; ++i)
            for (int j = i; j < C; ++j) {
                double s = 0.0;
                for (int r = 0; r < R; ++r) s += M(r, i) * M(r, j);
                G(i, j) = s; G(j, i) = s;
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
        for (int i = 0; i < R; ++i)
            for (int j = i; j < R; ++j) {
                double s = 0.0;
                for (int c = 0; c < C; ++c) s += M(i, c) * M(j, c);
                G(i, j) = s; G(j, i) = s;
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

// Compute damped pseudoinverse R^+ = (R^T R + lam I)^{-1} R^T and transport Q.
struct TransportResult {
    Mat Q_new;      // M2 x M2
    Mat R;          // M2 x M1
    double loss;    // ||Q_old - R^T Q_new R||_F
};

TransportResult covariantTransport(const Mat& V_old, const Mat& V_new, const Mat& Q_old, double lam) {
    int M1 = V_old.cols;
    int M2 = V_new.cols;
    Mat R = matMul(matT(V_new), V_old); // M2 x M1
    Mat RtR = matMul(matT(R), R);       // M1 x M1
    for (int i = 0; i < M1; ++i) RtR(i, i) += lam;
    Mat inv = invertSmall(RtR);
    Mat Rplus = matMul(inv, matT(R));   // M1 x M2
    Mat Q_new = matMul(matMul(matT(Rplus), Q_old), Rplus); // M2 x M2
    // Symmetrize Q_new
    for (int i = 0; i < M2; ++i)
        for (int j = i + 1; j < M2; ++j) {
            double avg = 0.5 * (Q_new(i, j) + Q_new(j, i));
            Q_new(i, j) = avg;
            Q_new(j, i) = avg;
        }
    Mat Q_back = matMul(matMul(matT(R), Q_new), R); // M1 x M1
    double loss = frobNorm(matSub(Q_old, Q_back));
    return {Q_new, R, loss};
}

// Build centered symmetric pairwise feature vector P(phi) of length M*(M+1)/2.
void pairwiseFeatures(const double* phi, int M, double* out) {
    int idx = 0;
    for (int a = 0; a < M; ++a) {
        for (int b = a; b < M; ++b) {
            double val = phi[a] * phi[b];
            if (a == b) val -= 1.0; // center diagonal for zero-mean unit-var Gaussian
            out[idx++] = val;
        }
    }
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

double evalQuad(const double* phi, const Mat& Q) {
    int M = Q.rows;
    double s = 0.0;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < M; ++j)
            s += phi[i] * Q(i, j) * phi[j];
    return s;
}

// Fit Stage-2 operator (u_meta, Q) from residuals r_i and Stage-1 basis V (D x M).
void fitStage2(const std::vector<double>& X, const std::vector<double>& R_res,
               int N, const Mat& V, VecD& u_meta, Mat& Q_out) {
    int M = V.cols;
    int P = M * (M + 1) / 2;
    std::vector<double> Pmat(static_cast<size_t>(N) * P, 0.0);
    std::vector<double> phi(M, 0.0);
    for (int i = 0; i < N; ++i) {
        const double* xi = &X[i * D];
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += V(d, m) * xi[d];
            phi[m] = s;
        }
        pairwiseFeatures(phi.data(), M, &Pmat[i * P]);
    }
    // Cross-covariance H = (1/N) * R_res^T * Pmat  (D x P)
    Mat H(D, P, 0.0);
    double invN = 1.0 / static_cast<double>(N);
    for (int i = 0; i < N; ++i) {
        const double* ri = &R_res[i * D];
        const double* pi = &Pmat[i * P];
        for (int d = 0; d < D; ++d) {
            double rd = ri[d] * invN;
            for (int p = 0; p < P; ++p) H(d, p) += rd * pi[p];
        }
    }
    SVDResult svd = computeSVD(H, 1);
    for (int d = 0; d < D; ++d) u_meta.v[d] = svd.U(d, 0);
    normalizeD(u_meta.v);

    // Ridge regression for scalar projection y_i = <u_meta, r_i> onto P(phi(x_i)).
    Mat A(P, P, 0.0);
    std::vector<double> b(P, 0.0);
    for (int i = 0; i < N; ++i) {
        double y = dotD(u_meta.v, &R_res[i * D]);
        const double* pi = &Pmat[i * P];
        for (int p = 0; p < P; ++p) {
            b[p] += pi[p] * y;
            for (int q = p; q < P; ++q) {
                A(p, q) += pi[p] * pi[q];
            }
        }
    }
    for (int p = 0; p < P; ++p) {
        A(p, p) = A(p, p) * invN + RIDGE_LAM_S2;
        b[p] *= invN;
        for (int q = p + 1; q < P; ++q) {
            A(q, p) = A(p, q) * invN;
            A(p, q) = A(q, p);
        }
    }
    std::vector<double> c;
    solveLinear(A, b, c);
    symVecToMat(c, M, Q_out);
}

// Re-fit Q_new in basis V_new from compressed Era-1 anchors (x_a, q_a) via ridge regression.
Mat regroundFromAnchors(const Mat& V_new, const std::vector<double>& anc_X,
                        const std::vector<double>& anc_q, int K) {
    int M = V_new.cols;
    int P = M * (M + 1) / 2;
    std::vector<double> phi(M, 0.0);
    std::vector<double> pf(P, 0.0);
    Mat A(P, P, 0.0);
    std::vector<double> b(P, 0.0);
    double invK = 1.0 / static_cast<double>(K);
    for (int a = 0; a < K; ++a) {
        const double* xa = &anc_X[a * D];
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += V_new(d, m) * xa[d];
            phi[m] = s;
        }
        // Raw (uncentered) quadratic features so q_a = phi^T Q phi is exact!
        int idx = 0;
        for (int i = 0; i < M; ++i)
            for (int j = i; j < M; ++j)
                pf[idx++] = phi[i] * phi[j];
        for (int p = 0; p < P; ++p) {
            b[p] += pf[p] * anc_q[a];
            for (int q = p; q < P; ++q) A(p, q) += pf[p] * pf[q];
        }
    }
    for (int p = 0; p < P; ++p) {
        A(p, p) = A(p, p) * invK + RIDGE_LAM_ANC;
        b[p] *= invK;
        for (int q = p + 1; q < P; ++q) {
            A(q, p) = A(p, q) * invK;
            A(p, q) = A(q, p);
        }
    }
    std::vector<double> c;
    solveLinear(A, b, c);
    Mat Q;
    symVecToMat(c, M, Q);
    return Q;
}

// Fit Stage-1 basis V (D x M) and linear residual from transitions (X, Y).
void fitStage1(const std::vector<double>& X, const std::vector<double>& Y, int N, int M,
               Mat& V_out, std::vector<double>& sigmas, std::vector<double>& R_res) {
    Mat C(D, D, 0.0);
    double invN = 1.0 / static_cast<double>(N);
    for (int i = 0; i < N; ++i) {
        const double* xi = &X[i * D];
        const double* yi = &Y[i * D];
        for (int r = 0; r < D; ++r) {
            double yr = yi[r] * invN;
            for (int c = 0; c < D; ++c) C(r, c) += yr * xi[c];
        }
    }
    SVDResult svd = computeSVD(C, M);
    V_out = svd.V; // D x M
    sigmas = svd.sigma;
    R_res = Y;
    for (int i = 0; i < N; ++i) {
        const double* xi = &X[i * D];
        double* ri = &R_res[i * D];
        for (int m = 0; m < M; ++m) {
            double proj = 0.0;
            for (int d = 0; d < D; ++d) proj += V_out(d, m) * xi[d];
            double coef = svd.sigma[m] * proj;
            for (int d = 0; d < D; ++d) ri[d] -= coef * svd.U(d, m);
        }
    }
}

// Orthogonalize vector w against columns of V (2-pass MGS) and normalize.
VecD orthogonalizeAgainst(const double* w, const Mat& V) {
    VecD r;
    for (int d = 0; d < D; ++d) r.v[d] = w[d];
    for (int pass = 0; pass < 2; ++pass) {
        for (int m = 0; m < V.cols; ++m) {
            double proj = 0.0;
            for (int d = 0; d < D; ++d) proj += r.v[d] * V(d, m);
            for (int d = 0; d < D; ++d) r.v[d] -= proj * V(d, m);
        }
    }
    normalizeD(r.v);
    return r;
}

// Cosine similarity of flattened prediction vectors over N_test samples.
double cosineFlat(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    double denom = std::sqrt(na * nb);
    return (denom > 1e-12) ? (dot / denom) : 0.0;
}

std::vector<double> evalBilinearPred(const std::vector<double>& X, int N,
                                     const Mat& V, const Mat& Q, const VecD& u_meta) {
    std::vector<double> out(static_cast<size_t>(N) * D, 0.0);
    int M = V.cols;
    std::vector<double> phi(M, 0.0);
    for (int i = 0; i < N; ++i) {
        const double* xi = &X[i * D];
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += V(d, m) * xi[d];
            phi[m] = s;
        }
        double q = evalQuad(phi.data(), Q);
        for (int d = 0; d < D; ++d) out[i * D + d] = q * u_meta.v[d];
    }
    return out;
}

// Measure cosine similarity of vector u_target against best direction in basis V (D x M).
double subspaceCaptureCos(const double* v_target, const Mat& V) {
    double s2 = 0.0;
    for (int m = 0; m < V.cols; ++m) {
        double p = 0.0;
        for (int d = 0; d < D; ++d) p += v_target[d] * V(d, m);
        s2 += p * p;
    }
    return std::sqrt(std::min(1.0, std::max(0.0, s2)));
}

// Compute residual matrix of Era 2 given a frozen-and-appended basis V_fa (D x M).
void computeLinearResidualWithBasis(const std::vector<double>& X, const std::vector<double>& Y,
                                    int N, const Mat& V, std::vector<double>& R_res) {
    int M = V.cols;
    Mat C(D, D, 0.0);
    double invN = 1.0 / static_cast<double>(N);
    // Regress Y onto phi = V^T x: U_coef = (1/N) Y^T Phi * (Phi^T Phi / N)^-1
    Mat G(M, M, 0.0);
    Mat YP(D, M, 0.0);
    std::vector<double> phi(M, 0.0);
    for (int i = 0; i < N; ++i) {
        const double* xi = &X[i * D];
        const double* yi = &Y[i * D];
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += V(d, m) * xi[d];
            phi[m] = s;
        }
        for (int m1 = 0; m1 < M; ++m1) {
            for (int m2 = m1; m2 < M; ++m2) G(m1, m2) += phi[m1] * phi[m2];
            for (int d = 0; d < D; ++d) YP(d, m1) += yi[d] * phi[m1];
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
    Mat Ginv = invertSmall(G);
    Mat U_coef = matMul(YP, Ginv); // D x M
    R_res = Y;
    for (int i = 0; i < N; ++i) {
        const double* xi = &X[i * D];
        double* ri = &R_res[i * D];
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += V(d, m) * xi[d];
            for (int d = 0; d < D; ++d) ri[d] -= U_coef(d, m) * s;
        }
    }
}

// Haar-random orthonormal vectors via 2-pass MGS.
std::vector<VecD> randOrthonormal(std::mt19937_64& rng, int count) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<VecD> basis;
    basis.reserve(count);
    while (static_cast<int>(basis.size()) < count) {
        VecD w{};
        for (int d = 0; d < D; ++d) w.v[d] = nd(rng);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& b : basis) {
                double p = dotD(w.v, b.v);
                for (int d = 0; d < D; ++d) w.v[d] -= p * b.v[d];
            }
        }
        if (normD(w.v) < 1e-8) continue;
        normalizeD(w.v);
        basis.push_back(w);
    }
    return basis;
}

// ============================================================================
// CUDA Kernel: Parallel 32-seed 2-layer tanh MLP with Adam + EWC (float32)
// ============================================================================
constexpr int MLP_P1 = MLP_H * D;
constexpr int MLP_P2 = D * MLP_H;
constexpr int MLP_TOTAL_P = MLP_P1 + MLP_H + MLP_P2 + D;

__device__ inline float d_tanh_f(float x) { return tanhf(x); }

// Clean, fast per-seed CUDA kernel using a global workspace buffer (stays hot in L2 cache).
__global__ void mlp_ewc_run_kernel(
    const float* __restrict__ X1, const float* __restrict__ Y1,
    const float* __restrict__ X2, const float* __restrict__ Y2,
    const float* __restrict__ X3, const float* __restrict__ Y3,
    const float* __restrict__ X_test,
    float* __restrict__ ws_all, // NUM_SEEDS * (7 * MLP_TOTAL_P)
    float* __restrict__ out_pred_e2, // NUM_SEEDS * N_TEST * D
    float* __restrict__ out_pred_e3, // NUM_SEEDS * N_TEST * D
    int n_e1, int n_e2, int n_e3, int n_test,
    int epochs, float lr, float wd, float ewc_lam,
    unsigned long long base_seed)
{
    int s = blockIdx.x;
    int tid = threadIdx.x; // 0..63

    float* ws = ws_all + static_cast<size_t>(s) * (7 * MLP_TOTAL_P);
    float* W1 = ws;                          // [H, D]
    float* b1 = W1 + MLP_P1;                 // [H]
    float* W2 = b1 + MLP_H;                  // [D, H]
    float* b2 = W2 + MLP_P2;                 // [D]

    float* m  = ws + 1 * MLP_TOTAL_P;
    float* v  = ws + 2 * MLP_TOTAL_P;
    float* g  = ws + 3 * MLP_TOTAL_P;
    float* F  = ws + 4 * MLP_TOTAL_P;
    float* th_star = ws + 5 * MLP_TOTAL_P;
    float* F_tmp = ws + 6 * MLP_TOTAL_P;

    // Deterministic Xavier-like init via SplitMix64
    auto sm64 = [](unsigned long long& x) -> float {
        x += 0x9e3779b97f4a7c15ULL;
        unsigned long long z = x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        return (static_cast<float>(z >> 40) / static_cast<float>(1 << 24)) * 2.0f - 1.0f;
    };

    float scale1 = sqrtf(1.0f / static_cast<float>(D));
    float scale2 = sqrtf(1.0f / static_cast<float>(MLP_H));
    for (int idx = tid; idx < MLP_TOTAL_P; idx += D) {
        unsigned long long rng = base_seed + static_cast<unsigned long long>(s) * 1000003ULL + idx * 7919ULL;
        float val = 0.0f;
        if (idx < MLP_P1) val = sm64(rng) * scale1;
        else if (idx < MLP_P1 + MLP_H) val = 0.0f;
        else if (idx < MLP_P1 + MLP_H + MLP_P2) val = sm64(rng) * scale2;
        else val = 0.0f;
        W1[idx] = val;
        m[idx] = 0.0f;
        v[idx] = 0.0f;
        F[idx] = 0.0f;
        th_star[idx] = 0.0f;
    }
    __syncthreads();

    __shared__ float s_x[D];
    __shared__ float s_h[MLP_H];
    __shared__ float s_dy[D];
    __shared__ float s_dh[MLP_H];

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    int step_t = 0;

    auto train_era = [&](const float* X, const float* Y, int N, bool use_ewc) {
        float invN = 1.0f / static_cast<float>(N);
        for (int idx = tid; idx < MLP_TOTAL_P; idx += D) { m[idx] = 0.0f; v[idx] = 0.0f; }
        __syncthreads();
        for (int ep = 0; ep < epochs; ++ep) {
            for (int idx = tid; idx < MLP_TOTAL_P; idx += D) g[idx] = 0.0f;
            __syncthreads();

            for (int n = 0; n < N; ++n) {
                const float* xn = X + (static_cast<size_t>(s) * N + n) * D;
                const float* yn = Y + (static_cast<size_t>(s) * N + n) * D;
                s_x[tid] = xn[tid];
                __syncthreads();

                // Hidden forward: thread tid computes hidden unit tid
                float z = b1[tid];
                const float* w1row = W1 + tid * D;
                for (int j = 0; j < D; ++j) z += w1row[j] * s_x[j];
                float h = d_tanh_f(z);
                s_h[tid] = h;
                __syncthreads();

                // Output forward: thread tid computes output dim tid
                float y_hat = b2[tid];
                const float* w2row = W2 + tid * MLP_H;
                for (int j = 0; j < MLP_H; ++j) y_hat += w2row[j] * s_h[j];
                float dy = (y_hat - yn[tid]) * invN;
                s_dy[tid] = dy;
                __syncthreads();

                // Accumulate grad W2, b2
                float* gW2row = g + MLP_P1 + MLP_H + tid * MLP_H;
                for (int j = 0; j < MLP_H; ++j) gW2row[j] += dy * s_h[j];
                g[MLP_P1 + MLP_H + MLP_P2 + tid] += dy;

                // Backprop to hidden unit tid
                float dh = 0.0f;
                for (int o = 0; o < D; ++o) dh += W2[o * MLP_H + tid] * s_dy[o];
                dh *= (1.0f - h * h);
                s_dh[tid] = dh;

                // Accumulate grad W1, b1
                float* gW1row = g + tid * D;
                for (int j = 0; j < D; ++j) gW1row[j] += dh * s_x[j];
                g[MLP_P1 + tid] += dh;
                __syncthreads();
            }

            ++step_t;
            float bc1 = 1.0f - powf(beta1, static_cast<float>(step_t));
            float bc2 = 1.0f - powf(beta2, static_cast<float>(step_t));
            for (int idx = tid; idx < MLP_TOTAL_P; idx += D) {
                float grad = g[idx] + wd * W1[idx];
                if (use_ewc) grad += ewc_lam * F[idx] * (W1[idx] - th_star[idx]);
                float mi = beta1 * m[idx] + (1.0f - beta1) * grad;
                float vi = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
                m[idx] = mi;
                v[idx] = vi;
                float mhat = mi / bc1;
                float vhat = vi / bc2;
                W1[idx] -= lr * mhat / (sqrtf(vhat) + eps);
            }
            __syncthreads();
        }
    };

    auto accumulate_fisher = [&](const float* X, const float* Y, int N) {
        float invN = 1.0f / static_cast<float>(N);
        for (int idx = tid; idx < MLP_TOTAL_P; idx += D) F_tmp[idx] = 0.0f;
        __syncthreads();
        for (int n = 0; n < N; ++n) {
            const float* xn = X + (static_cast<size_t>(s) * N + n) * D;
            const float* yn = Y + (static_cast<size_t>(s) * N + n) * D;
            s_x[tid] = xn[tid];
            __syncthreads();

            float z = b1[tid];
            const float* w1row = W1 + tid * D;
            for (int j = 0; j < D; ++j) z += w1row[j] * s_x[j];
            float h = d_tanh_f(z);
            s_h[tid] = h;
            __syncthreads();

            float y_hat = b2[tid];
            const float* w2row = W2 + tid * MLP_H;
            for (int j = 0; j < MLP_H; ++j) y_hat += w2row[j] * s_h[j];
            float dy = (y_hat - yn[tid]);
            s_dy[tid] = dy;
            __syncthreads();

            float* fW2row = F_tmp + MLP_P1 + MLP_H + tid * MLP_H;
            for (int j = 0; j < MLP_H; ++j) {
                float gr = dy * s_h[j];
                fW2row[j] += gr * gr;
            }
            F_tmp[MLP_P1 + MLP_H + MLP_P2 + tid] += dy * dy;

            float dh = 0.0f;
            for (int o = 0; o < D; ++o) dh += W2[o * MLP_H + tid] * s_dy[o];
            dh *= (1.0f - h * h);

            float* fW1row = F_tmp + tid * D;
            for (int j = 0; j < D; ++j) {
                float gr = dh * s_x[j];
                fW1row[j] += gr * gr;
            }
            F_tmp[MLP_P1 + tid] += dh * dh;
            __syncthreads();
        }
        // Normalize Fisher and snapshot th_star
        for (int idx = tid; idx < MLP_TOTAL_P; idx += D) {
            F[idx] += F_tmp[idx] * invN;
            th_star[idx] = W1[idx];
        }
        __syncthreads();
    };

    auto eval_test = [&](float* out_buf) {
        for (int n = 0; n < n_test; ++n) {
            const float* xn = X_test + (static_cast<size_t>(s) * n_test + n) * D;
            s_x[tid] = xn[tid];
            __syncthreads();
            float z = b1[tid];
            const float* w1row = W1 + tid * D;
            for (int j = 0; j < D; ++j) z += w1row[j] * s_x[j];
            s_h[tid] = d_tanh_f(z);
            __syncthreads();
            float y_hat = b2[tid];
            const float* w2row = W2 + tid * MLP_H;
            for (int j = 0; j < MLP_H; ++j) y_hat += w2row[j] * s_h[j];
            out_buf[(static_cast<size_t>(s) * n_test + n) * D + tid] = y_hat;
            __syncthreads();
        }
    };

    // Era 1
    train_era(X1, Y1, n_e1, false);
    accumulate_fisher(X1, Y1, n_e1);

    // Era 2 (with EWC penalty toward Era 1)
    train_era(X2, Y2, n_e2, true);
    eval_test(out_pred_e2);

    // Era 3 (with EWC penalty toward Era 1+2)
    accumulate_fisher(X2, Y2, n_e2);
    train_era(X3, Y3, n_e3, true);
    eval_test(out_pred_e3);
}

struct MetricStats {
    double mean = 0.0;
    double std = 0.0;
};

MetricStats computeStats(const std::vector<double>& vals) {
    MetricStats st;
    if (vals.empty()) return st;
    double sum = 0.0;
    for (double x : vals) sum += x;
    st.mean = sum / vals.size();
    double sq = 0.0;
    for (double x : vals) sq += (x - st.mean) * (x - st.mean);
    st.std = std::sqrt(sq / vals.size());
    return st;
}

} // namespace

int main() {
    auto t_start = std::chrono::steady_clock::now();

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "=== Campaign 09 Wave 5A: Covariant Representational Transport (I80) ===\n";
    std::cout << "GPU: " << prop.name << " (sm_" << prop.major << prop.minor
              << "), D=" << D << ", n_seeds=" << NUM_SEEDS
              << ", theta=" << THETA_DEG << " deg, M_cap=" << M_CAP
              << ", K_anc=" << K_ANC << "\n\n";

    // Metrics per arm: [arm][seed]
    std::array<std::vector<double>, NUM_ARMS> era1_retain, cross_unlock, evict_retain, evict_newcap;
    for (int a = 0; a < NUM_ARMS; ++a) {
        era1_retain[a].assign(NUM_SEEDS, 0.0);
        cross_unlock[a].assign(NUM_SEEDS, 0.0);
        evict_retain[a].assign(NUM_SEEDS, 0.0);
        evict_newcap[a].assign(NUM_SEEDS, 0.0);
    }

    // Diagnostic stats for I80 transport loss and subspace alignment
    std::vector<double> transport_loss_e2(NUM_SEEDS, 0.0);
    std::vector<double> transport_loss_evict_load(NUM_SEEDS, 0.0);
    std::vector<double> transport_loss_evict_idle(NUM_SEEDS, 0.0);
    std::vector<double> subspace_overlap_e2(NUM_SEEDS, 0.0);
    std::vector<double> idle_recycled_rate(NUM_SEEDS, 0.0);
    std::vector<double> naive_idle_recycled_rate(NUM_SEEDS, 0.0);
    std::vector<double> anc_idle_recycled_rate(NUM_SEEDS, 0.0);

    // Flat float buffers for GPU MLP+EWC
    std::vector<float> h_X1(static_cast<size_t>(NUM_SEEDS) * N_ERA1 * D);
    std::vector<float> h_Y1(static_cast<size_t>(NUM_SEEDS) * N_ERA1 * D);
    std::vector<float> h_X2(static_cast<size_t>(NUM_SEEDS) * N_ERA2 * D);
    std::vector<float> h_Y2(static_cast<size_t>(NUM_SEEDS) * N_ERA2 * D);
    std::vector<float> h_X3(static_cast<size_t>(NUM_SEEDS) * N_ERA3 * D);
    std::vector<float> h_Y3(static_cast<size_t>(NUM_SEEDS) * N_ERA3 * D);
    std::vector<float> h_Xtest(static_cast<size_t>(NUM_SEEDS) * N_TEST * D);

    // Ground truth targets on test set for MLP cosine eval
    std::vector<std::vector<double>> gt_e1_list(NUM_SEEDS), gt_cross_list(NUM_SEEDS), gt_e3new_list(NUM_SEEDS);

    double cos_th = std::cos(THETA_RAD);
    double sin_th = std::sin(THETA_RAD);

    auto t_cpu_start = std::chrono::steady_clock::now();

    for (int s = 0; s < NUM_SEEDS; ++s) {
        std::mt19937_64 rng(2026122800ULL + static_cast<uint64_t>(s) * 9973ULL);
        std::normal_distribution<double> nd(0.0, 1.0);

        // Haar-random orthonormal input & output directions (O(64)-rotated world)
        auto v_basis = randOrthonormal(rng, 5); // v1, v2, v3, v_idle, v_new
        auto u_basis = randOrthonormal(rng, 7); // u1, u2, u3, u_meta1, u_cross, u_idle, u_new
        const double* v1 = v_basis[0].v;
        const double* v2 = v_basis[1].v;
        const double* v3 = v_basis[2].v;
        const double* v_idle = v_basis[3].v;
        const double* v_new = v_basis[4].v;

        const double* u1 = u_basis[0].v;
        const double* u2 = u_basis[1].v;
        const double* u3 = u_basis[2].v;
        const double* u_meta1 = u_basis[3].v;
        const double* u_cross = u_basis[4].v;
        const double* u_idle = u_basis[5].v;
        const double* u_new = u_basis[6].v;

        // Rotated Era-2 directions v1', v2'
        VecD v1p{}, v2p{};
        for (int d = 0; d < D; ++d) {
            v1p.v[d] =  cos_th * v1[d] + sin_th * v2[d];
            v2p.v[d] = -sin_th * v1[d] + cos_th * v2[d];
        }

        // Generate Era 1, Era 2, Era 3, and held-out Test data
        std::vector<double> X1(N_ERA1 * D), Y1(N_ERA1 * D);
        std::vector<double> X2(N_ERA2 * D), Y2(N_ERA2 * D);
        std::vector<double> X3(N_ERA3 * D), Y3(N_ERA3 * D);
        std::vector<double> Xtest(N_TEST * D);

        for (int i = 0; i < N_ERA1; ++i) {
            double* x = &X1[i * D];
            double* y = &Y1[i * D];
            for (int d = 0; d < D; ++d) x[d] = nd(rng);
            double z1 = dotD(v1, x), z2 = dotD(v2, x);
            double conj1 = ALPHA_META1 * z1 * z2;
            for (int d = 0; d < D; ++d) {
                y[d] = ALPHA_1 * z1 * u1[d] + ALPHA_2 * z2 * u2[d]
                     + conj1 * u_meta1[d] + NOISE_STD * nd(rng);
                h_X1[(static_cast<size_t>(s) * N_ERA1 + i) * D + d] = static_cast<float>(x[d]);
                h_Y1[(static_cast<size_t>(s) * N_ERA1 + i) * D + d] = static_cast<float>(y[d]);
            }
        }

        for (int i = 0; i < N_ERA2; ++i) {
            double* x = &X2[i * D];
            double* y = &Y2[i * D];
            for (int d = 0; d < D; ++d) x[d] = nd(rng);
            double z1p = dotD(v1p.v, x), z2p = dotD(v2p.v, x), z3 = dotD(v3, x);
            double z1 = dotD(v1, x);
            double cross = ALPHA_CROSS * z1 * z3;
            for (int d = 0; d < D; ++d) {
                y[d] = ALPHA_1P * z1p * u1[d] + ALPHA_2P * z2p * u2[d]
                     + ALPHA_3 * z3 * u3[d] + cross * u_cross[d] + NOISE_STD * nd(rng);
                h_X2[(static_cast<size_t>(s) * N_ERA2 + i) * D + d] = static_cast<float>(x[d]);
                h_Y2[(static_cast<size_t>(s) * N_ERA2 + i) * D + d] = static_cast<float>(y[d]);
            }
        }

        // Era 3 (SlotEvict_Protect): strong new direction v_new + weaker v1, v2 + medium v_idle
        for (int i = 0; i < N_ERA3; ++i) {
            double* x = &X3[i * D];
            double* y = &Y3[i * D];
            for (int d = 0; d < D; ++d) x[d] = nd(rng);
            double z1 = dotD(v1, x), z2 = dotD(v2, x), zi = dotD(v_idle, x), zn = dotD(v_new, x);
            for (int d = 0; d < D; ++d) {
                y[d] = ALPHA_EVICT_LOAD * z1 * u1[d] + ALPHA_EVICT_LOAD * z2 * u2[d]
                     + ALPHA_EVICT_IDLE * zi * u_idle[d] + ALPHA_EVICT_NEW * zn * u_new[d]
                     + NOISE_STD * nd(rng);
                h_X3[(static_cast<size_t>(s) * N_ERA3 + i) * D + d] = static_cast<float>(x[d]);
                h_Y3[(static_cast<size_t>(s) * N_ERA3 + i) * D + d] = static_cast<float>(y[d]);
            }
        }

        // Held-out test ground truths
        std::vector<double> gt_e1(N_TEST * D), gt_cross(N_TEST * D), gt_e3new(N_TEST * D);
        for (int i = 0; i < N_TEST; ++i) {
            double* x = &Xtest[i * D];
            for (int d = 0; d < D; ++d) {
                x[d] = nd(rng);
                h_Xtest[(static_cast<size_t>(s) * N_TEST + i) * D + d] = static_cast<float>(x[d]);
            }
            double z1 = dotD(v1, x), z2 = dotD(v2, x), z3 = dotD(v3, x), zn = dotD(v_new, x);
            double conj1 = ALPHA_META1 * z1 * z2;
            double cross = ALPHA_CROSS * z1 * z3;
            for (int d = 0; d < D; ++d) {
                gt_e1[i * D + d] = conj1 * u_meta1[d];
                gt_cross[i * D + d] = cross * u_cross[d];
                gt_e3new[i * D + d] = ALPHA_EVICT_NEW * zn * u_new[d];
            }
        }
        gt_e1_list[s] = gt_e1;
        gt_cross_list[s] = gt_cross;
        gt_e3new_list[s] = gt_e3new;

        // ====================================================================
        // ERA 1 (Shared Initial Development for Arms 0..3)
        // ====================================================================
        Mat V1;
        std::vector<double> sig1, res1;
        fitStage1(X1, Y1, N_ERA1, 2, V1, sig1, res1);
        VecD u_meta1_hat{};
        Mat Q1;
        fitStage2(X1, res1, N_ERA1, V1, u_meta1_hat, Q1);

        // Compressed Era-1 witness anchors (K_anc = 16) for ANCHOR_REGROUND
        std::vector<double> anc_X(K_ANC * D), anc_q(K_ANC, 0.0);
        for (int a = 0; a < K_ANC; ++a) {
            for (int d = 0; d < D; ++d) anc_X[a * D + d] = X1[a * D + d];
            double phi1[2];
            for (int m = 0; m < 2; ++m) {
                double p = 0.0;
                for (int d = 0; d < D; ++d) p += V1(d, m) * anc_X[a * D + d];
                phi1[m] = p;
            }
            anc_q[a] = evalQuad(phi1, Q1);
        }

        // ====================================================================
        // ERA 2 (ZERO Era-1 raw data replay!)
        // ====================================================================
        // Stage-1 re-extracted basis V2 (D x 3) from Era 2 only
        Mat V2;
        std::vector<double> sig2, res2;
        fitStage1(X2, Y2, N_ERA2, 3, V2, sig2, res2);

        // Check subspace overlap ||V2^T V1||_F / sqrt(2)
        Mat R_ov = matMul(matT(V2), V1);
        subspace_overlap_e2[s] = frobNorm(R_ov) / std::sqrt(2.0);

        // Cross-era Stage-2 law in V2 (shared by COVARIANT_TRANSPORT_I80, ANCHOR_REGROUND, NAIVE_NO_TRANSPORT)
        VecD u_cross_v2{};
        Mat Q_cross_v2;
        fitStage2(X2, res2, N_ERA2, V2, u_cross_v2, Q_cross_v2);
        auto pred_cross_v2 = evalBilinearPred(Xtest, N_TEST, V2, Q_cross_v2, u_cross_v2);
        double cos_cross_v2 = cosineFlat(pred_cross_v2, gt_cross);

        // Arm 0: COVARIANT_TRANSPORT_I80
        auto tr = covariantTransport(V1, V2, Q1, TRANSPORT_LAM);
        transport_loss_e2[s] = tr.loss;
        auto pred_e1_i80 = evalBilinearPred(Xtest, N_TEST, V2, tr.Q_new, u_meta1_hat);
        era1_retain[0][s] = cosineFlat(pred_e1_i80, gt_e1);
        cross_unlock[0][s] = cos_cross_v2;

        // Arm 1: FREEZE_AND_APPEND (freeze V1 verbatim, append orthogonal Era-2 residual direction)
        // Find top residual direction of C2 projected orthogonal to V1.
        Mat C2_orth(D, D, 0.0);
        double invN2 = 1.0 / static_cast<double>(N_ERA2);
        for (int i = 0; i < N_ERA2; ++i) {
            const double* xi = &X2[i * D];
            const double* yi = &Y2[i * D];
            double xo[D];
            for (int d = 0; d < D; ++d) xo[d] = xi[d];
            for (int m = 0; m < 2; ++m) {
                double p = 0.0;
                for (int d = 0; d < D; ++d) p += V1(d, m) * xo[d];
                for (int d = 0; d < D; ++d) xo[d] -= p * V1(d, m);
            }
            for (int r = 0; r < D; ++r) {
                double yr = yi[r] * invN2;
                for (int c = 0; c < D; ++c) C2_orth(r, c) += yr * xo[c];
            }
        }
        SVDResult svd_app = computeSVD(C2_orth, 1);
        VecD v_app = orthogonalizeAgainst(&svd_app.V.data[0], V1);
        Mat V_fa(D, 3, 0.0);
        for (int d = 0; d < D; ++d) {
            V_fa(d, 0) = V1(d, 0);
            V_fa(d, 1) = V1(d, 1);
            V_fa(d, 2) = v_app.v[d];
        }
        Mat Q1_fa(3, 3, 0.0);
        Q1_fa(0, 0) = Q1(0, 0); Q1_fa(0, 1) = Q1(0, 1);
        Q1_fa(1, 0) = Q1(1, 0); Q1_fa(1, 1) = Q1(1, 1);
        auto pred_e1_fa = evalBilinearPred(Xtest, N_TEST, V_fa, Q1_fa, u_meta1_hat);
        era1_retain[1][s] = cosineFlat(pred_e1_fa, gt_e1);
        std::vector<double> res2_fa;
        computeLinearResidualWithBasis(X2, Y2, N_ERA2, V_fa, res2_fa);
        VecD u_cross_fa{};
        Mat Q_cross_fa;
        fitStage2(X2, res2_fa, N_ERA2, V_fa, u_cross_fa, Q_cross_fa);
        auto pred_cross_fa = evalBilinearPred(Xtest, N_TEST, V_fa, Q_cross_fa, u_cross_fa);
        cross_unlock[1][s] = cosineFlat(pred_cross_fa, gt_cross);

        // Arm 2: ANCHOR_REGROUND (re-fit Q_new in V2 from K_anc=16 witness anchors)
        Mat Q_anc = regroundFromAnchors(V2, anc_X, anc_q, K_ANC);
        auto pred_e1_anc = evalBilinearPred(Xtest, N_TEST, V2, Q_anc, u_meta1_hat);
        era1_retain[2][s] = cosineFlat(pred_e1_anc, gt_e1);
        cross_unlock[2][s] = cos_cross_v2;

        // Arm 3: NAIVE_NO_TRANSPORT (keep raw indices Q1 in upper-left 2x2 of V2!)
        Mat Q_naive(3, 3, 0.0);
        Q_naive(0, 0) = Q1(0, 0); Q_naive(0, 1) = Q1(0, 1);
        Q_naive(1, 0) = Q1(1, 0); Q_naive(1, 1) = Q1(1, 1);
        auto pred_e1_naive = evalBilinearPred(Xtest, N_TEST, V2, Q_naive, u_meta1_hat);
        era1_retain[3][s] = cosineFlat(pred_e1_naive, gt_e1);
        cross_unlock[3][s] = cos_cross_v2;

        // ====================================================================
        // STRESS TEST 3: SlotEvict_Protect (strict capacity cap M_cap = 3)
        // ====================================================================
        // Pre-eviction 3-slot basis holds {V1[:,0], V1[:,1], v_idle}
        Mat V_cap(D, M_CAP, 0.0);
        for (int d = 0; d < D; ++d) {
            V_cap(d, 0) = V1(d, 0);
            V_cap(d, 1) = V1(d, 1);
            V_cap(d, 2) = v_idle[d];
        }
        Mat Q_cap(M_CAP, M_CAP, 0.0);
        Q_cap(0, 0) = Q1(0, 0); Q_cap(0, 1) = Q1(0, 1);
        Q_cap(1, 0) = Q1(1, 0); Q_cap(1, 1) = Q1(1, 1);

        // Candidate incoming direction extracted from Era 3 orthogonal to V_cap
        Mat C3_orth(D, D, 0.0);
        double invN3 = 1.0 / static_cast<double>(N_ERA3);
        for (int i = 0; i < N_ERA3; ++i) {
            const double* xi = &X3[i * D];
            const double* yi = &Y3[i * D];
            double xo[D];
            for (int d = 0; d < D; ++d) xo[d] = xi[d];
            for (int m = 0; m < M_CAP; ++m) {
                double p = 0.0;
                for (int d = 0; d < D; ++d) p += V_cap(d, m) * xo[d];
                for (int d = 0; d < D; ++d) xo[d] -= p * V_cap(d, m);
            }
            for (int r = 0; r < D; ++r) {
                double yr = yi[r] * invN3;
                for (int c = 0; c < D; ++c) C3_orth(r, c) += yr * xo[c];
            }
        }
        SVDResult svd_new = computeSVD(C3_orth, 1);
        VecD v_cand = orthogonalizeAgainst(&svd_new.V.data[0], V_cap);

        // Helper: build candidate basis with slot `evict_idx` replaced by v_cand
        auto buildReplaced = [&](int evict_idx) -> Mat {
            Mat V_r = V_cap;
            for (int d = 0; d < D; ++d) V_r(d, evict_idx) = v_cand.v[d];
            return V_r;
        };

        // Measure Stage-1 bottom-up energy of each existing slot on Era 3
        double slot_energy[M_CAP] = {0.0, 0.0, 0.0};
        for (int m = 0; m < M_CAP; ++m) {
            double e2 = 0.0;
            for (int d = 0; d < D; ++d) {
                double cy = 0.0;
                for (int i = 0; i < N_ERA3; ++i) {
                    double p = 0.0;
                    for (int k = 0; k < D; ++k) p += V_cap(k, m) * X3[i * D + k];
                    cy += Y3[i * D + d] * p;
                }
                cy *= invN3;
                e2 += cy * cy;
            }
            slot_energy[m] = std::sqrt(e2);
        }

        // Arm 0 (COVARIANT_TRANSPORT_I80): evict slot minimizing transport loss ||Q_old - R^T Q_new R||_F
        int best_evict_i80 = 0;
        double best_loss_i80 = 1e30;
        Mat best_V_i80, best_Q_i80;
        double load_loss_avg = 0.0, idle_loss = 0.0;
        for (int j = 0; j < M_CAP; ++j) {
            Mat V_r = buildReplaced(j);
            auto trj = covariantTransport(V_cap, V_r, Q_cap, TRANSPORT_LAM);
            if (j < 2) load_loss_avg += 0.5 * trj.loss;
            else idle_loss = trj.loss;
            if (trj.loss < best_loss_i80) {
                best_loss_i80 = trj.loss;
                best_evict_i80 = j;
                best_V_i80 = V_r;
                best_Q_i80 = trj.Q_new;
            }
        }
        transport_loss_evict_load[s] = load_loss_avg;
        transport_loss_evict_idle[s] = idle_loss;
        idle_recycled_rate[s] = (best_evict_i80 == 2) ? 1.0 : 0.0;
        evict_retain[0][s] = cosineFlat(evalBilinearPred(Xtest, N_TEST, best_V_i80, best_Q_i80, u_meta1_hat), gt_e1);
        evict_newcap[0][s] = subspaceCaptureCos(v_new, best_V_i80);

        // Arm 1 (FREEZE_AND_APPEND): hard cap M_cap=3 forbids appending or evicting frozen slots
        evict_retain[1][s] = cosineFlat(evalBilinearPred(Xtest, N_TEST, V_cap, Q_cap, u_meta1_hat), gt_e1);
        evict_newcap[1][s] = subspaceCaptureCos(v_new, V_cap);

        // Arm 2 (ANCHOR_REGROUND): evict slot minimizing anchor MSE on K_anc=16 witness anchors
        int best_evict_anc = 0;
        double best_mse_anc = 1e30;
        Mat best_V_anc, best_Q_anc;
        for (int j = 0; j < M_CAP; ++j) {
            Mat V_r = buildReplaced(j);
            Mat Q_r = regroundFromAnchors(V_r, anc_X, anc_q, K_ANC);
            double mse = 0.0;
            double phi[M_CAP];
            for (int a = 0; a < K_ANC; ++a) {
                for (int m = 0; m < M_CAP; ++m) {
                    double p = 0.0;
                    for (int d = 0; d < D; ++d) p += V_r(d, m) * anc_X[a * D + d];
                    phi[m] = p;
                }
                double diff = evalQuad(phi, Q_r) - anc_q[a];
                mse += diff * diff;
            }
            if (mse < best_mse_anc) {
                best_mse_anc = mse;
                best_evict_anc = j;
                best_V_anc = V_r;
                best_Q_anc = Q_r;
            }
        }
        anc_idle_recycled_rate[s] = (best_evict_anc == 2) ? 1.0 : 0.0;
        evict_retain[2][s] = cosineFlat(evalBilinearPred(Xtest, N_TEST, best_V_anc, best_Q_anc, u_meta1_hat), gt_e1);
        evict_newcap[2][s] = subspaceCaptureCos(v_new, best_V_anc);

        // Arm 3 (NAIVE_NO_TRANSPORT): evict lowest Stage-1 energy slot (bottom-up only)
        int best_evict_naive = 0;
        for (int j = 1; j < M_CAP; ++j) {
            if (slot_energy[j] < slot_energy[best_evict_naive]) best_evict_naive = j;
        }
        naive_idle_recycled_rate[s] = (best_evict_naive == 2) ? 1.0 : 0.0;
        Mat V_naive_e = buildReplaced(best_evict_naive);
        evict_retain[3][s] = cosineFlat(evalBilinearPred(Xtest, N_TEST, V_naive_e, Q_cap, u_meta1_hat), gt_e1);
        evict_newcap[3][s] = subspaceCaptureCos(v_new, V_naive_e);
    }

    auto t_cpu_end = std::chrono::steady_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t_cpu_end - t_cpu_start).count();

    // ========================================================================
    // Arm 4: ONLINE_MLP_EWC (GPU-parallel across all 32 seeds on RTX 3080 Ti)
    // ========================================================================
    auto t_gpu_start = std::chrono::steady_clock::now();

    float *d_X1, *d_Y1, *d_X2, *d_Y2, *d_X3, *d_Y3, *d_Xtest, *d_ws, *d_pred_e2, *d_pred_e3;
    CUDA_CHECK(cudaMalloc(&d_X1, h_X1.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y1, h_Y1.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_X2, h_X2.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y2, h_Y2.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_X3, h_X3.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y3, h_Y3.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Xtest, h_Xtest.size() * sizeof(float)));
    size_t ws_floats = static_cast<size_t>(NUM_SEEDS) * 7 * MLP_TOTAL_P;
    size_t pred_floats = static_cast<size_t>(NUM_SEEDS) * N_TEST * D;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pred_e2, pred_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pred_e3, pred_floats * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_X1, h_X1.data(), h_X1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y1, h_Y1.data(), h_Y1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X2, h_X2.data(), h_X2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y2, h_Y2.data(), h_Y2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X3, h_X3.data(), h_X3.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y3, h_Y3.data(), h_Y3.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Xtest, h_Xtest.data(), h_Xtest.size() * sizeof(float), cudaMemcpyHostToDevice));

    mlp_ewc_run_kernel<<<NUM_SEEDS, D>>>(
        d_X1, d_Y1, d_X2, d_Y2, d_X3, d_Y3, d_Xtest, d_ws, d_pred_e2, d_pred_e3,
        N_ERA1, N_ERA2, N_ERA3, N_TEST,
        MLP_EPOCHS, MLP_LR, MLP_WD, EWC_LAMBDA, 987654321ULL);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_pred_e2(pred_floats), h_pred_e3(pred_floats);
    CUDA_CHECK(cudaMemcpy(h_pred_e2.data(), d_pred_e2, pred_floats * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_pred_e3.data(), d_pred_e3, pred_floats * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_X1); cudaFree(d_Y1); cudaFree(d_X2); cudaFree(d_Y2);
    cudaFree(d_X3); cudaFree(d_Y3); cudaFree(d_Xtest);
    cudaFree(d_ws); cudaFree(d_pred_e2); cudaFree(d_pred_e3);

    auto t_gpu_end = std::chrono::steady_clock::now();
    double gpu_ms = std::chrono::duration<double, std::milli>(t_gpu_end - t_gpu_start).count();

    for (int s = 0; s < NUM_SEEDS; ++s) {
        std::vector<double> p2(N_TEST * D), p3(N_TEST * D);
        for (int i = 0; i < N_TEST * D; ++i) {
            p2[i] = h_pred_e2[static_cast<size_t>(s) * N_TEST * D + i];
            p3[i] = h_pred_e3[static_cast<size_t>(s) * N_TEST * D + i];
        }
        era1_retain[4][s] = cosineFlat(p2, gt_e1_list[s]);
        cross_unlock[4][s] = cosineFlat(p2, gt_cross_list[s]);
        evict_retain[4][s] = cosineFlat(p3, gt_e1_list[s]);
        evict_newcap[4][s] = cosineFlat(p3, gt_e3new_list[s]);
    }

    auto t_end = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    // Print results table
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Arm                       | Era1_Retain       | CrossEra_Unlock   | Evict_Era1Retain  | Evict_NewCap\n";
    std::cout << "--------------------------+-------------------+-------------------+-------------------+------------------\n";
    for (int a = 0; a < NUM_ARMS; ++a) {
        auto r1 = computeStats(era1_retain[a]);
        auto cx = computeStats(cross_unlock[a]);
        auto er = computeStats(evict_retain[a]);
        auto en = computeStats(evict_newcap[a]);
        std::cout << std::left << std::setw(26) << ARM_NAMES[a] << "| "
                  << r1.mean << " +/- " << r1.std << " | "
                  << cx.mean << " +/- " << cx.std << " | "
                  << er.mean << " +/- " << er.std << " | "
                  << en.mean << " +/- " << en.std << "\n";
    }

    auto st_ov = computeStats(subspace_overlap_e2);
    auto st_tl = computeStats(transport_loss_e2);
    auto st_ll = computeStats(transport_loss_evict_load);
    auto st_li = computeStats(transport_loss_evict_idle);
    auto st_ir = computeStats(idle_recycled_rate);
    auto st_ar = computeStats(anc_idle_recycled_rate);
    auto st_nr = computeStats(naive_idle_recycled_rate);

    std::cout << "\nDiagnostics:\n";
    std::cout << "  Subspace overlap ||V2^T V1||_F / sqrt(2) : " << st_ov.mean << " +/- " << st_ov.std << "\n";
    std::cout << "  Era-2 transport loss ||Q1 - R^T Q2 R||_F : " << st_tl.mean << " +/- " << st_tl.std << "\n";
    std::cout << "  Evict transport loss (load-bearing v1/v2): " << st_ll.mean << " +/- " << st_ll.std << "\n";
    std::cout << "  Evict transport loss (idle slot)         : " << st_li.mean << " +/- " << st_li.std << "\n";
    std::cout << "  Idle-slot recycled rate (I80 / ANC / NAIVE): "
              << st_ir.mean << " / " << st_ar.mean << " / " << st_nr.mean << "\n";
    std::cout << "  Wall time: arms 0..3 = " << std::setprecision(2) << cpu_ms
              << " ms, MLP+EWC GPU = " << gpu_ms << " ms, total = " << total_ms << " ms\n";

    // Write compact JSON
    std::filesystem::create_directories("docs/campaign09_evidence");
    std::ofstream jf("docs/campaign09_evidence/wave5a_covariant_transport.json");
    jf << std::fixed << std::setprecision(4);
    jf << "{\n";
    jf << "  \"experiment\": \"c09_wave5a_covariant_transport\",\n";
    jf << "  \"hypothesis\": \"I80\",\n";
    jf << "  \"gpu\": \"" << prop.name << "\",\n";
    jf << "  \"D\": " << D << ",\n";
    jf << "  \"n_seeds\": " << NUM_SEEDS << ",\n";
    jf << "  \"N_era1\": " << N_ERA1 << ",\n";
    jf << "  \"N_era2\": " << N_ERA2 << ",\n";
    jf << "  \"N_era3\": " << N_ERA3 << ",\n";
    jf << "  \"N_test\": " << N_TEST << ",\n";
    jf << "  \"theta_deg\": " << THETA_DEG << ",\n";
    jf << "  \"M_cap\": " << M_CAP << ",\n";
    jf << "  \"K_anc\": " << K_ANC << ",\n";
    jf << "  \"noise_std\": " << NOISE_STD << ",\n";
    jf << "  \"transport_lam\": " << TRANSPORT_LAM << ",\n";
    jf << "  \"mlp_ewc_config\": {\"hidden\": " << MLP_H << ", \"epochs\": " << MLP_EPOCHS
       << ", \"lr\": " << MLP_LR << ", \"weight_decay\": " << MLP_WD
       << ", \"ewc_lambda\": " << EWC_LAMBDA << ", \"optimizer\": \"adam\"},\n";
    jf << "  \"arms\": {\n";
    for (int a = 0; a < NUM_ARMS; ++a) {
        auto r1 = computeStats(era1_retain[a]);
        auto cx = computeStats(cross_unlock[a]);
        auto er = computeStats(evict_retain[a]);
        auto en = computeStats(evict_newcap[a]);
        jf << "    \"" << ARM_NAMES[a] << "\": {\n";
        jf << "      \"Era1_Retain\": {\"mean\": " << r1.mean << ", \"std\": " << r1.std << "},\n";
        jf << "      \"CrossEra_Unlock\": {\"mean\": " << cx.mean << ", \"std\": " << cx.std << "},\n";
        jf << "      \"Evict_Era1Retain\": {\"mean\": " << er.mean << ", \"std\": " << er.std << "},\n";
        jf << "      \"Evict_NewCap\": {\"mean\": " << en.mean << ", \"std\": " << en.std << "}\n";
        jf << "    }" << (a + 1 < NUM_ARMS ? "," : "") << "\n";
    }
    jf << "  },\n";
    jf << "  \"diagnostics\": {\n";
    jf << "    \"subspace_overlap_e2\": {\"mean\": " << st_ov.mean << ", \"std\": " << st_ov.std << "},\n";
    jf << "    \"transport_loss_e2\": {\"mean\": " << st_tl.mean << ", \"std\": " << st_tl.std << "},\n";
    jf << "    \"transport_loss_evict_load\": {\"mean\": " << st_ll.mean << ", \"std\": " << st_ll.std << "},\n";
    jf << "    \"transport_loss_evict_idle\": {\"mean\": " << st_li.mean << ", \"std\": " << st_li.std << "},\n";
    jf << "    \"idle_recycled_rate_i80\": " << st_ir.mean << ",\n";
    jf << "    \"idle_recycled_rate_anc\": " << st_ar.mean << ",\n";
    jf << "    \"idle_recycled_rate_naive\": " << st_nr.mean << "\n";
    jf << "  },\n";
    jf << std::setprecision(2);
    jf << "  \"timing_ms\": {\n";
    jf << "    \"structural_arms_cpu_ms\": " << cpu_ms << ",\n";
    jf << "    \"mlp_ewc_gpu_ms\": " << gpu_ms << ",\n";
    jf << "    \"total_wall_ms\": " << total_ms << "\n";
    jf << "  }\n";
    jf << "}\n";
    jf.close();
    std::cout << "Saved JSON to docs/campaign09_evidence/wave5a_covariant_transport.json\n";
    return 0;
}
