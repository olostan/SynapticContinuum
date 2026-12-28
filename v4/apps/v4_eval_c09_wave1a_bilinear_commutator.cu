// SynapticContinuum V4 — Campaign 09 Wave 1A (x299 cuda:0, RTX 3080 Ti, sm_86)
// Track A: Bilinear Domain-Coupled Operators (A_m = u_m v_m^T),
//          Acquired Functional Coordinates (Phi(x) = [<v_m,x>, <u_m,x>]),
//          and Operator-Affordance Commutator (J_{m,n} = <v_n, u_m>).
//
// Evaluates n=32 independent O(64)-rotated seeds on:
//   1. Functional Discrimination (FuncSep: high raw-cos diff-role vs low raw-cos same-role)
//   2. Unobserved 2-Hop & 3-Hop Causal Reachability (persistence trap x_0 in bank)
//   3. Surgical Causal Ablation (zero T1 / J_{1,2}: Hop2 drops, unrelated T3 preserved)
//   4. Unfamiliar World B 5-Shot Transfer (new orthogonal clutter, linear combo of ops)
//   5. Isotropic Null World Control (MP-gated extraction -> ~0 spurious ops, ~1.00 quiet)
//
// Mandatory Honest Comparators (exact same rotated seeds):
//   - BILINEAR_PHI_COMM
//   - C08_ADDITIVE_OP
//   - SHAM_OP
//   - NO_SILENCE
//   - ONLINE_RIDGE_RAW
//   - ONLINE_MLP_2LAYER
//   - EPISODIC_KNN

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int N_SEEDS = 32;
constexpr int N_OPS_TRUE = 3;
constexpr int MAX_OPS = 8;
constexpr int N_TR_R0 = 150;
constexpr int N_TR_R1 = 120;
constexpr int N_TR_R2 = 90;
constexpr int N_TR = N_TR_R0 + N_TR_R1 + N_TR_R2; // 360 observed 1-hop transitions
constexpr int N_FUNC_PAIRS = 100;
constexpr int N_HOP_EVAL = 60;
constexpr int N_WORLDB_SHOT = 5;
constexpr int N_WORLDB_EVAL = 60;
constexpr int N_T3_EVAL = 60;
constexpr int MLP_H = 32;

constexpr float TAU_J = 0.40f;          // Gauge-invariant commutator threshold |J_{m,n}| > TAU_J
constexpr float MP_SAFETY = 1.45f;      // Conservative finite-sample factor above 2*tau*sqrt(D)

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

// ---------------- CPU vector utilities ----------------
static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) s += a[d] * b[d];
    return s;
}
static inline float norm_d(const float* a) {
    return std::sqrt(std::max(0.0f, dot_d(a, a)));
}
static inline void normalize_d(float* a) {
    float n = norm_d(a);
    if (n > 1e-8f) {
        float inv = 1.0f / n;
        for (int d = 0; d < D; ++d) a[d] *= inv;
    } else {
        std::memset(a, 0, sizeof(float) * D);
    }
}
static inline float cos_d(const float* a, const float* b) {
    float na = norm_d(a), nb = norm_d(b);
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return dot_d(a, b) / (na * nb);
}
static inline void project_orth(const float* delta, const float* x, float* out) {
    float proj = dot_d(delta, x);
    for (int d = 0; d < D; ++d) out[d] = delta[d] - proj * x[d];
}
static inline float cos_vec(const std::vector<float>& a, const std::vector<float>& b) {
    float num = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        num += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na < 1e-12f || nb < 1e-12f) return 0.0f;
    return num / std::sqrt(na * nb);
}

static float compute_auroc(const std::vector<float>& pos, const std::vector<float>& neg) {
    if (pos.empty() || neg.empty()) return 0.5f;
    double wins = 0.0;
    for (float p : pos) {
        for (float n : neg) {
            if (p > n) wins += 1.0;
            else if (p == n) wins += 0.5;
        }
    }
    return static_cast<float>(wins / (double(pos.size()) * double(neg.size())));
}

// ---------------- CUDA kernels (RTX 3080 Ti, sm_86) ----------------
// Computes batched cross-covariance: C[s, r, c] = (1/n_tr) * sum_i Y[s, i, r] * X[s, i, c]
__global__ void cross_cov_batched_kernel(const float* __restrict__ X,
                                         const float* __restrict__ Y,
                                         float* __restrict__ C,
                                         int n_seeds, int n_tr) {
    int s = blockIdx.z;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_seeds || r >= D || c >= D) return;
    const float* Xs = X + (size_t)s * n_tr * D;
    const float* Ys = Y + (size_t)s * n_tr * D;
    float acc = 0.0f;
    for (int i = 0; i < n_tr; ++i) {
        acc += Ys[i * D + r] * Xs[i * D + c];
    }
    C[(size_t)s * D * D + r * D + c] = acc / static_cast<float>(n_tr);
}

// Computes batched symmetric covariance: S[s, r, c] = (1/n_tr) * sum_i Y[s, i, r] * Y[s, i, c]
__global__ void sym_cov_batched_kernel(const float* __restrict__ Y,
                                       float* __restrict__ S,
                                       int n_seeds, int n_tr) {
    int s = blockIdx.z;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_seeds || r >= D || c >= D) return;
    const float* Ys = Y + (size_t)s * n_tr * D;
    float acc = 0.0f;
    for (int i = 0; i < n_tr; ++i) {
        acc += Ys[i * D + r] * Ys[i * D + c];
    }
    S[(size_t)s * D * D + r * D + c] = acc / static_cast<float>(n_tr);
}

// Batched one-sided Jacobi SVD on GPU (1 block per seed, 64 threads per block)
// Input: C_in [n_seeds, D, D] (row-major).
// Computes C = U * diag(sigma) * V^T, outputs top_k sorted singular triplets:
//   sigma_out [n_seeds, D] (descending)
//   U_out     [n_seeds, top_k, D]
//   V_out     [n_seeds, top_k, D]
__global__ void jacobi_svd_batched_kernel(const float* __restrict__ C_in,
                                          float* __restrict__ sigma_out,
                                          float* __restrict__ U_out,
                                          float* __restrict__ V_out,
                                          int n_seeds, int top_k, int max_sweeps) {
    int s = blockIdx.x;
    if (s >= n_seeds) return;
    int tid = threadIdx.x; // 0..D-1

    // Shared memory: A (64x64 col-major stored as [col][row]) and V (64x64 col-major)
    // Wait: 2 * 64 * 64 * 4 = 32 KiB (fits cleanly in 48 KiB default shared mem).
    __shared__ float A[D][D];
    __shared__ float V[D][D];
    __shared__ float s_dot[D];
    __shared__ float s_c, s_s;
    __shared__ int s_changed;
    __shared__ float norms[D];
    __shared__ int order[D];

    const float* Cs = C_in + (size_t)s * D * D;
    // Load C row-major into A[col][row] so each thread handles row `tid` smoothly across cols
    for (int col = 0; col < D; ++col) {
        A[col][tid] = Cs[tid * D + col];
        V[col][tid] = (col == tid) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        if (tid == 0) s_changed = 0;
        __syncthreads();

        for (int p = 0; p < D - 1; ++p) {
            for (int q = p + 1; q < D; ++q) {
                float ap = A[p][tid];
                float aq = A[q][tid];
                s_dot[tid] = ap * ap;
                __syncthreads();
                for (int off = D / 2; off > 0; off >>= 1) {
                    if (tid < off) s_dot[tid] += s_dot[tid + off];
                    __syncthreads();
                }
                float app = s_dot[0];

                s_dot[tid] = aq * aq;
                __syncthreads();
                for (int off = D / 2; off > 0; off >>= 1) {
                    if (tid < off) s_dot[tid] += s_dot[tid + off];
                    __syncthreads();
                }
                float aqq = s_dot[0];

                s_dot[tid] = ap * aq;
                __syncthreads();
                for (int off = D / 2; off > 0; off >>= 1) {
                    if (tid < off) s_dot[tid] += s_dot[tid + off];
                    __syncthreads();
                }
                float apq = s_dot[0];

                if (tid == 0) {
                    if (fabsf(apq) > 1e-7f * sqrtf(fmaxf(app * aqq, 1e-20f))) {
                        float tau = (aqq - app) / (2.0f * apq);
                        float t = (tau >= 0.0f)
                                  ? 1.0f / (tau + sqrtf(1.0f + tau * tau))
                                  : -1.0f / (-tau + sqrtf(1.0f + tau * tau));
                        float c = rsqrtf(1.0f + t * t);
                        float sn = t * c;
                        s_c = c;
                        s_s = sn;
                        s_changed = 1;
                    } else {
                        s_c = 1.0f;
                        s_s = 0.0f;
                    }
                }
                __syncthreads();

                float c = s_c;
                float sn = s_s;
                if (sn != 0.0f) {
                    float np = c * ap - sn * aq;
                    float nq = sn * ap + c * aq;
                    A[p][tid] = np;
                    A[q][tid] = nq;

                    float vp = V[p][tid];
                    float vq = V[q][tid];
                    V[p][tid] = c * vp - sn * vq;
                    V[q][tid] = sn * vp + c * vq;
                    __syncthreads();
                }
            }
        }
        if (s_changed == 0) break;
    }

    // Compute singular values = column norms of A
    for (int col = 0; col < D; ++col) {
        float val = A[col][tid];
        s_dot[tid] = val * val;
        __syncthreads();
        for (int off = D / 2; off > 0; off >>= 1) {
            if (tid < off) s_dot[tid] += s_dot[tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            norms[col] = sqrtf(fmaxf(s_dot[0], 0.0f));
            order[col] = col;
        }
        __syncthreads();
    }

    // Simple descending selection sort on thread 0 (D=64 -> 2016 comparisons, instant)
    if (tid == 0) {
        for (int i = 0; i < D - 1; ++i) {
            int best = i;
            for (int j = i + 1; j < D; ++j) {
                if (norms[order[j]] > norms[order[best]]) best = j;
            }
            if (best != i) {
                int tmp = order[i];
                order[i] = order[best];
                order[best] = tmp;
            }
        }
        for (int i = 0; i < D; ++i) {
            sigma_out[(size_t)s * D + i] = norms[order[i]];
        }
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        int col = order[k];
        float sig = norms[col];
        float u_val = (sig > 1e-8f) ? (A[col][tid] / sig) : 0.0f;
        float v_val = V[col][tid];
        U_out[((size_t)s * top_k + k) * D + tid] = u_val;
        V_out[((size_t)s * top_k + k) * D + tid] = v_val;
    }
}

// Compute residual variance norms per seed on GPU for exact MP gate
__global__ void rms_norms_batched_kernel(const float* __restrict__ X,
                                         const float* __restrict__ Y,
                                         float* __restrict__ rx_out,
                                         float* __restrict__ ry_out,
                                         int n_seeds, int n_tr) {
    int s = blockIdx.x;
    if (s >= n_seeds) return;
    int tid = threadIdx.x;
    const float* Xs = X + (size_t)s * n_tr * D;
    const float* Ys = Y + (size_t)s * n_tr * D;
    float sx = 0.0f, sy = 0.0f;
    for (int i = tid; i < n_tr * D; i += blockDim.x) {
        float vx = Xs[i], vy = Ys[i];
        sx += vx * vx;
        sy += vy * vy;
    }
    __shared__ float bx[128], by[128];
    bx[tid] = sx;
    by[tid] = sy;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            bx[tid] += bx[tid + off];
            by[tid] += by[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        rx_out[s] = sqrtf(bx[0] / static_cast<float>(n_tr));
        ry_out[s] = sqrtf(by[0] / static_cast<float>(n_tr));
    }
}

// ---------------- Host linear algebra (ridge, Gaussian solve) ----------------
static bool solve_linear_system(int n, std::vector<double> A, std::vector<double> b, std::vector<double>& x) {
    // Gauss-Jordan with partial pivoting
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_v = std::fabs(A[col * n + col]);
        for (int row = col + 1; row < n; ++row) {
            double v = std::fabs(A[row * n + col]);
            if (v > max_v) { max_v = v; pivot = row; }
        }
        if (max_v < 1e-12) return false;
        if (pivot != col) {
            for (int c = col; c < n; ++c) std::swap(A[col * n + c], A[pivot * n + c]);
            std::swap(b[col], b[pivot]);
        }
        double diag = A[col * n + col];
        for (int c = col; c < n; ++c) A[col * n + c] /= diag;
        b[col] /= diag;
        for (int row = 0; row < n; ++row) {
            if (row == col) continue;
            double f = A[row * n + col];
            for (int c = col; c < n; ++c) A[row * n + c] -= f * A[col * n + c];
            b[row] -= f * b[col];
        }
    }
    x = std::move(b);
    return true;
}

// Fit W (D x D) minimizing ||Y - X W^T||_F^2 + lambda ||W||_F^2
static void fit_ridge_matrix(const std::vector<float>& X,
                             const std::vector<float>& Y,
                             int n_tr, double lambda,
                             std::vector<float>& W) {
    std::vector<double> G(D * D, 0.0);
    std::vector<double> B(D * D, 0.0);
    for (int i = 0; i < n_tr; ++i) {
        const float* xi = &X[i * D];
        const float* yi = &Y[i * D];
        for (int r = 0; r < D; ++r) {
            double xr = xi[r];
            for (int c = 0; c < D; ++c) {
                G[r * D + c] += xr * xi[c];
                B[r * D + c] += xr * yi[c];
            }
        }
    }
    for (int d = 0; d < D; ++d) G[d * D + d] += lambda;

    // Solve G * W^T = B column by column via LU or Gauss-Jordan inverse
    // Compute G_inv with Gauss-Jordan
    std::vector<double> aug(D * 2 * D, 0.0);
    for (int r = 0; r < D; ++r) {
        for (int c = 0; c < D; ++c) aug[r * 2 * D + c] = G[r * D + c];
        aug[r * 2 * D + D + r] = 1.0;
    }
    for (int col = 0; col < D; ++col) {
        int pivot = col;
        double max_v = std::fabs(aug[col * 2 * D + col]);
        for (int row = col + 1; row < D; ++row) {
            double v = std::fabs(aug[row * 2 * D + col]);
            if (v > max_v) { max_v = v; pivot = row; }
        }
        if (max_v < 1e-12) continue;
        if (pivot != col) {
            for (int c = 0; c < 2 * D; ++c) std::swap(aug[col * 2 * D + c], aug[pivot * 2 * D + c]);
        }
        double diag = aug[col * 2 * D + col];
        for (int c = 0; c < 2 * D; ++c) aug[col * 2 * D + c] /= diag;
        for (int row = 0; row < D; ++row) {
            if (row == col) continue;
            double f = aug[row * 2 * D + col];
            for (int c = 0; c < 2 * D; ++c) aug[row * 2 * D + c] -= f * aug[col * 2 * D + c];
        }
    }
    W.assign(D * D, 0.0f);
    // W[out, in] = (G_inv * B)[in, out]
    for (int out_d = 0; out_d < D; ++out_d) {
        for (int in_d = 0; in_d < D; ++in_d) {
            double val = 0.0;
            for (int k = 0; k < D; ++k) {
                val += aug[in_d * 2 * D + D + k] * B[k * D + out_d];
            }
            W[out_d * D + in_d] = static_cast<float>(val);
        }
    }
}

static void apply_mat(const std::vector<float>& W, const float* x, float* out) {
    for (int r = 0; r < D; ++r) {
        float s = 0.0f;
        const float* Wr = &W[r * D];
        for (int c = 0; c < D; ++c) s += Wr[c] * x[c];
        out[r] = s;
    }
}

// ---------------- Online 2-layer tanh MLP (64 -> 32 -> 64) ----------------
struct MLP {
    std::vector<float> W1, b1, W2, b2; // W1: H x D, W2: D x H
    void init(std::mt19937& rng) {
        std::normal_distribution<float> n1(0.0f, std::sqrt(1.0f / D));
        std::normal_distribution<float> n2(0.0f, std::sqrt(1.0f / MLP_H));
        W1.resize(MLP_H * D);
        b1.assign(MLP_H, 0.0f);
        W2.resize(D * MLP_H);
        b2.assign(D, 0.0f);
        for (auto& v : W1) v = n1(rng);
        for (auto& v : W2) v = n2(rng);
    }
    void forward(const float* x, float* h, float* out) const {
        for (int i = 0; i < MLP_H; ++i) {
            float s = b1[i];
            const float* w = &W1[i * D];
            for (int d = 0; d < D; ++d) s += w[d] * x[d];
            h[i] = std::tanh(s);
        }
        for (int o = 0; o < D; ++o) {
            float s = b2[o];
            const float* w = &W2[o * MLP_H];
            for (int i = 0; i < MLP_H; ++i) s += w[i] * h[i];
            out[o] = s;
        }
    }
    void train_online(const std::vector<float>& X, const std::vector<float>& Y,
                      int n_tr, int epochs, float lr, float wd, std::mt19937& rng) {
        std::vector<int> idx(n_tr);
        std::iota(idx.begin(), idx.end(), 0);
        float h[MLP_H], pred[D], dh[MLP_H], dy[D];
        for (int ep = 0; ep < epochs; ++ep) {
            std::shuffle(idx.begin(), idx.end(), rng);
            float cur_lr = lr * (1.0f - 0.5f * float(ep) / float(std::max(1, epochs)));
            for (int k = 0; k < n_tr; ++k) {
                int i = idx[k];
                const float* x = &X[i * D];
                const float* y = &Y[i * D];
                forward(x, h, pred);
                for (int o = 0; o < D; ++o) dy[o] = pred[o] - y[o];
                for (int j = 0; j < MLP_H; ++j) {
                    float s = 0.0f;
                    for (int o = 0; o < D; ++o) s += W2[o * MLP_H + j] * dy[o];
                    dh[j] = s * (1.0f - h[j] * h[j]);
                }
                for (int o = 0; o < D; ++o) {
                    float* w = &W2[o * MLP_H];
                    float g = dy[o];
                    b2[o] -= cur_lr * g;
                    for (int j = 0; j < MLP_H; ++j) {
                        w[j] -= cur_lr * (g * h[j] + wd * w[j]);
                    }
                }
                for (int j = 0; j < MLP_H; ++j) {
                    float* w = &W1[j * D];
                    float g = dh[j];
                    b1[j] -= cur_lr * g;
                    for (int d = 0; d < D; ++d) {
                        w[d] -= cur_lr * (g * x[d] + wd * w[d]);
                    }
                }
            }
        }
    }
    void predict(const float* x, float* out) const {
        float h[MLP_H];
        forward(x, h, out);
    }
};

// ---------------- World struct (per seed, fresh O(64) rotation) ----------------
struct World {
    float Q[D][D]; // Q[axis][d] orthonormal basis in R^64
    float v_true[N_OPS_TRUE][D]; // e0, e1, e2
    float w_true[N_OPS_TRUE][D]; // e3, e4, e5
    float u_true[N_OPS_TRUE][D]; // u1=0.8v2+0.6w1, u2=0.8v3+0.6w2, u3=w3
    float gamma_true[N_OPS_TRUE] = {0.95f, 0.80f, 0.65f};
    float wb_coeff[N_OPS_TRUE];

    void init(std::mt19937& rng) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        // Fresh random orthogonal matrix Q via modified Gram-Schmidt
        for (int i = 0; i < D; ++i) {
            for (int d = 0; d < D; ++d) Q[i][d] = nd(rng);
            for (int j = 0; j < i; ++j) {
                float proj = dot_d(Q[i], Q[j]);
                for (int d = 0; d < D; ++d) Q[i][d] -= proj * Q[j][d];
            }
            normalize_d(Q[i]);
        }
        for (int m = 0; m < N_OPS_TRUE; ++m) {
            std::memcpy(v_true[m], Q[m], sizeof(float) * D);
            std::memcpy(w_true[m], Q[N_OPS_TRUE + m], sizeof(float) * D);
        }
        // u1 = 0.80 * v2 + 0.60 * w1  (<v2, u1> = 0.80)
        // u2 = 0.80 * v3 + 0.60 * w2  (<v3, u2> = 0.80)
        // u3 = w3                      (orthogonal to v1, v2, v3)
        for (int d = 0; d < D; ++d) {
            u_true[0][d] = 0.80f * v_true[1][d] + 0.60f * w_true[0][d];
            u_true[1][d] = 0.80f * v_true[2][d] + 0.60f * w_true[1][d];
            u_true[2][d] = w_true[2][d];
        }
        std::uniform_real_distribution<float> ud(0.35f, 0.85f);
        std::bernoulli_distribution bd(0.5);
        for (int m = 0; m < N_OPS_TRUE; ++m) {
            wb_coeff[m] = (bd(rng) ? 1.0f : -1.0f) * ud(rng);
        }
    }

    // Generate state in role r (0,1,2) with optional fixed clutter unit vector (in span e6..e9)
    void sample_state(int role, std::mt19937& rng, float* out,
                      const float* fixed_clutter = nullptr,
                      int clutter_start = 6, int clutter_dim = 4,
                      float r_mag = 0.50f, float c_mag = 0.82f,
                      float bg_mag = 0.24f) const {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::memset(out, 0, sizeof(float) * D);
        // Causal role component
        float rm = r_mag * (0.90f + 0.20f * std::uniform_real_distribution<float>(0.0f, 1.0f)(rng));
        for (int d = 0; d < D; ++d) out[d] += rm * v_true[role][d];

        // Shared high-variance sensory clutter
        if (fixed_clutter) {
            for (int d = 0; d < D; ++d) out[d] += c_mag * fixed_clutter[d];
        } else {
            float cl[D] = {};
            for (int k = 0; k < clutter_dim; ++k) {
                float w = nd(rng);
                for (int d = 0; d < D; ++d) cl[d] += w * Q[clutter_start + k][d];
            }
            normalize_d(cl);
            for (int d = 0; d < D; ++d) out[d] += c_mag * cl[d];
        }

        // Background entity/context variation (axes 14..63, disjoint from World A & B clutter)
        float bg[D] = {};
        for (int k = 14; k < D; ++k) {
            float w = nd(rng);
            for (int d = 0; d < D; ++d) bg[d] += w * Q[k][d];
        }
        normalize_d(bg);
        for (int d = 0; d < D; ++d) out[d] += bg_mag * bg[d];

        normalize_d(out);
    }

    // Apply true 1-hop operator m (0,1,2)
    void apply_true_op(int m, const float* x_in, float* x_out, std::mt19937& rng, float noise_std = 0.015f) const {
        std::normal_distribution<float> nd(0.0f, noise_std);
        float amp = gamma_true[m] * dot_d(v_true[m], x_in);
        for (int d = 0; d < D; ++d) {
            x_out[d] = x_in[d] + amp * u_true[m][d] + nd(rng);
        }
        normalize_d(x_out);
    }

    // Sample World B state (orthogonal clutter in axes 10..13, shifted background)
    void sample_worldb_state(std::mt19937& rng, float* out) const {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::memset(out, 0, sizeof(float) * D);
        // Mixed domain activation across v1, v2, v3
        for (int m = 0; m < N_OPS_TRUE; ++m) {
            float a = 0.35f + 0.35f * std::fabs(nd(rng));
            float sgn = (nd(rng) >= 0.0f) ? 1.0f : -1.0f;
            for (int d = 0; d < D; ++d) out[d] += sgn * a * v_true[m][d];
        }
        // Novel orthogonal clutter (axes 10..13)
        float cl[D] = {};
        for (int k = 10; k < 14; ++k) {
            float w = nd(rng);
            for (int d = 0; d < D; ++d) cl[d] += w * Q[k][d];
        }
        normalize_d(cl);
        for (int d = 0; d < D; ++d) out[d] += 0.78f * cl[d];
        // Shifted background offset along Q[14]
        for (int d = 0; d < D; ++d) out[d] += 0.25f * Q[14][d];
        // Entity variation
        float bg[D] = {};
        for (int k = 15; k < D; ++k) {
            float w = nd(rng);
            for (int d = 0; d < D; ++d) bg[d] += w * Q[k][d];
        }
        normalize_d(bg);
        for (int d = 0; d < D; ++d) out[d] += 0.22f * bg[d];
        normalize_d(out);
    }

    void apply_worldb(const float* x_in, float* x_out, std::mt19937& rng, float noise_std = 0.01f) const {
        std::normal_distribution<float> nd(0.0f, noise_std);
        for (int d = 0; d < D; ++d) x_out[d] = x_in[d] + nd(rng);
        for (int m = 0; m < N_OPS_TRUE; ++m) {
            float amp = wb_coeff[m] * dot_d(v_true[m], x_in);
            for (int d = 0; d < D; ++d) x_out[d] += amp * u_true[m][d];
        }
        normalize_d(x_out);
    }
};

// ---------------- Metric accumulator ----------------
struct MethodMetrics {
    std::string name;
    std::vector<float> func_auroc;
    std::vector<float> func_margin;
    std::vector<float> hop2_acc;
    std::vector<float> hop3_acc;
    std::vector<float> hop2_dcos;
    std::vector<float> hop3_dcos;
    std::vector<float> ablate_drop;
    std::vector<float> ablate_t3_keep;
    std::vector<float> worldb_5shot_cos;
    std::vector<float> null_ops;
    std::vector<float> null_quiet;
};

static float mean_v(const std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    double s = 0.0;
    for (float x : v) s += x;
    return static_cast<float>(s / v.size());
}
static float std_v(const std::vector<float>& v) {
    if (v.size() < 2) return 0.0f;
    double m = mean_v(v), s = 0.0;
    for (float x : v) { double d = x - m; s += d * d; }
    return static_cast<float>(std::sqrt(s / (v.size() - 1)));
}

// ---------------- Bilinear operator model helper ----------------
struct OpModel {
    int n_ops = 0;
    float u[MAX_OPS][D];
    float v[MAX_OPS][D];
    float sigma[MAX_OPS];
    float gain[MAX_OPS];
    float J[MAX_OPS][MAX_OPS]; // <v_n, u_m>
    int chain_2_next[MAX_OPS]; // strongest outgoing |J_{m,n}| > TAU_J, else -1
    int chain_3_next[MAX_OPS]; // 2nd hop from chain_2_next[m]

    void build_from_uv(int m_ops, const float* U_src, const float* V_src, const float* sig_src,
                       const std::vector<float>& X_tr, const std::vector<float>& D_tr, int n_tr) {
        n_ops = std::min(m_ops, MAX_OPS);
        for (int m = 0; m < n_ops; ++m) {
            std::memcpy(u[m], U_src + m * D, sizeof(float) * D);
            std::memcpy(v[m], V_src + m * D, sizeof(float) * D);
            sigma[m] = sig_src ? sig_src[m] : 1.0f;
            // Calibrate scalar gain strictly from Phase 1 observed transitions (no test leak)
            double num = 0.0, den = 1e-4;
            for (int i = 0; i < n_tr; ++i) {
                float a = dot_d(v[m], &X_tr[i * D]);
                float b = dot_d(u[m], &D_tr[i * D]);
                num += double(a) * double(b);
                den += double(a) * double(a);
            }
            gain[m] = static_cast<float>(num / den);
        }
        recompute_commutator();
    }

    void recompute_commutator() {
        for (int m = 0; m < n_ops; ++m) {
            chain_2_next[m] = -1;
            chain_3_next[m] = -1;
            float best_abs = TAU_J;
            for (int n = 0; n < n_ops; ++n) {
                J[m][n] = (m == n) ? 0.0f : dot_d(v[n], u[m]);
                if (m != n && std::fabs(J[m][n]) > best_abs) {
                    best_abs = std::fabs(J[m][n]);
                    chain_2_next[m] = n;
                }
            }
        }
        for (int m = 0; m < n_ops; ++m) {
            int n = chain_2_next[m];
            if (n >= 0) {
                int p = chain_2_next[n];
                if (p >= 0 && p != m && p != n) chain_3_next[m] = p;
            }
        }
    }

    // Acquired functional coordinates Phi(x) in R^{2M}
    void phi(const float* x, std::vector<float>& out) const {
        out.resize(2 * n_ops);
        for (int m = 0; m < n_ops; ++m) {
            out[2 * m]     = dot_d(v[m], x);
            out[2 * m + 1] = dot_d(u[m], x);
        }
    }

    int select_best_op(const float* x) const {
        if (n_ops == 0) return -1;
        int best = 0;
        float best_a = std::fabs(dot_d(v[0], x));
        for (int m = 1; m < n_ops; ++m) {
            float a = std::fabs(dot_d(v[m], x));
            if (a > best_a) { best_a = a; best = m; }
        }
        return best;
    }

    void apply_op(int m, const float* x_in, float* x_out) const {
        if (m < 0 || m >= n_ops) { std::memcpy(x_out, x_in, sizeof(float) * D); return; }
        float amp = gain[m] * dot_d(v[m], x_in);
        for (int d = 0; d < D; ++d) x_out[d] = x_in[d] + amp * u[m][d];
        normalize_d(x_out);
    }

    void predict_hop2(const float* x0, float* x2_out) const {
        int m = select_best_op(x0);
        if (m < 0) { std::memcpy(x2_out, x0, sizeof(float) * D); return; }
        float x1[D];
        apply_op(m, x0, x1);
        int n = chain_2_next[m];
        if (n >= 0) apply_op(n, x1, x2_out);
        else std::memcpy(x2_out, x1, sizeof(float) * D);
    }

    void predict_hop3(const float* x0, float* x3_out) const {
        int m = select_best_op(x0);
        if (m < 0) { std::memcpy(x3_out, x0, sizeof(float) * D); return; }
        float x1[D], x2[D];
        apply_op(m, x0, x1);
        int n = chain_2_next[m];
        if (n < 0) { std::memcpy(x3_out, x1, sizeof(float) * D); return; }
        apply_op(n, x1, x2);
        int p = chain_3_next[m];
        if (p >= 0) apply_op(p, x2, x3_out);
        else std::memcpy(x3_out, x2, sizeof(float) * D);
    }

    // Fit scalar operator weights w[0..n_ops-1] from 5 World B transitions in Phi-space
    void fit_worldb_phi(const std::vector<float>& Xb, const std::vector<float>& Db,
                        int n_shot, std::vector<float>& w_out) const {
        w_out.assign(n_ops, 0.0f);
        if (n_ops == 0) return;
        std::vector<double> G(n_ops * n_ops, 0.0);
        std::vector<double> b(n_ops, 0.0);
        for (int i = 0; i < n_shot; ++i) {
            const float* xi = &Xb[i * D];
            const float* di = &Db[i * D];
            std::vector<float> a(n_ops);
            for (int m = 0; m < n_ops; ++m) a[m] = dot_d(v[m], xi);
            for (int m = 0; m < n_ops; ++m) {
                b[m] += double(a[m]) * double(dot_d(u[m], di));
                for (int n = 0; n < n_ops; ++n) {
                    G[m * n_ops + n] += double(a[m]) * double(a[n]) * double(dot_d(u[m], u[n]));
                }
            }
        }
        for (int m = 0; m < n_ops; ++m) G[m * n_ops + m] += 1e-2;
        std::vector<double> sol;
        if (solve_linear_system(n_ops, G, b, sol)) {
            for (int m = 0; m < n_ops; ++m) w_out[m] = static_cast<float>(sol[m]);
        }
    }

    void predict_worldb_delta(const std::vector<float>& w, const float* x, float* d_out) const {
        std::memset(d_out, 0, sizeof(float) * D);
        for (int m = 0; m < n_ops; ++m) {
            float amp = w[m] * dot_d(v[m], x);
            for (int d = 0; d < D; ++d) d_out[d] += amp * u[m][d];
        }
    }
};

static int eval_retrieval_4way(const float* pred, const float* target,
                               const float* trap1, const float* trap2, const float* trap3) {
    float c_t = cos_d(pred, target);
    float c_1 = cos_d(pred, trap1);
    float c_2 = cos_d(pred, trap2);
    float c_3 = cos_d(pred, trap3);
    // Strict > breaks ties in favor of traps (so raw persistence x_0 scores 0.00!)
    return (c_t > c_1 && c_t > c_2 && c_t > c_3) ? 1 : 0;
}

static void predict_knn_delta(const std::vector<float>& X_tr, const std::vector<float>& D_tr,
                              int n_tr, const float* x, int k_nn, float* d_out) {
    std::vector<std::pair<float, int>> sims(n_tr);
    for (int i = 0; i < n_tr; ++i) sims[i] = {cos_d(x, &X_tr[i * D]), i};
    int k = std::min(k_nn, n_tr);
    std::partial_sort(sims.begin(), sims.begin() + k, sims.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::memset(d_out, 0, sizeof(float) * D);
    float wsum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float w = std::max(0.0f, sims[j].first);
        wsum += w;
        const float* di = &D_tr[sims[j].second * D];
        for (int d = 0; d < D; ++d) d_out[d] += w * di[d];
    }
    if (wsum > 1e-6f) {
        float inv = 1.0f / wsum;
        for (int d = 0; d < D; ++d) d_out[d] *= inv;
    }
}

} // namespace

int main() {
    auto t_wall0 = std::chrono::steady_clock::now();

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== SynapticContinuum V4 C09 Wave 1A: Bilinear Operators + Phi(x) + Commutator ===\n");
    std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("Config: D=%d, N_SEEDS=%d, N_TR=%d (%d/%d/%d), TAU_J=%.2f, MP_SAFETY=%.2f\n\n",
                D, N_SEEDS, N_TR, N_TR_R0, N_TR_R1, N_TR_R2, TAU_J, MP_SAFETY);

    // 1. Generate all 32 rotated worlds + Phase 1 observed transitions + Null worlds
    std::vector<World> worlds(N_SEEDS);
    std::vector<float> h_X((size_t)N_SEEDS * N_TR * D);
    std::vector<float> h_Dorth((size_t)N_SEEDS * N_TR * D);
    std::vector<float> h_X_null((size_t)N_SEEDS * N_TR * D);
    std::vector<float> h_Dorth_null((size_t)N_SEEDS * N_TR * D);
    std::vector<int>   h_role((size_t)N_SEEDS * N_TR);

    for (int s = 0; s < N_SEEDS; ++s) {
        std::mt19937 rng(20260900u + s * 1009u);
        worlds[s].init(rng);
        int counts[N_OPS_TRUE] = {N_TR_R0, N_TR_R1, N_TR_R2};
        int idx = 0;
        for (int r = 0; r < N_OPS_TRUE; ++r) {
            for (int i = 0; i < counts[r]; ++i) {
                float x0[D], x1[D], del[D], dorth[D];
                worlds[s].sample_state(r, rng, x0);
                worlds[s].apply_true_op(r, x0, x1, rng, 0.015f);
                for (int d = 0; d < D; ++d) del[d] = x1[d] - x0[d];
                project_orth(del, x0, dorth);
                std::memcpy(&h_X[((size_t)s * N_TR + idx) * D], x0, sizeof(float) * D);
                std::memcpy(&h_Dorth[((size_t)s * N_TR + idx) * D], dorth, sizeof(float) * D);
                h_role[(size_t)s * N_TR + idx] = r;
                ++idx;
            }
        }
        // Isotropic Gaussian null world (equal sample size N_TR)
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int i = 0; i < N_TR; ++i) {
            float x0[D], x1[D], del[D], dorth[D];
            for (int d = 0; d < D; ++d) { x0[d] = nd(rng); x1[d] = nd(rng); }
            normalize_d(x0);
            normalize_d(x1);
            for (int d = 0; d < D; ++d) del[d] = x1[d] - x0[d];
            project_orth(del, x0, dorth);
            std::memcpy(&h_X_null[((size_t)s * N_TR + i) * D], x0, sizeof(float) * D);
            std::memcpy(&h_Dorth_null[((size_t)s * N_TR + i) * D], dorth, sizeof(float) * D);
        }
    }

    // 2. GPU Phase 2: Silence Cross-Covariance + Batched Jacobi SVD (both signal & null)
    float *d_X, *d_Y, *d_C, *d_S, *d_sig, *d_U, *d_V, *d_rx, *d_ry;
    float *d_Xn, *d_Yn, *d_Cn, *d_sign, *d_Un, *d_Vn, *d_rxn, *d_ryn;
    float *d_sig_s, *d_Us, *d_Vs;
    size_t sz_tr = (size_t)N_SEEDS * N_TR * D * sizeof(float);
    size_t sz_mat = (size_t)N_SEEDS * D * D * sizeof(float);
    size_t sz_sig = (size_t)N_SEEDS * D * sizeof(float);
    size_t sz_uv = (size_t)N_SEEDS * MAX_OPS * D * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_X, sz_tr));
    CUDA_CHECK(cudaMalloc(&d_Y, sz_tr));
    CUDA_CHECK(cudaMalloc(&d_C, sz_mat));
    CUDA_CHECK(cudaMalloc(&d_S, sz_mat));
    CUDA_CHECK(cudaMalloc(&d_sig, sz_sig));
    CUDA_CHECK(cudaMalloc(&d_U, sz_uv));
    CUDA_CHECK(cudaMalloc(&d_V, sz_uv));
    CUDA_CHECK(cudaMalloc(&d_rx, N_SEEDS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ry, N_SEEDS * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_Xn, sz_tr));
    CUDA_CHECK(cudaMalloc(&d_Yn, sz_tr));
    CUDA_CHECK(cudaMalloc(&d_Cn, sz_mat));
    CUDA_CHECK(cudaMalloc(&d_sign, sz_sig));
    CUDA_CHECK(cudaMalloc(&d_Un, sz_uv));
    CUDA_CHECK(cudaMalloc(&d_Vn, sz_uv));
    CUDA_CHECK(cudaMalloc(&d_rxn, N_SEEDS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ryn, N_SEEDS * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_sig_s, sz_sig));
    CUDA_CHECK(cudaMalloc(&d_Us, sz_uv));
    CUDA_CHECK(cudaMalloc(&d_Vs, sz_uv));

    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), sz_tr, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y, h_Dorth.data(), sz_tr, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Xn, h_X_null.data(), sz_tr, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Yn, h_Dorth_null.data(), sz_tr, cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    dim3 block_cc(16, 16, 1);
    dim3 grid_cc((D + 15) / 16, (D + 15) / 16, N_SEEDS);
    cross_cov_batched_kernel<<<grid_cc, block_cc>>>(d_X, d_Y, d_C, N_SEEDS, N_TR);
    sym_cov_batched_kernel<<<grid_cc, block_cc>>>(d_Y, d_S, N_SEEDS, N_TR);
    cross_cov_batched_kernel<<<grid_cc, block_cc>>>(d_Xn, d_Yn, d_Cn, N_SEEDS, N_TR);

    rms_norms_batched_kernel<<<N_SEEDS, 128>>>(d_X, d_Y, d_rx, d_ry, N_SEEDS, N_TR);
    rms_norms_batched_kernel<<<N_SEEDS, 128>>>(d_Xn, d_Yn, d_rxn, d_ryn, N_SEEDS, N_TR);

    jacobi_svd_batched_kernel<<<N_SEEDS, D>>>(d_C, d_sig, d_U, d_V, N_SEEDS, MAX_OPS, 18);
    jacobi_svd_batched_kernel<<<N_SEEDS, D>>>(d_S, d_sig_s, d_Us, d_Vs, N_SEEDS, MAX_OPS, 18);
    jacobi_svd_batched_kernel<<<N_SEEDS, D>>>(d_Cn, d_sign, d_Un, d_Vn, N_SEEDS, MAX_OPS, 18);

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));

    std::vector<float> h_sig(N_SEEDS * D), h_U(N_SEEDS * MAX_OPS * D), h_V(N_SEEDS * MAX_OPS * D);
    std::vector<float> h_rx(N_SEEDS), h_ry(N_SEEDS);
    std::vector<float> h_sign(N_SEEDS * D), h_rxn(N_SEEDS), h_ryn(N_SEEDS);
    std::vector<float> h_Us(N_SEEDS * MAX_OPS * D), h_sig_s(N_SEEDS * D);

    CUDA_CHECK(cudaMemcpy(h_sig.data(), d_sig, sz_sig, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_U.data(), d_U, sz_uv, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_V.data(), d_V, sz_uv, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rx.data(), d_rx, N_SEEDS * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ry.data(), d_ry, N_SEEDS * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sign.data(), d_sign, sz_sig, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rxn.data(), d_rxn, N_SEEDS * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ryn.data(), d_ryn, N_SEEDS * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Us.data(), d_Us, sz_uv, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sig_s.data(), d_sig_s, sz_sig, cudaMemcpyDeviceToHost));

    // Diagnostics for singular values & MP gate
    std::vector<float> sig0_v, sig1_v, sig2_v, sig3_v, mp_thr_v, null_sig0_v, null_mp_v;
    std::vector<float> raw_neg_cos_v, raw_pos_cos_v, bil_m_ops_v, j12_align_v, j23_align_v;

    MethodMetrics M_bil{"BILINEAR_PHI_COMM"};
    MethodMetrics M_c08{"C08_ADDITIVE_OP"};
    MethodMetrics M_shm{"SHAM_OP"};
    MethodMetrics M_nos{"NO_SILENCE"};
    MethodMetrics M_rdg{"ONLINE_RIDGE_RAW"};
    MethodMetrics M_mlp{"ONLINE_MLP_2LAYER"};
    MethodMetrics M_knn{"EPISODIC_KNN"};

    // 3. Phase 3: Evaluate all 7 methods on every rotated seed
    for (int s = 0; s < N_SEEDS; ++s) {
        std::mt19937 rng(20269900u + s * 2027u);
        const World& W = worlds[s];

        // Extract seed slice of Phase 1 observed transitions
        std::vector<float> X_tr(h_X.begin() + (size_t)s * N_TR * D,
                                h_X.begin() + (size_t)(s + 1) * N_TR * D);
        std::vector<float> D_tr(h_Dorth.begin() + (size_t)s * N_TR * D,
                                h_Dorth.begin() + (size_t)(s + 1) * N_TR * D);

        // MP threshold: 2 * tau * sqrt(D) * safety = 2 * rx * ry / sqrt(N * D) * safety
        float mp_thr = MP_SAFETY * 2.0f * (h_rx[s] * h_ry[s]) / std::sqrt(float(N_TR) * float(D));
        float mp_thr_null = MP_SAFETY * 2.0f * (h_rxn[s] * h_ryn[s]) / std::sqrt(float(N_TR) * float(D));

        sig0_v.push_back(h_sig[s * D + 0]);
        sig1_v.push_back(h_sig[s * D + 1]);
        sig2_v.push_back(h_sig[s * D + 2]);
        sig3_v.push_back(h_sig[s * D + 3]);
        mp_thr_v.push_back(mp_thr);
        null_sig0_v.push_back(h_sign[s * D + 0]);
        null_mp_v.push_back(mp_thr_null);

        // Count MP-gated operators on real world and null world
        int m_bil = 0;
        for (int k = 0; k < MAX_OPS; ++k) {
            if (h_sig[s * D + k] > mp_thr) ++m_bil;
        }
        int m_null = 0;
        for (int k = 0; k < MAX_OPS; ++k) {
            if (h_sign[s * D + k] > mp_thr_null) ++m_null;
        }
        bil_m_ops_v.push_back(float(m_bil));

        // Build BILINEAR_PHI_COMM
        OpModel bil;
        bil.build_from_uv(m_bil,
                          &h_U[(size_t)s * MAX_OPS * D],
                          &h_V[(size_t)s * MAX_OPS * D],
                          &h_sig[(size_t)s * D],
                          X_tr, D_tr, N_TR);

        // Track alignment of extracted ops with true T1, T2, T3
        int map_true[N_OPS_TRUE] = {-1, -1, -1};
        for (int t = 0; t < N_OPS_TRUE; ++t) {
            float best = -1.0f;
            for (int m = 0; m < bil.n_ops; ++m) {
                float a = std::fabs(dot_d(bil.v[m], W.v_true[t]));
                if (a > best) { best = a; map_true[t] = m; }
            }
        }
        if (map_true[0] >= 0 && map_true[1] >= 0)
            j12_align_v.push_back(std::fabs(bil.J[map_true[0]][map_true[1]]));
        if (map_true[1] >= 0 && map_true[2] >= 0)
            j23_align_v.push_back(std::fabs(bil.J[map_true[1]][map_true[2]]));

        // Build C08_ADDITIVE_OP (top-3 constant shift directions u_m only, no domain v_m, no commutator)
        int m_c08 = 3;
        float c08_u[3][D], c08_mean[3][D];
        for (int k = 0; k < m_c08; ++k) {
            std::memcpy(c08_u[k], &h_Us[((size_t)s * MAX_OPS + k) * D], sizeof(float) * D);
            // Mean delta per observed role gives constant shift vector
            std::memset(c08_mean[k], 0, sizeof(float) * D);
            int cnt = 0;
            for (int i = 0; i < N_TR; ++i) {
                if (h_role[(size_t)s * N_TR + i] == k) {
                    for (int d = 0; d < D; ++d) c08_mean[k][d] += D_tr[i * D + d];
                    ++cnt;
                }
            }
            if (cnt > 0) for (int d = 0; d < D; ++d) c08_mean[k][d] /= float(cnt);
        }

        // Build SHAM_OP (random orthonormal (u_m, v_m) of rank 3 with same gain/commutator pipeline)
        float shm_U[3 * D], shm_V[3 * D], shm_sig[3] = {1.0f, 1.0f, 1.0f};
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int m = 0; m < 3; ++m) {
            float* um = &shm_U[m * D];
            float* vm = &shm_V[m * D];
            for (int d = 0; d < D; ++d) { um[d] = nd(rng); vm[d] = nd(rng); }
            for (int j = 0; j < m; ++j) {
                float pu = dot_d(um, &shm_U[j * D]);
                float pv = dot_d(vm, &shm_V[j * D]);
                for (int d = 0; d < D; ++d) {
                    um[d] -= pu * shm_U[j * D + d];
                    vm[d] -= pv * shm_V[j * D + d];
                }
            }
            normalize_d(um);
            normalize_d(vm);
        }
        OpModel shm;
        shm.build_from_uv(3, shm_U, shm_V, shm_sig, X_tr, D_tr, N_TR);

        // Build ONLINE_RIDGE_RAW (W in R^{64x64} on Phase 1 observed transitions)
        std::vector<float> W_rdg;
        fit_ridge_matrix(X_tr, D_tr, N_TR, 1.0, W_rdg);

        // Build ONLINE_MLP_2LAYER (64 -> 32 -> 64 tanh MLP trained online on Phase 1)
        MLP mlp;
        mlp.init(rng);
        mlp.train_online(X_tr, D_tr, N_TR, 25, 0.04f, 1e-4f, rng);

        // --- Test 1: Functional Discrimination (FuncSep) ---
        std::vector<float> pos_raw, neg_raw, pos_bil, neg_bil, pos_c08, neg_c08, pos_shm, neg_shm;
        std::vector<float> pos_rdg, neg_rdg, pos_mlp, neg_mlp, pos_knn, neg_knn;
        std::vector<float> fa, fb;
        for (int i = 0; i < N_FUNC_PAIRS; ++i) {
            // Hard negative: DIFFERENT roles, SAME high-variance clutter -> raw cos > 0.65
            float cl[D] = {};
            for (int k = 0; k < 4; ++k) {
                float w = nd(rng);
                for (int d = 0; d < D; ++d) cl[d] += w * W.Q[6 + k][d];
            }
            normalize_d(cl);
            int r1 = i % 3, r2 = (i + 1 + (i % 2)) % 3;
            float a[D], b[D];
            W.sample_state(r1, rng, a, cl, 6, 4, 0.44f, 0.87f, 0.16f);
            W.sample_state(r2, rng, b, cl, 6, 4, 0.44f, 0.87f, 0.16f);
            neg_raw.push_back(cos_d(a, b));
            raw_neg_cos_v.push_back(neg_raw.back());

            bil.phi(a, fa); bil.phi(b, fb); neg_bil.push_back(cos_vec(fa, fb));
            shm.phi(a, fa); shm.phi(b, fb); neg_shm.push_back(cos_vec(fa, fb));

            // C08 additive: project onto top-3 delta axes u_m
            fa.resize(3); fb.resize(3);
            for (int k = 0; k < 3; ++k) { fa[k] = dot_d(c08_u[k], a); fb[k] = dot_d(c08_u[k], b); }
            neg_c08.push_back(cos_vec(fa, fb));

            // Ridge/MLP/kNN functional space = predicted delta direction
            float da[D], db[D];
            apply_mat(W_rdg, a, da); apply_mat(W_rdg, b, db); neg_rdg.push_back(cos_d(da, db));
            mlp.predict(a, da); mlp.predict(b, db); neg_mlp.push_back(cos_d(da, db));
            predict_knn_delta(X_tr, D_tr, N_TR, a, 5, da);
            predict_knn_delta(X_tr, D_tr, N_TR, b, 5, db);
            neg_knn.push_back(cos_d(da, db));

            // Hard positive: SAME role, ORTHOGONAL clutter -> raw cos < 0.15
            float cl1[D] = {}, cl2[D] = {};
            for (int k = 0; k < 4; ++k) {
                float w = nd(rng);
                for (int d = 0; d < D; ++d) cl1[d] += w * W.Q[6 + k][d];
            }
            normalize_d(cl1);
            for (int k = 0; k < 4; ++k) {
                float w = nd(rng);
                for (int d = 0; d < D; ++d) cl2[d] += w * W.Q[6 + k][d];
            }
            float proj_c = dot_d(cl2, cl1);
            for (int d = 0; d < D; ++d) cl2[d] -= proj_c * cl1[d];
            normalize_d(cl2);
            // Slightly anti-align clutter to keep raw cosine strictly < 0.15
            float cl2b[D];
            for (int d = 0; d < D; ++d) cl2b[d] = -0.25f * cl1[d] + 0.968f * cl2[d];
            normalize_d(cl2b);
            int rp = i % 3;
            W.sample_state(rp, rng, a, cl1, 6, 4, 0.44f, 0.87f, 0.16f);
            W.sample_state(rp, rng, b, cl2b, 6, 4, 0.44f, 0.87f, 0.16f);
            pos_raw.push_back(cos_d(a, b));
            raw_pos_cos_v.push_back(pos_raw.back());

            bil.phi(a, fa); bil.phi(b, fb); pos_bil.push_back(cos_vec(fa, fb));
            shm.phi(a, fa); shm.phi(b, fb); pos_shm.push_back(cos_vec(fa, fb));
            fa.resize(3); fb.resize(3);
            for (int k = 0; k < 3; ++k) { fa[k] = dot_d(c08_u[k], a); fb[k] = dot_d(c08_u[k], b); }
            pos_c08.push_back(cos_vec(fa, fb));
            apply_mat(W_rdg, a, da); apply_mat(W_rdg, b, db); pos_rdg.push_back(cos_d(da, db));
            mlp.predict(a, da); mlp.predict(b, db); pos_mlp.push_back(cos_d(da, db));
            predict_knn_delta(X_tr, D_tr, N_TR, a, 5, da);
            predict_knn_delta(X_tr, D_tr, N_TR, b, 5, db);
            pos_knn.push_back(cos_d(da, db));
        }
        auto push_fs = [&](MethodMetrics& M, const std::vector<float>& p, const std::vector<float>& n) {
            M.func_auroc.push_back(compute_auroc(p, n));
            M.func_margin.push_back(mean_v(p) - mean_v(n));
        };
        push_fs(M_bil, pos_bil, neg_bil);
        push_fs(M_c08, pos_c08, neg_c08);
        push_fs(M_shm, pos_shm, neg_shm);
        push_fs(M_nos, pos_raw, neg_raw);
        push_fs(M_rdg, pos_rdg, neg_rdg);
        push_fs(M_mlp, pos_mlp, neg_mlp);
        push_fs(M_knn, pos_knn, neg_knn);

        // --- Test 2: Unobserved 2-Hop & 3-Hop Causal Reachability ---
        int h2_bil = 0, h3_bil = 0, h2_c08 = 0, h3_c08 = 0, h2_shm = 0, h3_shm = 0;
        int h2_nos = 0, h3_nos = 0, h2_rdg = 0, h3_rdg = 0, h2_mlp = 0, h3_mlp = 0, h2_knn = 0, h3_knn = 0;
        float dc2_bil = 0, dc3_bil = 0, dc2_c08 = 0, dc3_c08 = 0, dc2_shm = 0, dc3_shm = 0;
        float dc2_nos = 0, dc3_nos = 0, dc2_rdg = 0, dc3_rdg = 0, dc2_mlp = 0, dc3_mlp = 0, dc2_knn = 0, dc3_knn = 0;

        auto step_iter = [&](const float* x_in, float* x_out, int mode) {
            float dlt[D] = {};
            if (mode == 0) { // C08 additive: apply strongest mean shift direction (no domain gating)
                int best = 0; float bc = -1e9f;
                for (int k = 0; k < 3; ++k) {
                    float c = cos_d(x_in, c08_mean[k]);
                    if (c > bc) { bc = c; best = k; }
                }
                std::memcpy(dlt, c08_mean[best], sizeof(float) * D);
            } else if (mode == 1) { // Ridge
                apply_mat(W_rdg, x_in, dlt);
            } else if (mode == 2) { // MLP
                mlp.predict(x_in, dlt);
            } else if (mode == 3) { // kNN
                predict_knn_delta(X_tr, D_tr, N_TR, x_in, 5, dlt);
            }
            for (int d = 0; d < D; ++d) x_out[d] = x_in[d] + dlt[d];
            normalize_d(x_out);
        };

        std::vector<float> hop_x0(N_HOP_EVAL * D), hop_x1(N_HOP_EVAL * D), hop_x2(N_HOP_EVAL * D), hop_x3(N_HOP_EVAL * D);
        std::vector<float> hop_decoy(N_HOP_EVAL * D);
        for (int i = 0; i < N_HOP_EVAL; ++i) {
            float* x0 = &hop_x0[i * D];
            float* x1 = &hop_x1[i * D];
            float* x2 = &hop_x2[i * D];
            float* x3 = &hop_x3[i * D];
            float* dec = &hop_decoy[i * D];
            W.sample_state(0, rng, x0);
            W.apply_true_op(0, x0, x1, rng, 0.0f);
            W.apply_true_op(1, x1, x2, rng, 0.0f);
            W.apply_true_op(2, x2, x3, rng, 0.0f);
            // Wrong-order decoy: apply T3 directly to x0
            for (int d = 0; d < D; ++d) dec[d] = x0[d] + 0.50f * W.u_true[2][d];
            normalize_d(dec);

            float t2[D], t3[D];
            for (int d = 0; d < D; ++d) { t2[d] = x2[d] - x0[d]; t3[d] = x3[d] - x0[d]; }

            auto eval_pred23 = [&](const float* p2, const float* p3, int& a2, int& a3, float& d2, float& d3) {
                a2 += eval_retrieval_4way(p2, x2, x0, x1, dec);
                a3 += eval_retrieval_4way(p3, x3, x0, x1, x2);
                float pd2[D], pd3[D];
                for (int d = 0; d < D; ++d) { pd2[d] = p2[d] - x0[d]; pd3[d] = p3[d] - x0[d]; }
                d2 += cos_d(pd2, t2);
                d3 += cos_d(pd3, t3);
            };

            float p1[D], p2[D], p3[D];
            bil.predict_hop2(x0, p2); bil.predict_hop3(x0, p3);
            eval_pred23(p2, p3, h2_bil, h3_bil, dc2_bil, dc3_bil);

            shm.predict_hop2(x0, p2); shm.predict_hop3(x0, p3);
            eval_pred23(p2, p3, h2_shm, h3_shm, dc2_shm, dc3_shm);

            // NO_SILENCE = persistence x_0
            eval_pred23(x0, x0, h2_nos, h3_nos, dc2_nos, dc3_nos);

            step_iter(x0, p1, 0); step_iter(p1, p2, 0); step_iter(p2, p3, 0);
            eval_pred23(p2, p3, h2_c08, h3_c08, dc2_c08, dc3_c08);

            step_iter(x0, p1, 1); step_iter(p1, p2, 1); step_iter(p2, p3, 1);
            eval_pred23(p2, p3, h2_rdg, h3_rdg, dc2_rdg, dc3_rdg);

            step_iter(x0, p1, 2); step_iter(p1, p2, 2); step_iter(p2, p3, 2);
            eval_pred23(p2, p3, h2_mlp, h3_mlp, dc2_mlp, dc3_mlp);

            step_iter(x0, p1, 3); step_iter(p1, p2, 3); step_iter(p2, p3, 3);
            eval_pred23(p2, p3, h2_knn, h3_knn, dc2_knn, dc3_knn);
        }
        auto push_hop = [&](MethodMetrics& M, int h2, int h3, float c2, float c3) {
            M.hop2_acc.push_back(float(h2) / N_HOP_EVAL);
            M.hop3_acc.push_back(float(h3) / N_HOP_EVAL);
            M.hop2_dcos.push_back(c2 / N_HOP_EVAL);
            M.hop3_dcos.push_back(c3 / N_HOP_EVAL);
        };
        push_hop(M_bil, h2_bil, h3_bil, dc2_bil, dc3_bil);
        push_hop(M_c08, h2_c08, h3_c08, dc2_c08, dc3_c08);
        push_hop(M_shm, h2_shm, h3_shm, dc2_shm, dc3_shm);
        push_hop(M_nos, h2_nos, h3_nos, dc2_nos, dc3_nos);
        push_hop(M_rdg, h2_rdg, h3_rdg, dc2_rdg, dc3_rdg);
        push_hop(M_mlp, h2_mlp, h3_mlp, dc2_mlp, dc3_mlp);
        push_hop(M_knn, h2_knn, h3_knn, dc2_knn, dc3_knn);

        // --- Test 3: Surgical Causal Ablation (zero T1 / operator 0 in BILINEAR & SHAM) ---
        auto eval_t3_dcos = [&](const OpModel& om) -> float {
            float sum = 0.0f;
            for (int i = 0; i < N_T3_EVAL; ++i) {
                float x0[D], x1[D], p1[D], dt[D], dp[D];
                W.sample_state(2, rng, x0);
                W.apply_true_op(2, x0, x1, rng, 0.0f);
                int m = om.select_best_op(x0);
                om.apply_op(m, x0, p1);
                for (int d = 0; d < D; ++d) { dt[d] = x1[d] - x0[d]; dp[d] = p1[d] - x0[d]; }
                sum += cos_d(dp, dt);
            }
            return sum / N_T3_EVAL;
        };
        auto eval_ablation = [&](const OpModel& om, int target_idx, MethodMetrics& M) {
            float before_h2 = M.hop2_acc.back();
            float before_t3 = eval_t3_dcos(om);
            OpModel ab = om;
            if (target_idx >= 0 && target_idx < ab.n_ops) {
                ab.gain[target_idx] = 0.0f;
                for (int n = 0; n < ab.n_ops; ++n) ab.J[target_idx][n] = 0.0f;
                ab.chain_2_next[target_idx] = -1;
            }
            int after_h2_cnt = 0;
            for (int i = 0; i < N_HOP_EVAL; ++i) {
                float p2[D];
                ab.predict_hop2(&hop_x0[i * D], p2);
                after_h2_cnt += eval_retrieval_4way(p2, &hop_x2[i * D], &hop_x0[i * D],
                                                    &hop_x1[i * D], &hop_decoy[i * D]);
            }
            float after_h2 = float(after_h2_cnt) / N_HOP_EVAL;
            float after_t3 = eval_t3_dcos(ab);
            M.ablate_drop.push_back(before_h2 - after_h2);
            M.ablate_t3_keep.push_back(before_t3 > 1e-4f ? (after_t3 / before_t3) : 0.0f);
        };
        eval_ablation(bil, map_true[0], M_bil);
        eval_ablation(shm, 0, M_shm);
        M_c08.ablate_drop.push_back(0.0f); M_c08.ablate_t3_keep.push_back(1.0f);
        M_nos.ablate_drop.push_back(0.0f); M_nos.ablate_t3_keep.push_back(1.0f);
        M_rdg.ablate_drop.push_back(0.0f); M_rdg.ablate_t3_keep.push_back(1.0f);
        M_mlp.ablate_drop.push_back(0.0f); M_mlp.ablate_t3_keep.push_back(1.0f);
        M_knn.ablate_drop.push_back(0.0f); M_knn.ablate_t3_keep.push_back(1.0f);

        // --- Test 4: Unfamiliar World B 5-Shot Transfer ---
        std::vector<float> Xb(N_WORLDB_SHOT * D), Db(N_WORLDB_SHOT * D);
        for (int i = 0; i < N_WORLDB_SHOT; ++i) {
            float x0[D], x1[D], del[D];
            W.sample_worldb_state(rng, x0);
            W.apply_worldb(x0, x1, rng, 0.01f);
            for (int d = 0; d < D; ++d) del[d] = x1[d] - x0[d];
            project_orth(del, x0, &Db[i * D]);
            std::memcpy(&Xb[i * D], x0, sizeof(float) * D);
        }
        std::vector<float> w_bil, w_shm, W_rdg_b;
        bil.fit_worldb_phi(Xb, Db, N_WORLDB_SHOT, w_bil);
        shm.fit_worldb_phi(Xb, Db, N_WORLDB_SHOT, w_shm);
        fit_ridge_matrix(Xb, Db, N_WORLDB_SHOT, 1.0, W_rdg_b);

        // C08 additive 5-shot: fit weights on the 3 constant shift vectors u_k (no v_k gating)
        float w_c08[3] = {0.0f, 0.0f, 0.0f};
        {
            std::vector<double> G(9, 0.0), b(3, 0.0), sol;
            for (int i = 0; i < N_WORLDB_SHOT; ++i) {
                for (int m = 0; m < 3; ++m) {
                    b[m] += dot_d(c08_u[m], &Db[i * D]);
                    for (int n = 0; n < 3; ++n) G[m * 3 + n] += dot_d(c08_u[m], c08_u[n]);
                }
            }
            for (int m = 0; m < 3; ++m) G[m * 3 + m] += 1e-2;
            if (solve_linear_system(3, G, b, sol)) for (int m = 0; m < 3; ++m) w_c08[m] = float(sol[m]);
        }

        // MLP fine-tuned 10 steps on the 5 World B transitions
        MLP mlp_b = mlp;
        mlp_b.train_online(Xb, Db, N_WORLDB_SHOT, 10, 0.03f, 1e-4f, rng);

        float wb_bil = 0, wb_c08 = 0, wb_shm = 0, wb_nos = 0, wb_rdg = 0, wb_mlp = 0, wb_knn = 0;
        for (int i = 0; i < N_WORLDB_EVAL; ++i) {
            float x0[D], x1[D], del[D], dt[D], dp[D];
            W.sample_worldb_state(rng, x0);
            W.apply_worldb(x0, x1, rng, 0.0f);
            for (int d = 0; d < D; ++d) del[d] = x1[d] - x0[d];
            project_orth(del, x0, dt);

            bil.predict_worldb_delta(w_bil, x0, dp); wb_bil += cos_d(dp, dt);
            shm.predict_worldb_delta(w_shm, x0, dp); wb_shm += cos_d(dp, dt);
            std::memset(dp, 0, sizeof(float) * D);
            for (int m = 0; m < 3; ++m) for (int d = 0; d < D; ++d) dp[d] += w_c08[m] * c08_u[m][d];
            wb_c08 += cos_d(dp, dt);
            apply_mat(W_rdg_b, x0, dp); wb_rdg += cos_d(dp, dt);
            mlp_b.predict(x0, dp); wb_mlp += cos_d(dp, dt);
            predict_knn_delta(Xb, Db, N_WORLDB_SHOT, x0, 3, dp); wb_knn += cos_d(dp, dt);
            wb_nos += 0.0f;
        }
        M_bil.worldb_5shot_cos.push_back(wb_bil / N_WORLDB_EVAL);
        M_c08.worldb_5shot_cos.push_back(wb_c08 / N_WORLDB_EVAL);
        M_shm.worldb_5shot_cos.push_back(wb_shm / N_WORLDB_EVAL);
        M_nos.worldb_5shot_cos.push_back(wb_nos / N_WORLDB_EVAL);
        M_rdg.worldb_5shot_cos.push_back(wb_rdg / N_WORLDB_EVAL);
        M_mlp.worldb_5shot_cos.push_back(wb_mlp / N_WORLDB_EVAL);
        M_knn.worldb_5shot_cos.push_back(wb_knn / N_WORLDB_EVAL);

        // --- Test 5: Isotropic Null World Control ---
        M_bil.null_ops.push_back(float(m_null));
        M_bil.null_quiet.push_back(m_null == 0 ? 1.0f : 0.0f);
        for (MethodMetrics* mp : {&M_c08, &M_shm, &M_nos, &M_rdg, &M_mlp, &M_knn}) {
            mp->null_ops.push_back(0.0f);
            mp->null_quiet.push_back(1.0f);
        }
    }

    auto t_wall1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t_wall1 - t_wall0).count();

    std::vector<MethodMetrics*> all = {&M_bil, &M_c08, &M_shm, &M_nos, &M_rdg, &M_mlp, &M_knn};

    // Diagnostics summary
    std::printf("--- Signal & Geometry Diagnostics (mean ± std across %d seeds) ---\n", N_SEEDS);
    std::printf("Raw hard-neg cos (diff role, same clutter): %.4f ± %.4f\n", mean_v(raw_neg_cos_v), std_v(raw_neg_cos_v));
    std::printf("Raw hard-pos cos (same role, orth clutter): %.4f ± %.4f\n", mean_v(raw_pos_cos_v), std_v(raw_pos_cos_v));
    std::printf("SVD sigma_0..3: %.4f, %.4f, %.4f, %.4f (MP thr=%.4f)\n",
                mean_v(sig0_v), mean_v(sig1_v), mean_v(sig2_v), mean_v(sig3_v), mean_v(mp_thr_v));
    std::printf("Null sigma_0:   %.4f ± %.4f (MP thr=%.4f)\n",
                mean_v(null_sig0_v), std_v(null_sig0_v), mean_v(null_mp_v));
    std::printf("Extracted ops:  %.2f ± %.2f | |J_12|=%.3f | |J_23|=%.3f\n",
                mean_v(bil_m_ops_v), std_v(bil_m_ops_v), mean_v(j12_align_v), mean_v(j23_align_v));
    std::printf("GPU kernel time (batched Cov + Jacobi SVD x3): %.2f ms | Total wall: %.2f s\n\n", gpu_ms, wall_s);

    std::printf("%-18s | %-11s | %-9s | %-9s | %-9s | %-9s | %-9s | %-9s | %-9s\n",
                "Method", "FuncAUROC", "FuncMarg", "Hop2Acc", "Hop3Acc", "AblDrop", "T3Keep", "WB_5shot", "NullQuiet");
    std::printf("-------------------+-------------+-----------+-----------+-----------+-----------+-----------+-----------+----------\n");
    for (auto* m : all) {
        std::printf("%-18s | %.3f±%.3f | %+.3f     | %.3f±%.2f | %.3f±%.2f | %.3f±%.2f | %.3f±%.2f | %+.3f±%.2f | %.3f\n",
                    m->name.c_str(),
                    mean_v(m->func_auroc), std_v(m->func_auroc),
                    mean_v(m->func_margin),
                    mean_v(m->hop2_acc), std_v(m->hop2_acc),
                    mean_v(m->hop3_acc), std_v(m->hop3_acc),
                    mean_v(m->ablate_drop), std_v(m->ablate_drop),
                    mean_v(m->ablate_t3_keep), std_v(m->ablate_t3_keep),
                    mean_v(m->worldb_5shot_cos), std_v(m->worldb_5shot_cos),
                    mean_v(m->null_quiet));
    }
    std::printf("\n");

    // Save compact JSON summary
    std::filesystem::create_directories("docs/campaign09_evidence");
    const std::string out_path = "docs/campaign09_evidence/wave1a_bilinear_commutator.json";
    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(5);
    jf << "{\n";
    jf << "  \"experiment\": \"c09_wave1a_bilinear_commutator\",\n";
    jf << "  \"device\": \"" << prop.name << "\",\n";
    jf << "  \"arch\": \"sm_" << prop.major << prop.minor << "\",\n";
    jf << "  \"config\": {\n";
    jf << "    \"D\": " << D << ", \"n_seeds\": " << N_SEEDS << ", \"n_tr\": " << N_TR
       << ", \"tau_j\": " << TAU_J << ", \"mp_safety\": " << MP_SAFETY
       << ", \"n_hop_eval\": " << N_HOP_EVAL << ", \"n_worldb_shot\": " << N_WORLDB_SHOT << "\n";
    jf << "  },\n";
    jf << "  \"timing\": { \"gpu_kernel_ms\": " << gpu_ms << ", \"wall_seconds\": " << wall_s << " },\n";
    jf << "  \"diagnostics\": {\n";
    jf << "    \"raw_hard_neg_cos_mean\": " << mean_v(raw_neg_cos_v) << ",\n";
    jf << "    \"raw_hard_pos_cos_mean\": " << mean_v(raw_pos_cos_v) << ",\n";
    jf << "    \"svd_sigma_mean\": [" << mean_v(sig0_v) << ", " << mean_v(sig1_v) << ", " << mean_v(sig2_v) << ", " << mean_v(sig3_v) << "],\n";
    jf << "    \"mp_threshold_mean\": " << mean_v(mp_thr_v) << ",\n";
    jf << "    \"null_sigma0_mean\": " << mean_v(null_sig0_v) << ",\n";
    jf << "    \"null_mp_threshold_mean\": " << mean_v(null_mp_v) << ",\n";
    jf << "    \"extracted_ops_mean\": " << mean_v(bil_m_ops_v) << ",\n";
    jf << "    \"abs_J12_mean\": " << mean_v(j12_align_v) << ",\n";
    jf << "    \"abs_J23_mean\": " << mean_v(j23_align_v) << "\n";
    jf << "  },\n";
    jf << "  \"methods\": {\n";
    for (size_t i = 0; i < all.size(); ++i) {
        auto* m = all[i];
        jf << "    \"" << m->name << "\": {\n";
        jf << "      \"func_auroc_mean\": " << mean_v(m->func_auroc) << ", \"func_auroc_std\": " << std_v(m->func_auroc) << ",\n";
        jf << "      \"func_margin_mean\": " << mean_v(m->func_margin) << ", \"func_margin_std\": " << std_v(m->func_margin) << ",\n";
        jf << "      \"hop2_acc_mean\": " << mean_v(m->hop2_acc) << ", \"hop2_acc_std\": " << std_v(m->hop2_acc) << ",\n";
        jf << "      \"hop3_acc_mean\": " << mean_v(m->hop3_acc) << ", \"hop3_acc_std\": " << std_v(m->hop3_acc) << ",\n";
        jf << "      \"hop2_dcos_mean\": " << mean_v(m->hop2_dcos) << ", \"hop3_dcos_mean\": " << mean_v(m->hop3_dcos) << ",\n";
        jf << "      \"ablate_t1_drop_mean\": " << mean_v(m->ablate_drop) << ", \"ablate_t1_drop_std\": " << std_v(m->ablate_drop) << ",\n";
        jf << "      \"ablate_t3_keep_mean\": " << mean_v(m->ablate_t3_keep) << ", \"ablate_t3_keep_std\": " << std_v(m->ablate_t3_keep) << ",\n";
        jf << "      \"worldb_5shot_cos_mean\": " << mean_v(m->worldb_5shot_cos) << ", \"worldb_5shot_cos_std\": " << std_v(m->worldb_5shot_cos) << ",\n";
        jf << "      \"null_ops_mean\": " << mean_v(m->null_ops) << ", \"null_quiet_mean\": " << mean_v(m->null_quiet) << "\n";
        jf << "    }" << (i + 1 < all.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    jf.close();
    std::printf("Saved evidence JSON to %s\n", out_path.c_str());

    // Cleanup GPU memory
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_C); cudaFree(d_S);
    cudaFree(d_sig); cudaFree(d_U); cudaFree(d_V); cudaFree(d_rx); cudaFree(d_ry);
    cudaFree(d_Xn); cudaFree(d_Yn); cudaFree(d_Cn);
    cudaFree(d_sign); cudaFree(d_Un); cudaFree(d_Vn); cudaFree(d_rxn); cudaFree(d_ryn);
    cudaFree(d_sig_s); cudaFree(d_Us); cudaFree(d_Vs);
    return 0;
}
