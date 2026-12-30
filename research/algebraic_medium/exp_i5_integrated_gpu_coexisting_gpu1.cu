// Foundational V5 Research — Exp I5: Integrated End-to-End GPU-Native Coexisting Prototype
// Target: gpu1 (RTX 5060 Ti, sm_120) via rlease acquire gpu1
//
// Integrates into ONE coherent GPU-native physics (K=16,384, D=64, r=8, deg=8):
//   1. Matrix-free SLR representation: U_k x = s_k x + L_k (R_k^T x)
//   2. Nonzero commutative-square pathway tension E = G(A X) - B(F X) + anchor Gram-isometry non-degeneracy
//   3. Continuous non-frozen stiffness kappa_k(t) in [0, 0.92]
//   4. GPU-native residual event queue (A11v2): purely local neighbor waking, ZERO global sweeps,
//      bit-exact inactive preservation (inact_err == 0.0), natural rest at active == 0
//   5. Mid-trajectory crash-safe checkpoint & cold-restart bit-exact equivalence (G3)
//   6. Strictly passive read-only observatory telemetry
//
// Compile:
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_120 -std=c++17 \
//     research/algebraic_medium/exp_i5_integrated_gpu_coexisting_gpu1.cu \
//     -o /tmp/exp_i5_gpu1

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>
#include <fstream>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

constexpr int K_UNITS = 16384;
constexpr int D_DIM   = 64;
constexpr int R_RANK  = 8;
constexpr int M_ANCH  = 4;
constexpr int DEG     = 8;

struct DeviceState {
    float* s;           // [K]
    float* s_next;      // [K] double-buffered for bit-exact deterministic Jacobi active updates
    float* L;           // [K * D * R]
    float* L_next;      // [K * D * R]
    float* R;           // [K * D * R]
    float* R_next;      // [K * D * R]
    float* kappa;       // [K] continuous stiffness [0, 0.92]
    float* rel_tens;    // [K] latest relative pathway tension
    float* e_rat;       // [K] latest anchor energy ratio (non-degeneracy)
    float* anchors;     // [K * M * D]
    int*   adj;         // [K * DEG] sparse local neighborhood
    int*   sq_A;        // [K] local source operator index
    int*   sq_B;        // [K] local target operator index
    int*   sq_F;        // [K] local parallel/companion index
    int*   active_in;   // [K]
    int*   active_out;  // [K]
    int*   queued_flag; // [K] dedup flag for next_queue
    int*   out_count;   // [1]
};

static size_t state_vram_bytes() {
    size_t b = 0;
    b += (size_t)K_UNITS * sizeof(float) * 2;                  // s, s_next
    b += (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float) * 4; // L, L_next, R, R_next
    b += (size_t)K_UNITS * sizeof(float) * 3;                  // kappa, rel_tens, e_rat
    b += (size_t)K_UNITS * M_ANCH * D_DIM * sizeof(float);     // anchors
    b += (size_t)K_UNITS * DEG * sizeof(int);                  // adj
    b += (size_t)K_UNITS * sizeof(int) * 6;                    // sq_A,B,F, active_in/out, queued_flag
    b += sizeof(int);
    return b;
}

static void alloc_state(DeviceState& st) {
    CUDA_CHECK(cudaMalloc(&st.s,          (size_t)K_UNITS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.s_next,     (size_t)K_UNITS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.L,          (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.L_next,     (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.R,          (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.R_next,     (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.kappa,      (size_t)K_UNITS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.rel_tens,   (size_t)K_UNITS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.e_rat,      (size_t)K_UNITS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.anchors,    (size_t)K_UNITS * M_ANCH * D_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.adj,        (size_t)K_UNITS * DEG * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&st.sq_A,       (size_t)K_UNITS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&st.sq_B,       (size_t)K_UNITS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&st.sq_F,       (size_t)K_UNITS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&st.active_in,  (size_t)K_UNITS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&st.active_out, (size_t)K_UNITS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&st.queued_flag,(size_t)K_UNITS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&st.out_count,  sizeof(int)));
}

static void free_state(DeviceState& st) {
    cudaFree(st.s); cudaFree(st.s_next); cudaFree(st.L); cudaFree(st.L_next); cudaFree(st.R); cudaFree(st.R_next);
    cudaFree(st.kappa); cudaFree(st.rel_tens); cudaFree(st.e_rat);
    cudaFree(st.anchors); cudaFree(st.adj);
    cudaFree(st.sq_A); cudaFree(st.sq_B); cudaFree(st.sq_F);
    cudaFree(st.active_in); cudaFree(st.active_out); cudaFree(st.queued_flag);
    cudaFree(st.out_count);
}

// Matrix-free SLR forward action: y = s*x + L*(R^T * x)
__device__ __forceinline__ void slr_apply_block(
    int tid, float s_val, const float* L_u, const float* R_u,
    const float* x_sh, float* y_sh, float* proj_sh
) {
    // 64 threads = D_DIM
    if (tid < R_RANK) {
        float acc = 0.0f;
        for (int d = 0; d < D_DIM; ++d) acc += R_u[d * R_RANK + tid] * x_sh[d];
        proj_sh[tid] = acc;
    }
    __syncthreads();
    float out = s_val * x_sh[tid];
    for (int r = 0; r < R_RANK; ++r) out += L_u[tid * R_RANK + r] * proj_sh[r];
    y_sh[tid] = out;
    __syncthreads();
}

// One block (64 threads = D_DIM) processes ONE active unit from active_in[blockIdx.x]
__global__ void pathway_event_step_kernel(
    int n_active,
    const int* __restrict__ active_in,
    const float* __restrict__ s_in,
    const float* __restrict__ L_in,
    const float* __restrict__ R_in,
    float* __restrict__ s_out,
    float* __restrict__ L_out,
    float* __restrict__ R_out,
    float* __restrict__ kappa_arr,
    float* __restrict__ rel_tens_arr,
    float* __restrict__ e_rat_arr,
    const float* __restrict__ anchors_arr,
    const int* __restrict__ adj_arr,
    const int* __restrict__ sq_A_arr,
    const int* __restrict__ sq_B_arr,
    const int* __restrict__ sq_F_arr,
    int* __restrict__ active_out,
    int* __restrict__ queued_flag,
    int* __restrict__ out_count,
    float lr_base,
    float lam_iso,
    float theta_act,
    float wake_delta_thr,
    int allow_neighbor_wake
) {
    int slot = blockIdx.x;
    if (slot >= n_active) return;
    int u = active_in[slot];
    int tid = threadIdx.x; // 0..63

    __shared__ float x_sh[D_DIM];
    __shared__ float ax_sh[D_DIM];
    __shared__ float uax_sh[D_DIM];
    __shared__ float fx_sh[D_DIM];
    __shared__ float bfx_sh[D_DIM];
    __shared__ float err_sh[D_DIM];
    __shared__ float proj_sh[R_RANK];
    __shared__ float r_uax_sh[R_RANK];
    __shared__ float lt_err_sh[R_RANK];
    __shared__ float red_sh[D_DIM];
    __shared__ float gL_sh[D_DIM * R_RANK];
    __shared__ float gR_sh[D_DIM * R_RANK];
    __shared__ float total_err2, total_ref2, total_out2, total_in2, grad_s_sh;

    int a_id = sq_A_arr[u];
    int b_id = sq_B_arr[u];
    int f_id = sq_F_arr[u];

    const float* Lu = L_in + (size_t)u * D_DIM * R_RANK;
    const float* Ru = R_in + (size_t)u * D_DIM * R_RANK;
    float su = s_in[u];

    const float* La = L_in + (size_t)a_id * D_DIM * R_RANK;
    const float* Ra = R_in + (size_t)a_id * D_DIM * R_RANK;
    float sa = s_in[a_id];

    const float* Lb = L_in + (size_t)b_id * D_DIM * R_RANK;
    const float* Rb = R_in + (size_t)b_id * D_DIM * R_RANK;
    float sb = s_in[b_id];

    const float* Lf = L_in + (size_t)f_id * D_DIM * R_RANK;
    const float* Rf = R_in + (size_t)f_id * D_DIM * R_RANK;
    float sf = s_in[f_id];

    for (int r = 0; r < R_RANK; ++r) {
        gL_sh[tid * R_RANK + r] = 0.0f;
        gR_sh[tid * R_RANK + r] = 0.0f;
    }
    if (tid == 0) {
        total_err2 = 0.0f; total_ref2 = 0.0f;
        total_out2 = 0.0f; total_in2  = 0.0f;
        grad_s_sh  = 0.0f;
    }
    __syncthreads();

    // Accumulate pathway tension gradient across M_ANCH grounded anchors:
    //   E = U(A x) - B(F x)
    // Plus anchor norm non-degeneracy: lam_iso * (||U(A x)||^2 - ||A x||^2) * U(A x)
    for (int m = 0; m < M_ANCH; ++m) {
        x_sh[tid] = anchors_arr[((size_t)u * M_ANCH + m) * D_DIM + tid];
        __syncthreads();

        // ax = A x
        slr_apply_block(tid, sa, La, Ra, x_sh, ax_sh, proj_sh);
        // uax = U(A x)
        slr_apply_block(tid, su, Lu, Ru, ax_sh, uax_sh, proj_sh);
        // fx = F x
        slr_apply_block(tid, sf, Lf, Rf, x_sh, fx_sh, proj_sh);
        // bfx = B(F x)
        slr_apply_block(tid, sb, Lb, Rb, fx_sh, bfx_sh, proj_sh);

        float e = uax_sh[tid] - bfx_sh[tid];
        err_sh[tid] = e;

        // Reductions for err2, ref2, out2, in2 (with __syncthreads after read to prevent WAR hazard across warps)
        red_sh[tid] = e * e; __syncthreads();
        for (int off = 32; off > 0; off >>= 1) { if (tid < off) red_sh[tid] += red_sh[tid + off]; __syncthreads(); }
        float e2 = red_sh[0]; __syncthreads();

        red_sh[tid] = bfx_sh[tid] * bfx_sh[tid]; __syncthreads();
        for (int off = 32; off > 0; off >>= 1) { if (tid < off) red_sh[tid] += red_sh[tid + off]; __syncthreads(); }
        float r2 = red_sh[0]; __syncthreads();

        red_sh[tid] = uax_sh[tid] * uax_sh[tid]; __syncthreads();
        for (int off = 32; off > 0; off >>= 1) { if (tid < off) red_sh[tid] += red_sh[tid + off]; __syncthreads(); }
        float o2 = red_sh[0]; __syncthreads();

        red_sh[tid] = ax_sh[tid] * ax_sh[tid]; __syncthreads();
        for (int off = 32; off > 0; off >>= 1) { if (tid < off) red_sh[tid] += red_sh[tid + off]; __syncthreads(); }
        float i2 = red_sh[0]; __syncthreads();

        if (tid == 0) {
            total_err2 += e2; total_ref2 += r2;
            total_out2 += o2; total_in2  += i2;
        }
        __syncthreads();

        // Effective output gradient dL/d(uax) = e + lam_iso * (o2 - i2) / (i2 + 1e-4f) * uax
        float iso_coeff = lam_iso * (o2 - i2) / (i2 + 1e-4f);
        float dy = e + iso_coeff * uax_sh[tid];
        err_sh[tid] = dy;
        __syncthreads();

        // r_uax = R^T * ax, lt_err = L^T * dy
        if (tid < R_RANK) {
            float a1 = 0.0f, a2 = 0.0f;
            for (int d = 0; d < D_DIM; ++d) {
                a1 += Ru[d * R_RANK + tid] * ax_sh[d];
                a2 += Lu[d * R_RANK + tid] * err_sh[d];
            }
            r_uax_sh[tid] = a1;
            lt_err_sh[tid] = a2;
        }
        __syncthreads();

        // gL += dy * (R^T ax)^T, gR += ax * (L^T dy)^T
        for (int r = 0; r < R_RANK; ++r) {
            gL_sh[tid * R_RANK + r] += dy * r_uax_sh[r];
            gR_sh[tid * R_RANK + r] += ax_sh[tid] * lt_err_sh[r];
        }

        // g_s += dy . ax
        red_sh[tid] = dy * ax_sh[tid]; __syncthreads();
        for (int off = 32; off > 0; off >>= 1) { if (tid < off) red_sh[tid] += red_sh[tid + off]; __syncthreads(); }
        if (tid == 0) grad_s_sh += red_sh[0];
        __syncthreads();
    }

    float invM = 1.0f / (float)M_ANCH;
    float rt = sqrtf(total_err2 / (total_ref2 + 1e-6f));
    float er = total_out2 / (total_in2 + 1e-6f);

    float kap = kappa_arr[u];
    float lr_eff = lr_base * (1.0f - 0.85f * kap);

    // Gradient clipping for numerical rock-solidity
    float gn2 = 0.0f;
    for (int r = 0; r < R_RANK; ++r) {
        float gl = gL_sh[tid * R_RANK + r] * invM;
        float gr = gR_sh[tid * R_RANK + r] * invM;
        gn2 += gl * gl + gr * gr;
    }
    red_sh[tid] = gn2; __syncthreads();
    for (int off = 32; off > 0; off >>= 1) { if (tid < off) red_sh[tid] += red_sh[tid + off]; __syncthreads(); }
    float gnorm = sqrtf(red_sh[0] + (grad_s_sh * invM) * (grad_s_sh * invM) + 1e-12f); __syncthreads();
    float scale = (gnorm > 2.0f) ? (2.0f / gnorm) : 1.0f;

    float d2_local = 0.0f;
    float* Lu_w = L_out + (size_t)u * D_DIM * R_RANK;
    float* Ru_w = R_out + (size_t)u * D_DIM * R_RANK;

    if (rt > theta_act) {
        for (int r = 0; r < R_RANK; ++r) {
            float dL = -lr_eff * scale * (gL_sh[tid * R_RANK + r] * invM);
            float dR = -lr_eff * scale * (gR_sh[tid * R_RANK + r] * invM);
            Lu_w[tid * R_RANK + r] = Lu[tid * R_RANK + r] + dL;
            Ru_w[tid * R_RANK + r] = Ru[tid * R_RANK + r] + dR;
            d2_local += dL * dL + dR * dR;
        }
        if (tid == 0) {
            float ds = -lr_eff * 0.25f * scale * (grad_s_sh * invM);
            s_out[u] = fminf(1.5f, fmaxf(-1.5f, su + ds));
        }
    }

    red_sh[tid] = d2_local; __syncthreads();
    for (int off = 32; off > 0; off >>= 1) { if (tid < off) red_sh[tid] += red_sh[tid + off]; __syncthreads(); }

    if (tid == 0) {
        float dnorm = sqrtf(red_sh[0]);
        rel_tens_arr[u] = rt;
        e_rat_arr[u]    = er;
        // Continuous stiffness evolution: rises smoothly when tension is low & non-degenerate
        if (rt < theta_act * 1.5f && fabsf(er - 1.0f) < 0.25f) {
            kap = fminf(0.92f, kap + 0.06f);
        } else {
            kap = fmaxf(0.0f, kap - 0.02f);
        }
        kappa_arr[u] = kap;

        // Re-enqueue self if still above tension threshold
        if (rt > theta_act) {
            if (atomicCAS(&queued_flag[u], 0, 1) == 0) {
                int pos = atomicAdd(out_count, 1);
                active_out[pos] = u;
            }
        }
        // Wake local neighbors ONLY if this unit made a meaningful structural shift
        if (allow_neighbor_wake && dnorm > wake_delta_thr) {
            for (int e = 0; e < DEG; ++e) {
                int nb = adj_arr[u * DEG + e];
                if (nb >= 0 && nb < K_UNITS) {
                    if (atomicCAS(&queued_flag[nb], 0, 1) == 0) {
                        int pos = atomicAdd(out_count, 1);
                        active_out[pos] = nb;
                    }
                }
            }
        }
    }
}

__global__ void commit_active_kernel(
    int n_active, const int* active_in,
    const float* s_next, const float* L_next, const float* R_next,
    float* s, float* L, float* R
) {
    int slot = blockIdx.x;
    if (slot >= n_active) return;
    int u = active_in[slot];
    int tid = threadIdx.x;
    if (tid == 0) s[u] = s_next[u];
    size_t base = (size_t)u * D_DIM * R_RANK;
    for (int r = 0; r < R_RANK; ++r) {
        L[base + tid * R_RANK + r] = L_next[base + tid * R_RANK + r];
        R[base + tid * R_RANK + r] = R_next[base + tid * R_RANK + r];
    }
}

__global__ void clear_flags_kernel(int n_active, const int* active_out, int* queued_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_active) {
        queued_flag[active_out[i]] = 0;
    }
}

// Host helpers for checkpoint save/load
static void save_checkpoint(const char* path, const DeviceState& st, int n_active) {
    std::ofstream f(path, std::ios::binary);
    f.write((char*)&n_active, sizeof(int));
    auto dump_f = [&](const float* dptr, size_t n) {
        std::vector<float> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), dptr, n * sizeof(float), cudaMemcpyDeviceToHost));
        f.write((char*)h.data(), n * sizeof(float));
    };
    auto dump_i = [&](const int* dptr, size_t n) {
        std::vector<int> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), dptr, n * sizeof(int), cudaMemcpyDeviceToHost));
        f.write((char*)h.data(), n * sizeof(int));
    };
    dump_f(st.s, K_UNITS);
    dump_f(st.L, (size_t)K_UNITS * D_DIM * R_RANK);
    dump_f(st.R, (size_t)K_UNITS * D_DIM * R_RANK);
    dump_f(st.kappa, K_UNITS);
    dump_f(st.rel_tens, K_UNITS);
    dump_f(st.e_rat, K_UNITS);
    dump_f(st.anchors, (size_t)K_UNITS * M_ANCH * D_DIM);
    dump_i(st.adj, (size_t)K_UNITS * DEG);
    dump_i(st.sq_A, K_UNITS);
    dump_i(st.sq_B, K_UNITS);
    dump_i(st.sq_F, K_UNITS);
    dump_i(st.active_in, n_active);
}

static int load_checkpoint(const char* path, DeviceState& st) {
    std::ifstream f(path, std::ios::binary);
    int n_active = 0;
    f.read((char*)&n_active, sizeof(int));
    auto load_f = [&](float* dptr, size_t n) {
        std::vector<float> h(n);
        f.read((char*)h.data(), n * sizeof(float));
        CUDA_CHECK(cudaMemcpy(dptr, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    };
    auto load_i = [&](int* dptr, size_t n) {
        std::vector<int> h(n);
        f.read((char*)h.data(), n * sizeof(int));
        CUDA_CHECK(cudaMemcpy(dptr, h.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    };
    load_f(st.s, K_UNITS);
    load_f(st.L, (size_t)K_UNITS * D_DIM * R_RANK);
    load_f(st.R, (size_t)K_UNITS * D_DIM * R_RANK);
    CUDA_CHECK(cudaMemcpy(st.s_next, st.s, K_UNITS * sizeof(float), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(st.L_next, st.L, (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(st.R_next, st.R, (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float), cudaMemcpyDeviceToDevice));
    load_f(st.kappa, K_UNITS);
    load_f(st.rel_tens, K_UNITS);
    load_f(st.e_rat, K_UNITS);
    load_f(st.anchors, (size_t)K_UNITS * M_ANCH * D_DIM);
    load_i(st.adj, (size_t)K_UNITS * DEG);
    load_i(st.sq_A, K_UNITS);
    load_i(st.sq_B, K_UNITS);
    load_i(st.sq_F, K_UNITS);
    load_i(st.active_in, n_active);
    CUDA_CHECK(cudaMemset(st.queued_flag, 0, (size_t)K_UNITS * sizeof(int)));
    return n_active;
}

static void init_world(DeviceState& st, bool structured_wave, std::vector<float>& L_init_host) {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_s(K_UNITS, 1.0f);
    std::vector<float> h_L((size_t)K_UNITS * D_DIM * R_RANK, 0.0f);
    std::vector<float> h_R((size_t)K_UNITS * D_DIM * R_RANK, 0.0f);
    std::vector<float> h_kap(K_UNITS, 0.0f);
    std::vector<float> h_rt(K_UNITS, 0.0f);
    std::vector<float> h_er(K_UNITS, 1.0f);
    std::vector<float> h_anch((size_t)K_UNITS * M_ANCH * D_DIM, 0.0f);
    std::vector<int>   h_adj((size_t)K_UNITS * DEG, 0);
    std::vector<int>   h_A(K_UNITS), h_B(K_UNITS), h_F(K_UNITS);

    // Construct a shared ground-truth low-rank orthogonal-ish perturbation for consistent background units
    std::vector<float> base_L(D_DIM * R_RANK), base_R(D_DIM * R_RANK);
    for (int i = 0; i < D_DIM * R_RANK; ++i) {
        base_L[i] = 0.06f * nd(rng);
        base_R[i] = 0.06f * nd(rng);
    }

    for (int u = 0; u < K_UNITS; ++u) {
        // Anchors normalized to unit norm
        for (int m = 0; m < M_ANCH; ++m) {
            float n2 = 0.0f;
            for (int d = 0; d < D_DIM; ++d) {
                float v = nd(rng);
                h_anch[((size_t)u * M_ANCH + m) * D_DIM + d] = v;
                n2 += v * v;
            }
            float inv = 1.0f / sqrtf(n2 + 1e-8f);
            for (int d = 0; d < D_DIM; ++d) h_anch[((size_t)u * M_ANCH + m) * D_DIM + d] *= inv;
        }

        // Local ring + small-world neighbors
        for (int e = 0; e < DEG; ++e) {
            if (e < 6) h_adj[u * DEG + e] = (u + (e - 3) + (e >= 3 ? 1 : 0) + K_UNITS) % K_UNITS;
            else       h_adj[u * DEG + e] = (u + (e == 6 ? 37 : -37) + K_UNITS) % K_UNITS;
        }

        // Default consistent square: A=B=base, F=u_base => U=I satisfies U(A x)=B(F x) with zero tension
        h_A[u] = (u + 1) % K_UNITS;
        h_B[u] = (u + 1) % K_UNITS;
        h_F[u] = u;
        for (int i = 0; i < D_DIM * R_RANK; ++i) {
            h_L[(size_t)u * D_DIM * R_RANK + i] = base_L[i];
            h_R[(size_t)u * D_DIM * R_RANK + i] = base_R[i];
        }
    }

    // In STRUCTURED_MULTIWAVE, perturb a localized patch of 512 units so they have genuine nonzero pathway tension
    // against their target squares (A != B with conjugate low-rank targets) while the remaining 15,872 units
    // remain completely inactive (testing bit-exact inactive preservation + local wave propagation!).
    if (structured_wave) {
        for (int u = 0; u < 512; ++u) {
            h_F[u] = (u + 1000) % K_UNITS; // consistent reference operator
            h_A[u] = (u + 2000) % K_UNITS;
            h_B[u] = (u + 3000) % K_UNITS;
            // Perturb L,R of u so U_u initially has high pathway tension (~0.8-1.2)
            for (int i = 0; i < D_DIM * R_RANK; ++i) {
                h_L[(size_t)u * D_DIM * R_RANK + i] += 0.14f * nd(rng);
                h_R[(size_t)u * D_DIM * R_RANK + i] += 0.14f * nd(rng);
            }
            h_rt[u] = 1.0f;
        }
    }

    L_init_host = h_L;

    CUDA_CHECK(cudaMemcpy(st.s, h_s.data(), K_UNITS * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.s_next, h_s.data(), K_UNITS * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.L, h_L.data(), (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.L_next, h_L.data(), (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.R, h_R.data(), (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.R_next, h_R.data(), (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.kappa, h_kap.data(), K_UNITS * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.rel_tens, h_rt.data(), K_UNITS * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.e_rat, h_er.data(), K_UNITS * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.anchors, h_anch.data(), (size_t)K_UNITS * M_ANCH * D_DIM * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.adj, h_adj.data(), (size_t)K_UNITS * DEG * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.sq_A, h_A.data(), K_UNITS * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.sq_B, h_B.data(), K_UNITS * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.sq_F, h_F.data(), K_UNITS * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(st.queued_flag, 0, K_UNITS * sizeof(int)));
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    double vram_mb = (double)state_vram_bytes() / (1024.0 * 1024.0);
    printf("=== Foundational V5 Research Exp I5: Integrated GPU-Native Coexisting Prototype ===\n");
    printf("Device: %s (sm_%d%d) | K=%d D=%d r=%d M=%d deg=%d | State VRAM=%.2f MB\n\n",
           prop.name, prop.major, prop.minor, K_UNITS, D_DIM, R_RANK, M_ANCH, DEG, vram_mb);

    DeviceState st;
    alloc_state(st);
    std::vector<float> L_init;

    // ---------------------------------------------------------
    // Condition 1: QUIET_EQUILIBRIUM_NULL
    // ---------------------------------------------------------
    init_world(st, false, L_init);
    std::vector<int> seed_q(256);
    for (int i = 0; i < 256; ++i) seed_q[i] = i;
    CUDA_CHECK(cudaMemcpy(st.active_in, seed_q.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));
    int n_act = 256;
    int zero = 0;
    CUDA_CHECK(cudaMemcpy(st.out_count, &zero, sizeof(int), cudaMemcpyHostToDevice));
    pathway_event_step_kernel<<<n_act, D_DIM>>>(
        n_act, st.active_in, st.s, st.L, st.R, st.s_next, st.L_next, st.R_next,
        st.kappa, st.rel_tens, st.e_rat,
        st.anchors, st.adj, st.sq_A, st.sq_B, st.sq_F,
        st.active_out, st.queued_flag, st.out_count,
        0.12f, 0.25f, 0.05f, 0.02f, 1
    );
    CUDA_CHECK(cudaDeviceSynchronize());
    int null_next_act = 0;
    CUDA_CHECK(cudaMemcpy(&null_next_act, st.out_count, sizeof(int), cudaMemcpyDeviceToHost));
    printf("--- Condition 1: QUIET_EQUILIBRIUM_NULL ---\n");
    printf("  Seeded 256 consistent units -> next_active=%d (expected 0: viable quiet!)\n\n", null_next_act);

    // ---------------------------------------------------------
    // Condition 2: STRUCTURED_MULTIWAVE (Uninterrupted Reference)
    // ---------------------------------------------------------
    init_world(st, true, L_init);
    // Start with 128 units inside the 512-unit perturbed patch; let local neighbor waking discover the rest!
    int init_act = 128;
    std::vector<int> h_act(init_act);
    for (int i = 0; i < init_act; ++i) h_act[i] = i;
    CUDA_CHECK(cudaMemcpy(st.active_in, h_act.data(), init_act * sizeof(int), cudaMemcpyHostToDevice));

    const int MAX_ROUNDS = 420;
    const int CKPT_ROUND = 80;
    const char* ckpt_path = "/tmp/exp_i5_ckpt.bin";

    auto run_rounds = [&](int start_r, int end_r, int& cur_act, bool do_ckpt,
                          long long& total_unit_updates, int& peak_act, int& rounds_to_quiet,
                          double& init_tens, double& final_tens, double& final_erat, double& final_kap,
                          double& save_ms) {
        for (int r = start_r; r < end_r && cur_act > 0; ++r) {
            if (do_ckpt && r == CKPT_ROUND) {
                CUDA_CHECK(cudaDeviceSynchronize());
                auto t0 = std::chrono::steady_clock::now();
                save_checkpoint(ckpt_path, st, cur_act);
                auto t1 = std::chrono::steady_clock::now();
                save_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            int z = 0;
            CUDA_CHECK(cudaMemcpy(st.out_count, &z, sizeof(int), cudaMemcpyHostToDevice));
            pathway_event_step_kernel<<<cur_act, D_DIM>>>(
                cur_act, st.active_in, st.s, st.L, st.R, st.s_next, st.L_next, st.R_next,
                st.kappa, st.rel_tens, st.e_rat,
                st.anchors, st.adj, st.sq_A, st.sq_B, st.sq_F,
                st.active_out, st.queued_flag, st.out_count,
                0.24f, 0.25f, 0.05f, 0.015f, 1
            );
            // Commit ONLY active units (inactive units are NEVER written!)
            commit_active_kernel<<<cur_act, D_DIM>>>(
                cur_act, st.active_in, st.s_next, st.L_next, st.R_next, st.s, st.L, st.R
            );
            int next_act = 0;
            CUDA_CHECK(cudaMemcpy(&next_act, st.out_count, sizeof(int), cudaMemcpyDeviceToHost));
            if (next_act > 0) {
                int blks = (next_act + 255) / 256;
                clear_flags_kernel<<<blks, 256>>>(next_act, st.active_out, st.queued_flag);
            }
            std::swap(st.active_in, st.active_out);
            total_unit_updates += cur_act;
            if (cur_act > peak_act) peak_act = cur_act;
            if (r == 0) {
                std::vector<float> h_rt(512);
                CUDA_CHECK(cudaMemcpy(h_rt.data(), st.rel_tens, 512 * sizeof(float), cudaMemcpyDeviceToHost));
                double s0 = 0.0; for (int i = 0; i < 128; ++i) s0 += h_rt[i];
                init_tens = s0 / 128.0;
            }
            cur_act = next_act;
            if (cur_act == 0 && rounds_to_quiet < 0) rounds_to_quiet = r + 1;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_rt(512), h_er(512), h_kp(512);
        CUDA_CHECK(cudaMemcpy(h_rt.data(), st.rel_tens, 512 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_er.data(), st.e_rat, 512 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_kp.data(), st.kappa, 512 * sizeof(float), cudaMemcpyDeviceToHost));
        double st0 = 0, se0 = 0, sk0 = 0;
        for (int i = 0; i < 512; ++i) { st0 += h_rt[i]; se0 += h_er[i]; sk0 += h_kp[i]; }
        final_tens = st0 / 512.0; final_erat = se0 / 512.0; final_kap = sk0 / 512.0;
    };

    int cur_act = init_act, peak_act = 0, rounds_quiet = -1;
    long long total_updates = 0;
    double init_t = 0, fin_t = 0, fin_er = 0, fin_k = 0, save_ms = 0;
    auto t_start = std::chrono::steady_clock::now();
    run_rounds(0, MAX_ROUNDS, cur_act, true, total_updates, peak_act, rounds_quiet, init_t, fin_t, fin_er, fin_k, save_ms);
    auto t_end = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    // Save uninterrupted final L and check inactive preservation + finiteness
    std::vector<float> L_unint((size_t)K_UNITS * D_DIM * R_RANK);
    CUDA_CHECK(cudaMemcpy(L_unint.data(), st.L, L_unint.size() * sizeof(float), cudaMemcpyDeviceToHost));

    bool all_finite = true;
    for (float v : L_unint) if (!std::isfinite(v)) { all_finite = false; break; }

    // Units in [4096, 12288) are far outside the perturbed patch & 37-hop ring wake radius => must be BIT-EXACT untouched!
    double inact_max_err = 0.0;
    for (int u = 4096; u < 12288; ++u) {
        for (int i = 0; i < D_DIM * R_RANK; ++i) {
            double d = fabs((double)L_unint[(size_t)u * D_DIM * R_RANK + i] - (double)L_init[(size_t)u * D_DIM * R_RANK + i]);
            if (d > inact_max_err) inact_max_err = d;
        }
    }

    // ---------------------------------------------------------
    // Condition 3: Cold-Restart from Checkpoint at Round 60
    // ---------------------------------------------------------
    // Corrupt all GPU buffers first to prove genuine cold reload
    CUDA_CHECK(cudaMemset(st.L, 0x7f, (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float)));
    CUDA_CHECK(cudaMemset(st.R, 0x7f, (size_t)K_UNITS * D_DIM * R_RANK * sizeof(float)));
    auto tl0 = std::chrono::steady_clock::now();
    int loaded_act = load_checkpoint(ckpt_path, st);
    auto tl1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();

    long long r_upd = 0; int r_pk = 0, r_q = -1;
    double r_it = 0, r_ft = 0, r_fer = 0, r_fk = 0, r_sm = 0;
    run_rounds(CKPT_ROUND, MAX_ROUNDS, loaded_act, false, r_upd, r_pk, r_q, r_it, r_ft, r_fer, r_fk, r_sm);

    std::vector<float> L_reloaded((size_t)K_UNITS * D_DIM * R_RANK);
    CUDA_CHECK(cudaMemcpy(L_reloaded.data(), st.L, L_reloaded.size() * sizeof(float), cudaMemcpyDeviceToHost));

    long long ckpt_mismatches = 0;
    double ckpt_max_diff = 0.0;
    for (size_t i = 0; i < L_unint.size(); ++i) {
        double d = fabs((double)L_unint[i] - (double)L_reloaded[i]);
        if (d > 0.0) { ckpt_mismatches++; if (d > ckpt_max_diff) ckpt_max_diff = d; }
    }

    int effective_rounds = (rounds_quiet > 0) ? rounds_quiet : MAX_ROUNDS;
    double work_avoided = 100.0 * (1.0 - (double)total_updates / ((double)K_UNITS * effective_rounds));

    printf("--- Condition 2: STRUCTURED_MULTIWAVE (Native Local Event Propagation) ---\n");
    printf("  Active trajectory: %d -> peak=%d -> final=%d (quiet at round=%d/%d)\n",
           init_act, peak_act, cur_act, rounds_quiet, MAX_ROUNDS);
    printf("  Pathway tension:   %.4f -> %.4f | E_rat=%.4f | mean_kappa=%.3f\n",
           init_t, fin_t, fin_er, fin_k);
    printf("  Efficiency:        total_ms=%.2f ms (%.2f us/active-round) | work_avoided=%.2f%%\n",
           total_ms, (total_ms * 1000.0) / effective_rounds, work_avoided);
    printf("  Safety:            all_finite=%s | inact_max_err=%.1e\n\n",
           all_finite ? "true" : "false", inact_max_err);

    printf("--- Condition 3: Crash-Safe Checkpoint Cold-Restart (Round %d -> %d) ---\n", CKPT_ROUND, MAX_ROUNDS);
    printf("  save_ms=%.2f ms | load_ms=%.2f ms | mismatches=%lld / %zu | max_abs_diff=%.1e\n",
           save_ms, load_ms, ckpt_mismatches, L_unint.size(), ckpt_max_diff);

    // Write JSON summary
    FILE* jf = fopen("research/algebraic_medium/exp_i5_integrated_gpu_coexisting_gpu1.json", "w");
    if (jf) {
        fprintf(jf, "{\n");
        fprintf(jf, "  \"device\": \"%s\",\n", prop.name);
        fprintf(jf, "  \"K\": %d, \"D\": %d, \"r\": %d, \"M\": %d, \"deg\": %d,\n", K_UNITS, D_DIM, R_RANK, M_ANCH, DEG);
        fprintf(jf, "  \"vram_mb\": %.2f,\n", vram_mb);
        fprintf(jf, "  \"null_next_active\": %d,\n", null_next_act);
        fprintf(jf, "  \"init_active\": %d, \"peak_active\": %d, \"final_active\": %d, \"rounds_to_quiet\": %d,\n",
                init_act, peak_act, cur_act, rounds_quiet);
        fprintf(jf, "  \"init_rel_tens\": %.6f, \"final_rel_tens\": %.6f, \"final_e_rat\": %.6f, \"final_kappa\": %.6f,\n",
                init_t, fin_t, fin_er, fin_k);
        fprintf(jf, "  \"total_ms\": %.3f, \"work_avoided_pct\": %.3f,\n", total_ms, work_avoided);
        fprintf(jf, "  \"all_finite\": %s, \"inact_max_err\": %.6e,\n", all_finite ? "true" : "false", inact_max_err);
        fprintf(jf, "  \"ckpt_save_ms\": %.3f, \"ckpt_load_ms\": %.3f, \"ckpt_mismatches\": %lld, \"ckpt_max_diff\": %.6e\n",
                save_ms, load_ms, ckpt_mismatches, ckpt_max_diff);
        fprintf(jf, "}\n");
        fclose(jf);
    }

    free_state(st);
    return 0;
}
