// SO-06 S4+S2 Continuous Education & Multi-Hop Endogenous Bridging (CUDA SoA Engine)
// Supports sm_89 / sm_86 / sm_80 / sm_90, --fmad=false, cudaDeviceScheduleBlockingSync.

#include "common.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace exp0012;

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,         \
                         __LINE__, cudaGetErrorString(err));                 \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

namespace {

constexpr int D_IN = 512;
constexpr int N_DOM = 3;
constexpr uint32_t K_SENS = 24;
constexpr uint32_t T_STIM = 12;
constexpr uint32_t T_IDLE_DEFAULT = 600;
constexpr int BLOCK_SIZE = 256;

struct Dataset {
    uint32_t n = 0;
    uint32_t dim = 0;
    std::vector<float> img_zca;
    std::vector<int32_t> labels;
    std::vector<uint8_t> is_train;
    std::vector<int32_t> qwen_pred;

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
        ifs.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        if (!ifs || n != 270 || dim != D_IN) return false;
        img_zca.resize(n * dim);
        labels.resize(n);
        is_train.resize(n);
        qwen_pred.resize(n);
        ifs.read(reinterpret_cast<char*>(img_zca.data()), n * dim * sizeof(float));
        ifs.read(reinterpret_cast<char*>(labels.data()), n * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(is_train.data()), n * sizeof(uint8_t));
        ifs.read(reinterpret_cast<char*>(qwen_pred.data()), n * sizeof(int32_t));
        return static_cast<bool>(ifs);
    }
};

struct BCTrial {
    uint32_t b_idx;
    int domain;
    int target;
    bool is_teacher;
};

struct ABTrial {
    uint32_t a_idx;
    uint32_t b_idx;
    int domain;
};

struct MultiHopMetrics {
    double b_d_acc[N_DOM]{};
    double b_overall = 0.0;
    double b_d2_false = 0.0;
    double a_d_acc[N_DOM]{};
    double a_overall = 0.0;
    double a_d2_false = 0.0;
    double a_brier = 0.0;
};

inline void softmax3(const float logits[3], float probs[3]) {
    float m = std::max({logits[0], logits[1], logits[2]});
    float s = 0.0f;
    for (int c = 0; c < 3; ++c) {
        float d = logits[c] - m;
        d = std::max(-30.0f, std::min(30.0f, d));
        probs[c] = std::exp(d);
        s += probs[c];
    }
    float denom = std::max(1e-8f, s);
    for (int c = 0; c < 3; ++c) probs[c] /= denom;
}

inline int argmax3(const float v[3]) {
    int best = 0;
    if (v[1] > v[best]) best = 1;
    if (v[2] > v[best]) best = 2;
    return best;
}

// ============================================================
// CUDA Kernels
// ============================================================

__global__ void reduce_sum_float_kernel(const float* __restrict__ arr, uint32_t n, float* __restrict__ out_sum) {
    __shared__ float sdata[BLOCK_SIZE];
    uint32_t tid = threadIdx.x;
    uint32_t idx = blockIdx.x * blockDim.x + tid;
    float v = (idx < n) ? arr[idx] : 0.0f;
    sdata[tid] = v;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_sum, sdata[0]);
}

__global__ void step_sheet_drive_kernel(
    uint32_t N_PA, uint32_t K_REC,
    const uint16_t* __restrict__ sens_idx,
    const float* __restrict__ sens_sgn,
    const uint32_t* __restrict__ rec_src,
    const float* __restrict__ w_rec_fast,
    const float* __restrict__ w_rec_cons,
    const float* __restrict__ x_in,
    const float* __restrict__ u,
    const float* __restrict__ a,
    float* __restrict__ x_stp,
    float* __restrict__ h_exc,
    const float* __restrict__ noise_buf,
    float* __restrict__ u_n,
    float mean_a,
    float sens_gain,
    float inv_sqrt_k,
    float rec_gain,
    float g_inh,
    float alpha_u,
    float sqrt_scale,
    bool has_x,
    bool skip_rec,
    bool sham_scramble,
    bool use_noise
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PA) return;

    float s_in = 0.0f;
    if (has_x) {
        float dot = 0.0f;
        for (uint32_t k = 0; k < K_SENS; ++k) {
            size_t off = static_cast<size_t>(k) * N_PA + i;
            dot += sens_sgn[off] * x_in[sens_idx[off]];
        }
        s_in = sens_gain * dot * inv_sqrt_k;
    }

    float r_in = 0.0f;
    if (!skip_rec) {
        if (!sham_scramble) {
            for (uint32_t k = 0; k < K_REC; ++k) {
                size_t off = static_cast<size_t>(k) * N_PA + i;
                uint32_t j = rec_src[off];
                r_in += (w_rec_fast[off] + w_rec_cons[off]) * a[j] * x_stp[j];
            }
        } else {
            for (uint32_t k = 0; k < K_REC; ++k) {
                size_t off = static_cast<size_t>(k) * N_PA + i;
                uint32_t j = (rec_src[off] + 137u * k + 17u) % N_PA;
                r_in += (w_rec_fast[off] + w_rec_cons[off]) * a[j] * x_stp[j];
            }
        }
    }

    float drive = s_in + rec_gain * r_in - g_inh * mean_a;
    if (!has_x) {
        float hi = h_exc[i];
        drive += 0.20f * hi * hi + (use_noise ? noise_buf[i] : 0.0f);
    }

    u_n[i] = (1.0f - alpha_u) * u[i] + alpha_u * drive;
    float xs = x_stp[i] + 0.05f * (1.0f - x_stp[i]) - 0.14f * sqrt_scale * a[i];
    x_stp[i] = fminf(1.0f, fmaxf(0.05f, xs));
    if (!has_x) {
        float hx = h_exc[i] + 0.010f * (1.0f - h_exc[i]) - 0.18f * sqrt_scale * a[i];
        h_exc[i] = fminf(1.2f, fmaxf(0.0f, hx));
    }
}

__global__ void kwta_act_norm2_kernel(
    uint32_t N_PA, float th,
    const float* __restrict__ u,
    float* __restrict__ a,
    float* __restrict__ out_norm2
) {
    __shared__ float sdata[BLOCK_SIZE];
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    float act = 0.0f;
    if (i < N_PA) {
        float ui = u[i];
        act = (ui > th) ? (ui - th) : 0.0f;
        a[i] = act;
    }
    sdata[tid] = act * act;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_norm2, sdata[0]);
}

__global__ void kwta_norm_epre_kernel(
    uint32_t N_PA, float inv_norm,
    float* __restrict__ a,
    float* __restrict__ e_pre
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PA) return;
    float ai = a[i] * inv_norm;
    a[i] = ai;
    e_pre[i] = 0.85f * e_pre[i] + ai;
}

__global__ void learn_ab_kernel(
    uint32_t N_PA, uint32_t K_REC, float dw_scale,
    const uint32_t* __restrict__ rec_src,
    const float* __restrict__ a,
    const float* __restrict__ a_src,
    float* __restrict__ w_rec_fast,
    float* __restrict__ w_rec_cons
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PA) return;
    float ai = a[i];
    if (ai <= 1e-4f) return;
    for (uint32_t k = 0; k < K_REC; ++k) {
        size_t off = static_cast<size_t>(k) * N_PA + i;
        uint32_t j = rec_src[off];
        float dw = dw_scale * ai * a_src[j];
        w_rec_fast[off] = fminf(0.45f, fmaxf(0.0f, w_rec_fast[off] + dw));
        w_rec_cons[off] = fminf(0.45f, fmaxf(0.0f, w_rec_cons[off] + 0.10f * dw));
    }
}

__global__ void predict_logits_kernel(
    uint32_t N_PA,
    const float* __restrict__ w_fast,
    const float* __restrict__ w_slow,
    const float* __restrict__ a,
    double* __restrict__ out_dots
) {
    __shared__ double sdata[N_DOM][BLOCK_SIZE];
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    double ai = (i < N_PA) ? static_cast<double>(a[i]) : 0.0;
    for (int c = 0; c < N_DOM; ++c) {
        double v = (i < N_PA) ? static_cast<double>(w_fast[c * N_PA + i] + w_slow[c * N_PA + i]) * ai : 0.0;
        sdata[c][tid] = v;
    }
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int c = 0; c < N_DOM; ++c) sdata[c][tid] += sdata[c][tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int c = 0; c < N_DOM; ++c) atomicAdd(&out_dots[c], sdata[c][0]);
    }
}

__global__ void learn_bc_kernel(
    uint32_t N_PA, int target, bool is_teacher,
    float err0, float err1, float err2,
    float eta_f, float eta_s, float sqrt_scale,
    const float* __restrict__ a,
    float* __restrict__ w_fast,
    float* __restrict__ w_slow,
    float* __restrict__ m_prot
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PA) return;
    float ai = a[i];
    if (ai <= 1e-4f) return;
    float errs[3] = {err0, err1, err2};
    for (int c = 0; c < N_DOM; ++c) {
        size_t idx = static_cast<size_t>(c) * N_PA + i;
        float ec = errs[c];
        bool contradicted = (!is_teacher && ec < -0.20f);
        bool confirmed = (!is_teacher && c == target);
        w_fast[idx] = fminf(1.5f, fmaxf(-1.5f, w_fast[idx] + eta_f * ec * ai));
        float mp = m_prot[idx];
        float prot_factor = 1.0f - 0.96f * mp;
        float ws = w_slow[idx];
        if (contradicted) {
            ws += eta_s * 1.80f * prot_factor * ec * ai;
            mp *= 0.80f;
        } else {
            ws += eta_s * prot_factor * ec * ai;
            if (confirmed) mp = fminf(1.0f, mp + 0.60f * ai * 5.0f * sqrt_scale);
        }
        w_slow[idx] = fminf(1.5f, fmaxf(-1.5f, ws));
        m_prot[idx] = mp;
    }
}

__global__ void idle_consol_nowave_kernel(
    uint32_t N_PA, uint32_t K_REC, float mean_a, float sqrt_scale,
    const float* __restrict__ w_rec_fast,
    float* __restrict__ w_rec_cons
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PA) return;
    float coeff = 0.08f * mean_a * sqrt_scale;
    for (uint32_t k = 0; k < K_REC; ++k) {
        size_t off = static_cast<size_t>(k) * N_PA + i;
        float rwc = w_rec_cons[off];
        float dw = coeff * (w_rec_fast[off] - 0.10f * rwc);
        w_rec_cons[off] = fminf(0.45f, fmaxf(0.0f, rwc + dw));
    }
}

__global__ void idle_consol_wave_kernel(
    uint32_t N_PA, uint32_t K_REC, float act_th, float cons_lr, bool sham,
    const uint32_t* __restrict__ rec_src,
    const float* __restrict__ a,
    const float* __restrict__ e_pre,
    const float* __restrict__ w_rec_fast,
    float* __restrict__ w_rec_cons
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PA) return;
    float ai = a[i];
    if (ai <= act_th) return;
    for (uint32_t k = 0; k < K_REC; ++k) {
        size_t off = static_cast<size_t>(k) * N_PA + i;
        uint32_t j = sham ? ((rec_src[off] + 137u * k + 17u) % N_PA) : rec_src[off];
        float ej = e_pre[j];
        if (ej <= act_th) continue;
        float rwc = w_rec_cons[off];
        float dw = cons_lr * ai * ej * (w_rec_fast[off] - 0.05f * rwc);
        w_rec_cons[off] = fminf(0.45f, fmaxf(0.0f, rwc + dw));
    }
}

__global__ void scale_array_kernel(size_t n, float factor, float* __restrict__ arr) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) arr[i] *= factor;
}

__global__ void fill_float_kernel(size_t n, float val, float* __restrict__ arr) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) arr[i] = val;
}

__global__ void check_finite_kernel(size_t n, const float* __restrict__ arr, uint32_t* __restrict__ bad_count) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        if (!isfinite(arr[i])) atomicAdd(bad_count, 1u);
    }
}

// ============================================================
// Host Snapshot + CUDA Engine
// ============================================================

struct HostSnapshot {
    std::vector<float> u, a, x_stp, h_exc, e_pre;
    std::vector<float> w_rec_fast, w_rec_cons;
    std::vector<float> w_fast, w_slow, m_prot;
};

struct SCMultiHopCuda {
    uint32_t W_PA = 64;
    uint32_t H_PA = 64;
    uint32_t N_PA = 4096;
    uint32_t K_REC = 256;
    float scale_n = 1.0f;
    float sqrt_scale = 1.0f;

    // Device arrays
    uint16_t* d_sens_idx = nullptr;
    float* d_sens_sgn = nullptr;
    uint32_t* d_rec_src = nullptr;

    float* d_u = nullptr;
    float* d_u_n = nullptr;
    float* d_a = nullptr;
    float* d_a_src = nullptr;
    float* d_x_stp = nullptr;
    float* d_h_exc = nullptr;
    float* d_e_pre = nullptr;
    float* d_noise = nullptr;
    float* d_x_in = nullptr;

    float* d_w_rec_fast = nullptr;
    float* d_w_rec_cons = nullptr;
    float* d_w_fast = nullptr;
    float* d_w_slow = nullptr;
    float* d_m_prot = nullptr;

    float* d_scalar = nullptr;
    double* d_dots = nullptr;
    uint32_t* d_bad = nullptr;

    // Host scratch
    std::vector<float> h_vals;
    std::vector<float> h_noise;
    Rng rng;
    bool allocated = false;

    void allocate(uint32_t w_pa, uint32_t h_pa, uint32_t k_rec) {
        if (allocated && W_PA == w_pa && H_PA == h_pa && K_REC == k_rec) return;
        free_all();
        W_PA = w_pa;
        H_PA = h_pa;
        N_PA = w_pa * h_pa;
        K_REC = k_rec;
        scale_n = static_cast<float>(N_PA) / 4096.0f;
        sqrt_scale = std::sqrt(scale_n);

        size_t n_sens = static_cast<size_t>(N_PA) * K_SENS;
        size_t n_rec = static_cast<size_t>(N_PA) * K_REC;
        size_t n_dom = static_cast<size_t>(N_DOM) * N_PA;

        CUDA_CHECK(cudaMalloc(&d_sens_idx, n_sens * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_sens_sgn, n_sens * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rec_src, n_rec * sizeof(uint32_t)));

        CUDA_CHECK(cudaMalloc(&d_u, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u_n, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_a, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_a_src, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x_stp, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h_exc, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_e_pre, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_noise, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x_in, D_IN * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_w_rec_fast, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w_rec_cons, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w_fast, n_dom * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w_slow, n_dom * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_m_prot, n_dom * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_scalar, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dots, N_DOM * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_bad, sizeof(uint32_t)));

        h_vals.resize(N_PA);
        h_noise.resize(N_PA);
        allocated = true;
    }

    void free_all() {
        if (!allocated) return;
        cudaFree(d_sens_idx);
        cudaFree(d_sens_sgn);
        cudaFree(d_rec_src);
        cudaFree(d_u);
        cudaFree(d_u_n);
        cudaFree(d_a);
        cudaFree(d_a_src);
        cudaFree(d_x_stp);
        cudaFree(d_h_exc);
        cudaFree(d_e_pre);
        cudaFree(d_noise);
        cudaFree(d_x_in);
        cudaFree(d_w_rec_fast);
        cudaFree(d_w_rec_cons);
        cudaFree(d_w_fast);
        cudaFree(d_w_slow);
        cudaFree(d_m_prot);
        cudaFree(d_scalar);
        cudaFree(d_dots);
        cudaFree(d_bad);
        allocated = false;
    }

    ~SCMultiHopCuda() { free_all(); }

    void init(uint64_t seed, uint32_t w_pa, uint32_t h_pa, uint32_t k_rec) {
        allocate(w_pa, h_pa, k_rec);
        rng = Rng(seed);

        // Generate topology in CPU order, store in SoA [k * N_PA + i]
        std::vector<uint16_t> h_sidx(static_cast<size_t>(N_PA) * K_SENS);
        std::vector<float> h_ssgn(static_cast<size_t>(N_PA) * K_SENS);
        for (uint32_t i = 0; i < N_PA; ++i) {
            for (uint32_t k = 0; k < K_SENS; ++k) {
                size_t off = static_cast<size_t>(k) * N_PA + i;
                h_sidx[off] = static_cast<uint16_t>(rng.randint(D_IN));
                h_ssgn[off] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
            }
        }
        std::vector<uint32_t> h_rsrc(static_cast<size_t>(N_PA) * K_REC);
        for (uint32_t i = 0; i < N_PA; ++i) {
            for (uint32_t k = 0; k < K_REC; ++k) {
                uint32_t j = rng.randint(N_PA);
                if (j == i) j = (i + 1) % N_PA;
                h_rsrc[static_cast<size_t>(k) * N_PA + i] = j;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_sens_idx, h_sidx.data(), h_sidx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sens_sgn, h_ssgn.data(), h_ssgn.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rec_src, h_rsrc.data(), h_rsrc.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        reset_fast_state();
        size_t n_rec = static_cast<size_t>(N_PA) * K_REC;
        size_t n_dom = static_cast<size_t>(N_DOM) * N_PA;
        uint32_t blocks_rec = static_cast<uint32_t>((n_rec + BLOCK_SIZE - 1) / BLOCK_SIZE);
        CUDA_CHECK(cudaMemset(d_w_rec_fast, 0, n_rec * sizeof(float)));
        fill_float_kernel<<<blocks_rec, BLOCK_SIZE>>>(n_rec, 0.0005f * (256.0f / static_cast<float>(K_REC)), d_w_rec_cons);
        CUDA_CHECK(cudaMemset(d_w_fast, 0, n_dom * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_w_slow, 0, n_dom * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_m_prot, 0, n_dom * sizeof(float)));
    }

    void reset_fast_state() {
        uint32_t blocks = (N_PA + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CUDA_CHECK(cudaMemset(d_u, 0, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_a, 0, N_PA * sizeof(float)));
        fill_float_kernel<<<blocks, BLOCK_SIZE>>>(N_PA, 1.0f, d_x_stp);
        fill_float_kernel<<<blocks, BLOCK_SIZE>>>(N_PA, 1.0f, d_h_exc);
        CUDA_CHECK(cudaMemset(d_e_pre, 0, N_PA * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_u_n, 0, N_PA * sizeof(float)));
    }

    void save_snapshot(HostSnapshot& snap) const {
        size_t n_rec = static_cast<size_t>(N_PA) * K_REC;
        size_t n_dom = static_cast<size_t>(N_DOM) * N_PA;
        snap.u.resize(N_PA);
        snap.a.resize(N_PA);
        snap.x_stp.resize(N_PA);
        snap.h_exc.resize(N_PA);
        snap.e_pre.resize(N_PA);
        snap.w_rec_fast.resize(n_rec);
        snap.w_rec_cons.resize(n_rec);
        snap.w_fast.resize(n_dom);
        snap.w_slow.resize(n_dom);
        snap.m_prot.resize(n_dom);
        CUDA_CHECK(cudaMemcpy(snap.u.data(), d_u, N_PA * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.a.data(), d_a, N_PA * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.x_stp.data(), d_x_stp, N_PA * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.h_exc.data(), d_h_exc, N_PA * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.e_pre.data(), d_e_pre, N_PA * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.w_rec_fast.data(), d_w_rec_fast, n_rec * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.w_rec_cons.data(), d_w_rec_cons, n_rec * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.w_fast.data(), d_w_fast, n_dom * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.w_slow.data(), d_w_slow, n_dom * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.m_prot.data(), d_m_prot, n_dom * sizeof(float), cudaMemcpyDeviceToHost));
    }

    void load_snapshot(const HostSnapshot& snap) {
        size_t n_rec = static_cast<size_t>(N_PA) * K_REC;
        size_t n_dom = static_cast<size_t>(N_DOM) * N_PA;
        CUDA_CHECK(cudaMemcpy(d_u, snap.u.data(), N_PA * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, snap.a.data(), N_PA * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x_stp, snap.x_stp.data(), N_PA * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h_exc, snap.h_exc.data(), N_PA * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_e_pre, snap.e_pre.data(), N_PA * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_rec_fast, snap.w_rec_fast.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_rec_cons, snap.w_rec_cons.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_fast, snap.w_fast.data(), n_dom * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_slow, snap.w_slow.data(), n_dom * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_m_prot, snap.m_prot.data(), n_dom * sizeof(float), cudaMemcpyHostToDevice));
    }

    void transplant_durable_from(const HostSnapshot& src) {
        size_t n_rec = static_cast<size_t>(N_PA) * K_REC;
        size_t n_dom = static_cast<size_t>(N_DOM) * N_PA;
        CUDA_CHECK(cudaMemcpy(d_w_slow, src.w_slow.data(), n_dom * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_rec_cons, src.w_rec_cons.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_m_prot, src.m_prot.data(), n_dom * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_w_rec_fast, 0, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_w_fast, 0, n_dom * sizeof(float)));
        reset_fast_state();
    }

    float compute_mean_a() {
        uint32_t blocks = (N_PA + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CUDA_CHECK(cudaMemset(d_scalar, 0, sizeof(float)));
        reduce_sum_float_kernel<<<blocks, BLOCK_SIZE>>>(d_a, N_PA, d_scalar);
        float sum_a = 0.0f;
        CUDA_CHECK(cudaMemcpy(&sum_a, d_scalar, sizeof(float), cudaMemcpyDeviceToHost));
        return sum_a / static_cast<float>(N_PA);
    }

    void step_sheet(bool x_already_on_dev, bool has_x, float noise_std = 0.0f,
                    bool sham_scramble = false, bool zero_rec = false, float rec_gain_override = -1.0f) {
        float mean_a = compute_mean_a();

        const float alpha_u = 0.45f;
        const float sens_gain = 1.60f;
        const float k_scale = 256.0f / static_cast<float>(K_REC);
        const float rec_gain = (rec_gain_override >= 0.0f)
            ? (rec_gain_override * sqrt_scale * k_scale)
            : (((!has_x) ? 2.80f : 0.45f) * sqrt_scale * k_scale);
        const float g_inh = 2.40f * sqrt_scale;
        const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(K_SENS));
        const bool use_noise = (noise_std > 0.0f && !has_x);
        const bool skip_rec = zero_rec || (rec_gain == 0.0f);

        if (use_noise) {
            for (uint32_t i = 0; i < N_PA; ++i) h_noise[i] = rng.normal_f() * noise_std;
            CUDA_CHECK(cudaMemcpy(d_noise, h_noise.data(), N_PA * sizeof(float), cudaMemcpyHostToDevice));
        }

        uint32_t blocks = (N_PA + BLOCK_SIZE - 1) / BLOCK_SIZE;
        step_sheet_drive_kernel<<<blocks, BLOCK_SIZE>>>(
            N_PA, K_REC, d_sens_idx, d_sens_sgn, d_rec_src, d_w_rec_fast, d_w_rec_cons,
            has_x ? d_x_in : nullptr, d_u, d_a, d_x_stp, d_h_exc, d_noise, d_u_n,
            mean_a, sens_gain, inv_sqrt_k, rec_gain, g_inh, alpha_u, sqrt_scale,
            has_x, skip_rec, sham_scramble, use_noise
        );
        std::swap(d_u, d_u_n);

        // 5% k-WTA sparsity (host nth_element for bit-exact CPU parity)
        CUDA_CHECK(cudaMemcpy(h_vals.data(), d_u, N_PA * sizeof(float), cudaMemcpyDeviceToHost));
        const uint32_t k_win = N_PA * 5 / 100;
        std::nth_element(h_vals.begin(), h_vals.end() - k_win, h_vals.end());
        float th = std::max(0.05f, *(h_vals.end() - k_win));

        CUDA_CHECK(cudaMemset(d_scalar, 0, sizeof(float)));
        kwta_act_norm2_kernel<<<blocks, BLOCK_SIZE>>>(N_PA, th, d_u, d_a, d_scalar);
        float norm2 = 0.0f;
        CUDA_CHECK(cudaMemcpy(&norm2, d_scalar, sizeof(float), cudaMemcpyDeviceToHost));
        float inv_norm = 1.0f / std::sqrt(std::max(1e-6f, norm2));
        kwta_norm_epre_kernel<<<blocks, BLOCK_SIZE>>>(N_PA, inv_norm, d_a, d_e_pre);
        (void)x_already_on_dev;
    }

    void encode_input(const float* x, bool reset_u = true, float rec_g = -1.0f) {
        CUDA_CHECK(cudaMemcpy(d_x_in, x, D_IN * sizeof(float), cudaMemcpyHostToDevice));
        if (reset_u) {
            uint32_t blocks = (N_PA + BLOCK_SIZE - 1) / BLOCK_SIZE;
            CUDA_CHECK(cudaMemset(d_u, 0, N_PA * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_a, 0, N_PA * sizeof(float)));
            fill_float_kernel<<<blocks, BLOCK_SIZE>>>(N_PA, 1.0f, d_x_stp);
            CUDA_CHECK(cudaMemset(d_e_pre, 0, N_PA * sizeof(float)));
        }
        for (uint32_t t = 0; t < T_STIM; ++t) {
            step_sheet(true, true, 0.0f, false, false, rec_g);
        }
    }

    void learn_ab_transition(const float* x_a, const float* x_b, bool freeze_plast = false) {
        encode_input(x_a, true, 0.0f);
        CUDA_CHECK(cudaMemcpy(d_a_src, d_a, N_PA * sizeof(float), cudaMemcpyDeviceToDevice));
        encode_input(x_b, false, 0.0f);
        if (freeze_plast) return;

        const float dw_scale = 10.0f * scale_n;
        uint32_t blocks = (N_PA + BLOCK_SIZE - 1) / BLOCK_SIZE;
        learn_ab_kernel<<<blocks, BLOCK_SIZE>>>(
            N_PA, K_REC, dw_scale, d_rec_src, d_a, d_a_src, d_w_rec_fast, d_w_rec_cons
        );
    }

    void predict_probs(float probs[3]) {
        CUDA_CHECK(cudaMemset(d_dots, 0, N_DOM * sizeof(double)));
        uint32_t blocks = (N_PA + BLOCK_SIZE - 1) / BLOCK_SIZE;
        predict_logits_kernel<<<blocks, BLOCK_SIZE>>>(N_PA, d_w_fast, d_w_slow, d_a, d_dots);
        double dots[3] = {0.0, 0.0, 0.0};
        CUDA_CHECK(cudaMemcpy(dots, d_dots, N_DOM * sizeof(double), cudaMemcpyDeviceToHost));
        float logits[3] = {
            static_cast<float>(dots[0]) * 6.0f,
            static_cast<float>(dots[1]) * 6.0f,
            static_cast<float>(dots[2]) * 6.0f
        };
        softmax3(logits, probs);
    }

    void learn_bc(const float* x_b, int target, bool is_teacher, bool freeze_plast = false) {
        encode_input(x_b, true, 0.0f);
        if (freeze_plast) return;

        float probs[3];
        predict_probs(probs);
        float err[3];
        for (int c = 0; c < N_DOM; ++c) {
            float y = (c == target) ? 1.0f : 0.0f;
            err[c] = y - probs[c];
        }
        const float eta_f = is_teacher ? 0.65f : 0.90f;
        const float eta_s = 0.22f;
        uint32_t blocks = (N_PA + BLOCK_SIZE - 1) / BLOCK_SIZE;
        learn_bc_kernel<<<blocks, BLOCK_SIZE>>>(
            N_PA, target, is_teacher, err[0], err[1], err[2],
            eta_f, eta_s, sqrt_scale, d_a, d_w_fast, d_w_slow, d_m_prot
        );
    }

    enum class IdleMode { INTACT = 0, NO_IDLE, ELAPSED_PASSIVE, CONSOL_ONLY_NO_WAVE, SHAM_SCRAMBLED };

    void run_idle(uint32_t steps, IdleMode imode, bool freeze_plast = false) {
        if (imode != IdleMode::NO_IDLE && steps > 0) {
            uint32_t blocks = (N_PA + BLOCK_SIZE - 1) / BLOCK_SIZE;
            CUDA_CHECK(cudaMemset(d_u, 0, N_PA * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_a, 0, N_PA * sizeof(float)));
            fill_float_kernel<<<blocks, BLOCK_SIZE>>>(N_PA, 1.0f, d_x_stp);
            fill_float_kernel<<<blocks, BLOCK_SIZE>>>(N_PA, 1.0f, d_h_exc);
            CUDA_CHECK(cudaMemset(d_e_pre, 0, N_PA * sizeof(float)));

            bool sham = (imode == IdleMode::SHAM_SCRAMBLED);
            bool zero_rec = (imode == IdleMode::ELAPSED_PASSIVE || imode == IdleMode::CONSOL_ONLY_NO_WAVE);
            const float act_th = 0.04f / sqrt_scale;
            const float cons_lr = 14.0f * scale_n;

            for (uint32_t t = 0; t < steps; ++t) {
                step_sheet(false, false, 0.06f, sham, zero_rec);
                if (!freeze_plast && imode != IdleMode::ELAPSED_PASSIVE && (t % 5 == 4)) {
                    if (imode == IdleMode::CONSOL_ONLY_NO_WAVE) {
                        float mean_a = compute_mean_a();
                        idle_consol_nowave_kernel<<<blocks, BLOCK_SIZE>>>(
                            N_PA, K_REC, mean_a, sqrt_scale, d_w_rec_fast, d_w_rec_cons
                        );
                    } else {
                        idle_consol_wave_kernel<<<blocks, BLOCK_SIZE>>>(
                            N_PA, K_REC, act_th, cons_lr, sham, d_rec_src, d_a, d_e_pre, d_w_rec_fast, d_w_rec_cons
                        );
                    }
                }
            }
        }
        size_t n_dom = static_cast<size_t>(N_DOM) * N_PA;
        size_t n_rec = static_cast<size_t>(N_PA) * K_REC;
        uint32_t b_dom = static_cast<uint32_t>((n_dom + BLOCK_SIZE - 1) / BLOCK_SIZE);
        uint32_t b_rec = static_cast<uint32_t>((n_rec + BLOCK_SIZE - 1) / BLOCK_SIZE);
        scale_array_kernel<<<b_dom, BLOCK_SIZE>>>(n_dom, 0.15f, d_w_fast);
        scale_array_kernel<<<b_rec, BLOCK_SIZE>>>(n_rec, 0.05f, d_w_rec_fast);
    }

    bool full_state_finite_audit() {
        CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(uint32_t)));
        auto chk = [&](const float* ptr, size_t n) {
            uint32_t b = static_cast<uint32_t>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
            check_finite_kernel<<<b, BLOCK_SIZE>>>(n, ptr, d_bad);
        };
        size_t n_rec = static_cast<size_t>(N_PA) * K_REC;
        size_t n_dom = static_cast<size_t>(N_DOM) * N_PA;
        chk(d_u, N_PA);
        chk(d_a, N_PA);
        chk(d_x_stp, N_PA);
        chk(d_h_exc, N_PA);
        chk(d_e_pre, N_PA);
        chk(d_w_rec_fast, n_rec);
        chk(d_w_rec_cons, n_rec);
        chk(d_w_fast, n_dom);
        chk(d_w_slow, n_dom);
        chk(d_m_prot, n_dom);
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return bad == 0;
    }
};

// ============================================================
// CPU Reference for Parity Mode
// ============================================================

struct SCMultiHopCpuRef {
    uint32_t W_PA = 64, H_PA = 64, N_PA = 4096, K_REC = 256;
    float scale_n = 1.0f, sqrt_scale = 1.0f;
    std::vector<uint16_t> sens_idx;
    std::vector<float> sens_sgn;
    std::vector<uint32_t> rec_src;
    std::vector<float> u, a, x_stp, h_exc, e_pre, u_n, vals_buf, noise_buf;
    std::vector<float> w_rec_fast, w_rec_cons, w_fast, w_slow, m_prot;
    Rng rng;

    void init(uint64_t seed, uint32_t w_pa, uint32_t h_pa, uint32_t k_rec) {
        W_PA = w_pa; H_PA = h_pa; N_PA = w_pa * h_pa; K_REC = k_rec;
        scale_n = static_cast<float>(N_PA) / 4096.0f;
        sqrt_scale = std::sqrt(scale_n);
        rng = Rng(seed);
        sens_idx.resize(N_PA * K_SENS);
        sens_sgn.resize(N_PA * K_SENS);
        for (uint32_t i = 0; i < N_PA; ++i) {
            for (uint32_t k = 0; k < K_SENS; ++k) {
                sens_idx[i * K_SENS + k] = static_cast<uint16_t>(rng.randint(D_IN));
                sens_sgn[i * K_SENS + k] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
            }
        }
        rec_src.resize(N_PA * K_REC);
        for (uint32_t i = 0; i < N_PA; ++i) {
            for (uint32_t k = 0; k < K_REC; ++k) {
                uint32_t j = rng.randint(N_PA);
                if (j == i) j = (i + 1) % N_PA;
                rec_src[i * K_REC + k] = j;
            }
        }
        u.assign(N_PA, 0.0f); a.assign(N_PA, 0.0f); x_stp.assign(N_PA, 1.0f);
        h_exc.assign(N_PA, 1.0f); e_pre.assign(N_PA, 0.0f); u_n.assign(N_PA, 0.0f);
        vals_buf.resize(N_PA); noise_buf.resize(N_PA);
        w_rec_fast.assign(N_PA * K_REC, 0.0f);
        w_rec_cons.assign(N_PA * K_REC, 0.0005f * (256.0f / static_cast<float>(K_REC)));
        w_fast.assign(N_DOM * N_PA, 0.0f);
        w_slow.assign(N_DOM * N_PA, 0.0f);
        m_prot.assign(N_DOM * N_PA, 0.0f);
    }

    void step_sheet(const float* x, float noise_std = 0.0f) {
        float mean_a = 0.0f;
        for (uint32_t i = 0; i < N_PA; ++i) mean_a += a[i];
        mean_a /= static_cast<float>(N_PA);
        const float alpha_u = 0.45f, sens_gain = 1.60f;
        const float k_scale = 256.0f / static_cast<float>(K_REC);
        const float rec_gain = ((x == nullptr) ? 2.80f : 0.45f) * sqrt_scale * k_scale;
        const float g_inh = 2.40f * sqrt_scale;
        const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(K_SENS));
        const bool use_noise = (noise_std > 0.0f && x == nullptr);
        if (use_noise) {
            for (uint32_t i = 0; i < N_PA; ++i) noise_buf[i] = rng.normal_f() * noise_std;
        }
        for (uint32_t i = 0; i < N_PA; ++i) {
            float s_in = 0.0f;
            if (x != nullptr) {
                float dot = 0.0f;
                for (uint32_t k = 0; k < K_SENS; ++k) dot += sens_sgn[i * K_SENS + k] * x[sens_idx[i * K_SENS + k]];
                s_in = sens_gain * dot * inv_sqrt_k;
            }
            float r_in = 0.0f;
            for (uint32_t k = 0; k < K_REC; ++k) {
                uint32_t j = rec_src[i * K_REC + k];
                r_in += (w_rec_fast[i * K_REC + k] + w_rec_cons[i * K_REC + k]) * a[j] * x_stp[j];
            }
            float drive = s_in + rec_gain * r_in - g_inh * mean_a;
            if (x == nullptr) drive += 0.20f * h_exc[i] * h_exc[i] + (use_noise ? noise_buf[i] : 0.0f);
            u_n[i] = (1.0f - alpha_u) * u[i] + alpha_u * drive;
            x_stp[i] = std::clamp(x_stp[i] + 0.05f * (1.0f - x_stp[i]) - 0.14f * sqrt_scale * a[i], 0.05f, 1.0f);
            if (x == nullptr) h_exc[i] = std::clamp(h_exc[i] + 0.010f * (1.0f - h_exc[i]) - 0.18f * sqrt_scale * a[i], 0.0f, 1.2f);
        }
        std::swap(u, u_n);
        std::copy(u.begin(), u.end(), vals_buf.begin());
        const uint32_t k_win = N_PA * 5 / 100;
        std::nth_element(vals_buf.begin(), vals_buf.end() - k_win, vals_buf.end());
        float th = std::max(0.05f, *(vals_buf.end() - k_win));
        float norm2 = 0.0f;
        for (uint32_t i = 0; i < N_PA; ++i) {
            float act = (u[i] > th) ? (u[i] - th) : 0.0f;
            a[i] = act;
            norm2 += act * act;
        }
        float inv_norm = 1.0f / std::sqrt(std::max(1e-6f, norm2));
        for (uint32_t i = 0; i < N_PA; ++i) {
            a[i] *= inv_norm;
            e_pre[i] = 0.85f * e_pre[i] + a[i];
        }
    }
};

// ============================================================
// Classical Baselines & Stream Builder (Identical to CPU)
// ============================================================

struct PassiveKNN {
    struct Entry { std::vector<float> x; int target; uint64_t step; };
    std::vector<Entry> mem;
    int k = 7;
    float recency_decay = 1.0f;

    void add(const float* x, int target, uint64_t step) {
        mem.push_back({std::vector<float>(x, x + D_IN), target, step});
    }

    void predict_probs(const float* x, float probs[3], uint64_t cur_step) const {
        if (mem.empty()) { probs[0] = probs[1] = probs[2] = 1.0f / 3.0f; return; }
        std::vector<std::pair<float, size_t>> sims;
        sims.reserve(mem.size());
        for (size_t idx = 0; idx < mem.size(); ++idx) {
            float dot = 0.0f;
            for (int d = 0; d < D_IN; ++d) dot += x[d] * mem[idx].x[d];
            sims.push_back({dot, idx});
        }
        int kk = std::min(k, static_cast<int>(sims.size()));
        std::partial_sort(sims.begin(), sims.begin() + kk, sims.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        float votes[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < kk; ++i) {
            size_t idx = sims[i].second;
            float age = static_cast<float>(cur_step - mem[idx].step);
            float rw = (recency_decay >= 0.9999f) ? 1.0f : std::pow(recency_decay, age);
            float w = std::max(0.01f, sims[i].first + 0.5f) * rw;
            votes[mem[idx].target] += w;
        }
        float s = votes[0] + votes[1] + votes[2];
        for (int c = 0; c < 3; ++c) probs[c] = votes[c] / std::max(1e-8f, s);
    }
};

struct OnlineLinear {
    std::vector<float> w;
    float b[3]{};
    float lr = 0.15f;
    float l2 = 0.0f;

    OnlineLinear(float learning_rate, float l2_reg = 0.0f)
        : w(N_DOM * D_IN, 0.0f), lr(learning_rate), l2(l2_reg) {}

    void predict_probs(const float* x, float probs[3]) const {
        float logits[3];
        for (int c = 0; c < N_DOM; ++c) {
            float acc = b[c];
            const float* wc = &w[c * D_IN];
            for (int d = 0; d < D_IN; ++d) acc += wc[d] * x[d];
            logits[c] = acc;
        }
        softmax3(logits, probs);
    }

    void update(const float* x, int target) {
        float probs[3];
        predict_probs(x, probs);
        for (int c = 0; c < N_DOM; ++c) {
            float err = ((c == target) ? 1.0f : 0.0f) - probs[c];
            float* wc = &w[c * D_IN];
            for (int d = 0; d < D_IN; ++d) {
                wc[d] = wc[d] * (1.0f - lr * l2) + lr * err * x[d];
            }
            b[c] += lr * err;
        }
    }
};

struct OnlineMLP {
    static constexpr int H = 128;
    std::vector<float> w1, b1, w2;
    float b2[3]{};
    float lr = 0.12f;
    float l2 = 0.0f;

    void init(uint64_t seed, float learning_rate, float l2_reg = 0.0f) {
        lr = learning_rate; l2 = l2_reg;
        Rng r(seed);
        w1.resize(H * D_IN); b1.assign(H, 0.0f); w2.resize(N_DOM * H);
        float s1 = std::sqrt(2.0f / D_IN), s2 = std::sqrt(2.0f / H);
        for (float& v : w1) v = r.normal_f() * s1;
        for (float& v : w2) v = r.normal_f() * s2;
        b2[0] = b2[1] = b2[2] = 0.0f;
    }

    void forward(const float* x, std::vector<float>& h, float probs[3]) const {
        h.resize(H);
        for (int j = 0; j < H; ++j) {
            float acc = b1[j];
            const float* wj = &w1[j * D_IN];
            for (int d = 0; d < D_IN; ++d) acc += wj[d] * x[d];
            h[j] = (acc > 0.0f) ? acc : 0.0f;
        }
        float logits[3];
        for (int c = 0; c < N_DOM; ++c) {
            float acc = b2[c];
            const float* wc = &w2[c * H];
            for (int j = 0; j < H; ++j) acc += wc[j] * h[j];
            logits[c] = acc;
        }
        softmax3(logits, probs);
    }

    void update(const float* x, int target) {
        std::vector<float> h; float probs[3];
        forward(x, h, probs);
        float err2[3];
        for (int c = 0; c < N_DOM; ++c) err2[c] = ((c == target) ? 1.0f : 0.0f) - probs[c];
        std::vector<float> dh(H, 0.0f);
        for (int c = 0; c < N_DOM; ++c) {
            float* wc = &w2[c * H];
            for (int j = 0; j < H; ++j) {
                dh[j] += err2[c] * wc[j];
                wc[j] = wc[j] * (1.0f - lr * l2) + lr * err2[c] * h[j];
            }
            b2[c] += lr * err2[c];
        }
        for (int j = 0; j < H; ++j) {
            if (h[j] <= 0.0f) continue;
            float* wj = &w1[j * D_IN];
            float g = lr * dh[j];
            for (int d = 0; d < D_IN; ++d) wj[d] = wj[d] * (1.0f - lr * l2) + g * x[d];
            b1[j] += g;
        }
    }
};

enum class TeacherMode { MANIPULATED_CONTROL = 0, QWEN3_UNFILTERED = 1 };

void build_multihop_streams(const Dataset& ds, uint64_t seed, TeacherMode tmode,
                            std::vector<ABTrial>& ab_trials,
                            std::vector<BCTrial>& p1_bc,
                            std::vector<BCTrial>& p2_bc,
                            std::vector<uint32_t>& a_test,
                            std::vector<uint32_t>& b_test) {
    Rng r(seed);
    std::array<std::vector<uint32_t>, N_DOM> tr_a, tr_b;
    a_test.clear(); b_test.clear();
    for (uint32_t i = 0; i < ds.n; ++i) {
        int role = ds.labels[i];
        int dom = role / 3;
        int sub = role % 3;
        if (sub == 0) {
            if (ds.is_train[i]) tr_a[dom].push_back(i);
            else a_test.push_back(i);
        } else if (sub == 1) {
            if (ds.is_train[i]) tr_b[dom].push_back(i);
            else b_test.push_back(i);
        }
    }
    for (int d = 0; d < N_DOM; ++d) {
        std::shuffle(tr_a[d].begin(), tr_a[d].end(), std::mt19937_64(r.next_u64()));
        std::shuffle(tr_b[d].begin(), tr_b[d].end(), std::mt19937_64(r.next_u64()));
    }

    ab_trials.clear();
    p1_bc.clear();
    p2_bc.clear();

    for (int d = 0; d < N_DOM; ++d) {
        for (int i = 0; i < 18; ++i) {
            ab_trials.push_back({tr_a[d][i], tr_b[d][i], d});
        }
    }
    std::shuffle(ab_trials.begin(), ab_trials.end(), std::mt19937_64(r.next_u64()));

    for (int i = 0; i < 18; ++i) {
        int t0 = (tmode == TeacherMode::QWEN3_UNFILTERED) ? ds.qwen_pred[tr_b[0][i]] : 0;
        int t1 = (tmode == TeacherMode::QWEN3_UNFILTERED) ? ds.qwen_pred[tr_b[1][i]] : 0;
        p1_bc.push_back({tr_b[0][i], 0, t0, true});
        p1_bc.push_back({tr_b[1][i], 1, t1, true});
        if (tmode == TeacherMode::QWEN3_UNFILTERED) {
            p1_bc.push_back({tr_b[2][i], 2, ds.qwen_pred[tr_b[2][i]], true});
        }
    }
    for (int i = 0; i < 2; ++i) p1_bc.push_back({tr_b[0][i], 0, 0, false});
    if (tmode == TeacherMode::MANIPULATED_CONTROL) {
        for (int i = 0; i < 12; ++i) p1_bc.push_back({tr_b[2][i], 2, 2, false});
    }
    std::shuffle(p1_bc.begin(), p1_bc.end(), std::mt19937_64(r.next_u64()));

    for (int i = 0; i < 18; ++i) {
        p2_bc.push_back({tr_b[1][i], 1, 1, false});
        if (tmode == TeacherMode::QWEN3_UNFILTERED) {
            p2_bc.push_back({tr_b[2][i], 2, 2, false});
        }
    }
    std::shuffle(p2_bc.begin(), p2_bc.end(), std::mt19937_64(r.next_u64()));
}

template <typename PredictFn>
MultiHopMetrics evaluate_multihop(const Dataset& ds,
                                  const std::vector<uint32_t>& a_test,
                                  const std::vector<uint32_t>& b_test,
                                  PredictFn&& pred_fn) {
    MultiHopMetrics m;
    int b_ok[N_DOM]{}, b_n[N_DOM]{}, b_d2f = 0;
    for (uint32_t idx : b_test) {
        int dom = ds.labels[idx] / 3;
        float probs[3]; pred_fn(&ds.img_zca[idx * D_IN], probs);
        int pred = argmax3(probs);
        b_n[dom]++;
        if (pred == dom) b_ok[dom]++;
        if (dom == 1 && pred == 0) b_d2f++;
    }
    for (int d = 0; d < N_DOM; ++d) m.b_d_acc[d] = static_cast<double>(b_ok[d]) / std::max(1, b_n[d]);
    m.b_overall = (m.b_d_acc[0] + m.b_d_acc[1] + m.b_d_acc[2]) / 3.0;
    m.b_d2_false = static_cast<double>(b_d2f) / std::max(1, b_n[1]);

    int a_ok[N_DOM]{}, a_n[N_DOM]{}, a_d2f = 0;
    double brier = 0.0;
    for (uint32_t idx : a_test) {
        int dom = ds.labels[idx] / 3;
        float probs[3]; pred_fn(&ds.img_zca[idx * D_IN], probs);
        int pred = argmax3(probs);
        a_n[dom]++;
        if (pred == dom) a_ok[dom]++;
        if (dom == 1 && pred == 0) a_d2f++;
        for (int c = 0; c < N_DOM; ++c) {
            float diff = probs[c] - ((c == dom) ? 1.0f : 0.0f);
            brier += static_cast<double>(diff * diff);
        }
    }
    for (int d = 0; d < N_DOM; ++d) m.a_d_acc[d] = static_cast<double>(a_ok[d]) / std::max(1, a_n[d]);
    m.a_overall = (m.a_d_acc[0] + m.a_d_acc[1] + m.a_d_acc[2]) / 3.0;
    m.a_d2_false = static_cast<double>(a_d2f) / std::max(1, a_n[1]);
    m.a_brier = brier / std::max<size_t>(1, a_test.size());
    return m;
}

int run_parity() {
    SCMultiHopCpuRef cpu;
    cpu.init(6001, 64, 64, 256);

    SCMultiHopCuda gpu;
    gpu.init(6001, 64, 64, 256);

    std::vector<float> x(D_IN);
    Rng rx(42);
    for (float& v : x) v = rx.normal_f() * 0.5f;

    CUDA_CHECK(cudaMemcpy(gpu.d_x_in, x.data(), D_IN * sizeof(float), cudaMemcpyHostToDevice));
    cpu.step_sheet(x.data(), 0.0f);
    gpu.step_sheet(true, true, 0.0f, false, false, -1.0f);
    std::vector<float> g_u(cpu.N_PA), g_a(cpu.N_PA), g_e(cpu.N_PA);
    CUDA_CHECK(cudaMemcpy(g_u.data(), gpu.d_u, cpu.N_PA * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_a.data(), gpu.d_a, cpu.N_PA * sizeof(float), cudaMemcpyDeviceToHost));
    double max_1_u = 0.0, max_1_a = 0.0;
    for (uint32_t i = 0; i < cpu.N_PA; ++i) {
        max_1_u = std::max(max_1_u, std::abs(static_cast<double>(cpu.u[i] - g_u[i])));
        max_1_a = std::max(max_1_a, std::abs(static_cast<double>(cpu.a[i] - g_a[i])));
    }

    for (int t = 1; t < 5; ++t) {
        cpu.step_sheet(x.data(), 0.0f);
        gpu.step_sheet(true, true, 0.0f, false, false, -1.0f);
    }
    for (int t = 0; t < 5; ++t) {
        cpu.step_sheet(nullptr, 0.06f);
        gpu.step_sheet(false, false, 0.06f, false, false, -1.0f);
    }

    CUDA_CHECK(cudaMemcpy(g_u.data(), gpu.d_u, cpu.N_PA * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_a.data(), gpu.d_a, cpu.N_PA * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_e.data(), gpu.d_e_pre, cpu.N_PA * sizeof(float), cudaMemcpyDeviceToHost));

    double max_u = 0.0, max_a = 0.0, max_e = 0.0;
    for (uint32_t i = 0; i < cpu.N_PA; ++i) {
        max_u = std::max(max_u, std::abs(static_cast<double>(cpu.u[i] - g_u[i])));
        max_a = std::max(max_a, std::abs(static_cast<double>(cpu.a[i] - g_a[i])));
        max_e = std::max(max_e, std::abs(static_cast<double>(cpu.e_pre[i] - g_e[i])));
    }
    bool finite_ok = gpu.full_state_finite_audit();
    bool pass = finite_ok && max_1_u <= 1e-6 && max_1_a <= 1e-6 && max_u <= 1e-4 && max_a <= 1e-4 && max_e <= 1e-4;
    std::printf("PARITY: 1step=(%.3e,%.3e) 10step=(%.3e,%.3e,%.3e) finite=%s -> %s\n",
                max_1_u, max_1_a, max_u, max_a, max_e, finite_ok ? "true" : "false", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));

    std::string mode = "run";
    uint32_t w_pa = 256;
    uint32_t h_pa = 256;
    uint32_t k_rec = 512;
    std::string data_path = "data/s4_clip_dataset.bin";
    std::string out_json = "out/s4_multihop_65k.json";
    std::vector<uint64_t> seeds = {6001, 6002, 6003, 6004};
    uint64_t seed_start = 0;
    uint32_t n_seeds = 0;
    bool has_explicit_seeds = false;

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        std::string v = argv[i + 1];
        if (k == "--mode") mode = v;
        else if (k == "--w-pa") w_pa = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--h-pa") h_pa = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--k-rec") k_rec = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--data-path") data_path = v;
        else if (k == "--out-json") out_json = v;
        else if (k == "--seed-start") seed_start = static_cast<uint64_t>(std::stoull(v));
        else if (k == "--n-seeds") n_seeds = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--seeds") {
            seeds.clear();
            std::stringstream ss(v);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) seeds.push_back(static_cast<uint64_t>(std::stoull(tok)));
            }
            has_explicit_seeds = true;
        }
    }
    if (!has_explicit_seeds && seed_start > 0 && n_seeds > 0) {
        seeds.clear();
        for (uint32_t i = 0; i < n_seeds; ++i) seeds.push_back(seed_start + i);
    }

    if (mode == "parity") {
        return run_parity();
    }

    auto t0 = std::chrono::steady_clock::now();
    Dataset ds;
    if (!ds.load(data_path)) {
        std::cerr << "Failed to load " << data_path << "\n";
        return 1;
    }

    const std::array<std::pair<TeacherMode, std::string>, 2> modes = {{
        {TeacherMode::MANIPULATED_CONTROL, "M1_MANIPULATED_CONTROL"},
        {TeacherMode::QWEN3_UNFILTERED, "M2_QWEN3_UNFILTERED"}
    }};

    SCMultiHopCuda eng;
    bool all_finite = true;

    std::ofstream jfs(out_json);
    if (!jfs) {
        std::cerr << "Failed to open output " << out_json << "\n";
        return 1;
    }

    jfs << "{\n  \"n_pa\": " << (w_pa * h_pa)
        << ", \"w_pa\": " << w_pa << ", \"h_pa\": " << h_pa
        << ", \"k_rec\": " << k_rec << ", \"backend\": \"cuda\""
        << ", \"idle_sw\": 0,\n  \"modes\": {\n";

    for (size_t mi = 0; mi < modes.size(); ++mi) {
        const auto& [tmode, mode_name] = modes[mi];
        std::vector<std::string> names = {
            "Passive-kNN(k=7)",
            "Recency-kNN(dec=0.85)",
            "Online-Linear(lr=0.02)",
            "Online-Linear(lr=0.15)",
            "Online-MLP(lr=0.02)",
            "Online-MLP(lr=0.12)",
            "SC-2Hop-INTACT_IDLE",
            "SC-2Hop-NO_IDLE",
            "SC-2Hop-ELAPSED_PASSIVE",
            "SC-2Hop-CONSOL_ONLY_NOWAVE",
            "SC-2Hop-SHAM_IDLE",
            "SC-2Hop-FREEZE_PLAST",
            "SC-2Hop-WEIGHT_TRANSPLANT"
        };
        std::vector<std::vector<MultiHopMetrics>> all_runs(names.size());

        for (uint64_t seed : seeds) {
            std::vector<ABTrial> ab;
            std::vector<BCTrial> p1, p2;
            std::vector<uint32_t> a_test, b_test;
            build_multihop_streams(ds, seed, tmode, ab, p1, p2, a_test, b_test);

            for (int idx_m = 0; idx_m < 2; ++idx_m) {
                PassiveKNN knn;
                knn.recency_decay = (idx_m == 0) ? 1.0f : 0.85f;
                uint64_t step = 0;
                for (const auto& tr : p1) knn.add(&ds.img_zca[tr.b_idx * D_IN], tr.target, step++);
                for (const auto& tr : p2) knn.add(&ds.img_zca[tr.b_idx * D_IN], tr.target, step++);
                all_runs[idx_m].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    knn.predict_probs(x, p, step);
                }));
            }

            for (int idx_m = 0; idx_m < 2; ++idx_m) {
                OnlineLinear lin(idx_m == 0 ? 0.02f : 0.15f, idx_m == 0 ? 1e-3f : 0.0f);
                for (const auto& tr : p1) lin.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
                for (const auto& tr : p2) lin.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
                all_runs[2 + idx_m].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    lin.predict_probs(x, p);
                }));
            }

            for (int idx_m = 0; idx_m < 2; ++idx_m) {
                OnlineMLP mlp; mlp.init(seed, idx_m == 0 ? 0.02f : 0.12f, idx_m == 0 ? 1e-3f : 0.0f);
                for (const auto& tr : p1) mlp.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
                for (const auto& tr : p2) mlp.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
                all_runs[4 + idx_m].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    std::vector<float> h; mlp.forward(x, h, p);
                }));
            }

            eng.init(seed, w_pa, h_pa, k_rec);
            for (const auto& tr : p1) {
                eng.learn_bc(&ds.img_zca[tr.b_idx * D_IN], tr.target, tr.is_teacher, false);
            }
            for (const auto& tr : ab) {
                eng.learn_ab_transition(&ds.img_zca[tr.a_idx * D_IN], &ds.img_zca[tr.b_idx * D_IN], false);
            }
            HostSnapshot snap_pre_p2;
            eng.save_snapshot(snap_pre_p2);

            for (const auto& tr : p2) {
                eng.learn_bc(&ds.img_zca[tr.b_idx * D_IN], tr.target, false, false);
            }
            HostSnapshot snap_base;
            eng.save_snapshot(snap_base);

            // Arm 6: INTACT_IDLE + Arm 12: WEIGHT_TRANSPLANT
            {
                eng.run_idle(T_IDLE_DEFAULT, SCMultiHopCuda::IdleMode::INTACT, false);
                all_finite &= eng.full_state_finite_audit();
                all_runs[6].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    eng.encode_input(x, true, 1.80f); eng.predict_probs(p);
                }));

                HostSnapshot snap_intact;
                eng.save_snapshot(snap_intact);
                eng.transplant_durable_from(snap_intact);
                all_finite &= eng.full_state_finite_audit();
                all_runs[12].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    eng.encode_input(x, true, 1.80f); eng.predict_probs(p);
                }));
            }

            // Arm 7: NO_IDLE
            {
                eng.load_snapshot(snap_base);
                eng.run_idle(0, SCMultiHopCuda::IdleMode::NO_IDLE, false);
                all_finite &= eng.full_state_finite_audit();
                all_runs[7].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    eng.encode_input(x, true, 1.80f); eng.predict_probs(p);
                }));
            }

            // Arm 8: ELAPSED_PASSIVE
            {
                eng.load_snapshot(snap_base);
                eng.run_idle(T_IDLE_DEFAULT, SCMultiHopCuda::IdleMode::ELAPSED_PASSIVE, false);
                all_finite &= eng.full_state_finite_audit();
                all_runs[8].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    eng.encode_input(x, true, 1.80f); eng.predict_probs(p);
                }));
            }

            // Arm 9: CONSOL_ONLY_NO_WAVE
            {
                eng.load_snapshot(snap_base);
                eng.run_idle(T_IDLE_DEFAULT, SCMultiHopCuda::IdleMode::CONSOL_ONLY_NO_WAVE, false);
                all_finite &= eng.full_state_finite_audit();
                all_runs[9].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    eng.encode_input(x, true, 1.80f); eng.predict_probs(p);
                }));
            }

            // Arm 10: SHAM_IDLE
            {
                eng.load_snapshot(snap_base);
                eng.run_idle(T_IDLE_DEFAULT, SCMultiHopCuda::IdleMode::SHAM_SCRAMBLED, false);
                all_finite &= eng.full_state_finite_audit();
                all_runs[10].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    eng.encode_input(x, true, 1.80f); eng.predict_probs(p);
                }));
            }

            // Arm 11: FREEZE_PLAST
            {
                eng.load_snapshot(snap_pre_p2);
                for (const auto& tr : p2) {
                    eng.learn_bc(&ds.img_zca[tr.b_idx * D_IN], tr.target, false, true);
                }
                eng.run_idle(T_IDLE_DEFAULT, SCMultiHopCuda::IdleMode::INTACT, true);
                all_finite &= eng.full_state_finite_audit();
                all_runs[11].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    eng.encode_input(x, true, 1.80f); eng.predict_probs(p);
                }));
            }
        }

        std::cout << "\n=== " << mode_name << " CUDA N_pa=" << (w_pa * h_pa)
                  << " K_rec=" << k_rec << " (" << seeds.size() << " seeds: "
                  << seeds.front() << ".." << seeds.back() << ") ===\n";
        std::cout << std::left << std::setw(28) << "Model"
                  << std::right << std::setw(8) << "B_All"
                  << std::setw(8) << "B_D2"
                  << std::setw(8) << "A_D1"
                  << std::setw(8) << "A_D2"
                  << std::setw(8) << "A_D3"
                  << std::setw(8) << "A_All"
                  << std::setw(8) << "A_D2F"
                  << std::setw(8) << "A_Bri"
                  << "\n";
        std::cout << std::string(92, '-') << "\n";

        jfs << "    \"" << mode_name << "\": {\n";
        for (size_t i = 0; i < names.size(); ++i) {
            double ba = 0, bd2 = 0, ad1 = 0, ad2 = 0, ad3 = 0, aa = 0, ad2f = 0, abr = 0;
            for (const auto& m : all_runs[i]) {
                ba += m.b_overall; bd2 += m.b_d_acc[1];
                ad1 += m.a_d_acc[0]; ad2 += m.a_d_acc[1]; ad3 += m.a_d_acc[2];
                aa += m.a_overall; ad2f += m.a_d2_false; abr += m.a_brier;
            }
            double n = static_cast<double>(all_runs[i].size());
            std::cout << std::left << std::setw(28) << names[i]
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(8) << (ba / n)
                      << std::setw(8) << (bd2 / n)
                      << std::setw(8) << (ad1 / n)
                      << std::setw(8) << (ad2 / n)
                      << std::setw(8) << (ad3 / n)
                      << std::setw(8) << (aa / n)
                      << std::setw(8) << (ad2f / n)
                      << std::setw(8) << (abr / n)
                      << "\n";
            jfs << "      \"" << names[i] << "\": {"
                << "\"b_all\": " << (ba / n) << ", \"b_d2\": " << (bd2 / n)
                << ", \"a_d1\": " << (ad1 / n) << ", \"a_d2\": " << (ad2 / n)
                << ", \"a_d3\": " << (ad3 / n) << ", \"a_all\": " << (aa / n)
                << ", \"a_d2f\": " << (ad2f / n) << ", \"a_brier\": " << (abr / n)
                << ", \"per_seed\": [";
            for (size_t si = 0; si < seeds.size(); ++si) {
                const auto& m = all_runs[i][si];
                jfs << "{\"seed\": " << seeds[si]
                    << ", \"b_all\": " << m.b_overall
                    << ", \"b_d2\": " << m.b_d_acc[1]
                    << ", \"a_d1\": " << m.a_d_acc[0]
                    << ", \"a_d2\": " << m.a_d_acc[1]
                    << ", \"a_d3\": " << m.a_d_acc[2]
                    << ", \"a_all\": " << m.a_overall
                    << ", \"a_d2f\": " << m.a_d2_false
                    << ", \"a_brier\": " << m.a_brier << "}";
                if (si + 1 < seeds.size()) jfs << ", ";
            }
            jfs << "]}";
            if (i + 1 < names.size()) jfs << ",";
            jfs << "\n";
        }
        jfs << "    }";
        if (mi + 1 < modes.size()) jfs << ",";
        jfs << "\n";
    }
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    jfs << "  },\n  \"finite_audit\": " << (all_finite ? "true" : "false")
        << ",\n  \"elapsed_sec\": " << elapsed << "\n}\n";
    std::cout << "\nfinite_audit=" << (all_finite ? "true" : "false") << " elapsed_sec=" << elapsed << "\n";
    return all_finite ? 0 : 1;
}
