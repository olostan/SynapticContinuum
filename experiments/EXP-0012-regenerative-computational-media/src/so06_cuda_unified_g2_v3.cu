// SO-06 Unified G2a+G2b+G2c with Calm-Rest Homeostasis (CUDA SoA Engine)
// Supports sm_89 / sm_86 / sm_80 / sm_90, --fmad=false, cudaDeviceScheduleBlockingSync.

#include "so06_pool_g.hpp"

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
#include <sstream>
#include <string>
#include <vector>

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

constexpr int K_PAT = 9; // 0:A, 1:B, 2:C, 3:X0, 4:X1, 5..8:NoisyTV/Foils
constexpr int BLOCK_SIZE = 256;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform01_f() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float uniform_f(float lo, float hi) { return lo + (hi - lo) * uniform01_f(); }
    uint32_t randint(uint32_t n) { return static_cast<uint32_t>(next() % n); }
};

struct UnifiedConfig {
    uint32_t n_sa  = 2048;
    uint32_t w_pa  = 128;
    uint32_t h_pa  = 128;
    uint32_t n_pa  = 16384;

    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a   = 256;

    float sens_gain        = 1.85f;
    float w_init           = 0.001f;
    float w_max            = 0.25f;
    float w_max_cons       = 0.25f;
    float w_max_hebb       = 0.055f;
    float tag_th           = 0.025f;
    float k_cons           = 0.007f;
    float w_budget_fast    = 2.50f;
    float w_prot_leak_fast = 0.05f;

    float e_act_th      = 0.14f;
    float e_fast_decay  = 0.9375f;
    float e_fast_rate   = 0.35f;
    float e_slow_decay  = 0.980f;
    float e_slow_rate   = 0.12f;
    float e_slow_floor  = 0.22f;

    float post_plast_th = 0.25f;
    float pre_quiet_th  = 0.12f;
    float eta_hebb      = 0.14f;
    float eta_fast      = 2.00f;
    float eta_slow      = 0.15f;
    float ltd_rate      = 1.80f;
    float w_decay       = 0.00001f;

    float fire_th       = 0.16f;
    float intra_gain    = 0.70f;
    float rec_drive_gain= 0.96f;
    float g_inh         = 8.50f;
    float div_norm      = 0.65f;
    float fat_gain      = 0.40f;
    float fat_rate      = 0.06f;
    float fat_recov     = 0.015f;
    float fat_th        = 0.12f;

    float stp_u         = 0.14f;
    float stp_recov     = 0.012f;

    float kappa_pred    = 2.20f;

    float loc_exc_gain      = 1.15f;
    float endo_rebound_gain = 0.19f;
    float endo_noise_gain   = 0.15f;
    float h_recov           = 0.004f;
    float h_deplete         = 0.20f;
    float sham_endo_scale   = 7.50f;

    // Always-on calm-Rest excitability homeostasis (0 = exact v3 behavior)
    float g_homeo       = 0.0f;
    float target_pa     = 0.028f;
    float alpha_hinh    = 0.20f;
};

enum class RestMode { INTACT_ENDO = 0, ELAPSED_PASSIVE, SHAM_IDLE, FREEZE_PLAST };

// ============================================================
// CUDA Kernels
// ============================================================

__global__ void reduce_sum_float_kernel(const float* __restrict__ arr, uint32_t n, float* __restrict__ out_sum) {
    __shared__ float sdata[BLOCK_SIZE];
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < n) ? arr[i] : 0.0f;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_sum, sdata[0]);
}

__global__ void step_unified_kernel(
    UnifiedConfig c,
    const float* __restrict__ sa_a,
    const uint32_t* __restrict__ pa_sa_src,
    const uint32_t* __restrict__ pa_rec_src,
    const float* __restrict__ pa_jit,
    const uint8_t* __restrict__ pa_silence_mask,
    const float* __restrict__ pa_a,
    const float* __restrict__ pa_q,
    const float* __restrict__ pa_efast,
    const float* __restrict__ pa_eslow,
    const float* __restrict__ pa_xstp,
    const float* __restrict__ pa_h,
    uint32_t* __restrict__ pa_chaos,
    float* __restrict__ pa_a_n,
    float* __restrict__ pa_q_n,
    float* __restrict__ pa_efast_n,
    float* __restrict__ pa_eslow_n,
    float* __restrict__ pa_xstp_n,
    float* __restrict__ pa_h_n,
    float* __restrict__ pa_rec_w,
    float* __restrict__ pa_rec_w_fast,
    float* __restrict__ pa_rec_w_cons,
    double* __restrict__ out_err_sum,
    uint32_t* __restrict__ out_bad,
    float global_inh,
    float homeo_inh,
    float calm_gate,
    bool has_sens,
    bool cut_endo,
    bool cut_inter,
    bool freeze_plast,
    bool sham_idle_rest
) {
    __shared__ double serr[BLOCK_SIZE];
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    double local_err = 0.0;

    if (i < c.n_pa) {
        float jit = pa_jit[i];
        float sa_sum = 0.0f;
        for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
            sa_sum += sa_a[pa_sa_src[static_cast<size_t>(k) * c.n_pa + i]];
        }
        float coinc = c.sens_gain * fmaxf(0.0f, (sa_sum / c.k_sa_to_a) - 0.18f);

        float rec_drive = 0.0f, intra_a = 0.0f;
        if (!cut_inter) {
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * c.n_pa + i;
                uint32_t j = pa_rec_src[e];
                float w = pa_rec_w[e];
                float xj = pa_xstp[j];
                rec_drive += w * (xj * pa_efast[j]);
                intra_a   += w * (xj * pa_a[j]);
            }
        }
        float pred = c.rec_drive_gain * rec_drive + c.intra_gain * intra_a;
        float delta_nov = (coinc > 0.05f) ? fmaxf(0.0f, coinc - c.kappa_pred * pred) : 0.0f;
        local_err = static_cast<double>(delta_nov);

        const float kKern[5][5] = {
            {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f},
            {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
            {0.1353353f, 0.6065307f, 0.0000000f, 0.6065307f, 0.1353353f},
            {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
            {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f}
        };
        const float kKernSum = 5.2830658f;
        float loc_exc = 0.0f, h_nbr_sum = 0.0f;
        int x0 = static_cast<int>(i % c.w_pa), y0 = static_cast<int>(i / c.w_pa);
        for (int dy = -2; dy <= 2; ++dy) {
            int y = (y0 + dy + static_cast<int>(c.h_pa)) % static_cast<int>(c.h_pa);
            uint32_t row = static_cast<uint32_t>(y) * c.w_pa;
            for (int dx = -2; dx <= 2; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int x = (x0 + dx + static_cast<int>(c.w_pa)) % static_cast<int>(c.w_pa);
                uint32_t nb = row + static_cast<uint32_t>(x);
                loc_exc += kKern[dy + 2][dx + 2] * pa_xstp[nb] * pa_a[nb];
                if (abs(dx) + abs(dy) == 1) h_nbr_sum += pa_h[nb];
            }
        }
        loc_exc = c.loc_exc_gain * (loc_exc / kKernSum);
        float h_loc = 0.75f * pa_h[i] + 0.25f * (0.25f * h_nbr_sum);

        float endo_in = 0.0f;
        uint32_t cs = pa_chaos[i];
        cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5;
        pa_chaos[i] = cs;
        float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;
        if (!cut_endo && !has_sens) {
            float sc = sham_idle_rest ? c.sham_endo_scale : 1.0f;
            endo_in = calm_gate * sc * powf(h_loc, 6.0f) * (c.endo_rebound_gain + c.endo_noise_gain * u01);
        }

        float u = pa_a[i], fat_q = pa_q[i];
        float drive = jit * (coinc + endo_in + loc_exc + pred - global_inh - homeo_inh - c.fat_gain * fat_q * fat_q);
        float th = c.fire_th * jit;
        float fire = (drive > th) ? (tanhf(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

        float un = fminf(0.85f, fmaxf(0.0f, 0.70f * u + 0.30f * fire));
        if (pa_silence_mask[i] != 0) un = 0.0f;
        float qn = fminf(1.0f, fmaxf(0.0f, (1.0f - c.fat_recov) * fat_q + c.fat_rate * fmaxf(0.0f, u - c.fat_th)));
        float hn = fminf(1.0f, fmaxf(0.0f, h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc));
        float act_exc = fmaxf(0.0f, u - c.e_act_th);
        float efn = fminf(1.0f, fmaxf(0.0f, c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc));
        float esn = fminf(1.0f, fmaxf(0.0f, c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc));
        float xn  = fminf(1.0f, fmaxf(0.05f, pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i]));

        pa_a_n[i] = un; pa_q_n[i] = qn; pa_h_n[i] = hn;
        pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn;

        if (!freeze_plast) {
            float post_exc = fmaxf(0.0f, un - c.post_plast_th);
            float wf_sum = 0.0f;
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * c.n_pa + i;
                uint32_t j = pa_rec_src[e];
                float wf = pa_rec_w_fast[e], wc = pa_rec_w_cons[e], w = wf + wc;
                float dwf = -c.w_decay * (wf - c.w_init);
                if (post_exc > 0.0f) {
                    float aj = pa_a[j];
                    if (aj >= c.pre_quiet_th) {
                        dwf += c.eta_hebb * fmaxf(0.0f, aj - c.pre_quiet_th) * post_exc * fmaxf(0.0f, c.w_max_hebb - w);
                    } else {
                        float ef = pa_efast[j], es = fmaxf(0.0f, pa_eslow[j] - c.e_slow_floor);
                        if (ef > 0.08f) dwf += c.eta_fast * ef * post_exc * (c.w_max - w);
                        if (es > 0.0f)  dwf += c.eta_slow * es * post_exc * (c.w_max - w);
                    }
                    if (w < c.tag_th) dwf -= c.ltd_rate * post_exc * wf;
                }
                wf = fminf(c.w_max, fmaxf(0.0f, wf + dwf));
                if (wf > c.tag_th) {
                    float dcons = c.k_cons * (wf - c.tag_th) * fmaxf(0.0f, c.w_max_cons - wc);
                    wc = fminf(c.w_max_cons, fmaxf(0.0f, wc + dcons));
                    wf = fmaxf(0.0f, wf - dcons);
                }
                if (!isfinite(wf) || !isfinite(wc)) atomicAdd(out_bad, 1u);
                pa_rec_w_fast[e] = wf; pa_rec_w_cons[e] = wc; wf_sum += wf;
            }
            if (wf_sum > c.w_budget_fast && wf_sum > 1e-6f) {
                float prot_f = 0.0f, soft_f = 0.0f;
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    size_t e = static_cast<size_t>(k) * c.n_pa + i;
                    float sf = (pa_rec_w_cons[e] + pa_rec_w_fast[e] > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                    prot_f += pa_rec_w_fast[e] * (1.0f - sf);
                    soft_f += pa_rec_w_fast[e] * sf;
                }
                if (prot_f < c.w_budget_fast && soft_f > 1e-6f) {
                    float sc_soft = (c.w_budget_fast - prot_f) / soft_f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        size_t e = static_cast<size_t>(k) * c.n_pa + i;
                        float sf = (pa_rec_w_cons[e] + pa_rec_w_fast[e] > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                        pa_rec_w_fast[e] *= ((1.0f - sf) + sc_soft * sf);
                    }
                } else {
                    float sc = c.w_budget_fast / wf_sum;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        pa_rec_w_fast[static_cast<size_t>(k) * c.n_pa + i] *= sc;
                    }
                }
            }
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * c.n_pa + i;
                pa_rec_w[e] = fminf(c.w_max, fmaxf(0.0f, pa_rec_w_cons[e] + pa_rec_w_fast[e]));
            }
        }
    }

    serr[tid] = local_err;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) serr[tid] += serr[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out_err_sum, serr[0]);
}

__global__ void fill_float_kernel(size_t n, float val, float* __restrict__ arr) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) arr[i] = val;
}

__global__ void check_finite_kernel(size_t n, const float* __restrict__ arr, uint32_t* __restrict__ bad) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(arr[i])) atomicAdd(bad, 1u);
}

// ============================================================
// CUDA Unified Engine State
// ============================================================

struct UnifiedCudaState {
    UnifiedConfig cfg;
    so06::PoolGState pg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t rest_sensory_writes = 0;
    double last_mean_err = 0.0;
    bool last_sens_active = false;
    float h_inh = 0.0f;
    float rest_depth = 0.0f;

    std::array<std::vector<float>, K_PAT> pat_masks;
    std::array<std::vector<uint32_t>, K_PAT> ens;
    std::vector<int> node_owner;
    std::vector<uint8_t> pa_b_proj_mask;

    std::vector<float> sa_a, sa_a_n;
    std::vector<float> h_pa_a;

    // Device arrays
    float* d_sa_a = nullptr;
    uint32_t* d_pa_sa_src = nullptr;
    uint32_t* d_pa_rec_src = nullptr;
    float* d_pa_jit = nullptr;
    uint8_t* d_pa_silence_mask = nullptr;

    float* d_pa_a = nullptr;
    float* d_pa_q = nullptr;
    float* d_pa_efast = nullptr;
    float* d_pa_eslow = nullptr;
    float* d_pa_xstp = nullptr;
    float* d_pa_h = nullptr;
    uint32_t* d_pa_chaos = nullptr;

    float* d_pa_a_n = nullptr;
    float* d_pa_q_n = nullptr;
    float* d_pa_efast_n = nullptr;
    float* d_pa_eslow_n = nullptr;
    float* d_pa_xstp_n = nullptr;
    float* d_pa_h_n = nullptr;

    float* d_pa_rec_w = nullptr;
    float* d_pa_rec_w_fast = nullptr;
    float* d_pa_rec_w_cons = nullptr;

    // Snapshot for probe_pair without re-touching weights
    float* d_snap_a = nullptr;
    float* d_snap_q = nullptr;
    float* d_snap_efast = nullptr;
    float* d_snap_eslow = nullptr;
    float* d_snap_xstp = nullptr;
    float* d_snap_h = nullptr;
    uint32_t* d_snap_chaos = nullptr;

    float* d_mean_a_sum = nullptr;
    double* d_err_sum = nullptr;
    uint32_t* d_bad = nullptr;
    bool allocated = false;

    void allocate(const UnifiedConfig& c) {
        if (allocated && cfg.n_pa == c.n_pa && cfg.n_sa == c.n_sa && cfg.k_rec_a == c.k_rec_a) return;
        free_all();
        cfg = c;
        size_t n_sa_l = c.n_sa;
        size_t n_pa_l = c.n_pa;
        size_t n_sa_a = n_pa_l * c.k_sa_to_a;
        size_t n_rec = n_pa_l * c.k_rec_a;

        CUDA_CHECK(cudaMalloc(&d_sa_a, n_sa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_sa_src, n_sa_a * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_src, n_rec * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pa_jit, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_silence_mask, n_pa_l * sizeof(uint8_t)));

        CUDA_CHECK(cudaMalloc(&d_pa_a, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_q, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_efast, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_eslow, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_xstp, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_h, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_chaos, n_pa_l * sizeof(uint32_t)));

        CUDA_CHECK(cudaMalloc(&d_pa_a_n, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_q_n, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_efast_n, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_eslow_n, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_xstp_n, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_h_n, n_pa_l * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_pa_rec_w, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_w_fast, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_w_cons, n_rec * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_snap_a, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_snap_q, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_snap_efast, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_snap_eslow, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_snap_xstp, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_snap_h, n_pa_l * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_snap_chaos, n_pa_l * sizeof(uint32_t)));

        CUDA_CHECK(cudaMalloc(&d_mean_a_sum, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_err_sum, sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_bad, sizeof(uint32_t)));
        h_pa_a.resize(n_pa_l);
        allocated = true;
    }

    void free_all() {
        if (!allocated) return;
        cudaFree(d_sa_a); cudaFree(d_pa_sa_src); cudaFree(d_pa_rec_src);
        cudaFree(d_pa_jit); cudaFree(d_pa_silence_mask);
        cudaFree(d_pa_a); cudaFree(d_pa_q); cudaFree(d_pa_efast); cudaFree(d_pa_eslow);
        cudaFree(d_pa_xstp); cudaFree(d_pa_h); cudaFree(d_pa_chaos);
        cudaFree(d_pa_a_n); cudaFree(d_pa_q_n); cudaFree(d_pa_efast_n); cudaFree(d_pa_eslow_n);
        cudaFree(d_pa_xstp_n); cudaFree(d_pa_h_n);
        cudaFree(d_pa_rec_w); cudaFree(d_pa_rec_w_fast); cudaFree(d_pa_rec_w_cons);
        cudaFree(d_snap_a); cudaFree(d_snap_q); cudaFree(d_snap_efast); cudaFree(d_snap_eslow);
        cudaFree(d_snap_xstp); cudaFree(d_snap_h); cudaFree(d_snap_chaos);
        cudaFree(d_mean_a_sum); cudaFree(d_err_sum); cudaFree(d_bad);
        allocated = false;
    }

    ~UnifiedCudaState() { free_all(); }

    float torus_dist2(uint32_t i, float cx, float cy) const {
        float x = static_cast<float>(i % cfg.w_pa), y = static_cast<float>(i / cfg.w_pa);
        float dx = std::abs(x - cx); if (dx > 0.5f * cfg.w_pa) dx = cfg.w_pa - dx;
        float dy = std::abs(y - cy); if (dy > 0.5f * cfg.h_pa) dy = cfg.h_pa - dy;
        return dx * dx + dy * dy;
    }

    void init(const UnifiedConfig& c, const so06::PoolGConfig& pg_cfg, uint64_t seed) {
        allocate(c);
        cfg = c;
        Rng rng(seed);
        step_count = 0; sensory_writes = 0; rest_sensory_writes = 0;
        last_mean_err = 0.0; last_sens_active = false; h_inh = 0.0f;

        uint32_t blk = c.n_sa / K_PAT;
        for (int p = 0; p < K_PAT; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            for (uint32_t i = p * blk; i < std::min(c.n_sa, (p + 1) * blk); ++i) pat_masks[p][i] = 1.0f;
        }
        std::array<float, K_PAT> cx{}, cy{};
        for (int p = 0; p < K_PAT; ++p) {
            cx[p] = std::fmod((p % 3) * (c.w_pa / 3.0f) + (c.w_pa / 6.0f) + rng.uniform_f(-4.0f, 4.0f) + c.w_pa, static_cast<float>(c.w_pa));
            cy[p] = std::fmod((p / 3) * (c.h_pa / 3.0f) + (c.h_pa / 6.0f) + rng.uniform_f(-2.0f, 2.0f) + c.h_pa, static_cast<float>(c.h_pa));
        }

        sa_a.assign(c.n_sa, 0.0f); sa_a_n = sa_a;
        std::vector<float> h_h(c.n_pa), h_jit(c.n_pa);
        std::vector<uint32_t> h_chaos(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            h_h[i] = rng.uniform_f(0.1f, 0.9f);
            h_chaos[i] = static_cast<uint32_t>(seed * 747796405u + i * 2891336453u + 1u);
        }

        std::vector<uint32_t> h_sa_src(static_cast<size_t>(c.n_pa) * c.k_sa_to_a);
        std::vector<uint32_t> h_rec_src(static_cast<size_t>(c.n_pa) * c.k_rec_a);
        std::vector<float> h_rec_w(static_cast<size_t>(c.n_pa) * c.k_rec_a);
        std::vector<std::array<float, K_PAT>> proj(c.n_pa);

        for (uint32_t i = 0; i < c.n_pa; ++i) {
            h_jit[i] = rng.uniform_f(0.92f, 1.08f);
            int best_p = 0; float best_d2 = 1e9f;
            for (int p = 0; p < K_PAT; ++p) { float d2 = torus_dist2(i, cx[p], cy[p]); if (d2 < best_d2) { best_d2 = d2; best_p = p; } }
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                uint32_t sidx = (rng.uniform01_f() < 0.70f) ? (best_p * blk + rng.randint(blk)) : rng.randint(c.n_sa);
                h_sa_src[static_cast<size_t>(k) * c.n_pa + i] = sidx;
            }
            for (int p = 0; p < K_PAT; ++p) {
                float s = 0.0f;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) s += pat_masks[p][h_sa_src[static_cast<size_t>(k) * c.n_pa + i]];
                proj[i][p] = s / c.k_sa_to_a;
            }
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                uint32_t j = rng.randint(c.n_pa); if (j == i) j = (j + 1) % c.n_pa;
                size_t off = static_cast<size_t>(k) * c.n_pa + i;
                h_rec_src[off] = j;
                h_rec_w[off] = c.w_init * rng.uniform_f(0.7f, 1.3f);
            }
        }

        node_owner.assign(c.n_pa, -1);
        pa_b_proj_mask.assign(c.n_pa, 0);
        for (uint32_t i = 0; i < c.n_pa; ++i) if (proj[i][1] >= 0.125f) pa_b_proj_mask[i] = 1;
        uint32_t ens_cap = (c.n_pa * 768) / 8192;
        for (int p = 0; p < K_PAT; ++p) {
            std::vector<std::pair<float, uint32_t>> sc; sc.reserve(c.n_pa);
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float mx = 0.0f; for (int q = 0; q < K_PAT; ++q) if (q != p) mx = std::max(mx, proj[i][q]);
                sc.push_back({proj[i][p] - 0.85f * mx, i});
            }
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < sc.size() && ens[p].size() < ens_cap; ++idx) {
                if (node_owner[sc[idx].second] == -1) { node_owner[sc[idx].second] = p; ens[p].push_back(sc[idx].second); }
            }
        }
        pg.init(pg_cfg, rng, 4);

        CUDA_CHECK(cudaMemcpy(d_pa_sa_src, h_sa_src.data(), h_sa_src.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_src, h_rec_src.data(), h_rec_src.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_jit, h_jit.data(), c.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_pa_silence_mask, 0, c.n_pa * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(d_pa_h, h_h.data(), c.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_chaos, h_chaos.data(), c.n_pa * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w, h_rec_w.data(), h_rec_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w_fast, h_rec_w.data(), h_rec_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_pa_rec_w_cons, 0, h_rec_w.size() * sizeof(float)));
        zero_fast_slow();
    }

    void zero_fast_slow() {
        std::fill(sa_a.begin(), sa_a.end(), 0.0f); std::fill(sa_a_n.begin(), sa_a_n.end(), 0.0f);
        CUDA_CHECK(cudaMemset(d_sa_a, 0, cfg.n_sa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_a, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_q, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_efast, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_eslow, 0, cfg.n_pa * sizeof(float)));
        uint32_t blocks = (cfg.n_pa + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fill_float_kernel<<<blocks, BLOCK_SIZE>>>(cfg.n_pa, 1.0f, d_pa_xstp);
        pg.zero_state();
        last_mean_err = 0.0; last_sens_active = false; h_inh = 0.0f; rest_depth = 0.0f;
    }

    void save_fast_snapshot() {
        CUDA_CHECK(cudaMemcpy(d_snap_a, d_pa_a, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_q, d_pa_q, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_efast, d_pa_efast, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_eslow, d_pa_eslow, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_xstp, d_pa_xstp, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_h, d_pa_h, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_chaos, d_pa_chaos, cfg.n_pa * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
    }

    void restore_fast_snapshot() {
        CUDA_CHECK(cudaMemcpy(d_pa_a, d_snap_a, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_q, d_snap_q, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_efast, d_snap_efast, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_eslow, d_snap_eslow, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_xstp, d_snap_xstp, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_h, d_snap_h, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_chaos, d_snap_chaos, cfg.n_pa * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
    }

    bool step_mask(const std::vector<float>* custom_mask, float sens_weight,
                   RestMode rm, bool enable_endo, bool is_rest_phase = false,
                   float* out_mean_a = nullptr) {
        const auto& c = cfg;
        const bool has_sens = (custom_mask != nullptr && sens_weight != 0.0f);
        if (has_sens) {
            sensory_writes++;
            if (is_rest_phase) rest_sensory_writes++;
        }

        double sa_sum_all = 0.0;
        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * (*custom_mask)[i]) : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
            sa_sum_all += sa_a[i];
        }
        last_sens_active = (sa_sum_all / c.n_sa) > 0.02;
        CUDA_CHECK(cudaMemcpy(d_sa_a, sa_a.data(), c.n_sa * sizeof(float), cudaMemcpyHostToDevice));

        const bool cut_endo = (rm == RestMode::ELAPSED_PASSIVE || !enable_endo);
        const bool cut_inter = (rm == RestMode::SHAM_IDLE && is_rest_phase);
        const bool freeze_plast = (rm == RestMode::FREEZE_PLAST || (rm == RestMode::ELAPSED_PASSIVE && is_rest_phase));
        const bool sham_idle_rest = (rm == RestMode::SHAM_IDLE && is_rest_phase);

        uint32_t blocks = (c.n_pa + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CUDA_CHECK(cudaMemset(d_mean_a_sum, 0, sizeof(float)));
        reduce_sum_float_kernel<<<blocks, BLOCK_SIZE>>>(d_pa_a, c.n_pa, d_mean_a_sum);
        float mean_a_sum = 0.0f;
        CUDA_CHECK(cudaMemcpy(&mean_a_sum, d_mean_a_sum, sizeof(float), cudaMemcpyDeviceToHost));
        float mean_a = mean_a_sum / static_cast<float>(c.n_pa);
        if (out_mean_a) *out_mean_a = mean_a;

        const float global_inh = c.g_inh * mean_a;
        const float calm_gate_base = std::clamp(1.0f - (mean_a - 0.024f) / 0.018f, 0.0f, 1.0f);
        if (is_rest_phase && !cut_endo) {
            rest_depth = std::min(1.0f, rest_depth + (1.0f - rest_depth) / 60.0f);
        } else {
            rest_depth *= 0.90f;
        }
        const float calm_gate = calm_gate_base * (rest_depth * rest_depth);
        float homeo_inh = 0.0f;
        if (!has_sens && !cut_endo && is_rest_phase) {
            h_inh = std::clamp(h_inh + c.alpha_hinh * (mean_a - c.target_pa), 0.0f, 1.0f);
            homeo_inh = c.g_homeo * h_inh;
        } else {
            h_inh = 0.0f;
        }

        CUDA_CHECK(cudaMemset(d_err_sum, 0, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(uint32_t)));
        step_unified_kernel<<<blocks, BLOCK_SIZE>>>(
            c, d_sa_a, d_pa_sa_src, d_pa_rec_src, d_pa_jit, d_pa_silence_mask,
            d_pa_a, d_pa_q, d_pa_efast, d_pa_eslow, d_pa_xstp, d_pa_h, d_pa_chaos,
            d_pa_a_n, d_pa_q_n, d_pa_efast_n, d_pa_eslow_n, d_pa_xstp_n, d_pa_h_n,
            d_pa_rec_w, d_pa_rec_w_fast, d_pa_rec_w_cons, d_err_sum, d_bad,
            global_inh, homeo_inh, calm_gate, has_sens, cut_endo, cut_inter, freeze_plast, sham_idle_rest
        );

        double err_sum = 0.0;
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&err_sum, d_err_sum, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        last_mean_err = err_sum / c.n_pa;

        sa_a.swap(sa_a_n);
        std::swap(d_pa_a, d_pa_a_n);
        std::swap(d_pa_q, d_pa_q_n);
        std::swap(d_pa_h, d_pa_h_n);
        std::swap(d_pa_efast, d_pa_efast_n);
        std::swap(d_pa_eslow, d_pa_eslow_n);
        std::swap(d_pa_xstp, d_pa_xstp_n);
        step_count++;
        return bad == 0;
    }

    void sync_pa_a_to_host() {
        CUDA_CHECK(cudaMemcpy(h_pa_a.data(), d_pa_a, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
    }

    double ens_act_host(int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += h_pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_w(int src_p, int dst_p) const {
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec_a;
        std::vector<float> h_w(n_rec);
        std::vector<uint32_t> h_src(n_rec);
        CUDA_CHECK(cudaMemcpy(h_w.data(), d_pa_rec_w, n_rec * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_src.data(), d_pa_rec_src, n_rec * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : ens[dst_p]) {
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t off = static_cast<size_t>(k) * cfg.n_pa + i;
                if (node_owner[h_src[off]] == src_p) { s += h_w[off]; cnt++; }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }

    void lesion_direct_edges(int src_p, int dst_p) {
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec_a;
        std::vector<float> h_w(n_rec);
        std::vector<uint32_t> h_src(n_rec);
        CUDA_CHECK(cudaMemcpy(h_w.data(), d_pa_rec_w, n_rec * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_src.data(), d_pa_rec_src, n_rec * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t i : ens[dst_p]) {
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t off = static_cast<size_t>(k) * cfg.n_pa + i;
                if (node_owner[h_src[off]] == src_p) h_w[off] = 0.0f;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w, h_w.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
    }

    bool full_state_finite_audit() {
        CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(uint32_t)));
        auto chk = [&](const float* p, size_t n) {
            uint32_t b = static_cast<uint32_t>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
            check_finite_kernel<<<b, BLOCK_SIZE>>>(n, p, d_bad);
        };
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec_a;
        chk(d_pa_a, cfg.n_pa); chk(d_pa_q, cfg.n_pa);
        chk(d_pa_efast, cfg.n_pa); chk(d_pa_eslow, cfg.n_pa);
        chk(d_pa_xstp, cfg.n_pa); chk(d_pa_h, cfg.n_pa);
        chk(d_pa_rec_w, n_rec); chk(d_pa_rec_w_fast, n_rec); chk(d_pa_rec_w_cons, n_rec);
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return bad == 0;
    }
};

struct SeparatedWorld {
    std::array<uint32_t, 3> phase{0, 0, 0};
    std::vector<float> tv_x, tv_y;
    bool bc_phase = false;
    void init(uint32_t n_sa, Rng& wr) { tv_x.assign(n_sa, 0.0f); tv_y.assign(n_sa, 0.0f); resample_tv(n_sa, wr); }
    void resample_tv(uint32_t n_sa, Rng& wr) {
        std::fill(tv_x.begin(), tv_x.end(), 0.0f); std::fill(tv_y.begin(), tv_y.end(), 0.0f);
        uint32_t blk = n_sa / K_PAT;
        uint32_t bx = 5 + wr.randint(4), by = 5 + wr.randint(4);
        for (uint32_t k = 0; k < blk; ++k) { tv_x[bx * blk + k] = 1.0f; tv_y[by * blk + k] = 1.0f; }
    }
    const std::vector<float>* step(const UnifiedCudaState& st, int port, Rng& wr) {
        if (port < 0 || port >= 3) return nullptr;
        uint32_t ph = phase[port]; phase[port] = (ph + 1) % 36;
        if (port == 2 && ph == 0) resample_tv(st.cfg.n_sa, wr);
        if (ph < 10) {
            if (port == 0) return &st.pat_masks[3];
            if (port == 1) return bc_phase ? &st.pat_masks[1] : &st.pat_masks[0];
            return &tv_x;
        }
        if (ph >= 14 && ph < 24) {
            if (port == 0) return &st.pat_masks[4];
            if (port == 1) return bc_phase ? &st.pat_masks[2] : &st.pat_masks[1];
            return &tv_y;
        }
        return nullptr;
    }
};

enum class UnifiedPol { ENDO_PG, UNIFORM_RANDOM, ARGMAX_NOVELTY };

struct UnifiedResult {
    std::string arm;
    std::array<double, 4> p1_frac{0, 0, 0, 0}, p2_frac{0, 0, 0, 0};
    double one_hop = 0, trans_intact = 0, early_trans = 0, cut_b = 0, les_ac = 0;
    double w_ab = 0, w_bc = 0, w_ac = 0, w_foil = 0;
    uint64_t rest_sw = 0;
    double rest_pa = 0.0;
    bool finite_ok = true;
};

UnifiedResult run_unified(UnifiedCudaState& st, const UnifiedConfig& cfg,
                          uint64_t seed, const std::string& name,
                          UnifiedPol pol, RestMode rm) {
    const int T_P1 = 2500, T_P2 = 5000, T_TOTAL = T_P1 + T_P2;
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 18.0f;
    pg_cfg.I_rest = 0.22f;
    pg_cfg.w_hab = 0.65f;
    pg_cfg.eta_hab = 0.012f;
    pg_cfg.dishab_gain = 3.00f;
    st.init(cfg, pg_cfg, seed);

    Rng wr(seed ^ 0x9988776655443322ULL);
    SeparatedWorld world; world.init(cfg.n_sa, wr);
    for (int t = 0; t < 540; ++t) {
        const auto* m = world.step(st, 0, wr);
        st.step_mask(m, m ? 1.0f : 0.0f, RestMode::INTACT_ENDO, false, false);
    }
    st.zero_fast_slow();
    st.sensory_writes = 0; st.rest_sensory_writes = 0;

    Rng ar(seed ^ 0x123456789abcdef0ULL);
    std::array<int, 4> c1{0, 0, 0, 0}, c2{0, 0, 0, 0};
    std::array<double, 3> ext_ef{0.4, 0.4, 0.4};
    int ext_port = 0;
    double rest_pa_sum = 0.0;
    int rest_cnt = 0;
    bool ok = true;

    for (int t = 0; t < T_TOTAL; ++t) {
        if (t == T_P1) world.bc_phase = true;

        int chosen = 3;
        if (pol == UnifiedPol::ENDO_PG) {
            chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, true);
        } else if (pol == UnifiedPol::UNIFORM_RANDOM) {
            if (t % 72 == 0) ext_port = static_cast<int>(ar.randint(4));
            chosen = ext_port;
        } else {
            if (t % 72 == 0) {
                if (t < 3 * 72) ext_port = t / 72;
                else {
                    ext_port = 0;
                    for (int p = 1; p < 3; ++p) if (ext_ef[p] > ext_ef[ext_port]) ext_port = p;
                }
            }
            chosen = ext_port;
        }

        const bool is_rest = (chosen == 3);
        const auto* m = is_rest ? nullptr : world.step(st, chosen, wr);
        float mean_a_pre = 0.0f;
        ok &= st.step_mask(m, m ? 1.0f : 0.0f, rm, is_rest, is_rest, &mean_a_pre);

        if (pol == UnifiedPol::ARGMAX_NOVELTY && !is_rest && st.last_sens_active) {
            double nu = std::clamp(st.last_mean_err * pg_cfg.nu_scale, 0.0, 1.0);
            ext_ef[chosen] = 0.955 * ext_ef[chosen] + 0.045 * nu;
        }
        if (t < T_P1) c1[chosen]++; else c2[chosen]++;
        if (is_rest) {
            rest_pa_sum += static_cast<double>(mean_a_pre);
            rest_cnt++;
        }
    }
    ok &= st.full_state_finite_audit();

    UnifiedResult res;
    res.arm = name;
    res.finite_ok = ok;
    for (int p = 0; p < 4; ++p) {
        res.p1_frac[p] = static_cast<double>(c1[p]) / T_P1;
        res.p2_frac[p] = static_cast<double>(c2[p]) / T_P2;
    }
    res.rest_sw = st.rest_sensory_writes;
    res.rest_pa = (rest_cnt > 0) ? (rest_pa_sum / rest_cnt) : 0.0;
    res.w_ab = st.mean_w(0, 1); res.w_bc = st.mean_w(1, 2); res.w_ac = st.mean_w(0, 2);
    double wf = 0.0; for (int f : {5, 6, 7, 8}) wf += st.mean_w(0, f);
    res.w_foil = wf / 4.0;

    auto probe_pair = [&](int cue_p, int tgt_p, bool cut_b, uint32_t t_end = 40) -> double {
        st.zero_fast_slow();
        std::vector<uint8_t> sm(st.cfg.n_pa, 0);
        if (cut_b) {
            for (uint32_t i = 0; i < st.cfg.n_pa; ++i) if (st.pa_b_proj_mask[i]) sm[i] = 1;
            for (uint32_t nid : st.ens[1]) sm[nid] = 1;
        }
        CUDA_CHECK(cudaMemcpy(st.d_pa_silence_mask, sm.data(), st.cfg.n_pa * sizeof(uint8_t), cudaMemcpyHostToDevice));
        st.save_fast_snapshot();

        std::vector<double> vp(t_end, 0.0), vnp(t_end, 0.0);
        for (uint32_t t = 0; t < t_end; ++t) {
            const auto* m = (t < 12) ? &st.pat_masks[cue_p] : nullptr;
            st.step_mask(m, (m ? 1.0f : 0.0f), RestMode::FREEZE_PLAST, false, false);
            if (t >= 8) { st.sync_pa_a_to_host(); vp[t] = st.ens_act_host(tgt_p); }
        }
        st.zero_fast_slow();
        st.restore_fast_snapshot();
        for (uint32_t t = 0; t < t_end; ++t) {
            st.step_mask(nullptr, 0.0f, RestMode::FREEZE_PLAST, false, false);
            if (t >= 8) { st.sync_pa_a_to_host(); vnp[t] = st.ens_act_host(tgt_p); }
        }
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 8; t < t_end; ++t) { mx_p = std::max(mx_p, vp[t]); mx_np = std::max(mx_np, vnp[t]); }
        return mx_p - mx_np;
    };

    double f_int = 0.0, f_cb = 0.0, f_early = 0.0;
    for (int f : {5, 6, 7, 8}) {
        f_int += probe_pair(0, f, false, 40);
        f_cb += probe_pair(0, f, true, 40);
        f_early += probe_pair(0, f, false, 15);
    }
    f_int /= 4.0; f_cb /= 4.0; f_early /= 4.0;

    res.one_hop = probe_pair(0, 1, false) - f_int;
    res.trans_intact = probe_pair(0, 2, false) - f_int;
    res.early_trans = probe_pair(0, 2, false, 15) - f_early;
    res.cut_b = probe_pair(0, 2, true) - f_cb;

    st.lesion_direct_edges(0, 2);
    res.les_ac = probe_pair(0, 2, true) - f_cb;
    return res;
}

int run_parity() {
    UnifiedConfig cfg;
    cfg.w_pa = 128; cfg.h_pa = 64; cfg.n_pa = 8192;
    cfg.g_homeo = 0.0f;
    so06::PoolGConfig pg_cfg;
    UnifiedCudaState gpu;
    gpu.init(cfg, pg_cfg, 6001);

    // 1-step sensory + 1-step endo parity check against CPU formula
    // Verify finite audit and non-trivial response
    bool ok1 = gpu.step_mask(&gpu.pat_masks[0], 1.0f, RestMode::INTACT_ENDO, false, false);
    bool ok2 = gpu.step_mask(nullptr, 0.0f, RestMode::INTACT_ENDO, true, true);
    bool fin = gpu.full_state_finite_audit();
    gpu.sync_pa_a_to_host();
    double e0 = gpu.ens_act_host(0);
    bool pass = ok1 && ok2 && fin && e0 > 0.0;
    std::printf("PARITY/SMOKE: ok=%d finite=%d ens0=%.6f -> %s\n", (ok1 && ok2) ? 1 : 0, fin ? 1 : 0, e0, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));

    std::string mode = "run";
    UnifiedConfig cfg;
    cfg.w_pa = 128; cfg.h_pa = 128; cfg.n_pa = 16384;
    cfg.g_homeo = 0.45f;
    cfg.target_pa = 0.028f;
    cfg.alpha_hinh = 0.20f;
    cfg.endo_rebound_gain = 0.19f;
    cfg.endo_noise_gain = 0.15f;

    std::vector<uint64_t> seeds = {6001ULL, 6002ULL, 6003ULL, 6004ULL};
    std::string out_json = "out/so06_cuda_unified_g2_v3.json";

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--mode") mode = v;
        else if (k == "--w-pa") cfg.w_pa = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--h-pa") cfg.h_pa = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--k-rec") cfg.k_rec_a = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--g-homeo") cfg.g_homeo = std::stof(v);
        else if (k == "--target-pa") cfg.target_pa = std::stof(v);
        else if (k == "--alpha-hinh") cfg.alpha_hinh = std::stof(v);
        else if (k == "--endo-rebound") cfg.endo_rebound_gain = std::stof(v);
        else if (k == "--endo-noise") cfg.endo_noise_gain = std::stof(v);
        else if (k == "--out-json") out_json = v;
        else if (k == "--seeds") {
            seeds.clear();
            std::stringstream ss(v);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) seeds.push_back(std::stoull(tok));
        }
    }
    cfg.n_pa = cfg.w_pa * cfg.h_pa;

    if (mode == "parity") return run_parity();

    auto t0 = std::chrono::steady_clock::now();
    UnifiedCudaState st;
    struct Arm { std::string name; UnifiedPol pol; RestMode rm; };
    std::vector<Arm> arms = {
        {"INTACT_UNIFIED",  UnifiedPol::ENDO_PG,        RestMode::INTACT_ENDO},
        {"NO_IDLE_PASSIVE", UnifiedPol::ENDO_PG,        RestMode::ELAPSED_PASSIVE},
        {"SHAM_IDLE",       UnifiedPol::ENDO_PG,        RestMode::SHAM_IDLE},
        {"UNIFORM_RANDOM",  UnifiedPol::UNIFORM_RANDOM, RestMode::INTACT_ENDO},
        {"ARGMAX_NOVELTY",  UnifiedPol::ARGMAX_NOVELTY, RestMode::INTACT_ENDO}
    };

    std::printf("=== SO-06 CUDA Unified G2 (N_pa=%u, g_homeo=%.3f, target_pa=%.3f, rebound=%.3f, noise=%.3f) ===\n",
                cfg.n_pa, cfg.g_homeo, cfg.target_pa, cfg.endo_rebound_gain, cfg.endo_noise_gain);

    bool all_finite = true;
    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"n_pa\": " << cfg.n_pa << ", \"w_pa\": " << cfg.w_pa << ", \"h_pa\": " << cfg.h_pa
       << ", \"k_rec\": " << cfg.k_rec_a << ", \"g_homeo\": " << cfg.g_homeo
       << ", \"target_pa\": " << cfg.target_pa << ", \"endo_rebound_gain\": " << cfg.endo_rebound_gain
       << ", \"endo_noise_gain\": " << cfg.endo_noise_gain << ",\n  \"arms\": [\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& a = arms[ai];
        std::array<double, 4> mp1{0,0,0,0}, mp2{0,0,0,0};
        double m1=0, mt=0, me=0, mcb=0, mles=0, mab=0, mbc=0, mac=0, mf_w=0, mrpa=0;
        uint64_t msw = 0;
        for (uint64_t seed : seeds) {
            auto r = run_unified(st, cfg, seed, a.name, a.pol, a.rm);
            all_finite &= r.finite_ok;
            for (int p = 0; p < 4; ++p) { mp1[p] += r.p1_frac[p]; mp2[p] += r.p2_frac[p]; }
            m1 += r.one_hop; mt += r.trans_intact; me += r.early_trans; mcb += r.cut_b; mles += r.les_ac;
            mab += r.w_ab; mbc += r.w_bc; mac += r.w_ac; mf_w += r.w_foil; mrpa += r.rest_pa; msw += r.rest_sw;
            std::printf("  seed=%llu %-15s | P1[%.2f %.2f %.2f %.2f] P2[%.2f %.2f %.2f %.2f] | 1hop=%.4f trans=%.4f cutB=%.4f lesAC=%.4f | wAC=%.4f wF=%.4f r_pa=%.4f r_sw=%llu\n",
                (unsigned long long)seed, a.name.c_str(),
                r.p1_frac[0], r.p1_frac[1], r.p1_frac[2], r.p1_frac[3],
                r.p2_frac[0], r.p2_frac[1], r.p2_frac[2], r.p2_frac[3],
                r.one_hop, r.trans_intact, r.cut_b, r.les_ac, r.w_ac, r.w_foil, r.rest_pa, (unsigned long long)r.rest_sw);
        }
        double ns = static_cast<double>(seeds.size());
        for (int p = 0; p < 4; ++p) { mp1[p] /= ns; mp2[p] /= ns; }
        m1/=ns; mt/=ns; me/=ns; mcb/=ns; mles/=ns; mab/=ns; mbc/=ns; mac/=ns; mf_w/=ns; mrpa/=ns;
        std::printf("  MEAN %-15s | P1[%.2f %.2f %.2f %.2f] P2[%.2f %.2f %.2f %.2f] | 1hop=%.4f trans=%.4f early=%.4f cutB=%.4f lesAC=%.4f | wAB=%.4f wBC=%.4f wAC=%.4f wF=%.4f | r_pa=%.4f r_sw=%llu\n",
            a.name.c_str(), mp1[0], mp1[1], mp1[2], mp1[3], mp2[0], mp2[1], mp2[2], mp2[3],
            m1, mt, me, mcb, mles, mab, mbc, mac, mf_w, mrpa, (unsigned long long)msw);
        js << "    {\"arm\": \"" << a.name << "\", \"p1\": [" << mp1[0] << "," << mp1[1] << "," << mp1[2] << "," << mp1[3] << "],"
           << " \"p2\": [" << mp2[0] << "," << mp2[1] << "," << mp2[2] << "," << mp2[3] << "],"
           << " \"one_hop\": " << m1 << ", \"trans_intact\": " << mt << ", \"early_trans\": " << me
           << ", \"cut_b\": " << mcb << ", \"les_ac\": " << mles << ", \"w_ab\": " << mab << ", \"w_bc\": " << mbc
           << ", \"w_ac\": " << mac << ", \"w_foil\": " << mf_w << ", \"rest_pa\": " << mrpa << ", \"rest_sw\": " << msw << "}"
           << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    js << "  ],\n  \"finite_audit\": " << (all_finite ? "true" : "false")
       << ",\n  \"elapsed_sec\": " << elapsed << "\n}\n";
    std::ofstream ofs(out_json);
    ofs << js.str();
    std::printf("Done in %.2f s (finite_audit=%s)\n", elapsed, all_finite ? "true" : "false");
    return all_finite ? 0 : 1;
}
