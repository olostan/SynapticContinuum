// SO-06 Portable CUDA G2c Initiative Engine (Pool_A on GPU SoA + Pool_G on host)
// Ported from so06_initiative_e2.cpp with --fmad=false, cudaDeviceScheduleBlockingSync,
// deterministic reductions (zero atomics), and N_pa=65536 + Exp C scaling support.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                           \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)

namespace so06_init_cuda {

static constexpr int K_PAT = 10;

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

struct EndoConfig {
    uint32_t n_sa = 4096;
    uint32_t n_pa = 16384;
    uint32_t w_pa = 128;
    uint32_t h_pa = 128;
    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a = 128;

    float sens_gain = 1.85f;
    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_hebb = 0.055f;
    float w_prot_th = 0.025f;
    float w_prot_leak = 0.02f;
    float w_budget = 3.20f;

    float e_act_th = 0.14f;
    float e_fast_decay = 0.9375f;
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.980f;
    float e_slow_rate = 0.12f;
    float e_slow_floor = 0.10f;

    float post_plast_th = 0.25f;
    float pre_quiet_th = 0.12f;
    float eta_hebb = 0.06f;
    float eta_fast = 0.70f;
    float eta_slow = 0.35f;
    float w_decay = 0.00001f;

    float fire_th = 0.16f;
    float intra_gain = 0.70f;
    float rec_drive_gain = 0.96f;
    float g_inh = 8.50f;
    float div_norm = 0.65f;
    float fat_gain = 0.55f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_th = 0.12f;

    float stp_u = 0.14f;
    float stp_recov = 0.012f;

    float kappa_pred = 2.20f;
    float g_nu = 0.12f;
    float a_nu = 0.45f;

    uint32_t n_g_per_pop = 64;
    float g_nu_scale = 14.0f;
    float g_alpha_fast = 0.045f;
    float g_alpha_slow = 0.0065f;
    float g_lp_deadzone = 0.012f;
    float g_eta_hab = 0.009f;
    float g_hab_lp_supp = 18.0f;
    float g_dishab_gain = 2.00f;
    float g_gamma_hab = 0.00025f;
    float g_hab_cap = 1.0f;

    float g_eta_fat = 0.0022f;
    float g_gamma_fat = 0.011f;

    float g_I_base = 0.16f;
    float g_I_rest = 0.22f;
    float g_w_self = 0.40f;
    float g_w_lp = 3.40f;
    float g_w_nov = 0.65f;
    float g_w_hab = 0.65f;
    float g_w_fat = 0.32f;
    float g_w_lat = 0.50f;
    float g_noise = 0.016f;
    float g_act_th = 0.18f;
};

__host__ __device__ inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

__host__ __device__ inline float torus_dist2(uint32_t i, uint32_t w_pa, uint32_t h_pa, float cx, float cy) {
    float x = static_cast<float>(i % w_pa);
    float y = static_cast<float>(i / w_pa);
    float dx = fabsf(x - cx);
    if (dx > 0.5f * static_cast<float>(w_pa)) dx = static_cast<float>(w_pa) - dx;
    float dy = fabsf(y - cy);
    if (dy > 0.5f * static_cast<float>(h_pa)) dy = static_cast<float>(h_pa) - dy;
    return dx * dx + dy * dy;
}

// ============================================================================
// CUDA Kernels
// ============================================================================

__global__ void k_init_sa_step(
    const float* __restrict__ active_mask,
    const float* __restrict__ sa_cur,
    float* __restrict__ sa_nxt,
    uint32_t n_sa,
    uint8_t has_sens,
    float sens_weight)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_sa) return;
    float drive = has_sens ? (sens_weight * active_mask[i]) : 0.0f;
    sa_nxt[i] = clampf(0.40f * sa_cur[i] + 0.60f * drive, 0.0f, 1.0f);
}

__global__ void k_reduce_sum(const float* __restrict__ arr, float* __restrict__ block_sums, uint32_t n) {
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    float v = (i < n) ? arr[i] : 0.0f;
    __shared__ float smem[256];
    smem[tid] = v;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = smem[0];
}

__global__ void k_finalize_mean(const float* __restrict__ block_sums, uint32_t n_blocks, uint32_t n_elems, float* __restrict__ out_mean) {
    uint32_t tid = threadIdx.x;
    float lsum = 0.0f;
    for (uint32_t i = tid; i < n_blocks; i += blockDim.x) lsum += block_sums[i];
    __shared__ float smem[256];
    smem[tid] = lsum;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (tid == 0) *out_mean = smem[0] / static_cast<float>(n_elems);
}

__global__ void k_init_pa_step(
    const uint32_t* __restrict__ pa_sa_src,   // [k_sa_to_a * n_pa]
    const uint32_t* __restrict__ pa_rec_src,  // [k_rec_a * n_pa]
    const float* __restrict__ pa_jit,
    const float* __restrict__ sa_cur,
    const float* __restrict__ pa_a_cur,
    const float* __restrict__ pa_q_cur,
    const float* __restrict__ pa_efast_cur,
    const float* __restrict__ pa_eslow_cur,
    const float* __restrict__ pa_xstp_cur,
    const float* __restrict__ pa_nu_cur,
    float* __restrict__ pa_a_nxt,
    float* __restrict__ pa_q_nxt,
    float* __restrict__ pa_efast_nxt,
    float* __restrict__ pa_eslow_nxt,
    float* __restrict__ pa_xstp_nxt,
    float* __restrict__ pa_nu_nxt,
    float* __restrict__ pa_rec_w,             // [k_rec_a * n_pa]
    float* __restrict__ delta_nov_out,        // [n_pa]
    const float* __restrict__ mean_a_ptr,
    EndoConfig c,
    uint8_t freeze_plast)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.n_pa) return;

    float jit = pa_jit[i];
    float sa_sum = 0.0f;
    for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
        sa_sum += sa_cur[pa_sa_src[static_cast<size_t>(k) * c.n_pa + i]];
    }
    float coinc = c.sens_gain * fmaxf(0.0f, (sa_sum / static_cast<float>(c.k_sa_to_a)) - 0.18f);

    float rec_drive = 0.0f, intra_a = 0.0f;
    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
        size_t e = static_cast<size_t>(k) * c.n_pa + i;
        uint32_t j = pa_rec_src[e];
        float w = pa_rec_w[e];
        float xj = pa_xstp_cur[j];
        rec_drive += w * (xj * pa_efast_cur[j]);
        intra_a   += w * (xj * pa_a_cur[j]);
    }

    float pred = c.rec_drive_gain * rec_drive + c.intra_gain * intra_a;
    float delta_nov = (coinc > 0.05f) ? fmaxf(0.0f, coinc - c.kappa_pred * pred) : 0.0f;
    float nu_n = clampf((1.0f - c.g_nu) * pa_nu_cur[i] + c.a_nu * delta_nov, 0.0f, 1.0f);
    delta_nov_out[i] = delta_nov;

    float u = pa_a_cur[i], fat_q = pa_q_cur[i];
    float global_inh = c.g_inh * (*mean_a_ptr);
    float fat_term = c.fat_gain * fat_q * fat_q;
    float drive = jit * (coinc + pred - global_inh - fat_term);
    float th = c.fire_th * jit;
    float fire = (drive > th) ? (tanhf(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

    float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
    float qn = clampf((1.0f - c.fat_recov) * fat_q + c.fat_rate * fmaxf(0.0f, u - c.fat_th), 0.0f, 1.0f);
    float act_exc = fmaxf(0.0f, u - c.e_act_th);
    float efn = clampf(c.e_fast_decay * pa_efast_cur[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
    float esn = clampf(c.e_slow_decay * pa_eslow_cur[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
    float xn  = clampf(pa_xstp_cur[i] + c.stp_recov * (1.0f - pa_xstp_cur[i]) - c.stp_u * u * pa_xstp_cur[i], 0.05f, 1.0f);

    pa_a_nxt[i] = un;
    pa_q_nxt[i] = qn;
    pa_efast_nxt[i] = efn;
    pa_eslow_nxt[i] = esn;
    pa_xstp_nxt[i] = xn;
    pa_nu_nxt[i] = nu_n;

    if (!freeze_plast) {
        float post_exc = fmaxf(0.0f, un - c.post_plast_th);
        float prot_sum = 0.0f, soft_sum = 0.0f;
        for (uint32_t k = 0; k < c.k_rec_a; ++k) {
            size_t e = static_cast<size_t>(k) * c.n_pa + i;
            uint32_t j = pa_rec_src[e];
            float w = pa_rec_w[e];
            float dw = -c.w_decay * (w - c.w_init);
            if (post_exc > 0.0f) {
                float aj = pa_a_cur[j];
                if (aj >= c.pre_quiet_th) {
                    float pre_co = fmaxf(0.0f, aj - c.pre_quiet_th);
                    dw += c.eta_hebb * pre_co * post_exc * fmaxf(0.0f, c.w_max_hebb - w);
                } else {
                    float ef = pa_efast_cur[j];
                    float es = fmaxf(0.0f, pa_eslow_cur[j] - c.e_slow_floor);
                    if (ef > 0.02f) dw += c.eta_fast * ef * post_exc * (c.w_max - w);
                    if (es > 0.0f)  dw += c.eta_slow * es * post_exc * (c.w_max - w);
                }
            }
            w = clampf(w + dw, 0.0f, c.w_max);
            pa_rec_w[e] = w;
            float sf = (w > c.w_prot_th) ? c.w_prot_leak : 1.0f;
            prot_sum += w * (1.0f - sf);
            soft_sum += w * sf;
        }
        float w_sum = prot_sum + soft_sum;
        if (w_sum > c.w_budget) {
            if (prot_sum < c.w_budget && soft_sum > 1e-6f) {
                float sc_soft = (c.w_budget - prot_sum) / soft_sum;
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    size_t e = static_cast<size_t>(k) * c.n_pa + i;
                    float w = pa_rec_w[e];
                    float sf = (w > c.w_prot_th) ? c.w_prot_leak : 1.0f;
                    pa_rec_w[e] = w * ((1.0f - sf) + sc_soft * sf);
                }
            } else {
                float sc = c.w_budget / w_sum;
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    pa_rec_w[static_cast<size_t>(k) * c.n_pa + i] *= sc;
                }
            }
        }
    }
}

__global__ void k_audit_finite(const float* __restrict__ arr, size_t n, uint32_t* __restrict__ bad_flag) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n && !isfinite(arr[idx])) atomicExch(bad_flag, 1u);
}

// ============================================================================
// Host + Device Initiative State
// ============================================================================

struct EndoCudaState {
    EndoConfig cfg;
    int n_ports = 4;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    std::array<std::vector<float>, K_PAT> pat_masks;
    std::array<std::vector<uint32_t>, K_PAT> ens;
    std::vector<int> node_owner;
    std::vector<float> h_pa_jit;
    std::vector<uint32_t> h_pa_sa_src, h_pa_rec_src;
    std::vector<float> h_pa_rec_w_init;

    // Pool_G host state (256-320 neurons)
    std::vector<float> g_a, g_exp_f, g_sum_f, g_exp_s, g_sum_s, g_hab, g_fat, g_jit, g_mean_a;
    double last_mean_err = 0.0;
    bool last_sens_active = false;

    // Device Pool_A buffers
    float *d_active_mask = nullptr, *d_pa_jit = nullptr;
    uint32_t *d_pa_sa_src = nullptr, *d_pa_rec_src = nullptr;
    float *d_sa_cur = nullptr, *d_sa_nxt = nullptr;
    float *d_pa_a_cur = nullptr, *d_pa_a_nxt = nullptr;
    float *d_pa_q_cur = nullptr, *d_pa_q_nxt = nullptr;
    float *d_pa_efast_cur = nullptr, *d_pa_efast_nxt = nullptr;
    float *d_pa_eslow_cur = nullptr, *d_pa_eslow_nxt = nullptr;
    float *d_pa_xstp_cur = nullptr, *d_pa_xstp_nxt = nullptr;
    float *d_pa_nu_cur = nullptr, *d_pa_nu_nxt = nullptr;
    float *d_pa_rec_w = nullptr, *d_delta_nov = nullptr;
    float *d_block_sums = nullptr, *d_scalar = nullptr;
    uint32_t *d_bad_flag = nullptr;
    uint32_t n_blocks_pa = 0, n_blocks_sa = 0;

    ~EndoCudaState() { free_device(); }

    void free_device() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_active_mask); cf(d_pa_jit); cf(d_pa_sa_src); cf(d_pa_rec_src);
        cf(d_sa_cur); cf(d_sa_nxt);
        cf(d_pa_a_cur); cf(d_pa_a_nxt); cf(d_pa_q_cur); cf(d_pa_q_nxt);
        cf(d_pa_efast_cur); cf(d_pa_efast_nxt); cf(d_pa_eslow_cur); cf(d_pa_eslow_nxt);
        cf(d_pa_xstp_cur); cf(d_pa_xstp_nxt); cf(d_pa_nu_cur); cf(d_pa_nu_nxt);
        cf(d_pa_rec_w); cf(d_delta_nov); cf(d_block_sums); cf(d_scalar); cf(d_bad_flag);
    }

    void init(const EndoConfig& c, uint64_t seed, int num_ports = 4) {
        free_device();
        cfg = c;
        n_ports = num_ports;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;
        last_mean_err = 0.0;
        last_sens_active = false;

        uint32_t blk = c.n_sa / K_PAT;
        for (int p = 0; p < K_PAT; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            uint32_t lo = static_cast<uint32_t>(p) * blk;
            uint32_t hi = std::min(c.n_sa, lo + blk);
            for (uint32_t i = lo; i < hi; ++i) pat_masks[p][i] = 1.0f;
        }

        std::array<float, K_PAT> cx{}, cy{};
        for (int p = 0; p < K_PAT; ++p) {
            cx[p] = rng.uniform_f(0.0f, static_cast<float>(c.w_pa));
            cy[p] = rng.uniform_f(0.0f, static_cast<float>(c.h_pa));
        }

        h_pa_jit.resize(c.n_pa);
        h_pa_sa_src.resize(static_cast<size_t>(c.k_sa_to_a) * c.n_pa);
        h_pa_rec_src.resize(static_cast<size_t>(c.k_rec_a) * c.n_pa);
        h_pa_rec_w_init.resize(static_cast<size_t>(c.k_rec_a) * c.n_pa);

        for (uint32_t i = 0; i < c.n_pa; ++i) {
            h_pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
            int best_p = 0;
            float best_d2 = 1e9f;
            for (int p = 0; p < K_PAT; ++p) {
                float d2 = torus_dist2(i, c.w_pa, c.h_pa, cx[p], cy[p]);
                if (d2 < best_d2) { best_d2 = d2; best_p = p; }
            }
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                uint32_t src = (rng.uniform01_f() < 0.70f)
                    ? (static_cast<uint32_t>(best_p) * blk + rng.randint(blk))
                    : rng.randint(c.n_sa);
                h_pa_sa_src[static_cast<size_t>(k) * c.n_pa + i] = src;
            }
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                uint32_t j = rng.randint(c.n_pa);
                if (j == i) j = (j + 1) % c.n_pa;
                size_t e = static_cast<size_t>(k) * c.n_pa + i;
                h_pa_rec_src[e] = j;
                h_pa_rec_w_init[e] = c.w_init * rng.uniform_f(0.7f, 1.3f);
            }
        }

        std::vector<std::array<float, K_PAT>> proj(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            for (int p = 0; p < K_PAT; ++p) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                    sum += pat_masks[p][h_pa_sa_src[static_cast<size_t>(k) * c.n_pa + i]];
                }
                proj[i][p] = sum / c.k_sa_to_a;
            }
        }
        node_owner.assign(c.n_pa, -1);
        uint32_t ens_cap = c.n_pa / 14;
        for (int p = 0; p < K_PAT; ++p) {
            std::vector<std::pair<float, uint32_t>> scored;
            scored.reserve(c.n_pa);
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float mx_o = 0.0f;
                for (int q = 0; q < K_PAT; ++q) if (q != p) mx_o = std::max(mx_o, proj[i][q]);
                scored.push_back({proj[i][p] - 0.85f * mx_o, i});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < scored.size() && ens[p].size() < ens_cap; ++idx) {
                uint32_t nid = scored[idx].second;
                if (node_owner[nid] == -1) {
                    node_owner[nid] = p;
                    ens[p].push_back(nid);
                }
            }
        }

        uint32_t ng = static_cast<uint32_t>(n_ports) * c.n_g_per_pop;
        g_a.assign(ng, 0.0f); g_exp_f.assign(ng, 0.0f); g_sum_f.assign(ng, 0.0f);
        g_exp_s.assign(ng, 0.0f); g_sum_s.assign(ng, 0.0f);
        g_hab.assign(ng, 0.0f); g_fat.assign(ng, 0.0f);
        g_jit.resize(ng);
        for (uint32_t i = 0; i < ng; ++i) g_jit[i] = rng.uniform_f(0.95f, 1.05f);
        g_mean_a.assign(n_ports, 0.0f);

        // Allocate device buffers
        n_blocks_pa = (c.n_pa + 255) / 256;
        n_blocks_sa = (c.n_sa + 255) / 256;
        size_t w_sz = static_cast<size_t>(c.k_rec_a) * c.n_pa;

        CUDA_CHECK(cudaMalloc(&d_active_mask, c.n_sa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_jit, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_sa_src, h_pa_sa_src.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_src, h_pa_rec_src.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_pa_jit, h_pa_jit.data(), c.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_sa_src, h_pa_sa_src.data(), h_pa_sa_src.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_src, h_pa_rec_src.data(), h_pa_rec_src.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_sa_cur, c.n_sa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sa_nxt, c.n_sa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_a_cur, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_a_nxt, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_q_cur, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_q_nxt, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_efast_cur, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_efast_nxt, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_eslow_cur, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_eslow_nxt, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_xstp_cur, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_xstp_nxt, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_nu_cur, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_nu_nxt, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_w, w_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_delta_nov, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_block_sums, std::max(n_blocks_pa, n_blocks_sa) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scalar, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bad_flag, sizeof(uint32_t)));

        zero_fast_slow_state();
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w, h_pa_rec_w_init.data(), w_sz * sizeof(float), cudaMemcpyHostToDevice));
    }

    void zero_fast_slow_state() {
        CUDA_CHECK(cudaMemset(d_sa_cur, 0, cfg.n_sa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_sa_nxt, 0, cfg.n_sa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_a_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_q_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_efast_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_eslow_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_nu_cur, 0, cfg.n_pa * sizeof(float)));
        std::vector<float> ones(cfg.n_pa, 1.0f);
        CUDA_CHECK(cudaMemcpy(d_pa_xstp_cur, ones.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));

        std::fill(g_a.begin(), g_a.end(), 0.0f);
        std::fill(g_exp_f.begin(), g_exp_f.end(), 0.0f);
        std::fill(g_sum_f.begin(), g_sum_f.end(), 0.0f);
        std::fill(g_exp_s.begin(), g_exp_s.end(), 0.0f);
        std::fill(g_sum_s.begin(), g_sum_s.end(), 0.0f);
        std::fill(g_hab.begin(), g_hab.end(), 0.0f);
        std::fill(g_fat.begin(), g_fat.end(), 0.0f);
        std::fill(g_mean_a.begin(), g_mean_a.end(), 0.0f);
        last_mean_err = 0.0;
        last_sens_active = false;
    }

    void copy_fast_slow_from(const EndoCudaState& src) {
        CUDA_CHECK(cudaMemcpy(d_sa_cur, src.d_sa_cur, cfg.n_sa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_sa_nxt, src.d_sa_nxt, cfg.n_sa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_a_cur, src.d_pa_a_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_q_cur, src.d_pa_q_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_efast_cur, src.d_pa_efast_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_eslow_cur, src.d_pa_eslow_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_xstp_cur, src.d_pa_xstp_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_nu_cur, src.d_pa_nu_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        g_a = src.g_a; g_exp_f = src.g_exp_f; g_sum_f = src.g_sum_f;
        g_exp_s = src.g_exp_s; g_sum_s = src.g_sum_s;
        g_hab = src.g_hab; g_fat = src.g_fat; g_mean_a = src.g_mean_a;
        last_mean_err = src.last_mean_err;
        last_sens_active = src.last_sens_active;
    }

    void copy_weights_from(const EndoCudaState& src) {
        size_t w_sz = static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa;
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w, src.d_pa_rec_w, w_sz * sizeof(float), cudaMemcpyDeviceToDevice));
    }

    void step_pool_a(const std::vector<float>* custom_mask, float sens_weight, bool freeze_plast) {
        bool has_sens = (custom_mask != nullptr && sens_weight != 0.0f);
        if (has_sens) {
            sensory_writes++;
            CUDA_CHECK(cudaMemcpy(d_active_mask, custom_mask->data(), cfg.n_sa * sizeof(float), cudaMemcpyHostToDevice));
        }

        // Reduce sa_cur mean for last_sens_active
        k_reduce_sum<<<n_blocks_sa, 256>>>(d_sa_cur, d_block_sums, cfg.n_sa);
        k_finalize_mean<<<1, 256>>>(d_block_sums, n_blocks_sa, cfg.n_sa, d_scalar);
        float sa_mean = 0.0f;
        CUDA_CHECK(cudaMemcpy(&sa_mean, d_scalar, sizeof(float), cudaMemcpyDeviceToHost));
        last_sens_active = (sa_mean > 0.02f);

        k_init_sa_step<<<n_blocks_sa, 256>>>(d_active_mask, d_sa_cur, d_sa_nxt, cfg.n_sa, has_sens ? 1 : 0, sens_weight);

        // Reduce pa_a_cur mean
        k_reduce_sum<<<n_blocks_pa, 256>>>(d_pa_a_cur, d_block_sums, cfg.n_pa);
        k_finalize_mean<<<1, 256>>>(d_block_sums, n_blocks_pa, cfg.n_pa, d_scalar);

        k_init_pa_step<<<n_blocks_pa, 256>>>(
            d_pa_sa_src, d_pa_rec_src, d_pa_jit,
            d_sa_cur, d_pa_a_cur, d_pa_q_cur, d_pa_efast_cur, d_pa_eslow_cur, d_pa_xstp_cur, d_pa_nu_cur,
            d_pa_a_nxt, d_pa_q_nxt, d_pa_efast_nxt, d_pa_eslow_nxt, d_pa_xstp_nxt, d_pa_nu_nxt,
            d_pa_rec_w, d_delta_nov, d_scalar, cfg, freeze_plast ? 1 : 0);

        // Reduce delta_nov mean -> last_mean_err
        k_reduce_sum<<<n_blocks_pa, 256>>>(d_delta_nov, d_block_sums, cfg.n_pa);
        k_finalize_mean<<<1, 256>>>(d_block_sums, n_blocks_pa, cfg.n_pa, d_scalar);
        float mean_err = 0.0f;
        CUDA_CHECK(cudaMemcpy(&mean_err, d_scalar, sizeof(float), cudaMemcpyDeviceToHost));
        last_mean_err = static_cast<double>(mean_err);

        std::swap(d_sa_cur, d_sa_nxt);
        std::swap(d_pa_a_cur, d_pa_a_nxt);
        std::swap(d_pa_q_cur, d_pa_q_nxt);
        std::swap(d_pa_efast_cur, d_pa_efast_nxt);
        std::swap(d_pa_eslow_cur, d_pa_eslow_nxt);
        std::swap(d_pa_xstp_cur, d_pa_xstp_nxt);
        std::swap(d_pa_nu_cur, d_pa_nu_nxt);
        step_count++;
    }

    int step_pool_g(Rng& rng, bool allow_rest = true) {
        const auto& c = cfg;
        const int rest_idx = n_ports - 1;
        float nu_obs = clampf(static_cast<float>(last_mean_err) * c.g_nu_scale, 0.0f, 1.0f);
        float sens_gate = last_sens_active ? 1.0f : 0.0f;

        float sum_sens = 0.0f;
        for (int p = 0; p < rest_idx; ++p) sum_sens += g_mean_a[p];

        std::vector<float> new_means(n_ports, 0.0f);
        for (int p = 0; p < n_ports; ++p) {
            if (p == rest_idx && !allow_rest) {
                for (uint32_t m = 0; m < c.n_g_per_pop; ++m) g_a[p * c.n_g_per_pop + m] = 0.0f;
                continue;
            }
            float lat = (p < rest_idx) ? (sum_sens - g_mean_a[p]) : sum_sens;
            float self_exc = (p < rest_idx) ? (c.g_w_self * g_mean_a[p]) : 0.0f;
            float m_sum = 0.0f;
            for (uint32_t m = 0; m < c.n_g_per_pop; ++m) {
                uint32_t idx = static_cast<uint32_t>(p) * c.n_g_per_pop + m;
                float g = g_a[idx];
                float noise = rng.uniform_f(-c.g_noise, c.g_noise);
                float drive = 0.0f;
                if (p < rest_idx) {
                    float wf = g * sens_gate * c.g_alpha_fast;
                    float ws = g * sens_gate * c.g_alpha_slow;
                    g_exp_f[idx] = clampf((1.0f - wf) * g_exp_f[idx] + wf, 0.0f, 1.0f);
                    g_sum_f[idx] = clampf((1.0f - wf) * g_sum_f[idx] + wf * nu_obs, 0.0f, 1.0f);
                    g_exp_s[idx] = clampf((1.0f - ws) * g_exp_s[idx] + ws, 0.0f, 1.0f);
                    g_sum_s[idx] = clampf((1.0f - ws) * g_sum_s[idx] + ws * nu_obs, 0.0f, 1.0f);

                    float ef = (g_exp_f[idx] > 1e-4f) ? (g_sum_f[idx] / g_exp_f[idx]) : 0.40f;
                    float es = (g_exp_s[idx] > 1e-4f) ? (g_sum_s[idx] / g_exp_s[idx]) : 0.40f;
                    float lp_gate = clampf((g_exp_f[idx] - 0.15f) / 0.15f, 0.0f, 1.0f);
                    float lp = lp_gate * std::max(0.0f, es - ef - c.g_lp_deadzone);

                    float up_surp = lp_gate * g * std::max(0.0f, ef - es - 0.14f);
                    float hab_cur = g_hab[idx];
                    if (up_surp > 0.0f) {
                        hab_cur *= std::max(0.20f, 1.0f - c.g_dishab_gain * up_surp);
                    }
                    float suppress = std::min(1.0f, c.g_hab_lp_supp * lp + 10.0f * up_surp);
                    float hab = hab_cur + g * sens_gate * c.g_eta_hab * (1.0f - suppress) * (0.15f + nu_obs)
                                        - (1.0f - g) * c.g_gamma_hab * hab_cur;
                    g_hab[idx] = clampf(hab, 0.0f, c.g_hab_cap);

                    float fat = g_fat[idx] + g * c.g_eta_fat * (1.0f - g_fat[idx])
                                           - (1.0f - g) * c.g_gamma_fat * g_fat[idx];
                    g_fat[idx] = clampf(fat, 0.0f, 1.0f);

                    drive = c.g_I_base * g_jit[idx] + self_exc + c.g_w_lp * lp + c.g_w_nov * ef
                          - c.g_w_hab * g_hab[idx] - c.g_w_fat * g_fat[idx] - c.g_w_lat * lat + noise;
                } else {
                    drive = c.g_I_rest * g_jit[idx] + self_exc - c.g_w_lat * lat + noise;
                }
                float fire = (drive > 0.0f) ? std::tanh(2.4f * drive) : 0.0f;
                float gn = clampf(0.75f * g + 0.25f * fire, 0.0f, 1.0f);
                g_a[idx] = gn;
                m_sum += gn;
            }
            new_means[p] = m_sum / c.n_g_per_pop;
        }
        g_mean_a = new_means;

        int best = rest_idx;
        float best_v = c.g_act_th;
        for (int p = 0; p < n_ports; ++p) {
            if (p == rest_idx && !allow_rest) continue;
            if (g_mean_a[p] > best_v) { best_v = g_mean_a[p]; best = p; }
        }
        return best;
    }

    double ens_act_host(const std::vector<float>& pa_a, int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    std::vector<float> download_pa_a() const {
        std::vector<float> out(cfg.n_pa);
        CUDA_CHECK(cudaMemcpy(out.data(), d_pa_a_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        return out;
    }

    std::vector<float> download_rec_w() const {
        std::vector<float> out(static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa);
        CUDA_CHECK(cudaMemcpy(out.data(), d_pa_rec_w, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return out;
    }

    double mean_w(int pre_p, int post_p) const {
        auto w = download_rec_w();
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t nid : ens[post_p]) {
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * cfg.n_pa + nid;
                if (node_owner[h_pa_rec_src[e]] == pre_p) { s += w[e]; cnt++; }
            }
        }
        return (cnt > 0) ? (s / cnt) : 0.0;
    }

    bool full_state_finite_audit() {
        CUDA_CHECK(cudaMemset(d_bad_flag, 0, sizeof(uint32_t)));
        auto chk = [&](const float* ptr, size_t n) {
            uint32_t grd = static_cast<uint32_t>((n + 255) / 256);
            k_audit_finite<<<grd, 256>>>(ptr, n, d_bad_flag);
        };
        chk(d_sa_cur, cfg.n_sa);
        chk(d_pa_a_cur, cfg.n_pa);
        chk(d_pa_q_cur, cfg.n_pa);
        chk(d_pa_efast_cur, cfg.n_pa);
        chk(d_pa_eslow_cur, cfg.n_pa);
        chk(d_pa_xstp_cur, cfg.n_pa);
        chk(d_pa_nu_cur, cfg.n_pa);
        chk(d_pa_rec_w, static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&bad, d_bad_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return bad == 0;
    }
};

struct ContinuousWorld {
    std::array<uint32_t, 4> phase{0, 0, 0, 0};
    std::vector<float> tv_mask_x, tv_mask_y;
    bool p3_novel_open = false;

    void init(uint32_t n_sa, Rng& wrng) {
        tv_mask_x.assign(n_sa, 0.0f);
        tv_mask_y.assign(n_sa, 0.0f);
        resample_tv(n_sa, wrng);
    }

    void resample_tv(uint32_t n_sa, Rng& wrng) {
        std::fill(tv_mask_x.begin(), tv_mask_x.end(), 0.0f);
        std::fill(tv_mask_y.begin(), tv_mask_y.end(), 0.0f);
        uint32_t blk = n_sa / K_PAT;
        uint32_t bx = 4 + wrng.randint(4);
        uint32_t by = 4 + wrng.randint(4);
        for (uint32_t k = 0; k < blk; ++k) {
            tv_mask_x[bx * blk + k] = 1.0f;
            tv_mask_y[by * blk + k] = 1.0f;
        }
    }

    const std::vector<float>* step_port(const EndoCudaState& st, int port, Rng& wrng) {
        int rest_idx = st.n_ports - 1;
        if (port < 0 || port >= rest_idx) return nullptr;
        uint32_t ph = phase[port];
        phase[port] = (ph + 1) % 36;
        if (port == 2 && ph == 0) resample_tv(st.cfg.n_sa, wrng);

        if (ph < 10) {
            if (port == 0) return &st.pat_masks[0];
            if (port == 1) return &st.pat_masks[2];
            if (port == 2) return &tv_mask_x;
            return p3_novel_open ? &st.pat_masks[8] : &st.pat_masks[0];
        }
        if (ph >= 14 && ph < 24) {
            if (port == 0) return &st.pat_masks[1];
            if (port == 1) return &st.pat_masks[3];
            if (port == 2) return &tv_mask_y;
            return p3_novel_open ? &st.pat_masks[9] : &st.pat_masks[1];
        }
        return nullptr;
    }
};

// Probe recall margin using saved weights (restores fast/slow state cleanly after)
inline double probe_recall_margin(EndoCudaState& st, int cue_p, int tgt_p) {
    // Save only fast/slow + weights? Weights are frozen during probe!
    // Just save/restore fast/slow device state
    std::vector<float> sa(st.cfg.n_sa), pa(st.cfg.n_pa), pq(st.cfg.n_pa), ef(st.cfg.n_pa), es(st.cfg.n_pa), x(st.cfg.n_pa), nu(st.cfg.n_pa);
    CUDA_CHECK(cudaMemcpy(sa.data(), st.d_sa_cur, st.cfg.n_sa * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pa.data(), st.d_pa_a_cur, st.cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pq.data(), st.d_pa_q_cur, st.cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ef.data(), st.d_pa_efast_cur, st.cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(es.data(), st.d_pa_eslow_cur, st.cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(x.data(), st.d_pa_xstp_cur, st.cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nu.data(), st.d_pa_nu_cur, st.cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
    auto saved_sw = st.sensory_writes;
    auto saved_sc = st.step_count;

    auto run_probe = [&](bool with_cue) {
        st.zero_fast_slow_state();
        double mx = 0.0;
        for (uint32_t t = 0; t < 36; ++t) {
            const std::vector<float>* m = (with_cue && t < 10) ? &st.pat_masks[cue_p] : nullptr;
            st.step_pool_a(m, (m ? 1.0f : 0.0f), true);
            if (t >= 8) {
                auto a_now = st.download_pa_a();
                mx = std::max(mx, st.ens_act_host(a_now, tgt_p));
            }
        }
        return mx;
    };

    double mx_p = run_probe(true);
    double mx_np = run_probe(false);

    CUDA_CHECK(cudaMemcpy(st.d_sa_cur, sa.data(), st.cfg.n_sa * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.d_pa_a_cur, pa.data(), st.cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.d_pa_q_cur, pq.data(), st.cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.d_pa_efast_cur, ef.data(), st.cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.d_pa_eslow_cur, es.data(), st.cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.d_pa_xstp_cur, x.data(), st.cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(st.d_pa_nu_cur, nu.data(), st.cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
    st.sensory_writes = saved_sw;
    st.step_count = saved_sc;
    return mx_p - mx_np;
}

enum class Policy { ENDO_SUBSTRATE, UNIFORM_RANDOM, ARGMAX_NOVELTY };

struct RunMetrics {
    std::array<double, 5> frac{0, 0, 0, 0, 0};
    std::array<double, 5> late_frac{0, 0, 0, 0, 0};
    int n_switches = 0;
    double mean_dwell = 0.0;
    uint64_t sensory_writes = 0;
    double w01 = 0.0, w23 = 0.0, w89 = 0.0;
    double p0_recall = 0.0, p1_recall = 0.0, p3_recall = 0.0;
    double p1_util_per_sw = 0.0;
};

RunMetrics run_lifetime(EndoCudaState& st, uint64_t seed, Policy pol, int total_steps, int p3_open_step = -1) {
    Rng arng(seed ^ 0x123456789abcdef0ULL);
    Rng wrng(seed ^ 0xfedcba9876543210ULL);
    ContinuousWorld world;
    world.init(st.cfg.n_sa, wrng);
    st.sensory_writes = 0;

    std::array<int, 5> steps{0, 0, 0, 0, 0}, late_steps{0, 0, 0, 0, 0};
    std::vector<int> dwells;
    int cur_port = -1, cur_dwell = 0;
    const int n_ports = st.n_ports;
    const int rest_idx = n_ports - 1;
    std::array<double, 4> ext_efast{0.40, 0.40, 0.40, 0.40};
    int ext_port = 0;

    for (int t = 0; t < total_steps; ++t) {
        if (p3_open_step >= 0 && t >= p3_open_step) world.p3_novel_open = true;

        int chosen = rest_idx;
        if (pol == Policy::ENDO_SUBSTRATE) {
            chosen = st.step_pool_g(arng, true);
        } else if (pol == Policy::UNIFORM_RANDOM) {
            if (t % 72 == 0) ext_port = static_cast<int>(arng.randint(n_ports));
            chosen = ext_port;
        } else if (pol == Policy::ARGMAX_NOVELTY) {
            if (t % 72 == 0) {
                if (t < rest_idx * 72) ext_port = t / 72;
                else {
                    ext_port = 0;
                    for (int p = 1; p < rest_idx; ++p) if (ext_efast[p] > ext_efast[ext_port]) ext_port = p;
                }
            }
            chosen = ext_port;
        }

        const std::vector<float>* mask = world.step_port(st, chosen, wrng);
        st.step_pool_a(mask, (mask ? 1.0f : 0.0f), false);

        if (pol == Policy::ARGMAX_NOVELTY && st.last_sens_active && chosen < rest_idx) {
            double nu = std::clamp(st.last_mean_err * st.cfg.g_nu_scale, 0.0, 1.0);
            ext_efast[chosen] = 0.955 * ext_efast[chosen] + 0.045 * nu;
        }

        steps[chosen]++;
        if (t >= total_steps / 2) late_steps[chosen]++;
        if (chosen != cur_port) {
            if (cur_port != -1) { dwells.push_back(cur_dwell); }
            cur_port = chosen; cur_dwell = 1;
        } else cur_dwell++;
    }
    if (cur_dwell > 0) dwells.push_back(cur_dwell);

    RunMetrics m;
    for (int p = 0; p < n_ports; ++p) {
        m.frac[p] = static_cast<double>(steps[p]) / total_steps;
        m.late_frac[p] = static_cast<double>(late_steps[p]) / (total_steps - total_steps / 2);
    }
    m.n_switches = std::max(0, static_cast<int>(dwells.size()) - 1);
    double dsum = 0.0;
    for (int d : dwells) dsum += d;
    m.mean_dwell = dwells.empty() ? 0.0 : (dsum / dwells.size());
    m.sensory_writes = st.sensory_writes;
    m.w01 = st.mean_w(0, 1);
    m.w23 = st.mean_w(2, 3);
    m.w89 = st.mean_w(8, 9);

    double foil_p0 = 0.5 * (probe_recall_margin(st, 0, 4) + probe_recall_margin(st, 0, 5));
    double foil_p1 = 0.5 * (probe_recall_margin(st, 2, 4) + probe_recall_margin(st, 2, 5));
    m.p0_recall = probe_recall_margin(st, 0, 1) - foil_p0;
    m.p1_recall = probe_recall_margin(st, 2, 3) - foil_p1;
    if (n_ports == 5) {
        double foil_p3 = 0.5 * (probe_recall_margin(st, 8, 4) + probe_recall_margin(st, 8, 5));
        m.p3_recall = probe_recall_margin(st, 8, 9) - foil_p3;
    }
    m.p1_util_per_sw = (m.sensory_writes > 0) ? (1000.0 * m.p1_recall / m.sensory_writes) : 0.0;
    return m;
}

void pre_expose_port(EndoCudaState& st, uint64_t seed, int port, int n_steps) {
    Rng wrng(seed ^ (0x9988776655443322ULL + port));
    ContinuousWorld world;
    world.init(st.cfg.n_sa, wrng);
    for (int t = 0; t < n_steps; ++t) {
        const std::vector<float>* mask = world.step_port(st, port, wrng);
        st.step_pool_a(mask, (mask ? 1.0f : 0.0f), false);
    }
}

// CPU reference 1-step parity check
int run_certify() {
    EndoConfig cfg;
    cfg.n_pa = 4096; cfg.w_pa = 64; cfg.h_pa = 64; cfg.n_sa = 2048;
    EndoCudaState gpu;
    gpu.init(cfg, 6001, 4);

    // CPU reference copy
    std::vector<float> sa(cfg.n_sa, 0.0f), pa_a(cfg.n_pa, 0.0f), pa_q(cfg.n_pa, 0.0f),
        pa_ef(cfg.n_pa, 0.0f), pa_es(cfg.n_pa, 0.0f), pa_x(cfg.n_pa, 1.0f), pa_nu(cfg.n_pa, 0.0f);
    std::vector<float> rec_w = gpu.h_pa_rec_w_init;

    auto cpu_step = [&](const std::vector<float>* mask, float sw) {
        bool has_sens = (mask != nullptr && sw != 0.0f);
        std::vector<float> sa_n(cfg.n_sa);
        for (uint32_t i = 0; i < cfg.n_sa; ++i) {
            float drive = has_sens ? (sw * (*mask)[i]) : 0.0f;
            sa_n[i] = clampf(0.40f * sa[i] + 0.60f * drive, 0.0f, 1.0f);
        }
        float sum_a = 0.0f;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) sum_a += pa_a[i];
        float mean_a = sum_a / cfg.n_pa;

        std::vector<float> pa_a_n(cfg.n_pa), pa_q_n(cfg.n_pa), pa_ef_n(cfg.n_pa), pa_es_n(cfg.n_pa), pa_x_n(cfg.n_pa), pa_nu_n(cfg.n_pa);
        float err_sum = 0.0f;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float jit = gpu.h_pa_jit[i];
            float sa_sum = 0.0f;
            for (uint32_t k = 0; k < cfg.k_sa_to_a; ++k) sa_sum += sa[gpu.h_pa_sa_src[static_cast<size_t>(k) * cfg.n_pa + i]];
            float coinc = cfg.sens_gain * std::max(0.0f, (sa_sum / cfg.k_sa_to_a) - 0.18f);
            float rec_drive = 0.0f, intra_a = 0.0f;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                uint32_t j = gpu.h_pa_rec_src[e];
                float w = rec_w[e];
                rec_drive += w * (pa_x[j] * pa_ef[j]);
                intra_a   += w * (pa_x[j] * pa_a[j]);
            }
            float pred = cfg.rec_drive_gain * rec_drive + cfg.intra_gain * intra_a;
            float delta_nov = (coinc > 0.05f) ? std::max(0.0f, coinc - cfg.kappa_pred * pred) : 0.0f;
            float nu_n = clampf((1.0f - cfg.g_nu) * pa_nu[i] + cfg.a_nu * delta_nov, 0.0f, 1.0f);
            err_sum += delta_nov;

            float u = pa_a[i], fat_q = pa_q[i];
            float drive = jit * (coinc + pred - cfg.g_inh * mean_a - cfg.fat_gain * fat_q * fat_q);
            float th = cfg.fire_th * jit;
            float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
            float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
            float qn = clampf((1.0f - cfg.fat_recov) * fat_q + cfg.fat_rate * std::max(0.0f, u - cfg.fat_th), 0.0f, 1.0f);
            float act_exc = std::max(0.0f, u - cfg.e_act_th);
            float efn = clampf(cfg.e_fast_decay * pa_ef[i] + cfg.e_fast_rate * act_exc, 0.0f, 1.0f);
            float esn = clampf(cfg.e_slow_decay * pa_es[i] + cfg.e_slow_rate * act_exc, 0.0f, 1.0f);
            float xn  = clampf(pa_x[i] + cfg.stp_recov * (1.0f - pa_x[i]) - cfg.stp_u * u * pa_x[i], 0.05f, 1.0f);
            pa_a_n[i] = un; pa_q_n[i] = qn; pa_ef_n[i] = efn; pa_es_n[i] = esn; pa_x_n[i] = xn; pa_nu_n[i] = nu_n;

            float post_exc = std::max(0.0f, un - cfg.post_plast_th);
            float prot_sum = 0.0f, soft_sum = 0.0f;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                uint32_t j = gpu.h_pa_rec_src[e];
                float w = rec_w[e];
                float dw = -cfg.w_decay * (w - cfg.w_init);
                if (post_exc > 0.0f) {
                    if (pa_a[j] >= cfg.pre_quiet_th) {
                        dw += cfg.eta_hebb * std::max(0.0f, pa_a[j] - cfg.pre_quiet_th) * post_exc * std::max(0.0f, cfg.w_max_hebb - w);
                    } else {
                        if (pa_ef[j] > 0.02f) dw += cfg.eta_fast * pa_ef[j] * post_exc * (cfg.w_max - w);
                        float es_v = std::max(0.0f, pa_es[j] - cfg.e_slow_floor);
                        if (es_v > 0.0f) dw += cfg.eta_slow * es_v * post_exc * (cfg.w_max - w);
                    }
                }
                w = clampf(w + dw, 0.0f, cfg.w_max);
                rec_w[e] = w;
                float sf = (w > cfg.w_prot_th) ? cfg.w_prot_leak : 1.0f;
                prot_sum += w * (1.0f - sf);
                soft_sum += w * sf;
            }
            float w_sum = prot_sum + soft_sum;
            if (w_sum > cfg.w_budget) {
                if (prot_sum < cfg.w_budget && soft_sum > 1e-6f) {
                    float sc_soft = (cfg.w_budget - prot_sum) / soft_sum;
                    for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                        size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                        float w = rec_w[e];
                        float sf = (w > cfg.w_prot_th) ? cfg.w_prot_leak : 1.0f;
                        rec_w[e] = w * ((1.0f - sf) + sc_soft * sf);
                    }
                } else {
                    float sc = cfg.w_budget / w_sum;
                    for (uint32_t k = 0; k < cfg.k_rec_a; ++k) rec_w[static_cast<size_t>(k) * cfg.n_pa + i] *= sc;
                }
            }
        }
        sa.swap(sa_n); pa_a.swap(pa_a_n); pa_q.swap(pa_q_n);
        pa_ef.swap(pa_ef_n); pa_es.swap(pa_es_n); pa_x.swap(pa_x_n); pa_nu.swap(pa_nu_n);
        return err_sum / cfg.n_pa;
    };

    gpu.step_pool_a(&gpu.pat_masks[0], 1.0f, false);
    double cpu_err1 = cpu_step(&gpu.pat_masks[0], 1.0f);
    auto gpu_a1 = gpu.download_pa_a();
    auto gpu_w1 = gpu.download_rec_w();
    float d1_a = 0.0f, d1_w = 0.0f;
    for (uint32_t i = 0; i < cfg.n_pa; ++i) d1_a = std::max(d1_a, std::fabs(gpu_a1[i] - pa_a[i]));
    for (size_t e = 0; e < gpu_w1.size(); ++e) d1_w = std::max(d1_w, std::fabs(gpu_w1[e] - rec_w[e]));
    double d1_err = std::fabs(gpu.last_mean_err - cpu_err1);

    for (int s = 0; s < 4; ++s) {
        gpu.step_pool_a(&gpu.pat_masks[s % 2], 1.0f, false);
        cpu_step(&gpu.pat_masks[s % 2], 1.0f);
    }
    auto gpu_a5 = gpu.download_pa_a();
    auto gpu_w5 = gpu.download_rec_w();
    float d5_a = 0.0f, d5_w = 0.0f;
    for (uint32_t i = 0; i < cfg.n_pa; ++i) d5_a = std::max(d5_a, std::fabs(gpu_a5[i] - pa_a[i]));
    for (size_t e = 0; e < gpu_w5.size(); ++e) d5_w = std::max(d5_w, std::fabs(gpu_w5[e] - rec_w[e]));
    bool finite_ok = gpu.full_state_finite_audit();

    bool pass = (d1_a <= 1e-6f) && (d1_w <= 1e-6f) && (d1_err <= 1e-6) && (d5_a <= 1e-6f) && (d5_w <= 1e-6f) && finite_ok;
    std::printf(
        "{\n"
        "  \"certify\": \"%s\",\n"
        "  \"parity_1step_pa_a\": %.9g,\n"
        "  \"parity_1step_rec_w\": %.9g,\n"
        "  \"parity_1step_err\": %.9g,\n"
        "  \"parity_5step_pa_a\": %.9g,\n"
        "  \"parity_5step_rec_w\": %.9g,\n"
        "  \"finite_audit\": %s\n"
        "}\n",
        pass ? "PASS" : "FAIL", d1_a, d1_w, d1_err, d5_a, d5_w, finite_ok ? "true" : "false");
    return pass ? 0 : 1;
}

}  // namespace so06_init_cuda

int main(int argc, char** argv) {
    using namespace so06_init_cuda;
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    CUDA_CHECK(cudaFree(0));

    std::string mode = "certify";
    uint32_t n_pa = 65536;
    std::string out_json = "";
    std::string out_dir = "";
    float cli_i_rest = -1.0f, cli_w_hab = -1.0f, cli_i_base = -1.0f;
    std::vector<uint64_t> seeds = {6001, 6002, 6003, 6004};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--npa" && i + 1 < argc) n_pa = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--i-rest" && i + 1 < argc) cli_i_rest = std::stof(argv[++i]);
        else if (a == "--w-hab" && i + 1 < argc) cli_w_hab = std::stof(argv[++i]);
        else if (a == "--i-base" && i + 1 < argc) cli_i_base = std::stof(argv[++i]);
        else if (a == "--seeds" && i + 1 < argc) {
            seeds.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) seeds.push_back(std::stoull(tok));
        }
    }

    if (mode == "certify") return run_certify();

    if (mode == "causal") {
        EndoConfig cfg;
        if (cli_i_rest >= 0.0f) cfg.g_I_rest = cli_i_rest;
        if (cli_w_hab >= 0.0f) cfg.g_w_hab = cli_w_hab;
        if (cli_i_base >= 0.0f) cfg.g_I_base = cli_i_base;
        cfg.n_pa = n_pa;
        if (n_pa == 4096) { cfg.w_pa = 64; cfg.h_pa = 64; cfg.n_sa = 2048; }
        else if (n_pa == 16384) { cfg.w_pa = 128; cfg.h_pa = 128; cfg.n_sa = 4096; }
        else if (n_pa == 65536) { cfg.w_pa = 256; cfg.h_pa = 256; cfg.n_sa = 4096; }

        const int PRE_STEPS = 720, T_EARLY = 900, T_FULL = 2400;
        const char* names[4] = {"SHAM_ZEROED", "WE_ONLY_SWAP", "FAST_ONLY_SWAP", "FREEZE_PLAST"};
        double agg_e[4][4]{}, agg_f[4][4]{};
        bool all_finite = true;
        auto t0 = std::chrono::steady_clock::now();

        std::ostringstream per_seed_json;
        per_seed_json << "[\n";
        for (size_t si = 0; si < seeds.size(); ++si) {
            uint64_t sd = seeds[si];
            EndoCudaState p0, p1;
            p0.init(cfg, sd, 4); pre_expose_port(p0, sd, 0, PRE_STEPS);
            p1.init(cfg, sd, 4); pre_expose_port(p1, sd, 1, PRE_STEPS);

            EndoCudaState arm;
            arm.init(cfg, sd, 4);

            std::ostringstream s_os;
            s_os << "{\n  \"seed\": " << sd << ",\n  \"n_pa\": " << n_pa << ",\n  \"arms\": {\n";
            for (int ci = 0; ci < 4; ++ci) {
                arm.copy_weights_from((ci == 1) ? p1 : p0);
                if (ci == 2) arm.copy_fast_slow_from(p1);
                else arm.zero_fast_slow_state();

                Rng ar(sd ^ 0x123456789abcdef0ULL), wr(sd ^ 0xfedcba9876543210ULL);
                ContinuousWorld w;
                w.init(cfg.n_sa, wr);
                int ce[4]{0,0,0,0}, cf[4]{0,0,0,0};
                for (int t = 0; t < T_FULL; ++t) {
                    int port = arm.step_pool_g(ar, true);
                    const auto* m = w.step_port(arm, port, wr);
                    arm.step_pool_a(m, m ? 1.0f : 0.0f, ci == 3);
                    cf[port]++;
                    if (t < T_EARLY) ce[port]++;
                }
                bool fin = arm.full_state_finite_audit();
                all_finite = all_finite && fin;
                double fe[4], ff[4];
                for (int p = 0; p < 4; ++p) {
                    fe[p] = ce[p] / static_cast<double>(T_EARLY);
                    ff[p] = cf[p] / static_cast<double>(T_FULL);
                    agg_e[ci][p] += fe[p] / seeds.size();
                    agg_f[ci][p] += ff[p] / seeds.size();
                }
                s_os << "    \"" << names[ci] << "\": {"
                     << "\"early900\": [" << fe[0] << "," << fe[1] << "," << fe[2] << "," << fe[3] << "], "
                     << "\"early_p0_minus_p1\": " << (fe[0] - fe[1]) << ", "
                     << "\"full2400\": [" << ff[0] << "," << ff[1] << "," << ff[2] << "," << ff[3] << "], "
                     << "\"full_p0_minus_p1\": " << (ff[0] - ff[1]) << ", "
                     << "\"finite_audit\": " << (fin ? "true" : "false") << "}"
                     << (ci < 3 ? ",\n" : "\n");
            }
            s_os << "  }\n}";
            if (!out_dir.empty()) {
                std::ofstream sf(out_dir + "/seed_" + std::to_string(sd) + ".json");
                sf << s_os.str() << "\n";
            }
            per_seed_json << "  " << s_os.str() << (si + 1 < seeds.size() ? ",\n" : "\n");
        }
        per_seed_json << "]";

        double elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::ostringstream os;
        os << "{\n  \"mode\": \"causal\",\n  \"n_pa\": " << n_pa << ",\n  \"pre_steps\": " << PRE_STEPS
           << ",\n  \"finite_audit\": " << (all_finite ? "true" : "false")
           << ",\n  \"elapsed_sec\": " << elapsed_sec << ",\n  \"mean\": {\n";
        for (int ci = 0; ci < 4; ++ci) {
            os << "    \"" << names[ci] << "\": {"
               << "\"early900\": [" << agg_e[ci][0] << "," << agg_e[ci][1] << "," << agg_e[ci][2] << "," << agg_e[ci][3] << "], "
               << "\"early_p0_minus_p1\": " << (agg_e[ci][0] - agg_e[ci][1]) << ", "
               << "\"full2400\": [" << agg_f[ci][0] << "," << agg_f[ci][1] << "," << agg_f[ci][2] << "," << agg_f[ci][3] << "], "
               << "\"full_p0_minus_p1\": " << (agg_f[ci][0] - agg_f[ci][1]) << "}"
               << (ci < 3 ? ",\n" : "\n");
        }
        os << "  },\n  \"per_seed\": " << per_seed_json.str() << "\n}\n";
        std::string res = os.str();
        std::printf("%s", res.c_str());
        if (!out_json.empty()) {
            std::ofstream ofs(out_json);
            ofs << res;
        }
        return all_finite ? 0 : 1;
    }

    if (mode == "scale") {
        EndoConfig cfg;
        if (cli_i_rest >= 0.0f) cfg.g_I_rest = cli_i_rest;
        if (cli_w_hab >= 0.0f) cfg.g_w_hab = cli_w_hab;
        if (cli_i_base >= 0.0f) cfg.g_I_base = cli_i_base;
        cfg.n_pa = n_pa;
        if (n_pa == 4096) { cfg.w_pa = 64; cfg.h_pa = 64; cfg.n_sa = 2048; }
        else if (n_pa == 16384) { cfg.w_pa = 128; cfg.h_pa = 128; cfg.n_sa = 4096; }
        else if (n_pa == 65536) { cfg.w_pa = 256; cfg.h_pa = 256; cfg.n_sa = 4096; }

        auto t0 = std::chrono::steady_clock::now();
        std::ostringstream os;
        os << "{\n  \"n_pa\": " << n_pa << ",\n  \"seeds\": [";
        for (size_t i = 0; i < seeds.size(); ++i) os << (i ? "," : "") << seeds[i];
        os << "],\n  \"part1\": {\n";

        struct PolItem { const char* name; Policy pol; };
        PolItem pols[] = {
            {"Endo_Substrate", Policy::ENDO_SUBSTRATE},
            {"UniformRandom", Policy::UNIFORM_RANDOM},
            {"ArgmaxNovelty", Policy::ARGMAX_NOVELTY},
        };
        for (int pi = 0; pi < 3; ++pi) {
            double mf[4]{}, mw23 = 0, mp1 = 0, mutil = 0, mdw = 0;
            uint64_t msw = 0;
            bool all_finite = true;
            for (uint64_t sd : seeds) {
                EndoCudaState st;
                st.init(cfg, sd, 4);
                pre_expose_port(st, sd, 0, 540);
                st.zero_fast_slow_state();
                auto m = run_lifetime(st, sd, pols[pi].pol, 4800, -1);
                for (int p = 0; p < 4; ++p) mf[p] += m.frac[p] / seeds.size();
                mw23 += m.w23 / seeds.size();
                mp1 += m.p1_recall / seeds.size();
                mutil += m.p1_util_per_sw / seeds.size();
                mdw += m.mean_dwell / seeds.size();
                msw += m.sensory_writes;
                all_finite = all_finite && st.full_state_finite_audit();
            }
            os << "    \"" << pols[pi].name << "\": {"
               << "\"frac\": [" << mf[0] << "," << mf[1] << "," << mf[2] << "," << mf[3] << "], "
               << "\"w23\": " << mw23 << ", \"p1_recall\": " << mp1
               << ", \"util_per_1k_sw\": " << mutil << ", \"mean_dwell\": " << mdw
               << ", \"mean_sw\": " << (static_cast<double>(msw) / seeds.size())
               << ", \"finite_audit\": " << (all_finite ? "true" : "false") << "}"
               << (pi < 2 ? ",\n" : "\n");
        }
        os << "  },\n  \"exp_c_midlife_4th_port\": {\n";
        for (int pi = 0; pi < 2; ++pi) {
            double pre[5]{}, post[5]{}, mw89 = 0, mp3 = 0;
            bool all_finite = true;
            for (uint64_t sd : seeds) {
                EndoCudaState st;
                st.init(cfg, sd, 5);
                pre_expose_port(st, sd, 0, 540);
                st.zero_fast_slow_state();
                // run_lifetime with p3_open_step=3200, T=6400
                auto m = run_lifetime(st, sd ^ 0x4444ULL, pols[pi].pol, 6400, 3200);
                for (int p = 0; p < 5; ++p) {
                    pre[p] += (2.0 * m.frac[p] - m.late_frac[p]) / seeds.size();
                    post[p] += m.late_frac[p] / seeds.size();
                }
                mw89 += m.w89 / seeds.size();
                mp3 += m.p3_recall / seeds.size();
                all_finite = all_finite && st.full_state_finite_audit();
            }
            os << "    \"" << pols[pi].name << "\": {"
               << "\"pre3200\": [" << pre[0] << "," << pre[1] << "," << pre[2] << "," << pre[3] << "," << pre[4] << "], "
               << "\"post3200\": [" << post[0] << "," << post[1] << "," << post[2] << "," << post[3] << "," << post[4] << "], "
               << "\"w89\": " << mw89 << ", \"p3_recall\": " << mp3
               << ", \"finite_audit\": " << (all_finite ? "true" : "false") << "}"
               << (pi < 1 ? ",\n" : "\n");
        }
        double elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        os << "  },\n  \"elapsed_sec\": " << elapsed_sec << "\n}\n";

        std::string res = os.str();
        std::printf("%s", res.c_str());
        if (!out_json.empty()) {
            std::ofstream ofs(out_json);
            ofs << res;
        }
        return 0;
    }

    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
