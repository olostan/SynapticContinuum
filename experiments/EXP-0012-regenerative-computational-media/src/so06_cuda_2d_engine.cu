// SO-06 Portable Batched SoA CUDA 2D-Torus Engine
// Supports sm_89 / sm_86 / sm_80 / sm_90, --fmad=false, cudaDeviceScheduleBlockingSync.
// Implements the 2D-torus STP + metaplasticity hot law (from so05_bridge1_v11_2d.cpp)
// with Structure-of-Arrays (SoA) coalesced memory layout, checkpoint/fork,
// interventions (ELAPSED_PASSIVE, SHAM_IDLE, FREEZE_PLAST), idle_sw tracking,
// and full-state finite audit.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

namespace so06_cuda {

static constexpr int K_PAT = 9;

enum class Intervention : uint32_t {
    NONE = 0,
    ELAPSED_PASSIVE = 1,
    SHAM_IDLE = 2,
    FREEZE_PLAST = 3
};

struct EngineConfig {
    uint32_t n_sa = 2048;
    uint32_t w_pa = 128;
    uint32_t h_pa = 64;
    uint32_t n_pa = 8192;
    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a = 256;

    float sens_gain = 1.85f;
    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_hebb = 0.050f;
    float w_prot_th = 0.025f;
    float w_prot_leak = 0.02f;
    float w_budget = 3.20f;
    bool nonadj_perm = false;

    float e_act_th = 0.14f;
    float e_fast_decay = 0.9375f;
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.980f;
    float e_slow_rate = 0.12f;
    float e_slow_floor = 0.10f;

    float post_plast_th = 0.25f;
    float pre_quiet_th = 0.12f;
    float eta_hebb = 0.14f;
    float eta_fast = 5.00f;
    float eta_slow = 1.40f;
    float w_decay = 0.00001f;

    float fire_th = 0.16f;
    float intra_gain = 0.70f;
    float rec_drive_gain = 0.96f;
    float g_inh = 8.50f;
    float div_norm = 0.65f;
    float fat_gain = 0.40f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_th = 0.12f;

    float stp_u = 0.14f;
    float stp_recov = 0.012f;

    float bump_amp = 0.75f;
    float bump_sigma = 10.0f;
    float inv_2sig2 = 1.0f / (2.0f * 10.0f * 10.0f);
    uint32_t B = 1;
};

struct StepInput {
    int32_t sens_pat = -1;
    float sens_weight = 0.0f;
    uint32_t iv = 0;
    uint32_t has_bump = 0;
    float bump_cx = 0.0f;
    float bump_cy = 0.0f;
    float bump_scale = 1.0f;
};

// Deterministic splitmix64 RNG matching common.hpp style for topology init
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform01_f() {
        return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
    }
    float uniform_f(float lo, float hi) { return lo + (hi - lo) * uniform01_f(); }
    uint32_t randint(uint32_t n) { return static_cast<uint32_t>(next_u64() % n); }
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
// CUDA Kernels (SoA, coalesced)
// ============================================================================

__global__ void k_sa_step(
    const float* __restrict__ pat_masks,
    const float* __restrict__ sa_cur,
    float* __restrict__ sa_nxt,
    const StepInput* __restrict__ inputs,
    uint32_t n_sa,
    uint32_t B)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t arm = blockIdx.y;
    if (i >= n_sa || arm >= B) return;

    StepInput inp = inputs[arm];
    bool has_sens = (inp.sens_pat >= 0 && inp.sens_pat < K_PAT && inp.sens_weight != 0.0f);
    float drive = has_sens ? (inp.sens_weight * pat_masks[static_cast<size_t>(inp.sens_pat) * n_sa + i]) : 0.0f;
    size_t off = static_cast<size_t>(arm) * n_sa + i;
    sa_nxt[off] = clampf(0.40f * sa_cur[off] + 0.60f * drive, 0.0f, 1.0f);
}

// Deterministic single-block-per-arm reduction (zero atomics)
__global__ void k_reduce_mean_a(
    const float* __restrict__ pa_a_cur,
    float* __restrict__ mean_a_out,
    uint32_t n_pa,
    uint32_t B)
{
    uint32_t tid = threadIdx.x;
    uint32_t arm = blockIdx.y;
    if (arm >= B) return;

    size_t base = static_cast<size_t>(arm) * n_pa;
    float lsum = 0.0f;
    for (uint32_t i = tid; i < n_pa; i += blockDim.x) {
        lsum += pa_a_cur[base + i];
    }

    __shared__ float smem[256];
    smem[tid] = lsum;
    __syncthreads();

    for (uint32_t off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }

    if (tid == 0) {
        mean_a_out[arm] = smem[0] / static_cast<float>(n_pa);
    }
}

__global__ void k_pa_step(
    const uint32_t* __restrict__ pa_sa_src,   // [n_pa * k_sa_to_a] or [k * n_pa + i] -> use [k * n_pa + i]
    const uint32_t* __restrict__ pa_rec_src,  // [k_rec_a * n_pa] coalesced
    const float* __restrict__ pa_jit,
    const uint8_t* __restrict__ sil_mask,     // [B * n_pa]
    const float* __restrict__ sa_cur,         // [B * n_sa]
    const float* __restrict__ pa_a_cur,       // [B * n_pa]
    const float* __restrict__ pa_q_cur,
    const float* __restrict__ pa_efast_cur,
    const float* __restrict__ pa_eslow_cur,
    const float* __restrict__ pa_xstp_cur,
    float* __restrict__ pa_a_nxt,
    float* __restrict__ pa_q_nxt,
    float* __restrict__ pa_efast_nxt,
    float* __restrict__ pa_eslow_nxt,
    float* __restrict__ pa_xstp_nxt,
    float* __restrict__ pa_rec_w,             // [B * k_rec_a * n_pa] coalesced
    const float* __restrict__ mean_a_buf,     // [B]
    const StepInput* __restrict__ inputs,     // [B]
    EngineConfig c)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t arm = blockIdx.y;
    if (i >= c.n_pa || arm >= c.B) return;

    StepInput inp = inputs[arm];
    bool has_sens = (inp.sens_pat >= 0 && inp.sens_pat < K_PAT && inp.sens_weight != 0.0f);
    bool cut_bga = (inp.iv == static_cast<uint32_t>(Intervention::ELAPSED_PASSIVE));
    bool cut_inter = (inp.iv == static_cast<uint32_t>(Intervention::SHAM_IDLE));
    bool freeze_plast = (inp.iv == static_cast<uint32_t>(Intervention::ELAPSED_PASSIVE) ||
                         inp.iv == static_cast<uint32_t>(Intervention::FREEZE_PLAST));

    size_t sa_off = static_cast<size_t>(arm) * c.n_sa;
    size_t pa_off = static_cast<size_t>(arm) * c.n_pa;
    size_t w_off  = static_cast<size_t>(arm) * c.k_rec_a * c.n_pa;

    float jit = pa_jit[i];
    float sa_sum = 0.0f;
    for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
        uint32_t src_idx = pa_sa_src[static_cast<size_t>(k) * c.n_pa + i];
        sa_sum += sa_cur[sa_off + src_idx];
    }
    float coinc = c.sens_gain * fmaxf(0.0f, (sa_sum / static_cast<float>(c.k_sa_to_a)) - 0.18f);

    float rec_drive = 0.0f, intra_a = 0.0f;
    if (!cut_inter) {
        for (uint32_t k = 0; k < c.k_rec_a; ++k) {
            size_t e = static_cast<size_t>(k) * c.n_pa + i;
            uint32_t j = pa_rec_src[e];
            float w = pa_rec_w[w_off + e];
            float xj = pa_xstp_cur[pa_off + j];
            rec_drive += w * (xj * pa_efast_cur[pa_off + j]);
            intra_a   += w * (xj * pa_a_cur[pa_off + j]);
        }
    }

    float endo_in = 0.0f;
    if (!cut_bga && !has_sens && inp.has_bump != 0u) {
        float d2 = torus_dist2(i, c.w_pa, c.h_pa, inp.bump_cx, inp.bump_cy);
        if (inp.iv == static_cast<uint32_t>(Intervention::SHAM_IDLE)) {
            float sham_sig = 18.0f * (static_cast<float>(c.w_pa) / 128.0f);
            float inv_s2 = 1.0f / (2.0f * sham_sig * sham_sig);
            endo_in = (1.65f * c.bump_amp) * expf(-d2 * inv_s2);
        } else {
            endo_in = (c.bump_amp * inp.bump_scale) * expf(-d2 * c.inv_2sig2);
        }
    }

    float u = pa_a_cur[pa_off + i];
    float fat_q = pa_q_cur[pa_off + i];
    float ef_i = pa_efast_cur[pa_off + i];
    float es_i = pa_eslow_cur[pa_off + i];
    float x_i = pa_xstp_cur[pa_off + i];

    float global_inh = c.g_inh * mean_a_buf[arm];
    float fat_term = c.fat_gain * fat_q * fat_q;
    float drive = jit * (coinc + endo_in + c.rec_drive_gain * rec_drive + c.intra_gain * intra_a
                         - global_inh - fat_term);
    float th = c.fire_th * jit;
    float fire = (drive > th) ? (tanhf(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

    float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
    if (sil_mask[pa_off + i] != 0) un = 0.0f;
    float qn = clampf((1.0f - c.fat_recov) * fat_q + c.fat_rate * fmaxf(0.0f, u - c.fat_th), 0.0f, 1.0f);

    float act_exc = fmaxf(0.0f, u - c.e_act_th);
    float efn = clampf(c.e_fast_decay * ef_i + c.e_fast_rate * act_exc, 0.0f, 1.0f);
    float esn = clampf(c.e_slow_decay * es_i + c.e_slow_rate * act_exc, 0.0f, 1.0f);
    float xn  = clampf(x_i + c.stp_recov * (1.0f - x_i) - c.stp_u * u * x_i, 0.05f, 1.0f);

    pa_a_nxt[pa_off + i] = un;
    pa_q_nxt[pa_off + i] = qn;
    pa_efast_nxt[pa_off + i] = efn;
    pa_eslow_nxt[pa_off + i] = esn;
    pa_xstp_nxt[pa_off + i] = xn;

    if (!freeze_plast) {
        float post_exc = fmaxf(0.0f, un - c.post_plast_th);
        float prot_sum = 0.0f, soft_sum = 0.0f;
        for (uint32_t k = 0; k < c.k_rec_a; ++k) {
            size_t e = static_cast<size_t>(k) * c.n_pa + i;
            uint32_t j = pa_rec_src[e];
            float w = pa_rec_w[w_off + e];
            float dw = -c.w_decay * (w - c.w_init);
            if (post_exc > 0.0f) {
                float aj = pa_a_cur[pa_off + j];
                if (aj >= c.pre_quiet_th) {
                    float pre_co = fmaxf(0.0f, aj - c.pre_quiet_th);
                    dw += c.eta_hebb * pre_co * post_exc * fmaxf(0.0f, c.w_max_hebb - w);
                } else {
                    float ef = pa_efast_cur[pa_off + j];
                    float es = fmaxf(0.0f, pa_eslow_cur[pa_off + j] - c.e_slow_floor);
                    if (ef > 0.02f) dw += c.eta_fast * ef * post_exc * (c.w_max - w);
                    if (es > 0.0f)  dw += c.eta_slow * es * post_exc * (c.w_max - w);
                }
            }
            w = clampf(w + dw, 0.0f, c.w_max);
            pa_rec_w[w_off + e] = w;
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
                    float w = pa_rec_w[w_off + e];
                    float sf = (w > c.w_prot_th) ? c.w_prot_leak : 1.0f;
                    pa_rec_w[w_off + e] = w * ((1.0f - sf) + sc_soft * sf);
                }
            } else {
                float sc = c.w_budget / w_sum;
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    pa_rec_w[w_off + static_cast<size_t>(k) * c.n_pa + i] *= sc;
                }
            }
        }
    }
}

__global__ void k_audit_finite(const float* __restrict__ arr, size_t n, uint32_t* __restrict__ bad_flag) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (!isfinite(arr[idx])) {
            atomicExch(bad_flag, 1u);
        }
    }
}

// ============================================================================
// Host + Device Engine Wrapper
// ============================================================================

struct ArmCheckpoint {
    std::vector<float> sa_a, pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_rec_w;
    std::vector<uint8_t> sil_mask;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t idle_sw = 0;
};

class Cuda2DEngine {
public:
    EngineConfig cfg;
    std::vector<uint64_t> step_count;
    std::vector<uint64_t> sensory_writes;
    std::vector<uint64_t> idle_sw;

    // Host topology copies for parity & inspection
    std::vector<float> h_pat_masks;
    std::vector<uint32_t> h_pa_sa_src;   // [k_sa_to_a * n_pa]
    std::vector<uint32_t> h_pa_rec_src;  // [k_rec_a * n_pa]
    std::vector<float> h_pa_jit;
    std::vector<float> h_pa_rec_w_init;  // [k_rec_a * n_pa]

    // Device buffers
    float *d_pat_masks = nullptr, *d_pa_jit = nullptr;
    uint32_t *d_pa_sa_src = nullptr, *d_pa_rec_src = nullptr;
    uint8_t *d_sil_mask = nullptr;
    float *d_sa_cur = nullptr, *d_sa_nxt = nullptr;
    float *d_pa_a_cur = nullptr, *d_pa_a_nxt = nullptr;
    float *d_pa_q_cur = nullptr, *d_pa_q_nxt = nullptr;
    float *d_pa_efast_cur = nullptr, *d_pa_efast_nxt = nullptr;
    float *d_pa_eslow_cur = nullptr, *d_pa_eslow_nxt = nullptr;
    float *d_pa_xstp_cur = nullptr, *d_pa_xstp_nxt = nullptr;
    float *d_pa_rec_w = nullptr;
    float *d_mean_a = nullptr;
    StepInput *d_inputs = nullptr;
    uint32_t *d_bad_flag = nullptr;

    ~Cuda2DEngine() { free_device(); }

    void free_device() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_pat_masks); cf(d_pa_jit); cf(d_pa_sa_src); cf(d_pa_rec_src);
        cf(d_sil_mask); cf(d_sa_cur); cf(d_sa_nxt);
        cf(d_pa_a_cur); cf(d_pa_a_nxt); cf(d_pa_q_cur); cf(d_pa_q_nxt);
        cf(d_pa_efast_cur); cf(d_pa_efast_nxt); cf(d_pa_eslow_cur); cf(d_pa_eslow_nxt);
        cf(d_pa_xstp_cur); cf(d_pa_xstp_nxt); cf(d_pa_rec_w);
        cf(d_mean_a); cf(d_inputs); cf(d_bad_flag);
    }

    void init(const EngineConfig& c, uint64_t seed) {
        free_device();
        cfg = c;
        cfg.inv_2sig2 = 1.0f / (2.0f * c.bump_sigma * c.bump_sigma);

        step_count.assign(c.B, 0);
        sensory_writes.assign(c.B, 0);
        idle_sw.assign(c.B, 0);

        Rng rng(seed);
        h_pat_masks.assign(static_cast<size_t>(K_PAT) * c.n_sa, 0.0f);
        uint32_t blk = c.n_sa / K_PAT;
        for (int p = 0; p < K_PAT; ++p) {
            uint32_t lo = static_cast<uint32_t>(p) * blk;
            uint32_t hi = std::min(c.n_sa, lo + blk);
            for (uint32_t i = lo; i < hi; ++i) {
                h_pat_masks[static_cast<size_t>(p) * c.n_sa + i] = 1.0f;
            }
        }

        static constexpr std::array<int, K_PAT> kNonAdj = {7, 2, 5, 0, 4, 8, 1, 6, 3};
        std::array<float, K_PAT> cx{}, cy{};
        for (int p = 0; p < K_PAT; ++p) {
            int tile = c.nonadj_perm ? kNonAdj[p] : p;
            cx[p] = std::fmod((tile % 3) * (c.w_pa / 3.0f) + (c.w_pa / 6.0f) + rng.uniform_f(-4.0f, 4.0f) + c.w_pa, static_cast<float>(c.w_pa));
            cy[p] = std::fmod((tile / 3) * (c.h_pa / 3.0f) + (c.h_pa / 6.0f) + rng.uniform_f(-2.0f, 2.0f) + c.h_pa, static_cast<float>(c.h_pa));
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

        // Allocate device buffers
        size_t sa_tot = static_cast<size_t>(c.B) * c.n_sa;
        size_t pa_tot = static_cast<size_t>(c.B) * c.n_pa;
        size_t w_arm  = static_cast<size_t>(c.k_rec_a) * c.n_pa;
        size_t w_tot  = static_cast<size_t>(c.B) * w_arm;

        CUDA_CHECK(cudaMalloc(&d_pat_masks, h_pat_masks.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_jit, h_pa_jit.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_sa_src, h_pa_sa_src.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_src, h_pa_rec_src.size() * sizeof(uint32_t)));

        CUDA_CHECK(cudaMemcpy(d_pat_masks, h_pat_masks.data(), h_pat_masks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_jit, h_pa_jit.data(), h_pa_jit.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_sa_src, h_pa_sa_src.data(), h_pa_sa_src.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_src, h_pa_rec_src.data(), h_pa_rec_src.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_sil_mask, pa_tot * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(d_sil_mask, 0, pa_tot * sizeof(uint8_t)));

        CUDA_CHECK(cudaMalloc(&d_sa_cur, sa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sa_nxt, sa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_a_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_a_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_q_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_q_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_efast_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_efast_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_eslow_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_eslow_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_xstp_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_xstp_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_w, w_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mean_a, c.B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inputs, c.B * sizeof(StepInput)));
        CUDA_CHECK(cudaMalloc(&d_bad_flag, sizeof(uint32_t)));

        CUDA_CHECK(cudaMemset(d_sa_cur, 0, sa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_sa_nxt, 0, sa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_a_cur, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_a_nxt, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_q_cur, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_q_nxt, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_efast_cur, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_efast_nxt, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_eslow_cur, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_eslow_nxt, 0, pa_tot * sizeof(float)));
        std::vector<float> ones(pa_tot, 1.0f);
        CUDA_CHECK(cudaMemcpy(d_pa_xstp_cur, ones.data(), pa_tot * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_xstp_nxt, ones.data(), pa_tot * sizeof(float), cudaMemcpyHostToDevice));

        for (uint32_t b = 0; b < c.B; ++b) {
            CUDA_CHECK(cudaMemcpy(d_pa_rec_w + static_cast<size_t>(b) * w_arm,
                                  h_pa_rec_w_init.data(), w_arm * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    void step_batch(const std::vector<StepInput>& inputs, bool is_idle_phase = false) {
        for (uint32_t b = 0; b < cfg.B; ++b) {
            bool has_sens = (inputs[b].sens_pat >= 0 && inputs[b].sens_pat < K_PAT && inputs[b].sens_weight != 0.0f);
            if (has_sens) {
                sensory_writes[b]++;
                if (is_idle_phase) idle_sw[b]++;
            }
            step_count[b]++;
        }
        CUDA_CHECK(cudaMemcpy(d_inputs, inputs.data(), cfg.B * sizeof(StepInput), cudaMemcpyHostToDevice));

        const uint32_t blk = 256;
        dim3 grid_sa((cfg.n_sa + blk - 1) / blk, cfg.B);
        k_sa_step<<<grid_sa, blk>>>(d_pat_masks, d_sa_cur, d_sa_nxt, d_inputs, cfg.n_sa, cfg.B);

        dim3 grid_red(1, cfg.B);
        k_reduce_mean_a<<<grid_red, 256>>>(d_pa_a_cur, d_mean_a, cfg.n_pa, cfg.B);

        dim3 grid_pa((cfg.n_pa + blk - 1) / blk, cfg.B);
        k_pa_step<<<grid_pa, blk>>>(
            d_pa_sa_src, d_pa_rec_src, d_pa_jit, d_sil_mask,
            d_sa_cur, d_pa_a_cur, d_pa_q_cur, d_pa_efast_cur, d_pa_eslow_cur, d_pa_xstp_cur,
            d_pa_a_nxt, d_pa_q_nxt, d_pa_efast_nxt, d_pa_eslow_nxt, d_pa_xstp_nxt,
            d_pa_rec_w, d_mean_a, d_inputs, cfg);

        std::swap(d_sa_cur, d_sa_nxt);
        std::swap(d_pa_a_cur, d_pa_a_nxt);
        std::swap(d_pa_q_cur, d_pa_q_nxt);
        std::swap(d_pa_efast_cur, d_pa_efast_nxt);
        std::swap(d_pa_eslow_cur, d_pa_eslow_nxt);
        std::swap(d_pa_xstp_cur, d_pa_xstp_nxt);
    }

    void fork_arm(uint32_t src_arm, uint32_t dst_arm) {
        size_t sa_off_s = static_cast<size_t>(src_arm) * cfg.n_sa;
        size_t sa_off_d = static_cast<size_t>(dst_arm) * cfg.n_sa;
        size_t pa_off_s = static_cast<size_t>(src_arm) * cfg.n_pa;
        size_t pa_off_d = static_cast<size_t>(dst_arm) * cfg.n_pa;
        size_t w_arm = static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa;

        CUDA_CHECK(cudaMemcpy(d_sa_cur + sa_off_d, d_sa_cur + sa_off_s, cfg.n_sa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_a_cur + pa_off_d, d_pa_a_cur + pa_off_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_q_cur + pa_off_d, d_pa_q_cur + pa_off_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_efast_cur + pa_off_d, d_pa_efast_cur + pa_off_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_eslow_cur + pa_off_d, d_pa_eslow_cur + pa_off_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_xstp_cur + pa_off_d, d_pa_xstp_cur + pa_off_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_sil_mask + pa_off_d, d_sil_mask + pa_off_s, cfg.n_pa * sizeof(uint8_t), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w + static_cast<size_t>(dst_arm) * w_arm,
                              d_pa_rec_w + static_cast<size_t>(src_arm) * w_arm,
                              w_arm * sizeof(float), cudaMemcpyDeviceToDevice));
        step_count[dst_arm] = step_count[src_arm];
        sensory_writes[dst_arm] = sensory_writes[src_arm];
        idle_sw[dst_arm] = idle_sw[src_arm];
    }

    ArmCheckpoint save_checkpoint(uint32_t arm) {
        CUDA_CHECK(cudaDeviceSynchronize());
        ArmCheckpoint ck;
        ck.sa_a.resize(cfg.n_sa);
        ck.pa_a.resize(cfg.n_pa);
        ck.pa_q.resize(cfg.n_pa);
        ck.pa_efast.resize(cfg.n_pa);
        ck.pa_eslow.resize(cfg.n_pa);
        ck.pa_xstp.resize(cfg.n_pa);
        ck.sil_mask.resize(cfg.n_pa);
        size_t w_arm = static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa;
        ck.pa_rec_w.resize(w_arm);

        size_t sa_off = static_cast<size_t>(arm) * cfg.n_sa;
        size_t pa_off = static_cast<size_t>(arm) * cfg.n_pa;
        CUDA_CHECK(cudaMemcpy(ck.sa_a.data(), d_sa_cur + sa_off, cfg.n_sa * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ck.pa_a.data(), d_pa_a_cur + pa_off, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ck.pa_q.data(), d_pa_q_cur + pa_off, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ck.pa_efast.data(), d_pa_efast_cur + pa_off, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ck.pa_eslow.data(), d_pa_eslow_cur + pa_off, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ck.pa_xstp.data(), d_pa_xstp_cur + pa_off, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ck.sil_mask.data(), d_sil_mask + pa_off, cfg.n_pa * sizeof(uint8_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ck.pa_rec_w.data(), d_pa_rec_w + static_cast<size_t>(arm) * w_arm, w_arm * sizeof(float), cudaMemcpyDeviceToHost));
        ck.step_count = step_count[arm];
        ck.sensory_writes = sensory_writes[arm];
        ck.idle_sw = idle_sw[arm];
        return ck;
    }

    void restore_checkpoint(uint32_t arm, const ArmCheckpoint& ck) {
        size_t sa_off = static_cast<size_t>(arm) * cfg.n_sa;
        size_t pa_off = static_cast<size_t>(arm) * cfg.n_pa;
        size_t w_arm = static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa;
        CUDA_CHECK(cudaMemcpy(d_sa_cur + sa_off, ck.sa_a.data(), cfg.n_sa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_a_cur + pa_off, ck.pa_a.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_q_cur + pa_off, ck.pa_q.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_efast_cur + pa_off, ck.pa_efast.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_eslow_cur + pa_off, ck.pa_eslow.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_xstp_cur + pa_off, ck.pa_xstp.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sil_mask + pa_off, ck.sil_mask.data(), cfg.n_pa * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w + static_cast<size_t>(arm) * w_arm, ck.pa_rec_w.data(), w_arm * sizeof(float), cudaMemcpyHostToDevice));
        step_count[arm] = ck.step_count;
        sensory_writes[arm] = ck.sensory_writes;
        idle_sw[arm] = ck.idle_sw;
    }

    bool full_state_finite_audit() {
        CUDA_CHECK(cudaMemset(d_bad_flag, 0, sizeof(uint32_t)));
        size_t sa_tot = static_cast<size_t>(cfg.B) * cfg.n_sa;
        size_t pa_tot = static_cast<size_t>(cfg.B) * cfg.n_pa;
        size_t w_tot  = static_cast<size_t>(cfg.B) * cfg.k_rec_a * cfg.n_pa;
        auto chk = [&](const float* ptr, size_t n) {
            uint32_t blk = 256;
            uint32_t grd = static_cast<uint32_t>((n + blk - 1) / blk);
            k_audit_finite<<<grd, blk>>>(ptr, n, d_bad_flag);
        };
        chk(d_sa_cur, sa_tot);
        chk(d_pa_a_cur, pa_tot);
        chk(d_pa_q_cur, pa_tot);
        chk(d_pa_efast_cur, pa_tot);
        chk(d_pa_eslow_cur, pa_tot);
        chk(d_pa_xstp_cur, pa_tot);
        chk(d_pa_rec_w, w_tot);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&bad, d_bad_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return bad == 0;
    }
};

// ============================================================================
// CPU Reference (1-arm exact match for parity certification)
// ============================================================================

struct CpuRefState {
    EngineConfig c;
    std::vector<float> pat_masks, pa_jit, pa_rec_w;
    std::vector<uint32_t> pa_sa_src, pa_rec_src;
    std::vector<uint8_t> sil_mask;
    std::vector<float> sa_a, pa_a, pa_q, pa_efast, pa_eslow, pa_xstp;

    void init_from(const Cuda2DEngine& eng) {
        c = eng.cfg;
        pat_masks = eng.h_pat_masks;
        pa_sa_src = eng.h_pa_sa_src;
        pa_rec_src = eng.h_pa_rec_src;
        pa_jit = eng.h_pa_jit;
        pa_rec_w = eng.h_pa_rec_w_init;
        sil_mask.assign(c.n_pa, 0);
        sa_a.assign(c.n_sa, 0.0f);
        pa_a.assign(c.n_pa, 0.0f);
        pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f);
        pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f);
    }

    void step(const StepInput& inp) {
        bool has_sens = (inp.sens_pat >= 0 && inp.sens_pat < K_PAT && inp.sens_weight != 0.0f);
        std::vector<float> sa_n(c.n_sa);
        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (inp.sens_weight * pat_masks[static_cast<size_t>(inp.sens_pat) * c.n_sa + i]) : 0.0f;
            sa_n[i] = clampf(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
        }

        float sum_a = 0.0f;
        for (uint32_t i = 0; i < c.n_pa; ++i) sum_a += pa_a[i];
        float mean_a = sum_a / static_cast<float>(c.n_pa);

        bool cut_bga = (inp.iv == static_cast<uint32_t>(Intervention::ELAPSED_PASSIVE));
        bool cut_inter = (inp.iv == static_cast<uint32_t>(Intervention::SHAM_IDLE));
        bool freeze_plast = (inp.iv == static_cast<uint32_t>(Intervention::ELAPSED_PASSIVE) ||
                             inp.iv == static_cast<uint32_t>(Intervention::FREEZE_PLAST));

        std::vector<float> pa_a_n(c.n_pa), pa_q_n(c.n_pa), pa_ef_n(c.n_pa), pa_es_n(c.n_pa), pa_x_n(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float jit = pa_jit[i];
            float sa_sum = 0.0f;
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                sa_sum += sa_a[pa_sa_src[static_cast<size_t>(k) * c.n_pa + i]];
            }
            float coinc = c.sens_gain * std::max(0.0f, (sa_sum / static_cast<float>(c.k_sa_to_a)) - 0.18f);

            float rec_drive = 0.0f, intra_a = 0.0f;
            if (!cut_inter) {
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    size_t e = static_cast<size_t>(k) * c.n_pa + i;
                    uint32_t j = pa_rec_src[e];
                    float w = pa_rec_w[e];
                    rec_drive += w * (pa_xstp[j] * pa_efast[j]);
                    intra_a   += w * (pa_xstp[j] * pa_a[j]);
                }
            }

            float endo_in = 0.0f;
            if (!cut_bga && !has_sens && inp.has_bump != 0u) {
                float d2 = torus_dist2(i, c.w_pa, c.h_pa, inp.bump_cx, inp.bump_cy);
                if (inp.iv == static_cast<uint32_t>(Intervention::SHAM_IDLE)) {
                    float sham_sig = 18.0f * (static_cast<float>(c.w_pa) / 128.0f);
                    float inv_s2 = 1.0f / (2.0f * sham_sig * sham_sig);
                    endo_in = (1.65f * c.bump_amp) * std::exp(-d2 * inv_s2);
                } else {
                    endo_in = (c.bump_amp * inp.bump_scale) * std::exp(-d2 * c.inv_2sig2);
                }
            }

            float u = pa_a[i], fat_q = pa_q[i];
            float global_inh = c.g_inh * mean_a;
            float fat_term = c.fat_gain * fat_q * fat_q;
            float drive = jit * (coinc + endo_in + c.rec_drive_gain * rec_drive + c.intra_gain * intra_a
                                 - global_inh - fat_term);
            float th = c.fire_th * jit;
            float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

            float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
            if (sil_mask[i] != 0) un = 0.0f;
            float qn = clampf((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);
            float act_exc = std::max(0.0f, u - c.e_act_th);
            float efn = clampf(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
            float esn = clampf(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
            float xn  = clampf(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);

            pa_a_n[i] = un; pa_q_n[i] = qn; pa_ef_n[i] = efn; pa_es_n[i] = esn; pa_x_n[i] = xn;

            if (!freeze_plast) {
                float post_exc = std::max(0.0f, un - c.post_plast_th);
                float prot_sum = 0.0f, soft_sum = 0.0f;
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    size_t e = static_cast<size_t>(k) * c.n_pa + i;
                    uint32_t j = pa_rec_src[e];
                    float w = pa_rec_w[e];
                    float dw = -c.w_decay * (w - c.w_init);
                    if (post_exc > 0.0f) {
                        if (pa_a[j] >= c.pre_quiet_th) {
                            float pre_co = std::max(0.0f, pa_a[j] - c.pre_quiet_th);
                            dw += c.eta_hebb * pre_co * post_exc * std::max(0.0f, c.w_max_hebb - w);
                        } else {
                            float ef = pa_efast[j];
                            float es = std::max(0.0f, pa_eslow[j] - c.e_slow_floor);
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
        sa_a.swap(sa_n); pa_a.swap(pa_a_n); pa_q.swap(pa_q_n);
        pa_efast.swap(pa_ef_n); pa_eslow.swap(pa_es_n); pa_xstp.swap(pa_x_n);
    }
};

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

static int run_certify() {
    // 1. CPU vs GPU 1-step & 5-step parity (with sensory drive + idle bump)
    EngineConfig cfg;
    cfg.B = 1;
    cfg.n_pa = 8192;
    cfg.w_pa = 128;
    cfg.h_pa = 64;

    Cuda2DEngine eng;
    eng.init(cfg, 6001);
    CpuRefState cpu;
    cpu.init_from(eng);

    std::vector<StepInput> seq = {
        {0, 1.0f, 0, 0, 0.0f, 0.0f, 1.0f},  // Sensory pat 0
        {0, 1.0f, 0, 0, 0.0f, 0.0f, 1.0f},
        {1, 1.0f, 0, 0, 0.0f, 0.0f, 1.0f},  // Sensory pat 1
        {-1, 0.0f, 0, 1, 32.0f, 16.0f, 1.0f}, // Idle bump
        {-1, 0.0f, 0, 0, 0.0f, 0.0f, 1.0f},   // Free idle
    };

    // 1-step parity check first
    eng.step_batch({seq[0]}, false);
    cpu.step(seq[0]);
    ArmCheckpoint ck1 = eng.save_checkpoint(0);
    float d1_a = max_abs_diff(ck1.pa_a, cpu.pa_a);
    float d1_q = max_abs_diff(ck1.pa_q, cpu.pa_q);
    float d1_ef = max_abs_diff(ck1.pa_efast, cpu.pa_efast);
    float d1_es = max_abs_diff(ck1.pa_eslow, cpu.pa_eslow);
    float d1_x = max_abs_diff(ck1.pa_xstp, cpu.pa_xstp);
    float d1_w = max_abs_diff(ck1.pa_rec_w, cpu.pa_rec_w);
    float d1_sa = max_abs_diff(ck1.sa_a, cpu.sa_a);
    float d1_max = std::max({d1_a, d1_q, d1_ef, d1_es, d1_x, d1_w, d1_sa});

    // Remaining 4 steps
    for (size_t s = 1; s < seq.size(); ++s) {
        bool is_idle = (seq[s].sens_pat < 0);
        eng.step_batch({seq[s]}, is_idle);
        cpu.step(seq[s]);
    }
    ArmCheckpoint ck5 = eng.save_checkpoint(0);
    float d5_max = std::max({
        max_abs_diff(ck5.pa_a, cpu.pa_a),
        max_abs_diff(ck5.pa_q, cpu.pa_q),
        max_abs_diff(ck5.pa_efast, cpu.pa_efast),
        max_abs_diff(ck5.pa_eslow, cpu.pa_eslow),
        max_abs_diff(ck5.pa_xstp, cpu.pa_xstp),
        max_abs_diff(ck5.pa_rec_w, cpu.pa_rec_w),
        max_abs_diff(ck5.sa_a, cpu.sa_a),
    });
    bool finite1 = eng.full_state_finite_audit();

    // 2. B=4 cross-arm isolation & checkpoint/fork test
    EngineConfig cfg4 = cfg;
    cfg4.B = 4;
    Cuda2DEngine eng4;
    eng4.init(cfg4, 6001);
    // Run 3 sensory steps identically on all 4 arms, then fork arm 0 -> 1,2,3
    for (int s = 0; s < 3; ++s) {
        std::vector<StepInput> inps(4, seq[s]);
        eng4.step_batch(inps, false);
    }
    for (uint32_t b = 1; b < 4; ++b) eng4.fork_arm(0, b);
    ArmCheckpoint iso_ref = eng4.save_checkpoint(0);

    // Run arm 0 with NONE, arm 1 with ELAPSED_PASSIVE, arm 2 with SHAM_IDLE, arm 3 with FREEZE_PLAST
    std::vector<StepInput> div_inps = {
        {-1, 0.0f, static_cast<uint32_t>(Intervention::NONE), 1, 20.0f, 10.0f, 1.0f},
        {-1, 0.0f, static_cast<uint32_t>(Intervention::ELAPSED_PASSIVE), 1, 20.0f, 10.0f, 1.0f},
        {-1, 0.0f, static_cast<uint32_t>(Intervention::SHAM_IDLE), 1, 20.0f, 10.0f, 1.0f},
        {-1, 0.0f, static_cast<uint32_t>(Intervention::FREEZE_PLAST), 1, 20.0f, 10.0f, 1.0f},
    };
    eng4.step_batch(div_inps, true);
    ArmCheckpoint arm0_after = eng4.save_checkpoint(0);

    // Now run a standalone B=1 engine with the exact same sequence as arm 0
    EngineConfig cfg1 = cfg;
    cfg1.B = 1;
    Cuda2DEngine eng_solo;
    eng_solo.init(cfg1, 6001);
    for (int s = 0; s < 3; ++s) eng_solo.step_batch({seq[s]}, false);
    eng_solo.step_batch({div_inps[0]}, true);
    ArmCheckpoint solo_after = eng_solo.save_checkpoint(0);

    float iso_diff = std::max({
        max_abs_diff(arm0_after.pa_a, solo_after.pa_a),
        max_abs_diff(arm0_after.pa_q, solo_after.pa_q),
        max_abs_diff(arm0_after.pa_efast, solo_after.pa_efast),
        max_abs_diff(arm0_after.pa_eslow, solo_after.pa_eslow),
        max_abs_diff(arm0_after.pa_xstp, solo_after.pa_xstp),
        max_abs_diff(arm0_after.pa_rec_w, solo_after.pa_rec_w),
        max_abs_diff(arm0_after.sa_a, solo_after.sa_a),
    });

    // Verify restore_checkpoint restores exact state
    eng4.restore_checkpoint(0, iso_ref);
    ArmCheckpoint restored = eng4.save_checkpoint(0);
    float ckpt_diff = max_abs_diff(restored.pa_a, iso_ref.pa_a);

    bool finite4 = eng4.full_state_finite_audit();
    bool pass = (d1_max <= 1e-6f) && (d5_max <= 1e-6f) && (iso_diff == 0.0f) && (ckpt_diff == 0.0f) && finite1 && finite4 && (eng4.idle_sw[0] == 0);

    std::printf(
        "{\n"
        "  \"certify\": \"%s\",\n"
        "  \"parity_1step_max_diff\": %.9g,\n"
        "  \"parity_5step_max_diff\": %.9g,\n"
        "  \"b4_cross_arm_isolation_diff\": %.9g,\n"
        "  \"checkpoint_restore_diff\": %.9g,\n"
        "  \"idle_sw_arm0\": %llu,\n"
        "  \"finite_audit_b1\": %s,\n"
        "  \"finite_audit_b4\": %s\n"
        "}\n",
        pass ? "PASS" : "FAIL",
        d1_max, d5_max, iso_diff, ckpt_diff,
        static_cast<unsigned long long>(eng4.idle_sw[0]),
        finite1 ? "true" : "false",
        finite4 ? "true" : "false");
    return pass ? 0 : 1;
}

static int run_bench(uint32_t n_pa, uint32_t B, uint32_t steps) {
    EngineConfig cfg;
    cfg.n_pa = n_pa;
    cfg.B = B;
    if (n_pa == 16384) { cfg.w_pa = 128; cfg.h_pa = 128; }
    else if (n_pa == 65536) { cfg.w_pa = 256; cfg.h_pa = 256; }
    else { cfg.w_pa = 128; cfg.h_pa = n_pa / 128; }

    size_t free_before = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_mem));

    Cuda2DEngine eng;
    eng.init(cfg, 6001);

    size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_mem));
    double vram_used_mb = static_cast<double>(free_before - free_after) / (1024.0 * 1024.0);

    std::vector<StepInput> inps(B);
    for (uint32_t b = 0; b < B; ++b) {
        inps[b] = {static_cast<int32_t>(b % K_PAT), 1.0f, 0, 0, 0.0f, 0.0f, 1.0f};
    }

    // Warmup
    for (int w = 0; w < 5; ++w) eng.step_batch(inps, false);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t s = 0; s < steps; ++s) {
        bool idle = (s >= steps / 2);
        if (idle) {
            for (uint32_t b = 0; b < B; ++b) inps[b] = {-1, 0.0f, 0, (s % 50 == 0) ? 1u : 0u, 32.0f, 32.0f, 1.0f};
        }
        eng.step_batch(inps, idle);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    bool finite_ok = eng.full_state_finite_audit();

    std::printf(
        "{\n"
        "  \"mode\": \"bench\",\n"
        "  \"n_pa\": %u,\n"
        "  \"B\": %u,\n"
        "  \"steps\": %u,\n"
        "  \"elapsed_sec\": %.4f,\n"
        "  \"batch_steps_per_sec\": %.2f,\n"
        "  \"arm_steps_per_sec\": %.2f,\n"
        "  \"vram_allocated_mb\": %.2f,\n"
        "  \"idle_sw_arm0\": %llu,\n"
        "  \"finite_audit\": %s\n"
        "}\n",
        n_pa, B, steps, sec,
        steps / sec,
        (static_cast<double>(steps) * B) / sec,
        vram_used_mb,
        static_cast<unsigned long long>(eng.idle_sw[0]),
        finite_ok ? "true" : "false");
    return finite_ok ? 0 : 1;
}

}  // namespace so06_cuda

int main(int argc, char** argv) {
    // Zero busy-spinning CPU threads!
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    CUDA_CHECK(cudaFree(0));

    std::string mode = "certify";
    uint32_t n_pa = 16384;
    uint32_t B = 8;
    uint32_t steps = 200;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--n-pa" && i + 1 < argc) n_pa = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--batch" && i + 1 < argc) B = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--steps" && i + 1 < argc) steps = static_cast<uint32_t>(std::stoul(argv[++i]));
    }

    if (mode == "certify") return so06_cuda::run_certify();
    if (mode == "bench") return so06_cuda::run_bench(n_pa, B, steps);
    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
