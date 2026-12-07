// SO-06 Portable CUDA Endogenous Non-Destructive Two-Compartment 2D Engine
// Ported from so06_thought_endo.cpp (5x5 local excitation + pa_h rebound +
// pa_chaos + w_cons/w_fast two-compartment tagging + cutB + lesAC + idle_sw).
// --fmad=false, cudaDeviceScheduleBlockingSync, SoA coalesced [k * n_pa + i].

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

namespace so06_thought_cuda {

static constexpr int K_PAT = 9;

enum class Intervention : uint32_t {
    NONE = 0,
    ELAPSED_PASSIVE = 1,
    SHAM_IDLE = 2,
    FREEZE_PLAST = 3
};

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
    uint32_t w_pa = 128;
    uint32_t h_pa = 128;
    uint32_t n_pa = 16384;
    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a = 256;

    float sens_gain = 1.85f;
    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_fast = 0.25f;
    float w_max_cons = 0.25f;
    float w_max_hebb = 0.055f;
    float tag_th = 0.022f;
    float k_cons = 0.080f;
    float w_budget_fast = 2.50f;
    float w_prot_leak_fast = 0.05f;
    bool nonadj_perm = false;

    float e_act_th = 0.14f;
    float e_fast_decay = 0.9375f;
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.980f;
    float e_slow_rate = 0.12f;
    float e_slow_floor = 0.14f;

    float post_plast_th = 0.25f;
    float pre_quiet_th = 0.12f;
    float eta_hebb = 0.14f;
    float eta_fast = 2.20f;
    float eta_slow = 0.75f;
    float ltd_rate = 1.80f;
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

    float loc_exc_gain = 1.20f;
    float endo_rebound_gain = 0.20f;
    float endo_noise_gain = 0.16f;
    float h_recov = 0.004f;
    float h_deplete = 0.08f;
    float sham_endo_scale = 8.20f;
    uint32_t B = 1;
};

struct StepInput {
    int32_t sens_pat = -1;
    float sens_weight = 0.0f;
    uint32_t iv = 0;
    uint32_t enable_endo = 0;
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

__constant__ float c_kern[25] = {
    0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f,
    0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f,
    0.1353353f, 0.6065307f, 0.0000000f, 0.6065307f, 0.1353353f,
    0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f,
    0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f
};

// ============================================================================
// CUDA Kernels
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
    for (uint32_t i = tid; i < n_pa; i += blockDim.x) lsum += pa_a_cur[base + i];
    __shared__ float smem[256];
    smem[tid] = lsum;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (tid == 0) mean_a_out[arm] = smem[0] / static_cast<float>(n_pa);
}

__global__ void k_endo_pa_step(
    const uint32_t* __restrict__ pa_sa_src,   // [k_sa_to_a * n_pa]
    const uint32_t* __restrict__ pa_rec_src,  // [k_rec_a * n_pa]
    const float* __restrict__ pa_jit,
    const uint8_t* __restrict__ sil_mask,     // [B * n_pa]
    const float* __restrict__ sa_cur,         // [B * n_sa]
    const float* __restrict__ pa_a_cur,       // [B * n_pa]
    const float* __restrict__ pa_q_cur,
    const float* __restrict__ pa_h_cur,
    const float* __restrict__ pa_efast_cur,
    const float* __restrict__ pa_eslow_cur,
    const float* __restrict__ pa_xstp_cur,
    uint32_t* __restrict__ pa_chaos,          // [B * n_pa]
    float* __restrict__ pa_a_nxt,
    float* __restrict__ pa_q_nxt,
    float* __restrict__ pa_h_nxt,
    float* __restrict__ pa_efast_nxt,
    float* __restrict__ pa_eslow_nxt,
    float* __restrict__ pa_xstp_nxt,
    float* __restrict__ pa_rec_w,             // [B * k_rec_a * n_pa]
    float* __restrict__ pa_rec_w_fast,        // [B * k_rec_a * n_pa]
    float* __restrict__ pa_rec_w_cons,        // [B * k_rec_a * n_pa]
    const float* __restrict__ mean_a_buf,     // [B]
    const StepInput* __restrict__ inputs,     // [B]
    EndoConfig c)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t arm = blockIdx.y;
    if (i >= c.n_pa || arm >= c.B) return;

    StepInput inp = inputs[arm];
    bool has_sens = (inp.sens_pat >= 0 && inp.sens_pat < K_PAT && inp.sens_weight != 0.0f);
    bool cut_endo = (inp.iv == static_cast<uint32_t>(Intervention::ELAPSED_PASSIVE) || inp.enable_endo == 0u);
    bool cut_inter = (inp.iv == static_cast<uint32_t>(Intervention::SHAM_IDLE));
    bool freeze_plast = (inp.iv == static_cast<uint32_t>(Intervention::ELAPSED_PASSIVE) ||
                         inp.iv == static_cast<uint32_t>(Intervention::FREEZE_PLAST));

    size_t sa_off = static_cast<size_t>(arm) * c.n_sa;
    size_t pa_off = static_cast<size_t>(arm) * c.n_pa;
    size_t w_off  = static_cast<size_t>(arm) * c.k_rec_a * c.n_pa;

    float jit = pa_jit[i];
    float sa_sum = 0.0f;
    for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
        sa_sum += sa_cur[sa_off + pa_sa_src[static_cast<size_t>(k) * c.n_pa + i]];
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

    // 5x5 local torus lateral excitation + 4-neighbor h diffusion
    float loc_exc = 0.0f;
    float h_nbr_sum = 0.0f;
    int x0 = static_cast<int>(i % c.w_pa);
    int y0 = static_cast<int>(i / c.w_pa);
    int w_i = static_cast<int>(c.w_pa);
    int h_i = static_cast<int>(c.h_pa);
    for (int dy = -2; dy <= 2; ++dy) {
        int y = (y0 + dy + h_i) % h_i;
        uint32_t row = static_cast<uint32_t>(y) * c.w_pa;
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int x = (x0 + dx + w_i) % w_i;
            uint32_t nb = row + static_cast<uint32_t>(x);
            loc_exc += c_kern[(dy + 2) * 5 + (dx + 2)] * (pa_xstp_cur[pa_off + nb] * pa_a_cur[pa_off + nb]);
            if (abs(dx) + abs(dy) == 1) h_nbr_sum += pa_h_cur[pa_off + nb];
        }
    }
    loc_exc = c.loc_exc_gain * (loc_exc / 5.2830658f);
    float h_cur = pa_h_cur[pa_off + i];
    float h_loc = 0.75f * h_cur + 0.25f * (0.25f * h_nbr_sum);

    uint32_t cs = pa_chaos[pa_off + i];
    cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5;
    pa_chaos[pa_off + i] = cs;
    float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;

    float endo_in = 0.0f;
    if (!cut_endo && !has_sens) {
        float sc = (inp.iv == static_cast<uint32_t>(Intervention::SHAM_IDLE)) ? c.sham_endo_scale : 1.0f;
        float h2 = h_loc * h_loc;
        float h_pow = h2 * h2 * h2; // pow(h_loc, 6.0f)
        endo_in = sc * h_pow * (c.endo_rebound_gain + c.endo_noise_gain * u01);
    }

    float u = pa_a_cur[pa_off + i];
    float fat_q = pa_q_cur[pa_off + i];
    float global_inh = c.g_inh * mean_a_buf[arm];
    float fat_term = c.fat_gain * fat_q * fat_q;
    float drive = jit * (coinc + endo_in + loc_exc + c.rec_drive_gain * rec_drive + c.intra_gain * intra_a
                         - global_inh - fat_term);
    float th = c.fire_th * jit;
    float fire = (drive > th) ? (tanhf(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

    float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
    if (sil_mask[pa_off + i] != 0) un = 0.0f;
    float qn = clampf((1.0f - c.fat_recov) * fat_q + c.fat_rate * fmaxf(0.0f, u - c.fat_th), 0.0f, 1.0f);
    float hn = clampf(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);

    float act_exc = fmaxf(0.0f, u - c.e_act_th);
    float efn = clampf(c.e_fast_decay * pa_efast_cur[pa_off + i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
    float esn = clampf(c.e_slow_decay * pa_eslow_cur[pa_off + i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
    float xn  = clampf(pa_xstp_cur[pa_off + i] + c.stp_recov * (1.0f - pa_xstp_cur[pa_off + i]) - c.stp_u * u * pa_xstp_cur[pa_off + i], 0.05f, 1.0f);

    pa_a_nxt[pa_off + i] = un;
    pa_q_nxt[pa_off + i] = qn;
    pa_h_nxt[pa_off + i] = hn;
    pa_efast_nxt[pa_off + i] = efn;
    pa_eslow_nxt[pa_off + i] = esn;
    pa_xstp_nxt[pa_off + i] = xn;

    if (!freeze_plast) {
        float post_exc = fmaxf(0.0f, un - c.post_plast_th);
        float wf_sum = 0.0f;
        for (uint32_t k = 0; k < c.k_rec_a; ++k) {
            size_t e = static_cast<size_t>(k) * c.n_pa + i;
            uint32_t j = pa_rec_src[e];
            float wf = pa_rec_w_fast[w_off + e];
            float wc = pa_rec_w_cons[w_off + e];
            float w  = wf + wc;
            float dwf = -c.w_decay * (wf - c.w_init);
            if (post_exc > 0.0f) {
                float aj = pa_a_cur[pa_off + j];
                if (aj >= c.pre_quiet_th) {
                    float pre_co = fmaxf(0.0f, aj - c.pre_quiet_th);
                    dwf += c.eta_hebb * pre_co * post_exc * fmaxf(0.0f, c.w_max_hebb - w);
                } else {
                    float ef = pa_efast_cur[pa_off + j];
                    float es = fmaxf(0.0f, pa_eslow_cur[pa_off + j] - c.e_slow_floor);
                    if (ef > 0.08f) dwf += c.eta_fast * ef * post_exc * (c.w_max - w);
                    if (es > 0.0f)  dwf += c.eta_slow * es * post_exc * (c.w_max - w);
                }
                if (w < c.tag_th) {
                    dwf -= c.ltd_rate * post_exc * wf;
                }
            }
            wf = clampf(wf + dwf, 0.0f, c.w_max_fast);
            if (post_exc > 0.0f && wf > c.tag_th) {
                float dcons = c.k_cons * post_exc * (wf - c.tag_th) * fmaxf(0.0f, c.w_max_cons - wc);
                wc = clampf(wc + dcons, 0.0f, c.w_max_cons);
                wf = fmaxf(0.0f, wf - dcons);
            }
            pa_rec_w_fast[w_off + e] = wf;
            pa_rec_w_cons[w_off + e] = wc;
            wf_sum += wf;
        }
        if (wf_sum > c.w_budget_fast && wf_sum > 1e-6f) {
            float prot_f = 0.0f, soft_f = 0.0f;
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * c.n_pa + i;
                float wf = pa_rec_w_fast[w_off + e];
                float wc = pa_rec_w_cons[w_off + e];
                float sf = (wc + wf > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                prot_f += wf * (1.0f - sf);
                soft_f += wf * sf;
            }
            if (prot_f < c.w_budget_fast && soft_f > 1e-6f) {
                float sc_soft = (c.w_budget_fast - prot_f) / soft_f;
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    size_t e = static_cast<size_t>(k) * c.n_pa + i;
                    float wf = pa_rec_w_fast[w_off + e];
                    float wc = pa_rec_w_cons[w_off + e];
                    float sf = (wc + wf > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                    pa_rec_w_fast[w_off + e] = wf * ((1.0f - sf) + sc_soft * sf);
                }
            } else {
                float sc = c.w_budget_fast / wf_sum;
                for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                    pa_rec_w_fast[w_off + static_cast<size_t>(k) * c.n_pa + i] *= sc;
                }
            }
        }
        for (uint32_t k = 0; k < c.k_rec_a; ++k) {
            size_t e = static_cast<size_t>(k) * c.n_pa + i;
            pa_rec_w[w_off + e] = clampf(pa_rec_w_cons[w_off + e] + pa_rec_w_fast[w_off + e], 0.0f, c.w_max);
        }
    }
}

__global__ void k_audit_finite(const float* __restrict__ arr, size_t n, uint32_t* __restrict__ bad_flag) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n && !isfinite(arr[idx])) atomicExch(bad_flag, 1u);
}

// ============================================================================
// Batched CUDA Engine
// ============================================================================

class CudaThoughtEngine {
public:
    EndoConfig cfg;
    std::vector<uint64_t> sensory_writes;

    std::array<std::vector<float>, K_PAT> pat_masks;
    std::array<std::vector<uint32_t>, K_PAT> ens;
    std::vector<int> node_owner;
    std::array<std::vector<uint8_t>, 3> pa_b_proj_masks;

    std::vector<float> h_pat_masks, h_pa_jit, h_pa_h_init, h_pa_rec_w_init;
    std::vector<uint32_t> h_pa_sa_src, h_pa_rec_src, h_pa_chaos_init;

    float *d_pat_masks = nullptr, *d_pa_jit = nullptr;
    uint32_t *d_pa_sa_src = nullptr, *d_pa_rec_src = nullptr;
    uint8_t *d_sil_mask = nullptr;
    uint32_t *d_pa_chaos = nullptr;
    float *d_sa_cur = nullptr, *d_sa_nxt = nullptr;
    float *d_pa_a_cur = nullptr, *d_pa_a_nxt = nullptr;
    float *d_pa_q_cur = nullptr, *d_pa_q_nxt = nullptr;
    float *d_pa_h_cur = nullptr, *d_pa_h_nxt = nullptr;
    float *d_pa_efast_cur = nullptr, *d_pa_efast_nxt = nullptr;
    float *d_pa_eslow_cur = nullptr, *d_pa_eslow_nxt = nullptr;
    float *d_pa_xstp_cur = nullptr, *d_pa_xstp_nxt = nullptr;
    float *d_pa_rec_w = nullptr, *d_pa_rec_w_fast = nullptr, *d_pa_rec_w_cons = nullptr;
    float *d_mean_a = nullptr;
    StepInput *d_inputs = nullptr;
    uint32_t *d_bad_flag = nullptr;

    ~CudaThoughtEngine() { free_device(); }

    void free_device() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_pat_masks); cf(d_pa_jit); cf(d_pa_sa_src); cf(d_pa_rec_src);
        cf(d_sil_mask); cf(d_pa_chaos);
        cf(d_sa_cur); cf(d_sa_nxt);
        cf(d_pa_a_cur); cf(d_pa_a_nxt); cf(d_pa_q_cur); cf(d_pa_q_nxt);
        cf(d_pa_h_cur); cf(d_pa_h_nxt);
        cf(d_pa_efast_cur); cf(d_pa_efast_nxt);
        cf(d_pa_eslow_cur); cf(d_pa_eslow_nxt);
        cf(d_pa_xstp_cur); cf(d_pa_xstp_nxt);
        cf(d_pa_rec_w); cf(d_pa_rec_w_fast); cf(d_pa_rec_w_cons);
        cf(d_mean_a); cf(d_inputs); cf(d_bad_flag);
    }

    void init(const EndoConfig& c, uint64_t seed) {
        free_device();
        cfg = c;
        sensory_writes.assign(c.B, 0);
        Rng rng(seed);

        uint32_t blk = c.n_sa / K_PAT;
        h_pat_masks.assign(static_cast<size_t>(K_PAT) * c.n_sa, 0.0f);
        for (int p = 0; p < K_PAT; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            uint32_t lo = static_cast<uint32_t>(p) * blk;
            uint32_t hi = std::min(c.n_sa, lo + blk);
            for (uint32_t i = lo; i < hi; ++i) {
                pat_masks[p][i] = 1.0f;
                h_pat_masks[static_cast<size_t>(p) * c.n_sa + i] = 1.0f;
            }
        }

        static constexpr std::array<int, K_PAT> kNonAdj = {4, 8, 1, 6, 0, 7, 2, 5, 3};
        std::array<float, K_PAT> cx{}, cy{};
        for (int p = 0; p < K_PAT; ++p) {
            int tile = c.nonadj_perm ? kNonAdj[p] : p;
            cx[p] = std::fmod((tile % 3) * (c.w_pa / 3.0f) + (c.w_pa / 6.0f) + rng.uniform_f(-4.0f, 4.0f) + c.w_pa, static_cast<float>(c.w_pa));
            cy[p] = std::fmod((tile / 3) * (c.h_pa / 3.0f) + (c.h_pa / 6.0f) + rng.uniform_f(-2.0f, 2.0f) + c.h_pa, static_cast<float>(c.h_pa));
        }

        h_pa_jit.resize(c.n_pa);
        h_pa_h_init.resize(c.n_pa);
        h_pa_chaos_init.resize(c.n_pa);
        h_pa_sa_src.resize(static_cast<size_t>(c.k_sa_to_a) * c.n_pa);
        h_pa_rec_src.resize(static_cast<size_t>(c.k_rec_a) * c.n_pa);
        h_pa_rec_w_init.resize(static_cast<size_t>(c.k_rec_a) * c.n_pa);

        for (uint32_t i = 0; i < c.n_pa; ++i) {
            h_pa_h_init[i] = rng.uniform_f(0.1f, 0.9f);
            h_pa_chaos_init[i] = static_cast<uint32_t>(seed * 747796405u + i * 2891336453u + 1u);
        }
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            h_pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
            int best_p = 0; float best_d2 = 1e9f;
            for (int p = 0; p < K_PAT; ++p) {
                float d2 = torus_dist2(i, c.w_pa, c.h_pa, cx[p], cy[p]);
                if (d2 < best_d2) { best_d2 = d2; best_p = p; }
            }
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                h_pa_sa_src[static_cast<size_t>(k) * c.n_pa + i] = (rng.uniform01_f() < 0.70f)
                    ? (static_cast<uint32_t>(best_p) * blk + rng.randint(blk))
                    : rng.randint(c.n_sa);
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
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sum += pat_masks[p][h_pa_sa_src[static_cast<size_t>(k) * c.n_pa + i]];
                proj[i][p] = sum / c.k_sa_to_a;
            }
        }
        node_owner.assign(c.n_pa, -1);
        for (int ch = 0; ch < 3; ++ch) {
            int b_pat = 3 * ch + 1;
            pa_b_proj_masks[ch].assign(c.n_pa, 0);
            for (uint32_t i = 0; i < c.n_pa; ++i) if (proj[i][b_pat] >= 0.125f) pa_b_proj_masks[ch][i] = 1;
        }
        uint32_t ens_cap = (c.n_pa * 768) / 8192;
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
                if (node_owner[nid] == -1) { node_owner[nid] = p; ens[p].push_back(nid); }
            }
        }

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
        CUDA_CHECK(cudaMalloc(&d_pa_chaos, pa_tot * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sa_cur, sa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sa_nxt, sa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_a_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_a_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_q_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_q_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_h_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_h_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_efast_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_efast_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_eslow_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_eslow_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_xstp_cur, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_xstp_nxt, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_w, w_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_w_fast, w_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_w_cons, w_tot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mean_a, c.B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inputs, c.B * sizeof(StepInput)));
        CUDA_CHECK(cudaMalloc(&d_bad_flag, sizeof(uint32_t)));

        CUDA_CHECK(cudaMemset(d_sa_cur, 0, sa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_a_cur, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_q_cur, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_efast_cur, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_eslow_cur, 0, pa_tot * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_rec_w_cons, 0, w_tot * sizeof(float)));
        std::vector<float> ones(pa_tot, 1.0f);
        CUDA_CHECK(cudaMemcpy(d_pa_xstp_cur, ones.data(), pa_tot * sizeof(float), cudaMemcpyHostToDevice));
        for (uint32_t b = 0; b < c.B; ++b) {
            CUDA_CHECK(cudaMemcpy(d_pa_h_cur + static_cast<size_t>(b) * c.n_pa, h_pa_h_init.data(), c.n_pa * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_chaos + static_cast<size_t>(b) * c.n_pa, h_pa_chaos_init.data(), c.n_pa * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_rec_w_fast + static_cast<size_t>(b) * w_arm, h_pa_rec_w_init.data(), w_arm * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_rec_w + static_cast<size_t>(b) * w_arm, h_pa_rec_w_init.data(), w_arm * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    void step_batch(const std::vector<StepInput>& inputs) {
        for (uint32_t b = 0; b < cfg.B; ++b) {
            bool has_sens = (inputs[b].sens_pat >= 0 && inputs[b].sens_pat < K_PAT && inputs[b].sens_weight != 0.0f);
            if (has_sens) sensory_writes[b]++;
        }
        CUDA_CHECK(cudaMemcpy(d_inputs, inputs.data(), cfg.B * sizeof(StepInput), cudaMemcpyHostToDevice));

        const uint32_t blk = 256;
        dim3 grid_sa((cfg.n_sa + blk - 1) / blk, cfg.B);
        k_sa_step<<<grid_sa, blk>>>(d_pat_masks, d_sa_cur, d_sa_nxt, d_inputs, cfg.n_sa, cfg.B);

        dim3 grid_red(1, cfg.B);
        k_reduce_mean_a<<<grid_red, 256>>>(d_pa_a_cur, d_mean_a, cfg.n_pa, cfg.B);

        dim3 grid_pa((cfg.n_pa + blk - 1) / blk, cfg.B);
        k_endo_pa_step<<<grid_pa, blk>>>(
            d_pa_sa_src, d_pa_rec_src, d_pa_jit, d_sil_mask,
            d_sa_cur, d_pa_a_cur, d_pa_q_cur, d_pa_h_cur, d_pa_efast_cur, d_pa_eslow_cur, d_pa_xstp_cur,
            d_pa_chaos,
            d_pa_a_nxt, d_pa_q_nxt, d_pa_h_nxt, d_pa_efast_nxt, d_pa_eslow_nxt, d_pa_xstp_nxt,
            d_pa_rec_w, d_pa_rec_w_fast, d_pa_rec_w_cons, d_mean_a, d_inputs, cfg);

        std::swap(d_sa_cur, d_sa_nxt);
        std::swap(d_pa_a_cur, d_pa_a_nxt);
        std::swap(d_pa_q_cur, d_pa_q_nxt);
        std::swap(d_pa_h_cur, d_pa_h_nxt);
        std::swap(d_pa_efast_cur, d_pa_efast_nxt);
        std::swap(d_pa_eslow_cur, d_pa_eslow_nxt);
        std::swap(d_pa_xstp_cur, d_pa_xstp_nxt);
    }

    void copy_topology_from(const CudaThoughtEngine& src) {
        CUDA_CHECK(cudaMemcpy(d_pat_masks, src.d_pat_masks, h_pat_masks.size() * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_jit, src.d_pa_jit, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_sa_src, src.d_pa_sa_src, h_pa_sa_src.size() * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_src, src.d_pa_rec_src, h_pa_rec_src.size() * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
    }

    void copy_arm_into_all(const CudaThoughtEngine& src, uint32_t src_arm) {
        size_t sa_s = static_cast<size_t>(src_arm) * cfg.n_sa;
        size_t pa_s = static_cast<size_t>(src_arm) * cfg.n_pa;
        size_t w_arm = static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa;
        for (uint32_t b = 0; b < cfg.B; ++b) {
            size_t sa_d = static_cast<size_t>(b) * cfg.n_sa;
            size_t pa_d = static_cast<size_t>(b) * cfg.n_pa;
            CUDA_CHECK(cudaMemcpy(d_sa_cur + sa_d, src.d_sa_cur + sa_s, cfg.n_sa * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_a_cur + pa_d, src.d_pa_a_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_q_cur + pa_d, src.d_pa_q_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_h_cur + pa_d, src.d_pa_h_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_efast_cur + pa_d, src.d_pa_efast_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_eslow_cur + pa_d, src.d_pa_eslow_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_xstp_cur + pa_d, src.d_pa_xstp_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_chaos + pa_d, src.d_pa_chaos + pa_s, cfg.n_pa * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_rec_w + static_cast<size_t>(b) * w_arm, src.d_pa_rec_w + static_cast<size_t>(src_arm) * w_arm, w_arm * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_rec_w_fast + static_cast<size_t>(b) * w_arm, src.d_pa_rec_w_fast + static_cast<size_t>(src_arm) * w_arm, w_arm * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_pa_rec_w_cons + static_cast<size_t>(b) * w_arm, src.d_pa_rec_w_cons + static_cast<size_t>(src_arm) * w_arm, w_arm * sizeof(float), cudaMemcpyDeviceToDevice));
        }
    }

    void fork_arm(uint32_t src, uint32_t dst) {
        size_t sa_s = static_cast<size_t>(src) * cfg.n_sa, sa_d = static_cast<size_t>(dst) * cfg.n_sa;
        size_t pa_s = static_cast<size_t>(src) * cfg.n_pa, pa_d = static_cast<size_t>(dst) * cfg.n_pa;
        size_t w_arm = static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa;
        CUDA_CHECK(cudaMemcpy(d_sa_cur + sa_d, d_sa_cur + sa_s, cfg.n_sa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_a_cur + pa_d, d_pa_a_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_q_cur + pa_d, d_pa_q_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_h_cur + pa_d, d_pa_h_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_efast_cur + pa_d, d_pa_efast_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_eslow_cur + pa_d, d_pa_eslow_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_xstp_cur + pa_d, d_pa_xstp_cur + pa_s, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_sil_mask + pa_d, d_sil_mask + pa_s, cfg.n_pa * sizeof(uint8_t), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_chaos + pa_d, d_pa_chaos + pa_s, cfg.n_pa * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w + static_cast<size_t>(dst) * w_arm, d_pa_rec_w + static_cast<size_t>(src) * w_arm, w_arm * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w_fast + static_cast<size_t>(dst) * w_arm, d_pa_rec_w_fast + static_cast<size_t>(src) * w_arm, w_arm * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w_cons + static_cast<size_t>(dst) * w_arm, d_pa_rec_w_cons + static_cast<size_t>(src) * w_arm, w_arm * sizeof(float), cudaMemcpyDeviceToDevice));
        sensory_writes[dst] = sensory_writes[src];
    }

    std::vector<float> download_pa_a(uint32_t arm) const {
        std::vector<float> out(cfg.n_pa);
        CUDA_CHECK(cudaMemcpy(out.data(), d_pa_a_cur + static_cast<size_t>(arm) * cfg.n_pa, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        return out;
    }

    std::vector<float> download_rec_w(uint32_t arm) const {
        size_t w_arm = static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa;
        std::vector<float> out(w_arm);
        CUDA_CHECK(cudaMemcpy(out.data(), d_pa_rec_w + static_cast<size_t>(arm) * w_arm, w_arm * sizeof(float), cudaMemcpyDeviceToHost));
        return out;
    }

    double ens_act_host(const std::vector<float>& pa_a, int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_w_host(const std::vector<float>& w, int src_p, int dst_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : ens[dst_p]) {
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                if (node_owner[h_pa_rec_src[e]] == src_p) { s += w[e]; cnt++; }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }

    void lesion_direct_edges(uint32_t arm, int src_p, int dst_p) {
        auto w = download_rec_w(arm);
        for (uint32_t i : ens[dst_p]) {
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                if (node_owner[h_pa_rec_src[e]] == src_p) w[e] = 0.0f;
            }
        }
        size_t w_arm = static_cast<size_t>(cfg.k_rec_a) * cfg.n_pa;
        CUDA_CHECK(cudaMemcpy(d_pa_rec_w + static_cast<size_t>(arm) * w_arm, w.data(), w_arm * sizeof(float), cudaMemcpyHostToDevice));
    }

    bool full_state_finite_audit() {
        CUDA_CHECK(cudaMemset(d_bad_flag, 0, sizeof(uint32_t)));
        size_t sa_tot = static_cast<size_t>(cfg.B) * cfg.n_sa;
        size_t pa_tot = static_cast<size_t>(cfg.B) * cfg.n_pa;
        size_t w_tot  = static_cast<size_t>(cfg.B) * cfg.k_rec_a * cfg.n_pa;
        auto chk = [&](const float* ptr, size_t n) {
            uint32_t grd = static_cast<uint32_t>((n + 255) / 256);
            k_audit_finite<<<grd, 256>>>(ptr, n, d_bad_flag);
        };
        chk(d_sa_cur, sa_tot); chk(d_pa_a_cur, pa_tot); chk(d_pa_q_cur, pa_tot); chk(d_pa_h_cur, pa_tot);
        chk(d_pa_efast_cur, pa_tot); chk(d_pa_eslow_cur, pa_tot); chk(d_pa_xstp_cur, pa_tot);
        chk(d_pa_rec_w, w_tot); chk(d_pa_rec_w_fast, w_tot); chk(d_pa_rec_w_cons, w_tot);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&bad, d_bad_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return bad == 0;
    }
};

// ============================================================================
// CPU Parity Certification
// ============================================================================

static int run_certify() {
    EndoConfig cfg;
    cfg.n_pa = 4096; cfg.w_pa = 64; cfg.h_pa = 64; cfg.n_sa = 2048; cfg.B = 1;
    CudaThoughtEngine gpu;
    gpu.init(cfg, 6001);

    std::vector<float> sa(cfg.n_sa, 0.0f), pa_a(cfg.n_pa, 0.0f), pa_q(cfg.n_pa, 0.0f),
        pa_h = gpu.h_pa_h_init, pa_ef(cfg.n_pa, 0.0f), pa_es(cfg.n_pa, 0.0f), pa_x(cfg.n_pa, 1.0f);
    std::vector<uint32_t> pa_chaos = gpu.h_pa_chaos_init;
    std::vector<float> wf = gpu.h_pa_rec_w_init, wc(wf.size(), 0.0f), rw = wf;

    static constexpr float kKern[5][5] = {
        {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f},
        {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
        {0.1353353f, 0.6065307f, 0.0000000f, 0.6065307f, 0.1353353f},
        {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
        {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f}
    };

    auto cpu_step = [&](const StepInput& inp) {
        bool has_sens = (inp.sens_pat >= 0 && inp.sens_pat < K_PAT && inp.sens_weight != 0.0f);
        std::vector<float> sa_n(cfg.n_sa);
        for (uint32_t i = 0; i < cfg.n_sa; ++i) {
            float drv = has_sens ? (inp.sens_weight * gpu.pat_masks[inp.sens_pat][i]) : 0.0f;
            sa_n[i] = clampf(0.40f * sa[i] + 0.60f * drv, 0.0f, 1.0f);
        }
        float sum_a = 0.0f;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) sum_a += pa_a[i];
        float mean_a = sum_a / cfg.n_pa;

        std::vector<float> pa_a_n(cfg.n_pa), pa_q_n(cfg.n_pa), pa_h_n(cfg.n_pa), pa_ef_n(cfg.n_pa), pa_es_n(cfg.n_pa), pa_x_n(cfg.n_pa);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float jit = gpu.h_pa_jit[i];
            float sa_sum = 0.0f;
            for (uint32_t k = 0; k < cfg.k_sa_to_a; ++k) sa_sum += sa[gpu.h_pa_sa_src[static_cast<size_t>(k) * cfg.n_pa + i]];
            float coinc = cfg.sens_gain * std::max(0.0f, (sa_sum / cfg.k_sa_to_a) - 0.18f);
            float rec_drive = 0.0f, intra_a = 0.0f;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                uint32_t j = gpu.h_pa_rec_src[e];
                float w = rw[e];
                rec_drive += w * (pa_x[j] * pa_ef[j]);
                intra_a   += w * (pa_x[j] * pa_a[j]);
            }
            float loc_exc = 0.0f, h_nbr = 0.0f;
            int x0 = i % cfg.w_pa, y0 = i / cfg.w_pa;
            for (int dy = -2; dy <= 2; ++dy) {
                int y = (y0 + dy + cfg.h_pa) % cfg.h_pa;
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int x = (x0 + dx + cfg.w_pa) % cfg.w_pa;
                    uint32_t nb = y * cfg.w_pa + x;
                    loc_exc += kKern[dy + 2][dx + 2] * (pa_x[nb] * pa_a[nb]);
                    if (std::abs(dx) + std::abs(dy) == 1) h_nbr += pa_h[nb];
                }
            }
            loc_exc = cfg.loc_exc_gain * (loc_exc / 5.2830658f);
            float h_loc = 0.75f * pa_h[i] + 0.25f * (0.25f * h_nbr);
            uint32_t cs = pa_chaos[i];
            cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5;
            pa_chaos[i] = cs;
            float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;
            float endo_in = (inp.enable_endo && !has_sens) ? (std::pow(h_loc, 6.0f) * (cfg.endo_rebound_gain + cfg.endo_noise_gain * u01)) : 0.0f;

            float u = pa_a[i], fq = pa_q[i];
            float drive = jit * (coinc + endo_in + loc_exc + cfg.rec_drive_gain * rec_drive + cfg.intra_gain * intra_a - cfg.g_inh * mean_a - cfg.fat_gain * fq * fq);
            float th = cfg.fire_th * jit;
            float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
            float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
            float qn = clampf((1.0f - cfg.fat_recov) * fq + cfg.fat_rate * std::max(0.0f, u - cfg.fat_th), 0.0f, 1.0f);
            float hn = clampf(h_loc + cfg.h_recov * jit * (1.0f - h_loc) - cfg.h_deplete * u * h_loc, 0.0f, 1.0f);
            float act_exc = std::max(0.0f, u - cfg.e_act_th);
            float efn = clampf(cfg.e_fast_decay * pa_ef[i] + cfg.e_fast_rate * act_exc, 0.0f, 1.0f);
            float esn = clampf(cfg.e_slow_decay * pa_es[i] + cfg.e_slow_rate * act_exc, 0.0f, 1.0f);
            float xn  = clampf(pa_x[i] + cfg.stp_recov * (1.0f - pa_x[i]) - cfg.stp_u * u * pa_x[i], 0.05f, 1.0f);
            pa_a_n[i] = un; pa_q_n[i] = qn; pa_h_n[i] = hn; pa_ef_n[i] = efn; pa_es_n[i] = esn; pa_x_n[i] = xn;

            float post_exc = std::max(0.0f, un - cfg.post_plast_th);
            float wf_sum = 0.0f;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                uint32_t j = gpu.h_pa_rec_src[e];
                float wfi = wf[e], wci = wc[e], w = wfi + wci;
                float dwf = -cfg.w_decay * (wfi - cfg.w_init);
                if (post_exc > 0.0f) {
                    if (pa_a[j] >= cfg.pre_quiet_th) {
                        dwf += cfg.eta_hebb * std::max(0.0f, pa_a[j] - cfg.pre_quiet_th) * post_exc * std::max(0.0f, cfg.w_max_hebb - w);
                    } else {
                        if (pa_ef[j] > 0.08f) dwf += cfg.eta_fast * pa_ef[j] * post_exc * (cfg.w_max - w);
                        float esv = std::max(0.0f, pa_es[j] - cfg.e_slow_floor);
                        if (esv > 0.0f) dwf += cfg.eta_slow * esv * post_exc * (cfg.w_max - w);
                    }
                    if (w < cfg.tag_th) dwf -= cfg.ltd_rate * post_exc * wfi;
                }
                wfi = clampf(wfi + dwf, 0.0f, cfg.w_max_fast);
                if (post_exc > 0.0f && wfi > cfg.tag_th) {
                    float dc = cfg.k_cons * post_exc * (wfi - cfg.tag_th) * std::max(0.0f, cfg.w_max_cons - wci);
                    wci = clampf(wci + dc, 0.0f, cfg.w_max_cons);
                    wfi = std::max(0.0f, wfi - dc);
                }
                wf[e] = wfi; wc[e] = wci; wf_sum += wfi;
            }
            if (wf_sum > cfg.w_budget_fast && wf_sum > 1e-6f) {
                float pf = 0.0f, sf_sum = 0.0f;
                for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                    size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                    float sf = (wc[e] + wf[e] > cfg.tag_th) ? cfg.w_prot_leak_fast : 1.0f;
                    pf += wf[e] * (1.0f - sf); sf_sum += wf[e] * sf;
                }
                if (pf < cfg.w_budget_fast && sf_sum > 1e-6f) {
                    float scs = (cfg.w_budget_fast - pf) / sf_sum;
                    for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                        size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                        float sf = (wc[e] + wf[e] > cfg.tag_th) ? cfg.w_prot_leak_fast : 1.0f;
                        wf[e] *= ((1.0f - sf) + scs * sf);
                    }
                } else {
                    float sc = cfg.w_budget_fast / wf_sum;
                    for (uint32_t k = 0; k < cfg.k_rec_a; ++k) wf[static_cast<size_t>(k) * cfg.n_pa + i] *= sc;
                }
            }
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                rw[e] = clampf(wc[e] + wf[e], 0.0f, cfg.w_max);
            }
        }
        sa.swap(sa_n); pa_a.swap(pa_a_n); pa_q.swap(pa_q_n); pa_h.swap(pa_h_n);
        pa_ef.swap(pa_ef_n); pa_es.swap(pa_es_n); pa_x.swap(pa_x_n);
    };

    StepInput s0{0, 1.0f, 0, 0};
    gpu.step_batch({s0});
    cpu_step(s0);
    auto ga1 = gpu.download_pa_a(0);
    auto gw1 = gpu.download_rec_w(0);
    float d1_a = 0.0f, d1_w = 0.0f;
    for (uint32_t i = 0; i < cfg.n_pa; ++i) d1_a = std::max(d1_a, std::fabs(ga1[i] - pa_a[i]));
    for (size_t e = 0; e < gw1.size(); ++e) d1_w = std::max(d1_w, std::fabs(gw1[e] - rw[e]));

    StepInput seq[4] = {{0, 1.0f, 0, 0}, {1, 1.0f, 0, 0}, {-1, 0.0f, 0, 1}, {-1, 0.0f, 0, 1}};
    for (int k = 0; k < 4; ++k) { gpu.step_batch({seq[k]}); cpu_step(seq[k]); }
    auto ga5 = gpu.download_pa_a(0);
    auto gw5 = gpu.download_rec_w(0);
    float d5_a = 0.0f, d5_w = 0.0f;
    for (uint32_t i = 0; i < cfg.n_pa; ++i) d5_a = std::max(d5_a, std::fabs(ga5[i] - pa_a[i]));
    for (size_t e = 0; e < gw5.size(); ++e) d5_w = std::max(d5_w, std::fabs(gw5[e] - rw[e]));
    bool finite_ok = gpu.full_state_finite_audit();

    bool pass = (d1_a <= 1e-6f) && (d1_w <= 1e-6f) && (d5_a <= 1e-6f) && (d5_w <= 1e-6f) && finite_ok;
    std::printf(
        "{\n  \"certify\": \"%s\",\n  \"parity_1step_pa_a\": %.9g,\n  \"parity_1step_rec_w\": %.9g,\n"
        "  \"parity_5step_pa_a\": %.9g,\n  \"parity_5step_rec_w\": %.9g,\n  \"finite_audit\": %s\n}\n",
        pass ? "PASS" : "FAIL", d1_a, d1_w, d5_a, d5_w, finite_ok ? "true" : "false");
    return pass ? 0 : 1;
}

// ============================================================================
// Batched 4-Arm Evaluation (NO_IDLE, ELAPSED_PASSIVE, SHAM_IDLE, INTACT_IDLE)
// ============================================================================

struct ArmMetrics {
    std::string arm;
    double one_hop = 0, trans_intact = 0, early_trans = 0, cut_b = 0, les_ac = 0, nt_margin = 0;
    double w_ab = 0, w_bc = 0, w_ac = 0, w_foil = 0, idle_pa = 0;
    uint64_t idle_sw = 0;
};

static double probe_arm_pair(CudaThoughtEngine& eng, CudaThoughtEngine& pe, const uint8_t* cut_b_mask_d,
                             uint32_t src_arm, int cue_p, int tgt_p, bool cut_b, uint32_t t_end) {
    pe.copy_arm_into_all(eng, src_arm);
    if (cut_b) {
        CUDA_CHECK(cudaMemcpy(pe.d_sil_mask, cut_b_mask_d, eng.cfg.n_pa, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(pe.d_sil_mask + eng.cfg.n_pa, cut_b_mask_d, eng.cfg.n_pa, cudaMemcpyDeviceToDevice));
    } else {
        CUDA_CHECK(cudaMemset(pe.d_sil_mask, 0, 2 * eng.cfg.n_pa));
    }
    // 40 settle steps
    std::vector<StepInput> settle_inps(2, {-1, 0.0f, static_cast<uint32_t>(Intervention::FREEZE_PLAST), 0});
    for (uint32_t t = 0; t < 40; ++t) pe.step_batch(settle_inps);

    double mx_p = 0.0, mx_np = 0.0;
    for (uint32_t t = 0; t < t_end; ++t) {
        StepInput p_in = (t < 12) ? StepInput{cue_p, 1.0f, static_cast<uint32_t>(Intervention::FREEZE_PLAST), 0}
                                  : StepInput{-1, 0.0f, static_cast<uint32_t>(Intervention::FREEZE_PLAST), 0};
        StepInput np_in{-1, 0.0f, static_cast<uint32_t>(Intervention::FREEZE_PLAST), 0};
        pe.step_batch({p_in, np_in});
        if (t >= 8) {
            auto a0 = pe.download_pa_a(0);
            auto a1 = pe.download_pa_a(1);
            mx_p = std::max(mx_p, eng.ens_act_host(a0, tgt_p));
            mx_np = std::max(mx_np, eng.ens_act_host(a1, tgt_p));
        }
    }
    return mx_p - mx_np;
}

}  // namespace so06_thought_cuda

int main(int argc, char** argv) {
    using namespace so06_thought_cuda;
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    CUDA_CHECK(cudaFree(0));

    std::string mode = "certify";
    uint32_t n_pa = 16384;
    uint32_t t_idle = 2000;
    bool unseen_perm = false;
    std::string out_json = "";
    std::vector<uint64_t> seeds = {6001, 6002, 6003, 6004};

    EndoConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--N" && i + 1 < argc) n_pa = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--t-idle" && i + 1 < argc) t_idle = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--perm" && i + 1 < argc) unseen_perm = (std::string(argv[++i]) == "unseen");
        else if (a == "--ltd-rate" && i + 1 < argc) cfg.ltd_rate = std::stof(argv[++i]);
        else if (a == "--k-cons" && i + 1 < argc) cfg.k_cons = std::stof(argv[++i]);
        else if (a == "--eta-fast" && i + 1 < argc) cfg.eta_fast = std::stof(argv[++i]);
        else if (a == "--eta-slow" && i + 1 < argc) cfg.eta_slow = std::stof(argv[++i]);
        else if (a == "--w-budget-fast" && i + 1 < argc) cfg.w_budget_fast = std::stof(argv[++i]);
        else if (a == "--tag-th" && i + 1 < argc) cfg.tag_th = std::stof(argv[++i]);
        else if (a == "--sham-scale" && i + 1 < argc) cfg.sham_endo_scale = std::stof(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--seeds" && i + 1 < argc) {
            seeds.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) seeds.push_back(std::stoull(tok));
        }
    }

    if (mode == "certify") return run_certify();

    cfg.n_pa = n_pa;
    cfg.nonadj_perm = unseen_perm;
    if (n_pa == 4096) { cfg.w_pa = 64; cfg.h_pa = 64; cfg.n_sa = 2048; }
    else if (n_pa == 8192) { cfg.w_pa = 128; cfg.h_pa = 64; cfg.n_sa = 2048; }
    else if (n_pa == 16384) { cfg.w_pa = 128; cfg.h_pa = 128; cfg.n_sa = 4096; }
    else if (n_pa == 65536) { cfg.w_pa = 256; cfg.h_pa = 256; cfg.n_sa = 4096; }
    cfg.B = 4; // 0: NO_IDLE, 1: ELAPSED_PASSIVE, 2: SHAM_IDLE, 3: INTACT_IDLE

    const std::array<std::pair<int, int>, 6> premises = {{
        {0, 1}, {1, 2}, {3, 4}, {4, 5}, {6, 7}, {7, 8}
    }};
    const char* arm_names[4] = {"NO_IDLE", "ELAPSED_PASSIVE", "SHAM_IDLE", "INTACT_IDLE"};

    auto t0 = std::chrono::steady_clock::now();
    bool all_finite = true;
    std::ostringstream os;
    os << "{\n  \"mode\": \"run\",\n  \"n_pa\": " << n_pa << ",\n  \"perm\": \"" << (unseen_perm ? "unseen" : "default")
       << "\",\n  \"t_idle\": " << t_idle << ",\n  \"seeds\": [";

    double agg[4][7]{}; // 1hop, trans, early, cutB, lesAC, nt, pa
    std::ostringstream per_seed;
    per_seed << "[\n";

    for (size_t si = 0; si < seeds.size(); ++si) {
        uint64_t sd = seeds[si];
        if (si) os << ",";
        os << sd;

        // Train on B=1 (4x faster), then fork into B=4 for parallel idle arms!
        EndoConfig cfg1 = cfg; cfg1.B = 1;
        CudaThoughtEngine eng_train;
        eng_train.init(cfg1, sd);
        for (int ep = 0; ep < 6; ++ep) {
            for (const auto& pr : premises) {
                for (uint32_t t = 0; t < 12; ++t) eng_train.step_batch({{pr.first, 1.0f, 0, 0}});
                for (uint32_t t = 0; t < 4; ++t)  eng_train.step_batch({{-1, 0.0f, 0, 0}});
                for (uint32_t t = 0; t < 12; ++t) eng_train.step_batch({{pr.second, 1.0f, 0, 0}});
                for (uint32_t t = 0; t < 300; ++t) eng_train.step_batch({{-1, 0.0f, static_cast<uint32_t>(Intervention::ELAPSED_PASSIVE), 0}});
            }
        }
        CudaThoughtEngine eng;
        eng.init(cfg, sd);
        eng.copy_topology_from(eng_train);
        eng.copy_arm_into_all(eng_train, 0);
        eng_train.free_device();
        std::fill(eng.sensory_writes.begin(), eng.sensory_writes.end(), 0);

        double pa_sum[4]{};
        std::vector<StepInput> idle_inps = {
            {-1, 0.0f, static_cast<uint32_t>(Intervention::FREEZE_PLAST), 0},    // NO_IDLE (frozen after fork)
            {-1, 0.0f, static_cast<uint32_t>(Intervention::ELAPSED_PASSIVE), 0}, // ELAPSED_PASSIVE
            {-1, 0.0f, static_cast<uint32_t>(Intervention::SHAM_IDLE), 1},       // SHAM_IDLE
            {-1, 0.0f, static_cast<uint32_t>(Intervention::NONE), 1},            // INTACT_IDLE
        };
        for (uint32_t t = 0; t < t_idle; ++t) {
            eng.step_batch(idle_inps);
            if (t % 20 == 0) {
                for (uint32_t b = 0; b < 4; ++b) {
                    auto a_now = eng.download_pa_a(b);
                    double s = 0.0;
                    for (float v : a_now) s += v;
                    pa_sum[b] += s / cfg.n_pa;
                }
            }
        }
        uint32_t n_samp = (t_idle + 19) / 20;
        bool fin = eng.full_state_finite_audit();
        all_finite = all_finite && fin;

        EndoConfig pc = cfg; pc.B = 2;
        CudaThoughtEngine pe;
        pe.init(pc, sd);
        pe.copy_topology_from(eng);
        std::array<uint8_t*, 3> d_cut_b_masks{nullptr, nullptr, nullptr};
        for (int ch = 0; ch < 3; ++ch) {
            std::vector<uint8_t> sm(cfg.n_pa, 0);
            for (uint32_t i = 0; i < cfg.n_pa; ++i) if (eng.pa_b_proj_masks[ch][i]) sm[i] = 1;
            for (uint32_t nid : eng.ens[3 * ch + 1]) sm[nid] = 1;
            CUDA_CHECK(cudaMalloc(&d_cut_b_masks[ch], cfg.n_pa));
            CUDA_CHECK(cudaMemcpy(d_cut_b_masks[ch], sm.data(), cfg.n_pa, cudaMemcpyHostToDevice));
        }

        per_seed << "    {\n      \"seed\": " << sd << ", \"finite_audit\": " << (fin ? "true" : "false") << ",\n      \"arms\": {\n";
        for (uint32_t b = 0; b < 4; ++b) {
            double one_hop_m = 0, trans_m = 0, cutB_m = 0, lesAC_m = 0, xfoil_m = 0;
            double cutB_ch[3]{}, lesAC_ch[3]{};
            for (int ch = 0; ch < 3; ++ch) {
                int A = 3 * ch, B = 3 * ch + 1, C = 3 * ch + 2;
                double f_i = 0.0, f_cb = 0.0;
                int fc = 0;
                for (int oc = 0; oc < 3; ++oc) {
                    if (oc == ch) continue;
                    int C_other = 3 * oc + 2;
                    f_i  += probe_arm_pair(eng, pe, d_cut_b_masks[ch], b, A, C_other, false, 40);
                    f_cb += probe_arm_pair(eng, pe, d_cut_b_masks[ch], b, A, C_other, true, 40);
                    fc++;
                }
                f_i /= fc; f_cb /= fc;
                double oh = probe_arm_pair(eng, pe, d_cut_b_masks[ch], b, A, B, false, 40) - f_i;
                double tr = probe_arm_pair(eng, pe, d_cut_b_masks[ch], b, A, C, false, 40) - f_i;
                double cb = probe_arm_pair(eng, pe, d_cut_b_masks[ch], b, A, C, true, 40) - f_cb;
                eng.lesion_direct_edges(b, A, C);
                double la = probe_arm_pair(eng, pe, d_cut_b_masks[ch], b, A, C, true, 40) - f_cb;

                one_hop_m += oh / 3.0;
                trans_m   += tr / 3.0;
                cutB_m    += cb / 3.0;
                lesAC_m   += la / 3.0;
                xfoil_m   += f_cb / 3.0;
                cutB_ch[ch] = cb;
                lesAC_ch[ch] = la;
            }
            double ipa = n_samp > 0 ? (pa_sum[b] / n_samp) : 0.0;

            agg[b][0] += one_hop_m / seeds.size();
            agg[b][1] += trans_m / seeds.size();
            agg[b][2] += xfoil_m / seeds.size();
            agg[b][3] += cutB_m / seeds.size();
            agg[b][4] += lesAC_m / seeds.size();
            agg[b][5] += (cutB_m - xfoil_m) / seeds.size();
            agg[b][6] += ipa / seeds.size();

            per_seed << "        \"" << arm_names[b] << "\": {"
                     << "\"1hop\": " << one_hop_m << ", \"trans\": " << trans_m
                     << ", \"cutB_mean\": " << cutB_m << ", \"lesAC_mean\": " << lesAC_m
                     << ", \"cutB_chains\": [" << cutB_ch[0] << "," << cutB_ch[1] << "," << cutB_ch[2] << "]"
                     << ", \"lesAC_chains\": [" << lesAC_ch[0] << "," << lesAC_ch[1] << "," << lesAC_ch[2] << "]"
                     << ", \"cross_foil\": " << xfoil_m
                     << ", \"idle_pa\": " << ipa << ", \"idle_sw\": " << eng.sensory_writes[b] << "}"
                     << (b < 3 ? ",\n" : "\n");
        }
        per_seed << "      }\n    }" << (si + 1 < seeds.size() ? ",\n" : "\n");
        for (int ch = 0; ch < 3; ++ch) CUDA_CHECK(cudaFree(d_cut_b_masks[ch]));
    }
    per_seed << "  ]";

    double elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    os << "],\n  \"finite_audit\": " << (all_finite ? "true" : "false")
       << ",\n  \"elapsed_sec\": " << elapsed_sec << ",\n  \"mean\": {\n";
    for (int b = 0; b < 4; ++b) {
        os << "    \"" << arm_names[b] << "\": {"
           << "\"1hop\": " << agg[b][0] << ", \"trans\": " << agg[b][1] << ", \"cross_foil\": " << agg[b][2]
           << ", \"cutB_mean\": " << agg[b][3] << ", \"lesAC_mean\": " << agg[b][4] << ", \"nt\": " << agg[b][5]
           << ", \"idle_pa\": " << agg[b][6] << "}" << (b < 3 ? ",\n" : "\n");
    }
    os << "  },\n  \"per_seed\": " << per_seed.str() << "\n}\n";

    std::string res = os.str();
    std::printf("%s", res.c_str());
    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << res;
    }
    return all_finite ? 0 : 1;
}
