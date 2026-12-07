// SO-06 Continuum CUDA Pilot:
// 1. (--mode endo)   Tests removing host enable_endo phase switch & ELAPSED_PASSIVE ITI reset
//                   on SO06_Endo2Comp, plus true NO_IDLE_LITERAL (0 silent steps).
// 2. (--mode parity) Long-horizon paired CPU-GPU behavioral equivalence (4 roots 6001..6004, N=16384)
//                   comparing CPU reference vs CUDA sm_89 on actual scientific endpoints.
// 3. (--mode unified) Tests coherence/predictability-gated plasticity (nu_loc suppressing e_fast/e_slow
//                   & plasticity during persistent NoisyTV) + always-on endo (zero is_rest_phase gate)
//                   inside Unified G2.
//
// Build: nvcc -std=c++17 -O3 --fmad=false -arch=sm_89 -lineinfo -Isrc src/so06_cuda_continuum_pilot.cu -o build/so06_cuda_continuum_pilot

#include <cuda_runtime.h>
#include "so06_pool_g.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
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

namespace so06_pilot {

static constexpr int K_PAT = 9;
static constexpr uint32_t BLOCK_SIZE = 256;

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

struct PilotConfig {
    uint32_t n_sa = 4096;
    uint32_t w_pa = 128;
    uint32_t h_pa = 128;
    uint32_t n_pa = 16384;
    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a = 256;
    bool nonadj_perm = false;

    float sens_gain = 1.85f;
    float fire_th = 0.16f;
    float g_inh = 8.50f;
    float div_norm = 0.65f;
    float loc_exc_gain = 1.20f;
    float rec_drive_gain = 0.96f;
    float intra_gain = 0.70f;

    float fat_th = 0.12f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_gain = 0.40f;

    float h_recov = 0.004f;
    float h_deplete = 0.08f;
    float endo_rebound_gain = 0.20f;
    float endo_noise_gain = 0.16f;
    float sham_endo_scale = 8.20f;

    float e_act_th = 0.14f;
    float e_fast_decay = 0.9375f;
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.980f;
    float e_slow_rate = 0.12f;
    float e_slow_floor = 0.14f;
    float stp_recov = 0.012f;
    float stp_u = 0.14f;

    float post_plast_th = 0.25f;
    float pre_quiet_th = 0.12f;
    float eta_hebb = 0.14f;
    float eta_fast = 2.20f;
    float eta_slow = 0.75f;
    float ltd_rate = 1.80f;
    float w_decay = 0.00001f;
    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_hebb = 0.055f;
    float w_max_fast = 0.25f;
    float w_max_cons = 0.25f;
    float tag_th = 0.022f;
    float k_cons = 0.080f;
    float w_budget_fast = 2.50f;
    float w_prot_leak_fast = 0.05f;

    // Unified G2 + Coherence gating
    float kappa_pred = 2.20f;
    float g_homeo = 0.45f;
    float target_pa = 0.028f;
    float alpha_hinh = 0.20f;
    float nu_loc_scale = 2.4f;
    float nu_decay_act = 0.94f;
    float nu_decay_sil = 0.992f;
    float nu_coh_th = 0.45f;
};

struct StepFlags {
    int sens_pat = -1;
    const float* custom_sa_drive = nullptr; // optional host ptr (only used via sa_cur)
    float sens_weight = 0.0f;
    uint32_t iv = 0; // Intervention
    uint32_t enable_endo = 0;
    uint32_t no_sens_gate = 0;
    uint32_t use_coh_gate = 0;
    float calm_gate = 1.0f;
    float homeo_inh = 0.0f;
};

__device__ __host__ inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

__constant__ float c_kern[25] = {
    0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f,
    0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f,
    0.1353353f, 0.6065307f, 0.0000000f, 0.6065307f, 0.1353353f,
    0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f,
    0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f
};

static constexpr float h_kern[5][5] = {
    {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f},
    {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
    {0.1353353f, 0.6065307f, 0.0000000f, 0.6065307f, 0.1353353f},
    {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
    {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f}
};

__global__ void k_sa_step(const float* __restrict__ sa_cur, float* __restrict__ sa_nxt,
                          const float* __restrict__ pat_mask, float sens_weight, uint32_t n_sa) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_sa) return;
    float drv = (pat_mask != nullptr && sens_weight != 0.0f) ? (sens_weight * pat_mask[i]) : 0.0f;
    sa_nxt[i] = clampf(0.40f * sa_cur[i] + 0.60f * drv, 0.0f, 1.0f);
}

__global__ void k_reduce_sum(const float* __restrict__ arr, uint32_t n, float* __restrict__ out_sum) {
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

__global__ void k_pa_step(
    PilotConfig c,
    const uint32_t* __restrict__ pa_sa_src,
    const uint32_t* __restrict__ pa_rec_src,
    const float* __restrict__ pa_jit,
    const uint8_t* __restrict__ sil_mask,
    const float* __restrict__ sa_cur,
    const float* __restrict__ pa_a_cur,
    const float* __restrict__ pa_q_cur,
    const float* __restrict__ pa_h_cur,
    const float* __restrict__ pa_efast_cur,
    const float* __restrict__ pa_eslow_cur,
    const float* __restrict__ pa_xstp_cur,
    const float* __restrict__ pa_nuloc_cur,
    uint32_t* __restrict__ pa_chaos,
    float* __restrict__ pa_a_nxt,
    float* __restrict__ pa_q_nxt,
    float* __restrict__ pa_h_nxt,
    float* __restrict__ pa_efast_nxt,
    float* __restrict__ pa_eslow_nxt,
    float* __restrict__ pa_xstp_nxt,
    float* __restrict__ pa_nuloc_nxt,
    float* __restrict__ pa_rec_w,
    float* __restrict__ pa_rec_w_fast,
    float* __restrict__ pa_rec_w_cons,
    double* __restrict__ out_err_sum,
    uint32_t* __restrict__ out_bad,
    float mean_a,
    float homeo_inh,
    float calm_gate,
    bool has_sens,
    bool cut_endo,
    bool cut_inter,
    bool freeze_plast,
    bool sham_idle,
    bool no_sens_gate,
    bool use_coh_gate)
{
    __shared__ double serr[BLOCK_SIZE];
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    double local_err = 0.0;

    if (i < c.n_pa) {
        float jit = pa_jit[i];
        float sa_sum = 0.0f;
        for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
            sa_sum += sa_cur[pa_sa_src[static_cast<size_t>(k) * c.n_pa + i]];
        }
        float coinc = c.sens_gain * fmaxf(0.0f, (sa_sum / static_cast<float>(c.k_sa_to_a)) - 0.18f);

        float rec_drive = 0.0f, intra_a = 0.0f;
        if (!cut_inter) {
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * c.n_pa + i;
                uint32_t j = pa_rec_src[e];
                float w = pa_rec_w[e];
                float xj = pa_xstp_cur[j];
                rec_drive += w * (xj * pa_efast_cur[j]);
                intra_a   += w * (xj * pa_a_cur[j]);
            }
        }
        float pred = c.rec_drive_gain * rec_drive + c.intra_gain * intra_a;
        float delta_nov = (coinc > 0.05f) ? fmaxf(0.0f, coinc - c.kappa_pred * pred) : 0.0f;
        local_err = static_cast<double>(delta_nov);

        float nu_loc = pa_nuloc_cur[i];
        float nu_loc_n = nu_loc;
        if (coinc > 0.05f) {
            float nov_i = fminf(1.0f, delta_nov * c.nu_loc_scale);
            nu_loc_n = clampf(c.nu_decay_act * nu_loc + (1.0f - c.nu_decay_act) * nov_i, 0.0f, 1.0f);
        } else {
            nu_loc_n = clampf(c.nu_decay_sil * nu_loc, 0.0f, 1.0f);
        }
        float coh_gate = use_coh_gate ? clampf(1.0f - (nu_loc / c.nu_coh_th), 0.0f, 1.0f) : 1.0f;

        float loc_exc = 0.0f, h_nbr_sum = 0.0f;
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
                loc_exc += c_kern[(dy + 2) * 5 + (dx + 2)] * (pa_xstp_cur[nb] * pa_a_cur[nb]);
                if (abs(dx) + abs(dy) == 1) h_nbr_sum += pa_h_cur[nb];
            }
        }
        loc_exc = c.loc_exc_gain * (loc_exc / 5.2830658f);
        float h_loc = 0.75f * pa_h_cur[i] + 0.25f * (0.25f * h_nbr_sum);

        uint32_t cs = pa_chaos[i];
        cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5;
        pa_chaos[i] = cs;
        float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;

        float endo_in = 0.0f;
        if (!cut_endo && (no_sens_gate || !has_sens)) {
            float sc = sham_idle ? c.sham_endo_scale : 1.0f;
            float h2 = h_loc * h_loc;
            float h_pow = h2 * h2 * h2;
            endo_in = calm_gate * sc * h_pow * (c.endo_rebound_gain + c.endo_noise_gain * u01);
        }

        float u = pa_a_cur[i];
        float fq = pa_q_cur[i];
        float drive = jit * (coinc + endo_in + loc_exc + pred - c.g_inh * mean_a - homeo_inh - c.fat_gain * fq * fq);
        float th = c.fire_th * jit;
        float fire = (drive > th) ? (tanhf(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

        float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
        if (sil_mask[i] != 0) un = 0.0f;
        float qn = clampf((1.0f - c.fat_recov) * fq + c.fat_rate * fmaxf(0.0f, u - c.fat_th), 0.0f, 1.0f);
        float hn = clampf(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);

        float act_exc = fmaxf(0.0f, u - c.e_act_th) * coh_gate;
        float efn = clampf(c.e_fast_decay * pa_efast_cur[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
        float esn = clampf(c.e_slow_decay * pa_eslow_cur[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
        float xn  = clampf(pa_xstp_cur[i] + c.stp_recov * (1.0f - pa_xstp_cur[i]) - c.stp_u * u * pa_xstp_cur[i], 0.05f, 1.0f);

        pa_a_nxt[i] = un;
        pa_q_nxt[i] = qn;
        pa_h_nxt[i] = hn;
        pa_efast_nxt[i] = efn;
        pa_eslow_nxt[i] = esn;
        pa_xstp_nxt[i] = xn;
        pa_nuloc_nxt[i] = nu_loc_n;

        if (!freeze_plast) {
            float post_exc = fmaxf(0.0f, un - c.post_plast_th) * coh_gate;
            float wf_sum = 0.0f;
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                size_t e = static_cast<size_t>(k) * c.n_pa + i;
                uint32_t j = pa_rec_src[e];
                float wf = pa_rec_w_fast[e];
                float wc = pa_rec_w_cons[e];
                float w  = wf + wc;
                float dwf = -c.w_decay * (wf - c.w_init);
                if (post_exc > 0.0f) {
                    float aj = pa_a_cur[j];
                    if (aj >= c.pre_quiet_th) {
                        dwf += c.eta_hebb * fmaxf(0.0f, aj - c.pre_quiet_th) * post_exc * fmaxf(0.0f, c.w_max_hebb - w);
                    } else {
                        float ef = pa_efast_cur[j];
                        float es = fmaxf(0.0f, pa_eslow_cur[j] - c.e_slow_floor);
                        if (ef > 0.08f) dwf += c.eta_fast * ef * post_exc * (c.w_max - w);
                        if (es > 0.0f)  dwf += c.eta_slow * es * post_exc * (c.w_max - w);
                    }
                    if (w < c.tag_th) dwf -= c.ltd_rate * post_exc * wf;
                }
                wf = clampf(wf + dwf, 0.0f, c.w_max_fast);
                if (post_exc > 0.0f && wf > c.tag_th) {
                    float dcons = c.k_cons * post_exc * (wf - c.tag_th) * fmaxf(0.0f, c.w_max_cons - wc);
                    wc = clampf(wc + dcons, 0.0f, c.w_max_cons);
                    wf = fmaxf(0.0f, wf - dcons);
                }
                if (!isfinite(wf) || !isfinite(wc)) atomicAdd(out_bad, 1u);
                pa_rec_w_fast[e] = wf;
                pa_rec_w_cons[e] = wc;
                wf_sum += wf;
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
                pa_rec_w[e] = clampf(pa_rec_w_cons[e] + pa_rec_w_fast[e], 0.0f, c.w_max);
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

__global__ void k_audit_finite(const float* __restrict__ arr, size_t n, uint32_t* __restrict__ bad_flag) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(arr[i])) atomicAdd(bad_flag, 1u);
}

__global__ void k_fill_float(size_t n, float val, float* __restrict__ arr) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) arr[i] = val;
}

struct Topology {
    PilotConfig cfg;
    std::array<std::vector<float>, K_PAT> pat_masks;
    std::array<std::vector<uint32_t>, K_PAT> ens;
    std::vector<int8_t> node_owner;
    std::vector<uint8_t> pa_b_proj_mask;
    std::vector<uint32_t> h_pa_sa_src;
    std::vector<uint32_t> h_pa_rec_src;
    std::vector<float> h_pa_jit, h_pa_h_init;
    std::vector<uint32_t> h_pa_chaos_init;
    std::vector<float> h_w_fast_init, h_w_cons_init, h_w_init;

    static float torus_dist2(uint32_t i, uint32_t w, uint32_t h, float cx, float cy) {
        float x = static_cast<float>(i % w), y = static_cast<float>(i / w);
        float dx = std::fabs(x - cx); if (dx > 0.5f * w) dx = w - dx;
        float dy = std::fabs(y - cy); if (dy > 0.5f * h) dy = h - dy;
        return dx * dx + dy * dy;
    }

    void build(const PilotConfig& c, uint64_t seed) {
        cfg = c;
        Rng rng(seed);
        uint32_t blk = c.n_sa / K_PAT;

        for (int p = 0; p < K_PAT; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            uint32_t lo = static_cast<uint32_t>(p) * blk;
            uint32_t hi = std::min(c.n_sa, lo + blk);
            for (uint32_t i = lo; i < hi; ++i) pat_masks[p][i] = 1.0f;
            ens[p].clear();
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
        size_t n_sa_e = static_cast<size_t>(c.n_pa) * c.k_sa_to_a;
        size_t n_rec  = static_cast<size_t>(c.n_pa) * c.k_rec_a;
        h_pa_sa_src.resize(n_sa_e);
        h_pa_rec_src.resize(n_rec);
        h_w_fast_init.resize(n_rec);
        h_w_cons_init.assign(n_rec, 0.0f);
        h_w_init.resize(n_rec);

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
                float w0 = c.w_init * rng.uniform_f(0.7f, 1.3f);
                h_w_fast_init[e] = w0;
                h_w_init[e] = w0;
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
        pa_b_proj_mask.assign(c.n_pa, 0);
        for (uint32_t i = 0; i < c.n_pa; ++i) if (proj[i][1] >= 0.125f) pa_b_proj_mask[i] = 1;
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
                if (node_owner[nid] == -1) { node_owner[nid] = static_cast<int8_t>(p); ens[p].push_back(nid); }
            }
        }
    }
};

// ==================== CUDA ENGINE ====================
struct CudaEngine {
    PilotConfig cfg;
    const Topology* topo = nullptr;
    bool allocated = false;

    uint32_t *d_pa_sa_src = nullptr, *d_pa_rec_src = nullptr, *d_pa_chaos = nullptr, *d_bad = nullptr;
    uint8_t *d_sil_mask = nullptr;
    float *d_pa_jit = nullptr, *d_pat_masks = nullptr;
    float *d_sa_cur = nullptr, *d_sa_nxt = nullptr;
    float *d_pa_a_cur = nullptr, *d_pa_a_nxt = nullptr;
    float *d_pa_q_cur = nullptr, *d_pa_q_nxt = nullptr;
    float *d_pa_h_cur = nullptr, *d_pa_h_nxt = nullptr;
    float *d_pa_ef_cur = nullptr, *d_pa_ef_nxt = nullptr;
    float *d_pa_es_cur = nullptr, *d_pa_es_nxt = nullptr;
    float *d_pa_x_cur = nullptr, *d_pa_x_nxt = nullptr;
    float *d_pa_nu_cur = nullptr, *d_pa_nu_nxt = nullptr;
    float *d_rec_w = nullptr, *d_rec_wf = nullptr, *d_rec_wc = nullptr;
    float *d_mean_a_sum = nullptr;
    double *d_err_sum = nullptr;

    // Snapshots for fast probe reset
    float *d_snap_a = nullptr, *d_snap_q = nullptr, *d_snap_h = nullptr;
    float *d_snap_ef = nullptr, *d_snap_es = nullptr, *d_snap_x = nullptr, *d_snap_nu = nullptr;
    uint32_t *d_snap_chaos = nullptr;

    std::vector<float> h_sa, h_pa_a;
    uint64_t sensory_writes = 0;
    uint64_t rest_sensory_writes = 0;
    double last_mean_err = 0.0;
    bool last_sens_active = false;
    float rest_depth = 0.0f;
    float h_inh = 0.0f;

    void alloc(const PilotConfig& c) {
        if (allocated && cfg.n_pa == c.n_pa && cfg.n_sa == c.n_sa && cfg.k_rec_a == c.k_rec_a) {
            cfg = c;
            return;
        }
        free_device();
        cfg = c;
        size_t n_sa_e = static_cast<size_t>(c.n_pa) * c.k_sa_to_a;
        size_t n_rec  = static_cast<size_t>(c.n_pa) * c.k_rec_a;
        CUDA_CHECK(cudaMalloc(&d_pa_sa_src, n_sa_e * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pa_rec_src, n_rec * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pa_chaos, c.n_pa * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_bad, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sil_mask, c.n_pa * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_pa_jit, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pat_masks, static_cast<size_t>(K_PAT) * c.n_sa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sa_cur, c.n_sa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sa_nxt, c.n_sa * sizeof(float)));

        auto m_pa = [&](float** p) { CUDA_CHECK(cudaMalloc(p, c.n_pa * sizeof(float))); };
        m_pa(&d_pa_a_cur); m_pa(&d_pa_a_nxt);
        m_pa(&d_pa_q_cur); m_pa(&d_pa_q_nxt);
        m_pa(&d_pa_h_cur); m_pa(&d_pa_h_nxt);
        m_pa(&d_pa_ef_cur); m_pa(&d_pa_ef_nxt);
        m_pa(&d_pa_es_cur); m_pa(&d_pa_es_nxt);
        m_pa(&d_pa_x_cur); m_pa(&d_pa_x_nxt);
        m_pa(&d_pa_nu_cur); m_pa(&d_pa_nu_nxt);

        CUDA_CHECK(cudaMalloc(&d_rec_w, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rec_wf, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rec_wc, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mean_a_sum, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_err_sum, sizeof(double)));

        m_pa(&d_snap_a); m_pa(&d_snap_q); m_pa(&d_snap_h);
        m_pa(&d_snap_ef); m_pa(&d_snap_es); m_pa(&d_snap_x); m_pa(&d_snap_nu);
        CUDA_CHECK(cudaMalloc(&d_snap_chaos, c.n_pa * sizeof(uint32_t)));

        h_sa.resize(c.n_sa);
        h_pa_a.resize(c.n_pa);
        allocated = true;
    }

    void free_device() {
        if (!allocated) return;
        cudaFree(d_pa_sa_src); cudaFree(d_pa_rec_src); cudaFree(d_pa_chaos); cudaFree(d_bad);
        cudaFree(d_sil_mask); cudaFree(d_pa_jit); cudaFree(d_pat_masks);
        cudaFree(d_sa_cur); cudaFree(d_sa_nxt);
        cudaFree(d_pa_a_cur); cudaFree(d_pa_a_nxt);
        cudaFree(d_pa_q_cur); cudaFree(d_pa_q_nxt);
        cudaFree(d_pa_h_cur); cudaFree(d_pa_h_nxt);
        cudaFree(d_pa_ef_cur); cudaFree(d_pa_ef_nxt);
        cudaFree(d_pa_es_cur); cudaFree(d_pa_es_nxt);
        cudaFree(d_pa_x_cur); cudaFree(d_pa_x_nxt);
        cudaFree(d_pa_nu_cur); cudaFree(d_pa_nu_nxt);
        cudaFree(d_rec_w); cudaFree(d_rec_wf); cudaFree(d_rec_wc);
        cudaFree(d_mean_a_sum); cudaFree(d_err_sum);
        cudaFree(d_snap_a); cudaFree(d_snap_q); cudaFree(d_snap_h);
        cudaFree(d_snap_ef); cudaFree(d_snap_es); cudaFree(d_snap_x); cudaFree(d_snap_nu);
        cudaFree(d_snap_chaos);
        allocated = false;
    }

    ~CudaEngine() { free_device(); }

    void reset_from_topology(const Topology& t) {
        topo = &t;
        alloc(t.cfg);
        size_t n_sa_e = static_cast<size_t>(cfg.n_pa) * cfg.k_sa_to_a;
        size_t n_rec  = static_cast<size_t>(cfg.n_pa) * cfg.k_rec_a;
        CUDA_CHECK(cudaMemcpy(d_pa_sa_src, t.h_pa_sa_src.data(), n_sa_e * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_rec_src, t.h_pa_rec_src.data(), n_rec * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_jit, t.h_pa_jit.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_chaos, t.h_pa_chaos_init.data(), cfg.n_pa * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_h_cur, t.h_pa_h_init.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        for (int p = 0; p < K_PAT; ++p) {
            CUDA_CHECK(cudaMemcpy(d_pat_masks + static_cast<size_t>(p) * cfg.n_sa, t.pat_masks[p].data(), cfg.n_sa * sizeof(float), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_rec_wf, t.h_w_fast_init.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rec_wc, t.h_w_cons_init.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rec_w, t.h_w_init.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_sil_mask, 0, cfg.n_pa));
        zero_fast_slow();
        CUDA_CHECK(cudaMemcpy(d_pa_h_cur, t.h_pa_h_init.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        sensory_writes = 0;
        rest_sensory_writes = 0;
        last_mean_err = 0.0;
        last_sens_active = false;
        rest_depth = 0.0f;
        h_inh = 0.0f;
    }

    void zero_fast_slow() {
        uint32_t b = (cfg.n_pa + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CUDA_CHECK(cudaMemset(d_sa_cur, 0, cfg.n_sa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_a_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_q_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_ef_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_es_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_nu_cur, 0, cfg.n_pa * sizeof(float)));
        k_fill_float<<<b, BLOCK_SIZE>>>(cfg.n_pa, 1.0f, d_pa_h_cur);
        k_fill_float<<<b, BLOCK_SIZE>>>(cfg.n_pa, 1.0f, d_pa_x_cur);
        std::fill(h_sa.begin(), h_sa.end(), 0.0f);
    }

    void save_fast_snapshot() {
        size_t sz = cfg.n_pa * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_snap_a, d_pa_a_cur, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_q, d_pa_q_cur, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_h, d_pa_h_cur, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_ef, d_pa_ef_cur, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_es, d_pa_es_cur, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_x, d_pa_x_cur, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_nu, d_pa_nu_cur, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_chaos, d_pa_chaos, cfg.n_pa * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
    }

    void restore_fast_snapshot() {
        size_t sz = cfg.n_pa * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_pa_a_cur, d_snap_a, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_q_cur, d_snap_q, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_h_cur, d_snap_h, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_ef_cur, d_snap_ef, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_es_cur, d_snap_es, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_x_cur, d_snap_x, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_nu_cur, d_snap_nu, sz, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_chaos, d_snap_chaos, cfg.n_pa * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(d_sa_cur, 0, cfg.n_sa * sizeof(float)));
        std::fill(h_sa.begin(), h_sa.end(), 0.0f);
    }

    bool step(int sens_pat, const std::vector<float>* custom_mask, float sens_weight,
              Intervention iv, bool enable_endo, bool no_sens_gate = false,
              bool use_coh_gate = false, bool use_legacy_rest_gate = false,
              bool is_rest_phase = false, float* out_mean_a = nullptr)
    {
        bool has_sens = (sens_weight != 0.0f) && (custom_mask != nullptr || (sens_pat >= 0 && sens_pat < K_PAT));
        if (has_sens) {
            sensory_writes++;
            if (is_rest_phase) rest_sensory_writes++;
        }

        // Update SA on host if custom_mask or needed for last_sens_active, or on GPU for pat_mask
        if (use_legacy_rest_gate || custom_mask != nullptr) {
            double sa_sum_all = 0.0;
            const std::vector<float>* m = custom_mask ? custom_mask : (has_sens ? &topo->pat_masks[sens_pat] : nullptr);
            std::vector<float> sa_n(cfg.n_sa);
            for (uint32_t i = 0; i < cfg.n_sa; ++i) {
                float drv = (m && sens_weight != 0.0f) ? (sens_weight * (*m)[i]) : 0.0f;
                sa_n[i] = clampf(0.40f * h_sa[i] + 0.60f * drv, 0.0f, 1.0f);
                sa_sum_all += h_sa[i];
            }
            last_sens_active = (sa_sum_all / cfg.n_sa) > 0.02;
            CUDA_CHECK(cudaMemcpy(d_sa_cur, h_sa.data(), cfg.n_sa * sizeof(float), cudaMemcpyHostToDevice));
            h_sa.swap(sa_n);
            CUDA_CHECK(cudaMemcpy(d_sa_nxt, h_sa.data(), cfg.n_sa * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            uint32_t sa_blocks = (cfg.n_sa + BLOCK_SIZE - 1) / BLOCK_SIZE;
            const float* pm = has_sens ? (d_pat_masks + static_cast<size_t>(sens_pat) * cfg.n_sa) : nullptr;
            k_sa_step<<<sa_blocks, BLOCK_SIZE>>>(d_sa_cur, d_sa_nxt, pm, sens_weight, cfg.n_sa);
        }

        uint32_t blocks = (cfg.n_pa + BLOCK_SIZE - 1) / BLOCK_SIZE;
        CUDA_CHECK(cudaMemset(d_mean_a_sum, 0, sizeof(float)));
        k_reduce_sum<<<blocks, BLOCK_SIZE>>>(d_pa_a_cur, cfg.n_pa, d_mean_a_sum);
        float mean_a_sum = 0.0f;
        CUDA_CHECK(cudaMemcpy(&mean_a_sum, d_mean_a_sum, sizeof(float), cudaMemcpyDeviceToHost));
        float mean_a = mean_a_sum / static_cast<float>(cfg.n_pa);
        if (out_mean_a) *out_mean_a = mean_a;

        bool cut_endo = (iv == Intervention::ELAPSED_PASSIVE || !enable_endo);
        bool cut_inter = (iv == Intervention::SHAM_IDLE);
        bool freeze_plast = (iv == Intervention::ELAPSED_PASSIVE || iv == Intervention::FREEZE_PLAST);
        bool sham_idle = (iv == Intervention::SHAM_IDLE);

        float calm_gate = 1.0f;
        float homeo_inh = 0.0f;
        if (use_legacy_rest_gate) {
            float calm_base = clampf(1.0f - (mean_a - 0.024f) / 0.018f, 0.0f, 1.0f);
            if (is_rest_phase && !cut_endo) rest_depth = std::min(1.0f, rest_depth + (1.0f - rest_depth) / 60.0f);
            else rest_depth *= 0.90f;
            calm_gate = calm_base * (rest_depth * rest_depth);
            if (!has_sens && !cut_endo && is_rest_phase) {
                h_inh = clampf(h_inh + cfg.alpha_hinh * (mean_a - cfg.target_pa), 0.0f, 1.0f);
                homeo_inh = cfg.g_homeo * h_inh;
            } else {
                h_inh = 0.0f;
            }
        } else if (use_coh_gate) {
            // Always-on homeostatic regulation without any host is_rest_phase flag!
            if (!has_sens && !cut_endo) {
                h_inh = clampf(h_inh + cfg.alpha_hinh * (mean_a - cfg.target_pa), 0.0f, 1.0f);
                homeo_inh = cfg.g_homeo * h_inh;
            } else {
                h_inh *= 0.85f;
            }
        }

        CUDA_CHECK(cudaMemset(d_err_sum, 0, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(uint32_t)));
        k_pa_step<<<blocks, BLOCK_SIZE>>>(
            cfg, d_pa_sa_src, d_pa_rec_src, d_pa_jit, d_sil_mask,
            d_sa_cur, d_pa_a_cur, d_pa_q_cur, d_pa_h_cur,
            d_pa_ef_cur, d_pa_es_cur, d_pa_x_cur, d_pa_nu_cur, d_pa_chaos,
            d_pa_a_nxt, d_pa_q_nxt, d_pa_h_nxt,
            d_pa_ef_nxt, d_pa_es_nxt, d_pa_x_nxt, d_pa_nu_nxt,
            d_rec_w, d_rec_wf, d_rec_wc, d_err_sum, d_bad,
            mean_a, homeo_inh, calm_gate, has_sens, cut_endo, cut_inter,
            freeze_plast, sham_idle, no_sens_gate, use_coh_gate
        );

        double err_sum = 0.0;
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&err_sum, d_err_sum, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        last_mean_err = err_sum / cfg.n_pa;

        std::swap(d_sa_cur, d_sa_nxt);
        std::swap(d_pa_a_cur, d_pa_a_nxt);
        std::swap(d_pa_q_cur, d_pa_q_nxt);
        std::swap(d_pa_h_cur, d_pa_h_nxt);
        std::swap(d_pa_ef_cur, d_pa_ef_nxt);
        std::swap(d_pa_es_cur, d_pa_es_nxt);
        std::swap(d_pa_x_cur, d_pa_x_nxt);
        std::swap(d_pa_nu_cur, d_pa_nu_nxt);
        return bad == 0;
    }

    void sync_pa_a() { CUDA_CHECK(cudaMemcpy(h_pa_a.data(), d_pa_a_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost)); }
    double ens_act(int p) const {
        double s = 0.0;
        for (uint32_t nid : topo->ens[p]) s += h_pa_a[nid];
        return topo->ens[p].empty() ? 0.0 : (s / topo->ens[p].size());
    }
    double mean_pa_a() {
        sync_pa_a();
        double s = 0.0;
        for (float v : h_pa_a) s += v;
        return s / cfg.n_pa;
    }
    std::vector<float> download_rec_w() const {
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec_a;
        std::vector<float> w(n_rec);
        CUDA_CHECK(cudaMemcpy(w.data(), d_rec_w, n_rec * sizeof(float), cudaMemcpyDeviceToHost));
        return w;
    }
    double mean_w(const std::vector<float>& w, int src_p, int dst_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : topo->ens[dst_p]) {
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t off = static_cast<size_t>(k) * cfg.n_pa + i;
                if (topo->node_owner[topo->h_pa_rec_src[off]] == src_p) { s += w[off]; cnt++; }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }
    void lesion_direct_edges(int src_p, int dst_p) {
        auto w = download_rec_w();
        for (uint32_t i : topo->ens[dst_p]) {
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t off = static_cast<size_t>(k) * cfg.n_pa + i;
                if (topo->node_owner[topo->h_pa_rec_src[off]] == src_p) w[off] = 0.0f;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_rec_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    bool full_state_finite_audit() {
        CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(uint32_t)));
        auto chk = [&](const float* p, size_t n) {
            uint32_t b = static_cast<uint32_t>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
            k_audit_finite<<<b, BLOCK_SIZE>>>(p, n, d_bad);
        };
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec_a;
        chk(d_sa_cur, cfg.n_sa);
        chk(d_pa_a_cur, cfg.n_pa); chk(d_pa_q_cur, cfg.n_pa); chk(d_pa_h_cur, cfg.n_pa);
        chk(d_pa_ef_cur, cfg.n_pa); chk(d_pa_es_cur, cfg.n_pa); chk(d_pa_x_cur, cfg.n_pa);
        chk(d_pa_nu_cur, cfg.n_pa);
        chk(d_rec_w, n_rec); chk(d_rec_wf, n_rec); chk(d_rec_wc, n_rec);
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return bad == 0;
    }
    void set_cut_b_mask(bool cut_b) {
        std::vector<uint8_t> sm(cfg.n_pa, 0);
        if (cut_b) {
            for (uint32_t i = 0; i < cfg.n_pa; ++i) if (topo->pa_b_proj_mask[i]) sm[i] = 1;
            for (uint32_t nid : topo->ens[1]) sm[nid] = 1;
        }
        CUDA_CHECK(cudaMemcpy(d_sil_mask, sm.data(), cfg.n_pa, cudaMemcpyHostToDevice));
    }
    double probe_pair(int cue_p, int tgt_p, bool cut_b, bool enable_endo_probe, uint32_t t_end = 40) {
        zero_fast_slow();
        set_cut_b_mask(cut_b);
        save_fast_snapshot();
        std::vector<double> vp(t_end, 0.0), vnp(t_end, 0.0);
        for (uint32_t t = 0; t < t_end; ++t) {
            step((t < 12) ? cue_p : -1, nullptr, (t < 12) ? 1.0f : 0.0f, Intervention::FREEZE_PLAST, enable_endo_probe);
            if (t >= 8) { sync_pa_a(); vp[t] = ens_act(tgt_p); }
        }
        restore_fast_snapshot();
        for (uint32_t t = 0; t < t_end; ++t) {
            step(-1, nullptr, 0.0f, Intervention::FREEZE_PLAST, enable_endo_probe);
            if (t >= 8) { sync_pa_a(); vnp[t] = ens_act(tgt_p); }
        }
        set_cut_b_mask(false);
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 8; t < t_end; ++t) { mx_p = std::max(mx_p, vp[t]); mx_np = std::max(mx_np, vnp[t]); }
        return mx_p - mx_np;
    }
};

// ==================== CPU REFERENCE ENGINE (FOR LONG-HORIZON PARITY) ====================
struct CpuEngine {
    PilotConfig cfg;
    const Topology* topo = nullptr;
    std::vector<float> sa, pa_a, pa_q, pa_h, pa_ef, pa_es, pa_x, pa_nu;
    std::vector<float> rw, wf, wc;
    std::vector<uint32_t> pa_chaos;
    std::vector<uint8_t> sil_mask;
    std::vector<float> snap_a, snap_q, snap_h, snap_ef, snap_es, snap_x, snap_nu;
    std::vector<uint32_t> snap_chaos;
    uint64_t sensory_writes = 0;

    void reset_from_topology(const Topology& t) {
        topo = &t;
        cfg = t.cfg;
        sa.assign(cfg.n_sa, 0.0f);
        pa_a.assign(cfg.n_pa, 0.0f);
        pa_q.assign(cfg.n_pa, 0.0f);
        pa_h = t.h_pa_h_init;
        pa_ef.assign(cfg.n_pa, 0.0f);
        pa_es.assign(cfg.n_pa, 0.0f);
        pa_x.assign(cfg.n_pa, 1.0f);
        pa_nu.assign(cfg.n_pa, 0.0f);
        pa_chaos = t.h_pa_chaos_init;
        wf = t.h_w_fast_init;
        wc = t.h_w_cons_init;
        rw = t.h_w_init;
        sil_mask.assign(cfg.n_pa, 0);
        sensory_writes = 0;
    }

    void zero_fast_slow() {
        std::fill(sa.begin(), sa.end(), 0.0f);
        std::fill(pa_a.begin(), pa_a.end(), 0.0f);
        std::fill(pa_q.begin(), pa_q.end(), 0.0f);
        std::fill(pa_h.begin(), pa_h.end(), 1.0f);
        std::fill(pa_ef.begin(), pa_ef.end(), 0.0f);
        std::fill(pa_es.begin(), pa_es.end(), 0.0f);
        std::fill(pa_x.begin(), pa_x.end(), 1.0f);
        std::fill(pa_nu.begin(), pa_nu.end(), 0.0f);
    }

    void save_fast_snapshot() {
        snap_a = pa_a; snap_q = pa_q; snap_h = pa_h;
        snap_ef = pa_ef; snap_es = pa_es; snap_x = pa_x; snap_nu = pa_nu;
        snap_chaos = pa_chaos;
    }

    void restore_fast_snapshot() {
        pa_a = snap_a; pa_q = snap_q; pa_h = snap_h;
        pa_ef = snap_ef; pa_es = snap_es; pa_x = snap_x; pa_nu = snap_nu;
        pa_chaos = snap_chaos;
        std::fill(sa.begin(), sa.end(), 0.0f);
    }

    void step(int sens_pat, float sens_weight, Intervention iv, bool enable_endo) {
        bool has_sens = (sens_pat >= 0 && sens_pat < K_PAT && sens_weight != 0.0f);
        if (has_sens) sensory_writes++;
        std::vector<float> sa_n(cfg.n_sa);
        for (uint32_t i = 0; i < cfg.n_sa; ++i) {
            float drv = has_sens ? (sens_weight * topo->pat_masks[sens_pat][i]) : 0.0f;
            sa_n[i] = clampf(0.40f * sa[i] + 0.60f * drv, 0.0f, 1.0f);
        }
        float sum_a = 0.0f;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) sum_a += pa_a[i];
        float mean_a = sum_a / cfg.n_pa;

        bool cut_endo = (iv == Intervention::ELAPSED_PASSIVE || !enable_endo);
        bool cut_inter = (iv == Intervention::SHAM_IDLE);
        bool freeze_plast = (iv == Intervention::ELAPSED_PASSIVE || iv == Intervention::FREEZE_PLAST);
        bool sham_idle = (iv == Intervention::SHAM_IDLE);

        std::vector<float> pa_a_n(cfg.n_pa), pa_q_n(cfg.n_pa), pa_h_n(cfg.n_pa), pa_ef_n(cfg.n_pa), pa_es_n(cfg.n_pa), pa_x_n(cfg.n_pa);
        #pragma omp parallel for schedule(static)
        for (int ii = 0; ii < static_cast<int>(cfg.n_pa); ++ii) {
            uint32_t i = static_cast<uint32_t>(ii);
            float jit = topo->h_pa_jit[i];
            float sa_sum = 0.0f;
            for (uint32_t k = 0; k < cfg.k_sa_to_a; ++k) sa_sum += sa[topo->h_pa_sa_src[static_cast<size_t>(k) * cfg.n_pa + i]];
            float coinc = cfg.sens_gain * std::max(0.0f, (sa_sum / cfg.k_sa_to_a) - 0.18f);
            float rec_drive = 0.0f, intra_a = 0.0f;
            if (!cut_inter) {
                for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                    size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                    uint32_t j = topo->h_pa_rec_src[e];
                    float w = rw[e];
                    float xj = pa_x[j];
                    rec_drive += w * (xj * pa_ef[j]);
                    intra_a   += w * (xj * pa_a[j]);
                }
            }
            float pred = cfg.rec_drive_gain * rec_drive + cfg.intra_gain * intra_a;
            float loc_exc = 0.0f, h_nbr = 0.0f;
            int x0 = static_cast<int>(i % cfg.w_pa), y0 = static_cast<int>(i / cfg.w_pa);
            int w_i = static_cast<int>(cfg.w_pa), h_i = static_cast<int>(cfg.h_pa);
            for (int dy = -2; dy <= 2; ++dy) {
                int y = (y0 + dy + h_i) % h_i;
                uint32_t row = static_cast<uint32_t>(y) * cfg.w_pa;
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int x = (x0 + dx + w_i) % w_i;
                    uint32_t nb = row + static_cast<uint32_t>(x);
                    loc_exc += h_kern[dy + 2][dx + 2] * (pa_x[nb] * pa_a[nb]);
                    if (std::abs(dx) + std::abs(dy) == 1) h_nbr += pa_h[nb];
                }
            }
            loc_exc = cfg.loc_exc_gain * (loc_exc / 5.2830658f);
            float h_loc = 0.75f * pa_h[i] + 0.25f * (0.25f * h_nbr);
            uint32_t cs = pa_chaos[i];
            cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5;
            pa_chaos[i] = cs;
            float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;
            float endo_in = 0.0f;
            if (!cut_endo && !has_sens) {
                float sc = sham_idle ? cfg.sham_endo_scale : 1.0f;
                float h2 = h_loc * h_loc;
                endo_in = sc * (h2 * h2 * h2) * (cfg.endo_rebound_gain + cfg.endo_noise_gain * u01);
            }
            float u = pa_a[i], fq = pa_q[i];
            float drive = jit * (coinc + endo_in + loc_exc + pred - cfg.g_inh * mean_a - cfg.fat_gain * fq * fq);
            float th = cfg.fire_th * jit;
            float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
            float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
            if (sil_mask[i] != 0) un = 0.0f;
            float qn = clampf((1.0f - cfg.fat_recov) * fq + cfg.fat_rate * std::max(0.0f, u - cfg.fat_th), 0.0f, 1.0f);
            float hn = clampf(h_loc + cfg.h_recov * jit * (1.0f - h_loc) - cfg.h_deplete * u * h_loc, 0.0f, 1.0f);
            float act_exc = std::max(0.0f, u - cfg.e_act_th);
            float efn = clampf(cfg.e_fast_decay * pa_ef[i] + cfg.e_fast_rate * act_exc, 0.0f, 1.0f);
            float esn = clampf(cfg.e_slow_decay * pa_es[i] + cfg.e_slow_rate * act_exc, 0.0f, 1.0f);
            float xn  = clampf(pa_x[i] + cfg.stp_recov * (1.0f - pa_x[i]) - cfg.stp_u * u * pa_x[i], 0.05f, 1.0f);
            pa_a_n[i] = un; pa_q_n[i] = qn; pa_h_n[i] = hn; pa_ef_n[i] = efn; pa_es_n[i] = esn; pa_x_n[i] = xn;

            if (!freeze_plast) {
                float post_exc = std::max(0.0f, un - cfg.post_plast_th);
                float wf_sum = 0.0f;
                for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                    size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                    uint32_t j = topo->h_pa_rec_src[e];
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
        }
        sa.swap(sa_n); pa_a.swap(pa_a_n); pa_q.swap(pa_q_n); pa_h.swap(pa_h_n);
        pa_ef.swap(pa_ef_n); pa_es.swap(pa_es_n); pa_x.swap(pa_x_n);
    }

    double ens_act(int p) const {
        double s = 0.0;
        for (uint32_t nid : topo->ens[p]) s += pa_a[nid];
        return topo->ens[p].empty() ? 0.0 : (s / topo->ens[p].size());
    }
    double mean_w(int src_p, int dst_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : topo->ens[dst_p]) {
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t off = static_cast<size_t>(k) * cfg.n_pa + i;
                if (topo->node_owner[topo->h_pa_rec_src[off]] == src_p) { s += rw[off]; cnt++; }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }
    void lesion_direct_edges(int src_p, int dst_p) {
        for (uint32_t i : topo->ens[dst_p]) {
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                size_t off = static_cast<size_t>(k) * cfg.n_pa + i;
                if (topo->node_owner[topo->h_pa_rec_src[off]] == src_p) rw[off] = 0.0f;
            }
        }
    }
    void set_cut_b_mask(bool cut_b) {
        std::fill(sil_mask.begin(), sil_mask.end(), 0);
        if (cut_b) {
            for (uint32_t i = 0; i < cfg.n_pa; ++i) if (topo->pa_b_proj_mask[i]) sil_mask[i] = 1;
            for (uint32_t nid : topo->ens[1]) sil_mask[nid] = 1;
        }
    }
    double probe_pair(int cue_p, int tgt_p, bool cut_b, bool enable_endo_probe, uint32_t t_end = 40) {
        zero_fast_slow();
        set_cut_b_mask(cut_b);
        save_fast_snapshot();
        std::vector<double> vp(t_end, 0.0), vnp(t_end, 0.0);
        for (uint32_t t = 0; t < t_end; ++t) {
            step((t < 12) ? cue_p : -1, (t < 12) ? 1.0f : 0.0f, Intervention::FREEZE_PLAST, enable_endo_probe);
            if (t >= 8) vp[t] = ens_act(tgt_p);
        }
        restore_fast_snapshot();
        for (uint32_t t = 0; t < t_end; ++t) {
            step(-1, 0.0f, Intervention::FREEZE_PLAST, enable_endo_probe);
            if (t >= 8) vnp[t] = ens_act(tgt_p);
        }
        set_cut_b_mask(false);
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 8; t < t_end; ++t) { mx_p = std::max(mx_p, vp[t]); mx_np = std::max(mx_np, vnp[t]); }
        return mx_p - mx_np;
    }
};

struct EndoMetrics {
    double one_hop = 0, trans = 0, early = 0, cutB = 0, lesAC = 0, nt = 0;
    double wAB = 0, wBC = 0, wAC = 0, wF = 0, idle_pa = 0;
    uint64_t idle_sw = 0;
    bool finite_ok = true;
};

template <typename EngT>
EndoMetrics eval_endo_arm(EngT& eng, const Topology& topo, uint32_t t_idle,
                          bool continuous_train, bool no_sens_gate,
                          Intervention idle_iv, bool idle_endo, bool probe_endo)
{
    const std::array<std::pair<int, int>, 6> premises = {{
        {0, 1}, {3, 5}, {6, 7}, {1, 2}, {4, 5}, {6, 8}
    }};
    eng.reset_from_topology(topo);

    for (int ep = 0; ep < 6; ++ep) {
        for (const auto& pr : premises) {
            for (uint32_t t = 0; t < 12; ++t) {
                if constexpr (std::is_same_v<EngT, CudaEngine>)
                    eng.step(pr.first, nullptr, 1.0f, Intervention::NONE, continuous_train, no_sens_gate);
                else
                    eng.step(pr.first, 1.0f, Intervention::NONE, continuous_train);
            }
            for (uint32_t t = 0; t < 4; ++t) {
                if constexpr (std::is_same_v<EngT, CudaEngine>)
                    eng.step(-1, nullptr, 0.0f, Intervention::NONE, continuous_train, no_sens_gate);
                else
                    eng.step(-1, 0.0f, Intervention::NONE, continuous_train);
            }
            for (uint32_t t = 0; t < 12; ++t) {
                if constexpr (std::is_same_v<EngT, CudaEngine>)
                    eng.step(pr.second, nullptr, 1.0f, Intervention::NONE, continuous_train, no_sens_gate);
                else
                    eng.step(pr.second, 1.0f, Intervention::NONE, continuous_train);
            }
            Intervention iti_iv = continuous_train ? Intervention::NONE : Intervention::ELAPSED_PASSIVE;
            for (uint32_t t = 0; t < 300; ++t) {
                if constexpr (std::is_same_v<EngT, CudaEngine>)
                    eng.step(-1, nullptr, 0.0f, iti_iv, continuous_train, no_sens_gate);
                else
                    eng.step(-1, 0.0f, iti_iv, continuous_train);
            }
        }
    }

    eng.sensory_writes = 0;
    double pa_sum = 0.0;
    uint32_t n_samp = 0;
    for (uint32_t t = 0; t < t_idle; ++t) {
        if constexpr (std::is_same_v<EngT, CudaEngine>)
            eng.step(-1, nullptr, 0.0f, idle_iv, idle_endo, no_sens_gate);
        else
            eng.step(-1, 0.0f, idle_iv, idle_endo);
        if (t % 20 == 0) {
            if constexpr (std::is_same_v<EngT, CudaEngine>) pa_sum += eng.mean_pa_a();
            else {
                double s = 0.0; for (float v : eng.pa_a) s += v;
                pa_sum += s / eng.cfg.n_pa;
            }
            n_samp++;
        }
    }

    EndoMetrics m;
    m.idle_sw = eng.sensory_writes;
    m.idle_pa = n_samp > 0 ? (pa_sum / n_samp) : 0.0;
    if constexpr (std::is_same_v<EngT, CudaEngine>) {
        m.finite_ok = eng.full_state_finite_audit();
        auto w = eng.download_rec_w();
        m.wAB = eng.mean_w(w, 0, 1); m.wBC = eng.mean_w(w, 1, 2); m.wAC = eng.mean_w(w, 0, 2);
        double wf = 0.0; for (int f : {3,4,5,6,7,8}) wf += eng.mean_w(w, 0, f);
        m.wF = wf / 6.0;
    } else {
        m.wAB = eng.mean_w(0, 1); m.wBC = eng.mean_w(1, 2); m.wAC = eng.mean_w(0, 2);
        double wf = 0.0; for (int f : {3,4,5,6,7,8}) wf += eng.mean_w(0, f);
        m.wF = wf / 6.0;
    }

    double f0_i = 0, f0_cb = 0, f0_e = 0;
    for (int f : {3,4,5,6,7,8}) {
        f0_i  += eng.probe_pair(0, f, false, probe_endo, 40);
        f0_cb += eng.probe_pair(0, f, true,  probe_endo, 40);
        f0_e  += eng.probe_pair(0, f, false, probe_endo, 15);
    }
    f0_i /= 6.0; f0_cb /= 6.0; f0_e /= 6.0;

    m.one_hop = eng.probe_pair(0, 1, false, probe_endo, 40) - f0_i;
    double ac_int = eng.probe_pair(0, 2, false, probe_endo, 40);
    m.trans = ac_int - f0_i;
    m.early = eng.probe_pair(0, 2, false, probe_endo, 15) - f0_e;
    double ac_cb = eng.probe_pair(0, 2, true, probe_endo, 40);
    m.cutB = ac_cb - f0_cb;
    double conv = 0.5 * (eng.probe_pair(3, 4, true, probe_endo, 40) + eng.probe_pair(4, 3, true, probe_endo, 40));
    double divv = 0.5 * (eng.probe_pair(7, 8, true, probe_endo, 40) + eng.probe_pair(8, 7, true, probe_endo, 40));
    double rev  = eng.probe_pair(2, 0, true, probe_endo, 40);
    m.nt = ac_cb - std::max({conv, divv, rev});

    eng.lesion_direct_edges(0, 2);
    m.lesAC = eng.probe_pair(0, 2, true, probe_endo, 40) - f0_cb;
    return m;
}

// ==================== UNIFIED G2 WORLD & RUNNER ====================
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
    const std::vector<float>* step(const Topology& topo, int port, Rng& wr) {
        if (port < 0 || port >= 3) return nullptr;
        uint32_t ph = phase[port]; phase[port] = (ph + 1) % 36;
        if (port == 2 && ph == 0) resample_tv(topo.cfg.n_sa, wr);
        if (ph < 10) {
            if (port == 0) return &topo.pat_masks[3];
            if (port == 1) return bc_phase ? &topo.pat_masks[1] : &topo.pat_masks[0];
            return &tv_x;
        }
        if (ph >= 14 && ph < 24) {
            if (port == 0) return &topo.pat_masks[4];
            if (port == 1) return bc_phase ? &topo.pat_masks[2] : &topo.pat_masks[1];
            return &tv_y;
        }
        return nullptr;
    }
};

enum class UnifiedPol { ENDO_PG, UNIFORM_RANDOM, ARGMAX_NOVELTY };

struct UnifiedMetrics {
    std::array<double, 4> p1_frac{}, p2_frac{};
    double one_hop = 0, trans = 0, early = 0, cutB = 0, lesAC = 0;
    double wAB = 0, wBC = 0, wAC = 0, wF = 0, rest_pa = 0;
    uint64_t rest_sw = 0;
    bool finite_ok = true;
};

UnifiedMetrics run_unified_arm(CudaEngine& eng, const PilotConfig& cfg, uint64_t seed,
                               UnifiedPol pol, Intervention rest_iv,
                               bool use_coh_gate, bool use_legacy_rest_gate)
{
    Topology topo;
    topo.build(cfg, seed);
    eng.reset_from_topology(topo);

    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 18.0f;
    pg_cfg.I_rest = 0.22f;
    pg_cfg.w_hab = 0.65f;
    pg_cfg.eta_hab = 0.012f;
    pg_cfg.dishab_gain = 3.00f;
    so06::PoolGState pg;
    Rng pg_rng(seed ^ 0xabcdef0123456789ULL);
    pg.init(pg_cfg, pg_rng, 4);

    Rng wr(seed ^ 0x9988776655443322ULL);
    SeparatedWorld world;
    world.init(cfg.n_sa, wr);

    // Warmup on Port 0
    for (int t = 0; t < 540; ++t) {
        const auto* m = world.step(topo, 0, wr);
        eng.step(-1, m, m ? 1.0f : 0.0f, Intervention::NONE, !use_legacy_rest_gate, false, use_coh_gate, use_legacy_rest_gate, false);
    }
    eng.zero_fast_slow();
    eng.sensory_writes = 0;
    eng.rest_sensory_writes = 0;

    const int T_P1 = 2500, T_P2 = 5000, T_TOTAL = T_P1 + T_P2;
    Rng ar(seed ^ 0x123456789abcdef0ULL);
    std::array<int, 4> c1{}, c2{};
    std::array<double, 3> ext_ef{0.4, 0.4, 0.4};
    int ext_port = 0;
    double rest_pa_sum = 0.0;
    int rest_cnt = 0;
    bool ok = true;

    for (int t = 0; t < T_TOTAL; ++t) {
        if (t == T_P1) world.bc_phase = true;
        int chosen = 3;
        if (pol == UnifiedPol::ENDO_PG) {
            chosen = pg.step(eng.last_mean_err, eng.last_sens_active, ar, true);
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
        const auto* m = is_rest ? nullptr : world.step(topo, chosen, wr);
        float mean_a_pre = 0.0f;
        Intervention iv = is_rest ? rest_iv : Intervention::NONE;
        bool en_endo = use_legacy_rest_gate ? is_rest : true;
        ok &= eng.step(-1, m, m ? 1.0f : 0.0f, iv, en_endo, false, use_coh_gate, use_legacy_rest_gate, is_rest, &mean_a_pre);

        if (pol == UnifiedPol::ARGMAX_NOVELTY && !is_rest && eng.last_sens_active) {
            double nu = std::clamp(eng.last_mean_err * pg_cfg.nu_scale, 0.0, 1.0);
            ext_ef[chosen] = 0.955 * ext_ef[chosen] + 0.045 * nu;
        }
        if (t < T_P1) c1[chosen]++; else c2[chosen]++;
        if (is_rest) { rest_pa_sum += static_cast<double>(mean_a_pre); rest_cnt++; }
    }
    ok &= eng.full_state_finite_audit();

    UnifiedMetrics res;
    res.finite_ok = ok;
    for (int p = 0; p < 4; ++p) {
        res.p1_frac[p] = static_cast<double>(c1[p]) / T_P1;
        res.p2_frac[p] = static_cast<double>(c2[p]) / T_P2;
    }
    res.rest_sw = eng.rest_sensory_writes;
    res.rest_pa = (rest_cnt > 0) ? (rest_pa_sum / rest_cnt) : 0.0;
    auto w = eng.download_rec_w();
    res.wAB = eng.mean_w(w, 0, 1); res.wBC = eng.mean_w(w, 1, 2); res.wAC = eng.mean_w(w, 0, 2);
    double wf = 0.0; for (int f : {5, 6, 7, 8}) wf += eng.mean_w(w, 0, f);
    res.wF = wf / 4.0;

    double f_int = 0, f_cb = 0, f_early = 0;
    for (int f : {5, 6, 7, 8}) {
        f_int   += eng.probe_pair(0, f, false, false, 40);
        f_cb    += eng.probe_pair(0, f, true,  false, 40);
        f_early += eng.probe_pair(0, f, false, false, 15);
    }
    f_int /= 4.0; f_cb /= 4.0; f_early /= 4.0;

    res.one_hop = eng.probe_pair(0, 1, false, false, 40) - f_int;
    res.trans   = eng.probe_pair(0, 2, false, false, 40) - f_int;
    res.early   = eng.probe_pair(0, 2, false, false, 15) - f_early;
    res.cutB    = eng.probe_pair(0, 2, true,  false, 40) - f_cb;
    eng.lesion_direct_edges(0, 2);
    res.lesAC   = eng.probe_pair(0, 2, true,  false, 40) - f_cb;
    return res;
}

} // namespace so06_pilot

int main(int argc, char** argv) {
    using namespace so06_pilot;
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    CUDA_CHECK(cudaFree(0));

    std::string mode = "endo";
    uint32_t n_pa = 16384;
    uint32_t t_idle = 2000;
    bool unseen_perm = false;
    std::string out_json = "";
    std::vector<uint64_t> seeds = {6001ULL, 6002ULL, 6003ULL, 6004ULL};
    PilotConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--N" && i + 1 < argc) n_pa = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--t-idle" && i + 1 < argc) t_idle = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--perm" && i + 1 < argc) unseen_perm = (std::string(argv[++i]) == "unseen");
        else if (a == "--nu-coh-th" && i + 1 < argc) cfg.nu_coh_th = std::stof(argv[++i]);
        else if (a == "--nu-scale" && i + 1 < argc) cfg.nu_loc_scale = std::stof(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--seeds" && i + 1 < argc) {
            seeds.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) seeds.push_back(std::stoull(tok));
        }
    }

    cfg.n_pa = n_pa;
    cfg.nonadj_perm = unseen_perm;
    if (n_pa == 4096) { cfg.w_pa = 64; cfg.h_pa = 64; cfg.n_sa = 2048; }
    else if (n_pa == 8192) { cfg.w_pa = 128; cfg.h_pa = 64; cfg.n_sa = 2048; }
    else if (n_pa == 16384) { cfg.w_pa = 128; cfg.h_pa = 128; cfg.n_sa = 4096; }
    else if (n_pa == 65536) { cfg.w_pa = 256; cfg.h_pa = 256; cfg.n_sa = 4096; }

    auto t0 = std::chrono::steady_clock::now();
    CudaEngine gpu;

    if (mode == "smoke") {
        Topology topo;
        topo.build(cfg, seeds[0]);
        gpu.reset_from_topology(topo);
        for (int t = 0; t < 20; ++t) gpu.step(0, nullptr, 1.0f, Intervention::NONE, true, false, false, false, false);
        for (int t = 0; t < 20; ++t) gpu.step(-1, nullptr, 0.0f, Intervention::NONE, true, false, true, false, true);
        bool fin = gpu.full_state_finite_audit();
        std::printf("SMOKE N=%u finite=%d\n", cfg.n_pa, fin ? 1 : 0);
        return fin ? 0 : 1;
    }

    if (mode == "endo") {
        struct EndoArmSpec {
            const char* name;
            uint32_t t_idle;
            bool cont_train;
            bool no_sens_gate;
            Intervention idle_iv;
            bool idle_endo;
            bool probe_endo;
        };
        std::vector<EndoArmSpec> arms = {
            {"NO_IDLE_LITERAL",        0,      false, false, Intervention::NONE,            false, false},
            {"NO_IDLE_FROZEN",         t_idle, false, false, Intervention::FREEZE_PLAST,    false, false},
            {"ELAPSED_PASSIVE",        t_idle, false, false, Intervention::ELAPSED_PASSIVE, false, false},
            {"SHAM_IDLE",              t_idle, false, false, Intervention::SHAM_IDLE,       true,  false},
            {"INTACT_LEGACY",          t_idle, false, false, Intervention::NONE,            true,  false},
            {"CONTINUOUS_ENDO",        t_idle, true,  false, Intervention::NONE,            true,  true},
            {"CONTINUOUS_ENDO_NOSENS", t_idle, true,  true,  Intervention::NONE,            true,  true}
        };

        std::ostringstream js;
        js << std::fixed << std::setprecision(5);
        js << "{\n  \"mode\": \"endo\", \"n_pa\": " << n_pa << ", \"perm\": \"" << (unseen_perm ? "unseen" : "default")
           << "\", \"t_idle\": " << t_idle << ",\n  \"arms\": [\n";

        bool all_finite = true;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& sp = arms[ai];
            double m1=0, mt=0, me=0, mcb=0, mles=0, mnt=0, mab=0, mbc=0, mac=0, mf=0, mpa=0;
            uint64_t msw = 0;
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(5);
            ps << "[";
            for (size_t si = 0; si < seeds.size(); ++si) {
                Topology topo;
                topo.build(cfg, seeds[si]);
                auto r = eval_endo_arm(gpu, topo, sp.t_idle, sp.cont_train, sp.no_sens_gate, sp.idle_iv, sp.idle_endo, sp.probe_endo);
                all_finite &= r.finite_ok;
                m1 += r.one_hop; mt += r.trans; me += r.early; mcb += r.cutB; mles += r.lesAC; mnt += r.nt;
                mab += r.wAB; mbc += r.wBC; mac += r.wAC; mf += r.wF; mpa += r.idle_pa; msw += r.idle_sw;
                if (si) ps << ", ";
                ps << "{\"seed\": " << seeds[si] << ", \"1hop\": " << r.one_hop << ", \"trans\": " << r.trans
                   << ", \"cutB\": " << r.cutB << ", \"lesAC\": " << r.lesAC << ", \"nt\": " << r.nt
                   << ", \"idle_pa\": " << r.idle_pa << ", \"idle_sw\": " << r.idle_sw
                   << ", \"finite_audit\": " << (r.finite_ok ? "true" : "false") << "}";
            }
            ps << "]";
            double n = static_cast<double>(seeds.size());
            std::printf("%-22s | 1hop=%.4f trans=%.4f cutB=%.4f lesAC=%.4f nt=%.4f wAC=%.4f idle_pa=%.4f sw=%llu\n",
                        sp.name, m1/n, mt/n, mcb/n, mles/n, mnt/n, mac/n, mpa/n, static_cast<unsigned long long>(msw));
            js << "    {\"arm\": \"" << sp.name << "\", \"1hop\": " << m1/n << ", \"trans\": " << mt/n
               << ", \"early\": " << me/n << ", \"cutB\": " << mcb/n << ", \"lesAC\": " << mles/n
               << ", \"nt\": " << mnt/n << ", \"wAB\": " << mab/n << ", \"wBC\": " << mbc/n
               << ", \"wAC\": " << mac/n << ", \"wF\": " << mf/n << ", \"idle_pa\": " << mpa/n
               << ", \"idle_sw\": " << msw << ", \"per_seed\": " << ps.str() << "}"
               << (ai + 1 < arms.size() ? ",\n" : "\n");
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        js << "  ],\n  \"finite_audit\": " << (all_finite ? "true" : "false") << ", \"elapsed_sec\": " << el << "\n}\n";
        if (!out_json.empty()) { std::ofstream f(out_json); f << js.str(); }
        return all_finite ? 0 : 1;
    }

    if (mode == "parity") {
        CpuEngine cpu;
        double max_diff_all = 0.0;
        std::ostringstream js;
        js << std::fixed << std::setprecision(6);
        js << "{\n  \"mode\": \"parity\", \"n_pa\": " << n_pa << ", \"t_idle\": " << t_idle << ",\n  \"pairs\": [\n";
        bool all_ok = true;
        for (size_t si = 0; si < seeds.size(); ++si) {
            Topology topo;
            topo.build(cfg, seeds[si]);
            for (int cont = 0; cont <= 0; ++cont) {
                const char* aname = cont ? "CONTINUOUS_ENDO" : "INTACT_LEGACY";
                auto rc = eval_endo_arm(cpu, topo, t_idle, cont != 0, false, Intervention::NONE, true, cont != 0);
                auto rg = eval_endo_arm(gpu, topo, t_idle, cont != 0, false, Intervention::NONE, true, cont != 0);
                double d_1h = std::abs(rc.one_hop - rg.one_hop);
                double d_tr = std::abs(rc.trans - rg.trans);
                double d_cb = std::abs(rc.cutB - rg.cutB);
                double d_la = std::abs(rc.lesAC - rg.lesAC);
                double d_nt = std::abs(rc.nt - rg.nt);
                double d_pa = std::abs(rc.idle_pa - rg.idle_pa);
                double mx = std::max({d_1h, d_tr, d_cb, d_la, d_nt, d_pa});
                max_diff_all = std::max(max_diff_all, mx);
                all_ok &= rg.finite_ok && (rc.idle_sw == rg.idle_sw);
                std::printf("PARITY seed=%llu %-16s | CPU cutB=%.4f GPU cutB=%.4f | max_diff=%.6f\n",
                            static_cast<unsigned long long>(seeds[si]), aname, rc.cutB, rg.cutB, mx);
                std::fflush(stdout);
                js << "    {\"seed\": " << seeds[si] << ", \"arm\": \"" << aname << "\", "
                   << "\"cpu_cutB\": " << rc.cutB << ", \"gpu_cutB\": " << rg.cutB << ", "
                   << "\"cpu_trans\": " << rc.trans << ", \"gpu_trans\": " << rg.trans << ", "
                   << "\"cpu_1hop\": " << rc.one_hop << ", \"gpu_1hop\": " << rg.one_hop << ", "
                   << "\"cpu_lesAC\": " << rc.lesAC << ", \"gpu_lesAC\": " << rg.lesAC << ", "
                   << "\"cpu_nt\": " << rc.nt << ", \"gpu_nt\": " << rg.nt << ", "
                   << "\"cpu_idle_pa\": " << rc.idle_pa << ", \"gpu_idle_pa\": " << rg.idle_pa << ", "
                   << "\"max_abs_diff\": " << mx << ", \"finite_audit\": " << (rg.finite_ok ? "true" : "false") << "}"
                   << (si + 1 < seeds.size() ? ",\n" : "\n");
            }
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        js << "  ],\n  \"max_abs_diff\": " << max_diff_all << ", \"finite_audit\": " << (all_ok ? "true" : "false")
           << ", \"elapsed_sec\": " << el << "\n}\n";
        if (!out_json.empty()) { std::ofstream f(out_json); f << js.str(); }
        std::printf("PARITY OVERALL max_abs_diff=%.6f -> %s\n", max_diff_all, (all_ok && max_diff_all < 1e-2) ? "PASS" : "CHECK");
        return (all_ok && max_diff_all < 1e-2) ? 0 : 1;
    }

    if (mode == "unified") {
        cfg.n_sa = 2048;
        cfg.tag_th = 0.025f;
        cfg.k_cons = 0.007f;
        cfg.e_slow_floor = 0.22f;
        cfg.eta_fast = 2.00f;
        cfg.eta_slow = 0.15f;
        cfg.loc_exc_gain = 1.15f;
        cfg.endo_rebound_gain = 0.19f;
        cfg.endo_noise_gain = 0.15f;
        cfg.h_deplete = 0.20f;
        cfg.sham_endo_scale = 7.50f;
        struct UArm {
            const char* name;
            UnifiedPol pol;
            Intervention rest_iv;
            bool use_coh;
            bool use_legacy_gate;
        };
        std::vector<UArm> arms = {
            {"UNGATED_LEGACY",       UnifiedPol::ENDO_PG,        Intervention::NONE,            false, true},
            {"COHERENCE_GATED_CONT", UnifiedPol::ENDO_PG,        Intervention::NONE,            true,  false},
            {"NO_IDLE_PASSIVE",      UnifiedPol::ENDO_PG,        Intervention::ELAPSED_PASSIVE, true,  false},
            {"SHAM_IDLE",            UnifiedPol::ENDO_PG,        Intervention::SHAM_IDLE,       true,  false},
            {"UNIFORM_RANDOM",       UnifiedPol::UNIFORM_RANDOM, Intervention::NONE,            true,  false},
            {"ARGMAX_NOVELTY",       UnifiedPol::ARGMAX_NOVELTY, Intervention::NONE,            true,  false}
        };

        std::ostringstream js;
        js << std::fixed << std::setprecision(5);
        js << "{\n  \"mode\": \"unified\", \"n_pa\": " << n_pa << ", \"nu_coh_th\": " << cfg.nu_coh_th
           << ", \"nu_scale\": " << cfg.nu_loc_scale << ",\n  \"arms\": [\n";
        bool all_finite = true;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& a = arms[ai];
            std::array<double, 4> mp1{}, mp2{};
            double m1=0, mt=0, me=0, mcb=0, mles=0, mab=0, mbc=0, mac=0, mf=0, mrpa=0;
            uint64_t msw = 0;
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(5);
            ps << "[";
            for (size_t si = 0; si < seeds.size(); ++si) {
                auto r = run_unified_arm(gpu, cfg, seeds[si], a.pol, a.rest_iv, a.use_coh, a.use_legacy_gate);
                all_finite &= r.finite_ok;
                for (int p = 0; p < 4; ++p) { mp1[p] += r.p1_frac[p]; mp2[p] += r.p2_frac[p]; }
                m1 += r.one_hop; mt += r.trans; me += r.early; mcb += r.cutB; mles += r.lesAC;
                mab += r.wAB; mbc += r.wBC; mac += r.wAC; mf += r.wF; mrpa += r.rest_pa; msw += r.rest_sw;
                if (si) ps << ", ";
                ps << "{\"seed\": " << seeds[si] << ", \"1hop\": " << r.one_hop << ", \"trans\": " << r.trans
                   << ", \"cutB\": " << r.cutB << ", \"lesAC\": " << r.lesAC << ", \"wF\": " << r.wF
                   << ", \"rest_pa\": " << r.rest_pa << ", \"rest_sw\": " << r.rest_sw
                   << ", \"finite_audit\": " << (r.finite_ok ? "true" : "false") << "}";
            }
            ps << "]";
            double n = static_cast<double>(seeds.size());
            std::printf("%-20s | P1=[%.2f,%.2f,%.2f,%.2f] P2=[%.2f,%.2f,%.2f,%.2f] | 1hop=%.4f trans=%.4f cutB=%.4f lesAC=%.4f wF=%.4f sw=%llu\n",
                        a.name, mp1[0]/n, mp1[1]/n, mp1[2]/n, mp1[3]/n,
                        mp2[0]/n, mp2[1]/n, mp2[2]/n, mp2[3]/n,
                        m1/n, mt/n, mcb/n, mles/n, mf/n, static_cast<unsigned long long>(msw));
            js << "    {\"arm\": \"" << a.name << "\", \"1hop\": " << m1/n << ", \"trans\": " << mt/n
               << ", \"early\": " << me/n << ", \"cutB\": " << mcb/n << ", \"lesAC\": " << mles/n
               << ", \"wAB\": " << mab/n << ", \"wBC\": " << mbc/n << ", \"wAC\": " << mac/n
               << ", \"wF\": " << mf/n << ", \"rest_pa\": " << mrpa/n << ", \"rest_sw\": " << msw
               << ", \"p1_frac\": [" << mp1[0]/n << "," << mp1[1]/n << "," << mp1[2]/n << "," << mp1[3]/n << "]"
               << ", \"p2_frac\": [" << mp2[0]/n << "," << mp2[1]/n << "," << mp2[2]/n << "," << mp2[3]/n << "]"
               << ", \"per_seed\": " << ps.str() << "}"
               << (ai + 1 < arms.size() ? ",\n" : "\n");
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        js << "  ],\n  \"finite_audit\": " << (all_finite ? "true" : "false") << ", \"elapsed_sec\": " << el << "\n}\n";
        if (!out_json.empty()) { std::ofstream f(out_json); f << js.str(); }
        return all_finite ? 0 : 1;
    }

    std::fprintf(stderr, "Unknown --mode %s\n", mode.c_str());
    return 2;
}
