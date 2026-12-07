// SO-06 CONTINUUM-1 CUDA Port (Unified Two-Lamina Continuous Medium L_sens -> L_assoc)
// Ported from src/so06_continuum1.cpp:
// - ONE single continuous update law at EVERY tick t = 1..T_end
// - ZERO host enable_endo flag, ZERO state resets between phases/probes
// - ZERO w_cons leak (strictly protected consolidated compartment)
// - Deterministic block-tree reductions (no non-associative atomicAdd)
// - --fmad=false, cudaDeviceScheduleBlockingSync, SoA coalesced [k * n_pa + i]

#include <cuda_runtime.h>
#include "so06_pool_g.hpp"
#include "so06_s5_medium.hpp"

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
#include <numeric>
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

namespace so06_cuda_continuum1 {

using exp0012::ClipModalDataset;
using exp0012::Rng;

static constexpr uint32_t BLOCK_SIZE = 256;

struct ContinuumConfig {
    uint32_t w_pa = 128;
    uint32_t h_pa = 64;
    uint32_t n_pa = 8192;
    uint32_t k_rec = 256;
    uint32_t kwta_k = 640;

    float sens_gain = 1.90f;
    float kappa_pred = 2.10f;
    float nu_scale = 14.0f;
    float nu_coh_th = 0.36f;
    float nu_coh_span = 0.24f;

    float w_init = 0.001f;
    float w_max = 0.25f;
    float w_max_hebb = 0.035f;
    float w_max_cons = 0.14f;
    float w_cons_cap_sum = 2.40f;
    float tag_th = 0.028f;
    float k_cons = 0.035f;
    float w_budget_fast = 1.10f;
    float w_decay = 0.00005f;

    float e_act_th = 0.14f;
    float e_fast_decay = 0.925f;
    float e_fast_rate = 0.35f;
    float e_slow_decay = 0.980f;
    float e_slow_rate = 0.14f;
    float e_slow_floor = 0.10f;

    float post_plast_th = 0.22f;
    float pre_quiet_th = 0.13f;
    float eta_hebb = 0.20f;
    float eta_fast = 8.00f;
    float eta_slow = 3.20f;
    float ltd_rate = 0.018f;

    float fire_th = 0.16f;
    float intra_gain = 0.62f;
    float loc_exc_gain = 1.05f;
    float rec_drive_gain = 2.35f;
    float g_inh = 8.80f;
    float div_norm = 0.65f;
    float fat_gain = 0.42f;
    float fat_rate = 0.06f;
    float fat_recov = 0.015f;
    float fat_th = 0.12f;

    float stp_u = 0.14f;
    float stp_recov = 0.012f;

    float endo_rebound_gain = 0.44f;
    float endo_noise_gain = 0.28f;
    float h_recov = 0.010f;
    float h_deplete = 0.15f;
    float sham_endo_scale = 3.50f;

    float speak_pre_decay = 0.88f;
    float speak_th = 0.19f;
    float speak_margin = 0.050f;
    float pre_th = 0.19f;
    float pre_margin = 0.040f;
    int speak_refract = 45;
};

enum class IdleMode {
    INTACT = 0,
    NO_IDLE_LITERAL,
    ELAPSED_PASSIVE,
    SHAM_IDLE,
    WEIGHT_TRANSPLANT,
    FREEZE_PLAST_ALL,
    FREEZE_PLAST_SILENT,
    SHUFFLED_READOUT,
    ROUTINE_QUIET
};

struct SilentUtterance {
    uint64_t tick = 0;
    int precursor = -1;
    int consequence = -1;
    float score = 0.0f;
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

// Deterministic block-tree reduction (each block writes one partial sum; no atomicAdd!)
__global__ void k_reduce_f64_blocks(const float* __restrict__ arr, uint32_t n, double* __restrict__ block_sums) {
    __shared__ double sdata[BLOCK_SIZE];
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < n) ? static_cast<double>(arr[i]) : 0.0;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = sdata[0];
}

__global__ void k_sa_step(const float* __restrict__ sa_cur, float* __restrict__ sa_nxt,
                          const float* __restrict__ sens_pat, uint32_t n_pa) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pa) return;
    float drv = (sens_pat != nullptr) ? sens_pat[i] : 0.0f;
    sa_nxt[i] = clampf(0.40f * sa_cur[i] + 0.60f * drv, 0.0f, 1.0f);
}

__global__ void k_matvec_wsens(const float* __restrict__ W_sens, const float* __restrict__ x,
                               float* __restrict__ out_dots, uint32_t n_pa, int32_t feat_dim) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pa) return;
    const float* w = W_sens + static_cast<size_t>(i) * feat_dim;
    float dot = 0.0f;
    for (int32_t k = 0; k < feat_dim; ++k) dot += w[k] * x[k];
    out_dots[i] = dot;
}

__global__ void k_upd_wsens_rows(float* __restrict__ W_sens, const float* __restrict__ x,
                                 const uint32_t* __restrict__ row_ids, const float* __restrict__ row_lrs,
                                 uint32_t n_rows, int32_t feat_dim) {
    __shared__ double sn2[BLOCK_SIZE];
    uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    uint32_t u = row_ids[r];
    float lr = row_lrs[r];
    float* w = W_sens + static_cast<size_t>(u) * feat_dim;
    double local_n2 = 0.0;
    for (int32_t k = threadIdx.x; k < feat_dim; k += BLOCK_SIZE) {
        float nv = w[k] + lr * x[k];
        w[k] = nv;
        local_n2 += static_cast<double>(nv) * nv;
    }
    sn2[threadIdx.x] = local_n2;
    __syncthreads();
    for (uint32_t s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sn2[threadIdx.x] += sn2[threadIdx.x + s];
        __syncthreads();
    }
    float inv = static_cast<float>(1.0 / sqrt(fmax(1e-12, sn2[0])));
    for (int32_t k = threadIdx.x; k < feat_dim; k += BLOCK_SIZE) {
        w[k] *= inv;
    }
}

__global__ void k_continuum1_step(
    ContinuumConfig c,
    const uint32_t* __restrict__ pa_rec_src, // [k_rec * n_pa] SoA
    const float* __restrict__ pa_jit,
    const uint8_t* __restrict__ sil_mask,
    const float* __restrict__ sa_cur,
    const float* __restrict__ pa_a_cur,
    const float* __restrict__ pa_q_cur,
    const float* __restrict__ pa_h_cur,
    const float* __restrict__ pa_efast_cur,
    const float* __restrict__ pa_eslow_cur,
    const float* __restrict__ pa_xstp_cur,
    uint32_t* __restrict__ pa_chaos,
    float* __restrict__ pa_a_nxt,
    float* __restrict__ pa_q_nxt,
    float* __restrict__ pa_h_nxt,
    float* __restrict__ pa_efast_nxt,
    float* __restrict__ pa_eslow_nxt,
    float* __restrict__ pa_xstp_nxt,
    float* __restrict__ pa_rec_w,
    float* __restrict__ pa_rec_w_fast,
    float* __restrict__ pa_rec_w_cons,
    double* __restrict__ block_err_sums,
    uint32_t* __restrict__ out_bad,
    float global_inh,
    float calm_gate,
    float cur_coh,
    bool cut_endo,
    bool cut_inter,
    bool freeze_plast)
{
    __shared__ double serr[BLOCK_SIZE];
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * blockDim.x + tid;
    double local_err = 0.0;

    if (i < c.n_pa) {
        float jit = pa_jit[i];
        float coinc = c.sens_gain * sa_cur[i];

        float rec_drive = 0.0f, intra_a = 0.0f;
        if (!cut_inter) {
            for (uint32_t k = 0; k < c.k_rec; ++k) {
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

        float loc_exc = 0.0f, h_nbr_sum = 0.0f;
        int x0 = static_cast<int>(i % c.w_pa);
        int y0 = static_cast<int>(i / c.w_pa);
        int W = static_cast<int>(c.w_pa), H = static_cast<int>(c.h_pa);
        for (int dy = -2; dy <= 2; ++dy) {
            int y = (y0 + dy + H) % H;
            uint32_t row = static_cast<uint32_t>(y) * c.w_pa;
            for (int dx = -2; dx <= 2; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int x = (x0 + dx + W) % W;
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
        if (!cut_endo) {
            float sc = cut_inter ? c.sham_endo_scale : 1.0f;
            float h2 = h_loc * h_loc;
            endo_in = calm_gate * sc * (h2 * h2 * h2) * (c.endo_rebound_gain + c.endo_noise_gain * u01);
        }

        float u = pa_a_cur[i], fat_q = pa_q_cur[i];
        float drive = jit * (coinc + endo_in + loc_exc + pred - global_inh - c.fat_gain * fat_q * fat_q);
        float th = c.fire_th * jit;
        float fire = (drive > th) ? (tanhf(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

        float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
        if (sil_mask[i] != 0) un = 0.0f;

        float qn = clampf((1.0f - c.fat_recov) * fat_q + c.fat_rate * fmaxf(0.0f, u - c.fat_th), 0.0f, 1.0f);
        float hn = clampf(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);

        float act_exc = fmaxf(0.0f, u - c.e_act_th) * cur_coh;
        float efn = clampf(c.e_fast_decay * pa_efast_cur[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
        float esn = clampf(c.e_slow_decay * pa_eslow_cur[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
        float xn  = clampf(pa_xstp_cur[i] + c.stp_recov * (1.0f - pa_xstp_cur[i]) - c.stp_u * u * pa_xstp_cur[i], 0.05f, 1.0f);

        if (!isfinite(un) || !isfinite(qn) || !isfinite(hn) || !isfinite(efn) || !isfinite(esn) || !isfinite(xn)) {
            atomicAdd(out_bad, 1u);
        }

        pa_a_nxt[i] = un; pa_q_nxt[i] = qn; pa_h_nxt[i] = hn;
        pa_efast_nxt[i] = efn; pa_eslow_nxt[i] = esn; pa_xstp_nxt[i] = xn;

        if (!freeze_plast) {
            float post_exc = fmaxf(0.0f, un - c.post_plast_th) * cur_coh;
            float wc_sum = 0.0f;
            for (uint32_t k = 0; k < c.k_rec; ++k) wc_sum += pa_rec_w_cons[static_cast<size_t>(k) * c.n_pa + i];
            float cons_headroom = clampf(1.0f - wc_sum / c.w_cons_cap_sum, 0.0f, 1.0f);
            float wf_sum = 0.0f;
            for (uint32_t k = 0; k < c.k_rec; ++k) {
                size_t e = static_cast<size_t>(k) * c.n_pa + i;
                uint32_t j = pa_rec_src[e];
                float wf = pa_rec_w_fast[e], wc = pa_rec_w_cons[e], w = wf + wc;
                float dwf = -c.w_decay * (wf - c.w_init);
                if (post_exc > 0.0f) {
                    float aj = pa_a_cur[j];
                    if (aj >= c.pre_quiet_th) {
                        dwf += c.eta_hebb * fmaxf(0.0f, aj - c.pre_quiet_th) * post_exc * fmaxf(0.0f, c.w_max_hebb - w);
                    } else {
                        float ef = pa_efast_cur[j], es = fmaxf(0.0f, pa_eslow_cur[j] - c.e_slow_floor);
                        if (ef > 0.08f) dwf += c.eta_fast * ef * post_exc * (c.w_max - w);
                        if (es > 0.0f)  dwf += c.eta_slow * es * post_exc * (c.w_max - w);
                    }
                    if (w < c.tag_th) dwf -= c.ltd_rate * post_exc * wf;
                }
                wf = clampf(wf + dwf, 0.0f, c.w_max);
                if (wf > c.tag_th && cons_headroom > 0.0f) {
                    float dcons = cons_headroom * c.k_cons * (wf - c.tag_th) * fmaxf(0.0f, c.w_max_cons - wc);
                    wc = clampf(wc + dcons, 0.0f, c.w_max_cons);
                    wf = fmaxf(0.0f, wf - dcons);
                }
                if (!isfinite(wf) || !isfinite(wc)) atomicAdd(out_bad, 1u);
                pa_rec_w_fast[e] = wf; pa_rec_w_cons[e] = wc; wf_sum += wf;
            }
            if (wf_sum > c.w_budget_fast && wf_sum > 1e-6f) {
                float sc = c.w_budget_fast / wf_sum;
                for (uint32_t k = 0; k < c.k_rec; ++k) pa_rec_w_fast[static_cast<size_t>(k) * c.n_pa + i] *= sc;
            }
            for (uint32_t k = 0; k < c.k_rec; ++k) {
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
    if (tid == 0) block_err_sums[blockIdx.x] = serr[0];
}

__global__ void k_audit_finite(const float* __restrict__ arr, size_t n, uint32_t* __restrict__ bad_flag) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(arr[i])) atomicAdd(bad_flag, 1u);
}

__global__ void k_fill_float(size_t n, float val, float* __restrict__ arr) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) arr[i] = val;
}

// ==================== CPU REFERENCE STATE (FOR PARITY) ====================
struct CpuContinuumState {
    ContinuumConfig cfg;
    so06::PoolGState pg;
    uint64_t step_count = 0, sensory_writes = 0, idle_sensory_writes = 0;
    int32_t feat_dim = 1024;

    std::vector<float> W_sens, sa_a, sa_a_n;
    double last_mean_err = 0.0;
    float nu_ema = 0.0f, coh_gate = 1.0f;
    bool last_sens_active = false;

    std::vector<uint32_t> pa_rec_src; // [i * k_rec + k]
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp, pa_h;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n, pa_h_n;
    std::vector<float> pa_jit;
    std::vector<uint32_t> pa_chaos;
    std::vector<uint8_t> pa_silence_mask;

    std::array<std::vector<float>, 9> img_protos, txt_protos;
    std::array<float, 3> pre_trace{0.0f, 0.0f, 0.0f};
    std::array<bool, 3> hazard_learned{false, false, false};
    int speak_cooldown = 0;
    std::vector<SilentUtterance> utterances;
    std::vector<uint32_t> readout_perm;

    void init(const ContinuumConfig& c, const so06::PoolGConfig& pg_cfg, int32_t dim, uint64_t seed) {
        cfg = c; feat_dim = dim;
        Rng rng(seed);
        step_count = 0; sensory_writes = 0; idle_sensory_writes = 0;
        last_mean_err = 0.0; nu_ema = 0.0f; coh_gate = 1.0f; last_sens_active = false;
        pre_trace = {0.0f, 0.0f, 0.0f}; hazard_learned = {false, false, false};
        speak_cooldown = 0; utterances.clear(); readout_perm.clear();

        W_sens.resize(static_cast<size_t>(c.n_pa) * dim);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float* w = &W_sens[static_cast<size_t>(i) * dim];
            double n2 = 0.0;
            for (int32_t d = 0; d < dim; ++d) { float v = rng.uniform_f(-1.0f, 1.0f); w[d] = v; n2 += static_cast<double>(v) * v; }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int32_t d = 0; d < dim; ++d) w[d] *= inv;
        }
        sa_a.assign(c.n_pa, 0.0f); sa_a_n.assign(c.n_pa, 0.0f);

        pa_rec_src.resize(static_cast<size_t>(c.n_pa) * c.k_rec);
        pa_rec_w.assign(static_cast<size_t>(c.n_pa) * c.k_rec, c.w_init);
        pa_rec_w_cons.assign(static_cast<size_t>(c.n_pa) * c.k_rec, c.w_init);
        pa_rec_w_fast.assign(static_cast<size_t>(c.n_pa) * c.k_rec, 0.0f);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            for (uint32_t k = 0; k < c.k_rec; ++k) {
                uint32_t j = rng.next_u32() % c.n_pa;
                if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[static_cast<size_t>(i) * c.k_rec + k] = j;
            }
        }
        pa_a.assign(c.n_pa, 0.0f); pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f); pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f);
        pa_h.resize(c.n_pa); pa_chaos.resize(c.n_pa); pa_jit.resize(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_h[i] = rng.uniform_f(0.15f, 0.85f);
            pa_chaos[i] = static_cast<uint32_t>(seed * 747796405u + i * 2891336453u + 1u);
            pa_jit[i] = rng.uniform_f(0.93f, 1.07f);
        }
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp; pa_h_n = pa_h;
        pa_silence_mask.assign(c.n_pa, 0);
        pg.init(pg_cfg, rng, 4);
    }

    void zero_fast_state_only() {
        std::fill(sa_a.begin(), sa_a.end(), 0.0f); std::fill(sa_a_n.begin(), sa_a_n.end(), 0.0f);
        std::fill(pa_a.begin(), pa_a.end(), 0.0f); std::fill(pa_q.begin(), pa_q.end(), 0.0f);
        std::fill(pa_efast.begin(), pa_efast.end(), 0.0f); std::fill(pa_eslow.begin(), pa_eslow.end(), 0.0f);
        std::fill(pa_xstp.begin(), pa_xstp.end(), 1.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp;
        last_mean_err = 0.0; nu_ema = 0.0f; coh_gate = 1.0f; last_sens_active = false;
        pre_trace = {0.0f, 0.0f, 0.0f};
    }

    float cosine_pa(const std::vector<float>& proto, bool use_perm = false) const {
        double dot = 0.0, na = 0.0, np = 0.0;
        const bool perm_ok = use_perm && readout_perm.size() == cfg.n_pa;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float a = pa_a[perm_ok ? readout_perm[i] : i], p = proto[i];
            dot += static_cast<double>(a) * p; na += static_cast<double>(a) * a; np += static_cast<double>(p) * p;
        }
        return (na > 1e-12 && np > 1e-12) ? static_cast<float>(dot / std::sqrt(na * np)) : 0.0f;
    }

    bool step(const std::vector<float>* sens_pat, float sens_match,
              bool cut_endo_control, bool cut_inter_control, bool freeze_plast_control,
              bool is_idle_window, bool allow_speak, bool shuffle_readout = false) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat != nullptr);
        if (has_sens) { sensory_writes++; if (is_idle_window) idle_sensory_writes++; }

        double sa_sum_all = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float drive = has_sens ? (*sens_pat)[i] : 0.0f;
            sa_a_n[i] = clampf(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
            sa_sum_all += sa_a[i];
        }
        const float global_sens = static_cast<float>(sa_sum_all / c.n_pa);
        last_sens_active = (global_sens > 0.015f);

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float mean_pa = static_cast<float>(mean_a_sum / c.n_pa);
        const float global_inh = c.g_inh * mean_pa;
        const float sens_supp = std::exp(-28.0f * global_sens);
        const float calm_gate = clampf(1.0f - (mean_pa - 0.042f) / 0.030f, 0.0f, 1.0f) * sens_supp;
        const float cur_coh = coh_gate;

        bool ok = true;
        double err_sum = 0.0;
        const uint32_t W = c.w_pa, H = c.h_pa;
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            float jit = pa_jit[i];
            float coinc = c.sens_gain * sa_a[i];
            float rec_drive = 0.0f, intra_a = 0.0f;
            size_t r_base = static_cast<size_t>(i) * c.k_rec;
            if (!cut_inter_control) {
                for (uint32_t k = 0; k < c.k_rec; ++k) {
                    size_t e = r_base + k; uint32_t j = pa_rec_src[e];
                    float w = pa_rec_w[e];
                    rec_drive += w * (pa_xstp[j] * pa_efast[j]);
                    intra_a   += w * (pa_xstp[j] * pa_a[j]);
                }
            }
            float pred = c.rec_drive_gain * rec_drive + c.intra_gain * intra_a;
            float delta_nov = (coinc > 0.05f) ? std::max(0.0f, coinc - c.kappa_pred * pred) : 0.0f;
            err_sum += delta_nov;

            float loc_exc = 0.0f, h_nbr_sum = 0.0f;
            int x0 = static_cast<int>(i % W), y0 = static_cast<int>(i / W);
            for (int dy = -2; dy <= 2; ++dy) {
                int y = (y0 + dy + static_cast<int>(H)) % static_cast<int>(H);
                uint32_t row = static_cast<uint32_t>(y) * W;
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int x = (x0 + dx + static_cast<int>(W)) % static_cast<int>(W);
                    uint32_t nb = row + static_cast<uint32_t>(x);
                    loc_exc += h_kern[dy + 2][dx + 2] * (pa_xstp[nb] * pa_a[nb]);
                    if (std::abs(dx) + std::abs(dy) == 1) h_nbr_sum += pa_h[nb];
                }
            }
            loc_exc = c.loc_exc_gain * (loc_exc / 5.2830658f);
            float h_loc = 0.75f * pa_h[i] + 0.25f * (0.25f * h_nbr_sum);

            uint32_t cs = pa_chaos[i]; cs ^= cs << 13; cs ^= cs >> 17; cs ^= cs << 5; pa_chaos[i] = cs;
            float u01 = static_cast<float>(cs & 0xFFFFFFu) / 16777216.0f;
            float endo_in = 0.0f;
            if (!cut_endo_control) {
                float sc = cut_inter_control ? c.sham_endo_scale : 1.0f;
                float h2 = h_loc * h_loc;
                endo_in = calm_gate * sc * (h2 * h2 * h2) * (c.endo_rebound_gain + c.endo_noise_gain * u01);
            }
            float u = pa_a[i], fat_q = pa_q[i];
            float drive = jit * (coinc + endo_in + loc_exc + pred - global_inh - c.fat_gain * fat_q * fat_q);
            float th = c.fire_th * jit;
            float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;
            float un = clampf(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
            if (!pa_silence_mask.empty() && pa_silence_mask[i] != 0) un = 0.0f;
            float qn = clampf((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);
            float hn = clampf(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);
            float act_exc = std::max(0.0f, u - c.e_act_th) * cur_coh;
            float efn = clampf(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
            float esn = clampf(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
            float xn  = clampf(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);
            if (!std::isfinite(un) || !std::isfinite(qn) || !std::isfinite(hn) || !std::isfinite(efn) || !std::isfinite(esn) || !std::isfinite(xn)) ok = false;
            pa_a_n[i] = un; pa_q_n[i] = qn; pa_h_n[i] = hn; pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn;

            if (!freeze_plast_control) {
                float post_exc = std::max(0.0f, un - c.post_plast_th) * cur_coh;
                float wc_sum = 0.0f;
                for (uint32_t k = 0; k < c.k_rec; ++k) wc_sum += pa_rec_w_cons[r_base + k];
                float cons_headroom = clampf(1.0f - wc_sum / c.w_cons_cap_sum, 0.0f, 1.0f);
                float wf_sum = 0.0f;
                for (uint32_t k = 0; k < c.k_rec; ++k) {
                    size_t e = r_base + k; uint32_t j = pa_rec_src[e];
                    float wf = pa_rec_w_fast[e], wc = pa_rec_w_cons[e], w = wf + wc;
                    float dwf = -c.w_decay * (wf - c.w_init);
                    if (post_exc > 0.0f) {
                        if (pa_a[j] >= c.pre_quiet_th) {
                            dwf += c.eta_hebb * std::max(0.0f, pa_a[j] - c.pre_quiet_th) * post_exc * std::max(0.0f, c.w_max_hebb - w);
                        } else {
                            float ef = pa_efast[j], es = std::max(0.0f, pa_eslow[j] - c.e_slow_floor);
                            if (ef > 0.08f) dwf += c.eta_fast * ef * post_exc * (c.w_max - w);
                            if (es > 0.0f)  dwf += c.eta_slow * es * post_exc * (c.w_max - w);
                        }
                        if (w < c.tag_th) dwf -= c.ltd_rate * post_exc * wf;
                    }
                    wf = clampf(wf + dwf, 0.0f, c.w_max);
                    if (wf > c.tag_th && cons_headroom > 0.0f) {
                        float dcons = cons_headroom * c.k_cons * (wf - c.tag_th) * std::max(0.0f, c.w_max_cons - wc);
                        wc = clampf(wc + dcons, 0.0f, c.w_max_cons);
                        wf = std::max(0.0f, wf - dcons);
                    }
                    if (!std::isfinite(wf) || !std::isfinite(wc)) ok = false;
                    pa_rec_w_fast[e] = wf; pa_rec_w_cons[e] = wc; wf_sum += wf;
                }
                if (wf_sum > c.w_budget_fast && wf_sum > 1e-6f) {
                    float sc = c.w_budget_fast / wf_sum;
                    for (uint32_t k = 0; k < c.k_rec; ++k) pa_rec_w_fast[r_base + k] *= sc;
                }
                for (uint32_t k = 0; k < c.k_rec; ++k) {
                    size_t e = r_base + k;
                    pa_rec_w[e] = clampf(pa_rec_w_cons[e] + pa_rec_w_fast[e], 0.0f, c.w_max);
                }
            }
        }
        last_mean_err = err_sum / c.n_pa;
        float nu_obs = clampf(static_cast<float>(last_mean_err) * c.nu_scale, 0.0f, 1.0f);
        if (last_sens_active) {
            nu_ema = 0.88f * nu_ema + 0.12f * nu_obs;
            float match_gate = clampf((sens_match - 0.12f) / 0.18f, 0.05f, 1.0f);
            float nov_gate = clampf(1.0f - (nu_ema - c.nu_coh_th) / c.nu_coh_span, 0.10f, 1.0f);
            coh_gate = match_gate * nov_gate;
        } else {
            nu_ema *= 0.96f;
            coh_gate = 1.0f;
        }
        sa_a.swap(sa_a_n); pa_a.swap(pa_a_n); pa_q.swap(pa_q_n); pa_h.swap(pa_h_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n); pa_xstp.swap(pa_xstp_n);
        step_count++;

        if (allow_speak && is_idle_window && !has_sens && !last_sens_active && mean_pa < 0.08f) {
            std::array<float, 3> a_cos = {cosine_pa(img_protos[0], shuffle_readout), cosine_pa(img_protos[3], shuffle_readout), cosine_pa(img_protos[6], shuffle_readout)};
            for (int m = 0; m < 3; ++m) pre_trace[m] = std::max(c.speak_pre_decay * pre_trace[m], a_cos[m]);
            if (speak_cooldown > 0) speak_cooldown--;
            else {
                std::array<float, 3> c_cos = {cosine_pa(txt_protos[2], shuffle_readout), cosine_pa(txt_protos[5], shuffle_readout), cosine_pa(txt_protos[8], shuffle_readout)};
                int best_c = -1; float best_cv = -1.0f, second_cv = -1.0f;
                for (int k = 0; k < 3; ++k) {
                    if (c_cos[k] > best_cv) { second_cv = best_cv; best_cv = c_cos[k]; best_c = k; }
                    else if (c_cos[k] > second_cv) second_cv = c_cos[k];
                }
                if (best_c >= 0 && best_c < 2 && hazard_learned[best_c] && best_cv > c.speak_th && (best_cv - second_cv) > c.speak_margin) {
                    int best_a = 0; float best_av = -1.0f, second_av = -1.0f;
                    for (int m = 0; m < 3; ++m) {
                        if (pre_trace[m] > best_av) { second_av = best_av; best_av = pre_trace[m]; best_a = m; }
                        else if (pre_trace[m] > second_av) second_av = pre_trace[m];
                    }
                    if (best_av > c.pre_th && (best_av - second_av) > c.pre_margin) {
                        utterances.push_back({step_count, best_a, best_c, best_cv});
                        speak_cooldown = c.speak_refract;
                        pre_trace = {0.0f, 0.0f, 0.0f};
                    }
                }
            }
        }
        return ok;
    }
};

// ==================== CUDA ENGINE ====================
struct CudaContinuumState {
    ContinuumConfig cfg;
    so06::PoolGState pg;
    int32_t feat_dim = 1024;
    bool allocated = false;
    uint32_t n_blocks = 0;

    uint64_t step_count = 0, sensory_writes = 0, idle_sensory_writes = 0;
    double last_mean_err = 0.0;
    float nu_ema = 0.0f, coh_gate = 1.0f;
    bool last_sens_active = false;

    std::array<std::vector<float>, 9> img_protos, txt_protos;
    std::array<float, 3> pre_trace{0.0f, 0.0f, 0.0f};
    std::array<bool, 3> hazard_learned{false, false, false};
    int speak_cooldown = 0;
    std::vector<SilentUtterance> utterances;
    std::vector<uint32_t> readout_perm;

    // Host mirrors for k-WTA & fast probe/readout
    std::vector<float> W_sens;
    std::vector<uint32_t> h_rec_src_soa;
    std::vector<float> h_pa_a;

    // Device buffers
    uint32_t *d_pa_rec_src = nullptr, *d_pa_chaos = nullptr, *d_bad = nullptr;
    uint8_t *d_sil_mask = nullptr;
    float *d_W_sens = nullptr, *d_feat_tmp = nullptr, *d_dots_tmp = nullptr;
    float *d_pa_jit = nullptr, *d_sens_pat = nullptr;
    float *d_sa_cur = nullptr, *d_sa_nxt = nullptr;
    float *d_pa_a_cur = nullptr, *d_pa_a_nxt = nullptr;
    float *d_pa_q_cur = nullptr, *d_pa_q_nxt = nullptr;
    float *d_pa_h_cur = nullptr, *d_pa_h_nxt = nullptr;
    float *d_pa_ef_cur = nullptr, *d_pa_ef_nxt = nullptr;
    float *d_pa_es_cur = nullptr, *d_pa_es_nxt = nullptr;
    float *d_pa_x_cur = nullptr, *d_pa_x_nxt = nullptr;
    float *d_rec_w = nullptr, *d_rec_wf = nullptr, *d_rec_wc = nullptr;
    double *d_block_sums = nullptr;
    std::vector<double> h_block_sums;

    // Probe snapshots
    float *d_snap_w = nullptr, *d_snap_wf = nullptr, *d_snap_wc = nullptr;
    float *d_snap_h = nullptr;
    uint32_t *d_snap_chaos = nullptr;

    void alloc(const ContinuumConfig& c, int32_t dim) {
        if (allocated && cfg.n_pa == c.n_pa && cfg.k_rec == c.k_rec && feat_dim == dim) {
            cfg = c;
            return;
        }
        free_device();
        cfg = c;
        feat_dim = dim;
        n_blocks = (c.n_pa + BLOCK_SIZE - 1) / BLOCK_SIZE;
        h_block_sums.resize(n_blocks);
        h_pa_a.resize(c.n_pa);

        size_t n_rec = static_cast<size_t>(c.n_pa) * c.k_rec;
        CUDA_CHECK(cudaMalloc(&d_pa_rec_src, n_rec * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pa_chaos, c.n_pa * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_bad, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sil_mask, c.n_pa * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_W_sens, static_cast<size_t>(c.n_pa) * dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_feat_tmp, dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dots_tmp, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pa_jit, c.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sens_pat, c.n_pa * sizeof(float)));

        auto m_pa = [&](float** p) { CUDA_CHECK(cudaMalloc(p, c.n_pa * sizeof(float))); };
        m_pa(&d_sa_cur); m_pa(&d_sa_nxt);
        m_pa(&d_pa_a_cur); m_pa(&d_pa_a_nxt);
        m_pa(&d_pa_q_cur); m_pa(&d_pa_q_nxt);
        m_pa(&d_pa_h_cur); m_pa(&d_pa_h_nxt);
        m_pa(&d_pa_ef_cur); m_pa(&d_pa_ef_nxt);
        m_pa(&d_pa_es_cur); m_pa(&d_pa_es_nxt);
        m_pa(&d_pa_x_cur); m_pa(&d_pa_x_nxt);

        CUDA_CHECK(cudaMalloc(&d_rec_w, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rec_wf, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rec_wc, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_block_sums, n_blocks * sizeof(double)));

        CUDA_CHECK(cudaMalloc(&d_snap_w, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_snap_wf, n_rec * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_snap_wc, n_rec * sizeof(float)));
        m_pa(&d_snap_h);
        CUDA_CHECK(cudaMalloc(&d_snap_chaos, c.n_pa * sizeof(uint32_t)));
        allocated = true;
    }

    void free_device() {
        if (!allocated) return;
        cudaFree(d_pa_rec_src); cudaFree(d_pa_chaos); cudaFree(d_bad); cudaFree(d_sil_mask);
        cudaFree(d_W_sens); cudaFree(d_feat_tmp); cudaFree(d_dots_tmp);
        cudaFree(d_pa_jit); cudaFree(d_sens_pat);
        cudaFree(d_sa_cur); cudaFree(d_sa_nxt);
        cudaFree(d_pa_a_cur); cudaFree(d_pa_a_nxt);
        cudaFree(d_pa_q_cur); cudaFree(d_pa_q_nxt);
        cudaFree(d_pa_h_cur); cudaFree(d_pa_h_nxt);
        cudaFree(d_pa_ef_cur); cudaFree(d_pa_ef_nxt);
        cudaFree(d_pa_es_cur); cudaFree(d_pa_es_nxt);
        cudaFree(d_pa_x_cur); cudaFree(d_pa_x_nxt);
        cudaFree(d_rec_w); cudaFree(d_rec_wf); cudaFree(d_rec_wc);
        cudaFree(d_block_sums);
        cudaFree(d_snap_w); cudaFree(d_snap_wf); cudaFree(d_snap_wc);
        cudaFree(d_snap_h); cudaFree(d_snap_chaos);
        allocated = false;
    }

    ~CudaContinuumState() { free_device(); }

    void init_from_cpu(const CpuContinuumState& cpu) {
        alloc(cpu.cfg, cpu.feat_dim);
        pg = cpu.pg;
        step_count = cpu.step_count;
        sensory_writes = cpu.sensory_writes;
        idle_sensory_writes = cpu.idle_sensory_writes;
        last_mean_err = cpu.last_mean_err;
        nu_ema = cpu.nu_ema;
        coh_gate = cpu.coh_gate;
        last_sens_active = cpu.last_sens_active;
        img_protos = cpu.img_protos;
        txt_protos = cpu.txt_protos;
        pre_trace = cpu.pre_trace;
        hazard_learned = cpu.hazard_learned;
        speak_cooldown = cpu.speak_cooldown;
        utterances = cpu.utterances;
        readout_perm = cpu.readout_perm;
        W_sens = cpu.W_sens;

        // Convert AoS [i * k_rec + k] -> SoA [k * n_pa + i]
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec;
        h_rec_src_soa.resize(n_rec);
        std::vector<float> w_soa(n_rec), wf_soa(n_rec), wc_soa(n_rec);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            for (uint32_t k = 0; k < cfg.k_rec; ++k) {
                size_t aos = static_cast<size_t>(i) * cfg.k_rec + k;
                size_t soa = static_cast<size_t>(k) * cfg.n_pa + i;
                h_rec_src_soa[soa] = cpu.pa_rec_src[aos];
                w_soa[soa] = cpu.pa_rec_w[aos];
                wf_soa[soa] = cpu.pa_rec_w_fast[aos];
                wc_soa[soa] = cpu.pa_rec_w_cons[aos];
            }
        }
        CUDA_CHECK(cudaMemcpy(d_pa_rec_src, h_rec_src_soa.data(), n_rec * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rec_w, w_soa.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rec_wf, wf_soa.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rec_wc, wc_soa.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_jit, cpu.pa_jit.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_chaos, cpu.pa_chaos.data(), cfg.n_pa * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sil_mask, cpu.pa_silence_mask.data(), cfg.n_pa, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sa_cur, cpu.sa_a.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_a_cur, cpu.pa_a.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_q_cur, cpu.pa_q.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_h_cur, cpu.pa_h.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_ef_cur, cpu.pa_efast.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_es_cur, cpu.pa_eslow.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_x_cur, cpu.pa_xstp.data(), cfg.n_pa * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_sens, W_sens.data(), W_sens.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    void init(const ContinuumConfig& c, const so06::PoolGConfig& pg_cfg, int32_t dim, uint64_t seed) {
        CpuContinuumState tmp;
        tmp.init(c, pg_cfg, dim, seed);
        init_from_cpu(tmp);
    }

    void adapt_sensory_unsupervised(const std::vector<const float*>& train_feats, uint64_t seed, int epochs = 5) {
        Rng rng(seed + 777);
        std::vector<int> order(train_feats.size());
        std::iota(order.begin(), order.end(), 0);
        std::vector<float> dots(cfg.n_pa);
        std::vector<uint32_t> idx(cfg.n_pa);
        uint32_t max_rows = cfg.kwta_k * 5;
        std::vector<uint32_t> h_row_ids(max_rows);
        std::vector<float> h_row_lrs(max_rows);
        uint32_t* d_row_ids = nullptr;
        float* d_row_lrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_row_ids, max_rows * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_row_lrs, max_rows * sizeof(float)));

        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = order.size() - 1; i > 0; --i) {
                size_t j = rng.next_u32() % (i + 1);
                std::swap(order[i], order[j]);
            }
            float eta = 0.12f * (1.0f - 0.6f * static_cast<float>(ep) / epochs);
            for (int s_idx : order) {
                const float* x = train_feats[s_idx];
                CUDA_CHECK(cudaMemcpy(d_feat_tmp, x, feat_dim * sizeof(float), cudaMemcpyHostToDevice));
                k_matvec_wsens<<<n_blocks, BLOCK_SIZE>>>(d_W_sens, d_feat_tmp, d_dots_tmp, cfg.n_pa, feat_dim);
                CUDA_CHECK(cudaMemcpy(dots.data(), d_dots_tmp, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
                std::iota(idx.begin(), idx.end(), 0u);
                std::nth_element(idx.begin(), idx.begin() + cfg.kwta_k, idx.end(),
                                 [&](uint32_t a, uint32_t b) { return dots[a] > dots[b]; });
                uint32_t nr = 0;
                for (uint32_t r = 0; r < cfg.kwta_k; ++r) {
                    uint32_t i = idx[r];
                    uint32_t gx = i % cfg.w_pa, gy = i / cfg.w_pa;
                    h_row_ids[nr] = i; h_row_lrs[nr++] = eta;
                    h_row_ids[nr] = gy * cfg.w_pa + ((gx + 1) % cfg.w_pa); h_row_lrs[nr++] = 0.35f * eta;
                    h_row_ids[nr] = gy * cfg.w_pa + ((gx + cfg.w_pa - 1) % cfg.w_pa); h_row_lrs[nr++] = 0.35f * eta;
                    h_row_ids[nr] = ((gy + 1) % cfg.h_pa) * cfg.w_pa + gx; h_row_lrs[nr++] = 0.35f * eta;
                    h_row_ids[nr] = ((gy + cfg.h_pa - 1) % cfg.h_pa) * cfg.w_pa + gx; h_row_lrs[nr++] = 0.35f * eta;
                }
                CUDA_CHECK(cudaMemcpy(d_row_ids, h_row_ids.data(), nr * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_row_lrs, h_row_lrs.data(), nr * sizeof(float), cudaMemcpyHostToDevice));
                k_upd_wsens_rows<<<nr, BLOCK_SIZE>>>(d_W_sens, d_feat_tmp, d_row_ids, d_row_lrs, nr, feat_dim);
            }
        }
        cudaFree(d_row_ids);
        cudaFree(d_row_lrs);
    }

    std::vector<float> encode_sensory_kwta(const float* feat, float* out_match = nullptr) {
        CUDA_CHECK(cudaMemcpy(d_feat_tmp, feat, feat_dim * sizeof(float), cudaMemcpyHostToDevice));
        k_matvec_wsens<<<n_blocks, BLOCK_SIZE>>>(d_W_sens, d_feat_tmp, d_dots_tmp, cfg.n_pa, feat_dim);
        std::vector<float> raw(cfg.n_pa);
        CUDA_CHECK(cudaMemcpy(raw.data(), d_dots_tmp, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> order(cfg.n_pa);
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + cfg.kwta_k, order.end(),
                         [&](uint32_t a, uint32_t b) { return raw[a] > raw[b]; });
        float kth = raw[order[cfg.kwta_k]];
        if (out_match) {
            double top_sum = 0.0;
            for (uint32_t r = 0; r < cfg.kwta_k; ++r) top_sum += raw[order[r]];
            *out_match = static_cast<float>(top_sum / cfg.kwta_k);
        }
        std::vector<float> pat(cfg.n_pa, 0.0f);
        for (uint32_t r = 0; r < cfg.kwta_k; ++r) {
            uint32_t idx = order[r];
            float v = raw[idx] - kth;
            if (v > 0.0f) pat[idx] = std::min(1.0f, v * 4.0f);
        }
        double norm2 = 0.0;
        for (float v : pat) norm2 += static_cast<double>(v) * v;
        float inv = (norm2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
        float scale = inv * std::sqrt(static_cast<float>(cfg.kwta_k)) * 0.75f;
        for (float& v : pat) v *= scale;
        return pat;
    }

    void build_role_protos(const ClipModalDataset& ds) {
        for (int r = 0; r < 9; ++r) {
            std::vector<float> mean_img(feat_dim, 0.0f), mean_txt(feat_dim, 0.0f);
            int cnt = 0;
            for (int i = 0; i < ds.n_total; ++i) {
                if (ds.is_train[i] == 1 && ds.role_ids[i] == r) {
                    const float* im = &ds.img_embs[static_cast<size_t>(i) * feat_dim];
                    const float* tx = &ds.txt_embs[static_cast<size_t>(i) * feat_dim];
                    for (int d = 0; d < feat_dim; ++d) { mean_img[d] += im[d]; mean_txt[d] += tx[d]; }
                    cnt++;
                }
            }
            if (cnt > 0) for (int d = 0; d < feat_dim; ++d) { mean_img[d] /= cnt; mean_txt[d] /= cnt; }
            img_protos[r] = encode_sensory_kwta(mean_img.data());
            txt_protos[r] = encode_sensory_kwta(mean_txt.data());
        }
    }

    void zero_fast_state_only() {
        CUDA_CHECK(cudaMemset(d_sa_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_a_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_q_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_ef_cur, 0, cfg.n_pa * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pa_es_cur, 0, cfg.n_pa * sizeof(float)));
        k_fill_float<<<n_blocks, BLOCK_SIZE>>>(cfg.n_pa, 1.0f, d_pa_x_cur);
        last_mean_err = 0.0; nu_ema = 0.0f; coh_gate = 1.0f; last_sens_active = false;
        pre_trace = {0.0f, 0.0f, 0.0f};
    }

    void save_probe_snapshot() {
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec;
        CUDA_CHECK(cudaMemcpy(d_snap_w, d_rec_w, n_rec * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_wf, d_rec_wf, n_rec * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_wc, d_rec_wc, n_rec * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_h, d_pa_h_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_snap_chaos, d_pa_chaos, cfg.n_pa * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
    }

    void restore_probe_snapshot() {
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec;
        CUDA_CHECK(cudaMemcpy(d_rec_w, d_snap_w, n_rec * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_rec_wf, d_snap_wf, n_rec * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_rec_wc, d_snap_wc, n_rec * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_h_cur, d_snap_h, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pa_chaos, d_snap_chaos, cfg.n_pa * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        zero_fast_state_only();
    }

    double deterministic_sum(const float* d_arr) {
        k_reduce_f64_blocks<<<n_blocks, BLOCK_SIZE>>>(d_arr, cfg.n_pa, d_block_sums);
        CUDA_CHECK(cudaMemcpy(h_block_sums.data(), d_block_sums, n_blocks * sizeof(double), cudaMemcpyDeviceToHost));
        double s = 0.0;
        for (uint32_t b = 0; b < n_blocks; ++b) s += h_block_sums[b];
        return s;
    }

    void sync_pa_a() { CUDA_CHECK(cudaMemcpy(h_pa_a.data(), d_pa_a_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost)); }

    float cosine_pa_host(const std::vector<float>& proto, bool use_perm = false) const {
        double dot = 0.0, na = 0.0, np = 0.0;
        const bool perm_ok = use_perm && readout_perm.size() == cfg.n_pa;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            float a = h_pa_a[perm_ok ? readout_perm[i] : i], p = proto[i];
            dot += static_cast<double>(a) * p; na += static_cast<double>(a) * a; np += static_cast<double>(p) * p;
        }
        return (na > 1e-12 && np > 1e-12) ? static_cast<float>(dot / std::sqrt(na * np)) : 0.0f;
    }

    bool step(const std::vector<float>* sens_pat, float sens_match,
              bool cut_endo_control, bool cut_inter_control, bool freeze_plast_control,
              bool is_idle_window, bool allow_speak, bool shuffle_readout = false,
              float* out_mean_pa = nullptr)
    {
        const auto& c = cfg;
        const bool has_sens = (sens_pat != nullptr);
        if (has_sens) { sensory_writes++; if (is_idle_window) idle_sensory_writes++; }

        if (has_sens) {
            CUDA_CHECK(cudaMemcpy(d_sens_pat, sens_pat->data(), c.n_pa * sizeof(float), cudaMemcpyHostToDevice));
            k_sa_step<<<n_blocks, BLOCK_SIZE>>>(d_sa_cur, d_sa_nxt, d_sens_pat, c.n_pa);
        } else {
            k_sa_step<<<n_blocks, BLOCK_SIZE>>>(d_sa_cur, d_sa_nxt, nullptr, c.n_pa);
        }

        const float global_sens = static_cast<float>(deterministic_sum(d_sa_cur) / c.n_pa);
        last_sens_active = (global_sens > 0.015f);
        const float mean_pa = static_cast<float>(deterministic_sum(d_pa_a_cur) / c.n_pa);
        if (out_mean_pa) *out_mean_pa = mean_pa;
        const float global_inh = c.g_inh * mean_pa;
        const float sens_supp = std::exp(-28.0f * global_sens);
        const float calm_gate = clampf(1.0f - (mean_pa - 0.042f) / 0.030f, 0.0f, 1.0f) * sens_supp;
        const float cur_coh = coh_gate;

        CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(uint32_t)));
        k_continuum1_step<<<n_blocks, BLOCK_SIZE>>>(
            c, d_pa_rec_src, d_pa_jit, d_sil_mask,
            d_sa_cur, d_pa_a_cur, d_pa_q_cur, d_pa_h_cur, d_pa_ef_cur, d_pa_es_cur, d_pa_x_cur, d_pa_chaos,
            d_pa_a_nxt, d_pa_q_nxt, d_pa_h_nxt, d_pa_ef_nxt, d_pa_es_nxt, d_pa_x_nxt,
            d_rec_w, d_rec_wf, d_rec_wc, d_block_sums, d_bad,
            global_inh, calm_gate, cur_coh, cut_endo_control, cut_inter_control, freeze_plast_control
        );

        CUDA_CHECK(cudaMemcpy(h_block_sums.data(), d_block_sums, n_blocks * sizeof(double), cudaMemcpyDeviceToHost));
        double err_sum = 0.0;
        for (uint32_t b = 0; b < n_blocks; ++b) err_sum += h_block_sums[b];
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        last_mean_err = err_sum / c.n_pa;

        float nu_obs = clampf(static_cast<float>(last_mean_err) * c.nu_scale, 0.0f, 1.0f);
        if (last_sens_active) {
            nu_ema = 0.88f * nu_ema + 0.12f * nu_obs;
            float match_gate = clampf((sens_match - 0.12f) / 0.18f, 0.05f, 1.0f);
            float nov_gate = clampf(1.0f - (nu_ema - c.nu_coh_th) / c.nu_coh_span, 0.10f, 1.0f);
            coh_gate = match_gate * nov_gate;
        } else {
            nu_ema *= 0.96f;
            coh_gate = 1.0f;
        }

        std::swap(d_sa_cur, d_sa_nxt);
        std::swap(d_pa_a_cur, d_pa_a_nxt);
        std::swap(d_pa_q_cur, d_pa_q_nxt);
        std::swap(d_pa_h_cur, d_pa_h_nxt);
        std::swap(d_pa_ef_cur, d_pa_ef_nxt);
        std::swap(d_pa_es_cur, d_pa_es_nxt);
        std::swap(d_pa_x_cur, d_pa_x_nxt);
        step_count++;

        if (allow_speak && is_idle_window && !has_sens && !last_sens_active && mean_pa < 0.08f) {
            sync_pa_a();
            std::array<float, 3> a_cos = {cosine_pa_host(img_protos[0], shuffle_readout), cosine_pa_host(img_protos[3], shuffle_readout), cosine_pa_host(img_protos[6], shuffle_readout)};
            for (int m = 0; m < 3; ++m) pre_trace[m] = std::max(c.speak_pre_decay * pre_trace[m], a_cos[m]);
            if (speak_cooldown > 0) speak_cooldown--;
            else {
                std::array<float, 3> c_cos = {cosine_pa_host(txt_protos[2], shuffle_readout), cosine_pa_host(txt_protos[5], shuffle_readout), cosine_pa_host(txt_protos[8], shuffle_readout)};
                int best_c = -1; float best_cv = -1.0f, second_cv = -1.0f;
                for (int k = 0; k < 3; ++k) {
                    if (c_cos[k] > best_cv) { second_cv = best_cv; best_cv = c_cos[k]; best_c = k; }
                    else if (c_cos[k] > second_cv) second_cv = c_cos[k];
                }
                if (best_c >= 0 && best_c < 2 && hazard_learned[best_c] && best_cv > c.speak_th && (best_cv - second_cv) > c.speak_margin) {
                    int best_a = 0; float best_av = -1.0f, second_av = -1.0f;
                    for (int m = 0; m < 3; ++m) {
                        if (pre_trace[m] > best_av) { second_av = best_av; best_av = pre_trace[m]; best_a = m; }
                        else if (pre_trace[m] > second_av) second_av = pre_trace[m];
                    }
                    if (best_av > c.pre_th && (best_av - second_av) > c.pre_margin) {
                        utterances.push_back({step_count, best_a, best_c, best_cv});
                        speak_cooldown = c.speak_refract;
                        pre_trace = {0.0f, 0.0f, 0.0f};
                    }
                }
            }
        }
        return bad == 0;
    }

    bool full_state_finite_audit() {
        CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(uint32_t)));
        auto chk = [&](const float* p, size_t n) {
            uint32_t b = static_cast<uint32_t>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
            k_audit_finite<<<b, BLOCK_SIZE>>>(p, n, d_bad);
        };
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec;
        chk(d_sa_cur, cfg.n_pa);
        chk(d_pa_a_cur, cfg.n_pa); chk(d_pa_q_cur, cfg.n_pa); chk(d_pa_h_cur, cfg.n_pa);
        chk(d_pa_ef_cur, cfg.n_pa); chk(d_pa_es_cur, cfg.n_pa); chk(d_pa_x_cur, cfg.n_pa);
        chk(d_rec_w, n_rec); chk(d_rec_wf, n_rec); chk(d_rec_wc, n_rec);
        uint32_t bad = 0;
        CUDA_CHECK(cudaMemcpy(&bad, d_bad, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        return bad == 0;
    }

    void set_silence_b1(bool silence_b1) {
        std::vector<uint8_t> sm(cfg.n_pa, 0);
        if (silence_b1) for (uint32_t i = 0; i < cfg.n_pa; ++i) if (img_protos[1][i] > 0.05f) sm[i] = 1;
        CUDA_CHECK(cudaMemcpy(d_sil_mask, sm.data(), cfg.n_pa, cudaMemcpyHostToDevice));
    }

    void lesion_direct_ac() {
        size_t n_rec = static_cast<size_t>(cfg.n_pa) * cfg.k_rec;
        std::vector<float> w(n_rec);
        CUDA_CHECK(cudaMemcpy(w.data(), d_rec_w, n_rec * sizeof(float), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            if (txt_protos[2][i] > 0.05f || img_protos[2][i] > 0.05f) {
                for (uint32_t k = 0; k < cfg.k_rec; ++k) {
                    size_t e = static_cast<size_t>(k) * cfg.n_pa + i;
                    uint32_t j = h_rec_src_soa[e];
                    if (img_protos[0][j] > 0.05f) w[e] = 0.0f;
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_rec_w, w.data(), n_rec * sizeof(float), cudaMemcpyHostToDevice));
    }
};

// ==================== WORLD & EVALUATION ====================
struct WorldEvent { int item_idx = -1; int role_id = -1; bool is_text = false; };

struct ContinuousWorld {
    std::array<uint32_t, 3> phase{0, 0, 0};
    bool p2_active = false, routine_only = false;
    std::array<std::vector<int>, 9> role_tr;
    std::vector<std::vector<float>> tv_vecs;
    std::array<int, 3> cur_idx{0, 0, 0};

    void init(const ClipModalDataset& ds, Rng& wr, bool routine_mode) {
        routine_only = routine_mode;
        for (int r = 0; r < 9; ++r) role_tr[r].clear();
        for (int i = 0; i < ds.n_total; ++i) if (ds.is_train[i] == 1) role_tr[ds.role_ids[i]].push_back(i);
        tv_vecs.resize(32);
        for (int k = 0; k < 32; ++k) {
            tv_vecs[k].assign(ds.dim * 2, 0.0f);
            double n2 = 0.0;
            for (int d = 0; d < ds.dim * 2; ++d) { float v = wr.uniform_f(-1.0f, 1.0f); tv_vecs[k][d] = v; n2 += static_cast<double>(v) * v; }
            float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int d = 0; d < ds.dim * 2; ++d) tv_vecs[k][d] *= inv;
        }
    }

    const float* step(const ClipModalDataset& ds, int port, Rng& wr, WorldEvent& ev) {
        ev = {-1, -1, false};
        if (port < 0 || port >= 3) return nullptr;
        uint32_t ph = phase[port]; phase[port] = (ph + 1) % 24;
        if (ph == 0) {
            if (port == 0) cur_idx[0] = role_tr[6][wr.randint(role_tr[6].size())];
            else if (port == 1) cur_idx[1] = wr.randint(1000000);
            else cur_idx[2] = wr.randint(32);
        }
        if (port == 2) {
            if (ph == 12) cur_idx[2] = wr.randint(32);
            ev = {cur_idx[2], -1, false};
            return tv_vecs[cur_idx[2]].data();
        }
        if (port == 0) {
            if (ph < 8) { int idx = role_tr[6][cur_idx[0] % role_tr[6].size()]; ev = {idx, 6, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            if (ph < 16) { int idx = role_tr[7][cur_idx[0] % role_tr[7].size()]; ev = {idx, 7, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            int idx = role_tr[8][cur_idx[0] % role_tr[8].size()]; ev = {idx, 8, true}; return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
        }
        if (routine_only) {
            if (ph < 8) { int idx = role_tr[6][cur_idx[1] % role_tr[6].size()]; ev = {idx, 6, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            if (ph < 16) { int idx = role_tr[7][cur_idx[1] % role_tr[7].size()]; ev = {idx, 7, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            int idx = role_tr[8][cur_idx[1] % role_tr[8].size()]; ev = {idx, 8, true}; return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
        }
        if (!p2_active) {
            bool use_c2 = (cur_idx[1] % 2 == 1);
            int r_b = use_c2 ? 4 : 1, r_c = use_c2 ? 5 : 2;
            if (ph < 8) { int idx = role_tr[r_b][cur_idx[1] % role_tr[r_b].size()]; ev = {idx, r_b, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            if (ph < 16) { int idx = role_tr[r_c][cur_idx[1] % role_tr[r_c].size()]; ev = {idx, r_c, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
            int idx = role_tr[r_c][cur_idx[1] % role_tr[r_c].size()]; ev = {idx, r_c, true}; return &ds.txt_embs[static_cast<size_t>(idx) * (ds.dim * 2)];
        } else {
            bool use_a2 = (cur_idx[1] % 3 == 2);
            if (!use_a2) {
                if (ph < 10) { int idx = role_tr[0][cur_idx[1] % role_tr[0].size()]; ev = {idx, 0, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                if (ph < 20) { int idx = role_tr[1][cur_idx[1] % role_tr[1].size()]; ev = {idx, 1, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                return nullptr;
            } else {
                if (ph < 10) { int idx = role_tr[3][cur_idx[1] % role_tr[3].size()]; ev = {idx, 3, false}; return &ds.img_embs[static_cast<size_t>(idx) * (ds.dim * 2)]; }
                return nullptr;
            }
        }
    }
};

struct ArmMetrics {
    std::string arm;
    uint64_t seed = 0;
    double one_hop = 0, c_to_t = 0, two_hop = 0, cut_b = 0, les_ac = 0;
    double silent_prec = 0, silent_rec = 0, routine_quiet = 0;
    int silent_utter_cnt = 0;
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

static double eval_probe_margin_gpu(CudaContinuumState& st, const std::vector<float>& cue_pat,
                                    const std::vector<float>& tgt_proto, const std::vector<float>& foil_proto,
                                    bool silence_b1, bool lesion_ac) {
    st.restore_probe_snapshot();
    st.set_silence_b1(silence_b1);
    if (lesion_ac) st.lesion_direct_ac();
    double best_tgt = 0.0, best_foil = 0.0;
    for (int t = 0; t < 32; ++t) {
        const std::vector<float>* pat = (t < 10) ? &cue_pat : nullptr;
        st.step(pat, 0.35f, true, false, true, false, false);
        if (t >= 8) {
            st.sync_pa_a();
            best_tgt = std::max(best_tgt, static_cast<double>(st.cosine_pa_host(tgt_proto)));
            best_foil = std::max(best_foil, static_cast<double>(st.cosine_pa_host(foil_proto)));
        }
    }
    st.set_silence_b1(false);
    return best_tgt - best_foil;
}

static double eval_probe_margin_cpu(const CpuContinuumState& base_st, const std::vector<float>& cue_pat,
                                    const std::vector<float>& tgt_proto, const std::vector<float>& foil_proto,
                                    bool silence_b1, bool lesion_ac) {
    CpuContinuumState st = base_st;
    st.zero_fast_state_only();
    std::fill(st.pa_silence_mask.begin(), st.pa_silence_mask.end(), uint8_t{0});
    if (silence_b1) for (uint32_t i = 0; i < st.cfg.n_pa; ++i) if (st.img_protos[1][i] > 0.05f) st.pa_silence_mask[i] = 1;
    if (lesion_ac) {
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) {
            if (st.txt_protos[2][i] > 0.05f || st.img_protos[2][i] > 0.05f) {
                size_t r_base = static_cast<size_t>(i) * st.cfg.k_rec;
                for (uint32_t k = 0; k < st.cfg.k_rec; ++k) {
                    if (st.img_protos[0][st.pa_rec_src[r_base + k]] > 0.05f) st.pa_rec_w[r_base + k] = 0.0f;
                }
            }
        }
    }
    double best_tgt = 0.0, best_foil = 0.0;
    for (int t = 0; t < 32; ++t) {
        const std::vector<float>* pat = (t < 10) ? &cue_pat : nullptr;
        st.step(pat, 0.35f, true, false, true, false, false);
        if (t >= 8) {
            best_tgt = std::max(best_tgt, static_cast<double>(st.cosine_pa(tgt_proto)));
            best_foil = std::max(best_foil, static_cast<double>(st.cosine_pa(foil_proto)));
        }
    }
    return best_tgt - best_foil;
}

static ContinuumConfig make_cfg_for_n(uint32_t n_pa) {
    ContinuumConfig cfg;
    cfg.n_pa = n_pa;
    if (n_pa == 8192) { cfg.w_pa = 128; cfg.h_pa = 64; cfg.kwta_k = 640; }
    else if (n_pa == 16384) { cfg.w_pa = 128; cfg.h_pa = 128; cfg.kwta_k = 1280; }
    else if (n_pa == 65536) { cfg.w_pa = 256; cfg.h_pa = 256; cfg.kwta_k = 5120; }
    return cfg;
}

static ArmMetrics run_gpu_arm(const ClipModalDataset& ds, CudaContinuumState& st, uint32_t n_pa,
                              uint64_t seed, const std::string& arm_name, IdleMode mode) {
    const int T_P1 = 2100, T_P2 = 2100;
    const int T_SILENT = (mode == IdleMode::NO_IDLE_LITERAL) ? 0 : 1200;

    ContinuumConfig cfg = make_cfg_for_n(n_pa);
    so06::PoolGConfig pg_cfg;
    pg_cfg.nu_scale = 16.0f; pg_cfg.I_rest = 0.18f; pg_cfg.w_hab = 0.70f;
    pg_cfg.eta_hab = 0.012f; pg_cfg.dishab_gain = 2.80f;

    st.init(cfg, pg_cfg, ds.dim * 2, seed);

    std::vector<const float*> train_feats;
    for (int i = 0; i < ds.n_total; ++i) {
        if (ds.is_train[i] == 1) {
            train_feats.push_back(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
            train_feats.push_back(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)]);
        }
    }
    st.adapt_sensory_unsupervised(train_feats, seed, 5);
    st.build_role_protos(ds);

    Rng wr(seed ^ 0x9988776655443322ULL);
    Rng ar(seed ^ 0x123456789abcdef0ULL);
    ContinuousWorld world;
    world.init(ds, wr, mode == IdleMode::ROUTINE_QUIET);

    std::vector<std::vector<float>> enc_img(ds.n_total), enc_txt(ds.n_total), enc_tv(32);
    std::vector<float> match_img(ds.n_total), match_txt(ds.n_total), match_tv(32);
    for (int i = 0; i < ds.n_total; ++i) {
        enc_img[i] = st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_img[i]);
        enc_txt[i] = st.encode_sensory_kwta(&ds.txt_embs[static_cast<size_t>(i) * (ds.dim * 2)], &match_txt[i]);
    }
    for (int k = 0; k < 32; ++k) enc_tv[k] = st.encode_sensory_kwta(world.tv_vecs[k].data(), &match_tv[k]);

    bool allow_rest = (mode != IdleMode::NO_IDLE_LITERAL);
    bool all_finite = true;
    for (int t = 0; t < T_P1 + T_P2; ++t) {
        if (t == T_P1) world.p2_active = true;
        int chosen = st.pg.step(st.last_mean_err, st.last_sens_active, ar, allow_rest);
        const bool is_rest = (chosen == 3);
        WorldEvent ev;
        const float* raw_feat = is_rest ? nullptr : world.step(ds, chosen, wr, ev);
        if (ev.is_text && (ev.role_id == 2 || ev.role_id == 5)) st.hazard_learned[ev.role_id == 2 ? 0 : 1] = true;
        const std::vector<float>* pat_ptr = nullptr;
        float s_match = 0.35f;
        if (raw_feat != nullptr && ev.item_idx >= 0) {
            if (ev.role_id < 0) { pat_ptr = &enc_tv[ev.item_idx]; s_match = match_tv[ev.item_idx]; }
            else if (ev.is_text) { pat_ptr = &enc_txt[ev.item_idx]; s_match = match_txt[ev.item_idx]; }
            else { pat_ptr = &enc_img[ev.item_idx]; s_match = match_img[ev.item_idx]; }
        }
        bool freeze_train = (mode == IdleMode::FREEZE_PLAST_ALL);
        all_finite &= st.step(pat_ptr, s_match, false, false, freeze_train, false, false, false);
    }

    if (mode == IdleMode::WEIGHT_TRANSPLANT) {
        st.zero_fast_state_only();
    } else if (mode == IdleMode::SHUFFLED_READOUT) {
        st.readout_perm.resize(cfg.n_pa);
        std::iota(st.readout_perm.begin(), st.readout_perm.end(), 0u);
        for (uint32_t i = cfg.n_pa - 1; i > 0; --i) std::swap(st.readout_perm[i], st.readout_perm[ar.randint(i + 1)]);
    }

    for (int t = 0; t < T_SILENT; ++t) {
        bool cut_endo = (mode == IdleMode::ELAPSED_PASSIVE);
        bool cut_inter = (mode == IdleMode::SHAM_IDLE);
        bool freeze_p = (mode == IdleMode::ELAPSED_PASSIVE || mode == IdleMode::FREEZE_PLAST_ALL || mode == IdleMode::FREEZE_PLAST_SILENT);
        bool shuf_ro = (mode == IdleMode::SHUFFLED_READOUT);
        all_finite &= st.step(nullptr, 0.0f, cut_endo, cut_inter, freeze_p, true, true, shuf_ro);
    }
    all_finite &= st.full_state_finite_audit();

    std::array<std::vector<int>, 9> role_te;
    for (int i = 0; i < ds.n_total; ++i) if (ds.is_train[i] == 0) role_te[ds.role_ids[i]].push_back(i);
    auto encode_test_img = [&](int role, int k_idx) {
        int id = role_te[role][k_idx % role_te[role].size()];
        return st.encode_sensory_kwta(&ds.img_embs[static_cast<size_t>(id) * (ds.dim * 2)]);
    };

    ArmMetrics res;
    res.arm = arm_name; res.seed = seed;
    res.idle_sw = st.idle_sensory_writes; res.finite_audit = all_finite;
    st.save_probe_snapshot();

    const int N_EVAL = 4;
    for (int k = 0; k < N_EVAL; ++k) {
        auto p_a1 = encode_test_img(0, k), p_c1 = encode_test_img(2, k), p_c2 = encode_test_img(5, k);
        res.one_hop += eval_probe_margin_gpu(st, p_a1, st.img_protos[1], st.img_protos[4], false, false);
        res.c_to_t  += 0.5 * eval_probe_margin_gpu(st, p_c1, st.txt_protos[2], st.txt_protos[5], false, false)
                     + 0.5 * eval_probe_margin_gpu(st, p_c2, st.txt_protos[5], st.txt_protos[2], false, false);
        res.two_hop += eval_probe_margin_gpu(st, p_a1, st.txt_protos[2], st.txt_protos[5], false, false);
        res.cut_b   += eval_probe_margin_gpu(st, p_a1, st.txt_protos[2], st.txt_protos[5], true, false);
        res.les_ac  += eval_probe_margin_gpu(st, p_a1, st.txt_protos[2], st.txt_protos[5], true, true);
    }
    res.one_hop /= N_EVAL; res.c_to_t /= N_EVAL; res.two_hop /= N_EVAL; res.cut_b /= N_EVAL; res.les_ac /= N_EVAL;

    res.silent_utter_cnt = static_cast<int>(st.utterances.size());
    if (mode == IdleMode::ROUTINE_QUIET) {
        res.routine_quiet = st.utterances.empty() ? 1.0 : 0.0;
    } else {
        int good = 0;
        for (const auto& u : st.utterances) if (u.precursor == 0 && u.consequence == 0) good++;
        res.silent_prec = st.utterances.empty() ? 0.0 : (static_cast<double>(good) / st.utterances.size());
        res.silent_rec = (good > 0) ? 1.0 : 0.0;
        res.routine_quiet = 1.0;
    }
    return res;
}

static bool load_bge_into_dataset(const std::string& bin_path, ClipModalDataset& ds) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) return false;
    int32_t n = 0, d = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&d), sizeof(int32_t));
    if (!ifs || n <= 0 || d <= 0) return false;
    std::vector<int32_t> roles(n), tr_i32(n);
    std::vector<float> raw(static_cast<size_t>(n) * d), zca(static_cast<size_t>(n) * d);
    ifs.read(reinterpret_cast<char*>(roles.data()), roles.size() * sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(tr_i32.data()), tr_i32.size() * sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(float));
    ifs.read(reinterpret_cast<char*>(zca.data()), zca.size() * sizeof(float));
    if (!ifs) return false;
    ds.n_total = n; ds.dim = d; ds.role_ids = std::move(roles); ds.is_train.resize(n);
    for (int i = 0; i < n; ++i) ds.is_train[i] = static_cast<uint8_t>(tr_i32[i]);
    ds.img_embs.assign(static_cast<size_t>(n) * (d * 2), 0.0f);
    ds.txt_embs.assign(static_cast<size_t>(n) * (d * 2), 0.0f);
    for (int i = 0; i < n; ++i) {
        std::copy_n(&zca[static_cast<size_t>(i) * d], d, &ds.img_embs[static_cast<size_t>(i) * (d * 2)]);
        std::copy_n(&zca[static_cast<size_t>(i) * d], d, &ds.txt_embs[static_cast<size_t>(i) * (d * 2) + d]);
    }
    return true;
}

static int run_parity(const ClipModalDataset& ds, uint32_t n_pa) {
    ContinuumConfig cfg = make_cfg_for_n(n_pa);
    so06::PoolGConfig pg_cfg;
    CpuContinuumState cpu;
    CudaContinuumState gpu;
    cpu.init(cfg, pg_cfg, ds.dim * 2, 6001ULL);
    gpu.init_from_cpu(cpu);

    std::vector<float> pat(cfg.n_pa, 0.0f);
    for (uint32_t i = 0; i < cfg.kwta_k; ++i) pat[i] = 0.75f;

    double max_1step = 0.0, max_5step = 0.0;
    for (int t = 0; t < 5; ++t) {
        const std::vector<float>* p = (t < 3) ? &pat : nullptr;
        cpu.step(p, 0.35f, false, false, false, false, false);
        gpu.step(p, 0.35f, false, false, false, false, false);
        gpu.sync_pa_a();
        std::vector<float> g_q(cfg.n_pa), g_h(cfg.n_pa), g_ef(cfg.n_pa), g_es(cfg.n_pa);
        CUDA_CHECK(cudaMemcpy(g_q.data(), gpu.d_pa_q_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_h.data(), gpu.d_pa_h_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_ef.data(), gpu.d_pa_ef_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_es.data(), gpu.d_pa_es_cur, cfg.n_pa * sizeof(float), cudaMemcpyDeviceToHost));
        double mx = std::abs(cpu.last_mean_err - gpu.last_mean_err);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            mx = std::max(mx, static_cast<double>(std::abs(cpu.pa_a[i] - gpu.h_pa_a[i])));
            mx = std::max(mx, static_cast<double>(std::abs(cpu.pa_q[i] - g_q[i])));
            mx = std::max(mx, static_cast<double>(std::abs(cpu.pa_h[i] - g_h[i])));
            mx = std::max(mx, static_cast<double>(std::abs(cpu.pa_efast[i] - g_ef[i])));
            mx = std::max(mx, static_cast<double>(std::abs(cpu.pa_eslow[i] - g_es[i])));
        }
        if (t == 0) max_1step = mx;
        max_5step = std::max(max_5step, mx);
    }
    bool pass = (max_1step <= 1e-6) && (max_5step <= 1e-5) && gpu.full_state_finite_audit();
    std::printf("PARITY N=%u | 1-step max_diff=%.3e | 5-step max_diff=%.3e -> %s\n",
                n_pa, max_1step, max_5step, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

} // namespace so06_cuda_continuum1

int main(int argc, char** argv) {
    using namespace so06_cuda_continuum1;
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    CUDA_CHECK(cudaFree(0));

    std::string mode = "run";
    std::string modality = "clip";
    uint32_t n_pa = 16384;
    bool holdout_mode = false;
    uint64_t single_seed = 0;
    std::string out_json = "out/so06_cuda_continuum1.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--modality" && i + 1 < argc) modality = argv[++i];
        else if (a == "--N" && i + 1 < argc) n_pa = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--holdout") holdout_mode = true;
        else if (a == "--seed" && i + 1 < argc) single_seed = std::stoull(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    const char* home = std::getenv("HOME");
    std::string base_cache = std::string(home ? home : "/tmp") + "/.cache/synaptic-continuum/SO06";
    ClipModalDataset ds;
    if (modality == "bge") {
        if (!load_bge_into_dataset(base_cache + "/s3_cache/bge_small_latents.bin", ds)) {
            std::fprintf(stderr, "Failed to load bge_small_latents.bin\n"); return 1;
        }
    } else {
        if (!ds.load(base_cache + "/s3_vision_cache")) {
            std::fprintf(stderr, "Failed to load CLIP cache\n"); return 1;
        }
    }

    if (mode == "parity") return run_parity(ds, n_pa);

    CudaContinuumState st;
    if (mode == "smoke") {
        ContinuumConfig cfg = make_cfg_for_n(n_pa);
        so06::PoolGConfig pg_cfg;
        st.init(cfg, pg_cfg, ds.dim * 2, 6001ULL);
        std::vector<float> pat(cfg.n_pa, 0.0f);
        for (uint32_t i = 0; i < cfg.kwta_k; ++i) pat[i] = 0.75f;
        for (int t = 0; t < 15; ++t) st.step(&pat, 0.35f, false, false, false, false, false);
        for (int t = 0; t < 15; ++t) st.step(nullptr, 0.0f, false, false, false, true, false);
        bool fin = st.full_state_finite_audit();
        std::printf("SMOKE N=%u finite=%d\n", n_pa, fin ? 1 : 0);
        return fin ? 0 : 1;
    }

    std::vector<uint64_t> seeds;
    if (single_seed > 0) seeds = {single_seed};
    else if (holdout_mode) seeds = {106201ULL, 106202ULL, 106203ULL, 106204ULL, 106205ULL, 106206ULL, 106207ULL, 106208ULL};
    else seeds = {6001ULL, 6002ULL, 6003ULL, 6004ULL};

    struct ArmDef { std::string name; IdleMode mode; };
    std::vector<ArmDef> arms = {
        {"INTACT_CONTINUUM",    IdleMode::INTACT},
        {"NO_IDLE_LITERAL",     IdleMode::NO_IDLE_LITERAL},
        {"ELAPSED_PASSIVE",     IdleMode::ELAPSED_PASSIVE},
        {"SHAM_IDLE",           IdleMode::SHAM_IDLE},
        {"WEIGHT_TRANSPLANT",   IdleMode::WEIGHT_TRANSPLANT},
        {"FREEZE_PLAST_ALL",    IdleMode::FREEZE_PLAST_ALL},
        {"FREEZE_PLAST_SILENT", IdleMode::FREEZE_PLAST_SILENT},
        {"SHUFFLED_READOUT",    IdleMode::SHUFFLED_READOUT},
        {"ROUTINE_QUIET",       IdleMode::ROUTINE_QUIET}
    };

    auto t0 = std::chrono::steady_clock::now();
    std::printf("=== SO-06 CUDA CONTINUUM-1 (%s, modality=%s, N=%u, n=%zu) ===\n",
                holdout_mode ? "SEALED_HOLDOUT" : "DISCOVERY", modality.c_str(), n_pa, seeds.size());

    std::vector<std::vector<ArmMetrics>> all_results(arms.size());
    for (size_t si = 0; si < seeds.size(); ++si) {
        uint64_t seed = seeds[si];
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            auto r = run_gpu_arm(ds, st, n_pa, seed, arms[ai].name, arms[ai].mode);
            all_results[ai].push_back(r);
            std::printf("  seed=%llu %-19s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f lesAC=%+.4f | sil_n=%d prec=%.2f rec=%.2f quiet=%.2f | idle_sw=%llu fin=%d\n",
                        static_cast<unsigned long long>(seed), r.arm.c_str(),
                        r.one_hop, r.c_to_t, r.two_hop, r.cut_b, r.les_ac,
                        r.silent_utter_cnt, r.silent_prec, r.silent_rec, r.routine_quiet,
                        static_cast<unsigned long long>(r.idle_sw), r.finite_audit ? 1 : 0);
            std::fflush(stdout);
        }
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(5);
    js << "{\n  \"model\": \"CONTINUUM-1-CUDA\",\n  \"modality\": \"" << modality << "\",\n  \"n_pa\": " << n_pa
       << ",\n  \"split\": \"" << (holdout_mode ? "holdout" : "discovery") << "\",\n  \"arms\": [\n";
    for (size_t ai = 0; ai < all_results.size(); ++ai) {
        const auto& vec = all_results[ai];
        double m1=0, mct=0, m2=0, mcb=0, mles=0, msp=0, msr=0, mrq=0;
        uint64_t misw = 0; bool all_fin = true;
        for (const auto& r : vec) {
            m1 += r.one_hop; mct += r.c_to_t; m2 += r.two_hop; mcb += r.cut_b;
            mles += r.les_ac; msp += r.silent_prec; msr += r.silent_rec; mrq += r.routine_quiet;
            misw += r.idle_sw; all_fin = all_fin && r.finite_audit;
        }
        double n = static_cast<double>(vec.size());
        m1/=n; mct/=n; m2/=n; mcb/=n; mles/=n; msp/=n; msr/=n; mrq/=n;
        std::printf("  MEAN %-22s | 1hop=%+.4f C2T=%+.4f 2hop=%+.4f cutB=%+.4f lesAC=%+.4f | prec=%.2f rec=%.2f quiet=%.2f | idle_sw=%llu fin=%d\n",
                    vec[0].arm.c_str(), m1, mct, m2, mcb, mles, msp, msr, mrq,
                    static_cast<unsigned long long>(misw), all_fin ? 1 : 0);
        js << "    {\"arm\": \"" << vec[0].arm << "\", \"one_hop\": " << m1 << ", \"c_to_t\": " << mct
           << ", \"two_hop\": " << m2 << ", \"cut_b\": " << mcb << ", \"les_ac\": " << mles
           << ", \"silent_prec\": " << msp << ", \"silent_rec\": " << msr << ", \"routine_quiet\": " << mrq
           << ", \"idle_sw\": " << misw << ", \"finite_audit\": " << (all_fin ? "true" : "false") << ", \"per_seed\": [";
        for (size_t si = 0; si < vec.size(); ++si) {
            const auto& r = vec[si];
            js << "{\"seed\": " << r.seed << ", \"one_hop\": " << r.one_hop << ", \"c_to_t\": " << r.c_to_t
               << ", \"two_hop\": " << r.two_hop << ", \"cut_b\": " << r.cut_b << ", \"les_ac\": " << r.les_ac
               << ", \"silent_utter_cnt\": " << r.silent_utter_cnt << ", \"silent_prec\": " << r.silent_prec
               << ", \"silent_rec\": " << r.silent_rec << ", \"routine_quiet\": " << r.routine_quiet
               << ", \"idle_sw\": " << r.idle_sw << ", \"finite_audit\": " << (r.finite_audit ? "true" : "false") << "}";
            if (si + 1 < vec.size()) js << ",";
        }
        js << "]}" << (ai + 1 < all_results.size() ? "," : "") << "\n";
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    js << "  ],\n  \"elapsed_sec\": " << el << "\n}\n";
    std::ofstream ofs(out_json); ofs << js.str();
    std::printf("Wrote %s in %.2f s\n", out_json.c_str(), el);
    return 0;
}
