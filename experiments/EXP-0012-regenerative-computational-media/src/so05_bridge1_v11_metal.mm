#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#if !__has_feature(objc_arc)
#error "so05_bridge1_metal.mm requires ARC (-fobjc-arc)"
#endif

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-05 Bridge 1 Metal — Batched 2D Torus + Localized BG_A Bumps +
// Romani-Tsodyks x_stp + Uniform Random Long-Range Recurrent Wiring
// ============================================================================

struct Bridge1Config {
    uint32_t n_sa  = 2048;
    uint32_t w_pa  = 128;
    uint32_t h_pa  = 64;
    uint32_t n_pa  = 8192;
    uint32_t n_bga = 4096;
    uint32_t n_pb  = 2048;
    uint32_t ens_size = 768;

    uint32_t k_sa_to_a = 16;
    uint32_t k_rec_a   = 256;

    float sens_gain     = 1.85f;
    float w_init        = 0.001f;
    float w_max         = 0.25f;
    float w_max_hebb    = 0.050f;
    float w_prot_th     = 0.025f;
    float w_prot_leak   = 0.02f;
    float w_budget      = 3.20f;

    float e_act_th      = 0.14f;
    float e_fast_decay  = 0.9375f;
    float e_fast_rate   = 0.35f;
    float e_slow_decay  = 0.980f;
    float e_slow_rate   = 0.12f;
    float e_slow_floor  = 0.10f;

    float post_plast_th = 0.25f;
    float pre_quiet_th  = 0.12f;
    float eta_hebb      = 0.14f;
    float eta_fast      = 5.00f;
    float eta_slow      = 1.40f;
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

    float bump_amp      = 0.75f;
    float bump_sigma    = 10.0f;
};

inline Bridge1Config make_bridge1_config(uint32_t N) {
    Bridge1Config c;
    if (N == 65536) {
        c.n_sa = 8192;
        c.w_pa = 256;
        c.h_pa = 128;
        c.n_pa = 32768;
        c.n_bga = 16384;
        c.n_pb = 8192;
        c.ens_size = 3072;
        c.bump_sigma = 20.0f;
    }
    return c;
}

enum class Bridge1Intervention : uint32_t {
    NONE = 0,
    ELAPSED_PASSIVE = 1,
    SHAM_IDLE = 2,
    FREEZE_PLAST = 3
};

struct alignas(16) PaNodeState {
    float a, q, efast, eslow, xstp;
    float _pad0, _pad1, _pad2;
};

struct alignas(16) B1StepInput {
    int32_t  sens_pat = -1;
    float    sens_weight = 0.0f;
    uint32_t iv = 0;
    uint32_t has_bump = 0;
    float    bump_cx = 0.0f;
    float    bump_cy = 0.0f;
    float    bump_scale = 1.0f;
    float    _pad1 = 0.0f;
};

struct B1StepSample {
    float ens_act[9];
    float mean_pa;
    uint32_t nan_cnt;
};

struct Bridge1State {
    static constexpr int K = 9;
    Bridge1Config cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens;
    std::vector<int32_t> node_owner;
    std::vector<uint8_t> pa_b_proj_mask;

    std::vector<float> sa_a, sa_a_n;
    std::vector<float> pa_a, pa_q, pa_efast, pa_eslow, pa_xstp;
    std::vector<float> pa_a_n, pa_q_n, pa_efast_n, pa_eslow_n, pa_xstp_n;
    std::vector<float> pa_jit;
    std::vector<uint8_t> pa_silence_mask;

    std::vector<uint32_t> pa_sa_src;
    std::vector<uint32_t> pa_rec_src;
    std::vector<float>    pa_rec_w;

    float torus_dist2(uint32_t i, float cx, float cy) const {
        float x = static_cast<float>(i % cfg.w_pa);
        float y = static_cast<float>(i / cfg.w_pa);
        float dx = std::abs(x - cx); if (dx > 0.5f * cfg.w_pa) dx = cfg.w_pa - dx;
        float dy = std::abs(y - cy); if (dy > 0.5f * cfg.h_pa) dy = cfg.h_pa - dy;
        return dx * dx + dy * dy;
    }

    void init(const Bridge1Config& c, uint64_t seed, bool nonadj_perm = false) {
        cfg = c;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;

        uint32_t blk = c.n_sa / K;
        for (int p = 0; p < K; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            uint32_t lo = static_cast<uint32_t>(p) * blk;
            uint32_t hi = std::min(c.n_sa, lo + blk);
            for (uint32_t i = lo; i < hi; ++i) pat_masks[p][i] = 1.0f;
        }

        static constexpr int kNonAdjTiles[K] = {7, 2, 5, 0, 4, 8, 1, 6, 3};
        std::array<float, K> cx{}, cy{};
        float step_x = (c.w_pa == 128) ? 42.6f : (static_cast<float>(c.w_pa) / 3.0f);
        float off_x  = (c.w_pa == 128) ? 21.3f : (step_x * 0.5f);
        float step_y = (c.h_pa == 64)  ? 21.3f : (static_cast<float>(c.h_pa) / 3.0f);
        float off_y  = (c.h_pa == 64)  ? 10.6f : (step_y * 0.5f);
        for (int p = 0; p < K; ++p) {
            int tile = nonadj_perm ? kNonAdjTiles[p] : p;
            cx[p] = std::fmod((tile % 3) * step_x + off_x + rng.uniform_f(-4.0f, 4.0f) + c.w_pa, static_cast<float>(c.w_pa));
            cy[p] = std::fmod((tile / 3) * step_y + off_y + rng.uniform_f(-2.0f, 2.0f) + c.h_pa, static_cast<float>(c.h_pa));
        }

        sa_a.assign(c.n_sa, 0.0f); sa_a_n.assign(c.n_sa, 0.0f);
        pa_a.assign(c.n_pa, 0.0f); pa_q.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f); pa_eslow.assign(c.n_pa, 0.0f);
        pa_xstp.assign(c.n_pa, 1.0f);
        pa_a_n = pa_a; pa_q_n = pa_q; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow; pa_xstp_n = pa_xstp;
        pa_silence_mask.assign(c.n_pa, 0);

        pa_jit.resize(c.n_pa);
        pa_sa_src.resize(c.n_pa * c.k_sa_to_a);
        pa_rec_src.resize(c.n_pa * c.k_rec_a);
        pa_rec_w.resize(c.n_pa * c.k_rec_a);

        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
            int best_p = 0;
            float best_d2 = 1e9f;
            for (int p = 0; p < K; ++p) {
                float d2 = torus_dist2(i, cx[p], cy[p]);
                if (d2 < best_d2) { best_d2 = d2; best_p = p; }
            }
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k) {
                if (rng.uniform01_f() < 0.70f) {
                    uint32_t lo = static_cast<uint32_t>(best_p) * blk;
                    pa_sa_src[i * c.k_sa_to_a + k] = lo + rng.randint(blk);
                } else {
                    pa_sa_src[i * c.k_sa_to_a + k] = rng.randint(c.n_sa);
                }
            }
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                uint32_t j = rng.randint(c.n_pa);
                if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[i * c.k_rec_a + k] = j;
                pa_rec_w[i * c.k_rec_a + k] = c.w_init * rng.uniform_f(0.7f, 1.3f);
            }
        }

        std::vector<std::array<float, K>> proj(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            uint32_t s_base = i * c.k_sa_to_a;
            for (int p = 0; p < K; ++p) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sum += pat_masks[p][pa_sa_src[s_base + k]];
                proj[i][p] = sum / c.k_sa_to_a;
            }
        }
        node_owner.assign(c.n_pa, -1);
        pa_b_proj_mask.assign(c.n_pa, 0);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            if (proj[i][1] >= 0.125f) pa_b_proj_mask[i] = 1;
        }
        for (int p = 0; p < K; ++p) {
            std::vector<std::pair<float, uint32_t>> scored;
            scored.reserve(c.n_pa);
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float mx_o = 0.0f;
                for (int q = 0; q < K; ++q) if (q != p) mx_o = std::max(mx_o, proj[i][q]);
                scored.push_back({proj[i][p] - 0.85f * mx_o, i});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < scored.size() && ens[p].size() < c.ens_size; ++idx) {
                uint32_t nid = scored[idx].second;
                if (node_owner[nid] == -1) {
                    node_owner[nid] = p;
                    ens[p].push_back(nid);
                }
            }
        }
    }

    bool step_cpu(PersistentPool& pool, int sens_pat, float sens_weight,
                  Bridge1Intervention iv = Bridge1Intervention::NONE,
                  bool has_bump = false, float bump_cx = 0.0f, float bump_cy = 0.0f) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat >= 0 && sens_pat < K && sens_weight != 0.0f);
        if (has_sens) sensory_writes++;

        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * pat_masks[sens_pat][i]) : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
        }

        const bool cut_bga = (iv == Bridge1Intervention::ELAPSED_PASSIVE);
        const bool cut_inter = (iv == Bridge1Intervention::SHAM_IDLE);
        const bool freeze_plast = (iv == Bridge1Intervention::ELAPSED_PASSIVE || iv == Bridge1Intervention::FREEZE_PLAST);
        const bool has_mask = (pa_silence_mask.size() == c.n_pa);

        double mean_a_sum = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) mean_a_sum += pa_a[i];
        const float global_inh = c.g_inh * static_cast<float>(mean_a_sum / c.n_pa);
        const float inv_2sig2 = 1.0f / (2.0f * c.bump_sigma * c.bump_sigma);

        std::atomic<bool> ok{true};
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = pa_jit[i];
                float sa_sum = 0.0f;
                uint32_t s_base = i * c.k_sa_to_a;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sa_sum += sa_a[pa_sa_src[s_base + k]];
                float coinc = c.sens_gain * std::max(0.0f, (sa_sum / c.k_sa_to_a) - 0.18f);

                float rec_drive = 0.0f, intra_a = 0.0f;
                uint32_t r_base = i * c.k_rec_a;
                if (!cut_inter) {
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        rec_drive += w * (pa_xstp[j] * pa_efast[j]);
                        intra_a   += w * (pa_xstp[j] * pa_a[j]);
                    }
                }

                float endo_in = 0.0f;
                if (!cut_bga && !has_sens && has_bump) {
                    float d2 = torus_dist2(i, bump_cx, bump_cy);
                    if (iv == Bridge1Intervention::SHAM_IDLE) {
                        float sham_sig = 18.0f * (static_cast<float>(c.w_pa) / 128.0f);
                        float inv_s2 = 1.0f / (2.0f * sham_sig * sham_sig);
                        endo_in = (1.65f * c.bump_amp) * std::exp(-d2 * inv_s2);
                    } else {
                        endo_in = c.bump_amp * std::exp(-d2 * inv_2sig2);
                    }
                }

                float u = pa_a[i], fat_q = pa_q[i];
                float fat_term = c.fat_gain * fat_q * fat_q;
                float drive = jit * (coinc + endo_in + c.rec_drive_gain * rec_drive + c.intra_gain * intra_a
                                     - global_inh - fat_term);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
                if (has_mask && pa_silence_mask[i] != 0) un = 0.0f;
                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_th);
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float xn  = std::clamp(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);

                pa_a_n[i] = un; pa_q_n[i] = qn;
                pa_efast_n[i] = efn; pa_eslow_n[i] = esn; pa_xstp_n[i] = xn;

                if (!freeze_plast) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    float prot_sum = 0.0f, soft_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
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
                        w = std::clamp(w + dw, 0.0f, c.w_max);
                        if (!std::isfinite(w)) ok.store(false, std::memory_order_relaxed);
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
                                float w = pa_rec_w[r_base + k];
                                float sf = (w > c.w_prot_th) ? c.w_prot_leak : 1.0f;
                                pa_rec_w[r_base + k] = w * ((1.0f - sf) + sc_soft * sf);
                            }
                        } else {
                            float sc = c.w_budget / w_sum;
                            for (uint32_t k = 0; k < c.k_rec_a; ++k) pa_rec_w[r_base + k] *= sc;
                        }
                    }
                }
            }
        });

        sa_a.swap(sa_a_n);
        pa_a.swap(pa_a_n); pa_q.swap(pa_q_n);
        pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n); pa_xstp.swap(pa_xstp_n);
        step_count++;
        return ok.load(std::memory_order_relaxed);
    }

    double ens_act(int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_w(int src_p, int dst_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : ens[dst_p]) {
            uint32_t r_base = i * cfg.k_rec_a;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                if (node_owner[pa_rec_src[r_base + k]] == src_p) {
                    s += pa_rec_w[r_base + k];
                    cnt++;
                }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }
};

static const char* kBridge1MetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

#pragma METAL FP_CONTRACT OFF

struct PaNodeState {
    float a, q, efast, eslow, xstp;
    float _pad0, _pad1, _pad2;
};

struct B1StepInput {
    int   sens_pat;
    float sens_weight;
    uint  iv;
    uint  has_bump;
    float bump_cx;
    float bump_cy;
    float bump_scale;
    float _pad1;
};

struct B1StepSample {
    float ens_act[9];
    float mean_pa;
    uint  nan_cnt;
};

struct B1Params {
    uint n_sa;
    uint w_pa;
    uint h_pa;
    uint n_pa;
    uint B;
    uint ens_size;
    uint k_sa_to_a;
    uint k_rec_a;

    float sens_gain;
    float w_init;
    float w_max;
    float w_max_hebb;
    float w_prot_th;
    float w_prot_leak;
    float w_budget;

    float e_act_th;
    float e_fast_decay;
    float e_fast_rate;
    float e_slow_decay;
    float e_slow_rate;
    float e_slow_floor;

    float post_plast_th;
    float pre_quiet_th;
    float eta_hebb;
    float eta_fast;
    float eta_slow;
    float w_decay;

    float fire_th;
    float intra_gain;
    float rec_drive_gain;
    float g_inh;
    float div_norm;
    float fat_gain;
    float fat_rate;
    float fat_recov;
    float fat_th;

    float stp_u;
    float stp_recov;

    float bump_amp;
    float inv_2sig2;
};

kernel void b1_sa_step(
    device const float* pat_masks    [[buffer(0)]],
    device const float* sa_cur       [[buffer(1)]],
    device float* sa_nxt             [[buffer(2)]],
    device const B1StepInput* inputs [[buffer(3)]],
    constant B1Params& p             [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint arm = gid.y;
    if (i >= p.n_sa || arm >= p.B) return;

    B1StepInput inp = inputs[arm];
    bool has_sens = (inp.sens_pat >= 0 && inp.sens_pat < 9 && inp.sens_weight != 0.0f);
    float drive = has_sens ? (inp.sens_weight * pat_masks[(uint)inp.sens_pat * p.n_sa + i]) : 0.0f;
    ulong off = (ulong)arm * (ulong)p.n_sa + i;
    sa_nxt[off] = clamp(0.40f * sa_cur[off] + 0.60f * drive, 0.0f, 1.0f);
}

// Single-threadgroup-per-arm deterministic reduction for global_inh (zero atomics!)
kernel void b1_reduce_mean_a(
    device const PaNodeState* pa_cur [[buffer(0)]],
    device float* mean_a_out         [[buffer(1)]],
    constant B1Params& p             [[buffer(2)]],
    uint3 tid3                       [[thread_position_in_threadgroup]],
    uint3 tgid3                      [[threadgroup_position_in_grid]],
    uint3 tg_size3                   [[threads_per_threadgroup]])
{
    uint tid = tid3.x;
    uint arm = tgid3.y;
    uint tg_size = tg_size3.x;
    if (arm >= p.B) return;
    ulong base = (ulong)arm * (ulong)p.n_pa;

    float lsum = 0.0f;
    for (uint i = tid; i < p.n_pa; i += tg_size) {
        lsum += pa_cur[base + i].a;
    }

    threadgroup float tg_sum[256];
    tg_sum[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = tg_size >> 1; off > 0; off >>= 1) {
        if (tid < off) tg_sum[tid] += tg_sum[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        mean_a_out[arm] = tg_sum[0] / (float)p.n_pa;
    }
}

kernel void b1_pa_step(
    device const uint* pa_sa_src     [[buffer(0)]],
    device const uint* pa_rec_src    [[buffer(1)]],
    device const float* pa_jit       [[buffer(2)]],
    device const uchar* sil_mask     [[buffer(3)]],
    device const float* sa_cur       [[buffer(4)]],
    device const PaNodeState* pa_cur [[buffer(5)]],
    device PaNodeState* pa_nxt       [[buffer(6)]],
    device float* pa_rec_w           [[buffer(7)]],
    device const float* mean_a_buf   [[buffer(8)]],
    device const B1StepInput* inputs [[buffer(9)]],
    constant B1Params& p             [[buffer(10)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint arm = gid.y;
    if (i >= p.n_pa || arm >= p.B) return;

    B1StepInput inp = inputs[arm];
    bool has_sens = (inp.sens_pat >= 0 && inp.sens_pat < 9 && inp.sens_weight != 0.0f);
    bool cut_bga = (inp.iv == 1u);
    bool cut_inter = (inp.iv == 2u);
    bool freeze_plast = (inp.iv == 1u || inp.iv == 3u);

    ulong sa_off = (ulong)arm * (ulong)p.n_sa;
    ulong pa_off = (ulong)arm * (ulong)p.n_pa;
    ulong w_off  = (ulong)arm * (ulong)p.n_pa * (ulong)p.k_rec_a;

    float jit = pa_jit[i];
    float sa_sum = 0.0f;
    uint s_base = i * p.k_sa_to_a;
    for (uint k = 0; k < p.k_sa_to_a; ++k) {
        sa_sum += sa_cur[sa_off + pa_sa_src[s_base + k]];
    }
    float coinc = p.sens_gain * max(0.0f, (sa_sum / (float)p.k_sa_to_a) - 0.18f);

    float rec_drive = 0.0f, intra_a = 0.0f;
    uint r_base = i * p.k_rec_a;
    if (!cut_inter) {
        for (uint k = 0; k < p.k_rec_a; ++k) {
            uint e = r_base + k;
            uint j = pa_rec_src[e];
            PaNodeState sj = pa_cur[pa_off + j];
            float w = pa_rec_w[w_off + e];
            rec_drive += w * (sj.xstp * sj.efast);
            intra_a   += w * (sj.xstp * sj.a);
        }
    }

    float endo_in = 0.0f;
    if (!cut_bga && !has_sens && inp.has_bump != 0u) {
        float x = (float)(i % p.w_pa);
        float y = (float)(i / p.w_pa);
        float dx = abs(x - inp.bump_cx); if (dx > 0.5f * (float)p.w_pa) dx = (float)p.w_pa - dx;
        float dy = abs(y - inp.bump_cy); if (dy > 0.5f * (float)p.h_pa) dy = (float)p.h_pa - dy;
        float d2 = dx * dx + dy * dy;
        if (inp.iv == 2u) {
            float sham_sig = 18.0f * ((float)p.w_pa / 128.0f);
            float inv_s2 = 1.0f / (2.0f * sham_sig * sham_sig);
            endo_in = (1.65f * p.bump_amp) * exp(-d2 * inv_s2);
        } else {
            endo_in = (p.bump_amp * inp.bump_scale) * exp(-d2 * p.inv_2sig2);
        }
    }

    PaNodeState si = pa_cur[pa_off + i];
    float u = si.a, fat_q = si.q;
    float global_inh = p.g_inh * mean_a_buf[arm];
    float fat_term = p.fat_gain * fat_q * fat_q;
    float drive = jit * (coinc + endo_in + p.rec_drive_gain * rec_drive + p.intra_gain * intra_a
                         - global_inh - fat_term);
    float th = p.fire_th * jit;
    float fire = (drive > th) ? (tanh(3.5f * (drive - th)) / (1.0f + p.div_norm * intra_a)) : 0.0f;

    float un = clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
    if (sil_mask[pa_off + i] != 0) un = 0.0f;
    float qn = clamp((1.0f - p.fat_recov) * fat_q + p.fat_rate * max(0.0f, u - p.fat_th), 0.0f, 1.0f);

    float act_exc = max(0.0f, u - p.e_act_th);
    float efn = clamp(p.e_fast_decay * si.efast + p.e_fast_rate * act_exc, 0.0f, 1.0f);
    float esn = clamp(p.e_slow_decay * si.eslow + p.e_slow_rate * act_exc, 0.0f, 1.0f);
    float xn  = clamp(si.xstp + p.stp_recov * (1.0f - si.xstp) - p.stp_u * u * si.xstp, 0.05f, 1.0f);

    PaNodeState out = {un, qn, efn, esn, xn, 0.0f, 0.0f, 0.0f};
    pa_nxt[pa_off + i] = out;

    if (!freeze_plast) {
        float post_exc = max(0.0f, un - p.post_plast_th);
        float prot_sum = 0.0f, soft_sum = 0.0f;
        for (uint k = 0; k < p.k_rec_a; ++k) {
            uint e = r_base + k;
            uint j = pa_rec_src[e];
            PaNodeState sj = pa_cur[pa_off + j];
            float w = pa_rec_w[w_off + e];
            float dw = -p.w_decay * (w - p.w_init);
            if (post_exc > 0.0f) {
                if (sj.a >= p.pre_quiet_th) {
                    float pre_co = max(0.0f, sj.a - p.pre_quiet_th);
                    dw += p.eta_hebb * pre_co * post_exc * max(0.0f, p.w_max_hebb - w);
                } else {
                    float ef = sj.efast;
                    float es = max(0.0f, sj.eslow - p.e_slow_floor);
                    if (ef > 0.02f) dw += p.eta_fast * ef * post_exc * (p.w_max - w);
                    if (es > 0.0f)  dw += p.eta_slow * es * post_exc * (p.w_max - w);
                }
            }
            w = clamp(w + dw, 0.0f, p.w_max);
            pa_rec_w[w_off + e] = w;
            float sf = (w > p.w_prot_th) ? p.w_prot_leak : 1.0f;
            prot_sum += w * (1.0f - sf);
            soft_sum += w * sf;
        }
        float w_sum = prot_sum + soft_sum;
        if (w_sum > p.w_budget) {
            if (prot_sum < p.w_budget && soft_sum > 1e-6f) {
                float sc_soft = (p.w_budget - prot_sum) / soft_sum;
                for (uint k = 0; k < p.k_rec_a; ++k) {
                    float w = pa_rec_w[w_off + r_base + k];
                    float sf = (w > p.w_prot_th) ? p.w_prot_leak : 1.0f;
                    pa_rec_w[w_off + r_base + k] = w * ((1.0f - sf) + sc_soft * sf);
                }
            } else {
                float sc = p.w_budget / w_sum;
                for (uint k = 0; k < p.k_rec_a; ++k) pa_rec_w[w_off + r_base + k] *= sc;
            }
        }
    }
}

kernel void b1_sample_ens(
    device const PaNodeState* pa_cur [[buffer(0)]],
    device const int* node_owner     [[buffer(1)]],
    device B1StepSample* samples     [[buffer(2)]],
    constant B1Params& p             [[buffer(3)]],
    constant uint& step_idx          [[buffer(4)]],
    uint3 tid3                       [[thread_position_in_threadgroup]],
    uint3 tgid3                      [[threadgroup_position_in_grid]],
    uint3 tg_size3                   [[threads_per_threadgroup]])
{
    uint tid = tid3.x;
    uint arm = tgid3.y;
    uint tg_size = tg_size3.x;
    if (arm >= p.B) return;
    ulong pa_off = (ulong)arm * (ulong)p.n_pa;

    float le[9] = {0,0,0,0,0,0,0,0,0};
    float lpa = 0.0f;
    uint lnan = 0;

    for (uint i = tid; i < p.n_pa; i += tg_size) {
        PaNodeState s = pa_cur[pa_off + i];
        if (!isfinite(s.a) || !isfinite(s.q) || !isfinite(s.efast) || !isfinite(s.eslow) || !isfinite(s.xstp)) {
            ++lnan;
        }
        lpa += s.a;
        int own = node_owner[i];
        if (own >= 0 && own < 9) le[own] += s.a;
    }

    threadgroup float tg_e[9][256];
    threadgroup float tg_pa[256];
    threadgroup uint  tg_nan[256];

    for (int k = 0; k < 9; ++k) tg_e[k][tid] = le[k];
    tg_pa[tid] = lpa;
    tg_nan[tid] = lnan;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = tg_size >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            for (int k = 0; k < 9; ++k) tg_e[k][tid] += tg_e[k][tid + off];
            tg_pa[tid] += tg_pa[tid + off];
            tg_nan[tid] += tg_nan[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        device B1StepSample& dst = samples[step_idx * p.B + arm];
        float inv_ens = 1.0f / (float)p.ens_size;
        for (int k = 0; k < 9; ++k) dst.ens_act[k] = tg_e[k][0] * inv_ens;
        dst.mean_pa = tg_pa[0] / (float)p.n_pa;
        dst.nan_cnt = tg_nan[0];
    }
}
)METAL";

struct alignas(16) B1GpuParams {
    uint32_t n_sa, w_pa, h_pa, n_pa, B, ens_size, k_sa_to_a, k_rec_a;
    float sens_gain, w_init, w_max, w_max_hebb, w_prot_th, w_prot_leak, w_budget;
    float e_act_th, e_fast_decay, e_fast_rate, e_slow_decay, e_slow_rate, e_slow_floor;
    float post_plast_th, pre_quiet_th, eta_hebb, eta_fast, eta_slow, w_decay;
    float fire_th, intra_gain, rec_drive_gain, g_inh, div_norm, fat_gain, fat_rate, fat_recov, fat_th;
    float stp_u, stp_recov;
    float bump_amp, inv_2sig2;
};

class So05Bridge1Metal {
public:
    So05Bridge1Metal(const Bridge1State& proto, uint32_t batch_size) : B_(batch_size), cfg_(proto.cfg) {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) return;

            NSString* src_str = [NSString stringWithUTF8String:kBridge1MetalSource];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
                opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            } else {
                #pragma clang diagnostic push
                #pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
                #pragma clang diagnostic pop
            }
            NSError* err = nil;
            lib_ = [device_ newLibraryWithSource:src_str options:opts error:&err];
            if (!lib_) {
                std::cerr << "Metal compile failed: " << (err ? [[err localizedDescription] UTF8String] : "") << "\n";
                return;
            }
            pso_sa_   = [device_ newComputePipelineStateWithFunction:[lib_ newFunctionWithName:@"b1_sa_step"] error:&err];
            pso_mean_ = [device_ newComputePipelineStateWithFunction:[lib_ newFunctionWithName:@"b1_reduce_mean_a"] error:&err];
            pso_pa_   = [device_ newComputePipelineStateWithFunction:[lib_ newFunctionWithName:@"b1_pa_step"] error:&err];
            pso_samp_ = [device_ newComputePipelineStateWithFunction:[lib_ newFunctionWithName:@"b1_sample_ens"] error:&err];
            if (!pso_sa_ || !pso_mean_ || !pso_pa_ || !pso_samp_) return;
            queue_ = [device_ newCommandQueue];

            // Shared immutable topology
            std::vector<float> flat_masks(9 * cfg_.n_sa);
            for (int k = 0; k < 9; ++k) {
                std::memcpy(flat_masks.data() + k * cfg_.n_sa, proto.pat_masks[k].data(), cfg_.n_sa * sizeof(float));
            }
            b_pat_masks_  = [device_ newBufferWithBytes:flat_masks.data() length:flat_masks.size() * sizeof(float) options:MTLResourceStorageModeShared];
            b_pa_sa_src_  = [device_ newBufferWithBytes:proto.pa_sa_src.data() length:proto.pa_sa_src.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            b_pa_rec_src_ = [device_ newBufferWithBytes:proto.pa_rec_src.data() length:proto.pa_rec_src.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            b_pa_jit_     = [device_ newBufferWithBytes:proto.pa_jit.data() length:proto.pa_jit.size() * sizeof(float) options:MTLResourceStorageModeShared];
            b_node_owner_ = [device_ newBufferWithBytes:proto.node_owner.data() length:proto.node_owner.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];

            // Per-arm mutable buffers
            b_sa0_ = [device_ newBufferWithLength:static_cast<size_t>(B_) * cfg_.n_sa * sizeof(float) options:MTLResourceStorageModeShared];
            b_sa1_ = [device_ newBufferWithLength:static_cast<size_t>(B_) * cfg_.n_sa * sizeof(float) options:MTLResourceStorageModeShared];
            b_pa0_ = [device_ newBufferWithLength:static_cast<size_t>(B_) * cfg_.n_pa * sizeof(PaNodeState) options:MTLResourceStorageModeShared];
            b_pa1_ = [device_ newBufferWithLength:static_cast<size_t>(B_) * cfg_.n_pa * sizeof(PaNodeState) options:MTLResourceStorageModeShared];
            b_w_   = [device_ newBufferWithLength:static_cast<size_t>(B_) * cfg_.n_pa * cfg_.k_rec_a * sizeof(float) options:MTLResourceStorageModeShared];
            b_sil_ = [device_ newBufferWithLength:static_cast<size_t>(B_) * cfg_.n_pa * sizeof(uint8_t) options:MTLResourceStorageModeShared];
            b_mean_= [device_ newBufferWithLength:static_cast<size_t>(B_) * sizeof(float) options:MTLResourceStorageModeShared];

            sa_cur_ = b_sa0_; sa_nxt_ = b_sa1_;
            pa_cur_ = b_pa0_; pa_nxt_ = b_pa1_;

            params_ = B1GpuParams{
                cfg_.n_sa, cfg_.w_pa, cfg_.h_pa, cfg_.n_pa, B_, cfg_.ens_size, cfg_.k_sa_to_a, cfg_.k_rec_a,
                cfg_.sens_gain, cfg_.w_init, cfg_.w_max, cfg_.w_max_hebb, cfg_.w_prot_th, cfg_.w_prot_leak, cfg_.w_budget,
                cfg_.e_act_th, cfg_.e_fast_decay, cfg_.e_fast_rate, cfg_.e_slow_decay, cfg_.e_slow_rate, cfg_.e_slow_floor,
                cfg_.post_plast_th, cfg_.pre_quiet_th, cfg_.eta_hebb, cfg_.eta_fast, cfg_.eta_slow, cfg_.w_decay,
                cfg_.fire_th, cfg_.intra_gain, cfg_.rec_drive_gain, cfg_.g_inh, cfg_.div_norm,
                cfg_.fat_gain, cfg_.fat_rate, cfg_.fat_recov, cfg_.fat_th,
                cfg_.stp_u, cfg_.stp_recov,
                cfg_.bump_amp, 1.0f / (2.0f * cfg_.bump_sigma * cfg_.bump_sigma)
            };
            ready_ = true;
        }
    }

    bool is_ready() const { return ready_; }
    uint32_t batch_size() const { return B_; }

    void upload_arm(uint32_t arm, const Bridge1State& st) {
        if (!ready_ || arm >= B_) return;
        float* sa_dst = static_cast<float*>([sa_cur_ contents]) + static_cast<size_t>(arm) * cfg_.n_sa;
        std::memcpy(sa_dst, st.sa_a.data(), cfg_.n_sa * sizeof(float));

        auto* pa_dst = static_cast<PaNodeState*>([pa_cur_ contents]) + static_cast<size_t>(arm) * cfg_.n_pa;
        for (uint32_t i = 0; i < cfg_.n_pa; ++i) {
            pa_dst[i] = PaNodeState{st.pa_a[i], st.pa_q[i], st.pa_efast[i], st.pa_eslow[i], st.pa_xstp[i], 0, 0, 0};
        }

        float* w_dst = static_cast<float*>([b_w_ contents]) + static_cast<size_t>(arm) * cfg_.n_pa * cfg_.k_rec_a;
        std::memcpy(w_dst, st.pa_rec_w.data(), cfg_.n_pa * cfg_.k_rec_a * sizeof(float));

        uint8_t* sil_dst = static_cast<uint8_t*>([b_sil_ contents]) + static_cast<size_t>(arm) * cfg_.n_pa;
        std::memcpy(sil_dst, st.pa_silence_mask.data(), cfg_.n_pa * sizeof(uint8_t));
    }

    void download_arm(uint32_t arm, Bridge1State& st) const {
        if (!ready_ || arm >= B_) return;
        const float* sa_src = static_cast<const float*>([sa_cur_ contents]) + static_cast<size_t>(arm) * cfg_.n_sa;
        std::memcpy(st.sa_a.data(), sa_src, cfg_.n_sa * sizeof(float));

        const auto* pa_src = static_cast<const PaNodeState*>([pa_cur_ contents]) + static_cast<size_t>(arm) * cfg_.n_pa;
        for (uint32_t i = 0; i < cfg_.n_pa; ++i) {
            st.pa_a[i]     = pa_src[i].a;
            st.pa_q[i]     = pa_src[i].q;
            st.pa_efast[i] = pa_src[i].efast;
            st.pa_eslow[i] = pa_src[i].eslow;
            st.pa_xstp[i]  = pa_src[i].xstp;
        }

        const float* w_src = static_cast<const float*>([b_w_ contents]) + static_cast<size_t>(arm) * cfg_.n_pa * cfg_.k_rec_a;
        std::memcpy(st.pa_rec_w.data(), w_src, cfg_.n_pa * cfg_.k_rec_a * sizeof(float));
    }

    void set_arm_silence_mask(uint32_t arm, const uint8_t* mask) {
        if (!ready_ || arm >= B_) return;
        uint8_t* sil_dst = static_cast<uint8_t*>([b_sil_ contents]) + static_cast<size_t>(arm) * cfg_.n_pa;
        std::memcpy(sil_dst, mask, cfg_.n_pa * sizeof(uint8_t));
    }

    bool run_steps(uint32_t num_steps, const B1StepInput* inputs_per_step,
                   uint32_t cmd_batch = 128, bool record_samples = false) {
        if (!ready_ || num_steps == 0) return ready_;
        @autoreleasepool {
            size_t total_in = static_cast<size_t>(num_steps) * B_;
            if (total_in > in_cap_) {
                b_inputs_ = [device_ newBufferWithLength:total_in * sizeof(B1StepInput) options:MTLResourceStorageModeShared];
                in_cap_ = total_in;
            }
            std::memcpy([b_inputs_ contents], inputs_per_step, total_in * sizeof(B1StepInput));

            if (record_samples && total_in > samp_cap_) {
                b_samples_ = [device_ newBufferWithLength:total_in * sizeof(B1StepSample) options:MTLResourceStorageModeShared];
                samp_cap_ = total_in;
            }

            MTLSize sa_grid  = MTLSizeMake(cfg_.n_sa, B_, 1);
            MTLSize pa_grid  = MTLSizeMake(cfg_.n_pa, B_, 1);
            MTLSize tg256    = MTLSizeMake(256, 1, 1);
            MTLSize red_tgs  = MTLSizeMake(1, B_, 1);
            MTLSize red_tg   = MTLSizeMake(256, 1, 1);

            for (uint32_t base_s = 0; base_s < num_steps; base_s += cmd_batch) {
                uint32_t count = std::min(cmd_batch, num_steps - base_s);
                id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

                for (uint32_t k = 0; k < count; ++k) {
                    uint32_t step_idx = base_s + k;
                    NSUInteger in_off = static_cast<NSUInteger>(step_idx) * B_ * sizeof(B1StepInput);

                    [enc setComputePipelineState:pso_sa_];
                    [enc setBuffer:b_pat_masks_ offset:0 atIndex:0];
                    [enc setBuffer:sa_cur_ offset:0 atIndex:1];
                    [enc setBuffer:sa_nxt_ offset:0 atIndex:2];
                    [enc setBuffer:b_inputs_ offset:in_off atIndex:3];
                    [enc setBytes:&params_ length:sizeof(params_) atIndex:4];
                    [enc dispatchThreads:sa_grid threadsPerThreadgroup:tg256];

                    [enc setComputePipelineState:pso_mean_];
                    [enc setBuffer:pa_cur_ offset:0 atIndex:0];
                    [enc setBuffer:b_mean_ offset:0 atIndex:1];
                    [enc setBytes:&params_ length:sizeof(params_) atIndex:2];
                    [enc dispatchThreadgroups:red_tgs threadsPerThreadgroup:red_tg];

                    [enc setComputePipelineState:pso_pa_];
                    [enc setBuffer:b_pa_sa_src_ offset:0 atIndex:0];
                    [enc setBuffer:b_pa_rec_src_ offset:0 atIndex:1];
                    [enc setBuffer:b_pa_jit_ offset:0 atIndex:2];
                    [enc setBuffer:b_sil_ offset:0 atIndex:3];
                    [enc setBuffer:sa_cur_ offset:0 atIndex:4];
                    [enc setBuffer:pa_cur_ offset:0 atIndex:5];
                    [enc setBuffer:pa_nxt_ offset:0 atIndex:6];
                    [enc setBuffer:b_w_ offset:0 atIndex:7];
                    [enc setBuffer:b_mean_ offset:0 atIndex:8];
                    [enc setBuffer:b_inputs_ offset:in_off atIndex:9];
                    [enc setBytes:&params_ length:sizeof(params_) atIndex:10];
                    [enc dispatchThreads:pa_grid threadsPerThreadgroup:tg256];

                    std::swap(sa_cur_, sa_nxt_);
                    std::swap(pa_cur_, pa_nxt_);

                    if (record_samples) {
                        [enc setComputePipelineState:pso_samp_];
                        [enc setBuffer:pa_cur_ offset:0 atIndex:0];
                        [enc setBuffer:b_node_owner_ offset:0 atIndex:1];
                        [enc setBuffer:b_samples_ offset:0 atIndex:2];
                        [enc setBytes:&params_ length:sizeof(params_) atIndex:3];
                        [enc setBytes:&step_idx length:sizeof(step_idx) atIndex:4];
                        [enc dispatchThreadgroups:red_tgs threadsPerThreadgroup:red_tg];
                    }
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if ([cmd status] != MTLCommandBufferStatusCompleted) return false;
            }
            return true;
        }
    }

    const B1StepSample* samples_ptr() const {
        return b_samples_ ? static_cast<const B1StepSample*>([b_samples_ contents]) : nullptr;
    }

private:
    uint32_t B_;
    Bridge1Config cfg_;
    bool ready_ = false;
    B1GpuParams params_{};

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> lib_ = nil;
    id<MTLComputePipelineState> pso_sa_ = nil;
    id<MTLComputePipelineState> pso_mean_ = nil;
    id<MTLComputePipelineState> pso_pa_ = nil;
    id<MTLComputePipelineState> pso_samp_ = nil;

    id<MTLBuffer> b_pat_masks_ = nil, b_pa_sa_src_ = nil, b_pa_rec_src_ = nil, b_pa_jit_ = nil, b_node_owner_ = nil;
    id<MTLBuffer> b_sa0_ = nil, b_sa1_ = nil, b_pa0_ = nil, b_pa1_ = nil, b_w_ = nil, b_sil_ = nil, b_mean_ = nil;
    id<MTLBuffer> sa_cur_ = nil, sa_nxt_ = nil, pa_cur_ = nil, pa_nxt_ = nil;
    id<MTLBuffer> b_inputs_ = nil, b_samples_ = nil;
    size_t in_cap_ = 0, samp_cap_ = 0;
};

struct B1ArmResult {
    std::string arm;
    double one_hop = 0.0, trans_intact = 0.0, trans_cut_b = 0.0;
    double conv_cut_b = 0.0, div_cut_b = 0.0, rev_cut_b = 0.0, nontrans_margin_cut_b = 0.0;
    double w_aa = 0.0, w_ab = 0.0, w_bc = 0.0, w_ac = 0.0, w_ca = 0.0, w_dg = 0.0, w_ij = 0.0, w_foil = 0.0;
    double idle_mean_pa = 0.0, wta_sparsity = 0.0;
    int n_bursts = 0, n_abc = 0, n_ca = 0, n_dg = 0;
    uint64_t idle_sw = 0, nan_cnt = 0;
};

static B1ArmResult eval_probes_cpu_from_state(const Bridge1State& st, PersistentPool& pool,
                                              const std::string& arm_name,
                                              const B1StepSample* idle_samples, uint32_t stride_B, uint32_t arm_idx,
                                              uint32_t t_idle) {
    B1ArmResult res;
    res.arm = arm_name;
    double pa_sum = 0.0;
    int wta_active = 0, wta_sparse = 0;
    std::vector<int> seq;
    int prev_dom = -1;

    for (uint32_t t = 0; t < t_idle; ++t) {
        const B1StepSample& smp = idle_samples[t * stride_B + arm_idx];
        res.nan_cnt += smp.nan_cnt;
        pa_sum += smp.mean_pa;
        int top1_p = 0; double top1 = -1.0, top2 = -1.0;
        for (int p = 0; p < 9; ++p) {
            double v = smp.ens_act[p];
            if (v > top1) { top2 = top1; top1 = v; top1_p = p; }
            else if (v > top2) top2 = v;
        }
        if (top1 > 0.22) {
            wta_active++;
            if (top1 > 2.2 * std::max(0.01, top2)) wta_sparse++;
            if (top1_p != prev_dom) { seq.push_back(top1_p); prev_dom = top1_p; }
        } else if (top1 < 0.08) {
            prev_dom = -1;
        }
    }

    res.idle_mean_pa = (t_idle > 0) ? (pa_sum / t_idle) : 0.0;
    res.n_bursts = static_cast<int>(seq.size());
    res.wta_sparsity = (wta_active > 0) ? (static_cast<double>(wta_sparse) / wta_active) : 0.0;
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
        if (i + 2 < seq.size() && seq[i] == 0 && seq[i + 1] == 1 && seq[i + 2] == 2) res.n_abc++;
        if (seq[i] == 2 && seq[i + 1] == 0) res.n_ca++;
        if ((seq[i] == 3 && seq[i + 1] == 4) || (seq[i] == 4 && seq[i + 1] == 3)) res.n_dg++;
    }
    res.w_aa = st.mean_w(0, 0); res.w_ab = st.mean_w(0, 1); res.w_bc = st.mean_w(1, 2);
    res.w_ac = st.mean_w(0, 2); res.w_ca = st.mean_w(2, 0);
    res.w_dg = 0.5 * (st.mean_w(3, 4) + st.mean_w(4, 3));
    res.w_ij = 0.5 * (st.mean_w(7, 8) + st.mean_w(8, 7));
    double wf = 0.0; int wfc = 0;
    for (int f : {3, 4, 5, 6, 7, 8}) { wf += st.mean_w(0, f); wfc++; }
    res.w_foil = wf / wfc;

    auto probe_pair = [&](int cue_p, int tgt_p, bool cut_b) -> double {
        Bridge1State cur = st;
        std::fill(cur.pa_silence_mask.begin(), cur.pa_silence_mask.end(), uint8_t{0});
        for (uint32_t t = 0; t < 40; ++t) cur.step_cpu(pool, -1, 0.0f, Bridge1Intervention::FREEZE_PLAST);
        if (cut_b) {
            for (uint32_t i = 0; i < cur.cfg.n_pa; ++i) if (cur.pa_b_proj_mask[i]) cur.pa_silence_mask[i] = 1;
            for (uint32_t nid : cur.ens[1]) cur.pa_silence_mask[nid] = 1;
        }
        Bridge1State sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < 40; ++t) {
            int k = (t < 12) ? cue_p : -1;
            float w = (t < 12) ? 1.0f : 0.0f;
            sp.step_cpu(pool, k, w, Bridge1Intervention::FREEZE_PLAST);
            snp.step_cpu(pool, -1, 0.0f, Bridge1Intervention::FREEZE_PLAST);
            if (t >= 8) { mx_p = std::max(mx_p, sp.ens_act(tgt_p)); mx_np = std::max(mx_np, snp.ens_act(tgt_p)); }
        }
        return mx_p - mx_np;
    };

    double foil_0_intact = 0.0, foil_0_cutb = 0.0;
    for (int f : {3, 4, 5, 6, 7, 8}) { foil_0_intact += probe_pair(0, f, false); foil_0_cutb += probe_pair(0, f, true); }
    foil_0_intact /= 6.0; foil_0_cutb /= 6.0;

    res.one_hop = probe_pair(0, 1, false) - foil_0_intact;
    double ac_intact = probe_pair(0, 2, false);
    double ac_cutb   = probe_pair(0, 2, true);
    res.trans_intact = ac_intact - foil_0_intact;
    res.trans_cut_b  = ac_cutb - foil_0_cutb;
    res.conv_cut_b   = 0.5 * (probe_pair(3, 4, true) + probe_pair(4, 3, true));
    res.div_cut_b    = 0.5 * (probe_pair(7, 8, true) + probe_pair(8, 7, true));
    res.rev_cut_b    = probe_pair(2, 0, true);
    res.nontrans_margin_cut_b = ac_cutb - std::max({res.conv_cut_b, res.div_cut_b, res.rev_cut_b});
    return res;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string out_path = "runs/so05_disc/bridge1_v11_metal_disc.json";
    std::vector<uint64_t> disc_seeds = {4001ULL, 4002ULL, 4003ULL, 4004ULL};
    uint32_t opt_n = 0;
    uint32_t opt_t_idle = 0;
    bool cpu_spotcheck = false;
    bool nonadj_perm = false;

    for (int a = 1; a < argc; ++a) {
        std::string arg = argv[a];
        if (arg == "--out" && a + 1 < argc) out_path = argv[++a];
        else if (arg == "--n" && a + 1 < argc) opt_n = static_cast<uint32_t>(std::stoul(argv[++a]));
        else if (arg == "--t-idle" && a + 1 < argc) opt_t_idle = static_cast<uint32_t>(std::stoul(argv[++a]));
        else if (arg == "--cpu-spotcheck") cpu_spotcheck = true;
        else if (arg == "--nonadj-perm") nonadj_perm = true;
        else if (arg == "--seeds" && a + 1 < argc) {
            disc_seeds.clear();
            std::stringstream ss(argv[++a]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) disc_seeds.push_back(std::stoull(tok));
            }
        }
    }
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());

    PersistentPool pool(default_num_threads(), true);
    const std::array<std::pair<int, int>, 6> premises = {{
        {0, 1}, {3, 5}, {6, 7}, {1, 2}, {4, 5}, {6, 8}
    }};

    std::string cli_args;
    for (int a = 0; a < argc; ++a) {
        if (a > 0) cli_args += " ";
        cli_args += argv[a];
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"EXP-0012 SO-05 Bridge 1 v11 Metal\",\n"
       << "  \"git_sha\": \"8d408dc_plus_metal_v11\",\n"
       << "  \"cli_args\": \"" << cli_args << "\",\n"
       << "  \"nonadj_perm\": " << (nonadj_perm ? "true" : "false") << ",\n"
       << "  \"seeds\": [";
    for (size_t i = 0; i < disc_seeds.size(); ++i) {
        js << disc_seeds[i] << (i + 1 < disc_seeds.size() ? ", " : "");
    }
    js << "],\n";

    // ------------------------------------------------------------------------
    // 1. Strict 1-step deterministic parity & Gate 3 (B=4 vs B=1 + isolation)
    // ------------------------------------------------------------------------
    std::cout << "=== 1. Bridge 1 Metal Parity & Cross-Arm Isolation (N=16384, N=65536) ===\n";
    js << "  \"parity\": [\n";
    bool first_p = true;
    for (uint32_t N : {16384u, 65536u}) {
        Bridge1Config cfg = make_bridge1_config(N);
        Bridge1State proto;
        proto.init(cfg, 4001ULL);

        // Give it 12 steps of cue 0 so all fields (efast, eslow, xstp, q, rec_w) are active
        for (int t = 0; t < 12; ++t) proto.step_cpu(pool, 0, 1.0f);

        Bridge1State cpu_ref = proto;
        cpu_ref.step_cpu(pool, -1, 0.0f, Bridge1Intervention::NONE, true, 30.0f, 20.0f);

        So05Bridge1Metal eng1(proto, 1);
        eng1.upload_arm(0, proto);
        B1StepInput in1{-1, 0.0f, 0u, 1u, 30.0f, 20.0f, 1.0f, 0.0f};
        eng1.run_steps(1, &in1, 1, false);
        Bridge1State gpu1 = proto;
        eng1.download_arm(0, gpu1);

        double max_node_diff = 0.0, max_w_diff = 0.0;
        uint64_t nans = 0;
        for (uint32_t i = 0; i < cfg.n_sa; ++i) {
            max_node_diff = std::max(max_node_diff, std::abs(static_cast<double>(gpu1.sa_a[i]) - cpu_ref.sa_a[i]));
        }
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            double d = 0.0;
            d = std::max(d, std::abs(static_cast<double>(gpu1.pa_a[i]) - cpu_ref.pa_a[i]));
            d = std::max(d, std::abs(static_cast<double>(gpu1.pa_q[i]) - cpu_ref.pa_q[i]));
            d = std::max(d, std::abs(static_cast<double>(gpu1.pa_efast[i]) - cpu_ref.pa_efast[i]));
            d = std::max(d, std::abs(static_cast<double>(gpu1.pa_eslow[i]) - cpu_ref.pa_eslow[i]));
            d = std::max(d, std::abs(static_cast<double>(gpu1.pa_xstp[i]) - cpu_ref.pa_xstp[i]));
            if (!std::isfinite(gpu1.pa_a[i]) || !std::isfinite(gpu1.pa_q[i]) ||
                !std::isfinite(gpu1.pa_efast[i]) || !std::isfinite(gpu1.pa_eslow[i]) || !std::isfinite(gpu1.pa_xstp[i])) nans++;
            max_node_diff = std::max(max_node_diff, d);
        }
        for (size_t e = 0; e < gpu1.pa_rec_w.size(); ++e) {
            if (!std::isfinite(gpu1.pa_rec_w[e])) nans++;
            max_w_diff = std::max(max_w_diff, std::abs(static_cast<double>(gpu1.pa_rec_w[e]) - cpu_ref.pa_rec_w[e]));
        }

        // B=4 vs B=1 bitwise equality + cross-arm isolation
        So05Bridge1Metal eng4(proto, 4);
        for (uint32_t b = 0; b < 4; ++b) eng4.upload_arm(b, proto);
        std::vector<B1StepInput> in4 = {
            {1, 1.0f, 0u, 0u, 0.0f, 0.0f, 0, 0}, // arm 0 perturbed with cue 1
            in1, in1, in1                        // arms 1..3 identical to B=1
        };
        eng4.run_steps(1, in4.data(), 1, false);
        Bridge1State gpu4_arm1 = proto;
        eng4.download_arm(1, gpu4_arm1);

        double b4_vs_b1_diff = 0.0;
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            b4_vs_b1_diff = std::max(b4_vs_b1_diff, std::abs(static_cast<double>(gpu4_arm1.pa_a[i]) - gpu1.pa_a[i]));
            b4_vs_b1_diff = std::max(b4_vs_b1_diff, std::abs(static_cast<double>(gpu4_arm1.pa_q[i]) - gpu1.pa_q[i]));
            b4_vs_b1_diff = std::max(b4_vs_b1_diff, std::abs(static_cast<double>(gpu4_arm1.pa_efast[i]) - gpu1.pa_efast[i]));
            b4_vs_b1_diff = std::max(b4_vs_b1_diff, std::abs(static_cast<double>(gpu4_arm1.pa_eslow[i]) - gpu1.pa_eslow[i]));
            b4_vs_b1_diff = std::max(b4_vs_b1_diff, std::abs(static_cast<double>(gpu4_arm1.pa_xstp[i]) - gpu1.pa_xstp[i]));
        }
        for (size_t e = 0; e < gpu1.pa_rec_w.size(); ++e) {
            b4_vs_b1_diff = std::max(b4_vs_b1_diff, std::abs(static_cast<double>(gpu4_arm1.pa_rec_w[e]) - gpu1.pa_rec_w[e]));
        }

        std::printf("  N=%-5u | max_node_diff=%.3e | max_w_diff=%.3e | B4_vs_B1_isolation=%.3e | nans=%llu\n",
                    N, max_node_diff, max_w_diff, b4_vs_b1_diff, (unsigned long long)nans);
        if (!first_p) js << ",\n";
        first_p = false;
        js << "    {\"N\":" << N << ",\"max_node_diff\":" << std::scientific << max_node_diff
           << ",\"max_w_diff\":" << max_w_diff << ",\"b4_vs_b1_diff\":" << b4_vs_b1_diff
           << std::fixed << ",\"nans\":" << nans << "}";
    }
    js << "\n  ],\n";

    // ------------------------------------------------------------------------
    // 2. Run Bridge 1 Batched GPU (T_idle=2400 match @ N=16384, T_idle=4000 @ N=16384 & N=65536)
    // ------------------------------------------------------------------------
    auto run_b1_gpu_suite = [&](uint32_t N, uint32_t t_idle, const std::string& label, bool run_cpu_bench) {
        Bridge1Config cfg = make_bridge1_config(N);
        auto t_gpu0 = std::chrono::steady_clock::now();
        double gpu_idle_sec = 0.0;

        std::cout << "\n=== " << label << " (N=" << N << ", T_idle=" << t_idle << ", B=4 batched) ===\n";
        js << "  \"" << label << "\": {\n    \"N\": " << N << ", \"t_idle\": " << t_idle << ", \"arms\": [\n";
        bool first_a = true;

        for (size_t si_idx = 0; si_idx < disc_seeds.size(); ++si_idx) {
            uint64_t s = disc_seeds[si_idx];
            Bridge1State st;
            st.init(cfg, s, nonadj_perm);

            // Train on GPU (B=1)
            So05Bridge1Metal eng_tr(st, 1);
            eng_tr.upload_arm(0, st);
            std::vector<B1StepInput> tr_in;
            tr_in.reserve(6 * 6 * 328);
            for (int ep = 0; ep < 6; ++ep) {
                for (const auto& pr : premises) {
                    for (uint32_t t = 0; t < 12; ++t) tr_in.push_back({pr.first, 1.0f, 0u, 0u, 0, 0, 1.0f, 0});
                    for (uint32_t t = 0; t < 4; ++t)  tr_in.push_back({-1, 0.0f, 0u, 0u, 0, 0, 1.0f, 0});
                    for (uint32_t t = 0; t < 12; ++t) tr_in.push_back({pr.second, 1.0f, 0u, 0u, 0, 0, 1.0f, 0});
                    for (uint32_t t = 0; t < 300; ++t) tr_in.push_back({-1, 0.0f, static_cast<uint32_t>(Bridge1Intervention::ELAPSED_PASSIVE), 0u, 0, 0, 1.0f, 0});
                }
            }
            eng_tr.run_steps(static_cast<uint32_t>(tr_in.size()), tr_in.data(), 256, false);
            eng_tr.download_arm(0, st);

            // Evaluate NO_IDLE directly
            B1StepSample zero_samp{};
            B1ArmResult r_no = eval_probes_cpu_from_state(st, pool, "NO_IDLE", &zero_samp, 1, 0, 0);

            // Batched B=3 idle arms: [ELAPSED_PASSIVE, SHAM_IDLE, INTACT_IDLE]
            So05Bridge1Metal eng_id(st, 3);
            for (uint32_t b = 0; b < 3; ++b) eng_id.upload_arm(b, st);

            std::vector<B1StepInput> id_in(t_idle * 3);
            Rng brng(s ^ 0xBEEF2D00ULL);
            bool bump_on = false;
            int bump_rem = 0;
            float bcx = 0.0f, bcy = 0.0f;
            for (uint32_t t = 0; t < t_idle; ++t) {
                if (t % 100 == 10) {
                    bcx = brng.uniform_f(0.0f, static_cast<float>(cfg.w_pa));
                    bcy = brng.uniform_f(0.0f, static_cast<float>(cfg.h_pa));
                    bump_on = true; bump_rem = 10;
                }
                if (bump_rem > 0) bump_rem--; else bump_on = false;

                id_in[t * 3 + 0] = {-1, 0.0f, static_cast<uint32_t>(Bridge1Intervention::ELAPSED_PASSIVE), bump_on ? 1u : 0u, bcx, bcy, 1.0f, 0};
                id_in[t * 3 + 1] = {-1, 0.0f, static_cast<uint32_t>(Bridge1Intervention::SHAM_IDLE),       bump_on ? 1u : 0u, bcx, bcy, 1.0f, 0};
                id_in[t * 3 + 2] = {-1, 0.0f, static_cast<uint32_t>(Bridge1Intervention::NONE),            bump_on ? 1u : 0u, bcx, bcy, 1.0f, 0};
            }

            auto ti0 = std::chrono::steady_clock::now();
            eng_id.run_steps(t_idle, id_in.data(), 128, true);
            gpu_idle_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - ti0).count();

            const B1StepSample* samps = eng_id.samples_ptr();
            Bridge1State st_pas = st, st_shm = st, st_int = st;
            eng_id.download_arm(0, st_pas);
            eng_id.download_arm(1, st_shm);
            eng_id.download_arm(2, st_int);

            B1ArmResult r_pas = eval_probes_cpu_from_state(st_pas, pool, "ELAPSED_PASSIVE", samps, 3, 0, t_idle);
            B1ArmResult r_shm = eval_probes_cpu_from_state(st_shm, pool, "SHAM_IDLE",       samps, 3, 1, t_idle);
            B1ArmResult r_int = eval_probes_cpu_from_state(st_int, pool, "INTACT_IDLE",     samps, 3, 2, t_idle);
            double sham_dose_ratio = (r_int.idle_mean_pa > 1e-9) ? (r_shm.idle_mean_pa / r_int.idle_mean_pa) : 0.0;
            std::printf("  [seed=%llu sham_dose_ratio=%.3f (sham_pa=%.4f / intact_pa=%.4f)]\n",
                        (unsigned long long)s, sham_dose_ratio, r_shm.idle_mean_pa, r_int.idle_mean_pa);

            if (cpu_spotcheck && si_idx < 2) {
                Bridge1State cpu_st;
                cpu_st.init(cfg, s, nonadj_perm);
                for (int ep = 0; ep < 6; ++ep) {
                    for (const auto& pr : premises) {
                        for (uint32_t t = 0; t < 12; ++t) cpu_st.step_cpu(pool, pr.first, 1.0f);
                        for (uint32_t t = 0; t < 4; ++t)  cpu_st.step_cpu(pool, -1, 0.0f);
                        for (uint32_t t = 0; t < 12; ++t) cpu_st.step_cpu(pool, pr.second, 1.0f);
                        for (uint32_t t = 0; t < 300; ++t) cpu_st.step_cpu(pool, -1, 0.0f, Bridge1Intervention::ELAPSED_PASSIVE);
                    }
                }
                std::vector<B1StepSample> cpu_samps(t_idle);
                for (uint32_t t = 0; t < t_idle; ++t) {
                    const auto& inp = id_in[t * 3 + 2];
                    cpu_st.step_cpu(pool, -1, 0.0f, Bridge1Intervention::NONE, inp.has_bump != 0, inp.bump_cx, inp.bump_cy);
                    for (int p = 0; p < 9; ++p) cpu_samps[t].ens_act[p] = static_cast<float>(cpu_st.ens_act(p));
                    double pa_m = 0.0; for (uint32_t i = 0; i < cfg.n_pa; ++i) pa_m += cpu_st.pa_a[i];
                    cpu_samps[t].mean_pa = static_cast<float>(pa_m / cfg.n_pa);
                }
                B1ArmResult r_cpu = eval_probes_cpu_from_state(cpu_st, pool, "CPU_INTACT_SPOTCHECK", cpu_samps.data(), 1, 0, t_idle);
                std::printf("  [CPU_SPOTCHECK seed=%llu] cpu_cutB=%.4f vs gpu_cutB=%.4f (diff=%.4f) | cpu_nt=%.4f vs gpu_nt=%.4f | cpu_ABC=%d vs gpu_ABC=%d\n",
                            (unsigned long long)s, r_cpu.trans_cut_b, r_int.trans_cut_b,
                            std::abs(r_cpu.trans_cut_b - r_int.trans_cut_b),
                            r_cpu.nontrans_margin_cut_b, r_int.nontrans_margin_cut_b, r_cpu.n_abc, r_int.n_abc);
            }

            for (const auto& r : {r_no, r_pas, r_shm, r_int}) {
                std::printf("  seed=%llu %-15s | 1hop=%.4f trans=%.4f cutB=%.4f | conv=%.4f div=%.4f rev=%.4f nt=%.4f | wAA=%.4f wAB=%.4f wAC=%.4f wF=%.4f | bursts=%d(ABC=%d) wta=%.2f pa=%.4f nan=%llu\n",
                            (unsigned long long)s, r.arm.c_str(),
                            r.one_hop, r.trans_intact, r.trans_cut_b,
                            r.conv_cut_b, r.div_cut_b, r.rev_cut_b, r.nontrans_margin_cut_b,
                            r.w_aa, r.w_ab, r.w_ac, r.w_foil,
                            r.n_bursts, r.n_abc, r.wta_sparsity, r.idle_mean_pa, (unsigned long long)r.nan_cnt);
                if (!first_a) js << ",\n";
                first_a = false;
                js << "      {\"seed\":" << s << ",\"arm\":\"" << r.arm << "\""
                   << ",\"one_hop\":" << r.one_hop << ",\"trans_intact\":" << r.trans_intact << ",\"trans_cut_b\":" << r.trans_cut_b
                   << ",\"conv_cut_b\":" << r.conv_cut_b << ",\"div_cut_b\":" << r.div_cut_b << ",\"rev_cut_b\":" << r.rev_cut_b
                   << ",\"nontrans_margin_cut_b\":" << r.nontrans_margin_cut_b
                   << ",\"w_aa\":" << r.w_aa << ",\"w_ab\":" << r.w_ab << ",\"w_bc\":" << r.w_bc << ",\"w_ac\":" << r.w_ac
                   << ",\"w_ca\":" << r.w_ca << ",\"w_dg\":" << r.w_dg << ",\"w_ij\":" << r.w_ij << ",\"w_foil\":" << r.w_foil
                   << ",\"n_bursts\":" << r.n_bursts << ",\"n_abc\":" << r.n_abc << ",\"n_ca\":" << r.n_ca << ",\"n_dg\":" << r.n_dg
                   << ",\"wta_sparsity\":" << r.wta_sparsity << ",\"idle_mean_pa\":" << r.idle_mean_pa << ",\"nan_cnt\":" << r.nan_cnt << "}";
            }
        }
        double gpu_total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gpu0).count();

        double cpu_idle_1seed_3arms = 0.0;
        if (run_cpu_bench) {
            Bridge1State st; st.init(cfg, 4001ULL);
            auto tc0 = std::chrono::steady_clock::now();
            for (int arm = 0; arm < 3; ++arm) {
                Bridge1State cur = st;
                Bridge1Intervention iv = (arm == 0) ? Bridge1Intervention::ELAPSED_PASSIVE :
                                         (arm == 1) ? Bridge1Intervention::SHAM_IDLE : Bridge1Intervention::NONE;
                for (uint32_t t = 0; t < t_idle; ++t) cur.step_cpu(pool, -1, 0.0f, iv, (t % 100 >= 10 && t % 100 < 20), 30.0f, 20.0f);
            }
            cpu_idle_1seed_3arms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        }
        double gpu_idle_per_seed = gpu_idle_sec / disc_seeds.size();
        double idle_speedup = (cpu_idle_1seed_3arms > 0.0) ? (cpu_idle_1seed_3arms / std::max(1e-9, gpu_idle_per_seed)) : 0.0;
        std::printf("  [Timing %s] GPU total(4 seeds)=%.2fs | GPU idle/seed=%.2fs | CPU 18T idle/seed=%.2fs | Idle Speedup=%.2fx\n",
                    label.c_str(), gpu_total_sec, gpu_idle_per_seed, cpu_idle_1seed_3arms, idle_speedup);

        js << "\n    ],\n    \"gpu_total_sec\": " << gpu_total_sec
           << ", \"gpu_idle_per_seed_sec\": " << gpu_idle_per_seed
           << ", \"cpu_18t_idle_per_seed_sec\": " << cpu_idle_1seed_3arms
           << ", \"idle_speedup\": " << idle_speedup << "\n  }";
    };

    if (opt_n != 0) {
        uint32_t tid = (opt_t_idle != 0) ? opt_t_idle : ((opt_n == 65536) ? 4000u : 2400u);
        std::string lbl = "N" + std::to_string(opt_n) + "_T" + std::to_string(tid) + (nonadj_perm ? "_nonadj" : "");
        run_b1_gpu_suite(opt_n, tid, lbl, false);
        js << "\n";
    } else {
        run_b1_gpu_suite(16384, (opt_t_idle != 0) ? opt_t_idle : 2400, "N16384_T2400_match", true);  js << ",\n";
        run_b1_gpu_suite(16384, (opt_t_idle != 0) ? opt_t_idle : 4000, "N16384_T4000",       false); js << ",\n";
        run_b1_gpu_suite(65536, (opt_t_idle != 0) ? opt_t_idle : 4000, "N65536_T4000",       true);  js << "\n";
    }

    js << "}\n";
    std::ofstream ofs(out_path);
    ofs << js.str();
    ofs.close();
    std::cout << "\nSaved JSON to " << out_path << "\n";
    return 0;
}
