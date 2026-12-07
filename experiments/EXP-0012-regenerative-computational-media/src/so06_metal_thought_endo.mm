#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "so06_thought_endo.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef GIT_SHA
#define GIT_SHA "unknown"
#endif

namespace exp0012 {

struct alignas(16) EndoMetalParams {
    uint32_t n_sa;
    uint32_t w_pa;
    uint32_t h_pa;
    uint32_t n_pa;

    uint32_t k_sa_to_a;
    uint32_t k_rec_a;
    uint32_t num_tg_a;
    int32_t  sens_pat;

    float sens_weight;
    float sens_gain;
    float w_init;
    float w_max;

    float w_max_fast;
    float w_max_cons;
    float w_max_hebb;
    float tag_th;

    float k_cons;
    float w_budget_fast;
    float w_prot_leak_fast;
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
    float ltd_rate;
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
    float loc_exc_gain;

    float endo_rebound_gain;
    float endo_noise_gain;
    float h_recov;
    float h_deplete;

    float sham_endo_scale;
    uint32_t cut_endo;
    uint32_t cut_inter;
    uint32_t freeze_plast;

    uint32_t has_sens;
    uint32_t iv_sham;
    uint32_t _pad0;
    uint32_t _pad1;
};

static const char* kEndoMetalSource = R"(
#include <metal_stdlib>
using namespace metal;

struct EndoMetalParams {
    uint n_sa;
    uint w_pa;
    uint h_pa;
    uint n_pa;

    uint k_sa_to_a;
    uint k_rec_a;
    uint num_tg_a;
    int  sens_pat;

    float sens_weight;
    float sens_gain;
    float w_init;
    float w_max;

    float w_max_fast;
    float w_max_cons;
    float w_max_hebb;
    float tag_th;

    float k_cons;
    float w_budget_fast;
    float w_prot_leak_fast;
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
    float ltd_rate;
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
    float loc_exc_gain;

    float endo_rebound_gain;
    float endo_noise_gain;
    float h_recov;
    float h_deplete;

    float sham_endo_scale;
    uint cut_endo;
    uint cut_inter;
    uint freeze_plast;

    uint has_sens;
    uint iv_sham;
    uint _pad0;
    uint _pad1;
};

kernel void endo_reduce_sum_a(
    device const float* pa_a [[buffer(0)]],
    device float* partial_sums [[buffer(1)]],
    constant EndoMetalParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sdata[256];
    float v = (tid < p.n_pa) ? pa_a[tid] : 0.0f;
    sdata[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) partial_sums[tgid] = sdata[0];
}

kernel void endo_finalize_inh_and_sa(
    device const float* partial_sums [[buffer(0)]],
    device float* global_inh_buf [[buffer(1)]],
    device const float* sa_a [[buffer(2)]],
    device float* sa_a_n [[buffer(3)]],
    device const float* pat_masks [[buffer(4)]],
    constant EndoMetalParams& p [[buffer(5)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sdata[256];
    float acc = 0.0f;
    for (uint idx = lid; idx < p.num_tg_a; idx += tg_size) {
        acc += partial_sums[idx];
    }
    sdata[lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) {
        global_inh_buf[0] = p.g_inh * (sdata[0] / float(p.n_pa));
        global_inh_buf[1] = sdata[0] / float(p.n_pa);
    }
    for (uint i = lid; i < p.n_sa; i += tg_size) {
        float drive = (p.has_sens != 0) ? (p.sens_weight * pat_masks[uint(p.sens_pat) * p.n_sa + i]) : 0.0f;
        sa_a_n[i] = clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
    }
}

kernel void endo_step_pa(
    constant EndoMetalParams& c [[buffer(0)]],
    device const float* global_inh_buf [[buffer(1)]],
    device const float* sa_a [[buffer(2)]],
    device const float* pa_a [[buffer(3)]],
    device const float* pa_q [[buffer(4)]],
    device const float* pa_efast [[buffer(5)]],
    device const float* pa_eslow [[buffer(6)]],
    device const float* pa_xstp [[buffer(7)]],
    device const float* pa_h [[buffer(8)]],
    device const float* pa_jit [[buffer(9)]],
    device uint* pa_chaos [[buffer(10)]],
    device const uchar* pa_silence_mask [[buffer(11)]],
    device const uint* pa_sa_src [[buffer(12)]],
    device const uint* pa_rec_src [[buffer(13)]],
    device float* pa_rec_w [[buffer(14)]],
    device float* pa_rec_w_fast [[buffer(15)]],
    device float* pa_rec_w_cons [[buffer(16)]],
    device float* pa_a_n [[buffer(17)]],
    device float* pa_q_n [[buffer(18)]],
    device float* pa_efast_n [[buffer(19)]],
    device float* pa_eslow_n [[buffer(20)]],
    device float* pa_xstp_n [[buffer(21)]],
    device float* pa_h_n [[buffer(22)]],
    device atomic_uint* nan_flag [[buffer(23)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= c.n_pa) return;

    const float global_inh = global_inh_buf[0];
    const float jit = pa_jit[i];

    float sa_sum = 0.0f;
    const uint s_base = i * c.k_sa_to_a;
    for (uint k = 0; k < c.k_sa_to_a; ++k) {
        sa_sum += sa_a[pa_sa_src[s_base + k]];
    }
    const float coinc = c.sens_gain * max(0.0f, (sa_sum / float(c.k_sa_to_a)) - 0.18f);

    float rec_drive = 0.0f;
    float intra_a = 0.0f;
    const uint r_base = i * c.k_rec_a;
    if (c.cut_inter == 0) {
        for (uint k = 0; k < c.k_rec_a; ++k) {
            uint e = r_base + k;
            uint j = pa_rec_src[e];
            float w = pa_rec_w[e];
            float xj = pa_xstp[j];
            rec_drive += w * (xj * pa_efast[j]);
            intra_a   += w * (xj * pa_a[j]);
        }
    }

    const float kKern[5][5] = {
        {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f},
        {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
        {0.1353353f, 0.6065307f, 0.0000000f, 0.6065307f, 0.1353353f},
        {0.0820850f, 0.3678794f, 0.6065307f, 0.3678794f, 0.0820850f},
        {0.0183156f, 0.0820850f, 0.1353353f, 0.0820850f, 0.0183156f}
    };
    const float kKernSum = 5.2830658f;
    float loc_exc = 0.0f;
    float h_nbr_sum = 0.0f;
    int x0 = int(i % c.w_pa);
    int y0 = int(i / c.w_pa);
    int iw = int(c.w_pa);
    int ih = int(c.h_pa);
    for (int dy = -2; dy <= 2; ++dy) {
        int y = (y0 + dy + ih) % ih;
        uint row = uint(y) * c.w_pa;
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int x = (x0 + dx + iw) % iw;
            uint nb = row + uint(x);
            loc_exc += kKern[dy + 2][dx + 2] * pa_xstp[nb] * pa_a[nb];
            if (abs(dx) + abs(dy) == 1) h_nbr_sum += pa_h[nb];
        }
    }
    loc_exc = c.loc_exc_gain * (loc_exc / kKernSum);
    float h_loc = 0.75f * pa_h[i] + 0.25f * (0.25f * h_nbr_sum);

    float endo_in = 0.0f;
    uint cs = pa_chaos[i];
    cs ^= cs << 13;
    cs ^= cs >> 17;
    cs ^= cs << 5;
    pa_chaos[i] = cs;
    float u01 = float(cs & 0xFFFFFFu) / 16777216.0f;
    if (c.cut_endo == 0 && c.has_sens == 0) {
        float sc = (c.iv_sham != 0) ? c.sham_endo_scale : 1.0f;
        float h2 = h_loc * h_loc;
        float h_pow = h2 * h2 * h2;
        endo_in = sc * h_pow * (c.endo_rebound_gain + c.endo_noise_gain * u01);
    }

    float u = pa_a[i];
    float fat_q = pa_q[i];
    float fat_term = c.fat_gain * fat_q * fat_q;
    float drive = jit * (coinc + endo_in + loc_exc + c.rec_drive_gain * rec_drive + c.intra_gain * intra_a
                         - global_inh - fat_term);
    float th = c.fire_th * jit;
    float fire = (drive > th) ? (tanh(3.5f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

    float un = clamp(0.70f * u + 0.30f * fire, 0.0f, 0.85f);
    if (pa_silence_mask[i] != 0) un = 0.0f;
    float qn = clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * max(0.0f, u - c.fat_th), 0.0f, 1.0f);
    float hn = clamp(h_loc + c.h_recov * jit * (1.0f - h_loc) - c.h_deplete * u * h_loc, 0.0f, 1.0f);

    float act_exc = max(0.0f, u - c.e_act_th);
    float efn = clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
    float esn = clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
    float xn  = clamp(pa_xstp[i] + c.stp_recov * (1.0f - pa_xstp[i]) - c.stp_u * u * pa_xstp[i], 0.05f, 1.0f);

    pa_a_n[i] = un;
    pa_q_n[i] = qn;
    pa_h_n[i] = hn;
    pa_efast_n[i] = efn;
    pa_eslow_n[i] = esn;
    pa_xstp_n[i] = xn;

    if (c.freeze_plast == 0) {
        float post_exc = max(0.0f, un - c.post_plast_th);
        float wf_sum = 0.0f;
        for (uint k = 0; k < c.k_rec_a; ++k) {
            uint e = r_base + k;
            uint j = pa_rec_src[e];
            float wf = pa_rec_w_fast[e];
            float wc = pa_rec_w_cons[e];
            float w = wf + wc;
            float dwf = -c.w_decay * (wf - c.w_init);
            if (post_exc > 0.0f) {
                if (pa_a[j] >= c.pre_quiet_th) {
                    float pre_co = max(0.0f, pa_a[j] - c.pre_quiet_th);
                    dwf += c.eta_hebb * pre_co * post_exc * max(0.0f, c.w_max_hebb - w);
                } else {
                    float ef = pa_efast[j];
                    float es = max(0.0f, pa_eslow[j] - c.e_slow_floor);
                    if (ef > 0.08f) dwf += c.eta_fast * ef * post_exc * (c.w_max - w);
                    if (es > 0.0f)  dwf += c.eta_slow * es * post_exc * (c.w_max - w);
                }
                if (w < c.tag_th) {
                    dwf -= c.ltd_rate * post_exc * wf;
                }
            }
            wf = clamp(wf + dwf, 0.0f, c.w_max_fast);
            if (wf > c.tag_th) {
                float dcons = c.k_cons * (wf - c.tag_th) * max(0.0f, c.w_max_cons - wc);
                wc = clamp(wc + dcons, 0.0f, c.w_max_cons);
                wf = max(0.0f, wf - dcons);
            }
            if (!isfinite(wf) || !isfinite(wc)) {
                atomic_fetch_add_explicit(nan_flag, 1u, memory_order_relaxed);
            }
            pa_rec_w_fast[e] = wf;
            pa_rec_w_cons[e] = wc;
            wf_sum += wf;
        }
        if (wf_sum > c.w_budget_fast && wf_sum > 1e-6f) {
            float prot_f = 0.0f;
            float soft_f = 0.0f;
            for (uint k = 0; k < c.k_rec_a; ++k) {
                uint e = r_base + k;
                float sf = (pa_rec_w_cons[e] + pa_rec_w_fast[e] > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                prot_f += pa_rec_w_fast[e] * (1.0f - sf);
                soft_f += pa_rec_w_fast[e] * sf;
            }
            if (prot_f < c.w_budget_fast && soft_f > 1e-6f) {
                float sc_soft = (c.w_budget_fast - prot_f) / soft_f;
                for (uint k = 0; k < c.k_rec_a; ++k) {
                    uint e = r_base + k;
                    float sf = (pa_rec_w_cons[e] + pa_rec_w_fast[e] > c.tag_th) ? c.w_prot_leak_fast : 1.0f;
                    pa_rec_w_fast[e] *= ((1.0f - sf) + sc_soft * sf);
                }
            } else {
                float sc = c.w_budget_fast / wf_sum;
                for (uint k = 0; k < c.k_rec_a; ++k) {
                    pa_rec_w_fast[r_base + k] *= sc;
                }
            }
        }
        for (uint k = 0; k < c.k_rec_a; ++k) {
            uint e = r_base + k;
            pa_rec_w[e] = clamp(pa_rec_w_cons[e] + pa_rec_w_fast[e], 0.0f, c.w_max);
        }
    }
}

kernel void endo_sample_step(
    device const float* pa_a [[buffer(0)]],
    device const int* node_owner [[buffer(1)]],
    device atomic_uint* sample_out [[buffer(2)]],
    constant uint& n_pa [[buffer(3)]],
    constant uint& base_idx [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup uint local_bins[10];
    if (lid < 10) local_bins[lid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n_pa) {
        uint qv = uint(pa_a[tid] * 4096.0f + 0.5f);
        atomic_fetch_add_explicit((threadgroup atomic_uint*)&local_bins[9], qv, memory_order_relaxed);
        int ow = node_owner[tid];
        if (ow >= 0 && ow < 9) {
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&local_bins[ow], qv, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 10) {
        uint v = local_bins[lid];
        if (v != 0u) atomic_fetch_add_explicit(&sample_out[base_idx + lid], v, memory_order_relaxed);
    }
}
)";

class EndoMetalEngine {
public:
    EndoMetalEngine(const EndoThoughtConfig& c) : cfg_(c) {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) { err_ = "No Metal device"; return; }
            queue_ = [device_ newCommandQueue];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            NSError* error = nil;
            NSString* src = [NSString stringWithUTF8String:kEndoMetalSource];
            id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:opts error:&error];
            if (!lib) {
                err_ = error ? [[error localizedDescription] UTF8String] : "Metal compile failed";
                return;
            }
            auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
                if (!fn) { err_ = std::string("Missing fn: ") + name; return nil; }
                NSError* pe = nil;
                id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&pe];
                if (!pso) err_ = pe ? [[pe localizedDescription] UTF8String] : "PSO failed";
                return pso;
            };
            pso_reduce_ = mk("endo_reduce_sum_a");
            pso_inh_sa_ = mk("endo_finalize_inh_and_sa");
            pso_step_pa_ = mk("endo_step_pa");
            pso_sample_ = mk("endo_sample_step");
            if (!pso_reduce_ || !pso_inh_sa_ || !pso_step_pa_ || !pso_sample_) return;

            num_tg_a_ = (c.n_pa + 255u) / 256u;
            size_t n_sa_bytes = c.n_sa * sizeof(float);
            size_t n_pa_bytes = c.n_pa * sizeof(float);
            size_t n_rec_bytes = size_t(c.n_pa) * c.k_rec_a * sizeof(float);

            auto alloc = [&](size_t bytes) -> id<MTLBuffer> {
                return [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            };
            buf_pat_masks_ = alloc(EndoThoughtState::K * n_sa_bytes);
            buf_sa_a_ = alloc(n_sa_bytes);
            buf_sa_a_n_ = alloc(n_sa_bytes);
            buf_pa_a_ = alloc(n_pa_bytes);
            buf_pa_a_n_ = alloc(n_pa_bytes);
            buf_pa_q_ = alloc(n_pa_bytes);
            buf_pa_q_n_ = alloc(n_pa_bytes);
            buf_pa_efast_ = alloc(n_pa_bytes);
            buf_pa_efast_n_ = alloc(n_pa_bytes);
            buf_pa_eslow_ = alloc(n_pa_bytes);
            buf_pa_eslow_n_ = alloc(n_pa_bytes);
            buf_pa_xstp_ = alloc(n_pa_bytes);
            buf_pa_xstp_n_ = alloc(n_pa_bytes);
            buf_pa_h_ = alloc(n_pa_bytes);
            buf_pa_h_n_ = alloc(n_pa_bytes);
            buf_pa_jit_ = alloc(n_pa_bytes);
            buf_pa_chaos_ = alloc(c.n_pa * sizeof(uint32_t));
            buf_pa_silence_mask_ = alloc(c.n_pa * sizeof(uint8_t));
            buf_pa_sa_src_ = alloc(size_t(c.n_pa) * c.k_sa_to_a * sizeof(uint32_t));
            buf_pa_rec_src_ = alloc(size_t(c.n_pa) * c.k_rec_a * sizeof(uint32_t));
            buf_pa_rec_w_ = alloc(n_rec_bytes);
            buf_pa_rec_w_fast_ = alloc(n_rec_bytes);
            buf_pa_rec_w_cons_ = alloc(n_rec_bytes);
            buf_partial_ = alloc(num_tg_a_ * sizeof(float));
            buf_inh_ = alloc(2 * sizeof(float));
            buf_nan_ = alloc(sizeof(uint32_t));
            buf_owner_ = alloc(c.n_pa * sizeof(int32_t));
            buf_samples_ = alloc(2048 * 10 * sizeof(uint32_t));
            ready_ = true;
        }
    }

    bool ready() const { return ready_; }
    const std::string& error() const { return err_; }
    std::string device_name() const { return device_ ? [[device_ name] UTF8String] : ""; }

    void upload(const EndoThoughtState& st) {
        for (int p = 0; p < EndoThoughtState::K; ++p) {
            std::memcpy(static_cast<float*>([buf_pat_masks_ contents]) + size_t(p) * cfg_.n_sa,
                        st.pat_masks[p].data(), cfg_.n_sa * sizeof(float));
        }
        std::memcpy([buf_sa_a_ contents], st.sa_a.data(), cfg_.n_sa * sizeof(float));
        std::memcpy([buf_pa_a_ contents], st.pa_a.data(), cfg_.n_pa * sizeof(float));
        std::memcpy([buf_pa_q_ contents], st.pa_q.data(), cfg_.n_pa * sizeof(float));
        std::memcpy([buf_pa_efast_ contents], st.pa_efast.data(), cfg_.n_pa * sizeof(float));
        std::memcpy([buf_pa_eslow_ contents], st.pa_eslow.data(), cfg_.n_pa * sizeof(float));
        std::memcpy([buf_pa_xstp_ contents], st.pa_xstp.data(), cfg_.n_pa * sizeof(float));
        std::memcpy([buf_pa_h_ contents], st.pa_h.data(), cfg_.n_pa * sizeof(float));
        std::memcpy([buf_pa_jit_ contents], st.pa_jit.data(), cfg_.n_pa * sizeof(float));
        std::memcpy([buf_pa_chaos_ contents], st.pa_chaos.data(), cfg_.n_pa * sizeof(uint32_t));
        std::memcpy([buf_pa_silence_mask_ contents], st.pa_silence_mask.data(), cfg_.n_pa * sizeof(uint8_t));
        std::memcpy([buf_pa_sa_src_ contents], st.pa_sa_src.data(), size_t(cfg_.n_pa) * cfg_.k_sa_to_a * sizeof(uint32_t));
        std::memcpy([buf_pa_rec_src_ contents], st.pa_rec_src.data(), size_t(cfg_.n_pa) * cfg_.k_rec_a * sizeof(uint32_t));
        std::memcpy([buf_pa_rec_w_ contents], st.pa_rec_w.data(), size_t(cfg_.n_pa) * cfg_.k_rec_a * sizeof(float));
        std::memcpy([buf_pa_rec_w_fast_ contents], st.pa_rec_w_fast.data(), size_t(cfg_.n_pa) * cfg_.k_rec_a * sizeof(float));
        std::memcpy([buf_pa_rec_w_cons_ contents], st.pa_rec_w_cons.data(), size_t(cfg_.n_pa) * cfg_.k_rec_a * sizeof(float));
        std::memcpy([buf_owner_ contents], st.node_owner.data(), cfg_.n_pa * sizeof(int32_t));
        *static_cast<uint32_t*>([buf_nan_ contents]) = 0u;
    }

    void upload_silence_mask(const std::vector<uint8_t>& mask) {
        std::memcpy([buf_pa_silence_mask_ contents], mask.data(), cfg_.n_pa * sizeof(uint8_t));
    }

    void download_state(EndoThoughtState& st) const {
        std::memcpy(st.sa_a.data(), [buf_sa_a_ contents], cfg_.n_sa * sizeof(float));
        std::memcpy(st.pa_a.data(), [buf_pa_a_ contents], cfg_.n_pa * sizeof(float));
        std::memcpy(st.pa_q.data(), [buf_pa_q_ contents], cfg_.n_pa * sizeof(float));
        std::memcpy(st.pa_efast.data(), [buf_pa_efast_ contents], cfg_.n_pa * sizeof(float));
        std::memcpy(st.pa_eslow.data(), [buf_pa_eslow_ contents], cfg_.n_pa * sizeof(float));
        std::memcpy(st.pa_xstp.data(), [buf_pa_xstp_ contents], cfg_.n_pa * sizeof(float));
        std::memcpy(st.pa_h.data(), [buf_pa_h_ contents], cfg_.n_pa * sizeof(float));
        std::memcpy(st.pa_chaos.data(), [buf_pa_chaos_ contents], cfg_.n_pa * sizeof(uint32_t));
        std::memcpy(st.pa_rec_w.data(), [buf_pa_rec_w_ contents], size_t(cfg_.n_pa) * cfg_.k_rec_a * sizeof(float));
        std::memcpy(st.pa_rec_w_fast.data(), [buf_pa_rec_w_fast_ contents], size_t(cfg_.n_pa) * cfg_.k_rec_a * sizeof(float));
        std::memcpy(st.pa_rec_w_cons.data(), [buf_pa_rec_w_cons_ contents], size_t(cfg_.n_pa) * cfg_.k_rec_a * sizeof(float));
    }

    const float* pa_a_ptr() const { return static_cast<const float*>([buf_pa_a_ contents]); }
    bool nan_ok() const { return *static_cast<const uint32_t*>([buf_nan_ contents]) == 0u; }

    EndoMetalParams make_params(int sens_pat, float sens_weight, EndoThoughtIntervention iv, bool enable_endo) const {
        EndoMetalParams p{};
        p.n_sa = cfg_.n_sa; p.w_pa = cfg_.w_pa; p.h_pa = cfg_.h_pa; p.n_pa = cfg_.n_pa;
        p.k_sa_to_a = cfg_.k_sa_to_a; p.k_rec_a = cfg_.k_rec_a; p.num_tg_a = num_tg_a_;
        p.sens_pat = sens_pat; p.sens_weight = sens_weight;
        p.sens_gain = cfg_.sens_gain; p.w_init = cfg_.w_init; p.w_max = cfg_.w_max;
        p.w_max_fast = cfg_.w_max_fast; p.w_max_cons = cfg_.w_max_cons; p.w_max_hebb = cfg_.w_max_hebb;
        p.tag_th = cfg_.tag_th; p.k_cons = cfg_.k_cons; p.w_budget_fast = cfg_.w_budget_fast;
        p.w_prot_leak_fast = cfg_.w_prot_leak_fast; p.e_act_th = cfg_.e_act_th;
        p.e_fast_decay = cfg_.e_fast_decay; p.e_fast_rate = cfg_.e_fast_rate;
        p.e_slow_decay = cfg_.e_slow_decay; p.e_slow_rate = cfg_.e_slow_rate;
        p.e_slow_floor = cfg_.e_slow_floor; p.post_plast_th = cfg_.post_plast_th;
        p.pre_quiet_th = cfg_.pre_quiet_th; p.eta_hebb = cfg_.eta_hebb;
        p.eta_fast = cfg_.eta_fast; p.eta_slow = cfg_.eta_slow; p.ltd_rate = cfg_.ltd_rate;
        p.w_decay = cfg_.w_decay; p.fire_th = cfg_.fire_th; p.intra_gain = cfg_.intra_gain;
        p.rec_drive_gain = cfg_.rec_drive_gain; p.g_inh = cfg_.g_inh; p.div_norm = cfg_.div_norm;
        p.fat_gain = cfg_.fat_gain; p.fat_rate = cfg_.fat_rate; p.fat_recov = cfg_.fat_recov;
        p.fat_th = cfg_.fat_th; p.stp_u = cfg_.stp_u; p.stp_recov = cfg_.stp_recov;
        p.loc_exc_gain = cfg_.loc_exc_gain; p.endo_rebound_gain = cfg_.endo_rebound_gain;
        p.endo_noise_gain = cfg_.endo_noise_gain; p.h_recov = cfg_.h_recov;
        p.h_deplete = cfg_.h_deplete; p.sham_endo_scale = cfg_.sham_endo_scale;
        p.cut_endo = (iv == EndoThoughtIntervention::ELAPSED_PASSIVE || !enable_endo) ? 1u : 0u;
        p.cut_inter = (iv == EndoThoughtIntervention::SHAM_IDLE) ? 1u : 0u;
        p.freeze_plast = (iv == EndoThoughtIntervention::ELAPSED_PASSIVE || iv == EndoThoughtIntervention::FREEZE_PLAST) ? 1u : 0u;
        p.has_sens = (sens_pat >= 0 && sens_pat < EndoThoughtState::K && sens_weight != 0.0f) ? 1u : 0u;
        p.iv_sham = (iv == EndoThoughtIntervention::SHAM_IDLE) ? 1u : 0u;
        return p;
    }

    void encode_step(id<MTLCommandBuffer> cb, const EndoMetalParams& p, uint64_t& sensory_writes) {
        if (p.has_sens != 0) sensory_writes++;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:pso_reduce_];
        [enc setBuffer:buf_pa_a_ offset:0 atIndex:0];
        [enc setBuffer:buf_partial_ offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(num_tg_a_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_inh_sa_];
        [enc setBuffer:buf_partial_ offset:0 atIndex:0];
        [enc setBuffer:buf_inh_ offset:0 atIndex:1];
        [enc setBuffer:buf_sa_a_ offset:0 atIndex:2];
        [enc setBuffer:buf_sa_a_n_ offset:0 atIndex:3];
        [enc setBuffer:buf_pat_masks_ offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_step_pa_];
        [enc setBytes:&p length:sizeof(p) atIndex:0];
        [enc setBuffer:buf_inh_ offset:0 atIndex:1];
        [enc setBuffer:buf_sa_a_ offset:0 atIndex:2];
        [enc setBuffer:buf_pa_a_ offset:0 atIndex:3];
        [enc setBuffer:buf_pa_q_ offset:0 atIndex:4];
        [enc setBuffer:buf_pa_efast_ offset:0 atIndex:5];
        [enc setBuffer:buf_pa_eslow_ offset:0 atIndex:6];
        [enc setBuffer:buf_pa_xstp_ offset:0 atIndex:7];
        [enc setBuffer:buf_pa_h_ offset:0 atIndex:8];
        [enc setBuffer:buf_pa_jit_ offset:0 atIndex:9];
        [enc setBuffer:buf_pa_chaos_ offset:0 atIndex:10];
        [enc setBuffer:buf_pa_silence_mask_ offset:0 atIndex:11];
        [enc setBuffer:buf_pa_sa_src_ offset:0 atIndex:12];
        [enc setBuffer:buf_pa_rec_src_ offset:0 atIndex:13];
        [enc setBuffer:buf_pa_rec_w_ offset:0 atIndex:14];
        [enc setBuffer:buf_pa_rec_w_fast_ offset:0 atIndex:15];
        [enc setBuffer:buf_pa_rec_w_cons_ offset:0 atIndex:16];
        [enc setBuffer:buf_pa_a_n_ offset:0 atIndex:17];
        [enc setBuffer:buf_pa_q_n_ offset:0 atIndex:18];
        [enc setBuffer:buf_pa_efast_n_ offset:0 atIndex:19];
        [enc setBuffer:buf_pa_eslow_n_ offset:0 atIndex:20];
        [enc setBuffer:buf_pa_xstp_n_ offset:0 atIndex:21];
        [enc setBuffer:buf_pa_h_n_ offset:0 atIndex:22];
        [enc setBuffer:buf_nan_ offset:0 atIndex:23];
        [enc dispatchThreadgroups:MTLSizeMake(num_tg_a_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];

        std::swap(buf_sa_a_, buf_sa_a_n_);
        std::swap(buf_pa_a_, buf_pa_a_n_);
        std::swap(buf_pa_q_, buf_pa_q_n_);
        std::swap(buf_pa_efast_, buf_pa_efast_n_);
        std::swap(buf_pa_eslow_, buf_pa_eslow_n_);
        std::swap(buf_pa_xstp_, buf_pa_xstp_n_);
        std::swap(buf_pa_h_, buf_pa_h_n_);
    }

    void run_steps(uint32_t steps, int sens_pat, float sens_weight, EndoThoughtIntervention iv, bool enable_endo, uint64_t& sensory_writes) {
        if (steps == 0) return;
        EndoMetalParams p = make_params(sens_pat, sens_weight, iv, enable_endo);
        uint32_t done = 0;
        while (done < steps) {
            uint32_t batch = std::min<uint32_t>(64u, steps - done);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                for (uint32_t b = 0; b < batch; ++b) encode_step(cb, p, sensory_writes);
                [cb commit];
                [cb waitUntilCompleted];
            }
            done += batch;
        }
    }

    void run_steps_sampled(uint32_t steps, int sens_pat_first_k, uint32_t sens_k_limit, float sens_weight,
                           EndoThoughtIntervention iv, bool enable_endo, uint64_t& sensory_writes,
                           std::vector<uint32_t>& out_samples) {
        out_samples.assign(size_t(steps) * 10u, 0u);
        if (steps == 0) return;
        std::memset([buf_samples_ contents], 0, size_t(steps) * 10u * sizeof(uint32_t));
        EndoMetalParams p_sens = make_params(sens_pat_first_k, sens_weight, iv, enable_endo);
        EndoMetalParams p_idle = make_params(-1, 0.0f, iv, enable_endo);
        uint32_t done = 0;
        while (done < steps) {
            uint32_t batch = std::min<uint32_t>(64u, steps - done);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                for (uint32_t b = 0; b < batch; ++b) {
                    uint32_t t = done + b;
                    const EndoMetalParams& p = (t < sens_k_limit) ? p_sens : p_idle;
                    encode_step(cb, p, sensory_writes);
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    uint32_t base_idx = t * 10u;
                    [enc setComputePipelineState:pso_sample_];
                    [enc setBuffer:buf_pa_a_ offset:0 atIndex:0];
                    [enc setBuffer:buf_owner_ offset:0 atIndex:1];
                    [enc setBuffer:buf_samples_ offset:0 atIndex:2];
                    [enc setBytes:&cfg_.n_pa length:sizeof(uint32_t) atIndex:3];
                    [enc setBytes:&base_idx length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(num_tg_a_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                [cb commit];
                [cb waitUntilCompleted];
            }
            done += batch;
        }
        std::memcpy(out_samples.data(), [buf_samples_ contents], size_t(steps) * 10u * sizeof(uint32_t));
    }

private:
    EndoThoughtConfig cfg_;
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> pso_reduce_ = nil;
    id<MTLComputePipelineState> pso_inh_sa_ = nil;
    id<MTLComputePipelineState> pso_step_pa_ = nil;
    id<MTLComputePipelineState> pso_sample_ = nil;
    uint32_t num_tg_a_ = 0;
    bool ready_ = false;
    std::string err_;

    id<MTLBuffer> buf_pat_masks_, buf_sa_a_, buf_sa_a_n_;
    id<MTLBuffer> buf_pa_a_, buf_pa_a_n_, buf_pa_q_, buf_pa_q_n_;
    id<MTLBuffer> buf_pa_efast_, buf_pa_efast_n_, buf_pa_eslow_, buf_pa_eslow_n_;
    id<MTLBuffer> buf_pa_xstp_, buf_pa_xstp_n_, buf_pa_h_, buf_pa_h_n_;
    id<MTLBuffer> buf_pa_jit_, buf_pa_chaos_, buf_pa_silence_mask_;
    id<MTLBuffer> buf_pa_sa_src_, buf_pa_rec_src_, buf_pa_rec_w_, buf_pa_rec_w_fast_, buf_pa_rec_w_cons_;
    id<MTLBuffer> buf_partial_, buf_inh_, buf_nan_, buf_owner_, buf_samples_;
};

static EndoThoughtResult eval_endo_metal_arm(EndoMetalEngine& eng, const EndoThoughtState& trained,
                                             const std::string& arm_name, uint32_t t_idle,
                                             EndoThoughtIntervention idle_iv, bool enable_endo) {
    eng.upload(trained);
    uint64_t sw = 0;
    double pa_sum = 0.0;
    int wta_active = 0, wta_sparse = 0;
    std::vector<int> seq;
    int prev_dom = -1;

    std::vector<uint32_t> idle_samples;
    eng.run_steps_sampled(t_idle, -1, 0, 0.0f, idle_iv, enable_endo, sw, idle_samples);
    for (uint32_t t = 0; t < t_idle; ++t) {
        const uint32_t* row = idle_samples.data() + size_t(t) * 10u;
        pa_sum += (double(row[9]) / 4096.0) / trained.cfg.n_pa;

        std::array<double, EndoThoughtState::K> acts{};
        for (int p = 0; p < EndoThoughtState::K; ++p) {
            acts[p] = trained.ens[p].empty() ? 0.0 : ((double(row[p]) / 4096.0) / trained.ens[p].size());
        }
        int top1_p = 0; double top1 = -1.0, top2 = -1.0;
        for (int p = 0; p < EndoThoughtState::K; ++p) {
            if (acts[p] > top1) { top2 = top1; top1 = acts[p]; top1_p = p; }
            else if (acts[p] > top2) top2 = acts[p];
        }
        if (top1 > 0.22) {
            wta_active++;
            if (top1 > 2.2 * std::max(0.01, top2)) wta_sparse++;
            if (top1_p != prev_dom) { seq.push_back(top1_p); prev_dom = top1_p; }
        } else if (top1 < 0.08) {
            prev_dom = -1;
        }
    }

    EndoThoughtState st_after = trained;
    eng.download_state(st_after);

    EndoThoughtResult res;
    res.arm = arm_name;
    res.idle_mean_pa = (t_idle > 0) ? (pa_sum / t_idle) : 0.0;
    res.idle_sw = sw;
    res.finite_ok = eng.nan_ok() && st_after.finite_audit();
    res.n_bursts = static_cast<int>(seq.size());
    res.wta_sparsity = (wta_active > 0) ? (static_cast<double>(wta_sparse) / wta_active) : 0.0;
    for (size_t i = 0; i + 2 < seq.size(); ++i) {
        if (seq[i] == 0 && seq[i + 1] == 1 && seq[i + 2] == 2) res.n_abc++;
    }
    res.w_ab = st_after.mean_w(0, 1); res.w_bc = st_after.mean_w(1, 2);
    res.w_ac = st_after.mean_w(0, 2); res.w_ca = st_after.mean_w(2, 0);
    double wf = 0.0; int wfc = 0;
    for (int f : {3, 4, 5, 6, 7, 8}) { wf += st_after.mean_w(0, f); wfc++; }
    res.w_foil = wf / wfc;

    auto probe_all = [&](const EndoThoughtState& base_st, int cue_p, bool cut_b, uint32_t t_end = 40) -> std::array<double, EndoThoughtState::K> {
        EndoThoughtState cur = base_st;
        std::fill(cur.pa_silence_mask.begin(), cur.pa_silence_mask.end(), uint8_t{0});
        eng.upload(cur);
        uint64_t dummy_sw = 0;
        eng.run_steps(40, -1, 0.0f, EndoThoughtIntervention::FREEZE_PLAST, false, dummy_sw);
        eng.download_state(cur);
        if (cut_b) {
            for (uint32_t i = 0; i < cur.cfg.n_pa; ++i) if (cur.pa_b_proj_mask[i]) cur.pa_silence_mask[i] = 1;
            for (uint32_t nid : cur.ens[1]) cur.pa_silence_mask[nid] = 1;
        }
        std::array<double, EndoThoughtState::K> mx_p{}, mx_np{};
        std::vector<uint32_t> sp_samples, snp_samples;
        eng.upload(cur);
        eng.run_steps_sampled(t_end, cue_p, 12u, 1.0f, EndoThoughtIntervention::FREEZE_PLAST, false, dummy_sw, sp_samples);
        eng.upload(cur);
        eng.run_steps_sampled(t_end, -1, 0u, 0.0f, EndoThoughtIntervention::FREEZE_PLAST, false, dummy_sw, snp_samples);
        for (uint32_t t = 8; t < t_end; ++t) {
            for (int p = 0; p < EndoThoughtState::K; ++p) {
                double ap = cur.ens[p].empty() ? 0.0 : ((double(sp_samples[t * 10u + p]) / 4096.0) / cur.ens[p].size());
                double anp = cur.ens[p].empty() ? 0.0 : ((double(snp_samples[t * 10u + p]) / 4096.0) / cur.ens[p].size());
                mx_p[p] = std::max(mx_p[p], ap);
                mx_np[p] = std::max(mx_np[p], anp);
            }
        }
        std::array<double, EndoThoughtState::K> diff{};
        for (int p = 0; p < EndoThoughtState::K; ++p) diff[p] = mx_p[p] - mx_np[p];
        return diff;
    };

    auto d_intact40 = probe_all(st_after, 0, false, 40);
    auto d_intact15 = probe_all(st_after, 0, false, 15);
    auto d_cutb40   = probe_all(st_after, 0, true,  40);
    double foil_0_intact = 0.0, foil_0_cutb = 0.0, foil_0_early = 0.0;
    for (int f : {3, 4, 5, 6, 7, 8}) {
        foil_0_intact += d_intact40[f];
        foil_0_cutb   += d_cutb40[f];
        foil_0_early  += d_intact15[f];
    }
    foil_0_intact /= 6.0; foil_0_cutb /= 6.0; foil_0_early /= 6.0;

    res.one_hop = d_intact40[1] - foil_0_intact;
    res.trans_intact = d_intact40[2] - foil_0_intact;
    res.early_trans_intact = d_intact15[2] - foil_0_early;
    res.trans_cut_b = d_cutb40[2] - foil_0_cutb;

    auto d_p3 = probe_all(st_after, 3, true, 40);
    auto d_p4 = probe_all(st_after, 4, true, 40);
    auto d_p7 = probe_all(st_after, 7, true, 40);
    auto d_p8 = probe_all(st_after, 8, true, 40);
    auto d_p2 = probe_all(st_after, 2, true, 40);
    res.conv_cut_b = 0.5 * (d_p3[4] + d_p4[3]);
    res.div_cut_b  = 0.5 * (d_p7[8] + d_p8[7]);
    res.rev_cut_b  = d_p2[0];
    res.nontrans_margin_cut_b = d_cutb40[2] - std::max({res.conv_cut_b, res.div_cut_b, res.rev_cut_b});

    EndoThoughtState st_les = st_after;
    st_les.lesion_direct_edges(0, 2);
    auto d_les = probe_all(st_les, 0, true, 40);
    res.trans_cut_b_lesion_ac = d_les[2] - foil_0_cutb;
    return res;
}

static int run_parity() {
    EndoThoughtConfig cfg; // N_pa=8192
    EndoThoughtState cpu, gpu_st;
    cpu.init(cfg, 6001);
    gpu_st = cpu;

    EndoMetalEngine eng(cfg);
    if (!eng.ready()) {
        std::fprintf(stderr, "Metal init failed: %s\n", eng.error().c_str());
        return 1;
    }
    std::printf("Metal device: %s\n", eng.device_name().c_str());
    eng.upload(gpu_st);

    PersistentPool pool(4);
    uint64_t dummy_sw = 0;

    // 1-step sensory parity
    cpu.step(pool, 0, 1.0f, EndoThoughtIntervention::NONE, false);
    eng.run_steps(1, 0, 1.0f, EndoThoughtIntervention::NONE, false, dummy_sw);
    eng.download_state(gpu_st);

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        double md = 0.0;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::abs(double(a[i]) - double(b[i])));
        return md;
    };
    double d1_a = max_diff(cpu.pa_a, gpu_st.pa_a);
    double d1_w = max_diff(cpu.pa_rec_w, gpu_st.pa_rec_w);
    double d1_h = max_diff(cpu.pa_h, gpu_st.pa_h);
    std::printf("1-step parity: max_diff(pa_a)=%.3e, max_diff(pa_rec_w)=%.3e, max_diff(pa_h)=%.3e\n", d1_a, d1_w, d1_h);

    // 10-step (5 sensory + 5 noisy endo idle)
    for (int t = 0; t < 4; ++t) {
        cpu.step(pool, 0, 1.0f, EndoThoughtIntervention::NONE, false);
        eng.run_steps(1, 0, 1.0f, EndoThoughtIntervention::NONE, false, dummy_sw);
    }
    for (int t = 0; t < 5; ++t) {
        cpu.step(pool, -1, 0.0f, EndoThoughtIntervention::NONE, true);
        eng.run_steps(1, -1, 0.0f, EndoThoughtIntervention::NONE, true, dummy_sw);
    }
    eng.download_state(gpu_st);
    double d10_a = max_diff(cpu.pa_a, gpu_st.pa_a);
    double d10_w = max_diff(cpu.pa_rec_w, gpu_st.pa_rec_w);
    double d10_h = max_diff(cpu.pa_h, gpu_st.pa_h);
    std::printf("10-step parity: max_diff(pa_a)=%.3e, max_diff(pa_rec_w)=%.3e, max_diff(pa_h)=%.3e\n", d10_a, d10_w, d10_h);
    return (d1_a <= 1e-6 && d1_w <= 1e-6) ? 0 : 2;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    auto t0 = std::chrono::steady_clock::now();

    EndoThoughtConfig cfg;
    cfg.n_sa = 8192; cfg.w_pa = 512; cfg.h_pa = 512; cfg.n_pa = 262144;
    uint32_t t_idle = 1800;
    uint64_t seed_start = 6001;
    uint32_t n_seeds = 4;
    bool parity_only = false;
    std::string out_path = "/tmp/so06_thought/metal_262k.json";
    std::string cli_args;

    for (int i = 0; i < argc; ++i) {
        if (i > 0) cli_args += " ";
        cli_args += argv[i];
        std::string a = argv[i];
        if (a == "--parity") parity_only = true;
        else if (a == "--nonadj-perm") cfg.nonadj_perm = true;
        else if (a == "--t-idle" && i + 1 < argc) t_idle = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--N" && i + 1 < argc) {
            uint32_t n = static_cast<uint32_t>(std::stoul(argv[++i]));
            if (n == 16384) { cfg.n_sa = 2048; cfg.w_pa = 128; cfg.h_pa = 64; cfg.n_pa = 8192; }
            else if (n == 65536) { cfg.n_sa = 4096; cfg.w_pa = 256; cfg.h_pa = 128; cfg.n_pa = 32768; }
            else if (n == 262144) { cfg.n_sa = 8192; cfg.w_pa = 512; cfg.h_pa = 512; cfg.n_pa = 262144; }
        }
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    if (parity_only) return run_parity();

    EndoMetalEngine eng(cfg);
    if (!eng.ready()) {
        std::fprintf(stderr, "Metal init failed: %s\n", eng.error().c_str());
        return 1;
    }

    const std::array<std::pair<int, int>, 6> premises = {{
        {0, 1}, {3, 5}, {6, 7}, {1, 2}, {4, 5}, {6, 8}
    }};

    if (auto p = std::filesystem::path(out_path).parent_path(); !p.empty()) {
        std::filesystem::create_directories(p);
    }
    std::ofstream jf(out_path);
    jf << "{\n  \"git_sha\": \"" << GIT_SHA << "\",\n  \"device\": \"" << eng.device_name()
       << "\",\n  \"n_pa\": " << cfg.n_pa << ",\n  \"k_rec_a\": " << cfg.k_rec_a
       << ",\n  \"nonadj_perm\": " << (cfg.nonadj_perm ? "true" : "false")
       << ",\n  \"t_idle\": " << t_idle << ",\n  \"results\": [\n";
    bool first = true;

    std::printf("=== SO-06 Metal Endo2Comp (%s, %s, N_pa=%u, K_rec=%u, tidle=%u, seeds=%llu..%llu) ===\n",
                eng.device_name().c_str(), cfg.nonadj_perm ? "UNSEEN_PERM" : "ADJ",
                cfg.n_pa, cfg.k_rec_a, t_idle,
                (unsigned long long)seed_start, (unsigned long long)(seed_start + n_seeds - 1));

    for (uint32_t si = 0; si < n_seeds; ++si) {
        uint64_t s = seed_start + si;
        EndoThoughtState st;
        st.init(cfg, s);
        eng.upload(st);
        uint64_t train_sw = 0;
        for (int ep = 0; ep < 6; ++ep) {
            for (const auto& pr : premises) {
                eng.run_steps(12, pr.first, 1.0f, EndoThoughtIntervention::NONE, false, train_sw);
                eng.run_steps(4,  -1,       0.0f, EndoThoughtIntervention::NONE, false, train_sw);
                eng.run_steps(12, pr.second,1.0f, EndoThoughtIntervention::NONE, false, train_sw);
                eng.run_steps(300,-1,       0.0f, EndoThoughtIntervention::ELAPSED_PASSIVE, false, train_sw);
            }
        }
        eng.download_state(st);

        auto r_no  = eval_endo_metal_arm(eng, st, "NO_IDLE",         0,      EndoThoughtIntervention::NONE, false);
        auto r_pas = eval_endo_metal_arm(eng, st, "ELAPSED_PASSIVE", t_idle, EndoThoughtIntervention::ELAPSED_PASSIVE, false);
        auto r_shm = eval_endo_metal_arm(eng, st, "SHAM_IDLE",       t_idle, EndoThoughtIntervention::SHAM_IDLE, true);
        auto r_int = eval_endo_metal_arm(eng, st, "INTACT_IDLE",     t_idle, EndoThoughtIntervention::NONE, true);
        double dr = (r_int.idle_mean_pa > 1e-9) ? (r_shm.idle_mean_pa / r_int.idle_mean_pa) : 0.0;
        std::printf("seed=%llu dr=%.3f\n", (unsigned long long)s, dr);
        for (const auto& r : {r_no, r_pas, r_shm, r_int}) {
            std::printf("  %-15s | 1hop=%.4f trans=%.4f early=%.4f | cutB=%.4f lesAC=%.4f nt=%.4f | wAB=%.4f wBC=%.4f wAC=%.4f wF=%.4f | b=%d(ABC=%d) wta=%.2f pa=%.4f sw=%llu fin=%d\n",
                        r.arm.c_str(), r.one_hop, r.trans_intact, r.early_trans_intact,
                        r.trans_cut_b, r.trans_cut_b_lesion_ac, r.nontrans_margin_cut_b,
                        r.w_ab, r.w_bc, r.w_ac, r.w_foil,
                        r.n_bursts, r.n_abc, r.wta_sparsity, r.idle_mean_pa, (unsigned long long)r.idle_sw, r.finite_ok ? 1 : 0);
            if (!first) jf << ",\n";
            first = false;
            jf << "    {\"seed\":" << s << ",\"arm\":\"" << r.arm << "\""
               << ",\"one_hop\":" << r.one_hop << ",\"trans_intact\":" << r.trans_intact
               << ",\"early_trans_intact\":" << r.early_trans_intact
               << ",\"trans_cut_b\":" << r.trans_cut_b << ",\"trans_cut_b_lesion_ac\":" << r.trans_cut_b_lesion_ac
               << ",\"nontrans_margin_cut_b\":" << r.nontrans_margin_cut_b
               << ",\"w_ab\":" << r.w_ab << ",\"w_bc\":" << r.w_bc << ",\"w_ac\":" << r.w_ac
               << ",\"w_ca\":" << r.w_ca << ",\"w_foil\":" << r.w_foil
               << ",\"n_bursts\":" << r.n_bursts << ",\"n_abc\":" << r.n_abc
               << ",\"wta_sparsity\":" << r.wta_sparsity << ",\"idle_mean_pa\":" << r.idle_mean_pa
               << ",\"idle_sw\":" << r.idle_sw << ",\"finite_audit\":" << (r.finite_ok ? "true" : "false") << "}";
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    jf << "\n  ],\n  \"elapsed_sec\": " << sec << "\n}\n";
    jf.close();
    std::printf("Done in %.2f s -> %s\n", sec, out_path.c_str());
    return 0;
}
