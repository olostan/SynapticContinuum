// ============================================================================
// EXP-0012 SO-14 Track C5: Phase-Crowding Capacity Boundary & M-Way CTC
// Routing in Complex Continua (I30 / I33) on Apple M5 Pro Metal GPU
// ============================================================================
// Experiment C5A — Shared-Hub Capacity Boundary (M = 2, 3, 4; N = 2048, 4096):
//   Tests M simultaneously active overlapping hypotheses H_0..H_{M-1}, ALL
//   sharing the SAME 25% hub (+ unpresented R_decoy), learned online from W = 0:
//     1. DUAL_COMP_COMPLEX_STDP   (K = 2 complex compartments, local 2x2 STDP)
//     2. SINGLE_COMP_COMPLEX_STDP (K = 1 complex compartment, local 1x1 STDP,
//                                  exact same non-excising phase-gated rule)
//   Probes (after full z = 0 reset):
//     - Compositional cue Private_m -> Shared_Hub recall & max cross-bleed
//     - Simultaneous M-way coexistence: n_alive/M, min_cos, min_dtheta_deg,
//       min_sin_dtheta, adj_min_sin_dtheta, R_decoy, Metal GB/s
//   Goal: Identify BOTH where K=2 succeeds (M=2) AND where it honestly breaks
//         due to pigeonhole compartment saturation (M > K) & S^1 crowding!
//
// Experiment C5B — 3-Way Zero-Rewiring CTC Routing (M = 3, N = 2048):
//   Tests whether R_exec can cleanly switch A -> B -> C with ZERO weight
//   rewiring while all 3 hypotheses coexist in R_field at ~120 deg spacing:
//     1. CTC_3WAY_PAIRWISE_HUB : Each pair (A,B), (B,C), (C,A) shares a hub
//                                (hub degree = 2 <= K=2 -> no saturation)
//     2. CTC_3WAY_SHARED3_HUB  : All 3 share the same 25% hub (degree = 3 > K=2
//                                -> tests how hub saturation degrades CTC!)
//     3. RATE_3WAY_NO_CTC      : Phase-blind amplitude coupling (3-way blend ~0.33)
//
// Compile:
//   clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
//     experiments/EXP-0012-regenerative-computational-media/src/so14_track_c5_capacity_boundary_metal.mm \
//     -o /tmp/so14_track_c5_capacity_boundary_metal
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if !__has_feature(objc_arc)
#error "so14_track_c5_capacity_boundary_metal.mm requires ARC (-fobjc-arc)"
#endif

namespace {

// ============================================================================
// METAL SHADERS FOR EXPERIMENT C5
// ============================================================================
static const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct DualParams {
    uint N;
    float dt;
    float gamma;
    float omega0;
    float g_rec;
    float g_inh;
    float g_nem;
    float beta;
    float ext_scale;
    float eta_ltp;
    float eta_ltd;
    float c_bind;
    float w_row_cap;
    float w_elem_cap;
    float r_thresh;
    float route_conflict;
};

struct SingleParams {
    uint N;
    float dt;
    float gamma;
    float omega0;
    float g_rec;
    float g_inh;
    float g_nem;
    float beta;
    float ext_scale;
    float eta_ltp;
    float eta_ltd;
    float c_bind;
    float w_row_cap;
    float w_elem_cap;
    float r_thresh;
    float pad0;
};

struct CTCParams {
    uint N;
    float dt;
    float gamma;
    float omega0;
    float g_ff;
    float beta;
    float gate_thresh;
    float p_sig_x;
    float p_sig_y;
    uint  phase_blind;
};

inline float2 cmul(float2 a, float2 b) {
    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}
inline float2 cconj(float2 a) { return float2(a.x, -a.y); }

// ----------------------------------------------------------------------------
// DUAL-COMPONENT COMPLEX CONTINUUM (K = 2)
// ----------------------------------------------------------------------------
kernel void dual_reduce_means(
    device const float4* z_in  [[buffer(0)]],
    device float4* means_out   [[buffer(1)]],
    constant DualParams& p     [[buffer(2)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    threadgroup float4 sdata[256];
    float4 acc = float4(0.0f);
    for (uint i = tid; i < p.N; i += tg_size) {
        float4 zi = z_in[i];
        float2 z0 = zi.xy, z1 = zi.zw;
        acc.xy += z0 + z1;
        acc.zw += float2(z0.x*z0.x - z0.y*z0.y + z1.x*z1.x - z1.y*z1.y,
                         2.0f * (z0.x*z0.y + z1.x*z1.y));
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) means_out[0] = sdata[0] / float(p.N);
}

kernel void dual_complex_step(
    device const float2* W       [[buffer(0)]],
    device const float4* z_in    [[buffer(1)]],
    device const float2* ext_in  [[buffer(2)]],
    device const float4* means   [[buffer(3)]],
    device const float2* comm_in [[buffer(4)]],
    device float4* z_out         [[buffer(5)]],
    constant DualParams& p       [[buffer(6)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float4 sdata[128];
    const uint N = p.N;
    const uint row_base = row * N;
    float4 acc = float4(0.0f);
    for (uint j = tid; j < N; j += tg_size) {
        float4 zj = z_in[j];
        uint widx = (row_base + j) * 4;
        acc.xy += cmul(W[widx + 0], zj.xy) + cmul(W[widx + 1], zj.zw);
        acc.zw += cmul(W[widx + 2], zj.xy) + cmul(W[widx + 3], zj.zw);
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float2 h0 = sdata[0].xy, h1 = sdata[0].zw;
        float4 zi = z_in[row];
        float2 z0 = zi.xy, z1 = zi.zw;
        float2 zm = means[0].xy, zm2 = means[0].zw;
        float2 ext = ext_in[row] * p.ext_scale;
        float ext_r = length(ext);

        float2 ext0 = float2(0.0f), ext1 = float2(0.0f);
        if (ext_r > 1e-5f) {
            float r0 = length(z0), r1 = length(z1);
            float rh0 = length(h0), rh1 = length(h1);
            float c0 = comm_in[row].x;
            bool active_conflict_0 = false;
            if (r0 > 0.20f) {
                float align0 = (z0.x * ext.x + z0.y * ext.y) / (r0 * ext_r + 1e-6f);
                if (align0 < p.route_conflict) active_conflict_0 = true;
            }
            bool h1_wins = (rh1 > rh0 + 0.08f) && (r1 > r0 || c0 > 0.20f);
            if (active_conflict_0 || h1_wins) ext1 = ext;
            else ext0 = ext;
        }

        float r0_2 = dot(z0, z0); float r0 = sqrt(r0_2); float ig0 = r0 / (r0 + 0.15f);
        float2 nem0 = cmul(zm2, cconj(z0));
        float2 zn0 = z0 + p.dt * float2(
            -p.gamma * z0.x - p.omega0 * z0.y + p.g_rec * h0.x - p.g_inh * ig0 * zm.x - p.g_nem * ig0 * nem0.x - p.beta * r0_2 * z0.x + ext0.x,
            -p.gamma * z0.y + p.omega0 * z0.x + p.g_rec * h0.y - p.g_inh * ig0 * zm.y - p.g_nem * ig0 * nem0.y - p.beta * r0_2 * z0.y + ext0.y);
        float rn0 = length(zn0); if (rn0 > 3.0f) zn0 *= (3.0f / rn0);

        float r1_2 = dot(z1, z1); float r1 = sqrt(r1_2); float ig1 = r1 / (r1 + 0.15f);
        float2 nem1 = cmul(zm2, cconj(z1));
        float2 zn1 = z1 + p.dt * float2(
            -p.gamma * z1.x - p.omega0 * z1.y + p.g_rec * h1.x - p.g_inh * ig1 * zm.x - p.g_nem * ig1 * nem1.x - p.beta * r1_2 * z1.x + ext1.x,
            -p.gamma * z1.y + p.omega0 * z1.x + p.g_rec * h1.y - p.g_inh * ig1 * zm.y - p.g_nem * ig1 * nem1.y - p.beta * r1_2 * z1.y + ext1.y);
        float rn1 = length(zn1); if (rn1 > 3.0f) zn1 *= (3.0f / rn1);

        z_out[row] = float4(zn0, zn1);
    }
}

kernel void dual_complex_stdp(
    device float2* W           [[buffer(0)]],
    device const float4* z     [[buffer(1)]],
    device float2* comm_out    [[buffer(2)]],
    constant DualParams& p     [[buffer(3)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float2 snorm[128];
    const uint N = p.N;
    const uint row_base = row * N;
    const float4 zi = z[row];
    const float2 zi0 = zi.xy, zi1 = zi.zw;
    const float ri0 = length(zi0), ri1 = length(zi1);
    const bool a0 = (ri0 > p.r_thresh), a1 = (ri1 > p.r_thresh);

    float l1_0 = 0.0f, l1_1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        uint widx = (row_base + j) * 4;
        if (j == row) {
            W[widx+0] = float2(0.0f); W[widx+1] = float2(0.0f);
            W[widx+2] = float2(0.0f); W[widx+3] = float2(0.0f);
            continue;
        }
        float2 w00 = W[widx+0], w01 = W[widx+1], w10 = W[widx+2], w11 = W[widx+3];
        if (a0 || a1) {
            float4 zj = z[j];
            float2 zj0 = zj.xy, zj1 = zj.zw;
            float rj0 = length(zj0), rj1 = length(zj1);
            bool b0 = (rj0 > p.r_thresh), b1 = (rj1 > p.r_thresh);

            if (a0 && b0) {
                float2 prod = cmul(zi0, cconj(zj0)); float rr = ri0 * rj0 + 1e-6f;
                float c = prod.x / rr; float mag = min(rr, 2.0f);
                if (c > p.c_bind) w00 += p.eta_ltp * ((c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind)) * (prod / rr) * mag;
                else w00 *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * (p.c_bind - c) * mag);
                float nw = length(w00); if (nw > p.w_elem_cap) w00 *= (p.w_elem_cap / nw);
            }
            if (a0 && b1) {
                float2 prod = cmul(zi0, cconj(zj1)); float rr = ri0 * rj1 + 1e-6f;
                float c = prod.x / rr; float mag = min(rr, 2.0f);
                if (c > p.c_bind) w01 += p.eta_ltp * ((c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind)) * (prod / rr) * mag;
                else w01 *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * (p.c_bind - c) * mag);
                float nw = length(w01); if (nw > p.w_elem_cap) w01 *= (p.w_elem_cap / nw);
            }
            if (a1 && b0) {
                float2 prod = cmul(zi1, cconj(zj0)); float rr = ri1 * rj0 + 1e-6f;
                float c = prod.x / rr; float mag = min(rr, 2.0f);
                if (c > p.c_bind) w10 += p.eta_ltp * ((c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind)) * (prod / rr) * mag;
                else w10 *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * (p.c_bind - c) * mag);
                float nw = length(w10); if (nw > p.w_elem_cap) w10 *= (p.w_elem_cap / nw);
            }
            if (a1 && b1) {
                float2 prod = cmul(zi1, cconj(zj1)); float rr = ri1 * rj1 + 1e-6f;
                float c = prod.x / rr; float mag = min(rr, 2.0f);
                if (c > p.c_bind) w11 += p.eta_ltp * ((c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind)) * (prod / rr) * mag;
                else w11 *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * (p.c_bind - c) * mag);
                float nw = length(w11); if (nw > p.w_elem_cap) w11 *= (p.w_elem_cap / nw);
            }
            W[widx+0] = w00; W[widx+1] = w01; W[widx+2] = w10; W[widx+3] = w11;
        }
        l1_0 += length(w00) + length(w01);
        l1_1 += length(w10) + length(w11);
    }
    snorm[tid] = float2(l1_0, l1_1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) snorm[tid] += snorm[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row0 = snorm[0].x, row1 = snorm[0].y;
    if (tid == 0) comm_out[row] = float2(min(row0, p.w_row_cap), min(row1, p.w_row_cap));
    if (row0 > p.w_row_cap || row1 > p.w_row_cap) {
        float sc0 = (row0 > p.w_row_cap) ? (p.w_row_cap / row0) : 1.0f;
        float sc1 = (row1 > p.w_row_cap) ? (p.w_row_cap / row1) : 1.0f;
        for (uint j = tid; j < N; j += tg_size) {
            uint widx = (row_base + j) * 4;
            if (sc0 < 1.0f) { W[widx+0] *= sc0; W[widx+1] *= sc0; }
            if (sc1 < 1.0f) { W[widx+2] *= sc1; W[widx+3] *= sc1; }
        }
    }
}

// ----------------------------------------------------------------------------
// SINGLE-COMPONENT COMPLEX CONTINUUM (K = 1, NON-EXCISING ABLATION)
// ----------------------------------------------------------------------------
kernel void single_reduce_means(
    device const float2* z_in  [[buffer(0)]],
    device float4* means_out   [[buffer(1)]],
    constant SingleParams& p   [[buffer(2)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    threadgroup float4 sdata[256];
    float4 acc = float4(0.0f);
    for (uint i = tid; i < p.N; i += tg_size) {
        float2 zi = z_in[i];
        acc.xy += zi;
        acc.zw += float2(zi.x*zi.x - zi.y*zi.y, 2.0f*zi.x*zi.y);
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) means_out[0] = sdata[0] / float(p.N);
}

kernel void single_complex_step(
    device const float2* W       [[buffer(0)]],
    device const float2* z_in    [[buffer(1)]],
    device const float2* ext_in  [[buffer(2)]],
    device const float4* means   [[buffer(3)]],
    device float2* z_out         [[buffer(4)]],
    constant SingleParams& p     [[buffer(5)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float2 sdata[128];
    const uint N = p.N;
    const uint base = row * N;
    float2 acc = float2(0.0f);
    for (uint j = tid; j < N; j += tg_size) acc += cmul(W[base + j], z_in[j]);
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float2 h = sdata[0], zi = z_in[row], zm = means[0].xy, zm2 = means[0].zw;
        float2 ext = ext_in[row] * p.ext_scale;
        float r2 = dot(zi, zi); float r = sqrt(r2); float ig = r / (r + 0.15f);
        float2 nem = cmul(zm2, cconj(zi));
        float2 zn = zi + p.dt * float2(
            -p.gamma * zi.x - p.omega0 * zi.y + p.g_rec * h.x - p.g_inh * ig * zm.x - p.g_nem * ig * nem.x - p.beta * r2 * zi.x + ext.x,
            -p.gamma * zi.y + p.omega0 * zi.x + p.g_rec * h.y - p.g_inh * ig * zm.y - p.g_nem * ig * nem.y - p.beta * r2 * zi.y + ext.y);
        float rn = length(zn); if (rn > 3.0f) zn *= (3.0f / rn);
        z_out[row] = zn;
    }
}

kernel void single_complex_stdp(
    device float2* W             [[buffer(0)]],
    device const float2* z       [[buffer(1)]],
    constant SingleParams& p     [[buffer(2)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float snorm[128];
    const uint N = p.N;
    const uint base = row * N;
    const float2 zi = z[row];
    const float ri = length(zi);
    const bool i_act = (ri > p.r_thresh);

    float l1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        if (j == row) { W[base + j] = float2(0.0f); continue; }
        float2 w = W[base + j];
        if (i_act) {
            float2 zj = z[j]; float rj = length(zj);
            if (rj > p.r_thresh) {
                float2 prod = cmul(zi, cconj(zj)); float rr = ri * rj + 1e-6f;
                float c = prod.x / rr; float mag = min(rr, 2.0f);
                if (c > p.c_bind) w += p.eta_ltp * ((c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind)) * (prod / rr) * mag;
                else w *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * (p.c_bind - c) * mag);
                float nw = length(w); if (nw > p.w_elem_cap) w *= (p.w_elem_cap / nw);
                W[base + j] = w;
            }
        }
        l1 += length(w);
    }
    snorm[tid] = l1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) snorm[tid] += snorm[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (snorm[0] > p.w_row_cap) {
        float sc = p.w_row_cap / snorm[0];
        for (uint j = tid; j < N; j += tg_size) W[base + j] *= sc;
    }
}

// ----------------------------------------------------------------------------
// C5B: M-WAY CTC EXEC STEP (R_field -> W_12 -> R_exec)
// ----------------------------------------------------------------------------
kernel void ctc_exec_step(
    device const float* W12       [[buffer(0)]],
    device const float4* z_field  [[buffer(1)]],
    device const float2* z_exec_i [[buffer(2)]],
    device float2* z_exec_o       [[buffer(3)]],
    constant CTCParams& p         [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float2 sdata[128];
    const uint N = p.N;
    const uint base = row * N;
    float2 acc = float2(0.0f);
    if (p.phase_blind == 0) {
        for (uint j = tid; j < N; j += tg_size) {
            float w = W12[base + j];
            float4 zf = z_field[j];
            float2 zsum = zf.xy + zf.zw;
            acc.x = fma(w, zsum.x, acc.x);
            acc.y = fma(w, zsum.y, acc.y);
        }
    } else {
        for (uint j = tid; j < N; j += tg_size) {
            float w = W12[base + j];
            float4 zf = z_field[j];
            acc.x = fma(w, length(zf.xy) + length(zf.zw), acc.x);
        }
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float2 drv = sdata[0];
        float2 ze = z_exec_i[row];
        float2 psig = float2(p.p_sig_x, p.p_sig_y);
        float2 gated = float2(0.0f);
        if (p.phase_blind == 0) {
            float coh = drv.x * psig.x + drv.y * psig.y;
            gated = max(0.0f, coh - p.gate_thresh) * psig;
        } else {
            gated = float2(max(0.0f, drv.x - p.gate_thresh), 0.0f);
        }
        float r2 = dot(ze, ze);
        float dx = -p.gamma * ze.x - (p.phase_blind == 0 ? p.omega0 * ze.y : 0.0f) + p.g_ff * gated.x - p.beta * r2 * ze.x;
        float dy = -p.gamma * ze.y + (p.phase_blind == 0 ? p.omega0 * ze.x : 0.0f) + p.g_ff * gated.y - p.beta * r2 * ze.y;
        float2 zn = ze + p.dt * float2(dx, dy);
        float rn = length(zn);
        if (rn > 3.0f) zn *= (3.0f / rn);
        z_exec_o[row] = zn;
    }
}
)METAL";

// ============================================================================
// HOST STRUCTS & METAL RUNTIME
// ============================================================================
struct Float2 { float x, y; };
struct Float4 { float x, y, z, w; };
inline float h_len(Float2 a) { return std::sqrt(a.x * a.x + a.y * a.y); }

struct DualParamsHost {
    uint32_t N;
    float dt, gamma, omega0, g_rec, g_inh, g_nem, beta, ext_scale;
    float eta_ltp, eta_ltd, c_bind, w_row_cap, w_elem_cap, r_thresh, route_conflict;
};

struct SingleParamsHost {
    uint32_t N;
    float dt, gamma, omega0, g_rec, g_inh, g_nem, beta, ext_scale;
    float eta_ltp, eta_ltd, c_bind, w_row_cap, w_elem_cap, r_thresh, pad0;
};

struct CTCParamsHost {
    uint32_t N;
    float dt, gamma, omega0, g_ff, beta, gate_thresh, p_sig_x, p_sig_y;
    uint32_t phase_blind;
};

struct MetalRuntime {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_dual_means = nil;
    id<MTLComputePipelineState> pso_dual_step = nil;
    id<MTLComputePipelineState> pso_dual_stdp = nil;
    id<MTLComputePipelineState> pso_single_means = nil;
    id<MTLComputePipelineState> pso_single_step = nil;
    id<MTLComputePipelineState> pso_single_stdp = nil;
    id<MTLComputePipelineState> pso_ctc_step = nil;
    std::string device_name;

    bool init() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) return false;
        device_name = std::string([[device name] UTF8String]);
        queue = [device newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kMetalSource] options:nil error:&err];
        if (!lib) {
            std::cerr << "Metal compile error: " << (err ? [[err localizedDescription] UTF8String] : "?") << "\n";
            return false;
        }
        auto mk = [&](const char* fn) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
            if (!f) return nil;
            NSError* pe = nil;
            return [device newComputePipelineStateWithFunction:f error:&pe];
        };
        pso_dual_means   = mk("dual_reduce_means");
        pso_dual_step    = mk("dual_complex_step");
        pso_dual_stdp    = mk("dual_complex_stdp");
        pso_single_means = mk("single_reduce_means");
        pso_single_step  = mk("single_complex_step");
        pso_single_stdp  = mk("single_complex_stdp");
        pso_ctc_step     = mk("ctc_exec_step");
        return pso_dual_means && pso_dual_step && pso_dual_stdp &&
               pso_single_means && pso_single_step && pso_single_stdp && pso_ctc_step;
    }
};

// ============================================================================
// M-WAY PATTERN BUILDER (ALL M HYPOTHESES SHARE 25% HUB, OR PAIRWISE HUBS)
// ============================================================================
struct MWayPatterns {
    uint32_t N = 0;
    int M = 0;
    uint32_t pat_size = 0;
    uint32_t hub_size = 0;
    uint32_t priv_size = 0;
    std::vector<std::vector<float>> pFull; // [M][N]
    std::vector<std::vector<float>> pPriv; // [M][N]
    std::vector<float> pHub;               // [N] (shared hub union)
    std::vector<float> pDecoy;             // [N]
};

MWayPatterns build_mway_shared_hub(uint32_t N, int M, uint64_t seed, float overlap_frac = 0.25f) {
    MWayPatterns pat;
    pat.N = N;
    pat.M = M;
    // Keep assembly size M_pat = N / 10 so M=4 + decoy fits comfortably in N (4*0.75 + 0.25 + 1 = 4.25/10 < 50% of N)
    pat.pat_size = N / 10;
    pat.hub_size = static_cast<uint32_t>(std::round(overlap_frac * pat.pat_size));
    pat.priv_size = pat.pat_size - pat.hub_size;

    std::vector<uint32_t> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(seed ^ (0xC5A00000ULL + uint64_t(M) * 0x9E3779B9ULL));
    for (uint32_t i = N - 1; i > 0; --i) {
        std::swap(perm[i], perm[static_cast<uint32_t>(rng() % (i + 1))]);
    }

    pat.pFull.assign(M, std::vector<float>(N, 0.0f));
    pat.pPriv.assign(M, std::vector<float>(N, 0.0f));
    pat.pHub.assign(N, 0.0f);
    pat.pDecoy.assign(N, 0.0f);

    uint32_t c = 0;
    for (uint32_t k = 0; k < pat.hub_size; ++k) {
        uint32_t u = perm[c++];
        pat.pHub[u] = 1.0f;
        for (int m = 0; m < M; ++m) pat.pFull[m][u] = 1.0f;
    }
    for (int m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < pat.priv_size; ++k) {
            uint32_t u = perm[c++];
            pat.pPriv[m][u] = 1.0f;
            pat.pFull[m][u] = 1.0f;
        }
    }
    for (uint32_t k = 0; k < pat.pat_size; ++k) pat.pDecoy[perm[c++]] = 1.0f;
    return pat;
}

// 3-way pairwise-hub builder for C5B: A, B, C each share a 12.5% hub with each other
// (total 25% hub per hypothesis, but each hub neuron has degree = 2 <= K = 2!)
MWayPatterns build_3way_pairwise_hub(uint32_t N, uint64_t seed) {
    MWayPatterns pat;
    pat.N = N;
    pat.M = 3;
    pat.pat_size = N / 10;
    uint32_t pair_hub = pat.pat_size / 8; // 12.5% per pair -> 25% total hub per hypothesis
    pat.hub_size = 3 * pair_hub;
    pat.priv_size = pat.pat_size - 2 * pair_hub;

    std::vector<uint32_t> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(seed ^ 0xC5B33333ULL);
    for (uint32_t i = N - 1; i > 0; --i) {
        std::swap(perm[i], perm[static_cast<uint32_t>(rng() % (i + 1))]);
    }

    pat.pFull.assign(3, std::vector<float>(N, 0.0f));
    pat.pPriv.assign(3, std::vector<float>(N, 0.0f));
    pat.pHub.assign(N, 0.0f);
    pat.pDecoy.assign(N, 0.0f);

    uint32_t c = 0;
    const int pairs[3][2] = {{0, 1}, {1, 2}, {2, 0}};
    for (int p = 0; p < 3; ++p) {
        for (uint32_t k = 0; k < pair_hub; ++k) {
            uint32_t u = perm[c++];
            pat.pHub[u] = 1.0f;
            pat.pFull[pairs[p][0]][u] = 1.0f;
            pat.pFull[pairs[p][1]][u] = 1.0f;
        }
    }
    for (int m = 0; m < 3; ++m) {
        for (uint32_t k = 0; k < pat.priv_size; ++k) {
            uint32_t u = perm[c++];
            pat.pPriv[m][u] = 1.0f;
            pat.pFull[m][u] = 1.0f;
        }
    }
    for (uint32_t k = 0; k < pat.pat_size; ++k) pat.pDecoy[perm[c++]] = 1.0f;
    return pat;
}

DualParamsHost make_dual_params(uint32_t N, uint32_t pat_size) {
    const float Mp = static_cast<float>(pat_size);
    DualParamsHost p{};
    p.N = N;
    p.dt = 0.05f;
    p.gamma = 0.35f;
    p.omega0 = 0.15f;
    p.g_rec = 1.15f;
    p.g_inh = 0.95f;
    p.g_nem = 1.35f;
    p.beta = 0.45f;
    p.ext_scale = 0.0f;
    p.eta_ltp = 0.038f / Mp;
    p.eta_ltd = 0.055f / Mp;
    p.c_bind = 0.82f;
    p.w_row_cap = 1.05f;
    p.w_elem_cap = 1.30f / Mp;
    p.r_thresh = 0.12f;
    p.route_conflict = 0.50f;
    return p;
}

SingleParamsHost make_single_params(uint32_t N, uint32_t pat_size) {
    const float Mp = static_cast<float>(pat_size);
    SingleParamsHost p{};
    p.N = N;
    p.dt = 0.05f;
    p.gamma = 0.35f;
    p.omega0 = 0.15f;
    p.g_rec = 1.15f;
    p.g_inh = 0.95f;
    p.g_nem = 1.35f;
    p.beta = 0.45f;
    p.ext_scale = 0.0f;
    p.eta_ltp = 0.038f / Mp;
    p.eta_ltd = 0.055f / Mp;
    p.c_bind = 0.82f;
    p.w_row_cap = 1.05f;
    p.w_elem_cap = 1.30f / Mp;
    p.r_thresh = 0.12f;
    return p;
}

// ============================================================================
// C5A RESULT & RUNNERS
// ============================================================================
struct C5AResult {
    std::string model;
    uint32_t N = 0;
    int M = 0;
    uint64_t seed = 0;
    bool finite_ok = true;
    double wall_sec = 0.0;
    double bw_gbs = 0.0;

    float comp_hub_recall = 0.0f; // mean Hub amp across M single-private cues
    float max_cross_bleed = 0.0f; // worst bleed into any other Private_k across M cues
    float mean_cross_bleed = 0.0f;

    int   coex_n_alive = 0;       // how many of M survive simultaneously (amp>=0.15 & cos>=0.80)
    float coex_min_cos = 0.0f;
    float coex_min_dth_deg = 0.0f; // min pairwise angular sep (deg)
    float coex_min_sin_dth = 0.0f; // min pairwise |sin(dtheta)|
    float coex_adj_sin_dth = 0.0f; // min adjacent sorted |sin(dtheta)| (handles 180 deg opposite in M=4)
    float coex_R_decoy = 0.0f;
};

template <bool IsDual>
void measure_mway_coex(const void* z_ptr, const MWayPatterns& pat,
                       int& n_alive, float& min_cos, float& min_dth_deg,
                       float& min_sin_dth, float& adj_sin_dth, float& R_decoy, bool& finite_ok) {
    const int M = pat.M;
    std::vector<double> vx(M, 0.0), vy(M, 0.0), n2(M, 0.0);
    std::vector<int> cnt(M, 0);
    double da = 0.0;
    int cntD = 0;

    for (uint32_t i = 0; i < pat.N; ++i) {
        Float2 zsum{0, 0};
        float rtot = 0.0f;
        if constexpr (IsDual) {
            const Float4 zi = reinterpret_cast<const Float4*>(z_ptr)[i];
            if (!std::isfinite(zi.x) || !std::isfinite(zi.y) || !std::isfinite(zi.z) || !std::isfinite(zi.w)) finite_ok = false;
            zsum = {zi.x + zi.z, zi.y + zi.w};
            rtot = h_len({zi.x, zi.y}) + h_len({zi.z, zi.w});
        } else {
            const Float2 zi = reinterpret_cast<const Float2*>(z_ptr)[i];
            if (!std::isfinite(zi.x) || !std::isfinite(zi.y)) finite_ok = false;
            zsum = zi;
            rtot = h_len(zi);
        }
        for (int m = 0; m < M; ++m) {
            if (pat.pPriv[m][i] > 0.5f) {
                vx[m] += zsum.x; vy[m] += zsum.y;
                n2[m] += double(zsum.x)*zsum.x + double(zsum.y)*zsum.y;
                cnt[m]++;
            }
        }
        if (pat.pDecoy[i] > 0.5f) { da += rtot; cntD++; }
    }

    n_alive = 0;
    min_cos = 1.0f;
    std::vector<double> alive_angles;
    for (int m = 0; m < M; ++m) {
        double r = std::hypot(vx[m], vy[m]);
        double amp = r / std::max(1, cnt[m]);
        float c = (n2[m] > 1e-10 && amp >= 0.05) ? static_cast<float>(r / std::sqrt(cnt[m] * n2[m])) : 0.0f;
        min_cos = std::min(min_cos, c);
        if (amp >= 0.15 && c >= 0.80f) {
            n_alive++;
            alive_angles.push_back(std::atan2(vy[m], vx[m]));
        }
    }
    R_decoy = static_cast<float>(da / std::max(1, cntD));

    if (static_cast<int>(alive_angles.size()) < 2) {
        min_dth_deg = 0.0f;
        min_sin_dth = 0.0f;
        adj_sin_dth = 0.0f;
        return;
    }

    double md = 180.0, ms = 1.0;
    for (size_t a = 0; a < alive_angles.size(); ++a) {
        for (size_t b = a + 1; b < alive_angles.size(); ++b) {
            double d = std::fabs(std::remainder(alive_angles[a] - alive_angles[b], 2.0 * M_PI));
            md = std::min(md, d * (180.0 / M_PI));
            ms = std::min(ms, std::fabs(std::sin(d)));
        }
    }
    std::sort(alive_angles.begin(), alive_angles.end());
    double as = 1.0;
    for (size_t a = 0; a < alive_angles.size(); ++a) {
        double d = (a + 1 < alive_angles.size())
            ? (alive_angles[a + 1] - alive_angles[a])
            : (alive_angles[0] + 2.0 * M_PI - alive_angles[a]);
        as = std::min(as, std::fabs(std::sin(d)));
    }
    min_dth_deg = static_cast<float>(md);
    min_sin_dth = static_cast<float>(ms);
    adj_sin_dth = static_cast<float>(as);
}

template <bool IsDual>
C5AResult run_c5a(MetalRuntime& rt, uint32_t N, int M, uint64_t seed, const MWayPatterns& pat) {
    C5AResult res;
    res.model = IsDual ? "DUAL_COMP_COMPLEX_STDP" : "SINGLE_COMP_COMPLEX_STDP";
    res.N = N;
    res.M = M;
    res.seed = seed;

    DualParamsHost dp = make_dual_params(N, pat.pat_size);
    SingleParamsHost sp = make_single_params(N, pat.pat_size);
    const size_t w_elems = IsDual ? (static_cast<size_t>(N) * N * 4) : (static_cast<size_t>(N) * N);
    const uint64_t w_bytes = w_elems * sizeof(Float2);
    const size_t z_bytes = IsDual ? (N * sizeof(Float4)) : (N * sizeof(Float2));

    auto make_ext = [&](const std::vector<float>& mask) {
        std::vector<Float2> e(N, {0.0f, 0.0f});
        for (uint32_t i = 0; i < N; ++i) e[i] = {mask[i], 0.0f};
        return e;
    };
    std::vector<Float2> extZero(N, {0.0f, 0.0f});

    @autoreleasepool {
        id<MTLBuffer> bW = [rt.device newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
        std::memset([bW contents], 0, w_bytes);
        id<MTLBuffer> bZA = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZB = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bComm = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMeans = [rt.device newBufferWithLength:sizeof(Float4) options:MTLResourceStorageModeShared];
        std::memset([bZA contents], 0, z_bytes);
        std::memset([bZB contents], 0, z_bytes);
        std::memset([bComm contents], 0, N * sizeof(Float2));

        id<MTLBuffer> bExt0 = [rt.device newBufferWithBytes:extZero.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        std::vector<id<MTLBuffer>> bExtFull(M), bExtPriv(M);
        for (int m = 0; m < M; ++m) {
            auto ef = make_ext(pat.pFull[m]);
            auto ep = make_ext(pat.pPriv[m]);
            bExtFull[m] = [rt.device newBufferWithBytes:ef.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
            bExtPriv[m] = [rt.device newBufferWithBytes:ep.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        }

        bool ping = false;
        uint64_t total_bytes = 0;
        auto t0 = std::chrono::high_resolution_clock::now();

        auto run_seg = [&](int ticks, id<MTLBuffer> bExt, float ext_scale, bool plastic) {
            dp.ext_scale = ext_scale;
            sp.ext_scale = ext_scale;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> zin = ping ? bZB : bZA;
                id<MTLBuffer> zout = ping ? bZA : bZB;
                if constexpr (IsDual) {
                    [enc setComputePipelineState:rt.pso_dual_means];
                    [enc setBuffer:zin offset:0 atIndex:0];
                    [enc setBuffer:bMeans offset:0 atIndex:1];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:rt.pso_dual_step];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:zin offset:0 atIndex:1];
                    [enc setBuffer:bExt offset:0 atIndex:2];
                    [enc setBuffer:bMeans offset:0 atIndex:3];
                    [enc setBuffer:bComm offset:0 atIndex:4];
                    [enc setBuffer:zout offset:0 atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    total_bytes += w_bytes;

                    if (plastic) {
                        [enc setComputePipelineState:rt.pso_dual_stdp];
                        [enc setBuffer:bW offset:0 atIndex:0];
                        [enc setBuffer:zout offset:0 atIndex:1];
                        [enc setBuffer:bComm offset:0 atIndex:2];
                        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        total_bytes += 2 * w_bytes;
                    }
                } else {
                    [enc setComputePipelineState:rt.pso_single_means];
                    [enc setBuffer:zin offset:0 atIndex:0];
                    [enc setBuffer:bMeans offset:0 atIndex:1];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:rt.pso_single_step];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:zin offset:0 atIndex:1];
                    [enc setBuffer:bExt offset:0 atIndex:2];
                    [enc setBuffer:bMeans offset:0 atIndex:3];
                    [enc setBuffer:zout offset:0 atIndex:4];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    total_bytes += w_bytes;

                    if (plastic) {
                        [enc setComputePipelineState:rt.pso_single_stdp];
                        [enc setBuffer:bW offset:0 atIndex:0];
                        [enc setBuffer:zout offset:0 atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        total_bytes += 2 * w_bytes;
                    }
                }
                ping = !ping;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        auto reset_z = [&]() {
            std::memset([bZA contents], 0, z_bytes);
            std::memset([bZB contents], 0, z_bytes);
            ping = false;
        };

        // PHASE 1: ONLINE LEARNING FROM W = 0
        // Spacing gap puts consecutive exposures at ~2*pi/M on S^1 (omega0*dt = 0.0075 rad/tick)
        const int gap = (M == 3) ? 270 : 205;
        for (int m = 0; m < M; ++m) {
            run_seg(180, bExtFull[m], 1.0f, true);
            run_seg(gap, bExt0,       0.0f, true);
        }

        // PHASE 2: COMPOSITIONAL CUE PROBES (Private_m alone -> Hub recall & cross-bleed)
        double sum_hub = 0.0, sum_bleed = 0.0;
        float max_bleed = 0.0f;
        int bleed_cnt = 0;
        for (int m = 0; m < M; ++m) {
            reset_z();
            run_seg(140, bExtPriv[m], 1.0f, false);
            run_seg(200, bExt0,       0.0f, false);
            const void* zp = [ping ? bZB : bZA contents];

            double ha = 0.0; int cntH = 0;
            std::vector<double> other_amp(M, 0.0);
            std::vector<int> other_cnt(M, 0);
            for (uint32_t i = 0; i < N; ++i) {
                float r = 0.0f;
                if constexpr (IsDual) {
                    const Float4 zi = reinterpret_cast<const Float4*>(zp)[i];
                    r = std::max(h_len({zi.x, zi.y}), h_len({zi.z, zi.w}));
                } else {
                    r = h_len(reinterpret_cast<const Float2*>(zp)[i]);
                }
                if (pat.pHub[i] > 0.5f) { ha += r; cntH++; }
                for (int k = 0; k < M; ++k) {
                    if (k != m && pat.pPriv[k][i] > 0.5f) { other_amp[k] += r; other_cnt[k]++; }
                }
            }
            sum_hub += ha / std::max(1, cntH);
            for (int k = 0; k < M; ++k) {
                if (k != m) {
                    float b = static_cast<float>(other_amp[k] / std::max(1, other_cnt[k]));
                    max_bleed = std::max(max_bleed, b);
                    sum_bleed += b;
                    bleed_cnt++;
                }
            }
        }
        res.comp_hub_recall = static_cast<float>(sum_hub / M);
        res.max_cross_bleed = max_bleed;
        res.mean_cross_bleed = static_cast<float>(sum_bleed / std::max(1, bleed_cnt));

        // PHASE 3: SIMULTANEOUS M-WAY COEXISTENCE (after z = 0 reset)
        reset_z();
        for (int m = 0; m < M; ++m) {
            run_seg(160, bExtFull[m], 1.0f, false);
            run_seg((m + 1 < M) ? gap : 400, bExt0, 0.0f, false);
        }
        measure_mway_coex<IsDual>([ping ? bZB : bZA contents], pat,
                                  res.coex_n_alive, res.coex_min_cos, res.coex_min_dth_deg,
                                  res.coex_min_sin_dth, res.coex_adj_sin_dth, res.coex_R_decoy, res.finite_ok);

        auto t1 = std::chrono::high_resolution_clock::now();
        res.wall_sec = std::chrono::duration<double>(t1 - t0).count();
        res.bw_gbs = (static_cast<double>(total_bytes) / 1e9) / std::max(1e-6, res.wall_sec);
    }
    return res;
}

// ============================================================================
// C5B: 3-WAY ZERO-REWIRING CTC ROUTING (A -> B -> C AT ~120 DEG, N = 2048)
// ============================================================================
struct C5BResult {
    std::string arm;
    uint32_t N = 0;
    uint64_t seed = 0;
    bool finite_ok = true;
    double wall_sec = 0.0;
    double bw_gbs = 0.0;

    int   field_n_alive = 0;
    float field_min_dth_deg = 0.0f;
    float field_min_sin_dth = 0.0f;

    float sel_A = 0.0f, max_leak_A = 0.0f;
    float sel_B = 0.0f, max_leak_B = 0.0f;
    float sel_C = 0.0f, max_leak_C = 0.0f;
};

C5BResult run_c5b_arm(MetalRuntime& rt, uint32_t N, uint64_t seed, int arm_mode) {
    // arm_mode: 0 = CTC_3WAY_PAIRWISE_HUB, 1 = CTC_3WAY_SHARED3_HUB, 2 = RATE_3WAY_NO_CTC
    C5BResult res;
    res.arm = (arm_mode == 0) ? "CTC_3WAY_PAIRWISE_HUB"
            : (arm_mode == 1) ? "CTC_3WAY_SHARED3_HUB"
                              : "RATE_3WAY_NO_CTC";
    res.N = N;
    res.seed = seed;

    MWayPatterns pat = (arm_mode == 1)
        ? build_mway_shared_hub(N, 3, seed, 0.25f)
        : build_3way_pairwise_hub(N, seed);

    DualParamsHost dp = make_dual_params(N, pat.pat_size);
    const size_t w11_count = static_cast<size_t>(N) * N * 4;
    const size_t w12_count = static_cast<size_t>(N) * N;
    const uint64_t w11_bytes = w11_count * sizeof(Float2);
    const uint64_t w12_bytes = w12_count * sizeof(float);

    std::vector<float> W12(w12_count, 0.0f);
    std::mt19937_64 rng(seed ^ 0xC5B98765ULL);
    for (uint32_t i = 0; i < N; ++i) {
        W12[static_cast<size_t>(i) * N + i] = 0.85f;
        for (int k = 0; k < 8; ++k) W12[static_cast<size_t>(i) * N + (rng() % N)] += 0.015f;
    }

    auto make_ext = [&](const std::vector<float>& mask) {
        std::vector<Float2> e(N, {0.0f, 0.0f});
        for (uint32_t i = 0; i < N; ++i) e[i] = {mask[i], 0.0f};
        return e;
    };
    std::vector<Float2> extZero(N, {0.0f, 0.0f});

    @autoreleasepool {
        id<MTLBuffer> bW11  = [rt.device newBufferWithLength:w11_bytes options:MTLResourceStorageModeShared];
        std::memset([bW11 contents], 0, w11_bytes);
        id<MTLBuffer> bW12  = [rt.device newBufferWithBytes:W12.data() length:w12_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZA   = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZB   = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bComm = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMeans= [rt.device newBufferWithLength:sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bEA   = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bEB   = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        std::memset([bZA contents], 0, N * sizeof(Float4));
        std::memset([bZB contents], 0, N * sizeof(Float4));
        std::memset([bComm contents], 0, N * sizeof(Float2));
        std::memset([bEA contents], 0, N * sizeof(Float2));
        std::memset([bEB contents], 0, N * sizeof(Float2));

        id<MTLBuffer> bExt0 = [rt.device newBufferWithBytes:extZero.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        std::vector<id<MTLBuffer>> bExtF(3);
        for (int m = 0; m < 3; ++m) {
            auto ef = make_ext(pat.pFull[m]);
            bExtF[m] = [rt.device newBufferWithBytes:ef.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        }

        bool ping1 = false, ping2 = false;
        uint64_t total_bytes = 0;
        auto t0 = std::chrono::high_resolution_clock::now();

        auto run_field = [&](int ticks, id<MTLBuffer> bExt, float ext_scale, bool plastic) {
            dp.ext_scale = ext_scale;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> zin = ping1 ? bZB : bZA;
                id<MTLBuffer> zout = ping1 ? bZA : bZB;
                [enc setComputePipelineState:rt.pso_dual_means];
                [enc setBuffer:zin offset:0 atIndex:0];
                [enc setBuffer:bMeans offset:0 atIndex:1];
                [enc setBytes:&dp length:sizeof(dp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:rt.pso_dual_step];
                [enc setBuffer:bW11 offset:0 atIndex:0];
                [enc setBuffer:zin offset:0 atIndex:1];
                [enc setBuffer:bExt offset:0 atIndex:2];
                [enc setBuffer:bMeans offset:0 atIndex:3];
                [enc setBuffer:bComm offset:0 atIndex:4];
                [enc setBuffer:zout offset:0 atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                total_bytes += w11_bytes;

                if (plastic) {
                    [enc setComputePipelineState:rt.pso_dual_stdp];
                    [enc setBuffer:bW11 offset:0 atIndex:0];
                    [enc setBuffer:zout offset:0 atIndex:1];
                    [enc setBuffer:bComm offset:0 atIndex:2];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    total_bytes += 2 * w11_bytes;
                }
                ping1 = !ping1;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        // Online learn A, B, C from W=0 at 120 deg spacing, then settle
        for (int m = 0; m < 3; ++m) {
            run_field(180, bExtF[m], 1.0f, true);
            run_field(270, bExt0,    0.0f, true);
        }
        run_field(200, bExt0, 0.0f, false);

        // Measure live phases of A, B, C and exact angular velocity per tick
        auto get_3_phases = [&]() -> std::array<double, 3> {
            const Float4* z = reinterpret_cast<const Float4*>([ping1 ? bZB : bZA contents]);
            std::array<double, 3> th{0, 0, 0};
            for (int m = 0; m < 3; ++m) {
                double sx = 0, sy = 0;
                for (uint32_t i = 0; i < N; ++i) {
                    if (pat.pPriv[m][i] > 0.5f) { sx += z[i].x + z[i].z; sy += z[i].y + z[i].w; }
                }
                th[m] = std::atan2(sy, sx);
            }
            return th;
        };

        auto th0 = get_3_phases();
        run_field(20, bExt0, 0.0f, false);
        auto th1 = get_3_phases();
        double dth_tick = std::remainder(th1[0] - th0[0], 2.0 * M_PI) / 20.0;

        CTCParamsHost cp{};
        cp.N = N;
        cp.dt = dp.dt;
        cp.gamma = 0.65f;
        cp.omega0 = dp.omega0;
        cp.g_ff = 1.60f;
        cp.beta = 0.45f;
        cp.gate_thresh = 0.12f;
        cp.phase_blind = (arm_mode == 2) ? 1u : 0u;

        auto step_coupled = [&](int ticks, double init_phase) {
            dp.ext_scale = 0.0f;
            double ph = init_phase;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> z1_in  = ping1 ? bZB : bZA;
                id<MTLBuffer> z1_out = ping1 ? bZA : bZB;
                id<MTLBuffer> z2_in  = ping2 ? bEB : bEA;
                id<MTLBuffer> z2_out = ping2 ? bEA : bEB;

                [enc setComputePipelineState:rt.pso_dual_means];
                [enc setBuffer:z1_in offset:0 atIndex:0];
                [enc setBuffer:bMeans offset:0 atIndex:1];
                [enc setBytes:&dp length:sizeof(dp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:rt.pso_dual_step];
                [enc setBuffer:bW11 offset:0 atIndex:0];
                [enc setBuffer:z1_in offset:0 atIndex:1];
                [enc setBuffer:bExt0 offset:0 atIndex:2];
                [enc setBuffer:bMeans offset:0 atIndex:3];
                [enc setBuffer:bComm offset:0 atIndex:4];
                [enc setBuffer:z1_out offset:0 atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                total_bytes += w11_bytes;

                ph = std::remainder(ph + dth_tick, 2.0 * M_PI);
                cp.p_sig_x = static_cast<float>(std::cos(ph));
                cp.p_sig_y = static_cast<float>(std::sin(ph));

                [enc setComputePipelineState:rt.pso_ctc_step];
                [enc setBuffer:bW12 offset:0 atIndex:0];
                [enc setBuffer:z1_out offset:0 atIndex:1];
                [enc setBuffer:z2_in offset:0 atIndex:2];
                [enc setBuffer:z2_out offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                total_bytes += w12_bytes;

                ping1 = !ping1;
                ping2 = !ping2;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        auto measure_3way_exec = [&](int target, float& sel_out, float& max_leak_out) {
            const Float2* ze = reinterpret_cast<const Float2*>([ping2 ? bEB : bEA contents]);
            double amp[3] = {0, 0, 0};
            int cnt[3] = {0, 0, 0};
            for (uint32_t i = 0; i < N; ++i) {
                float r = h_len(ze[i]);
                if (!std::isfinite(r)) res.finite_ok = false;
                for (int m = 0; m < 3; ++m) {
                    if (pat.pPriv[m][i] > 0.5f) { amp[m] += r; cnt[m]++; }
                }
            }
            for (int m = 0; m < 3; ++m) amp[m] /= std::max(1, cnt[m]);
            double tot = amp[0] + amp[1] + amp[2] + 1e-6;
            sel_out = static_cast<float>(amp[target] / tot);
            double ml = 0.0;
            for (int m = 0; m < 3; ++m) if (m != target) ml = std::max(ml, amp[m] / tot);
            max_leak_out = static_cast<float>(ml);
        };

        // 3-Way Zero-Rewiring Switch: Target A -> Target B -> Target C (ZERO weight changes, NO R_exec reset!)
        auto th_now = get_3_phases();
        step_coupled(180, th_now[0]);
        measure_3way_exec(0, res.sel_A, res.max_leak_A);

        th_now = get_3_phases();
        step_coupled(180, th_now[1]);
        measure_3way_exec(1, res.sel_B, res.max_leak_B);

        th_now = get_3_phases();
        step_coupled(180, th_now[2]);
        measure_3way_exec(2, res.sel_C, res.max_leak_C);

        float dummy_cos = 0, dummy_adj = 0, dummy_dec = 0;
        measure_mway_coex<true>([ping1 ? bZB : bZA contents], pat,
                                res.field_n_alive, dummy_cos, res.field_min_dth_deg,
                                res.field_min_sin_dth, dummy_adj, dummy_dec, res.finite_ok);

        auto t1 = std::chrono::high_resolution_clock::now();
        res.wall_sec = std::chrono::duration<double>(t1 - t0).count();
        res.bw_gbs = (static_cast<double>(total_bytes) / 1e9) / std::max(1e-6, res.wall_sec);
    }
    return res;
}

} // namespace

// ============================================================================
// MAIN CLI ENTRYPOINT
// ============================================================================
int main(int argc, char** argv) {
    uint64_t seed_start = 221201;
    int n_seeds = 4;
    int n_threads = 4;
    std::string out_json;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_json = argv[++i];
    }
    (void)n_threads;

    MetalRuntime rt;
    if (!rt.init()) return 1;

    std::cout << "============================================================================\n";
    std::cout << "SO-14 Track C5: Phase-Crowding Capacity Boundary & M-Way CTC (Metal GPU)\n";
    std::cout << "Device: " << rt.device_name << " | seeds=" << seed_start << ".." << (seed_start + n_seeds - 1)
              << " (n=" << n_seeds << ")\n";
    std::cout << "============================================================================\n";

    std::ostringstream jout;
    jout << "{\n"
         << "  \"track\": \"SO-14-C5\",\n"
         << "  \"device\": \"" << rt.device_name << "\",\n"
         << "  \"seed_start\": " << seed_start << ",\n"
         << "  \"n_seeds\": " << n_seeds << ",\n"
         << "  \"c5a_capacity_boundary\": [\n";

    // EXPERIMENT C5A: M = 2, 3, 4 at N = 2048 & N = 4096
    std::cout << "\n=== EXPERIMENT C5A: Shared-Hub Capacity Boundary (25% M-Way Hub, W=0 -> Learned) ===\n";
    std::cout << std::left << std::setw(26) << "MODEL"
              << std::right << std::setw(5) << "N"
              << std::setw(3) << "M"
              << std::setw(7) << "wall"
              << std::setw(7) << "GB/s"
              << std::setw(9) << "hubRec"
              << std::setw(9) << "maxBld"
              << std::setw(8) << "alive"
              << std::setw(8) << "minCos"
              << std::setw(8) << "minDth"
              << std::setw(8) << "minSin"
              << std::setw(8) << "adjSin"
              << std::setw(8) << "R_dec" << "\n";
    std::cout << std::string(114, '-') << "\n";

    const std::vector<uint32_t> Ns = {2048, 4096};
    const std::vector<int> Ms = {2, 3, 4};
    bool first_c5a = true;

    for (uint32_t N : Ns) {
        for (int M : Ms) {
            for (int is_dual = 1; is_dual >= 0; --is_dual) {
                double sw = 0, sbw = 0, shub = 0, smaxb = 0, smeanb = 0;
                double salive = 0, sminc = 0, smind = 0, smins = 0, sadjs = 0, sdec = 0;
                bool all_fin = true;
                std::string mname;

                for (int s = 0; s < n_seeds; ++s) {
                    uint64_t sd = seed_start + static_cast<uint64_t>(s);
                    auto pat = build_mway_shared_hub(N, M, sd, 0.25f);
                    C5AResult r = is_dual ? run_c5a<true>(rt, N, M, sd, pat)
                                          : run_c5a<false>(rt, N, M, sd, pat);
                    mname = r.model;
                    all_fin = all_fin && r.finite_ok;
                    sw += r.wall_sec; sbw += r.bw_gbs;
                    shub += r.comp_hub_recall; smaxb += r.max_cross_bleed; smeanb += r.mean_cross_bleed;
                    salive += r.coex_n_alive; sminc += r.coex_min_cos;
                    smind += r.coex_min_dth_deg; smins += r.coex_min_sin_dth;
                    sadjs += r.coex_adj_sin_dth; sdec += r.coex_R_decoy;
                }
                double inv = 1.0 / n_seeds;
                std::cout << std::left << std::setw(26) << mname
                          << std::right << std::setw(5) << N
                          << std::setw(3) << M
                          << std::fixed << std::setprecision(2) << std::setw(7) << (sw * inv)
                          << std::setprecision(1) << std::setw(7) << (sbw * inv)
                          << std::setprecision(3) << std::setw(9) << (shub * inv)
                          << std::setw(9) << (smaxb * inv)
                          << std::setprecision(2) << std::setw(5) << (salive * inv) << "/" << M
                          << std::setprecision(3) << std::setw(8) << (sminc * inv)
                          << std::setprecision(1) << std::setw(8) << (smind * inv)
                          << std::setprecision(3) << std::setw(8) << (smins * inv)
                          << std::setw(8) << (sadjs * inv)
                          << std::setprecision(4) << std::setw(8) << (sdec * inv) << "\n" << std::flush;

                if (!first_c5a) jout << ",\n";
                first_c5a = false;
                jout << "    {\"model\":\"" << mname << "\",\"N\":" << N << ",\"M\":" << M
                     << ",\"finite_ok\":" << (all_fin ? "true" : "false")
                     << ",\"wall_sec\":" << (sw * inv)
                     << ",\"bw_gbs\":" << (sbw * inv)
                     << ",\"comp_hub_recall\":" << (shub * inv)
                     << ",\"max_cross_bleed\":" << (smaxb * inv)
                     << ",\"mean_cross_bleed\":" << (smeanb * inv)
                     << ",\"coex_n_alive\":" << (salive * inv)
                     << ",\"coex_min_cos\":" << (sminc * inv)
                     << ",\"coex_min_dth_deg\":" << (smind * inv)
                     << ",\"coex_min_sin_dth\":" << (smins * inv)
                     << ",\"coex_adj_sin_dth\":" << (sadjs * inv)
                     << ",\"coex_R_decoy\":" << (sdec * inv) << "}";
            }
        }
    }
    jout << "\n  ],\n  \"c5b_3way_ctc\": [\n";

    // EXPERIMENT C5B: 3-Way Zero-Rewiring CTC Routing (N = 2048)
    std::cout << "\n=== EXPERIMENT C5B: 3-Way Zero-Rewiring CTC Routing (A -> B -> C, N=2048) ===\n";
    std::cout << std::left << std::setw(24) << "ARM"
              << std::right << std::setw(7) << "wall"
              << std::setw(7) << "GB/s"
              << std::setw(8) << "R1:alv"
              << std::setw(8) << "R1:dth"
              << std::setw(8) << "R1:sin"
              << std::setw(13) << "A:sel/maxLk"
              << std::setw(13) << "B:sel/maxLk"
              << std::setw(13) << "C:sel/maxLk" << "\n";
    std::cout << std::string(101, '-') << "\n";

    const uint32_t N_c5b = 2048;
    for (int arm = 0; arm < 3; ++arm) {
        double sw = 0, sbw = 0, salv = 0, sdth = 0, ssin = 0;
        double ssA = 0, slA = 0, ssB = 0, slB = 0, ssC = 0, slC = 0;
        bool all_fin = true;
        std::string aname;

        for (int s = 0; s < n_seeds; ++s) {
            uint64_t sd = seed_start + static_cast<uint64_t>(s);
            C5BResult r = run_c5b_arm(rt, N_c5b, sd, arm);
            aname = r.arm;
            all_fin = all_fin && r.finite_ok;
            sw += r.wall_sec; sbw += r.bw_gbs;
            salv += r.field_n_alive; sdth += r.field_min_dth_deg; ssin += r.field_min_sin_dth;
            ssA += r.sel_A; slA += r.max_leak_A;
            ssB += r.sel_B; slB += r.max_leak_B;
            ssC += r.sel_C; slC += r.max_leak_C;
        }
        double inv = 1.0 / n_seeds;
        std::cout << std::left << std::setw(24) << aname
                  << std::right << std::fixed << std::setprecision(2) << std::setw(7) << (sw * inv)
                  << std::setprecision(1) << std::setw(7) << (sbw * inv)
                  << std::setprecision(2) << std::setw(5) << (salv * inv) << "/3"
                  << std::setprecision(1) << std::setw(8) << (sdth * inv)
                  << std::setprecision(3) << std::setw(8) << (ssin * inv)
                  << "  " << std::setw(5) << (ssA * inv) << "/" << std::setw(5) << (slA * inv)
                  << "  " << std::setw(5) << (ssB * inv) << "/" << std::setw(5) << (slB * inv)
                  << "  " << std::setw(5) << (ssC * inv) << "/" << std::setw(5) << (slC * inv) << "\n" << std::flush;

        if (arm > 0) jout << ",\n";
        jout << "    {\"arm\":\"" << aname << "\",\"N\":" << N_c5b
             << ",\"finite_ok\":" << (all_fin ? "true" : "false")
             << ",\"wall_sec\":" << (sw * inv)
             << ",\"bw_gbs\":" << (sbw * inv)
             << ",\"field_n_alive\":" << (salv * inv)
             << ",\"field_min_dth_deg\":" << (sdth * inv)
             << ",\"field_min_sin_dth\":" << (ssin * inv)
             << ",\"sel_A\":" << (ssA * inv) << ",\"max_leak_A\":" << (slA * inv)
             << ",\"sel_B\":" << (ssB * inv) << ",\"max_leak_B\":" << (slB * inv)
             << ",\"sel_C\":" << (ssC * inv) << ",\"max_leak_C\":" << (slC * inv) << "}";
    }
    jout << "\n  ]\n}\n";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        if (f) {
            f << jout.str();
            std::cout << "\nSaved JSON: " << out_json << "\n";
        }
    }
    return 0;
}
