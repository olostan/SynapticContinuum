// ============================================================================
// EXP-0012 SO-14 Track C4: Communication Through Coherence (CTC) &
// Non-Excising Compositional Hub Binding in Multi-Region Complex Continua
// (I33 / I30) on Apple M5 Pro Metal GPU
// ============================================================================
// Experiment C4A — Non-Excising Compositional Hub Binding (N = 1024, 2048):
//   Two overlapping compositional hypotheses A = (Private_A + Shared_Hub) and
//   B = (Private_B + Shared_Hub) with 25% shared hub (+ unpresented R_decoy),
//   learned online from W = 0.
//   Compares 3 mechanisms on the EXACT same patterns & stream:
//     1. DUAL_COMP_COMPLEX_STDP : 2-component complex continuum (z0, z1) +
//                                 local 2x2 complex STDP (ZERO hub labels,
//                                 ZERO structural hub excision: w_ph > 0.25!)
//     2. C3A_HUB_EXCISION       : Single-component complex STDP with hub
//                                 volatility pruning (w_ph -> 0, fails
//                                 compositional Private -> Hub recall!)
//     3. RATE_CODED_REAL_W      : Real rate-coded Hebbian continuum (w_ph > 0,
//                                 bleeds Private_A -> Hub -> Private_B and
//                                 fails phase separation!)
//   Tests (after full z = 0 reset to verify durable learned W):
//     - Weight preservation (w_pp, w_ph_A, w_ph_B)
//     - Compositional cue Private_A alone -> Hub recall without Private_B bleed
//     - Compositional cue Private_B alone -> Hub recall without Private_A bleed
//     - Simultaneous A + B coexistence (cos_A, cos_B, |sin(dtheta_AB)|, R_decoy)
//
// Experiment C4B — Multi-Region Communication Through Coherence (CTC, N = 1024):
//   Region 1 (R_field): Dual-component complex field sustaining overlapping A
//                       (at theta_A) and B (at theta_B, |sin(dtheta)| > 0.7).
//   Region 2 (R_exec) : Receives identical feedforward projection W_12 from
//                       R_field (both A and B project into R_exec) + CTC
//                       phase-sensitive excitability gate Re(drive * conj(p_sig)).
//   Compares 3 causal arms:
//     1. CTC_ZERO_REWIRE   : Fixed R_field & W_12; flip R_exec phase theta_A -> theta_B
//     2. CTC_LEARNED_PHASE : Starts from RANDOM phase (no hardcoded theta_A/theta_B);
//                            learns context-phase alignment via scalar significance
//                            feedback + exploratory precession + PLL locking, then
//                            tests zero-rewiring switch with feedback OFF!
//     3. RATE_NO_CTC       : Phase-blind amplitude coupling -> blended A+B (sel ~ 0.50)
//
// Compile:
//   clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
//     experiments/EXP-0012-regenerative-computational-media/src/so14_track_c4_ctc_compositional_metal.mm \
//     -o /tmp/so14_track_c4_ctc_compositional_metal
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
#error "so14_track_c4_ctc_compositional_metal.mm requires ARC (-fobjc-arc)"
#endif

namespace {

// ============================================================================
// METAL SHADERS FOR EXPERIMENTS C4A & C4B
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
    float kappa_im;
    float w_row_cap;
    float w_elem_cap;
    float r_thresh;
};

struct CTCParams {
    uint N;
    float dt;
    float gamma;
    float omega0;
    float g_ff;
    float g_rec;
    float g_inh;
    float beta;
    float gate_thresh;
    float p_sig_x;
    float p_sig_y;
    uint  phase_blind;
};

// ----------------------------------------------------------------------------
// 1. DUAL-COMPONENT COMPLEX CONTINUUM KERNELS (C4A & C4B R_field)
//    Each neuron i has float4 z = (z0.re, z0.im, z1.re, z1.im).
//    Each synapse (i, j) has 2x2 complex weight stored as 4 float2s:
//      W[(i*N + j)*4 + 0] = W^{00}_{ij}
//      W[(i*N + j)*4 + 1] = W^{01}_{ij}
//      W[(i*N + j)*4 + 2] = W^{10}_{ij}
//      W[(i*N + j)*4 + 3] = W^{11}_{ij}
// ----------------------------------------------------------------------------

// Reduce mean z_mean = (1/N) sum_i (z_{i,0} + z_{i,1})
// and nematic 2nd harmonic z_mean2 = (1/N) sum_i (z_{i,0}^2 + z_{i,1}^2)
kernel void dual_reduce_means(
    device const float4* z_in  [[buffer(0)]],
    device float4* means_out   [[buffer(1)]], // xy = z_mean, zw = z_mean2
    constant DualParams& p     [[buffer(2)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    threadgroup float4 sdata[256];
    float4 acc = float4(0.0f);
    for (uint i = tid; i < p.N; i += tg_size) {
        float4 zi = z_in[i];
        float2 z0 = zi.xy;
        float2 z1 = zi.zw;
        float2 z0_sq = float2(z0.x * z0.x - z0.y * z0.y, 2.0f * z0.x * z0.y);
        float2 z1_sq = float2(z1.x * z1.x - z1.y * z1.y, 2.0f * z1.x * z1.y);
        acc.xy += z0 + z1;
        acc.zw += z0_sq + z1_sq;
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) means_out[0] = sdata[0] / float(p.N);
}

inline float2 cmul(float2 a, float2 b) {
    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

inline float2 cconj(float2 a) {
    return float2(a.x, -a.y);
}

// Dual-component complex step with purely local compartment routing (ZERO hub labels!)
kernel void dual_complex_step(
    device const float2* W       [[buffer(0)]], // 4 * N * N float2
    device const float4* z_in    [[buffer(1)]], // N float4
    device const float2* ext_in  [[buffer(2)]], // N float2 (single external signal per neuron!)
    device const float4* means   [[buffer(3)]], // [0]: xy=z_mean, zw=z_mean2
    device const float2* comm_in [[buffer(4)]], // N float2: local learned commitment (c0, c1)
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
        float2 w00 = W[widx + 0];
        float2 w01 = W[widx + 1];
        float2 w10 = W[widx + 2];
        float2 w11 = W[widx + 3];
        acc.xy += cmul(w00, zj.xy) + cmul(w01, zj.zw);
        acc.zw += cmul(w10, zj.xy) + cmul(w11, zj.zw);
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float2 h0 = sdata[0].xy;
        float2 h1 = sdata[0].zw;
        float4 zi = z_in[row];
        float2 z0 = zi.xy;
        float2 z1 = zi.zw;
        float2 zm = means[0].xy;
        float2 zm2 = means[0].zw;
        float2 ext = ext_in[row] * p.ext_scale;
        float ext_r = length(ext);

        // Purely local compartment routing of single external input ext_i:
        // Default routes to compartment 0 unless compartment 0 is already active
        // at a conflicting phase (cos < route_conflict) OR compartment 1 has
        // stronger aligned recurrent drive h1 than h0.
        float2 ext0 = float2(0.0f);
        float2 ext1 = float2(0.0f);
        if (ext_r > 1e-5f) {
            float r0 = length(z0);
            float r1 = length(z1);
            float rh0 = length(h0);
            float rh1 = length(h1);
            float c0 = comm_in[row].x;

            bool active_conflict_0 = false;
            if (r0 > 0.20f) {
                float align0 = (z0.x * ext.x + z0.y * ext.y) / (r0 * ext_r + 1e-6f);
                if (align0 < p.route_conflict) active_conflict_0 = true;
            }
            bool h1_wins = (rh1 > rh0 + 0.08f) && (r1 > r0 || c0 > 0.20f);

            if (active_conflict_0 || h1_wins) {
                ext1 = ext;
            } else {
                ext0 = ext;
            }
        }

        // Compartment 0 Hopf + global mean inhibition + nematic quadrature repulsion
        float r0_2 = dot(z0, z0);
        float r0 = sqrt(r0_2);
        float ig0 = r0 / (r0 + 0.15f);
        float2 nem0 = cmul(zm2, cconj(z0));
        float dx0 = -p.gamma * z0.x - p.omega0 * z0.y + p.g_rec * h0.x
                    - p.g_inh * ig0 * zm.x - p.g_nem * ig0 * nem0.x
                    - p.beta * r0_2 * z0.x + ext0.x;
        float dy0 = -p.gamma * z0.y + p.omega0 * z0.x + p.g_rec * h0.y
                    - p.g_inh * ig0 * zm.y - p.g_nem * ig0 * nem0.y
                    - p.beta * r0_2 * z0.y + ext0.y;
        float2 zn0 = z0 + p.dt * float2(dx0, dy0);
        float rn0 = length(zn0);
        if (rn0 > 3.0f) zn0 *= (3.0f / rn0);

        // Compartment 1 Hopf + global mean inhibition + nematic quadrature repulsion
        float r1_2 = dot(z1, z1);
        float r1 = sqrt(r1_2);
        float ig1 = r1 / (r1 + 0.15f);
        float2 nem1 = cmul(zm2, cconj(z1));
        float dx1 = -p.gamma * z1.x - p.omega0 * z1.y + p.g_rec * h1.x
                    - p.g_inh * ig1 * zm.x - p.g_nem * ig1 * nem1.x
                    - p.beta * r1_2 * z1.x + ext1.x;
        float dy1 = -p.gamma * z1.y + p.omega0 * z1.x + p.g_rec * h1.y
                    - p.g_inh * ig1 * zm.y - p.g_nem * ig1 * nem1.y
                    - p.beta * r1_2 * z1.y + ext1.y;
        float2 zn1 = z1 + p.dt * float2(dx1, dy1);
        float rn1 = length(zn1);
        if (rn1 > 3.0f) zn1 *= (3.0f / rn1);

        z_out[row] = float4(zn0, zn1);
    }
}

// Local 2x2 Complex STDP + Turrigiano per-compartment row-norm cap
// ZERO hub excision! Updates W^{ab}_{ij} via phase-gated z_{i,a} * conj(z_{j,b}).
kernel void dual_complex_stdp(
    device float2* W           [[buffer(0)]], // 4 * N * N float2
    device const float4* z     [[buffer(1)]],
    device float2* comm_out    [[buffer(2)]], // local commitment (row_l1_c0, row_l1_c1)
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
    const float2 zi0 = zi.xy;
    const float2 zi1 = zi.zw;
    const float ri0 = length(zi0);
    const float ri1 = length(zi1);
    const bool a0 = (ri0 > p.r_thresh);
    const bool a1 = (ri1 > p.r_thresh);

    float l1_0 = 0.0f;
    float l1_1 = 0.0f;

    for (uint j = tid; j < N; j += tg_size) {
        uint widx = (row_base + j) * 4;
        if (j == row) {
            W[widx + 0] = float2(0.0f);
            W[widx + 1] = float2(0.0f);
            W[widx + 2] = float2(0.0f);
            W[widx + 3] = float2(0.0f);
            continue;
        }
        float2 w00 = W[widx + 0];
        float2 w01 = W[widx + 1];
        float2 w10 = W[widx + 2];
        float2 w11 = W[widx + 3];

        if (a0 || a1) {
            float4 zj = z[j];
            float2 zj0 = zj.xy;
            float2 zj1 = zj.zw;
            float rj0 = length(zj0);
            float rj1 = length(zj1);
            bool b0 = (rj0 > p.r_thresh);
            bool b1 = (rj1 > p.r_thresh);

            // Helper macro-like inline updates for each (a, b) pair:
            // Phase-gated complex Hebbian: if cos(z_ia, z_jb) > c_bind -> LTP toward z_ia*conj(z_jb),
            // else cross-phase anti-Hebbian decay toward 0.
            if (a0 && b0) {
                float2 prod = cmul(zi0, cconj(zj0));
                float rr = ri0 * rj0 + 1e-6f;
                float c = prod.x / rr;
                float mag = min(rr, 2.0f);
                if (c > p.c_bind) {
                    float g = (c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind);
                    w00 += p.eta_ltp * g * (prod / rr) * mag;
                } else {
                    float g_neg = (p.c_bind - c);
                    w00 *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * g_neg * mag);
                }
                float nw = length(w00);
                if (nw > p.w_elem_cap) w00 *= (p.w_elem_cap / nw);
            }
            if (a0 && b1) {
                float2 prod = cmul(zi0, cconj(zj1));
                float rr = ri0 * rj1 + 1e-6f;
                float c = prod.x / rr;
                float mag = min(rr, 2.0f);
                if (c > p.c_bind) {
                    float g = (c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind);
                    w01 += p.eta_ltp * g * (prod / rr) * mag;
                } else {
                    float g_neg = (p.c_bind - c);
                    w01 *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * g_neg * mag);
                }
                float nw = length(w01);
                if (nw > p.w_elem_cap) w01 *= (p.w_elem_cap / nw);
            }
            if (a1 && b0) {
                float2 prod = cmul(zi1, cconj(zj0));
                float rr = ri1 * rj0 + 1e-6f;
                float c = prod.x / rr;
                float mag = min(rr, 2.0f);
                if (c > p.c_bind) {
                    float g = (c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind);
                    w10 += p.eta_ltp * g * (prod / rr) * mag;
                } else {
                    float g_neg = (p.c_bind - c);
                    w10 *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * g_neg * mag);
                }
                float nw = length(w10);
                if (nw > p.w_elem_cap) w10 *= (p.w_elem_cap / nw);
            }
            if (a1 && b1) {
                float2 prod = cmul(zi1, cconj(zj1));
                float rr = ri1 * rj1 + 1e-6f;
                float c = prod.x / rr;
                float mag = min(rr, 2.0f);
                if (c > p.c_bind) {
                    float g = (c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind);
                    w11 += p.eta_ltp * g * (prod / rr) * mag;
                } else {
                    float g_neg = (p.c_bind - c);
                    w11 *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * g_neg * mag);
                }
                float nw = length(w11);
                if (nw > p.w_elem_cap) w11 *= (p.w_elem_cap / nw);
            }

            W[widx + 0] = w00;
            W[widx + 1] = w01;
            W[widx + 2] = w10;
            W[widx + 3] = w11;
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
    float row0 = snorm[0].x;
    float row1 = snorm[0].y;
    if (tid == 0) {
        comm_out[row] = float2(min(row0, p.w_row_cap), min(row1, p.w_row_cap));
    }
    if (row0 > p.w_row_cap || row1 > p.w_row_cap) {
        float sc0 = (row0 > p.w_row_cap) ? (p.w_row_cap / row0) : 1.0f;
        float sc1 = (row1 > p.w_row_cap) ? (p.w_row_cap / row1) : 1.0f;
        for (uint j = tid; j < N; j += tg_size) {
            uint widx = (row_base + j) * 4;
            if (sc0 < 1.0f) {
                W[widx + 0] *= sc0;
                W[widx + 1] *= sc0;
            }
            if (sc1 < 1.0f) {
                W[widx + 2] *= sc1;
                W[widx + 3] *= sc1;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. CONTROL 1: C3A SINGLE-COMPONENT HUB-EXCISION COMPLEX CONTINUUM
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
        acc.zw += float2(zi.x * zi.x - zi.y * zi.y, 2.0f * zi.x * zi.y);
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) means_out[0] = sdata[0] / float(p.N);
}

kernel void single_complex_step_c3a(
    device const float2* W       [[buffer(0)]],
    device const float2* z_in    [[buffer(1)]],
    device const float2* ext_in  [[buffer(2)]],
    device const float4* means   [[buffer(3)]],
    device float2* z_out         [[buffer(4)]],
    device float* v_io           [[buffer(5)]],
    constant SingleParams& p     [[buffer(6)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float2 sdata[128];
    const uint N = p.N;
    const uint base = row * N;
    float2 acc = float2(0.0f);
    for (uint j = tid; j < N; j += tg_size) {
        acc += cmul(W[base + j], z_in[j]);
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float2 h = sdata[0];
        float2 zi = z_in[row];
        float2 zm = means[0].xy;
        float2 zm2 = means[0].zw;
        float2 ext = ext_in[row] * p.ext_scale;
        float r2 = dot(zi, zi);
        float r = sqrt(r2);
        float ig = r / (r + 0.15f);
        float2 nem = cmul(zm2, cconj(zi));
        float dx = -p.gamma * zi.x - p.omega0 * zi.y + p.g_rec * h.x
                   - p.g_inh * ig * zm.x - p.g_nem * ig * nem.x - p.beta * r2 * zi.x + ext.x;
        float dy = -p.gamma * zi.y + p.omega0 * zi.x + p.g_rec * h.y
                   - p.g_inh * ig * zm.y - p.g_nem * ig * nem.y - p.beta * r2 * zi.y + ext.y;
        float2 zn = zi + p.dt * float2(dx, dy);
        float rn = length(zn);
        if (rn > 3.0f) zn *= (3.0f / rn);
        z_out[row] = zn;

        float rh = length(h);
        float conf = 0.0f;
        if (rn > p.r_thresh && rh > 0.12f) {
            float align = (zn.x * h.x + zn.y * h.y) / (rn * rh + 1e-6f);
            conf = max(0.0f, 0.92f - align);
        }
        v_io[row] = min(2.0f, 0.9998f * v_io[row] + 0.35f * conf);
    }
}

kernel void single_complex_stdp_c3a(
    device float2* W             [[buffer(0)]],
    device const float2* z       [[buffer(1)]],
    device const float* v_in     [[buffer(2)]],
    constant SingleParams& p     [[buffer(3)]],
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
    const float vi = v_in[row];

    float local_l1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        float2 w = W[base + j];
        if (j == row) {
            W[base + j] = float2(0.0f);
            continue;
        }
        if (i_act) {
            float2 zj = z[j];
            float rj = length(zj);
            if (rj > p.r_thresh) {
                float hub_vol = vi + v_in[j];
                float2 prod = cmul(zi, cconj(zj));
                float rr = ri * rj + 1e-6f;
                float c_ij = prod.x / rr;
                float s_ij = prod.y / rr;
                float mag = min(rr, 2.0f);
                if (hub_vol > 0.04f) {
                    w *= max(0.0f, 1.0f - 0.35f * hub_vol);
                } else if (c_ij > p.c_bind) {
                    float g = (c_ij - p.c_bind) / max(1e-4f, 1.0f - p.c_bind);
                    w.x += p.eta_ltp * g * mag;
                    w.y += p.eta_ltp * p.kappa_im * g * s_ij * mag;
                } else {
                    float g_neg = (p.c_bind - c_ij);
                    w.x -= p.eta_ltd * g_neg * mag;
                    w.y *= max(0.0f, 1.0f - p.eta_ltd * 2.0f * mag);
                }
                w.x = clamp(w.x, 0.0f, p.w_elem_cap);
                w.y = clamp(w.y, -0.5f * p.w_elem_cap, 0.5f * p.w_elem_cap);
                W[base + j] = w;
            }
        }
        local_l1 += length(w);
    }
    snorm[tid] = local_l1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) snorm[tid] += snorm[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_l1 = snorm[0];
    if (row_l1 > p.w_row_cap) {
        float sc = p.w_row_cap / row_l1;
        for (uint j = tid; j < N; j += tg_size) W[base + j] *= sc;
    }
}

// ----------------------------------------------------------------------------
// 3. CONTROL 2: RATE-CODED REAL-VALUED PLASTIC CONTINUUM
// ----------------------------------------------------------------------------
kernel void rate_reduce_mean(
    device const float* a_in   [[buffer(0)]],
    device float* mean_out     [[buffer(1)]],
    constant SingleParams& p   [[buffer(2)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    threadgroup float sdata[256];
    float acc = 0.0f;
    for (uint i = tid; i < p.N; i += tg_size) acc += a_in[i];
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) mean_out[0] = sdata[0] / float(p.N);
}

kernel void rate_step(
    device const float* W      [[buffer(0)]],
    device const float* a_in   [[buffer(1)]],
    device const float* ext_in [[buffer(2)]],
    device const float* a_mean [[buffer(3)]],
    device float* a_out        [[buffer(4)]],
    constant SingleParams& p   [[buffer(5)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float sdata[128];
    const uint N = p.N;
    const uint base = row * N;
    float acc = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        acc = fma(W[base + j], a_in[j], acc);
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float h = sdata[0];
        float ai = a_in[row];
        float ext = ext_in[row] * p.ext_scale;
        float ig = ai / (ai + 0.15f);
        float da = -p.gamma * ai + p.g_rec * h - p.g_inh * ig * a_mean[0] - p.beta * ai * ai * ai + ext;
        a_out[row] = clamp(ai + p.dt * da, 0.0f, 3.0f);
    }
}

kernel void rate_stdp(
    device float* W            [[buffer(0)]],
    device const float* a      [[buffer(1)]],
    constant SingleParams& p   [[buffer(2)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float snorm[128];
    const uint N = p.N;
    const uint base = row * N;
    const float ai = a[row];
    const bool i_act = (ai > p.r_thresh);

    float local_l1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        float w = W[base + j];
        if (j == row) {
            W[base + j] = 0.0f;
            continue;
        }
        if (i_act) {
            float aj = a[j];
            if (aj > p.r_thresh) {
                w = clamp(w + p.eta_ltp * min(ai * aj, 2.0f), 0.0f, p.w_elem_cap);
                W[base + j] = w;
            }
        }
        local_l1 += fabs(w);
    }
    snorm[tid] = local_l1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) snorm[tid] += snorm[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_l1 = snorm[0];
    if (row_l1 > p.w_row_cap) {
        float sc = p.w_row_cap / row_l1;
        for (uint j = tid; j < N; j += tg_size) W[base + j] *= sc;
    }
}

// ----------------------------------------------------------------------------
// 4. EXPERIMENT C4B: MULTI-REGION CTC (R_field -> W_12 -> R_exec)
//    R_exec receives complex feedforward drive_i = sum_j W12[i,j] * (z1_0[j] + z1_1[j])
//    and gates it through phase-coherent excitability Re(drive_i * conj(p_sig))
//    (or phase-blind |drive_i| for RATE_NO_CTC control).
// ----------------------------------------------------------------------------
kernel void ctc_exec_step(
    device const float* W12       [[buffer(0)]], // N x N real feedforward projection (identical for A & B!)
    device const float4* z_field  [[buffer(1)]], // Region 1 dual-component state
    device const float2* z_exec_i [[buffer(2)]], // Region 2 complex state
    device float2* z_exec_o       [[buffer(3)]], // Region 2 updated complex state
    device float2* drive_out      [[buffer(4)]], // Save raw complex drive for local PLL phase-locking
    constant CTCParams& p         [[buffer(5)]],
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
        // Phase-blind control: integrates real amplitude |z0| + |z1| with zero phase sensitivity
        for (uint j = tid; j < N; j += tg_size) {
            float w = W12[base + j];
            float4 zf = z_field[j];
            float amp = length(zf.xy) + length(zf.zw);
            acc.x = fma(w, amp, acc.x);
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
        drive_out[row] = drv;
        float2 ze = z_exec_i[row];
        float2 psig = float2(p.p_sig_x, p.p_sig_y);

        float2 gated = float2(0.0f);
        if (p.phase_blind == 0) {
            // Fries (2005/2015) CTC phase-sensitive excitability gate:
            // Only the component of incoming drive coherent with R_exec's phase p_sig passes!
            float coh = drv.x * psig.x + drv.y * psig.y;
            float eff = max(0.0f, coh - p.gate_thresh);
            gated = eff * psig;
        } else {
            // Phase-blind: passes total amplitude regardless of phase
            float eff = max(0.0f, drv.x - p.gate_thresh);
            gated = float2(eff, 0.0f);
        }

        float r2 = dot(ze, ze);
        float dx = -p.gamma * ze.x - (p.phase_blind == 0 ? p.omega0 * ze.y : 0.0f)
                   + p.g_ff * gated.x - p.beta * r2 * ze.x;
        float dy = -p.gamma * ze.y + (p.phase_blind == 0 ? p.omega0 * ze.x : 0.0f)
                   + p.g_ff * gated.y - p.beta * r2 * ze.y;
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

struct DualParamsHost {
    uint32_t N;
    float dt, gamma, omega0, g_rec, g_inh, g_nem, beta, ext_scale;
    float eta_ltp, eta_ltd, c_bind, w_row_cap, w_elem_cap, r_thresh, route_conflict;
};

struct SingleParamsHost {
    uint32_t N;
    float dt, gamma, omega0, g_rec, g_inh, g_nem, beta, ext_scale;
    float eta_ltp, eta_ltd, c_bind, kappa_im, w_row_cap, w_elem_cap, r_thresh;
};

struct CTCParamsHost {
    uint32_t N;
    float dt, gamma, omega0, g_ff, g_rec, g_inh, beta, gate_thresh;
    float p_sig_x, p_sig_y;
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
    id<MTLComputePipelineState> pso_rate_mean = nil;
    id<MTLComputePipelineState> pso_rate_step = nil;
    id<MTLComputePipelineState> pso_rate_stdp = nil;
    id<MTLComputePipelineState> pso_ctc_step = nil;
    std::string device_name;

    bool init() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::cerr << "ERROR: No Metal device available.\n";
            return false;
        }
        device_name = std::string([[device name] UTF8String]);
        queue = [device newCommandQueue];
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMetalSource];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            std::cerr << "ERROR compiling Metal shaders: "
                      << (err ? [[err localizedDescription] UTF8String] : "unknown") << "\n";
            return false;
        }
        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                std::cerr << "ERROR: Missing Metal function " << name << "\n";
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                std::cerr << "ERROR creating PSO for " << name << ": "
                          << (perr ? [[perr localizedDescription] UTF8String] : "unknown") << "\n";
            }
            return pso;
        };
        pso_dual_means   = make_pso("dual_reduce_means");
        pso_dual_step    = make_pso("dual_complex_step");
        pso_dual_stdp    = make_pso("dual_complex_stdp");
        pso_single_means = make_pso("single_reduce_means");
        pso_single_step  = make_pso("single_complex_step_c3a");
        pso_single_stdp  = make_pso("single_complex_stdp_c3a");
        pso_rate_mean    = make_pso("rate_reduce_mean");
        pso_rate_step    = make_pso("rate_step");
        pso_rate_stdp    = make_pso("rate_stdp");
        pso_ctc_step     = make_pso("ctc_exec_step");
        return pso_dual_means && pso_dual_step && pso_dual_stdp &&
               pso_single_means && pso_single_step && pso_single_stdp &&
               pso_rate_mean && pso_rate_step && pso_rate_stdp && pso_ctc_step;
    }
};

// ============================================================================
// PATTERN GENERATION (25% SHARED HUB OVERLAP + UNPRESENTED R_DECOY)
// ============================================================================
struct OverlapPatterns {
    uint32_t N = 0;
    uint32_t M = 0;
    uint32_t M_hub = 0;
    uint32_t M_priv = 0;
    std::vector<float> pA;     // Private_A + Shared_Hub
    std::vector<float> pB;     // Private_B + Shared_Hub
    std::vector<float> pPrivA; // Private_A only
    std::vector<float> pPrivB; // Private_B only
    std::vector<float> pHub;   // Shared_Hub only
    std::vector<float> pDecoy; // Unpresented R_decoy
};

OverlapPatterns build_patterns(uint32_t N, uint64_t seed, float overlap_frac = 0.25f) {
    OverlapPatterns pat;
    pat.N = N;
    pat.M = N / 8;
    pat.M_hub = static_cast<uint32_t>(std::round(overlap_frac * pat.M));
    pat.M_priv = pat.M - pat.M_hub;

    std::vector<uint32_t> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(seed ^ 0xC4A0C4B09E3779B9ULL);
    for (uint32_t i = N - 1; i > 0; --i) {
        uint32_t j = static_cast<uint32_t>(rng() % (i + 1));
        std::swap(perm[i], perm[j]);
    }

    pat.pA.assign(N, 0.0f);
    pat.pB.assign(N, 0.0f);
    pat.pPrivA.assign(N, 0.0f);
    pat.pPrivB.assign(N, 0.0f);
    pat.pHub.assign(N, 0.0f);
    pat.pDecoy.assign(N, 0.0f);

    uint32_t c = 0;
    for (uint32_t k = 0; k < pat.M_hub; ++k) {
        uint32_t u = perm[c++];
        pat.pHub[u] = 1.0f;
        pat.pA[u] = 1.0f;
        pat.pB[u] = 1.0f;
    }
    for (uint32_t k = 0; k < pat.M_priv; ++k) {
        uint32_t u = perm[c++];
        pat.pPrivA[u] = 1.0f;
        pat.pA[u] = 1.0f;
    }
    for (uint32_t k = 0; k < pat.M_priv; ++k) {
        uint32_t u = perm[c++];
        pat.pPrivB[u] = 1.0f;
        pat.pB[u] = 1.0f;
    }
    for (uint32_t k = 0; k < pat.M; ++k) {
        pat.pDecoy[perm[c++]] = 1.0f;
    }
    return pat;
}

DualParamsHost make_dual_params(uint32_t N) {
    const float M = static_cast<float>(N / 8);
    DualParamsHost p{};
    p.N = N;
    p.dt = 0.05f;
    p.gamma = 0.35f;
    p.omega0 = 0.15f;
    p.g_rec = 1.15f;
    p.g_inh = 0.85f;   // gentle global mean inhibition
    p.g_nem = 1.35f;   // 2nd-harmonic nematic repulsion -> stable 90 deg quadrature!
    p.beta = 0.45f;
    p.ext_scale = 0.0f;
    p.eta_ltp = 0.035f / M;
    p.eta_ltd = 0.050f / M;
    p.c_bind = 0.82f;
    p.w_row_cap = 1.05f;
    p.w_elem_cap = 1.30f / M;
    p.r_thresh = 0.12f;
    p.route_conflict = 0.50f;
    return p;
}

SingleParamsHost make_single_params(uint32_t N) {
    const float M_priv = 0.75f * static_cast<float>(N / 8);
    SingleParamsHost p{};
    p.N = N;
    p.dt = 0.05f;
    p.gamma = 0.35f;
    p.omega0 = 0.15f;
    p.g_rec = 1.15f;
    p.g_inh = 0.85f;
    p.g_nem = 1.35f;
    p.beta = 0.45f;
    p.ext_scale = 0.0f;
    p.eta_ltp = 0.032f / M_priv;
    p.eta_ltd = 0.055f / M_priv;
    p.c_bind = 0.85f;
    p.kappa_im = 0.20f;
    p.w_row_cap = 1.05f;
    p.w_elem_cap = 1.35f / M_priv;
    p.r_thresh = 0.12f;
    return p;
}

// ============================================================================
// CPU REFERENCE FOR DUAL-COMPONENT COMPLEX STEP (CPU <-> METAL PARITY CHECK)
// ============================================================================
inline Float2 h_cmul(Float2 a, Float2 b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
inline Float2 h_cconj(Float2 a) { return {a.x, -a.y}; }
inline float h_len(Float2 a) { return std::sqrt(a.x * a.x + a.y * a.y); }

void cpu_dual_step_ref(const std::vector<Float2>& W,
                       const std::vector<Float4>& z_in,
                       const std::vector<Float2>& ext_in,
                       const std::vector<Float2>& comm_in,
                       std::vector<Float4>& z_out,
                       const DualParamsHost& p) {
    const uint32_t N = p.N;
    Float2 zm{0, 0}, zm2{0, 0};
    for (uint32_t i = 0; i < N; ++i) {
        Float2 z0{z_in[i].x, z_in[i].y}, z1{z_in[i].z, z_in[i].w};
        zm.x += z0.x + z1.x;
        zm.y += z0.y + z1.y;
        zm2.x += (z0.x * z0.x - z0.y * z0.y) + (z1.x * z1.x - z1.y * z1.y);
        zm2.y += 2.0f * (z0.x * z0.y + z1.x * z1.y);
    }
    zm.x /= float(N); zm.y /= float(N);
    zm2.x /= float(N); zm2.y /= float(N);

    for (uint32_t i = 0; i < N; ++i) {
        Float2 h0{0, 0}, h1{0, 0};
        for (uint32_t j = 0; j < N; ++j) {
            size_t widx = (static_cast<size_t>(i) * N + j) * 4;
            Float2 zj0{z_in[j].x, z_in[j].y}, zj1{z_in[j].z, z_in[j].w};
            Float2 t0 = h_cmul(W[widx + 0], zj0);
            Float2 t1 = h_cmul(W[widx + 1], zj1);
            Float2 t2 = h_cmul(W[widx + 2], zj0);
            Float2 t3 = h_cmul(W[widx + 3], zj1);
            h0.x += t0.x + t1.x; h0.y += t0.y + t1.y;
            h1.x += t2.x + t3.x; h1.y += t2.y + t3.y;
        }
        Float2 z0{z_in[i].x, z_in[i].y}, z1{z_in[i].z, z_in[i].w};
        Float2 ext{ext_in[i].x * p.ext_scale, ext_in[i].y * p.ext_scale};
        float ext_r = h_len(ext);
        Float2 ext0{0, 0}, ext1{0, 0};
        if (ext_r > 1e-5f) {
            float r0 = h_len(z0), r1 = h_len(z1);
            float rh0 = h_len(h0), rh1 = h_len(h1);
            float c0 = comm_in[i].x;
            bool active_conflict_0 = false;
            if (r0 > 0.20f) {
                float align0 = (z0.x * ext.x + z0.y * ext.y) / (r0 * ext_r + 1e-6f);
                if (align0 < p.route_conflict) active_conflict_0 = true;
            }
            bool h1_wins = (rh1 > rh0 + 0.08f) && (r1 > r0 || c0 > 0.20f);
            if (active_conflict_0 || h1_wins) ext1 = ext;
            else ext0 = ext;
        }
        float r0_2 = z0.x * z0.x + z0.y * z0.y;
        float r0 = std::sqrt(r0_2);
        float ig0 = r0 / (r0 + 0.15f);
        Float2 nem0 = h_cmul(zm2, h_cconj(z0));
        Float2 zn0{
            z0.x + p.dt * (-p.gamma * z0.x - p.omega0 * z0.y + p.g_rec * h0.x - p.g_inh * ig0 * zm.x - p.g_nem * ig0 * nem0.x - p.beta * r0_2 * z0.x + ext0.x),
            z0.y + p.dt * (-p.gamma * z0.y + p.omega0 * z0.x + p.g_rec * h0.y - p.g_inh * ig0 * zm.y - p.g_nem * ig0 * nem0.y - p.beta * r0_2 * z0.y + ext0.y)
        };
        float rn0 = h_len(zn0);
        if (rn0 > 3.0f) { zn0.x *= 3.0f / rn0; zn0.y *= 3.0f / rn0; }

        float r1_2 = z1.x * z1.x + z1.y * z1.y;
        float r1 = std::sqrt(r1_2);
        float ig1 = r1 / (r1 + 0.15f);
        Float2 nem1 = h_cmul(zm2, h_cconj(z1));
        Float2 zn1{
            z1.x + p.dt * (-p.gamma * z1.x - p.omega0 * z1.y + p.g_rec * h1.x - p.g_inh * ig1 * zm.x - p.g_nem * ig1 * nem1.x - p.beta * r1_2 * z1.x + ext1.x),
            z1.y + p.dt * (-p.gamma * z1.y + p.omega0 * z1.x + p.g_rec * h1.y - p.g_inh * ig1 * zm.y - p.g_nem * ig1 * nem1.y - p.beta * r1_2 * z1.y + ext1.y)
        };
        float rn1 = h_len(zn1);
        if (rn1 > 3.0f) { zn1.x *= 3.0f / rn1; zn1.y *= 3.0f / rn1; }
        z_out[i] = {zn0.x, zn0.y, zn1.x, zn1.y};
    }
}

double check_cpu_metal_parity(MetalRuntime& rt, uint32_t N = 256) {
    DualParamsHost p = make_dual_params(N);
    p.ext_scale = 0.8f;
    std::mt19937_64 rng(0xC4DA7A01ULL);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

    std::vector<Float2> W(static_cast<size_t>(N) * N * 4);
    for (auto& w : W) { w.x = ud(rng) * (1.0f / N); w.y = ud(rng) * (1.0f / N); }
    std::vector<Float4> z0(N);
    std::vector<Float2> ext(N), comm(N);
    for (uint32_t i = 0; i < N; ++i) {
        z0[i] = {ud(rng), ud(rng), ud(rng), ud(rng)};
        ext[i] = {ud(rng), ud(rng)};
        comm[i] = {std::fabs(ud(rng)), std::fabs(ud(rng))};
    }

    // CPU 10 steps
    std::vector<Float4> z_cpu = z0, z_cpu_next(N);
    for (int t = 0; t < 10; ++t) {
        cpu_dual_step_ref(W, z_cpu, ext, comm, z_cpu_next, p);
        std::swap(z_cpu, z_cpu_next);
    }

    // Metal 10 steps
    @autoreleasepool {
        id<MTLBuffer> bW = [rt.device newBufferWithBytes:W.data() length:W.size() * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZA = [rt.device newBufferWithBytes:z0.data() length:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZB = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExt = [rt.device newBufferWithBytes:ext.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bComm = [rt.device newBufferWithBytes:comm.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMeans = [rt.device newBufferWithLength:sizeof(Float4) options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int t = 0; t < 10; ++t) {
            id<MTLBuffer> zin = (t % 2 == 0) ? bZA : bZB;
            id<MTLBuffer> zout = (t % 2 == 0) ? bZB : bZA;

            [enc setComputePipelineState:rt.pso_dual_means];
            [enc setBuffer:zin offset:0 atIndex:0];
            [enc setBuffer:bMeans offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:rt.pso_dual_step];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:zin offset:0 atIndex:1];
            [enc setBuffer:bExt offset:0 atIndex:2];
            [enc setBuffer:bMeans offset:0 atIndex:3];
            [enc setBuffer:bComm offset:0 atIndex:4];
            [enc setBuffer:zout offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const Float4* zm = reinterpret_cast<const Float4*>([bZA contents]);
        double max_diff = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            max_diff = std::max(max_diff, std::fabs(double(zm[i].x) - double(z_cpu[i].x)));
            max_diff = std::max(max_diff, std::fabs(double(zm[i].y) - double(z_cpu[i].y)));
            max_diff = std::max(max_diff, std::fabs(double(zm[i].z) - double(z_cpu[i].z)));
            max_diff = std::max(max_diff, std::fabs(double(zm[i].w) - double(z_cpu[i].w)));
        }
        return max_diff;
    }
}

// ============================================================================
// MEASUREMENT HELPERS FOR C4A
// ============================================================================
struct C4AResult {
    std::string model;
    uint32_t N = 0;
    uint64_t seed = 0;
    bool finite_ok = true;
    double wall_sec = 0.0;
    double bw_gbs = 0.0;

    // Learned weight structure (normalized by M_priv / M_hub)
    float w_pp = 0.0f;
    float w_ph_A = 0.0f;
    float w_ph_B = 0.0f;

    // Compositional Cue Private_A alone -> Hub recall without Private_B bleed
    float cueA_privA_amp = 0.0f;
    float cueA_hub_amp = 0.0f;
    float cueA_hub_cos = 0.0f;  // phase coherence between Hub and Private_A
    float cueA_bleed_B = 0.0f;

    // Compositional Cue Private_B alone -> Hub recall without Private_A bleed
    float cueB_privB_amp = 0.0f;
    float cueB_hub_amp = 0.0f;
    float cueB_hub_cos = 0.0f;
    float cueB_bleed_A = 0.0f;

    // Simultaneous A + B coexistence (both cued after z=0 reset)
    float coex_cos_A = 0.0f;
    float coex_cos_B = 0.0f;
    float coex_hub_A = 0.0f;   // hub activity coherent with A
    float coex_hub_B = 0.0f;   // hub activity coherent with B
    float coex_sin_dth = 0.0f;
    float coex_dth_deg = 0.0f;
    float coex_R_decoy = 0.0f;
};

// Measure dual-component state on Private_A, Private_B, Hub, Decoy
// Note: for any neuron i, its observable complex activity on component c is z_{i,c},
// and total activity amplitude is |z_{i,0}| + |z_{i,1}| (or phase-projected onto theta_A / theta_B).
void measure_dual_cue(const Float4* z, const OverlapPatterns& pat,
                      bool is_cue_A,
                      float& out_src_amp, float& out_hub_amp, float& out_hub_cos, float& out_bleed_amp) {
    const auto& pSrc = is_cue_A ? pat.pPrivA : pat.pPrivB;
    const auto& pOth = is_cue_A ? pat.pPrivB : pat.pPrivA;
    double sx = 0, sy = 0, s_amp = 0;
    double b_amp = 0;
    int cntS = 0, cntO = 0, cntH = 0;

    for (uint32_t i = 0; i < pat.N; ++i) {
        Float2 z0{z[i].x, z[i].y}, z1{z[i].z, z[i].w};
        Float2 zsum{z0.x + z1.x, z0.y + z1.y};
        float r = h_len(z0) + h_len(z1);
        if (pSrc[i] > 0.5f) { sx += zsum.x; sy += zsum.y; s_amp += r; cntS++; }
        if (pOth[i] > 0.5f) { b_amp += r; cntO++; }
    }
    double thS = std::atan2(sy, sx);
    double cs = std::cos(thS), sn = std::sin(thS);
    double h_amp = 0, h_proj = 0;
    for (uint32_t i = 0; i < pat.N; ++i) {
        if (pat.pHub[i] > 0.5f) {
            Float2 z0{z[i].x, z[i].y}, z1{z[i].z, z[i].w};
            Float2 zsum{z0.x + z1.x, z0.y + z1.y};
            float r = std::max(h_len(z0), h_len(z1));
            h_amp += r;
            h_proj += zsum.x * cs + zsum.y * sn;
            cntH++;
        }
    }
    out_src_amp = static_cast<float>(s_amp / std::max(1, cntS));
    out_hub_amp = static_cast<float>(h_amp / std::max(1, cntH));
    out_hub_cos = (out_hub_amp > 0.05f) ? static_cast<float>(std::clamp(h_proj / (h_amp + 1e-6), -1.0, 1.0)) : 0.0f;
    out_bleed_amp = static_cast<float>(b_amp / std::max(1, cntO));
}

void measure_dual_coex(const Float4* z, const OverlapPatterns& pat,
                       float& cos_A, float& cos_B, float& hub_A, float& hub_B,
                       float& sin_dth, float& dth_deg, float& R_decoy) {
    double ax = 0, ay = 0, bx = 0, by = 0, na2 = 0, nb2 = 0;
    double d_amp = 0;
    int cntA = 0, cntB = 0, cntH = 0, cntD = 0;
    for (uint32_t i = 0; i < pat.N; ++i) {
        Float2 z0{z[i].x, z[i].y}, z1{z[i].z, z[i].w};
        Float2 zsum{z0.x + z1.x, z0.y + z1.y};
        if (pat.pPrivA[i] > 0.5f) {
            ax += zsum.x; ay += zsum.y;
            na2 += zsum.x * zsum.x + zsum.y * zsum.y;
            cntA++;
        }
        if (pat.pPrivB[i] > 0.5f) {
            bx += zsum.x; by += zsum.y;
            nb2 += zsum.x * zsum.x + zsum.y * zsum.y;
            cntB++;
        }
        if (pat.pDecoy[i] > 0.5f) {
            d_amp += h_len(z0) + h_len(z1);
            cntD++;
        }
    }
    double rA = std::hypot(ax, ay), rB = std::hypot(bx, by);
    double ampA = rA / std::max(1, cntA);
    double ampB = rB / std::max(1, cntB);
    cos_A = (na2 > 1e-10 && ampA >= 0.05) ? static_cast<float>(rA / std::sqrt(cntA * na2)) : 0.0f;
    cos_B = (nb2 > 1e-10 && ampB >= 0.05) ? static_cast<float>(rB / std::sqrt(cntB * nb2)) : 0.0f;

    double thA = std::atan2(ay, ax), thB = std::atan2(by, bx);
    double cA = std::cos(thA), sA = std::sin(thA);
    double cB = std::cos(thB), sB = std::sin(thB);
    double hA = 0, hB = 0;
    for (uint32_t i = 0; i < pat.N; ++i) {
        if (pat.pHub[i] > 0.5f) {
            Float2 z0{z[i].x, z[i].y}, z1{z[i].z, z[i].w};
            double p0A = z0.x * cA + z0.y * sA;
            double p1A = z1.x * cA + z1.y * sA;
            double p0B = z0.x * cB + z0.y * sB;
            double p1B = z1.x * cB + z1.y * sB;
            hA += std::max({0.0, p0A, p1A});
            hB += std::max({0.0, p0B, p1B});
            cntH++;
        }
    }
    hub_A = static_cast<float>(hA / std::max(1, cntH));
    hub_B = static_cast<float>(hB / std::max(1, cntH));
    if (ampA >= 0.05 && ampB >= 0.05) {
        double dth = std::remainder(thA - thB, 2.0 * M_PI);
        sin_dth = static_cast<float>(std::fabs(std::sin(dth)));
        dth_deg = static_cast<float>(std::fabs(dth) * (180.0 / M_PI));
    } else {
        sin_dth = 0.0f;
        dth_deg = 0.0f;
    }
    R_decoy = static_cast<float>(d_amp / std::max(1, cntD));
}

// ============================================================================
// RUN C4A ARM 1: DUAL_COMP_COMPLEX_STDP (NON-EXCISING COMPOSITIONAL BINDING)
// ============================================================================
C4AResult run_c4a_dual(MetalRuntime& rt, uint32_t N, uint64_t seed, const OverlapPatterns& pat) {
    C4AResult res;
    res.model = "DUAL_COMP_COMPLEX_STDP";
    res.N = N;
    res.seed = seed;

    DualParamsHost p = make_dual_params(N);
    const size_t w_count = static_cast<size_t>(N) * N * 4;

    // External patterns (single complex signal per neuron, real unit vector on active pattern)
    auto make_ext = [&](const std::vector<float>& mask) {
        std::vector<Float2> e(N, {0.0f, 0.0f});
        for (uint32_t i = 0; i < N; ++i) e[i] = {mask[i], 0.0f};
        return e;
    };
    auto extA = make_ext(pat.pA);
    auto extB = make_ext(pat.pB);
    auto extPA = make_ext(pat.pPrivA);
    auto extPB = make_ext(pat.pPrivB);
    std::vector<Float2> extZero(N, {0.0f, 0.0f});

    @autoreleasepool {
        id<MTLBuffer> bW = [rt.device newBufferWithLength:w_count * sizeof(Float2) options:MTLResourceStorageModeShared];
        std::memset([bW contents], 0, w_count * sizeof(Float2)); // START FROM W = 0!
        id<MTLBuffer> bZA = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZB = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bComm = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMeans = [rt.device newBufferWithLength:sizeof(Float4) options:MTLResourceStorageModeShared];
        std::memset([bZA contents], 0, N * sizeof(Float4));
        std::memset([bZB contents], 0, N * sizeof(Float4));
        std::memset([bComm contents], 0, N * sizeof(Float2));

        id<MTLBuffer> bExt0  = [rt.device newBufferWithBytes:extZero.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtA  = [rt.device newBufferWithBytes:extA.data()    length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtB  = [rt.device newBufferWithBytes:extB.data()    length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtPA = [rt.device newBufferWithBytes:extPA.data()   length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtPB = [rt.device newBufferWithBytes:extPB.data()   length:N * sizeof(Float2) options:MTLResourceStorageModeShared];

        bool ping = false;
        uint64_t total_bytes = 0;
        const uint64_t w_bytes = w_count * sizeof(Float2);

        auto t0 = std::chrono::high_resolution_clock::now();

        auto run_seg = [&](int ticks, id<MTLBuffer> bExt, float ext_scale, bool plastic) {
            p.ext_scale = ext_scale;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> zin = ping ? bZB : bZA;
                id<MTLBuffer> zout = ping ? bZA : bZB;

                [enc setComputePipelineState:rt.pso_dual_means];
                [enc setBuffer:zin offset:0 atIndex:0];
                [enc setBuffer:bMeans offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:rt.pso_dual_step];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:zin offset:0 atIndex:1];
                [enc setBuffer:bExt offset:0 atIndex:2];
                [enc setBuffer:bMeans offset:0 atIndex:3];
                [enc setBuffer:bComm offset:0 atIndex:4];
                [enc setBuffer:zout offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                total_bytes += w_bytes;

                if (plastic) {
                    [enc setComputePipelineState:rt.pso_dual_stdp];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:zout offset:0 atIndex:1];
                    [enc setBuffer:bComm offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    total_bytes += 2 * w_bytes;
                }
                ping = !ping;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        auto reset_z = [&]() {
            std::memset([bZA contents], 0, N * sizeof(Float4));
            std::memset([bZB contents], 0, N * sizeof(Float4));
            ping = false;
        };

        // PHASE 1: ONLINE LEARNING FROM W = 0
        // Present A (220) -> quiet (210, rotates ~90 deg at omega0=0.15, dt=0.05!)
        // -> present B (220, while A is still alive -> Shared_Hub routes B to comp 1!)
        // -> quiet (300)
        run_seg(220, bExtA, 1.0f, true);
        run_seg(210, bExt0, 0.0f, true);
        run_seg(220, bExtB, 1.0f, true);
        run_seg(300, bExt0, 0.0f, true);

        // Inspect durable learned weights (sum of |W^{ab}| scaled by M)
        {
            const Float2* W = reinterpret_cast<const Float2*>([bW contents]);
            double spp = 0, sphA = 0, sphB = 0;
            uint64_t cpp = 0, cphA = 0, cphB = 0;
            for (uint32_t i = 0; i < N; ++i) {
                bool iH = pat.pHub[i] > 0.5f;
                bool iA = pat.pPrivA[i] > 0.5f;
                bool iB = pat.pPrivB[i] > 0.5f;
                if (!iH && !iA && !iB) continue;
                for (uint32_t j = 0; j < N; ++j) {
                    if (i == j) continue;
                    bool jH = pat.pHub[j] > 0.5f;
                    bool jA = pat.pPrivA[j] > 0.5f;
                    bool jB = pat.pPrivB[j] > 0.5f;
                    size_t widx = (static_cast<size_t>(i) * N + j) * 4;
                    float wmag = h_len(W[widx+0]) + h_len(W[widx+1]) + h_len(W[widx+2]) + h_len(W[widx+3]);
                    if (iA && jA) { spp += wmag; cpp++; }
                    else if ((iA && jH) || (iH && jA)) { sphA += wmag; cphA++; }
                    else if ((iB && jH) || (iH && jB)) { sphB += wmag; cphB++; }
                }
            }
            const float scaleM = static_cast<float>(pat.M);
            res.w_pp   = static_cast<float>((spp / std::max<uint64_t>(1, cpp)) * scaleM);
            res.w_ph_A = static_cast<float>((sphA / std::max<uint64_t>(1, cphA)) * scaleM);
            res.w_ph_B = static_cast<float>((sphB / std::max<uint64_t>(1, cphB)) * scaleM);
        }

        // PHASE 2: TEST COMPOSITIONAL CUE Private_A ALONE (plasticity OFF, z=0 reset!)
        reset_z();
        run_seg(160, bExtPA, 1.0f, false);
        run_seg(250, bExt0,  0.0f, false);
        {
            const Float4* z = reinterpret_cast<const Float4*>([ping ? bZB : bZA contents]);
            measure_dual_cue(z, pat, true, res.cueA_privA_amp, res.cueA_hub_amp, res.cueA_hub_cos, res.cueA_bleed_B);
        }

        // PHASE 3: TEST COMPOSITIONAL CUE Private_B ALONE (plasticity OFF, z=0 reset!)
        reset_z();
        run_seg(160, bExtPB, 1.0f, false);
        run_seg(250, bExt0,  0.0f, false);
        {
            const Float4* z = reinterpret_cast<const Float4*>([ping ? bZB : bZA contents]);
            measure_dual_cue(z, pat, false, res.cueB_privB_amp, res.cueB_hub_amp, res.cueB_hub_cos, res.cueB_bleed_A);
        }

        // PHASE 4: TEST SIMULTANEOUS A + B COEXISTENCE (plasticity OFF, z=0 reset!)
        reset_z();
        run_seg(180, bExtA, 1.0f, false);
        run_seg(210, bExt0, 0.0f, false);
        run_seg(180, bExtB, 1.0f, false);
        run_seg(500, bExt0, 0.0f, false);
        {
            const Float4* z = reinterpret_cast<const Float4*>([ping ? bZB : bZA contents]);
            for (uint32_t i = 0; i < N; ++i) {
                if (!std::isfinite(z[i].x) || !std::isfinite(z[i].y) || !std::isfinite(z[i].z) || !std::isfinite(z[i].w))
                    res.finite_ok = false;
            }
            measure_dual_coex(z, pat, res.coex_cos_A, res.coex_cos_B, res.coex_hub_A, res.coex_hub_B,
                              res.coex_sin_dth, res.coex_dth_deg, res.coex_R_decoy);
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        res.wall_sec = std::chrono::duration<double>(t1 - t0).count();
        res.bw_gbs = (static_cast<double>(total_bytes) / 1e9) / std::max(1e-6, res.wall_sec);
    }
    return res;
}

// ============================================================================
// RUN C4A ARM 2: C3A_HUB_EXCISION (SINGLE-COMPONENT HUB-PRUNING CONTROL)
// ============================================================================
C4AResult run_c4a_c3a_excision(MetalRuntime& rt, uint32_t N, uint64_t seed, const OverlapPatterns& pat) {
    C4AResult res;
    res.model = "C3A_HUB_EXCISION";
    res.N = N;
    res.seed = seed;

    SingleParamsHost p = make_single_params(N);
    const size_t w_count = static_cast<size_t>(N) * N;

    auto make_ext = [&](const std::vector<float>& mask) {
        std::vector<Float2> e(N, {0.0f, 0.0f});
        for (uint32_t i = 0; i < N; ++i) e[i] = {mask[i], 0.0f};
        return e;
    };
    auto extA = make_ext(pat.pA);
    auto extB = make_ext(pat.pB);
    auto extPA = make_ext(pat.pPrivA);
    auto extPB = make_ext(pat.pPrivB);
    std::vector<Float2> extZero(N, {0.0f, 0.0f});

    @autoreleasepool {
        id<MTLBuffer> bW = [rt.device newBufferWithLength:w_count * sizeof(Float2) options:MTLResourceStorageModeShared];
        std::memset([bW contents], 0, w_count * sizeof(Float2));
        id<MTLBuffer> bZA = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZB = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV  = [rt.device newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMeans = [rt.device newBufferWithLength:sizeof(Float4) options:MTLResourceStorageModeShared];
        std::memset([bZA contents], 0, N * sizeof(Float2));
        std::memset([bZB contents], 0, N * sizeof(Float2));
        std::memset([bV contents],  0, N * sizeof(float));

        id<MTLBuffer> bExt0  = [rt.device newBufferWithBytes:extZero.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtA  = [rt.device newBufferWithBytes:extA.data()    length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtB  = [rt.device newBufferWithBytes:extB.data()    length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtPA = [rt.device newBufferWithBytes:extPA.data()   length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtPB = [rt.device newBufferWithBytes:extPB.data()   length:N * sizeof(Float2) options:MTLResourceStorageModeShared];

        bool ping = false;
        uint64_t total_bytes = 0;
        const uint64_t w_bytes = w_count * sizeof(Float2);
        auto t0 = std::chrono::high_resolution_clock::now();

        auto run_seg = [&](int ticks, id<MTLBuffer> bExt, float ext_scale, bool plastic) {
            p.ext_scale = ext_scale;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> zin = ping ? bZB : bZA;
                id<MTLBuffer> zout = ping ? bZA : bZB;

                [enc setComputePipelineState:rt.pso_single_means];
                [enc setBuffer:zin offset:0 atIndex:0];
                [enc setBuffer:bMeans offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:rt.pso_single_step];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:zin offset:0 atIndex:1];
                [enc setBuffer:bExt offset:0 atIndex:2];
                [enc setBuffer:bMeans offset:0 atIndex:3];
                [enc setBuffer:zout offset:0 atIndex:4];
                [enc setBuffer:bV offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                total_bytes += w_bytes;

                if (plastic) {
                    [enc setComputePipelineState:rt.pso_single_stdp];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:zout offset:0 atIndex:1];
                    [enc setBuffer:bV offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    total_bytes += 2 * w_bytes;
                }
                ping = !ping;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        auto reset_z = [&]() {
            std::memset([bZA contents], 0, N * sizeof(Float2));
            std::memset([bZB contents], 0, N * sizeof(Float2));
            ping = false;
        };

        // Exact same learning schedule
        run_seg(220, bExtA, 1.0f, true);
        run_seg(210, bExt0, 0.0f, true);
        run_seg(220, bExtB, 1.0f, true);
        run_seg(300, bExt0, 0.0f, true);

        // Inspect weights
        {
            const Float2* W = reinterpret_cast<const Float2*>([bW contents]);
            double spp = 0, sphA = 0, sphB = 0;
            uint64_t cpp = 0, cphA = 0, cphB = 0;
            for (uint32_t i = 0; i < N; ++i) {
                bool iH = pat.pHub[i] > 0.5f, iA = pat.pPrivA[i] > 0.5f, iB = pat.pPrivB[i] > 0.5f;
                if (!iH && !iA && !iB) continue;
                for (uint32_t j = 0; j < N; ++j) {
                    if (i == j) continue;
                    bool jH = pat.pHub[j] > 0.5f, jA = pat.pPrivA[j] > 0.5f, jB = pat.pPrivB[j] > 0.5f;
                    float wmag = h_len(W[static_cast<size_t>(i) * N + j]);
                    if (iA && jA) { spp += wmag; cpp++; }
                    else if ((iA && jH) || (iH && jA)) { sphA += wmag; cphA++; }
                    else if ((iB && jH) || (iH && jB)) { sphB += wmag; cphB++; }
                }
            }
            const float scaleM = static_cast<float>(pat.M);
            res.w_pp   = static_cast<float>((spp / std::max<uint64_t>(1, cpp)) * scaleM);
            res.w_ph_A = static_cast<float>((sphA / std::max<uint64_t>(1, cphA)) * scaleM);
            res.w_ph_B = static_cast<float>((sphB / std::max<uint64_t>(1, cphB)) * scaleM);
        }

        auto measure_single_cue = [&](const Float2* z, bool is_cue_A,
                                      float& src_amp, float& hub_amp, float& hub_cos, float& bleed) {
            const auto& pSrc = is_cue_A ? pat.pPrivA : pat.pPrivB;
            const auto& pOth = is_cue_A ? pat.pPrivB : pat.pPrivA;
            double sx = 0, sy = 0, sa = 0, ba = 0;
            int cntS = 0, cntO = 0, cntH = 0;
            for (uint32_t i = 0; i < N; ++i) {
                float r = h_len(z[i]);
                if (pSrc[i] > 0.5f) { sx += z[i].x; sy += z[i].y; sa += r; cntS++; }
                if (pOth[i] > 0.5f) { ba += r; cntO++; }
            }
            double th = std::atan2(sy, sx), cs = std::cos(th), sn = std::sin(th);
            double ha = 0, hp = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (pat.pHub[i] > 0.5f) {
                    ha += h_len(z[i]);
                    hp += z[i].x * cs + z[i].y * sn;
                    cntH++;
                }
            }
            src_amp = static_cast<float>(sa / std::max(1, cntS));
            hub_amp = static_cast<float>(ha / std::max(1, cntH));
            hub_cos = (hub_amp > 0.05f) ? static_cast<float>(std::clamp(hp / (ha + 1e-6), -1.0, 1.0)) : 0.0f;
            bleed   = static_cast<float>(ba / std::max(1, cntO));
        };

        reset_z();
        run_seg(160, bExtPA, 1.0f, false);
        run_seg(250, bExt0,  0.0f, false);
        measure_single_cue(reinterpret_cast<const Float2*>([ping ? bZB : bZA contents]), true,
                           res.cueA_privA_amp, res.cueA_hub_amp, res.cueA_hub_cos, res.cueA_bleed_B);

        reset_z();
        run_seg(160, bExtPB, 1.0f, false);
        run_seg(250, bExt0,  0.0f, false);
        measure_single_cue(reinterpret_cast<const Float2*>([ping ? bZB : bZA contents]), false,
                           res.cueB_privB_amp, res.cueB_hub_amp, res.cueB_hub_cos, res.cueB_bleed_A);

        reset_z();
        run_seg(180, bExtA, 1.0f, false);
        run_seg(210, bExt0, 0.0f, false);
        run_seg(180, bExtB, 1.0f, false);
        run_seg(500, bExt0, 0.0f, false);
        {
            const Float2* z = reinterpret_cast<const Float2*>([ping ? bZB : bZA contents]);
            double ax = 0, ay = 0, bx = 0, by = 0, na2 = 0, nb2 = 0, da = 0;
            int cntA = 0, cntB = 0, cntH = 0, cntD = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (!std::isfinite(z[i].x) || !std::isfinite(z[i].y)) res.finite_ok = false;
                if (pat.pPrivA[i] > 0.5f) { ax += z[i].x; ay += z[i].y; na2 += z[i].x*z[i].x + z[i].y*z[i].y; cntA++; }
                if (pat.pPrivB[i] > 0.5f) { bx += z[i].x; by += z[i].y; nb2 += z[i].x*z[i].x + z[i].y*z[i].y; cntB++; }
                if (pat.pDecoy[i] > 0.5f) { da += h_len(z[i]); cntD++; }
            }
            double rA = std::hypot(ax, ay), rB = std::hypot(bx, by);
            res.coex_cos_A = (na2 > 1e-10 && rA/cntA >= 0.05) ? static_cast<float>(rA / std::sqrt(cntA * na2)) : 0.0f;
            res.coex_cos_B = (nb2 > 1e-10 && rB/cntB >= 0.05) ? static_cast<float>(rB / std::sqrt(cntB * nb2)) : 0.0f;
            double thA = std::atan2(ay, ax), thB = std::atan2(by, bx);
            double hA = 0, hB = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (pat.pHub[i] > 0.5f) {
                    hA += std::max(0.0, z[i].x * std::cos(thA) + z[i].y * std::sin(thA));
                    hB += std::max(0.0, z[i].x * std::cos(thB) + z[i].y * std::sin(thB));
                    cntH++;
                }
            }
            res.coex_hub_A = static_cast<float>(hA / std::max(1, cntH));
            res.coex_hub_B = static_cast<float>(hB / std::max(1, cntH));
            if (rA/cntA >= 0.05 && rB/cntB >= 0.05) {
                double dth = std::remainder(thA - thB, 2.0 * M_PI);
                res.coex_sin_dth = static_cast<float>(std::fabs(std::sin(dth)));
                res.coex_dth_deg = static_cast<float>(std::fabs(dth) * (180.0 / M_PI));
            }
            res.coex_R_decoy = static_cast<float>(da / std::max(1, cntD));
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        res.wall_sec = std::chrono::duration<double>(t1 - t0).count();
        res.bw_gbs = (static_cast<double>(total_bytes) / 1e9) / std::max(1e-6, res.wall_sec);
    }
    return res;
}

// ============================================================================
// RUN C4A ARM 3: RATE_CODED_REAL_W (POSITIVE REAL RATE HEBBIAN CONTROL)
// ============================================================================
C4AResult run_c4a_rate(MetalRuntime& rt, uint32_t N, uint64_t seed, const OverlapPatterns& pat) {
    C4AResult res;
    res.model = "RATE_CODED_REAL_W";
    res.N = N;
    res.seed = seed;

    SingleParamsHost p = make_single_params(N);
    p.g_inh = 0.85f;
    const size_t w_count = static_cast<size_t>(N) * N;
    std::vector<float> extZero(N, 0.0f);

    @autoreleasepool {
        id<MTLBuffer> bW = [rt.device newBufferWithLength:w_count * sizeof(float) options:MTLResourceStorageModeShared];
        std::memset([bW contents], 0, w_count * sizeof(float));
        id<MTLBuffer> bAA = [rt.device newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAB = [rt.device newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMean = [rt.device newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
        std::memset([bAA contents], 0, N * sizeof(float));
        std::memset([bAB contents], 0, N * sizeof(float));

        id<MTLBuffer> bExt0  = [rt.device newBufferWithBytes:extZero.data()    length:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtA  = [rt.device newBufferWithBytes:pat.pA.data()     length:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtB  = [rt.device newBufferWithBytes:pat.pB.data()     length:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtPA = [rt.device newBufferWithBytes:pat.pPrivA.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtPB = [rt.device newBufferWithBytes:pat.pPrivB.data() length:N * sizeof(float) options:MTLResourceStorageModeShared];

        bool ping = false;
        uint64_t total_bytes = 0;
        const uint64_t w_bytes = w_count * sizeof(float);
        auto t0 = std::chrono::high_resolution_clock::now();

        auto run_seg = [&](int ticks, id<MTLBuffer> bExt, float ext_scale, bool plastic) {
            p.ext_scale = ext_scale;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> ain = ping ? bAB : bAA;
                id<MTLBuffer> aout = ping ? bAA : bAB;

                [enc setComputePipelineState:rt.pso_rate_mean];
                [enc setBuffer:ain offset:0 atIndex:0];
                [enc setBuffer:bMean offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:rt.pso_rate_step];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:ain offset:0 atIndex:1];
                [enc setBuffer:bExt offset:0 atIndex:2];
                [enc setBuffer:bMean offset:0 atIndex:3];
                [enc setBuffer:aout offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                total_bytes += w_bytes;

                if (plastic) {
                    [enc setComputePipelineState:rt.pso_rate_stdp];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:aout offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    total_bytes += 2 * w_bytes;
                }
                ping = !ping;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        auto reset_a = [&]() {
            std::memset([bAA contents], 0, N * sizeof(float));
            std::memset([bAB contents], 0, N * sizeof(float));
            ping = false;
        };

        run_seg(220, bExtA, 1.0f, true);
        run_seg(210, bExt0, 0.0f, true);
        run_seg(220, bExtB, 1.0f, true);
        run_seg(300, bExt0, 0.0f, true);

        {
            const float* W = reinterpret_cast<const float*>([bW contents]);
            double spp = 0, sphA = 0, sphB = 0;
            uint64_t cpp = 0, cphA = 0, cphB = 0;
            for (uint32_t i = 0; i < N; ++i) {
                bool iH = pat.pHub[i] > 0.5f, iA = pat.pPrivA[i] > 0.5f, iB = pat.pPrivB[i] > 0.5f;
                if (!iH && !iA && !iB) continue;
                for (uint32_t j = 0; j < N; ++j) {
                    if (i == j) continue;
                    bool jH = pat.pHub[j] > 0.5f, jA = pat.pPrivA[j] > 0.5f, jB = pat.pPrivB[j] > 0.5f;
                    float w = W[static_cast<size_t>(i) * N + j];
                    if (iA && jA) { spp += w; cpp++; }
                    else if ((iA && jH) || (iH && jA)) { sphA += w; cphA++; }
                    else if ((iB && jH) || (iH && jB)) { sphB += w; cphB++; }
                }
            }
            const float scaleM = static_cast<float>(pat.M);
            res.w_pp   = static_cast<float>((spp / std::max<uint64_t>(1, cpp)) * scaleM);
            res.w_ph_A = static_cast<float>((sphA / std::max<uint64_t>(1, cphA)) * scaleM);
            res.w_ph_B = static_cast<float>((sphB / std::max<uint64_t>(1, cphB)) * scaleM);
        }

        auto measure_rate_cue = [&](const float* a, bool is_cue_A,
                                    float& src_amp, float& hub_amp, float& hub_cos, float& bleed) {
            const auto& pSrc = is_cue_A ? pat.pPrivA : pat.pPrivB;
            const auto& pOth = is_cue_A ? pat.pPrivB : pat.pPrivA;
            double sa = 0, ha = 0, ba = 0;
            int cntS = 0, cntH = 0, cntO = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (pSrc[i] > 0.5f) { sa += a[i]; cntS++; }
                if (pat.pHub[i] > 0.5f) { ha += a[i]; cntH++; }
                if (pOth[i] > 0.5f) { ba += a[i]; cntO++; }
            }
            src_amp = static_cast<float>(sa / std::max(1, cntS));
            hub_amp = static_cast<float>(ha / std::max(1, cntH));
            hub_cos = (hub_amp > 0.05f) ? 1.0f : 0.0f;
            bleed   = static_cast<float>(ba / std::max(1, cntO));
        };

        reset_a();
        run_seg(160, bExtPA, 1.0f, false);
        run_seg(250, bExt0,  0.0f, false);
        measure_rate_cue(reinterpret_cast<const float*>([ping ? bAB : bAA contents]), true,
                         res.cueA_privA_amp, res.cueA_hub_amp, res.cueA_hub_cos, res.cueA_bleed_B);

        reset_a();
        run_seg(160, bExtPB, 1.0f, false);
        run_seg(250, bExt0,  0.0f, false);
        measure_rate_cue(reinterpret_cast<const float*>([ping ? bAB : bAA contents]), false,
                         res.cueB_privB_amp, res.cueB_hub_amp, res.cueB_hub_cos, res.cueB_bleed_A);

        reset_a();
        run_seg(180, bExtA, 1.0f, false);
        run_seg(210, bExt0, 0.0f, false);
        run_seg(180, bExtB, 1.0f, false);
        run_seg(500, bExt0, 0.0f, false);
        {
            const float* a = reinterpret_cast<const float*>([ping ? bAB : bAA contents]);
            double sa = 0, sb = 0, na2 = 0, nb2 = 0, ha = 0, da = 0;
            int cntA = 0, cntB = 0, cntH = 0, cntD = 0;
            for (uint32_t i = 0; i < N; ++i) {
                if (!std::isfinite(a[i])) res.finite_ok = false;
                if (pat.pPrivA[i] > 0.5f) { sa += a[i]; na2 += double(a[i])*a[i]; cntA++; }
                if (pat.pPrivB[i] > 0.5f) { sb += a[i]; nb2 += double(a[i])*a[i]; cntB++; }
                if (pat.pHub[i] > 0.5f)   { ha += a[i]; cntH++; }
                if (pat.pDecoy[i] > 0.5f) { da += a[i]; cntD++; }
            }
            res.coex_cos_A = (na2 > 1e-10 && sa/cntA >= 0.05) ? static_cast<float>(sa / std::sqrt(cntA * na2)) : 0.0f;
            res.coex_cos_B = (nb2 > 1e-10 && sb/cntB >= 0.05) ? static_cast<float>(sb / std::sqrt(cntB * nb2)) : 0.0f;
            res.coex_hub_A = static_cast<float>(ha / std::max(1, cntH));
            res.coex_hub_B = res.coex_hub_A;
            res.coex_sin_dth = 0.0f; // real rate field has ZERO phase separation
            res.coex_dth_deg = 0.0f;
            res.coex_R_decoy = static_cast<float>(da / std::max(1, cntD));
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        res.wall_sec = std::chrono::duration<double>(t1 - t0).count();
        res.bw_gbs = (static_cast<double>(total_bytes) / 1e9) / std::max(1e-6, res.wall_sec);
    }
    return res;
}

// ============================================================================
// EXPERIMENT C4B: MULTI-REGION COMMUNICATION THROUGH COHERENCE (CTC, N = 1024)
// ============================================================================
struct C4BResult {
    std::string arm;
    uint32_t N = 0;
    uint64_t seed = 0;
    bool finite_ok = true;
    double wall_sec = 0.0;
    double bw_gbs = 0.0;

    // Region 1 (R_field) survival during CTC routing & zero-rewiring switch
    float field_cos_A = 0.0f;
    float field_cos_B = 0.0f;
    float field_sin_dth = 0.0f;

    // Region 2 (R_exec) routing under Context 1 (target = A)
    float ctx1_amp_A = 0.0f;
    float ctx1_amp_B = 0.0f;
    float ctx1_sel_A = 0.0f;  // amp_A / (amp_A + amp_B)
    float ctx1_leak_B = 0.0f; // amp_B / (amp_A + amp_B)

    // Region 2 (R_exec) routing under Context 2 (target = B, ZERO weight rewiring!)
    float ctx2_amp_A = 0.0f;
    float ctx2_amp_B = 0.0f;
    float ctx2_sel_B = 0.0f;  // amp_B / (amp_A + amp_B)
    float ctx2_leak_A = 0.0f; // amp_A / (amp_A + amp_B)

    // For CTC_LEARNED_PHASE: final angular lock error (degrees) without ever being given theta_A/theta_B
    float learn_err_A_deg = 0.0f;
    float learn_err_B_deg = 0.0f;
};

void measure_exec_selectivity(const Float2* z_exec, const OverlapPatterns& pat,
                              float& ampA, float& ampB, float& selA, float& leakB) {
    double sA = 0, sB = 0;
    int cA = 0, cB = 0;
    for (uint32_t i = 0; i < pat.N; ++i) {
        float r = h_len(z_exec[i]);
        if (pat.pPrivA[i] > 0.5f) { sA += r; cA++; }
        if (pat.pPrivB[i] > 0.5f) { sB += r; cB++; }
    }
    ampA = static_cast<float>(sA / std::max(1, cA));
    ampB = static_cast<float>(sB / std::max(1, cB));
    float tot = ampA + ampB + 1e-6f;
    selA = ampA / tot;
    leakB = ampB / tot;
}

// Measure current live phases (theta_A, theta_B) in R_field
void get_field_phases(const Float4* z, const OverlapPatterns& pat,
                      double& thA, double& thB, float& cosA, float& cosB, float& sinDth) {
    double ax = 0, ay = 0, bx = 0, by = 0, na2 = 0, nb2 = 0;
    int cA = 0, cB = 0;
    for (uint32_t i = 0; i < pat.N; ++i) {
        Float2 zsum{z[i].x + z[i].z, z[i].y + z[i].w};
        if (pat.pPrivA[i] > 0.5f) { ax += zsum.x; ay += zsum.y; na2 += zsum.x*zsum.x + zsum.y*zsum.y; cA++; }
        if (pat.pPrivB[i] > 0.5f) { bx += zsum.x; by += zsum.y; nb2 += zsum.x*zsum.x + zsum.y*zsum.y; cB++; }
    }
    double rA = std::hypot(ax, ay), rB = std::hypot(bx, by);
    cosA = (na2 > 1e-10 && rA/cA >= 0.05) ? static_cast<float>(rA / std::sqrt(cA * na2)) : 0.0f;
    cosB = (nb2 > 1e-10 && rB/cB >= 0.05) ? static_cast<float>(rB / std::sqrt(cB * nb2)) : 0.0f;
    thA = std::atan2(ay, ax);
    thB = std::atan2(by, bx);
    sinDth = static_cast<float>(std::fabs(std::sin(std::remainder(thA - thB, 2.0 * M_PI))));
}

C4BResult run_c4b_arm(MetalRuntime& rt, uint32_t N, uint64_t seed, int arm_mode, const OverlapPatterns& pat) {
    // arm_mode: 0 = CTC_ZERO_REWIRE, 1 = CTC_LEARNED_PHASE, 2 = RATE_NO_CTC
    C4BResult res;
    res.arm = (arm_mode == 0) ? "CTC_ZERO_REWIRE"
            : (arm_mode == 1) ? "CTC_LEARNED_PHASE"
                              : "RATE_NO_CTC";
    res.N = N;
    res.seed = seed;

    DualParamsHost dp = make_dual_params(N);
    const size_t w11_count = static_cast<size_t>(N) * N * 4;
    const size_t w12_count = static_cast<size_t>(N) * N;

    // Build identical feedforward projection W_12 (R_field -> R_exec):
    // Both A and B project identically (topographic + small random background) into R_exec!
    // ZERO phase bias in W_12 (purely real positive weights)!
    std::vector<float> W12(w12_count, 0.0f);
    std::mt19937_64 rng(seed ^ 0xC4B12345ULL);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    for (uint32_t i = 0; i < N; ++i) {
        W12[static_cast<size_t>(i) * N + i] = 0.85f;
        // Also weak distributed feedforward fan-in within same assemblies (still 100% real & symmetric for A and B)
        for (int k = 0; k < 8; ++k) {
            uint32_t j = static_cast<uint32_t>(rng() % N);
            W12[static_cast<size_t>(i) * N + j] += 0.015f;
        }
    }

    auto make_ext = [&](const std::vector<float>& mask) {
        std::vector<Float2> e(N, {0.0f, 0.0f});
        for (uint32_t i = 0; i < N; ++i) e[i] = {mask[i], 0.0f};
        return e;
    };
    auto extA = make_ext(pat.pA);
    auto extB = make_ext(pat.pB);
    std::vector<Float2> extZero(N, {0.0f, 0.0f});

    @autoreleasepool {
        id<MTLBuffer> bW11  = [rt.device newBufferWithLength:w11_count * sizeof(Float2) options:MTLResourceStorageModeShared];
        std::memset([bW11 contents], 0, w11_count * sizeof(Float2));
        id<MTLBuffer> bW12  = [rt.device newBufferWithBytes:W12.data() length:w12_count * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZA   = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZB   = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bComm = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMeans= [rt.device newBufferWithLength:sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bEA   = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bEB   = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bDrv  = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];

        std::memset([bZA contents], 0, N * sizeof(Float4));
        std::memset([bZB contents], 0, N * sizeof(Float4));
        std::memset([bComm contents], 0, N * sizeof(Float2));
        std::memset([bEA contents], 0, N * sizeof(Float2));
        std::memset([bEB contents], 0, N * sizeof(Float2));

        id<MTLBuffer> bExt0 = [rt.device newBufferWithBytes:extZero.data() length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtA = [rt.device newBufferWithBytes:extA.data()    length:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtB = [rt.device newBufferWithBytes:extB.data()    length:N * sizeof(Float2) options:MTLResourceStorageModeShared];

        bool ping1 = false;
        bool ping2 = false;
        uint64_t total_bytes = 0;
        const uint64_t w11_bytes = w11_count * sizeof(Float2);
        const uint64_t w12_bytes = w12_count * sizeof(float);
        auto t0 = std::chrono::high_resolution_clock::now();

        // Step 1: Online-learn R_field (W_11 from W=0) and establish simultaneous A + B coexistence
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

        // Learn A + B in R_field from W=0, then settle in quiet coexistence
        run_field(220, bExtA, 1.0f, true);
        run_field(210, bExt0, 0.0f, true);
        run_field(220, bExtB, 1.0f, true);
        run_field(300, bExt0, 0.0f, true);
        // Freeze W_11 and settle 200 quiet ticks
        run_field(200, bExt0, 0.0f, false);

        // Coupled R_field + R_exec step helper (advances carrier clock t_tick by 1 each tick)
        CTCParamsHost cp{};
        cp.N = N;
        cp.dt = dp.dt;
        cp.gamma = 0.65f;      // fast executive settling for crisp switching
        cp.omega0 = dp.omega0;
        cp.g_ff = 1.60f;
        cp.g_rec = 0.0f;
        cp.g_inh = 0.0f;
        cp.beta = 0.45f;
        cp.gate_thresh = 0.12f; // gates out orthogonal (cos ~ 0) and anti-phase (cos < 0) inputs!
        cp.phase_blind = (arm_mode == 2) ? 1u : 0u;

        // Helper to read R_field's global population LFP phase arg(z_mean) (purely global LFP,
        // zero knowledge of A or B!) so R_exec stays frequency-locked to R_field without drift.
        auto get_lfp_phase = [&]() -> double {
            const Float4* z = reinterpret_cast<const Float4*>([ping1 ? bZB : bZA contents]);
            double mx = 0, my = 0;
            for (uint32_t i = 0; i < N; ++i) {
                mx += z[i].x + z[i].z;
                my += z[i].y + z[i].w;
            }
            return std::atan2(my, mx);
        };

        // Measure R_field's exact effective angular velocity per tick from 20 ticks of global LFP
        double lfp0 = get_lfp_phase();
        run_field(20, bExt0, 0.0f, false);
        double lfp1 = get_lfp_phase();
        double lfp_dtheta = std::remainder(lfp1 - lfp0, 2.0 * M_PI) / 20.0;
        double carrier_phase = lfp1;

        auto step_coupled_batch = [&](int ticks, double rel_phi_sig) {
            dp.ext_scale = 0.0f;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> z1_in  = ping1 ? bZB : bZA;
                id<MTLBuffer> z1_out = ping1 ? bZA : bZB;
                id<MTLBuffer> z2_in  = ping2 ? bEB : bEA;
                id<MTLBuffer> z2_out = ping2 ? bEA : bEB;

                // 1. Advance R_field (100% FIXED W_11, ZERO external input!)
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

                // 2. Advance R_exec with CTC gate at phase (carrier_phase + rel_phi_sig)
                carrier_phase = std::remainder(carrier_phase + lfp_dtheta, 2.0 * M_PI);
                double th_sig = carrier_phase + rel_phi_sig;
                cp.p_sig_x = static_cast<float>(std::cos(th_sig));
                cp.p_sig_y = static_cast<float>(std::sin(th_sig));

                [enc setComputePipelineState:rt.pso_ctc_step];
                [enc setBuffer:bW12 offset:0 atIndex:0];
                [enc setBuffer:z1_out offset:0 atIndex:1];
                [enc setBuffer:z2_in offset:0 atIndex:2];
                [enc setBuffer:z2_out offset:0 atIndex:3];
                [enc setBuffer:bDrv offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                total_bytes += w12_bytes;

                ping1 = !ping1;
                ping2 = !ping2;
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            // Re-sync carrier_phase to live global population LFP (zero drift, zero pattern info)
            carrier_phase = get_lfp_phase();
        };

        double phi_ctx1 = 0.0;
        double phi_ctx2 = 0.0;

        if (arm_mode == 0 || arm_mode == 2) {
            // Measure live phases of A and B in R_field for zero-rewiring switch test
            double thA = 0, thB = 0;
            float cA = 0, cB = 0, sD = 0;
            get_field_phases(reinterpret_cast<const Float4*>([ping1 ? bZB : bZA contents]), pat, thA, thB, cA, cB, sD);
            phi_ctx1 = std::remainder(thA - carrier_phase, 2.0 * M_PI);
            phi_ctx2 = std::remainder(thB - carrier_phase, 2.0 * M_PI);
        } else {
            // ARM 1: CTC_LEARNED_PHASE
            // R_exec starts from RANDOM phase and NEVER sees theta_A or theta_B!
            // Learns phi_ctx1 (when A is significant) and phi_ctx2 (when B is significant)
            // purely from scalar significance feedback s(t) + exploratory precession + local PLL locking!
            std::uniform_real_distribution<double> u_ang(-M_PI, M_PI);

            auto learn_context_phase = [&](bool target_is_A) -> double {
                double rel_phi = u_ang(rng); // RANDOM initial phase!
                std::memset([bEA contents], 0, N * sizeof(Float2));
                std::memset([bEB contents], 0, N * sizeof(Float2));
                ping2 = false;

                double best_phi = rel_phi;
                float best_sig = -1e9f;

                // 60 learning epochs of 15 ticks each:
                // Explore phase when scalar significance is low; lock onto local drive via PLL when high!
                for (int ep = 0; ep < 60; ++ep) {
                    step_coupled_batch(15, rel_phi);
                    const Float2* ze = reinterpret_cast<const Float2*>([ping2 ? bEB : bEA contents]);
                    const Float2* drv = reinterpret_cast<const Float2*>([bDrv contents]);

                    // Scalar significance feedback from environment/appraisal (no phase info!)
                    float aA = 0, aB = 0, sA = 0, lB = 0;
                    measure_exec_selectivity(ze, pat, aA, aB, sA, lB);
                    float sig = target_is_A ? (aA - 1.2f * aB) : (aB - 1.2f * aA);
                    if (sig > best_sig) {
                        best_sig = sig;
                        best_phi = rel_phi;
                    }

                    if (sig < 0.45f) {
                        // Exploratory phase precession around the unit circle
                        rel_phi = std::remainder(rel_phi + 0.24, 2.0 * M_PI);
                    } else {
                        // Local PLL phase-locking onto activity-weighted incoming complex drive in R_exec!
                        // Uses ze^2 weighting so high-activity selective units dominate over any residual hub!
                        double mx = 0, my = 0;
                        for (uint32_t i = 0; i < N; ++i) {
                            float r = h_len(ze[i]);
                            float w = r * r;
                            mx += w * drv[i].x;
                            my += w * drv[i].y;
                        }
                        if (std::hypot(mx, my) > 1e-4) {
                            double th_drv = std::atan2(my, mx);
                            double th_cur = carrier_phase + rel_phi;
                            double err = std::remainder(th_drv - th_cur, 2.0 * M_PI);
                            rel_phi = std::remainder(rel_phi + 0.40 * err, 2.0 * M_PI);
                        }
                    }
                }
                return (best_sig > 0.45f) ? rel_phi : best_phi;
            };

            phi_ctx1 = learn_context_phase(true);
            phi_ctx2 = learn_context_phase(false);

            // Measure angular error of learned context phases vs true R_field phases
            double thA = 0, thB = 0;
            float cA = 0, cB = 0, sD = 0;
            get_field_phases(reinterpret_cast<const Float4*>([ping1 ? bZB : bZA contents]), pat, thA, thB, cA, cB, sD);
            res.learn_err_A_deg = static_cast<float>(std::fabs(std::remainder((carrier_phase + phi_ctx1) - thA, 2.0 * M_PI)) * (180.0 / M_PI));
            res.learn_err_B_deg = static_cast<float>(std::fabs(std::remainder((carrier_phase + phi_ctx2) - thB, 2.0 * M_PI)) * (180.0 / M_PI));
        }

        // TEST PHASE (100% FEEDBACK OFF, 100% WEIGHTS FIXED — ZERO REWIRING!)
        // Context 1 (route A) for 200 ticks
        std::memset([bEA contents], 0, N * sizeof(Float2));
        std::memset([bEB contents], 0, N * sizeof(Float2));
        ping2 = false;
        step_coupled_batch(200, phi_ctx1);
        {
            const Float2* ze = reinterpret_cast<const Float2*>([ping2 ? bEB : bEA contents]);
            measure_exec_selectivity(ze, pat, res.ctx1_amp_A, res.ctx1_amp_B, res.ctx1_sel_A, res.ctx1_leak_B);
        }

        // ZERO-REWIRING SWITCH -> Context 2 (route B) for 200 ticks (do NOT reset R_exec or R_field!)
        step_coupled_batch(200, phi_ctx2);
        {
            const Float2* ze = reinterpret_cast<const Float2*>([ping2 ? bEB : bEA contents]);
            float selA_tmp = 0, leakB_tmp = 0;
            measure_exec_selectivity(ze, pat, res.ctx2_amp_A, res.ctx2_amp_B, selA_tmp, leakB_tmp);
            res.ctx2_sel_B = leakB_tmp;
            res.ctx2_leak_A = selA_tmp;
            for (uint32_t i = 0; i < N; ++i) {
                if (!std::isfinite(ze[i].x) || !std::isfinite(ze[i].y)) res.finite_ok = false;
            }
        }

        // Verify R_field survival after the full CTC routing + zero-rewiring switch!
        {
            double thA = 0, thB = 0;
            get_field_phases(reinterpret_cast<const Float4*>([ping1 ? bZB : bZA contents]), pat,
                             thA, thB, res.field_cos_A, res.field_cos_B, res.field_sin_dth);
        }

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
    uint64_t seed_start = 221001;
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
    std::cout << "SO-14 Track C4: CTC & Non-Excising Compositional Hub Binding (Metal GPU)\n";
    std::cout << "Device: " << rt.device_name << " | seeds=" << seed_start << ".." << (seed_start + n_seeds - 1)
              << " (n=" << n_seeds << ")\n";
    std::cout << "============================================================================\n";

    // 1. CPU <-> Metal parity check
    double parity_max_diff = check_cpu_metal_parity(rt, 256);
    std::cout << "\n[Parity] CPU <-> Metal dual_complex_step (N=256, 10 ticks): max_abs_diff = "
              << std::scientific << std::setprecision(3) << parity_max_diff << std::fixed << "\n";

    std::ostringstream jout;
    jout << "{\n"
         << "  \"track\": \"SO-14-C4\",\n"
         << "  \"device\": \"" << rt.device_name << "\",\n"
         << "  \"seed_start\": " << seed_start << ",\n"
         << "  \"n_seeds\": " << n_seeds << ",\n"
         << "  \"cpu_metal_parity_max_abs_diff\": " << std::scientific << parity_max_diff << std::fixed << ",\n"
         << "  \"c4a_arms\": [\n";

    // 2. EXPERIMENT C4A: Non-Excising Compositional Hub Binding (N = 1024, 2048)
    std::cout << "\n=== EXPERIMENT C4A: Non-Excising Compositional Hub Binding (25% Hub Overlap, W=0 -> Learned) ===\n";
    std::cout << std::left << std::setw(24) << "MODEL"
              << std::right << std::setw(5) << "N"
              << std::setw(7) << "wall"
              << std::setw(7) << "GB/s"
              << std::setw(15) << "w_pp/phA/phB"
              << std::setw(13) << "cA:hub/bldB"
              << std::setw(13) << "cB:hub/bldA"
              << std::setw(11) << "coex cA/cB"
              << std::setw(7) << "sinAB"
              << std::setw(7) << "dAB"
              << std::setw(7) << "R_dec" << "\n";
    std::cout << std::string(116, '-') << "\n";

    const std::vector<uint32_t> Ns = {1024, 2048};
    bool first_c4a = true;
    for (uint32_t N : Ns) {
        for (int m = 0; m < 3; ++m) {
            double sw = 0, sbw = 0, swpp = 0, swphA = 0, swphB = 0;
            double scAh = 0, scAb = 0, scAhc = 0, scBh = 0, scBa = 0, scBhc = 0;
            double scoA = 0, scoB = 0, shA = 0, shB = 0, ssin = 0, sdth = 0, sdec = 0;
            bool all_fin = true;
            std::string mname;

            for (int s = 0; s < n_seeds; ++s) {
                uint64_t sd = seed_start + static_cast<uint64_t>(s);
                auto pat = build_patterns(N, sd, 0.25f);
                C4AResult r;
                if (m == 0) r = run_c4a_dual(rt, N, sd, pat);
                else if (m == 1) r = run_c4a_c3a_excision(rt, N, sd, pat);
                else r = run_c4a_rate(rt, N, sd, pat);

                mname = r.model;
                all_fin = all_fin && r.finite_ok;
                sw += r.wall_sec; sbw += r.bw_gbs;
                swpp += r.w_pp; swphA += r.w_ph_A; swphB += r.w_ph_B;
                scAh += r.cueA_hub_amp; scAb += r.cueA_bleed_B; scAhc += r.cueA_hub_cos;
                scBh += r.cueB_hub_amp; scBa += r.cueB_bleed_A; scBhc += r.cueB_hub_cos;
                scoA += r.coex_cos_A; scoB += r.coex_cos_B;
                shA += r.coex_hub_A; shB += r.coex_hub_B;
                ssin += r.coex_sin_dth; sdth += r.coex_dth_deg; sdec += r.coex_R_decoy;
            }
            double inv = 1.0 / n_seeds;
            std::cout << std::left << std::setw(24) << mname
                      << std::right << std::setw(5) << N
                      << std::fixed << std::setprecision(3) << std::setw(7) << (sw * inv)
                      << std::setprecision(1) << std::setw(7) << (sbw * inv)
                      << "  " << std::setprecision(2) << std::setw(4) << (swpp * inv)
                      << "/" << std::setw(4) << (swphA * inv) << "/" << std::setw(4) << (swphB * inv)
                      << "  " << std::setw(5) << (scAh * inv) << "/" << std::setw(5) << (scAb * inv)
                      << "  " << std::setw(5) << (scBh * inv) << "/" << std::setw(5) << (scBa * inv)
                      << "  " << std::setw(4) << (scoA * inv) << "/" << std::setw(4) << (scoB * inv)
                      << std::setprecision(3) << std::setw(7) << (ssin * inv)
                      << std::setprecision(1) << std::setw(7) << (sdth * inv)
                      << std::setprecision(4) << std::setw(7) << (sdec * inv) << "\n";

            if (!first_c4a) jout << ",\n";
            first_c4a = false;
            jout << "    {\"model\":\"" << mname << "\",\"N\":" << N
                 << ",\"finite_ok\":" << (all_fin ? "true" : "false")
                 << ",\"wall_sec\":" << (sw * inv)
                 << ",\"bw_gbs\":" << (sbw * inv)
                 << ",\"w_pp\":" << (swpp * inv)
                 << ",\"w_ph_A\":" << (swphA * inv)
                 << ",\"w_ph_B\":" << (swphB * inv)
                 << ",\"cueA_hub_amp\":" << (scAh * inv)
                 << ",\"cueA_hub_cos\":" << (scAhc * inv)
                 << ",\"cueA_bleed_B\":" << (scAb * inv)
                 << ",\"cueB_hub_amp\":" << (scBh * inv)
                 << ",\"cueB_hub_cos\":" << (scBhc * inv)
                 << ",\"cueB_bleed_A\":" << (scBa * inv)
                 << ",\"coex_cos_A\":" << (scoA * inv)
                 << ",\"coex_cos_B\":" << (scoB * inv)
                 << ",\"coex_hub_A\":" << (shA * inv)
                 << ",\"coex_hub_B\":" << (shB * inv)
                 << ",\"coex_sin_dth_AB\":" << (ssin * inv)
                 << ",\"coex_dth_AB_deg\":" << (sdth * inv)
                 << ",\"coex_R_decoy\":" << (sdec * inv) << "}";
        }
    }
    jout << "\n  ],\n  \"c4b_arms\": [\n";

    // 3. EXPERIMENT C4B: Multi-Region CTC (N = 1024 Metal GPU)
    std::cout << "\n=== EXPERIMENT C4B: Multi-Region Communication Through Coherence (CTC, N=1024, Zero-Rewiring Switch) ===\n";
    std::cout << std::left << std::setw(22) << "ARM"
              << std::right << std::setw(7) << "wall"
              << std::setw(7) << "GB/s"
              << std::setw(12) << "R1:cA/cB"
              << std::setw(8) << "R1:sin"
              << std::setw(14) << "Ctx1:selA/lkB"
              << std::setw(14) << "Ctx2:selB/lkA"
              << std::setw(14) << "LearnErr(deg)" << "\n";
    std::cout << std::string(98, '-') << "\n";

    const uint32_t N_c4b = 1024;
    for (int arm = 0; arm < 3; ++arm) {
        double sw = 0, sbw = 0, sfA = 0, sfB = 0, sfS = 0;
        double s1sel = 0, s1lk = 0, s1aA = 0, s1aB = 0;
        double s2sel = 0, s2lk = 0, s2aA = 0, s2aB = 0;
        double seA = 0, seB = 0;
        bool all_fin = true;
        std::string aname;

        for (int s = 0; s < n_seeds; ++s) {
            uint64_t sd = seed_start + static_cast<uint64_t>(s);
            auto pat = build_patterns(N_c4b, sd, 0.25f);
            C4BResult r = run_c4b_arm(rt, N_c4b, sd, arm, pat);
            aname = r.arm;
            all_fin = all_fin && r.finite_ok;
            sw += r.wall_sec; sbw += r.bw_gbs;
            sfA += r.field_cos_A; sfB += r.field_cos_B; sfS += r.field_sin_dth;
            s1sel += r.ctx1_sel_A; s1lk += r.ctx1_leak_B; s1aA += r.ctx1_amp_A; s1aB += r.ctx1_amp_B;
            s2sel += r.ctx2_sel_B; s2lk += r.ctx2_leak_A; s2aA += r.ctx2_amp_A; s2aB += r.ctx2_amp_B;
            seA += r.learn_err_A_deg; seB += r.learn_err_B_deg;
        }
        double inv = 1.0 / n_seeds;
        std::cout << std::left << std::setw(22) << aname
                  << std::right << std::fixed << std::setprecision(3) << std::setw(7) << (sw * inv)
                  << std::setprecision(1) << std::setw(7) << (sbw * inv)
                  << "  " << std::setprecision(3) << std::setw(4) << (sfA * inv) << "/" << std::setw(4) << (sfB * inv)
                  << std::setw(8) << (sfS * inv)
                  << "  " << std::setw(5) << (s1sel * inv) << "/" << std::setw(5) << (s1lk * inv)
                  << "  " << std::setw(5) << (s2sel * inv) << "/" << std::setw(5) << (s2lk * inv)
                  << "  " << std::setprecision(1) << std::setw(5) << (seA * inv) << "/" << std::setw(5) << (seB * inv) << "\n";

        if (arm > 0) jout << ",\n";
        jout << "    {\"arm\":\"" << aname << "\",\"N\":" << N_c4b
             << ",\"finite_ok\":" << (all_fin ? "true" : "false")
             << ",\"wall_sec\":" << (sw * inv)
             << ",\"bw_gbs\":" << (sbw * inv)
             << ",\"field_cos_A\":" << (sfA * inv)
             << ",\"field_cos_B\":" << (sfB * inv)
             << ",\"field_sin_dth_AB\":" << (sfS * inv)
             << ",\"ctx1_amp_A\":" << (s1aA * inv)
             << ",\"ctx1_amp_B\":" << (s1aB * inv)
             << ",\"ctx1_sel_A\":" << (s1sel * inv)
             << ",\"ctx1_leak_B\":" << (s1lk * inv)
             << ",\"ctx2_amp_A\":" << (s2aA * inv)
             << ",\"ctx2_amp_B\":" << (s2aB * inv)
             << ",\"ctx2_sel_B\":" << (s2sel * inv)
             << ",\"ctx2_leak_A\":" << (s2lk * inv)
             << ",\"learn_err_A_deg\":" << (seA * inv)
             << ",\"learn_err_B_deg\":" << (seB * inv) << "}";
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
