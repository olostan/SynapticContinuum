// ============================================================================
// EXP-0012 SO-14 Track C6: Breaking the M = 4 S^1 Phase-Crowding Wall via
// Higher-Dimensional Phase Geometry (S^3 Quaternions vs T^2 Dual-Band Nesting)
// (I36 / I30 / I33) on Apple M5 Pro Metal GPU
// ============================================================================
// Strictly matched state budget: float4 (4 floats / neuron) across ALL 3 models!
//   1. S1_COMPLEX_K2 : C5 Dual-Component S^1 Complex Continuum (K=2 complex,
//                      float4 state, 32 B/synapse; known to BREAK at M=4!)
//   2. S3_QUATERNION : 4D Unit-Quaternion / S^3 Continuum (q in H = R^4,
//                      float4 state, 4 B/synapse [8x smaller W!], SO(4)
//                      double-rotation + 4x4 traceless quadrupole repulsion +
//                      <q_i, q_j>_R4 phase-gated local STDP)
//   3. T2_DUAL_BAND  : Dual-Frequency Torus T^2 = S^1 x S^1 (z_slow, z_fast,
//                      float4 state, 4 B/synapse [8x smaller W!], joint-band
//                      coherence-gated STDP + dual-band repulsion)
//
// Experiment C6A — 25% Shared-Hub Capacity Sweep (M = 2, 3, 4, 5; N = 2048):
//   Tests whether S^3 / T^2 solve the M=4 private-to-private cross-bleed and
//   phase-crowding collapse while honestly measuring shared-hub pigeonhole recall.
//
// Experiment C6B — Disjoint / Pairwise-Hub Coexistence (M = 4, 5, 6) &
//   4-Way / 5-Way Zero-Rewiring CTC Routing (N = 2048):
//   Tests pure phase-manifold capacity and M-way zero-rewiring CTC switching
//   (A -> B -> C -> D and A -> B -> C -> D -> E) on S^3 vs T^2 vs S^1 vs Rate!
//
// Compile:
//   clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
//     experiments/EXP-0012-regenerative-computational-media/src/so14_track_c6_higher_dim_phase_metal.mm \
//     -o /tmp/so14_track_c6_higher_dim_phase_metal
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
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
#error "so14_track_c6_higher_dim_phase_metal.mm requires ARC (-fobjc-arc)"
#endif

namespace {

// ============================================================================
// METAL SHADERS FOR TRACK C6 (S1_COMPLEX_K2, S3_QUATERNION, T2_DUAL_BAND, CTC)
// ============================================================================
static const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct DualParams {
    uint N;
    float dt, gamma, omega0, g_rec, g_inh, g_nem, beta, ext_scale;
    float eta_ltp, eta_ltd, c_bind, w_row_cap, w_elem_cap, r_thresh, route_conflict;
};

struct HighDimParams {
    uint N;
    float dt, gamma, omega1, omega2, g_rec, g_inh, g_nem, beta, ext_scale;
    float eta_ltp, eta_ltd, c_bind, w_row_cap, w_elem_cap, r_thresh;
};

struct CTCParams {
    uint N;
    float dt, gamma, omega1, omega2, g_ff, beta, gate_thresh;
    float4 p_sig;
    uint mode; // 0 = S3 dot gate, 1 = T2 joint-band AND gate, 2 = S1_K2 dot gate, 3 = phase-blind
};

inline float2 cmul(float2 a, float2 b) {
    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}
inline float2 cconj(float2 a) { return float2(a.x, -a.y); }

// ----------------------------------------------------------------------------
// 1. S1_COMPLEX_K2 (C5 Baseline, float4 = 2 complex compartments)
// ----------------------------------------------------------------------------
kernel void s1_reduce_means(
    device const float4* z_in [[buffer(0)]],
    device float4* means_out  [[buffer(1)]],
    constant DualParams& p    [[buffer(2)]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tg_size              [[threads_per_threadgroup]]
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

kernel void s1_step(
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
    const uint rb = row * N;
    float4 acc = float4(0.0f);
    for (uint j = tid; j < N; j += tg_size) {
        float4 zj = z_in[j];
        uint wi = (rb + j) * 4;
        acc.xy += cmul(W[wi+0], zj.xy) + cmul(W[wi+1], zj.zw);
        acc.zw += cmul(W[wi+2], zj.xy) + cmul(W[wi+3], zj.zw);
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
            bool conf0 = (r0 > 0.20f) && ((z0.x*ext.x + z0.y*ext.y) / (r0*ext_r + 1e-6f) < p.route_conflict);
            bool h1w = (rh1 > rh0 + 0.08f) && (r1 > r0 || comm_in[row].x > 0.20f);
            if (conf0 || h1w) ext1 = ext; else ext0 = ext;
        }
        float r0_2 = dot(z0, z0); float r0 = sqrt(r0_2); float ig0 = r0 / (r0 + 0.15f);
        float2 nem0 = cmul(zm2, cconj(z0));
        float2 zn0 = z0 + p.dt * float2(
            -p.gamma*z0.x - p.omega0*z0.y + p.g_rec*h0.x - p.g_inh*ig0*zm.x - p.g_nem*ig0*nem0.x - p.beta*r0_2*z0.x + ext0.x,
            -p.gamma*z0.y + p.omega0*z0.x + p.g_rec*h0.y - p.g_inh*ig0*zm.y - p.g_nem*ig0*nem0.y - p.beta*r0_2*z0.y + ext0.y);
        float rn0 = length(zn0); if (rn0 > 3.0f) zn0 *= (3.0f / rn0);

        float r1_2 = dot(z1, z1); float r1 = sqrt(r1_2); float ig1 = r1 / (r1 + 0.15f);
        float2 nem1 = cmul(zm2, cconj(z1));
        float2 zn1 = z1 + p.dt * float2(
            -p.gamma*z1.x - p.omega0*z1.y + p.g_rec*h1.x - p.g_inh*ig1*zm.x - p.g_nem*ig1*nem1.x - p.beta*r1_2*z1.x + ext1.x,
            -p.gamma*z1.y + p.omega0*z1.x + p.g_rec*h1.y - p.g_inh*ig1*zm.y - p.g_nem*ig1*nem1.y - p.beta*r1_2*z1.y + ext1.y);
        float rn1 = length(zn1); if (rn1 > 3.0f) zn1 *= (3.0f / rn1);
        z_out[row] = float4(zn0, zn1);
    }
}

kernel void s1_stdp(
    device float2* W       [[buffer(0)]],
    device const float4* z [[buffer(1)]],
    device float2* comm_o  [[buffer(2)]],
    constant DualParams& p [[buffer(3)]],
    uint row               [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint tg_size           [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float2 snorm[128];
    const uint N = p.N;
    const uint rb = row * N;
    const float4 zi = z[row];
    const float2 zi0 = zi.xy, zi1 = zi.zw;
    const float ri0 = length(zi0), ri1 = length(zi1);
    const bool a0 = (ri0 > p.r_thresh), a1 = (ri1 > p.r_thresh);
    float l1_0 = 0.0f, l1_1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        uint wi = (rb + j) * 4;
        if (j == row) { W[wi+0]=W[wi+1]=W[wi+2]=W[wi+3]=float2(0.0f); continue; }
        float2 w00=W[wi+0], w01=W[wi+1], w10=W[wi+2], w11=W[wi+3];
        if (a0 || a1) {
            float4 zj = z[j];
            float2 zj0 = zj.xy, zj1 = zj.zw;
            float rj0 = length(zj0), rj1 = length(zj1);
            bool b0 = (rj0 > p.r_thresh), b1 = (rj1 > p.r_thresh);
            if (a0 && b0) {
                float2 pr = cmul(zi0, cconj(zj0)); float rr = ri0*rj0+1e-6f; float c = pr.x/rr; float m = min(rr,2.0f);
                if (c > p.c_bind) w00 += p.eta_ltp*((c-p.c_bind)/max(1e-4f,1.0f-p.c_bind))*(pr/rr)*m;
                else w00 *= max(0.0f, 1.0f - p.eta_ltd*4.0f*(p.c_bind-c)*m);
                float nw = length(w00); if (nw > p.w_elem_cap) w00 *= (p.w_elem_cap/nw);
            }
            if (a0 && b1) {
                float2 pr = cmul(zi0, cconj(zj1)); float rr = ri0*rj1+1e-6f; float c = pr.x/rr; float m = min(rr,2.0f);
                if (c > p.c_bind) w01 += p.eta_ltp*((c-p.c_bind)/max(1e-4f,1.0f-p.c_bind))*(pr/rr)*m;
                else w01 *= max(0.0f, 1.0f - p.eta_ltd*4.0f*(p.c_bind-c)*m);
                float nw = length(w01); if (nw > p.w_elem_cap) w01 *= (p.w_elem_cap/nw);
            }
            if (a1 && b0) {
                float2 pr = cmul(zi1, cconj(zj0)); float rr = ri1*rj0+1e-6f; float c = pr.x/rr; float m = min(rr,2.0f);
                if (c > p.c_bind) w10 += p.eta_ltp*((c-p.c_bind)/max(1e-4f,1.0f-p.c_bind))*(pr/rr)*m;
                else w10 *= max(0.0f, 1.0f - p.eta_ltd*4.0f*(p.c_bind-c)*m);
                float nw = length(w10); if (nw > p.w_elem_cap) w10 *= (p.w_elem_cap/nw);
            }
            if (a1 && b1) {
                float2 pr = cmul(zi1, cconj(zj1)); float rr = ri1*rj1+1e-6f; float c = pr.x/rr; float m = min(rr,2.0f);
                if (c > p.c_bind) w11 += p.eta_ltp*((c-p.c_bind)/max(1e-4f,1.0f-p.c_bind))*(pr/rr)*m;
                else w11 *= max(0.0f, 1.0f - p.eta_ltd*4.0f*(p.c_bind-c)*m);
                float nw = length(w11); if (nw > p.w_elem_cap) w11 *= (p.w_elem_cap/nw);
            }
            W[wi+0]=w00; W[wi+1]=w01; W[wi+2]=w10; W[wi+3]=w11;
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
    float r0 = snorm[0].x, r1 = snorm[0].y;
    if (tid == 0) comm_o[row] = float2(min(r0, p.w_row_cap), min(r1, p.w_row_cap));
    if (r0 > p.w_row_cap || r1 > p.w_row_cap) {
        float sc0 = (r0 > p.w_row_cap) ? (p.w_row_cap / r0) : 1.0f;
        float sc1 = (r1 > p.w_row_cap) ? (p.w_row_cap / r1) : 1.0f;
        for (uint j = tid; j < N; j += tg_size) {
            uint wi = (rb + j) * 4;
            if (sc0 < 1.0f) { W[wi+0]*=sc0; W[wi+1]*=sc0; }
            if (sc1 < 1.0f) { W[wi+2]*=sc1; W[wi+3]*=sc1; }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. S3_QUATERNION CONTINUUM (q in H = R^4, float4/neuron, real scalar W: 4 B/syn)
//    Mean-field moments: q_mean (float4) + traceless 4x4 quadrupole Q_mean
//    (packed as 5 float4s: [0]=q_mean, [1..4]=rows of Q_mean).
// ----------------------------------------------------------------------------
kernel void s3_reduce_moments(
    device const float4* q_in   [[buffer(0)]],
    device float4* moments_out  [[buffer(1)]], // 5 float4s: [0]=q_mean, [1..4]=Q_mean rows
    constant HighDimParams& p   [[buffer(2)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    threadgroup float4 sm[256];
    threadgroup float4 sq0[256];
    threadgroup float4 sq1[256];
    threadgroup float4 sq2[256];
    threadgroup float4 sq3[256];

    float4 am = float4(0.0f);
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (uint i = tid; i < p.N; i += tg_size) {
        float4 q = q_in[i];
        float r2_4 = 0.25f * dot(q, q);
        am += q;
        a0 += q.x * q - float4(r2_4, 0, 0, 0);
        a1 += q.y * q - float4(0, r2_4, 0, 0);
        a2 += q.z * q - float4(0, 0, r2_4, 0);
        a3 += q.w * q - float4(0, 0, 0, r2_4);
    }
    sm[tid] = am; sq0[tid] = a0; sq1[tid] = a1; sq2[tid] = a2; sq3[tid] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sm[tid]  += sm[tid + s];
            sq0[tid] += sq0[tid + s];
            sq1[tid] += sq1[tid + s];
            sq2[tid] += sq2[tid + s];
            sq3[tid] += sq3[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float invN = 1.0f / float(p.N);
        moments_out[0] = sm[0]  * invN;
        moments_out[1] = sq0[0] * invN;
        moments_out[2] = sq1[0] * invN;
        moments_out[3] = sq2[0] * invN;
        moments_out[4] = sq3[0] * invN;
    }
}

kernel void s3_step(
    device const float* W       [[buffer(0)]],
    device const float4* q_in   [[buffer(1)]],
    device const float4* ext_in [[buffer(2)]],
    device const float4* mom    [[buffer(3)]],
    device float4* q_out        [[buffer(4)]],
    constant HighDimParams& p   [[buffer(5)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float4 sdata[128];
    const uint N = p.N;
    const uint base = row * N;
    float4 acc = float4(0.0f);
    for (uint j = tid; j < N; j += tg_size) {
        acc += W[base + j] * q_in[j];
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float4 h = sdata[0];
        float4 q = q_in[row];
        float4 qm = mom[0];
        float4 ext = ext_in[row] * p.ext_scale;

        float r2 = dot(q, q);
        float r = sqrt(r2);
        float ig = r / (r + 0.15f);

        // Quadrupole repulsion force Q_mean * q (pushes hypotheses into all 4D of S^3!)
        float4 nem = float4(dot(mom[1], q), dot(mom[2], q), dot(mom[3], q), dot(mom[4], q));

        // SO(4) isoclinic double-rotation: (x,y) at omega1, (z,w) at omega2
        float4 rot = float4(-p.omega1 * q.y, p.omega1 * q.x, -p.omega2 * q.w, p.omega2 * q.z);

        float4 dq = -p.gamma * q + rot + p.g_rec * h
                    - p.g_inh * ig * qm - p.g_nem * ig * nem
                    - p.beta * r2 * q + ext;
        float4 qn = q + p.dt * dq;
        float rn = length(qn);
        if (rn > 3.0f) qn *= (3.0f / rn);
        q_out[row] = qn;
    }
}

kernel void s3_stdp(
    device float* W             [[buffer(0)]],
    device const float4* q      [[buffer(1)]],
    constant HighDimParams& p   [[buffer(2)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float snorm[128];
    const uint N = p.N;
    const uint base = row * N;
    const float4 qi = q[row];
    const float ri = length(qi);
    const bool i_act = (ri > p.r_thresh);

    float l1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        if (j == row) { W[base + j] = 0.0f; continue; }
        float w = W[base + j];
        if (i_act) {
            float4 qj = q[j];
            float rj = length(qj);
            if (rj > p.r_thresh) {
                // Re(q_i * conj(q_j)) = <q_i, q_j>_{R^4}
                float rr = ri * rj + 1e-6f;
                float c = dot(qi, qj) / rr;
                float mag = min(rr, 2.0f);
                if (c > p.c_bind) {
                    float g = (c - p.c_bind) / max(1e-4f, 1.0f - p.c_bind);
                    w += p.eta_ltp * g * mag;
                } else {
                    w *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * (p.c_bind - c) * mag);
                }
                w = clamp(w, 0.0f, p.w_elem_cap);
                W[base + j] = w;
            }
        }
        l1 += fabs(w);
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
// 3. T2_DUAL_BAND CONTINUUM (S^1 x S^1: z1 at omega1, z2 at omega2; float4/neuron)
//    Two independent Hopf limit cycles per neuron (each radius ~ 1), coupled by
//    joint-band coherence min(cos(dth1), cos(dth2)) > c_bind and 4D torus repulsion.
// ----------------------------------------------------------------------------
kernel void t2_step(
    device const float* W       [[buffer(0)]],
    device const float4* z_in   [[buffer(1)]],
    device const float4* ext_in [[buffer(2)]],
    device const float4* mom    [[buffer(3)]], // same 4D moments (q_mean, Q_mean) on T^2 subset R^4!
    device float4* z_out        [[buffer(4)]],
    constant HighDimParams& p   [[buffer(5)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float4 sdata[128];
    const uint N = p.N;
    const uint base = row * N;
    float4 acc = float4(0.0f);
    for (uint j = tid; j < N; j += tg_size) {
        acc += W[base + j] * z_in[j];
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float4 h = sdata[0];
        float4 zi = z_in[row];
        float2 z1 = zi.xy, z2 = zi.zw;
        float4 qm = mom[0];
        float4 nem = float4(dot(mom[1], zi), dot(mom[2], zi), dot(mom[3], zi), dot(mom[4], zi));
        float4 ext = ext_in[row] * p.ext_scale;

        // Band 1 (slow) Hopf + torus repulsion
        float r1_2 = dot(z1, z1); float r1 = sqrt(r1_2); float ig1 = r1 / (r1 + 0.15f);
        float2 zn1 = z1 + p.dt * float2(
            -p.gamma*z1.x - p.omega1*z1.y + p.g_rec*h.x - p.g_inh*ig1*qm.x - p.g_nem*ig1*nem.x - p.beta*r1_2*z1.x + ext.x,
            -p.gamma*z1.y + p.omega1*z1.x + p.g_rec*h.y - p.g_inh*ig1*qm.y - p.g_nem*ig1*nem.y - p.beta*r1_2*z1.y + ext.y);
        float rn1 = length(zn1); if (rn1 > 2.5f) zn1 *= (2.5f / rn1);

        // Band 2 (fast) Hopf + torus repulsion
        float r2_2 = dot(z2, z2); float r2 = sqrt(r2_2); float ig2 = r2 / (r2 + 0.15f);
        float2 zn2 = z2 + p.dt * float2(
            -p.gamma*z2.x - p.omega2*z2.y + p.g_rec*h.z - p.g_inh*ig2*qm.z - p.g_nem*ig2*nem.z - p.beta*r2_2*z2.x + ext.z,
            -p.gamma*z2.y + p.omega2*z2.x + p.g_rec*h.w - p.g_inh*ig2*qm.w - p.g_nem*ig2*nem.w - p.beta*r2_2*z2.y + ext.w);
        float rn2 = length(zn2); if (rn2 > 2.5f) zn2 *= (2.5f / rn2);

        z_out[row] = float4(zn1, zn2);
    }
}

kernel void t2_stdp(
    device float* W             [[buffer(0)]],
    device const float4* z      [[buffer(1)]],
    constant HighDimParams& p   [[buffer(2)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float snorm[128];
    const uint N = p.N;
    const uint base = row * N;
    const float4 zi = z[row];
    const float r1i = length(zi.xy), r2i = length(zi.zw);
    const bool i_act = (r1i > p.r_thresh && r2i > p.r_thresh);

    float l1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        if (j == row) { W[base + j] = 0.0f; continue; }
        float w = W[base + j];
        if (i_act) {
            float4 zj = z[j];
            float r1j = length(zj.xy), r2j = length(zj.zw);
            if (r1j > p.r_thresh && r2j > p.r_thresh) {
                float c1 = dot(zi.xy, zj.xy) / (r1i * r1j + 1e-6f);
                float c2 = dot(zi.zw, zj.zw) / (r2i * r2j + 1e-6f);
                // Joint-band coherence: requires alignment in BOTH slow & fast bands!
                float c_joint = min(c1, c2);
                float mag = min(0.5f * (r1i*r1j + r2i*r2j), 2.0f);
                if (c_joint > p.c_bind) {
                    float g = (c_joint - p.c_bind) / max(1e-4f, 1.0f - p.c_bind);
                    w += p.eta_ltp * g * mag;
                } else {
                    w *= max(0.0f, 1.0f - p.eta_ltd * 4.0f * (p.c_bind - c_joint) * mag);
                }
                w = clamp(w, 0.0f, p.w_elem_cap);
                W[base + j] = w;
            }
        }
        l1 += fabs(w);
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
// 4. UNIFIED M-WAY CTC EXEC STEP (S^3, T^2, S^1_K2, RATE_NO_CTC)
// ----------------------------------------------------------------------------
kernel void ctc_highdim_exec_step(
    device const float* W12       [[buffer(0)]],
    device const float4* z_field  [[buffer(1)]],
    device const float4* z_exec_i [[buffer(2)]],
    device float4* z_exec_o       [[buffer(3)]],
    constant CTCParams& p         [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float4 sdata[128];
    const uint N = p.N;
    const uint base = row * N;
    float4 acc = float4(0.0f);
    if (p.mode == 0 || p.mode == 1) {
        for (uint j = tid; j < N; j += tg_size) acc += W12[base + j] * z_field[j];
    } else if (p.mode == 2) {
        for (uint j = tid; j < N; j += tg_size) {
            float4 zf = z_field[j];
            acc.xy += W12[base + j] * (zf.xy + zf.zw);
        }
    } else {
        for (uint j = tid; j < N; j += tg_size) {
            acc.x += W12[base + j] * length(z_field[j]);
        }
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float4 drv = sdata[0];
        float4 ze = z_exec_i[row];
        float4 gated = float4(0.0f);

        if (p.mode == 0) {
            // S^3 quaternion inner-product CTC gate: <drv, p_sig>_{R^4}
            float coh = dot(drv, p.p_sig);
            gated = max(0.0f, coh - p.gate_thresh) * p.p_sig;
        } else if (p.mode == 1) {
            // T^2 theta-gamma nested AND-gate: requires coherence in BOTH bands!
            float c1 = max(0.0f, dot(drv.xy, p.p_sig.xy) - p.gate_thresh);
            float c2 = max(0.0f, dot(drv.zw, p.p_sig.zw) - p.gate_thresh);
            float eff = sqrt(c1 * c2);
            gated = float4(eff * p.p_sig.xy, eff * p.p_sig.zw);
        } else if (p.mode == 2) {
            // S^1 complex dot gate
            float coh = dot(drv.xy, p.p_sig.xy);
            gated = float4(max(0.0f, coh - p.gate_thresh) * p.p_sig.xy, 0.0f, 0.0f);
        } else {
            // Phase-blind control
            gated = float4(max(0.0f, drv.x - p.gate_thresh), 0.0f, 0.0f, 0.0f);
        }

        float r2 = dot(ze, ze);
        float4 rot = (p.mode == 3)
            ? float4(0.0f)
            : float4(-p.omega1 * ze.y, p.omega1 * ze.x, -p.omega2 * ze.w, p.omega2 * ze.z);
        float4 zn = ze + p.dt * (-p.gamma * ze + rot + p.g_ff * gated - p.beta * r2 * ze);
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
inline float len2(Float2 a) { return std::sqrt(a.x*a.x + a.y*a.y); }
inline float len4(Float4 a) { return std::sqrt(a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w); }
inline float dot4(Float4 a, Float4 b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }

struct DualParamsHost {
    uint32_t N;
    float dt, gamma, omega0, g_rec, g_inh, g_nem, beta, ext_scale;
    float eta_ltp, eta_ltd, c_bind, w_row_cap, w_elem_cap, r_thresh, route_conflict;
};

struct HighDimParamsHost {
    uint32_t N;
    float dt, gamma, omega1, omega2, g_rec, g_inh, g_nem, beta, ext_scale;
    float eta_ltp, eta_ltd, c_bind, w_row_cap, w_elem_cap, r_thresh;
};

struct CTCParamsHost {
    uint32_t N;
    float dt, gamma, omega1, omega2, g_ff, beta, gate_thresh;
    Float4 p_sig;
    uint32_t mode;
};

struct MetalRuntime {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_s1_means = nil, pso_s1_step = nil, pso_s1_stdp = nil;
    id<MTLComputePipelineState> pso_s3_mom = nil, pso_s3_step = nil, pso_s3_stdp = nil;
    id<MTLComputePipelineState> pso_t2_step = nil, pso_t2_stdp = nil;
    id<MTLComputePipelineState> pso_ctc = nil;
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
            if (!f) { std::cerr << "Missing fn: " << fn << "\n"; return nil; }
            NSError* pe = nil;
            return [device newComputePipelineStateWithFunction:f error:&pe];
        };
        pso_s1_means = mk("s1_reduce_means");
        pso_s1_step  = mk("s1_step");
        pso_s1_stdp  = mk("s1_stdp");
        pso_s3_mom   = mk("s3_reduce_moments");
        pso_s3_step  = mk("s3_step");
        pso_s3_stdp  = mk("s3_stdp");
        pso_t2_step  = mk("t2_step");
        pso_t2_stdp  = mk("t2_stdp");
        pso_ctc      = mk("ctc_highdim_exec_step");
        return pso_s1_means && pso_s1_step && pso_s1_stdp &&
               pso_s3_mom && pso_s3_step && pso_s3_stdp &&
               pso_t2_step && pso_t2_stdp && pso_ctc;
    }
};

// ============================================================================
// CPU <-> METAL PARITY CHECK FOR S3_QUATERNION & T2_DUAL_BAND
// ============================================================================
double check_s3_parity(MetalRuntime& rt, uint32_t N = 256) {
    HighDimParamsHost p{};
    p.N = N; p.dt = 0.05f; p.gamma = 0.35f; p.omega1 = 0.15f; p.omega2 = 0.243f;
    p.g_rec = 1.15f; p.g_inh = 1.25f; p.g_nem = 2.0f; p.beta = 0.45f; p.ext_scale = 0.8f;

    std::mt19937_64 rng(0xC6530001ULL);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<float> W(static_cast<size_t>(N) * N);
    for (auto& w : W) w = std::fabs(ud(rng)) * (1.0f / N);
    std::vector<Float4> q0(N), ext(N);
    for (uint32_t i = 0; i < N; ++i) {
        q0[i] = {ud(rng), ud(rng), ud(rng), ud(rng)};
        ext[i] = {ud(rng), ud(rng), ud(rng), ud(rng)};
    }

    // CPU 10 steps
    std::vector<Float4> qc = q0, qn(N);
    for (int t = 0; t < 10; ++t) {
        Float4 qm{0,0,0,0}, Q[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        for (uint32_t i = 0; i < N; ++i) {
            Float4 q = qc[i];
            float r2_4 = 0.25f * dot4(q, q);
            qm.x += q.x; qm.y += q.y; qm.z += q.z; qm.w += q.w;
            Q[0].x += q.x*q.x - r2_4; Q[0].y += q.x*q.y; Q[0].z += q.x*q.z; Q[0].w += q.x*q.w;
            Q[1].x += q.y*q.x; Q[1].y += q.y*q.y - r2_4; Q[1].z += q.y*q.z; Q[1].w += q.y*q.w;
            Q[2].x += q.z*q.x; Q[2].y += q.z*q.y; Q[2].z += q.z*q.z - r2_4; Q[2].w += q.z*q.w;
            Q[3].x += q.w*q.x; Q[3].y += q.w*q.y; Q[3].z += q.w*q.z; Q[3].w += q.w*q.w - r2_4;
        }
        float invN = 1.0f / float(N);
        qm.x*=invN; qm.y*=invN; qm.z*=invN; qm.w*=invN;
        for (int r = 0; r < 4; ++r) { Q[r].x*=invN; Q[r].y*=invN; Q[r].z*=invN; Q[r].w*=invN; }

        for (uint32_t i = 0; i < N; ++i) {
            Float4 h{0,0,0,0};
            for (uint32_t j = 0; j < N; ++j) {
                float w = W[static_cast<size_t>(i)*N + j];
                h.x += w*qc[j].x; h.y += w*qc[j].y; h.z += w*qc[j].z; h.w += w*qc[j].w;
            }
            Float4 q = qc[i];
            float r2 = dot4(q, q), r = std::sqrt(r2), ig = r / (r + 0.15f);
            Float4 nem{dot4(Q[0], q), dot4(Q[1], q), dot4(Q[2], q), dot4(Q[3], q)};
            Float4 rot{-p.omega1*q.y, p.omega1*q.x, -p.omega2*q.w, p.omega2*q.z};
            Float4 nq{
                q.x + p.dt*(-p.gamma*q.x + rot.x + p.g_rec*h.x - p.g_inh*ig*qm.x - p.g_nem*ig*nem.x - p.beta*r2*q.x + ext[i].x*p.ext_scale),
                q.y + p.dt*(-p.gamma*q.y + rot.y + p.g_rec*h.y - p.g_inh*ig*qm.y - p.g_nem*ig*nem.y - p.beta*r2*q.y + ext[i].y*p.ext_scale),
                q.z + p.dt*(-p.gamma*q.z + rot.z + p.g_rec*h.z - p.g_inh*ig*qm.z - p.g_nem*ig*nem.z - p.beta*r2*q.z + ext[i].z*p.ext_scale),
                q.w + p.dt*(-p.gamma*q.w + rot.w + p.g_rec*h.w - p.g_inh*ig*qm.w - p.g_nem*ig*nem.w - p.beta*r2*q.w + ext[i].w*p.ext_scale)
            };
            float rn = len4(nq); if (rn > 3.0f) { nq.x*=3/rn; nq.y*=3/rn; nq.z*=3/rn; nq.w*=3/rn; }
            qn[i] = nq;
        }
        std::swap(qc, qn);
    }

    @autoreleasepool {
        id<MTLBuffer> bW = [rt.device newBufferWithBytes:W.data() length:W.size()*sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQA = [rt.device newBufferWithBytes:q0.data() length:N*sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQB = [rt.device newBufferWithLength:N*sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bE = [rt.device newBufferWithBytes:ext.data() length:N*sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bM = [rt.device newBufferWithLength:5*sizeof(Float4) options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int t = 0; t < 10; ++t) {
            id<MTLBuffer> qi = (t%2==0) ? bQA : bQB;
            id<MTLBuffer> qo = (t%2==0) ? bQB : bQA;
            [enc setComputePipelineState:rt.pso_s3_mom];
            [enc setBuffer:qi offset:0 atIndex:0]; [enc setBuffer:bM offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];

            [enc setComputePipelineState:rt.pso_s3_step];
            [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:qi offset:0 atIndex:1];
            [enc setBuffer:bE offset:0 atIndex:2]; [enc setBuffer:bM offset:0 atIndex:3];
            [enc setBuffer:qo offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const Float4* gm = reinterpret_cast<const Float4*>([bQA contents]);
        double md = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            md = std::max(md, std::fabs(double(gm[i].x) - double(qc[i].x)));
            md = std::max(md, std::fabs(double(gm[i].y) - double(qc[i].y)));
            md = std::max(md, std::fabs(double(gm[i].z) - double(qc[i].z)));
            md = std::max(md, std::fabs(double(gm[i].w) - double(qc[i].w)));
        }
        return md;
    }
}

// ============================================================================
// PATTERN BUILDER (SHARED 25% HUB OR DISJOINT FOR M = 2..6)
// ============================================================================
struct MWayPatterns {
    uint32_t N = 0;
    int M = 0;
    uint32_t pat_size = 0, hub_size = 0, priv_size = 0;
    std::vector<std::vector<float>> pFull;
    std::vector<std::vector<float>> pPriv;
    std::vector<float> pHub;
    std::vector<float> pDecoy;
};

MWayPatterns build_patterns(uint32_t N, int M, uint64_t seed, float overlap_frac) {
    MWayPatterns pat;
    pat.N = N;
    pat.M = M;
    pat.pat_size = N / 12; // Fits M = 6 + decoy comfortably (<= 60% of N)
    pat.hub_size = static_cast<uint32_t>(std::round(overlap_frac * pat.pat_size));
    pat.priv_size = pat.pat_size - pat.hub_size;

    std::vector<uint32_t> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(seed ^ (0xC6000000ULL + uint64_t(M) * 0x9E3779B9ULL + uint64_t(overlap_frac * 100)));
    for (uint32_t i = N - 1; i > 0; --i)
        std::swap(perm[i], perm[static_cast<uint32_t>(rng() % (i + 1))]);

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

DualParamsHost make_s1_params(uint32_t N, uint32_t pat_size) {
    float Mp = float(pat_size);
    DualParamsHost p{};
    p.N = N; p.dt = 0.05f; p.gamma = 0.35f; p.omega0 = 0.15f;
    p.g_rec = 1.15f; p.g_inh = 0.95f; p.g_nem = 1.35f; p.beta = 0.45f;
    p.eta_ltp = 0.038f / Mp; p.eta_ltd = 0.055f / Mp; p.c_bind = 0.82f;
    p.w_row_cap = 1.05f; p.w_elem_cap = 1.30f / Mp; p.r_thresh = 0.12f; p.route_conflict = 0.50f;
    return p;
}

HighDimParamsHost make_highdim_params(uint32_t N, uint32_t pat_size, bool is_s3) {
    float Mp = float(pat_size);
    HighDimParamsHost p{};
    p.N = N; p.dt = 0.05f; p.gamma = 0.35f;
    p.omega1 = 0.15f;
    p.omega2 = 0.243f; // incommensurate (~golden ratio * omega1) -> dense Clifford torus in S^3 / T^2!
    p.g_rec = 1.15f;
    p.g_inh = is_s3 ? 1.40f : 1.10f;
    p.g_nem = is_s3 ? 2.40f : 1.60f;
    p.beta = 0.45f;
    p.eta_ltp = 0.042f / Mp;
    p.eta_ltd = 0.060f / Mp;
    p.c_bind = is_s3 ? 0.84f : 0.82f;
    p.w_row_cap = 1.05f;
    p.w_elem_cap = 1.30f / Mp;
    p.r_thresh = 0.12f;
    return p;
}

// ============================================================================
// C6A RESULT & UNIFIED MEASUREMENT
// ============================================================================
struct C6AResult {
    std::string model;
    uint32_t N = 0;
    int M = 0;
    bool finite_ok = true;
    double wall_sec = 0.0;
    double bw_gbs = 0.0;

    float comp_hub_recall = 0.0f;
    float max_cross_bleed = 0.0f;
    int   coex_n_alive = 0;
    float coex_min_cos = 0.0f;
    float coex_min_ang_deg = 0.0f; // min pairwise geodesic angle (deg) on S^1 / S^3 / T^2
    float coex_max_pair_cos = 0.0f; // max_{a<b} <u_a, u_b> (< 0 means ALL pairs mutually obtuse!)
    float coex_R_decoy = 0.0f;
};

// Model enum: 0 = S1_COMPLEX_K2, 1 = S3_QUATERNION, 2 = T2_DUAL_BAND
void measure_coex_unified(const Float4* z, const MWayPatterns& pat, int model_id,
                          int& n_alive, float& min_cos, float& min_ang_deg,
                          float& max_pair_cos, float& R_decoy, bool& finite_ok) {
    const int M = pat.M;
    std::vector<std::array<double, 4>> vec(M, {0,0,0,0});
    std::vector<double> n2(M, 0.0);
    std::vector<int> cnt(M, 0);
    double da = 0.0; int cntD = 0;

    for (uint32_t i = 0; i < pat.N; ++i) {
        Float4 zi = z[i];
        if (!std::isfinite(zi.x) || !std::isfinite(zi.y) || !std::isfinite(zi.z) || !std::isfinite(zi.w)) finite_ok = false;
        std::array<double, 4> u{0,0,0,0};
        double r_dec = 0.0;
        if (model_id == 0) {
            u = {double(zi.x)+zi.z, double(zi.y)+zi.w, 0.0, 0.0};
            r_dec = len2({zi.x, zi.y}) + len2({zi.z, zi.w});
        } else {
            u = {zi.x, zi.y, zi.z, zi.w};
            r_dec = len4(zi);
        }
        for (int m = 0; m < M; ++m) {
            if (pat.pPriv[m][i] > 0.5f) {
                for (int d = 0; d < 4; ++d) vec[m][d] += u[d];
                n2[m] += u[0]*u[0] + u[1]*u[1] + u[2]*u[2] + u[3]*u[3];
                cnt[m]++;
            }
        }
        if (pat.pDecoy[i] > 0.5f) { da += r_dec; cntD++; }
    }

    n_alive = 0;
    min_cos = 1.0f;
    std::vector<std::array<double, 4>> unit_vecs;
    for (int m = 0; m < M; ++m) {
        double r = std::sqrt(vec[m][0]*vec[m][0] + vec[m][1]*vec[m][1] + vec[m][2]*vec[m][2] + vec[m][3]*vec[m][3]);
        double amp = r / std::max(1, cnt[m]);
        float c = (n2[m] > 1e-10 && amp >= 0.05) ? static_cast<float>(r / std::sqrt(cnt[m] * n2[m])) : 0.0f;
        min_cos = std::min(min_cos, c);
        if (amp >= 0.15 && c >= 0.80f) {
            n_alive++;
            unit_vecs.push_back({vec[m][0]/r, vec[m][1]/r, vec[m][2]/r, vec[m][3]/r});
        }
    }
    R_decoy = static_cast<float>(da / std::max(1, cntD));

    if (unit_vecs.size() < 2) {
        min_ang_deg = 0.0f;
        max_pair_cos = 1.0f;
        return;
    }
    double min_ang = 180.0;
    double max_c = -1.0;
    for (size_t a = 0; a < unit_vecs.size(); ++a) {
        for (size_t b = a + 1; b < unit_vecs.size(); ++b) {
            double dp = 0.0;
            for (int d = 0; d < 4; ++d) dp += unit_vecs[a][d] * unit_vecs[b][d];
            dp = std::clamp(dp, -1.0, 1.0);
            max_c = std::max(max_c, dp);
            min_ang = std::min(min_ang, std::acos(dp) * (180.0 / M_PI));
        }
    }
    min_ang_deg = static_cast<float>(min_ang);
    max_pair_cos = static_cast<float>(max_c);
}

C6AResult run_c6a(MetalRuntime& rt, uint32_t N, int M, uint64_t seed, int model_id, float overlap_frac) {
    C6AResult res;
    res.model = (model_id == 0) ? "S1_COMPLEX_K2"
              : (model_id == 1) ? "S3_QUATERNION"
                                : "T2_DUAL_BAND";
    res.N = N;
    res.M = M;

    auto pat = build_patterns(N, M, seed, overlap_frac);
    DualParamsHost s1p = make_s1_params(N, pat.pat_size);
    HighDimParamsHost hdp = make_highdim_params(N, pat.pat_size, model_id == 1);

    const uint64_t w_bytes = (model_id == 0)
        ? (static_cast<uint64_t>(N) * N * 4 * sizeof(Float2))
        : (static_cast<uint64_t>(N) * N * sizeof(float));

    @autoreleasepool {
        id<MTLBuffer> bW = [rt.device newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
        std::memset([bW contents], 0, w_bytes);
        id<MTLBuffer> bZA = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZB = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bComm = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMom  = [rt.device newBufferWithLength:5 * sizeof(Float4) options:MTLResourceStorageModeShared];
        std::memset([bZA contents], 0, N * sizeof(Float4));
        std::memset([bZB contents], 0, N * sizeof(Float4));
        std::memset([bComm contents], 0, N * sizeof(Float2));

        // Build identical fixed-phase external stimuli (ZERO phase labels!)
        std::vector<Float2> ext0_2(N, {0,0});
        std::vector<Float4> ext0_4(N, {0,0,0,0});
        id<MTLBuffer> bExt0 = (model_id == 0)
            ? [rt.device newBufferWithBytes:ext0_2.data() length:N*sizeof(Float2) options:MTLResourceStorageModeShared]
            : [rt.device newBufferWithBytes:ext0_4.data() length:N*sizeof(Float4) options:MTLResourceStorageModeShared];

        std::vector<id<MTLBuffer>> bExtFull(M), bExtPriv(M);
        const float inv_sq2 = (model_id == 1) ? 0.70710678f : 1.0f; // unit norm for S^3; unit per band for T^2
        for (int m = 0; m < M; ++m) {
            if (model_id == 0) {
                std::vector<Float2> ef(N, {0,0}), ep(N, {0,0});
                for (uint32_t i = 0; i < N; ++i) { ef[i].x = pat.pFull[m][i]; ep[i].x = pat.pPriv[m][i]; }
                bExtFull[m] = [rt.device newBufferWithBytes:ef.data() length:N*sizeof(Float2) options:MTLResourceStorageModeShared];
                bExtPriv[m] = [rt.device newBufferWithBytes:ep.data() length:N*sizeof(Float2) options:MTLResourceStorageModeShared];
            } else {
                std::vector<Float4> ef(N, {0,0,0,0}), ep(N, {0,0,0,0});
                for (uint32_t i = 0; i < N; ++i) {
                    if (pat.pFull[m][i] > 0.5f) ef[i] = {inv_sq2, 0.0f, inv_sq2, 0.0f};
                    if (pat.pPriv[m][i] > 0.5f) ep[i] = {inv_sq2, 0.0f, inv_sq2, 0.0f};
                }
                bExtFull[m] = [rt.device newBufferWithBytes:ef.data() length:N*sizeof(Float4) options:MTLResourceStorageModeShared];
                bExtPriv[m] = [rt.device newBufferWithBytes:ep.data() length:N*sizeof(Float4) options:MTLResourceStorageModeShared];
            }
        }

        bool ping = false;
        uint64_t total_bytes = 0;
        auto t0 = std::chrono::high_resolution_clock::now();

        auto run_seg = [&](int ticks, id<MTLBuffer> bExt, float ext_scale, bool plastic) {
            s1p.ext_scale = ext_scale;
            hdp.ext_scale = ext_scale;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> zin = ping ? bZB : bZA;
                id<MTLBuffer> zout = ping ? bZA : bZB;
                if (model_id == 0) {
                    [enc setComputePipelineState:rt.pso_s1_means];
                    [enc setBuffer:zin offset:0 atIndex:0]; [enc setBuffer:bMom offset:0 atIndex:1];
                    [enc setBytes:&s1p length:sizeof(s1p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];

                    [enc setComputePipelineState:rt.pso_s1_step];
                    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:zin offset:0 atIndex:1];
                    [enc setBuffer:bExt offset:0 atIndex:2]; [enc setBuffer:bMom offset:0 atIndex:3];
                    [enc setBuffer:bComm offset:0 atIndex:4]; [enc setBuffer:zout offset:0 atIndex:5];
                    [enc setBytes:&s1p length:sizeof(s1p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    total_bytes += w_bytes;

                    if (plastic) {
                        [enc setComputePipelineState:rt.pso_s1_stdp];
                        [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:zout offset:0 atIndex:1];
                        [enc setBuffer:bComm offset:0 atIndex:2]; [enc setBytes:&s1p length:sizeof(s1p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                        total_bytes += 2 * w_bytes;
                    }
                } else {
                    [enc setComputePipelineState:rt.pso_s3_mom];
                    [enc setBuffer:zin offset:0 atIndex:0]; [enc setBuffer:bMom offset:0 atIndex:1];
                    [enc setBytes:&hdp length:sizeof(hdp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];

                    [enc setComputePipelineState:(model_id == 1 ? rt.pso_s3_step : rt.pso_t2_step)];
                    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:zin offset:0 atIndex:1];
                    [enc setBuffer:bExt offset:0 atIndex:2]; [enc setBuffer:bMom offset:0 atIndex:3];
                    [enc setBuffer:zout offset:0 atIndex:4]; [enc setBytes:&hdp length:sizeof(hdp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    total_bytes += w_bytes;

                    if (plastic) {
                        [enc setComputePipelineState:(model_id == 1 ? rt.pso_s3_stdp : rt.pso_t2_stdp)];
                        [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:zout offset:0 atIndex:1];
                        [enc setBytes:&hdp length:sizeof(hdp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                        total_bytes += 2 * w_bytes;
                    }
                }
                ping = !ping;
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        };

        auto reset_z = [&]() {
            std::memset([bZA contents], 0, N * sizeof(Float4));
            std::memset([bZB contents], 0, N * sizeof(Float4));
            ping = false;
        };

        // PHASE 1: ONLINE LEARNING FROM W = 0
        const int gap = (M == 3 && model_id == 0) ? 270 : 200;
        for (int m = 0; m < M; ++m) {
            run_seg(180, bExtFull[m], 1.0f, true);
            run_seg(gap, bExt0,       0.0f, true);
        }

        // PHASE 2: COMPOSITIONAL CUE PROBES (Private_m alone -> Hub recall & cross-bleed)
        double sum_hub = 0.0;
        float max_bleed = 0.0f;
        for (int m = 0; m < M; ++m) {
            reset_z();
            run_seg(140, bExtPriv[m], 1.0f, false);
            run_seg(200, bExt0,       0.0f, false);
            const Float4* zp = reinterpret_cast<const Float4*>([ping ? bZB : bZA contents]);

            double ha = 0.0; int cntH = 0;
            std::vector<double> oa(M, 0.0); std::vector<int> oc(M, 0);
            for (uint32_t i = 0; i < N; ++i) {
                float r = (model_id == 0)
                    ? std::max(len2({zp[i].x, zp[i].y}), len2({zp[i].z, zp[i].w}))
                    : (model_id == 1 ? len4(zp[i]) : 0.5f * (len2({zp[i].x, zp[i].y}) + len2({zp[i].z, zp[i].w})));
                if (pat.pHub[i] > 0.5f) { ha += r; cntH++; }
                for (int k = 0; k < M; ++k) {
                    if (k != m && pat.pPriv[k][i] > 0.5f) { oa[k] += r; oc[k]++; }
                }
            }
            if (cntH > 0) sum_hub += ha / cntH;
            for (int k = 0; k < M; ++k) {
                if (k != m && oc[k] > 0) max_bleed = std::max(max_bleed, static_cast<float>(oa[k] / oc[k]));
            }
        }
        res.comp_hub_recall = (pat.hub_size > 0) ? static_cast<float>(sum_hub / M) : 0.0f;
        res.max_cross_bleed = max_bleed;

        // PHASE 3: SIMULTANEOUS M-WAY COEXISTENCE (after z = 0 reset)
        reset_z();
        for (int m = 0; m < M; ++m) {
            run_seg(160, bExtFull[m], 1.0f, false);
            run_seg((m + 1 < M) ? gap : 450, bExt0, 0.0f, false);
        }
        const Float4* zf = reinterpret_cast<const Float4*>([ping ? bZB : bZA contents]);
        measure_coex_unified(zf, pat, model_id, res.coex_n_alive, res.coex_min_cos,
                             res.coex_min_ang_deg, res.coex_max_pair_cos, res.coex_R_decoy, res.finite_ok);

        auto t1 = std::chrono::high_resolution_clock::now();
        res.wall_sec = std::chrono::duration<double>(t1 - t0).count();
        res.bw_gbs = (static_cast<double>(total_bytes) / 1e9) / std::max(1e-6, res.wall_sec);
    }
    return res;
}

// ============================================================================
// C6B: M-WAY ZERO-REWIRING CTC ROUTING (M = 4 & M = 5, N = 2048)
// ============================================================================
struct C6BResult {
    std::string arm;
    int M = 0;
    bool finite_ok = true;
    double wall_sec = 0.0;
    double bw_gbs = 0.0;
    int   field_alive = 0;
    float field_min_ang = 0.0f;
    float field_max_cos = 0.0f;
    float min_sel = 0.0f;  // worst target selectivity across all M switches
    float mean_sel = 0.0f;
    float max_leak = 0.0f; // worst non-target leakage across all M switches
};

C6BResult run_c6b_ctc(MetalRuntime& rt, uint32_t N, int M, uint64_t seed, int mode) {
    // mode: 0 = S3_QUATERNION_CTC, 1 = T2_DUAL_BAND_CTC, 2 = S1_COMPLEX_K2_CTC, 3 = RATE_NO_CTC
    C6BResult res;
    res.arm = (mode == 0) ? "S3_QUATERNION_CTC"
            : (mode == 1) ? "T2_DUAL_BAND_CTC"
            : (mode == 2) ? "S1_COMPLEX_K2_CTC"
                          : "RATE_NO_CTC";
    res.M = M;
    const int field_model = (mode == 2) ? 0 : (mode == 1 ? 2 : 1); // RATE_NO_CTC reads from clean S^3 field!

    auto pat = build_patterns(N, M, seed, 0.0f); // disjoint M=4, 5 for pure manifold CTC test
    DualParamsHost s1p = make_s1_params(N, pat.pat_size);
    HighDimParamsHost hdp = make_highdim_params(N, pat.pat_size, field_model == 1);

    const uint64_t w11_bytes = (field_model == 0)
        ? (static_cast<uint64_t>(N) * N * 4 * sizeof(Float2))
        : (static_cast<uint64_t>(N) * N * sizeof(float));
    const uint64_t w12_bytes = static_cast<uint64_t>(N) * N * sizeof(float);

    std::vector<float> W12(static_cast<size_t>(N) * N, 0.0f);
    std::mt19937_64 rng(seed ^ 0xC6B12345ULL);
    for (uint32_t i = 0; i < N; ++i) {
        W12[static_cast<size_t>(i) * N + i] = 0.85f;
        for (int k = 0; k < 8; ++k) W12[static_cast<size_t>(i) * N + (rng() % N)] += 0.015f;
    }

    @autoreleasepool {
        id<MTLBuffer> bW11 = [rt.device newBufferWithLength:w11_bytes options:MTLResourceStorageModeShared];
        std::memset([bW11 contents], 0, w11_bytes);
        id<MTLBuffer> bW12 = [rt.device newBufferWithBytes:W12.data() length:w12_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZA = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZB = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bComm = [rt.device newBufferWithLength:N * sizeof(Float2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMom = [rt.device newBufferWithLength:5 * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bEA = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bEB = [rt.device newBufferWithLength:N * sizeof(Float4) options:MTLResourceStorageModeShared];
        std::memset([bZA contents], 0, N * sizeof(Float4));
        std::memset([bZB contents], 0, N * sizeof(Float4));
        std::memset([bComm contents], 0, N * sizeof(Float2));
        std::memset([bEA contents], 0, N * sizeof(Float4));
        std::memset([bEB contents], 0, N * sizeof(Float4));

        std::vector<Float2> ext0_2(N, {0,0});
        std::vector<Float4> ext0_4(N, {0,0,0,0});
        id<MTLBuffer> bExt0 = (field_model == 0)
            ? [rt.device newBufferWithBytes:ext0_2.data() length:N*sizeof(Float2) options:MTLResourceStorageModeShared]
            : [rt.device newBufferWithBytes:ext0_4.data() length:N*sizeof(Float4) options:MTLResourceStorageModeShared];

        std::vector<id<MTLBuffer>> bExtF(M);
        const float inv_sq2 = (field_model == 1) ? 0.70710678f : 1.0f;
        for (int m = 0; m < M; ++m) {
            if (field_model == 0) {
                std::vector<Float2> ef(N, {0,0});
                for (uint32_t i = 0; i < N; ++i) ef[i].x = pat.pFull[m][i];
                bExtF[m] = [rt.device newBufferWithBytes:ef.data() length:N*sizeof(Float2) options:MTLResourceStorageModeShared];
            } else {
                std::vector<Float4> ef(N, {0,0,0,0});
                for (uint32_t i = 0; i < N; ++i) if (pat.pFull[m][i] > 0.5f) ef[i] = {inv_sq2, 0.0f, inv_sq2, 0.0f};
                bExtF[m] = [rt.device newBufferWithBytes:ef.data() length:N*sizeof(Float4) options:MTLResourceStorageModeShared];
            }
        }

        bool ping1 = false, ping2 = false;
        uint64_t total_bytes = 0;
        auto t0 = std::chrono::high_resolution_clock::now();

        auto run_field = [&](int ticks, id<MTLBuffer> bExt, float ext_scale, bool plastic) {
            s1p.ext_scale = ext_scale;
            hdp.ext_scale = ext_scale;
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> zin = ping1 ? bZB : bZA;
                id<MTLBuffer> zout = ping1 ? bZA : bZB;
                if (field_model == 0) {
                    [enc setComputePipelineState:rt.pso_s1_means];
                    [enc setBuffer:zin offset:0 atIndex:0]; [enc setBuffer:bMom offset:0 atIndex:1];
                    [enc setBytes:&s1p length:sizeof(s1p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    [enc setComputePipelineState:rt.pso_s1_step];
                    [enc setBuffer:bW11 offset:0 atIndex:0]; [enc setBuffer:zin offset:0 atIndex:1];
                    [enc setBuffer:bExt offset:0 atIndex:2]; [enc setBuffer:bMom offset:0 atIndex:3];
                    [enc setBuffer:bComm offset:0 atIndex:4]; [enc setBuffer:zout offset:0 atIndex:5];
                    [enc setBytes:&s1p length:sizeof(s1p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    total_bytes += w11_bytes;
                    if (plastic) {
                        [enc setComputePipelineState:rt.pso_s1_stdp];
                        [enc setBuffer:bW11 offset:0 atIndex:0]; [enc setBuffer:zout offset:0 atIndex:1];
                        [enc setBuffer:bComm offset:0 atIndex:2]; [enc setBytes:&s1p length:sizeof(s1p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                        total_bytes += 2 * w11_bytes;
                    }
                } else {
                    [enc setComputePipelineState:rt.pso_s3_mom];
                    [enc setBuffer:zin offset:0 atIndex:0]; [enc setBuffer:bMom offset:0 atIndex:1];
                    [enc setBytes:&hdp length:sizeof(hdp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    [enc setComputePipelineState:(field_model == 1 ? rt.pso_s3_step : rt.pso_t2_step)];
                    [enc setBuffer:bW11 offset:0 atIndex:0]; [enc setBuffer:zin offset:0 atIndex:1];
                    [enc setBuffer:bExt offset:0 atIndex:2]; [enc setBuffer:bMom offset:0 atIndex:3];
                    [enc setBuffer:zout offset:0 atIndex:4]; [enc setBytes:&hdp length:sizeof(hdp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    total_bytes += w11_bytes;
                    if (plastic) {
                        [enc setComputePipelineState:(field_model == 1 ? rt.pso_s3_stdp : rt.pso_t2_stdp)];
                        [enc setBuffer:bW11 offset:0 atIndex:0]; [enc setBuffer:zout offset:0 atIndex:1];
                        [enc setBytes:&hdp length:sizeof(hdp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                        total_bytes += 2 * w11_bytes;
                    }
                }
                ping1 = !ping1;
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        };

        // Learn M hypotheses from W=0 and settle in simultaneous coexistence
        for (int m = 0; m < M; ++m) {
            run_field(180, bExtF[m], 1.0f, true);
            run_field(200, bExt0,    0.0f, true);
        }
        run_field(300, bExt0, 0.0f, false);

        // Helper to read unit phase vector of hypothesis m in R_field
        auto get_hyp_vec = [&](int m) -> Float4 {
            const Float4* z = reinterpret_cast<const Float4*>([ping1 ? bZB : bZA contents]);
            double vx=0, vy=0, vz=0, vw=0;
            for (uint32_t i = 0; i < N; ++i) {
                if (pat.pPriv[m][i] > 0.5f) {
                    if (field_model == 0) { vx += z[i].x + z[i].z; vy += z[i].y + z[i].w; }
                    else { vx += z[i].x; vy += z[i].y; vz += z[i].z; vw += z[i].w; }
                }
            }
            if (mode == 1) {
                // T^2: unit normalize each 2D band separately!
                double r1 = std::hypot(vx, vy) + 1e-8;
                double r2 = std::hypot(vz, vw) + 1e-8;
                return {float(vx/r1), float(vy/r1), float(vz/r2), float(vw/r2)};
            } else {
                double r = std::sqrt(vx*vx + vy*vy + vz*vz + vw*vw) + 1e-8;
                return {float(vx/r), float(vy/r), float(vz/r), float(vw/r)};
            }
        };

        // Measure exact angular velocity per tick in plane 1 and plane 2
        auto v0 = get_hyp_vec(0);
        run_field(20, bExt0, 0.0f, false);
        auto v1 = get_hyp_vec(0);
        double dth1 = std::remainder(std::atan2(v1.y, v1.x) - std::atan2(v0.y, v0.x), 2.0 * M_PI) / 20.0;
        double dth2 = (field_model == 0) ? 0.0
            : (std::remainder(std::atan2(v1.w, v1.z) - std::atan2(v0.w, v0.z), 2.0 * M_PI) / 20.0);

        CTCParamsHost cp{};
        cp.N = N; cp.dt = 0.05f; cp.gamma = 0.65f;
        cp.omega1 = 0.15f; cp.omega2 = (field_model == 0) ? 0.0f : 0.243f;
        cp.g_ff = 1.60f; cp.beta = 0.45f; cp.gate_thresh = 0.12f;
        cp.mode = static_cast<uint32_t>(mode);

        auto step_coupled = [&](int ticks, Float4 p_init) {
            s1p.ext_scale = 0.0f; hdp.ext_scale = 0.0f;
            Float4 ps = p_init;
            double c1 = std::cos(dth1), s1 = std::sin(dth1);
            double c2 = std::cos(dth2), s2 = std::sin(dth2);

            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < ticks; ++t) {
                id<MTLBuffer> z1_i = ping1 ? bZB : bZA, z1_o = ping1 ? bZA : bZB;
                id<MTLBuffer> z2_i = ping2 ? bEB : bEA, z2_o = ping2 ? bEA : bEB;

                if (field_model == 0) {
                    [enc setComputePipelineState:rt.pso_s1_means];
                    [enc setBuffer:z1_i offset:0 atIndex:0]; [enc setBuffer:bMom offset:0 atIndex:1];
                    [enc setBytes:&s1p length:sizeof(s1p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    [enc setComputePipelineState:rt.pso_s1_step];
                    [enc setBuffer:bW11 offset:0 atIndex:0]; [enc setBuffer:z1_i offset:0 atIndex:1];
                    [enc setBuffer:bExt0 offset:0 atIndex:2]; [enc setBuffer:bMom offset:0 atIndex:3];
                    [enc setBuffer:bComm offset:0 atIndex:4]; [enc setBuffer:z1_o offset:0 atIndex:5];
                    [enc setBytes:&s1p length:sizeof(s1p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                } else {
                    [enc setComputePipelineState:rt.pso_s3_mom];
                    [enc setBuffer:z1_i offset:0 atIndex:0]; [enc setBuffer:bMom offset:0 atIndex:1];
                    [enc setBytes:&hdp length:sizeof(hdp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    [enc setComputePipelineState:(field_model == 1 ? rt.pso_s3_step : rt.pso_t2_step)];
                    [enc setBuffer:bW11 offset:0 atIndex:0]; [enc setBuffer:z1_i offset:0 atIndex:1];
                    [enc setBuffer:bExt0 offset:0 atIndex:2]; [enc setBuffer:bMom offset:0 atIndex:3];
                    [enc setBuffer:z1_o offset:0 atIndex:4]; [enc setBytes:&hdp length:sizeof(hdp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                }
                total_bytes += w11_bytes;

                // Rotate p_sig in sync with SO(4) carrier
                Float4 nps{
                    float(ps.x * c1 - ps.y * s1), float(ps.x * s1 + ps.y * c1),
                    float(ps.z * c2 - ps.w * s2), float(ps.z * s2 + ps.w * c2)
                };
                ps = nps;
                cp.p_sig = ps;

                [enc setComputePipelineState:rt.pso_ctc];
                [enc setBuffer:bW12 offset:0 atIndex:0]; [enc setBuffer:z1_o offset:0 atIndex:1];
                [enc setBuffer:z2_i offset:0 atIndex:2]; [enc setBuffer:z2_o offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                total_bytes += w12_bytes;

                ping1 = !ping1; ping2 = !ping2;
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        };

        // Sequential M-way zero-rewiring switch: 0 -> 1 -> ... -> M-1 (ZERO weight change, NO R_exec reset!)
        res.min_sel = 1.0f;
        double sum_sel = 0.0;
        res.max_leak = 0.0f;
        for (int target = 0; target < M; ++target) {
            Float4 p_tgt = get_hyp_vec(target);
            step_coupled(160, p_tgt);

            const Float4* ze = reinterpret_cast<const Float4*>([ping2 ? bEB : bEA contents]);
            std::vector<double> amp(M, 0.0); std::vector<int> cnt(M, 0);
            for (uint32_t i = 0; i < N; ++i) {
                float r = len4(ze[i]);
                if (!std::isfinite(r)) res.finite_ok = false;
                for (int m = 0; m < M; ++m) if (pat.pPriv[m][i] > 0.5f) { amp[m] += r; cnt[m]++; }
            }
            double tot = 1e-6;
            for (int m = 0; m < M; ++m) { amp[m] /= std::max(1, cnt[m]); tot += amp[m]; }
            float sel = static_cast<float>(amp[target] / tot);
            res.min_sel = std::min(res.min_sel, sel);
            sum_sel += sel;
            for (int m = 0; m < M; ++m) if (m != target) res.max_leak = std::max(res.max_leak, static_cast<float>(amp[m] / tot));
        }
        res.mean_sel = static_cast<float>(sum_sel / M);

        float dummy_cos = 0, dummy_dec = 0;
        measure_coex_unified(reinterpret_cast<const Float4*>([ping1 ? bZB : bZA contents]), pat, field_model,
                             res.field_alive, dummy_cos, res.field_min_ang, res.field_max_cos, dummy_dec, res.finite_ok);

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
    uint64_t seed_start = 221501;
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
    std::cout << "SO-14 Track C6: Higher-Dimensional Phase Geometry (S^3 vs T^2 vs S^1_K2)\n";
    std::cout << "Device: " << rt.device_name << " | N=2048 | seeds=" << seed_start << ".." << (seed_start + n_seeds - 1)
              << " (n=" << n_seeds << ")\n";
    std::cout << "============================================================================\n";

    double parity_s3 = check_s3_parity(rt, 256);
    std::cout << "\n[Parity] CPU <-> Metal s3_step (N=256, 10 ticks): max_abs_diff = "
              << std::scientific << std::setprecision(3) << parity_s3 << std::fixed << "\n";

    std::ostringstream jout;
    jout << "{\n"
         << "  \"track\": \"SO-14-C6\",\n"
         << "  \"device\": \"" << rt.device_name << "\",\n"
         << "  \"seed_start\": " << seed_start << ",\n"
         << "  \"n_seeds\": " << n_seeds << ",\n"
         << "  \"s3_cpu_metal_parity\": " << std::scientific << parity_s3 << std::fixed << ",\n"
         << "  \"c6a_shared_hub\": [\n";

    const uint32_t N = 2048;

    // 1. EXPERIMENT C6A: 25% Shared-Hub Sweep (M = 2, 3, 4, 5) at matched float4/neuron
    std::cout << "\n=== EXPERIMENT C6A: 25% Shared-Hub Capacity (M=2..5, N=2048, matched float4/neuron, W=0 -> Learned) ===\n";
    std::cout << std::left << std::setw(18) << "MODEL"
              << std::right << std::setw(3) << "M"
              << std::setw(7) << "wall"
              << std::setw(7) << "GB/s"
              << std::setw(9) << "hubRec"
              << std::setw(9) << "maxBld"
              << std::setw(8) << "alive"
              << std::setw(8) << "minCos"
              << std::setw(8) << "minAng"
              << std::setw(9) << "maxPcos"
              << std::setw(8) << "R_dec" << "\n";
    std::cout << std::string(94, '-') << "\n";

    bool first_a = true;
    for (int M : {2, 3, 4, 5}) {
        for (int mid : {0, 1, 2}) {
            double sw=0, sbw=0, shub=0, sbld=0, salv=0, smc=0, sma=0, smpc=0, sdec=0;
            bool fin = true; std::string mname;
            for (int s = 0; s < n_seeds; ++s) {
                auto r = run_c6a(rt, N, M, seed_start + s, mid, 0.25f);
                mname = r.model; fin = fin && r.finite_ok;
                sw+=r.wall_sec; sbw+=r.bw_gbs; shub+=r.comp_hub_recall; sbld+=r.max_cross_bleed;
                salv+=r.coex_n_alive; smc+=r.coex_min_cos; sma+=r.coex_min_ang_deg;
                smpc+=r.coex_max_pair_cos; sdec+=r.coex_R_decoy;
            }
            double inv = 1.0 / n_seeds;
            std::cout << std::left << std::setw(18) << mname
                      << std::right << std::setw(3) << M
                      << std::fixed << std::setprecision(2) << std::setw(7) << (sw*inv)
                      << std::setprecision(1) << std::setw(7) << (sbw*inv)
                      << std::setprecision(3) << std::setw(9) << (shub*inv)
                      << std::setw(9) << (sbld*inv)
                      << std::setprecision(2) << std::setw(5) << (salv*inv) << "/" << M
                      << std::setprecision(3) << std::setw(8) << (smc*inv)
                      << std::setprecision(1) << std::setw(8) << (sma*inv)
                      << std::setprecision(3) << std::setw(9) << (smpc*inv)
                      << std::setprecision(4) << std::setw(8) << (sdec*inv) << "\n" << std::flush;
            if (!first_a) jout << ",\n"; first_a = false;
            jout << "    {\"model\":\"" << mname << "\",\"N\":" << N << ",\"M\":" << M
                 << ",\"finite_ok\":" << (fin?"true":"false")
                 << ",\"wall_sec\":" << (sw*inv) << ",\"bw_gbs\":" << (sbw*inv)
                 << ",\"comp_hub_recall\":" << (shub*inv) << ",\"max_cross_bleed\":" << (sbld*inv)
                 << ",\"coex_n_alive\":" << (salv*inv) << ",\"coex_min_cos\":" << (smc*inv)
                 << ",\"coex_min_ang_deg\":" << (sma*inv) << ",\"coex_max_pair_cos\":" << (smpc*inv)
                 << ",\"coex_R_decoy\":" << (sdec*inv) << "}";
        }
    }
    jout << "\n  ],\n  \"c6b_disjoint_coex\": [\n";

    // 2. EXPERIMENT C6B-1: Pure Phase-Manifold Disjoint Coexistence (M = 4, 5, 6)
    std::cout << "\n=== EXPERIMENT C6B-1: Pure Manifold Coexistence (Disjoint M=4, 5, 6; N=2048) ===\n";
    std::cout << std::left << std::setw(18) << "MODEL"
              << std::right << std::setw(3) << "M"
              << std::setw(7) << "wall"
              << std::setw(7) << "GB/s"
              << std::setw(9) << "maxBld"
              << std::setw(8) << "alive"
              << std::setw(8) << "minCos"
              << std::setw(8) << "minAng"
              << std::setw(9) << "maxPcos"
              << std::setw(8) << "R_dec" << "\n";
    std::cout << std::string(85, '-') << "\n";

    bool first_b1 = true;
    for (int M : {4, 5, 6}) {
        for (int mid : {0, 1, 2}) {
            double sw=0, sbw=0, sbld=0, salv=0, smc=0, sma=0, smpc=0, sdec=0;
            bool fin = true; std::string mname;
            for (int s = 0; s < n_seeds; ++s) {
                auto r = run_c6a(rt, N, M, seed_start + s, mid, 0.0f);
                mname = r.model; fin = fin && r.finite_ok;
                sw+=r.wall_sec; sbw+=r.bw_gbs; sbld+=r.max_cross_bleed;
                salv+=r.coex_n_alive; smc+=r.coex_min_cos; sma+=r.coex_min_ang_deg;
                smpc+=r.coex_max_pair_cos; sdec+=r.coex_R_decoy;
            }
            double inv = 1.0 / n_seeds;
            std::cout << std::left << std::setw(18) << mname
                      << std::right << std::setw(3) << M
                      << std::fixed << std::setprecision(2) << std::setw(7) << (sw*inv)
                      << std::setprecision(1) << std::setw(7) << (sbw*inv)
                      << std::setprecision(3) << std::setw(9) << (sbld*inv)
                      << std::setprecision(2) << std::setw(5) << (salv*inv) << "/" << M
                      << std::setprecision(3) << std::setw(8) << (smc*inv)
                      << std::setprecision(1) << std::setw(8) << (sma*inv)
                      << std::setprecision(3) << std::setw(9) << (smpc*inv)
                      << std::setprecision(4) << std::setw(8) << (sdec*inv) << "\n" << std::flush;
            if (!first_b1) jout << ",\n"; first_b1 = false;
            jout << "    {\"model\":\"" << mname << "\",\"N\":" << N << ",\"M\":" << M
                 << ",\"finite_ok\":" << (fin?"true":"false")
                 << ",\"wall_sec\":" << (sw*inv) << ",\"bw_gbs\":" << (sbw*inv)
                 << ",\"max_cross_bleed\":" << (sbld*inv)
                 << ",\"coex_n_alive\":" << (salv*inv) << ",\"coex_min_cos\":" << (smc*inv)
                 << ",\"coex_min_ang_deg\":" << (sma*inv) << ",\"coex_max_pair_cos\":" << (smpc*inv)
                 << ",\"coex_R_decoy\":" << (sdec*inv) << "}";
        }
    }
    jout << "\n  ],\n  \"c6b_mway_ctc\": [\n";

    // 3. EXPERIMENT C6B-2: 4-Way & 5-Way Zero-Rewiring CTC Routing (N = 2048)
    std::cout << "\n=== EXPERIMENT C6B-2: 4-Way & 5-Way Zero-Rewiring CTC Routing (N=2048) ===\n";
    std::cout << std::left << std::setw(22) << "ARM"
              << std::right << std::setw(3) << "M"
              << std::setw(7) << "wall"
              << std::setw(7) << "GB/s"
              << std::setw(8) << "R1:alv"
              << std::setw(8) << "R1:ang"
              << std::setw(9) << "R1:mCos"
              << std::setw(9) << "minSel"
              << std::setw(9) << "meanSel"
              << std::setw(9) << "maxLeak" << "\n";
    std::cout << std::string(91, '-') << "\n";

    bool first_b2 = true;
    for (int M : {4, 5}) {
        for (int mode : {0, 1, 2, 3}) {
            double sw=0, sbw=0, salv=0, sang=0, smc=0, smin=0, smean=0, slk=0;
            bool fin = true; std::string aname;
            for (int s = 0; s < n_seeds; ++s) {
                auto r = run_c6b_ctc(rt, N, M, seed_start + s, mode);
                aname = r.arm; fin = fin && r.finite_ok;
                sw+=r.wall_sec; sbw+=r.bw_gbs; salv+=r.field_alive;
                sang+=r.field_min_ang; smc+=r.field_max_cos;
                smin+=r.min_sel; smean+=r.mean_sel; slk+=r.max_leak;
            }
            double inv = 1.0 / n_seeds;
            std::cout << std::left << std::setw(22) << aname
                      << std::right << std::setw(3) << M
                      << std::fixed << std::setprecision(2) << std::setw(7) << (sw*inv)
                      << std::setprecision(1) << std::setw(7) << (sbw*inv)
                      << std::setprecision(2) << std::setw(5) << (salv*inv) << "/" << M
                      << std::setprecision(1) << std::setw(8) << (sang*inv)
                      << std::setprecision(3) << std::setw(9) << (smc*inv)
                      << std::setw(9) << (smin*inv)
                      << std::setw(9) << (smean*inv)
                      << std::setw(9) << (slk*inv) << "\n" << std::flush;
            if (!first_b2) jout << ",\n"; first_b2 = false;
            jout << "    {\"arm\":\"" << aname << "\",\"N\":" << N << ",\"M\":" << M
                 << ",\"finite_ok\":" << (fin?"true":"false")
                 << ",\"wall_sec\":" << (sw*inv) << ",\"bw_gbs\":" << (sbw*inv)
                 << ",\"field_alive\":" << (salv*inv) << ",\"field_min_ang_deg\":" << (sang*inv)
                 << ",\"field_max_pair_cos\":" << (smc*inv)
                 << ",\"min_sel\":" << (smin*inv) << ",\"mean_sel\":" << (smean*inv)
                 << ",\"max_leak\":" << (slk*inv) << "}";
        }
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
