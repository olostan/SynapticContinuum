// EXP-0012 SO-19 Goal 5: Hardware-Friendly Tiled Locality & Apple M5 Pro Metal GPU Scaling
// Implements the sparse active-tile heterogeneous dynamical field (HTLF, TILE_W=32,
// 4 local laws L0..L3, contiguous SoA buffers in MTLResourceStorageModeShared,
// runtime shader compilation via newLibraryWithSource).
//
// Compile:
//   clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
//     experiments/EXP-0012-regenerative-computational-media/src/so19_htlf_metal.mm \
//     -o /tmp/so19_htlf_metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "so19_htlf_common.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if !__has_feature(objc_arc)
#error "so19_htlf_metal.mm requires ARC (-fobjc-arc)"
#endif

namespace {

using namespace so19_htlf;

struct HTLFMetalParams {
    uint32_t B;
    uint32_t NT;
    uint32_t K;
    uint32_t tick;
    uint32_t allow_plasticity;
    uint32_t pad0;

    // Offsets into unit_buf (floats)
    uint64_t off_u_fast;
    uint64_t off_z_re;
    uint64_t off_z_im;
    uint64_t off_h_pc;
    uint64_t off_h_slow;
    uint64_t off_meta_tag;
    uint64_t off_elig_prev;

    // Offsets into aux_buf (floats)
    uint64_t off_alt_y;
    uint64_t off_replay_x;
    uint64_t off_replay_c;
    uint64_t off_replay_y;

    // Offsets into meta_buf (floats)
    uint64_t off_proto_x;
    uint64_t off_proto_c;
    uint64_t off_g_tile;
    uint64_t off_g_logits;
    uint64_t off_hyst_accum;
    uint64_t off_link_w;
    uint64_t off_scalars;

    // Offsets into pkt_buf (floats)
    uint64_t off_pkt_real;
    uint64_t off_pkt_z_re;
    uint64_t off_pkt_z_im;
    uint64_t off_pkt_energy;

    // Offsets into int_state_buf (int32_t)
    uint64_t off_dirty_pkt_tiles;
    uint64_t off_dirty_pkt_count;
    uint64_t off_lsh_buckets;
    uint64_t off_lsh_counts;
    uint64_t off_active_tiles;
    uint64_t off_cold_cursor;

    // Offsets into scratch_buf (floats)
    uint64_t off_tile_y_preds;
    uint64_t off_tile_y_h2s;
    uint64_t off_tile_pc_mses;
    uint64_t off_tile_r;
    uint64_t off_tile_r_laws;
    uint64_t off_out_y1;
    uint64_t off_out_y2;
    uint64_t off_out_yh2;
    uint64_t off_out_meta;

    // Offsets into stream_f_buf (floats)
    uint64_t off_stream_x;
    uint64_t off_stream_c;
    uint64_t off_stream_y;
    uint64_t off_stream_mag;

    // Offsets into stream_i_buf (int32_t)
    uint64_t off_stream_hi;
    uint64_t off_stream_hc;
};

static const char* kMetalShaderSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant uint D_OBS = 24;
constant uint D_CTX = 12;
constant uint D_OUT = 16;
constant uint TILE_W = 32;
constant uint N_LAWS = 4;
constant uint MAX_LINKS = 4;
constant uint LSH_TABLES = 2;
constant uint LSH_BITS = 3;
constant uint LSH_BUCKETS = 8;
constant uint BUCKET_CAP = 4;
constant uint K_ACTIVE = 4;
constant uint STREAM_LEN = 256;

constant float BETA_HYST = 0.060f;
constant float TAU_G = 0.65f;
constant float TAU_ROUTE = 0.25f;

struct HTLFMetalParams {
    uint B;
    uint NT;
    uint K;
    uint tick;
    uint allow_plasticity;
    uint pad0;

    ulong off_u_fast;
    ulong off_z_re;
    ulong off_z_im;
    ulong off_h_pc;
    ulong off_h_slow;
    ulong off_meta_tag;
    ulong off_elig_prev;

    ulong off_alt_y;
    ulong off_replay_x;
    ulong off_replay_c;
    ulong off_replay_y;

    ulong off_proto_x;
    ulong off_proto_c;
    ulong off_g_tile;
    ulong off_g_logits;
    ulong off_hyst_accum;
    ulong off_link_w;
    ulong off_scalars;

    ulong off_pkt_real;
    ulong off_pkt_z_re;
    ulong off_pkt_z_im;
    ulong off_pkt_energy;

    ulong off_dirty_pkt_tiles;
    ulong off_dirty_pkt_count;
    ulong off_lsh_buckets;
    ulong off_lsh_counts;
    ulong off_active_tiles;
    ulong off_cold_cursor;

    ulong off_tile_y_preds;
    ulong off_tile_y_h2s;
    ulong off_tile_pc_mses;
    ulong off_tile_r;
    ulong off_tile_r_laws;
    ulong off_out_y1;
    ulong off_out_y2;
    ulong off_out_yh2;
    ulong off_out_meta;

    ulong off_stream_x;
    ulong off_stream_c;
    ulong off_stream_y;
    ulong off_stream_mag;

    ulong off_stream_hi;
    ulong off_stream_hc;
};

inline float safe_tanh(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return tanh(x);
}

inline float simd_tree_sum(float v) {
    v += simd_shuffle_down(v, 16);
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return simd_broadcast(v, 0);
}

inline int compute_lsh_bucket_gpu(
    uint table,
    threadgroup const float* sx,
    threadgroup const float* sc,
    bool has_c,
    device const float* lsh_planes
) {
    int code = 0;
    const uint base = table * LSH_BITS;
    const uint stride = D_OBS + D_CTX;
    for (uint b = 0; b < LSH_BITS; ++b) {
        device const float* plane = lsh_planes + (base + b) * stride;
        float acc = 0.0f;
        if (table == 0 && has_c) {
            for (uint d = 0; d < D_CTX; ++d) acc += plane[D_OBS + d] * sc[d];
        } else {
            for (uint d = 0; d < D_OBS; ++d) acc += plane[d] * sx[d];
            if (has_c) {
                for (uint d = 0; d < D_CTX; ++d) acc += 0.35f * plane[D_OBS + d] * sc[d];
            }
        }
        if (acc >= 0.0f) code |= (1 << b);
    }
    return code;
}

// Kernel 1: O(1) Candidate Gather, Score & Top-K Routing (1 threadgroup of 32 threads per batch item b)
kernel void htlf_route_kernel(
    device const float* meta_buf       [[buffer(0)]],
    device const int* links            [[buffer(1)]],
    device const float* pkt_buf        [[buffer(2)]],
    device int* int_state_buf          [[buffer(3)]],
    device float* active_weights       [[buffer(4)]],
    device const float* const_f_buf    [[buffer(5)]],
    device const float* stream_f_buf   [[buffer(6)]],
    device const int* stream_i_buf     [[buffer(7)]],
    constant HTLFMetalParams& p        [[buffer(8)]],
    constant uint& tick_override       [[buffer(9)]],
    uint b                             [[threadgroup_position_in_grid]],
    uint u                             [[thread_index_in_threadgroup]]
) {
    if (b >= p.B) return;
    const uint tick = tick_override;
    const uint s_idx = (tick + b * 7u) & (STREAM_LEN - 1u);
    const bool has_input = (stream_i_buf[p.off_stream_hi + s_idx] != 0);

    threadgroup float tg_x[D_OBS];
    threadgroup float tg_c[D_CTX];
    threadgroup int tg_cands[32];
    threadgroup float tg_scores[32];
    threadgroup int tg_n_cands;
    threadgroup int tg_prev[K_ACTIVE];
    threadgroup float tg_top_scores[K_ACTIVE];

    if (u < D_OBS) tg_x[u] = stream_f_buf[p.off_stream_x + ulong(s_idx) * D_OBS + u];
    if (u < D_CTX) tg_c[u] = stream_f_buf[p.off_stream_c + ulong(s_idx) * D_CTX + u];
    if (u < p.K) tg_prev[u] = int_state_buf[p.off_active_tiles + ulong(b) * p.K + u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_norm2 = 0.0f;
    if (has_input) {
        for (uint d = 0; d < D_CTX; ++d) c_norm2 += tg_c[d] * tg_c[d];
    }
    const bool has_c = has_input && (c_norm2 > 1e-4f);

    const ulong b_tile_base = ulong(b) * ulong(p.NT);
    device const float* lsh_planes = const_f_buf;

    if (u == 0) {
        int n_cands = 0;
        for (uint k = 0; k < p.K; ++k) {
            int t = tg_prev[k];
            if (t >= 0 && t < int(p.NT) && n_cands < 32) {
                bool dup = false;
                for (int i = 0; i < n_cands; ++i) if (tg_cands[i] == t) { dup = true; break; }
                if (!dup) tg_cands[n_cands++] = t;
            }
            if (t >= 0 && t < int(p.NT)) {
                const ulong lbase = (b_tile_base + ulong(t)) * MAX_LINKS;
                for (uint l = 0; l < MAX_LINKS; ++l) {
                    int lt = links[lbase + l];
                    if (lt >= 0 && lt < int(p.NT) && n_cands < 32) {
                        bool dup = false;
                        for (int i = 0; i < n_cands; ++i) if (tg_cands[i] == lt) { dup = true; break; }
                        if (!dup) tg_cands[n_cands++] = lt;
                    }
                }
            }
        }
        if (has_input) {
            const ulong b_lsh = ulong(b) * LSH_TABLES * LSH_BUCKETS * BUCKET_CAP;
            for (uint tbl = 0; tbl < LSH_TABLES; ++tbl) {
                int bkt = compute_lsh_bucket_gpu(tbl, tg_x, tg_c, has_c, lsh_planes);
                ulong idx_base = b_lsh + ulong(tbl * LSH_BUCKETS + uint(bkt)) * BUCKET_CAP;
                for (uint s = 0; s < BUCKET_CAP; ++s) {
                    int lt = int_state_buf[p.off_lsh_buckets + idx_base + s];
                    if (lt >= 0 && lt < int(p.NT) && n_cands < 32) {
                        bool dup = false;
                        for (int i = 0; i < n_cands; ++i) if (tg_cands[i] == lt) { dup = true; break; }
                        if (!dup) tg_cands[n_cands++] = lt;
                    }
                }
            }
            int cursor = int_state_buf[p.off_cold_cursor + b];
            int tries = 0;
            int target_cands = int(min(p.NT, p.K + 3u));
            while (n_cands < target_cands && tries < int(p.NT)) {
                int lt = cursor;
                cursor = (cursor + 1) % int(p.NT);
                tries++;
                if (lt >= 0 && lt < int(p.NT) && n_cands < 32) {
                    bool dup = false;
                    for (int i = 0; i < n_cands; ++i) if (tg_cands[i] == lt) { dup = true; break; }
                    if (!dup) tg_cands[n_cands++] = lt;
                }
            }
            int_state_buf[p.off_cold_cursor + b] = cursor;
        }
        tg_n_cands = n_cands;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel candidate scoring: 1 thread per candidate!
    if (int(u) < tg_n_cands) {
        int t = tg_cands[u];
        bool was_prev = false;
        for (uint k = 0; k < p.K; ++k) {
            if (tg_prev[k] == t) { was_prev = true; break; }
        }
        const ulong gt = b_tile_base + ulong(t);
        float sx_sim = 0.0f, sc_sim = 0.0f;
        if (has_input) {
            device const float* px = meta_buf + p.off_proto_x + gt * D_OBS;
            for (uint d = 0; d < D_OBS; ++d) sx_sim += tg_x[d] * px[d];
            if (has_c) {
                device const float* pc = meta_buf + p.off_proto_c + gt * D_CTX;
                for (uint d = 0; d < D_CTX; ++d) sc_sim += tg_c[d] * pc[d];
            }
        }
        float fatigue = meta_buf[p.off_scalars + gt * 8 + 0];
        float res_n = meta_buf[p.off_scalars + gt * 8 + 6];
        float replay_bonus = (!has_input) ? (0.35f * meta_buf[p.off_scalars + gt * 8 + 7]) : 0.0f;
        float pe = pkt_buf[p.off_pkt_energy + gt];
        float s = 0.0f;
        if (has_input) {
            if (has_c) {
                s = 0.10f * sx_sim + 0.90f * sc_sim + 0.12f * pe + 0.04f * res_n - 0.10f * fatigue;
            } else {
                s = 0.40f * sx_sim + 0.55f * pe + (was_prev ? 0.90f * res_n : 0.10f * res_n) - 0.02f * fatigue;
            }
        } else {
            s = 0.45f * pe + (was_prev ? 0.45f : 0.10f) * res_n + replay_bonus - 0.08f * fatigue;
        }
        tg_scores[u] = s;
    } else {
        tg_scores[u] = -1e31f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (u == 0) {
        const int nc = tg_n_cands;
        for (uint k = 0; k < p.K; ++k) {
            int best_i = -1;
            float best_s = -1e30f;
            int best_t = 0x7fffffff;
            for (int i = 0; i < nc; ++i) {
                float sc = tg_scores[i];
                int tt = tg_cands[i];
                if (sc > best_s || (sc == best_s && tt < best_t)) {
                    best_s = sc;
                    best_i = i;
                    best_t = tt;
                }
            }
            int_state_buf[p.off_active_tiles + ulong(b) * p.K + k] = best_t;
            tg_top_scores[k] = best_s;
            if (best_i >= 0) tg_scores[best_i] = -1e31f;
        }
        float max_s = tg_top_scores[0];
        float w_sum = 0.0f;
        for (uint k = 0; k < p.K; ++k) {
            float w = exp((tg_top_scores[k] - max_s) / TAU_ROUTE);
            active_weights[ulong(b) * p.K + k] = w;
            w_sum += w;
        }
        float inv_wsum = 1.0f / max(1e-8f, w_sum);
        for (uint k = 0; k < p.K; ++k) {
            active_weights[ulong(b) * p.K + k] *= inv_wsum;
        }
    }
}

// Kernel 2: 1 Threadgroup (32 threads = 1 SIMD group) per (batch_item, active_tile) pair
kernel void htlf_tile_step_kernel(
    device float* unit_buf             [[buffer(0)]],
    device float* W_x                  [[buffer(1)]],
    device float* W_c                  [[buffer(2)]],
    device const float* W_y            [[buffer(3)]],
    device float* meta_buf             [[buffer(4)]],
    device const float* pkt_buf        [[buffer(5)]],
    device const int* int_state_buf    [[buffer(6)]],
    device const float* const_f_buf    [[buffer(7)]],
    device float* scratch_buf          [[buffer(8)]],
    device const float* stream_f_buf   [[buffer(9)]],
    device const int* stream_i_buf     [[buffer(10)]],
    constant HTLFMetalParams& p        [[buffer(11)]],
    constant uint& tick_override       [[buffer(12)]],
    uint bk_id                         [[threadgroup_position_in_grid]],
    uint u                             [[thread_index_in_threadgroup]]
) {
    const uint b = bk_id / p.K;
    const uint k = bk_id % p.K;
    if (b >= p.B) return;

    const uint tick = tick_override;
    const uint s_idx = (tick + b * 7u) & (STREAM_LEN - 1u);
    const bool has_input = (stream_i_buf[p.off_stream_hi + s_idx] != 0);

    threadgroup float tg_x[D_OBS];
    threadgroup float tg_c[D_CTX];
    threadgroup float tg_err_x[D_OBS];
    threadgroup float tg_g_eff[N_LAWS];

    if (u < D_OBS) tg_x[u] = stream_f_buf[p.off_stream_x + ulong(s_idx) * D_OBS + u];
    if (u < D_CTX) tg_c[u] = stream_f_buf[p.off_stream_c + ulong(s_idx) * D_CTX + u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_norm2 = 0.0f;
    if (has_input) {
        for (uint d = 0; d < D_CTX; ++d) c_norm2 += tg_c[d] * tg_c[d];
    }
    const bool has_c = has_input && (c_norm2 > 1e-4f);

    const int t = int_state_buf[p.off_active_tiles + ulong(b) * p.K + k];
    const ulong gt = ulong(b) * ulong(p.NT) + ulong(t);
    const ulong u_off = gt * TILE_W;
    const ulong wx_off = gt * D_OBS * TILE_W;
    const ulong wc_off = gt * D_CTX * TILE_W;
    const ulong wy_off = gt * D_OUT * TILE_W;

    const float inv_rtw = 1.0f / sqrt(float(TILE_W));

    // Read lane u's persistent tile state into registers
    float uf = unit_buf[p.off_u_fast + u_off + u];
    float zr = unit_buf[p.off_z_re + u_off + u];
    float zi = unit_buf[p.off_z_im + u_off + u];
    float hpc = unit_buf[p.off_h_pc + u_off + u];
    float hs = unit_buf[p.off_h_slow + u_off + u];
    float mtag = unit_buf[p.off_meta_tag + u_off + u];

    float pkt_r = pkt_buf[p.off_pkt_real + u_off + u];
    float pkt_zr = pkt_buf[p.off_pkt_z_re + u_off + u];
    float pkt_zi = pkt_buf[p.off_pkt_z_im + u_off + u];

    float s_x = 0.0f, s_c = 0.0f, drive = 0.0f;
    if (has_input) {
        for (uint d = 0; d < D_OBS; ++d) {
            s_x += W_x[wx_off + ulong(d) * TILE_W + u] * tg_x[d];
        }
        if (has_c) {
            for (uint d = 0; d < D_CTX; ++d) {
                s_c += W_c[wc_off + ulong(d) * TILE_W + u] * tg_c[d];
            }
        }
        float tc = has_c ? safe_tanh(0.85f * s_c) : 0.0f;
        drive = 0.58f * s_x * (0.65f + 0.90f * tc) + 0.28f * tc;
    }

    // L0_FAST_SENS
    float target = safe_tanh(drive + 0.20f * pkt_r);
    float uf_new = 0.08f * uf + 0.92f * target;
    float tile_flux = simd_tree_sum(abs(uf_new - uf)) / float(TILE_W);

    // L1_PHASE_BIND
    float zbar_re = simd_tree_sum(zr) / float(TILE_W);
    float zbar_im = simd_tree_sum(zi) / float(TILE_W);
    float omega = const_f_buf[LSH_TABLES * LSH_BITS * (D_OBS + D_CTX) + u];
    float cw = cos(omega);
    float sw = sin(omega);
    float zr_rot = zr * cw - zi * sw;
    float zi_rot = zr * sw + zi * cw;
    float r2 = zr_rot * zr_rot + zi_rot * zi_rot;
    float r = sqrt(r2);
    float shunt = r / (r + 0.15f);

    float inj_re = 0.0f, inj_im = 0.0f, decay_z = 0.88f;
    if (has_input && has_c) {
        float phi = 0.65f * s_c + 0.30f * sin(0.7f * float(u));
        float amp = 0.90f * safe_tanh(drive);
        inj_re = amp * cos(phi);
        inj_im = amp * sin(phi);
        decay_z = 0.35f;
    } else if (has_input) {
        inj_re = 0.05f * safe_tanh(s_x);
        decay_z = 0.92f;
    }
    float zr_new = clamp(decay_z * zr_rot + inj_re + 0.15f * pkt_zr - 0.20f * shunt * zbar_re - 0.08f * r2 * zr_rot, -2.0f, 2.0f);
    float zi_new = clamp(decay_z * zi_rot + inj_im + 0.15f * pkt_zi - 0.20f * shunt * zbar_im - 0.08f * r2 * zi_rot, -2.0f, 2.0f);
    float r_l1 = 0.85f * zr_new + 0.35f * zi_new;

    // L2_PRED_CODE
    float h_cur = 0.40f * hpc + 0.60f * safe_tanh(drive);
    float pc_mse = 0.0f;
    if (has_input) {
        for (int it = 0; it < 3; ++it) {
            pc_mse = 0.0f;
            float d_err = 0.0f;
            for (uint d = 0; d < D_OBS; ++d) {
                float wval = W_x[wx_off + ulong(d) * TILE_W + u];
                float x_hat = simd_tree_sum(wval * h_cur);
                float ex = tg_x[d] - x_hat * inv_rtw;
                if (u == 0) tg_err_x[d] = ex;
                pc_mse += ex * ex;
                d_err += wval * ex;
            }
            pc_mse /= float(D_OBS);
            h_cur = safe_tanh(0.82f * h_cur + 0.35f * inv_rtw * d_err + 0.25f * drive + 0.15f * pkt_r);
        }
    } else {
        h_cur = safe_tanh(0.80f * h_cur + 0.20f * pkt_r);
    }

    // L3_CONSOL_SLOW
    float alpha_slow = has_input ? 0.06f : 0.20f;
    float hs_new = (1.0f - alpha_slow) * hs + alpha_slow * (0.5f * uf_new + 0.5f * h_cur);

    // Commit transient dynamical state
    unit_buf[p.off_u_fast + u_off + u] = uf_new;
    unit_buf[p.off_z_re + u_off + u] = zr_new;
    unit_buf[p.off_z_im + u_off + u] = zi_new;
    unit_buf[p.off_h_pc + u_off + u] = h_cur;
    unit_buf[p.off_h_slow + u_off + u] = hs_new;

    float z_norm = sqrt(simd_tree_sum(zr_new * zr_new + zi_new * zi_new) / float(TILE_W));
    if (u == 0) {
        meta_buf[p.off_scalars + gt * 8 + 6] = z_norm;
        meta_buf[p.off_scalars + gt * 8 + 3] = 0.90f * meta_buf[p.off_scalars + gt * 8 + 3] + 0.10f * pc_mse;

        float err_loc = meta_buf[p.off_scalars + gt * 8 + 2];
        float mod_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!has_input) {
            mod_l[3] = 1.60f;
            mod_l[1] = 0.30f * min(1.0f, z_norm);
        } else if (!has_c) {
            mod_l[1] = 1.45f * min(1.0f, z_norm * 1.6f + 0.15f);
            mod_l[2] = 0.90f * min(1.0f, pc_mse * 6.0f + 0.30f);
        } else {
            mod_l[0] = 0.80f * min(1.0f, tile_flux * 2.0f + 0.30f) + 1.65f * min(1.0f, err_loc * 2.0f);
            mod_l[2] = 0.65f * min(1.0f, pc_mse * 5.0f + 0.15f);
            mod_l[3] = 0.25f * max(0.0f, 1.0f - err_loc * 3.0f);
        }
        float comb[4];
        float max_c = -1e9f;
        for (uint l = 0; l < N_LAWS; ++l) {
            comb[l] = (meta_buf[p.off_g_logits + gt * N_LAWS + l] + mod_l[l]) / TAU_G;
            if (comb[l] > max_c) max_c = comb[l];
        }
        float csum = 0.0f;
        float g_target[4];
        for (uint l = 0; l < N_LAWS; ++l) {
            g_target[l] = exp(comb[l] - max_c);
            csum += g_target[l];
        }
        for (uint l = 0; l < N_LAWS; ++l) g_target[l] /= csum;

        float gsum = 0.0f;
        for (uint l = 0; l < N_LAWS; ++l) {
            float gm = meta_buf[p.off_g_tile + gt * N_LAWS + l];
            float diff = g_target[l] - gm;
            if (abs(diff) > BETA_HYST) {
                float sg = 0.45f * (diff - copysign(BETA_HYST, diff));
                gm = max(0.0f, gm + sg);
                meta_buf[p.off_g_tile + gt * N_LAWS + l] = gm;
            }
            gsum += gm;
        }
        float inv_gs = 1.0f / max(1e-8f, gsum);
        for (uint l = 0; l < N_LAWS; ++l) {
            float nv = meta_buf[p.off_g_tile + gt * N_LAWS + l] * inv_gs;
            meta_buf[p.off_g_tile + gt * N_LAWS + l] = nv;
            tg_g_eff[l] = nv;
        }
        scratch_buf[p.off_tile_pc_mses + bk_id] = pc_mse;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tr = tg_g_eff[0] * uf_new + tg_g_eff[1] * r_l1 + tg_g_eff[2] * h_cur + tg_g_eff[3] * hs_new;
    float rh2 = tg_g_eff[1] * r_l1 + (1.0f - tg_g_eff[1]) * tr;

    if (p.allow_plasticity != 0) {
        scratch_buf[p.off_tile_r + ulong(bk_id) * TILE_W + u] = tr;
        ulong base_l = p.off_tile_r_laws + ulong(bk_id) * N_LAWS * TILE_W;
        scratch_buf[base_l + 0 * TILE_W + u] = uf_new;
        scratch_buf[base_l + 1 * TILE_W + u] = r_l1;
        scratch_buf[base_l + 2 * TILE_W + u] = h_cur;
        scratch_buf[base_l + 3 * TILE_W + u] = hs_new;
    }

    // Readout
    for (uint o = 0; o < D_OUT; ++o) {
        float wyv = W_y[wy_off + ulong(o) * TILE_W + u];
        float y1 = simd_tree_sum(wyv * tr);
        float y2 = simd_tree_sum(wyv * rh2);
        if (u == 0) {
            scratch_buf[p.off_tile_y_preds + ulong(bk_id) * D_OUT + o] = y1;
            scratch_buf[p.off_tile_y_h2s + ulong(bk_id) * D_OUT + o] = y2;
        }
    }

    // Unsupervised receptive & predictive-coding plasticity
    if (p.allow_plasticity != 0 && has_input) {
        const float prot = 1.0f - 0.65f * mtag;
        const float lr_in = 0.015f;
        for (uint d = 0; d < D_OBS; ++d) {
            float ex = tg_err_x[d];
            ulong idx = wx_off + ulong(d) * TILE_W + u;
            W_x[idx] = 0.9995f * W_x[idx] + lr_in * prot * ex * h_cur * inv_rtw;
        }
        if (has_c) {
            const float lr_c = 0.010f;
            for (uint d = 0; d < D_CTX; ++d) {
                float cv = tg_c[d];
                ulong idx = wc_off + ulong(d) * TILE_W + u;
                float wc_old = W_c[idx];
                W_c[idx] = wc_old + lr_c * prot * tr * (cv - tr * wc_old);
            }
        }
    }
}

// Kernel 3: Prediction Reduce + Consequence Plasticity + Sparse Dirty Packet Clear & Emit
kernel void htlf_reduce_and_pkt_kernel(
    device float* unit_buf             [[buffer(0)]],
    device const float* W_x            [[buffer(1)]],
    device const float* W_c            [[buffer(2)]],
    device float* W_y                  [[buffer(3)]],
    device float* aux_buf              [[buffer(4)]],
    device float* meta_buf             [[buffer(5)]],
    device const int* links            [[buffer(6)]],
    device float* pkt_buf              [[buffer(7)]],
    device int* int_state_buf          [[buffer(8)]],
    device const float* active_weights [[buffer(9)]],
    device const float* const_f_buf    [[buffer(10)]],
    device float* scratch_buf          [[buffer(11)]],
    device const float* stream_f_buf   [[buffer(12)]],
    device const int* stream_i_buf     [[buffer(13)]],
    constant HTLFMetalParams& p        [[buffer(14)]],
    constant uint& tick_override       [[buffer(15)]],
    uint b                             [[threadgroup_position_in_grid]],
    uint u                             [[thread_index_in_threadgroup]]
) {
    if (b >= p.B) return;
    const uint tick = tick_override;
    const uint s_idx = (tick + b * 7u) & (STREAM_LEN - 1u);
    const bool has_input = (stream_i_buf[p.off_stream_hi + s_idx] != 0);
    const bool has_consequence = (stream_i_buf[p.off_stream_hc + s_idx] != 0);
    const float consequence_mag = stream_f_buf[p.off_stream_mag + s_idx];

    threadgroup float tg_x[D_OBS];
    threadgroup float tg_c[D_CTX];
    threadgroup float tg_y[D_OUT];
    threadgroup float tg_yp1[D_OUT];
    threadgroup float tg_yh2[D_OUT];
    threadgroup float tg_yp2[D_OUT];
    threadgroup int tg_at[K_ACTIVE];
    threadgroup float tg_aw[K_ACTIVE];

    if (u < D_OBS) tg_x[u] = stream_f_buf[p.off_stream_x + ulong(s_idx) * D_OBS + u];
    if (u < D_CTX) tg_c[u] = stream_f_buf[p.off_stream_c + ulong(s_idx) * D_CTX + u];
    if (u < D_OUT) tg_y[u] = stream_f_buf[p.off_stream_y + ulong(s_idx) * D_OUT + u];
    if (u < p.K) {
        tg_at[u] = int_state_buf[p.off_active_tiles + ulong(b) * p.K + u];
        tg_aw[u] = active_weights[ulong(b) * p.K + u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c_norm2 = 0.0f;
    if (has_input) {
        for (uint d = 0; d < D_CTX; ++d) c_norm2 += tg_c[d] * tg_c[d];
    }
    const bool has_c = has_input && (c_norm2 > 1e-4f);
    const ulong b_tile_base = ulong(b) * ulong(p.NT);
    const ulong b_k_base = ulong(b) * ulong(p.K);

    // 1. Reduce predictions across K active tiles
    if (u == 0) {
        float n1 = 0.0f, n2 = 0.0f;
        for (uint o = 0; o < D_OUT; ++o) {
            float a1 = 0.0f, a2 = 0.0f;
            for (uint k = 0; k < p.K; ++k) {
                float wk = tg_aw[k];
                a1 += wk * scratch_buf[p.off_tile_y_preds + (b_k_base + k) * D_OUT + o];
                a2 += wk * scratch_buf[p.off_tile_y_h2s + (b_k_base + k) * D_OUT + o];
            }
            tg_yp1[o] = a1;
            tg_yh2[o] = a2;
            n1 += a1 * a1;
            n2 += a2 * a2;
        }
        float inv1 = (n1 > 1e-12f) ? (1.0f / sqrt(n1)) : 0.0f;
        float inv2 = (n2 > 1e-12f) ? (1.0f / sqrt(n2)) : 0.0f;
        for (uint o = 0; o < D_OUT; ++o) {
            tg_yp1[o] *= inv1;
            tg_yh2[o] *= inv2;
            scratch_buf[p.off_out_y1 + ulong(b) * D_OUT + o] = tg_yp1[o];
            scratch_buf[p.off_out_yh2 + ulong(b) * D_OUT + o] = tg_yh2[o];
        }

        // Secondary mode hypothesis
        float best_alt_score = -1.0f;
        float cand_alt[D_OUT];
        for (uint o = 0; o < D_OUT; ++o) cand_alt[o] = 0.0f;
        for (uint k = 0; k < p.K; ++k) {
            float yk[D_OUT];
            float nk = 0.0f;
            for (uint o = 0; o < D_OUT; ++o) {
                yk[o] = scratch_buf[p.off_tile_y_preds + (b_k_base + k) * D_OUT + o];
                nk += yk[o] * yk[o];
            }
            float invk = (nk > 1e-12f) ? (1.0f / sqrt(nk)) : 0.0f;
            float dotp = 0.0f, na = 0.0f, nb = 0.0f;
            for (uint o = 0; o < D_OUT; ++o) {
                yk[o] *= invk;
                dotp += tg_yp1[o] * yk[o];
                na += tg_yp1[o] * tg_yp1[o];
                nb += yk[o] * yk[o];
            }
            float cos_k = dotp / sqrt(max(1e-12f, na * nb));
            float sc = tg_aw[k] * (0.2f + (1.0f - cos_k));
            if (sc > best_alt_score) {
                best_alt_score = sc;
                for (uint o = 0; o < D_OUT; ++o) cand_alt[o] = yk[o];
            }
        }
        {
            const ulong gt0 = b_tile_base + ulong(tg_at[0]);
            float ay[D_OUT];
            float na = 0.0f;
            for (uint o = 0; o < D_OUT; ++o) {
                ay[o] = aux_buf[p.off_alt_y + gt0 * D_OUT + o];
                na += ay[o] * ay[o];
            }
            if (na > 0.1f && meta_buf[p.off_scalars + gt0 * 8 + 5] > 0.15f) {
                float inva = 1.0f / sqrt(na);
                float dotp = 0.0f, np1 = 0.0f, np2 = 0.0f;
                for (uint o = 0; o < D_OUT; ++o) {
                    ay[o] *= inva;
                    dotp += tg_yp1[o] * ay[o];
                    np1 += tg_yp1[o] * tg_yp1[o];
                    np2 += ay[o] * ay[o];
                }
                float div = 1.0f - (dotp / sqrt(max(1e-12f, np1 * np2)));
                if (!has_c || div > 0.45f) {
                    for (uint o = 0; o < D_OUT; ++o) cand_alt[o] = ay[o];
                }
            }
        }
        float nalt = 0.0f;
        for (uint o = 0; o < D_OUT; ++o) nalt += cand_alt[o] * cand_alt[o];
        float inval = (nalt > 1e-12f) ? (1.0f / sqrt(nalt)) : 0.0f;
        for (uint o = 0; o < D_OUT; ++o) {
            tg_yp2[o] = cand_alt[o] * inval;
            scratch_buf[p.off_out_y2 + ulong(b) * D_OUT + o] = tg_yp2[o];
        }

        float dot12 = 0.0f, n_1 = 0.0f, n_2 = 0.0f;
        for (uint o = 0; o < D_OUT; ++o) {
            dot12 += tg_yp1[o] * tg_yp2[o];
            n_1 += tg_yp1[o] * tg_yp1[o];
            n_2 += tg_yp2[o] * tg_yp2[o];
        }
        float mode_sep = 1.0f - (dot12 / sqrt(max(1e-12f, n_1 * n_2)));
        float mean_pc_mse = 0.0f;
        for (uint k = 0; k < p.K; ++k) mean_pc_mse += tg_aw[k] * scratch_buf[p.off_tile_pc_mses + b_k_base + k];
        const ulong gt0 = b_tile_base + ulong(tg_at[0]);
        float t0_visit = meta_buf[p.off_scalars + gt0 * 8 + 1];
        float t0_err_ema = meta_buf[p.off_scalars + gt0 * 8 + 2];

        float p1 = 0.5f, unc = 0.05f, prio = 0.02f;
        if (has_input && !has_c) {
            float w0 = tg_aw[0];
            float w1 = (p.K > 1) ? tg_aw[1] : 0.0f;
            float w_ratio = w0 / max(1e-5f, w0 + w1);
            p1 = clamp(0.45f + 0.15f * (w_ratio - 0.5f), 0.35f, 0.65f);
            unc = clamp(0.35f + 0.45f * mode_sep + 0.5f * mean_pc_mse, 0.1f, 1.5f);
            prio = clamp(0.25f + 0.35f * mode_sep + 0.40f * mean_pc_mse, 0.05f, 2.0f);
        } else if (has_input) {
            float novelty = clamp(mean_pc_mse * 8.0f, 0.0f, 1.0f);
            float rare_factor = exp(-18.0f * t0_visit);
            p1 = clamp(0.96f - 0.45f * novelty - 0.35f * rare_factor - 0.20f * t0_err_ema, 0.05f, 0.99f);
            unc = clamp(0.05f + 0.80f * novelty + 0.65f * t0_err_ema, 0.01f, 2.0f);
            prio = clamp(0.10f + 1.20f * novelty + 1.50f * t0_err_ema + 1.20f * rare_factor * meta_buf[p.off_scalars + gt0 * 8 + 4], 0.02f, 5.0f);
        }
        scratch_buf[p.off_out_meta + ulong(b) * 4 + 0] = p1;
        scratch_buf[p.off_out_meta + ulong(b) * 4 + 1] = unc;
        scratch_buf[p.off_out_meta + ulong(b) * 4 + 2] = prio;
        scratch_buf[p.off_out_meta + ulong(b) * 4 + 3] = tg_yp1[0] + 0.1f * p1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Plasticity (prototypes, LSH, W_y, replay, elig_prev, g_logits)
    if (p.allow_plasticity != 0) {
        if (u == 0) {
            device const float* lsh_planes = const_f_buf;
            for (uint k = 0; k < p.K; ++k) {
                const int t = tg_at[k];
                const ulong gt = b_tile_base + ulong(t);
                const float wk = tg_aw[k];
                meta_buf[p.off_scalars + gt * 8 + 0] = clamp(0.92f * meta_buf[p.off_scalars + gt * 8 + 0] + 0.12f * wk, 0.0f, 1.0f);
                meta_buf[p.off_scalars + gt * 8 + 1] = 0.995f * meta_buf[p.off_scalars + gt * 8 + 1] + 0.005f * (k == 0 ? 1.0f : 0.0f);
                if (has_input && k == 0) {
                    const float p_lr = has_consequence ? (0.04f * min(2.5f, consequence_mag)) : 0.02f;
                    float nx = 0.0f;
                    for (uint d = 0; d < D_OBS; ++d) {
                        float v = (1.0f - p_lr) * meta_buf[p.off_proto_x + gt * D_OBS + d] + p_lr * tg_x[d];
                        meta_buf[p.off_proto_x + gt * D_OBS + d] = v;
                        nx += v * v;
                    }
                    float invx = (nx > 1e-12f) ? (1.0f / sqrt(nx)) : 0.0f;
                    threadgroup float px_tmp[D_OBS];
                    for (uint d = 0; d < D_OBS; ++d) {
                        float v = meta_buf[p.off_proto_x + gt * D_OBS + d] * invx;
                        meta_buf[p.off_proto_x + gt * D_OBS + d] = v;
                        px_tmp[d] = v;
                    }
                    threadgroup float pc_tmp[D_CTX];
                    if (has_c) {
                        float nc = 0.0f;
                        for (uint d = 0; d < D_CTX; ++d) {
                            float v = (1.0f - p_lr) * meta_buf[p.off_proto_c + gt * D_CTX + d] + p_lr * tg_c[d];
                            meta_buf[p.off_proto_c + gt * D_CTX + d] = v;
                            nc += v * v;
                        }
                        float invc = (nc > 1e-12f) ? (1.0f / sqrt(nc)) : 0.0f;
                        for (uint d = 0; d < D_CTX; ++d) {
                            float v = meta_buf[p.off_proto_c + gt * D_CTX + d] * invc;
                            meta_buf[p.off_proto_c + gt * D_CTX + d] = v;
                            pc_tmp[d] = v;
                        }
                    } else {
                        for (uint d = 0; d < D_CTX; ++d) pc_tmp[d] = meta_buf[p.off_proto_c + gt * D_CTX + d];
                    }
                    // insert_lsh
                    const ulong b_lsh = ulong(b) * LSH_TABLES * LSH_BUCKETS * BUCKET_CAP;
                    const ulong b_cnt = ulong(b) * LSH_TABLES * LSH_BUCKETS;
                    for (uint tbl = 0; tbl < LSH_TABLES; ++tbl) {
                        int bkt = compute_lsh_bucket_gpu(tbl, px_tmp, pc_tmp, true, lsh_planes);
                        ulong idx_base = b_lsh + ulong(tbl * LSH_BUCKETS + uint(bkt)) * BUCKET_CAP;
                        bool already = false;
                        for (uint s = 0; s < BUCKET_CAP; ++s) {
                            if (int_state_buf[p.off_lsh_buckets + idx_base + s] == t) { already = true; break; }
                        }
                        if (!already) {
                            int cnt = int_state_buf[p.off_lsh_counts + b_cnt + tbl * LSH_BUCKETS + uint(bkt)];
                            int pos = cnt % int(BUCKET_CAP);
                            int_state_buf[p.off_lsh_buckets + idx_base + uint(pos)] = t;
                            int_state_buf[p.off_lsh_counts + b_cnt + tbl * LSH_BUCKETS + uint(bkt)] = cnt + 1;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_consequence) {
            float mag = clamp(consequence_mag, 0.25f, 4.5f);
            float dot_p = 0.0f, na = 0.0f, nb = 0.0f;
            for (uint o = 0; o < D_OUT; ++o) {
                dot_p += tg_yp1[o] * tg_y[o];
                na += tg_yp1[o] * tg_yp1[o];
                nb += tg_y[o] * tg_y[o];
            }
            float global_cos = dot_p / sqrt(max(1e-12f, na * nb));
            float global_err = 1.0f - global_cos;

            if (u == 0) {
                const ulong gt0 = b_tile_base + ulong(tg_at[0]);
                if (!has_c && global_cos < 0.60f) {
                    for (uint o = 0; o < D_OUT; ++o) {
                        aux_buf[p.off_alt_y + gt0 * D_OUT + o] = 0.70f * aux_buf[p.off_alt_y + gt0 * D_OUT + o] + 0.30f * tg_y[o];
                    }
                    meta_buf[p.off_scalars + gt0 * 8 + 5] = min(1.0f, meta_buf[p.off_scalars + gt0 * 8 + 5] + 0.25f);
                }
                if (mag >= 0.8f && (mag > meta_buf[p.off_scalars + gt0 * 8 + 4] || meta_buf[p.off_scalars + gt0 * 8 + 7] < 0.5f || global_err > 0.35f)) {
                    for (uint d = 0; d < D_OBS; ++d) aux_buf[p.off_replay_x + gt0 * D_OBS + d] = tg_x[d];
                    for (uint d = 0; d < D_CTX; ++d) aux_buf[p.off_replay_c + gt0 * D_CTX + d] = tg_c[d];
                    for (uint o = 0; o < D_OUT; ++o) aux_buf[p.off_replay_y + gt0 * D_OUT + o] = tg_y[o];
                    meta_buf[p.off_scalars + gt0 * 8 + 4] = mag;
                    meta_buf[p.off_scalars + gt0 * 8 + 7] = 1.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float lr_base = (mag < 0.75f) ? 0.04f : (0.12f * sqrt(mag));
            for (uint k = 0; k < p.K; ++k) {
                const int t = tg_at[k];
                const ulong gt = b_tile_base + ulong(t);
                const ulong u_off = gt * TILE_W;
                const ulong wy_off = gt * D_OUT * TILE_W;
                const ulong bk_tr = (b_k_base + k) * TILE_W;
                const float wk = tg_aw[k];
                const float tile_lr = lr_base * wk * (k == 0 && mag > 1.5f ? 1.8f : 1.0f);

                float err_ema = 0.85f * meta_buf[p.off_scalars + gt * 8 + 2] + 0.15f * global_err;
                simdgroup_barrier(mem_flags::mem_device);
                if (u == 0) meta_buf[p.off_scalars + gt * 8 + 2] = err_ema;
                float mt = unit_buf[p.off_meta_tag + u_off + u];
                if (err_ema > 0.35f) {
                    mt *= 0.82f;
                    unit_buf[p.off_meta_tag + u_off + u] = mt;
                }

                float tr_u = scratch_buf[p.off_tile_r + bk_tr + u];
                float r_norm2 = 1e-4f + simd_tree_sum(tr_u * tr_u);
                float inv_rn = 1.0f / (1.0f + 0.25f * r_norm2);
                float prot = (mag > 1.5f && k > 0) ? (1.0f - 0.75f * mt) : (1.0f - 0.35f * mt);
                for (uint o = 0; o < D_OUT; ++o) {
                    float target_err = tg_y[o] - 0.65f * scratch_buf[p.off_tile_y_preds + (b_k_base + k) * D_OUT + o] - 0.35f * tg_yp1[o];
                    ulong idx = wy_off + ulong(o) * TILE_W + u;
                    W_y[idx] = 0.9988f * W_y[idx] + tile_lr * prot * target_err * tr_u * inv_rn;
                }

                float ev = unit_buf[p.off_elig_prev + u_off + u];
                float elig_norm2 = simd_tree_sum(ev * ev);
                if (elig_norm2 > 1e-3f && mag < 2.0f) {
                    const float elig_lr = 0.14f * wk;
                    const float denom = 1.0f + 0.25f * elig_norm2;
                    for (uint o = 0; o < D_OUT; ++o) {
                        ulong idx = wy_off + ulong(o) * TILE_W + u;
                        float wyv = W_y[idx];
                        float y_elig = simd_tree_sum(wyv * ev);
                        float e_err = tg_y[o] - y_elig;
                        W_y[idx] = wyv + elig_lr * e_err * ev / denom;
                    }
                }
            }
        } else if (!has_input) {
            for (uint k = 0; k < p.K; ++k) {
                const int t = tg_at[k];
                const ulong gt = b_tile_base + ulong(t);
                const ulong u_off = gt * TILE_W;
                const ulong wy_off = gt * D_OUT * TILE_W;
                const float g_l3 = meta_buf[p.off_g_tile + gt * N_LAWS + 3];
                if (meta_buf[p.off_scalars + gt * 8 + 7] > 0.5f && g_l3 > 0.08f) {
                    float rc_norm = 0.0f;
                    for (uint d = 0; d < D_CTX; ++d) {
                        float v = aux_buf[p.off_replay_c + gt * D_CTX + d];
                        rc_norm += v * v;
                    }
                    bool has_rc = rc_norm > 1e-4f;
                    float rx_drive = 0.0f;
                    for (uint d = 0; d < D_OBS; ++d) {
                        rx_drive += W_x[(gt * D_OBS + d) * TILE_W + u] * aux_buf[p.off_replay_x + gt * D_OBS + d];
                    }
                    float sc_buf = 0.0f;
                    if (has_rc) {
                        for (uint d = 0; d < D_CTX; ++d) {
                            sc_buf += W_c[(gt * D_CTX + d) * TILE_W + u] * aux_buf[p.off_replay_c + gt * D_CTX + d];
                        }
                    }
                    float tc = has_rc ? safe_tanh(sc_buf) : 0.0f;
                    float r_rep = safe_tanh(rx_drive * (0.60f + 0.85f * tc) + 0.35f * tc);
                    float rn2 = 1e-4f + simd_tree_sum(r_rep * r_rep);
                    float inv_rn = 1.0f / (1.0f + 0.25f * rn2);
                    float q_lr = 0.03f * g_l3 * tg_aw[k];
                    for (uint o = 0; o < D_OUT; ++o) {
                        ulong idx = wy_off + ulong(o) * TILE_W + u;
                        float wyv = W_y[idx];
                        float yhat = simd_tree_sum(wyv * r_rep);
                        float err = aux_buf[p.off_replay_y + gt * D_OUT + o] - yhat;
                        W_y[idx] = 0.9996f * wyv + q_lr * err * r_rep * inv_rn;
                    }
                    unit_buf[p.off_meta_tag + u_off + u] = min(0.85f, unit_buf[p.off_meta_tag + u_off + u] + 0.008f * g_l3 * abs(r_rep));
                }
            }
        }

        // Update 1-step eligibility trace
        for (uint k = 0; k < p.K; ++k) {
            const ulong u_off = (b_tile_base + ulong(tg_at[k])) * TILE_W;
            const ulong bk_tr = (b_k_base + k) * TILE_W;
            unit_buf[p.off_elig_prev + u_off + u] = 0.55f * unit_buf[p.off_elig_prev + u_off + u]
                                                  + 0.45f * scratch_buf[p.off_tile_r + bk_tr + u];
        }

        // Slow tile specialization logits update
        for (uint k = 0; k < p.K; ++k) {
            const int t = tg_at[k];
            const ulong gt = b_tile_base + ulong(t);
            const ulong wy_off = gt * D_OUT * TILE_W;
            const ulong bk_laws = (b_k_base + k) * N_LAWS * TILE_W;

            float adv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (has_consequence) {
                float err_l[4];
                float mean_err = 0.0f;
                for (uint l = 0; l < N_LAWS; ++l) {
                    float r_lu = scratch_buf[p.off_tile_r_laws + bk_laws + l * TILE_W + u];
                    float yl[D_OUT];
                    float n2 = 0.0f;
                    for (uint o = 0; o < D_OUT; ++o) {
                        float v = simd_tree_sum(W_y[wy_off + ulong(o) * TILE_W + u] * r_lu);
                        yl[o] = v;
                        n2 += v * v;
                    }
                    float invn = (n2 > 1e-12f) ? (1.0f / sqrt(n2)) : 0.0f;
                    float dp = 0.0f, na = 0.0f, nb = 0.0f;
                    for (uint o = 0; o < D_OUT; ++o) {
                        float yn = yl[o] * invn;
                        dp += yn * tg_y[o];
                        na += yn * yn;
                        nb += tg_y[o] * tg_y[o];
                    }
                    err_l[l] = 1.0f - (dp / sqrt(max(1e-12f, na * nb)));
                    mean_err += err_l[l];
                }
                mean_err /= float(N_LAWS);
                for (uint l = 0; l < N_LAWS; ++l) adv[l] += 0.85f * (mean_err - err_l[l]);
            } else if (!has_input) {
                adv[3] += 0.15f;
            } else if (!has_c) {
                adv[1] += 0.20f * min(1.0f, meta_buf[p.off_scalars + gt * 8 + 6]);
            }

            if (u == 0) {
                float mean_adv = 0.25f * (adv[0] + adv[1] + adv[2] + adv[3]);
                for (uint l = 0; l < N_LAWS; ++l) {
                    float ha = 0.85f * meta_buf[p.off_hyst_accum + gt * N_LAWS + l] + 0.15f * (adv[l] - mean_adv);
                    meta_buf[p.off_hyst_accum + gt * N_LAWS + l] = ha;
                    float gl = meta_buf[p.off_g_logits + gt * N_LAWS + l];
                    if (abs(ha) > BETA_HYST) {
                        float eff = ha - copysign(BETA_HYST, ha);
                        gl = clamp(0.992f * gl + 0.35f * eff, -1.2f, 1.2f);
                    } else {
                        gl *= 0.994f;
                    }
                    meta_buf[p.off_g_logits + gt * N_LAWS + l] = gl;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Clear previous dirty packets ONLY & emit outgoing packets along MAX_LINKS
    const ulong dirty_base = ulong(b) * p.K * MAX_LINKS;
    const int nd = int_state_buf[p.off_dirty_pkt_count + b];
    for (int i = 0; i < nd; ++i) {
        int dt = int_state_buf[p.off_dirty_pkt_tiles + dirty_base + uint(i)];
        const ulong d_gt = b_tile_base + ulong(dt);
        const ulong du_off = d_gt * TILE_W;
        pkt_buf[p.off_pkt_real + du_off + u] = 0.0f;
        pkt_buf[p.off_pkt_z_re + du_off + u] = 0.0f;
        pkt_buf[p.off_pkt_z_im + du_off + u] = 0.0f;
        if (u == 0) pkt_buf[p.off_pkt_energy + d_gt] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    int new_nd = 0;
    for (uint k = 0; k < p.K; ++k) {
        const int src = tg_at[k];
        const ulong s_gt = b_tile_base + ulong(src);
        const ulong s_off = s_gt * TILE_W;
        const float wk = tg_aw[k];
        float pr = unit_buf[p.off_u_fast + s_off + u] + 0.5f * unit_buf[p.off_h_pc + s_off + u];
        float zr_s = unit_buf[p.off_z_re + s_off + u];
        float zi_s = unit_buf[p.off_z_im + s_off + u];
        float e_sum = simd_tree_sum(abs(pr));

        for (uint l = 0; l < MAX_LINKS; ++l) {
            const int dst = links[s_gt * MAX_LINKS + l];
            if (dst < 0 || dst >= int(p.NT)) continue;
            const float lw = meta_buf[p.off_link_w + s_gt * MAX_LINKS + l] * wk;
            const ulong d_gt = b_tile_base + ulong(dst);
            const ulong d_off = d_gt * TILE_W;
            if (u == 0) {
                if (pkt_buf[p.off_pkt_energy + d_gt] == 0.0f) {
                    int_state_buf[p.off_dirty_pkt_tiles + dirty_base + uint(new_nd++)] = dst;
                }
                pkt_buf[p.off_pkt_energy + d_gt] += lw * (e_sum / float(TILE_W));
            }
            pkt_buf[p.off_pkt_real + d_off + u] += lw * pr;
            pkt_buf[p.off_pkt_z_re + d_off + u] += lw * zr_s;
            pkt_buf[p.off_pkt_z_im + d_off + u] += lw * zi_s;
        }
    }
    if (u == 0) int_state_buf[p.off_dirty_pkt_count + b] = new_nd;
}
)METAL";

// ============================================================================
// Metal Engine Wrapper (MTLResourceStorageModeShared)
// ============================================================================
struct MetalPipelines {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_route = nil;
    id<MTLComputePipelineState> pso_tile = nil;
    id<MTLComputePipelineState> pso_reduce = nil;
    double compile_ms = 0.0;
};

MetalPipelines init_metal_pipelines() {
    MetalPipelines mp;
    mp.device = MTLCreateSystemDefaultDevice();
    if (!mp.device) {
        std::cerr << "ERROR: No Metal device found.\n";
        std::exit(1);
    }
    mp.queue = [mp.device newCommandQueue];

    auto t0 = std::chrono::steady_clock::now();
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kMetalShaderSrc];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [mp.device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        std::cerr << "ERROR: Metal shader compile failed: " << [[err localizedDescription] UTF8String] << "\n";
        std::exit(1);
    }
    auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            std::cerr << "ERROR: Missing Metal function " << [name UTF8String] << "\n";
            std::exit(1);
        }
        NSError* perr = nil;
        id<MTLComputePipelineState> pso = [mp.device newComputePipelineStateWithFunction:fn error:&perr];
        if (!pso) {
            std::cerr << "ERROR: Pipeline creation failed for " << [name UTF8String] << ": "
                      << [[perr localizedDescription] UTF8String] << "\n";
            std::exit(1);
        }
        return pso;
    };
    mp.pso_route = make_pso(@"htlf_route_kernel");
    mp.pso_tile = make_pso(@"htlf_tile_step_kernel");
    mp.pso_reduce = make_pso(@"htlf_reduce_and_pkt_kernel");
    auto t1 = std::chrono::steady_clock::now();
    mp.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return mp;
}

struct MetalHTLFBuffers {
    HTLFMetalParams p{};
    id<MTLBuffer> unit_buf = nil;
    id<MTLBuffer> W_x = nil;
    id<MTLBuffer> W_c = nil;
    id<MTLBuffer> W_y = nil;
    id<MTLBuffer> aux_buf = nil;
    id<MTLBuffer> meta_buf = nil;
    id<MTLBuffer> links = nil;
    id<MTLBuffer> pkt_buf = nil;
    id<MTLBuffer> int_state_buf = nil;
    id<MTLBuffer> active_weights = nil;
    id<MTLBuffer> const_f_buf = nil;
    id<MTLBuffer> scratch_buf = nil;
    id<MTLBuffer> stream_f_buf = nil;
    id<MTLBuffer> stream_i_buf = nil;

    void upload(id<MTLDevice> dev, const BatchedHTLF& h, const StreamData& st, bool allow_plasticity) {
        const uint64_t bnt = uint64_t(h.B) * uint64_t(h.NT);
        p.B = uint32_t(h.B);
        p.NT = uint32_t(h.NT);
        p.K = uint32_t(h.K);
        p.tick = 0;
        p.allow_plasticity = allow_plasticity ? 1u : 0u;

        // Pack unit_buf
        uint64_t unit_slice = bnt * TILE_W;
        p.off_u_fast = 0;
        p.off_z_re = 1 * unit_slice;
        p.off_z_im = 2 * unit_slice;
        p.off_h_pc = 3 * unit_slice;
        p.off_h_slow = 4 * unit_slice;
        p.off_meta_tag = 5 * unit_slice;
        p.off_elig_prev = 6 * unit_slice;
        unit_buf = [dev newBufferWithLength:(7 * unit_slice * sizeof(float)) options:MTLResourceStorageModeShared];
        {
            float* ptr = static_cast<float*>([unit_buf contents]);
            std::memcpy(ptr + p.off_u_fast, h.u_fast.data(), unit_slice * sizeof(float));
            std::memcpy(ptr + p.off_z_re, h.z_re.data(), unit_slice * sizeof(float));
            std::memcpy(ptr + p.off_z_im, h.z_im.data(), unit_slice * sizeof(float));
            std::memcpy(ptr + p.off_h_pc, h.h_pc.data(), unit_slice * sizeof(float));
            std::memcpy(ptr + p.off_h_slow, h.h_slow.data(), unit_slice * sizeof(float));
            std::memcpy(ptr + p.off_meta_tag, h.meta_tag.data(), unit_slice * sizeof(float));
            std::memcpy(ptr + p.off_elig_prev, h.elig_prev.data(), unit_slice * sizeof(float));
        }

        auto make_buf = [&](const void* data, size_t bytes) -> id<MTLBuffer> {
            return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        };
        W_x = make_buf(h.W_x.data(), h.W_x.size() * sizeof(float));
        W_c = make_buf(h.W_c.data(), h.W_c.size() * sizeof(float));
        W_y = make_buf(h.W_y.data(), h.W_y.size() * sizeof(float));
        links = make_buf(h.links.data(), h.links.size() * sizeof(int32_t));
        active_weights = make_buf(h.active_weights.data(), h.active_weights.size() * sizeof(float));

        // aux_buf
        p.off_alt_y = 0;
        p.off_replay_x = p.off_alt_y + bnt * D_OUT;
        p.off_replay_c = p.off_replay_x + bnt * D_OBS;
        p.off_replay_y = p.off_replay_c + bnt * D_CTX;
        uint64_t aux_tot = p.off_replay_y + bnt * D_OUT;
        aux_buf = [dev newBufferWithLength:(aux_tot * sizeof(float)) options:MTLResourceStorageModeShared];
        {
            float* ptr = static_cast<float*>([aux_buf contents]);
            std::memcpy(ptr + p.off_alt_y, h.alt_y.data(), h.alt_y.size() * sizeof(float));
            std::memcpy(ptr + p.off_replay_x, h.replay_x.data(), h.replay_x.size() * sizeof(float));
            std::memcpy(ptr + p.off_replay_c, h.replay_c.data(), h.replay_c.size() * sizeof(float));
            std::memcpy(ptr + p.off_replay_y, h.replay_y.data(), h.replay_y.size() * sizeof(float));
        }

        // meta_buf
        p.off_proto_x = 0;
        p.off_proto_c = p.off_proto_x + bnt * D_OBS;
        p.off_g_tile = p.off_proto_c + bnt * D_CTX;
        p.off_g_logits = p.off_g_tile + bnt * N_LAWS;
        p.off_hyst_accum = p.off_g_logits + bnt * N_LAWS;
        p.off_link_w = p.off_hyst_accum + bnt * N_LAWS;
        p.off_scalars = p.off_link_w + bnt * MAX_LINKS;
        uint64_t meta_tot = p.off_scalars + bnt * 8;
        meta_buf = [dev newBufferWithLength:(meta_tot * sizeof(float)) options:MTLResourceStorageModeShared];
        {
            float* ptr = static_cast<float*>([meta_buf contents]);
            std::memcpy(ptr + p.off_proto_x, h.proto_x.data(), h.proto_x.size() * sizeof(float));
            std::memcpy(ptr + p.off_proto_c, h.proto_c.data(), h.proto_c.size() * sizeof(float));
            std::memcpy(ptr + p.off_g_tile, h.g_tile.data(), h.g_tile.size() * sizeof(float));
            std::memcpy(ptr + p.off_g_logits, h.g_logits.data(), h.g_logits.size() * sizeof(float));
            std::memcpy(ptr + p.off_hyst_accum, h.hyst_accum.data(), h.hyst_accum.size() * sizeof(float));
            std::memcpy(ptr + p.off_link_w, h.link_w.data(), h.link_w.size() * sizeof(float));
            std::memcpy(ptr + p.off_scalars, h.scalars.data(), h.scalars.size() * sizeof(float));
        }

        // pkt_buf
        p.off_pkt_real = 0;
        p.off_pkt_z_re = p.off_pkt_real + unit_slice;
        p.off_pkt_z_im = p.off_pkt_z_re + unit_slice;
        p.off_pkt_energy = p.off_pkt_z_im + unit_slice;
        uint64_t pkt_tot = p.off_pkt_energy + bnt;
        pkt_buf = [dev newBufferWithLength:(pkt_tot * sizeof(float)) options:MTLResourceStorageModeShared];
        {
            float* ptr = static_cast<float*>([pkt_buf contents]);
            std::memcpy(ptr + p.off_pkt_real, h.pkt_real.data(), h.pkt_real.size() * sizeof(float));
            std::memcpy(ptr + p.off_pkt_z_re, h.pkt_z_re.data(), h.pkt_z_re.size() * sizeof(float));
            std::memcpy(ptr + p.off_pkt_z_im, h.pkt_z_im.data(), h.pkt_z_im.size() * sizeof(float));
            std::memcpy(ptr + p.off_pkt_energy, h.pkt_energy.data(), h.pkt_energy.size() * sizeof(float));
        }

        // int_state_buf
        p.off_dirty_pkt_tiles = 0;
        p.off_dirty_pkt_count = p.off_dirty_pkt_tiles + h.dirty_pkt_tiles.size();
        p.off_lsh_buckets = p.off_dirty_pkt_count + h.dirty_pkt_count.size();
        p.off_lsh_counts = p.off_lsh_buckets + h.lsh_buckets.size();
        p.off_active_tiles = p.off_lsh_counts + h.lsh_counts.size();
        p.off_cold_cursor = p.off_active_tiles + h.active_tiles.size();
        uint64_t int_tot = p.off_cold_cursor + h.cold_cursor.size();
        int_state_buf = [dev newBufferWithLength:(int_tot * sizeof(int32_t)) options:MTLResourceStorageModeShared];
        {
            int32_t* ptr = static_cast<int32_t*>([int_state_buf contents]);
            std::memcpy(ptr + p.off_dirty_pkt_tiles, h.dirty_pkt_tiles.data(), h.dirty_pkt_tiles.size() * sizeof(int32_t));
            std::memcpy(ptr + p.off_dirty_pkt_count, h.dirty_pkt_count.data(), h.dirty_pkt_count.size() * sizeof(int32_t));
            std::memcpy(ptr + p.off_lsh_buckets, h.lsh_buckets.data(), h.lsh_buckets.size() * sizeof(int32_t));
            std::memcpy(ptr + p.off_lsh_counts, h.lsh_counts.data(), h.lsh_counts.size() * sizeof(int32_t));
            std::memcpy(ptr + p.off_active_tiles, h.active_tiles.data(), h.active_tiles.size() * sizeof(int32_t));
            std::memcpy(ptr + p.off_cold_cursor, h.cold_cursor.data(), h.cold_cursor.size() * sizeof(int32_t));
        }

        // const_f_buf
        uint64_t const_tot = h.lsh_planes.size() + h.omega_u.size();
        const_f_buf = [dev newBufferWithLength:(const_tot * sizeof(float)) options:MTLResourceStorageModeShared];
        {
            float* ptr = static_cast<float*>([const_f_buf contents]);
            std::memcpy(ptr, h.lsh_planes.data(), h.lsh_planes.size() * sizeof(float));
            std::memcpy(ptr + h.lsh_planes.size(), h.omega_u.data(), h.omega_u.size() * sizeof(float));
        }

        // scratch_buf
        p.off_tile_y_preds = 0;
        p.off_tile_y_h2s = p.off_tile_y_preds + h.tile_y_preds.size();
        p.off_tile_pc_mses = p.off_tile_y_h2s + h.tile_y_h2s.size();
        p.off_tile_r = p.off_tile_pc_mses + h.tile_pc_mses.size();
        p.off_tile_r_laws = p.off_tile_r + h.tile_r.size();
        p.off_out_y1 = p.off_tile_r_laws + h.tile_r_laws.size();
        p.off_out_y2 = p.off_out_y1 + h.out_y_pred_1.size();
        p.off_out_yh2 = p.off_out_y2 + h.out_y_pred_2.size();
        p.off_out_meta = p.off_out_yh2 + h.out_y_h2.size();
        uint64_t scr_tot = p.off_out_meta + h.out_meta.size();
        scratch_buf = [dev newBufferWithLength:(scr_tot * sizeof(float)) options:MTLResourceStorageModeShared];
        std::memset([scratch_buf contents], 0, scr_tot * sizeof(float));

        // stream_f_buf
        p.off_stream_x = 0;
        p.off_stream_c = p.off_stream_x + st.x_obs.size();
        p.off_stream_y = p.off_stream_c + st.c_obs.size();
        p.off_stream_mag = p.off_stream_y + st.y_obs.size();
        uint64_t sf_tot = p.off_stream_mag + st.consequence_mag.size();
        stream_f_buf = [dev newBufferWithLength:(sf_tot * sizeof(float)) options:MTLResourceStorageModeShared];
        {
            float* ptr = static_cast<float*>([stream_f_buf contents]);
            std::memcpy(ptr + p.off_stream_x, st.x_obs.data(), st.x_obs.size() * sizeof(float));
            std::memcpy(ptr + p.off_stream_c, st.c_obs.data(), st.c_obs.size() * sizeof(float));
            std::memcpy(ptr + p.off_stream_y, st.y_obs.data(), st.y_obs.size() * sizeof(float));
            std::memcpy(ptr + p.off_stream_mag, st.consequence_mag.data(), st.consequence_mag.size() * sizeof(float));
        }

        // stream_i_buf
        p.off_stream_hi = 0;
        p.off_stream_hc = p.off_stream_hi + st.has_input.size();
        uint64_t si_tot = p.off_stream_hc + st.has_consequence.size();
        stream_i_buf = [dev newBufferWithLength:(si_tot * sizeof(int32_t)) options:MTLResourceStorageModeShared];
        {
            int32_t* ptr = static_cast<int32_t*>([stream_i_buf contents]);
            std::memcpy(ptr + p.off_stream_hi, st.has_input.data(), st.has_input.size() * sizeof(int32_t));
            std::memcpy(ptr + p.off_stream_hc, st.has_consequence.data(), st.has_consequence.size() * sizeof(int32_t));
        }
    }

    void download(BatchedHTLF& h) const {
        const uint64_t bnt = uint64_t(h.B) * uint64_t(h.NT);
        uint64_t unit_slice = bnt * TILE_W;
        {
            const float* ptr = static_cast<const float*>([unit_buf contents]);
            std::memcpy(h.u_fast.data(), ptr + p.off_u_fast, unit_slice * sizeof(float));
            std::memcpy(h.z_re.data(), ptr + p.off_z_re, unit_slice * sizeof(float));
            std::memcpy(h.z_im.data(), ptr + p.off_z_im, unit_slice * sizeof(float));
            std::memcpy(h.h_pc.data(), ptr + p.off_h_pc, unit_slice * sizeof(float));
            std::memcpy(h.h_slow.data(), ptr + p.off_h_slow, unit_slice * sizeof(float));
            std::memcpy(h.meta_tag.data(), ptr + p.off_meta_tag, unit_slice * sizeof(float));
            std::memcpy(h.elig_prev.data(), ptr + p.off_elig_prev, unit_slice * sizeof(float));
        }
        std::memcpy(h.W_x.data(), [W_x contents], h.W_x.size() * sizeof(float));
        std::memcpy(h.W_c.data(), [W_c contents], h.W_c.size() * sizeof(float));
        std::memcpy(h.W_y.data(), [W_y contents], h.W_y.size() * sizeof(float));
        {
            const float* ptr = static_cast<const float*>([aux_buf contents]);
            std::memcpy(h.alt_y.data(), ptr + p.off_alt_y, h.alt_y.size() * sizeof(float));
            std::memcpy(h.replay_x.data(), ptr + p.off_replay_x, h.replay_x.size() * sizeof(float));
            std::memcpy(h.replay_c.data(), ptr + p.off_replay_c, h.replay_c.size() * sizeof(float));
            std::memcpy(h.replay_y.data(), ptr + p.off_replay_y, h.replay_y.size() * sizeof(float));
        }
        {
            const float* ptr = static_cast<const float*>([meta_buf contents]);
            std::memcpy(h.proto_x.data(), ptr + p.off_proto_x, h.proto_x.size() * sizeof(float));
            std::memcpy(h.proto_c.data(), ptr + p.off_proto_c, h.proto_c.size() * sizeof(float));
            std::memcpy(h.g_tile.data(), ptr + p.off_g_tile, h.g_tile.size() * sizeof(float));
            std::memcpy(h.g_logits.data(), ptr + p.off_g_logits, h.g_logits.size() * sizeof(float));
            std::memcpy(h.hyst_accum.data(), ptr + p.off_hyst_accum, h.hyst_accum.size() * sizeof(float));
            std::memcpy(h.link_w.data(), ptr + p.off_link_w, h.link_w.size() * sizeof(float));
            std::memcpy(h.scalars.data(), ptr + p.off_scalars, h.scalars.size() * sizeof(float));
        }
        {
            const float* ptr = static_cast<const float*>([pkt_buf contents]);
            std::memcpy(h.pkt_real.data(), ptr + p.off_pkt_real, h.pkt_real.size() * sizeof(float));
            std::memcpy(h.pkt_z_re.data(), ptr + p.off_pkt_z_re, h.pkt_z_re.size() * sizeof(float));
            std::memcpy(h.pkt_z_im.data(), ptr + p.off_pkt_z_im, h.pkt_z_im.size() * sizeof(float));
            std::memcpy(h.pkt_energy.data(), ptr + p.off_pkt_energy, h.pkt_energy.size() * sizeof(float));
        }
        {
            const int32_t* ptr = static_cast<const int32_t*>([int_state_buf contents]);
            std::memcpy(h.dirty_pkt_tiles.data(), ptr + p.off_dirty_pkt_tiles, h.dirty_pkt_tiles.size() * sizeof(int32_t));
            std::memcpy(h.dirty_pkt_count.data(), ptr + p.off_dirty_pkt_count, h.dirty_pkt_count.size() * sizeof(int32_t));
            std::memcpy(h.lsh_buckets.data(), ptr + p.off_lsh_buckets, h.lsh_buckets.size() * sizeof(int32_t));
            std::memcpy(h.lsh_counts.data(), ptr + p.off_lsh_counts, h.lsh_counts.size() * sizeof(int32_t));
            std::memcpy(h.active_tiles.data(), ptr + p.off_active_tiles, h.active_tiles.size() * sizeof(int32_t));
            std::memcpy(h.cold_cursor.data(), ptr + p.off_cold_cursor, h.cold_cursor.size() * sizeof(int32_t));
        }
        std::memcpy(h.active_weights.data(), [active_weights contents], h.active_weights.size() * sizeof(float));
        {
            const float* ptr = static_cast<const float*>([scratch_buf contents]);
            std::memcpy(h.out_y_pred_1.data(), ptr + p.off_out_y1, h.out_y_pred_1.size() * sizeof(float));
            std::memcpy(h.out_y_pred_2.data(), ptr + p.off_out_y2, h.out_y_pred_2.size() * sizeof(float));
            std::memcpy(h.out_y_h2.data(), ptr + p.off_out_yh2, h.out_y_h2.size() * sizeof(float));
            std::memcpy(h.out_meta.data(), ptr + p.off_out_meta, h.out_meta.size() * sizeof(float));
        }
    }

    void encode_tick(id<MTLComputeCommandEncoder> enc, const MetalPipelines& mp, uint32_t tick) {
        // 1. Route kernel
        [enc setComputePipelineState:mp.pso_route];
        [enc setBuffer:meta_buf offset:0 atIndex:0];
        [enc setBuffer:links offset:0 atIndex:1];
        [enc setBuffer:pkt_buf offset:0 atIndex:2];
        [enc setBuffer:int_state_buf offset:0 atIndex:3];
        [enc setBuffer:active_weights offset:0 atIndex:4];
        [enc setBuffer:const_f_buf offset:0 atIndex:5];
        [enc setBuffer:stream_f_buf offset:0 atIndex:6];
        [enc setBuffer:stream_i_buf offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc setBytes:&tick length:sizeof(tick) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(p.B, 1, 1) threadsPerThreadgroup:MTLSizeMake(TILE_W, 1, 1)];

        // 2. Tile step kernel (1 threadgroup per (batch_item, active_tile) pair)
        [enc setComputePipelineState:mp.pso_tile];
        [enc setBuffer:unit_buf offset:0 atIndex:0];
        [enc setBuffer:W_x offset:0 atIndex:1];
        [enc setBuffer:W_c offset:0 atIndex:2];
        [enc setBuffer:W_y offset:0 atIndex:3];
        [enc setBuffer:meta_buf offset:0 atIndex:4];
        [enc setBuffer:pkt_buf offset:0 atIndex:5];
        [enc setBuffer:int_state_buf offset:0 atIndex:6];
        [enc setBuffer:const_f_buf offset:0 atIndex:7];
        [enc setBuffer:scratch_buf offset:0 atIndex:8];
        [enc setBuffer:stream_f_buf offset:0 atIndex:9];
        [enc setBuffer:stream_i_buf offset:0 atIndex:10];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc setBytes:&tick length:sizeof(tick) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(p.B * p.K, 1, 1) threadsPerThreadgroup:MTLSizeMake(TILE_W, 1, 1)];

        // 3. Reduce, plasticity, dirty-pkt clear & emit
        [enc setComputePipelineState:mp.pso_reduce];
        [enc setBuffer:unit_buf offset:0 atIndex:0];
        [enc setBuffer:W_x offset:0 atIndex:1];
        [enc setBuffer:W_c offset:0 atIndex:2];
        [enc setBuffer:W_y offset:0 atIndex:3];
        [enc setBuffer:aux_buf offset:0 atIndex:4];
        [enc setBuffer:meta_buf offset:0 atIndex:5];
        [enc setBuffer:links offset:0 atIndex:6];
        [enc setBuffer:pkt_buf offset:0 atIndex:7];
        [enc setBuffer:int_state_buf offset:0 atIndex:8];
        [enc setBuffer:active_weights offset:0 atIndex:9];
        [enc setBuffer:const_f_buf offset:0 atIndex:10];
        [enc setBuffer:scratch_buf offset:0 atIndex:11];
        [enc setBuffer:stream_f_buf offset:0 atIndex:12];
        [enc setBuffer:stream_i_buf offset:0 atIndex:13];
        [enc setBytes:&p length:sizeof(p) atIndex:14];
        [enc setBytes:&tick length:sizeof(tick) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(p.B, 1, 1) threadsPerThreadgroup:MTLSizeMake(TILE_W, 1, 1)];
    }
};

double run_metal_ticks(MetalHTLFBuffers& bufs, const MetalPipelines& mp, int start_tick, int n_ticks, bool per_tick_sync) {
    if (per_tick_sync) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_ticks; ++i) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [mp.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                bufs.encode_tick(enc, mp, uint32_t(start_tick + i));
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_ticks);
    } else {
        auto t0 = std::chrono::steady_clock::now();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [mp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int i = 0; i < n_ticks; ++i) {
                bufs.encode_tick(enc, mp, uint32_t(start_tick + i));
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_ticks);
    }
}

struct BenchRow {
    int n_tiles;
    int n_units;
    int batch_size;
    size_t total_alloc_bytes;
    size_t sparse_active_bytes;
    size_t dense_active_bytes;
    double cpu_1t_us;
    double cpu_8t_us;
    double cpu_dense_us;
    double gpu_batched_us;
    double gpu_sync_us;
    double gpu_m_tile_updates_per_s;
    double cpu_1t_m_tile_updates_per_s;
    double cpu_8t_m_tile_updates_per_s;
};

struct LocalityRow {
    int n_tiles;
    int n_units;
    size_t per_tile_bytes;
    size_t total_alloc_bytes;
    size_t sparse_active_bytes;
    size_t dense_active_bytes;
    double sparse_us;
    double dense_us;
    double speedup_x;
};

} // namespace

int main(int argc, char** argv) {
    bool do_parity = true;
    bool do_bench = true;
    bool do_locality = true;
    std::string out_json = "/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so19_metal_tmp.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--parity-only") { do_bench = false; do_locality = false; }
        else if (a == "--bench-only") { do_parity = false; }
        else if (a == "--locality-only") { do_parity = false; do_bench = false; do_locality = true; }
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    MetalPipelines mp = init_metal_pipelines();
    std::cout << "Metal Device: " << [[mp.device name] UTF8String]
              << " | runtime compile: " << std::fixed << std::setprecision(2) << mp.compile_ms << " ms\n";

    StreamData stream(230999ULL);

    ParityStats parity_infer{}, parity_plast{};
    if (do_parity) {
        constexpr int P_TILES = 64;
        constexpr int P_BATCH = 16;
        constexpr int P_TICKS = 200;

        for (int plast = 0; plast <= 1; ++plast) {
            BatchedHTLF cpu_f, gpu_f;
            cpu_f.init(P_BATCH, P_TILES, 230501ULL + uint64_t(plast), false);
            gpu_f.init(P_BATCH, P_TILES, 230501ULL + uint64_t(plast), false);

            @autoreleasepool {
                MetalHTLFBuffers bufs;
                bufs.upload(mp.device, gpu_f, stream, plast != 0);
                for (int t = 0; t < P_TICKS; ++t) {
                    cpu_f.step_batch(t, stream, plast != 0, nullptr);
                }
                run_metal_ticks(bufs, mp, 0, P_TICKS, false);
                bufs.download(gpu_f);
            }
            ParityStats ps = compare_htlf_states(cpu_f, gpu_f);
            if (plast == 0) parity_infer = ps;
            else parity_plast = ps;
            std::cout << "[Parity T=" << P_TICKS << ", NT=" << P_TILES << ", B=" << P_BATCH
                      << ", plasticity=" << (plast ? "ON" : "OFF") << "] "
                      << "max_abs_diff=" << std::scientific << std::setprecision(3) << ps.max_abs_diff
                      << " (out=" << ps.max_out_diff
                      << ", state=" << ps.max_state_diff
                      << ", weight=" << ps.max_weight_diff
                      << ", rms=" << ps.rms_diff
                      << ", floats=" << ps.compared_elements
                      << ", int_mismatches=" << ps.int_mismatches
                      << "/" << ps.compared_int_elements << ")\n";
        }
    }

    std::vector<BenchRow> bench_rows_infer, bench_rows_plast;
    if (do_bench) {
        const int tile_scales[] = {16, 64, 256, 1024, 2048};
        const int batch_sizes[] = {1, 16, 64, 256};
        CpuThreadPool pool8(8);
        volatile float sink = 0.0f;

        for (int plast = 0; plast <= 1; ++plast) {
            const bool allow_plast = (plast != 0);
            auto& target_rows = allow_plast ? bench_rows_plast : bench_rows_infer;

            std::cout << "\n=== M5 Pro Scaling Sweep [" << (allow_plast ? "plasticity_on" : "inference_only")
                      << "] (K_ACTIVE=4, TILE_W=32) ===\n";
            std::cout << std::left << std::setw(6) << "NT" << std::setw(5) << "B"
                      << std::right << std::setw(9) << "AllocMB" << std::setw(9) << "ActMB"
                      << std::setw(10) << "CPU1T_us" << std::setw(10) << "CPU8T_us"
                      << std::setw(11) << "Dense_us" << std::setw(10) << "Metal_us"
                      << std::setw(10) << "MtlSync" << std::setw(10) << "GPU_MT/s" << "\n";

            for (int nt : tile_scales) {
                for (int bs : batch_sizes) {
                    const bool fast_rep = (size_t(nt) * size_t(bs) > 4096);
                    const int n_warm = (bs >= 64) ? 20 : 50;
                    const int n_ticks_sp = (bs == 1) ? 400 : (bs <= 16 ? 200 : (bs <= 64 ? 100 : 50));
                    const size_t dense_work = size_t(nt) * size_t(bs);
                    const int n_ticks_dn = (dense_work >= 131072) ? 3 : ((dense_work >= 16384) ? 10 : ((dense_work >= 2048) ? 30 : 120));
                    const int n_warm_dn = std::min(5, n_ticks_dn);

                    size_t total_alloc_bytes = 0;
                    size_t sparse_active_bytes = 0;
                    size_t dense_active_bytes = size_t(bs) * size_t(nt) * (8ULL * TILE_W + size_t(D_OBS + D_CTX + D_OUT) * TILE_W + 16ULL) * sizeof(float);
                    int k_active = 0;

                    // CPU 1T Sparse (scoped so 4.2GB allocation at NT=2048,B=256 is freed before next comparator)
                    double cpu_1t_us = 0.0;
                    {
                        BatchedHTLF f1;
                        f1.init(bs, nt, 230701ULL, fast_rep);
                        total_alloc_bytes = f1.total_alloc_bytes();
                        sparse_active_bytes = f1.active_bytes_per_tick();
                        k_active = f1.K;
                        for (int i = 0; i < n_warm; ++i) f1.step_batch(i, stream, allow_plast, nullptr);
                        auto c1_0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < n_ticks_sp; ++i) {
                            f1.step_batch(n_warm + i, stream, allow_plast, nullptr);
                            sink = sink + f1.out_meta[3];
                        }
                        auto c1_1 = std::chrono::steady_clock::now();
                        cpu_1t_us = std::chrono::duration<double, std::micro>(c1_1 - c1_0).count() / double(n_ticks_sp);
                    }

                    // CPU 8T Sparse
                    double cpu_8t_us = 0.0;
                    {
                        BatchedHTLF f8;
                        f8.init(bs, nt, 230701ULL, fast_rep);
                        for (int i = 0; i < n_warm; ++i) f8.step_batch(i, stream, allow_plast, &pool8);
                        auto c8_0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < n_ticks_sp; ++i) {
                            f8.step_batch(n_warm + i, stream, allow_plast, &pool8);
                            sink = sink + f8.out_meta[3];
                        }
                        auto c8_1 = std::chrono::steady_clock::now();
                        cpu_8t_us = std::chrono::duration<double, std::micro>(c8_1 - c8_0).count() / double(n_ticks_sp);
                    }

                    // CPU Dense Scan (1T, inference-only reference)
                    double cpu_dense_us = 0.0;
                    if (!allow_plast) {
                        BatchedDenseScan ds;
                        ds.init(bs, nt, 230801ULL, fast_rep);
                        dense_active_bytes = ds.active_bytes_per_tick();
                        for (int i = 0; i < n_warm_dn; ++i) ds.step_batch(i, stream);
                        auto d0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < n_ticks_dn; ++i) {
                            ds.step_batch(n_warm_dn + i, stream);
                            sink = sink + ds.out_y[0];
                        }
                        auto d1 = std::chrono::steady_clock::now();
                        cpu_dense_us = std::chrono::duration<double, std::micro>(d1 - d0).count() / double(n_ticks_dn);
                    }

                    // Metal GPU Sparse Tiled
                    double gpu_batched_us = 0.0;
                    double gpu_sync_us = 0.0;
                    @autoreleasepool {
                        MetalHTLFBuffers bufs;
                        {
                            BatchedHTLF fg;
                            fg.init(bs, nt, 230701ULL, fast_rep);
                            bufs.upload(mp.device, fg, stream, allow_plast);
                        }
                        run_metal_ticks(bufs, mp, 0, n_warm, false);
                        int n_gpu_ticks = (bs == 1) ? 400 : 200;
                        gpu_batched_us = run_metal_ticks(bufs, mp, n_warm, n_gpu_ticks, false);
                        int n_sync_ticks = (bs <= 16) ? 100 : 25;
                        gpu_sync_us = run_metal_ticks(bufs, mp, n_warm + n_gpu_ticks, n_sync_ticks, true);
                    }

                    double active_tiles_per_tick = double(bs) * double(k_active);
                    BenchRow r{};
                    r.n_tiles = nt;
                    r.n_units = nt * TILE_W;
                    r.batch_size = bs;
                    r.total_alloc_bytes = total_alloc_bytes;
                    r.sparse_active_bytes = sparse_active_bytes;
                    r.dense_active_bytes = dense_active_bytes;
                    r.cpu_1t_us = cpu_1t_us;
                    r.cpu_8t_us = cpu_8t_us;
                    r.cpu_dense_us = cpu_dense_us;
                    r.gpu_batched_us = gpu_batched_us;
                    r.gpu_sync_us = gpu_sync_us;
                    r.gpu_m_tile_updates_per_s = active_tiles_per_tick / gpu_batched_us;
                    r.cpu_1t_m_tile_updates_per_s = active_tiles_per_tick / cpu_1t_us;
                    r.cpu_8t_m_tile_updates_per_s = active_tiles_per_tick / cpu_8t_us;
                    target_rows.push_back(r);

                    std::cout << std::left << std::setw(6) << nt << std::setw(5) << bs
                              << std::right << std::fixed
                              << std::setw(9) << std::setprecision(2) << (r.total_alloc_bytes / (1024.0 * 1024.0))
                              << std::setw(9) << std::setprecision(3) << (r.sparse_active_bytes / (1024.0 * 1024.0))
                              << std::setw(10) << std::setprecision(2) << cpu_1t_us
                              << std::setw(10) << cpu_8t_us
                              << std::setw(11) << std::setprecision(1) << cpu_dense_us
                              << std::setw(10) << std::setprecision(2) << gpu_batched_us
                              << std::setw(10) << gpu_sync_us
                              << std::setw(10) << std::setprecision(3) << r.gpu_m_tile_updates_per_s << "\n";
                }
            }
        }
        (void)sink;
    }

    std::vector<LocalityRow> loc_rows;
    if (do_locality) {
        const int loc_scales[] = {4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};
        volatile float sink = 0.0f;
        std::cout << "\n=== M5 Pro CPU Cache-Locality Comparison (B=1, K_ACTIVE=4, N=128..65536) ===\n";
        for (int nt : loc_scales) {
            BatchedHTLF sp;
            sp.init(1, nt, 230901ULL + uint64_t(nt), false);
            BatchedDenseScan dn;
            dn.init(1, nt, 230951ULL + uint64_t(nt), false);

            int n_ticks = (nt >= 512) ? 400 : 1500;
            int n_warm = 100;
            for (int i = 0; i < n_warm; ++i) sp.step_batch(i, stream, false, nullptr);
            auto s0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n_ticks; ++i) {
                sp.step_batch(n_warm + i, stream, false, nullptr);
                sink = sink + sp.out_meta[3];
            }
            auto s1 = std::chrono::steady_clock::now();
            double sp_us = std::chrono::duration<double, std::micro>(s1 - s0).count() / double(n_ticks);

            int n_dn = (nt >= 1024) ? 60 : ((nt >= 256) ? 200 : 800);
            int n_dn_w = std::min(30, n_dn);
            for (int i = 0; i < n_dn_w; ++i) dn.step_batch(i, stream);
            auto d0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n_dn; ++i) {
                dn.step_batch(n_dn_w + i, stream);
                sink = sink + dn.out_y[0];
            }
            auto d1 = std::chrono::steady_clock::now();
            double dn_us = std::chrono::duration<double, std::micro>(d1 - d0).count() / double(n_dn);

            LocalityRow lr{};
            lr.n_tiles = nt;
            lr.n_units = nt * TILE_W;
            lr.per_tile_bytes = sp.per_tile_bytes();
            lr.total_alloc_bytes = sp.total_alloc_bytes();
            lr.sparse_active_bytes = sp.active_bytes_per_tick();
            lr.dense_active_bytes = dn.active_bytes_per_tick();
            lr.sparse_us = sp_us;
            lr.dense_us = dn_us;
            lr.speedup_x = dn_us / std::max(1e-6, sp_us);
            loc_rows.push_back(lr);

            std::cout << "NT=" << std::setw(4) << nt << " N=" << std::setw(5) << lr.n_units
                      << " allocKB=" << std::setw(8) << std::fixed << std::setprecision(1) << (lr.total_alloc_bytes / 1024.0)
                      << " spActKB=" << std::setw(6) << (lr.sparse_active_bytes / 1024.0)
                      << " spUs=" << std::setw(7) << std::setprecision(3) << sp_us
                      << " dnUs=" << std::setw(9) << dn_us
                      << " speedup=" << std::setw(7) << std::setprecision(2) << lr.speedup_x << "x\n";
        }
        (void)sink;
    }

    // Write JSON output
    {
        std::ofstream jf(out_json);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n";
        jf << "  \"device\": \"" << [[mp.device name] UTF8String] << "\",\n";
        jf << "  \"runtime_compile_ms\": " << mp.compile_ms << ",\n";
        jf << "  \"parity_inference_only\": {\"max_abs_diff\": " << std::scientific << parity_infer.max_abs_diff
           << ", \"max_out_diff\": " << parity_infer.max_out_diff
           << ", \"max_state_diff\": " << parity_infer.max_state_diff
           << ", \"max_weight_diff\": " << parity_infer.max_weight_diff
           << ", \"rms_diff\": " << parity_infer.rms_diff
           << ", \"compared_elements\": " << parity_infer.compared_elements
           << ", \"int_mismatches\": " << parity_infer.int_mismatches
           << ", \"compared_int_elements\": " << parity_infer.compared_int_elements << "},\n";
        jf << "  \"parity_plasticity_on\": {\"max_abs_diff\": " << parity_plast.max_abs_diff
           << ", \"max_out_diff\": " << parity_plast.max_out_diff
           << ", \"max_state_diff\": " << parity_plast.max_state_diff
           << ", \"max_weight_diff\": " << parity_plast.max_weight_diff
           << ", \"rms_diff\": " << parity_plast.rms_diff
           << ", \"compared_elements\": " << parity_plast.compared_elements
           << ", \"int_mismatches\": " << parity_plast.int_mismatches
           << ", \"compared_int_elements\": " << parity_plast.compared_int_elements << "},\n";
        jf << std::fixed;
        auto write_rows = [&](const char* key, const std::vector<BenchRow>& rows) {
            jf << "  \"" << key << "\": [\n";
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& r = rows[i];
                jf << "    {\"n_tiles\": " << r.n_tiles << ", \"n_units\": " << r.n_units
                   << ", \"batch_size\": " << r.batch_size
                   << ", \"total_alloc_bytes\": " << r.total_alloc_bytes
                   << ", \"sparse_active_bytes\": " << r.sparse_active_bytes
                   << ", \"dense_active_bytes\": " << r.dense_active_bytes
                   << ", \"cpu_1t_us\": " << r.cpu_1t_us
                   << ", \"cpu_8t_us\": " << r.cpu_8t_us
                   << ", \"cpu_dense_us\": " << r.cpu_dense_us
                   << ", \"metal_batched_us\": " << r.gpu_batched_us
                   << ", \"metal_sync_us\": " << r.gpu_sync_us
                   << ", \"metal_m_tile_updates_s\": " << r.gpu_m_tile_updates_per_s
                   << ", \"cpu_1t_m_tile_updates_s\": " << r.cpu_1t_m_tile_updates_per_s
                   << ", \"cpu_8t_m_tile_updates_s\": " << r.cpu_8t_m_tile_updates_per_s
                   << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
            }
            jf << "  ],\n";
        };
        write_rows("scaling_inference_only", bench_rows_infer);
        write_rows("scaling_plasticity_on", bench_rows_plast);
        jf << "  \"cpu_locality\": [\n";
        for (size_t i = 0; i < loc_rows.size(); ++i) {
            const auto& r = loc_rows[i];
            jf << "    {\"n_tiles\": " << r.n_tiles << ", \"n_units\": " << r.n_units
               << ", \"per_tile_bytes\": " << r.per_tile_bytes
               << ", \"total_alloc_bytes\": " << r.total_alloc_bytes
               << ", \"sparse_active_bytes\": " << r.sparse_active_bytes
               << ", \"dense_active_bytes\": " << r.dense_active_bytes
               << ", \"sparse_us\": " << r.sparse_us
               << ", \"dense_us\": " << r.dense_us
               << ", \"speedup_x\": " << r.speedup_x
               << "}" << (i + 1 < loc_rows.size() ? "," : "") << "\n";
        }
        jf << "  ]\n";
        jf << "}\n";
    }
    return 0;
}
