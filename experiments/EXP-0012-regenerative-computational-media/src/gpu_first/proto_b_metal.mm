// ============================================================================
// SO-19 GPU-First Prototype — Design B (Apple Metal / MSL 3.0):
// Spatially Tiled Asynchronous Morphogenetic Field
// ============================================================================
// Compile:
//   clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation \
//           -Iexperiments/EXP-0012-regenerative-computational-media/src/gpu_first \
//           experiments/EXP-0012-regenerative-computational-media/src/gpu_first/proto_b_metal.mm \
//           -o proto_b_metal
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common_fixture.hpp"

using namespace so19::gpu_first;

static_assert(sizeof(_Float16) == 2, "_Float16 must be 16-bit IEEE half");
static_assert(sizeof(CausalActRecord) == 144, "CausalActRecord layout mismatch");
static_assert(sizeof(FrontierRecord) == 176, "FrontierRecord layout mismatch");
static_assert(sizeof(RegionParams) == 64, "RegionParams layout mismatch");

enum StatIdx : uint32_t {
    STAT_TRANSITIONS        = 0,
    STAT_ACTIVATIONS        = 1,
    STAT_GEOM_PREDICT       = 2,
    STAT_SOFT_RESOLVE       = 3,
    STAT_HIST_ATTN          = 4,
    STAT_PLASTICITY         = 5,
    STAT_WEAK_FORKS         = 6,
    STAT_CONVERGENCES       = 7,
    STAT_UNMATCHED_GAPS     = 8,
    STAT_STRUCT_COMMITS     = 9,
    STAT_CROSS_SHARD_MSGS   = 10,
    STAT_DEFERRED_REJECTED  = 11,
    STAT_COUNT              = 12
};

struct TileParams {
    uint32_t num_nodes;
    uint32_t num_tiles;
    uint32_t num_frontiers;
    uint32_t weak_pool_size;
    uint32_t max_act_log;
    uint32_t mailbox_cap;
    uint32_t steps_per_quantum;
    uint32_t target_transitions; // 0 = free-run silence
    uint32_t free_run_silence;
    uint32_t _pad[3];
};

static const char* kMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint GF_DIM          = 16u;
constant uint GF_D_OUT        = 4u;
constant uint GF_D_MOD        = 6u;
constant uint GF_K_EDGES      = 8u;
constant uint GF_HIST_SLOTS   = 4u;
constant uint GF_NUM_LAWS     = 4u;
constant uint GF_NUM_REGIONS  = 8u;
constant uint GF_TILE_NODES   = 256u;
constant uint TILE_LOCAL_CAP  = 512u;

constant uint LAW_FAST_PRED    = 0u;
constant uint LAW_HIST_ASSOC   = 1u;
constant uint LAW_EXPLORE_FORK = 2u;
constant uint LAW_CONSOLIDATE  = 3u;

constant uint STAT_TRANSITIONS       = 0u;
constant uint STAT_ACTIVATIONS       = 1u;
constant uint STAT_GEOM_PREDICT      = 2u;
constant uint STAT_SOFT_RESOLVE      = 3u;
constant uint STAT_HIST_ATTN         = 4u;
constant uint STAT_PLASTICITY        = 5u;
constant uint STAT_WEAK_FORKS        = 6u;
constant uint STAT_CONVERGENCES      = 7u;
constant uint STAT_UNMATCHED_GAPS    = 8u;
constant uint STAT_STRUCT_COMMITS    = 9u;
constant uint STAT_CROSS_SHARD_MSGS  = 10u;
constant uint STAT_DEFERRED_REJECTED = 11u;
constant uint STAT_COUNT             = 12u;

struct CausalActRecord {
    uint  act_id;
    uint  parent_act_id;
    uint  orig_node_id;
    uint  traj_id;
    uint  logical_time;
    uint  flags;
    float credit_weight;
    float energy_snap;
    float z_act[16];
    float y_pred[4];
    float m_snap[6];
    uint  _pad[2];
};

struct FrontierRecord {
    uint  traj_id;
    uint  head_act_id;
    uint  cur_node_id;
    uint  logical_time;
    uint  law_class;
    uint  status;
    uint  branch_budget;
    uint  steps_done;
    float energy;
    float uncertainty;
    float cadence_dt;
    float salience;
    float z_ctx[16];
    float h_carry[16];
};

struct RegionParams {
    float mod_vec[6];
    float law_weights[4];
    float unmatched_thresh_sq;
    float plasticity_lr;
    uint  law_version;
    uint  freeze_mask;
    uint  _pad[2];
};

struct TileParams {
    uint num_nodes;
    uint num_tiles;
    uint num_frontiers;
    uint weak_pool_size;
    uint max_act_log;
    uint mailbox_cap;
    uint steps_per_quantum;
    uint target_transitions;
    uint free_run_silence;
    uint _pad[3];
};

inline uint fast_hash32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline bool push_global_mailbox(
    device uint*        mb_data,
    device atomic_uint* mb_count,
    uint                tile_id,
    uint                mailbox_cap,
    uint                fid)
{
    uint pos = atomic_fetch_add_explicit(&mb_count[tile_id], 1u, memory_order_relaxed);
    if (pos < mailbox_cap) {
        mb_data[tile_id * mailbox_cap + pos] = fid;
        return true;
    }
    return false;
}

kernel void tile_wave_kernel(
    constant TileParams&    P               [[buffer(0)]],
    constant uint&          cur_buf         [[buffer(1)]],
    device half*            node_z          [[buffer(2)]],
    device uint*            node_edge_dst   [[buffer(3)]],
    device float*           node_edge_w     [[buffer(4)]],
    device float*           node_edge_dz    [[buffer(5)]],
    device uint*            node_hist_act   [[buffer(6)]],
    device const uint*      node_law        [[buffer(7)]],
    device const uint*      node_region     [[buffer(8)]],
    device float*           node_elig       [[buffer(9)]],
    device float*           node_fatigue    [[buffer(10)]],
    device const RegionParams* regions      [[buffer(11)]],
    device FrontierRecord*  frontiers       [[buffer(12)]],
    device atomic_uint*     frontier_state  [[buffer(13)]],
    device CausalActRecord* act_log         [[buffer(14)]],
    device uint*            mb_data_0       [[buffer(15)]],
    device uint*            mb_data_1       [[buffer(16)]],
    device atomic_uint*     mb_count_0      [[buffer(17)]],
    device atomic_uint*     mb_count_1      [[buffer(18)]],
    device atomic_uint*     act_cursor      [[buffer(19)]],
    device atomic_uint*     weak_cursor     [[buffer(20)]],
    device atomic_uint*     stats           [[buffer(21)]],
    uint                    tile_id         [[threadgroup_position_in_grid]],
    uint                    tid             [[thread_position_in_threadgroup]],
    uint                    bdim            [[threads_per_threadgroup]])
{
    if (tile_id >= P.num_tiles) return;

    device uint*        cur_mb_data  = (cur_buf == 0u) ? mb_data_0  : mb_data_1;
    device uint*        nxt_mb_data  = (cur_buf == 0u) ? mb_data_1  : mb_data_0;
    device atomic_uint* cur_mb_count = (cur_buf == 0u) ? mb_count_0 : mb_count_1;
    device atomic_uint* nxt_mb_count = (cur_buf == 0u) ? mb_count_1 : mb_count_0;

    // ------------------------------------------------------------------------
    // Tile-resident Threadgroup Memory (~15 KB total):
    //   - 256 * 16 * half = 8 KB node geometry
    //   - eligibility, fatigue, law, region, dirty bitmask
    //   - double-buffered local active frontier list
    // ------------------------------------------------------------------------
    threadgroup half        s_node_z[GF_TILE_NODES][GF_DIM];
    threadgroup float       s_node_elig[GF_TILE_NODES];
    threadgroup float       s_node_fatigue[GF_TILE_NODES];
    threadgroup uchar       s_node_law[GF_TILE_NODES];
    threadgroup uchar       s_node_region[GF_TILE_NODES];
    threadgroup atomic_uint s_node_dirty[GF_TILE_NODES / 32u];

    threadgroup uint        s_active[2][TILE_LOCAL_CAP];
    threadgroup atomic_uint s_active_cnt[2];
    threadgroup uint        s_in_count;
    threadgroup uint        s_stop_flag;
    threadgroup atomic_uint s_step_trans;
    threadgroup atomic_uint s_stats[STAT_COUNT];

    if (tid == 0u) {
        uint cnt = atomic_load_explicit(&cur_mb_count[tile_id], memory_order_relaxed);
        s_in_count = min(cnt, P.mailbox_cap);
        s_stop_flag = 0u;
        if (P.target_transitions > 0u) {
            uint done = atomic_load_explicit(&stats[STAT_TRANSITIONS], memory_order_relaxed);
            if (done >= P.target_transitions) {
                s_stop_flag = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_in_count == 0u || s_stop_flag != 0u) {
        if (tid == 0u && s_stop_flag != 0u) {
            atomic_store_explicit(&cur_mb_count[tile_id], 0u, memory_order_relaxed);
        }
        return;
    }

    const uint tile_base = tile_id * GF_TILE_NODES;
    const uint tile_len  = min(GF_TILE_NODES, P.num_nodes - tile_base);

    // Cooperative load of tile geometry (8 KB) and metadata into SRAM
    for (uint lu = tid; lu < tile_len; lu += bdim) {
        uint gnode = tile_base + lu;
        device const half* src_z = node_z + ulong(gnode) * GF_DIM;
        for (uint d = 0u; d < GF_DIM; ++d) {
            s_node_z[lu][d] = src_z[d];
        }
        s_node_elig[lu]    = node_elig[gnode];
        s_node_fatigue[lu] = node_fatigue[gnode];
        s_node_law[lu]     = uchar(node_law[gnode] & 3u);
        s_node_region[lu]  = uchar(node_region[gnode] % GF_NUM_REGIONS);
    }
    if (tid < (GF_TILE_NODES / 32u)) {
        atomic_store_explicit(&s_node_dirty[tid], 0u, memory_order_relaxed);
    }
    if (tid < STAT_COUNT) {
        atomic_store_explicit(&s_stats[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint Q = P.steps_per_quantum;
    const uint in_count = s_in_count;

    // Process tile inbox in SRAM-sized batches
    for (uint batch_start = 0u; batch_start < in_count; batch_start += TILE_LOCAL_CAP) {
        uint batch_len = min(TILE_LOCAL_CAP, in_count - batch_start);
        for (uint i = tid; i < batch_len; i += bdim) {
            s_active[0][i] = cur_mb_data[tile_id * P.mailbox_cap + batch_start + i];
        }
        if (tid == 0u) {
            atomic_store_explicit(&s_active_cnt[0], batch_len, memory_order_relaxed);
            atomic_store_explicit(&s_active_cnt[1], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Execute Q asynchronous local microsteps inside SRAM
        for (uint step = 0u; step < Q; ++step) {
            const uint cur_s = step & 1u;
            const uint nxt_s = 1u - cur_s;
            const uint n_act = min(atomic_load_explicit(&s_active_cnt[cur_s], memory_order_relaxed), TILE_LOCAL_CAP);
            if (n_act == 0u || s_stop_flag != 0u) break;

            if (tid == 0u) {
                atomic_store_explicit(&s_active_cnt[nxt_s], 0u, memory_order_relaxed);
                atomic_store_explicit(&s_step_trans, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < n_act; idx += bdim) {
                const uint fid = s_active[cur_s][idx];
                FrontierRecord fr = frontiers[fid];
                if (fr.status == 0u) continue;

                const uint u = fr.cur_node_id;
                const uint lu = (u >= tile_base && u < tile_base + tile_len) ? (u - tile_base) : 0u;
                const uint region = uint(s_node_region[lu]);
                const RegionParams rp = regions[region];
                const uint law = fr.law_class & 3u;

                float z_u[GF_DIM];
                for (uint d = 0u; d < GF_DIM; ++d) {
                    z_u[d] = float(s_node_z[lu][d]);
                }

                // ------------------------------------------------------------
                // 1. Contextual geometry prediction z_next
                // ------------------------------------------------------------
                const float gain    = rp.mod_vec[0];
                const float inhibit = rp.mod_vec[1];
                const float tempo   = rp.mod_vec[2];
                const float lr_s    = rp.mod_vec[3];
                const float fork_b  = rp.mod_vec[4];
                const float nov_b   = rp.mod_vec[5];

                float z_next[GF_DIM];
                float norm2 = 0.0f;
                const uint rng_base = fast_hash32(fr.traj_id ^ (fr.logical_time * 2654435761u) ^ u);

                for (uint d = 0u; d < GF_DIM; ++d) {
                    float c = fr.z_ctx[d];
                    float h = fr.h_carry[d];
                    float zu = z_u[d];
                    float v = 0.0f;
                    if (law == LAW_FAST_PRED) {
                        v = (0.55f * c + 0.35f * zu + 0.10f * h) * gain - 0.08f * inhibit * h;
                    } else if (law == LAW_HIST_ASSOC) {
                        v = (0.35f * c + 0.25f * zu + 0.40f * h) * gain;
                    } else if (law == LAW_EXPLORE_FORK) {
                        float rot = fr.z_ctx[(d + 5u) & 15u] - fr.h_carry[(d + 11u) & 15u];
                        float jitter = (float(fast_hash32(rng_base + d) & 1023u) * (1.0f / 512.0f) - 1.0f);
                        v = 0.45f * c + 0.25f * zu + 0.20f * nov_b * rot + 0.12f * fr.uncertainty * jitter;
                    } else {
                        v = (0.25f * c + 0.50f * zu + 0.25f * h) * (1.0f - 0.15f * inhibit);
                    }
                    v *= (0.75f + 0.25f * tempo);
                    z_next[d] = v;
                    norm2 += v * v;
                }
                float inv_n = rsqrt(norm2 + 1e-6f);
                for (uint d = 0u; d < GF_DIM; ++d) {
                    z_next[d] *= inv_n;
                }
                atomic_fetch_add_explicit(&s_stats[STAT_GEOM_PREDICT], 1u, memory_order_relaxed);

                // ------------------------------------------------------------
                // 2. In-SRAM local associative multi-probe resolution
                // ------------------------------------------------------------
                uint  best_node    = u;
                float best_score   = -1e30f;
                float best_dist2   = 1e30f;
                uint  second_node  = u;
                float second_score = -1e30f;

                uint  weak_edge_idx = 0u;
                float weak_edge_w   = 1e30f;

                const ulong edge_base = ulong(u) * GF_K_EDGES;
                for (uint e = 0u; e < GF_K_EDGES; ++e) {
                    uint dst = node_edge_dst[edge_base + e];
                    float w = node_edge_w[edge_base + e];
                    if (w < weak_edge_w) {
                        weak_edge_w = w;
                        weak_edge_idx = e;
                    }
                    const bool in_tile = (dst >= tile_base && dst < tile_base + tile_len);
                    const uint d_lu = in_tile ? (dst - tile_base) : 0u;
                    device const float* dz_ptr = node_edge_dz + (edge_base + e) * GF_DIM;

                    float dist2 = 0.0f;
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        float zd = in_tile ? float(s_node_z[d_lu][d])
                                           : float(node_z[ulong(dst) * GF_DIM + d]);
                        float pred_d = z_u[d] + dz_ptr[d];
                        float diff = z_next[d] - (0.65f * zd + 0.35f * pred_d);
                        dist2 += diff * diff;
                    }
                    float fat = in_tile ? s_node_fatigue[d_lu] : node_fatigue[dst];
                    float score = w - 0.55f * dist2 - 0.25f * fat;
                    if (score > best_score) {
                        second_score = best_score;
                        second_node  = best_node;
                        best_score   = score;
                        best_node    = dst;
                        best_dist2   = dist2;
                    } else if (score > second_score && dst != best_node) {
                        second_score = score;
                        second_node  = dst;
                    }
                }

                // In-SRAM nearby-node multi-probe (8 local nodes, 0 global reads!)
                uint  near_node_0 = tile_base + ((lu + 1u) % tile_len);
                uint  near_node_1 = tile_base + ((lu + 7u) % tile_len);
                float near_d0 = 1e30f;
                float near_d1 = 1e30f;

                const uint stride = 1u + (rng_base & 15u);
                for (uint p = 0u; p < 8u; ++p) {
                    uint p_lu = (lu + 1u + p * stride) % tile_len;
                    if (p_lu == lu) continue;
                    float dist2 = 0.0f;
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        float diff = z_next[d] - float(s_node_z[p_lu][d]);
                        dist2 += diff * diff;
                    }
                    uint cand_node = tile_base + p_lu;
                    if (dist2 < near_d0) {
                        near_d1 = near_d0; near_node_1 = near_node_0;
                        near_d0 = dist2;   near_node_0 = cand_node;
                    } else if (dist2 < near_d1) {
                        near_d1 = dist2;   near_node_1 = cand_node;
                    }
                    float score = 0.72f - 0.55f * dist2 - 0.25f * s_node_fatigue[p_lu];
                    if (score > best_score) {
                        second_score = best_score;
                        second_node  = best_node;
                        best_score   = score;
                        best_node    = cand_node;
                        best_dist2   = dist2;
                    } else if (score > second_score && cand_node != best_node) {
                        second_score = score;
                        second_node  = cand_node;
                    }
                }
                atomic_fetch_add_explicit(&s_stats[STAT_SOFT_RESOLVE], 1u, memory_order_relaxed);

                // Unmatched gap detection -> local structural commit / sprout
                uint act_flags = (P.free_run_silence == 0u) ? 1u : 0u;
                if (best_dist2 > rp.unmatched_thresh_sq) {
                    act_flags |= (1u << 1);
                    atomic_fetch_add_explicit(&s_stats[STAT_UNMATCHED_GAPS], 1u, memory_order_relaxed);

                    uint sprout_dst = (near_node_0 != u) ? near_node_0 : best_node;
                    node_edge_dst[edge_base + weak_edge_idx] = sprout_dst;
                    node_edge_w[edge_base + weak_edge_idx]   = 0.55f;
                    device float* dz_ptr = node_edge_dz + (edge_base + weak_edge_idx) * GF_DIM;
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        dz_ptr[d] = (z_next[d] - z_u[d]) * 0.85f;
                    }
                    best_node = sprout_dst;
                    atomic_fetch_add_explicit(&s_stats[STAT_STRUCT_COMMITS], 1u, memory_order_relaxed);
                }

                // ------------------------------------------------------------
                // 3. Historical associative attention (4 exact + 2 nearby)
                // ------------------------------------------------------------
                uint hist_slots[6];
                for (uint h = 0u; h < GF_HIST_SLOTS; ++h) {
                    hist_slots[h] = node_hist_act[ulong(u) * GF_HIST_SLOTS + h];
                }
                hist_slots[4] = node_hist_act[ulong(near_node_0) * GF_HIST_SLOTS + 0u];
                hist_slots[5] = node_hist_act[ulong(near_node_1) * GF_HIST_SLOTS + 0u];

                float y_pred[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float z_hist[GF_DIM];
                for (uint d = 0u; d < GF_DIM; ++d) z_hist[d] = 0.0f;

                float w_sum = 1e-5f;
                bool converged = false;

                for (uint k = 0u; k < 6u; ++k) {
                    uint slot = hist_slots[k] % P.max_act_log;
                    CausalActRecord rec = act_log[slot];
                    float sim = 0.0f;
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        sim += z_next[d] * rec.z_act[d];
                    }
                    bool shared_anc = (rec.traj_id == fr.traj_id) ||
                                      (rec.act_id == fr.head_act_id) ||
                                      (rec.parent_act_id == fr.head_act_id);
                    if (!shared_anc && rec.orig_node_id == u && sim > 0.965f) {
                        converged = true;
                    }
                    float logit = clamp(sim * 2.5f + (shared_anc ? 0.35f : 0.0f) + (k < 4u ? 0.15f : 0.0f), -8.0f, 8.0f);
                    float aw = exp(logit) * max(0.1f, rec.credit_weight);
                    w_sum += aw;
                    for (uint o = 0u; o < GF_D_OUT; ++o) {
                        y_pred[o] += aw * rec.y_pred[o];
                    }
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        z_hist[d] += aw * rec.z_act[d];
                    }
                }
                float inv_w = 1.0f / w_sum;
                for (uint o = 0u; o < GF_D_OUT; ++o) {
                    float geom_y = z_next[o] * 0.7f + z_next[o + 4u] * 0.3f;
                    y_pred[o] = tanh(0.75f * (y_pred[o] * inv_w) + 0.25f * geom_y);
                }
                for (uint d = 0u; d < GF_DIM; ++d) {
                    z_hist[d] *= inv_w;
                }
                if (converged) {
                    act_flags |= (1u << 3);
                    atomic_fetch_add_explicit(&s_stats[STAT_CONVERGENCES], 1u, memory_order_relaxed);
                }
                atomic_fetch_add_explicit(&s_stats[STAT_HIST_ATTN], 1u, memory_order_relaxed);

                // ------------------------------------------------------------
                // 4. Lock-free append-only causal activation publication
                // ------------------------------------------------------------
                uint act_idx = atomic_fetch_add_explicit(act_cursor, 1u, memory_order_relaxed);
                uint act_slot = act_idx % P.max_act_log;
                uint new_act_id = act_idx + 1u;

                CausalActRecord out_rec;
                out_rec.act_id        = new_act_id;
                out_rec.parent_act_id = fr.head_act_id;
                out_rec.orig_node_id  = u;
                out_rec.traj_id       = fr.traj_id;
                out_rec.logical_time  = fr.logical_time + 1u;
                out_rec.flags         = act_flags | ((fr.status == 2u) ? (1u << 2) : 0u);
                out_rec.credit_weight = clamp(0.5f + 0.5f * fr.salience, 0.1f, 1.5f);
                out_rec.energy_snap   = fr.energy;
                for (uint d = 0u; d < GF_DIM; ++d) out_rec.z_act[d] = z_next[d];
                for (uint o = 0u; o < GF_D_OUT; ++o) out_rec.y_pred[o] = y_pred[o];
                for (uint m = 0u; m < GF_D_MOD; ++m) out_rec.m_snap[m] = rp.mod_vec[m];
                out_rec._pad[0] = 0u;
                out_rec._pad[1] = 0u;

                act_log[act_slot] = out_rec;
                node_hist_act[ulong(u) * GF_HIST_SLOTS + (new_act_id & (GF_HIST_SLOTS - 1u))] = act_slot;
                atomic_fetch_add_explicit(&s_stats[STAT_ACTIVATIONS], 1u, memory_order_relaxed);

                // ------------------------------------------------------------
                // 5. In-SRAM local modulation & plasticity update
                // ------------------------------------------------------------
                float eff_lr = rp.plasticity_lr * lr_s * (law == LAW_CONSOLIDATE ? 1.8f : 1.0f);
                if ((rp.freeze_mask & 1u) == 0u && eff_lr > 0.0f) {
                    float n2 = 0.0f;
                    float z_upd[GF_DIM];
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        float v = z_u[d] + eff_lr * (z_next[d] - z_u[d]);
                        z_upd[d] = v;
                        n2 += v * v;
                    }
                    float inv_u = rsqrt(n2 + 1e-6f);
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        s_node_z[lu][d] = half(z_upd[d] * inv_u);
                    }
                    s_node_elig[lu]    = min(1.0f, s_node_elig[lu] * 0.92f + 0.08f * fr.salience);
                    s_node_fatigue[lu] = min(0.95f, s_node_fatigue[lu] * 0.90f + 0.06f);
                    atomic_fetch_or_explicit(&s_node_dirty[lu >> 5u], 1u << (lu & 31u), memory_order_relaxed);
                }
                atomic_fetch_add_explicit(&s_stats[STAT_PLASTICITY], 1u, memory_order_relaxed);

                // Update frontier state
                float hist_blend = (law == LAW_HIST_ASSOC) ? 0.35f : 0.15f;
                float c_norm2 = 0.0f;
                for (uint d = 0u; d < GF_DIM; ++d) {
                    float nc = (1.0f - hist_blend) * z_next[d] + hist_blend * z_hist[d];
                    fr.z_ctx[d] = nc;
                    fr.h_carry[d] = 0.72f * fr.h_carry[d] + 0.28f * nc;
                    c_norm2 += nc * nc;
                }
                float inv_c = rsqrt(c_norm2 + 1e-6f);
                for (uint d = 0u; d < GF_DIM; ++d) fr.z_ctx[d] *= inv_c;

                float target_e = 0.80f + 0.10f * (converged ? 1.0f : 0.0f);
                fr.energy = clamp(fr.energy * 0.94f + target_e * 0.06f, 0.15f, 1.0f);
                fr.uncertainty = clamp(0.85f * fr.uncertainty + 0.15f * min(1.0f, best_dist2), 0.05f, 1.0f);
                fr.salience = clamp(0.80f * fr.salience + 0.20f * (converged ? 0.95f : 0.5f), 0.1f, 1.0f);
                fr.head_act_id = new_act_id;
                fr.cur_node_id = best_node;
                fr.logical_time += 1u;
                fr.steps_done += 1u;
                if ((fr.steps_done & 31u) == 0u && fr.status == 1u && fr.branch_budget < 2u) {
                    fr.branch_budget += 1u;
                }
                if (best_node >= tile_base && best_node < tile_base + tile_len) {
                    if ((fr.steps_done & 7u) == 0u) {
                        fr.law_class = uint(s_node_law[best_node - tile_base]);
                    }
                }

                // ------------------------------------------------------------
                // 6. Next frontier routing & bounded weak-fork spawning
                // ------------------------------------------------------------
                bool retire_weak = (fr.status == 2u && (fr.steps_done >= 6u || converged));
                if (retire_weak) {
                    fr.status = 0u;
                    frontiers[fid] = fr;
                    atomic_store_explicit(&frontier_state[fid], 0u, memory_order_relaxed);
                } else {
                    if (fr.status == 1u && fr.branch_budget > 0u &&
                        second_node != best_node && P.weak_pool_size > 0u &&
                        (law == LAW_EXPLORE_FORK || fr.uncertainty > 0.50f) &&
                        fork_b > 0.10f)
                    {
                        uint w_off = atomic_fetch_add_explicit(weak_cursor, 1u, memory_order_relaxed) % P.weak_pool_size;
                        uint w_fid = P.num_frontiers + w_off;
                        uint expected = 0u;
                        if (atomic_compare_exchange_weak_explicit(&frontier_state[w_fid], &expected, 2u,
                                                                  memory_order_relaxed, memory_order_relaxed))
                        {
                            FrontierRecord wfr = fr;
                            wfr.traj_id       = (fr.traj_id ^ (new_act_id * 1664525u)) | 1u;
                            wfr.cur_node_id   = second_node;
                            wfr.status        = 2u;
                            wfr.branch_budget = 0u;
                            wfr.steps_done    = 0u;
                            wfr.energy        = fr.energy * 0.75f;
                            frontiers[w_fid]  = wfr;
                            fr.branch_budget -= 1u;
                            atomic_fetch_add_explicit(&s_stats[STAT_WEAK_FORKS], 1u, memory_order_relaxed);

                            uint w_tile = second_node / GF_TILE_NODES;
                            if (w_tile == tile_id && (step + 1u) < Q) {
                                uint pos = atomic_fetch_add_explicit(&s_active_cnt[nxt_s], 1u, memory_order_relaxed);
                                if (pos < TILE_LOCAL_CAP) {
                                    s_active[nxt_s][pos] = w_fid;
                                } else if (!push_global_mailbox(nxt_mb_data, nxt_mb_count, tile_id, P.mailbox_cap, w_fid)) {
                                    atomic_fetch_add_explicit(&s_stats[STAT_DEFERRED_REJECTED], 1u, memory_order_relaxed);
                                    frontiers[w_fid].status = 0u;
                                    atomic_store_explicit(&frontier_state[w_fid], 0u, memory_order_relaxed);
                                }
                            } else {
                                if (w_tile != tile_id) {
                                    atomic_fetch_add_explicit(&s_stats[STAT_CROSS_SHARD_MSGS], 1u, memory_order_relaxed);
                                }
                                if (!push_global_mailbox(nxt_mb_data, nxt_mb_count, w_tile, P.mailbox_cap, w_fid)) {
                                    atomic_fetch_add_explicit(&s_stats[STAT_DEFERRED_REJECTED], 1u, memory_order_relaxed);
                                    frontiers[w_fid].status = 0u;
                                    atomic_store_explicit(&frontier_state[w_fid], 0u, memory_order_relaxed);
                                }
                            }
                        }
                    }

                    frontiers[fid] = fr;

                    const uint dst_tile = best_node / GF_TILE_NODES;
                    if (dst_tile == tile_id && (step + 1u) < Q) {
                        uint pos = atomic_fetch_add_explicit(&s_active_cnt[nxt_s], 1u, memory_order_relaxed);
                        if (pos < TILE_LOCAL_CAP) {
                            s_active[nxt_s][pos] = fid;
                        } else if (!push_global_mailbox(nxt_mb_data, nxt_mb_count, tile_id, P.mailbox_cap, fid)) {
                            atomic_fetch_add_explicit(&s_stats[STAT_DEFERRED_REJECTED], 1u, memory_order_relaxed);
                        }
                    } else {
                        if (dst_tile != tile_id) {
                            atomic_fetch_add_explicit(&s_stats[STAT_CROSS_SHARD_MSGS], 1u, memory_order_relaxed);
                        }
                        if (!push_global_mailbox(nxt_mb_data, nxt_mb_count, dst_tile, P.mailbox_cap, fid)) {
                            atomic_fetch_add_explicit(&s_stats[STAT_DEFERRED_REJECTED], 1u, memory_order_relaxed);
                            if (dst_tile != tile_id) {
                                frontiers[fid].cur_node_id = u;
                                push_global_mailbox(nxt_mb_data, nxt_mb_count, tile_id, P.mailbox_cap, fid);
                            }
                        }
                    }
                }

                atomic_fetch_add_explicit(&s_step_trans, 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint st = atomic_load_explicit(&s_step_trans, memory_order_relaxed);
                if (st > 0u) {
                    uint prev = atomic_fetch_add_explicit(&stats[STAT_TRANSITIONS], st, memory_order_relaxed);
                    if (P.target_transitions > 0u && (prev + st) >= P.target_transitions) {
                        s_stop_flag = 1u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Cooperative writeback of dirty tile geometry & metadata
    for (uint lu = tid; lu < tile_len; lu += bdim) {
        uint word = atomic_load_explicit(&s_node_dirty[lu >> 5u], memory_order_relaxed);
        if ((word & (1u << (lu & 31u))) != 0u) {
            uint gnode = tile_base + lu;
            device half* dst_z = node_z + ulong(gnode) * GF_DIM;
            for (uint d = 0u; d < GF_DIM; ++d) {
                dst_z[d] = s_node_z[lu][d];
            }
            node_elig[gnode]    = s_node_elig[lu];
            node_fatigue[gnode] = s_node_fatigue[lu];
        }
    }

    // Flush tile-local telemetry & reset consumed mailbox
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 1u && tid < STAT_COUNT) {
        uint val = atomic_load_explicit(&s_stats[tid], memory_order_relaxed);
        if (val > 0u) {
            atomic_fetch_add_explicit(&stats[tid], val, memory_order_relaxed);
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&cur_mb_count[tile_id], 0u, memory_order_relaxed);
    }
}
)MSL";

static void parse_cli(int argc, char** argv, FixtureConfig& cfg, int& device_id) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_u32 = [&]() -> uint32_t {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        };
        if (a == "--nodes")            cfg.num_nodes = next_u32();
        else if (a == "--frontiers")   cfg.num_frontiers = next_u32();
        else if (a == "--transitions") cfg.target_transitions = next_u32();
        else if (a == "--quantum")     cfg.steps_per_quantum = next_u32();
        else if (a == "--mapping")     cfg.mapping_mode = (int)next_u32();
        else if (a == "--device")      device_id = (int)next_u32();
        else if (a == "--free-run-ms") {
            uint32_t ms = next_u32();
            if (ms > 0u) {
                cfg.free_run_silence = true;
                cfg.free_run_ms = ms;
            } else {
                cfg.free_run_silence = false;
                cfg.free_run_ms = 0u;
            }
        }
    }
    if (cfg.steps_per_quantum == 0u) cfg.steps_per_quantum = 1u;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        FixtureConfig cfg;
        int device_id = 0;
        parse_cli(argc, argv, cfg, device_id);

        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        id<MTLDevice> device = nil;
        if (devices && devices.count > 0) {
            NSUInteger idx = (device_id >= 0 && (NSUInteger)device_id < devices.count) ? (NSUInteger)device_id : 0;
            device = devices[idx];
        } else {
            device = MTLCreateSystemDefaultDevice();
        }
        if (!device) {
            std::fprintf(stderr, "No Metal device found.\n");
            return 1;
        }

        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        NSString* src = [NSString stringWithUTF8String:kMetalShaderSource];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"tile_wave_kernel"];
        if (!fn) {
            std::fprintf(stderr, "Failed to find tile_wave_kernel\n");
            return 1;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::fprintf(stderr, "Pipeline error: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];

        CommonFixture fx = build_common_fixture(cfg);
        const uint32_t N = cfg.num_nodes;
        const uint32_t F = cfg.num_frontiers;
        const uint32_t num_tiles = fx.num_tiles;
        const uint32_t weak_pool = std::max(256u, std::min(F, 4096u));
        const uint32_t F_pool = F + weak_pool;
        const uint32_t avg_per_tile = (F_pool + num_tiles - 1u) / num_tiles;
        const uint32_t mailbox_cap = std::max(512u, avg_per_tile * 4u);
        const uint32_t block_dim = (cfg.mapping_mode == 1) ? 256u : 128u;

        uint64_t h2d_bytes = 0;
        auto make_buf = [&](const void* src_ptr, size_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(bytes, 16)
                                                  options:MTLResourceStorageModeShared];
            if (src_ptr) {
                std::memcpy([b contents], src_ptr, bytes);
                h2d_bytes += bytes;
            } else {
                std::memset([b contents], 0, bytes);
            }
            return b;
        };

        std::vector<_Float16> h_node_z((size_t)N * GF_DIM);
        for (size_t i = 0; i < h_node_z.size(); ++i) {
            h_node_z[i] = static_cast<_Float16>(fx.node_z[i]);
        }

        std::vector<FrontierRecord> h_frontiers(F_pool);
        std::vector<uint32_t> h_frontier_state(F_pool, 0u);
        std::vector<uint32_t> h_mb_data((size_t)num_tiles * mailbox_cap, 0u);
        std::vector<uint32_t> h_mb_cnt(num_tiles, 0u);

        for (uint32_t f = 0; f < F; ++f) {
            h_frontiers[f] = fx.init_frontiers[f];
            h_frontier_state[f] = 1u;
            uint32_t t = h_frontiers[f].cur_node_id / GF_TILE_NODES;
            uint32_t pos = h_mb_cnt[t]++;
            if (pos < mailbox_cap) {
                h_mb_data[(size_t)t * mailbox_cap + pos] = f;
            }
        }

        id<MTLBuffer> b_node_z        = make_buf(h_node_z.data(),         h_node_z.size() * sizeof(_Float16));
        id<MTLBuffer> b_node_edge_dst = make_buf(fx.node_edge_dst.data(), fx.node_edge_dst.size() * sizeof(uint32_t));
        id<MTLBuffer> b_node_edge_w   = make_buf(fx.node_edge_w.data(),   fx.node_edge_w.size() * sizeof(float));
        id<MTLBuffer> b_node_edge_dz  = make_buf(fx.node_edge_dz.data(),  fx.node_edge_dz.size() * sizeof(float));
        id<MTLBuffer> b_node_hist_act = make_buf(fx.node_hist_act.data(), fx.node_hist_act.size() * sizeof(uint32_t));
        id<MTLBuffer> b_node_law      = make_buf(fx.node_law.data(),      fx.node_law.size() * sizeof(uint32_t));
        id<MTLBuffer> b_node_region   = make_buf(fx.node_region.data(),   fx.node_region.size() * sizeof(uint32_t));
        id<MTLBuffer> b_node_elig     = make_buf(fx.node_elig.data(),     fx.node_elig.size() * sizeof(float));
        id<MTLBuffer> b_node_fatigue  = make_buf(fx.node_fatigue.data(),  fx.node_fatigue.size() * sizeof(float));
        id<MTLBuffer> b_regions       = make_buf(fx.regions.data(),       fx.regions.size() * sizeof(RegionParams));
        id<MTLBuffer> b_frontiers     = make_buf(h_frontiers.data(),      h_frontiers.size() * sizeof(FrontierRecord));
        id<MTLBuffer> b_frontier_st   = make_buf(h_frontier_state.data(), h_frontier_state.size() * sizeof(uint32_t));

        id<MTLBuffer> b_act_log = make_buf(nullptr, (size_t)cfg.max_act_log * sizeof(CausalActRecord));
        {
            size_t init_bytes = (size_t)fx.init_act_count * sizeof(CausalActRecord);
            std::memcpy([b_act_log contents], fx.init_acts.data(), init_bytes);
            h2d_bytes += init_bytes;
        }

        id<MTLBuffer> b_mb_data_0  = make_buf(h_mb_data.data(), h_mb_data.size() * sizeof(uint32_t));
        id<MTLBuffer> b_mb_data_1  = make_buf(nullptr,          h_mb_data.size() * sizeof(uint32_t));
        id<MTLBuffer> b_mb_cnt_0   = make_buf(h_mb_cnt.data(),  h_mb_cnt.size() * sizeof(uint32_t));
        id<MTLBuffer> b_mb_cnt_1   = make_buf(nullptr,          h_mb_cnt.size() * sizeof(uint32_t));

        uint32_t init_cursor = fx.init_act_count;
        id<MTLBuffer> b_act_cursor  = make_buf(&init_cursor, sizeof(uint32_t));
        id<MTLBuffer> b_weak_cursor = make_buf(nullptr,      sizeof(uint32_t));
        id<MTLBuffer> b_stats       = make_buf(nullptr,      STAT_COUNT * sizeof(uint32_t));

        TileParams params{};
        params.num_nodes          = N;
        params.num_tiles          = num_tiles;
        params.num_frontiers      = F;
        params.weak_pool_size     = weak_pool;
        params.max_act_log        = cfg.max_act_log;
        params.mailbox_cap        = mailbox_cap;
        params.steps_per_quantum  = cfg.steps_per_quantum;
        params.target_transitions = cfg.free_run_silence ? 0u : cfg.target_transitions;
        params.free_run_silence   = cfg.free_run_silence ? 1u : 0u;

        // Multi-wave execution: 16 alternating waves per single MTLCommandBuffer
        const uint32_t waves_per_cmd = 16u;
        MTLSize grid_size = MTLSizeMake(num_tiles, 1, 1);
        MTLSize tg_size   = MTLSizeMake(block_dim, 1, 1);

        uint64_t physical_waves = 0;
        uint64_t kernel_launches = 0;
        uint64_t host_syncs = 0;
        uint64_t d2h_bytes = 0;
        double   host_wait_ms = 0.0;

        uint64_t total_stats[STAT_COUNT] = {};
        uint32_t* stats_ptr = static_cast<uint32_t*>([b_stats contents]);

        auto t0 = std::chrono::steady_clock::now();

        while (true) {
            if (cfg.free_run_silence) {
                std::memset(stats_ptr, 0, STAT_COUNT * sizeof(uint32_t));
            }
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBytes:&params length:sizeof(TileParams) atIndex:0];
            [enc setBuffer:b_node_z        offset:0 atIndex:2];
            [enc setBuffer:b_node_edge_dst offset:0 atIndex:3];
            [enc setBuffer:b_node_edge_w   offset:0 atIndex:4];
            [enc setBuffer:b_node_edge_dz  offset:0 atIndex:5];
            [enc setBuffer:b_node_hist_act offset:0 atIndex:6];
            [enc setBuffer:b_node_law      offset:0 atIndex:7];
            [enc setBuffer:b_node_region   offset:0 atIndex:8];
            [enc setBuffer:b_node_elig     offset:0 atIndex:9];
            [enc setBuffer:b_node_fatigue  offset:0 atIndex:10];
            [enc setBuffer:b_regions       offset:0 atIndex:11];
            [enc setBuffer:b_frontiers     offset:0 atIndex:12];
            [enc setBuffer:b_frontier_st   offset:0 atIndex:13];
            [enc setBuffer:b_act_log       offset:0 atIndex:14];
            [enc setBuffer:b_mb_data_0     offset:0 atIndex:15];
            [enc setBuffer:b_mb_data_1     offset:0 atIndex:16];
            [enc setBuffer:b_mb_cnt_0      offset:0 atIndex:17];
            [enc setBuffer:b_mb_cnt_1      offset:0 atIndex:18];
            [enc setBuffer:b_act_cursor    offset:0 atIndex:19];
            [enc setBuffer:b_weak_cursor   offset:0 atIndex:20];
            [enc setBuffer:b_stats         offset:0 atIndex:21];

            for (uint32_t w = 0u; w < waves_per_cmd; ++w) {
                uint32_t cur_buf = w & 1u;
                [enc setBytes:&cur_buf length:sizeof(uint32_t) atIndex:1];
                [enc dispatchThreadgroups:grid_size threadsPerThreadgroup:tg_size];
            }
            [enc endEncoding];

            auto tw0 = std::chrono::steady_clock::now();
            [cmd commit];
            [cmd waitUntilCompleted];
            auto tw1 = std::chrono::steady_clock::now();

            if (cmd.status == MTLCommandBufferStatusError) {
                std::fprintf(stderr, "Metal command buffer error: %s\n",
                             [[cmd.error localizedDescription] UTF8String]);
                return 1;
            }

            host_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            physical_waves  += waves_per_cmd;
            kernel_launches += 1u;
            host_syncs      += 1u;
            d2h_bytes       += STAT_COUNT * sizeof(uint32_t);

            if (cfg.free_run_silence) {
                for (uint32_t i = 0; i < STAT_COUNT; ++i) total_stats[i] += stats_ptr[i];
                double elapsed_ms = std::chrono::duration<double, std::milli>(tw1 - t0).count();
                if (elapsed_ms >= (double)cfg.free_run_ms) break;
            } else {
                for (uint32_t i = 0; i < STAT_COUNT; ++i) total_stats[i] = stats_ptr[i];
                if (total_stats[STAT_TRANSITIONS] >= (uint64_t)cfg.target_transitions) break;
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Health & causal link verification
        const FrontierRecord* fr_ptr = static_cast<const FrontierRecord*>([b_frontiers contents]);
        d2h_bytes += F * sizeof(FrontierRecord);
        bool finite_ok = true;
        double sum_energy = 0.0;
        for (uint32_t f = 0; f < F; ++f) {
            if (!std::isfinite(fr_ptr[f].energy)) finite_ok = false;
            sum_energy += fr_ptr[f].energy;
            for (uint32_t d = 0; d < GF_DIM; ++d) {
                if (!std::isfinite(fr_ptr[f].z_ctx[d]) || !std::isfinite(fr_ptr[f].h_carry[d])) {
                    finite_ok = false;
                }
            }
        }

        uint32_t final_act_cursor = *static_cast<const uint32_t*>([b_act_cursor contents]);
        d2h_bytes += sizeof(uint32_t);
        uint32_t new_acts = (final_act_cursor > fx.init_act_count) ? (final_act_cursor - fx.init_act_count) : 0u;
        uint32_t sample_n = std::min(4096u, new_acts);
        double sum_pred_norm = 0.0;
        bool causal_ok = true;
        if (sample_n > 0u) {
            const CausalActRecord* act_ptr = static_cast<const CausalActRecord*>([b_act_log contents]);
            uint32_t end_slot = final_act_cursor % cfg.max_act_log;
            uint32_t start_slot = (end_slot >= sample_n) ? (end_slot - sample_n) : 0u;
            uint32_t count = (end_slot >= sample_n) ? sample_n : end_slot;
            if (count > 0u) {
                d2h_bytes += count * sizeof(CausalActRecord);
                for (uint32_t i = 0; i < count; ++i) {
                    const auto& a = act_ptr[start_slot + i];
                    if (a.act_id == 0u || a.parent_act_id == 0u || a.parent_act_id >= a.act_id ||
                        a.orig_node_id >= N || a.traj_id == 0u) {
                        causal_ok = false;
                    }
                    double p2 = 0.0;
                    for (uint32_t o = 0; o < GF_D_OUT; ++o) {
                        if (!std::isfinite(a.y_pred[o])) finite_ok = false;
                        p2 += (double)a.y_pred[o] * (double)a.y_pred[o];
                    }
                    sum_pred_norm += std::sqrt(p2);
                }
                sum_pred_norm /= (double)count;
            }
        }

        double trans_total = (double)std::max<uint64_t>(1ULL, total_stats[STAT_TRANSITIONS]);
        double amortized_tile_bytes = (double)(physical_waves * (uint64_t)num_tiles * 12288ULL) / trans_total;
        double est_bytes = 2028.0 + std::min(amortized_tile_bytes, 4096.0);

        BenchmarkMetrics m;
        m.design                = "B_tiled_morphogenetic";
        m.backend               = "metal";
        m.device_name           = [[device name] UTF8String];
        m.mode                  = cfg.free_run_silence ? "free_run_silence" : "matched_transitions";
        m.num_nodes             = N;
        m.num_frontiers         = F;
        m.target_transitions    = cfg.free_run_silence ? 0u : cfg.target_transitions;
        m.steps_per_quantum     = cfg.steps_per_quantum;
        m.mapping_mode          = cfg.mapping_mode;
        m.wall_ms               = wall_ms;
        m.transitions_completed = total_stats[STAT_TRANSITIONS];
        m.activations_published = total_stats[STAT_ACTIVATIONS];
        m.geom_predict_ops      = total_stats[STAT_GEOM_PREDICT];
        m.soft_resolve_ops      = total_stats[STAT_SOFT_RESOLVE];
        m.hist_attn_ops         = total_stats[STAT_HIST_ATTN];
        m.plasticity_ops        = total_stats[STAT_PLASTICITY];
        m.weak_forks_spawned    = total_stats[STAT_WEAK_FORKS];
        m.convergences          = total_stats[STAT_CONVERGENCES];
        m.unmatched_gaps        = total_stats[STAT_UNMATCHED_GAPS];
        m.structural_commits    = total_stats[STAT_STRUCT_COMMITS];
        m.cross_shard_msgs      = total_stats[STAT_CROSS_SHARD_MSGS];
        m.deferred_or_rejected  = total_stats[STAT_DEFERRED_REJECTED];
        m.physical_waves        = physical_waves;
        m.kernel_launches       = kernel_launches;
        m.host_syncs            = host_syncs;
        m.h2d_bytes             = h2d_bytes;
        m.d2h_bytes             = d2h_bytes;
        m.host_wait_ms          = host_wait_ms;
        m.est_bytes_per_transition = est_bytes;
        m.mean_energy_end       = sum_energy / (double)F;
        m.mean_pred_norm        = sum_pred_norm;
        m.finite_ok             = finite_ok;
        m.causal_links_ok       = causal_ok;

        print_metrics_json(m);
    }
    return 0;
}
