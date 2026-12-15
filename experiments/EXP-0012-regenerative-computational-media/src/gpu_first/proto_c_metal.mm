// ============================================================================
// SO-19 Design C: Vectorized Population / Dataflow Medium (Bulk GPU-Native)
// Apple Metal 3.0 Prototype (ObjC++ + Embedded MSL 3.0)
// ============================================================================
// Compile:
//   clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src/gpu_first \
//     experiments/EXP-0012-regenerative-computational-media/src/gpu_first/proto_c_metal.mm \
//     -o /tmp/proto_c_metal
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "common_fixture.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace so19::gpu_first;

// Portable IEEE-754 float32 -> binary16 (uint16_t) conversion
static inline uint16_t float_to_half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        return uint16_t(sign | (mant >> shift));
    } else if (exp >= 31) {
        return uint16_t(sign | 0x7C00u);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

// Host/device shared structs (must match MSL layout exactly)
struct DeviceControl {
    uint32_t prev_active_count;
    uint32_t compacted_count;
    uint32_t next_active_count;
    uint32_t step_limit;
    uint32_t bucket_count[4];
    uint32_t bucket_offset[4];
    uint32_t bucket_cursor[4];
    uint32_t act_write_cursor;
    uint32_t next_traj_id;
    uint32_t done_flag;
    uint32_t _pad0;
};

struct AtomicU64Host {
    uint32_t lo;
    uint32_t hi;
    uint64_t load() const { return uint64_t(lo) | (uint64_t(hi) << 32); }
};

struct DeviceStats {
    AtomicU64Host transitions_completed;
    AtomicU64Host activations_published;
    AtomicU64Host geom_predict_ops;
    AtomicU64Host soft_resolve_ops;
    AtomicU64Host hist_attn_ops;
    AtomicU64Host plasticity_ops;
    AtomicU64Host weak_forks_spawned;
    AtomicU64Host convergences;
    AtomicU64Host unmatched_gaps;
    AtomicU64Host structural_commits;
    AtomicU64Host cross_shard_msgs;
    AtomicU64Host deferred_or_rejected;
    AtomicU64Host physical_waves;
    AtomicU64Host _pad0;
};

struct LaunchParams {
    uint32_t num_nodes;
    uint32_t cap;
    uint32_t max_act_log;
    uint32_t target_transitions;
    uint32_t free_run_silence;
    uint32_t _pad[3];
};

// Pure SoA frontier buffer layout offsets (packed into one contiguous buffer per ping-pong bank
// so we stay well within Metal's 31-buffer argument limit while preserving 100% coalesced SoA!)
// Layout inside each FrontierSoA bank (all arrays aligned to 128 bytes):
//   [0]  traj_id       : uint32_t[cap]
//   [1]  head_act_id   : uint32_t[cap]
//   [2]  cur_node_id   : uint32_t[cap]
//   [3]  logical_time  : uint32_t[cap]
//   [4]  law_class     : uint32_t[cap]
//   [5]  status        : uint32_t[cap]
//   [6]  branch_budget : uint32_t[cap]
//   [7]  steps_done    : uint32_t[cap]
//   [8]  energy        : float[cap]
//   [9]  uncertainty   : float[cap]
//   [10] cadence_dt    : float[cap]
//   [11] salience      : float[cap]
//   [12..27] z_ctx     : float[16][cap]
//   [28..43] h_carry   : float[16][cap]
// Total: 44 * cap * 4 bytes (44 SoA planes, each stride = cap elements, cap is multiple of 32 -> 128B aligned!)
static constexpr uint32_t SOA_PLANES = 44u;

// Intermediate Stage 1 -> Stage 2 SoA buffer layout (for --mapping 0):
//   [0] next_node      : uint32_t[cap]
//   [1] best_edge      : uint32_t[cap]
//   [2] unmatched_flag : uint32_t[cap]
//   [3] best_dist2     : float[cap]
//   [4] resolve_conf   : float[cap]
//   [5] nb0            : uint32_t[cap]
//   [6] nb1            : uint32_t[cap]
//   [7..22] z_next     : float[16][cap]
// Total: 23 * cap * 4 bytes
static constexpr uint32_t INTER_PLANES = 23u;

static const char* kMetalSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint GF_DIM        = 16u;
constant uint GF_D_OUT      = 4u;
constant uint GF_D_MOD      = 6u;
constant uint GF_K_EDGES    = 8u;
constant uint GF_HIST_SLOTS = 4u;
constant uint GF_NUM_LAWS   = 4u;
constant uint GF_TILE_NODES = 256u;

constant uint LAW_FAST_PRED    = 0u;
constant uint LAW_HIST_ASSOC   = 1u;
constant uint LAW_EXPLORE_FORK = 2u;
constant uint LAW_CONSOLIDATE  = 3u;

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

struct RegionParams {
    float mod_vec[6];
    float law_weights[4];
    float unmatched_thresh_sq;
    float plasticity_lr;
    uint  law_version;
    uint  freeze_mask;
};

struct DeviceControl {
    uint prev_active_count;
    uint compacted_count;
    atomic_uint next_active_count;
    uint step_limit;
    atomic_uint bucket_count[4];
    uint bucket_offset[4];
    atomic_uint bucket_cursor[4];
    atomic_uint act_write_cursor;
    atomic_uint next_traj_id;
    uint done_flag;
    uint _pad0;
};

struct AtomicU64 {
    atomic_uint lo;
    atomic_uint hi;
};

struct DeviceStats {
    AtomicU64 transitions_completed;
    AtomicU64 activations_published;
    AtomicU64 geom_predict_ops;
    AtomicU64 soft_resolve_ops;
    AtomicU64 hist_attn_ops;
    AtomicU64 plasticity_ops;
    AtomicU64 weak_forks_spawned;
    AtomicU64 convergences;
    AtomicU64 unmatched_gaps;
    AtomicU64 structural_commits;
    AtomicU64 cross_shard_msgs;
    AtomicU64 deferred_or_rejected;
    AtomicU64 physical_waves;
    AtomicU64 _pad0;
};

struct LaunchParams {
    uint num_nodes;
    uint cap;
    uint max_act_log;
    uint target_transitions;
    uint free_run_silence;
    uint _pad[3];
};

// Helper: simdgroup-aggregated atomic add for uint counter, returns base offset
inline uint simd_atomic_reserve(device atomic_uint* counter, bool pred, thread uint& lane_rank) {
    uint p = pred ? 1u : 0u;
    lane_rank = simd_prefix_exclusive_sum(p);
    uint total = simd_sum(p);
    uint my_base = (pred && lane_rank == 0u)
        ? atomic_fetch_add_explicit(counter, total, memory_order_relaxed)
        : 0u;
    return simd_max(my_base);
}

inline void atomic_u64_add(device AtomicU64* stat, uint val) {
    uint old = atomic_fetch_add_explicit(&stat->lo, val, memory_order_relaxed);
    if (old + val < old) {
        atomic_fetch_add_explicit(&stat->hi, 1u, memory_order_relaxed);
    }
}

inline ulong atomic_u64_load(device AtomicU64* stat) {
    uint lo = atomic_load_explicit(&stat->lo, memory_order_relaxed);
    uint hi = atomic_load_explicit(&stat->hi, memory_order_relaxed);
    return ulong(lo) | (ulong(hi) << 32);
}

inline void simd_stat_add(device AtomicU64* stat, uint val) {
    uint total = simd_sum(val);
    if (simd_is_first() && total > 0u) {
        atomic_u64_add(stat, total);
    }
}

// SoA accessors on packed uint/float plane buffer
inline uint  soa_u32(device const uint* buf, uint plane, uint idx, uint cap) { return buf[plane * cap + idx]; }
inline float soa_f32(device const uint* buf, uint plane, uint idx, uint cap) { return as_type<float>(buf[plane * cap + idx]); }
inline void  soa_set_u32(device uint* buf, uint plane, uint idx, uint cap, uint v) { buf[plane * cap + idx] = v; }
inline void  soa_set_f32(device uint* buf, uint plane, uint idx, uint cap, float v) { buf[plane * cap + idx] = as_type<uint>(v); }

// Load 16-dim half vector for node n (contiguous 32-byte sector: 4 x half4) into FP32 array
inline void load_node_z_fp16(device const half4* node_z_h4, uint node, thread float z[16]) {
    uint base = node * 4u;
    float4 v0 = float4(node_z_h4[base + 0u]);
    float4 v1 = float4(node_z_h4[base + 1u]);
    float4 v2 = float4(node_z_h4[base + 2u]);
    float4 v3 = float4(node_z_h4[base + 3u]);
    z[0]=v0.x; z[1]=v0.y; z[2]=v0.z; z[3]=v0.w;
    z[4]=v1.x; z[5]=v1.y; z[6]=v1.z; z[7]=v1.w;
    z[8]=v2.x; z[9]=v2.y; z[10]=v2.z; z[11]=v2.w;
    z[12]=v3.x; z[13]=v3.y; z[14]=v3.z; z[15]=v3.w;
}

// ============================================================================
// Compaction Pass 1: Warp-Aggregated Law-Class Counting
// ============================================================================
kernel void k_c_bucket_count(
    device const uint*   frontiers_a [[buffer(0)]],
    device DeviceControl* ctrl       [[buffer(1)]],
    constant LaunchParams& lp        [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]])
{
    if (ctrl->done_flag != 0u) return;
    uint n_act = min(atomic_load_explicit(&ctrl->next_active_count, memory_order_relaxed), lp.cap);
    bool live = false;
    uint law = 0u;
    if (tid < n_act) {
        uint st = soa_u32(frontiers_a, 5u, tid, lp.cap);
        if (st != 0u) {
            live = true;
            law = soa_u32(frontiers_a, 4u, tid, lp.cap) & 3u;
        }
    }
    // 4-way simdgroup-aggregated atomic count (at most 4 atomics per 32-thread simdgroup)
    for (uint l = 0u; l < 4u; ++l) {
        uint cnt = simd_sum((live && law == l) ? 1u : 0u);
        if (simd_is_first() && cnt > 0u) {
            atomic_fetch_add_explicit(&ctrl->bucket_count[l], cnt, memory_order_relaxed);
        }
    }
}

// ============================================================================
// Compaction Pass 2: Single-Thread Exclusive Prefix Sum & Budget Gate
// ============================================================================
kernel void k_c_bucket_prefix(
    device DeviceControl* ctrl [[buffer(0)]],
    device DeviceStats*  stats [[buffer(1)]],
    constant LaunchParams& lp  [[buffer(2)]],
    uint tid                   [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    if (ctrl->done_flag != 0u) {
        ctrl->compacted_count = 0u;
        ctrl->step_limit = 0u;
        return;
    }

    uint n_act = min(atomic_load_explicit(&ctrl->next_active_count, memory_order_relaxed), lp.cap);
    ctrl->prev_active_count = n_act;

    uint c0 = atomic_exchange_explicit(&ctrl->bucket_count[0], 0u, memory_order_relaxed);
    uint c1 = atomic_exchange_explicit(&ctrl->bucket_count[1], 0u, memory_order_relaxed);
    uint c2 = atomic_exchange_explicit(&ctrl->bucket_count[2], 0u, memory_order_relaxed);
    uint c3 = atomic_exchange_explicit(&ctrl->bucket_count[3], 0u, memory_order_relaxed);

    ctrl->bucket_offset[0] = 0u;
    ctrl->bucket_offset[1] = c0;
    ctrl->bucket_offset[2] = c0 + c1;
    ctrl->bucket_offset[3] = c0 + c1 + c2;

    atomic_store_explicit(&ctrl->bucket_cursor[0], ctrl->bucket_offset[0], memory_order_relaxed);
    atomic_store_explicit(&ctrl->bucket_cursor[1], ctrl->bucket_offset[1], memory_order_relaxed);
    atomic_store_explicit(&ctrl->bucket_cursor[2], ctrl->bucket_offset[2], memory_order_relaxed);
    atomic_store_explicit(&ctrl->bucket_cursor[3], ctrl->bucket_offset[3], memory_order_relaxed);

    uint total = c0 + c1 + c2 + c3;
    ctrl->compacted_count = total;
    atomic_store_explicit(&ctrl->next_active_count, total, memory_order_relaxed);

    if (lp.free_run_silence == 0u) {
        ulong done = atomic_u64_load(&stats->transitions_completed);
        if (done >= ulong(lp.target_transitions) || total == 0u) {
            ctrl->done_flag = 1u;
            ctrl->step_limit = 0u;
            return;
        }
        ulong rem = ulong(lp.target_transitions) - done;
        ctrl->step_limit = (ulong(total) > rem) ? uint(rem) : total;
    } else {
        ctrl->step_limit = total;
    }

    if (ctrl->step_limit > 0u) {
        atomic_u64_add(&stats->physical_waves, 1u);
    }
}

// ============================================================================
// Compaction Pass 3: Warp-Aggregated Law-Grouped SoA Scatter (A -> B)
// ============================================================================
kernel void k_c_bucket_scatter(
    device const uint*   frontiers_a [[buffer(0)]],
    device uint*         frontiers_b [[buffer(1)]],
    device DeviceControl* ctrl       [[buffer(2)]],
    constant LaunchParams& lp        [[buffer(3)]],
    uint tid                         [[thread_position_in_grid]])
{
    if (ctrl->done_flag != 0u) return;
    uint n_act = ctrl->prev_active_count;
    bool live = false;
    uint law = 0u;
    if (tid < n_act) {
        uint st = soa_u32(frontiers_a, 5u, tid, lp.cap);
        if (st != 0u) {
            live = true;
            law = soa_u32(frontiers_a, 4u, tid, lp.cap) & 3u;
        }
    }

    uint dst = 0u;
    for (uint l = 0u; l < 4u; ++l) {
        uint rank = 0u;
        bool match = (live && law == l);
        uint base = simd_atomic_reserve(&ctrl->bucket_cursor[l], match, rank);
        if (match) dst = base + rank;
    }

    if (live && dst < lp.cap) {
        // Copy all 44 SoA planes (100% coalesced reads from A, law-bucketed writes to B)
        for (uint p = 0u; p < 44u; ++p) {
            frontiers_b[p * lp.cap + dst] = frontiers_a[p * lp.cap + tid];
        }
    }
}

// ============================================================================
// Shared Stage 1 Math (inlined into both --mapping 0 Stage 1 and --mapping 1 Fused)
// ============================================================================
struct Stage1Out {
    uint  next_node;
    uint  best_edge;
    uint  unmatched;
    uint  nb0;
    uint  nb1;
    float best_dist2;
    float resolve_conf;
    float z_next[16];
};

inline Stage1Out run_stage1(
    uint idx,
    uint cap,
    uint num_nodes,
    uint cur_node,
    uint ltime,
    uint law,
    device const uint*         frontiers_b,
    device const half4*        node_z_h4,
    device const uint*         node_edge_dst,
    device float*              node_edge_w,
    device half4*              node_edge_dz_h4,
    device const uint*         node_region,
    device const float*        node_elig,
    device const float*        node_fatigue,
    device const RegionParams* regions)
{
    Stage1Out out;
    uint region = node_region[cur_node];
    RegionParams rp = regions[region];

    float z_ctx[16];
    float h_carry[16];
    float z_node[16];
    for (uint d = 0u; d < 16u; ++d) {
        z_ctx[d]   = soa_f32(frontiers_b, 12u + d, idx, cap);
        h_carry[d] = soa_f32(frontiers_b, 28u + d, idx, cap);
    }
    load_node_z_fp16(node_z_h4, cur_node, z_node);

    float gain    = rp.mod_vec[0];
    float inhibit = rp.mod_vec[1];
    float tempo   = rp.mod_vec[2];
    float nov     = rp.mod_vec[5];

    // Homogeneous law-class math across the simdgroup!
    float norm2 = 0.0f;
    if (law == LAW_FAST_PRED) {
        float a = clamp(0.35f * tempo, 0.10f, 0.65f);
        for (uint d = 0u; d < 16u; ++d) {
            float v = (1.0f - a) * z_ctx[d] + a * (z_node[d] + 0.65f * gain * h_carry[d]);
            out.z_next[d] = v;
            norm2 += v * v;
        }
    } else if (law == LAW_HIST_ASSOC) {
        for (uint d = 0u; d < 16u; ++d) {
            float v = 0.55f * z_ctx[d] + 0.25f * z_node[d]
                    + 0.30f * gain * h_carry[d]
                    - 0.08f * inhibit * z_ctx[(d + 1u) & 15u];
            out.z_next[d] = v;
            norm2 += v * v;
        }
    } else if (law == LAW_EXPLORE_FORK) {
        for (uint d = 0u; d < 16u; ++d) {
            float v = 0.60f * z_ctx[d] + 0.25f * z_node[d]
                    + 0.35f * (gain + nov) * h_carry[(d + 3u) & 15u]
                    - 0.12f * h_carry[(d + 11u) & 15u];
            out.z_next[d] = v;
            norm2 += v * v;
        }
    } else { // LAW_CONSOLIDATE
        for (uint d = 0u; d < 16u; ++d) {
            float v = 0.72f * z_ctx[d] + 0.22f * z_node[d]
                    + 0.14f * (gain - 0.5f * inhibit) * h_carry[d];
            out.z_next[d] = v;
            norm2 += v * v;
        }
    }

    // Soft L2 norm clamp to keep geometry bounded while preserving gap signal
    float norm = sqrt(norm2 + 1e-6f);
    float target_norm = clamp(norm, 0.70f, 1.65f);
    float scale = target_norm / norm;
    for (uint d = 0u; d < 16u; ++d) {
        out.z_next[d] *= scale;
    }

    // Soft candidate resolution over all GF_K_EDGES=8 edges + 2 geometric neighbors
    float best_score = -1e30f;
    float best_d2 = 1e30f;
    uint  best_node = cur_node;
    uint  best_edge = 0u;
    float worst_w = 1e30f;
    uint  worst_edge = 0u;
    float sum_exp = 0.0f;
    float best_exp = 0.0f;

    uint edge_base = cur_node * GF_K_EDGES;
    for (uint e = 0u; e < GF_K_EDGES; ++e) {
        uint  dst = node_edge_dst[edge_base + e];
        float w   = node_edge_w[edge_base + e];
        if (w < worst_w) { worst_w = w; worst_edge = e; }

        float z_dst[16];
        load_node_z_fp16(node_z_h4, dst, z_dst);

        uint dz_base = (edge_base + e) * 4u;
        float4 dz0 = float4(node_edge_dz_h4[dz_base + 0u]);
        float4 dz1 = float4(node_edge_dz_h4[dz_base + 1u]);
        float4 dz2 = float4(node_edge_dz_h4[dz_base + 2u]);
        float4 dz3 = float4(node_edge_dz_h4[dz_base + 3u]);

        float dz[16] = {
            dz0.x, dz0.y, dz0.z, dz0.w,
            dz1.x, dz1.y, dz1.z, dz1.w,
            dz2.x, dz2.y, dz2.z, dz2.w,
            dz3.x, dz3.y, dz3.z, dz3.w
        };

        float d2 = 0.0f;
        for (uint d = 0u; d < 16u; ++d) {
            float pred_t = 0.60f * z_dst[d] + 0.40f * (z_node[d] + dz[d]);
            float diff = out.z_next[d] - pred_t;
            d2 += diff * diff;
        }

        float sc = -d2 + 0.22f * log(max(w, 0.05f))
                 + 0.14f * node_elig[dst] - 0.18f * node_fatigue[dst];
        float ex = exp(clamp(sc, -12.0f, 4.0f));
        sum_exp += ex;
        if (sc > best_score) {
            best_score = sc;
            best_d2 = d2;
            best_node = dst;
            best_edge = e;
            best_exp = ex;
        }
    }

    // 2 geometric neighbors in physical tile
    uint tile_base = (cur_node / GF_TILE_NODES) * GF_TILE_NODES;
    uint tile_len  = min(GF_TILE_NODES, num_nodes - tile_base);
    uint local_off = cur_node - tile_base;
    uint nb0 = tile_base + ((local_off + 1u + (ltime & 7u)) % tile_len);
    uint nb1 = tile_base + ((local_off + tile_len - 1u - ((ltime >> 3u) & 7u)) % tile_len);
    out.nb0 = nb0;
    out.nb1 = nb1;

    uint nbs[2] = { nb0, nb1 };
    for (uint k = 0u; k < 2u; ++k) {
        uint nb = nbs[k];
        float z_nb[16];
        load_node_z_fp16(node_z_h4, nb, z_nb);
        float d2 = 0.0f;
        for (uint d = 0u; d < 16u; ++d) {
            float diff = out.z_next[d] - z_nb[d];
            d2 += diff * diff;
        }
        float sc = -d2 - 0.08f + 0.10f * node_elig[nb] - 0.15f * node_fatigue[nb];
        float ex = exp(clamp(sc, -12.0f, 4.0f));
        sum_exp += ex;
        if (sc > best_score) {
            best_score = sc;
            best_d2 = d2;
            best_node = nb;
            best_edge = GF_K_EDGES + k;
            best_exp = ex;
        }
    }

    out.next_node = best_node;
    out.best_edge = best_edge;
    out.best_dist2 = best_d2;
    out.resolve_conf = best_exp / (sum_exp + 1e-6f);
    out.unmatched = (best_d2 > rp.unmatched_thresh_sq) ? 1u : 0u;

    // Structural commit on unmatched gap: sprout/adapt weakest edge delta toward z_next
    if (out.unmatched != 0u && rp.freeze_mask == 0u) {
        uint dz_base = (edge_base + worst_edge) * 4u;
        float4 d0 = float4(out.z_next[0]-z_node[0], out.z_next[1]-z_node[1], out.z_next[2]-z_node[2], out.z_next[3]-z_node[3]);
        float4 d1 = float4(out.z_next[4]-z_node[4], out.z_next[5]-z_node[5], out.z_next[6]-z_node[6], out.z_next[7]-z_node[7]);
        float4 d2 = float4(out.z_next[8]-z_node[8], out.z_next[9]-z_node[9], out.z_next[10]-z_node[10], out.z_next[11]-z_node[11]);
        float4 d3 = float4(out.z_next[12]-z_node[12], out.z_next[13]-z_node[13], out.z_next[14]-z_node[14], out.z_next[15]-z_node[15]);
        node_edge_dz_h4[dz_base + 0u] = half4(0.75f * float4(node_edge_dz_h4[dz_base + 0u]) + 0.25f * d0);
        node_edge_dz_h4[dz_base + 1u] = half4(0.75f * float4(node_edge_dz_h4[dz_base + 1u]) + 0.25f * d1);
        node_edge_dz_h4[dz_base + 2u] = half4(0.75f * float4(node_edge_dz_h4[dz_base + 2u]) + 0.25f * d2);
        node_edge_dz_h4[dz_base + 3u] = half4(0.75f * float4(node_edge_dz_h4[dz_base + 3u]) + 0.25f * d3);
        node_edge_w[edge_base + worst_edge] = clamp(worst_w + 0.05f, 0.1f, 2.0f);
    }

    return out;
}

// ============================================================================
// Stage 1 Kernel (--mapping 0): Predict + Resolve -> Dense Intermediate Packet
// ============================================================================
kernel void k_c_bucket_and_predict_resolve(
    device const uint*         frontiers_b     [[buffer(0)]],
    device uint*               inter_buf       [[buffer(1)]],
    device const half4*        node_z_h4       [[buffer(2)]],
    device const uint*         node_edge_dst   [[buffer(3)]],
    device float*              node_edge_w     [[buffer(4)]],
    device half4*              node_edge_dz_h4 [[buffer(5)]],
    device const uint*         node_region     [[buffer(6)]],
    device const float*        node_elig       [[buffer(7)]],
    device const float*        node_fatigue    [[buffer(8)]],
    device const RegionParams* regions         [[buffer(9)]],
    device const DeviceControl* ctrl           [[buffer(10)]],
    device DeviceStats*        stats           [[buffer(11)]],
    constant LaunchParams&     lp              [[buffer(12)]],
    uint idx                                   [[thread_position_in_grid]])
{
    if (ctrl->done_flag != 0u) return;
    uint step_lim = ctrl->step_limit;
    bool active = (idx < step_lim);
    uint unmatched_hit = 0u;
    uint commit_hit = 0u;

    if (active) {
        uint cur_node = soa_u32(frontiers_b, 2u, idx, lp.cap);
        uint ltime    = soa_u32(frontiers_b, 3u, idx, lp.cap);
        uint law      = soa_u32(frontiers_b, 4u, idx, lp.cap) & 3u;

        Stage1Out s1 = run_stage1(
            idx, lp.cap, lp.num_nodes, cur_node, ltime, law,
            frontiers_b, node_z_h4, node_edge_dst, node_edge_w, node_edge_dz_h4,
            node_region, node_elig, node_fatigue, regions);

        unmatched_hit = s1.unmatched;
        commit_hit = s1.unmatched;

        soa_set_u32(inter_buf, 0u, idx, lp.cap, s1.next_node);
        soa_set_u32(inter_buf, 1u, idx, lp.cap, s1.best_edge);
        soa_set_u32(inter_buf, 2u, idx, lp.cap, s1.unmatched);
        soa_set_f32(inter_buf, 3u, idx, lp.cap, s1.best_dist2);
        soa_set_f32(inter_buf, 4u, idx, lp.cap, s1.resolve_conf);
        soa_set_u32(inter_buf, 5u, idx, lp.cap, s1.nb0);
        soa_set_u32(inter_buf, 6u, idx, lp.cap, s1.nb1);
        for (uint d = 0u; d < 16u; ++d) {
            soa_set_f32(inter_buf, 7u + d, idx, lp.cap, s1.z_next[d]);
        }
    }

    uint act_u = active ? 1u : 0u;
    simd_stat_add(&stats->geom_predict_ops, act_u);
    simd_stat_add(&stats->soft_resolve_ops, act_u);
    simd_stat_add(&stats->unmatched_gaps, unmatched_hit);
    simd_stat_add(&stats->structural_commits, commit_hit);
}

// ============================================================================
// Shared Stage 2 Math (inlined into --mapping 0 Stage 2 and --mapping 1 Fused)
// ============================================================================
inline void run_stage2(
    uint idx,
    bool active,
    bool copy_only,
    thread const Stage1Out& s1,
    device const uint*         frontiers_b,
    device uint*               frontiers_a,
    device uint*               node_hist_act,
    device const uint*         node_law,
    device const uint*         node_region,
    device float*              node_edge_w,
    device float*              node_elig,
    device float*              node_fatigue,
    device const RegionParams* regions,
    device CausalActRecord*    act_log,
    device DeviceControl*      ctrl,
    device DeviceStats*        stats,
    constant LaunchParams&     lp)
{
    uint cap = lp.cap;

    if (copy_only) {
        for (uint p = 0u; p < 44u; ++p) {
            frontiers_a[p * cap + idx] = frontiers_b[p * cap + idx];
        }
    }

    // Warp-aggregated reservation for CausalActRecord append
    uint act_rank = 0u;
    uint act_base = simd_atomic_reserve(&ctrl->act_write_cursor, active, act_rank);

    uint cross_shard = 0u;
    uint converged_hit = 0u;
    bool want_fork = false;

    uint  traj_id = 0u, head_act = 0u, cur_node = 0u, ltime = 0u;
    uint  law = 0u, status = 0u, bbudget = 0u, steps = 0u;
    float energy = 0.0f, unc = 0.0f, dt = 1.0f, sal = 0.5f;
    float new_energy = 0.0f, new_unc = 0.0f;
    uint  new_act_id = 0u;
    float h_new[16];

    if (active) {
        traj_id  = soa_u32(frontiers_b, 0u, idx, cap);
        head_act = soa_u32(frontiers_b, 1u, idx, cap);
        cur_node = soa_u32(frontiers_b, 2u, idx, cap);
        ltime    = soa_u32(frontiers_b, 3u, idx, cap);
        law      = soa_u32(frontiers_b, 4u, idx, cap) & 3u;
        status   = soa_u32(frontiers_b, 5u, idx, cap);
        bbudget  = soa_u32(frontiers_b, 6u, idx, cap);
        steps    = soa_u32(frontiers_b, 7u, idx, cap);
        energy   = soa_f32(frontiers_b, 8u, idx, cap);
        unc      = soa_f32(frontiers_b, 9u, idx, cap);
        dt       = soa_f32(frontiers_b, 10u, idx, cap);
        sal      = soa_f32(frontiers_b, 11u, idx, cap);

        uint region = node_region[s1.next_node];
        RegionParams rp = regions[region];

        // 1. Batched Historical Associative Attention: 4 exact-node + 2 neighbor histories
        uint hist_slots[6];
        uint hbase = s1.next_node * GF_HIST_SLOTS;
        hist_slots[0] = node_hist_act[hbase + 0u];
        hist_slots[1] = node_hist_act[hbase + 1u];
        hist_slots[2] = node_hist_act[hbase + 2u];
        hist_slots[3] = node_hist_act[hbase + 3u];
        hist_slots[4] = node_hist_act[s1.nb0 * GF_HIST_SLOTS + 0u];
        hist_slots[5] = node_hist_act[s1.nb1 * GF_HIST_SLOTS + 0u];

        uint  seen_act[6];
        uint  seen_par[6];
        float weights[6];
        float y_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float h_assoc[16];
        for (uint d = 0u; d < 16u; ++d) h_assoc[d] = 0.0f;

        float max_logit = -1e30f;
        float logits[6];
        float sim_scale = (law == LAW_HIST_ASSOC) ? 2.2f : 1.5f;

        for (uint s = 0u; s < 6u; ++s) {
            uint ridx = hist_slots[s] % lp.max_act_log;
            device const CausalActRecord& rec = act_log[ridx];
            uint aid = rec.act_id;
            uint pid = rec.parent_act_id;
            seen_act[s] = aid;
            seen_par[s] = pid;

            // Shared-ancestry deduplication
            float dedup = 1.0f;
            if (aid == head_act) dedup *= 0.35f;
            for (uint prev = 0u; prev < s; ++prev) {
                if (aid == seen_act[prev]) {
                    dedup = 0.0f;
                    break;
                }
                if (pid != 0u && pid == seen_par[prev]) {
                    dedup *= 0.35f;
                }
            }

            // Cross-trajectory factor deref
            float cross_fac = (rec.traj_id != traj_id)
                ? ((law == LAW_HIST_ASSOC) ? 1.35f : 1.15f)
                : 0.90f;

            float sim = 0.0f;
            for (uint d = 0u; d < 16u; ++d) {
                sim += s1.z_next[d] * rec.z_act[d];
            }

            // Convergence detection on exact-node cross-trajectory high-similarity match
            if (s < 4u && rec.traj_id != traj_id && sim > 0.92f && (rec.logical_time + 4u >= ltime)) {
                converged_hit = 1u;
            }

            float lg = (dedup > 0.0f)
                ? (sim * sim_scale * cross_fac + 0.35f * rec.credit_weight + log(dedup))
                : -20.0f;
            logits[s] = lg;
            max_logit = max(max_logit, lg);
        }

        float sum_w = 0.0f;
        for (uint s = 0u; s < 6u; ++s) {
            float w = exp(clamp(logits[s] - max_logit, -20.0f, 0.0f));
            weights[s] = w;
            sum_w += w;
        }
        float inv_w = 1.0f / (sum_w + 1e-6f);
        for (uint s = 0u; s < 6u; ++s) {
            float wn = weights[s] * inv_w;
            uint ridx = hist_slots[s] % lp.max_act_log;
            device const CausalActRecord& rec = act_log[ridx];
            for (uint o = 0u; o < 4u; ++o) {
                y_acc[o] += wn * rec.y_pred[o];
            }
            for (uint d = 0u; d < 16u; ++d) {
                h_assoc[d] += wn * rec.z_act[d];
            }
        }

        // 2. FP32 Plasticity & Modulation Update
        float lr = rp.plasticity_lr * rp.mod_vec[3] * ((law == LAW_CONSOLIDATE) ? 1.8f : 1.0f);
        if (s1.best_edge < GF_K_EDGES && rp.freeze_mask == 0u) {
            uint eidx = cur_node * GF_K_EDGES + s1.best_edge;
            float w_old = node_edge_w[eidx];
            node_edge_w[eidx] = clamp(w_old + lr * (s1.resolve_conf - 0.35f), 0.1f, 2.0f);
        }
        float elig_old = node_elig[s1.next_node];
        float fat_old  = node_fatigue[s1.next_node];
        float elig_new = clamp(0.92f * elig_old + 0.08f * s1.resolve_conf, 0.05f, 1.5f);
        float fat_new  = clamp(0.94f * fat_old  + 0.06f * energy, 0.0f, 1.0f);
        node_elig[s1.next_node]    = elig_new;
        node_fatigue[s1.next_node] = fat_new;

        float decay = (status == 2u) ? 0.90f : (0.965f - 0.035f * fat_new);
        new_energy = clamp(
            energy * decay + 0.045f * rp.mod_vec[0] * (0.5f + s1.resolve_conf)
            + (s1.unmatched != 0u ? 0.04f : 0.0f),
            0.05f, 1.5f);
        new_unc = clamp(0.70f * unc + 0.30f * (1.0f - s1.resolve_conf), 0.02f, 1.0f);

        for (uint d = 0u; d < 16u; ++d) {
            float hc = soa_f32(frontiers_b, 28u + d, idx, cap);
            h_new[d] = tanh(0.65f * hc + 0.35f * h_assoc[d]);
        }

        // 3. Lock-Free Append-Only CausalActRecord Publication
        uint slot_raw = act_base + act_rank;
        new_act_id = slot_raw + 1u;
        uint ring_idx = slot_raw % lp.max_act_log;

        CausalActRecord rec_out;
        rec_out.act_id        = new_act_id;
        rec_out.parent_act_id = head_act;
        rec_out.orig_node_id  = s1.next_node;
        rec_out.traj_id       = traj_id;
        rec_out.logical_time  = ltime + 1u;
        rec_out.flags         = (s1.unmatched != 0u ? 2u : 0u)
                              | (status == 2u ? 4u : 0u)
                              | (converged_hit != 0u ? 8u : 0u);
        rec_out.credit_weight = clamp(s1.resolve_conf * new_energy, 0.05f, 2.0f);
        rec_out.energy_snap   = new_energy;
        for (uint d = 0u; d < 16u; ++d) rec_out.z_act[d]  = s1.z_next[d];
        for (uint o = 0u; o < 4u;  ++o) rec_out.y_pred[o] = tanh(y_acc[o]);
        for (uint m = 0u; m < 6u;  ++m) rec_out.m_snap[m] = rp.mod_vec[m];
        rec_out._pad[0] = 0u;
        rec_out._pad[1] = 0u;

        act_log[ring_idx] = rec_out;
        node_hist_act[hbase + (new_act_id & (GF_HIST_SLOTS - 1u))] = ring_idx;

        // 4. Cross-Shard Accounting
        if ((cur_node / GF_TILE_NODES) != (s1.next_node / GF_TILE_NODES)) {
            cross_shard = 1u;
        }

        // 5. Dynamic Law-Class Transition & Weak-Fork Decision
        uint next_law = (s1.unmatched != 0u) ? LAW_EXPLORE_FORK
                      : (((steps & 3u) == 3u) ? (node_law[s1.next_node] & 3u) : law);

        want_fork = (bbudget > 0u) && (law == LAW_EXPLORE_FORK || s1.unmatched != 0u)
                 && (new_unc > 0.30f) && (new_energy > 0.40f) && (((ltime + idx) & 7u) == 0u);

        uint next_bbudget = bbudget;
        if (want_fork && next_bbudget > 0u) next_bbudget -= 1u;
        else if (status == 1u && law == LAW_CONSOLIDATE && ((steps & 15u) == 15u) && next_bbudget < 2u) {
            next_bbudget += 1u;
        }

        uint next_status = status;
        if (status == 2u && (converged_hit != 0u || new_energy < 0.22f)) {
            next_status = 0u; // retired -> reclaimed by compaction next wave
        }

        // 6. Coalesced SoA Writeback to frontiers_a[idx]
        soa_set_u32(frontiers_a, 0u,  idx, cap, traj_id);
        soa_set_u32(frontiers_a, 1u,  idx, cap, new_act_id);
        soa_set_u32(frontiers_a, 2u,  idx, cap, s1.next_node);
        soa_set_u32(frontiers_a, 3u,  idx, cap, ltime + 1u);
        soa_set_u32(frontiers_a, 4u,  idx, cap, next_law);
        soa_set_u32(frontiers_a, 5u,  idx, cap, next_status);
        soa_set_u32(frontiers_a, 6u,  idx, cap, next_bbudget);
        soa_set_u32(frontiers_a, 7u,  idx, cap, steps + 1u);
        soa_set_f32(frontiers_a, 8u,  idx, cap, new_energy);
        soa_set_f32(frontiers_a, 9u,  idx, cap, new_unc);
        soa_set_f32(frontiers_a, 10u, idx, cap, dt);
        soa_set_f32(frontiers_a, 11u, idx, cap, clamp(0.8f * sal + 0.2f * s1.resolve_conf, 0.1f, 1.5f));
        for (uint d = 0u; d < 16u; ++d) {
            soa_set_f32(frontiers_a, 12u + d, idx, cap, s1.z_next[d]);
            soa_set_f32(frontiers_a, 28u + d, idx, cap, h_new[d]);
        }
    }

    // 7. Warp-Aggregated Weak-Fork Append into Dense Active Pool
    uint fork_rank = 0u;
    uint fork_base = simd_atomic_reserve(&ctrl->next_active_count, want_fork, fork_rank);
    uint tid_rank  = 0u;
    uint tid_base  = simd_atomic_reserve(&ctrl->next_traj_id, want_fork, tid_rank);

    uint fork_ok = 0u;
    uint fork_rej = 0u;
    if (want_fork) {
        uint fslot = fork_base + fork_rank;
        if (fslot < cap) {
            fork_ok = 1u;
            soa_set_u32(frontiers_a, 0u,  fslot, cap, tid_base + tid_rank);
            soa_set_u32(frontiers_a, 1u,  fslot, cap, new_act_id);
            soa_set_u32(frontiers_a, 2u,  fslot, cap, s1.nb0);
            soa_set_u32(frontiers_a, 3u,  fslot, cap, ltime + 1u);
            soa_set_u32(frontiers_a, 4u,  fslot, cap, LAW_EXPLORE_FORK);
            soa_set_u32(frontiers_a, 5u,  fslot, cap, 2u); // WEAK_SPECULATIVE
            soa_set_u32(frontiers_a, 6u,  fslot, cap, 0u);
            soa_set_u32(frontiers_a, 7u,  fslot, cap, 0u);
            soa_set_f32(frontiers_a, 8u,  fslot, cap, new_energy * 0.65f);
            soa_set_f32(frontiers_a, 9u,  fslot, cap, clamp(new_unc + 0.15f, 0.1f, 1.0f));
            soa_set_f32(frontiers_a, 10u, fslot, cap, 1.25f);
            soa_set_f32(frontiers_a, 11u, fslot, cap, sal * 0.8f);
            for (uint d = 0u; d < 16u; ++d) {
                float pert = ((d & 1u) == 0u ? 0.12f : -0.12f);
                soa_set_f32(frontiers_a, 12u + d, fslot, cap, s1.z_next[d] + pert);
                soa_set_f32(frontiers_a, 28u + d, fslot, cap, h_new[(d + 1u) & 15u]);
            }
        } else {
            fork_rej = 1u;
        }
    }

    uint act_u = active ? 1u : 0u;
    simd_stat_add(&stats->transitions_completed, act_u);
    simd_stat_add(&stats->activations_published, act_u);
    simd_stat_add(&stats->hist_attn_ops, act_u);
    simd_stat_add(&stats->plasticity_ops, act_u);
    simd_stat_add(&stats->weak_forks_spawned, fork_ok);
    simd_stat_add(&stats->deferred_or_rejected, fork_rej);
    simd_stat_add(&stats->convergences, converged_hit);
    simd_stat_add(&stats->cross_shard_msgs, cross_shard);
}

// ============================================================================
// Stage 2 Kernel (--mapping 0): Hist Attn + Append + Plasticity + Fork
// ============================================================================
kernel void k_c_hist_attn_append_plasticity_fork(
    device const uint*         frontiers_b   [[buffer(0)]],
    device uint*               frontiers_a   [[buffer(1)]],
    device const uint*         inter_buf     [[buffer(2)]],
    device uint*               node_hist_act [[buffer(3)]],
    device const uint*         node_law      [[buffer(4)]],
    device const uint*         node_region   [[buffer(5)]],
    device float*              node_edge_w   [[buffer(6)]],
    device float*              node_elig     [[buffer(7)]],
    device float*              node_fatigue  [[buffer(8)]],
    device const RegionParams* regions       [[buffer(9)]],
    device CausalActRecord*    act_log       [[buffer(10)]],
    device DeviceControl*      ctrl          [[buffer(11)]],
    device DeviceStats*        stats         [[buffer(12)]],
    constant LaunchParams&     lp            [[buffer(13)]],
    uint idx                                 [[thread_position_in_grid]])
{
    if (ctrl->done_flag != 0u) return;
    uint comp = ctrl->compacted_count;
    uint step_lim = ctrl->step_limit;
    bool active = (idx < step_lim);
    bool copy_only = (!active && idx < comp);

    Stage1Out s1;
    if (active) {
        s1.next_node    = soa_u32(inter_buf, 0u, idx, lp.cap);
        s1.best_edge    = soa_u32(inter_buf, 1u, idx, lp.cap);
        s1.unmatched    = soa_u32(inter_buf, 2u, idx, lp.cap);
        s1.best_dist2   = soa_f32(inter_buf, 3u, idx, lp.cap);
        s1.resolve_conf = soa_f32(inter_buf, 4u, idx, lp.cap);
        s1.nb0          = soa_u32(inter_buf, 5u, idx, lp.cap);
        s1.nb1          = soa_u32(inter_buf, 6u, idx, lp.cap);
        for (uint d = 0u; d < 16u; ++d) {
            s1.z_next[d] = soa_f32(inter_buf, 7u + d, idx, lp.cap);
        }
    }

    run_stage2(idx, active, copy_only, s1,
               frontiers_b, frontiers_a, node_hist_act, node_law, node_region,
               node_edge_w, node_elig, node_fatigue, regions, act_log, ctrl, stats, lp);
}

// ============================================================================
// Fused Bulk SoA Kernel (--mapping 1): Stage 1 + Stage 2 Register-Resident!
// ============================================================================
kernel void k_c_fused_bulk_step(
    device const uint*         frontiers_b     [[buffer(0)]],
    device uint*               frontiers_a     [[buffer(1)]],
    device const half4*        node_z_h4       [[buffer(2)]],
    device const uint*         node_edge_dst   [[buffer(3)]],
    device float*              node_edge_w     [[buffer(4)]],
    device half4*              node_edge_dz_h4 [[buffer(5)]],
    device uint*               node_hist_act   [[buffer(6)]],
    device const uint*         node_law        [[buffer(7)]],
    device const uint*         node_region     [[buffer(8)]],
    device float*              node_elig       [[buffer(9)]],
    device float*              node_fatigue    [[buffer(10)]],
    device const RegionParams* regions         [[buffer(11)]],
    device CausalActRecord*    act_log         [[buffer(12)]],
    device DeviceControl*      ctrl            [[buffer(13)]],
    device DeviceStats*        stats           [[buffer(14)]],
    constant LaunchParams&     lp              [[buffer(15)]],
    uint idx                                   [[thread_position_in_grid]])
{
    if (ctrl->done_flag != 0u) return;
    uint comp = ctrl->compacted_count;
    uint step_lim = ctrl->step_limit;
    bool active = (idx < step_lim);
    bool copy_only = (!active && idx < comp);

    Stage1Out s1;
    uint unmatched_hit = 0u;
    if (active) {
        uint cur_node = soa_u32(frontiers_b, 2u, idx, lp.cap);
        uint ltime    = soa_u32(frontiers_b, 3u, idx, lp.cap);
        uint law      = soa_u32(frontiers_b, 4u, idx, lp.cap) & 3u;

        s1 = run_stage1(
            idx, lp.cap, lp.num_nodes, cur_node, ltime, law,
            frontiers_b, node_z_h4, node_edge_dst, node_edge_w, node_edge_dz_h4,
            node_region, node_elig, node_fatigue, regions);
        unmatched_hit = s1.unmatched;
    }

    uint act_u = active ? 1u : 0u;
    simd_stat_add(&stats->geom_predict_ops, act_u);
    simd_stat_add(&stats->soft_resolve_ops, act_u);
    simd_stat_add(&stats->unmatched_gaps, unmatched_hit);
    simd_stat_add(&stats->structural_commits, unmatched_hit);

    run_stage2(idx, active, copy_only, s1,
               frontiers_b, frontiers_a, node_hist_act, node_law, node_region,
               node_edge_w, node_elig, node_fatigue, regions, act_log, ctrl, stats, lp);
}
)MSL";

static void pack_frontiers_soa(const std::vector<FrontierRecord>& src, uint32_t* dst, uint32_t cap) {
    std::memset(dst, 0, size_t(SOA_PLANES) * cap * sizeof(uint32_t));
    auto set_u32 = [&](uint32_t plane, uint32_t idx, uint32_t v) { dst[size_t(plane) * cap + idx] = v; };
    auto set_f32 = [&](uint32_t plane, uint32_t idx, float v) {
        uint32_t u; std::memcpy(&u, &v, sizeof(u));
        dst[size_t(plane) * cap + idx] = u;
    };
    for (uint32_t i = 0; i < src.size() && i < cap; ++i) {
        const auto& fr = src[i];
        set_u32(0, i, fr.traj_id);
        set_u32(1, i, fr.head_act_id);
        set_u32(2, i, fr.cur_node_id);
        set_u32(3, i, fr.logical_time);
        set_u32(4, i, fr.law_class);
        set_u32(5, i, fr.status);
        set_u32(6, i, fr.branch_budget);
        set_u32(7, i, fr.steps_done);
        set_f32(8, i, fr.energy);
        set_f32(9, i, fr.uncertainty);
        set_f32(10, i, fr.cadence_dt);
        set_f32(11, i, fr.salience);
        for (uint32_t d = 0; d < GF_DIM; ++d) {
            set_f32(12 + d, i, fr.z_ctx[d]);
            set_f32(28 + d, i, fr.h_carry[d]);
        }
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        FixtureConfig cfg;
        int device_id = 0;
        bool free_run_flag = false;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto next_u32 = [&]() -> uint32_t {
                return (i + 1 < argc) ? uint32_t(std::strtoull(argv[++i], nullptr, 10)) : 0u;
            };
            auto next_i32 = [&]() -> int {
                return (i + 1 < argc) ? std::atoi(argv[++i]) : 0;
            };
            if (arg == "--nodes")            cfg.num_nodes = next_u32();
            else if (arg == "--frontiers")   cfg.num_frontiers = next_u32();
            else if (arg == "--transitions") cfg.target_transitions = next_u32();
            else if (arg == "--quantum")     cfg.steps_per_quantum = std::max(1u, next_u32());
            else if (arg == "--mapping")     cfg.mapping_mode = next_i32();
            else if (arg == "--device")      device_id = next_i32();
            else if (arg == "--free-run-ms") {
                uint32_t ms = next_u32();
                if (ms > 0u) {
                    cfg.free_run_silence = true;
                    cfg.free_run_ms = ms;
                    free_run_flag = true;
                }
            }
            else if (arg == "--seed")        cfg.seed = next_u32();
        }
        (void)free_run_flag;

        // Ensure max_act_log is large enough for init acts + ring buffer
        cfg.max_act_log = std::max(cfg.max_act_log, cfg.num_nodes * GF_HIST_SLOTS * 2u);
        CommonFixture fx = build_common_fixture(cfg);

        // Select Metal device
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        id<MTLDevice> device = nil;
        if (devices.count > 0) {
            NSUInteger idx = (device_id >= 0 && NSUInteger(device_id) < devices.count)
                           ? NSUInteger(device_id) : 0;
            device = devices[idx];
        } else {
            device = MTLCreateSystemDefaultDevice();
        }
        if (!device) {
            std::fprintf(stderr, "ERROR: No Metal device found.\n");
            return 1;
        }

        // Compile embedded MSL 3.0 library
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        NSString* srcStr = [NSString stringWithUTF8String:kMetalSource];
        id<MTLLibrary> lib = [device newLibraryWithSource:srcStr options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "ERROR: MSL compile failed: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return 1;
        }

        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                std::fprintf(stderr, "ERROR: Missing kernel %s\n", name);
                std::exit(1);
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                std::fprintf(stderr, "ERROR: PSO failed for %s: %s\n",
                             name, perr ? perr.localizedDescription.UTF8String : "unknown");
                std::exit(1);
            }
            return pso;
        };

        id<MTLComputePipelineState> pso_count   = make_pso("k_c_bucket_count");
        id<MTLComputePipelineState> pso_prefix  = make_pso("k_c_bucket_prefix");
        id<MTLComputePipelineState> pso_scatter = make_pso("k_c_bucket_scatter");
        id<MTLComputePipelineState> pso_stage1  = make_pso("k_c_bucket_and_predict_resolve");
        id<MTLComputePipelineState> pso_stage2  = make_pso("k_c_hist_attn_append_plasticity_fork");
        id<MTLComputePipelineState> pso_fused   = make_pso("k_c_fused_bulk_step");

        id<MTLCommandQueue> queue = [device newCommandQueue];

        // Dense SoA capacity (multiple of 32 for 128-byte coalesced alignment, 2x room for weak forks)
        uint32_t cap = std::max(cfg.num_frontiers * 2u, 1024u);
        cap = (cap + 31u) & ~31u;

        // Allocate shared-memory buffers
        const MTLResourceOptions resOpts = MTLResourceStorageModeShared;
        size_t sz_frontiers = size_t(SOA_PLANES) * cap * sizeof(uint32_t);
        size_t sz_inter     = size_t(INTER_PLANES) * cap * sizeof(uint32_t);
        size_t sz_node_z    = size_t(cfg.num_nodes) * GF_DIM * sizeof(uint16_t);
        size_t sz_edge_dst  = fx.node_edge_dst.size() * sizeof(uint32_t);
        size_t sz_edge_w    = fx.node_edge_w.size() * sizeof(float);
        size_t sz_edge_dz   = fx.node_edge_dz.size() * sizeof(uint16_t);
        size_t sz_hist_act  = fx.node_hist_act.size() * sizeof(uint32_t);
        size_t sz_node_law  = fx.node_law.size() * sizeof(uint32_t);
        size_t sz_node_reg  = fx.node_region.size() * sizeof(uint32_t);
        size_t sz_node_elig = fx.node_elig.size() * sizeof(float);
        size_t sz_node_fat  = fx.node_fatigue.size() * sizeof(float);
        size_t sz_regions   = fx.regions.size() * sizeof(RegionParams);
        size_t sz_act_log   = size_t(cfg.max_act_log) * sizeof(CausalActRecord);

        id<MTLBuffer> buf_fa       = [device newBufferWithLength:sz_frontiers options:resOpts];
        id<MTLBuffer> buf_fb       = [device newBufferWithLength:sz_frontiers options:resOpts];
        id<MTLBuffer> buf_inter    = [device newBufferWithLength:sz_inter     options:resOpts];
        id<MTLBuffer> buf_node_z   = [device newBufferWithLength:sz_node_z    options:resOpts];
        id<MTLBuffer> buf_edge_dst = [device newBufferWithLength:sz_edge_dst  options:resOpts];
        id<MTLBuffer> buf_edge_w   = [device newBufferWithLength:sz_edge_w    options:resOpts];
        id<MTLBuffer> buf_edge_dz  = [device newBufferWithLength:sz_edge_dz   options:resOpts];
        id<MTLBuffer> buf_hist_act = [device newBufferWithLength:sz_hist_act  options:resOpts];
        id<MTLBuffer> buf_node_law = [device newBufferWithLength:sz_node_law  options:resOpts];
        id<MTLBuffer> buf_node_reg = [device newBufferWithLength:sz_node_reg  options:resOpts];
        id<MTLBuffer> buf_elig     = [device newBufferWithLength:sz_node_elig options:resOpts];
        id<MTLBuffer> buf_fat      = [device newBufferWithLength:sz_node_fat  options:resOpts];
        id<MTLBuffer> buf_regions  = [device newBufferWithLength:sz_regions   options:resOpts];
        id<MTLBuffer> buf_act_log  = [device newBufferWithLength:sz_act_log   options:resOpts];
        id<MTLBuffer> buf_ctrl     = [device newBufferWithLength:sizeof(DeviceControl) options:resOpts];
        id<MTLBuffer> buf_stats    = [device newBufferWithLength:sizeof(DeviceStats)   options:resOpts];

        // Populate initial data
        pack_frontiers_soa(fx.init_frontiers, (uint32_t*)buf_fa.contents, cap);
        std::memset(buf_fb.contents, 0, sz_frontiers);
        std::memset(buf_inter.contents, 0, sz_inter);

        {
            uint16_t* nz = (uint16_t*)buf_node_z.contents;
            for (size_t i = 0; i < fx.node_z.size(); ++i) nz[i] = float_to_half_bits(fx.node_z[i]);
            uint16_t* edz = (uint16_t*)buf_edge_dz.contents;
            for (size_t i = 0; i < fx.node_edge_dz.size(); ++i) edz[i] = float_to_half_bits(fx.node_edge_dz[i]);
        }
        std::memcpy(buf_edge_dst.contents, fx.node_edge_dst.data(), sz_edge_dst);
        std::memcpy(buf_edge_w.contents,   fx.node_edge_w.data(),   sz_edge_w);
        std::memcpy(buf_hist_act.contents, fx.node_hist_act.data(), sz_hist_act);
        std::memcpy(buf_node_law.contents, fx.node_law.data(),      sz_node_law);
        std::memcpy(buf_node_reg.contents, fx.node_region.data(),   sz_node_reg);
        std::memcpy(buf_elig.contents,     fx.node_elig.data(),     sz_node_elig);
        std::memcpy(buf_fat.contents,      fx.node_fatigue.data(),  sz_node_fat);
        std::memcpy(buf_regions.contents,  fx.regions.data(),       sz_regions);
        std::memcpy(buf_act_log.contents,  fx.init_acts.data(),     fx.init_acts.size() * sizeof(CausalActRecord));

        DeviceControl* ctrl = (DeviceControl*)buf_ctrl.contents;
        std::memset(ctrl, 0, sizeof(DeviceControl));
        ctrl->next_active_count = cfg.num_frontiers;
        ctrl->act_write_cursor  = fx.init_act_count;
        ctrl->next_traj_id      = cfg.num_frontiers + 1u;

        DeviceStats* stats = (DeviceStats*)buf_stats.contents;
        std::memset(stats, 0, sizeof(DeviceStats));

        LaunchParams lp{};
        lp.num_nodes          = cfg.num_nodes;
        lp.cap                = cap;
        lp.max_act_log        = cfg.max_act_log;
        lp.target_transitions = cfg.target_transitions;
        lp.free_run_silence   = cfg.free_run_silence ? 1u : 0u;

        const uint64_t init_h2d_bytes =
            sz_frontiers + sz_node_z + sz_edge_dst + sz_edge_w + sz_edge_dz +
            sz_hist_act + sz_node_law + sz_node_reg + sz_node_elig + sz_node_fat +
            sz_regions + fx.init_acts.size() * sizeof(CausalActRecord) +
            sizeof(DeviceControl) + sizeof(DeviceStats);

        const uint32_t tg_size = 256u;
        const uint32_t num_tgs = (cap + tg_size - 1u) / tg_size;
        const MTLSize grid_tgs = MTLSizeMake(num_tgs, 1, 1);
        const MTLSize tg_dims  = MTLSizeMake(tg_size, 1, 1);
        const MTLSize one_tg   = MTLSizeMake(1, 1, 1);
        const MTLSize one_thr  = MTLSizeMake(32, 1, 1);

        auto encode_quantum = [&](id<MTLCommandBuffer> cb, uint32_t waves, uint64_t& launches) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t w = 0; w < waves; ++w) {
                // 1. Bucket count
                [enc setComputePipelineState:pso_count];
                [enc setBuffer:buf_fa   offset:0 atIndex:0];
                [enc setBuffer:buf_ctrl offset:0 atIndex:1];
                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_dims];

                // 2. Bucket prefix & budget gate
                [enc setComputePipelineState:pso_prefix];
                [enc setBuffer:buf_ctrl  offset:0 atIndex:0];
                [enc setBuffer:buf_stats offset:0 atIndex:1];
                [enc setBytes:&lp length:sizeof(lp) atIndex:2];
                [enc dispatchThreadgroups:one_tg threadsPerThreadgroup:one_thr];

                // 3. Bucket scatter (A -> B)
                [enc setComputePipelineState:pso_scatter];
                [enc setBuffer:buf_fa   offset:0 atIndex:0];
                [enc setBuffer:buf_fb   offset:0 atIndex:1];
                [enc setBuffer:buf_ctrl offset:0 atIndex:2];
                [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_dims];

                if (cfg.mapping_mode == 0) {
                    // 4a. Stage 1: predict + resolve
                    [enc setComputePipelineState:pso_stage1];
                    [enc setBuffer:buf_fb       offset:0 atIndex:0];
                    [enc setBuffer:buf_inter    offset:0 atIndex:1];
                    [enc setBuffer:buf_node_z   offset:0 atIndex:2];
                    [enc setBuffer:buf_edge_dst offset:0 atIndex:3];
                    [enc setBuffer:buf_edge_w   offset:0 atIndex:4];
                    [enc setBuffer:buf_edge_dz  offset:0 atIndex:5];
                    [enc setBuffer:buf_node_reg offset:0 atIndex:6];
                    [enc setBuffer:buf_elig     offset:0 atIndex:7];
                    [enc setBuffer:buf_fat      offset:0 atIndex:8];
                    [enc setBuffer:buf_regions  offset:0 atIndex:9];
                    [enc setBuffer:buf_ctrl     offset:0 atIndex:10];
                    [enc setBuffer:buf_stats    offset:0 atIndex:11];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:12];
                    [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_dims];

                    // 4b. Stage 2: hist attn + append + plasticity + fork
                    [enc setComputePipelineState:pso_stage2];
                    [enc setBuffer:buf_fb       offset:0 atIndex:0];
                    [enc setBuffer:buf_fa       offset:0 atIndex:1];
                    [enc setBuffer:buf_inter    offset:0 atIndex:2];
                    [enc setBuffer:buf_hist_act offset:0 atIndex:3];
                    [enc setBuffer:buf_node_law offset:0 atIndex:4];
                    [enc setBuffer:buf_node_reg offset:0 atIndex:5];
                    [enc setBuffer:buf_edge_w   offset:0 atIndex:6];
                    [enc setBuffer:buf_elig     offset:0 atIndex:7];
                    [enc setBuffer:buf_fat      offset:0 atIndex:8];
                    [enc setBuffer:buf_regions  offset:0 atIndex:9];
                    [enc setBuffer:buf_act_log  offset:0 atIndex:10];
                    [enc setBuffer:buf_ctrl     offset:0 atIndex:11];
                    [enc setBuffer:buf_stats    offset:0 atIndex:12];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:13];
                    [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_dims];

                    launches += 5u;
                } else {
                    // 4. Fused Stage 1 + Stage 2 (register-resident)
                    [enc setComputePipelineState:pso_fused];
                    [enc setBuffer:buf_fb       offset:0 atIndex:0];
                    [enc setBuffer:buf_fa       offset:0 atIndex:1];
                    [enc setBuffer:buf_node_z   offset:0 atIndex:2];
                    [enc setBuffer:buf_edge_dst offset:0 atIndex:3];
                    [enc setBuffer:buf_edge_w   offset:0 atIndex:4];
                    [enc setBuffer:buf_edge_dz  offset:0 atIndex:5];
                    [enc setBuffer:buf_hist_act offset:0 atIndex:6];
                    [enc setBuffer:buf_node_law offset:0 atIndex:7];
                    [enc setBuffer:buf_node_reg offset:0 atIndex:8];
                    [enc setBuffer:buf_elig     offset:0 atIndex:9];
                    [enc setBuffer:buf_fat      offset:0 atIndex:10];
                    [enc setBuffer:buf_regions  offset:0 atIndex:11];
                    [enc setBuffer:buf_act_log  offset:0 atIndex:12];
                    [enc setBuffer:buf_ctrl     offset:0 atIndex:13];
                    [enc setBuffer:buf_stats    offset:0 atIndex:14];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:15];
                    [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_dims];

                    launches += 4u;
                }
            }
            [enc endEncoding];
        };

        uint64_t kernel_launches = 0;
        uint64_t host_syncs = 0;
        double   host_wait_ms = 0.0;

        auto t0 = std::chrono::steady_clock::now();

        if (!cfg.free_run_silence) {
            // Matched finite work budget mode: batch quanta with minimal host syncs
            while (ctrl->done_flag == 0u && stats->transitions_completed.load() < cfg.target_transitions) {
                uint64_t done_now = stats->transitions_completed.load();
                uint64_t rem = (cfg.target_transitions > done_now)
                             ? (cfg.target_transitions - done_now) : 0u;
                uint64_t est_per_q = uint64_t(std::max(1u, cfg.num_frontiers)) * cfg.steps_per_quantum;
                uint64_t q_batch = std::max<uint64_t>(1u, std::min<uint64_t>(16u, (rem + est_per_q - 1u) / est_per_q));

                id<MTLCommandBuffer> last_cb = nil;
                for (uint64_t q = 0; q < q_batch; ++q) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    encode_quantum(cb, cfg.steps_per_quantum, kernel_launches);
                    [cb commit];
                    last_cb = cb;
                }
                auto w0 = std::chrono::steady_clock::now();
                [last_cb waitUntilCompleted];
                auto w1 = std::chrono::steady_clock::now();
                host_wait_ms += std::chrono::duration<double, std::milli>(w1 - w0).count();
                host_syncs++;
                if (stats->transitions_completed.load() == 0u) break; // safety guard
            }
        } else {
            // Free-running true silence (I_ext = 0) for free_run_ms using 2-deep pipelining
            id<MTLCommandBuffer> prev_cb = nil;
            while (true) {
                double elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                if (elapsed_ms >= double(cfg.free_run_ms)) break;

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                encode_quantum(cb, cfg.steps_per_quantum, kernel_launches);
                [cb commit];

                if (prev_cb) {
                    auto w0 = std::chrono::steady_clock::now();
                    [prev_cb waitUntilCompleted];
                    auto w1 = std::chrono::steady_clock::now();
                    host_wait_ms += std::chrono::duration<double, std::milli>(w1 - w0).count();
                    host_syncs++;
                }
                prev_cb = cb;
            }
            if (prev_cb) {
                auto w0 = std::chrono::steady_clock::now();
                [prev_cb waitUntilCompleted];
                auto w1 = std::chrono::steady_clock::now();
                host_wait_ms += std::chrono::duration<double, std::milli>(w1 - w0).count();
                host_syncs++;
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Health & causal link verification
        uint32_t* fa = (uint32_t*)buf_fa.contents;
        uint32_t final_act = std::min(ctrl->next_active_count, cap);
        double energy_sum = 0.0;
        uint32_t live_cnt = 0;
        bool finite_ok = true;

        for (uint32_t i = 0; i < final_act; ++i) {
            uint32_t st = fa[size_t(5) * cap + i];
            if (st == 0u) continue;
            float en; std::memcpy(&en, &fa[size_t(8) * cap + i], sizeof(float));
            if (!std::isfinite(en)) finite_ok = false;
            energy_sum += en;
            live_cnt++;
            for (uint32_t d = 0; d < GF_DIM; ++d) {
                float zv; std::memcpy(&zv, &fa[size_t(12 + d) * cap + i], sizeof(float));
                if (!std::isfinite(zv)) finite_ok = false;
            }
        }

        const CausalActRecord* acts = (const CausalActRecord*)buf_act_log.contents;
        uint32_t check_n = std::min<uint32_t>(4096u, ctrl->act_write_cursor);
        double pred_norm_sum = 0.0;
        bool causal_ok = true;
        uint32_t start_slot = (ctrl->act_write_cursor > check_n) ? (ctrl->act_write_cursor - check_n) : 0u;
        for (uint32_t k = 0; k < check_n; ++k) {
            uint32_t ridx = (start_slot + k) % cfg.max_act_log;
            const auto& r = acts[ridx];
            if (r.act_id == 0u || r.orig_node_id >= cfg.num_nodes || r.parent_act_id >= r.act_id) {
                causal_ok = false;
            }
            float pn2 = 0.0f;
            for (uint32_t o = 0; o < GF_D_OUT; ++o) {
                if (!std::isfinite(r.y_pred[o])) finite_ok = false;
                pn2 += r.y_pred[o] * r.y_pred[o];
            }
            pred_norm_sum += std::sqrt(pn2);
        }

        BenchmarkMetrics m;
        m.design               = "C_vectorized_dataflow";
        m.backend              = "metal";
        m.device_name          = device.name.UTF8String;
        m.mode                 = cfg.free_run_silence ? "free_run_silence" : "matched_budget";
        m.num_nodes            = cfg.num_nodes;
        m.num_frontiers        = cfg.num_frontiers;
        m.target_transitions   = cfg.free_run_silence ? 0u : cfg.target_transitions;
        m.steps_per_quantum    = cfg.steps_per_quantum;
        m.mapping_mode         = cfg.mapping_mode;

        m.wall_ms              = wall_ms;
        m.transitions_completed= stats->transitions_completed.load();
        m.activations_published= stats->activations_published.load();
        m.geom_predict_ops     = stats->geom_predict_ops.load();
        m.soft_resolve_ops     = stats->soft_resolve_ops.load();
        m.hist_attn_ops        = stats->hist_attn_ops.load();
        m.plasticity_ops       = stats->plasticity_ops.load();
        m.weak_forks_spawned   = stats->weak_forks_spawned.load();
        m.convergences         = stats->convergences.load();
        m.unmatched_gaps       = stats->unmatched_gaps.load();
        m.structural_commits   = stats->structural_commits.load();
        m.cross_shard_msgs     = stats->cross_shard_msgs.load();
        m.deferred_or_rejected = stats->deferred_or_rejected.load();

        m.physical_waves       = stats->physical_waves.load();
        m.kernel_launches      = kernel_launches;
        m.host_syncs           = host_syncs;
        m.h2d_bytes            = init_h2d_bytes;
        m.d2h_bytes            = sizeof(DeviceStats) + sizeof(DeviceControl) + size_t(check_n) * sizeof(CausalActRecord);
        m.host_wait_ms         = host_wait_ms;

        // Honest working-set bytes/transition:
        // Compaction (count 8B + scatter 320B) + Stage1 (frontier 160B + node 36B + 8 edges 640B + 2 nb 64B)
        // + Stage2 (6 hist 888B + append 148B + plasticity 24B + writeback 160B) = 2448 B (fused)
        // + 168 B intermediate packet R+W for multi-stage (--mapping 0) = 2616 B
        m.est_bytes_per_transition = (cfg.mapping_mode == 0) ? 2616.0 : 2448.0;
        m.mean_energy_end      = (live_cnt > 0u) ? (energy_sum / double(live_cnt)) : 0.0;
        m.mean_pred_norm       = (check_n > 0u) ? (pred_norm_sum / double(check_n)) : 0.0;
        m.finite_ok            = finite_ok;
        m.causal_links_ok      = causal_ok;

        print_metrics_json(m);
        return 0;
    }
}
