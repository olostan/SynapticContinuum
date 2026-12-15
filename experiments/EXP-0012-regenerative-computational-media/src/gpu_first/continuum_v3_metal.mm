// ============================================================================
// ContinuumGPU v3 (Design B + Design D Hybrid) — Apple Metal 3.0 Engine
// & Integrated 5-Phase Developmental Stress Probe
// ============================================================================
// Compile on Apple Silicon (M5 Pro):
//   clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation \
//           -Iexperiments/EXP-0012-regenerative-computational-media/src/gpu_first \
//           experiments/EXP-0012-regenerative-computational-media/src/gpu_first/continuum_v3_metal.mm \
//           -o continuum_v3_metal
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

#include "continuum_v3_contract.hpp"

using namespace so19::v3;

// Compile-time ABI verification against MSL 3.0 struct definitions
static_assert(sizeof(_Float16) == 2, "_Float16 must be 16-bit IEEE half");
static_assert(sizeof(MicroInstrV3) == 8, "MicroInstrV3 layout mismatch");
static_assert(sizeof(MicroProgramV3) == 160, "MicroProgramV3 layout mismatch");
static_assert(sizeof(CausalActRecordV3) == 192, "CausalActRecordV3 layout mismatch");
static_assert(sizeof(ColdSummaryV3) == 128, "ColdSummaryV3 layout mismatch");
static_assert(sizeof(FrontierV3) == 192, "FrontierV3 layout mismatch");
static_assert(sizeof(RegionParamsV3) == 48, "RegionParamsV3 layout mismatch");
static_assert(sizeof(SensoryEventV3) == 96, "SensoryEventV3 layout mismatch");
static_assert(sizeof(ControlDeltaV3) == 208, "ControlDeltaV3 layout mismatch");

enum V3CursorIdx : uint32_t {
    CUR_ACT       = 0u,
    CUR_COLD      = 1u,
    CUR_WEAK      = 2u,
    CUR_ARCH_READ = 3u,
    CUR_LAW_VER   = 4u,
    CUR_COUNT     = 8u
};

enum V3StatIdx : uint32_t {
    STAT_TRANSITIONS       = 0u,
    STAT_ACTIVATIONS       = 1u,
    STAT_COLD_WRITTEN      = 2u,
    STAT_NODES_SPROUTED    = 3u,
    STAT_NODES_PRUNED      = 4u,
    STAT_EDGES_REWIRED     = 5u,
    STAT_WEAK_FORKS        = 6u,
    STAT_CONVERGENCES      = 7u,
    STAT_RETRO_BRANCHES    = 8u,
    STAT_UNMATCHED_GAPS    = 9u,
    STAT_CROSS_TILE_MSGS   = 10u,
    STAT_DEFERRED_REJECTED = 11u,
    STAT_SENSORY_PERTURBED = 12u,
    STAT_OUTCOMES_GROUNDED = 13u,
    STAT_CUSTOM_PROG_EXECS = 14u,
    STAT_COUNT             = 16u
};

struct alignas(16) TileWaveParams {
    uint32_t num_nodes;
    uint32_t num_tiles;
    uint32_t num_frontiers;
    uint32_t spare_pool_size;
    uint32_t hot_act_cap;
    uint32_t cold_cap;
    uint32_t mailbox_cap;
    uint32_t steps_per_quantum;
    uint32_t silence_mode;
    uint32_t wave_seed;
    uint32_t _pad[2];
};

struct alignas(16) ArchiveParams {
    uint32_t hot_act_cap;
    uint32_t cold_cap;
    uint32_t watermark_lag;
    uint32_t max_batch;
    uint32_t stride;
    uint32_t _pad[3];
};

struct alignas(16) TelemetrySummaryDev {
    uint32_t active_nodes;
    uint32_t active_frontiers;
    uint32_t finite_ok;
    uint32_t sample_count;
    float    sum_energy;
    float    sum_pred_mse;
    float    sum_pred_norm;
    uint32_t _pad;
};

static const char* kMetalV3ShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint V3_DIM          = 16u;
constant uint V3_D_OUT        = 4u;
constant uint V3_D_MOD        = 6u;
constant uint V3_K_EDGES      = 8u;
constant uint V3_HIST_SLOTS   = 4u;
constant uint V3_NUM_REGIONS  = 8u;
constant uint V3_TILE_NODES   = 256u;
constant uint V3_MAX_PROGS    = 64u;
constant uint V3_MAX_PROG_LEN = 16u;
constant uint TILE_LOCAL_CAP  = 512u;

constant uint V3_ACT_OBSERVED     = 1u << 0;
constant uint V3_ACT_UNMATCHED    = 1u << 1;
constant uint V3_ACT_WEAK_FORK    = 1u << 2;
constant uint V3_ACT_CONVERGED    = 1u << 3;
constant uint V3_ACT_RETRO_BRANCH = 1u << 4;
constant uint V3_ACT_PINNED_RARE  = 1u << 5;
constant uint V3_ACT_GROUNDED     = 1u << 6;

constant uint V3_FREEZE_GEOM      = 1u << 0;
constant uint V3_FREEZE_EDGES     = 1u << 1;
constant uint V3_FREEZE_SPROUT    = 1u << 2;
constant uint V3_FREEZE_PRUNE     = 1u << 3;
constant uint V3_FREEZE_FORK      = 1u << 4;
constant uint V3_FREEZE_LAWS      = 1u << 5;

constant uint MOP_NOP          = 0u;
constant uint MOP_PREDICT_CTX  = 1u;
constant uint MOP_MOD_SCALE    = 2u;
constant uint MOP_SOFT_RESOLVE = 3u;
constant uint MOP_HIST_ATTN    = 4u;
constant uint MOP_EMIT_ACT     = 5u;
constant uint MOP_PLASTICITY   = 6u;
constant uint MOP_FORK_IF      = 7u;
constant uint MOP_RETRO_IF     = 8u;
constant uint MOP_SPROUT_IF    = 9u;
constant uint MOP_HALT         = 10u;

constant uint CTRL_NONE              = 0u;
constant uint CTRL_SET_MODULATION    = 1u;
constant uint CTRL_SET_FREEZE_MASK   = 2u;
constant uint CTRL_SWAP_MICROPROG    = 3u;
constant uint CTRL_SET_REGION_LAW    = 4u;
constant uint CTRL_SET_PLASTICITY_LR = 5u;

constant uint CUR_ACT       = 0u;
constant uint CUR_COLD      = 1u;
constant uint CUR_WEAK      = 2u;
constant uint CUR_ARCH_READ = 3u;
constant uint CUR_LAW_VER   = 4u;

constant uint STAT_TRANSITIONS       = 0u;
constant uint STAT_ACTIVATIONS       = 1u;
constant uint STAT_COLD_WRITTEN      = 2u;
constant uint STAT_NODES_SPROUTED    = 3u;
constant uint STAT_NODES_PRUNED      = 4u;
constant uint STAT_EDGES_REWIRED     = 5u;
constant uint STAT_WEAK_FORKS        = 6u;
constant uint STAT_CONVERGENCES      = 7u;
constant uint STAT_RETRO_BRANCHES    = 8u;
constant uint STAT_UNMATCHED_GAPS    = 9u;
constant uint STAT_CROSS_TILE_MSGS   = 10u;
constant uint STAT_DEFERRED_REJECTED = 11u;
constant uint STAT_SENSORY_PERTURBED = 12u;
constant uint STAT_OUTCOMES_GROUNDED = 13u;
constant uint STAT_CUSTOM_PROG_EXECS = 14u;
constant uint STAT_COUNT             = 16u;

struct MicroInstrV3 {
    uchar  opcode;
    uchar  dst;
    uchar  src_a;
    uchar  src_b;
    ushort imm16;
    ushort aux16;
};

struct MicroProgramV3 {
    uint         motif_id;
    uint         instr_count;
    uint         law_version;
    uint         program_hash;
    float        cadence_dt;
    float        fork_thresh;
    float        retro_thresh;
    float        lr_mult;
    MicroInstrV3 code[16];
};

// 192 bytes (explicit tail padding matching C++ alignas(16))
struct CausalActRecordV3 {
    uint  act_id;
    uint  parent_act_id;
    uint  orig_node_id;
    uint  traj_id;
    uint  logical_time;
    uint  flags;
    uint  corr_id;
    float credit_weight;
    float energy_snap;
    float pred_err_snap;
    float z_act[16];
    float y_pred[4];
    float y_h2[4];
    float y_outcome[4];
    float m_snap[6];
    uint  _pad[4];
};

struct ColdSummaryV3 {
    uint  orig_node_id;
    uint  act_id;
    uint  flags;
    float credit_weight;
    float z_geom[16];
    float y_outcome[4];
    float m_snap[6];
    uint  _pad[2];
};

struct FrontierV3 {
    uint  traj_id;
    uint  head_act_id;
    uint  parent_act_id;
    uint  cur_node_id;
    uint  logical_time;
    uint  prog_id;
    uint  status;
    uint  branch_budget;
    uint  steps_done;
    uint  pending_corr_id;
    float energy;
    float uncertainty;
    float salience;
    float last_err;
    float z_ctx[16];
    float h_carry[16];
    uint  _pad[2];
};

struct RegionParamsV3 {
    float mod_vec[6];
    float unmatched_thresh_sq;
    float plasticity_lr;
    uint  default_prog_id;
    uint  law_version;
    uint  freeze_mask;
    uint  _pad;
};

struct SensoryEventV3 {
    uint  corr_id;
    uint  target_tile;
    uint  is_rare_exception;
    uint  is_grounding;
    float z_obs[16];
    float y_obs[4];
};

struct ControlDeltaV3 {
    uint           op;
    uint           target_region;
    uint           target_prog;
    uint           mask_or_flag;
    float          values[6];
    float          scalar_param;
    uint           _pad;
    MicroProgramV3 custom_prog;
};

struct TileWaveParams {
    uint num_nodes;
    uint num_tiles;
    uint num_frontiers;
    uint spare_pool_size;
    uint hot_act_cap;
    uint cold_cap;
    uint mailbox_cap;
    uint steps_per_quantum;
    uint silence_mode;
    uint wave_seed;
    uint _pad[2];
};

struct ArchiveParams {
    uint hot_act_cap;
    uint cold_cap;
    uint watermark_lag;
    uint max_batch;
    uint stride;
    uint _pad[3];
};

struct TelemetrySummaryDev {
    uint  active_nodes;
    uint  active_frontiers;
    uint  finite_ok;
    uint  sample_count;
    float sum_energy;
    float sum_pred_mse;
    float sum_pred_norm;
    uint  _pad;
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

inline void normalize16(thread float z[16]) {
    float n2 = 0.0f;
    for (uint d = 0u; d < V3_DIM; ++d) n2 += z[d] * z[d];
    float inv = rsqrt(n2 + 1e-6f);
    for (uint d = 0u; d < V3_DIM; ++d) z[d] *= inv;
}

inline void predict_ctx_fn(
    thread const FrontierV3& fr,
    thread const float z_u[16],
    thread const RegionParamsV3& rp,
    uint law_mode,
    float alpha,
    uint rng_base,
    thread float z_next[16])
{
    const float gain    = rp.mod_vec[0];
    const float inhibit = rp.mod_vec[1];
    const float tempo   = rp.mod_vec[2];
    const float nov_b   = rp.mod_vec[5];
    const float w_c     = clamp(alpha, 0.15f, 0.85f);
    const float w_u     = (1.0f - w_c) * 0.65f;
    const float w_h     = (1.0f - w_c) * 0.35f;

    for (uint d = 0u; d < V3_DIM; ++d) {
        float c  = fr.z_ctx[d];
        float h  = fr.h_carry[d];
        float zu = z_u[d];
        float v  = 0.0f;
        if (law_mode == 0u) {
            v = (w_c * c + w_u * zu + w_h * h) * gain - 0.08f * inhibit * h;
        } else if (law_mode == 1u) {
            v = (0.35f * c + 0.25f * zu + 0.40f * h) * gain;
        } else if (law_mode == 2u) {
            float rot = fr.z_ctx[(d + 5u) & 15u] - fr.h_carry[(d + 11u) & 15u];
            float jitter = (float(fast_hash32(rng_base + d) & 1023u) * (1.0f / 512.0f) - 1.0f);
            v = 0.45f * c + 0.25f * zu + 0.22f * nov_b * rot + 0.14f * fr.uncertainty * jitter;
        } else {
            v = (0.25f * c + 0.50f * zu + 0.25f * h) * (1.0f - 0.15f * inhibit);
        }
        v *= (0.75f + 0.25f * tempo);
        z_next[d] = v;
    }
    normalize16(z_next);
}

inline void soft_resolve_fn(
    uint u,
    uint lu,
    uint tile_base,
    uint tile_len,
    uint rng_base,
    thread const float z_u[16],
    thread const float z_next[16],
    threadgroup half        s_node_z[V3_TILE_NODES][V3_DIM],
    threadgroup float       s_node_fatigue[V3_TILE_NODES],
    threadgroup atomic_uint s_node_active[V3_TILE_NODES],
    device const half*      node_z,
    device const uint*      node_edge_dst,
    device const float*     node_edge_w,
    device const float*     node_edge_dz,
    device const float*     node_fatigue,
    thread uint&  best_node,
    thread float& best_dist2,
    thread uint&  second_node,
    thread uint&  near_node_0,
    thread uint&  near_node_1,
    thread uint&  weak_edge_idx)
{
    best_node     = u;
    float best_sc = -1e30f;
    best_dist2    = 1e30f;
    second_node   = u;
    float sec_sc  = -1e30f;
    weak_edge_idx = 0u;
    float weak_w  = 1e30f;

    const ulong edge_base = ulong(u) * V3_K_EDGES;
    for (uint e = 0u; e < V3_K_EDGES; ++e) {
        uint dst = node_edge_dst[edge_base + e];
        float w  = node_edge_w[edge_base + e];
        if (w < weak_w) {
            weak_w = w;
            weak_edge_idx = e;
        }
        const bool in_tile = (dst >= tile_base && dst < tile_base + tile_len);
        const uint d_lu = in_tile ? (dst - tile_base) : 0u;
        if (in_tile && atomic_load_explicit(&s_node_active[d_lu], memory_order_relaxed) == 0u) {
            continue;
        }
        device const float* dz_ptr = node_edge_dz + (edge_base + e) * V3_DIM;
        float dist2 = 0.0f;
        for (uint d = 0u; d < V3_DIM; ++d) {
            float zd = in_tile ? float(s_node_z[d_lu][d]) : float(node_z[ulong(dst) * V3_DIM + d]);
            float pred_d = z_u[d] + dz_ptr[d];
            float diff = z_next[d] - (0.65f * zd + 0.35f * pred_d);
            dist2 += diff * diff;
        }
        float fat = in_tile ? s_node_fatigue[d_lu] : node_fatigue[dst];
        float sc = w - 0.55f * dist2 - 0.85f * fat;
        if (sc > best_sc) {
            sec_sc = best_sc; second_node = best_node;
            best_sc = sc;     best_node = dst; best_dist2 = dist2;
        } else if (sc > sec_sc && dst != best_node) {
            sec_sc = sc;      second_node = dst;
        }
    }

    near_node_0 = tile_base + ((lu + 1u) % tile_len);
    near_node_1 = tile_base + ((lu + 7u) % tile_len);
    float near_d0 = 1e30f;
    float near_d1 = 1e30f;
    const uint stride = 1u + (rng_base & 15u);

    for (uint p = 0u; p < 8u; ++p) {
        uint p_lu = (lu + 1u + p * stride) % tile_len;
        if (p_lu == lu) continue;
        if (atomic_load_explicit(&s_node_active[p_lu], memory_order_relaxed) == 0u) continue;
        float dist2 = 0.0f;
        for (uint d = 0u; d < V3_DIM; ++d) {
            float diff = z_next[d] - float(s_node_z[p_lu][d]);
            dist2 += diff * diff;
        }
        uint cand = tile_base + p_lu;
        if (dist2 < near_d0) {
            near_d1 = near_d0; near_node_1 = near_node_0;
            near_d0 = dist2;   near_node_0 = cand;
        } else if (dist2 < near_d1) {
            near_d1 = dist2;   near_node_1 = cand;
        }
        float sc = 0.72f - 0.55f * dist2 - 0.85f * s_node_fatigue[p_lu];
        if (sc > best_sc) {
            sec_sc = best_sc; second_node = best_node;
            best_sc = sc;     best_node = cand; best_dist2 = dist2;
        } else if (sc > sec_sc && cand != best_node) {
            sec_sc = sc;      second_node = cand;
        }
    }
}

inline void hist_attn_fn(
    uint u,
    uint near_node_0,
    uint near_node_1,
    thread const FrontierV3& fr,
    thread const float z_next[16],
    uint hot_act_cap,
    uint cold_cap,
    uint cold_count,
    device const uint*            node_hist_act,
    device const CausalActRecordV3* hot_acts,
    device const ColdSummaryV3*   cold_summaries,
    thread float y_pred[4],
    thread float y_h2[4],
    thread float z_hist[16],
    thread bool& converged,
    thread float& pred_err_est)
{
    uint hist_slots[6];
    for (uint h = 0u; h < V3_HIST_SLOTS; ++h) {
        hist_slots[h] = node_hist_act[ulong(u) * V3_HIST_SLOTS + h];
    }
    hist_slots[4] = node_hist_act[ulong(near_node_0) * V3_HIST_SLOTS + 0u];
    hist_slots[5] = node_hist_act[ulong(near_node_1) * V3_HIST_SLOTS + 0u];

    for (uint o = 0u; o < V3_D_OUT; ++o) { y_pred[o] = 0.0f; y_h2[o] = 0.0f; }
    for (uint d = 0u; d < V3_DIM; ++d) z_hist[d] = 0.0f;

    float w_sum = 1e-5f;
    converged = false;
    float best_hist_sim = -1e9f;
    float ref_y[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < 6u; ++k) {
        uint slot = hist_slots[k] % hot_act_cap;
        CausalActRecordV3 rec = hot_acts[slot];
        if (rec.act_id == 0u) continue;
        float sim = 0.0f;
        for (uint d = 0u; d < V3_DIM; ++d) sim += z_next[d] * rec.z_act[d];
        bool shared_anc = (rec.traj_id == fr.traj_id) ||
                          (rec.act_id == fr.head_act_id) ||
                          (rec.parent_act_id == fr.head_act_id);
        if (!shared_anc && rec.orig_node_id == u && sim > 0.965f) {
            converged = true;
        }
        float logit = clamp(sim * 2.5f + (shared_anc ? 0.35f : 0.0f) + (k < 4u ? 0.15f : 0.0f), -8.0f, 8.0f);
        float aw = exp(logit) * max(0.1f, rec.credit_weight);
        w_sum += aw;
        bool use_outcome = ((rec.flags & V3_ACT_GROUNDED) != 0u) || ((rec.flags & V3_ACT_OBSERVED) != 0u);
        for (uint o = 0u; o < V3_D_OUT; ++o) {
            float yv = use_outcome ? rec.y_outcome[o] : rec.y_pred[o];
            y_pred[o] += aw * yv;
            y_h2[o]   += aw * rec.y_h2[o];
        }
        for (uint d = 0u; d < V3_DIM; ++d) z_hist[d] += aw * rec.z_act[d];
        if (sim > best_hist_sim) {
            best_hist_sim = sim;
            for (uint o = 0u; o < V3_D_OUT; ++o) {
                ref_y[o] = use_outcome ? rec.y_outcome[o] : rec.y_pred[o];
            }
        }
    }

    // ColdSummaryV3 fallback when archival has populated cold summaries
    if (cold_count > 0u) {
        uint c_avail = min(cold_count, cold_cap);
        uint c_idx = (u * 2654435761u) % c_avail;
        ColdSummaryV3 cs = cold_summaries[c_idx];
        if (cs.act_id != 0u) {
            float sim = 0.0f;
            for (uint d = 0u; d < V3_DIM; ++d) sim += z_next[d] * cs.z_geom[d];
            if (cs.orig_node_id == u || sim > 0.25f) {
                float aw = exp(clamp(sim * 2.2f, -6.0f, 6.0f)) * max(0.1f, cs.credit_weight) * 0.65f;
                w_sum += aw;
                for (uint o = 0u; o < V3_D_OUT; ++o) {
                    y_pred[o] += aw * cs.y_outcome[o];
                    y_h2[o]   += aw * (cs.y_outcome[(o + 1u) & 3u] * 0.8f);
                }
                for (uint d = 0u; d < V3_DIM; ++d) z_hist[d] += aw * cs.z_geom[d];
            }
        }
    }

    float inv_w = 1.0f / w_sum;
    float mse_surprise = 0.0f;
    for (uint o = 0u; o < V3_D_OUT; ++o) {
        float y_hist_o = y_pred[o] * inv_w;
        float geom_y   = tanh(z_next[o] * 0.7f + z_next[o + 4u] * 0.3f);
        float geom_h2  = z_next[o + 8u] * 0.6f + z_next[o + 12u] * 0.4f;
        y_pred[o] = tanh(0.75f * y_hist_o + 0.25f * geom_y);
        y_h2[o]   = tanh(0.70f * (y_h2[o] * inv_w) + 0.30f * geom_h2);
        float d_hist = geom_y - y_hist_o;
        float d_ref  = y_pred[o] - ref_y[o];
        mse_surprise += 0.65f * (d_hist * d_hist) + 0.35f * (d_ref * d_ref);
    }
    for (uint d = 0u; d < V3_DIM; ++d) z_hist[d] *= inv_w;
    pred_err_est = sqrt(mse_surprise * 0.25f + 1e-6f);
}

inline void sprout_and_prune_fn(
    uint u,
    uint lu,
    uint tile_base,
    uint tile_len,
    uint rng_base,
    uint freeze_mask,
    float best_dist2,
    float unmatched_thresh_sq,
    uint near_node_0,
    uint near_node_1,
    uint weak_edge_idx,
    thread const float z_u[16],
    thread const float z_next[16],
    threadgroup half        s_node_z[V3_TILE_NODES][V3_DIM],
    threadgroup float       s_node_elig[V3_TILE_NODES],
    threadgroup float       s_node_fatigue[V3_TILE_NODES],
    threadgroup atomic_uint s_node_active[V3_TILE_NODES],
    threadgroup atomic_uint s_dirty[V3_TILE_NODES / 32u],
    threadgroup atomic_uint& s_active_count,
    threadgroup atomic_uint s_stats[STAT_COUNT],
    device uint*  node_edge_dst,
    device float* node_edge_w,
    device float* node_edge_dz,
    thread uint&  best_node,
    thread uint&  act_flags)
{
    if (best_dist2 > unmatched_thresh_sq) {
        act_flags |= V3_ACT_UNMATCHED;
        atomic_fetch_add_explicit(&s_stats[STAT_UNMATCHED_GAPS], 1u, memory_order_relaxed);

        uint sprout_dst = (near_node_0 != u) ? near_node_0 : best_node;
        bool sprouted = false;

        if ((freeze_mask & V3_FREEZE_SPROUT) == 0u) {
            uint start_l = 192u + (rng_base & 63u);
            for (uint probe = 0u; probe < tile_len; ++probe) {
                uint cand_l = (start_l + probe) % tile_len;
                uint expected = 0u;
                if (atomic_compare_exchange_weak_explicit(&s_node_active[cand_l], &expected, 1u,
                                                          memory_order_relaxed, memory_order_relaxed))
                {
                    for (uint d = 0u; d < V3_DIM; ++d) {
                        s_node_z[cand_l][d] = half(z_next[d]);
                    }
                    s_node_elig[cand_l]    = 0.55f;
                    s_node_fatigue[cand_l] = 0.05f;
                    atomic_fetch_or_explicit(&s_dirty[cand_l >> 5u], 1u << (cand_l & 31u), memory_order_relaxed);
                    atomic_fetch_add_explicit(&s_active_count, 1u, memory_order_relaxed);

                    uint new_gnode = tile_base + cand_l;
                    ulong new_eb = ulong(new_gnode) * V3_K_EDGES;
                    for (uint e = 0u; e < V3_K_EDGES; ++e) {
                        uint edst = (e == 0u) ? u :
                                    (e == 1u) ? near_node_0 :
                                    (e == 2u) ? near_node_1 :
                                    (tile_base + ((cand_l + 3u + e * 17u) % 192u));
                        node_edge_dst[new_eb + e] = edst;
                        node_edge_w[new_eb + e]   = 0.55f;
                        device float* dzp = node_edge_dz + (new_eb + e) * V3_DIM;
                        for (uint d = 0u; d < V3_DIM; ++d) {
                            dzp[d] = (z_u[d] - z_next[d]) * 0.50f;
                        }
                    }

                    sprout_dst = new_gnode;
                    sprouted = true;
                    atomic_fetch_add_explicit(&s_stats[STAT_NODES_SPROUTED], 1u, memory_order_relaxed);
                    break;
                }
            }
        }

        if ((freeze_mask & V3_FREEZE_EDGES) == 0u) {
            ulong edge_base = ulong(u) * V3_K_EDGES;
            node_edge_dst[edge_base + weak_edge_idx] = sprout_dst;
            node_edge_w[edge_base + weak_edge_idx]   = sprouted ? 0.65f : 0.55f;
            device float* dz_ptr = node_edge_dz + (edge_base + weak_edge_idx) * V3_DIM;
            for (uint d = 0u; d < V3_DIM; ++d) {
                dz_ptr[d] = (z_next[d] - z_u[d]) * 0.85f;
            }
            best_node = sprout_dst;
            atomic_fetch_add_explicit(&s_stats[STAT_EDGES_REWIRED], 1u, memory_order_relaxed);
        }
    }

    // Tile > 90% full (> 230 of 256 active) -> prune a fatigued low-eligibility node
    if ((freeze_mask & V3_FREEZE_PRUNE) == 0u &&
        atomic_load_explicit(&s_active_count, memory_order_relaxed) > 230u)
    {
        uint best_cand = 0xFFFFFFFFu;
        float worst_score = 1e9f;
        uint start_p = (rng_base >> 4u) % tile_len;
        for (uint k = 0u; k < 16u; ++k) {
            uint cl = (start_p + k * 13u) % tile_len;
            if (cl == lu) continue;
            uint cg = tile_base + cl;
            if (cg == best_node || cg == near_node_0) continue;
            if (atomic_load_explicit(&s_node_active[cl], memory_order_relaxed) == 0u) continue;
            float sc = s_node_elig[cl] - s_node_fatigue[cl];
            if (sc < worst_score) {
                worst_score = sc;
                best_cand = cl;
            }
        }
        if (best_cand != 0xFFFFFFFFu) {
            uint expected = 1u;
            if (atomic_compare_exchange_weak_explicit(&s_node_active[best_cand], &expected, 0u,
                                                      memory_order_relaxed, memory_order_relaxed))
            {
                atomic_fetch_sub_explicit(&s_active_count, 1u, memory_order_relaxed);
                atomic_fetch_or_explicit(&s_dirty[best_cand >> 5u], 1u << (best_cand & 31u), memory_order_relaxed);
                atomic_fetch_add_explicit(&s_stats[STAT_NODES_PRUNED], 1u, memory_order_relaxed);
            }
        }
    }
}

inline uint emit_act_fn(
    uint u,
    thread const FrontierV3& fr,
    thread const RegionParamsV3& rp,
    uint act_flags,
    float pred_err_est,
    thread const float z_next[16],
    thread const float y_pred[4],
    thread const float y_h2[4],
    uint hot_act_cap,
    device atomic_uint*     cursors,
    device CausalActRecordV3* hot_acts,
    device uint*            node_hist_act,
    threadgroup atomic_uint s_stats[STAT_COUNT])
{
    uint act_idx  = atomic_fetch_add_explicit(&cursors[CUR_ACT], 1u, memory_order_relaxed);
    uint act_slot = act_idx % hot_act_cap;
    // Protect V3_ACT_PINNED_RARE records in hot ring
    if ((hot_acts[act_slot].flags & V3_ACT_PINNED_RARE) != 0u) {
        act_idx  = atomic_fetch_add_explicit(&cursors[CUR_ACT], 1u, memory_order_relaxed);
        act_slot = act_idx % hot_act_cap;
    }
    uint new_act_id = act_idx + 1u;

    CausalActRecordV3 out_rec;
    out_rec.act_id        = new_act_id;
    out_rec.parent_act_id = fr.head_act_id;
    out_rec.orig_node_id  = u;
    out_rec.traj_id       = fr.traj_id;
    out_rec.logical_time  = fr.logical_time + 1u;
    uint st_flag = (fr.status == 2u) ? V3_ACT_WEAK_FORK :
                   (fr.status == 3u) ? V3_ACT_RETRO_BRANCH : 0u;
    out_rec.flags         = act_flags | st_flag;
    out_rec.corr_id       = fr.pending_corr_id;
    out_rec.credit_weight = clamp(0.5f + 0.5f * fr.salience, 0.1f, 1.5f);
    out_rec.energy_snap   = fr.energy;
    out_rec.pred_err_snap = pred_err_est;
    for (uint d = 0u; d < V3_DIM; ++d) out_rec.z_act[d] = z_next[d];
    for (uint o = 0u; o < V3_D_OUT; ++o) {
        out_rec.y_pred[o]    = y_pred[o];
        out_rec.y_h2[o]      = y_h2[o];
        out_rec.y_outcome[o] = y_pred[o];
    }
    for (uint m = 0u; m < V3_D_MOD; ++m) out_rec.m_snap[m] = rp.mod_vec[m];
    out_rec._pad[0] = 0u; out_rec._pad[1] = 0u; out_rec._pad[2] = 0u; out_rec._pad[3] = 0u;

    hot_acts[act_slot] = out_rec;
    node_hist_act[ulong(u) * V3_HIST_SLOTS + (new_act_id & (V3_HIST_SLOTS - 1u))] = act_slot;
    atomic_fetch_add_explicit(&s_stats[STAT_ACTIVATIONS], 1u, memory_order_relaxed);
    return new_act_id;
}

inline void plasticity_fn(
    uint lu,
    thread const FrontierV3& fr,
    thread const RegionParamsV3& rp,
    float lr_mult,
    thread const float z_u[16],
    thread const float z_next[16],
    threadgroup half        s_node_z[V3_TILE_NODES][V3_DIM],
    threadgroup float       s_node_elig[V3_TILE_NODES],
    threadgroup float       s_node_fatigue[V3_TILE_NODES],
    threadgroup atomic_uint s_dirty[V3_TILE_NODES / 32u])
{
    float eff_lr = rp.plasticity_lr * rp.mod_vec[3] * lr_mult;
    if ((rp.freeze_mask & V3_FREEZE_GEOM) == 0u && eff_lr > 0.0f) {
        float n2 = 0.0f;
        float z_upd[16];
        for (uint d = 0u; d < V3_DIM; ++d) {
            float v = z_u[d] + eff_lr * (z_next[d] - z_u[d]);
            z_upd[d] = v;
            n2 += v * v;
        }
        float inv_u = rsqrt(n2 + 1e-6f);
        for (uint d = 0u; d < V3_DIM; ++d) {
            s_node_z[lu][d] = half(z_upd[d] * inv_u);
        }
        s_node_elig[lu]    = min(1.0f, s_node_elig[lu] * 0.92f + 0.08f * fr.salience);
        s_node_fatigue[lu] = min(1.35f, s_node_fatigue[lu] * 0.88f + 0.18f);
        atomic_fetch_or_explicit(&s_dirty[lu >> 5u], 1u << (lu & 31u), memory_order_relaxed);
    }
}

inline void spawn_child_frontier(
    constant TileWaveParams& P,
    uint tile_id,
    uint step,
    uint Q,
    uint nxt_s,
    uint new_act_id,
    uint child_status,
    uint child_node,
    uint child_parent_act,
    thread const FrontierV3& fr,
    thread const float child_z[16],
    device FrontierV3*      frontiers,
    device atomic_uint*     frontier_state,
    device atomic_uint*     cursors,
    device uint*            nxt_mb_data,
    device atomic_uint*     nxt_mb_count,
    threadgroup uint        s_active_list[2][TILE_LOCAL_CAP],
    threadgroup atomic_uint s_active_cnt[2],
    threadgroup atomic_uint s_stats[STAT_COUNT])
{
    if (P.spare_pool_size == 0u || child_node >= P.num_nodes) return;
    uint w_off = atomic_fetch_add_explicit(&cursors[CUR_WEAK], 1u, memory_order_relaxed) % P.spare_pool_size;
    uint w_fid = P.num_frontiers + w_off;
    uint expected = 0u;
    if (!atomic_compare_exchange_weak_explicit(&frontier_state[w_fid], &expected, child_status,
                                               memory_order_relaxed, memory_order_relaxed))
    {
        return;
    }

    FrontierV3 cfr = fr;
    cfr.traj_id         = (fr.traj_id ^ (new_act_id * 1664525u) ^ (child_status * 97u)) | 1u;
    cfr.head_act_id     = (child_status == 3u && child_parent_act != 0u) ? child_parent_act : new_act_id;
    cfr.parent_act_id   = child_parent_act;
    cfr.cur_node_id     = child_node;
    cfr.status          = child_status;
    cfr.branch_budget   = 0u;
    cfr.steps_done      = 0u;
    cfr.pending_corr_id = 0u;
    cfr.energy          = clamp(fr.energy * 0.85f, 0.55f, 0.90f);
    for (uint d = 0u; d < V3_DIM; ++d) cfr.z_ctx[d] = child_z[d];
    frontiers[w_fid] = cfr;

    if (child_status == 2u) {
        atomic_fetch_add_explicit(&s_stats[STAT_WEAK_FORKS], 1u, memory_order_relaxed);
    } else if (child_status == 3u) {
        atomic_fetch_add_explicit(&s_stats[STAT_RETRO_BRANCHES], 1u, memory_order_relaxed);
    }

    uint c_tile = child_node / V3_TILE_NODES;
    if (c_tile == tile_id && (step + 1u) < Q) {
        uint pos = atomic_fetch_add_explicit(&s_active_cnt[nxt_s], 1u, memory_order_relaxed);
        if (pos < TILE_LOCAL_CAP) {
            s_active_list[nxt_s][pos] = w_fid;
            return;
        }
    }
    if (c_tile != tile_id) {
        atomic_fetch_add_explicit(&s_stats[STAT_CROSS_TILE_MSGS], 1u, memory_order_relaxed);
    }
    if (!push_global_mailbox(nxt_mb_data, nxt_mb_count, c_tile, P.mailbox_cap, w_fid)) {
        atomic_fetch_add_explicit(&s_stats[STAT_DEFERRED_REJECTED], 1u, memory_order_relaxed);
        frontiers[w_fid].status = 0u;
        atomic_store_explicit(&frontier_state[w_fid], 0u, memory_order_relaxed);
    }
}

// ============================================================================
// Kernel 1: Design B + Design D Spatially Tiled Wave Execution
// ============================================================================
kernel void k_v3_tile_wave(
    constant TileWaveParams&  P              [[buffer(0)]],
    constant uint&            cur_buf        [[buffer(1)]],
    device half*              node_z         [[buffer(2)]],
    device uchar*             node_active    [[buffer(3)]],
    device uint*              node_edge_dst  [[buffer(4)]],
    device float*             node_edge_w    [[buffer(5)]],
    device float*             node_edge_dz   [[buffer(6)]],
    device uint*              node_hist_act  [[buffer(7)]],
    device const uint*        node_region    [[buffer(8)]],
    device float*             node_elig      [[buffer(9)]],
    device float*             node_fatigue   [[buffer(10)]],
    device atomic_uint*       node_visits    [[buffer(11)]],
    device const RegionParamsV3* regions     [[buffer(12)]],
    device const MicroProgramV3* progs       [[buffer(13)]],
    device FrontierV3*        frontiers      [[buffer(14)]],
    device atomic_uint*       frontier_state [[buffer(15)]],
    device CausalActRecordV3* hot_acts       [[buffer(16)]],
    device const ColdSummaryV3* cold_summaries [[buffer(17)]],
    device uint*              mb_data_0      [[buffer(18)]],
    device uint*              mb_data_1      [[buffer(19)]],
    device atomic_uint*       mb_count_0     [[buffer(20)]],
    device atomic_uint*       mb_count_1     [[buffer(21)]],
    device atomic_uint*       cursors        [[buffer(22)]],
    device atomic_uint*       stats          [[buffer(23)]],
    uint                      tile_id        [[threadgroup_position_in_grid]],
    uint                      tid            [[thread_position_in_threadgroup]],
    uint                      bdim           [[threads_per_threadgroup]])
{
    if (tile_id >= P.num_tiles) return;

    device uint*        cur_mb_data  = (cur_buf == 0u) ? mb_data_0  : mb_data_1;
    device uint*        nxt_mb_data  = (cur_buf == 0u) ? mb_data_1  : mb_data_0;
    device atomic_uint* cur_mb_count = (cur_buf == 0u) ? mb_count_0 : mb_count_1;
    device atomic_uint* nxt_mb_count = (cur_buf == 0u) ? mb_count_1 : mb_count_0;

    // Threadgroup SRAM (~15.7 KB total, well within 32 KB Metal limit)
    threadgroup half        s_node_z[V3_TILE_NODES][V3_DIM];
    threadgroup float       s_node_elig[V3_TILE_NODES];
    threadgroup float       s_node_fatigue[V3_TILE_NODES];
    threadgroup uchar       s_node_region[V3_TILE_NODES];
    threadgroup atomic_uint s_node_active[V3_TILE_NODES];
    threadgroup atomic_uint s_dirty[V3_TILE_NODES / 32u];

    threadgroup uint        s_active_list[2][TILE_LOCAL_CAP];
    threadgroup atomic_uint s_active_cnt[2];
    threadgroup atomic_uint s_active_count;
    threadgroup uint        s_in_count;
    threadgroup atomic_uint s_stats[STAT_COUNT];

    if (tid == 0u) {
        uint cnt = atomic_load_explicit(&cur_mb_count[tile_id], memory_order_relaxed);
        s_in_count = min(cnt, P.mailbox_cap);
        atomic_store_explicit(&s_active_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_in_count == 0u) return;

    const uint tile_base = tile_id * V3_TILE_NODES;
    const uint tile_len  = min(V3_TILE_NODES, P.num_nodes - tile_base);

    // Cooperative load into threadgroup SRAM
    for (uint lu = tid; lu < tile_len; lu += bdim) {
        uint gnode = tile_base + lu;
        device const half* src_z = node_z + ulong(gnode) * V3_DIM;
        for (uint d = 0u; d < V3_DIM; ++d) {
            s_node_z[lu][d] = src_z[d];
        }
        s_node_elig[lu]    = node_elig[gnode];
        s_node_fatigue[lu] = node_fatigue[gnode] * 0.92f;
        s_node_region[lu]  = uchar(node_region[gnode] % V3_NUM_REGIONS);
        uint act_b = uint(node_active[gnode] != 0u ? 1u : 0u);
        atomic_store_explicit(&s_node_active[lu], act_b, memory_order_relaxed);
        if (act_b != 0u) {
            atomic_fetch_add_explicit(&s_active_count, 1u, memory_order_relaxed);
        }
    }
    if (tid < (V3_TILE_NODES / 32u)) {
        atomic_store_explicit(&s_dirty[tid], 0u, memory_order_relaxed);
    }
    if (tid < STAT_COUNT) {
        atomic_store_explicit(&s_stats[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint Q = P.steps_per_quantum;
    const uint in_count = s_in_count;
    const uint cold_count = atomic_load_explicit(&cursors[CUR_COLD], memory_order_relaxed);

    for (uint batch_start = 0u; batch_start < in_count; batch_start += TILE_LOCAL_CAP) {
        uint batch_len = min(TILE_LOCAL_CAP, in_count - batch_start);
        for (uint i = tid; i < batch_len; i += bdim) {
            s_active_list[0][i] = cur_mb_data[tile_id * P.mailbox_cap + batch_start + i];
        }
        if (tid == 0u) {
            atomic_store_explicit(&s_active_cnt[0], batch_len, memory_order_relaxed);
            atomic_store_explicit(&s_active_cnt[1], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = 0u; step < Q; ++step) {
            const uint cur_s = step & 1u;
            const uint nxt_s = 1u - cur_s;
            const uint n_act = min(atomic_load_explicit(&s_active_cnt[cur_s], memory_order_relaxed), TILE_LOCAL_CAP);
            if (n_act == 0u) break;

            if (tid == 0u) {
                atomic_store_explicit(&s_active_cnt[nxt_s], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < n_act; idx += bdim) {
                const uint fid = s_active_list[cur_s][idx];
                FrontierV3 fr = frontiers[fid];
                if (fr.status == 0u) continue;

                const uint u  = (fr.cur_node_id < P.num_nodes) ? fr.cur_node_id : tile_base;
                const uint lu = (u >= tile_base && u < tile_base + tile_len) ? (u - tile_base) : 0u;
                atomic_fetch_add_explicit(&node_visits[u], 1u, memory_order_relaxed);

                const uint region = uint(s_node_region[lu]);
                const RegionParamsV3 rp = regions[region];

                // Adopt live region law (including custom Vivarium-injected microprograms >= 4)
                if ((rp.freeze_mask & V3_FREEZE_LAWS) == 0u) {
                    if (rp.default_prog_id >= 4u || (fr.steps_done & 7u) == 0u) {
                        fr.prog_id = rp.default_prog_id % V3_MAX_PROGS;
                    }
                }
                const uint prog_id = fr.prog_id % V3_MAX_PROGS;
                const MicroProgramV3 prog = progs[prog_id];

                float z_u[V3_DIM];
                for (uint d = 0u; d < V3_DIM; ++d) z_u[d] = float(s_node_z[lu][d]);

                const uint rng_base = fast_hash32(fr.traj_id ^ (fr.logical_time * 2654435761u) ^ u ^ P.wave_seed);

                float z_next[V3_DIM];
                float z_hist[V3_DIM];
                float y_pred[V3_D_OUT];
                float y_h2[V3_D_OUT];
                for (uint d = 0u; d < V3_DIM; ++d) { z_next[d] = z_u[d]; z_hist[d] = z_u[d]; }
                for (uint o = 0u; o < V3_D_OUT; ++o) { y_pred[o] = 0.0f; y_h2[o] = 0.0f; }

                uint  best_node     = u;
                float best_dist2    = 0.0f;
                uint  second_node   = u;
                uint  near_node_0   = tile_base + ((lu + 1u) % tile_len);
                uint  near_node_1   = tile_base + ((lu + 7u) % tile_len);
                uint  weak_edge_idx = 0u;
                bool  converged     = false;
                float pred_err_est  = 0.0f;
                uint  act_flags     = (P.silence_mode == 0u) ? V3_ACT_OBSERVED : 0u;
                uint  new_act_id    = fr.head_act_id;
                bool  want_fork     = false;
                bool  want_retro    = false;

                if (prog_id < 4u) {
                    // --------------------------------------------------------
                    // Design D Fast-Path: Canonical Laws 0..3
                    // --------------------------------------------------------
                    float alpha = (prog_id == 0u) ? 0.75f :
                                  (prog_id == 1u) ? 0.50f :
                                  (prog_id == 2u) ? 0.625f : 0.4375f;
                    predict_ctx_fn(fr, z_u, rp, prog_id, alpha, rng_base, z_next);
                    soft_resolve_fn(u, lu, tile_base, tile_len, rng_base, z_u, z_next,
                                    s_node_z, s_node_fatigue, s_node_active,
                                    node_z, node_edge_dst, node_edge_w, node_edge_dz, node_fatigue,
                                    best_node, best_dist2, second_node, near_node_0, near_node_1, weak_edge_idx);
                    sprout_and_prune_fn(u, lu, tile_base, tile_len, rng_base, rp.freeze_mask,
                                        best_dist2, rp.unmatched_thresh_sq, near_node_0, near_node_1, weak_edge_idx,
                                        z_u, z_next, s_node_z, s_node_elig, s_node_fatigue, s_node_active,
                                        s_dirty, s_active_count, s_stats,
                                        node_edge_dst, node_edge_w, node_edge_dz, best_node, act_flags);
                    hist_attn_fn(u, near_node_0, near_node_1, fr, z_next,
                                 P.hot_act_cap, P.cold_cap, cold_count,
                                 node_hist_act, hot_acts, cold_summaries,
                                 y_pred, y_h2, z_hist, converged, pred_err_est);
                    if (converged) {
                        act_flags |= V3_ACT_CONVERGED;
                        atomic_fetch_add_explicit(&s_stats[STAT_CONVERGENCES], 1u, memory_order_relaxed);
                    }
                    new_act_id = emit_act_fn(u, fr, rp, act_flags, pred_err_est, z_next, y_pred, y_h2,
                                             P.hot_act_cap, cursors, hot_acts, node_hist_act, s_stats);
                    plasticity_fn(lu, fr, rp, prog.lr_mult, z_u, z_next,
                                  s_node_z, s_node_elig, s_node_fatigue, s_dirty);

                    float err_now = 0.55f * fr.last_err + 0.45f * (pred_err_est + 0.55f * min(1.5f, best_dist2));
                    fr.last_err = clamp(err_now, 0.0f, 2.0f);
                    want_fork  = (fr.uncertainty > prog.fork_thresh) || (prog_id == 2u && rp.mod_vec[4] > 0.12f);
                    want_retro = (fr.last_err > prog.retro_thresh);
                } else {
                    // --------------------------------------------------------
                    // Design D Bounded Interpreter: Custom Laws 4..63
                    // --------------------------------------------------------
                    atomic_fetch_add_explicit(&s_stats[STAT_CUSTOM_PROG_EXECS], 1u, memory_order_relaxed);
                    uint n_ins = min(prog.instr_count, V3_MAX_PROG_LEN);
                    bool emitted = false;
                    for (uint pc = 0u; pc < n_ins; ++pc) {
                        MicroInstrV3 ins = prog.code[pc];
                        float imm_f = float(ins.imm16) * (1.0f / 256.0f);
                        if (ins.opcode == MOP_HALT) {
                            break;
                        } else if (ins.opcode == MOP_NOP) {
                            continue;
                        } else if (ins.opcode == MOP_PREDICT_CTX) {
                            predict_ctx_fn(fr, z_u, rp, uint(ins.src_b) & 3u, imm_f, rng_base, z_next);
                        } else if (ins.opcode == MOP_MOD_SCALE) {
                            float mv = rp.mod_vec[uint(ins.src_a) % V3_D_MOD];
                            float sc = clamp(0.5f + 0.5f * mv * imm_f, 0.25f, 2.0f);
                            for (uint d = 0u; d < V3_DIM; ++d) z_next[d] *= sc;
                            normalize16(z_next);
                        } else if (ins.opcode == MOP_SOFT_RESOLVE) {
                            soft_resolve_fn(u, lu, tile_base, tile_len, rng_base, z_u, z_next,
                                            s_node_z, s_node_fatigue, s_node_active,
                                            node_z, node_edge_dst, node_edge_w, node_edge_dz, node_fatigue,
                                            best_node, best_dist2, second_node, near_node_0, near_node_1, weak_edge_idx);
                        } else if (ins.opcode == MOP_SPROUT_IF) {
                            float thresh = (imm_f > 0.05f) ? imm_f : rp.unmatched_thresh_sq;
                            sprout_and_prune_fn(u, lu, tile_base, tile_len, rng_base, rp.freeze_mask,
                                                best_dist2, thresh, near_node_0, near_node_1, weak_edge_idx,
                                                z_u, z_next, s_node_z, s_node_elig, s_node_fatigue, s_node_active,
                                                s_dirty, s_active_count, s_stats,
                                                node_edge_dst, node_edge_w, node_edge_dz, best_node, act_flags);
                        } else if (ins.opcode == MOP_HIST_ATTN) {
                            hist_attn_fn(u, near_node_0, near_node_1, fr, z_next,
                                         P.hot_act_cap, P.cold_cap, cold_count,
                                         node_hist_act, hot_acts, cold_summaries,
                                         y_pred, y_h2, z_hist, converged, pred_err_est);
                            if (converged) {
                                act_flags |= V3_ACT_CONVERGED;
                                atomic_fetch_add_explicit(&s_stats[STAT_CONVERGENCES], 1u, memory_order_relaxed);
                            }
                            float err_now = 0.55f * fr.last_err + 0.45f * (pred_err_est + 0.55f * min(1.5f, best_dist2));
                            fr.last_err = clamp(err_now, 0.0f, 2.0f);
                        } else if (ins.opcode == MOP_EMIT_ACT) {
                            new_act_id = emit_act_fn(u, fr, rp, act_flags, pred_err_est, z_next, y_pred, y_h2,
                                                     P.hot_act_cap, cursors, hot_acts, node_hist_act, s_stats);
                            emitted = true;
                        } else if (ins.opcode == MOP_PLASTICITY) {
                            float lrm = (imm_f > 0.01f) ? imm_f : prog.lr_mult;
                            plasticity_fn(lu, fr, rp, lrm, z_u, z_next,
                                          s_node_z, s_node_elig, s_node_fatigue, s_dirty);
                        } else if (ins.opcode == MOP_FORK_IF) {
                            float ft = (imm_f > 0.01f) ? imm_f : prog.fork_thresh;
                            if (fr.uncertainty > ft) want_fork = true;
                        } else if (ins.opcode == MOP_RETRO_IF) {
                            float rt = (imm_f > 0.01f) ? imm_f : prog.retro_thresh;
                            if (fr.last_err > rt) want_retro = true;
                        }
                    }
                    if (!emitted) {
                        new_act_id = emit_act_fn(u, fr, rp, act_flags, pred_err_est, z_next, y_pred, y_h2,
                                                 P.hot_act_cap, cursors, hot_acts, node_hist_act, s_stats);
                    }
                }

                // Update frontier state with homeostatic energy (0.55..0.95)
                float hist_blend = (prog_id == 1u) ? 0.35f : 0.18f;
                for (uint d = 0u; d < V3_DIM; ++d) {
                    float nc = (1.0f - hist_blend) * z_next[d] + hist_blend * z_hist[d];
                    fr.z_ctx[d]   = nc;
                    fr.h_carry[d] = 0.72f * fr.h_carry[d] + 0.28f * nc;
                }
                normalize16(fr.z_ctx);

                float target_e = 0.78f + 0.10f * (converged ? 1.0f : 0.0f) - 0.05f * min(1.0f, fr.last_err);
                fr.energy      = clamp(fr.energy * 0.92f + target_e * 0.08f, 0.55f, 0.95f);
                fr.uncertainty = clamp(0.84f * fr.uncertainty + 0.16f * min(1.0f, best_dist2), 0.08f, 1.0f);
                fr.salience    = clamp(0.80f * fr.salience + 0.20f * (converged ? 0.95f : (0.45f + 0.35f * min(1.0f, fr.last_err))), 0.15f, 1.0f);
                uint prev_parent = fr.parent_act_id;
                fr.parent_act_id = fr.head_act_id;
                fr.head_act_id   = new_act_id;
                fr.cur_node_id   = best_node;
                fr.logical_time += 1u;
                fr.steps_done   += 1u;
                if ((fr.steps_done & 15u) == 0u && fr.status == 1u && fr.branch_budget < 3u) {
                    fr.branch_budget += 1u;
                }

                // Weak/retro branches retire after bounded steps; primary frontiers are self-sustaining
                bool retire_child = (fr.status >= 2u && (fr.steps_done >= 6u || converged));
                if (retire_child) {
                    fr.status = 0u;
                    frontiers[fid] = fr;
                    atomic_store_explicit(&frontier_state[fid], 0u, memory_order_relaxed);
                } else {
                    // Retrospective reactivation without rewriting any historical evidence
                    if (fr.status == 1u && fr.branch_budget > 0u && want_retro &&
                        (rp.freeze_mask & V3_FREEZE_FORK) == 0u && prev_parent != 0u)
                    {
                        uint p_slot = (prev_parent - 1u) % P.hot_act_cap;
                        CausalActRecordV3 prec = hot_acts[p_slot];
                        if (prec.act_id != 0u && prec.orig_node_id < P.num_nodes) {
                            float rz[V3_DIM];
                            for (uint d = 0u; d < V3_DIM; ++d) {
                                float rot = (d + 3u < V3_DIM) ? z_next[d + 3u] : z_next[d - 13u];
                                rz[d] = 0.70f * prec.z_act[d] + 0.30f * rot;
                            }
                            normalize16(rz);
                            spawn_child_frontier(P, tile_id, step, Q, nxt_s, new_act_id,
                                                 3u, prec.orig_node_id, prec.act_id,
                                                 fr, rz, frontiers, frontier_state, cursors,
                                                 nxt_mb_data, nxt_mb_count, s_active_list, s_active_cnt, s_stats);
                            fr.branch_budget -= 1u;
                        }
                    }

                    // Speculative weak fork
                    if (fr.status == 1u && fr.branch_budget > 0u && want_fork &&
                        second_node != best_node && (rp.freeze_mask & V3_FREEZE_FORK) == 0u)
                    {
                        spawn_child_frontier(P, tile_id, step, Q, nxt_s, new_act_id,
                                             2u, second_node, new_act_id,
                                             fr, fr.z_ctx, frontiers, frontier_state, cursors,
                                             nxt_mb_data, nxt_mb_count, s_active_list, s_active_cnt, s_stats);
                        fr.branch_budget -= 1u;
                    }

                    frontiers[fid] = fr;

                    // Route frontier to next local microstep or next-wave mailbox
                    const uint dst_tile = best_node / V3_TILE_NODES;
                    if (dst_tile == tile_id && (step + 1u) < Q) {
                        uint pos = atomic_fetch_add_explicit(&s_active_cnt[nxt_s], 1u, memory_order_relaxed);
                        if (pos < TILE_LOCAL_CAP) {
                            s_active_list[nxt_s][pos] = fid;
                        } else if (!push_global_mailbox(nxt_mb_data, nxt_mb_count, tile_id, P.mailbox_cap, fid)) {
                            atomic_fetch_add_explicit(&s_stats[STAT_DEFERRED_REJECTED], 1u, memory_order_relaxed);
                        }
                    } else {
                        if (dst_tile != tile_id) {
                            atomic_fetch_add_explicit(&s_stats[STAT_CROSS_TILE_MSGS], 1u, memory_order_relaxed);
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

                atomic_fetch_add_explicit(&s_stats[STAT_TRANSITIONS], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Cooperative writeback of dirty tile geometry, activity, eligibility, fatigue
    for (uint lu = tid; lu < tile_len; lu += bdim) {
        uint word = atomic_load_explicit(&s_dirty[lu >> 5u], memory_order_relaxed);
        if ((word & (1u << (lu & 31u))) != 0u) {
            uint gnode = tile_base + lu;
            device half* dst_z = node_z + ulong(gnode) * V3_DIM;
            for (uint d = 0u; d < V3_DIM; ++d) {
                dst_z[d] = s_node_z[lu][d];
            }
            node_elig[gnode]    = s_node_elig[lu];
            node_fatigue[gnode] = s_node_fatigue[lu];
            node_active[gnode]  = uchar(atomic_load_explicit(&s_node_active[lu], memory_order_relaxed));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < STAT_COUNT) {
        uint val = atomic_load_explicit(&s_stats[tid], memory_order_relaxed);
        if (val > 0u) {
            atomic_fetch_add_explicit(&stats[tid], val, memory_order_relaxed);
        }
    }
    if (tid == 0u) {
        atomic_store_explicit(&cur_mb_count[tile_id], 0u, memory_order_relaxed);
    }
}

// ============================================================================
// Kernel 2: Automatic Watermark Hot -> Cold Archival (Encoded Every 16-Wave Cmd)
// ============================================================================
kernel void k_v3_archive_hot_to_cold(
    constant ArchiveParams&         AP             [[buffer(0)]],
    device const CausalActRecordV3* hot_acts       [[buffer(1)]],
    device ColdSummaryV3*           cold_summaries [[buffer(2)]],
    device atomic_uint*             cursors        [[buffer(3)]],
    device atomic_uint*             stats          [[buffer(4)]],
    uint                            gid            [[thread_position_in_grid]])
{
    uint act_cur  = atomic_load_explicit(&cursors[CUR_ACT], memory_order_relaxed);
    uint arch_cur = atomic_load_explicit(&cursors[CUR_ARCH_READ], memory_order_relaxed);
    if (act_cur <= arch_cur + AP.watermark_lag) return;

    uint avail = act_cur - AP.watermark_lag - arch_cur;
    uint span  = min(avail, AP.max_batch * AP.stride);
    uint count = (span + AP.stride - 1u) / AP.stride;

    if (gid < count) {
        uint idx  = arch_cur + gid * AP.stride;
        uint slot = idx % AP.hot_act_cap;
        CausalActRecordV3 rec = hot_acts[slot];
        // Protect V3_ACT_PINNED_RARE: only archive non-pinned hot records
        if (rec.act_id != 0u && (rec.flags & V3_ACT_PINNED_RARE) == 0u) {
            uint c_idx  = atomic_fetch_add_explicit(&cursors[CUR_COLD], 1u, memory_order_relaxed);
            uint c_slot = c_idx % AP.cold_cap;
            ColdSummaryV3 cs;
            cs.orig_node_id  = rec.orig_node_id;
            cs.act_id        = rec.act_id;
            cs.flags         = rec.flags;
            cs.credit_weight = rec.credit_weight;
            for (uint d = 0u; d < V3_DIM; ++d)   cs.z_geom[d]    = rec.z_act[d];
            for (uint o = 0u; o < V3_D_OUT; ++o) cs.y_outcome[o] = rec.y_outcome[o];
            for (uint m = 0u; m < V3_D_MOD; ++m) cs.m_snap[m]    = rec.m_snap[m];
            cs._pad[0] = 0u;
            cs._pad[1] = 0u;
            cold_summaries[c_slot] = cs;
            atomic_fetch_add_explicit(&stats[STAT_COLD_WRITTEN], 1u, memory_order_relaxed);
        }
    }

    if (gid == 0u && span > 0u) {
        atomic_store_explicit(&cursors[CUR_ARCH_READ], arch_cur + span, memory_order_relaxed);
    }
}

// ============================================================================
// Kernel 3: Bounded Sensory Perturbation & Consequence Grounding
// ============================================================================
kernel void k_v3_apply_sensory_events(
    constant TileWaveParams&    P          [[buffer(0)]],
    constant uint&              num_events [[buffer(1)]],
    device const SensoryEventV3* events    [[buffer(2)]],
    device FrontierV3*          frontiers  [[buffer(3)]],
    device CausalActRecordV3*   hot_acts   [[buffer(4)]],
    device uint*                node_hist_act [[buffer(5)]],
    device const RegionParamsV3* regions   [[buffer(6)]],
    device atomic_uint*         cursors    [[buffer(7)]],
    device atomic_uint*         stats      [[buffer(8)]],
    uint                        gid        [[thread_position_in_grid]])
{
    if (gid >= num_events) return;
    SensoryEventV3 ev = events[gid];

    if (ev.is_grounding == 0u) {
        // Bounded sensory perturbation on an active primary frontier
        uint fid = (ev.target_tile * 13u + ev.corr_id * 7u + gid) % P.num_frontiers;
        FrontierV3 fr = frontiers[fid];
        if (fr.status == 0u) return;

        for (uint d = 0u; d < V3_DIM; ++d) {
            fr.z_ctx[d] = 0.65f * fr.z_ctx[d] + 0.35f * ev.z_obs[d];
        }
        normalize16(fr.z_ctx);
        fr.salience        = min(1.0f, fr.salience + 0.25f);
        fr.uncertainty     = min(1.0f, fr.uncertainty + 0.20f);
        fr.pending_corr_id = ev.corr_id;

        // Publish observed sensory activation (pinning V3_ACT_PINNED_RARE for rare exceptions)
        uint act_idx  = atomic_fetch_add_explicit(&cursors[CUR_ACT], 1u, memory_order_relaxed);
        uint act_slot = act_idx % P.hot_act_cap;
        uint new_aid  = act_idx + 1u;
        CausalActRecordV3 rec;
        rec.act_id        = new_aid;
        rec.parent_act_id = fr.head_act_id;
        rec.orig_node_id  = fr.cur_node_id;
        rec.traj_id       = fr.traj_id;
        rec.logical_time  = fr.logical_time + 1u;
        rec.flags         = V3_ACT_OBSERVED | ((ev.is_rare_exception != 0u) ? V3_ACT_PINNED_RARE : 0u);
        rec.corr_id       = ev.corr_id;
        rec.credit_weight = (ev.is_rare_exception != 0u) ? 1.5f : 1.0f;
        rec.energy_snap   = fr.energy;
        rec.pred_err_snap = 0.0f;
        for (uint d = 0u; d < V3_DIM; ++d) rec.z_act[d] = ev.z_obs[d];
        for (uint o = 0u; o < V3_D_OUT; ++o) {
            rec.y_pred[o]    = tanh(ev.z_obs[o] * 0.7f + ev.z_obs[o + 4u] * 0.3f);
            rec.y_h2[o]      = tanh(ev.z_obs[o + 8u] * 0.6f + ev.z_obs[o + 12u] * 0.4f);
            rec.y_outcome[o] = ev.y_obs[o];
        }
        RegionParamsV3 rp = regions[ev.target_tile % V3_NUM_REGIONS];
        for (uint m = 0u; m < V3_D_MOD; ++m) rec.m_snap[m] = rp.mod_vec[m];
        rec._pad[0] = 0u; rec._pad[1] = 0u; rec._pad[2] = 0u; rec._pad[3] = 0u;

        hot_acts[act_slot] = rec;
        if (fr.cur_node_id < P.num_nodes) {
            node_hist_act[ulong(fr.cur_node_id) * V3_HIST_SLOTS + (new_aid & (V3_HIST_SLOTS - 1u))] = act_slot;
        }
        fr.parent_act_id = fr.head_act_id;
        fr.head_act_id   = new_aid;
        frontiers[fid]   = fr;

        atomic_fetch_add_explicit(&stats[STAT_ACTIVATIONS], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats[STAT_SENSORY_PERTURBED], 1u, memory_order_relaxed);
    } else {
        // Correlation-bound consequence grounding (write-once y_outcome)
        uint fid = (ev.target_tile * 13u + ev.corr_id * 7u + gid) % P.num_frontiers;
        FrontierV3 fr = frontiers[fid];
        if (fr.pending_corr_id == ev.corr_id && fr.head_act_id > 0u) {
            uint slot = (fr.head_act_id - 1u) % P.hot_act_cap;
            CausalActRecordV3 rec = hot_acts[slot];
            if (rec.corr_id == ev.corr_id && (rec.flags & V3_ACT_GROUNDED) == 0u) {
                float mse = 0.0f;
                for (uint o = 0u; o < V3_D_OUT; ++o) {
                    rec.y_outcome[o] = ev.y_obs[o];
                    float diff = rec.y_pred[o] - ev.y_obs[o];
                    mse += diff * diff;
                }
                rec.pred_err_snap = mse * 0.25f;
                rec.flags |= V3_ACT_GROUNDED;
                hot_acts[slot] = rec;

                fr.last_err = clamp(max(fr.last_err, sqrt(rec.pred_err_snap)), 0.0f, 2.0f);
                fr.pending_corr_id = 0u;
                frontiers[fid] = fr;
                atomic_fetch_add_explicit(&stats[STAT_OUTCOMES_GROUNDED], 1u, memory_order_relaxed);
            }
        }
    }
}

// ============================================================================
// Kernel 4: Live Vivarium ControlDeltaV3 Application (Zero Full-Arena Sync!)
// ============================================================================
kernel void k_v3_apply_control_delta(
    constant ControlDeltaV3& delta   [[buffer(0)]],
    device RegionParamsV3*   regions [[buffer(1)]],
    device MicroProgramV3*   progs   [[buffer(2)]],
    device atomic_uint*      cursors [[buffer(3)]],
    uint                     gid     [[thread_position_in_grid]])
{
    if (gid != 0u || delta.op == CTRL_NONE) return;
    uint new_ver = atomic_fetch_add_explicit(&cursors[CUR_LAW_VER], 1u, memory_order_relaxed) + 1u;

    if (delta.op == CTRL_SWAP_MICROPROG && delta.target_prog < V3_MAX_PROGS) {
        MicroProgramV3 mp = delta.custom_prog;
        mp.law_version = new_ver;
        progs[delta.target_prog] = mp;
    }

    for (uint r = 0u; r < V3_NUM_REGIONS; ++r) {
        if (delta.target_region != 0xFFFFFFFFu && delta.target_region != r) continue;
        RegionParamsV3 rp = regions[r];
        if (delta.op == CTRL_SET_MODULATION) {
            for (uint m = 0u; m < V3_D_MOD; ++m) rp.mod_vec[m] = delta.values[m];
        } else if (delta.op == CTRL_SET_FREEZE_MASK) {
            rp.freeze_mask = delta.mask_or_flag;
        } else if (delta.op == CTRL_SWAP_MICROPROG && delta.target_prog < V3_MAX_PROGS) {
            rp.default_prog_id = delta.target_prog;
        } else if (delta.op == CTRL_SET_REGION_LAW && delta.target_prog < V3_MAX_PROGS) {
            rp.default_prog_id = delta.target_prog;
        } else if (delta.op == CTRL_SET_PLASTICITY_LR) {
            rp.plasticity_lr = delta.scalar_param;
        }
        rp.law_version = new_ver;
        regions[r] = rp;
    }
}

// ============================================================================
// Kernel 5: Compact Device-Side Telemetry Reduction (Zero Full-Arena D2H!)
// ============================================================================
kernel void k_v3_compact_telemetry(
    constant TileWaveParams&        P           [[buffer(0)]],
    device const uchar*             node_active [[buffer(1)]],
    device const FrontierV3*        frontiers   [[buffer(2)]],
    device const CausalActRecordV3* hot_acts    [[buffer(3)]],
    device atomic_uint*             cursors     [[buffer(4)]],
    device TelemetrySummaryDev*     out_sum     [[buffer(5)]],
    uint                            tid         [[thread_position_in_threadgroup]],
    uint                            bdim        [[threads_per_threadgroup]])
{
    threadgroup atomic_uint s_act_nodes;
    threadgroup atomic_uint s_act_fr;
    threadgroup atomic_uint s_finite;
    threadgroup atomic_uint s_samp;
    threadgroup float       s_energy[128];
    threadgroup float       s_mse[128];
    threadgroup float       s_pnorm[128];

    if (tid == 0u) {
        atomic_store_explicit(&s_act_nodes, 0u, memory_order_relaxed);
        atomic_store_explicit(&s_act_fr, 0u, memory_order_relaxed);
        atomic_store_explicit(&s_finite, 1u, memory_order_relaxed);
        atomic_store_explicit(&s_samp, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_an = 0u;
    for (uint i = tid; i < P.num_nodes; i += bdim) {
        if (node_active[i] != 0u) ++local_an;
    }
    atomic_fetch_add_explicit(&s_act_nodes, local_an, memory_order_relaxed);

    uint local_af = 0u;
    float local_e = 0.0f;
    uint fcap = P.num_frontiers + P.spare_pool_size;
    for (uint f = tid; f < fcap; f += bdim) {
        FrontierV3 fr = frontiers[f];
        if (fr.status != 0u) {
            ++local_af;
            if (!isfinite(fr.energy) || !isfinite(fr.z_ctx[0]) || !isfinite(fr.h_carry[0])) {
                atomic_store_explicit(&s_finite, 0u, memory_order_relaxed);
            } else {
                local_e += fr.energy;
            }
        }
    }
    atomic_fetch_add_explicit(&s_act_fr, local_af, memory_order_relaxed);
    s_energy[tid] = local_e;

    uint act_cur = atomic_load_explicit(&cursors[CUR_ACT], memory_order_relaxed);
    uint sample_n = min(1024u, act_cur);
    uint local_s = 0u;
    float local_mse = 0.0f;
    float local_pn  = 0.0f;
    for (uint k = tid; k < sample_n; k += bdim) {
        uint slot = (act_cur - 1u - k) % P.hot_act_cap;
        CausalActRecordV3 rec = hot_acts[slot];
        if (rec.act_id == 0u) continue;
        float p2 = 0.0f;
        bool ok = true;
        for (uint o = 0u; o < V3_D_OUT; ++o) {
            if (!isfinite(rec.y_pred[o]) || !isfinite(rec.y_h2[o])) ok = false;
            p2 += rec.y_pred[o] * rec.y_pred[o];
        }
        if (!ok) {
            atomic_store_explicit(&s_finite, 0u, memory_order_relaxed);
        } else {
            local_pn  += sqrt(p2);
            local_mse += rec.pred_err_snap * rec.pred_err_snap;
            ++local_s;
        }
    }
    atomic_fetch_add_explicit(&s_samp, local_s, memory_order_relaxed);
    s_mse[tid]   = local_mse;
    s_pnorm[tid] = local_pn;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float se = 0.0f, sm = 0.0f, sp = 0.0f;
        for (uint i = 0u; i < bdim; ++i) {
            se += s_energy[i];
            sm += s_mse[i];
            sp += s_pnorm[i];
        }
        out_sum->active_nodes     = atomic_load_explicit(&s_act_nodes, memory_order_relaxed);
        out_sum->active_frontiers = atomic_load_explicit(&s_act_fr, memory_order_relaxed);
        out_sum->finite_ok        = atomic_load_explicit(&s_finite, memory_order_relaxed);
        out_sum->sample_count     = atomic_load_explicit(&s_samp, memory_order_relaxed);
        out_sum->sum_energy       = se;
        out_sum->sum_pred_mse     = sm;
        out_sum->sum_pred_norm    = sp;
        out_sum->_pad             = 0u;
    }
}
)MSL";

// ============================================================================
// Metal Engine Container (supports fresh upload for SC19V4 roundtrip!)
// ============================================================================
struct MetalV3Engine {
    id<MTLDevice>               device = nil;
    id<MTLCommandQueue>         queue  = nil;
    id<MTLComputePipelineState> pso_wave    = nil;
    id<MTLComputePipelineState> pso_archive = nil;
    id<MTLComputePipelineState> pso_sensory = nil;
    id<MTLComputePipelineState> pso_control = nil;
    id<MTLComputePipelineState> pso_telem   = nil;

    uint32_t N = 0, num_tiles = 0, F = 0, spare_pool = 0, hot_cap = 0, cold_cap = 0;
    uint32_t mailbox_cap = 0, quantum_steps = 8;

    id<MTLBuffer> b_node_z        = nil;
    id<MTLBuffer> b_node_active   = nil;
    id<MTLBuffer> b_node_edge_dst = nil;
    id<MTLBuffer> b_node_edge_w   = nil;
    id<MTLBuffer> b_node_edge_dz  = nil;
    id<MTLBuffer> b_node_hist_act = nil;
    id<MTLBuffer> b_node_region   = nil;
    id<MTLBuffer> b_node_elig     = nil;
    id<MTLBuffer> b_node_fatigue  = nil;
    id<MTLBuffer> b_node_visits   = nil;
    id<MTLBuffer> b_regions       = nil;
    id<MTLBuffer> b_progs         = nil;
    id<MTLBuffer> b_frontiers     = nil;
    id<MTLBuffer> b_frontier_st   = nil;
    id<MTLBuffer> b_hot_acts      = nil;
    id<MTLBuffer> b_cold_sum      = nil;
    id<MTLBuffer> b_mb_data_0     = nil;
    id<MTLBuffer> b_mb_data_1     = nil;
    id<MTLBuffer> b_mb_cnt_0      = nil;
    id<MTLBuffer> b_mb_cnt_1      = nil;
    id<MTLBuffer> b_cursors       = nil;
    id<MTLBuffer> b_stats         = nil;
    id<MTLBuffer> b_sensory       = nil;
    id<MTLBuffer> b_telem         = nil;

    uint64_t h2d_bytes_init    = 0;
    uint64_t d2h_bytes_runtime = 0;
    uint64_t host_syncs        = 0;
    uint64_t total_stats[STAT_COUNT] = {};
    uint32_t wave_counter      = 0;

    bool init_pipelines(id<MTLDevice> dev) {
        device = dev;
        queue  = [device newCommandQueue];
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        NSString* src = [NSString stringWithUTF8String:kMetalV3ShaderSource];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                std::fprintf(stderr, "Missing Metal function: %s\n", [name UTF8String]);
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!p) {
                std::fprintf(stderr, "Pipeline error (%s): %s\n", [name UTF8String],
                             [[perr localizedDescription] UTF8String]);
            }
            return p;
        };
        pso_wave    = make_pso(@"k_v3_tile_wave");
        pso_archive = make_pso(@"k_v3_archive_hot_to_cold");
        pso_sensory = make_pso(@"k_v3_apply_sensory_events");
        pso_control = make_pso(@"k_v3_apply_control_delta");
        pso_telem   = make_pso(@"k_v3_compact_telemetry");
        return pso_wave && pso_archive && pso_sensory && pso_control && pso_telem;
    }

    id<MTLBuffer> make_buf(const void* ptr, size_t bytes, bool count_h2d = true) {
        id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(bytes, 16)
                                              options:MTLResourceStorageModeShared];
        if (ptr) {
            std::memcpy([b contents], ptr, bytes);
            if (count_h2d) h2d_bytes_init += bytes;
        } else {
            std::memset([b contents], 0, bytes);
        }
        return b;
    }

    void upload_state(const V3HostState& st, uint32_t q_steps, uint32_t law_ver = 1u) {
        N             = st.cfg.num_nodes;
        num_tiles     = st.num_tiles;
        F             = uint32_t(st.frontiers.size()) / 2u;
        spare_pool    = uint32_t(st.frontiers.size()) - F;
        hot_cap       = uint32_t(st.hot_acts.size());
        cold_cap      = uint32_t(st.cold_summaries.size());
        quantum_steps = q_steps;

        uint32_t avg_per_tile = (uint32_t(st.frontiers.size()) + num_tiles - 1u) / num_tiles;
        mailbox_cap = std::max(1024u, avg_per_tile * 8u);

        std::vector<_Float16> h_z(st.node_z.size());
        for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = static_cast<_Float16>(st.node_z[i]);

        std::vector<uint32_t> h_fstate(st.frontiers.size(), 0u);
        std::vector<uint32_t> h_mb_data(size_t(num_tiles) * mailbox_cap, 0u);
        std::vector<uint32_t> h_mb_cnt(num_tiles, 0u);
        for (uint32_t f = 0; f < uint32_t(st.frontiers.size()); ++f) {
            if (st.frontiers[f].status != 0u) {
                h_fstate[f] = st.frontiers[f].status;
                uint32_t t = (st.frontiers[f].cur_node_id < N) ? (st.frontiers[f].cur_node_id / V3_TILE_NODES) : 0u;
                uint32_t pos = h_mb_cnt[t]++;
                if (pos < mailbox_cap) h_mb_data[size_t(t) * mailbox_cap + pos] = f;
            }
        }

        uint32_t h_cursors[CUR_COUNT] = {};
        h_cursors[CUR_ACT]       = st.hot_act_cursor;
        h_cursors[CUR_COLD]      = st.cold_cursor;
        h_cursors[CUR_WEAK]      = 0u;
        h_cursors[CUR_ARCH_READ] = 0u;
        h_cursors[CUR_LAW_VER]   = law_ver;

        b_node_z        = make_buf(h_z.data(),                  h_z.size() * sizeof(_Float16));
        b_node_active   = make_buf(st.node_active.data(),       st.node_active.size());
        b_node_edge_dst = make_buf(st.node_edge_dst.data(),     st.node_edge_dst.size() * sizeof(uint32_t));
        b_node_edge_w   = make_buf(st.node_edge_w.data(),       st.node_edge_w.size() * sizeof(float));
        b_node_edge_dz  = make_buf(st.node_edge_dz.data(),      st.node_edge_dz.size() * sizeof(float));
        b_node_hist_act = make_buf(st.node_hist_act.data(),     st.node_hist_act.size() * sizeof(uint32_t));
        b_node_region   = make_buf(st.node_region.data(),       st.node_region.size() * sizeof(uint32_t));
        b_node_elig     = make_buf(st.node_elig.data(),         st.node_elig.size() * sizeof(float));
        b_node_fatigue  = make_buf(st.node_fatigue.data(),      st.node_fatigue.size() * sizeof(float));
        b_node_visits   = make_buf(nullptr,                     size_t(N) * sizeof(uint32_t));
        b_regions       = make_buf(st.regions.data(),           st.regions.size() * sizeof(RegionParamsV3));
        b_progs         = make_buf(st.progs.data(),             st.progs.size() * sizeof(MicroProgramV3));
        b_frontiers     = make_buf(st.frontiers.data(),         st.frontiers.size() * sizeof(FrontierV3));
        b_frontier_st   = make_buf(h_fstate.data(),             h_fstate.size() * sizeof(uint32_t));
        b_hot_acts      = make_buf(st.hot_acts.data(),          st.hot_acts.size() * sizeof(CausalActRecordV3));
        b_cold_sum      = make_buf(st.cold_summaries.data(),    st.cold_summaries.size() * sizeof(ColdSummaryV3));
        b_mb_data_0     = make_buf(h_mb_data.data(),            h_mb_data.size() * sizeof(uint32_t));
        b_mb_data_1     = make_buf(nullptr,                     h_mb_data.size() * sizeof(uint32_t));
        b_mb_cnt_0      = make_buf(h_mb_cnt.data(),             h_mb_cnt.size() * sizeof(uint32_t));
        b_mb_cnt_1      = make_buf(nullptr,                     h_mb_cnt.size() * sizeof(uint32_t));
        b_cursors       = make_buf(h_cursors,                   sizeof(h_cursors));
        b_stats         = make_buf(nullptr,                     STAT_COUNT * sizeof(uint32_t));
        b_sensory       = make_buf(nullptr,                     V3_MAX_SENSORY * sizeof(SensoryEventV3));
        b_telem         = make_buf(nullptr,                     sizeof(TelemetrySummaryDev));
        std::memset(total_stats, 0, sizeof(total_stats));
    }

    TileWaveParams make_wave_params(bool silence_mode) {
        TileWaveParams p{};
        p.num_nodes         = N;
        p.num_tiles         = num_tiles;
        p.num_frontiers     = F;
        p.spare_pool_size   = spare_pool;
        p.hot_act_cap       = hot_cap;
        p.cold_cap          = cold_cap;
        p.mailbox_cap       = mailbox_cap;
        p.steps_per_quantum = quantum_steps;
        p.silence_mode      = silence_mode ? 1u : 0u;
        p.wave_seed         = ++wave_counter * 2654435761u;
        return p;
    }

    bool run_16_waves(bool silence_mode,
                      const std::vector<SensoryEventV3>* sensory_events = nullptr,
                      const ControlDeltaV3* ctrl_delta = nullptr)
    {
        uint32_t* stats_ptr = static_cast<uint32_t*>([b_stats contents]);
        std::memset(stats_ptr, 0, STAT_COUNT * sizeof(uint32_t));

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        // Optional live ControlDeltaV3 (zero full-arena sync)
        if (ctrl_delta && ctrl_delta->op != CTRL_NONE) {
            [enc setComputePipelineState:pso_control];
            [enc setBytes:ctrl_delta length:sizeof(ControlDeltaV3) atIndex:0];
            [enc setBuffer:b_regions offset:0 atIndex:1];
            [enc setBuffer:b_progs   offset:0 atIndex:2];
            [enc setBuffer:b_cursors offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }

        TileWaveParams wp = make_wave_params(silence_mode);

        // Optional bounded sensory events (up to 64)
        if (sensory_events && !sensory_events->empty()) {
            uint32_t nev = std::min<uint32_t>(uint32_t(sensory_events->size()), V3_MAX_SENSORY);
            std::memcpy([b_sensory contents], sensory_events->data(), nev * sizeof(SensoryEventV3));
            [enc setComputePipelineState:pso_sensory];
            [enc setBytes:&wp  length:sizeof(TileWaveParams) atIndex:0];
            [enc setBytes:&nev length:sizeof(uint32_t)       atIndex:1];
            [enc setBuffer:b_sensory       offset:0 atIndex:2];
            [enc setBuffer:b_frontiers     offset:0 atIndex:3];
            [enc setBuffer:b_hot_acts      offset:0 atIndex:4];
            [enc setBuffer:b_node_hist_act offset:0 atIndex:5];
            [enc setBuffer:b_regions       offset:0 atIndex:6];
            [enc setBuffer:b_cursors       offset:0 atIndex:7];
            [enc setBuffer:b_stats         offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(nev, 1, 1)];
        }

        // 16 alternating waves in a single MTLCommandBuffer
        [enc setComputePipelineState:pso_wave];
        [enc setBytes:&wp length:sizeof(TileWaveParams) atIndex:0];
        [enc setBuffer:b_node_z        offset:0 atIndex:2];
        [enc setBuffer:b_node_active   offset:0 atIndex:3];
        [enc setBuffer:b_node_edge_dst offset:0 atIndex:4];
        [enc setBuffer:b_node_edge_w   offset:0 atIndex:5];
        [enc setBuffer:b_node_edge_dz  offset:0 atIndex:6];
        [enc setBuffer:b_node_hist_act offset:0 atIndex:7];
        [enc setBuffer:b_node_region   offset:0 atIndex:8];
        [enc setBuffer:b_node_elig     offset:0 atIndex:9];
        [enc setBuffer:b_node_fatigue  offset:0 atIndex:10];
        [enc setBuffer:b_node_visits   offset:0 atIndex:11];
        [enc setBuffer:b_regions       offset:0 atIndex:12];
        [enc setBuffer:b_progs         offset:0 atIndex:13];
        [enc setBuffer:b_frontiers     offset:0 atIndex:14];
        [enc setBuffer:b_frontier_st   offset:0 atIndex:15];
        [enc setBuffer:b_hot_acts      offset:0 atIndex:16];
        [enc setBuffer:b_cold_sum      offset:0 atIndex:17];
        [enc setBuffer:b_mb_data_0     offset:0 atIndex:18];
        [enc setBuffer:b_mb_data_1     offset:0 atIndex:19];
        [enc setBuffer:b_mb_cnt_0      offset:0 atIndex:20];
        [enc setBuffer:b_mb_cnt_1      offset:0 atIndex:21];
        [enc setBuffer:b_cursors       offset:0 atIndex:22];
        [enc setBuffer:b_stats         offset:0 atIndex:23];

        MTLSize grid_size = MTLSizeMake(num_tiles, 1, 1);
        MTLSize tg_size   = MTLSizeMake(128, 1, 1);
        for (uint32_t w = 0u; w < 16u; ++w) {
            uint32_t cur_buf = w & 1u;
            [enc setBytes:&cur_buf length:sizeof(uint32_t) atIndex:1];
            [enc dispatchThreadgroups:grid_size threadsPerThreadgroup:tg_size];
        }

        // Automatic watermark hot -> cold archival inside the same MTLCommandBuffer!
        ArchiveParams ap{};
        ap.hot_act_cap   = hot_cap;
        ap.cold_cap      = cold_cap;
        ap.watermark_lag = std::min(hot_cap / 4u, 8192u);
        ap.max_batch     = 4096u;
        ap.stride        = 48u;
        [enc setComputePipelineState:pso_archive];
        [enc setBytes:&ap length:sizeof(ArchiveParams) atIndex:0];
        [enc setBuffer:b_hot_acts offset:0 atIndex:1];
        [enc setBuffer:b_cold_sum offset:0 atIndex:2];
        [enc setBuffer:b_cursors  offset:0 atIndex:3];
        [enc setBuffer:b_stats    offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status == MTLCommandBufferStatusError) {
            std::fprintf(stderr, "Metal command buffer error: %s\n",
                         [[cmd.error localizedDescription] UTF8String]);
            return false;
        }

        ++host_syncs;
        d2h_bytes_runtime += STAT_COUNT * sizeof(uint32_t);
        for (uint32_t i = 0; i < STAT_COUNT; ++i) {
            total_stats[i] += stats_ptr[i];
        }
        return true;
    }

    CompactSummaryV3 query_compact_summary() {
        TileWaveParams wp = make_wave_params(true);
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso_telem];
        [enc setBytes:&wp length:sizeof(TileWaveParams) atIndex:0];
        [enc setBuffer:b_node_active offset:0 atIndex:1];
        [enc setBuffer:b_frontiers   offset:0 atIndex:2];
        [enc setBuffer:b_hot_acts    offset:0 atIndex:3];
        [enc setBuffer:b_cursors     offset:0 atIndex:4];
        [enc setBuffer:b_telem       offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        ++host_syncs;
        d2h_bytes_runtime += sizeof(TelemetrySummaryDev) + CUR_COUNT * sizeof(uint32_t);

        const auto* td  = static_cast<const TelemetrySummaryDev*>([b_telem contents]);
        const auto* cur = static_cast<const uint32_t*>([b_cursors contents]);

        CompactSummaryV3 s{};
        s.transitions_completed  = total_stats[STAT_TRANSITIONS];
        s.activations_published  = total_stats[STAT_ACTIVATIONS];
        s.cold_summaries_written = total_stats[STAT_COLD_WRITTEN];
        s.nodes_sprouted         = total_stats[STAT_NODES_SPROUTED];
        s.nodes_pruned           = total_stats[STAT_NODES_PRUNED];
        s.edges_rewired          = total_stats[STAT_EDGES_REWIRED];
        s.weak_forks_spawned     = total_stats[STAT_WEAK_FORKS];
        s.convergences           = total_stats[STAT_CONVERGENCES];
        s.retro_branches         = total_stats[STAT_RETRO_BRANCHES];
        s.unmatched_gaps         = total_stats[STAT_UNMATCHED_GAPS];
        s.cross_tile_msgs        = total_stats[STAT_CROSS_TILE_MSGS];
        s.deferred_or_rejected   = total_stats[STAT_DEFERRED_REJECTED];
        s.sensory_perturbed      = total_stats[STAT_SENSORY_PERTURBED];
        s.outcomes_grounded      = total_stats[STAT_OUTCOMES_GROUNDED];
        s.custom_prog_execs      = total_stats[STAT_CUSTOM_PROG_EXECS];
        s.active_nodes_est       = td->active_nodes;
        s.active_frontiers_est   = td->active_frontiers;
        s.law_version            = cur[CUR_LAW_VER];
        s.finite_ok              = td->finite_ok;
        s.mean_energy            = (td->active_frontiers > 0u) ? (td->sum_energy / float(td->active_frontiers)) : 0.0f;
        s.mean_pred_mse          = (td->sample_count > 0u) ? (td->sum_pred_mse / float(td->sample_count)) : 0.0f;
        s.mean_pred_norm         = (td->sample_count > 0u) ? (td->sum_pred_norm / float(td->sample_count)) : 0.0f;
        uint32_t unarchived      = (cur[CUR_ACT] > cur[CUR_ARCH_READ]) ? (cur[CUR_ACT] - cur[CUR_ARCH_READ]) : 0u;
        s.hot_act_occupancy      = std::min(1.0f, float(unarchived) / float(std::max(1u, hot_cap)));
        return s;
    }

    // Coherent-cut download (ONLY called at Phase E checkpoint cut!)
    void download_state(V3HostState& st) const {
        st.cfg.num_nodes = N;
        st.num_tiles     = num_tiles;
        const auto* cur  = static_cast<const uint32_t*>([b_cursors contents]);
        st.hot_act_cursor = cur[CUR_ACT];
        st.cold_cursor    = cur[CUR_COLD];

        st.node_z.resize(size_t(N) * V3_DIM);
        const auto* hz = static_cast<const _Float16*>([b_node_z contents]);
        for (size_t i = 0; i < st.node_z.size(); ++i) st.node_z[i] = float(hz[i]);

        st.node_active.resize(N);
        std::memcpy(st.node_active.data(), [b_node_active contents], N);
        st.node_edge_dst.resize(size_t(N) * V3_K_EDGES);
        std::memcpy(st.node_edge_dst.data(), [b_node_edge_dst contents], st.node_edge_dst.size() * sizeof(uint32_t));
        st.node_edge_w.resize(size_t(N) * V3_K_EDGES);
        std::memcpy(st.node_edge_w.data(), [b_node_edge_w contents], st.node_edge_w.size() * sizeof(float));
        st.node_edge_dz.resize(size_t(N) * V3_K_EDGES * V3_DIM);
        std::memcpy(st.node_edge_dz.data(), [b_node_edge_dz contents], st.node_edge_dz.size() * sizeof(float));
        st.node_hist_act.resize(size_t(N) * V3_HIST_SLOTS);
        std::memcpy(st.node_hist_act.data(), [b_node_hist_act contents], st.node_hist_act.size() * sizeof(uint32_t));
        st.node_region.resize(N);
        std::memcpy(st.node_region.data(), [b_node_region contents], st.node_region.size() * sizeof(uint32_t));
        st.node_elig.resize(N);
        std::memcpy(st.node_elig.data(), [b_node_elig contents], st.node_elig.size() * sizeof(float));
        st.node_fatigue.resize(N);
        std::memcpy(st.node_fatigue.data(), [b_node_fatigue contents], st.node_fatigue.size() * sizeof(float));
        st.node_visits.resize(N);
        std::memcpy(st.node_visits.data(), [b_node_visits contents], st.node_visits.size() * sizeof(uint32_t));

        st.hot_acts.resize(hot_cap);
        std::memcpy(st.hot_acts.data(), [b_hot_acts contents], st.hot_acts.size() * sizeof(CausalActRecordV3));
        st.cold_summaries.resize(cold_cap);
        std::memcpy(st.cold_summaries.data(), [b_cold_sum contents], st.cold_summaries.size() * sizeof(ColdSummaryV3));
        st.frontiers.resize(F + spare_pool);
        std::memcpy(st.frontiers.data(), [b_frontiers contents], st.frontiers.size() * sizeof(FrontierV3));
        st.regions.resize(V3_NUM_REGIONS);
        std::memcpy(st.regions.data(), [b_regions contents], st.regions.size() * sizeof(RegionParamsV3));
        st.progs.resize(V3_MAX_PROGS);
        std::memcpy(st.progs.data(), [b_progs contents], st.progs.size() * sizeof(MicroProgramV3));
    }
};

static MicroProgramV3 make_custom_vivarium_program_4() {
    MicroProgramV3 p{};
    p.motif_id     = 4u;
    p.law_version  = 2u;
    p.cadence_dt   = 1.15f;
    p.fork_thresh  = 0.32f;
    p.retro_thresh = 0.42f;
    p.lr_mult      = 1.25f;
    p.code[0] = {MOP_PREDICT_CTX,  0, 0, 2, 168u, 0}; // exploratory blend alpha=0.656
    p.code[1] = {MOP_MOD_SCALE,    0, 5, 0, 280u, 0}; // scale by novelty_bias
    p.code[2] = {MOP_SOFT_RESOLVE, 1, 0, 0, 256u, 0};
    p.code[3] = {MOP_SPROUT_IF,    0, 1, 0, 268u, 0}; // 1.047 threshold
    p.code[4] = {MOP_HIST_ATTN,    2, 1, 0, 256u, 0};
    p.code[5] = {MOP_EMIT_ACT,     0, 2, 0, 0u,   0};
    p.code[6] = {MOP_PLASTICITY,   0, 1, 2, 320u, 0}; // 1.25x lr
    p.code[7] = {MOP_FORK_IF,      0, 0, 0, 82u,  0}; // 0.32
    p.code[8] = {MOP_RETRO_IF,     0, 0, 0, 108u, 0}; // 0.42
    p.code[9] = {MOP_HALT,         0, 0, 0, 0u,   0};
    p.instr_count  = 10u;
    p.program_hash = hash_microprogram(p);
    return p;
}

static void parse_cli(int argc, char** argv, V3InitConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_u32 = [&]() -> uint32_t {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return uint32_t(std::strtoul(argv[++i], nullptr, 10));
        };
        auto next_str = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return std::string(argv[++i]);
        };
        if (a == "--nodes")          cfg.num_nodes     = next_u32();
        else if (a == "--frontiers") cfg.num_frontiers = next_u32();
        else if (a == "--wall-sec")  cfg.wall_sec      = next_u32();
        else if (a == "--quantum")   cfg.quantum_steps = next_u32();
        else if (a == "--device")    cfg.device_id     = int(next_u32());
        else if (a == "--seed")      cfg.seed          = next_u32();
        else if (a == "--tag")       cfg.tag           = next_str();
        else if (a == "--ckpt")      cfg.ckpt_path     = next_str();
    }
    if (cfg.quantum_steps == 0u) cfg.quantum_steps = 8u;
    if (cfg.wall_sec == 0u)      cfg.wall_sec      = 5u;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        V3InitConfig cfg;
        parse_cli(argc, argv, cfg);

        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        id<MTLDevice> device = nil;
        if (devices && devices.count > 0) {
            NSUInteger idx = (cfg.device_id >= 0 && NSUInteger(cfg.device_id) < devices.count)
                             ? NSUInteger(cfg.device_id) : 0;
            device = devices[idx];
        } else {
            device = MTLCreateSystemDefaultDevice();
        }
        if (!device) {
            std::fprintf(stderr, "No Metal device found.\n");
            return 1;
        }

        MetalV3Engine eng;
        if (!eng.init_pipelines(device)) return 1;

        V3HostState init_st = build_v3_initial_state(cfg);
        eng.upload_state(init_st, cfg.quantum_steps, 1u);

        SplitMixV3 rng(cfg.seed ^ 0x9E3779B9u);
        auto t_start = std::chrono::steady_clock::now();
        auto elapsed_sec = [&]() -> double {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        };

        const double total_s = double(cfg.wall_sec);
        const double t_end_a = total_s * 0.22;
        const double t_end_b = total_s * 0.48;
        const double t_end_c = total_s * 0.74;
        const double t_end_d = total_s * 0.96;

        // --------------------------------------------------------------------
        // Phase A: Endogenous Silence 1 (I_ext = 0)
        // --------------------------------------------------------------------
        uint64_t a_acts_0  = eng.total_stats[STAT_ACTIVATIONS];
        uint64_t a_trans_0 = eng.total_stats[STAT_TRANSITIONS];
        do {
            if (!eng.run_16_waves(true)) return 1;
        } while (elapsed_sec() < t_end_a);
        uint64_t silence1_new_acts    = eng.total_stats[STAT_ACTIVATIONS] - a_acts_0;
        uint64_t silence1_transitions = eng.total_stats[STAT_TRANSITIONS] - a_trans_0;

        // --------------------------------------------------------------------
        // Phase B: Bounded Sensory Perturbation + Consequence Grounding + Rare Pin
        // --------------------------------------------------------------------
        uint32_t next_corr_id = 1000u;
        do {
            std::vector<SensoryEventV3> perturb_evs(32u);
            std::vector<SensoryEventV3> ground_evs(32u);
            for (uint32_t i = 0; i < 32u; ++i) {
                uint32_t cid  = next_corr_id++;
                uint32_t tile = rng.next_u32() % eng.num_tiles;
                bool rare     = ((i & 7u) == 0u);
                SensoryEventV3 pe{};
                pe.corr_id           = cid;
                pe.target_tile       = tile;
                pe.is_rare_exception = rare ? 1u : 0u;
                pe.is_grounding      = 0u;
                float n2 = 0.0f;
                for (uint32_t d = 0; d < V3_DIM; ++d) {
                    pe.z_obs[d] = rng.next_signed();
                    n2 += pe.z_obs[d] * pe.z_obs[d];
                }
                float inv = 1.0f / std::sqrt(n2 + 1e-6f);
                for (uint32_t d = 0; d < V3_DIM; ++d) pe.z_obs[d] *= inv;
                for (uint32_t o = 0; o < V3_D_OUT; ++o) {
                    pe.y_obs[o] = std::tanh(pe.z_obs[o] * 0.8f - pe.z_obs[o + 4u] * 0.4f);
                }
                perturb_evs[i] = pe;

                SensoryEventV3 ge = pe;
                ge.is_grounding = 1u;
                ground_evs[i] = ge;
            }
            if (!eng.run_16_waves(false, &perturb_evs)) return 1;
            if (!eng.run_16_waves(false, &ground_evs))  return 1;
        } while (elapsed_sec() < t_end_b);

        // --------------------------------------------------------------------
        // Phase C: 5 Live Vivarium ControlDeltaV3 Interventions (incl. Design D Swap)
        // --------------------------------------------------------------------
        MicroProgramV3 custom_p4 = make_custom_vivarium_program_4();
        bool custom_prog_verified = verify_microprogram(custom_p4);
        if (!custom_prog_verified) {
            std::fprintf(stderr, "Custom Design D microprogram failed static verifier!\n");
            return 1;
        }

        ControlDeltaV3 deltas[5] = {};
        // 1. Boost modulation on region 0
        deltas[0].op            = CTRL_SET_MODULATION;
        deltas[0].target_region = 0u;
        deltas[0].values[0] = 1.05f; deltas[0].values[1] = 0.12f; deltas[0].values[2] = 1.00f;
        deltas[0].values[3] = 0.03f; deltas[0].values[4] = 0.28f; deltas[0].values[5] = 0.45f;

        // 2. Temporary freeze on region 1
        deltas[1].op            = CTRL_SET_FREEZE_MASK;
        deltas[1].target_region = 1u;
        deltas[1].mask_or_flag  = V3_FREEZE_GEOM | V3_FREEZE_SPROUT;

        // 3. Hot-swap custom verified Design D MicroProgramV3 at motif_id=4 across all regions
        deltas[2].op            = CTRL_SWAP_MICROPROG;
        deltas[2].target_region = 0xFFFFFFFFu;
        deltas[2].target_prog   = 4u;
        deltas[2].custom_prog   = custom_p4;

        // 4. Adjust plasticity_lr across all regions
        deltas[3].op            = CTRL_SET_PLASTICITY_LR;
        deltas[3].target_region = 0xFFFFFFFFu;
        deltas[3].scalar_param  = 0.022f;

        // 5. Unfreeze region 1 and confirm region law = 4
        deltas[4].op            = CTRL_SET_FREEZE_MASK;
        deltas[4].target_region = 1u;
        deltas[4].mask_or_flag  = 0u;

        uint32_t deltas_applied = 0u;
        double c_start = elapsed_sec();
        double c_span  = std::max(0.05, t_end_c - c_start);
        for (uint32_t k = 0; k < 5u; ++k) {
            if (!eng.run_16_waves(false, nullptr, &deltas[k])) return 1;
            ++deltas_applied;
            double slice_end = c_start + c_span * double(k + 1u) / 5.0;
            while (elapsed_sec() < slice_end) {
                if (!eng.run_16_waves(false)) return 1;
            }
        }

        // --------------------------------------------------------------------
        // Phase D: Endogenous Silence 2 (I_ext = 0) under Custom Design D Law
        // --------------------------------------------------------------------
        uint64_t d_acts_0  = eng.total_stats[STAT_ACTIVATIONS];
        uint64_t d_trans_0 = eng.total_stats[STAT_TRANSITIONS];
        do {
            if (!eng.run_16_waves(true)) return 1;
        } while (elapsed_sec() < t_end_d);
        uint64_t silence2_new_acts    = eng.total_stats[STAT_ACTIVATIONS] - d_acts_0;
        uint64_t silence2_transitions = eng.total_stats[STAT_TRANSITIONS] - d_trans_0;

        CompactSummaryV3 summary = eng.query_compact_summary();
        double runtime_wall_ms = elapsed_sec() * 1000.0;

        // --------------------------------------------------------------------
        // Phase E: Coherent-Cut SC19V4 Save -> Load -> Fresh Metal Upload -> 32-Wave Continuation
        // --------------------------------------------------------------------
        V3HostState cut_st;
        eng.download_state(cut_st);

        double geom_eff_rank = compute_geom_eff_rank(cut_st.node_z, cut_st.node_active);
        double visit_gini    = compute_visit_gini(cut_st.node_visits, cut_st.node_active);

        // Verify causal links & finite values on recent hot ring sample
        bool causal_links_ok = true;
        bool evidence_immut_ok = true;
        uint32_t sample_n = std::min<uint32_t>(2048u, cut_st.hot_act_cursor);
        for (uint32_t i = 0; i < sample_n; ++i) {
            uint32_t slot = (cut_st.hot_act_cursor - 1u - i) % uint32_t(cut_st.hot_acts.size());
            const auto& a = cut_st.hot_acts[slot];
            if (a.act_id == 0u) continue;
            if (a.orig_node_id >= cut_st.cfg.num_nodes || a.traj_id == 0u ||
                (a.parent_act_id != 0u && a.parent_act_id >= a.act_id)) {
                causal_links_ok = false;
            }
            for (uint32_t o = 0; o < V3_D_OUT; ++o) {
                if (!std::isfinite(a.y_outcome[o]) || !std::isfinite(a.y_pred[o]) || !std::isfinite(a.y_h2[o])) {
                    evidence_immut_ok = false;
                }
            }
        }

        bool sc19v4_save_ok = save_sc19v4(cfg.ckpt_path, cut_st, summary.transitions_completed, summary.law_version);
        V3HostState loaded_st;
        Sc19V4Header loaded_hdr{};
        bool sc19v4_load_ok = sc19v4_save_ok && load_sc19v4(cfg.ckpt_path, loaded_st, loaded_hdr);

        uint64_t cont_trans = 0;
        uint64_t cont_acts  = 0;
        bool     cont_finite_ok = false;
        if (sc19v4_load_ok) {
            MetalV3Engine eng_cont;
            if (eng_cont.init_pipelines(device)) {
                eng_cont.upload_state(loaded_st, cfg.quantum_steps, loaded_hdr.law_version);
                bool ok1 = eng_cont.run_16_waves(true);
                bool ok2 = ok1 && eng_cont.run_16_waves(true);
                if (ok2) {
                    CompactSummaryV3 cs = eng_cont.query_compact_summary();
                    cont_trans     = cs.transitions_completed;
                    cont_acts      = cs.activations_published;
                    cont_finite_ok = (cs.finite_ok != 0u);
                }
            }
        }
        bool sc19v4_roundtrip = sc19v4_save_ok && sc19v4_load_ok &&
                                (cont_trans > 0) && (cont_acts > 0) && cont_finite_ok;

        double trans_per_sec = (runtime_wall_ms > 0.0)
            ? (double(summary.transitions_completed) / (runtime_wall_ms * 1e-3)) : 0.0;

        std::printf("{\n");
        std::printf("  \"design\": \"B+D_hybrid_v3\",\n");
        std::printf("  \"backend\": \"metal\",\n");
        std::printf("  \"device_name\": \"%s\",\n", [[device name] UTF8String]);
        std::printf("  \"tag\": \"%s\",\n", cfg.tag.c_str());
        std::printf("  \"num_nodes\": %u,\n", eng.N);
        std::printf("  \"num_tiles\": %u,\n", eng.num_tiles);
        std::printf("  \"num_frontiers\": %u,\n", eng.F);
        std::printf("  \"quantum_steps\": %u,\n", cfg.quantum_steps);
        std::printf("  \"seed\": %u,\n", cfg.seed);
        std::printf("  \"wall_sec_target\": %u,\n", cfg.wall_sec);
        std::printf("  \"wall_ms\": %.2f,\n", runtime_wall_ms);
        std::printf("  \"transitions_completed\": %llu,\n", (unsigned long long)summary.transitions_completed);
        std::printf("  \"transitions_per_sec\": %.2f,\n", trans_per_sec);
        std::printf("  \"activations_published\": %llu,\n", (unsigned long long)summary.activations_published);
        std::printf("  \"cold_summaries_written\": %llu,\n", (unsigned long long)summary.cold_summaries_written);
        std::printf("  \"nodes_sprouted\": %llu,\n", (unsigned long long)summary.nodes_sprouted);
        std::printf("  \"nodes_pruned\": %llu,\n", (unsigned long long)summary.nodes_pruned);
        std::printf("  \"edges_rewired\": %llu,\n", (unsigned long long)summary.edges_rewired);
        std::printf("  \"weak_forks_spawned\": %llu,\n", (unsigned long long)summary.weak_forks_spawned);
        std::printf("  \"convergences\": %llu,\n", (unsigned long long)summary.convergences);
        std::printf("  \"retro_branches\": %llu,\n", (unsigned long long)summary.retro_branches);
        std::printf("  \"unmatched_gaps\": %llu,\n", (unsigned long long)summary.unmatched_gaps);
        std::printf("  \"cross_tile_msgs\": %llu,\n", (unsigned long long)summary.cross_tile_msgs);
        std::printf("  \"deferred_or_rejected\": %llu,\n", (unsigned long long)summary.deferred_or_rejected);
        std::printf("  \"sensory_perturbed\": %llu,\n", (unsigned long long)summary.sensory_perturbed);
        std::printf("  \"outcomes_grounded\": %llu,\n", (unsigned long long)summary.outcomes_grounded);
        std::printf("  \"custom_prog_execs\": %llu,\n", (unsigned long long)summary.custom_prog_execs);
        std::printf("  \"silence1_new_acts\": %llu,\n", (unsigned long long)silence1_new_acts);
        std::printf("  \"silence1_transitions\": %llu,\n", (unsigned long long)silence1_transitions);
        std::printf("  \"silence2_new_acts\": %llu,\n", (unsigned long long)silence2_new_acts);
        std::printf("  \"silence2_transitions\": %llu,\n", (unsigned long long)silence2_transitions);
        std::printf("  \"control_deltas_applied\": %u,\n", deltas_applied);
        std::printf("  \"law_version\": %u,\n", summary.law_version);
        std::printf("  \"active_nodes_est\": %u,\n", summary.active_nodes_est);
        std::printf("  \"active_frontiers_est\": %u,\n", summary.active_frontiers_est);
        std::printf("  \"mean_energy\": %.4f,\n", summary.mean_energy);
        std::printf("  \"mean_pred_mse\": %.6f,\n", summary.mean_pred_mse);
        std::printf("  \"mean_pred_norm\": %.4f,\n", summary.mean_pred_norm);
        std::printf("  \"hot_act_occupancy\": %.4f,\n", summary.hot_act_occupancy);
        std::printf("  \"geom_eff_rank\": %.4f,\n", geom_eff_rank);
        std::printf("  \"visit_gini\": %.4f,\n", visit_gini);
        std::printf("  \"finite_ok\": %s,\n", summary.finite_ok ? "true" : "false");
        std::printf("  \"causal_links_ok\": %s,\n", causal_links_ok ? "true" : "false");
        std::printf("  \"evidence_immutable_ok\": %s,\n", evidence_immut_ok ? "true" : "false");
        std::printf("  \"sc19v4_save_ok\": %s,\n", sc19v4_save_ok ? "true" : "false");
        std::printf("  \"sc19v4_load_ok\": %s,\n", sc19v4_load_ok ? "true" : "false");
        std::printf("  \"sc19v4_cont_transitions\": %llu,\n", (unsigned long long)cont_trans);
        std::printf("  \"sc19v4_cont_new_acts\": %llu,\n", (unsigned long long)cont_acts);
        std::printf("  \"sc19v4_cont_finite_ok\": %s,\n", cont_finite_ok ? "true" : "false");
        std::printf("  \"sc19v4_roundtrip\": %s,\n", sc19v4_roundtrip ? "true" : "false");
        std::printf("  \"host_syncs\": %llu,\n", (unsigned long long)eng.host_syncs);
        std::printf("  \"h2d_bytes_init\": %llu,\n", (unsigned long long)eng.h2d_bytes_init);
        std::printf("  \"d2h_bytes_runtime\": %llu\n", (unsigned long long)eng.d2h_bytes_runtime);
        std::printf("}\n");
    }
    return 0;
}
