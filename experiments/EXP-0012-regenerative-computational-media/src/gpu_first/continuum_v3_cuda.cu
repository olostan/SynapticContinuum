// ============================================================================
// ContinuumGPU v3 — Full GPU-First CUDA Engine (Design B + Design D Hybrid)
// & Integrated 5-Phase Developmental Stress Probe
// ============================================================================
// Compile:
//   nvcc -std=c++17 -O3 -arch=sm_86 \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src/gpu_first \
//     experiments/EXP-0012-regenerative-computational-media/src/gpu_first/continuum_v3_cuda.cu \
//     -o continuum_v3_cuda
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>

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

static constexpr uint32_t V3_TILE_LOCAL_CAP = 512u;
static constexpr uint32_t V3_BLOCK_DIM      = 128u;
static constexpr uint32_t V3_WAVES_PER_GRAPH = 16u;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                  \
                         __FILE__, __LINE__, cudaGetErrorString(err__));       \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

enum V3StatIdx : uint32_t {
    V3_STAT_TRANSITIONS       = 0,
    V3_STAT_ACTIVATIONS       = 1,
    V3_STAT_COLD_WRITTEN      = 2,
    V3_STAT_NODES_SPROUTED    = 3,
    V3_STAT_NODES_PRUNED      = 4,
    V3_STAT_EDGES_REWIRED     = 5,
    V3_STAT_WEAK_FORKS        = 6,
    V3_STAT_CONVERGENCES      = 7,
    V3_STAT_RETRO_BRANCHES    = 8,
    V3_STAT_UNMATCHED_GAPS    = 9,
    V3_STAT_CROSS_TILE_MSGS   = 10,
    V3_STAT_DEFERRED_REJECTED = 11,
    V3_STAT_SENSORY_PERTURBED = 12,
    V3_STAT_OUTCOMES_GROUNDED = 13,
    V3_STAT_CUSTOM_PROG_EXECS = 14,
    V3_STAT_COUNT             = 15
};

struct V3DeviceContext {
    // Node SoA
    __half*   node_z;          // [N * V3_DIM]
    uint32_t* node_active;     // [N] (0 = reserve/dormant, 1 = active)
    uint32_t* node_edge_dst;   // [N * V3_K_EDGES]
    float*    node_edge_w;     // [N * V3_K_EDGES]
    float*    node_edge_dz;    // [N * V3_K_EDGES * V3_DIM]
    uint32_t* node_hist_act;   // [N * V3_HIST_SLOTS]
    uint32_t* node_region;     // [N]
    float*    node_elig;       // [N]
    float*    node_fatigue;    // [N]
    uint32_t* node_visits;     // [N]

    // Regions, microprograms, frontiers, causal memory pools
    RegionParamsV3*    regions;        // [V3_NUM_REGIONS]
    MicroProgramV3*    progs;          // [V3_MAX_PROGS]
    FrontierV3*        frontiers;      // [frontier_cap = 2 * F]
    uint32_t*          frontier_state; // [frontier_cap] atomic mirror (0=free,1=active,2=weak,3=retro)
    CausalActRecordV3* hot_acts;       // [hot_act_cap]
    ColdSummaryV3*     cold_summaries; // [cold_cap]

    // Double-buffered per-tile mailboxes
    uint32_t* mailbox_data[2];   // [num_tiles * mailbox_cap]
    uint32_t* mailbox_count[2];  // [num_tiles]

    // Global atomic cursors & telemetry
    uint32_t*           hot_act_cursor;
    uint32_t*           archive_cursor;
    uint32_t*           cold_cursor;
    uint32_t*           spare_cursor;
    uint32_t*           global_law_ver;
    unsigned long long* stats;        // [V3_STAT_COUNT]
    float*              pred_mse_acc; // [2]: [0]=sum_mse, [1]=count

    // Staging buffers for bounded sensory, live control, compact telemetry
    SensoryEventV3*   sensory_events; // [V3_MAX_SENSORY]
    ControlDeltaV3*   control_delta;  // [1]
    CompactSummaryV3* summary_out;    // [1]

    // Dimensions
    uint32_t num_nodes;
    uint32_t num_tiles;
    uint32_t num_frontiers;
    uint32_t frontier_cap;
    uint32_t hot_act_cap;
    uint32_t cold_cap;
    uint32_t mailbox_cap;
    uint32_t steps_per_quantum;
};

__device__ __forceinline__ uint32_t v3_hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ bool v3_push_mailbox(
    uint32_t* mailbox_data,
    uint32_t* mailbox_count,
    uint32_t  tile_id,
    uint32_t  mailbox_cap,
    uint32_t  fid)
{
    uint32_t pos = atomicAdd(&mailbox_count[tile_id], 1u);
    if (pos < mailbox_cap) {
        mailbox_data[(size_t)tile_id * mailbox_cap + pos] = fid;
        return true;
    }
    return false;
}

__device__ __forceinline__ void v3_normalize16(float* v) {
    float n2 = 0.0f;
    #pragma unroll
    for (uint32_t d = 0u; d < V3_DIM; ++d) n2 += v[d] * v[d];
    float inv = rsqrtf(n2 + 1e-6f);
    #pragma unroll
    for (uint32_t d = 0u; d < V3_DIM; ++d) v[d] *= inv;
}

// ============================================================================
// Device Micro-Op Building Blocks (Shared by Canonical Fast-Path & Design D)
// ============================================================================

__device__ __forceinline__ void v3_op_predict_ctx(
    const FrontierV3& fr,
    const float* z_u,
    const RegionParamsV3& rp,
    uint32_t motif_id,
    float alpha,
    uint32_t rng_base,
    float* z_next)
{
    const float gain    = rp.mod_vec[0];
    const float inhibit = rp.mod_vec[1];
    const float tempo   = rp.mod_vec[2];
    const float nov_b   = rp.mod_vec[5];
    const uint32_t m = motif_id & 3u;
    const float a = fminf(0.90f, fmaxf(0.15f, alpha));

    #pragma unroll
    for (uint32_t d = 0u; d < V3_DIM; ++d) {
        float c  = fr.z_ctx[d];
        float h  = fr.h_carry[d];
        float zu = z_u[d];
        float v  = 0.0f;
        if (m == 0u) {
            v = (a * c + (1.0f - a) * 0.75f * zu + (1.0f - a) * 0.25f * h) * gain - 0.08f * inhibit * h;
        } else if (m == 1u) {
            v = (0.35f * c + 0.25f * zu + 0.40f * h) * gain;
        } else if (m == 2u) {
            float rot = fr.z_ctx[(d + 5u) & 15u] - fr.h_carry[(d + 11u) & 15u];
            float jitter = ((float)(v3_hash32(rng_base + d) & 1023u) * (1.0f / 512.0f) - 1.0f);
            v = a * c + 0.25f * zu + 0.22f * nov_b * rot + 0.12f * fr.uncertainty * jitter;
        } else {
            v = (0.25f * c + 0.50f * zu + 0.25f * h) * (1.0f - 0.15f * inhibit);
        }
        v *= (0.75f + 0.25f * tempo);
        z_next[d] = v;
    }
    v3_normalize16(z_next);
}

__device__ __forceinline__ void v3_op_soft_resolve(
    const V3DeviceContext& ctx,
    const __half s_node_z[V3_TILE_NODES][V3_DIM],
    const uint32_t* s_active,
    const float* s_fatigue,
    uint32_t tile_base,
    uint32_t tile_len,
    uint32_t u,
    uint32_t lu,
    const float* z_u,
    const float* z_next,
    uint32_t rng_base,
    uint32_t& best_node,
    float& best_dist2,
    uint32_t& second_node,
    uint32_t& weak_edge_idx,
    uint32_t& near_node_0,
    uint32_t& near_node_1)
{
    best_node = u;
    float best_score = -1e30f;
    best_dist2 = 1e30f;
    second_node = u;
    float second_score = -1e30f;
    weak_edge_idx = 0u;
    float weak_edge_w = 1e30f;

    const size_t edge_base = (size_t)u * V3_K_EDGES;
    for (uint32_t e = 0u; e < V3_K_EDGES; ++e) {
        uint32_t dst = ctx.node_edge_dst[edge_base + e];
        if (dst >= ctx.num_nodes) dst = tile_base + ((lu + e + 1u) % tile_len);
        float w = ctx.node_edge_w[edge_base + e];
        if (w < weak_edge_w) {
            weak_edge_w = w;
            weak_edge_idx = e;
        }
        const bool in_tile = (dst >= tile_base && dst < tile_base + tile_len);
        const uint32_t d_lu = in_tile ? (dst - tile_base) : 0u;
        const bool is_act = in_tile ? (s_active[d_lu] != 0u) : (ctx.node_active[dst] != 0u);
        if (!is_act) continue;

        const float* dz_ptr = ctx.node_edge_dz + (edge_base + e) * V3_DIM;
        float dist2 = 0.0f;
        #pragma unroll
        for (uint32_t d = 0u; d < V3_DIM; ++d) {
            float zd = in_tile ? __half2float(s_node_z[d_lu][d])
                               : __half2float(ctx.node_z[(size_t)dst * V3_DIM + d]);
            float pred_d = z_u[d] + dz_ptr[d];
            float diff = z_next[d] - (0.65f * zd + 0.35f * pred_d);
            dist2 += diff * diff;
        }
        float fat = in_tile ? s_fatigue[d_lu] : ctx.node_fatigue[dst];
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

    near_node_0 = tile_base + ((lu + 1u) % tile_len);
    near_node_1 = tile_base + ((lu + 7u) % tile_len);
    float near_d0 = 1e30f;
    float near_d1 = 1e30f;

    const uint32_t stride = 1u + (rng_base & 15u);
    for (uint32_t p = 0u; p < 8u; ++p) {
        uint32_t p_lu = (lu + 1u + p * stride) % tile_len;
        if (p_lu == lu || s_active[p_lu] == 0u) continue;
        float dist2 = 0.0f;
        #pragma unroll
        for (uint32_t d = 0u; d < V3_DIM; ++d) {
            float diff = z_next[d] - __half2float(s_node_z[p_lu][d]);
            dist2 += diff * diff;
        }
        uint32_t cand_node = tile_base + p_lu;
        if (dist2 < near_d0) {
            near_d1 = near_d0; near_node_1 = near_node_0;
            near_d0 = dist2;   near_node_0 = cand_node;
        } else if (dist2 < near_d1) {
            near_d1 = dist2;   near_node_1 = cand_node;
        }
        float score = 0.72f - 0.55f * dist2 - 0.25f * s_fatigue[p_lu];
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
}

__device__ __forceinline__ void v3_op_hist_attn(
    const V3DeviceContext& ctx,
    const FrontierV3& fr,
    uint32_t u,
    uint32_t near_node_0,
    uint32_t near_node_1,
    const float* z_next,
    float* y_pred,
    float* y_h2,
    float* z_hist,
    bool& converged,
    float& endo_err)
{
    uint32_t hist_slots[6];
    #pragma unroll
    for (uint32_t h = 0u; h < V3_HIST_SLOTS; ++h) {
        hist_slots[h] = ctx.node_hist_act[(size_t)u * V3_HIST_SLOTS + h];
    }
    hist_slots[4] = ctx.node_hist_act[(size_t)near_node_0 * V3_HIST_SLOTS + 0u];
    hist_slots[5] = ctx.node_hist_act[(size_t)near_node_1 * V3_HIST_SLOTS + 0u];

    #pragma unroll
    for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
        y_pred[o] = 0.0f;
        y_h2[o]   = 0.0f;
    }
    #pragma unroll
    for (uint32_t d = 0u; d < V3_DIM; ++d) z_hist[d] = 0.0f;

    float w_sum = 1e-5f;
    float y_ref[V3_D_OUT] = {0.0f, 0.0f, 0.0f, 0.0f};
    converged = false;

    for (uint32_t k = 0u; k < 6u; ++k) {
        uint32_t slot = hist_slots[k] % ctx.hot_act_cap;
        const CausalActRecordV3& rec = ctx.hot_acts[slot];
        float sim = 0.0f;
        #pragma unroll
        for (uint32_t d = 0u; d < V3_DIM; ++d) sim += z_next[d] * rec.z_act[d];

        bool shared_anc = (rec.traj_id == fr.traj_id) ||
                          (rec.act_id == fr.head_act_id) ||
                          (rec.parent_act_id == fr.head_act_id);
        if (!shared_anc && rec.orig_node_id == u && sim > 0.960f) {
            converged = true;
        }
        float logit = sim * 2.5f + (shared_anc ? 0.35f : 0.0f) + (k < 4u ? 0.15f : 0.0f);
        logit = fmaxf(-8.0f, fminf(8.0f, logit));
        float aw = expf(logit) * fmaxf(0.1f, rec.credit_weight);
        w_sum += aw;
        const bool is_grounded = ((rec.flags & V3_ACT_GROUNDED) != 0u);
        #pragma unroll
        for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
            float y_src = is_grounded ? rec.y_outcome[o] : rec.y_pred[o];
            y_pred[o] += aw * y_src;
            y_h2[o]   += aw * rec.y_h2[o];
            y_ref[o]  += aw * rec.y_outcome[o];
        }
        #pragma unroll
        for (uint32_t d = 0u; d < V3_DIM; ++d) {
            z_hist[d] += aw * rec.z_act[d];
        }
    }

    // ColdSummaryV3 associative fallback when cold archival has records
    uint32_t cold_cnt = *ctx.cold_cursor;
    if (cold_cnt > 0u) {
        uint32_t c_bound = (cold_cnt < ctx.cold_cap) ? cold_cnt : ctx.cold_cap;
        uint32_t c_slot  = (u ^ (fr.logical_time >> 2u)) % c_bound;
        const ColdSummaryV3& csum = ctx.cold_summaries[c_slot];
        if (csum.act_id != 0u) {
            float csim = 0.0f;
            #pragma unroll
            for (uint32_t d = 0u; d < V3_DIM; ++d) csim += z_next[d] * csum.z_geom[d];
            float clogit = fmaxf(-8.0f, fminf(8.0f, csim * 2.0f - 0.15f));
            float cw = expf(clogit) * fmaxf(0.1f, csum.credit_weight) * 0.65f;
            w_sum += cw;
            #pragma unroll
            for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
                y_pred[o] += cw * csum.y_outcome[o];
                y_h2[o]   += cw * (csum.y_outcome[(o + 1u) & 3u] * 0.8f);
                y_ref[o]  += cw * csum.y_outcome[o];
            }
            #pragma unroll
            for (uint32_t d = 0u; d < V3_DIM; ++d) {
                z_hist[d] += cw * csum.z_geom[d];
            }
        }
    }

    float inv_w = 1.0f / w_sum;
    #pragma unroll
    for (uint32_t d = 0u; d < V3_DIM; ++d) z_hist[d] *= inv_w;

    float err_sq = 0.0f;
    #pragma unroll
    for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
        float geom_y1 = z_next[o] * 0.70f + z_next[o + 4u] * 0.30f;
        float geom_y2 = z_hist[o + 8u] * 0.55f + fr.h_carry[o + 12u] * 0.45f;
        float yp = tanhf(0.75f * (y_pred[o] * inv_w) + 0.25f * geom_y1);
        float yh = tanhf(0.65f * (y_h2[o] * inv_w)   + 0.35f * geom_y2);
        float yr = tanhf(y_ref[o] * inv_w);
        float diff_y = yp - yr;
        float diff_g = yp - tanhf(geom_y1);
        err_sq += diff_y * diff_y + 0.65f * diff_g * diff_g;
        y_pred[o] = yp;
        y_h2[o]   = yh;
    }
    endo_err = sqrtf(0.25f * err_sq);
}

__device__ __forceinline__ uint32_t v3_op_emit_act(
    V3DeviceContext& ctx,
    const FrontierV3& fr,
    const RegionParamsV3& rp,
    uint32_t u,
    uint32_t act_flags,
    const float* z_next,
    const float* y_pred,
    const float* y_h2,
    float pred_err_snap,
    uint32_t* s_stats)
{
    uint32_t act_idx = atomicAdd(ctx.hot_act_cursor, 1u);
    uint32_t act_slot = act_idx % ctx.hot_act_cap;
    // Preserve V3_ACT_PINNED_RARE slots by probing up to 4 adjacent slots
    for (uint32_t probe = 0u; probe < 4u; ++probe) {
        if ((ctx.hot_acts[act_slot].flags & V3_ACT_PINNED_RARE) == 0u) break;
        act_slot = (act_slot + 1u) % ctx.hot_act_cap;
    }
    uint32_t new_act_id = act_idx + 1u;

    CausalActRecordV3 rec;
    rec.act_id        = new_act_id;
    rec.parent_act_id = fr.head_act_id;
    rec.orig_node_id  = u;
    rec.traj_id       = fr.traj_id;
    rec.logical_time  = fr.logical_time + 1u;
    rec.flags         = act_flags
                      | ((fr.status == 2u) ? V3_ACT_WEAK_FORK : 0u)
                      | ((fr.status == 3u) ? V3_ACT_RETRO_BRANCH : 0u);
    rec.corr_id       = fr.pending_corr_id;
    rec.credit_weight = fminf(1.5f, fmaxf(0.1f, 0.5f + 0.5f * fr.salience));
    rec.energy_snap   = fr.energy;
    rec.pred_err_snap = pred_err_snap;
    #pragma unroll
    for (uint32_t d = 0u; d < V3_DIM; ++d) rec.z_act[d] = z_next[d];
    #pragma unroll
    for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
        rec.y_pred[o]    = y_pred[o];
        rec.y_h2[o]      = y_h2[o];
        rec.y_outcome[o] = (fr.pending_corr_id == 0u) ? y_pred[o] : 0.0f;
    }
    #pragma unroll
    for (uint32_t m = 0u; m < V3_D_MOD; ++m) rec.m_snap[m] = rp.mod_vec[m];
    rec._pad[0] = 0u;
    rec._pad[1] = 0u;

    ctx.hot_acts[act_slot] = rec;
    ctx.node_hist_act[(size_t)u * V3_HIST_SLOTS + (new_act_id & (V3_HIST_SLOTS - 1u))] = act_slot;
    atomicAdd(&s_stats[V3_STAT_ACTIVATIONS], 1u);
    return new_act_id;
}

__device__ __forceinline__ void v3_op_plasticity(
    __half s_node_z[V3_TILE_NODES][V3_DIM],
    float* s_elig,
    float* s_fatigue,
    uint32_t* s_dirty,
    const RegionParamsV3& rp,
    const FrontierV3& fr,
    uint32_t lu,
    uint32_t tile_len,
    const float* z_u,
    const float* z_next,
    float lr_mult)
{
    if ((rp.freeze_mask & V3_FREEZE_GEOM) != 0u) return;
    float eff_lr = rp.plasticity_lr * rp.mod_vec[3] * lr_mult;
    if (eff_lr <= 0.0f) return;

    float z_upd[V3_DIM];
    float n2 = 0.0f;
    #pragma unroll
    for (uint32_t d = 0u; d < V3_DIM; ++d) {
        float v = z_u[d] + eff_lr * (z_next[d] - z_u[d]);
        z_upd[d] = v;
        n2 += v * v;
    }
    float inv = rsqrtf(n2 + 1e-6f);
    #pragma unroll
    for (uint32_t d = 0u; d < V3_DIM; ++d) {
        s_node_z[lu][d] = __float2half(z_upd[d] * inv);
    }
    s_elig[lu]    = fminf(1.0f, s_elig[lu] * 0.92f + 0.08f * fr.salience);
    s_fatigue[lu] = fminf(0.95f, s_fatigue[lu] * 0.90f + 0.06f);
    atomicOr(&s_dirty[lu >> 5u], 1u << (lu & 31u));

    // Gentle neighbor fatigue recovery so tiles stay lively over 10-minute runs
    uint32_t rec_lu = (lu + 1u) % tile_len;
    s_fatigue[rec_lu] *= 0.985f;
}

__device__ __forceinline__ void v3_op_sprout_and_prune(
    V3DeviceContext& ctx,
    __half s_node_z[V3_TILE_NODES][V3_DIM],
    uint32_t* s_active,
    float* s_elig,
    float* s_fatigue,
    uint8_t* s_region,
    uint32_t* s_dirty,
    uint32_t* s_tile_active_cnt,
    uint32_t* s_stats,
    const RegionParamsV3& rp,
    uint32_t region,
    uint32_t tile_base,
    uint32_t tile_len,
    uint32_t u,
    uint32_t lu,
    const float* z_u,
    const float* z_next,
    float best_dist2,
    float thresh_sq,
    uint32_t weak_edge_idx,
    uint32_t near_node_0,
    uint32_t near_node_1,
    uint32_t rng_base,
    uint32_t& best_node,
    uint32_t second_node)
{
    if (best_dist2 > thresh_sq) {
        atomicAdd(&s_stats[V3_STAT_UNMATCHED_GAPS], 1u);
        const size_t edge_base = (size_t)u * V3_K_EDGES;
        bool sprouted = false;

        if ((rp.freeze_mask & V3_FREEZE_SPROUT) == 0u) {
            uint32_t start_l = (192u + (rng_base & 63u)) % tile_len;
            for (uint32_t probe = 0u; probe < 16u; ++probe) {
                uint32_t cand_l = (start_l + probe * 17u) % tile_len;
                if (s_active[cand_l] == 0u) {
                    if (atomicCAS(&s_active[cand_l], 0u, 1u) == 0u) {
                        #pragma unroll
                        for (uint32_t d = 0u; d < V3_DIM; ++d) {
                            s_node_z[cand_l][d] = __float2half(z_next[d]);
                        }
                        s_elig[cand_l]    = 0.50f;
                        s_fatigue[cand_l] = 0.05f;
                        s_region[cand_l]  = (uint8_t)region;
                        atomicOr(&s_dirty[cand_l >> 5u], 1u << (cand_l & 31u));
                        atomicAdd(s_tile_active_cnt, 1u);

                        uint32_t new_gnode = tile_base + cand_l;
                        size_t new_eb = (size_t)new_gnode * V3_K_EDGES;
                        // Seed outgoing edges of sprouted node to active local neighbors
                        for (uint32_t e = 0u; e < V3_K_EDGES; ++e) {
                            uint32_t dst = (e == 0u) ? u
                                         : (e == 1u) ? near_node_0
                                         : (e == 2u) ? near_node_1
                                         : (tile_base + ((cand_l + e * 13u) % 192u));
                            ctx.node_edge_dst[new_eb + e] = dst;
                            ctx.node_edge_w[new_eb + e]   = 0.55f;
                            float* dz_n = ctx.node_edge_dz + (new_eb + e) * V3_DIM;
                            #pragma unroll
                            for (uint32_t d = 0u; d < V3_DIM; ++d) {
                                dz_n[d] = (z_u[d] - z_next[d]) * 0.50f;
                            }
                        }

                        if ((rp.freeze_mask & V3_FREEZE_EDGES) == 0u) {
                            ctx.node_edge_dst[edge_base + weak_edge_idx] = new_gnode;
                            ctx.node_edge_w[edge_base + weak_edge_idx]   = 0.65f;
                            float* dz_p = ctx.node_edge_dz + (edge_base + weak_edge_idx) * V3_DIM;
                            #pragma unroll
                            for (uint32_t d = 0u; d < V3_DIM; ++d) {
                                dz_p[d] = (z_next[d] - z_u[d]) * 0.85f;
                            }
                            atomicAdd(&s_stats[V3_STAT_EDGES_REWIRED], 1u);
                        }
                        best_node = new_gnode;
                        atomicAdd(&s_stats[V3_STAT_NODES_SPROUTED], 1u);
                        sprouted = true;
                        break;
                    }
                }
            }
        }

        if (!sprouted && (rp.freeze_mask & V3_FREEZE_EDGES) == 0u) {
            uint32_t rw_dst = (near_node_0 != u) ? near_node_0 : best_node;
            ctx.node_edge_dst[edge_base + weak_edge_idx] = rw_dst;
            ctx.node_edge_w[edge_base + weak_edge_idx]   = 0.55f;
            float* dz_p = ctx.node_edge_dz + (edge_base + weak_edge_idx) * V3_DIM;
            #pragma unroll
            for (uint32_t d = 0u; d < V3_DIM; ++d) {
                dz_p[d] = (z_next[d] - z_u[d]) * 0.85f;
            }
            best_node = rw_dst;
            atomicAdd(&s_stats[V3_STAT_EDGES_REWIRED], 1u);
        }
    }

    // Homeostatic pruning when tile > 90% full (230 / 256)
    if (*s_tile_active_cnt > (tile_len * 9u) / 10u && (rp.freeze_mask & V3_FREEZE_PRUNE) == 0u) {
        uint32_t best_l   = (best_node >= tile_base && best_node < tile_base + tile_len) ? (best_node - tile_base) : 0xFFFFFFFFu;
        uint32_t second_l = (second_node >= tile_base && second_node < tile_base + tile_len) ? (second_node - tile_base) : 0xFFFFFFFFu;
        uint32_t start_p  = (rng_base >> 6u) % tile_len;
        for (uint32_t probe = 0u; probe < 12u; ++probe) {
            uint32_t p_l = (start_p + probe * 19u) % tile_len;
            if (p_l == lu || p_l == best_l || p_l == second_l) continue;
            if (s_active[p_l] == 1u && (s_fatigue[p_l] > 0.30f || s_elig[p_l] < 0.32f)) {
                if (atomicCAS(&s_active[p_l], 1u, 0u) == 1u) {
                    atomicSub(s_tile_active_cnt, 1u);
                    atomicOr(&s_dirty[p_l >> 5u], 1u << (p_l & 31u));
                    atomicAdd(&s_stats[V3_STAT_NODES_PRUNED], 1u);
                    break;
                }
            }
        }
    }
}

__device__ __forceinline__ void v3_route_spawned_frontier(
    V3DeviceContext& ctx,
    uint32_t s_frontier[2][V3_TILE_LOCAL_CAP],
    uint32_t* s_frontier_cnt,
    uint32_t* s_stats,
    uint32_t tile_id,
    uint32_t step,
    uint32_t Q,
    uint32_t nxt_s,
    uint32_t nxt_buf,
    uint32_t dst_node,
    uint32_t child_fid)
{
    uint32_t dst_tile = dst_node / V3_TILE_NODES;
    if (dst_tile == tile_id && (step + 1u) < Q) {
        uint32_t pos = atomicAdd(&s_frontier_cnt[nxt_s], 1u);
        if (pos < V3_TILE_LOCAL_CAP) {
            s_frontier[nxt_s][pos] = child_fid;
            return;
        }
    }
    if (dst_tile != tile_id) atomicAdd(&s_stats[V3_STAT_CROSS_TILE_MSGS], 1u);
    if (!v3_push_mailbox(ctx.mailbox_data[nxt_buf], ctx.mailbox_count[nxt_buf],
                         dst_tile, ctx.mailbox_cap, child_fid))
    {
        atomicAdd(&s_stats[V3_STAT_DEFERRED_REJECTED], 1u);
        ctx.frontiers[child_fid].status = 0u;
        atomicExch(&ctx.frontier_state[child_fid], 0u);
    }
}

// ============================================================================
// Main Spatially Tiled SRAM Wave Kernel (Design B + Design D Hybrid)
// ============================================================================
__global__ void k_v3_tile_wave(V3DeviceContext ctx, uint32_t cur_buf) {
    const uint32_t tile_id = blockIdx.x;
    if (tile_id >= ctx.num_tiles) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t bdim    = blockDim.x;
    const uint32_t nxt_buf = 1u - cur_buf;

    // Tile-resident SRAM (~15.7 KB total)
    __shared__ __half   s_node_z[V3_TILE_NODES][V3_DIM]; // 8192 B
    __shared__ uint32_t s_active[V3_TILE_NODES];         // 1024 B
    __shared__ float    s_elig[V3_TILE_NODES];           // 1024 B
    __shared__ float    s_fatigue[V3_TILE_NODES];        // 1024 B
    __shared__ uint8_t  s_region[V3_TILE_NODES];         //  256 B
    __shared__ uint32_t s_dirty[V3_TILE_NODES / 32u];    //   32 B
    __shared__ uint32_t s_frontier[2][V3_TILE_LOCAL_CAP];// 4096 B
    __shared__ uint32_t s_frontier_cnt[2];
    __shared__ uint32_t s_in_count;
    __shared__ uint32_t s_tile_active_cnt;
    __shared__ uint32_t s_step_trans;
    __shared__ uint32_t s_stats[V3_STAT_COUNT];

    if (tid == 0u) {
        uint32_t cnt = ctx.mailbox_count[cur_buf][tile_id];
        s_in_count = (cnt < ctx.mailbox_cap) ? cnt : ctx.mailbox_cap;
        s_tile_active_cnt = 0u;
    }
    __syncthreads();

    if (s_in_count == 0u) return;

    const uint32_t tile_base = tile_id * V3_TILE_NODES;
    const uint32_t tile_len  = min(V3_TILE_NODES, ctx.num_nodes - tile_base);

    // Cooperative load of tile state into SRAM
    uint32_t local_act_sum = 0u;
    for (uint32_t lu = tid; lu < tile_len; lu += bdim) {
        uint32_t gnode = tile_base + lu;
        const __half* src_z = ctx.node_z + (size_t)gnode * V3_DIM;
        #pragma unroll
        for (uint32_t d = 0u; d < V3_DIM; ++d) {
            s_node_z[lu][d] = src_z[d];
        }
        uint32_t act = ctx.node_active[gnode] ? 1u : 0u;
        s_active[lu]  = act;
        s_elig[lu]    = ctx.node_elig[gnode];
        s_fatigue[lu] = ctx.node_fatigue[gnode];
        s_region[lu]  = (uint8_t)(ctx.node_region[gnode] % V3_NUM_REGIONS);
        local_act_sum += act;
    }
    if (local_act_sum > 0u) atomicAdd(&s_tile_active_cnt, local_act_sum);

    for (uint32_t i = tid; i < (V3_TILE_NODES / 32u); i += bdim) s_dirty[i] = 0u;
    for (uint32_t i = tid; i < V3_STAT_COUNT; i += bdim) s_stats[i] = 0u;
    __syncthreads();

    const uint32_t Q = ctx.steps_per_quantum;
    const uint32_t in_count = s_in_count;

    for (uint32_t batch_start = 0u; batch_start < in_count; batch_start += V3_TILE_LOCAL_CAP) {
        uint32_t batch_len = min(V3_TILE_LOCAL_CAP, in_count - batch_start);
        for (uint32_t i = tid; i < batch_len; i += bdim) {
            s_frontier[0][i] = ctx.mailbox_data[cur_buf][(size_t)tile_id * ctx.mailbox_cap + batch_start + i];
        }
        if (tid == 0u) {
            s_frontier_cnt[0] = batch_len;
            s_frontier_cnt[1] = 0u;
        }
        __syncthreads();

        for (uint32_t step = 0u; step < Q; ++step) {
            const uint32_t cur_s = step & 1u;
            const uint32_t nxt_s = 1u - cur_s;
            const uint32_t n_act = min(s_frontier_cnt[cur_s], V3_TILE_LOCAL_CAP);
            if (n_act == 0u) break;

            if (tid == 0u) {
                s_frontier_cnt[nxt_s] = 0u;
                s_step_trans = 0u;
            }
            __syncthreads();

            for (uint32_t idx = tid; idx < n_act; idx += bdim) {
                const uint32_t fid = s_frontier[cur_s][idx];
                FrontierV3 fr = ctx.frontiers[fid];
                if (fr.status == 0u) continue;

                const uint32_t u = (fr.cur_node_id < ctx.num_nodes) ? fr.cur_node_id : tile_base;
                const uint32_t lu = (u >= tile_base && u < tile_base + tile_len) ? (u - tile_base) : 0u;
                atomicAdd(&ctx.node_visits[u], 1u);

                const uint32_t region = (uint32_t)s_region[lu];
                const RegionParamsV3 rp = ctx.regions[region];

                // Adopt region default program when laws are not frozen
                if ((rp.freeze_mask & V3_FREEZE_LAWS) == 0u) {
                    if (rp.default_prog_id >= 4u || (fr.steps_done & 7u) == 0u) {
                        fr.prog_id = rp.default_prog_id % V3_MAX_PROGS;
                    }
                }
                const uint32_t prog_id = fr.prog_id % V3_MAX_PROGS;
                const MicroProgramV3 prog = ctx.progs[prog_id];

                float z_u[V3_DIM];
                #pragma unroll
                for (uint32_t d = 0u; d < V3_DIM; ++d) {
                    z_u[d] = __half2float(s_node_z[lu][d]);
                }

                const uint32_t rng_base = v3_hash32(fr.traj_id ^ (fr.logical_time * 2654435761u) ^ u);

                float z_next[V3_DIM];
                float z_hist[V3_DIM];
                float y_pred[V3_D_OUT];
                float y_h2[V3_D_OUT];
                #pragma unroll
                for (uint32_t d = 0u; d < V3_DIM; ++d) { z_next[d] = z_u[d]; z_hist[d] = z_u[d]; }
                #pragma unroll
                for (uint32_t o = 0u; o < V3_D_OUT; ++o) { y_pred[o] = 0.0f; y_h2[o] = 0.0f; }

                uint32_t best_node = u;
                float    best_dist2 = 0.0f;
                uint32_t second_node = u;
                uint32_t weak_edge_idx = 0u;
                uint32_t near_node_0 = tile_base + ((lu + 1u) % tile_len);
                uint32_t near_node_1 = tile_base + ((lu + 7u) % tile_len);
                bool     converged = false;
                float    endo_err = 0.0f;
                uint32_t new_act_id = fr.head_act_id;
                uint32_t act_flags = (fr.pending_corr_id != 0u) ? V3_ACT_OBSERVED : 0u;
                float    fork_thresh_eff = prog.fork_thresh;
                float    retro_thresh_eff = prog.retro_thresh;
                bool     want_fork = false;
                bool     want_retro = false;

                if (prog_id < 4u) {
                    // --------------------------------------------------------
                    // Design D Fast-Path: Canonical Laws 0..3
                    // --------------------------------------------------------
                    float alpha = (prog_id == 0u) ? 0.75f : (prog_id == 1u) ? 0.50f : (prog_id == 2u) ? 0.625f : 0.4375f;
                    v3_op_predict_ctx(fr, z_u, rp, prog_id, alpha, rng_base, z_next);
                    v3_op_soft_resolve(ctx, s_node_z, s_active, s_fatigue, tile_base, tile_len,
                                       u, lu, z_u, z_next, rng_base,
                                       best_node, best_dist2, second_node, weak_edge_idx, near_node_0, near_node_1);
                    if (best_dist2 > rp.unmatched_thresh_sq) act_flags |= V3_ACT_UNMATCHED;

                    v3_op_hist_attn(ctx, fr, u, near_node_0, near_node_1, z_next,
                                    y_pred, y_h2, z_hist, converged, endo_err);
                    if (converged) {
                        act_flags |= V3_ACT_CONVERGED;
                        atomicAdd(&s_stats[V3_STAT_CONVERGENCES], 1u);
                    }
                    new_act_id = v3_op_emit_act(ctx, fr, rp, u, act_flags, z_next, y_pred, y_h2, endo_err, s_stats);
                    v3_op_plasticity(s_node_z, s_elig, s_fatigue, s_dirty, rp, fr, lu, tile_len, z_u, z_next, prog.lr_mult);
                    v3_op_sprout_and_prune(ctx, s_node_z, s_active, s_elig, s_fatigue, s_region, s_dirty,
                                           &s_tile_active_cnt, s_stats, rp, region, tile_base, tile_len,
                                           u, lu, z_u, z_next, best_dist2, rp.unmatched_thresh_sq,
                                           weak_edge_idx, near_node_0, near_node_1, rng_base, best_node, second_node);
                    want_fork  = true;
                    want_retro = true;
                } else {
                    // --------------------------------------------------------
                    // Design D Bounded 16-Instruction Interpreter (prog_id >= 4)
                    // --------------------------------------------------------
                    atomicAdd(&s_stats[V3_STAT_CUSTOM_PROG_EXECS], 1u);
                    uint32_t icnt = min(prog.instr_count, V3_MAX_PROG_LEN);
                    for (uint32_t pc = 0u; pc < icnt; ++pc) {
                        const MicroInstrV3 ins = prog.code[pc];
                        const float imm_f = (float)ins.imm16 * (1.0f / 256.0f);
                        if (ins.opcode == MOP_HALT) {
                            break;
                        } else if (ins.opcode == MOP_PREDICT_CTX) {
                            v3_op_predict_ctx(fr, z_u, rp, ins.src_b, imm_f, rng_base, z_next);
                        } else if (ins.opcode == MOP_MOD_SCALE) {
                            float ms = rp.mod_vec[ins.src_a % V3_D_MOD] * fmaxf(0.25f, imm_f);
                            #pragma unroll
                            for (uint32_t d = 0u; d < V3_DIM; ++d) {
                                z_next[d] = z_next[d] * (0.75f + 0.25f * ms) + 0.05f * fr.h_carry[d];
                            }
                            v3_normalize16(z_next);
                        } else if (ins.opcode == MOP_SOFT_RESOLVE) {
                            v3_op_soft_resolve(ctx, s_node_z, s_active, s_fatigue, tile_base, tile_len,
                                               u, lu, z_u, z_next, rng_base,
                                               best_node, best_dist2, second_node, weak_edge_idx, near_node_0, near_node_1);
                            if (best_dist2 > rp.unmatched_thresh_sq) act_flags |= V3_ACT_UNMATCHED;
                        } else if (ins.opcode == MOP_HIST_ATTN) {
                            v3_op_hist_attn(ctx, fr, u, near_node_0, near_node_1, z_next,
                                            y_pred, y_h2, z_hist, converged, endo_err);
                            if (converged) {
                                act_flags |= V3_ACT_CONVERGED;
                                atomicAdd(&s_stats[V3_STAT_CONVERGENCES], 1u);
                            }
                        } else if (ins.opcode == MOP_EMIT_ACT) {
                            new_act_id = v3_op_emit_act(ctx, fr, rp, u, act_flags, z_next, y_pred, y_h2, endo_err, s_stats);
                        } else if (ins.opcode == MOP_PLASTICITY) {
                            float lrm = (ins.imm16 > 0u) ? imm_f : prog.lr_mult;
                            v3_op_plasticity(s_node_z, s_elig, s_fatigue, s_dirty, rp, fr, lu, tile_len, z_u, z_next, lrm);
                        } else if (ins.opcode == MOP_SPROUT_IF) {
                            float th = (ins.imm16 > 0u) ? imm_f : rp.unmatched_thresh_sq;
                            v3_op_sprout_and_prune(ctx, s_node_z, s_active, s_elig, s_fatigue, s_region, s_dirty,
                                                   &s_tile_active_cnt, s_stats, rp, region, tile_base, tile_len,
                                                   u, lu, z_u, z_next, best_dist2, th,
                                                   weak_edge_idx, near_node_0, near_node_1, rng_base, best_node, second_node);
                        } else if (ins.opcode == MOP_FORK_IF) {
                            want_fork = true;
                            if (ins.imm16 > 0u) fork_thresh_eff = imm_f;
                        } else if (ins.opcode == MOP_RETRO_IF) {
                            want_retro = true;
                            if (ins.imm16 > 0u) retro_thresh_eff = imm_f;
                        }
                    }
                }

                // Update frontier state (homeostatic energy 0.55..0.95 for endogenous silence)
                float hist_blend = ((prog_id & 3u) == 1u) ? 0.35f : 0.16f;
                float c_norm2 = 0.0f;
                #pragma unroll
                for (uint32_t d = 0u; d < V3_DIM; ++d) {
                    float nc = (1.0f - hist_blend) * z_next[d] + hist_blend * z_hist[d];
                    fr.z_ctx[d]   = nc;
                    fr.h_carry[d] = 0.72f * fr.h_carry[d] + 0.28f * nc;
                    c_norm2 += nc * nc;
                }
                float inv_c = rsqrtf(c_norm2 + 1e-6f);
                #pragma unroll
                for (uint32_t d = 0u; d < V3_DIM; ++d) fr.z_ctx[d] *= inv_c;

                float target_e = 0.72f + 0.14f * (converged ? 1.0f : 0.0f) + 0.06f * fr.salience;
                fr.energy      = fminf(0.95f, fmaxf(0.55f, fr.energy * 0.92f + target_e * 0.08f));
                fr.uncertainty = fminf(1.0f,  fmaxf(0.05f, 0.84f * fr.uncertainty + 0.16f * fminf(1.0f, best_dist2)));
                fr.salience    = fminf(1.0f,  fmaxf(0.10f, 0.80f * fr.salience + 0.20f * (converged ? 0.95f : 0.50f)));
                float step_err = fmaxf(endo_err, 0.45f * sqrtf(fminf(4.0f, best_dist2)));
                fr.last_err    = fmaxf(fr.last_err * 0.85f, step_err);

                uint32_t prev_head = fr.head_act_id;
                fr.parent_act_id = prev_head;
                fr.head_act_id   = new_act_id;
                fr.cur_node_id   = best_node;
                fr.logical_time += 1u;
                fr.steps_done   += 1u;

                if ((fr.steps_done & 15u) == 0u && fr.status == 1u && fr.branch_budget < 3u) {
                    fr.branch_budget += 1u;
                }

                // Retire weak/retro branches after bounded horizon; primary frontiers persist forever
                bool retire_branch = ((fr.status == 2u || fr.status == 3u) && (fr.steps_done >= 6u || converged));
                if (retire_branch) {
                    fr.status = 0u;
                    ctx.frontiers[fid] = fr;
                    atomicExch(&ctx.frontier_state[fid], 0u);
                } else {
                    const uint32_t spare_pool = ctx.frontier_cap - ctx.num_frontiers;

                    // Weak speculative fork
                    if (want_fork && (rp.freeze_mask & V3_FREEZE_FORK) == 0u &&
                        fr.status == 1u && fr.branch_budget > 0u &&
                        second_node != best_node && spare_pool > 0u &&
                        (fr.uncertainty > fork_thresh_eff || (prog_id & 3u) == 2u) &&
                        rp.mod_vec[4] > 0.08f)
                    {
                        uint32_t w_off = atomicAdd(ctx.spare_cursor, 1u) % spare_pool;
                        uint32_t w_fid = ctx.num_frontiers + w_off;
                        if (atomicCAS(&ctx.frontier_state[w_fid], 0u, 2u) == 0u) {
                            FrontierV3 wfr = fr;
                            wfr.traj_id         = (fr.traj_id ^ (new_act_id * 1664525u)) | 1u;
                            wfr.cur_node_id     = second_node;
                            wfr.status          = 2u;
                            wfr.branch_budget   = 0u;
                            wfr.steps_done      = 0u;
                            wfr.pending_corr_id = 0u;
                            wfr.energy          = fmaxf(0.55f, fr.energy * 0.82f);
                            ctx.frontiers[w_fid] = wfr;
                            fr.branch_budget -= 1u;
                            atomicAdd(&s_stats[V3_STAT_WEAK_FORKS], 1u);
                            v3_route_spawned_frontier(ctx, s_frontier, s_frontier_cnt, s_stats,
                                                      tile_id, step, Q, nxt_s, nxt_buf, second_node, w_fid);
                        }
                    }

                    // Retrospective reactivation (reads parent_act_id without mutating evidence!)
                    if (want_retro && (rp.freeze_mask & V3_FREEZE_FORK) == 0u &&
                        fr.status == 1u && fr.last_err > retro_thresh_eff &&
                        fr.parent_act_id > 0u && spare_pool > 0u)
                    {
                        uint32_t p_slot = (fr.parent_act_id - 1u) % ctx.hot_act_cap;
                        uint32_t p_node = ctx.hot_acts[p_slot].orig_node_id;
                        uint32_t p_anc  = ctx.hot_acts[p_slot].parent_act_id;
                        if (p_node < ctx.num_nodes) {
                            uint32_t r_off = atomicAdd(ctx.spare_cursor, 1u) % spare_pool;
                            uint32_t r_fid = ctx.num_frontiers + r_off;
                            if (atomicCAS(&ctx.frontier_state[r_fid], 0u, 3u) == 0u) {
                                FrontierV3 rfr = fr;
                                rfr.traj_id         = (fr.traj_id ^ (fr.parent_act_id * 2246822519u)) | 1u;
                                rfr.cur_node_id     = p_node;
                                rfr.head_act_id     = fr.parent_act_id;
                                rfr.parent_act_id   = p_anc;
                                rfr.status          = 3u;
                                rfr.branch_budget   = 0u;
                                rfr.steps_done      = 0u;
                                rfr.pending_corr_id = 0u;
                                rfr.last_err        = 0.0f;
                                rfr.energy          = fmaxf(0.58f, fr.energy * 0.85f);
                                ctx.frontiers[r_fid] = rfr;
                                fr.last_err *= 0.45f;
                                atomicAdd(&s_stats[V3_STAT_RETRO_BRANCHES], 1u);
                                v3_route_spawned_frontier(ctx, s_frontier, s_frontier_cnt, s_stats,
                                                          tile_id, step, Q, nxt_s, nxt_buf, p_node, r_fid);
                            }
                        }
                    }

                    ctx.frontiers[fid] = fr;

                    // Route frontier to next step (SRAM if same tile & steps remain, else global mailbox)
                    const uint32_t dst_tile = best_node / V3_TILE_NODES;
                    if (dst_tile == tile_id && (step + 1u) < Q) {
                        uint32_t pos = atomicAdd(&s_frontier_cnt[nxt_s], 1u);
                        if (pos < V3_TILE_LOCAL_CAP) {
                            s_frontier[nxt_s][pos] = fid;
                        } else if (!v3_push_mailbox(ctx.mailbox_data[nxt_buf], ctx.mailbox_count[nxt_buf],
                                                    tile_id, ctx.mailbox_cap, fid)) {
                            atomicAdd(&s_stats[V3_STAT_DEFERRED_REJECTED], 1u);
                        }
                    } else {
                        if (dst_tile != tile_id) atomicAdd(&s_stats[V3_STAT_CROSS_TILE_MSGS], 1u);
                        if (!v3_push_mailbox(ctx.mailbox_data[nxt_buf], ctx.mailbox_count[nxt_buf],
                                             dst_tile, ctx.mailbox_cap, fid)) {
                            atomicAdd(&s_stats[V3_STAT_DEFERRED_REJECTED], 1u);
                            if (dst_tile != tile_id) {
                                ctx.frontiers[fid].cur_node_id = u;
                                v3_push_mailbox(ctx.mailbox_data[nxt_buf], ctx.mailbox_count[nxt_buf],
                                                tile_id, ctx.mailbox_cap, fid);
                            }
                        }
                    }
                }

                atomicAdd(&s_step_trans, 1u);
            }
            __syncthreads();

            if (tid == 0u && s_step_trans > 0u) {
                atomicAdd(&ctx.stats[V3_STAT_TRANSITIONS], (unsigned long long)s_step_trans);
            }
            __syncthreads();
        }
    }

    // Cooperative writeback of dirty tile geometry, active status, & metadata
    for (uint32_t lu = tid; lu < tile_len; lu += bdim) {
        if ((s_dirty[lu >> 5u] & (1u << (lu & 31u))) != 0u) {
            uint32_t gnode = tile_base + lu;
            __half* dst_z = ctx.node_z + (size_t)gnode * V3_DIM;
            #pragma unroll
            for (uint32_t d = 0u; d < V3_DIM; ++d) {
                dst_z[d] = s_node_z[lu][d];
            }
            ctx.node_active[gnode]  = s_active[lu];
            ctx.node_elig[gnode]    = s_elig[lu];
            ctx.node_fatigue[gnode] = s_fatigue[lu];
            ctx.node_region[gnode]  = (uint32_t)s_region[lu];
        }
    }

    __syncthreads();
    if (tid >= 1u && tid < V3_STAT_COUNT) {
        if (s_stats[tid] > 0u) {
            atomicAdd(&ctx.stats[tid], (unsigned long long)s_stats[tid]);
        }
    }
    if (tid == 0u) {
        ctx.mailbox_count[cur_buf][tile_id] = 0u;
    }
}

// ============================================================================
// Automatic Watermark Hot -> Cold Archival Kernel (Runs Every 16 Waves)
// ============================================================================
__global__ void k_v3_archive_hot_to_cold(V3DeviceContext ctx) {
    __shared__ uint32_t s_start;
    __shared__ uint32_t s_avail;
    __shared__ uint32_t s_stride;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        uint32_t hot_cur  = *ctx.hot_act_cursor;
        uint32_t arch_cur = *ctx.archive_cursor;
        if (hot_cur > arch_cur + 256u) {
            uint32_t avail = hot_cur - arch_cur;
            uint32_t stride = max(1u, avail / 256u);
            s_start  = arch_cur;
            s_avail  = avail;
            s_stride = stride;
            *ctx.archive_cursor = hot_cur;
        } else {
            s_avail = 0u;
        }
    }
    __syncthreads();

    if (s_avail == 0u) return;

    uint32_t offset = tid * s_stride;
    if (offset < s_avail) {
        uint32_t slot = (s_start + offset) % ctx.hot_act_cap;
        const CausalActRecordV3 rec = ctx.hot_acts[slot];
        // Never overwrite or evict pinned rare exceptions
        if (rec.act_id != 0u && (rec.flags & V3_ACT_PINNED_RARE) == 0u) {
            uint32_t c_idx  = atomicAdd(ctx.cold_cursor, 1u);
            uint32_t c_slot = c_idx % ctx.cold_cap;
            ColdSummaryV3 cs;
            cs.orig_node_id  = rec.orig_node_id;
            cs.act_id        = rec.act_id;
            cs.flags         = rec.flags;
            cs.credit_weight = rec.credit_weight;
            #pragma unroll
            for (uint32_t d = 0u; d < V3_DIM; ++d) cs.z_geom[d] = rec.z_act[d];
            const bool is_g = ((rec.flags & V3_ACT_GROUNDED) != 0u);
            #pragma unroll
            for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
                cs.y_outcome[o] = is_g ? rec.y_outcome[o] : rec.y_pred[o];
            }
            #pragma unroll
            for (uint32_t m = 0u; m < V3_D_MOD; ++m) cs.m_snap[m] = rec.m_snap[m];
            cs._pad[0] = 0u;
            cs._pad[1] = 0u;
            ctx.cold_summaries[c_slot] = cs;
            atomicAdd(&ctx.stats[V3_STAT_COLD_WRITTEN], 1ULL);
        }
    }
}

// ============================================================================
// Bounded Sensory Perturbation & Write-Once Consequence Grounding Kernel
// ============================================================================
__global__ void k_v3_apply_sensory_events(V3DeviceContext ctx, uint32_t num_events) {
    const uint32_t tid = threadIdx.x;
    if (tid >= num_events || tid >= V3_MAX_SENSORY) return;

    const SensoryEventV3 ev = ctx.sensory_events[tid];
    const uint32_t base_fid = (ev.target_tile * 31u + tid * 17u + ev.corr_id) % ctx.num_frontiers;

    if (ev.is_grounding == 0u) {
        FrontierV3 fr = ctx.frontiers[base_fid];
        if (fr.status == 0u) return;

        float blend = (ev.is_rare_exception != 0u) ? 0.65f : 0.42f;
        #pragma unroll
        for (uint32_t d = 0u; d < V3_DIM; ++d) {
            fr.z_ctx[d] = (1.0f - blend) * fr.z_ctx[d] + blend * ev.z_obs[d];
        }
        v3_normalize16(fr.z_ctx);
        fr.pending_corr_id = ev.corr_id;
        fr.salience    = fminf(1.0f, fr.salience + (ev.is_rare_exception ? 0.35f : 0.18f));
        fr.uncertainty = fminf(1.0f, fr.uncertainty + (ev.is_rare_exception ? 0.35f : 0.15f));

        if (ev.is_rare_exception != 0u) {
            // Publish a pinned rare activation record cleanly without mutating prior records
            uint32_t act_idx  = atomicAdd(ctx.hot_act_cursor, 1u);
            uint32_t act_slot = act_idx % ctx.hot_act_cap;
            uint32_t new_id   = act_idx + 1u;
            uint32_t u        = (fr.cur_node_id < ctx.num_nodes) ? fr.cur_node_id : 0u;
            uint32_t reg      = ctx.node_region[u] % V3_NUM_REGIONS;

            CausalActRecordV3 rec;
            rec.act_id        = new_id;
            rec.parent_act_id = fr.head_act_id;
            rec.orig_node_id  = u;
            rec.traj_id       = fr.traj_id;
            rec.logical_time  = fr.logical_time + 1u;
            rec.flags         = V3_ACT_OBSERVED | V3_ACT_PINNED_RARE;
            rec.corr_id       = ev.corr_id;
            rec.credit_weight = 1.5f;
            rec.energy_snap   = fr.energy;
            rec.pred_err_snap = 0.0f;
            #pragma unroll
            for (uint32_t d = 0u; d < V3_DIM; ++d) rec.z_act[d] = fr.z_ctx[d];
            #pragma unroll
            for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
                rec.y_pred[o]    = tanhf(fr.z_ctx[o] * 0.7f + fr.z_ctx[o + 4u] * 0.3f);
                rec.y_h2[o]      = tanhf(fr.z_ctx[o + 8u] * 0.6f + fr.z_ctx[o + 12u] * 0.4f);
                rec.y_outcome[o] = 0.0f;
            }
            #pragma unroll
            for (uint32_t m = 0u; m < V3_D_MOD; ++m) rec.m_snap[m] = ctx.regions[reg].mod_vec[m];
            rec._pad[0] = 0u;
            rec._pad[1] = 0u;

            ctx.hot_acts[act_slot] = rec;
            ctx.node_hist_act[(size_t)u * V3_HIST_SLOTS + (new_id & (V3_HIST_SLOTS - 1u))] = act_slot;
            fr.parent_act_id = fr.head_act_id;
            fr.head_act_id   = new_id;
            atomicAdd(&ctx.stats[V3_STAT_ACTIVATIONS], 1ULL);
        }

        ctx.frontiers[base_fid] = fr;
        atomicAdd(&ctx.stats[V3_STAT_SENSORY_PERTURBED], 1ULL);
    } else {
        // Consequence grounding (write-once y_outcome)
        uint32_t match_fid = base_fid;
        if (ctx.frontiers[match_fid].pending_corr_id != ev.corr_id) {
            for (uint32_t p = 1u; p < 32u; ++p) {
                uint32_t cand = (base_fid + p) % ctx.num_frontiers;
                if (ctx.frontiers[cand].pending_corr_id == ev.corr_id) {
                    match_fid = cand;
                    break;
                }
            }
        }
        FrontierV3 fr = ctx.frontiers[match_fid];
        if (fr.head_act_id == 0u) return;

        uint32_t slot = (fr.head_act_id - 1u) % ctx.hot_act_cap;
        CausalActRecordV3& rec = ctx.hot_acts[slot];
        uint32_t old_flags = atomicOr(&rec.flags, V3_ACT_GROUNDED);
        if ((old_flags & V3_ACT_GROUNDED) == 0u) {
            float mse = 0.0f;
            #pragma unroll
            for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
                rec.y_outcome[o] = ev.y_obs[o];
                float diff = rec.y_pred[o] - ev.y_obs[o];
                mse += diff * diff;
            }
            mse *= 0.25f;
            fr.last_err = fmaxf(fr.last_err, sqrtf(mse));
            fr.pending_corr_id = 0u;
            ctx.frontiers[match_fid] = fr;
            atomicAdd(&ctx.pred_mse_acc[0], mse);
            atomicAdd(&ctx.pred_mse_acc[1], 1.0f);
            atomicAdd(&ctx.stats[V3_STAT_OUTCOMES_GROUNDED], 1ULL);
        }
    }
}

// ============================================================================
// Live Vivarium Control Delta Kernel (Zero Full-Arena Sync)
// ============================================================================
__global__ void k_v3_apply_control_delta(V3DeviceContext ctx) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const ControlDeltaV3 cd = *ctx.control_delta;
    if (cd.op == CTRL_NONE) return;

    uint32_t new_ver = atomicAdd(ctx.global_law_ver, 1u) + 1u;

    if (cd.op == CTRL_SWAP_MICROPROG) {
        uint32_t pid = cd.target_prog % V3_MAX_PROGS;
        MicroProgramV3 mp = cd.custom_prog;
        mp.motif_id    = pid;
        mp.law_version = new_ver;
        ctx.progs[pid] = mp;
    }

    uint32_t r_begin = (cd.target_region == 0xFFFFFFFFu) ? 0u : cd.target_region;
    uint32_t r_end   = (cd.target_region == 0xFFFFFFFFu) ? V3_NUM_REGIONS
                     : ((cd.target_region < V3_NUM_REGIONS) ? (cd.target_region + 1u) : 0u);

    for (uint32_t r = r_begin; r < r_end; ++r) {
        RegionParamsV3& rp = ctx.regions[r];
        if (cd.op == CTRL_SET_MODULATION) {
            #pragma unroll
            for (uint32_t m = 0u; m < V3_D_MOD; ++m) rp.mod_vec[m] = cd.values[m];
            rp.law_version = new_ver;
        } else if (cd.op == CTRL_SET_FREEZE_MASK) {
            rp.freeze_mask = cd.mask_or_flag;
            rp.law_version = new_ver;
        } else if (cd.op == CTRL_SWAP_MICROPROG || cd.op == CTRL_SET_REGION_LAW) {
            rp.default_prog_id = cd.target_prog % V3_MAX_PROGS;
            rp.law_version     = new_ver;
        } else if (cd.op == CTRL_SET_PLASTICITY_LR) {
            rp.plasticity_lr = cd.scalar_param;
            rp.law_version   = new_ver;
        }
    }
}

// ============================================================================
// Compact Telemetry Read Kernel (~256 B D2H, Zero Full-Arena Download)
// ============================================================================
__global__ void k_v3_read_summary(V3DeviceContext ctx) {
    __shared__ uint32_t s_act_nodes;
    __shared__ uint32_t s_act_fr;
    __shared__ uint32_t s_finite_ok;
    __shared__ float    s_energy_sum;
    __shared__ float    s_pred_norm_sum;
    __shared__ uint32_t s_pred_norm_cnt;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_act_nodes     = 0u;
        s_act_fr        = 0u;
        s_finite_ok     = 1u;
        s_energy_sum    = 0.0f;
        s_pred_norm_sum = 0.0f;
        s_pred_norm_cnt = 0u;
    }
    __syncthreads();

    uint32_t local_nodes = 0u;
    for (uint32_t i = tid; i < ctx.num_nodes; i += blockDim.x) {
        if (ctx.node_active[i] != 0u) ++local_nodes;
    }
    if (local_nodes > 0u) atomicAdd(&s_act_nodes, local_nodes);

    uint32_t local_fr = 0u;
    float local_e = 0.0f;
    uint32_t local_fin = 1u;
    for (uint32_t f = tid; f < ctx.frontier_cap; f += blockDim.x) {
        const FrontierV3& fr = ctx.frontiers[f];
        if (fr.status != 0u) {
            ++local_fr;
            if (!isfinite(fr.energy)) local_fin = 0u;
            else local_e += fr.energy;
            #pragma unroll
            for (uint32_t d = 0u; d < V3_DIM; ++d) {
                if (!isfinite(fr.z_ctx[d]) || !isfinite(fr.h_carry[d])) local_fin = 0u;
            }
        }
    }
    if (local_fr > 0u) {
        atomicAdd(&s_act_fr, local_fr);
        atomicAdd(&s_energy_sum, local_e);
    }

    // Sample up to 256 recent hot activations for pred_norm & finiteness
    uint32_t hcur = *ctx.hot_act_cursor;
    if (hcur > 0u && tid < 256u) {
        uint32_t idx = (hcur > tid + 1u) ? (hcur - 1u - tid) : 0u;
        const CausalActRecordV3& rec = ctx.hot_acts[idx % ctx.hot_act_cap];
        if (rec.act_id != 0u) {
            float p2 = 0.0f;
            #pragma unroll
            for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
                if (!isfinite(rec.y_pred[o]) || !isfinite(rec.y_h2[o])) local_fin = 0u;
                p2 += rec.y_pred[o] * rec.y_pred[o];
            }
            atomicAdd(&s_pred_norm_sum, sqrtf(p2));
            atomicAdd(&s_pred_norm_cnt, 1u);
        }
    }

    if (local_fin == 0u) atomicAnd(&s_finite_ok, 0u);
    __syncthreads();

    if (tid == 0u) {
        CompactSummaryV3 s{};
        s.transitions_completed  = (uint64_t)ctx.stats[V3_STAT_TRANSITIONS];
        s.activations_published  = (uint64_t)ctx.stats[V3_STAT_ACTIVATIONS];
        s.cold_summaries_written = (uint64_t)ctx.stats[V3_STAT_COLD_WRITTEN];
        s.nodes_sprouted         = (uint64_t)ctx.stats[V3_STAT_NODES_SPROUTED];
        s.nodes_pruned           = (uint64_t)ctx.stats[V3_STAT_NODES_PRUNED];
        s.edges_rewired          = (uint64_t)ctx.stats[V3_STAT_EDGES_REWIRED];
        s.weak_forks_spawned     = (uint64_t)ctx.stats[V3_STAT_WEAK_FORKS];
        s.convergences           = (uint64_t)ctx.stats[V3_STAT_CONVERGENCES];
        s.retro_branches         = (uint64_t)ctx.stats[V3_STAT_RETRO_BRANCHES];
        s.unmatched_gaps         = (uint64_t)ctx.stats[V3_STAT_UNMATCHED_GAPS];
        s.cross_tile_msgs        = (uint64_t)ctx.stats[V3_STAT_CROSS_TILE_MSGS];
        s.deferred_or_rejected   = (uint64_t)ctx.stats[V3_STAT_DEFERRED_REJECTED];
        s.sensory_perturbed      = (uint64_t)ctx.stats[V3_STAT_SENSORY_PERTURBED];
        s.outcomes_grounded      = (uint64_t)ctx.stats[V3_STAT_OUTCOMES_GROUNDED];
        s.custom_prog_execs      = (uint64_t)ctx.stats[V3_STAT_CUSTOM_PROG_EXECS];
        s.active_nodes_est       = s_act_nodes;
        s.active_frontiers_est   = s_act_fr;
        s.law_version            = *ctx.global_law_ver;
        s.finite_ok              = s_finite_ok;
        s.mean_energy            = (s_act_fr > 0u) ? (s_energy_sum / (float)s_act_fr) : 0.0f;
        float mse_cnt            = ctx.pred_mse_acc[1];
        s.mean_pred_mse          = (mse_cnt > 0.0f) ? (ctx.pred_mse_acc[0] / mse_cnt) : 0.0f;
        s.mean_pred_norm         = (s_pred_norm_cnt > 0u) ? (s_pred_norm_sum / (float)s_pred_norm_cnt) : 0.0f;
        float occ = (float)hcur / (float)ctx.hot_act_cap;
        s.hot_act_occupancy      = fminf(1.0f, occ);
        *ctx.summary_out = s;
    }
}

// ============================================================================
// Host Wrapper for ContinuumGPU v3 Lifecycle (Upload, Graph, Control, D2H)
// ============================================================================
struct V3GpuEngine {
    V3DeviceContext ctx{};
    cudaStream_t    stream     = nullptr;
    cudaGraph_t     graph      = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    uint64_t h2d_bytes  = 0;
    uint64_t d2h_bytes  = 0;
    uint64_t host_syncs = 0;

    void init_from_host(const V3HostState& st, uint32_t initial_law_ver = 1u) {
        const uint32_t N         = st.cfg.num_nodes;
        const uint32_t num_tiles = st.num_tiles;
        const uint32_t fcap      = (uint32_t)st.frontiers.size();
        const uint32_t F         = fcap / 2u;
        const uint32_t avg_pt    = (fcap + num_tiles - 1u) / num_tiles;
        const uint32_t mb_cap    = std::max(512u, avg_pt * 4u);

        ctx.num_nodes         = N;
        ctx.num_tiles         = num_tiles;
        ctx.num_frontiers     = F;
        ctx.frontier_cap      = fcap;
        ctx.hot_act_cap       = (uint32_t)st.hot_acts.size();
        ctx.cold_cap          = (uint32_t)st.cold_summaries.size();
        ctx.mailbox_cap       = mb_cap;
        ctx.steps_per_quantum = std::max(1u, st.cfg.quantum_steps);

        std::vector<__half>   h_z((size_t)N * V3_DIM);
        std::vector<uint32_t> h_act(N);
        for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = __float2half(st.node_z[i]);
        for (uint32_t i = 0; i < N; ++i) h_act[i] = st.node_active[i] ? 1u : 0u;

        std::vector<uint32_t> h_fstate(fcap, 0u);
        std::vector<uint32_t> h_mb_data((size_t)num_tiles * mb_cap, 0u);
        std::vector<uint32_t> h_mb_cnt(num_tiles, 0u);
        for (uint32_t f = 0; f < fcap; ++f) {
            uint32_t st_f = st.frontiers[f].status;
            h_fstate[f] = st_f;
            if (st_f != 0u) {
                uint32_t t = std::min(num_tiles - 1u, st.frontiers[f].cur_node_id / V3_TILE_NODES);
                uint32_t pos = h_mb_cnt[t]++;
                if (pos < mb_cap) h_mb_data[(size_t)t * mb_cap + pos] = f;
            }
        }

        auto alloc_up = [&](auto** d_ptr, const void* h_src, size_t bytes) {
            CUDA_CHECK(cudaMalloc((void**)d_ptr, bytes));
            if (h_src) {
                CUDA_CHECK(cudaMemcpy(*d_ptr, h_src, bytes, cudaMemcpyHostToDevice));
                h2d_bytes += bytes;
            } else {
                CUDA_CHECK(cudaMemset(*d_ptr, 0, bytes));
            }
        };

        alloc_up(&ctx.node_z,        h_z.data(),                 h_z.size() * sizeof(__half));
        alloc_up(&ctx.node_active,   h_act.data(),               h_act.size() * sizeof(uint32_t));
        alloc_up(&ctx.node_edge_dst, st.node_edge_dst.data(),    st.node_edge_dst.size() * sizeof(uint32_t));
        alloc_up(&ctx.node_edge_w,   st.node_edge_w.data(),      st.node_edge_w.size() * sizeof(float));
        alloc_up(&ctx.node_edge_dz,  st.node_edge_dz.data(),     st.node_edge_dz.size() * sizeof(float));
        alloc_up(&ctx.node_hist_act, st.node_hist_act.data(),    st.node_hist_act.size() * sizeof(uint32_t));
        alloc_up(&ctx.node_region,   st.node_region.data(),      st.node_region.size() * sizeof(uint32_t));
        alloc_up(&ctx.node_elig,     st.node_elig.data(),        st.node_elig.size() * sizeof(float));
        alloc_up(&ctx.node_fatigue,  st.node_fatigue.data(),     st.node_fatigue.size() * sizeof(float));
        alloc_up(&ctx.node_visits,   nullptr,                    (size_t)N * sizeof(uint32_t));

        alloc_up(&ctx.regions,        st.regions.data(),         st.regions.size() * sizeof(RegionParamsV3));
        alloc_up(&ctx.progs,          st.progs.data(),           st.progs.size() * sizeof(MicroProgramV3));
        alloc_up(&ctx.frontiers,      st.frontiers.data(),       st.frontiers.size() * sizeof(FrontierV3));
        alloc_up(&ctx.frontier_state, h_fstate.data(),           h_fstate.size() * sizeof(uint32_t));
        alloc_up(&ctx.hot_acts,       st.hot_acts.data(),        st.hot_acts.size() * sizeof(CausalActRecordV3));
        alloc_up(&ctx.cold_summaries, st.cold_summaries.data(),  st.cold_summaries.size() * sizeof(ColdSummaryV3));

        alloc_up(&ctx.mailbox_data[0],  h_mb_data.data(), h_mb_data.size() * sizeof(uint32_t));
        alloc_up(&ctx.mailbox_data[1],  nullptr,          h_mb_data.size() * sizeof(uint32_t));
        alloc_up(&ctx.mailbox_count[0], h_mb_cnt.data(),  h_mb_cnt.size() * sizeof(uint32_t));
        alloc_up(&ctx.mailbox_count[1], nullptr,          h_mb_cnt.size() * sizeof(uint32_t));

        uint32_t h_hot_cur = st.hot_act_cursor;
        uint32_t h_cold_cur = st.cold_cursor;
        alloc_up(&ctx.hot_act_cursor, &h_hot_cur,      sizeof(uint32_t));
        alloc_up(&ctx.archive_cursor, &h_hot_cur,      sizeof(uint32_t));
        alloc_up(&ctx.cold_cursor,    &h_cold_cur,     sizeof(uint32_t));
        alloc_up(&ctx.spare_cursor,   nullptr,         sizeof(uint32_t));
        alloc_up(&ctx.global_law_ver, &initial_law_ver, sizeof(uint32_t));
        alloc_up(&ctx.stats,          nullptr,         V3_STAT_COUNT * sizeof(unsigned long long));
        alloc_up(&ctx.pred_mse_acc,   nullptr,         2u * sizeof(float));

        alloc_up(&ctx.sensory_events, nullptr, V3_MAX_SENSORY * sizeof(SensoryEventV3));
        alloc_up(&ctx.control_delta,  nullptr, sizeof(ControlDeltaV3));
        alloc_up(&ctx.summary_out,    nullptr, sizeof(CompactSummaryV3));

        CUDA_CHECK(cudaStreamCreate(&stream));

        // Capture 16 alternating tiled waves + automatic watermark archival into one CUDA Graph
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (uint32_t w = 0u; w < V3_WAVES_PER_GRAPH; ++w) {
            k_v3_tile_wave<<<num_tiles, V3_BLOCK_DIM, 0, stream>>>(ctx, w & 1u);
        }
        k_v3_archive_hot_to_cold<<<1, 256, 0, stream>>>(ctx);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    }

    void launch_graph_waves(uint32_t num_graphs = 1u) {
        for (uint32_t i = 0u; i < num_graphs; ++i) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        }
    }

    void enqueue_sensory(const std::vector<SensoryEventV3>& events) {
        if (events.empty()) return;
        uint32_t n = (uint32_t)std::min<size_t>(events.size(), V3_MAX_SENSORY);
        size_t bytes = (size_t)n * sizeof(SensoryEventV3);
        CUDA_CHECK(cudaMemcpyAsync(ctx.sensory_events, events.data(), bytes, cudaMemcpyHostToDevice, stream));
        h2d_bytes += bytes;
        k_v3_apply_sensory_events<<<1, 64, 0, stream>>>(ctx, n);
    }

    void apply_control_delta(const ControlDeltaV3& delta) {
        CUDA_CHECK(cudaMemcpyAsync(ctx.control_delta, &delta, sizeof(ControlDeltaV3), cudaMemcpyHostToDevice, stream));
        h2d_bytes += sizeof(ControlDeltaV3);
        k_v3_apply_control_delta<<<1, 1, 0, stream>>>(ctx);
    }

    CompactSummaryV3 read_summary() {
        k_v3_read_summary<<<1, 256, 0, stream>>>(ctx);
        CompactSummaryV3 out{};
        CUDA_CHECK(cudaMemcpyAsync(&out, ctx.summary_out, sizeof(CompactSummaryV3), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        d2h_bytes += sizeof(CompactSummaryV3);
        host_syncs += 1u;
        return out;
    }

    void sync_stream() {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        host_syncs += 1u;
    }

    void download_coherent_state(V3HostState& st) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        host_syncs += 1u;

        const uint32_t N = ctx.num_nodes;
        std::vector<__half>   h_z((size_t)N * V3_DIM);
        std::vector<uint32_t> h_act(N);
        st.node_visits.resize(N);

        auto dl = [&](void* h_dst, const void* d_src, size_t bytes) {
            CUDA_CHECK(cudaMemcpy(h_dst, d_src, bytes, cudaMemcpyDeviceToHost));
            d2h_bytes += bytes;
        };

        dl(h_z.data(),                 ctx.node_z,        h_z.size() * sizeof(__half));
        dl(h_act.data(),               ctx.node_active,   h_act.size() * sizeof(uint32_t));
        dl(st.node_edge_dst.data(),    ctx.node_edge_dst, st.node_edge_dst.size() * sizeof(uint32_t));
        dl(st.node_edge_w.data(),      ctx.node_edge_w,   st.node_edge_w.size() * sizeof(float));
        dl(st.node_edge_dz.data(),     ctx.node_edge_dz,  st.node_edge_dz.size() * sizeof(float));
        dl(st.node_hist_act.data(),    ctx.node_hist_act, st.node_hist_act.size() * sizeof(uint32_t));
        dl(st.node_region.data(),      ctx.node_region,   st.node_region.size() * sizeof(uint32_t));
        dl(st.node_elig.data(),        ctx.node_elig,     st.node_elig.size() * sizeof(float));
        dl(st.node_fatigue.data(),     ctx.node_fatigue,  st.node_fatigue.size() * sizeof(float));
        dl(st.node_visits.data(),      ctx.node_visits,   st.node_visits.size() * sizeof(uint32_t));
        dl(st.hot_acts.data(),         ctx.hot_acts,      st.hot_acts.size() * sizeof(CausalActRecordV3));
        dl(st.cold_summaries.data(),   ctx.cold_summaries, st.cold_summaries.size() * sizeof(ColdSummaryV3));
        dl(st.frontiers.data(),        ctx.frontiers,     st.frontiers.size() * sizeof(FrontierV3));
        dl(st.regions.data(),          ctx.regions,       st.regions.size() * sizeof(RegionParamsV3));
        dl(st.progs.data(),            ctx.progs,         st.progs.size() * sizeof(MicroProgramV3));
        dl(&st.hot_act_cursor,         ctx.hot_act_cursor, sizeof(uint32_t));
        dl(&st.cold_cursor,            ctx.cold_cursor,   sizeof(uint32_t));

        for (size_t i = 0; i < h_z.size(); ++i) st.node_z[i] = __half2float(h_z[i]);
        for (uint32_t i = 0; i < N; ++i) st.node_active[i] = h_act[i] ? 1u : 0u;
    }

    void destroy() {
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph)      cudaGraphDestroy(graph);
        if (stream)     cudaStreamDestroy(stream);
        cudaFree(ctx.node_z);
        cudaFree(ctx.node_active);
        cudaFree(ctx.node_edge_dst);
        cudaFree(ctx.node_edge_w);
        cudaFree(ctx.node_edge_dz);
        cudaFree(ctx.node_hist_act);
        cudaFree(ctx.node_region);
        cudaFree(ctx.node_elig);
        cudaFree(ctx.node_fatigue);
        cudaFree(ctx.node_visits);
        cudaFree(ctx.regions);
        cudaFree(ctx.progs);
        cudaFree(ctx.frontiers);
        cudaFree(ctx.frontier_state);
        cudaFree(ctx.hot_acts);
        cudaFree(ctx.cold_summaries);
        cudaFree(ctx.mailbox_data[0]);
        cudaFree(ctx.mailbox_data[1]);
        cudaFree(ctx.mailbox_count[0]);
        cudaFree(ctx.mailbox_count[1]);
        cudaFree(ctx.hot_act_cursor);
        cudaFree(ctx.archive_cursor);
        cudaFree(ctx.cold_cursor);
        cudaFree(ctx.spare_cursor);
        cudaFree(ctx.global_law_ver);
        cudaFree(ctx.stats);
        cudaFree(ctx.pred_mse_acc);
        cudaFree(ctx.sensory_events);
        cudaFree(ctx.control_delta);
        cudaFree(ctx.summary_out);
        graph_exec = nullptr;
        graph = nullptr;
        stream = nullptr;
    }
};

// ============================================================================
// Sensory Batch Generators & Custom Design D Program Builder
// ============================================================================
static std::vector<SensoryEventV3> make_sensory_batch(
    SplitMixV3& rng,
    uint32_t num_tiles,
    uint32_t count,
    uint32_t& corr_seq,
    bool is_novel,
    bool is_rare,
    bool is_grounding,
    const std::vector<uint32_t>* ground_corr_ids = nullptr)
{
    std::vector<SensoryEventV3> out(count);
    for (uint32_t i = 0u; i < count; ++i) {
        SensoryEventV3& ev = out[i];
        ev.corr_id           = (is_grounding && ground_corr_ids && i < ground_corr_ids->size())
                             ? (*ground_corr_ids)[i] : (++corr_seq);
        ev.target_tile       = (i * 7u + ev.corr_id) % num_tiles;
        ev.is_rare_exception = is_rare ? 1u : 0u;
        ev.is_grounding      = is_grounding ? 1u : 0u;
        float n2 = 0.0f;
        for (uint32_t d = 0u; d < V3_DIM; ++d) {
            float v = is_novel ? (rng.next_signed() * 1.45f + ((d & 1u) ? 0.65f : -0.65f))
                               : (0.45f * std::sin(float(d + ev.target_tile)) + 0.25f * rng.next_signed());
            ev.z_obs[d] = v;
            n2 += v * v;
        }
        float inv = 1.0f / std::sqrt(n2 + 1e-6f);
        for (uint32_t d = 0u; d < V3_DIM; ++d) ev.z_obs[d] *= inv;
        for (uint32_t o = 0u; o < V3_D_OUT; ++o) {
            ev.y_obs[o] = is_novel
                ? std::tanh(-1.2f * ev.z_obs[o] + 0.9f * rng.next_signed())
                : std::tanh(0.7f * ev.z_obs[o] + 0.3f * ev.z_obs[o + 4u]);
        }
    }
    return out;
}

static MicroProgramV3 make_custom_vivarium_program_4() {
    MicroProgramV3 p{};
    p.motif_id     = 4u;
    p.law_version  = 1u;
    p.cadence_dt   = 1.15f;
    p.fork_thresh  = 0.38f;
    p.retro_thresh = 0.42f;
    p.lr_mult      = 1.25f;
    p.code[0] = {MOP_PREDICT_CTX,  0, 0, 2, 168, 0}; // 0.65625 * ctx + exploratory motif 2
    p.code[1] = {MOP_MOD_SCALE,    0, 5, 0, 288, 0}; // novelty_bias scale (1.125)
    p.code[2] = {MOP_SOFT_RESOLVE, 1, 0, 0, 256, 0};
    p.code[3] = {MOP_HIST_ATTN,    2, 1, 0, 256, 0};
    p.code[4] = {MOP_EMIT_ACT,     0, 2, 0, 0,   0};
    p.code[5] = {MOP_PLASTICITY,   0, 1, 2, 320, 0}; // 1.25x lr_mult
    p.code[6] = {MOP_SPROUT_IF,    0, 1, 0, 276, 0}; // 1.08 thresh_sq
    p.code[7] = {MOP_FORK_IF,      0, 0, 0, 97,  0}; // 0.38 fork_thresh
    p.code[8] = {MOP_RETRO_IF,     0, 0, 0, 108, 0}; // 0.42 retro_thresh
    p.code[9] = {MOP_HALT,         0, 0, 0, 0,   0};
    p.instr_count  = 10u;
    p.program_hash = hash_microprogram(p);
    return p;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

static void parse_cli(int argc, char** argv, V3InitConfig& cfg, double& wall_sec_d) {
    wall_sec_d = (double)cfg.wall_sec;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing argument for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if      (a == "--nodes")     cfg.num_nodes     = (uint32_t)std::strtoul(need(), nullptr, 10);
        else if (a == "--frontiers") cfg.num_frontiers = (uint32_t)std::strtoul(need(), nullptr, 10);
        else if (a == "--wall-sec")  wall_sec_d        = std::strtod(need(), nullptr);
        else if (a == "--quantum")   cfg.quantum_steps = (uint32_t)std::strtoul(need(), nullptr, 10);
        else if (a == "--device")    cfg.device_id     = (int)std::strtol(need(), nullptr, 10);
        else if (a == "--seed")      cfg.seed          = (uint32_t)std::strtoul(need(), nullptr, 10);
        else if (a == "--tag")       cfg.tag           = need();
        else if (a == "--ckpt")      cfg.ckpt_path     = need();
    }
    if (cfg.quantum_steps == 0u) cfg.quantum_steps = 1u;
    if (wall_sec_d <= 0.0) wall_sec_d = 5.0;
    cfg.wall_sec = (uint32_t)std::max(1.0, std::round(wall_sec_d));
}

struct PhaseMetrics {
    double   wall_sec    = 0.0;
    uint64_t transitions = 0;
    uint64_t activations = 0;
};

struct InterventionRecord {
    uint32_t    index = 0;
    uint32_t    op = 0;
    std::string name;
    uint32_t    law_version = 0;
    uint64_t    transitions_at_apply = 0;
    bool        verified = true;
};

int main(int argc, char** argv) {
    V3InitConfig cfg;
    double wall_sec_target = 600.0;
    parse_cli(argc, argv, cfg, wall_sec_target);

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (cfg.device_id < 0 || cfg.device_id >= dev_count) cfg.device_id = 0;
    CUDA_CHECK(cudaSetDevice(cfg.device_id));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, cfg.device_id));

    // Build deterministic initial individual
    V3HostState st = build_v3_initial_state(cfg);
    const double geom_eff_rank_start = compute_geom_eff_rank(st.node_z, st.node_active);

    V3GpuEngine eng;
    eng.init_from_host(st, 1u);

    SplitMixV3 probe_rng(cfg.seed ^ 0x51a7c3d9u);
    uint32_t corr_seq = 1000u;

    const double phase_dur = wall_sec_target * 0.20;
    PhaseMetrics pm[5];
    std::vector<InterventionRecord> interventions;

    CompactSummaryV3 s_prev = eng.read_summary();
    auto t_run_start = std::chrono::steady_clock::now();

    auto run_phase_window = [&](int p_idx, double dur_sec, auto&& step_hook) {
        auto tp0 = std::chrono::steady_clock::now();
        uint64_t iter = 0;
        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            if (elapsed >= dur_sec && iter > 0) break;
            step_hook(iter, elapsed, dur_sec);
            eng.launch_graph_waves(4u);
            ++iter;
            if ((iter & 7u) == 0u) {
                eng.sync_stream();
            }
        }
        CompactSummaryV3 s_now = eng.read_summary();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        pm[p_idx].wall_sec    = dt;
        pm[p_idx].transitions = s_now.transitions_completed - s_prev.transitions_completed;
        pm[p_idx].activations = s_now.activations_published - s_prev.activations_published;
        s_prev = s_now;
        return s_now;
    };

    // ------------------------------------------------------------------------
    // Phase A (0-20%): Familiar sensory perturbations + consistent grounding
    // ------------------------------------------------------------------------
    std::vector<uint32_t> pending_corrs;
    run_phase_window(0, phase_dur, [&](uint64_t iter, double, double) {
        if ((iter & 3u) == 0u) {
            auto batch = make_sensory_batch(probe_rng, st.num_tiles, 32u, corr_seq, false, false, false);
            pending_corrs.clear();
            for (const auto& ev : batch) pending_corrs.push_back(ev.corr_id);
            eng.enqueue_sensory(batch);
        } else if ((iter & 3u) == 1u && !pending_corrs.empty()) {
            auto gbatch = make_sensory_batch(probe_rng, st.num_tiles, (uint32_t)pending_corrs.size(),
                                             corr_seq, false, false, true, &pending_corrs);
            eng.enqueue_sensory(gbatch);
            pending_corrs.clear();
        }
    });

    // ------------------------------------------------------------------------
    // Phase B (20-40%): True Endogenous Silence (I_ext = 0)
    // ------------------------------------------------------------------------
    run_phase_window(1, phase_dur, [&](uint64_t, double, double) {
        // Strictly zero external sensory input
    });
    const uint64_t silence1_transitions = pm[1].transitions;
    const uint64_t silence1_new_acts    = pm[1].activations;

    // ------------------------------------------------------------------------
    // Phase C (40-60%): Novel / Contradictory + 4x Rare Pinned Exceptions
    // ------------------------------------------------------------------------
    uint32_t rare_batches_sent = 0u;
    run_phase_window(2, phase_dur, [&](uint64_t iter, double elapsed, double dur) {
        double frac = (dur > 0.0) ? (elapsed / dur) : 1.0;
        if (rare_batches_sent < 4u && frac >= 0.15 + 0.20 * (double)rare_batches_sent) {
            auto rbatch = make_sensory_batch(probe_rng, st.num_tiles, 16u, corr_seq, true, true, false);
            eng.enqueue_sensory(rbatch);
            ++rare_batches_sent;
        } else if ((iter & 3u) == 0u) {
            auto batch = make_sensory_batch(probe_rng, st.num_tiles, 48u, corr_seq, true, false, false);
            pending_corrs.clear();
            for (const auto& ev : batch) pending_corrs.push_back(ev.corr_id);
            eng.enqueue_sensory(batch);
        } else if ((iter & 3u) == 1u && !pending_corrs.empty()) {
            auto gbatch = make_sensory_batch(probe_rng, st.num_tiles, (uint32_t)pending_corrs.size(),
                                             corr_seq, true, false, true, &pending_corrs);
            eng.enqueue_sensory(gbatch);
            pending_corrs.clear();
        }
    });
    // Guarantee all 4 rare batches were sent even on very short wall_sec runs
    while (rare_batches_sent < 4u) {
        auto rbatch = make_sensory_batch(probe_rng, st.num_tiles, 16u, corr_seq, true, true, false);
        eng.enqueue_sensory(rbatch);
        eng.launch_graph_waves(1u);
        ++rare_batches_sent;
    }

    // ------------------------------------------------------------------------
    // Phase D (60-80%): 5 Live Vivarium ControlDeltaV3 Interventions (No Reset)
    // ------------------------------------------------------------------------
    uint32_t ctrl_applied = 0u;
    auto do_intervention = [&](uint32_t idx) {
        ControlDeltaV3 cd{};
        std::string cname;
        bool verified = true;
        if (idx == 0u) {
            cd.op = CTRL_SET_MODULATION;
            cd.target_region = 0xFFFFFFFFu;
            cd.values[0] = 1.05f; cd.values[1] = 0.12f; cd.values[2] = 0.92f;
            cd.values[3] = 0.032f; cd.values[4] = 0.24f; cd.values[5] = 0.42f;
            cname = "CTRL_SET_MODULATION";
        } else if (idx == 1u) {
            cd.op = CTRL_SET_FREEZE_MASK;
            cd.target_region = 4u;
            cd.mask_or_flag = V3_FREEZE_SPROUT;
            cname = "CTRL_SET_FREEZE_MASK_SPROUT_R4";
        } else if (idx == 2u) {
            cd.op = CTRL_SWAP_MICROPROG;
            cd.target_region = 0xFFFFFFFFu;
            cd.target_prog = 4u;
            cd.custom_prog = make_custom_vivarium_program_4();
            verified = verify_microprogram(cd.custom_prog);
            cname = "CTRL_SWAP_MICROPROG_CUSTOM4";
        } else if (idx == 3u) {
            cd.op = CTRL_SET_PLASTICITY_LR;
            cd.target_region = 0xFFFFFFFFu;
            cd.scalar_param = 0.025f;
            cname = "CTRL_SET_PLASTICITY_LR";
        } else {
            cd.op = CTRL_SET_FREEZE_MASK;
            cd.target_region = 0xFFFFFFFFu;
            cd.mask_or_flag = 0u;
            cname = "CTRL_CLEAR_FREEZE_MASK";
        }
        eng.apply_control_delta(cd);
        eng.launch_graph_waves(2u);
        CompactSummaryV3 cs = eng.read_summary();
        interventions.push_back({idx, cd.op, cname, cs.law_version, cs.transitions_completed, verified});
    };

    run_phase_window(3, phase_dur, [&](uint64_t, double elapsed, double dur) {
        double frac = (dur > 0.0) ? (elapsed / dur) : 1.0;
        if (ctrl_applied < 5u && frac >= 0.08 + 0.18 * (double)ctrl_applied) {
            do_intervention(ctrl_applied);
            ++ctrl_applied;
        }
    });
    while (ctrl_applied < 5u) {
        do_intervention(ctrl_applied);
        ++ctrl_applied;
    }

    // ------------------------------------------------------------------------
    // Phase E (80-100%): Silence2 + Familiar Retention
    // ------------------------------------------------------------------------
    CompactSummaryV3 s_final = run_phase_window(4, phase_dur, [&](uint64_t iter, double elapsed, double dur) {
        double frac = (dur > 0.0) ? (elapsed / dur) : 1.0;
        if (frac >= 0.50) {
            if ((iter & 3u) == 0u) {
                auto batch = make_sensory_batch(probe_rng, st.num_tiles, 32u, corr_seq, false, false, false);
                pending_corrs.clear();
                for (const auto& ev : batch) pending_corrs.push_back(ev.corr_id);
                eng.enqueue_sensory(batch);
            } else if ((iter & 3u) == 1u && !pending_corrs.empty()) {
                auto gbatch = make_sensory_batch(probe_rng, st.num_tiles, (uint32_t)pending_corrs.size(),
                                                 corr_seq, false, false, true, &pending_corrs);
                eng.enqueue_sensory(gbatch);
                pending_corrs.clear();
            }
        }
    });

    const double wall_sec_actual = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run_start).count();
    const uint64_t run_host_syncs = eng.host_syncs;
    const double   run_h2d_mb     = (double)eng.h2d_bytes / (1024.0 * 1024.0);
    const double   run_d2h_mb     = (double)eng.d2h_bytes / (1024.0 * 1024.0);

    // ------------------------------------------------------------------------
    // Coherent-Cut D2H -> SC19V4 Save/Load -> Fresh GPU Upload -> 32-Wave Continuation
    // ------------------------------------------------------------------------
    eng.download_coherent_state(st);
    const double geom_eff_rank_end = compute_geom_eff_rank(st.node_z, st.node_active);
    const double visit_gini_end    = compute_visit_gini(st.node_visits, st.node_active);
    eng.destroy();

    const bool save_ok = save_sc19v4(cfg.ckpt_path, st, s_final.transitions_completed, s_final.law_version);
    V3HostState st_loaded;
    st_loaded.cfg = st.cfg;
    Sc19V4Header hdr_loaded{};
    const bool load_ok = save_ok && load_sc19v4(cfg.ckpt_path, st_loaded, hdr_loaded);

    uint64_t cont_transitions = 0;
    bool     cont_finite_ok   = false;
    if (load_ok) {
        V3GpuEngine eng2;
        eng2.init_from_host(st_loaded, hdr_loaded.law_version);
        eng2.launch_graph_waves(2u); // 2 * 16 = 32 continuation waves
        CompactSummaryV3 s_cont = eng2.read_summary();
        cont_transitions = s_cont.transitions_completed;
        cont_finite_ok   = (s_cont.finite_ok != 0u);
        eng2.destroy();
    }

    // ------------------------------------------------------------------------
    // Emit Single Clean JSON Object to stdout
    // ------------------------------------------------------------------------
    const double safe_wall = std::max(1e-6, wall_sec_actual);
    const char* phase_names[5] = {
        "A_familiar", "B_silence1", "C_novel_rare", "D_vivarium_ctrl", "E_silence2_retention"
    };

    std::printf("{\n");
    std::printf("  \"tag\": \"%s\",\n", json_escape(cfg.tag).c_str());
    std::printf("  \"backend\": \"cuda\",\n");
    std::printf("  \"device_name\": \"%s\",\n", json_escape(prop.name).c_str());
    std::printf("  \"num_nodes\": %u,\n", st.cfg.num_nodes);
    std::printf("  \"num_frontiers\": %u,\n", cfg.num_frontiers);
    std::printf("  \"quantum_steps\": %u,\n", cfg.quantum_steps);
    std::printf("  \"seed\": %u,\n", cfg.seed);
    std::printf("  \"wall_sec_actual\": %.4f,\n", wall_sec_actual);
    std::printf("  \"seeded_active_nodes\": %u,\n", st.seeded_active_nodes);

    std::printf("  \"performance\": {\n");
    std::printf("    \"transitions_total\": %llu,\n", (unsigned long long)s_final.transitions_completed);
    std::printf("    \"activations_total\": %llu,\n", (unsigned long long)s_final.activations_published);
    std::printf("    \"transitions_per_sec\": %.2f,\n", (double)s_final.transitions_completed / safe_wall);
    std::printf("    \"activations_per_sec\": %.2f,\n", (double)s_final.activations_published / safe_wall);
    std::printf("    \"host_syncs\": %llu,\n", (unsigned long long)run_host_syncs);
    std::printf("    \"h2d_mb\": %.4f,\n", run_h2d_mb);
    std::printf("    \"d2h_mb\": %.4f,\n", run_d2h_mb);
    std::printf("    \"phases\": {\n");
    for (int p = 0; p < 5; ++p) {
        double p_dt = std::max(1e-6, pm[p].wall_sec);
        std::printf("      \"%s\": {\n", phase_names[p]);
        std::printf("        \"wall_sec\": %.4f,\n", pm[p].wall_sec);
        std::printf("        \"transitions\": %llu,\n", (unsigned long long)pm[p].transitions);
        std::printf("        \"activations\": %llu,\n", (unsigned long long)pm[p].activations);
        std::printf("        \"transitions_per_sec\": %.2f,\n", (double)pm[p].transitions / p_dt);
        std::printf("        \"activations_per_sec\": %.2f\n", (double)pm[p].activations / p_dt);
        std::printf("      }%s\n", (p < 4) ? "," : "");
    }
    std::printf("    }\n");
    std::printf("  },\n");

    std::printf("  \"growth\": {\n");
    std::printf("    \"seeded_active_nodes\": %u,\n", st.seeded_active_nodes);
    std::printf("    \"active_nodes_end\": %u,\n", s_final.active_nodes_est);
    std::printf("    \"nodes_sprouted\": %llu,\n", (unsigned long long)s_final.nodes_sprouted);
    std::printf("    \"nodes_pruned\": %llu,\n", (unsigned long long)s_final.nodes_pruned);
    std::printf("    \"edges_rewired\": %llu,\n", (unsigned long long)s_final.edges_rewired);
    std::printf("    \"unmatched_gaps\": %llu,\n", (unsigned long long)s_final.unmatched_gaps);
    std::printf("    \"hot_act_occupancy\": %.4f\n", (double)s_final.hot_act_occupancy);
    std::printf("  },\n");

    std::printf("  \"developmental_health\": {\n");
    std::printf("    \"silence1_transitions\": %llu,\n", (unsigned long long)silence1_transitions);
    std::printf("    \"silence1_new_acts\": %llu,\n", (unsigned long long)silence1_new_acts);
    std::printf("    \"cold_summaries_written\": %llu,\n", (unsigned long long)s_final.cold_summaries_written);
    std::printf("    \"retro_branches\": %llu,\n", (unsigned long long)s_final.retro_branches);
    std::printf("    \"weak_forks\": %llu,\n", (unsigned long long)s_final.weak_forks_spawned);
    std::printf("    \"convergences\": %llu,\n", (unsigned long long)s_final.convergences);
    std::printf("    \"custom_prog_execs\": %llu,\n", (unsigned long long)s_final.custom_prog_execs);
    std::printf("    \"geom_eff_rank_start\": %.4f,\n", geom_eff_rank_start);
    std::printf("    \"geom_eff_rank_end\": %.4f,\n", geom_eff_rank_end);
    std::printf("    \"visit_gini_end\": %.4f,\n", visit_gini_end);
    std::printf("    \"mean_energy\": %.4f,\n", (double)s_final.mean_energy);
    std::printf("    \"mean_pred_mse\": %.6f,\n", (double)s_final.mean_pred_mse);
    std::printf("    \"mean_pred_norm\": %.4f,\n", (double)s_final.mean_pred_norm);
    std::printf("    \"sensory_perturbed\": %llu,\n", (unsigned long long)s_final.sensory_perturbed);
    std::printf("    \"outcomes_grounded\": %llu,\n", (unsigned long long)s_final.outcomes_grounded);
    std::printf("    \"cross_tile_msgs\": %llu,\n", (unsigned long long)s_final.cross_tile_msgs);
    std::printf("    \"deferred_or_rejected\": %llu,\n", (unsigned long long)s_final.deferred_or_rejected);
    std::printf("    \"finite_ok\": %s\n", (s_final.finite_ok != 0u) ? "true" : "false");
    std::printf("  },\n");

    std::printf("  \"vivarium_interventions\": [\n");
    for (size_t i = 0; i < interventions.size(); ++i) {
        const auto& iv = interventions[i];
        std::printf("    {\"index\": %u, \"op\": %u, \"name\": \"%s\", \"law_version\": %u, \"transitions_at_apply\": %llu, \"verified\": %s}%s\n",
                    iv.index, iv.op, json_escape(iv.name).c_str(), iv.law_version,
                    (unsigned long long)iv.transitions_at_apply,
                    iv.verified ? "true" : "false",
                    (i + 1 < interventions.size()) ? "," : "");
    }
    std::printf("  ],\n");

    std::printf("  \"sc19v4_roundtrip\": {\n");
    std::printf("    \"ckpt_path\": \"%s\",\n", json_escape(cfg.ckpt_path).c_str());
    std::printf("    \"save_ok\": %s,\n", save_ok ? "true" : "false");
    std::printf("    \"load_ok\": %s,\n", load_ok ? "true" : "false");
    std::printf("    \"loaded_law_version\": %u,\n", hdr_loaded.law_version);
    std::printf("    \"loaded_total_transitions\": %llu,\n", (unsigned long long)hdr_loaded.total_transitions);
    std::printf("    \"continuation_waves\": 32,\n");
    std::printf("    \"continuation_transitions\": %llu,\n", (unsigned long long)cont_transitions);
    std::printf("    \"continuation_finite_ok\": %s\n", cont_finite_ok ? "true" : "false");
    std::printf("  }\n");
    std::printf("}\n");

    return 0;
}
