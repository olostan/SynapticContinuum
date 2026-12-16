// ============================================================================
// SO-19 GPU-First Feasibility Prototype — Design A (Apple Metal / MSL 3.0)
// Trajectory-Centric Persistent SIMT Workers
// ============================================================================
// Compile:
//   clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src/gpu_first \
//     experiments/EXP-0012-regenerative-computational-media/src/gpu_first/proto_a_metal.mm \
//     -o /tmp/proto_a_metal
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

// ============================================================================
// Host/Device Shared PODs (must match MSL definitions byte-for-byte)
// ============================================================================

struct KernelParams {
    uint32_t num_nodes;
    uint32_t total_nodes;      // num_nodes + sprout_cap
    uint32_t sprout_cap;
    uint32_t max_frontiers;
    uint32_t q_cap;
    uint32_t act_log_mask;
    uint32_t steps_per_quantum;
    uint32_t target_transitions;
    uint32_t free_run_silence;
    uint32_t num_workers;
    uint32_t _pad0;
    uint32_t _pad1;
};

struct QueueMeta {
    uint32_t q_in_head[4];
    uint32_t q_in_size[4];
    uint32_t q_out_tail[4];
    uint32_t act_counter;
    uint32_t sprout_counter;
    uint32_t spare_alloc;
    uint32_t next_traj_id;
    uint32_t physical_waves;
    uint32_t _pad[3];
};

// Per-batch 32-bit atomic counters (accumulated into 64-bit on host each sync)
enum CounterIdx : uint32_t {
    CNT_TRANSITIONS = 0,
    CNT_ACTIVATIONS = 1,
    CNT_GEOM_PRED   = 2,
    CNT_SOFT_RES    = 3,
    CNT_HIST_ATTN   = 4,
    CNT_PLASTICITY  = 5,
    CNT_WEAK_FORKS  = 6,
    CNT_CONVERGENCE = 7,
    CNT_UNMATCHED   = 8,
    CNT_STRUCT_CMT  = 9,
    CNT_CROSS_SHARD = 10,
    CNT_DEFERRED    = 11,
    CNT_TOTAL       = 12
};

// Packed SoA offsets for frontiers (each array has length max_frontiers)
// fr_u32: 0=traj_id, 1=head_act_id, 2=cur_node_id, 3=logical_time,
//         4=law_class, 5=status, 6=branch_budget, 7=steps_done
// fr_f32: 0=energy, 1=uncertainty, 2=cadence_dt, 3=salience

static inline uint16_t float_to_half_bits(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline float half_bits_to_float(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

// ============================================================================
// Embedded MSL 3.0 Shader Source
// ============================================================================
static const char* kDesignAMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint GF_DIM         = 16u;
constant uint GF_D_OUT       = 4u;
constant uint GF_D_MOD       = 6u;
constant uint GF_K_EDGES     = 8u;
constant uint GF_HIST_SLOTS  = 4u;
constant uint GF_NUM_LAWS    = 4u;
constant uint GF_NUM_REGIONS = 8u;
constant uint GF_TILE_NODES  = 256u;

constant uint LAW_FAST_PRED    = 0u;
constant uint LAW_HIST_ASSOC   = 1u;
constant uint LAW_EXPLORE_FORK = 2u;
constant uint LAW_CONSOLIDATE  = 3u;

constant uint CNT_TRANSITIONS = 0u;
constant uint CNT_ACTIVATIONS = 1u;
constant uint CNT_GEOM_PRED   = 2u;
constant uint CNT_SOFT_RES    = 3u;
constant uint CNT_HIST_ATTN   = 4u;
constant uint CNT_PLASTICITY  = 5u;
constant uint CNT_WEAK_FORKS  = 6u;
constant uint CNT_CONVERGENCE = 7u;
constant uint CNT_UNMATCHED   = 8u;
constant uint CNT_STRUCT_CMT  = 9u;
constant uint CNT_CROSS_SHARD = 10u;
constant uint CNT_DEFERRED    = 11u;

struct KernelParams {
    uint num_nodes;
    uint total_nodes;
    uint sprout_cap;
    uint max_frontiers;
    uint q_cap;
    uint act_log_mask;
    uint steps_per_quantum;
    uint target_transitions;
    uint free_run_silence;
    uint num_workers;
    uint _pad0;
    uint _pad1;
};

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
    uint  _pad[2];
};

struct QueueMeta {
    atomic_uint q_in_head[4];
    uint        q_in_size[4];
    atomic_uint q_out_tail[4];
    atomic_uint act_counter;
    atomic_uint sprout_counter;
    atomic_uint spare_alloc;
    atomic_uint next_traj_id;
    uint        physical_waves;
    uint        _pad[3];
};

inline float clampf_safe(float v, float lo, float hi) {
    return clamp(isnan(v) ? 0.0f : v, lo, hi);
}

inline void get_law_coeffs(uint law, float gain, float inhibit, float tempo, float novelty,
                           thread float& alpha_z, thread float& beta_h,
                           thread float& gamma_dz, thread float& delta_node) {
    if (law == LAW_FAST_PRED) {
        alpha_z    = 0.65f * gain;
        beta_h     = 0.20f;
        gamma_dz   = 0.45f * tempo;
        delta_node = 0.15f;
    } else if (law == LAW_HIST_ASSOC) {
        alpha_z    = 0.45f * gain;
        beta_h     = 0.48f;
        gamma_dz   = 0.25f;
        delta_node = 0.22f;
    } else if (law == LAW_EXPLORE_FORK) {
        alpha_z    = 0.50f * gain;
        beta_h     = 0.30f;
        gamma_dz   = 0.55f + 0.25f * novelty;
        delta_node = -0.15f * inhibit;
    } else {
        alpha_z    = 0.55f * (1.0f - 0.30f * inhibit);
        beta_h     = 0.38f;
        gamma_dz   = 0.18f;
        delta_node = 0.35f;
    }
}

// ============================================================================
// Mapping 0: 1 Lane / Thread per Frontier (warp-chunked law-sharded claiming)
// ============================================================================
kernel void design_a_step_lane(
    constant KernelParams&    P               [[buffer(0)]],
    device const RegionParams* regions        [[buffer(1)]],
    device half*              node_z_h        [[buffer(2)]],
    device uint*              node_edge_dst   [[buffer(3)]],
    device half*              node_edge_w_h   [[buffer(4)]],
    device half*              node_edge_dz_h  [[buffer(5)]],
    device uint*              node_hist_act   [[buffer(6)]],
    device atomic_uint*       node_hist_cur   [[buffer(7)]],
    device uint*              node_law        [[buffer(8)]],
    device uint*              node_region     [[buffer(9)]],
    device float*             node_elig       [[buffer(10)]],
    device float*             node_fatigue    [[buffer(11)]],
    device atomic_uint*       node_last_fr    [[buffer(12)]],
    device CausalActRecord*   act_log         [[buffer(13)]],
    device uint*              fr_u32          [[buffer(14)]],
    device float*             fr_f32          [[buffer(15)]],
    device float*             fr_z_ctx        [[buffer(16)]],
    device float*             fr_h_carry      [[buffer(17)]],
    device const uint*        q_in            [[buffer(18)]],
    device uint*              q_out           [[buffer(19)]],
    device QueueMeta*         q_meta          [[buffer(20)]],
    device atomic_uint*       counters        [[buffer(21)]],
    uint tid      [[thread_position_in_grid]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    if (tid >= P.num_workers) return;

    const uint MF = P.max_frontiers;
    const uint warp_id = tid >> 5;
    const uint pref_law = warp_id & 3u;

    // Local telemetry accumulators (flushed once per worker at kernel exit)
    uint loc_trans = 0u, loc_acts = 0u, loc_geom = 0u, loc_soft = 0u;
    uint loc_hist = 0u, loc_plast = 0u, loc_forks = 0u, loc_conv = 0u;
    uint loc_unmatched = 0u, loc_struct = 0u, loc_xshard = 0u, loc_defer = 0u;

    // Bounded persistent worker loop over all 4 law-sharded queues
    for (uint shard_try = 0u; shard_try < 4u; ++shard_try) {
        uint shard = (pref_law + shard_try) & 3u;
        uint shard_sz = q_meta->q_in_size[shard];
        if (shard_sz == 0u) continue;

        while (true) {
            // Check finite transition budget (warp-uniform check via lane 0)
            uint budget_hit = 0u;
            if (P.free_run_silence == 0u && lane == 0u) {
                uint done = atomic_load_explicit(&counters[CNT_TRANSITIONS], memory_order_relaxed);
                budget_hit = (done >= P.target_transitions) ? 1u : 0u;
            }
            if (simd_broadcast_first(budget_hit) != 0u) break;

            // Warp-chunked claim: lane 0 reserves 32 slots from shard -> 1 atomic/32 frontiers
            uint base = 0u;
            if (lane == 0u) {
                base = atomic_fetch_add_explicit(&q_meta->q_in_head[shard], 32u, memory_order_relaxed);
            }
            base = simd_broadcast_first(base);
            if (base >= shard_sz) break;

            uint slot = base + lane;
            if (slot >= shard_sz) continue;

            uint f = q_in[shard * P.q_cap + slot];
            if (f >= MF) continue;

            uint status = fr_u32[5u * MF + f];
            if (status == 0u) continue;

            // Load frontier hot state into registers
            uint  traj_id       = fr_u32[0u * MF + f];
            uint  head_act_id   = fr_u32[1u * MF + f];
            uint  cur_node      = fr_u32[2u * MF + f];
            uint  logical_time  = fr_u32[3u * MF + f];
            uint  law           = fr_u32[4u * MF + f];
            uint  branch_budget = fr_u32[6u * MF + f];
            uint  steps_done    = fr_u32[7u * MF + f];

            float energy      = fr_f32[0u * MF + f];
            float uncertainty = fr_f32[1u * MF + f];
            float cadence_dt  = fr_f32[2u * MF + f];
            float salience    = fr_f32[3u * MF + f];

            float z_ctx[16];
            float h_carry[16];
            uint f_off = f * GF_DIM;
            for (uint d = 0u; d < GF_DIM; ++d) {
                z_ctx[d]   = fr_z_ctx[f_off + d];
                h_carry[d] = fr_h_carry[f_off + d];
            }

            uint prev_parent_act_id = head_act_id;
            uint q_steps = 0u;

            // Execute Q chained native transitions without exiting kernel
            for (uint q = 0u; q < P.steps_per_quantum; ++q) {
                if (status == 0u) break;

                uint reg = node_region[cur_node] & 7u;
                RegionParams rp = regions[reg];

                // ------------------------------------------------------------
                // 1. Contextual geometry prediction (law-class specific math)
                // ------------------------------------------------------------
                float alpha_z, beta_h, gamma_dz, delta_node;
                get_law_coeffs(law, rp.mod_vec[0], rp.mod_vec[1], rp.mod_vec[2], rp.mod_vec[5],
                               alpha_z, beta_h, gamma_dz, delta_node);

                uint e0 = (logical_time + law) & 7u;
                float e0_w = float(node_edge_w_h[cur_node * GF_K_EDGES + e0]);
                uint dz_base = (cur_node * GF_K_EDGES + e0) * GF_DIM;
                uint cz_base = cur_node * GF_DIM;

                float z_next[16];
                float norm2 = 0.0f;
                for (uint d = 0u; d < GF_DIM; ++d) {
                    float cur_z = float(node_z_h[cz_base + d]);
                    float dz_d  = float(node_edge_dz_h[dz_base + d]) * e0_w;
                    float raw = alpha_z * z_ctx[d] + beta_h * h_carry[d]
                              + gamma_dz * dz_d + delta_node * cur_z;
                    float v = (law == LAW_EXPLORE_FORK)
                              ? tanh(raw + 0.14f * sin(raw * 2.0f + float(d)))
                              : tanh(raw);
                    z_next[d] = v;
                    norm2 += v * v;
                }
                float inv_n = rsqrt(norm2 + 1e-6f);
                for (uint d = 0u; d < GF_DIM; ++d) z_next[d] *= inv_n;
                loc_geom++;

                // ------------------------------------------------------------
                // 2. Soft candidate resolution: 8 outgoing edges + 2 geo probes
                // ------------------------------------------------------------
                uint  best_node = node_edge_dst[cur_node * GF_K_EDGES];
                float best_dist2 = 1e9f;
                float best_score = -1e9f;
                float second_score = -1e9f;
                uint  worst_edge = 0u;
                float worst_w = 1e9f;

                for (uint e = 0u; e < GF_K_EDGES; ++e) {
                    uint dst = node_edge_dst[cur_node * GF_K_EDGES + e];
                    float ew = float(node_edge_w_h[cur_node * GF_K_EDGES + e]);
                    if (ew < worst_w) { worst_w = ew; worst_edge = e; }

                    uint dz_off = dst * GF_DIM;
                    float d2 = 0.0f;
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        float diff = z_next[d] - float(node_z_h[dz_off + d]);
                        d2 += diff * diff;
                    }
                    float sc = -d2 + 0.15f * ew - 0.10f * node_fatigue[dst];
                    if (sc > best_score) {
                        second_score = best_score;
                        best_score = sc;
                        best_dist2 = d2;
                        best_node = dst;
                    } else if (sc > second_score) {
                        second_score = sc;
                    }
                }

                // 2 nearby geometric probes within the same physical tile
                uint tile = (cur_node < P.num_nodes) ? (cur_node / GF_TILE_NODES) : 0u;
                uint tile_base = tile * GF_TILE_NODES;
                uint tile_len = min(GF_TILE_NODES, P.num_nodes - tile_base);
                for (uint p = 0u; p < 2u; ++p) {
                    uint probe = tile_base + ((cur_node * 131u + logical_time * 17u + p * 73u) % tile_len);
                    uint pz_off = probe * GF_DIM;
                    float d2 = 0.0f;
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        float diff = z_next[d] - float(node_z_h[pz_off + d]);
                        d2 += diff * diff;
                    }
                    float sc = -d2 - 0.05f - 0.10f * node_fatigue[probe];
                    if (sc > best_score) {
                        second_score = best_score;
                        best_score = sc;
                        best_dist2 = d2;
                        best_node = probe;
                    } else if (sc > second_score) {
                        second_score = sc;
                    }
                }
                loc_soft++;

                uint next_node = best_node;
                uint act_flags = (status == 2u) ? 4u : 0u;
                bool is_unmatched = (best_dist2 > rp.unmatched_thresh_sq);

                if (is_unmatched) {
                    loc_unmatched++;
                    act_flags |= 2u;
                    if ((rp.freeze_mask & 1u) == 0u) {
                        uint sp = atomic_fetch_add_explicit(&q_meta->sprout_counter, 1u, memory_order_relaxed);
                        if (sp < P.sprout_cap) {
                            uint new_node = P.num_nodes + sp;
                            uint nz_off = new_node * GF_DIM;
                            for (uint d = 0u; d < GF_DIM; ++d) {
                                node_z_h[nz_off + d] = half(z_next[d]);
                            }
                            for (uint e = 0u; e < GF_K_EDGES; ++e) {
                                uint c_dst = (e == 0u) ? cur_node : node_edge_dst[cur_node * GF_K_EDGES + e];
                                node_edge_dst[new_node * GF_K_EDGES + e] = c_dst;
                                node_edge_w_h[new_node * GF_K_EDGES + e] = half(0.55f);
                                uint ndz = (new_node * GF_K_EDGES + e) * GF_DIM;
                                for (uint d = 0u; d < GF_DIM; ++d) {
                                    node_edge_dz_h[ndz + d] = half(float(node_z_h[c_dst * GF_DIM + d]) - z_next[d]);
                                }
                            }
                            for (uint h = 0u; h < GF_HIST_SLOTS; ++h) {
                                node_hist_act[new_node * GF_HIST_SLOTS + h] = node_hist_act[cur_node * GF_HIST_SLOTS + h];
                            }
                            node_law[new_node] = law;
                            node_region[new_node] = reg;
                            node_elig[new_node] = 0.50f;
                            node_fatigue[new_node] = 0.0f;

                            // Wire cur_node's weakest edge to new_node
                            node_edge_dst[cur_node * GF_K_EDGES + worst_edge] = new_node;
                            node_edge_w_h[cur_node * GF_K_EDGES + worst_edge] = half(0.65f);
                            uint cdz = (cur_node * GF_K_EDGES + worst_edge) * GF_DIM;
                            for (uint d = 0u; d < GF_DIM; ++d) {
                                node_edge_dz_h[cdz + d] = half(z_next[d] - float(node_z_h[cz_base + d]));
                            }
                            next_node = new_node;
                        } else {
                            // Bounded re-anchoring of weakest edge
                            node_edge_dst[cur_node * GF_K_EDGES + worst_edge] = best_node;
                            node_edge_w_h[cur_node * GF_K_EDGES + worst_edge] = half(0.60f);
                            uint cdz = (cur_node * GF_K_EDGES + worst_edge) * GF_DIM;
                            for (uint d = 0u; d < GF_DIM; ++d) {
                                node_edge_dz_h[cdz + d] = half(z_next[d] - float(node_z_h[cz_base + d]));
                            }
                        }
                        loc_struct++;
                    }
                }

                // ------------------------------------------------------------
                // 3. Historical associative attention: 4 exact + 2 neighbor
                // ------------------------------------------------------------
                float y_same[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float y_cross[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float w_same = 0.0f, w_cross = 0.0f;
                float z_hist[16];
                for (uint d = 0u; d < GF_DIM; ++d) z_hist[d] = 0.0f;
                float w_tot = 0.0f;

                float attn_temp = (law == LAW_HIST_ASSOC) ? 2.5f : 1.5f;
                uint nbr0 = node_edge_dst[next_node * GF_K_EDGES + 0u];
                uint nbr1 = node_edge_dst[next_node * GF_K_EDGES + 1u];

                for (uint k = 0u; k < 6u; ++k) {
                    uint h_slot_idx;
                    if (k < 4u) {
                        h_slot_idx = node_hist_act[next_node * GF_HIST_SLOTS + k];
                    } else if (k == 4u) {
                        h_slot_idx = node_hist_act[nbr0 * GF_HIST_SLOTS + (logical_time & 3u)];
                    } else {
                        h_slot_idx = node_hist_act[nbr1 * GF_HIST_SLOTS + ((logical_time + 1u) & 3u)];
                    }
                    device const CausalActRecord& rec = act_log[h_slot_idx & P.act_log_mask];

                    float dot_v = 0.0f;
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        dot_v += z_next[d] * rec.z_act[d];
                    }
                    bool is_cross = (rec.traj_id != traj_id);
                    bool shared_anc = (rec.parent_act_id == head_act_id) ||
                                      (rec.act_id == head_act_id) ||
                                      (rec.parent_act_id > 0u && rec.parent_act_id == prev_parent_act_id);
                    float factor = (is_cross ? 1.15f : 0.90f) * (shared_anc ? 1.25f : 1.0f);
                    float w = exp(clampf_safe(dot_v * attn_temp, -6.0f, 6.0f)) *
                              clampf_safe(rec.credit_weight, 0.05f, 2.0f) * factor;

                    if (is_cross && !shared_anc) {
                        w_cross += w;
                        for (uint o = 0u; o < GF_D_OUT; ++o) y_cross[o] += w * rec.y_pred[o];
                    } else {
                        w_same += w;
                        for (uint o = 0u; o < GF_D_OUT; ++o) y_same[o] += w * rec.y_pred[o];
                    }
                    w_tot += w;
                    for (uint d = 0u; d < GF_DIM; ++d) z_hist[d] += w * rec.z_act[d];
                }

                float y_pred[4];
                float denom_y = w_same + 0.55f * w_cross + 1e-6f;
                for (uint o = 0u; o < GF_D_OUT; ++o) {
                    y_pred[o] = tanh((y_same[o] + 0.55f * y_cross[o]) / denom_y);
                }
                float inv_wt = 1.0f / (w_tot + 1e-6f);
                for (uint d = 0u; d < GF_DIM; ++d) z_hist[d] *= inv_wt;
                loc_hist++;

                // ------------------------------------------------------------
                // 4. Append-only causal activation publication (lock-free)
                // ------------------------------------------------------------
                uint raw_idx = atomic_fetch_add_explicit(&q_meta->act_counter, 1u, memory_order_relaxed);
                uint new_act_id = raw_idx + 1u;
                uint log_slot = raw_idx & P.act_log_mask;
                uint next_time = logical_time + 1u;

                device CausalActRecord& out_rec = act_log[log_slot];
                out_rec.act_id        = new_act_id;
                out_rec.parent_act_id = head_act_id;
                out_rec.orig_node_id  = next_node;
                out_rec.traj_id       = traj_id;
                out_rec.logical_time  = next_time;
                out_rec.flags         = act_flags;
                out_rec.credit_weight = clampf_safe(energy * salience, 0.05f, 2.0f);
                out_rec.energy_snap   = energy;
                for (uint d = 0u; d < GF_DIM; ++d) out_rec.z_act[d] = z_next[d];
                for (uint o = 0u; o < GF_D_OUT; ++o) out_rec.y_pred[o] = y_pred[o];
                for (uint m = 0u; m < GF_D_MOD; ++m) out_rec.m_snap[m] = rp.mod_vec[m];
                out_rec._pad[0] = 0u;
                out_rec._pad[1] = 0u;

                uint h_pos = atomic_fetch_add_explicit(&node_hist_cur[next_node], 1u, memory_order_relaxed) & (GF_HIST_SLOTS - 1u);
                node_hist_act[next_node * GF_HIST_SLOTS + h_pos] = log_slot;
                loc_acts++;

                // ------------------------------------------------------------
                // 5. Local modulation & plasticity update (FP32 elig + FP16 nudge)
                // ------------------------------------------------------------
                float margin = max(0.0f, best_score - second_score);
                float bimodal_u = (w_same > 0.0f && w_cross > 0.0f)
                                  ? (2.0f * min(w_same, w_cross) / (w_same + w_cross + 1e-6f))
                                  : 0.0f;
                float step_uncert = clampf_safe(0.5f * best_dist2 + 0.35f * bimodal_u - 0.15f * margin, 0.02f, 1.5f);

                if ((rp.freeze_mask & 2u) == 0u) {
                    float lr = rp.plasticity_lr * rp.mod_vec[3] * (law == LAW_CONSOLIDATE ? 1.8f : 1.0f);
                    float elig = node_elig[next_node];
                    node_elig[next_node] = clampf_safe(0.92f * elig + 0.08f * salience, 0.01f, 2.0f);
                    node_fatigue[cur_node] = clampf_safe(node_fatigue[cur_node] + 0.02f, 0.0f, 0.90f);
                    node_fatigue[next_node] = clampf_safe(node_fatigue[next_node] * 0.97f, 0.0f, 0.90f);

                    uint nz_off = next_node * GF_DIM;
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        float cur_nz = float(node_z_h[nz_off + d]);
                        float upd = clampf_safe((1.0f - lr) * cur_nz + lr * z_next[d], -2.0f, 2.0f);
                        node_z_h[nz_off + d] = half(upd);
                    }
                }
                loc_plast++;

                for (uint d = 0u; d < GF_DIM; ++d) {
                    h_carry[d] = clampf_safe(0.70f * h_carry[d] + 0.20f * z_next[d] + 0.10f * z_hist[d], -2.0f, 2.0f);
                    z_ctx[d]   = z_next[d];
                }
                energy      = clampf_safe(0.96f * energy + 0.04f * (0.78f + 0.22f * salience - 0.12f * rp.mod_vec[1]), 0.10f, 1.50f);
                uncertainty = clampf_safe(0.60f * uncertainty + 0.40f * step_uncert, 0.01f, 1.50f);
                salience    = clampf_safe(0.85f * salience + 0.15f * (0.5f + 0.5f * rp.mod_vec[5] * uncertainty), 0.10f, 1.50f);

                // ------------------------------------------------------------
                // 6. Next frontier, cross-shard, convergence, weak-fork
                // ------------------------------------------------------------
                if ((next_node / GF_TILE_NODES) != (cur_node / GF_TILE_NODES)) {
                    loc_xshard++;
                }

                // Convergence check against last visitor of next_node
                uint prev_fr = atomic_exchange_explicit(&node_last_fr[next_node], f, memory_order_relaxed);
                if (prev_fr != 0xFFFFFFFFu && prev_fr != f && prev_fr < MF && fr_u32[5u * MF + prev_fr] != 0u) {
                    float cd2 = 0.0f;
                    uint pf_off = prev_fr * GF_DIM;
                    for (uint d = 0u; d < GF_DIM; ++d) {
                        float diff = z_next[d] - fr_z_ctx[pf_off + d];
                        cd2 += diff * diff;
                    }
                    if (cd2 < 0.35f) {
                        loc_conv++;
                        out_rec.flags = act_flags | 8u;
                        if (status == 2u) {
                            status = 0u; // retire converged weak-speculative fork
                        }
                    }
                }

                // Bounded weak-fork spawning
                if (status == 1u && branch_budget > 0u &&
                    (law == LAW_EXPLORE_FORK || uncertainty > 0.65f) &&
                    (is_unmatched || ((next_time & 3u) == 0u))) {
                    uint sp_slot = atomic_fetch_add_explicit(&q_meta->spare_alloc, 1u, memory_order_relaxed);
                    if (sp_slot < MF) {
                        uint new_tid = atomic_fetch_add_explicit(&q_meta->next_traj_id, 1u, memory_order_relaxed);
                        fr_u32[0u * MF + sp_slot] = new_tid;
                        fr_u32[1u * MF + sp_slot] = new_act_id;
                        fr_u32[2u * MF + sp_slot] = next_node;
                        fr_u32[3u * MF + sp_slot] = next_time;
                        fr_u32[4u * MF + sp_slot] = LAW_EXPLORE_FORK;
                        fr_u32[5u * MF + sp_slot] = 2u; // WEAK_SPECULATIVE
                        fr_u32[6u * MF + sp_slot] = 0u;
                        fr_u32[7u * MF + sp_slot] = 0u;
                        fr_f32[0u * MF + sp_slot] = energy * 0.70f;
                        fr_f32[1u * MF + sp_slot] = uncertainty * 1.15f;
                        fr_f32[2u * MF + sp_slot] = 1.25f;
                        fr_f32[3u * MF + sp_slot] = salience;
                        uint sf_off = sp_slot * GF_DIM;
                        for (uint d = 0u; d < GF_DIM; ++d) {
                            float sign = ((d & 1u) == 0u) ? 0.12f : -0.12f;
                            fr_z_ctx[sf_off + d]   = clampf_safe(z_next[d] + sign, -2.0f, 2.0f);
                            fr_h_carry[sf_off + d] = h_carry[d];
                        }
                        uint q_pos = atomic_fetch_add_explicit(&q_meta->q_out_tail[LAW_EXPLORE_FORK], 1u, memory_order_relaxed);
                        if (q_pos < P.q_cap) {
                            q_out[LAW_EXPLORE_FORK * P.q_cap + q_pos] = sp_slot;
                            loc_forks++;
                            branch_budget--;
                        } else {
                            fr_u32[5u * MF + sp_slot] = 0u;
                            loc_defer++;
                        }
                    } else {
                        loc_defer++;
                    }
                }

                prev_parent_act_id = head_act_id;
                head_act_id  = new_act_id;
                cur_node     = next_node;
                logical_time = next_time;
                steps_done++;
                q_steps++;
                loc_trans++;
            }

            // Law transition at quantum boundary (allows dynamic migration across shards)
            uint next_law = ((steps_done & 15u) == 0u) ? (node_law[cur_node] & 3u) : law;

            // Write updated frontier state back to SoA device arrays
            fr_u32[1u * MF + f] = head_act_id;
            fr_u32[2u * MF + f] = cur_node;
            fr_u32[3u * MF + f] = logical_time;
            fr_u32[4u * MF + f] = next_law;
            fr_u32[5u * MF + f] = status;
            fr_u32[6u * MF + f] = branch_budget;
            fr_u32[7u * MF + f] = steps_done;

            fr_f32[0u * MF + f] = energy;
            fr_f32[1u * MF + f] = uncertainty;
            fr_f32[2u * MF + f] = cadence_dt;
            fr_f32[3u * MF + f] = salience;

            for (uint d = 0u; d < GF_DIM; ++d) {
                fr_z_ctx[f_off + d]   = z_ctx[d];
                fr_h_carry[f_off + d] = h_carry[d];
            }

            // Re-enqueue surviving frontier into next-wave sharded queue
            if (status != 0u) {
                uint q_pos = atomic_fetch_add_explicit(&q_meta->q_out_tail[next_law], 1u, memory_order_relaxed);
                if (q_pos < P.q_cap) {
                    q_out[next_law * P.q_cap + q_pos] = f;
                } else {
                    loc_defer++;
                }
            }

            // Flush transitions_completed per quantum for responsive budget check
            if (q_steps > 0u) {
                atomic_fetch_add_explicit(&counters[CNT_TRANSITIONS], q_steps, memory_order_relaxed);
            }
        }
    }

    // Flush remaining per-worker telemetry counters once at exit
    if (loc_acts > 0u)      atomic_fetch_add_explicit(&counters[CNT_ACTIVATIONS], loc_acts, memory_order_relaxed);
    if (loc_geom > 0u)      atomic_fetch_add_explicit(&counters[CNT_GEOM_PRED],   loc_geom, memory_order_relaxed);
    if (loc_soft > 0u)      atomic_fetch_add_explicit(&counters[CNT_SOFT_RES],    loc_soft, memory_order_relaxed);
    if (loc_hist > 0u)      atomic_fetch_add_explicit(&counters[CNT_HIST_ATTN],   loc_hist, memory_order_relaxed);
    if (loc_plast > 0u)     atomic_fetch_add_explicit(&counters[CNT_PLASTICITY],  loc_plast, memory_order_relaxed);
    if (loc_forks > 0u)     atomic_fetch_add_explicit(&counters[CNT_WEAK_FORKS],  loc_forks, memory_order_relaxed);
    if (loc_conv > 0u)      atomic_fetch_add_explicit(&counters[CNT_CONVERGENCE], loc_conv, memory_order_relaxed);
    if (loc_unmatched > 0u) atomic_fetch_add_explicit(&counters[CNT_UNMATCHED],   loc_unmatched, memory_order_relaxed);
    if (loc_struct > 0u)    atomic_fetch_add_explicit(&counters[CNT_STRUCT_CMT],  loc_struct, memory_order_relaxed);
    if (loc_xshard > 0u)    atomic_fetch_add_explicit(&counters[CNT_CROSS_SHARD], loc_xshard, memory_order_relaxed);
    if (loc_defer > 0u)     atomic_fetch_add_explicit(&counters[CNT_DEFERRED],    loc_defer, memory_order_relaxed);
}

// ============================================================================
// Mapping 1: 1 Simdgroup (32 Lanes) per Frontier (cooperative 16D + shuffles)
// ============================================================================
inline float halfwarp_sum16(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

kernel void design_a_step_warp(
    constant KernelParams&    P               [[buffer(0)]],
    device const RegionParams* regions        [[buffer(1)]],
    device half*              node_z_h        [[buffer(2)]],
    device uint*              node_edge_dst   [[buffer(3)]],
    device half*              node_edge_w_h   [[buffer(4)]],
    device half*              node_edge_dz_h  [[buffer(5)]],
    device uint*              node_hist_act   [[buffer(6)]],
    device atomic_uint*       node_hist_cur   [[buffer(7)]],
    device uint*              node_law        [[buffer(8)]],
    device uint*              node_region     [[buffer(9)]],
    device float*             node_elig       [[buffer(10)]],
    device float*             node_fatigue    [[buffer(11)]],
    device atomic_uint*       node_last_fr    [[buffer(12)]],
    device CausalActRecord*   act_log         [[buffer(13)]],
    device uint*              fr_u32          [[buffer(14)]],
    device float*             fr_f32          [[buffer(15)]],
    device float*             fr_z_ctx        [[buffer(16)]],
    device float*             fr_h_carry      [[buffer(17)]],
    device const uint*        q_in            [[buffer(18)]],
    device uint*              q_out           [[buffer(19)]],
    device QueueMeta*         q_meta          [[buffer(20)]],
    device atomic_uint*       counters        [[buffer(21)]],
    uint tid      [[thread_position_in_grid]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const uint warp_id = tid >> 5;
    if (warp_id >= P.num_workers) return;

    const uint MF = P.max_frontiers;
    const uint pref_law = warp_id & 3u;
    const uint d16 = lane & 15u;       // 0..15 in both half-warps
    const uint half_id = lane >> 4;    // 0 (lanes 0..15) or 1 (lanes 16..31)

    uint loc_acts = 0u, loc_geom = 0u, loc_soft = 0u;
    uint loc_hist = 0u, loc_plast = 0u, loc_forks = 0u, loc_conv = 0u;
    uint loc_unmatched = 0u, loc_struct = 0u, loc_xshard = 0u, loc_defer = 0u;

    for (uint shard_try = 0u; shard_try < 4u; ++shard_try) {
        uint shard = (pref_law + shard_try) & 3u;
        uint shard_sz = q_meta->q_in_size[shard];
        if (shard_sz == 0u) continue;

        while (true) {
            uint budget_hit = 0u;
            if (P.free_run_silence == 0u && lane == 0u) {
                uint done = atomic_load_explicit(&counters[CNT_TRANSITIONS], memory_order_relaxed);
                budget_hit = (done >= P.target_transitions) ? 1u : 0u;
            }
            if (simd_broadcast_first(budget_hit) != 0u) break;

            uint slot = 0u;
            if (lane == 0u) {
                slot = atomic_fetch_add_explicit(&q_meta->q_in_head[shard], 1u, memory_order_relaxed);
            }
            slot = simd_broadcast_first(slot);
            if (slot >= shard_sz) break;

            uint f = q_in[shard * P.q_cap + slot];
            if (f >= MF) continue;

            uint status = fr_u32[5u * MF + f];
            if (status == 0u) continue;

            uint  traj_id       = fr_u32[0u * MF + f];
            uint  head_act_id   = fr_u32[1u * MF + f];
            uint  cur_node      = fr_u32[2u * MF + f];
            uint  logical_time  = fr_u32[3u * MF + f];
            uint  law           = fr_u32[4u * MF + f];
            uint  branch_budget = fr_u32[6u * MF + f];
            uint  steps_done    = fr_u32[7u * MF + f];

            float energy      = fr_f32[0u * MF + f];
            float uncertainty = fr_f32[1u * MF + f];
            float cadence_dt  = fr_f32[2u * MF + f];
            float salience    = fr_f32[3u * MF + f];

            // Each lane holds component d16 = lane & 15 of z_ctx and h_carry
            uint f_off = f * GF_DIM;
            float z_ctx_d   = fr_z_ctx[f_off + d16];
            float h_carry_d = fr_h_carry[f_off + d16];

            uint prev_parent_act_id = head_act_id;
            uint q_steps = 0u;

            for (uint q = 0u; q < P.steps_per_quantum; ++q) {
                if (status == 0u) break;

                uint reg = node_region[cur_node] & 7u;
                RegionParams rp = regions[reg];

                // ------------------------------------------------------------
                // 1. Cooperative 16D contextual geometry prediction
                // ------------------------------------------------------------
                float alpha_z, beta_h, gamma_dz, delta_node;
                get_law_coeffs(law, rp.mod_vec[0], rp.mod_vec[1], rp.mod_vec[2], rp.mod_vec[5],
                               alpha_z, beta_h, gamma_dz, delta_node);

                uint e0 = (logical_time + law) & 7u;
                float e0_w = float(node_edge_w_h[cur_node * GF_K_EDGES + e0]);
                float cur_z_d = float(node_z_h[cur_node * GF_DIM + d16]);
                float dz_d    = float(node_edge_dz_h[(cur_node * GF_K_EDGES + e0) * GF_DIM + d16]) * e0_w;
                float raw = alpha_z * z_ctx_d + beta_h * h_carry_d
                          + gamma_dz * dz_d + delta_node * cur_z_d;
                float zn_raw = (law == LAW_EXPLORE_FORK)
                               ? tanh(raw + 0.14f * sin(raw * 2.0f + float(d16)))
                               : tanh(raw);
                float norm2 = halfwarp_sum16(zn_raw * zn_raw);
                float z_next_d = zn_raw * rsqrt(norm2 + 1e-6f);
                if (lane == 0u) loc_geom++;

                // ------------------------------------------------------------
                // 2. Cooperative 8-edge + 2-probe scoring (2 candidates/step!)
                //    Half-warp 0 scores cand 2*k; half-warp 1 scores cand 2*k+1
                // ------------------------------------------------------------
                uint  best_node = node_edge_dst[cur_node * GF_K_EDGES];
                float best_dist2 = 1e9f;
                float best_score = -1e9f;
                float second_score = -1e9f;
                uint  worst_edge = 0u;
                float worst_w = 1e9f;

                uint tile = (cur_node < P.num_nodes) ? (cur_node / GF_TILE_NODES) : 0u;
                uint tile_base = tile * GF_TILE_NODES;
                uint tile_len = min(GF_TILE_NODES, P.num_nodes - tile_base);

                for (uint pair = 0u; pair < 5u; ++pair) {
                    uint c_idx = pair * 2u + half_id;
                    uint cand_node;
                    float ew = 0.0f;
                    bool is_edge = (c_idx < GF_K_EDGES);
                    if (is_edge) {
                        cand_node = node_edge_dst[cur_node * GF_K_EDGES + c_idx];
                        ew = float(node_edge_w_h[cur_node * GF_K_EDGES + c_idx]);
                    } else {
                        uint p = c_idx - GF_K_EDGES;
                        cand_node = tile_base + ((cur_node * 131u + logical_time * 17u + p * 73u) % tile_len);
                    }
                    float diff = z_next_d - float(node_z_h[cand_node * GF_DIM + d16]);
                    float d2 = halfwarp_sum16(diff * diff);
                    float sc = is_edge
                               ? (-d2 + 0.15f * ew - 0.10f * node_fatigue[cand_node])
                               : (-d2 - 0.05f - 0.10f * node_fatigue[cand_node]);

                    // Exchange half-warp 0 and half-warp 1 results via shuffle_xor(16)
                    float other_sc = simd_shuffle_xor(sc, 16);
                    float other_d2 = simd_shuffle_xor(d2, 16);
                    uint  other_nd = simd_shuffle_xor(cand_node, 16);
                    float other_ew = simd_shuffle_xor(ew, 16);

                    float sc0 = (half_id == 0u) ? sc : other_sc;
                    float d20 = (half_id == 0u) ? d2 : other_d2;
                    uint  nd0 = (half_id == 0u) ? cand_node : other_nd;
                    float ew0 = (half_id == 0u) ? ew : other_ew;

                    float sc1 = (half_id == 0u) ? other_sc : sc;
                    float d21 = (half_id == 0u) ? other_d2 : d2;
                    uint  nd1 = (half_id == 0u) ? other_nd : cand_node;
                    float ew1 = (half_id == 0u) ? other_ew : ew;

                    uint e_even = pair * 2u;
                    uint e_odd  = pair * 2u + 1u;
                    if (e_even < GF_K_EDGES && ew0 < worst_w) { worst_w = ew0; worst_edge = e_even; }
                    if (e_odd  < GF_K_EDGES && ew1 < worst_w) { worst_w = ew1; worst_edge = e_odd; }

                    if (sc0 > best_score) { second_score = best_score; best_score = sc0; best_dist2 = d20; best_node = nd0; }
                    else if (sc0 > second_score) { second_score = sc0; }

                    if (sc1 > best_score) { second_score = best_score; best_score = sc1; best_dist2 = d21; best_node = nd1; }
                    else if (sc1 > second_score) { second_score = sc1; }
                }
                if (lane == 0u) loc_soft++;

                uint next_node = best_node;
                uint act_flags = (status == 2u) ? 4u : 0u;
                bool is_unmatched = (best_dist2 > rp.unmatched_thresh_sq);

                if (is_unmatched) {
                    if (lane == 0u) loc_unmatched++;
                    act_flags |= 2u;
                    if ((rp.freeze_mask & 1u) == 0u) {
                        uint sp = 0u;
                        if (lane == 0u) {
                            sp = atomic_fetch_add_explicit(&q_meta->sprout_counter, 1u, memory_order_relaxed);
                        }
                        sp = simd_broadcast_first(sp);
                        if (sp < P.sprout_cap) {
                            uint new_node = P.num_nodes + sp;
                            if (half_id == 0u) {
                                node_z_h[new_node * GF_DIM + d16] = half(z_next_d);
                                node_edge_dz_h[(cur_node * GF_K_EDGES + worst_edge) * GF_DIM + d16] = half(z_next_d - cur_z_d);
                            }
                            for (uint e = 0u; e < GF_K_EDGES; ++e) {
                                uint c_dst = (e == 0u) ? cur_node : node_edge_dst[cur_node * GF_K_EDGES + e];
                                if (half_id == 0u) {
                                    node_edge_dz_h[(new_node * GF_K_EDGES + e) * GF_DIM + d16] =
                                        half(float(node_z_h[c_dst * GF_DIM + d16]) - z_next_d);
                                }
                                if (lane == 0u) {
                                    node_edge_dst[new_node * GF_K_EDGES + e] = c_dst;
                                    node_edge_w_h[new_node * GF_K_EDGES + e] = half(0.55f);
                                }
                            }
                            if (lane < GF_HIST_SLOTS) {
                                node_hist_act[new_node * GF_HIST_SLOTS + lane] = node_hist_act[cur_node * GF_HIST_SLOTS + lane];
                            }
                            if (lane == 0u) {
                                node_law[new_node] = law;
                                node_region[new_node] = reg;
                                node_elig[new_node] = 0.50f;
                                node_fatigue[new_node] = 0.0f;
                                node_edge_dst[cur_node * GF_K_EDGES + worst_edge] = new_node;
                                node_edge_w_h[cur_node * GF_K_EDGES + worst_edge] = half(0.65f);
                                loc_struct++;
                            }
                            next_node = new_node;
                        } else {
                            if (half_id == 0u) {
                                node_edge_dz_h[(cur_node * GF_K_EDGES + worst_edge) * GF_DIM + d16] = half(z_next_d - cur_z_d);
                            }
                            if (lane == 0u) {
                                node_edge_dst[cur_node * GF_K_EDGES + worst_edge] = best_node;
                                node_edge_w_h[cur_node * GF_K_EDGES + worst_edge] = half(0.60f);
                                loc_struct++;
                            }
                        }
                    }
                }

                // ------------------------------------------------------------
                // 3. Cooperative 4-exact + 2-neighbor historical attention
                //    3 pairs of 2 records (half-warp 0 and half-warp 1)
                // ------------------------------------------------------------
                float y_same[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float y_cross[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float w_same = 0.0f, w_cross = 0.0f;
                float z_hist_d = 0.0f;
                float w_tot = 0.0f;

                float attn_temp = (law == LAW_HIST_ASSOC) ? 2.5f : 1.5f;
                uint nbr0 = node_edge_dst[next_node * GF_K_EDGES + 0u];
                uint nbr1 = node_edge_dst[next_node * GF_K_EDGES + 1u];

                for (uint pair = 0u; pair < 3u; ++pair) {
                    uint k = pair * 2u + half_id;
                    uint h_slot_idx;
                    if (k < 4u) {
                        h_slot_idx = node_hist_act[next_node * GF_HIST_SLOTS + k];
                    } else if (k == 4u) {
                        h_slot_idx = node_hist_act[nbr0 * GF_HIST_SLOTS + (logical_time & 3u)];
                    } else {
                        h_slot_idx = node_hist_act[nbr1 * GF_HIST_SLOTS + ((logical_time + 1u) & 3u)];
                    }
                    device const CausalActRecord& rec = act_log[h_slot_idx & P.act_log_mask];
                    float rz_d = rec.z_act[d16];
                    float dot_v = halfwarp_sum16(z_next_d * rz_d);

                    bool is_cross = (rec.traj_id != traj_id);
                    bool shared_anc = (rec.parent_act_id == head_act_id) ||
                                      (rec.act_id == head_act_id) ||
                                      (rec.parent_act_id > 0u && rec.parent_act_id == prev_parent_act_id);
                    float factor = (is_cross ? 1.15f : 0.90f) * (shared_anc ? 1.25f : 1.0f);
                    float w = exp(clampf_safe(dot_v * attn_temp, -6.0f, 6.0f)) *
                              clampf_safe(rec.credit_weight, 0.05f, 2.0f) * factor;
                    uint cross_flag = (is_cross && !shared_anc) ? 1u : 0u;

                    // Combine half-warp 0 and half-warp 1 contributions
                    float other_w  = simd_shuffle_xor(w, 16);
                    float other_rz = simd_shuffle_xor(rz_d, 16);
                    uint  other_cf = simd_shuffle_xor(cross_flag, 16);

                    z_hist_d += w * rz_d + other_w * other_rz;
                    w_tot    += w + other_w;

                    if (cross_flag != 0u) w_cross += w; else w_same += w;
                    if (other_cf != 0u)   w_cross += other_w; else w_same += other_w;

                    for (uint o = 0u; o < GF_D_OUT; ++o) {
                        float ry = rec.y_pred[o];
                        float other_ry = simd_shuffle_xor(ry, 16);
                        if (cross_flag != 0u) y_cross[o] += w * ry; else y_same[o] += w * ry;
                        if (other_cf != 0u)   y_cross[o] += other_w * other_ry; else y_same[o] += other_w * other_ry;
                    }
                }
                z_hist_d /= (w_tot + 1e-6f);

                float y_pred[4];
                float denom_y = w_same + 0.55f * w_cross + 1e-6f;
                for (uint o = 0u; o < GF_D_OUT; ++o) {
                    y_pred[o] = tanh((y_same[o] + 0.55f * y_cross[o]) / denom_y);
                }
                if (lane == 0u) loc_hist++;

                // ------------------------------------------------------------
                // 4. Cooperative append-only causal activation publication
                // ------------------------------------------------------------
                uint raw_idx = 0u;
                if (lane == 0u) {
                    raw_idx = atomic_fetch_add_explicit(&q_meta->act_counter, 1u, memory_order_relaxed);
                }
                raw_idx = simd_broadcast_first(raw_idx);
                uint new_act_id = raw_idx + 1u;
                uint log_slot = raw_idx & P.act_log_mask;
                uint next_time = logical_time + 1u;

                device CausalActRecord& out_rec = act_log[log_slot];
                if (half_id == 0u) {
                    out_rec.z_act[d16] = z_next_d;
                }
                if (lane < GF_D_OUT) {
                    out_rec.y_pred[lane] = y_pred[lane];
                }
                if (lane < GF_D_MOD) {
                    out_rec.m_snap[lane] = rp.mod_vec[lane];
                }
                if (lane == 0u) {
                    out_rec.act_id        = new_act_id;
                    out_rec.parent_act_id = head_act_id;
                    out_rec.orig_node_id  = next_node;
                    out_rec.traj_id       = traj_id;
                    out_rec.logical_time  = next_time;
                    out_rec.flags         = act_flags;
                    out_rec.credit_weight = clampf_safe(energy * salience, 0.05f, 2.0f);
                    out_rec.energy_snap   = energy;
                    out_rec._pad[0]       = 0u;
                    out_rec._pad[1]       = 0u;

                    uint h_pos = atomic_fetch_add_explicit(&node_hist_cur[next_node], 1u, memory_order_relaxed) & (GF_HIST_SLOTS - 1u);
                    node_hist_act[next_node * GF_HIST_SLOTS + h_pos] = log_slot;
                    loc_acts++;
                }

                // ------------------------------------------------------------
                // 5. Cooperative local modulation & plasticity update
                // ------------------------------------------------------------
                float margin = max(0.0f, best_score - second_score);
                float bimodal_u = (w_same > 0.0f && w_cross > 0.0f)
                                  ? (2.0f * min(w_same, w_cross) / (w_same + w_cross + 1e-6f))
                                  : 0.0f;
                float step_uncert = clampf_safe(0.5f * best_dist2 + 0.35f * bimodal_u - 0.15f * margin, 0.02f, 1.5f);

                if ((rp.freeze_mask & 2u) == 0u) {
                    float lr = rp.plasticity_lr * rp.mod_vec[3] * (law == LAW_CONSOLIDATE ? 1.8f : 1.0f);
                    if (half_id == 0u) {
                        float cur_nz = float(node_z_h[next_node * GF_DIM + d16]);
                        float upd = clampf_safe((1.0f - lr) * cur_nz + lr * z_next_d, -2.0f, 2.0f);
                        node_z_h[next_node * GF_DIM + d16] = half(upd);
                    }
                    if (lane == 0u) {
                        float elig = node_elig[next_node];
                        node_elig[next_node] = clampf_safe(0.92f * elig + 0.08f * salience, 0.01f, 2.0f);
                        node_fatigue[cur_node] = clampf_safe(node_fatigue[cur_node] + 0.02f, 0.0f, 0.90f);
                        node_fatigue[next_node] = clampf_safe(node_fatigue[next_node] * 0.97f, 0.0f, 0.90f);
                    }
                }
                if (lane == 0u) loc_plast++;

                h_carry_d = clampf_safe(0.70f * h_carry_d + 0.20f * z_next_d + 0.10f * z_hist_d, -2.0f, 2.0f);
                z_ctx_d   = z_next_d;
                energy      = clampf_safe(0.96f * energy + 0.04f * (0.78f + 0.22f * salience - 0.12f * rp.mod_vec[1]), 0.10f, 1.50f);
                uncertainty = clampf_safe(0.60f * uncertainty + 0.40f * step_uncert, 0.01f, 1.50f);
                salience    = clampf_safe(0.85f * salience + 0.15f * (0.5f + 0.5f * rp.mod_vec[5] * uncertainty), 0.10f, 1.50f);

                // ------------------------------------------------------------
                // 6. Next frontier, cross-shard, convergence, weak-fork
                // ------------------------------------------------------------
                if (lane == 0u && (next_node / GF_TILE_NODES) != (cur_node / GF_TILE_NODES)) {
                    loc_xshard++;
                }

                uint prev_fr = 0xFFFFFFFFu;
                if (lane == 0u) {
                    prev_fr = atomic_exchange_explicit(&node_last_fr[next_node], f, memory_order_relaxed);
                }
                prev_fr = simd_broadcast_first(prev_fr);
                if (prev_fr != 0xFFFFFFFFu && prev_fr != f && prev_fr < MF && fr_u32[5u * MF + prev_fr] != 0u) {
                    float diff = z_next_d - fr_z_ctx[prev_fr * GF_DIM + d16];
                    float cd2 = halfwarp_sum16(diff * diff);
                    if (cd2 < 0.35f) {
                        if (lane == 0u) {
                            loc_conv++;
                            out_rec.flags = act_flags | 8u;
                        }
                        if (status == 2u) {
                            status = 0u;
                        }
                    }
                }

                if (status == 1u && branch_budget > 0u &&
                    (law == LAW_EXPLORE_FORK || uncertainty > 0.65f) &&
                    (is_unmatched || ((next_time & 3u) == 0u))) {
                    uint sp_slot = MF;
                    if (lane == 0u) {
                        sp_slot = atomic_fetch_add_explicit(&q_meta->spare_alloc, 1u, memory_order_relaxed);
                    }
                    sp_slot = simd_broadcast_first(sp_slot);
                    if (sp_slot < MF) {
                        if (half_id == 0u) {
                            float sign = ((d16 & 1u) == 0u) ? 0.12f : -0.12f;
                            fr_z_ctx[sp_slot * GF_DIM + d16]   = clampf_safe(z_next_d + sign, -2.0f, 2.0f);
                            fr_h_carry[sp_slot * GF_DIM + d16] = h_carry_d;
                        }
                        uint ok_enq = 0u;
                        if (lane == 0u) {
                            uint new_tid = atomic_fetch_add_explicit(&q_meta->next_traj_id, 1u, memory_order_relaxed);
                            fr_u32[0u * MF + sp_slot] = new_tid;
                            fr_u32[1u * MF + sp_slot] = new_act_id;
                            fr_u32[2u * MF + sp_slot] = next_node;
                            fr_u32[3u * MF + sp_slot] = next_time;
                            fr_u32[4u * MF + sp_slot] = LAW_EXPLORE_FORK;
                            fr_u32[5u * MF + sp_slot] = 2u;
                            fr_u32[6u * MF + sp_slot] = 0u;
                            fr_u32[7u * MF + sp_slot] = 0u;
                            fr_f32[0u * MF + sp_slot] = energy * 0.70f;
                            fr_f32[1u * MF + sp_slot] = uncertainty * 1.15f;
                            fr_f32[2u * MF + sp_slot] = 1.25f;
                            fr_f32[3u * MF + sp_slot] = salience;
                            uint q_pos = atomic_fetch_add_explicit(&q_meta->q_out_tail[LAW_EXPLORE_FORK], 1u, memory_order_relaxed);
                            if (q_pos < P.q_cap) {
                                q_out[LAW_EXPLORE_FORK * P.q_cap + q_pos] = sp_slot;
                                loc_forks++;
                                ok_enq = 1u;
                            } else {
                                fr_u32[5u * MF + sp_slot] = 0u;
                                loc_defer++;
                            }
                        }
                        if (simd_broadcast_first(ok_enq) != 0u) {
                            branch_budget--;
                        }
                    } else {
                        if (lane == 0u) loc_defer++;
                    }
                }

                prev_parent_act_id = head_act_id;
                head_act_id  = new_act_id;
                cur_node     = next_node;
                logical_time = next_time;
                steps_done++;
                q_steps++;
            }

            uint next_law = ((steps_done & 15u) == 0u) ? (node_law[cur_node] & 3u) : law;
            if (half_id == 0u) {
                fr_z_ctx[f_off + d16]   = z_ctx_d;
                fr_h_carry[f_off + d16] = h_carry_d;
            }
            if (lane == 0u) {
                fr_u32[1u * MF + f] = head_act_id;
                fr_u32[2u * MF + f] = cur_node;
                fr_u32[3u * MF + f] = logical_time;
                fr_u32[4u * MF + f] = next_law;
                fr_u32[5u * MF + f] = status;
                fr_u32[6u * MF + f] = branch_budget;
                fr_u32[7u * MF + f] = steps_done;

                fr_f32[0u * MF + f] = energy;
                fr_f32[1u * MF + f] = uncertainty;
                fr_f32[2u * MF + f] = cadence_dt;
                fr_f32[3u * MF + f] = salience;

                if (status != 0u) {
                    uint q_pos = atomic_fetch_add_explicit(&q_meta->q_out_tail[next_law], 1u, memory_order_relaxed);
                    if (q_pos < P.q_cap) {
                        q_out[next_law * P.q_cap + q_pos] = f;
                    } else {
                        loc_defer++;
                    }
                }
                if (q_steps > 0u) {
                    atomic_fetch_add_explicit(&counters[CNT_TRANSITIONS], q_steps, memory_order_relaxed);
                }
            }
        }
    }

    if (lane == 0u) {
        if (loc_acts > 0u)      atomic_fetch_add_explicit(&counters[CNT_ACTIVATIONS], loc_acts, memory_order_relaxed);
        if (loc_geom > 0u)      atomic_fetch_add_explicit(&counters[CNT_GEOM_PRED],   loc_geom, memory_order_relaxed);
        if (loc_soft > 0u)      atomic_fetch_add_explicit(&counters[CNT_SOFT_RES],    loc_soft, memory_order_relaxed);
        if (loc_hist > 0u)      atomic_fetch_add_explicit(&counters[CNT_HIST_ATTN],   loc_hist, memory_order_relaxed);
        if (loc_plast > 0u)     atomic_fetch_add_explicit(&counters[CNT_PLASTICITY],  loc_plast, memory_order_relaxed);
        if (loc_forks > 0u)     atomic_fetch_add_explicit(&counters[CNT_WEAK_FORKS],  loc_forks, memory_order_relaxed);
        if (loc_conv > 0u)      atomic_fetch_add_explicit(&counters[CNT_CONVERGENCE], loc_conv, memory_order_relaxed);
        if (loc_unmatched > 0u) atomic_fetch_add_explicit(&counters[CNT_UNMATCHED],   loc_unmatched, memory_order_relaxed);
        if (loc_struct > 0u)    atomic_fetch_add_explicit(&counters[CNT_STRUCT_CMT],  loc_struct, memory_order_relaxed);
        if (loc_xshard > 0u)    atomic_fetch_add_explicit(&counters[CNT_CROSS_SHARD], loc_xshard, memory_order_relaxed);
        if (loc_defer > 0u)     atomic_fetch_add_explicit(&counters[CNT_DEFERRED],    loc_defer, memory_order_relaxed);
    }
}

// ============================================================================
// Queue Swap Kernel (1 thread, runs between batched waves on GPU)
// ============================================================================
kernel void design_a_swap_queues(
    constant KernelParams& P        [[buffer(0)]],
    device QueueMeta*      q_meta   [[buffer(1)]],
    device atomic_uint*    counters [[buffer(2)]]
) {
    uint total_out = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        uint sz = atomic_load_explicit(&q_meta->q_out_tail[s], memory_order_relaxed);
        if (sz > P.q_cap) sz = P.q_cap;
        q_meta->q_in_size[s] = sz;
        atomic_store_explicit(&q_meta->q_in_head[s], 0u, memory_order_relaxed);
        atomic_store_explicit(&q_meta->q_out_tail[s], 0u, memory_order_relaxed);
        total_out += sz;
    }
    if (total_out > 0u) {
        q_meta->physical_waves += 1u;
    }
}
)MSL";

// ============================================================================
// CLI Parser
// ============================================================================
static void parse_cli(int argc, char** argv, FixtureConfig& cfg, int& device_id) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_u32 = [&]() -> uint32_t {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", arg.c_str()); std::exit(1); }
            return static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        };
        auto next_int = [&]() -> int {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", arg.c_str()); std::exit(1); }
            return std::atoi(argv[++i]);
        };
        if (arg == "--nodes")            cfg.num_nodes = next_u32();
        else if (arg == "--frontiers")   cfg.num_frontiers = next_u32();
        else if (arg == "--transitions") cfg.target_transitions = next_u32();
        else if (arg == "--quantum")     cfg.steps_per_quantum = next_u32();
        else if (arg == "--mapping")     cfg.mapping_mode = next_int();
        else if (arg == "--device")      device_id = next_int();
        else if (arg == "--seed")        cfg.seed = next_u32();
        else if (arg == "--free-run-ms") {
            uint32_t ms = next_u32();
            if (ms > 0u) {
                cfg.free_run_silence = true;
                cfg.free_run_ms = ms;
            }
        } else {
            std::fprintf(stderr, "Unknown flag: %s\n", arg.c_str());
            std::exit(1);
        }
    }
    if (cfg.steps_per_quantum == 0u) cfg.steps_per_quantum = 1u;
    if (cfg.mapping_mode != 0 && cfg.mapping_mode != 1) {
        std::fprintf(stderr, "Invalid --mapping %d (must be 0 or 1)\n", cfg.mapping_mode);
        std::exit(1);
    }
}

static uint32_t next_pow2(uint32_t v) {
    uint32_t p = 1u;
    while (p < v && p < (1u << 30)) p <<= 1;
    return p;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        FixtureConfig cfg;
        int device_id = 0;
        parse_cli(argc, argv, cfg, device_id);

        // Select Metal device
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        id<MTLDevice> device = nil;
        if (devices.count > 0) {
            NSUInteger idx = (device_id >= 0 && static_cast<NSUInteger>(device_id) < devices.count)
                             ? static_cast<NSUInteger>(device_id) : 0;
            device = devices[idx];
        } else {
            device = MTLCreateSystemDefaultDevice();
        }
        if (!device) {
            std::fprintf(stderr, "ERROR: No Metal device found.\n");
            return 1;
        }

        // Compile embedded MSL 3.0 shader
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }

        NSString* src = [NSString stringWithUTF8String:kDesignAMSL];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "ERROR: MSL compile failed:\n%s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return 1;
        }

        id<MTLFunction> fnLane = [lib newFunctionWithName:@"design_a_step_lane"];
        id<MTLFunction> fnWarp = [lib newFunctionWithName:@"design_a_step_warp"];
        id<MTLFunction> fnSwap = [lib newFunctionWithName:@"design_a_swap_queues"];
        if (!fnLane || !fnWarp || !fnSwap) {
            std::fprintf(stderr, "ERROR: Failed to locate MSL kernel functions.\n");
            return 1;
        }

        id<MTLComputePipelineState> psoStep = [device newComputePipelineStateWithFunction:(cfg.mapping_mode == 0 ? fnLane : fnWarp) error:&err];
        id<MTLComputePipelineState> psoSwap = [device newComputePipelineStateWithFunction:fnSwap error:&err];
        if (!psoStep || !psoSwap) {
            std::fprintf(stderr, "ERROR: Pipeline creation failed: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return 1;
        }

        id<MTLCommandQueue> cmdQueue = [device newCommandQueue];

        // Build identical common fixture
        uint32_t min_act_log = next_pow2(std::max(cfg.max_act_log, cfg.num_nodes * GF_HIST_SLOTS * 2u));
        cfg.max_act_log = min_act_log;
        CommonFixture fx = build_common_fixture(cfg);

        const uint32_t N = cfg.num_nodes;
        const uint32_t F = cfg.num_frontiers;
        const uint32_t sprout_cap = std::min(std::max(N / 8u, 256u), 4096u);
        const uint32_t total_nodes = N + sprout_cap;
        const uint32_t max_frontiers = F * 2u;
        const uint32_t q_cap = next_pow2(max_frontiers * 2u);

        // Allocate shared unified-memory Metal buffers
        auto make_buf = [&](size_t bytes) -> id<MTLBuffer> {
            return [device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
        };

        size_t sz_regions      = GF_NUM_REGIONS * sizeof(RegionParams);
        size_t sz_node_z_h     = size_t(total_nodes) * GF_DIM * sizeof(uint16_t);
        size_t sz_node_dst     = size_t(total_nodes) * GF_K_EDGES * sizeof(uint32_t);
        size_t sz_node_w_h     = size_t(total_nodes) * GF_K_EDGES * sizeof(uint16_t);
        size_t sz_node_dz_h    = size_t(total_nodes) * GF_K_EDGES * GF_DIM * sizeof(uint16_t);
        size_t sz_node_hist    = size_t(total_nodes) * GF_HIST_SLOTS * sizeof(uint32_t);
        size_t sz_node_hcur    = size_t(total_nodes) * sizeof(uint32_t);
        size_t sz_node_law     = size_t(total_nodes) * sizeof(uint32_t);
        size_t sz_node_reg     = size_t(total_nodes) * sizeof(uint32_t);
        size_t sz_node_elig    = size_t(total_nodes) * sizeof(float);
        size_t sz_node_fat     = size_t(total_nodes) * sizeof(float);
        size_t sz_node_last    = size_t(total_nodes) * sizeof(uint32_t);
        size_t sz_act_log      = size_t(cfg.max_act_log) * sizeof(CausalActRecord);
        size_t sz_fr_u32       = size_t(8u) * max_frontiers * sizeof(uint32_t);
        size_t sz_fr_f32       = size_t(4u) * max_frontiers * sizeof(float);
        size_t sz_fr_z         = size_t(max_frontiers) * GF_DIM * sizeof(float);
        size_t sz_fr_h         = size_t(max_frontiers) * GF_DIM * sizeof(float);
        size_t sz_queue        = size_t(4u) * q_cap * sizeof(uint32_t);
        size_t sz_qmeta        = sizeof(QueueMeta);
        size_t sz_counters     = CNT_TOTAL * sizeof(uint32_t);

        id<MTLBuffer> b_regions    = make_buf(sz_regions);
        id<MTLBuffer> b_node_z_h   = make_buf(sz_node_z_h);
        id<MTLBuffer> b_node_dst   = make_buf(sz_node_dst);
        id<MTLBuffer> b_node_w_h   = make_buf(sz_node_w_h);
        id<MTLBuffer> b_node_dz_h  = make_buf(sz_node_dz_h);
        id<MTLBuffer> b_node_hist  = make_buf(sz_node_hist);
        id<MTLBuffer> b_node_hcur  = make_buf(sz_node_hcur);
        id<MTLBuffer> b_node_law   = make_buf(sz_node_law);
        id<MTLBuffer> b_node_reg   = make_buf(sz_node_reg);
        id<MTLBuffer> b_node_elig  = make_buf(sz_node_elig);
        id<MTLBuffer> b_node_fat   = make_buf(sz_node_fat);
        id<MTLBuffer> b_node_last  = make_buf(sz_node_last);
        id<MTLBuffer> b_act_log    = make_buf(sz_act_log);
        id<MTLBuffer> b_fr_u32     = make_buf(sz_fr_u32);
        id<MTLBuffer> b_fr_f32     = make_buf(sz_fr_f32);
        id<MTLBuffer> b_fr_z       = make_buf(sz_fr_z);
        id<MTLBuffer> b_fr_h       = make_buf(sz_fr_h);
        id<MTLBuffer> b_qA         = make_buf(sz_queue);
        id<MTLBuffer> b_qB         = make_buf(sz_queue);
        id<MTLBuffer> b_qmeta      = make_buf(sz_qmeta);
        id<MTLBuffer> b_counters   = make_buf(sz_counters);

        // Populate initial device state (FP16 geometry + SoA frontiers)
        std::memcpy(b_regions.contents, fx.regions.data(), sz_regions);

        auto* p_nz = static_cast<uint16_t*>(b_node_z_h.contents);
        std::memset(p_nz, 0, sz_node_z_h);
        for (size_t i = 0; i < fx.node_z.size(); ++i) p_nz[i] = float_to_half_bits(fx.node_z[i]);

        std::memset(b_node_dst.contents, 0, sz_node_dst);
        std::memcpy(b_node_dst.contents, fx.node_edge_dst.data(), fx.node_edge_dst.size() * sizeof(uint32_t));

        auto* p_nw = static_cast<uint16_t*>(b_node_w_h.contents);
        std::memset(p_nw, 0, sz_node_w_h);
        for (size_t i = 0; i < fx.node_edge_w.size(); ++i) p_nw[i] = float_to_half_bits(fx.node_edge_w[i]);

        auto* p_ndz = static_cast<uint16_t*>(b_node_dz_h.contents);
        std::memset(p_ndz, 0, sz_node_dz_h);
        for (size_t i = 0; i < fx.node_edge_dz.size(); ++i) p_ndz[i] = float_to_half_bits(fx.node_edge_dz[i]);

        std::memset(b_node_hist.contents, 0, sz_node_hist);
        std::memcpy(b_node_hist.contents, fx.node_hist_act.data(), fx.node_hist_act.size() * sizeof(uint32_t));
        std::memset(b_node_hcur.contents, 0, sz_node_hcur);

        std::memset(b_node_law.contents, 0, sz_node_law);
        std::memcpy(b_node_law.contents, fx.node_law.data(), N * sizeof(uint32_t));
        std::memset(b_node_reg.contents, 0, sz_node_reg);
        std::memcpy(b_node_reg.contents, fx.node_region.data(), N * sizeof(uint32_t));
        std::memset(b_node_elig.contents, 0, sz_node_elig);
        std::memcpy(b_node_elig.contents, fx.node_elig.data(), N * sizeof(float));
        std::memset(b_node_fat.contents, 0, sz_node_fat);
        std::memcpy(b_node_fat.contents, fx.node_fatigue.data(), N * sizeof(float));
        std::memset(b_node_last.contents, 0xFF, sz_node_last);

        std::memset(b_act_log.contents, 0, sz_act_log);
        std::memcpy(b_act_log.contents, fx.init_acts.data(), fx.init_acts.size() * sizeof(CausalActRecord));

        auto* p_fru = static_cast<uint32_t*>(b_fr_u32.contents);
        auto* p_frf = static_cast<float*>(b_fr_f32.contents);
        auto* p_frz = static_cast<float*>(b_fr_z.contents);
        auto* p_frh = static_cast<float*>(b_fr_h.contents);
        std::memset(p_fru, 0, sz_fr_u32);
        std::memset(p_frf, 0, sz_fr_f32);
        std::memset(p_frz, 0, sz_fr_z);
        std::memset(p_frh, 0, sz_fr_h);

        auto* p_qA = static_cast<uint32_t*>(b_qA.contents);
        auto* p_qm = static_cast<QueueMeta*>(b_qmeta.contents);
        std::memset(p_qm, 0, sizeof(QueueMeta));

        for (uint32_t f = 0; f < F; ++f) {
            const auto& fr = fx.init_frontiers[f];
            p_fru[0u * max_frontiers + f] = fr.traj_id;
            p_fru[1u * max_frontiers + f] = fr.head_act_id;
            p_fru[2u * max_frontiers + f] = fr.cur_node_id;
            p_fru[3u * max_frontiers + f] = fr.logical_time;
            p_fru[4u * max_frontiers + f] = fr.law_class;
            p_fru[5u * max_frontiers + f] = fr.status;
            p_fru[6u * max_frontiers + f] = fr.branch_budget;
            p_fru[7u * max_frontiers + f] = fr.steps_done;

            p_frf[0u * max_frontiers + f] = fr.energy;
            p_frf[1u * max_frontiers + f] = fr.uncertainty;
            p_frf[2u * max_frontiers + f] = fr.cadence_dt;
            p_frf[3u * max_frontiers + f] = fr.salience;

            for (uint32_t d = 0; d < GF_DIM; ++d) {
                p_frz[f * GF_DIM + d] = fr.z_ctx[d];
                p_frh[f * GF_DIM + d] = fr.h_carry[d];
            }

            uint32_t shard = fr.law_class & 3u;
            uint32_t pos = p_qm->q_in_size[shard]++;
            p_qA[shard * q_cap + pos] = f;
        }

        p_qm->act_counter    = fx.init_act_count;
        p_qm->sprout_counter = 0u;
        p_qm->spare_alloc    = F;
        p_qm->next_traj_id   = F + 1u;
        p_qm->physical_waves = 0u;

        std::memset(b_counters.contents, 0, sz_counters);

        uint64_t h2d_bytes = sz_regions + sz_node_z_h + sz_node_dst + sz_node_w_h + sz_node_dz_h
                           + sz_node_hist + sz_node_law + sz_node_reg + sz_node_elig + sz_node_fat
                           + fx.init_acts.size() * sizeof(CausalActRecord)
                           + F * (8 * sizeof(uint32_t) + 4 * sizeof(float) + 2 * GF_DIM * sizeof(float))
                           + F * sizeof(uint32_t) + sz_qmeta;

        // Configure worker grid
        // Mapping 0: 1 lane per frontier (up to max_frontiers threads, rounded to 128)
        // Mapping 1: 1 simdgroup (32 lanes) per frontier (up to max_frontiers warps)
        const uint32_t tg_size = 128u; // 4 simdgroups per threadgroup
        uint32_t num_workers = 0u;
        uint32_t total_threads = 0u;
        if (cfg.mapping_mode == 0) {
            num_workers = std::min(max_frontiers, 16384u);
            num_workers = ((num_workers + 127u) / 128u) * 128u;
            total_threads = num_workers;
        } else {
            // Bounded persistent warps (each warp = 32 lanes)
            num_workers = std::min(max_frontiers, 1024u);
            total_threads = num_workers * 32u;
            total_threads = ((total_threads + tg_size - 1u) / tg_size) * tg_size;
        }

        KernelParams kp{};
        kp.num_nodes          = N;
        kp.total_nodes        = total_nodes;
        kp.sprout_cap         = sprout_cap;
        kp.max_frontiers      = max_frontiers;
        kp.q_cap              = q_cap;
        kp.act_log_mask       = cfg.max_act_log - 1u;
        kp.steps_per_quantum  = cfg.steps_per_quantum;
        kp.target_transitions = cfg.target_transitions;
        kp.free_run_silence   = cfg.free_run_silence ? 1u : 0u;
        kp.num_workers        = num_workers;

        // Accumulate 64-bit host totals across batches (prevents 32-bit overflow on long free-runs)
        uint64_t totals[CNT_TOTAL] = {0};
        uint64_t kernel_launches = 0;
        uint64_t host_syncs = 0;
        double   host_wait_ms = 0.0;
        bool     q_flip = false;

        uint32_t waves_per_batch = cfg.free_run_silence ? 8u : 8u;
        if (!cfg.free_run_silence) {
            uint64_t est_per_wave = uint64_t(F) * uint64_t(cfg.steps_per_quantum);
            uint64_t est_waves = (cfg.target_transitions + est_per_wave - 1u) / std::max<uint64_t>(1u, est_per_wave);
            waves_per_batch = static_cast<uint32_t>(std::max<uint64_t>(1u, std::min<uint64_t>(8u, est_waves)));
        }

        auto t_start = std::chrono::steady_clock::now();

        while (true) {
            // Adjust remaining budget in KernelParams for this batch
            if (!cfg.free_run_silence) {
                if (totals[CNT_TRANSITIONS] >= cfg.target_transitions) break;
                uint64_t rem = cfg.target_transitions - totals[CNT_TRANSITIONS];
                kp.target_transitions = static_cast<uint32_t>(std::min<uint64_t>(rem, 0xFFFFFFFFULL));
            } else {
                double elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_start).count();
                if (elapsed_ms >= double(cfg.free_run_ms)) break;
            }

            // Reset per-batch 32-bit counters
            std::memset(b_counters.contents, 0, sz_counters);

            id<MTLCommandBuffer> cmdBuf = [cmdQueue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];

            for (uint32_t w = 0; w < waves_per_batch; ++w) {
                id<MTLBuffer> qIn  = q_flip ? b_qB : b_qA;
                id<MTLBuffer> qOut = q_flip ? b_qA : b_qB;

                [enc setComputePipelineState:psoStep];
                [enc setBytes:&kp length:sizeof(kp) atIndex:0];
                [enc setBuffer:b_regions   offset:0 atIndex:1];
                [enc setBuffer:b_node_z_h  offset:0 atIndex:2];
                [enc setBuffer:b_node_dst  offset:0 atIndex:3];
                [enc setBuffer:b_node_w_h  offset:0 atIndex:4];
                [enc setBuffer:b_node_dz_h offset:0 atIndex:5];
                [enc setBuffer:b_node_hist offset:0 atIndex:6];
                [enc setBuffer:b_node_hcur offset:0 atIndex:7];
                [enc setBuffer:b_node_law  offset:0 atIndex:8];
                [enc setBuffer:b_node_reg  offset:0 atIndex:9];
                [enc setBuffer:b_node_elig offset:0 atIndex:10];
                [enc setBuffer:b_node_fat  offset:0 atIndex:11];
                [enc setBuffer:b_node_last offset:0 atIndex:12];
                [enc setBuffer:b_act_log   offset:0 atIndex:13];
                [enc setBuffer:b_fr_u32    offset:0 atIndex:14];
                [enc setBuffer:b_fr_f32    offset:0 atIndex:15];
                [enc setBuffer:b_fr_z      offset:0 atIndex:16];
                [enc setBuffer:b_fr_h      offset:0 atIndex:17];
                [enc setBuffer:qIn         offset:0 atIndex:18];
                [enc setBuffer:qOut        offset:0 atIndex:19];
                [enc setBuffer:b_qmeta     offset:0 atIndex:20];
                [enc setBuffer:b_counters  offset:0 atIndex:21];

                [enc dispatchThreads:MTLSizeMake(total_threads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                kernel_launches++;

                // Swap queues on GPU (1-thread kernel)
                [enc setComputePipelineState:psoSwap];
                [enc setBytes:&kp length:sizeof(kp) atIndex:0];
                [enc setBuffer:b_qmeta    offset:0 atIndex:1];
                [enc setBuffer:b_counters offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                kernel_launches++;

                q_flip = !q_flip;
            }

            [enc endEncoding];

            auto tw0 = std::chrono::steady_clock::now();
            [cmdBuf commit];
            [cmdBuf waitUntilCompleted];
            auto tw1 = std::chrono::steady_clock::now();
            host_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            host_syncs++;

            if (cmdBuf.status == MTLCommandBufferStatusError) {
                std::fprintf(stderr, "ERROR: Metal command buffer failed: %s\n",
                             cmdBuf.error ? cmdBuf.error.localizedDescription.UTF8String : "unknown");
                return 1;
            }

            const auto* cnt = static_cast<const uint32_t*>(b_counters.contents);
            for (uint32_t c = 0; c < CNT_TOTAL; ++c) totals[c] += cnt[c];

            uint32_t active_q = p_qm->q_in_size[0] + p_qm->q_in_size[1] + p_qm->q_in_size[2] + p_qm->q_in_size[3];
            if (active_q == 0u) break; // all frontiers retired cleanly
        }

        auto t_end = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        // Health & causal-link verification on host
        bool finite_ok = true;
        bool causal_links_ok = true;

        double sum_energy = 0.0;
        uint32_t active_cnt = 0;
        for (uint32_t f = 0; f < max_frontiers; ++f) {
            if (p_fru[5u * max_frontiers + f] != 0u) {
                float e = p_frf[0u * max_frontiers + f];
                if (!std::isfinite(e)) finite_ok = false;
                sum_energy += e;
                active_cnt++;
                for (uint32_t d = 0; d < GF_DIM; ++d) {
                    if (!std::isfinite(p_frz[f * GF_DIM + d])) finite_ok = false;
                }
            }
        }
        double mean_energy_end = (active_cnt > 0) ? (sum_energy / double(active_cnt)) : 0.0;

        // Sample up to 4096 recently published CausalActRecords
        const auto* acts = static_cast<const CausalActRecord*>(b_act_log.contents);
        uint32_t total_acts_written = p_qm->act_counter;
        uint32_t published_new = (total_acts_written > fx.init_act_count) ? (total_acts_written - fx.init_act_count) : 0u;
        uint32_t sample_n = std::min<uint32_t>(published_new, 4096u);
        double sum_pred_norm = 0.0;
        for (uint32_t i = 0; i < sample_n; ++i) {
            uint32_t raw_idx = total_acts_written - 1u - i;
            const auto& r = acts[raw_idx & (cfg.max_act_log - 1u)];
            if (r.act_id == 0u || r.parent_act_id == 0u || r.parent_act_id >= r.act_id || r.orig_node_id >= total_nodes) {
                causal_links_ok = false;
            }
            float pn2 = 0.0f;
            for (uint32_t o = 0; o < GF_D_OUT; ++o) {
                if (!std::isfinite(r.y_pred[o])) finite_ok = false;
                pn2 += r.y_pred[o] * r.y_pred[o];
            }
            for (uint32_t d = 0; d < GF_DIM; ++d) {
                if (!std::isfinite(r.z_act[d])) finite_ok = false;
            }
            sum_pred_norm += std::sqrt(pn2);
        }
        double mean_pred_norm = (sample_n > 0) ? (sum_pred_norm / double(sample_n)) : 0.0;

        uint64_t d2h_bytes = host_syncs * (sz_counters + sz_qmeta)
                           + sz_fr_f32 + sz_fr_z + size_t(sample_n) * sizeof(CausalActRecord);

        // Honest working-set bytes per transition
        double bytes_per_trans =
            double(GF_DIM * sizeof(uint16_t)) * 2.0 + double(sizeof(RegionParams)) // step 1
            + double(GF_K_EDGES) * double(sizeof(uint32_t) + sizeof(uint16_t) + GF_DIM * sizeof(uint16_t) + sizeof(float)) // 8 edges
            + 2.0 * double(GF_DIM * sizeof(uint16_t) + sizeof(float)) // 2 probes
            + 6.0 * double(sizeof(CausalActRecord) + sizeof(uint32_t)) // 6 hist records
            + double(sizeof(CausalActRecord) + sizeof(uint32_t)) // publish
            + double(2u * GF_DIM * sizeof(uint16_t) + 4u * sizeof(float)) // plasticity
            + (2.0 * double(sizeof(FrontierRecord))) / double(cfg.steps_per_quantum); // amortized frontier load/store

        BenchmarkMetrics m;
        m.design               = "A_trajectory_simt";
        m.backend              = "metal";
        m.device_name          = device.name ? std::string(device.name.UTF8String) : "Apple Metal GPU";
        m.mode                 = cfg.free_run_silence ? "free_run_silence" : "matched_budget";
        m.num_nodes            = cfg.num_nodes;
        m.num_frontiers        = cfg.num_frontiers;
        m.target_transitions   = cfg.target_transitions;
        m.steps_per_quantum    = cfg.steps_per_quantum;
        m.mapping_mode         = cfg.mapping_mode;
        m.wall_ms              = wall_ms;
        m.transitions_completed = totals[CNT_TRANSITIONS];
        m.activations_published = totals[CNT_ACTIVATIONS];
        m.geom_predict_ops     = totals[CNT_GEOM_PRED];
        m.soft_resolve_ops     = totals[CNT_SOFT_RES];
        m.hist_attn_ops        = totals[CNT_HIST_ATTN];
        m.plasticity_ops       = totals[CNT_PLASTICITY];
        m.weak_forks_spawned   = totals[CNT_WEAK_FORKS];
        m.convergences         = totals[CNT_CONVERGENCE];
        m.unmatched_gaps       = totals[CNT_UNMATCHED];
        m.structural_commits   = totals[CNT_STRUCT_CMT];
        m.cross_shard_msgs     = totals[CNT_CROSS_SHARD];
        m.deferred_or_rejected = totals[CNT_DEFERRED];
        m.physical_waves       = p_qm->physical_waves;
        m.kernel_launches      = kernel_launches;
        m.host_syncs           = host_syncs;
        m.h2d_bytes            = h2d_bytes;
        m.d2h_bytes            = d2h_bytes;
        m.host_wait_ms         = host_wait_ms;
        m.est_bytes_per_transition = bytes_per_trans;
        m.mean_energy_end      = mean_energy_end;
        m.mean_pred_norm       = mean_pred_norm;
        m.finite_ok            = finite_ok;
        m.causal_links_ok      = causal_links_ok;

        print_metrics_json(m);
        return 0;
    }
}
