// ============================================================================
// SO-19 GPU-First Feasibility Prototype — Design A (CUDA / sm_86)
// Trajectory-Centric Persistent SIMT Workers
// ============================================================================
// Compile:
//   nvcc -std=c++17 -O3 -arch=sm_86 \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src/gpu_first \
//     experiments/EXP-0012-regenerative-computational-media/src/gpu_first/proto_a_cuda.cu \
//     -o /tmp/proto_a_cuda
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "common_fixture.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace so19::gpu_first;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(_e));                              \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ============================================================================
// Host/Device Shared PODs
// ============================================================================
struct KernelParams {
    uint32_t num_nodes;
    uint32_t total_nodes;
    uint32_t sprout_cap;
    uint32_t max_frontiers;
    uint32_t q_cap;
    uint32_t act_log_mask;
    uint32_t steps_per_quantum;
    uint32_t target_transitions;
    uint32_t free_run_silence;
    uint32_t num_workers;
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
};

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

// Device buffer bundle passed by value to kernels
struct DeviceState {
    const RegionParams* regions;
    __half*             node_z_h;
    uint32_t*           node_edge_dst;
    __half*             node_edge_w_h;
    __half*             node_edge_dz_h;
    uint32_t*           node_hist_act;
    uint32_t*           node_hist_cur;
    uint32_t*           node_law;
    uint32_t*           node_region;
    float*              node_elig;
    float*              node_fatigue;
    uint32_t*           node_last_fr;
    CausalActRecord*    act_log;
    uint32_t*           fr_u32;      // 8 * max_frontiers SoA
    float*              fr_f32;      // 4 * max_frontiers SoA
    float*              fr_z_ctx;    // max_frontiers * 16
    float*              fr_h_carry;  // max_frontiers * 16
    QueueMeta*          q_meta;
    uint32_t*           counters;
};

// ============================================================================
// Device Helpers
// ============================================================================
__device__ __forceinline__ float clampf_safe(float v, float lo, float hi) {
    if (isnan(v)) return 0.0f;
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ void get_law_coeffs(
    uint32_t law, float gain, float inhibit, float tempo, float novelty,
    float& alpha_z, float& beta_h, float& gamma_dz, float& delta_node)
{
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

__device__ __forceinline__ float halfwarp_sum16(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// ============================================================================
// Mapping 0: 1 Lane / Thread per Frontier (warp-chunked law-sharded claiming)
// ============================================================================
__global__ void design_a_step_lane(
    KernelParams P,
    DeviceState  S,
    const uint32_t* __restrict__ q_in,
    uint32_t*       __restrict__ q_out)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= P.num_workers) return;

    const uint32_t MF = P.max_frontiers;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t pref_law = warp_id & 3u;

    uint32_t loc_acts = 0u, loc_geom = 0u, loc_soft = 0u;
    uint32_t loc_hist = 0u, loc_plast = 0u, loc_forks = 0u, loc_conv = 0u;
    uint32_t loc_unmatched = 0u, loc_struct = 0u, loc_xshard = 0u, loc_defer = 0u;

    for (uint32_t shard_try = 0u; shard_try < 4u; ++shard_try) {
        uint32_t shard = (pref_law + shard_try) & 3u;
        uint32_t shard_sz = S.q_meta->q_in_size[shard];
        if (shard_sz == 0u) continue;

        while (true) {
            uint32_t budget_hit = 0u;
            if (P.free_run_silence == 0u && lane == 0u) {
                uint32_t done = atomicAdd(&S.counters[CNT_TRANSITIONS], 0u);
                budget_hit = (done >= P.target_transitions) ? 1u : 0u;
            }
            if (__shfl_sync(0xFFFFFFFFu, budget_hit, 0) != 0u) break;

            uint32_t base = 0u;
            if (lane == 0u) {
                base = atomicAdd(&S.q_meta->q_in_head[shard], 32u);
            }
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (base >= shard_sz) break;

            uint32_t slot = base + lane;
            if (slot >= shard_sz) continue;

            uint32_t f = q_in[shard * P.q_cap + slot];
            if (f >= MF) continue;

            uint32_t status = S.fr_u32[5u * MF + f];
            if (status == 0u) continue;

            uint32_t traj_id       = S.fr_u32[0u * MF + f];
            uint32_t head_act_id   = S.fr_u32[1u * MF + f];
            uint32_t cur_node      = S.fr_u32[2u * MF + f];
            uint32_t logical_time  = S.fr_u32[3u * MF + f];
            uint32_t law           = S.fr_u32[4u * MF + f];
            uint32_t branch_budget = S.fr_u32[6u * MF + f];
            uint32_t steps_done    = S.fr_u32[7u * MF + f];

            float energy      = S.fr_f32[0u * MF + f];
            float uncertainty = S.fr_f32[1u * MF + f];
            float cadence_dt  = S.fr_f32[2u * MF + f];
            float salience    = S.fr_f32[3u * MF + f];

            float z_ctx[GF_DIM];
            float h_carry[GF_DIM];
            uint32_t f_off = f * GF_DIM;
            #pragma unroll
            for (uint32_t d = 0u; d < GF_DIM; ++d) {
                z_ctx[d]   = S.fr_z_ctx[f_off + d];
                h_carry[d] = S.fr_h_carry[f_off + d];
            }

            uint32_t prev_parent_act_id = head_act_id;
            uint32_t q_steps = 0u;

            for (uint32_t q = 0u; q < P.steps_per_quantum; ++q) {
                if (status == 0u) break;

                uint32_t reg = S.node_region[cur_node] & 7u;
                RegionParams rp = S.regions[reg];

                // 1. Contextual geometry prediction
                float alpha_z, beta_h, gamma_dz, delta_node;
                get_law_coeffs(law, rp.mod_vec[0], rp.mod_vec[1], rp.mod_vec[2], rp.mod_vec[5],
                               alpha_z, beta_h, gamma_dz, delta_node);

                uint32_t e0 = (logical_time + law) & 7u;
                float e0_w = __half2float(S.node_edge_w_h[cur_node * GF_K_EDGES + e0]);
                uint32_t dz_base = (cur_node * GF_K_EDGES + e0) * GF_DIM;
                uint32_t cz_base = cur_node * GF_DIM;

                float z_next[GF_DIM];
                float norm2 = 0.0f;
                #pragma unroll
                for (uint32_t d = 0u; d < GF_DIM; ++d) {
                    float cur_z = __half2float(S.node_z_h[cz_base + d]);
                    float dz_d  = __half2float(S.node_edge_dz_h[dz_base + d]) * e0_w;
                    float raw = alpha_z * z_ctx[d] + beta_h * h_carry[d]
                              + gamma_dz * dz_d + delta_node * cur_z;
                    float v = (law == LAW_EXPLORE_FORK)
                              ? tanhf(raw + 0.14f * sinf(raw * 2.0f + float(d)))
                              : tanhf(raw);
                    z_next[d] = v;
                    norm2 += v * v;
                }
                float inv_n = rsqrtf(norm2 + 1e-6f);
                #pragma unroll
                for (uint32_t d = 0u; d < GF_DIM; ++d) z_next[d] *= inv_n;
                loc_geom++;

                // 2. Soft candidate resolution: 8 outgoing edges + 2 geometric probes
                uint32_t best_node = S.node_edge_dst[cur_node * GF_K_EDGES];
                float best_dist2 = 1e9f;
                float best_score = -1e9f;
                float second_score = -1e9f;
                uint32_t worst_edge = 0u;
                float worst_w = 1e9f;

                for (uint32_t e = 0u; e < GF_K_EDGES; ++e) {
                    uint32_t dst = S.node_edge_dst[cur_node * GF_K_EDGES + e];
                    float ew = __half2float(S.node_edge_w_h[cur_node * GF_K_EDGES + e]);
                    if (ew < worst_w) { worst_w = ew; worst_edge = e; }

                    uint32_t dz_off = dst * GF_DIM;
                    float d2 = 0.0f;
                    #pragma unroll
                    for (uint32_t d = 0u; d < GF_DIM; ++d) {
                        float diff = z_next[d] - __half2float(S.node_z_h[dz_off + d]);
                        d2 += diff * diff;
                    }
                    float sc = -d2 + 0.15f * ew - 0.10f * S.node_fatigue[dst];
                    if (sc > best_score) {
                        second_score = best_score;
                        best_score = sc;
                        best_dist2 = d2;
                        best_node = dst;
                    } else if (sc > second_score) {
                        second_score = sc;
                    }
                }

                uint32_t tile = (cur_node < P.num_nodes) ? (cur_node / GF_TILE_NODES) : 0u;
                uint32_t tile_base = tile * GF_TILE_NODES;
                uint32_t tile_len = min(GF_TILE_NODES, P.num_nodes - tile_base);
                for (uint32_t p = 0u; p < 2u; ++p) {
                    uint32_t probe = tile_base + ((cur_node * 131u + logical_time * 17u + p * 73u) % tile_len);
                    uint32_t pz_off = probe * GF_DIM;
                    float d2 = 0.0f;
                    #pragma unroll
                    for (uint32_t d = 0u; d < GF_DIM; ++d) {
                        float diff = z_next[d] - __half2float(S.node_z_h[pz_off + d]);
                        d2 += diff * diff;
                    }
                    float sc = -d2 - 0.05f - 0.10f * S.node_fatigue[probe];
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

                uint32_t next_node = best_node;
                uint32_t act_flags = (status == 2u) ? 4u : 0u;
                bool is_unmatched = (best_dist2 > rp.unmatched_thresh_sq);

                if (is_unmatched) {
                    loc_unmatched++;
                    act_flags |= 2u;
                    if ((rp.freeze_mask & 1u) == 0u) {
                        uint32_t sp = atomicAdd(&S.q_meta->sprout_counter, 1u);
                        if (sp < P.sprout_cap) {
                            uint32_t new_node = P.num_nodes + sp;
                            uint32_t nz_off = new_node * GF_DIM;
                            for (uint32_t d = 0u; d < GF_DIM; ++d) {
                                S.node_z_h[nz_off + d] = __float2half(z_next[d]);
                            }
                            for (uint32_t e = 0u; e < GF_K_EDGES; ++e) {
                                uint32_t c_dst = (e == 0u) ? cur_node : S.node_edge_dst[cur_node * GF_K_EDGES + e];
                                S.node_edge_dst[new_node * GF_K_EDGES + e] = c_dst;
                                S.node_edge_w_h[new_node * GF_K_EDGES + e] = __float2half(0.55f);
                                uint32_t ndz = (new_node * GF_K_EDGES + e) * GF_DIM;
                                for (uint32_t d = 0u; d < GF_DIM; ++d) {
                                    S.node_edge_dz_h[ndz + d] = __float2half(__half2float(S.node_z_h[c_dst * GF_DIM + d]) - z_next[d]);
                                }
                            }
                            for (uint32_t h = 0u; h < GF_HIST_SLOTS; ++h) {
                                S.node_hist_act[new_node * GF_HIST_SLOTS + h] = S.node_hist_act[cur_node * GF_HIST_SLOTS + h];
                            }
                            S.node_law[new_node] = law;
                            S.node_region[new_node] = reg;
                            S.node_elig[new_node] = 0.50f;
                            S.node_fatigue[new_node] = 0.0f;

                            S.node_edge_dst[cur_node * GF_K_EDGES + worst_edge] = new_node;
                            S.node_edge_w_h[cur_node * GF_K_EDGES + worst_edge] = __float2half(0.65f);
                            uint32_t cdz = (cur_node * GF_K_EDGES + worst_edge) * GF_DIM;
                            for (uint32_t d = 0u; d < GF_DIM; ++d) {
                                S.node_edge_dz_h[cdz + d] = __float2half(z_next[d] - __half2float(S.node_z_h[cz_base + d]));
                            }
                            next_node = new_node;
                        } else {
                            S.node_edge_dst[cur_node * GF_K_EDGES + worst_edge] = best_node;
                            S.node_edge_w_h[cur_node * GF_K_EDGES + worst_edge] = __float2half(0.60f);
                            uint32_t cdz = (cur_node * GF_K_EDGES + worst_edge) * GF_DIM;
                            for (uint32_t d = 0u; d < GF_DIM; ++d) {
                                S.node_edge_dz_h[cdz + d] = __float2half(z_next[d] - __half2float(S.node_z_h[cz_base + d]));
                            }
                        }
                        loc_struct++;
                    }
                }

                // 3. Historical associative attention: 4 exact + 2 neighbor
                float y_same[GF_D_OUT] = {0.0f, 0.0f, 0.0f, 0.0f};
                float y_cross[GF_D_OUT] = {0.0f, 0.0f, 0.0f, 0.0f};
                float w_same = 0.0f, w_cross = 0.0f;
                float z_hist[GF_DIM];
                #pragma unroll
                for (uint32_t d = 0u; d < GF_DIM; ++d) z_hist[d] = 0.0f;
                float w_tot = 0.0f;

                float attn_temp = (law == LAW_HIST_ASSOC) ? 2.5f : 1.5f;
                uint32_t nbr0 = S.node_edge_dst[next_node * GF_K_EDGES + 0u];
                uint32_t nbr1 = S.node_edge_dst[next_node * GF_K_EDGES + 1u];

                for (uint32_t k = 0u; k < 6u; ++k) {
                    uint32_t h_slot_idx;
                    if (k < 4u) {
                        h_slot_idx = S.node_hist_act[next_node * GF_HIST_SLOTS + k];
                    } else if (k == 4u) {
                        h_slot_idx = S.node_hist_act[nbr0 * GF_HIST_SLOTS + (logical_time & 3u)];
                    } else {
                        h_slot_idx = S.node_hist_act[nbr1 * GF_HIST_SLOTS + ((logical_time + 1u) & 3u)];
                    }
                    const CausalActRecord& rec = S.act_log[h_slot_idx & P.act_log_mask];

                    float dot_v = 0.0f;
                    #pragma unroll
                    for (uint32_t d = 0u; d < GF_DIM; ++d) {
                        dot_v += z_next[d] * rec.z_act[d];
                    }
                    bool is_cross = (rec.traj_id != traj_id);
                    bool shared_anc = (rec.parent_act_id == head_act_id) ||
                                      (rec.act_id == head_act_id) ||
                                      (rec.parent_act_id > 0u && rec.parent_act_id == prev_parent_act_id);
                    float factor = (is_cross ? 1.15f : 0.90f) * (shared_anc ? 1.25f : 1.0f);
                    float w = expf(clampf_safe(dot_v * attn_temp, -6.0f, 6.0f)) *
                              clampf_safe(rec.credit_weight, 0.05f, 2.0f) * factor;

                    if (is_cross && !shared_anc) {
                        w_cross += w;
                        #pragma unroll
                        for (uint32_t o = 0u; o < GF_D_OUT; ++o) y_cross[o] += w * rec.y_pred[o];
                    } else {
                        w_same += w;
                        #pragma unroll
                        for (uint32_t o = 0u; o < GF_D_OUT; ++o) y_same[o] += w * rec.y_pred[o];
                    }
                    w_tot += w;
                    #pragma unroll
                    for (uint32_t d = 0u; d < GF_DIM; ++d) z_hist[d] += w * rec.z_act[d];
                }

                float y_pred[GF_D_OUT];
                float denom_y = w_same + 0.55f * w_cross + 1e-6f;
                #pragma unroll
                for (uint32_t o = 0u; o < GF_D_OUT; ++o) {
                    y_pred[o] = tanhf((y_same[o] + 0.55f * y_cross[o]) / denom_y);
                }
                float inv_wt = 1.0f / (w_tot + 1e-6f);
                #pragma unroll
                for (uint32_t d = 0u; d < GF_DIM; ++d) z_hist[d] *= inv_wt;
                loc_hist++;

                // 4. Append-only causal activation publication
                uint32_t raw_idx = atomicAdd(&S.q_meta->act_counter, 1u);
                uint32_t new_act_id = raw_idx + 1u;
                uint32_t log_slot = raw_idx & P.act_log_mask;
                uint32_t next_time = logical_time + 1u;

                CausalActRecord& out_rec = S.act_log[log_slot];
                out_rec.act_id        = new_act_id;
                out_rec.parent_act_id = head_act_id;
                out_rec.orig_node_id  = next_node;
                out_rec.traj_id       = traj_id;
                out_rec.logical_time  = next_time;
                out_rec.flags         = act_flags;
                out_rec.credit_weight = clampf_safe(energy * salience, 0.05f, 2.0f);
                out_rec.energy_snap   = energy;
                #pragma unroll
                for (uint32_t d = 0u; d < GF_DIM; ++d) out_rec.z_act[d] = z_next[d];
                #pragma unroll
                for (uint32_t o = 0u; o < GF_D_OUT; ++o) out_rec.y_pred[o] = y_pred[o];
                #pragma unroll
                for (uint32_t m = 0u; m < GF_D_MOD; ++m) out_rec.m_snap[m] = rp.mod_vec[m];
                out_rec._pad[0] = 0u;
                out_rec._pad[1] = 0u;

                uint32_t h_pos = atomicAdd(&S.node_hist_cur[next_node], 1u) & (GF_HIST_SLOTS - 1u);
                S.node_hist_act[next_node * GF_HIST_SLOTS + h_pos] = log_slot;
                loc_acts++;

                // 5. Local modulation & plasticity update
                float margin = fmaxf(0.0f, best_score - second_score);
                float bimodal_u = (w_same > 0.0f && w_cross > 0.0f)
                                  ? (2.0f * fminf(w_same, w_cross) / (w_same + w_cross + 1e-6f))
                                  : 0.0f;
                float step_uncert = clampf_safe(0.5f * best_dist2 + 0.35f * bimodal_u - 0.15f * margin, 0.02f, 1.5f);

                if ((rp.freeze_mask & 2u) == 0u) {
                    float lr = rp.plasticity_lr * rp.mod_vec[3] * (law == LAW_CONSOLIDATE ? 1.8f : 1.0f);
                    float elig = S.node_elig[next_node];
                    S.node_elig[next_node] = clampf_safe(0.92f * elig + 0.08f * salience, 0.01f, 2.0f);
                    S.node_fatigue[cur_node] = clampf_safe(S.node_fatigue[cur_node] + 0.02f, 0.0f, 0.90f);
                    S.node_fatigue[next_node] = clampf_safe(S.node_fatigue[next_node] * 0.97f, 0.0f, 0.90f);

                    uint32_t nz_off = next_node * GF_DIM;
                    #pragma unroll
                    for (uint32_t d = 0u; d < GF_DIM; ++d) {
                        float cur_nz = __half2float(S.node_z_h[nz_off + d]);
                        float upd = clampf_safe((1.0f - lr) * cur_nz + lr * z_next[d], -2.0f, 2.0f);
                        S.node_z_h[nz_off + d] = __float2half(upd);
                    }
                }
                loc_plast++;

                #pragma unroll
                for (uint32_t d = 0u; d < GF_DIM; ++d) {
                    h_carry[d] = clampf_safe(0.70f * h_carry[d] + 0.20f * z_next[d] + 0.10f * z_hist[d], -2.0f, 2.0f);
                    z_ctx[d]   = z_next[d];
                }
                energy      = clampf_safe(0.96f * energy + 0.04f * (0.78f + 0.22f * salience - 0.12f * rp.mod_vec[1]), 0.10f, 1.50f);
                uncertainty = clampf_safe(0.60f * uncertainty + 0.40f * step_uncert, 0.01f, 1.50f);
                salience    = clampf_safe(0.85f * salience + 0.15f * (0.5f + 0.5f * rp.mod_vec[5] * uncertainty), 0.10f, 1.50f);

                // 6. Next frontier, cross-shard, convergence, weak-fork
                if ((next_node / GF_TILE_NODES) != (cur_node / GF_TILE_NODES)) {
                    loc_xshard++;
                }

                uint32_t prev_fr = atomicExch(&S.node_last_fr[next_node], f);
                if (prev_fr != 0xFFFFFFFFu && prev_fr != f && prev_fr < MF && S.fr_u32[5u * MF + prev_fr] != 0u) {
                    float cd2 = 0.0f;
                    uint32_t pf_off = prev_fr * GF_DIM;
                    #pragma unroll
                    for (uint32_t d = 0u; d < GF_DIM; ++d) {
                        float diff = z_next[d] - S.fr_z_ctx[pf_off + d];
                        cd2 += diff * diff;
                    }
                    if (cd2 < 0.35f) {
                        loc_conv++;
                        out_rec.flags = act_flags | 8u;
                        if (status == 2u) {
                            status = 0u;
                        }
                    }
                }

                if (status == 1u && branch_budget > 0u &&
                    (law == LAW_EXPLORE_FORK || uncertainty > 0.65f) &&
                    (is_unmatched || ((next_time & 3u) == 0u))) {
                    uint32_t sp_slot = atomicAdd(&S.q_meta->spare_alloc, 1u);
                    if (sp_slot < MF) {
                        uint32_t new_tid = atomicAdd(&S.q_meta->next_traj_id, 1u);
                        S.fr_u32[0u * MF + sp_slot] = new_tid;
                        S.fr_u32[1u * MF + sp_slot] = new_act_id;
                        S.fr_u32[2u * MF + sp_slot] = next_node;
                        S.fr_u32[3u * MF + sp_slot] = next_time;
                        S.fr_u32[4u * MF + sp_slot] = LAW_EXPLORE_FORK;
                        S.fr_u32[5u * MF + sp_slot] = 2u;
                        S.fr_u32[6u * MF + sp_slot] = 0u;
                        S.fr_u32[7u * MF + sp_slot] = 0u;
                        S.fr_f32[0u * MF + sp_slot] = energy * 0.70f;
                        S.fr_f32[1u * MF + sp_slot] = uncertainty * 1.15f;
                        S.fr_f32[2u * MF + sp_slot] = 1.25f;
                        S.fr_f32[3u * MF + sp_slot] = salience;
                        uint32_t sf_off = sp_slot * GF_DIM;
                        #pragma unroll
                        for (uint32_t d = 0u; d < GF_DIM; ++d) {
                            float sign = ((d & 1u) == 0u) ? 0.12f : -0.12f;
                            S.fr_z_ctx[sf_off + d]   = clampf_safe(z_next[d] + sign, -2.0f, 2.0f);
                            S.fr_h_carry[sf_off + d] = h_carry[d];
                        }
                        uint32_t q_pos = atomicAdd(&S.q_meta->q_out_tail[LAW_EXPLORE_FORK], 1u);
                        if (q_pos < P.q_cap) {
                            q_out[LAW_EXPLORE_FORK * P.q_cap + q_pos] = sp_slot;
                            loc_forks++;
                            branch_budget--;
                        } else {
                            S.fr_u32[5u * MF + sp_slot] = 0u;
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
            }

            uint32_t next_law = ((steps_done & 15u) == 0u) ? (S.node_law[cur_node] & 3u) : law;

            S.fr_u32[1u * MF + f] = head_act_id;
            S.fr_u32[2u * MF + f] = cur_node;
            S.fr_u32[3u * MF + f] = logical_time;
            S.fr_u32[4u * MF + f] = next_law;
            S.fr_u32[5u * MF + f] = status;
            S.fr_u32[6u * MF + f] = branch_budget;
            S.fr_u32[7u * MF + f] = steps_done;

            S.fr_f32[0u * MF + f] = energy;
            S.fr_f32[1u * MF + f] = uncertainty;
            S.fr_f32[2u * MF + f] = cadence_dt;
            S.fr_f32[3u * MF + f] = salience;

            #pragma unroll
            for (uint32_t d = 0u; d < GF_DIM; ++d) {
                S.fr_z_ctx[f_off + d]   = z_ctx[d];
                S.fr_h_carry[f_off + d] = h_carry[d];
            }

            if (status != 0u) {
                uint32_t q_pos = atomicAdd(&S.q_meta->q_out_tail[next_law], 1u);
                if (q_pos < P.q_cap) {
                    q_out[next_law * P.q_cap + q_pos] = f;
                } else {
                    loc_defer++;
                }
            }

            if (q_steps > 0u) {
                atomicAdd(&S.counters[CNT_TRANSITIONS], q_steps);
            }
        }
    }

    if (loc_acts > 0u)      atomicAdd(&S.counters[CNT_ACTIVATIONS], loc_acts);
    if (loc_geom > 0u)      atomicAdd(&S.counters[CNT_GEOM_PRED],   loc_geom);
    if (loc_soft > 0u)      atomicAdd(&S.counters[CNT_SOFT_RES],    loc_soft);
    if (loc_hist > 0u)      atomicAdd(&S.counters[CNT_HIST_ATTN],   loc_hist);
    if (loc_plast > 0u)     atomicAdd(&S.counters[CNT_PLASTICITY],  loc_plast);
    if (loc_forks > 0u)     atomicAdd(&S.counters[CNT_WEAK_FORKS],  loc_forks);
    if (loc_conv > 0u)      atomicAdd(&S.counters[CNT_CONVERGENCE], loc_conv);
    if (loc_unmatched > 0u) atomicAdd(&S.counters[CNT_UNMATCHED],   loc_unmatched);
    if (loc_struct > 0u)    atomicAdd(&S.counters[CNT_STRUCT_CMT],  loc_struct);
    if (loc_xshard > 0u)    atomicAdd(&S.counters[CNT_CROSS_SHARD], loc_xshard);
    if (loc_defer > 0u)     atomicAdd(&S.counters[CNT_DEFERRED],    loc_defer);
}

// ============================================================================
// Mapping 1: 1 Warp (32 Lanes) per Frontier (cooperative 16D + warp shuffles)
// ============================================================================
__global__ void design_a_step_warp(
    KernelParams P,
    DeviceState  S,
    const uint32_t* __restrict__ q_in,
    uint32_t*       __restrict__ q_out)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    if (warp_id >= P.num_workers) return;

    const uint32_t MF = P.max_frontiers;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d16 = lane & 15u;
    const uint32_t half_id = lane >> 4;
    const uint32_t pref_law = warp_id & 3u;

    uint32_t loc_acts = 0u, loc_geom = 0u, loc_soft = 0u;
    uint32_t loc_hist = 0u, loc_plast = 0u, loc_forks = 0u, loc_conv = 0u;
    uint32_t loc_unmatched = 0u, loc_struct = 0u, loc_xshard = 0u, loc_defer = 0u;

    for (uint32_t shard_try = 0u; shard_try < 4u; ++shard_try) {
        uint32_t shard = (pref_law + shard_try) & 3u;
        uint32_t shard_sz = S.q_meta->q_in_size[shard];
        if (shard_sz == 0u) continue;

        while (true) {
            uint32_t budget_hit = 0u;
            if (P.free_run_silence == 0u && lane == 0u) {
                uint32_t done = atomicAdd(&S.counters[CNT_TRANSITIONS], 0u);
                budget_hit = (done >= P.target_transitions) ? 1u : 0u;
            }
            if (__shfl_sync(0xFFFFFFFFu, budget_hit, 0) != 0u) break;

            uint32_t slot = 0u;
            if (lane == 0u) {
                slot = atomicAdd(&S.q_meta->q_in_head[shard], 1u);
            }
            slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
            if (slot >= shard_sz) break;

            uint32_t f = q_in[shard * P.q_cap + slot];
            if (f >= MF) continue;

            uint32_t status = S.fr_u32[5u * MF + f];
            if (status == 0u) continue;

            uint32_t traj_id       = S.fr_u32[0u * MF + f];
            uint32_t head_act_id   = S.fr_u32[1u * MF + f];
            uint32_t cur_node      = S.fr_u32[2u * MF + f];
            uint32_t logical_time  = S.fr_u32[3u * MF + f];
            uint32_t law           = S.fr_u32[4u * MF + f];
            uint32_t branch_budget = S.fr_u32[6u * MF + f];
            uint32_t steps_done    = S.fr_u32[7u * MF + f];

            float energy      = S.fr_f32[0u * MF + f];
            float uncertainty = S.fr_f32[1u * MF + f];
            float cadence_dt  = S.fr_f32[2u * MF + f];
            float salience    = S.fr_f32[3u * MF + f];

            uint32_t f_off = f * GF_DIM;
            float z_ctx_d   = S.fr_z_ctx[f_off + d16];
            float h_carry_d = S.fr_h_carry[f_off + d16];

            uint32_t prev_parent_act_id = head_act_id;
            uint32_t q_steps = 0u;

            for (uint32_t q = 0u; q < P.steps_per_quantum; ++q) {
                if (status == 0u) break;

                uint32_t reg = S.node_region[cur_node] & 7u;
                RegionParams rp = S.regions[reg];

                // 1. Cooperative 16D contextual geometry prediction
                float alpha_z, beta_h, gamma_dz, delta_node;
                get_law_coeffs(law, rp.mod_vec[0], rp.mod_vec[1], rp.mod_vec[2], rp.mod_vec[5],
                               alpha_z, beta_h, gamma_dz, delta_node);

                uint32_t e0 = (logical_time + law) & 7u;
                float e0_w = __half2float(S.node_edge_w_h[cur_node * GF_K_EDGES + e0]);
                float cur_z_d = __half2float(S.node_z_h[cur_node * GF_DIM + d16]);
                float dz_d    = __half2float(S.node_edge_dz_h[(cur_node * GF_K_EDGES + e0) * GF_DIM + d16]) * e0_w;
                float raw = alpha_z * z_ctx_d + beta_h * h_carry_d
                          + gamma_dz * dz_d + delta_node * cur_z_d;
                float zn_raw = (law == LAW_EXPLORE_FORK)
                               ? tanhf(raw + 0.14f * sinf(raw * 2.0f + float(d16)))
                               : tanhf(raw);
                float norm2 = halfwarp_sum16(zn_raw * zn_raw);
                float z_next_d = zn_raw * rsqrtf(norm2 + 1e-6f);
                if (lane == 0u) loc_geom++;

                // 2. Cooperative 8-edge + 2-probe scoring (2 candidates/step)
                uint32_t best_node = S.node_edge_dst[cur_node * GF_K_EDGES];
                float best_dist2 = 1e9f;
                float best_score = -1e9f;
                float second_score = -1e9f;
                uint32_t worst_edge = 0u;
                float worst_w = 1e9f;

                uint32_t tile = (cur_node < P.num_nodes) ? (cur_node / GF_TILE_NODES) : 0u;
                uint32_t tile_base = tile * GF_TILE_NODES;
                uint32_t tile_len = min(GF_TILE_NODES, P.num_nodes - tile_base);

                for (uint32_t pair = 0u; pair < 5u; ++pair) {
                    uint32_t c_idx = pair * 2u + half_id;
                    uint32_t cand_node;
                    float ew = 0.0f;
                    bool is_edge = (c_idx < GF_K_EDGES);
                    if (is_edge) {
                        cand_node = S.node_edge_dst[cur_node * GF_K_EDGES + c_idx];
                        ew = __half2float(S.node_edge_w_h[cur_node * GF_K_EDGES + c_idx]);
                    } else {
                        uint32_t p = c_idx - GF_K_EDGES;
                        cand_node = tile_base + ((cur_node * 131u + logical_time * 17u + p * 73u) % tile_len);
                    }
                    float diff = z_next_d - __half2float(S.node_z_h[cand_node * GF_DIM + d16]);
                    float d2 = halfwarp_sum16(diff * diff);
                    float sc = is_edge
                               ? (-d2 + 0.15f * ew - 0.10f * S.node_fatigue[cand_node])
                               : (-d2 - 0.05f - 0.10f * S.node_fatigue[cand_node]);

                    float other_sc = __shfl_xor_sync(0xFFFFFFFFu, sc, 16);
                    float other_d2 = __shfl_xor_sync(0xFFFFFFFFu, d2, 16);
                    uint32_t other_nd = __shfl_xor_sync(0xFFFFFFFFu, cand_node, 16);
                    float other_ew = __shfl_xor_sync(0xFFFFFFFFu, ew, 16);

                    float sc0 = (half_id == 0u) ? sc : other_sc;
                    float d20 = (half_id == 0u) ? d2 : other_d2;
                    uint32_t nd0 = (half_id == 0u) ? cand_node : other_nd;
                    float ew0 = (half_id == 0u) ? ew : other_ew;

                    float sc1 = (half_id == 0u) ? other_sc : sc;
                    float d21 = (half_id == 0u) ? other_d2 : d2;
                    uint32_t nd1 = (half_id == 0u) ? other_nd : cand_node;
                    float ew1 = (half_id == 0u) ? other_ew : ew;

                    uint32_t e_even = pair * 2u;
                    uint32_t e_odd  = pair * 2u + 1u;
                    if (e_even < GF_K_EDGES && ew0 < worst_w) { worst_w = ew0; worst_edge = e_even; }
                    if (e_odd  < GF_K_EDGES && ew1 < worst_w) { worst_w = ew1; worst_edge = e_odd; }

                    if (sc0 > best_score) { second_score = best_score; best_score = sc0; best_dist2 = d20; best_node = nd0; }
                    else if (sc0 > second_score) { second_score = sc0; }

                    if (sc1 > best_score) { second_score = best_score; best_score = sc1; best_dist2 = d21; best_node = nd1; }
                    else if (sc1 > second_score) { second_score = sc1; }
                }
                if (lane == 0u) loc_soft++;

                uint32_t next_node = best_node;
                uint32_t act_flags = (status == 2u) ? 4u : 0u;
                bool is_unmatched = (best_dist2 > rp.unmatched_thresh_sq);

                if (is_unmatched) {
                    if (lane == 0u) loc_unmatched++;
                    act_flags |= 2u;
                    if ((rp.freeze_mask & 1u) == 0u) {
                        uint32_t sp = 0u;
                        if (lane == 0u) {
                            sp = atomicAdd(&S.q_meta->sprout_counter, 1u);
                        }
                        sp = __shfl_sync(0xFFFFFFFFu, sp, 0);
                        if (sp < P.sprout_cap) {
                            uint32_t new_node = P.num_nodes + sp;
                            if (half_id == 0u) {
                                S.node_z_h[new_node * GF_DIM + d16] = __float2half(z_next_d);
                                S.node_edge_dz_h[(cur_node * GF_K_EDGES + worst_edge) * GF_DIM + d16] = __float2half(z_next_d - cur_z_d);
                            }
                            for (uint32_t e = 0u; e < GF_K_EDGES; ++e) {
                                uint32_t c_dst = (e == 0u) ? cur_node : S.node_edge_dst[cur_node * GF_K_EDGES + e];
                                if (half_id == 0u) {
                                    S.node_edge_dz_h[(new_node * GF_K_EDGES + e) * GF_DIM + d16] =
                                        __float2half(__half2float(S.node_z_h[c_dst * GF_DIM + d16]) - z_next_d);
                                }
                                if (lane == 0u) {
                                    S.node_edge_dst[new_node * GF_K_EDGES + e] = c_dst;
                                    S.node_edge_w_h[new_node * GF_K_EDGES + e] = __float2half(0.55f);
                                }
                            }
                            if (lane < GF_HIST_SLOTS) {
                                S.node_hist_act[new_node * GF_HIST_SLOTS + lane] = S.node_hist_act[cur_node * GF_HIST_SLOTS + lane];
                            }
                            if (lane == 0u) {
                                S.node_law[new_node] = law;
                                S.node_region[new_node] = reg;
                                S.node_elig[new_node] = 0.50f;
                                S.node_fatigue[new_node] = 0.0f;
                                S.node_edge_dst[cur_node * GF_K_EDGES + worst_edge] = new_node;
                                S.node_edge_w_h[cur_node * GF_K_EDGES + worst_edge] = __float2half(0.65f);
                                loc_struct++;
                            }
                            next_node = new_node;
                        } else {
                            if (half_id == 0u) {
                                S.node_edge_dz_h[(cur_node * GF_K_EDGES + worst_edge) * GF_DIM + d16] = __float2half(z_next_d - cur_z_d);
                            }
                            if (lane == 0u) {
                                S.node_edge_dst[cur_node * GF_K_EDGES + worst_edge] = best_node;
                                S.node_edge_w_h[cur_node * GF_K_EDGES + worst_edge] = __float2half(0.60f);
                                loc_struct++;
                            }
                        }
                    }
                }

                // 3. Cooperative 4-exact + 2-neighbor historical attention
                float y_same[GF_D_OUT] = {0.0f, 0.0f, 0.0f, 0.0f};
                float y_cross[GF_D_OUT] = {0.0f, 0.0f, 0.0f, 0.0f};
                float w_same = 0.0f, w_cross = 0.0f;
                float z_hist_d = 0.0f;
                float w_tot = 0.0f;

                float attn_temp = (law == LAW_HIST_ASSOC) ? 2.5f : 1.5f;
                uint32_t nbr0 = S.node_edge_dst[next_node * GF_K_EDGES + 0u];
                uint32_t nbr1 = S.node_edge_dst[next_node * GF_K_EDGES + 1u];

                for (uint32_t pair = 0u; pair < 3u; ++pair) {
                    uint32_t k = pair * 2u + half_id;
                    uint32_t h_slot_idx;
                    if (k < 4u) {
                        h_slot_idx = S.node_hist_act[next_node * GF_HIST_SLOTS + k];
                    } else if (k == 4u) {
                        h_slot_idx = S.node_hist_act[nbr0 * GF_HIST_SLOTS + (logical_time & 3u)];
                    } else {
                        h_slot_idx = S.node_hist_act[nbr1 * GF_HIST_SLOTS + ((logical_time + 1u) & 3u)];
                    }
                    const CausalActRecord& rec = S.act_log[h_slot_idx & P.act_log_mask];
                    float rz_d = rec.z_act[d16];
                    float dot_v = halfwarp_sum16(z_next_d * rz_d);

                    bool is_cross = (rec.traj_id != traj_id);
                    bool shared_anc = (rec.parent_act_id == head_act_id) ||
                                      (rec.act_id == head_act_id) ||
                                      (rec.parent_act_id > 0u && rec.parent_act_id == prev_parent_act_id);
                    float factor = (is_cross ? 1.15f : 0.90f) * (shared_anc ? 1.25f : 1.0f);
                    float w = expf(clampf_safe(dot_v * attn_temp, -6.0f, 6.0f)) *
                              clampf_safe(rec.credit_weight, 0.05f, 2.0f) * factor;
                    uint32_t cross_flag = (is_cross && !shared_anc) ? 1u : 0u;

                    float other_w  = __shfl_xor_sync(0xFFFFFFFFu, w, 16);
                    float other_rz = __shfl_xor_sync(0xFFFFFFFFu, rz_d, 16);
                    uint32_t other_cf = __shfl_xor_sync(0xFFFFFFFFu, cross_flag, 16);

                    z_hist_d += w * rz_d + other_w * other_rz;
                    w_tot    += w + other_w;

                    if (cross_flag != 0u) w_cross += w; else w_same += w;
                    if (other_cf != 0u)   w_cross += other_w; else w_same += other_w;

                    #pragma unroll
                    for (uint32_t o = 0u; o < GF_D_OUT; ++o) {
                        float ry = rec.y_pred[o];
                        float other_ry = __shfl_xor_sync(0xFFFFFFFFu, ry, 16);
                        if (cross_flag != 0u) y_cross[o] += w * ry; else y_same[o] += w * ry;
                        if (other_cf != 0u)   y_cross[o] += other_w * other_ry; else y_same[o] += other_w * other_ry;
                    }
                }
                z_hist_d /= (w_tot + 1e-6f);

                float y_pred[GF_D_OUT];
                float denom_y = w_same + 0.55f * w_cross + 1e-6f;
                #pragma unroll
                for (uint32_t o = 0u; o < GF_D_OUT; ++o) {
                    y_pred[o] = tanhf((y_same[o] + 0.55f * y_cross[o]) / denom_y);
                }
                if (lane == 0u) loc_hist++;

                // 4. Cooperative append-only causal activation publication
                uint32_t raw_idx = 0u;
                if (lane == 0u) {
                    raw_idx = atomicAdd(&S.q_meta->act_counter, 1u);
                }
                raw_idx = __shfl_sync(0xFFFFFFFFu, raw_idx, 0);
                uint32_t new_act_id = raw_idx + 1u;
                uint32_t log_slot = raw_idx & P.act_log_mask;
                uint32_t next_time = logical_time + 1u;

                CausalActRecord& out_rec = S.act_log[log_slot];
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

                    uint32_t h_pos = atomicAdd(&S.node_hist_cur[next_node], 1u) & (GF_HIST_SLOTS - 1u);
                    S.node_hist_act[next_node * GF_HIST_SLOTS + h_pos] = log_slot;
                    loc_acts++;
                }

                // 5. Cooperative local modulation & plasticity update
                float margin = fmaxf(0.0f, best_score - second_score);
                float bimodal_u = (w_same > 0.0f && w_cross > 0.0f)
                                  ? (2.0f * fminf(w_same, w_cross) / (w_same + w_cross + 1e-6f))
                                  : 0.0f;
                float step_uncert = clampf_safe(0.5f * best_dist2 + 0.35f * bimodal_u - 0.15f * margin, 0.02f, 1.5f);

                if ((rp.freeze_mask & 2u) == 0u) {
                    float lr = rp.plasticity_lr * rp.mod_vec[3] * (law == LAW_CONSOLIDATE ? 1.8f : 1.0f);
                    if (half_id == 0u) {
                        float cur_nz = __half2float(S.node_z_h[next_node * GF_DIM + d16]);
                        float upd = clampf_safe((1.0f - lr) * cur_nz + lr * z_next_d, -2.0f, 2.0f);
                        S.node_z_h[next_node * GF_DIM + d16] = __float2half(upd);
                    }
                    if (lane == 0u) {
                        float elig = S.node_elig[next_node];
                        S.node_elig[next_node] = clampf_safe(0.92f * elig + 0.08f * salience, 0.01f, 2.0f);
                        S.node_fatigue[cur_node] = clampf_safe(S.node_fatigue[cur_node] + 0.02f, 0.0f, 0.90f);
                        S.node_fatigue[next_node] = clampf_safe(S.node_fatigue[next_node] * 0.97f, 0.0f, 0.90f);
                    }
                }
                if (lane == 0u) loc_plast++;

                h_carry_d = clampf_safe(0.70f * h_carry_d + 0.20f * z_next_d + 0.10f * z_hist_d, -2.0f, 2.0f);
                z_ctx_d   = z_next_d;
                energy      = clampf_safe(0.96f * energy + 0.04f * (0.78f + 0.22f * salience - 0.12f * rp.mod_vec[1]), 0.10f, 1.50f);
                uncertainty = clampf_safe(0.60f * uncertainty + 0.40f * step_uncert, 0.01f, 1.50f);
                salience    = clampf_safe(0.85f * salience + 0.15f * (0.5f + 0.5f * rp.mod_vec[5] * uncertainty), 0.10f, 1.50f);

                // 6. Next frontier, cross-shard, convergence, weak-fork
                if (lane == 0u && (next_node / GF_TILE_NODES) != (cur_node / GF_TILE_NODES)) {
                    loc_xshard++;
                }

                uint32_t prev_fr = 0xFFFFFFFFu;
                if (lane == 0u) {
                    prev_fr = atomicExch(&S.node_last_fr[next_node], f);
                }
                prev_fr = __shfl_sync(0xFFFFFFFFu, prev_fr, 0);
                if (prev_fr != 0xFFFFFFFFu && prev_fr != f && prev_fr < MF && S.fr_u32[5u * MF + prev_fr] != 0u) {
                    float diff = z_next_d - S.fr_z_ctx[prev_fr * GF_DIM + d16];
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
                    uint32_t sp_slot = MF;
                    if (lane == 0u) {
                        sp_slot = atomicAdd(&S.q_meta->spare_alloc, 1u);
                    }
                    sp_slot = __shfl_sync(0xFFFFFFFFu, sp_slot, 0);
                    if (sp_slot < MF) {
                        if (half_id == 0u) {
                            float sign = ((d16 & 1u) == 0u) ? 0.12f : -0.12f;
                            S.fr_z_ctx[sp_slot * GF_DIM + d16]   = clampf_safe(z_next_d + sign, -2.0f, 2.0f);
                            S.fr_h_carry[sp_slot * GF_DIM + d16] = h_carry_d;
                        }
                        uint32_t ok_enq = 0u;
                        if (lane == 0u) {
                            uint32_t new_tid = atomicAdd(&S.q_meta->next_traj_id, 1u);
                            S.fr_u32[0u * MF + sp_slot] = new_tid;
                            S.fr_u32[1u * MF + sp_slot] = new_act_id;
                            S.fr_u32[2u * MF + sp_slot] = next_node;
                            S.fr_u32[3u * MF + sp_slot] = next_time;
                            S.fr_u32[4u * MF + sp_slot] = LAW_EXPLORE_FORK;
                            S.fr_u32[5u * MF + sp_slot] = 2u;
                            S.fr_u32[6u * MF + sp_slot] = 0u;
                            S.fr_u32[7u * MF + sp_slot] = 0u;
                            S.fr_f32[0u * MF + sp_slot] = energy * 0.70f;
                            S.fr_f32[1u * MF + sp_slot] = uncertainty * 1.15f;
                            S.fr_f32[2u * MF + sp_slot] = 1.25f;
                            S.fr_f32[3u * MF + sp_slot] = salience;
                            uint32_t q_pos = atomicAdd(&S.q_meta->q_out_tail[LAW_EXPLORE_FORK], 1u);
                            if (q_pos < P.q_cap) {
                                q_out[LAW_EXPLORE_FORK * P.q_cap + q_pos] = sp_slot;
                                loc_forks++;
                                ok_enq = 1u;
                            } else {
                                S.fr_u32[5u * MF + sp_slot] = 0u;
                                loc_defer++;
                            }
                        }
                        if (__shfl_sync(0xFFFFFFFFu, ok_enq, 0) != 0u) {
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

            uint32_t next_law = ((steps_done & 15u) == 0u) ? (S.node_law[cur_node] & 3u) : law;
            if (half_id == 0u) {
                S.fr_z_ctx[f_off + d16]   = z_ctx_d;
                S.fr_h_carry[f_off + d16] = h_carry_d;
            }
            if (lane == 0u) {
                S.fr_u32[1u * MF + f] = head_act_id;
                S.fr_u32[2u * MF + f] = cur_node;
                S.fr_u32[3u * MF + f] = logical_time;
                S.fr_u32[4u * MF + f] = next_law;
                S.fr_u32[5u * MF + f] = status;
                S.fr_u32[6u * MF + f] = branch_budget;
                S.fr_u32[7u * MF + f] = steps_done;

                S.fr_f32[0u * MF + f] = energy;
                S.fr_f32[1u * MF + f] = uncertainty;
                S.fr_f32[2u * MF + f] = cadence_dt;
                S.fr_f32[3u * MF + f] = salience;

                if (status != 0u) {
                    uint32_t q_pos = atomicAdd(&S.q_meta->q_out_tail[next_law], 1u);
                    if (q_pos < P.q_cap) {
                        q_out[next_law * P.q_cap + q_pos] = f;
                    } else {
                        loc_defer++;
                    }
                }
                if (q_steps > 0u) {
                    atomicAdd(&S.counters[CNT_TRANSITIONS], q_steps);
                }
            }
        }
    }

    if (lane == 0u) {
        if (loc_acts > 0u)      atomicAdd(&S.counters[CNT_ACTIVATIONS], loc_acts);
        if (loc_geom > 0u)      atomicAdd(&S.counters[CNT_GEOM_PRED],   loc_geom);
        if (loc_soft > 0u)      atomicAdd(&S.counters[CNT_SOFT_RES],    loc_soft);
        if (loc_hist > 0u)      atomicAdd(&S.counters[CNT_HIST_ATTN],   loc_hist);
        if (loc_plast > 0u)     atomicAdd(&S.counters[CNT_PLASTICITY],  loc_plast);
        if (loc_forks > 0u)     atomicAdd(&S.counters[CNT_WEAK_FORKS],  loc_forks);
        if (loc_conv > 0u)      atomicAdd(&S.counters[CNT_CONVERGENCE], loc_conv);
        if (loc_unmatched > 0u) atomicAdd(&S.counters[CNT_UNMATCHED],   loc_unmatched);
        if (loc_struct > 0u)    atomicAdd(&S.counters[CNT_STRUCT_CMT],  loc_struct);
        if (loc_xshard > 0u)    atomicAdd(&S.counters[CNT_CROSS_SHARD], loc_xshard);
        if (loc_defer > 0u)     atomicAdd(&S.counters[CNT_DEFERRED],    loc_defer);
    }
}

// ============================================================================
// Queue Swap Kernel (1 thread, runs between batched waves on GPU)
// ============================================================================
__global__ void design_a_swap_queues(KernelParams P, QueueMeta* q_meta) {
    uint32_t total_out = 0u;
    for (uint32_t s = 0u; s < 4u; ++s) {
        uint32_t sz = q_meta->q_out_tail[s];
        if (sz > P.q_cap) sz = P.q_cap;
        q_meta->q_in_size[s] = sz;
        q_meta->q_in_head[s] = 0u;
        q_meta->q_out_tail[s] = 0u;
        total_out += sz;
    }
    if (total_out > 0u) {
        q_meta->physical_waves += 1u;
    }
}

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
    FixtureConfig cfg;
    int device_id = 0;
    parse_cli(argc, argv, cfg, device_id);

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "ERROR: No CUDA device found.\n");
        return 1;
    }
    if (device_id < 0 || device_id >= dev_count) device_id = 0;
    CUDA_CHECK(cudaSetDevice(device_id));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    // Build identical common fixture
    cfg.max_act_log = next_pow2(std::max(cfg.max_act_log, cfg.num_nodes * GF_HIST_SLOTS * 2u));
    CommonFixture fx = build_common_fixture(cfg);

    const uint32_t N = cfg.num_nodes;
    const uint32_t F = cfg.num_frontiers;
    const uint32_t sprout_cap = std::min(std::max(N / 8u, 256u), 4096u);
    const uint32_t total_nodes = N + sprout_cap;
    const uint32_t max_frontiers = F * 2u;
    const uint32_t q_cap = next_pow2(max_frontiers * 2u);

    // Prepare host FP16 geometry & SoA frontier staging buffers
    std::vector<__half> h_node_z_h(size_t(total_nodes) * GF_DIM, __float2half(0.0f));
    for (size_t i = 0; i < fx.node_z.size(); ++i) h_node_z_h[i] = __float2half(fx.node_z[i]);

    std::vector<uint32_t> h_node_dst(size_t(total_nodes) * GF_K_EDGES, 0u);
    std::memcpy(h_node_dst.data(), fx.node_edge_dst.data(), fx.node_edge_dst.size() * sizeof(uint32_t));

    std::vector<__half> h_node_w_h(size_t(total_nodes) * GF_K_EDGES, __float2half(0.0f));
    for (size_t i = 0; i < fx.node_edge_w.size(); ++i) h_node_w_h[i] = __float2half(fx.node_edge_w[i]);

    std::vector<__half> h_node_dz_h(size_t(total_nodes) * GF_K_EDGES * GF_DIM, __float2half(0.0f));
    for (size_t i = 0; i < fx.node_edge_dz.size(); ++i) h_node_dz_h[i] = __float2half(fx.node_edge_dz[i]);

    std::vector<uint32_t> h_node_hist(size_t(total_nodes) * GF_HIST_SLOTS, 0u);
    std::memcpy(h_node_hist.data(), fx.node_hist_act.data(), fx.node_hist_act.size() * sizeof(uint32_t));

    std::vector<uint32_t> h_node_law(total_nodes, 0u);
    std::memcpy(h_node_law.data(), fx.node_law.data(), N * sizeof(uint32_t));

    std::vector<uint32_t> h_node_reg(total_nodes, 0u);
    std::memcpy(h_node_reg.data(), fx.node_region.data(), N * sizeof(uint32_t));

    std::vector<float> h_node_elig(total_nodes, 0.25f);
    std::memcpy(h_node_elig.data(), fx.node_elig.data(), N * sizeof(float));

    std::vector<float> h_node_fat(total_nodes, 0.05f);
    std::memcpy(h_node_fat.data(), fx.node_fatigue.data(), N * sizeof(float));

    std::vector<uint32_t> h_fr_u32(size_t(8u) * max_frontiers, 0u);
    std::vector<float>    h_fr_f32(size_t(4u) * max_frontiers, 0.0f);
    std::vector<float>    h_fr_z(size_t(max_frontiers) * GF_DIM, 0.0f);
    std::vector<float>    h_fr_h(size_t(max_frontiers) * GF_DIM, 0.0f);
    std::vector<uint32_t> h_qA(size_t(4u) * q_cap, 0u);

    QueueMeta h_qm{};
    for (uint32_t f = 0; f < F; ++f) {
        const auto& fr = fx.init_frontiers[f];
        h_fr_u32[0u * max_frontiers + f] = fr.traj_id;
        h_fr_u32[1u * max_frontiers + f] = fr.head_act_id;
        h_fr_u32[2u * max_frontiers + f] = fr.cur_node_id;
        h_fr_u32[3u * max_frontiers + f] = fr.logical_time;
        h_fr_u32[4u * max_frontiers + f] = fr.law_class;
        h_fr_u32[5u * max_frontiers + f] = fr.status;
        h_fr_u32[6u * max_frontiers + f] = fr.branch_budget;
        h_fr_u32[7u * max_frontiers + f] = fr.steps_done;

        h_fr_f32[0u * max_frontiers + f] = fr.energy;
        h_fr_f32[1u * max_frontiers + f] = fr.uncertainty;
        h_fr_f32[2u * max_frontiers + f] = fr.cadence_dt;
        h_fr_f32[3u * max_frontiers + f] = fr.salience;

        for (uint32_t d = 0; d < GF_DIM; ++d) {
            h_fr_z[f * GF_DIM + d] = fr.z_ctx[d];
            h_fr_h[f * GF_DIM + d] = fr.h_carry[d];
        }

        uint32_t shard = fr.law_class & 3u;
        uint32_t pos = h_qm.q_in_size[shard]++;
        h_qA[shard * q_cap + pos] = f;
    }
    h_qm.act_counter    = fx.init_act_count;
    h_qm.sprout_counter = 0u;
    h_qm.spare_alloc    = F;
    h_qm.next_traj_id   = F + 1u;
    h_qm.physical_waves = 0u;

    // Allocate device memory
    DeviceState d_S{};
    RegionParams* d_regions = nullptr;
    uint32_t* d_qA = nullptr;
    uint32_t* d_qB = nullptr;

    size_t sz_regions   = GF_NUM_REGIONS * sizeof(RegionParams);
    size_t sz_node_z_h  = h_node_z_h.size() * sizeof(__half);
    size_t sz_node_dst  = h_node_dst.size() * sizeof(uint32_t);
    size_t sz_node_w_h  = h_node_w_h.size() * sizeof(__half);
    size_t sz_node_dz_h = h_node_dz_h.size() * sizeof(__half);
    size_t sz_node_hist = h_node_hist.size() * sizeof(uint32_t);
    size_t sz_node_hcur = size_t(total_nodes) * sizeof(uint32_t);
    size_t sz_node_law  = size_t(total_nodes) * sizeof(uint32_t);
    size_t sz_node_reg  = size_t(total_nodes) * sizeof(uint32_t);
    size_t sz_node_elig = size_t(total_nodes) * sizeof(float);
    size_t sz_node_fat  = size_t(total_nodes) * sizeof(float);
    size_t sz_node_last = size_t(total_nodes) * sizeof(uint32_t);
    size_t sz_act_log   = size_t(cfg.max_act_log) * sizeof(CausalActRecord);
    size_t sz_fr_u32    = h_fr_u32.size() * sizeof(uint32_t);
    size_t sz_fr_f32    = h_fr_f32.size() * sizeof(float);
    size_t sz_fr_z      = h_fr_z.size() * sizeof(float);
    size_t sz_fr_h      = h_fr_h.size() * sizeof(float);
    size_t sz_queue     = h_qA.size() * sizeof(uint32_t);
    size_t sz_qmeta     = sizeof(QueueMeta);
    size_t sz_counters  = CNT_TOTAL * sizeof(uint32_t);

    CUDA_CHECK(cudaMalloc(&d_regions, sz_regions));
    CUDA_CHECK(cudaMalloc(&d_S.node_z_h, sz_node_z_h));
    CUDA_CHECK(cudaMalloc(&d_S.node_edge_dst, sz_node_dst));
    CUDA_CHECK(cudaMalloc(&d_S.node_edge_w_h, sz_node_w_h));
    CUDA_CHECK(cudaMalloc(&d_S.node_edge_dz_h, sz_node_dz_h));
    CUDA_CHECK(cudaMalloc(&d_S.node_hist_act, sz_node_hist));
    CUDA_CHECK(cudaMalloc(&d_S.node_hist_cur, sz_node_hcur));
    CUDA_CHECK(cudaMalloc(&d_S.node_law, sz_node_law));
    CUDA_CHECK(cudaMalloc(&d_S.node_region, sz_node_reg));
    CUDA_CHECK(cudaMalloc(&d_S.node_elig, sz_node_elig));
    CUDA_CHECK(cudaMalloc(&d_S.node_fatigue, sz_node_fat));
    CUDA_CHECK(cudaMalloc(&d_S.node_last_fr, sz_node_last));
    CUDA_CHECK(cudaMalloc(&d_S.act_log, sz_act_log));
    CUDA_CHECK(cudaMalloc(&d_S.fr_u32, sz_fr_u32));
    CUDA_CHECK(cudaMalloc(&d_S.fr_f32, sz_fr_f32));
    CUDA_CHECK(cudaMalloc(&d_S.fr_z_ctx, sz_fr_z));
    CUDA_CHECK(cudaMalloc(&d_S.fr_h_carry, sz_fr_h));
    CUDA_CHECK(cudaMalloc(&d_qA, sz_queue));
    CUDA_CHECK(cudaMalloc(&d_qB, sz_queue));
    CUDA_CHECK(cudaMalloc(&d_S.q_meta, sz_qmeta));
    CUDA_CHECK(cudaMalloc(&d_S.counters, sz_counters));
    d_S.regions = d_regions;

    // Upload initial state
    CUDA_CHECK(cudaMemcpy(d_regions, fx.regions.data(), sz_regions, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.node_z_h, h_node_z_h.data(), sz_node_z_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.node_edge_dst, h_node_dst.data(), sz_node_dst, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.node_edge_w_h, h_node_w_h.data(), sz_node_w_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.node_edge_dz_h, h_node_dz_h.data(), sz_node_dz_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.node_hist_act, h_node_hist.data(), sz_node_hist, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_S.node_hist_cur, 0, sz_node_hcur));
    CUDA_CHECK(cudaMemcpy(d_S.node_law, h_node_law.data(), sz_node_law, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.node_region, h_node_reg.data(), sz_node_reg, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.node_elig, h_node_elig.data(), sz_node_elig, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.node_fatigue, h_node_fat.data(), sz_node_fat, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_S.node_last_fr, 0xFF, sz_node_last));
    CUDA_CHECK(cudaMemset(d_S.act_log, 0, sz_act_log));
    CUDA_CHECK(cudaMemcpy(d_S.act_log, fx.init_acts.data(), fx.init_acts.size() * sizeof(CausalActRecord), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.fr_u32, h_fr_u32.data(), sz_fr_u32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.fr_f32, h_fr_f32.data(), sz_fr_f32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.fr_z_ctx, h_fr_z.data(), sz_fr_z, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S.fr_h_carry, h_fr_h.data(), sz_fr_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qA, h_qA.data(), sz_queue, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_qB, 0, sz_queue));
    CUDA_CHECK(cudaMemcpy(d_S.q_meta, &h_qm, sz_qmeta, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_S.counters, 0, sz_counters));

    uint64_t h2d_bytes = sz_regions + sz_node_z_h + sz_node_dst + sz_node_w_h + sz_node_dz_h
                       + sz_node_hist + sz_node_law + sz_node_reg + sz_node_elig + sz_node_fat
                       + fx.init_acts.size() * sizeof(CausalActRecord)
                       + sz_fr_u32 + sz_fr_f32 + sz_fr_z + sz_fr_h + sz_queue + sz_qmeta;

    // Configure worker grid
    const uint32_t block_size = 128u; // 4 warps per block
    uint32_t num_workers = 0u;
    uint32_t grid_blocks = 0u;
    if (cfg.mapping_mode == 0) {
        num_workers = std::min(max_frontiers, 32768u);
        num_workers = ((num_workers + block_size - 1u) / block_size) * block_size;
        grid_blocks = num_workers / block_size;
    } else {
        num_workers = std::min(max_frontiers, 2048u);
        uint32_t total_threads = num_workers * 32u;
        grid_blocks = (total_threads + block_size - 1u) / block_size;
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

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    uint64_t totals[CNT_TOTAL] = {0};
    uint32_t batch_cnt[CNT_TOTAL] = {0};
    uint64_t kernel_launches = 0;
    uint64_t host_syncs = 0;
    double   host_wait_ms = 0.0;
    bool     q_flip = false;

    uint32_t waves_per_batch = 8u;
    if (!cfg.free_run_silence) {
        uint64_t est_per_wave = uint64_t(F) * uint64_t(cfg.steps_per_quantum);
        uint64_t est_waves = (cfg.target_transitions + est_per_wave - 1u) / std::max<uint64_t>(1u, est_per_wave);
        waves_per_batch = static_cast<uint32_t>(std::max<uint64_t>(1u, std::min<uint64_t>(8u, est_waves)));
    }

    auto t_start = std::chrono::steady_clock::now();

    while (true) {
        if (!cfg.free_run_silence) {
            if (totals[CNT_TRANSITIONS] >= cfg.target_transitions) break;
            uint64_t rem = cfg.target_transitions - totals[CNT_TRANSITIONS];
            kp.target_transitions = static_cast<uint32_t>(std::min<uint64_t>(rem, 0xFFFFFFFFULL));
        } else {
            double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            if (elapsed_ms >= double(cfg.free_run_ms)) break;
        }

        CUDA_CHECK(cudaMemsetAsync(d_S.counters, 0, sz_counters, stream));

        for (uint32_t w = 0; w < waves_per_batch; ++w) {
            const uint32_t* qIn  = q_flip ? d_qB : d_qA;
            uint32_t*       qOut = q_flip ? d_qA : d_qB;

            if (cfg.mapping_mode == 0) {
                design_a_step_lane<<<grid_blocks, block_size, 0, stream>>>(kp, d_S, qIn, qOut);
            } else {
                design_a_step_warp<<<grid_blocks, block_size, 0, stream>>>(kp, d_S, qIn, qOut);
            }
            kernel_launches++;

            design_a_swap_queues<<<1, 1, 0, stream>>>(kp, d_S.q_meta);
            kernel_launches++;

            q_flip = !q_flip;
        }

        CUDA_CHECK(cudaMemcpyAsync(batch_cnt, d_S.counters, sz_counters, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&h_qm, d_S.q_meta, sz_qmeta, cudaMemcpyDeviceToHost, stream));

        auto tw0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto tw1 = std::chrono::steady_clock::now();
        host_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        host_syncs++;

        for (uint32_t c = 0; c < CNT_TOTAL; ++c) totals[c] += batch_cnt[c];

        uint32_t active_q = h_qm.q_in_size[0] + h_qm.q_in_size[1] + h_qm.q_in_size[2] + h_qm.q_in_size[3];
        if (active_q == 0u) break;
    }

    auto t_end = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    // Read back frontier status, energy, z_ctx, and sampled CausalActRecords for health check
    CUDA_CHECK(cudaMemcpy(h_fr_u32.data(), d_S.fr_u32, sz_fr_u32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fr_f32.data(), d_S.fr_f32, sz_fr_f32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fr_z.data(), d_S.fr_z_ctx, sz_fr_z, cudaMemcpyDeviceToHost));

    bool finite_ok = true;
    bool causal_links_ok = true;

    double sum_energy = 0.0;
    uint32_t active_cnt = 0;
    for (uint32_t f = 0; f < max_frontiers; ++f) {
        if (h_fr_u32[5u * max_frontiers + f] != 0u) {
            float e = h_fr_f32[0u * max_frontiers + f];
            if (!std::isfinite(e)) finite_ok = false;
            sum_energy += e;
            active_cnt++;
            for (uint32_t d = 0; d < GF_DIM; ++d) {
                if (!std::isfinite(h_fr_z[f * GF_DIM + d])) finite_ok = false;
            }
        }
    }
    double mean_energy_end = (active_cnt > 0) ? (sum_energy / double(active_cnt)) : 0.0;

    uint32_t total_acts_written = h_qm.act_counter;
    uint32_t published_new = (total_acts_written > fx.init_act_count) ? (total_acts_written - fx.init_act_count) : 0u;
    uint32_t sample_n = std::min<uint32_t>(published_new, 4096u);
    double sum_pred_norm = 0.0;

    if (sample_n > 0u) {
        // Copy contiguous tail slice(s) from ring buffer
        uint32_t mask = cfg.max_act_log - 1u;
        uint32_t start_slot = (total_acts_written - sample_n) & mask;
        std::vector<CausalActRecord> h_sample(sample_n);
        uint32_t first_chunk = std::min(sample_n, cfg.max_act_log - start_slot);
        CUDA_CHECK(cudaMemcpy(h_sample.data(), d_S.act_log + start_slot,
                              first_chunk * sizeof(CausalActRecord), cudaMemcpyDeviceToHost));
        if (first_chunk < sample_n) {
            CUDA_CHECK(cudaMemcpy(h_sample.data() + first_chunk, d_S.act_log,
                                  (sample_n - first_chunk) * sizeof(CausalActRecord), cudaMemcpyDeviceToHost));
        }
        for (uint32_t i = 0; i < sample_n; ++i) {
            const auto& r = h_sample[i];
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
    }
    double mean_pred_norm = (sample_n > 0) ? (sum_pred_norm / double(sample_n)) : 0.0;

    uint64_t d2h_bytes = host_syncs * (sz_counters + sz_qmeta)
                       + sz_fr_u32 + sz_fr_f32 + sz_fr_z + size_t(sample_n) * sizeof(CausalActRecord);

    double bytes_per_trans =
        double(GF_DIM * sizeof(__half)) * 2.0 + double(sizeof(RegionParams))
        + double(GF_K_EDGES) * double(sizeof(uint32_t) + sizeof(__half) + GF_DIM * sizeof(__half) + sizeof(float))
        + 2.0 * double(GF_DIM * sizeof(__half) + sizeof(float))
        + 6.0 * double(sizeof(CausalActRecord) + sizeof(uint32_t))
        + double(sizeof(CausalActRecord) + sizeof(uint32_t))
        + double(2u * GF_DIM * sizeof(__half) + 4u * sizeof(float))
        + (2.0 * double(sizeof(FrontierRecord))) / double(cfg.steps_per_quantum);

    BenchmarkMetrics m;
    m.design               = "A_trajectory_simt";
    m.backend              = "cuda";
    m.device_name          = prop.name;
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
    m.physical_waves       = h_qm.physical_waves;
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

    // Cleanup
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_regions));
    CUDA_CHECK(cudaFree(d_S.node_z_h));
    CUDA_CHECK(cudaFree(d_S.node_edge_dst));
    CUDA_CHECK(cudaFree(d_S.node_edge_w_h));
    CUDA_CHECK(cudaFree(d_S.node_edge_dz_h));
    CUDA_CHECK(cudaFree(d_S.node_hist_act));
    CUDA_CHECK(cudaFree(d_S.node_hist_cur));
    CUDA_CHECK(cudaFree(d_S.node_law));
    CUDA_CHECK(cudaFree(d_S.node_region));
    CUDA_CHECK(cudaFree(d_S.node_elig));
    CUDA_CHECK(cudaFree(d_S.node_fatigue));
    CUDA_CHECK(cudaFree(d_S.node_last_fr));
    CUDA_CHECK(cudaFree(d_S.act_log));
    CUDA_CHECK(cudaFree(d_S.fr_u32));
    CUDA_CHECK(cudaFree(d_S.fr_f32));
    CUDA_CHECK(cudaFree(d_S.fr_z_ctx));
    CUDA_CHECK(cudaFree(d_S.fr_h_carry));
    CUDA_CHECK(cudaFree(d_qA));
    CUDA_CHECK(cudaFree(d_qB));
    CUDA_CHECK(cudaFree(d_S.q_meta));
    CUDA_CHECK(cudaFree(d_S.counters));
    return 0;
}
