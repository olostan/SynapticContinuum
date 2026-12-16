// ============================================================================
// SO-19 Design C: Vectorized Population / Dataflow Medium (Bulk GPU-Native)
// NVIDIA CUDA Prototype (Pure SoA + FP16 Geometry + Law Bucketing + CUDA Graph)
// ============================================================================
// Compile:
//   nvcc -std=c++17 -O3 -arch=sm_86 \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src/gpu_first \
//     experiments/EXP-0012-regenerative-computational-media/src/gpu_first/proto_c_cuda.cu \
//     -o /tmp/proto_c_cuda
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

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _err = (call);                                            \
        if (_err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n",                    \
                         __FILE__, __LINE__, cudaGetErrorString(_err));       \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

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

struct DeviceStats {
    unsigned long long transitions_completed;
    unsigned long long activations_published;
    unsigned long long geom_predict_ops;
    unsigned long long soft_resolve_ops;
    unsigned long long hist_attn_ops;
    unsigned long long plasticity_ops;
    unsigned long long weak_forks_spawned;
    unsigned long long convergences;
    unsigned long long unmatched_gaps;
    unsigned long long structural_commits;
    unsigned long long cross_shard_msgs;
    unsigned long long deferred_or_rejected;
    unsigned long long physical_waves;
    unsigned long long _pad0;
};

struct LaunchParams {
    uint32_t num_nodes;
    uint32_t cap;
    uint32_t max_act_log;
    uint32_t target_transitions;
    uint32_t free_run_silence;
};

// Pure SoA frontier buffer layout (44 planes, stride = cap, cap multiple of 32 -> 128B aligned)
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
static constexpr uint32_t SOA_PLANES   = 44u;
static constexpr uint32_t INTER_PLANES = 23u;

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ uint32_t soa_u32(const uint32_t* __restrict__ buf, uint32_t plane, uint32_t idx, uint32_t cap) {
    return buf[size_t(plane) * cap + idx];
}

__device__ __forceinline__ float soa_f32(const uint32_t* __restrict__ buf, uint32_t plane, uint32_t idx, uint32_t cap) {
    return __uint_as_float(buf[size_t(plane) * cap + idx]);
}

__device__ __forceinline__ void soa_set_u32(uint32_t* __restrict__ buf, uint32_t plane, uint32_t idx, uint32_t cap, uint32_t v) {
    buf[size_t(plane) * cap + idx] = v;
}

__device__ __forceinline__ void soa_set_f32(uint32_t* __restrict__ buf, uint32_t plane, uint32_t idx, uint32_t cap, float v) {
    buf[size_t(plane) * cap + idx] = __float_as_uint(v);
}

// Warp-aggregated atomic reservation (up to 32x fewer global atomics)
__device__ __forceinline__ uint32_t warp_atomic_reserve(uint32_t* counter, bool pred, uint32_t& lane_rank) {
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
    uint32_t lane = threadIdx.x & 31u;
    lane_rank = __popc(mask & ((1u << lane) - 1u));
    uint32_t total = __popc(mask);
    if (total == 0u) return 0u;
    int leader = __ffs(mask) - 1;
    uint32_t base = 0u;
    if (int(lane) == leader) {
        base = atomicAdd(counter, total);
    }
    return __shfl_sync(0xFFFFFFFFu, base, leader);
}

__device__ __forceinline__ void warp_stat_add(unsigned long long* stat, uint32_t val) {
    uint32_t total = val;
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 16);
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 8);
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 4);
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 1);
    if ((threadIdx.x & 31u) == 0u && total > 0u) {
        atomicAdd(stat, (unsigned long long)total);
    }
}

// Vectorized 2x128-bit load of 16 FP16 values (32-byte L2 sector) into FP32 array
__device__ __forceinline__ void load_vec16_fp16(const uint4* __restrict__ ptr, uint32_t vec_idx, float out[16]) {
    uint4 a = ptr[size_t(vec_idx) * 2u + 0u];
    uint4 b = ptr[size_t(vec_idx) * 2u + 1u];
    const __half2* ha = reinterpret_cast<const __half2*>(&a);
    const __half2* hb = reinterpret_cast<const __half2*>(&b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __half22float2(ha[i]);
        out[i * 2 + 0] = fa.x;
        out[i * 2 + 1] = fa.y;
        float2 fb = __half22float2(hb[i]);
        out[8 + i * 2 + 0] = fb.x;
        out[8 + i * 2 + 1] = fb.y;
    }
}

__device__ __forceinline__ void store_vec16_fp16(uint4* __restrict__ ptr, uint32_t vec_idx, const float in[16]) {
    uint4 a, b;
    __half2* ha = reinterpret_cast<__half2*>(&a);
    __half2* hb = reinterpret_cast<__half2*>(&b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ha[i] = __float22half2_rn(make_float2(in[i * 2 + 0], in[i * 2 + 1]));
        hb[i] = __float22half2_rn(make_float2(in[8 + i * 2 + 0], in[8 + i * 2 + 1]));
    }
    ptr[size_t(vec_idx) * 2u + 0u] = a;
    ptr[size_t(vec_idx) * 2u + 1u] = b;
}

// ============================================================================
// Compaction Pass 1: Warp-Aggregated Law-Class Counting
// ============================================================================
__global__ void k_c_bucket_count(
    const uint32_t* __restrict__ frontiers_a,
    DeviceControl* __restrict__ ctrl,
    LaunchParams lp)
{
    if (ctrl->done_flag != 0u) return;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n_act = umin(ctrl->next_active_count, lp.cap);
    bool live = false;
    uint32_t law = 0u;
    if (tid < n_act) {
        uint32_t st = soa_u32(frontiers_a, 5u, tid, lp.cap);
        if (st != 0u) {
            live = true;
            law = soa_u32(frontiers_a, 4u, tid, lp.cap) & 3u;
        }
    }
    uint32_t lane = threadIdx.x & 31u;
    #pragma unroll
    for (uint32_t l = 0u; l < 4u; ++l) {
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, live && law == l);
        uint32_t cnt = __popc(mask);
        if (lane == 0u && cnt > 0u) {
            atomicAdd(&ctrl->bucket_count[l], cnt);
        }
    }
}

// ============================================================================
// Compaction Pass 2: Single-Thread Exclusive Prefix Sum & Budget Gate
// ============================================================================
__global__ void k_c_bucket_prefix(
    DeviceControl* __restrict__ ctrl,
    DeviceStats* __restrict__ stats,
    LaunchParams lp)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    if (ctrl->done_flag != 0u) {
        ctrl->compacted_count = 0u;
        ctrl->step_limit = 0u;
        return;
    }

    uint32_t n_act = umin(ctrl->next_active_count, lp.cap);
    ctrl->prev_active_count = n_act;

    uint32_t c0 = ctrl->bucket_count[0];
    uint32_t c1 = ctrl->bucket_count[1];
    uint32_t c2 = ctrl->bucket_count[2];
    uint32_t c3 = ctrl->bucket_count[3];
    ctrl->bucket_count[0] = 0u;
    ctrl->bucket_count[1] = 0u;
    ctrl->bucket_count[2] = 0u;
    ctrl->bucket_count[3] = 0u;

    ctrl->bucket_offset[0] = 0u;
    ctrl->bucket_offset[1] = c0;
    ctrl->bucket_offset[2] = c0 + c1;
    ctrl->bucket_offset[3] = c0 + c1 + c2;

    ctrl->bucket_cursor[0] = ctrl->bucket_offset[0];
    ctrl->bucket_cursor[1] = ctrl->bucket_offset[1];
    ctrl->bucket_cursor[2] = ctrl->bucket_offset[2];
    ctrl->bucket_cursor[3] = ctrl->bucket_offset[3];

    uint32_t total = c0 + c1 + c2 + c3;
    ctrl->compacted_count = total;
    ctrl->next_active_count = total;

    if (lp.free_run_silence == 0u) {
        unsigned long long done = stats->transitions_completed;
        if (done >= (unsigned long long)lp.target_transitions || total == 0u) {
            ctrl->done_flag = 1u;
            ctrl->step_limit = 0u;
            return;
        }
        unsigned long long rem = (unsigned long long)lp.target_transitions - done;
        ctrl->step_limit = ((unsigned long long)total > rem) ? uint32_t(rem) : total;
    } else {
        ctrl->step_limit = total;
    }

    if (ctrl->step_limit > 0u) {
        stats->physical_waves += 1ull;
    }
}

// ============================================================================
// Compaction Pass 3: Warp-Aggregated Law-Grouped SoA Scatter (A -> B)
// ============================================================================
__global__ void k_c_bucket_scatter(
    const uint32_t* __restrict__ frontiers_a,
    uint32_t* __restrict__ frontiers_b,
    DeviceControl* __restrict__ ctrl,
    LaunchParams lp)
{
    if (ctrl->done_flag != 0u) return;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n_act = ctrl->prev_active_count;
    bool live = false;
    uint32_t law = 0u;
    if (tid < n_act) {
        uint32_t st = soa_u32(frontiers_a, 5u, tid, lp.cap);
        if (st != 0u) {
            live = true;
            law = soa_u32(frontiers_a, 4u, tid, lp.cap) & 3u;
        }
    }

    uint32_t dst = 0u;
    #pragma unroll
    for (uint32_t l = 0u; l < 4u; ++l) {
        uint32_t rank = 0u;
        bool match = (live && law == l);
        uint32_t base = warp_atomic_reserve(&ctrl->bucket_cursor[l], match, rank);
        if (match) dst = base + rank;
    }

    if (live && dst < lp.cap) {
        #pragma unroll 4
        for (uint32_t p = 0u; p < SOA_PLANES; ++p) {
            frontiers_b[size_t(p) * lp.cap + dst] = frontiers_a[size_t(p) * lp.cap + tid];
        }
    }
}

// ============================================================================
// Shared Stage 1 Device Function (used by --mapping 0 Stage 1 & --mapping 1 Fused)
// ============================================================================
struct Stage1Out {
    uint32_t next_node;
    uint32_t best_edge;
    uint32_t unmatched;
    uint32_t nb0;
    uint32_t nb1;
    float    best_dist2;
    float    resolve_conf;
    float    z_next[16];
};

__device__ __forceinline__ Stage1Out run_stage1_dev(
    uint32_t idx,
    uint32_t cap,
    uint32_t num_nodes,
    uint32_t cur_node,
    uint32_t ltime,
    uint32_t law,
    const uint32_t* __restrict__     frontiers_b,
    const uint4* __restrict__        node_z_u4,
    const uint32_t* __restrict__     node_edge_dst,
    float* __restrict__              node_edge_w,
    uint4* __restrict__              node_edge_dz_u4,
    const uint32_t* __restrict__     node_region,
    const float* __restrict__        node_elig,
    const float* __restrict__        node_fatigue,
    const RegionParams* __restrict__ regions)
{
    Stage1Out out;
    uint32_t region = node_region[cur_node];
    RegionParams rp = regions[region];

    float z_ctx[16];
    float h_carry[16];
    float z_node[16];
    #pragma unroll
    for (uint32_t d = 0u; d < 16u; ++d) {
        z_ctx[d]   = soa_f32(frontiers_b, 12u + d, idx, cap);
        h_carry[d] = soa_f32(frontiers_b, 28u + d, idx, cap);
    }
    load_vec16_fp16(node_z_u4, cur_node, z_node);

    float gain    = rp.mod_vec[0];
    float inhibit = rp.mod_vec[1];
    float tempo   = rp.mod_vec[2];
    float nov     = rp.mod_vec[5];

    float norm2 = 0.0f;
    if (law == LAW_FAST_PRED) {
        float a = clampf(0.35f * tempo, 0.10f, 0.65f);
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            float v = (1.0f - a) * z_ctx[d] + a * (z_node[d] + 0.65f * gain * h_carry[d]);
            out.z_next[d] = v;
            norm2 += v * v;
        }
    } else if (law == LAW_HIST_ASSOC) {
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            float v = 0.55f * z_ctx[d] + 0.25f * z_node[d]
                    + 0.30f * gain * h_carry[d]
                    - 0.08f * inhibit * z_ctx[(d + 1u) & 15u];
            out.z_next[d] = v;
            norm2 += v * v;
        }
    } else if (law == LAW_EXPLORE_FORK) {
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            float v = 0.60f * z_ctx[d] + 0.25f * z_node[d]
                    + 0.35f * (gain + nov) * h_carry[(d + 3u) & 15u]
                    - 0.12f * h_carry[(d + 11u) & 15u];
            out.z_next[d] = v;
            norm2 += v * v;
        }
    } else {
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            float v = 0.72f * z_ctx[d] + 0.22f * z_node[d]
                    + 0.14f * (gain - 0.5f * inhibit) * h_carry[d];
            out.z_next[d] = v;
            norm2 += v * v;
        }
    }

    float norm = sqrtf(norm2 + 1e-6f);
    float target_norm = clampf(norm, 0.70f, 1.65f);
    float scale = target_norm / norm;
    #pragma unroll
    for (uint32_t d = 0u; d < 16u; ++d) {
        out.z_next[d] *= scale;
    }

    // Soft candidate resolution: 8 outgoing edges + 2 geometric neighbors
    float best_score = -1e30f;
    float best_d2 = 1e30f;
    uint32_t best_node = cur_node;
    uint32_t best_edge = 0u;
    float worst_w = 1e30f;
    uint32_t worst_edge = 0u;
    float sum_exp = 0.0f;
    float best_exp = 0.0f;

    uint32_t edge_base = cur_node * GF_K_EDGES;
    for (uint32_t e = 0u; e < GF_K_EDGES; ++e) {
        uint32_t dst = node_edge_dst[edge_base + e];
        float w      = node_edge_w[edge_base + e];
        if (w < worst_w) { worst_w = w; worst_edge = e; }

        float z_dst[16];
        float dz[16];
        load_vec16_fp16(node_z_u4, dst, z_dst);
        load_vec16_fp16(node_edge_dz_u4, edge_base + e, dz);

        float d2 = 0.0f;
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            float pred_t = 0.60f * z_dst[d] + 0.40f * (z_node[d] + dz[d]);
            float diff = out.z_next[d] - pred_t;
            d2 += diff * diff;
        }

        float sc = -d2 + 0.22f * logf(fmaxf(w, 0.05f))
                 + 0.14f * node_elig[dst] - 0.18f * node_fatigue[dst];
        float ex = __expf(clampf(sc, -12.0f, 4.0f));
        sum_exp += ex;
        if (sc > best_score) {
            best_score = sc;
            best_d2 = d2;
            best_node = dst;
            best_edge = e;
            best_exp = ex;
        }
    }

    uint32_t tile_base = (cur_node / GF_TILE_NODES) * GF_TILE_NODES;
    uint32_t tile_len  = umin(GF_TILE_NODES, num_nodes - tile_base);
    uint32_t local_off = cur_node - tile_base;
    uint32_t nb0 = tile_base + ((local_off + 1u + (ltime & 7u)) % tile_len);
    uint32_t nb1 = tile_base + ((local_off + tile_len - 1u - ((ltime >> 3u) & 7u)) % tile_len);
    out.nb0 = nb0;
    out.nb1 = nb1;

    uint32_t nbs[2] = { nb0, nb1 };
    #pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        uint32_t nb = nbs[k];
        float z_nb[16];
        load_vec16_fp16(node_z_u4, nb, z_nb);
        float d2 = 0.0f;
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            float diff = out.z_next[d] - z_nb[d];
            d2 += diff * diff;
        }
        float sc = -d2 - 0.08f + 0.10f * node_elig[nb] - 0.15f * node_fatigue[nb];
        float ex = __expf(clampf(sc, -12.0f, 4.0f));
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

    if (out.unmatched != 0u && rp.freeze_mask == 0u) {
        float dz_cur[16];
        load_vec16_fp16(node_edge_dz_u4, edge_base + worst_edge, dz_cur);
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            dz_cur[d] = 0.75f * dz_cur[d] + 0.25f * (out.z_next[d] - z_node[d]);
        }
        store_vec16_fp16(node_edge_dz_u4, edge_base + worst_edge, dz_cur);
        node_edge_w[edge_base + worst_edge] = clampf(worst_w + 0.05f, 0.1f, 2.0f);
    }

    return out;
}

// ============================================================================
// Stage 1 Kernel (--mapping 0): Predict + Resolve -> Dense Intermediate Packet
// ============================================================================
__global__ void k_c_bucket_and_predict_resolve(
    const uint32_t* __restrict__     frontiers_b,
    uint32_t* __restrict__           inter_buf,
    const uint4* __restrict__        node_z_u4,
    const uint32_t* __restrict__     node_edge_dst,
    float* __restrict__              node_edge_w,
    uint4* __restrict__              node_edge_dz_u4,
    const uint32_t* __restrict__     node_region,
    const float* __restrict__        node_elig,
    const float* __restrict__        node_fatigue,
    const RegionParams* __restrict__ regions,
    const DeviceControl* __restrict__ ctrl,
    DeviceStats* __restrict__        stats,
    LaunchParams lp)
{
    if (ctrl->done_flag != 0u) return;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (idx < ctrl->step_limit);
    uint32_t unmatched_hit = 0u;

    if (active) {
        uint32_t cur_node = soa_u32(frontiers_b, 2u, idx, lp.cap);
        uint32_t ltime    = soa_u32(frontiers_b, 3u, idx, lp.cap);
        uint32_t law      = soa_u32(frontiers_b, 4u, idx, lp.cap) & 3u;

        Stage1Out s1 = run_stage1_dev(
            idx, lp.cap, lp.num_nodes, cur_node, ltime, law,
            frontiers_b, node_z_u4, node_edge_dst, node_edge_w, node_edge_dz_u4,
            node_region, node_elig, node_fatigue, regions);

        unmatched_hit = s1.unmatched;

        soa_set_u32(inter_buf, 0u, idx, lp.cap, s1.next_node);
        soa_set_u32(inter_buf, 1u, idx, lp.cap, s1.best_edge);
        soa_set_u32(inter_buf, 2u, idx, lp.cap, s1.unmatched);
        soa_set_f32(inter_buf, 3u, idx, lp.cap, s1.best_dist2);
        soa_set_f32(inter_buf, 4u, idx, lp.cap, s1.resolve_conf);
        soa_set_u32(inter_buf, 5u, idx, lp.cap, s1.nb0);
        soa_set_u32(inter_buf, 6u, idx, lp.cap, s1.nb1);
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            soa_set_f32(inter_buf, 7u + d, idx, lp.cap, s1.z_next[d]);
        }
    }

    uint32_t act_u = active ? 1u : 0u;
    warp_stat_add(&stats->geom_predict_ops, act_u);
    warp_stat_add(&stats->soft_resolve_ops, act_u);
    warp_stat_add(&stats->unmatched_gaps, unmatched_hit);
    warp_stat_add(&stats->structural_commits, unmatched_hit);
}

// ============================================================================
// Shared Stage 2 Device Function (used by --mapping 0 Stage 2 & --mapping 1 Fused)
// ============================================================================
__device__ __forceinline__ void run_stage2_dev(
    uint32_t idx,
    bool active,
    bool copy_only,
    const Stage1Out& s1,
    const uint32_t* __restrict__     frontiers_b,
    uint32_t* __restrict__           frontiers_a,
    uint32_t* __restrict__           node_hist_act,
    const uint32_t* __restrict__     node_law,
    const uint32_t* __restrict__     node_region,
    float* __restrict__              node_edge_w,
    float* __restrict__              node_elig,
    float* __restrict__              node_fatigue,
    const RegionParams* __restrict__ regions,
    CausalActRecord* __restrict__    act_log,
    DeviceControl* __restrict__      ctrl,
    DeviceStats* __restrict__        stats,
    LaunchParams lp)
{
    uint32_t cap = lp.cap;

    if (copy_only) {
        #pragma unroll 4
        for (uint32_t p = 0u; p < SOA_PLANES; ++p) {
            frontiers_a[size_t(p) * cap + idx] = frontiers_b[size_t(p) * cap + idx];
        }
    }

    uint32_t act_rank = 0u;
    uint32_t act_base = warp_atomic_reserve(&ctrl->act_write_cursor, active, act_rank);

    uint32_t cross_shard = 0u;
    uint32_t converged_hit = 0u;
    bool want_fork = false;

    uint32_t traj_id = 0u, head_act = 0u, cur_node = 0u, ltime = 0u;
    uint32_t law = 0u, status = 0u, bbudget = 0u, steps = 0u;
    float energy = 0.0f, unc = 0.0f, dt = 1.0f, sal = 0.5f;
    float new_energy = 0.0f, new_unc = 0.0f;
    uint32_t new_act_id = 0u;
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

        uint32_t region = node_region[s1.next_node];
        RegionParams rp = regions[region];

        // 1. Batched Historical Associative Attention: 4 exact-node + 2 neighbor histories
        uint32_t hist_slots[6];
        uint32_t hbase = s1.next_node * GF_HIST_SLOTS;
        hist_slots[0] = node_hist_act[hbase + 0u];
        hist_slots[1] = node_hist_act[hbase + 1u];
        hist_slots[2] = node_hist_act[hbase + 2u];
        hist_slots[3] = node_hist_act[hbase + 3u];
        hist_slots[4] = node_hist_act[s1.nb0 * GF_HIST_SLOTS + 0u];
        hist_slots[5] = node_hist_act[s1.nb1 * GF_HIST_SLOTS + 0u];

        uint32_t seen_act[6];
        uint32_t seen_par[6];
        float weights[6];
        float logits[6];
        float y_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float h_assoc[16];
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) h_assoc[d] = 0.0f;

        float max_logit = -1e30f;
        float sim_scale = (law == LAW_HIST_ASSOC) ? 2.2f : 1.5f;

        for (uint32_t s = 0u; s < 6u; ++s) {
            uint32_t ridx = hist_slots[s] % lp.max_act_log;
            const CausalActRecord& rec = act_log[ridx];
            uint32_t aid = rec.act_id;
            uint32_t pid = rec.parent_act_id;
            seen_act[s] = aid;
            seen_par[s] = pid;

            // Shared-ancestry deduplication
            float dedup = 1.0f;
            if (aid == head_act) dedup *= 0.35f;
            for (uint32_t prev = 0u; prev < s; ++prev) {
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
            #pragma unroll
            for (uint32_t d = 0u; d < 16u; ++d) {
                sim += s1.z_next[d] * rec.z_act[d];
            }

            if (s < 4u && rec.traj_id != traj_id && sim > 0.92f && (rec.logical_time + 4u >= ltime)) {
                converged_hit = 1u;
            }

            float lg = (dedup > 0.0f)
                ? (sim * sim_scale * cross_fac + 0.35f * rec.credit_weight + logf(dedup))
                : -20.0f;
            logits[s] = lg;
            max_logit = fmaxf(max_logit, lg);
        }

        float sum_w = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 6u; ++s) {
            float w = __expf(clampf(logits[s] - max_logit, -20.0f, 0.0f));
            weights[s] = w;
            sum_w += w;
        }
        float inv_w = 1.0f / (sum_w + 1e-6f);
        for (uint32_t s = 0u; s < 6u; ++s) {
            float wn = weights[s] * inv_w;
            uint32_t ridx = hist_slots[s] % lp.max_act_log;
            const CausalActRecord& rec = act_log[ridx];
            #pragma unroll
            for (uint32_t o = 0u; o < 4u; ++o) {
                y_acc[o] += wn * rec.y_pred[o];
            }
            #pragma unroll
            for (uint32_t d = 0u; d < 16u; ++d) {
                h_assoc[d] += wn * rec.z_act[d];
            }
        }

        // 2. FP32 Plasticity & Modulation Update
        float lr = rp.plasticity_lr * rp.mod_vec[3] * ((law == LAW_CONSOLIDATE) ? 1.8f : 1.0f);
        if (s1.best_edge < GF_K_EDGES && rp.freeze_mask == 0u) {
            uint32_t eidx = cur_node * GF_K_EDGES + s1.best_edge;
            float w_old = node_edge_w[eidx];
            node_edge_w[eidx] = clampf(w_old + lr * (s1.resolve_conf - 0.35f), 0.1f, 2.0f);
        }
        float elig_new = clampf(0.92f * node_elig[s1.next_node] + 0.08f * s1.resolve_conf, 0.05f, 1.5f);
        float fat_new  = clampf(0.94f * node_fatigue[s1.next_node] + 0.06f * energy, 0.0f, 1.0f);
        node_elig[s1.next_node]    = elig_new;
        node_fatigue[s1.next_node] = fat_new;

        float decay = (status == 2u) ? 0.90f : (0.965f - 0.035f * fat_new);
        new_energy = clampf(
            energy * decay + 0.045f * rp.mod_vec[0] * (0.5f + s1.resolve_conf)
            + (s1.unmatched != 0u ? 0.04f : 0.0f),
            0.05f, 1.5f);
        new_unc = clampf(0.70f * unc + 0.30f * (1.0f - s1.resolve_conf), 0.02f, 1.0f);

        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            float hc = soa_f32(frontiers_b, 28u + d, idx, cap);
            h_new[d] = tanhf(0.65f * hc + 0.35f * h_assoc[d]);
        }

        // 3. Lock-Free Append-Only CausalActRecord Publication
        uint32_t slot_raw = act_base + act_rank;
        new_act_id = slot_raw + 1u;
        uint32_t ring_idx = slot_raw % lp.max_act_log;

        CausalActRecord rec_out;
        rec_out.act_id        = new_act_id;
        rec_out.parent_act_id = head_act;
        rec_out.orig_node_id  = s1.next_node;
        rec_out.traj_id       = traj_id;
        rec_out.logical_time  = ltime + 1u;
        rec_out.flags         = (s1.unmatched != 0u ? 2u : 0u)
                              | (status == 2u ? 4u : 0u)
                              | (converged_hit != 0u ? 8u : 0u);
        rec_out.credit_weight = clampf(s1.resolve_conf * new_energy, 0.05f, 2.0f);
        rec_out.energy_snap   = new_energy;
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) rec_out.z_act[d]  = s1.z_next[d];
        #pragma unroll
        for (uint32_t o = 0u; o < 4u;  ++o) rec_out.y_pred[o] = tanhf(y_acc[o]);
        #pragma unroll
        for (uint32_t m = 0u; m < 6u;  ++m) rec_out.m_snap[m] = rp.mod_vec[m];
        rec_out._pad[0] = 0u;
        rec_out._pad[1] = 0u;

        act_log[ring_idx] = rec_out;
        node_hist_act[hbase + (new_act_id & (GF_HIST_SLOTS - 1u))] = ring_idx;

        // 4. Cross-Shard Accounting
        if ((cur_node / GF_TILE_NODES) != (s1.next_node / GF_TILE_NODES)) {
            cross_shard = 1u;
        }

        // 5. Dynamic Law-Class Transition & Weak-Fork Decision
        uint32_t next_law = (s1.unmatched != 0u) ? LAW_EXPLORE_FORK
                          : (((steps & 3u) == 3u) ? (node_law[s1.next_node] & 3u) : law);

        want_fork = (bbudget > 0u) && (law == LAW_EXPLORE_FORK || s1.unmatched != 0u)
                 && (new_unc > 0.30f) && (new_energy > 0.40f) && (((ltime + idx) & 7u) == 0u);

        uint32_t next_bbudget = bbudget;
        if (want_fork && next_bbudget > 0u) next_bbudget -= 1u;
        else if (status == 1u && law == LAW_CONSOLIDATE && ((steps & 15u) == 15u) && next_bbudget < 2u) {
            next_bbudget += 1u;
        }

        uint32_t next_status = status;
        if (status == 2u && (converged_hit != 0u || new_energy < 0.22f)) {
            next_status = 0u;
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
        soa_set_f32(frontiers_a, 11u, idx, cap, clampf(0.8f * sal + 0.2f * s1.resolve_conf, 0.1f, 1.5f));
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            soa_set_f32(frontiers_a, 12u + d, idx, cap, s1.z_next[d]);
            soa_set_f32(frontiers_a, 28u + d, idx, cap, h_new[d]);
        }
    }

    // 7. Warp-Aggregated Weak-Fork Append into Dense Active Pool
    uint32_t fork_rank = 0u;
    uint32_t fork_base = warp_atomic_reserve(&ctrl->next_active_count, want_fork, fork_rank);
    uint32_t tid_rank  = 0u;
    uint32_t tid_base  = warp_atomic_reserve(&ctrl->next_traj_id, want_fork, tid_rank);

    uint32_t fork_ok = 0u;
    uint32_t fork_rej = 0u;
    if (want_fork) {
        uint32_t fslot = fork_base + fork_rank;
        if (fslot < cap) {
            fork_ok = 1u;
            soa_set_u32(frontiers_a, 0u,  fslot, cap, tid_base + tid_rank);
            soa_set_u32(frontiers_a, 1u,  fslot, cap, new_act_id);
            soa_set_u32(frontiers_a, 2u,  fslot, cap, s1.nb0);
            soa_set_u32(frontiers_a, 3u,  fslot, cap, ltime + 1u);
            soa_set_u32(frontiers_a, 4u,  fslot, cap, LAW_EXPLORE_FORK);
            soa_set_u32(frontiers_a, 5u,  fslot, cap, 2u);
            soa_set_u32(frontiers_a, 6u,  fslot, cap, 0u);
            soa_set_u32(frontiers_a, 7u,  fslot, cap, 0u);
            soa_set_f32(frontiers_a, 8u,  fslot, cap, new_energy * 0.65f);
            soa_set_f32(frontiers_a, 9u,  fslot, cap, clampf(new_unc + 0.15f, 0.1f, 1.0f));
            soa_set_f32(frontiers_a, 10u, fslot, cap, 1.25f);
            soa_set_f32(frontiers_a, 11u, fslot, cap, sal * 0.8f);
            #pragma unroll
            for (uint32_t d = 0u; d < 16u; ++d) {
                float pert = ((d & 1u) == 0u ? 0.12f : -0.12f);
                soa_set_f32(frontiers_a, 12u + d, fslot, cap, s1.z_next[d] + pert);
                soa_set_f32(frontiers_a, 28u + d, fslot, cap, h_new[(d + 1u) & 15u]);
            }
        } else {
            fork_rej = 1u;
        }
    }

    uint32_t act_u = active ? 1u : 0u;
    warp_stat_add(&stats->transitions_completed, act_u);
    warp_stat_add(&stats->activations_published, act_u);
    warp_stat_add(&stats->hist_attn_ops, act_u);
    warp_stat_add(&stats->plasticity_ops, act_u);
    warp_stat_add(&stats->weak_forks_spawned, fork_ok);
    warp_stat_add(&stats->deferred_or_rejected, fork_rej);
    warp_stat_add(&stats->convergences, converged_hit);
    warp_stat_add(&stats->cross_shard_msgs, cross_shard);
}

// ============================================================================
// Stage 2 Kernel (--mapping 0): Hist Attn + Append + Plasticity + Fork
// ============================================================================
__global__ void k_c_hist_attn_append_plasticity_fork(
    const uint32_t* __restrict__     frontiers_b,
    uint32_t* __restrict__           frontiers_a,
    const uint32_t* __restrict__     inter_buf,
    uint32_t* __restrict__           node_hist_act,
    const uint32_t* __restrict__     node_law,
    const uint32_t* __restrict__     node_region,
    float* __restrict__              node_edge_w,
    float* __restrict__              node_elig,
    float* __restrict__              node_fatigue,
    const RegionParams* __restrict__ regions,
    CausalActRecord* __restrict__    act_log,
    DeviceControl* __restrict__      ctrl,
    DeviceStats* __restrict__        stats,
    LaunchParams lp)
{
    if (ctrl->done_flag != 0u) return;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t comp = ctrl->compacted_count;
    uint32_t step_lim = ctrl->step_limit;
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
        #pragma unroll
        for (uint32_t d = 0u; d < 16u; ++d) {
            s1.z_next[d] = soa_f32(inter_buf, 7u + d, idx, lp.cap);
        }
    }

    run_stage2_dev(idx, active, copy_only, s1,
                   frontiers_b, frontiers_a, node_hist_act, node_law, node_region,
                   node_edge_w, node_elig, node_fatigue, regions, act_log, ctrl, stats, lp);
}

// ============================================================================
// Fused Bulk SoA Kernel (--mapping 1): Stage 1 + Stage 2 Register-Resident!
// ============================================================================
__global__ void k_c_fused_bulk_step(
    const uint32_t* __restrict__     frontiers_b,
    uint32_t* __restrict__           frontiers_a,
    const uint4* __restrict__        node_z_u4,
    const uint32_t* __restrict__     node_edge_dst,
    float* __restrict__              node_edge_w,
    uint4* __restrict__              node_edge_dz_u4,
    uint32_t* __restrict__           node_hist_act,
    const uint32_t* __restrict__     node_law,
    const uint32_t* __restrict__     node_region,
    float* __restrict__              node_elig,
    float* __restrict__              node_fatigue,
    const RegionParams* __restrict__ regions,
    CausalActRecord* __restrict__    act_log,
    DeviceControl* __restrict__      ctrl,
    DeviceStats* __restrict__        stats,
    LaunchParams lp)
{
    if (ctrl->done_flag != 0u) return;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t comp = ctrl->compacted_count;
    uint32_t step_lim = ctrl->step_limit;
    bool active = (idx < step_lim);
    bool copy_only = (!active && idx < comp);

    Stage1Out s1;
    uint32_t unmatched_hit = 0u;
    if (active) {
        uint32_t cur_node = soa_u32(frontiers_b, 2u, idx, lp.cap);
        uint32_t ltime    = soa_u32(frontiers_b, 3u, idx, lp.cap);
        uint32_t law      = soa_u32(frontiers_b, 4u, idx, lp.cap) & 3u;

        s1 = run_stage1_dev(
            idx, lp.cap, lp.num_nodes, cur_node, ltime, law,
            frontiers_b, node_z_u4, node_edge_dst, node_edge_w, node_edge_dz_u4,
            node_region, node_elig, node_fatigue, regions);
        unmatched_hit = s1.unmatched;
    }

    uint32_t act_u = active ? 1u : 0u;
    warp_stat_add(&stats->geom_predict_ops, act_u);
    warp_stat_add(&stats->soft_resolve_ops, act_u);
    warp_stat_add(&stats->unmatched_gaps, unmatched_hit);
    warp_stat_add(&stats->structural_commits, unmatched_hit);

    run_stage2_dev(idx, active, copy_only, s1,
                   frontiers_b, frontiers_a, node_hist_act, node_law, node_region,
                   node_edge_w, node_elig, node_fatigue, regions, act_log, ctrl, stats, lp);
}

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
    FixtureConfig cfg;
    int device_id = 0;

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
            }
        }
        else if (arg == "--seed")        cfg.seed = next_u32();
    }

    CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    cfg.max_act_log = std::max(cfg.max_act_log, cfg.num_nodes * GF_HIST_SLOTS * 2u);
    CommonFixture fx = build_common_fixture(cfg);

    uint32_t cap = std::max(cfg.num_frontiers * 2u, 1024u);
    cap = (cap + 31u) & ~31u;

    // Prepare host buffers
    std::vector<uint32_t> h_fa(size_t(SOA_PLANES) * cap, 0u);
    pack_frontiers_soa(fx.init_frontiers, h_fa.data(), cap);

    std::vector<__half> h_node_z(fx.node_z.size());
    for (size_t i = 0; i < fx.node_z.size(); ++i) h_node_z[i] = __float2half(fx.node_z[i]);
    std::vector<__half> h_edge_dz(fx.node_edge_dz.size());
    for (size_t i = 0; i < fx.node_edge_dz.size(); ++i) h_edge_dz[i] = __float2half(fx.node_edge_dz[i]);

    // Allocate device memory
    size_t sz_frontiers = size_t(SOA_PLANES) * cap * sizeof(uint32_t);
    size_t sz_inter     = size_t(INTER_PLANES) * cap * sizeof(uint32_t);
    size_t sz_node_z    = h_node_z.size() * sizeof(__half);
    size_t sz_edge_dst  = fx.node_edge_dst.size() * sizeof(uint32_t);
    size_t sz_edge_w    = fx.node_edge_w.size() * sizeof(float);
    size_t sz_edge_dz   = h_edge_dz.size() * sizeof(__half);
    size_t sz_hist_act  = fx.node_hist_act.size() * sizeof(uint32_t);
    size_t sz_node_law  = fx.node_law.size() * sizeof(uint32_t);
    size_t sz_node_reg  = fx.node_region.size() * sizeof(uint32_t);
    size_t sz_node_elig = fx.node_elig.size() * sizeof(float);
    size_t sz_node_fat  = fx.node_fatigue.size() * sizeof(float);
    size_t sz_regions   = fx.regions.size() * sizeof(RegionParams);
    size_t sz_act_log   = size_t(cfg.max_act_log) * sizeof(CausalActRecord);

    uint32_t *d_fa = nullptr, *d_fb = nullptr, *d_inter = nullptr;
    uint4    *d_node_z = nullptr, *d_edge_dz = nullptr;
    uint32_t *d_edge_dst = nullptr, *d_hist_act = nullptr, *d_node_law = nullptr, *d_node_reg = nullptr;
    float    *d_edge_w = nullptr, *d_elig = nullptr, *d_fat = nullptr;
    RegionParams    *d_regions = nullptr;
    CausalActRecord *d_act_log = nullptr;
    DeviceControl   *d_ctrl = nullptr;
    DeviceStats     *d_stats = nullptr;

    CUDA_CHECK(cudaMalloc(&d_fa,       sz_frontiers));
    CUDA_CHECK(cudaMalloc(&d_fb,       sz_frontiers));
    CUDA_CHECK(cudaMalloc(&d_inter,    sz_inter));
    CUDA_CHECK(cudaMalloc(&d_node_z,   sz_node_z));
    CUDA_CHECK(cudaMalloc(&d_edge_dst, sz_edge_dst));
    CUDA_CHECK(cudaMalloc(&d_edge_w,   sz_edge_w));
    CUDA_CHECK(cudaMalloc(&d_edge_dz,  sz_edge_dz));
    CUDA_CHECK(cudaMalloc(&d_hist_act, sz_hist_act));
    CUDA_CHECK(cudaMalloc(&d_node_law, sz_node_law));
    CUDA_CHECK(cudaMalloc(&d_node_reg, sz_node_reg));
    CUDA_CHECK(cudaMalloc(&d_elig,     sz_node_elig));
    CUDA_CHECK(cudaMalloc(&d_fat,      sz_node_fat));
    CUDA_CHECK(cudaMalloc(&d_regions,  sz_regions));
    CUDA_CHECK(cudaMalloc(&d_act_log,  sz_act_log));
    CUDA_CHECK(cudaMalloc(&d_ctrl,     sizeof(DeviceControl)));
    CUDA_CHECK(cudaMalloc(&d_stats,    sizeof(DeviceStats)));

    // Upload initial state
    CUDA_CHECK(cudaMemcpy(d_fa,       h_fa.data(),             sz_frontiers, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_fb,       0,                       sz_frontiers));
    CUDA_CHECK(cudaMemset(d_inter,    0,                       sz_inter));
    CUDA_CHECK(cudaMemcpy(d_node_z,   h_node_z.data(),         sz_node_z,    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edge_dst, fx.node_edge_dst.data(), sz_edge_dst,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edge_w,   fx.node_edge_w.data(),   sz_edge_w,    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edge_dz,  h_edge_dz.data(),        sz_edge_dz,   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist_act, fx.node_hist_act.data(), sz_hist_act,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_node_law, fx.node_law.data(),      sz_node_law,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_node_reg, fx.node_region.data(),   sz_node_reg,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_elig,     fx.node_elig.data(),     sz_node_elig, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fat,      fx.node_fatigue.data(),  sz_node_fat,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_regions,  fx.regions.data(),       sz_regions,   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_act_log,  fx.init_acts.data(),     fx.init_acts.size() * sizeof(CausalActRecord), cudaMemcpyHostToDevice));

    DeviceControl h_ctrl{};
    h_ctrl.next_active_count = cfg.num_frontiers;
    h_ctrl.act_write_cursor  = fx.init_act_count;
    h_ctrl.next_traj_id      = cfg.num_frontiers + 1u;
    DeviceStats h_stats{};
    CUDA_CHECK(cudaMemcpy(d_ctrl,  &h_ctrl,  sizeof(DeviceControl), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_stats, &h_stats, sizeof(DeviceStats),   cudaMemcpyHostToDevice));

    const uint64_t init_h2d_bytes =
        sz_frontiers + sz_node_z + sz_edge_dst + sz_edge_w + sz_edge_dz +
        sz_hist_act + sz_node_law + sz_node_reg + sz_node_elig + sz_node_fat +
        sz_regions + fx.init_acts.size() * sizeof(CausalActRecord) +
        sizeof(DeviceControl) + sizeof(DeviceStats);

    LaunchParams lp{};
    lp.num_nodes          = cfg.num_nodes;
    lp.cap                = cap;
    lp.max_act_log        = cfg.max_act_log;
    lp.target_transitions = cfg.target_transitions;
    lp.free_run_silence   = cfg.free_run_silence ? 1u : 0u;

    const uint32_t block_sz = 256u;
    const uint32_t grid_sz  = (cap + block_sz - 1u) / block_sz;
    const uint32_t kernels_per_wave = (cfg.mapping_mode == 0) ? 5u : 4u;

    // Capture all Q = steps_per_quantum waves into a single cudaGraphExec_t (zero host count decisions!)
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (uint32_t w = 0; w < cfg.steps_per_quantum; ++w) {
        k_c_bucket_count<<<grid_sz, block_sz, 0, stream>>>(d_fa, d_ctrl, lp);
        k_c_bucket_prefix<<<1, 32, 0, stream>>>(d_ctrl, d_stats, lp);
        k_c_bucket_scatter<<<grid_sz, block_sz, 0, stream>>>(d_fa, d_fb, d_ctrl, lp);
        if (cfg.mapping_mode == 0) {
            k_c_bucket_and_predict_resolve<<<grid_sz, block_sz, 0, stream>>>(
                d_fb, d_inter, d_node_z, d_edge_dst, d_edge_w, d_edge_dz,
                d_node_reg, d_elig, d_fat, d_regions, d_ctrl, d_stats, lp);
            k_c_hist_attn_append_plasticity_fork<<<grid_sz, block_sz, 0, stream>>>(
                d_fb, d_fa, d_inter, d_hist_act, d_node_law, d_node_reg,
                d_edge_w, d_elig, d_fat, d_regions, d_act_log, d_ctrl, d_stats, lp);
        } else {
            k_c_fused_bulk_step<<<grid_sz, block_sz, 0, stream>>>(
                d_fb, d_fa, d_node_z, d_edge_dst, d_edge_w, d_edge_dz,
                d_hist_act, d_node_law, d_node_reg, d_elig, d_fat, d_regions,
                d_act_log, d_ctrl, d_stats, lp);
        }
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 12000
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
#else
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
#endif

    uint64_t kernel_launches = 0;
    uint64_t host_syncs = 0;
    uint64_t d2h_bytes = 0;
    double   host_wait_ms = 0.0;

    auto t0 = std::chrono::steady_clock::now();

    if (!cfg.free_run_silence) {
        while (h_ctrl.done_flag == 0u && h_stats.transitions_completed < cfg.target_transitions) {
            uint64_t rem = (cfg.target_transitions > h_stats.transitions_completed)
                         ? (cfg.target_transitions - h_stats.transitions_completed) : 0u;
            uint64_t est_per_q = uint64_t(std::max(1u, cfg.num_frontiers)) * cfg.steps_per_quantum;
            uint64_t q_batch = std::max<uint64_t>(1u, std::min<uint64_t>(32u, (rem + est_per_q - 1u) / est_per_q));

            for (uint64_t q = 0; q < q_batch; ++q) {
                CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
                kernel_launches += uint64_t(cfg.steps_per_quantum) * kernels_per_wave;
            }

            auto w0 = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            auto w1 = std::chrono::steady_clock::now();
            host_wait_ms += std::chrono::duration<double, std::milli>(w1 - w0).count();
            host_syncs++;

            CUDA_CHECK(cudaMemcpy(&h_ctrl,  d_ctrl,  sizeof(DeviceControl), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_stats, d_stats, sizeof(DeviceStats),   cudaMemcpyDeviceToHost));
            d2h_bytes += sizeof(DeviceControl) + sizeof(DeviceStats);
            if (h_stats.transitions_completed == 0u) break;
        }
    } else {
        // Free-running true silence (I_ext = 0) with 2-deep event pipelining
        cudaEvent_t ev[2];
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));
        int slot = 0;
        bool has_prev = false;

        while (true) {
            double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed_ms >= double(cfg.free_run_ms)) break;

            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
            kernel_launches += uint64_t(cfg.steps_per_quantum) * kernels_per_wave;
            CUDA_CHECK(cudaEventRecord(ev[slot], stream));

            if (has_prev) {
                auto w0 = std::chrono::steady_clock::now();
                CUDA_CHECK(cudaEventSynchronize(ev[slot ^ 1]));
                auto w1 = std::chrono::steady_clock::now();
                host_wait_ms += std::chrono::duration<double, std::milli>(w1 - w0).count();
                host_syncs++;
            }
            has_prev = true;
            slot ^= 1;
        }
        auto w0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto w1 = std::chrono::steady_clock::now();
        host_wait_ms += std::chrono::duration<double, std::milli>(w1 - w0).count();
        host_syncs++;

        CUDA_CHECK(cudaEventDestroy(ev[0]));
        CUDA_CHECK(cudaEventDestroy(ev[1]));

        CUDA_CHECK(cudaMemcpy(&h_ctrl,  d_ctrl,  sizeof(DeviceControl), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_stats, d_stats, sizeof(DeviceStats),   cudaMemcpyDeviceToHost));
        d2h_bytes += sizeof(DeviceControl) + sizeof(DeviceStats);
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Post-run health & causal link verification
    CUDA_CHECK(cudaMemcpy(h_fa.data(), d_fa, sz_frontiers, cudaMemcpyDeviceToHost));
    d2h_bytes += sz_frontiers;

    uint32_t final_act = std::min(h_ctrl.next_active_count, cap);
    double energy_sum = 0.0;
    uint32_t live_cnt = 0;
    bool finite_ok = true;
    for (uint32_t i = 0; i < final_act; ++i) {
        uint32_t st = h_fa[size_t(5) * cap + i];
        if (st == 0u) continue;
        float en; std::memcpy(&en, &h_fa[size_t(8) * cap + i], sizeof(float));
        if (!std::isfinite(en)) finite_ok = false;
        energy_sum += en;
        live_cnt++;
        for (uint32_t d = 0; d < GF_DIM; ++d) {
            float zv; std::memcpy(&zv, &h_fa[size_t(12 + d) * cap + i], sizeof(float));
            if (!std::isfinite(zv)) finite_ok = false;
        }
    }

    uint32_t check_n = std::min<uint32_t>(4096u, h_ctrl.act_write_cursor);
    std::vector<CausalActRecord> h_check(check_n);
    uint32_t start_slot = (h_ctrl.act_write_cursor > check_n) ? (h_ctrl.act_write_cursor - check_n) : 0u;
    uint32_t ring_start = start_slot % cfg.max_act_log;
    uint32_t first_chunk = std::min(check_n, cfg.max_act_log - ring_start);
    if (first_chunk > 0u) {
        CUDA_CHECK(cudaMemcpy(h_check.data(), d_act_log + ring_start,
                              first_chunk * sizeof(CausalActRecord), cudaMemcpyDeviceToHost));
    }
    if (check_n > first_chunk) {
        CUDA_CHECK(cudaMemcpy(h_check.data() + first_chunk, d_act_log,
                              (check_n - first_chunk) * sizeof(CausalActRecord), cudaMemcpyDeviceToHost));
    }
    d2h_bytes += size_t(check_n) * sizeof(CausalActRecord);

    double pred_norm_sum = 0.0;
    bool causal_ok = true;
    for (uint32_t k = 0; k < check_n; ++k) {
        const auto& r = h_check[k];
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
    m.backend              = "cuda";
    m.device_name          = prop.name;
    m.mode                 = cfg.free_run_silence ? "free_run_silence" : "matched_budget";
    m.num_nodes            = cfg.num_nodes;
    m.num_frontiers        = cfg.num_frontiers;
    m.target_transitions   = cfg.free_run_silence ? 0u : cfg.target_transitions;
    m.steps_per_quantum    = cfg.steps_per_quantum;
    m.mapping_mode         = cfg.mapping_mode;

    m.wall_ms              = wall_ms;
    m.transitions_completed= h_stats.transitions_completed;
    m.activations_published= h_stats.activations_published;
    m.geom_predict_ops     = h_stats.geom_predict_ops;
    m.soft_resolve_ops     = h_stats.soft_resolve_ops;
    m.hist_attn_ops        = h_stats.hist_attn_ops;
    m.plasticity_ops       = h_stats.plasticity_ops;
    m.weak_forks_spawned   = h_stats.weak_forks_spawned;
    m.convergences         = h_stats.convergences;
    m.unmatched_gaps       = h_stats.unmatched_gaps;
    m.structural_commits   = h_stats.structural_commits;
    m.cross_shard_msgs     = h_stats.cross_shard_msgs;
    m.deferred_or_rejected = h_stats.deferred_or_rejected;

    m.physical_waves       = h_stats.physical_waves;
    m.kernel_launches      = kernel_launches;
    m.host_syncs           = host_syncs;
    m.h2d_bytes            = init_h2d_bytes;
    m.d2h_bytes            = d2h_bytes;
    m.host_wait_ms         = host_wait_ms;

    m.est_bytes_per_transition = (cfg.mapping_mode == 0) ? 2616.0 : 2448.0;
    m.mean_energy_end      = (live_cnt > 0u) ? (energy_sum / double(live_cnt)) : 0.0;
    m.mean_pred_norm       = (check_n > 0u) ? (pred_norm_sum / double(check_n)) : 0.0;
    m.finite_ok            = finite_ok;
    m.causal_links_ok      = causal_ok;

    print_metrics_json(m);

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_fa));
    CUDA_CHECK(cudaFree(d_fb));
    CUDA_CHECK(cudaFree(d_inter));
    CUDA_CHECK(cudaFree(d_node_z));
    CUDA_CHECK(cudaFree(d_edge_dst));
    CUDA_CHECK(cudaFree(d_edge_w));
    CUDA_CHECK(cudaFree(d_edge_dz));
    CUDA_CHECK(cudaFree(d_hist_act));
    CUDA_CHECK(cudaFree(d_node_law));
    CUDA_CHECK(cudaFree(d_node_reg));
    CUDA_CHECK(cudaFree(d_elig));
    CUDA_CHECK(cudaFree(d_fat));
    CUDA_CHECK(cudaFree(d_regions));
    CUDA_CHECK(cudaFree(d_act_log));
    CUDA_CHECK(cudaFree(d_ctrl));
    CUDA_CHECK(cudaFree(d_stats));
    return 0;
}
