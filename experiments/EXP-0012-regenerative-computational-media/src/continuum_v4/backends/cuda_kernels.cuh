#pragma once
// SynapticContinuum V4 — CUDA Device Helpers & Batch Kernel (sm_86).
// C5 contract: ZERO per-row/thread lease atomics and ZERO atomic instructions
// inside GPU kernels. All 256D gathers perform pure read-only slab_id,
// slab_gen, valid_len, and ActId checks.

#include "../common/v4_math_hd.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace v4 {
namespace cuda_detail {

constexpr uint32_t kBlockThreads  = 128u;
constexpr uint32_t kWarpsPerBlock = kBlockThreads / 32u;
constexpr uint32_t kNoInlineOff   = 0xFFFFFFFFu;

// Compact GPU-internal wire layout (zero change to common/v4_batch_abi.hpp).
// Strips unused 256D inline fallback vectors (8,192 B P1 + 1,024 B recent_disp)
// and appends them into a tight `inline_pool` buffer only when !has_hint() or P0.
struct CudaCompactP1Meta {
    PhysHint z_hint;
    ActId    z_act_id;
    PhysHint y_hint;
    ActId    y_act_id;
    float    dt_ms             = 0.0f;
    float    score             = 0.0f;
    uint8_t  valid             = 0;
    uint8_t  is_summary        = 0;
    uint8_t  scope_compatible  = 1;
    uint8_t  domain_compatible = 1;
    uint32_t z_inline_off      = kNoInlineOff;  // offset in floats into inline_pool
    uint32_t y_inline_off      = kNoInlineOff;  // offset in floats into inline_pool
};

struct CudaCompactContextItem {
    FrontierDesc      frontier;
    ContextSlotRef    slots[V4_F1_SLOTS];
    CudaCompactP1Meta p1_candidates[V4_P1_MAX_CANDS];
    float             p1_dt_ms[V4_P1_MAX_CANDS];
    float             a1_priming[V4_A1_SLOT_CAP];
    float             a2_rep_hab;
    float             d1_disp_offset;
    float             h_vec[V4_H_MAX_DIM];
    uint64_t          h_mask;
    uint32_t          h_dim;
    uint32_t          h_version;
    float             horizon_ms;
    uint8_t           horizon_known;
    uint8_t           has_recent_disp;
    uint16_t          reserved;
    uint32_t          model_slot_idx;
    float             recent_dt_ms;
    uint32_t          recent_disp_off;  // offset in floats into inline_pool
    // Gen-2 F2 tail metadata
    float             horizon_log_dt;
    float             horizon_fine_dt;
    uint8_t           horizon_domain_compat;
    uint8_t           frontier_scope_kind;
    uint8_t           active_rel_flags;
    uint8_t           reserved_f2;
    float             rel_summary[8];
    float             route_density[V4_DISCOVERY_ROUTE_COUNT];
};

static_assert(sizeof(CudaCompactContextItem) < 2560u, "CudaCompactContextItem should stay < 2.5 KiB");

// Block-cooperative reduction using shared memory (zero atomics).
__device__ __forceinline__ float block_reduce_sum(float val, float* warp_smem) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    if (lane == 0u) warp_smem[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < kWarpsPerBlock) ? warp_smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            w += __shfl_down_sync(0xFFFFFFFFu, w, offset);
        }
        if (lane == 0u) warp_smem[0] = w;
    }
    __syncthreads();
    return warp_smem[0];
}

__device__ __forceinline__ float block_dot(const float* a, const float* b, uint32_t n, float* warp_smem) {
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kBlockThreads) acc += a[i] * b[i];
    return block_reduce_sum(acc, warp_smem);
}

__device__ __forceinline__ bool block_all_finite_256(const float* a, float* warp_smem) {
    uint32_t bad = 0u;
    for (uint32_t i = threadIdx.x; i < V4_DIM; i += kBlockThreads) {
        if (!v4_isfinite(a[i])) bad = 1u;
    }
    return block_reduce_sum(static_cast<float>(bad), warp_smem) == 0.0f;
}

__device__ __forceinline__ DecodeStatus block_normalize_status(const float* src, float* dst, float* warp_smem) {
    uint32_t bad = 0u;
    float n2 = 0.0f;
    for (uint32_t i = threadIdx.x; i < V4_DIM; i += kBlockThreads) {
        float v = src[i];
        if (!v4_isfinite(v)) bad = 1u;
        n2 += v * v;
    }
    if (block_reduce_sum(static_cast<float>(bad), warp_smem) > 0.0f) return DecodeStatus::NONFINITE;
    float n2_sum = block_reduce_sum(n2, warp_smem);
    if (!v4_isfinite(n2_sum)) return DecodeStatus::NONFINITE;
    float norm = v4_sqrtf(n2_sum);
    if (!v4_isfinite(norm)) return DecodeStatus::NONFINITE;
    if (norm < V4_NORM_EPS) return DecodeStatus::DEGENERATE_NORM;
    float inv = 1.0f / norm;
    for (uint32_t i = threadIdx.x; i < V4_DIM; i += kBlockThreads) dst[i] = src[i] * inv;
    __syncthreads();
    return DecodeStatus::OK;
}

__device__ __forceinline__ bool block_normalize_safe(const float* src, float* dst, float* warp_smem) {
    return block_normalize_status(src, dst, warp_smem) == DecodeStatus::OK;
}

// Pure read-only C5 gather: ZERO atomics, checks slab_id, gen, valid_len, ActId.
__device__ __forceinline__ bool block_gather_readonly(const SlabDeviceView& view,
                                                      const PhysHint& hint,
                                                      const ActId& expected_id,
                                                      float* dst_256,
                                                      uint32_t* stale_flag_out,
                                                      float* warp_smem) {
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        bool ok = false;
        if (hint.has_hint() && hint.slab_id < view.n_slabs &&
            view.slab_gen && view.slab_valid_len && view.slab_act_ids && view.slab_z_fp16) {
            if (view.slab_gen[hint.slab_id] == hint.expected_gen &&
                hint.row_idx < view.slab_valid_len[hint.slab_id] &&
                hint.row_idx < view.rows_per_slab) {
                const size_t row_abs = static_cast<size_t>(hint.slab_id) * view.rows_per_slab + hint.row_idx;
                const ActId actual = view.slab_act_ids[row_abs];
                ok = expected_id.is_zero() || (actual == expected_id);
            }
        }
        warp_smem[0] = ok ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (warp_smem[0] <= 0.5f) {
        if (tid == 0u && stale_flag_out) *stale_flag_out += 1u;
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) dst_256[i] = 0.0f;
        __syncthreads();
        return false;
    }
    const size_t base = (static_cast<size_t>(hint.slab_id) * view.rows_per_slab + hint.row_idx) * V4_DIM;
    for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
        dst_256[i] = v4_f16_to_f32(view.slab_z_fp16[base + i]);
    }
    __syncthreads();
    return true;
}

__device__ __forceinline__ DecodeStatus block_decode_step_status(const float* z,
                                                                   const float* d,
                                                                   bool tangent_control,
                                                                   float* tmp,
                                                                   float* out_z,
                                                                   float* warp_smem) {
    const uint32_t tid = threadIdx.x;
    if (!block_all_finite_256(z, warp_smem) || !block_all_finite_256(d, warp_smem)) {
        return DecodeStatus::NONFINITE;
    }
    if (tangent_control) {
        float zd = block_dot(z, d, V4_DIM, warp_smem);
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) tmp[i] = d[i] - zd * z[i];
        __syncthreads();
        float tn = v4_sqrtf(block_dot(tmp, tmp, V4_DIM, warp_smem));
        if (!v4_isfinite(tn)) return DecodeStatus::NONFINITE;
        float scale = (tn > V4_TANGENT_MAX_R) ? (V4_TANGENT_MAX_R / tn) : 1.0f;
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) tmp[i] = z[i] + tmp[i] * scale;
    } else {
        float dn = v4_sqrtf(block_dot(d, d, V4_DIM, warp_smem));
        if (!v4_isfinite(dn)) return DecodeStatus::NONFINITE;
        float scale = (dn > V4_CLIP_AMBIENT_D) ? (V4_CLIP_AMBIENT_D / dn) : 1.0f;
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) tmp[i] = z[i] + d[i] * scale;
    }
    __syncthreads();
    return block_normalize_status(tmp, out_z, warp_smem);
}

__device__ __forceinline__ bool block_decode_step(const float* z,
                                                  const float* d,
                                                  bool tangent_control,
                                                  float* tmp,
                                                  float* out_z,
                                                  float* warp_smem) {
    return block_decode_step_status(z, d, tangent_control, tmp, out_z, warp_smem) == DecodeStatus::OK;
}

struct KernelShared {
    float warp[kWarpsPerBlock];
    float z[V4_DIM];
    float slot_tmp[V4_DIM];
    float y_tmp[V4_DIM];
    float d_tmp[V4_DIM];
    float f1_base[V4_F1_BASE_DIM];
    float f0[V4_F0_DIM];
    float cand_z[V4_P1_MAX_CANDS][V4_DIM];
    float uz[V4_P2_RANK];
    float vc[V4_P2_RANK];
    float g[V4_P2_RANK];
    float hm[V4_H_MAX_DIM];
    float gh[V4_P2_RANK];
    float mean[V4_DIM];
    uint32_t stale_misses;
    uint32_t nonfinite;
    uint32_t primed_mask;
    uint8_t  has_distant_slot;
    uint8_t  has_recalled_slot;
    uint8_t  cand_valid[V4_P1_MAX_CANDS];
    float    R_scores[V4_P1_MAX_CANDS];
    float    q_scores[V4_P1_MAX_CANDS];
};

// Helper to evaluate a single P1 candidate into cand_z[dst_slot] (supports both full & compact items).
template <typename P1MetaT>
__device__ __forceinline__ bool eval_p1_candidate_generic(const SlabDeviceView& slabs,
                                                          const P1MetaT& pc,
                                                          const float* z_inline,
                                                          const float* y_inline,
                                                          float p1_dt_override,
                                                          float a1_priming_val,
                                                          float a2_rep_hab,
                                                          float d1_disp_offset,
                                                          float horizon_ms,
                                                          uint8_t horizon_known,
                                                          uint32_t dst_slot,
                                                          bool tang,
                                                          const ModulationSnapshot& mod,
                                                          KernelShared& sm) {
    const uint32_t tid = threadIdx.x;
    if (!pc.valid || !pc.scope_compatible || !pc.domain_compatible || dst_slot >= V4_P1_MAX_CANDS) return false;
    bool z_ok = false;
    if (pc.z_hint.has_hint()) {
        const bool z_gathered = block_gather_readonly(slabs, pc.z_hint, pc.z_act_id, sm.slot_tmp, &sm.stale_misses, sm.warp);
        if (z_gathered) {
            z_ok = block_all_finite_256(sm.slot_tmp, sm.warp);
            if (!z_ok && tid == 0u) sm.nonfinite = 1u;
        }
    } else if (z_inline != nullptr) {
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) sm.slot_tmp[i] = z_inline[i];
        __syncthreads();
        z_ok = block_all_finite_256(sm.slot_tmp, sm.warp);
    }
    bool y_ok = false;
    if (pc.y_hint.has_hint()) {
        const bool y_gathered = block_gather_readonly(slabs, pc.y_hint, pc.y_act_id, sm.y_tmp, &sm.stale_misses, sm.warp);
        if (y_gathered) {
            y_ok = block_all_finite_256(sm.y_tmp, sm.warp);
            if (!y_ok && tid == 0u) sm.nonfinite = 1u;
        }
    } else if (y_inline != nullptr) {
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) sm.y_tmp[i] = y_inline[i];
        __syncthreads();
        y_ok = block_all_finite_256(sm.y_tmp, sm.warp);
    }
    if (!z_ok || !y_ok) return false;
    const float dt = (p1_dt_override > 0.0f) ? p1_dt_override : pc.dt_ms;
    float ratio = 1.0f;
    if (horizon_known) {
        // D-C02-004: floor cand_dt_ms >= 50ms and clamp ratio to [0.25, 2.0]
        const float safe_dt = (dt >= 50.0f) ? dt : 50.0f;
        ratio = v4_clamp(horizon_ms / safe_dt, 0.25f, 2.0f);
    }
    for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) sm.d_tmp[i] = (sm.y_tmp[i] - sm.slot_tmp[i]) * ratio;
    __syncthreads();
    const DecodeStatus ds = block_decode_step_status(
        sm.z, sm.d_tmp, tang, sm.slot_tmp, sm.cand_z[dst_slot], sm.warp);
    if (ds == DecodeStatus::NONFINITE) {
        if (tid == 0u) sm.nonfinite = 1u;
        return false;
    }
    if (ds != DecodeStatus::OK) {
        return false;
    }
    if (tid == 0u) {
        const uint8_t is_novel = (dst_slot > 0u || pc.is_summary != 0u || sm.has_distant_slot != 0u) ? 1u : 0u;
        const uint8_t is_rec   = (a1_priming_val > 0.0f || pc.is_summary != 0u) ? 1u : 0u;
        const float ctx_m = v4_ctx_mod_response(mod, is_novel, is_rec);
        sm.cand_valid[dst_slot] = 1u;
        sm.R_scores[dst_slot]   = pc.score;
        sm.q_scores[dst_slot]   = v4_t1_score(pc.score, a1_priming_val, a2_rep_hab, ctx_m, d1_disp_offset);
    }
    __syncthreads();
    return true;
}

__device__ __forceinline__ bool eval_p1_candidate(const SlabDeviceView& slabs,
                                                  const PreparedContextItem& it,
                                                  const P1CandidateItem& pc,
                                                  uint32_t pc_idx,
                                                  uint32_t dst_slot,
                                                  bool tang,
                                                  const ModulationSnapshot& mod,
                                                  KernelShared& sm) {
    return eval_p1_candidate_generic(slabs, pc, pc.z_inline, pc.y_inline,
                                     it.p1_dt_ms[pc_idx], it.a1_priming[pc_idx],
                                     it.a2_rep_hab, it.d1_disp_offset,
                                     it.horizon_ms, it.horizon_known,
                                     dst_slot, tang, mod, sm);
}

__device__ __forceinline__ bool eval_p1_candidate_compact(const SlabDeviceView& slabs,
                                                          const CudaCompactContextItem& it,
                                                          const CudaCompactP1Meta& pc,
                                                          const float* inline_pool,
                                                          uint32_t pc_idx,
                                                          uint32_t dst_slot,
                                                          bool tang,
                                                          const ModulationSnapshot& mod,
                                                          KernelShared& sm) {
    const float* zi = (inline_pool && pc.z_inline_off != kNoInlineOff) ? (inline_pool + pc.z_inline_off) : nullptr;
    const float* yi = (inline_pool && pc.y_inline_off != kNoInlineOff) ? (inline_pool + pc.y_inline_off) : nullptr;
    return eval_p1_candidate_generic(slabs, pc, zi, yi,
                                     it.p1_dt_ms[pc_idx], it.a1_priming[pc_idx],
                                     it.a2_rep_hab, it.d1_disp_offset,
                                     it.horizon_ms, it.horizon_known,
                                     dst_slot, tang, mod, sm);
}

// Inline pointer traits for templated batch kernel (zero math duplication).
template <typename ItemT> struct ItemTraits;

template <> struct ItemTraits<PreparedContextItem> {
    __device__ static __forceinline__ const float* recent_disp_ptr(const PreparedContextItem& it, const float*) {
        return it.has_recent_disp ? it.recent_disp : nullptr;
    }
    __device__ static __forceinline__ bool eval_p1(const SlabDeviceView& slabs, const PreparedContextItem& it,
                                                   const float*, uint32_t pc_idx, uint32_t dst_slot,
                                                   bool tang, const ModulationSnapshot& mod, KernelShared& sm) {
        return eval_p1_candidate(slabs, it, it.p1_candidates[pc_idx], pc_idx, dst_slot, tang, mod, sm);
    }
};

template <> struct ItemTraits<CudaCompactContextItem> {
    __device__ static __forceinline__ const float* recent_disp_ptr(const CudaCompactContextItem& it, const float* pool) {
        return (it.has_recent_disp && pool && it.recent_disp_off != kNoInlineOff)
            ? (pool + it.recent_disp_off) : nullptr;
    }
    __device__ static __forceinline__ bool eval_p1(const SlabDeviceView& slabs, const CudaCompactContextItem& it,
                                                   const float* pool, uint32_t pc_idx, uint32_t dst_slot,
                                                   bool tang, const ModulationSnapshot& mod, KernelShared& sm) {
        return eval_p1_candidate_compact(slabs, it, it.p1_candidates[pc_idx], pool, pc_idx, dst_slot, tang, mod, sm);
    }
};

// Helper to append a unique valid ActId into out.contributing_parents[0..3].
__device__ __forceinline__ void push_unique_parent(ActId parents[V4_P1_MAX_CANDS], uint32_t& count, const ActId& id) {
    if (!id.valid() || count >= V4_P1_MAX_CANDS) return;
    for (uint32_t i = 0; i < count; ++i) {
        if (parents[i] == id) return;
    }
    parents[count++] = id;
}

// Shared templated body for both full PreparedContextItem and compact wire format.
template <typename ItemT>
__device__ __forceinline__ void v4_batch_kernel_body(
    const PreparedWorkQueueDescriptor& desc,
    const SlabDeviceView& slabs,
    ActId*    out_slab_act_ids,
    uint16_t* out_slab_z_fp16,
    const ItemT* items,
    const float* inline_pool,
    const ModelWeightsPacket* models,
    uint32_t max_model_slots,
    const float* proj32_mat,
    uint8_t proj32_is_identity_scaled,
    const float* q16_mat,
    BatchOutputItem* out_items,
    uint32_t* out_eval_cands) {
    const uint32_t item_idx = blockIdx.x;
    if (item_idx >= desc.ready_count) return;
    const uint32_t tid = threadIdx.x;

    __shared__ KernelShared sm;
    if (tid == 0u) {
        sm.stale_misses      = 0u;
        sm.nonfinite         = 0u;
        sm.primed_mask       = 0u;
        sm.has_distant_slot  = 0u;
        sm.has_recalled_slot = 0u;
        if (out_eval_cands) out_eval_cands[item_idx] = 0u;
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
            sm.cand_valid[k] = 0u;
            sm.R_scores[k]   = 0.0f;
            sm.q_scores[k]   = 0.0f;
        }
    }
    for (uint32_t i = tid; i < V4_F1_BASE_DIM; i += kBlockThreads) sm.f1_base[i] = 0.0f;
    for (uint32_t i = tid; i < V4_F0_DIM; i += kBlockThreads) sm.f0[i] = 0.0f;
    __syncthreads();

    const ItemT& it = items[item_idx];
    BatchOutputItem& out = out_items[item_idx];

    if (tid == 0u) {
        out.emitted_primary    = 0u;
        out.emitted_alt        = 0u;
        out.new_status         = FrontierStatus::PARKED;
        out.nonfinite_rejected = 0u;
        out.primary_row        = V4_NO_SLOT;
        out.alt_row            = V4_NO_SLOT;
        out.primary_act_id     = ActId::zero();
        out.alt_act_id         = ActId::zero();
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
            out.contributing_parents[k] = ActId::zero();
            out.cand_scores[k] = 0.0f;
        }
        out.mode_dispersion      = 0.0f;
        out.next_due_ms          = v4_cadence_next_due_ms(desc.batch_lifetime_ms, it.frontier.branch_local_steps,
                                                          desc.cadence_c0_ms, desc.cadence_q_grant,
                                                          desc.mod.m[0], 0.0f);
        out.local_steps_after    = it.frontier.branch_local_steps;
        out.primed_used_mask     = 0u;
        out.stale_hint_misses    = 0u;
        out.selected_cand_packed = 0xFFFFFFFFu;
    }

    // 1. Gather frontier head vector z (pure read-only C5 check)
    if (!block_gather_readonly(slabs, it.frontier.head_hint, it.frontier.head_act_id,
                               sm.z, &sm.stale_misses, sm.warp)) {
        if (tid == 0u) out.stale_hint_misses = sm.stale_misses;
        return;
    }
    if (!block_all_finite_256(sm.z, sm.warp)) {
        if (tid == 0u) { out.nonfinite_rejected = 1u; out.stale_hint_misses = sm.stale_misses; }
        return;
    }

    // 2. Stream context slots (1 slot in shared memory at a time -> 1 KiB vs 12 KiB)
    const bool use_f0 = (desc.feature_law == FeatureLaw::F0);
    const float p32_scale = 2.8284271247461903f;  // sqrt(256 / 32)
    uint32_t f0_g_cnt = 0u;
    if (use_f0 && tid < V4_Q16_DIM) sm.d_tmp[tid] = 0.0f;

    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        const ContextSlotRef& sr = it.slots[s];
        if (!sr.present) continue;
        if (!block_gather_readonly(slabs, sr.hint, sr.act_id, sm.slot_tmp, &sm.stale_misses, sm.warp)) continue;
        if (!block_all_finite_256(sm.slot_tmp, sm.warp)) {
            if (tid == 0u) sm.nonfinite = 1u;
            continue;
        }
        if (tid == 0u) {
            if (sr.discovery_route == DiscoveryRoute::A1_PRIMED) sm.primed_mask |= (1u << s);
            if (sr.discovery_route == DiscoveryRoute::ANN || sr.discovery_route == DiscoveryRoute::A3_BRIDGE ||
                sr.discovery_route == DiscoveryRoute::COLD_SUMMARY || sr.discovery_route == DiscoveryRoute::A1_PRIMED) {
                sm.has_distant_slot = 1u;
            }
            if (sr.discovery_route == DiscoveryRoute::A1_PRIMED || sr.discovery_route == DiscoveryRoute::A3_BRIDGE ||
                sr.discovery_route == DiscoveryRoute::COLD_SUMMARY || sr.role == OccRole::RECALLED ||
                sr.priming_val > 0.0f) {
                sm.has_recalled_slot = 1u;
            }
        }
        if (use_f0) {
            if (tid < V4_Q16_DIM && (s < 4u || s == 6u || s == 7u || s >= 8u)) {
                float acc = 0.0f;
                const float* row = q16_mat + tid * V4_DIM;
                for (uint32_t c = 0; c < V4_DIM; ++c) acc += row[c] * sm.slot_tmp[c];
                if (s < 4u) sm.f0[s * V4_Q16_DIM + tid] = acc;
                else if (s == 6u || s == 7u) sm.f0[64u + (s - 6u) * V4_Q16_DIM + tid] = acc;
                else sm.d_tmp[tid] += acc;
            }
            if (s >= 8u && s < 12u) ++f0_g_cnt;
        } else {
            const uint32_t base = s * V4_F1_SLOT_WIDTH;
            if (tid < V4_PROJ32_DIM) {
                if (proj32_is_identity_scaled) {
                    sm.f1_base[base + tid] = sm.slot_tmp[tid] * p32_scale;
                } else {
                    float acc = 0.0f;
                    const float* row = proj32_mat + tid * V4_DIM;
                    for (uint32_t c = 0; c < V4_DIM; ++c) acc += row[c] * sm.slot_tmp[c];
                    sm.f1_base[base + tid] = acc;
                }
            }
            if (tid == 0u) {
                const bool dcompat = (sr.domain_compatible != 0u);
                const bool tk      = (sr.time_known != 0u) && dcompat;
                float slog_dt = 0.0f;
                float flag_dt = 0.0f;
                if (tk) {
                    if (sr.signed_log_dt != 0.0f || sr.fine_lag_dt != 0.0f) {
                        slog_dt = sr.signed_log_dt;
                        flag_dt = sr.fine_lag_dt;
                    } else if (sr.rel_time_ms != 0.0f) {
                        slog_dt = v4_signed_log_dt(static_cast<double>(sr.rel_time_ms));
                        flag_dt = v4_fine_lag_dt(static_cast<double>(sr.rel_time_ms));
                    }
                }
                sm.f1_base[base + 32u] = 1.0f;
                sm.f1_base[base + 33u] = tk ? 1.0f : 0.0f;
                sm.f1_base[base + 34u] = dcompat ? 1.0f : 0.0f;
                sm.f1_base[base + 35u] = slog_dt;
                sm.f1_base[base + 36u] = flag_dt;
                uint32_t ridx = static_cast<uint32_t>(sr.role);
                if (ridx < 5u) sm.f1_base[base + 37u + ridx] = 1.0f;
                sm.f1_base[base + 42u] = sr.same_track ? 1.0f : 0.0f;
                sm.f1_base[base + 43u] = sr.track_known ? 1.0f : 0.0f;
                sm.f1_base[base + 44u] = sr.same_scope ? 1.0f : 0.0f;
                sm.f1_base[base + 45u] = sr.scope_nested ? 1.0f : 0.0f;
                float sk4[4];
                v4_scope_kind_group(sr.scope_kind, sk4);
                sm.f1_base[base + 46u] = sk4[0];
                sm.f1_base[base + 47u] = sk4[1];
                sm.f1_base[base + 48u] = sk4[2];
                sm.f1_base[base + 49u] = sk4[3];
                float sm_m = v4_maxf(0.0f, sr.support_mass);
                float cm_m = v4_maxf(0.0f, sr.contradict_mass);
                sm.f1_base[base + 50u] = sm_m / (1.0f + sm_m);
                sm.f1_base[base + 51u] = cm_m / (1.0f + cm_m);
                sm.f1_base[base + 52u] = v4_clamp(sr.ambiguity_mass, 0.0f, 1.0f);
                sm.f1_base[base + 53u] = v4_clamp(sr.effective_applicability, 0.0f, 1.0f);
                sm.f1_base[base + 54u] = sr.relation_role_match ? 1.0f : 0.0f;
                sm.f1_base[base + 55u] = sr.is_revision_target ? 1.0f : 0.0f;
            }
        }
        __syncthreads();
    }

    if (use_f0) {
        if (tid < V4_Q16_DIM) {
            sm.f0[96u + tid] = sm.d_tmp[tid] * ((f0_g_cnt > 1u) ? (1.0f / static_cast<float>(f0_g_cnt)) : 1.0f);
        }
        if (tid == 0u) {
            for (uint32_t i = 0; i < V4_M_DIM; ++i) sm.f0[112u + i] = desc.mod.m[i];
            sm.f0[118u] = it.horizon_known ? v4_clamp(it.horizon_ms * 0.001f, -10.0f, 10.0f) : 0.0f;
            sm.f0[119u] = it.horizon_known ? 1.0f : 0.0f;
            for (uint32_t s = 0; s < 4u; ++s) {
                sm.f0[120u + s] = it.slots[s].present ? 1.0f : 0.0f;
                sm.f0[124u + s] = it.slots[s].time_known ? v4_clamp(it.slots[s].rel_time_ms * 0.001f, -10.0f, 10.0f) : 0.0f;
            }
        }
    } else if (tid == 0u) {
        const uint32_t tail = V4_F1_SLOTS * V4_F1_SLOT_WIDTH;  // 672
        for (uint32_t i = 0; i < V4_M_DIM; ++i) sm.f1_base[tail + i] = desc.mod.m[i];
        const bool hdcompat = (it.horizon_domain_compat != 0u);
        const bool hok      = (it.horizon_known != 0u) && hdcompat;
        float h_log  = 0.0f;
        float h_fine = 0.0f;
        if (hok) {
            if (it.horizon_log_dt != 0.0f || it.horizon_fine_dt != 0.0f) {
                h_log  = it.horizon_log_dt;
                h_fine = it.horizon_fine_dt;
            } else if (it.horizon_ms != 0.0f) {
                h_log  = v4_signed_log_dt(static_cast<double>(it.horizon_ms));
                h_fine = v4_fine_lag_dt(static_cast<double>(it.horizon_ms));
            }
        }
        sm.f1_base[tail + 6u] = h_log;
        sm.f1_base[tail + 7u] = h_fine;
        sm.f1_base[tail + 8u] = hok ? 1.0f : 0.0f;
        sm.f1_base[tail + 9u] = hdcompat ? 1.0f : 0.0f;
        float fsk4[4];
        v4_scope_kind_group(it.frontier_scope_kind, fsk4);
        sm.f1_base[tail + 10u] = fsk4[0];
        sm.f1_base[tail + 11u] = fsk4[1];
        sm.f1_base[tail + 12u] = fsk4[2];
        sm.f1_base[tail + 13u] = fsk4[3];
        for (uint32_t i = 0; i < 8u; ++i) sm.f1_base[tail + 14u + i] = it.rel_summary[i];
        for (uint32_t i = 0; i < V4_DISCOVERY_ROUTE_COUNT; ++i) {
            sm.f1_base[tail + 22u + i] = it.route_density[i];
        }
    }
    __syncthreads();

    if (sm.nonfinite != 0u) {
        if (tid == 0u) { out.nonfinite_rejected = 1u; out.stale_hint_misses = sm.stale_misses; }
        return;
    }

    // 3. Evaluate predictive law (P0 / P1 / P2a / P2b + optional H residual)
    const bool tang = (desc.tangent_control != 0u);
    uint32_t cand_count = 1u;

    if (desc.pred_law == PredLaw::P0) {
        DecodeStatus ds = DecodeStatus::NONFINITE;
        const float* rdisp = ItemTraits<ItemT>::recent_disp_ptr(it, inline_pool);
        if (it.has_recent_disp && rdisp != nullptr) {
            float ratio = (it.horizon_known && it.recent_dt_ms > 1e-3f)
                              ? v4_clamp(it.horizon_ms / it.recent_dt_ms, 0.25f, 4.0f) : 1.0f;
            for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) sm.d_tmp[i] = rdisp[i] * ratio;
            __syncthreads();
            ds = block_decode_step_status(sm.z, sm.d_tmp, tang, sm.slot_tmp, sm.cand_z[0], sm.warp);
        } else {
            ds = block_normalize_status(sm.z, sm.cand_z[0], sm.warp);
        }
        if (ds == DecodeStatus::NONFINITE) {
            if (tid == 0u) sm.nonfinite = 1u;
        } else if (ds == DecodeStatus::OK && tid == 0u) {
            const float p0_r = (it.has_recent_disp && rdisp != nullptr) ? 0.5f : 0.0f;
            const float ctx_m = v4_ctx_mod_response(desc.mod, sm.has_distant_slot, sm.has_recalled_slot);
            sm.cand_valid[0] = 1u;
            sm.R_scores[0] = p0_r;
            sm.q_scores[0] = v4_t1_score(p0_r, it.a1_priming[0], it.a2_rep_hab, ctx_m, it.d1_disp_offset);
        }
        __syncthreads();
    } else if (desc.pred_law == PredLaw::P1) {
        cand_count = V4_P1_MAX_CANDS;
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
            ItemTraits<ItemT>::eval_p1(slabs, it, inline_pool, k, k, tang, desc.mod, sm);
        }
    } else if (it.model_slot_idx < max_model_slots && models != nullptr) {
        const ModelWeightsPacket& w = models[it.model_slot_idx];
        for (uint32_t j = tid; j < V4_F1_BASE_DIM; j += kBlockThreads) {
            float sd = w.normalizer_std[j];
            sm.f1_base[j] = (sm.f1_base[j] - w.normalizer_mean[j]) / (sd > 1e-6f ? sd : 1.0f);
        }
        __syncthreads();
        const bool do_p2b = (desc.pred_law == PredLaw::P2B) && (w.has_p2b_interaction != 0u);
        if (do_p2b) {
            for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
                float uz = block_dot(w.U + r * V4_DIM, sm.z, V4_DIM, sm.warp);
                float vc = block_dot(w.V + r * V4_F1_BASE_DIM, sm.f1_base, V4_F1_BASE_DIM, sm.warp);
                if (tid == 0u) { sm.uz[r] = uz; sm.vc[r] = vc; sm.g[r] = uz * vc; }
            }
            __syncthreads();
        }
        const uint32_t hd = (it.h_dim <= V4_H_MAX_DIM) ? it.h_dim : V4_H_MAX_DIM;
        const bool use_h = (desc.pred_law == PredLaw::P2B) &&
                           (w.has_h_residual != 0u) && (hd > 0u) && (it.h_mask != 0ULL);
        if (use_h) {
            for (uint32_t j = tid; j < hd; j += kBlockThreads) {
                sm.hm[j] = ((it.h_mask >> j) & 1ULL) ? it.h_vec[j] : 0.0f;
            }
            __syncthreads();
            for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
                float uzz = block_dot(w.U_z + r * V4_DIM, sm.z, V4_DIM, sm.warp);
                float vhh = block_dot(w.V_h + r * V4_H_MAX_DIM, sm.hm, hd, sm.warp);
                if (tid == 0u) sm.gh[r] = uzz * vhh;
            }
            __syncthreads();
        }
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
            float acc = w.b[i];
            const float* wz = w.W_z + i * V4_DIM;
            for (uint32_t j = 0; j < V4_DIM; ++j) acc += wz[j] * sm.z[j];
            const float* wc = w.W_c + i * V4_F1_BASE_DIM;
            for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) acc += wc[j] * sm.f1_base[j];
            if (do_p2b) {
                const float* wg = w.W_g + i * V4_P2_RANK;
                for (uint32_t r = 0; r < V4_P2_RANK; ++r) acc += wg[r] * sm.g[r];
            }
            if (use_h) {
                const float* wh = w.W_h + i * V4_H_MAX_DIM;
                for (uint32_t j = 0; j < hd; ++j) acc += wh[j] * sm.hm[j];
                const float* wgh = w.W_gh + i * V4_P2_RANK;
                for (uint32_t r = 0; r < V4_P2_RANK; ++r) acc += wgh[r] * sm.gh[r];
            }
            sm.d_tmp[i] = acc;
        }
        __syncthreads();
        const DecodeStatus ds = block_decode_step_status(
            sm.z, sm.d_tmp, tang, sm.slot_tmp, sm.cand_z[0], sm.warp);
        if (ds == DecodeStatus::NONFINITE) {
            if (tid == 0u) sm.nonfinite = 1u;
        } else if (ds == DecodeStatus::OK && tid == 0u) {
            const float ctx_m = v4_ctx_mod_response(desc.mod, sm.has_distant_slot, sm.has_recalled_slot);
            sm.cand_valid[0] = 1u;
            sm.R_scores[0]   = 0.75f;
            sm.q_scores[0]   = v4_t1_score(0.75f, it.a1_priming[0], it.a2_rep_hab, ctx_m, it.d1_disp_offset);
        }
        __syncthreads();
        // Multi-possibility competition: also evaluate up to 3 valid P1 candidates as slots 1..3
        bool any_p1 = false;
        for (uint32_t k = 0; k < 3u; ++k) {
            if (it.p1_candidates[k].valid) any_p1 = true;
        }
        if (any_p1 && sm.nonfinite == 0u) {
            cand_count = V4_P1_MAX_CANDS;
            for (uint32_t k = 0; k < 3u; ++k) {
                ItemTraits<ItemT>::eval_p1(slabs, it, inline_pool, k, k + 1u, tang, desc.mod, sm);
            }
        }
    }

    if (sm.nonfinite != 0u) {
        if (tid == 0u) { out.nonfinite_rejected = 1u; out.stale_hint_misses = sm.stale_misses; }
        return;
    }

    // 4. Selection (T0 or T1) + cooperative mode dispersion
    if (tid == 0u) {
        const float* scores = (desc.sel_law == SelLaw::T0) ? sm.R_scores : sm.q_scores;
        int best_idx = -1;
        float best_s = -1e30f;
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) out.cand_scores[k] = scores[k];
        for (uint32_t k = 0; k < cand_count && k < V4_P1_MAX_CANDS; ++k) {
            if (sm.cand_valid[k] && scores[k] > best_s) { best_s = scores[k]; best_idx = static_cast<int>(k); }
        }
        sm.d_tmp[0] = static_cast<float>(best_idx);
        sm.d_tmp[1] = -1.0f;
        sm.d_tmp[2] = (best_idx < 0 || best_s <= 0.0f) ? 1.0f : 0.0f;
        sm.d_tmp[3] = best_s;
    }
    __syncthreads();

    const int p_idx = static_cast<int>(sm.d_tmp[0]);
    const bool park = (sm.d_tmp[2] > 0.5f);
    const float best_q = sm.d_tmp[3];

    const float alt_margin = v4_clamp(desc.t1_alt_margin + 0.05f * desc.mod.m[1] + 0.10f * desc.mod.m[2], 0.05f, 0.40f);
    if (!park && p_idx >= 0 && desc.sel_law == SelLaw::T1) {
        float best_alt_q = -1e30f;
        int best_alt = -1;
        for (uint32_t k = 0; k < cand_count && k < V4_P1_MAX_CANDS; ++k) {
            if (!sm.cand_valid[k] || static_cast<int>(k) == p_idx || sm.q_scores[k] <= 0.0f) continue;
            if ((best_q - sm.q_scores[k]) > alt_margin) continue;
            float d = block_dot(sm.cand_z[p_idx], sm.cand_z[k], V4_DIM, sm.warp);
            if ((1.0f - d) < 0.1f) continue;
            if (sm.q_scores[k] > best_alt_q) { best_alt_q = sm.q_scores[k]; best_alt = static_cast<int>(k); }
        }
        if (tid == 0u) sm.d_tmp[1] = static_cast<float>(best_alt);
        __syncthreads();
    }

    uint32_t valid_n = 0u;
    for (uint32_t k = 0; k < cand_count && k < V4_P1_MAX_CANDS; ++k) if (sm.cand_valid[k]) ++valid_n;
    if (valid_n > 1u) {
        const float inv_n = 1.0f / static_cast<float>(valid_n);
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
            float s = 0.0f;
            for (uint32_t k = 0; k < cand_count && k < V4_P1_MAX_CANDS; ++k) {
                if (sm.cand_valid[k]) s += sm.cand_z[k][i];
            }
            sm.mean[i] = s * inv_n;
        }
        __syncthreads();
        float mn = v4_sqrtf(block_dot(sm.mean, sm.mean, V4_DIM, sm.warp));
        if (tid == 0u) out.mode_dispersion = v4_clamp(1.0f - mn, 0.0f, 1.0f);
    }
    if (tid == 0u) {
        out.stale_hint_misses = sm.stale_misses;
        out.primed_used_mask  = sm.primed_mask;
        if (out_eval_cands) out_eval_cands[item_idx] = valid_n;
    }

    const int a_idx = static_cast<int>(sm.d_tmp[1]);
    if (park || p_idx < 0) return;

    // 5. Write output item & optional pre-reserved output slab span (zero atomics)
    for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
        out.primary_z_fp32[i] = sm.cand_z[p_idx][i];
        if (a_idx >= 0) out.alt_z_fp32[i] = sm.cand_z[a_idx][i];
    }

    const bool write_slab = (desc.shadow_only == 0u) && (desc.output_slab_id < slabs.n_slabs) &&
                            (out_slab_z_fp16 != nullptr) && (out_slab_act_ids != nullptr);
    const bool room_for_two = (desc.output_capacity >= desc.ready_count * 2u);
    const uint32_t p_local_row = room_for_two ? (item_idx * 2u) : item_idx;
    const uint32_t a_local_row = p_local_row + 1u;

    if (tid == 0u) {
        out.emitted_primary      = 1u;
        out.emitted_alt          = (a_idx >= 0) ? 1u : 0u;
        out.new_status           = FrontierStatus::DELAYED;
        out.local_steps_after    = it.frontier.branch_local_steps + 1u;
        out.next_due_ms          = v4_cadence_next_due_ms(desc.batch_lifetime_ms, out.local_steps_after,
                                                          desc.cadence_c0_ms, desc.cadence_q_grant,
                                                          desc.mod.m[0], 0.0f);
        const uint32_t lo_p = static_cast<uint32_t>(p_idx) & 0xFFFFu;
        const uint32_t hi_a = (a_idx >= 0) ? (static_cast<uint32_t>(a_idx) & 0xFFFFu) : 0xFFFFu;
        out.selected_cand_packed = (hi_a << 16) | lo_p;

        if (desc.reserved_id_ns_epoch != 0ULL) {
            out.primary_act_id = ActId{desc.reserved_id_ns_epoch, desc.reserved_id_base_seq + static_cast<uint64_t>(item_idx) * 2ULL};
            if (a_idx >= 0) {
                out.alt_act_id = ActId{desc.reserved_id_ns_epoch, desc.reserved_id_base_seq + static_cast<uint64_t>(item_idx) * 2ULL + 1ULL};
            }
        } else {
            out.primary_act_id = ActId{desc.batch_id + 1u, static_cast<uint64_t>(item_idx) * 2ULL + 1ULL};
            if (a_idx >= 0) out.alt_act_id = ActId{desc.batch_id + 1u, static_cast<uint64_t>(item_idx) * 2ULL + 2ULL};
        }

        // Populate contributing_parents[0..3]: head + selected P1 candidate + top active context slots
        uint32_t pcnt = 0u;
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) out.contributing_parents[k] = ActId::zero();
        push_unique_parent(out.contributing_parents, pcnt, it.frontier.head_act_id);
        int sel_p1 = -1;
        if (desc.pred_law == PredLaw::P1 && p_idx >= 0 && p_idx < static_cast<int>(V4_P1_MAX_CANDS)) {
            sel_p1 = p_idx;
        } else if ((desc.pred_law == PredLaw::P2A || desc.pred_law == PredLaw::P2B) && p_idx >= 1 && p_idx <= 3) {
            sel_p1 = p_idx - 1;
        }
        if (sel_p1 >= 0) {
            const auto& sp = it.p1_candidates[sel_p1];
            push_unique_parent(out.contributing_parents, pcnt, sp.y_act_id.valid() ? sp.y_act_id : sp.z_act_id);
        }
        // AUD-V4-009a: non-OWN material contributors only (score + priming_val > 0.15f)
        bool used_slot[V4_F1_SLOTS];
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) used_slot[s] = false;
        while (pcnt < V4_P1_MAX_CANDS) {
            int best_s = -1;
            float best_sv = 0.15f;
            for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
                if (used_slot[s] || !it.slots[s].present || !it.slots[s].act_id.valid()) continue;
                if (it.slots[s].discovery_route == DiscoveryRoute::OWN) continue;
                float sv = it.slots[s].score + it.slots[s].priming_val;
                if (sv > best_sv) { best_sv = sv; best_s = static_cast<int>(s); }
            }
            if (best_s < 0) break;
            used_slot[best_s] = true;
            push_unique_parent(out.contributing_parents, pcnt, it.slots[best_s].act_id);
        }

        if (write_slab && p_local_row < desc.output_capacity &&
            (desc.output_row_offset + p_local_row) < slabs.rows_per_slab) {
            out.primary_row = desc.output_row_offset + p_local_row;
            out_slab_act_ids[static_cast<size_t>(desc.output_slab_id) * slabs.rows_per_slab + out.primary_row] = out.primary_act_id;
        }
        if (write_slab && a_idx >= 0 && room_for_two && a_local_row < desc.output_capacity &&
            (desc.output_row_offset + a_local_row) < slabs.rows_per_slab) {
            out.alt_row = desc.output_row_offset + a_local_row;
            out_slab_act_ids[static_cast<size_t>(desc.output_slab_id) * slabs.rows_per_slab + out.alt_row] = out.alt_act_id;
        }
    }
    __syncthreads();

    if (write_slab && p_local_row < desc.output_capacity &&
        (desc.output_row_offset + p_local_row) < slabs.rows_per_slab) {
        const size_t base = (static_cast<size_t>(desc.output_slab_id) * slabs.rows_per_slab +
                             desc.output_row_offset + p_local_row) * V4_DIM;
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
            out_slab_z_fp16[base + i] = v4_f32_to_f16(sm.cand_z[p_idx][i]);
        }
    }
    if (write_slab && a_idx >= 0 && room_for_two && a_local_row < desc.output_capacity &&
        (desc.output_row_offset + a_local_row) < slabs.rows_per_slab) {
        const size_t base = (static_cast<size_t>(desc.output_slab_id) * slabs.rows_per_slab +
                             desc.output_row_offset + a_local_row) * V4_DIM;
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
            out_slab_z_fp16[base + i] = v4_f32_to_f16(sm.cand_z[a_idx][i]);
        }
    }
}

// Legacy full-struct kernel entry point (used when V4_CUDA_NO_COMPACT_H2D=1 for matched A/B).
__global__ __launch_bounds__(kBlockThreads, 4)
void v4_batch_kernel(PreparedWorkQueueDescriptor desc,
                     SlabDeviceView slabs,
                     ActId*    out_slab_act_ids,
                     uint16_t* out_slab_z_fp16,
                     const PreparedContextItem* items,
                     const ModelWeightsPacket* models,
                     uint32_t max_model_slots,
                     const float* proj32_mat,
                     uint8_t proj32_is_identity_scaled,
                     const float* q16_mat,
                     BatchOutputItem* out_items,
                     uint32_t* out_eval_cands) {
    v4_batch_kernel_body<PreparedContextItem>(
        desc, slabs, out_slab_act_ids, out_slab_z_fp16,
        items, nullptr, models, max_model_slots,
        proj32_mat, proj32_is_identity_scaled, q16_mat,
        out_items, out_eval_cands);
}

// Compact wire-format kernel entry point (5.8x smaller H2D when slab hints are valid).
__global__ __launch_bounds__(kBlockThreads, 4)
void v4_batch_kernel_compact(PreparedWorkQueueDescriptor desc,
                             SlabDeviceView slabs,
                             ActId*    out_slab_act_ids,
                             uint16_t* out_slab_z_fp16,
                             const CudaCompactContextItem* items,
                             const float* inline_pool,
                             const ModelWeightsPacket* models,
                             uint32_t max_model_slots,
                             const float* proj32_mat,
                             uint8_t proj32_is_identity_scaled,
                             const float* q16_mat,
                             BatchOutputItem* out_items,
                             uint32_t* out_eval_cands) {
    v4_batch_kernel_body<CudaCompactContextItem>(
        desc, slabs, out_slab_act_ids, out_slab_z_fp16,
        items, inline_pool, models, max_model_slots,
        proj32_mat, proj32_is_identity_scaled, q16_mat,
        out_items, out_eval_cands);
}

}  // namespace cuda_detail
}  // namespace v4
