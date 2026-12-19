// SynapticContinuum V4 — CUDA Batch Backend (sm_86).
// C5 contract: coarse batch-epoch SlabReadLease acquired once on host before
// dispatch; ZERO per-row/thread lease atomics and ZERO atomic instructions
// inside GPU kernels. All 256D gathers perform pure read-only slab_id,
// slab_gen, valid_len, and ActId checks.
//
// Dynamic VRAM lease: calls cudaMemGetInfo, reserves >= 512 MiB free headroom,
// caps default lease at <= 6 GiB (honoring cfg.lease_cap_bytes when smaller).

#include "cuda_backend.hpp"
#include "../common/v4_math_hd.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace v4 {
namespace {

constexpr uint64_t kMinHeadroomBytes   = 512ULL * 1024ULL * 1024ULL;       // 512 MiB
constexpr uint64_t kDefaultMaxLeaseCap = 6ULL * 1024ULL * 1024ULL * 1024ULL;  // 6 GiB
constexpr uint32_t kBlockThreads       = 128u;
constexpr uint32_t kWarpsPerBlock      = kBlockThreads / 32u;

static inline bool cuda_ok(cudaError_t e, const char* what, std::string* err) {
    if (e == cudaSuccess) return true;
    if (err) {
        *err = std::string(what) + ": " + cudaGetErrorString(e);
    }
    return false;
}

// ---------------------------------------------------------------------------
// Block-cooperative helpers (128 threads = 4 warps per batch item)
// Zero atomics, zero large per-thread arrays -> minimal register spill.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float block_reduce_sum(float val, float* warp_smem) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    if (lane == 0u) warp_smem[warp] = val;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0u) {
        float w = (lane < kWarpsPerBlock) ? warp_smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            w += __shfl_down_sync(0xFFFFFFFFu, w, offset);
        }
        if (lane == 0u) warp_smem[0] = w;
    }
    __syncthreads();
    out = warp_smem[0];
    return out;
}

__device__ __forceinline__ float block_dot(const float* a, const float* b, uint32_t n, float* warp_smem) {
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kBlockThreads) {
        acc += a[i] * b[i];
    }
    return block_reduce_sum(acc, warp_smem);
}

__device__ __forceinline__ bool block_all_finite_256(const float* a, float* warp_smem) {
    uint32_t bad = 0u;
    for (uint32_t i = threadIdx.x; i < V4_DIM; i += kBlockThreads) {
        if (!v4_isfinite(a[i])) bad = 1u;
    }
    float s = block_reduce_sum(static_cast<float>(bad), warp_smem);
    return s == 0.0f;
}

__device__ __forceinline__ bool block_normalize_safe(const float* src, float* dst, float* warp_smem) {
    uint32_t bad = 0u;
    float n2 = 0.0f;
    for (uint32_t i = threadIdx.x; i < V4_DIM; i += kBlockThreads) {
        float v = src[i];
        if (!v4_isfinite(v)) bad = 1u;
        n2 += v * v;
    }
    float bad_s = block_reduce_sum(static_cast<float>(bad), warp_smem);
    if (bad_s > 0.0f) return false;
    float sum_n2 = block_reduce_sum(n2, warp_smem);
    float norm = v4_sqrtf(sum_n2);
    if (!v4_isfinite(norm) || norm < V4_NORM_EPS) return false;
    float inv = 1.0f / norm;
    for (uint32_t i = threadIdx.x; i < V4_DIM; i += kBlockThreads) {
        dst[i] = src[i] * inv;
    }
    __syncthreads();
    return true;
}

// Pure read-only C5 gather: ZERO atomics, checks slab_id, gen, valid_len, ActId.
__device__ bool block_gather_readonly(const SlabDeviceView& view,
                                      const PhysHint& hint,
                                      const ActId& expected_id,
                                      float* dst_256,
                                      uint32_t* stale_flag_out,
                                      float* warp_smem) {
    const uint32_t tid = threadIdx.x;
    bool ok = false;
    if (tid == 0u) {
        if (hint.has_hint() && hint.slab_id < view.n_slabs &&
            view.slab_gen != nullptr && view.slab_valid_len != nullptr &&
            view.slab_act_ids != nullptr && view.slab_z_fp16 != nullptr) {
            const uint64_t g = view.slab_gen[hint.slab_id];
            const uint32_t vlen = view.slab_valid_len[hint.slab_id];
            if (g == hint.expected_gen && hint.row_idx < vlen && hint.row_idx < view.rows_per_slab) {
                const size_t row_abs = static_cast<size_t>(hint.slab_id) * view.rows_per_slab + hint.row_idx;
                const ActId actual = view.slab_act_ids[row_abs];
                if (expected_id.is_zero() || actual == expected_id) {
                    ok = true;
                }
            }
        }
        warp_smem[0] = ok ? 1.0f : 0.0f;
    }
    __syncthreads();
    ok = (warp_smem[0] > 0.5f);
    if (!ok) {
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

__device__ bool block_decode_step(const float* z,
                                  const float* d,
                                  bool tangent_control,
                                  float* tmp,
                                  float* out_z,
                                  float* warp_smem) {
    const uint32_t tid = threadIdx.x;
    if (!block_all_finite_256(d, warp_smem)) return false;
    if (tangent_control) {
        float zd = block_dot(z, d, V4_DIM, warp_smem);
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
            tmp[i] = d[i] - zd * z[i];
        }
        __syncthreads();
        float tn = v4_sqrtf(block_dot(tmp, tmp, V4_DIM, warp_smem));
        if (!v4_isfinite(tn)) return false;
        float scale = (tn > V4_TANGENT_MAX_R) ? (V4_TANGENT_MAX_R / tn) : 1.0f;
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
            tmp[i] = z[i] + tmp[i] * scale;
        }
    } else {
        float dn = v4_sqrtf(block_dot(d, d, V4_DIM, warp_smem));
        if (!v4_isfinite(dn)) return false;
        float scale = (dn > V4_CLIP_AMBIENT_D) ? (V4_CLIP_AMBIENT_D / dn) : 1.0f;
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
            tmp[i] = z[i] + d[i] * scale;
        }
    }
    __syncthreads();
    return block_normalize_safe(tmp, out_z, warp_smem);
}

// ---------------------------------------------------------------------------
// Main V4 Batch Kernel (1 block = 128 threads = 1 PreparedContextItem)
// ---------------------------------------------------------------------------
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
    uint8_t  cand_valid[V4_P1_MAX_CANDS];
    float    R_scores[V4_P1_MAX_CANDS];
    float    q_scores[V4_P1_MAX_CANDS];
};

__global__ __launch_bounds__(kBlockThreads, 4)
void v4_batch_kernel(PreparedWorkQueueDescriptor desc,
                                SlabDeviceView slabs,
                                uint64_t* out_slab_gen,
                                uint32_t* out_slab_valid_len,
                                ActId*    out_slab_act_ids,
                                uint16_t* out_slab_z_fp16,
                                const PreparedContextItem* items,
                                const ModelWeightsPacket* models,
                                uint32_t max_model_slots,
                                const float* proj32_mat,
                                uint8_t proj32_is_identity_scaled,
                                const float* q16_mat,
                                BatchOutputItem* out_items) {
    const uint32_t item_idx = blockIdx.x;
    if (item_idx >= desc.ready_count) return;
    const uint32_t tid = threadIdx.x;

    __shared__ KernelShared sm;
    if (tid == 0u) {
        sm.stale_misses = 0u;
        sm.nonfinite    = 0u;
        sm.primed_mask  = 0u;
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
            sm.cand_valid[k] = 0u;
            sm.R_scores[k]   = 0.0f;
            sm.q_scores[k]   = 0.0f;
        }
    }
    for (uint32_t i = tid; i < V4_F1_BASE_DIM; i += kBlockThreads) sm.f1_base[i] = 0.0f;
    for (uint32_t i = tid; i < V4_F0_DIM; i += kBlockThreads) sm.f0[i] = 0.0f;
    __syncthreads();

    const PreparedContextItem& it = items[item_idx];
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
        out.mode_dispersion   = 0.0f;
        out.next_due_ms       = v4_cadence_next_due_ms(desc.batch_lifetime_ms, it.frontier.branch_local_steps);
        out.local_steps_after = it.frontier.branch_local_steps;
        out.primed_used_mask  = 0u;
        out.stale_hint_misses = 0u;
        out.reserved          = 0u;
    }

    // 1. Gather frontier head vector z (pure read-only C5 check)
    bool head_ok = block_gather_readonly(slabs, it.frontier.head_hint, it.frontier.head_act_id,
                                         sm.z, &sm.stale_misses, sm.warp);
    if (!head_ok) {
        if (tid == 0u) {
            out.stale_hint_misses = sm.stale_misses;
            out.new_status = FrontierStatus::PARKED;
        }
        return;
    }
    if (!block_all_finite_256(sm.z, sm.warp)) {
        if (tid == 0u) {
            out.nonfinite_rejected = 1u;
            out.stale_hint_misses = sm.stale_misses;
            out.new_status = FrontierStatus::PARKED;
        }
        return;
    }

    // 2. Stream context slots (1 slot in shared memory at a time -> 1 KiB vs 12 KiB!)
    const bool use_f0 = (desc.feature_law == FeatureLaw::F0);
    const float p32_scale = 2.8284271247461903f;  // sqrt(256 / 32)
    uint32_t f0_g_cnt = 0u;
    if (use_f0 && tid < V4_Q16_DIM) sm.d_tmp[tid] = 0.0f;  // accumulator for pooled group Q16

    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        const ContextSlotRef& sr = it.slots[s];
        if (!sr.present) continue;
        bool sok = block_gather_readonly(slabs, sr.hint, sr.act_id,
                                         sm.slot_tmp, &sm.stale_misses, sm.warp);
        if (!sok) continue;
        if (!block_all_finite_256(sm.slot_tmp, sm.warp)) {
            if (tid == 0u) sm.nonfinite = 1u;
            continue;
        }
        if (tid == 0u && sr.discovery_route == DiscoveryRoute::A1_PRIMED) {
            sm.primed_mask |= (1u << s);
        }
        if (use_f0) {
            // Compute Q16 projection for this slot using threads 0..15
            if (s < 4u && tid < V4_Q16_DIM) {
                float acc = 0.0f;
                const float* row = q16_mat + tid * V4_DIM;
                for (uint32_t c = 0; c < V4_DIM; ++c) acc += row[c] * sm.slot_tmp[c];
                sm.f0[s * V4_Q16_DIM + tid] = acc;
            } else if ((s == 6u || s == 7u) && tid < V4_Q16_DIM) {
                float acc = 0.0f;
                const float* row = q16_mat + tid * V4_DIM;
                for (uint32_t c = 0; c < V4_DIM; ++c) acc += row[c] * sm.slot_tmp[c];
                sm.f0[64u + (s - 6u) * V4_Q16_DIM + tid] = acc;
            } else if (s >= 8u && s < 12u) {
                if (tid < V4_Q16_DIM) {
                    float acc = 0.0f;
                    const float* row = q16_mat + tid * V4_DIM;
                    for (uint32_t c = 0; c < V4_DIM; ++c) acc += row[c] * sm.slot_tmp[c];
                    sm.d_tmp[tid] += acc;
                }
                ++f0_g_cnt;
            }
        } else {
            // F1 base: 12 slots x 42 (strictly independent of H!)
            const uint32_t base = s * V4_F1_SLOT_WIDTH;
            if (proj32_is_identity_scaled) {
                if (tid < V4_PROJ32_DIM) sm.f1_base[base + tid] = sm.slot_tmp[tid] * p32_scale;
            } else {
                if (tid < V4_PROJ32_DIM) {
                    float acc = 0.0f;
                    const float* row = proj32_mat + tid * V4_DIM;
                    for (uint32_t c = 0; c < V4_DIM; ++c) acc += row[c] * sm.slot_tmp[c];
                    sm.f1_base[base + tid] = acc;
                }
            }
            if (tid == 0u) {
                sm.f1_base[base + 32u] = 1.0f;
                sm.f1_base[base + 33u] = sr.time_known ? 1.0f : 0.0f;
                sm.f1_base[base + 34u] = sr.time_known ? v4_clamp(sr.rel_time_ms * 0.001f, -10.0f, 10.0f) : 0.0f;
                uint32_t ridx = static_cast<uint32_t>(sr.role);
                if (ridx < 5u) sm.f1_base[base + 35u + ridx] = 1.0f;
                sm.f1_base[base + 40u] = sr.same_track ? 1.0f : 0.0f;
                sm.f1_base[base + 41u] = sr.track_known ? 1.0f : 0.0f;
            }
        }
        __syncthreads();
    }

    if (use_f0) {
        if (tid < V4_Q16_DIM) {
            float inv = (f0_g_cnt > 1u) ? (1.0f / static_cast<float>(f0_g_cnt)) : 1.0f;
            sm.f0[96u + tid] = sm.d_tmp[tid] * inv;
        }
        if (tid == 0u) {
            for (uint32_t i = 0; i < V4_M_DIM; ++i) sm.f0[112u + i] = desc.mod.m[i];
            sm.f0[118u] = it.horizon_known ? v4_clamp(it.horizon_ms * 0.001f, -10.0f, 10.0f) : 0.0f;
            sm.f0[119u] = it.horizon_known ? 1.0f : 0.0f;
            for (uint32_t s = 0; s < 4u; ++s) {
                sm.f0[120u + s] = it.slots[s].present ? 1.0f : 0.0f;
                sm.f0[124u + s] = it.slots[s].time_known
                                      ? v4_clamp(it.slots[s].rel_time_ms * 0.001f, -10.0f, 10.0f)
                                      : 0.0f;
            }
        }
    } else {
        if (tid == 0u) {
            for (uint32_t i = 0; i < V4_M_DIM; ++i) sm.f1_base[504u + i] = desc.mod.m[i];
            sm.f1_base[510u] = it.horizon_known ? v4_clamp(it.horizon_ms * 0.001f, -10.0f, 10.0f) : 0.0f;
            sm.f1_base[511u] = it.horizon_known ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    if (sm.nonfinite != 0u) {
        if (tid == 0u) {
            out.nonfinite_rejected = 1u;
            out.stale_hint_misses = sm.stale_misses;
            out.new_status = FrontierStatus::PARKED;
        }
        return;
    }

    // 3. Evaluate predictive law (P0 / P1 / P2a / P2b + optional H residual)
    const bool tang = (desc.tangent_control != 0u);
    uint32_t cand_count = 1u;
    const float ctx_m = (desc.mod.m[0] + desc.mod.m[1]) * 0.5f;

    if (desc.pred_law == PredLaw::P0) {
        if (it.has_recent_disp) {
            float ratio = 1.0f;
            if (it.horizon_known && it.recent_dt_ms > 1e-3f) {
                ratio = v4_clamp(it.horizon_ms / it.recent_dt_ms, 0.25f, 4.0f);
            }
            for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
                sm.d_tmp[i] = it.recent_disp[i] * ratio;
            }
            __syncthreads();
            bool ok = block_decode_step(sm.z, sm.d_tmp, tang, sm.slot_tmp, sm.cand_z[0], sm.warp);
            if (!ok) {
                if (tid == 0u) sm.nonfinite = 1u;
            } else if (tid == 0u) {
                sm.cand_valid[0] = 1u;
                sm.R_scores[0] = 1.0f;
                sm.q_scores[0] = v4_t1_score(1.0f, it.a1_priming[0], it.a2_rep_hab, ctx_m, it.d1_disp_offset);
            }
        } else {
            bool ok = block_normalize_safe(sm.z, sm.cand_z[0], sm.warp);
            if (!ok) {
                if (tid == 0u) sm.nonfinite = 1u;
            } else if (tid == 0u) {
                sm.cand_valid[0] = 1u;
                sm.R_scores[0] = 1.0f;
                sm.q_scores[0] = v4_t1_score(1.0f, it.a1_priming[0], it.a2_rep_hab, ctx_m, it.d1_disp_offset);
            }
        }
        __syncthreads();
    } else if (desc.pred_law == PredLaw::P1) {
        cand_count = V4_P1_MAX_CANDS;
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
            const P1CandidateItem& pc = it.p1_candidates[k];
            if (!pc.valid) continue;

            bool z_ok = false;
            if (pc.z_hint.has_hint()) {
                z_ok = block_gather_readonly(slabs, pc.z_hint, pc.z_act_id,
                                             sm.slot_tmp, &sm.stale_misses, sm.warp);
            } else {
                for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) sm.slot_tmp[i] = pc.z_inline[i];
                __syncthreads();
                z_ok = block_all_finite_256(sm.slot_tmp, sm.warp);
            }
            bool y_ok = false;
            if (pc.y_hint.has_hint()) {
                y_ok = block_gather_readonly(slabs, pc.y_hint, pc.y_act_id,
                                             sm.y_tmp, &sm.stale_misses, sm.warp);
            } else {
                for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) sm.y_tmp[i] = pc.y_inline[i];
                __syncthreads();
                y_ok = block_all_finite_256(sm.y_tmp, sm.warp);
            }
            if (!z_ok || !y_ok) continue;

            float dt = (it.p1_dt_ms[k] > 0.0f) ? it.p1_dt_ms[k] : pc.dt_ms;
            float ratio = 1.0f;
            if (it.horizon_known && dt > 1e-3f) {
                ratio = v4_clamp(it.horizon_ms / dt, 0.25f, 4.0f);
            }
            for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
                sm.d_tmp[i] = (sm.y_tmp[i] - sm.slot_tmp[i]) * ratio;
            }
            __syncthreads();
            bool ok = block_decode_step(sm.z, sm.d_tmp, tang, sm.slot_tmp, sm.cand_z[k], sm.warp);
            if (!ok) {
                if (tid == 0u) sm.nonfinite = 1u;
                continue;
            }
            if (tid == 0u) {
                sm.cand_valid[k] = 1u;
                sm.R_scores[k]   = pc.score;
                sm.q_scores[k]   = v4_t1_score(pc.score, it.a1_priming[k], it.a2_rep_hab, ctx_m, it.d1_disp_offset);
                out.contributing_parents[k] = pc.y_act_id.valid() ? pc.y_act_id : pc.z_act_id;
            }
            __syncthreads();
        }
    } else {
        // P2a or P2b (+ optional H residual)
        if (it.model_slot_idx < max_model_slots && models != nullptr) {
            const ModelWeightsPacket& w = models[it.model_slot_idx];
            // Normalize f1_base in place into sm.f1_base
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
                    if (tid == 0u) {
                        sm.uz[r] = uz;
                        sm.vc[r] = vc;
                        sm.g[r]  = uz * vc;
                    }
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

            // Compute d[0..255]: 128 threads handle 2 output dims per thread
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

            bool ok = block_decode_step(sm.z, sm.d_tmp, tang, sm.slot_tmp, sm.cand_z[0], sm.warp);
            if (!ok) {
                if (tid == 0u) sm.nonfinite = 1u;
            } else if (tid == 0u) {
                sm.cand_valid[0] = 1u;
                sm.R_scores[0]   = 1.0f;
                sm.q_scores[0]   = v4_t1_score(1.0f, it.a1_priming[0], it.a2_rep_hab, ctx_m, it.d1_disp_offset);
            }
        }
        __syncthreads();
    }

    if (sm.nonfinite != 0u) {
        if (tid == 0u) {
            out.nonfinite_rejected = 1u;
            out.stale_hint_misses  = sm.stale_misses;
            out.new_status         = FrontierStatus::PARKED;
        }
        return;
    }

    // 4. Selection (T0 or T1) + cooperative mode dispersion (zero thread-local 256D arrays)
    if (tid == 0u) {
        for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
            out.cand_scores[k] = (desc.sel_law == SelLaw::T0) ? sm.R_scores[k] : sm.q_scores[k];
        }
        int best_idx = -1;
        float best_s = -1e30f;
        const float* scores = (desc.sel_law == SelLaw::T0) ? sm.R_scores : sm.q_scores;
        for (uint32_t k = 0; k < cand_count && k < V4_P1_MAX_CANDS; ++k) {
            if (!sm.cand_valid[k]) continue;
            if (scores[k] > best_s) {
                best_s = scores[k];
                best_idx = static_cast<int>(k);
            }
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

    if (!park && p_idx >= 0 && desc.sel_law == SelLaw::T1) {
        float best_alt_q = -1e30f;
        int best_alt = -1;
        for (uint32_t k = 0; k < cand_count && k < V4_P1_MAX_CANDS; ++k) {
            if (!sm.cand_valid[k] || static_cast<int>(k) == p_idx) continue;
            if (sm.q_scores[k] <= 0.0f) continue;
            if ((best_q - sm.q_scores[k]) > 0.15f) continue;
            float d = block_dot(sm.cand_z[p_idx], sm.cand_z[k], V4_DIM, sm.warp);
            if ((1.0f - d) < 0.1f) continue;
            if (sm.q_scores[k] > best_alt_q) {
                best_alt_q = sm.q_scores[k];
                best_alt = static_cast<int>(k);
            }
        }
        if (tid == 0u) sm.d_tmp[1] = static_cast<float>(best_alt);
        __syncthreads();
    }

    // Cooperative mode dispersion across valid candidates
    uint32_t valid_n = 0u;
    for (uint32_t k = 0; k < cand_count && k < V4_P1_MAX_CANDS; ++k) {
        if (sm.cand_valid[k]) ++valid_n;
    }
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
    } else if (tid == 0u) {
        out.mode_dispersion = 0.0f;
    }
    if (tid == 0u) {
        out.stale_hint_misses = sm.stale_misses;
        out.primed_used_mask  = sm.primed_mask;
    }

    const int a_idx = static_cast<int>(sm.d_tmp[1]);

    if (park || p_idx < 0) {
        if (tid == 0u) out.new_status = FrontierStatus::PARKED;
        return;
    }

    // 5. Write output item & optional output slab span (zero atomics!)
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
        out.emitted_primary   = 1u;
        out.emitted_alt       = (a_idx >= 0) ? 1u : 0u;
        out.new_status        = FrontierStatus::READY;
        out.local_steps_after = it.frontier.branch_local_steps + 1u;
        out.next_due_ms       = v4_cadence_next_due_ms(desc.batch_lifetime_ms, out.local_steps_after);
        out.primary_act_id    = ActId{desc.batch_id + 1u, static_cast<uint64_t>(item_idx) * 2ULL + 1ULL};
        if (a_idx >= 0) {
            out.alt_act_id = ActId{desc.batch_id + 1u, static_cast<uint64_t>(item_idx) * 2ULL + 2ULL};
        }
        if (write_slab && p_local_row < desc.output_capacity &&
            (desc.output_row_offset + p_local_row) < slabs.rows_per_slab) {
            out.primary_row = desc.output_row_offset + p_local_row;
            const size_t rabs = static_cast<size_t>(desc.output_slab_id) * slabs.rows_per_slab + out.primary_row;
            out_slab_act_ids[rabs] = out.primary_act_id;
        }
        if (write_slab && a_idx >= 0 && room_for_two && a_local_row < desc.output_capacity &&
            (desc.output_row_offset + a_local_row) < slabs.rows_per_slab) {
            out.alt_row = desc.output_row_offset + a_local_row;
            const size_t rabs = static_cast<size_t>(desc.output_slab_id) * slabs.rows_per_slab + out.alt_row;
            out_slab_act_ids[rabs] = out.alt_act_id;
        }
    }
    __syncthreads();

    if (write_slab && p_local_row < desc.output_capacity &&
        (desc.output_row_offset + p_local_row) < slabs.rows_per_slab) {
        const uint32_t prow = desc.output_row_offset + p_local_row;
        const size_t base = (static_cast<size_t>(desc.output_slab_id) * slabs.rows_per_slab + prow) * V4_DIM;
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
            out_slab_z_fp16[base + i] = v4_f32_to_f16(sm.cand_z[p_idx][i]);
        }
    }
    if (write_slab && a_idx >= 0 && room_for_two && a_local_row < desc.output_capacity &&
        (desc.output_row_offset + a_local_row) < slabs.rows_per_slab) {
        const uint32_t arow = desc.output_row_offset + a_local_row;
        const size_t base = (static_cast<size_t>(desc.output_slab_id) * slabs.rows_per_slab + arow) * V4_DIM;
        for (uint32_t i = tid; i < V4_DIM; i += kBlockThreads) {
            out_slab_z_fp16[base + i] = v4_f32_to_f16(sm.cand_z[a_idx][i]);
        }
    }
    (void)out_slab_gen;
    (void)out_slab_valid_len;
}

// ---------------------------------------------------------------------------
// CudaBatchBackend implementation
// ---------------------------------------------------------------------------
class CudaBatchBackend final : public IBatchBackend {
public:
    ~CudaBatchBackend() override { shutdown(); }

    const char* name() const override { return "cuda"; }

    bool init(const BackendInitConfig& cfg, std::string* err) override {
        shutdown();
        if (!cuda_ok(cudaSetDevice(cfg.device_index), "cudaSetDevice", err)) return false;

        cudaDeviceProp prop{};
        if (!cuda_ok(cudaGetDeviceProperties(&prop, cfg.device_index), "cudaGetDeviceProperties", err)) return false;
        device_index_ = cfg.device_index;
        device_name_  = prop.name;

        size_t free_b = 0, total_b = 0;
        if (!cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;

        const uint64_t headroom = std::max<uint64_t>(cfg.headroom_bytes, kMinHeadroomBytes);
        const uint64_t avail_after_headroom = (free_b > headroom) ? (free_b - headroom) : 0ULL;
        const uint64_t requested_cap = (cfg.lease_cap_bytes > 0) ? cfg.lease_cap_bytes : kDefaultMaxLeaseCap;
        lease_cap_bytes_ = std::min<uint64_t>(std::min<uint64_t>(requested_cap, kDefaultMaxLeaseCap),
                                              avail_after_headroom);
        vram_total_bytes_ = static_cast<uint64_t>(total_b);

        const uint64_t total_rows = static_cast<uint64_t>(cfg.n_slabs) * cfg.rows_per_slab;
        const uint64_t need_bytes =
            static_cast<uint64_t>(cfg.n_slabs) * (sizeof(uint64_t) + sizeof(uint32_t)) +
            total_rows * (sizeof(ActId) + static_cast<uint64_t>(V4_DIM) * sizeof(uint16_t)) +
            static_cast<uint64_t>(cfg.max_model_slots) * sizeof(ModelWeightsPacket) +
            static_cast<uint64_t>(V4_PROJ32_DIM * V4_DIM + V4_Q16_DIM * V4_DIM) * sizeof(float) +
            static_cast<uint64_t>(cfg.max_batch_items) * (sizeof(PreparedContextItem) + sizeof(BatchOutputItem));

        if (need_bytes > lease_cap_bytes_) {
            if (err) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "CUDA VRAM lease exceeded: need %.2f MiB > cap %.2f MiB (free %.2f MiB, headroom %.2f MiB)",
                              need_bytes / 1048576.0, lease_cap_bytes_ / 1048576.0,
                              free_b / 1048576.0, headroom / 1048576.0);
                *err = buf;
            }
            return false;
        }

        if (!cuda_ok(cudaStreamCreate(&stream_), "cudaStreamCreate", err)) return false;
        if (!cuda_ok(cudaEventCreate(&ev_start_), "cudaEventCreate(start)", err)) return false;
        if (!cuda_ok(cudaEventCreate(&ev_h2d_), "cudaEventCreate(h2d)", err)) return false;
        if (!cuda_ok(cudaEventCreate(&ev_kern_), "cudaEventCreate(kern)", err)) return false;
        if (!cuda_ok(cudaEventCreate(&ev_d2h_), "cudaEventCreate(d2h)", err)) return false;

        n_slabs_         = cfg.n_slabs;
        rows_per_slab_   = cfg.rows_per_slab;
        max_model_slots_ = cfg.max_model_slots;
        max_batch_items_ = cfg.max_batch_items;

        if (!alloc_dev(&d_slab_gen_, n_slabs_, "d_slab_gen", err)) return false;
        if (!alloc_dev(&d_slab_valid_len_, n_slabs_, "d_slab_valid_len", err)) return false;
        if (!alloc_dev(&d_slab_act_ids_, total_rows, "d_slab_act_ids", err)) return false;
        if (!alloc_dev(&d_slab_z_fp16_, total_rows * V4_DIM, "d_slab_z_fp16", err)) return false;
        if (max_model_slots_ > 0 && !alloc_dev(&d_models_, max_model_slots_, "d_models", err)) return false;
        if (!alloc_dev(&d_proj32_, V4_PROJ32_DIM * V4_DIM, "d_proj32", err)) return false;
        if (!alloc_dev(&d_q16_, V4_Q16_DIM * V4_DIM, "d_q16", err)) return false;
        if (max_batch_items_ > 0) {
            if (!alloc_dev(&d_items_, max_batch_items_, "d_items", err)) return false;
            if (!alloc_dev(&d_out_items_, max_batch_items_, "d_out_items", err)) return false;
        }

        if (!cuda_ok(cudaMemsetAsync(d_slab_gen_, 0, n_slabs_ * sizeof(uint64_t), stream_), "memset gen", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_slab_valid_len_, 0, n_slabs_ * sizeof(uint32_t), stream_), "memset valid_len", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_proj32_, 0, V4_PROJ32_DIM * V4_DIM * sizeof(float), stream_), "memset proj32", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_q16_, 0, V4_Q16_DIM * V4_DIM * sizeof(float), stream_), "memset q16", err)) return false;
        if (!cuda_ok(cudaStreamSynchronize(stream_), "init sync", err)) return false;

        // Capture real kernel register/spill/occupancy attributes
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, v4_batch_kernel) == cudaSuccess) {
            regs_per_thread_   = static_cast<uint32_t>(attr.numRegs);
            local_spill_bytes_ = static_cast<uint32_t>(attr.localSizeBytes);
            int max_blocks = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, v4_batch_kernel, kBlockThreads, 0) == cudaSuccess) {
                const int max_threads_sm = prop.maxThreadsPerMultiProcessor;
                occupancy_est_ = (max_threads_sm > 0)
                                     ? static_cast<float>(max_blocks * kBlockThreads) / static_cast<float>(max_threads_sm)
                                     : 0.0f;
            }
        }
        initialized_ = true;
        return true;
    }

    void shutdown() override {
        if (stream_) {
            cudaSetDevice(device_index_);
            cudaStreamSynchronize(stream_);
        }
        free_dev(d_slab_gen_);
        free_dev(d_slab_valid_len_);
        free_dev(d_slab_act_ids_);
        free_dev(d_slab_z_fp16_);
        free_dev(d_models_);
        free_dev(d_proj32_);
        free_dev(d_q16_);
        free_dev(d_items_);
        free_dev(d_out_items_);
        if (ev_start_) { cudaEventDestroy(ev_start_); ev_start_ = nullptr; }
        if (ev_h2d_)   { cudaEventDestroy(ev_h2d_);   ev_h2d_   = nullptr; }
        if (ev_kern_)  { cudaEventDestroy(ev_kern_);  ev_kern_  = nullptr; }
        if (ev_d2h_)   { cudaEventDestroy(ev_d2h_);   ev_d2h_   = nullptr; }
        if (stream_)   { cudaStreamDestroy(stream_);  stream_   = nullptr; }
        vram_allocated_bytes_ = 0;
        n_slabs_ = rows_per_slab_ = max_model_slots_ = max_batch_items_ = 0;
        initialized_ = false;
    }

    bool upload_slab_meta_and_rows(uint32_t slab_id, uint64_t gen, uint32_t valid_len,
                                   uint32_t row_offset, uint32_t row_count,
                                   const ActId* act_ids, const uint16_t* z_fp16,
                                   std::string* err) override {
        if (!initialized_ || slab_id >= n_slabs_) {
            if (err) *err = "invalid slab_id or uninitialized CUDA backend";
            return false;
        }
        if (static_cast<uint64_t>(row_offset) + row_count > rows_per_slab_) {
            if (err) *err = "slab upload out of bounds";
            return false;
        }
        if (!cuda_ok(cudaMemcpyAsync(d_slab_gen_ + slab_id, &gen, sizeof(gen), cudaMemcpyHostToDevice, stream_), "upload gen", err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(d_slab_valid_len_ + slab_id, &valid_len, sizeof(valid_len), cudaMemcpyHostToDevice, stream_), "upload valid_len", err)) return false;
        if (row_count > 0 && act_ids) {
            const size_t off = static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset;
            if (!cuda_ok(cudaMemcpyAsync(d_slab_act_ids_ + off, act_ids, row_count * sizeof(ActId), cudaMemcpyHostToDevice, stream_), "upload act_ids", err)) return false;
        }
        if (row_count > 0 && z_fp16) {
            const size_t off = (static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset) * V4_DIM;
            if (!cuda_ok(cudaMemcpyAsync(d_slab_z_fp16_ + off, z_fp16, static_cast<size_t>(row_count) * V4_DIM * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_), "upload z_fp16", err)) return false;
        }
        return cuda_ok(cudaStreamSynchronize(stream_), "upload_slab sync", err);
    }

    bool upload_model(uint32_t model_slot_idx, const ModelWeightsPacket& weights, std::string* err) override {
        if (!initialized_ || model_slot_idx >= max_model_slots_) {
            if (err) *err = "invalid model_slot_idx or uninitialized CUDA backend";
            return false;
        }
        if (!cuda_ok(cudaMemcpyAsync(d_models_ + model_slot_idx, &weights, sizeof(weights), cudaMemcpyHostToDevice, stream_), "upload model", err)) return false;
        return cuda_ok(cudaStreamSynchronize(stream_), "upload_model sync", err);
    }

    bool upload_proj32(const GeometryProfile& geom, std::string* err) override {
        if (!initialized_) {
            if (err) *err = "uninitialized CUDA backend";
            return false;
        }
        if (!geom.validate(err)) return false;
        proj32_is_identity_scaled_ = (geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED) ? 1u : 0u;
        if (!cuda_ok(cudaMemcpyAsync(d_proj32_, geom.proj32_mat, sizeof(geom.proj32_mat), cudaMemcpyHostToDevice, stream_), "upload proj32", err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(d_q16_, geom.q16_mat, sizeof(geom.q16_mat), cudaMemcpyHostToDevice, stream_), "upload q16", err)) return false;
        return cuda_ok(cudaStreamSynchronize(stream_), "upload_proj32 sync", err);
    }

    bool execute_batch(const PreparedWorkQueueDescriptor& desc,
                       const PreparedContextItem* items,
                       const SlabReadLease* /*leases*/,
                       uint32_t /*lease_count*/,
                       BatchOutputItem* out_items,
                       BatchProfileStats* stats,
                       std::string* err) override {
        if (!initialized_) {
            if (err) *err = "uninitialized CUDA backend";
            return false;
        }
        if (desc.ready_count == 0u) {
            if (stats) *stats = BatchProfileStats{};
            return true;
        }
        if (desc.ready_count > max_batch_items_) {
            if (err) *err = "ready_count exceeds max_batch_items";
            return false;
        }

        const size_t h2d_bytes = static_cast<size_t>(desc.ready_count) * sizeof(PreparedContextItem);
        const size_t d2h_bytes = static_cast<size_t>(desc.ready_count) * sizeof(BatchOutputItem);

        cudaEventRecord(ev_start_, stream_);
        if (!cuda_ok(cudaMemcpyAsync(d_items_, items, h2d_bytes, cudaMemcpyHostToDevice, stream_), "H2D items", err)) return false;
        cudaEventRecord(ev_h2d_, stream_);

        SlabDeviceView view{};
        view.n_slabs        = n_slabs_;
        view.rows_per_slab  = rows_per_slab_;
        view.slab_gen       = d_slab_gen_;
        view.slab_valid_len = d_slab_valid_len_;
        view.slab_act_ids   = d_slab_act_ids_;
        view.slab_z_fp16    = d_slab_z_fp16_;

        v4_batch_kernel<<<desc.ready_count, kBlockThreads, 0, stream_>>>(
            desc, view, d_slab_gen_, d_slab_valid_len_, d_slab_act_ids_, d_slab_z_fp16_,
            d_items_, d_models_, max_model_slots_,
            d_proj32_, proj32_is_identity_scaled_, d_q16_, d_out_items_);
        if (!cuda_ok(cudaGetLastError(), "v4_batch_kernel launch", err)) return false;
        cudaEventRecord(ev_kern_, stream_);

        if (!cuda_ok(cudaMemcpyAsync(out_items, d_out_items_, d2h_bytes, cudaMemcpyDeviceToHost, stream_), "D2H out_items", err)) return false;
        cudaEventRecord(ev_d2h_, stream_);
        if (!cuda_ok(cudaEventSynchronize(ev_d2h_), "execute_batch sync", err)) return false;

        if (stats) {
            *stats = BatchProfileStats{};
            float h2d_ms = 0.0f, kern_ms = 0.0f, d2h_ms = 0.0f, tot_ms = 0.0f;
            cudaEventElapsedTime(&h2d_ms, ev_start_, ev_h2d_);
            cudaEventElapsedTime(&kern_ms, ev_h2d_, ev_kern_);
            cudaEventElapsedTime(&d2h_ms, ev_kern_, ev_d2h_);
            cudaEventElapsedTime(&tot_ms, ev_start_, ev_d2h_);
            stats->stage_upload_ms      = h2d_ms;
            stats->stage_compute_ms     = kern_ms;
            stats->stage_publish_ms     = d2h_ms;
            stats->total_ms             = tot_ms;
            stats->bytes_h2d            = h2d_bytes;
            stats->bytes_d2h            = d2h_bytes;
            stats->occupancy_est        = occupancy_est_;
            stats->registers_per_thread = regs_per_thread_;
            stats->local_spill_bytes    = local_spill_bytes_;
            stats->vram_allocated_bytes = vram_allocated_bytes_;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                stats->vram_free_bytes = static_cast<uint64_t>(free_b);
            }
            for (uint32_t i = 0; i < desc.ready_count; ++i) {
                stats->stale_hint_misses += out_items[i].stale_hint_misses;
                if (out_items[i].nonfinite_rejected) ++stats->nonfinite_rejects;
                if (out_items[i].emitted_primary) {
                    ++stats->useful_candidates;
                    if (!desc.shadow_only) ++stats->committed_occurrences;
                }
                if (out_items[i].emitted_alt) {
                    ++stats->useful_candidates;
                    if (!desc.shadow_only) ++stats->committed_occurrences;
                }
            }
        }
        return true;
    }

    DeviceMetrics query_device_metrics() const override {
        DeviceMetrics m;
        m.backend_name         = "cuda";
        m.device_name          = device_name_;
        m.vram_total_bytes     = vram_total_bytes_;
        m.vram_allocated_bytes = vram_allocated_bytes_;
        m.lease_cap_bytes      = lease_cap_bytes_;
        m.unified_memory       = false;
        m.max_model_slots      = max_model_slots_;
        m.max_slabs            = n_slabs_;
        m.rows_per_slab        = rows_per_slab_;
        if (initialized_) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                m.vram_free_bytes = static_cast<uint64_t>(free_b);
                m.vram_total_bytes = static_cast<uint64_t>(total_b);
            }
        }
        return m;
    }

    bool download_slab_rows(uint32_t slab_id, uint32_t row_offset, uint32_t row_count,
                            ActId* out_act_ids, uint16_t* out_z_fp16,
                            std::string* err) override {
        if (!initialized_ || slab_id >= n_slabs_) {
            if (err) *err = "invalid slab_id or uninitialized CUDA backend";
            return false;
        }
        if (static_cast<uint64_t>(row_offset) + row_count > rows_per_slab_) {
            if (err) *err = "slab download out of bounds";
            return false;
        }
        if (row_count > 0 && out_act_ids) {
            const size_t off = static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset;
            if (!cuda_ok(cudaMemcpyAsync(out_act_ids, d_slab_act_ids_ + off, row_count * sizeof(ActId), cudaMemcpyDeviceToHost, stream_), "download act_ids", err)) return false;
        }
        if (row_count > 0 && out_z_fp16) {
            const size_t off = (static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset) * V4_DIM;
            if (!cuda_ok(cudaMemcpyAsync(out_z_fp16, d_slab_z_fp16_ + off, static_cast<size_t>(row_count) * V4_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_), "download z_fp16", err)) return false;
        }
        return cuda_ok(cudaStreamSynchronize(stream_), "download_slab sync", err);
    }

private:
    template <typename T>
    bool alloc_dev(T** ptr, size_t count, const char* what, std::string* err) {
        if (count == 0) { *ptr = nullptr; return true; }
        const size_t bytes = count * sizeof(T);
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), what, err)) return false;
        vram_allocated_bytes_ += bytes;
        return true;
    }

    template <typename T>
    static void free_dev(T*& ptr) {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    }

    bool         initialized_ = false;
    int          device_index_ = 0;
    std::string  device_name_;
    uint32_t     n_slabs_ = 0;
    uint32_t     rows_per_slab_ = 0;
    uint32_t     max_model_slots_ = 0;
    uint32_t     max_batch_items_ = 0;
    uint8_t      proj32_is_identity_scaled_ = 1;
    uint64_t     vram_total_bytes_ = 0;
    uint64_t     vram_allocated_bytes_ = 0;
    uint64_t     lease_cap_bytes_ = 0;
    uint32_t     regs_per_thread_ = 0;
    uint32_t     local_spill_bytes_ = 0;
    float        occupancy_est_ = 0.0f;

    cudaStream_t stream_   = nullptr;
    cudaEvent_t  ev_start_ = nullptr;
    cudaEvent_t  ev_h2d_   = nullptr;
    cudaEvent_t  ev_kern_  = nullptr;
    cudaEvent_t  ev_d2h_   = nullptr;

    uint64_t*            d_slab_gen_       = nullptr;
    uint32_t*            d_slab_valid_len_ = nullptr;
    ActId*               d_slab_act_ids_   = nullptr;
    uint16_t*            d_slab_z_fp16_    = nullptr;
    ModelWeightsPacket*  d_models_         = nullptr;
    float*               d_proj32_         = nullptr;
    float*               d_q16_            = nullptr;
    PreparedContextItem* d_items_          = nullptr;
    BatchOutputItem*     d_out_items_      = nullptr;
};

}  // namespace

std::unique_ptr<IBatchBackend> create_cuda_backend() {
    return std::unique_ptr<IBatchBackend>(new CudaBatchBackend());
}

}  // namespace v4
