#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore v2: Device-Portable Mathematical Primitives,
// Typed Work Descriptors, Batching & Native Mutation Proposal Contracts
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED PENDING AUTHORIZATION]
// ============================================================================
// Shared between CPU reference (backend_cpu.hpp), NVIDIA CUDA (backend_cuda.cu),
// and Apple Metal (mirrored identically in backend_metal.metal).
//
// Zero virtual dispatch, zero C++ function pointers, pure POD descriptors so
// warps / SIMD-groups execute homogeneous (op_id, dim_group) WorkBatches!
// ============================================================================

#include "continuum_arena.hpp"

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SC_HD __host__ __device__ __forceinline__
#else
#define SC_HD inline
#endif

namespace so19::continuum::v2 {

// ============================================================================
// 1. TYPED NATIVE WORK DESCRIPTORS & BATCHING CONTRACT (Review 2 §1, §4)
// ============================================================================
enum OpTypeV2 : uint16_t {
    OP_NONE                  = 0,
    OP_GEOM_PREDICT_RESOLVE  = 1, // Seed A: predict continuous z_next + top-k soft node resolution
    OP_HIST_ATTN_DEREF       = 2, // Seed C: exact+spatial attention + cross-trajectory factor deref
    OP_FRONTIER_PROPAGATE    = 3, // Independent trajectory & weak-fork advancement + multi-horizon
    OP_WEAK_FORK_EVAL        = 4, // Seed D: promote / converge / expire weak speculative forks
    OP_RETRO_CAUSAL_TRAVERSE = 5, // Runnable backward causal credit traversal + alternative spawn
    OP_PLASTICITY_GEOM_UPD   = 6, // Local plasticity + predictive geometry + edge eligibility + morpho propose
    OP_SEGMENT_MSG_DELIVER   = 7, // Sparse async cross-segment message delivery into frontier
    OP_QUIET_CONSOLIDATE     = 8, // Endogenous quiet recombination & SlowManifold consolidation
    OP_COUNT                 = 9
};

// Compact POD work item queued in the native RunnableFrontier
struct WorkItem {
    uint16_t op_type = OP_NONE;
    uint16_t dim_group_id = 0;         // Shape/dimension group for homogeneous GPU batching
    uint32_t segment_id = 0;           // Physical locality affinity
    uint32_t region_id = 0;            // Overlapping semantic region context
    uint64_t traj_logical_id = 0;
    uint64_t act_logical_id = 0;
    uint64_t node_logical_id = 0;
    uint64_t dep_act_id = 0;           // Explicit causal dependency (NOT ready_time+epsilon!)
    uint32_t dep_stage_required = 0;   // StageMaskV2 bits required on dep_act_id before dispatch!
    uint32_t expected_traj_gen = 0;    // Stale-work generation guard (Review 3 P1)
    uint32_t stage_phase = 0;          // 0=geom, 1=hist/pred, 2=propagate/eval, 3=plasticity
    uint64_t event_correlation_id = 0; // Transaction correlation ID for scoped readout/grounding
    double   ready_time = 0.0;         // Native causal readiness timestamp (cadence-controlled!)
    double   expire_time = 0.0;        // Explicit expiration (prevents immortal rumination)
    float    priority = 0.0f;          // Native selection priority (NEVER overwritten by backend!)
    float    prob_env = 0.5f;          // Environmental probability (distinct from priority!)
    uint8_t  is_rare_protected = 0;    // 1 = routed to protected rare-priority lane (anti-starvation!)
    uint8_t  horizon_step = 0;         // Current variable-depth horizon step
    uint16_t flags = 0;
};

// Homogeneous batch header dispatched to CPU / CUDA / Metal backend
struct WorkBatchHeader {
    uint16_t op_type = OP_NONE;
    uint16_t dim_group_id = 0;
    uint32_t stage_phase = 0;          // Batches NEVER span different stage_phases!
    uint32_t item_offset = 0;          // Offset into compacted device/host WorkItem array
    uint32_t item_count = 0;           // Supports batch_size == 1 up to max_frontier_items!
    uint32_t rare_lane_count = 0;      // Items guaranteed execution from protected rare lane
    double   batch_native_time = 0.0;
};

// ============================================================================
// 2. DEVICE-EMITTED NATIVE MORPHOGENESIS PROPOSALS (Hybrid Device->Commit)
// ============================================================================
enum MorphoProposalKind : uint8_t {
    MORPHO_NONE = 0,
    MORPHO_SPROUT_SHADOW = 1,          // Triggered by sustained reducible residual or geometric gap (Seed A)
    MORPHO_SPLIT_BIMODAL = 2,          // Triggered by persistent bimodal outcome cluster
    MORPHO_MERGE_EQUIV = 3,            // Contextual predictive equivalence (produces NodeRemap!)
    MORPHO_EXPAND_DIM = 4,             // Local subspace or new DimGroupPage expansion
    MORPHO_DORMANT_PRUNE = 5,          // Reversible dormancy of unused node
    MORPHO_PIN_EXCEPTION = 6,          // Protect rare high-salience pattern
    MORPHO_SPAWN_EDGE = 7              // New directed A->B edge
};

struct MorphoProposal {
    uint8_t  kind = MORPHO_NONE;
    uint8_t  has_ctx = 0;
    uint16_t dim_group_id = 0;
    uint32_t segment_id = 0;
    uint32_t region_id = 0;
    uint64_t primary_node_id = 0;
    uint64_t secondary_node_id = 0;    // For MERGE or SPAWN_EDGE (directed primary -> secondary!)
    uint64_t trigger_act_id = 0;
    float    score = 0.0f;             // Proposal urgency/gain score
    float    z_target[DIM_TILE]{};     // Continuous geometric coordinates for sprouting/splitting
    float    x_proto[D_OBS_V2]{};
    float    c_proto[D_CTX_V2]{};
    float    y_target[D_OUT_V2]{};
    float    consequence_mag = 0.0f;
};

// ============================================================================
// 3. SHARED DEVICE-PORTABLE MATHEMATICAL KERNELS (CPU & CUDA; mirrored in MSL)
// ============================================================================
SC_HD float sc_clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

SC_HD float sc_sigmoid(float x) {
    float cx = sc_clampf(x, -12.0f, 12.0f);
    return 1.0f / (1.0f + expf(-cx));
}

// Seed B: Multi-scale variable-depth temporal & causal decay kernel
// Salient distant causal contributors can override baseline exponential decay.
SC_HD float sc_temporal_depth_weight(float dt, float depth, float tau, float lambda, float salience_override) {
    float safe_tau = (tau > 0.25f) ? tau : 0.25f;
    float safe_lam = (lambda > 0.25f) ? lambda : 0.25f;
    float base = expf(-((dt > 0.0f ? dt : 0.0f) / safe_tau) - ((depth > 0.0f ? depth : 0.0f) / safe_lam));
    float sal = sc_clampf(salience_override, 0.0f, 1.0f);
    return base + (1.0f - base) * (0.35f * sal);
}

// Seed A: Anisotropic geometric affinity kernel (affinity != calibrated probability!)
SC_HD float sc_geom_affinity(const float* z_a, const float* z_b, const float* diag_prec, float sigma) {
    float d2 = 0.0f;
    for (uint32_t d = 0; d < DIM_TILE; ++d) {
        float diff = z_a[d] - z_b[d];
        float p = (diag_prec != nullptr && diag_prec[d] > 0.05f) ? diag_prec[d] : 1.0f;
        d2 += p * diff * diff;
    }
    float denom = 2.0f * sigma * sigma;
    if (denom < 1e-4f) denom = 1e-4f;
    return expf(-d2 / denom);
}

// Seed A: Continuous latent geometric prediction z_next = F(z_head, z_vel, ctx, mod, region_law)
SC_HD void sc_predict_next_geometry(
    const float* z_head,
    const float* z_vel,
    const float* carried_ctx,
    const float* mod_vec,
    const float* law_mix,
    float phase_re,
    float phase_im,
    float* z_next_out)
{
    float flow_gain = 0.35f + 0.45f * law_mix[LAW_GEOM_FLOW] + 0.20f * law_mix[LAW_FAST_SENS];
    float phase_gain = 0.25f * law_mix[LAW_PHASE_BIND];
    float ctx_gain = 0.22f * (1.0f + 0.30f * mod_vec[MOD_SURPRISE]);
    float norm_sq = 0.0f;
    for (uint32_t d = 0; d < DIM_TILE; ++d) {
        float rot = 0.0f;
        if ((d & 1u) == 0u && (d + 1u) < DIM_TILE) {
            rot = z_head[d] * phase_re - z_head[d + 1u] * phase_im - z_head[d];
        } else if ((d & 1u) == 1u) {
            rot = z_head[d - 1u] * phase_im + z_head[d] * phase_re - z_head[d];
        }
        float v = z_head[d] + flow_gain * z_vel[d] + ctx_gain * carried_ctx[d % D_CARRY_V2] + phase_gain * rot;
        z_next_out[d] = v;
        norm_sq += v * v;
    }
    float inv_n = (norm_sq > 1e-8f) ? (1.0f / sqrtf(norm_sq)) : 1.0f;
    for (uint32_t d = 0; d < DIM_TILE; ++d) z_next_out[d] *= inv_n;
}

// Seed C: Correlation-aware cross-trajectory factor weight
// Downweights repeated correlated evidence sharing the same root/ancestry!
SC_HD float sc_corr_aware_factor_weight(
    float geom_aff,
    float ctx_cos,
    float mod_match,
    float time_decay,
    float credit,
    uint32_t shared_ancestry_hits)
{
    // Sublinear multiplicity correction: 1 / sqrt(1 + shared_hits) prevents double-counting!
    float indep_corr = 1.0f / sqrtf(1.0f + static_cast<float>(shared_ancestry_hits));
    float ctx_pos = (ctx_cos > -0.25f) ? (0.5f + 0.5f * ctx_cos) : 0.05f;
    float w = geom_aff * ctx_pos * (0.65f + 0.35f * mod_match) * time_decay * sc_clampf(credit, 0.05f, 1.5f) * indep_corr;
    return (w > 1e-6f) ? w : 0.0f;
}

// Separate calibrated environmental likelihood vs native exploration priority (Seed A & D)
SC_HD float sc_exploration_priority(
    float salience_zscore,
    float uncertainty,
    float surprise,
    float mod_salience,
    float habituation)
{
    float sal_term = sc_sigmoid(salience_zscore);
    float raw = 0.42f * sal_term + 0.25f * sc_clampf(uncertainty, 0.0f, 1.0f) +
                0.20f * sc_clampf(surprise, 0.0f, 1.5f) + 0.18f * sc_clampf(mod_salience, 0.0f, 1.5f) -
                0.15f * sc_clampf(habituation, 0.0f, 1.0f);
    return sc_clampf(raw, 0.001f, 1.0f);
}

// ============================================================================
// 4. MUTATION ACCUMULATOR RECORD (Concurrent Plasticity Commit Semantics)
// ============================================================================
// Prevents lost updates across concurrent trajectories/warps:
//   - Deterministic mode: each work item writes a NodeDeltaRecord; committed in
//     canonical (node_logical_id, act_logical_id) order!
//   - Fast device mode: atomicAdd into device-resident per-node accumulator buffers!
struct NodeDeltaRecord {
    uint64_t node_logical_id = 0;
    uint64_t act_logical_id = 0;
    float    lr_eff = 0.0f;
    float    err_norm = 0.0f;
    float    d_embed[DIM_TILE]{};
    float    d_y_proto[D_OUT_V2]{};
    float    d_fatigue = 0.0f;
    float    d_meta_tag = 0.0f;
};

} // namespace so19::continuum::v2
