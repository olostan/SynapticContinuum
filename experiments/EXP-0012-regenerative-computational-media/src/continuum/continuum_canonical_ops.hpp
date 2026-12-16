#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore v2: Canonical Multi-Backend Operator
// Semantics & Shared Transition Contract (CPU Reference, CUDA, Metal)
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED PENDING AUTHORIZATION]
// ============================================================================
// Addresses PI Review #7725190846 P0 #1 ("One canonical semantics, not three
// different cognitive engines"):
//   Every backend (CPU, CUDA, Metal) MUST implement the EXACT transition rules
//   defined here so CPU, CUDA, and Metal execute ONE continuum with explicit
//   FP tolerance (<= 1e-4f single-step), NOT three diverging simulators.
//
// Canonical Invariants enforced across ALL 3 backends:
//   1. Disjoint Logical ID Allocation:
//      - Host allocates EVEN IDs: 2, 4, 6, ... (next_host_logical_id += 2)
//      - Device allocates ODD IDs: 1, 3, 5, ... (next_device_logical_id += 2)
//      Zero ID collisions between host ingress/morpho and GPU-resident work!
//   2. Activation & Causal DAG Invariant:
//      - OP_FRONTIER_PROPAGATE ALWAYS allocates a real first-class Activation
//        (ProvenanceV2::IMAGINED_FUTURE or WEAK_SPECULATIVE), links explicit
//        causal_succ_ids on parent_act, and advances next_ready_time by
//        1.0 / (region.cadence_rate * traj.cadence_scale) (NEVER current time).
//      - Convergence NEVER mutates an existing head's alt_parent_act_id to a
//        newer activation; it allocates a NEW convergence Activation whose
//        parent_act_id and alt_parent_act_id are BOTH strictly earlier heads!
//      - OBSERVED Activation y_outcome, m_snap, orig_node_logical_id, and
//        orig_geom_version are write-once IMMUTABLE.
//   3. Recurring Per-Head Geometric-History Chain:
//      - Each new head enqueues OP_GEOM_PREDICT_RESOLVE -> OP_HIST_ATTN_DEREF
//        -> OP_FRONTIER_PROPAGATE (ordered by dep_act_id / stage_phase, NOT
//        ready_time + epsilon!).
//      - Both ACTIVE and WEAK_SPECULATIVE trajectories enqueue OP_WEAK_FORK_EVAL.
//      - Weak forks are real Trajectory records (NEVER MORPHO_SPAWN_EDGE!).
//   4. Evidence-Bound Learning & Full FreezeMask:
//      - OP_PLASTICITY_GEOM_UPD binds strictly via PendingPrediction
//        (event_correlation_id + accept_window + one-shot consumed=1), NEVER
//        training IMAGINED_FUTURE/WEAK_SPECULATIVE as OBSERVED truth.
//      - Updates ALL 6 regional mod_local[0..5] dims, adapts law_logits when
//        !investigator_fixed && !(freeze & FREEZE_LAW_SELECTION), and honors
//        all 9 FreezeMask bits.
//   5. Multi-Modal History + SlowManifold + ColdSummary + Multi-DimGroup:
//      - OP_HIST_ATTN_DEREF uses visit-specific Activation fragments (h_carry,
//        m_snap), RELATIVE causal distance (head_depth - hist_depth), preserves
//        bimodal (y_mode1, y_mode2, p_mode1), blends SlowManifoldV2 readout,
//        and falls back to ColdSummaryPage when hot matches are sparse.
// ============================================================================

#include "continuum_math_common.hpp"

#include <cmath>
#include <cstdint>

namespace so19::continuum::v2 {

// Activation flag bits (shared across CPU, CUDA, Metal)
static constexpr uint8_t ACT_FLAG_HAS_IN      = 1u << 0;
static constexpr uint8_t ACT_FLAG_HAS_CTX     = 1u << 1;
static constexpr uint8_t ACT_FLAG_HAS_OUT     = 1u << 2;
static constexpr uint8_t ACT_FLAG_INTERRUPTED = 1u << 3;
static constexpr uint8_t ACT_FLAG_REACTIVATED = 1u << 4;
static constexpr uint8_t ACT_FLAG_REVISED     = 1u << 5;
static constexpr uint8_t ACT_FLAG_PINNED_EXC  = 1u << 6;
static constexpr uint8_t ACT_FLAG_GROUNDED    = 1u << 7; // Write-once immutability lock!

// WorkItem flag bits (shared across CPU, CUDA, Metal)
static constexpr uint16_t WFLAG_NONE               = 0u;
static constexpr uint16_t WFLAG_RESOLVE_HEAD       = 1u << 0; // Resolve head / update PendingPrediction::target_node_id
static constexpr uint16_t WFLAG_EXACT_MSG_IDX      = 1u << 1; // act_logical_id holds exact seg_message index
static constexpr uint16_t WFLAG_PENDING_PRED_BOUND = 1u << 2; // Linked to a PendingPrediction
static constexpr uint16_t WFLAG_RETRO_CONTRA       = 1u << 3; // Contradiction-triggered retro traversal

// ============================================================================
// 1. CANONICAL MULTI-DIMGROUP GEOMETRIC DISTANCE & AFFINITY (Seed A)
// ============================================================================
// Incorporates primary 16D embed AND any extra acquired DimGroupPage coords so
// extra dimension groups causally influence prediction, retrieval, and growth!
SC_HD float sc_canon_multigroup_dist2(
    const float* z_primary_a,
    const float* z_primary_b,
    const float* diag_prec_primary,
    const float* z_extra_a,      // nullable if dim_group_count == 1
    const float* z_extra_b,      // nullable
    uint32_t extra_active_dims)
{
    float d2 = 0.0f;
    for (uint32_t d = 0; d < DIM_TILE; ++d) {
        float diff = z_primary_a[d] - z_primary_b[d];
        float p = (diag_prec_primary != nullptr && diag_prec_primary[d] > 0.05f) ? diag_prec_primary[d] : 1.0f;
        d2 += p * diff * diff;
    }
    if (z_extra_a != nullptr && z_extra_b != nullptr && extra_active_dims > 0u) {
        uint32_t lim = (extra_active_dims < DIM_TILE) ? extra_active_dims : DIM_TILE;
        float w_extra = 0.5f;
        for (uint32_t d = 0; d < lim; ++d) {
            float diff = z_extra_a[d] - z_extra_b[d];
            d2 += w_extra * diff * diff;
        }
    }
    return d2;
}

// ============================================================================
// 2. CANONICAL LEARNED TRANSITION DISPLACEMENT (Seed A — beyond inertial drift)
// ============================================================================
// Combines continuous regional flow F(z_head, z_vel, ctx, mod, law_mix) WITH
// learned directed edge displacement delta_z (weighted by directed edge weight).
SC_HD void sc_canon_predict_geometry_with_transition(
    const float* z_head,
    const float* z_vel,
    const float* edge_delta_z,   // nullable if no outgoing directed edge matched
    float edge_weight,
    const float* carried_ctx,
    const float* mod_local,
    const float* law_mix,
    float phase_re,
    float phase_im,
    float* z_next_out)
{
    float base_next[DIM_TILE];
    sc_predict_next_geometry(z_head, z_vel, carried_ctx, mod_local, law_mix, phase_re, phase_im, base_next);
    float e_gain = (edge_delta_z != nullptr && edge_weight > 0.05f)
                       ? sc_clampf(0.45f * edge_weight, 0.0f, 0.65f)
                       : 0.0f;
    float norm_sq = 0.0f;
    for (uint32_t d = 0; d < DIM_TILE; ++d) {
        float v = base_next[d] + (e_gain > 0.0f ? e_gain * edge_delta_z[d] : 0.0f);
        z_next_out[d] = v;
        norm_sq += v * v;
    }
    float inv_n = (norm_sq > 1e-8f) ? (1.0f / sqrtf(norm_sq)) : 1.0f;
    for (uint32_t d = 0; d < DIM_TILE; ++d) z_next_out[d] *= inv_n;
}

// ============================================================================
// 3. CANONICAL SLOW MANIFOLD READOUT (so quiet training causally shapes predict!)
// ============================================================================
SC_HD void sc_canon_slow_manifold_eval(
    const SlowManifoldV2& sm,
    const float* x_obs,
    const float* c_obs,
    float* y_out)
{
    float h[SLOW_RANK_V2];
    for (uint32_t r = 0; r < SLOW_RANK_V2; ++r) {
        float vx = 0.0f;
        float wc = 0.0f;
        for (uint32_t i = 0; i < D_OBS_V2; ++i) vx += sm.V[r][i] * x_obs[i];
        for (uint32_t j = 0; j < D_CTX_V2; ++j) wc += sm.W[r][j] * c_obs[j];
        h[r] = tanhf(vx) * tanhf(wc);
    }
    float norm_sq = 0.0f;
    for (uint32_t o = 0; o < D_OUT_V2; ++o) {
        float acc = sm.b[o];
        for (uint32_t r = 0; r < SLOW_RANK_V2; ++r) acc += sm.U[o][r] * h[r];
        float v = tanhf(acc);
        y_out[o] = v;
        norm_sq += v * v;
    }
    float inv_n = (norm_sq > 1e-8f) ? (1.0f / sqrtf(norm_sq)) : 1.0f;
    for (uint32_t o = 0; o < D_OUT_V2; ++o) y_out[o] *= inv_n;
}

// ============================================================================
// 4. CANONICAL 6D REGIONAL MODULATION & LAW LOGIT ADAPTATION
// ============================================================================
// Updates ALL 6 regional modulation dimensions (SURPRISE, NOVELTY, SALIENCE,
// CONSOL_DRIVE, UNCERTAINTY, HABITUATION) and adapts law_logits when not
// investigator_fixed and not frozen by FREEZE_LAW_SELECTION.
SC_HD void sc_canon_update_region_mod_and_laws(
    RegionV2& reg,
    float surprise,
    float novelty,
    float salience,
    float uncertainty,
    float is_quiet_f,
    float global_mod_override,
    uint32_t effective_freeze_mask)
{
    const float s_cl = sc_clampf(surprise, 0.0f, 2.0f) * global_mod_override;
    const float n_cl = sc_clampf(novelty, 0.0f, 2.0f) * global_mod_override;
    const float m_cl = sc_clampf(salience, 0.0f, 2.0f) * global_mod_override;
    const float u_cl = sc_clampf(uncertainty, 0.0f, 1.5f) * global_mod_override;

    reg.mod_local[MOD_SURPRISE]     = 0.72f * reg.mod_local[MOD_SURPRISE]     + 0.28f * s_cl;
    reg.mod_local[MOD_NOVELTY]      = 0.75f * reg.mod_local[MOD_NOVELTY]      + 0.25f * n_cl;
    reg.mod_local[MOD_SALIENCE]     = 0.70f * reg.mod_local[MOD_SALIENCE]     + 0.30f * m_cl;
    reg.mod_local[MOD_CONSOL_DRIVE] = 0.80f * reg.mod_local[MOD_CONSOL_DRIVE] + 0.20f * (is_quiet_f * global_mod_override);
    reg.mod_local[MOD_UNCERTAINTY]  = 0.75f * reg.mod_local[MOD_UNCERTAINTY]  + 0.25f * u_cl;
    reg.mod_local[MOD_HABITUATION]  = sc_clampf(0.90f * reg.mod_local[MOD_HABITUATION] + 0.10f * (1.0f - n_cl * 0.5f), 0.0f, 1.0f);
    reg.err_ema = 0.85f * reg.err_ema + 0.15f * sc_clampf(surprise, 0.0f, 2.0f);

    // Advance phase oscillator strictly by omega_phase (decoupled from cadence_rate and tau_sens!)
    const float dtheta = 0.08f * reg.omega_phase;
    const float c = cosf(dtheta);
    const float s = sinf(dtheta);
    const float nr = reg.phase_re * c - reg.phase_im * s;
    const float ni = reg.phase_re * s + reg.phase_im * c;
    const float pn = sqrtf(nr * nr + ni * ni);
    reg.phase_re = (pn > 1e-6f) ? (nr / pn) : 1.0f;
    reg.phase_im = (pn > 1e-6f) ? (ni / pn) : 0.0f;

    // Native law-logit adaptation with hysteresis (skipped if investigator_fixed or FREEZE_LAW_SELECTION)
    if (reg.investigator_fixed == 0u && (effective_freeze_mask & FREEZE_LAW_SELECTION) == 0u) {
        const float lr_law = 0.04f;
        reg.law_logits[LAW_FAST_SENS]    += lr_law * (0.4f * (1.0f - is_quiet_f) - 0.15f * reg.err_ema);
        reg.law_logits[LAW_PHASE_BIND]   += lr_law * (0.35f * reg.mod_local[MOD_UNCERTAINTY] - 0.10f * is_quiet_f);
        reg.law_logits[LAW_PRED_CODE]    += lr_law * (0.45f * reg.mod_local[MOD_SURPRISE] - 0.10f * reg.mod_local[MOD_HABITUATION]);
        reg.law_logits[LAW_CONSOL_SLOW]  += lr_law * (0.50f * reg.mod_local[MOD_CONSOL_DRIVE] - 0.12f * reg.mod_local[MOD_NOVELTY]);
        reg.law_logits[LAW_RETRO_CREDIT] += lr_law * (0.40f * reg.mod_local[MOD_SURPRISE] * reg.mod_local[MOD_SALIENCE]);
        reg.law_logits[LAW_GEOM_FLOW]    += lr_law * (0.35f * reg.mod_local[MOD_NOVELTY] * (1.0f - is_quiet_f));

        reg.hyst_accum += 0.25f * (reg.mod_local[MOD_SURPRISE] + reg.mod_local[MOD_NOVELTY] + is_quiet_f);
        if (reg.hyst_accum >= 0.12f) {
            reg.hyst_accum = 0.0f;
            float max_l = -1e9f;
            for (uint32_t k = 0; k < NUM_LAWS_V2; ++k) {
                if ((reg.enabled_law_mask & (1u << k)) != 0u) {
                    reg.law_logits[k] = sc_clampf(reg.law_logits[k], -3.0f, 3.0f);
                    if (reg.law_logits[k] > max_l) max_l = reg.law_logits[k];
                }
            }
            float sum_e = 0.0f;
            float tmp[NUM_LAWS_V2]{};
            for (uint32_t k = 0; k < NUM_LAWS_V2; ++k) {
                if ((reg.enabled_law_mask & (1u << k)) != 0u) {
                    tmp[k] = expf(reg.law_logits[k] - max_l);
                    sum_e += tmp[k];
                }
            }
            if (sum_e > 1e-8f) {
                for (uint32_t k = 0; k < NUM_LAWS_V2; ++k) reg.law_mix[k] = tmp[k] / sum_e;
            }
        }
    }
}

// ============================================================================
// 5. CANONICAL CADENCE NEXT-READY-TIME & WEAK FORK LIFECYCLE RULES
// ============================================================================
SC_HD double sc_canon_next_ready_time(double native_time, float region_cadence_rate, float traj_cadence_scale) {
    float eff = sc_clampf(region_cadence_rate * traj_cadence_scale, 0.05f, 8.0f);
    return native_time + (1.0 / static_cast<double>(eff));
}

// Canonical weak-fork decision:
//   returns 0 = keep WEAK_SPECULATIVE, 1 = PROMOTE to ACTIVE, 2 = EXPIRE, 3 = DORMANT (terminal horizon)
// Explicitly distinguishes low confidence / horizon exhaustion (DORMANT/EXPIRE) from contradicted DEAD_END!
SC_HD uint8_t sc_canon_eval_weak_fork_decision(
    float energy,
    float prob_env,
    float priority,
    uint32_t horizon_depth,
    uint32_t max_horizon_budget,
    float promote_thresh,
    float expire_thresh)
{
    if (horizon_depth >= max_horizon_budget) return 3u; // DORMANT (horizon exhausted, NOT contradicted DEAD_END)
    float promo_score = 0.50f * energy + 0.30f * priority + 0.20f * prob_env;
    if (promo_score >= promote_thresh) return 1u;       // PROMOTE to ACTIVE
    if (energy <= expire_thresh && priority < 0.35f) return 2u; // EXPIRE
    return 0u;
}

// Canonical observation -> initial latent geometry projection (shared by CPU, CUDA, Metal)
SC_HD void sc_canon_project_obs_to_z(
    const float* x_obs,
    const float* c_obs,
    uint8_t has_ctx,
    float* z_out)
{
    float n2 = 0.0f;
    for (uint32_t d = 0; d < DIM_TILE; ++d) {
        float v = 0.0f;
        if (d < D_OBS_V2) {
            v = x_obs[d];
        } else if (d < D_OBS_V2 + D_CTX_V2) {
            v = (has_ctx != 0u && c_obs != nullptr) ? c_obs[d - D_OBS_V2] : 0.0f;
        } else {
            uint32_t k = d - (D_OBS_V2 + D_CTX_V2);
            float xk = x_obs[k % D_OBS_V2];
            float ck = (has_ctx != 0u && c_obs != nullptr) ? c_obs[k % D_CTX_V2] : 0.0f;
            v = 0.5f * (xk - ck);
        }
        z_out[d] = v;
        n2 += v * v;
    }
    float inv_n = (n2 > 1e-8f) ? (1.0f / sqrtf(n2)) : 1.0f;
    for (uint32_t d = 0; d < DIM_TILE; ++d) z_out[d] *= inv_n;
}

// Canonical evidence-bound PendingPrediction match check (one-shot, exact correlation + committed + window)
SC_HD bool sc_canon_pending_pred_matches(
    const PendingPrediction& pp,
    uint64_t event_correlation_id,
    uint64_t obs_traj_id,
    double obs_time)
{
    if (pp.valid == 0u || pp.consumed != 0u || pp.pred_committed == 0u) return false;
    if (pp.provenance == static_cast<uint8_t>(ProvenanceV2::IMAGINED_FUTURE) ||
        pp.provenance == static_cast<uint8_t>(ProvenanceV2::WEAK_SPECULATIVE) ||
        pp.provenance == static_cast<uint8_t>(ProvenanceV2::RETROSPECTIVE_REVISION)) {
        return false; // NEVER train imagined/speculative hypotheses as OBSERVED truth!
    }
    if (event_correlation_id != 0u) {
        // Strict exact correlation match when caller supplies a correlation token (NO fallback!)
        if (pp.event_correlation_id != event_correlation_id) return false;
    } else if (pp.traj_id != 0u && obs_traj_id != 0u && pp.traj_id != obs_traj_id) {
        return false;
    }
    double dt = obs_time - pp.expected_time;
    if (dt < 0.0) dt = -dt;
    return dt <= pp.accept_window;
}

// ============================================================================
// 6. CANONICAL LEARNED-GEOMETRY SEGMENT LSH & SALIENCE Z-SCORE
// ============================================================================
SC_HD uint32_t sc_pack_node_ref(uint32_t page_idx, uint32_t slot_idx) {
    return (page_idx << 6u) | (slot_idx & 63u);
}

SC_HD uint32_t sc_unpack_node_page(uint32_t packed) {
    return packed >> 6u;
}

SC_HD uint32_t sc_unpack_node_slot(uint32_t packed) {
    return packed & 63u;
}

// Computes 4-bit LSH bucket from dot(seg.lsh_planes[b], z - seg.centroid_geom) >= 0.0f
// with deterministic orthogonal unit-norm fallback if seg.lsh_planes[b] is zero.
// Optionally writes |dot_b| to out_margins[0..SEG_LSH_BITS-1] for multi-probe lookup.
SC_HD uint32_t sc_canon_seg_lsh_bucket(
    const PhysicalSegmentV2& seg,
    const float* z,
    float* out_margins = nullptr)
{
    uint32_t bucket = 0u;
    for (uint32_t b = 0u; b < SEG_LSH_BITS; ++b) {
        float pnorm2 = 0.0f;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < DIM_TILE; ++d) {
            const float pv = seg.lsh_planes[b][d];
            pnorm2 += pv * pv;
            dot += pv * (z[d] - seg.centroid_geom[d]);
        }
        if (pnorm2 <= 1e-10f) {
            // Deterministic orthogonal unit-norm fallback plane across 16D tile
            const uint32_t base = (b * 4u) & 15u;
            const float dz0 = z[(base + 0u) & 15u] - seg.centroid_geom[(base + 0u) & 15u];
            const float dz1 = z[(base + 1u) & 15u] - seg.centroid_geom[(base + 1u) & 15u];
            const float dz2 = z[(base + 2u) & 15u] - seg.centroid_geom[(base + 2u) & 15u];
            const float dz3 = z[(base + 3u) & 15u] - seg.centroid_geom[(base + 3u) & 15u];
            dot = 0.5f * (dz0 + dz1 - dz2 - dz3);
        }
        if (dot >= 0.0f) {
            bucket |= (1u << b);
        }
        if (out_margins != nullptr) {
            out_margins[b] = (dot >= 0.0f) ? dot : -dot;
        }
    }
    return bucket;
}

SC_HD float sc_canon_salience_zscore(float max_ref_salience, float mag_mean, float mag_std) {
    const float denom = (mag_std > 0.25f) ? mag_std : 0.25f;
    return sc_clampf((max_ref_salience - mag_mean) / denom, -4.0f, 6.0f);
}

} // namespace so19::continuum::v2
