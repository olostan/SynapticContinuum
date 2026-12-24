#pragma once
// SynapticContinuum V4 — Embedded MSL 3.2 compute shader source (Wave B1.2).
// Zero external dependencies; compiled at runtime via newLibraryWithSource.
//
// C5 contract: ZERO per-row/per-thread lease atomics in GPU gather kernels.
// Pure read-only PhysHint validation (slab_id, slab_gen, row_idx < valid_len, ActId).
//
// Each batch item executes on one 128-thread threadgroup (4 simdgroups of 32 lanes).
// P2a/P2b+H rows are partitioned across all 4 simdgroups with coalesced float4 dot
// products (zero cross-simdgroup reduction inside matvec loop, 0 MSL atomics).

namespace v4::metal_detail {

static const char* const kV4MetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint V4_DIM          = 256u;
constant uint V4_PROJ32_DIM   = 32u;
constant uint V4_Q16_DIM      = 16u;
constant uint V4_F0_DIM       = 128u;
constant uint V4_F1_SLOTS     = 12u;
constant uint V4_F1_SLOT_W    = 56u;
constant uint V4_F1_BASE_DIM  = 704u;
constant uint V4_DISCOVERY_ROUTE_COUNT = 10u;
constant uint V4_M_DIM        = 6u;
constant uint V4_H_MAX_DIM    = 64u;
constant uint V4_P1_MAX_CANDS = 4u;
constant uint V4_P2_RANK      = 16u;
constant uint V4_A1_SLOT_CAP  = 4u;
constant uint V4_NO_SLOT      = 0xFFFFFFFFu;
constant float V4_CLIP_AMB    = 2.0f;
constant float V4_TAN_MAX_R   = 0.5f;
constant float V4_CAD_C0_MS   = 1.0f;
constant uint  V4_CAD_MAX_M   = 16u;
constant float V4_NORM_EPS    = 1e-6f;
constant float V4_P32_SCALE   = 2.8284271247461903f; // sqrt(256 / 32)
constant uint  PHYS_HINT_VALID = 1u;

constant uint PRED_P0  = 0u;
constant uint PRED_P1  = 1u;
constant uint PRED_P2A = 2u;
constant uint PRED_P2B = 3u;

constant uint SEL_T0   = 0u;
constant uint SEL_T1   = 1u;

constant uint STATUS_DELAYED = 1u;
constant uint STATUS_PARKED  = 2u;

// DiscoveryRoute enum values matching common/v4_types.hpp
constant uchar ROUTE_OWN       = 0u;
constant uchar ROUTE_ANN       = 2u;
constant uchar ROUTE_A1_PRIMED = 3u;
constant uchar ROUTE_A3_BRIDGE = 4u;
constant uchar ROUTE_COLD_SUMM = 7u;

constant uint FEAT_F0 = 0u;

// Compact dispatch parameters (128 B, exact ABI match with V4MetalParamsHost)
struct V4MetalParams {
    uint  n_slabs;
    uint  rows_per_slab;
    uint  max_model_slots;
    uint  proj32_is_identity;
    uint  ready_count;
    uint  pred_law;
    uint  sel_law;
    uint  feature_law;
    uint  tangent_control;
    uint  shadow_only;
    uint  output_slab_id;
    uint  output_row_offset;
    uint  output_capacity;
    uint  cadence_q_grant;
    ulong batch_lifetime_ms;
    ulong reserved_id_ns_epoch;
    ulong reserved_id_base_seq;
    ulong batch_id;
    float mod_m[6];
    float cadence_c0_ms;
    float t1_alt_margin;
    uint  reserved1[2];
};

// Exact Wave A mirrors (verified by v4_abi_check kernel + host static_assert)
struct MLogicalId {
    ulong ns_epoch;
    ulong local_seq;
};

struct MPhysHint {
    uint  slab_id;
    uint  row_idx;
    ulong expected_gen;
    uint  flags;
    uint  reserved;
};

struct MFrontierDesc {
    MLogicalId traj_id;
    MLogicalId head_act_id;
    MPhysHint  head_hint;
    MLogicalId group_id;
    MLogicalId wait_intent_id;
    ulong      wait_generation;
    ulong      due_lifetime_ms;
    ulong      last_step_ms;
    uint       branch_local_steps;
    uint       flags;
    uchar      status;
    uchar      last_role;
    uchar      time_domain;
    uchar      reserved;
    // D98 GPU-shared 8-byte-aligned extensions -> 192 B total
    MLogicalId prev_act_id;
    MLogicalId active_profile_id;
    ulong      head_source_time_ms;
    ulong      head_release_seq;
    ulong      track_hint;
    uint       cadence_q_grant;
    uint       wake_count;
    // Gen-2 scope & time domain (8-byte aligned: +24 bytes -> 216 B total)
    MLogicalId scope_id;
    uint       time_domain_id;
    uchar      scope_kind;
    uchar      pad_fd2[3];
};

struct MContextSlotRef {
    MLogicalId act_id;
    MLogicalId window_id;
    MPhysHint  hint;
    float      rel_time_ms;
    float      score;
    float      priming_val;
    uchar      role;
    uchar      discovery_route;
    uchar      present;
    uchar      time_known;
    uchar      same_track;
    uchar      track_known;
    uchar      is_summary;
    uchar      member_role;
    uchar      depicted_hint;
    uchar      evidence_flags;
    // 2 bytes implicit padding before ulong on LP64 -> 88 B
    ulong      public_release_seq;
    // Gen-2 F2 per-slot fields (+32 bytes -> 120 B total)
    float      signed_log_dt;
    float      fine_lag_dt;
    float      support_mass;
    float      contradict_mass;
    float      ambiguity_mass;
    float      effective_applicability;
    uchar      domain_compatible;
    uchar      same_scope;
    uchar      scope_nested;
    uchar      scope_kind;
    uchar      relation_role_match;
    uchar      is_revision_target;
    uchar      rel_flags;
    uchar      pad_f2;
};

struct MP1CandidateItem {
    MPhysHint  z_hint;
    MLogicalId z_act_id;
    MPhysHint  y_hint;
    MLogicalId y_act_id;
    float      dt_ms;
    float      score;
    uchar      valid;
    uchar      is_summary;
    uchar      scope_compatible;
    uchar      domain_compatible;
    float      z_inline[V4_DIM];
    float      y_inline[V4_DIM];
};

struct MPreparedContextItem {
    MFrontierDesc    frontier;
    MContextSlotRef  slots[V4_F1_SLOTS];
    MP1CandidateItem p1_candidates[V4_P1_MAX_CANDS];
    float            p1_dt_ms[V4_P1_MAX_CANDS];
    float            a1_priming[V4_A1_SLOT_CAP];
    float            a2_rep_hab;
    float            d1_disp_offset;
    float            h_vec[V4_H_MAX_DIM];
    ulong            h_mask;
    uint             h_dim;
    uint             h_version;
    float            horizon_ms;
    uchar            horizon_known;
    uchar            has_recent_disp;
    ushort           reserved;
    uint             model_slot_idx;
    float            recent_disp[V4_DIM];
    float            recent_dt_ms;
    // Gen-2 F2 tail metadata
    float            horizon_log_dt;
    float            horizon_fine_dt;
    uchar            horizon_domain_compat;
    uchar            frontier_scope_kind;
    uchar            active_rel_flags;
    uchar            reserved_f2;
    float            rel_summary[8];
    float            route_density[V4_DISCOVERY_ROUTE_COUNT];
};

constant uint V4_NO_INLINE_OFF = 0xFFFFFFFFu;

struct MCompactP1Meta {
    MPhysHint  z_hint;
    MLogicalId z_act_id;
    MPhysHint  y_hint;
    MLogicalId y_act_id;
    float      dt_ms;
    float      score;
    uchar      valid;
    uchar      is_summary;
    uchar      scope_compatible;
    uchar      domain_compatible;
    uint       z_inline_off;
    uint       y_inline_off;
};

struct MCompactContextItem {
    MFrontierDesc   frontier;
    MContextSlotRef slots[V4_F1_SLOTS];
    MCompactP1Meta  p1_candidates[V4_P1_MAX_CANDS];
    float           p1_dt_ms[V4_P1_MAX_CANDS];
    float           a1_priming[V4_A1_SLOT_CAP];
    float           a2_rep_hab;
    float           d1_disp_offset;
    float           h_vec[V4_H_MAX_DIM];
    ulong           h_mask;
    uint            h_dim;
    uint            h_version;
    float           horizon_ms;
    uchar           horizon_known;
    uchar           has_recent_disp;
    ushort          reserved;
    uint            model_slot_idx;
    float           recent_dt_ms;
    uint            recent_disp_off;
    // Gen-2 F2 tail metadata
    float           horizon_log_dt;
    float           horizon_fine_dt;
    uchar           horizon_domain_compat;
    uchar           frontier_scope_kind;
    uchar           active_rel_flags;
    uchar           reserved_f2;
    float           rel_summary[8];
    float           route_density[V4_DISCOVERY_ROUTE_COUNT];
};

struct MModelWeightsPacket {
    uint  version;
    uint  h_dim;
    ulong max_public_release_seq;
    uchar has_p2b_interaction;
    uchar has_h_residual;
    ushort flags;
    uint  pad_align[3];  // 32-byte header for 16-byte float4 vector load alignment
    float W_z[V4_DIM * V4_DIM];
    float W_c[V4_DIM * V4_F1_BASE_DIM];
    float W_g[V4_DIM * V4_P2_RANK];
    float U[V4_P2_RANK * V4_DIM];
    float V[V4_P2_RANK * V4_F1_BASE_DIM];
    float b[V4_DIM];
    float W_h[V4_DIM * V4_H_MAX_DIM];
    float W_gh[V4_DIM * V4_P2_RANK];
    float U_z[V4_P2_RANK * V4_DIM];
    float V_h[V4_P2_RANK * V4_H_MAX_DIM];
    float normalizer_mean[V4_F1_BASE_DIM];
    float normalizer_std[V4_F1_BASE_DIM];
};

struct MBatchOutputItem {
    uchar      emitted_primary;
    uchar      emitted_alt;
    uchar      new_status;
    uchar      nonfinite_rejected;
    uint       primary_row;
    uint       alt_row;
    MLogicalId primary_act_id;
    MLogicalId alt_act_id;
    MLogicalId contributing_parents[V4_P1_MAX_CANDS];
    float      cand_scores[V4_P1_MAX_CANDS];
    float      mode_dispersion;
    float      primary_z_fp32[V4_DIM];
    float      alt_z_fp32[V4_DIM];
    ulong      next_due_ms;
    uint       local_steps_after;
    uint       primed_used_mask;
    uint       stale_hint_misses;
    uint       selected_cand_packed; // low16=primary_idx, high16=alt_idx (0xFFFF=none)
};

// Runtime ABI size verification kernel (called once on init)
kernel void v4_abi_check(device uint* out_sizes [[buffer(0)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        out_sizes[0] = (uint)sizeof(MLogicalId);
        out_sizes[1] = (uint)sizeof(MPhysHint);
        out_sizes[2] = (uint)sizeof(MFrontierDesc);
        out_sizes[3] = (uint)sizeof(MContextSlotRef);
        out_sizes[4] = (uint)sizeof(MP1CandidateItem);
        out_sizes[5] = (uint)sizeof(MPreparedContextItem);
        out_sizes[6] = (uint)sizeof(MModelWeightsPacket);
        out_sizes[7] = (uint)sizeof(MBatchOutputItem);
        out_sizes[8] = (uint)sizeof(V4MetalParams);
        out_sizes[9] = (uint)sizeof(MCompactContextItem);
    }
}

inline bool id_eq(MLogicalId a, MLogicalId b) {
    return a.ns_epoch == b.ns_epoch && a.local_seq == b.local_seq;
}

inline bool id_valid(MLogicalId a) {
    return a.ns_epoch != 0ul || a.local_seq != 0ul;
}

inline float v4_clamp_f(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float v4_max_f(float a, float b) {
    return a > b ? a : b;
}

// Gen-2 multiscale portable time encodings (MSL float mirror of common/v4_types.hpp)
inline float v4_signed_log_dt_f(float dt_ms) {
    float dt_s = dt_ms * 0.001f;
    float sgn  = (dt_s < 0.0f) ? -1.0f : 1.0f;
    float adt  = fabs(dt_s);
    float t    = 1.0f + adt;
    float lp   = (t == 1.0f) ? adt : (log(t) * (adt / (t - 1.0f)));
    return sgn * lp / 16.0f;
}

inline float v4_fine_lag_dt_f(float dt_ms) {
    float x = (dt_ms * 0.001f) / 5.0f;
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return -1.0f;
    return tanh(x);
}

// Gen-2 ScopeKind group encoding mirror of common/v4_math_hd.hpp
inline void v4_scope_kind_group_m(uchar scope_kind, thread float* out4) {
    out4[0] = 0.0f;
    out4[1] = 0.0f;
    out4[2] = 0.0f;
    out4[3] = 0.0f;
    switch ((uint)scope_kind) {
        case 1u: // DIRECT_OBSERVED
            out4[0] = 1.0f;
            break;
        case 2u: // REPORTED_CLAIM
            out4[1] = 1.0f;
            break;
        case 3u: // DEPICTED_MEDIA
        case 4u: // FICTIONAL_WORLD
        case 5u: // RECORDING_ARCHIVE
            out4[2] = 1.0f;
            break;
        case 6u: // HYPOTHETICAL_NATIVE
        case 7u: // RECOLLECTION
            out4[3] = 1.0f;
            break;
        default:
            break;
    }
}

// Exact mirror of common/v4_math_hd.hpp::v4_ctx_mod_response (AUD-V4-001)
// m[0]=persistence/cadence, m[1]=associative breadth, m[2]=exploration,
// m[3]=learning/retention, m[4]=inquiry/action, m[5]=consolidation/recall.
inline float v4_ctx_mod_resp(constant float* mod_m, uchar is_novel_or_distant, uchar is_recalled) {
    float r = 0.25f * mod_m[0];
    if (is_novel_or_distant != 0u) {
        r += 0.60f * mod_m[2] + 0.25f * mod_m[1];
    }
    if (is_recalled != 0u) {
        r += 0.75f * mod_m[5];
    }
    return v4_clamp_f(r, -1.0f, 1.0f);
}

// Exact mirror of common/v4_math_hd.hpp::v4_cadence_next_due_ms (AUD-V4-003)
// q_grant is a multi-step scheduler quantum, NOT a sleep multiplier.
inline ulong v4_cadence_next_due(ulong t_ms, uint local_steps, float c0_ms,
                                 uint cadence_q_grant, float m_persist, float m_overload) {
    (void)cadence_q_grant;
    uint v = 1u + local_steps;
    uint fl = 0u;
    while (v > 1u) { v >>= 1; fl += 1u; }
    uint mult = 1u + fl;
    if (mult > V4_CAD_MAX_M) mult = V4_CAD_MAX_M;

    float pe = isfinite(m_persist) ? v4_clamp_f(m_persist, -1.0f, 1.0f) : 0.0f;
    float ov = isfinite(m_overload) ? v4_clamp_f(m_overload, 0.0f, 2.0f) : 0.0f;
    float m_scale = v4_clamp_f((1.0f - 0.5f * pe) * (1.0f + 0.5f * ov), 0.5f, 2.0f);
    float base = (isfinite(c0_ms) && c0_ms > 0.0f) ? c0_ms : V4_CAD_C0_MS;
    float delta_f = base * (float)mult * m_scale;
    if (!isfinite(delta_f) || delta_f < 1.0f) delta_f = 1.0f;
    ulong delta = (ulong)(delta_f + 0.5f);
    if (delta == 0ul) delta = 1ul;
    return t_ms + delta;
}

// Read-only C5 PhysHint check + FP16->FP32 gather into threadgroup buffer. ZERO atomics!
inline bool gather_hint_vec(const MPhysHint hint,
                            const MLogicalId expected_id,
                            constant V4MetalParams& P,
                            device const ulong* slab_gen,
                            device const uint*  slab_valid_len,
                            device const MLogicalId* slab_act_ids,
                            device const half*  slab_z_fp16,
                            uint lane,
                            threadgroup float* dst) {
    if ((hint.flags & PHYS_HINT_VALID) == 0u || hint.slab_id == V4_NO_SLOT || hint.row_idx == V4_NO_SLOT) {
        return false;
    }
    if (hint.slab_id >= P.n_slabs) return false;
    if (slab_gen[hint.slab_id] != hint.expected_gen) return false;
    if (hint.row_idx >= slab_valid_len[hint.slab_id]) return false;
    uint row_abs = hint.slab_id * P.rows_per_slab + hint.row_idx;
    if (id_valid(expected_id) && !id_eq(slab_act_ids[row_abs], expected_id)) return false;
    device const half* src = slab_z_fp16 + row_abs * V4_DIM;
    for (uint d = lane; d < V4_DIM; d += 32u) {
        dst[d] = (float)src[d];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

inline bool tg_all_finite_256(threadgroup const float* v, uint lane) {
    uint bad = 0u;
    for (uint d = lane; d < V4_DIM; d += 32u) {
        if (!isfinite(v[d])) bad = 1u;
    }
    return simd_max(bad) == 0u;
}

inline float tg_dot_256(threadgroup const float* a, threadgroup const float* b, uint lane) {
    float s = 0.0f;
    for (uint d = lane; d < V4_DIM; d += 32u) s += a[d] * b[d];
    return simd_sum(s);
}

inline float tg_dot_dev_256(device const float* a, threadgroup const float* b, uint lane) {
    device const float4* a4 = (device const float4*)a;
    float s = 0.0f;
    for (uint v = lane; v < (V4_DIM / 4u); v += 32u) {
        float4 av = a4[v];
        uint k = v * 4u;
        float4 bv = float4(b[k], b[k + 1u], b[k + 2u], b[k + 3u]);
        s += dot(av, bv);
    }
    return simd_sum(s);
}

inline float tg_dot_dev_512(device const float* a, threadgroup const float* b, uint lane) {
    device const float4* a4 = (device const float4*)a;
    float s = 0.0f;
    for (uint v = lane; v < (V4_F1_BASE_DIM / 4u); v += 32u) {
        float4 av = a4[v];
        uint k = v * 4u;
        float4 bv = float4(b[k], b[k + 1u], b[k + 2u], b[k + 3u]);
        s += dot(av, bv);
    }
    return simd_sum(s);
}

constant uint DECODE_OK              = 0u;
constant uint DECODE_DEGENERATE_NORM = 1u;
constant uint DECODE_NONFINITE       = 2u;

inline uint tg_normalize_256_status(threadgroup const float* src, threadgroup float* dst, uint lane) {
    if (!tg_all_finite_256(src, lane)) return DECODE_NONFINITE;
    float n2 = tg_dot_256(src, src, lane);
    if (!isfinite(n2)) return DECODE_NONFINITE;
    float norm = sqrt(n2);
    if (!isfinite(norm)) return DECODE_NONFINITE;
    if (norm < V4_NORM_EPS) return DECODE_DEGENERATE_NORM;
    float inv = 1.0f / norm;
    for (uint d = lane; d < V4_DIM; d += 32u) dst[d] = src[d] * inv;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return DECODE_OK;
}

inline bool tg_normalize_256(threadgroup const float* src, threadgroup float* dst, uint lane) {
    return tg_normalize_256_status(src, dst, lane) == DECODE_OK;
}

inline uint tg_decode_step_status(threadgroup const float* z,
                                  threadgroup const float* disp,
                                  bool tangent_control,
                                  uint lane,
                                  threadgroup float* out,
                                  threadgroup float* scratch) {
    if (!tg_all_finite_256(z, lane) || !tg_all_finite_256(disp, lane)) return DECODE_NONFINITE;
    if (tangent_control) {
        float zd = tg_dot_256(z, disp, lane);
        for (uint d = lane; d < V4_DIM; d += 32u) scratch[d] = disp[d] - zd * z[d];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float tn = sqrt(tg_dot_256(scratch, scratch, lane));
        if (!isfinite(tn)) return DECODE_NONFINITE;
        float sc = (tn > V4_TAN_MAX_R) ? (V4_TAN_MAX_R / tn) : 1.0f;
        for (uint d = lane; d < V4_DIM; d += 32u) scratch[d] = z[d] + scratch[d] * sc;
    } else {
        float dn = sqrt(tg_dot_256(disp, disp, lane));
        if (!isfinite(dn)) return DECODE_NONFINITE;
        float sc = (dn > V4_CLIP_AMB) ? (V4_CLIP_AMB / dn) : 1.0f;
        for (uint d = lane; d < V4_DIM; d += 32u) scratch[d] = z[d] + disp[d] * sc;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return tg_normalize_256_status(scratch, out, lane);
}

inline bool tg_decode_step(threadgroup const float* z,
                           threadgroup const float* disp,
                           bool tangent_control,
                           uint lane,
                           threadgroup float* out,
                           threadgroup float* scratch) {
    return tg_decode_step_status(z, disp, tangent_control, lane, out, scratch) == DECODE_OK;
}

inline bool try_append_parent(MLogicalId id, thread MLogicalId* parents, thread uint& pc) {
    if (!id_valid(id) || pc >= V4_P1_MAX_CANDS) return false;
    for (uint i = 0u; i < pc; ++i) {
        if (id_eq(parents[i], id)) return false;
    }
    parents[pc++] = id;
    return true;
}

template <typename P1T>
inline void load_p1_fallback(device const P1T& pc, device const float* pool, uint c, uint lane,
                             threadgroup float* tmp_vec, threadgroup float* scratch, bool need_z, bool need_y);

template <>
inline void load_p1_fallback<MP1CandidateItem>(device const MP1CandidateItem& pc, device const float*, uint, uint lane,
                                               threadgroup float* tmp_vec, threadgroup float* scratch, bool need_z, bool need_y) {
    if (need_z) {
        for (uint d = lane; d < V4_DIM; d += 32u) tmp_vec[d] = pc.z_inline[d];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (need_y) {
        for (uint d = lane; d < V4_DIM; d += 32u) scratch[d] = pc.y_inline[d];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <>
inline void load_p1_fallback<MCompactP1Meta>(device const MCompactP1Meta& pc, device const float* pool, uint, uint lane,
                                             threadgroup float* tmp_vec, threadgroup float* scratch, bool need_z, bool need_y) {
    if (need_z && pc.z_inline_off != V4_NO_INLINE_OFF) {
        device const float* zsrc = pool + pc.z_inline_off;
        for (uint d = lane; d < V4_DIM; d += 32u) tmp_vec[d] = zsrc[d];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (need_y && pc.y_inline_off != V4_NO_INLINE_OFF) {
        device const float* ysrc = pool + pc.y_inline_off;
        for (uint d = lane; d < V4_DIM; d += 32u) scratch[d] = ysrc[d];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline device const float* get_recent_disp(device const MPreparedContextItem& it, device const float*) {
    return it.has_recent_disp ? it.recent_disp : nullptr;
}

inline device const float* get_recent_disp(device const MCompactContextItem& it, device const float* pool) {
    return (it.has_recent_disp && it.recent_disp_off != V4_NO_INLINE_OFF) ? (pool + it.recent_disp_off) : nullptr;
}

struct V4TgState {
    float z_cur[V4_DIM];
    float disp[V4_DIM];
    float scratch[V4_DIM];
    float tmp_vec[V4_DIM];
    float f1_base[V4_F1_BASE_DIM];
    float cand_z[V4_P1_MAX_CANDS][V4_DIM];
    float g_vec[V4_P2_RANK];
    float gh_vec[V4_P2_RANK];
    float hm_vec[V4_H_MAX_DIM];
    uint  abort_flag;
    uint  stale_shared;
    uint  primed_mask_shared;
    uchar has_recalled_shared;
    uchar has_distant_shared;
};

template <typename ItemT, typename P1T>
inline void v4_execute_batch_impl(
    constant V4MetalParams&             P,
    device const ulong*                 slab_gen,
    device const uint*                  slab_valid_len,
    device MLogicalId*                  slab_act_ids,
    device half*                        slab_z_fp16,
    device const float*                 proj32_mat,
    device const float*                 q16_mat,
    device const MModelWeightsPacket*   models,
    device const ItemT*                 items,
    device MBatchOutputItem*            out_items,
    device uint*                        out_eval_cands,
    device const float*                 inline_pool,
    bool                                is_compact,
    threadgroup V4TgState&              tg,
    uint tg_id,
    uint tid,
    uint sg_id,
    uint lane) {

    if (tg_id >= P.ready_count) return;
    device const ItemT& it = items[tg_id];
    device MBatchOutputItem& out = out_items[tg_id];

    if (tid == 0u) {
        if (out_eval_cands) out_eval_cands[tg_id] = 0u;
        out.emitted_primary      = 0u;
        out.emitted_alt          = 0u;
        out.new_status           = (uchar)STATUS_PARKED;
        out.nonfinite_rejected   = 0u;
        out.primary_row          = V4_NO_SLOT;
        out.alt_row              = V4_NO_SLOT;
        out.primary_act_id       = {0ul, 0ul};
        out.alt_act_id           = {0ul, 0ul};
        for (uint c = 0u; c < V4_P1_MAX_CANDS; ++c) {
            out.contributing_parents[c] = {0ul, 0ul};
            out.cand_scores[c] = 0.0f;
        }
        out.mode_dispersion      = 0.0f;
        out.next_due_ms          = P.batch_lifetime_ms;
        out.local_steps_after    = it.frontier.branch_local_steps;
        out.primed_used_mask     = 0u;
        out.stale_hint_misses    = 0u;
        out.selected_cand_packed = 0xFFFFFFFFu;
    }

    threadgroup float* z_cur = tg.z_cur;
    threadgroup float* disp = tg.disp;
    threadgroup float* scratch = tg.scratch;
    threadgroup float* tmp_vec = tg.tmp_vec;
    threadgroup float* f1_base = tg.f1_base;
    threadgroup float (&cand_z)[V4_P1_MAX_CANDS][V4_DIM] = tg.cand_z;
    threadgroup float* g_vec = tg.g_vec;
    threadgroup float* gh_vec = tg.gh_vec;
    threadgroup float* hm_vec = tg.hm_vec;
    threadgroup uint&  abort_flag = tg.abort_flag;
    threadgroup uint&  stale_shared = tg.stale_shared;
    threadgroup uint&  primed_mask_shared = tg.primed_mask_shared;
    threadgroup uchar& has_recalled_shared = tg.has_recalled_shared;
    threadgroup uchar& has_distant_shared = tg.has_distant_shared;

    if (tid == 0u) {
        abort_flag = 0u;
        stale_shared = 0u;
        primed_mask_shared = 0u;
        has_recalled_shared = 0u;
        has_distant_shared = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint stale_misses = 0u;
        uint primed_mask = 0u;
        uchar has_rec = 0u;
        uchar has_dist = 0u;
        bool ok_z = gather_hint_vec(it.frontier.head_hint, it.frontier.head_act_id, P,
                                    slab_gen, slab_valid_len, slab_act_ids, slab_z_fp16, lane, z_cur);
        if (!ok_z) {
            if (lane == 0u) { out.stale_hint_misses = 1u; abort_flag = 1u; }
        } else if (!tg_all_finite_256(z_cur, lane)) {
            if (lane == 0u) { out.nonfinite_rejected = 1u; abort_flag = 1u; }
        }

        // Gather/validate slots[0..11] for ALL pred_laws (AUD-V4-011):
        // handles stale-hint counts, ROUTE_A1_PRIMED mask, distant/recalled flags, F0 & F1.
        if (abort_flag == 0u) {
            for (uint j = lane; j < V4_F1_BASE_DIM; j += 32u) f1_base[j] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            bool need_f1 = (P.pred_law == PRED_P2A || P.pred_law == PRED_P2B);
            bool use_f0  = (P.feature_law == FEAT_F0);
            uint g_cnt = 0u;
            for (uint s = 0u; s < V4_F1_SLOTS; ++s) {
                if (!it.slots[s].present) continue;
                bool got = gather_hint_vec(it.slots[s].hint, it.slots[s].act_id, P,
                                           slab_gen, slab_valid_len, slab_act_ids, slab_z_fp16, lane, tmp_vec);
                if (!got) {
                    stale_misses += 1u;
                    continue;
                }
                if (!tg_all_finite_256(tmp_vec, lane)) {
                    if (lane == 0u) { out.nonfinite_rejected = 1u; abort_flag = 1u; }
                    break;
                }
                uchar dr = it.slots[s].discovery_route;
                if (dr == ROUTE_A1_PRIMED) primed_mask |= (1u << s);
                if (dr == ROUTE_A1_PRIMED || dr == ROUTE_A3_BRIDGE || dr == ROUTE_COLD_SUMM) has_rec = 1u;
                if (dr == ROUTE_ANN || dr == ROUTE_A3_BRIDGE || dr == ROUTE_COLD_SUMM || it.slots[s].is_summary != 0u) {
                    has_dist = 1u;
                }
                if (need_f1) {
                    if (use_f0) {
                        if (s < 4u) {
                            for (uint r = 0u; r < V4_Q16_DIM; ++r) {
                                float dp = tg_dot_dev_256(q16_mat + r * V4_DIM, tmp_vec, lane);
                                if (lane == 0u) f1_base[s * V4_Q16_DIM + r] = dp;
                            }
                        } else if (s == 6u || s == 7u) {
                            uint off = 64u + (s - 6u) * V4_Q16_DIM;
                            for (uint r = 0u; r < V4_Q16_DIM; ++r) {
                                float dp = tg_dot_dev_256(q16_mat + r * V4_DIM, tmp_vec, lane);
                                if (lane == 0u) f1_base[off + r] = dp;
                            }
                        } else if (s >= 8u && s < 12u) {
                            for (uint r = 0u; r < V4_Q16_DIM; ++r) {
                                float dp = tg_dot_dev_256(q16_mat + r * V4_DIM, tmp_vec, lane);
                                if (lane == 0u) f1_base[96u + r] += dp;
                            }
                            g_cnt += 1u;
                        }
                    } else {
                        uint base = s * V4_F1_SLOT_W;
                        if (P.proj32_is_identity != 0u) {
                            f1_base[base + lane] = tmp_vec[lane] * V4_P32_SCALE;
                        } else {
                            for (uint r = 0u; r < V4_PROJ32_DIM; ++r) {
                                float dp = tg_dot_dev_256(proj32_mat + r * V4_DIM, tmp_vec, lane);
                                if (lane == 0u) f1_base[base + r] = dp;
                            }
                        }
                        if (lane == 0u) {
                            bool dcompat = (it.slots[s].domain_compatible != 0u);
                            bool tk      = (it.slots[s].time_known != 0u) && dcompat;
                            float slog_dt = 0.0f;
                            float flag_dt = 0.0f;
                            if (tk) {
                                if (it.slots[s].signed_log_dt != 0.0f || it.slots[s].fine_lag_dt != 0.0f) {
                                    slog_dt = it.slots[s].signed_log_dt;
                                    flag_dt = it.slots[s].fine_lag_dt;
                                } else if (it.slots[s].rel_time_ms != 0.0f) {
                                    slog_dt = v4_signed_log_dt_f(it.slots[s].rel_time_ms);
                                    flag_dt = v4_fine_lag_dt_f(it.slots[s].rel_time_ms);
                                }
                            }
                            f1_base[base + 32u] = 1.0f;
                            f1_base[base + 33u] = tk ? 1.0f : 0.0f;
                            f1_base[base + 34u] = dcompat ? 1.0f : 0.0f;
                            f1_base[base + 35u] = slog_dt;
                            f1_base[base + 36u] = flag_dt;
                            uint ridx = (uint)it.slots[s].role;
                            if (ridx < 5u) f1_base[base + 37u + ridx] = 1.0f;
                            f1_base[base + 42u] = it.slots[s].same_track ? 1.0f : 0.0f;
                            f1_base[base + 43u] = it.slots[s].track_known ? 1.0f : 0.0f;
                            f1_base[base + 44u] = it.slots[s].same_scope ? 1.0f : 0.0f;
                            f1_base[base + 45u] = it.slots[s].scope_nested ? 1.0f : 0.0f;
                            float sk4[4];
                            v4_scope_kind_group_m(it.slots[s].scope_kind, sk4);
                            f1_base[base + 46u] = sk4[0];
                            f1_base[base + 47u] = sk4[1];
                            f1_base[base + 48u] = sk4[2];
                            f1_base[base + 49u] = sk4[3];
                            float sm_m = v4_max_f(0.0f, it.slots[s].support_mass);
                            float cm_m = v4_max_f(0.0f, it.slots[s].contradict_mass);
                            f1_base[base + 50u] = sm_m / (1.0f + sm_m);
                            f1_base[base + 51u] = cm_m / (1.0f + cm_m);
                            f1_base[base + 52u] = v4_clamp_f(it.slots[s].ambiguity_mass, 0.0f, 1.0f);
                            f1_base[base + 53u] = v4_clamp_f(it.slots[s].effective_applicability, 0.0f, 1.0f);
                            f1_base[base + 54u] = it.slots[s].relation_role_match ? 1.0f : 0.0f;
                            f1_base[base + 55u] = it.slots[s].is_revision_target ? 1.0f : 0.0f;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (abort_flag == 0u && need_f1) {
                if (use_f0) {
                    if (g_cnt > 1u && lane < V4_Q16_DIM) {
                        f1_base[96u + lane] /= (float)g_cnt;
                    }
                    if (lane < V4_M_DIM) f1_base[112u + lane] = P.mod_m[lane];
                    if (lane == 0u) {
                        f1_base[118u] = it.horizon_known ? v4_clamp_f(it.horizon_ms * 0.001f, -10.0f, 10.0f) : 0.0f;
                        f1_base[119u] = it.horizon_known ? 1.0f : 0.0f;
                    }
                    if (lane < 4u) {
                        f1_base[120u + lane] = it.slots[lane].present ? 1.0f : 0.0f;
                        f1_base[124u + lane] = it.slots[lane].time_known ? v4_clamp_f(it.slots[lane].rel_time_ms * 0.001f, -10.0f, 10.0f) : 0.0f;
                    }
                } else {
                    const uint tail = V4_F1_SLOTS * V4_F1_SLOT_W; // 672
                    if (lane < V4_M_DIM) f1_base[tail + lane] = P.mod_m[lane];
                    if (lane == 0u) {
                        bool hdcompat = (it.horizon_domain_compat != 0u);
                        bool hok      = (it.horizon_known != 0u) && hdcompat;
                        float h_log  = 0.0f;
                        float h_fine = 0.0f;
                        if (hok) {
                            if (it.horizon_log_dt != 0.0f || it.horizon_fine_dt != 0.0f) {
                                h_log  = it.horizon_log_dt;
                                h_fine = it.horizon_fine_dt;
                            } else if (it.horizon_ms != 0.0f) {
                                h_log  = v4_signed_log_dt_f(it.horizon_ms);
                                h_fine = v4_fine_lag_dt_f(it.horizon_ms);
                            }
                        }
                        f1_base[tail + 6u] = h_log;
                        f1_base[tail + 7u] = h_fine;
                        f1_base[tail + 8u] = hok ? 1.0f : 0.0f;
                        f1_base[tail + 9u] = hdcompat ? 1.0f : 0.0f;
                        float fsk4[4];
                        v4_scope_kind_group_m(it.frontier_scope_kind, fsk4);
                        f1_base[tail + 10u] = fsk4[0];
                        f1_base[tail + 11u] = fsk4[1];
                        f1_base[tail + 12u] = fsk4[2];
                        f1_base[tail + 13u] = fsk4[3];
                        for (uint i = 0u; i < 8u; ++i) f1_base[tail + 14u + i] = it.rel_summary[i];
                        for (uint i = 0u; i < V4_DISCOVERY_ROUTE_COUNT; ++i) {
                            f1_base[tail + 22u + i] = it.route_density[i];
                        }
                    }
                }
            }
        }
        if (lane == 0u) {
            stale_shared = stale_misses;
            primed_mask_shared = primed_mask;
            has_recalled_shared = has_rec;
            has_distant_shared = has_dist;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (abort_flag != 0u) return;

    // Parallel P2a / P2b (+ optional H residual) across all 4 simdgroups (128 threads)
    bool is_p2 = (P.pred_law == PRED_P2A || P.pred_law == PRED_P2B);
    if (is_p2) {
        uint midx = it.model_slot_idx;
        if (midx >= P.max_model_slots) {
            if (tid == 0u) out.stale_hint_misses = stale_shared + 1u;
            return;
        }
        device const MModelWeightsPacket& W = models[midx];
        for (uint j = tid; j < V4_F1_BASE_DIM; j += 128u) {
            float sd = W.normalizer_std[j];
            f1_base[j] = (f1_base[j] - W.normalizer_mean[j]) / (sd > 1e-6f ? sd : 1.0f);
        }
        bool use_p2b = (P.pred_law == PRED_P2B) && (W.has_p2b_interaction != 0u);
        uint hd = (it.h_dim <= V4_H_MAX_DIM) ? it.h_dim : V4_H_MAX_DIM;
        bool use_h = (P.pred_law == PRED_P2B) && (W.has_h_residual != 0u) && (hd > 0u) && (it.h_mask != 0ul);
        if (use_h) {
            for (uint j = tid; j < hd; j += 128u) {
                hm_vec[j] = ((it.h_mask >> j) & 1ul) ? it.h_vec[j] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (use_p2b) {
            for (uint r = sg_id; r < V4_P2_RANK; r += 4u) {
                float uz = tg_dot_dev_256(W.U + r * V4_DIM, z_cur, lane);
                float vc = tg_dot_dev_512(W.V + r * V4_F1_BASE_DIM, f1_base, lane);
                if (lane == 0u) g_vec[r] = uz * vc;
            }
        }
        if (use_h) {
            for (uint r = sg_id; r < V4_P2_RANK; r += 4u) {
                float uzz = tg_dot_dev_256(W.U_z + r * V4_DIM, z_cur, lane);
                float s_h = 0.0f;
                for (uint j = lane; j < hd; j += 32u) s_h += W.V_h[r * V4_H_MAX_DIM + j] * hm_vec[j];
                float vhh = simd_sum(s_h);
                if (lane == 0u) gh_vec[r] = uzz * vhh;
            }
        }
        if (use_p2b || use_h) threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = sg_id; i < V4_DIM; i += 4u) {
            float acc = tg_dot_dev_256(W.W_z + i * V4_DIM, z_cur, lane)
                      + tg_dot_dev_512(W.W_c + i * V4_F1_BASE_DIM, f1_base, lane);
            if (use_p2b) {
                float s_g = 0.0f;
                if (lane < V4_P2_RANK) s_g = W.W_g[i * V4_P2_RANK + lane] * g_vec[lane];
                acc += simd_sum(s_g);
            }
            if (use_h) {
                float s_h = 0.0f;
                for (uint j = lane; j < hd; j += 32u) s_h += W.W_h[i * V4_H_MAX_DIM + j] * hm_vec[j];
                acc += simd_sum(s_h);
                float s_gh = 0.0f;
                if (lane < V4_P2_RANK) s_gh = W.W_gh[i * V4_P2_RANK + lane] * gh_vec[lane];
                acc += simd_sum(s_gh);
            }
            if (lane == 0u) disp[i] = W.b[i] + acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_id != 0u) return;

    uint stale_misses = stale_shared;
    uchar cand_valid[V4_P1_MAX_CANDS] = {0, 0, 0, 0};
    float R_scores[V4_P1_MAX_CANDS]   = {0.0f, 0.0f, 0.0f, 0.0f};
    float q_scores[V4_P1_MAX_CANDS]   = {0.0f, 0.0f, 0.0f, 0.0f};
    uchar cand_p1_idx[V4_P1_MAX_CANDS] = {255u, 255u, 255u, 255u};
    bool  tan = (P.tangent_control != 0u);
    uint  cand_count = 1u;

    // Context recalled/distant flags gathered in sg_id 0 (AUD-V4-011)
    uchar has_recalled_slot = has_recalled_shared;
    uchar has_distant_slot  = has_distant_shared;

    if (P.pred_law == PRED_P0) {
        uint ds = DECODE_NONFINITE;
        (void)is_compact;
        device const float* rdisp = get_recent_disp(it, inline_pool);
        if (it.has_recent_disp && rdisp != nullptr) {
            float ratio = 1.0f;
            if (it.horizon_known && it.recent_dt_ms > 1e-3f) {
                ratio = v4_clamp_f(it.horizon_ms / it.recent_dt_ms, 0.25f, 4.0f);
            }
            for (uint d = lane; d < V4_DIM; d += 32u) disp[d] = rdisp[d] * ratio;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            ds = tg_decode_step_status(z_cur, disp, tan, lane, cand_z[0], scratch);
        } else {
            ds = tg_normalize_256_status(z_cur, cand_z[0], lane);
        }
        if (ds == DECODE_OK) {
            cand_valid[0] = 1u;
            R_scores[0] = (it.has_recent_disp && rdisp != nullptr) ? 0.5f : 0.0f;
            float ctx_m = v4_ctx_mod_resp(P.mod_m, has_distant_slot, has_recalled_slot);
            q_scores[0] = R_scores[0] + 0.1f * it.a1_priming[0] - 0.2f * it.a2_rep_hab
                        + 0.1f * ctx_m + 0.1f * it.d1_disp_offset;
        } else if (ds == DECODE_NONFINITE) {
            if (lane == 0u) out.nonfinite_rejected = 1u;
        }
    } else if (P.pred_law == PRED_P1) {
        cand_count = V4_P1_MAX_CANDS;
        for (uint c = 0u; c < V4_P1_MAX_CANDS; ++c) {
            if (!it.p1_candidates[c].valid || !it.p1_candidates[c].scope_compatible || !it.p1_candidates[c].domain_compatible) continue;
            bool got_z = gather_hint_vec(it.p1_candidates[c].z_hint, it.p1_candidates[c].z_act_id, P,
                                         slab_gen, slab_valid_len, slab_act_ids, slab_z_fp16, lane, tmp_vec);
            if (!got_z) {
                if ((it.p1_candidates[c].z_hint.flags & PHYS_HINT_VALID) != 0u) stale_misses += 1u;
                load_p1_fallback<P1T>(it.p1_candidates[c], inline_pool, c, lane, tmp_vec, scratch, true, false);
            }
            bool got_y = gather_hint_vec(it.p1_candidates[c].y_hint, it.p1_candidates[c].y_act_id, P,
                                         slab_gen, slab_valid_len, slab_act_ids, slab_z_fp16, lane, scratch);
            if (!got_y) {
                if ((it.p1_candidates[c].y_hint.flags & PHYS_HINT_VALID) != 0u) stale_misses += 1u;
                load_p1_fallback<P1T>(it.p1_candidates[c], inline_pool, c, lane, tmp_vec, scratch, false, true);
            }
            float dt = (it.p1_dt_ms[c] > 0.0f) ? it.p1_dt_ms[c] : it.p1_candidates[c].dt_ms;
            float ratio = 1.0f;
            if (it.horizon_known) {
                float safe_dt = (dt >= 50.0f) ? dt : 50.0f;
                ratio = v4_clamp_f(it.horizon_ms / safe_dt, 0.25f, 2.0f);
            }
            for (uint d = lane; d < V4_DIM; d += 32u) disp[d] = (scratch[d] - tmp_vec[d]) * ratio;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint ds = tg_decode_step_status(z_cur, disp, tan, lane, cand_z[c], scratch);
            if (ds == DECODE_OK) {
                cand_valid[c] = 1u;
                cand_p1_idx[c] = (uchar)c;
                R_scores[c] = it.p1_candidates[c].score;
                uchar is_nov = (c > 0u || it.p1_candidates[c].is_summary != 0u || has_distant_slot != 0u) ? 1u : 0u;
                uchar is_rec = (it.a1_priming[c] > 0.0f || it.p1_candidates[c].is_summary != 0u) ? 1u : 0u;
                float ctx_m = v4_ctx_mod_resp(P.mod_m, is_nov, is_rec);
                q_scores[c] = R_scores[c] + 0.1f * it.a1_priming[c] - 0.2f * it.a2_rep_hab
                            + 0.1f * ctx_m + 0.1f * it.d1_disp_offset;
            } else if (ds == DECODE_NONFINITE) {
                if (lane == 0u) out.nonfinite_rejected = 1u;
            }
        }
    } else {
        // Multi-possibility P2a/P2b: P2 prediction as cand 0 (R=0.75f), plus up to 3 valid P1 cands as 1..3
        uint ds0 = tg_decode_step_status(z_cur, disp, tan, lane, cand_z[0], scratch);
        if (ds0 == DECODE_OK) {
            cand_valid[0] = 1u;
            R_scores[0] = 0.75f;
            float ctx_m = v4_ctx_mod_resp(P.mod_m, has_distant_slot, has_recalled_slot);
            q_scores[0] = R_scores[0] + 0.1f * it.a1_priming[0] - 0.2f * it.a2_rep_hab
                        + 0.1f * ctx_m + 0.1f * it.d1_disp_offset;
        } else if (ds0 == DECODE_NONFINITE) {
            if (lane == 0u) out.nonfinite_rejected = 1u;
        }
        cand_count = V4_P1_MAX_CANDS;
        for (uint p_i = 0u; p_i < 3u; ++p_i) {
            uint c = p_i + 1u;
            if (!it.p1_candidates[p_i].valid || !it.p1_candidates[p_i].scope_compatible || !it.p1_candidates[p_i].domain_compatible) continue;
            bool got_z = gather_hint_vec(it.p1_candidates[p_i].z_hint, it.p1_candidates[p_i].z_act_id, P,
                                         slab_gen, slab_valid_len, slab_act_ids, slab_z_fp16, lane, tmp_vec);
            if (!got_z) {
                if ((it.p1_candidates[p_i].z_hint.flags & PHYS_HINT_VALID) != 0u) stale_misses += 1u;
                load_p1_fallback<P1T>(it.p1_candidates[p_i], inline_pool, p_i, lane, tmp_vec, scratch, true, false);
            }
            bool got_y = gather_hint_vec(it.p1_candidates[p_i].y_hint, it.p1_candidates[p_i].y_act_id, P,
                                         slab_gen, slab_valid_len, slab_act_ids, slab_z_fp16, lane, scratch);
            if (!got_y) {
                if ((it.p1_candidates[p_i].y_hint.flags & PHYS_HINT_VALID) != 0u) stale_misses += 1u;
                load_p1_fallback<P1T>(it.p1_candidates[p_i], inline_pool, p_i, lane, tmp_vec, scratch, false, true);
            }
            float dt = (it.p1_dt_ms[p_i] > 0.0f) ? it.p1_dt_ms[p_i] : it.p1_candidates[p_i].dt_ms;
            float ratio = 1.0f;
            if (it.horizon_known) {
                float safe_dt = (dt >= 50.0f) ? dt : 50.0f;
                ratio = v4_clamp_f(it.horizon_ms / safe_dt, 0.25f, 2.0f);
            }
            for (uint d = lane; d < V4_DIM; d += 32u) disp[d] = (scratch[d] - tmp_vec[d]) * ratio;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint ds = tg_decode_step_status(z_cur, disp, tan, lane, cand_z[c], scratch);
            if (ds == DECODE_OK) {
                cand_valid[c] = 1u;
                cand_p1_idx[c] = (uchar)p_i;
                R_scores[c] = it.p1_candidates[p_i].score;
                uchar is_rec = (it.a1_priming[p_i] > 0.0f || it.p1_candidates[p_i].is_summary != 0u) ? 1u : 0u;
                float ctx_m = v4_ctx_mod_resp(P.mod_m, 1u, is_rec);
                q_scores[c] = R_scores[c] + 0.1f * it.a1_priming[p_i] - 0.2f * it.a2_rep_hab
                            + 0.1f * ctx_m + 0.1f * it.d1_disp_offset;
            } else if (ds == DECODE_NONFINITE) {
                if (lane == 0u) out.nonfinite_rejected = 1u;
            }
        }
    }

    // Mode dispersion
    float disp_val = 0.0f;
    uint n_valid = 0u;
    for (uint c = 0u; c < cand_count; ++c) n_valid += cand_valid[c];
    if (n_valid > 1u) {
        for (uint d = lane; d < V4_DIM; d += 32u) {
            float m = 0.0f;
            for (uint c = 0u; c < cand_count; ++c) if (cand_valid[c]) m += cand_z[c][d];
            scratch[d] = m / (float)n_valid;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float mnorm = sqrt(tg_dot_256(scratch, scratch, lane));
        disp_val = v4_clamp_f(1.0f - mnorm, 0.0f, 1.0f);
    }

    // Selection T0 / T1 with modulation-scaled alt_margin (AUD-V4-001/003)
    int prim = -1;
    int alt  = -1;
    float best_q = -1e30f;
    bool park = true;
    float alt_margin = v4_clamp_f(P.t1_alt_margin + 0.05f * P.mod_m[1] + 0.10f * P.mod_m[2], 0.05f, 0.40f);
    thread const float* scores_sel = (P.sel_law == SEL_T0) ? R_scores : q_scores;
    for (uint c = 0u; c < cand_count; ++c) {
        if (!cand_valid[c]) continue;
        if (scores_sel[c] > best_q) {
            best_q = scores_sel[c];
            prim = (int)c;
        }
    }
    if (prim >= 0 && best_q > 0.0f) {
        park = false;
        if (P.sel_law == SEL_T1) {
            float best_alt = -1e30f;
            for (uint c = 0u; c < cand_count; ++c) {
                if (!cand_valid[c] || (int)c == prim || q_scores[c] <= 0.0f) continue;
                if ((best_q - q_scores[c]) > alt_margin) continue;
                float dp = tg_dot_256(cand_z[prim], cand_z[c], lane);
                if ((1.0f - dp) < 0.1f) continue;
                if (q_scores[c] > best_alt) {
                    best_alt = q_scores[c];
                    alt = (int)c;
                }
            }
        }
    }

    if (lane == 0u) {
        if (out_eval_cands) out_eval_cands[tg_id] = n_valid;
        out.mode_dispersion   = disp_val;
        out.stale_hint_misses = stale_misses;
        for (uint c = 0u; c < cand_count; ++c) out.cand_scores[c] = scores_sel[c];
    }

    if (!park && prim >= 0) {
        for (uint d = lane; d < V4_DIM; d += 32u) out.primary_z_fp32[d] = cand_z[prim][d];
        if (alt >= 0) {
            for (uint d = lane; d < V4_DIM; d += 32u) out.alt_z_fp32[d] = cand_z[alt][d];
        }
        uint base_slot = tg_id * 2u;
        bool can_write = (P.shadow_only == 0u) && (P.output_slab_id < P.n_slabs) &&
                         (base_slot + 1u < P.output_capacity);
        // Authoritative pre-reserved ActId when supplied
        MLogicalId prim_id;
        MLogicalId alt_id = {0ul, 0ul};
        if (P.reserved_id_ns_epoch != 0ul) {
            prim_id = {P.reserved_id_ns_epoch, P.reserved_id_base_seq + (ulong)tg_id * 2ul};
            if (alt >= 0) {
                alt_id = {P.reserved_id_ns_epoch, P.reserved_id_base_seq + (ulong)tg_id * 2ul + 1ul};
            }
        } else {
            prim_id = {P.batch_id + 1ul, (ulong)tg_id * 2ul + 1ul};
            if (alt >= 0) {
                alt_id = {P.batch_id + 1ul, (ulong)tg_id * 2ul + 2ul};
            }
        }
        if (can_write) {
            uint row_p = P.output_row_offset + base_slot;
            uint abs_p = P.output_slab_id * P.rows_per_slab + row_p;
            device half* zp = slab_z_fp16 + abs_p * V4_DIM;
            for (uint d = lane; d < V4_DIM; d += 32u) zp[d] = (half)cand_z[prim][d];
            if (lane == 0u) {
                slab_act_ids[abs_p] = prim_id;
                out.primary_row = row_p;
            }
            if (alt >= 0) {
                uint row_a = P.output_row_offset + base_slot + 1u;
                uint abs_a = P.output_slab_id * P.rows_per_slab + row_a;
                device half* za = slab_z_fp16 + abs_a * V4_DIM;
                for (uint d = lane; d < V4_DIM; d += 32u) za[d] = (half)cand_z[alt][d];
                if (lane == 0u) {
                    slab_act_ids[abs_a] = alt_id;
                    out.alt_row = row_a;
                }
            }
        }
        if (lane == 0u) {
            out.emitted_primary   = 1u;
            out.emitted_alt       = (alt >= 0) ? 1u : 0u;
            out.new_status        = (uchar)STATUS_DELAYED;
            out.local_steps_after = it.frontier.branch_local_steps + 1u;
            uint q_grant = (it.frontier.cadence_q_grant > 1u) ? it.frontier.cadence_q_grant : P.cadence_q_grant;
            // AUD-V4-003: pass m[0] persistence and 0.0f overload (NOT m[5]!)
            out.next_due_ms = v4_cadence_next_due(P.batch_lifetime_ms, out.local_steps_after,
                                                  P.cadence_c0_ms, q_grant, P.mod_m[0], 0.0f);

            uint prim_u16 = (uint)prim & 0xFFFFu;
            uint alt_u16  = (alt >= 0) ? ((uint)alt & 0xFFFFu) : 0xFFFFu;
            out.selected_cand_packed = prim_u16 | (alt_u16 << 16);

            out.primary_act_id = prim_id;
            out.alt_act_id     = alt_id;

            // AUD-V4-011: primed_used_mask bits 0..11 over slots[0..11] with ROUTE_A1_PRIMED
            out.primed_used_mask = primed_mask_shared;

            // AUD-V4-009a: contributing_parents[0]=head, [1..3]=non-OWN material contributors
            MLogicalId parents[V4_P1_MAX_CANDS];
            for (uint i = 0u; i < V4_P1_MAX_CANDS; ++i) parents[i] = {0ul, 0ul};
            uint pc = 0u;
            try_append_parent(it.frontier.head_act_id, parents, pc);
            uchar pp = cand_p1_idx[prim];
            if (pp < V4_P1_MAX_CANDS) {
                MLogicalId sp_id = id_valid(it.p1_candidates[pp].y_act_id)
                    ? it.p1_candidates[pp].y_act_id : it.p1_candidates[pp].z_act_id;
                try_append_parent(sp_id, parents, pc);
            }
            for (uint k = 0u; k < V4_F1_SLOTS && pc < V4_P1_MAX_CANDS; ++k) {
                int best_s = -1;
                float best_sc = 0.15f; // strict material threshold (> 0.15f)
                for (uint s = 0u; s < V4_F1_SLOTS; ++s) {
                    if (!it.slots[s].present || !id_valid(it.slots[s].act_id)) continue;
                    if (it.slots[s].discovery_route == ROUTE_OWN) continue;
                    bool dup = false;
                    for (uint i = 0u; i < pc; ++i) {
                        if (id_eq(parents[i], it.slots[s].act_id)) { dup = true; break; }
                    }
                    if (dup) continue;
                    float sc = it.slots[s].score + it.slots[s].priming_val;
                    if (sc > best_sc) { best_sc = sc; best_s = (int)s; }
                }
                if (best_s < 0) break;
                try_append_parent(it.slots[best_s].act_id, parents, pc);
            }
            for (uint i = 0u; i < V4_P1_MAX_CANDS; ++i) out.contributing_parents[i] = parents[i];
        }
    }
}

kernel void v4_execute_batch_kernel(
    constant V4MetalParams&             P              [[buffer(0)]],
    device const ulong*                 slab_gen       [[buffer(1)]],
    device const uint*                  slab_valid_len [[buffer(2)]],
    device MLogicalId*                  slab_act_ids   [[buffer(3)]],
    device half*                        slab_z_fp16    [[buffer(4)]],
    device const float*                 proj32_mat     [[buffer(5)]],
    device const float*                 q16_mat        [[buffer(6)]],
    device const MModelWeightsPacket*   models         [[buffer(7)]],
    device const MPreparedContextItem*  items          [[buffer(8)]],
    device MBatchOutputItem*            out_items      [[buffer(9)]],
    device uint*                        out_eval_cands [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup V4TgState tg;
    v4_execute_batch_impl<MPreparedContextItem, MP1CandidateItem>(
        P, slab_gen, slab_valid_len, slab_act_ids, slab_z_fp16,
        proj32_mat, q16_mat, models, items, out_items, out_eval_cands,
        nullptr, false, tg, tg_id, tid, sg_id, lane);
}

kernel void v4_execute_batch_compact_kernel(
    constant V4MetalParams&             P              [[buffer(0)]],
    device const ulong*                 slab_gen       [[buffer(1)]],
    device const uint*                  slab_valid_len [[buffer(2)]],
    device MLogicalId*                  slab_act_ids   [[buffer(3)]],
    device half*                        slab_z_fp16    [[buffer(4)]],
    device const float*                 proj32_mat     [[buffer(5)]],
    device const float*                 q16_mat        [[buffer(6)]],
    device const MModelWeightsPacket*   models         [[buffer(7)]],
    device const MCompactContextItem*   items          [[buffer(8)]],
    device MBatchOutputItem*            out_items      [[buffer(9)]],
    device uint*                        out_eval_cands [[buffer(10)]],
    device const float*                 inline_pool    [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup V4TgState tg;
    v4_execute_batch_impl<MCompactContextItem, MCompactP1Meta>(
        P, slab_gen, slab_valid_len, slab_act_ids, slab_z_fp16,
        proj32_mat, q16_mat, models, items, out_items, out_eval_cands,
        inline_pool, true, tg, tg_id, tid, sg_id, lane);
}
)MSL";

}  // namespace v4::metal_detail
