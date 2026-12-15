// ============================================================================
// SynapticContinuum — ContinuumCore v2: Metal Shading Language (MSL) Kernels
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
// Compiled dynamically on Apple Silicon at runtime via `newLibraryWithSource:`
// (zero `xcrun metal` CLI dependency).
//
// ABI & Precision Rules:
//   1. Every POD struct below mirrors `continuum_arena.hpp` and
//      `continuum_math_common.hpp` byte-for-byte on arm64 C++20 (verified by
//      static_asserts in `backend_metal.mm`).
//   2. MSL does not support `double` (fp64) arithmetic or buffer types. All C++
//      `double` timestamps are mirrored as `uint64_t` raw IEEE-754 bit patterns
//      (`*_bits`) with an exact 53-bit relative difference decoder
//      `f64_diff_to_f32()` so large simulation clocks never lose dt precision.
//   3. ZERO hardcoded SIMD width (=32): every cooperative reduction and vector
//      loop parameterizes via `[[threads_per_simdgroup]]`,
//      `[[thread_index_in_simdgroup]]`, and `[[simdgroup_index_in_threadgroup]]`.
//   4. Atomic float updates use Metal 3.0 native `atomic_float` when
//      `__METAL_VERSION__ >= 300` and a lock-free `atomic_uint` CAS helper on
//      earlier Metal revisions.
//
// Canonical Buffer Bindings (shared across all 6 kernels):
//   buffer(0)  : constant MetalDispatchParams& params
//   buffer(1)  : constant ContinuumConfigV2&   cfg
//   buffer(2)  : device MetalRuntimeState*       rt_state
//   buffer(3)  : device NodePage*                node_pages
//   buffer(4)  : device ActivationPage*          act_pages
//   buffer(5)  : device TrajectoryPage*          traj_pages
//   buffer(6)  : device EdgePage*                edge_pages
//   buffer(7)  : device DimGroupPage*            dim_group_pages
//   buffer(8)  : device const IdMapEntry*        node_id_map
//   buffer(9)  : device const IdMapEntry*        act_id_map
//   buffer(10) : device const IdMapEntry*        traj_id_map
//   buffer(11) : device const IdMapEntry*        edge_id_map
//   buffer(12) : device RegionV2*                regions
//   buffer(13) : device PhysicalSegmentV2*       segments
//   buffer(14) : device SegmentMessageV2*        seg_messages
//   buffer(15) : device WorkItem*                work_in
//   buffer(16) : device WorkItem*                work_out
//   buffer(17) : device WorkBatchHeader*         batch_headers
//   buffer(18) : device GeomResolveScratch*      geom_scratch
//   buffer(19) : device MorphoProposal*          morpho_proposals
//   buffer(20) : device NodeDeltaRecord*         node_deltas
//   buffer(21) : device MetalIndirectDispatchArgs* indirect_dispatch_args
// ============================================================================

#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

// ============================================================================
// 1. CONSTANTS & ENUMS (Mirrored from continuum_arena.hpp / math_common.hpp)
// ============================================================================
constant uint DIM_TILE          = 16u;
constant uint D_OBS_V2          = 24u;
constant uint D_CTX_V2          = 12u;
constant uint D_OUT_V2          = 16u;
constant uint D_CARRY_V2        = 16u;
constant uint D_MOD_V2          = 6u;
constant uint D_LOCAL_TILE      = 6u;

constant uint NODE_PAGE_CAP     = 64u;
constant uint ACT_PAGE_CAP      = 256u;
constant uint TRAJ_PAGE_CAP     = 64u;
constant uint EDGE_PAGE_CAP     = 256u;
constant uint NODE_REF_RING     = 32u;
constant uint CAUSAL_SUCC_CAP   = 8u;
constant uint MAX_REGIONS_V2    = 8u;
constant uint NUM_LAWS_V2       = 6u;
constant uint MAX_SEGMENTS_V2   = 32u;
constant uint INVALID_U32       = 0xFFFFFFFFu;
constant ulong U64_TOMBSTONE    = 0xFFFFFFFFFFFFFFFFul;

// ModDimV2
constant uint MOD_SURPRISE      = 0u;
constant uint MOD_NOVELTY       = 1u;
constant uint MOD_SALIENCE      = 2u;
constant uint MOD_CONSOL_DRIVE  = 3u;
constant uint MOD_UNCERTAINTY   = 4u;
constant uint MOD_HABITUATION   = 5u;

// LocalLawV2
constant uint LAW_FAST_SENS     = 0u;
constant uint LAW_PHASE_BIND    = 1u;
constant uint LAW_PRED_CODE     = 2u;
constant uint LAW_CONSOL_SLOW   = 3u;
constant uint LAW_RETRO_CREDIT  = 4u;
constant uint LAW_GEOM_FLOW     = 5u;

// ProvenanceV2
constant uchar PROV_OBSERVED               = 0u;
constant uchar PROV_INFERRED               = 1u;
constant uchar PROV_RECALLED               = 2u;
constant uchar PROV_IMAGINED_FUTURE        = 3u;
constant uchar PROV_WEAK_SPECULATIVE       = 4u;
constant uchar PROV_RETROSPECTIVE_REVISION = 5u;
constant uchar PROV_ORGAN_PROPOSAL         = 6u;

// TrajectoryStatusV2
constant uchar TRAJ_EMPTY            = 0u;
constant uchar TRAJ_ACTIVE           = 1u;
constant uchar TRAJ_WEAK_SPECULATIVE = 2u;
constant uchar TRAJ_INTERRUPTED      = 3u;
constant uchar TRAJ_CONVERGED        = 4u;
constant uchar TRAJ_DORMANT          = 5u;
constant uchar TRAJ_CONSOLIDATED     = 6u;
constant uchar TRAJ_DEAD_END         = 7u;
constant uchar TRAJ_EXPIRED          = 8u;

// NodeStatusV2
constant uchar NODE_UNUSED              = 0u;
constant uchar NODE_TENTATIVE_SHADOW    = 1u;
constant uchar NODE_ACTIVE              = 2u;
constant uchar NODE_DORMANT             = 3u;
constant uchar NODE_PROTECTED_EXCEPTION = 4u;
constant uchar NODE_MERGED_TOMBSTONE    = 5u;

// FreezeMask
constant uint FREEZE_WEIGHTS       = 1u << 0;
constant uint FREEZE_GEOMETRY      = 1u << 1;
constant uint FREEZE_RETRO_CREDIT  = 1u << 2;
constant uint FREEZE_EDGES         = 1u << 3;
constant uint FREEZE_DIM_EXPANSION = 1u << 4;
constant uint FREEZE_CONSOLIDATION = 1u << 5;
constant uint FREEZE_MORPHO_TOPO   = 1u << 6;

// Handle & Activation Flags
constant uint HFLAG_OBSERVED_IMMUT = 1u << 1;
constant uchar ACT_FLAG_HAS_OUT    = 1u << 2;
constant uchar ACT_FLAG_REVISED    = 1u << 5;
constant uchar ACT_FLAG_PINNED_EXC = 1u << 6;

// OpTypeV2
constant ushort OP_NONE                  = 0u;
constant ushort OP_GEOM_PREDICT_RESOLVE  = 1u;
constant ushort OP_HIST_ATTN_DEREF       = 2u;
constant ushort OP_FRONTIER_PROPAGATE    = 3u;
constant ushort OP_WEAK_FORK_EVAL        = 4u;
constant ushort OP_RETRO_CAUSAL_TRAVERSE = 5u;
constant ushort OP_PLASTICITY_GEOM_UPD   = 6u;
constant ushort OP_SEGMENT_MSG_DELIVER   = 7u;
constant ushort OP_QUIET_CONSOLIDATE     = 8u;
constant uint   OP_COUNT                 = 9u;

// MorphoProposalKind
constant uchar MORPHO_NONE          = 0u;
constant uchar MORPHO_SPROUT_SHADOW = 1u;
constant uchar MORPHO_SPLIT_BIMODAL = 2u;
constant uchar MORPHO_MERGE_EQUIV   = 3u;
constant uchar MORPHO_EXPAND_DIM    = 4u;
constant uchar MORPHO_DORMANT_PRUNE = 5u;
constant uchar MORPHO_PIN_EXCEPTION = 6u;
constant uchar MORPHO_SPAWN_EDGE    = 7u;

constant uint MAX_TOPK_RESOLVE = 6u;
constant uint MAX_BATCH_DIM_GROUPS = 8u;
constant uint MAX_BATCH_SLOTS = OP_COUNT * MAX_BATCH_DIM_GROUPS; // 72

// ============================================================================
// 2. C++20 ABI-MATCHED POD STRUCTS
// ============================================================================
struct Handle64 {
    ulong logical_id;
    uint  page_idx;
    uint  slot_idx;
    uint  generation;
    uint  flags;
};

struct IdMapEntry {
    ulong logical_id;
    uint  page_idx;
    uint  slot_idx;
    uint  generation;
    uint  flags;
};

struct DimGroupPage {
    uint  group_id;
    uint  node_page_idx;
    uint  geom_version;
    uint  active_dims;
    float coords[NODE_PAGE_CAP][DIM_TILE];
    float velocity[NODE_PAGE_CAP][DIM_TILE];
    float diag_precision[NODE_PAGE_CAP][DIM_TILE];
};

struct NodeRefSlot {
    ulong act_logical_id;
    ulong traj_logical_id;
    uint  act_page_idx;
    uint  act_slot_idx;
    uint  act_generation;
    float native_time;
};

struct NodePage {
    uint  page_idx;
    uint  active_count;
    ulong logical_id[NODE_PAGE_CAP];
    uint  generation[NODE_PAGE_CAP];
    uint  segment_id[NODE_PAGE_CAP];
    uint  geom_version[NODE_PAGE_CAP];
    ulong remap_target_id[NODE_PAGE_CAP];
    uchar status[NODE_PAGE_CAP];
    uchar has_ctx[NODE_PAGE_CAP];
    uchar local_dim[NODE_PAGE_CAP];
    uchar dim_group_count[NODE_PAGE_CAP];
    float w_x[NODE_PAGE_CAP][D_OBS_V2];
    float w_c[NODE_PAGE_CAP][D_CTX_V2];
    float embed[NODE_PAGE_CAP][DIM_TILE];
    float y_proto[NODE_PAGE_CAP][D_OUT_V2];
    float y_alt[NODE_PAGE_CAP][D_OUT_V2];
    float alt_weight[NODE_PAGE_CAP];
    float subspace[NODE_PAGE_CAP][D_LOCAL_TILE][D_OBS_V2];
    float subspace_var[NODE_PAGE_CAP][D_LOCAL_TILE];
    float W_local[NODE_PAGE_CAP][D_OUT_V2][D_LOCAL_TILE];
    float region_weights[NODE_PAGE_CAP][MAX_REGIONS_V2];
    NodeRefSlot hist_refs[NODE_PAGE_CAP][NODE_REF_RING];
    uint  ref_head[NODE_PAGE_CAP];
    uint  ref_count[NODE_PAGE_CAP];
    float maturity[NODE_PAGE_CAP];
    float meta_tag[NODE_PAGE_CAP];
    float fatigue[NODE_PAGE_CAP];
    float spread_ema[NODE_PAGE_CAP];
    float err_ema[NODE_PAGE_CAP];
    float residual_consistency[NODE_PAGE_CAP];
    float mean_err_vec[NODE_PAGE_CAP][D_OUT_V2];
    float mag_ema[NODE_PAGE_CAP];
    ulong hit_count[NODE_PAGE_CAP];
    ulong first_hit_time_bits[NODE_PAGE_CAP];
    ulong last_hit_time_bits[NODE_PAGE_CAP];
};

struct ActivationPage {
    uint  page_idx;
    uint  used_count;
    uchar is_imagined_page;
    uchar _pad0[7];
    ulong logical_id[ACT_PAGE_CAP];
    uint  generation[ACT_PAGE_CAP];
    ulong traj_logical_id[ACT_PAGE_CAP];
    ulong parent_act_id[ACT_PAGE_CAP];
    ulong alt_parent_act_id[ACT_PAGE_CAP];
    ulong causal_succ_ids[ACT_PAGE_CAP][CAUSAL_SUCC_CAP];
    uchar causal_succ_count[ACT_PAGE_CAP];
    ulong orig_node_logical_id[ACT_PAGE_CAP];
    uint  orig_geom_version[ACT_PAGE_CAP];
    uint  segment_id[ACT_PAGE_CAP];
    uint  law_version[ACT_PAGE_CAP];
    uint  causal_depth[ACT_PAGE_CAP];
    ulong native_time_bits[ACT_PAGE_CAP];
    uchar provenance[ACT_PAGE_CAP];
    uchar flags[ACT_PAGE_CAP];
    float energy[ACT_PAGE_CAP];
    float phase_re[ACT_PAGE_CAP];
    float phase_im[ACT_PAGE_CAP];
    float prob_env[ACT_PAGE_CAP];
    float uncertainty[ACT_PAGE_CAP];
    float priority[ACT_PAGE_CAP];
    float consequence_mag[ACT_PAGE_CAP];
    float credit_weight[ACT_PAGE_CAP];
    float z_geom[ACT_PAGE_CAP][DIM_TILE];
    float z_pred_next[ACT_PAGE_CAP][DIM_TILE];
    float x_obs[ACT_PAGE_CAP][D_OBS_V2];
    float c_obs[ACT_PAGE_CAP][D_CTX_V2];
    float h_carry[ACT_PAGE_CAP][D_CARRY_V2];
    float m_snap[ACT_PAGE_CAP][D_MOD_V2];
    float y_pred[ACT_PAGE_CAP][D_OUT_V2];
    float y_outcome[ACT_PAGE_CAP][D_OUT_V2];
};

struct TrajectoryPage {
    uint  page_idx;
    uint  active_count;
    ulong logical_id[TRAJ_PAGE_CAP];
    uint  generation[TRAJ_PAGE_CAP];
    ulong root_act_id[TRAJ_PAGE_CAP];
    ulong head_act_id[TRAJ_PAGE_CAP];
    ulong branched_from_act_id[TRAJ_PAGE_CAP];
    ulong parent_traj_id[TRAJ_PAGE_CAP];
    ulong converged_into_traj_id[TRAJ_PAGE_CAP];
    uint  primary_region_id[TRAJ_PAGE_CAP];
    uint  primary_segment_id[TRAJ_PAGE_CAP];
    uchar status[TRAJ_PAGE_CAP];
    uint  length[TRAJ_PAGE_CAP];
    uint  horizon_depth[TRAJ_PAGE_CAP];
    uint  max_horizon_budget[TRAJ_PAGE_CAP];
    uint  revision_count[TRAJ_PAGE_CAP];
    uint  fork_children_count[TRAJ_PAGE_CAP];
    ulong created_time_bits[TRAJ_PAGE_CAP];
    ulong last_active_time_bits[TRAJ_PAGE_CAP];
    ulong next_ready_time_bits[TRAJ_PAGE_CAP];
    float prob_env[TRAJ_PAGE_CAP];
    float energy[TRAJ_PAGE_CAP];
    float priority[TRAJ_PAGE_CAP];
    float eligibility[TRAJ_PAGE_CAP];
    float cadence_scale[TRAJ_PAGE_CAP];
    float temporal_tau[TRAJ_PAGE_CAP];
    float depth_lambda[TRAJ_PAGE_CAP];
    float uncertainty[TRAJ_PAGE_CAP];
    float cumulative_surprise[TRAJ_PAGE_CAP];
    float expected_info_gain[TRAJ_PAGE_CAP];
    float z_head[TRAJ_PAGE_CAP][DIM_TILE];
    float z_vel[TRAJ_PAGE_CAP][DIM_TILE];
    float carried_ctx[TRAJ_PAGE_CAP][D_CARRY_V2];
    float mod_summary[TRAJ_PAGE_CAP][D_MOD_V2];
    float last_y_pred[TRAJ_PAGE_CAP][D_OUT_V2];
};

struct EdgePage {
    uint  page_idx;
    uint  active_count;
    ulong logical_id[EDGE_PAGE_CAP];
    uint  generation[EDGE_PAGE_CAP];
    ulong src_node_id[EDGE_PAGE_CAP];
    ulong dst_node_id[EDGE_PAGE_CAP];
    uint  src_segment_id[EDGE_PAGE_CAP];
    uint  dst_segment_id[EDGE_PAGE_CAP];
    uchar active[EDGE_PAGE_CAP];
    uchar kind[EDGE_PAGE_CAP];
    float weight[EDGE_PAGE_CAP];
    float eligibility[EDGE_PAGE_CAP];
    float usage_ema[EDGE_PAGE_CAP];
    float delta_z[EDGE_PAGE_CAP][DIM_TILE];
    uint  age[EDGE_PAGE_CAP];
};

struct RegionV2 {
    uint  region_id;
    float law_mix[NUM_LAWS_V2];
    float law_logits[NUM_LAWS_V2];
    uint  enabled_law_mask;
    float hyst_accum;
    uchar investigator_fixed;
    uchar _pad0[3];
    uint  freeze_mask;
    float omega_phase;
    float cadence_rate;
    float tau_sens;
    float lr_scale;
    float history_influence;
    float temporal_decay_tau;
    float mod_local[D_MOD_V2];
    float ambient_state[D_CARRY_V2];
    float phase_re;
    float phase_im;
    float err_ema;
    ulong op_count;
};

struct SegmentMessageV2 {
    uchar valid;
    uchar _pad0[3];
    uint  src_seg;
    uint  dst_seg;
    uint  _pad1;
    ulong src_act_id;
    ulong target_traj_id;
    ulong delivery_time_bits;
    float weight;
    float priority;
    float phase_re;
    float phase_im;
    float z_hint[DIM_TILE];
    float payload[D_CARRY_V2];
};

struct PhysicalSegmentV2 {
    uint  seg_id;
    uint  active_node_count;
    uint  local_node_pages[8];
    uint  local_page_count;
    uint  neighbor_segs[8];
    uint  neighbor_seg_count;
    float centroid_geom[DIM_TILE];
    float activity_energy;
    float inbox_energy;
    float inbox_accum[D_CARRY_V2];
    ulong last_active_time_bits;
};

struct ContinuumConfigV2 {
    uint  k_active_segments;
    uint  k_spatial_neighbors;
    uint  k_deref_trajectories;
    float spatial_sigma;
    float geom_unrepresented_thresh;
    float weak_fork_energy;
    float weak_fork_cadence;
    float weak_fork_promote_thresh;
    float weak_fork_expire_thresh;
    float retro_error_thresh;
    uint  retro_max_depth;
    float history_influence_scale;
    float temporal_decay_scale;
    float branch_budget_scale;
    float global_mod_override;
    float quiet_consol_lr;
    uint  global_freeze_mask;
    uchar deterministic_reduction;
    uchar _pad0[3];
};

struct WorkItem {
    ushort op_type;
    ushort dim_group_id;
    uint   segment_id;
    uint   region_id;
    uint   _pad0;
    ulong  traj_logical_id;
    ulong  act_logical_id;
    ulong  node_logical_id;
    ulong  ready_time_bits;
    ulong  expire_time_bits;
    float  priority;
    float  prob_env;
    uchar  is_rare_protected;
    uchar  horizon_step;
    ushort flags;
    uint   _pad1;
};

struct WorkBatchHeader {
    ushort op_type;
    ushort dim_group_id;
    uint   item_offset;
    uint   item_count;
    uint   rare_lane_count;
    ulong  batch_native_time_bits;
};

struct MorphoProposal {
    uchar  kind;
    uchar  has_ctx;
    ushort dim_group_id;
    uint   segment_id;
    uint   region_id;
    uint   _pad0;
    ulong  primary_node_id;
    ulong  secondary_node_id;
    ulong  trigger_act_id;
    float  score;
    float  z_target[DIM_TILE];
    float  x_proto[D_OBS_V2];
    float  c_proto[D_CTX_V2];
    float  y_target[D_OUT_V2];
    float  consequence_mag;
};

struct NodeDeltaRecord {
    ulong node_logical_id;
    ulong act_logical_id;
    float lr_eff;
    float err_norm;
    float d_embed[DIM_TILE];
    float d_y_proto[D_OUT_V2];
    float d_fatigue;
    float d_meta_tag;
};

// Metal-internal dispatch parameters & device runtime state
struct MetalDispatchParams {
    WorkBatchHeader batch_header;
    ulong now_time_bits;
    uint  in_work_count;
    uint  max_dim_groups;
    uint  node_page_count;
    uint  act_page_count;
    uint  traj_page_count;
    uint  edge_page_count;
    uint  dim_group_page_count;
    uint  node_map_mask;
    uint  act_map_mask;
    uint  traj_map_mask;
    uint  edge_map_mask;
    uint  max_frontier_items;
    uint  max_seg_messages;
    uint  max_morpho_proposals;
    uint  max_node_deltas;
    uint  max_weak_forks_per_traj;
    uint  max_horizon_cap;
    uint  rare_quota_per_batch;
    uint  simds_per_tg_dispatch; // Host TG SIMD-group count for K1 indirect arg calculation
};

struct MetalIndirectDispatchArgs {
    uint threadgroups_x;
    uint threadgroups_y;
    uint threadgroups_z;
};

struct GeomResolveScratch {
    uint  found_count;
    float min_dist;
    ulong node_ids[MAX_TOPK_RESOLVE];
    uint  node_pages[MAX_TOPK_RESOLVE];
    uint  node_slots[MAX_TOPK_RESOLVE];
    float affinities[MAX_TOPK_RESOLVE];
};

struct MetalRuntimeState {
    atomic_uint next_frontier_count;
    atomic_uint morpho_write_idx;
    atomic_uint delta_write_idx;
    atomic_uint msg_write_idx;
    uint        ready_work_total;
    uint        deferred_work_count;
    uint        active_batch_count;
    uint        _pad0;

    // Atomic telemetry counters synced back into AccountingStats at boundary
    atomic_uint stat_ops_executed;
    atomic_uint stat_batches_dispatched;
    atomic_uint stat_frontier_enqueued;
    atomic_uint stat_frontier_overflow_dropped;
    atomic_uint stat_frontier_expired;
    atomic_uint stat_seg_msgs_sent;
    atomic_uint stat_seg_msgs_delivered;
    atomic_uint stat_seg_msgs_dropped;
    atomic_uint stat_morpho_emitted;
    atomic_uint stat_morpho_dropped;
    atomic_uint stat_weak_forks_spawned;
    atomic_uint stat_weak_forks_promoted;
    atomic_uint stat_weak_forks_expired;
    atomic_uint stat_retro_revisions;
    atomic_uint stat_retro_branches_spawned;
    atomic_uint stat_cross_traj_factors_used;
    atomic_uint stat_geom_gap_triggers;
};

// ============================================================================
// 3. PORTABLE DEVICE HELPERS (IEEE-754 f64->f32, Atomic Float, IdMap Lookup)
// ============================================================================
inline float sc_clampf(float v, float lo, float hi) {
    return clamp(v, lo, hi);
}

inline float sc_sigmoid(float x) {
    float cx = sc_clampf(x, -12.0f, 12.0f);
    return 1.0f / (1.0f + exp(-cx));
}

// Convert IEEE-754 binary64 bits to float (supports 0, normal, sign)
inline float f64_bits_to_f32(ulong bits) {
    uint sign = uint((bits >> 63) & 1ul);
    int  exp64 = int((bits >> 52) & 0x7FFul);
    ulong frac = bits & 0x000FFFFFFFFFFFFFul;
    if (exp64 == 0) return 0.0f;
    if (exp64 == 0x7FF) {
        uint inf_bits = (sign << 31) | 0x7F800000u | (frac != 0ul ? 0x00400000u : 0u);
        return as_type<float>(inf_bits);
    }
    int exp32 = exp64 - 1023 + 127;
    if (exp32 <= 0) return 0.0f;
    if (exp32 >= 255) return as_type<float>((sign << 31) | 0x7F800000u);
    uint frac32 = uint(frac >> 29);
    return as_type<float>((sign << 31) | (uint(exp32) << 23) | frac32);
}

// High-precision relative difference (a - b) from raw IEEE-754 fp64 bits.
// Preserves full 53-bit precision for non-negative simulation clocks even at large t!
inline float f64_diff_to_f32(ulong a_bits, ulong b_bits) {
    if (a_bits == b_bits) return 0.0f;
    uint sa = uint((a_bits >> 63) & 1ul);
    uint sb = uint((b_bits >> 63) & 1ul);
    if (sa != 0u || sb != 0u) {
        return f64_bits_to_f32(a_bits) - f64_bits_to_f32(b_bits);
    }
    bool neg = (a_bits < b_bits);
    ulong hi = neg ? b_bits : a_bits;
    ulong lo = neg ? a_bits : b_bits;
    int e_hi = int((hi >> 52) & 0x7FFul);
    int e_lo = int((lo >> 52) & 0x7FFul);
    if (e_lo == 0) {
        float mag = f64_bits_to_f32(hi);
        return neg ? -mag : mag;
    }
    int de = e_hi - e_lo;
    if (de > 54) {
        float mag = f64_bits_to_f32(hi);
        return neg ? -mag : mag;
    }
    ulong m_hi = (1ul << 52) | (hi & 0x000FFFFFFFFFFFFFul);
    ulong m_lo = ((1ul << 52) | (lo & 0x000FFFFFFFFFFFFFul)) >> de;
    ulong diff_m = (m_hi >= m_lo) ? (m_hi - m_lo) : 0ul;
    if (diff_m == 0ul) return 0.0f;
    uint lz = clz(diff_m); // Leading zeros in 64-bit
    int shift = int(lz) - 11; // 63 - 52 = 11
    int e_res = e_hi - shift;
    if (e_res <= 0) return 0.0f;
    ulong norm_m = (shift >= 0) ? (diff_m << shift) : (diff_m >> (-shift));
    int exp32 = e_res - 1023 + 127;
    if (exp32 <= 0) return 0.0f;
    if (exp32 >= 255) return neg ? -INFINITY : INFINITY;
    uint frac32 = uint((norm_m & 0x000FFFFFFFFFFFFFul) >> 29);
    float mag = as_type<float>((uint(exp32) << 23) | frac32);
    return neg ? -mag : mag;
}

inline void sc_atomic_add_float(device float* addr, float val) {
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 300)
    device atomic_float* aptr = reinterpret_cast<device atomic_float*>(addr);
    atomic_fetch_add_explicit(aptr, val, memory_order_relaxed);
#else
    device atomic_uint* uptr = reinterpret_cast<device atomic_uint*>(addr);
    uint expected = atomic_load_explicit(uptr, memory_order_relaxed);
    for (;;) {
        float cur = as_type<float>(expected);
        uint desired = as_type<uint>(cur + val);
        if (atomic_compare_exchange_weak_explicit(
                uptr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
#endif
}

inline void sc_atomic_add_clamp_float(device float* addr, float delta, float lo, float hi) {
    device atomic_uint* uptr = reinterpret_cast<device atomic_uint*>(addr);
    uint expected = atomic_load_explicit(uptr, memory_order_relaxed);
    for (;;) {
        float cur = as_type<float>(expected);
        float nxt = sc_clampf(cur + delta, lo, hi);
        uint desired = as_type<uint>(nxt);
        if (desired == expected) break;
        if (atomic_compare_exchange_weak_explicit(
                uptr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline void sc_atomic_mul_clamp_float(device float* addr, float factor, float lo, float hi) {
    device atomic_uint* uptr = reinterpret_cast<device atomic_uint*>(addr);
    uint expected = atomic_load_explicit(uptr, memory_order_relaxed);
    for (;;) {
        float cur = as_type<float>(expected);
        float nxt = sc_clampf(cur * factor, lo, hi);
        uint desired = as_type<uint>(nxt);
        if (desired == expected) break;
        if (atomic_compare_exchange_weak_explicit(
                uptr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline uint sc_hash64(ulong x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ul;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebul;
    x ^= x >> 31;
    return uint(x);
}

inline bool sc_idmap_lookup(
    device const IdMapEntry* entries,
    uint mask,
    ulong logical_id,
    thread Handle64& out_h)
{
    if (logical_id == 0ul || mask == 0u) return false;
    uint idx = sc_hash64(logical_id) & mask;
    for (uint probe = 0u; probe <= mask; ++probe) {
        IdMapEntry e = entries[idx];
        if (e.logical_id == 0ul) return false;
        if (e.logical_id == logical_id) {
            out_h.logical_id = e.logical_id;
            out_h.page_idx = e.page_idx;
            out_h.slot_idx = e.slot_idx;
            out_h.generation = e.generation;
            out_h.flags = e.flags;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

// Resolve present node handle, following MERGED_TOMBSTONE remaps up to 4 hops
inline bool sc_resolve_node_handle(
    device const NodePage* node_pages,
    uint node_page_count,
    device const IdMapEntry* node_id_map,
    uint node_map_mask,
    ulong logical_id,
    thread Handle64& out_h)
{
    ulong cur_id = logical_id;
    for (uint hop = 0u; hop < 4u; ++hop) {
        Handle64 h;
        if (!sc_idmap_lookup(node_id_map, node_map_mask, cur_id, h)) return false;
        if (h.page_idx >= node_page_count || h.slot_idx >= NODE_PAGE_CAP) return false;
        if (node_pages[h.page_idx].generation[h.slot_idx] != h.generation) return false;
        uchar st = node_pages[h.page_idx].status[h.slot_idx];
        if (st == NODE_MERGED_TOMBSTONE) {
            ulong next_id = node_pages[h.page_idx].remap_target_id[h.slot_idx];
            if (next_id == 0ul || next_id == cur_id) return false;
            cur_id = next_id;
            continue;
        }
        out_h = h;
        return true;
    }
    return false;
}

// Mirrored math primitives from continuum_math_common.hpp
inline float sc_temporal_depth_weight(float dt, float depth, float tau, float lambda, float salience_override) {
    float safe_tau = (tau > 0.25f) ? tau : 0.25f;
    float safe_lam = (lambda > 0.25f) ? lambda : 0.25f;
    float base = exp(-((dt > 0.0f ? dt : 0.0f) / safe_tau) - ((depth > 0.0f ? depth : 0.0f) / safe_lam));
    float sal = sc_clampf(salience_override, 0.0f, 1.0f);
    return base + (1.0f - base) * (0.35f * sal);
}

inline float sc_corr_aware_factor_weight(
    float geom_aff,
    float ctx_cos,
    float mod_match,
    float time_decay,
    float credit,
    uint shared_ancestry_hits)
{
    float indep_corr = rsqrt(1.0f + float(shared_ancestry_hits));
    float ctx_pos = (ctx_cos > -0.25f) ? (0.5f + 0.5f * ctx_cos) : 0.05f;
    float w = geom_aff * ctx_pos * (0.65f + 0.35f * mod_match) * time_decay *
              sc_clampf(credit, 0.05f, 1.5f) * indep_corr;
    return (w > 1e-6f) ? w : 0.0f;
}

inline float sc_exploration_priority(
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

inline void sc_emit_morpho_proposal(
    device MetalRuntimeState* rt_state,
    device MorphoProposal* morpho_proposals,
    uint max_proposals,
    thread const MorphoProposal& prop)
{
    uint idx = atomic_fetch_add_explicit(&rt_state->morpho_write_idx, 1u, memory_order_relaxed);
    if (idx < max_proposals) {
        morpho_proposals[idx] = prop;
        atomic_fetch_add_explicit(&rt_state->stat_morpho_emitted, 1u, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&rt_state->stat_morpho_dropped, 1u, memory_order_relaxed);
    }
}

inline void sc_enqueue_next_work(
    device MetalRuntimeState* rt_state,
    device WorkItem* next_frontier,
    uint max_frontier_items,
    thread const WorkItem& item)
{
    uint idx = atomic_fetch_add_explicit(&rt_state->next_frontier_count, 1u, memory_order_relaxed);
    if (idx < max_frontier_items) {
        next_frontier[idx] = item;
        atomic_fetch_add_explicit(&rt_state->stat_frontier_enqueued, 1u, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&rt_state->stat_frontier_overflow_dropped, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// KERNEL 1: k_metal_work_compact_and_schedule
// ============================================================================
// Dispatched as 1 threadgroup (e.g., 256 threads) over `in_work_count`.
// Compacts ready work items into homogeneous `(op_type, dim_group_id)` batches
// in `work_out`, guaranteeing a protected rare-priority lane (`is_rare_protected`
// items placed first in each bucket), accounting for expired & overflow-dropped
// items, and moving future-ready (`ready_time > now`) deferred items back to the
// head of `work_in` for next tick.
// ============================================================================
kernel void k_metal_work_compact_and_schedule(
    constant MetalDispatchParams& params         [[buffer(0)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device WorkItem*              work_in        [[buffer(15)]],
    device WorkItem*              work_out       [[buffer(16)]],
    device WorkBatchHeader*       batch_headers  [[buffer(17)]],
    device MetalIndirectDispatchArgs* indirect_args [[buffer(21)]],
    uint tid                                     [[thread_index_in_threadgroup]],
    uint tg_size                                 [[threads_per_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_w                                  [[threads_per_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    threadgroup atomic_uint tg_rare_cnt[MAX_BATCH_SLOTS];
    threadgroup atomic_uint tg_norm_cnt[MAX_BATCH_SLOTS];
    threadgroup atomic_uint tg_deferred_cnt;
    threadgroup uint        tg_bucket_off[MAX_BATCH_SLOTS];
    threadgroup uint        tg_bucket_rare_cap[MAX_BATCH_SLOTS];
    threadgroup uint        tg_bucket_norm_cap[MAX_BATCH_SLOTS];
    threadgroup atomic_uint tg_rare_cursor[MAX_BATCH_SLOTS];
    threadgroup atomic_uint tg_norm_cursor[MAX_BATCH_SLOTS];
    threadgroup atomic_uint tg_deferred_cursor;
    threadgroup uint        tg_total_ready;
    threadgroup uint        tg_simd_totals[64]; // Supports up to 64 SIMD-groups per TG

    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint num_slots = OP_COUNT * max_dg;

    for (uint s = tid; s < MAX_BATCH_SLOTS; s += tg_size) {
        atomic_store_explicit(&tg_rare_cnt[s], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_norm_cnt[s], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_rare_cursor[s], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_norm_cursor[s], 0u, memory_order_relaxed);
        tg_bucket_off[s] = 0u;
        tg_bucket_rare_cap[s] = 0u;
        tg_bucket_norm_cap[s] = 0u;
    }
    if (tid == 0u) {
        atomic_store_explicit(&tg_deferred_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_deferred_cursor, 0u, memory_order_relaxed);
        tg_total_ready = 0u;
        rt_state->ready_work_total = 0u;
        rt_state->deferred_work_count = 0u;
        rt_state->active_batch_count = 0u;
        atomic_store_explicit(&rt_state->morpho_write_idx, 0u, memory_order_relaxed);
        atomic_store_explicit(&rt_state->delta_write_idx, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: Classify items (expired, deferred, ready-rare, ready-normal)
    const uint n_in = min(params.in_work_count, params.max_frontier_items);
    for (uint i = tid; i < n_in; i += tg_size) {
        WorkItem w = work_in[i];
        if (w.op_type == OP_NONE || w.op_type >= OP_COUNT) continue;
        if (w.expire_time_bits != 0ul &&
            f64_diff_to_f32(w.expire_time_bits, params.now_time_bits) < 0.0f) {
            atomic_fetch_add_explicit(&rt_state->stat_frontier_expired, 1u, memory_order_relaxed);
            continue;
        }
        if (w.ready_time_bits != 0ul &&
            f64_diff_to_f32(w.ready_time_bits, params.now_time_bits) > 1e-5f) {
            atomic_fetch_add_explicit(&tg_deferred_cnt, 1u, memory_order_relaxed);
            continue;
        }
        uint dg = min(uint(w.dim_group_id), max_dg - 1u);
        uint slot = uint(w.op_type) * max_dg + dg;
        if (w.is_rare_protected != 0u) {
            atomic_fetch_add_explicit(&tg_rare_cnt[slot], 1u, memory_order_relaxed);
        } else {
            atomic_fetch_add_explicit(&tg_norm_cnt[slot], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: Compute rare-protected prefix offsets & cap normal items within budget
    if (tid == 0u) {
        uint budget_rem = params.max_frontier_items;
        uint running_off = 0u;
        uint active_batches = 0u;

        // First allocate protected rare lane across all active buckets
        for (uint s = 0u; s < num_slots; ++s) {
            uint rc = atomic_load_explicit(&tg_rare_cnt[s], memory_order_relaxed);
            uint granted_r = min(rc, budget_rem);
            tg_bucket_rare_cap[s] = granted_r;
            budget_rem -= granted_r;
            if (rc > granted_r) {
                atomic_fetch_add_explicit(&rt_state->stat_frontier_overflow_dropped,
                                          rc - granted_r, memory_order_relaxed);
            }
        }
        // Then allocate normal items from remaining budget
        for (uint s = 0u; s < num_slots; ++s) {
            uint nc = atomic_load_explicit(&tg_norm_cnt[s], memory_order_relaxed);
            uint granted_n = min(nc, budget_rem);
            tg_bucket_norm_cap[s] = granted_n;
            budget_rem -= granted_n;
            if (nc > granted_n) {
                atomic_fetch_add_explicit(&rt_state->stat_frontier_overflow_dropped,
                                          nc - granted_n, memory_order_relaxed);
            }
            uint total_b = tg_bucket_rare_cap[s] + granted_n;
            tg_bucket_off[s] = running_off;
            WorkBatchHeader hdr;
            hdr.op_type = ushort(s / max_dg);
            hdr.dim_group_id = ushort(s % max_dg);
            hdr.item_offset = running_off;
            hdr.item_count = total_b;
            hdr.rare_lane_count = tg_bucket_rare_cap[s];
            hdr.batch_native_time_bits = params.now_time_bits;
            batch_headers[s] = hdr;
            uint simds_tg = max(params.simds_per_tg_dispatch, 1u);
            indirect_args[s].threadgroups_x = (total_b > 0u) ? ((total_b + simds_tg - 1u) / simds_tg) : 0u;
            indirect_args[s].threadgroups_y = 1u;
            indirect_args[s].threadgroups_z = 1u;
            running_off += total_b;
            if (total_b > 0u) active_batches++;
        }
        tg_total_ready = running_off;
        rt_state->ready_work_total = running_off;
        rt_state->active_batch_count = active_batches;
        uint def_cnt = atomic_load_explicit(&tg_deferred_cnt, memory_order_relaxed);
        rt_state->deferred_work_count = def_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: Scatter ready items into homogeneous batches in `work_out[0..ready_total)`
    // and deferred items into `work_out[ready_total .. ready_total + deferred_cnt)`.
    const uint ready_total = tg_total_ready;
    for (uint i = tid; i < n_in; i += tg_size) {
        WorkItem w = work_in[i];
        if (w.op_type == OP_NONE || w.op_type >= OP_COUNT) continue;
        if (w.expire_time_bits != 0ul &&
            f64_diff_to_f32(w.expire_time_bits, params.now_time_bits) < 0.0f) {
            continue;
        }
        if (w.ready_time_bits != 0ul &&
            f64_diff_to_f32(w.ready_time_bits, params.now_time_bits) > 1e-5f) {
            uint d_idx = atomic_fetch_add_explicit(&tg_deferred_cursor, 1u, memory_order_relaxed);
            if (ready_total + d_idx < params.max_frontier_items) {
                work_out[ready_total + d_idx] = w;
            } else {
                atomic_fetch_add_explicit(&rt_state->stat_frontier_overflow_dropped, 1u, memory_order_relaxed);
            }
            continue;
        }
        uint dg = min(uint(w.dim_group_id), max_dg - 1u);
        uint slot = uint(w.op_type) * max_dg + dg;
        if (w.is_rare_protected != 0u) {
            uint r_pos = atomic_fetch_add_explicit(&tg_rare_cursor[slot], 1u, memory_order_relaxed);
            if (r_pos < tg_bucket_rare_cap[slot]) {
                work_out[tg_bucket_off[slot] + r_pos] = w;
            }
        } else {
            uint n_pos = atomic_fetch_add_explicit(&tg_norm_cursor[slot], 1u, memory_order_relaxed);
            if (n_pos < tg_bucket_norm_cap[slot]) {
                work_out[tg_bucket_off[slot] + tg_bucket_rare_cap[slot] + n_pos] = w;
            }
        }
    }

    // Also compute a warp-agnostic SIMD prefix demo / health check (unused lanes = 0)
    uint local_ready_count = (tid == 0u) ? ready_total : 0u;
    uint simd_sum_val = simd_sum(local_ready_count);
    if (lane == 0u && simd_idx < 64u) tg_simd_totals[simd_idx] = simd_sum_val;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Pass 4: Copy deferred items back into `work_in[0 .. deferred_cnt)` and
    // initialize `next_frontier_count = deferred_cnt` so K4/K5 append cleanly.
    const uint def_avail = min(rt_state->deferred_work_count,
                               (params.max_frontier_items > ready_total)
                                   ? (params.max_frontier_items - ready_total)
                                   : 0u);
    for (uint d = tid; d < def_avail; d += tg_size) {
        work_in[d] = work_out[ready_total + d];
    }
    if (tid == 0u) {
        atomic_store_explicit(&rt_state->next_frontier_count, def_avail, memory_order_relaxed);
        (void)num_simds;
        (void)simd_w;
        (void)tg_simd_totals[0];
    }
}

// ============================================================================
// KERNEL 2: k_metal_geom_predict_resolve
// ============================================================================
// 1 SIMD-group per WorkItem in an `OP_GEOM_PREDICT_RESOLVE` WorkBatchHeader.
//   - Cooperatively predicts continuous next latent geometry `z_pred_next`
//     (Seed A) using `[[threads_per_simdgroup]]`-parameterized vector loops.
//   - Scans segment-local `NodePage`s (+ sparse `neighbor_segs`) to resolve
//     top-k nearest nodes via SIMD-group cooperative reduction.
//   - Emits `MORPHO_SPROUT_SHADOW` proposal when `min_dist > geom_unrepresented_thresh`.
// ============================================================================
kernel void k_metal_geom_predict_resolve(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device const NodePage*        node_pages     [[buffer(3)]],
    device ActivationPage*        act_pages      [[buffer(4)]],
    device const TrajectoryPage*  traj_pages     [[buffer(5)]],
    device const DimGroupPage*    dim_group_pages [[buffer(7)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device const IdMapEntry*      traj_id_map    [[buffer(10)]],
    device const RegionV2*        regions        [[buffer(12)]],
    device const PhysicalSegmentV2* segments     [[buffer(13)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    device GeomResolveScratch*    geom_scratch   [[buffer(18)]],
    device MorphoProposal*        morpho_proposals [[buffer(19)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_w                                  [[threads_per_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint b_slot = uint(params.batch_header.op_type) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;

    const WorkItem w = work_out[hdr.item_offset + item_local_idx];

    Handle64 act_h, traj_h;
    if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.act_logical_id, act_h)) return;
    if (act_h.page_idx >= params.act_page_count || act_h.slot_idx >= ACT_PAGE_CAP) return;
    if (act_pages[act_h.page_idx].generation[act_h.slot_idx] != act_h.generation) return;

    bool has_traj = sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, traj_h) &&
                    (traj_h.page_idx < params.traj_page_count) &&
                    (traj_h.slot_idx < TRAJ_PAGE_CAP) &&
                    (traj_pages[traj_h.page_idx].generation[traj_h.slot_idx] == traj_h.generation);

    const uint reg_id = min(w.region_id, MAX_REGIONS_V2 - 1u);
    const uint seg_id = min(w.segment_id, MAX_SEGMENTS_V2 - 1u);
    RegionV2 reg = regions[reg_id];
    PhysicalSegmentV2 seg = segments[seg_id];

    // Cooperative 16D continuous geometric displacement prediction (Seed A)
    float flow_gain  = 0.35f + 0.45f * reg.law_mix[LAW_GEOM_FLOW] + 0.20f * reg.law_mix[LAW_FAST_SENS];
    float phase_gain = 0.25f * reg.law_mix[LAW_PHASE_BIND];
    float ctx_gain   = 0.22f * (1.0f + 0.30f * reg.mod_local[MOD_SURPRISE] * cfg.global_mod_override);

    float z_next_local[DIM_TILE];
    float partial_norm_sq = 0.0f;

    // Load z_head / z_vel across lanes; broadcast via simd_shuffle/threadgroup or loop
    // Since DIM_TILE = 16, each lane with d < 16 computes z_pred[d] cleanly; if simd_w < 16,
    // loop strides by simd_w and uses full vector array.
    float z_h[DIM_TILE];
    float z_v[DIM_TILE];
    float c_c[D_CARRY_V2];
    for (uint d = 0u; d < DIM_TILE; ++d) {
        z_h[d] = has_traj ? traj_pages[traj_h.page_idx].z_head[traj_h.slot_idx][d]
                          : act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
        z_v[d] = has_traj ? traj_pages[traj_h.page_idx].z_vel[traj_h.slot_idx][d] : 0.0f;
        c_c[d] = has_traj ? traj_pages[traj_h.page_idx].carried_ctx[traj_h.slot_idx][d]
                          : act_pages[act_h.page_idx].h_carry[act_h.slot_idx][d];
    }

    for (uint d = lane; d < DIM_TILE; d += simd_w) {
        float rot = 0.0f;
        if ((d & 1u) == 0u && (d + 1u) < DIM_TILE) {
            rot = z_h[d] * reg.phase_re - z_h[d + 1u] * reg.phase_im - z_h[d];
        } else if ((d & 1u) == 1u) {
            rot = z_h[d - 1u] * reg.phase_im + z_h[d] * reg.phase_re - z_h[d];
        }
        float v = z_h[d] + flow_gain * z_v[d] + ctx_gain * c_c[d % D_CARRY_V2] + phase_gain * rot;
        z_next_local[d] = v;
        partial_norm_sq += v * v;
    }

    float total_norm_sq = simd_sum(partial_norm_sq);
    float inv_n = (total_norm_sq > 1e-8f) ? rsqrt(total_norm_sq) : 1.0f;
    for (uint d = lane; d < DIM_TILE; d += simd_w) {
        float zn = z_next_local[d] * inv_n;
        act_pages[act_h.page_idx].z_pred_next[act_h.slot_idx][d] = zn;
    }
    simdgroup_barrier(mem_flags::mem_device);

    // Reload normalized z_pred_next across all lanes for segment-scoped node resolution
    float z_pred[DIM_TILE];
    for (uint d = 0u; d < DIM_TILE; ++d) {
        z_pred[d] = act_pages[act_h.page_idx].z_pred_next[act_h.slot_idx][d];
    }

    // Track per-lane best top-K candidates across segment-owned NodePages
    const uint k_target = min(max(cfg.k_spatial_neighbors, 1u), MAX_TOPK_RESOLVE);
    ulong top_ids[MAX_TOPK_RESOLVE];
    uint  top_pgs[MAX_TOPK_RESOLVE];
    uint  top_sls[MAX_TOPK_RESOLVE];
    float top_aff[MAX_TOPK_RESOLVE];
    float lane_min_dist2 = 1e30f;

    for (uint k = 0u; k < MAX_TOPK_RESOLVE; ++k) {
        top_ids[k] = 0ul;
        top_pgs[k] = INVALID_U32;
        top_sls[k] = INVALID_U32;
        top_aff[k] = -1.0f;
    }

    const float denom = max(2.0f * cfg.spatial_sigma * cfg.spatial_sigma, 1e-4f);
    const uint seg_scan_lim = min(max(cfg.k_active_segments, 1u), 1u + seg.neighbor_seg_count);

    for (uint s_idx = 0u; s_idx < seg_scan_lim; ++s_idx) {
        uint cur_seg_id = (s_idx == 0u) ? seg_id : min(seg.neighbor_segs[s_idx - 1u], MAX_SEGMENTS_V2 - 1u);
        PhysicalSegmentV2 cur_seg = segments[cur_seg_id];
        uint lp_cnt = min(cur_seg.local_page_count, 8u);
        for (uint p_i = 0u; p_i < lp_cnt; ++p_i) {
            uint npg = cur_seg.local_node_pages[p_i];
            if (npg >= params.node_page_count) continue;
            uint acnt = min(node_pages[npg].active_count, NODE_PAGE_CAP);

            // Find optional matching DimGroupPage for anisotropic diag_precision
            uint dg_idx = INVALID_U32;
            if (w.dim_group_id > 0u) {
                for (uint g = 0u; g < params.dim_group_page_count; ++g) {
                    if (dim_group_pages[g].node_page_idx == npg &&
                        dim_group_pages[g].group_id == uint(w.dim_group_id)) {
                        dg_idx = g;
                        break;
                    }
                }
            }

            // Cooperative scan over slots in NodePage (strided by simd_w)
            for (uint sl = lane; sl < acnt; sl += simd_w) {
                uchar st = node_pages[npg].status[sl];
                if (st != NODE_ACTIVE && st != NODE_TENTATIVE_SHADOW && st != NODE_PROTECTED_EXCEPTION) {
                    continue;
                }
                float d2 = 0.0f;
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    float node_c = (dg_idx != INVALID_U32)
                                       ? dim_group_pages[dg_idx].coords[sl][d]
                                       : node_pages[npg].embed[sl][d];
                    float prec = (dg_idx != INVALID_U32 && dim_group_pages[dg_idx].diag_precision[sl][d] > 0.05f)
                                     ? dim_group_pages[dg_idx].diag_precision[sl][d]
                                     : 1.0f;
                    float diff = z_pred[d] - node_c;
                    d2 += prec * diff * diff;
                }
                lane_min_dist2 = min(lane_min_dist2, d2);
                float aff = exp(-d2 / denom);

                // Insert into lane's sorted top-k list
                if (aff > top_aff[k_target - 1u]) {
                    uint ins = k_target - 1u;
                    while (ins > 0u && aff > top_aff[ins - 1u]) {
                        top_aff[ins] = top_aff[ins - 1u];
                        top_ids[ins] = top_ids[ins - 1u];
                        top_pgs[ins] = top_pgs[ins - 1u];
                        top_sls[ins] = top_sls[ins - 1u];
                        ins--;
                    }
                    top_aff[ins] = aff;
                    top_ids[ins] = node_pages[npg].logical_id[sl];
                    top_pgs[ins] = npg;
                    top_sls[ins] = sl;
                }
            }
        }
    }

    // Merge per-lane top-k across the SIMD-group using threadgroup scratch
    // (parameterized by simd_idx & simd_w — zero hardcoded 32!)
    threadgroup float tg_cand_aff[64];
    threadgroup ulong tg_cand_id[64];
    threadgroup uint  tg_cand_pg[64];
    threadgroup uint  tg_cand_sl[64];

    float global_min_dist2 = simd_min(lane_min_dist2);
    float global_min_dist = (global_min_dist2 < 1e29f) ? sqrt(global_min_dist2) : 9.99f;

    const uint scratch_idx = act_h.page_idx * ACT_PAGE_CAP + act_h.slot_idx;
    if (lane == 0u) {
        geom_scratch[scratch_idx].found_count = 0u;
        geom_scratch[scratch_idx].min_dist = global_min_dist;
    }

    // Iterative global argmax across SIMD-group for k_target items
    // Uses per-threadgroup slot 0..num_simds-1 safely via simd_idx
    uint cursor_k = 0u;
    for (uint out_k = 0u; out_k < k_target; ++out_k) {
        float best_l_aff = top_aff[cursor_k];
        float round_max_aff = simd_max(best_l_aff);
        if (round_max_aff <= 0.0f) break;

        bool is_winner_candidate = (best_l_aff == round_max_aff);
        // Tie-break deterministically by lowest lane index
        uint winner_lane = simd_min(is_winner_candidate ? lane : 0xFFFFu);

        if (lane == winner_lane && simd_idx < 64u) {
            tg_cand_aff[simd_idx] = top_aff[cursor_k];
            tg_cand_id[simd_idx]  = top_ids[cursor_k];
            tg_cand_pg[simd_idx]  = top_pgs[cursor_k];
            tg_cand_sl[simd_idx]  = top_sls[cursor_k];
            // Pop from winner lane's sorted stack
            for (uint m = cursor_k; m + 1u < k_target; ++m) {
                top_aff[m] = top_aff[m + 1u];
                top_ids[m] = top_ids[m + 1u];
                top_pgs[m] = top_pgs[m + 1u];
                top_sls[m] = top_sls[m + 1u];
            }
            top_aff[k_target - 1u] = -1.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0u && simd_idx < 64u) {
            geom_scratch[scratch_idx].node_ids[out_k]   = tg_cand_id[simd_idx];
            geom_scratch[scratch_idx].node_pages[out_k] = tg_cand_pg[simd_idx];
            geom_scratch[scratch_idx].node_slots[out_k] = tg_cand_sl[simd_idx];
            geom_scratch[scratch_idx].affinities[out_k] = tg_cand_aff[simd_idx];
            geom_scratch[scratch_idx].found_count       = out_k + 1u;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Seed A: Geometric-gap growth detection -> MORPHO_SPROUT_SHADOW proposal
    if (lane == 0u) {
        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        uint eff_freeze = reg.freeze_mask | cfg.global_freeze_mask;
        if (global_min_dist > cfg.geom_unrepresented_thresh &&
            (eff_freeze & FREEZE_MORPHO_TOPO) == 0u) {
            MorphoProposal prop;
            prop.kind = MORPHO_SPROUT_SHADOW;
            prop.has_ctx = 1u;
            prop.dim_group_id = w.dim_group_id;
            prop.segment_id = seg_id;
            prop.region_id = reg_id;
            prop._pad0 = 0u;
            prop.primary_node_id = (geom_scratch[scratch_idx].found_count > 0u)
                                       ? geom_scratch[scratch_idx].node_ids[0]
                                       : 0ul;
            prop.secondary_node_id = 0ul;
            prop.trigger_act_id = act_h.logical_id;
            prop.score = global_min_dist - cfg.geom_unrepresented_thresh;
            for (uint d = 0u; d < DIM_TILE; ++d) {
                prop.z_target[d] = z_pred[d];
            }
            for (uint d = 0u; d < D_OBS_V2; ++d) {
                prop.x_proto[d] = act_pages[act_h.page_idx].x_obs[act_h.slot_idx][d];
            }
            for (uint d = 0u; d < D_CTX_V2; ++d) {
                prop.c_proto[d] = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];
            }
            for (uint d = 0u; d < D_OUT_V2; ++d) {
                prop.y_target[d] = act_pages[act_h.page_idx].y_pred[act_h.slot_idx][d];
            }
            prop.consequence_mag = act_pages[act_h.page_idx].consequence_mag[act_h.slot_idx];
            sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, prop);
            atomic_fetch_add_explicit(&rt_state->stat_geom_gap_triggers, 1u, memory_order_relaxed);
        }
    }
}

// ============================================================================
// KERNEL 3: k_metal_hist_attn_deref
// ============================================================================
// Exact + spatial historical attention + cross-trajectory factor dereferencing
// (Seed C) with shared-root correlation-aware downweighting (`1/sqrt(1 + hits)`).
// Uses `simd_sum` / `threadgroup` reductions parameterized by `[[threads_per_simdgroup]]`.
// ============================================================================
kernel void k_metal_hist_attn_deref(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device const NodePage*        node_pages     [[buffer(3)]],
    device ActivationPage*        act_pages      [[buffer(4)]],
    device TrajectoryPage*        traj_pages     [[buffer(5)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device const IdMapEntry*      traj_id_map    [[buffer(10)]],
    device const RegionV2*        regions        [[buffer(12)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    device const GeomResolveScratch* geom_scratch [[buffer(18)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_w                                  [[threads_per_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint b_slot = uint(params.batch_header.op_type) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;

    const WorkItem w = work_out[hdr.item_offset + item_local_idx];

    Handle64 act_h, traj_h;
    if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.act_logical_id, act_h)) return;
    if (act_h.page_idx >= params.act_page_count || act_h.slot_idx >= ACT_PAGE_CAP) return;
    if (act_pages[act_h.page_idx].generation[act_h.slot_idx] != act_h.generation) return;

    bool has_traj = sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, traj_h) &&
                    (traj_h.page_idx < params.traj_page_count) &&
                    (traj_h.slot_idx < TRAJ_PAGE_CAP) &&
                    (traj_pages[traj_h.page_idx].generation[traj_h.slot_idx] == traj_h.generation);

    const ulong cur_root_act = has_traj ? traj_pages[traj_h.page_idx].root_act_id[traj_h.slot_idx] : 0ul;
    const ulong cur_branch_act = has_traj ? traj_pages[traj_h.page_idx].branched_from_act_id[traj_h.slot_idx] : 0ul;
    const float cur_tau = (has_traj ? traj_pages[traj_h.page_idx].temporal_tau[traj_h.slot_idx] : 20.0f)
                          * cfg.temporal_decay_scale;
    const float cur_lam = has_traj ? traj_pages[traj_h.page_idx].depth_lambda[traj_h.slot_idx] : 6.0f;

    const uint reg_id = min(w.region_id, MAX_REGIONS_V2 - 1u);
    RegionV2 reg = regions[reg_id];

    const uint scratch_idx = act_h.page_idx * ACT_PAGE_CAP + act_h.slot_idx;
    GeomResolveScratch gs = geom_scratch[scratch_idx];
    const uint k_found = min(gs.found_count, MAX_TOPK_RESOLVE);

    float accum_y[D_OUT_V2];
    float accum_proto_y[D_OUT_V2];
    for (uint d = 0u; d < D_OUT_V2; ++d) {
        accum_y[d] = 0.0f;
        accum_proto_y[d] = 0.0f;
    }
    float sum_hist_w = 0.0f;
    float sum_proto_w = 0.0f;
    float sum_cross_w = 0.0f;
    uint  cross_hits = 0u;

    // Preload current context & mod snapshot
    float cur_c[D_CTX_V2];
    float cur_c_norm_sq = 0.0f;
    for (uint d = 0u; d < D_CTX_V2; ++d) {
        float cv = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];
        cur_c[d] = cv;
        cur_c_norm_sq += cv * cv;
    }
    float cur_m[D_MOD_V2];
    for (uint d = 0u; d < D_MOD_V2; ++d) {
        cur_m[d] = act_pages[act_h.page_idx].m_snap[act_h.slot_idx][d];
    }

    const ulong act_time_bits = act_pages[act_h.page_idx].native_time_bits[act_h.slot_idx];
    const float denom = max(2.0f * cfg.spatial_sigma * cfg.spatial_sigma, 1e-4f);

    // Count shared-ancestry hits cooperatively across top-k nodes' hist_refs
    for (uint j = 0u; j < k_found; ++j) {
        uint npg = gs.node_pages[j];
        uint nsl = gs.node_slots[j];
        if (npg >= params.node_page_count || nsl >= NODE_PAGE_CAP) continue;

        float node_aff = max(gs.affinities[j], 0.0f);
        if (lane == 0u) {
            sum_proto_w += node_aff;
            for (uint d = 0u; d < D_OUT_V2; ++d) {
                accum_proto_y[d] += node_aff * node_pages[npg].y_proto[nsl][d];
            }
        }

        uint r_cnt = min(node_pages[npg].ref_count[nsl], NODE_REF_RING);
        uint r_head = node_pages[npg].ref_head[nsl];

        // First pass over hist_refs: count shared ancestry hits across SIMD-group
        uint local_shared_hits = 0u;
        for (uint r = lane; r < r_cnt; r += simd_w) {
            uint ring_pos = (r_head + NODE_REF_RING - 1u - r) % NODE_REF_RING;
            NodeRefSlot ref = node_pages[npg].hist_refs[nsl][ring_pos];
            if (ref.act_logical_id == 0ul || ref.act_logical_id == act_h.logical_id) continue;
            if (ref.traj_logical_id != 0ul && ref.traj_logical_id != w.traj_logical_id) {
                Handle64 h_traj;
                if (sc_idmap_lookup(traj_id_map, params.traj_map_mask, ref.traj_logical_id, h_traj) &&
                    h_traj.page_idx < params.traj_page_count && h_traj.slot_idx < TRAJ_PAGE_CAP) {
                    ulong r_root = traj_pages[h_traj.page_idx].root_act_id[h_traj.slot_idx];
                    ulong r_br   = traj_pages[h_traj.page_idx].branched_from_act_id[h_traj.slot_idx];
                    if ((cur_root_act != 0ul && r_root == cur_root_act) ||
                        (cur_branch_act != 0ul && r_br == cur_branch_act)) {
                        local_shared_hits++;
                    }
                }
            }
        }
        uint total_shared_hits = simd_sum(local_shared_hits);

        // Second pass over hist_refs: compute correlation-aware factor attention
        for (uint r = lane; r < r_cnt; r += simd_w) {
            uint ring_pos = (r_head + NODE_REF_RING - 1u - r) % NODE_REF_RING;
            NodeRefSlot ref = node_pages[npg].hist_refs[nsl][ring_pos];
            if (ref.act_logical_id == 0ul || ref.act_logical_id == act_h.logical_id) continue;
            if (ref.act_page_idx >= params.act_page_count || ref.act_slot_idx >= ACT_PAGE_CAP) continue;
            if (act_pages[ref.act_page_idx].generation[ref.act_slot_idx] != ref.act_generation) continue;

            // Context cosine similarity
            float dot_c = 0.0f;
            float ref_c_nsq = 0.0f;
            for (uint d = 0u; d < D_CTX_V2; ++d) {
                float rc = act_pages[ref.act_page_idx].c_obs[ref.act_slot_idx][d];
                dot_c += cur_c[d] * rc;
                ref_c_nsq += rc * rc;
            }
            float ctx_cos = (cur_c_norm_sq > 1e-6f && ref_c_nsq > 1e-6f)
                                ? (dot_c * rsqrt(cur_c_norm_sq * ref_c_nsq))
                                : 0.0f;

            // Modulation similarity
            float m_diff_sq = 0.0f;
            for (uint d = 0u; d < D_MOD_V2; ++d) {
                float md = cur_m[d] - act_pages[ref.act_page_idx].m_snap[ref.act_slot_idx][d];
                m_diff_sq += md * md;
            }
            float mod_match = exp(-0.5f * m_diff_sq);

            // Geometric affinity between current z_geom and historical z_geom
            float gd2 = 0.0f;
            for (uint d = 0u; d < DIM_TILE; ++d) {
                float gd = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d] -
                           act_pages[ref.act_page_idx].z_geom[ref.act_slot_idx][d];
                gd2 += gd * gd;
            }
            float g_aff = exp(-gd2 / denom);

            float dt = max(f64_diff_to_f32(act_time_bits,
                                           act_pages[ref.act_page_idx].native_time_bits[ref.act_slot_idx]),
                           0.0f);
            float depth = float(act_pages[ref.act_page_idx].causal_depth[ref.act_slot_idx]);
            float sal_ovr = act_pages[ref.act_page_idx].consequence_mag[ref.act_slot_idx];
            float t_decay = sc_temporal_depth_weight(dt, depth, cur_tau, cur_lam, sal_ovr);
            float credit = act_pages[ref.act_page_idx].credit_weight[ref.act_slot_idx];

            bool is_cross_traj = (ref.traj_logical_id != 0ul && ref.traj_logical_id != w.traj_logical_id);
            float w_factor = sc_corr_aware_factor_weight(
                g_aff * node_aff, ctx_cos, mod_match, t_decay, credit,
                is_cross_traj ? total_shared_hits : 0u);

            if (w_factor > 1e-5f) {
                sum_hist_w += w_factor;
                if (is_cross_traj) {
                    sum_cross_w += w_factor;
                    cross_hits++;
                }
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    accum_y[d] += w_factor * act_pages[ref.act_page_idx].y_outcome[ref.act_slot_idx][d];
                }
            }
        }
    }

    // Reduce across the SIMD-group using `simd_sum` (independent of SIMD width!)
    float tot_hist_w  = simd_sum(sum_hist_w);
    float tot_proto_w = simd_sum(sum_proto_w);
    float tot_cross_w = simd_sum(sum_cross_w);
    uint  tot_cross_h = simd_sum(cross_hits);

    float hist_blend = sc_clampf(reg.history_influence * cfg.history_influence_scale, 0.0f, 1.0f);
    if (tot_hist_w < 1e-6f) hist_blend = 0.0f;

    float y_final[D_OUT_V2];
    float y_norm_sq = 0.0f;
    for (uint d = 0u; d < D_OUT_V2; ++d) {
        float hy = simd_sum(accum_y[d]);
        float py = simd_sum(accum_proto_y[d]);
        if (lane == 0u) {
            float y_hist = (tot_hist_w > 1e-6f) ? (hy / tot_hist_w) : 0.0f;
            float y_prot = (tot_proto_w > 1e-6f) ? (py / tot_proto_w) : 0.0f;
            float y_out = (1.0f - hist_blend) * y_prot + hist_blend * y_hist;
            y_final[d] = y_out;
            y_norm_sq += y_out * y_out;
        }
    }
    if (lane == 0u) {
        float inv_yn = (y_norm_sq > 1e-10f) ? rsqrt(y_norm_sq) : 1.0f;
        for (uint d = 0u; d < D_OUT_V2; ++d) {
            float yn = y_final[d] * inv_yn;
            act_pages[act_h.page_idx].y_pred[act_h.slot_idx][d] = yn;
            if (has_traj) {
                traj_pages[traj_h.page_idx].last_y_pred[traj_h.slot_idx][d] = yn;
            }
        }
    }

    if (lane == 0u) {
        float unc = sc_clampf(1.0f - exp(-0.45f * gs.min_dist) + 0.25f * (1.0f / (1.0f + tot_hist_w)),
                              0.02f, 0.99f);
        float p_env = sc_clampf(exp(-0.35f * gs.min_dist), 0.01f, 0.99f);
        float prio = sc_exploration_priority(
            act_pages[act_h.page_idx].consequence_mag[act_h.slot_idx],
            unc,
            reg.mod_local[MOD_SURPRISE],
            reg.mod_local[MOD_SALIENCE],
            reg.mod_local[MOD_HABITUATION]);
        act_pages[act_h.page_idx].uncertainty[act_h.slot_idx] = unc;
        act_pages[act_h.page_idx].prob_env[act_h.slot_idx] = p_env;
        act_pages[act_h.page_idx].priority[act_h.slot_idx] = prio;
        if (has_traj) {
            traj_pages[traj_h.page_idx].uncertainty[traj_h.slot_idx] = unc;
            traj_pages[traj_h.page_idx].prob_env[traj_h.slot_idx] = p_env;
            traj_pages[traj_h.page_idx].priority[traj_h.slot_idx] = prio;
        }
        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        if (tot_cross_h > 0u && tot_cross_w > 1e-4f) {
            atomic_fetch_add_explicit(&rt_state->stat_cross_traj_factors_used,
                                      min(tot_cross_h, cfg.k_deref_trajectories),
                                      memory_order_relaxed);
        }
    }
}

inline void sc_deliver_segment_message(
    constant MetalDispatchParams& params,
    device MetalRuntimeState* rt_state,
    device PhysicalSegmentV2* segments,
    device SegmentMessageV2* seg_messages,
    device WorkItem* work_in,
    thread const WorkItem& w,
    uint msg_idx)
{
    SegmentMessageV2 msg = seg_messages[msg_idx];
    uint dst = min(msg.dst_seg, MAX_SEGMENTS_V2 - 1u);
    for (uint d = 0u; d < D_CARRY_V2; ++d) {
        sc_atomic_add_float(&segments[dst].inbox_accum[d], msg.weight * msg.payload[d]);
    }
    sc_atomic_add_float(&segments[dst].inbox_energy, msg.weight);
    seg_messages[msg_idx].valid = 0u;
    atomic_fetch_add_explicit(&rt_state->stat_seg_msgs_delivered, 1u, memory_order_relaxed);

    if (msg.target_traj_id != 0ul) {
        WorkItem wake;
        wake.op_type = OP_FRONTIER_PROPAGATE;
        wake.dim_group_id = w.dim_group_id;
        wake.segment_id = dst;
        wake.region_id = w.region_id;
        wake._pad0 = 0u;
        wake.traj_logical_id = msg.target_traj_id;
        wake.act_logical_id = msg.src_act_id;
        wake.node_logical_id = 0ul;
        wake.ready_time_bits = params.now_time_bits;
        wake.expire_time_bits = 0ul;
        wake.priority = msg.priority;
        wake.prob_env = w.prob_env;
        wake.is_rare_protected = w.is_rare_protected;
        wake.horizon_step = w.horizon_step;
        wake.flags = 0u;
        wake._pad1 = 0u;
        sc_enqueue_next_work(rt_state, work_in, params.max_frontier_items, wake);
    }
}

// ============================================================================
// KERNEL 4: k_metal_frontier_propagate_and_fork
// ============================================================================
// Handles `OP_FRONTIER_PROPAGATE`, `OP_WEAK_FORK_EVAL`, and `OP_SEGMENT_MSG_DELIVER`:
//   - Advances trajectory `z_head`, `carried_ctx` (with segment inbox), `horizon_depth`.
//   - Variable-depth horizon continuation (Seed B): enqueues next `WorkItem` into
//     `work_in` (next frontier) respecting `max_horizon_budget` & `cadence_scale`.
//   - Evaluates weak speculative forks (promote / decay / expire, Seed D) and
//     emits `MORPHO_SPAWN_EDGE` / fork proposals when competing branches diverge.
//   - Emits & delivers sparse cross-segment `SegmentMessageV2`s.
// ============================================================================
kernel void k_metal_frontier_propagate_and_fork(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device const ActivationPage*  act_pages      [[buffer(4)]],
    device TrajectoryPage*        traj_pages     [[buffer(5)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device const IdMapEntry*      traj_id_map    [[buffer(10)]],
    device const RegionV2*        regions        [[buffer(12)]],
    device PhysicalSegmentV2*     segments       [[buffer(13)]],
    device SegmentMessageV2*      seg_messages   [[buffer(14)]],
    device WorkItem*              work_in        [[buffer(15)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    device const GeomResolveScratch* geom_scratch [[buffer(18)]],
    device MorphoProposal*        morpho_proposals [[buffer(19)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_w                                  [[threads_per_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint b_slot = uint(params.batch_header.op_type) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;

    const WorkItem w = work_out[hdr.item_offset + item_local_idx];
    const ushort op = hdr.op_type;

    // ------------------------------------------------------------------------
    // Mode A: OP_SEGMENT_MSG_DELIVER (sparse async cross-segment message pass)
    // ------------------------------------------------------------------------
    if (op == OP_SEGMENT_MSG_DELIVER) {
        if (lane == 0u) {
            if ((w.flags & 2u) != 0u) {
                if (w.act_logical_id < ulong(params.max_seg_messages)) {
                    uint msg_idx = uint(w.act_logical_id);
                    if (seg_messages[msg_idx].valid != 0u &&
                        f64_diff_to_f32(seg_messages[msg_idx].delivery_time_bits, params.now_time_bits) <= 0.0f) {
                        sc_deliver_segment_message(params, rt_state, segments, seg_messages, work_in, w, msg_idx);
                    }
                }
            } else {
                for (uint idx = 0u; idx < params.max_seg_messages; ++idx) {
                    if (seg_messages[idx].valid != 0u &&
                        seg_messages[idx].dst_seg == w.segment_id &&
                        f64_diff_to_f32(seg_messages[idx].delivery_time_bits, params.now_time_bits) <= 0.0f) {
                        sc_deliver_segment_message(params, rt_state, segments, seg_messages, work_in, w, idx);
                    }
                }
            }
            atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        }
        return;
    }

    Handle64 traj_h;
    if (!sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, traj_h)) return;
    if (traj_h.page_idx >= params.traj_page_count || traj_h.slot_idx >= TRAJ_PAGE_CAP) return;
    if (traj_pages[traj_h.page_idx].generation[traj_h.slot_idx] != traj_h.generation) return;

    // ------------------------------------------------------------------------
    // Mode B: OP_WEAK_FORK_EVAL (Seed D: promote / decay / expire weak forks)
    // ------------------------------------------------------------------------
    if (op == OP_WEAK_FORK_EVAL) {
        if (lane == 0u) {
            uchar st = traj_pages[traj_h.page_idx].status[traj_h.slot_idx];
            if (st == TRAJ_WEAK_SPECULATIVE) {
                float p_env = traj_pages[traj_h.page_idx].prob_env[traj_h.slot_idx];
                float eig   = traj_pages[traj_h.page_idx].expected_info_gain[traj_h.slot_idx];
                float unc   = traj_pages[traj_h.page_idx].uncertainty[traj_h.slot_idx];
                float support = 0.55f * p_env + 0.30f * eig + 0.15f * (1.0f - unc);
                if (support >= cfg.weak_fork_promote_thresh) {
                    traj_pages[traj_h.page_idx].status[traj_h.slot_idx] = TRAJ_ACTIVE;
                    traj_pages[traj_h.page_idx].energy[traj_h.slot_idx] =
                        max(traj_pages[traj_h.page_idx].energy[traj_h.slot_idx], 0.70f);
                    traj_pages[traj_h.page_idx].cadence_scale[traj_h.slot_idx] = 1.0f;
                    atomic_fetch_add_explicit(&rt_state->stat_weak_forks_promoted, 1u, memory_order_relaxed);
                } else {
                    float e_new = traj_pages[traj_h.page_idx].energy[traj_h.slot_idx] * 0.90f;
                    traj_pages[traj_h.page_idx].energy[traj_h.slot_idx] = e_new;
                    if (e_new < cfg.weak_fork_expire_thresh) {
                        traj_pages[traj_h.page_idx].status[traj_h.slot_idx] = TRAJ_EXPIRED;
                        atomic_fetch_add_explicit(&rt_state->stat_weak_forks_expired, 1u, memory_order_relaxed);
                    } else {
                        WorkItem nxt = w;
                        nxt.op_type = OP_WEAK_FORK_EVAL;
                        nxt.ready_time_bits = params.now_time_bits;
                        sc_enqueue_next_work(rt_state, work_in, params.max_frontier_items, nxt);
                    }
                }
            }
            atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Mode C: OP_FRONTIER_PROPAGATE (advance state, horizon, fork, seg-msgs)
    // ------------------------------------------------------------------------
    Handle64 act_h;
    bool has_act = sc_idmap_lookup(act_id_map, params.act_map_mask, w.act_logical_id, act_h) &&
                   (act_h.page_idx < params.act_page_count) &&
                   (act_h.slot_idx < ACT_PAGE_CAP) &&
                   (act_pages[act_h.page_idx].generation[act_h.slot_idx] == act_h.generation);

    const uint seg_id = min(w.segment_id, MAX_SEGMENTS_V2 - 1u);
    const uint reg_id = min(w.region_id, MAX_REGIONS_V2 - 1u);
    PhysicalSegmentV2 seg = segments[seg_id];
    RegionV2 reg = regions[reg_id];

    // Cooperative 16D state & carried-context update
    for (uint d = lane; d < DIM_TILE; d += simd_w) {
        float z_old = traj_pages[traj_h.page_idx].z_head[traj_h.slot_idx][d];
        float z_new = has_act ? act_pages[act_h.page_idx].z_pred_next[act_h.slot_idx][d] : z_old;
        traj_pages[traj_h.page_idx].z_vel[traj_h.slot_idx][d] =
            0.70f * traj_pages[traj_h.page_idx].z_vel[traj_h.slot_idx][d] + 0.30f * (z_new - z_old);
        traj_pages[traj_h.page_idx].z_head[traj_h.slot_idx][d] = z_new;
    }
    for (uint d = lane; d < D_CARRY_V2; d += simd_w) {
        float c_old = traj_pages[traj_h.page_idx].carried_ctx[traj_h.slot_idx][d];
        float c_inb = seg.inbox_accum[d];
        float c_amb = reg.ambient_state[d];
        float c_new = sc_clampf(0.78f * c_old + 0.14f * c_amb + 0.08f * c_inb, -4.0f, 4.0f);
        traj_pages[traj_h.page_idx].carried_ctx[traj_h.slot_idx][d] = c_new;
    }
    simdgroup_barrier(mem_flags::mem_device);

    if (lane == 0u) {
        traj_pages[traj_h.page_idx].last_active_time_bits[traj_h.slot_idx] = params.now_time_bits;
        traj_pages[traj_h.page_idx].horizon_depth[traj_h.slot_idx] += 1u;

        // Variable-depth horizon continuation (Seed B)
        uint h_depth = traj_pages[traj_h.page_idx].horizon_depth[traj_h.slot_idx];
        uint h_budget = min(traj_pages[traj_h.page_idx].max_horizon_budget[traj_h.slot_idx],
                            params.max_horizon_cap);
        float t_energy = traj_pages[traj_h.page_idx].energy[traj_h.slot_idx];
        float t_unc    = traj_pages[traj_h.page_idx].uncertainty[traj_h.slot_idx];

        if (h_depth < h_budget && t_energy > cfg.weak_fork_expire_thresh && t_unc > 0.15f) {
            WorkItem next_step = w;
            next_step.op_type = OP_GEOM_PREDICT_RESOLVE;
            next_step.horizon_step = uchar(min(uint(w.horizon_step) + 1u, 255u));
            next_step.ready_time_bits = params.now_time_bits;
            sc_enqueue_next_work(rt_state, work_in, params.max_frontier_items, next_step);
        }

        // Bimodal competing-node check -> emit weak speculative fork / edge proposal (Seed D)
        if (has_act) {
            uint scratch_idx = act_h.page_idx * ACT_PAGE_CAP + act_h.slot_idx;
            GeomResolveScratch gs = geom_scratch[scratch_idx];
            if (gs.found_count >= 2u && gs.affinities[0] > 1e-4f &&
                (gs.affinities[1] / gs.affinities[0]) > 0.55f &&
                traj_pages[traj_h.page_idx].fork_children_count[traj_h.slot_idx] < params.max_weak_forks_per_traj) {
                MorphoProposal fprop;
                fprop.kind = MORPHO_SPAWN_EDGE;
                fprop.has_ctx = 1u;
                fprop.dim_group_id = w.dim_group_id;
                fprop.segment_id = seg_id;
                fprop.region_id = reg_id;
                fprop._pad0 = 0u;
                fprop.primary_node_id = gs.node_ids[0];
                fprop.secondary_node_id = gs.node_ids[1];
                fprop.trigger_act_id = act_h.logical_id;
                fprop.score = gs.affinities[1] / gs.affinities[0];
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    fprop.z_target[d] = traj_pages[traj_h.page_idx].z_head[traj_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_OBS_V2; ++d) {
                    fprop.x_proto[d] = act_pages[act_h.page_idx].x_obs[act_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_CTX_V2; ++d) {
                    fprop.c_proto[d] = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    fprop.y_target[d] = traj_pages[traj_h.page_idx].last_y_pred[traj_h.slot_idx][d];
                }
                fprop.consequence_mag = t_unc;
                sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, fprop);
                atomic_fetch_add_explicit(&rt_state->stat_weak_forks_spawned, 1u, memory_order_relaxed);
            }
        }

        // Sparse cross-segment message emission
        if (seg.neighbor_seg_count > 0u && w.priority > 0.35f) {
            uint dst_seg = min(seg.neighbor_segs[w.horizon_step % seg.neighbor_seg_count],
                               MAX_SEGMENTS_V2 - 1u);
            uint m_idx = atomic_fetch_add_explicit(&rt_state->msg_write_idx, 1u, memory_order_relaxed);
            if (m_idx < params.max_seg_messages) {
                SegmentMessageV2 msg;
                msg.valid = 1u;
                msg._pad0[0] = 0u; msg._pad0[1] = 0u; msg._pad0[2] = 0u;
                msg.src_seg = seg_id;
                msg.dst_seg = dst_seg;
                msg._pad1 = 0u;
                msg.src_act_id = w.act_logical_id;
                msg.target_traj_id = w.traj_logical_id;
                msg.delivery_time_bits = params.now_time_bits;
                msg.weight = sc_clampf(w.priority * 0.5f, 0.05f, 0.8f);
                msg.priority = w.priority;
                msg.phase_re = reg.phase_re;
                msg.phase_im = reg.phase_im;
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    msg.z_hint[d] = traj_pages[traj_h.page_idx].z_head[traj_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_CARRY_V2; ++d) {
                    msg.payload[d] = traj_pages[traj_h.page_idx].carried_ctx[traj_h.slot_idx][d];
                }
                seg_messages[m_idx] = msg;
                atomic_fetch_add_explicit(&rt_state->stat_seg_msgs_sent, 1u, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&rt_state->stat_seg_msgs_dropped, 1u, memory_order_relaxed);
            }
        }

        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// KERNEL 5: k_metal_retro_causal_traverse
// ============================================================================
// Bounded backward causal traversal over `parent_act_id` & directed edges
// (A->B strictly distinct from B->A).
//   - Strictly honors `FREEZE_RETRO_CREDIT` and `FREEZE_EDGES`.
//   - NEVER modifies `y_outcome` (especially when `OBSERVED`) or `orig_node_logical_id`.
//   - Revises `credit_weight` + sets `ACT_FLAG_REVISED` and spawns alternative
//     runnable weak-fork `WorkItem` when prediction residual exceeds threshold.
// ============================================================================
kernel void k_metal_retro_causal_traverse(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device ActivationPage*        act_pages      [[buffer(4)]],
    device EdgePage*              edge_pages     [[buffer(6)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device const RegionV2*        regions        [[buffer(12)]],
    device WorkItem*              work_in        [[buffer(15)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_w                                  [[threads_per_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint b_slot = uint(params.batch_header.op_type) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;

    const WorkItem w = work_out[hdr.item_offset + item_local_idx];
    const uint reg_id = min(w.region_id, MAX_REGIONS_V2 - 1u);
    const uint eff_freeze = regions[reg_id].freeze_mask | cfg.global_freeze_mask;
    if ((eff_freeze & FREEZE_RETRO_CREDIT) != 0u) return;

    Handle64 trig_h;
    if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.act_logical_id, trig_h)) return;
    if (trig_h.page_idx >= params.act_page_count || trig_h.slot_idx >= ACT_PAGE_CAP) return;
    if (act_pages[trig_h.page_idx].generation[trig_h.slot_idx] != trig_h.generation) return;

    // Cooperative RMSE calculation over D_OUT_V2 (SIMD-width independent)
    float local_sq = 0.0f;
    for (uint d = lane; d < D_OUT_V2; d += simd_w) {
        float diff = act_pages[trig_h.page_idx].y_outcome[trig_h.slot_idx][d] -
                     act_pages[trig_h.page_idx].y_pred[trig_h.slot_idx][d];
        local_sq += diff * diff;
    }
    float err_norm = sqrt(simd_sum(local_sq) / float(D_OUT_V2));
    if (err_norm < cfg.retro_error_thresh) {
        if (lane == 0u) {
            atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        }
        return;
    }

    if (lane == 0u) {
        ulong cur_act_id = trig_h.logical_id;
        ulong cur_node_id = act_pages[trig_h.page_idx].orig_node_logical_id[trig_h.slot_idx];
        uint  max_depth = min(cfg.retro_max_depth, 8u);
        ulong best_alt_act_id = 0ul;
        float max_abs_delta = 0.0f;

        for (uint step = 0u; step < max_depth; ++step) {
            Handle64 cur_h;
            if (!sc_idmap_lookup(act_id_map, params.act_map_mask, cur_act_id, cur_h)) break;
            if (cur_h.page_idx >= params.act_page_count || cur_h.slot_idx >= ACT_PAGE_CAP) break;
            if (act_pages[cur_h.page_idx].generation[cur_h.slot_idx] != cur_h.generation) break;

            ulong parent_id = act_pages[cur_h.page_idx].parent_act_id[cur_h.slot_idx];
            if (parent_id == 0ul) break;

            Handle64 par_h;
            if (!sc_idmap_lookup(act_id_map, params.act_map_mask, parent_id, par_h)) break;
            if (par_h.page_idx >= params.act_page_count || par_h.slot_idx >= ACT_PAGE_CAP) break;
            if (act_pages[par_h.page_idx].generation[par_h.slot_idx] != par_h.generation) break;

            // Update credit_weight ONLY; NEVER modify y_outcome or orig_node_logical_id!
            float decay = exp(-0.45f * float(step + 1u));
            float delta_c = -0.22f * sc_clampf(err_norm, 0.0f, 2.0f) * decay;
            float prev_c = act_pages[par_h.page_idx].credit_weight[par_h.slot_idx];
            act_pages[par_h.page_idx].credit_weight[par_h.slot_idx] =
                sc_clampf(prev_c + delta_c, 0.05f, 2.0f);
            act_pages[par_h.page_idx].flags[par_h.slot_idx] |= ACT_FLAG_REVISED;
            atomic_fetch_add_explicit(&rt_state->stat_retro_revisions, 1u, memory_order_relaxed);

            if (abs(delta_c) > max_abs_delta) {
                max_abs_delta = abs(delta_c);
                best_alt_act_id = parent_id;
            }

            // Strictly directed edge update: par_node -> cur_node (NEVER cur_node -> par_node!)
            ulong par_node_id = act_pages[par_h.page_idx].orig_node_logical_id[par_h.slot_idx];
            if ((eff_freeze & FREEZE_EDGES) == 0u &&
                par_node_id != 0ul && cur_node_id != 0ul && par_node_id != cur_node_id) {
                float edge_w_factor = sc_clampf(1.0f + delta_c * 0.5f, 0.50f, 0.98f);
                for (uint ep = 0u; ep < params.edge_page_count; ++ep) {
                    uint ecnt = min(edge_pages[ep].active_count, EDGE_PAGE_CAP);
                    for (uint es = 0u; es < ecnt; ++es) {
                        if (edge_pages[ep].active[es] != 0u &&
                            edge_pages[ep].src_node_id[es] == par_node_id &&
                            edge_pages[ep].dst_node_id[es] == cur_node_id) {
                            sc_atomic_mul_clamp_float(&edge_pages[ep].weight[es], edge_w_factor, 0.05f, 2.0f);
                            sc_atomic_add_clamp_float(&edge_pages[ep].eligibility[es], delta_c * 0.5f, 0.0f, 1.0f);
                        }
                    }
                }
            }

            cur_act_id = parent_id;
            cur_node_id = par_node_id;
        }

        // Spawn runnable alternative weak-fork continuation at highest-leverage ancestor
        if (best_alt_act_id != 0ul && err_norm > cfg.retro_error_thresh * 1.15f) {
            WorkItem alt;
            alt.op_type = OP_FRONTIER_PROPAGATE;
            alt.dim_group_id = w.dim_group_id;
            alt.segment_id = w.segment_id;
            alt.region_id = w.region_id;
            alt._pad0 = 0u;
            alt.traj_logical_id = w.traj_logical_id;
            alt.act_logical_id = best_alt_act_id;
            alt.node_logical_id = 0ul;
            alt.ready_time_bits = params.now_time_bits;
            alt.expire_time_bits = 0ul;
            alt.priority = sc_clampf(w.priority + 0.15f, 0.05f, 1.0f);
            alt.prob_env = w.prob_env * 0.7f;
            alt.is_rare_protected = w.is_rare_protected;
            alt.horizon_step = 0u;
            alt.flags = 1u; // Retrospective alternative marker
            alt._pad1 = 0u;
            sc_enqueue_next_work(rt_state, work_in, params.max_frontier_items, alt);
            atomic_fetch_add_explicit(&rt_state->stat_retro_branches_spawned, 1u, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// KERNEL 6: k_metal_plasticity_geom_and_propose
// ============================================================================
// Handles `OP_PLASTICITY_GEOM_UPD` and `OP_QUIET_CONSOLIDATE`:
//   - Resolves present node (following MERGED_TOMBSTONE remaps).
//   - Honors `FREEZE_WEIGHTS`, `FREEZE_GEOMETRY`, `FREEZE_CONSOLIDATION`,
//     `FREEZE_MORPHO_TOPO`, `FREEZE_DIM_EXPANSION`.
//   - Dual reduction mode:
//       * `cfg.deterministic_reduction != 0`: writes `NodeDeltaRecord`s for
//         canonical slot-ordered host/commit reduction.
//       * `cfg.deterministic_reduction == 0`: fast device-resident
//         `sc_atomic_add_float` (`atomic_float` on Metal 3.0 / CAS fallback).
//   - Emits `MORPHO_SPLIT_BIMODAL`, `MORPHO_PIN_EXCEPTION`, `MORPHO_EXPAND_DIM`.
// ============================================================================
kernel void k_metal_plasticity_geom_and_propose(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device NodePage*              node_pages     [[buffer(3)]],
    device const ActivationPage*  act_pages      [[buffer(4)]],
    device DimGroupPage*          dim_group_pages [[buffer(7)]],
    device const IdMapEntry*      node_id_map    [[buffer(8)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device const RegionV2*        regions        [[buffer(12)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    device MorphoProposal*        morpho_proposals [[buffer(19)]],
    device NodeDeltaRecord*       node_deltas    [[buffer(20)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_w                                  [[threads_per_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint b_slot = uint(params.batch_header.op_type) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;

    const WorkItem w = work_out[hdr.item_offset + item_local_idx];
    const bool is_quiet = (hdr.op_type == OP_QUIET_CONSOLIDATE);
    const uint reg_id = min(w.region_id, MAX_REGIONS_V2 - 1u);
    RegionV2 reg = regions[reg_id];
    const uint eff_freeze = reg.freeze_mask | cfg.global_freeze_mask;

    if (is_quiet && (eff_freeze & FREEZE_CONSOLIDATION) != 0u) return;

    Handle64 act_h, node_h;
    if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.act_logical_id, act_h)) return;
    if (act_h.page_idx >= params.act_page_count || act_h.slot_idx >= ACT_PAGE_CAP) return;
    if (act_pages[act_h.page_idx].generation[act_h.slot_idx] != act_h.generation) return;

    // Evidence-bound safeguard: strictly require grounded page, OBSERVED provenance, and HAS_OUT!
    uchar is_img = act_pages[act_h.page_idx].is_imagined_page;
    uchar prov = act_pages[act_h.page_idx].provenance[act_h.slot_idx];
    uchar aflags = act_pages[act_h.page_idx].flags[act_h.slot_idx];
    if (is_img != 0u || prov != PROV_OBSERVED || (aflags & ACT_FLAG_HAS_OUT) == 0u) {
        if (lane == 0u) {
            atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        }
        return;
    }

    ulong target_nid = (w.node_logical_id != 0ul)
                           ? w.node_logical_id
                           : act_pages[act_h.page_idx].orig_node_logical_id[act_h.slot_idx];
    if (!sc_resolve_node_handle(node_pages, params.node_page_count,
                                node_id_map, params.node_map_mask, target_nid, node_h)) {
        return;
    }

    const uint npg = node_h.page_idx;
    const uint nsl = node_h.slot_idx;

    float maturity = node_pages[npg].maturity[nsl];
    float base_lr = is_quiet ? cfg.quiet_consol_lr : (0.045f * reg.lr_scale);
    float lr_eff = base_lr / (1.0f + 0.25f * maturity);
    lr_eff *= (0.65f + 0.35f * reg.mod_local[MOD_SURPRISE] * cfg.global_mod_override);

    float local_err_sq = 0.0f;
    for (uint d = lane; d < D_OUT_V2; d += simd_w) {
        float e = act_pages[act_h.page_idx].y_outcome[act_h.slot_idx][d] -
                  act_pages[act_h.page_idx].y_pred[act_h.slot_idx][d];
        local_err_sq += e * e;
    }
    float err_norm = sqrt(simd_sum(local_err_sq) / float(D_OUT_V2));

    if (cfg.deterministic_reduction != 0u) {
        // Deterministic mode: emit NodeDeltaRecord (written cooperatively by lane 0,
        // safe because D_OUT_V2 == DIM_TILE == 16 is compact in registers).
        if (lane == 0u) {
            uint d_idx = atomic_fetch_add_explicit(&rt_state->delta_write_idx, 1u, memory_order_relaxed);
            if (d_idx < params.max_node_deltas) {
                NodeDeltaRecord rec;
                rec.node_logical_id = node_h.logical_id;
                rec.act_logical_id = act_h.logical_id;
                rec.lr_eff = lr_eff;
                rec.err_norm = err_norm;
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    rec.d_embed[d] = ((eff_freeze & FREEZE_GEOMETRY) == 0u)
                                         ? (lr_eff * (act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d] -
                                                      node_pages[npg].embed[nsl][d]))
                                         : 0.0f;
                }
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    rec.d_y_proto[d] = ((eff_freeze & FREEZE_WEIGHTS) == 0u)
                                           ? (lr_eff * (act_pages[act_h.page_idx].y_outcome[act_h.slot_idx][d] -
                                                        node_pages[npg].y_proto[nsl][d]))
                                           : 0.0f;
                }
                rec.d_fatigue = 0.02f;
                rec.d_meta_tag = 0.01f * sc_clampf(err_norm, 0.0f, 1.0f);
                node_deltas[d_idx] = rec;
            }
        }
    } else {
        // Fast device-resident atomic mode (`atomic_float` on Metal 3.0 / CAS helper)
        if ((eff_freeze & FREEZE_GEOMETRY) == 0u) {
            for (uint d = lane; d < DIM_TILE; d += simd_w) {
                float dz = lr_eff * (act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d] -
                                     node_pages[npg].embed[nsl][d]);
                sc_atomic_add_float(&node_pages[npg].embed[nsl][d], dz);
                if (w.dim_group_id > 0u) {
                    for (uint g = 0u; g < params.dim_group_page_count; ++g) {
                        if (dim_group_pages[g].node_page_idx == npg &&
                            dim_group_pages[g].group_id == uint(w.dim_group_id)) {
                            sc_atomic_add_float(&dim_group_pages[g].velocity[nsl][d], 0.25f * dz);
                            break;
                        }
                    }
                }
            }
        }
        if ((eff_freeze & FREEZE_WEIGHTS) == 0u) {
            for (uint d = lane; d < D_OUT_V2; d += simd_w) {
                float dy = lr_eff * (act_pages[act_h.page_idx].y_outcome[act_h.slot_idx][d] -
                                     node_pages[npg].y_proto[nsl][d]);
                sc_atomic_add_float(&node_pages[npg].y_proto[nsl][d], dy);
            }
        }
    }

    // Morphogenesis proposal triggers (honoring FREEZE_MORPHO_TOPO & FREEZE_DIM_EXPANSION)
    if (lane == 0u) {
        if ((eff_freeze & FREEZE_MORPHO_TOPO) == 0u) {
            float res_cons = node_pages[npg].residual_consistency[nsl];
            float cmag = act_pages[act_h.page_idx].consequence_mag[act_h.slot_idx];
            ulong hits = node_pages[npg].hit_count[nsl];

            // Bimodal split proposal
            if (err_norm > 0.42f && res_cons > 0.60f && hits >= 6ul) {
                MorphoProposal sp;
                sp.kind = MORPHO_SPLIT_BIMODAL;
                sp.has_ctx = node_pages[npg].has_ctx[nsl];
                sp.dim_group_id = w.dim_group_id;
                sp.segment_id = w.segment_id;
                sp.region_id = reg_id;
                sp._pad0 = 0u;
                sp.primary_node_id = node_h.logical_id;
                sp.secondary_node_id = 0ul;
                sp.trigger_act_id = act_h.logical_id;
                sp.score = err_norm * res_cons;
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    sp.z_target[d] = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_OBS_V2; ++d) {
                    sp.x_proto[d] = act_pages[act_h.page_idx].x_obs[act_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_CTX_V2; ++d) {
                    sp.c_proto[d] = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    sp.y_target[d] = act_pages[act_h.page_idx].y_outcome[act_h.slot_idx][d];
                }
                sp.consequence_mag = cmag;
                sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, sp);
            }

            // Rare high-salience exception pinning proposal
            if (cmag > 1.25f && hits <= 4ul &&
                node_pages[npg].status[nsl] != NODE_PROTECTED_EXCEPTION) {
                MorphoProposal ep;
                ep.kind = MORPHO_PIN_EXCEPTION;
                ep.has_ctx = 1u;
                ep.dim_group_id = w.dim_group_id;
                ep.segment_id = w.segment_id;
                ep.region_id = reg_id;
                ep._pad0 = 0u;
                ep.primary_node_id = node_h.logical_id;
                ep.secondary_node_id = 0ul;
                ep.trigger_act_id = act_h.logical_id;
                ep.score = cmag;
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    ep.z_target[d] = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_OBS_V2; ++d) {
                    ep.x_proto[d] = act_pages[act_h.page_idx].x_obs[act_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_CTX_V2; ++d) {
                    ep.c_proto[d] = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];
                }
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    ep.y_target[d] = act_pages[act_h.page_idx].y_outcome[act_h.slot_idx][d];
                }
                ep.consequence_mag = cmag;
                sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, ep);
            }
        }

        // Local subspace / DimGroupPage expansion proposal
        if ((eff_freeze & FREEZE_DIM_EXPANSION) == 0u &&
            err_norm > 0.35f && node_pages[npg].local_dim[nsl] < uchar(D_LOCAL_TILE)) {
            MorphoProposal dp;
            dp.kind = MORPHO_EXPAND_DIM;
            dp.has_ctx = 0u;
            dp.dim_group_id = w.dim_group_id;
            dp.segment_id = w.segment_id;
            dp.region_id = reg_id;
            dp._pad0 = 0u;
            dp.primary_node_id = node_h.logical_id;
            dp.secondary_node_id = 0ul;
            dp.trigger_act_id = act_h.logical_id;
            dp.score = err_norm;
            for (uint d = 0u; d < DIM_TILE; ++d) dp.z_target[d] = 0.0f;
            for (uint d = 0u; d < D_OBS_V2; ++d) dp.x_proto[d] = 0.0f;
            for (uint d = 0u; d < D_CTX_V2; ++d) dp.c_proto[d] = 0.0f;
            for (uint d = 0u; d < D_OUT_V2; ++d) dp.y_target[d] = 0.0f;
            dp.consequence_mag = 0.0f;
            sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, dp);
        }

        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
    }
}
