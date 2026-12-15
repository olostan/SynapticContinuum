// ============================================================================
// SynapticContinuum — ContinuumCore v2: Metal Shading Language (MSL) Kernels
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
// Compiled dynamically on Apple Silicon at runtime via `newLibraryWithSource:`
// (zero `xcrun metal` CLI dependency).
//
// Aligned 1:1 with `continuum_canonical_ops.hpp` and PI Review #3 (7725190846):
//   - Disjoint device odd logical ID allocator (1, 3, 5, ...)
//   - Real first-class Activation allocation + act_id_map insert + causal_succ_ids
//   - Learned directed Edge::delta_z transition displacement
//   - Dedicated `k_metal_weak_fork_eval` with exact `sc_canon_eval_weak_fork_decision`,
//     sc_canon_next_ready_time scheduling, and DAG-valid convergence
//   - Visit-specific h_carry/m_snap, relative causal distance, bimodal (y_mode1,
//     y_mode2, p_mode1), SlowManifoldV2 readout, ColdSummaryPage fallback
//   - Evidence-bound PendingPrediction one-shot correlation+window match,
//     ACT_FLAG_GROUNDED immutability, 6D regional modulation + law_logits adaptation,
//     and all 9 FreezeMask bits
//   - Device-resident deterministic `k_metal_commit_deltas` & `k_metal_ingest_sensory_event`
//   - Per-trajectory concurrency deduplication & min_next_ready_time in K1
//
// Canonical Buffer Bindings (shared across all kernels):
//   buffer(0)  : constant MetalDispatchParams& params
//   buffer(1)  : constant ContinuumConfigV2&   cfg
//   buffer(2)  : device MetalRuntimeState*       rt_state
//   buffer(3)  : device NodePage*                node_pages
//   buffer(4)  : device ActivationPage*          act_pages
//   buffer(5)  : device TrajectoryPage*          traj_pages
//   buffer(6)  : device EdgePage*                edge_pages
//   buffer(7)  : device DimGroupPage*            dim_group_pages
//   buffer(8)  : device const IdMapEntry*        node_id_map
//   buffer(9)  : device IdMapEntry*              act_id_map
//   buffer(10) : device IdMapEntry*              traj_id_map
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
//   buffer(22) : device const ColdSummaryPage*   cold_pages
//   buffer(23) : device PendingPrediction*       pending_preds
//   buffer(24) : device const SlowManifoldV2*    slow_manifold
//   buffer(25) : constant MetalSensoryEventPacket& sensory_pkt (ingest only)
//   buffer(26) : device BimodalReadout*          readouts (READOUT_TABLE_CAP)
//   buffer(27) : device IngressResult*           ingress_result (ingest only)
// ============================================================================

#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

// ============================================================================
// 1. CONSTANTS & ENUMS (Mirrored from continuum_arena.hpp / canonical_ops.hpp)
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
constant uint COLD_PAGE_CAP     = 256u;
constant uint NODE_REF_RING     = 32u;
constant uint CAUSAL_SUCC_CAP   = 8u;
constant uint MAX_REGIONS_V2    = 8u;
constant uint NUM_LAWS_V2       = 6u;
constant uint MAX_SEGMENTS_V2   = 32u;
constant uint SLOW_RANK_V2      = 24u;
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

// EdgeKindV2
constant uchar EDGE_DIRECTED_TRANSITION    = 0u;
constant uchar EDGE_CROSS_SEGMENT_SPARSE   = 1u;
constant uchar EDGE_CONSOLIDATED_SHORTCUT  = 2u;
constant uchar EDGE_INHIBITORY_COMPETITION = 3u;
constant uchar EDGE_SPECULATIVE_HYPOTHESIS = 4u;

// All 9 FreezeMask bits (Review 1 §7 + Review 3 P1)
constant uint FREEZE_WEIGHTS       = 1u << 0;
constant uint FREEZE_GEOMETRY      = 1u << 1;
constant uint FREEZE_RETRO_CREDIT  = 1u << 2;
constant uint FREEZE_EDGES         = 1u << 3;
constant uint FREEZE_DIM_EXPANSION = 1u << 4;
constant uint FREEZE_CONSOLIDATION = 1u << 5;
constant uint FREEZE_MORPHO_TOPO   = 1u << 6;
constant uint FREEZE_ORGAN_TRUST   = 1u << 7;
constant uint FREEZE_LAW_SELECTION = 1u << 8;

// Handle & Activation Flags
constant uint  HFLAG_PINNED_EXCEPTION = 1u << 0;
constant uint  HFLAG_OBSERVED_IMMUT   = 1u << 1;
constant uint  HFLAG_COLD_ARCHIVED    = 1u << 2;

constant uchar ACT_FLAG_HAS_IN      = 1u << 0;
constant uchar ACT_FLAG_HAS_CTX     = 1u << 1;
constant uchar ACT_FLAG_HAS_OUT     = 1u << 2;
constant uchar ACT_FLAG_INTERRUPTED = 1u << 3;
constant uchar ACT_FLAG_REACTIVATED = 1u << 4;
constant uchar ACT_FLAG_REVISED     = 1u << 5;
constant uchar ACT_FLAG_PINNED_EXC  = 1u << 6;
constant uchar ACT_FLAG_GROUNDED    = 1u << 7;

// WorkItem Flags
constant ushort WFLAG_RESOLVE_HEAD       = 1u << 0;
constant ushort WFLAG_EXACT_MSG_IDX      = 1u << 1;
constant ushort WFLAG_PENDING_PRED_BOUND = 1u << 2;
constant ushort WFLAG_RETRO_CONTRA       = 1u << 3;
constant ushort WFLAG_CONSEQUENCE_EVENT  = 1u << 4;

// StageMaskV2 (enforced by scheduler dependency gate)
constant uint STAGE_NONE            = 0u;
constant uint STAGE_INGESTED        = 1u << 0;
constant uint STAGE_GEOM_DONE       = 1u << 1;
constant uint STAGE_HIST_DONE       = 1u << 2;
constant uint STAGE_PROP_DONE       = 1u << 3;
constant uint STAGE_GROUNDED        = 1u << 4;
constant uint STAGE_PLASTICITY_DONE = 1u << 5;

// ReadoutStatusV2 & Transaction-Scoped Readout Table
constant uchar READOUT_EMPTY     = 0u;
constant uchar READOUT_PENDING   = 1u;
constant uchar READOUT_READY     = 2u;
constant uint  READOUT_TABLE_CAP = 64u;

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
constant uint MAX_STAGE_PHASES = 4u;
constant uint MAX_BATCH_SLOTS = MAX_STAGE_PHASES * OP_COUNT * MAX_BATCH_DIM_GROUPS; // 288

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
    uint  stage_completed_mask[ACT_PAGE_CAP];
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

struct ColdSummaryPage {
    uint  page_idx;
    uint  count;
    ulong act_logical_id[COLD_PAGE_CAP];
    ulong traj_logical_id[COLD_PAGE_CAP];
    ulong orig_node_logical_id[COLD_PAGE_CAP];
    uint  orig_geom_version[COLD_PAGE_CAP];
    ulong native_time_bits[COLD_PAGE_CAP];
    uchar provenance[COLD_PAGE_CAP];
    float credit_weight[COLD_PAGE_CAP];
    float consequence_mag[COLD_PAGE_CAP];
    float z_geom[COLD_PAGE_CAP][DIM_TILE];
    float m_snap[COLD_PAGE_CAP][D_MOD_V2];
    float y_outcome[COLD_PAGE_CAP][D_OUT_V2];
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

struct PendingPrediction {
    uchar valid;
    uchar consumed;
    uchar is_same_event;
    uchar provenance;
    uchar pred_committed;
    uchar learning_pending;
    uchar pad_pp[2];
    ulong event_correlation_id;
    ulong pred_act_id;
    ulong traj_id;
    ulong target_node_id;
    ulong created_time_bits;
    ulong expected_time_bits;
    ulong accept_window_bits;
    uint  horizon_step;
    float prob_env;
    float uncertainty;
    float z_pred[DIM_TILE];
    float y_pred[D_OUT_V2];
    float c_ctx[D_CTX_V2];
    uint  _pad1;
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

struct SlowManifoldV2 {
    float V[SLOW_RANK_V2][D_OBS_V2];
    float W[SLOW_RANK_V2][D_CTX_V2];
    float U[D_OUT_V2][SLOW_RANK_V2];
    float b[D_OUT_V2];
    float mV[SLOW_RANK_V2][D_OBS_V2];
    float vV[SLOW_RANK_V2][D_OBS_V2];
    float mW[SLOW_RANK_V2][D_CTX_V2];
    float vW[SLOW_RANK_V2][D_CTX_V2];
    float mU[D_OUT_V2][SLOW_RANK_V2];
    float vU[D_OUT_V2][SLOW_RANK_V2];
    float mb[D_OUT_V2];
    float vb[D_OUT_V2];
    ulong step_count;
    float maturity;
    uint  _pad0;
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
    ulong  dep_act_id;
    uint   dep_stage_required;
    uint   expected_traj_gen;
    uint   stage_phase;
    uint   _pad_phase;
    ulong  event_correlation_id;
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
    uint   stage_phase;
    uint   item_offset;
    uint   item_count;
    uint   rare_lane_count;
    uint   _pad0;
    ulong  batch_native_time_bits;
};

struct IngressResult {
    ulong act_logical_id;
    ulong traj_logical_id;
    ulong node_logical_id;
    ulong bound_pred_act_id;
    uchar accepted;
    uchar created_traj;
    uchar pending_pred_registered;
    uchar pad;
    uint  _pad_tail;
};

struct BimodalReadout {
    ulong event_correlation_id;
    ulong act_logical_id;
    ulong traj_logical_id;
    uint  completed_stage;
    uchar status;
    uchar has_horizon2;
    uchar grounding_accepted;
    uchar pad_r;
    float y_mode1[D_OUT_V2];
    float y_mode2[D_OUT_V2];
    float y_horizon2[D_OUT_V2];
    float p_mode1;
    float prob_env;
    float confidence;
    float uncertainty;
    float priority;
    uint  _pad_tail;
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

struct MetalSensoryEventPacket {
    ulong event_time_bits;
    ulong event_correlation_id;
    ulong target_traj_id;
    ulong act_logical_id;
    ulong target_node_id;
    uint  segment_id;
    uint  region_id;
    uchar has_input;
    uchar has_consequence;
    uchar has_ctx;
    uchar register_pending_pred;
    float consequence_mag;
    float accept_window;
    float x_obs[D_OBS_V2];
    float c_obs[D_CTX_V2];
    float y_obs[D_OUT_V2];
    float z_geom[DIM_TILE];
    uint  _pad0;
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
    uint  cold_page_count;
    uint  node_map_mask;
    uint  act_map_mask;
    uint  traj_map_mask;
    uint  edge_map_mask;
    uint  max_frontier_items;
    uint  max_seg_messages;
    uint  max_morpho_proposals;
    uint  max_node_deltas;
    uint  max_pending_preds;
    uint  max_act_pages;
    uint  max_traj_pages;
    uint  max_weak_forks_per_traj;
    uint  max_horizon_cap;
    uint  rare_quota_per_batch;
    uint  simds_per_tg_dispatch;
    uint  max_batches_per_wave;
    uint  geom_version;
    uint  law_version;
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
    float y_mode1[D_OUT_V2];
    float y_mode2[D_OUT_V2];
    float p_mode1;
    uint  _pad0;
};

struct MetalRuntimeState {
    atomic_uint next_frontier_count;
    atomic_uint morpho_write_idx;
    atomic_uint delta_write_idx;
    atomic_uint msg_write_idx;
    uint        ready_work_total;
    uint        deferred_work_count;
    uint        active_batch_count;
    uint        has_next_ready_time;

    // Disjoint device odd logical ID allocator (1, 3, 5, ...) & device page cursors
    atomic_uint next_device_logical_id_lo;
    atomic_uint next_device_logical_id_hi;
    atomic_uint act_page_count;
    atomic_uint traj_page_count;
    atomic_uint act_alloc_cursor;
    atomic_uint traj_alloc_cursor;
    uint        min_next_ready_time_lo;
    uint        min_next_ready_time_hi;
    atomic_uint min_enqueued_dt_us;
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
    atomic_uint stat_pending_preds_expired;
    atomic_uint stat_pending_preds_bound;
    atomic_uint stat_cold_summary_hits;
    atomic_uint stat_convergence_events;
};

// ============================================================================
// 3. PORTABLE DEVICE HELPERS (IEEE-754 f64, Atomics, Concurrent IdMap, Alloc)
// ============================================================================
inline float sc_clampf(float v, float lo, float hi) {
    return clamp(v, lo, hi);
}

inline float sc_sigmoid(float x) {
    float cx = sc_clampf(x, -12.0f, 12.0f);
    return 1.0f / (1.0f + exp(-cx));
}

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

inline ulong f32_to_f64_bits(float v) {
    if (v == 0.0f) return 0ul;
    uint ub = as_type<uint>(v);
    uint sign = (ub >> 31) & 1u;
    int exp32 = int((ub >> 23) & 0xFFu);
    uint frac32 = ub & 0x7FFFFFu;
    if (exp32 == 0) return 0ul;
    if (exp32 == 0xFF) {
        return (ulong(sign) << 63) | (0x7FFul << 52) | (ulong(frac32) << 29);
    }
    int exp64 = exp32 - 127 + 1023;
    return (ulong(sign) << 63) | (ulong(exp64) << 52) | (ulong(frac32) << 29);
}

// High-precision relative difference (a - b) from raw IEEE-754 fp64 bits.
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
    uint lz = clz(diff_m);
    int shift = int(lz) - 11;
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

// Exact 53-bit IEEE-754 addition (non-negative fp64 base + non-negative f32 delta)
inline ulong f64_add_f32_to_bits(ulong a_bits, float b_val) {
    if (b_val <= 0.0f) return a_bits;
    ulong b_bits = f32_to_f64_bits(b_val);
    if (a_bits == 0ul) return b_bits;
    if (((a_bits >> 63) & 1ul) != 0ul) {
        return f32_to_f64_bits(f64_bits_to_f32(a_bits) + b_val);
    }
    ulong hi = max(a_bits, b_bits);
    ulong lo = min(a_bits, b_bits);
    int e_hi = int((hi >> 52) & 0x7FFul);
    int e_lo = int((lo >> 52) & 0x7FFul);
    if (e_lo == 0) return hi;
    int de = e_hi - e_lo;
    if (de > 54) return hi;
    ulong m_hi = (1ul << 52) | (hi & 0x000FFFFFFFFFFFFFul);
    ulong m_lo = ((1ul << 52) | (lo & 0x000FFFFFFFFFFFFFul)) >> de;
    ulong sum_m = m_hi + m_lo;
    if (sum_m >= (1ul << 53)) {
        sum_m >>= 1;
        e_hi += 1;
    }
    if (e_hi >= 0x7FF) return 0x7FF0000000000000ul;
    return (ulong(e_hi) << 52) | (sum_m & 0x000FFFFFFFFFFFFFul);
}

// Portable device memory fence (avoids divergent threadgroup_barrier deadlocks)
inline void sc_device_mem_fence() {
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed);
#endif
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

inline void sc_atomic_ema_clamp_float(device float* addr, float decay, float add_val, float lo, float hi) {
    device atomic_uint* uptr = reinterpret_cast<device atomic_uint*>(addr);
    uint expected = atomic_load_explicit(uptr, memory_order_relaxed);
    for (;;) {
        float cur = as_type<float>(expected);
        float nxt = sc_clampf(decay * cur + add_val, lo, hi);
        uint desired = as_type<uint>(nxt);
        if (desired == expected) break;
        if (atomic_compare_exchange_weak_explicit(
                uptr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline void sc_atomic_or_u8(device uchar* base_arr, uint slot, uchar bit_mask) {
    device atomic_uint* word_ptr = reinterpret_cast<device atomic_uint*>(base_arr + (slot & ~3u));
    uint shift = (slot & 3u) * 8u;
    atomic_fetch_or_explicit(word_ptr, uint(bit_mask) << shift, memory_order_relaxed);
}

inline void sc_atomic_set_u8(device uchar* base_arr, uint slot, uchar new_val) {
    device atomic_uint* word_ptr = reinterpret_cast<device atomic_uint*>(base_arr + (slot & ~3u));
    uint shift = (slot & 3u) * 8u;
    uint byte_mask = 0xFFu << shift;
    uint expected = atomic_load_explicit(word_ptr, memory_order_relaxed);
    for (;;) {
        uint desired = (expected & ~byte_mask) | (uint(new_val) << shift);
        if (atomic_compare_exchange_weak_explicit(
                word_ptr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline bool sc_atomic_claim_u8_two(
    device uchar* base_arr,
    uint slot,
    uchar expect_a,
    uchar expect_b,
    uchar new_val)
{
    device atomic_uint* word_ptr = reinterpret_cast<device atomic_uint*>(base_arr + (slot & ~3u));
    uint shift = (slot & 3u) * 8u;
    uint byte_mask = 0xFFu << shift;
    uint expected = atomic_load_explicit(word_ptr, memory_order_relaxed);
    for (;;) {
        uchar cur = uchar((expected >> shift) & 0xFFu);
        if (cur != expect_a && cur != expect_b) return false;
        uint desired = (expected & ~byte_mask) | (uint(new_val) << shift);
        if (atomic_compare_exchange_weak_explicit(
                word_ptr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            return true;
        }
    }
}

// One-shot atomic claim on PendingPrediction: requires valid!=0 && consumed==0, sets consumed=1
inline bool sc_atomic_consume_pending_pred(device PendingPrediction* pp_ptr, bool clear_valid) {
    device atomic_uint* word0 = reinterpret_cast<device atomic_uint*>(pp_ptr);
    uint expected = atomic_load_explicit(word0, memory_order_relaxed);
    for (;;) {
        uchar v = uchar(expected & 0xFFu);
        uchar c = uchar((expected >> 8) & 0xFFu);
        if (v == 0u || c != 0u) return false;
        uint desired = (expected & 0xFFFF0000u) | (1u << 8) | (clear_valid ? 0u : 1u);
        if (atomic_compare_exchange_weak_explicit(
                word0, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            return true;
        }
    }
}

// One-shot atomic handoff for learning_pending (byte 5 of PendingPrediction -> word1 shift 8)
inline bool sc_atomic_claim_learning_pending(device PendingPrediction* pp_ptr) {
    device atomic_uint* word1 = reinterpret_cast<device atomic_uint*>(pp_ptr) + 1;
    uint expected = atomic_load_explicit(word1, memory_order_relaxed);
    for (;;) {
        uchar lp = uchar((expected >> 8) & 0xFFu);
        if (lp == 0u) return false;
        uint desired = expected & ~0x0000FF00u;
        if (atomic_compare_exchange_weak_explicit(
                word1, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            return true;
        }
    }
}

inline uint sc_select_readout_slot(device const BimodalReadout* readouts, ulong corr_id) {
    uint empty_slot = INVALID_U32;
    for (uint i = 0u; i < READOUT_TABLE_CAP; ++i) {
        if (readouts[i].status != READOUT_EMPTY && readouts[i].event_correlation_id == corr_id) {
            return i;
        }
        if (empty_slot == INVALID_U32 && readouts[i].status == READOUT_EMPTY) {
            empty_slot = i;
        }
    }
    if (empty_slot != INVALID_U32) return empty_slot;
    return uint(corr_id % ulong(READOUT_TABLE_CAP));
}

// Disjoint Device Logical ID Allocator: strictly odd IDs (1, 3, 5, ...)
inline ulong sc_alloc_device_logical_id(device MetalRuntimeState* rt_state) {
    uint prev_lo = atomic_fetch_add_explicit(&rt_state->next_device_logical_id_lo, 2u, memory_order_relaxed);
    uint hi = atomic_load_explicit(&rt_state->next_device_logical_id_hi, memory_order_relaxed);
    if (prev_lo >= 0xFFFFFFFEu) {
        hi = atomic_fetch_add_explicit(&rt_state->next_device_logical_id_hi, 1u, memory_order_relaxed) + 1u;
    }
    return (ulong(hi) << 32) | ulong(prev_lo | 1u);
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
    uint max_probes = min(mask + 1u, 128u);
    for (uint probe = 0u; probe < max_probes; ++probe) {
        IdMapEntry e = entries[idx];
        if (e.logical_id == 0ul) return false;
        if (e.logical_id == logical_id) {
            if (e.page_idx == INVALID_U32 || e.slot_idx == INVALID_U32) return false;
            out_h.logical_id = e.logical_id;
            out_h.page_idx = e.page_idx;
            out_h.slot_idx = e.slot_idx;
            out_h.generation = e.generation;
            out_h.flags = e.flags & 0x7FFFFFFFu;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

// Lock-free 32-bit-atomic concurrent insert using flags bit 31 as transient slot lock
inline bool sc_idmap_insert_concurrent(
    device IdMapEntry* entries,
    uint mask,
    thread const Handle64& h)
{
    if (h.logical_id == 0ul || mask == 0u) return false;
    uint idx = sc_hash64(h.logical_id) & mask;
    uint max_probes = min(mask + 1u, 128u);
    for (uint probe = 0u; probe < max_probes; ++probe) {
        device atomic_uint* words = reinterpret_cast<device atomic_uint*>(&entries[idx]);
        uint prev_flags = atomic_fetch_or_explicit(&words[5], 0x80000000u, memory_order_relaxed);
        if ((prev_flags & 0x80000000u) != 0u) {
            idx = (idx + 1u) & mask;
            continue;
        }
        ulong cur_id = (ulong(atomic_load_explicit(&words[1], memory_order_relaxed)) << 32) |
                       ulong(atomic_load_explicit(&words[0], memory_order_relaxed));
        if (cur_id == 0ul || cur_id == U64_TOMBSTONE || cur_id == h.logical_id) {
            atomic_store_explicit(&words[2], h.page_idx, memory_order_relaxed);
            atomic_store_explicit(&words[3], h.slot_idx, memory_order_relaxed);
            atomic_store_explicit(&words[4], h.generation, memory_order_relaxed);
            atomic_store_explicit(&words[0], uint(h.logical_id & 0xFFFFFFFFul), memory_order_relaxed);
            atomic_store_explicit(&words[1], uint(h.logical_id >> 32), memory_order_relaxed);
            sc_device_mem_fence();
            atomic_store_explicit(&words[5], h.flags & 0x7FFFFFFFu, memory_order_relaxed);
            return true;
        }
        atomic_fetch_and_explicit(&words[5], 0x7FFFFFFFu, memory_order_relaxed);
        idx = (idx + 1u) & mask;
    }
    return false;
}

inline void sc_idmap_erase_concurrent(
    device IdMapEntry* entries,
    uint mask,
    ulong logical_id)
{
    if (logical_id == 0ul || mask == 0u) return;
    uint idx = sc_hash64(logical_id) & mask;
    uint max_probes = min(mask + 1u, 128u);
    for (uint probe = 0u; probe < max_probes; ++probe) {
        device atomic_uint* words = reinterpret_cast<device atomic_uint*>(&entries[idx]);
        ulong peek_id = (ulong(atomic_load_explicit(&words[1], memory_order_relaxed)) << 32) |
                        ulong(atomic_load_explicit(&words[0], memory_order_relaxed));
        if (peek_id == 0ul) return;
        uint prev_flags = atomic_fetch_or_explicit(&words[5], 0x80000000u, memory_order_relaxed);
        if ((prev_flags & 0x80000000u) != 0u) {
            idx = (idx + 1u) & mask;
            continue;
        }
        ulong cur_id = (ulong(atomic_load_explicit(&words[1], memory_order_relaxed)) << 32) |
                       ulong(atomic_load_explicit(&words[0], memory_order_relaxed));
        if (cur_id == 0ul) {
            atomic_fetch_and_explicit(&words[5], 0x7FFFFFFFu, memory_order_relaxed);
            return;
        }
        if (cur_id == logical_id) {
            atomic_store_explicit(&words[0], 0xFFFFFFFFu, memory_order_relaxed);
            atomic_store_explicit(&words[1], 0xFFFFFFFFu, memory_order_relaxed);
            sc_device_mem_fence();
            atomic_store_explicit(&words[5], 0u, memory_order_relaxed);
            return;
        }
        atomic_fetch_and_explicit(&words[5], 0x7FFFFFFFu, memory_order_relaxed);
        idx = (idx + 1u) & mask;
    }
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
        return st != NODE_UNUSED;
    }
    return false;
}

// Allocate an ActivationPage slot (observed or imagined), growing within max_act_pages if needed
inline bool sc_alloc_act_slot(
    constant MetalDispatchParams& params,
    device MetalRuntimeState* rt_state,
    device ActivationPage* act_pages,
    uchar is_imagined,
    thread uint& out_page,
    thread uint& out_slot,
    thread uint& out_gen)
{
    uint page_cnt = min(atomic_load_explicit(&rt_state->act_page_count, memory_order_relaxed), params.max_act_pages);
    uint total_slots = page_cnt * ACT_PAGE_CAP;
    if (total_slots > 0u) {
        // Deterministic scan from 0 so save/restore does not depend on unserialized cursor state
        for (uint raw = 0u; raw < total_slots; ++raw) {
            uint p = raw / ACT_PAGE_CAP;
            uint s = raw % ACT_PAGE_CAP;
            if (act_pages[p].is_imagined_page != is_imagined) continue;
            if (act_pages[p].logical_id[s] != 0ul) continue;
            device atomic_uint* gen_ptr = reinterpret_cast<device atomic_uint*>(&act_pages[p].generation[s]);
            uint cur_g = atomic_load_explicit(gen_ptr, memory_order_relaxed);
            if ((cur_g & 0x80000000u) != 0u) continue;
            if (atomic_compare_exchange_weak_explicit(
                    gen_ptr, &cur_g, cur_g | 0x80000000u, memory_order_relaxed, memory_order_relaxed)) {
                if (act_pages[p].logical_id[s] == 0ul) {
                    uint next_g = max(1u, (cur_g & 0x7FFFFFFFu) + 1u);
                    out_page = p;
                    out_slot = s;
                    out_gen = next_g;
                    return true;
                }
                atomic_store_explicit(gen_ptr, cur_g, memory_order_relaxed);
            }
        }
    }

    // Attempt to claim a fresh pre-zeroed ActivationPage within ResourceBudget
    for (;;) {
        uint cur_cnt = atomic_load_explicit(&rt_state->act_page_count, memory_order_relaxed);
        if (cur_cnt >= params.max_act_pages) break;
        if (atomic_compare_exchange_weak_explicit(
                &rt_state->act_page_count, &cur_cnt, cur_cnt + 1u, memory_order_relaxed, memory_order_relaxed)) {
            uint new_p = cur_cnt;
            act_pages[new_p].page_idx = new_p;
            act_pages[new_p].is_imagined_page = is_imagined;
            for (uint s = 0u; s < ACT_PAGE_CAP; ++s) {
                device atomic_uint* gen_ptr = reinterpret_cast<device atomic_uint*>(&act_pages[new_p].generation[s]);
                uint cur_g = atomic_load_explicit(gen_ptr, memory_order_relaxed);
                if ((cur_g & 0x80000000u) != 0u) continue;
                if (atomic_compare_exchange_weak_explicit(
                        gen_ptr, &cur_g, cur_g | 0x80000000u, memory_order_relaxed, memory_order_relaxed)) {
                    if (act_pages[new_p].logical_id[s] == 0ul) {
                        uint next_g = max(1u, (cur_g & 0x7FFFFFFFu) + 1u);
                        out_page = new_p;
                        out_slot = s;
                        out_gen = next_g;
                        return true;
                    }
                    atomic_store_explicit(gen_ptr, cur_g, memory_order_relaxed);
                }
            }
        }
    }
    return false;
}

inline void sc_finish_act_slot_claim(device ActivationPage* act_pages, uint page, uint slot, uint gen) {
    device atomic_uint* used_ptr = reinterpret_cast<device atomic_uint*>(&act_pages[page].used_count);
    atomic_fetch_add_explicit(used_ptr, 1u, memory_order_relaxed);
    device atomic_uint* gen_ptr = reinterpret_cast<device atomic_uint*>(&act_pages[page].generation[slot]);
    sc_device_mem_fence();
    atomic_store_explicit(gen_ptr, gen & 0x7FFFFFFFu, memory_order_relaxed);
}

// Allocate an EMPTY or EXPIRED TrajectoryPage slot with generation bump & ID map recycling
inline bool sc_alloc_traj_slot(
    constant MetalDispatchParams& params,
    device MetalRuntimeState* rt_state,
    device TrajectoryPage* traj_pages,
    device IdMapEntry* traj_id_map,
    thread uint& out_page,
    thread uint& out_slot,
    thread uint& out_gen)
{
    uint page_cnt = min(atomic_load_explicit(&rt_state->traj_page_count, memory_order_relaxed), params.max_traj_pages);
    uint total_slots = page_cnt * TRAJ_PAGE_CAP;
    if (total_slots > 0u) {
        // Deterministic scan from 0 so save/restore does not depend on unserialized cursor state
        for (uint raw = 0u; raw < total_slots; ++raw) {
            uint fp = raw / TRAJ_PAGE_CAP;
            uint fs = raw % TRAJ_PAGE_CAP;
            uchar cur_st = traj_pages[fp].status[fs];
            if (cur_st == TRAJ_EMPTY || cur_st == TRAJ_EXPIRED) {
                if (sc_atomic_claim_u8_two(traj_pages[fp].status, fs, TRAJ_EMPTY, TRAJ_EXPIRED, TRAJ_WEAK_SPECULATIVE)) {
                    ulong old_tid = traj_pages[fp].logical_id[fs];
                    if (old_tid != 0ul) {
                        sc_idmap_erase_concurrent(traj_id_map, params.traj_map_mask, old_tid);
                        traj_pages[fp].logical_id[fs] = 0ul;
                    }
                    uint ng = max(1u, traj_pages[fp].generation[fs] + 1u);
                    traj_pages[fp].generation[fs] = ng;
                    traj_pages[fp].fork_children_count[fs] = 0u;
                    traj_pages[fp].revision_count[fs] = 0u;
                    traj_pages[fp].converged_into_traj_id[fs] = 0ul;
                    traj_pages[fp].eligibility[fs] = 0.0f;
                    out_page = fp;
                    out_slot = fs;
                    out_gen = ng;
                    return true;
                }
            }
        }
    }

    for (;;) {
        uint cur_cnt = atomic_load_explicit(&rt_state->traj_page_count, memory_order_relaxed);
        if (cur_cnt >= params.max_traj_pages) break;
        if (atomic_compare_exchange_weak_explicit(
                &rt_state->traj_page_count, &cur_cnt, cur_cnt + 1u, memory_order_relaxed, memory_order_relaxed)) {
            uint new_p = cur_cnt;
            traj_pages[new_p].page_idx = new_p;
            traj_pages[new_p].active_count = 0u;
            sc_atomic_set_u8(traj_pages[new_p].status, 0u, TRAJ_WEAK_SPECULATIVE);
            traj_pages[new_p].generation[0] = 1u;
            out_page = new_p;
            out_slot = 0u;
            out_gen = 1u;
            return true;
        }
    }
    return false;
}

// Atomically append explicit child_act_id to parent_act_id::causal_succ_ids
inline void sc_append_causal_succ(
    constant MetalDispatchParams& params,
    device ActivationPage* act_pages,
    device const IdMapEntry* act_id_map,
    ulong parent_act_id,
    ulong child_act_id)
{
    if (parent_act_id == 0ul || child_act_id == 0ul || parent_act_id == child_act_id) return;
    Handle64 ph;
    if (!sc_idmap_lookup(act_id_map, params.act_map_mask, parent_act_id, ph)) return;
    uint act_pages_lim = max(params.act_page_count, params.max_act_pages);
    if (ph.page_idx >= act_pages_lim || ph.slot_idx >= ACT_PAGE_CAP) return;
    if ((act_pages[ph.page_idx].generation[ph.slot_idx] & 0x7FFFFFFFu) != ph.generation) return;

    device uchar* cnt_arr = act_pages[ph.page_idx].causal_succ_count;
    device atomic_uint* word_ptr = reinterpret_cast<device atomic_uint*>(cnt_arr + (ph.slot_idx & ~3u));
    uint shift = (ph.slot_idx & 3u) * 8u;
    uint byte_mask = 0xFFu << shift;
    uint expected = atomic_load_explicit(word_ptr, memory_order_relaxed);
    for (;;) {
        uint cur_cnt = (expected >> shift) & 0xFFu;
        if (cur_cnt >= CAUSAL_SUCC_CAP) return;
        for (uint i = 0u; i < cur_cnt; ++i) {
            if (act_pages[ph.page_idx].causal_succ_ids[ph.slot_idx][i] == child_act_id) return;
        }
        uint desired = (expected & ~byte_mask) | ((cur_cnt + 1u) << shift);
        if (atomic_compare_exchange_weak_explicit(
                word_ptr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            act_pages[ph.page_idx].causal_succ_ids[ph.slot_idx][cur_cnt] = child_act_id;
            return;
        }
    }
}

// ============================================================================
// 4. CANONICAL SHARED MATH PRIMITIVES (1:1 with continuum_canonical_ops.hpp)
// ============================================================================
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

inline void sc_canon_predict_geometry_with_transition(
    thread const float* z_head,
    thread const float* z_vel,
    thread const float* edge_delta_z,
    bool has_edge,
    float edge_weight,
    thread const float* carried_ctx,
    thread const float* mod_local,
    thread const float* law_mix,
    float phase_re,
    float phase_im,
    thread float* z_next_out)
{
    float flow_gain  = 0.35f + 0.45f * law_mix[LAW_GEOM_FLOW] + 0.20f * law_mix[LAW_FAST_SENS];
    float phase_gain = 0.25f * law_mix[LAW_PHASE_BIND];
    float ctx_gain   = 0.22f * (1.0f + 0.30f * mod_local[MOD_SURPRISE]);

    float base_next[DIM_TILE];
    float norm_sq = 0.0f;
    for (uint d = 0u; d < DIM_TILE; ++d) {
        float rot = 0.0f;
        if ((d & 1u) == 0u && (d + 1u) < DIM_TILE) {
            rot = z_head[d] * phase_re - z_head[d + 1u] * phase_im - z_head[d];
        } else if ((d & 1u) == 1u) {
            rot = z_head[d - 1u] * phase_im + z_head[d] * phase_re - z_head[d];
        }
        float v = z_head[d] + flow_gain * z_vel[d] + ctx_gain * carried_ctx[d % D_CARRY_V2] + phase_gain * rot;
        base_next[d] = v;
        norm_sq += v * v;
    }
    float inv_bn = (norm_sq > 1e-8f) ? rsqrt(norm_sq) : 1.0f;
    for (uint d = 0u; d < DIM_TILE; ++d) base_next[d] *= inv_bn;

    float e_gain = (has_edge && edge_weight > 0.05f) ? sc_clampf(0.45f * edge_weight, 0.0f, 0.65f) : 0.0f;
    float final_nsq = 0.0f;
    for (uint d = 0u; d < DIM_TILE; ++d) {
        float v = base_next[d] + (e_gain > 0.0f ? e_gain * edge_delta_z[d] : 0.0f);
        z_next_out[d] = v;
        final_nsq += v * v;
    }
    float inv_n = (final_nsq > 1e-8f) ? rsqrt(final_nsq) : 1.0f;
    for (uint d = 0u; d < DIM_TILE; ++d) z_next_out[d] *= inv_n;
}

inline void sc_canon_slow_manifold_eval(
    device const SlowManifoldV2& sm,
    thread const float* x_obs,
    thread const float* c_obs,
    thread float* y_out)
{
    float h[SLOW_RANK_V2];
    for (uint r = 0u; r < SLOW_RANK_V2; ++r) {
        float vx = 0.0f;
        float wc = 0.0f;
        for (uint i = 0u; i < D_OBS_V2; ++i) vx += sm.V[r][i] * x_obs[i];
        for (uint j = 0u; j < D_CTX_V2; ++j) wc += sm.W[r][j] * c_obs[j];
        h[r] = tanh(vx) * tanh(wc);
    }
    float norm_sq = 0.0f;
    for (uint o = 0u; o < D_OUT_V2; ++o) {
        float acc = sm.b[o];
        for (uint r = 0u; r < SLOW_RANK_V2; ++r) acc += sm.U[o][r] * h[r];
        float v = tanh(acc);
        y_out[o] = v;
        norm_sq += v * v;
    }
    float inv_n = (norm_sq > 1e-8f) ? rsqrt(norm_sq) : 1.0f;
    for (uint o = 0u; o < D_OUT_V2; ++o) y_out[o] *= inv_n;
}

inline void sc_node_local_predict(
    device const NodePage& np,
    uint s,
    thread const float* x_obs,
    thread float* y_out)
{
    uint ldim = min(uint(np.local_dim[s]), D_LOCAL_TILE);
    float proj[D_LOCAL_TILE];
    for (uint k = 0u; k < D_LOCAL_TILE; ++k) proj[k] = 0.0f;
    for (uint k = 0u; k < ldim; ++k) {
        float p = 0.0f;
        for (uint d = 0u; d < D_OBS_V2; ++d) {
            p += np.subspace[s][k][d] * (x_obs[d] - np.w_x[s][d]);
        }
        proj[k] = p;
    }
    float aw = sc_clampf(np.alt_weight[s], 0.0f, 0.45f);
    float n2 = 0.0f;
    for (uint o = 0u; o < D_OUT_V2; ++o) {
        float corr = 0.0f;
        for (uint k = 0u; k < ldim; ++k) {
            corr += np.W_local[s][o][k] * proj[k];
        }
        float base = np.y_proto[s][o] + 0.35f * corr;
        float v = (1.0f - aw) * base + aw * np.y_alt[s][o];
        y_out[o] = v;
        n2 += v * v;
    }
    if (n2 > 1e-10f) {
        float inv = rsqrt(n2);
        for (uint o = 0u; o < D_OUT_V2; ++o) y_out[o] *= inv;
    }
}

inline void sc_canon_update_region_mod_and_laws(
    device RegionV2& reg,
    float surprise,
    float novelty,
    float salience,
    float uncertainty,
    float is_quiet_f,
    float global_mod_override,
    uint effective_freeze_mask)
{
    float s_cl = sc_clampf(surprise, 0.0f, 2.0f) * global_mod_override;
    float n_cl = sc_clampf(novelty, 0.0f, 2.0f) * global_mod_override;
    float m_cl = sc_clampf(salience, 0.0f, 2.0f) * global_mod_override;
    float u_cl = sc_clampf(uncertainty, 0.0f, 1.5f) * global_mod_override;

    sc_atomic_ema_clamp_float(&reg.mod_local[MOD_SURPRISE],     0.72f, 0.28f * s_cl, 0.0f, 3.0f);
    sc_atomic_ema_clamp_float(&reg.mod_local[MOD_NOVELTY],      0.75f, 0.25f * n_cl, 0.0f, 3.0f);
    sc_atomic_ema_clamp_float(&reg.mod_local[MOD_SALIENCE],     0.70f, 0.30f * m_cl, 0.0f, 3.0f);
    sc_atomic_ema_clamp_float(&reg.mod_local[MOD_CONSOL_DRIVE], 0.80f, 0.20f * (is_quiet_f * global_mod_override), 0.0f, 3.0f);
    sc_atomic_ema_clamp_float(&reg.mod_local[MOD_UNCERTAINTY],  0.75f, 0.25f * u_cl, 0.0f, 2.5f);
    sc_atomic_ema_clamp_float(&reg.mod_local[MOD_HABITUATION],  0.90f, 0.10f * (1.0f - n_cl * 0.5f), 0.0f, 1.0f);
    sc_atomic_ema_clamp_float(&reg.err_ema,                     0.85f, 0.15f * sc_clampf(surprise, 0.0f, 2.0f), 0.0f, 4.0f);

    float dtheta = 0.08f * reg.omega_phase;
    float c = cos(dtheta);
    float s = sin(dtheta);
    float nr = reg.phase_re * c - reg.phase_im * s;
    float ni = reg.phase_re * s + reg.phase_im * c;
    float pn = sqrt(nr * nr + ni * ni);
    reg.phase_re = (pn > 1e-6f) ? (nr / pn) : 1.0f;
    reg.phase_im = (pn > 1e-6f) ? (ni / pn) : 0.0f;

    if (reg.investigator_fixed == 0u && (effective_freeze_mask & FREEZE_LAW_SELECTION) == 0u) {
        float lr_law = 0.04f;
        float mod_s  = reg.mod_local[MOD_SURPRISE];
        float mod_n  = reg.mod_local[MOD_NOVELTY];
        float mod_m  = reg.mod_local[MOD_SALIENCE];
        float mod_c  = reg.mod_local[MOD_CONSOL_DRIVE];
        float mod_u  = reg.mod_local[MOD_UNCERTAINTY];
        float mod_h  = reg.mod_local[MOD_HABITUATION];
        float e_ema  = reg.err_ema;

        sc_atomic_add_clamp_float(&reg.law_logits[LAW_FAST_SENS],    lr_law * (0.4f * (1.0f - is_quiet_f) - 0.15f * e_ema), -3.0f, 3.0f);
        sc_atomic_add_clamp_float(&reg.law_logits[LAW_PHASE_BIND],   lr_law * (0.35f * mod_u - 0.10f * is_quiet_f), -3.0f, 3.0f);
        sc_atomic_add_clamp_float(&reg.law_logits[LAW_PRED_CODE],    lr_law * (0.45f * mod_s - 0.10f * mod_h), -3.0f, 3.0f);
        sc_atomic_add_clamp_float(&reg.law_logits[LAW_CONSOL_SLOW],  lr_law * (0.50f * mod_c - 0.12f * mod_n), -3.0f, 3.0f);
        sc_atomic_add_clamp_float(&reg.law_logits[LAW_RETRO_CREDIT], lr_law * (0.40f * mod_s * mod_m), -3.0f, 3.0f);
        sc_atomic_add_clamp_float(&reg.law_logits[LAW_GEOM_FLOW],    lr_law * (0.35f * mod_n * (1.0f - is_quiet_f)), -3.0f, 3.0f);

        float hyst_inc = 0.25f * (mod_s + mod_n + is_quiet_f);
        sc_atomic_add_float(&reg.hyst_accum, hyst_inc);
        if (reg.hyst_accum >= 0.12f) {
            reg.hyst_accum = 0.0f;
            float max_l = -1e9f;
            for (uint k = 0u; k < NUM_LAWS_V2; ++k) {
                if ((reg.enabled_law_mask & (1u << k)) != 0u) {
                    float lk = sc_clampf(reg.law_logits[k], -3.0f, 3.0f);
                    reg.law_logits[k] = lk;
                    max_l = max(max_l, lk);
                }
            }
            float sum_e = 0.0f;
            float tmp[NUM_LAWS_V2];
            for (uint k = 0u; k < NUM_LAWS_V2; ++k) {
                if ((reg.enabled_law_mask & (1u << k)) != 0u) {
                    tmp[k] = exp(reg.law_logits[k] - max_l);
                    sum_e += tmp[k];
                } else {
                    tmp[k] = 0.0f;
                }
            }
            if (sum_e > 1e-8f) {
                for (uint k = 0u; k < NUM_LAWS_V2; ++k) reg.law_mix[k] = tmp[k] / sum_e;
            }
        }
    }
}

inline float sc_canon_dt_step(float region_cadence_rate, float traj_cadence_scale) {
    float eff = sc_clampf(region_cadence_rate * traj_cadence_scale, 0.05f, 8.0f);
    return 1.0f / eff;
}

inline ulong sc_canon_next_ready_time_bits(ulong now_bits, float region_cadence_rate, float traj_cadence_scale) {
    return f64_add_f32_to_bits(now_bits, sc_canon_dt_step(region_cadence_rate, traj_cadence_scale));
}

// Canonical weak-fork decision (1:1 with continuum_canonical_ops.hpp):
//   0 = keep WEAK_SPECULATIVE, 1 = PROMOTE to ACTIVE, 2 = EXPIRE, 3 = DORMANT (terminal horizon)
inline uchar sc_canon_eval_weak_fork_decision(
    float energy,
    float prob_env,
    float priority,
    uint horizon_depth,
    uint max_horizon_budget,
    float promote_thresh,
    float expire_thresh)
{
    if (horizon_depth >= max_horizon_budget) return 3u;
    float promo_score = 0.50f * energy + 0.30f * priority + 0.20f * prob_env;
    if (promo_score >= promote_thresh) return 1u;
    if (energy <= expire_thresh && priority < 0.35f) return 2u;
    return 0u;
}

// Canonical observation -> initial latent geometry projection (1:1 with continuum_canonical_ops.hpp)
inline void sc_canon_project_obs_to_z(
    thread const float* x_obs,
    thread const float* c_obs,
    uchar has_ctx,
    thread float* z_out)
{
    float n2 = 0.0f;
    for (uint d = 0u; d < DIM_TILE; ++d) {
        float v = 0.0f;
        if (d < D_OBS_V2) {
            v = x_obs[d];
        } else if (d < D_OBS_V2 + D_CTX_V2) {
            v = (has_ctx != 0u) ? c_obs[d - D_OBS_V2] : 0.0f;
        } else {
            uint k = d - (D_OBS_V2 + D_CTX_V2);
            float xk = x_obs[k % D_OBS_V2];
            float ck = (has_ctx != 0u) ? c_obs[k % D_CTX_V2] : 0.0f;
            v = 0.5f * (xk - ck);
        }
        z_out[d] = v;
        n2 += v * v;
    }
    float inv_n = (n2 > 1e-8f) ? rsqrt(n2) : 1.0f;
    for (uint d = 0u; d < DIM_TILE; ++d) z_out[d] *= inv_n;
}

inline bool sc_canon_pending_pred_matches(
    device const PendingPrediction& pp,
    ulong event_correlation_id,
    ulong obs_traj_id,
    ulong obs_time_bits)
{
    if (pp.valid == 0u || pp.consumed != 0u || pp.pred_committed == 0u) return false;
    if (pp.provenance == PROV_IMAGINED_FUTURE ||
        pp.provenance == PROV_WEAK_SPECULATIVE ||
        pp.provenance == PROV_RETROSPECTIVE_REVISION) {
        return false;
    }
    if (event_correlation_id != 0ul) {
        // Strict exact correlation match whenever caller supplies a correlation token (NO fallback!)
        if (pp.event_correlation_id != event_correlation_id) return false;
    } else if (pp.traj_id != 0ul && obs_traj_id != 0ul && pp.traj_id != obs_traj_id) {
        return false;
    }
    float dt = abs(f64_diff_to_f32(obs_time_bits, pp.expected_time_bits));
    float win = f64_bits_to_f32(pp.accept_window_bits);
    return dt <= win;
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
    constant MetalDispatchParams& params,
    device MetalRuntimeState* rt_state,
    device WorkItem* next_frontier,
    thread const WorkItem& item)
{
    uint idx = atomic_fetch_add_explicit(&rt_state->next_frontier_count, 1u, memory_order_relaxed);
    if (idx < params.max_frontier_items) {
        next_frontier[idx] = item;
        atomic_fetch_add_explicit(&rt_state->stat_frontier_enqueued, 1u, memory_order_relaxed);
        if (item.ready_time_bits != 0ul) {
            float dt = max(f64_diff_to_f32(item.ready_time_bits, params.now_time_bits), 0.0f);
            uint dt_us = uint(min(dt * 1000000.0f, 4294967000.0f));
            atomic_fetch_min_explicit(&rt_state->min_enqueued_dt_us, dt_us, memory_order_relaxed);
        }
    } else {
        atomic_fetch_add_explicit(&rt_state->stat_frontier_overflow_dropped, 1u, memory_order_relaxed);
    }
}

// Find highest-weight active directed edge from src_node_id (preferring preferred_dst_id if nonzero)
inline bool sc_find_best_outgoing_edge(
    device const EdgePage* edge_pages,
    uint edge_page_count,
    ulong src_node_id,
    ulong preferred_dst_id,
    thread float* out_delta_z,
    thread float& out_weight)
{
    if (src_node_id == 0ul) return false;
    bool found = false;
    float best_w = 0.0f;
    for (uint ep = 0u; ep < edge_page_count; ++ep) {
        for (uint es = 0u; es < EDGE_PAGE_CAP; ++es) {
            if (edge_pages[ep].active[es] == 0u) continue;
            if (edge_pages[ep].src_node_id[es] != src_node_id) continue;
            if (edge_pages[ep].kind[es] == EDGE_SPECULATIVE_HYPOTHESIS) continue;
            float w = edge_pages[ep].weight[es];
            if (preferred_dst_id != 0ul && edge_pages[ep].dst_node_id[es] == preferred_dst_id) {
                w += 10.0f;
            }
            if (!found || w > best_w) {
                found = true;
                best_w = w;
                out_weight = edge_pages[ep].weight[es];
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    out_delta_z[d] = edge_pages[ep].delta_z[es][d];
                }
            }
        }
    }
    return found;
}

// ============================================================================
// KERNEL 1: k_metal_work_compact_and_schedule
// ============================================================================
// Compacts ready work items into homogeneous `(op_type, dim_group_id)` batches
// in `work_out`, guaranteeing:
//   - Protected rare-priority lane (`is_rare_protected` first in each bucket)
//   - Stale-work `expected_traj_gen` guard
//   - Per-trajectory concurrency deduplication (two threadgroups NEVER
//     concurrently mutate the same `traj_logical_id` in the same batch!)
//   - `max_batches_per_wave` capping without silent drop (excess re-deferred)
//   - Exact `min_next_ready_time` output for `query_next_ready_time()`
// ============================================================================
kernel void k_metal_work_compact_and_schedule(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device const ActivationPage*  act_pages      [[buffer(4)]],
    device const TrajectoryPage*  traj_pages     [[buffer(5)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device const IdMapEntry*      traj_id_map    [[buffer(10)]],
    device SegmentMessageV2*      seg_messages   [[buffer(14)]],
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
    threadgroup uchar       tg_bucket_deferred[MAX_BATCH_SLOTS];
    threadgroup atomic_uint tg_rare_cursor[MAX_BATCH_SLOTS];
    threadgroup atomic_uint tg_norm_cursor[MAX_BATCH_SLOTS];
    threadgroup atomic_uint tg_deferred_cursor;
    threadgroup uint        tg_total_ready;
    threadgroup uint        tg_in_count;
    threadgroup uint        tg_simd_totals[64];
    threadgroup atomic_uint tg_dedup_owner[2048];
    threadgroup ulong       tg_min_bits[256];

    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint num_slots = MAX_STAGE_PHASES * OP_COUNT * max_dg;

    for (uint s = tid; s < MAX_BATCH_SLOTS; s += tg_size) {
        atomic_store_explicit(&tg_rare_cnt[s], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_norm_cnt[s], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_rare_cursor[s], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_norm_cursor[s], 0u, memory_order_relaxed);
        tg_bucket_off[s] = 0u;
        tg_bucket_rare_cap[s] = 0u;
        tg_bucket_norm_cap[s] = 0u;
        tg_bucket_deferred[s] = 0u;
    }
    for (uint h = tid; h < 2048u; h += tg_size) {
        atomic_store_explicit(&tg_dedup_owner[h], INVALID_U32, memory_order_relaxed);
    }
    if (tid < 256u) {
        tg_min_bits[tid] = 0xFFFFFFFFFFFFFFFFul;
    }
    if (tid == 0u) {
        atomic_store_explicit(&tg_deferred_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_deferred_cursor, 0u, memory_order_relaxed);
        tg_total_ready = 0u;
        rt_state->ready_work_total = 0u;
        rt_state->deferred_work_count = 0u;
        rt_state->active_batch_count = 0u;
        rt_state->has_next_ready_time = 0u;
        rt_state->min_next_ready_time_lo = 0u;
        rt_state->min_next_ready_time_hi = 0u;
        atomic_store_explicit(&rt_state->min_enqueued_dt_us, INVALID_U32, memory_order_relaxed);
        // Preserve morpho_write_idx across waves; host drain_proposals() resets it after commit.
        atomic_store_explicit(&rt_state->delta_write_idx, 0u, memory_order_relaxed);

        const uint raw_in = (params.in_work_count == INVALID_U32)
                                ? atomic_load_explicit(&rt_state->next_frontier_count, memory_order_relaxed)
                                : params.in_work_count;
        uint cur_in = min(raw_in, params.max_frontier_items);

        // Queue due SegmentMessageV2 items into work_in (matches CPU queue_due_segment_messages)
        const uint msg_lim = min(atomic_load_explicit(&rt_state->msg_write_idx, memory_order_relaxed),
                                 params.max_seg_messages);
        for (uint mi = 0u; mi < msg_lim && cur_in < params.max_frontier_items; ++mi) {
            if (seg_messages[mi].valid == 1u &&
                f64_diff_to_f32(seg_messages[mi].delivery_time_bits, params.now_time_bits) <= 0.0f) {
                uint dseg = min(seg_messages[mi].dst_seg, MAX_SEGMENTS_V2 - 1u);
                WorkItem mi_w;
                mi_w.op_type = OP_SEGMENT_MSG_DELIVER;
                mi_w.dim_group_id = 0u;
                mi_w.segment_id = dseg;
                mi_w.region_id = dseg % MAX_REGIONS_V2;
                mi_w._pad0 = 0u;
                mi_w.traj_logical_id = seg_messages[mi].target_traj_id;
                mi_w.act_logical_id = ulong(mi);
                mi_w.node_logical_id = 0ul;
                mi_w.dep_act_id = seg_messages[mi].src_act_id;
                mi_w.dep_stage_required = STAGE_NONE;
                mi_w.expected_traj_gen = 0u;
                mi_w.stage_phase = 0u;
                mi_w._pad_phase = 0u;
                mi_w.event_correlation_id = 0ul;
                mi_w.ready_time_bits = params.now_time_bits;
                mi_w.expire_time_bits = f64_add_f32_to_bits(params.now_time_bits, 20.0f);
                mi_w.priority = sc_clampf(seg_messages[mi].priority, 0.1f, 1.0f);
                mi_w.prob_env = 0.5f;
                mi_w.is_rare_protected = 0u;
                mi_w.horizon_step = 0u;
                mi_w.flags = WFLAG_EXACT_MSG_IDX;
                mi_w._pad1 = 0u;
                work_in[cur_in++] = mi_w;
                seg_messages[mi].valid = 2u;
                atomic_fetch_add_explicit(&rt_state->stat_frontier_enqueued, 1u, memory_order_relaxed);
            }
        }
        tg_in_count = cur_in;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint n_in = tg_in_count;
    const uint act_pg_lim = max(params.act_page_count, params.max_act_pages);
    const uint traj_pg_lim = max(params.traj_page_count, params.max_traj_pages);

    // Pass 1: Classify items + dependency stage gate + per-trajectory concurrency deduplication
    const uint p1_start = (cfg.deterministic_reduction != 0u) ? ((tid == 0u) ? 0u : n_in) : tid;
    const uint p1_step  = (cfg.deterministic_reduction != 0u) ? 1u : tg_size;
    for (uint i = p1_start; i < n_in; i += p1_step) {
        WorkItem w = work_in[i];
        if (w.op_type == OP_NONE || w.op_type >= OP_COUNT) continue;
        if (w.expire_time_bits != 0ul &&
            f64_diff_to_f32(w.expire_time_bits, params.now_time_bits) < 0.0f) {
            atomic_fetch_add_explicit(&rt_state->stat_frontier_expired, 1u, memory_order_relaxed);
            continue;
        }
        // Stale-work generation guard
        if (w.expected_traj_gen != 0u && w.traj_logical_id != 0ul) {
            Handle64 th;
            if (!sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, th) ||
                th.page_idx >= traj_pg_lim || th.slot_idx >= TRAJ_PAGE_CAP ||
                traj_pages[th.page_idx].generation[th.slot_idx] != w.expected_traj_gen) {
                continue;
            }
        }
        bool is_future = (w.ready_time_bits != 0ul &&
                          f64_diff_to_f32(w.ready_time_bits, params.now_time_bits) > 1e-5f);
        // Explicit causal dependency gate via act_id_map -> stage_completed_mask
        bool dep_unready = false;
        if (!is_future && w.dep_act_id != 0ul && w.dep_stage_required != 0u) {
            Handle64 dah;
            if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.dep_act_id, dah) ||
                dah.page_idx >= act_pg_lim || dah.slot_idx >= ACT_PAGE_CAP ||
                (act_pages[dah.page_idx].generation[dah.slot_idx] & 0x7FFFFFFFu) != dah.generation) {
                dep_unready = true;
            } else {
                uint done_mask = act_pages[dah.page_idx].stage_completed_mask[dah.slot_idx];
                if ((done_mask & w.dep_stage_required) != w.dep_stage_required) {
                    dep_unready = true;
                }
            }
        }
        if (is_future || dep_unready) {
            atomic_fetch_add_explicit(&tg_deferred_cnt, 1u, memory_order_relaxed);
            continue;
        }

        // Per-trajectory concurrency deduplication within each op_type
        bool is_dedup_deferred = false;
        if (w.traj_logical_id != 0ul) {
            uint h = sc_hash64(w.traj_logical_id ^ (ulong(w.op_type) * 0x9e3779b97f4a7c15ul)) & 2047u;
            bool resolved = false;
            for (uint p = 0u; p < 64u; ++p) {
                uint slot = (h + p) & 2047u;
                uint expected = INVALID_U32;
                bool claimed = false;
                while (expected == INVALID_U32) {
                    if (atomic_compare_exchange_weak_explicit(
                            &tg_dedup_owner[slot], &expected, i, memory_order_relaxed, memory_order_relaxed)) {
                        claimed = true;
                        break;
                    }
                }
                if (claimed) {
                    resolved = true;
                    break;
                }
                WorkItem other = work_in[expected];
                if (other.op_type == w.op_type && other.traj_logical_id == w.traj_logical_id) {
                    is_dedup_deferred = true;
                    resolved = true;
                    break;
                }
            }
            if (!resolved) {
                is_dedup_deferred = true;
            }
        }
        if (is_dedup_deferred) {
            atomic_fetch_add_explicit(&tg_deferred_cnt, 1u, memory_order_relaxed);
            continue;
        }

        uint dg = min(uint(w.dim_group_id), max_dg - 1u);
        uint ph = min(w.stage_phase, MAX_STAGE_PHASES - 1u);
        uint slot = (ph * OP_COUNT + uint(w.op_type)) * max_dg + dg;
        if (w.is_rare_protected != 0u) {
            atomic_fetch_add_explicit(&tg_rare_cnt[slot], 1u, memory_order_relaxed);
        } else {
            atomic_fetch_add_explicit(&tg_norm_cnt[slot], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: Compute rare-protected prefix offsets & cap normal items / max_batches_per_wave
    if (tid == 0u) {
        uint budget_rem = params.max_frontier_items;
        uint running_off = 0u;
        uint active_batches = 0u;

        // First allocate rare-protected lane budget across active batches
        for (uint s = 0u; s < num_slots; ++s) {
            uint rc = atomic_load_explicit(&tg_rare_cnt[s], memory_order_relaxed);
            uint nc = atomic_load_explicit(&tg_norm_cnt[s], memory_order_relaxed);
            if (rc == 0u && nc == 0u) continue;
            if (params.max_batches_per_wave > 0u && active_batches >= params.max_batches_per_wave) {
                tg_bucket_deferred[s] = 1u;
                atomic_fetch_add_explicit(&tg_deferred_cnt, rc + nc, memory_order_relaxed);
                continue;
            }
            uint granted_r = min(rc, budget_rem);
            tg_bucket_rare_cap[s] = granted_r;
            budget_rem -= granted_r;
            if (rc > granted_r) {
                atomic_fetch_add_explicit(&rt_state->stat_frontier_overflow_dropped,
                                          rc - granted_r, memory_order_relaxed);
            }
            active_batches++;
        }

        // Then allocate normal items from remaining budget for admitted batches
        uint admitted_batches = 0u;
        for (uint s = 0u; s < num_slots; ++s) {
            uint rc_cap = tg_bucket_rare_cap[s];
            uint nc = atomic_load_explicit(&tg_norm_cnt[s], memory_order_relaxed);
            uint granted_n = 0u;
            if (tg_bucket_deferred[s] == 0u) {
                granted_n = min(nc, budget_rem);
                tg_bucket_norm_cap[s] = granted_n;
                budget_rem -= granted_n;
                if (nc > granted_n) {
                    atomic_fetch_add_explicit(&rt_state->stat_frontier_overflow_dropped,
                                              nc - granted_n, memory_order_relaxed);
                }
            }
            uint total_b = rc_cap + granted_n;
            tg_bucket_off[s] = running_off;
            uint ph_s  = s / (OP_COUNT * max_dg);
            uint rem_s = s % (OP_COUNT * max_dg);
            WorkBatchHeader hdr;
            hdr.op_type = ushort(rem_s / max_dg);
            hdr.dim_group_id = ushort(rem_s % max_dg);
            hdr.stage_phase = ph_s;
            hdr.item_offset = running_off;
            hdr.item_count = total_b;
            hdr.rare_lane_count = rc_cap;
            hdr._pad0 = 0u;
            hdr.batch_native_time_bits = params.now_time_bits;
            batch_headers[s] = hdr;
            uint simds_tg = max(params.simds_per_tg_dispatch, 1u);
            indirect_args[s].threadgroups_x = (total_b > 0u)
                ? ((cfg.deterministic_reduction != 0u) ? 1u : ((total_b + simds_tg - 1u) / simds_tg))
                : 0u;
            indirect_args[s].threadgroups_y = 1u;
            indirect_args[s].threadgroups_z = 1u;
            running_off += total_b;
            if (total_b > 0u) admitted_batches++;
        }
        tg_total_ready = running_off;
        rt_state->ready_work_total = running_off;
        rt_state->active_batch_count = admitted_batches;
        rt_state->deferred_work_count = atomic_load_explicit(&tg_deferred_cnt, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: Scatter ready items into `work_out[0..ready_total)` & deferred items after
    const uint ready_total = tg_total_ready;
    ulong local_min_bits = 0xFFFFFFFFFFFFFFFFul;

    const uint p3_start = (cfg.deterministic_reduction != 0u) ? ((tid == 0u) ? 0u : n_in) : tid;
    const uint p3_step  = (cfg.deterministic_reduction != 0u) ? 1u : tg_size;
    for (uint i = p3_start; i < n_in; i += p3_step) {
        WorkItem w = work_in[i];
        if (w.op_type == OP_NONE || w.op_type >= OP_COUNT) continue;
        if (w.expire_time_bits != 0ul &&
            f64_diff_to_f32(w.expire_time_bits, params.now_time_bits) < 0.0f) {
            continue;
        }
        if (w.expected_traj_gen != 0u && w.traj_logical_id != 0ul) {
            Handle64 th;
            if (!sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, th) ||
                th.page_idx >= traj_pg_lim || th.slot_idx >= TRAJ_PAGE_CAP ||
                traj_pages[th.page_idx].generation[th.slot_idx] != w.expected_traj_gen) {
                continue;
            }
        }

        bool is_future = (w.ready_time_bits != 0ul &&
                          f64_diff_to_f32(w.ready_time_bits, params.now_time_bits) > 1e-5f);
        bool dep_unready = false;
        if (!is_future && w.dep_act_id != 0ul && w.dep_stage_required != 0u) {
            Handle64 dah;
            if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.dep_act_id, dah) ||
                dah.page_idx >= act_pg_lim || dah.slot_idx >= ACT_PAGE_CAP ||
                (act_pages[dah.page_idx].generation[dah.slot_idx] & 0x7FFFFFFFu) != dah.generation) {
                dep_unready = true;
            } else {
                uint done_mask = act_pages[dah.page_idx].stage_completed_mask[dah.slot_idx];
                if ((done_mask & w.dep_stage_required) != w.dep_stage_required) {
                    dep_unready = true;
                }
            }
        }
        bool is_dedup_deferred = false;
        if (!is_future && !dep_unready && w.traj_logical_id != 0ul) {
            uint h = sc_hash64(w.traj_logical_id ^ (ulong(w.op_type) * 0x9e3779b97f4a7c15ul)) & 2047u;
            uint owner = INVALID_U32;
            for (uint p = 0u; p < 64u; ++p) {
                uint slot = (h + p) & 2047u;
                uint cand = atomic_load_explicit(&tg_dedup_owner[slot], memory_order_relaxed);
                if (cand == INVALID_U32) break;
                WorkItem other = work_in[cand];
                if (other.op_type == w.op_type && other.traj_logical_id == w.traj_logical_id) {
                    owner = cand;
                    break;
                }
            }
            if (owner != i) is_dedup_deferred = true;
        }

        uint dg = min(uint(w.dim_group_id), max_dg - 1u);
        uint ph = min(w.stage_phase, MAX_STAGE_PHASES - 1u);
        uint slot = (ph * OP_COUNT + uint(w.op_type)) * max_dg + dg;

        if (is_future || dep_unready || is_dedup_deferred || tg_bucket_deferred[slot] != 0u) {
            uint d_idx = atomic_fetch_add_explicit(&tg_deferred_cursor, 1u, memory_order_relaxed);
            if (ready_total + d_idx < params.max_frontier_items) {
                work_out[ready_total + d_idx] = w;
                ulong eff_bits = (w.ready_time_bits != 0ul) ? w.ready_time_bits : params.now_time_bits;
                if (local_min_bits == 0xFFFFFFFFFFFFFFFFul ||
                    f64_diff_to_f32(eff_bits, local_min_bits) < 0.0f) {
                    local_min_bits = eff_bits;
                }
            } else {
                atomic_fetch_add_explicit(&rt_state->stat_frontier_overflow_dropped, 1u, memory_order_relaxed);
            }
            continue;
        }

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

    if (tid < 256u) {
        tg_min_bits[tid] = local_min_bits;
    }

    uint local_ready_count = (tid == 0u) ? ready_total : 0u;
    uint simd_sum_val = simd_sum(local_ready_count);
    if (lane == 0u && simd_idx < 64u) tg_simd_totals[simd_idx] = simd_sum_val;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Pass 4: Copy deferred items back into `work_in[0..deferred_cnt)` & record min_next_ready_time
    const uint def_avail = min(atomic_load_explicit(&tg_deferred_cursor, memory_order_relaxed),
                               (params.max_frontier_items > ready_total)
                                   ? (params.max_frontier_items - ready_total)
                                   : 0u);
    for (uint d = tid; d < def_avail; d += tg_size) {
        work_in[d] = work_out[ready_total + d];
    }
    if (tid == 0u) {
        atomic_store_explicit(&rt_state->next_frontier_count, def_avail, memory_order_relaxed);
        rt_state->deferred_work_count = def_avail;

        ulong best_bits = 0xFFFFFFFFFFFFFFFFul;
        uint lim_t = min(tg_size, 256u);
        for (uint t = 0u; t < lim_t; ++t) {
            ulong b = tg_min_bits[t];
            if (b == 0xFFFFFFFFFFFFFFFFul) continue;
            if (best_bits == 0xFFFFFFFFFFFFFFFFul || f64_diff_to_f32(b, best_bits) < 0.0f) {
                best_bits = b;
            }
        }
        if (def_avail > 0u && best_bits != 0xFFFFFFFFFFFFFFFFul) {
            rt_state->has_next_ready_time = 1u;
            rt_state->min_next_ready_time_lo = uint(best_bits & 0xFFFFFFFFul);
            rt_state->min_next_ready_time_hi = uint(best_bits >> 32);
        }
        (void)num_simds;
        (void)simd_w;
        (void)tg_simd_totals[0];
    }
}

// ============================================================================
// KERNEL 2: k_metal_geom_predict_resolve
// ============================================================================
inline void sc_item_geom_predict_resolve(
    constant MetalDispatchParams& params,
    constant ContinuumConfigV2&   cfg,
    device MetalRuntimeState*     rt_state,
    device const NodePage*        node_pages,
    device ActivationPage*        act_pages,
    device const TrajectoryPage*  traj_pages,
    device const EdgePage*        edge_pages,
    device const DimGroupPage*    dim_group_pages,
    device const IdMapEntry*      act_id_map,
    device const IdMapEntry*      traj_id_map,
    device const RegionV2*        regions,
    device const PhysicalSegmentV2* segments,
    device WorkItem*              work_in,
    device const WorkItem*        work_out,
    device GeomResolveScratch*    geom_scratch,
    device MorphoProposal*        morpho_proposals,
    device PendingPrediction*     pending_preds,
    threadgroup float*            tg_cand_aff,
    threadgroup ulong*            tg_cand_id,
    threadgroup uint*             tg_cand_pg,
    threadgroup uint*             tg_cand_sl,
    WorkBatchHeader               hdr,
    uint                          item_local_idx,
    uint                          lane,
    uint                          simd_w,
    uint                          simd_idx)
{
    const WorkItem w = work_out[hdr.item_offset + item_local_idx];
    const uint act_pg_lim = max(params.act_page_count, params.max_act_pages);
    const uint traj_pg_lim = max(params.traj_page_count, params.max_traj_pages);

    Handle64 act_h, traj_h;
    if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.act_logical_id, act_h)) return;
    if (act_h.page_idx >= act_pg_lim || act_h.slot_idx >= ACT_PAGE_CAP) return;
    if ((act_pages[act_h.page_idx].generation[act_h.slot_idx] & 0x7FFFFFFFu) != act_h.generation) return;

    bool has_traj = sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, traj_h) &&
                    (traj_h.page_idx < traj_pg_lim) &&
                    (traj_h.slot_idx < TRAJ_PAGE_CAP) &&
                    (traj_pages[traj_h.page_idx].generation[traj_h.slot_idx] == traj_h.generation) &&
                    (w.expected_traj_gen == 0u || traj_pages[traj_h.page_idx].generation[traj_h.slot_idx] == w.expected_traj_gen);

    const uint reg_id = min(w.region_id, MAX_REGIONS_V2 - 1u);
    const uint seg_id = min(w.segment_id, MAX_SEGMENTS_V2 - 1u);
    RegionV2 reg = regions[reg_id];
    PhysicalSegmentV2 seg = segments[seg_id];

    float z_h[DIM_TILE];
    float z_v[DIM_TILE];
    float c_c[D_CARRY_V2];
    float mod_v[D_MOD_V2];
    float law_m[NUM_LAWS_V2];
    for (uint d = 0u; d < DIM_TILE; ++d) {
        z_h[d] = has_traj ? traj_pages[traj_h.page_idx].z_head[traj_h.slot_idx][d]
                          : act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
        z_v[d] = has_traj ? traj_pages[traj_h.page_idx].z_vel[traj_h.slot_idx][d] : 0.0f;
        c_c[d] = has_traj ? traj_pages[traj_h.page_idx].carried_ctx[traj_h.slot_idx][d]
                          : act_pages[act_h.page_idx].h_carry[act_h.slot_idx][d];
    }
    for (uint m = 0u; m < D_MOD_V2; ++m) {
        mod_v[m] = (has_traj ? 0.5f * (reg.mod_local[m] + traj_pages[traj_h.page_idx].mod_summary[traj_h.slot_idx][m])
                             : 0.5f * (reg.mod_local[m] + act_pages[act_h.page_idx].m_snap[act_h.slot_idx][m])) *
                   cfg.global_mod_override;
    }
    for (uint l = 0u; l < NUM_LAWS_V2; ++l) law_m[l] = reg.law_mix[l];

    // Directed Edge::delta_z transition displacement lookup
    ulong src_nid = (w.node_logical_id != 0ul)
                        ? w.node_logical_id
                        : act_pages[act_h.page_idx].orig_node_logical_id[act_h.slot_idx];
    float edge_dz[DIM_TILE];
    for (uint d = 0u; d < DIM_TILE; ++d) edge_dz[d] = 0.0f;
    float edge_w = 0.0f;
    bool has_edge = sc_find_best_outgoing_edge(edge_pages, params.edge_page_count, src_nid, 0ul, edge_dz, edge_w);

    float z_pred[DIM_TILE];
    sc_canon_predict_geometry_with_transition(
        z_h, z_v, edge_dz, has_edge, edge_w, c_c, mod_v, law_m,
        reg.phase_re, reg.phase_im, z_pred);

    for (uint d = lane; d < DIM_TILE; d += simd_w) {
        act_pages[act_h.page_idx].z_pred_next[act_h.slot_idx][d] = z_pred[d];
    }
    simdgroup_barrier(mem_flags::mem_device);

    // Track per-lane best top-K candidates across segment-owned NodePages (multi-DimGroup aware)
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
    const uint seg_scan_lim = 1u + min(seg.neighbor_seg_count, 8u);

    for (uint s_idx = 0u; s_idx < seg_scan_lim; ++s_idx) {
        uint cur_seg_id = (s_idx == 0u) ? seg_id : min(seg.neighbor_segs[s_idx - 1u], MAX_SEGMENTS_V2 - 1u);
        PhysicalSegmentV2 cur_seg = segments[cur_seg_id];
        uint lp_cnt = min(cur_seg.local_page_count, 8u);
        for (uint p_i = 0u; p_i < lp_cnt; ++p_i) {
            uint npg = cur_seg.local_node_pages[p_i];
            if (npg >= params.node_page_count) continue;

            uint dg0_idx = INVALID_U32;
            uint dg_extra_idx = INVALID_U32;
            for (uint g = 0u; g < params.dim_group_page_count; ++g) {
                if (dim_group_pages[g].node_page_idx == npg) {
                    if (dim_group_pages[g].group_id == 0u) dg0_idx = g;
                    if (w.dim_group_id > 0u && dim_group_pages[g].group_id == uint(w.dim_group_id)) {
                        dg_extra_idx = g;
                    } else if (dg_extra_idx == INVALID_U32 && dim_group_pages[g].group_id > 0u) {
                        dg_extra_idx = g;
                    }
                }
            }

            for (uint sl = lane; sl < NODE_PAGE_CAP; sl += simd_w) {
                uchar st = node_pages[npg].status[sl];
                if (st != NODE_ACTIVE && st != NODE_TENTATIVE_SHADOW && st != NODE_PROTECTED_EXCEPTION) {
                    continue;
                }
                float d2 = 0.0f;
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    float node_c = (dg0_idx != INVALID_U32)
                                       ? dim_group_pages[dg0_idx].coords[sl][d]
                                       : node_pages[npg].embed[sl][d];
                    float prec = (dg0_idx != INVALID_U32 && dim_group_pages[dg0_idx].diag_precision[sl][d] > 0.05f)
                                     ? dim_group_pages[dg0_idx].diag_precision[sl][d]
                                     : 1.0f;
                    float diff = z_pred[d] - node_c;
                    d2 += prec * diff * diff;
                }
                // Incorporate extra DimGroupPage dimensions (sc_canon_multigroup_dist2)
                if (dg_extra_idx != INVALID_U32 && node_pages[npg].dim_group_count[sl] > 1u) {
                    uint edims = min(dim_group_pages[dg_extra_idx].active_dims, DIM_TILE);
                    for (uint d = 0u; d < edims; ++d) {
                        float diff = z_pred[d] - dim_group_pages[dg_extra_idx].coords[sl][d];
                        d2 += 0.5f * diff * diff;
                    }
                }
                lane_min_dist2 = min(lane_min_dist2, d2);
                float aff = exp(-d2 / denom);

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

    float global_min_dist2 = simd_min(lane_min_dist2);
    float global_min_dist = (global_min_dist2 < 1e29f) ? sqrt(global_min_dist2) : 9.99f;

    const uint scratch_idx = act_h.page_idx * ACT_PAGE_CAP + act_h.slot_idx;
    if (lane == 0u) {
        geom_scratch[scratch_idx].found_count = 0u;
        geom_scratch[scratch_idx].min_dist = global_min_dist;
        geom_scratch[scratch_idx].p_mode1 = 0.5f;
        for (uint o = 0u; o < D_OUT_V2; ++o) {
            geom_scratch[scratch_idx].y_mode1[o] = 0.0f;
            geom_scratch[scratch_idx].y_mode2[o] = 0.0f;
        }
    }

    uint cursor_k = 0u;
    for (uint out_k = 0u; out_k < k_target; ++out_k) {
        float best_l_aff = top_aff[cursor_k];
        float round_max_aff = simd_max(best_l_aff);
        if (round_max_aff <= 0.0f) break;

        bool is_winner_candidate = (best_l_aff == round_max_aff);
        uint winner_lane = simd_min(is_winner_candidate ? lane : 0xFFFFu);

        if (lane == winner_lane && simd_idx < 64u) {
            tg_cand_aff[simd_idx] = top_aff[cursor_k];
            tg_cand_id[simd_idx]  = top_ids[cursor_k];
            tg_cand_pg[simd_idx]  = top_pgs[cursor_k];
            tg_cand_sl[simd_idx]  = top_sls[cursor_k];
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

    if (lane == 0u) {
        // Preserve unmatched geometry: NO forced nearest-node snapping when beyond geom_unrepresented_thresh!
        const bool matched = (geom_scratch[scratch_idx].found_count > 0u) &&
                             (global_min_dist <= cfg.geom_unrepresented_thresh);
        const ulong resolved_nid = matched ? geom_scratch[scratch_idx].node_ids[0] : 0ul;

        // Update open PendingPrediction z_pred & target_node_id (only when matched & WFLAG_RESOLVE_HEAD)
        for (uint pi = 0u; pi < params.max_pending_preds; ++pi) {
            if (pending_preds[pi].valid != 0u && pending_preds[pi].consumed == 0u &&
                pending_preds[pi].pred_act_id == act_h.logical_id) {
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    pending_preds[pi].z_pred[d] = z_pred[d];
                }
                if (matched && (w.flags & WFLAG_RESOLVE_HEAD) != 0u) {
                    pending_preds[pi].target_node_id = resolved_nid;
                }
                break;
            }
        }

        // Mark STAGE_GEOM_DONE and enqueue dependent OP_HIST_ATTN_DEREF (stage_phase = 1)
        device atomic_uint* sm_ptr = reinterpret_cast<device atomic_uint*>(
            &act_pages[act_h.page_idx].stage_completed_mask[act_h.slot_idx]);
        atomic_fetch_or_explicit(sm_ptr, STAGE_GEOM_DONE, memory_order_relaxed);

        WorkItem wh;
        wh.op_type = OP_HIST_ATTN_DEREF;
        wh.dim_group_id = w.dim_group_id;
        wh.segment_id = seg_id;
        wh.region_id = reg_id;
        wh._pad0 = 0u;
        wh.traj_logical_id = w.traj_logical_id;
        wh.act_logical_id = act_h.logical_id;
        wh.node_logical_id = (resolved_nid != 0ul) ? resolved_nid : src_nid;
        wh.dep_act_id = act_h.logical_id;
        wh.dep_stage_required = STAGE_GEOM_DONE;
        wh.expected_traj_gen = w.expected_traj_gen;
        wh.stage_phase = 1u;
        wh._pad_phase = 0u;
        wh.event_correlation_id = w.event_correlation_id;
        wh.ready_time_bits = params.now_time_bits;
        wh.expire_time_bits = f64_add_f32_to_bits(params.now_time_bits, 25.0f);
        wh.priority = sc_clampf(w.priority + 0.05f, 0.1f, 1.0f);
        wh.prob_env = w.prob_env;
        wh.is_rare_protected = w.is_rare_protected;
        wh.horizon_step = w.horizon_step;
        wh.flags = 0u;
        wh._pad1 = 0u;
        sc_enqueue_next_work(params, rt_state, work_in, wh);

        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        uint eff_freeze = reg.freeze_mask | cfg.global_freeze_mask;
        if (!matched && (eff_freeze & FREEZE_MORPHO_TOPO) == 0u) {
            MorphoProposal prop;
            prop.kind = MORPHO_SPROUT_SHADOW;
            prop.has_ctx = (act_pages[act_h.page_idx].flags[act_h.slot_idx] & ACT_FLAG_HAS_CTX) ? 1u : 0u;
            prop.dim_group_id = w.dim_group_id;
            prop.segment_id = seg_id;
            prop.region_id = reg_id;
            prop._pad0 = 0u;
            prop.primary_node_id = (geom_scratch[scratch_idx].found_count > 0u)
                                       ? geom_scratch[scratch_idx].node_ids[0]
                                       : 0ul;
            prop.secondary_node_id = 0ul;
            prop.trigger_act_id = act_h.logical_id;
            prop.score = sc_clampf(global_min_dist - cfg.geom_unrepresented_thresh + 0.25f, 0.10f, 2.0f);
            for (uint d = 0u; d < DIM_TILE; ++d) prop.z_target[d] = z_pred[d];
            for (uint d = 0u; d < D_OBS_V2; ++d) prop.x_proto[d] = act_pages[act_h.page_idx].x_obs[act_h.slot_idx][d];
            for (uint d = 0u; d < D_CTX_V2; ++d) prop.c_proto[d] = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];
            for (uint d = 0u; d < D_OUT_V2; ++d) prop.y_target[d] = act_pages[act_h.page_idx].y_pred[act_h.slot_idx][d];
            prop.consequence_mag = act_pages[act_h.page_idx].consequence_mag[act_h.slot_idx];
            sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, prop);
            atomic_fetch_add_explicit(&rt_state->stat_geom_gap_triggers, 1u, memory_order_relaxed);
        }
    }
}

kernel void k_metal_geom_predict_resolve(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device const NodePage*        node_pages     [[buffer(3)]],
    device ActivationPage*        act_pages      [[buffer(4)]],
    device const TrajectoryPage*  traj_pages     [[buffer(5)]],
    device const EdgePage*        edge_pages     [[buffer(6)]],
    device const DimGroupPage*    dim_group_pages [[buffer(7)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device const IdMapEntry*      traj_id_map    [[buffer(10)]],
    device const RegionV2*        regions        [[buffer(12)]],
    device const PhysicalSegmentV2* segments     [[buffer(13)]],
    device WorkItem*              work_in        [[buffer(15)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    device GeomResolveScratch*    geom_scratch   [[buffer(18)]],
    device MorphoProposal*        morpho_proposals [[buffer(19)]],
    device PendingPrediction*     pending_preds  [[buffer(23)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_w                                  [[threads_per_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    threadgroup float tg_cand_aff[64];
    threadgroup ulong tg_cand_id[64];
    threadgroup uint  tg_cand_pg[64];
    threadgroup uint  tg_cand_sl[64];

    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint ph = min(params.batch_header.stage_phase, MAX_STAGE_PHASES - 1u);
    const uint b_slot = (ph * OP_COUNT + uint(params.batch_header.op_type)) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    if (cfg.deterministic_reduction != 0u) {
        if (tg_id != 0u || simd_idx != 0u) return;
        for (uint it = 0u; it < hdr.item_count; ++it) {
            sc_item_geom_predict_resolve(
                params, cfg, rt_state, node_pages, act_pages, traj_pages, edge_pages,
                dim_group_pages, act_id_map, traj_id_map, regions, segments, work_in,
                work_out, geom_scratch, morpho_proposals, pending_preds,
                tg_cand_aff, tg_cand_id, tg_cand_pg, tg_cand_sl,
                hdr, it, lane, simd_w, simd_idx);
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;
    sc_item_geom_predict_resolve(
        params, cfg, rt_state, node_pages, act_pages, traj_pages, edge_pages,
        dim_group_pages, act_id_map, traj_id_map, regions, segments, work_in,
        work_out, geom_scratch, morpho_proposals, pending_preds,
        tg_cand_aff, tg_cand_id, tg_cand_pg, tg_cand_sl,
        hdr, item_local_idx, lane, simd_w, simd_idx);
}

// ============================================================================
// KERNEL 3: k_metal_hist_attn_deref
// ============================================================================
// Uses visit-specific ActivationPage fragments (h_carry, m_snap), relative
// causal distance (head_depth - hist_depth), bimodal (y_mode1, y_mode2,
// p_mode1), SlowManifoldV2 readout, and ColdSummaryPage lookup when hot hits < 3!
// ============================================================================
inline void sc_item_hist_attn_deref(
    constant MetalDispatchParams& params,
    constant ContinuumConfigV2&   cfg,
    device MetalRuntimeState*     rt_state,
    device const NodePage*        node_pages,
    device ActivationPage*        act_pages,
    device TrajectoryPage*        traj_pages,
    device const EdgePage*        edge_pages,
    device const IdMapEntry*      node_id_map,
    device const IdMapEntry*      act_id_map,
    device const IdMapEntry*      traj_id_map,
    device const RegionV2*        regions,
    device const PhysicalSegmentV2* segments,
    device WorkItem*              work_in,
    device const WorkItem*        work_out,
    device GeomResolveScratch*    geom_scratch,
    device const ColdSummaryPage* cold_pages,
    device PendingPrediction*     pending_preds,
    device const SlowManifoldV2*  slow_manifold,
    device BimodalReadout*        readouts,
    WorkBatchHeader               hdr,
    uint                          item_local_idx,
    uint                          lane,
    uint                          simd_w)
{
    const WorkItem w = work_out[hdr.item_offset + item_local_idx];
    const uint act_pg_lim = max(params.act_page_count, params.max_act_pages);
    const uint traj_pg_lim = max(params.traj_page_count, params.max_traj_pages);

    Handle64 act_h, traj_h;
    if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.act_logical_id, act_h)) return;
    if (act_h.page_idx >= act_pg_lim || act_h.slot_idx >= ACT_PAGE_CAP) return;
    if ((act_pages[act_h.page_idx].generation[act_h.slot_idx] & 0x7FFFFFFFu) != act_h.generation) return;

    bool has_traj = sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, traj_h) &&
                    (traj_h.page_idx < traj_pg_lim) &&
                    (traj_h.slot_idx < TRAJ_PAGE_CAP) &&
                    (traj_pages[traj_h.page_idx].generation[traj_h.slot_idx] == traj_h.generation) &&
                    (w.expected_traj_gen == 0u || traj_pages[traj_h.page_idx].generation[traj_h.slot_idx] == w.expected_traj_gen);

    const ulong cur_root_act = has_traj ? traj_pages[traj_h.page_idx].root_act_id[traj_h.slot_idx] : 0ul;
    const ulong cur_branch_act = has_traj ? traj_pages[traj_h.page_idx].branched_from_act_id[traj_h.slot_idx] : 0ul;
    const float cur_tau = max(has_traj ? traj_pages[traj_h.page_idx].temporal_tau[traj_h.slot_idx] : 20.0f, 0.5f)
                          * cfg.temporal_decay_scale;
    const float cur_lam = max(has_traj ? traj_pages[traj_h.page_idx].depth_lambda[traj_h.slot_idx] : 6.0f, 0.5f);

    const uint reg_id = min(w.region_id, MAX_REGIONS_V2 - 1u);
    RegionV2 reg = regions[reg_id];

    const uint scratch_idx = act_h.page_idx * ACT_PAGE_CAP + act_h.slot_idx;
    GeomResolveScratch gs = geom_scratch[scratch_idx];
    const uint k_found = min(gs.found_count, MAX_TOPK_RESOLVE);

    float accum_y1[D_OUT_V2];
    float accum_y2[D_OUT_V2];
    float accum_proto_y[D_OUT_V2];
    float accum_h_hist[D_CARRY_V2];
    for (uint d = 0u; d < D_OUT_V2; ++d) {
        accum_y1[d] = 0.0f;
        accum_y2[d] = 0.0f;
        accum_proto_y[d] = 0.0f;
        accum_h_hist[d] = 0.0f;
    }
    float sum_w1 = 0.0f;
    float sum_w2 = 0.0f;
    float sum_w2_sq = 0.0f;
    float sum_proto_w = 0.0f;
    float sum_cross_w = 0.0f;
    uint  cross_hits = 0u;
    uint  hot_hits = 0u;

    // Visit-specific ActivationPage fragments (h_carry, m_snap, z_geom, causal_depth)
    float cur_h[D_CARRY_V2];
    float cur_h_norm_sq = 0.0f;
    for (uint d = 0u; d < D_CARRY_V2; ++d) {
        float hv = act_pages[act_h.page_idx].h_carry[act_h.slot_idx][d];
        cur_h[d] = hv;
        cur_h_norm_sq += hv * hv;
    }
    float cur_m[D_MOD_V2];
    for (uint d = 0u; d < D_MOD_V2; ++d) {
        cur_m[d] = act_pages[act_h.page_idx].m_snap[act_h.slot_idx][d];
    }
    float cur_z[DIM_TILE];
    for (uint d = 0u; d < DIM_TILE; ++d) {
        cur_z[d] = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
    }
    const uint  head_depth = act_pages[act_h.page_idx].causal_depth[act_h.slot_idx];
    const ulong act_time_bits = act_pages[act_h.page_idx].native_time_bits[act_h.slot_idx];
    const float denom = max(2.0f * cfg.spatial_sigma * cfg.spatial_sigma, 1e-4f);

    float primary_proto[D_OUT_V2];
    float primary_proto_nsq = 0.0f;
    if (k_found > 0u && gs.node_pages[0] < params.node_page_count && gs.node_slots[0] < NODE_PAGE_CAP) {
        for (uint o = 0u; o < D_OUT_V2; ++o) {
            float pv = node_pages[gs.node_pages[0]].y_proto[gs.node_slots[0]][o];
            primary_proto[o] = pv;
            primary_proto_nsq += pv * pv;
        }
    } else {
        for (uint o = 0u; o < D_OUT_V2; ++o) {
            primary_proto[o] = 0.0f;
        }
    }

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

        uint local_shared_hits = 0u;
        for (uint r = lane; r < r_cnt; r += simd_w) {
            uint ring_pos = (r_head + NODE_REF_RING - 1u - r) % NODE_REF_RING;
            NodeRefSlot ref = node_pages[npg].hist_refs[nsl][ring_pos];
            if (ref.act_logical_id == 0ul || ref.act_logical_id == act_h.logical_id) continue;
            if (ref.traj_logical_id != 0ul && ref.traj_logical_id != w.traj_logical_id) {
                Handle64 h_traj;
                if (sc_idmap_lookup(traj_id_map, params.traj_map_mask, ref.traj_logical_id, h_traj) &&
                    h_traj.page_idx < traj_pg_lim && h_traj.slot_idx < TRAJ_PAGE_CAP) {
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

        for (uint r = lane; r < r_cnt; r += simd_w) {
            uint ring_pos = (r_head + NODE_REF_RING - 1u - r) % NODE_REF_RING;
            NodeRefSlot ref = node_pages[npg].hist_refs[nsl][ring_pos];
            if (ref.act_logical_id == 0ul || ref.act_logical_id == act_h.logical_id) continue;
            if (ref.act_page_idx >= act_pg_lim || ref.act_slot_idx >= ACT_PAGE_CAP) continue;
            if ((act_pages[ref.act_page_idx].generation[ref.act_slot_idx] & 0x7FFFFFFFu) != ref.act_generation) continue;
            if (act_pages[ref.act_page_idx].is_imagined_page != 0u) continue; // Only grounded history!

            Handle64 rth;
            bool has_rtraj = (ref.traj_logical_id != 0ul) &&
                             sc_idmap_lookup(traj_id_map, params.traj_map_mask, ref.traj_logical_id, rth) &&
                             (rth.page_idx < traj_pg_lim) && (rth.slot_idx < TRAJ_PAGE_CAP) &&
                             (traj_pages[rth.page_idx].generation[rth.slot_idx] == rth.generation);

            // Visit-specific carried context (h_carry + traj carried_ctx)
            float ref_h[D_CARRY_V2];
            float dot_h = 0.0f;
            float ref_h_nsq = 0.0f;
            for (uint d = 0u; d < D_CARRY_V2; ++d) {
                float rh = act_pages[ref.act_page_idx].h_carry[ref.act_slot_idx][d];
                if (has_rtraj) {
                    rh = 0.65f * rh + 0.35f * traj_pages[rth.page_idx].carried_ctx[rth.slot_idx][d];
                }
                ref_h[d] = rh;
                dot_h += cur_h[d] * rh;
                ref_h_nsq += rh * rh;
            }
            float ctx_cos = (cur_h_norm_sq > 1e-6f && ref_h_nsq > 1e-6f)
                                ? sc_clampf(dot_h * rsqrt(cur_h_norm_sq * ref_h_nsq), -1.0f, 1.0f)
                                : 0.0f;

            // Visit-specific modulation match (m_snap L1)
            float m_l1 = 0.0f;
            for (uint d = 0u; d < D_MOD_V2; ++d) {
                m_l1 += abs(cur_m[d] - act_pages[ref.act_page_idx].m_snap[ref.act_slot_idx][d]);
            }
            float mod_match = 1.0f - sc_clampf(m_l1 / float(D_MOD_V2), 0.0f, 1.0f);

            float gd2 = 0.0f;
            for (uint d = 0u; d < DIM_TILE; ++d) {
                float gd = cur_z[d] - act_pages[ref.act_page_idx].z_geom[ref.act_slot_idx][d];
                gd2 += gd * gd;
            }
            float g_aff = exp(-gd2 / denom);

            float dt = max(f64_diff_to_f32(act_time_bits,
                                           act_pages[ref.act_page_idx].native_time_bits[ref.act_slot_idx]),
                           0.0f);
            // Relative causal distance (head_depth - hist_depth)
            uint hist_depth = act_pages[ref.act_page_idx].causal_depth[ref.act_slot_idx];
            float rel_depth = float((head_depth >= hist_depth) ? (head_depth - hist_depth) : 1u);
            float sal_ovr = sc_clampf(act_pages[ref.act_page_idx].m_snap[ref.act_slot_idx][MOD_SALIENCE], 0.0f, 1.0f);
            float r_tau = has_rtraj ? max(traj_pages[rth.page_idx].temporal_tau[rth.slot_idx], 0.5f) * cfg.temporal_decay_scale : cur_tau;
            float r_lam = has_rtraj ? max(traj_pages[rth.page_idx].depth_lambda[rth.slot_idx], 0.5f) : cur_lam;
            float t_decay = sc_temporal_depth_weight(dt, rel_depth, r_tau, r_lam, sal_ovr);
            float credit = act_pages[ref.act_page_idx].credit_weight[ref.act_slot_idx];

            bool is_cross_traj = (ref.traj_logical_id != 0ul && ref.traj_logical_id != w.traj_logical_id);
            float w_factor = sc_corr_aware_factor_weight(
                g_aff * node_aff, ctx_cos, mod_match, t_decay, credit,
                is_cross_traj ? total_shared_hits : 0u);

            if (w_factor > 1e-5f) {
                hot_hits++;
                bool ref_has_out = (act_pages[ref.act_page_idx].flags[ref.act_slot_idx] & ACT_FLAG_HAS_OUT) != 0u;
                float y_ref[D_OUT_V2];
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    y_ref[d] = ref_has_out ? act_pages[ref.act_page_idx].y_outcome[ref.act_slot_idx][d]
                                           : act_pages[ref.act_page_idx].y_pred[ref.act_slot_idx][d];
                }
                if (!ref_has_out && act_pages[ref.act_page_idx].causal_succ_count[ref.act_slot_idx] > 0u) {
                    Handle64 sh_succ;
                    ulong succ_id = act_pages[ref.act_page_idx].causal_succ_ids[ref.act_slot_idx][0];
                    if (sc_idmap_lookup(act_id_map, params.act_map_mask, succ_id, sh_succ) &&
                        sh_succ.page_idx < act_pg_lim && sh_succ.slot_idx < ACT_PAGE_CAP &&
                        (act_pages[sh_succ.page_idx].flags[sh_succ.slot_idx] & ACT_FLAG_HAS_OUT) != 0u) {
                        for (uint d = 0u; d < D_OUT_V2; ++d) {
                            y_ref[d] = 0.6f * y_ref[d] + 0.4f * act_pages[sh_succ.page_idx].y_outcome[sh_succ.slot_idx][d];
                        }
                    }
                }

                // Bimodal mode assignment against node primary y_proto
                float ydot = 0.0f, y_nsq = 0.0f;
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    ydot += y_ref[d] * primary_proto[d];
                    y_nsq += y_ref[d] * y_ref[d];
                }
                float ycos = (y_nsq > 1e-6f && primary_proto_nsq > 1e-6f)
                                 ? (ydot * rsqrt(y_nsq * primary_proto_nsq))
                                 : 1.0f;
                bool is_mode1 = (ycos >= 0.25f);
                if (is_mode1) {
                    sum_w1 += w_factor;
                    for (uint d = 0u; d < D_OUT_V2; ++d) accum_y1[d] += w_factor * y_ref[d];
                } else {
                    sum_w2 += w_factor;
                    for (uint d = 0u; d < D_OUT_V2; ++d) accum_y2[d] += w_factor * y_ref[d];
                }
                sum_w2_sq += w_factor * w_factor;
                for (uint d = 0u; d < D_CARRY_V2; ++d) accum_h_hist[d] += w_factor * ref_h[d];
                if (is_cross_traj) {
                    sum_cross_w += w_factor;
                    cross_hits++;
                }
            }
        }
    }

    uint tot_hot_hits = simd_sum(hot_hits);
    uint cold_hits = 0u;

    // ColdSummaryPage fallback lookup when hot hits < 3!
    if (tot_hot_hits < 3u && params.cold_page_count > 0u) {
        for (uint cp_idx = 0u; cp_idx < params.cold_page_count; ++cp_idx) {
            uint cnt = min(cold_pages[cp_idx].count, COLD_PAGE_CAP);
            for (uint cs = lane; cs < cnt; cs += simd_w) {
                ulong c_aid = cold_pages[cp_idx].act_logical_id[cs];
                if (c_aid == 0ul || c_aid == act_h.logical_id) continue;
                float gd2 = 0.0f;
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    float gd = cur_z[d] - cold_pages[cp_idx].z_geom[cs][d];
                    gd2 += gd * gd;
                }
                float g_aff = exp(-gd2 / denom);
                float m_l1 = 0.0f;
                for (uint d = 0u; d < D_MOD_V2; ++d) {
                    m_l1 += abs(cur_m[d] - cold_pages[cp_idx].m_snap[cs][d]);
                }
                float mod_match = 1.0f - sc_clampf(m_l1 / float(D_MOD_V2), 0.0f, 1.0f);
                float dt = max(f64_diff_to_f32(act_time_bits, cold_pages[cp_idx].native_time_bits[cs]), 0.0f);
                float t_decay = sc_temporal_depth_weight(
                    dt, float(head_depth + 1u), cur_tau, cur_lam,
                    sc_clampf(cold_pages[cp_idx].consequence_mag[cs], 0.0f, 1.0f));
                float w_cold = sc_corr_aware_factor_weight(
                    g_aff, 0.2f, mod_match, t_decay, cold_pages[cp_idx].credit_weight[cs], 0u);
                if (w_cold > 1e-5f) {
                    cold_hits++;
                    float ydot = 0.0f, y_nsq = 0.0f;
                    for (uint d = 0u; d < D_OUT_V2; ++d) {
                        float yo = cold_pages[cp_idx].y_outcome[cs][d];
                        ydot += yo * primary_proto[d];
                        y_nsq += yo * yo;
                    }
                    float ycos = (y_nsq > 1e-6f && primary_proto_nsq > 1e-6f)
                                     ? (ydot * rsqrt(y_nsq * primary_proto_nsq))
                                     : 1.0f;
                    if (ycos >= 0.25f) {
                        sum_w1 += w_cold;
                        for (uint d = 0u; d < D_OUT_V2; ++d) accum_y1[d] += w_cold * cold_pages[cp_idx].y_outcome[cs][d];
                    } else {
                        sum_w2 += w_cold;
                        for (uint d = 0u; d < D_OUT_V2; ++d) accum_y2[d] += w_cold * cold_pages[cp_idx].y_outcome[cs][d];
                    }
                    sum_w2_sq += w_cold * w_cold;
                }
            }
        }
    }

    float tot_w1      = simd_sum(sum_w1);
    float tot_w2      = simd_sum(sum_w2);
    float tot_hist_w  = tot_w1 + tot_w2;
    float tot_w2_sq   = simd_sum(sum_w2_sq);
    float tot_proto_w = simd_sum(sum_proto_w);
    float tot_cross_w = simd_sum(sum_cross_w);
    uint  tot_cross_h = simd_sum(cross_hits);
    uint  tot_cold_h  = simd_sum(cold_hits);

    float y1_red[D_OUT_V2];
    float y2_red[D_OUT_V2];
    float yp_red[D_OUT_V2];
    float hh_red[D_CARRY_V2];
    for (uint d = 0u; d < D_OUT_V2; ++d) {
        y1_red[d] = simd_sum(accum_y1[d]);
        y2_red[d] = simd_sum(accum_y2[d]);
        yp_red[d] = simd_sum(accum_proto_y[d]);
    }
    for (uint d = 0u; d < D_CARRY_V2; ++d) {
        hh_red[d] = simd_sum(accum_h_hist[d]);
    }

    if (lane == 0u) {
        // Determine resolved node strictly honoring geom_unrepresented_thresh (matches CPU/CUDA)
        bool has_node = false;
        uint res_npg = INVALID_U32;
        uint res_nsl = INVALID_U32;
        ulong res_nid = 0ul;
        Handle64 res_nh;
        if (w.node_logical_id != 0ul &&
            sc_resolve_node_handle(node_pages, params.node_page_count,
                                   node_id_map, params.node_map_mask, w.node_logical_id, res_nh)) {
            has_node = true;
            res_npg = res_nh.page_idx;
            res_nsl = res_nh.slot_idx;
            res_nid = res_nh.logical_id;
        } else {
            ulong orig_nid = act_pages[act_h.page_idx].orig_node_logical_id[act_h.slot_idx];
            if (orig_nid != 0ul &&
                sc_resolve_node_handle(node_pages, params.node_page_count,
                                       node_id_map, params.node_map_mask, orig_nid, res_nh)) {
                has_node = true;
                res_npg = res_nh.page_idx;
                res_nsl = res_nh.slot_idx;
                res_nid = res_nh.logical_id;
            } else if (k_found > 0u && gs.min_dist <= cfg.geom_unrepresented_thresh &&
                       gs.node_pages[0] < params.node_page_count && gs.node_slots[0] < NODE_PAGE_CAP) {
                has_node = true;
                res_npg = gs.node_pages[0];
                res_nsl = gs.node_slots[0];
                res_nid = gs.node_ids[0];
            }
        }

        // Canonical local Oja subspace + SlowManifoldV2 prior (matches CPU/CUDA)
        float x_obs_loc[D_OBS_V2];
        float c_obs_loc[D_CTX_V2];
        for (uint d = 0u; d < D_OBS_V2; ++d) x_obs_loc[d] = act_pages[act_h.page_idx].x_obs[act_h.slot_idx][d];
        for (uint d = 0u; d < D_CTX_V2; ++d) c_obs_loc[d] = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];

        float y_local[D_OUT_V2];
        for (uint d = 0u; d < D_OUT_V2; ++d) y_local[d] = 0.0f;
        if (has_node) {
            sc_node_local_predict(node_pages[res_npg], res_nsl, x_obs_loc, y_local);
        }
        float y_sm[D_OUT_V2];
        sc_canon_slow_manifold_eval(*slow_manifold, x_obs_loc, c_obs_loc, y_sm);
        float slow_w = (slow_manifold->step_count > 0ul)
                           ? sc_clampf(0.12f + 0.33f * slow_manifold->maturity, 0.0f, 0.45f)
                           : 0.0f;

        float y_prior[D_OUT_V2];
        float yp_n2 = 0.0f;
        for (uint d = 0u; d < D_OUT_V2; ++d) {
            float v = has_node ? ((1.0f - slow_w) * y_local[d] + slow_w * y_sm[d]) : y_sm[d];
            y_prior[d] = v;
            yp_n2 += v * v;
        }
        if (yp_n2 > 1e-10f) {
            float inv_p = rsqrt(yp_n2);
            for (uint d = 0u; d < D_OUT_V2; ++d) y_prior[d] *= inv_p;
        }

        float y_mode1[D_OUT_V2];
        float y_mode2[D_OUT_V2];
        float p_m1 = 1.0f;
        if (tot_hist_w > 1e-5f) {
            float c1_w = tot_w1;
            float c2_w = tot_w2;
            float y_c1[D_OUT_V2];
            float y_c2[D_OUT_V2];
            for (uint d = 0u; d < D_OUT_V2; ++d) { y_c1[d] = 0.0f; y_c2[d] = 0.0f; }
            if (c1_w > 1e-6f) {
                float n2 = 0.0f;
                float inv1 = 1.0f / c1_w;
                for (uint d = 0u; d < D_OUT_V2; ++d) { y_c1[d] = y1_red[d] * inv1; n2 += y_c1[d] * y_c1[d]; }
                if (n2 > 1e-10f) { float in = rsqrt(n2); for (uint d = 0u; d < D_OUT_V2; ++d) y_c1[d] *= in; }
            }
            if (c2_w > 1e-6f) {
                float n2 = 0.0f;
                float inv2 = 1.0f / c2_w;
                for (uint d = 0u; d < D_OUT_V2; ++d) { y_c2[d] = y2_red[d] * inv2; n2 += y_c2[d] * y_c2[d]; }
                if (n2 > 1e-10f) { float in = rsqrt(n2); for (uint d = 0u; d < D_OUT_V2; ++d) y_c2[d] *= in; }
            }
            if (c2_w > c1_w && c2_w > 1e-6f) {
                float tw = c1_w; c1_w = c2_w; c2_w = tw;
                for (uint d = 0u; d < D_OUT_V2; ++d) { float tv = y_c1[d]; y_c1[d] = y_c2[d]; y_c2[d] = tv; }
            }
            float gate = tot_hist_w / (0.65f + tot_hist_w);
            float y_norm_sq = 0.0f;
            for (uint d = 0u; d < D_OUT_V2; ++d) {
                y_mode1[d] = (1.0f - gate) * y_prior[d] + gate * y_c1[d];
                y_norm_sq += y_mode1[d] * y_mode1[d];
            }
            if (y_norm_sq > 1e-10f) {
                float inv_yn = rsqrt(y_norm_sq);
                for (uint d = 0u; d < D_OUT_V2; ++d) y_mode1[d] *= inv_yn;
            }
            if (c2_w > 1e-5f) {
                float m2n = 0.0f;
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    y_mode2[d] = (1.0f - 0.35f * gate) * y_c2[d] + (0.35f * gate) * y_prior[d];
                    m2n += y_mode2[d] * y_mode2[d];
                }
                if (m2n > 1e-10f) { float in = rsqrt(m2n); for (uint d = 0u; d < D_OUT_V2; ++d) y_mode2[d] *= in; }
                p_m1 = sc_clampf(c1_w / (c1_w + c2_w), 0.50f, 0.96f);
            } else if (has_node && node_pages[res_npg].alt_weight[res_nsl] > 0.05f) {
                float m2n = 0.0f;
                for (uint d = 0u; d < D_OUT_V2; ++d) { y_mode2[d] = node_pages[res_npg].y_alt[res_nsl][d]; m2n += y_mode2[d] * y_mode2[d]; }
                if (m2n > 1e-10f) { float in = rsqrt(m2n); for (uint d = 0u; d < D_OUT_V2; ++d) y_mode2[d] *= in; }
                p_m1 = sc_clampf(1.0f - node_pages[res_npg].alt_weight[res_nsl], 0.52f, 0.96f);
            } else {
                for (uint d = 0u; d < D_OUT_V2; ++d) y_mode2[d] = y_mode1[d];
                p_m1 = 1.0f;
            }
        } else {
            for (uint d = 0u; d < D_OUT_V2; ++d) y_mode1[d] = y_prior[d];
            if (has_node && node_pages[res_npg].alt_weight[res_nsl] > 0.05f) {
                float m2n = 0.0f;
                for (uint d = 0u; d < D_OUT_V2; ++d) { y_mode2[d] = node_pages[res_npg].y_alt[res_nsl][d]; m2n += y_mode2[d] * y_mode2[d]; }
                if (m2n > 1e-10f) { float in = rsqrt(m2n); for (uint d = 0u; d < D_OUT_V2; ++d) y_mode2[d] *= in; }
                p_m1 = sc_clampf(1.0f - node_pages[res_npg].alt_weight[res_nsl], 0.52f, 0.96f);
            } else {
                for (uint d = 0u; d < D_OUT_V2; ++d) y_mode2[d] = y_mode1[d];
                p_m1 = 1.0f;
            }
        }
        (void)tot_proto_w; (void)yp_red;

        geom_scratch[scratch_idx].p_mode1 = p_m1;
        for (uint d = 0u; d < D_OUT_V2; ++d) {
            geom_scratch[scratch_idx].y_mode1[d] = y_mode1[d];
            geom_scratch[scratch_idx].y_mode2[d] = y_mode2[d];
            act_pages[act_h.page_idx].y_pred[act_h.slot_idx][d] = y_mode1[d];
            if (has_traj) {
                traj_pages[traj_h.page_idx].last_y_pred[traj_h.slot_idx][d] = y_mode1[d];
            }
        }

        float eff_samples = (tot_w2_sq > 1e-8f) ? ((tot_hist_w * tot_hist_w) / tot_w2_sq) : 0.0f;
        float node_err = has_node ? node_pages[res_npg].err_ema[res_nsl] : 0.45f;
        float p_env = sc_clampf(
            (0.25f + 0.55f * (eff_samples / (2.0f + eff_samples))) * (1.0f - 0.5f * sc_clampf(node_err, 0.0f, 1.0f)),
            0.05f, 0.96f);
        float confidence = sc_clampf(p_env * (0.45f + 0.55f * p_m1), 0.04f, 0.96f);
        float unc = sc_clampf(1.0f - confidence, 0.04f, 0.95f);
        float prio = sc_exploration_priority(
            0.0f,
            unc,
            cur_m[MOD_SURPRISE],
            cur_m[MOD_SALIENCE],
            cur_m[MOD_HABITUATION]);
        act_pages[act_h.page_idx].uncertainty[act_h.slot_idx] = unc;
        act_pages[act_h.page_idx].prob_env[act_h.slot_idx] = p_env;
        act_pages[act_h.page_idx].priority[act_h.slot_idx] = prio;
        if (has_traj) {
            traj_pages[traj_h.page_idx].uncertainty[traj_h.slot_idx] = unc;
            traj_pages[traj_h.page_idx].prob_env[traj_h.slot_idx] = p_env;
            traj_pages[traj_h.page_idx].priority[traj_h.slot_idx] = prio;
            if (tot_hist_w > 1e-5f) {
                float inv_hw = 1.0f / tot_hist_w;
                for (uint d = 0u; d < D_CARRY_V2; ++d) {
                    traj_pages[traj_h.page_idx].carried_ctx[traj_h.slot_idx][d] =
                        0.80f * traj_pages[traj_h.page_idx].carried_ctx[traj_h.slot_idx][d] +
                        0.20f * (hh_red[d] * inv_hw);
                }
            }
        }

        // Genuine 2-step horizon rollout: second sc_canon_predict_geometry_with_transition + segment-local node/SlowManifold eval
        float y_h2[D_OUT_V2];
        for (uint o = 0u; o < D_OUT_V2; ++o) y_h2[o] = 0.0f;
        uchar has_h2 = 0u;
        {
            float z_p1[DIM_TILE], z_v1[DIM_TILE], c_c2[D_CARRY_V2], mod_v2[D_MOD_V2], law_m2[NUM_LAWS_V2], edge_dz2[DIM_TILE];
            float zp1_n2 = 0.0f;
            for (uint d = 0u; d < DIM_TILE; ++d) {
                float zp1 = act_pages[act_h.page_idx].z_pred_next[act_h.slot_idx][d];
                z_p1[d] = zp1;
                zp1_n2 += zp1 * zp1;
                z_v1[d] = has_traj ? traj_pages[traj_h.page_idx].z_vel[traj_h.slot_idx][d] : (zp1 - cur_z[d]);
                c_c2[d] = cur_h[d];
                edge_dz2[d] = 0.0f;
            }
            if (zp1_n2 > 1e-6f) {
                for (uint m = 0u; m < D_MOD_V2; ++m) mod_v2[m] = cur_m[m];
                for (uint l = 0u; l < NUM_LAWS_V2; ++l) law_m2[l] = reg.law_mix[l];

                ulong step1_nid = has_node ? res_nid : w.node_logical_id;
                float edge_w2 = 0.0f;
                bool has_e2 = sc_find_best_outgoing_edge(edge_pages, params.edge_page_count, step1_nid, 0ul, edge_dz2, edge_w2);
                float z_p2[DIM_TILE];
                sc_canon_predict_geometry_with_transition(
                    z_p1, z_v1, edge_dz2, has_e2, edge_w2, c_c2, mod_v2, law_m2,
                    reg.phase_re, reg.phase_im, z_p2);

                uint best_npg2 = INVALID_U32;
                uint best_nsl2 = INVALID_U32;
                float best_d2 = 1e30f;
                const uint seg_id_h2 = min(w.segment_id, MAX_SEGMENTS_V2 - 1u);
                PhysicalSegmentV2 seg_h2 = segments[seg_id_h2];
                const uint seg_lim_h2 = 1u + min(seg_h2.neighbor_seg_count, 8u);
                for (uint s_i = 0u; s_i < seg_lim_h2; ++s_i) {
                    uint c_sid = (s_i == 0u) ? seg_id_h2 : min(seg_h2.neighbor_segs[s_i - 1u], MAX_SEGMENTS_V2 - 1u);
                    PhysicalSegmentV2 c_seg = segments[c_sid];
                    uint lpc = min(c_seg.local_page_count, 8u);
                    for (uint pi2 = 0u; pi2 < lpc; ++pi2) {
                        uint npg2 = c_seg.local_node_pages[pi2];
                        if (npg2 >= params.node_page_count) continue;
                        for (uint nsl2 = 0u; nsl2 < NODE_PAGE_CAP; ++nsl2) {
                            uchar st2 = node_pages[npg2].status[nsl2];
                            if (st2 != NODE_ACTIVE && st2 != NODE_TENTATIVE_SHADOW && st2 != NODE_PROTECTED_EXCEPTION) continue;
                            if (node_pages[npg2].logical_id[nsl2] == 0ul) continue;
                            float d2 = 0.0f;
                            for (uint d = 0u; d < DIM_TILE; ++d) {
                                float diff = z_p2[d] - node_pages[npg2].embed[nsl2][d];
                                d2 += diff * diff;
                            }
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_npg2 = npg2;
                                best_nsl2 = nsl2;
                            }
                        }
                    }
                }

                if (best_npg2 != INVALID_U32 && sqrt(max(best_d2, 0.0f)) <= cfg.geom_unrepresented_thresh) {
                    sc_node_local_predict(node_pages[best_npg2], best_nsl2, x_obs_loc, y_h2);
                    float h2_nsq = 0.0f;
                    for (uint o = 0u; o < D_OUT_V2; ++o) h2_nsq += y_h2[o] * y_h2[o];
                    if (h2_nsq > 1e-8f) has_h2 = 1u;
                } else {
                    float x2_loc[D_OBS_V2];
                    for (uint i = 0u; i < D_OBS_V2; ++i) {
                        x2_loc[i] = (i < DIM_TILE) ? z_p2[i] : x_obs_loc[i];
                    }
                    sc_canon_slow_manifold_eval(*slow_manifold, x2_loc, c_obs_loc, y_h2);
                    float h2_nsq = 0.0f;
                    for (uint o = 0u; o < D_OUT_V2; ++o) h2_nsq += y_h2[o] * y_h2[o];
                    if (h2_nsq > 1e-8f) has_h2 = 1u;
                }
            }
        }

        // Publish completed prediction into matching open PendingPrediction and commit pred_committed=1
        for (uint pi = 0u; pi < params.max_pending_preds; ++pi) {
            if (pending_preds[pi].valid != 0u && pending_preds[pi].consumed == 0u &&
                pending_preds[pi].pred_act_id == act_h.logical_id) {
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    pending_preds[pi].y_pred[d] = y_mode1[d];
                }
                pending_preds[pi].prob_env = p_env;
                pending_preds[pi].uncertainty = unc;
                if (has_node) pending_preds[pi].target_node_id = res_nid;
                sc_device_mem_fence();
                pending_preds[pi].pred_committed = 1u;
                break;
            }
        }

        // Mark STAGE_HIST_DONE on activation
        device atomic_uint* sm_ptr = reinterpret_cast<device atomic_uint*>(
            &act_pages[act_h.page_idx].stage_completed_mask[act_h.slot_idx]);
        uint prev_sm = atomic_fetch_or_explicit(sm_ptr, STAGE_HIST_DONE, memory_order_relaxed);
        uint cur_sm = prev_sm | STAGE_HIST_DONE;

        // Publish transaction-scoped BimodalReadout ONLY to matching (event_correlation_id, act_logical_id)
        if (w.event_correlation_id != 0ul) {
            for (uint ri = 0u; ri < READOUT_TABLE_CAP; ++ri) {
                if (readouts[ri].status != READOUT_EMPTY &&
                    readouts[ri].event_correlation_id == w.event_correlation_id &&
                    readouts[ri].act_logical_id == act_h.logical_id) {
                    for (uint d = 0u; d < D_OUT_V2; ++d) {
                        readouts[ri].y_mode1[d] = y_mode1[d];
                        readouts[ri].y_mode2[d] = y_mode2[d];
                        readouts[ri].y_horizon2[d] = (has_h2 != 0u) ? y_h2[d] : 0.0f;
                    }
                    readouts[ri].p_mode1 = p_m1;
                    readouts[ri].prob_env = p_env;
                    readouts[ri].confidence = confidence;
                    readouts[ri].uncertainty = unc;
                    readouts[ri].priority = prio;
                    readouts[ri].has_horizon2 = has_h2;
                    readouts[ri].completed_stage = cur_sm;
                    sc_device_mem_fence();
                    readouts[ri].status = READOUT_READY;
                    break;
                }
            }
        }

        // Enqueue dependent OP_FRONTIER_PROPAGATE (stage_phase = 2)
        if (has_traj) {
            WorkItem wp;
            wp.op_type = OP_FRONTIER_PROPAGATE;
            wp.dim_group_id = w.dim_group_id;
            wp.segment_id = w.segment_id;
            wp.region_id = reg_id;
            wp._pad0 = 0u;
            wp.traj_logical_id = w.traj_logical_id;
            wp.act_logical_id = act_h.logical_id;
            wp.node_logical_id = has_node ? res_nid : w.node_logical_id;
            wp.dep_act_id = act_h.logical_id;
            wp.dep_stage_required = STAGE_HIST_DONE;
            wp.expected_traj_gen = traj_pages[traj_h.page_idx].generation[traj_h.slot_idx];
            wp.stage_phase = 2u;
            wp._pad_phase = 0u;
            wp.event_correlation_id = w.event_correlation_id;
            wp.ready_time_bits = params.now_time_bits;
            wp.expire_time_bits = f64_add_f32_to_bits(params.now_time_bits, 30.0f);
            wp.priority = prio;
            wp.prob_env = p_env;
            wp.is_rare_protected = w.is_rare_protected;
            wp.horizon_step = w.horizon_step;
            wp.flags = 0u;
            wp._pad1 = 0u;
            sc_enqueue_next_work(params, rt_state, work_in, wp);
        }

        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        if (tot_cross_h > 0u && tot_cross_w > 1e-4f) {
            atomic_fetch_add_explicit(&rt_state->stat_cross_traj_factors_used,
                                      min(tot_cross_h, cfg.k_deref_trajectories),
                                      memory_order_relaxed);
        }
        if (tot_cold_h > 0u) {
            atomic_fetch_add_explicit(&rt_state->stat_cold_summary_hits, tot_cold_h, memory_order_relaxed);
        }
    }
}

kernel void k_metal_hist_attn_deref(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device const NodePage*        node_pages     [[buffer(3)]],
    device ActivationPage*        act_pages      [[buffer(4)]],
    device TrajectoryPage*        traj_pages     [[buffer(5)]],
    device const EdgePage*        edge_pages     [[buffer(6)]],
    device const IdMapEntry*      node_id_map    [[buffer(8)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device const IdMapEntry*      traj_id_map    [[buffer(10)]],
    device const RegionV2*        regions        [[buffer(12)]],
    device const PhysicalSegmentV2* segments     [[buffer(13)]],
    device WorkItem*              work_in        [[buffer(15)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    device GeomResolveScratch*    geom_scratch   [[buffer(18)]],
    device const ColdSummaryPage* cold_pages     [[buffer(22)]],
    device PendingPrediction*     pending_preds  [[buffer(23)]],
    device const SlowManifoldV2*  slow_manifold  [[buffer(24)]],
    device BimodalReadout*        readouts       [[buffer(26)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_w                                  [[threads_per_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint ph = min(params.batch_header.stage_phase, MAX_STAGE_PHASES - 1u);
    const uint b_slot = (ph * OP_COUNT + uint(params.batch_header.op_type)) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    if (cfg.deterministic_reduction != 0u) {
        if (tg_id != 0u || simd_idx != 0u) return;
        for (uint it = 0u; it < hdr.item_count; ++it) {
            sc_item_hist_attn_deref(
                params, cfg, rt_state, node_pages, act_pages, traj_pages, edge_pages,
                node_id_map, act_id_map, traj_id_map, regions, segments, work_in, work_out, geom_scratch,
                cold_pages, pending_preds, slow_manifold, readouts,
                hdr, it, lane, simd_w);
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;
    sc_item_hist_attn_deref(
        params, cfg, rt_state, node_pages, act_pages, traj_pages, edge_pages,
        node_id_map, act_id_map, traj_id_map, regions, segments, work_in, work_out, geom_scratch,
        cold_pages, pending_preds, slow_manifold, readouts,
        hdr, item_local_idx, lane, simd_w);
}

inline void sc_deliver_segment_message(
    constant MetalDispatchParams& params,
    device MetalRuntimeState* rt_state,
    device TrajectoryPage* traj_pages,
    device const IdMapEntry* traj_id_map,
    device PhysicalSegmentV2* segments,
    device SegmentMessageV2* seg_messages,
    device WorkItem* work_in,
    thread const WorkItem& w,
    uint msg_idx)
{
    SegmentMessageV2 msg = seg_messages[msg_idx];
    if (msg.valid == 0u || f64_diff_to_f32(msg.delivery_time_bits, params.now_time_bits) > 0.0f) {
        return;
    }
    device uchar* valid_ptr = reinterpret_cast<device uchar*>(seg_messages + msg_idx);
    if (!sc_atomic_claim_u8_two(valid_ptr, 0u, 1u, 2u, 0u)) {
        return;
    }
    uint dst = min(msg.dst_seg, MAX_SEGMENTS_V2 - 1u);
    for (uint d = 0u; d < D_CARRY_V2; ++d) {
        sc_atomic_add_float(&segments[dst].inbox_accum[d], msg.weight * msg.payload[d]);
    }
    sc_atomic_add_float(&segments[dst].inbox_energy, msg.weight);
    segments[dst].last_active_time_bits = params.now_time_bits;
    atomic_fetch_add_explicit(&rt_state->stat_seg_msgs_delivered, 1u, memory_order_relaxed);

    uint tgen = 0u;
    if (msg.target_traj_id != 0ul) {
        Handle64 th;
        uint traj_pg_lim = max(params.traj_page_count, params.max_traj_pages);
        if (sc_idmap_lookup(traj_id_map, params.traj_map_mask, msg.target_traj_id, th) &&
            th.page_idx < traj_pg_lim && th.slot_idx < TRAJ_PAGE_CAP &&
            traj_pages[th.page_idx].generation[th.slot_idx] == th.generation) {
            tgen = th.generation;
            float tw = sc_clampf(msg.weight, 0.05f, 0.50f);
            for (uint d = 0u; d < D_CARRY_V2; ++d) {
                traj_pages[th.page_idx].carried_ctx[th.slot_idx][d] =
                    (1.0f - tw) * traj_pages[th.page_idx].carried_ctx[th.slot_idx][d] + tw * msg.payload[d];
            }
            traj_pages[th.page_idx].energy[th.slot_idx] =
                sc_clampf(traj_pages[th.page_idx].energy[th.slot_idx] + 0.15f * msg.weight, 0.0f, 1.0f);
        }
        WorkItem wake;
        wake.op_type = OP_FRONTIER_PROPAGATE;
        wake.dim_group_id = w.dim_group_id;
        wake.segment_id = dst;
        wake.region_id = w.region_id;
        wake._pad0 = 0u;
        wake.traj_logical_id = msg.target_traj_id;
        wake.act_logical_id = msg.src_act_id;
        wake.node_logical_id = 0ul;
        wake.dep_act_id = msg.src_act_id;
        wake.dep_stage_required = STAGE_NONE;
        wake.expected_traj_gen = tgen;
        wake.stage_phase = 2u;
        wake._pad_phase = 0u;
        wake.event_correlation_id = w.event_correlation_id;
        wake.ready_time_bits = params.now_time_bits;
        wake.expire_time_bits = f64_add_f32_to_bits(params.now_time_bits, 30.0f);
        wake.priority = sc_clampf(msg.priority, 0.05f, 1.0f);
        wake.prob_env = w.prob_env;
        wake.is_rare_protected = w.is_rare_protected;
        wake.horizon_step = w.horizon_step;
        wake.flags = 0u;
        wake._pad1 = 0u;
        sc_enqueue_next_work(params, rt_state, work_in, wake);
    }
}

// ============================================================================
// KERNEL 3b: k_metal_segment_msg_deliver (Dedicated Cross-Segment Delivery)
// ============================================================================
kernel void k_metal_segment_msg_deliver(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device TrajectoryPage*        traj_pages     [[buffer(5)]],
    device const IdMapEntry*      traj_id_map    [[buffer(10)]],
    device PhysicalSegmentV2*     segments       [[buffer(13)]],
    device SegmentMessageV2*      seg_messages   [[buffer(14)]],
    device WorkItem*              work_in        [[buffer(15)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    if (lane != 0u) return;

    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint ph = min(params.batch_header.stage_phase, MAX_STAGE_PHASES - 1u);
    const uint b_slot = (ph * OP_COUNT + uint(params.batch_header.op_type)) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    uint it_begin = tg_id * num_simds + simd_idx;
    uint it_end   = (it_begin < hdr.item_count) ? (it_begin + 1u) : it_begin;
    if (cfg.deterministic_reduction != 0u) {
        if (tg_id != 0u || simd_idx != 0u) return;
        it_begin = 0u;
        it_end   = hdr.item_count;
    }

    for (uint item_local_idx = it_begin; item_local_idx < it_end; ++item_local_idx) {
        const WorkItem w = work_out[hdr.item_offset + item_local_idx];
        const uint msg_lim = min(atomic_load_explicit(&rt_state->msg_write_idx, memory_order_relaxed),
                                 params.max_seg_messages);
        if ((w.flags & WFLAG_EXACT_MSG_IDX) != 0u) {
            if (w.act_logical_id < ulong(params.max_seg_messages)) {
                uint msg_idx = uint(w.act_logical_id);
                if (seg_messages[msg_idx].valid != 0u &&
                    f64_diff_to_f32(seg_messages[msg_idx].delivery_time_bits, params.now_time_bits) <= 0.0f) {
                    sc_deliver_segment_message(params, rt_state, traj_pages, traj_id_map,
                                               segments, seg_messages, work_in, w, msg_idx);
                }
            }
        } else {
            for (uint idx = 0u; idx < msg_lim; ++idx) {
                if (seg_messages[idx].valid != 0u &&
                    seg_messages[idx].dst_seg == w.segment_id &&
                    f64_diff_to_f32(seg_messages[idx].delivery_time_bits, params.now_time_bits) <= 0.0f) {
                    sc_deliver_segment_message(params, rt_state, traj_pages, traj_id_map,
                                               segments, seg_messages, work_in, w, idx);
                }
            }
        }
        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// KERNEL 4: k_metal_frontier_propagate_and_fork
// ============================================================================
// Handles `OP_SEGMENT_MSG_DELIVER` and `OP_FRONTIER_PROPAGATE`:
//   - Allocates a REAL first-class Activation in an imagined ActivationPage,
//     inserts into act_id_map, and links causal_succ_ids on parent!
//   - Advances z_head/z_vel via learned directed Edge::delta_z transition.
//   - Schedules next work strictly via sc_canon_next_ready_time (NEVER now!).
//   - Enqueues recurring OP_GEOM_PREDICT_RESOLVE -> OP_HIST_ATTN_DEREF ->
//     OP_FRONTIER_PROPAGATE chain AND OP_WEAK_FORK_EVAL for BOTH ACTIVE and
//     WEAK_SPECULATIVE trajectories!
//   - NEVER increments stat_weak_forks_spawned on MORPHO_SPAWN_EDGE!
// ============================================================================
inline void sc_item_frontier_propagate_and_fork(
    constant MetalDispatchParams& params,
    constant ContinuumConfigV2&   cfg,
    device MetalRuntimeState*     rt_state,
    device ActivationPage*        act_pages,
    device TrajectoryPage*        traj_pages,
    device const EdgePage*        edge_pages,
    device IdMapEntry*            act_id_map,
    device const IdMapEntry*      traj_id_map,
    device const RegionV2*        regions,
    device PhysicalSegmentV2*     segments,
    device SegmentMessageV2*      seg_messages,
    device WorkItem*              work_in,
    device const WorkItem*        work_out,
    device const GeomResolveScratch* geom_scratch,
    device MorphoProposal*        morpho_proposals,
    WorkBatchHeader               hdr,
    uint                          item_local_idx,
    uint                          lane,
    uint                          simd_w)
{
    const WorkItem w = work_out[hdr.item_offset + item_local_idx];
    const ushort op = hdr.op_type;

    if (op == OP_SEGMENT_MSG_DELIVER) {
        if (lane == 0u) {
            if ((w.flags & WFLAG_EXACT_MSG_IDX) != 0u) {
                if (w.act_logical_id < ulong(params.max_seg_messages)) {
                    uint msg_idx = uint(w.act_logical_id);
                    if (seg_messages[msg_idx].valid != 0u &&
                        f64_diff_to_f32(seg_messages[msg_idx].delivery_time_bits, params.now_time_bits) <= 0.0f) {
                        sc_deliver_segment_message(params, rt_state, traj_pages, traj_id_map,
                                                   segments, seg_messages, work_in, w, msg_idx);
                    }
                }
            } else {
                const uint msg_lim = min(atomic_load_explicit(&rt_state->msg_write_idx, memory_order_relaxed),
                                         params.max_seg_messages);
                for (uint idx = 0u; idx < msg_lim; ++idx) {
                    if (seg_messages[idx].valid != 0u &&
                        seg_messages[idx].dst_seg == w.segment_id &&
                        f64_diff_to_f32(seg_messages[idx].delivery_time_bits, params.now_time_bits) <= 0.0f) {
                        sc_deliver_segment_message(params, rt_state, traj_pages, traj_id_map,
                                                   segments, seg_messages, work_in, w, idx);
                    }
                }
            }
            atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        }
        return;
    }

    if (op != OP_FRONTIER_PROPAGATE) return;

    const uint act_pg_lim = max(params.act_page_count, params.max_act_pages);
    const uint traj_pg_lim = max(params.traj_page_count, params.max_traj_pages);

    Handle64 traj_h;
    if (!sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, traj_h)) return;
    if (traj_h.page_idx >= traj_pg_lim || traj_h.slot_idx >= TRAJ_PAGE_CAP) return;
    if (traj_pages[traj_h.page_idx].generation[traj_h.slot_idx] != traj_h.generation) return;
    if (w.expected_traj_gen != 0u && traj_pages[traj_h.page_idx].generation[traj_h.slot_idx] != w.expected_traj_gen) return;

    if (lane == 0u) {
        if (traj_pages[traj_h.page_idx].status[traj_h.slot_idx] == TRAJ_INTERRUPTED) {
            sc_atomic_set_u8(traj_pages[traj_h.page_idx].status, traj_h.slot_idx, TRAJ_ACTIVE);
        }
    }
    simdgroup_barrier(mem_flags::mem_device);

    const uchar cur_status = traj_pages[traj_h.page_idx].status[traj_h.slot_idx];
    if (cur_status != TRAJ_ACTIVE && cur_status != TRAJ_WEAK_SPECULATIVE) return;

    const uint reg_id = min(traj_pages[traj_h.page_idx].primary_region_id[traj_h.slot_idx], MAX_REGIONS_V2 - 1u);
    const uint seg_id = min(traj_pages[traj_h.page_idx].primary_segment_id[traj_h.slot_idx], MAX_SEGMENTS_V2 - 1u);
    PhysicalSegmentV2 seg = segments[seg_id];
    RegionV2 reg = regions[reg_id];
    const uint eff_freeze = reg.freeze_mask | cfg.global_freeze_mask;

    Handle64 prev_ah;
    ulong prev_head_id = traj_pages[traj_h.page_idx].head_act_id[traj_h.slot_idx];
    if (prev_head_id == 0ul) prev_head_id = w.act_logical_id;
    bool has_prev_act = (prev_head_id != 0ul) &&
                        sc_idmap_lookup(act_id_map, params.act_map_mask, prev_head_id, prev_ah) &&
                        (prev_ah.page_idx < act_pg_lim) && (prev_ah.slot_idx < ACT_PAGE_CAP) &&
                        ((act_pages[prev_ah.page_idx].generation[prev_ah.slot_idx] & 0x7FFFFFFFu) == prev_ah.generation);

    ulong prev_node_id = has_prev_act ? act_pages[prev_ah.page_idx].orig_node_logical_id[prev_ah.slot_idx] : w.node_logical_id;
    uint  prev_depth   = has_prev_act ? act_pages[prev_ah.page_idx].causal_depth[prev_ah.slot_idx] : 0u;
    ulong top1_node_id = prev_node_id;
    if (has_prev_act) {
        uint s_idx = prev_ah.page_idx * ACT_PAGE_CAP + prev_ah.slot_idx;
        if (geom_scratch[s_idx].found_count > 0u && geom_scratch[s_idx].node_ids[0] != 0ul) {
            top1_node_id = geom_scratch[s_idx].node_ids[0];
        }
    }

    float z_h[DIM_TILE], z_v[DIM_TILE], c_c[D_CARRY_V2], mod_v[D_MOD_V2], law_m[NUM_LAWS_V2], edge_dz[DIM_TILE];
    for (uint d = 0u; d < DIM_TILE; ++d) {
        z_h[d] = traj_pages[traj_h.page_idx].z_head[traj_h.slot_idx][d];
        z_v[d] = traj_pages[traj_h.page_idx].z_vel[traj_h.slot_idx][d];
        c_c[d] = traj_pages[traj_h.page_idx].carried_ctx[traj_h.slot_idx][d];
        edge_dz[d] = 0.0f;
    }
    for (uint m = 0u; m < D_MOD_V2; ++m) {
        mod_v[m] = 0.5f * (reg.mod_local[m] + traj_pages[traj_h.page_idx].mod_summary[traj_h.slot_idx][m]) *
                   cfg.global_mod_override;
    }
    for (uint l = 0u; l < NUM_LAWS_V2; ++l) law_m[l] = reg.law_mix[l];

    float edge_w = 0.0f;
    bool has_edge = sc_find_best_outgoing_edge(edge_pages, params.edge_page_count, prev_node_id, top1_node_id, edge_dz, edge_w);
    float z_next[DIM_TILE];
    sc_canon_predict_geometry_with_transition(
        z_h, z_v, edge_dz, has_edge, edge_w, c_c, mod_v, law_m, reg.phase_re, reg.phase_im, z_next);

    for (uint d = lane; d < DIM_TILE; d += simd_w) {
        traj_pages[traj_h.page_idx].z_vel[traj_h.slot_idx][d] =
            0.70f * z_v[d] + 0.30f * (z_next[d] - z_h[d]);
        traj_pages[traj_h.page_idx].z_head[traj_h.slot_idx][d] = z_next[d];
    }
    for (uint d = lane; d < D_CARRY_V2; d += simd_w) {
        float c_inb = seg.inbox_accum[d];
        float target_c = 0.55f * reg.ambient_state[d] + 0.37f * z_next[d % DIM_TILE] + 0.08f * c_inb;
        traj_pages[traj_h.page_idx].carried_ctx[traj_h.slot_idx][d] =
            sc_clampf(0.82f * c_c[d] + 0.18f * target_c, -4.0f, 4.0f);
    }
    simdgroup_barrier(mem_flags::mem_device);

    if (lane == 0u) {
        const uint ts = traj_h.slot_idx;
        const uint tp = traj_h.page_idx;

        if (has_prev_act) {
            device atomic_uint* sm_prev = reinterpret_cast<device atomic_uint*>(
                &act_pages[prev_ah.page_idx].stage_completed_mask[prev_ah.slot_idx]);
            atomic_fetch_or_explicit(sm_prev, STAGE_PROP_DONE, memory_order_relaxed);
        }

        ulong next_ready_bits = sc_canon_next_ready_time_bits(
            params.now_time_bits, reg.cadence_rate, traj_pages[tp].cadence_scale[ts]);
        traj_pages[tp].next_ready_time_bits[ts] = next_ready_bits;
        traj_pages[tp].last_active_time_bits[ts] = params.now_time_bits;

        float conf = traj_pages[tp].prob_env[ts] * (1.0f - traj_pages[tp].uncertainty[ts]);
        if (conf < 0.12f) {
            sc_atomic_set_u8(traj_pages[tp].status, ts, TRAJ_DEAD_END);
            if (traj_pages[tp].cumulative_surprise[ts] > cfg.retro_error_thresh &&
                (eff_freeze & FREEZE_RETRO_CREDIT) == 0u) {
                WorkItem retro;
                retro.op_type = OP_RETRO_CAUSAL_TRAVERSE;
                retro.dim_group_id = w.dim_group_id;
                retro.segment_id = seg_id;
                retro.region_id = reg_id;
                retro._pad0 = 0u;
                retro.traj_logical_id = traj_pages[tp].logical_id[ts];
                retro.act_logical_id = prev_head_id;
                retro.node_logical_id = prev_node_id;
                retro.dep_act_id = prev_head_id;
                retro.dep_stage_required = STAGE_NONE;
                retro.expected_traj_gen = traj_pages[tp].generation[ts];
                retro.stage_phase = 2u;
                retro._pad_phase = 0u;
                retro.event_correlation_id = w.event_correlation_id;
                retro.ready_time_bits = next_ready_bits;
                retro.expire_time_bits = f64_add_f32_to_bits(next_ready_bits, 25.0f);
                retro.priority = sc_clampf(traj_pages[tp].priority[ts] + 0.15f, 0.1f, 1.0f);
                retro.prob_env = traj_pages[tp].prob_env[ts];
                retro.is_rare_protected = w.is_rare_protected;
                retro.horizon_step = w.horizon_step;
                retro.flags = WFLAG_RETRO_CONTRA;
                retro._pad1 = 0u;
                sc_enqueue_next_work(params, rt_state, work_in, retro);
            }
            atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
            return;
        }

        uint dyn_budget = traj_pages[tp].max_horizon_budget[ts];
        if (dyn_budget == 0u) dyn_budget = 3u;
        if (traj_pages[tp].expected_info_gain[ts] > 0.55f && conf > 0.55f && dyn_budget < params.max_horizon_cap) {
            dyn_budget++;
        } else if (conf < 0.25f && dyn_budget > 2u) {
            dyn_budget--;
        }
        dyn_budget = min(max(1u, uint(float(dyn_budget) * cfg.branch_budget_scale)), params.max_horizon_cap);
        traj_pages[tp].max_horizon_budget[ts] = dyn_budget;

        if (uint(w.horizon_step) >= dyn_budget || traj_pages[tp].energy[ts] < cfg.weak_fork_expire_thresh) {
            // If WEAK_SPECULATIVE hit terminal horizon, still enqueue OP_WEAK_FORK_EVAL so it transitions cleanly to DORMANT/EXPIRED
            if (cur_status == TRAJ_WEAK_SPECULATIVE) {
                WorkItem wf;
                wf.op_type = OP_WEAK_FORK_EVAL;
                wf.dim_group_id = w.dim_group_id;
                wf.segment_id = seg_id;
                wf.region_id = reg_id;
                wf._pad0 = 0u;
                wf.traj_logical_id = traj_pages[tp].logical_id[ts];
                wf.act_logical_id = prev_head_id;
                wf.node_logical_id = top1_node_id;
                wf.dep_act_id = prev_head_id;
                wf.dep_stage_required = STAGE_NONE;
                wf.expected_traj_gen = traj_pages[tp].generation[ts];
                wf.stage_phase = 2u;
                wf._pad_phase = 0u;
                wf.event_correlation_id = w.event_correlation_id;
                wf.ready_time_bits = next_ready_bits;
                wf.expire_time_bits = f64_add_f32_to_bits(next_ready_bits, 20.0f);
                wf.priority = traj_pages[tp].priority[ts];
                wf.prob_env = traj_pages[tp].prob_env[ts];
                wf.is_rare_protected = w.is_rare_protected;
                wf.horizon_step = w.horizon_step;
                wf.flags = 0u;
                wf._pad1 = 0u;
                sc_enqueue_next_work(params, rt_state, work_in, wf);
            }
            atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
            return;
        }

        // Allocate REAL first-class Activation in an imagined ActivationPage
        uint apidx = INVALID_U32, asidx = INVALID_U32, agen = 1u;
        if (!sc_alloc_act_slot(params, rt_state, act_pages, 1u, apidx, asidx, agen)) {
            atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
            return;
        }

        ulong new_act_id = sc_alloc_device_logical_id(rt_state);
        act_pages[apidx].logical_id[asidx] = new_act_id;
        act_pages[apidx].stage_completed_mask[asidx] = STAGE_INGESTED;
        act_pages[apidx].traj_logical_id[asidx] = traj_pages[tp].logical_id[ts];
        act_pages[apidx].parent_act_id[asidx] = prev_head_id;
        act_pages[apidx].alt_parent_act_id[asidx] = 0ul;
        act_pages[apidx].causal_succ_count[asidx] = 0u;
        for (uint k = 0u; k < CAUSAL_SUCC_CAP; ++k) act_pages[apidx].causal_succ_ids[asidx][k] = 0ul;
        act_pages[apidx].orig_node_logical_id[asidx] = top1_node_id;
        act_pages[apidx].orig_geom_version[asidx] = max(params.geom_version, 1u);
        act_pages[apidx].segment_id[asidx] = seg_id;
        act_pages[apidx].law_version[asidx] = max(params.law_version, 1u);
        act_pages[apidx].causal_depth[asidx] = prev_depth + 1u;
        act_pages[apidx].native_time_bits[asidx] = params.now_time_bits;
        act_pages[apidx].provenance[asidx] = (cur_status == TRAJ_WEAK_SPECULATIVE)
                                                 ? PROV_WEAK_SPECULATIVE
                                                 : PROV_IMAGINED_FUTURE;
        act_pages[apidx].flags[asidx] = 0u;
        act_pages[apidx].energy[asidx] = traj_pages[tp].energy[ts];
        act_pages[apidx].phase_re[asidx] = reg.phase_re;
        act_pages[apidx].phase_im[asidx] = reg.phase_im;
        act_pages[apidx].prob_env[asidx] = traj_pages[tp].prob_env[ts];
        act_pages[apidx].uncertainty[asidx] = traj_pages[tp].uncertainty[ts];
        act_pages[apidx].priority[asidx] = traj_pages[tp].priority[ts];
        act_pages[apidx].consequence_mag[asidx] = 0.0f;
        act_pages[apidx].credit_weight[asidx] = 1.0f;
        for (uint d = 0u; d < DIM_TILE; ++d) {
            act_pages[apidx].z_geom[asidx][d] = z_next[d];
            act_pages[apidx].z_pred_next[asidx][d] = z_next[d];
        }
        for (uint d = 0u; d < D_OBS_V2; ++d) act_pages[apidx].x_obs[asidx][d] = 0.0f;
        for (uint d = 0u; d < D_CTX_V2; ++d) act_pages[apidx].c_obs[asidx][d] = 0.0f;
        for (uint d = 0u; d < D_CARRY_V2; ++d) act_pages[apidx].h_carry[asidx][d] = traj_pages[tp].carried_ctx[ts][d];
        for (uint d = 0u; d < D_MOD_V2; ++d) act_pages[apidx].m_snap[asidx][d] = mod_v[d];
        for (uint d = 0u; d < D_OUT_V2; ++d) {
            act_pages[apidx].y_pred[asidx][d] = traj_pages[tp].last_y_pred[ts][d];
            act_pages[apidx].y_outcome[asidx][d] = 0.0f;
        }
        sc_finish_act_slot_claim(act_pages, apidx, asidx, agen);

        Handle64 new_ah = {new_act_id, apidx, asidx, agen, 0u};
        sc_idmap_insert_concurrent(act_id_map, params.act_map_mask, new_ah);
        sc_append_causal_succ(params, act_pages, act_id_map, prev_head_id, new_act_id);

        traj_pages[tp].head_act_id[ts] = new_act_id;
        traj_pages[tp].length[ts] += 1u;
        traj_pages[tp].horizon_depth[ts] = uint(w.horizon_step) + 1u;

        // Directed edge proposal ONLY on node transition (NEVER increments weak_forks_spawned!)
        if ((eff_freeze & FREEZE_EDGES) == 0u && (eff_freeze & FREEZE_MORPHO_TOPO) == 0u &&
            prev_node_id != 0ul && top1_node_id != 0ul && top1_node_id != prev_node_id) {
            float dummy_dz[DIM_TILE];
            float dummy_w = 0.0f;
            bool exists_dir = false;
            for (uint ep = 0u; ep < params.edge_page_count && !exists_dir; ++ep) {
                for (uint es = 0u; es < EDGE_PAGE_CAP; ++es) {
                    if (edge_pages[ep].active[es] != 0u &&
                        edge_pages[ep].src_node_id[es] == prev_node_id &&
                        edge_pages[ep].dst_node_id[es] == top1_node_id) {
                        exists_dir = true;
                        break;
                    }
                }
            }
            if (!exists_dir) {
                MorphoProposal ep_prop;
                ep_prop.kind = MORPHO_SPAWN_EDGE;
                ep_prop.has_ctx = 0u;
                ep_prop.dim_group_id = w.dim_group_id;
                ep_prop.segment_id = seg_id;
                ep_prop.region_id = reg_id;
                ep_prop._pad0 = 0u;
                ep_prop.primary_node_id = prev_node_id;
                ep_prop.secondary_node_id = top1_node_id;
                ep_prop.trigger_act_id = new_act_id;
                ep_prop.score = traj_pages[tp].prob_env[ts];
                for (uint d = 0u; d < DIM_TILE; ++d) ep_prop.z_target[d] = z_next[d];
                for (uint d = 0u; d < D_OBS_V2; ++d) ep_prop.x_proto[d] = 0.0f;
                for (uint d = 0u; d < D_CTX_V2; ++d) ep_prop.c_proto[d] = 0.0f;
                for (uint d = 0u; d < D_OUT_V2; ++d) ep_prop.y_target[d] = traj_pages[tp].last_y_pred[ts][d];
                ep_prop.consequence_mag = 0.0f;
                sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, ep_prop);
            }
            (void)dummy_dz;
            (void)dummy_w;
        }

        // Enqueue recurring OP_GEOM_PREDICT_RESOLVE (which stages OP_HIST_ATTN_DEREF -> OP_FRONTIER_PROPAGATE)
        // scheduled strictly at sc_canon_next_ready_time (NEVER current time!)
        if (traj_pages[tp].horizon_depth[ts] < dyn_budget && conf >= 0.22f) {
            uchar next_hstep = uchar(min(uint(w.horizon_step) + 1u, 255u));
            ulong exp_bits = f64_add_f32_to_bits(next_ready_bits, 30.0f);
            float next_prio = sc_clampf(traj_pages[tp].priority[ts] * 0.95f, 0.05f, 1.0f);
            uchar rare_next = (traj_pages[tp].priority[ts] >= 0.72f) ? 1u : w.is_rare_protected;

            WorkItem wg;
            wg.op_type = OP_GEOM_PREDICT_RESOLVE;
            wg.dim_group_id = w.dim_group_id;
            wg.segment_id = seg_id;
            wg.region_id = reg_id;
            wg._pad0 = 0u;
            wg.traj_logical_id = traj_pages[tp].logical_id[ts];
            wg.act_logical_id = new_act_id;
            wg.node_logical_id = top1_node_id;
            wg.dep_act_id = new_act_id;
            wg.dep_stage_required = STAGE_INGESTED;
            wg.expected_traj_gen = traj_pages[tp].generation[ts];
            wg.stage_phase = 0u;
            wg._pad_phase = 0u;
            wg.event_correlation_id = 0ul;
            wg.ready_time_bits = next_ready_bits;
            wg.expire_time_bits = exp_bits;
            wg.priority = next_prio;
            wg.prob_env = traj_pages[tp].prob_env[ts];
            wg.is_rare_protected = rare_next;
            wg.horizon_step = next_hstep;
            wg.flags = WFLAG_RESOLVE_HEAD;
            wg._pad1 = 0u;
            sc_enqueue_next_work(params, rt_state, work_in, wg);
        }

        // Enqueue OP_WEAK_FORK_EVAL for BOTH ACTIVE and WEAK_SPECULATIVE trajectories!
        bool want_wf_active = (cur_status == TRAJ_ACTIVE &&
                               traj_pages[tp].uncertainty[ts] > 0.35f &&
                               traj_pages[tp].fork_children_count[ts] < params.max_weak_forks_per_traj);
        bool want_wf_weak = (cur_status == TRAJ_WEAK_SPECULATIVE);
        if (want_wf_active || want_wf_weak) {
            WorkItem wf;
            wf.op_type = OP_WEAK_FORK_EVAL;
            wf.dim_group_id = w.dim_group_id;
            wf.segment_id = seg_id;
            wf.region_id = reg_id;
            wf._pad0 = 0u;
            wf.traj_logical_id = traj_pages[tp].logical_id[ts];
            wf.act_logical_id = new_act_id;
            wf.node_logical_id = top1_node_id;
            wf.dep_act_id = new_act_id;
            wf.dep_stage_required = STAGE_INGESTED;
            wf.expected_traj_gen = traj_pages[tp].generation[ts];
            wf.stage_phase = 2u;
            wf._pad_phase = 0u;
            wf.event_correlation_id = 0ul;
            wf.ready_time_bits = next_ready_bits;
            wf.expire_time_bits = f64_add_f32_to_bits(next_ready_bits, 20.0f);
            wf.priority = sc_clampf(traj_pages[tp].priority[ts] * 0.85f, 0.05f, 0.95f);
            wf.prob_env = traj_pages[tp].prob_env[ts];
            wf.is_rare_protected = w.is_rare_protected;
            wf.horizon_step = w.horizon_step;
            wf.flags = 0u;
            wf._pad1 = 0u;
            sc_enqueue_next_work(params, rt_state, work_in, wf);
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
                msg.src_act_id = new_act_id;
                msg.target_traj_id = traj_pages[tp].logical_id[ts];
                msg.delivery_time_bits = next_ready_bits;
                msg.weight = sc_clampf(w.priority * 0.5f, 0.05f, 0.8f);
                msg.priority = w.priority;
                msg.phase_re = reg.phase_re;
                msg.phase_im = reg.phase_im;
                for (uint d = 0u; d < DIM_TILE; ++d) msg.z_hint[d] = traj_pages[tp].z_head[ts][d];
                for (uint d = 0u; d < D_CARRY_V2; ++d) msg.payload[d] = traj_pages[tp].carried_ctx[ts][d];
                seg_messages[m_idx] = msg;
                atomic_fetch_add_explicit(&rt_state->stat_seg_msgs_sent, 1u, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&rt_state->stat_seg_msgs_dropped, 1u, memory_order_relaxed);
            }
        }

        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
    }
}

kernel void k_metal_frontier_propagate_and_fork(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device ActivationPage*        act_pages      [[buffer(4)]],
    device TrajectoryPage*        traj_pages     [[buffer(5)]],
    device const EdgePage*        edge_pages     [[buffer(6)]],
    device IdMapEntry*            act_id_map     [[buffer(9)]],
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
    const uint ph = min(params.batch_header.stage_phase, MAX_STAGE_PHASES - 1u);
    const uint b_slot = (ph * OP_COUNT + uint(params.batch_header.op_type)) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    if (cfg.deterministic_reduction != 0u) {
        if (tg_id != 0u || simd_idx != 0u) return;
        for (uint it = 0u; it < hdr.item_count; ++it) {
            sc_item_frontier_propagate_and_fork(
                params, cfg, rt_state, act_pages, traj_pages, edge_pages,
                act_id_map, traj_id_map, regions, segments, seg_messages,
                work_in, work_out, geom_scratch, morpho_proposals,
                hdr, it, lane, simd_w);
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;
    sc_item_frontier_propagate_and_fork(
        params, cfg, rt_state, act_pages, traj_pages, edge_pages,
        act_id_map, traj_id_map, regions, segments, seg_messages,
        work_in, work_out, geom_scratch, morpho_proposals,
        hdr, item_local_idx, lane, simd_w);
}

// ============================================================================
// KERNEL 5: k_metal_weak_fork_eval (Dedicated OP_WEAK_FORK_EVAL Shader)
// ============================================================================
// - Spawns real WEAK_SPECULATIVE Trajectory records sharing immutable
//   branched_from_act_id (with odd device IDs)
// - Implements exact sc_canon_eval_weak_fork_decision:
//     * 1 (promote) -> TRAJ_ACTIVE + enqueues continuation chain
//     * 3 (terminal horizon) -> TRAJ_DORMANT (NOT DEAD_END!)
//     * 2 (expire) -> TRAJ_EXPIRED cleanly without repeating decay at same t
//     * 0 (keep) -> re-enqueues OP_WEAK_FORK_EVAL at sc_canon_next_ready_time
// - DAG-Valid Convergence: allocates a NEW convergence Activation with
//   parent_act_id = head_A and alt_parent_act_id = head_B (both strictly
//   earlier!), links causal_succ_ids, integrates context/probs, increments
//   stat_convergence_events!
// ============================================================================
inline void sc_item_weak_fork_eval(
    constant MetalDispatchParams& params,
    constant ContinuumConfigV2&   cfg,
    device MetalRuntimeState*     rt_state,
    device ActivationPage*        act_pages,
    device TrajectoryPage*        traj_pages,
    device IdMapEntry*            act_id_map,
    device IdMapEntry*            traj_id_map,
    device const RegionV2*        regions,
    device WorkItem*              work_in,
    device const WorkItem*        work_out,
    WorkBatchHeader               hdr,
    uint                          item_local_idx)
{
    const WorkItem w = work_out[hdr.item_offset + item_local_idx];
    const uint act_pg_lim = max(params.act_page_count, params.max_act_pages);
    const uint traj_pg_lim = max(params.traj_page_count, params.max_traj_pages);

    Handle64 th;
    if (!sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, th)) return;
    if (th.page_idx >= traj_pg_lim || th.slot_idx >= TRAJ_PAGE_CAP) return;
    if (traj_pages[th.page_idx].generation[th.slot_idx] != th.generation) return;
    if (w.expected_traj_gen != 0u && traj_pages[th.page_idx].generation[th.slot_idx] != w.expected_traj_gen) return;

    const uint tp = th.page_idx;
    const uint ts = th.slot_idx;
    const uint reg_id = min(traj_pages[tp].primary_region_id[ts], MAX_REGIONS_V2 - 1u);
    RegionV2 reg = regions[reg_id];
    const uchar st = traj_pages[tp].status[ts];

    // ------------------------------------------------------------------------
    // Case A: ACTIVE trajectory spawns a real WEAK_SPECULATIVE Trajectory fork
    // ------------------------------------------------------------------------
    if (st == TRAJ_ACTIVE) {
        if (traj_pages[tp].fork_children_count[ts] < params.max_weak_forks_per_traj) {
            uint fp = INVALID_U32, fs = INVALID_U32, fgen = 1u;
            if (sc_alloc_traj_slot(params, rt_state, traj_pages, traj_id_map, fp, fs, fgen)) {
                ulong fork_id = sc_alloc_device_logical_id(rt_state);
                ulong head_aid = traj_pages[tp].head_act_id[ts];
                traj_pages[fp].logical_id[fs] = fork_id;
                traj_pages[fp].root_act_id[fs] = traj_pages[tp].root_act_id[ts];
                traj_pages[fp].head_act_id[fs] = head_aid;
                traj_pages[fp].branched_from_act_id[fs] = head_aid; // Immutable shared ancestry!
                traj_pages[fp].parent_traj_id[fs] = traj_pages[tp].logical_id[ts];
                traj_pages[fp].converged_into_traj_id[fs] = 0ul;
                traj_pages[fp].primary_region_id[fs] = reg_id;
                traj_pages[fp].primary_segment_id[fs] = traj_pages[tp].primary_segment_id[ts];
                traj_pages[fp].length[fs] = traj_pages[tp].length[ts];
                traj_pages[fp].horizon_depth[fs] = 0u;
                traj_pages[fp].max_horizon_budget[fs] = max(2u, min(params.max_horizon_cap, traj_pages[tp].max_horizon_budget[ts]));
                traj_pages[fp].revision_count[fs] = 0u;
                traj_pages[fp].fork_children_count[fs] = 0u;
                traj_pages[fp].created_time_bits[fs] = params.now_time_bits;
                traj_pages[fp].last_active_time_bits[fs] = params.now_time_bits;

                float f_prob = sc_clampf(traj_pages[tp].prob_env[ts] * 0.45f, 0.05f, 0.65f);
                float f_unc  = sc_clampf(traj_pages[tp].uncertainty[ts] + 0.10f, 0.05f, 0.98f);
                float f_prio = sc_clampf(traj_pages[tp].priority[ts] * 0.65f, 0.02f, 0.90f);
                traj_pages[fp].prob_env[fs] = f_prob;
                traj_pages[fp].energy[fs] = cfg.weak_fork_energy;
                traj_pages[fp].cadence_scale[fs] = cfg.weak_fork_cadence;
                traj_pages[fp].priority[fs] = f_prio;
                traj_pages[fp].eligibility[fs] = traj_pages[tp].eligibility[ts] * 0.8f;
                traj_pages[fp].temporal_tau[fs] = traj_pages[tp].temporal_tau[ts];
                traj_pages[fp].depth_lambda[fs] = traj_pages[tp].depth_lambda[ts];
                traj_pages[fp].uncertainty[fs] = f_unc;
                traj_pages[fp].cumulative_surprise[fs] = 0.0f;
                traj_pages[fp].expected_info_gain[fs] = sc_clampf(0.35f + 0.45f * f_unc, 0.0f, 1.0f);

                ulong fork_ready = sc_canon_next_ready_time_bits(
                    params.now_time_bits, reg.cadence_rate, cfg.weak_fork_cadence);
                traj_pages[fp].next_ready_time_bits[fs] = fork_ready;

                uint mix_h = sc_hash64(fork_id ^ traj_pages[tp].logical_id[ts]);
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    float sgn = (((mix_h >> (d & 31u)) & 1u) != 0u) ? 0.16f : -0.16f;
                    traj_pages[fp].z_head[fs][d] = traj_pages[tp].z_head[ts][d];
                    traj_pages[fp].z_vel[fs][d] = 0.5f * traj_pages[tp].z_vel[ts][d] + sgn;
                }
                for (uint d = 0u; d < D_CARRY_V2; ++d) traj_pages[fp].carried_ctx[fs][d] = traj_pages[tp].carried_ctx[ts][d];
                for (uint d = 0u; d < D_MOD_V2; ++d)   traj_pages[fp].mod_summary[fs][d] = traj_pages[tp].mod_summary[ts][d];
                for (uint d = 0u; d < D_OUT_V2; ++d)   traj_pages[fp].last_y_pred[fs][d] = traj_pages[tp].last_y_pred[ts][d];

                Handle64 fh = {fork_id, fp, fs, fgen, 0u};
                if (sc_idmap_insert_concurrent(traj_id_map, params.traj_map_mask, fh)) {
                    atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&traj_pages[fp].active_count), 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&traj_pages[tp].fork_children_count[ts]), 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&rt_state->stat_weak_forks_spawned, 1u, memory_order_relaxed);

                    ulong exp_bits = f64_add_f32_to_bits(fork_ready, 40.0f);
                    WorkItem prop;
                    prop.op_type = OP_GEOM_PREDICT_RESOLVE;
                    prop.dim_group_id = w.dim_group_id;
                    prop.segment_id = traj_pages[fp].primary_segment_id[fs];
                    prop.region_id = reg_id;
                    prop._pad0 = 0u;
                    prop.traj_logical_id = fork_id;
                    prop.act_logical_id = head_aid;
                    prop.node_logical_id = w.node_logical_id;
                    prop.dep_act_id = 0ul;
                    prop.dep_stage_required = STAGE_NONE;
                    prop.expected_traj_gen = fgen;
                    prop.stage_phase = 0u;
                    prop._pad_phase = 0u;
                    prop.event_correlation_id = 0ul;
                    prop.ready_time_bits = fork_ready;
                    prop.expire_time_bits = exp_bits;
                    prop.priority = f_prio;
                    prop.prob_env = f_prob;
                    prop.is_rare_protected = (f_prio >= 0.72f) ? 1u : 0u;
                    prop.horizon_step = 0u;
                    prop.flags = WFLAG_RESOLVE_HEAD;
                    prop._pad1 = 0u;
                    sc_enqueue_next_work(params, rt_state, work_in, prop);

                    WorkItem we = prop;
                    we.op_type = OP_WEAK_FORK_EVAL;
                    we.dep_act_id = head_aid;
                    we.dep_stage_required = STAGE_NONE;
                    we.stage_phase = 2u;
                    we.flags = 0u;
                    sc_enqueue_next_work(params, rt_state, work_in, we);
                } else {
                    traj_pages[fp].logical_id[fs] = 0ul;
                    sc_atomic_set_u8(traj_pages[fp].status, fs, TRAJ_EMPTY);
                }
            }
        }
        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        return;
    }

    if (st != TRAJ_WEAK_SPECULATIVE) {
        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        return;
    }

    // ------------------------------------------------------------------------
    // Case B: Evaluate WEAK_SPECULATIVE fork lifecycle (no repeated decay at same t!)
    // ------------------------------------------------------------------------
    if (f64_diff_to_f32(params.now_time_bits, traj_pages[tp].last_active_time_bits[ts]) > 1e-6f) {
        traj_pages[tp].energy[ts] = sc_clampf(
            traj_pages[tp].energy[ts] * 0.90f + 0.08f * traj_pages[tp].expected_info_gain[ts],
            0.0f, 1.0f);
        traj_pages[tp].last_active_time_bits[ts] = params.now_time_bits;
    }

    // Check DAG-valid Convergence with parent trajectory
    ulong parent_tid = traj_pages[tp].parent_traj_id[ts];
    Handle64 pth;
    if (parent_tid != 0ul && traj_pages[tp].horizon_depth[ts] >= 1u &&
        sc_idmap_lookup(traj_id_map, params.traj_map_mask, parent_tid, pth) &&
        pth.page_idx < traj_pg_lim && pth.slot_idx < TRAJ_PAGE_CAP &&
        traj_pages[pth.page_idx].generation[pth.slot_idx] == pth.generation &&
        traj_pages[pth.page_idx].status[pth.slot_idx] == TRAJ_ACTIVE) {

        const uint pp = pth.page_idx;
        const uint ps = pth.slot_idx;
        float d2 = 0.0f;
        for (uint d = 0u; d < DIM_TILE; ++d) {
            float diff = traj_pages[tp].z_head[ts][d] - traj_pages[pp].z_head[ps][d];
            d2 += diff * diff;
        }
        float denom = max(2.0f * cfg.spatial_sigma * cfg.spatial_sigma, 1e-4f);
        float aff = exp(-d2 / denom);
        ulong head_A = traj_pages[pp].head_act_id[ps];
        ulong head_B = traj_pages[tp].head_act_id[ts];

        if (aff > 0.78f && head_A != 0ul && head_B != 0ul && head_A != head_B) {
            float w_conv = sc_clampf(traj_pages[tp].prob_env[ts] * (0.5f + 0.5f * traj_pages[tp].energy[ts]),
                                     0.05f, 0.45f);
            for (uint d = 0u; d < D_CARRY_V2; ++d) {
                traj_pages[pp].carried_ctx[ps][d] =
                    (1.0f - w_conv) * traj_pages[pp].carried_ctx[ps][d] + w_conv * traj_pages[tp].carried_ctx[ts][d];
            }
            float y_nsq = 0.0f;
            for (uint o = 0u; o < D_OUT_V2; ++o) {
                float yv = (1.0f - w_conv) * traj_pages[pp].last_y_pred[ps][o] + w_conv * traj_pages[tp].last_y_pred[ts][o];
                traj_pages[pp].last_y_pred[ps][o] = yv;
                y_nsq += yv * yv;
            }
            float inv_yn = (y_nsq > 1e-10f) ? rsqrt(y_nsq) : 1.0f;
            for (uint o = 0u; o < D_OUT_V2; ++o) traj_pages[pp].last_y_pred[ps][o] *= inv_yn;

            traj_pages[pp].prob_env[ps] = sc_clampf(
                traj_pages[pp].prob_env[ps] + 0.25f * w_conv * traj_pages[tp].prob_env[ts], 0.01f, 0.99f);
            traj_pages[pp].uncertainty[ps] = sc_clampf(
                traj_pages[pp].uncertainty[ps] * (1.0f - 0.20f * w_conv), 0.02f, 1.0f);

            // DAG-Valid Convergence: allocate a NEW convergence Activation with
            // parent_act_id = head_A and alt_parent_act_id = head_B (both strictly earlier!)
            uint cpidx = INVALID_U32, csidx = INVALID_U32, cgen = 1u;
            if (sc_alloc_act_slot(params, rt_state, act_pages, 1u, cpidx, csidx, cgen)) {
                Handle64 ahA, ahB;
                uint depth_A = 0u, depth_B = 0u;
                ulong node_A = w.node_logical_id;
                if (sc_idmap_lookup(act_id_map, params.act_map_mask, head_A, ahA) &&
                    ahA.page_idx < act_pg_lim && ahA.slot_idx < ACT_PAGE_CAP) {
                    depth_A = act_pages[ahA.page_idx].causal_depth[ahA.slot_idx];
                    if (act_pages[ahA.page_idx].orig_node_logical_id[ahA.slot_idx] != 0ul) {
                        node_A = act_pages[ahA.page_idx].orig_node_logical_id[ahA.slot_idx];
                    }
                }
                if (sc_idmap_lookup(act_id_map, params.act_map_mask, head_B, ahB) &&
                    ahB.page_idx < act_pg_lim && ahB.slot_idx < ACT_PAGE_CAP) {
                    depth_B = act_pages[ahB.page_idx].causal_depth[ahB.slot_idx];
                }

                ulong conv_act_id = sc_alloc_device_logical_id(rt_state);
                act_pages[cpidx].logical_id[csidx] = conv_act_id;
                act_pages[cpidx].stage_completed_mask[csidx] = STAGE_INGESTED;
                act_pages[cpidx].traj_logical_id[csidx] = traj_pages[pp].logical_id[ps];
                act_pages[cpidx].parent_act_id[csidx] = head_A;
                act_pages[cpidx].alt_parent_act_id[csidx] = head_B;
                act_pages[cpidx].causal_succ_count[csidx] = 0u;
                for (uint k = 0u; k < CAUSAL_SUCC_CAP; ++k) act_pages[cpidx].causal_succ_ids[csidx][k] = 0ul;
                act_pages[cpidx].orig_node_logical_id[csidx] = node_A;
                act_pages[cpidx].orig_geom_version[csidx] = max(params.geom_version, 1u);
                act_pages[cpidx].segment_id[csidx] = traj_pages[pp].primary_segment_id[ps];
                act_pages[cpidx].law_version[csidx] = max(params.law_version, 1u);
                act_pages[cpidx].causal_depth[csidx] = max(depth_A, depth_B) + 1u;
                act_pages[cpidx].native_time_bits[csidx] = params.now_time_bits;
                act_pages[cpidx].provenance[csidx] = PROV_IMAGINED_FUTURE;
                act_pages[cpidx].flags[csidx] = 0u;
                act_pages[cpidx].energy[csidx] = traj_pages[pp].energy[ps];
                act_pages[cpidx].phase_re[csidx] = reg.phase_re;
                act_pages[cpidx].phase_im[csidx] = reg.phase_im;
                act_pages[cpidx].prob_env[csidx] = traj_pages[pp].prob_env[ps];
                act_pages[cpidx].uncertainty[csidx] = traj_pages[pp].uncertainty[ps];
                act_pages[cpidx].priority[csidx] = traj_pages[pp].priority[ps];
                act_pages[cpidx].consequence_mag[csidx] = 0.0f;
                act_pages[cpidx].credit_weight[csidx] = 1.0f;
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    act_pages[cpidx].z_geom[csidx][d] = traj_pages[pp].z_head[ps][d];
                    act_pages[cpidx].z_pred_next[csidx][d] = traj_pages[pp].z_head[ps][d];
                }
                for (uint d = 0u; d < D_CARRY_V2; ++d) act_pages[cpidx].h_carry[csidx][d] = traj_pages[pp].carried_ctx[ps][d];
                for (uint d = 0u; d < D_MOD_V2; ++d)   act_pages[cpidx].m_snap[csidx][d] = reg.mod_local[d];
                for (uint d = 0u; d < D_OUT_V2; ++d)   act_pages[cpidx].y_pred[csidx][d] = traj_pages[pp].last_y_pred[ps][d];
                sc_finish_act_slot_claim(act_pages, cpidx, csidx, cgen);

                Handle64 conv_ah = {conv_act_id, cpidx, csidx, cgen, 0u};
                sc_idmap_insert_concurrent(act_id_map, params.act_map_mask, conv_ah);
                sc_append_causal_succ(params, act_pages, act_id_map, head_A, conv_act_id);
                sc_append_causal_succ(params, act_pages, act_id_map, head_B, conv_act_id);

                traj_pages[pp].head_act_id[ps] = conv_act_id;
                traj_pages[pp].length[ps] += 1u;

                sc_atomic_set_u8(traj_pages[tp].status, ts, TRAJ_CONVERGED);
                traj_pages[tp].converged_into_traj_id[ts] = traj_pages[pp].logical_id[ps];
                atomic_fetch_add_explicit(&rt_state->stat_convergence_events, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
                return;
            }
        }
    }

    // Exact canonical weak fork decision
    uchar decision = sc_canon_eval_weak_fork_decision(
        traj_pages[tp].energy[ts],
        traj_pages[tp].prob_env[ts],
        traj_pages[tp].priority[ts],
        traj_pages[tp].horizon_depth[ts],
        min(traj_pages[tp].max_horizon_budget[ts], params.max_horizon_cap),
        cfg.weak_fork_promote_thresh,
        cfg.weak_fork_expire_thresh);

    if (decision == 3u) {
        // Terminal horizon -> DORMANT (NOT DEAD_END!)
        sc_atomic_set_u8(traj_pages[tp].status, ts, TRAJ_DORMANT);
    } else if (decision == 1u) {
        // Promotion -> ACTIVE + enqueue normal continuation at sc_canon_next_ready_time
        sc_atomic_set_u8(traj_pages[tp].status, ts, TRAJ_ACTIVE);
        traj_pages[tp].cadence_scale[ts] = 1.0f;
        traj_pages[tp].energy[ts] = sc_clampf(max(traj_pages[tp].energy[ts], 0.65f), 0.0f, 1.0f);
        ulong next_ready = sc_canon_next_ready_time_bits(params.now_time_bits, reg.cadence_rate, 1.0f);
        traj_pages[tp].next_ready_time_bits[ts] = next_ready;
        atomic_fetch_add_explicit(&rt_state->stat_weak_forks_promoted, 1u, memory_order_relaxed);

        ulong exp_bits = f64_add_f32_to_bits(next_ready, 30.0f);
        float prom_prio = sc_clampf(traj_pages[tp].priority[ts] + 0.15f, 0.1f, 1.0f);

        WorkItem cont;
        cont.op_type = OP_GEOM_PREDICT_RESOLVE;
        cont.dim_group_id = w.dim_group_id;
        cont.segment_id = traj_pages[tp].primary_segment_id[ts];
        cont.region_id = reg_id;
        cont._pad0 = 0u;
        cont.traj_logical_id = traj_pages[tp].logical_id[ts];
        cont.act_logical_id = traj_pages[tp].head_act_id[ts];
        cont.node_logical_id = w.node_logical_id;
        cont.dep_act_id = 0ul;
        cont.dep_stage_required = STAGE_NONE;
        cont.expected_traj_gen = traj_pages[tp].generation[ts];
        cont.stage_phase = 0u;
        cont._pad_phase = 0u;
        cont.event_correlation_id = 0ul;
        cont.ready_time_bits = next_ready;
        cont.expire_time_bits = exp_bits;
        cont.priority = prom_prio;
        cont.prob_env = traj_pages[tp].prob_env[ts];
        cont.is_rare_protected = (prom_prio >= 0.72f) ? 1u : w.is_rare_protected;
        cont.horizon_step = uchar(min(traj_pages[tp].horizon_depth[ts], 255u));
        cont.flags = WFLAG_RESOLVE_HEAD;
        cont._pad1 = 0u;
        sc_enqueue_next_work(params, rt_state, work_in, cont);
    } else if (decision == 2u) {
        // Expiration -> EXPIRED cleanly without repeating decay
        sc_atomic_set_u8(traj_pages[tp].status, ts, TRAJ_EXPIRED);
        atomic_fetch_add_explicit(&rt_state->stat_weak_forks_expired, 1u, memory_order_relaxed);
    } else {
        // Keep WEAK_SPECULATIVE -> schedule next evaluation at sc_canon_next_ready_time (NEVER now!)
        ulong next_ready = sc_canon_next_ready_time_bits(
            params.now_time_bits, reg.cadence_rate, traj_pages[tp].cadence_scale[ts]);
        traj_pages[tp].next_ready_time_bits[ts] = next_ready;
        WorkItem nxt = w;
        nxt.op_type = OP_WEAK_FORK_EVAL;
        nxt.ready_time_bits = next_ready;
        nxt.expire_time_bits = f64_add_f32_to_bits(next_ready, 20.0f);
        nxt.expected_traj_gen = traj_pages[tp].generation[ts];
        sc_enqueue_next_work(params, rt_state, work_in, nxt);
    }

    atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
}

kernel void k_metal_weak_fork_eval(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device ActivationPage*        act_pages      [[buffer(4)]],
    device TrajectoryPage*        traj_pages     [[buffer(5)]],
    device IdMapEntry*            act_id_map     [[buffer(9)]],
    device IdMapEntry*            traj_id_map    [[buffer(10)]],
    device const RegionV2*        regions        [[buffer(12)]],
    device WorkItem*              work_in        [[buffer(15)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    if (lane != 0u) return;

    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint ph = min(params.batch_header.stage_phase, MAX_STAGE_PHASES - 1u);
    const uint b_slot = (ph * OP_COUNT + uint(params.batch_header.op_type)) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    if (cfg.deterministic_reduction != 0u) {
        if (tg_id != 0u || simd_idx != 0u) return;
        for (uint it = 0u; it < hdr.item_count; ++it) {
            sc_item_weak_fork_eval(
                params, cfg, rt_state, act_pages, traj_pages,
                act_id_map, traj_id_map, regions, work_in, work_out,
                hdr, it);
        }
        return;
    }
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;
    sc_item_weak_fork_eval(
        params, cfg, rt_state, act_pages, traj_pages,
        act_id_map, traj_id_map, regions, work_in, work_out,
        hdr, item_local_idx);
}

// ============================================================================
// KERNEL 6: k_metal_retro_causal_traverse
// ============================================================================
inline void sc_item_retro_causal_traverse(
    constant MetalDispatchParams& params,
    constant ContinuumConfigV2&   cfg,
    device MetalRuntimeState*     rt_state,
    device ActivationPage*        act_pages,
    device TrajectoryPage*        traj_pages,
    device EdgePage*              edge_pages,
    device const IdMapEntry*      act_id_map,
    device IdMapEntry*            traj_id_map,
    device const RegionV2*        regions,
    device WorkItem*              work_in,
    device const WorkItem*        work_out,
    WorkBatchHeader               hdr,
    uint                          item_local_idx,
    uint                          lane,
    uint                          simd_w)
{
    const WorkItem w = work_out[hdr.item_offset + item_local_idx];
    const uint reg_id = min(w.region_id, MAX_REGIONS_V2 - 1u);
    RegionV2 reg = regions[reg_id];
    const uint eff_freeze = reg.freeze_mask | cfg.global_freeze_mask;
    if ((eff_freeze & FREEZE_RETRO_CREDIT) != 0u) return;

    const uint act_pg_lim = max(params.act_page_count, params.max_act_pages);
    const uint traj_pg_lim = max(params.traj_page_count, params.max_traj_pages);

    Handle64 trig_h;
    if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.act_logical_id, trig_h)) return;
    if (trig_h.page_idx >= act_pg_lim || trig_h.slot_idx >= ACT_PAGE_CAP) return;
    if ((act_pages[trig_h.page_idx].generation[trig_h.slot_idx] & 0x7FFFFFFFu) != trig_h.generation) return;

    float local_sq = 0.0f;
    for (uint d = lane; d < D_OUT_V2; d += simd_w) {
        float diff = act_pages[trig_h.page_idx].y_outcome[trig_h.slot_idx][d] -
                     act_pages[trig_h.page_idx].y_pred[trig_h.slot_idx][d];
        local_sq += diff * diff;
    }
    float err_norm = sqrt(simd_sum(local_sq) / float(D_OUT_V2));
    if ((w.flags & WFLAG_RETRO_CONTRA) == 0u && err_norm < cfg.retro_error_thresh) {
        if (lane == 0u) {
            atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        }
        return;
    }

    if (lane == 0u) {
        ulong stack_act[32];
        uint  stack_dep[32];
        ulong visited[32];
        uint  sp = 0u;
        uint  vis_cnt = 0u;
        stack_act[sp] = trig_h.logical_id;
        stack_dep[sp] = 0u;
        sp++;

        uint  max_depth = min(max(cfg.retro_max_depth, 1u), 16u);
        ulong best_alt_act_id = 0ul;
        float best_alt_score = -1.0f;

        while (sp > 0u) {
            sp--;
            ulong cur_act_id = stack_act[sp];
            uint  cur_dep    = stack_dep[sp];

            bool seen = false;
            for (uint v = 0u; v < vis_cnt; ++v) {
                if (visited[v] == cur_act_id) { seen = true; break; }
            }
            if (seen) continue;
            if (vis_cnt < 32u) visited[vis_cnt++] = cur_act_id;

            Handle64 cur_h;
            if (!sc_idmap_lookup(act_id_map, params.act_map_mask, cur_act_id, cur_h)) continue;
            if (cur_h.page_idx >= act_pg_lim || cur_h.slot_idx >= ACT_PAGE_CAP) continue;
            if ((act_pages[cur_h.page_idx].generation[cur_h.slot_idx] & 0x7FFFFFFFu) != cur_h.generation) continue;

            // Update credit_weight & ACT_FLAG_REVISED ONLY; NEVER touch y_outcome or orig_node_logical_id!
            float decay = exp(-0.35f * float(cur_dep));
            float factor = 1.0f - 0.20f * decay;
            sc_atomic_mul_clamp_float(&act_pages[cur_h.page_idx].credit_weight[cur_h.slot_idx], factor, 0.05f, 2.0f);
            sc_atomic_or_u8(act_pages[cur_h.page_idx].flags, cur_h.slot_idx, ACT_FLAG_REVISED);

            ulong p_id     = act_pages[cur_h.page_idx].parent_act_id[cur_h.slot_idx];
            ulong alt_p_id = act_pages[cur_h.page_idx].alt_parent_act_id[cur_h.slot_idx];
            ulong cur_nid  = act_pages[cur_h.page_idx].orig_node_logical_id[cur_h.slot_idx];

            float cand_score = act_pages[cur_h.page_idx].uncertainty[cur_h.slot_idx] + 0.1f * float(cur_dep);
            if (cand_score > best_alt_score && p_id != 0ul) {
                best_alt_score = cand_score;
                best_alt_act_id = cur_act_id;
            }

            if (cur_dep >= max_depth) continue;

            for (uint k = 0u; k < 2u; ++k) {
                ulong pid = (k == 0u) ? p_id : alt_p_id;
                if (pid == 0ul) continue;
                Handle64 par_h;
                if (!sc_idmap_lookup(act_id_map, params.act_map_mask, pid, par_h)) continue;
                if (par_h.page_idx >= act_pg_lim || par_h.slot_idx >= ACT_PAGE_CAP) continue;
                if ((act_pages[par_h.page_idx].generation[par_h.slot_idx] & 0x7FFFFFFFu) != par_h.generation) continue;

                ulong par_nid = act_pages[par_h.page_idx].orig_node_logical_id[par_h.slot_idx];
                if ((eff_freeze & FREEZE_EDGES) == 0u &&
                    par_nid != 0ul && cur_nid != 0ul && par_nid != cur_nid) {
                    for (uint ep = 0u; ep < params.edge_page_count; ++ep) {
                        for (uint es = 0u; es < EDGE_PAGE_CAP; ++es) {
                            if (edge_pages[ep].active[es] != 0u &&
                                edge_pages[ep].src_node_id[es] == par_nid &&
                                edge_pages[ep].dst_node_id[es] == cur_nid) {
                                sc_atomic_mul_clamp_float(&edge_pages[ep].weight[es], 0.90f, 0.05f, 2.0f);
                                sc_atomic_mul_clamp_float(&edge_pages[ep].eligibility[es], 0.85f, 0.0f, 1.0f);
                            }
                        }
                    }
                }
                if (sp < 32u) {
                    stack_act[sp] = pid;
                    stack_dep[sp] = cur_dep + 1u;
                    sp++;
                }
            }
        }
        atomic_fetch_add_explicit(&rt_state->stat_retro_revisions, 1u, memory_order_relaxed);

        // Spawn real WEAK_SPECULATIVE fork from highest-leverage implicated ancestor
        Handle64 pth;
        if (best_alt_act_id != 0ul &&
            sc_idmap_lookup(traj_id_map, params.traj_map_mask, w.traj_logical_id, pth) &&
            pth.page_idx < traj_pg_lim && pth.slot_idx < TRAJ_PAGE_CAP &&
            traj_pages[pth.page_idx].generation[pth.slot_idx] == pth.generation) {

            uint ptp = pth.page_idx;
            uint pts = pth.slot_idx;
            traj_pages[ptp].revision_count[pts] += 1u;

            if (traj_pages[ptp].fork_children_count[pts] < params.max_weak_forks_per_traj) {
                uint fp = INVALID_U32, fs = INVALID_U32, fgen = 1u;
                if (sc_alloc_traj_slot(params, rt_state, traj_pages, traj_id_map, fp, fs, fgen)) {
                    ulong fork_id = sc_alloc_device_logical_id(rt_state);
                    traj_pages[fp].logical_id[fs] = fork_id;
                    traj_pages[fp].root_act_id[fs] = traj_pages[ptp].root_act_id[pts];
                    traj_pages[fp].head_act_id[fs] = best_alt_act_id;
                    traj_pages[fp].branched_from_act_id[fs] = best_alt_act_id;
                    traj_pages[fp].parent_traj_id[fs] = traj_pages[ptp].logical_id[pts];
                    traj_pages[fp].converged_into_traj_id[fs] = 0ul;
                    traj_pages[fp].primary_region_id[fs] = reg_id;
                    traj_pages[fp].primary_segment_id[fs] = traj_pages[ptp].primary_segment_id[pts];
                    traj_pages[fp].length[fs] = 1u;
                    traj_pages[fp].horizon_depth[fs] = 0u;
                    traj_pages[fp].max_horizon_budget[fs] = 3u;
                    traj_pages[fp].created_time_bits[fs] = params.now_time_bits;
                    traj_pages[fp].last_active_time_bits[fs] = params.now_time_bits;
                    traj_pages[fp].energy[fs] = cfg.weak_fork_energy;
                    traj_pages[fp].cadence_scale[fs] = cfg.weak_fork_cadence;
                    traj_pages[fp].prob_env[fs] = 0.35f;
                    traj_pages[fp].priority[fs] = sc_clampf(traj_pages[ptp].priority[pts] + 0.08f, 0.05f, 0.95f);
                    traj_pages[fp].uncertainty[fs] = 0.55f;
                    traj_pages[fp].expected_info_gain[fs] = 0.60f;
                    traj_pages[fp].temporal_tau[fs] = traj_pages[ptp].temporal_tau[pts];
                    traj_pages[fp].depth_lambda[fs] = traj_pages[ptp].depth_lambda[pts];

                    Handle64 aah;
                    if (sc_idmap_lookup(act_id_map, params.act_map_mask, best_alt_act_id, aah) &&
                        aah.page_idx < act_pg_lim && aah.slot_idx < ACT_PAGE_CAP) {
                        for (uint d = 0u; d < DIM_TILE; ++d)   traj_pages[fp].z_head[fs][d] = act_pages[aah.page_idx].z_geom[aah.slot_idx][d];
                        for (uint d = 0u; d < D_CARRY_V2; ++d) traj_pages[fp].carried_ctx[fs][d] = act_pages[aah.page_idx].h_carry[aah.slot_idx][d];
                        for (uint d = 0u; d < D_MOD_V2; ++d)   traj_pages[fp].mod_summary[fs][d] = act_pages[aah.page_idx].m_snap[aah.slot_idx][d];
                    } else {
                        for (uint d = 0u; d < DIM_TILE; ++d)   traj_pages[fp].z_head[fs][d] = traj_pages[ptp].z_head[pts][d];
                        for (uint d = 0u; d < D_CARRY_V2; ++d) traj_pages[fp].carried_ctx[fs][d] = traj_pages[ptp].carried_ctx[pts][d];
                        for (uint d = 0u; d < D_MOD_V2; ++d)   traj_pages[fp].mod_summary[fs][d] = traj_pages[ptp].mod_summary[pts][d];
                    }
                    uint mix_h = sc_hash64(fork_id ^ best_alt_act_id);
                    for (uint d = 0u; d < DIM_TILE; ++d) {
                        traj_pages[fp].z_vel[fs][d] = (((mix_h >> (d & 31u)) & 1u) != 0u) ? 0.20f : -0.20f;
                    }
                    ulong fork_ready = sc_canon_next_ready_time_bits(
                        params.now_time_bits, reg.cadence_rate, cfg.weak_fork_cadence);
                    traj_pages[fp].next_ready_time_bits[fs] = fork_ready;

                    Handle64 fh = {fork_id, fp, fs, fgen, 0u};
                    if (sc_idmap_insert_concurrent(traj_id_map, params.traj_map_mask, fh)) {
                        atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&traj_pages[fp].active_count), 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&traj_pages[ptp].fork_children_count[pts]), 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(&rt_state->stat_retro_branches_spawned, 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(&rt_state->stat_weak_forks_spawned, 1u, memory_order_relaxed);

                        WorkItem alt;
                        alt.op_type = OP_FRONTIER_PROPAGATE;
                        alt.dim_group_id = w.dim_group_id;
                        alt.segment_id = traj_pages[fp].primary_segment_id[fs];
                        alt.region_id = reg_id;
                        alt._pad0 = 0u;
                        alt.traj_logical_id = fork_id;
                        alt.act_logical_id = best_alt_act_id;
                        alt.node_logical_id = 0ul;
                        alt.dep_act_id = best_alt_act_id;
                        alt.dep_stage_required = STAGE_NONE;
                        alt.expected_traj_gen = fgen;
                        alt.stage_phase = 2u;
                        alt._pad_phase = 0u;
                        alt.event_correlation_id = 0ul;
                        alt.ready_time_bits = fork_ready;
                        alt.expire_time_bits = f64_add_f32_to_bits(fork_ready, 35.0f);
                        alt.priority = traj_pages[fp].priority[fs];
                        alt.prob_env = traj_pages[fp].prob_env[fs];
                        alt.is_rare_protected = w.is_rare_protected;
                        alt.horizon_step = 0u;
                        alt.flags = WFLAG_RETRO_CONTRA;
                        alt._pad1 = 0u;
                        sc_enqueue_next_work(params, rt_state, work_in, alt);
                    } else {
                        traj_pages[fp].logical_id[fs] = 0ul;
                        sc_atomic_set_u8(traj_pages[fp].status, fs, TRAJ_EMPTY);
                    }
                }
            }
        }
        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
    }
}

kernel void k_metal_retro_causal_traverse(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device ActivationPage*        act_pages      [[buffer(4)]],
    device TrajectoryPage*        traj_pages     [[buffer(5)]],
    device EdgePage*              edge_pages     [[buffer(6)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device IdMapEntry*            traj_id_map    [[buffer(10)]],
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
    const uint ph = min(params.batch_header.stage_phase, MAX_STAGE_PHASES - 1u);
    const uint b_slot = (ph * OP_COUNT + uint(params.batch_header.op_type)) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    if (cfg.deterministic_reduction != 0u) {
        if (tg_id != 0u || simd_idx != 0u) return;
        for (uint it = 0u; it < hdr.item_count; ++it) {
            sc_item_retro_causal_traverse(
                params, cfg, rt_state, act_pages, traj_pages, edge_pages,
                act_id_map, traj_id_map, regions, work_in, work_out,
                hdr, it, lane, simd_w);
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;
    sc_item_retro_causal_traverse(
        params, cfg, rt_state, act_pages, traj_pages, edge_pages,
        act_id_map, traj_id_map, regions, work_in, work_out,
        hdr, item_local_idx, lane, simd_w);
}

// ============================================================================
// KERNEL 7: k_metal_plasticity_geom_and_propose
// ============================================================================
// Mirrors pending_preds_buf, enforces strict one-shot correlation+window match,
// refuses to overwrite ACT_FLAG_GROUNDED, updates ALL 6 regional mod_local[0..5]
// dims + law_logits adaptation (when !investigator_fixed && !FREEZE_LAW_SELECTION),
// and honors ALL 9 FreezeMask bits!
// ============================================================================
inline void sc_item_plasticity_geom_and_propose(
    constant MetalDispatchParams& params,
    constant ContinuumConfigV2&   cfg,
    device MetalRuntimeState*     rt_state,
    device NodePage*              node_pages,
    device ActivationPage*        act_pages,
    device EdgePage*              edge_pages,
    device DimGroupPage*          dim_group_pages,
    device const IdMapEntry*      node_id_map,
    device const IdMapEntry*      act_id_map,
    device RegionV2*              regions,
    device WorkItem*              work_in,
    device const WorkItem*        work_out,
    device MorphoProposal*        morpho_proposals,
    device NodeDeltaRecord*       node_deltas,
    device PendingPrediction*     pending_preds,
    device BimodalReadout*        readouts,
    threadgroup float             (&tg_y_pred_bound)[64][D_OUT_V2],
    threadgroup uint*             tg_pred_matched,
    WorkBatchHeader               hdr,
    uint                          item_local_idx,
    uint                          lane,
    uint                          simd_w,
    uint                          simd_idx)
{
    const WorkItem w = work_out[hdr.item_offset + item_local_idx];
    const bool is_quiet = (hdr.op_type == OP_QUIET_CONSOLIDATE);
    const uint reg_id = min(w.region_id, MAX_REGIONS_V2 - 1u);
    RegionV2 reg = regions[reg_id];
    const uint eff_freeze = reg.freeze_mask | cfg.global_freeze_mask;

    if (is_quiet && (eff_freeze & FREEZE_CONSOLIDATION) != 0u) return;

    const uint act_pg_lim = max(params.act_page_count, params.max_act_pages);
    Handle64 act_h, node_h;
    if (!sc_idmap_lookup(act_id_map, params.act_map_mask, w.act_logical_id, act_h)) return;
    if (act_h.page_idx >= act_pg_lim || act_h.slot_idx >= ACT_PAGE_CAP) return;
    if ((act_pages[act_h.page_idx].generation[act_h.slot_idx] & 0x7FFFFFFFu) != act_h.generation) return;

    // Evidence-bound safeguard: strictly require non-imagined OBSERVED activation with HAS_OUT!
    uchar is_img = act_pages[act_h.page_idx].is_imagined_page;
    uchar prov   = act_pages[act_h.page_idx].provenance[act_h.slot_idx];
    uchar aflags = act_pages[act_h.page_idx].flags[act_h.slot_idx];
    if (is_img != 0u || prov != PROV_OBSERVED || (aflags & ACT_FLAG_HAS_OUT) == 0u) {
        if (lane == 0u) atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
        return;
    }

    // Consumed-vs-learning handoff (pp.pred_act_id == act_id && pp.learning_pending != 0)
    // with fallback to open sc_canon_pending_pred_matches for direct non-staged calls.
    if (lane == 0u) {
        tg_pred_matched[simd_idx] = 0u;
        ulong act_time_bits = act_pages[act_h.page_idx].native_time_bits[act_h.slot_idx];
        uint matched_pi = INVALID_U32;
        ulong corr_tok = (w.event_correlation_id != 0ul) ? w.event_correlation_id : w.dep_act_id;

        // First: staged consequence handoff via learning_pending != 0
        for (uint pi = 0u; pi < params.max_pending_preds; ++pi) {
            if (pending_preds[pi].pred_act_id == act_h.logical_id &&
                pending_preds[pi].learning_pending != 0u) {
                if (sc_atomic_claim_learning_pending(&pending_preds[pi])) {
                    matched_pi = pi;
                    for (uint d = 0u; d < D_OUT_V2; ++d) {
                        tg_y_pred_bound[simd_idx][d] = pending_preds[pi].y_pred[d];
                    }
                    pending_preds[pi].valid = 0u;
                    tg_pred_matched[simd_idx] = 1u;
                    atomic_fetch_add_explicit(&rt_state->stat_pending_preds_bound, 1u, memory_order_relaxed);
                    break;
                }
            }
        }

        // Second: open committed PendingPrediction match + stale expiration sweep
        if (matched_pi == INVALID_U32) {
            for (uint pi = 0u; pi < params.max_pending_preds; ++pi) {
                if (pending_preds[pi].valid != 0u && pending_preds[pi].consumed == 0u) {
                    float dt = abs(f64_diff_to_f32(params.now_time_bits, pending_preds[pi].expected_time_bits));
                    float win = f64_bits_to_f32(pending_preds[pi].accept_window_bits);
                    if (dt > win && f64_diff_to_f32(params.now_time_bits, pending_preds[pi].expected_time_bits) > 0.0f) {
                        if (sc_atomic_consume_pending_pred(&pending_preds[pi], true)) {
                            atomic_fetch_add_explicit(&rt_state->stat_pending_preds_expired, 1u, memory_order_relaxed);
                        }
                        continue;
                    }
                }
                if (sc_canon_pending_pred_matches(pending_preds[pi], corr_tok, w.traj_logical_id, act_time_bits)) {
                    if (sc_atomic_consume_pending_pred(&pending_preds[pi], true)) {
                        matched_pi = pi;
                        tg_pred_matched[simd_idx] = 1u;
                        for (uint d = 0u; d < D_OUT_V2; ++d) {
                            tg_y_pred_bound[simd_idx][d] = pending_preds[pi].y_pred[d];
                        }
                        atomic_fetch_add_explicit(&rt_state->stat_pending_preds_bound, 1u, memory_order_relaxed);
                        break;
                    }
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_idx < 64u && tg_pred_matched[simd_idx] == 0u) {
        if (lane == 0u) atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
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

    float mod_gain = sc_clampf(
        1.0f + 0.45f * reg.mod_local[MOD_SURPRISE] + 0.30f * reg.mod_local[MOD_SALIENCE] -
        0.25f * reg.mod_local[MOD_HABITUATION], 0.15f, 2.5f);
    float law_lr_gate = sc_clampf(
        0.55f * reg.law_mix[LAW_PRED_CODE] + 0.30f * reg.law_mix[LAW_FAST_SENS] +
        0.15f * reg.law_mix[LAW_CONSOL_SLOW], 0.10f, 1.5f);
    float meta_gate = 1.0f / (1.0f + 0.35f * node_pages[npg].meta_tag[nsl]);
    float base_lr = is_quiet ? cfg.quiet_consol_lr : (0.08f * reg.lr_scale * mod_gain * law_lr_gate);
    float lr_eff = sc_clampf(base_lr * meta_gate, 0.0f, 0.35f);

    float local_err_sq = 0.0f;
    float err_vec[D_OUT_V2];
    for (uint d = 0u; d < D_OUT_V2; ++d) {
        float y_p = (simd_idx < 64u) ? tg_y_pred_bound[simd_idx][d] : act_pages[act_h.page_idx].y_pred[act_h.slot_idx][d];
        err_vec[d] = act_pages[act_h.page_idx].y_outcome[act_h.slot_idx][d] - y_p;
    }
    for (uint d = lane; d < D_OUT_V2; d += simd_w) {
        local_err_sq += err_vec[d] * err_vec[d];
    }
    float err_norm = sqrt(simd_sum(local_err_sq) / float(D_OUT_V2));

    const bool is_prot_exc = (node_pages[npg].status[nsl] == NODE_PROTECTED_EXCEPTION);
    const float geom_gate = lr_eff * (0.40f + 0.60f * reg.law_mix[LAW_GEOM_FLOW]);

    if (cfg.deterministic_reduction != 0u) {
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
                                         ? (geom_gate * (act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d] -
                                                         node_pages[npg].embed[nsl][d]))
                                         : 0.0f;
                }
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    rec.d_y_proto[d] = ((eff_freeze & FREEZE_WEIGHTS) == 0u && !is_prot_exc)
                                           ? (lr_eff * err_vec[d])
                                           : 0.0f;
                }
                rec.d_fatigue = 0.04f;
                rec.d_meta_tag = (err_norm > 0.35f) ? -0.05f : 0.03f;
                node_deltas[d_idx] = rec;
            }
        }
    } else {
        if ((eff_freeze & FREEZE_GEOMETRY) == 0u) {
            for (uint d = lane; d < DIM_TILE; d += simd_w) {
                float dz = geom_gate * (act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d] -
                                        node_pages[npg].embed[nsl][d]);
                sc_atomic_add_float(&node_pages[npg].embed[nsl][d], dz);
                for (uint g = 0u; g < params.dim_group_page_count; ++g) {
                    if (dim_group_pages[g].node_page_idx == npg && dim_group_pages[g].group_id == 0u) {
                        float disp = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d] - dim_group_pages[g].coords[nsl][d];
                        sc_atomic_ema_clamp_float(&dim_group_pages[g].velocity[nsl][d], 0.80f, 0.20f * disp, -4.0f, 4.0f);
                        float t_prec = 1.0f / max(0.05f, disp * disp + 0.25f);
                        sc_atomic_ema_clamp_float(&dim_group_pages[g].diag_precision[nsl][d], 0.90f, 0.10f * t_prec, 0.2f, 4.0f);
                        break;
                    }
                }
            }
        }
        if ((eff_freeze & FREEZE_WEIGHTS) == 0u && !is_prot_exc) {
            for (uint d = lane; d < D_OUT_V2; d += simd_w) {
                sc_atomic_add_float(&node_pages[npg].y_proto[nsl][d], lr_eff * err_vec[d]);
            }
        }
    }

    if (lane == 0u) {
        // Update ALL 6 regional mod_local[0..5] dims + law_logits adaptation (FREEZE_LAW_SELECTION honored!)
        float novelty = sc_clampf(err_norm, 0.0f, 1.5f);
        float salience = sc_clampf(act_pages[act_h.page_idx].m_snap[act_h.slot_idx][MOD_SALIENCE], 0.0f, 1.5f);
        float unc = sc_clampf(act_pages[act_h.page_idx].uncertainty[act_h.slot_idx], 0.0f, 1.5f);
        sc_canon_update_region_mod_and_laws(
            regions[reg_id], err_norm, novelty, salience, unc,
            is_quiet ? 1.0f : 0.0f, cfg.global_mod_override, eff_freeze);

        // Update DimGroupPage group-0 velocity & diagonal precision when not frozen
        if ((eff_freeze & FREEZE_GEOMETRY) == 0u && cfg.deterministic_reduction != 0u) {
            for (uint g = 0u; g < params.dim_group_page_count; ++g) {
                if (dim_group_pages[g].node_page_idx == npg && dim_group_pages[g].group_id == 0u) {
                    for (uint d = 0u; d < DIM_TILE; ++d) {
                        float disp = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d] - dim_group_pages[g].coords[nsl][d];
                        sc_atomic_ema_clamp_float(&dim_group_pages[g].velocity[nsl][d], 0.80f, 0.20f * disp, -4.0f, 4.0f);
                        float t_prec = 1.0f / max(0.05f, disp * disp + 0.25f);
                        sc_atomic_ema_clamp_float(&dim_group_pages[g].diag_precision[nsl][d], 0.90f, 0.10f * t_prec, 0.2f, 4.0f);
                    }
                    break;
                }
            }
        }

        // Update residual_consistency & mean_err_vec on node
        float dot_e = 0.0f, ne1 = 0.0f, ne2 = 0.0f;
        for (uint o = 0u; o < D_OUT_V2; ++o) {
            float m_o = node_pages[npg].mean_err_vec[nsl][o];
            dot_e += err_vec[o] * m_o;
            ne1 += err_vec[o] * err_vec[o];
            ne2 += m_o * m_o;
            sc_atomic_ema_clamp_float(&node_pages[npg].mean_err_vec[nsl][o], 0.85f, 0.15f * err_vec[o], -10.0f, 10.0f);
        }
        float err_cos = (ne1 > 1e-10f && ne2 > 1e-10f) ? sc_clampf(dot_e * rsqrt(ne1 * ne2), -1.0f, 1.0f) : 0.0f;
        sc_atomic_ema_clamp_float(&node_pages[npg].residual_consistency[nsl], 0.80f, 0.20f * err_cos, -1.0f, 1.0f);

        // Directed EdgePage update or MORPHO_SPAWN_EDGE (honors FREEZE_EDGES & FREEZE_MORPHO_TOPO)
        ulong par_aid = act_pages[act_h.page_idx].parent_act_id[act_h.slot_idx];
        if ((eff_freeze & FREEZE_EDGES) == 0u && par_aid != 0ul) {
            Handle64 pah;
            if (sc_idmap_lookup(act_id_map, params.act_map_mask, par_aid, pah) &&
                pah.page_idx < act_pg_lim && pah.slot_idx < ACT_PAGE_CAP) {
                ulong p_nid = act_pages[pah.page_idx].orig_node_logical_id[pah.slot_idx];
                uint  p_seg = act_pages[pah.page_idx].segment_id[pah.slot_idx];
                if (p_nid != 0ul && p_nid != node_h.logical_id) {
                    bool found_dir = false;
                    for (uint ep = 0u; ep < params.edge_page_count && !found_dir; ++ep) {
                        for (uint es = 0u; es < EDGE_PAGE_CAP; ++es) {
                            if (edge_pages[ep].active[es] != 0u &&
                                edge_pages[ep].src_node_id[es] == p_nid &&
                                edge_pages[ep].dst_node_id[es] == node_h.logical_id) {
                                float rew = sc_clampf(1.0f - err_norm, -0.5f, 1.0f);
                                sc_atomic_add_clamp_float(&edge_pages[ep].weight[es], 0.05f * rew, 0.05f, 2.0f);
                                sc_atomic_ema_clamp_float(&edge_pages[ep].eligibility[es], 0.85f, 0.15f, 0.0f, 1.0f);
                                found_dir = true;
                                break;
                            }
                        }
                    }
                    if (!found_dir && (eff_freeze & FREEZE_MORPHO_TOPO) == 0u) {
                        MorphoProposal sp_edge;
                        sp_edge.kind = MORPHO_SPAWN_EDGE;
                        sp_edge.has_ctx = 0u;
                        sp_edge.dim_group_id = w.dim_group_id;
                        sp_edge.segment_id = (p_seg < MAX_SEGMENTS_V2) ? p_seg : w.segment_id;
                        sp_edge.region_id = reg_id;
                        sp_edge._pad0 = 0u;
                        sp_edge.primary_node_id = p_nid;
                        sp_edge.secondary_node_id = node_h.logical_id;
                        sp_edge.trigger_act_id = act_h.logical_id;
                        sp_edge.score = sc_clampf(1.0f - err_norm, 0.1f, 1.0f);
                        for (uint d = 0u; d < DIM_TILE; ++d) sp_edge.z_target[d] = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
                        for (uint d = 0u; d < D_OBS_V2; ++d) sp_edge.x_proto[d] = 0.0f;
                        for (uint d = 0u; d < D_CTX_V2; ++d) sp_edge.c_proto[d] = 0.0f;
                        for (uint d = 0u; d < D_OUT_V2; ++d) sp_edge.y_target[d] = 0.0f;
                        sp_edge.consequence_mag = salience;
                        sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, sp_edge);
                    }
                }
            }
        }

        // Morphogenesis proposals (honoring FREEZE_MORPHO_TOPO & FREEZE_DIM_EXPANSION)
        if ((eff_freeze & FREEZE_MORPHO_TOPO) == 0u) {
            float res_cons = node_pages[npg].residual_consistency[nsl];
            ulong hits = node_pages[npg].hit_count[nsl];

            if (res_cons < -0.20f && node_pages[npg].err_ema[nsl] > 0.26f && hits >= 4ul) {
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
                sp.score = node_pages[npg].err_ema[nsl];
                for (uint d = 0u; d < DIM_TILE; ++d) sp.z_target[d] = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
                for (uint d = 0u; d < D_OBS_V2; ++d) sp.x_proto[d] = act_pages[act_h.page_idx].x_obs[act_h.slot_idx][d];
                for (uint d = 0u; d < D_CTX_V2; ++d) sp.c_proto[d] = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];
                for (uint d = 0u; d < D_OUT_V2; ++d) sp.y_target[d] = act_pages[act_h.page_idx].y_outcome[act_h.slot_idx][d];
                sp.consequence_mag = salience;
                sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, sp);
            } else if (err_norm > 0.34f && hits >= 3ul) {
                MorphoProposal sr;
                sr.kind = MORPHO_SPROUT_SHADOW;
                sr.has_ctx = (aflags & ACT_FLAG_HAS_CTX) ? 1u : 0u;
                sr.dim_group_id = w.dim_group_id;
                sr.segment_id = w.segment_id;
                sr.region_id = reg_id;
                sr._pad0 = 0u;
                sr.primary_node_id = node_h.logical_id;
                sr.secondary_node_id = 0ul;
                sr.trigger_act_id = act_h.logical_id;
                sr.score = err_norm;
                for (uint d = 0u; d < DIM_TILE; ++d) sr.z_target[d] = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
                for (uint d = 0u; d < D_OBS_V2; ++d) sr.x_proto[d] = act_pages[act_h.page_idx].x_obs[act_h.slot_idx][d];
                for (uint d = 0u; d < D_CTX_V2; ++d) sr.c_proto[d] = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];
                for (uint d = 0u; d < D_OUT_V2; ++d) sr.y_target[d] = act_pages[act_h.page_idx].y_outcome[act_h.slot_idx][d];
                sr.consequence_mag = salience;
                sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, sr);
            }

            if (salience > 1.25f && hits <= 4ul && !is_prot_exc) {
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
                ep.score = salience;
                for (uint d = 0u; d < DIM_TILE; ++d) ep.z_target[d] = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
                for (uint d = 0u; d < D_OBS_V2; ++d) ep.x_proto[d] = act_pages[act_h.page_idx].x_obs[act_h.slot_idx][d];
                for (uint d = 0u; d < D_CTX_V2; ++d) ep.c_proto[d] = act_pages[act_h.page_idx].c_obs[act_h.slot_idx][d];
                for (uint d = 0u; d < D_OUT_V2; ++d) ep.y_target[d] = act_pages[act_h.page_idx].y_outcome[act_h.slot_idx][d];
                ep.consequence_mag = salience;
                sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, ep);
            }
        }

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
            for (uint d = 0u; d < DIM_TILE; ++d) dp.z_target[d] = act_pages[act_h.page_idx].z_geom[act_h.slot_idx][d];
            for (uint d = 0u; d < D_OBS_V2; ++d) dp.x_proto[d] = 0.0f;
            for (uint d = 0u; d < D_CTX_V2; ++d) dp.c_proto[d] = 0.0f;
            for (uint d = 0u; d < D_OUT_V2; ++d) dp.y_target[d] = 0.0f;
            dp.consequence_mag = 0.0f;
            sc_emit_morpho_proposal(rt_state, morpho_proposals, params.max_morpho_proposals, dp);
        }

        // Trigger retrospective causal traversal on surprising contradiction
        if ((eff_freeze & FREEZE_RETRO_CREDIT) == 0u &&
            err_norm > cfg.retro_error_thresh && par_aid != 0ul) {
            WorkItem retro;
            retro.op_type = OP_RETRO_CAUSAL_TRAVERSE;
            retro.dim_group_id = w.dim_group_id;
            retro.segment_id = node_pages[npg].segment_id[nsl];
            retro.region_id = reg_id;
            retro._pad0 = 0u;
            retro.traj_logical_id = w.traj_logical_id;
            retro.act_logical_id = act_h.logical_id;
            retro.node_logical_id = node_h.logical_id;
            retro.dep_act_id = act_h.logical_id;
            retro.dep_stage_required = STAGE_NONE;
            retro.expected_traj_gen = w.expected_traj_gen;
            retro.stage_phase = 2u;
            retro._pad_phase = 0u;
            retro.event_correlation_id = w.event_correlation_id;
            retro.ready_time_bits = sc_canon_next_ready_time_bits(params.now_time_bits, reg.cadence_rate, 1.0f);
            retro.expire_time_bits = f64_add_f32_to_bits(retro.ready_time_bits, 25.0f);
            retro.priority = sc_clampf(err_norm, 0.2f, 1.0f);
            retro.prob_env = act_pages[act_h.page_idx].prob_env[act_h.slot_idx];
            retro.is_rare_protected = (salience > 1.8f) ? 1u : w.is_rare_protected;
            retro.horizon_step = w.horizon_step;
            retro.flags = WFLAG_RETRO_CONTRA;
            retro._pad1 = 0u;
            sc_enqueue_next_work(params, rt_state, work_in, retro);
        }

        // Mark STAGE_PLASTICITY_DONE on activation (NEVER mutates m_snap or y_outcome!)
        device atomic_uint* sm_ptr = reinterpret_cast<device atomic_uint*>(
            &act_pages[act_h.page_idx].stage_completed_mask[act_h.slot_idx]);
        uint prev_sm = atomic_fetch_or_explicit(sm_ptr, STAGE_PLASTICITY_DONE, memory_order_relaxed);
        uint new_sm = prev_sm | STAGE_PLASTICITY_DONE;
        if (w.event_correlation_id != 0ul) {
            for (uint ri = 0u; ri < READOUT_TABLE_CAP; ++ri) {
                if (readouts[ri].status != READOUT_EMPTY &&
                    readouts[ri].event_correlation_id == w.event_correlation_id &&
                    readouts[ri].act_logical_id == act_h.logical_id) {
                    readouts[ri].completed_stage = new_sm;
                    break;
                }
            }
        }

        atomic_fetch_add_explicit(&rt_state->stat_ops_executed, 1u, memory_order_relaxed);
    }
}

kernel void k_metal_plasticity_geom_and_propose(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device NodePage*              node_pages     [[buffer(3)]],
    device ActivationPage*        act_pages      [[buffer(4)]],
    device EdgePage*              edge_pages     [[buffer(6)]],
    device DimGroupPage*          dim_group_pages [[buffer(7)]],
    device const IdMapEntry*      node_id_map    [[buffer(8)]],
    device const IdMapEntry*      act_id_map     [[buffer(9)]],
    device RegionV2*              regions        [[buffer(12)]],
    device WorkItem*              work_in        [[buffer(15)]],
    device const WorkItem*        work_out       [[buffer(16)]],
    device const WorkBatchHeader* batch_headers  [[buffer(17)]],
    device MorphoProposal*        morpho_proposals [[buffer(19)]],
    device NodeDeltaRecord*       node_deltas    [[buffer(20)]],
    device PendingPrediction*     pending_preds  [[buffer(23)]],
    device BimodalReadout*        readouts       [[buffer(26)]],
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_w                                  [[threads_per_simdgroup]],
    uint simd_idx                                [[simdgroup_index_in_threadgroup]],
    uint num_simds                               [[simdgroups_per_threadgroup]])
{
    threadgroup float tg_y_pred_bound[64][D_OUT_V2];
    threadgroup uint  tg_pred_matched[64];

    const uint max_dg = min(max(params.max_dim_groups, 1u), MAX_BATCH_DIM_GROUPS);
    const uint ph = min(params.batch_header.stage_phase, MAX_STAGE_PHASES - 1u);
    const uint b_slot = (ph * OP_COUNT + uint(params.batch_header.op_type)) * max_dg +
                        min(uint(params.batch_header.dim_group_id), max_dg - 1u);
    const WorkBatchHeader hdr = (params.batch_header.item_count == INVALID_U32)
                                    ? batch_headers[b_slot]
                                    : params.batch_header;
    if (cfg.deterministic_reduction != 0u) {
        if (tg_id != 0u || simd_idx != 0u) return;
        for (uint it = 0u; it < hdr.item_count; ++it) {
            sc_item_plasticity_geom_and_propose(
                params, cfg, rt_state, node_pages, act_pages, edge_pages,
                dim_group_pages, node_id_map, act_id_map, regions, work_in, work_out,
                morpho_proposals, node_deltas, pending_preds, readouts,
                tg_y_pred_bound, tg_pred_matched,
                hdr, it, lane, simd_w, simd_idx);
            simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        return;
    }
    const uint item_local_idx = tg_id * num_simds + simd_idx;
    if (item_local_idx >= hdr.item_count) return;
    sc_item_plasticity_geom_and_propose(
        params, cfg, rt_state, node_pages, act_pages, edge_pages,
        dim_group_pages, node_id_map, act_id_map, regions, work_in, work_out,
        morpho_proposals, node_deltas, pending_preds, readouts,
        tg_y_pred_bound, tg_pred_matched,
        hdr, item_local_idx, lane, simd_w, simd_idx);
}

// ============================================================================
// KERNEL 8: k_metal_commit_deltas (Device-Resident Deterministic Commit)
// ============================================================================
// Commits NodeDeltaRecords directly on Metal GPU in canonical
// (node_logical_id, act_logical_id) order:
//   - Updates & normalizes embed + syncs DimGroupPage group-0 coords
//   - Updates & normalizes y_proto (honoring NODE_PROTECTED_EXCEPTION & FREEZE_WEIGHTS)
//   - Clamps fatigue [0,1] & meta_tag [0,4], updates err_ema & maturity
//   - Shadow maturation check (TENTATIVE_SHADOW -> ACTIVE)
//   - Resets rt_state->delta_write_idx = 0
// ZERO host readback/reupload of node_pages or dim_group_pages!
// ============================================================================
kernel void k_metal_commit_deltas(
    constant MetalDispatchParams& params         [[buffer(0)]],
    constant ContinuumConfigV2&   cfg            [[buffer(1)]],
    device MetalRuntimeState*     rt_state       [[buffer(2)]],
    device NodePage*              node_pages     [[buffer(3)]],
    device DimGroupPage*          dim_group_pages [[buffer(7)]],
    device const IdMapEntry*      node_id_map    [[buffer(8)]],
    device const NodeDeltaRecord* node_deltas    [[buffer(20)]],
    uint tid                                     [[thread_index_in_threadgroup]],
    uint tg_size                                 [[threads_per_threadgroup]])
{
    threadgroup uint tg_idx[2048];
    threadgroup uint tg_total_count;

    if (tid == 0u) {
        uint raw_cnt = atomic_load_explicit(&rt_state->delta_write_idx, memory_order_relaxed);
        tg_total_count = min(raw_cnt, params.max_node_deltas);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_count = tg_total_count;
    if (total_count == 0u) return;

    for (uint chunk_base = 0u; chunk_base < total_count; chunk_base += 2048u) {
        const uint count = min(2048u, total_count - chunk_base);

        for (uint i = tid; i < count; i += tg_size) {
            tg_idx[i] = chunk_base + i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel bitonic sort by (node_logical_id, act_logical_id) when deterministic_reduction != 0
        if (cfg.deterministic_reduction != 0u && count > 1u) {
            uint pow2 = 1u;
            while (pow2 < count) pow2 <<= 1u;
            for (uint i = tid + count; i < pow2; i += tg_size) {
                tg_idx[i] = INVALID_U32;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 2u; k <= pow2; k <<= 1u) {
                for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                    for (uint i = tid; i < pow2; i += tg_size) {
                        uint ixj = i ^ j;
                        if (ixj > i) {
                            uint ia = tg_idx[i];
                            uint ib = tg_idx[ixj];
                            bool swap_dir = ((i & k) == 0u);
                            bool a_gt_b = false;
                            if (ia == INVALID_U32 && ib == INVALID_U32) {
                                a_gt_b = false;
                            } else if (ia == INVALID_U32) {
                                a_gt_b = true;
                            } else if (ib == INVALID_U32) {
                                a_gt_b = false;
                            } else {
                                ulong na = node_deltas[ia].node_logical_id;
                                ulong nb = node_deltas[ib].node_logical_id;
                                if (na != nb) {
                                    a_gt_b = (na > nb);
                                } else {
                                    a_gt_b = (node_deltas[ia].act_logical_id > node_deltas[ib].act_logical_id);
                                }
                            }
                            if ((swap_dir && a_gt_b) || (!swap_dir && !a_gt_b && ia != ib)) {
                                // Ensure INVALID_U32 stays at tail in descending/ascending phases cleanly
                                if (!(ia == INVALID_U32 && ib == INVALID_U32)) {
                                    tg_idx[i] = ib;
                                    tg_idx[ixj] = ia;
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Apply each unique node_logical_id run sequentially on one thread (deterministic per-step normalization)
        uint run_id = 0u;
        uint pos = 0u;
        while (pos < count) {
            uint start = pos;
            ulong nid = node_deltas[tg_idx[start]].node_logical_id;
            uint end = start + 1u;
            while (end < count && node_deltas[tg_idx[end]].node_logical_id == nid) {
                end++;
            }

            if ((run_id % tg_size) == tid) {
                Handle64 nh;
                if (sc_resolve_node_handle(node_pages, params.node_page_count,
                                           node_id_map, params.node_map_mask, nid, nh)) {
                    uint npg = nh.page_idx;
                    uint nsl = nh.slot_idx;

                    uint dg0_idx = INVALID_U32;
                    for (uint g = 0u; g < params.dim_group_page_count; ++g) {
                        if (dim_group_pages[g].node_page_idx == npg && dim_group_pages[g].group_id == 0u) {
                            dg0_idx = g;
                            break;
                        }
                    }

                    for (uint r = start; r < end; ++r) {
                        NodeDeltaRecord rec = node_deltas[tg_idx[r]];

                        if ((cfg.global_freeze_mask & FREEZE_GEOMETRY) == 0u) {
                            float n2 = 0.0f;
                            for (uint d = 0u; d < DIM_TILE; ++d) {
                                float v = node_pages[npg].embed[nsl][d] + rec.d_embed[d];
                                node_pages[npg].embed[nsl][d] = v;
                                n2 += v * v;
                            }
                            if (n2 > 1e-10f) {
                                float inv = rsqrt(n2);
                                for (uint d = 0u; d < DIM_TILE; ++d) {
                                    node_pages[npg].embed[nsl][d] *= inv;
                                }
                            }
                            if (dg0_idx != INVALID_U32) {
                                for (uint d = 0u; d < DIM_TILE; ++d) {
                                    dim_group_pages[dg0_idx].coords[nsl][d] = node_pages[npg].embed[nsl][d];
                                }
                            }
                        }

                        if ((cfg.global_freeze_mask & FREEZE_WEIGHTS) == 0u &&
                            node_pages[npg].status[nsl] != NODE_PROTECTED_EXCEPTION) {
                            float n2 = 0.0f;
                            for (uint o = 0u; o < D_OUT_V2; ++o) {
                                float v = node_pages[npg].y_proto[nsl][o] + rec.d_y_proto[o];
                                node_pages[npg].y_proto[nsl][o] = v;
                                n2 += v * v;
                            }
                            if (n2 > 1e-10f) {
                                float inv = rsqrt(n2);
                                for (uint o = 0u; o < D_OUT_V2; ++o) {
                                    node_pages[npg].y_proto[nsl][o] *= inv;
                                }
                            }
                        }

                        node_pages[npg].fatigue[nsl]  = sc_clampf(node_pages[npg].fatigue[nsl] + rec.d_fatigue, 0.0f, 1.0f);
                        node_pages[npg].meta_tag[nsl] = sc_clampf(node_pages[npg].meta_tag[nsl] + rec.d_meta_tag, 0.0f, 4.0f);
                        node_pages[npg].err_ema[nsl]  = 0.85f * node_pages[npg].err_ema[nsl] + 0.15f * rec.err_norm;
                        node_pages[npg].maturity[nsl] = sc_clampf(node_pages[npg].maturity[nsl] + 0.02f, 0.0f, 1.0f);
                    }

                    if (node_pages[npg].status[nsl] == NODE_TENTATIVE_SHADOW &&
                        node_pages[npg].hit_count[nsl] >= 3ul &&
                        node_pages[npg].err_ema[nsl] < 0.38f) {
                        node_pages[npg].status[nsl] = NODE_ACTIVE;
                        node_pages[npg].maturity[nsl] = max(node_pages[npg].maturity[nsl], 0.5f);
                    }
                }
            }
            run_id++;
            pos = end;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        atomic_store_explicit(&rt_state->delta_write_idx, 0u, memory_order_relaxed);
    }
}

// ============================================================================
// KERNEL 9: k_metal_ingest_sensory_event (Bounded Device-Resident Ingress)
// ============================================================================
// Stages ONLY a bounded sensory event packet on GPU without overwriting any
// device-owned hot pages, IdMaps, or frontier items!
// ============================================================================
kernel void k_metal_ingest_sensory_event(
    constant MetalDispatchParams&     params          [[buffer(0)]],
    constant ContinuumConfigV2&       cfg             [[buffer(1)]],
    device MetalRuntimeState*         rt_state        [[buffer(2)]],
    device NodePage*                  node_pages      [[buffer(3)]],
    device ActivationPage*            act_pages       [[buffer(4)]],
    device TrajectoryPage*            traj_pages      [[buffer(5)]],
    device const DimGroupPage*        dim_group_pages [[buffer(7)]],
    device const IdMapEntry*          node_id_map     [[buffer(8)]],
    device IdMapEntry*                act_id_map      [[buffer(9)]],
    device IdMapEntry*                traj_id_map     [[buffer(10)]],
    device const RegionV2*            regions         [[buffer(12)]],
    device const PhysicalSegmentV2*   segments        [[buffer(13)]],
    device WorkItem*                  work_in         [[buffer(15)]],
    device PendingPrediction*         pending_preds   [[buffer(23)]],
    device const SlowManifoldV2*      slow_manifold   [[buffer(24)]],
    constant MetalSensoryEventPacket& pkt             [[buffer(25)]],
    device BimodalReadout*            readouts        [[buffer(26)]],
    device IngressResult*             ingress_result  [[buffer(27)]],
    uint tid                                          [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;

    const uint act_pg_lim = max(params.act_page_count, params.max_act_pages);
    const uint traj_pg_lim = max(params.traj_page_count, params.max_traj_pages);
    uint best_reg = min(pkt.region_id, MAX_REGIONS_V2 - 1u);
    uint best_seg = min(pkt.segment_id, MAX_SEGMENTS_V2 - 1u);

    IngressResult out_res;
    out_res.act_logical_id = 0ul;
    out_res.traj_logical_id = 0ul;
    out_res.node_logical_id = 0ul;
    out_res.bound_pred_act_id = 0ul;
    out_res.accepted = 0u;
    out_res.created_traj = 0u;
    out_res.pending_pred_registered = 0u;
    out_res.pad = 0u;
    out_res._pad_tail = 0u;

    // 1. Bind consequence to matching committed PendingPrediction (strict one-shot + exact correlation + window)
    //    NEVER mutates m_snap! Sets consumed=1 & learning_pending=1 for staged OP_PLASTICITY_GEOM_UPD handoff.
    ulong bound_pred_aid = 0ul;
    if (pkt.has_consequence != 0u) {
        uint best_pi = INVALID_U32;
        float best_dt = 1e30f;
        for (uint pi = 0u; pi < params.max_pending_preds; ++pi) {
            if (!sc_canon_pending_pred_matches(
                    pending_preds[pi], pkt.event_correlation_id, pkt.target_traj_id, pkt.event_time_bits)) {
                continue;
            }
            float dt = abs(f64_diff_to_f32(pkt.event_time_bits, pending_preds[pi].expected_time_bits));
            if (dt < best_dt) {
                best_dt = dt;
                best_pi = pi;
            }
        }
        if (best_pi != INVALID_U32 && sc_atomic_consume_pending_pred(&pending_preds[best_pi], false)) {
            ulong pred_aid = pending_preds[best_pi].pred_act_id;
            ulong pred_tid = pending_preds[best_pi].traj_id;
            ulong pred_nid = pending_preds[best_pi].target_node_id;
            float p_env    = pending_preds[best_pi].prob_env;
            ulong pp_corr  = pending_preds[best_pi].event_correlation_id;
            pending_preds[best_pi].learning_pending = 1u;

            Handle64 ah;
            if (sc_idmap_lookup(act_id_map, params.act_map_mask, pred_aid, ah) &&
                ah.page_idx < act_pg_lim && ah.slot_idx < ACT_PAGE_CAP &&
                act_pages[ah.page_idx].is_imagined_page == 0u &&
                (act_pages[ah.page_idx].flags[ah.slot_idx] & ACT_FLAG_GROUNDED) == 0u) {
                uint s = ah.slot_idx;
                for (uint d = 0u; d < D_OUT_V2; ++d) {
                    act_pages[ah.page_idx].y_outcome[s][d] = pkt.y_obs[d];
                }
                act_pages[ah.page_idx].consequence_mag[s] = pkt.consequence_mag;
                act_pages[ah.page_idx].provenance[s] = PROV_OBSERVED;
                sc_atomic_or_u8(act_pages[ah.page_idx].flags, s, ACT_FLAG_HAS_OUT | ACT_FLAG_GROUNDED);
                device atomic_uint* sm_ptr = reinterpret_cast<device atomic_uint*>(
                    &act_pages[ah.page_idx].stage_completed_mask[s]);
                uint prev_sm = atomic_fetch_or_explicit(sm_ptr, STAGE_GROUNDED, memory_order_relaxed);
                uint new_sm = prev_sm | STAGE_GROUNDED;
                sc_idmap_insert_concurrent(
                    act_id_map, params.act_map_mask,
                    Handle64{pred_aid, ah.page_idx, s, ah.generation, ah.flags | HFLAG_OBSERVED_IMMUT});

                // Mark grounding_accepted on matching transaction readout (if present)
                ulong match_corr = (pkt.event_correlation_id != 0ul) ? pkt.event_correlation_id : pp_corr;
                if (match_corr != 0ul) {
                    for (uint ri = 0u; ri < READOUT_TABLE_CAP; ++ri) {
                        if (readouts[ri].status != READOUT_EMPTY &&
                            readouts[ri].event_correlation_id == match_corr &&
                            readouts[ri].act_logical_id == pred_aid) {
                            readouts[ri].grounding_accepted = 1u;
                            readouts[ri].completed_stage = new_sm;
                            break;
                        }
                    }
                }

                uint upd_reg = act_pages[ah.page_idx].segment_id[s] % MAX_REGIONS_V2;
                uint upd_tgen = 0u;
                if (pred_tid != 0ul) {
                    Handle64 tth;
                    if (sc_idmap_lookup(traj_id_map, params.traj_map_mask, pred_tid, tth) &&
                        tth.page_idx < traj_pg_lim && tth.slot_idx < TRAJ_PAGE_CAP &&
                        traj_pages[tth.page_idx].generation[tth.slot_idx] == tth.generation) {
                        uint tr = traj_pages[tth.page_idx].primary_region_id[tth.slot_idx];
                        if (tr < MAX_REGIONS_V2) upd_reg = tr;
                        upd_tgen = traj_pages[tth.page_idx].generation[tth.slot_idx];
                    }
                }
                ulong target_nid = (pred_nid != 0ul) ? pred_nid : act_pages[ah.page_idx].orig_node_logical_id[s];

                WorkItem upd;
                upd.op_type = OP_PLASTICITY_GEOM_UPD;
                upd.dim_group_id = 0u;
                upd.segment_id = act_pages[ah.page_idx].segment_id[s];
                upd.region_id = upd_reg;
                upd._pad0 = 0u;
                upd.traj_logical_id = pred_tid;
                upd.act_logical_id = pred_aid;
                upd.node_logical_id = target_nid;
                upd.dep_act_id = pred_aid;
                upd.dep_stage_required = STAGE_GROUNDED;
                upd.expected_traj_gen = upd_tgen;
                upd.stage_phase = 3u;
                upd._pad_phase = 0u;
                upd.event_correlation_id = match_corr;
                upd.ready_time_bits = pkt.event_time_bits;
                upd.expire_time_bits = f64_add_f32_to_bits(pkt.event_time_bits, 20.0f);
                upd.priority = sc_clampf(0.55f + 0.15f * pkt.consequence_mag, 0.2f, 1.0f);
                upd.prob_env = p_env;
                upd.is_rare_protected = (pkt.consequence_mag > 1.8f) ? 1u : 0u;
                upd.horizon_step = 0u;
                upd.flags = WFLAG_CONSEQUENCE_EVENT;
                upd._pad1 = 0u;
                sc_enqueue_next_work(params, rt_state, work_in, upd);

                bound_pred_aid = pred_aid;
                out_res.act_logical_id = pred_aid;
                out_res.traj_logical_id = pred_tid;
                out_res.node_logical_id = target_nid;
                out_res.bound_pred_act_id = pred_aid;
                out_res.accepted = 1u;
            } else {
                pending_preds[best_pi].learning_pending = 0u;
                pending_preds[best_pi].valid = 0u;
            }
        }
    }

    // 2. Device-side end-to-end staged sensory input ingress (ZERO full-state H2D overwrite)
    if (pkt.has_input != 0u) {
        float x_loc[D_OBS_V2];
        float c_loc[D_CTX_V2];
        for (uint d = 0u; d < D_OBS_V2; ++d) x_loc[d] = pkt.x_obs[d];
        for (uint d = 0u; d < D_CTX_V2; ++d) c_loc[d] = pkt.c_obs[d];
        float z_in[DIM_TILE];
        sc_canon_project_obs_to_z(x_loc, c_loc, pkt.has_ctx, z_in);

        // 2a. Device-side native segment + node routing (matches CPU/CUDA canonical routing)
        const float denom_s = max(2.0f * cfg.spatial_sigma * cfg.spatial_sigma, 1e-4f);
        float best_seg_aff = -1.0f;
        best_seg = 0u;
        for (uint s = 0u; s < MAX_SEGMENTS_V2; ++s) {
            if (segments[s].local_page_count == 0u && segments[s].active_node_count == 0u) continue;
            float sd2 = 0.0f;
            for (uint d = 0u; d < DIM_TILE; ++d) {
                float diff = z_in[d] - segments[s].centroid_geom[d];
                sd2 += diff * diff;
            }
            float aff = exp(-sd2 / denom_s);
            if (aff > best_seg_aff) {
                best_seg_aff = aff;
                best_seg = s;
            }
        }
        best_reg = best_seg % MAX_REGIONS_V2;

        ulong best_node_id = 0ul;
        uint  best_npg = INVALID_U32;
        uint  best_nsl = INVALID_U32;
        float min_d2 = 1e30f;
        float min_d = 1e9f;
        bool node_matched = false;

        if (pkt.target_node_id != 0ul) {
            Handle64 nh;
            if (sc_resolve_node_handle(node_pages, params.node_page_count,
                                       node_id_map, params.node_map_mask, pkt.target_node_id, nh)) {
                best_node_id = nh.logical_id;
                best_npg = nh.page_idx;
                best_nsl = nh.slot_idx;
                best_seg = min(node_pages[best_npg].segment_id[best_nsl], MAX_SEGMENTS_V2 - 1u);
                min_d2 = 0.0f;
                min_d = 0.0f;
                node_matched = true;
            }
        }
        if (!node_matched) {
            ulong cand_nid = 0ul;
            PhysicalSegmentV2 seg0 = segments[best_seg];
            uint seg_lim = 1u + min(seg0.neighbor_seg_count, 8u);
            for (uint si = 0u; si < seg_lim; ++si) {
                uint csid = (si == 0u) ? best_seg : min(seg0.neighbor_segs[si - 1u], MAX_SEGMENTS_V2 - 1u);
                PhysicalSegmentV2 cseg = segments[csid];
                uint lpc = min(cseg.local_page_count, 8u);
                for (uint pi = 0u; pi < lpc; ++pi) {
                    uint npg = cseg.local_node_pages[pi];
                    if (npg >= params.node_page_count) continue;
                    uint dg0_idx = INVALID_U32;
                    uint dg_extra_idx = INVALID_U32;
                    for (uint g = 0u; g < params.dim_group_page_count; ++g) {
                        if (dim_group_pages[g].node_page_idx == npg) {
                            if (dim_group_pages[g].group_id == 0u) dg0_idx = g;
                            else if (dg_extra_idx == INVALID_U32) dg_extra_idx = g;
                        }
                    }
                    for (uint sl = 0u; sl < NODE_PAGE_CAP; ++sl) {
                        uchar st = node_pages[npg].status[sl];
                        if (st != NODE_ACTIVE && st != NODE_TENTATIVE_SHADOW && st != NODE_PROTECTED_EXCEPTION) continue;
                        if (node_pages[npg].logical_id[sl] == 0ul) continue;
                        float d2 = 0.0f;
                        for (uint d = 0u; d < DIM_TILE; ++d) {
                            float nc = (dg0_idx != INVALID_U32) ? dim_group_pages[dg0_idx].coords[sl][d] : node_pages[npg].embed[sl][d];
                            float pr = (dg0_idx != INVALID_U32 && dim_group_pages[dg0_idx].diag_precision[sl][d] > 0.05f)
                                           ? dim_group_pages[dg0_idx].diag_precision[sl][d]
                                           : 1.0f;
                            float diff = z_in[d] - nc;
                            d2 += pr * diff * diff;
                        }
                        if (dg_extra_idx != INVALID_U32 && node_pages[npg].dim_group_count[sl] > 1u) {
                            uint edims = min(dim_group_pages[dg_extra_idx].active_dims, DIM_TILE);
                            for (uint d = 0u; d < edims; ++d) {
                                float diff = z_in[d] - dim_group_pages[dg_extra_idx].coords[sl][d];
                                d2 += 0.5f * diff * diff;
                            }
                        }
                        if (d2 < min_d2) {
                            min_d2 = d2;
                            cand_nid = node_pages[npg].logical_id[sl];
                            best_npg = npg;
                            best_nsl = sl;
                        }
                    }
                }
            }
            if (cand_nid == 0ul) {
                for (uint npg = 0u; npg < params.node_page_count; ++npg) {
                    for (uint sl = 0u; sl < NODE_PAGE_CAP; ++sl) {
                        uchar st = node_pages[npg].status[sl];
                        if (st != NODE_ACTIVE && st != NODE_TENTATIVE_SHADOW && st != NODE_PROTECTED_EXCEPTION) continue;
                        if (node_pages[npg].logical_id[sl] == 0ul) continue;
                        float d2 = 0.0f;
                        for (uint d = 0u; d < DIM_TILE; ++d) {
                            float diff = z_in[d] - node_pages[npg].embed[sl][d];
                            d2 += diff * diff;
                        }
                        if (d2 < min_d2) {
                            min_d2 = d2;
                            cand_nid = node_pages[npg].logical_id[sl];
                            best_npg = npg;
                            best_nsl = sl;
                        }
                    }
                }
            }
            if (cand_nid != 0ul) {
                min_d = sqrt(max(min_d2, 0.0f));
                node_matched = (min_d <= cfg.geom_unrepresented_thresh);
                best_node_id = node_matched ? cand_nid : 0ul;
            }
        }
        if (best_npg != INVALID_U32) {
            float best_rw = -1.0f;
            for (uint r = 0u; r < MAX_REGIONS_V2; ++r) {
                float rw = node_pages[best_npg].region_weights[best_nsl][r];
                if (rw > best_rw) {
                    best_rw = rw;
                    best_reg = r;
                }
            }
        }
        RegionV2 reg = regions[best_reg];

        // 2b. Device-side native trajectory select or create (matches CPU/CUDA)
        ulong traj_id = pkt.target_traj_id;
        Handle64 th;
        bool has_traj = false;
        uchar created_traj = 0u;

        if (traj_id != 0ul &&
            sc_idmap_lookup(traj_id_map, params.traj_map_mask, traj_id, th) &&
            th.page_idx < traj_pg_lim && th.slot_idx < TRAJ_PAGE_CAP &&
            traj_pages[th.page_idx].generation[th.slot_idx] == th.generation) {
            has_traj = true;
        }
        if (!has_traj && traj_id == 0ul) {
            uint cur_tp_cnt = min(atomic_load_explicit(&rt_state->traj_page_count, memory_order_relaxed),
                                  params.max_traj_pages);
            uint match_tp = INVALID_U32;
            uint match_ts = INVALID_U32;
            float best_t_aff = 0.62f;
            for (uint tp = 0u; tp < cur_tp_cnt; ++tp) {
                for (uint ts = 0u; ts < TRAJ_PAGE_CAP; ++ts) {
                    if (traj_pages[tp].logical_id[ts] == 0ul) continue;
                    if (traj_pages[tp].status[ts] != TRAJ_ACTIVE) continue;
                    if (traj_pages[tp].primary_segment_id[ts] != best_seg) continue;
                    float td2 = 0.0f;
                    for (uint d = 0u; d < DIM_TILE; ++d) {
                        float diff = z_in[d] - traj_pages[tp].z_head[ts][d];
                        td2 += diff * diff;
                    }
                    float taff = exp(-td2 / denom_s);
                    if (taff > best_t_aff) {
                        best_t_aff = taff;
                        match_tp = tp;
                        match_ts = ts;
                    }
                }
            }
            if (match_tp != INVALID_U32) {
                traj_id = traj_pages[match_tp].logical_id[match_ts];
                th = Handle64{traj_id, match_tp, match_ts, traj_pages[match_tp].generation[match_ts], 0u};
                has_traj = true;
            }
        }
        if (!has_traj) {
            uint new_tp = INVALID_U32, new_ts = INVALID_U32, new_tgen = 1u;
            if (sc_alloc_traj_slot(params, rt_state, traj_pages, traj_id_map, new_tp, new_ts, new_tgen)) {
                traj_id = sc_alloc_device_logical_id(rt_state);
                sc_atomic_set_u8(traj_pages[new_tp].status, new_ts, TRAJ_ACTIVE);
                traj_pages[new_tp].logical_id[new_ts] = traj_id;
                traj_pages[new_tp].root_act_id[new_ts] = 0ul;
                traj_pages[new_tp].head_act_id[new_ts] = 0ul;
                traj_pages[new_tp].branched_from_act_id[new_ts] = 0ul;
                traj_pages[new_tp].parent_traj_id[new_ts] = 0ul;
                traj_pages[new_tp].converged_into_traj_id[new_ts] = 0ul;
                traj_pages[new_tp].primary_region_id[new_ts] = best_reg;
                traj_pages[new_tp].primary_segment_id[new_ts] = best_seg;
                traj_pages[new_tp].length[new_ts] = 0u;
                traj_pages[new_tp].horizon_depth[new_ts] = 0u;
                traj_pages[new_tp].max_horizon_budget[new_ts] = min(4u, max(params.max_horizon_cap, 1u));
                traj_pages[new_tp].revision_count[new_ts] = 0u;
                traj_pages[new_tp].fork_children_count[new_ts] = 0u;
                traj_pages[new_tp].created_time_bits[new_ts] = pkt.event_time_bits;
                traj_pages[new_tp].last_active_time_bits[new_ts] = pkt.event_time_bits;
                traj_pages[new_tp].next_ready_time_bits[new_ts] = pkt.event_time_bits;
                traj_pages[new_tp].prob_env[new_ts] = 0.5f;
                traj_pages[new_tp].energy[new_ts] = 0.85f;
                traj_pages[new_tp].priority[new_ts] = 0.60f;
                traj_pages[new_tp].eligibility[new_ts] = 1.0f;
                traj_pages[new_tp].cadence_scale[new_ts] = 1.0f;
                traj_pages[new_tp].temporal_tau[new_ts] = max(reg.temporal_decay_tau, 1.0f);
                traj_pages[new_tp].depth_lambda[new_ts] = 6.0f;
                traj_pages[new_tp].uncertainty[new_ts] = 0.45f;
                traj_pages[new_tp].cumulative_surprise[new_ts] = 0.0f;
                traj_pages[new_tp].expected_info_gain[new_ts] = 0.0f;
                for (uint d = 0u; d < DIM_TILE; ++d) {
                    traj_pages[new_tp].z_head[new_ts][d] = z_in[d];
                    traj_pages[new_tp].z_vel[new_ts][d] = 0.0f;
                }
                for (uint d = 0u; d < D_CARRY_V2; ++d) traj_pages[new_tp].carried_ctx[new_ts][d] = 0.0f;
                for (uint d = 0u; d < D_MOD_V2; ++d)   traj_pages[new_tp].mod_summary[new_ts][d] = reg.mod_local[d];
                for (uint d = 0u; d < D_OUT_V2; ++d)   traj_pages[new_tp].last_y_pred[new_ts][d] = 0.0f;

                th = Handle64{traj_id, new_tp, new_ts, new_tgen, 0u};
                if (sc_idmap_insert_concurrent(traj_id_map, params.traj_map_mask, th)) {
                    atomic_fetch_add_explicit(
                        reinterpret_cast<device atomic_uint*>(&traj_pages[new_tp].active_count),
                        1u, memory_order_relaxed);
                    has_traj = true;
                    created_traj = 1u;
                } else {
                    traj_pages[new_tp].logical_id[new_ts] = 0ul;
                    sc_atomic_set_u8(traj_pages[new_tp].status, new_ts, TRAJ_EMPTY);
                    traj_id = 0ul;
                }
            }
        }

        // 2c. Allocate real device-side observed Activation
        uint apidx = INVALID_U32, asidx = INVALID_U32, agen = 1u;
        if (!sc_alloc_act_slot(params, rt_state, act_pages, 0u, apidx, asidx, agen)) {
            *ingress_result = out_res;
            return;
        }

        ulong act_id = (pkt.act_logical_id != 0ul) ? pkt.act_logical_id : sc_alloc_device_logical_id(rt_state);
        ulong prev_head = 0ul;
        uint prev_depth = 0u;
        uint traj_gen = 0u;
        if (has_traj) {
            traj_gen = th.generation;
            prev_head = traj_pages[th.page_idx].head_act_id[th.slot_idx];
            Handle64 pah;
            if (prev_head != 0ul && sc_idmap_lookup(act_id_map, params.act_map_mask, prev_head, pah) &&
                pah.page_idx < act_pg_lim && pah.slot_idx < ACT_PAGE_CAP) {
                prev_depth = act_pages[pah.page_idx].causal_depth[pah.slot_idx];
            }
        }

        uchar fl = ACT_FLAG_HAS_IN | (pkt.has_ctx != 0u ? ACT_FLAG_HAS_CTX : 0u);
        act_pages[apidx].logical_id[asidx] = act_id;
        act_pages[apidx].stage_completed_mask[asidx] = STAGE_INGESTED;
        act_pages[apidx].traj_logical_id[asidx] = traj_id;
        act_pages[apidx].parent_act_id[asidx] = prev_head;
        act_pages[apidx].alt_parent_act_id[asidx] = 0ul;
        act_pages[apidx].causal_succ_count[asidx] = 0u;
        for (uint k = 0u; k < CAUSAL_SUCC_CAP; ++k) act_pages[apidx].causal_succ_ids[asidx][k] = 0ul;
        act_pages[apidx].orig_node_logical_id[asidx] = best_node_id;
        act_pages[apidx].orig_geom_version[asidx] = max(params.geom_version, 1u);
        act_pages[apidx].segment_id[asidx] = best_seg;
        act_pages[apidx].law_version[asidx] = max(params.law_version, 1u);
        act_pages[apidx].causal_depth[asidx] = (prev_head != 0ul) ? (prev_depth + 1u) : 0u;
        act_pages[apidx].native_time_bits[asidx] = pkt.event_time_bits;
        act_pages[apidx].provenance[asidx] = PROV_OBSERVED;
        act_pages[apidx].flags[asidx] = fl;
        act_pages[apidx].energy[asidx] = 0.85f;
        act_pages[apidx].phase_re[asidx] = reg.phase_re;
        act_pages[apidx].phase_im[asidx] = reg.phase_im;
        act_pages[apidx].prob_env[asidx] = 0.5f;
        act_pages[apidx].uncertainty[asidx] = 0.45f;
        act_pages[apidx].priority[asidx] = 0.60f;
        act_pages[apidx].consequence_mag[asidx] = 0.0f;
        act_pages[apidx].credit_weight[asidx] = 1.0f;
        for (uint d = 0u; d < DIM_TILE; ++d) {
            act_pages[apidx].z_geom[asidx][d] = z_in[d];
            act_pages[apidx].z_pred_next[asidx][d] = z_in[d];
        }
        for (uint d = 0u; d < D_OBS_V2; ++d) act_pages[apidx].x_obs[asidx][d] = x_loc[d];
        for (uint d = 0u; d < D_CTX_V2; ++d) act_pages[apidx].c_obs[asidx][d] = c_loc[d];
        for (uint d = 0u; d < D_MOD_V2; ++d) act_pages[apidx].m_snap[asidx][d] = reg.mod_local[d];
        for (uint d = 0u; d < D_CARRY_V2; ++d) {
            act_pages[apidx].h_carry[asidx][d] = has_traj ? traj_pages[th.page_idx].carried_ctx[th.slot_idx][d] : 0.0f;
        }
        float y_init[D_OUT_V2];
        for (uint d = 0u; d < D_OUT_V2; ++d) y_init[d] = 0.0f;
        if (node_matched && best_npg != INVALID_U32) {
            sc_node_local_predict(node_pages[best_npg], best_nsl, x_loc, y_init);
        } else {
            sc_canon_slow_manifold_eval(*slow_manifold, x_loc, c_loc, y_init);
        }
        for (uint d = 0u; d < D_OUT_V2; ++d) {
            act_pages[apidx].y_pred[asidx][d] = y_init[d];
            act_pages[apidx].y_outcome[asidx][d] = 0.0f;
        }
        sc_finish_act_slot_claim(act_pages, apidx, asidx, agen);

        sc_idmap_insert_concurrent(
            act_id_map, params.act_map_mask,
            Handle64{act_id, apidx, asidx, agen, 0u});
        sc_append_causal_succ(params, act_pages, act_id_map, prev_head, act_id);

        // Update matched node hit_count & hist_refs ring ONLY when node_matched!
        if (node_matched && best_npg != INVALID_U32) {
            node_pages[best_npg].hit_count[best_nsl] += 1ul;
            if (node_pages[best_npg].first_hit_time_bits[best_nsl] == 0ul) {
                node_pages[best_npg].first_hit_time_bits[best_nsl] = pkt.event_time_bits;
            }
            node_pages[best_npg].last_hit_time_bits[best_nsl] = pkt.event_time_bits;
            uint rhead = node_pages[best_npg].ref_head[best_nsl] % NODE_REF_RING;
            NodeRefSlot nref;
            nref.act_logical_id = act_id;
            nref.traj_logical_id = traj_id;
            nref.act_page_idx = apidx;
            nref.act_slot_idx = asidx;
            nref.act_generation = agen;
            nref.native_time = f64_bits_to_f32(pkt.event_time_bits);
            node_pages[best_npg].hist_refs[best_nsl][rhead] = nref;
            node_pages[best_npg].ref_head[best_nsl] = (rhead + 1u) % NODE_REF_RING;
            if (node_pages[best_npg].ref_count[best_nsl] < NODE_REF_RING) {
                node_pages[best_npg].ref_count[best_nsl] += 1u;
            }
        }

        // Update trajectory head, length, z_head, z_vel
        if (has_traj) {
            if (traj_pages[th.page_idx].root_act_id[th.slot_idx] == 0ul) {
                traj_pages[th.page_idx].root_act_id[th.slot_idx] = act_id;
            }
            traj_pages[th.page_idx].head_act_id[th.slot_idx] = act_id;
            traj_pages[th.page_idx].length[th.slot_idx] += 1u;
            traj_pages[th.page_idx].primary_region_id[th.slot_idx] = best_reg;
            traj_pages[th.page_idx].primary_segment_id[th.slot_idx] = best_seg;
            sc_atomic_set_u8(traj_pages[th.page_idx].status, th.slot_idx, TRAJ_ACTIVE);
            traj_pages[th.page_idx].last_active_time_bits[th.slot_idx] = pkt.event_time_bits;
            for (uint d = 0u; d < DIM_TILE; ++d) {
                float zold = traj_pages[th.page_idx].z_head[th.slot_idx][d];
                traj_pages[th.page_idx].z_vel[th.slot_idx][d] =
                    0.65f * traj_pages[th.page_idx].z_vel[th.slot_idx][d] + 0.35f * (z_in[d] - zold);
                traj_pages[th.page_idx].z_head[th.slot_idx][d] = z_in[d];
            }
        }

        ulong corr_id = (pkt.event_correlation_id != 0ul) ? pkt.event_correlation_id : act_id;

        // 2d. Register one-shot PendingPrediction (pred_committed=0, learning_pending=0)
        uchar pp_reg = 0u;
        if (params.max_pending_preds > 0u) {
            uint dst_pi = 0u;
            for (uint pi = 0u; pi < params.max_pending_preds; ++pi) {
                if (pending_preds[pi].valid == 0u && pending_preds[pi].learning_pending == 0u) {
                    dst_pi = pi;
                    break;
                }
                if (pending_preds[pi].learning_pending == 0u &&
                    (pending_preds[dst_pi].learning_pending != 0u ||
                     f64_diff_to_f32(pending_preds[pi].expected_time_bits,
                                     pending_preds[dst_pi].expected_time_bits) < 0.0f)) {
                    dst_pi = pi;
                }
            }
            PendingPrediction pp;
            pp.valid = 1u;
            pp.consumed = 0u;
            pp.is_same_event = 0u;
            pp.provenance = PROV_INFERRED;
            pp.pred_committed = 0u;
            pp.learning_pending = 0u;
            pp.pad_pp[0] = 0u;
            pp.pad_pp[1] = 0u;
            pp.event_correlation_id = corr_id;
            pp.pred_act_id = act_id;
            pp.traj_id = traj_id;
            pp.target_node_id = best_node_id;
            pp.created_time_bits = pkt.event_time_bits;
            pp.expected_time_bits = f64_add_f32_to_bits(pkt.event_time_bits, 1.0f);
            pp.accept_window_bits = f32_to_f64_bits(2.5f);
            pp.horizon_step = 1u;
            pp.prob_env = 0.5f;
            pp.uncertainty = 0.45f;
            for (uint d = 0u; d < DIM_TILE; ++d) pp.z_pred[d] = z_in[d];
            for (uint d = 0u; d < D_OUT_V2; ++d) pp.y_pred[d] = y_init[d];
            for (uint d = 0u; d < D_CTX_V2; ++d) pp.c_ctx[d] = c_loc[d];
            pp._pad1 = 0u;
            pending_preds[dst_pi] = pp;
            pp_reg = 1u;
        }

        // 2e. Initialize transaction-scoped readout slot (READOUT_PENDING, STAGE_INGESTED, has_horizon2=0)
        uint rslot = sc_select_readout_slot(readouts, corr_id);
        BimodalReadout rd;
        rd.event_correlation_id = corr_id;
        rd.act_logical_id = act_id;
        rd.traj_logical_id = traj_id;
        rd.completed_stage = STAGE_INGESTED;
        rd.status = READOUT_PENDING;
        rd.has_horizon2 = 0u;
        rd.grounding_accepted = 0u;
        rd.pad_r = 0u;
        for (uint d = 0u; d < D_OUT_V2; ++d) {
            rd.y_mode1[d] = 0.0f;
            rd.y_mode2[d] = 0.0f;
            rd.y_horizon2[d] = 0.0f;
        }
        rd.p_mode1 = 1.0f;
        rd.prob_env = 0.5f;
        rd.confidence = 0.5f;
        rd.uncertainty = 0.5f;
        rd.priority = 0.25f;
        rd._pad_tail = 0u;
        readouts[rslot] = rd;

        // 2f. Enqueue OP_GEOM_PREDICT_RESOLVE (stage_phase=0, dep_stage_required=STAGE_INGESTED)
        const float nov = sc_clampf(min_d, 0.0f, 1.5f);
        WorkItem wg;
        wg.op_type = OP_GEOM_PREDICT_RESOLVE;
        wg.dim_group_id = 0u;
        wg.segment_id = best_seg;
        wg.region_id = best_reg;
        wg._pad0 = 0u;
        wg.traj_logical_id = traj_id;
        wg.act_logical_id = act_id;
        wg.node_logical_id = best_node_id;
        wg.dep_act_id = act_id;
        wg.dep_stage_required = STAGE_INGESTED;
        wg.expected_traj_gen = traj_gen;
        wg.stage_phase = 0u;
        wg._pad_phase = 0u;
        wg.event_correlation_id = corr_id;
        wg.ready_time_bits = pkt.event_time_bits;
        wg.expire_time_bits = f64_add_f32_to_bits(pkt.event_time_bits, 20.0f);
        wg.priority = sc_clampf(0.65f + 0.20f * nov, 0.2f, 1.0f);
        wg.prob_env = 0.5f;
        wg.is_rare_protected = (nov > cfg.geom_unrepresented_thresh) ? 1u : 0u;
        wg.horizon_step = 0u;
        wg.flags = WFLAG_RESOLVE_HEAD;
        wg._pad1 = 0u;
        sc_enqueue_next_work(params, rt_state, work_in, wg);

        out_res.act_logical_id = act_id;
        out_res.traj_logical_id = traj_id;
        out_res.node_logical_id = best_node_id;
        out_res.bound_pred_act_id = bound_pred_aid;
        out_res.accepted = 1u;
        out_res.created_traj = created_traj;
        out_res.pending_pred_registered = pp_reg;
    }

    *ingress_result = out_res;
    (void)cfg;
}
