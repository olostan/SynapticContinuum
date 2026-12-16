// ============================================================================
// ContinuumGPU v3 Semantic Foundation — Apple Metal 3.0 Engine (Step L2)
// GPU-First Design B+D (256 nodes/tile, 128 threads/tile, 16 KB TG SRAM +
// Matryoshka-256 fine refinement), 11-Test GPU Acceptance Suite (G01–G11),
// and Short Resident Metal Smoke.
// ============================================================================
// Compile on Apple Silicon (M5 Pro):
//   clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src/gpu_first \
//     experiments/EXP-0012-regenerative-computational-media/src/gpu_first/continuum_v3s_metal.mm \
//     -o continuum_v3s_metal
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "continuum_v3_semantic_contract.hpp"
#include "continuum_v3s_ref.hpp"

using namespace so19::v3s;

// ----------------------------------------------------------------------------
// Compile-time ABI verification against MSL 3.0 struct definitions
// ----------------------------------------------------------------------------
static_assert(sizeof(_Float16) == 2, "_Float16 must be 16-bit IEEE half");
static_assert(sizeof(GeometryKey) == 8, "GeometryKey layout mismatch");
static_assert(sizeof(HotRef) == 16, "HotRef layout mismatch");
static_assert(sizeof(ColdRef) == 32, "ColdRef layout mismatch");
static_assert(sizeof(MicroInstrS3) == 8, "MicroInstrS3 layout mismatch");
static_assert(sizeof(MicroProgramV3S) == 176, "MicroProgramV3S layout mismatch");
static_assert(sizeof(NodeHistEntry) == 64, "NodeHistEntry layout mismatch");
static_assert(sizeof(EdgeV3S) == 160, "EdgeV3S layout mismatch");
static_assert(offsetof(NodeV3S, hist_refs) == 192, "NodeV3S::hist_refs offset mismatch");
static_assert(sizeof(NodeV3S) == 1984, "NodeV3S layout mismatch");
static_assert(sizeof(NodeRemapRecord) == 24, "NodeRemapRecord layout mismatch");
static_assert(sizeof(ActRecordV3S) == 640, "ActRecordV3S layout mismatch");
static_assert(sizeof(ColdSummaryV3S) == 496, "ColdSummaryV3S layout mismatch");
static_assert(sizeof(PendingPredV3S) == 496, "PendingPredV3S layout mismatch");
static_assert(offsetof(PendingPredV3S, lifecycle) == 72, "PendingPredV3S::lifecycle offset mismatch");
static_assert(offsetof(PendingPredV3S, prompt_profile_hash) == 88, "PendingPredV3S::prompt_profile_hash offset mismatch");
static_assert(offsetof(FrontierV3S, head_ref) == 16, "FrontierV3S::head_ref offset mismatch");
static_assert(offsetof(FrontierV3S, geom_key) == 120, "FrontierV3S::geom_key offset mismatch");
static_assert(sizeof(FrontierV3S) == 512, "FrontierV3S layout mismatch");
static_assert(sizeof(RegionParamsS3) == 64, "RegionParamsS3 layout mismatch");
static_assert(sizeof(OrganPacketV3S) == 352, "OrganPacketV3S layout mismatch");
static_assert(offsetof(OrganPacketV3S, target_pred_key) == 8, "OrganPacketV3S::target_pred_key offset mismatch");
static_assert(offsetof(OrganPacketV3S, prompt_profile_hash) == 20, "OrganPacketV3S::prompt_profile_hash offset mismatch");
static_assert(sizeof(HeadSnapshotV3S) == 432, "HeadSnapshotV3S layout mismatch");
static_assert(sizeof(RetainedDirEntry) == 32, "RetainedDirEntry layout mismatch");
static_assert(sizeof(PendingSourceAnchor) == 336, "PendingSourceAnchor layout mismatch");
static_assert(offsetof(ControlDeltaV3S, custom_prog) == 48, "ControlDeltaV3S::custom_prog offset mismatch");
static_assert(sizeof(ControlDeltaV3S) == 224, "ControlDeltaV3S layout mismatch");

// ----------------------------------------------------------------------------
// GPU-side helper structs (shared ABI with MSL 3.0)
// ----------------------------------------------------------------------------
enum StatIdxS3 : uint32_t {
    ST_USEFUL_TRANSITIONS       = 0u,
    ST_PUBLISHED_ACTIVATIONS    = 1u,
    ST_RETAINED_EXACT_HITS      = 2u,
    ST_COLD_SUMMARY_HITS        = 3u,
    ST_EXPIRED_REF_RESOLUTIONS  = 4u,
    ST_UNPUBLISHED_GUARDS       = 5u,
    ST_OWN_HIST_FACTORS         = 6u,
    ST_SAME_NODE_FACTORS        = 7u,
    ST_NEARBY_NODE_FACTORS      = 8u,
    ST_CROSS_TILE_NEARBY_HITS   = 9u,
    ST_OTHER_TRAJ_FACTORS       = 10u,
    ST_COLD_SUMMARIES_WRITTEN   = 11u,
    ST_PROTECTED_RARE_SAVED     = 12u,
    ST_PREDICTIONS_COMMITTED    = 13u,
    ST_UNMATCHED_PREDICTIONS    = 14u,
    ST_OUTCOMES_GROUNDED        = 15u,
    ST_EVID_REJECTED_WRONG      = 16u,
    ST_EVID_REJECTED_DUP        = 17u,
    ST_EVID_REJECTED_EXPIRED    = 18u,
    ST_WEAK_BRANCHES_SPAWNED    = 19u,
    ST_WEAK_BRANCHES_PROMOTED   = 20u,
    ST_WEAK_BRANCHES_EXPIRED    = 21u,
    ST_CONVERGENCES_CREATED     = 22u,
    ST_RETRO_BRANCHES_CREATED   = 23u,
    ST_RETRO_EXPIRED_MISSES     = 24u,
    ST_NODES_SPROUTED_TENTATIVE = 25u,
    ST_NODES_MATURED            = 26u,
    ST_NODES_PRUNED             = 27u,
    ST_CROSS_TILE_MSGS          = 28u,
    ST_SILENCE_TRANSITIONS      = 29u,
    ST_CUSTOM_PROG_EXECS        = 30u,
    ST_INVALID_PROG_REJECTED    = 31u,
    ST_DIR_OVERFLOW             = 32u,
    ST_EVAC_DEFERRED            = 33u,
    ST_ENDOGENOUS_IMAGINED_ACTS = 34u,
    ST_OBSERVED_PACKETS_INGESTED= 35u,
    ST_COUNT                    = 36u
};

struct alignas(8) StatCounter64Dev {
    uint32_t lo;
    uint32_t hi;
};

struct alignas(16) DeviceCursorsS3 {
    uint32_t hot_cursor;
    uint32_t cold_cursor;
    uint32_t protected_cursor;
    uint32_t remap_count;
    uint64_t next_node_seq;
    uint64_t next_act_seq;
    uint64_t next_traj_seq;
    uint64_t next_pred_seq;
    uint64_t next_evid_seq;
    uint64_t next_summary_seq;
    uint32_t lineage_id_lo;
    uint32_t epoch;
    uint32_t law_version;
    uint32_t finite_ok;
    uint32_t fine_refine_hits;
    uint32_t _pad[3];
};
static_assert(sizeof(DeviceCursorsS3) == 96, "DeviceCursorsS3 layout mismatch");

struct alignas(16) StepWaveParamsS3 {
    uint32_t num_nodes;
    uint32_t num_tiles;
    uint32_t num_frontiers;
    uint32_t hot_act_cap;
    uint32_t cold_cap;
    uint32_t force_step;
    uint32_t silence_mode;
    uint32_t target_frontier; // 0xFFFFFFFF = all runnable frontiers
    uint64_t now_time;
    uint64_t corr_id_opt;
    GeometryKey geom_key;
    uint32_t disable_own_hist;
    uint32_t disable_nearby_hist;
    uint32_t disable_other_traj_hist;
    uint32_t disable_cold_hist;
    uint32_t shuffle_hist_factors;
    uint32_t has_fine_geom;
    uint32_t wave_seed;
    uint32_t prompt_profile_hash;
    uint32_t dir_cap;
    uint32_t dir_mask;
};

struct alignas(16) BatchOpParamsS3 {
    uint32_t num_nodes;
    uint32_t num_frontiers;
    uint32_t hot_act_cap;
    uint32_t cold_cap;
    uint32_t count;
    uint32_t arg_a;
    uint32_t arg_b;
    uint32_t prompt_profile_hash;
    uint64_t now_time;
    GeometryKey geom_key;
    uint32_t dir_cap;
    uint32_t dir_mask;
    uint32_t _pad_bp[2];
};

struct alignas(16) ResolveProbeOutS3 {
    uint32_t status;
    uint32_t _pad;
    uint64_t resolved_key;
    uint64_t resolved_node_key;
    uint32_t provenance;
    float    salience;
};

// ============================================================================
// Embedded Metal 3.0 Shading Language Source (Full GPU-First B+D Engine)
// ============================================================================
static const char* kMetalV3SShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint S3_DIM            = 32u;
constant uint S3_FINE_DIM       = 256u;
constant uint S3_D_MOD          = 6u;
constant uint S3_K_EDGES        = 8u;
constant uint S3_NODE_HIST_REFS = 8u;
constant uint S3_NUM_REGIONS    = 8u;
constant uint S3_TILE_NODES     = 256u;
constant uint S3_SEM_BUCKETS    = 64u;
constant uint S3_BUCKET_CAP     = 16u;
constant uint S3_MAX_PROGS      = 32u;
constant uint S3_MAX_PROG_LEN   = 16u;
constant uint S3_MAX_PENDING      = 512u;
constant uint S3_MAX_PROTECTED    = 512u;
constant uint S3_MAX_REMAPS       = 1024u;
constant uint S3_INVALID_SLOT     = 0xFFFFFFFFu;
constant ulong KEY_NONE           = 0UL;
constant ulong DIR_KEY_TOMBSTONE  = 0xFFFFFFFFFFFFFFFFUL;
constant uint TILE_LOCAL_F_CAP    = 512u;

constant uint PEND_FREE      = 0u;
constant uint PEND_WRITING   = 1u;
constant uint PEND_COMMITTED = 2u;
constant uint PEND_CLAIMED   = 3u;
constant uint PEND_GROUNDED  = 4u;
constant uint PEND_EXPIRED   = 5u;

constant uint TIER_EMPTY     = 0u;
constant uint TIER_HOT       = 1u;
constant uint TIER_PROTECTED = 2u;
constant uint TIER_COLD      = 3u;

constant uint RESOLVE_EXACT             = 0u;
constant uint RESOLVE_SUMMARY           = 1u;
constant uint RESOLVE_EXPIRED           = 2u;
constant uint RESOLVE_NOT_YET_PUBLISHED = 3u;

constant uint NODE_EMPTY     = 0u;
constant uint NODE_TENTATIVE = 1u;
constant uint NODE_MATURE    = 2u;
constant uint NODE_DORMANT   = 3u;
constant uint NODE_PRUNED    = 4u;

constant uint PROV_OBSERVED      = 1u << 0;
constant uint PROV_IMAGINED      = 1u << 1;
constant uint PROV_WEAK_BRANCH   = 1u << 2;
constant uint PROV_CONVERGENCE   = 1u << 3;
constant uint PROV_RETRO_BRANCH  = 1u << 4;
constant uint PROV_PINNED_RARE   = 1u << 5;
constant uint PROV_UNMATCHED_GAP = 1u << 6;
constant uint PROV_GROUNDED      = 1u << 7;

constant uint FREEZE_GEOM   = 1u << 0;
constant uint FREEZE_EDGES  = 1u << 1;
constant uint FREEZE_SPROUT = 1u << 2;
constant uint FREEZE_PRUNE  = 1u << 3;
constant uint FREEZE_FORK   = 1u << 4;
constant uint FREEZE_LAWS   = 1u << 5;

constant uint FRONTIER_EMPTY     = 0u;
constant uint FRONTIER_ACTIVE    = 1u;
constant uint FRONTIER_WEAK      = 2u;
constant uint FRONTIER_RETRO     = 3u;
constant uint FRONTIER_QUIESCENT = 4u;
constant uint FRONTIER_EXPIRED   = 5u;

constant uint SMOP_NOP          = 0u;
constant uint SMOP_GATHER_HIST  = 1u;
constant uint SMOP_PREDICT_CONT = 2u;
constant uint SMOP_MOD_APPLY    = 3u;
constant uint SMOP_RESOLVE_CAND = 4u;
constant uint SMOP_EMIT_ACT     = 5u;
constant uint SMOP_PLASTICITY   = 6u;
constant uint SMOP_FORK_WEAK    = 7u;
constant uint SMOP_RETRO_CHECK  = 8u;
constant uint SMOP_MORPHO_CHECK = 9u;
constant uint SMOP_HALT         = 10u;

constant uint SCTRL_SET_MODULATION = 1u;
constant uint SCTRL_SET_FREEZE     = 2u;
constant uint SCTRL_SWAP_PROGRAM   = 3u;
constant uint SCTRL_SET_REGION_LAW = 4u;
constant uint SCTRL_SET_TIMING     = 5u;

constant uint ST_USEFUL_TRANSITIONS       = 0u;
constant uint ST_PUBLISHED_ACTIVATIONS    = 1u;
constant uint ST_RETAINED_EXACT_HITS      = 2u;
constant uint ST_COLD_SUMMARY_HITS        = 3u;
constant uint ST_EXPIRED_REF_RESOLUTIONS  = 4u;
constant uint ST_UNPUBLISHED_GUARDS       = 5u;
constant uint ST_OWN_HIST_FACTORS         = 6u;
constant uint ST_SAME_NODE_FACTORS        = 7u;
constant uint ST_NEARBY_NODE_FACTORS      = 8u;
constant uint ST_CROSS_TILE_NEARBY_HITS   = 9u;
constant uint ST_OTHER_TRAJ_FACTORS       = 10u;
constant uint ST_COLD_SUMMARIES_WRITTEN   = 11u;
constant uint ST_PROTECTED_RARE_SAVED     = 12u;
constant uint ST_PREDICTIONS_COMMITTED    = 13u;
constant uint ST_UNMATCHED_PREDICTIONS    = 14u;
constant uint ST_OUTCOMES_GROUNDED        = 15u;
constant uint ST_EVID_REJECTED_WRONG      = 16u;
constant uint ST_EVID_REJECTED_DUP        = 17u;
constant uint ST_EVID_REJECTED_EXPIRED    = 18u;
constant uint ST_WEAK_BRANCHES_SPAWNED    = 19u;
constant uint ST_WEAK_BRANCHES_PROMOTED   = 20u;
constant uint ST_WEAK_BRANCHES_EXPIRED    = 21u;
constant uint ST_CONVERGENCES_CREATED     = 22u;
constant uint ST_RETRO_BRANCHES_CREATED   = 23u;
constant uint ST_RETRO_EXPIRED_MISSES     = 24u;
constant uint ST_NODES_SPROUTED_TENTATIVE = 25u;
constant uint ST_NODES_MATURED            = 26u;
constant uint ST_NODES_PRUNED             = 27u;
constant uint ST_CROSS_TILE_MSGS          = 28u;
constant uint ST_SILENCE_TRANSITIONS      = 29u;
constant uint ST_CUSTOM_PROG_EXECS        = 30u;
constant uint ST_INVALID_PROG_REJECTED    = 31u;
constant uint ST_DIR_OVERFLOW             = 32u;
constant uint ST_EVAC_DEFERRED            = 33u;
constant uint ST_ENDOGENOUS_IMAGINED_ACTS = 34u;
constant uint ST_OBSERVED_PACKETS_INGESTED= 35u;

struct GeometryKey {
    uint space_id;
    uint version;
};

inline bool geom_key_eq_dev(GeometryKey a, GeometryKey b) {
    return (a.space_id == b.space_id) && (a.version == b.version);
}

struct HotRef {
    uint  slot;
    uint  gen;
    ulong expected_key;
};

struct ColdRef {
    ulong       summary_key;
    uint        slot;
    uint        coverage_count;
    GeometryKey geom_key;
    uint        _pad[2];
};

struct MicroInstrS3 {
    uchar  opcode;
    uchar  dst;
    uchar  src_a;
    uchar  src_b;
    ushort imm16;
    ushort aux16;
};

struct MicroProgramV3S {
    uint         prog_id;
    uint         instr_count;
    uint         law_version;
    uint         program_hash;
    float        hist_weight;
    float        vel_weight;
    float        fork_thresh;
    float        retro_thresh;
    float        cadence_scale;
    float        lr_mult;
    uint         write_cap_mask;
    uint         _pad;
    MicroInstrS3 code[16];
};

struct NodeHistEntry {
    HotRef  hot_ref;
    ColdRef cold_ref;
    uint    flags;
    float   salience;
    ulong   local_time;
};

struct EdgeV3S {
    ulong dst_key;
    uint  dst_slot_hint;
    uint  grounded_updates;
    float weight;
    float delta_z[32];
    uint  _pad[3];
};

struct NodeV3S {
    ulong         node_key;
    ulong         remap_target_key;
    GeometryKey   geom_key;
    uint          gen;
    uint          maturity;
    uint          region_id;
    uint          tile_id;
    uint          visit_count;
    uint          useful_hits;
    float         elig;
    float         fatigue;
    float         z_proto[32];
    uint          _pad_hist[2];
    NodeHistEntry hist_refs[8];
    EdgeV3S       edges[8];
};

struct NodeRemapRecord {
    ulong old_key;
    ulong new_key;
    ulong remap_time;
};

struct ActRecordV3S {
    ulong       act_key;
    ulong       parent_a;
    ulong       parent_b;
    ulong       traj_key;
    ulong       orig_node_key;
    GeometryKey orig_geom_key;
    ulong       pred_key;
    ulong       evid_key;
    ulong       local_time;
    uint        gen;
    uint        pub_state;
    uint        provenance;
    uint        sem_bucket;
    float       salience;
    float       energy_snap;
    float       z_visit[32];
    float       vel_in[32];
    float       vel_out[32];
    float       ctx_carry[32];
    float       m_snap[6];
    uint        _pad[2];
};

struct ColdSummaryV3S {
    ulong       summary_key;
    ulong       orig_node_key;
    ulong       rep_act_key;
    ulong       boundary_parent;
    GeometryKey geom_key;
    ulong       time_min;
    ulong       time_max;
    uint        coverage_count;
    uint        sem_bucket;
    uint        provenance;
    float       salience;
    float       z_rep[32];
    float       vel_out_rep[32];
    float       ctx_rep[32];
    float       m_snap_rep[6];
    uint        _pad[4];
};

struct HeadSnapshotV3S {
    ulong       act_key;
    ulong       traj_key;
    ulong       node_key;
    GeometryKey geom_key;
    ulong       local_time;
    uint        valid;
    uint        sem_bucket;
    float       z_head[32];
    float       vel_out[32];
    float       ctx_carry[32];
};

struct RetainedDirEntry {
    ulong key;
    uint  slot;
    uint  gen;
    uint  tier;
    uint  _pad;
    uint  _pad2[2];
};

struct PendingSourceAnchor {
    ulong       act_key;
    ulong       orig_node_key;
    GeometryKey orig_geom_key;
    ulong       local_time;
    uint        provenance;
    uint        valid;
    float       z_visit[32];
    float       vel_out[32];
    float       m_snap[6];
    uint        _pad[4];
};

struct PendingPredV3S {
    ulong       pred_key;
    ulong       corr_id;
    ulong       source_act_key;
    ulong       traj_key;
    ulong       resolved_node_key;
    GeometryKey geom_key;
    ulong       commit_time;
    ulong       expected_time;
    uint        accept_window;
    uint        horizon_steps;
    uint        lifecycle;
    uint        committed;
    uint        grounded;
    uint        expired;
    uint        prompt_profile_hash;
    float       uncertainty;
    float       env_likelihood;
    float       pred_err_l2;
    float       z_hat_h1[32];
    float       z_hat_h2[32];
    float       z_observed[32];
    uint        _pad_tail[2];
};

struct FrontierV3S {
    ulong       traj_key;
    uint        _pad0[2];
    HotRef      head_ref;
    ulong       cur_node_key;
    uint        cur_node_slot;
    uint        tile_id;
    uint        prog_id;
    uint        status;
    uint        branch_budget;
    uint        steps_done;
    ulong       local_time;
    ulong       next_ready_time;
    float       cadence_dt;
    float       tau_sens;
    float       omega_phase;
    float       phase_acc;
    float       energy;
    float       priority;
    float       uncertainty;
    float       env_likelihood;
    float       last_err;
    uint        _pad1;
    GeometryKey geom_key;
    float       z_head[32];
    float       vel_cur[32];
    float       ctx_carry[32];
};

struct RegionParamsS3 {
    float mod_vec[6];
    float unmatched_thresh_sq;
    float plasticity_lr;
    float cadence_dt;
    float tau_sens;
    float omega_phase;
    uint  default_prog_id;
    uint  law_version;
    uint  freeze_mask;
    uint  _pad[2];
};

struct OrganPacketV3S {
    ulong       corr_id;
    ulong       target_pred_key;
    uint        target_horizon;
    uint        prompt_profile_hash;
    ulong       origin_act_key;
    ulong       origin_traj_key;
    GeometryKey geom_key;
    GeometryKey organ_space_key;
    uint        needs_learned_bridge;
    uint        direction;
    uint        is_rare_exception;
    uint        _pad_org;
    ulong       obs_time;
    float       uncertainty;
    float       z_vec[32];
    float       vel_obs[32];
    uint        _pad_tail[3];
};

struct ControlDeltaV3S {
    uint            op;
    uint            target_region;
    uint            target_prog;
    uint            mask_or_flag;
    float           values[6];
    uint            _pad[2];
    MicroProgramV3S custom_prog;
};

struct StatCounter64Dev {
    atomic_uint lo;
    atomic_uint hi;
};

struct Seq64Dev {
    atomic_uint lo;
    uint        hi;
};

struct DeviceCursorsS3 {
    atomic_uint  hot_cursor;
    atomic_uint  cold_cursor;
    atomic_uint  protected_cursor;
    atomic_uint  remap_count;
    Seq64Dev     next_node_seq;
    Seq64Dev     next_act_seq;
    Seq64Dev     next_traj_seq;
    Seq64Dev     next_pred_seq;
    Seq64Dev     next_evid_seq;
    Seq64Dev     next_summary_seq;
    uint         lineage_id_lo;
    atomic_uint  epoch;
    atomic_uint  law_version;
    atomic_uint  finite_ok;
    atomic_uint  fine_refine_hits;
    uint         _pad[3];
};

struct StepWaveParamsS3 {
    uint        num_nodes;
    uint        num_tiles;
    uint        num_frontiers;
    uint        hot_act_cap;
    uint        cold_cap;
    uint        force_step;
    uint        silence_mode;
    uint        target_frontier;
    ulong       now_time;
    ulong       corr_id_opt;
    GeometryKey geom_key;
    uint        disable_own_hist;
    uint        disable_nearby_hist;
    uint        disable_other_traj_hist;
    uint        disable_cold_hist;
    uint        shuffle_hist_factors;
    uint        has_fine_geom;
    uint        wave_seed;
    uint        prompt_profile_hash;
    uint        dir_cap;
    uint        dir_mask;
};

struct BatchOpParamsS3 {
    uint        num_nodes;
    uint        num_frontiers;
    uint        hot_act_cap;
    uint        cold_cap;
    uint        count;
    uint        arg_a;
    uint        arg_b;
    uint        prompt_profile_hash;
    ulong       now_time;
    GeometryKey geom_key;
    uint        dir_cap;
    uint        dir_mask;
    uint        _pad_bp[2];
};

struct ResolveProbeOutS3 {
    uint  status;
    uint  _pad;
    ulong resolved_key;
    ulong resolved_node_key;
    uint  provenance;
    float salience;
};

// ----------------------------------------------------------------------------
// Atomic 64-bit stat increment, device memory fence, and per-node try-locks
// ----------------------------------------------------------------------------
inline void dev_mem_fence() {
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#else
    simdgroup_barrier(mem_flags::mem_device);
#endif
}

inline bool try_lock_u32_dev(device atomic_uint* locks, uint idx, uint max_attempts = 64u) {
    for (uint attempt = 0u; attempt < max_attempts; ++attempt) {
        uint expected = 0u;
        if (atomic_compare_exchange_weak_explicit(&locks[idx], &expected, 1u,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            dev_mem_fence();
            return true;
        }
    }
    return false;
}

inline void unlock_u32_dev(device atomic_uint* locks, uint idx) {
    dev_mem_fence();
    atomic_store_explicit(&locks[idx], 0u, memory_order_relaxed);
}

inline bool try_lock_node_dev(device atomic_uint* node_locks, uint node_slot) {
    return try_lock_u32_dev(node_locks, node_slot, 32u);
}

inline void unlock_node_dev(device atomic_uint* node_locks, uint node_slot) {
    unlock_u32_dev(node_locks, node_slot);
}

inline void consider_top4_dev(
    thread uint* top_slot,
    thread float* top_d2,
    uint s,
    float d2,
    float thresh_sq)
{
    if (d2 > thresh_sq) return;
    for (uint k = 0u; k < 4u; ++k) {
        if (top_slot[k] == s) return;
    }
    if (d2 < top_d2[3]) {
        uint pos = 3u;
        while (pos > 0u && d2 < top_d2[pos - 1u]) {
            top_d2[pos]   = top_d2[pos - 1u];
            top_slot[pos] = top_slot[pos - 1u];
            pos--;
        }
        top_d2[pos]   = d2;
        top_slot[pos] = s;
    }
}

inline void stat_inc(device StatCounter64Dev* stats, uint idx, uint delta = 1u) {
    uint old = atomic_fetch_add_explicit(&stats[idx].lo, delta, memory_order_relaxed);
    if (old + delta < old) {
        atomic_fetch_add_explicit(&stats[idx].hi, 1u, memory_order_relaxed);
    }
}

inline bool cas_u32_dev(device atomic_uint* ptr, thread uint& expected, uint desired) {
    uint want = expected;
    while (expected == want) {
        if (atomic_compare_exchange_weak_explicit(ptr, &expected, desired,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

inline ulong alloc_key_dev(device DeviceCursorsS3* cur, device Seq64Dev* seq_ctr) {
    uint expected = atomic_load_explicit(&seq_ctr->lo, memory_order_relaxed);
    while (expected < 0xFFFFFFFEu) {
        if (atomic_compare_exchange_weak_explicit(
                &seq_ctr->lo, &expected, expected + 1u,
                memory_order_relaxed, memory_order_relaxed)) {
            ulong local = (ulong(seq_ctr->hi & 0xFFFFu) << 32) | ulong(expected + 1u);
            ulong hi16 = ulong(cur->lineage_id_lo & 0xFFFFu);
            if (hi16 == 0UL) hi16 = 1UL;
            return (hi16 << 48) | local;
        }
    }
    return KEY_NONE; // explicit saturation — zero 32-bit rollover race or alias!
}

inline float dev_vec_dot(thread const float* a, thread const float* b) {
    float s = 0.0f;
    for (uint d = 0u; d < S3_DIM; ++d) s += a[d] * b[d];
    return s;
}

inline float dev_vec_dot_dev(thread const float* a, device const float* b) {
    float s = 0.0f;
    for (uint d = 0u; d < S3_DIM; ++d) s += a[d] * b[d];
    return s;
}

inline float dev_vec_dist_sq(thread const float* a, device const float* b) {
    float s = 0.0f;
    for (uint d = 0u; d < S3_DIM; ++d) {
        float df = a[d] - b[d];
        s += df * df;
    }
    return s;
}

inline void dev_vec_normalize(thread float* v) {
    float n2 = 0.0f;
    for (uint d = 0u; d < S3_DIM; ++d) n2 += v[d] * v[d];
    if (n2 > 1e-12f) {
        float inv = rsqrt(n2);
        for (uint d = 0u; d < S3_DIM; ++d) v[d] *= inv;
    } else {
        for (uint d = 0u; d < S3_DIM; ++d) v[d] = 0.0f;
        v[0] = 1.0f;
    }
}

inline bool dev_vec_finite(thread const float* v) {
    for (uint d = 0u; d < S3_DIM; ++d) {
        if (!isfinite(v[d])) return false;
    }
    return true;
}

inline uint compute_sem_bucket_dev(thread const float* z, device const float* lsh_planes) {
    uint b = 0u;
    for (uint k = 0u; k < 6u; ++k) {
        float dot = 0.0f;
        for (uint d = 0u; d < S3_DIM; ++d) {
            dot += z[d] * lsh_planes[k * S3_DIM + d];
        }
        if (dot >= 0.0f) b |= (1u << k);
    }
    return b;
}

inline uint hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float signed_rand(uint seed) {
    uint h = hash_u32(seed);
    return (float(h & 0xFFFFu) / 32767.5f) - 1.0f;
}

inline float fine_cos_256(device const half* z_fine, uint slot_a, uint slot_b) {
    device const half* a = z_fine + slot_a * S3_FINE_DIM;
    device const half* b = z_fine + slot_b * S3_FINE_DIM;
    float s = 0.0f;
    for (uint c = 0u; c < S3_FINE_DIM; ++c) {
        s += float(a[c]) * float(b[c]);
    }
    return s;
}

// ----------------------------------------------------------------------------
// On-device SemanticHashIndex maintenance
// ----------------------------------------------------------------------------
inline void remove_node_sem_dev(device uint* sem_buckets, uint slot) {
    for (uint b = 0u; b < S3_SEM_BUCKETS; ++b) {
        for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
            uint idx = b * S3_BUCKET_CAP + j;
            if (sem_buckets[idx] == slot) sem_buckets[idx] = S3_INVALID_SLOT;
        }
    }
}

inline void index_node_sem_dev(
    device NodeV3S* nodes,
    uint num_nodes,
    device uint* sem_buckets,
    device const float* lsh_planes,
    uint slot)
{
    if (slot >= num_nodes) return;
    if (nodes[slot].maturity == NODE_EMPTY || nodes[slot].maturity == NODE_PRUNED) return;
    float zt[32];
    for (uint d = 0u; d < S3_DIM; ++d) zt[d] = nodes[slot].z_proto[d];
    uint b = compute_sem_bucket_dev(zt, lsh_planes);
    uint base = b * S3_BUCKET_CAP;
    for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
        if (sem_buckets[base + j] == slot) return;
    }
    for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
        uint cur = sem_buckets[base + j];
        if (cur == S3_INVALID_SLOT || cur >= num_nodes ||
            nodes[cur].maturity == NODE_EMPTY || nodes[cur].maturity == NODE_PRUNED) {
            sem_buckets[base + j] = slot;
            return;
        }
    }
    sem_buckets[base + (slot % S3_BUCKET_CAP)] = slot;
}

inline void index_cold_dev(
    device ColdSummaryV3S* cold_summaries,
    uint cold_cap,
    device uint* cold_buckets,
    uint cslot,
    uint bucket)
{
    if (bucket >= S3_SEM_BUCKETS || cslot >= cold_cap) return;
    uint base = bucket * S3_BUCKET_CAP;
    for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
        if (cold_buckets[base + j] == cslot) return;
    }
    for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
        if (cold_buckets[base + j] == S3_INVALID_SLOT) {
            cold_buckets[base + j] = cslot;
            return;
        }
    }
    uint victim = 0u;
    float min_sal = 1e30f;
    for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
        uint cs = cold_buckets[base + j];
        float sal = (cs < cold_cap) ? cold_summaries[cs].salience : -1.0f;
        if (sal < min_sal) { min_sal = sal; victim = j; }
    }
    cold_buckets[base + victim] = cslot;
}

// ----------------------------------------------------------------------------
// Device-Resident Exact Retained Activation Directory (Dynamic Open-Addressed)
// ----------------------------------------------------------------------------
inline uint hash_act_key_dir(ulong k, uint dir_mask) {
    ulong x = k ^ (k >> 33);
    x *= 0xff51afd7ed558ccdUL;
    x ^= x >> 33;
    return uint(x) & dir_mask;
}

inline bool dir_upsert_dev(
    device RetainedDirEntry* dir,
    device atomic_uint* dir_locks,
    uint dir_mask,
    ulong key,
    uint slot,
    uint gen,
    uint tier,
    device StatCounter64Dev* stats)
{
    if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE) return false;
    uint base = hash_act_key_dir(key, dir_mask);
    uint first_tomb = S3_INVALID_SLOT;
    for (uint probe = 0u; probe < 64u; ++probe) {
        uint idx = (base + probe) & dir_mask;
        if (!try_lock_u32_dev(dir_locks, idx, 64u)) continue;
        ulong cur_k = dir[idx].key;
        if (cur_k == key) {
            dir[idx].slot = slot;
            dir[idx].gen  = gen;
            dir[idx].tier = tier;
            dev_mem_fence();
            unlock_u32_dev(dir_locks, idx);
            return true;
        }
        if (cur_k == DIR_KEY_TOMBSTONE) {
            if (first_tomb == S3_INVALID_SLOT) first_tomb = idx;
            unlock_u32_dev(dir_locks, idx);
            continue;
        }
        if (cur_k == KEY_NONE) {
            if (first_tomb != S3_INVALID_SLOT) {
                unlock_u32_dev(dir_locks, idx);
                if (try_lock_u32_dev(dir_locks, first_tomb, 64u)) {
                    ulong tk = dir[first_tomb].key;
                    if (tk == DIR_KEY_TOMBSTONE || tk == KEY_NONE || tk == key) {
                        dir[first_tomb].slot = slot;
                        dir[first_tomb].gen  = gen;
                        dir[first_tomb].tier = tier;
                        dev_mem_fence();
                        dir[first_tomb].key  = key;
                        unlock_u32_dev(dir_locks, first_tomb);
                        return true;
                    }
                    unlock_u32_dev(dir_locks, first_tomb);
                }
                if (try_lock_u32_dev(dir_locks, idx, 64u)) {
                    ulong k2 = dir[idx].key;
                    if (k2 == KEY_NONE || k2 == DIR_KEY_TOMBSTONE || k2 == key) {
                        dir[idx].slot = slot;
                        dir[idx].gen  = gen;
                        dir[idx].tier = tier;
                        dev_mem_fence();
                        dir[idx].key  = key;
                        unlock_u32_dev(dir_locks, idx);
                        return true;
                    }
                    unlock_u32_dev(dir_locks, idx);
                }
                continue;
            }
            dir[idx].slot = slot;
            dir[idx].gen  = gen;
            dir[idx].tier = tier;
            dev_mem_fence();
            dir[idx].key  = key;
            unlock_u32_dev(dir_locks, idx);
            return true;
        }
        unlock_u32_dev(dir_locks, idx);
    }
    if (first_tomb != S3_INVALID_SLOT && try_lock_u32_dev(dir_locks, first_tomb, 64u)) {
        ulong tk = dir[first_tomb].key;
        if (tk == DIR_KEY_TOMBSTONE || tk == KEY_NONE || tk == key) {
            dir[first_tomb].slot = slot;
            dir[first_tomb].gen  = gen;
            dir[first_tomb].tier = tier;
            dev_mem_fence();
            dir[first_tomb].key  = key;
            unlock_u32_dev(dir_locks, first_tomb);
            return true;
        }
        unlock_u32_dev(dir_locks, first_tomb);
    }
    stat_inc(stats, ST_DIR_OVERFLOW);
    return false;
}

inline void dir_retire_dev(
    device RetainedDirEntry* dir,
    device atomic_uint* dir_locks,
    uint dir_mask,
    ulong key,
    uint slot,
    uint gen,
    uint tier)
{
    if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE) return;
    uint base = hash_act_key_dir(key, dir_mask);
    for (uint probe = 0u; probe < 64u; ++probe) {
        uint idx = (base + probe) & dir_mask;
        if (!try_lock_u32_dev(dir_locks, idx, 64u)) continue;
        ulong cur_k = dir[idx].key;
        if (cur_k == key) {
            if (dir[idx].slot == slot && dir[idx].gen == gen && dir[idx].tier == tier) {
                dir[idx].slot = 0u;
                dir[idx].gen  = 0u;
                dir[idx].tier = TIER_EMPTY;
                dev_mem_fence();
                dir[idx].key  = DIR_KEY_TOMBSTONE;
            }
            unlock_u32_dev(dir_locks, idx);
            return;
        }
        unlock_u32_dev(dir_locks, idx);
        if (cur_k == KEY_NONE) return;
    }
}

inline bool dir_lookup_dev(
    device const RetainedDirEntry* dir,
    device atomic_uint* dir_locks,
    uint dir_mask,
    ulong key,
    thread uint& out_slot,
    thread uint& out_gen,
    thread uint& out_tier)
{
    if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE) return false;
    uint base = hash_act_key_dir(key, dir_mask);
    for (uint probe = 0u; probe < 64u; ++probe) {
        uint idx = (base + probe) & dir_mask;
        if (!try_lock_u32_dev(dir_locks, idx, 64u)) continue;
        ulong cur_k = dir[idx].key;
        if (cur_k == key) {
            out_slot = dir[idx].slot;
            out_gen  = dir[idx].gen;
            out_tier = dir[idx].tier;
            unlock_u32_dev(dir_locks, idx);
            return true;
        }
        unlock_u32_dev(dir_locks, idx);
        if (cur_k == KEY_NONE) return false;
    }
    return false;
}

// ----------------------------------------------------------------------------
// Zero-aliasing HotRef & ActKey resolution on GPU (Per-Slot Try-Lock Guarded)
// ----------------------------------------------------------------------------
inline bool peek_live_dev(
    HotRef ref,
    device const ActRecordV3S* hot_acts,
    device atomic_uint* hot_locks,
    uint hot_act_cap,
    device const ActRecordV3S* protected_rare,
    device atomic_uint* prot_locks,
    device const RetainedDirEntry* retained_dir,
    device atomic_uint* dir_locks,
    uint dir_mask)
{
    if (ref.expected_key == KEY_NONE) return false;
    if (ref.slot < hot_act_cap) {
        if (try_lock_u32_dev(hot_locks, ref.slot, 32u)) {
            bool live = (hot_acts[ref.slot].act_key == ref.expected_key &&
                         hot_acts[ref.slot].gen == ref.gen &&
                         hot_acts[ref.slot].pub_state == 1u);
            unlock_u32_dev(hot_locks, ref.slot);
            if (live) return true;
        }
    }
    uint dslot = 0u, dgen = 0u, dtier = TIER_EMPTY;
    if (dir_lookup_dev(retained_dir, dir_locks, dir_mask, ref.expected_key, dslot, dgen, dtier)) {
        if (dtier == TIER_HOT && dslot < hot_act_cap) {
            if (try_lock_u32_dev(hot_locks, dslot, 32u)) {
                bool live = (hot_acts[dslot].act_key == ref.expected_key && hot_acts[dslot].pub_state == 1u);
                unlock_u32_dev(hot_locks, dslot);
                return live;
            }
            return false;
        }
        if (dtier == TIER_PROTECTED && dslot < S3_MAX_PROTECTED) {
            if (try_lock_u32_dev(prot_locks, dslot, 32u)) {
                bool live = (protected_rare[dslot].act_key == ref.expected_key && protected_rare[dslot].pub_state == 1u);
                unlock_u32_dev(prot_locks, dslot);
                return live;
            }
            return false;
        }
    }
    return false;
}

inline uint resolve_hot_ref_dev(
    HotRef ref,
    device const ActRecordV3S* hot_acts,
    device atomic_uint* hot_locks,
    uint hot_act_cap,
    device const ActRecordV3S* protected_rare,
    device atomic_uint* prot_locks,
    device const ColdSummaryV3S* cold_summaries,
    device atomic_uint* cold_locks,
    uint cold_cap,
    device const RetainedDirEntry* retained_dir,
    device atomic_uint* dir_locks,
    uint dir_mask,
    device const PendingSourceAnchor* pending_anchors,
    device StatCounter64Dev* stats,
    bool count_stats,
    thread ActRecordV3S& out)
{
    if (ref.expected_key == KEY_NONE) {
        if (count_stats) stat_inc(stats, ST_EXPIRED_REF_RESOLUTIONS);
        return RESOLVE_EXPIRED;
    }
    // 1. Exact generation-checked hot slot fast path (per-slot try-lock guarded)
    if (ref.slot < hot_act_cap) {
        if (try_lock_u32_dev(hot_locks, ref.slot, 64u)) {
            device const ActRecordV3S& rec = hot_acts[ref.slot];
            uint  pub0 = atomic_load_explicit((device const atomic_uint*)&rec.pub_state, memory_order_relaxed);
            ulong key0 = rec.act_key;
            uint  gen0 = rec.gen;
            if (key0 == ref.expected_key && gen0 == ref.gen) {
                if (pub0 == 0u) {
                    unlock_u32_dev(hot_locks, ref.slot);
                    if (count_stats) stat_inc(stats, ST_UNPUBLISHED_GUARDS);
                    return RESOLVE_NOT_YET_PUBLISHED;
                }
                out = rec;
                unlock_u32_dev(hot_locks, ref.slot);
                if (count_stats) stat_inc(stats, ST_RETAINED_EXACT_HITS);
                return RESOLVE_EXACT;
            }
            unlock_u32_dev(hot_locks, ref.slot);
        }
    }
    // 2. Exact device-resident retained directory lookup (O(1) across HOT / PROTECTED / COLD)
    uint dslot = 0u, dgen = 0u, dtier = TIER_EMPTY;
    if (dir_lookup_dev(retained_dir, dir_locks, dir_mask, ref.expected_key, dslot, dgen, dtier)) {
        if (dtier == TIER_HOT && dslot < hot_act_cap) {
            if (try_lock_u32_dev(hot_locks, dslot, 64u)) {
                device const ActRecordV3S& rec = hot_acts[dslot];
                uint  pub0 = atomic_load_explicit((device const atomic_uint*)&rec.pub_state, memory_order_relaxed);
                ulong key0 = rec.act_key;
                if (key0 == ref.expected_key) {
                    if (pub0 == 0u) {
                        unlock_u32_dev(hot_locks, dslot);
                        if (count_stats) stat_inc(stats, ST_UNPUBLISHED_GUARDS);
                        return RESOLVE_NOT_YET_PUBLISHED;
                    }
                    out = rec;
                    unlock_u32_dev(hot_locks, dslot);
                    if (count_stats) stat_inc(stats, ST_RETAINED_EXACT_HITS);
                    return RESOLVE_EXACT;
                }
                unlock_u32_dev(hot_locks, dslot);
            }
        } else if (dtier == TIER_PROTECTED && dslot < S3_MAX_PROTECTED) {
            if (try_lock_u32_dev(prot_locks, dslot, 64u)) {
                device const ActRecordV3S& prec = protected_rare[dslot];
                uint pub0 = atomic_load_explicit((device const atomic_uint*)&prec.pub_state, memory_order_relaxed);
                if (pub0 == 1u && prec.act_key == ref.expected_key) {
                    out = prec;
                    unlock_u32_dev(prot_locks, dslot);
                    if (count_stats) stat_inc(stats, ST_RETAINED_EXACT_HITS);
                    return RESOLVE_EXACT;
                }
                unlock_u32_dev(prot_locks, dslot);
            }
        } else if (dtier == TIER_COLD && dslot < cold_cap) {
            if (try_lock_u32_dev(cold_locks, dslot, 64u)) {
                device const ColdSummaryV3S& cs = cold_summaries[dslot];
                if (cs.summary_key != KEY_NONE && cs.rep_act_key == ref.expected_key) {
                    out.act_key       = cs.rep_act_key;
                    out.parent_a      = cs.boundary_parent;
                    out.parent_b      = KEY_NONE;
                    out.traj_key      = KEY_NONE;
                    out.orig_node_key = cs.orig_node_key;
                    out.orig_geom_key = cs.geom_key;
                    out.pred_key      = KEY_NONE;
                    out.evid_key      = KEY_NONE;
                    out.local_time    = cs.time_max;
                    out.gen           = 1u;
                    out.pub_state     = 1u;
                    out.provenance    = cs.provenance;
                    out.sem_bucket    = cs.sem_bucket;
                    out.salience      = cs.salience;
                    out.energy_snap   = 0.5f;
                    for (uint d = 0u; d < S3_DIM; ++d) {
                        out.z_visit[d]   = cs.z_rep[d];
                        out.vel_in[d]    = 0.0f;
                        out.vel_out[d]   = cs.vel_out_rep[d];
                        out.ctx_carry[d] = cs.ctx_rep[d];
                    }
                    for (uint m = 0u; m < S3_D_MOD; ++m) out.m_snap[m] = cs.m_snap_rep[m];
                    out._pad[0] = 0u; out._pad[1] = 0u;
                    unlock_u32_dev(cold_locks, dslot);
                    if (count_stats) stat_inc(stats, ST_COLD_SUMMARY_HITS);
                    return RESOLVE_SUMMARY;
                }
                unlock_u32_dev(cold_locks, dslot);
            }
        }
    }
    // 3. Dedicated immutable PendingSourceAnchor protected fallback
    for (uint i = 0u; i < S3_MAX_PENDING; ++i) {
        if (pending_anchors[i].valid != 0u && pending_anchors[i].act_key == ref.expected_key) {
            out.act_key       = pending_anchors[i].act_key;
            out.parent_a      = KEY_NONE;
            out.parent_b      = KEY_NONE;
            out.traj_key      = KEY_NONE;
            out.orig_node_key = pending_anchors[i].orig_node_key;
            out.orig_geom_key = pending_anchors[i].orig_geom_key;
            out.pred_key      = KEY_NONE;
            out.evid_key      = KEY_NONE;
            out.local_time    = pending_anchors[i].local_time;
            out.gen           = 1u;
            out.pub_state     = 1u;
            out.provenance    = pending_anchors[i].provenance;
            out.sem_bucket    = 0u;
            out.salience      = 0.75f;
            out.energy_snap   = 1.0f;
            for (uint d = 0u; d < S3_DIM; ++d) {
                out.z_visit[d]   = pending_anchors[i].z_visit[d];
                out.vel_in[d]    = 0.0f;
                out.vel_out[d]   = pending_anchors[i].vel_out[d];
                out.ctx_carry[d] = pending_anchors[i].z_visit[d];
            }
            for (uint m = 0u; m < S3_D_MOD; ++m) out.m_snap[m] = pending_anchors[i].m_snap[m];
            out._pad[0] = 0u; out._pad[1] = 0u;
            if (count_stats) stat_inc(stats, ST_RETAINED_EXACT_HITS);
            return RESOLVE_EXACT;
        }
    }
    if (count_stats) stat_inc(stats, ST_EXPIRED_REF_RESOLUTIONS);
    return RESOLVE_EXPIRED;
}

inline uint resolve_act_key_dev(
    ulong key,
    device const ActRecordV3S* hot_acts,
    device atomic_uint* hot_locks,
    uint hot_act_cap,
    device const ActRecordV3S* protected_rare,
    device atomic_uint* prot_locks,
    device const ColdSummaryV3S* cold_summaries,
    device atomic_uint* cold_locks,
    uint cold_cap,
    device const RetainedDirEntry* retained_dir,
    device atomic_uint* dir_locks,
    uint dir_mask,
    device const PendingSourceAnchor* pending_anchors,
    device StatCounter64Dev* stats,
    bool count_stats,
    thread ActRecordV3S& out)
{
    HotRef syn;
    syn.slot = S3_INVALID_SLOT;
    syn.gen = 0u;
    syn.expected_key = key;
    return resolve_hot_ref_dev(syn, hot_acts, hot_locks, hot_act_cap,
                               protected_rare, prot_locks,
                               cold_summaries, cold_locks, cold_cap,
                               retained_dir, dir_locks, dir_mask,
                               pending_anchors, stats, count_stats, out);
}

// ----------------------------------------------------------------------------
// Multi-tier hot ring publish + evacuation + cold compression on GPU
// ----------------------------------------------------------------------------
inline bool is_act_in_active_pending_dev(ulong key, device const PendingPredV3S* pending_preds) {
    if (key == KEY_NONE) return false;
    for (uint i = 0u; i < S3_MAX_PENDING; ++i) {
        uint lc = atomic_load_explicit((device const atomic_uint*)&pending_preds[i].lifecycle, memory_order_relaxed);
        if ((lc == PEND_COMMITTED || lc == PEND_CLAIMED) &&
            pending_preds[i].source_act_key == key) {
            return true;
        }
    }
    return false;
}

inline bool evacuate_to_protected_dev(
    thread const ActRecordV3S& old,
    device ActRecordV3S* protected_rare,
    device atomic_uint* prot_locks,
    device const PendingPredV3S* pending_preds,
    device RetainedDirEntry* retained_dir,
    device atomic_uint* dir_locks,
    uint dir_mask,
    device DeviceCursorsS3* cursors,
    device StatCounter64Dev* stats)
{
    uint dslot = 0u, dgen = 0u, dtier = TIER_EMPTY;
    if (dir_lookup_dev(retained_dir, dir_locks, dir_mask, old.act_key, dslot, dgen, dtier) &&
        dtier == TIER_PROTECTED && dslot < S3_MAX_PROTECTED) {
        if (try_lock_u32_dev(prot_locks, dslot, 32u)) {
            bool already = (protected_rare[dslot].act_key == old.act_key && protected_rare[dslot].pub_state == 1u);
            unlock_u32_dev(prot_locks, dslot);
            if (already) return true;
        }
    }
    uint start = atomic_fetch_add_explicit(&cursors->protected_cursor, 1u, memory_order_relaxed) % S3_MAX_PROTECTED;
    uint chosen = S3_INVALID_SLOT;
    ulong prev_k = KEY_NONE;
    uint  prev_gen = 0u;

    // Only claim an empty slot or a non-rare, non-pending slot (NEVER overwrite PROV_PINNED_RARE or active pending!)
    for (uint off = 0u; off < S3_MAX_PROTECTED; ++off) {
        uint cand = (start + off) % S3_MAX_PROTECTED;
        if (!try_lock_u32_dev(prot_locks, cand, 32u)) continue;
        ulong cur_k = protected_rare[cand].act_key;
        if (cur_k == old.act_key && protected_rare[cand].pub_state == 1u) {
            unlock_u32_dev(prot_locks, cand);
            return true;
        }
        bool claimable = (cur_k == KEY_NONE) ||
                         (((protected_rare[cand].provenance & PROV_PINNED_RARE) == 0u) &&
                          !is_act_in_active_pending_dev(cur_k, pending_preds));
        if (claimable) {
            chosen = cand;
            prev_k = cur_k;
            prev_gen = protected_rare[cand].gen;
            break; // keep prot_locks[chosen] held!
        }
        unlock_u32_dev(prot_locks, cand);
    }
    if (chosen == S3_INVALID_SLOT) return false;

    atomic_store_explicit((device atomic_uint*)&protected_rare[chosen].pub_state, 0u, memory_order_relaxed);
    dev_mem_fence();
    ActRecordV3S staged = old;
    staged.pub_state = 0u;
    protected_rare[chosen] = staged;
    dev_mem_fence();
    atomic_store_explicit((device atomic_uint*)&protected_rare[chosen].pub_state, 1u, memory_order_relaxed);
    unlock_u32_dev(prot_locks, chosen);

    if (prev_k != KEY_NONE && prev_k != old.act_key) {
        dir_retire_dev(retained_dir, dir_locks, dir_mask, prev_k, chosen, prev_gen, TIER_PROTECTED);
    }
    (void)dir_upsert_dev(retained_dir, dir_locks, dir_mask, old.act_key, chosen, staged.gen, TIER_PROTECTED, stats);
    stat_inc(stats, ST_PROTECTED_RARE_SAVED);
    return true;
}

inline bool archive_to_cold_dev(
    thread const ActRecordV3S& old,
    device ColdSummaryV3S* cold_summaries,
    device atomic_uint* cold_locks,
    uint cold_cap,
    device uint* cold_buckets,
    device RetainedDirEntry* retained_dir,
    device atomic_uint* dir_locks,
    uint dir_mask,
    device DeviceCursorsS3* cursors,
    device StatCounter64Dev* stats)
{
    uint cslot = atomic_fetch_add_explicit(&cursors->cold_cursor, 1u, memory_order_relaxed) % cold_cap;
    if (!try_lock_u32_dev(cold_locks, cslot, 64u)) return false;

    ulong prev_sum_k = cold_summaries[cslot].summary_key;
    ulong prev_rep_k = cold_summaries[cslot].rep_act_key;

    ColdSummaryV3S cs;
    cs.summary_key     = alloc_key_dev(cursors, &cursors->next_summary_seq);
    cs.orig_node_key   = old.orig_node_key;
    cs.rep_act_key     = old.act_key;
    cs.boundary_parent = old.parent_a;
    cs.geom_key        = old.orig_geom_key;
    cs.time_min        = old.local_time;
    cs.time_max        = old.local_time;
    cs.coverage_count  = 1u;
    cs.sem_bucket      = old.sem_bucket;
    cs.provenance      = old.provenance;
    cs.salience        = old.salience;
    for (uint d = 0u; d < S3_DIM; ++d) {
        cs.z_rep[d]       = old.z_visit[d];
        cs.vel_out_rep[d] = old.vel_out[d];
        cs.ctx_rep[d]     = old.ctx_carry[d];
    }
    for (uint m = 0u; m < S3_D_MOD; ++m) cs.m_snap_rep[m] = old.m_snap[m];
    cs._pad[0] = 0u; cs._pad[1] = 0u; cs._pad[2] = 0u; cs._pad[3] = 0u;

    cold_summaries[cslot] = cs;
    dev_mem_fence();
    unlock_u32_dev(cold_locks, cslot);

    if (prev_sum_k != KEY_NONE && prev_rep_k != KEY_NONE && prev_rep_k != old.act_key) {
        dir_retire_dev(retained_dir, dir_locks, dir_mask, prev_rep_k, cslot, 1u, TIER_COLD);
    }
    index_cold_dev(cold_summaries, cold_cap, cold_buckets, cslot, cs.sem_bucket);
    (void)dir_upsert_dev(retained_dir, dir_locks, dir_mask, old.act_key, cslot, 1u, TIER_COLD, stats);
    stat_inc(stats, ST_COLD_SUMMARIES_WRITTEN);
    return true;
}

inline bool publish_act_dev(
    thread ActRecordV3S& rec,
    device ActRecordV3S* hot_acts,
    device atomic_uint* hot_locks,
    uint hot_act_cap,
    device ActRecordV3S* protected_rare,
    device atomic_uint* prot_locks,
    device ColdSummaryV3S* cold_summaries,
    device atomic_uint* cold_locks,
    uint cold_cap,
    device uint* cold_buckets,
    device const PendingPredV3S* pending_preds,
    device RetainedDirEntry* retained_dir,
    device atomic_uint* dir_locks,
    uint dir_mask,
    device const float* lsh_planes,
    device DeviceCursorsS3* cursors,
    device StatCounter64Dev* stats,
    thread HotRef& out_ref)
{
    uint raw_slot = atomic_fetch_add_explicit(&cursors->hot_cursor, 1u, memory_order_relaxed);
    uint slot = raw_slot % hot_act_cap;

    if (!try_lock_u32_dev(hot_locks, slot, 64u)) {
        stat_inc(stats, ST_EVAC_DEFERRED);
        return false;
    }

    // Reclaim prior occupant cleanly before overwriting
    uint prev_pub = atomic_load_explicit((device atomic_uint*)&hot_acts[slot].pub_state, memory_order_relaxed);
    dev_mem_fence();
    bool has_old = (hot_acts[slot].act_key != KEY_NONE && prev_pub == 1u);
    ActRecordV3S old;
    if (has_old) {
        old = hot_acts[slot];
    }

    // Clear pub_state = 0 + fence BEFORE evacuation/overwrite
    atomic_store_explicit((device atomic_uint*)&hot_acts[slot].pub_state, 0u, memory_order_relaxed);
    dev_mem_fence();

    if (has_old) {
        bool is_pinned  = (old.provenance & PROV_PINNED_RARE) != 0u;
        bool is_pending = is_act_in_active_pending_dev(old.act_key, pending_preds);
        if (is_pinned || is_pending) {
            bool evac_ok = evacuate_to_protected_dev(old, protected_rare, prot_locks, pending_preds,
                                                     retained_dir, dir_locks, dir_mask, cursors, stats);
            if (!evac_ok && is_pinned) {
                // Safe evacuation failure: restore old pub_state = 1, unlock, DO NOT retire or overwrite!
                dev_mem_fence();
                atomic_store_explicit((device atomic_uint*)&hot_acts[slot].pub_state, 1u, memory_order_relaxed);
                unlock_u32_dev(hot_locks, slot);
                stat_inc(stats, ST_EVAC_DEFERRED);
                return false;
            }
            if (!evac_ok) {
                dir_retire_dev(retained_dir, dir_locks, dir_mask, old.act_key, slot, old.gen, TIER_HOT);
            } else {
                // No-op if dir_upsert_dev already migrated entry to TIER_PROTECTED; cleans stale TIER_HOT otherwise
                dir_retire_dev(retained_dir, dir_locks, dir_mask, old.act_key, slot, old.gen, TIER_HOT);
            }
        } else if (old.salience >= 0.40f ||
                   (old.provenance & (PROV_GROUNDED | PROV_CONVERGENCE | PROV_OBSERVED)) != 0u) {
            (void)archive_to_cold_dev(old, cold_summaries, cold_locks, cold_cap, cold_buckets,
                                      retained_dir, dir_locks, dir_mask, cursors, stats);
            dir_retire_dev(retained_dir, dir_locks, dir_mask, old.act_key, slot, old.gen, TIER_HOT);
        } else {
            dir_retire_dev(retained_dir, dir_locks, dir_mask, old.act_key, slot, old.gen, TIER_HOT);
        }
    }

    uint next_gen = hot_acts[slot].gen + 1u;
    if (next_gen == 0u) next_gen = 1u;

    if (rec.act_key == KEY_NONE) {
        rec.act_key = alloc_key_dev(cursors, &cursors->next_act_seq);
    }
    rec.gen        = next_gen;
    rec.pub_state  = 0u;
    rec.sem_bucket = compute_sem_bucket_dev(rec.z_visit, lsh_planes);

    hot_acts[slot] = rec;
    dev_mem_fence();
    atomic_store_explicit((device atomic_uint*)&hot_acts[slot].pub_state, 1u, memory_order_relaxed);
    unlock_u32_dev(hot_locks, slot);

    (void)dir_upsert_dev(retained_dir, dir_locks, dir_mask, rec.act_key, slot, next_gen, TIER_HOT, stats);
    stat_inc(stats, ST_PUBLISHED_ACTIVATIONS);

    out_ref.slot = slot;
    out_ref.gen = next_gen;
    out_ref.expected_key = rec.act_key;
    return true;
}

// ----------------------------------------------------------------------------
// Bounded NodeHistEntry[8] utility insertion on GPU (per-node lock guarded)
// ----------------------------------------------------------------------------
inline void insert_node_hist_dev(
    device NodeV3S* nodes,
    device atomic_uint* node_locks,
    uint num_nodes,
    uint node_slot,
    HotRef href,
    uint flags,
    float salience,
    ulong local_time,
    device const ActRecordV3S* hot_acts,
    device atomic_uint* hot_locks,
    uint hot_act_cap,
    device const ActRecordV3S* protected_rare,
    device atomic_uint* prot_locks,
    device const RetainedDirEntry* retained_dir,
    device atomic_uint* dir_locks,
    uint dir_mask)
{
    if (node_slot >= num_nodes) return;
    if (!try_lock_node_dev(node_locks, node_slot)) return;

    uint target = S3_INVALID_SLOT;
    for (uint i = 0u; i < S3_NODE_HIST_REFS; ++i) {
        if (nodes[node_slot].hist_refs[i].hot_ref.expected_key == KEY_NONE &&
            nodes[node_slot].hist_refs[i].cold_ref.summary_key == KEY_NONE) {
            target = i;
            break;
        }
    }
    if (target == S3_INVALID_SLOT) {
        float new_util = (((flags & PROV_PINNED_RARE) != 0u) ? 1000.0f : 0.0f) + salience * 2.0f + 1.0f;
        float min_util = 1e30f;
        uint victim = 0u;
        for (uint i = 0u; i < S3_NODE_HIST_REFS; ++i) {
            NodeHistEntry e = nodes[node_slot].hist_refs[i];
            bool rare = (e.flags & PROV_PINNED_RARE) != 0u;
            bool live = peek_live_dev(e.hot_ref, hot_acts, hot_locks, hot_act_cap,
                                      protected_rare, prot_locks, retained_dir, dir_locks, dir_mask);
            ulong age = (local_time > e.local_time) ? (local_time - e.local_time) : 0UL;
            float recency = 1.0f / (1.0f + 0.02f * float(age));
            float u = (rare ? 1000.0f : 0.0f) + e.salience * 2.0f + recency - (live ? 0.0f : 0.75f);
            if (u < min_util) { min_util = u; victim = i; }
        }
        if (new_util < min_util && ((nodes[node_slot].hist_refs[victim].flags & PROV_PINNED_RARE) != 0u)) {
            unlock_node_dev(node_locks, node_slot);
            return;
        }
        target = victim;
    }
    NodeHistEntry entry;
    entry.hot_ref = href;
    entry.cold_ref.summary_key = KEY_NONE;
    entry.cold_ref.slot = S3_INVALID_SLOT;
    entry.cold_ref.coverage_count = 0u;
    entry.cold_ref.geom_key.space_id = 0u;
    entry.cold_ref.geom_key.version = 0u;
    entry.cold_ref._pad[0] = 0u;
    entry.cold_ref._pad[1] = 0u;
    entry.flags = flags;
    entry.salience = salience;
    entry.local_time = local_time;
    nodes[node_slot].hist_refs[target] = entry;
    unlock_node_dev(node_locks, node_slot);
}

inline uint find_node_by_key_dev(device const NodeV3S* nodes, uint num_nodes, ulong key) {
    if (key == KEY_NONE) return S3_INVALID_SLOT;
    for (uint i = 0u; i < num_nodes; ++i) {
        if (nodes[i].node_key == key && nodes[i].maturity != NODE_EMPTY && nodes[i].maturity != NODE_PRUNED) {
            return i;
        }
    }
    return S3_INVALID_SLOT;
}

inline uint sprout_tentative_dev(
    thread const float* z,
    GeometryKey gk,
    uint region_id,
    device NodeV3S* nodes,
    device half* node_z_fine,
    device atomic_uint* node_claim,
    uint num_nodes,
    device const RegionParamsS3* regions,
    device uint* sem_buckets,
    device const float* lsh_planes,
    device DeviceCursorsS3* cursors,
    device StatCounter64Dev* stats)
{
    uint r = region_id % S3_NUM_REGIONS;
    if ((regions[r].freeze_mask & FREEZE_SPROUT) != 0u) return S3_INVALID_SLOT;

    uint slot = S3_INVALID_SLOT;
    for (uint pass = 0u; pass < 2u && slot == S3_INVALID_SLOT; ++pass) {
        uint want_mat = (pass == 0u) ? NODE_EMPTY : NODE_PRUNED;
        for (uint i = 0u; i < num_nodes; ++i) {
            if (nodes[i].maturity == want_mat) {
                uint expected = 0u;
                if (atomic_compare_exchange_weak_explicit(&node_claim[i], &expected, 1u,
                                                          memory_order_relaxed, memory_order_relaxed)) {
                    slot = i;
                    break;
                }
            }
        }
    }
    if (slot == S3_INVALID_SLOT) return S3_INVALID_SLOT;

    uint next_gen = nodes[slot].gen + 1u;
    if (next_gen == 0u) next_gen = 1u;

    float zn[32];
    for (uint d = 0u; d < S3_DIM; ++d) zn[d] = z[d];
    dev_vec_normalize(zn);

    nodes[slot].node_key         = alloc_key_dev(cursors, &cursors->next_node_seq);
    nodes[slot].remap_target_key = KEY_NONE;
    nodes[slot].geom_key         = gk;
    nodes[slot].gen              = next_gen;
    nodes[slot].maturity         = NODE_TENTATIVE;
    nodes[slot].region_id        = r;
    nodes[slot].tile_id          = slot / S3_TILE_NODES;
    nodes[slot].visit_count      = 1u;
    nodes[slot].useful_hits      = 1u;
    nodes[slot].elig             = 0.0f;
    nodes[slot].fatigue          = 0.0f;
    for (uint d = 0u; d < S3_DIM; ++d) nodes[slot].z_proto[d] = zn[d];
    for (uint c = 0u; c < S3_FINE_DIM; ++c) {
        node_z_fine[slot * S3_FINE_DIM + c] = (c < S3_DIM) ? half(zn[c]) : half(0.0f);
    }
    for (uint e = 0u; e < S3_K_EDGES; ++e) {
        nodes[slot].edges[e].dst_key = KEY_NONE;
        nodes[slot].edges[e].dst_slot_hint = S3_INVALID_SLOT;
        nodes[slot].edges[e].grounded_updates = 0u;
        nodes[slot].edges[e].weight = 0.0f;
        for (uint d = 0u; d < S3_DIM; ++d) nodes[slot].edges[e].delta_z[d] = 0.0f;
    }
    for (uint h = 0u; h < S3_NODE_HIST_REFS; ++h) {
        nodes[slot].hist_refs[h].hot_ref.slot = S3_INVALID_SLOT;
        nodes[slot].hist_refs[h].hot_ref.gen = 0u;
        nodes[slot].hist_refs[h].hot_ref.expected_key = KEY_NONE;
        nodes[slot].hist_refs[h].cold_ref.summary_key = KEY_NONE;
        nodes[slot].hist_refs[h].cold_ref.slot = S3_INVALID_SLOT;
        nodes[slot].hist_refs[h].cold_ref.coverage_count = 0u;
        nodes[slot].hist_refs[h].flags = 0u;
        nodes[slot].hist_refs[h].salience = 0.0f;
        nodes[slot].hist_refs[h].local_time = 0UL;
    }
    index_node_sem_dev(nodes, num_nodes, sem_buckets, lsh_planes, slot);
    stat_inc(stats, ST_NODES_SPROUTED_TENTATIVE);
    return slot;
}

inline uint spawn_frontier_dev(
    uint status,
    uint start_node_slot,
    thread const float* z_init,
    thread const float* vel_init,
    thread const float* ctx_init,
    ulong now_time,
    HotRef head_ref,
    float cadence_scale_mult,
    GeometryKey gk,
    device const NodeV3S* nodes,
    uint num_nodes,
    device const RegionParamsS3* regions,
    device FrontierV3S* frontiers,
    device atomic_uint* frontier_claim,
    uint num_frontiers,
    device DeviceCursorsS3* cursors)
{
    uint f_idx = S3_INVALID_SLOT;
    for (uint i = 0u; i < num_frontiers; ++i) {
        uint st = frontiers[i].status;
        if (st == FRONTIER_EMPTY || st == FRONTIER_EXPIRED) {
            uint expected = 0u;
            if (atomic_compare_exchange_weak_explicit(&frontier_claim[i], &expected, 1u,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                f_idx = i;
                break;
            }
        }
    }
    if (f_idx == S3_INVALID_SLOT) return S3_INVALID_SLOT;

    uint r = (start_node_slot < num_nodes) ? (nodes[start_node_slot].region_id % S3_NUM_REGIONS) : 0u;
    RegionParamsS3 reg = regions[r];
    FrontierV3S f;
    f.traj_key        = alloc_key_dev(cursors, &cursors->next_traj_seq);
    f._pad0[0]        = 0u;
    f._pad0[1]        = 0u;
    f.head_ref        = head_ref;
    f.cur_node_slot   = (start_node_slot < num_nodes) ? start_node_slot : S3_INVALID_SLOT;
    f.cur_node_key    = (start_node_slot < num_nodes) ? nodes[start_node_slot].node_key : KEY_NONE;
    f.tile_id         = (start_node_slot < num_nodes) ? nodes[start_node_slot].tile_id : 0u;
    f.prog_id         = reg.default_prog_id;
    f.status          = status;
    f.branch_budget   = (status == FRONTIER_ACTIVE) ? 2u : 0u;
    f.steps_done      = 0u;
    f.local_time      = now_time;
    f.cadence_dt      = reg.cadence_dt * cadence_scale_mult;
    f.tau_sens        = reg.tau_sens;
    f.omega_phase     = reg.omega_phase;
    f.phase_acc       = 0.0f;
    f.next_ready_time = now_time;
    f.energy          = (status == FRONTIER_WEAK) ? 0.55f : 1.0f;
    f.priority        = (status == FRONTIER_WEAK) ? 0.45f : 0.85f;
    f.uncertainty     = 0.50f;
    f.env_likelihood  = 0.50f;
    f.last_err        = 0.0f;
    f._pad1           = 0u;
    f.geom_key        = gk;

    float zn[32], cn[32];
    for (uint d = 0u; d < S3_DIM; ++d) {
        zn[d] = z_init[d];
        cn[d] = ctx_init[d];
    }
    dev_vec_normalize(zn);
    dev_vec_normalize(cn);
    for (uint d = 0u; d < S3_DIM; ++d) {
        f.z_head[d]    = zn[d];
        f.vel_cur[d]   = vel_init[d];
        f.ctx_carry[d] = cn[d];
    }
    frontiers[f_idx] = f;
    return f_idx;
}

inline uint alloc_pending_slot_dev(device PendingPredV3S* pending_preds) {
    // Single atomic PendingLifecycle CAS: PEND_FREE -> PEND_WRITING, then recyclable terminal states
    for (uint i = 0u; i < S3_MAX_PENDING; ++i) {
        uint exp = PEND_FREE;
        if (atomic_compare_exchange_weak_explicit(
                (device atomic_uint*)&pending_preds[i].lifecycle, &exp, PEND_WRITING,
                memory_order_relaxed, memory_order_relaxed)) {
            dev_mem_fence();
            return i;
        }
    }
    for (uint i = 0u; i < S3_MAX_PENDING; ++i) {
        uint exp = PEND_GROUNDED;
        if (atomic_compare_exchange_weak_explicit(
                (device atomic_uint*)&pending_preds[i].lifecycle, &exp, PEND_WRITING,
                memory_order_relaxed, memory_order_relaxed)) {
            dev_mem_fence();
            return i;
        }
        exp = PEND_EXPIRED;
        if (atomic_compare_exchange_weak_explicit(
                (device atomic_uint*)&pending_preds[i].lifecycle, &exp, PEND_WRITING,
                memory_order_relaxed, memory_order_relaxed)) {
            dev_mem_fence();
            return i;
        }
    }
    // Never overwrite an active ungrounded pending prediction (PEND_WRITING / PEND_COMMITTED / PEND_CLAIMED)
    return S3_INVALID_SLOT;
}

inline bool verify_microprogram_dev(thread const MicroProgramV3S& p) {
    if (p.instr_count == 0u || p.instr_count > S3_MAX_PROG_LEN) return false;
    if (p.prog_id >= S3_MAX_PROGS) return false;
    if (!(p.cadence_scale > 0.05f && p.cadence_scale <= 16.0f)) return false;
    if (!isfinite(p.hist_weight) || !isfinite(p.vel_weight) ||
        !isfinite(p.fork_thresh) || !isfinite(p.retro_thresh) ||
        !isfinite(p.lr_mult) || p.lr_mult < 0.0f || p.lr_mult > 10.0f) return false;
    uint emit_c = 0u, fork_c = 0u, morpho_c = 0u;
    for (uint i = 0u; i < p.instr_count; ++i) {
        MicroInstrS3 ins = p.code[i];
        if (ins.opcode > SMOP_HALT) return false;
        if (ins.dst >= 8u || ins.src_a >= 8u || ins.src_b >= 8u) return false;
        if (ins.opcode == SMOP_EMIT_ACT)     ++emit_c;
        if (ins.opcode == SMOP_FORK_WEAK)    ++fork_c;
        if (ins.opcode == SMOP_MORPHO_CHECK) ++morpho_c;
    }
    if (emit_c > 1u || fork_c > 1u || morpho_c > 1u) return false;
    return true;
}

// ============================================================================
// KERNEL 0: Immutable Previous-Wave Head Snapshot (for Causal DAG parent_b)
// ============================================================================
kernel void v3s_snapshot_heads_kernel(
    constant BatchOpParamsS3&   params     [[buffer(0)]],
    device const FrontierV3S*   frontiers  [[buffer(1)]],
    device const float*         lsh_planes [[buffer(2)]],
    device HeadSnapshotV3S*     head_snaps [[buffer(3)]],
    uint                        tid        [[thread_position_in_grid]])
{
    if (tid >= params.num_frontiers) return;
    FrontierV3S f = frontiers[tid];
    HeadSnapshotV3S hs;
    hs.act_key    = KEY_NONE;
    hs.traj_key   = KEY_NONE;
    hs.node_key   = KEY_NONE;
    hs.geom_key.space_id = 0u;
    hs.geom_key.version  = 0u;
    hs.local_time = 0UL;
    hs.valid      = 0u;
    hs.sem_bucket = 0u;
    for (uint d = 0u; d < S3_DIM; ++d) {
        hs.z_head[d]    = 0.0f;
        hs.vel_out[d]   = 0.0f;
        hs.ctx_carry[d] = 0.0f;
    }
    if ((f.status == FRONTIER_ACTIVE || f.status == FRONTIER_WEAK || f.status == FRONTIER_RETRO) &&
        f.head_ref.expected_key != KEY_NONE) {
        hs.act_key    = f.head_ref.expected_key;
        hs.traj_key   = f.traj_key;
        hs.node_key   = f.cur_node_key;
        hs.geom_key   = f.geom_key;
        hs.local_time = f.local_time;
        hs.valid      = 1u;
        float ztmp[32];
        for (uint d = 0u; d < S3_DIM; ++d) {
            ztmp[d]         = f.z_head[d];
            hs.z_head[d]    = f.z_head[d];
            hs.vel_out[d]   = f.vel_cur[d];
            hs.ctx_carry[d] = f.ctx_carry[d];
        }
        hs.sem_bucket = compute_sem_bucket_dev(ztmp, lsh_planes);
    }
    head_snaps[tid] = hs;
}

// ============================================================================
// KERNEL 1: GPU-First Design B+D Tile Step Kernel (256 nodes/tile, 128 threads)
// ============================================================================
kernel void v3s_tile_step_kernel(
    constant StepWaveParamsS3&      params          [[buffer(0)]],
    device NodeV3S*                 nodes           [[buffer(1)]],
    device half*                    node_z_fine     [[buffer(2)]],
    device FrontierV3S*             frontiers       [[buffer(3)]],
    device ActRecordV3S*            hot_acts        [[buffer(4)]],
    device ColdSummaryV3S*          cold_summaries  [[buffer(5)]],
    device PendingPredV3S*          pending_preds   [[buffer(6)]],
    device ActRecordV3S*            protected_rare  [[buffer(7)]],
    device const RegionParamsS3*    regions         [[buffer(8)]],
    device const MicroProgramV3S*   progs           [[buffer(9)]],
    device uint*                    sem_buckets     [[buffer(10)]],
    device uint*                    cold_buckets    [[buffer(11)]],
    device const float*             lsh_planes      [[buffer(12)]],
    device DeviceCursorsS3*         cursors         [[buffer(13)]],
    device StatCounter64Dev*        stats           [[buffer(14)]],
    device atomic_uint*             node_claim      [[buffer(15)]],
    device atomic_uint*             frontier_claim  [[buffer(16)]],
    device atomic_uint*             pending_claim   [[buffer(17)]],
    device PendingPredV3S*          step_pred_out   [[buffer(18)]],
    device atomic_uint*             node_locks      [[buffer(19)]],
    device const HeadSnapshotV3S*   head_snaps      [[buffer(20)]],
    device RetainedDirEntry*        retained_dir    [[buffer(21)]],
    device PendingSourceAnchor*     pending_anchors [[buffer(22)]],
    device atomic_uint*             dir_locks       [[buffer(23)]],
    device atomic_uint*             hot_locks       [[buffer(24)]],
    device atomic_uint*             cold_locks      [[buffer(25)]],
    device atomic_uint*             prot_locks      [[buffer(26)]],
    uint                            tg_id           [[threadgroup_position_in_grid]],
    uint                            ltid            [[thread_position_in_threadgroup]],
    uint                            tg_size         [[threads_per_threadgroup]])
{
    (void)pending_claim;
    // Threadgroup SRAM (~18 KB total — well inside Apple M5 Pro 32 KB limit!)
    threadgroup half        s_node_z[S3_TILE_NODES][S3_DIM]; // 16 KB
    threadgroup uchar       s_maturity[S3_TILE_NODES];       // 256 B
    threadgroup uchar       s_region[S3_TILE_NODES];         // 256 B
    threadgroup ushort      s_local_f[TILE_LOCAL_F_CAP];     // 1 KB
    threadgroup atomic_uint s_local_n;

    uint tile_base = tg_id * S3_TILE_NODES;
    uint tile_count = (tile_base < params.num_nodes) ? min(S3_TILE_NODES, params.num_nodes - tile_base) : 0u;

    if (ltid == 0u) {
        atomic_store_explicit(&s_local_n, 0u, memory_order_relaxed);
    }

    // Cooperative load of 256 tile nodes' 32D coarse geometry into TG SRAM (2 nodes/thread)
    for (uint local_n = ltid; local_n < S3_TILE_NODES; local_n += tg_size) {
        if (local_n < tile_count) {
            uint gnode = tile_base + local_n;
            s_maturity[local_n] = uchar(nodes[gnode].maturity);
            s_region[local_n]   = uchar(nodes[gnode].region_id & 0xFFu);
            for (uint d = 0u; d < S3_DIM; ++d) {
                s_node_z[local_n][d] = half(nodes[gnode].z_proto[d]);
            }
        } else {
            s_maturity[local_n] = uchar(NODE_EMPTY);
            s_region[local_n]   = 0u;
            for (uint d = 0u; d < S3_DIM; ++d) s_node_z[local_n][d] = half(0.0f);
        }
    }

    // Cooperative scan of runnable frontiers belonging to this tile
    for (uint fi = ltid; fi < params.num_frontiers; fi += tg_size) {
        if (params.target_frontier != 0xFFFFFFFFu && fi != params.target_frontier) continue;
        uint st = frontiers[fi].status;
        if (st != FRONTIER_ACTIVE && st != FRONTIER_WEAK && st != FRONTIER_RETRO) continue;
        if (params.force_step == 0u && params.now_time < frontiers[fi].next_ready_time) continue;
        uint f_tile = (frontiers[fi].cur_node_slot < params.num_nodes)
            ? (frontiers[fi].cur_node_slot / S3_TILE_NODES)
            : (frontiers[fi].tile_id % max(1u, params.num_tiles));
        if (f_tile == tg_id) {
            uint pos = atomic_fetch_add_explicit(&s_local_n, 1u, memory_order_relaxed);
            if (pos < TILE_LOCAL_F_CAP) s_local_f[pos] = ushort(fi);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint local_f_count = min(atomic_load_explicit(&s_local_n, memory_order_relaxed), TILE_LOCAL_F_CAP);

    // Process each runnable frontier in this tile
    for (uint idx = ltid; idx < local_f_count; idx += tg_size) {
        uint f_idx = uint(s_local_f[idx]);
        FrontierV3S f = frontiers[f_idx];

        // Validate head_ref cleanly
        if (f.head_ref.expected_key != KEY_NONE) {
            ActRecordV3S head_tmp;
            (void)resolve_hot_ref_dev(f.head_ref, hot_acts, hot_locks, params.hot_act_cap,
                                      protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                      retained_dir, dir_locks, params.dir_mask, pending_anchors, stats, true, head_tmp);
        }

        uint r_id = (f.cur_node_slot < params.num_nodes)
            ? (nodes[f.cur_node_slot].region_id % S3_NUM_REGIONS)
            : 0u;
        RegionParamsS3 reg = regions[r_id];
        MicroProgramV3S prog = progs[f.prog_id % S3_MAX_PROGS];
        if (prog.law_version > 1u || prog.prog_id >= 4u) {
            stat_inc(stats, ST_CUSTOM_PROG_EXECS);
        }

        // Fast opcode presence mask honoring prog.code[0..prog.instr_count-1]
        uint op_mask = 0u;
        uint icount = min(prog.instr_count, S3_MAX_PROG_LEN);
        for (uint pc = 0u; pc < icount; ++pc) {
            uint op = uint(prog.code[pc].opcode);
            if (op == SMOP_HALT) break;
            if (op <= SMOP_HALT) op_mask |= (1u << op);
        }
        bool do_gather_hist  = (op_mask & (1u << SMOP_GATHER_HIST))  != 0u;
        bool do_mod_apply    = (op_mask & (1u << SMOP_MOD_APPLY))    != 0u;
        bool do_predict_cont = (op_mask & (1u << SMOP_PREDICT_CONT)) != 0u;
        bool do_resolve_cand = (op_mask & (1u << SMOP_RESOLVE_CAND)) != 0u;
        bool do_emit_act     = (op_mask & (1u << SMOP_EMIT_ACT))     != 0u;
        bool do_morpho_check = (op_mask & (1u << SMOP_MORPHO_CHECK)) != 0u;
        bool do_fork_weak    = (op_mask & (1u << SMOP_FORK_WEAK))    != 0u;

        // --------------------------------------------------------------------
        // 1. 5-Source Causal Historical Factor Gather on GPU
        // --------------------------------------------------------------------
        float weighted_vel[32];
        for (uint d = 0u; d < S3_DIM; ++d) weighted_vel[d] = 0.0f;
        float total_w = 0.0f;

        ulong seen_acts[24];
        uint  seen_act_n = 0u;
        ulong seen_other_p[12];
        uint  seen_op_n = 0u;
        uint  fac_idx = 0u;

        float recall_gain = do_mod_apply
            ? clamp(reg.mod_vec[0] * (1.0f - 0.45f * reg.mod_vec[1]), 0.1f, 4.0f)
            : 1.0f;

        // Helper macro-like inline accumulation honoring shuffle_hist_factors
        // Source 1: Own causal ancestry (up to 4 hops)
        if (do_gather_hist && params.disable_own_hist == 0u && f.head_ref.expected_key != KEY_NONE) {
            HotRef cur_ref = f.head_ref;
            ulong next_key = KEY_NONE;
            float hop_decay = 0.90f;
            for (uint hop = 0u; hop < 4u; ++hop) {
                ActRecordV3S anc;
                uint st = (hop == 0u)
                    ? resolve_hot_ref_dev(cur_ref, hot_acts, hot_locks, params.hot_act_cap,
                                          protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                          retained_dir, dir_locks, params.dir_mask, pending_anchors, stats, false, anc)
                    : resolve_act_key_dev(next_key, hot_acts, hot_locks, params.hot_act_cap,
                                          protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                          retained_dir, dir_locks, params.dir_mask, pending_anchors, stats, false, anc);
                if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) break;
                bool dup = false;
                for (uint s = 0u; s < seen_act_n; ++s) if (seen_acts[s] == anc.act_key) { dup = true; break; }
                if (geom_key_eq_dev(anc.orig_geom_key, f.geom_key) && !dup) {
                    if (seen_act_n < 24u) seen_acts[seen_act_n++] = anc.act_key;
                    float cs = 0.0f;
                    for (uint d = 0u; d < S3_DIM; ++d) cs += anc.ctx_carry[d] * f.ctx_carry[d];
                    float ctx_sim = 0.35f + 0.65f * max(0.0f, cs);
                    float w = hop_decay * ctx_sim * (0.5f + anc.salience) * recall_gain;
                    uint shift = (fac_idx * 7u + 13u) % S3_DIM;
                    for (uint d = 0u; d < S3_DIM; ++d) {
                        float v = (params.shuffle_hist_factors != 0u)
                            ? ((((d + fac_idx) & 1u) != 0u ? -1.0f : 1.0f) * anc.vel_out[(d + shift) % S3_DIM])
                            : anc.vel_out[d];
                        weighted_vel[d] += w * v;
                    }
                    total_w += w;
                    fac_idx++;
                    stat_inc(stats, ST_OWN_HIST_FACTORS);
                }
                next_key = anc.parent_a;
                if (next_key == KEY_NONE) break;
                hop_decay *= 0.60f;
            }
        }

        // Source 2: Same node's bounded NodeHistEntry[8]
        if (do_gather_hist &&
            f.cur_node_slot < params.num_nodes &&
            nodes[f.cur_node_slot].maturity != NODE_EMPTY &&
            nodes[f.cur_node_slot].maturity != NODE_PRUNED) {
            for (uint i = 0u; i < S3_NODE_HIST_REFS; ++i) {
                HotRef hr = nodes[f.cur_node_slot].hist_refs[i].hot_ref;
                if (hr.expected_key == KEY_NONE) continue;
                ActRecordV3S rec;
                uint st = resolve_hot_ref_dev(hr, hot_acts, hot_locks, params.hot_act_cap,
                                              protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                              retained_dir, dir_locks, params.dir_mask, pending_anchors, stats, false, rec);
                if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) continue;
                if (!geom_key_eq_dev(rec.orig_geom_key, f.geom_key)) continue;
                bool dup = false;
                for (uint s = 0u; s < seen_act_n; ++s) if (seen_acts[s] == rec.act_key) { dup = true; break; }
                if (dup) continue;

                bool is_other = (rec.traj_key != KEY_NONE && rec.traj_key != f.traj_key);
                if (is_other) {
                    if (params.disable_other_traj_hist != 0u) continue;
                    bool pdup = false;
                    if (rec.parent_a != KEY_NONE) {
                        for (uint s = 0u; s < seen_op_n; ++s) if (seen_other_p[s] == rec.parent_a) { pdup = true; break; }
                    }
                    if (pdup) continue;
                    if (rec.parent_a != KEY_NONE && seen_op_n < 12u) seen_other_p[seen_op_n++] = rec.parent_a;
                }
                if (seen_act_n < 24u) seen_acts[seen_act_n++] = rec.act_key;

                float cs = 0.0f;
                for (uint d = 0u; d < S3_DIM; ++d) cs += rec.ctx_carry[d] * f.ctx_carry[d];
                float ctx_sim = 0.30f + 0.70f * max(0.0f, cs);
                float w = 0.65f * ctx_sim * (0.4f + rec.salience) * recall_gain;
                uint shift = (fac_idx * 7u + 13u) % S3_DIM;
                for (uint d = 0u; d < S3_DIM; ++d) {
                    float v = (params.shuffle_hist_factors != 0u)
                        ? ((((d + fac_idx) & 1u) != 0u ? -1.0f : 1.0f) * rec.vel_out[(d + shift) % S3_DIM])
                        : rec.vel_out[d];
                    weighted_vel[d] += w * v;
                }
                total_w += w;
                fac_idx++;
                stat_inc(stats, is_other ? ST_OTHER_TRAJ_FACTORS : ST_SAME_NODE_FACTORS);
            }
        }

        // Source 3: Nearby nodes — (3a) Intra-tile TG SRAM coarse-32D top-4 -> fine-256D refinement
        //                        + (3b) Cross-tile 64-bucket SemanticHashIndex
        uint sem_b = compute_sem_bucket_dev(f.z_head, lsh_planes);
        if (do_gather_hist && params.disable_nearby_hist == 0u) {
            // 3a: Intra-tile coarse-32D top-4 selection from TG SRAM
            uint top4_slot[4] = { S3_INVALID_SLOT, S3_INVALID_SLOT, S3_INVALID_SLOT, S3_INVALID_SLOT };
            float top4_sim[4] = { 0.15f, 0.15f, 0.15f, 0.15f };
            for (uint ln = 0u; ln < tile_count; ++ln) {
                uchar mat = s_maturity[ln];
                if (mat != uchar(NODE_MATURE) && mat != uchar(NODE_TENTATIVE)) continue;
                uint gslot = tile_base + ln;
                if (gslot == f.cur_node_slot) continue;
                float dot = 0.0f;
                for (uint d = 0u; d < S3_DIM; ++d) dot += f.z_head[d] * float(s_node_z[ln][d]);
                if (dot > top4_sim[3]) {
                    uint pos = 3u;
                    while (pos > 0u && dot > top4_sim[pos - 1u]) {
                        top4_sim[pos]  = top4_sim[pos - 1u];
                        top4_slot[pos] = top4_slot[pos - 1u];
                        pos--;
                    }
                    top4_sim[pos]  = dot;
                    top4_slot[pos] = gslot;
                }
            }
            for (uint k = 0u; k < 4u; ++k) {
                uint nslot = top4_slot[k];
                if (nslot == S3_INVALID_SLOT) continue;
                if (!geom_key_eq_dev(nodes[nslot].geom_key, f.geom_key)) continue;
                float sim = top4_sim[k];
                // Refine cosine affinity with Matryoshka-256 fine geometry when available
                if (params.has_fine_geom != 0u && f.cur_node_slot < params.num_nodes) {
                    float fsim = fine_cos_256(node_z_fine, f.cur_node_slot, nslot);
                    sim = 0.5f * sim + 0.5f * max(0.0f, fsim);
                    atomic_fetch_add_explicit(&cursors->fine_refine_hits, 1u, memory_order_relaxed);
                }
                uint g_here = 0u;
                for (uint h = 0u; h < S3_NODE_HIST_REFS && g_here < 2u; ++h) {
                    HotRef hr = nodes[nslot].hist_refs[h].hot_ref;
                    if (hr.expected_key == KEY_NONE) continue;
                    ActRecordV3S rec;
                    uint st = resolve_hot_ref_dev(hr, hot_acts, hot_locks, params.hot_act_cap,
                                                  protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                                  retained_dir, dir_locks, params.dir_mask, pending_anchors, stats, false, rec);
                    if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) continue;
                    if (!geom_key_eq_dev(rec.orig_geom_key, f.geom_key)) continue;
                    bool dup = false;
                    for (uint s = 0u; s < seen_act_n; ++s) if (seen_acts[s] == rec.act_key) { dup = true; break; }
                    if (dup) continue;
                    if (params.disable_other_traj_hist != 0u && rec.traj_key != KEY_NONE && rec.traj_key != f.traj_key) continue;
                    if (seen_act_n < 24u) seen_acts[seen_act_n++] = rec.act_key;

                    float cs = 0.0f;
                    for (uint d = 0u; d < S3_DIM; ++d) cs += rec.ctx_carry[d] * f.ctx_carry[d];
                    float ctx_sim = 0.30f + 0.70f * max(0.0f, cs);
                    float w = 0.60f * max(0.15f, sim) * ctx_sim * (0.4f + rec.salience) * recall_gain;
                    uint shift = (fac_idx * 7u + 13u) % S3_DIM;
                    for (uint d = 0u; d < S3_DIM; ++d) {
                        float v = (params.shuffle_hist_factors != 0u)
                            ? ((((d + fac_idx) & 1u) != 0u ? -1.0f : 1.0f) * rec.vel_out[(d + shift) % S3_DIM])
                            : rec.vel_out[d];
                        weighted_vel[d] += w * v;
                    }
                    total_w += w;
                    fac_idx++;
                    g_here++;
                    stat_inc(stats, ST_NEARBY_NODE_FACTORS);
                }
            }

            // 3b: Cross-tile 64-bucket SemanticHashIndex
            uint bcheck[3] = { sem_b, sem_b ^ 1u, sem_b ^ 2u };
            for (uint bi = 0u; bi < 3u; ++bi) {
                uint base = bcheck[bi] * S3_BUCKET_CAP;
                for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
                    uint nslot = sem_buckets[base + j];
                    if (nslot == S3_INVALID_SLOT || nslot >= params.num_nodes || nslot == f.cur_node_slot) continue;
                    uint mat = nodes[nslot].maturity;
                    if (mat != NODE_MATURE && mat != NODE_TENTATIVE) continue;
                    if (!geom_key_eq_dev(nodes[nslot].geom_key, f.geom_key)) continue;
                    float sim = dev_vec_dot_dev(f.z_head, nodes[nslot].z_proto);
                    if (sim < 0.15f) continue;

                    uint g_here = 0u;
                    for (uint h = 0u; h < S3_NODE_HIST_REFS && g_here < 2u; ++h) {
                        HotRef hr = nodes[nslot].hist_refs[h].hot_ref;
                        if (hr.expected_key == KEY_NONE) continue;
                        ActRecordV3S rec;
                        uint st = resolve_hot_ref_dev(hr, hot_acts, hot_locks, params.hot_act_cap,
                                                      protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                                      retained_dir, dir_locks, params.dir_mask, pending_anchors, stats, false, rec);
                        if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) continue;
                        if (!geom_key_eq_dev(rec.orig_geom_key, f.geom_key)) continue;
                        bool dup = false;
                        for (uint s = 0u; s < seen_act_n; ++s) if (seen_acts[s] == rec.act_key) { dup = true; break; }
                        if (dup) continue;
                        if (params.disable_other_traj_hist != 0u && rec.traj_key != KEY_NONE && rec.traj_key != f.traj_key) continue;
                        if (seen_act_n < 24u) seen_acts[seen_act_n++] = rec.act_key;

                        float cs = 0.0f;
                        for (uint d = 0u; d < S3_DIM; ++d) cs += rec.ctx_carry[d] * f.ctx_carry[d];
                        float ctx_sim = 0.30f + 0.70f * max(0.0f, cs);
                        float w = 0.60f * sim * ctx_sim * (0.4f + rec.salience) * recall_gain;
                        uint shift = (fac_idx * 7u + 13u) % S3_DIM;
                        for (uint d = 0u; d < S3_DIM; ++d) {
                            float v = (params.shuffle_hist_factors != 0u)
                                ? ((((d + fac_idx) & 1u) != 0u ? -1.0f : 1.0f) * rec.vel_out[(d + shift) % S3_DIM])
                                : rec.vel_out[d];
                            weighted_vel[d] += w * v;
                        }
                        total_w += w;
                        fac_idx++;
                        g_here++;
                        stat_inc(stats, ST_NEARBY_NODE_FACTORS);
                        if (nodes[nslot].tile_id != f.tile_id) {
                            stat_inc(stats, ST_CROSS_TILE_NEARBY_HITS);
                            stat_inc(stats, ST_CROSS_TILE_MSGS);
                        }
                    }
                }
            }
        }

        // Source 4: Other trajectory heads (from immutable previous-wave head_snaps)
        //           + historical other-trajectory fragments (seqlock-guarded, parent_a dedup)
        ulong contributing_other_act_key = KEY_NONE;
        float best_other_causal_w = 0.0f;
        if (do_gather_hist && params.disable_other_traj_hist == 0u) {
            uint added_other = 0u;
            // 4a: Immutable previous-wave head_snaps -> genuine causal parent_b source!
            uint snap_lim = min(params.num_frontiers, 256u);
            for (uint g_idx = 0u; g_idx < snap_lim && added_other < 6u; ++g_idx) {
                if (g_idx == f_idx) continue;
                device const HeadSnapshotV3S& hs = head_snaps[g_idx];
                if (hs.valid == 0u || hs.act_key == KEY_NONE) continue;
                if (hs.traj_key == KEY_NONE || hs.traj_key == f.traj_key) continue;
                if (hs.act_key == f.head_ref.expected_key) continue;
                if (!geom_key_eq_dev(hs.geom_key, f.geom_key)) continue;
                bool dup = false;
                for (uint s = 0u; s < seen_act_n; ++s) if (seen_acts[s] == hs.act_key) { dup = true; break; }
                if (dup) continue;
                float sim = dev_vec_dot_dev(f.z_head, hs.z_head);
                if (sim < 0.25f) continue;

                if (seen_act_n < 24u) seen_acts[seen_act_n++] = hs.act_key;
                float cs = 0.0f;
                for (uint d = 0u; d < S3_DIM; ++d) cs += hs.ctx_carry[d] * f.ctx_carry[d];
                float ctx_sim = 0.30f + 0.70f * max(0.0f, cs);
                float w = 0.55f * sim * ctx_sim * recall_gain;
                uint shift = (fac_idx * 7u + 13u) % S3_DIM;
                for (uint d = 0u; d < S3_DIM; ++d) {
                    float v = (params.shuffle_hist_factors != 0u)
                        ? ((((d + fac_idx) & 1u) != 0u ? -1.0f : 1.0f) * hs.vel_out[(d + shift) % S3_DIM])
                        : hs.vel_out[d];
                    weighted_vel[d] += w * v;
                }
                total_w += w;
                fac_idx++;
                added_other++;
                stat_inc(stats, ST_OTHER_TRAJ_FACTORS);

                // Record causal parent_b ONLY when another trajectory's published head from
                // head_snaps genuinely contributed nonzero causal weight BEFORE forecasting!
                if (w > best_other_causal_w && sim >= 0.75f) {
                    best_other_causal_w = w;
                    contributing_other_act_key = hs.act_key;
                }
            }

            // 4b: Recent hot-ring other-trajectory fragments (per-slot try-lock guarded)
            if (params.hot_act_cap > 0u) {
                uint scan_lim = min(params.hot_act_cap, 256u);
                uint hcur = atomic_load_explicit(&cursors->hot_cursor, memory_order_relaxed);
                for (uint off = 0u; off < scan_lim && added_other < 6u; ++off) {
                    uint slot = (hcur + params.hot_act_cap - 1u - (off % params.hot_act_cap)) % params.hot_act_cap;
                    if (!try_lock_u32_dev(hot_locks, slot, 32u)) continue;
                    uint pub0 = atomic_load_explicit((device atomic_uint*)&hot_acts[slot].pub_state, memory_order_relaxed);
                    ulong key0 = hot_acts[slot].act_key;
                    if (pub0 != 1u || key0 == KEY_NONE) {
                        unlock_u32_dev(hot_locks, slot);
                        continue;
                    }
                    ActRecordV3S rec = hot_acts[slot];
                    unlock_u32_dev(hot_locks, slot);
                    if (rec.traj_key == KEY_NONE || rec.traj_key == f.traj_key) continue;
                    if (!geom_key_eq_dev(rec.orig_geom_key, f.geom_key)) continue;
                    bool dup = false;
                    for (uint s = 0u; s < seen_act_n; ++s) if (seen_acts[s] == rec.act_key) { dup = true; break; }
                    if (dup) continue;
                    bool pdup = false;
                    if (rec.parent_a != KEY_NONE) {
                        for (uint s = 0u; s < seen_op_n; ++s) if (seen_other_p[s] == rec.parent_a) { pdup = true; break; }
                    }
                    if (pdup) continue;
                    float sim = dev_vec_dot(f.z_head, rec.z_visit);
                    if (sim < 0.25f) continue;

                    if (seen_act_n < 24u) seen_acts[seen_act_n++] = rec.act_key;
                    if (rec.parent_a != KEY_NONE && seen_op_n < 12u) seen_other_p[seen_op_n++] = rec.parent_a;

                    float w = 0.55f * sim * (0.4f + rec.salience) * recall_gain;
                    uint shift = (fac_idx * 7u + 13u) % S3_DIM;
                    for (uint d = 0u; d < S3_DIM; ++d) {
                        float v = (params.shuffle_hist_factors != 0u)
                            ? ((((d + fac_idx) & 1u) != 0u ? -1.0f : 1.0f) * rec.vel_out[(d + shift) % S3_DIM])
                            : rec.vel_out[d];
                        weighted_vel[d] += w * v;
                    }
                    total_w += w;
                    fac_idx++;
                    added_other++;
                    stat_inc(stats, ST_OTHER_TRAJ_FACTORS);
                }
            }
        }

        // Source 5: Semantic-bucketed ColdSummaryV3S
        if (do_gather_hist && params.disable_cold_hist == 0u) {
            uint cbuckets[2] = { sem_b, sem_b ^ 1u };
            for (uint bi = 0u; bi < 2u; ++bi) {
                uint base = cbuckets[bi] * S3_BUCKET_CAP;
                for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
                    uint cslot = cold_buckets[base + j];
                    if (cslot == S3_INVALID_SLOT || cslot >= params.cold_cap) continue;
                    if (!try_lock_u32_dev(cold_locks, cslot, 32u)) continue;
                    ColdSummaryV3S cs = cold_summaries[cslot];
                    unlock_u32_dev(cold_locks, cslot);
                    if (cs.summary_key == KEY_NONE) continue;
                    if (!geom_key_eq_dev(cs.geom_key, f.geom_key)) continue;
                    bool dup = false;
                    for (uint s = 0u; s < seen_act_n; ++s) if (seen_acts[s] == cs.rep_act_key) { dup = true; break; }
                    if (dup) continue;
                    float sim = dev_vec_dot(f.z_head, cs.z_rep);
                    if (sim < 0.15f) continue;

                    if (seen_act_n < 24u) seen_acts[seen_act_n++] = cs.rep_act_key;
                    float w = 0.55f * sim * (0.35f + cs.salience) * recall_gain;
                    uint shift = (fac_idx * 7u + 13u) % S3_DIM;
                    for (uint d = 0u; d < S3_DIM; ++d) {
                        float v = (params.shuffle_hist_factors != 0u)
                            ? ((((d + fac_idx) & 1u) != 0u ? -1.0f : 1.0f) * cs.vel_out_rep[(d + shift) % S3_DIM])
                            : cs.vel_out_rep[d];
                        weighted_vel[d] += w * v;
                    }
                    total_w += w;
                    fac_idx++;
                    stat_inc(stats, ST_COLD_SUMMARY_HITS);
                }
            }
        }

        if (total_w > 1e-6f) {
            float inv = 1.0f / total_w;
            for (uint d = 0u; d < S3_DIM; ++d) weighted_vel[d] *= inv;
        }

        // --------------------------------------------------------------------
        // 2. 6D Modulation & Decoupled Timing
        // --------------------------------------------------------------------
        float tempo = do_mod_apply ? max(0.15f, reg.mod_vec[2]) : 1.0f;
        float eff_dt = clamp(f.cadence_dt * prog.cadence_scale / tempo, 0.25f, 32.0f);
        f.phase_acc += f.omega_phase * eff_dt;
        float dt_step = clamp(0.35f * eff_dt, 0.10f, 0.75f);

        float edge_vel[32];
        for (uint d = 0u; d < S3_DIM; ++d) edge_vel[d] = 0.0f;
        bool has_edge = false;
        if (f.cur_node_slot < params.num_nodes && nodes[f.cur_node_slot].maturity != NODE_EMPTY) {
            float best_w = 0.0f;
            for (uint e = 0u; e < S3_K_EDGES; ++e) {
                if (nodes[f.cur_node_slot].edges[e].dst_key != KEY_NONE &&
                    nodes[f.cur_node_slot].edges[e].grounded_updates > 0u &&
                    nodes[f.cur_node_slot].edges[e].weight > best_w) {
                    best_w = nodes[f.cur_node_slot].edges[e].weight;
                    for (uint d = 0u; d < S3_DIM; ++d) edge_vel[d] = nodes[f.cur_node_slot].edges[e].delta_z[d];
                    has_edge = true;
                }
            }
        }

        // --------------------------------------------------------------------
        // 3. Continuous Movement Forecast z_hat_h1 + Conditional 2-Step z_hat_h2
        // --------------------------------------------------------------------
        float z_hat_h1[32];
        float z_hat_h2[32];
        uint b_h1 = 0u;
        if (do_predict_cont) {
            for (uint d = 0u; d < S3_DIM; ++d) {
                float v1 = prog.vel_weight * f.vel_cur[d]
                         + prog.hist_weight * weighted_vel[d]
                         + (has_edge ? 0.20f * edge_vel[d] : 0.0f)
                         + 0.08f * f.ctx_carry[d];
                z_hat_h1[d] = f.z_head[d] + dt_step * v1;
            }
            dev_vec_normalize(z_hat_h1);

            float vel_mid[32], ctx_mid[32], vel_hist_h2[32];
            for (uint d = 0u; d < S3_DIM; ++d) {
                vel_mid[d]     = z_hat_h1[d] - f.z_head[d];
                ctx_mid[d]     = 0.75f * f.ctx_carry[d] + 0.25f * z_hat_h1[d];
                vel_hist_h2[d] = 0.0f;
            }
            dev_vec_normalize(ctx_mid);

            b_h1 = compute_sem_bucket_dev(z_hat_h1, lsh_planes);
            float w_h2_sum = 0.0f;
            for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
                uint ns_h1 = sem_buckets[b_h1 * S3_BUCKET_CAP + j];
                if (ns_h1 == S3_INVALID_SLOT || ns_h1 >= params.num_nodes) continue;
                uint mat = nodes[ns_h1].maturity;
                if (mat != NODE_MATURE && mat != NODE_TENTATIVE) continue;
                if (!geom_key_eq_dev(nodes[ns_h1].geom_key, f.geom_key)) continue;
                float sim = max(0.0f, dev_vec_dot_dev(z_hat_h1, nodes[ns_h1].z_proto));
                if (sim > 0.2f && nodes[ns_h1].edges[0].dst_key != KEY_NONE) {
                    for (uint d = 0u; d < S3_DIM; ++d) vel_hist_h2[d] += sim * nodes[ns_h1].edges[0].delta_z[d];
                    w_h2_sum += sim;
                }
            }
            if (w_h2_sum > 1e-5f) {
                float inv = 1.0f / w_h2_sum;
                for (uint d = 0u; d < S3_DIM; ++d) vel_hist_h2[d] *= inv;
            }
            float phase_turn = 0.12f * sin(f.phase_acc + 0.5f);
            for (uint d = 0u; d < S3_DIM; ++d) {
                float rot_d = z_hat_h1[(d + 1u) % S3_DIM] - z_hat_h1[(d + S3_DIM - 1u) % S3_DIM];
                float v2 = prog.vel_weight * vel_mid[d]
                         + prog.hist_weight * vel_hist_h2[d]
                         + 0.10f * ctx_mid[d]
                         + phase_turn * rot_d;
                z_hat_h2[d] = z_hat_h1[d] + dt_step * v2;
            }
            dev_vec_normalize(z_hat_h2);
        } else {
            for (uint d = 0u; d < S3_DIM; ++d) {
                z_hat_h1[d] = f.z_head[d];
                z_hat_h2[d] = f.z_head[d];
            }
            b_h1 = compute_sem_bucket_dev(z_hat_h1, lsh_planes);
        }

        float uncertainty = clamp(0.85f / (1.0f + total_w) + 0.30f * f.last_err, 0.05f, 1.0f);
        float env_likelihood = clamp(1.0f - 0.65f * uncertainty, 0.05f, 0.99f);
        float priority = do_mod_apply
            ? clamp(
                f.energy * (0.45f + 0.55f * uncertainty) * reg.mod_vec[0] * (1.0f - 0.35f * reg.mod_vec[1])
                + 0.30f * reg.mod_vec[5],
                0.01f, 10.0f)
            : clamp(f.energy * (0.45f + 0.55f * uncertainty), 0.01f, 10.0f);

        // --------------------------------------------------------------------
        // 4. Stage PendingPredV3S (PEND_WRITING; published to PEND_COMMITTED
        //    AFTER source_act_key & PendingSourceAnchor are finalized!)
        // --------------------------------------------------------------------
        uint p_slot = do_predict_cont ? alloc_pending_slot_dev(pending_preds) : S3_INVALID_SLOT;
        PendingPredV3S pp;
        pp.pred_key            = (p_slot != S3_INVALID_SLOT) ? alloc_key_dev(cursors, &cursors->next_pred_seq) : KEY_NONE;
        pp.corr_id             = params.corr_id_opt;
        pp.source_act_key      = f.head_ref.expected_key;
        pp.traj_key            = f.traj_key;
        pp.resolved_node_key   = KEY_NONE;
        pp.geom_key            = f.geom_key;
        pp.commit_time         = params.now_time;
        pp.expected_time       = params.now_time + ulong(max(1.0f, round(eff_dt)));
        pp.accept_window       = uint(max(4.0f, round(eff_dt * 4.0f)));
        pp.horizon_steps       = 2u;
        pp.lifecycle           = (p_slot != S3_INVALID_SLOT) ? PEND_WRITING : PEND_FREE;
        pp.committed           = (p_slot != S3_INVALID_SLOT) ? 1u : 0u;
        pp.grounded            = 0u;
        pp.expired             = 0u;
        pp.prompt_profile_hash = params.prompt_profile_hash;
        pp.uncertainty         = uncertainty;
        pp.env_likelihood      = env_likelihood;
        pp.pred_err_l2         = 0.0f;
        for (uint d = 0u; d < S3_DIM; ++d) {
            pp.z_hat_h1[d]   = z_hat_h1[d];
            pp.z_hat_h2[d]   = z_hat_h2[d];
            pp.z_observed[d] = 0.0f;
        }
        pp._pad_tail[0] = 0u; pp._pad_tail[1] = 0u;
        if (p_slot != S3_INVALID_SLOT) {
            pending_anchors[p_slot].valid = 0u;
        }

        // --------------------------------------------------------------------
        // 5. Optional Sparse Candidate Resolution (TG SRAM + LSH top-4 -> fine-256D rerank)
        // --------------------------------------------------------------------
        uint resolved_slot = S3_INVALID_SLOT;
        float thresh_sq = reg.unmatched_thresh_sq;

        if (do_resolve_cand) {
            uint  c_top4[4] = { S3_INVALID_SLOT, S3_INVALID_SLOT, S3_INVALID_SLOT, S3_INVALID_SLOT };
            float c_d2[4]   = { 1e30f, 1e30f, 1e30f, 1e30f };

            // 5a: Coarse 32D TG SRAM scan for top-4 candidates in current tile
            for (uint ln = 0u; ln < tile_count; ++ln) {
                uchar mat = s_maturity[ln];
                if (mat != uchar(NODE_MATURE) && mat != uchar(NODE_TENTATIVE)) continue;
                uint gslot = tile_base + ln;
                float d2 = 0.0f;
                for (uint d = 0u; d < S3_DIM; ++d) {
                    float df = z_hat_h1[d] - float(s_node_z[ln][d]);
                    d2 += df * df;
                }
                if (d2 <= thresh_sq && geom_key_eq_dev(nodes[gslot].geom_key, f.geom_key)) {
                    consider_top4_dev(c_top4, c_d2, gslot, d2, thresh_sq);
                }
            }

            // 5b: Cross-tile 64-bucket LSH lookup into same top-4 shortlist
            uint rb[3] = { b_h1, b_h1 ^ 1u, b_h1 ^ 2u };
            for (uint bi = 0u; bi < 3u; ++bi) {
                uint base = rb[bi] * S3_BUCKET_CAP;
                for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
                    uint s = sem_buckets[base + j];
                    if (s == S3_INVALID_SLOT || s >= params.num_nodes) continue;
                    uint mat = nodes[s].maturity;
                    if (mat != NODE_MATURE && mat != NODE_TENTATIVE) continue;
                    if (!geom_key_eq_dev(nodes[s].geom_key, f.geom_key)) continue;
                    float d2 = dev_vec_dist_sq(z_hat_h1, nodes[s].z_proto);
                    consider_top4_dev(c_top4, c_d2, s, d2, thresh_sq);
                }
            }

            // 5c: Fine Matryoshka-256D rerank over top-4 coarse candidates (matching CUDA)
            uint n_cands = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                if (c_top4[k] != S3_INVALID_SLOT) ++n_cands;
            }
            if (n_cands == 1u) {
                resolved_slot = c_top4[0];
            } else if (n_cands > 1u) {
                if (params.has_fine_geom != 0u && f.cur_node_slot < params.num_nodes) {
                    float best_score = -1e30f;
                    for (uint k = 0u; k < 4u; ++k) {
                        uint s = c_top4[k];
                        if (s == S3_INVALID_SLOT) continue;
                        float coarse_cos = 1.0f - 0.5f * c_d2[k];
                        float fine_cos   = fine_cos_256(node_z_fine, f.cur_node_slot, s);
                        float score      = 0.35f * coarse_cos + 0.65f * fine_cos;
                        if (score > best_score) {
                            best_score    = score;
                            resolved_slot = s;
                        }
                    }
                    atomic_fetch_add_explicit(&cursors->fine_refine_hits, 1u, memory_order_relaxed);
                } else {
                    resolved_slot = c_top4[0];
                }
            }
        }

        ulong resolved_key = KEY_NONE;
        if (resolved_slot != S3_INVALID_SLOT) {
            resolved_key = nodes[resolved_slot].node_key;
            pp.resolved_node_key = resolved_key;
            atomic_fetch_add_explicit((device atomic_uint*)&nodes[resolved_slot].visit_count, 1u, memory_order_relaxed);
            uint new_hits = atomic_fetch_add_explicit((device atomic_uint*)&nodes[resolved_slot].useful_hits, 1u, memory_order_relaxed) + 1u;
            if (do_morpho_check && new_hits >= 3u) {
                uint exp_mat = NODE_TENTATIVE;
                while (exp_mat == NODE_TENTATIVE) {
                    if (atomic_compare_exchange_weak_explicit(
                            (device atomic_uint*)&nodes[resolved_slot].maturity, &exp_mat, NODE_MATURE,
                            memory_order_relaxed, memory_order_relaxed)) {
                        stat_inc(stats, ST_NODES_MATURED);
                        break;
                    }
                }
            }
        } else {
            pp.resolved_node_key = KEY_NONE;
            stat_inc(stats, ST_UNMATCHED_PREDICTIONS);
            if (do_morpho_check) {
                uint sprouted = sprout_tentative_dev(z_hat_h1, f.geom_key, r_id,
                                                     nodes, node_z_fine, node_claim, params.num_nodes,
                                                     regions, sem_buckets, lsh_planes, cursors, stats);
                if (sprouted != S3_INVALID_SLOT) {
                    resolved_slot = sprouted;
                }
            }
        }

        // --------------------------------------------------------------------
        // 6. Causal 2-Parent DAG Convergence (Strictly from Source 4 head_snaps)
        // --------------------------------------------------------------------
        ulong conv_parent_b = contributing_other_act_key;
        if (conv_parent_b != KEY_NONE && do_emit_act) {
            stat_inc(stats, ST_CONVERGENCES_CREATED);
        }

        // --------------------------------------------------------------------
        // 7. Publish Immutable ActRecordV3S + Finalize PendingSourceAnchor & PEND_COMMITTED
        // --------------------------------------------------------------------
        HotRef new_ref = f.head_ref;
        bool act_published = false;
        ActRecordV3S rec;
        if (do_emit_act) {
            rec.act_key       = KEY_NONE;
            rec.parent_a      = f.head_ref.expected_key;
            rec.parent_b      = conv_parent_b;
            rec.traj_key      = f.traj_key;
            rec.orig_node_key = (resolved_slot != S3_INVALID_SLOT) ? nodes[resolved_slot].node_key : f.cur_node_key;
            rec.orig_geom_key = f.geom_key;
            rec.pred_key      = pp.pred_key;
            rec.evid_key      = KEY_NONE;
            rec.local_time    = params.now_time;
            rec.gen           = 0u;
            rec.pub_state     = 0u;
            rec.provenance    = PROV_IMAGINED
                              | ((f.status == FRONTIER_WEAK) ? PROV_WEAK_BRANCH : 0u)
                              | ((f.status == FRONTIER_RETRO) ? PROV_RETRO_BRANCH : 0u)
                              | ((resolved_key == KEY_NONE) ? PROV_UNMATCHED_GAP : 0u)
                              | ((conv_parent_b != KEY_NONE) ? PROV_CONVERGENCE : 0u);
            rec.sem_bucket    = 0u;
            rec.salience      = do_mod_apply
                ? clamp(0.30f + 0.45f * uncertainty + 0.20f * reg.mod_vec[5], 0.05f, 1.0f)
                : clamp(0.30f + 0.45f * uncertainty, 0.05f, 1.0f);
            rec.energy_snap   = f.energy;
            for (uint d = 0u; d < S3_DIM; ++d) {
                rec.z_visit[d]   = z_hat_h1[d];
                rec.vel_in[d]    = f.vel_cur[d];
                rec.vel_out[d]   = z_hat_h1[d] - f.z_head[d];
                rec.ctx_carry[d] = f.ctx_carry[d];
            }
            for (uint m = 0u; m < S3_D_MOD; ++m) rec.m_snap[m] = reg.mod_vec[m];
            rec._pad[0] = 0u; rec._pad[1] = 0u;

            HotRef pub_ref;
            act_published = publish_act_dev(rec, hot_acts, hot_locks, params.hot_act_cap,
                                            protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                            cold_buckets, pending_preds, retained_dir, dir_locks, params.dir_mask,
                                            lsh_planes, cursors, stats, pub_ref);
            if (act_published) {
                new_ref = pub_ref;
                if ((rec.provenance & PROV_IMAGINED) != 0u) {
                    stat_inc(stats, ST_ENDOGENOUS_IMAGINED_ACTS);
                }
                if (resolved_slot != S3_INVALID_SLOT) {
                    insert_node_hist_dev(nodes, node_locks, params.num_nodes, resolved_slot, new_ref,
                                         rec.provenance, rec.salience, params.now_time,
                                         hot_acts, hot_locks, params.hot_act_cap,
                                         protected_rare, prot_locks, retained_dir, dir_locks, params.dir_mask);
                }
            }
        }

        pp.source_act_key = new_ref.expected_key;
        if (p_slot != S3_INVALID_SLOT) {
            PendingSourceAnchor anc;
            if (act_published) {
                anc.act_key       = rec.act_key;
                anc.orig_node_key = rec.orig_node_key;
                anc.orig_geom_key = rec.orig_geom_key;
                anc.local_time    = rec.local_time;
                anc.provenance    = rec.provenance;
                anc.valid         = (rec.act_key != KEY_NONE) ? 1u : 0u;
                for (uint d = 0u; d < S3_DIM; ++d) {
                    anc.z_visit[d] = rec.z_visit[d];
                    anc.vel_out[d] = rec.vel_out[d];
                }
                for (uint m = 0u; m < S3_D_MOD; ++m) anc.m_snap[m] = rec.m_snap[m];
            } else {
                anc.act_key       = pp.source_act_key;
                anc.orig_node_key = f.cur_node_key;
                anc.orig_geom_key = f.geom_key;
                anc.local_time    = params.now_time;
                anc.provenance    = PROV_IMAGINED;
                anc.valid         = (pp.source_act_key != KEY_NONE) ? 1u : 0u;
                for (uint d = 0u; d < S3_DIM; ++d) {
                    anc.z_visit[d] = f.z_head[d];
                    anc.vel_out[d] = f.vel_cur[d];
                }
                for (uint m = 0u; m < S3_D_MOD; ++m) anc.m_snap[m] = reg.mod_vec[m];
            }
            anc._pad[0] = 0u; anc._pad[1] = 0u; anc._pad[2] = 0u; anc._pad[3] = 0u;
            pending_anchors[p_slot] = anc;
            pending_preds[p_slot]   = pp;
            dev_mem_fence();
            atomic_store_explicit((device atomic_uint*)&pending_preds[p_slot].lifecycle, PEND_COMMITTED, memory_order_relaxed);
            pp.lifecycle = PEND_COMMITTED;
            stat_inc(stats, ST_PREDICTIONS_COMMITTED);
            step_pred_out[f_idx] = pp;
        } else {
            step_pred_out[f_idx] = pp;
        }

        // --------------------------------------------------------------------
        // 8. Advance Frontier State, Independent Clock & Weak Branch Fork
        // --------------------------------------------------------------------
        for (uint d = 0u; d < S3_DIM; ++d) {
            f.vel_cur[d]   = z_hat_h1[d] - f.z_head[d];
            f.ctx_carry[d] = 0.80f * f.ctx_carry[d] + 0.20f * z_hat_h1[d];
            f.z_head[d]    = z_hat_h1[d];
        }
        dev_vec_normalize(f.ctx_carry);
        f.head_ref       = new_ref;
        f.uncertainty    = uncertainty;
        f.env_likelihood = env_likelihood;
        f.priority       = priority;
        if (resolved_slot != S3_INVALID_SLOT) {
            f.cur_node_slot = resolved_slot;
            f.cur_node_key  = nodes[resolved_slot].node_key;
            f.tile_id       = nodes[resolved_slot].tile_id;
        }
        f.steps_done      += 1u;
        f.local_time       = params.now_time;
        f.next_ready_time  = params.now_time + ulong(max(1.0f, round(eff_dt)));
        f.energy           = max(0.0f, f.energy - 0.04f);

        if (f.status == FRONTIER_WEAK) {
            if (f.energy < 0.05f) {
                f.status = FRONTIER_EXPIRED;
                stat_inc(stats, ST_WEAK_BRANCHES_EXPIRED);
            } else if (f.priority > 1.35f && f.env_likelihood > 0.65f) {
                f.status = FRONTIER_ACTIVE;
                stat_inc(stats, ST_WEAK_BRANCHES_PROMOTED);
            }
        } else if (f.energy < 0.05f) {
            f.status = FRONTIER_QUIESCENT;
        }

        if (do_fork_weak && f.status == FRONTIER_ACTIVE && f.branch_budget > 0u &&
            (reg.freeze_mask & FREEZE_FORK) == 0u &&
            (uncertainty + 0.35f * reg.mod_vec[4]) > prog.fork_thresh) {
            float alt_vel[32];
            for (uint d = 0u; d < S3_DIM; ++d) {
                alt_vel[d] = f.vel_cur[(d + 1u) % S3_DIM] * 0.6f
                           + 0.1f * signed_rand(params.wave_seed ^ (f_idx * 977u + d * 31u + f.steps_done));
            }
            uint wf = spawn_frontier_dev(FRONTIER_WEAK, f.cur_node_slot, f.z_head, alt_vel, f.ctx_carry,
                                         params.now_time + 1UL, f.head_ref, 2.5f, f.geom_key,
                                         nodes, params.num_nodes, regions, frontiers, frontier_claim,
                                         params.num_frontiers, cursors);
            if (wf != S3_INVALID_SLOT) {
                f.branch_budget -= 1u;
                stat_inc(stats, ST_WEAK_BRANCHES_SPAWNED);
            }
        }

        frontiers[f_idx] = f;

        if (!dev_vec_finite(f.z_head) || !dev_vec_finite(z_hat_h2)) {
            atomic_store_explicit(&cursors->finite_ok, 0u, memory_order_relaxed);
        }
        stat_inc(stats, ST_USEFUL_TRANSITIONS);
        if (params.silence_mode != 0u) {
            stat_inc(stats, ST_SILENCE_TRANSITIONS);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
}

// ============================================================================
// KERNEL 2: Expire Past-Window Pending Predictions (Atomic PendingLifecycle CAS)
// ============================================================================
kernel void v3s_expire_pending_kernel(
    constant BatchOpParamsS3& params        [[buffer(0)]],
    device PendingPredV3S*    pending_preds [[buffer(1)]],
    uint                      tid           [[thread_position_in_grid]])
{
    if (tid >= S3_MAX_PENDING) return;
    uint lc = atomic_load_explicit((device atomic_uint*)&pending_preds[tid].lifecycle, memory_order_relaxed);
    if (lc == PEND_COMMITTED) {
        if (params.now_time > pending_preds[tid].expected_time + ulong(pending_preds[tid].accept_window)) {
            uint exp = PEND_COMMITTED;
            if (cas_u32_dev((device atomic_uint*)&pending_preds[tid].lifecycle, exp, PEND_EXPIRED)) {
                pending_preds[tid].expired = 1u;
            }
        }
    }
}

// ============================================================================
// KERNEL 3: Sensory Ingress Kernel (OrganPacketV3S direction == 0)
// ============================================================================
kernel void v3s_sensory_kernel(
    constant BatchOpParamsS3&     params         [[buffer(0)]],
    device const OrganPacketV3S*  pkts           [[buffer(1)]],
    device NodeV3S*               nodes          [[buffer(2)]],
    device FrontierV3S*           frontiers      [[buffer(3)]],
    device ActRecordV3S*          hot_acts       [[buffer(4)]],
    device ColdSummaryV3S*        cold_summaries [[buffer(5)]],
    device const PendingPredV3S*  pending_preds  [[buffer(6)]],
    device ActRecordV3S*          protected_rare [[buffer(7)]],
    device const RegionParamsS3*  regions        [[buffer(8)]],
    device const uint*            sem_buckets    [[buffer(9)]],
    device uint*                  cold_buckets   [[buffer(10)]],
    device const float*           lsh_planes     [[buffer(11)]],
    device DeviceCursorsS3*       cursors        [[buffer(12)]],
    device StatCounter64Dev*      stats          [[buffer(13)]],
    device atomic_uint*           frontier_claim [[buffer(14)]],
    device atomic_uint*           node_locks     [[buffer(15)]],
    device RetainedDirEntry*      retained_dir   [[buffer(16)]],
    device atomic_uint*           dir_locks      [[buffer(17)]],
    device atomic_uint*           hot_locks      [[buffer(18)]],
    device atomic_uint*           cold_locks     [[buffer(19)]],
    device atomic_uint*           prot_locks     [[buffer(20)]],
    uint                          tid            [[thread_position_in_grid]])
{
    if (tid >= params.count) return;
    OrganPacketV3S pkt = pkts[tid];
    if (pkt.direction != 0u) return;
    if (!geom_key_eq_dev(pkt.geom_key, params.geom_key)) return;
    if (pkt.prompt_profile_hash != 0u && params.prompt_profile_hash != 0u &&
        pkt.prompt_profile_hash != params.prompt_profile_hash) return;
    if (pkt.needs_learned_bridge != 0u) return;
    if (pkt.organ_space_key.space_id != 0u && !geom_key_eq_dev(pkt.organ_space_key, params.geom_key)) return;
    if (!dev_vec_finite(pkt.z_vec) || !dev_vec_finite(pkt.vel_obs)) return;

    uint f_idx = S3_INVALID_SLOT;
    if (pkt.origin_traj_key != KEY_NONE) {
        for (uint i = 0u; i < params.num_frontiers; ++i) {
            if (frontiers[i].traj_key == pkt.origin_traj_key && frontiers[i].status != FRONTIER_EMPTY) {
                f_idx = i;
                break;
            }
        }
    }

    float z_in[32];
    for (uint d = 0u; d < S3_DIM; ++d) z_in[d] = pkt.z_vec[d];
    dev_vec_normalize(z_in);

    // Nearest candidate node via LSH
    uint near_slot = S3_INVALID_SLOT;
    float best_d2 = regions[0].unmatched_thresh_sq;
    uint b = compute_sem_bucket_dev(z_in, lsh_planes);
    uint bcheck[3] = { b, b ^ 1u, b ^ 2u };
    for (uint bi = 0u; bi < 3u; ++bi) {
        for (uint j = 0u; j < S3_BUCKET_CAP; ++j) {
            uint s = sem_buckets[bcheck[bi] * S3_BUCKET_CAP + j];
            if (s == S3_INVALID_SLOT || s >= params.num_nodes) continue;
            uint mat = nodes[s].maturity;
            if (mat != NODE_MATURE && mat != NODE_TENTATIVE) continue;
            if (!geom_key_eq_dev(nodes[s].geom_key, pkt.geom_key)) continue;
            float d2 = dev_vec_dist_sq(z_in, nodes[s].z_proto);
            if (d2 <= best_d2) { best_d2 = d2; near_slot = s; }
        }
    }

    if (f_idx != S3_INVALID_SLOT) {
        FrontierV3S f = frontiers[f_idx];
        float alpha = clamp(1.0f / (1.0f + max(0.01f, f.tau_sens)), 0.05f, 0.98f);
        for (uint d = 0u; d < S3_DIM; ++d) {
            f.z_head[d]  = (1.0f - alpha) * f.z_head[d]  + alpha * z_in[d];
            f.vel_cur[d] = (1.0f - alpha) * f.vel_cur[d] + alpha * pkt.vel_obs[d];
        }
        dev_vec_normalize(f.z_head);
        f.energy = min(1.0f, f.energy + 0.45f);
        if (f.status == FRONTIER_QUIESCENT) f.status = FRONTIER_ACTIVE;
        f.next_ready_time = min(f.next_ready_time, pkt.obs_time);
        frontiers[f_idx] = f;
    } else {
        float vel_in[32];
        for (uint d = 0u; d < S3_DIM; ++d) vel_in[d] = pkt.vel_obs[d];
        HotRef empty_ref;
        empty_ref.slot = S3_INVALID_SLOT;
        empty_ref.gen = 0u;
        empty_ref.expected_key = KEY_NONE;
        f_idx = spawn_frontier_dev(FRONTIER_ACTIVE, near_slot, z_in, vel_in, z_in,
                                   pkt.obs_time, empty_ref, 1.0f, pkt.geom_key,
                                   nodes, params.num_nodes, regions, frontiers,
                                   frontier_claim, params.num_frontiers, cursors);
        if (f_idx == S3_INVALID_SLOT) return;
    }

    ActRecordV3S srec;
    srec.act_key       = KEY_NONE;
    srec.parent_a      = frontiers[f_idx].head_ref.expected_key;
    srec.parent_b      = KEY_NONE;
    srec.traj_key      = frontiers[f_idx].traj_key;
    srec.orig_node_key = (near_slot != S3_INVALID_SLOT) ? nodes[near_slot].node_key : KEY_NONE;
    srec.orig_geom_key = pkt.geom_key;
    srec.pred_key      = KEY_NONE;
    srec.evid_key      = KEY_NONE;
    srec.local_time    = pkt.obs_time;
    srec.gen           = 0u;
    srec.pub_state     = 0u;
    srec.provenance    = PROV_OBSERVED | ((pkt.is_rare_exception != 0u) ? PROV_PINNED_RARE : 0u);
    srec.sem_bucket    = 0u;
    srec.salience      = (pkt.is_rare_exception != 0u) ? 0.98f : 0.65f;
    srec.energy_snap   = frontiers[f_idx].energy;
    for (uint d = 0u; d < S3_DIM; ++d) {
        srec.z_visit[d]   = frontiers[f_idx].z_head[d];
        srec.vel_in[d]    = pkt.vel_obs[d];
        srec.vel_out[d]   = pkt.vel_obs[d];
        srec.ctx_carry[d] = frontiers[f_idx].ctx_carry[d];
    }
    for (uint m = 0u; m < S3_D_MOD; ++m) srec.m_snap[m] = 0.0f;
    srec._pad[0] = 0u; srec._pad[1] = 0u;

    HotRef sref;
    if (publish_act_dev(srec, hot_acts, hot_locks, params.hot_act_cap,
                        protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                        cold_buckets, pending_preds, retained_dir, dir_locks, params.dir_mask,
                        lsh_planes, cursors, stats, sref)) {
        stat_inc(stats, ST_OBSERVED_PACKETS_INGESTED);
        frontiers[f_idx].head_ref = sref;
        if (near_slot != S3_INVALID_SLOT) {
            insert_node_hist_dev(nodes, node_locks, params.num_nodes, near_slot, sref,
                                 srec.provenance, srec.salience, pkt.obs_time,
                                 hot_acts, hot_locks, params.hot_act_cap,
                                 protected_rare, prot_locks, retained_dir, dir_locks, params.dir_mask);
        }
    }
}

// ============================================================================
// KERNEL 4: One-Shot Delayed Grounding Kernel (OrganPacketV3S direction == 1)
// ============================================================================
kernel void v3s_grounding_kernel(
    constant BatchOpParamsS3&     params         [[buffer(0)]],
    device const OrganPacketV3S*  pkts           [[buffer(1)]],
    device NodeV3S*               nodes          [[buffer(2)]],
    device FrontierV3S*           frontiers      [[buffer(3)]],
    device ActRecordV3S*          hot_acts       [[buffer(4)]],
    device ColdSummaryV3S*        cold_summaries [[buffer(5)]],
    device PendingPredV3S*        pending_preds  [[buffer(6)]],
    device ActRecordV3S*          protected_rare [[buffer(7)]],
    device const RegionParamsS3*  regions        [[buffer(8)]],
    device const MicroProgramV3S* progs          [[buffer(9)]],
    device uint*                  sem_buckets    [[buffer(10)]],
    device uint*                  cold_buckets   [[buffer(11)]],
    device const float*           lsh_planes     [[buffer(12)]],
    device DeviceCursorsS3*       cursors        [[buffer(13)]],
    device StatCounter64Dev*      stats          [[buffer(14)]],
    device atomic_uint*               frontier_claim  [[buffer(15)]],
    device uint*                      pkt_accepted    [[buffer(16)]],
    device atomic_uint*               node_locks      [[buffer(17)]],
    device RetainedDirEntry*          retained_dir    [[buffer(18)]],
    device const PendingSourceAnchor* pending_anchors [[buffer(19)]],
    device atomic_uint*               dir_locks       [[buffer(20)]],
    device atomic_uint*               hot_locks       [[buffer(21)]],
    device atomic_uint*               cold_locks      [[buffer(22)]],
    device atomic_uint*               prot_locks      [[buffer(23)]],
    uint                              tid             [[thread_position_in_grid]])
{
    // Execute sequentially per batch element in thread 0 to preserve exact one-shot
    // duplicate-rejection ordering when a batch contains valid + duplicate packets!
    if (tid != 0u) return;

    for (uint pi = 0u; pi < params.count; ++pi) {
        pkt_accepted[pi] = 0u;
        OrganPacketV3S pkt = pkts[pi];
        if (pkt.direction != 1u) continue;

        bool bad_organ = (pkt.needs_learned_bridge != 0u) ||
                         (pkt.organ_space_key.space_id != 0u && !geom_key_eq_dev(pkt.organ_space_key, params.geom_key));
        bool bad_finite = !dev_vec_finite(pkt.z_vec) || !dev_vec_finite(pkt.vel_obs);
        bool bad_profile = (pkt.prompt_profile_hash != 0u && params.prompt_profile_hash != 0u &&
                            pkt.prompt_profile_hash != params.prompt_profile_hash);
        uint req_h = (pkt.target_horizon == 0u) ? 1u : pkt.target_horizon;
        bool bad_horizon = (req_h != 1u && req_h != 2u);
        bool no_id = (pkt.target_pred_key == KEY_NONE && pkt.corr_id == 0UL);
        if (!geom_key_eq_dev(pkt.geom_key, params.geom_key) || no_id || bad_organ || bad_finite || bad_profile || bad_horizon) {
            stat_inc(stats, ST_EVID_REJECTED_WRONG);
            continue;
        }

        uint match_idx = S3_INVALID_SLOT;
        if (pkt.target_pred_key != KEY_NONE) {
            // Exact prediction-key lookup
            for (uint i = 0u; i < S3_MAX_PENDING; ++i) {
                uint lc = atomic_load_explicit((device atomic_uint*)&pending_preds[i].lifecycle, memory_order_relaxed);
                if (lc >= PEND_COMMITTED && pending_preds[i].pred_key == pkt.target_pred_key) {
                    match_idx = i;
                    break;
                }
            }
        } else {
            // Legacy corr_id lookup: reject if ambiguous (>1 committed/claimed entries share corr_id)!
            uint committed_matches = 0u;
            uint first_committed   = S3_INVALID_SLOT;
            uint fallback_terminal = S3_INVALID_SLOT;
            for (uint i = 0u; i < S3_MAX_PENDING; ++i) {
                uint lc = atomic_load_explicit((device atomic_uint*)&pending_preds[i].lifecycle, memory_order_relaxed);
                if (lc < PEND_COMMITTED) continue;
                if (pending_preds[i].corr_id != pkt.corr_id) continue;
                if (lc == PEND_COMMITTED || lc == PEND_CLAIMED) {
                    ++committed_matches;
                    if (first_committed == S3_INVALID_SLOT) first_committed = i;
                } else if (fallback_terminal == S3_INVALID_SLOT) {
                    fallback_terminal = i;
                }
            }
            if (committed_matches > 1u) {
                stat_inc(stats, ST_EVID_REJECTED_WRONG);
                continue;
            }
            match_idx = (committed_matches == 1u) ? first_committed : fallback_terminal;
        }
        if (match_idx == S3_INVALID_SLOT) {
            stat_inc(stats, ST_EVID_REJECTED_WRONG);
            continue;
        }

        // Enforce horizon & prompt_profile_hash against matched prediction
        if (req_h > pending_preds[match_idx].horizon_steps ||
            (pkt.prompt_profile_hash != 0u && pending_preds[match_idx].prompt_profile_hash != 0u &&
             pkt.prompt_profile_hash != pending_preds[match_idx].prompt_profile_hash)) {
            stat_inc(stats, ST_EVID_REJECTED_WRONG);
            continue;
        }

        uint lc = atomic_load_explicit((device atomic_uint*)&pending_preds[match_idx].lifecycle, memory_order_relaxed);
        if (lc == PEND_GROUNDED || lc == PEND_CLAIMED) {
            stat_inc(stats, ST_EVID_REJECTED_DUP);
            continue;
        }
        if (lc == PEND_EXPIRED) {
            stat_inc(stats, ST_EVID_REJECTED_EXPIRED);
            continue;
        }
        if (lc != PEND_COMMITTED) {
            stat_inc(stats, ST_EVID_REJECTED_WRONG);
            continue;
        }

        long dt_obs = long(pkt.obs_time) - long(pending_preds[match_idx].expected_time);
        long abs_dt = (dt_obs < 0L) ? -dt_obs : dt_obs;
        if (abs_dt > long(pending_preds[match_idx].accept_window)) {
            uint exp_c = PEND_COMMITTED;
            if (cas_u32_dev((device atomic_uint*)&pending_preds[match_idx].lifecycle, exp_c, PEND_EXPIRED)) {
                pending_preds[match_idx].expired = 1u;
            }
            stat_inc(stats, ST_EVID_REJECTED_EXPIRED);
            continue;
        }

        // Atomic one-shot claim: PEND_COMMITTED -> PEND_CLAIMED (mutually exclusive with PEND_EXPIRED)
        uint exp_claim = PEND_COMMITTED;
        if (!cas_u32_dev((device atomic_uint*)&pending_preds[match_idx].lifecycle, exp_claim, PEND_CLAIMED)) {
            if (exp_claim == PEND_EXPIRED) stat_inc(stats, ST_EVID_REJECTED_EXPIRED);
            else stat_inc(stats, ST_EVID_REJECTED_DUP);
            continue;
        }

        // Write immutable z_observed (one-shot!) and score against exact requested horizon (h1 or h2)
        float z_obs[32];
        for (uint d = 0u; d < S3_DIM; ++d) z_obs[d] = pkt.z_vec[d];
        dev_vec_normalize(z_obs);
        float err2 = 0.0f;
        for (uint d = 0u; d < S3_DIM; ++d) {
            pending_preds[match_idx].z_observed[d] = z_obs[d];
            float z_pred_d = (req_h == 2u) ? pending_preds[match_idx].z_hat_h2[d] : pending_preds[match_idx].z_hat_h1[d];
            float df = z_pred_d - z_obs[d];
            err2 += df * df;
        }
        float err_l2 = sqrt(err2);
        pending_preds[match_idx].pred_err_l2 = err_l2;
        pending_preds[match_idx].grounded    = 1u;
        dev_mem_fence();
        atomic_store_explicit((device atomic_uint*)&pending_preds[match_idx].lifecycle, PEND_GROUNDED, memory_order_relaxed);
        pkt_accepted[pi] = 1u;

        ulong evid_key = alloc_key_dev(cursors, &cursors->next_evid_seq);
        stat_inc(stats, ST_OUTCOMES_GROUNDED);

        // Publish immutable grounded activation
        ActRecordV3S grec;
        grec.act_key       = KEY_NONE;
        grec.parent_a      = pending_preds[match_idx].source_act_key;
        grec.parent_b      = KEY_NONE;
        grec.traj_key      = pending_preds[match_idx].traj_key;
        grec.orig_node_key = pending_preds[match_idx].resolved_node_key;
        grec.orig_geom_key = pending_preds[match_idx].geom_key;
        grec.pred_key      = pending_preds[match_idx].pred_key;
        grec.evid_key      = evid_key;
        grec.local_time    = pkt.obs_time;
        grec.gen           = 0u;
        grec.pub_state     = 0u;
        grec.provenance    = PROV_OBSERVED | PROV_GROUNDED | ((pkt.is_rare_exception != 0u) ? PROV_PINNED_RARE : 0u);
        grec.sem_bucket    = 0u;
        grec.salience      = clamp(0.55f + 0.40f * err_l2, 0.50f, 1.0f);
        grec.energy_snap   = 1.0f;
        for (uint d = 0u; d < S3_DIM; ++d) {
            grec.z_visit[d]   = z_obs[d];
            grec.vel_in[d]    = 0.0f;
            grec.vel_out[d]   = pkt.vel_obs[d];
            grec.ctx_carry[d] = z_obs[d];
        }
        for (uint m = 0u; m < S3_D_MOD; ++m) grec.m_snap[m] = 0.0f;
        grec._pad[0] = 0u; grec._pad[1] = 0u;

        HotRef gref;
        bool gpub = publish_act_dev(grec, hot_acts, hot_locks, params.hot_act_cap,
                                    protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                    cold_buckets, pending_preds, retained_dir, dir_locks, params.dir_mask,
                                    lsh_planes, cursors, stats, gref);

        // Evidence-bound plasticity (strictly honors FreezeMask!)
        uint nslot = find_node_by_key_dev(nodes, params.num_nodes, pending_preds[match_idx].resolved_node_key);
        uint r_id  = (nslot != S3_INVALID_SLOT) ? (nodes[nslot].region_id % S3_NUM_REGIONS) : 0u;
        RegionParamsS3 reg = regions[r_id];
        MicroProgramV3S prog = progs[reg.default_prog_id % S3_MAX_PROGS];
        float eff_lr = reg.plasticity_lr * reg.mod_vec[3] * prog.lr_mult;

        if (nslot != S3_INVALID_SLOT) {
            if (gpub) {
                insert_node_hist_dev(nodes, node_locks, params.num_nodes, nslot, gref,
                                     grec.provenance, grec.salience, pkt.obs_time,
                                     hot_acts, hot_locks, params.hot_act_cap,
                                     protected_rare, prot_locks, retained_dir, dir_locks, params.dir_mask);
            }
            if (eff_lr > 0.0f && (reg.freeze_mask & FREEZE_GEOM) == 0u) {
                float zn[32];
                for (uint d = 0u; d < S3_DIM; ++d) {
                    zn[d] = nodes[nslot].z_proto[d] + eff_lr * (z_obs[d] - nodes[nslot].z_proto[d]);
                }
                dev_vec_normalize(zn);
                for (uint d = 0u; d < S3_DIM; ++d) nodes[nslot].z_proto[d] = zn[d];
                index_node_sem_dev(nodes, params.num_nodes, sem_buckets, lsh_planes, nslot);
            }
            if (eff_lr > 0.0f && (reg.freeze_mask & FREEZE_EDGES) == 0u) {
                if (nodes[nslot].edges[0].dst_key == KEY_NONE) {
                    nodes[nslot].edges[0].dst_key = nodes[nslot].node_key;
                }
                for (uint d = 0u; d < S3_DIM; ++d) {
                    float target_dz = z_obs[d] - nodes[nslot].z_proto[d];
                    nodes[nslot].edges[0].delta_z[d] += eff_lr * (target_dz - nodes[nslot].edges[0].delta_z[d]);
                }
                nodes[nslot].edges[0].grounded_updates += 1u;
                nodes[nslot].edges[0].weight = clamp(nodes[nslot].edges[0].weight + 0.05f, 0.05f, 2.0f);
            }
        }

        // Update originating frontier & spawn read-only FRONTIER_RETRO on contradiction
        uint f_prog_id = reg.default_prog_id;
        for (uint fi = 0u; fi < params.num_frontiers; ++fi) {
            if (frontiers[fi].traj_key == pending_preds[match_idx].traj_key) {
                frontiers[fi].last_err = err_l2;
                f_prog_id = frontiers[fi].prog_id;
                break;
            }
        }
        MicroProgramV3S fprog = progs[f_prog_id % S3_MAX_PROGS];
        if (err_l2 > fprog.retro_thresh) {
            ActRecordV3S anc;
            uint st = resolve_act_key_dev(pending_preds[match_idx].source_act_key,
                                          hot_acts, hot_locks, params.hot_act_cap,
                                          protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                          retained_dir, dir_locks, params.dir_mask, pending_anchors, stats, true, anc);
            if (st == RESOLVE_EXACT || st == RESOLVE_SUMMARY) {
                float retro_vel[32];
                for (uint d = 0u; d < S3_DIM; ++d) retro_vel[d] = z_obs[d] - anc.z_visit[d];
                uint anc_nslot = find_node_by_key_dev(nodes, params.num_nodes, anc.orig_node_key);
                HotRef anc_ref;
                anc_ref.slot = S3_INVALID_SLOT;
                anc_ref.gen  = 0u;
                anc_ref.expected_key = anc.act_key;
                for (uint i = 0u; i < params.hot_act_cap; ++i) {
                    if (hot_acts[i].act_key == anc.act_key) {
                        anc_ref.slot = i;
                        anc_ref.gen  = hot_acts[i].gen;
                        break;
                    }
                }
                uint rf = spawn_frontier_dev(FRONTIER_RETRO, anc_nslot, anc.z_visit, retro_vel,
                                             anc.ctx_carry, pkt.obs_time + 1UL, anc_ref, 1.25f,
                                             anc.orig_geom_key, nodes, params.num_nodes, regions,
                                             frontiers, frontier_claim, params.num_frontiers, cursors);
                if (rf != S3_INVALID_SLOT) {
                    stat_inc(stats, ST_RETRO_BRANCHES_CREATED);
                }
            } else {
                stat_inc(stats, ST_RETRO_EXPIRED_MISSES);
            }
        }
    }
}

// ============================================================================
// KERNEL 5: Control Delta & Design D MicroProgram Verification Kernel
// ============================================================================
kernel void v3s_control_kernel(
    constant BatchOpParamsS3&      params   [[buffer(0)]],
    device const ControlDeltaV3S*  deltas   [[buffer(1)]],
    device RegionParamsS3*         regions  [[buffer(2)]],
    device MicroProgramV3S*        progs    [[buffer(3)]],
    device const NodeV3S*          nodes    [[buffer(4)]],
    device FrontierV3S*            frontiers[[buffer(5)]],
    device DeviceCursorsS3*        cursors  [[buffer(6)]],
    device StatCounter64Dev*       stats    [[buffer(7)]],
    device uint*                   ok_out   [[buffer(8)]],
    uint                           tid      [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    for (uint di = 0u; di < params.count; ++di) {
        ok_out[di] = 0u;
        ControlDeltaV3S d = deltas[di];
        uint r_lo = (d.target_region == 0xFFFFFFFFu) ? 0u : d.target_region;
        uint r_hi = (d.target_region == 0xFFFFFFFFu) ? S3_NUM_REGIONS : min(d.target_region + 1u, S3_NUM_REGIONS);

        if (d.op == SCTRL_SET_MODULATION) {
            for (uint r = r_lo; r < r_hi; ++r) {
                for (uint m = 0u; m < S3_D_MOD; ++m) {
                    if (isfinite(d.values[m])) regions[r].mod_vec[m] = clamp(d.values[m], 0.0f, 8.0f);
                }
            }
            ok_out[di] = 1u;
        } else if (d.op == SCTRL_SET_FREEZE) {
            for (uint r = r_lo; r < r_hi; ++r) regions[r].freeze_mask = d.mask_or_flag;
            ok_out[di] = 1u;
        } else if (d.op == SCTRL_SWAP_PROGRAM) {
            if (d.target_region < S3_NUM_REGIONS && (regions[d.target_region].freeze_mask & FREEZE_LAWS) != 0u) {
                stat_inc(stats, ST_INVALID_PROG_REJECTED);
                continue;
            }
            if (!verify_microprogram_dev(d.custom_prog)) {
                stat_inc(stats, ST_INVALID_PROG_REJECTED);
                continue;
            }
            progs[d.custom_prog.prog_id] = d.custom_prog;
            uint cur_lv = atomic_load_explicit(&cursors->law_version, memory_order_relaxed);
            if (d.custom_prog.law_version > cur_lv) {
                atomic_store_explicit(&cursors->law_version, d.custom_prog.law_version, memory_order_relaxed);
            }
            for (uint r = r_lo; r < r_hi; ++r) {
                if ((regions[r].freeze_mask & FREEZE_LAWS) == 0u) {
                    regions[r].default_prog_id = d.custom_prog.prog_id;
                    regions[r].law_version     = d.custom_prog.law_version;
                }
            }
            for (uint fi = 0u; fi < params.num_frontiers; ++fi) {
                if (frontiers[fi].status == FRONTIER_EMPTY) continue;
                uint fr = (frontiers[fi].cur_node_slot < params.num_nodes)
                    ? (nodes[frontiers[fi].cur_node_slot].region_id % S3_NUM_REGIONS) : 0u;
                if (d.target_region == 0xFFFFFFFFu || fr == d.target_region) {
                    frontiers[fi].prog_id = d.custom_prog.prog_id;
                }
            }
            ok_out[di] = 1u;
        } else if (d.op == SCTRL_SET_REGION_LAW) {
            if (d.target_prog >= S3_MAX_PROGS) {
                stat_inc(stats, ST_INVALID_PROG_REJECTED);
                continue;
            }
            MicroProgramV3S p = progs[d.target_prog];
            if (!verify_microprogram_dev(p)) {
                stat_inc(stats, ST_INVALID_PROG_REJECTED);
                continue;
            }
            for (uint r = r_lo; r < r_hi; ++r) {
                if ((regions[r].freeze_mask & FREEZE_LAWS) == 0u) {
                    regions[r].default_prog_id = d.target_prog;
                }
            }
            ok_out[di] = 1u;
        } else if (d.op == SCTRL_SET_TIMING) {
            for (uint r = r_lo; r < r_hi; ++r) {
                if (d.values[0] > 0.0f && isfinite(d.values[0])) regions[r].cadence_dt  = d.values[0];
                if (d.values[1] > 0.0f && isfinite(d.values[1])) regions[r].tau_sens    = d.values[1];
                if (d.values[2] > 0.0f && isfinite(d.values[2])) regions[r].omega_phase = d.values[2];
            }
            for (uint fi = 0u; fi < params.num_frontiers; ++fi) {
                if (frontiers[fi].status == FRONTIER_EMPTY) continue;
                uint fr = (frontiers[fi].cur_node_slot < params.num_nodes)
                    ? (nodes[frontiers[fi].cur_node_slot].region_id % S3_NUM_REGIONS) : 0u;
                if (d.target_region == 0xFFFFFFFFu || fr == d.target_region) {
                    if (d.values[0] > 0.0f && isfinite(d.values[0])) frontiers[fi].cadence_dt  = d.values[0];
                    if (d.values[1] > 0.0f && isfinite(d.values[1])) frontiers[fi].tau_sens    = d.values[1];
                    if (d.values[2] > 0.0f && isfinite(d.values[2])) frontiers[fi].omega_phase = d.values[2];
                }
            }
            ok_out[di] = 1u;
        }
    }
}

// ============================================================================
// KERNEL 6: Prune & Remap Kernel (Preserves Immutable ActRecord::orig_node_key)
// ============================================================================
kernel void v3s_prune_remap_kernel(
    constant BatchOpParamsS3&    params      [[buffer(0)]],
    device NodeV3S*              nodes       [[buffer(1)]],
    device const RegionParamsS3* regions     [[buffer(2)]],
    device uint*                 sem_buckets [[buffer(3)]],
    device NodeRemapRecord*      remaps      [[buffer(4)]],
    device DeviceCursorsS3*      cursors     [[buffer(5)]],
    device StatCounter64Dev*     stats       [[buffer(6)]],
    device uint*                 ok_out      [[buffer(7)]],
    uint                         tid         [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    ok_out[0] = 0u;
    uint slot = params.arg_a;
    uint target_slot = params.arg_b;
    if (slot >= params.num_nodes || target_slot >= params.num_nodes || slot == target_slot) return;
    if (nodes[slot].maturity == NODE_EMPTY || nodes[slot].maturity == NODE_PRUNED) return;
    if ((regions[nodes[slot].region_id % S3_NUM_REGIONS].freeze_mask & FREEZE_PRUNE) != 0u) return;
    if (nodes[target_slot].maturity == NODE_EMPTY || nodes[target_slot].maturity == NODE_PRUNED) return;

    ulong old_k = nodes[slot].node_key;
    ulong new_k = nodes[target_slot].node_key;
    nodes[slot].remap_target_key = new_k;
    nodes[slot].maturity = NODE_PRUNED;
    remove_node_sem_dev(sem_buckets, slot);

    uint ridx = atomic_fetch_add_explicit(&cursors->remap_count, 1u, memory_order_relaxed);
    if (ridx < S3_MAX_REMAPS) {
        remaps[ridx].old_key    = old_k;
        remaps[ridx].new_key    = new_k;
        remaps[ridx].remap_time = params.now_time;
    }
    stat_inc(stats, ST_NODES_PRUNED);
    ok_out[0] = 1u;
}

// ============================================================================
// KERNEL 7: On-GPU HotRef Resolution Probe (For G02/G03 Zero-Aliasing Checks)
// ============================================================================
kernel void v3s_resolve_probe_kernel(
    constant BatchOpParamsS3&         params          [[buffer(0)]],
    device const HotRef*              probes          [[buffer(1)]],
    device const ActRecordV3S*        hot_acts        [[buffer(2)]],
    device const ActRecordV3S*        protected_rare  [[buffer(3)]],
    device const ColdSummaryV3S*      cold_summaries  [[buffer(4)]],
    device StatCounter64Dev*          stats           [[buffer(5)]],
    device ResolveProbeOutS3*         out_res         [[buffer(6)]],
    device const RetainedDirEntry*    retained_dir    [[buffer(7)]],
    device const PendingSourceAnchor* pending_anchors [[buffer(8)]],
    device atomic_uint*               dir_locks       [[buffer(9)]],
    device atomic_uint*               hot_locks       [[buffer(10)]],
    device atomic_uint*               cold_locks      [[buffer(11)]],
    device atomic_uint*               prot_locks      [[buffer(12)]],
    uint                              tid             [[thread_position_in_grid]])
{
    if (tid >= params.count) return;
    ActRecordV3S rec;
    uint st = resolve_hot_ref_dev(probes[tid], hot_acts, hot_locks, params.hot_act_cap,
                                  protected_rare, prot_locks, cold_summaries, cold_locks, params.cold_cap,
                                  retained_dir, dir_locks, params.dir_mask, pending_anchors, stats, true, rec);
    out_res[tid].status = st;
    out_res[tid]._pad   = 0u;
    if (st == RESOLVE_EXACT || st == RESOLVE_SUMMARY) {
        out_res[tid].resolved_key      = rec.act_key;
        out_res[tid].resolved_node_key = rec.orig_node_key;
        out_res[tid].provenance        = rec.provenance;
        out_res[tid].salience          = rec.salience;
    } else {
        out_res[tid].resolved_key      = KEY_NONE;
        out_res[tid].resolved_node_key = KEY_NONE;
        out_res[tid].provenance        = 0u;
        out_res[tid].salience          = 0.0f;
    }
}
)MSL";

// ============================================================================
// Metal Context (Compiled Once, Shared Across Tests & Smoke)
// ============================================================================
struct MetalV3SContext {
    id<MTLDevice>               device        = nil;
    id<MTLCommandQueue>         queue         = nil;
    id<MTLComputePipelineState> pso_snapshot  = nil;
    id<MTLComputePipelineState> pso_tile_step = nil;
    id<MTLComputePipelineState> pso_expire    = nil;
    id<MTLComputePipelineState> pso_sensory   = nil;
    id<MTLComputePipelineState> pso_grounding = nil;
    id<MTLComputePipelineState> pso_control   = nil;
    id<MTLComputePipelineState> pso_prune     = nil;
    id<MTLComputePipelineState> pso_probe     = nil;
    std::string                 device_name;
    bool                        ready         = false;

    bool init() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "ERROR: No Metal device available.\n");
            return false;
        }
        device_name = std::string([[device name] UTF8String]);
        queue = [device newCommandQueue];
        if (!queue) return false;

        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_2;
        NSString* src = [NSString stringWithUTF8String:kMetalV3SShaderSource];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "ERROR: MSL 3.0 compile failed:\n%s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        auto make_pso = [&](const char* fn_name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
            if (!fn) {
                std::fprintf(stderr, "ERROR: Missing kernel %s\n", fn_name);
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!p) {
                std::fprintf(stderr, "ERROR: Pipeline %s failed: %s\n", fn_name,
                             perr ? [[perr localizedDescription] UTF8String] : "unknown");
            }
            return p;
        };

        pso_snapshot  = make_pso("v3s_snapshot_heads_kernel");
        pso_tile_step = make_pso("v3s_tile_step_kernel");
        pso_expire    = make_pso("v3s_expire_pending_kernel");
        pso_sensory   = make_pso("v3s_sensory_kernel");
        pso_grounding = make_pso("v3s_grounding_kernel");
        pso_control   = make_pso("v3s_control_kernel");
        pso_prune     = make_pso("v3s_prune_remap_kernel");
        pso_probe     = make_pso("v3s_resolve_probe_kernel");

        ready = (pso_snapshot && pso_tile_step && pso_expire && pso_sensory && pso_grounding &&
                 pso_control && pso_prune && pso_probe);
        return ready;
    }
};

// ============================================================================
// ContinuumV3SMetalEngine — Resident GPU-First B+D Engine
// ============================================================================
class ContinuumV3SMetalEngine {
public:
    MetalV3SContext* ctx = nullptr;

    uint32_t num_nodes     = 0u;
    uint32_t num_tiles     = 0u;
    uint32_t num_frontiers = 0u;
    uint32_t hot_act_cap   = 0u;
    uint32_t cold_cap      = 0u;
    uint32_t dir_cap       = 0u;
    uint64_t world_cursor  = 0ULL;
    uint32_t wave_counter  = 0u;
    bool     has_fine_geom = false;

    GeometrySpaceMeta    geom_meta{};
    CausalAblationConfig ablation{};
    std::vector<SourceAnchorV3S> host_anchors;

    // Metal GPU buffers (StorageModeShared on Apple Silicon unified memory)
    id<MTLBuffer> b_nodes          = nil;
    id<MTLBuffer> b_node_z_fine    = nil;
    id<MTLBuffer> b_frontiers      = nil;
    id<MTLBuffer> b_head_snaps     = nil;
    id<MTLBuffer> b_hot_acts       = nil;
    id<MTLBuffer> b_cold_summaries = nil;
    id<MTLBuffer> b_pending_preds  = nil;
    id<MTLBuffer> b_pending_anchors= nil;
    id<MTLBuffer> b_protected_rare = nil;
    id<MTLBuffer> b_retained_dir   = nil;
    id<MTLBuffer> b_dir_locks      = nil;
    id<MTLBuffer> b_hot_locks      = nil;
    id<MTLBuffer> b_cold_locks     = nil;
    id<MTLBuffer> b_prot_locks     = nil;
    id<MTLBuffer> b_remaps         = nil;
    id<MTLBuffer> b_regions        = nil;
    id<MTLBuffer> b_progs          = nil;
    id<MTLBuffer> b_sem_buckets    = nil;
    id<MTLBuffer> b_cold_buckets   = nil;
    id<MTLBuffer> b_lsh_planes     = nil;
    id<MTLBuffer> b_cursors        = nil;
    id<MTLBuffer> b_stats          = nil;
    id<MTLBuffer> b_node_claim     = nil;
    id<MTLBuffer> b_node_locks     = nil;
    id<MTLBuffer> b_frontier_claim = nil;
    id<MTLBuffer> b_pending_claim  = nil;
    id<MTLBuffer> b_step_pred_out  = nil;
    id<MTLBuffer> b_organ_pkts     = nil;
    id<MTLBuffer> b_ctrl_deltas    = nil;
    id<MTLBuffer> b_op_ok          = nil;
    id<MTLBuffer> b_probe_in       = nil;
    id<MTLBuffer> b_probe_out      = nil;

    // Direct typed views into shared Metal buffers
    NodeV3S*           d_nodes()          const { return (NodeV3S*)[b_nodes contents]; }
    _Float16*          d_node_z_fine()    const { return (_Float16*)[b_node_z_fine contents]; }
    FrontierV3S*       d_frontiers()      const { return (FrontierV3S*)[b_frontiers contents]; }
    HeadSnapshotV3S*   d_head_snaps()     const { return (HeadSnapshotV3S*)[b_head_snaps contents]; }
    ActRecordV3S*      d_hot_acts()       const { return (ActRecordV3S*)[b_hot_acts contents]; }
    ColdSummaryV3S*    d_cold_summaries() const { return (ColdSummaryV3S*)[b_cold_summaries contents]; }
    PendingPredV3S*      d_pending_preds()   const { return (PendingPredV3S*)[b_pending_preds contents]; }
    PendingSourceAnchor* d_pending_anchors() const { return (PendingSourceAnchor*)[b_pending_anchors contents]; }
    ActRecordV3S*        d_protected_rare()  const { return (ActRecordV3S*)[b_protected_rare contents]; }
    RetainedDirEntry*  d_retained_dir()   const { return (RetainedDirEntry*)[b_retained_dir contents]; }
    NodeRemapRecord*   d_remaps()         const { return (NodeRemapRecord*)[b_remaps contents]; }
    RegionParamsS3*    d_regions()        const { return (RegionParamsS3*)[b_regions contents]; }
    MicroProgramV3S*   d_progs()          const { return (MicroProgramV3S*)[b_progs contents]; }
    uint32_t*          d_sem_buckets()    const { return (uint32_t*)[b_sem_buckets contents]; }
    uint32_t*          d_cold_buckets()   const { return (uint32_t*)[b_cold_buckets contents]; }
    float*             d_lsh_planes()     const { return (float*)[b_lsh_planes contents]; }
    DeviceCursorsS3*   d_cursors()        const { return (DeviceCursorsS3*)[b_cursors contents]; }
    StatCounter64Dev*  d_stats()          const { return (StatCounter64Dev*)[b_stats contents]; }
    PendingPredV3S*    d_step_pred_out()  const { return (PendingPredV3S*)[b_step_pred_out contents]; }

    static uint64_t read_stat64(const StatCounter64Dev* s, uint32_t idx) {
        return uint64_t(s[idx].lo) | (uint64_t(s[idx].hi) << 32);
    }

    uint64_t read_dir_overflow()            const { return read_stat64(d_stats(), ST_DIR_OVERFLOW); }
    uint64_t read_evac_deferred()           const { return read_stat64(d_stats(), ST_EVAC_DEFERRED); }
    uint64_t read_endogenous_imagined_acts()const { return read_stat64(d_stats(), ST_ENDOGENOUS_IMAGINED_ACTS); }
    uint64_t read_observed_packets_ingested()const{ return read_stat64(d_stats(), ST_OBSERVED_PACKETS_INGESTED); }

    SemanticStatsV3S read_stats() const {
        SemanticStatsV3S out{};
        const StatCounter64Dev* s = d_stats();
        out.useful_transitions       = read_stat64(s, ST_USEFUL_TRANSITIONS);
        out.published_activations    = read_stat64(s, ST_PUBLISHED_ACTIVATIONS);
        out.retained_exact_hits      = read_stat64(s, ST_RETAINED_EXACT_HITS);
        out.cold_summary_hits        = read_stat64(s, ST_COLD_SUMMARY_HITS);
        out.expired_ref_resolutions  = read_stat64(s, ST_EXPIRED_REF_RESOLUTIONS);
        out.unpublished_guards       = read_stat64(s, ST_UNPUBLISHED_GUARDS);
        out.own_hist_factors_used    = read_stat64(s, ST_OWN_HIST_FACTORS);
        out.same_node_factors_used   = read_stat64(s, ST_SAME_NODE_FACTORS);
        out.nearby_node_factors_used = read_stat64(s, ST_NEARBY_NODE_FACTORS);
        out.cross_tile_nearby_hits   = read_stat64(s, ST_CROSS_TILE_NEARBY_HITS);
        out.other_traj_factors_used  = read_stat64(s, ST_OTHER_TRAJ_FACTORS);
        out.cold_summaries_written   = read_stat64(s, ST_COLD_SUMMARIES_WRITTEN);
        out.protected_rare_saved     = read_stat64(s, ST_PROTECTED_RARE_SAVED);
        out.predictions_committed    = read_stat64(s, ST_PREDICTIONS_COMMITTED);
        out.unmatched_predictions    = read_stat64(s, ST_UNMATCHED_PREDICTIONS);
        out.outcomes_grounded        = read_stat64(s, ST_OUTCOMES_GROUNDED);
        out.evid_rejected_wrong      = read_stat64(s, ST_EVID_REJECTED_WRONG);
        out.evid_rejected_dup        = read_stat64(s, ST_EVID_REJECTED_DUP);
        out.evid_rejected_expired    = read_stat64(s, ST_EVID_REJECTED_EXPIRED);
        out.weak_branches_spawned    = read_stat64(s, ST_WEAK_BRANCHES_SPAWNED);
        out.weak_branches_promoted   = read_stat64(s, ST_WEAK_BRANCHES_PROMOTED);
        out.weak_branches_expired    = read_stat64(s, ST_WEAK_BRANCHES_EXPIRED);
        out.convergences_created     = read_stat64(s, ST_CONVERGENCES_CREATED);
        out.retro_branches_created   = read_stat64(s, ST_RETRO_BRANCHES_CREATED);
        out.retro_expired_misses     = read_stat64(s, ST_RETRO_EXPIRED_MISSES);
        out.nodes_sprouted_tentative = read_stat64(s, ST_NODES_SPROUTED_TENTATIVE);
        out.nodes_matured            = read_stat64(s, ST_NODES_MATURED);
        out.nodes_pruned             = read_stat64(s, ST_NODES_PRUNED);
        out.cross_tile_msgs          = read_stat64(s, ST_CROSS_TILE_MSGS);
        out.silence_transitions      = read_stat64(s, ST_SILENCE_TRANSITIONS);
        out.custom_prog_execs        = read_stat64(s, ST_CUSTOM_PROG_EXECS);
        out.invalid_prog_rejected    = read_stat64(s, ST_INVALID_PROG_REJECTED);
        out.law_version              = d_cursors()->law_version;
        out.finite_ok                = d_cursors()->finite_ok;
        return out;
    }

    void write_stats(const SemanticStatsV3S& st) {
        StatCounter64Dev* s = d_stats();
        auto set64 = [&](uint32_t idx, uint64_t v) {
            s[idx].lo = uint32_t(v & 0xFFFFFFFFULL);
            s[idx].hi = uint32_t(v >> 32);
        };
        set64(ST_USEFUL_TRANSITIONS,       st.useful_transitions);
        set64(ST_PUBLISHED_ACTIVATIONS,    st.published_activations);
        set64(ST_RETAINED_EXACT_HITS,      st.retained_exact_hits);
        set64(ST_COLD_SUMMARY_HITS,        st.cold_summary_hits);
        set64(ST_EXPIRED_REF_RESOLUTIONS,  st.expired_ref_resolutions);
        set64(ST_UNPUBLISHED_GUARDS,       st.unpublished_guards);
        set64(ST_OWN_HIST_FACTORS,         st.own_hist_factors_used);
        set64(ST_SAME_NODE_FACTORS,        st.same_node_factors_used);
        set64(ST_NEARBY_NODE_FACTORS,      st.nearby_node_factors_used);
        set64(ST_CROSS_TILE_NEARBY_HITS,   st.cross_tile_nearby_hits);
        set64(ST_OTHER_TRAJ_FACTORS,       st.other_traj_factors_used);
        set64(ST_COLD_SUMMARIES_WRITTEN,   st.cold_summaries_written);
        set64(ST_PROTECTED_RARE_SAVED,     st.protected_rare_saved);
        set64(ST_PREDICTIONS_COMMITTED,    st.predictions_committed);
        set64(ST_UNMATCHED_PREDICTIONS,    st.unmatched_predictions);
        set64(ST_OUTCOMES_GROUNDED,        st.outcomes_grounded);
        set64(ST_EVID_REJECTED_WRONG,      st.evid_rejected_wrong);
        set64(ST_EVID_REJECTED_DUP,        st.evid_rejected_dup);
        set64(ST_EVID_REJECTED_EXPIRED,    st.evid_rejected_expired);
        set64(ST_WEAK_BRANCHES_SPAWNED,    st.weak_branches_spawned);
        set64(ST_WEAK_BRANCHES_PROMOTED,   st.weak_branches_promoted);
        set64(ST_WEAK_BRANCHES_EXPIRED,    st.weak_branches_expired);
        set64(ST_CONVERGENCES_CREATED,     st.convergences_created);
        set64(ST_RETRO_BRANCHES_CREATED,   st.retro_branches_created);
        set64(ST_RETRO_EXPIRED_MISSES,     st.retro_expired_misses);
        set64(ST_NODES_SPROUTED_TENTATIVE, st.nodes_sprouted_tentative);
        set64(ST_NODES_MATURED,            st.nodes_matured);
        set64(ST_NODES_PRUNED,             st.nodes_pruned);
        set64(ST_CROSS_TILE_MSGS,          st.cross_tile_msgs);
        set64(ST_SILENCE_TRANSITIONS,      st.silence_transitions);
        set64(ST_CUSTOM_PROG_EXECS,        st.custom_prog_execs);
        set64(ST_INVALID_PROG_REJECTED,    st.invalid_prog_rejected);
        d_cursors()->law_version = st.law_version;
        d_cursors()->finite_ok   = st.finite_ok;
    }

    void allocate_buffers(uint32_t n_nodes, uint32_t n_frontiers, uint32_t h_cap, uint32_t c_cap) {
        num_nodes     = std::max(8u, n_nodes);
        num_tiles     = (num_nodes + S3_TILE_NODES - 1u) / S3_TILE_NODES;
        num_frontiers = std::max(4u, n_frontiers);
        hot_act_cap   = std::max(16u, h_cap);
        cold_cap      = std::max(16u, c_cap);
        dir_cap       = std::max(16384u, next_pow2_u32(2u * (hot_act_cap + cold_cap + S3_MAX_PROTECTED)));

        MTLResourceOptions opts = MTLResourceStorageModeShared;
        auto mk = [&](size_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> buf = [ctx->device newBufferWithLength:std::max<size_t>(bytes, 64) options:opts];
            std::memset([buf contents], 0, [buf length]);
            return buf;
        };

        b_nodes          = mk(size_t(num_nodes) * sizeof(NodeV3S));
        b_node_z_fine    = mk(size_t(num_nodes) * S3_FINE_DIM * sizeof(_Float16));
        b_frontiers      = mk(size_t(num_frontiers) * sizeof(FrontierV3S));
        b_head_snaps     = mk(size_t(num_frontiers) * sizeof(HeadSnapshotV3S));
        b_hot_acts       = mk(size_t(hot_act_cap) * sizeof(ActRecordV3S));
        b_cold_summaries = mk(size_t(cold_cap) * sizeof(ColdSummaryV3S));
        b_pending_preds  = mk(size_t(S3_MAX_PENDING) * sizeof(PendingPredV3S));
        b_pending_anchors= mk(size_t(S3_MAX_PENDING) * sizeof(PendingSourceAnchor));
        b_protected_rare = mk(size_t(S3_MAX_PROTECTED) * sizeof(ActRecordV3S));
        b_retained_dir   = mk(size_t(dir_cap) * sizeof(RetainedDirEntry));
        b_dir_locks      = mk(size_t(dir_cap) * sizeof(uint32_t));
        b_hot_locks      = mk(size_t(hot_act_cap) * sizeof(uint32_t));
        b_cold_locks     = mk(size_t(cold_cap) * sizeof(uint32_t));
        b_prot_locks     = mk(size_t(S3_MAX_PROTECTED) * sizeof(uint32_t));
        b_remaps         = mk(size_t(S3_MAX_REMAPS) * sizeof(NodeRemapRecord));
        b_regions        = mk(size_t(S3_NUM_REGIONS) * sizeof(RegionParamsS3));
        b_progs          = mk(size_t(S3_MAX_PROGS) * sizeof(MicroProgramV3S));
        b_sem_buckets    = mk(size_t(S3_SEM_BUCKETS) * S3_BUCKET_CAP * sizeof(uint32_t));
        b_cold_buckets   = mk(size_t(S3_SEM_BUCKETS) * S3_BUCKET_CAP * sizeof(uint32_t));
        b_lsh_planes     = mk(size_t(6u) * S3_DIM * sizeof(float));
        b_cursors        = mk(sizeof(DeviceCursorsS3));
        b_stats          = mk(size_t(ST_COUNT) * sizeof(StatCounter64Dev));
        b_node_claim     = mk(size_t(num_nodes) * sizeof(uint32_t));
        b_node_locks     = mk(size_t(num_nodes) * sizeof(uint32_t));
        b_frontier_claim = mk(size_t(num_frontiers) * sizeof(uint32_t));
        b_pending_claim  = mk(size_t(S3_MAX_PENDING) * sizeof(uint32_t));
        b_step_pred_out  = mk(size_t(num_frontiers) * sizeof(PendingPredV3S));
        b_organ_pkts     = mk(64u * sizeof(OrganPacketV3S));
        b_ctrl_deltas    = mk(32u * sizeof(ControlDeltaV3S));
        b_op_ok          = mk(64u * sizeof(uint32_t));
        b_probe_in       = mk(32u * sizeof(HotRef));
        b_probe_out      = mk(32u * sizeof(ResolveProbeOutS3));
    }

    uint32_t hash_act_key_host(uint64_t k) const {
        uint64_t x = k ^ (k >> 33);
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return uint32_t(x) & (dir_cap - 1u);
    }

    bool dir_upsert_host(uint64_t key, uint32_t slot, uint32_t gen, uint32_t tier) {
        if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE || dir_cap == 0u) return false;
        RetainedDirEntry* dir = d_retained_dir();
        uint32_t mask = dir_cap - 1u;
        uint32_t base = hash_act_key_host(key);
        uint32_t first_tomb = S3_INVALID_SLOT;
        for (uint32_t probe = 0u; probe < 64u; ++probe) {
            uint32_t idx = (base + probe) & mask;
            uint64_t cur_k = dir[idx].key;
            if (cur_k == key) {
                dir[idx].slot = slot;
                dir[idx].gen  = gen;
                dir[idx].tier = tier;
                return true;
            }
            if (cur_k == DIR_KEY_TOMBSTONE) {
                if (first_tomb == S3_INVALID_SLOT) first_tomb = idx;
                continue;
            }
            if (cur_k == KEY_NONE) {
                uint32_t dst = (first_tomb != S3_INVALID_SLOT) ? first_tomb : idx;
                dir[dst].key  = key;
                dir[dst].slot = slot;
                dir[dst].gen  = gen;
                dir[dst].tier = tier;
                return true;
            }
        }
        if (first_tomb != S3_INVALID_SLOT) {
            dir[first_tomb].key  = key;
            dir[first_tomb].slot = slot;
            dir[first_tomb].gen  = gen;
            dir[first_tomb].tier = tier;
            return true;
        }
        return false;
    }

    bool dir_lookup_host(uint64_t key, uint32_t& out_slot, uint32_t& out_gen, uint32_t& out_tier) const {
        if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE || dir_cap == 0u) return false;
        const RetainedDirEntry* dir = d_retained_dir();
        uint32_t mask = dir_cap - 1u;
        uint32_t base = hash_act_key_host(key);
        for (uint32_t probe = 0u; probe < 64u; ++probe) {
            uint32_t idx = (base + probe) & mask;
            uint64_t cur_k = dir[idx].key;
            if (cur_k == key) {
                out_slot = dir[idx].slot;
                out_gen  = dir[idx].gen;
                out_tier = dir[idx].tier;
                return true;
            }
            if (cur_k == KEY_NONE) return false;
        }
        return false;
    }

    bool rebuild_retained_dir_host() {
        uint32_t needed = std::max(16384u, next_pow2_u32(2u * (hot_act_cap + cold_cap + S3_MAX_PROTECTED)));
        if (dir_cap != needed || b_retained_dir == nil || b_dir_locks == nil) {
            dir_cap = needed;
            MTLResourceOptions opts = MTLResourceStorageModeShared;
            b_retained_dir = [ctx->device newBufferWithLength:size_t(dir_cap) * sizeof(RetainedDirEntry) options:opts];
            b_dir_locks    = [ctx->device newBufferWithLength:size_t(dir_cap) * sizeof(uint32_t) options:opts];
        }
        std::memset([b_retained_dir contents], 0, size_t(dir_cap) * sizeof(RetainedDirEntry));
        std::memset([b_dir_locks contents], 0, size_t(dir_cap) * sizeof(uint32_t));

        const ColdSummaryV3S* cs = d_cold_summaries();
        for (uint32_t i = 0u; i < cold_cap; ++i) {
            if (cs[i].summary_key != KEY_NONE && cs[i].rep_act_key != KEY_NONE) {
                if (!dir_upsert_host(cs[i].rep_act_key, i, 1u, TIER_COLD)) return false;
            }
        }
        const ActRecordV3S* pr = d_protected_rare();
        for (uint32_t i = 0u; i < S3_MAX_PROTECTED; ++i) {
            if (pr[i].act_key != KEY_NONE && pr[i].pub_state == 1u) {
                if (!dir_upsert_host(pr[i].act_key, i, pr[i].gen, TIER_PROTECTED)) return false;
            }
        }
        const ActRecordV3S* ha = d_hot_acts();
        for (uint32_t i = 0u; i < hot_act_cap; ++i) {
            if (ha[i].act_key != KEY_NONE) {
                if (!dir_upsert_host(ha[i].act_key, i, ha[i].gen, TIER_HOT)) return false;
            }
        }

        // Verify every retained hot, protected, and cold key is findable!
        uint32_t s = 0u, g = 0u, t = 0u;
        for (uint32_t i = 0u; i < hot_act_cap; ++i) {
            if (ha[i].act_key != KEY_NONE) {
                if (!dir_lookup_host(ha[i].act_key, s, g, t)) return false;
            }
        }
        for (uint32_t i = 0u; i < S3_MAX_PROTECTED; ++i) {
            if (pr[i].act_key != KEY_NONE && pr[i].pub_state == 1u) {
                if (!dir_lookup_host(pr[i].act_key, s, g, t)) return false;
            }
        }
        for (uint32_t i = 0u; i < cold_cap; ++i) {
            if (cs[i].summary_key != KEY_NONE && cs[i].rep_act_key != KEY_NONE) {
                if (!dir_lookup_host(cs[i].rep_act_key, s, g, t)) return false;
            }
        }
        return true;
    }

    uint64_t alloc_host_init_key(uint64_t& seq_field) {
        if (seq_field >= 0x0000FFFFFFFFFFFEULL) return KEY_NONE;
        uint64_t local = (seq_field & 0x0000FFFFFFFFFFFFULL) + 1ULL;
        seq_field = local;
        uint64_t hi = uint64_t(d_cursors()->lineage_id_lo & 0xFFFFu);
        if (hi == 0ULL) hi = 1ULL;
        return (hi << 48) | local;
    }

    void init(
        MetalV3SContext* context,
        uint32_t n_nodes,
        uint32_t n_frontiers,
        uint32_t h_cap,
        uint32_t c_cap,
        uint64_t seed,
        const EmbeddingGemma2Dataset* eg2_opt = nullptr,
        const ClipEmbeddingDataset*   clip_opt = nullptr)
    {
        ctx = context;
        allocate_buffers(n_nodes, n_frontiers, h_cap, c_cap);
        world_cursor = 0ULL;
        wave_counter = 0u;
        ablation = CausalAblationConfig{};

        uint64_t rng = (seed == 0ULL) ? 0x5019BEEFCAFEULL : seed;
        auto next_signed_f = [&]() -> float {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return float(int32_t(rng >> 33)) / float(1u << 30) - 1.0f;
        };

        auto* cur = d_cursors();
        cur->lineage_id_lo = 1u;
        cur->epoch         = 0u;
        cur->law_version   = 1u;
        cur->finite_ok     = 1u;

        geom_meta = GeometrySpaceMeta{};
        host_anchors.clear();
        has_fine_geom = false;
        if (eg2_opt && eg2_opt->n > 0u) {
            geom_meta = eg2_opt->meta;
            host_anchors = eg2_opt->anchors;
            has_fine_geom = true;
        } else if (clip_opt && clip_opt->n > 0u) {
            geom_meta = clip_opt->meta;
            has_fine_geom = (clip_opt->src_dim >= S3_FINE_DIM);
        } else {
            geom_meta.key = {1u, 1u};
            geom_meta.src_dim = S3_DIM;
            geom_meta.native_dim = S3_DIM;
            geom_meta.native_fine_dim = S3_DIM;
            geom_meta.metric = 1u;
            std::snprintf(geom_meta.model_id, sizeof(geom_meta.model_id), "synthetic-unit-sphere-32d");
            std::snprintf(geom_meta.source_sha256, sizeof(geom_meta.source_sha256), "deterministic-seed");
            std::snprintf(geom_meta.prompt_profile, sizeof(geom_meta.prompt_profile), "synthetic_unit_sphere_32d");
            std::snprintf(geom_meta.normalization, sizeof(geom_meta.normalization), "L2_unit_sphere");
            geom_meta.prompt_profile_hash = fnv1a32_str(geom_meta.prompt_profile);
            for (uint32_t k = 0; k < 6u; ++k) {
                for (uint32_t d = 0; d < S3_DIM; ++d) geom_meta.lsh_planes[k][d] = next_signed_f();
                vec_normalize(geom_meta.lsh_planes[k]);
            }
        }
        std::memcpy(d_lsh_planes(), geom_meta.lsh_planes, sizeof(geom_meta.lsh_planes));

        uint32_t* sb = d_sem_buckets();
        uint32_t* cb = d_cold_buckets();
        for (uint32_t i = 0; i < S3_SEM_BUCKETS * S3_BUCKET_CAP; ++i) {
            sb[i] = S3_INVALID_SLOT;
            cb[i] = S3_INVALID_SLOT;
        }

        RegionParamsS3* regs = d_regions();
        for (uint32_t r = 0; r < S3_NUM_REGIONS; ++r) {
            regs[r] = RegionParamsS3{};
            regs[r].mod_vec[0] = 1.0f;
            regs[r].mod_vec[1] = 0.10f;
            regs[r].mod_vec[2] = 1.0f;
            regs[r].mod_vec[3] = 1.0f;
            regs[r].mod_vec[4] = 0.20f;
            regs[r].mod_vec[5] = 0.25f;
            regs[r].unmatched_thresh_sq = 0.65f;
            regs[r].plasticity_lr       = 0.08f;
            regs[r].cadence_dt          = 1.0f + 0.1f * float(r % 4u);
            regs[r].tau_sens            = 0.35f + 0.05f * float(r % 4u);
            regs[r].omega_phase         = 0.25f + 0.04f * float(r % 4u);
            regs[r].default_prog_id     = r % 4u;
            regs[r].law_version         = 1u;
            regs[r].freeze_mask         = 0u;
        }

        MicroProgramV3S* prgs = d_progs();
        for (uint32_t p = 0; p < S3_MAX_PROGS; ++p) {
            prgs[p] = make_default_program_s3(p % 4u, 1u);
            prgs[p].prog_id = p;
            prgs[p].program_hash = hash_program_s3(prgs[p]);
        }

        ActRecordV3S* acts = d_hot_acts();
        for (uint32_t i = 0; i < hot_act_cap; ++i) {
            acts[i].gen = 1u;
            acts[i].pub_state = 0u;
            acts[i].act_key = KEY_NONE;
        }

        NodeV3S* nds = d_nodes();
        _Float16* zf = d_node_z_fine();
        uint32_t* nclaim = (uint32_t*)[b_node_claim contents];
        uint32_t init_mature = (num_nodes > 16u) ? (num_nodes * 4u) / 5u : (num_nodes - 4u);

        for (uint32_t i = 0; i < num_nodes; ++i) {
            nds[i].gen       = 1u;
            nds[i].maturity  = NODE_EMPTY;
            nds[i].tile_id   = i / S3_TILE_NODES;
            nds[i].region_id = i % S3_NUM_REGIONS;
            for (uint32_t e = 0; e < S3_K_EDGES; ++e) {
                nds[i].edges[e].dst_key = KEY_NONE;
                nds[i].edges[e].dst_slot_hint = S3_INVALID_SLOT;
            }
            for (uint32_t h = 0; h < S3_NODE_HIST_REFS; ++h) {
                nds[i].hist_refs[h].hot_ref = {S3_INVALID_SLOT, 0u, KEY_NONE};
                nds[i].hist_refs[h].cold_ref = {KEY_NONE, S3_INVALID_SLOT, 0u, {0u, 0u}};
            }
        }

        for (uint32_t i = 0; i < init_mature; ++i) {
            NodeV3S& nd = nds[i];
            nd.node_key    = alloc_host_init_key(cur->next_node_seq);
            nd.geom_key    = geom_meta.key;
            nd.maturity    = NODE_MATURE;
            nd.useful_hits = 3u;
            nclaim[i]      = 1u;
            if (i < host_anchors.size()) {
                host_anchors[i].anchor_node_key = nd.node_key;
            }

            if (eg2_opt && eg2_opt->n > 0u) {
                uint32_t src_idx = i % eg2_opt->n;
                const float* c32 = &eg2_opt->coarse_32[size_t(src_idx) * S3_DIM];
                const float* f256 = &eg2_opt->fine_256[size_t(src_idx) * S3_FINE_DIM];
                vec_copy(nd.z_proto, c32);
                if (i >= eg2_opt->n) {
                    for (uint32_t d = 0; d < S3_DIM; ++d) nd.z_proto[d] += 0.03f * next_signed_f();
                    vec_normalize(nd.z_proto);
                }
                float ftmp[S3_FINE_DIM];
                for (uint32_t c = 0; c < S3_FINE_DIM; ++c) {
                    ftmp[c] = f256[c] + ((i >= eg2_opt->n) ? 0.01f * next_signed_f() : 0.0f);
                }
                if (i >= eg2_opt->n) {
                    vec_normalize(ftmp, S3_FINE_DIM);
                }
                for (uint32_t c = 0; c < S3_FINE_DIM; ++c) {
                    zf[size_t(i) * S3_FINE_DIM + c] = _Float16(ftmp[c]);
                }
            } else if (clip_opt && clip_opt->n > 0u) {
                uint32_t src_idx = i % clip_opt->n;
                vec_copy(nd.z_proto, &clip_opt->proj_vecs[size_t(src_idx) * S3_DIM]);
                if (i >= clip_opt->n) {
                    for (uint32_t d = 0; d < S3_DIM; ++d) nd.z_proto[d] += 0.03f * next_signed_f();
                    vec_normalize(nd.z_proto);
                }
                float ftmp[S3_FINE_DIM]{};
                uint32_t copy_d = std::min(clip_opt->src_dim, S3_FINE_DIM);
                for (uint32_t c = 0; c < copy_d; ++c) ftmp[c] = clip_opt->raw_vecs[size_t(src_idx) * clip_opt->src_dim + c];
                vec_normalize(ftmp, S3_FINE_DIM);
                for (uint32_t c = 0; c < S3_FINE_DIM; ++c) zf[size_t(i) * S3_FINE_DIM + c] = _Float16(ftmp[c]);
            } else {
                for (uint32_t d = 0; d < S3_DIM; ++d) nd.z_proto[d] = next_signed_f();
                vec_normalize(nd.z_proto);
                for (uint32_t c = 0; c < S3_FINE_DIM; ++c) {
                    zf[size_t(i) * S3_FINE_DIM + c] = (c < S3_DIM) ? _Float16(nd.z_proto[c]) : _Float16(0.0f);
                }
            }
            index_node_host(i);
        }

        // Seed initial directed edges among mature nodes
        for (uint32_t i = 0; i < init_mature; ++i) {
            for (uint32_t e = 0; e < 4u; ++e) {
                uint32_t dst = (i + e + 1u) % init_mature;
                if (dst == i) continue;
                EdgeV3S& ed = nds[i].edges[e];
                ed.dst_key = nds[dst].node_key;
                ed.dst_slot_hint = dst;
                ed.grounded_updates = 0u;
                ed.weight = 0.25f;
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    ed.delta_z[d] = nds[dst].z_proto[d] - nds[i].z_proto[d];
                }
            }
        }
    }

    void index_node_host(uint32_t slot) {
        NodeV3S* nds = d_nodes();
        uint32_t* sb = d_sem_buckets();
        uint32_t b = compute_sem_bucket(nds[slot].z_proto, geom_meta.lsh_planes);
        uint32_t base = b * S3_BUCKET_CAP;
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) if (sb[base + j] == slot) return;
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
            if (sb[base + j] == S3_INVALID_SLOT) { sb[base + j] = slot; return; }
        }
        sb[base + (slot % S3_BUCKET_CAP)] = slot;
    }

    // Seed a frontier directly into shared GPU buffer (setup helper)
    uint32_t seed_frontier(
        uint32_t status,
        uint32_t start_node_slot,
        const float z_init[S3_DIM],
        const float vel_init[S3_DIM],
        const float ctx_init[S3_DIM],
        uint64_t now_time,
        HotRef head_ref = {S3_INVALID_SLOT, 0u, KEY_NONE},
        float cadence_mult = 1.0f)
    {
        FrontierV3S* frs = d_frontiers();
        uint32_t* fclaim = (uint32_t*)[b_frontier_claim contents];
        uint32_t f_idx = S3_INVALID_SLOT;
        for (uint32_t i = 0; i < num_frontiers; ++i) {
            if (frs[i].status == FRONTIER_EMPTY || frs[i].status == FRONTIER_EXPIRED) {
                f_idx = i;
                break;
            }
        }
        if (f_idx == S3_INVALID_SLOT) return S3_INVALID_SLOT;

        NodeV3S* nds = d_nodes();
        RegionParamsS3* regs = d_regions();
        uint32_t r = (start_node_slot < num_nodes) ? (nds[start_node_slot].region_id % S3_NUM_REGIONS) : 0u;
        FrontierV3S f{};
        f.traj_key        = alloc_host_init_key(d_cursors()->next_traj_seq);
        f.head_ref        = head_ref;
        f.cur_node_slot   = (start_node_slot < num_nodes) ? start_node_slot : S3_INVALID_SLOT;
        f.cur_node_key    = (start_node_slot < num_nodes) ? nds[start_node_slot].node_key : KEY_NONE;
        f.tile_id         = (start_node_slot < num_nodes) ? nds[start_node_slot].tile_id : 0u;
        f.prog_id         = regs[r].default_prog_id;
        f.status          = status;
        f.branch_budget   = (status == FRONTIER_ACTIVE) ? 2u : 0u;
        f.steps_done      = 0u;
        f.local_time      = now_time;
        f.next_ready_time = now_time;
        f.cadence_dt      = regs[r].cadence_dt * cadence_mult;
        f.tau_sens        = regs[r].tau_sens;
        f.omega_phase     = regs[r].omega_phase;
        f.phase_acc       = 0.0f;
        f.energy          = (status == FRONTIER_WEAK) ? 0.55f : 1.0f;
        f.priority        = (status == FRONTIER_WEAK) ? 0.45f : 0.85f;
        f.uncertainty     = 0.50f;
        f.env_likelihood  = 0.50f;
        f.last_err        = 0.0f;
        f.geom_key        = geom_meta.key;
        vec_copy(f.z_head, z_init);
        vec_normalize(f.z_head);
        if (vel_init) vec_copy(f.vel_cur, vel_init); else vec_zero(f.vel_cur);
        if (ctx_init) { vec_copy(f.ctx_carry, ctx_init); vec_normalize(f.ctx_carry); }
        else vec_copy(f.ctx_carry, f.z_head);
        frs[f_idx] = f;
        fclaim[f_idx] = 1u;
        return f_idx;
    }

    // ------------------------------------------------------------------------
    // GPU Dispatch Methods (All Cognitive Work Runs On Metal GPU!)
    // ------------------------------------------------------------------------
    void reset_transient_claims() {
        uint32_t* pclaim = (uint32_t*)[b_pending_claim contents];
        const PendingPredV3S* pp = d_pending_preds();
        for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
            pclaim[i] = (pp[i].lifecycle == PEND_WRITING || pp[i].lifecycle == PEND_COMMITTED ||
                         pp[i].lifecycle == PEND_CLAIMED) ? 1u : 0u;
        }
        uint32_t* fclaim = (uint32_t*)[b_frontier_claim contents];
        const FrontierV3S* fr = d_frontiers();
        for (uint32_t i = 0; i < num_frontiers; ++i) {
            fclaim[i] = (fr[i].status != FRONTIER_EMPTY && fr[i].status != FRONTIER_EXPIRED) ? 1u : 0u;
        }
        std::memset([b_node_locks contents], 0, size_t(num_nodes) * sizeof(uint32_t));
        std::memset([b_dir_locks contents],  0, size_t(dir_cap) * sizeof(uint32_t));
        std::memset([b_hot_locks contents],  0, size_t(hot_act_cap) * sizeof(uint32_t));
        std::memset([b_cold_locks contents], 0, size_t(cold_cap) * sizeof(uint32_t));
        std::memset([b_prot_locks contents], 0, size_t(S3_MAX_PROTECTED) * sizeof(uint32_t));
    }

    void dispatch_expire_pending(uint64_t now_time) {
        BatchOpParamsS3 bp{};
        bp.now_time = now_time;
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_expire];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:b_pending_preds offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(S3_MAX_PENDING, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    void dispatch_tile_step(
        uint64_t now_time,
        uint32_t target_frontier = 0xFFFFFFFFu,
        uint64_t corr_id_opt = 0ULL,
        bool force_step = false,
        bool silence_mode = false)
    {
        if (silence_mode) dispatch_expire_pending(now_time);
        reset_transient_claims();

        StepWaveParamsS3 wp{};
        wp.num_nodes               = num_nodes;
        wp.num_tiles               = num_tiles;
        wp.num_frontiers           = num_frontiers;
        wp.hot_act_cap             = hot_act_cap;
        wp.cold_cap                = cold_cap;
        wp.force_step              = force_step ? 1u : 0u;
        wp.silence_mode            = silence_mode ? 1u : 0u;
        wp.target_frontier         = target_frontier;
        wp.now_time                = now_time;
        wp.corr_id_opt             = corr_id_opt;
        wp.geom_key                = geom_meta.key;
        wp.disable_own_hist        = ablation.disable_own_hist;
        wp.disable_nearby_hist     = ablation.disable_nearby_hist;
        wp.disable_other_traj_hist = ablation.disable_other_traj_hist;
        wp.disable_cold_hist       = ablation.disable_cold_hist;
        wp.shuffle_hist_factors    = ablation.shuffle_hist_factors;
        wp.has_fine_geom           = has_fine_geom ? 1u : 0u;
        wp.wave_seed               = ++wave_counter * 2654435761u;
        wp.prompt_profile_hash     = geom_meta.prompt_profile_hash;
        wp.dir_cap                 = dir_cap;
        wp.dir_mask                = dir_cap - 1u;

        BatchOpParamsS3 snap_bp{};
        snap_bp.num_frontiers = num_frontiers;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        // Pass 0: Immutable previous-wave head snapshots for causal DAG parent_b
        {
            id<MTLComputeCommandEncoder> senc = [cmd computeCommandEncoder];
            [senc setComputePipelineState:ctx->pso_snapshot];
            [senc setBytes:&snap_bp length:sizeof(snap_bp) atIndex:0];
            [senc setBuffer:b_frontiers  offset:0 atIndex:1];
            [senc setBuffer:b_lsh_planes offset:0 atIndex:2];
            [senc setBuffer:b_head_snaps offset:0 atIndex:3];
            [senc dispatchThreads:MTLSizeMake(num_frontiers, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min(num_frontiers, 128u), 1, 1)];
            [senc endEncoding];
        }
        // Pass 1: Tile Step Kernel (reads immutable b_head_snaps, updates b_retained_dir)
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_tile_step];
        [enc setBytes:&wp length:sizeof(wp) atIndex:0];
        [enc setBuffer:b_nodes          offset:0 atIndex:1];
        [enc setBuffer:b_node_z_fine    offset:0 atIndex:2];
        [enc setBuffer:b_frontiers      offset:0 atIndex:3];
        [enc setBuffer:b_hot_acts       offset:0 atIndex:4];
        [enc setBuffer:b_cold_summaries offset:0 atIndex:5];
        [enc setBuffer:b_pending_preds  offset:0 atIndex:6];
        [enc setBuffer:b_protected_rare offset:0 atIndex:7];
        [enc setBuffer:b_regions        offset:0 atIndex:8];
        [enc setBuffer:b_progs          offset:0 atIndex:9];
        [enc setBuffer:b_sem_buckets    offset:0 atIndex:10];
        [enc setBuffer:b_cold_buckets   offset:0 atIndex:11];
        [enc setBuffer:b_lsh_planes     offset:0 atIndex:12];
        [enc setBuffer:b_cursors        offset:0 atIndex:13];
        [enc setBuffer:b_stats          offset:0 atIndex:14];
        [enc setBuffer:b_node_claim     offset:0 atIndex:15];
        [enc setBuffer:b_frontier_claim offset:0 atIndex:16];
        [enc setBuffer:b_pending_claim  offset:0 atIndex:17];
        [enc setBuffer:b_step_pred_out  offset:0 atIndex:18];
        [enc setBuffer:b_node_locks      offset:0 atIndex:19];
        [enc setBuffer:b_head_snaps      offset:0 atIndex:20];
        [enc setBuffer:b_retained_dir    offset:0 atIndex:21];
        [enc setBuffer:b_pending_anchors offset:0 atIndex:22];
        [enc setBuffer:b_dir_locks       offset:0 atIndex:23];
        [enc setBuffer:b_hot_locks       offset:0 atIndex:24];
        [enc setBuffer:b_cold_locks      offset:0 atIndex:25];
        [enc setBuffer:b_prot_locks      offset:0 atIndex:26];
        // Design B+D: num_tiles threadgroups, 128 threads per tile
        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        world_cursor = std::max(world_cursor, now_time);
    }

    void dispatch_sensory(const std::vector<OrganPacketV3S>& pkts) {
        if (pkts.empty()) return;
        reset_transient_claims();
        uint32_t cnt = uint32_t(std::min<size_t>(pkts.size(), 64u));
        std::memcpy([b_organ_pkts contents], pkts.data(), cnt * sizeof(OrganPacketV3S));

        BatchOpParamsS3 bp{};
        bp.num_nodes           = num_nodes;
        bp.num_frontiers       = num_frontiers;
        bp.hot_act_cap         = hot_act_cap;
        bp.cold_cap            = cold_cap;
        bp.count               = cnt;
        bp.prompt_profile_hash = geom_meta.prompt_profile_hash;
        bp.geom_key            = geom_meta.key;
        bp.dir_cap             = dir_cap;
        bp.dir_mask            = dir_cap - 1u;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_sensory];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:b_organ_pkts     offset:0 atIndex:1];
        [enc setBuffer:b_nodes          offset:0 atIndex:2];
        [enc setBuffer:b_frontiers      offset:0 atIndex:3];
        [enc setBuffer:b_hot_acts       offset:0 atIndex:4];
        [enc setBuffer:b_cold_summaries offset:0 atIndex:5];
        [enc setBuffer:b_pending_preds  offset:0 atIndex:6];
        [enc setBuffer:b_protected_rare offset:0 atIndex:7];
        [enc setBuffer:b_regions        offset:0 atIndex:8];
        [enc setBuffer:b_sem_buckets    offset:0 atIndex:9];
        [enc setBuffer:b_cold_buckets   offset:0 atIndex:10];
        [enc setBuffer:b_lsh_planes     offset:0 atIndex:11];
        [enc setBuffer:b_cursors        offset:0 atIndex:12];
        [enc setBuffer:b_stats          offset:0 atIndex:13];
        [enc setBuffer:b_frontier_claim offset:0 atIndex:14];
        [enc setBuffer:b_node_locks     offset:0 atIndex:15];
        [enc setBuffer:b_retained_dir   offset:0 atIndex:16];
        [enc setBuffer:b_dir_locks      offset:0 atIndex:17];
        [enc setBuffer:b_hot_locks      offset:0 atIndex:18];
        [enc setBuffer:b_cold_locks     offset:0 atIndex:19];
        [enc setBuffer:b_prot_locks     offset:0 atIndex:20];
        [enc dispatchThreads:MTLSizeMake(cnt, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min(cnt, 32u), 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        for (uint32_t i = 0; i < cnt; ++i) world_cursor = std::max(world_cursor, pkts[i].obs_time);
    }

    std::vector<uint32_t> dispatch_grounding(const std::vector<OrganPacketV3S>& pkts) {
        std::vector<uint32_t> acc(pkts.size(), 0u);
        if (pkts.empty()) return acc;
        reset_transient_claims();
        uint32_t cnt = uint32_t(std::min<size_t>(pkts.size(), 64u));
        std::memcpy([b_organ_pkts contents], pkts.data(), cnt * sizeof(OrganPacketV3S));
        std::memset([b_op_ok contents], 0, cnt * sizeof(uint32_t));

        BatchOpParamsS3 bp{};
        bp.num_nodes           = num_nodes;
        bp.num_frontiers       = num_frontiers;
        bp.hot_act_cap         = hot_act_cap;
        bp.cold_cap            = cold_cap;
        bp.count               = cnt;
        bp.prompt_profile_hash = geom_meta.prompt_profile_hash;
        bp.geom_key            = geom_meta.key;
        bp.dir_cap             = dir_cap;
        bp.dir_mask            = dir_cap - 1u;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_grounding];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:b_organ_pkts      offset:0 atIndex:1];
        [enc setBuffer:b_nodes           offset:0 atIndex:2];
        [enc setBuffer:b_frontiers       offset:0 atIndex:3];
        [enc setBuffer:b_hot_acts        offset:0 atIndex:4];
        [enc setBuffer:b_cold_summaries  offset:0 atIndex:5];
        [enc setBuffer:b_pending_preds   offset:0 atIndex:6];
        [enc setBuffer:b_protected_rare  offset:0 atIndex:7];
        [enc setBuffer:b_regions         offset:0 atIndex:8];
        [enc setBuffer:b_progs           offset:0 atIndex:9];
        [enc setBuffer:b_sem_buckets     offset:0 atIndex:10];
        [enc setBuffer:b_cold_buckets    offset:0 atIndex:11];
        [enc setBuffer:b_lsh_planes      offset:0 atIndex:12];
        [enc setBuffer:b_cursors         offset:0 atIndex:13];
        [enc setBuffer:b_stats           offset:0 atIndex:14];
        [enc setBuffer:b_frontier_claim  offset:0 atIndex:15];
        [enc setBuffer:b_op_ok           offset:0 atIndex:16];
        [enc setBuffer:b_node_locks      offset:0 atIndex:17];
        [enc setBuffer:b_retained_dir    offset:0 atIndex:18];
        [enc setBuffer:b_pending_anchors offset:0 atIndex:19];
        [enc setBuffer:b_dir_locks       offset:0 atIndex:20];
        [enc setBuffer:b_hot_locks       offset:0 atIndex:21];
        [enc setBuffer:b_cold_locks      offset:0 atIndex:22];
        [enc setBuffer:b_prot_locks      offset:0 atIndex:23];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        const uint32_t* okp = (const uint32_t*)[b_op_ok contents];
        for (uint32_t i = 0; i < cnt; ++i) {
            acc[i] = okp[i];
            if (okp[i]) world_cursor = std::max(world_cursor, pkts[i].obs_time);
        }
        return acc;
    }

    bool dispatch_control(const ControlDeltaV3S& delta) {
        std::memcpy([b_ctrl_deltas contents], &delta, sizeof(ControlDeltaV3S));
        std::memset([b_op_ok contents], 0, sizeof(uint32_t));
        BatchOpParamsS3 bp{};
        bp.num_nodes     = num_nodes;
        bp.num_frontiers = num_frontiers;
        bp.count         = 1u;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_control];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:b_ctrl_deltas offset:0 atIndex:1];
        [enc setBuffer:b_regions     offset:0 atIndex:2];
        [enc setBuffer:b_progs       offset:0 atIndex:3];
        [enc setBuffer:b_nodes       offset:0 atIndex:4];
        [enc setBuffer:b_frontiers   offset:0 atIndex:5];
        [enc setBuffer:b_cursors     offset:0 atIndex:6];
        [enc setBuffer:b_stats       offset:0 atIndex:7];
        [enc setBuffer:b_op_ok       offset:0 atIndex:8];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return ((const uint32_t*)[b_op_ok contents])[0] != 0u;
    }

    bool dispatch_prune_remap(uint32_t slot, uint32_t target_slot, uint64_t now_time) {
        std::memset([b_op_ok contents], 0, sizeof(uint32_t));
        BatchOpParamsS3 bp{};
        bp.num_nodes = num_nodes;
        bp.arg_a     = slot;
        bp.arg_b     = target_slot;
        bp.now_time  = now_time;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_prune];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:b_nodes       offset:0 atIndex:1];
        [enc setBuffer:b_regions     offset:0 atIndex:2];
        [enc setBuffer:b_sem_buckets offset:0 atIndex:3];
        [enc setBuffer:b_remaps      offset:0 atIndex:4];
        [enc setBuffer:b_cursors     offset:0 atIndex:5];
        [enc setBuffer:b_stats       offset:0 atIndex:6];
        [enc setBuffer:b_op_ok       offset:0 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return ((const uint32_t*)[b_op_ok contents])[0] != 0u;
    }

    std::vector<ResolveProbeOutS3> dispatch_resolve_probes(const std::vector<HotRef>& probes) {
        std::vector<ResolveProbeOutS3> out(probes.size());
        if (probes.empty()) return out;
        uint32_t cnt = uint32_t(std::min<size_t>(probes.size(), 32u));
        std::memcpy([b_probe_in contents], probes.data(), cnt * sizeof(HotRef));
        BatchOpParamsS3 bp{};
        bp.hot_act_cap = hot_act_cap;
        bp.cold_cap    = cold_cap;
        bp.count       = cnt;
        bp.dir_cap     = dir_cap;
        bp.dir_mask    = dir_cap - 1u;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_probe];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:b_probe_in        offset:0 atIndex:1];
        [enc setBuffer:b_hot_acts        offset:0 atIndex:2];
        [enc setBuffer:b_protected_rare  offset:0 atIndex:3];
        [enc setBuffer:b_cold_summaries  offset:0 atIndex:4];
        [enc setBuffer:b_stats           offset:0 atIndex:5];
        [enc setBuffer:b_probe_out       offset:0 atIndex:6];
        [enc setBuffer:b_retained_dir    offset:0 atIndex:7];
        [enc setBuffer:b_pending_anchors offset:0 atIndex:8];
        [enc setBuffer:b_dir_locks       offset:0 atIndex:9];
        [enc setBuffer:b_hot_locks       offset:0 atIndex:10];
        [enc setBuffer:b_cold_locks      offset:0 atIndex:11];
        [enc setBuffer:b_prot_locks      offset:0 atIndex:12];
        [enc dispatchThreads:MTLSizeMake(cnt, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min(cnt, 32u), 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        std::memcpy(out.data(), [b_probe_out contents], cnt * sizeof(ResolveProbeOutS3));
        return out;
    }

    // ------------------------------------------------------------------------
    // Coherent-Cut SC19V4S Checkpoint Save / Load (Header + Payload FNV-1a64)
    // ------------------------------------------------------------------------
    static uint64_t compute_sc19v4s_hash(const Sc19V4SHeader& hdr, const uint8_t* payload, size_t payload_len) {
        uint64_t h = 14695981039346656037ULL;
        h = fnv1a64_s3(&hdr.magic,            sizeof(hdr.magic),            h);
        h = fnv1a64_s3(&hdr.version,          sizeof(hdr.version),          h);
        h = fnv1a64_s3(&hdr.num_nodes,        sizeof(hdr.num_nodes),        h);
        h = fnv1a64_s3(&hdr.num_frontiers,    sizeof(hdr.num_frontiers),    h);
        h = fnv1a64_s3(&hdr.hot_act_cap,      sizeof(hdr.hot_act_cap),      h);
        h = fnv1a64_s3(&hdr.cold_cap,         sizeof(hdr.cold_cap),         h);
        h = fnv1a64_s3(&hdr.pending_cap,      sizeof(hdr.pending_cap),      h);
        h = fnv1a64_s3(&hdr.protected_cap,    sizeof(hdr.protected_cap),    h);
        h = fnv1a64_s3(&hdr.remap_count,      sizeof(hdr.remap_count),      h);
        h = fnv1a64_s3(&hdr.hot_cursor,       sizeof(hdr.hot_cursor),       h);
        h = fnv1a64_s3(&hdr.cold_cursor,      sizeof(hdr.cold_cursor),      h);
        h = fnv1a64_s3(&hdr.protected_cursor, sizeof(hdr.protected_cursor), h);
        h = fnv1a64_s3(&hdr.world_cursor,     sizeof(hdr.world_cursor),     h);
        h = fnv1a64_s3(&hdr.ns,               sizeof(hdr.ns),               h);
        h = fnv1a64_s3(&hdr.geom_meta,        sizeof(hdr.geom_meta),        h);
        h = fnv1a64_s3(&hdr.fine_sec,         sizeof(hdr.fine_sec),         h);
        h = fnv1a64_s3(&hdr.payload_bytes,    sizeof(hdr.payload_bytes),    h);
        h = fnv1a64_s3(payload,               payload_len,                  h);
        return h;
    }

    bool save_sc19v4s(const std::string& path) const {
        const auto* cur = d_cursors();
        uint32_t remap_cnt = std::min(cur->remap_count, S3_MAX_REMAPS);
        SemanticStatsV3S st = read_stats();

        uint64_t node_fine_bytes = uint64_t(num_nodes) * S3_FINE_DIM * sizeof(_Float16);
        uint64_t anchor_bytes    = uint64_t(host_anchors.size()) * sizeof(SourceAnchorV3S);

        std::vector<uint8_t> payload;
        auto append_raw = [&](const void* ptr, size_t nbytes) {
            if (nbytes == 0) return;
            size_t old = payload.size();
            payload.resize(old + nbytes);
            std::memcpy(payload.data() + old, ptr, nbytes);
        };

        append_raw(d_nodes(), size_t(num_nodes) * sizeof(NodeV3S));
        append_raw(d_frontiers(), size_t(num_frontiers) * sizeof(FrontierV3S));
        append_raw(d_hot_acts(), size_t(hot_act_cap) * sizeof(ActRecordV3S));
        append_raw(d_cold_summaries(), size_t(cold_cap) * sizeof(ColdSummaryV3S));
        append_raw(d_pending_preds(), size_t(S3_MAX_PENDING) * sizeof(PendingPredV3S));
        append_raw(d_pending_anchors(), size_t(S3_MAX_PENDING) * sizeof(PendingSourceAnchor));
        append_raw(d_protected_rare(), size_t(S3_MAX_PROTECTED) * sizeof(ActRecordV3S));
        append_raw(d_remaps(), size_t(remap_cnt) * sizeof(NodeRemapRecord));
        append_raw(d_regions(), size_t(S3_NUM_REGIONS) * sizeof(RegionParamsS3));
        append_raw(d_progs(), size_t(S3_MAX_PROGS) * sizeof(MicroProgramV3S));
        append_raw(d_sem_buckets(), size_t(S3_SEM_BUCKETS) * S3_BUCKET_CAP * sizeof(uint32_t));
        append_raw(d_cold_buckets(), size_t(S3_SEM_BUCKETS) * S3_BUCKET_CAP * sizeof(uint32_t));
        append_raw(&st, sizeof(st));
        append_raw(d_node_z_fine(), size_t(node_fine_bytes));
        if (!host_anchors.empty()) {
            append_raw(host_anchors.data(), size_t(anchor_bytes));
        }

        LineageNamespace ns{};
        ns.lineage_id       = uint64_t(cur->lineage_id_lo);
        ns.epoch            = cur->epoch;
        ns.next_node_seq    = cur->next_node_seq;
        ns.next_act_seq     = cur->next_act_seq;
        ns.next_traj_seq    = cur->next_traj_seq;
        ns.next_pred_seq    = cur->next_pred_seq;
        ns.next_evid_seq    = cur->next_evid_seq;
        ns.next_summary_seq = cur->next_summary_seq;

        Sc19V4SHeader hdr{};
        hdr.magic            = SC19V4S_MAGIC;
        hdr.version          = SC19V4S_VERSION;
        hdr.num_nodes        = num_nodes;
        hdr.num_frontiers    = num_frontiers;
        hdr.hot_act_cap      = hot_act_cap;
        hdr.cold_cap         = cold_cap;
        hdr.pending_cap      = S3_MAX_PENDING;
        hdr.protected_cap    = S3_MAX_PROTECTED;
        hdr.remap_count      = remap_cnt;
        hdr.hot_cursor       = cur->hot_cursor;
        hdr.cold_cursor      = cur->cold_cursor;
        hdr.protected_cursor = cur->protected_cursor;
        hdr.world_cursor     = world_cursor;
        hdr.ns               = ns;
        hdr.geom_meta        = geom_meta;
        hdr.fine_sec         = FineStateSection{
            S3_FINE_DIM,
            FINE_FLAG_NODE | (host_anchors.empty() ? 0u : FINE_FLAG_ANCHORS),
            node_fine_bytes,
            0ULL,
            anchor_bytes
        };
        hdr.payload_bytes    = uint64_t(payload.size());
        hdr.payload_fnv1a64  = compute_sc19v4s_hash(hdr, payload.data(), payload.size());

        return write_atomic_sc19v4s(path, hdr, payload.data(), payload.size());
    }

    bool load_sc19v4s(MetalV3SContext* context, const std::string& path, bool require_fine = false) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        std::streamoff total_size = f.tellg();
        if (total_size < std::streamoff(sizeof(Sc19V4SHeader))) return false;
        f.seekg(0, std::ios::beg);

        Sc19V4SHeader hdr{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!f.good()) return false;
        if (hdr.magic != SC19V4S_MAGIC || hdr.version != SC19V4S_VERSION) return false;
        if (hdr.num_nodes == 0u || hdr.num_nodes > 1000000u ||
            hdr.num_frontiers == 0u || hdr.num_frontiers > 1000000u ||
            hdr.hot_act_cap == 0u || hdr.cold_cap == 0u ||
            hdr.pending_cap != S3_MAX_PENDING || hdr.protected_cap != S3_MAX_PROTECTED ||
            hdr.remap_count > S3_MAX_REMAPS) {
            return false;
        }

        // Validate FineStateSection BEFORE reading payload or mutating state
        const FineStateSection& fs = hdr.fine_sec;
        const uint64_t expected_node_fine = uint64_t(hdr.num_nodes) * S3_FINE_DIM * sizeof(_Float16);
        bool expect_fine = require_fine || (hdr.geom_meta.native_fine_dim > S3_DIM);
        if (fs.fine_dim == 0u) {
            if (expect_fine) return false; // reject coarse-only checkpoint when fine mode expected!
            if (fs.flags != 0u || fs.node_bytes != 0ULL || fs.frontier_bytes != 0ULL || fs.anchor_bytes != 0ULL) {
                return false;
            }
        } else if (fs.fine_dim == S3_FINE_DIM) {
            if ((fs.flags & FINE_FLAG_NODE) == 0u || fs.node_bytes != expected_node_fine) return false;
            if (fs.frontier_bytes != 0ULL) return false;
            if ((fs.flags & FINE_FLAG_ANCHORS) != 0u) {
                if (fs.anchor_bytes == 0ULL || (fs.anchor_bytes % sizeof(SourceAnchorV3S)) != 0ULL ||
                    fs.anchor_bytes > 1024ULL * sizeof(SourceAnchorV3S)) {
                    return false;
                }
            } else if (fs.anchor_bytes != 0ULL) {
                return false;
            }
        } else {
            return false;
        }

        uint64_t expected_bytes =
            uint64_t(hdr.num_nodes) * sizeof(NodeV3S) +
            uint64_t(hdr.num_frontiers) * sizeof(FrontierV3S) +
            uint64_t(hdr.hot_act_cap) * sizeof(ActRecordV3S) +
            uint64_t(hdr.cold_cap) * sizeof(ColdSummaryV3S) +
            uint64_t(hdr.pending_cap) * sizeof(PendingPredV3S) +
            uint64_t(hdr.pending_cap) * sizeof(PendingSourceAnchor) +
            uint64_t(hdr.protected_cap) * sizeof(ActRecordV3S) +
            uint64_t(hdr.remap_count) * sizeof(NodeRemapRecord) +
            uint64_t(S3_NUM_REGIONS) * sizeof(RegionParamsS3) +
            uint64_t(S3_MAX_PROGS) * sizeof(MicroProgramV3S) +
            uint64_t(S3_SEM_BUCKETS) * S3_BUCKET_CAP * sizeof(uint32_t) * 2ULL +
            sizeof(SemanticStatsV3S) +
            fs.node_bytes + fs.frontier_bytes + fs.anchor_bytes;

        if (hdr.payload_bytes != expected_bytes) return false;
        if (uint64_t(total_size) != sizeof(Sc19V4SHeader) + expected_bytes) return false;

        std::vector<uint8_t> payload(static_cast<size_t>(expected_bytes), uint8_t(0));
        f.read(reinterpret_cast<char*>(payload.data()), std::streamsize(expected_bytes));
        if (!f.good()) return false;
        // Verify checksum BEFORE mutating any engine state!
        if (compute_sc19v4s_hash(hdr, payload.data(), payload.size()) != hdr.payload_fnv1a64) return false;

        ctx = context;
        allocate_buffers(hdr.num_nodes, hdr.num_frontiers, hdr.hot_act_cap, hdr.cold_cap);
        world_cursor  = hdr.world_cursor;
        geom_meta     = hdr.geom_meta;
        has_fine_geom = (hdr.geom_meta.native_fine_dim >= S3_FINE_DIM) && (fs.node_bytes == expected_node_fine);
        std::memcpy(d_lsh_planes(), geom_meta.lsh_planes, sizeof(geom_meta.lsh_planes));

        auto* cur = d_cursors();
        cur->hot_cursor       = hdr.hot_cursor;
        cur->cold_cursor      = hdr.cold_cursor;
        cur->protected_cursor = hdr.protected_cursor;
        cur->remap_count      = hdr.remap_count;
        cur->lineage_id_lo    = uint32_t(hdr.ns.lineage_id & 0xFFFFFFFFULL);
        cur->epoch            = hdr.ns.epoch;
        cur->next_node_seq    = hdr.ns.next_node_seq;
        cur->next_act_seq     = hdr.ns.next_act_seq;
        cur->next_traj_seq    = hdr.ns.next_traj_seq;
        cur->next_pred_seq    = hdr.ns.next_pred_seq;
        cur->next_evid_seq    = hdr.ns.next_evid_seq;
        cur->next_summary_seq = hdr.ns.next_summary_seq;

        size_t off = 0;
        auto read_raw = [&](void* dst, size_t nbytes) {
            if (nbytes == 0) return;
            std::memcpy(dst, payload.data() + off, nbytes);
            off += nbytes;
        };
        SemanticStatsV3S st{};
        read_raw(d_nodes(), size_t(num_nodes) * sizeof(NodeV3S));
        read_raw(d_frontiers(), size_t(num_frontiers) * sizeof(FrontierV3S));
        read_raw(d_hot_acts(), size_t(hot_act_cap) * sizeof(ActRecordV3S));
        read_raw(d_cold_summaries(), size_t(cold_cap) * sizeof(ColdSummaryV3S));
        read_raw(d_pending_preds(), size_t(S3_MAX_PENDING) * sizeof(PendingPredV3S));
        read_raw(d_pending_anchors(), size_t(S3_MAX_PENDING) * sizeof(PendingSourceAnchor));
        read_raw(d_protected_rare(), size_t(S3_MAX_PROTECTED) * sizeof(ActRecordV3S));
        read_raw(d_remaps(), size_t(hdr.remap_count) * sizeof(NodeRemapRecord));
        read_raw(d_regions(), size_t(S3_NUM_REGIONS) * sizeof(RegionParamsS3));
        read_raw(d_progs(), size_t(S3_MAX_PROGS) * sizeof(MicroProgramV3S));
        read_raw(d_sem_buckets(), size_t(S3_SEM_BUCKETS) * S3_BUCKET_CAP * sizeof(uint32_t));
        read_raw(d_cold_buckets(), size_t(S3_SEM_BUCKETS) * S3_BUCKET_CAP * sizeof(uint32_t));
        read_raw(&st, sizeof(st));
        if (fs.node_bytes > 0ULL) {
            // Exact raw fp16 copy — NO 32D zero-pad reconstruction!
            read_raw(d_node_z_fine(), size_t(fs.node_bytes));
        }
        host_anchors.clear();
        if (fs.anchor_bytes > 0ULL) {
            host_anchors.resize(size_t(fs.anchor_bytes / sizeof(SourceAnchorV3S)));
            read_raw(host_anchors.data(), size_t(fs.anchor_bytes));
        }
        write_stats(st);

        // Rebuild node_claim & exact device-resident retained directory
        uint32_t* nclaim = (uint32_t*)[b_node_claim contents];
        const NodeV3S* nds = d_nodes();
        for (uint32_t i = 0; i < num_nodes; ++i) {
            nclaim[i] = (nds[i].maturity != NODE_EMPTY && nds[i].maturity != NODE_PRUNED) ? 1u : 0u;
        }
        if (!rebuild_retained_dir_host()) return false;
        reset_transient_claims();
        return true;
    }
};

// ============================================================================
// 11-Test GPU Semantic Acceptance Suite (G01–G11)
// ============================================================================
struct GpuTestResult {
    std::string id;
    std::string name;
    bool        passed = false;
    std::string detail;
};

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

static void make_basis(float out[S3_DIM], uint32_t idx, float val = 1.0f) {
    vec_zero(out);
    out[idx % S3_DIM] = val;
}

// G01: Real EmbeddingGemma-2 Matryoshka-256 + 32D TG SRAM Refinement
static GpuTestResult run_g01(
    MetalV3SContext* ctx,
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip)
{
    GpuTestResult r{"G01", "embeddinggemma2_matryoshka_sram_and_fine256", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 512, 32, 128, 64, 101ULL, eg2, clip);

    bool geom_ok = (eg2 != nullptr)
        ? (eng.geom_meta.key.space_id == 2u && eg2->meta.fine_knn_recall > 0.50f && eg2->meta.rel_unrel_sep > 0.05f)
        : (clip != nullptr ? (eng.geom_meta.key.space_id == 1u && clip->meta.proj_knn_recall > 0.15f) : true);

    float vel[S3_DIM]{};
    vel[1] = 0.25f;
    for (uint32_t i = 0; i < 8u; ++i) {
        eng.seed_frontier(FRONTIER_ACTIVE, i * 4u, eng.d_nodes()[i * 4u].z_proto, vel,
                          eng.d_nodes()[i * 4u].z_proto, 1ULL);
    }
    for (uint64_t t = 1; t <= 4; ++t) {
        eng.dispatch_tile_step(t, 0xFFFFFFFFu, 0ULL, true, false);
    }
    auto st = eng.read_stats();
    uint32_t fine_hits = eng.d_cursors()->fine_refine_hits;
    bool fine_ok = (!eng.has_fine_geom) || (fine_hits > 0u);
    r.passed = geom_ok && st.useful_transitions >= 16u && st.finite_ok == 1u && fine_ok;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "space=%u fine_dim=%u fine_knn=%.3f sep=%.3f trans=%llu fine_refine_hits=%u finite=%u",
                  eng.geom_meta.key.space_id, eng.geom_meta.native_fine_dim,
                  eg2 ? eg2->meta.fine_knn_recall : (clip ? clip->meta.proj_knn_recall : 0.0f),
                  eg2 ? eg2->meta.rel_unrel_sep : (clip ? clip->meta.rel_unrel_sep : 0.0f),
                  (unsigned long long)st.useful_transitions, fine_hits, st.finite_ok);
    r.detail = buf;
    return r;
}

// G02: On-GPU HotRef Zero-Aliasing & Unpublished Guard
static GpuTestResult run_g02(MetalV3SContext* ctx) {
    GpuTestResult r{"G02", "hotref_zero_aliasing_and_unpublished_guard", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 64, 8, 16, 32, 202ULL);

    // Manually stage an UNPUBLISHED record in slot 0 and probe on GPU
    ActRecordV3S& s0 = eng.d_hot_acts()[0];
    s0 = ActRecordV3S{};
    s0.act_key       = eng.alloc_host_init_key(eng.d_cursors()->next_act_seq);
    s0.orig_geom_key = eng.geom_meta.key;
    s0.gen           = 5u;
    s0.pub_state     = 0u;
    s0.salience      = 0.15f; // low salience -> expires on overwrite without cold summary
    s0.z_visit[0]    = 1.0f;
    HotRef ref_unpub{0u, 5u, s0.act_key};
    eng.rebuild_retained_dir_host();

    auto p1 = eng.dispatch_resolve_probes({ref_unpub});
    bool unpub_ok = (p1[0].status == RESOLVE_NOT_YET_PUBLISHED);

    // Publish and re-probe -> RESOLVE_EXACT
    s0.pub_state = 1u;
    auto p2 = eng.dispatch_resolve_probes({ref_unpub});
    bool exact_ok = (p2[0].status == RESOLVE_EXACT && p2[0].resolved_key == s0.act_key);

    // Also stage a high-salience record in slot 1 that will compress to cold summary
    ActRecordV3S& s1 = eng.d_hot_acts()[1];
    s1 = ActRecordV3S{};
    s1.act_key       = eng.alloc_host_init_key(eng.d_cursors()->next_act_seq);
    s1.orig_geom_key = eng.geom_meta.key;
    s1.gen           = 7u;
    s1.pub_state     = 1u;
    s1.salience      = 0.85f;
    s1.provenance    = PROV_OBSERVED;
    s1.z_visit[1]    = 1.0f;
    HotRef ref_cold{1u, 7u, s1.act_key};
    eng.rebuild_retained_dir_host();

    // Overwrite entire 16-slot hot ring via GPU stepping (18 steps)
    float z0[S3_DIM], v0[S3_DIM]{};
    make_basis(z0, 2);
    v0[3] = 0.2f;
    uint32_t fi = eng.seed_frontier(FRONTIER_ACTIVE, 0u, z0, v0, z0, 1ULL);
    for (uint64_t t = 1; t <= 20; ++t) {
        eng.d_frontiers()[fi].energy = 1.0f;
        eng.dispatch_tile_step(t, fi, 0ULL, true, false);
    }

    auto p3 = eng.dispatch_resolve_probes({ref_unpub, ref_cold});
    bool expired_ok = (p3[0].status == RESOLVE_EXPIRED && p3[0].resolved_key == KEY_NONE);
    bool summary_ok = (p3[1].status == RESOLVE_SUMMARY && p3[1].resolved_key == ref_cold.expected_key);

    r.passed = unpub_ok && exact_ok && expired_ok && summary_ok;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "unpub=%d exact=%d expired=%d summary=%d",
                  int(unpub_ok), int(exact_ok), int(expired_ok), int(summary_ok));
    r.detail = buf;
    return r;
}

// G03: Multi-Tier Memory Hierarchy & Bounded NodeHistEntry[8] Utility Insertion
static GpuTestResult run_g03(MetalV3SContext* ctx) {
    GpuTestResult r{"G03", "multitier_memory_and_node_hist_utility", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 64, 8, 16, 32, 303ULL);

    // Inject a PROV_PINNED_RARE sensory event onto node 0
    OrganPacketV3S rare_pkt{};
    rare_pkt.geom_key          = eng.geom_meta.key;
    rare_pkt.direction         = 0u;
    rare_pkt.is_rare_exception = 1u;
    rare_pkt.obs_time          = 1ULL;
    vec_copy(rare_pkt.z_vec, eng.d_nodes()[0].z_proto);
    rare_pkt.vel_obs[4] = 0.5f;
    eng.dispatch_sensory({rare_pkt});

    HotRef rare_ref = eng.d_frontiers()[0].head_ref;
    bool rare_seeded = (rare_ref.expected_key != KEY_NONE);

    // Flood hot ring (16 slots) and node 0's hist_refs[8] with 32 steps on GPU
    // (silence_mode=true expires old pending predictions so non-rare high-salience acts compress to cold)
    for (uint64_t t = 2; t <= 34; ++t) {
        eng.d_frontiers()[0].energy = 1.0f;
        eng.d_frontiers()[0].cur_node_slot = 0u;
        eng.d_frontiers()[0].cur_node_key  = eng.d_nodes()[0].node_key;
        vec_copy(eng.d_frontiers()[0].z_head, eng.d_nodes()[0].z_proto);
        eng.dispatch_tile_step(t, 0u, 0ULL, true, true);
    }

    // Probe rare_ref on GPU: must STILL resolve EXACT from d_protected_rare!
    auto pr = eng.dispatch_resolve_probes({rare_ref});
    bool rare_exact = (pr[0].status == RESOLVE_EXACT && pr[0].resolved_key == rare_ref.expected_key);

    // Verify PROV_PINNED_RARE survived inside node 0's bounded hist_refs[8]
    bool hist_preserved = false;
    for (uint32_t h = 0; h < S3_NODE_HIST_REFS; ++h) {
        if (eng.d_nodes()[0].hist_refs[h].hot_ref.expected_key == rare_ref.expected_key &&
            (eng.d_nodes()[0].hist_refs[h].flags & PROV_PINNED_RARE) != 0u) {
            hist_preserved = true;
            break;
        }
    }

    auto st = eng.read_stats();
    r.passed = rare_seeded && rare_exact && hist_preserved &&
               st.protected_rare_saved >= 1u && st.cold_summaries_written >= 1u;
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "rare_exact=%d hist_preserved=%d protected_saved=%llu cold_written=%llu",
                  int(rare_exact), int(hist_preserved),
                  (unsigned long long)st.protected_rare_saved,
                  (unsigned long long)st.cold_summaries_written);
    r.detail = buf;
    return r;
}

// G04: 5-Source Causal History Ablation + Conditional H2 Rollout + env_likelihood != priority
struct G04Metrics {
    float l2_own = 0.0f;
    float l2_nearby = 0.0f;
    float l2_other = 0.0f;
    float l2_cold = 0.0f;
    float l2_shuffle = 0.0f;
    float l2_h2_vs_linear = 0.0f;
    float env_vs_prio = 0.0f;
    uint64_t cross_tile_hits = 0ULL;
};

static GpuTestResult run_g04(
    MetalV3SContext* ctx,
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip,
    G04Metrics& out_m)
{
    GpuTestResult r{"G04", "five_source_causal_ablation_and_h2_rollout", false, ""};

    auto build_and_step = [&](CausalAblationConfig abl,
                              float out_h1[S3_DIM],
                              float out_h2[S3_DIM],
                              float out_z0[S3_DIM],
                              float& out_env,
                              float& out_prio,
                              uint64_t& out_xtile) {
        ContinuumV3SMetalEngine eng;
        eng.init(ctx, 512, 16, 64, 64, 404ULL, eg2, clip);

        // Anchor node 0 (tile 0) and cross-tile node 260 (tile 1) at nearly identical coordinates
        float z_base[S3_DIM];
        make_basis(z_base, 0, 1.0f);
        vec_copy(eng.d_nodes()[0].z_proto, z_base);
        eng.index_node_host(0);

        float z_near[S3_DIM];
        vec_copy(z_near, z_base);
        z_near[1] = 0.08f;
        vec_normalize(z_near);
        vec_copy(eng.d_nodes()[260].z_proto, z_near);
        eng.d_nodes()[260].maturity = NODE_MATURE;
        eng.index_node_host(260);

        uint32_t sem_b = compute_sem_bucket(z_base, eng.geom_meta.lsh_planes);

        // Seed 1: Own ancestry activation in hot slot 0 (strong velocity along dim 5)
        ActRecordV3S own_act{};
        own_act.act_key       = eng.alloc_host_init_key(eng.d_cursors()->next_act_seq);
        own_act.traj_key      = 0x10001ULL;
        own_act.orig_node_key = eng.d_nodes()[0].node_key;
        own_act.orig_geom_key = eng.geom_meta.key;
        own_act.gen           = 2u;
        own_act.pub_state     = 1u;
        own_act.provenance    = PROV_OBSERVED;
        own_act.sem_bucket    = sem_b;
        own_act.salience      = 0.90f;
        vec_copy(own_act.z_visit, z_base);
        vec_copy(own_act.ctx_carry, z_base);
        own_act.vel_out[5]    = 0.90f;
        eng.d_hot_acts()[0]   = own_act;

        // Seed 2: Cross-tile nearby node 260 activation in hot slot 1 (velocity along dim 6)
        ActRecordV3S nb_act{};
        nb_act.act_key       = eng.alloc_host_init_key(eng.d_cursors()->next_act_seq);
        nb_act.traj_key      = 0x20002ULL;
        nb_act.orig_node_key = eng.d_nodes()[260].node_key;
        nb_act.orig_geom_key = eng.geom_meta.key;
        nb_act.gen           = 2u;
        nb_act.pub_state     = 1u;
        nb_act.provenance    = PROV_OBSERVED;
        nb_act.sem_bucket    = sem_b;
        nb_act.salience      = 0.88f;
        vec_copy(nb_act.z_visit, z_near);
        vec_copy(nb_act.ctx_carry, z_base);
        nb_act.vel_out[6]    = 0.90f;
        eng.d_hot_acts()[1]  = nb_act;
        eng.d_nodes()[260].hist_refs[0].hot_ref = {1u, 2u, nb_act.act_key};
        eng.d_nodes()[260].hist_refs[0].flags   = PROV_OBSERVED;
        eng.d_nodes()[260].hist_refs[0].salience = 0.88f;

        // Seed 3: Other trajectory fragment in hot slot 2 (velocity along dim 7)
        ActRecordV3S ot_act{};
        ot_act.act_key       = eng.alloc_host_init_key(eng.d_cursors()->next_act_seq);
        ot_act.parent_a      = 0x9999ULL;
        ot_act.traj_key      = 0x30003ULL;
        ot_act.orig_node_key = eng.d_nodes()[0].node_key;
        ot_act.orig_geom_key = eng.geom_meta.key;
        ot_act.gen           = 2u;
        ot_act.pub_state     = 1u;
        ot_act.provenance    = PROV_OBSERVED;
        ot_act.sem_bucket    = sem_b;
        ot_act.salience      = 0.85f;
        vec_copy(ot_act.z_visit, z_base);
        vec_copy(ot_act.ctx_carry, z_base);
        ot_act.vel_out[7]    = 0.90f;
        eng.d_hot_acts()[2]  = ot_act;

        // Seed 4: Cold summary in cold slot 0 indexed in sem_b (velocity along dim 8)
        ColdSummaryV3S cs{};
        cs.summary_key     = eng.alloc_host_init_key(eng.d_cursors()->next_summary_seq);
        cs.orig_node_key   = eng.d_nodes()[0].node_key;
        cs.rep_act_key     = eng.alloc_host_init_key(eng.d_cursors()->next_act_seq);
        cs.geom_key        = eng.geom_meta.key;
        cs.coverage_count  = 4u;
        cs.sem_bucket      = sem_b;
        cs.provenance      = PROV_OBSERVED;
        cs.salience        = 0.92f;
        vec_copy(cs.z_rep, z_base);
        vec_copy(cs.ctx_rep, z_base);
        cs.vel_out_rep[8]  = 0.90f;
        eng.d_cold_summaries()[0] = cs;
        eng.d_cold_buckets()[sem_b * S3_BUCKET_CAP + 0u] = 0u;

        eng.d_cursors()->hot_cursor  = 4u;
        eng.d_cursors()->cold_cursor = 1u;
        eng.rebuild_retained_dir_host();

        // Seed target frontier on node 0 with own_act as head_ref
        float v0[S3_DIM]{};
        v0[2] = 0.25f;
        uint32_t fi = eng.seed_frontier(FRONTIER_ACTIVE, 0u, z_base, v0, z_base, 10ULL,
                                        HotRef{0u, 2u, own_act.act_key});
        eng.d_frontiers()[fi].traj_key = own_act.traj_key;
        // Boost novelty/gain modulation so priority clearly separates from env_likelihood
        eng.d_regions()[0].mod_vec[0] = 2.2f;
        eng.d_regions()[0].mod_vec[5] = 0.8f;

        eng.ablation = abl;
        vec_copy(out_z0, eng.d_frontiers()[fi].z_head);
        eng.dispatch_tile_step(10ULL, fi, 0ULL, true, false);

        const PendingPredV3S& pp = eng.d_step_pred_out()[fi];
        vec_copy(out_h1, pp.z_hat_h1);
        vec_copy(out_h2, pp.z_hat_h2);
        out_env   = eng.d_frontiers()[fi].env_likelihood;
        out_prio  = eng.d_frontiers()[fi].priority;
        out_xtile = eng.read_stats().cross_tile_nearby_hits;
    };

    float base_h1[S3_DIM], base_h2[S3_DIM], z0[S3_DIM];
    float env_l = 0.0f, prio = 0.0f;
    uint64_t xtile = 0ULL;
    build_and_step(CausalAblationConfig{}, base_h1, base_h2, z0, env_l, prio, xtile);

    auto measure_abl = [&](CausalAblationConfig abl) -> float {
        float h1[S3_DIM], h2[S3_DIM], tz[S3_DIM], e = 0.0f, p = 0.0f;
        uint64_t xt = 0ULL;
        build_and_step(abl, h1, h2, tz, e, p, xt);
        return vec_dist(base_h1, h1);
    };

    CausalAblationConfig a_own{};     a_own.disable_own_hist = 1u;
    CausalAblationConfig a_near{};    a_near.disable_nearby_hist = 1u;
    CausalAblationConfig a_other{};   a_other.disable_other_traj_hist = 1u;
    CausalAblationConfig a_cold{};    a_cold.disable_cold_hist = 1u;
    CausalAblationConfig a_shuf{};    a_shuf.shuffle_hist_factors = 1u;

    out_m.l2_own     = measure_abl(a_own);
    out_m.l2_nearby  = measure_abl(a_near);
    out_m.l2_other   = measure_abl(a_other);
    out_m.l2_cold    = measure_abl(a_cold);
    out_m.l2_shuffle = measure_abl(a_shuf);
    out_m.cross_tile_hits = xtile;

    // Linear 2-step extrapolation baseline: normalize(2 * z_hat_h1 - z0)
    float lin_h2[S3_DIM];
    for (uint32_t d = 0; d < S3_DIM; ++d) lin_h2[d] = 2.0f * base_h1[d] - z0[d];
    vec_normalize(lin_h2);
    out_m.l2_h2_vs_linear = vec_dist(base_h2, lin_h2);
    out_m.env_vs_prio     = std::fabs(env_l - prio);

    r.passed = (out_m.l2_own > 1e-3f) &&
               (out_m.l2_nearby > 1e-3f) &&
               (out_m.l2_other > 1e-3f) &&
               (out_m.l2_cold > 1e-3f) &&
               (out_m.l2_shuffle > 1e-3f) &&
               (out_m.l2_h2_vs_linear > 1e-3f) &&
               (out_m.env_vs_prio > 0.10f) &&
               (out_m.cross_tile_hits >= 1ULL);

    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "own=%.4f near=%.4f other=%.4f cold=%.4f shuf=%.4f h2_nl=%.4f env_vs_prio=%.3f xtile=%llu",
                  out_m.l2_own, out_m.l2_nearby, out_m.l2_other, out_m.l2_cold,
                  out_m.l2_shuffle, out_m.l2_h2_vs_linear, out_m.env_vs_prio,
                  (unsigned long long)out_m.cross_tile_hits);
    r.detail = buf;
    return r;
}

// G05: Unmatched Prediction -> NODE_TENTATIVE Sprout -> NODE_MATURE Promotion
static GpuTestResult run_g05(MetalV3SContext* ctx) {
    GpuTestResult r{"G05", "unmatched_prediction_and_tentative_to_mature", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 64, 8, 64, 32, 505ULL);

    // Put all existing mature nodes near +e0, and launch frontier toward +e15 with tight threshold
    float z_e0[S3_DIM], z_far[S3_DIM], v_zero[S3_DIM]{};
    make_basis(z_e0, 0, 1.0f);
    make_basis(z_far, 15, 1.0f);
    for (uint32_t i = 0; i < eng.num_nodes; ++i) {
        if (eng.d_nodes()[i].maturity == NODE_MATURE) {
            vec_copy(eng.d_nodes()[i].z_proto, z_e0);
        }
    }
    for (uint32_t reg = 0; reg < S3_NUM_REGIONS; ++reg) {
        eng.d_regions()[reg].unmatched_thresh_sq = 0.08f;
    }

    uint32_t fi = eng.seed_frontier(FRONTIER_ACTIVE, S3_INVALID_SLOT, z_far, v_zero, z_far, 1ULL);
    eng.d_frontiers()[fi].tile_id = 0u;
    eng.dispatch_tile_step(1ULL, fi, 0ULL, true, false);

    PendingPredV3S pp1 = eng.d_step_pred_out()[fi];
    bool unmatched_ok = (pp1.committed == 1u && pp1.resolved_node_key == KEY_NONE);
    uint32_t sprouted_slot = eng.d_frontiers()[fi].cur_node_slot;
    bool tentative_ok = (sprouted_slot < eng.num_nodes &&
                         eng.d_nodes()[sprouted_slot].maturity == NODE_TENTATIVE);

    // Revisit the sprouted tentative node twice so useful_hits reaches >= 3 -> NODE_MATURE
    for (uint64_t t = 2; t <= 4; ++t) {
        eng.d_frontiers()[fi].energy = 1.0f;
        vec_copy(eng.d_frontiers()[fi].z_head, eng.d_nodes()[sprouted_slot].z_proto);
        vec_zero(eng.d_frontiers()[fi].vel_cur);
        eng.dispatch_tile_step(t, fi, 0ULL, true, false);
    }

    auto st = eng.read_stats();
    bool matured_ok = (sprouted_slot < eng.num_nodes &&
                       eng.d_nodes()[sprouted_slot].maturity == NODE_MATURE &&
                       st.nodes_matured >= 1u);

    r.passed = unmatched_ok && tentative_ok && matured_ok && st.unmatched_predictions >= 1u;
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "unmatched=%d tentative=%d matured=%d sprouted=%llu nodes_matured=%llu",
                  int(unmatched_ok), int(tentative_ok), int(matured_ok),
                  (unsigned long long)st.nodes_sprouted_tentative,
                  (unsigned long long)st.nodes_matured);
    r.detail = buf;
    return r;
}

// G06: One-Shot Delayed Grounding + Adversarial Rejection + FreezeMask
static GpuTestResult run_g06(MetalV3SContext* ctx) {
    GpuTestResult r{"G06", "delayed_grounding_one_shot_and_freeze_mask", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 64, 8, 64, 32, 606ULL);

    float v0[S3_DIM]{};
    v0[1] = 0.20f;
    uint32_t fi = eng.seed_frontier(FRONTIER_ACTIVE, 0u, eng.d_nodes()[0].z_proto, v0,
                                    eng.d_nodes()[0].z_proto, 10ULL);
    const uint64_t CORR_A = 777001ULL;
    const uint64_t CORR_B = 777002ULL;
    eng.dispatch_tile_step(10ULL, fi, CORR_A, true, false);
    PendingPredV3S p_a = eng.d_step_pred_out()[fi];

    // Commit a second prediction to test past-window expiration
    eng.dispatch_tile_step(12ULL, fi, CORR_B, true, false);
    PendingPredV3S p_b = eng.d_step_pred_out()[fi];

    float z_obs_valid[S3_DIM], z_obs_dup[S3_DIM];
    make_basis(z_obs_valid, 9, 1.0f);
    make_basis(z_obs_dup, 11, 1.0f);

    // 1. Wrong corr_id
    OrganPacketV3S p_wrong{};
    p_wrong.corr_id   = 999999ULL;
    p_wrong.geom_key  = eng.geom_meta.key;
    p_wrong.direction = 1u;
    p_wrong.obs_time  = p_a.expected_time;
    vec_copy(p_wrong.z_vec, z_obs_valid);

    // 2. Wrong geom_key
    OrganPacketV3S p_bad_geom = p_wrong;
    p_bad_geom.corr_id  = CORR_A;
    p_bad_geom.geom_key = {99u, 99u};

    // 3. Valid observation for CORR_A
    OrganPacketV3S p_valid{};
    p_valid.corr_id   = CORR_A;
    p_valid.geom_key  = eng.geom_meta.key;
    p_valid.direction = 1u;
    p_valid.obs_time  = p_a.expected_time;
    vec_copy(p_valid.z_vec, z_obs_valid);

    // 4. Duplicate observation for CORR_A (different vector — must NOT overwrite z_observed!)
    OrganPacketV3S p_dup = p_valid;
    vec_copy(p_dup.z_vec, z_obs_dup);

    // 5. Expired observation for CORR_B (far past accept_window)
    OrganPacketV3S p_exp{};
    p_exp.corr_id   = CORR_B;
    p_exp.geom_key  = eng.geom_meta.key;
    p_exp.direction = 1u;
    p_exp.obs_time  = p_b.expected_time + uint64_t(p_b.accept_window) + 50ULL;
    vec_copy(p_exp.z_vec, z_obs_valid);

    auto acc = eng.dispatch_grounding({p_wrong, p_bad_geom, p_valid, p_dup, p_exp});
    bool order_ok = (acc[0] == 0u && acc[1] == 0u && acc[2] == 1u && acc[3] == 0u && acc[4] == 0u);

    // Verify z_observed remained immutable (matches z_obs_valid, not z_obs_dup)
    bool z_immut = false;
    for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
        if (eng.d_pending_preds()[i].corr_id == CORR_A) {
            z_immut = (vec_dist(eng.d_pending_preds()[i].z_observed, z_obs_valid) < 1e-4f);
            break;
        }
    }

    // 6. Test wrong-horizon (h=3), wrong-prompt-profile, ambiguous legacy corr_id, and exact (target_pred_key, h=2)
    const uint64_t CORR_AMBIG = 777099ULL;
    eng.dispatch_tile_step(13ULL, fi, CORR_AMBIG, true, false);
    PendingPredV3S p_amb1 = eng.d_step_pred_out()[fi];
    eng.dispatch_tile_step(14ULL, fi, CORR_AMBIG, true, false);
    PendingPredV3S p_amb2 = eng.d_step_pred_out()[fi];

    OrganPacketV3S p_bad_h{};
    p_bad_h.target_pred_key     = p_amb1.pred_key;
    p_bad_h.target_horizon      = 3u; // invalid horizon!
    p_bad_h.prompt_profile_hash = eng.geom_meta.prompt_profile_hash;
    p_bad_h.geom_key            = eng.geom_meta.key;
    p_bad_h.direction           = 1u;
    p_bad_h.obs_time            = p_amb1.expected_time;
    vec_copy(p_bad_h.z_vec, z_obs_valid);

    OrganPacketV3S p_bad_prof = p_bad_h;
    p_bad_prof.target_horizon      = 1u;
    p_bad_prof.prompt_profile_hash = eng.geom_meta.prompt_profile_hash ^ 0x12345678u;

    OrganPacketV3S p_ambig_legacy{};
    p_ambig_legacy.corr_id             = CORR_AMBIG; // >1 committed entries share CORR_AMBIG!
    p_ambig_legacy.target_pred_key     = KEY_NONE;
    p_ambig_legacy.target_horizon      = 1u;
    p_ambig_legacy.prompt_profile_hash = eng.geom_meta.prompt_profile_hash;
    p_ambig_legacy.geom_key            = eng.geom_meta.key;
    p_ambig_legacy.direction           = 1u;
    p_ambig_legacy.obs_time            = p_amb1.expected_time;
    vec_copy(p_ambig_legacy.z_vec, z_obs_valid);

    OrganPacketV3S p_exact_h2{};
    p_exact_h2.target_pred_key     = p_amb2.pred_key;
    p_exact_h2.target_horizon      = 2u; // exact h2 grounding!
    p_exact_h2.prompt_profile_hash = eng.geom_meta.prompt_profile_hash;
    p_exact_h2.geom_key            = eng.geom_meta.key;
    p_exact_h2.direction           = 1u;
    p_exact_h2.obs_time            = p_amb2.expected_time;
    vec_copy(p_exact_h2.z_vec, p_amb2.z_hat_h2);

    auto acc_ext = eng.dispatch_grounding({p_bad_h, p_bad_prof, p_ambig_legacy, p_exact_h2});
    bool ext_ok = (acc_ext[0] == 0u && acc_ext[1] == 0u && acc_ext[2] == 0u && acc_ext[3] == 1u);
    bool h2_err_ok = false;
    for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
        if (eng.d_pending_preds()[i].pred_key == p_amb2.pred_key) {
            h2_err_ok = (eng.d_pending_preds()[i].lifecycle == PEND_GROUNDED &&
                         eng.d_pending_preds()[i].pred_err_l2 < 1e-4f);
            break;
        }
    }

    // 7. Test FREEZE_GEOM | FREEZE_EDGES on a fresh grounded prediction
    ControlDeltaV3S frz{};
    frz.op            = SCTRL_SET_FREEZE;
    frz.target_region = 0xFFFFFFFFu;
    frz.mask_or_flag  = FREEZE_GEOM | FREEZE_EDGES;
    eng.dispatch_control(frz);

    const uint64_t CORR_C = 777003ULL;
    eng.dispatch_tile_step(15ULL, fi, CORR_C, true, false);
    PendingPredV3S p_c = eng.d_step_pred_out()[fi];

    uint32_t c_nslot = S3_INVALID_SLOT;
    for (uint32_t i = 0; i < eng.num_nodes; ++i) {
        if (eng.d_nodes()[i].node_key == p_c.resolved_node_key) { c_nslot = i; break; }
    }
    float before_z[S3_DIM]{}, before_dz[S3_DIM]{};
    if (c_nslot != S3_INVALID_SLOT) {
        vec_copy(before_z, eng.d_nodes()[c_nslot].z_proto);
        vec_copy(before_dz, eng.d_nodes()[c_nslot].edges[0].delta_z);
    }
    OrganPacketV3S p_frz{};
    p_frz.target_pred_key     = p_c.pred_key;
    p_frz.target_horizon      = 1u;
    p_frz.prompt_profile_hash = eng.geom_meta.prompt_profile_hash;
    p_frz.geom_key            = eng.geom_meta.key;
    p_frz.direction           = 1u;
    p_frz.obs_time            = p_c.expected_time;
    vec_copy(p_frz.z_vec, z_obs_dup);
    auto acc_frz = eng.dispatch_grounding({p_frz});
    bool freeze_ok = (acc_frz[0] == 1u);
    if (c_nslot != S3_INVALID_SLOT) {
        freeze_ok = freeze_ok &&
                    (vec_dist(before_z, eng.d_nodes()[c_nslot].z_proto) < 1e-6f) &&
                    (vec_dist(before_dz, eng.d_nodes()[c_nslot].edges[0].delta_z) < 1e-6f);
    }

    auto st = eng.read_stats();
    r.passed = order_ok && z_immut && ext_ok && h2_err_ok && freeze_ok &&
               st.outcomes_grounded == 3u &&
               st.evid_rejected_wrong >= 5u &&
               st.evid_rejected_dup >= 1u &&
               st.evid_rejected_expired >= 1u;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "grounded=%llu rej(wrong=%llu,dup=%llu,exp=%llu) ext_ok=%d h2_err=%d z_immut=%d freeze_ok=%d",
                  (unsigned long long)st.outcomes_grounded,
                  (unsigned long long)st.evid_rejected_wrong,
                  (unsigned long long)st.evid_rejected_dup,
                  (unsigned long long)st.evid_rejected_expired,
                  int(ext_ok), int(h2_err_ok), int(z_immut), int(freeze_ok));
    r.detail = buf;
    return r;
}

// G07: Endogenous Silence — Zero Fabricated Ground Truth
static GpuTestResult run_g07(MetalV3SContext* ctx) {
    GpuTestResult r{"G07", "endogenous_silence_zero_fabricated_truth", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 128, 16, 64, 32, 707ULL);

    float v0[S3_DIM]{};
    v0[2] = 0.25f;
    for (uint32_t i = 0; i < 4u; ++i) {
        eng.seed_frontier(FRONTIER_ACTIVE, i * 2u, eng.d_nodes()[i * 2u].z_proto, v0,
                          eng.d_nodes()[i * 2u].z_proto, 1ULL);
    }
    for (uint64_t t = 1; t <= 24; ++t) {
        eng.dispatch_tile_step(t, 0xFFFFFFFFu, 0ULL, false, true);
    }

    auto st = eng.read_stats();
    uint32_t expired_cnt = 0u;
    bool no_fake_err = true;
    for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
        const auto& p = eng.d_pending_preds()[i];
        if (p.committed == 1u) {
            if (p.grounded != 0u || p.pred_err_l2 != 0.0f) no_fake_err = false;
            if (p.expired == 1u) expired_cnt++;
        }
    }

    r.passed = (st.silence_transitions > 0u) && (st.outcomes_grounded == 0u) &&
               no_fake_err && (expired_cnt > 0u) && (st.finite_ok == 1u);
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "silence_trans=%llu grounded=%llu expired_preds=%u no_fake_err=%d",
                  (unsigned long long)st.silence_transitions,
                  (unsigned long long)st.outcomes_grounded,
                  expired_cnt, int(no_fake_err));
    r.detail = buf;
    return r;
}

// G08: Decoupled Timing, Independent Weak Branch & True 2-Parent DAG Convergence
static GpuTestResult run_g08(MetalV3SContext* ctx) {
    GpuTestResult r{"G08", "decoupled_timing_weak_branch_and_dag_convergence", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 128, 16, 128, 64, 808ULL);

    // Two frontiers in regions 0 and 1 with distinct decoupled cadence_dt, identical tau_sens/omega_phase
    float z_same[S3_DIM], v_zero[S3_DIM]{};
    make_basis(z_same, 3, 1.0f);
    vec_copy(eng.d_nodes()[0].z_proto, z_same);
    vec_copy(eng.d_nodes()[1].z_proto, z_same);
    eng.d_nodes()[0].region_id = 0u;
    eng.d_nodes()[1].region_id = 1u;

    uint32_t f0 = eng.seed_frontier(FRONTIER_ACTIVE, 0u, z_same, v_zero, z_same, 1ULL);
    uint32_t f1 = eng.seed_frontier(FRONTIER_ACTIVE, 1u, z_same, v_zero, z_same, 1ULL);

    ControlDeltaV3S t0{};
    t0.op = SCTRL_SET_TIMING; t0.target_region = 0u;
    t0.values[0] = 1.0f; t0.values[1] = 0.50f; t0.values[2] = 0.30f;
    eng.dispatch_control(t0);

    ControlDeltaV3S t1{};
    t1.op = SCTRL_SET_TIMING; t1.target_region = 1u;
    t1.values[0] = 4.0f; t1.values[1] = 0.50f; t1.values[2] = 0.30f;
    eng.dispatch_control(t1);

    // Boost fork_bias so FRONTIER_WEAK spawns cleanly
    ControlDeltaV3S mod{};
    mod.op = SCTRL_SET_MODULATION; mod.target_region = 0xFFFFFFFFu;
    mod.values[0] = 1.0f; mod.values[1] = 0.1f; mod.values[2] = 1.0f;
    mod.values[3] = 1.0f; mod.values[4] = 1.5f; mod.values[5] = 0.3f;
    eng.dispatch_control(mod);

    for (uint64_t t = 1; t <= 16; ++t) {
        eng.dispatch_tile_step(t, 0xFFFFFFFFu, 0ULL, false, false);
    }

    uint32_t steps_fast = eng.d_frontiers()[f0].steps_done;
    uint32_t steps_slow = eng.d_frontiers()[f1].steps_done;
    bool timing_ok = (steps_fast > steps_slow) &&
                     (std::fabs(eng.d_frontiers()[f0].tau_sens - eng.d_frontiers()[f1].tau_sens) < 1e-5f) &&
                     (std::fabs(eng.d_frontiers()[f0].omega_phase - eng.d_frontiers()[f1].omega_phase) < 1e-5f);

    // Check for true 2-parent DAG convergence record in hot ring
    bool true_dag_conv = false;
    for (uint32_t i = 0; i < eng.hot_act_cap; ++i) {
        const auto& a = eng.d_hot_acts()[i];
        if (a.act_key != KEY_NONE && (a.provenance & PROV_CONVERGENCE) != 0u &&
            a.parent_a != KEY_NONE && a.parent_b != KEY_NONE && a.parent_a != a.parent_b) {
            true_dag_conv = true;
            break;
        }
    }

    // Control: when disable_other_traj_hist=1, Source 4 cannot contribute from head_snaps -> ZERO parent_b!
    ContinuumV3SMetalEngine ctrl;
    ctrl.init(ctx, 128, 16, 128, 64, 808ULL);
    vec_copy(ctrl.d_nodes()[0].z_proto, z_same);
    vec_copy(ctrl.d_nodes()[1].z_proto, z_same);
    ctrl.d_nodes()[0].region_id = 0u;
    ctrl.d_nodes()[1].region_id = 1u;
    ctrl.seed_frontier(FRONTIER_ACTIVE, 0u, z_same, v_zero, z_same, 1ULL);
    ctrl.seed_frontier(FRONTIER_ACTIVE, 1u, z_same, v_zero, z_same, 1ULL);
    ctrl.dispatch_control(t0);
    ctrl.dispatch_control(t1);
    ctrl.ablation.disable_other_traj_hist = 1u;
    for (uint64_t t = 1; t <= 8; ++t) {
        ctrl.dispatch_tile_step(t, 0xFFFFFFFFu, 0ULL, false, false);
    }
    bool causal_only_ok = (ctrl.read_stats().convergences_created == 0u);
    for (uint32_t i = 0; i < ctrl.hot_act_cap; ++i) {
        if (ctrl.d_hot_acts()[i].act_key != KEY_NONE && ctrl.d_hot_acts()[i].parent_b != KEY_NONE) {
            causal_only_ok = false;
            break;
        }
    }

    auto st = eng.read_stats();
    r.passed = timing_ok && (st.weak_branches_spawned >= 1u) && true_dag_conv &&
               (st.convergences_created >= 1u) && causal_only_ok;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "steps(fast=%u,slow=%u) weak_spawned=%llu conv=%llu true_2parent=%d causal_only=%d",
                  steps_fast, steps_slow,
                  (unsigned long long)st.weak_branches_spawned,
                  (unsigned long long)st.convergences_created,
                  int(true_dag_conv), int(causal_only_ok));
    r.detail = buf;
    return r;
}

// G09: Read-Only Retrospective Reactivation & Prune/Remap orig_node_key Immutability
static GpuTestResult run_g09(MetalV3SContext* ctx) {
    GpuTestResult r{"G09", "retrospective_reactivation_and_prune_immutability", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 64, 16, 64, 32, 909ULL);

    float z0[S3_DIM], v0[S3_DIM]{};
    make_basis(z0, 0, 1.0f);
    vec_copy(eng.d_nodes()[0].z_proto, z0);
    eng.index_node_host(0);

    uint32_t fi = eng.seed_frontier(FRONTIER_ACTIVE, 0u, z0, v0, z0, 10ULL);
    const uint64_t CORR_RETRO = 909001ULL;
    eng.dispatch_tile_step(10ULL, fi, CORR_RETRO, true, false);
    PendingPredV3S pp = eng.d_step_pred_out()[fi];

    // Snapshot original ActRecord before contradiction grounding
    uint32_t src_slot = eng.d_frontiers()[fi].head_ref.slot;
    ActRecordV3S before_act = eng.d_hot_acts()[src_slot];

    // Deliver strongly contradicting observation (orthogonal vector -> pred_err_l2 ~ 1.41 > retro_thresh)
    float z_contra[S3_DIM];
    make_basis(z_contra, 20, 1.0f);
    OrganPacketV3S gp{};
    gp.corr_id   = CORR_RETRO;
    gp.geom_key  = eng.geom_meta.key;
    gp.direction = 1u;
    gp.obs_time  = pp.expected_time;
    vec_copy(gp.z_vec, z_contra);
    auto acc = eng.dispatch_grounding({gp});

    // Verify original ActRecord was NOT mutated
    bool act_unchanged = (std::memcmp(&before_act, &eng.d_hot_acts()[src_slot], sizeof(ActRecordV3S)) == 0);

    // Prune node 0 -> remap to node 1 on GPU
    NodeKey old_node_key = eng.d_nodes()[0].node_key;
    NodeKey new_node_key = eng.d_nodes()[1].node_key;
    bool pruned_ok = eng.dispatch_prune_remap(0u, 1u, 20ULL);

    bool remap_ok = (eng.d_nodes()[0].maturity == NODE_PRUNED) &&
                    (eng.d_nodes()[0].remap_target_key == new_node_key) &&
                    (eng.d_cursors()->remap_count >= 1u) &&
                    (eng.d_remaps()[0].old_key == old_node_key && eng.d_remaps()[0].new_key == new_node_key);

    // Historical ActRecord::orig_node_key must remain strictly immutable!
    bool orig_key_immut = (eng.d_hot_acts()[src_slot].orig_node_key == before_act.orig_node_key);

    auto st = eng.read_stats();
    r.passed = (acc[0] == 1u) && (st.retro_branches_created >= 1u) && act_unchanged &&
               pruned_ok && remap_ok && orig_key_immut;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "retro=%llu act_unchanged=%d pruned=%d remap=%d orig_key_immut=%d",
                  (unsigned long long)st.retro_branches_created,
                  int(act_unchanged), int(pruned_ok), int(remap_ok), int(orig_key_immut));
    r.detail = buf;
    return r;
}

// G10: 6D Modulation & Design D MicroProgram Verification / Swap / Freeze
static GpuTestResult run_g10(MetalV3SContext* ctx) {
    GpuTestResult r{"G10", "modulation_6d_and_microprogram_verify", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 64, 8, 64, 32, 1010ULL);

    float v0[S3_DIM]{};
    v0[0] = 0.2f;
    uint32_t fi = eng.seed_frontier(FRONTIER_ACTIVE, 0u, eng.d_nodes()[0].z_proto, v0,
                                    eng.d_nodes()[0].z_proto, 1ULL);
    eng.dispatch_tile_step(1ULL, fi, 0ULL, true, false);
    float prio_before = eng.d_frontiers()[fi].priority;

    // 1. Apply 6D modulation on GPU
    ControlDeltaV3S mdelta{};
    mdelta.op            = SCTRL_SET_MODULATION;
    mdelta.target_region = 0xFFFFFFFFu;
    mdelta.values[0] = 3.0f; // gain
    mdelta.values[1] = 0.0f; // inhibit
    mdelta.values[2] = 2.0f; // tempo
    mdelta.values[3] = 1.5f; // lr_scale
    mdelta.values[4] = 0.1f; // fork_bias
    mdelta.values[5] = 1.2f; // novelty_bias
    bool mod_ok = eng.dispatch_control(mdelta);

    eng.dispatch_tile_step(2ULL, fi, 0ULL, true, false);
    float prio_after = eng.d_frontiers()[fi].priority;
    bool mod_effect = (prio_after > prio_before + 0.3f);

    // 2. Submit INVALID MicroProgramV3S (bad opcode + out-of-range lr_mult) -> must reject!
    ControlDeltaV3S bad_swap{};
    bad_swap.op            = SCTRL_SWAP_PROGRAM;
    bad_swap.target_region = 0xFFFFFFFFu;
    bad_swap.custom_prog   = make_default_program_s3(5u, 2u);
    bad_swap.custom_prog.code[0].opcode = 99u;
    bad_swap.custom_prog.lr_mult = 50.0f;
    bool bad_rejected = !eng.dispatch_control(bad_swap);

    // 3. Submit VALID custom MicroProgramV3S (prog_id=5, law_version=2) -> must accept & execute!
    ControlDeltaV3S good_swap{};
    good_swap.op            = SCTRL_SWAP_PROGRAM;
    good_swap.target_region = 0xFFFFFFFFu;
    good_swap.custom_prog   = make_default_program_s3(5u, 2u);
    good_swap.custom_prog.prog_id = 5u;
    good_swap.custom_prog.program_hash = hash_program_s3(good_swap.custom_prog);
    bool good_accepted = eng.dispatch_control(good_swap);

    eng.dispatch_tile_step(3ULL, fi, 0ULL, true, false);

    // 4. FREEZE_LAWS blocks subsequent program swap
    ControlDeltaV3S frz{};
    frz.op = SCTRL_SET_FREEZE; frz.target_region = 0u; frz.mask_or_flag = FREEZE_LAWS;
    eng.dispatch_control(frz);
    ControlDeltaV3S blocked_swap = good_swap;
    blocked_swap.target_region = 0u;
    blocked_swap.custom_prog.law_version = 3u;
    bool freeze_law_ok = !eng.dispatch_control(blocked_swap);

    auto st = eng.read_stats();
    r.passed = mod_ok && mod_effect && bad_rejected && good_accepted && freeze_law_ok &&
               st.custom_prog_execs >= 1u && st.invalid_prog_rejected >= 2u && st.law_version == 2u;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "prio(%.2f->%.2f) bad_rej=%d good_acc=%d frz_law=%d custom_execs=%llu inv_rej=%llu",
                  prio_before, prio_after, int(bad_rejected), int(good_accepted), int(freeze_law_ok),
                  (unsigned long long)st.custom_prog_execs,
                  (unsigned long long)st.invalid_prog_rejected);
    r.detail = buf;
    return r;
}

// G11: Coherent-Cut SC19V4S Checkpoint Save/Restore + Malformed Rejection
static GpuTestResult run_g11(
    MetalV3SContext* ctx,
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip,
    const std::string& ckpt_path)
{
    GpuTestResult r{"G11", "coherent_cut_sc19v4s_checkpoint_and_malformed_reject", false, ""};
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 256, 16, 64, 32, 1111ULL, eg2, clip);

    float v0[S3_DIM]{};
    v0[1] = 0.2f;
    uint32_t fi = eng.seed_frontier(FRONTIER_ACTIVE, 0u, eng.d_nodes()[0].z_proto, v0,
                                    eng.d_nodes()[0].z_proto, 1ULL);
    const uint64_t CORR_CKPT = 111101ULL;
    for (uint64_t t = 1; t <= 4; ++t) {
        eng.dispatch_tile_step(t, fi, (t == 4) ? CORR_CKPT : 0ULL, true, false);
    }
    PendingPredV3S saved_pp = eng.d_step_pred_out()[fi];
    auto st_before = eng.read_stats();

    // Ensure non-zero distinctive fp16 fine-tail dims 32..255 exist to test exact bit-level preservation
    if (!eng.has_fine_geom) {
        _Float16* zf = eng.d_node_z_fine();
        for (uint32_t i = 0; i < eng.num_nodes; ++i) {
            for (uint32_t c = S3_DIM; c < S3_FINE_DIM; ++c) {
                zf[size_t(i) * S3_FINE_DIM + c] = _Float16(0.01f * float(((i + c) % 31u) + 1u));
            }
        }
    }
    std::vector<uint16_t> fine_before(size_t(eng.num_nodes) * S3_FINE_DIM);
    std::memcpy(fine_before.data(), eng.d_node_z_fine(), fine_before.size() * sizeof(uint16_t));
    double tail_energy = 0.0;
    for (uint32_t i = 0; i < std::min(eng.num_nodes, 32u); ++i) {
        for (uint32_t c = S3_DIM; c < S3_FINE_DIM; ++c) {
            float v = float(eng.d_node_z_fine()[size_t(i) * S3_FINE_DIM + c]);
            tail_energy += double(v) * double(v);
        }
    }

    bool save_ok = eng.save_sc19v4s(ckpt_path);

    ContinuumV3SMetalEngine restored;
    bool load_ok = restored.load_sc19v4s(ctx, ckpt_path, eng.has_fine_geom);
    auto st_after = restored.read_stats();
    bool fine_exact = load_ok && (tail_energy > 1e-4) &&
                      (std::memcmp(fine_before.data(), restored.d_node_z_fine(),
                                   fine_before.size() * sizeof(uint16_t)) == 0);
    bool match_ok = load_ok && fine_exact &&
                    (restored.num_nodes == eng.num_nodes) &&
                    (restored.world_cursor == eng.world_cursor) &&
                    (st_after.useful_transitions == st_before.useful_transitions) &&
                    (st_after.predictions_committed == st_before.predictions_committed);

    // Post-restore GPU grounding must succeed on the restored pending prediction!
    OrganPacketV3S gp{};
    gp.target_pred_key     = saved_pp.pred_key;
    gp.target_horizon      = 1u;
    gp.prompt_profile_hash = restored.geom_meta.prompt_profile_hash;
    gp.geom_key            = restored.geom_meta.key;
    gp.direction           = 1u;
    gp.obs_time            = saved_pp.expected_time;
    vec_copy(gp.z_vec, saved_pp.z_hat_h1);
    auto acc = restored.dispatch_grounding({gp});
    bool post_ground_ok = (acc[0] == 1u);

    // Adversarial malformed checkpoint tests: (1) corrupted byte, (2) truncated, (3) bad magic, (4) coarse-only rejected when fine required
    std::ifstream in(ckpt_path, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    auto write_bytes = [](const std::string& p, const uint8_t* data, size_t len) {
        std::ofstream o(p, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(data), std::streamsize(len));
    };

    bool rej_corrupt = false, rej_trunc = false, rej_magic = false, rej_coarse = false;
    if (raw.size() > sizeof(Sc19V4SHeader) + 32) {
        auto corrupt = raw;
        corrupt[sizeof(Sc19V4SHeader) + 17] ^= 0x5Au;
        write_bytes("/tmp/so19_v3s_metal_bad_corrupt.sc19v4s", corrupt.data(), corrupt.size());
        ContinuumV3SMetalEngine e1;
        rej_corrupt = !e1.load_sc19v4s(ctx, "/tmp/so19_v3s_metal_bad_corrupt.sc19v4s");

        write_bytes("/tmp/so19_v3s_metal_bad_trunc.sc19v4s", raw.data(), raw.size() - 64);
        ContinuumV3SMetalEngine e2;
        rej_trunc = !e2.load_sc19v4s(ctx, "/tmp/so19_v3s_metal_bad_trunc.sc19v4s");

        auto badm = raw;
        badm[0] ^= 0xFFu;
        write_bytes("/tmp/so19_v3s_metal_bad_magic.sc19v4s", badm.data(), badm.size());
        ContinuumV3SMetalEngine e3;
        rej_magic = !e3.load_sc19v4s(ctx, "/tmp/so19_v3s_metal_bad_magic.sc19v4s");

        // Coarse-only header (fine_dim=0, stripped fine bytes, valid hash) rejected when require_fine=true
        Sc19V4SHeader chdr{};
        std::memcpy(&chdr, raw.data(), sizeof(chdr));
        uint64_t strip = chdr.fine_sec.node_bytes + chdr.fine_sec.frontier_bytes + chdr.fine_sec.anchor_bytes;
        if (strip > 0ULL && chdr.payload_bytes >= strip) {
            size_t new_plen = size_t(chdr.payload_bytes - strip);
            chdr.fine_sec = FineStateSection{0u, 0u, 0ULL, 0ULL, 0ULL};
            chdr.payload_bytes = uint64_t(new_plen);
            const uint8_t* pdata = raw.data() + sizeof(Sc19V4SHeader);
            chdr.payload_fnv1a64 = ContinuumV3SMetalEngine::compute_sc19v4s_hash(chdr, pdata, new_plen);
            std::vector<uint8_t> cfile(sizeof(chdr) + new_plen);
            std::memcpy(cfile.data(), &chdr, sizeof(chdr));
            std::memcpy(cfile.data() + sizeof(chdr), pdata, new_plen);
            write_bytes("/tmp/so19_v3s_metal_bad_coarse.sc19v4s", cfile.data(), cfile.size());
            ContinuumV3SMetalEngine e4;
            rej_coarse = !e4.load_sc19v4s(ctx, "/tmp/so19_v3s_metal_bad_coarse.sc19v4s", true);
        }
    }

    r.passed = save_ok && match_ok && fine_exact && post_ground_ok &&
               rej_corrupt && rej_trunc && rej_magic && rej_coarse;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "save=%d match=%d fine_exact=%d post_ground=%d rej(corrupt=%d,trunc=%d,magic=%d,coarse=%d)",
                  int(save_ok), int(match_ok), int(fine_exact), int(post_ground_ok),
                  int(rej_corrupt), int(rej_trunc), int(rej_magic), int(rej_coarse));
    r.detail = buf;
    return r;
}

// G12: Dynamic Directory >16K Scale, Retire/Wrap/Restore Rebuild, Protected-Full Safe Deferral & PendingSourceAnchor
static GpuTestResult run_g12(MetalV3SContext* ctx) {
    GpuTestResult r{"G12", "G12_dir_scale_and_protected_full", false, ""};

    // (a) hot_act_cap = 20480 (dir_cap = 65536), insert >= 18,000 (>16K!) distinct activations,
    //     verify 100% lookup after insert, retire, wrap, AND SC19V4S restore rebuild!
    ContinuumV3SMetalEngine eng;
    eng.init(ctx, 256, 64, 20480, 1024, 1212ULL);
    bool dir_cap_ok = (eng.dir_cap == 65536u);

    float vel[S3_DIM]{};
    vel[1] = 0.22f; vel[2] = -0.11f;
    for (uint32_t i = 0u; i < 64u; ++i) {
        uint32_t nslot = (i * 3u) % 200u;
        eng.seed_frontier(FRONTIER_ACTIVE, nslot, eng.d_nodes()[nslot].z_proto, vel,
                          eng.d_nodes()[nslot].z_proto, 1ULL);
    }

    // 285 waves * 64 frontiers = 18,240 distinct activations (>18,000 and >16,384!)
    uint64_t tick = 1ULL;
    for (uint32_t w = 0u; w < 285u; ++w) {
        for (uint32_t fi = 0u; fi < 64u; ++fi) {
            eng.d_frontiers()[fi].energy = 1.0f;
            eng.d_frontiers()[fi].status = FRONTIER_ACTIVE;
        }
        eng.dispatch_tile_step(tick++, 0xFFFFFFFFu, 0ULL, true, true);
    }

    auto verify_all_retained = [&](const ContinuumV3SMetalEngine& e, uint32_t& out_hot_cnt) -> bool {
        out_hot_cnt = 0u;
        uint32_t s = 0u, g = 0u, t = 0u;
        const ActRecordV3S* ha = e.d_hot_acts();
        for (uint32_t i = 0u; i < e.hot_act_cap; ++i) {
            if (ha[i].act_key != KEY_NONE && ha[i].pub_state == 1u) {
                ++out_hot_cnt;
                if (!e.dir_lookup_host(ha[i].act_key, s, g, t)) return false;
            }
        }
        const ActRecordV3S* pr = e.d_protected_rare();
        for (uint32_t i = 0u; i < S3_MAX_PROTECTED; ++i) {
            if (pr[i].act_key != KEY_NONE && pr[i].pub_state == 1u) {
                if (!e.dir_lookup_host(pr[i].act_key, s, g, t)) return false;
            }
        }
        const ColdSummaryV3S* cs = e.d_cold_summaries();
        for (uint32_t i = 0u; i < e.cold_cap; ++i) {
            if (cs[i].summary_key != KEY_NONE && cs[i].rep_act_key != KEY_NONE) {
                if (!e.dir_lookup_host(cs[i].rep_act_key, s, g, t)) return false;
            }
        }
        return true;
    };

    uint32_t hot_after_insert = 0u;
    bool insert_18k_ok = verify_all_retained(eng, hot_after_insert) &&
                         (hot_after_insert >= 18000u) &&
                         (eng.read_dir_overflow() == 0ULL);

    // Wrap & retire past 20,480 hot ring capacity (+80 waves = +5,120 writes -> total > 23,360)
    for (uint32_t w = 0u; w < 80u; ++w) {
        for (uint32_t fi = 0u; fi < 64u; ++fi) {
            eng.d_frontiers()[fi].energy = 1.0f;
            eng.d_frontiers()[fi].status = FRONTIER_ACTIVE;
        }
        eng.dispatch_tile_step(tick++, 0xFFFFFFFFu, 0ULL, true, true);
    }

    uint32_t hot_after_wrap = 0u;
    bool wrap_ok = verify_all_retained(eng, hot_after_wrap) &&
                   (hot_after_wrap == eng.hot_act_cap) &&
                   (eng.read_dir_overflow() == 0ULL);

    // Save & restore SC19V4S and verify rebuild_retained_dir_host + GPU probe
    const std::string g12_ckpt = "/tmp/so19_v3s_metal_g12.sc19v4s";
    bool save_ok = eng.save_sc19v4s(g12_ckpt);
    ContinuumV3SMetalEngine restored;
    bool load_ok = save_ok && restored.load_sc19v4s(ctx, g12_ckpt, false);
    uint32_t hot_after_restore = 0u;
    bool restore_dir_ok = load_ok && (restored.dir_cap == 65536u) &&
                          verify_all_retained(restored, hot_after_restore) &&
                          (hot_after_restore == eng.hot_act_cap);

    // GPU probe 16 spread-out keys after restore
    bool gpu_probe_ok = restore_dir_ok;
    if (gpu_probe_ok) {
        std::vector<HotRef> probes;
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint32_t slot = (k * 1277u) % restored.hot_act_cap;
            const auto& rec = restored.d_hot_acts()[slot];
            probes.push_back(HotRef{S3_INVALID_SLOT, 0u, rec.act_key});
        }
        auto pres = restored.dispatch_resolve_probes(probes);
        for (uint32_t k = 0u; k < 16u; ++k) {
            if (pres[k].status != RESOLVE_EXACT || pres[k].resolved_key != probes[k].expected_key) {
                gpu_probe_ok = false;
                break;
            }
        }
    }

    // (b) Fill all 512 protected_rare slots with PROV_PINNED_RARE, attempt to overwrite another
    //     pinned hot record -> verify evac_deferred > 0 and old pinned record is intact,
    //     AND verify a PEND_COMMITTED prediction retains its PendingSourceAnchor across hot-ring wrap!
    ContinuumV3SMetalEngine eng2;
    eng2.init(ctx, 64, 8, 32, 32, 1213ULL);

    ActRecordV3S* pr2 = eng2.d_protected_rare();
    for (uint32_t i = 0u; i < S3_MAX_PROTECTED; ++i) {
        pr2[i] = ActRecordV3S{};
        pr2[i].act_key       = eng2.alloc_host_init_key(eng2.d_cursors()->next_act_seq);
        pr2[i].orig_geom_key = eng2.geom_meta.key;
        pr2[i].gen           = 1u;
        pr2[i].pub_state     = 1u;
        pr2[i].provenance    = PROV_OBSERVED | PROV_PINNED_RARE;
        pr2[i].salience      = 0.99f;
        pr2[i].z_visit[i % S3_DIM] = 1.0f;
    }

    ActRecordV3S& pinned_hot = eng2.d_hot_acts()[0];
    pinned_hot = ActRecordV3S{};
    pinned_hot.act_key       = eng2.alloc_host_init_key(eng2.d_cursors()->next_act_seq);
    pinned_hot.orig_geom_key = eng2.geom_meta.key;
    pinned_hot.gen           = 3u;
    pinned_hot.pub_state     = 1u;
    pinned_hot.provenance    = PROV_OBSERVED | PROV_PINNED_RARE;
    pinned_hot.salience      = 0.99f;
    pinned_hot.z_visit[7]    = 1.0f;
    const ActKey pinned_hot_key = pinned_hot.act_key;

    bool rb2_ok = eng2.rebuild_retained_dir_host();
    eng2.d_cursors()->hot_cursor = 0u; // force next publish_act_dev to target slot 0!

    float z0[S3_DIM], v0[S3_DIM]{};
    make_basis(z0, 0, 1.0f);
    v0[1] = 0.2f;
    uint32_t fi = eng2.seed_frontier(FRONTIER_ACTIVE, 0u, z0, v0, z0, 1ULL);
    // Step 1 targets hot_acts[0] -> must fail evacuation, defer, and preserve pinned_hot!
    eng2.dispatch_tile_step(1ULL, fi, 0ULL, true, false);

    uint64_t evac_def = eng2.read_evac_deferred();
    bool pinned_intact = (evac_def > 0ULL) &&
                         (eng2.d_hot_acts()[0].act_key == pinned_hot_key) &&
                         (eng2.d_hot_acts()[0].gen == 3u) &&
                         (eng2.d_hot_acts()[0].pub_state == 1u);
    auto pin_probe = eng2.dispatch_resolve_probes({HotRef{0u, 3u, pinned_hot_key}});
    pinned_intact = pinned_intact && (pin_probe[0].status == RESOLVE_EXACT &&
                                      pin_probe[0].resolved_key == pinned_hot_key);

    // Step 2 targets hot_acts[1] -> publishes normally and commits PendingPredV3S + PendingSourceAnchor!
    eng2.d_frontiers()[fi].energy = 1.0f;
    eng2.dispatch_tile_step(2ULL, fi, 121201ULL, true, false);
    PendingPredV3S pp = eng2.d_step_pred_out()[fi];
    bool pp_committed = (pp.lifecycle == PEND_COMMITTED && pp.source_act_key != KEY_NONE);

    // Wrap the 32-slot hot ring 40 times while protected_rare is 100% full of PROV_PINNED_RARE
    // (silence_mode=false so pp remains PEND_COMMITTED and its source_act_key is evicted from hot_acts!)
    for (uint64_t t = 3ULL; t <= 42ULL; ++t) {
        eng2.d_frontiers()[fi].energy = 1.0f;
        eng2.dispatch_tile_step(t, fi, 0ULL, true, false);
    }

    // Probe pp.source_act_key on GPU via PendingSourceAnchor fallback -> must STILL resolve EXACT!
    auto anc_probe = eng2.dispatch_resolve_probes({HotRef{S3_INVALID_SLOT, 0u, pp.source_act_key}});
    bool anchor_retained = pp_committed &&
                           (anc_probe[0].status == RESOLVE_EXACT) &&
                           (anc_probe[0].resolved_key == pp.source_act_key);

    // Also verify SC19V4S persists PendingSourceAnchor cleanly
    const std::string g12b_ckpt = "/tmp/so19_v3s_metal_g12b.sc19v4s";
    ContinuumV3SMetalEngine eng2_restored;
    bool anc_ckpt_ok = eng2.save_sc19v4s(g12b_ckpt) && eng2_restored.load_sc19v4s(ctx, g12b_ckpt, false);
    if (anc_ckpt_ok) {
        auto anc_probe2 = eng2_restored.dispatch_resolve_probes({HotRef{S3_INVALID_SLOT, 0u, pp.source_act_key}});
        anc_ckpt_ok = (anc_probe2[0].status == RESOLVE_EXACT &&
                       anc_probe2[0].resolved_key == pp.source_act_key);
    }

    r.passed = dir_cap_ok && insert_18k_ok && wrap_ok && restore_dir_ok && gpu_probe_ok &&
               rb2_ok && pinned_intact && anchor_retained && anc_ckpt_ok;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "dir_cap=%u ins18k=%u(%d) wrap=%u(%d) restore=%d gpu_probe=%d evac_def=%llu pinned=%d anchor=%d anc_ckpt=%d",
                  eng.dir_cap, hot_after_insert, int(insert_18k_ok), hot_after_wrap, int(wrap_ok),
                  int(restore_dir_ok), int(gpu_probe_ok), (unsigned long long)evac_def,
                  int(pinned_intact), int(anchor_retained), int(anc_ckpt_ok));
    r.detail = buf;
    return r;
}

// ============================================================================
// Short Resident Metal Smoke Mode (--mode smoke, No Fabricated Truth / Top-Ups)
// ============================================================================
static int run_smoke_mode(
    MetalV3SContext* ctx,
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip,
    uint32_t num_nodes,
    uint32_t num_frontiers,
    double smoke_sec,
    const std::string& ckpt_path)
{
    uint32_t hot_cap  = std::max(2048u, num_frontiers * 4u);
    uint32_t cold_cap = std::max(1024u, num_frontiers * 2u);

    ContinuumV3SMetalEngine eng;
    eng.init(ctx, num_nodes, num_frontiers, hot_cap, cold_cap, 20261215ULL, eg2, clip);

    uint32_t init_mature = (num_nodes * 4u) / 5u;
    uint32_t seed_f = std::min(num_frontiers, (num_frontiers * 3u) / 4u);
    float vel[S3_DIM]{};
    vel[1] = 0.22f; vel[2] = -0.14f;
    for (uint32_t i = 0; i < seed_f; ++i) {
        uint32_t nslot = (i * 7u) % init_mature;
        eng.seed_frontier(FRONTIER_ACTIVE, nslot, eng.d_nodes()[nslot].z_proto, vel,
                          eng.d_nodes()[nslot].z_proto, 1ULL);
    }

    auto t0 = std::chrono::steady_clock::now();
    uint64_t tick = 1ULL;
    uint64_t waves = 0ULL;
    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= smoke_sec && waves >= 5ULL) break;

        // Pure endogenous stepping (no forced energy top-ups, no fabricated z_hat_h1 observations)
        eng.dispatch_tile_step(tick, 0xFFFFFFFFu, 0ULL, false, true);
        tick++;
        waves++;
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool ckpt_ok = eng.save_sc19v4s(ckpt_path);
    auto st = eng.read_stats();
    double trans_per_sec = (wall_s > 1e-6) ? double(st.useful_transitions) / wall_s : 0.0;

    std::printf("{\n");
    std::printf("  \"mode\": \"smoke\",\n");
    std::printf("  \"backend\": \"metal3\",\n");
    std::printf("  \"device\": \"%s\",\n", json_escape(ctx->device_name).c_str());
    std::printf("  \"geometry_model\": \"%s\",\n", json_escape(eng.geom_meta.model_id).c_str());
    std::printf("  \"nodes\": %u,\n", eng.num_nodes);
    std::printf("  \"tiles\": %u,\n", eng.num_tiles);
    std::printf("  \"frontiers\": %u,\n", eng.num_frontiers);
    std::printf("  \"waves\": %llu,\n", (unsigned long long)waves);
    std::printf("  \"wall_sec\": %.3f,\n", wall_s);
    std::printf("  \"transitions_per_sec\": %.2f,\n", trans_per_sec);
    std::printf("  \"ckpt_path\": \"%s\",\n", json_escape(ckpt_path).c_str());
    std::printf("  \"ckpt_saved\": %s,\n", ckpt_ok ? "true" : "false");
    std::printf("  \"finite_ok\": %u,\n", st.finite_ok);
    std::printf("  \"stats\": {\n");
    std::printf("    \"useful_transitions\": %llu,\n", (unsigned long long)st.useful_transitions);
    std::printf("    \"published_activations\": %llu,\n", (unsigned long long)st.published_activations);
    std::printf("    \"predictions_committed\": %llu,\n", (unsigned long long)st.predictions_committed);
    std::printf("    \"unmatched_predictions\": %llu,\n", (unsigned long long)st.unmatched_predictions);
    std::printf("    \"outcomes_grounded\": %llu,\n", (unsigned long long)st.outcomes_grounded);
    std::printf("    \"cold_summaries_written\": %llu,\n", (unsigned long long)st.cold_summaries_written);
    std::printf("    \"protected_rare_saved\": %llu,\n", (unsigned long long)st.protected_rare_saved);
    std::printf("    \"weak_branches_spawned\": %llu,\n", (unsigned long long)st.weak_branches_spawned);
    std::printf("    \"convergences_created\": %llu,\n", (unsigned long long)st.convergences_created);
    std::printf("    \"retro_branches_created\": %llu,\n", (unsigned long long)st.retro_branches_created);
    std::printf("    \"nodes_sprouted_tentative\": %llu,\n", (unsigned long long)st.nodes_sprouted_tentative);
    std::printf("    \"nodes_matured\": %llu,\n", (unsigned long long)st.nodes_matured);
    std::printf("    \"cross_tile_nearby_hits\": %llu,\n", (unsigned long long)st.cross_tile_nearby_hits);
    std::printf("    \"silence_transitions\": %llu,\n", (unsigned long long)st.silence_transitions);
    std::printf("    \"fine_refine_hits\": %u\n", eng.d_cursors()->fine_refine_hits);
    std::printf("  }\n");
    std::printf("}\n");
    return (st.finite_ok == 1u && st.useful_transitions > 0u && ckpt_ok) ? 0 : 1;
}

// ============================================================================
// Minimal Reusable Headless Live Runner (--mode live)
// ============================================================================
static int run_live_mode(
    MetalV3SContext* ctx,
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip,
    uint32_t num_nodes,
    uint32_t num_frontiers,
    uint32_t quantum,
    double duration_sec,
    double ckpt_interval_sec,
    double obs_interval_sec,
    double sensory_interval_sec,
    const std::string& ckpt_in,
    const std::string& ckpt_out)
{
    ContinuumV3SMetalEngine eng;
    bool resumed = false;
    if (!ckpt_in.empty()) {
        if (!eng.load_sc19v4s(ctx, ckpt_in, (eg2 != nullptr))) {
            std::fprintf(stderr, "ERROR: Failed to load checkpoint '%s'\n", ckpt_in.c_str());
            return 2;
        }
        resumed = true;
    } else {
        uint32_t hot_cap  = std::max(2048u, num_frontiers * 4u);
        uint32_t cold_cap = std::max(1024u, num_frontiers * 2u);
        eng.init(ctx, num_nodes, num_frontiers, hot_cap, cold_cap, 20261216ULL, eg2, clip);
        uint32_t init_mature = (num_nodes * 4u) / 5u;
        uint32_t seed_f = std::min(num_frontiers, std::max(4u, num_frontiers / 4u));
        float vel[S3_DIM]{};
        vel[1] = 0.20f; vel[2] = -0.12f;
        for (uint32_t i = 0; i < seed_f; ++i) {
            uint32_t nslot = (i * 7u) % init_mature;
            eng.seed_frontier(FRONTIER_ACTIVE, nslot, eng.d_nodes()[nslot].z_proto, vel,
                              eng.d_nodes()[nslot].z_proto, 1ULL);
        }
    }

    const bool is_silence = (sensory_interval_sec <= 0.0);
    const char* schedule_mode = is_silence ? "silence_only" : "periodic_pulse_stateless";
    const double telem_interval = (obs_interval_sec > 0.0) ? obs_interval_sec : 1.0;

    auto count_frontiers = [&](uint32_t& active, uint32_t& weak, uint32_t& quiescent) {
        active = weak = quiescent = 0u;
        const FrontierV3S* fr = eng.d_frontiers();
        for (uint32_t i = 0; i < eng.num_frontiers; ++i) {
            if (fr[i].status == FRONTIER_ACTIVE || fr[i].status == FRONTIER_RETRO) ++active;
            else if (fr[i].status == FRONTIER_WEAK) ++weak;
            else if (fr[i].status == FRONTIER_QUIESCENT) ++quiescent;
        }
    };

    auto emit_telemetry = [&](double wall_s) {
        uint32_t active = 0u, weak = 0u, quiescent = 0u;
        count_frontiers(active, weak, quiescent);
        auto st = eng.read_stats();
        uint64_t obs_ingested = eng.read_observed_packets_ingested();
        uint64_t endo_imagined = eng.read_endogenous_imagined_acts();
        std::printf(
            "{\"wall_sec\":%.3f,\"external_schedule_mode\":\"%s\","
            "\"active\":%u,\"weak\":%u,\"quiescent\":%u,"
            "\"useful_transitions\":%llu,\"observed_packets_ingested\":%llu,"
            "\"endogenous_imagined_acts\":%llu,\"pred_attempts\":%llu,"
            "\"outcomes_grounded\":%llu,\"fine_refine_hits\":%u,\"resumed\":%s}\n",
            wall_s, schedule_mode, active, weak, quiescent,
            (unsigned long long)st.useful_transitions,
            (unsigned long long)obs_ingested,
            (unsigned long long)endo_imagined,
            (unsigned long long)st.predictions_committed,
            (unsigned long long)st.outcomes_grounded,
            eng.d_cursors()->fine_refine_hits,
            resumed ? "true" : "false");
        std::fflush(stdout);
    };

    auto t0 = std::chrono::steady_clock::now();
    double last_telem_s   = -telem_interval;
    double last_ckpt_s    = 0.0;
    double last_sensory_s = 0.0;
    uint64_t tick = eng.world_cursor + 1ULL;
    uint64_t obs_idx = 0ULL;
    uint32_t q_steps = std::max(1u, quantum);

    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= duration_sec) break;

        // Independent external sensory ingress ONLY if sensory_interval_sec > 0 (<= 0 disables ALL sensory ingress!)
        if (!is_silence && (elapsed - last_sensory_s) >= sensory_interval_sec) {
            OrganPacketV3S spkt{};
            spkt.geom_key            = eng.geom_meta.key;
            spkt.prompt_profile_hash = eng.geom_meta.prompt_profile_hash;
            spkt.direction           = 0u; // SENSORY_IN
            spkt.obs_time            = tick;
            if (eg2 && eg2->n > 0u) {
                uint32_t idx = uint32_t(obs_idx % eg2->n);
                vec_copy(spkt.z_vec, &eg2->coarse_32[size_t(idx) * S3_DIM]);
            } else if (clip && clip->n > 0u) {
                uint32_t idx = uint32_t(obs_idx % clip->n);
                vec_copy(spkt.z_vec, &clip->proj_vecs[size_t(idx) * S3_DIM]);
            } else {
                make_basis(spkt.z_vec, uint32_t(obs_idx % S3_DIM), 1.0f);
            }
            spkt.vel_obs[uint32_t((obs_idx + 1ULL) % S3_DIM)] = 0.15f;
            eng.dispatch_sensory({spkt});
            ++obs_idx;
            last_sensory_s = elapsed;
        }

        // Run quantum GPU waves without forced energy top-ups or synthetic grounding
        for (uint32_t q = 0u; q < q_steps; ++q) {
            eng.dispatch_tile_step(tick, 0xFFFFFFFFu, 0ULL, false, is_silence);
            ++tick;
        }

        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed - last_telem_s >= telem_interval) {
            emit_telemetry(elapsed);
            last_telem_s = elapsed;
        }
        if (!ckpt_out.empty() && ckpt_interval_sec > 0.0 && (elapsed - last_ckpt_s) >= ckpt_interval_sec) {
            (void)eng.save_sc19v4s(ckpt_out);
            last_ckpt_s = elapsed;
        }
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool ckpt_ok = ckpt_out.empty() ? true : eng.save_sc19v4s(ckpt_out);
    emit_telemetry(wall_s);
    auto st = eng.read_stats();
    return (st.finite_ok == 1u && ckpt_ok) ? 0 : 1;
}

// ============================================================================
// Matched 8K/1K & 64K/8K Diagnostic Mode (--mode diag)
// ============================================================================
static int run_diag_mode(
    MetalV3SContext* ctx,
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip)
{
    struct DiagCase { uint32_t nodes; uint32_t frontiers; uint32_t waves; };
    const DiagCase cases[2] = {
        {8192u,  1024u, 16u},
        {65536u, 8192u, 16u}
    };

    std::printf("{\n");
    std::printf("  \"mode\": \"diag\",\n");
    std::printf("  \"backend\": \"metal3\",\n");
    std::printf("  \"device\": \"%s\",\n", json_escape(ctx->device_name).c_str());
    std::printf("  \"cases\": [\n");
    bool all_ok = true;

    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const auto& c = cases[ci];
        uint32_t hot_cap  = std::max(2048u, c.frontiers * 2u);
        uint32_t cold_cap = std::max(1024u, c.frontiers);
        ContinuumV3SMetalEngine eng;
        eng.init(ctx, c.nodes, c.frontiers, hot_cap, cold_cap, 20261216ULL + ci, eg2, clip);

        uint32_t init_mature = (c.nodes * 4u) / 5u;
        uint32_t seed_f = (c.frontiers * 3u) / 4u;
        float vel[S3_DIM]{};
        vel[1] = 0.22f; vel[2] = -0.14f;
        for (uint32_t i = 0; i < seed_f; ++i) {
            uint32_t nslot = (i * 7u) % init_mature;
            eng.seed_frontier(FRONTIER_ACTIVE, nslot, eng.d_nodes()[nslot].z_proto, vel,
                              eng.d_nodes()[nslot].z_proto, 1ULL);
        }

        // Warmup 1 wave
        eng.dispatch_tile_step(1ULL, 0xFFFFFFFFu, 0ULL, true, false);

        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t w = 0u; w < c.waves; ++w) {
            eng.dispatch_tile_step(2ULL + w, 0xFFFFFFFFu, 0ULL, false, true);
        }
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto st = eng.read_stats();

        uint32_t active = 0u, weak = 0u, quiescent = 0u;
        const FrontierV3S* fr = eng.d_frontiers();
        for (uint32_t i = 0; i < eng.num_frontiers; ++i) {
            if (fr[i].status == FRONTIER_ACTIVE || fr[i].status == FRONTIER_RETRO) ++active;
            else if (fr[i].status == FRONTIER_WEAK) ++weak;
            else if (fr[i].status == FRONTIER_QUIESCENT) ++quiescent;
        }
        double ms_per_wave = (wall_s * 1000.0) / double(c.waves);
        double tps = (wall_s > 1e-6) ? double(st.useful_transitions) / wall_s : 0.0;
        double gpu_mb = double(
            size_t(c.nodes) * (sizeof(NodeV3S) + S3_FINE_DIM * sizeof(_Float16)) +
            size_t(c.frontiers) * (sizeof(FrontierV3S) + sizeof(HeadSnapshotV3S)) +
            size_t(hot_cap) * sizeof(ActRecordV3S) +
            size_t(cold_cap) * sizeof(ColdSummaryV3S) +
            size_t(eng.dir_cap) * sizeof(RetainedDirEntry)) / (1024.0 * 1024.0);
        if (st.finite_ok != 1u || st.useful_transitions == 0ULL) all_ok = false;

        std::printf(
            "    {\"nodes\":%u,\"tiles\":%u,\"frontiers\":%u,\"waves\":%u,\"wall_sec\":%.4f,"
            "\"ms_per_wave\":%.3f,\"useful_transitions\":%llu,\"transitions_per_sec\":%.1f,"
            "\"active\":%u,\"weak\":%u,\"quiescent\":%u,\"fine_refine_hits\":%u,"
            "\"gpu_mem_mb\":%.2f,\"finite_ok\":%u}%s\n",
            c.nodes, eng.num_tiles, c.frontiers, c.waves, wall_s, ms_per_wave,
            (unsigned long long)st.useful_transitions, tps,
            active, weak, quiescent, eng.d_cursors()->fine_refine_hits,
            gpu_mb, st.finite_ok, (ci + 1u < 2u) ? "," : "");
    }
    std::printf("  ],\n");
    std::printf("  \"all_ok\": %s\n", all_ok ? "true" : "false");
    std::printf("}\n");
    return all_ok ? 0 : 1;
}

// ============================================================================
// CLI Entrypoint
// ============================================================================
int main(int argc, char** argv) {
    @autoreleasepool {
        std::string mode     = "accept";
        std::string eg2_path = "/Users/olostan/.cache/synaptic-continuum/so19_embeddinggemma2/eg2_fixture.bin";
        std::string clip_path = "/Users/olostan/.cache/synaptic-continuum/so10_e35_cifar100/pixel_single_zca.bin";
        std::string ckpt_path = "/tmp/so19_v3s_metal_ckpt.sc19v4s";
        std::string ckpt_in   = "";
        std::string ckpt_out  = "";
        uint32_t num_nodes     = 8192u;
        uint32_t num_frontiers = 1024u;
        uint32_t quantum       = 1u;
        double   smoke_sec        = 15.0;
        double   duration_sec     = 30.0;
        double   ckpt_interval    = 15.0;
        double   obs_interval     = 1.0;
        double   sensory_interval = 0.0;

        for (int i = 1; i + 1 < argc; ++i) {
            if (std::strcmp(argv[i], "--mode") == 0)                      mode             = argv[++i];
            else if (std::strcmp(argv[i], "--eg2-bin") == 0)              eg2_path         = argv[++i];
            else if (std::strcmp(argv[i], "--clip-bin") == 0)             clip_path        = argv[++i];
            else if (std::strcmp(argv[i], "--nodes") == 0)                num_nodes        = uint32_t(std::strtoul(argv[++i], nullptr, 10));
            else if (std::strcmp(argv[i], "--frontiers") == 0)            num_frontiers    = uint32_t(std::strtoul(argv[++i], nullptr, 10));
            else if (std::strcmp(argv[i], "--quantum") == 0)              quantum          = uint32_t(std::strtoul(argv[++i], nullptr, 10));
            else if (std::strcmp(argv[i], "--smoke-sec") == 0)            smoke_sec        = std::strtod(argv[++i], nullptr);
            else if (std::strcmp(argv[i], "--duration-sec") == 0)         duration_sec     = std::strtod(argv[++i], nullptr);
            else if (std::strcmp(argv[i], "--ckpt-interval-sec") == 0)    ckpt_interval    = std::strtod(argv[++i], nullptr);
            else if (std::strcmp(argv[i], "--obs-interval-sec") == 0)     obs_interval     = std::strtod(argv[++i], nullptr);
            else if (std::strcmp(argv[i], "--sensory-interval-sec") == 0) sensory_interval = std::strtod(argv[++i], nullptr);
            else if (std::strcmp(argv[i], "--ckpt") == 0)                 ckpt_path        = argv[++i];
            else if (std::strcmp(argv[i], "--ckpt-in") == 0)              ckpt_in          = argv[++i];
            else if (std::strcmp(argv[i], "--ckpt-out") == 0)             ckpt_out         = argv[++i];
        }

        MetalV3SContext ctx;
        if (!ctx.init()) {
            std::fprintf(stderr, "FATAL: Metal 3.0 initialization failed.\n");
            return 2;
        }

        EmbeddingGemma2Dataset eg2{};
        ClipEmbeddingDataset   clip{};
        bool eg2_loaded  = load_embeddinggemma2_dataset(eg2_path, eg2);
        bool clip_loaded = (!eg2_loaded) ? load_cached_clip_dataset(clip_path, clip) : false;

        const EmbeddingGemma2Dataset* eg2_ptr  = eg2_loaded  ? &eg2  : nullptr;
        const ClipEmbeddingDataset*   clip_ptr = clip_loaded ? &clip : nullptr;

        if (mode == "smoke") {
            return run_smoke_mode(&ctx, eg2_ptr, clip_ptr, num_nodes, num_frontiers, smoke_sec, ckpt_path);
        }
        if (mode == "live") {
            return run_live_mode(&ctx, eg2_ptr, clip_ptr, num_nodes, num_frontiers, quantum,
                                 duration_sec, ckpt_interval, obs_interval, sensory_interval, ckpt_in, ckpt_out);
        }
        if (mode == "diag") {
            return run_diag_mode(&ctx, eg2_ptr, clip_ptr);
        }

        // Default: --mode accept (12 GPU semantic acceptance tests G01–G12)
        G04Metrics g04m{};
        std::vector<GpuTestResult> results;
        results.reserve(12);
        results.push_back(run_g01(&ctx, eg2_ptr, clip_ptr));
        results.push_back(run_g02(&ctx));
        results.push_back(run_g03(&ctx));
        results.push_back(run_g04(&ctx, eg2_ptr, clip_ptr, g04m));
        results.push_back(run_g05(&ctx));
        results.push_back(run_g06(&ctx));
        results.push_back(run_g07(&ctx));
        results.push_back(run_g08(&ctx));
        results.push_back(run_g09(&ctx));
        results.push_back(run_g10(&ctx));
        results.push_back(run_g11(&ctx, eg2_ptr, clip_ptr, ckpt_path));
        results.push_back(run_g12(&ctx));

        int passed = 0;
        for (const auto& t : results) if (t.passed) ++passed;

        std::printf("{\n");
        std::printf("  \"suite\": \"continuum_v3s_metal_accept\",\n");
        std::printf("  \"backend\": \"metal3\",\n");
        std::printf("  \"device\": \"%s\",\n", json_escape(ctx.device_name).c_str());
        std::printf("  \"eg2_bin\": \"%s\",\n", json_escape(eg2_path).c_str());
        std::printf("  \"eg2_loaded\": %s,\n", eg2_loaded ? "true" : "false");
        std::printf("  \"clip_fallback_loaded\": %s,\n", clip_loaded ? "true" : "false");
        std::printf("  \"passed\": %d,\n", passed);
        std::printf("  \"total\": %zu,\n", results.size());
        std::printf("  \"all_passed\": %s,\n", (passed == int(results.size())) ? "true" : "false");
        std::printf("  \"metrics\": {\n");
        std::printf("    \"fine_knn_recall\": %.6f,\n", eg2_loaded ? eg2.meta.fine_knn_recall : (clip_loaded ? clip.meta.proj_knn_recall : 0.0f));
        std::printf("    \"coarse_knn_recall\": %.6f,\n", eg2_loaded ? eg2.meta.proj_knn_recall : (clip_loaded ? clip.meta.proj_knn_recall : 0.0f));
        std::printf("    \"rel_unrel_sep\": %.6f,\n", eg2_loaded ? eg2.meta.rel_unrel_sep : (clip_loaded ? clip.meta.rel_unrel_sep : 0.0f));
        std::printf("    \"causal_ablation_l2\": {\n");
        std::printf("      \"own_hist\": %.6f,\n", g04m.l2_own);
        std::printf("      \"nearby_hist\": %.6f,\n", g04m.l2_nearby);
        std::printf("      \"other_traj_hist\": %.6f,\n", g04m.l2_other);
        std::printf("      \"cold_hist\": %.6f,\n", g04m.l2_cold);
        std::printf("      \"shuffle_hist\": %.6f,\n", g04m.l2_shuffle);
        std::printf("      \"h2_vs_linear\": %.6f,\n", g04m.l2_h2_vs_linear);
        std::printf("      \"env_likelihood_vs_priority\": %.6f,\n", g04m.env_vs_prio);
        std::printf("      \"cross_tile_nearby_hits\": %llu\n", (unsigned long long)g04m.cross_tile_hits);
        std::printf("    }\n");
        std::printf("  },\n");
        std::printf("  \"tests\": [\n");
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& t = results[i];
            std::printf("    {\"id\": \"%s\", \"name\": \"%s\", \"passed\": %s, \"detail\": \"%s\"}%s\n",
                        t.id.c_str(), t.name.c_str(), t.passed ? "true" : "false",
                        json_escape(t.detail).c_str(), (i + 1 < results.size()) ? "," : "");
        }
        std::printf("  ]\n");
        std::printf("}\n");

        return (passed == int(results.size())) ? 0 : 1;
    }
}
