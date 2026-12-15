#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore v2: SC19V3 Versioned Full-State Binary
// Serialization, Fail-Closed SHA-256 Verification & Schema/Capacity Migration
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
// Implements:
//   - SC19V3 versioned full-state binary envelope (`magic = "SC19V3\0\0"`,
//     `schema_version = 3`, `substrate_id = SC19_SUBSTRATE_CONTINUUM_V2 = 106`)
//   - Header metadata: geom_version, law_version, ResourceBudget, native_time,
//     next_logical_id, AccountingStats, ContinuumConfigV2
//   - Zero-padding-nondeterminism field-by-field serialization of ALL extensible
//     page pools (NodePage, ActivationPage, TrajectoryPage, EdgePage,
//     ColdSummaryPage, DimGroupPage), IdMapTables (verified/reconstructed on
//     load), NodeRemapRecords, RegionV2[MAX_REGIONS_V2],
//     PhysicalSegmentV2[MAX_SEGMENTS_V2], SlowManifoldV2,
//     OrganPortV2[MAX_ORGANS_V2], active RunnableFrontier (WorkItems),
//     PendingPredictions, SegmentMessageV2s, MorphoProposals, NodeDeltaRecords,
//     and Rng + running Welford stats
//   - Schema/Capacity Migration (`migrate_and_restore_v3`): restores a verified
//     checkpoint into a larger ResourceBudget or repartitioned segment count
//     while preserving 100% of logical_ids, generations, orig_node_logical_ids,
//     NodeRemapRecords, and acquired state — never resetting the individual.
// ============================================================================

#include "backends/backend_interface.hpp"
#include "continuum_arena.hpp"
#include "continuum_math_common.hpp"
#include "../so19_morpho_world.hpp"
#include "../so19_vivarium_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so19::continuum::v2 {

static constexpr uint32_t SC19_SUBSTRATE_CONTINUUM_V2 = 106u;
static constexpr uint32_t SC19_V3_SCHEMA_VERSION = 3u;
static constexpr char SC19_V3_MAGIC[8] = {'S', 'C', '1', '9', 'V', '3', '\0', '\0'};

// ============================================================================
// SC19V3 Binary Header & Verification Structures
// ============================================================================
struct Sc19V3Header {
    char     magic[8];             // "SC19V3\0\0"
    uint32_t schema_version;       // 3
    uint32_t substrate_id;         // SC19_SUBSTRATE_CONTINUUM_V2 (106)
    uint32_t geom_version;
    uint32_t law_version;
    uint32_t active_region_count;
    uint32_t active_segment_count;
    uint64_t tick;
    double   native_time;
    uint64_t next_logical_id;
    uint32_t flags;                // SC19_FLAG_HAS_MORPHO | SC19_FLAG_PLASTICITY_FROZEN | SC19_FLAG_MORPHOLOGY_FROZEN
    uint32_t reserved;
    ResourceBudget    budget;
    AccountingStats   accounting;
    ContinuumConfigV2 config;
    uint64_t core_payload_bytes;
    uint64_t morpho_payload_bytes;
    uint32_t node_count;
    uint32_t edge_count;
    uint8_t  core_sha256[32];
    uint8_t  morpho_sha256[32];
    uint8_t  envelope_sha256[32];
};

static_assert(std::is_trivially_copyable_v<Sc19V3Header>, "Sc19V3Header must be trivially copyable");
static_assert(offsetof(Sc19V3Header, magic) == 0, "Sc19V3Header magic at offset 0");
static_assert(offsetof(Sc19V3Header, schema_version) == 8, "Sc19V3Header schema_version at offset 8");
static_assert(offsetof(Sc19V3Header, substrate_id) == 12, "Sc19V3Header substrate_id at offset 12");

struct Sc19V3Unwrapped {
    Sc19V3Header header{};
    std::vector<uint8_t> core_payload;
    std::vector<uint8_t> morpho_payload;
    std::string core_sha256_hex;
    std::string morpho_sha256_hex;
    std::string bin_sha256_hex;
};

struct MigrationOptionsV3 {
    bool allow_larger_budget = true;
    bool apply_target_budget = false;
    ResourceBudget target_budget{};
    bool repartition_segments = false;
    uint32_t target_segment_count = 16;
    bool verify_id_maps_before_rebuild = true;
    bool rebuild_id_maps = true;
};

struct MigrationReportV3 {
    uint32_t source_schema_version = 0;
    uint32_t source_geom_version = 0;
    uint32_t source_law_version = 0;
    uint32_t old_segment_count = 0;
    uint32_t new_segment_count = 0;
    ResourceBudget old_budget{};
    ResourceBudget new_budget{};
    uint64_t nodes_preserved = 0;
    uint64_t acts_preserved = 0;
    uint64_t trajs_preserved = 0;
    uint64_t edges_preserved = 0;
    uint64_t cold_preserved = 0;
    uint64_t dim_groups_preserved = 0;
    uint64_t remaps_preserved = 0;
    bool id_maps_verified = false;
    bool budget_expanded = false;
    bool segments_repartitioned = false;
};

// ============================================================================
// Deterministic Field-by-Field Serialization Helpers (Zero Struct-Padding)
// ============================================================================
namespace ser_v3 {

inline void write_bool(so19viv::ByteWriter& w, bool v) {
    uint8_t b = v ? 1u : 0u;
    w.write_pod(b);
}

inline bool read_bool(so19viv::ByteReader& r) {
    uint8_t b = 0;
    r.read_pod(b);
    return b != 0;
}

template <size_t N>
inline void write_farr(so19viv::ByteWriter& w, const float (&arr)[N]) {
    for (size_t i = 0; i < N; ++i) w.write_pod(arr[i]);
}

template <size_t N>
inline void read_farr(so19viv::ByteReader& r, float (&arr)[N]) {
    for (size_t i = 0; i < N; ++i) r.read_pod(arr[i]);
}

template <size_t M, size_t N>
inline void write_farr2(so19viv::ByteWriter& w, const float (&arr)[M][N]) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) w.write_pod(arr[i][j]);
    }
}

template <size_t M, size_t N>
inline void read_farr2(so19viv::ByteReader& r, float (&arr)[M][N]) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) r.read_pod(arr[i][j]);
    }
}

template <size_t A, size_t B, size_t C>
inline void write_farr3(so19viv::ByteWriter& w, const float (&arr)[A][B][C]) {
    for (size_t i = 0; i < A; ++i) {
        for (size_t j = 0; j < B; ++j) {
            for (size_t k = 0; k < C; ++k) w.write_pod(arr[i][j][k]);
        }
    }
}

template <size_t A, size_t B, size_t C>
inline void read_farr3(so19viv::ByteReader& r, float (&arr)[A][B][C]) {
    for (size_t i = 0; i < A; ++i) {
        for (size_t j = 0; j < B; ++j) {
            for (size_t k = 0; k < C; ++k) r.read_pod(arr[i][j][k]);
        }
    }
}

inline void write_resource_budget(so19viv::ByteWriter& w, const ResourceBudget& b) {
    w.write_pod(b.max_node_pages);
    w.write_pod(b.max_act_pages);
    w.write_pod(b.max_traj_pages);
    w.write_pod(b.max_edge_pages);
    w.write_pod(b.max_cold_pages);
    w.write_pod(b.max_dim_group_pages);
    w.write_pod(b.max_frontier_items);
    w.write_pod(b.max_pending_preds);
    w.write_pod(b.max_seg_messages);
    w.write_pod(b.max_morpho_proposals);
    w.write_pod(b.max_weak_forks_per_traj);
    w.write_pod(b.max_horizon_cap);
}

inline void read_resource_budget(so19viv::ByteReader& r, ResourceBudget& b) {
    r.read_pod(b.max_node_pages);
    r.read_pod(b.max_act_pages);
    r.read_pod(b.max_traj_pages);
    r.read_pod(b.max_edge_pages);
    r.read_pod(b.max_cold_pages);
    r.read_pod(b.max_dim_group_pages);
    r.read_pod(b.max_frontier_items);
    r.read_pod(b.max_pending_preds);
    r.read_pod(b.max_seg_messages);
    r.read_pod(b.max_morpho_proposals);
    r.read_pod(b.max_weak_forks_per_traj);
    r.read_pod(b.max_horizon_cap);
}

inline void write_accounting_stats(so19viv::ByteWriter& w, const AccountingStats& s) {
    w.write_pod(s.total_ops_executed);
    w.write_pod(s.batches_dispatched);
    w.write_pod(s.frontier_enqueued);
    w.write_pod(s.frontier_overflow_dropped);
    w.write_pod(s.frontier_expired);
    w.write_pod(s.seg_msgs_sent);
    w.write_pod(s.seg_msgs_delivered);
    w.write_pod(s.seg_msgs_dropped);
    w.write_pod(s.hot_acts_reclaimed);
    w.write_pod(s.cold_summaries_written);
    w.write_pod(s.morpho_proposals_emitted);
    w.write_pod(s.morpho_proposals_committed);
    w.write_pod(s.morpho_proposals_dropped);
    w.write_pod(s.weak_forks_spawned);
    w.write_pod(s.weak_forks_promoted);
    w.write_pod(s.weak_forks_expired);
    w.write_pod(s.retro_revisions);
    w.write_pod(s.retro_branches_spawned);
    w.write_pod(s.cross_traj_factors_used);
    w.write_pod(s.geom_gap_growth_triggers);
    w.write_pod(s.splits);
    w.write_pod(s.merges);
    w.write_pod(s.prunes);
    w.write_pod(s.dim_expansions);
    w.write_pod(s.host_to_device_bytes);
    w.write_pod(s.device_to_host_bytes);
}

inline void read_accounting_stats(so19viv::ByteReader& r, AccountingStats& s) {
    r.read_pod(s.total_ops_executed);
    r.read_pod(s.batches_dispatched);
    r.read_pod(s.frontier_enqueued);
    r.read_pod(s.frontier_overflow_dropped);
    r.read_pod(s.frontier_expired);
    r.read_pod(s.seg_msgs_sent);
    r.read_pod(s.seg_msgs_delivered);
    r.read_pod(s.seg_msgs_dropped);
    r.read_pod(s.hot_acts_reclaimed);
    r.read_pod(s.cold_summaries_written);
    r.read_pod(s.morpho_proposals_emitted);
    r.read_pod(s.morpho_proposals_committed);
    r.read_pod(s.morpho_proposals_dropped);
    r.read_pod(s.weak_forks_spawned);
    r.read_pod(s.weak_forks_promoted);
    r.read_pod(s.weak_forks_expired);
    r.read_pod(s.retro_revisions);
    r.read_pod(s.retro_branches_spawned);
    r.read_pod(s.cross_traj_factors_used);
    r.read_pod(s.geom_gap_growth_triggers);
    r.read_pod(s.splits);
    r.read_pod(s.merges);
    r.read_pod(s.prunes);
    r.read_pod(s.dim_expansions);
    r.read_pod(s.host_to_device_bytes);
    r.read_pod(s.device_to_host_bytes);
}

inline void write_config_v2(so19viv::ByteWriter& w, const ContinuumConfigV2& c) {
    w.write_pod(c.k_active_segments);
    w.write_pod(c.k_spatial_neighbors);
    w.write_pod(c.k_deref_trajectories);
    w.write_pod(c.spatial_sigma);
    w.write_pod(c.geom_unrepresented_thresh);
    w.write_pod(c.weak_fork_energy);
    w.write_pod(c.weak_fork_cadence);
    w.write_pod(c.weak_fork_promote_thresh);
    w.write_pod(c.weak_fork_expire_thresh);
    w.write_pod(c.retro_error_thresh);
    w.write_pod(c.retro_max_depth);
    w.write_pod(c.history_influence_scale);
    w.write_pod(c.temporal_decay_scale);
    w.write_pod(c.branch_budget_scale);
    w.write_pod(c.global_mod_override);
    w.write_pod(c.quiet_consol_lr);
    w.write_pod(c.global_freeze_mask);
    w.write_pod(c.deterministic_reduction);
}

inline void read_config_v2(so19viv::ByteReader& r, ContinuumConfigV2& c) {
    r.read_pod(c.k_active_segments);
    r.read_pod(c.k_spatial_neighbors);
    r.read_pod(c.k_deref_trajectories);
    r.read_pod(c.spatial_sigma);
    r.read_pod(c.geom_unrepresented_thresh);
    r.read_pod(c.weak_fork_energy);
    r.read_pod(c.weak_fork_cadence);
    r.read_pod(c.weak_fork_promote_thresh);
    r.read_pod(c.weak_fork_expire_thresh);
    r.read_pod(c.retro_error_thresh);
    r.read_pod(c.retro_max_depth);
    r.read_pod(c.history_influence_scale);
    r.read_pod(c.temporal_decay_scale);
    r.read_pod(c.branch_budget_scale);
    r.read_pod(c.global_mod_override);
    r.read_pod(c.quiet_consol_lr);
    r.read_pod(c.global_freeze_mask);
    r.read_pod(c.deterministic_reduction);
}

inline void write_running_stats(so19viv::ByteWriter& w, const RunningScalarStats& rs) {
    w.write_pod(rs.n);
    w.write_pod(rs.mean);
    w.write_pod(rs.m2);
}

inline void read_running_stats(so19viv::ByteReader& r, RunningScalarStats& rs) {
    r.read_pod(rs.n);
    r.read_pod(rs.mean);
    r.read_pod(rs.m2);
}

inline void write_region_v2(so19viv::ByteWriter& w, const RegionV2& reg) {
    w.write_pod(reg.region_id);
    write_farr(w, reg.law_mix);
    write_farr(w, reg.law_logits);
    w.write_pod(reg.enabled_law_mask);
    w.write_pod(reg.hyst_accum);
    w.write_pod(reg.investigator_fixed);
    w.write_pod(reg.freeze_mask);
    w.write_pod(reg.omega_phase);
    w.write_pod(reg.cadence_rate);
    w.write_pod(reg.tau_sens);
    w.write_pod(reg.lr_scale);
    w.write_pod(reg.history_influence);
    w.write_pod(reg.temporal_decay_tau);
    write_farr(w, reg.mod_local);
    write_farr(w, reg.ambient_state);
    w.write_pod(reg.phase_re);
    w.write_pod(reg.phase_im);
    w.write_pod(reg.err_ema);
    w.write_pod(reg.op_count);
}

inline void read_region_v2(so19viv::ByteReader& r, RegionV2& reg) {
    r.read_pod(reg.region_id);
    read_farr(r, reg.law_mix);
    read_farr(r, reg.law_logits);
    r.read_pod(reg.enabled_law_mask);
    r.read_pod(reg.hyst_accum);
    r.read_pod(reg.investigator_fixed);
    r.read_pod(reg.freeze_mask);
    r.read_pod(reg.omega_phase);
    r.read_pod(reg.cadence_rate);
    r.read_pod(reg.tau_sens);
    r.read_pod(reg.lr_scale);
    r.read_pod(reg.history_influence);
    r.read_pod(reg.temporal_decay_tau);
    read_farr(r, reg.mod_local);
    read_farr(r, reg.ambient_state);
    r.read_pod(reg.phase_re);
    r.read_pod(reg.phase_im);
    r.read_pod(reg.err_ema);
    r.read_pod(reg.op_count);
}

inline void write_slow_manifold_v2(so19viv::ByteWriter& w, const SlowManifoldV2& sm) {
    write_farr2(w, sm.V);
    write_farr2(w, sm.W);
    write_farr2(w, sm.U);
    write_farr(w, sm.b);
    write_farr2(w, sm.mV);
    write_farr2(w, sm.vV);
    write_farr2(w, sm.mW);
    write_farr2(w, sm.vW);
    write_farr2(w, sm.mU);
    write_farr2(w, sm.vU);
    write_farr(w, sm.mb);
    write_farr(w, sm.vb);
    w.write_pod(sm.step_count);
    w.write_pod(sm.maturity);
}

inline void read_slow_manifold_v2(so19viv::ByteReader& r, SlowManifoldV2& sm) {
    read_farr2(r, sm.V);
    read_farr2(r, sm.W);
    read_farr2(r, sm.U);
    read_farr(r, sm.b);
    read_farr2(r, sm.mV);
    read_farr2(r, sm.vV);
    read_farr2(r, sm.mW);
    read_farr2(r, sm.vW);
    read_farr2(r, sm.mU);
    read_farr2(r, sm.vU);
    read_farr(r, sm.mb);
    read_farr(r, sm.vb);
    r.read_pod(sm.step_count);
    r.read_pod(sm.maturity);
}

inline void write_organ_v2(so19viv::ByteWriter& w, const OrganPortV2& op) {
    w.write_pod(op.attached);
    w.write_pod(op.port_id);
    w.write_pod(op.role);
    w.write_bytes(op.name, sizeof(op.name));
    w.write_pod(op.version);
    w.write_pod(op.trust_evidence);
    w.write_pod(op.trust_weight);
    w.write_pod(op.expr_threshold);
    w.write_pod(op.expr_habituation);
    w.write_pod(op.emit_count);
    w.write_pod(op.quiet_ticks);
    w.write_pod(op.consult_count);
    write_farr(w, op.align_gain);
    write_farr(w, op.last_proposal);
    w.write_pod(op.proposal_pending);
    w.write_pod(op.proposal_time);
}

inline void read_organ_v2(so19viv::ByteReader& r, OrganPortV2& op) {
    r.read_pod(op.attached);
    r.read_pod(op.port_id);
    r.read_pod(op.role);
    r.read_bytes(op.name, sizeof(op.name));
    r.read_pod(op.version);
    r.read_pod(op.trust_evidence);
    r.read_pod(op.trust_weight);
    r.read_pod(op.expr_threshold);
    r.read_pod(op.expr_habituation);
    r.read_pod(op.emit_count);
    r.read_pod(op.quiet_ticks);
    r.read_pod(op.consult_count);
    read_farr(r, op.align_gain);
    read_farr(r, op.last_proposal);
    r.read_pod(op.proposal_pending);
    r.read_pod(op.proposal_time);
}

inline void write_segment_v2(so19viv::ByteWriter& w, const PhysicalSegmentV2& seg) {
    w.write_pod(seg.seg_id);
    w.write_pod(seg.active_node_count);
    for (uint32_t i = 0; i < 8; ++i) w.write_pod(seg.local_node_pages[i]);
    w.write_pod(seg.local_page_count);
    for (uint32_t i = 0; i < 8; ++i) w.write_pod(seg.neighbor_segs[i]);
    w.write_pod(seg.neighbor_seg_count);
    write_farr(w, seg.centroid_geom);
    w.write_pod(seg.activity_energy);
    w.write_pod(seg.inbox_energy);
    write_farr(w, seg.inbox_accum);
    w.write_pod(seg.last_active_time);
}

inline void read_segment_v2(so19viv::ByteReader& r, PhysicalSegmentV2& seg) {
    r.read_pod(seg.seg_id);
    r.read_pod(seg.active_node_count);
    for (uint32_t i = 0; i < 8; ++i) r.read_pod(seg.local_node_pages[i]);
    r.read_pod(seg.local_page_count);
    for (uint32_t i = 0; i < 8; ++i) r.read_pod(seg.neighbor_segs[i]);
    r.read_pod(seg.neighbor_seg_count);
    read_farr(r, seg.centroid_geom);
    r.read_pod(seg.activity_energy);
    r.read_pod(seg.inbox_energy);
    read_farr(r, seg.inbox_accum);
    r.read_pod(seg.last_active_time);
}

inline void write_id_map(so19viv::ByteWriter& w, const IdMapTable& t) {
    w.write_pod(t.mask);
    w.write_pod(t.count);
    uint32_t n = static_cast<uint32_t>(t.entries.size());
    w.write_pod(n);
    for (uint32_t i = 0; i < n; ++i) {
        const IdMapEntry& e = t.entries[i];
        w.write_pod(e.logical_id);
        w.write_pod(e.page_idx);
        w.write_pod(e.slot_idx);
        w.write_pod(e.generation);
        w.write_pod(e.flags);
    }
}

inline void read_id_map(so19viv::ByteReader& r, IdMapTable& t) {
    r.read_pod(t.mask);
    r.read_pod(t.count);
    uint32_t n = 0;
    r.read_pod(n);
    if (n > (1u << 24)) {
        throw std::runtime_error("SC19V3 invalid IdMapTable capacity");
    }
    if (n > 0 && (n & (n - 1u)) != 0u) {
        throw std::runtime_error("SC19V3 IdMapTable capacity is not power-of-2");
    }
    if (n > 0 && t.mask != n - 1u) {
        throw std::runtime_error("SC19V3 IdMapTable mask mismatch");
    }
    t.entries.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        IdMapEntry& e = t.entries[i];
        r.read_pod(e.logical_id);
        r.read_pod(e.page_idx);
        r.read_pod(e.slot_idx);
        r.read_pod(e.generation);
        r.read_pod(e.flags);
    }
}

inline void write_dim_group_page(so19viv::ByteWriter& w, const DimGroupPage& dg) {
    w.write_pod(dg.group_id);
    w.write_pod(dg.node_page_idx);
    w.write_pod(dg.geom_version);
    w.write_pod(dg.active_dims);
    write_farr2(w, dg.coords);
    write_farr2(w, dg.velocity);
    write_farr2(w, dg.diag_precision);
}

inline void read_dim_group_page(so19viv::ByteReader& r, DimGroupPage& dg) {
    r.read_pod(dg.group_id);
    r.read_pod(dg.node_page_idx);
    r.read_pod(dg.geom_version);
    r.read_pod(dg.active_dims);
    if (dg.active_dims > DIM_TILE) {
        throw std::runtime_error("SC19V3 invalid DimGroupPage active_dims");
    }
    read_farr2(r, dg.coords);
    read_farr2(r, dg.velocity);
    read_farr2(r, dg.diag_precision);
}

inline void write_node_page(so19viv::ByteWriter& w, const NodePage& np) {
    w.write_pod(np.page_idx);
    w.write_pod(np.active_count);
    for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
        w.write_pod(np.logical_id[s]);
        w.write_pod(np.generation[s]);
        w.write_pod(np.segment_id[s]);
        w.write_pod(np.geom_version[s]);
        w.write_pod(np.remap_target_id[s]);
        w.write_pod(np.status[s]);
        w.write_pod(np.has_ctx[s]);
        w.write_pod(np.local_dim[s]);
        w.write_pod(np.dim_group_count[s]);
    }
    write_farr2(w, np.w_x);
    write_farr2(w, np.w_c);
    write_farr2(w, np.embed);
    write_farr2(w, np.y_proto);
    write_farr2(w, np.y_alt);
    write_farr(w, np.alt_weight);
    write_farr3(w, np.subspace);
    write_farr2(w, np.subspace_var);
    write_farr3(w, np.W_local);
    write_farr2(w, np.region_weights);
    for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
        for (uint32_t k = 0; k < NODE_REF_RING; ++k) {
            const NodeRefSlot& ref = np.hist_refs[s][k];
            w.write_pod(ref.act_logical_id);
            w.write_pod(ref.traj_logical_id);
            w.write_pod(ref.act_page_idx);
            w.write_pod(ref.act_slot_idx);
            w.write_pod(ref.act_generation);
            w.write_pod(ref.native_time);
        }
        w.write_pod(np.ref_head[s]);
        w.write_pod(np.ref_count[s]);
    }
    write_farr(w, np.maturity);
    write_farr(w, np.meta_tag);
    write_farr(w, np.fatigue);
    write_farr(w, np.spread_ema);
    write_farr(w, np.err_ema);
    write_farr(w, np.residual_consistency);
    write_farr2(w, np.mean_err_vec);
    write_farr(w, np.mag_ema);
    for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
        w.write_pod(np.hit_count[s]);
        w.write_pod(np.first_hit_time[s]);
        w.write_pod(np.last_hit_time[s]);
    }
}

inline void read_node_page(so19viv::ByteReader& r, NodePage& np) {
    r.read_pod(np.page_idx);
    r.read_pod(np.active_count);
    if (np.active_count > NODE_PAGE_CAP) {
        throw std::runtime_error("SC19V3 invalid NodePage active_count");
    }
    for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
        r.read_pod(np.logical_id[s]);
        r.read_pod(np.generation[s]);
        r.read_pod(np.segment_id[s]);
        r.read_pod(np.geom_version[s]);
        r.read_pod(np.remap_target_id[s]);
        r.read_pod(np.status[s]);
        r.read_pod(np.has_ctx[s]);
        r.read_pod(np.local_dim[s]);
        r.read_pod(np.dim_group_count[s]);
    }
    read_farr2(r, np.w_x);
    read_farr2(r, np.w_c);
    read_farr2(r, np.embed);
    read_farr2(r, np.y_proto);
    read_farr2(r, np.y_alt);
    read_farr(r, np.alt_weight);
    read_farr3(r, np.subspace);
    read_farr2(r, np.subspace_var);
    read_farr3(r, np.W_local);
    read_farr2(r, np.region_weights);
    for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
        for (uint32_t k = 0; k < NODE_REF_RING; ++k) {
            NodeRefSlot& ref = np.hist_refs[s][k];
            r.read_pod(ref.act_logical_id);
            r.read_pod(ref.traj_logical_id);
            r.read_pod(ref.act_page_idx);
            r.read_pod(ref.act_slot_idx);
            r.read_pod(ref.act_generation);
            r.read_pod(ref.native_time);
        }
        r.read_pod(np.ref_head[s]);
        r.read_pod(np.ref_count[s]);
        if (np.ref_head[s] >= NODE_REF_RING || np.ref_count[s] > NODE_REF_RING) {
            throw std::runtime_error("SC19V3 invalid NodePage hist_refs ring cursor");
        }
    }
    read_farr(r, np.maturity);
    read_farr(r, np.meta_tag);
    read_farr(r, np.fatigue);
    read_farr(r, np.spread_ema);
    read_farr(r, np.err_ema);
    read_farr(r, np.residual_consistency);
    read_farr2(r, np.mean_err_vec);
    read_farr(r, np.mag_ema);
    for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
        r.read_pod(np.hit_count[s]);
        r.read_pod(np.first_hit_time[s]);
        r.read_pod(np.last_hit_time[s]);
    }
}

inline void write_activation_page(so19viv::ByteWriter& w, const ActivationPage& ap) {
    w.write_pod(ap.page_idx);
    w.write_pod(ap.used_count);
    w.write_pod(ap.is_imagined_page);
    for (uint32_t s = 0; s < ACT_PAGE_CAP; ++s) {
        w.write_pod(ap.logical_id[s]);
        w.write_pod(ap.generation[s]);
        w.write_pod(ap.traj_logical_id[s]);
        w.write_pod(ap.parent_act_id[s]);
        w.write_pod(ap.alt_parent_act_id[s]);
        for (uint32_t c = 0; c < CAUSAL_SUCC_CAP; ++c) {
            w.write_pod(ap.causal_succ_ids[s][c]);
        }
        w.write_pod(ap.causal_succ_count[s]);
        w.write_pod(ap.orig_node_logical_id[s]);
        w.write_pod(ap.orig_geom_version[s]);
        w.write_pod(ap.segment_id[s]);
        w.write_pod(ap.law_version[s]);
        w.write_pod(ap.causal_depth[s]);
        w.write_pod(ap.native_time[s]);
        w.write_pod(ap.provenance[s]);
        w.write_pod(ap.flags[s]);
    }
    write_farr(w, ap.energy);
    write_farr(w, ap.phase_re);
    write_farr(w, ap.phase_im);
    write_farr(w, ap.prob_env);
    write_farr(w, ap.uncertainty);
    write_farr(w, ap.priority);
    write_farr(w, ap.consequence_mag);
    write_farr(w, ap.credit_weight);
    write_farr2(w, ap.z_geom);
    write_farr2(w, ap.z_pred_next);
    write_farr2(w, ap.x_obs);
    write_farr2(w, ap.c_obs);
    write_farr2(w, ap.h_carry);
    write_farr2(w, ap.m_snap);
    write_farr2(w, ap.y_pred);
    write_farr2(w, ap.y_outcome);
}

inline void read_activation_page(so19viv::ByteReader& r, ActivationPage& ap) {
    r.read_pod(ap.page_idx);
    r.read_pod(ap.used_count);
    if (ap.used_count > ACT_PAGE_CAP) {
        throw std::runtime_error("SC19V3 invalid ActivationPage used_count");
    }
    r.read_pod(ap.is_imagined_page);
    for (uint32_t s = 0; s < ACT_PAGE_CAP; ++s) {
        r.read_pod(ap.logical_id[s]);
        r.read_pod(ap.generation[s]);
        r.read_pod(ap.traj_logical_id[s]);
        r.read_pod(ap.parent_act_id[s]);
        r.read_pod(ap.alt_parent_act_id[s]);
        for (uint32_t c = 0; c < CAUSAL_SUCC_CAP; ++c) {
            r.read_pod(ap.causal_succ_ids[s][c]);
        }
        r.read_pod(ap.causal_succ_count[s]);
        if (ap.causal_succ_count[s] > CAUSAL_SUCC_CAP) {
            throw std::runtime_error("SC19V3 invalid ActivationPage causal_succ_count");
        }
        r.read_pod(ap.orig_node_logical_id[s]);
        r.read_pod(ap.orig_geom_version[s]);
        r.read_pod(ap.segment_id[s]);
        r.read_pod(ap.law_version[s]);
        r.read_pod(ap.causal_depth[s]);
        r.read_pod(ap.native_time[s]);
        r.read_pod(ap.provenance[s]);
        r.read_pod(ap.flags[s]);
    }
    read_farr(r, ap.energy);
    read_farr(r, ap.phase_re);
    read_farr(r, ap.phase_im);
    read_farr(r, ap.prob_env);
    read_farr(r, ap.uncertainty);
    read_farr(r, ap.priority);
    read_farr(r, ap.consequence_mag);
    read_farr(r, ap.credit_weight);
    read_farr2(r, ap.z_geom);
    read_farr2(r, ap.z_pred_next);
    read_farr2(r, ap.x_obs);
    read_farr2(r, ap.c_obs);
    read_farr2(r, ap.h_carry);
    read_farr2(r, ap.m_snap);
    read_farr2(r, ap.y_pred);
    read_farr2(r, ap.y_outcome);
}

inline void write_cold_page(so19viv::ByteWriter& w, const ColdSummaryPage& cp) {
    w.write_pod(cp.page_idx);
    w.write_pod(cp.count);
    for (uint32_t s = 0; s < COLD_PAGE_CAP; ++s) {
        w.write_pod(cp.act_logical_id[s]);
        w.write_pod(cp.traj_logical_id[s]);
        w.write_pod(cp.orig_node_logical_id[s]);
        w.write_pod(cp.orig_geom_version[s]);
        w.write_pod(cp.native_time[s]);
        w.write_pod(cp.provenance[s]);
    }
    write_farr(w, cp.credit_weight);
    write_farr(w, cp.consequence_mag);
    write_farr2(w, cp.z_geom);
    write_farr2(w, cp.m_snap);
    write_farr2(w, cp.y_outcome);
}

inline void read_cold_page(so19viv::ByteReader& r, ColdSummaryPage& cp) {
    r.read_pod(cp.page_idx);
    r.read_pod(cp.count);
    if (cp.count > COLD_PAGE_CAP) {
        throw std::runtime_error("SC19V3 invalid ColdSummaryPage count");
    }
    for (uint32_t s = 0; s < COLD_PAGE_CAP; ++s) {
        r.read_pod(cp.act_logical_id[s]);
        r.read_pod(cp.traj_logical_id[s]);
        r.read_pod(cp.orig_node_logical_id[s]);
        r.read_pod(cp.orig_geom_version[s]);
        r.read_pod(cp.native_time[s]);
        r.read_pod(cp.provenance[s]);
    }
    read_farr(r, cp.credit_weight);
    read_farr(r, cp.consequence_mag);
    read_farr2(r, cp.z_geom);
    read_farr2(r, cp.m_snap);
    read_farr2(r, cp.y_outcome);
}

inline void write_traj_page(so19viv::ByteWriter& w, const TrajectoryPage& tp) {
    w.write_pod(tp.page_idx);
    w.write_pod(tp.active_count);
    for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
        w.write_pod(tp.logical_id[s]);
        w.write_pod(tp.generation[s]);
        w.write_pod(tp.root_act_id[s]);
        w.write_pod(tp.head_act_id[s]);
        w.write_pod(tp.branched_from_act_id[s]);
        w.write_pod(tp.parent_traj_id[s]);
        w.write_pod(tp.converged_into_traj_id[s]);
        w.write_pod(tp.primary_region_id[s]);
        w.write_pod(tp.primary_segment_id[s]);
        w.write_pod(tp.status[s]);
        w.write_pod(tp.length[s]);
        w.write_pod(tp.horizon_depth[s]);
        w.write_pod(tp.max_horizon_budget[s]);
        w.write_pod(tp.revision_count[s]);
        w.write_pod(tp.fork_children_count[s]);
        w.write_pod(tp.created_time[s]);
        w.write_pod(tp.last_active_time[s]);
        w.write_pod(tp.next_ready_time[s]);
    }
    write_farr(w, tp.prob_env);
    write_farr(w, tp.energy);
    write_farr(w, tp.priority);
    write_farr(w, tp.eligibility);
    write_farr(w, tp.cadence_scale);
    write_farr(w, tp.temporal_tau);
    write_farr(w, tp.depth_lambda);
    write_farr(w, tp.uncertainty);
    write_farr(w, tp.cumulative_surprise);
    write_farr(w, tp.expected_info_gain);
    write_farr2(w, tp.z_head);
    write_farr2(w, tp.z_vel);
    write_farr2(w, tp.carried_ctx);
    write_farr2(w, tp.mod_summary);
    write_farr2(w, tp.last_y_pred);
}

inline void read_traj_page(so19viv::ByteReader& r, TrajectoryPage& tp) {
    r.read_pod(tp.page_idx);
    r.read_pod(tp.active_count);
    if (tp.active_count > TRAJ_PAGE_CAP) {
        throw std::runtime_error("SC19V3 invalid TrajectoryPage active_count");
    }
    for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
        r.read_pod(tp.logical_id[s]);
        r.read_pod(tp.generation[s]);
        r.read_pod(tp.root_act_id[s]);
        r.read_pod(tp.head_act_id[s]);
        r.read_pod(tp.branched_from_act_id[s]);
        r.read_pod(tp.parent_traj_id[s]);
        r.read_pod(tp.converged_into_traj_id[s]);
        r.read_pod(tp.primary_region_id[s]);
        r.read_pod(tp.primary_segment_id[s]);
        r.read_pod(tp.status[s]);
        r.read_pod(tp.length[s]);
        r.read_pod(tp.horizon_depth[s]);
        r.read_pod(tp.max_horizon_budget[s]);
        r.read_pod(tp.revision_count[s]);
        r.read_pod(tp.fork_children_count[s]);
        r.read_pod(tp.created_time[s]);
        r.read_pod(tp.last_active_time[s]);
        r.read_pod(tp.next_ready_time[s]);
    }
    read_farr(r, tp.prob_env);
    read_farr(r, tp.energy);
    read_farr(r, tp.priority);
    read_farr(r, tp.eligibility);
    read_farr(r, tp.cadence_scale);
    read_farr(r, tp.temporal_tau);
    read_farr(r, tp.depth_lambda);
    read_farr(r, tp.uncertainty);
    read_farr(r, tp.cumulative_surprise);
    read_farr(r, tp.expected_info_gain);
    read_farr2(r, tp.z_head);
    read_farr2(r, tp.z_vel);
    read_farr2(r, tp.carried_ctx);
    read_farr2(r, tp.mod_summary);
    read_farr2(r, tp.last_y_pred);
}

inline void write_edge_page(so19viv::ByteWriter& w, const EdgePage& ep) {
    w.write_pod(ep.page_idx);
    w.write_pod(ep.active_count);
    for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
        w.write_pod(ep.logical_id[s]);
        w.write_pod(ep.generation[s]);
        w.write_pod(ep.src_node_id[s]);
        w.write_pod(ep.dst_node_id[s]);
        w.write_pod(ep.src_segment_id[s]);
        w.write_pod(ep.dst_segment_id[s]);
        w.write_pod(ep.active[s]);
        w.write_pod(ep.kind[s]);
        w.write_pod(ep.age[s]);
    }
    write_farr(w, ep.weight);
    write_farr(w, ep.eligibility);
    write_farr(w, ep.usage_ema);
    write_farr2(w, ep.delta_z);
}

inline void read_edge_page(so19viv::ByteReader& r, EdgePage& ep) {
    r.read_pod(ep.page_idx);
    r.read_pod(ep.active_count);
    if (ep.active_count > EDGE_PAGE_CAP) {
        throw std::runtime_error("SC19V3 invalid EdgePage active_count");
    }
    for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
        r.read_pod(ep.logical_id[s]);
        r.read_pod(ep.generation[s]);
        r.read_pod(ep.src_node_id[s]);
        r.read_pod(ep.dst_node_id[s]);
        r.read_pod(ep.src_segment_id[s]);
        r.read_pod(ep.dst_segment_id[s]);
        r.read_pod(ep.active[s]);
        r.read_pod(ep.kind[s]);
        r.read_pod(ep.age[s]);
    }
    read_farr(r, ep.weight);
    read_farr(r, ep.eligibility);
    read_farr(r, ep.usage_ema);
    read_farr2(r, ep.delta_z);
}

inline void write_work_item(so19viv::ByteWriter& w, const WorkItem& wi) {
    w.write_pod(wi.op_type);
    w.write_pod(wi.dim_group_id);
    w.write_pod(wi.segment_id);
    w.write_pod(wi.region_id);
    w.write_pod(wi.traj_logical_id);
    w.write_pod(wi.act_logical_id);
    w.write_pod(wi.node_logical_id);
    w.write_pod(wi.ready_time);
    w.write_pod(wi.expire_time);
    w.write_pod(wi.priority);
    w.write_pod(wi.prob_env);
    w.write_pod(wi.is_rare_protected);
    w.write_pod(wi.horizon_step);
    w.write_pod(wi.flags);
}

inline void read_work_item(so19viv::ByteReader& r, WorkItem& wi) {
    r.read_pod(wi.op_type);
    r.read_pod(wi.dim_group_id);
    r.read_pod(wi.segment_id);
    r.read_pod(wi.region_id);
    r.read_pod(wi.traj_logical_id);
    r.read_pod(wi.act_logical_id);
    r.read_pod(wi.node_logical_id);
    r.read_pod(wi.ready_time);
    r.read_pod(wi.expire_time);
    r.read_pod(wi.priority);
    r.read_pod(wi.prob_env);
    r.read_pod(wi.is_rare_protected);
    r.read_pod(wi.horizon_step);
    r.read_pod(wi.flags);
}

inline void write_pending_pred(so19viv::ByteWriter& w, const PendingPrediction& pp) {
    write_bool(w, pp.valid);
    w.write_pod(pp.pred_act_id);
    w.write_pod(pp.traj_id);
    w.write_pod(pp.target_node_id);
    w.write_pod(pp.expected_time);
    w.write_pod(pp.horizon_step);
    w.write_pod(pp.provenance);
    w.write_pod(pp.prob_env);
    w.write_pod(pp.uncertainty);
    write_farr(w, pp.z_pred);
    write_farr(w, pp.y_pred);
    write_farr(w, pp.c_ctx);
}

inline void read_pending_pred(so19viv::ByteReader& r, PendingPrediction& pp) {
    pp.valid = read_bool(r);
    r.read_pod(pp.pred_act_id);
    r.read_pod(pp.traj_id);
    r.read_pod(pp.target_node_id);
    r.read_pod(pp.expected_time);
    r.read_pod(pp.horizon_step);
    r.read_pod(pp.provenance);
    r.read_pod(pp.prob_env);
    r.read_pod(pp.uncertainty);
    read_farr(r, pp.z_pred);
    read_farr(r, pp.y_pred);
    read_farr(r, pp.c_ctx);
}

inline void write_seg_msg_v2(so19viv::ByteWriter& w, const SegmentMessageV2& m) {
    w.write_pod(m.valid);
    w.write_pod(m.src_seg);
    w.write_pod(m.dst_seg);
    w.write_pod(m.src_act_id);
    w.write_pod(m.target_traj_id);
    w.write_pod(m.delivery_time);
    w.write_pod(m.weight);
    w.write_pod(m.priority);
    w.write_pod(m.phase_re);
    w.write_pod(m.phase_im);
    write_farr(w, m.z_hint);
    write_farr(w, m.payload);
}

inline void read_seg_msg_v2(so19viv::ByteReader& r, SegmentMessageV2& m) {
    r.read_pod(m.valid);
    r.read_pod(m.src_seg);
    r.read_pod(m.dst_seg);
    r.read_pod(m.src_act_id);
    r.read_pod(m.target_traj_id);
    r.read_pod(m.delivery_time);
    r.read_pod(m.weight);
    r.read_pod(m.priority);
    r.read_pod(m.phase_re);
    r.read_pod(m.phase_im);
    read_farr(r, m.z_hint);
    read_farr(r, m.payload);
}

inline void write_morpho_proposal(so19viv::ByteWriter& w, const MorphoProposal& mp) {
    w.write_pod(mp.kind);
    w.write_pod(mp.has_ctx);
    w.write_pod(mp.dim_group_id);
    w.write_pod(mp.segment_id);
    w.write_pod(mp.region_id);
    w.write_pod(mp.primary_node_id);
    w.write_pod(mp.secondary_node_id);
    w.write_pod(mp.trigger_act_id);
    w.write_pod(mp.score);
    write_farr(w, mp.z_target);
    write_farr(w, mp.x_proto);
    write_farr(w, mp.c_proto);
    write_farr(w, mp.y_target);
    w.write_pod(mp.consequence_mag);
}

inline void read_morpho_proposal(so19viv::ByteReader& r, MorphoProposal& mp) {
    r.read_pod(mp.kind);
    r.read_pod(mp.has_ctx);
    r.read_pod(mp.dim_group_id);
    r.read_pod(mp.segment_id);
    r.read_pod(mp.region_id);
    r.read_pod(mp.primary_node_id);
    r.read_pod(mp.secondary_node_id);
    r.read_pod(mp.trigger_act_id);
    r.read_pod(mp.score);
    read_farr(r, mp.z_target);
    read_farr(r, mp.x_proto);
    read_farr(r, mp.c_proto);
    read_farr(r, mp.y_target);
    r.read_pod(mp.consequence_mag);
}

inline void write_node_delta(so19viv::ByteWriter& w, const NodeDeltaRecord& nd) {
    w.write_pod(nd.node_logical_id);
    w.write_pod(nd.act_logical_id);
    w.write_pod(nd.lr_eff);
    w.write_pod(nd.err_norm);
    write_farr(w, nd.d_embed);
    write_farr(w, nd.d_y_proto);
    w.write_pod(nd.d_fatigue);
    w.write_pod(nd.d_meta_tag);
}

inline void read_node_delta(so19viv::ByteReader& r, NodeDeltaRecord& nd) {
    r.read_pod(nd.node_logical_id);
    r.read_pod(nd.act_logical_id);
    r.read_pod(nd.lr_eff);
    r.read_pod(nd.err_norm);
    read_farr(r, nd.d_embed);
    read_farr(r, nd.d_y_proto);
    r.read_pod(nd.d_fatigue);
    r.read_pod(nd.d_meta_tag);
}

} // namespace ser_v3

// ============================================================================
// ID Map Verification & Deterministic Reconstruction
// ============================================================================
inline bool verify_id_maps_v3(const ContinuumV2State& st, std::string& err_msg) {
    auto verify_node_map = [&]() -> bool {
        for (uint32_t p = 0; p < st.node_pages.size(); ++p) {
            const NodePage& np = st.node_pages[p];
            for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
                if (np.logical_id[s] == 0) continue;
                Handle64 h{};
                if (!st.node_id_map.lookup(np.logical_id[s], h) ||
                    h.page_idx != p || h.slot_idx != s || h.generation != np.generation[s]) {
                    err_msg = "node_id_map mismatch for logical_id=" + std::to_string(np.logical_id[s]);
                    return false;
                }
            }
        }
        return true;
    };
    auto verify_act_map = [&]() -> bool {
        for (uint32_t p = 0; p < st.act_pages.size(); ++p) {
            const ActivationPage& ap = st.act_pages[p];
            for (uint32_t s = 0; s < ACT_PAGE_CAP; ++s) {
                if (ap.logical_id[s] == 0) continue;
                Handle64 h{};
                if (!st.act_id_map.lookup(ap.logical_id[s], h) ||
                    h.page_idx != p || h.slot_idx != s || h.generation != ap.generation[s]) {
                    err_msg = "act_id_map mismatch for logical_id=" + std::to_string(ap.logical_id[s]);
                    return false;
                }
            }
        }
        return true;
    };
    auto verify_traj_map = [&]() -> bool {
        for (uint32_t p = 0; p < st.traj_pages.size(); ++p) {
            const TrajectoryPage& tp = st.traj_pages[p];
            for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
                if (tp.logical_id[s] == 0) continue;
                Handle64 h{};
                if (!st.traj_id_map.lookup(tp.logical_id[s], h) ||
                    h.page_idx != p || h.slot_idx != s || h.generation != tp.generation[s]) {
                    err_msg = "traj_id_map mismatch for logical_id=" + std::to_string(tp.logical_id[s]);
                    return false;
                }
            }
        }
        return true;
    };
    auto verify_edge_map = [&]() -> bool {
        for (uint32_t p = 0; p < st.edge_pages.size(); ++p) {
            const EdgePage& ep = st.edge_pages[p];
            for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
                if (ep.logical_id[s] == 0 || !ep.active[s]) continue;
                Handle64 h{};
                if (!st.edge_id_map.lookup(ep.logical_id[s], h) ||
                    h.page_idx != p || h.slot_idx != s || h.generation != ep.generation[s]) {
                    err_msg = "edge_id_map mismatch for logical_id=" + std::to_string(ep.logical_id[s]);
                    return false;
                }
            }
        }
        return true;
    };
    return verify_node_map() && verify_act_map() && verify_traj_map() && verify_edge_map();
}

inline void rebuild_id_maps_v3(ContinuumV2State& st) {
    auto next_pow2 = [](size_t n) -> uint32_t {
        uint32_t cap = 64u;
        size_t target = n * 2u + 64u;
        while (static_cast<size_t>(cap) < target && cap < (1u << 24)) cap <<= 1u;
        return cap;
    };

    st.node_id_map.init(next_pow2(st.node_pages.size() * NODE_PAGE_CAP));
    for (uint32_t p = 0; p < st.node_pages.size(); ++p) {
        const NodePage& np = st.node_pages[p];
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (np.logical_id[s] == 0) continue;
            uint32_t flags = (np.status[s] == static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION))
                                 ? HFLAG_PINNED_EXCEPTION
                                 : 0u;
            st.node_id_map.insert(Handle64{np.logical_id[s], p, s, np.generation[s], flags});
        }
    }

    st.act_id_map.init(next_pow2(st.act_pages.size() * ACT_PAGE_CAP));
    for (uint32_t p = 0; p < st.act_pages.size(); ++p) {
        const ActivationPage& ap = st.act_pages[p];
        for (uint32_t s = 0; s < ACT_PAGE_CAP; ++s) {
            if (ap.logical_id[s] == 0) continue;
            uint32_t flags = 0u;
            if (ap.provenance[s] == static_cast<uint8_t>(ProvenanceV2::OBSERVED)) {
                flags |= HFLAG_OBSERVED_IMMUT;
            }
            if ((ap.flags[s] & (1u << 6)) != 0u) {
                flags |= HFLAG_PINNED_EXCEPTION;
            }
            st.act_id_map.insert(Handle64{ap.logical_id[s], p, s, ap.generation[s], flags});
        }
    }

    st.traj_id_map.init(next_pow2(st.traj_pages.size() * TRAJ_PAGE_CAP));
    for (uint32_t p = 0; p < st.traj_pages.size(); ++p) {
        const TrajectoryPage& tp = st.traj_pages[p];
        for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
            if (tp.logical_id[s] == 0) continue;
            st.traj_id_map.insert(Handle64{tp.logical_id[s], p, s, tp.generation[s], 0u});
        }
    }

    st.edge_id_map.init(next_pow2(st.edge_pages.size() * EDGE_PAGE_CAP));
    for (uint32_t p = 0; p < st.edge_pages.size(); ++p) {
        const EdgePage& ep = st.edge_pages[p];
        for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
            if (ep.logical_id[s] == 0 || !ep.active[s]) continue;
            st.edge_id_map.insert(Handle64{ep.logical_id[s], p, s, ep.generation[s], 0u});
        }
    }
}

// ============================================================================
// Core & Morphology Payload Serialization (Split SC19V3 Payloads)
// ============================================================================
inline void serialize_continuum_v3_core(const ContinuumV2State& st, so19viv::ByteWriter& w) {
    w.write_pod(st.native_time);
    w.write_pod(st.geom_version);
    w.write_pod(st.law_version);
    w.write_pod(st.active_region_count);
    w.write_pod(st.active_segment_count);
    w.write_pod(st.next_logical_id);

    ser_v3::write_resource_budget(w, st.budget);
    ser_v3::write_accounting_stats(w, st.stats);
    ser_v3::write_config_v2(w, st.cfg);

    for (int i = 0; i < 4; ++i) w.write_pod(st.rng.s[i]);
    ser_v3::write_running_stats(w, st.mag_stats);
    ser_v3::write_running_stats(w, st.err_stats);

    for (uint32_t r = 0; r < MAX_REGIONS_V2; ++r) {
        ser_v3::write_region_v2(w, st.regions[r]);
    }
    ser_v3::write_slow_manifold_v2(w, st.slow_manifold);
    for (uint32_t p = 0; p < MAX_ORGANS_V2; ++p) {
        ser_v3::write_organ_v2(w, st.organs[p]);
    }
}

inline void deserialize_continuum_v3_core(so19viv::ByteReader& r, ContinuumV2State& st) {
    r.read_pod(st.native_time);
    r.read_pod(st.geom_version);
    r.read_pod(st.law_version);
    r.read_pod(st.active_region_count);
    r.read_pod(st.active_segment_count);
    r.read_pod(st.next_logical_id);
    if (st.active_region_count == 0 || st.active_region_count > MAX_REGIONS_V2) {
        throw std::runtime_error("SC19V3 invalid active_region_count");
    }
    if (st.active_segment_count == 0 || st.active_segment_count > MAX_SEGMENTS_V2) {
        throw std::runtime_error("SC19V3 invalid active_segment_count");
    }

    ser_v3::read_resource_budget(r, st.budget);
    ser_v3::read_accounting_stats(r, st.stats);
    ser_v3::read_config_v2(r, st.cfg);

    for (int i = 0; i < 4; ++i) r.read_pod(st.rng.s[i]);
    ser_v3::read_running_stats(r, st.mag_stats);
    ser_v3::read_running_stats(r, st.err_stats);

    for (uint32_t reg = 0; reg < MAX_REGIONS_V2; ++reg) {
        ser_v3::read_region_v2(r, st.regions[reg]);
    }
    ser_v3::read_slow_manifold_v2(r, st.slow_manifold);
    for (uint32_t p = 0; p < MAX_ORGANS_V2; ++p) {
        ser_v3::read_organ_v2(r, st.organs[p]);
    }
}

inline void serialize_continuum_v3_morpho(const ContinuumV2State& st, so19viv::ByteWriter& w) {
    // 1. Extensible Page Pools
    uint32_t n_node_pages = static_cast<uint32_t>(st.node_pages.size());
    w.write_pod(n_node_pages);
    for (uint32_t i = 0; i < n_node_pages; ++i) ser_v3::write_node_page(w, st.node_pages[i]);

    uint32_t n_act_pages = static_cast<uint32_t>(st.act_pages.size());
    w.write_pod(n_act_pages);
    for (uint32_t i = 0; i < n_act_pages; ++i) ser_v3::write_activation_page(w, st.act_pages[i]);

    uint32_t n_traj_pages = static_cast<uint32_t>(st.traj_pages.size());
    w.write_pod(n_traj_pages);
    for (uint32_t i = 0; i < n_traj_pages; ++i) ser_v3::write_traj_page(w, st.traj_pages[i]);

    uint32_t n_edge_pages = static_cast<uint32_t>(st.edge_pages.size());
    w.write_pod(n_edge_pages);
    for (uint32_t i = 0; i < n_edge_pages; ++i) ser_v3::write_edge_page(w, st.edge_pages[i]);

    uint32_t n_cold_pages = static_cast<uint32_t>(st.cold_pages.size());
    w.write_pod(n_cold_pages);
    for (uint32_t i = 0; i < n_cold_pages; ++i) ser_v3::write_cold_page(w, st.cold_pages[i]);

    uint32_t n_dim_pages = static_cast<uint32_t>(st.dim_group_pages.size());
    w.write_pod(n_dim_pages);
    for (uint32_t i = 0; i < n_dim_pages; ++i) ser_v3::write_dim_group_page(w, st.dim_group_pages[i]);

    // 2. IdMapTables
    ser_v3::write_id_map(w, st.node_id_map);
    ser_v3::write_id_map(w, st.act_id_map);
    ser_v3::write_id_map(w, st.traj_id_map);
    ser_v3::write_id_map(w, st.edge_id_map);

    // 3. Versioned NodeRemapRecords
    uint32_t n_remaps = static_cast<uint32_t>(st.remaps.size());
    w.write_pod(n_remaps);
    for (uint32_t i = 0; i < n_remaps; ++i) {
        const NodeRemapRecord& rm = st.remaps[i];
        w.write_pod(rm.old_node_logical_id);
        w.write_pod(rm.new_node_logical_id);
        w.write_pod(rm.from_geom_version);
        w.write_pod(rm.to_geom_version);
        w.write_pod(rm.native_time);
    }

    // 4. PhysicalSegmentV2[MAX_SEGMENTS_V2] & auxiliary segment page indices
    for (uint32_t s = 0; s < MAX_SEGMENTS_V2; ++s) {
        ser_v3::write_segment_v2(w, st.segments[s]);
    }
    for (uint32_t s = 0; s < MAX_SEGMENTS_V2; ++s) {
        uint32_t n_extra = static_cast<uint32_t>(st.seg_extra_node_pages[s].size());
        w.write_pod(n_extra);
        for (uint32_t i = 0; i < n_extra; ++i) w.write_pod(st.seg_extra_node_pages[s][i]);
    }
    for (uint32_t s = 0; s < MAX_SEGMENTS_V2; ++s) {
        uint32_t n_segedge = static_cast<uint32_t>(st.seg_edge_pages[s].size());
        w.write_pod(n_segedge);
        for (uint32_t i = 0; i < n_segedge; ++i) w.write_pod(st.seg_edge_pages[s][i]);
    }

    // 5. Runnable frontier & compacted batch items
    uint32_t n_frontier = static_cast<uint32_t>(st.frontier.size());
    w.write_pod(n_frontier);
    for (uint32_t i = 0; i < n_frontier; ++i) ser_v3::write_work_item(w, st.frontier[i]);

    uint32_t n_compacted = static_cast<uint32_t>(st.compacted_batch_items.size());
    w.write_pod(n_compacted);
    for (uint32_t i = 0; i < n_compacted; ++i) ser_v3::write_work_item(w, st.compacted_batch_items[i]);

    // 6. PendingPredictions
    uint32_t n_preds = static_cast<uint32_t>(st.pending_preds.size());
    w.write_pod(n_preds);
    for (uint32_t i = 0; i < n_preds; ++i) ser_v3::write_pending_pred(w, st.pending_preds[i]);

    // 7. SegmentMessageV2s
    uint32_t n_smsgs = static_cast<uint32_t>(st.seg_messages.size());
    w.write_pod(n_smsgs);
    for (uint32_t i = 0; i < n_smsgs; ++i) ser_v3::write_seg_msg_v2(w, st.seg_messages[i]);

    // 8. Pending MorphoProposals
    uint32_t n_mprops = static_cast<uint32_t>(st.morpho_proposals.size());
    w.write_pod(n_mprops);
    for (uint32_t i = 0; i < n_mprops; ++i) ser_v3::write_morpho_proposal(w, st.morpho_proposals[i]);

    // 9. NodeDeltaRecords
    uint32_t n_deltas = static_cast<uint32_t>(st.delta_records.size());
    w.write_pod(n_deltas);
    for (uint32_t i = 0; i < n_deltas; ++i) ser_v3::write_node_delta(w, st.delta_records[i]);
}

inline void deserialize_continuum_v3_morpho(
    so19viv::ByteReader& r,
    ContinuumV2State& st,
    bool verify_id_maps = true)
{
    auto read_count = [&](uint32_t max_cap, const char* label) -> uint32_t {
        uint32_t n = 0;
        r.read_pod(n);
        if (n > max_cap) {
            throw std::runtime_error(std::string("SC19V3 count exceeds safety bound for ") + label);
        }
        return n;
    };

    uint32_t n_node_pages = read_count(1u << 16, "node_pages");
    st.node_pages.resize(n_node_pages);
    for (uint32_t i = 0; i < n_node_pages; ++i) ser_v3::read_node_page(r, st.node_pages[i]);

    uint32_t n_act_pages = read_count(1u << 18, "act_pages");
    st.act_pages.resize(n_act_pages);
    for (uint32_t i = 0; i < n_act_pages; ++i) ser_v3::read_activation_page(r, st.act_pages[i]);

    uint32_t n_traj_pages = read_count(1u << 16, "traj_pages");
    st.traj_pages.resize(n_traj_pages);
    for (uint32_t i = 0; i < n_traj_pages; ++i) ser_v3::read_traj_page(r, st.traj_pages[i]);

    uint32_t n_edge_pages = read_count(1u << 18, "edge_pages");
    st.edge_pages.resize(n_edge_pages);
    for (uint32_t i = 0; i < n_edge_pages; ++i) ser_v3::read_edge_page(r, st.edge_pages[i]);

    uint32_t n_cold_pages = read_count(1u << 18, "cold_pages");
    st.cold_pages.resize(n_cold_pages);
    for (uint32_t i = 0; i < n_cold_pages; ++i) ser_v3::read_cold_page(r, st.cold_pages[i]);

    uint32_t n_dim_pages = read_count(1u << 16, "dim_group_pages");
    st.dim_group_pages.resize(n_dim_pages);
    for (uint32_t i = 0; i < n_dim_pages; ++i) ser_v3::read_dim_group_page(r, st.dim_group_pages[i]);

    ser_v3::read_id_map(r, st.node_id_map);
    ser_v3::read_id_map(r, st.act_id_map);
    ser_v3::read_id_map(r, st.traj_id_map);
    ser_v3::read_id_map(r, st.edge_id_map);

    uint32_t n_remaps = read_count(1u << 22, "remaps");
    st.remaps.resize(n_remaps);
    for (uint32_t i = 0; i < n_remaps; ++i) {
        NodeRemapRecord& rm = st.remaps[i];
        r.read_pod(rm.old_node_logical_id);
        r.read_pod(rm.new_node_logical_id);
        r.read_pod(rm.from_geom_version);
        r.read_pod(rm.to_geom_version);
        r.read_pod(rm.native_time);
    }

    for (uint32_t s = 0; s < MAX_SEGMENTS_V2; ++s) {
        ser_v3::read_segment_v2(r, st.segments[s]);
    }
    for (uint32_t s = 0; s < MAX_SEGMENTS_V2; ++s) {
        uint32_t n_extra = read_count(1u << 16, "seg_extra_node_pages");
        st.seg_extra_node_pages[s].resize(n_extra);
        for (uint32_t i = 0; i < n_extra; ++i) r.read_pod(st.seg_extra_node_pages[s][i]);
    }
    for (uint32_t s = 0; s < MAX_SEGMENTS_V2; ++s) {
        uint32_t n_segedge = read_count(1u << 18, "seg_edge_pages");
        st.seg_edge_pages[s].resize(n_segedge);
        for (uint32_t i = 0; i < n_segedge; ++i) r.read_pod(st.seg_edge_pages[s][i]);
    }

    uint32_t n_frontier = read_count(1u << 20, "frontier");
    st.frontier.resize(n_frontier);
    for (uint32_t i = 0; i < n_frontier; ++i) ser_v3::read_work_item(r, st.frontier[i]);

    uint32_t n_compacted = read_count(1u << 20, "compacted_batch_items");
    st.compacted_batch_items.resize(n_compacted);
    for (uint32_t i = 0; i < n_compacted; ++i) ser_v3::read_work_item(r, st.compacted_batch_items[i]);

    uint32_t n_preds = read_count(1u << 20, "pending_preds");
    st.pending_preds.resize(n_preds);
    for (uint32_t i = 0; i < n_preds; ++i) ser_v3::read_pending_pred(r, st.pending_preds[i]);

    uint32_t n_smsgs = read_count(1u << 20, "seg_messages");
    st.seg_messages.resize(n_smsgs);
    for (uint32_t i = 0; i < n_smsgs; ++i) ser_v3::read_seg_msg_v2(r, st.seg_messages[i]);

    uint32_t n_mprops = read_count(1u << 20, "morpho_proposals");
    st.morpho_proposals.resize(n_mprops);
    for (uint32_t i = 0; i < n_mprops; ++i) ser_v3::read_morpho_proposal(r, st.morpho_proposals[i]);

    uint32_t n_deltas = read_count(1u << 20, "delta_records");
    st.delta_records.resize(n_deltas);
    for (uint32_t i = 0; i < n_deltas; ++i) ser_v3::read_node_delta(r, st.delta_records[i]);

    if (verify_id_maps) {
        std::string err_msg;
        if (!verify_id_maps_v3(st, err_msg)) {
            throw std::runtime_error("SC19V3 IdMapTable verification failed: " + err_msg);
        }
    }
}

// ============================================================================
// SC19V3 Envelope Wrap, Fail-Closed Unwrap & Atomic Publish
// ============================================================================
inline std::array<uint8_t, 32> compute_sc19_v3_envelope_digest(
    const Sc19V3Header& hdr,
    const uint8_t* core_data,
    size_t core_len,
    const uint8_t* morpho_data,
    size_t morpho_len
) {
    so19viv::Sha256 ctx;
    ctx.update(reinterpret_cast<const uint8_t*>(&hdr), offsetof(Sc19V3Header, core_sha256));
    if (core_len > 0 && core_data != nullptr) ctx.update(core_data, core_len);
    if (morpho_len > 0 && morpho_data != nullptr) ctx.update(morpho_data, morpho_len);
    return ctx.digest();
}

inline std::vector<uint8_t> wrap_sc19_v3_checkpoint(
    const ContinuumV2State& st,
    const std::vector<uint8_t>& core_payload,
    const std::vector<uint8_t>& morpho_payload,
    const so19viv::Sc19MorphologyMeta& morpho_meta = {},
    uint32_t substrate_id = SC19_SUBSTRATE_CONTINUUM_V2,
    uint64_t tick = 0
) {
    Sc19V3Header hdr{};
    std::memcpy(hdr.magic, SC19_V3_MAGIC, 8);
    hdr.schema_version = SC19_V3_SCHEMA_VERSION;
    hdr.substrate_id = substrate_id;
    hdr.geom_version = st.geom_version;
    hdr.law_version = st.law_version;
    hdr.active_region_count = st.active_region_count;
    hdr.active_segment_count = st.active_segment_count;
    hdr.tick = tick;
    hdr.native_time = st.native_time;
    hdr.next_logical_id = st.next_logical_id;
    hdr.flags = so19viv::SC19_FLAG_HAS_MORPHO;
    if (morpho_meta.plasticity_frozen || (st.cfg.global_freeze_mask & FREEZE_WEIGHTS) != 0u) {
        hdr.flags |= so19viv::SC19_FLAG_PLASTICITY_FROZEN;
    }
    if (morpho_meta.morphology_frozen || (st.cfg.global_freeze_mask & FREEZE_MORPHO_TOPO) != 0u) {
        hdr.flags |= so19viv::SC19_FLAG_MORPHOLOGY_FROZEN;
    }
    hdr.reserved = 0;
    hdr.budget = st.budget;
    hdr.accounting = st.stats;
    hdr.config = st.cfg;
    hdr.core_payload_bytes = static_cast<uint64_t>(core_payload.size());
    hdr.morpho_payload_bytes = static_cast<uint64_t>(morpho_payload.size());
    hdr.node_count = morpho_meta.node_count;
    hdr.edge_count = morpho_meta.edge_count;

    auto ch = so19viv::Sha256::hash_bytes(core_payload.data(), core_payload.size());
    auto mh = so19viv::Sha256::hash_bytes(morpho_payload.data(), morpho_payload.size());
    std::memcpy(hdr.core_sha256, ch.data(), 32);
    std::memcpy(hdr.morpho_sha256, mh.data(), 32);

    auto eh = compute_sc19_v3_envelope_digest(
        hdr, core_payload.data(), core_payload.size(), morpho_payload.data(), morpho_payload.size());
    std::memcpy(hdr.envelope_sha256, eh.data(), 32);

    std::vector<uint8_t> out(sizeof(Sc19V3Header) + core_payload.size() + morpho_payload.size());
    std::memcpy(out.data(), &hdr, sizeof(Sc19V3Header));
    size_t offset = sizeof(Sc19V3Header);
    if (!core_payload.empty()) {
        std::memcpy(out.data() + offset, core_payload.data(), core_payload.size());
        offset += core_payload.size();
    }
    if (!morpho_payload.empty()) {
        std::memcpy(out.data() + offset, morpho_payload.data(), morpho_payload.size());
    }
    return out;
}

inline Sc19V3Unwrapped unwrap_sc19_v3_checkpoint(
    const std::vector<uint8_t>& raw,
    uint32_t expected_substrate_id = SC19_SUBSTRATE_CONTINUUM_V2
) {
    if (raw.size() < sizeof(Sc19V3Header)) {
        throw std::runtime_error("SC19V3 checkpoint rejected: truncated header");
    }
    Sc19V3Header hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(Sc19V3Header));
    if (std::memcmp(hdr.magic, SC19_V3_MAGIC, 8) != 0) {
        throw std::runtime_error("SC19V3 checkpoint rejected: invalid magic header");
    }
    if (hdr.schema_version != SC19_V3_SCHEMA_VERSION) {
        throw std::runtime_error("SC19V3 checkpoint rejected: incompatible schema_version=" +
                                 std::to_string(hdr.schema_version));
    }
    if (hdr.substrate_id != expected_substrate_id) {
        throw std::runtime_error("SC19V3 checkpoint rejected: incompatible substrate_id=" +
                                 std::to_string(hdr.substrate_id));
    }

    const size_t body_avail = raw.size() - sizeof(Sc19V3Header);
    if (hdr.core_payload_bytes > body_avail ||
        hdr.morpho_payload_bytes > (body_avail - static_cast<size_t>(hdr.core_payload_bytes)) ||
        static_cast<size_t>(hdr.core_payload_bytes + hdr.morpho_payload_bytes) != body_avail) {
        throw std::runtime_error("SC19V3 checkpoint rejected: size mismatch / truncated or trailing bytes");
    }

    const uint8_t* core_ptr = raw.data() + sizeof(Sc19V3Header);
    const size_t core_len = static_cast<size_t>(hdr.core_payload_bytes);
    const uint8_t* morpho_ptr = core_ptr + core_len;
    const size_t morpho_len = static_cast<size_t>(hdr.morpho_payload_bytes);

    auto actual_core_h = so19viv::Sha256::hash_bytes(core_ptr, core_len);
    if (std::memcmp(actual_core_h.data(), hdr.core_sha256, 32) != 0) {
        throw std::runtime_error("SC19V3 checkpoint rejected: core payload SHA-256 mismatch");
    }
    auto actual_morpho_h = so19viv::Sha256::hash_bytes(morpho_ptr, morpho_len);
    if (std::memcmp(actual_morpho_h.data(), hdr.morpho_sha256, 32) != 0) {
        throw std::runtime_error("SC19V3 checkpoint rejected: morphology payload SHA-256 mismatch");
    }
    auto actual_env_h = compute_sc19_v3_envelope_digest(hdr, core_ptr, core_len, morpho_ptr, morpho_len);
    if (std::memcmp(actual_env_h.data(), hdr.envelope_sha256, 32) != 0) {
        throw std::runtime_error("SC19V3 checkpoint rejected: envelope SHA-256 mismatch");
    }

    Sc19V3Unwrapped out;
    out.header = hdr;
    out.core_payload.assign(core_ptr, core_ptr + core_len);
    out.morpho_payload.assign(morpho_ptr, morpho_ptr + morpho_len);
    out.core_sha256_hex = so19viv::Sha256::to_hex(actual_core_h);
    out.morpho_sha256_hex = so19viv::Sha256::to_hex(actual_morpho_h);
    out.bin_sha256_hex = so19viv::Sha256::hash_hex(raw.data(), raw.size());
    return out;
}

inline Sc19V3Unwrapped load_and_verify_checkpoint_fail_closed_v3(
    const std::filesystem::path& bin_path,
    uint32_t expected_substrate_id,
    std::string& out_bin_sha256
) {
    std::filesystem::path man_path = so19viv::manifest_path_for_bin(bin_path);
    if (!std::filesystem::exists(man_path)) {
        throw std::runtime_error("Resume SC19V3 checkpoint missing sibling manifest: " + man_path.string());
    }
    so19viv::JsonVal jm = so19viv::JsonParser(so19viv::read_file_string(man_path)).parse();
    if (jm.type != so19viv::JsonVal::Object) {
        throw std::runtime_error("Checkpoint manifest is not a JSON object: " + man_path.string());
    }
    std::string expected_sha = jm.get_str("bin_sha256");
    if (expected_sha.size() != 64) {
        throw std::runtime_error("Checkpoint manifest missing valid bin_sha256: " + man_path.string());
    }
    if (jm.has("envelope_format") && jm.get_str("envelope_format") != "SC19V3") {
        throw std::runtime_error("Checkpoint manifest envelope_format mismatch: " + jm.get_str("envelope_format"));
    }
    int64_t expected_bytes = static_cast<int64_t>(jm.get_num("bin_bytes", -1.0));
    if (expected_bytes <= 0) {
        throw std::runtime_error("Checkpoint manifest missing positive bin_bytes: " + man_path.string());
    }

    std::vector<uint8_t> raw = so19viv::read_file_bytes(bin_path);
    if (static_cast<int64_t>(raw.size()) != expected_bytes) {
        throw std::runtime_error("Checkpoint bin_bytes mismatch against manifest");
    }
    std::string actual_sha = so19viv::Sha256::hash_hex(raw.data(), raw.size());
    if (actual_sha != expected_sha) {
        throw std::runtime_error("Checkpoint bin_sha256 mismatch against manifest");
    }
    out_bin_sha256 = actual_sha;

    Sc19V3Unwrapped unwrapped = unwrap_sc19_v3_checkpoint(raw, expected_substrate_id);
    if (jm.has("core_sha256") && jm.get_str("core_sha256") != unwrapped.core_sha256_hex) {
        throw std::runtime_error("Checkpoint manifest core_sha256 mismatch");
    }
    if (jm.has("morpho_sha256") && jm.get_str("morpho_sha256") != unwrapped.morpho_sha256_hex) {
        throw std::runtime_error("Checkpoint manifest morpho_sha256 mismatch");
    }
    return unwrapped;
}

inline so19viv::CkptPublishResult publish_atomic_checkpoint_v3(
    const std::filesystem::path& ind_dir,
    const so19viv::IndividualMetaInfo& info,
    uint64_t seq,
    uint32_t substrate_id,
    const std::string& substrate_name,
    const std::string& backend_name,
    uint64_t seed,
    int64_t tick,
    int64_t exper_events,
    double active_compute_sec,
    double wall_elapsed_sec,
    const std::string& rng_state_sha256,
    bool is_milestone,
    const std::string& reason,
    const ContinuumV2State& st,
    const std::vector<uint8_t>& core_payload,
    const std::vector<uint8_t>& morpho_payload,
    const so19viv::Sc19MorphologyMeta& morpho_meta
) {
    std::vector<uint8_t> env = wrap_sc19_v3_checkpoint(
        st, core_payload, morpho_payload, morpho_meta, substrate_id,
        static_cast<uint64_t>(std::max<int64_t>(0, tick)));
    std::string bin_sha = so19viv::Sha256::hash_hex(env.data(), env.size());
    std::string core_sha = so19viv::Sha256::hash_hex(core_payload.data(), core_payload.size());
    std::string morpho_sha = so19viv::Sha256::hash_hex(morpho_payload.data(), morpho_payload.size());

    std::string ckpt_id = so19viv::make_ckpt_id(seq, tick);
    std::string bin_name = ckpt_id + ".bin";
    std::string man_name = ckpt_id + ".manifest.json";
    auto cdir = ind_dir / "checkpoints";
    auto bin_p = cdir / bin_name;
    auto man_p = cdir / man_name;
    auto latest_p = cdir / "latest.json";

    // 1. Atomic .bin write (<path>.tmp.<pid> -> fsync -> rename + dir fsync)
    so19viv::atomic_write_bytes(bin_p, env.data(), env.size());

    std::string now_utc = so19viv::format_utc_iso8601();

    // 2. Atomic .manifest.json write
    std::ostringstream man;
    man << std::fixed << std::setprecision(6);
    man << "{\n"
        << "  \"schema_version\": \"3.0\",\n"
        << "  \"envelope_format\": \"SC19V3\",\n"
        << "  \"ckpt_id\": \"" << so19viv::json_escape(ckpt_id) << "\",\n"
        << "  \"seq\": " << seq << ",\n"
        << "  \"tick\": " << tick << ",\n"
        << "  \"native_time\": " << st.native_time << ",\n"
        << "  \"geom_version\": " << st.geom_version << ",\n"
        << "  \"law_version\": " << st.law_version << ",\n"
        << "  \"next_logical_id\": " << st.next_logical_id << ",\n"
        << "  \"active_segment_count\": " << st.active_segment_count << ",\n"
        << "  \"individual_id\": \"" << so19viv::json_escape(info.individual_id) << "\",\n"
        << "  \"root_id\": \"" << so19viv::json_escape(info.root_id) << "\",\n"
        << "  \"bin_filename\": \"" << so19viv::json_escape(bin_name) << "\",\n"
        << "  \"bin_sha256\": \"" << bin_sha << "\",\n"
        << "  \"bin_bytes\": " << env.size() << ",\n"
        << "  \"core_bytes\": " << core_payload.size() << ",\n"
        << "  \"core_sha256\": \"" << core_sha << "\",\n"
        << "  \"morpho_bytes\": " << morpho_payload.size() << ",\n"
        << "  \"morpho_sha256\": \"" << morpho_sha << "\",\n"
        << "  \"morpho_nodes\": " << morpho_meta.node_count << ",\n"
        << "  \"morpho_edges\": " << morpho_meta.edge_count << ",\n"
        << "  \"created_utc\": \"" << now_utc << "\",\n"
        << "  \"active_compute_sec\": " << active_compute_sec << ",\n"
        << "  \"wall_elapsed_sec\": " << wall_elapsed_sec << ",\n"
        << "  \"experiential_events\": " << exper_events << ",\n"
        << "  \"substrate_name\": \"" << so19viv::json_escape(substrate_name) << "\",\n"
        << "  \"substrate_version\": \"" << so19viv::json_escape(info.substrate_version) << "\",\n"
        << "  \"dtype\": \"f32\",\n"
        << "  \"backend\": \"" << so19viv::json_escape(backend_name) << "\",\n"
        << "  \"seed\": " << seed << ",\n"
        << "  \"rng_state_sha256\": \"" << so19viv::json_escape(rng_state_sha256) << "\",\n"
        << "  \"morphology_stats\": {\n"
        << "    \"node_count\": " << morpho_meta.node_count << ",\n"
        << "    \"edge_count\": " << morpho_meta.edge_count << ",\n"
        << "    \"mean_local_dim\": " << morpho_meta.mean_local_dim << ",\n"
        << "    \"effective_rank\": " << morpho_meta.effective_rank << ",\n"
        << "    \"num_splits\": " << morpho_meta.num_splits << ",\n"
        << "    \"num_merges\": " << morpho_meta.num_merges << ",\n"
        << "    \"num_prunes\": " << morpho_meta.num_prunes << ",\n"
        << "    \"active_law\": \"" << so19viv::json_escape(morpho_meta.active_law) << "\",\n"
        << "    \"law_blend_alpha\": " << morpho_meta.law_blend_alpha << ",\n"
        << "    \"tempo_vs_tau\": " << morpho_meta.tempo_vs_tau << ",\n"
        << "    \"modulation_gain\": " << morpho_meta.modulation_gain << ",\n"
        << "    \"plasticity_frozen\": " << (morpho_meta.plasticity_frozen ? "true" : "false") << ",\n"
        << "    \"morphology_frozen\": " << (morpho_meta.morphology_frozen ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"is_genesis\": " << (seq == 1 ? "true" : "false") << ",\n"
        << "  \"is_milestone\": " << (is_milestone ? "true" : "false") << ",\n"
        << "  \"reason\": \"" << so19viv::json_escape(reason) << "\"\n"
        << "}\n";
    so19viv::atomic_write_string(man_p, man.str());

    // 3. Atomic latest.json write
    std::ostringstream lat;
    lat << "{\n"
        << "  \"schema_version\": \"3.0\",\n"
        << "  \"ckpt_id\": \"" << so19viv::json_escape(ckpt_id) << "\",\n"
        << "  \"seq\": " << seq << ",\n"
        << "  \"tick\": " << tick << ",\n"
        << "  \"bin_filename\": \"" << so19viv::json_escape(bin_name) << "\",\n"
        << "  \"manifest_filename\": \"" << so19viv::json_escape(man_name) << "\",\n"
        << "  \"bin_sha256\": \"" << bin_sha << "\",\n"
        << "  \"updated_utc\": \"" << now_utc << "\"\n"
        << "}\n";
    so19viv::atomic_write_string(latest_p, lat.str());

    return {ckpt_id, seq, bin_p.string(), man_p.string(), bin_sha, env.size()};
}

// ============================================================================
// Schema & Capacity Migration Support (migrate_and_restore_v3)
// ============================================================================
// Restores a verified SC19V3 checkpoint into a larger ResourceBudget or
// repartitioned segment count while preserving 100% of:
//   - logical_ids across nodes, activations, trajectories, edges
//   - generations across all slots & Handle64 mappings
//   - orig_node_logical_ids & orig_geom_versions in ActivationPages & ColdSummaryPages
//   - NodeRemapRecords
//   - All acquired prototypes, embeddings, velocities, precisions, subspaces,
//     SlowManifoldV2, RegionV2 states, OrganPortV2 trust, frontier & predictions
// ============================================================================
inline void repartition_segments_preserve_identity(
    ContinuumV2State& st,
    uint32_t old_segment_count,
    uint32_t new_segment_count
) {
    if (new_segment_count == 0 || new_segment_count > MAX_SEGMENTS_V2) {
        throw std::runtime_error("SC19V3 migration: target_segment_count out of [1, MAX_SEGMENTS_V2]");
    }
    if (new_segment_count == old_segment_count) {
        return;
    }

    auto map_seg = [&](uint32_t old_seg, uint64_t logical_id) -> uint32_t {
        if (logical_id != 0) {
            return static_cast<uint32_t>((old_seg + (logical_id / std::max(1u, old_segment_count)) * old_segment_count) %
                                         new_segment_count);
        }
        return old_seg % new_segment_count;
    };

    // Preserve old segment inbox energies/accums across repartitioning
    PhysicalSegmentV2 old_segs[MAX_SEGMENTS_V2]{};
    for (uint32_t s = 0; s < MAX_SEGMENTS_V2; ++s) {
        old_segs[s] = st.segments[s];
        PhysicalSegmentV2 fresh{};
        fresh.seg_id = s;
        st.segments[s] = fresh;
        st.seg_extra_node_pages[s].clear();
        st.seg_edge_pages[s].clear();
    }
    for (uint32_t os = 0; os < old_segment_count && os < MAX_SEGMENTS_V2; ++os) {
        uint32_t ns = os % new_segment_count;
        st.segments[ns].inbox_energy += old_segs[os].inbox_energy;
        st.segments[ns].activity_energy += old_segs[os].activity_energy;
        st.segments[ns].last_active_time = std::max(st.segments[ns].last_active_time, old_segs[os].last_active_time);
        for (uint32_t d = 0; d < D_CARRY_V2; ++d) {
            st.segments[ns].inbox_accum[d] += old_segs[os].inbox_accum[d];
        }
    }

    // 1. Repartition live NodePage slots while preserving 100% of logical_id, generation, and acquired state
    std::array<std::array<float, DIM_TILE>, MAX_SEGMENTS_V2> seg_centroid_sum{};
    std::array<uint32_t, MAX_SEGMENTS_V2> seg_counts{};

    for (uint32_t p = 0; p < st.node_pages.size(); ++p) {
        NodePage& np = st.node_pages[p];
        std::array<bool, MAX_SEGMENTS_V2> page_registered_for_seg{};
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (np.logical_id[s] == 0 || np.status[s] == static_cast<uint8_t>(NodeStatusV2::UNUSED)) {
                continue;
            }
            uint32_t new_seg = map_seg(np.segment_id[s], np.logical_id[s]);
            np.segment_id[s] = new_seg;

            if (np.status[s] != static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE)) {
                st.segments[new_seg].active_node_count++;
                seg_counts[new_seg]++;
                for (uint32_t d = 0; d < DIM_TILE; ++d) {
                    seg_centroid_sum[new_seg][d] += np.embed[s][d];
                }
            }
            if (!page_registered_for_seg[new_seg]) {
                if (st.segments[new_seg].local_page_count < 8u) {
                    st.segments[new_seg].local_node_pages[st.segments[new_seg].local_page_count++] = p;
                } else {
                    st.seg_extra_node_pages[new_seg].push_back(p);
                }
                page_registered_for_seg[new_seg] = true;
            }
        }
    }

    for (uint32_t s = 0; s < new_segment_count; ++s) {
        if (seg_counts[s] > 0) {
            float inv = 1.0f / static_cast<float>(seg_counts[s]);
            for (uint32_t d = 0; d < DIM_TILE; ++d) {
                st.segments[s].centroid_geom[d] = seg_centroid_sum[s][d] * inv;
            }
        }
        // Build sparse neighbor ring/local topology
        uint32_t nb_cnt = 0;
        for (uint32_t off = 1; off <= 4 && off < new_segment_count && nb_cnt < 8u; ++off) {
            st.segments[s].neighbor_segs[nb_cnt++] = (s + off) % new_segment_count;
        }
        st.segments[s].neighbor_seg_count = nb_cnt;
    }

    // 2. Update EdgePage src/dst segment routing caches & rebuild seg_edge_pages
    for (uint32_t p = 0; p < st.edge_pages.size(); ++p) {
        EdgePage& ep = st.edge_pages[p];
        std::array<bool, MAX_SEGMENTS_V2> edge_page_registered{};
        for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
            if (!ep.active[s] || ep.logical_id[s] == 0) continue;
            Handle64 snh{}, dnh{};
            if (st.resolve_node_handle(ep.src_node_id[s], snh, true)) {
                ep.src_segment_id[s] = st.node_pages[snh.page_idx].segment_id[snh.slot_idx];
            } else {
                ep.src_segment_id[s] %= new_segment_count;
            }
            if (st.resolve_node_handle(ep.dst_node_id[s], dnh, true)) {
                ep.dst_segment_id[s] = st.node_pages[dnh.page_idx].segment_id[dnh.slot_idx];
            } else {
                ep.dst_segment_id[s] %= new_segment_count;
            }
            const uint32_t es = ep.src_segment_id[s];
            if (es < MAX_SEGMENTS_V2 && !edge_page_registered[es]) {
                st.seg_edge_pages[es].push_back(p);
                edge_page_registered[es] = true;
            }
        }
    }

    // 3. Update TrajectoryPage primary_segment_id (preserving logical_id, generation, ancestry, state)
    for (uint32_t p = 0; p < st.traj_pages.size(); ++p) {
        TrajectoryPage& tp = st.traj_pages[p];
        for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
            if (tp.logical_id[s] == 0 || tp.status[s] == static_cast<uint8_t>(TrajectoryStatusV2::EMPTY)) {
                continue;
            }
            bool resolved = false;
            Handle64 ah{};
            if (tp.head_act_id[s] != 0 && st.resolve_act_handle(tp.head_act_id[s], ah)) {
                const ActivationPage& ap = st.act_pages[ah.page_idx];
                Handle64 nh{};
                if (st.resolve_node_handle(ap.orig_node_logical_id[ah.slot_idx], nh, true)) {
                    tp.primary_segment_id[s] = st.node_pages[nh.page_idx].segment_id[nh.slot_idx];
                    resolved = true;
                }
            }
            if (!resolved) {
                tp.primary_segment_id[s] = map_seg(tp.primary_segment_id[s], tp.logical_id[s]);
            }
        }
    }

    // 4. Update ActivationPage segment_id cache WITHOUT touching orig_node_logical_id or orig_geom_version!
    for (uint32_t p = 0; p < st.act_pages.size(); ++p) {
        ActivationPage& ap = st.act_pages[p];
        for (uint32_t s = 0; s < ACT_PAGE_CAP; ++s) {
            if (ap.logical_id[s] == 0) continue;
            Handle64 nh{};
            if (ap.orig_node_logical_id[s] != 0 && st.resolve_node_handle(ap.orig_node_logical_id[s], nh, true)) {
                ap.segment_id[s] = st.node_pages[nh.page_idx].segment_id[nh.slot_idx];
            } else {
                ap.segment_id[s] %= new_segment_count;
            }
        }
    }

    // 5. Update queued WorkItems & SegmentMessageV2s
    auto remap_work_items = [&](std::vector<WorkItem>& items) {
        for (WorkItem& wi : items) {
            Handle64 nh{};
            if (wi.node_logical_id != 0 && st.resolve_node_handle(wi.node_logical_id, nh, true)) {
                wi.segment_id = st.node_pages[nh.page_idx].segment_id[nh.slot_idx];
                continue;
            }
            wi.segment_id = map_seg(wi.segment_id, wi.node_logical_id ? wi.node_logical_id : wi.traj_logical_id);
        }
    };
    remap_work_items(st.frontier);
    remap_work_items(st.compacted_batch_items);

    for (SegmentMessageV2& msg : st.seg_messages) {
        if (!msg.valid) continue;
        msg.src_seg %= new_segment_count;
        msg.dst_seg %= new_segment_count;
    }
    for (MorphoProposal& mp : st.morpho_proposals) {
        Handle64 nh{};
        if (mp.primary_node_id != 0 && st.resolve_node_handle(mp.primary_node_id, nh, true)) {
            mp.segment_id = st.node_pages[nh.page_idx].segment_id[nh.slot_idx];
            continue;
        }
        mp.segment_id %= new_segment_count;
    }

    st.active_segment_count = new_segment_count;
}

inline void migrate_and_restore_v3(
    const Sc19V3Unwrapped& unwrapped,
    ContinuumV2State& dst_state,
    const MigrationOptionsV3& opts = {},
    MigrationReportV3* out_report = nullptr
) {
    ContinuumV2State restored;
    {
        so19viv::ByteReader cr(unwrapped.core_payload.data(), unwrapped.core_payload.size());
        deserialize_continuum_v3_core(cr, restored);
        if (cr.remaining() != 0) {
            throw std::runtime_error("SC19V3 migration rejected: trailing bytes in core payload");
        }
    }
    {
        so19viv::ByteReader mr(unwrapped.morpho_payload.data(), unwrapped.morpho_payload.size());
        deserialize_continuum_v3_morpho(mr, restored, opts.verify_id_maps_before_rebuild);
        if (mr.remaining() != 0) {
            throw std::runtime_error("SC19V3 migration rejected: trailing bytes in morphology payload");
        }
    }

    // Verify header vs payload provenance consistency
    if (restored.geom_version != unwrapped.header.geom_version ||
        restored.law_version != unwrapped.header.law_version ||
        restored.next_logical_id != unwrapped.header.next_logical_id) {
        throw std::runtime_error("SC19V3 migration rejected: header metadata disagrees with core payload");
    }

    MigrationReportV3 rep;
    rep.source_schema_version = unwrapped.header.schema_version;
    rep.source_geom_version = restored.geom_version;
    rep.source_law_version = restored.law_version;
    rep.old_segment_count = restored.active_segment_count;
    rep.new_segment_count = restored.active_segment_count;
    rep.old_budget = restored.budget;
    rep.new_budget = restored.budget;

    // 1. Validate & apply ResourceBudget migration (never shrink below live acquired state!)
    if (opts.apply_target_budget) {
        const ResourceBudget& tb = opts.target_budget;
        auto check_floor = [&](uint32_t target_cap, uint32_t live_used, uint32_t old_cap, const char* name) -> uint32_t {
            if (target_cap < live_used) {
                throw std::runtime_error(std::string("SC19V3 migration refused: target ResourceBudget.") +
                                         name + " < live count (" + std::to_string(target_cap) + " < " +
                                         std::to_string(live_used) + ")");
            }
            return opts.allow_larger_budget ? std::max(old_cap, target_cap) : target_cap;
        };

        ResourceBudget nb = tb;
        nb.max_node_pages = check_floor(tb.max_node_pages, static_cast<uint32_t>(restored.node_pages.size()), restored.budget.max_node_pages, "max_node_pages");
        nb.max_act_pages = check_floor(tb.max_act_pages, static_cast<uint32_t>(restored.act_pages.size()), restored.budget.max_act_pages, "max_act_pages");
        nb.max_traj_pages = check_floor(tb.max_traj_pages, static_cast<uint32_t>(restored.traj_pages.size()), restored.budget.max_traj_pages, "max_traj_pages");
        nb.max_edge_pages = check_floor(tb.max_edge_pages, static_cast<uint32_t>(restored.edge_pages.size()), restored.budget.max_edge_pages, "max_edge_pages");
        nb.max_cold_pages = check_floor(tb.max_cold_pages, static_cast<uint32_t>(restored.cold_pages.size()), restored.budget.max_cold_pages, "max_cold_pages");
        nb.max_dim_group_pages = check_floor(tb.max_dim_group_pages, static_cast<uint32_t>(restored.dim_group_pages.size()), restored.budget.max_dim_group_pages, "max_dim_group_pages");
        nb.max_frontier_items = check_floor(tb.max_frontier_items, static_cast<uint32_t>(restored.frontier.size()), restored.budget.max_frontier_items, "max_frontier_items");
        nb.max_pending_preds = check_floor(tb.max_pending_preds, static_cast<uint32_t>(restored.pending_preds.size()), restored.budget.max_pending_preds, "max_pending_preds");
        nb.max_seg_messages = check_floor(tb.max_seg_messages, static_cast<uint32_t>(restored.seg_messages.size()), restored.budget.max_seg_messages, "max_seg_messages");
        nb.max_morpho_proposals = check_floor(tb.max_morpho_proposals, static_cast<uint32_t>(restored.morpho_proposals.size()), restored.budget.max_morpho_proposals, "max_morpho_proposals");
        nb.max_weak_forks_per_traj = opts.allow_larger_budget
            ? std::max(restored.budget.max_weak_forks_per_traj, tb.max_weak_forks_per_traj)
            : tb.max_weak_forks_per_traj;
        nb.max_horizon_cap = opts.allow_larger_budget
            ? std::max(restored.budget.max_horizon_cap, tb.max_horizon_cap)
            : tb.max_horizon_cap;

        restored.budget = nb;
        rep.new_budget = nb;
        rep.budget_expanded = true;
    }

    // 2. Segment count repartitioning (preserving 100% of logical_ids, generations, orig_node_logical_ids, remaps)
    if (opts.repartition_segments && opts.target_segment_count != restored.active_segment_count) {
        repartition_segments_preserve_identity(restored, restored.active_segment_count, opts.target_segment_count);
        rep.new_segment_count = restored.active_segment_count;
        rep.segments_repartitioned = true;
    }

    // 3. Rebuild/Verify IdMapTables & validate monotonic next_logical_id invariant
    if (opts.rebuild_id_maps) {
        rebuild_id_maps_v3(restored);
    }
    std::string id_err;
    if (!verify_id_maps_v3(restored, id_err)) {
        throw std::runtime_error("SC19V3 post-migration IdMapTable invariant failed: " + id_err);
    }
    rep.id_maps_verified = true;

    uint64_t max_seen_id = 0;
    for (const NodePage& np : restored.node_pages) {
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (np.logical_id[s] != 0) {
                rep.nodes_preserved++;
                if (np.logical_id[s] > max_seen_id) max_seen_id = np.logical_id[s];
            }
        }
    }
    for (const ActivationPage& ap : restored.act_pages) {
        for (uint32_t s = 0; s < ACT_PAGE_CAP; ++s) {
            if (ap.logical_id[s] != 0) {
                rep.acts_preserved++;
                if (ap.logical_id[s] > max_seen_id) max_seen_id = ap.logical_id[s];
            }
        }
    }
    for (const TrajectoryPage& tp : restored.traj_pages) {
        for (uint32_t s = 0; s < TRAJ_PAGE_CAP; ++s) {
            if (tp.logical_id[s] != 0) {
                rep.trajs_preserved++;
                if (tp.logical_id[s] > max_seen_id) max_seen_id = tp.logical_id[s];
            }
        }
    }
    for (const EdgePage& ep : restored.edge_pages) {
        for (uint32_t s = 0; s < EDGE_PAGE_CAP; ++s) {
            if (ep.active[s] && ep.logical_id[s] != 0) {
                rep.edges_preserved++;
                if (ep.logical_id[s] > max_seen_id) max_seen_id = ep.logical_id[s];
            }
        }
    }
    for (const ColdSummaryPage& cp : restored.cold_pages) {
        rep.cold_preserved += cp.count;
    }
    rep.dim_groups_preserved = restored.dim_group_pages.size();
    rep.remaps_preserved = restored.remaps.size();

    if (restored.next_logical_id <= max_seen_id) {
        throw std::runtime_error("SC19V3 migration rejected: next_logical_id <= max existing logical_id");
    }

    dst_state = std::move(restored);
    if (out_report != nullptr) {
        *out_report = rep;
    }
}

inline void migrate_and_restore_v3(
    const std::vector<uint8_t>& raw_ckpt_bytes,
    ContinuumV2State& dst_state,
    const MigrationOptionsV3& opts = {},
    MigrationReportV3* out_report = nullptr,
    uint32_t expected_substrate_id = SC19_SUBSTRATE_CONTINUUM_V2
) {
    Sc19V3Unwrapped unwrapped = unwrap_sc19_v3_checkpoint(raw_ckpt_bytes, expected_substrate_id);
    migrate_and_restore_v3(unwrapped, dst_state, opts, out_report);
}

} // namespace so19::continuum::v2
