// ============================================================================
// SynapticContinuum — ContinuumCore v2: Apple Metal Backend Runtime (M5 Pro)
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
//
// ============================================================================
// ACTUAL APPLE METAL ARCHITECTURAL CHALLENGES (Design Notes for M5 Pro)
// ============================================================================
// 1. Unified Memory != Zero Sync / Zero Bandwidth Cost:
//    Apple Silicon (M1–M5 Pro) shares physical LPDDR5/LPDDR5X DRAM between CPU
//    and GPU, eliminating PCIe DMA copies. However, `MTLResourceStorageModeShared`
//    still suffers CPU/GPU cache-coherency snooping, System Level Cache (SLC)
//    evictions, and strict command-buffer fence visibility rules. Therefore,
//    hot SoA page pools (`NodePage`, `ActivationPage`, `TrajectoryPage`,
//    `EdgePage`, `DimGroupPage`, `ColdSummaryPage`, `IdMapEntry`) default to
//    `MTLResourceStorageModePrivate` with explicit `MTLBlitCommandEncoder`
//    transfers ONLY at explicit host/device boundaries, while
//    `MetalStoragePolicy::UNIFIED_SHARED_ZERO_COPY` remains selectable for
//    controlled empirical A/B bandwidth studies.
//
// 2. Variable `threads_per_simdgroup` Across Apple GPUs:
//    Metal never guarantees warp width == 32 across all Apple/macOS GPU
//    generations. Every kernel in `backend_metal.metal` parameterizes loops
//    and `simd_sum`/`simd_max`/`simd_min` reductions via
//    `[[threads_per_simdgroup]]`, `[[thread_index_in_simdgroup]]`, and
//    `[[simdgroup_index_in_threadgroup]]`. Host dispatch dynamically queries
//    `pipelineState.threadExecutionWidth` rather than hardcoding 32.
//
// 3. MSL Lack of 64-Bit Pointer Chasing, Native `double` (fp64), & `atomic_ulong`:
//    - MSL forbids host-style 64-bit pointer dereferencing across independent
//      arenas; all cross-page references use O(1) open-addressing `IdMapEntry`
//      lookups/inserts and generation-checked `(page_idx, slot_idx, generation)`.
//    - MSL compute shaders do NOT support `double` (`fp64`) arithmetic or buffer
//      fields. C++ `double` timestamps are mirrored as `uint64_t` IEEE-754 bit
//      patterns (`*_bits`) decoded via 53-bit `f64_diff_to_f32` / `f64_add_f32_to_bits`.
//    - Native `atomic_float` requires Metal 3.0 (`MTLLanguageVersion3_0`);
//      `sc_atomic_add_float` selects `atomic_fetch_add_explicit` on Metal 3.0+
//      and falls back to a lock-free `atomic_uint` CAS loop on older Metal.
//
// 4. Coherent Multi-Wave Residency & Zero Per-Wave Host Overwrite:
//    `execute_resident_chain()` encodes multiple waves (compact -> predict ->
//    hist_attn -> propagate -> weak_fork -> retro -> plasticity -> commit_deltas)
//    into ONE `MTLCommandBuffer` via `dispatchThreadgroupsWithIndirectBuffer:` +
//    `MTLBarrierScopeBuffers` with ZERO per-wave `upload_full_state`.
//    `ingest_event_to_device()` stages ONLY a bounded sensory packet + new
//    WorkItems via `k_metal_ingest_sensory_event`. `sync_device_to_host()`
//    downloads ALL device-mutated domains cleanly at explicit host boundaries.
// ============================================================================

#include "backend_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

// ============================================================================
// Compile-Time C++20 <-> MSL ABI Parity Verification
// ============================================================================
static_assert(sizeof(so19::continuum::v2::Handle64) == 24, "Handle64 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::IdMapEntry) == 24, "IdMapEntry ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::DimGroupPage) == 12304, "DimGroupPage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::NodeRefSlot) == 32, "NodeRefSlot ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::NodePage) == 166984, "NodePage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::ActivationPage) == 168720, "ActivationPage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::ColdSummaryPage) == 50440, "ColdSummaryPage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::TrajectoryPage) == 27208, "TrajectoryPage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::EdgePage) == 30216, "EdgePage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::PendingPrediction) == 256, "PendingPrediction ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::RegionV2) == 200, "RegionV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::PhysicalSegmentV2) == 1016, "PhysicalSegmentV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::SegmentMessageV2) == 184, "SegmentMessageV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::SlowManifoldV2) == 15184, "SlowManifoldV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::ContinuumConfigV2) == 80, "ContinuumConfigV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::RegionSummaryV2) == 72, "RegionSummaryV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::TrajDigestV2) == 64, "TrajDigestV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::CompactSummaryV2) == 1856, "CompactSummaryV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::RegionControlPatch) == 88, "RegionControlPatch ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::ControlDeltaPacket) == 448, "ControlDeltaPacket ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::WorkItem) == 104, "WorkItem ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::WorkBatchHeader) == 32, "WorkBatchHeader ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::MorphoProposal) == 320, "MorphoProposal ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::NodeDeltaRecord) == 160, "NodeDeltaRecord ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::AccountingStats) == 240, "AccountingStats ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::MetalSensoryEventPacket) == 336, "MetalSensoryEventPacket ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::IngressResult) == 40, "IngressResult ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::BimodalReadout) == 248, "BimodalReadout ABI mismatch with MSL");

static_assert(offsetof(so19::continuum::v2::ActivationPage, logical_id) == 16, "ActivationPage pad0 mismatch");
static_assert(offsetof(so19::continuum::v2::ActivationPage, stage_completed_mask) == 3088, "ActivationPage stage_completed_mask offset mismatch");
static_assert(offsetof(so19::continuum::v2::PendingPrediction, pred_committed) == 4, "PendingPrediction pred_committed offset mismatch");
static_assert(offsetof(so19::continuum::v2::PendingPrediction, learning_pending) == 5, "PendingPrediction learning_pending offset mismatch");
static_assert(offsetof(so19::continuum::v2::PendingPrediction, event_correlation_id) == 8, "PendingPrediction pad0 mismatch");
static_assert(offsetof(so19::continuum::v2::WorkItem, traj_logical_id) == 16, "WorkItem pad0 mismatch");
static_assert(offsetof(so19::continuum::v2::WorkItem, dep_act_id) == 40, "WorkItem dep_act_id offset mismatch");
static_assert(offsetof(so19::continuum::v2::WorkItem, dep_stage_required) == 48, "WorkItem dep_stage_required offset mismatch");
static_assert(offsetof(so19::continuum::v2::WorkItem, event_correlation_id) == 64, "WorkItem event_correlation_id offset mismatch");
static_assert(offsetof(so19::continuum::v2::WorkItem, ready_time) == 72, "WorkItem ready_time offset mismatch");
static_assert(offsetof(so19::continuum::v2::WorkBatchHeader, stage_phase) == 4, "WorkBatchHeader stage_phase offset mismatch");
static_assert(offsetof(so19::continuum::v2::WorkBatchHeader, batch_native_time) == 24, "WorkBatchHeader batch_native_time offset mismatch");
static_assert(offsetof(so19::continuum::v2::BimodalReadout, y_mode1) == 32, "BimodalReadout y_mode1 offset mismatch");
static_assert(offsetof(so19::continuum::v2::BimodalReadout, y_horizon2) == 160, "BimodalReadout y_horizon2 offset mismatch");
static_assert(offsetof(so19::continuum::v2::MorphoProposal, primary_node_id) == 16, "MorphoProposal pad0 mismatch");
static_assert(offsetof(so19::continuum::v2::RegionV2, freeze_mask) == 64, "RegionV2 pad0 mismatch");
static_assert(offsetof(so19::continuum::v2::SegmentMessageV2, src_act_id) == 16, "SegmentMessageV2 pad mismatch");
static_assert(offsetof(so19::continuum::v2::ContinuumConfigV2, deterministic_reduction) == 68, "ContinuumConfigV2 offset mismatch");
static_assert(offsetof(so19::continuum::v2::ContinuumConfigV2, mag_mean) == 72, "ContinuumConfigV2 mag_mean offset mismatch");
static_assert(offsetof(so19::continuum::v2::PhysicalSegmentV2, lsh_planes) == 224, "PhysicalSegmentV2 lsh_planes offset mismatch");
static_assert(offsetof(so19::continuum::v2::PhysicalSegmentV2, lsh_buckets) == 480, "PhysicalSegmentV2 lsh_buckets offset mismatch");
static_assert(offsetof(so19::continuum::v2::NodePage, out_edge_ids) == 162312, "NodePage out_edge_ids offset mismatch");
static_assert(offsetof(so19::continuum::v2::NodePage, lsh_bucket) == 166920, "NodePage lsh_bucket offset mismatch");
static_assert(offsetof(so19::continuum::v2::CompactSummaryV2, regions) == 256, "CompactSummaryV2 regions offset mismatch");
static_assert(offsetof(so19::continuum::v2::CompactSummaryV2, top_trajs) == 832, "CompactSummaryV2 top_trajs offset mismatch");
static_assert(offsetof(so19::continuum::v2::ControlDeltaPacket, region_patches) == 96, "ControlDeltaPacket region_patches offset mismatch");

#if defined(__APPLE__) && defined(SC_ENABLE_METAL)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace so19::continuum::v2 {

#if defined(__APPLE__) && defined(SC_ENABLE_METAL)

#if __has_feature(objc_arc)
#define SC_MTL_RETAIN(x)  (x)
#define SC_MTL_RELEASE(x) ((x) = nil)
#else
#define SC_MTL_RETAIN(x)  [(x) retain]
#define SC_MTL_RELEASE(x) do { if (x) { [(x) release]; (x) = nil; } } while (0)
#endif

namespace {

constexpr uint32_t kMaxToKResolve = 6u;
constexpr uint32_t kMaxBatchDimGroups = 8u;
constexpr uint32_t kMaxStagePhases = 4u;
constexpr uint32_t kMaxBatchSlots = kMaxStagePhases * OP_COUNT * kMaxBatchDimGroups;
constexpr uint32_t kSlotMorphoLocal = kMaxBatchSlots;
constexpr uint32_t kSlotQuietConsol = kMaxBatchSlots + 1u;
constexpr uint32_t kTotalIndirectSlots = kMaxBatchSlots + 2u;

struct MetalDispatchParamsHost {
    WorkBatchHeader batch_header{};
    uint64_t now_time_bits = 0;
    uint32_t in_work_count = 0;
    uint32_t max_dim_groups = 4;
    uint32_t node_page_count = 0;
    uint32_t act_page_count = 0;
    uint32_t traj_page_count = 0;
    uint32_t edge_page_count = 0;
    uint32_t dim_group_page_count = 0;
    uint32_t cold_page_count = 0;
    uint32_t node_map_mask = 0;
    uint32_t act_map_mask = 0;
    uint32_t traj_map_mask = 0;
    uint32_t edge_map_mask = 0;
    uint32_t max_frontier_items = 0;
    uint32_t max_seg_messages = 0;
    uint32_t max_morpho_proposals = 0;
    uint32_t max_node_deltas = 0;
    uint32_t max_pending_preds = 0;
    uint32_t max_act_pages = 0;
    uint32_t max_traj_pages = 0;
    uint32_t max_node_pages = 0;
    uint32_t max_edge_pages = 0;
    uint32_t max_dim_group_pages = 0;
    uint32_t max_cold_pages = 0;
    uint32_t max_weak_forks_per_traj = 0;
    uint32_t max_horizon_cap = 0;
    uint32_t rare_quota_per_batch = 16;
    uint32_t simds_per_tg_dispatch = 4;
    uint32_t max_batches_per_wave = 0;
    uint32_t geom_version = 1;
    uint32_t law_version = 1;
    uint32_t active_region_count = 4;
    uint32_t active_segment_count = 8;
    uint32_t auto_quiet_enable = 0;
};

struct GeomResolveScratchHost {
    uint32_t found_count = 0;
    float    min_dist = 0.0f;
    uint64_t node_ids[kMaxToKResolve]{};
    uint32_t node_pages[kMaxToKResolve]{};
    uint32_t node_slots[kMaxToKResolve]{};
    float    affinities[kMaxToKResolve]{};
    float    y_mode1[D_OUT_V2]{};
    float    y_mode2[D_OUT_V2]{};
    float    p_mode1 = 0.5f;
    uint32_t _pad0 = 0;
};
static_assert(sizeof(GeomResolveScratchHost) == 264, "GeomResolveScratchHost ABI mismatch with MSL");

struct MetalRuntimeStateHost {
    uint32_t next_frontier_count = 0;
    uint32_t morpho_write_idx = 0;
    uint32_t delta_write_idx = 0;
    uint32_t msg_write_idx = 0;
    uint32_t ready_work_total = 0;
    uint32_t deferred_work_count = 0;
    uint32_t active_batch_count = 0;
    uint32_t has_next_ready_time = 0;

    uint32_t next_device_logical_id_lo = 1u;
    uint32_t next_device_logical_id_hi = 0u;
    uint32_t act_page_count = 0;
    uint32_t traj_page_count = 0;
    uint32_t node_page_count = 0;
    uint32_t edge_page_count = 0;
    uint32_t dim_group_page_count = 0;
    uint32_t cold_page_count = 0;
    uint32_t geom_version = 1;
    uint32_t host_overflow_count = 0;
    uint32_t quiet_cursor = 0;
    uint32_t act_alloc_cursor = 0;
    uint32_t traj_alloc_cursor = 0;
    uint32_t min_next_ready_time_lo = 0;
    uint32_t min_next_ready_time_hi = 0;
    uint32_t min_enqueued_dt_us = INVALID_U32;
    uint32_t law_version = 1;
    uint32_t act_page_alloc_lock = 0;
    uint32_t traj_page_alloc_lock = 0;
    uint32_t _pad0 = 0;

    uint32_t stat_ops_executed = 0;
    uint32_t stat_batches_dispatched = 0;
    uint32_t stat_frontier_enqueued = 0;
    uint32_t stat_frontier_overflow_dropped = 0;
    uint32_t stat_frontier_expired = 0;
    uint32_t stat_seg_msgs_sent = 0;
    uint32_t stat_seg_msgs_delivered = 0;
    uint32_t stat_seg_msgs_dropped = 0;
    uint32_t stat_morpho_emitted = 0;
    uint32_t stat_morpho_committed = 0;
    uint32_t stat_morpho_dropped = 0;
    uint32_t stat_weak_forks_spawned = 0;
    uint32_t stat_weak_forks_promoted = 0;
    uint32_t stat_weak_forks_expired = 0;
    uint32_t stat_retro_revisions = 0;
    uint32_t stat_retro_branches_spawned = 0;
    uint32_t stat_cross_traj_factors_used = 0;
    uint32_t stat_geom_gap_triggers = 0;
    uint32_t stat_pending_preds_expired = 0;
    uint32_t stat_pending_preds_bound = 0;
    uint32_t stat_cold_summary_hits = 0;
    uint32_t stat_convergence_events = 0;
    uint32_t stat_hot_acts_reclaimed = 0;
    uint32_t stat_cold_summaries_written = 0;
    uint32_t stat_splits = 0;
    uint32_t stat_prunes = 0;
    uint32_t stat_dim_expansions = 0;
};

inline uint64_t double_to_bits(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline double bits_to_double(uint64_t bits) {
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline bool work_item_equal(const so19::continuum::v2::WorkItem& a,
                            const so19::continuum::v2::WorkItem& b) {
    return a.op_type == b.op_type &&
           a.dim_group_id == b.dim_group_id &&
           a.segment_id == b.segment_id &&
           a.region_id == b.region_id &&
           a.traj_logical_id == b.traj_logical_id &&
           a.act_logical_id == b.act_logical_id &&
           a.node_logical_id == b.node_logical_id &&
           a.dep_act_id == b.dep_act_id &&
           a.dep_stage_required == b.dep_stage_required &&
           a.expected_traj_gen == b.expected_traj_gen &&
           a.stage_phase == b.stage_phase &&
           a.event_correlation_id == b.event_correlation_id &&
           a.ready_time == b.ready_time &&
           a.expire_time == b.expire_time &&
           a.priority == b.priority &&
           a.prob_env == b.prob_env &&
           a.is_rare_protected == b.is_rare_protected &&
           a.horizon_step == b.horizon_step &&
           a.flags == b.flags;
}

inline void recompute_idmap_count(IdMapTable& tbl) {
    uint32_t cnt = 0;
    for (const auto& e : tbl.entries) {
        if (e.logical_id != 0ULL && e.logical_id != UINT64_MAX) {
            cnt++;
        }
    }
    tbl.count = cnt;
    tbl.mask = tbl.entries.empty() ? 0u : static_cast<uint32_t>(tbl.entries.size() - 1u);
}

std::string load_metal_source(const MetalBackendConfig& cfg) {
    if (!cfg.metal_source_override.empty()) return cfg.metal_source_override;
    std::vector<std::string> candidates;
    if (!cfg.metal_source_path.empty()) candidates.push_back(cfg.metal_source_path);
    candidates.emplace_back("src/continuum/backends/backend_metal.metal");
    candidates.emplace_back("experiments/EXP-0012-regenerative-computational-media/src/continuum/backends/backend_metal.metal");
    candidates.emplace_back("backend_metal.metal");

    for (const auto& path : candidates) {
        std::ifstream ifs(path);
        if (ifs.is_open()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    throw std::runtime_error("MetalContinuumBackend: unable to locate backend_metal.metal (no silent CPU fallback)");
}

} // namespace

struct MetalContinuumBackend::Impl {
    id<MTLDevice>              device = nil;
    id<MTLCommandQueue>        queue = nil;
    id<MTLLibrary>             library = nil;

    id<MTLComputePipelineState> pso_work_compact = nil;
    id<MTLComputePipelineState> pso_geom_predict = nil;
    id<MTLComputePipelineState> pso_hist_attn = nil;
    id<MTLComputePipelineState> pso_frontier_prop = nil;
    id<MTLComputePipelineState> pso_seg_deliver = nil;
    id<MTLComputePipelineState> pso_weak_fork = nil;
    id<MTLComputePipelineState> pso_retro_causal = nil;
    id<MTLComputePipelineState> pso_plasticity = nil;
    id<MTLComputePipelineState> pso_commit_deltas = nil;
    id<MTLComputePipelineState> pso_ingest_sensory = nil;
    id<MTLComputePipelineState> pso_commit_morpho_local = nil;
    id<MTLComputePipelineState> pso_quiet_consolidate = nil;
    id<MTLComputePipelineState> pso_build_compact_summary = nil;
    id<MTLComputePipelineState> pso_apply_control_delta = nil;

    // Shared ingress/egress/control buffers
    id<MTLBuffer> cfg_buf = nil;
    id<MTLBuffer> rt_state_buf = nil;
    id<MTLBuffer> regions_buf = nil;
    id<MTLBuffer> segments_buf = nil;
    id<MTLBuffer> work_in_buf = nil;
    id<MTLBuffer> work_out_buf = nil;
    id<MTLBuffer> batch_headers_buf = nil;
    id<MTLBuffer> morpho_buf = nil;
    id<MTLBuffer> deltas_buf = nil;
    id<MTLBuffer> indirect_args_buf = nil;
    id<MTLBuffer> pending_preds_buf = nil;
    id<MTLBuffer> slow_manifold_buf = nil;
    id<MTLBuffer> readouts_buf = nil;
    id<MTLBuffer> ingress_result_buf = nil;
    id<MTLBuffer> compact_summary_buf = nil;
    id<MTLBuffer> control_delta_buf = nil;
    id<MTLBuffer> staging_buf = nil;
    size_t        staging_cap_bytes = 0;

    // Hot page pools (Private by default, or Shared under UNIFIED_SHARED_ZERO_COPY)
    id<MTLBuffer> node_pages_buf = nil;
    id<MTLBuffer> act_pages_buf = nil;
    id<MTLBuffer> traj_pages_buf = nil;
    id<MTLBuffer> edge_pages_buf = nil;
    id<MTLBuffer> dim_group_pages_buf = nil;
    id<MTLBuffer> cold_pages_buf = nil;
    id<MTLBuffer> node_map_buf = nil;
    id<MTLBuffer> act_map_buf = nil;
    id<MTLBuffer> traj_map_buf = nil;
    id<MTLBuffer> edge_map_buf = nil;
    id<MTLBuffer> seg_msgs_buf = nil;
    id<MTLBuffer> geom_scratch_buf = nil;

    uint32_t node_map_cap = 1024;
    uint32_t act_map_cap = 16384;
    uint32_t traj_map_cap = 1024;
    uint32_t edge_map_cap = 8192;
    uint32_t max_node_deltas = 2048;

    // Active page & map counts mirrored on device
    MetalDispatchParamsHost live_params{};
    MetalRuntimeStateHost   last_synced_rt{};

    // Active single-command-buffer batch state
    id<MTLCommandBuffer>         active_cmd_buf = nil;
    id<MTLComputeCommandEncoder> active_compute_enc = nil;
    uint32_t                     encoded_batches_in_cmd = 0;
    uint64_t                     pending_h2d_bytes = 0;
    uint64_t                     pending_d2h_bytes = 0;

    id<MTLBuffer> alloc_buf(size_t bytes, MTLResourceOptions opts) {
        size_t aligned = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:opts];
        if (!b) {
            throw std::runtime_error("MetalContinuumBackend: MTLBuffer allocation failed");
        }
        if ((opts & MTLResourceStorageModePrivate) == 0) {
            std::memset([b contents], 0, aligned);
        }
        return SC_MTL_RETAIN(b);
    }

    void zero_private_buffers(const std::vector<id<MTLBuffer>>& bufs) {
        if (bufs.empty()) return;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (id<MTLBuffer> b : bufs) {
                if (b != nil && [b length] > 0) {
                    [blit fillBuffer:b range:NSMakeRange(0, [b length]) value:0];
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    void ensure_staging(size_t needed_bytes) {
        if (needed_bytes <= staging_cap_bytes && staging_buf != nil) return;
        SC_MTL_RELEASE(staging_buf);
        staging_cap_bytes = std::max<size_t>(needed_bytes, 4096);
        staging_buf = alloc_buf(staging_cap_bytes, MTLResourceStorageModeShared);
    }

    uint64_t copy_host_to_buf(const void* src, size_t bytes, id<MTLBuffer> dst, bool is_private) {
        if (bytes == 0) return 0;
        if (!is_private) {
            std::memcpy([dst contents], src, bytes);
            return bytes;
        }
        ensure_staging(bytes);
        std::memcpy([staging_buf contents], src, bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:staging_buf sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error("MetalContinuumBackend: H2D blit failed");
            }
        }
        return bytes;
    }

    uint64_t copy_buf_to_host(id<MTLBuffer> src, void* dst, size_t bytes, bool is_private) {
        if (bytes == 0) return 0;
        if (!is_private) {
            std::memcpy(dst, [src contents], bytes);
            return bytes;
        }
        ensure_staging(bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:src sourceOffset:0 toBuffer:staging_buf destinationOffset:0 size:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error("MetalContinuumBackend: D2H blit failed");
            }
        }
        std::memcpy(dst, [staging_buf contents], bytes);
        return bytes;
    }

    void bind_canonical_arena(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:cfg_buf             offset:0 atIndex:1];
        [enc setBuffer:rt_state_buf        offset:0 atIndex:2];
        [enc setBuffer:node_pages_buf      offset:0 atIndex:3];
        [enc setBuffer:act_pages_buf       offset:0 atIndex:4];
        [enc setBuffer:traj_pages_buf      offset:0 atIndex:5];
        [enc setBuffer:edge_pages_buf      offset:0 atIndex:6];
        [enc setBuffer:dim_group_pages_buf offset:0 atIndex:7];
        [enc setBuffer:node_map_buf        offset:0 atIndex:8];
        [enc setBuffer:act_map_buf         offset:0 atIndex:9];
        [enc setBuffer:traj_map_buf        offset:0 atIndex:10];
        [enc setBuffer:edge_map_buf        offset:0 atIndex:11];
        [enc setBuffer:regions_buf         offset:0 atIndex:12];
        [enc setBuffer:segments_buf        offset:0 atIndex:13];
        [enc setBuffer:seg_msgs_buf        offset:0 atIndex:14];
        [enc setBuffer:work_in_buf         offset:0 atIndex:15];
        [enc setBuffer:work_out_buf        offset:0 atIndex:16];
        [enc setBuffer:batch_headers_buf   offset:0 atIndex:17];
        [enc setBuffer:geom_scratch_buf    offset:0 atIndex:18];
        [enc setBuffer:morpho_buf          offset:0 atIndex:19];
        [enc setBuffer:deltas_buf          offset:0 atIndex:20];
        [enc setBuffer:indirect_args_buf   offset:0 atIndex:21];
        [enc setBuffer:cold_pages_buf      offset:0 atIndex:22];
        [enc setBuffer:pending_preds_buf   offset:0 atIndex:23];
        [enc setBuffer:slow_manifold_buf   offset:0 atIndex:24];
        [enc setBuffer:readouts_buf        offset:0 atIndex:26];
        [enc setBuffer:ingress_result_buf  offset:0 atIndex:27];
        [enc setBuffer:compact_summary_buf offset:0 atIndex:28];
        [enc setBuffer:control_delta_buf   offset:0 atIndex:29];
    }

    void accumulate_rt_stats(const MetalRuntimeStateHost& rt,
                             AccountingStats& dev_stats,
                             AccountingStats* host_stats) {
        auto add_delta = [](uint64_t& dst_dev, uint64_t* dst_host, uint32_t cur, uint32_t& prev) {
            uint32_t d = (cur >= prev) ? (cur - prev) : cur;
            prev = cur;
            dst_dev += d;
            if (dst_host) *dst_host += d;
        };
        add_delta(dev_stats.total_ops_executed,
                  host_stats ? &host_stats->total_ops_executed : nullptr,
                  rt.stat_ops_executed, last_synced_rt.stat_ops_executed);
        add_delta(dev_stats.frontier_enqueued,
                  host_stats ? &host_stats->frontier_enqueued : nullptr,
                  rt.stat_frontier_enqueued, last_synced_rt.stat_frontier_enqueued);
        add_delta(dev_stats.frontier_overflow_dropped,
                  host_stats ? &host_stats->frontier_overflow_dropped : nullptr,
                  rt.stat_frontier_overflow_dropped, last_synced_rt.stat_frontier_overflow_dropped);
        add_delta(dev_stats.frontier_expired,
                  host_stats ? &host_stats->frontier_expired : nullptr,
                  rt.stat_frontier_expired, last_synced_rt.stat_frontier_expired);
        add_delta(dev_stats.seg_msgs_sent,
                  host_stats ? &host_stats->seg_msgs_sent : nullptr,
                  rt.stat_seg_msgs_sent, last_synced_rt.stat_seg_msgs_sent);
        add_delta(dev_stats.seg_msgs_delivered,
                  host_stats ? &host_stats->seg_msgs_delivered : nullptr,
                  rt.stat_seg_msgs_delivered, last_synced_rt.stat_seg_msgs_delivered);
        add_delta(dev_stats.seg_msgs_dropped,
                  host_stats ? &host_stats->seg_msgs_dropped : nullptr,
                  rt.stat_seg_msgs_dropped, last_synced_rt.stat_seg_msgs_dropped);
        add_delta(dev_stats.morpho_proposals_emitted,
                  host_stats ? &host_stats->morpho_proposals_emitted : nullptr,
                  rt.stat_morpho_emitted, last_synced_rt.stat_morpho_emitted);
        add_delta(dev_stats.morpho_proposals_committed,
                  host_stats ? &host_stats->morpho_proposals_committed : nullptr,
                  rt.stat_morpho_committed, last_synced_rt.stat_morpho_committed);
        add_delta(dev_stats.morpho_proposals_dropped,
                  host_stats ? &host_stats->morpho_proposals_dropped : nullptr,
                  rt.stat_morpho_dropped, last_synced_rt.stat_morpho_dropped);
        add_delta(dev_stats.weak_forks_spawned,
                  host_stats ? &host_stats->weak_forks_spawned : nullptr,
                  rt.stat_weak_forks_spawned, last_synced_rt.stat_weak_forks_spawned);
        add_delta(dev_stats.weak_forks_promoted,
                  host_stats ? &host_stats->weak_forks_promoted : nullptr,
                  rt.stat_weak_forks_promoted, last_synced_rt.stat_weak_forks_promoted);
        add_delta(dev_stats.weak_forks_expired,
                  host_stats ? &host_stats->weak_forks_expired : nullptr,
                  rt.stat_weak_forks_expired, last_synced_rt.stat_weak_forks_expired);
        add_delta(dev_stats.retro_revisions,
                  host_stats ? &host_stats->retro_revisions : nullptr,
                  rt.stat_retro_revisions, last_synced_rt.stat_retro_revisions);
        add_delta(dev_stats.retro_branches_spawned,
                  host_stats ? &host_stats->retro_branches_spawned : nullptr,
                  rt.stat_retro_branches_spawned, last_synced_rt.stat_retro_branches_spawned);
        add_delta(dev_stats.cross_traj_factors_used,
                  host_stats ? &host_stats->cross_traj_factors_used : nullptr,
                  rt.stat_cross_traj_factors_used, last_synced_rt.stat_cross_traj_factors_used);
        add_delta(dev_stats.geom_gap_growth_triggers,
                  host_stats ? &host_stats->geom_gap_growth_triggers : nullptr,
                  rt.stat_geom_gap_triggers, last_synced_rt.stat_geom_gap_triggers);
        add_delta(dev_stats.pending_preds_expired,
                  host_stats ? &host_stats->pending_preds_expired : nullptr,
                  rt.stat_pending_preds_expired, last_synced_rt.stat_pending_preds_expired);
        add_delta(dev_stats.pending_preds_bound,
                  host_stats ? &host_stats->pending_preds_bound : nullptr,
                  rt.stat_pending_preds_bound, last_synced_rt.stat_pending_preds_bound);
        add_delta(dev_stats.cold_summary_hits,
                  host_stats ? &host_stats->cold_summary_hits : nullptr,
                  rt.stat_cold_summary_hits, last_synced_rt.stat_cold_summary_hits);
        add_delta(dev_stats.convergence_events,
                  host_stats ? &host_stats->convergence_events : nullptr,
                  rt.stat_convergence_events, last_synced_rt.stat_convergence_events);
        add_delta(dev_stats.hot_acts_reclaimed,
                  host_stats ? &host_stats->hot_acts_reclaimed : nullptr,
                  rt.stat_hot_acts_reclaimed, last_synced_rt.stat_hot_acts_reclaimed);
        add_delta(dev_stats.cold_summaries_written,
                  host_stats ? &host_stats->cold_summaries_written : nullptr,
                  rt.stat_cold_summaries_written, last_synced_rt.stat_cold_summaries_written);
        add_delta(dev_stats.splits,
                  host_stats ? &host_stats->splits : nullptr,
                  rt.stat_splits, last_synced_rt.stat_splits);
        add_delta(dev_stats.prunes,
                  host_stats ? &host_stats->prunes : nullptr,
                  rt.stat_prunes, last_synced_rt.stat_prunes);
        add_delta(dev_stats.dim_expansions,
                  host_stats ? &host_stats->dim_expansions : nullptr,
                  rt.stat_dim_expansions, last_synced_rt.stat_dim_expansions);
    }

    void release_all() {
        if (active_compute_enc) {
            [active_compute_enc endEncoding];
            SC_MTL_RELEASE(active_compute_enc);
        }
        SC_MTL_RELEASE(active_cmd_buf);
        SC_MTL_RELEASE(pso_work_compact);
        SC_MTL_RELEASE(pso_geom_predict);
        SC_MTL_RELEASE(pso_hist_attn);
        SC_MTL_RELEASE(pso_frontier_prop);
        SC_MTL_RELEASE(pso_seg_deliver);
        SC_MTL_RELEASE(pso_weak_fork);
        SC_MTL_RELEASE(pso_retro_causal);
        SC_MTL_RELEASE(pso_plasticity);
        SC_MTL_RELEASE(pso_commit_deltas);
        SC_MTL_RELEASE(pso_ingest_sensory);
        SC_MTL_RELEASE(pso_commit_morpho_local);
        SC_MTL_RELEASE(pso_quiet_consolidate);
        SC_MTL_RELEASE(pso_build_compact_summary);
        SC_MTL_RELEASE(pso_apply_control_delta);
        SC_MTL_RELEASE(cfg_buf);
        SC_MTL_RELEASE(rt_state_buf);
        SC_MTL_RELEASE(regions_buf);
        SC_MTL_RELEASE(segments_buf);
        SC_MTL_RELEASE(work_in_buf);
        SC_MTL_RELEASE(work_out_buf);
        SC_MTL_RELEASE(batch_headers_buf);
        SC_MTL_RELEASE(morpho_buf);
        SC_MTL_RELEASE(deltas_buf);
        SC_MTL_RELEASE(indirect_args_buf);
        SC_MTL_RELEASE(pending_preds_buf);
        SC_MTL_RELEASE(slow_manifold_buf);
        SC_MTL_RELEASE(readouts_buf);
        SC_MTL_RELEASE(ingress_result_buf);
        SC_MTL_RELEASE(compact_summary_buf);
        SC_MTL_RELEASE(control_delta_buf);
        SC_MTL_RELEASE(staging_buf);
        SC_MTL_RELEASE(node_pages_buf);
        SC_MTL_RELEASE(act_pages_buf);
        SC_MTL_RELEASE(traj_pages_buf);
        SC_MTL_RELEASE(edge_pages_buf);
        SC_MTL_RELEASE(dim_group_pages_buf);
        SC_MTL_RELEASE(cold_pages_buf);
        SC_MTL_RELEASE(node_map_buf);
        SC_MTL_RELEASE(act_map_buf);
        SC_MTL_RELEASE(traj_map_buf);
        SC_MTL_RELEASE(edge_map_buf);
        SC_MTL_RELEASE(seg_msgs_buf);
        SC_MTL_RELEASE(geom_scratch_buf);
        SC_MTL_RELEASE(library);
        SC_MTL_RELEASE(queue);
        SC_MTL_RELEASE(device);
    }
};

MetalContinuumBackend::MetalContinuumBackend(MetalBackendConfig cfg)
    : impl_(std::make_unique<Impl>()),
      cfg_(std::move(cfg)),
      placement_(BackendPlacementTable::for_backend(BackendKind::METAL_GPU)) {}

MetalContinuumBackend::~MetalContinuumBackend() {
    shutdown();
}

MetalContinuumBackend::MetalContinuumBackend(MetalContinuumBackend&&) noexcept = default;
MetalContinuumBackend& MetalContinuumBackend::operator=(MetalContinuumBackend&&) noexcept = default;

bool MetalContinuumBackend::is_available() const noexcept {
    if (initialized_ && impl_ && impl_->device != nil) return true;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        bool ok = (dev != nil);
        return ok;
    }
}

void MetalContinuumBackend::initialize(const ResourceBudget& budget, const ContinuumConfigV2& cfg) {
    shutdown();
    budget_ = budget;
    active_cfg_ = cfg;
    next_device_logical_id_ = 1ULL;
    domain_ownership_ = DomainOwnership{};
    sync_ownership_to_state();
    device_stats_ = AccountingStats{};
    impl_->last_synced_rt = MetalRuntimeStateHost{};

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            throw std::runtime_error("MetalContinuumBackend: no Metal GPU device available (zero silent CPU fallback)");
        }
        impl_->device = SC_MTL_RETAIN(dev);
        impl_->queue = SC_MTL_RETAIN([dev newCommandQueue]);
        if (!impl_->queue) {
            throw std::runtime_error("MetalContinuumBackend: failed to create MTLCommandQueue");
        }

        const std::string msl_src = load_metal_source(cfg_);
        NSString* ns_src = [NSString stringWithUTF8String:msl_src.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = cfg_.enable_fast_math ? MTLMathModeFast : MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = cfg_.enable_fast_math ? YES : NO;
#pragma clang diagnostic pop
        }
        bool metal3_ok = false;
        if (@available(macOS 13.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_0;
            metal3_ok = true;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:ns_src options:opts error:&err];
#if !__has_feature(objc_arc)
        [opts release];
#endif
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown MSL compile error";
            throw std::runtime_error("MetalContinuumBackend: newLibraryWithSource failed: " + msg);
        }
        impl_->library = SC_MTL_RETAIN(lib);

        auto make_pso = [&](const char* kname) -> id<MTLComputePipelineState> {
            NSString* fn_name = [NSString stringWithUTF8String:kname];
            id<MTLFunction> fn = [impl_->library newFunctionWithName:fn_name];
            if (!fn) {
                throw std::runtime_error(std::string("MetalContinuumBackend: missing kernel ") + kname);
            }
            NSError* p_err = nil;
            id<MTLComputePipelineState> pso = [impl_->device newComputePipelineStateWithFunction:fn error:&p_err];
#if !__has_feature(objc_arc)
            [fn release];
#endif
            if (!pso) {
                std::string pmsg = p_err ? [[p_err localizedDescription] UTF8String] : "PSO error";
                throw std::runtime_error(std::string("MetalContinuumBackend: PSO creation failed for ") + kname + ": " + pmsg);
            }
            return SC_MTL_RETAIN(pso);
        };

        impl_->pso_work_compact   = make_pso("k_metal_work_compact_and_schedule");
        impl_->pso_geom_predict   = make_pso("k_metal_geom_predict_resolve");
        impl_->pso_hist_attn      = make_pso("k_metal_hist_attn_deref");
        impl_->pso_frontier_prop  = make_pso("k_metal_frontier_propagate_and_fork");
        impl_->pso_seg_deliver    = make_pso("k_metal_segment_msg_deliver");
        impl_->pso_weak_fork      = make_pso("k_metal_weak_fork_eval");
        impl_->pso_retro_causal   = make_pso("k_metal_retro_causal_traverse");
        impl_->pso_plasticity     = make_pso("k_metal_plasticity_geom_and_propose");
        impl_->pso_commit_deltas  = make_pso("k_metal_commit_deltas");
        impl_->pso_ingest_sensory = make_pso("k_metal_ingest_sensory_event");
        impl_->pso_commit_morpho_local   = make_pso("k_metal_commit_morpho_local");
        impl_->pso_quiet_consolidate     = make_pso("k_metal_quiet_consolidate");
        impl_->pso_build_compact_summary = make_pso("k_metal_build_compact_summary");
        impl_->pso_apply_control_delta   = make_pso("k_metal_apply_control_delta");

        caps_.device_name = [impl_->device.name UTF8String];
        caps_.recommended_max_working_set_bytes = impl_->device.recommendedMaxWorkingSetSize;
        caps_.max_buffer_length_bytes = impl_->device.maxBufferLength;
        caps_.has_unified_memory = impl_->device.hasUnifiedMemory;
        caps_.supports_metal_3 = metal3_ok;
        caps_.supports_atomic_float = metal3_ok;
        caps_.max_threads_per_threadgroup = static_cast<uint32_t>(impl_->pso_hist_attn.maxTotalThreadsPerThreadgroup);

        const uint32_t widths[10] = {
            static_cast<uint32_t>(impl_->pso_work_compact.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_geom_predict.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_hist_attn.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_frontier_prop.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_seg_deliver.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_weak_fork.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_retro_causal.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_plasticity.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_commit_deltas.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_ingest_sensory.threadExecutionWidth)
        };
        caps_.min_simd_width = *std::min_element(widths, widths + 10);
        caps_.max_simd_width = *std::max_element(widths, widths + 10);

        const MTLResourceOptions shared_opts = MTLResourceStorageModeShared;
        const bool priv = (cfg_.storage_policy == MetalStoragePolicy::PRIVATE_HOT_WITH_SHARED_RING);
        const MTLResourceOptions hot_opts = priv ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;

        impl_->cfg_buf           = impl_->alloc_buf(sizeof(ContinuumConfigV2), shared_opts);
        impl_->rt_state_buf      = impl_->alloc_buf(sizeof(MetalRuntimeStateHost), shared_opts);
        impl_->regions_buf       = impl_->alloc_buf(sizeof(RegionV2) * MAX_REGIONS_V2, shared_opts);
        impl_->segments_buf      = impl_->alloc_buf(sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2, shared_opts);
        impl_->work_in_buf       = impl_->alloc_buf(sizeof(WorkItem) * std::max(budget_.max_frontier_items, 64u), shared_opts);
        impl_->work_out_buf      = impl_->alloc_buf(sizeof(WorkItem) * std::max(budget_.max_frontier_items, 64u), shared_opts);
        impl_->batch_headers_buf = impl_->alloc_buf(sizeof(WorkBatchHeader) * kMaxBatchSlots, shared_opts);
        impl_->morpho_buf        = impl_->alloc_buf(sizeof(MorphoProposal) * std::max(budget_.max_morpho_proposals, 64u), shared_opts);
        impl_->max_node_deltas   = std::max(budget_.max_frontier_items * 2u, 1024u);
        impl_->deltas_buf        = impl_->alloc_buf(sizeof(NodeDeltaRecord) * impl_->max_node_deltas, shared_opts);
        impl_->indirect_args_buf = impl_->alloc_buf(sizeof(MTLDispatchThreadgroupsIndirectArguments) * kTotalIndirectSlots, shared_opts);
        impl_->pending_preds_buf  = impl_->alloc_buf(sizeof(PendingPrediction) * std::max(budget_.max_pending_preds, 64u), shared_opts);
        impl_->slow_manifold_buf  = impl_->alloc_buf(sizeof(SlowManifoldV2), shared_opts);
        impl_->readouts_buf       = impl_->alloc_buf(sizeof(BimodalReadout) * READOUT_TABLE_CAP, shared_opts);
        impl_->ingress_result_buf = impl_->alloc_buf(sizeof(IngressResult), shared_opts);
        impl_->compact_summary_buf = impl_->alloc_buf(sizeof(CompactSummaryV2), shared_opts);
        impl_->control_delta_buf   = impl_->alloc_buf(sizeof(ControlDeltaPacket), shared_opts);

        impl_->node_pages_buf      = impl_->alloc_buf(sizeof(NodePage) * std::max(budget_.max_node_pages, 1u), hot_opts);
        impl_->act_pages_buf       = impl_->alloc_buf(sizeof(ActivationPage) * std::max(budget_.max_act_pages, 1u), hot_opts);
        impl_->traj_pages_buf      = impl_->alloc_buf(sizeof(TrajectoryPage) * std::max(budget_.max_traj_pages, 1u), hot_opts);
        impl_->edge_pages_buf      = impl_->alloc_buf(sizeof(EdgePage) * std::max(budget_.max_edge_pages, 1u), hot_opts);
        impl_->dim_group_pages_buf = impl_->alloc_buf(sizeof(DimGroupPage) * std::max(budget_.max_dim_group_pages, 1u), hot_opts);
        impl_->cold_pages_buf      = impl_->alloc_buf(sizeof(ColdSummaryPage) * std::max(budget_.max_cold_pages, 1u), hot_opts);

        auto next_pow2 = [](uint32_t v) {
            uint32_t p = 256u;
            while (p < v) p <<= 1u;
            return p;
        };
        impl_->node_map_cap = next_pow2(std::max(budget_.max_node_pages, 1u) * NODE_PAGE_CAP * 2u);
        impl_->act_map_cap  = next_pow2(std::max(budget_.max_act_pages, 1u) * ACT_PAGE_CAP * 2u);
        impl_->traj_map_cap = next_pow2(std::max(budget_.max_traj_pages, 1u) * TRAJ_PAGE_CAP * 2u);
        impl_->edge_map_cap = next_pow2(std::max(budget_.max_edge_pages, 1u) * EDGE_PAGE_CAP * 2u);

        impl_->node_map_buf     = impl_->alloc_buf(sizeof(IdMapEntry) * impl_->node_map_cap, hot_opts);
        impl_->act_map_buf      = impl_->alloc_buf(sizeof(IdMapEntry) * impl_->act_map_cap, hot_opts);
        impl_->traj_map_buf     = impl_->alloc_buf(sizeof(IdMapEntry) * impl_->traj_map_cap, hot_opts);
        impl_->edge_map_buf     = impl_->alloc_buf(sizeof(IdMapEntry) * impl_->edge_map_cap, hot_opts);
        impl_->seg_msgs_buf     = impl_->alloc_buf(sizeof(SegmentMessageV2) * std::max(budget_.max_seg_messages, 64u), hot_opts);
        impl_->geom_scratch_buf = impl_->alloc_buf(
            sizeof(GeomResolveScratchHost) * std::max(budget_.max_act_pages, 1u) * ACT_PAGE_CAP, hot_opts);

        if (priv) {
            impl_->zero_private_buffers({
                impl_->node_pages_buf, impl_->act_pages_buf, impl_->traj_pages_buf,
                impl_->edge_pages_buf, impl_->dim_group_pages_buf, impl_->cold_pages_buf,
                impl_->node_map_buf, impl_->act_map_buf, impl_->traj_map_buf, impl_->edge_map_buf,
                impl_->seg_msgs_buf, impl_->geom_scratch_buf
            });
        }

        std::memcpy([impl_->cfg_buf contents], &active_cfg_, sizeof(ContinuumConfigV2));
        MetalRuntimeStateHost init_rt{};
        init_rt.next_device_logical_id_lo = static_cast<uint32_t>(next_device_logical_id_ & 0xFFFFFFFFULL) | 1u;
        init_rt.next_device_logical_id_hi = static_cast<uint32_t>(next_device_logical_id_ >> 32);
        init_rt.min_enqueued_dt_us = INVALID_U32;
        std::memcpy([impl_->rt_state_buf contents], &init_rt, sizeof(init_rt));
    }

    impl_->live_params = MetalDispatchParamsHost{};
    impl_->live_params.max_dim_groups = std::min(std::max(cfg_.max_dim_groups, 1u), kMaxBatchDimGroups);
    impl_->live_params.max_frontier_items = budget_.max_frontier_items;
    impl_->live_params.max_seg_messages = budget_.max_seg_messages;
    impl_->live_params.max_morpho_proposals = budget_.max_morpho_proposals;
    impl_->live_params.max_node_deltas = impl_->max_node_deltas;
    impl_->live_params.max_pending_preds = std::max(budget_.max_pending_preds, 64u);
    impl_->live_params.max_act_pages = std::max(budget_.max_act_pages, 1u);
    impl_->live_params.max_traj_pages = std::max(budget_.max_traj_pages, 1u);
    impl_->live_params.max_node_pages = std::max(budget_.max_node_pages, 1u);
    impl_->live_params.max_edge_pages = std::max(budget_.max_edge_pages, 1u);
    impl_->live_params.max_dim_group_pages = std::max(budget_.max_dim_group_pages, 1u);
    impl_->live_params.max_cold_pages = std::max(budget_.max_cold_pages, 1u);
    impl_->live_params.max_weak_forks_per_traj = budget_.max_weak_forks_per_traj;
    impl_->live_params.max_horizon_cap = budget_.max_horizon_cap;
    impl_->live_params.active_region_count = bound_state_ ? std::max(1u, std::min(bound_state_->active_region_count, MAX_REGIONS_V2)) : 4u;
    impl_->live_params.active_segment_count = bound_state_ ? std::max(1u, std::min(bound_state_->active_segment_count, MAX_SEGMENTS_V2)) : 8u;
    impl_->live_params.auto_quiet_enable = 0u;

    initialized_ = true;
}

void MetalContinuumBackend::shutdown() {
    if (impl_) impl_->release_all();
    initialized_ = false;
}

uint64_t MetalContinuumBackend::upload_full_state(const ContinuumArenaBindings& host_arena) {
    if (!initialized_) {
        throw std::runtime_error("MetalContinuumBackend::upload_full_state called before initialize()");
    }
    const bool priv = (cfg_.storage_policy == MetalStoragePolicy::PRIVATE_HOT_WITH_SHARED_RING);
    uint64_t bytes = 0;

    if (host_arena.config) {
        active_cfg_ = *host_arena.config;
        std::memcpy([impl_->cfg_buf contents], &active_cfg_, sizeof(ContinuumConfigV2));
        bytes += sizeof(ContinuumConfigV2);
    }
    if (host_arena.regions) {
        std::memcpy([impl_->regions_buf contents], host_arena.regions, sizeof(RegionV2) * MAX_REGIONS_V2);
        bytes += sizeof(RegionV2) * MAX_REGIONS_V2;
    }
    if (host_arena.segments) {
        std::memcpy([impl_->segments_buf contents], host_arena.segments, sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2);
        bytes += sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2;
    }
    if (host_arena.slow_manifold) {
        std::memcpy([impl_->slow_manifold_buf contents], host_arena.slow_manifold, sizeof(SlowManifoldV2));
        bytes += sizeof(SlowManifoldV2);
    }

    auto upload_vec = [&](const auto* vec_ptr, id<MTLBuffer> dst, uint32_t max_pages, uint32_t& out_cnt) {
        if (!vec_ptr || vec_ptr->empty()) {
            out_cnt = 0;
            return;
        }
        out_cnt = std::min<uint32_t>(static_cast<uint32_t>(vec_ptr->size()), max_pages);
        bytes += impl_->copy_host_to_buf(
            vec_ptr->data(), out_cnt * sizeof(typename std::decay_t<decltype(*vec_ptr)>::value_type), dst, priv);
    };

    MetalRuntimeStateHost prev_rt{};
    std::memcpy(&prev_rt, [impl_->rt_state_buf contents], sizeof(prev_rt));
    const uint32_t prev_act_pages = std::min(prev_rt.act_page_count, budget_.max_act_pages);
    const uint32_t prev_traj_pages = std::min(prev_rt.traj_page_count, budget_.max_traj_pages);

    upload_vec(host_arena.node_pages, impl_->node_pages_buf, budget_.max_node_pages, impl_->live_params.node_page_count);
    upload_vec(host_arena.act_pages, impl_->act_pages_buf, budget_.max_act_pages, impl_->live_params.act_page_count);
    upload_vec(host_arena.traj_pages, impl_->traj_pages_buf, budget_.max_traj_pages, impl_->live_params.traj_page_count);
    upload_vec(host_arena.edge_pages, impl_->edge_pages_buf, budget_.max_edge_pages, impl_->live_params.edge_page_count);
    upload_vec(host_arena.dim_group_pages, impl_->dim_group_pages_buf, budget_.max_dim_group_pages, impl_->live_params.dim_group_page_count);
    upload_vec(host_arena.cold_pages, impl_->cold_pages_buf, budget_.max_cold_pages, impl_->live_params.cold_page_count);

    // Defensively zero any trailing device-allocated pages if host page count shrank
    auto zero_tail_pages = [&](id<MTLBuffer> buf, uint32_t new_cnt, uint32_t old_cnt, size_t elem_size) {
        if (new_cnt >= old_cnt || buf == nil) return;
        const size_t offset = static_cast<size_t>(new_cnt) * elem_size;
        const size_t len = static_cast<size_t>(old_cnt - new_cnt) * elem_size;
        if (!priv) {
            std::memset(static_cast<uint8_t*>([buf contents]) + offset, 0, len);
        } else {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit fillBuffer:buf range:NSMakeRange(offset, len) value:0];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
    };
    zero_tail_pages(impl_->act_pages_buf, impl_->live_params.act_page_count, prev_act_pages, sizeof(ActivationPage));
    zero_tail_pages(impl_->traj_pages_buf, impl_->live_params.traj_page_count, prev_traj_pages, sizeof(TrajectoryPage));

    auto upload_map = [&](const IdMapTable* tbl, id<MTLBuffer> dst, uint32_t cap, uint32_t& out_mask) {
        if (!tbl || tbl->entries.empty()) {
            out_mask = 0;
            return;
        }
        if (tbl->entries.size() > cap) {
            throw std::runtime_error("MetalContinuumBackend: IdMapTable exceeds device map buffer capacity");
        }
        out_mask = tbl->mask;
        bytes += impl_->copy_host_to_buf(tbl->entries.data(), tbl->entries.size() * sizeof(IdMapEntry), dst, priv);
    };

    upload_map(host_arena.node_id_map, impl_->node_map_buf, impl_->node_map_cap, impl_->live_params.node_map_mask);
    upload_map(host_arena.act_id_map, impl_->act_map_buf, impl_->act_map_cap, impl_->live_params.act_map_mask);
    upload_map(host_arena.traj_id_map, impl_->traj_map_buf, impl_->traj_map_cap, impl_->live_params.traj_map_mask);
    upload_map(host_arena.edge_id_map, impl_->edge_map_buf, impl_->edge_map_cap, impl_->live_params.edge_map_mask);

    uint32_t mcnt = 0;
    if (host_arena.seg_messages && !host_arena.seg_messages->empty()) {
        mcnt = std::min<uint32_t>(static_cast<uint32_t>(host_arena.seg_messages->size()), budget_.max_seg_messages);
        bytes += impl_->copy_host_to_buf(host_arena.seg_messages->data(), mcnt * sizeof(SegmentMessageV2), impl_->seg_msgs_buf, priv);
    }

    const uint32_t pp_cap = std::max(budget_.max_pending_preds, 64u);
    impl_->live_params.max_pending_preds = pp_cap;
    std::memset([impl_->pending_preds_buf contents], 0, pp_cap * sizeof(PendingPrediction));
    if (host_arena.pending_preds && !host_arena.pending_preds->empty()) {
        const uint32_t pcnt = std::min<uint32_t>(static_cast<uint32_t>(host_arena.pending_preds->size()), pp_cap);
        std::memcpy([impl_->pending_preds_buf contents], host_arena.pending_preds->data(), pcnt * sizeof(PendingPrediction));
        bytes += pcnt * sizeof(PendingPrediction);
    }

    if (bound_state_) {
        impl_->live_params.geom_version = bound_state_->geom_version;
        impl_->live_params.law_version = bound_state_->law_version;
        impl_->live_params.active_region_count = std::max(1u, std::min(bound_state_->active_region_count, MAX_REGIONS_V2));
        impl_->live_params.active_segment_count = std::max(1u, std::min(bound_state_->active_segment_count, MAX_SEGMENTS_V2));
        next_device_logical_id_ = (std::max(bound_state_->next_device_logical_id, next_device_logical_id_) | 1ULL);
        bound_state_->next_device_logical_id = next_device_logical_id_;
        std::memcpy([impl_->readouts_buf contents], bound_state_->readouts, sizeof(BimodalReadout) * READOUT_TABLE_CAP);
        bytes += sizeof(BimodalReadout) * READOUT_TABLE_CAP;
    } else {
        next_device_logical_id_ |= 1ULL;
    }

    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    rt.act_page_count = impl_->live_params.act_page_count;
    rt.traj_page_count = impl_->live_params.traj_page_count;
    rt.node_page_count = impl_->live_params.node_page_count;
    rt.edge_page_count = impl_->live_params.edge_page_count;
    rt.dim_group_page_count = impl_->live_params.dim_group_page_count;
    rt.cold_page_count = impl_->live_params.cold_page_count;
    rt.geom_version = impl_->live_params.geom_version;
    rt.law_version = impl_->live_params.law_version;
    rt.act_page_alloc_lock = 0u;
    rt.traj_page_alloc_lock = 0u;
    rt.host_overflow_count = 0u;
    rt.morpho_write_idx = 0u;
    if (bound_state_) {
        rt.quiet_cursor = static_cast<uint32_t>(bound_state_->quiet_cursor);
    }
    rt.msg_write_idx = mcnt;
    rt.next_device_logical_id_lo = static_cast<uint32_t>(next_device_logical_id_ & 0xFFFFFFFFULL);
    rt.next_device_logical_id_hi = static_cast<uint32_t>(next_device_logical_id_ >> 32);
    std::memcpy([impl_->rt_state_buf contents], &rt, sizeof(rt));

    domain_ownership_.hot_pages = DomainOwner::DEVICE;
    domain_ownership_.id_maps = DomainOwner::DEVICE;
    domain_ownership_.regions_mod = DomainOwner::DEVICE;
    domain_ownership_.hot_pages_ver++;
    domain_ownership_.id_maps_ver++;
    domain_ownership_.regions_mod_ver++;
    sync_ownership_to_state();

    device_stats_.host_to_device_bytes += bytes;
    return bytes;
}

uint64_t MetalContinuumBackend::upload_sensory_and_control_delta(
    const ContinuumArenaBindings& host_arena,
    const std::vector<WorkItem>& ingress_work,
    double native_time)
{
    if (!initialized_) {
        throw std::runtime_error("MetalContinuumBackend::upload_sensory_and_control_delta before initialize()");
    }
    uint64_t bytes = 0;
    if (host_arena.config) {
        active_cfg_ = *host_arena.config;
        std::memcpy([impl_->cfg_buf contents], &active_cfg_, sizeof(ContinuumConfigV2));
        bytes += sizeof(ContinuumConfigV2);
    }
    if (host_arena.regions) {
        std::memcpy([impl_->regions_buf contents], host_arena.regions, sizeof(RegionV2) * MAX_REGIONS_V2);
        bytes += sizeof(RegionV2) * MAX_REGIONS_V2;
    }
    if (host_arena.segments) {
        std::memcpy([impl_->segments_buf contents], host_arena.segments, sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2);
        bytes += sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2;
    }

    const uint32_t raw_cnt = static_cast<uint32_t>(ingress_work.size());
    const uint32_t n_copy = std::min<uint32_t>(raw_cnt, budget_.max_frontier_items);
    if (n_copy > 0) {
        std::memcpy([impl_->work_in_buf contents], ingress_work.data(), n_copy * sizeof(WorkItem));
        bytes += n_copy * sizeof(WorkItem);
    }
    if (raw_cnt > budget_.max_frontier_items && host_arena.stats) {
        const uint32_t dropped = raw_cnt - budget_.max_frontier_items;
        host_arena.stats->frontier_overflow_dropped += dropped;
        device_stats_.frontier_overflow_dropped += dropped;
    }
    impl_->live_params.in_work_count = n_copy;
    impl_->live_params.now_time_bits = double_to_bits(native_time);
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    rt.next_frontier_count = n_copy;
    std::memcpy([impl_->rt_state_buf contents], &rt, sizeof(rt));
    synced_frontier_snapshot_ = ingress_work;
    frontier_dirty_host_ = false;
    domain_ownership_.frontier = DomainOwner::DEVICE;
    domain_ownership_.frontier_ver++;
    sync_ownership_to_state();
    device_stats_.host_to_device_bytes += bytes;
    impl_->pending_h2d_bytes += bytes;
    return bytes;
}

void MetalContinuumBackend::begin_command_batch() {
    if (!initialized_) {
        throw std::runtime_error("MetalContinuumBackend::begin_command_batch before initialize()");
    }
    if (impl_->active_cmd_buf != nil) return;
    @autoreleasepool {
        impl_->active_cmd_buf = SC_MTL_RETAIN([impl_->queue commandBuffer]);
        impl_->active_compute_enc = SC_MTL_RETAIN([impl_->active_cmd_buf computeCommandEncoder]);
        impl_->bind_canonical_arena(impl_->active_compute_enc);
        impl_->encoded_batches_in_cmd = 0;
        impl_->pending_h2d_bytes = 0;
        impl_->pending_d2h_bytes = 0;
    }
}

void MetalContinuumBackend::encode_compact_and_schedule(
    double native_time,
    uint32_t ingress_work_count,
    uint32_t max_batches_per_wave,
    bool auto_quiet_enable)
{
    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;

    const uint32_t simd_w = std::max<uint32_t>(static_cast<uint32_t>(impl_->pso_geom_predict.threadExecutionWidth), 1u);
    const uint32_t tg_threads = std::min<uint32_t>(256u, caps_.max_threads_per_threadgroup);
    const uint32_t simds_per_tg = std::max<uint32_t>(tg_threads / simd_w, 1u);

    MetalDispatchParamsHost p = impl_->live_params;
    p.now_time_bits = double_to_bits(native_time);
    p.in_work_count = (ingress_work_count == INVALID_U32)
                          ? INVALID_U32
                          : std::min(ingress_work_count, budget_.max_frontier_items);
    p.simds_per_tg_dispatch = simds_per_tg;
    p.max_batches_per_wave = max_batches_per_wave;
    p.auto_quiet_enable = auto_quiet_enable ? 1u : 0u;
    p.batch_header = WorkBatchHeader{};

    [enc setComputePipelineState:impl_->pso_work_compact];
    [enc setBytes:&p length:sizeof(p) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    impl_->encoded_batches_in_cmd += 1;
}

void MetalContinuumBackend::encode_native_step_sequence(
    double native_time,
    bool include_retro_pass,
    bool include_plasticity_pass)
{
    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;
    const uint64_t now_bits = double_to_bits(native_time);
    const uint32_t max_dg = impl_->live_params.max_dim_groups;

    auto dispatch_op_phase = [&](OpTypeV2 op, id<MTLComputePipelineState> pso, uint32_t ph) {
        const uint32_t simd_w = std::max<uint32_t>(static_cast<uint32_t>(pso.threadExecutionWidth), 1u);
        const uint32_t tg_threads = std::min<uint32_t>(256u, caps_.max_threads_per_threadgroup);
        const uint32_t aligned_tg = std::max(simd_w, (tg_threads / simd_w) * simd_w);

        [enc setComputePipelineState:pso];
        for (uint32_t dg = 0; dg < max_dg; ++dg) {
            const uint32_t slot = (ph * OP_COUNT + static_cast<uint32_t>(op)) * max_dg + dg;
            MetalDispatchParamsHost p = impl_->live_params;
            p.now_time_bits = now_bits;
            p.batch_header.op_type = op;
            p.batch_header.dim_group_id = static_cast<uint16_t>(dg);
            p.batch_header.stage_phase = ph;
            p.batch_header.item_count = INVALID_U32;
            p.batch_header.batch_native_time = native_time;

            [enc setBytes:&p length:sizeof(p) atIndex:0];
            [enc dispatchThreadgroupsWithIndirectBuffer:impl_->indirect_args_buf
                                   indirectBufferOffset:slot * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                                  threadsPerThreadgroup:MTLSizeMake(aligned_tg, 1, 1)];
            impl_->encoded_batches_in_cmd += 1;
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };

    // Single-command-buffer multi-step chain strictly ordered by stage_phase (0..3) with buffer barriers
    for (uint32_t ph = 0u; ph < kMaxStagePhases; ++ph) {
        dispatch_op_phase(OP_SEGMENT_MSG_DELIVER,   impl_->pso_seg_deliver,   ph);
        dispatch_op_phase(OP_GEOM_PREDICT_RESOLVE,  impl_->pso_geom_predict,  ph);
        dispatch_op_phase(OP_HIST_ATTN_DEREF,       impl_->pso_hist_attn,     ph);
        dispatch_op_phase(OP_FRONTIER_PROPAGATE,    impl_->pso_frontier_prop, ph);
        dispatch_op_phase(OP_WEAK_FORK_EVAL,        impl_->pso_weak_fork,     ph);
        if (include_retro_pass) {
            dispatch_op_phase(OP_RETRO_CAUSAL_TRAVERSE, impl_->pso_retro_causal, ph);
        }
        if (include_plasticity_pass) {
            dispatch_op_phase(OP_PLASTICITY_GEOM_UPD, impl_->pso_plasticity, ph);
        }
    }
}

void MetalContinuumBackend::encode_commit_deltas_pass(double native_time) {
    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;
    const uint32_t tg_threads = std::min<uint32_t>(256u, caps_.max_threads_per_threadgroup);

    MetalDispatchParamsHost p = impl_->live_params;
    p.now_time_bits = double_to_bits(native_time);
    p.batch_header = WorkBatchHeader{};

    [enc setComputePipelineState:impl_->pso_commit_deltas];
    [enc setBytes:&p length:sizeof(p) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    impl_->encoded_batches_in_cmd += 1;
}

void MetalContinuumBackend::encode_commit_morpho_local_pass(double native_time, bool indirect) {
    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;

    MetalDispatchParamsHost p = impl_->live_params;
    p.now_time_bits = double_to_bits(native_time);
    p.batch_header = WorkBatchHeader{};

    [enc setComputePipelineState:impl_->pso_commit_morpho_local];
    [enc setBytes:&p length:sizeof(p) atIndex:0];
    if (indirect) {
        [enc dispatchThreadgroupsWithIndirectBuffer:impl_->indirect_args_buf
                               indirectBufferOffset:kSlotMorphoLocal * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                              threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    impl_->encoded_batches_in_cmd += 1;
}

void MetalContinuumBackend::encode_quiet_consolidation_pass(double native_time, bool indirect) {
    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;
    const uint32_t simd_w = std::max<uint32_t>(static_cast<uint32_t>(impl_->pso_quiet_consolidate.threadExecutionWidth), 32u);

    MetalDispatchParamsHost p = impl_->live_params;
    p.now_time_bits = double_to_bits(native_time);
    p.batch_header = WorkBatchHeader{};
    p.batch_header.op_type = OP_QUIET_CONSOLIDATE;
    p.batch_header.batch_native_time = native_time;

    [enc setComputePipelineState:impl_->pso_quiet_consolidate];
    [enc setBytes:&p length:sizeof(p) atIndex:0];
    if (indirect) {
        [enc dispatchThreadgroupsWithIndirectBuffer:impl_->indirect_args_buf
                               indirectBufferOffset:kSlotQuietConsol * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                              threadsPerThreadgroup:MTLSizeMake(simd_w, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(simd_w, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    impl_->encoded_batches_in_cmd += 1;
}

void MetalContinuumBackend::encode_build_compact_summary_pass(double native_time) {
    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;

    MetalDispatchParamsHost p = impl_->live_params;
    p.now_time_bits = double_to_bits(native_time);
    p.batch_header = WorkBatchHeader{};

    [enc setComputePipelineState:impl_->pso_build_compact_summary];
    [enc setBytes:&p length:sizeof(p) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    impl_->encoded_batches_in_cmd += 1;
}

uint32_t MetalContinuumBackend::execute_resident_chain(
    uint32_t max_waves,
    uint32_t max_batches_per_wave)
{
    const MetalStepResult res = execute_resident_chain(
        max_waves, max_batches_per_wave, -1.0, /*include_retro_pass=*/true, /*include_plasticity_pass=*/true);
    return res.items_executed;
}

MetalStepResult MetalContinuumBackend::execute_resident_chain(
    uint32_t max_waves,
    uint32_t max_batches_per_wave,
    double native_time,
    bool include_retro_pass,
    bool include_plasticity_pass)
{
    if (!initialized_) {
        throw std::runtime_error("MetalContinuumBackend::execute_resident_chain called before initialize()");
    }
    if (max_waves == 0) return MetalStepResult{};

    // Refresh only scalar ContinuumConfigV2 if state is bound (ZERO upload_full_state!)
    if (bound_state_) {
        active_cfg_ = bound_state_->cfg;
        std::memcpy([impl_->cfg_buf contents], &active_cfg_, sizeof(ContinuumConfigV2));
        impl_->live_params.geom_version = std::max(impl_->live_params.geom_version, bound_state_->geom_version);
        impl_->live_params.law_version = std::max(impl_->live_params.law_version, bound_state_->law_version);
    }
    const double t_exec = (native_time >= 0.0)
                              ? native_time
                              : (bound_state_ ? bound_state_->native_time : bits_to_double(impl_->live_params.now_time_bits));

    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult pre = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += pre.device_to_host_bytes_delta;
        }
    }

    MetalRuntimeStateHost rt_before{};
    std::memcpy(&rt_before, [impl_->rt_state_buf contents], sizeof(rt_before));
    const uint32_t ops_before = rt_before.stat_ops_executed;

    begin_command_batch();
    for (uint32_t wave = 0; wave < max_waves; ++wave) {
        const uint32_t in_cnt = (wave == 0) ? impl_->live_params.in_work_count : INVALID_U32;
        encode_compact_and_schedule(t_exec, in_cnt, max_batches_per_wave);
        encode_native_step_sequence(t_exec, include_retro_pass, include_plasticity_pass);
        if (include_plasticity_pass) {
            encode_commit_deltas_pass(t_exec);
        }
    }

    MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
    MetalRuntimeStateHost rt_after{};
    std::memcpy(&rt_after, [impl_->rt_state_buf contents], sizeof(rt_after));
    const uint32_t ops_after = rt_after.stat_ops_executed;
    res.items_executed = (ops_after >= ops_before) ? (ops_after - ops_before) : ops_after;

    domain_ownership_.hot_pages = DomainOwner::DEVICE;
    domain_ownership_.frontier = DomainOwner::DEVICE;
    domain_ownership_.id_maps = DomainOwner::DEVICE;
    domain_ownership_.regions_mod = DomainOwner::DEVICE;
    domain_ownership_.deltas = DomainOwner::DEVICE;
    sync_ownership_to_state();
    if (bound_state_) {
        bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
    }
    return res;
}

bool MetalContinuumBackend::query_next_ready_time(double& out_next_time) const {
    if (!initialized_) return false;
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult res = flush_and_wait_const(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
        }
    }

    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    device_stats_.device_to_host_bytes += sizeof(rt);
    if (bound_state_) {
        bound_state_->stats.device_to_host_bytes += sizeof(rt);
    }

    bool found = false;
    double best = 0.0;
    if (rt.has_next_ready_time != 0u) {
        const uint64_t bits = (static_cast<uint64_t>(rt.min_next_ready_time_hi) << 32) |
                              static_cast<uint64_t>(rt.min_next_ready_time_lo);
        best = bits_to_double(bits);
        found = std::isfinite(best);
    }
    if (rt.min_enqueued_dt_us != INVALID_U32) {
        const double t_now = bits_to_double(impl_->live_params.now_time_bits);
        const double t_enq = t_now + static_cast<double>(rt.min_enqueued_dt_us) * 1e-6;
        if (std::isfinite(t_enq) && (!found || t_enq < best)) {
            best = t_enq;
            found = true;
        }
    }

    const uint32_t mcnt = std::min(rt.msg_write_idx, budget_.max_seg_messages);
    if (mcnt > 0u) {
        const bool priv = (cfg_.storage_policy == MetalStoragePolicy::PRIVATE_HOT_WITH_SHARED_RING);
        seg_msg_scratch_.resize(mcnt);
        const uint64_t msg_bytes = impl_->copy_buf_to_host(
            impl_->seg_msgs_buf, seg_msg_scratch_.data(), mcnt * sizeof(SegmentMessageV2), priv);
        device_stats_.device_to_host_bytes += msg_bytes;
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += msg_bytes;
        }
        for (uint32_t mi = 0u; mi < mcnt; ++mi) {
            const SegmentMessageV2& msg = seg_msg_scratch_[mi];
            if (msg.valid != 0u && std::isfinite(msg.delivery_time)) {
                if (!found || msg.delivery_time < best) {
                    best = msg.delivery_time;
                    found = true;
                }
            }
        }
    }

    if (found) out_next_time = best;
    return found;
}

IngressResult MetalContinuumBackend::ingest_event_to_device(
    const SensoryIngressPacket& pkt,
    const WorkItem* new_items,
    uint32_t new_count)
{
    MetalSensoryEventPacket mpkt{};
    mpkt.event_time = (pkt.has_input == 0u && pkt.has_consequence == 0u && pkt.native_time == 0.0)
                          ? (bound_state_ ? bound_state_->native_time : bits_to_double(impl_->live_params.now_time_bits))
                          : pkt.native_time;
    mpkt.event_correlation_id = pkt.event_correlation_id;
    mpkt.target_traj_id = pkt.target_traj_id;
    mpkt.act_logical_id = pkt.pred_act_id;
    mpkt.target_node_id = pkt.target_node_id;
    if (new_items != nullptr && new_count > 0u) {
        mpkt.segment_id = new_items[0].segment_id;
        mpkt.region_id = new_items[0].region_id;
    }
    mpkt.has_input = pkt.has_input;
    mpkt.has_consequence = pkt.has_consequence;
    mpkt.has_ctx = pkt.has_ctx;
    mpkt.register_pending_pred = (pkt.has_input != 0u) ? 1u : 0u;
    mpkt.consequence_mag = pkt.consequence_mag;
    mpkt.accept_window = 2.5f;
    std::memcpy(mpkt.x_obs, pkt.x_obs, sizeof(float) * D_OBS_V2);
    std::memcpy(mpkt.c_obs, pkt.c_obs, sizeof(float) * D_CTX_V2);
    std::memcpy(mpkt.y_obs, pkt.y_obs, sizeof(float) * D_OUT_V2);

    if (pkt.has_input != 0u) {
        sc_canon_project_obs_to_z(pkt.x_obs, pkt.c_obs, pkt.has_ctx, mpkt.z_geom);
    }

    const bool run_sensory_kernel = (pkt.has_input != 0u || pkt.has_consequence != 0u);
    IngressResult res{};
    if (run_sensory_kernel && impl_ && impl_->ingress_result_buf != nil) {
        std::memset([impl_->ingress_result_buf contents], 0, sizeof(IngressResult));
    }

    (void)ingest_event_to_device(mpkt, new_items, new_count);

    if (run_sensory_kernel && impl_ && impl_->ingress_result_buf != nil) {
        std::memcpy(&res, [impl_->ingress_result_buf contents], sizeof(IngressResult));
        device_stats_.device_to_host_bytes += sizeof(IngressResult);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += sizeof(IngressResult);
        }
    } else if (!run_sensory_kernel && new_count > 0u) {
        res.accepted = 1u;
    }
    return res;
}

bool MetalContinuumBackend::query_prediction_readout(
    uint64_t event_correlation_id,
    BimodalReadout& out_readout) const
{
    if (!initialized_ || event_correlation_id == 0ULL || !impl_ || impl_->readouts_buf == nil) {
        return false;
    }
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult res = flush_and_wait_const(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
        }
    }
    const BimodalReadout* tbl = static_cast<const BimodalReadout*>([impl_->readouts_buf contents]);
    device_stats_.device_to_host_bytes += sizeof(BimodalReadout);
    if (bound_state_) {
        bound_state_->stats.device_to_host_bytes += sizeof(BimodalReadout);
    }
    for (uint32_t i = 0u; i < READOUT_TABLE_CAP; ++i) {
        if (tbl[i].status != READOUT_EMPTY && tbl[i].event_correlation_id == event_correlation_id) {
            out_readout = tbl[i];
            return true;
        }
    }
    return false;
}

uint64_t MetalContinuumBackend::ingest_event_to_device(
    const MetalSensoryEventPacket& pkt,
    const WorkItem* new_items,
    uint32_t new_count)
{
    if (!initialized_) {
        throw std::runtime_error("MetalContinuumBackend::ingest_event_to_device called before initialize()");
    }
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
        }
    }

    const bool run_sensory_kernel = (pkt.has_input != 0u || pkt.has_consequence != 0u);
    uint64_t bytes = run_sensory_kernel ? sizeof(MetalSensoryEventPacket) : 0ULL;
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));

    const uint32_t cur_in = std::min(rt.next_frontier_count, budget_.max_frontier_items);
    const uint32_t room = (budget_.max_frontier_items > cur_in) ? (budget_.max_frontier_items - cur_in) : 0u;
    const uint32_t n_add = (new_items != nullptr) ? std::min(new_count, room) : 0u;
    if (n_add > 0u) {
        WorkItem* win_ptr = static_cast<WorkItem*>([impl_->work_in_buf contents]);
        std::memcpy(win_ptr + cur_in, new_items, n_add * sizeof(WorkItem));
        bytes += n_add * sizeof(WorkItem);
    }
    if (new_count > n_add) {
        const uint32_t dropped = new_count - n_add;
        device_stats_.frontier_overflow_dropped += dropped;
        if (bound_state_) bound_state_->stats.frontier_overflow_dropped += dropped;
    }

    rt.next_frontier_count = cur_in + n_add;
    std::memcpy([impl_->rt_state_buf contents], &rt, sizeof(rt));

    impl_->live_params.in_work_count = rt.next_frontier_count;
    if (run_sensory_kernel || pkt.event_time > 0.0) {
        impl_->live_params.now_time_bits = double_to_bits(pkt.event_time);
    }

    if (run_sensory_kernel) {
        begin_command_batch();
        id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;
        MetalDispatchParamsHost p = impl_->live_params;
        p.batch_header = WorkBatchHeader{};
        [enc setComputePipelineState:impl_->pso_ingest_sensory];
        [enc setBytes:&p length:sizeof(p) atIndex:0];
        [enc setBytes:&pkt length:sizeof(pkt) atIndex:25];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        impl_->encoded_batches_in_cmd += 1;

        const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
        }
    }

    device_stats_.host_to_device_bytes += bytes;
    if (bound_state_) {
        bound_state_->stats.host_to_device_bytes += bytes;
    }
    frontier_dirty_host_ = false;
    domain_ownership_.frontier = DomainOwner::DEVICE;
    domain_ownership_.hot_pages = DomainOwner::DEVICE;
    domain_ownership_.id_maps = DomainOwner::DEVICE;
    sync_ownership_to_state();
    return bytes;
}

MetalStepResult MetalContinuumBackend::flush_and_wait(
    bool readback_proposals_and_deltas,
    bool readback_full_stats)
{
    return flush_and_wait_const(readback_proposals_and_deltas, readback_full_stats);
}

MetalStepResult MetalContinuumBackend::flush_and_wait_const(
    bool readback_proposals_and_deltas,
    bool readback_full_stats) const
{
    MetalStepResult res{};
    if (!initialized_ || impl_->active_cmd_buf == nil) return res;

    @autoreleasepool {
        if (impl_->active_compute_enc != nil) {
            [impl_->active_compute_enc endEncoding];
            SC_MTL_RELEASE(impl_->active_compute_enc);
        }
        id<MTLCommandBuffer> cb = impl_->active_cmd_buf;
        [cb commit];
        [cb waitUntilCompleted]; // Boundary synchronization ONLY!
        if (cb.error) {
            std::string msg = [cb.error.localizedDescription UTF8String];
            SC_MTL_RELEASE(impl_->active_cmd_buf);
            throw std::runtime_error("MetalContinuumBackend: GPU command buffer execution failed: " + msg);
        }
        res.gpu_kernel_time_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        SC_MTL_RELEASE(impl_->active_cmd_buf);
    }

    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    uint64_t d2h = sizeof(rt);

    impl_->live_params.act_page_count = std::min(rt.act_page_count, budget_.max_act_pages);
    impl_->live_params.traj_page_count = std::min(rt.traj_page_count, budget_.max_traj_pages);
    impl_->live_params.node_page_count = std::min(std::max(impl_->live_params.node_page_count, rt.node_page_count), budget_.max_node_pages);
    impl_->live_params.edge_page_count = std::min(std::max(impl_->live_params.edge_page_count, rt.edge_page_count), budget_.max_edge_pages);
    impl_->live_params.dim_group_page_count = std::min(std::max(impl_->live_params.dim_group_page_count, rt.dim_group_page_count), budget_.max_dim_group_pages);
    impl_->live_params.cold_page_count = std::min(std::max(impl_->live_params.cold_page_count, rt.cold_page_count), budget_.max_cold_pages);
    impl_->live_params.geom_version = std::max(impl_->live_params.geom_version, rt.geom_version);
    impl_->live_params.law_version = std::max(impl_->live_params.law_version, rt.law_version);
    next_device_logical_id_ = (static_cast<uint64_t>(rt.next_device_logical_id_hi) << 32) |
                              static_cast<uint64_t>(rt.next_device_logical_id_lo);

    res.batches_executed = impl_->encoded_batches_in_cmd;
    res.items_executed = rt.ready_work_total;
    res.morpho_proposals_ready = std::min(rt.host_overflow_count, budget_.max_morpho_proposals);
    res.node_deltas_ready = std::min(rt.delta_write_idx, impl_->max_node_deltas);
    res.next_frontier_count = std::min(rt.next_frontier_count, budget_.max_frontier_items);

    if (readback_proposals_and_deltas) {
        d2h += res.morpho_proposals_ready * sizeof(MorphoProposal);
        d2h += res.node_deltas_ready * sizeof(NodeDeltaRecord);
    }
    if (readback_full_stats) {
        device_stats_.batches_dispatched += impl_->encoded_batches_in_cmd;
        impl_->accumulate_rt_stats(rt, device_stats_, bound_state_ ? &bound_state_->stats : nullptr);
    }

    device_stats_.device_to_host_bytes += d2h;
    res.host_to_device_bytes_delta = impl_->pending_h2d_bytes;
    res.device_to_host_bytes_delta = d2h;

    impl_->live_params.in_work_count = res.next_frontier_count;
    return res;
}

uint64_t MetalContinuumBackend::download_hot_pages(ContinuumArenaBindings& host_arena) {
    if (!initialized_) return 0;
    const bool priv = (cfg_.storage_policy == MetalStoragePolicy::PRIVATE_HOT_WITH_SHARED_RING);
    uint64_t bytes = 0;

    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    impl_->live_params.act_page_count = std::min(rt.act_page_count, budget_.max_act_pages);
    impl_->live_params.traj_page_count = std::min(rt.traj_page_count, budget_.max_traj_pages);
    impl_->live_params.node_page_count = std::min(std::max(impl_->live_params.node_page_count, rt.node_page_count), budget_.max_node_pages);
    impl_->live_params.edge_page_count = std::min(std::max(impl_->live_params.edge_page_count, rt.edge_page_count), budget_.max_edge_pages);
    impl_->live_params.dim_group_page_count = std::min(std::max(impl_->live_params.dim_group_page_count, rt.dim_group_page_count), budget_.max_dim_group_pages);
    impl_->live_params.cold_page_count = std::min(std::max(impl_->live_params.cold_page_count, rt.cold_page_count), budget_.max_cold_pages);

    auto download_vec = [&](auto* vec_ptr, id<MTLBuffer> src, uint32_t cnt) {
        if (!vec_ptr || cnt == 0) return;
        vec_ptr->resize(cnt);
        bytes += impl_->copy_buf_to_host(
            src, vec_ptr->data(), cnt * sizeof(typename std::decay_t<decltype(*vec_ptr)>::value_type), priv);
    };

    download_vec(host_arena.node_pages, impl_->node_pages_buf, impl_->live_params.node_page_count);
    if (host_arena.node_pages) {
        for (auto& np : *host_arena.node_pages) {
            uint32_t exact_active = 0u;
            for (uint32_t s = 0u; s < NODE_PAGE_CAP; ++s) {
                if (np.logical_id[s] != 0ULL && np.status[s] != 0u) exact_active++;
            }
            np.active_count = exact_active;
        }
    }
    download_vec(host_arena.act_pages, impl_->act_pages_buf, impl_->live_params.act_page_count);
    // Recompute exact ActivationPage::used_count from logical_id[s] != 0 so it NEVER exceeds ACT_PAGE_CAP!
    if (host_arena.act_pages) {
        for (auto& ap : *host_arena.act_pages) {
            uint32_t exact_used = 0u;
            for (uint32_t s = 0u; s < ACT_PAGE_CAP; ++s) {
                if (ap.logical_id[s] != 0ULL) exact_used++;
            }
            ap.used_count = exact_used;
        }
    }
    download_vec(host_arena.traj_pages, impl_->traj_pages_buf, impl_->live_params.traj_page_count);
    // Recompute exact TrajectoryPage::active_count so recycled EXPIRED slots never exceed TRAJ_PAGE_CAP!
    if (host_arena.traj_pages) {
        for (auto& tp : *host_arena.traj_pages) {
            uint32_t exact_active = 0u;
            for (uint32_t s = 0u; s < TRAJ_PAGE_CAP; ++s) {
                if (tp.logical_id[s] != 0ULL && tp.status[s] != 0u) exact_active++;
            }
            tp.active_count = exact_active;
        }
    }
    download_vec(host_arena.edge_pages, impl_->edge_pages_buf, impl_->live_params.edge_page_count);
    if (host_arena.edge_pages) {
        for (auto& ep : *host_arena.edge_pages) {
            uint32_t exact_active = 0u;
            for (uint32_t s = 0u; s < EDGE_PAGE_CAP; ++s) {
                if (ep.active[s] != 0u) exact_active++;
            }
            ep.active_count = exact_active;
        }
    }
    download_vec(host_arena.dim_group_pages, impl_->dim_group_pages_buf, impl_->live_params.dim_group_page_count);
    download_vec(host_arena.cold_pages, impl_->cold_pages_buf, impl_->live_params.cold_page_count);
    if (host_arena.slow_manifold) {
        std::memcpy(host_arena.slow_manifold, [impl_->slow_manifold_buf contents], sizeof(SlowManifoldV2));
        bytes += sizeof(SlowManifoldV2);
    }

    auto download_map = [&](IdMapTable* tbl, id<MTLBuffer> src, uint32_t mask) {
        if (!tbl || mask == 0u) return;
        const uint32_t cap = mask + 1u;
        tbl->entries.resize(cap);
        tbl->mask = mask;
        bytes += impl_->copy_buf_to_host(src, tbl->entries.data(), cap * sizeof(IdMapEntry), priv);
        recompute_idmap_count(*tbl);
    };
    download_map(host_arena.node_id_map, impl_->node_map_buf, impl_->live_params.node_map_mask);
    download_map(host_arena.act_id_map, impl_->act_map_buf, impl_->live_params.act_map_mask);
    download_map(host_arena.traj_id_map, impl_->traj_map_buf, impl_->live_params.traj_map_mask);
    download_map(host_arena.edge_id_map, impl_->edge_map_buf, impl_->live_params.edge_map_mask);

    if (host_arena.regions) {
        std::memcpy(host_arena.regions, [impl_->regions_buf contents], sizeof(RegionV2) * MAX_REGIONS_V2);
        bytes += sizeof(RegionV2) * MAX_REGIONS_V2;
    }
    if (host_arena.segments) {
        std::memcpy(host_arena.segments, [impl_->segments_buf contents], sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2);
        bytes += sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2;
    }
    if (host_arena.seg_messages) {
        const uint32_t mcnt = std::min(rt.msg_write_idx, budget_.max_seg_messages);
        if (mcnt > 0u) {
            host_arena.seg_messages->resize(mcnt);
            bytes += impl_->copy_buf_to_host(
                impl_->seg_msgs_buf, host_arena.seg_messages->data(), mcnt * sizeof(SegmentMessageV2), priv);
        } else {
            host_arena.seg_messages->clear();
        }
    }
    if (host_arena.pending_preds) {
        const uint32_t pp_cap = std::min(impl_->live_params.max_pending_preds, budget_.max_pending_preds);
        if (pp_cap > 0u) {
            host_arena.pending_preds->resize(pp_cap);
            std::memcpy(host_arena.pending_preds->data(), [impl_->pending_preds_buf contents], pp_cap * sizeof(PendingPrediction));
            bytes += pp_cap * sizeof(PendingPrediction);
            while (!host_arena.pending_preds->empty() &&
                   host_arena.pending_preds->back().valid == 0u &&
                   host_arena.pending_preds->back().learning_pending == 0u) {
                host_arena.pending_preds->pop_back();
            }
        }
    }

    device_stats_.device_to_host_bytes += bytes;
    return bytes;
}

void MetalContinuumBackend::drain_morpho_proposals(std::vector<MorphoProposal>& out_proposals) {
    out_proposals.clear();
    if (!initialized_) return;
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    const uint32_t n = std::min(rt.host_overflow_count, budget_.max_morpho_proposals);
    if (n == 0) return;
    out_proposals.resize(n);
    std::memcpy(out_proposals.data(), [impl_->morpho_buf contents], n * sizeof(MorphoProposal));
    device_stats_.device_to_host_bytes += n * sizeof(MorphoProposal);
}

void MetalContinuumBackend::drain_node_deltas(std::vector<NodeDeltaRecord>& out_deltas) {
    out_deltas.clear();
    if (!initialized_) return;
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    const uint32_t n = std::min(rt.delta_write_idx, impl_->max_node_deltas);
    if (n == 0) return;
    out_deltas.resize(n);
    std::memcpy(out_deltas.data(), [impl_->deltas_buf contents], n * sizeof(NodeDeltaRecord));
}

void MetalContinuumBackend::drain_next_frontier_items(std::vector<WorkItem>& out_items) {
    out_items.clear();
    if (!initialized_) return;
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    const uint32_t n = std::min(rt.next_frontier_count, budget_.max_frontier_items);
    if (n == 0) return;
    out_items.resize(n);
    std::memcpy(out_items.data(), [impl_->work_in_buf contents], n * sizeof(WorkItem));
    device_stats_.device_to_host_bytes += n * sizeof(WorkItem);
}

// ----------------------------------------------------------------------------
// IContinuumBackend interface adapters (zero silent CPU fallback!)
// ----------------------------------------------------------------------------
void MetalContinuumBackend::bind_state(ContinuumV2State* state) {
    if (!state) {
        throw std::invalid_argument("MetalContinuumBackend::bind_state: null ContinuumV2State");
    }
    bound_state_ = state;
    equiv_.deterministic_reduction = state->cfg.deterministic_reduction;
    frontier_dirty_host_ = true;
    synced_frontier_snapshot_.clear();
    if (!initialized_) {
        initialize(state->budget, state->cfg);
    }
}

void MetalContinuumBackend::sync_host_to_device() {
    if (!bound_state_) {
        throw std::runtime_error("MetalContinuumBackend::sync_host_to_device: no state bound");
    }
    // Rehash host IdMapTables to pre-allocated device table capacities so GPU allocations
    // never overflow small initial 256-entry maps and upload/download masks stay identical.
    if (initialized_) {
        if (bound_state_->node_id_map.entries.size() < impl_->node_map_cap) bound_state_->node_id_map.rehash(impl_->node_map_cap);
        if (bound_state_->act_id_map.entries.size()  < impl_->act_map_cap)  bound_state_->act_id_map.rehash(impl_->act_map_cap);
        if (bound_state_->traj_id_map.entries.size() < impl_->traj_map_cap) bound_state_->traj_id_map.rehash(impl_->traj_map_cap);
        if (bound_state_->edge_id_map.entries.size() < impl_->edge_map_cap) bound_state_->edge_id_map.rehash(impl_->edge_map_cap);
    }
    ContinuumArenaBindings b = ContinuumArenaBindings::from_state(*bound_state_);
    uint64_t bytes = upload_full_state(b);
    const bool host_changed = frontier_dirty_host_ ||
        bound_state_->frontier.size() != synced_frontier_snapshot_.size() ||
        !std::equal(bound_state_->frontier.begin(), bound_state_->frontier.end(),
                    synced_frontier_snapshot_.begin(), work_item_equal);
    if (host_changed) {
        bytes += upload_sensory_and_control_delta(b, bound_state_->frontier, bound_state_->native_time);
    }
    bound_state_->stats.host_to_device_bytes += bytes;
}

void MetalContinuumBackend::sync_device_to_host() {
    if (!bound_state_) {
        throw std::runtime_error("MetalContinuumBackend::sync_device_to_host: no state bound");
    }
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/true, /*readback_full_stats=*/true);
        bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
    }

    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    const uint64_t dev_id = (static_cast<uint64_t>(rt.next_device_logical_id_hi) << 32) |
                            static_cast<uint64_t>(rt.next_device_logical_id_lo);
    next_device_logical_id_ = (std::max(bound_state_->next_device_logical_id, dev_id) | 1ULL);
    bound_state_->next_device_logical_id = next_device_logical_id_;
    bound_state_->geom_version = std::max(bound_state_->geom_version, rt.geom_version);
    bound_state_->law_version = std::max(bound_state_->law_version, rt.law_version);
    bound_state_->quiet_cursor = std::max<uint64_t>(bound_state_->quiet_cursor, rt.quiet_cursor);
    impl_->accumulate_rt_stats(rt, device_stats_, &bound_state_->stats);
    impl_->last_synced_rt = rt;

    ContinuumArenaBindings b = ContinuumArenaBindings::from_state(*bound_state_);
    (void)download_hot_pages(b);
    std::memcpy(bound_state_->readouts, [impl_->readouts_buf contents], sizeof(BimodalReadout) * READOUT_TABLE_CAP);
    drain_next_frontier_items(bound_state_->frontier);
    synced_frontier_snapshot_ = bound_state_->frontier;
    frontier_dirty_host_ = false;
    // Keep transport-only H2D/D2H byte counters in device_stats_ only; zero in bound_state_->stats
    // so SC19V3 hdr.accounting remains observer- and checkpoint-cadence-neutral.
    bound_state_->stats.host_to_device_bytes = 0ULL;
    bound_state_->stats.device_to_host_bytes = 0ULL;

    domain_ownership_.hot_pages = DomainOwner::HOST;
    domain_ownership_.frontier = DomainOwner::HOST;
    domain_ownership_.id_maps = DomainOwner::HOST;
    domain_ownership_.regions_mod = DomainOwner::HOST;
    domain_ownership_.deltas = DomainOwner::HOST;
    domain_ownership_.proposals = DomainOwner::HOST;
    domain_ownership_.hot_pages_ver++;
    domain_ownership_.frontier_ver++;
    domain_ownership_.id_maps_ver++;
    domain_ownership_.regions_mod_ver++;
    sync_ownership_to_state();
}

std::vector<WorkBatchHeader> MetalContinuumBackend::compact_and_schedule_batches(uint32_t max_batches) {
    if (!bound_state_) {
        throw std::runtime_error("MetalContinuumBackend::compact_and_schedule_batches: no state bound");
    }
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult pending = flush_and_wait(/*readback_proposals_and_deltas=*/true, /*readback_full_stats=*/true);
        bound_state_->stats.device_to_host_bytes += pending.device_to_host_bytes_delta;
    }

    const bool host_changed = frontier_dirty_host_ ||
        bound_state_->frontier.size() != synced_frontier_snapshot_.size() ||
        !std::equal(bound_state_->frontier.begin(), bound_state_->frontier.end(),
                    synced_frontier_snapshot_.begin(), work_item_equal);

    if (host_changed) {
        ContinuumArenaBindings b = ContinuumArenaBindings::from_state(*bound_state_);
        const uint64_t h2d = upload_sensory_and_control_delta(b, bound_state_->frontier, bound_state_->native_time);
        bound_state_->stats.host_to_device_bytes += h2d;
    } else {
        active_cfg_ = bound_state_->cfg;
        std::memcpy([impl_->cfg_buf contents], &active_cfg_, sizeof(ContinuumConfigV2));
        if (domain_ownership_.regions_mod != DomainOwner::DEVICE) {
            std::memcpy([impl_->regions_buf contents], bound_state_->regions, sizeof(RegionV2) * MAX_REGIONS_V2);
        }
        std::memcpy([impl_->segments_buf contents], bound_state_->segments, sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2);
        impl_->live_params.now_time_bits = double_to_bits(bound_state_->native_time);
    }

    const uint32_t input_work_count = impl_->live_params.in_work_count;
    MetalRuntimeStateHost rt_chk{};
    std::memcpy(&rt_chk, [impl_->rt_state_buf contents], sizeof(rt_chk));
    if (input_work_count == 0 && rt_chk.msg_write_idx == 0) {
        return {};
    }

    begin_command_batch();
    encode_compact_and_schedule(bound_state_->native_time, input_work_count, max_batches);
    const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
    bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;

    std::vector<WorkBatchHeader> raw(kMaxBatchSlots);
    std::memcpy(raw.data(), [impl_->batch_headers_buf contents], kMaxBatchSlots * sizeof(WorkBatchHeader));
    bound_state_->stats.device_to_host_bytes += kMaxBatchSlots * sizeof(WorkBatchHeader);

    std::vector<WorkBatchHeader> out;
    out.reserve(kMaxBatchSlots);
    for (const auto& h : raw) {
        if (h.op_type == OP_NONE || h.item_count == 0) continue;
        if (max_batches == 0 || out.size() < max_batches) {
            out.push_back(h);
        }
    }

    if (out.empty()) {
        drain_next_frontier_items(bound_state_->frontier);
        synced_frontier_snapshot_ = bound_state_->frontier;
        frontier_dirty_host_ = false;
    }
    return out;
}

void MetalContinuumBackend::execute_batch(const WorkBatchHeader& batch) {
    if (!bound_state_ || !initialized_) {
        throw std::runtime_error("MetalContinuumBackend::execute_batch: backend not bound/initialized");
    }
    if (batch.op_type == OP_NONE || batch.op_type >= OP_COUNT || batch.item_count == 0) return;

    const PlacementEntry& pe = placement_.op_placements[static_cast<uint32_t>(batch.op_type)];
    if (pe.placement == OpPlacement::HOST_ONLY_EXPLICIT) {
        throw std::runtime_error("MetalContinuumBackend::execute_batch: HOST_ONLY_EXPLICIT op cannot execute on device (zero silent CPU fallback)");
    }

    id<MTLComputePipelineState> pso = nil;
    switch (static_cast<OpTypeV2>(batch.op_type)) {
        case OP_GEOM_PREDICT_RESOLVE:  pso = impl_->pso_geom_predict;  break;
        case OP_HIST_ATTN_DEREF:       pso = impl_->pso_hist_attn;     break;
        case OP_FRONTIER_PROPAGATE:    pso = impl_->pso_frontier_prop; break;
        case OP_SEGMENT_MSG_DELIVER:   pso = impl_->pso_seg_deliver;   break;
        case OP_WEAK_FORK_EVAL:        pso = impl_->pso_weak_fork;     break;
        case OP_RETRO_CAUSAL_TRAVERSE: pso = impl_->pso_retro_causal;  break;
        case OP_PLASTICITY_GEOM_UPD:   pso = impl_->pso_plasticity;    break;
        case OP_QUIET_CONSOLIDATE:
            encode_quiet_consolidation_pass(batch.batch_native_time, /*indirect=*/false);
            return;
        default:
            throw std::runtime_error("MetalContinuumBackend::execute_batch: unsupported OpTypeV2 (zero silent fallback)");
    }

    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;
    const uint32_t simd_w = std::max<uint32_t>(static_cast<uint32_t>(pso.threadExecutionWidth), 1u);
    const uint32_t tg_threads = std::min<uint32_t>(256u, caps_.max_threads_per_threadgroup);
    const uint32_t aligned_tg = std::max(simd_w, (tg_threads / simd_w) * simd_w);
    const uint32_t simds_per_tg = std::max<uint32_t>(aligned_tg / simd_w, 1u);
    const uint32_t num_tg = (batch.item_count + simds_per_tg - 1u) / simds_per_tg;

    MetalDispatchParamsHost p = impl_->live_params;
    p.now_time_bits = double_to_bits(batch.batch_native_time);
    p.batch_header = batch;

    [enc setComputePipelineState:pso];
    [enc setBytes:&p length:sizeof(p) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(aligned_tg, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    impl_->encoded_batches_in_cmd += 1;
}

void MetalContinuumBackend::commit_deltas() {
    if (!bound_state_ || !initialized_) return;

    commit_deltas_resident();

    // Sync only frontier items so host loop sees updated frontier if inspecting
    drain_next_frontier_items(bound_state_->frontier);
    synced_frontier_snapshot_ = bound_state_->frontier;
    frontier_dirty_host_ = false;
}

void MetalContinuumBackend::commit_deltas_resident() {
    if (!initialized_) return;

    // Device-resident deterministic delta commit via k_metal_commit_deltas:
    // ZERO host readback or re-upload of node_pages / dim_group_pages!
    const double t_exec = bound_state_
                              ? bound_state_->native_time
                              : bits_to_double(impl_->live_params.now_time_bits);
    encode_commit_deltas_pass(t_exec);
    const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
    if (bound_state_) {
        bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
        bound_state_->delta_records.clear();
    }
    domain_ownership_.hot_pages = DomainOwner::DEVICE;
    domain_ownership_.deltas = DomainOwner::DEVICE;
    sync_ownership_to_state();
}

std::vector<MorphoProposal> MetalContinuumBackend::drain_proposals() {
    if (initialized_ && impl_->active_cmd_buf != nil) {
        const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/true, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
            drain_next_frontier_items(bound_state_->frontier);
            synced_frontier_snapshot_ = bound_state_->frontier;
            frontier_dirty_host_ = false;
        }
    }
    std::vector<MorphoProposal> out;
    drain_morpho_proposals(out);
    if (!out.empty() && initialized_ && impl_->rt_state_buf != nil) {
        MetalRuntimeStateHost rt{};
        std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
        rt.host_overflow_count = 0u;
        rt.morpho_write_idx = 0u;
        std::memcpy([impl_->rt_state_buf contents], &rt, sizeof(rt));
    }
    if (bound_state_) {
        bound_state_->morpho_proposals.clear();
    }
    return out;
}

uint32_t MetalContinuumBackend::commit_morpho_local_resident() {
    if (!initialized_) return 0u;
    const double t_exec = bound_state_
                              ? bound_state_->native_time
                              : bits_to_double(impl_->live_params.now_time_bits);
    encode_commit_morpho_local_pass(t_exec, /*indirect=*/false);
    const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
    if (bound_state_) {
        bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
    }
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    return std::min(rt.host_overflow_count, budget_.max_morpho_proposals);
}

uint32_t MetalContinuumBackend::execute_resident_quantum(
    uint32_t max_waves,
    bool auto_quiet,
    CompactSummaryV2* out_summary)
{
    if (!initialized_) {
        throw std::runtime_error("MetalContinuumBackend::execute_resident_quantum called before initialize()");
    }
    if (max_waves == 0u) return 0u;

    double t_exec = bound_state_
                        ? bound_state_->native_time
                        : bits_to_double(impl_->live_params.now_time_bits);

    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult pre = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += pre.device_to_host_bytes_delta;
        }
    }

    auto run_waves = [&](double t_cur, bool include_summary, bool force_quiet) -> uint32_t {
        MetalRuntimeStateHost rt_before{};
        std::memcpy(&rt_before, [impl_->rt_state_buf contents], sizeof(rt_before));
        const uint32_t ops_before = rt_before.stat_ops_executed;

        begin_command_batch();
        if (force_quiet) {
            encode_quiet_consolidation_pass(t_cur, /*indirect=*/false);
            encode_commit_morpho_local_pass(t_cur, /*indirect=*/false);
        } else {
            for (uint32_t wave = 0u; wave < max_waves; ++wave) {
                const uint32_t in_cnt = (wave == 0u) ? impl_->live_params.in_work_count : INVALID_U32;
                encode_compact_and_schedule(t_cur, in_cnt, 16u, auto_quiet);
                encode_native_step_sequence(t_cur, /*include_retro_pass=*/true, /*include_plasticity_pass=*/true);
                encode_commit_deltas_pass(t_cur);
                encode_quiet_consolidation_pass(t_cur, /*indirect=*/true);
                encode_commit_morpho_local_pass(t_cur, /*indirect=*/true);
            }
        }
        if (include_summary) {
            encode_build_compact_summary_pass(t_cur);
        }

        const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
        }
        MetalRuntimeStateHost rt_after{};
        std::memcpy(&rt_after, [impl_->rt_state_buf contents], sizeof(rt_after));
        const uint32_t ops_after = rt_after.stat_ops_executed;
        return (ops_after >= ops_before) ? (ops_after - ops_before) : ops_after;
    };

    uint32_t executed = run_waves(t_exec, /*include_summary=*/(out_summary != nullptr), /*force_quiet=*/false);
    if (executed == 0u) {
        double nxt = 0.0;
        if (query_next_ready_time(nxt) && nxt > t_exec) {
            t_exec = nxt;
            if (bound_state_) bound_state_->native_time = t_exec;
            executed = run_waves(t_exec, /*include_summary=*/(out_summary != nullptr), /*force_quiet=*/false);
        } else if (auto_quiet) {
            t_exec += 1.0;
            if (bound_state_) bound_state_->native_time = t_exec;
            executed = run_waves(t_exec, /*include_summary=*/(out_summary != nullptr), /*force_quiet=*/true);
        }
    }

    if (out_summary != nullptr) {
        std::memcpy(out_summary, [impl_->compact_summary_buf contents], sizeof(CompactSummaryV2));
        device_stats_.device_to_host_bytes += sizeof(CompactSummaryV2);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += sizeof(CompactSummaryV2);
        }
    }

    domain_ownership_.hot_pages = DomainOwner::DEVICE;
    domain_ownership_.frontier = DomainOwner::DEVICE;
    domain_ownership_.id_maps = DomainOwner::DEVICE;
    domain_ownership_.regions_mod = DomainOwner::DEVICE;
    domain_ownership_.deltas = DomainOwner::DEVICE;
    domain_ownership_.proposals = DomainOwner::DEVICE;
    sync_ownership_to_state();
    return executed;
}

bool MetalContinuumBackend::query_compact_summary(CompactSummaryV2& out_summary) const {
    if (!initialized_ || !impl_ || impl_->compact_summary_buf == nil) return false;
    const double t_exec = bound_state_
                              ? bound_state_->native_time
                              : bits_to_double(impl_->live_params.now_time_bits);
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult pre = flush_and_wait_const(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += pre.device_to_host_bytes_delta;
        }
    }
    const_cast<MetalContinuumBackend*>(this)->encode_build_compact_summary_pass(t_exec);
    const MetalStepResult res = flush_and_wait_const(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/false);
    std::memcpy(&out_summary, [impl_->compact_summary_buf contents], sizeof(CompactSummaryV2));
    device_stats_.device_to_host_bytes += sizeof(CompactSummaryV2);
    if (bound_state_) {
        bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta + sizeof(CompactSummaryV2);
    }
    return true;
}

void MetalContinuumBackend::apply_control_delta(const ControlDeltaPacket& delta) {
    if (!initialized_ || !impl_ || impl_->control_delta_buf == nil) return;
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult pre = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += pre.device_to_host_bytes_delta;
        }
    }
    if (delta.native_time_override >= 0.0) {
        const double cur_t = bits_to_double(impl_->live_params.now_time_bits);
        if (delta.native_time_override > cur_t) {
            impl_->live_params.now_time_bits = double_to_bits(delta.native_time_override);
        }
    }
    std::memcpy([impl_->control_delta_buf contents], &delta, sizeof(ControlDeltaPacket));
    device_stats_.host_to_device_bytes += sizeof(ControlDeltaPacket);
    if (bound_state_) {
        bound_state_->stats.host_to_device_bytes += sizeof(ControlDeltaPacket);
        active_cfg_ = bound_state_->cfg;
    }

    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;
    [enc setComputePipelineState:impl_->pso_apply_control_delta];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    impl_->encoded_batches_in_cmd += 1;

    const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/false);
    if (bound_state_) {
        bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
        bound_state_->law_version = std::max(bound_state_->law_version, impl_->live_params.law_version);
    }
}

#else // !(defined(__APPLE__) && defined(SC_ENABLE_METAL))

// Compile-safe explicit failure stub when built without SC_ENABLE_METAL
// (ZERO silent CPU fallback!).
struct MetalContinuumBackend::Impl {};

MetalContinuumBackend::MetalContinuumBackend(MetalBackendConfig cfg)
    : impl_(std::make_unique<Impl>()),
      cfg_(std::move(cfg)),
      placement_(BackendPlacementTable::for_backend(BackendKind::METAL_GPU)) {}

MetalContinuumBackend::~MetalContinuumBackend() = default;
MetalContinuumBackend::MetalContinuumBackend(MetalContinuumBackend&&) noexcept = default;
MetalContinuumBackend& MetalContinuumBackend::operator=(MetalContinuumBackend&&) noexcept = default;

bool MetalContinuumBackend::is_available() const noexcept { return false; }

void MetalContinuumBackend::bind_state(ContinuumV2State*) {
    throw std::runtime_error("MetalContinuumBackend unavailable: compiled without SC_ENABLE_METAL (no silent CPU fallback)");
}
void MetalContinuumBackend::sync_host_to_device() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
void MetalContinuumBackend::sync_device_to_host() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
std::vector<WorkBatchHeader> MetalContinuumBackend::compact_and_schedule_batches(uint32_t) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
void MetalContinuumBackend::execute_batch(const WorkBatchHeader&) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
void MetalContinuumBackend::commit_deltas() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
void MetalContinuumBackend::commit_deltas_resident() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
std::vector<MorphoProposal> MetalContinuumBackend::drain_proposals() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
uint32_t MetalContinuumBackend::execute_resident_quantum(uint32_t, bool, CompactSummaryV2*) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
bool MetalContinuumBackend::query_compact_summary(CompactSummaryV2&) const {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
void MetalContinuumBackend::apply_control_delta(const ControlDeltaPacket&) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
uint32_t MetalContinuumBackend::commit_morpho_local_resident() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::initialize(const ResourceBudget&, const ContinuumConfigV2&) {
    throw std::runtime_error("MetalContinuumBackend unavailable: compiled without SC_ENABLE_METAL on Apple Silicon (no silent CPU fallback)");
}

void MetalContinuumBackend::shutdown() { initialized_ = false; }

uint64_t MetalContinuumBackend::upload_full_state(const ContinuumArenaBindings&) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

uint64_t MetalContinuumBackend::upload_sensory_and_control_delta(
    const ContinuumArenaBindings&, const std::vector<WorkItem>&, double) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::begin_command_batch() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::encode_compact_and_schedule(double, uint32_t, uint32_t, bool) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::encode_native_step_sequence(double, bool, bool) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::encode_commit_deltas_pass(double) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::encode_commit_morpho_local_pass(double, bool) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::encode_quiet_consolidation_pass(double, bool) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::encode_build_compact_summary_pass(double) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

uint32_t MetalContinuumBackend::execute_resident_chain(uint32_t, uint32_t) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

MetalStepResult MetalContinuumBackend::execute_resident_chain(uint32_t, uint32_t, double, bool, bool) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

bool MetalContinuumBackend::query_next_ready_time(double&) const {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

IngressResult MetalContinuumBackend::ingest_event_to_device(
    const SensoryIngressPacket&, const WorkItem*, uint32_t) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

bool MetalContinuumBackend::query_prediction_readout(uint64_t, BimodalReadout&) const {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

uint64_t MetalContinuumBackend::ingest_event_to_device(
    const MetalSensoryEventPacket&, const WorkItem*, uint32_t) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

MetalStepResult MetalContinuumBackend::flush_and_wait(bool, bool) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

MetalStepResult MetalContinuumBackend::flush_and_wait_const(bool, bool) const {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

uint64_t MetalContinuumBackend::download_hot_pages(ContinuumArenaBindings&) { return 0; }
void MetalContinuumBackend::drain_morpho_proposals(std::vector<MorphoProposal>& out) { out.clear(); }
void MetalContinuumBackend::drain_node_deltas(std::vector<NodeDeltaRecord>& out) { out.clear(); }
void MetalContinuumBackend::drain_next_frontier_items(std::vector<WorkItem>& out) { out.clear(); }

#endif // defined(__APPLE__) && defined(SC_ENABLE_METAL)

} // namespace so19::continuum::v2
