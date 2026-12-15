#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore v2: Apple Metal Backend Interface (M5 Pro)
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
// Implements `IContinuumBackend` (`backend_interface.hpp`) targeting Apple
// Silicon unified-memory GPUs via Metal Shading Language (MSL), compiled from
// source at runtime via `newLibraryWithSource:` (zero `xcrun metal` CLI dep).
//
// Key Architectural Guarantees:
//   1. Explicit `BackendPlacementTable` with ZERO silent CPU fallbacks:
//      uses `BackendPlacementTable::for_backend(BackendKind::METAL_GPU)` and
//      fails loudly if Metal is unavailable, disabled at compile time, or
//      handed a `HOST_ONLY_EXPLICIT` op.
//   2. Apple Silicon Unified Memory Discipline:
//        - `MTLResourceStorageModeShared` for bounded ingress/egress rings
//          (`WorkItem`, `WorkBatchHeader`, `MorphoProposal`, `NodeDeltaRecord`,
//           `ContinuumConfigV2`, `RegionV2`, `PhysicalSegmentV2`, runtime stats).
//        - `MTLResourceStorageModePrivate` (default, or `Shared` when
//          `MetalStoragePolicy::UNIFIED_SHARED_ZERO_COPY` is selected) for
//          hot SoA page pools (`NodePage`, `ActivationPage`, `TrajectoryPage`,
//          `EdgePage`, `DimGroupPage`, `IdMapEntry`) with explicit blit staging
//          and `host_to_device_bytes` / `device_to_host_bytes` accounting.
//   3. Multi-Step Single-Command-Buffer Encoding:
//        - Dependent compute passes in a tick/epoch encode into ONE
//          `MTLCommandBuffer` separated by `memoryBarrierWithScope:MTLBarrierScopeBuffers`
//          and `dispatchThreadgroupsWithIndirectBuffer:` to avoid per-activation
//          host synchronization.
//        - `waitUntilCompleted` is issued ONLY at sensory ingress, checkpoint,
//          and morphogenesis-commit boundaries.
// ============================================================================

#include "backend_interface.hpp"
#include "../continuum_arena.hpp"
#include "../continuum_math_common.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace so19::continuum::v2 {

// Non-owning arena bindings for standalone / custom upload/download boundaries
struct ContinuumArenaBindings {
    std::vector<NodePage>*         node_pages = nullptr;
    std::vector<ActivationPage>*   act_pages = nullptr;
    std::vector<TrajectoryPage>*   traj_pages = nullptr;
    std::vector<EdgePage>*         edge_pages = nullptr;
    std::vector<DimGroupPage>*     dim_group_pages = nullptr;
    std::vector<ColdSummaryPage>*  cold_pages = nullptr;
    IdMapTable*                    node_id_map = nullptr;
    IdMapTable*                    act_id_map = nullptr;
    IdMapTable*                    traj_id_map = nullptr;
    IdMapTable*                    edge_id_map = nullptr;
    RegionV2*                      regions = nullptr;       // MAX_REGIONS_V2 elements
    PhysicalSegmentV2*             segments = nullptr;      // MAX_SEGMENTS_V2 elements
    std::vector<SegmentMessageV2>* seg_messages = nullptr;
    std::vector<PendingPrediction>* pending_preds = nullptr;
    SlowManifoldV2*                slow_manifold = nullptr;
    ContinuumConfigV2*             config = nullptr;
    AccountingStats*               stats = nullptr;

    static ContinuumArenaBindings from_state(ContinuumV2State& st) {
        ContinuumArenaBindings b{};
        b.node_pages = &st.node_pages;
        b.act_pages = &st.act_pages;
        b.traj_pages = &st.traj_pages;
        b.edge_pages = &st.edge_pages;
        b.dim_group_pages = &st.dim_group_pages;
        b.cold_pages = &st.cold_pages;
        b.node_id_map = &st.node_id_map;
        b.act_id_map = &st.act_id_map;
        b.traj_id_map = &st.traj_id_map;
        b.edge_id_map = &st.edge_id_map;
        b.regions = st.regions;
        b.segments = st.segments;
        b.seg_messages = &st.seg_messages;
        b.pending_preds = &st.pending_preds;
        b.slow_manifold = &st.slow_manifold;
        b.config = &st.cfg;
        b.stats = &st.stats;
        return b;
    }
};

// ============================================================================
// Metal-Specific Configuration, Residency Policy & Diagnostics
// ============================================================================
enum class MetalStoragePolicy : uint8_t {
    // Hot SoA page pools reside in MTLResourceStorageModePrivate with explicit
    // blit staging from Shared buffers (avoids CPU cache-snoop overhead on SLC).
    PRIVATE_HOT_WITH_SHARED_RING = 0,
    // Hot SoA page pools reside in MTLResourceStorageModeShared for zero-copy
    // Apple Silicon unified-memory diagnostic comparison (barrier-managed).
    UNIFIED_SHARED_ZERO_COPY     = 1
};

struct MetalBackendConfig {
    std::string        metal_source_path;          // Optional explicit path to backend_metal.metal
    std::string        metal_source_override;      // Optional embedded MSL source string
    MetalStoragePolicy storage_policy = MetalStoragePolicy::PRIVATE_HOT_WITH_SHARED_RING;
    uint32_t           max_dim_groups = 4;         // DimGroup buckets in WorkBatchHeader matrix
    uint32_t           max_device_fork_pool = 64;  // Pre-reserved device-side weak-fork scratch slots
    bool               enable_fast_math = false;   // Default false for EquivalenceContract parity; fastMathEnabled=true diagnostic only
    bool               validate_abi_on_init = true;
};

struct MetalDeviceCaps {
    std::string device_name;
    uint64_t    recommended_max_working_set_bytes = 0;
    uint64_t    max_buffer_length_bytes = 0;
    uint32_t    max_threads_per_threadgroup = 0;
    uint32_t    min_simd_width = 0;                // Queried from pipelineState.threadExecutionWidth
    uint32_t    max_simd_width = 0;
    bool        has_unified_memory = true;
    bool        supports_metal_3 = false;
    bool        supports_atomic_float = false;
};

struct MetalStepResult {
    uint32_t batches_executed = 0;
    uint32_t items_executed = 0;
    uint32_t morpho_proposals_ready = 0;
    uint32_t node_deltas_ready = 0;
    uint32_t next_frontier_count = 0;
    uint64_t host_to_device_bytes_delta = 0;
    uint64_t device_to_host_bytes_delta = 0;
    double   gpu_kernel_time_ms = 0.0;
};

// Bounded POD sensory ingress packet staged to device without overwriting device-owned pages
struct MetalSensoryEventPacket {
    double   event_time = 0.0;
    uint64_t event_correlation_id = 0;
    uint64_t target_traj_id = 0;
    uint64_t act_logical_id = 0;       // Optional pre-assigned ID (0 = allocate odd device ID)
    uint64_t target_node_id = 0;       // Resolved node logical ID (0 = unresolved)
    uint32_t segment_id = 0;
    uint32_t region_id = 0;
    uint8_t  has_input = 0;
    uint8_t  has_consequence = 0;
    uint8_t  has_ctx = 0;
    uint8_t  register_pending_pred = 1;
    float    consequence_mag = 0.0f;
    float    accept_window = 2.0f;
    float    x_obs[D_OBS_V2]{};
    float    c_obs[D_CTX_V2]{};
    float    y_obs[D_OUT_V2]{};
    float    z_geom[DIM_TILE]{};
};

// ============================================================================
// MetalContinuumBackend — Unified-Memory MSL Compute Engine
// ============================================================================
// Pure C++20 public surface; Objective-C++ / Metal objects live behind `Impl`
// so non-Apple hosts and pure C++20 translation units never import Metal.h.
// ============================================================================
class MetalContinuumBackend final : public IContinuumBackend {
public:
    explicit MetalContinuumBackend(MetalBackendConfig cfg = {});
    ~MetalContinuumBackend() override;

    MetalContinuumBackend(const MetalContinuumBackend&) = delete;
    MetalContinuumBackend& operator=(const MetalContinuumBackend&) = delete;
    MetalContinuumBackend(MetalContinuumBackend&&) noexcept;
    MetalContinuumBackend& operator=(MetalContinuumBackend&&) noexcept;

    // ------------------------------------------------------------------------
    // IContinuumBackend interface (backend_interface.hpp)
    // ------------------------------------------------------------------------
    BackendKind kind() const override { return BackendKind::METAL_GPU; }
    const BackendPlacementTable& placement_table() const override { return placement_; }
    const EquivalenceContract& equivalence_contract() const override { return equiv_; }

    void bind_state(ContinuumV2State* state) override;
    void sync_host_to_device() override;
    void sync_device_to_host() override;
    std::vector<WorkBatchHeader> compact_and_schedule_batches(uint32_t max_batches = 0) override;
    void execute_batch(const WorkBatchHeader& batch) override;
    uint32_t execute_resident_chain(uint32_t max_waves, uint32_t max_batches_per_wave) override;
    bool query_next_ready_time(double& out_next_time) const override;
    IngressResult ingest_event_to_device(const SensoryIngressPacket& pkt, const WorkItem* new_items, uint32_t new_count) override;
    bool query_prediction_readout(uint64_t event_correlation_id, BimodalReadout& out_readout) const override;
    void commit_deltas() override;
    void commit_deltas_resident() override;
    std::vector<MorphoProposal> drain_proposals() override;
    uint32_t execute_resident_quantum(uint32_t max_waves, bool auto_quiet, CompactSummaryV2* out_summary = nullptr) override;
    bool query_compact_summary(CompactSummaryV2& out_summary) const override;
    void apply_control_delta(const ControlDeltaPacket& delta) override;
    uint32_t commit_morpho_local_resident() override;

    // ------------------------------------------------------------------------
    // Metal-specific lifecycle, multi-step single-command-buffer & boundary API
    // ------------------------------------------------------------------------
    bool is_available() const noexcept;
    void initialize(const ResourceBudget& budget, const ContinuumConfigV2& cfg);
    void shutdown();

    const MetalDeviceCaps& device_caps() const noexcept { return caps_; }
    const ResourceBudget& allocated_budget() const noexcept { return budget_; }
    const AccountingStats& device_stats_snapshot() const noexcept { return device_stats_; }

    // Explicit Boundary Transfers (ONLY invoked at sensory, checkpoint, and
    // morpho-commit boundaries — NEVER per-activation inside a tick!)
    uint64_t upload_full_state(const ContinuumArenaBindings& host_arena);
    uint64_t upload_sensory_and_control_delta(
        const ContinuumArenaBindings& host_arena,
        const std::vector<WorkItem>& ingress_work,
        double native_time);

    // Multi-Step Single-Command-Buffer Execution:
    // Encodes compact+schedule -> geom_predict_resolve -> hist_attn_deref ->
    // frontier_propagate_and_fork -> weak_fork_eval -> retro_causal_traverse ->
    // plasticity_geom_and_propose -> commit_deltas
    // into ONE MTLCommandBuffer using memoryBarrierWithScope:MTLBarrierScopeBuffers
    // between dependent passes, WITHOUT waiting on host until flush_and_wait()!
    void begin_command_batch();
    void encode_compact_and_schedule(double native_time, uint32_t ingress_work_count, uint32_t max_batches_per_wave = 0, bool auto_quiet_enable = false);
    void encode_native_step_sequence(double native_time, bool include_retro_pass, bool include_plasticity_pass);
    void encode_commit_deltas_pass(double native_time);
    void encode_commit_morpho_local_pass(double native_time, bool indirect = true);
    void encode_quiet_consolidation_pass(double native_time, bool indirect = true);
    void encode_build_compact_summary_pass(double native_time);

    // Coherent Multi-Wave Device-Resident Chain (ZERO per-wave full-state H2D upload!)
    MetalStepResult execute_resident_chain(
        uint32_t max_waves,
        uint32_t max_batches_per_wave,
        double native_time,
        bool include_retro_pass = true,
        bool include_plasticity_pass = true);

    // Bounded transactional sensory ingress (ZERO overwrite of device-owned pages!)
    uint64_t ingest_event_to_device(
        const MetalSensoryEventPacket& pkt,
        const WorkItem* new_items,
        uint32_t new_count);
    uint64_t ingest_event_to_device(
        const MetalSensoryEventPacket& pkt,
        const std::vector<WorkItem>& new_items) {
        return ingest_event_to_device(pkt, new_items.data(), static_cast<uint32_t>(new_items.size()));
    }

    const DomainOwnership& domain_ownership() const noexcept { return domain_ownership_; }
    uint64_t next_device_logical_id() const noexcept { return next_device_logical_id_; }

    // Explicit `waitUntilCompleted` ONLY at sensory / checkpoint / morpho-commit boundaries!
    MetalStepResult flush_and_wait(bool readback_proposals_and_deltas, bool readback_full_stats);

    // Readback buffers (valid after flush_and_wait at morpho-commit / checkpoint boundary)
    uint64_t download_hot_pages(ContinuumArenaBindings& host_arena);
    void drain_morpho_proposals(std::vector<MorphoProposal>& out_proposals);
    void drain_node_deltas(std::vector<NodeDeltaRecord>& out_deltas);
    void drain_next_frontier_items(std::vector<WorkItem>& out_items);

private:
    MetalStepResult flush_and_wait_const(bool readback_proposals_and_deltas, bool readback_full_stats) const;
    void sync_ownership_to_state() noexcept {
        if (bound_state_) bound_state_->ownership = domain_ownership_;
    }

    struct Impl;
    std::unique_ptr<Impl> impl_;
    ContinuumV2State*     bound_state_ = nullptr;
    MetalBackendConfig    cfg_{};
    ResourceBudget        budget_{};
    ContinuumConfigV2     active_cfg_{};
    MetalDeviceCaps       caps_{};
    mutable AccountingStats device_stats_{};
    BackendPlacementTable placement_{};
    EquivalenceContract   equiv_{};
    bool                  initialized_ = false;
    bool                  frontier_dirty_host_ = true;
    mutable uint64_t      next_device_logical_id_ = 1ULL; // Disjoint odd IDs: 1, 3, 5, ...
    DomainOwnership       domain_ownership_{};
    std::vector<WorkItem> synced_frontier_snapshot_;
    mutable std::vector<SegmentMessageV2> seg_msg_scratch_;
};

} // namespace so19::continuum::v2
