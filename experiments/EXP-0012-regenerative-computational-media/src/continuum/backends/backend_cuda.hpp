#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore v2: NVIDIA CUDA Backend Contract &
// Persistent Discrete VRAM Residency Manager (x299 RTX 3080 Ti / 3060, sm_86)
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
// Architectural guarantees:
//   1. Persistent Discrete VRAM Residency: Paged SoA pools (NodePage,
//      ActivationPage, TrajectoryPage, EdgePage, DimGroupPage, ColdSummaryPage)
//      and O(1) IdMapEntry tables remain resident in GPU VRAM across native
//      steps. ZERO per-step full-state PCIe transfers.
//   2. Explicit Dirty-Page Tracking: Bidirectional dirty bitvectors track
//      host->device (morpho commits, sensory ingress) and device->host
//      (observation readback, diagnostic snapshots) page dirtiness so only
//      mutated pages cross PCIe asynchronously.
//   3. Pinned Host Staging Buffers: Bounded cudaMallocHost staging pools for
//      sensory ingress WorkItems, MorphoProposals, NodeDeltaRecords, and
//      atomic counters.
//   4. Explicit Async Streams & Fences: Separate compute, H2D, and D2H
//      cudaStream_t queues ordered by cudaEvent_t barriers.
//   5. Explicit BackendPlacementTable with ZERO Silent CPU Fallbacks: Implements
//      IContinuumBackend from backend_interface.hpp when compiled with
//      SC_ENABLE_CUDA, and a clean compile-time stub otherwise; unimplemented
//      or disabled calls fail loudly rather than falling back to CPU.
// ============================================================================

#include "../continuum_arena.hpp"
#include "../continuum_canonical_ops.hpp"
#include "../continuum_math_common.hpp"
#include "backend_interface.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(SC_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

namespace so19::continuum::v2 {

// ============================================================================
// 1. EXPLICIT STATUS CODES (ZERO SILENT FALLBACKS)
// ============================================================================
enum class CudaBackendStatus : uint32_t {
    OK = 0,
    CUDA_DISABLED_AT_COMPILE = 1,
    NO_CUDA_DEVICE = 2,
    NOT_INITIALIZED = 3,
    INVALID_ARGUMENT = 4,
    DEVICE_OOM = 5,
    CAPACITY_EXCEEDED = 6,
    CUDA_RUNTIME_ERROR = 7,
    PLACEMENT_VIOLATION = 8
};

inline const char* cuda_status_str(CudaBackendStatus s) noexcept {
    switch (s) {
        case CudaBackendStatus::OK: return "OK";
        case CudaBackendStatus::CUDA_DISABLED_AT_COMPILE: return "CUDA_DISABLED_AT_COMPILE";
        case CudaBackendStatus::NO_CUDA_DEVICE: return "NO_CUDA_DEVICE";
        case CudaBackendStatus::NOT_INITIALIZED: return "NOT_INITIALIZED";
        case CudaBackendStatus::INVALID_ARGUMENT: return "INVALID_ARGUMENT";
        case CudaBackendStatus::DEVICE_OOM: return "DEVICE_OOM";
        case CudaBackendStatus::CAPACITY_EXCEEDED: return "CAPACITY_EXCEEDED";
        case CudaBackendStatus::CUDA_RUNTIME_ERROR: return "CUDA_RUNTIME_ERROR";
        case CudaBackendStatus::PLACEMENT_VIOLATION: return "PLACEMENT_VIOLATION";
        default: return "UNKNOWN";
    }
}

// ============================================================================
// 1b. COMPACT SENSORY EVENT INGRESS PACKET (Zero Full-State H2D Overwrite)
// ============================================================================
struct CudaSensoryPacket {
    double   event_time = 0.0;
    uint64_t event_correlation_id = 0;
    uint64_t target_traj_id = 0;
    uint64_t bound_pred_act_id = 0;
    uint64_t created_act_id = 0;
    uint64_t resolved_node_id = 0;
    uint32_t segment_id = 0;
    uint32_t region_id = 0;
    uint32_t organ_id = 0;
    uint8_t  has_input = 0;
    uint8_t  has_consequence = 0;
    uint8_t  bind_self_conseq = 0;
    uint8_t  has_ctx = 0;
    float    consequence_mag = 0.0f;
    float    salience_mod = 0.0f;
    float    z_geom[DIM_TILE]{};
    float    x_obs[D_OBS_V2]{};
    float    c_obs[D_CTX_V2]{};
    float    y_obs[D_OUT_V2]{};
};

// Compact POD parameters uploaded via pinned H2D at the head of a cached CUDA Graph
struct CudaQuantumParams {
    double   init_native_time = 0.0;
    uint32_t init_frontier_in_count = 0;
    uint32_t init_wave_stamp = 1;
    uint32_t init_frontier_parity = 0;
    uint32_t allow_time_advance = 1;
};

// Compact POD readback downloaded via pinned D2H at the tail of a cached chain / lite quantum CUDA Graph
struct CudaChainReadback {
    double         native_time = 0.0;
    uint64_t       ops_before = 0;
    uint64_t       ops_after = 0;
    uint32_t       frontier_size = 0;
    uint32_t       _pad = 0;
    BimodalReadout last_readout{};
};

// ============================================================================
// 2. FLAT POD DEVICE ARENA VIEW (Passed by value to CUDA kernels)
// ============================================================================
// Pure POD, trivially copyable, zero host containers, zero virtual dispatch.
struct CudaDeviceArenaView {
    // Contiguous SoA page pools in discrete VRAM
    NodePage*          node_pages = nullptr;
    ActivationPage*    act_pages = nullptr;
    TrajectoryPage*    traj_pages = nullptr;
    EdgePage*          edge_pages = nullptr;
    DimGroupPage*      dim_group_pages = nullptr;
    ColdSummaryPage*   cold_pages = nullptr;
    SlowManifoldV2*    d_slow_manifold = nullptr;
    PendingPrediction* d_pending_preds = nullptr;
    CudaSensoryPacket* d_sensory_packet = nullptr;
    BimodalReadout*    d_last_readout = nullptr;
    BimodalReadout*    d_readouts = nullptr;           // [READOUT_TABLE_CAP] transaction-scoped readouts
    IngressResult*     d_ingress_result = nullptr;     // Bounded ingress/grounding return struct
    uint32_t*          d_ingress_frontier_count = nullptr; // Updated frontier_in count after ingress kernel

    uint32_t           node_page_count = 0;
    uint32_t           node_page_cap = 0;
    uint32_t           act_page_count = 0;
    uint32_t           act_page_cap = 0;
    uint32_t           traj_page_count = 0;
    uint32_t           traj_page_cap = 0;
    uint32_t           edge_page_count = 0;
    uint32_t           edge_page_cap = 0;
    uint32_t           dim_group_page_count = 0;
    uint32_t           dim_group_page_cap = 0;
    uint32_t           cold_page_count = 0;
    uint32_t           cold_page_cap = 0;
    uint32_t           pending_pred_cap = 0;
    uint32_t           current_pending_pred_count = 0;

    // Device-readable O(1) open-addressing hash tables (power-of-2 mask)
    IdMapEntry*        node_id_map = nullptr;
    uint32_t           node_id_mask = 0;
    IdMapEntry*        act_id_map = nullptr;
    uint32_t           act_id_mask = 0;
    IdMapEntry*        traj_id_map = nullptr;
    uint32_t           traj_id_mask = 0;
    IdMapEntry*        edge_id_map = nullptr;
    uint32_t           edge_id_mask = 0;

    // Overlapping fluid regions & physical cache-locality segments
    RegionV2*          regions = nullptr;
    uint32_t           region_count = 0;
    PhysicalSegmentV2* segments = nullptr;
    uint32_t           segment_count = 0;
    // Flat CSR mirror of ContinuumV2State::seg_extra_node_pages (>8 node pages per segment)
    uint32_t*          d_seg_extra_pages = nullptr;
    uint32_t*          d_seg_extra_offsets = nullptr; // [MAX_SEGMENTS_V2 + 1] CSR offsets
    uint32_t           seg_extra_pages_cap = 0;
    uint32_t           seg_extra_total_count = 0;

    // Native RunnableFrontier double-buffered queues & homogeneous batches
    WorkItem*          frontier_in = nullptr;
    WorkItem*          frontier_out = nullptr;       // Next frontier buffer
    WorkItem*          frontier_compacted = nullptr; // Compacted homogeneous batches
    uint32_t           frontier_cap = 0;
    WorkBatchHeader*   batch_headers = nullptr;
    uint32_t           batch_header_cap = 0;
    SegmentMessageV2*  seg_messages = nullptr;
    uint32_t           seg_message_cap = 0;

    // Hybrid device->host morphogenesis proposals & concurrent plasticity deltas
    MorphoProposal*    proposals = nullptr;
    uint32_t           proposal_cap = 0;
    NodeDeltaRecord*   delta_records = nullptr;
    uint32_t           delta_cap = 0;

    // Device-resident per-node accumulators (deterministic_reduction == 0)
    float*             d_node_embed_accum = nullptr;   // [max_nodes * DIM_TILE]
    float*             d_node_yproto_accum = nullptr;  // [max_nodes * D_OUT_V2]
    float*             d_node_fatigue_accum = nullptr; // [max_nodes]
    float*             d_node_meta_accum = nullptr;    // [max_nodes]
    float*             d_node_err_accum = nullptr;     // [max_nodes]
    uint32_t*          d_node_accum_hits = nullptr;    // [max_nodes]

    // Required atomic device counters
    uint32_t*          d_proposal_count = nullptr;
    uint32_t*          d_next_frontier_count = nullptr;
    uint32_t*          d_delta_count = nullptr;

    // Auxiliary device atomic cursors, locks & disjoint odd ID allocator
    uint32_t*          d_batch_count = nullptr;
    uint32_t*          d_compacted_count = nullptr;
    uint32_t*          d_seg_msg_count = nullptr;
    uint32_t*          d_pending_pred_count = nullptr;
    uint32_t*          d_act_page_count = nullptr;
    uint32_t*          d_traj_page_count = nullptr;
    uint32_t*          d_node_page_count = nullptr;
    uint32_t*          d_edge_page_count = nullptr;
    uint32_t*          d_dim_group_page_count = nullptr;
    uint32_t*          d_cold_page_count = nullptr;
    uint32_t*          d_geom_version = nullptr;
    uint32_t*          d_law_version = nullptr;
    uint32_t*          d_page_alloc_lock = nullptr;
    uint32_t*          d_host_overflow_count = nullptr;
    uint32_t*          d_frontier_parity = nullptr;
    uint32_t*          d_frontier_in_count = nullptr;
    uint32_t*          d_compact_wave_stamp = nullptr;
    uint32_t*          d_quiet_cursor = nullptr;
    double*            d_native_time = nullptr;
    uint64_t*          d_quantum_ops_before = nullptr;
    WorkBatchHeader*   d_op_headers = nullptr;             // [OP_COUNT] per-op headers for resident quantum
    CompactSummaryV2*  d_compact_summary = nullptr;        // 1856 B compact device telemetry
    ControlDeltaPacket* d_control_delta = nullptr;         // 448 B live control delta packet
    CudaQuantumParams* d_quantum_params = nullptr;         // Live per-launch quantum/chain params for CUDA Graph
    CudaChainReadback* d_chain_readback = nullptr;         // Compact chain D2H readback for CUDA Graph
    uint32_t*          d_act_alloc_cursor = nullptr;
    uint32_t*          d_traj_alloc_cursor = nullptr;
    uint64_t*          d_next_device_logical_id = nullptr; // Odd IDs 1, 3, 5... (disjoint from host even IDs)
    double*            d_min_next_ready_time = nullptr;
    uint32_t*          d_region_locks = nullptr;           // [MAX_REGIONS_V2] per-region CAS spinlock
    uint8_t*           d_compact_item_state = nullptr;     // [frontier_cap] compact classification scratch
    uint64_t*          d_traj_seen_keys = nullptr;         // [traj_seen_cap] per-wave trajectory guard keys
    uint32_t*          d_traj_seen_stamps = nullptr;       // [traj_seen_cap] per-wave stamp
    uint32_t*          d_traj_seen_winners = nullptr;      // [traj_seen_cap] winning WorkItem index
    uint32_t           traj_seen_mask = 0;
    uint32_t           compact_wave_stamp = 1;

    // Live device telemetry & config snapshot
    AccountingStats*   d_stats = nullptr;
    ContinuumConfigV2  cfg{};
    double             current_native_time = 0.0;
    uint32_t           current_frontier_in_count = 0;
    uint32_t           rare_protected_quota_per_batch = 16;
    uint32_t           max_horizon_cap = 12;
    uint32_t           max_weak_forks_per_traj = 3;
    uint32_t           current_geom_version = 1;
    uint32_t           current_law_version = 1;
};

// ============================================================================
// 3. EXPLICIT DIRTY-PAGE TRACKER & PINNED HOST STAGING BUFFERS
// ============================================================================
struct DirtyPageTracker {
    std::vector<uint8_t> node_h2d;
    std::vector<uint8_t> node_d2h;
    std::vector<uint8_t> act_h2d;
    std::vector<uint8_t> act_d2h;
    std::vector<uint8_t> traj_h2d;
    std::vector<uint8_t> traj_d2h;
    std::vector<uint8_t> edge_h2d;
    std::vector<uint8_t> edge_d2h;
    std::vector<uint8_t> dim_h2d;
    std::vector<uint8_t> dim_d2h;
    std::vector<uint8_t> cold_h2d;
    std::vector<uint8_t> cold_d2h;
    bool id_maps_h2d = false;
    bool regions_h2d = false;
    bool segments_h2d = false;
    bool slow_manifold_h2d = false;
    bool pending_preds_h2d = false;
    bool seg_messages_h2d = false;
    bool readouts_h2d = false;

    void resize(uint32_t n_pages, uint32_t a_pages, uint32_t t_pages,
                uint32_t e_pages, uint32_t d_pages, uint32_t c_pages = 0u) {
        node_h2d.resize(n_pages, 0);
        node_d2h.resize(n_pages, 0);
        act_h2d.resize(a_pages, 0);
        act_d2h.resize(a_pages, 0);
        traj_h2d.resize(t_pages, 0);
        traj_d2h.resize(t_pages, 0);
        edge_h2d.resize(e_pages, 0);
        edge_d2h.resize(e_pages, 0);
        dim_h2d.resize(d_pages, 0);
        dim_d2h.resize(d_pages, 0);
        if (c_pages > 0u) {
            cold_h2d.resize(c_pages, 0);
            cold_d2h.resize(c_pages, 0);
        }
    }

    void mark_all_h2d() {
        std::fill(node_h2d.begin(), node_h2d.end(), uint8_t{1});
        std::fill(act_h2d.begin(), act_h2d.end(), uint8_t{1});
        std::fill(traj_h2d.begin(), traj_h2d.end(), uint8_t{1});
        std::fill(edge_h2d.begin(), edge_h2d.end(), uint8_t{1});
        std::fill(dim_h2d.begin(), dim_h2d.end(), uint8_t{1});
        std::fill(cold_h2d.begin(), cold_h2d.end(), uint8_t{1});
        id_maps_h2d = true;
        regions_h2d = true;
        segments_h2d = true;
        slow_manifold_h2d = true;
        pending_preds_h2d = true;
        seg_messages_h2d = true;
        readouts_h2d = true;
    }

    void mark_all_d2h() {
        std::fill(node_d2h.begin(), node_d2h.end(), uint8_t{1});
        std::fill(act_d2h.begin(), act_d2h.end(), uint8_t{1});
        std::fill(traj_d2h.begin(), traj_d2h.end(), uint8_t{1});
        std::fill(edge_d2h.begin(), edge_d2h.end(), uint8_t{1});
        std::fill(dim_d2h.begin(), dim_d2h.end(), uint8_t{1});
        std::fill(cold_d2h.begin(), cold_d2h.end(), uint8_t{1});
    }

    void mark_node_h2d(uint32_t p) { if (p < node_h2d.size()) node_h2d[p] = 1; }
    void mark_act_h2d(uint32_t p)  { if (p < act_h2d.size())  act_h2d[p] = 1; }
    void mark_traj_h2d(uint32_t p) { if (p < traj_h2d.size()) traj_h2d[p] = 1; }
    void mark_edge_h2d(uint32_t p) { if (p < edge_h2d.size()) edge_h2d[p] = 1; }
    void mark_dim_h2d(uint32_t p)  { if (p < dim_h2d.size())  dim_h2d[p] = 1; }
    void mark_cold_h2d(uint32_t p) { if (p < cold_h2d.size()) cold_h2d[p] = 1; }

    void mark_node_d2h(uint32_t p) { if (p < node_d2h.size()) node_d2h[p] = 1; }
    void mark_act_d2h(uint32_t p)  { if (p < act_d2h.size())  act_d2h[p] = 1; }
    void mark_traj_d2h(uint32_t p) { if (p < traj_d2h.size()) traj_d2h[p] = 1; }
    void mark_edge_d2h(uint32_t p) { if (p < edge_d2h.size()) edge_d2h[p] = 1; }
    void mark_dim_d2h(uint32_t p)  { if (p < dim_d2h.size())  dim_d2h[p] = 1; }
    void mark_cold_d2h(uint32_t p) { if (p < cold_d2h.size()) cold_d2h[p] = 1; }
};

struct PinnedStagingBuffers {
    WorkItem*          sensory_ingress = nullptr;
    uint32_t           sensory_ingress_cap = 0;

    MorphoProposal*    proposals = nullptr;
    uint32_t           proposals_cap = 0;

    NodeDeltaRecord*   deltas = nullptr;
    uint32_t           deltas_cap = 0;

    WorkBatchHeader*   batch_headers = nullptr;
    uint32_t           batch_headers_cap = 0;

    CudaSensoryPacket* sensory_packet = nullptr;
    BimodalReadout*    last_readout = nullptr;
    BimodalReadout*    readouts = nullptr;             // [READOUT_TABLE_CAP] pinned D2H mirror
    IngressResult*     ingress_result = nullptr;       // Pinned 40-byte ingress result
    AccountingStats*    stats = nullptr;
    CompactSummaryV2*   compact_summary = nullptr;
    ControlDeltaPacket* control_delta = nullptr;
    CudaQuantumParams*  quantum_params = nullptr;
    CudaChainReadback*  chain_readback = nullptr;
    double*             min_next_ready_time = nullptr;
    uint64_t*           next_device_logical_id = nullptr;
    uint32_t*           counters = nullptr; // [0..15]: proposals, next_frontier, deltas, batches, act_p, traj_p, seg_msgs, pending_preds, node_p, edge_p, dg_p, cold_p, geom_ver, host_ovf, law_ver, reserved
};

// Host-side mirror descriptor pointing to contiguous host page pools for
// incremental dirty-page sync (never triggers full-state per-step transfer).
struct HostArenaMirror {
    NodePage*          node_pages = nullptr;
    uint32_t           node_page_count = 0;
    ActivationPage*    act_pages = nullptr;
    uint32_t           act_page_count = 0;
    TrajectoryPage*    traj_pages = nullptr;
    uint32_t           traj_page_count = 0;
    EdgePage*          edge_pages = nullptr;
    uint32_t           edge_page_count = 0;
    DimGroupPage*      dim_group_pages = nullptr;
    uint32_t           dim_group_page_count = 0;
    ColdSummaryPage*   cold_pages = nullptr;
    uint32_t           cold_page_count = 0;

    const IdMapEntry*  node_id_map = nullptr;
    uint32_t           node_id_cap = 0;
    const IdMapEntry*  act_id_map = nullptr;
    uint32_t           act_id_cap = 0;
    const IdMapEntry*  traj_id_map = nullptr;
    uint32_t           traj_id_cap = 0;
    const IdMapEntry*  edge_id_map = nullptr;
    uint32_t           edge_id_cap = 0;

    const RegionV2*          regions = nullptr;
    uint32_t                 region_count = 0;
    const PhysicalSegmentV2* segments = nullptr;
    uint32_t                 segment_count = 0;
    const SlowManifoldV2*    slow_manifold = nullptr;
    const PendingPrediction* pending_preds = nullptr;
    uint32_t                 pending_pred_count = 0;
    const SegmentMessageV2*  seg_messages = nullptr;
    uint32_t                 seg_msg_count = 0;
    BimodalReadout*          readouts = nullptr;
    const std::vector<uint32_t>* seg_extra_node_pages = nullptr;
    uint32_t                 seg_extra_array_count = 0;
    uint32_t                 max_horizon_cap = 12;
    uint32_t                 max_weak_forks_per_traj = 3;
    uint32_t                 geom_version = 1;
    uint32_t                 law_version = 1;

    static HostArenaMirror from_state(ContinuumV2State& st) noexcept {
        HostArenaMirror m{};
        m.node_pages = st.node_pages.data();
        m.node_page_count = static_cast<uint32_t>(st.node_pages.size());
        m.act_pages = st.act_pages.data();
        m.act_page_count = static_cast<uint32_t>(st.act_pages.size());
        m.traj_pages = st.traj_pages.data();
        m.traj_page_count = static_cast<uint32_t>(st.traj_pages.size());
        m.edge_pages = st.edge_pages.data();
        m.edge_page_count = static_cast<uint32_t>(st.edge_pages.size());
        m.dim_group_pages = st.dim_group_pages.data();
        m.dim_group_page_count = static_cast<uint32_t>(st.dim_group_pages.size());
        m.cold_pages = st.cold_pages.data();
        m.cold_page_count = static_cast<uint32_t>(st.cold_pages.size());

        m.node_id_map = st.node_id_map.entries.data();
        m.node_id_cap = static_cast<uint32_t>(st.node_id_map.entries.size());
        m.act_id_map = st.act_id_map.entries.data();
        m.act_id_cap = static_cast<uint32_t>(st.act_id_map.entries.size());
        m.traj_id_map = st.traj_id_map.entries.data();
        m.traj_id_cap = static_cast<uint32_t>(st.traj_id_map.entries.size());
        m.edge_id_map = st.edge_id_map.entries.data();
        m.edge_id_cap = static_cast<uint32_t>(st.edge_id_map.entries.size());

        m.regions = st.regions;
        m.region_count = st.active_region_count;
        m.segments = st.segments;
        m.segment_count = st.active_segment_count;
        m.slow_manifold = &st.slow_manifold;
        m.pending_preds = st.pending_preds.data();
        m.pending_pred_count = static_cast<uint32_t>(st.pending_preds.size());
        m.seg_messages = st.seg_messages.data();
        m.seg_msg_count = static_cast<uint32_t>(st.seg_messages.size());
        m.readouts = st.readouts;
        m.seg_extra_node_pages = st.seg_extra_node_pages.data();
        m.seg_extra_array_count = MAX_SEGMENTS_V2;
        m.max_horizon_cap = st.budget.max_horizon_cap;
        m.max_weak_forks_per_traj = st.budget.max_weak_forks_per_traj;
        m.geom_version = st.geom_version;
        m.law_version = st.law_version;
        return m;
    }
};

// ============================================================================
// 4. CUDA CONTINUUM BACKEND (Persistent VRAM + Async Streams + Zero Fallback)
// ============================================================================
class CudaContinuumBackend final : public IContinuumBackend {
public:
    explicit CudaContinuumBackend(int device_ordinal = 0);
    ~CudaContinuumBackend() override;

    CudaContinuumBackend(const CudaContinuumBackend&) = delete;
    CudaContinuumBackend& operator=(const CudaContinuumBackend&) = delete;

    // IContinuumBackend interface (backend_interface.hpp)
    BackendKind kind() const override { return BackendKind::CUDA_GPU; }
    const BackendPlacementTable& placement_table() const override { return placement_; }
    const EquivalenceContract& equivalence_contract() const override { return equiv_; }
    void bind_state(ContinuumV2State* state) override;
    void sync_host_to_device() override;
    void sync_device_to_host() override;
    std::vector<WorkBatchHeader> compact_and_schedule_batches(uint32_t max_batches = 0) override;
    void execute_batch(const WorkBatchHeader& batch) override;
    uint32_t execute_resident_chain(uint32_t max_waves, uint32_t max_batches_per_wave) override;
    bool query_next_ready_time(double& out_next_time) const override;
    IngressResult ingest_event_to_device(const SensoryIngressPacket& pkt,
                                         const WorkItem* new_items, uint32_t new_count) override;
    bool query_prediction_readout(uint64_t event_correlation_id, BimodalReadout& out_readout) const override;
    void commit_deltas() override;
    void commit_deltas_resident() override;
    std::vector<MorphoProposal> drain_proposals() override;
    uint32_t execute_resident_quantum(uint32_t max_waves, bool auto_quiet,
                                      CompactSummaryV2* out_summary = nullptr) override;
    bool query_compact_summary(CompactSummaryV2& out_summary) const override;
    void apply_control_delta(const ControlDeltaPacket& delta) override;
    uint32_t commit_morpho_local_resident() override;

    // Explicit VRAM lifecycle & budget-extensible pool growth
    CudaBackendStatus initialize(const ResourceBudget& budget, const ContinuumConfigV2& cfg);
    void shutdown();
    void synchronize();
    bool is_ready() const noexcept { return initialized_; }

    CudaBackendStatus ensure_capacity(const ResourceBudget& required,
                                      uint32_t required_node_id_cap,
                                      uint32_t required_act_id_cap,
                                      uint32_t required_traj_id_cap,
                                      uint32_t required_edge_id_cap);

    // Incremental dirty-page synchronization (ZERO per-step full-state copy!)
    CudaBackendStatus upload_dirty_pages(const HostArenaMirror& host_mirror);
    CudaBackendStatus download_dirty_pages(HostArenaMirror& host_mirror);

    // Bounded sensory ingress (pinned H2D) & native GPU-resident multi-step loop
    CudaBackendStatus stage_sensory_ingress(const WorkItem* items, uint32_t count);
    CudaBackendStatus ingest_event_to_device(const CudaSensoryPacket& pkt,
                                             const WorkItem* new_items, uint32_t new_count);
    CudaBackendStatus ingest_event_to_device(const CudaSensoryPacket& pkt,
                                             const std::vector<WorkItem>& new_items);
    CudaBackendStatus compact_and_schedule_device(uint32_t raw_item_count, double native_time,
                                                  uint32_t max_batches, uint32_t& out_batch_count);
    CudaBackendStatus compact_and_schedule_device(uint32_t raw_item_count, double native_time,
                                                  uint32_t& out_batch_count);
    CudaBackendStatus dispatch_batch_status(const WorkBatchHeader& batch, double native_time);
    CudaBackendStatus execute_resident_chain(uint32_t max_waves, uint32_t max_batches_per_wave,
                                             uint32_t* out_waves_executed,
                                             uint32_t* out_batches_executed = nullptr);
    CudaBackendStatus step_resident_chain(uint32_t max_native_steps, double step_dt,
                                          double& in_out_native_time);

    // Hybrid host-commit readback (bounded pinned D2H)
    CudaBackendStatus readback_proposals(std::vector<MorphoProposal>& out_proposals);
    CudaBackendStatus readback_deltas(std::vector<NodeDeltaRecord>& out_deltas);
    CudaBackendStatus readback_stats(AccountingStats& out_stats);

    // Diagnostics & config updates
    void update_config(const ContinuumConfigV2& cfg);
    DirtyPageTracker& dirty_tracker() noexcept { return dirty_; }
    const DirtyPageTracker& dirty_tracker() const noexcept { return dirty_; }
    const CudaDeviceArenaView& device_view() const noexcept { return dev_; }
    const DomainOwnership& domain_ownership() const noexcept { return ownership_; }
    uint64_t next_device_logical_id() const noexcept { return host_next_device_logical_id_; }
    CudaBackendStatus last_status() const noexcept { return last_status_; }
    int device_ordinal() const noexcept { return device_ordinal_; }
    uint64_t allocated_vram_bytes() const noexcept { return allocated_vram_bytes_; }
    uint64_t total_h2d_bytes() const noexcept { return total_h2d_bytes_; }
    uint64_t total_d2h_bytes() const noexcept { return total_d2h_bytes_; }

private:
    int                           device_ordinal_ = 0;
    bool                          initialized_ = false;
    mutable CudaBackendStatus     last_status_ = CudaBackendStatus::NOT_INITIALIZED;
    ContinuumV2State*             state_ = nullptr;

    void mirror_ownership_to_state() noexcept {
        if (state_ != nullptr) {
            state_->ownership = ownership_;
        }
    }
    ResourceBudget                budget_{};
    BackendPlacementTable         placement_{};
    EquivalenceContract           equiv_{};
    CudaDeviceArenaView           dev_{};
    DirtyPageTracker              dirty_{};
    mutable PinnedStagingBuffers  pinned_{};
    DomainOwnership       ownership_{};
    uint64_t              host_next_device_logical_id_ = 1ULL;
    uint64_t              allocated_vram_bytes_ = 0;
    mutable uint64_t      total_h2d_bytes_ = 0;
    mutable uint64_t      total_d2h_bytes_ = 0;
    int                   sm_count_ = 28;
    WorkItem*             base_frontier_in_ = nullptr;
    WorkItem*             base_frontier_out_ = nullptr;
    uint32_t              id_map_cap_node_ = 0;
    uint32_t              id_map_cap_act_ = 0;
    uint32_t              id_map_cap_traj_ = 0;
    uint32_t              id_map_cap_edge_ = 0;
    uint32_t              traj_seen_cap_ = 0;
    uint32_t              compact_wave_stamp_ = 1;
    bool                  frontier_out_pending_ = false;
    std::vector<uint32_t> host_seg_extra_pages_{};
    std::vector<uint32_t> host_seg_extra_offsets_{};

#if defined(SC_ENABLE_CUDA)
    struct CudaGraphCacheEntry {
        uint32_t        max_waves = 0;
        uint8_t         auto_quiet = 0;
        uint8_t         det_mode = 0;
        uint8_t         is_chain = 0;
        uint8_t         want_summary = 1;
        cudaGraphExec_t exec = nullptr;
    };
    std::vector<CudaGraphCacheEntry> graph_cache_{};
    void invalidate_graphs() noexcept;
    cudaGraphExec_t get_or_capture_resident_graph(uint32_t max_waves, bool auto_quiet,
                                                  bool is_det, bool is_chain,
                                                  bool want_summary,
                                                  CudaBackendStatus& out_status);

    cudaStream_t          compute_stream_ = nullptr;
    cudaStream_t          h2d_stream_ = nullptr;
    cudaStream_t          d2h_stream_ = nullptr;
    cudaEvent_t           ev_h2d_done_ = nullptr;
    cudaEvent_t           ev_compute_done_ = nullptr;
    cudaEvent_t           ev_d2h_done_ = nullptr;
#else
    void*                 compute_stream_ = nullptr;
    void*                 h2d_stream_ = nullptr;
    void*                 d2h_stream_ = nullptr;
    void*                 ev_h2d_done_ = nullptr;
    void*                 ev_compute_done_ = nullptr;
    void*                 ev_d2h_done_ = nullptr;
#endif
};

// ============================================================================
// 5. KERNEL LAUNCHER DECLARATIONS (Implemented in backend_cuda.cu)
// ============================================================================
#if defined(SC_ENABLE_CUDA)
void cuda_launch_work_compact_and_schedule(
    const CudaDeviceArenaView& view, uint32_t raw_item_count,
    double current_native_time, uint32_t max_batches, cudaStream_t stream);

void cuda_launch_geom_predict_resolve(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream);

void cuda_launch_hist_attn_deref(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream);

void cuda_launch_frontier_propagate_and_fork(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream);

void cuda_launch_weak_fork_eval(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream);

void cuda_launch_retro_causal_traverse(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream);

void cuda_launch_plasticity_geom_and_propose(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream);

void cuda_launch_segment_msg_deliver(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream);

void cuda_launch_commit_deltas(
    const CudaDeviceArenaView& view, cudaStream_t stream);

void cuda_launch_ingest_sensory_packet(
    const CudaDeviceArenaView& view, cudaStream_t stream);

void cuda_launch_quiet_consolidate(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream);

void cuda_launch_commit_morpho_local(
    const CudaDeviceArenaView& view, cudaStream_t stream);

void cuda_launch_build_compact_summary(
    const CudaDeviceArenaView& view, cudaStream_t stream);

void cuda_launch_apply_control_delta(
    const CudaDeviceArenaView& view, cudaStream_t stream);
#else
// ============================================================================
// 6. COMPILE-TIME STUB IMPLEMENTATIONS WHEN SC_ENABLE_CUDA IS UNDEFINED
// ============================================================================
// Enables clean C++20 compilation on non-CUDA hosts (e.g. M5 Pro macOS) while
// enforcing ZERO silent CPU fallback: every execution method fails explicitly
// rather than emulating GPU kernels on CPU.
inline CudaContinuumBackend::CudaContinuumBackend(int device_ordinal)
    : device_ordinal_(device_ordinal),
      initialized_(false),
      last_status_(CudaBackendStatus::CUDA_DISABLED_AT_COMPILE),
      placement_(BackendPlacementTable::for_backend(BackendKind::CUDA_GPU)) {}

inline CudaContinuumBackend::~CudaContinuumBackend() = default;

inline void CudaContinuumBackend::bind_state(ContinuumV2State* state) {
    state_ = state;
    if (state_ != nullptr) {
        equiv_.deterministic_reduction = state_->cfg.deterministic_reduction;
    }
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
}

inline void CudaContinuumBackend::sync_host_to_device() {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::sync_host_to_device: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline void CudaContinuumBackend::sync_device_to_host() {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::sync_device_to_host: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline std::vector<WorkBatchHeader> CudaContinuumBackend::compact_and_schedule_batches(uint32_t) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::compact_and_schedule_batches: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline void CudaContinuumBackend::execute_batch(const WorkBatchHeader&) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::execute_batch: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline uint32_t CudaContinuumBackend::execute_resident_chain(uint32_t, uint32_t) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::execute_resident_chain: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline IngressResult CudaContinuumBackend::ingest_event_to_device(
    const SensoryIngressPacket&, const WorkItem*, uint32_t) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::ingest_event_to_device: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline bool CudaContinuumBackend::query_prediction_readout(
    uint64_t, BimodalReadout& out_readout) const {
    out_readout = BimodalReadout{};
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return false;
}

inline void CudaContinuumBackend::commit_deltas() {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::commit_deltas: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline void CudaContinuumBackend::commit_deltas_resident() {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::commit_deltas_resident: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline std::vector<MorphoProposal> CudaContinuumBackend::drain_proposals() {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::drain_proposals: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline uint32_t CudaContinuumBackend::execute_resident_quantum(
    uint32_t, bool, CompactSummaryV2*) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::execute_resident_quantum: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline bool CudaContinuumBackend::query_compact_summary(CompactSummaryV2& out_summary) const {
    out_summary = CompactSummaryV2{};
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return false;
}

inline void CudaContinuumBackend::apply_control_delta(const ControlDeltaPacket&) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::apply_control_delta: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline uint32_t CudaContinuumBackend::commit_morpho_local_resident() {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    throw std::runtime_error("CudaContinuumBackend::commit_morpho_local_resident: compiled without SC_ENABLE_CUDA (zero silent CPU fallback)");
}

inline CudaBackendStatus CudaContinuumBackend::initialize(const ResourceBudget&, const ContinuumConfigV2&) {
    initialized_ = false;
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline void CudaContinuumBackend::shutdown() { initialized_ = false; }

inline void CudaContinuumBackend::synchronize() {}

inline CudaBackendStatus CudaContinuumBackend::ensure_capacity(
    const ResourceBudget&, uint32_t, uint32_t, uint32_t, uint32_t) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::upload_dirty_pages(const HostArenaMirror&) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::download_dirty_pages(HostArenaMirror&) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::stage_sensory_ingress(const WorkItem*, uint32_t) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::ingest_event_to_device(
    const CudaSensoryPacket&, const WorkItem*, uint32_t) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::ingest_event_to_device(
    const CudaSensoryPacket&, const std::vector<WorkItem>&) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::compact_and_schedule_device(
    uint32_t, double, uint32_t, uint32_t& out_batch_count) {
    out_batch_count = 0;
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::compact_and_schedule_device(
    uint32_t, double, uint32_t& out_batch_count) {
    out_batch_count = 0;
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::dispatch_batch_status(const WorkBatchHeader&, double) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::execute_resident_chain(
    uint32_t, uint32_t, uint32_t* out_waves_executed, uint32_t* out_batches_executed) {
    if (out_waves_executed) *out_waves_executed = 0u;
    if (out_batches_executed) *out_batches_executed = 0u;
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::step_resident_chain(
    uint32_t, double, double&) {
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline bool CudaContinuumBackend::query_next_ready_time(double& out_next_time) const {
    out_next_time = 0.0;
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return false;
}

inline CudaBackendStatus CudaContinuumBackend::readback_proposals(std::vector<MorphoProposal>& out) {
    out.clear();
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::readback_deltas(std::vector<NodeDeltaRecord>& out) {
    out.clear();
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline CudaBackendStatus CudaContinuumBackend::readback_stats(AccountingStats& out) {
    out = AccountingStats{};
    last_status_ = CudaBackendStatus::CUDA_DISABLED_AT_COMPILE;
    return last_status_;
}

inline void CudaContinuumBackend::update_config(const ContinuumConfigV2& cfg) {
    dev_.cfg = cfg;
}
#endif

} // namespace so19::continuum::v2
