#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore v2: Backend Contract, Placement Table,
// Equivalence Contract & Canonical Host/Device Logical State
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
// Defines the strict host/backend boundary for ContinuumCore v2:
//   - BackendKind (CPU_REF, CUDA_GPU, METAL_GPU)
//   - OpPlacement (NATIVE_DEVICE, HYBRID_DEVICE_PROPOSE_HOST_COMMIT, HOST_ONLY_EXPLICIT)
//   - BackendPlacementTable (explicit placement + rationale for EVERY OpTypeV2
//     and MorphoProposalKind — ZERO silent CPU fallback)
//   - EquivalenceContract (f32 single-step tolerance <= 1e-4f, deterministic vs
//     atomic reduction modes, permitted parallel scheduling order differences)
//   - ContinuumV2State (canonical logical state owning SoA pages, IdMapTables,
//     remaps, regions, segments, slow manifold, organs, frontier, queues, budgets)
//   - IContinuumBackend (abstract host-side backend interface)
// ============================================================================

#include "../continuum_math_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace so19::continuum::v2 {

// ============================================================================
// 1. BACKEND KIND & EXPLICIT OPERATOR PLACEMENT (ZERO SILENT FALLBACK)
// ============================================================================
enum class BackendKind : uint8_t {
    CPU_REF   = 0,
    CUDA_GPU  = 1,
    METAL_GPU = 2
};

inline const char* backend_kind_str(BackendKind k) {
    switch (k) {
        case BackendKind::CPU_REF:   return "CPU_REF";
        case BackendKind::CUDA_GPU:  return "CUDA_GPU";
        case BackendKind::METAL_GPU: return "METAL_GPU";
    }
    return "UNKNOWN";
}

enum class OpPlacement : uint8_t {
    NATIVE_DEVICE                    = 0,
    HYBRID_DEVICE_PROPOSE_HOST_COMMIT = 1,
    HOST_ONLY_EXPLICIT               = 2
};

inline const char* op_placement_str(OpPlacement p) {
    switch (p) {
        case OpPlacement::NATIVE_DEVICE:                     return "NATIVE_DEVICE";
        case OpPlacement::HYBRID_DEVICE_PROPOSE_HOST_COMMIT: return "HYBRID_DEVICE_PROPOSE_HOST_COMMIT";
        case OpPlacement::HOST_ONLY_EXPLICIT:                return "HOST_ONLY_EXPLICIT";
    }
    return "UNKNOWN";
}

static constexpr uint32_t MORPHO_KIND_COUNT = 8; // MORPHO_NONE .. MORPHO_SPAWN_EDGE

struct PlacementEntry {
    OpPlacement placement = OpPlacement::HOST_ONLY_EXPLICIT;
    const char* reason = "Unassigned";
};

struct BackendPlacementTable {
    BackendKind backend = BackendKind::CPU_REF;
    bool allow_silent_cpu_fallback = false; // MUST remain false across all backends!
    std::array<PlacementEntry, OP_COUNT> op_placements{};
    std::array<PlacementEntry, MORPHO_KIND_COUNT> morpho_placements{};

    bool validate_no_silent_fallback() const {
        if (allow_silent_cpu_fallback) return false;
        for (uint32_t i = 0; i < OP_COUNT; ++i) {
            if (op_placements[i].reason == nullptr || op_placements[i].reason[0] == '\0') {
                return false;
            }
        }
        for (uint32_t i = 0; i < MORPHO_KIND_COUNT; ++i) {
            if (morpho_placements[i].reason == nullptr || morpho_placements[i].reason[0] == '\0') {
                return false;
            }
        }
        return true;
    }

    static BackendPlacementTable for_backend(BackendKind k) {
        BackendPlacementTable t{};
        t.backend = k;
        t.allow_silent_cpu_fallback = false;

        if (k == BackendKind::CPU_REF) {
            t.op_placements[OP_NONE] = {
                OpPlacement::NATIVE_DEVICE,
                "CPU_REF no-op sentinel"
            };
            t.op_placements[OP_GEOM_PREDICT_RESOLVE] = {
                OpPlacement::HYBRID_DEVICE_PROPOSE_HOST_COMMIT,
                "CPU_REF executes prediction/resolution and emits MORPHO_SPROUT_SHADOW proposals for canonical host commit"
            };
            t.op_placements[OP_HIST_ATTN_DEREF] = {
                OpPlacement::NATIVE_DEVICE,
                "CPU_REF executes segment-local + cross-trajectory historical attention natively over SoA pages"
            };
            t.op_placements[OP_FRONTIER_PROPAGATE] = {
                OpPlacement::NATIVE_DEVICE,
                "CPU_REF advances independent trajectories, variable horizons, and causal_succ_ids natively"
            };
            t.op_placements[OP_WEAK_FORK_EVAL] = {
                OpPlacement::NATIVE_DEVICE,
                "CPU_REF spawns, advances, promotes, converges, and expires WEAK_SPECULATIVE forks natively"
            };
            t.op_placements[OP_RETRO_CAUSAL_TRAVERSE] = {
                OpPlacement::NATIVE_DEVICE,
                "CPU_REF traverses parent_act_id/alt_parent_act_id and directed EdgePages natively"
            };
            t.op_placements[OP_PLASTICITY_GEOM_UPD] = {
                OpPlacement::HYBRID_DEVICE_PROPOSE_HOST_COMMIT,
                "CPU_REF computes evidence-bound errors and emits NodeDeltaRecords + MorphoProposals for canonical commit"
            };
            t.op_placements[OP_SEGMENT_MSG_DELIVER] = {
                OpPlacement::NATIVE_DEVICE,
                "CPU_REF delivers due SegmentMessageV2s directly into runnable WorkItems natively"
            };
            t.op_placements[OP_QUIET_CONSOLIDATE] = {
                OpPlacement::HOST_ONLY_EXPLICIT,
                "CPU_REF runs explicit host SlowManifoldV2 consolidation, reactivation, and ColdSummaryPage archival"
            };
        } else {
            const char* dev = (k == BackendKind::CUDA_GPU) ? "CUDA_GPU" : "METAL_GPU";
            t.op_placements[OP_NONE] = {
                OpPlacement::NATIVE_DEVICE,
                "Device no-op sentinel"
            };
            t.op_placements[OP_GEOM_PREDICT_RESOLVE] = {
                OpPlacement::HYBRID_DEVICE_PROPOSE_HOST_COMMIT,
                "Device kernel predicts z_next and scans local+neighbor segments; emits MORPHO_SPROUT_SHADOW to host commit"
            };
            t.op_placements[OP_HIST_ATTN_DEREF] = {
                OpPlacement::NATIVE_DEVICE,
                (k == BackendKind::CUDA_GPU)
                    ? "CUDA_GPU kernel dereferences node->hist_refs->ActivationPage->TrajectoryPage on device VRAM"
                    : "METAL_GPU compute kernel dereferences node->hist_refs->ActivationPage->TrajectoryPage on Metal buffers"
            };
            t.op_placements[OP_FRONTIER_PROPAGATE] = {
                OpPlacement::NATIVE_DEVICE,
                (k == BackendKind::CUDA_GPU)
                    ? "CUDA_GPU advances trajectory heads, velocities, cadences, and causal_succ_ids within device page pools"
                    : "METAL_GPU advances trajectory heads, velocities, cadences, and causal_succ_ids within device page pools"
            };
            t.op_placements[OP_WEAK_FORK_EVAL] = {
                OpPlacement::NATIVE_DEVICE,
                "Device kernel evaluates weak fork energy, convergence, promotion, and expiration within TrajectoryPage pool"
            };
            t.op_placements[OP_RETRO_CAUSAL_TRAVERSE] = {
                OpPlacement::NATIVE_DEVICE,
                "Device kernel walks explicit parent_act_id/alt_parent_act_id & directed EdgePages without host roundtrip"
            };
            t.op_placements[OP_PLASTICITY_GEOM_UPD] = {
                OpPlacement::HYBRID_DEVICE_PROPOSE_HOST_COMMIT,
                "Device kernel computes PendingPrediction-bound errors, writes NodeDeltaRecords/atomics, emits MorphoProposals for host commit"
            };
            t.op_placements[OP_SEGMENT_MSG_DELIVER] = {
                OpPlacement::NATIVE_DEVICE,
                "Device kernel delivers due SegmentMessageV2s into device RunnableFrontier"
            };
            t.op_placements[OP_QUIET_CONSOLIDATE] = {
                OpPlacement::HOST_ONLY_EXPLICIT,
                "Explicit host-only boundary for SlowManifoldV2 Adam step, page reclamation, and ColdSummaryPage archival (never silent fallback)"
            };
            (void)dev;
        }

        // All structural topology mutations commit explicitly on host after drain_proposals()
        t.morpho_placements[MORPHO_NONE] = {
            OpPlacement::HOST_ONLY_EXPLICIT,
            "No-op morphogenesis sentinel"
        };
        t.morpho_placements[MORPHO_SPROUT_SHADOW] = {
            OpPlacement::HOST_ONLY_EXPLICIT,
            "Host commit allocates TENTATIVE_SHADOW slot/page within ResourceBudget and updates segment + IdMapTable"
        };
        t.morpho_placements[MORPHO_SPLIT_BIMODAL] = {
            OpPlacement::HOST_ONLY_EXPLICIT,
            "Host commit allocates sibling node, increments geom_version, and preserves historical Activation identities"
        };
        t.morpho_placements[MORPHO_MERGE_EQUIV] = {
            OpPlacement::HOST_ONLY_EXPLICIT,
            "Host commit creates MERGED_TOMBSTONE + NodeRemapRecord and rewires directed EdgePages (A->B != B->A)"
        };
        t.morpho_placements[MORPHO_EXPAND_DIM] = {
            OpPlacement::HOST_ONLY_EXPLICIT,
            "Host commit grows local_dim or allocates new DimGroupPage within ResourceBudget"
        };
        t.morpho_placements[MORPHO_DORMANT_PRUNE] = {
            OpPlacement::HOST_ONLY_EXPLICIT,
            "Host commit performs reversible dormancy with incremented slot generation in IdMapTable"
        };
        t.morpho_placements[MORPHO_PIN_EXCEPTION] = {
            OpPlacement::HOST_ONLY_EXPLICIT,
            "Host commit marks PROTECTED_EXCEPTION and sets HFLAG_PINNED_EXCEPTION exempting cold archival"
        };
        t.morpho_placements[MORPHO_SPAWN_EDGE] = {
            OpPlacement::HOST_ONLY_EXPLICIT,
            "Host commit allocates directed EdgePage entry (primary -> secondary) and registers segment edge index"
        };

        return t;
    }
};

// ============================================================================
// 2. CROSS-BACKEND EQUIVALENCE CONTRACT
// ============================================================================
struct EquivalenceContract {
    // Maximum allowed elementwise f32 deviation for any single-step operator
    // between CPU_REF, CUDA_GPU, and METAL_GPU in deterministic_reduction=1 mode.
    float single_step_f32_tol = 1e-4f;

    // Multi-step rollout bound accounting for f32 FMA / expf / sqrtf rounding
    // across chained batches (not a single-step exemption).
    float multi_step_f32_tol = 5e-3f;

    // 1 = deterministic commit sorted by (node_logical_id, act_logical_id);
    // 0 = fast device atomic accumulation (non-associative fp32 order permitted).
    uint8_t deterministic_reduction = 1;

    // Independent WorkItems inside a homogeneous (op_type, dim_group_id)
    // WorkBatchHeader may execute in arbitrary SIMD/warp/threadgroup order.
    uint8_t allow_intra_batch_reordering = 1;

    // Cross-batch dispatch order is fixed by priority/ready_time tie-broken by
    // (op_type, dim_group_id, act_logical_id, traj_logical_id).
    uint8_t require_canonical_batch_order = 1;

    const char* scheduling_order_notes =
        "Items within a homogeneous WorkBatchHeader may execute in parallel across "
        "SIMD lanes/warps/threadgroups; deterministic_reduction=1 requires delta "
        "commits and morpho commits to sort canonically by logical IDs so f32 "
        "accumulation order is reproducible across CPU_REF, CUDA_GPU, and METAL_GPU.";

    bool is_valid() const {
        return single_step_f32_tol > 0.0f && single_step_f32_tol <= 1e-4f &&
               multi_step_f32_tol >= single_step_f32_tol;
    }

    bool within_single_step_tol(float a, float b) const {
        return std::fabs(a - b) <= single_step_f32_tol;
    }
};

// ============================================================================
// 3. DETERMINISTIC PRNG & RUNNING SCALAR STATS (v2-native, zero v1 coupling)
// ============================================================================
struct Rng {
    uint64_t s[4]{};

    explicit Rng(uint64_t seed = 230001ULL) { reseed(seed); }

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    void reseed(uint64_t seed) {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    float uniform(float lo, float hi) {
        return lo + static_cast<float>(uniform01()) * (hi - lo);
    }
};

struct RunningScalarStats {
    uint64_t n = 0;
    double mean = 0.0;
    double m2 = 0.0;

    void update(double x) {
        n++;
        const double d = x - mean;
        mean += d / static_cast<double>(n);
        const double d2 = x - mean;
        m2 += d * d2;
    }

    float std_dev() const {
        if (n < 2) return 0.5f;
        const double var = m2 / static_cast<double>(n - 1);
        return static_cast<float>(std::sqrt(var > 1e-6 ? var : 1e-6));
    }

    float zscore(float x) const {
        if (n < 4) return 0.0f;
        const float sd = std::max(0.25f, std_dev());
        return (x - static_cast<float>(mean)) / sd;
    }
};

// ============================================================================
// 4. CANONICAL LOGICAL STATE (ContinuumV2State)
// ============================================================================
struct ContinuumV2State {
    // Paged contiguous SoA pools (runtime-extensible within ResourceBudget)
    std::vector<NodePage>        node_pages;
    std::vector<ActivationPage>  act_pages;
    std::vector<TrajectoryPage>  traj_pages;
    std::vector<EdgePage>        edge_pages;
    std::vector<ColdSummaryPage> cold_pages;
    std::vector<DimGroupPage>    dim_group_pages;

    // Exact O(1) device-readable open-addressing logical ID tables
    IdMapTable node_id_map;
    IdMapTable act_id_map;
    IdMapTable traj_id_map;
    IdMapTable edge_id_map;

    // Versioned node split/merge remapping history
    std::vector<NodeRemapRecord> remaps;

    // Overlapping regions, locality segments, slow manifold, and organ ports
    RegionV2          regions[MAX_REGIONS_V2]{};
    PhysicalSegmentV2 segments[MAX_SEGMENTS_V2]{};
    SlowManifoldV2    slow_manifold{};
    OrganPortV2       organs[MAX_ORGANS_V2]{};

    // Auxiliary segment-local page indices (prevents lifetime caps & global scans)
    std::array<std::vector<uint32_t>, MAX_SEGMENTS_V2> seg_extra_node_pages{};
    std::array<std::vector<uint32_t>, MAX_SEGMENTS_V2> seg_edge_pages{};

    // Runnable frontier, compacted batch buffer, evidence-bound predictions,
    // async cross-segment messages, and device-emitted mutation queues
    std::vector<WorkItem>          frontier;
    std::vector<WorkItem>          compacted_batch_items;
    std::vector<PendingPrediction> pending_preds;
    std::vector<SegmentMessageV2>  seg_messages;
    std::vector<MorphoProposal>    morpho_proposals;
    std::vector<NodeDeltaRecord>   delta_records;

    // Resource limits, dynamic config, accounting stats, clocks & RNG
    ResourceBudget     budget{};
    ContinuumConfigV2  cfg{};
    AccountingStats    stats{};
    double             native_time = 0.0;
    uint32_t           geom_version = 1;
    uint32_t           law_version = 1;
    uint64_t           next_logical_id = 1;
    Rng                rng{230001ULL};
    RunningScalarStats mag_stats{};
    RunningScalarStats err_stats{};

    // Active runtime counts (bounded by MAX_REGIONS_V2 / MAX_SEGMENTS_V2)
    uint32_t active_region_count = 4;
    uint32_t active_segment_count = 8;

    uint64_t allocate_logical_id() {
        return next_logical_id++;
    }

    // Generation-safe O(1) handle resolution helpers (zero global scan)
    bool resolve_node_handle(uint64_t node_logical_id, Handle64& out, bool follow_remap = true) const {
        uint64_t cur = node_logical_id;
        for (uint32_t hop = 0; hop < 16; ++hop) {
            Handle64 h{};
            if (!node_id_map.lookup(cur, h)) return false;
            if (h.page_idx >= node_pages.size() || h.slot_idx >= NODE_PAGE_CAP) return false;
            const NodePage& pg = node_pages[h.page_idx];
            if (pg.logical_id[h.slot_idx] != cur || pg.generation[h.slot_idx] != h.generation) {
                return false;
            }
            if (follow_remap &&
                pg.status[h.slot_idx] == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) &&
                pg.remap_target_id[h.slot_idx] != 0 &&
                pg.remap_target_id[h.slot_idx] != cur) {
                cur = pg.remap_target_id[h.slot_idx];
                continue;
            }
            out = h;
            return true;
        }
        return false;
    }

    bool resolve_act_handle(uint64_t act_logical_id, Handle64& out) const {
        Handle64 h{};
        if (!act_id_map.lookup(act_logical_id, h)) return false;
        if (h.page_idx >= act_pages.size() || h.slot_idx >= ACT_PAGE_CAP) return false;
        const ActivationPage& pg = act_pages[h.page_idx];
        if (pg.logical_id[h.slot_idx] != act_logical_id || pg.generation[h.slot_idx] != h.generation) {
            return false;
        }
        out = h;
        return true;
    }

    bool resolve_traj_handle(uint64_t traj_logical_id, Handle64& out) const {
        Handle64 h{};
        if (!traj_id_map.lookup(traj_logical_id, h)) return false;
        if (h.page_idx >= traj_pages.size() || h.slot_idx >= TRAJ_PAGE_CAP) return false;
        const TrajectoryPage& pg = traj_pages[h.page_idx];
        if (pg.logical_id[h.slot_idx] != traj_logical_id || pg.generation[h.slot_idx] != h.generation) {
            return false;
        }
        out = h;
        return true;
    }

    bool resolve_edge_handle(uint64_t edge_logical_id, Handle64& out) const {
        Handle64 h{};
        if (!edge_id_map.lookup(edge_logical_id, h)) return false;
        if (h.page_idx >= edge_pages.size() || h.slot_idx >= EDGE_PAGE_CAP) return false;
        const EdgePage& pg = edge_pages[h.page_idx];
        if (pg.logical_id[h.slot_idx] != edge_logical_id || pg.generation[h.slot_idx] != h.generation) {
            return false;
        }
        out = h;
        return true;
    }
};

// ============================================================================
// 5. ABSTRACT HOST-SIDE BACKEND INTERFACE
// ============================================================================
class IContinuumBackend {
public:
    virtual ~IContinuumBackend() = default;

    virtual BackendKind kind() const = 0;
    virtual const BackendPlacementTable& placement_table() const = 0;
    virtual const EquivalenceContract& equivalence_contract() const = 0;

    // Bind canonical state (must be called before zero-arg lifecycle calls)
    virtual void bind_state(ContinuumV2State* state) = 0;

    // Explicit host <-> device synchronization (accounts transfer bytes)
    virtual void sync_host_to_device() = 0;
    virtual void sync_device_to_host() = 0;

    // Compact runnable frontier into homogeneous (op_type, dim_group_id) batches
    virtual std::vector<WorkBatchHeader> compact_and_schedule_batches(uint32_t max_batches = 0) = 0;

    // Execute a single homogeneous batch (supports batch_size == 1 up to max_frontier_items)
    virtual void execute_batch(const WorkBatchHeader& batch) = 0;

    // Commit accumulated NodeDeltaRecords (sorted canonically if deterministic_reduction=1)
    virtual void commit_deltas() = 0;

    // Drain emitted MorphoProposals for explicit host topology commit
    virtual std::vector<MorphoProposal> drain_proposals() = 0;
};

} // namespace so19::continuum::v2
