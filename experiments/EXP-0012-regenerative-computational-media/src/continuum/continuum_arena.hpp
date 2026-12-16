#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore v2: Runtime-Extensible Paged SoA Arena,
// Generation-Safe Logical Identity & Hardware-Portable State Contract
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED PENDING AUTHORIZATION]
// ============================================================================
// Design principles (PI Reviews #7724020289 & #7724207281):
//   1. Fixed-size PAGES/TILES for cache/SIMD/warp/threadgroup locality, NEVER
//      fixed-size lifetime ceilings. Capacity grows at runtime by allocating
//      new contiguous POD/SoA pages within a configurable ResourceBudget.
//   2. Stable monotonic logical_id + generation-safe Handle64, independent of
//      physical slot. Exact O(1) device-readable open-addressing IdMapTable
//      eliminates modulo-aliasing and stale-slot reinterpretation.
//   3. Immutable historical visit identity (orig_node_logical_id,
//      orig_geom_version) stored separately from present NodeRemap resolution.
//   4. Directed causal edges (A->B strictly distinct from B->A) and explicit
//      CausalEdgeIndex (NEVER act_id+1 successor inference).
//   5. Variable-depth trajectories, weak speculative forks, bounded hot pages,
//      compact ColdSummaryPage archival, pinned rare exceptions, and explicit
//      overflow/reclamation accounting (zero silent loss).
//   6. Contiguous POD/SoA page pools mirror cleanly to CUDA VRAM and Metal
//      buffers with zero pointer-chasing and zero device virtual dispatch.
// ============================================================================

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace so19::continuum::v2 {

// ============================================================================
// Hardware-friendly tile/page sizes (NOT lifetime capacity limits!)
// ============================================================================
static constexpr uint32_t DIM_TILE = 16;          // One geometric dimension group width (extensible via DimGroupPage!)
static constexpr uint32_t D_OBS_V2 = 24;          // Sensory port vector width
static constexpr uint32_t D_CTX_V2 = 12;          // Context port vector width
static constexpr uint32_t D_OUT_V2 = 16;          // Consequence / readout width
static constexpr uint32_t D_CARRY_V2 = 16;        // Carried trajectory state width
static constexpr uint32_t D_MOD_V2 = 6;           // Multidimensional modulation vector
static constexpr uint32_t D_LOCAL_TILE = 6;       // Local subspace basis tile width per dim group

static constexpr uint32_t NODE_PAGE_CAP = 64;     // Nodes per contiguous SoA page
static constexpr uint32_t ACT_PAGE_CAP = 256;     // Activations per contiguous SoA page
static constexpr uint32_t TRAJ_PAGE_CAP = 64;     // Trajectories per contiguous SoA page
static constexpr uint32_t EDGE_PAGE_CAP = 256;    // Directed edges per contiguous SoA page
static constexpr uint32_t COLD_PAGE_CAP = 256;    // Compact cold summaries per page
static constexpr uint32_t NODE_REF_RING = 32;     // Bounded hot historical refs per node
static constexpr uint32_t CAUSAL_SUCC_CAP = 8;    // Bounded explicit causal successors per activation
static constexpr uint32_t MAX_REGIONS_V2 = 8;     // Overlapping fluid regions (extensible in schema)
static constexpr uint32_t NUM_LAWS_V2 = 6;        // Heterogeneous local native operators
static constexpr uint32_t MAX_SEGMENTS_V2 = 32;   // Physical cache/GPU locality segments
static constexpr uint32_t SEG_LOCAL_ADJ_CAP = 32; // Bounded local candidate list per segment
static constexpr uint32_t NODE_OUT_EDGE_CAP = 8;  // Bounded O(1) outgoing edge cache per node
static constexpr uint32_t SEG_LSH_BITS = 4;       // Learned-geometry segment LSH plane count
static constexpr uint32_t SEG_LSH_BUCKETS = 16;   // 2^SEG_LSH_BITS buckets per segment
static constexpr uint32_t SEG_BUCKET_CAP = 8;     // Packed node refs per LSH bucket
static constexpr uint32_t COMPACT_TRAJ_DIGEST_CAP = 16; // Top trajectories in CompactSummaryV2
static constexpr uint32_t SLOW_RANK_V2 = 24;      // Complementary slow bilinear rank
static constexpr uint32_t MAX_ORGANS_V2 = 8;      // Extensible organ port boundary
static constexpr uint32_t INVALID_U32 = 0xFFFFFFFFu;

// ============================================================================
// Enums & Bitmasks (POD, device-safe)
// ============================================================================
enum ModDimV2 : uint32_t {
    MOD_SURPRISE = 0,
    MOD_NOVELTY = 1,
    MOD_SALIENCE = 2,
    MOD_CONSOL_DRIVE = 3,
    MOD_UNCERTAINTY = 4,
    MOD_HABITUATION = 5
};

enum LocalLawV2 : uint32_t {
    LAW_FAST_SENS = 0,     // Decoupled sensory integration (tau_sens independent of cadence/omega)
    LAW_PHASE_BIND = 1,    // Complex phase-multiplexed working memory (omega_phase)
    LAW_PRED_CODE = 2,     // Negative-feedback predictive coding energy refinement
    LAW_CONSOL_SLOW = 3,   // Complementary slow structural consolidation
    LAW_RETRO_CREDIT = 4,  // Runnable retrospective causal traversal & credit assignment
    LAW_GEOM_FLOW = 5      // Continuous latent displacement/velocity prediction in acquired geometry
};

enum class ProvenanceV2 : uint8_t {
    OBSERVED = 0,
    INFERRED = 1,
    RECALLED = 2,
    IMAGINED_FUTURE = 3,
    WEAK_SPECULATIVE = 4,
    RETROSPECTIVE_REVISION = 5,
    ORGAN_PROPOSAL = 6
};

enum class TrajectoryStatusV2 : uint8_t {
    EMPTY = 0,
    ACTIVE = 1,
    WEAK_SPECULATIVE = 2,  // Low-energy/low-cadence runnable alternative fork (Seed D)
    INTERRUPTED = 3,
    CONVERGED = 4,
    DORMANT = 5,
    CONSOLIDATED = 6,
    DEAD_END = 7,
    EXPIRED = 8
};

enum class NodeStatusV2 : uint8_t {
    UNUSED = 0,
    TENTATIVE_SHADOW = 1,
    ACTIVE = 2,
    DORMANT = 3,
    PROTECTED_EXCEPTION = 4,
    MERGED_TOMBSTONE = 5
};

enum class EdgeKindV2 : uint8_t {
    DIRECTED_TRANSITION = 0, // A -> B strictly distinct from B -> A
    CROSS_SEGMENT_SPARSE = 1,
    CONSOLIDATED_SHORTCUT = 2,
    INHIBITORY_COMPETITION = 3,
    SPECULATIVE_HYPOTHESIS = 4 // Grounding-separated speculative edge (Review 3 P0 #4)
};

// Explicit single-owner state domain protocol (Review 3 P0 #2)
enum class DomainOwner : uint8_t {
    HOST = 0,
    DEVICE = 1,
    COHERENT_SHARED = 2
};

struct DomainOwnership {
    DomainOwner hot_pages = DomainOwner::HOST;
    DomainOwner frontier = DomainOwner::HOST;
    DomainOwner id_maps = DomainOwner::HOST;
    DomainOwner regions_mod = DomainOwner::HOST;
    DomainOwner deltas = DomainOwner::HOST;
    DomainOwner proposals = DomainOwner::HOST;
    uint64_t hot_pages_ver = 1;
    uint64_t frontier_ver = 1;
    uint64_t id_maps_ver = 1;
    uint64_t regions_mod_ver = 1;
};

enum class OrganRoleV2 : uint8_t {
    NONE = 0,
    SENSORY = 1,
    ASSOCIATIVE = 2,
    EXPRESSIVE = 3
};

// Granular Vivarium freeze mask covering ALL mutation paths (Review 1 §7)
enum FreezeMask : uint32_t {
    FREEZE_NONE           = 0u,
    FREEZE_WEIGHTS        = 1u << 0, // Local predictive weights & SlowManifold
    FREEZE_GEOMETRY       = 1u << 1, // Node embedding coordinates & velocity operators
    FREEZE_RETRO_CREDIT   = 1u << 2, // Retrospective credit updates & edge weakening
    FREEZE_EDGES          = 1u << 3, // Directed edge creation, strengthening, pruning
    FREEZE_DIM_EXPANSION  = 1u << 4, // Local subspace / DimGroupPage expansion
    FREEZE_CONSOLIDATION  = 1u << 5, // Quiet consolidation & cold summarization
    FREEZE_MORPHO_TOPO    = 1u << 6, // Node sprouting, splitting, merging, dormancy
    FREEZE_ORGAN_TRUST    = 1u << 7, // Organ reliability & alignment updates
    FREEZE_LAW_SELECTION  = 1u << 8  // Native regional law-logit adaptation
};

// ============================================================================
// 1. GENERATION-SAFE LOGICAL HANDLE & EXACT O(1) DEVICE-READABLE ID MAP
// ============================================================================
struct Handle64 {
    uint64_t logical_id = 0;  // Monotonic unique ID (0 = null, NEVER reused)
    uint32_t page_idx = INVALID_U32;
    uint32_t slot_idx = INVALID_U32;
    uint32_t generation = 0;  // Must match page slot generation to dereference!
    uint32_t flags = 0;       // Bit 0: PINNED_EXCEPTION, Bit 1: OBSERVED_IMMUTABLE, Bit 2: COLD_ARCHIVED
};

static constexpr uint32_t HFLAG_PINNED_EXCEPTION = 1u << 0;
static constexpr uint32_t HFLAG_OBSERVED_IMMUT   = 1u << 1;
static constexpr uint32_t HFLAG_COLD_ARCHIVED    = 1u << 2;

// Device-readable open-addressing hash entry (linear probing, power-of-2 capacity)
struct IdMapEntry {
    uint64_t logical_id = 0;  // 0 = empty, UINT64_MAX = tombstone
    uint32_t page_idx = INVALID_U32;
    uint32_t slot_idx = INVALID_U32;
    uint32_t generation = 0;
    uint32_t flags = 0;
};

struct IdMapTable {
    std::vector<IdMapEntry> entries;
    uint32_t mask = 0;
    uint32_t count = 0;

    void init(uint32_t pow2_cap) {
        uint32_t cap = 64u;
        while (cap < pow2_cap) cap <<= 1u;
        entries.assign(cap, IdMapEntry{});
        mask = cap - 1u;
        count = 0;
    }

    static inline uint32_t hash64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<uint32_t>(x);
    }

    bool lookup(uint64_t id, Handle64& out) const {
        if (id == 0 || entries.empty()) return false;
        uint32_t idx = hash64(id) & mask;
        for (uint32_t probe = 0; probe <= mask; ++probe) {
            const IdMapEntry& e = entries[idx];
            if (e.logical_id == 0) return false;
            if (e.logical_id == id) {
                out = Handle64{e.logical_id, e.page_idx, e.slot_idx, e.generation, e.flags};
                return true;
            }
            idx = (idx + 1u) & mask;
        }
        return false;
    }

    void rehash(uint32_t new_cap) {
        std::vector<IdMapEntry> old = std::move(entries);
        init(new_cap);
        for (const auto& e : old) {
            if (e.logical_id != 0 && e.logical_id != UINT64_MAX) {
                insert(Handle64{e.logical_id, e.page_idx, e.slot_idx, e.generation, e.flags});
            }
        }
    }

    void insert(const Handle64& h) {
        if (entries.empty()) init(256u);
        if ((count + 1u) * 10u >= static_cast<uint32_t>(entries.size()) * 7u) {
            rehash(static_cast<uint32_t>(entries.size()) * 2u);
        }
        uint32_t idx = hash64(h.logical_id) & mask;
        uint32_t first_tomb = INVALID_U32;
        uint32_t tomb_probes = 0;
        for (uint32_t probe = 0; probe <= mask; ++probe) {
            IdMapEntry& e = entries[idx];
            if (e.logical_id == 0) {
                uint32_t dst = (first_tomb != INVALID_U32) ? first_tomb : idx;
                entries[dst] = IdMapEntry{h.logical_id, h.page_idx, h.slot_idx, h.generation, h.flags};
                count++;
                if (tomb_probes > 32u) {
                    // Compact accumulated tombstones in-place to keep O(1) probe chains
                    rehash(static_cast<uint32_t>(entries.size()));
                }
                return;
            }
            if (e.logical_id == UINT64_MAX) {
                if (first_tomb == INVALID_U32) first_tomb = idx;
                tomb_probes++;
            } else if (e.logical_id == h.logical_id) {
                e = IdMapEntry{h.logical_id, h.page_idx, h.slot_idx, h.generation, h.flags};
                return;
            }
            idx = (idx + 1u) & mask;
        }
        // Table saturated with tombstones (zero 0ULL slots left): compact in-place or grow and retry!
        const uint32_t cur_cap = static_cast<uint32_t>(entries.size());
        rehash(((count + 1u) * 10u >= cur_cap * 6u) ? (cur_cap * 2u) : cur_cap);
        insert(h);
    }

    void erase(uint64_t id) {
        if (id == 0 || entries.empty()) return;
        uint32_t idx = hash64(id) & mask;
        for (uint32_t probe = 0; probe <= mask; ++probe) {
            IdMapEntry& e = entries[idx];
            if (e.logical_id == 0) return;
            if (e.logical_id == id) {
                e.logical_id = UINT64_MAX;
                if (count > 0) count--;
                return;
            }
            idx = (idx + 1u) & mask;
        }
    }
};

// ============================================================================
// 2. VERSIONED NODE REMAP & EXTENSIBLE DIMENSION GROUPS
// ============================================================================
struct NodeRemapRecord {
    uint64_t old_node_logical_id = 0;
    uint64_t new_node_logical_id = 0;
    uint32_t from_geom_version = 0;
    uint32_t to_geom_version = 0;
    double native_time = 0.0;
};

// Extensible geometry group (allows adding new 16D latent coordinate pages at runtime!)
struct DimGroupPage {
    uint32_t group_id = 0;           // 0 = primary 16D embedding, 1+ = acquired extra dim groups
    uint32_t node_page_idx = 0;      // Associated NodePage index
    uint32_t geom_version = 1;
    uint32_t active_dims = DIM_TILE; // Active dims in this group (1..16)
    // SoA layout: [slot][dim] contiguous for SIMD/warp coalescing
    float coords[NODE_PAGE_CAP][DIM_TILE]{};
    float velocity[NODE_PAGE_CAP][DIM_TILE]{}; // Learned geometric displacement/velocity (Seed A)
    float diag_precision[NODE_PAGE_CAP][DIM_TILE]{}; // Learned anisotropic metric precision
};

// ============================================================================
// 3. CONTIGUOUS SoA PAGES (Nodes, Activations, Trajectories, Edges, Cold)
// ============================================================================
struct NodeRefSlot {
    uint64_t act_logical_id = 0;
    uint64_t traj_logical_id = 0;
    uint32_t act_page_idx = INVALID_U32;
    uint32_t act_slot_idx = INVALID_U32;
    uint32_t act_generation = 0;
    float native_time = 0.0f;
};

struct NodePage {
    uint32_t page_idx = 0;
    uint32_t active_count = 0;

    // Identity & lifecycle (SoA)
    uint64_t logical_id[NODE_PAGE_CAP]{};
    uint32_t generation[NODE_PAGE_CAP]{};
    uint32_t segment_id[NODE_PAGE_CAP]{};
    uint32_t geom_version[NODE_PAGE_CAP]{};
    uint64_t remap_target_id[NODE_PAGE_CAP]{}; // Valid when status == MERGED_TOMBSTONE
    uint8_t  status[NODE_PAGE_CAP]{};          // NodeStatusV2
    uint8_t  has_ctx[NODE_PAGE_CAP]{};
    uint8_t  local_dim[NODE_PAGE_CAP]{};       // Active local subspace dims (2..D_LOCAL_TILE)
    uint8_t  dim_group_count[NODE_PAGE_CAP]{}; // Number of DimGroupPages attached (>=1)

    // Prototypes & local predictive heads (SoA)
    float w_x[NODE_PAGE_CAP][D_OBS_V2]{};
    float w_c[NODE_PAGE_CAP][D_CTX_V2]{};
    float embed[NODE_PAGE_CAP][DIM_TILE]{};    // Primary 16D acquired predictive geometry
    float y_proto[NODE_PAGE_CAP][D_OUT_V2]{};
    float y_alt[NODE_PAGE_CAP][D_OUT_V2]{};
    float alt_weight[NODE_PAGE_CAP]{};
    float subspace[NODE_PAGE_CAP][D_LOCAL_TILE][D_OBS_V2]{};
    float subspace_var[NODE_PAGE_CAP][D_LOCAL_TILE]{};
    float W_local[NODE_PAGE_CAP][D_OUT_V2][D_LOCAL_TILE]{};

    // Overlapping fluid region memberships (soft sum-to-1)
    float region_weights[NODE_PAGE_CAP][MAX_REGIONS_V2]{};

    // Bounded hot historical activation reference ring
    NodeRefSlot hist_refs[NODE_PAGE_CAP][NODE_REF_RING]{};
    uint32_t ref_head[NODE_PAGE_CAP]{};
    uint32_t ref_count[NODE_PAGE_CAP]{};

    // Plasticity, metaplasticity, diversity/fatigue, empirical frequency
    float maturity[NODE_PAGE_CAP]{};
    float meta_tag[NODE_PAGE_CAP]{};
    float fatigue[NODE_PAGE_CAP]{};
    float spread_ema[NODE_PAGE_CAP]{};
    float err_ema[NODE_PAGE_CAP]{};
    float residual_consistency[NODE_PAGE_CAP]{};
    float mean_err_vec[NODE_PAGE_CAP][D_OUT_V2]{};
    float mag_ema[NODE_PAGE_CAP]{};
    uint64_t hit_count[NODE_PAGE_CAP]{};
    double first_hit_time[NODE_PAGE_CAP]{};
    double last_hit_time[NODE_PAGE_CAP]{};

    // O(1) per-node outgoing directed edge cache + segment LSH bucket tag
    uint64_t out_edge_ids[NODE_PAGE_CAP][NODE_OUT_EDGE_CAP]{};
    uint32_t out_edge_count[NODE_PAGE_CAP]{};
    uint32_t out_edge_head[NODE_PAGE_CAP]{};
    uint8_t  lsh_bucket[NODE_PAGE_CAP]{}; // 0xFF = unindexed; 0..15 = segment LSH bucket
};
static_assert(sizeof(NodePage) == 166984, "NodePage must remain 166984 bytes (8-byte aligned)");
static_assert(alignof(NodePage) == 8, "NodePage must be 8-byte aligned");

// Completed causal stage bitmask on ActivationPage (enforced by scheduler dependency gate)
enum StageMaskV2 : uint32_t {
    STAGE_NONE            = 0u,
    STAGE_INGESTED        = 1u << 0,
    STAGE_GEOM_DONE       = 1u << 1,
    STAGE_HIST_DONE       = 1u << 2,
    STAGE_PROP_DONE       = 1u << 3,
    STAGE_GROUNDED        = 1u << 4,
    STAGE_PLASTICITY_DONE = 1u << 5
};

// First-class Activation Page (SoA) with explicit causal successor index (NEVER act_id+1!)
struct ActivationPage {
    uint32_t page_idx = 0;
    uint32_t used_count = 0;
    uint8_t  is_imagined_page = 0; // 0 = OBSERVED/INFERRED/ORGAN, 1 = IMAGINED/SPECULATIVE/RETRO

    uint64_t logical_id[ACT_PAGE_CAP]{};
    uint32_t generation[ACT_PAGE_CAP]{};
    uint32_t stage_completed_mask[ACT_PAGE_CAP]{}; // StageMaskV2 bitmask (explicit causal readiness!)
    uint64_t traj_logical_id[ACT_PAGE_CAP]{};
    uint64_t parent_act_id[ACT_PAGE_CAP]{};
    uint64_t alt_parent_act_id[ACT_PAGE_CAP]{}; // Convergence secondary ancestor

    // Explicit directed causal successor index (replaces act_id+1 heuristic!)
    uint64_t causal_succ_ids[ACT_PAGE_CAP][CAUSAL_SUCC_CAP]{};
    uint8_t  causal_succ_count[ACT_PAGE_CAP]{};

    // Immutable historical visit identity (NEVER overwritten on merge/remap!)
    uint64_t orig_node_logical_id[ACT_PAGE_CAP]{};
    uint32_t orig_geom_version[ACT_PAGE_CAP]{};
    uint32_t segment_id[ACT_PAGE_CAP]{};
    uint32_t law_version[ACT_PAGE_CAP]{};
    uint32_t causal_depth[ACT_PAGE_CAP]{};     // Variable depth from trajectory root (Seed B)

    double   native_time[ACT_PAGE_CAP]{};
    uint8_t  provenance[ACT_PAGE_CAP]{};       // ProvenanceV2
    uint8_t  flags[ACT_PAGE_CAP]{};            // bit0=has_in, bit1=has_ctx, bit2=has_out, bit3=interrupted, bit4=reactivated, bit5=revised, bit6=pinned_exc

    float energy[ACT_PAGE_CAP]{};
    float phase_re[ACT_PAGE_CAP]{};
    float phase_im[ACT_PAGE_CAP]{};
    float prob_env[ACT_PAGE_CAP]{};            // Calibrated environmental likelihood (distinct from priority!)
    float uncertainty[ACT_PAGE_CAP]{};
    float priority[ACT_PAGE_CAP]{};            // Native exploration/salience priority
    float consequence_mag[ACT_PAGE_CAP]{};
    float credit_weight[ACT_PAGE_CAP]{};       // Retrospectively revisable (NEVER alters y_outcome!)

    // Continuous latent geometry coordinates at visit (Seed A)
    float z_geom[ACT_PAGE_CAP][DIM_TILE]{};
    float z_pred_next[ACT_PAGE_CAP][DIM_TILE]{}; // Predicted next continuous geometry location!

    float x_obs[ACT_PAGE_CAP][D_OBS_V2]{};
    float c_obs[ACT_PAGE_CAP][D_CTX_V2]{};
    float h_carry[ACT_PAGE_CAP][D_CARRY_V2]{};
    float m_snap[ACT_PAGE_CAP][D_MOD_V2]{};
    float y_pred[ACT_PAGE_CAP][D_OUT_V2]{};
    float y_outcome[ACT_PAGE_CAP][D_OUT_V2]{}; // Immutable once ProvenanceV2::OBSERVED
};

// Compact Cold Summary Page for bounded-RAM archival when hot ActivationPages reclaim
struct ColdSummaryPage {
    uint32_t page_idx = 0;
    uint32_t count = 0;
    uint64_t act_logical_id[COLD_PAGE_CAP]{};
    uint64_t traj_logical_id[COLD_PAGE_CAP]{};
    uint64_t orig_node_logical_id[COLD_PAGE_CAP]{};
    uint32_t orig_geom_version[COLD_PAGE_CAP]{};
    double   native_time[COLD_PAGE_CAP]{};
    uint8_t  provenance[COLD_PAGE_CAP]{};
    float    credit_weight[COLD_PAGE_CAP]{};
    float    consequence_mag[COLD_PAGE_CAP]{};
    float    z_geom[COLD_PAGE_CAP][DIM_TILE]{};
    float    m_snap[COLD_PAGE_CAP][D_MOD_V2]{};
    float    y_outcome[COLD_PAGE_CAP][D_OUT_V2]{};
};

// Living Trajectory Page (SoA) — supports variable-depth histories, weak speculative forks,
// independent cadences, convergence integration, and shared immutable ancestry!
struct TrajectoryPage {
    uint32_t page_idx = 0;
    uint32_t active_count = 0;

    uint64_t logical_id[TRAJ_PAGE_CAP]{};
    uint32_t generation[TRAJ_PAGE_CAP]{};
    uint64_t root_act_id[TRAJ_PAGE_CAP]{};
    uint64_t head_act_id[TRAJ_PAGE_CAP]{};
    uint64_t branched_from_act_id[TRAJ_PAGE_CAP]{};   // Shared immutable ancestry (zero path copy!)
    uint64_t parent_traj_id[TRAJ_PAGE_CAP]{};
    uint64_t converged_into_traj_id[TRAJ_PAGE_CAP]{};
    uint32_t primary_region_id[TRAJ_PAGE_CAP]{};
    uint32_t primary_segment_id[TRAJ_PAGE_CAP]{};

    uint8_t  status[TRAJ_PAGE_CAP]{};                 // TrajectoryStatusV2
    uint32_t length[TRAJ_PAGE_CAP]{};                 // Dynamic, unbounded by K=3 or 16!
    uint32_t horizon_depth[TRAJ_PAGE_CAP]{};          // Current speculative rollout depth
    uint32_t max_horizon_budget[TRAJ_PAGE_CAP]{};     // Adaptive per-trajectory horizon budget (Seed B)
    uint32_t revision_count[TRAJ_PAGE_CAP]{};
    uint32_t fork_children_count[TRAJ_PAGE_CAP]{};

    double   created_time[TRAJ_PAGE_CAP]{};
    double   last_active_time[TRAJ_PAGE_CAP]{};
    double   next_ready_time[TRAJ_PAGE_CAP]{};        // Independent native cadence scheduling!

    // Distinct probability, activity energy, priority, eligibility & temporal decay (Seed B & D)
    float prob_env[TRAJ_PAGE_CAP]{};                  // Environmental likelihood P(traj|evidence)
    float energy[TRAJ_PAGE_CAP]{};                    // Activity energy (low for weak forks)
    float priority[TRAJ_PAGE_CAP]{};                  // Native exploration/salience priority
    float eligibility[TRAJ_PAGE_CAP]{};               // Credit eligibility trace
    float cadence_scale[TRAJ_PAGE_CAP]{};             // Update frequency multiplier (weak forks slower)
    float temporal_tau[TRAJ_PAGE_CAP]{};              // Learned/modulated exp(-dt/tau) scale
    float depth_lambda[TRAJ_PAGE_CAP]{};              // Learned/modulated exp(-depth/lambda) scale
    float uncertainty[TRAJ_PAGE_CAP]{};
    float cumulative_surprise[TRAJ_PAGE_CAP]{};
    float expected_info_gain[TRAJ_PAGE_CAP]{};

    // Continuous head geometry state + carried context + modulation summary
    float z_head[TRAJ_PAGE_CAP][DIM_TILE]{};
    float z_vel[TRAJ_PAGE_CAP][DIM_TILE]{};           // Momentum/velocity in acquired geometry (Seed A)
    float carried_ctx[TRAJ_PAGE_CAP][D_CARRY_V2]{};
    float mod_summary[TRAJ_PAGE_CAP][D_MOD_V2]{};
    float last_y_pred[TRAJ_PAGE_CAP][D_OUT_V2]{};
};

// Directed Edge Page (SoA) — A->B is strictly distinct from B->A!
struct EdgePage {
    uint32_t page_idx = 0;
    uint32_t active_count = 0;

    uint64_t logical_id[EDGE_PAGE_CAP]{};
    uint32_t generation[EDGE_PAGE_CAP]{};
    uint64_t src_node_id[EDGE_PAGE_CAP]{};
    uint64_t dst_node_id[EDGE_PAGE_CAP]{};
    uint32_t src_segment_id[EDGE_PAGE_CAP]{};
    uint32_t dst_segment_id[EDGE_PAGE_CAP]{};
    uint8_t  active[EDGE_PAGE_CAP]{};
    uint8_t  kind[EDGE_PAGE_CAP]{};       // EdgeKindV2
    float    weight[EDGE_PAGE_CAP]{};
    float    eligibility[EDGE_PAGE_CAP]{};
    float    usage_ema[EDGE_PAGE_CAP]{};
    float    delta_z[EDGE_PAGE_CAP][DIM_TILE]{}; // Learned directed displacement in geometry!
    uint32_t age[EDGE_PAGE_CAP]{};
};

// Evidence-bound pending prediction (Review 1 §3 & Review 3 P0 #4)
// Strictly one-shot, correlation-checked, acceptance-windowed, and immutable once grounded!
struct PendingPrediction {
    uint8_t  valid = 0;
    uint8_t  consumed = 0;             // One-shot consumption flag (never double-bound!)
    uint8_t  is_same_event = 0;        // 1 = same-event supervised obs, 0 = delayed outcome
    uint8_t  provenance = 0;           // ProvenanceV2 (IMAGINED/SPECULATIVE never train as OBSERVED truth!)
    uint8_t  pred_committed = 0;       // 1 = final prediction committed after HIST_ATTN_DEREF (ready to ground)
    uint8_t  learning_pending = 0;     // 1 = grounded/consumed, awaiting OP_PLASTICITY_GEOM_UPD handoff
    uint8_t  pad_pp[2]{};
    uint64_t event_correlation_id = 0; // Explicit sensory/causal event correlation token
    uint64_t pred_act_id = 0;
    uint64_t traj_id = 0;
    uint64_t target_node_id = 0;
    double   created_time = 0.0;
    double   expected_time = 0.0;
    double   accept_window = 2.0;      // Explicit temporal acceptance window |t_obs - expected_time| <= window
    uint32_t horizon_step = 1;
    float    prob_env = 0.5f;
    float    uncertainty = 0.5f;
    float    z_pred[DIM_TILE]{};
    float    y_pred[D_OUT_V2]{};
    float    c_ctx[D_CTX_V2]{};
};

// ============================================================================
// 4. OVERLAPPING FLUID REGIONS, PHYSICAL SEGMENTS, SLOW MANIFOLD & ORGANS
// ============================================================================
struct RegionV2 {
    uint32_t region_id = 0;
    float    law_mix[NUM_LAWS_V2]{};
    float    law_logits[NUM_LAWS_V2]{};
    uint32_t enabled_law_mask = 0x3Fu; // Bitmask for Vivarium enable/disable per law
    float    hyst_accum = 0.0f;
    uint8_t  investigator_fixed = 0;   // Explicitly separates lab control vs native learning
    uint32_t freeze_mask = FREEZE_NONE;

    // Three strictly separate temporal controls (Review 1 §4):
    float omega_phase = 1.0f;          // Phase oscillator rotation frequency
    float cadence_rate = 1.0f;         // Native runnable execution cadence (frontier readiness)
    float tau_sens = 1.0f;             // Sensory integration time constant

    float lr_scale = 1.0f;
    float history_influence = 1.0f;    // Vivarium-adjustable historical attention weight
    float temporal_decay_tau = 20.0f;  // Regional exp(-dt/tau) scale
    float mod_local[D_MOD_V2]{};       // Directly conditions retrieval, prediction, priority & plasticity
    float ambient_state[D_CARRY_V2]{};
    float phase_re = 1.0f;
    float phase_im = 0.0f;
    float err_ema = 0.0f;
    uint64_t op_count = 0;
};

struct SegmentMessageV2 {
    uint8_t  valid = 0;
    uint32_t src_seg = 0;
    uint32_t dst_seg = 0;
    uint64_t src_act_id = 0;
    uint64_t target_traj_id = 0;
    double   delivery_time = 0.0;
    float    weight = 0.0f;
    float    priority = 0.0f;
    float    phase_re = 1.0f;
    float    phase_im = 0.0f;
    float    z_hint[DIM_TILE]{};
    float    payload[D_CARRY_V2]{};
};

struct PhysicalSegmentV2 {
    uint32_t seg_id = 0;
    uint32_t active_node_count = 0;
    uint32_t local_node_pages[8]{};     // Segment-owned node pages (no global node scan!)
    uint32_t local_page_count = 0;
    uint32_t neighbor_segs[8]{};        // Sparse associative neighbor segments
    uint32_t neighbor_seg_count = 0;
    float    centroid_geom[DIM_TILE]{}; // Coarse segment routing centroid in acquired geometry
    float    activity_energy = 0.0f;
    float    inbox_energy = 0.0f;
    float    inbox_accum[D_CARRY_V2]{};
    double   last_active_time = 0.0;

    // Learned-geometry 4-bit LSH index (O(1) multi-probe spatial lookup)
    float    lsh_planes[SEG_LSH_BITS][DIM_TILE]{};
    uint32_t lsh_buckets[SEG_LSH_BUCKETS][SEG_BUCKET_CAP]{};
    uint8_t  lsh_bucket_count[SEG_LSH_BUCKETS]{};
    uint32_t lsh_overflow_mask = 0;
    uint32_t lsh_version = 1;
};
static_assert(sizeof(PhysicalSegmentV2) == 1016, "PhysicalSegmentV2 must remain 1016 bytes (8-byte aligned)");
static_assert(alignof(PhysicalSegmentV2) == 8, "PhysicalSegmentV2 must be 8-byte aligned");

struct SlowManifoldV2 {
    float V[SLOW_RANK_V2][D_OBS_V2]{};
    float W[SLOW_RANK_V2][D_CTX_V2]{};
    float U[D_OUT_V2][SLOW_RANK_V2]{};
    float b[D_OUT_V2]{};
    float mV[SLOW_RANK_V2][D_OBS_V2]{}, vV[SLOW_RANK_V2][D_OBS_V2]{};
    float mW[SLOW_RANK_V2][D_CTX_V2]{}, vW[SLOW_RANK_V2][D_CTX_V2]{};
    float mU[D_OUT_V2][SLOW_RANK_V2]{}, vU[D_OUT_V2][SLOW_RANK_V2]{};
    float mb[D_OUT_V2]{}, vb[D_OUT_V2]{};
    uint64_t step_count = 0;
    float maturity = 0.0f;
};

struct OrganPortV2 {
    uint8_t  attached = 0;
    uint32_t port_id = 0;
    uint8_t  role = 0;                 // OrganRoleV2
    char     name[32]{};
    uint32_t version = 1;
    float    trust_evidence = 0.5f;
    float    trust_weight = 0.5f;
    float    expr_threshold = 0.62f;
    float    expr_habituation = 0.0f;
    uint64_t emit_count = 0;
    uint64_t quiet_ticks = 0;
    uint64_t consult_count = 0;
    float    align_gain[D_OBS_V2]{};
    float    last_proposal[D_OUT_V2]{};
    uint8_t  proposal_pending = 0;
    double   proposal_time = 0.0;
};

// ============================================================================
// 5. RESOURCE BUDGETS, QUEUE ACCOUNTING & LIVE TELEMETRY COUNTERS
// ============================================================================
struct ResourceBudget {
    uint32_t max_node_pages = 8;       // Default 512 nodes; runtime-extensible on checkpoint migration!
    uint32_t max_act_pages = 32;       // Default 8,192 hot activations
    uint32_t max_traj_pages = 8;       // Default 512 concurrent trajectories/weak forks
    uint32_t max_edge_pages = 16;      // Default 4,096 directed edges
    uint32_t max_cold_pages = 32;      // Default 8,192 cold summaries
    uint32_t max_dim_group_pages = 16; // Extra acquired 16D geometry groups
    uint32_t max_frontier_items = 1024;
    uint32_t max_pending_preds = 256;
    uint32_t max_seg_messages = 512;
    uint32_t max_morpho_proposals = 256;
    uint32_t max_weak_forks_per_traj = 3;
    uint32_t max_horizon_cap = 12;     // Upper safety cap on variable horizon depth
};

struct AccountingStats {
    uint64_t total_ops_executed = 0;
    uint64_t batches_dispatched = 0;
    uint64_t frontier_enqueued = 0;
    uint64_t frontier_overflow_dropped = 0;
    uint64_t frontier_expired = 0;
    uint64_t seg_msgs_sent = 0;
    uint64_t seg_msgs_delivered = 0;
    uint64_t seg_msgs_dropped = 0;
    uint64_t hot_acts_reclaimed = 0;
    uint64_t cold_summaries_written = 0;
    uint64_t morpho_proposals_emitted = 0;
    uint64_t morpho_proposals_committed = 0;
    uint64_t morpho_proposals_dropped = 0;
    uint64_t weak_forks_spawned = 0;
    uint64_t weak_forks_promoted = 0;
    uint64_t weak_forks_expired = 0;
    uint64_t retro_revisions = 0;
    uint64_t retro_branches_spawned = 0;
    uint64_t cross_traj_factors_used = 0;
    uint64_t geom_gap_growth_triggers = 0;
    uint64_t splits = 0;
    uint64_t merges = 0;
    uint64_t prunes = 0;
    uint64_t dim_expansions = 0;
    uint64_t host_to_device_bytes = 0;
    uint64_t device_to_host_bytes = 0;
    uint64_t pending_preds_expired = 0;
    uint64_t pending_preds_bound = 0;
    uint64_t cold_summary_hits = 0;
    uint64_t convergence_events = 0;
};

struct ContinuumConfigV2 {
    uint32_t k_active_segments = 4;
    uint32_t k_spatial_neighbors = 6;
    uint32_t k_deref_trajectories = 4; // Max external trajectories dereferenced per head (Seed C)
    float    spatial_sigma = 0.55f;
    float    geom_unrepresented_thresh = 0.75f; // Distance beyond which latent gap stimulates growth (Seed A)
    float    weak_fork_energy = 0.25f;
    float    weak_fork_cadence = 0.35f;
    float    weak_fork_promote_thresh = 0.65f;
    float    weak_fork_expire_thresh = 0.04f;
    float    retro_error_thresh = 0.48f;
    uint32_t retro_max_depth = 6;
    float    history_influence_scale = 1.0f;
    float    temporal_decay_scale = 1.0f;
    float    branch_budget_scale = 1.0f;
    float    global_mod_override = 1.0f;
    float    quiet_consol_lr = 0.010f;
    uint32_t global_freeze_mask = FREEZE_NONE;
    uint8_t  deterministic_reduction = 1; // 1 = deterministic slot-ordered commit, 0 = fast atomic
    uint8_t  pad_cfg[3]{};
    float    mag_mean = 0.0f;
    float    mag_std = 0.5f;
};
static_assert(sizeof(ContinuumConfigV2) == 80, "ContinuumConfigV2 must remain 80 bytes");

// ============================================================================
// 6. COMPACT DEVICE TELEMETRY & TYPED CONTROL DELTA CONTRACTS (ZERO FULL SYNC)
// ============================================================================
struct RegionSummaryV2 {
    uint32_t region_id = 0;
    uint32_t enabled_law_mask = 0x3Fu;
    uint64_t op_count = 0;
    float    err_ema = 0.0f;
    float    cadence_rate = 1.0f;
    float    law_mix[NUM_LAWS_V2]{};
    float    mod_local[D_MOD_V2]{};
};
static_assert(sizeof(RegionSummaryV2) == 72, "RegionSummaryV2 must be 72 bytes");
static_assert(alignof(RegionSummaryV2) == 8, "RegionSummaryV2 must be 8-byte aligned");

struct TrajDigestV2 {
    uint64_t traj_logical_id = 0;
    uint64_t parent_traj_id = 0;
    uint64_t branched_from_act_id = 0;
    uint64_t converged_into_traj_id = 0;
    uint32_t length = 0;
    uint32_t horizon_depth = 0;
    uint32_t primary_region_id = 0;
    uint8_t  status = 0;
    uint8_t  pad_td[3]{};
    float    prob_env = 0.0f;
    float    energy = 0.0f;
    float    priority = 0.0f;
    float    uncertainty = 0.0f;
};
static_assert(sizeof(TrajDigestV2) == 64, "TrajDigestV2 must be 64 bytes");
static_assert(alignof(TrajDigestV2) == 8, "TrajDigestV2 must be 8-byte aligned");

struct CompactSummaryV2 {
    double   native_time = 0.0;
    uint64_t total_ops_executed = 0;
    uint64_t batches_dispatched = 0;
    uint64_t frontier_enqueued = 0;
    uint64_t frontier_overflow_dropped = 0;
    uint64_t frontier_expired = 0;
    uint64_t hot_acts_reclaimed = 0;
    uint64_t cold_summaries_written = 0;
    uint64_t morpho_proposals_emitted = 0;
    uint64_t morpho_proposals_committed = 0;
    uint64_t morpho_proposals_dropped = 0;
    uint64_t weak_forks_spawned = 0;
    uint64_t weak_forks_promoted = 0;
    uint64_t weak_forks_expired = 0;
    uint64_t retro_revisions = 0;
    uint64_t convergence_events = 0;

    uint32_t geom_version = 1;
    uint32_t law_version = 1;
    uint32_t active_region_count = 0;
    uint32_t active_segment_count = 0;
    uint32_t active_nodes = 0;
    uint32_t tentative_nodes = 0;
    uint32_t dormant_nodes = 0;
    uint32_t tombstone_nodes = 0;
    uint32_t protected_exception_nodes = 0;
    uint32_t grounded_activations = 0;
    uint32_t imagined_activations = 0;
    uint32_t active_trajectories = 0;
    uint32_t weak_speculative_trajectories = 0;
    uint32_t dormant_trajectories = 0;
    uint32_t converged_trajectories = 0;
    uint32_t dead_end_trajectories = 0;
    uint32_t active_edges = 0;
    uint32_t cold_summaries = 0;
    uint32_t frontier_size = 0;
    uint32_t open_pending_preds = 0;
    uint32_t pending_seg_messages = 0;
    uint32_t overflow_proposals_pending = 0;
    uint32_t top_traj_count = 0;
    uint32_t slow_manifold_steps = 0;
    float    mean_traj_energy = 0.0f;
    float    mean_traj_prob_env = 0.0f;
    float    mean_traj_uncertainty = 0.0f;
    float    slow_manifold_maturity = 0.0f;
    uint32_t splits = 0;
    uint32_t merges = 0;
    uint32_t prunes = 0;
    uint32_t dim_expansions = 0;

    RegionSummaryV2 regions[MAX_REGIONS_V2]{};
    TrajDigestV2    top_trajs[COMPACT_TRAJ_DIGEST_CAP]{};
};
static_assert(sizeof(CompactSummaryV2) == 1856, "CompactSummaryV2 must be 1856 bytes");
static_assert(alignof(CompactSummaryV2) == 8, "CompactSummaryV2 must be 8-byte aligned");

enum ControlApplyMask : uint32_t {
    CTRL_NONE           = 0u,
    CTRL_GLOBAL_FREEZE  = 1u << 0,
    CTRL_GLOBAL_MOD     = 1u << 1,
    CTRL_HISTORY_SCALE  = 1u << 2,
    CTRL_TEMPORAL_SCALE = 1u << 3,
    CTRL_BRANCH_SCALE   = 1u << 4,
    CTRL_QUIET_LR       = 1u << 5,
    CTRL_MAG_STATS      = 1u << 6,
    CTRL_DET_REDUCTION  = 1u << 7,
    CTRL_REGION_PATCHES = 1u << 8
};

enum RegionPatchMask : uint32_t {
    RPATCH_NONE               = 0u,
    RPATCH_FREEZE_MASK        = 1u << 0,
    RPATCH_ENABLED_LAW_MASK   = 1u << 1,
    RPATCH_INVESTIGATOR_FIXED = 1u << 2,
    RPATCH_OMEGA_PHASE        = 1u << 3,
    RPATCH_CADENCE_RATE       = 1u << 4,
    RPATCH_TAU_SENS           = 1u << 5,
    RPATCH_LR_SCALE           = 1u << 6,
    RPATCH_HISTORY_INFLUENCE  = 1u << 7,
    RPATCH_TEMPORAL_DECAY_TAU = 1u << 8,
    RPATCH_LAW_MIX            = 1u << 9,
    RPATCH_MOD_LOCAL          = 1u << 10
};

struct RegionControlPatch {
    uint32_t field_mask = RPATCH_NONE;
    uint32_t freeze_mask = FREEZE_NONE;
    uint32_t enabled_law_mask = 0x3Fu;
    uint8_t  region_id = 0;
    uint8_t  investigator_fixed = 0;
    uint16_t pad_rcp = 0;
    float    omega_phase = 1.0f;
    float    cadence_rate = 1.0f;
    float    tau_sens = 1.0f;
    float    lr_scale = 1.0f;
    float    history_influence = 1.0f;
    float    temporal_decay_tau = 20.0f;
    float    law_mix[NUM_LAWS_V2]{};
    float    mod_local[D_MOD_V2]{};
};
static_assert(sizeof(RegionControlPatch) == 88, "RegionControlPatch must be 88 bytes");

struct ControlDeltaPacket {
    uint64_t sequence_id = 0;
    double   native_time_override = -1.0;
    uint32_t apply_mask = CTRL_NONE;
    uint32_t global_freeze_mask = FREEZE_NONE;
    uint32_t region_patch_count = 0;
    uint8_t  deterministic_reduction = 1;
    uint8_t  pad_cdp[3]{};
    float    global_mod_override = 1.0f;
    float    history_influence_scale = 1.0f;
    float    temporal_decay_scale = 1.0f;
    float    branch_budget_scale = 1.0f;
    float    quiet_consol_lr = 0.010f;
    float    mag_mean = 0.0f;
    float    mag_std = 0.5f;
    float    spatial_sigma = 0.55f;
    float    geom_unrepresented_thresh = 0.75f;
    float    weak_fork_energy = 0.25f;
    float    weak_fork_cadence = 0.35f;
    float    weak_fork_promote_thresh = 0.65f;
    float    weak_fork_expire_thresh = 0.04f;
    float    retro_error_thresh = 0.48f;
    uint32_t retro_max_depth = 6;
    uint32_t reserved_u32 = 0;
    RegionControlPatch region_patches[4]{};
};
static_assert(sizeof(ControlDeltaPacket) == 448, "ControlDeltaPacket must be 448 bytes");
static_assert(alignof(ControlDeltaPacket) == 8, "ControlDeltaPacket must be 8-byte aligned");

} // namespace so19::continuum::v2
