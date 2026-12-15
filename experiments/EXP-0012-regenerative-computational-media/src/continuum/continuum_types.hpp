#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore Unified Native Medium Contract (v1.0)
// ============================================================================
// ONE compositional, extensible, heterogeneous computational medium in which
// all major architectural concepts coexist, share state semantics, and
// causally interact inside a single continuing individual.
//
// Shared Primitives:
//   - Activation (first-class causal event entity with carried history & modulation)
//   - Trajectory (living branching/converging/interruptible causal DAG)
//   - FutureBranch (multi-horizon coherent future continuations; P != priority)
//   - Node (dynamic morphogenetic unit, acquired embedding geometry, local dim,
//           bounded historical reference ring, surprise-reversible metaplasticity)
//   - NodeRemap (versioned split/merge tombstone remap preserving history)
//   - Edge (sparse structural, cross-segment, consolidated, inhibitory links)
//   - Region (overlapping fluid regions with heterogeneous local laws & tempo)
//   - PhysicalSegment (hardware-localized L1/L2/GPU-friendly cache segment)
//   - SlowManifold (complementary low-rank conditional consolidation)
//   - OrganPort (replaceable sensory, associative, expressive interfaces)
// ============================================================================

#include "so19_morpho_world.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace so19::continuum {

// Core compile-time capacities (bounded, cache-friendly, zero unbounded leaks)
static constexpr int D_EMBED = 16;          // Acquired predictive embedding dimension
static constexpr int D_CARRY = 16;          // Carried trajectory context dimension
static constexpr int D_MOD = 6;             // Multidimensional modulation vector
static constexpr int D_LOCAL_MAX = 6;       // Max adaptive local subspace dim per node
static constexpr int K_HORIZONS = 3;        // Multi-horizon future prediction depth (h+1, h+2, h+3)
static constexpr int K_BRANCHES = 3;        // Coherent alternative future branches per trajectory

static constexpr int MAX_ACTIVATIONS = 4096; // Bounded SoA activation slab (3584 obs/inf + 512 imagined/retro)
static constexpr int OBS_ACT_LIMIT = 3584;   // Imagined/retrospective events NEVER overwrite [0..3583]
static constexpr int MAX_TRAJECTORIES = 256;
static constexpr int MAX_NODES = 192;
static constexpr int MAX_NODE_REFS = 32;     // Bounded historical activation handles per node
static constexpr int MAX_EDGES = 1024;
static constexpr int MAX_REGIONS = 4;        // Overlapping fluid regions
static constexpr int NUM_LAWS = 5;           // Heterogeneous local dynamical laws
static constexpr int MAX_SEGMENTS = 16;      // Hardware-localized physical segments
static constexpr int SEG_MSG_CAP = 128;      // Bounded async cross-segment message queue
static constexpr int MAX_EXCEPTIONS = 64;    // Protected rare high-significance exceptions
static constexpr int MAX_ORGANS = 6;         // Extensible replaceable organ ports
static constexpr int SLOW_RANK = 24;         // Complementary slow bilinear manifold rank

// Modulation dimensions (functional computational roles, NOT subjective feelings)
enum ModDim : int {
    MOD_SURPRISE = 0,       // Prediction error / unexpectedness
    MOD_NOVELTY = 1,        // Representational distance / unfamiliarity
    MOD_SALIENCE = 2,       // Consequence magnitude / urgency (distinct from probability!)
    MOD_CONSOL_DRIVE = 3,   // Endogenous consolidation / quiet integration drive
    MOD_UNCERTAINTY = 4,    // Epistemic / multimodal ambiguity
    MOD_HABITUATION = 5     // Local fatigue / anti-rumination / anti-attractor damping
};

// Epistemic provenance (observed evidence is NEVER overwritten by imagination)
enum class Provenance : uint8_t {
    OBSERVED = 0,
    INFERRED = 1,
    RECALLED = 2,
    IMAGINED_FUTURE = 3,
    RETROSPECTIVE_REVISION = 4,
    ORGAN_PROPOSAL = 5
};

// Heterogeneous local computational laws (selectable/blendable per overlapping region)
enum LocalLaw : int {
    LAW_FAST_SENS = 0,      // Decoupled sensory integration (tau_sens independent of omega)
    LAW_PHASE_BIND = 1,     // Complex phase-multiplexed working memory (z = r*e^{i*theta})
    LAW_PRED_CODE = 2,      // Negative-feedback predictive coding energy refinement
    LAW_CONSOL_SLOW = 3,    // Complementary slow structural consolidation & compression
    LAW_RETRO_CREDIT = 4    // Backward likelihood / retrospective credit & branching
};

enum class TrajectoryStatus : uint8_t {
    EMPTY = 0,
    ACTIVE = 1,
    INTERRUPTED = 2,        // Suspended by higher-salience event; can be reactivated!
    CONVERGED = 3,          // Merged into a convergent activation
    DORMANT = 4,
    CONSOLIDATED = 5,
    DEAD_END = 6            // Triggered retrospective revision
};

enum class NodeStatus : uint8_t {
    UNUSED = 0,
    TENTATIVE_SHADOW = 1,   // Weakly gated; matures only on verified predictive gain
    ACTIVE = 2,
    DORMANT = 3,            // Hibernated/pruned reversibly
    PROTECTED_EXCEPTION = 4,// Rare high-significance exception (adapts centroid, protects outcome)
    MERGED_TOMBSTONE = 5    // Merged into remap_target; preserves historical Activation refs!
};

enum class EdgeKind : uint8_t {
    STRUCTURAL = 0,
    CROSS_SEGMENT_SPARSE = 1,
    CONSOLIDATED_SHORTCUT = 2,
    INHIBITORY_COMPETITION = 3
};

enum class OrganRole : uint8_t {
    NONE = 0,
    SENSORY = 1,
    ASSOCIATIVE = 2,
    EXPRESSIVE = 3
};

// ============================================================================
// 1. FIRST-CLASS ACTIVATION (Causal Event Entity)
// ============================================================================
struct Activation {
    uint64_t act_id = 0;                 // Monotonic unique activation ID (0 = empty)
    uint64_t traj_id = 0;                // Owning trajectory ID
    uint64_t parent_act_id = 0;          // Primary causal predecessor
    uint64_t alt_parent_act_id = 0;      // Secondary predecessor (for trajectory CONVERGENCE!)
    uint64_t tick = 0;
    double phys_time = 0.0;

    uint32_t node_id = 0;                // Participating node (resolved via NodeRemap if merged)
    uint32_t segment_id = 0;             // Physical segment where activation occurred
    uint32_t law_version = 1;
    uint32_t geom_version = 1;

    Provenance provenance = Provenance::OBSERVED;
    bool has_input = false;
    bool has_ctx = false;
    bool has_outcome = false;
    bool interrupted = false;
    bool reactivated = false;
    bool revised = false;

    float energy = 0.0f;                 // Activation magnitude
    float phase_re = 1.0f;               // Complex phase real part (phase multiplexing)
    float phase_im = 0.0f;               // Complex phase imag part
    float uncertainty = 0.0f;
    float priority = 0.0f;
    float consequence_mag = 0.0f;
    float credit_weight = 1.0f;          // Adjusted by retrospective revision (NEVER rewrites y_obs!)

    std::array<float, D_OBS> x_obs{};
    std::array<float, D_CTX> c_obs{};
    std::array<float, D_CARRY> h_carry{};// Carried contextual trajectory state
    std::array<float, D_MOD> m_snap{};   // Historical modulation snapshot at visit
    std::array<float, D_OUT> y_pred{};   // What was predicted at this activation
    std::array<float, D_OUT> y_outcome{};// Grounded observed outcome (immutable once OBSERVED)
};

// ============================================================================
// 2. MULTI-HORIZON FUTURE BRANCH & LIVING TRAJECTORY
// ============================================================================
struct FutureBranch {
    bool valid = false;
    bool is_dead_end = false;
    float prob = 0.0f;                   // Calibrated environmental probability P(branch|evidence)
    float priority = 0.0f;               // Separate internal exploration priority (P != priority!)
    std::array<uint32_t, K_HORIZONS> node_path{};
    std::array<std::array<float, D_OUT>, K_HORIZONS> y_horizons{}; // h+1, h+2, h+3
};

struct Trajectory {
    uint64_t traj_id = 0;
    uint64_t root_act_id = 0;
    uint64_t head_act_id = 0;
    uint64_t branched_from_act_id = 0;   // Non-zero when branched from an earlier configuration
    uint64_t converged_into_traj_id = 0; // Non-zero when converged into another trajectory
    uint64_t created_tick = 0;
    uint64_t last_active_tick = 0;
    uint32_t length = 0;
    uint32_t revision_count = 0;
    TrajectoryStatus status = TrajectoryStatus::EMPTY;

    std::array<float, D_CARRY> carried_ctx{};
    std::array<float, D_MOD> mod_summary{};
    float cumulative_surprise = 0.0f;
    float reactivation_score = 0.0f;
    std::array<FutureBranch, K_BRANCHES> future_branches{};
};

// ============================================================================
// 3. MORPHOGENETIC NODE, VERSIONED REMAP & DYNAMIC EDGE
// ============================================================================
struct NodeRefEntry {
    uint64_t act_id = 0;
    uint64_t traj_id = 0;
    uint32_t slab_slot = 0;
    uint64_t tick = 0;
};

struct NodeRemap {
    uint32_t old_node_id = 0;
    uint32_t new_node_id = 0;
    uint32_t from_geom_version = 0;
    uint32_t to_geom_version = 0;
    uint64_t tick = 0;
};

struct Node {
    uint32_t node_id = 0;
    uint32_t segment_id = 0;             // Physical cache-resident segment
    uint32_t geom_version = 1;
    uint32_t remap_target = 0;           // Valid when status == MERGED_TOMBSTONE
    NodeStatus status = NodeStatus::UNUSED;

    // Sensory & contextual prototypes + acquired predictive embedding geometry
    std::array<float, D_OBS> w_x{};
    std::array<float, D_CTX> w_c{};
    std::array<float, D_EMBED> embed{};  // Dynamically developing multidimensional geometry!
    bool has_ctx = false;

    // Adaptive local dimensionality (2..D_LOCAL_MAX via online Oja subspace)
    int local_dim = 2;
    std::array<std::array<float, D_OBS>, D_LOCAL_MAX> subspace{};
    std::array<float, D_LOCAL_MAX> subspace_var{};

    // Local contextual predictor & bimodal secondary outcome tracker
    std::array<float, D_OUT> y_proto{};
    std::array<float, D_OUT> y_alt{};    // Secondary mode for bimodal ambiguity / split detection
    float alt_weight = 0.0f;
    std::array<std::array<float, D_LOCAL_MAX>, D_OUT> W_local{};

    // Overlapping fluid region memberships (soft sum-to-1 weights)
    std::array<float, MAX_REGIONS> region_weights{};

    // Bounded historical activation reference ring (NO global history scan!)
    std::array<NodeRefEntry, MAX_NODE_REFS> hist_refs{};
    uint32_t ref_head = 0;
    uint32_t ref_count = 0;

    // Maturation, metaplasticity, diversity/fatigue, frequency & error stats
    float maturity = 0.0f;               // Shadow -> Active maturation in [0, 1]
    float meta_tag = 0.0f;               // Surprise-reversible metaplastic consolidation tag
    float fatigue = 0.0f;                // Local habituation / anti-attractor damping
    float spread_ema = 0.20f;            // Adaptive local manifold spread
    float err_ema = 0.0f;                // Running prediction error
    float residual_consistency = 0.0f;   // Reducible vs irreducible noise discriminator
    std::array<float, D_OUT> mean_err_vec{};
    float mag_ema = 1.0f;
    uint64_t hit_count = 0;
    uint64_t first_hit_tick = 0;
    uint64_t last_hit_tick = 0;
};

struct Edge {
    bool active = false;
    uint32_t src_node = 0;
    uint32_t dst_node = 0;
    EdgeKind kind = EdgeKind::STRUCTURAL;
    float weight = 0.0f;
    float eligibility = 0.0f;
    float usage_ema = 0.0f;
    uint32_t age = 0;
};

// ============================================================================
// 4. OVERLAPPING FLUID REGION & HARDWARE-LOCALIZED PHYSICAL SEGMENT
// ============================================================================
struct Region {
    uint32_t region_id = 0;
    std::array<float, NUM_LAWS> law_mix{};      // Soft mixture over L0..L4
    std::array<float, NUM_LAWS> law_logits{};   // Native learned logits (when !investigator_fixed)
    float hyst_accum = 0.0f;                    // Transition hysteresis
    bool investigator_fixed = false;            // Explicitly distinguishes lab switch vs native learning!
    bool plasticity_frozen = false;
    bool morphology_frozen = false;

    float omega = 1.0f;                         // Regional computational tempo (decoupled from tau_sens!)
    float tau_sens = 1.0f;                      // Sensory integration time constant
    float lr_scale = 1.0f;
    std::array<float, D_MOD> mod_local{};       // Regional modulation state
    std::array<float, D_CARRY> ambient_state{}; // Ambient ongoing regional activity
    float phase_re = 1.0f;                      // Regional phase oscillator
    float phase_im = 0.0f;
    float err_ema = 0.0f;
    uint64_t update_count = 0;
};

struct SegmentMessage {
    bool valid = false;
    uint32_t src_seg = 0;
    uint32_t dst_seg = 0;
    uint64_t act_id = 0;
    uint64_t delivery_tick = 0;
    float weight = 0.0f;
    float phase_re = 1.0f;
    float phase_im = 0.0f;
    std::array<float, D_CARRY> payload{};
};

struct PhysicalSegment {
    uint32_t seg_id = 0;
    uint32_t active_node_count = 0;
    float activity_energy = 0.0f;
    float last_active_score = 0.0f;
    uint64_t last_active_tick = 0;
    std::array<float, D_EMBED> centroid{};      // Coarse segment routing centroid (O(N_SEG) routing)
    std::array<float, D_CARRY> inbox_accum{};   // Delivered sparse cross-segment messages
    float inbox_energy = 0.0f;
};

// ============================================================================
// 5. COMPLEMENTARY SLOW BILINEAR MANIFOLD & EXCEPTION BANK
// ============================================================================
struct SlowManifold {
    std::array<std::array<float, D_OBS>, SLOW_RANK> V{};
    std::array<std::array<float, D_CTX>, SLOW_RANK> W{};
    std::array<std::array<float, SLOW_RANK>, D_OUT> U{};
    std::array<float, D_OUT> b{};
    // Adam first/second moments (serialized for 0.0 parity)
    std::array<std::array<float, D_OBS>, SLOW_RANK> mV{}, vV{};
    std::array<std::array<float, D_CTX>, SLOW_RANK> mW{}, vW{};
    std::array<std::array<float, SLOW_RANK>, D_OUT> mU{}, vU{};
    std::array<float, D_OUT> mb{}, vb{};
    uint64_t step_count = 0;
    float maturity = 0.0f;
};

struct ExceptionEntry {
    bool valid = false;
    uint32_t node_id = 0;
    std::array<float, D_OBS> x_proto{};
    std::array<float, D_CTX> c_proto{};
    std::array<float, D_OUT> y_outcome{};
    float spread_ema = 0.18f;
    float mag_ema = 1.0f;
    uint64_t hit_count = 0;
    uint64_t first_tick = 0;
    uint64_t last_tick = 0;
};

// ============================================================================
// 6. EXTENSIBLE REPLACEABLE ORGAN PORT (Sensory / Associative / Expressive)
// ============================================================================
struct OrganPort {
    bool attached = false;
    uint32_t port_id = 0;
    OrganRole role = OrganRole::NONE;
    char name[32]{};
    uint32_t version = 1;
    // Learned epistemic source trust (decoupled linear evidence trace, I44)
    float trust_evidence = 0.5f;
    float trust_weight = 0.5f;
    // Expressive initiative state (efference-copy habituation & legitimate silence, I25)
    float expr_threshold = 0.62f;
    float expr_habituation = 0.0f;
    uint64_t emit_count = 0;
    uint64_t quiet_ticks = 0;
    uint64_t consult_count = 0;
    // Lightweight diagonal/low-rank receptive alignment gain
    std::array<float, D_OBS> align_gain{};
    std::array<float, D_OUT> last_proposal{};
    bool proposal_pending = false;
    uint64_t proposal_tick = 0;
};

// ============================================================================
// 7. RUNNING EMPIRICAL STATS & VIVARIUM-ADJUSTABLE CONFIG
// ============================================================================
struct RunningScalarStats {
    uint64_t n = 0;
    double mean = 0.0;
    double m2 = 0.0;

    void update(double x) {
        n++;
        double d = x - mean;
        mean += d / static_cast<double>(n);
        double d2 = x - mean;
        m2 += d * d2;
    }
    float std_dev() const {
        if (n < 2) return 0.5f;
        return static_cast<float>(std::sqrt(std::max(1e-6, m2 / static_cast<double>(n - 1))));
    }
    float zscore(float x) const {
        if (n < 4) return 0.0f;
        return (x - static_cast<float>(mean)) / std::max(0.25f, std_dev());
    }
};

struct ContinuumConfig {
    // All parameters dynamically adjustable through Vivarium v2 controls!
    int k_active_segments = 4;           // Hardware-localized active frontier
    int k_spatial_neighbors = 4;         // Historical associative attention neighborhood
    float spatial_sigma = 0.55f;         // Acquired embedding proximity kernel width
    float mod_retrieval_gain = 0.35f;    // Current modulation -> retrieval influence
    float mod_plasticity_gain = 0.40f;   // Current modulation -> learning rate influence
    float retro_error_threshold = 0.45f; // Contradiction / dead-end trigger for retrospective revision
    int retro_max_depth = 4;             // Bounded causal DAG backward walk depth
    float growth_residual_thresh = 0.28f;// Reducible residual threshold for sprouting
    float split_bimodal_thresh = 0.35f;  // Bimodal interference threshold for splitting
    float merge_equiv_thresh = 0.08f;    // Predictive equivalence threshold for merging
    float fatigue_decay = 0.92f;         // Anti-attractor / diversity habituation decay
    float quiet_consol_lr = 0.010f;      // Slow manifold consolidation rate during silence
    float global_mod_override = 1.0f;    // Vivarium modulation multiplier
    bool global_plasticity_frozen = false;
    bool global_morphology_frozen = false;
    bool enable_spatial_attention = true;
    bool enable_retrospective = true;
    bool enable_morphogenesis = true;
    bool enable_quiet_endogenous = true;
    bool enable_organs = true;
};

struct ContinuumMetrics {
    // Rich live observables for Vivarium v2 inspect / compare / UI
    uint64_t total_activations = 0;
    uint64_t total_trajectories = 0;
    uint64_t active_trajectories = 0;
    uint64_t interrupted_trajectories = 0;
    uint64_t reactivated_trajectories = 0;
    uint64_t converged_trajectories = 0;
    uint64_t retrospective_revisions = 0;
    uint64_t alternative_branches = 0;
    uint64_t quiet_recombinations = 0;

    uint32_t active_nodes = 0;
    uint32_t tentative_nodes = 0;
    uint32_t dormant_nodes = 0;
    uint32_t tombstone_nodes = 0;
    uint32_t active_edges = 0;
    uint32_t splits = 0;
    uint32_t merges = 0;
    uint32_t prunes = 0;
    uint32_t dim_expansions = 0;
    float mean_local_dim = 2.0f;
    float effective_rank = 0.0f;

    uint64_t organ_emissions = 0;
    uint64_t organ_consultations = 0;
    uint64_t seg_messages_sent = 0;
    uint64_t seg_messages_delivered = 0;

    float pred_cos_ema = 0.0f;
    float h2_cos_ema = 0.0f;
    float retro_gain_ema = 0.0f;
    float diversity_entropy = 0.0f;
    float weight_norm = 0.0f;
    bool finite_ok = true;
};

// ============================================================================
// 8. UNIFIED CONTINUUM STATE (ONE Continuing Individual)
// ============================================================================
struct ContinuumState {
    uint64_t tick = 0;
    double phys_time = 0.0;
    uint32_t geom_version = 1;
    uint32_t law_version = 1;
    Rng rng{230901ULL};

    ContinuumConfig cfg{};
    ContinuumMetrics metrics{};
    RunningScalarStats mag_stats{};
    RunningScalarStats err_stats{};

    // Global + ambient modulation & carried state
    std::array<float, D_MOD> global_mod{};
    std::array<float, D_CARRY> ambient_ctx{};
    uint64_t current_traj_id = 0;
    uint64_t last_act_id = 0;
    uint32_t last_act_slot = 0;

    // Monotonic ID counters
    uint64_t next_act_id = 1;
    uint64_t next_traj_id = 1;
    uint32_t next_node_id = 0;

    // Bounded SoA / slab storage
    std::array<Activation, MAX_ACTIVATIONS> act_slab{};
    uint32_t obs_act_cursor = 0;         // Wraps within [0, OBS_ACT_LIMIT)
    uint32_t img_act_cursor = 0;         // Wraps within [OBS_ACT_LIMIT, MAX_ACTIVATIONS)
    std::array<uint32_t, MAX_ACTIVATIONS> seen_stamp{};
    uint32_t current_stamp = 1;

    std::array<Trajectory, MAX_TRAJECTORIES> trajectories{};
    std::array<Node, MAX_NODES> nodes{};
    std::vector<NodeRemap> remaps{};     // Versioned split/merge history map
    std::array<Edge, MAX_EDGES> edges{};

    std::array<Region, MAX_REGIONS> regions{};
    std::array<PhysicalSegment, MAX_SEGMENTS> segments{};
    std::array<SegmentMessage, SEG_MSG_CAP> seg_queue{};
    uint32_t seg_q_head = 0;
    uint32_t seg_q_count = 0;

    SlowManifold slow_manifold{};
    std::array<ExceptionEntry, MAX_EXCEPTIONS> exceptions{};
    std::array<OrganPort, MAX_ORGANS> organs{};

    // Helper: Resolve any historical node_id through versioned NodeRemap tombstones!
    uint32_t resolve_node_id(uint32_t nid) const {
        uint32_t cur = nid;
        for (int hops = 0; hops < 8 && cur < MAX_NODES; ++hops) {
            if (nodes[cur].status != NodeStatus::MERGED_TOMBSTONE) return cur;
            uint32_t nxt = nodes[cur].remap_target;
            if (nxt == cur || nxt >= MAX_NODES) break;
            cur = nxt;
        }
        return (cur < MAX_NODES) ? cur : 0;
    }

    // Helper: Look up an activation in the bounded slab by (slot, act_id) safely
    const Activation* find_activation(uint64_t act_id, uint32_t hint_slot = 0) const {
        if (act_id == 0) return nullptr;
        if (hint_slot < MAX_ACTIVATIONS && act_slab[hint_slot].act_id == act_id) {
            return &act_slab[hint_slot];
        }
        // Bounded check in recent observed/imagined windows
        uint32_t est_obs = static_cast<uint32_t>((act_id - 1) % OBS_ACT_LIMIT);
        if (act_slab[est_obs].act_id == act_id) return &act_slab[est_obs];
        for (int i = 0; i < 64; ++i) {
            uint32_t s1 = (obs_act_cursor + OBS_ACT_LIMIT - 1 - i) % OBS_ACT_LIMIT;
            if (act_slab[s1].act_id == act_id) return &act_slab[s1];
            uint32_t s2 = OBS_ACT_LIMIT + ((img_act_cursor + (MAX_ACTIVATIONS - OBS_ACT_LIMIT) - 1 - i) % (MAX_ACTIVATIONS - OBS_ACT_LIMIT));
            if (act_slab[s2].act_id == act_id) return &act_slab[s2];
        }
        return nullptr;
    }

    Activation* find_activation_mut(uint64_t act_id, uint32_t hint_slot = 0) {
        return const_cast<Activation*>(find_activation(act_id, hint_slot));
    }

    Trajectory* find_trajectory(uint64_t tid) {
        if (tid == 0) return nullptr;
        uint32_t idx = static_cast<uint32_t>((tid - 1) % MAX_TRAJECTORIES);
        if (trajectories[idx].traj_id == tid) return &trajectories[idx];
        return nullptr;
    }

    const Trajectory* find_trajectory(uint64_t tid) const {
        if (tid == 0) return nullptr;
        uint32_t idx = static_cast<uint32_t>((tid - 1) % MAX_TRAJECTORIES);
        if (trajectories[idx].traj_id == tid) return &trajectories[idx];
        return nullptr;
    }

    // Allocate a new Activation slot preserving OBSERVED vs IMAGINED/RETRO partition
    uint32_t alloc_activation_slot(Provenance prov) {
        if (prov == Provenance::OBSERVED || prov == Provenance::INFERRED || prov == Provenance::ORGAN_PROPOSAL) {
            uint32_t slot = obs_act_cursor;
            obs_act_cursor = (obs_act_cursor + 1) % OBS_ACT_LIMIT;
            return slot;
        }
        uint32_t img_cap = MAX_ACTIVATIONS - OBS_ACT_LIMIT;
        uint32_t slot = OBS_ACT_LIMIT + img_act_cursor;
        img_act_cursor = (img_act_cursor + 1) % img_cap;
        return slot;
    }

    // Attach a bounded historical reference to a node (O(1) ring insert)
    void attach_node_ref(uint32_t nid, uint64_t act_id, uint64_t traj_id, uint32_t slab_slot) {
        nid = resolve_node_id(nid);
        if (nid >= MAX_NODES) return;
        Node& nd = nodes[nid];
        nd.hist_refs[nd.ref_head] = NodeRefEntry{act_id, traj_id, slab_slot, tick};
        nd.ref_head = (nd.ref_head + 1) % MAX_NODE_REFS;
        if (nd.ref_count < MAX_NODE_REFS) nd.ref_count++;
    }
};

} // namespace so19::continuum
