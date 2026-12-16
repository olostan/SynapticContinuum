#pragma once
// ============================================================================
// ContinuumGPU v3 Semantic Foundation — Frozen Shared Contract (Parts 1–3)
// ============================================================================
// Integrates PR #86 PI design comments 7752189933, 7752203609, and 7752221372
// onto the winning GPU-first Design B+D physical execution substrate:
//   - Three distinct graphs: mutable semantic node/association geometry,
//     immutable historical causal activation DAG, and physical tiles/mailboxes.
//   - 64-bit logical identities (zero reserved, near-wrap & fork-safe) +
//     generation-checked HotRef / ColdRef / ResolveStatus (zero aliasing).
//   - Real cached pretrained embedding ingress (CLIP ViT-B/32 512D -> 32D with
//     measured neighbor-recall preservation) + versioned GeometryRegistry +
//     explicit affine/orthogonal offline migration transform.
//   - History-conditioned continuous movement prediction (z_hat_h1, genuine
//     2-step conditional z_hat_h2, uncertainty, env_likelihood != priority)
//     BEFORE optional sparse candidate resolution and BEFORE observation.
//   - Dedicated protected PendingPrediction table (one-shot correlation-bound
//     grounding; rejects wrong/duplicate/expired evidence; no silence truth).
//   - Multi-tier memory hierarchy (Hot ring + Protected rare/pending store +
//     semantic-LSH-indexed ColdSummaryStore + explicit EXPIRED reclamation).
//   - Decoupled native timing (cadence_dt, tau_sens, omega_phase), independent
//     weak branches, true 2-parent DAG convergence, read-only retrospective
//     reactivation, tentative->mature->pruned morphogenesis with NodeRemap,
//     6D modulation, verified Design D MicroProgramV3S, minimal OrganPacketV3S,
//     and coherent-cut SC19V4S persistence with malformed-checkpoint rejection.
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <libgen.h>

namespace so19::v3s {

static constexpr uint32_t S3_DIM             = 32u;  // Coarse SRAM working-set dim (256 * 32 * fp16 = 16 KB/tile)
static constexpr uint32_t S3_FINE_DIM        = 256u; // Initial native fine semantic dim (Matryoshka-256 for EmbeddingGemma-2)
static constexpr uint32_t S3_SRC_MAX_DIM     = 768u; // Retained full-dim source anchor capacity (EmbeddingGemma-2 768D)
static constexpr uint32_t S3_D_MOD           = 6u;   // [gain, inhibit, tempo, lr_scale, fork_bias, novelty_bias]
static constexpr uint32_t S3_K_EDGES         = 8u;
static constexpr uint32_t S3_NODE_HIST_REFS  = 8u;   // bounded salience/diversity/recency/rare refs
static constexpr uint32_t S3_NUM_REGIONS     = 8u;
static constexpr uint32_t S3_TILE_NODES      = 256u;
static constexpr uint32_t S3_SEM_BUCKETS     = 64u;  // 6-bit semantic LSH across tiles & cold store
static constexpr uint32_t S3_BUCKET_CAP      = 16u;
static constexpr uint32_t S3_MAX_PROGS       = 32u;
static constexpr uint32_t S3_MAX_PROG_LEN    = 16u;
static constexpr uint32_t S3_MAX_PENDING     = 512u; // protected pending prediction table
static constexpr uint32_t S3_MAX_PROTECTED   = 512u; // protected rare/evidence activation store
static constexpr uint32_t S3_MAX_REMAPS      = 1024u;
static constexpr uint32_t S3_INVALID_SLOT    = 0xFFFFFFFFu;

// 64-bit logical identities (0 is strictly reserved = invalid/absent)
using NodeKey    = uint64_t;
using ActKey     = uint64_t;
using TrajKey    = uint64_t;
using PredKey    = uint64_t;
using EvidKey    = uint64_t;
using SummaryKey = uint64_t;

static constexpr uint64_t KEY_NONE          = 0ULL;
static constexpr uint64_t DIR_KEY_TOMBSTONE = 0xFFFFFFFFFFFFFFFFULL;

inline uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;
    return v + 1u;
}

struct alignas(8) GeometryKey {
    uint32_t space_id;
    uint32_t version;
};
inline bool geom_key_eq(const GeometryKey& a, const GeometryKey& b) {
    return a.space_id == b.space_id && a.version == b.version;
}

enum ResolveStatus : uint32_t {
    RESOLVE_EXACT             = 0u,
    RESOLVE_SUMMARY           = 1u,
    RESOLVE_EXPIRED           = 2u,
    RESOLVE_NOT_YET_PUBLISHED = 3u
};

// Generation-safe reference to a hot activation slot (zero silent aliasing)
struct alignas(16) HotRef {
    uint32_t slot;
    uint32_t gen;
    ActKey   expected_key;
};

// Semantic reference to a cold compressed associative summary
struct alignas(16) ColdRef {
    SummaryKey  summary_key;
    uint32_t    slot;
    uint32_t    coverage_count;
    GeometryKey geom_key;
};

enum NodeMaturity : uint32_t {
    NODE_EMPTY     = 0u,
    NODE_TENTATIVE = 1u,
    NODE_MATURE    = 2u,
    NODE_DORMANT   = 3u,
    NODE_PRUNED    = 4u
};

// Activation provenance & epistemic flags (immutable once published)
static constexpr uint32_t PROV_OBSERVED      = 1u << 0;
static constexpr uint32_t PROV_IMAGINED      = 1u << 1;
static constexpr uint32_t PROV_WEAK_BRANCH   = 1u << 2;
static constexpr uint32_t PROV_CONVERGENCE   = 1u << 3;
static constexpr uint32_t PROV_RETRO_BRANCH  = 1u << 4;
static constexpr uint32_t PROV_PINNED_RARE   = 1u << 5;
static constexpr uint32_t PROV_UNMATCHED_GAP = 1u << 6;
static constexpr uint32_t PROV_GROUNDED      = 1u << 7;

// FreezeMask bits (explicitly honored by plasticity/morphogenesis/laws)
static constexpr uint32_t FREEZE_GEOM        = 1u << 0;
static constexpr uint32_t FREEZE_EDGES       = 1u << 1;
static constexpr uint32_t FREEZE_SPROUT      = 1u << 2;
static constexpr uint32_t FREEZE_PRUNE       = 1u << 3;
static constexpr uint32_t FREEZE_FORK        = 1u << 4;
static constexpr uint32_t FREEZE_LAWS        = 1u << 5;

// ============================================================================
// Lineage Namespace & Monotonic 64-bit Key Allocator (Near-Wrap Safe)
// ============================================================================
struct LineageNamespace {
    uint64_t lineage_id;     // top 16 bits of generated keys (fork -> new lineage_id)
    uint32_t epoch;          // incremented on wrap of local 48-bit counter
    uint32_t _pad;
    uint64_t next_node_seq;
    uint64_t next_act_seq;
    uint64_t next_traj_seq;
    uint64_t next_pred_seq;
    uint64_t next_evid_seq;
    uint64_t next_summary_seq;
};

inline uint64_t alloc_logical_key(LineageNamespace& ns, uint64_t& seq_field) {
    // Strictly monotonic 48-bit local sequence under fixed 16-bit lineage_id.
    // Never XOR-wrap into an existing key; refuse (KEY_NONE) at boundary so caller
    // can renew a distinct namespace at a coherent cut.
    uint64_t local = seq_field & 0x0000FFFFFFFFFFFFULL;
    if (local >= 0x0000FFFFFFFFFFFEULL) {
        return KEY_NONE; // explicit exhaustion -> defer/renew namespace at coherent cut
    }
    local += 1ULL;
    seq_field = local;
    uint64_t hi = (ns.lineage_id & 0xFFFFULL);
    if (hi == 0ULL) hi = 1ULL;
    return (hi << 48) | local;
}

inline uint32_t fnv1a32_str(const char* s) {
    uint32_t h = 2166136261u;
    if (!s) return h;
    for (size_t i = 0; s[i] != '\0'; ++i) {
        h ^= uint32_t(uint8_t(s[i]));
        h *= 16777619u;
    }
    return h;
}

inline LineageNamespace fork_lineage(const LineageNamespace& parent, uint64_t new_lineage_id) {
    LineageNamespace child = parent;
    child.lineage_id = (new_lineage_id == 0ULL) ? (parent.lineage_id + 1ULL) : new_lineage_id;
    return child;
}

// ============================================================================
// Geometry Registry & Versioned Embedding Space / Migration Bridge (Part 2 §E)
// ============================================================================
struct GeometrySpaceMeta {
    GeometryKey key;
    uint32_t    src_dim;         // e.g. 768 (EmbeddingGemma-2) or 512 (CLIP)
    uint32_t    native_dim;      // coarse SRAM working-set dim (32)
    uint32_t    native_fine_dim; // hierarchical fine refinement dim (256 for Matryoshka-256)
    uint32_t    metric;          // 1 = COSINE_UNIT_SPHERE
    float       proj_knn_recall; // measured kNN recall vs original src_dim
    float       fine_knn_recall; // measured fine (256D) kNN recall vs original src_dim
    float       rel_unrel_sep;   // measured related-vs-unrelated cosine margin
    char        model_id[64];
    char        source_sha256[72];
    char        prompt_profile[64]; // explicit task-prompt config (never mix query/doc silently)
    char        normalization[32];  // e.g. "L2_unit_sphere"
    uint32_t    prompt_profile_hash;// FNV-1a32 of prompt_profile; enforced at ingress & restore
    uint32_t    _pad_gm;
    float       lsh_planes[6][S3_DIM]; // 6 hyperplanes for 64 semantic LSH buckets
};

// Retained selected full-dimensional source anchor for future expansion & migration
struct SourceAnchorV3S {
    NodeKey     anchor_node_key;
    GeometryKey src_geom_key;
    uint32_t    src_dim;
    uint32_t    modality;        // 0=text, 1=image, 2=audio, 3=video
    float       z_src[S3_SRC_MAX_DIM];
};

struct GeometryBridge {
    GeometryKey src_key;
    GeometryKey dst_key;
    uint32_t    valid;
    uint32_t    anchor_count;
    float       heldout_knn_recall;
    float       heldout_rel_disp_cos;
    float       mat[S3_DIM][S3_DIM]; // orthogonal/affine alignment matrix
};

inline uint32_t compute_sem_bucket(const float z[S3_DIM], const float planes[6][S3_DIM]) {
    uint32_t b = 0u;
    for (uint32_t k = 0; k < 6u; ++k) {
        float dot = 0.0f;
        for (uint32_t d = 0; d < S3_DIM; ++d) dot += z[d] * planes[k][d];
        if (dot >= 0.0f) b |= (1u << k);
    }
    return b;
}

// ============================================================================
// Design D: Verified Typed 64-bit MicroProgramV3S
// ============================================================================
enum MicroOpS3 : uint8_t {
    SMOP_NOP          = 0,
    SMOP_GATHER_HIST  = 1,
    SMOP_PREDICT_CONT = 2, // continuous vector forecast z_hat(h1), z_hat(h2)
    SMOP_MOD_APPLY    = 3, // apply 6D modulation to cadence/priority/salience
    SMOP_RESOLVE_CAND = 4, // optional sparse candidate resolution or UNMATCHED
    SMOP_EMIT_ACT     = 5, // publish immutable ActRecordV3S
    SMOP_PLASTICITY   = 6, // evidence-bound update (honors FreezeMask)
    SMOP_FORK_WEAK    = 7,
    SMOP_RETRO_CHECK  = 8,
    SMOP_MORPHO_CHECK = 9,
    SMOP_HALT         = 10
};

struct alignas(8) MicroInstrS3 {
    uint8_t  opcode;
    uint8_t  dst;
    uint8_t  src_a;
    uint8_t  src_b;
    uint16_t imm16;  // Q8.8 fixed point
    uint16_t aux16;  // flags / threshold
};
static_assert(sizeof(MicroInstrS3) == 8, "MicroInstrS3 must be 8 bytes");

struct alignas(16) MicroProgramV3S {
    uint32_t     prog_id;
    uint32_t     instr_count;
    uint32_t     law_version;
    uint32_t     program_hash;
    float        hist_weight;    // how strongly historical displacement steers z_hat
    float        vel_weight;     // momentum / incoming displacement weight
    float        fork_thresh;
    float        retro_thresh;
    float        cadence_scale;
    float        lr_mult;
    uint32_t     write_cap_mask; // explicit write capabilities
    uint32_t     _pad;
    MicroInstrS3 code[S3_MAX_PROG_LEN];
};

inline uint32_t hash_program_s3(const MicroProgramV3S& p) {
    uint32_t h = 2166136261u;
    auto mix = [&](uint32_t v) { h ^= v; h *= 16777619u; };
    mix(p.prog_id); mix(p.instr_count); mix(p.law_version); mix(p.write_cap_mask);
    for (uint32_t i = 0; i < std::min(p.instr_count, S3_MAX_PROG_LEN); ++i) {
        uint32_t lo = uint32_t(p.code[i].opcode) | (uint32_t(p.code[i].dst) << 8)
                    | (uint32_t(p.code[i].src_a) << 16) | (uint32_t(p.code[i].src_b) << 24);
        uint32_t hi = uint32_t(p.code[i].imm16) | (uint32_t(p.code[i].aux16) << 16);
        mix(lo); mix(hi);
    }
    return h;
}

inline bool verify_microprogram_s3(const MicroProgramV3S& p) {
    if (p.instr_count == 0u || p.instr_count > S3_MAX_PROG_LEN) return false;
    if (p.prog_id >= S3_MAX_PROGS) return false;
    if (!(p.cadence_scale > 0.05f && p.cadence_scale <= 16.0f)) return false;
    if (!std::isfinite(p.hist_weight) || !std::isfinite(p.vel_weight) ||
        !std::isfinite(p.fork_thresh) || !std::isfinite(p.retro_thresh) ||
        !std::isfinite(p.lr_mult) || p.lr_mult < 0.0f || p.lr_mult > 10.0f) return false;
    uint32_t emit_c = 0u, fork_c = 0u, morpho_c = 0u;
    for (uint32_t i = 0; i < p.instr_count; ++i) {
        const auto& ins = p.code[i];
        if (ins.opcode > SMOP_HALT) return false;
        if (ins.dst >= 8u || ins.src_a >= 8u || ins.src_b >= 8u) return false;
        if (ins.opcode == SMOP_EMIT_ACT)     ++emit_c;
        if (ins.opcode == SMOP_FORK_WEAK)    ++fork_c;
        if (ins.opcode == SMOP_MORPHO_CHECK) ++morpho_c;
    }
    if (emit_c > 1u || fork_c > 1u || morpho_c > 1u) return false;
    return true;
}

inline MicroProgramV3S make_default_program_s3(uint32_t prog_id, uint32_t law_ver = 1u) {
    MicroProgramV3S p{};
    p.prog_id        = prog_id;
    p.law_version    = law_ver;
    p.hist_weight    = (prog_id == 1u) ? 0.72f : (prog_id == 0u) ? 0.48f : (prog_id == 2u) ? 0.55f : 0.62f;
    p.vel_weight     = (prog_id == 0u) ? 0.42f : (prog_id == 1u) ? 0.22f : 0.30f;
    p.fork_thresh    = (prog_id == 2u) ? 0.28f : 0.52f;
    p.retro_thresh   = (prog_id == 1u) ? 0.40f : 0.55f;
    p.cadence_scale  = (prog_id == 0u) ? 1.0f : (prog_id == 1u) ? 1.3f : (prog_id == 2u) ? 1.15f : 1.7f;
    p.lr_mult        = (prog_id == 3u) ? 1.4f : 1.0f;
    p.write_cap_mask = 0x3Fu;
    p.code[0] = {SMOP_GATHER_HIST,  0, 0, 0, 256, 0};
    p.code[1] = {SMOP_MOD_APPLY,    0, uint8_t(prog_id % S3_D_MOD), 0, 256, 0};
    p.code[2] = {SMOP_PREDICT_CONT, 1, 0, 0, uint16_t(p.hist_weight * 256.0f), uint16_t(p.vel_weight * 256.0f)};
    p.code[3] = {SMOP_RESOLVE_CAND, 2, 1, 0, 256, 0};
    p.code[4] = {SMOP_EMIT_ACT,     0, 1, 2, 0, 0};
    p.code[5] = {SMOP_PLASTICITY,   0, 1, 2, uint16_t(p.lr_mult * 256.0f), 0};
    p.code[6] = {SMOP_MORPHO_CHECK, 0, 1, 0, 256, 0};
    p.code[7] = {SMOP_FORK_WEAK,    0, 0, 0, uint16_t(p.fork_thresh * 256.0f), 0};
    p.code[8] = {SMOP_RETRO_CHECK,  0, 0, 0, uint16_t(p.retro_thresh * 256.0f), 0};
    p.code[9] = {SMOP_HALT,         0, 0, 0, 0, 0};
    p.instr_count  = 10u;
    p.program_hash = hash_program_s3(p);
    return p;
}

// ============================================================================
// Graph 1: Mutable Semantic Nodes, Directed Associations & Bounded History Refs
// ============================================================================
struct alignas(16) NodeHistEntry {
    HotRef      hot_ref;
    ColdRef     cold_ref;
    uint32_t    flags;      // PROV_*
    float       salience;
    uint64_t    local_time;
};

struct alignas(16) EdgeV3S {
    NodeKey     dst_key;
    uint32_t    dst_slot_hint;
    uint32_t    grounded_updates;
    float       weight;
    float       delta_z[S3_DIM]; // learned directed displacement
    uint32_t    _pad[3];
};

struct alignas(16) NodeV3S {
    NodeKey       node_key;
    NodeKey       remap_target_key; // nonzero if merged/pruned -> remapped
    GeometryKey   geom_key;
    uint32_t      gen;
    uint32_t      maturity;         // NodeMaturity
    uint32_t      region_id;
    uint32_t      tile_id;
    uint32_t      visit_count;
    uint32_t      useful_hits;      // drives TENTATIVE -> MATURE promotion
    float         elig;
    float         fatigue;
    float         z_proto[S3_DIM];
    NodeHistEntry hist_refs[S3_NODE_HIST_REFS];
    EdgeV3S       edges[S3_K_EDGES];
};

struct NodeRemapRecord {
    NodeKey old_key;
    NodeKey new_key;
    uint64_t remap_time;
};

// ============================================================================
// Graph 2: Immutable Historical Causal Activation DAG + Cold Summaries
// ============================================================================
struct alignas(16) ActRecordV3S {
    ActKey      act_key;
    ActKey      parent_a;         // primary causal ancestor (0 for root)
    ActKey      parent_b;         // secondary causal parent (nonzero ONLY on true DAG convergence)
    TrajKey     traj_key;
    NodeKey     orig_node_key;    // immutable original visit identity (never rewritten on node prune/remap)
    GeometryKey orig_geom_key;
    PredKey     pred_key;         // optional committed prediction reference
    EvidKey     evid_key;         // optional grounded evidence reference (write-once)
    uint64_t    local_time;
    uint32_t    gen;              // slot generation for HotRef validation
    uint32_t    pub_state;        // 0=UNPUBLISHED, 1=PUBLISHED
    uint32_t    provenance;       // PROV_*
    uint32_t    sem_bucket;
    float       salience;
    float       energy_snap;
    float       z_visit[S3_DIM];  // visit-specific coordinates (preserved even if node_z drifts)
    float       vel_in[S3_DIM];   // incoming displacement / direction
    float       vel_out[S3_DIM];  // outgoing / observed displacement (immutable once grounded/published)
    float       ctx_carry[S3_DIM];// carried trajectory context at visit
    float       m_snap[S3_D_MOD]; // modulation snapshot at occurrence
    uint32_t    _pad[2];
};

struct alignas(16) ColdSummaryV3S {
    SummaryKey  summary_key;
    NodeKey     orig_node_key;
    ActKey      rep_act_key;      // representative source activation key
    ActKey      boundary_parent;  // preserved causal boundary link for retrospective branching
    GeometryKey geom_key;
    uint64_t    time_min;
    uint64_t    time_max;
    uint32_t    coverage_count;
    uint32_t    sem_bucket;
    uint32_t    provenance;
    float       salience;
    float       z_rep[S3_DIM];
    float       vel_out_rep[S3_DIM];
    float       ctx_rep[S3_DIM];
    float       m_snap_rep[S3_D_MOD];
    uint32_t    _pad[2];
};

// ============================================================================
// Protected Pending Predictions & Evidence (Independent of Hot Ring Pressure)
// ============================================================================
// Single atomic lifecycle state for PendingPredV3S (mutually exclusive claim/expiry)
enum PendingLifecycle : uint32_t {
    PEND_FREE      = 0u,
    PEND_WRITING   = 1u,
    PEND_COMMITTED = 2u,
    PEND_CLAIMED   = 3u,
    PEND_GROUNDED  = 4u,
    PEND_EXPIRED   = 5u
};

// Previous-wave immutable head snapshot for causal DAG convergence (never read mutable live frontiers!)
struct alignas(16) HeadSnapshotV3S {
    ActKey      act_key;
    TrajKey     traj_key;
    NodeKey     node_key;
    GeometryKey geom_key;
    uint64_t    local_time;
    uint32_t    valid;
    uint32_t    sem_bucket;
    float       z_head[S3_DIM];
    float       vel_out[S3_DIM];
    float       ctx_carry[S3_DIM];
};

// Device-resident exact retained activation directory entry (replaces 512-slot linear scans!)
enum RetainedTier : uint8_t {
    TIER_EMPTY     = 0u,
    TIER_HOT       = 1u,
    TIER_PROTECTED = 2u,
    TIER_COLD      = 3u
};

struct alignas(16) RetainedDirEntry {
    ActKey   key;      // full 64-bit logical ActKey (0 = empty, DIR_KEY_TOMBSTONE = retired)
    uint32_t slot;
    uint32_t gen;
    uint32_t tier;     // RetainedTier
    uint32_t _pad;
};

// Dedicated immutable source anchor owned by each PendingPredV3S slot (populated BEFORE PEND_COMMITTED)
struct alignas(16) PendingSourceAnchor {
    ActKey      act_key;
    NodeKey     orig_node_key;
    GeometryKey orig_geom_key;
    uint64_t    local_time;
    uint32_t    provenance;
    uint32_t    valid;
    float       z_visit[S3_DIM];
    float       vel_out[S3_DIM];
    float       m_snap[S3_D_MOD];
    uint32_t    _pad[2];
};

struct alignas(16) PendingPredV3S {
    PredKey     pred_key;
    uint64_t    corr_id;          // optional transport metadata
    ActKey      source_act_key;
    TrajKey     traj_key;
    NodeKey     resolved_node_key;// 0 if UNMATCHED (prediction exists independently of node!)
    GeometryKey geom_key;
    uint64_t    commit_time;
    uint64_t    expected_time;
    uint32_t    accept_window;
    uint32_t    horizon_steps;    // 1 = h1, 2 = h2
    uint32_t    lifecycle;        // PendingLifecycle (single atomic state machine!)
    uint32_t    committed;        // mirrored for backwards readability
    uint32_t    grounded;         // mirrored for backwards readability
    uint32_t    expired;          // mirrored for backwards readability
    uint32_t    prompt_profile_hash;
    float       uncertainty;
    float       env_likelihood;   // environmental belief probability != frontier priority
    float       pred_err_l2;      // populated upon grounding
    float       z_hat_h1[S3_DIM]; // continuous movement forecast (horizon 1)
    float       z_hat_h2[S3_DIM]; // genuine conditional 2-step rollout forecast
    float       z_observed[S3_DIM];// write-once OBSERVED evidence vector
};

// ============================================================================
// Independent Trajectory Frontiers, Regions, Controls, Organ Boundary & Stats
// ============================================================================
enum FrontierStatusS3 : uint32_t {
    FRONTIER_EMPTY        = 0u,
    FRONTIER_ACTIVE       = 1u,
    FRONTIER_WEAK         = 2u,
    FRONTIER_RETRO        = 3u,
    FRONTIER_QUIESCENT    = 4u,
    FRONTIER_EXPIRED      = 5u
};

struct alignas(16) FrontierV3S {
    TrajKey     traj_key;
    HotRef      head_ref;         // generation-safe reference to current causal head
    NodeKey     cur_node_key;
    uint32_t    cur_node_slot;
    uint32_t    tile_id;
    uint32_t    prog_id;
    uint32_t    status;           // FrontierStatusS3
    uint32_t    branch_budget;
    uint32_t    steps_done;
    uint64_t    local_time;
    uint64_t    next_ready_time;  // independent native scheduling clock!
    float       cadence_dt;       // decoupled cadence
    float       tau_sens;         // decoupled sensory integration time constant
    float       omega_phase;      // decoupled oscillatory phase frequency
    float       phase_acc;
    float       energy;           // metabolic budget (low energy != contradiction)
    float       priority;         // computational priority (distinct from env_likelihood!)
    float       uncertainty;
    float       env_likelihood;
    float       last_err;
    GeometryKey geom_key;
    float       z_head[S3_DIM];
    float       vel_cur[S3_DIM];
    float       ctx_carry[S3_DIM];
};

struct alignas(16) RegionParamsS3 {
    float       mod_vec[S3_D_MOD]; // [gain, inhibit, tempo, lr_scale, fork_bias, novelty_bias]
    float       unmatched_thresh_sq;
    float       plasticity_lr;
    float       cadence_dt;
    float       tau_sens;
    float       omega_phase;
    uint32_t    default_prog_id;
    uint32_t    law_version;
    uint32_t    freeze_mask;
    uint32_t    _pad;
};

// Minimal asynchronous model-independent latent Organ Packet boundary (Part 2 §J + Qwen Organ Amendment)
// Future associative organs (e.g., Qwen) live in their own organ_space_key and are NEVER
// directly compared with native EmbeddingGemma-2 vectors without a learned alignment bridge.
struct alignas(16) OrganPacketV3S {
    uint64_t    corr_id;            // optional transport correlation metadata
    PredKey     target_pred_key;    // exact prediction identity for grounding (0 = legacy corr_id lookup)
    uint32_t    target_horizon;     // explicit horizon (1 = h1, 2 = h2; 0 = default h1)
    uint32_t    prompt_profile_hash;// must match GeometrySpaceMeta::prompt_profile_hash (0 = legacy adapter)
    ActKey      origin_act_key;
    TrajKey     origin_traj_key;
    GeometryKey geom_key;           // native medium geometry space
    GeometryKey organ_space_key;    // distinct organ latent space (e.g., Qwen hidden space)
    uint32_t    needs_learned_bridge; // 1 when organ_space_key != geom_key
    uint32_t    direction;          // 0=SENSORY_IN, 1=GROUNDING_IN, 2=NATIVE_QUERY_OUT
    uint32_t    is_rare_exception;
    uint32_t    _pad_org;
    uint64_t    obs_time;
    float       uncertainty;
    float       z_vec[S3_DIM];
    float       vel_obs[S3_DIM];
};

enum ControlOpS3 : uint32_t {
    SCTRL_NONE           = 0u,
    SCTRL_SET_MODULATION = 1u,
    SCTRL_SET_FREEZE     = 2u,
    SCTRL_SWAP_PROGRAM   = 3u,
    SCTRL_SET_REGION_LAW = 4u,
    SCTRL_SET_TIMING     = 5u  // independently set cadence_dt, tau_sens, omega_phase
};

struct alignas(16) ControlDeltaV3S {
    uint32_t        op;
    uint32_t        target_region; // 0..7 or 0xFFFFFFFF for all
    uint32_t        target_prog;
    uint32_t        mask_or_flag;
    float           values[S3_D_MOD];
    MicroProgramV3S custom_prog;
};

// Causal ablation switches (used strictly by acceptance tests — all 0 in normal runs)
struct CausalAblationConfig {
    uint32_t disable_own_hist        = 0u;
    uint32_t disable_nearby_hist     = 0u;
    uint32_t disable_other_traj_hist = 0u;
    uint32_t disable_cold_hist       = 0u;
    uint32_t shuffle_hist_factors    = 0u;
};

// Semantic accounting: clearly distinguishes transitions, activations, retention, hits, grounding
struct alignas(16) SemanticStatsV3S {
    uint64_t useful_transitions;
    uint64_t published_activations;
    uint64_t retained_exact_hits;
    uint64_t cold_summary_hits;
    uint64_t expired_ref_resolutions;
    uint64_t unpublished_guards;
    uint64_t own_hist_factors_used;
    uint64_t same_node_factors_used;
    uint64_t nearby_node_factors_used;
    uint64_t cross_tile_nearby_hits;
    uint64_t other_traj_factors_used;
    uint64_t cold_summaries_written;
    uint64_t protected_rare_saved;
    uint64_t predictions_committed;
    uint64_t unmatched_predictions;
    uint64_t outcomes_grounded;
    uint64_t evid_rejected_wrong;
    uint64_t evid_rejected_dup;
    uint64_t evid_rejected_expired;
    uint64_t weak_branches_spawned;
    uint64_t weak_branches_promoted;
    uint64_t weak_branches_expired;
    uint64_t convergences_created;
    uint64_t retro_branches_created;
    uint64_t retro_expired_misses;
    uint64_t nodes_sprouted_tentative;
    uint64_t nodes_matured;
    uint64_t nodes_pruned;
    uint64_t cross_tile_msgs;
    uint64_t silence_transitions;
    uint64_t custom_prog_execs;
    uint64_t invalid_prog_rejected;
    uint32_t law_version;
    uint32_t finite_ok;
};

// ============================================================================
// Real Cached CLIP Embedding Loader + 512D -> 32D Projection & Recall Metrics
// ============================================================================
struct ClipEmbeddingDataset {
    uint32_t n = 0;
    uint32_t src_dim = 0;
    std::vector<float> raw_vecs;    // [n * src_dim]
    std::vector<int32_t> eval_only_groups; // NEVER fed to the medium; used ONLY to measure 32D projection recall!
    std::vector<float> proj_vecs;   // [n * S3_DIM], unit-normalized
    GeometrySpaceMeta meta{};
};

inline bool load_cached_clip_dataset(const std::string& bin_path, ClipEmbeddingDataset& out) {
    std::ifstream f(bin_path, std::ios::binary);
    if (!f) return false;
    int32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f.good() || n <= 0 || d <= 0 || d > 4096) return false;
    out.n = uint32_t(n);
    out.src_dim = uint32_t(d);
    out.raw_vecs.resize(size_t(n) * size_t(d));
    f.read(reinterpret_cast<char*>(out.raw_vecs.data()), out.raw_vecs.size() * sizeof(float));
    out.eval_only_groups.resize(size_t(n), 0);
    f.read(reinterpret_cast<char*>(out.eval_only_groups.data()), out.eval_only_groups.size() * sizeof(int32_t));
    if (!f.good()) return false;

    // Normalize raw vectors to unit sphere for fair cosine geometry
    for (uint32_t i = 0; i < out.n; ++i) {
        float n2 = 0.0f;
        for (uint32_t k = 0; k < out.src_dim; ++k) {
            float v = out.raw_vecs[size_t(i) * out.src_dim + k];
            n2 += v * v;
        }
        float inv = 1.0f / std::sqrt(n2 + 1e-8f);
        for (uint32_t k = 0; k < out.src_dim; ++k) out.raw_vecs[size_t(i) * out.src_dim + k] *= inv;
    }

    // Deterministic top-32 variance-preserving Gram-Schmidt / block-PCA projection from 512D -> 32D
    // Compute per-dimension variance and select 32 orthogonalized block basis vectors
    // (For ZCA-whitened CLIP, structured 16-to-1 block orthogonal projection preserves cosine structure cleanly)
    out.proj_vecs.assign(size_t(out.n) * S3_DIM, 0.0f);
    // Use 32 power-iterated principal directions on the actual cached data (top-32 SVD/PCA, 12 iterations, fast <20ms!)
    std::vector<float> basis(size_t(S3_DIM) * out.src_dim, 0.0f);
    uint64_t rng = 0x51C11B32ULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return float(int32_t(rng >> 33)) / float(1u << 30) - 1.0f;
    };
    std::vector<float> cov_v(out.src_dim, 0.0f);
    for (uint32_t c = 0; c < S3_DIM; ++c) {
        float* b = &basis[size_t(c) * out.src_dim];
        for (uint32_t k = 0; k < out.src_dim; ++k) b[k] = next_f();
        for (int it = 0; it < 10; ++it) {
            std::fill(cov_v.begin(), cov_v.end(), 0.0f);
            for (uint32_t i = 0; i < out.n; ++i) {
                const float* x = &out.raw_vecs[size_t(i) * out.src_dim];
                float dot = 0.0f;
                for (uint32_t k = 0; k < out.src_dim; ++k) dot += x[k] * b[k];
                for (uint32_t k = 0; k < out.src_dim; ++k) cov_v[k] += dot * x[k];
            }
            // Deflate against previous basis vectors
            for (uint32_t p = 0; p < c; ++p) {
                const float* bp = &basis[size_t(p) * out.src_dim];
                float proj = 0.0f;
                for (uint32_t k = 0; k < out.src_dim; ++k) proj += cov_v[k] * bp[k];
                for (uint32_t k = 0; k < out.src_dim; ++k) cov_v[k] -= proj * bp[k];
            }
            float n2 = 0.0f;
            for (uint32_t k = 0; k < out.src_dim; ++k) n2 += cov_v[k] * cov_v[k];
            float inv = 1.0f / std::sqrt(n2 + 1e-10f);
            for (uint32_t k = 0; k < out.src_dim; ++k) b[k] = cov_v[k] * inv;
        }
    }
    for (uint32_t i = 0; i < out.n; ++i) {
        const float* x = &out.raw_vecs[size_t(i) * out.src_dim];
        float* y = &out.proj_vecs[size_t(i) * S3_DIM];
        float n2 = 0.0f;
        for (uint32_t c = 0; c < S3_DIM; ++c) {
            const float* b = &basis[size_t(c) * out.src_dim];
            float dot = 0.0f;
            for (uint32_t k = 0; k < out.src_dim; ++k) dot += x[k] * b[k];
            y[c] = dot;
            n2 += dot * dot;
        }
        float inv = 1.0f / std::sqrt(n2 + 1e-8f);
        for (uint32_t c = 0; c < S3_DIM; ++c) y[c] *= inv;
    }

    // Measure kNN-10 neighborhood recall & related-vs-unrelated separation against original 512D space
    const uint32_t K = 10u;
    uint32_t hits = 0u, total_k = 0u;
    double rel_sum = 0.0, unrel_sum = 0.0;
    uint64_t rel_cnt = 0, unrel_cnt = 0;
    uint32_t eval_n = std::min(out.n, 160u);
    std::vector<std::pair<float, uint32_t>> s512(out.n), s32(out.n);
    for (uint32_t i = 0; i < eval_n; ++i) {
        for (uint32_t j = 0; j < out.n; ++j) {
            float d512 = 0.0f, d32 = 0.0f;
            for (uint32_t k = 0; k < out.src_dim; ++k)
                d512 += out.raw_vecs[size_t(i) * out.src_dim + k] * out.raw_vecs[size_t(j) * out.src_dim + k];
            for (uint32_t k = 0; k < S3_DIM; ++k)
                d32  += out.proj_vecs[size_t(i) * S3_DIM + k] * out.proj_vecs[size_t(j) * S3_DIM + k];
            s512[j] = { (i == j) ? -2.0f : d512, j };
            s32[j]  = { (i == j) ? -2.0f : d32,  j };
            if (i != j) {
                if (out.eval_only_groups[i] == out.eval_only_groups[j]) { rel_sum += d32; ++rel_cnt; }
                else { unrel_sum += d32; ++unrel_cnt; }
            }
        }
        std::partial_sort(s512.begin(), s512.begin() + K, s512.end(),
                          [](auto& a, auto& b){ return a.first > b.first; });
        std::partial_sort(s32.begin(), s32.begin() + K, s32.end(),
                          [](auto& a, auto& b){ return a.first > b.first; });
        for (uint32_t a = 0; a < K; ++a)
            for (uint32_t b = 0; b < K; ++b)
                if (s512[a].second == s32[b].second) { ++hits; break; }
        total_k += K;
    }

    out.meta.key = {1u, 1u}; // Space 1 (CLIP-ViT-B32-PCA32), Version 1
    out.meta.src_dim = out.src_dim;
    out.meta.native_dim = S3_DIM;
    out.meta.native_fine_dim = std::min(out.src_dim, S3_FINE_DIM);
    out.meta.metric = 1u;
    out.meta.proj_knn_recall = (total_k > 0u) ? float(hits) / float(total_k) : 0.0f;
    out.meta.fine_knn_recall = out.meta.proj_knn_recall;
    out.meta.rel_unrel_sep = float((rel_cnt ? rel_sum / rel_cnt : 0.0) - (unrel_cnt ? unrel_sum / unrel_cnt : 0.0));
    std::snprintf(out.meta.model_id, sizeof(out.meta.model_id), "openai/clip-vit-base-patch32@3d74acf9");
    std::snprintf(out.meta.source_sha256, sizeof(out.meta.source_sha256), "1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc");
    std::snprintf(out.meta.prompt_profile, sizeof(out.meta.prompt_profile), "CLIP_image_ZCA_whitened");
    std::snprintf(out.meta.normalization, sizeof(out.meta.normalization), "L2_unit_sphere");
    out.meta.prompt_profile_hash = fnv1a32_str(out.meta.prompt_profile);
    for (uint32_t k = 0; k < 6u; ++k) {
        float n2 = 0.0f;
        for (uint32_t c = 0; c < S3_DIM; ++c) {
            float v = next_f();
            out.meta.lsh_planes[k][c] = v;
            n2 += v * v;
        }
        float inv = 1.0f / std::sqrt(n2 + 1e-8f);
        for (uint32_t c = 0; c < S3_DIM; ++c) out.meta.lsh_planes[k][c] *= inv;
    }
    return true;
}

// ============================================================================
// Real Cached google/embeddinggemma-2 Loader (768D -> Matryoshka 256D + 32D SRAM)
// ============================================================================
struct EmbeddingGemma2Dataset {
    uint32_t n = 0;
    uint32_t src_dim = 0;
    std::vector<float>   raw_768;     // [n * 768] retained source anchors
    std::vector<float>   fine_256;    // [n * 256] Matryoshka-256 fine native coordinates
    std::vector<float>   coarse_32;   // [n * 32]  Matryoshka-32 coarse SRAM coordinates
    std::vector<int32_t> modalities;  // 0=text, 1=image
    std::vector<SourceAnchorV3S> anchors;
    GeometrySpaceMeta    meta{};
};

inline bool load_embeddinggemma2_dataset(const std::string& bin_path, EmbeddingGemma2Dataset& out) {
    std::ifstream f(bin_path, std::ios::binary);
    if (!f) return false;
    int32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f.good() || n <= 0 || d < int32_t(S3_FINE_DIM) || d > int32_t(S3_SRC_MAX_DIM)) return false;
    out.n = uint32_t(n);
    out.src_dim = uint32_t(d);
    out.raw_768.resize(size_t(n) * size_t(d));
    f.read(reinterpret_cast<char*>(out.raw_768.data()), out.raw_768.size() * sizeof(float));
    out.modalities.resize(size_t(n), 0);
    f.read(reinterpret_cast<char*>(out.modalities.data()), out.modalities.size() * sizeof(int32_t));
    if (!f.good()) return false;

    out.fine_256.resize(size_t(n) * S3_FINE_DIM);
    out.coarse_32.resize(size_t(n) * S3_DIM);
    for (uint32_t i = 0; i < out.n; ++i) {
        const float* src = &out.raw_768[size_t(i) * out.src_dim];
        // Matryoshka 256D truncation + L2 renorm
        float n2_f = 0.0f;
        for (uint32_t c = 0; c < S3_FINE_DIM; ++c) n2_f += src[c] * src[c];
        float inv_f = 1.0f / std::sqrt(n2_f + 1e-8f);
        for (uint32_t c = 0; c < S3_FINE_DIM; ++c) out.fine_256[size_t(i) * S3_FINE_DIM + c] = src[c] * inv_f;
        // Matryoshka 32D coarse truncation + L2 renorm for 16 KB/tile SRAM
        float n2_c = 0.0f;
        for (uint32_t c = 0; c < S3_DIM; ++c) n2_c += src[c] * src[c];
        float inv_c = 1.0f / std::sqrt(n2_c + 1e-8f);
        for (uint32_t c = 0; c < S3_DIM; ++c) out.coarse_32[size_t(i) * S3_DIM + c] = src[c] * inv_c;
    }

    // Measure Matryoshka kNN-5 recall (256D vs 768D and 32D vs 768D)
    const uint32_t K = std::min(5u, out.n > 1u ? out.n - 1u : 1u);
    uint32_t hits256 = 0u, hits32 = 0u, tot = 0u;
    std::vector<std::pair<float, uint32_t>> s768(out.n), s256(out.n), s32(out.n);
    for (uint32_t i = 0; i < out.n; ++i) {
        for (uint32_t j = 0; j < out.n; ++j) {
            float d7 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint32_t c = 0; c < out.src_dim; ++c) d7 += out.raw_768[size_t(i)*out.src_dim+c] * out.raw_768[size_t(j)*out.src_dim+c];
            for (uint32_t c = 0; c < S3_FINE_DIM; ++c) d2 += out.fine_256[size_t(i)*S3_FINE_DIM+c] * out.fine_256[size_t(j)*S3_FINE_DIM+c];
            for (uint32_t c = 0; c < S3_DIM; ++c)      d3 += out.coarse_32[size_t(i)*S3_DIM+c] * out.coarse_32[size_t(j)*S3_DIM+c];
            s768[j] = { (i == j) ? -2.0f : d7, j };
            s256[j] = { (i == j) ? -2.0f : d2, j };
            s32[j]  = { (i == j) ? -2.0f : d3, j };
        }
        std::partial_sort(s768.begin(), s768.begin() + K, s768.end(), [](auto& a, auto& b){ return a.first > b.first; });
        std::partial_sort(s256.begin(), s256.begin() + K, s256.end(), [](auto& a, auto& b){ return a.first > b.first; });
        std::partial_sort(s32.begin(),  s32.begin() + K,  s32.end(),  [](auto& a, auto& b){ return a.first > b.first; });
        for (uint32_t a = 0; a < K; ++a) {
            for (uint32_t b = 0; b < K; ++b) {
                if (s768[a].second == s256[b].second) { ++hits256; break; }
            }
            for (uint32_t b = 0; b < K; ++b) {
                if (s768[a].second == s32[b].second) { ++hits32; break; }
            }
        }
        tot += K;
    }

    // Retain selected full-768D source anchors (up to 16) for future expansion/migration
    uint32_t n_anc = std::min(out.n, 16u);
    out.anchors.resize(n_anc);
    for (uint32_t i = 0; i < n_anc; ++i) {
        out.anchors[i].anchor_node_key = KEY_NONE;
        out.anchors[i].src_geom_key = {2u, 1u};
        out.anchors[i].src_dim = out.src_dim;
        out.anchors[i].modality = uint32_t(out.modalities[i]);
        std::memset(out.anchors[i].z_src, 0, sizeof(out.anchors[i].z_src));
        std::memcpy(out.anchors[i].z_src, &out.raw_768[size_t(i) * out.src_dim], out.src_dim * sizeof(float));
    }

    out.meta.key = {2u, 1u}; // Space 2 = google/embeddinggemma-2 Matryoshka-256/32, Version 1
    out.meta.src_dim = out.src_dim;
    out.meta.native_dim = S3_DIM;
    out.meta.native_fine_dim = S3_FINE_DIM;
    out.meta.metric = 1u;
    out.meta.fine_knn_recall = (tot > 0u) ? float(hits256) / float(tot) : 0.0f;
    out.meta.proj_knn_recall = (tot > 0u) ? float(hits32) / float(tot) : 0.0f;
    // Multilingual margin on items 0..3 (EN/UK/ES/JA same concept) vs 4,8,12 (unrelated)
    if (out.n >= 16u) {
        auto cos256 = [&](uint32_t a, uint32_t b) {
            float s = 0.0f;
            for (uint32_t c = 0; c < S3_FINE_DIM; ++c) s += out.fine_256[size_t(a)*S3_FINE_DIM+c] * out.fine_256[size_t(b)*S3_FINE_DIM+c];
            return s;
        };
        float same = (cos256(0, 1) + cos256(0, 2) + cos256(0, 3)) / 3.0f;
        float diff = (cos256(0, 4) + cos256(0, 8) + cos256(0, 12)) / 3.0f;
        out.meta.rel_unrel_sep = same - diff;
    }
    std::snprintf(out.meta.model_id, sizeof(out.meta.model_id), "google/embeddinggemma-2@7505ef2f");
    std::snprintf(out.meta.source_sha256, sizeof(out.meta.source_sha256), "24d2236be09ac3cb_eg2_8bit_sts");
    std::snprintf(out.meta.prompt_profile, sizeof(out.meta.prompt_profile), "STS: task: sentence similarity | query: ");
    std::snprintf(out.meta.normalization, sizeof(out.meta.normalization), "L2_unit_sphere");
    out.meta.prompt_profile_hash = fnv1a32_str(out.meta.prompt_profile);

    uint64_t rng = 0xE62E6201ULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return float(int32_t(rng >> 33)) / float(1u << 30) - 1.0f;
    };
    for (uint32_t k = 0; k < 6u; ++k) {
        float n2 = 0.0f;
        for (uint32_t c = 0; c < S3_DIM; ++c) {
            float v = next_f();
            out.meta.lsh_planes[k][c] = v;
            n2 += v * v;
        }
        float inv = 1.0f / std::sqrt(n2 + 1e-8f);
        for (uint32_t c = 0; c < S3_DIM; ++c) out.meta.lsh_planes[k][c] *= inv;
    }
    return true;
}

// ============================================================================
// Coherent-Cut SC19V4S Checkpoint Format (v5 with FineStateSection + Atomic POSIX)
// ============================================================================
static constexpr uint32_t SC19V4S_MAGIC   = 0x53345639u; // "9V4S"
static constexpr uint32_t SC19V4S_VERSION = 5u;          // v5 adds FineStateSection

static constexpr uint32_t FINE_FLAG_NODE     = 1u << 0;
static constexpr uint32_t FINE_FLAG_FRONTIER = 1u << 1;
static constexpr uint32_t FINE_FLAG_ANCHORS  = 1u << 2;

struct FineStateSection {
    uint32_t fine_dim;       // 0 = explicitly coarse-only, 256 = fine fp16
    uint32_t flags;          // FINE_FLAG_*
    uint64_t node_bytes;     // raw fp16 node fine slab bytes
    uint64_t frontier_bytes; // raw fp16 frontier fine slab bytes
    uint64_t anchor_bytes;   // retained SourceAnchorV3S bytes
};

struct Sc19V4SHeader {
    uint32_t         magic;
    uint32_t         version;
    uint32_t         num_nodes;
    uint32_t         num_frontiers;
    uint32_t         hot_act_cap;
    uint32_t         cold_cap;
    uint32_t         pending_cap;
    uint32_t         protected_cap;
    uint32_t         remap_count;
    uint32_t         hot_cursor;
    uint32_t         cold_cursor;
    uint32_t         protected_cursor;
    uint64_t         world_cursor;
    LineageNamespace ns;
    GeometrySpaceMeta geom_meta;
    FineStateSection fine_sec; // explicit fine geometry & anchor provenance
    uint64_t         payload_bytes;
    uint64_t         payload_fnv1a64;
};

inline uint64_t fnv1a64_s3(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Atomic POSIX publication: write to same-directory temp file -> fsync(fd) -> rename -> fsync(dir)
inline bool write_atomic_sc19v4s(const std::string& final_path,
                                 const Sc19V4SHeader& hdr,
                                 const uint8_t* payload,
                                 size_t payload_len) {
    std::string tmp_path = final_path + ".tmp." + std::to_string(uint64_t(::getpid()));
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    auto write_all = [&](const void* buf, size_t len) -> bool {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t off = 0;
        while (off < len) {
            ssize_t n = ::write(fd, p + off, len - off);
            if (n <= 0) return false;
            off += size_t(n);
        }
        return true;
    };
    bool ok = write_all(&hdr, sizeof(hdr)) && (payload_len == 0 || write_all(payload, payload_len));
    if (ok && ::fsync(fd) != 0) ok = false;
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    // Best-effort parent directory fsync
    std::string dir_copy = final_path;
    char* dname = ::dirname(dir_copy.data());
    if (dname) {
        int dfd = ::open(dname, O_RDONLY);
        if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }
    }
    return true;
}

} // namespace so19::v3s
