#pragma once
// SynapticContinuum V4 — Core records, hints, summaries, and sidecar descriptors.
// Strictly preserves logical identity (LogicalId) separate from physical hints (PhysHint).

#include "v4_types.hpp"

namespace v4 {

// Flags for PhysHint
constexpr uint32_t PHYS_HINT_VALID      = 1u << 0;
constexpr uint32_t PHYS_HINT_READONLY   = 1u << 1;
constexpr uint32_t PHYS_HINT_COLD_SUMM  = 1u << 2;

// Checked read-only on gather — NEVER used as identity!
struct PhysHint {
    uint32_t slab_id      = V4_NO_SLOT;
    uint32_t row_idx      = V4_NO_SLOT;
    uint64_t expected_gen = 0;
    uint32_t flags        = 0;
    uint32_t reserved     = 0;

    V4_HD bool has_hint() const {
        return (flags & PHYS_HINT_VALID) != 0 && slab_id != V4_NO_SLOT && row_idx != V4_NO_SLOT;
    }
};

// ---------------------------------------------------------------------------
// Gen-2 nested scope, multi-domain temporal ref, composable relation,
// immutable epistemic revision, and derived TargetInterpretation.
// ---------------------------------------------------------------------------
struct ScopeRecord {
    ScopeId     scope_id;
    ScopeId     parent_scope_id;          // zero if root; room -> TV -> movie, narrator -> character
    ScopeKind   kind                     = ScopeKind::UNKNOWN;
    uint8_t     flags                    = 0;
    uint16_t    pad_s                    = 0;
    uint32_t    time_domain_id           = 1u;  // 0=unknown, 1=lifetime, 2=sim, 3=source_epoch, 4+=narrative
    uint64_t    domain_epoch_id          = 0;
    uint64_t    source_id_hash           = 0;
    uint64_t    public_release_seq       = 0;
    uint64_t    max_public_release_seq   = 0;
    float       source_reliability_prior = 0.5f;  // defeasible prior, NOT authoritative truth
    uint32_t    depth                    = 0;     // bounded <= V4_SCOPE_MAX_DEPTH (8)
};

struct TemporalRef {
    int64_t         rep_time_ms         = 0;      // signed; supports pre-birth & far future
    int64_t         utterance_time_ms   = 0;      // reference anchor for relative claims
    uint64_t        rep_uncertainty_ms  = 0;
    uint64_t        receipt_lifetime_ms = 0;      // monotonic native lifetime
    uint64_t        public_release_seq  = 0;      // public availability cut
    uint32_t        time_domain_id      = 0;      // 0=UNKNOWN, 1=LIFETIME, 2=SIM, 3=SOURCE_EPOCH, 4+=narrative
    uint8_t         rep_time_known      = 0;
    uint8_t         utterance_known     = 0;
    TimeRelationOrd ordinal_hint        = TimeRelationOrd::UNKNOWN;
    uint8_t         flags               = 0;      // bit0=interval_approx, bit1=relative_to_utterance
};

struct RelParticipant {
    TaggedRef target;
    uint8_t   role_tag                = 0;   // opaque numeric slot tag (0=subj,1=obj,2=ctx,3=meta)
    uint8_t   referent_uncertainty_q8 = 0;   // 0=certain, 255=maximally uncertain
    uint16_t  flags                   = 0;   // bit0=negated_applicability, bit1=optional_ellipsis, bit2=organ_hint
};

struct RelationRecord {
    RelId             rel_id;
    ScopeId           scope_id;
    ActId             anchor_act_id;           // situated occurrence asserting/bearing this relation
    ActId             rel_vec_act_id;          // optional continuous 256D descriptor occurrence
    PhysHint          rel_vec_hint;            // read-only hint to 256D slab vector
    uint64_t          source_id_hash           = 0;
    uint64_t          independent_group_key    = 0;  // prevents self-echo / duplicate credit
    uint64_t          public_release_seq       = 0;
    uint64_t          max_public_release_seq   = 0;  // transitive over participants + scope + anchor
    TemporalRef       rep_time;
    RelAssessmentRole assessment_role          = RelAssessmentRole::NEUTRAL_ASSERT;
    uint8_t           participant_count        = 0;
    uint8_t           is_native_hypothesis     = 0;  // 0=external/organ observation, 1=native generated
    uint8_t           origin_flags             = 0;  // bit0=organ_hint, bit1=world_obs, bit2=imagined
    float             confidence               = 1.0f;
    float             uncertainty              = 0.0f;
    RelParticipant    participants[V4_REL_PARTICIPANTS_MAX];
};

struct EpistemicRevision {
    RevId        rev_id;
    TaggedRef    target_ref;               // may target ACT, RELATION, GROUP, WINDOW, or SCOPE
    ScopeId      scope_id;
    ActId        evidence_act_id;          // situated occurrence carrying this revision
    RevId        supersedes_rev_id;
    uint64_t     source_id_hash            = 0;
    uint64_t     independent_group_key     = 0;  // credit dedup!
    uint64_t     public_release_seq        = 0;
    uint64_t     max_public_release_seq    = 0;
    TemporalRef  rep_time;
    RevisionKind kind                      = RevisionKind::CORROBORATE;
    uint8_t      origin_flags              = 0;  // bit0=independent_obs, bit1=organ_appraisal, bit2=native_self
    uint8_t      is_self_echo              = 0;  // if 1, zero confidence credit added
    uint8_t      pad_er                    = 0;
    float        confidence                = 1.0f;
    float        weight                    = 1.0f;
};

struct TargetInterpretation {
    TaggedRef target_ref;
    RevId     latest_rev_id;
    uint64_t  latest_rev_seq          = 0;
    uint64_t  max_public_release_seq  = 0;
    uint32_t  revision_count          = 0;
    uint32_t  independent_source_cnt  = 0;
    uint8_t   has_referent_unify      = 0;
    uint8_t   has_referent_split      = 0;
    uint8_t   has_scope_reclassify    = 0;
    uint8_t   withdrawn               = 0;
    float     support_mass            = 0.0f;  // deduped by independent_group_key
    float     contradict_mass         = 0.0f;  // deduped by independent_group_key
    float     ambiguity_mass          = 0.0f;  // high when both support & contradict present, or referent split
    float     effective_applicability = 1.0f;  // smooth [0, 1] derived view; NEVER overwrites source record
};

// SoA companion metadata to contiguous [rows][256] FP16 coordinates.
// <= 1 primary parent + <= 3 extra material contributors.
struct OccurrenceMeta {
    ActId       act_id;
    TrajId      traj_id;
    GroupId     group_id;
    ProfileId   profile_id;
    GeometryKey geom_key;

    ActId       primary_parent;
    ActId       extra_parents[V4_EXTRA_PARENTS_MAX];
    uint8_t     extra_parent_count = 0;
    OccRole     role               = OccRole::OBSERVED_REPORT;
    TimeDomain  time_domain        = TimeDomain::LIFETIME_MS;
    uint8_t     flags              = 0;

    uint64_t    source_time_ms          = 0;
    uint64_t    receipt_lifetime_ms     = 0;
    uint64_t    public_release_seq      = 0;
    uint64_t    max_public_release_seq  = 0;  // conservative transitive watermark
    uint64_t    source_id_hash          = 0;
    uint32_t    branch_local_steps      = 0;
    float       norm_before_pack        = 1.0f;
    // D98 provenance & structured role extensions
    uint32_t    model_version           = 0;
    uint32_t    h_version               = 0;
    uint64_t    mod_rev                 = 0;
    uint64_t    track_hint              = 0;
    uint8_t     member_role             = 0;
    uint8_t     depicted_hint           = 0;
    uint8_t     is_correction           = 0;
    uint8_t     shared_provenance       = 0;
    float       reported_confidence     = 1.0f;
    // Gen-2 scope & multi-domain temporal provenance
    ScopeId     scope_id;
    TemporalRef rep_time;
};

// Mutable continuation frontier descriptor (branch_local_steps starts 0 on child branch).
struct FrontierDesc {
    TrajId         traj_id;
    ActId          head_act_id;
    PhysHint       head_hint;
    GroupId        group_id;
    IntentId       wait_intent_id;
    uint64_t       wait_generation    = 0;
    uint64_t       due_lifetime_ms    = 0;
    uint64_t       last_step_ms       = 0;
    uint32_t       branch_local_steps = 0;
    uint32_t       flags              = 0;
    FrontierStatus status             = FrontierStatus::READY;
    OccRole        last_role          = OccRole::OBSERVED_REPORT;
    TimeDomain     time_domain        = TimeDomain::LIFETIME_MS;
    uint8_t        reserved           = 0;
    // D98 GPU-shared 8-byte-aligned extensions
    ActId          prev_act_id;
    ProfileId      active_profile_id;
    uint64_t       head_source_time_ms = 0;
    uint64_t       head_release_seq    = 0;
    uint64_t       track_hint          = 0;
    uint32_t       cadence_q_grant     = 1;
    uint32_t       wake_count          = 0;
    // Gen-2 scope & time domain (8-byte aligned: +24 bytes -> 216u)
    ScopeId        scope_id;
    uint32_t       time_domain_id      = 1u;
    uint8_t        scope_kind          = 0;
    uint8_t        pad_fd2[3]          = {0, 0, 0};
};

// Context slot reference passed to F2/P1 (discovery_route 0..9, 120 bytes).
struct ContextSlotRef {
    ActId          act_id;
    WindowId       window_id;
    PhysHint       hint;
    float          rel_time_ms             = 0.0f;
    float          score                   = 0.0f;
    float          priming_val             = 0.0f;
    OccRole        role                    = OccRole::OBSERVED_REPORT;
    DiscoveryRoute discovery_route         = DiscoveryRoute::OWN;
    uint8_t        present                 = 0;
    uint8_t        time_known              = 0;
    uint8_t        same_track              = 0;
    uint8_t        track_known             = 0;
    uint8_t        is_summary              = 0;
    uint8_t        member_role             = 0;
    uint8_t        depicted_hint           = 0;
    uint8_t        evidence_flags          = 0;
    uint64_t       public_release_seq      = 0;
    // Gen-2 F2 per-slot fields (+32 bytes -> 120u)
    float          signed_log_dt           = 0.0f;
    float          fine_lag_dt             = 0.0f;
    float          support_mass            = 0.0f;
    float          contradict_mass         = 0.0f;
    float          ambiguity_mass          = 0.0f;
    float          effective_applicability = 1.0f;
    uint8_t        domain_compatible       = 1;
    uint8_t        same_scope              = 0;
    uint8_t        scope_nested            = 0;
    uint8_t        scope_kind              = 0;
    uint8_t        relation_role_match     = 0;
    uint8_t        is_revision_target      = 0;
    uint8_t        rel_flags               = 0;
    uint8_t        pad_f2                  = 0;
};

// Compact immutable as-of context descriptor for training / prospective commitments.
struct ContextRecipe {
    PredId         pred_id;
    ActId          anchor_act_id;
    ProfileId      profile_id;
    GeometryKey    geom_key;
    GroupId        group_id;
    uint64_t       lifetime_ms            = 0;
    uint64_t       max_public_release_seq = 0;
    uint64_t       mod_rev                = 0;
    uint32_t       h_version              = 0;
    uint32_t       pinned_bytes           = 0;
    float          effective_credit       = 1.0f;
    uint32_t       independent_group_key  = 0;
    uint8_t        slot_count             = 0;
    uint8_t        flags                  = 0;
    uint16_t       reserved               = 0;
    ContextSlotRef slots[V4_F1_SLOTS];
    // D98 watermarks & regime metadata
    uint32_t       model_version          = 0;
    uint32_t       pad_rm                 = 0;
    uint64_t       index_wm               = 0;
    uint64_t       assoc_wm               = 0;
    uint64_t       organ_wm               = 0;
    // Gen-2 watermarks
    uint64_t       rel_wm                 = 0;
    uint64_t       scope_wm               = 0;
    uint64_t       interp_wm              = 0;
    uint64_t       regime_key             = 0;
    float          horizon_ms             = 0.0f;
    uint8_t        horizon_known          = 0;
    uint8_t        pad_r[3]               = {0, 0, 0};
};

// C4 mandatory exact endpoint ColdWindowSummary.
// Interior is versioned proj32; endpoints are full 256D FP16 and flagged endpoints_exact.
struct ColdWindowSummary {
    WindowId    window_id;
    ActId       start_act_id;
    ActId       end_act_id;
    GeometryKey geom_key;
    OccRole     role           = OccRole::OBSERVED_REPORT;
    uint8_t     endpoints_exact = 0;
    uint8_t     interior_count  = 0;
    uint8_t     flags           = 0;
    uint32_t    proj32_version  = 0;
    uint64_t    start_time_ms   = 0;
    uint64_t    end_time_ms     = 0;
    uint64_t    max_public_release_seq = 0;

    uint16_t    z_start_fp16[V4_DIM];
    uint16_t    z_end_fp16[V4_DIM];
    float       proj32_interior[V4_INTERIOR_SAMPLES][V4_PROJ32_DIM];
};

// M6 modulation snapshot (versioned, immutable per batch).
struct ModulationSnapshot {
    uint64_t rev                    = 0;
    uint64_t lifetime_ms            = 0;
    uint64_t max_public_release_seq = 0;
    float    m[V4_M_DIM]            = {0, 0, 0, 0, 0, 0};
    uint32_t stale_flags            = 0;
    uint32_t reserved               = 0;
};

// Sealed prospective prediction commitment receipt.
struct PredictionCommitment {
    PredId       pred_id;
    TrajId       traj_id;
    ActId        anchor_act_id;
    GroupId      group_id;
    ProfileId    profile_id;
    ForecastKind kind                   = ForecastKind::PROSPECTIVE_PUBLIC;
    TimeDomain   time_domain            = TimeDomain::LIFETIME_MS;
    uint8_t      valid_flag             = 0;
    uint8_t      resolved_flag          = 0;
    uint64_t     receipt_seq            = 0;  // Must be strictly < target_release_seq
    uint64_t     max_public_release_seq = 0;  // Conservative transitive watermark
    uint64_t     target_time_ms         = 0;
    uint64_t     horizon_ms             = 0;
    uint64_t     tolerance_ms           = 0;
    uint32_t     model_version          = 0;
    uint32_t     h_version              = 0;
    float        predicted_z[V4_DIM];
    float        uncertainty            = 1.0f;
    float        mode_dispersion        = 0.0f;
    uint32_t     support_groups         = 0;
    // D98 commitment provenance
    PredLaw      pred_law               = PredLaw::P0;
    uint8_t      is_shadow              = 0;
    uint8_t      target_member_role     = 0;
    uint8_t      pad_pc                 = 0;
    uint32_t     pad_pc2                = 0;
    uint64_t     recipe_id              = 0;
    uint64_t     target_track_hint      = 0;
    uint64_t     context_regime_hash    = 0;
};

// Immutable empirical or internal evidence assessment.
struct EvidenceRecord {
    EvidId       evid_id;
    PredId       pred_id;
    ActId        observed_act_id;
    GroupId      group_id;
    ForecastKind kind               = ForecastKind::PROSPECTIVE_PUBLIC;
    uint8_t      valid_prospective  = 0;
    uint8_t      leaked_cut         = 0;
    uint16_t     reserved           = 0;
    uint64_t     target_release_seq = 0;
    uint64_t     matched_time_ms    = 0;
    float        cosine_error       = 0.0f;
    float        l2_error           = 0.0f;
    float        group_credit       = 0.0f;  // Sum <= 1 per independent group
    uint64_t     source_id_hash     = 0;
    // D98 revision & status tracking
    EvidenceStatus status           = EvidenceStatus::MATCHED_CLEAN;
    uint8_t        is_revision      = 0;
    PredLaw        pred_law         = PredLaw::P0;
    uint8_t        is_shadow        = 0;
    uint32_t       model_version    = 0;
    EvidId         supersedes_evid_id;
    ActId          anchor_act_id;
    float          confidence       = 1.0f;
    float          uncertainty      = 0.0f;
};

// A3 durable associative bridge entry.
struct AssociativeBridge {
    uint64_t    src_key_hash     = 0;
    uint32_t    src_key_version  = 0;
    uint32_t    reuse_count      = 0;
    WindowId    dst_window_id;
    ActId       dst_act_id;
    PhysHint    dst_hint;
    OccRole     origin_role      = OccRole::IMAGINED;
    uint8_t     consolidated     = 0;
    uint16_t    reserved         = 0;
    float       strength         = 0.0f;
    uint64_t    created_ms       = 0;
    uint64_t    last_used_ms     = 0;
    uint64_t    expiry_ms        = 0;
    uint64_t    last_episode_key = 0;
};

// D1 contextual disposition statistics bucket.
struct DispositionStats {
    uint64_t key_hash           = 0;
    uint32_t action_code        = 0;
    uint32_t support_count      = 0;
    float    ema_recruit        = 0.0f;
    float    ema_discriminate   = 0.0f;
    float    ema_cue_use        = 0.0f;
    float    ema_overload       = 0.0f;
    float    ema_noop_recruit   = 0.0f;
    uint64_t last_episode_key   = 0;
    uint64_t updated_ms         = 0;
    uint32_t version            = 0;
    uint32_t flags              = 0;
};

// Organ intent envelope (G_c, G_internal, E0).
struct IntentEnvelope {
    IntentId    intent_id;
    TrajId      traj_id;
    ActId       source_act_id;
    uint64_t    wait_generation  = 0;
    uint64_t    created_ms       = 0;
    uint64_t    deadline_ms      = 0;
    uint32_t    organ_kind       = 0;  // 0=none, 1=G_c, 2=G_internal, 3=E0
    uint32_t    flags            = 0;
    uint16_t    query_fp16[V4_DIM];
    float       urgency          = 0.0f;
    float       expected_info    = 0.0f;
};

// Optional non-authoritative feedback hint from an organ (D98).
struct OrganFeedbackHint {
    uint64_t          feedback_id          = 0;
    IntentId          ref_intent_id;
    ActId             ref_act_id;
    uint64_t          context_sig_hash     = 0;
    uint64_t          created_ms           = 0;
    OrganFeedbackKind kind                 = OrganFeedbackKind::RELEVANCE;
    uint8_t           pad_fh[7]            = {0};
    float             confidence           = 1.0f;
    float             desired_granularity  = 1.0f;
    uint64_t          corrected_track_hint = 0;
    uint16_t          cue_fp16[V4_DIM]{};
};

// Organ response envelope (strictly matched by intent_id + wait_generation).
struct OrganResponse {
    IntentId    intent_id;
    uint64_t    wait_generation    = 0;
    uint64_t    received_ms        = 0;
    uint64_t    public_release_seq = 0;
    uint32_t    organ_kind         = 0;
    uint32_t    status             = 0;  // 0=OK, 1=TIMEOUT, 2=REFUSED, 3=INCOMPATIBLE
    GeometryKey geom_key;
    uint16_t    result_fp16[V4_DIM];
    // D98 provenance extensions
    uint64_t    source_id_hash     = 0;
    uint64_t    response_seq       = 0;
    uint8_t     hint_influenced    = 0;
    uint8_t     shared_provenance  = 0;
    uint8_t     pad_or[2]          = {0, 0};
    float       confidence         = 1.0f;
    WindowId    matched_window_id;
};

// Immutable versioned law profile descriptor.
struct LawProfileDesc {
    ProfileId  profile_id;
    LawFamily  family             = LawFamily::CONTEXT;
    uint32_t   impl_id            = 0;
    uint32_t   version            = 1;
    uint32_t   schema_version     = V4_ABI_VERSION;
    uint32_t   state_version      = 0;
    uint32_t   backend_mask       = 0x7u;  // bit0=CPU, bit1=CUDA, bit2=Metal
    uint32_t   max_bytes          = 0;
    float      routing_prob       = 0.0f;  // 0.0 = shadow, stepped in 0.1 increments
    uint8_t    shadow_only        = 0;
    uint8_t    draining           = 0;
    uint8_t    retired            = 0;
    uint8_t    required_family    = 1;
    char       name[32]           = {0};
    // D98 live governance & parameter extensions
    GeometryKey geom_key;
    uint32_t    model_version     = 0;
    uint32_t    h_version         = 0;
    uint64_t    scope_tag         = 0;
    float       params[8]         = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t     paused            = 0;
    uint8_t     pad_lp[3]         = {0, 0, 0};
    float       ramp_target_prob  = 0.0f;
    uint64_t    ramp_start_ms     = 0;
    uint64_t    ramp_end_ms       = 0;
    // AUD-V4-002: exact ramp interpolation & pause-shift state (not GPU-shared)
    float       ramp_start_prob   = 0.0f;
    float       pad_rsp           = 0.0f;
    uint64_t    paused_at_ms      = 0;
};

}  // namespace v4
