#pragma once
// SynapticContinuum V4 — Campaign 04 Content-Conditioned Significance Field,
// Bi-Directional Gated Activity-Silent Trace & Situational Latent-Cause Interpretation (V4SF v1).
//
// Strictly partitioned into isolated ContextBanks keyed by (scope_bucket(scope_kind), time_domain_id)
// so DEPICTED/FICTIONAL/REPORTED/ARCHIVE never contaminate DIRECT_OBSERVED.
//
// Core capabilities:
//   1. Content-conditioned significance/concern prototypes (CMod) separating priority (sig),
//      epistemic credibility (cred), and cadence-invariant habituation (hab).
//   2. Bi-directional Gated Delta Fast-Weights (W_fwd, W_rev, W_endo) in centered 64D subspace
//      with online 64D->256D lift (L_up) and unnormalized-norm confidence gating on W_rev.
//   3. Mattar & Daw Need x Gain retrograde dormant revival during silence (returns revived_z[256]
//      to spontaneously awaken matching dormant PARKED frontiers without external recall prompt).
//   4. Gershman-inspired competing situational latent causes (LatentInterp) with retrospective
//      revaluation and P2g-style epistemic/concern gating.
//   5. True content-transferring cross-trajectory encounter coupling (requiring semantic floor).
//   6. Full V4SF v1 binary serialization + fail-closed restore + W_endo-only / full transplant.

#include "../common/v4_types.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace v4 {

enum class SigLawMode : uint8_t {
    OFF           = 0,  // Disabled (exact C03.5 baseline behavior)
    CMOD_BIAST    = 1,  // Law L1: Content-Conditioned Concerns + Bi-Directional Gated Delta AST
    LATENT_INTERP = 2,  // Law L2: Gershman Latent-Cause Situational Interpretation
    HYBRID_DYN    = 3,  // Law L3: Dynamic State-Dependent Composition (BiAST+CMod + LatentInterp)
    SHAM_CMOD     = 4   // Control: Compute-matched random concern direction / random retrograde target
};

struct SignificanceConfig {
    SigLawMode mode               = SigLawMode::OFF;
    bool       inhibit_silence    = false;  // Control: disable retrograde silence sweeps
    float      alpha_fwd          = 0.994f;
    float      alpha_rev          = 0.995f;
    float      alpha_endo         = 0.996f;
    float      eta_fwd            = 0.72f;
    float      eta_rev            = 0.72f;
    float      eta_endo           = 0.80f;
    float      eta_cross_traj     = 0.35f;
    float      max_frob_norm      = 6.0f;
    float      max_endo_frob_norm = 5.0f;
    float      hab_tau_sec        = 45.0f;
    float      retro_conf_floor   = 0.20f;  // Unnormalized ||W_rev * c|| floor (blocks crosstalk hallucination)
    float      priority_threshold = 0.18f;
    uint32_t   sham_seed          = 0xC04516F1u;
};

struct SignificanceStats {
    uint64_t obs_writes              = 0;
    uint64_t revision_updates        = 0;
    uint64_t retro_checks            = 0;
    uint64_t retro_sweeps            = 0;
    uint64_t retro_quiet_skips       = 0;
    uint64_t cross_traj_transfers    = 0;
    uint64_t cross_traj_rejects      = 0;
    uint64_t scope_domain_rejects    = 0;
    uint64_t queries                 = 0;
    uint64_t query_hits              = 0;
    uint32_t active_concerns         = 0;
    uint32_t active_causes           = 0;
    float    mean_active_sig         = 0.0f;
    float    w_rev_frob              = 0.0f;
    float    w_endo_frob             = 0.0f;
    uint64_t max_public_release_seq  = 0;
};

struct RetroRevivalResult {
    bool     revived             = false;
    uint8_t  scope_bucket        = 0u;
    uint32_t time_domain_id      = 1u;
    uint64_t max_public_rel_seq  = 0ULL;
    float    revival_score       = 0.0f;
    float    revived_z[V4_DIM]{};   // Dormant predecessor A's 256D representation
    float    target_z[V4_DIM]{};    // Newly linked revised target B_rev
};

class SignificanceField {
public:
    static constexpr uint32_t kCDim        = 64u;
    static constexpr size_t   kMaxBanks    = 16u;
    static constexpr size_t   kMaxConcerns = 12u;
    static constexpr size_t   kMaxCauses   = 8u;
    static constexpr size_t   kMaxCues     = 64u;
    static constexpr size_t   kMaxMembers  = 16u;

    explicit SignificanceField(const SignificanceConfig& cfg = SignificanceConfig{});

    bool enabled() const { return cfg_.mode != SigLawMode::OFF; }
    SigLawMode mode() const { return cfg_.mode; }
    void set_config(const SignificanceConfig& cfg);
    SignificanceConfig config() const;

    static uint8_t scope_bucket_of(uint8_t scope_kind);

    // Record an observed transition z_prev -> z_curr (strictly same-bank; declines mixed-bank).
    // Returns computed 1-step surprise in [0, 2].
    float observe_transition(const float z_prev[V4_DIM],
                             const float z_curr[V4_DIM],
                             uint32_t prev_time_domain_id,
                             uint8_t prev_scope_kind,
                             uint32_t curr_time_domain_id,
                             uint8_t curr_scope_kind,
                             bool is_revision,
                             float revision_sign,  // -1=contradict, +1=corroborate, 0=neutral
                             uint64_t lifetime_ms,
                             uint64_t public_release_seq);

    // Record an explicit epistemic revision or prospective surprise event targeting z_anchor -> z_outcome.
    void observe_epistemic_event(const float z_anchor[V4_DIM],
                                 const float z_outcome[V4_DIM],
                                 uint32_t time_domain_id,
                                 uint8_t scope_kind,
                                 float sig_boost,
                                 float cred_signal,  // -1=contradict, +1=corroborate
                                 uint64_t lifetime_ms,
                                 uint64_t public_release_seq);

    // True content-transferring cross-trajectory encounter:
    // Requires same (scope_bucket, time_domain_id) bank and semantic proximity floor.
    // Writes encountered trajectory's actual continuation (z_other_from -> z_other_to) into W_endo.
    bool observe_cross_traj_transfer(const float z_self[V4_DIM],
                                     const float z_other_from[V4_DIM],
                                     const float z_other_to[V4_DIM],
                                     uint32_t self_time_domain_id,
                                     uint8_t self_scope_kind,
                                     uint32_t other_time_domain_id,
                                     uint8_t other_scope_kind,
                                     uint64_t lifetime_ms,
                                     uint64_t max_public_release_seq);

    // Silence / between-input retrograde consolidation sweep (Mattar & Daw Need x Gain).
    // Returns RetroRevivalResult with revived_z[256] when a dormant cue is reactivated.
    RetroRevivalResult maybe_retrograde_sweep(uint64_t lifetime_ms, uint64_t seq_cap);

    // Content-conditioned frontier priority score in [0, 1] for selective scheduling.
    float query_frontier_priority(const float z_head[V4_DIM],
                                  uint32_t time_domain_id,
                                  uint8_t scope_kind) const;

    // Query content-bearing revised/reinterpreted continuation for P1/T1 injection.
    bool query_interpretation(const float z_head[V4_DIM],
                              uint32_t time_domain_id,
                              uint8_t scope_kind,
                              float out_z256[V4_DIM],
                              float& out_strength,
                              float& out_concern_bias,
                              uint64_t* out_watermark = nullptr) const;

    // Centered cosine between two 256D vectors in a given bank's coordinate frame (for endogenous revival).
    float centered_cosine(const float a[V4_DIM],
                          const float b[V4_DIM],
                          uint32_t time_domain_id,
                          uint8_t scope_kind) const;

    SignificanceStats stats() const;
    uint64_t last_sweep_ms() const;

    void serialize(std::vector<uint8_t>& out) const;
    bool deserialize(const uint8_t* data, size_t len);
    // Surgical W_endo + concerns-only transplant from serialized donor blob (leaves W_fwd/W_rev/cues/mu intact!).
    bool transplant_wendo_only(const uint8_t* donor_data, size_t donor_len);
    void clear();

private:
    struct ConcernSlot {
        float    dir[kCDim]{};
        float    z_anchor[V4_DIM]{};
        float    z_target[V4_DIM]{};
        float    sig            = 0.0f;
        float    cred           = 0.0f;
        float    hab            = 0.0f;
        uint8_t  has_target     = 0u;
        uint8_t  is_secondary   = 0u;  // 1 if created by retrograde revival (prevents cascade loop)
        uint8_t  pad[2]         = {0};
        uint64_t last_ms        = 0;
        uint64_t last_decay_ms  = 0;
        uint64_t release_seq    = 0;
    };

    struct LatentCauseSlot {
        float    key[kCDim]{};
        float    delta[kCDim]{};
        float    delta_full[V4_DIM]{};
        float    log_pi         = 0.0f;
        float    sig            = 0.0f;
        float    cred           = 0.0f;
        float    hab            = 0.0f;
        uint64_t last_ms        = 0;
        uint64_t last_decay_ms  = 0;
        uint64_t release_seq    = 0;
        uint32_t member_count   = 0;
        float    member_z[kMaxMembers][V4_DIM]{};
    };

    struct DormantCue {
        float    z_from[V4_DIM]{};
        float    z_to[V4_DIM]{};
        float    hab            = 0.0f;
        uint64_t release_seq    = 0;
        uint64_t last_ms        = 0;
        uint64_t last_decay_ms  = 0;
    };

    struct ContextBank {
        uint8_t  scope_bucket           = 0u;
        uint8_t  pad[3]                 = {0};
        uint32_t time_domain_id         = 1u;
        uint64_t mu_count               = 0;
        uint64_t obs_writes             = 0;
        uint64_t max_public_release_seq = 0;
        float    mu256[V4_DIM]{};
        float    W_fwd[kCDim * kCDim]{};
        float    W_rev[kCDim * kCDim]{};
        float    W_endo[kCDim * kCDim]{};
        float    L_up[V4_DIM * kCDim]{};
        std::vector<DormantCue>      cues;
        size_t                       cue_cursor = 0;
        std::vector<ConcernSlot>     concerns;
        std::vector<LatentCauseSlot> causes;
    };

    ContextBank* find_bank_locked(uint8_t sb, uint32_t td);
    const ContextBank* find_bank_locked(uint8_t sb, uint32_t td) const;
    ContextBank* get_or_create_bank_locked(uint8_t sb, uint32_t td);

    static void update_mu(ContextBank& b, const float z[V4_DIM]);
    static void proj_c(const ContextBank& b, const float z[V4_DIM], float out[kCDim]);
    static void center_256(const ContextBank& b, const float z[V4_DIM], float out[V4_DIM]);
    static float mat_vec(const float* W, const float* x, float* out, uint32_t rows, uint32_t cols);
    static void gated_delta_write(float* W, const float* key, const float* val,
                                  uint32_t rows, uint32_t cols, float alpha, float beta);
    static float frob_norm(const float* W, uint32_t n);
    static void cap_frob(float* W, uint32_t n, float max_f);
    void lift_to_256(const ContextBank& b, const float y64[kCDim],
                     const float fallback_head[V4_DIM], float out_z256[V4_DIM]) const;
    void deposit_concern_locked(ContextBank& b,
                                const float z_anchor[V4_DIM],
                                const float dir[kCDim],
                                float sig_boost,
                                float cred_val,
                                const float* z_target,
                                bool is_secondary,
                                uint64_t lifetime_ms,
                                uint64_t release_seq);
    void update_latent_causes_locked(ContextBank& b,
                                     const float z_from[V4_DIM],
                                     const float z_to[V4_DIM],
                                     const float xf[kCDim],
                                     const float xt[kCDim],
                                     float surprise,
                                     bool is_revision,
                                     float revision_sign,
                                     uint64_t lifetime_ms,
                                     uint64_t release_seq);
    void refresh_stats_locked();

    mutable std::shared_mutex mu_;
    SignificanceConfig        cfg_;
    std::vector<ContextBank>  banks_;
    uint64_t                  sham_rng_      = 0xC04516F1ULL;
    uint64_t                  last_sweep_ms_ = 0;
    mutable SignificanceStats stats_{};
    mutable std::atomic<uint64_t> atomic_queries_{0ULL};
    mutable std::atomic<uint64_t> atomic_query_hits_{0ULL};
    mutable std::atomic<uint64_t> atomic_scope_rejects_{0ULL};
};

}  // namespace v4
