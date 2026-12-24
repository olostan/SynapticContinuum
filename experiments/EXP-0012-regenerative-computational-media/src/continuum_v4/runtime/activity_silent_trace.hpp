#pragma once
// SynapticContinuum V4 — Campaign 03 Block 2 Unified Activity-Silent Associative Trace.
//
// True reciprocal plasticity between living endogenous trajectories and the medium:
//   - W_obs_  (32x32, 4 KB): updated by surprise-gated delta rule on observed transitions.
//   - W_endo_ (32x32, 4 KB): updated BOTH by (a) actual living endogenous cross-trajectory /
//     rendezvous encounters (observe_endogenous_encounter) AND (b) state-dependent tension-driven
//     2-hop consolidation sweeps, strictly provenance-capped (max_endo_frob_norm) with zero
//     external evidence credit.
//
// Block 2 integrity guarantees:
//   - Cadence-invariant habituation decay (tracks last_decay_ms independently per cue).
//   - Complete behavioral state serialization (V4AS v2: matrices, ring, cursor, RNG, scheduling,
//     scope/domain state, and stats) for faithful restore, fork, and twin state transplant.
//   - Scope, time-domain, and prospective watermark guards on every readout candidate.

#include "../common/v4_types.hpp"

#include <cstdint>
#include <mutex>
#include <vector>

namespace v4 {

struct ActivitySilentConfig {
    bool  enabled             = false;
    bool  sham_sweep          = false;  // compute-matched random-target consolidation/encounter control
    bool  inhibit_sweeps      = false;  // observe W_obs only; freeze W_endo (zero sweeps & zero encounters)
    float decay_obs           = 0.995f;
    float decay_endo          = 0.998f;
    float eta_obs             = 0.65f;
    float eta_endo            = 0.45f;
    float eta_encounter       = 0.25f;  // bounded step size for living cross-trajectory encounters
    float alpha_endo_read     = 0.65f;
    float tension_threshold   = 0.30f;
    float max_endo_frob_norm  = 3.5f;   // hard provenance cap: prevents self-confirming runaway
};

struct ActivitySilentStats {
    uint64_t obs_writes              = 0;
    uint64_t endo_encounters_written = 0;
    uint64_t tension_checks          = 0;
    uint64_t tension_sweeps          = 0;
    uint64_t tension_quiet_skips     = 0;
    uint64_t queries                 = 0;
    uint64_t query_hits              = 0;
    uint64_t scope_domain_rejects    = 0;
    float    last_surprise           = 0.0f;
    float    last_tension            = 0.0f;
    float    w_obs_frob              = 0.0f;
    float    w_endo_frob             = 0.0f;
    uint64_t max_public_release_seq  = 0;
};

class ActivitySilentTrace {
public:
    static constexpr uint32_t kDim = V4_PROJ32_DIM;  // 32
    static constexpr size_t   kMaxCues = 64u;

    explicit ActivitySilentTrace(const ActivitySilentConfig& cfg = ActivitySilentConfig{});

    bool enabled() const { return cfg_.enabled; }
    void set_config(const ActivitySilentConfig& cfg);
    ActivitySilentConfig config() const;

    // Record an observed transition z_prev -> z_curr (strictly external OBSERVED_REPORT).
    float observe_transition(const float z_prev[V4_DIM],
                             const float z_curr[V4_DIM],
                             uint32_t time_domain_id,
                             uint8_t scope_kind,
                             uint64_t lifetime_ms,
                             uint64_t public_release_seq);

    // True reciprocal write: an actual living IMAGINED cross-trajectory / RDV encounter
    // writes a bounded, provenance-capped update directly into W_endo_.
    bool observe_endogenous_encounter(const float z_from[V4_DIM],
                                      const float z_to[V4_DIM],
                                      float encounter_strength,
                                      uint32_t time_domain_id,
                                      uint8_t scope_kind,
                                      uint64_t lifetime_ms,
                                      uint64_t max_public_release_seq);

    // State-dependent endogenous opportunity with cadence-invariant habituation decay.
    bool maybe_tension_sweep(uint64_t lifetime_ms, uint64_t seq_cap);

    // Query continuous activity-silent continuation with scope/time-domain/watermark guards.
    bool query_continuation(const float z_head[V4_DIM],
                            uint32_t frontier_time_domain_id,
                            uint8_t frontier_scope_kind,
                            float out_z256[V4_DIM],
                            float& out_strength,
                            uint64_t* out_watermark = nullptr) const;

    ActivitySilentStats stats() const;
    uint64_t last_sweep_ms() const;

    void serialize(std::vector<uint8_t>& out) const;
    bool deserialize(const uint8_t* data, size_t len);
    void clear();

private:
    struct CueEntry {
        float    x[kDim]{};
        float    hab            = 0.0f;
        uint64_t release_seq    = 0;
        uint64_t last_ms        = 0;
        uint64_t last_decay_ms  = 0;  // cadence-invariant decay timestamp
        uint32_t time_domain_id = 1u;
        uint8_t  scope_kind     = 0u;
        uint8_t  pad[3]         = {0};
    };

    void project_centered_locked(const float z[V4_DIM], float out[kDim]) const;
    void update_mean_locked(const float z[V4_DIM]);
    static bool scope_compatible(uint8_t a, uint8_t b);
    static float apply_mat(const float W[kDim * kDim], const float x[kDim], float out[kDim]);
    static void delta_write(float W[kDim * kDim], const float key[kDim], const float val[kDim], float eta);
    static float frob_norm(const float W[kDim * kDim]);
    static void cap_frob_norm(float W[kDim * kDim], float max_norm);

    mutable std::mutex mu_;
    ActivitySilentConfig cfg_;
    float mu32_[kDim]{};
    uint64_t mu_count_ = 0;
    float W_obs_[kDim * kDim]{};
    float W_endo_[kDim * kDim]{};
    std::vector<CueEntry> cues_;
    size_t cue_cursor_ = 0;
    uint64_t sham_rng_ = 0xC03A5715ULL;
    uint64_t last_sweep_ms_ = 0;
    uint32_t dominant_time_domain_id_ = 1u;
    uint8_t  last_scope_kind_ = 0u;
    mutable ActivitySilentStats stats_{};
};

}  // namespace v4
