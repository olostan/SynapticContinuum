#pragma once
// SynapticContinuum V4 — Campaign 03 Unified Activity-Silent Associative Trace (V4AS v3).
//
// Conservative per-context isolation (PI Review B1):
//   - All associative state (mu32_, W_obs_, W_endo_, cue ring, cursor, watermark) is strictly
//     partitioned into isolated ContextBanks keyed by (scope_bucket(scope_kind), time_domain_id).
//   - DIRECT_OBSERVED (1), REPORTED_CLAIM (2), DEPICTED/FICTIONAL (3), RECORDING_ARCHIVE (4),
//     and OTHER/UNKNOWN (0) never share matrices, running means, or consolidation sweeps.
//   - A mixed history direct -> depicted/reported/archive -> direct cannot contaminate direct
//     queries, endogenous encounters, or consolidation sweeps.
//
// Reciprocal feedback plasticity:
//   - W_obs_  (32x32 per bank): updated by surprise-gated delta rule on observed transitions.
//   - W_endo_ (32x32 per bank): updated by (a) living IMAGINED endogenous feedback triggers
//     (observe_endogenous_encounter, writing own head->output transition within the frontier's
//     own context bank) and (b) state-dependent tension-driven 2-hop consolidation sweeps,
//     strictly provenance-capped (max_endo_frob_norm) with zero external evidence credit.
//
// Integrity guarantees:
//   - Cadence-invariant habituation decay (tracks last_decay_ms independently per cue).
//   - Complete behavioral state serialization (V4AS v3) with fail-closed deserialization.

#include "../common/v4_types.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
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
    float eta_encounter       = 0.25f;  // bounded step size for living endogenous feedback writes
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
    static constexpr uint32_t kDim      = V4_PROJ32_DIM;  // 32
    static constexpr size_t   kMaxCues  = 64u;
    static constexpr size_t   kMaxBanks = 16u;

    explicit ActivitySilentTrace(const ActivitySilentConfig& cfg = ActivitySilentConfig{});

    bool enabled() const { return cfg_.enabled; }
    void set_config(const ActivitySilentConfig& cfg);
    ActivitySilentConfig config() const;

    // Conservative scope bucket mapping: strictly isolates DIRECT, REPORTED, DEPICTED/FICTIONAL, ARCHIVE, OTHER.
    static uint8_t scope_bucket_of(uint8_t scope_kind);

    // Record an observed transition z_prev -> z_curr strictly within its (scope_bucket, time_domain_id) bank.
    // Conservatively declines mixed-bank transitions when prev and curr differ in scope_bucket or time_domain_id.
    float observe_transition(const float z_prev[V4_DIM],
                             const float z_curr[V4_DIM],
                             uint32_t prev_time_domain_id,
                             uint8_t prev_scope_kind,
                             uint32_t curr_time_domain_id,
                             uint8_t curr_scope_kind,
                             uint64_t lifetime_ms,
                             uint64_t public_release_seq);

    // Convenience overload when both endpoints are known to share (time_domain_id, scope_kind).
    float observe_transition(const float z_prev[V4_DIM],
                             const float z_curr[V4_DIM],
                             uint32_t time_domain_id,
                             uint8_t scope_kind,
                             uint64_t lifetime_ms,
                             uint64_t public_release_seq) {
        return observe_transition(z_prev, z_curr, time_domain_id, scope_kind,
                                  time_domain_id, scope_kind, lifetime_ms, public_release_seq);
    }

    // Reciprocal feedback write: living IMAGINED transition writes a bounded, provenance-capped
    // update into W_endo_ strictly within its own (scope_bucket, time_domain_id) bank.
    // Conservatively declines mixed-bank encounters when from and to differ in scope_bucket or time_domain_id.
    bool observe_endogenous_encounter(const float z_from[V4_DIM],
                                      const float z_to[V4_DIM],
                                      float encounter_strength,
                                      uint32_t from_time_domain_id,
                                      uint8_t from_scope_kind,
                                      uint32_t to_time_domain_id,
                                      uint8_t to_scope_kind,
                                      uint64_t lifetime_ms,
                                      uint64_t max_public_release_seq);

    bool observe_endogenous_encounter(const float z_from[V4_DIM],
                                      const float z_to[V4_DIM],
                                      float encounter_strength,
                                      uint32_t time_domain_id,
                                      uint8_t scope_kind,
                                      uint64_t lifetime_ms,
                                      uint64_t max_public_release_seq) {
        return observe_endogenous_encounter(z_from, z_to, encounter_strength,
                                            time_domain_id, scope_kind,
                                            time_domain_id, scope_kind,
                                            lifetime_ms, max_public_release_seq);
    }

    // State-dependent endogenous consolidation with cadence-invariant habituation decay.
    // Sweeps strictly within each isolated context bank (never mixes across banks).
    bool maybe_tension_sweep(uint64_t lifetime_ms, uint64_t seq_cap);

    // Query continuous activity-silent continuation strictly from the matching context bank.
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

    struct ContextBank {
        uint8_t  scope_bucket           = 0u;
        uint8_t  pad[3]                 = {0};
        uint32_t time_domain_id         = 1u;
        uint64_t mu_count               = 0;
        uint64_t obs_writes             = 0;
        uint64_t max_public_release_seq = 0;
        float    mu32[kDim]{};
        float    W_obs[kDim * kDim]{};
        float    W_endo[kDim * kDim]{};
        std::vector<CueEntry> cues;
        size_t   cue_cursor             = 0;
    };

    ContextBank* find_bank_locked(uint8_t scope_bucket, uint32_t time_domain_id);
    const ContextBank* find_bank_locked(uint8_t scope_bucket, uint32_t time_domain_id) const;
    ContextBank* get_or_create_bank_locked(uint8_t scope_bucket, uint32_t time_domain_id);
    static void project_centered(const ContextBank& bank, const float z[V4_DIM], float out[kDim]);
    static void update_mean(ContextBank& bank, const float z[V4_DIM]);
    static float apply_mat(const float W[kDim * kDim], const float x[kDim], float out[kDim]);
    static void delta_write(float W[kDim * kDim], const float key[kDim], const float val[kDim], float eta);
    static float frob_norm(const float W[kDim * kDim]);
    static void cap_frob_norm(float W[kDim * kDim], float max_norm);
    void refresh_aggregate_norms_locked();

    mutable std::shared_mutex mu_;
    ActivitySilentConfig cfg_;
    std::vector<ContextBank> banks_;
    uint64_t sham_rng_ = 0xC03A5715ULL;
    uint64_t last_sweep_ms_ = 0;
    mutable ActivitySilentStats stats_{};
    mutable std::atomic<uint64_t> atomic_queries_{0ULL};
    mutable std::atomic<uint64_t> atomic_query_hits_{0ULL};
    mutable std::atomic<uint64_t> atomic_scope_rejects_{0ULL};
};

}  // namespace v4
