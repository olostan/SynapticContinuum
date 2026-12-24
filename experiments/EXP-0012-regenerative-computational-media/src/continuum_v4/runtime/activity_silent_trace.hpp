#pragma once
// SynapticContinuum V4 — Campaign 03 Unified Activity-Silent Associative Trace.
//
// Unifies short-term priming (A1), surprise/habituation gating (A2), and
// endogenous 2-hop consolidation (A3) into one continuous, decaying,
// provenance-separated fast-weight operator in online-centered 32D space:
//   - W_obs_  (32x32, 4 KB): updated by surprise-gated delta rule on observed transitions.
//   - W_endo_ (32x32, 4 KB): updated ONLY by state-dependent tension-driven endogenous
//                            2-hop sweeps (strictly norm-capped; zero evidence credit).
//
// Supports partial-cue generalization (unlike exact ctx_sig_hash), legitimate quiet
// when unresolved tension is low, checkpoint serialization, and twin state transplant.

#include "../common/v4_types.hpp"

#include <cstdint>
#include <mutex>
#include <vector>

namespace v4 {

struct ActivitySilentConfig {
    bool  enabled             = false;
    bool  sham_sweep          = false;  // compute-matched random-target consolidation control
    bool  inhibit_sweeps      = false;  // observe only, zero endogenous 2-hop sweeps
    float decay_obs           = 0.995f;
    float eta_obs             = 0.65f;
    float eta_endo            = 0.55f;
    float alpha_endo_read     = 0.65f;  // weight of W_endo relative to W_obs at readout
    float tension_threshold   = 0.30f;
    float max_endo_frob_norm  = 3.5f;   // provenance cap: prevents self-confirming runaway
};

struct ActivitySilentStats {
    uint64_t obs_writes          = 0;
    uint64_t tension_checks      = 0;
    uint64_t tension_sweeps      = 0;
    uint64_t tension_quiet_skips = 0;
    uint64_t queries             = 0;
    uint64_t query_hits          = 0;
    float    last_surprise       = 0.0f;
    float    last_tension        = 0.0f;
    float    w_obs_frob          = 0.0f;
    float    w_endo_frob         = 0.0f;
    uint64_t max_public_release_seq = 0;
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
    // Returns empirical surprise in [0, 2].
    float observe_transition(const float z_prev[V4_DIM],
                             const float z_curr[V4_DIM],
                             uint64_t lifetime_ms,
                             uint64_t public_release_seq);

    // State-dependent endogenous opportunity: checks recent cues for unresolved 2-hop tension.
    // Returns true if a bounded endogenous sweep fired; false if genuinely quiet.
    bool maybe_tension_sweep(uint64_t lifetime_ms, uint64_t seq_cap);

    // Query continuous activity-silent continuation from partial cue z_head.
    // Returns true if trace signal exceeds threshold, filling out_z256 and out_strength.
    bool query_continuation(const float z_head[V4_DIM],
                            float out_z256[V4_DIM],
                            float& out_strength,
                            uint64_t* out_watermark = nullptr) const;

    ActivitySilentStats stats() const;

    void serialize(std::vector<uint8_t>& out) const;
    bool deserialize(const uint8_t* data, size_t len);
    void clear();

private:
    struct CueEntry {
        float    x[kDim]{};
        float    hab = 0.0f;
        uint64_t release_seq = 0;
        uint64_t last_ms = 0;
    };

    void project_centered_locked(const float z[V4_DIM], float out[kDim]) const;
    void update_mean_locked(const float z[V4_DIM]);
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
    ActivitySilentStats stats_{};
};

}  // namespace v4
