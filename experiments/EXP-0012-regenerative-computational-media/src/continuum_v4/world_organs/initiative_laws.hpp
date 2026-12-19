#pragma once
// SynapticContinuum V4 — Initiative & Expression Laws (W9).
// Implements:
//   - G_c: content value paired shadow (loss_base - loss_aug) + randomized dispatch
//          cohort IPW value estimator + regularized affine ridge gate.
//   - G_internal: non-horizon focus priority q = 0.5*u + 0.3*s + 0.2*clip(M_ready) - 0.3*r - cost.
//   - E0: optional native expression e = clip(rel + 0.2*M_ready + 0.2*d1_pref - 0.5*r_expr, 0, 1)
//         with separate r_expr lazy trace (tau=30s) and attempt != delivery != reply.
//   - GroupActionOutcome (G <= 4) & FmSelfModPredictor (async measured delta_M).

#include "../common/v4_types.hpp"

#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace v4 {

constexpr uint32_t V4_GC_FEAT_DIM     = 16u;
constexpr float    V4_GINTR_THRESHOLD = 0.30f;
constexpr float    V4_E0_THRESHOLD    = 0.60f;
constexpr float    V4_E0_TAU_MS       = 30000.0f;

enum class DispatchArm : uint8_t {
    NOOP    = 0,
    ACTUAL  = 1,
    SHAM    = 2,
    PASSIVE = 3
};

struct GcSample {
    float       features[V4_GC_FEAT_DIM];
    float       loss_baseline      = 0.0f;
    float       loss_augmented     = 0.0f;
    float       loss_observed_by_dl = 0.0f;
    float       propensity         = 1.0f;
    DispatchArm arm                = DispatchArm::NOOP;
    bool        outcome_known      = true;
    uint64_t    public_release_seq = 0;

    GcSample() { std::memset(features, 0, sizeof(features)); }
};

struct GcDispatchStats {
    size_t n_actual         = 0;
    size_t n_noop           = 0;
    size_t n_sham           = 0;
    size_t n_passive        = 0;
    size_t n_censored       = 0;
    float  mean_actual_loss = 0.0f;
    float  mean_noop_loss   = 0.0f;
    float  mean_sham_loss   = 0.0f;
    float  ipw_value_gain   = 0.0f;  // mean_noop - mean_actual (IPW-weighted)
};

class GcLaw {
public:
    GcLaw();

    void reset();
    void add_sample(const GcSample& s);
    bool fit_ridge(float lambda = 1.0f);

    float predict_benefit(const float features[V4_GC_FEAT_DIM]) const;
    bool  should_inquire(const float features[V4_GC_FEAT_DIM],
                         float cost = 0.05f,
                         float explore_prob = 0.0f,
                         float u_rand = 1.0f) const;

    GcDispatchStats compute_dispatch_value() const;
    size_t sample_count() const { return samples_.size(); }
    bool is_fitted() const { return fitted_; }

private:
    std::vector<GcSample> samples_;
    float w_[V4_GC_FEAT_DIM];
    float b_ = 0.0f;
    bool  fitted_ = false;
};

struct GInternalDecision {
    float q_score        = 0.0f;
    bool  choose_inquire = false;
    bool  withheld       = true;
};

class GInternalLaw {
public:
    static GInternalDecision evaluate(float u_dispersion,
                                      float s_relevance_disp,
                                      float m_readiness,
                                      float r_inq_habituation,
                                      float cap_cost = 0.05f,
                                      float threshold = V4_GINTR_THRESHOLD);
};

struct E0Decision {
    float e_score        = 0.0f;
    bool  choose_express = false;
    bool  withheld       = true;
    float trace_after    = 0.0f;
};

struct E0Stats {
    uint64_t attempts   = 0;
    uint64_t withholds  = 0;
    uint64_t deliveries = 0;
    uint64_t replies    = 0;
};

// Optional native expression law with separate r_expr lazy trace (tau = 30s).
// Attempt != delivery != reply; zero reply-count reward!
class E0Law {
public:
    explicit E0Law(float tau_ms = V4_E0_TAU_MS, float threshold = V4_E0_THRESHOLD);

    float current_trace(uint64_t context_key, uint64_t now_ms) const;

    E0Decision evaluate_and_maybe_attempt(uint64_t context_key,
                                          uint64_t now_ms,
                                          float relevance,
                                          float m_readiness,
                                          float d1_pref);

    void record_delivery() { ++stats_.deliveries; }
    void record_reply() { ++stats_.replies; }
    const E0Stats& stats() const { return stats_; }
    void reset();

private:
    struct TraceEntry {
        float    val        = 0.0f;
        uint64_t updated_ms = 0;
    };
    float tau_ms_    = V4_E0_TAU_MS;
    float threshold_ = V4_E0_THRESHOLD;
    std::unordered_map<uint64_t, TraceEntry> traces_;
    E0Stats stats_;
};

// Bounded group-conditioned (G <= 4) alternative outcome comparator.
struct GroupActionOutcome {
    uint32_t member_count = 0;
    uint32_t action_code  = 0;
    float    pred_cos_err_action[4] = {0, 0, 0, 0};
    float    pred_cos_err_noop[4]   = {0, 0, 0, 0};

    float mean_action_advantage() const {
        if (member_count == 0) return 0.0f;
        const uint32_t n = member_count > 4u ? 4u : member_count;
        float sum = 0.0f;
        for (uint32_t i = 0; i < n; ++i) {
            sum += (pred_cos_err_noop[i] - pred_cos_err_action[i]);
        }
        return sum / static_cast<float>(n);
    }
};

// Lightweight F_m self-modulation predictor using async measured delta_M.
class FmSelfModPredictor {
public:
    FmSelfModPredictor();

    void record_transition(const float m_before[V4_M_DIM],
                           const float m_after[V4_M_DIM],
                           uint32_t action_code,
                           float dt_ms);

    bool fit_ridge(float lambda = 1.0f);
    void predict_delta_m(const float m_now[V4_M_DIM],
                         uint32_t action_code,
                         float dt_ms,
                         float out_delta_m[V4_M_DIM]) const;
    size_t sample_count() const { return samples_.size(); }

private:
    struct Sample {
        float x[V4_M_DIM + 2];  // M[6], action_norm, dt_sec
        float dy[V4_M_DIM];
    };
    std::vector<Sample> samples_;
    float w_[V4_M_DIM][V4_M_DIM + 2];
    bool  fitted_ = false;
};

}  // namespace v4
