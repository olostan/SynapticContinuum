#pragma once
// SynapticContinuum V4 — Initiative & Expression Laws (W9 / Wave B1.3).
// Implements:
//   - G_c: content value paired shadow (loss_base - loss_aug) + randomized dispatch
//          cohort IPW value estimator + smooth propensity tracking + serialize/deserialize.
//   - G_internal: non-horizon focus priority q = 0.5*u + 0.3*s + 0.2*clip(M_ready) - 0.3*r - cost.
//   - E0: optional native expression e = clip(rel + 0.2*M_ready + 0.2*d1_pref - 0.5*r_expr, 0, 1)
//         with separate r_expr lazy trace (tau=30s, cap 2048) + serialize/deserialize.
//   - GroupActionOutcome (G <= 4) & action-conditioned FmSelfModPredictor with per-action
//     residual std uncertainty and multidimensional predict_action_desirability().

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
constexpr size_t   V4_E0_TRACE_CAP    = 2048u;
constexpr uint32_t V4_FM_NUM_ACTIONS  = 7u;  // WorldAction 0..6

enum class DispatchArm : uint8_t {
    NOOP    = 0,
    ACTUAL  = 1,
    SHAM    = 2,
    PASSIVE = 3
};

struct GcSample {
    float       features[V4_GC_FEAT_DIM];
    float       loss_baseline         = 0.0f;
    float       loss_augmented        = 0.0f;
    float       loss_observed_by_dl   = 0.0f;
    float       propensity            = 1.0f;
    DispatchArm arm                   = DispatchArm::NOOP;
    bool        outcome_known         = true;
    bool        paired_counterfactual = true;
    uint64_t    public_release_seq    = 0;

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
    float  ipw_value_gain   = 0.0f;
    float  smooth_propensity = 0.5f;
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
    float smooth_propensity() const { return smooth_propensity_; }
    size_t sample_count() const { return samples_.size(); }
    bool is_fitted() const { return fitted_; }

    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len, size_t* out_bytes_read = nullptr);

private:
    std::vector<GcSample> samples_;
    float w_[V4_GC_FEAT_DIM];
    float b_                 = 0.0f;
    float smooth_propensity_ = 0.5f;
    bool  fitted_            = false;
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
    size_t trace_count() const { return traces_.size(); }
    void reset();

    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

private:
    struct TraceEntry {
        float    val        = 0.0f;
        uint64_t updated_ms = 0;
    };
    void evict_oldest_trace_if_full();

    float tau_ms_    = V4_E0_TAU_MS;
    float threshold_ = V4_E0_THRESHOLD;
    std::unordered_map<uint64_t, TraceEntry> traces_;
    E0Stats stats_;
};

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

// Action-conditioned F_m self-modulation predictor with per-action residual std
// uncertainty and multidimensional M alignment desirability.
class FmSelfModPredictor {
public:
    FmSelfModPredictor();

    // Legacy 4-arg overload (context_sig_bucket = 0)
    void record_transition(const float m_before[V4_M_DIM],
                           const float m_after[V4_M_DIM],
                           uint32_t action_code,
                           float dt_ms);

    void record_transition(const float m_before[V4_M_DIM],
                           const float m_after[V4_M_DIM],
                           uint64_t context_sig_bucket,
                           uint32_t action_code,
                           float dt_ms);

    bool fit_ridge(float lambda = 1.0f);

    void predict_delta_m(const float m_now[V4_M_DIM],
                         uint32_t action_code,
                         float dt_ms,
                         float out_delta_m[V4_M_DIM]) const;

    // Multidimensional M alignment score (dot(pred_delta_m, target_m_dir) / ||target_m_dir||),
    // NOT a global scalar reward. Also populates per-action residual std uncertainty.
    float predict_action_desirability(const float m_now[V4_M_DIM],
                                      const float target_m_dir[V4_M_DIM],
                                      uint32_t action_code,
                                      float dt_ms,
                                      float out_delta_m[V4_M_DIM],
                                      float& out_uncertainty) const;

    float action_uncertainty(uint32_t action_code) const;
    size_t sample_count() const { return samples_.size(); }

    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

private:
    static constexpr uint32_t kFmFeatDim = V4_M_DIM + V4_FM_NUM_ACTIONS + 2u;  // 15: M[6], one_hot[7], dt_sec, 1.0
    struct Sample {
        float    x[kFmFeatDim];
        float    dy[V4_M_DIM];
        uint32_t action_code = 0;
    };
    std::vector<Sample> samples_;
    float w_[V4_M_DIM][kFmFeatDim];
    float action_std_[V4_FM_NUM_ACTIONS];
    bool  fitted_ = false;
};

}  // namespace v4
