#include "initiative_laws.hpp"

#include <cmath>
#include <cstring>

namespace v4 {

namespace {

inline bool small_cholesky_solve(std::vector<double>& A,
                                 uint32_t n,
                                 std::vector<double>& B,
                                 uint32_t k) {
    std::vector<double> L(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double s = A[static_cast<size_t>(i) * n + j];
            for (uint32_t p = 0; p < j; ++p) {
                s -= L[static_cast<size_t>(i) * n + p] * L[static_cast<size_t>(j) * n + p];
            }
            if (i == j) {
                if (s <= 1e-12 || !std::isfinite(s)) return false;
                L[static_cast<size_t>(i) * n + j] = std::sqrt(s);
            } else {
                L[static_cast<size_t>(i) * n + j] = s / L[static_cast<size_t>(j) * n + j];
            }
        }
    }
    std::vector<double> y(n, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < n; ++i) {
            double s = B[static_cast<size_t>(i) * k + c];
            for (uint32_t p = 0; p < i; ++p) s -= L[static_cast<size_t>(i) * n + p] * y[p];
            y[i] = s / L[static_cast<size_t>(i) * n + i];
        }
        for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
            const uint32_t ui = static_cast<uint32_t>(i);
            double s = y[ui];
            for (uint32_t p = ui + 1u; p < n; ++p) {
                s -= L[static_cast<size_t>(p) * n + ui] * B[static_cast<size_t>(p) * k + c];
            }
            B[static_cast<size_t>(ui) * k + c] = s / L[static_cast<size_t>(ui) * n + ui];
        }
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// GcLaw (content & dispatch value)
// ---------------------------------------------------------------------------
GcLaw::GcLaw() { reset(); }

void GcLaw::reset() {
    samples_.clear();
    std::memset(w_, 0, sizeof(w_));
    b_ = 0.0f;
    fitted_ = false;
}

void GcLaw::add_sample(const GcSample& s) {
    if (samples_.size() >= 4096u) samples_.erase(samples_.begin());
    samples_.push_back(s);
}

bool GcLaw::fit_ridge(float lambda) {
    std::vector<size_t> valid;
    for (size_t i = 0; i < samples_.size(); ++i) {
        if (samples_[i].outcome_known &&
            v4_isfinite(samples_[i].loss_baseline) &&
            v4_isfinite(samples_[i].loss_augmented)) {
            valid.push_back(i);
        }
    }
    if (valid.size() < 2) return false;

    const uint32_t f = V4_GC_FEAT_DIM + 1u;  // +1 unpenalized bias
    std::vector<double> H(static_cast<size_t>(f) * f, 0.0);
    std::vector<double> rhs(f, 0.0);

    for (size_t si : valid) {
        const auto& s = samples_[si];
        const double y = static_cast<double>(s.loss_baseline - s.loss_augmented);
        double x[V4_GC_FEAT_DIM + 1u];
        for (uint32_t j = 0; j < V4_GC_FEAT_DIM; ++j) x[j] = static_cast<double>(s.features[j]);
        x[V4_GC_FEAT_DIM] = 1.0;
        for (uint32_t a = 0; a < f; ++a) {
            rhs[a] += x[a] * y;
            for (uint32_t b = 0; b < f; ++b) {
                H[static_cast<size_t>(a) * f + b] += x[a] * x[b];
            }
        }
    }
    const double lam = static_cast<double>(v4_maxf(1e-4f, lambda));
    for (uint32_t a = 0; a < V4_GC_FEAT_DIM; ++a) {
        H[static_cast<size_t>(a) * f + a] += lam;
    }
    H[static_cast<size_t>(V4_GC_FEAT_DIM) * f + V4_GC_FEAT_DIM] += 1e-6;

    if (!small_cholesky_solve(H, f, rhs, 1u)) return false;
    for (uint32_t j = 0; j < V4_GC_FEAT_DIM; ++j) w_[j] = static_cast<float>(rhs[j]);
    b_ = static_cast<float>(rhs[V4_GC_FEAT_DIM]);
    fitted_ = true;
    return true;
}

float GcLaw::predict_benefit(const float features[V4_GC_FEAT_DIM]) const {
    if (!fitted_) return 0.0f;
    float acc = b_;
    for (uint32_t j = 0; j < V4_GC_FEAT_DIM; ++j) acc += w_[j] * features[j];
    return v4_isfinite(acc) ? acc : 0.0f;
}

bool GcLaw::should_inquire(const float features[V4_GC_FEAT_DIM],
                           float cost,
                           float explore_prob,
                           float u_rand) const {
    const float pred = predict_benefit(features);
    if (pred > cost) return true;
    // Bounded exploratory sampling (v0 max 1% eligible prepared contexts)
    const float cap_eps = v4_clamp(explore_prob, 0.0f, 0.01f);
    return (u_rand >= 0.0f && u_rand < cap_eps);
}

GcDispatchStats GcLaw::compute_dispatch_value() const {
    GcDispatchStats st;
    double sum_act = 0.0, w_act = 0.0;
    double sum_noop = 0.0, w_noop = 0.0;
    double sum_sham = 0.0;
    for (const auto& s : samples_) {
        if (!s.outcome_known) {
            ++st.n_censored;
            continue;
        }
        const double inv_p = 1.0 / static_cast<double>(v4_maxf(0.05f, s.propensity));
        const double loss = static_cast<double>(s.loss_observed_by_dl);
        switch (s.arm) {
            case DispatchArm::ACTUAL:
                ++st.n_actual;
                sum_act += loss * inv_p;
                w_act += inv_p;
                break;
            case DispatchArm::NOOP:
                ++st.n_noop;
                sum_noop += loss * inv_p;
                w_noop += inv_p;
                break;
            case DispatchArm::SHAM:
                ++st.n_sham;
                sum_sham += loss;
                break;
            case DispatchArm::PASSIVE:
                ++st.n_passive;
                break;
        }
    }
    if (w_act > 0.0) st.mean_actual_loss = static_cast<float>(sum_act / w_act);
    if (w_noop > 0.0) st.mean_noop_loss = static_cast<float>(sum_noop / w_noop);
    if (st.n_sham > 0) st.mean_sham_loss = static_cast<float>(sum_sham / static_cast<double>(st.n_sham));
    if (w_act > 0.0 && w_noop > 0.0) {
        st.ipw_value_gain = st.mean_noop_loss - st.mean_actual_loss;
    }
    return st;
}

// ---------------------------------------------------------------------------
// GInternalLaw (no world horizon required)
// ---------------------------------------------------------------------------
GInternalDecision GInternalLaw::evaluate(float u_dispersion,
                                         float s_relevance_disp,
                                         float m_readiness,
                                         float r_inq_habituation,
                                         float cap_cost,
                                         float threshold) {
    GInternalDecision d;
    const float u = v4_clamp(u_dispersion, 0.0f, 1.0f);
    const float s = v4_clamp(s_relevance_disp, 0.0f, 1.0f);
    const float m = v4_clamp(m_readiness, 0.0f, 1.0f);
    const float r = v4_clamp(r_inq_habituation, 0.0f, 1.0f);
    d.q_score = 0.5f * u + 0.3f * s + 0.2f * m - 0.3f * r - v4_maxf(0.0f, cap_cost);
    d.choose_inquire = (d.q_score > threshold);
    d.withheld = !d.choose_inquire;
    return d;
}

// ---------------------------------------------------------------------------
// E0Law (optional native expression, separate r_expr trace)
// ---------------------------------------------------------------------------
E0Law::E0Law(float tau_ms, float threshold)
    : tau_ms_(tau_ms > 1.0f ? tau_ms : V4_E0_TAU_MS), threshold_(threshold) {}

void E0Law::reset() {
    traces_.clear();
    stats_ = E0Stats{};
}

float E0Law::current_trace(uint64_t context_key, uint64_t now_ms) const {
    auto it = traces_.find(context_key);
    if (it == traces_.end()) return 0.0f;
    const double dt = (now_ms > it->second.updated_ms)
                          ? static_cast<double>(now_ms - it->second.updated_ms)
                          : 0.0;
    return static_cast<float>(it->second.val * std::exp(-dt / static_cast<double>(tau_ms_)));
}

E0Decision E0Law::evaluate_and_maybe_attempt(uint64_t context_key,
                                             uint64_t now_ms,
                                             float relevance,
                                             float m_readiness,
                                             float d1_pref) {
    E0Decision dec;
    const float r_expr = current_trace(context_key, now_ms);
    dec.e_score = v4_clamp(relevance + 0.2f * m_readiness + 0.2f * d1_pref - 0.5f * r_expr, 0.0f, 1.0f);
    if (dec.e_score > threshold_) {
        dec.choose_express = true;
        dec.withheld = false;
        // Pulse r_expr on accepted attempt ONLY (never on delivery/reply!)
        const float next_r = v4_clamp(r_expr + 0.5f * (1.0f - r_expr), 0.0f, 1.0f);
        traces_[context_key] = TraceEntry{next_r, now_ms};
        dec.trace_after = next_r;
        ++stats_.attempts;
    } else {
        dec.choose_express = false;
        dec.withheld = true;
        dec.trace_after = r_expr;
        ++stats_.withholds;
    }
    return dec;
}

// ---------------------------------------------------------------------------
// FmSelfModPredictor
// ---------------------------------------------------------------------------
FmSelfModPredictor::FmSelfModPredictor() {
    std::memset(w_, 0, sizeof(w_));
}

void FmSelfModPredictor::record_transition(const float m_before[V4_M_DIM],
                                           const float m_after[V4_M_DIM],
                                           uint32_t action_code,
                                           float dt_ms) {
    Sample s;
    for (uint32_t i = 0; i < V4_M_DIM; ++i) {
        s.x[i] = v4_clamp(m_before[i], -1.0f, 1.0f);
        s.dy[i] = v4_clamp(m_after[i] - m_before[i], -2.0f, 2.0f);
    }
    s.x[V4_M_DIM] = static_cast<float>(action_code) * 0.1f;
    s.x[V4_M_DIM + 1] = v4_clamp(dt_ms * 0.001f, 0.0f, 10.0f);
    if (samples_.size() >= 1024u) samples_.erase(samples_.begin());
    samples_.push_back(s);
}

bool FmSelfModPredictor::fit_ridge(float lambda) {
    if (samples_.size() < 2) return false;
    constexpr uint32_t F = V4_M_DIM + 2u;
    std::vector<double> H(static_cast<size_t>(F) * F, 0.0);
    std::vector<double> rhs(static_cast<size_t>(F) * V4_M_DIM, 0.0);
    for (const auto& s : samples_) {
        for (uint32_t a = 0; a < F; ++a) {
            for (uint32_t b = 0; b < F; ++b) {
                H[static_cast<size_t>(a) * F + b] += static_cast<double>(s.x[a]) * static_cast<double>(s.x[b]);
            }
            for (uint32_t d = 0; d < V4_M_DIM; ++d) {
                rhs[static_cast<size_t>(a) * V4_M_DIM + d] +=
                    static_cast<double>(s.x[a]) * static_cast<double>(s.dy[d]);
            }
        }
    }
    const double lam = static_cast<double>(v4_maxf(1e-4f, lambda));
    for (uint32_t a = 0; a < F; ++a) H[static_cast<size_t>(a) * F + a] += lam;
    if (!small_cholesky_solve(H, F, rhs, V4_M_DIM)) return false;
    for (uint32_t d = 0; d < V4_M_DIM; ++d) {
        for (uint32_t a = 0; a < F; ++a) {
            w_[d][a] = static_cast<float>(rhs[static_cast<size_t>(a) * V4_M_DIM + d]);
        }
    }
    fitted_ = true;
    return true;
}

void FmSelfModPredictor::predict_delta_m(const float m_now[V4_M_DIM],
                                         uint32_t action_code,
                                         float dt_ms,
                                         float out_delta_m[V4_M_DIM]) const {
    if (!fitted_) {
        std::memset(out_delta_m, 0, sizeof(float) * V4_M_DIM);
        return;
    }
    float x[V4_M_DIM + 2u];
    for (uint32_t i = 0; i < V4_M_DIM; ++i) x[i] = v4_clamp(m_now[i], -1.0f, 1.0f);
    x[V4_M_DIM] = static_cast<float>(action_code) * 0.1f;
    x[V4_M_DIM + 1u] = v4_clamp(dt_ms * 0.001f, 0.0f, 10.0f);
    for (uint32_t d = 0; d < V4_M_DIM; ++d) {
        float acc = 0.0f;
        for (uint32_t a = 0; a < V4_M_DIM + 2u; ++a) acc += w_[d][a] * x[a];
        out_delta_m[d] = v4_clamp(acc, -2.0f, 2.0f);
    }
}

}  // namespace v4
