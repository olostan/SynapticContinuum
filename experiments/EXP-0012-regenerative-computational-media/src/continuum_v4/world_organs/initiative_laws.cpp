#include "initiative_laws.hpp"

#include <cmath>
#include <cstring>

namespace v4 {

namespace {

constexpr uint32_t kGcSerMagic = 0x47433456u;  // "V4CG"
constexpr uint32_t kE0SerMagic = 0x45303456u;  // "V40E"
constexpr uint32_t kInitSerVer = 1u;
constexpr uint32_t kGcSerVer   = 2u;

struct GcSampleV1 {
    float       features[V4_GC_FEAT_DIM];
    float       loss_baseline       = 0.0f;
    float       loss_augmented      = 0.0f;
    float       loss_observed_by_dl = 0.0f;
    float       propensity          = 1.0f;
    DispatchArm arm                 = DispatchArm::NOOP;
    bool        outcome_known       = true;
    uint64_t    public_release_seq  = 0;
};

template <typename T>
inline void ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
inline bool des_pod(const uint8_t* data, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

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
// GcLaw (content & dispatch value + smooth propensity + persistence)
// ---------------------------------------------------------------------------
GcLaw::GcLaw() { reset(); }

void GcLaw::reset() {
    samples_.clear();
    std::memset(w_, 0, sizeof(w_));
    b_ = 0.0f;
    smooth_propensity_ = 0.5f;
    fitted_ = false;
}

void GcLaw::add_sample(const GcSample& s) {
    if (samples_.size() >= 4096u) samples_.erase(samples_.begin());
    samples_.push_back(s);
    const float obs_a = (s.arm == DispatchArm::ACTUAL) ? 1.0f : 0.0f;
    smooth_propensity_ = v4_clamp(0.95f * smooth_propensity_ + 0.05f * obs_a, 0.05f, 0.95f);
}

bool GcLaw::fit_ridge(float lambda) {
    std::vector<size_t> valid;
    for (size_t i = 0; i < samples_.size(); ++i) {
        if (samples_[i].outcome_known &&
            samples_[i].paired_counterfactual &&
            v4_isfinite(samples_[i].loss_baseline) &&
            v4_isfinite(samples_[i].loss_augmented)) {
            valid.push_back(i);
        }
    }
    if (valid.size() < 2) return false;
    const uint32_t f = V4_GC_FEAT_DIM + 1u;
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
            for (uint32_t b = 0; b < f; ++b) H[static_cast<size_t>(a) * f + b] += x[a] * x[b];
        }
    }
    const double lam = static_cast<double>(v4_maxf(1e-4f, lambda));
    for (uint32_t a = 0; a < V4_GC_FEAT_DIM; ++a) H[static_cast<size_t>(a) * f + a] += lam;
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
                           float cost, float explore_prob, float u_rand) const {
    if (predict_benefit(features) > cost) return true;
    const float cap_eps = v4_clamp(explore_prob, 0.0f, 1.0f);
    return (u_rand >= 0.0f && u_rand < cap_eps);
}

GcDispatchStats GcLaw::compute_dispatch_value() const {
    GcDispatchStats st;
    st.smooth_propensity = smooth_propensity_;
    double sum_act = 0.0, w_act = 0.0, sum_noop = 0.0, w_noop = 0.0, sum_sham = 0.0;
    for (const auto& s : samples_) {
        if (!s.outcome_known) { ++st.n_censored; continue; }
        const double inv_p = 1.0 / static_cast<double>(v4_maxf(0.05f, s.propensity));
        const double loss = static_cast<double>(s.loss_observed_by_dl);
        switch (s.arm) {
            case DispatchArm::ACTUAL:  ++st.n_actual;  sum_act += loss * inv_p; w_act += inv_p; break;
            case DispatchArm::NOOP:    ++st.n_noop;    sum_noop += loss * inv_p; w_noop += inv_p; break;
            case DispatchArm::SHAM:    ++st.n_sham;    sum_sham += loss; break;
            case DispatchArm::PASSIVE: ++st.n_passive; break;
        }
    }
    if (w_act > 0.0) st.mean_actual_loss = static_cast<float>(sum_act / w_act);
    if (w_noop > 0.0) st.mean_noop_loss = static_cast<float>(sum_noop / w_noop);
    if (st.n_sham > 0) st.mean_sham_loss = static_cast<float>(sum_sham / static_cast<double>(st.n_sham));
    if (w_act > 0.0 && w_noop > 0.0) st.ipw_value_gain = st.mean_noop_loss - st.mean_actual_loss;
    return st;
}

void GcLaw::serialize_state(std::vector<uint8_t>& out) const {
    ser_pod(out, kGcSerMagic);
    ser_pod(out, kGcSerVer);
    ser_pod(out, w_);
    ser_pod(out, b_);
    ser_pod(out, smooth_propensity_);
    const uint8_t fb = fitted_ ? 1u : 0u;
    ser_pod(out, fb);
    const uint32_t ns = static_cast<uint32_t>(samples_.size());
    ser_pod(out, ns);
    for (const auto& s : samples_) ser_pod(out, s);
}

bool GcLaw::deserialize_state(const uint8_t* data, size_t len, size_t* out_bytes_read) {
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!des_pod(data, len, off, magic) || !des_pod(data, len, off, ver)) return false;
    if (magic != kGcSerMagic || (ver != 1u && ver != kGcSerVer)) return false;
    uint8_t fb = 0; uint32_t ns = 0;
    if (!des_pod(data, len, off, w_) || !des_pod(data, len, off, b_) ||
        !des_pod(data, len, off, smooth_propensity_) || !des_pod(data, len, off, fb) ||
        !des_pod(data, len, off, ns) || ns > 4096u) return false;
    fitted_ = (fb != 0);
    samples_.resize(ns);
    if (ver == 1u) {
        for (uint32_t i = 0; i < ns; ++i) {
            GcSampleV1 v1{};
            if (!des_pod(data, len, off, v1)) return false;
            GcSample s{};
            std::memcpy(s.features, v1.features, sizeof(s.features));
            s.loss_baseline = v1.loss_baseline;
            s.loss_augmented = v1.loss_augmented;
            s.loss_observed_by_dl = v1.loss_observed_by_dl;
            s.propensity = v1.propensity;
            s.arm = v1.arm;
            s.outcome_known = v1.outcome_known;
            s.paired_counterfactual = (v1.arm == DispatchArm::ACTUAL);
            s.public_release_seq = v1.public_release_seq;
            samples_[i] = s;
        }
    } else {
        for (uint32_t i = 0; i < ns; ++i) {
            if (!des_pod(data, len, off, samples_[i])) return false;
        }
    }
    if (out_bytes_read) *out_bytes_read = off;
    return true;
}

// ---------------------------------------------------------------------------
// GInternalLaw
// ---------------------------------------------------------------------------
GInternalDecision GInternalLaw::evaluate(float u_dispersion, float s_relevance_disp,
                                         float m_readiness, float r_inq_habituation,
                                         float cap_cost, float threshold) {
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
// E0Law (bounded trace cap 2048 + persistence)
// ---------------------------------------------------------------------------
E0Law::E0Law(float tau_ms, float threshold)
    : tau_ms_(tau_ms > 1.0f ? tau_ms : V4_E0_TAU_MS), threshold_(threshold) {}

void E0Law::reset() {
    traces_.clear();
    stats_ = E0Stats{};
}

void E0Law::evict_oldest_trace_if_full() {
    if (traces_.size() < V4_E0_TRACE_CAP) return;
    auto oldest = traces_.begin();
    for (auto it = traces_.begin(); it != traces_.end(); ++it) {
        if (it->second.updated_ms < oldest->second.updated_ms) oldest = it;
    }
    if (oldest != traces_.end()) traces_.erase(oldest);
}

float E0Law::current_trace(uint64_t context_key, uint64_t now_ms) const {
    auto it = traces_.find(context_key);
    if (it == traces_.end()) return 0.0f;
    const double dt = (now_ms > it->second.updated_ms)
                          ? static_cast<double>(now_ms - it->second.updated_ms) : 0.0;
    return static_cast<float>(it->second.val * std::exp(-dt / static_cast<double>(tau_ms_)));
}

E0Decision E0Law::evaluate_and_maybe_attempt(uint64_t context_key, uint64_t now_ms,
                                             float relevance, float m_readiness, float d1_pref) {
    E0Decision dec;
    const float r_expr = current_trace(context_key, now_ms);
    dec.e_score = v4_clamp(relevance + 0.2f * m_readiness + 0.2f * d1_pref - 0.5f * r_expr, 0.0f, 1.0f);
    if (dec.e_score > threshold_) {
        dec.choose_express = true;
        dec.withheld = false;
        const float next_r = v4_clamp(r_expr + 0.5f * (1.0f - r_expr), 0.0f, 1.0f);
        if (traces_.find(context_key) == traces_.end()) evict_oldest_trace_if_full();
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

void E0Law::serialize_state(std::vector<uint8_t>& out) const {
    ser_pod(out, kE0SerMagic);
    ser_pod(out, kInitSerVer);
    ser_pod(out, tau_ms_);
    ser_pod(out, threshold_);
    ser_pod(out, stats_);
    const uint32_t nt = static_cast<uint32_t>(traces_.size());
    ser_pod(out, nt);
    for (const auto& kv : traces_) { ser_pod(out, kv.first); ser_pod(out, kv.second); }
}

bool E0Law::deserialize_state(const uint8_t* data, size_t len) {
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!des_pod(data, len, off, magic) || !des_pod(data, len, off, ver)) return false;
    if (magic != kE0SerMagic || ver != kInitSerVer) return false;
    uint32_t nt = 0;
    if (!des_pod(data, len, off, tau_ms_) || !des_pod(data, len, off, threshold_) ||
        !des_pod(data, len, off, stats_) || !des_pod(data, len, off, nt) || nt > V4_E0_TRACE_CAP) {
        return false;
    }
    traces_.clear();
    for (uint32_t i = 0; i < nt; ++i) {
        uint64_t k = 0; TraceEntry te;
        if (!des_pod(data, len, off, k) || !des_pod(data, len, off, te)) return false;
        traces_[k] = te;
    }
    return true;
}

// ---------------------------------------------------------------------------
// FmSelfModPredictor (action-conditioned + per-action uncertainty)
// ---------------------------------------------------------------------------
FmSelfModPredictor::FmSelfModPredictor() {
    std::memset(w_, 0, sizeof(w_));
    for (uint32_t a = 0; a < V4_FM_NUM_ACTIONS; ++a) action_std_[a] = 1.0f;
}

void FmSelfModPredictor::record_transition(const float m_before[V4_M_DIM],
                                           const float m_after[V4_M_DIM],
                                           uint32_t action_code, float dt_ms) {
    record_transition(m_before, m_after, 0ULL, action_code, dt_ms);
}

void FmSelfModPredictor::record_transition(const float m_before[V4_M_DIM],
                                           const float m_after[V4_M_DIM],
                                           uint64_t /*context_sig_bucket*/,
                                           uint32_t action_code, float dt_ms) {
    Sample s{};
    for (uint32_t i = 0; i < V4_M_DIM; ++i) {
        s.x[i] = v4_clamp(m_before[i], -1.0f, 1.0f);
        s.dy[i] = v4_clamp(m_after[i] - m_before[i], -2.0f, 2.0f);
    }
    s.action_code = action_code % V4_FM_NUM_ACTIONS;
    s.x[V4_M_DIM + s.action_code] = 1.0f;                                  // one-hot action[0..6]
    s.x[V4_M_DIM + V4_FM_NUM_ACTIONS]     = v4_clamp(dt_ms * 0.001f, 0.0f, 10.0f);
    s.x[V4_M_DIM + V4_FM_NUM_ACTIONS + 1] = 1.0f;                          // bias term
    if (samples_.size() >= 1024u) samples_.erase(samples_.begin());
    samples_.push_back(s);
}

bool FmSelfModPredictor::fit_ridge(float lambda) {
    if (samples_.size() < 2) return false;
    constexpr uint32_t F = kFmFeatDim;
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
    for (uint32_t a = 0; a + 1u < F; ++a) H[static_cast<size_t>(a) * F + a] += lam;
    H[static_cast<size_t>(F - 1u) * F + (F - 1u)] += 1e-6;  // unpenalized bias
    if (!small_cholesky_solve(H, F, rhs, V4_M_DIM)) return false;
    for (uint32_t d = 0; d < V4_M_DIM; ++d) {
        for (uint32_t a = 0; a < F; ++a) {
            w_[d][a] = static_cast<float>(rhs[static_cast<size_t>(a) * V4_M_DIM + d]);
        }
    }
    fitted_ = true;

    double sse[V4_FM_NUM_ACTIONS] = {0};
    uint32_t cnt[V4_FM_NUM_ACTIONS] = {0};
    for (const auto& s : samples_) {
        for (uint32_t d = 0; d < V4_M_DIM; ++d) {
            float acc = 0.0f;
            for (uint32_t a = 0; a < F; ++a) acc += w_[d][a] * s.x[a];
            const double err = static_cast<double>(s.dy[d] - acc);
            sse[s.action_code] += err * err;
        }
        ++cnt[s.action_code];
    }
    for (uint32_t a = 0; a < V4_FM_NUM_ACTIONS; ++a) {
        action_std_[a] = (cnt[a] > 0)
                             ? static_cast<float>(std::sqrt(sse[a] / (cnt[a] * V4_M_DIM)))
                             : 1.0f;
    }
    return true;
}

void FmSelfModPredictor::predict_delta_m(const float m_now[V4_M_DIM],
                                         uint32_t action_code, float dt_ms,
                                         float out_delta_m[V4_M_DIM]) const {
    if (!fitted_) { std::memset(out_delta_m, 0, sizeof(float) * V4_M_DIM); return; }
    constexpr uint32_t F = kFmFeatDim;
    float x[F] = {0};
    for (uint32_t i = 0; i < V4_M_DIM; ++i) x[i] = v4_clamp(m_now[i], -1.0f, 1.0f);
    x[V4_M_DIM + (action_code % V4_FM_NUM_ACTIONS)] = 1.0f;
    x[V4_M_DIM + V4_FM_NUM_ACTIONS]     = v4_clamp(dt_ms * 0.001f, 0.0f, 10.0f);
    x[V4_M_DIM + V4_FM_NUM_ACTIONS + 1] = 1.0f;
    for (uint32_t d = 0; d < V4_M_DIM; ++d) {
        float acc = 0.0f;
        for (uint32_t a = 0; a < F; ++a) acc += w_[d][a] * x[a];
        out_delta_m[d] = v4_clamp(acc, -2.0f, 2.0f);
    }
}

void FmSelfModPredictor::serialize_state(std::vector<uint8_t>& out) const {
    constexpr uint32_t kFmSerMagic = 0x464D3456u;  // "V4MF"
    ser_pod(out, kFmSerMagic);
    ser_pod(out, kInitSerVer);
    ser_pod(out, w_);
    ser_pod(out, action_std_);
    const uint8_t fb = fitted_ ? 1u : 0u;
    ser_pod(out, fb);
    const uint32_t ns = static_cast<uint32_t>(samples_.size());
    ser_pod(out, ns);
    for (const auto& s : samples_) ser_pod(out, s);
}

bool FmSelfModPredictor::deserialize_state(const uint8_t* data, size_t len) {
    constexpr uint32_t kFmSerMagic = 0x464D3456u;
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!des_pod(data, len, off, magic) || !des_pod(data, len, off, ver)) return false;
    if (magic != kFmSerMagic || ver != kInitSerVer) return false;
    uint8_t fb = 0; uint32_t ns = 0;
    if (!des_pod(data, len, off, w_) || !des_pod(data, len, off, action_std_) ||
        !des_pod(data, len, off, fb) || !des_pod(data, len, off, ns) || ns > 1024u) {
        return false;
    }
    fitted_ = (fb != 0);
    samples_.resize(ns);
    for (uint32_t i = 0; i < ns; ++i) {
        if (!des_pod(data, len, off, samples_[i])) return false;
    }
    return true;
}

float FmSelfModPredictor::predict_action_desirability(const float m_now[V4_M_DIM],
                                                      const float target_m_dir[V4_M_DIM],
                                                      uint32_t action_code,
                                                      float dt_ms,
                                                      float out_delta_m[V4_M_DIM],
                                                      float& out_uncertainty) const {
    predict_delta_m(m_now, action_code, dt_ms, out_delta_m);
    out_uncertainty = action_uncertainty(action_code);
    double dot = 0.0, t2 = 0.0;
    for (uint32_t i = 0; i < V4_M_DIM; ++i) {
        dot += static_cast<double>(out_delta_m[i]) * static_cast<double>(target_m_dir[i]);
        t2  += static_cast<double>(target_m_dir[i]) * static_cast<double>(target_m_dir[i]);
    }
    const double tnorm = std::sqrt(t2);
    return (tnorm > 1e-6) ? static_cast<float>(dot / tnorm) : 0.0f;
}

float FmSelfModPredictor::action_uncertainty(uint32_t action_code) const {
    return action_std_[action_code % V4_FM_NUM_ACTIONS];
}

}  // namespace v4
