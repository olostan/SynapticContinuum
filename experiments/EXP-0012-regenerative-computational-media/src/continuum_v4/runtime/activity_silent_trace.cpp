// SynapticContinuum V4 — Campaign 03 Block 2 Unified Activity-Silent Associative Trace.

#include "activity_silent_trace.hpp"

#include "../common/v4_math_hd.hpp"
#include "../common/v4_records.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace v4 {

namespace {

constexpr uint32_t kAstMagic = 0x56344153u;  // "V4AS"
constexpr uint32_t kAstVer   = 2u;           // Block 2 complete behavioral state

float dot32(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t i = 0; i < ActivitySilentTrace::kDim; ++i) s += a[i] * b[i];
    return s;
}

float norm32(const float* a) {
    return std::sqrt(std::max(0.0f, dot32(a, a)));
}

void unit32(float* a) {
    float nm = norm32(a);
    if (nm > 1e-6f) {
        float inv = 1.0f / nm;
        for (uint32_t i = 0; i < ActivitySilentTrace::kDim; ++i) a[i] *= inv;
    }
}

float cos32(const float* a, const float* b) {
    float na = norm32(a), nb = norm32(b);
    if (na < 1e-6f || nb < 1e-6f) return 0.0f;
    return v4_clamp(dot32(a, b) / (na * nb), -1.0f, 1.0f);
}

template <typename T>
void ast_ser(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool ast_deser(const uint8_t* d, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, d + off, sizeof(T));
    off += sizeof(T);
    return true;
}

}  // namespace

ActivitySilentTrace::ActivitySilentTrace(const ActivitySilentConfig& cfg) : cfg_(cfg) {
    clear();
}

void ActivitySilentTrace::set_config(const ActivitySilentConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
}

ActivitySilentConfig ActivitySilentTrace::config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_;
}

void ActivitySilentTrace::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    std::memset(mu32_, 0, sizeof(mu32_));
    mu_count_ = 0;
    std::memset(W_obs_, 0, sizeof(W_obs_));
    std::memset(W_endo_, 0, sizeof(W_endo_));
    cues_.clear();
    cue_cursor_ = 0;
    sham_rng_ = 0xC03A5715ULL;
    last_sweep_ms_ = 0;
    dominant_time_domain_id_ = 1u;
    last_scope_kind_ = 0u;
    stats_ = ActivitySilentStats{};
}

bool ActivitySilentTrace::scope_compatible(uint8_t a, uint8_t b) {
    auto is_dep = [](uint8_t k) {
        const auto sk = static_cast<ScopeKind>(k);
        return sk == ScopeKind::DEPICTED_MEDIA || sk == ScopeKind::FICTIONAL_WORLD;
    };
    auto is_dir = [](uint8_t k) {
        return static_cast<ScopeKind>(k) == ScopeKind::DIRECT_OBSERVED;
    };
    if ((is_dep(a) && is_dir(b)) || (is_dep(b) && is_dir(a))) return false;
    return true;
}

void ActivitySilentTrace::update_mean_locked(const float z[V4_DIM]) {
    constexpr float p32_scale = 2.8284271247461903f;
    ++mu_count_;
    const float alpha = (mu_count_ < 32u) ? (1.0f / static_cast<float>(mu_count_)) : 0.03f;
    for (uint32_t i = 0; i < kDim; ++i) {
        mu32_[i] = (1.0f - alpha) * mu32_[i] + alpha * (z[i] * p32_scale);
    }
}

void ActivitySilentTrace::project_centered_locked(const float z[V4_DIM], float out[kDim]) const {
    constexpr float p32_scale = 2.8284271247461903f;
    const float use_mu = (mu_count_ >= 16u) ? 1.0f : 0.0f;
    for (uint32_t i = 0; i < kDim; ++i) {
        out[i] = z[i] * p32_scale - use_mu * mu32_[i];
    }
    unit32(out);
}

float ActivitySilentTrace::apply_mat(const float W[kDim * kDim], const float x[kDim], float out[kDim]) {
    for (uint32_t r = 0; r < kDim; ++r) {
        float s = 0.0f;
        const float* row = W + r * kDim;
        for (uint32_t c = 0; c < kDim; ++c) s += row[c] * x[c];
        out[r] = s;
    }
    float nm = norm32(out);
    if (nm > 1e-6f) {
        float inv = 1.0f / nm;
        for (uint32_t r = 0; r < kDim; ++r) out[r] *= inv;
    }
    return nm;
}

void ActivitySilentTrace::delta_write(float W[kDim * kDim],
                                      const float key[kDim],
                                      const float val[kDim],
                                      float eta) {
    float pred[kDim]{};
    for (uint32_t r = 0; r < kDim; ++r) {
        float s = 0.0f;
        const float* row = W + r * kDim;
        for (uint32_t c = 0; c < kDim; ++c) s += row[c] * key[c];
        pred[r] = s;
    }
    for (uint32_t r = 0; r < kDim; ++r) {
        const float err = val[r] - pred[r];
        float* row = W + r * kDim;
        for (uint32_t c = 0; c < kDim; ++c) row[c] += eta * err * key[c];
    }
}

float ActivitySilentTrace::frob_norm(const float W[kDim * kDim]) {
    double s = 0.0;
    for (uint32_t i = 0; i < kDim * kDim; ++i) s += static_cast<double>(W[i]) * static_cast<double>(W[i]);
    return static_cast<float>(std::sqrt(s));
}

void ActivitySilentTrace::cap_frob_norm(float W[kDim * kDim], float max_norm) {
    float nm = frob_norm(W);
    if (nm > max_norm && nm > 1e-6f) {
        float sc = max_norm / nm;
        for (uint32_t i = 0; i < kDim * kDim; ++i) W[i] *= sc;
    }
}

float ActivitySilentTrace::observe_transition(const float z_prev[V4_DIM],
                                              const float z_curr[V4_DIM],
                                              uint32_t time_domain_id,
                                              uint8_t scope_kind,
                                              uint64_t lifetime_ms,
                                              uint64_t public_release_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.enabled || !z_prev || !z_curr) return 0.0f;

    update_mean_locked(z_prev);
    update_mean_locked(z_curr);
    float x[kDim]{}, y[kDim]{};
    project_centered_locked(z_prev, x);
    project_centered_locked(z_curr, y);

    float pred[kDim]{};
    float pnm = apply_mat(W_obs_, x, pred);
    const float surprise = (pnm > 0.05f) ? v4_clamp(1.0f - cos32(pred, y), 0.0f, 2.0f) : 1.0f;

    for (uint32_t i = 0; i < kDim * kDim; ++i) W_obs_[i] *= cfg_.decay_obs;
    const float eff_eta = cfg_.eta_obs * v4_clamp(surprise, 0.10f, 1.0f);
    delta_write(W_obs_, x, y, eff_eta);
    cap_frob_norm(W_obs_, 6.0f);

    if (time_domain_id != 0u) dominant_time_domain_id_ = time_domain_id;
    last_scope_kind_ = scope_kind;

    CueEntry ce{};
    std::memcpy(ce.x, x, sizeof(ce.x));
    ce.hab = 0.0f;
    ce.release_seq = public_release_seq;
    ce.last_ms = lifetime_ms;
    ce.last_decay_ms = lifetime_ms;
    ce.time_domain_id = time_domain_id ? time_domain_id : 1u;
    ce.scope_kind = scope_kind;
    if (cues_.size() < kMaxCues) {
        cues_.push_back(ce);
    } else {
        cues_[cue_cursor_ % kMaxCues] = ce;
    }
    ++cue_cursor_;

    stats_.obs_writes += 1ULL;
    stats_.last_surprise = surprise;
    stats_.w_obs_frob = frob_norm(W_obs_);
    if (public_release_seq > stats_.max_public_release_seq) {
        stats_.max_public_release_seq = public_release_seq;
    }
    return surprise;
}

bool ActivitySilentTrace::observe_endogenous_encounter(const float z_from[V4_DIM],
                                                       const float z_to[V4_DIM],
                                                       float encounter_strength,
                                                       uint32_t time_domain_id,
                                                       uint8_t scope_kind,
                                                       uint64_t lifetime_ms,
                                                       uint64_t max_public_release_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.enabled || cfg_.inhibit_sweeps || !z_from || !z_to || mu_count_ < 2u) return false;
    if (encounter_strength < 0.10f) return false;

    float xf[kDim]{}, xt[kDim]{};
    project_centered_locked(z_from, xf);
    project_centered_locked(z_to, xt);

    // Reject trivial self-echo (cos > 0.985) so repeated idling never reinforces itself!
    if (cos32(xf, xt) > 0.985f) return false;

    float target[kDim]{};
    if (cfg_.sham_sweep && !cues_.empty()) {
        sham_rng_ ^= sham_rng_ << 13;
        sham_rng_ ^= sham_rng_ >> 7;
        sham_rng_ ^= sham_rng_ << 17;
        std::memcpy(target, cues_[static_cast<size_t>(sham_rng_ % cues_.size())].x, sizeof(target));
    } else {
        std::memcpy(target, xt, sizeof(target));
    }

    for (uint32_t i = 0; i < kDim * kDim; ++i) W_endo_[i] *= cfg_.decay_endo;
    const float eff_eta = cfg_.eta_encounter * v4_clamp(encounter_strength, 0.1f, 1.0f);
    delta_write(W_endo_, xf, target, eff_eta);
    cap_frob_norm(W_endo_, cfg_.max_endo_frob_norm);

    (void)time_domain_id;
    (void)scope_kind;
    (void)lifetime_ms;
    stats_.endo_encounters_written += 1ULL;
    stats_.w_endo_frob = frob_norm(W_endo_);
    if (max_public_release_seq > stats_.max_public_release_seq) {
        stats_.max_public_release_seq = max_public_release_seq;
    }
    return true;
}

bool ActivitySilentTrace::maybe_tension_sweep(uint64_t lifetime_ms, uint64_t seq_cap) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.enabled || cfg_.inhibit_sweeps || cues_.size() < 2u) return false;
    stats_.tension_checks += 1ULL;
    last_sweep_ms_ = lifetime_ms;

    int best_i = -1;
    float best_tension = -1e9f;
    float best_z2[kDim]{};
    uint64_t best_seq = 0;

    for (size_t i = 0; i < cues_.size(); ++i) {
        auto& c = cues_[i];
        if (c.release_seq > seq_cap) continue;
        // Cadence-invariant habituation decay: advance last_decay_ms on EVERY check!
        if (lifetime_ms > c.last_decay_ms) {
            const float dt_s = static_cast<float>(lifetime_ms - c.last_decay_ms) * 0.001f;
            c.hab *= std::exp(-dt_s / 8.0f);
            c.last_decay_ms = lifetime_ms;
        }
        float y_hat[kDim]{}, z_hat[kDim]{}, cur_endo[kDim]{};
        float yn = apply_mat(W_obs_, c.x, y_hat);
        if (yn < 0.20f) continue;
        float zn = apply_mat(W_obs_, y_hat, z_hat);
        if (zn < 0.15f) continue;
        float en = apply_mat(W_endo_, c.x, cur_endo);
        float unresolved = (en < 0.15f) ? 1.0f : v4_clamp(1.0f - cos32(cur_endo, z_hat), 0.0f, 2.0f);
        float tension = unresolved - 0.55f * c.hab;
        if (tension > best_tension) {
            best_tension = tension;
            best_i = static_cast<int>(i);
            std::memcpy(best_z2, z_hat, sizeof(best_z2));
            best_seq = c.release_seq;
        }
    }

    stats_.last_tension = (best_i >= 0) ? best_tension : 0.0f;
    if (best_i < 0 || best_tension <= cfg_.tension_threshold) {
        stats_.tension_quiet_skips += 1ULL;
        return false;
    }

    auto& chosen = cues_[static_cast<size_t>(best_i)];
    float target[kDim]{};
    if (cfg_.sham_sweep) {
        sham_rng_ ^= sham_rng_ << 13;
        sham_rng_ ^= sham_rng_ >> 7;
        sham_rng_ ^= sham_rng_ << 17;
        size_t pick = static_cast<size_t>(sham_rng_ % cues_.size());
        if (pick == static_cast<size_t>(best_i) && cues_.size() > 1u) {
            pick = (pick + 1u) % cues_.size();
        }
        std::memcpy(target, cues_[pick].x, sizeof(target));
    } else {
        std::memcpy(target, best_z2, sizeof(target));
    }

    for (uint32_t i = 0; i < kDim * kDim; ++i) W_endo_[i] *= cfg_.decay_endo;
    delta_write(W_endo_, chosen.x, target, cfg_.eta_endo);
    cap_frob_norm(W_endo_, cfg_.max_endo_frob_norm);
    chosen.hab = std::min(1.0f, chosen.hab + 0.60f);
    chosen.last_ms = lifetime_ms;
    chosen.last_decay_ms = lifetime_ms;

    stats_.tension_sweeps += 1ULL;
    stats_.w_endo_frob = frob_norm(W_endo_);
    if (best_seq > stats_.max_public_release_seq) {
        stats_.max_public_release_seq = best_seq;
    }
    return true;
}

bool ActivitySilentTrace::query_continuation(const float z_head[V4_DIM],
                                             uint32_t frontier_time_domain_id,
                                             uint8_t frontier_scope_kind,
                                             float out_z256[V4_DIM],
                                             float& out_strength,
                                             uint64_t* out_watermark) const {
    std::lock_guard<std::mutex> lk(mu_);
    out_strength = 0.0f;
    if (out_watermark) *out_watermark = 0ULL;
    if (!cfg_.enabled || !z_head || mu_count_ < 2u) return false;
    stats_.queries += 1ULL;

    // Enforce temporal-domain and scope compatibility (no unconditional bypass!)
    if (frontier_time_domain_id != 0u && dominant_time_domain_id_ != 0u &&
        frontier_time_domain_id != dominant_time_domain_id_) {
        stats_.scope_domain_rejects += 1ULL;
        return false;
    }
    if (!scope_compatible(frontier_scope_kind, last_scope_kind_)) {
        stats_.scope_domain_rejects += 1ULL;
        return false;
    }

    float x[kDim]{};
    project_centered_locked(z_head, x);

    float o_obs[kDim]{}, o_endo[kDim]{};
    float n_obs = apply_mat(W_obs_, x, o_obs);
    float n_endo = apply_mat(W_endo_, x, o_endo);
    if (n_obs < 0.10f && n_endo < 0.10f) return false;

    float comb[kDim]{};
    const float w_e = (n_endo >= 0.15f) ? (cfg_.alpha_endo_read * 1.5f * n_endo) : 0.0f;
    const float w_o = (n_endo >= 0.15f) ? (0.35f * n_obs) : n_obs;
    for (uint32_t i = 0; i < kDim; ++i) {
        comb[i] = w_o * o_obs[i] + w_e * o_endo[i];
    }
    float cnm = norm32(comb);
    if (cnm < 0.15f) return false;
    unit32(comb);

    constexpr float inv_p32_scale = 1.0f / 2.8284271247461903f;
    const float use_mu = (mu_count_ >= 16u) ? 1.0f : 0.0f;
    float d[V4_DIM]{};
    for (uint32_t i = 0; i < kDim; ++i) {
        d[i] = (comb[i] + use_mu * mu32_[i]) * inv_p32_scale - z_head[i];
    }
    for (uint32_t i = kDim; i < V4_DIM; ++i) {
        d[i] = -0.5f * z_head[i];
    }
    if (!v4_decode_ambient(z_head, d, out_z256)) return false;

    out_strength = v4_clamp(cnm, 0.0f, 1.0f);
    stats_.query_hits += 1ULL;
    if (out_watermark) *out_watermark = stats_.max_public_release_seq;
    return true;
}

ActivitySilentStats ActivitySilentTrace::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

uint64_t ActivitySilentTrace::last_sweep_ms() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_sweep_ms_;
}

void ActivitySilentTrace::serialize(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    out.clear();
    ast_ser(out, kAstMagic);
    ast_ser(out, kAstVer);
    ast_ser(out, mu_count_);
    ast_ser(out, mu32_);
    ast_ser(out, W_obs_);
    ast_ser(out, W_endo_);
    ast_ser(out, cue_cursor_);
    ast_ser(out, sham_rng_);
    ast_ser(out, last_sweep_ms_);
    ast_ser(out, dominant_time_domain_id_);
    ast_ser(out, last_scope_kind_);
    ast_ser(out, stats_);
    const uint32_t nc = static_cast<uint32_t>(cues_.size());
    ast_ser(out, nc);
    for (const auto& c : cues_) ast_ser(out, c);
}

bool ActivitySilentTrace::deserialize(const uint8_t* data, size_t len) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!ast_deser(data, len, off, magic) || !ast_deser(data, len, off, ver)) return false;
    if (magic != kAstMagic || ver != kAstVer) return false;
    if (!ast_deser(data, len, off, mu_count_)) return false;
    if (!ast_deser(data, len, off, mu32_)) return false;
    if (!ast_deser(data, len, off, W_obs_)) return false;
    if (!ast_deser(data, len, off, W_endo_)) return false;
    if (!ast_deser(data, len, off, cue_cursor_)) return false;
    if (!ast_deser(data, len, off, sham_rng_)) return false;
    if (!ast_deser(data, len, off, last_sweep_ms_)) return false;
    if (!ast_deser(data, len, off, dominant_time_domain_id_)) return false;
    if (!ast_deser(data, len, off, last_scope_kind_)) return false;
    if (!ast_deser(data, len, off, stats_)) return false;
    uint32_t nc = 0;
    if (!ast_deser(data, len, off, nc) || nc > kMaxCues) return false;
    cues_.resize(nc);
    for (uint32_t i = 0; i < nc; ++i) {
        if (!ast_deser(data, len, off, cues_[i])) return false;
    }
    stats_.w_obs_frob = frob_norm(W_obs_);
    stats_.w_endo_frob = frob_norm(W_endo_);
    return true;
}

}  // namespace v4
