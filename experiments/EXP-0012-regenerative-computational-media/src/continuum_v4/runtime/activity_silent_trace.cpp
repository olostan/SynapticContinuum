// SynapticContinuum V4 — Campaign 03 Unified Activity-Silent Associative Trace (V4AS v3).
// Strictly partitioned into isolated ContextBanks keyed by (scope_bucket(scope_kind), time_domain_id)
// so incompatible scopes/domains (DIRECT vs REPORTED vs DEPICTED/FICTIONAL vs ARCHIVE vs OTHER)
// never share running means, W_obs, W_endo, or consolidation sweeps.

#include "activity_silent_trace.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace v4 {

namespace {

inline float dot32(const float a[V4_PROJ32_DIM], const float b[V4_PROJ32_DIM]) {
    float s = 0.0f;
    for (uint32_t i = 0; i < V4_PROJ32_DIM; ++i) s += a[i] * b[i];
    return s;
}

inline float norm32(const float a[V4_PROJ32_DIM]) {
    return std::sqrt(v4_maxf(dot32(a, a), 0.0f));
}

inline void normalize32(float a[V4_PROJ32_DIM]) {
    const float n = norm32(a);
    if (n > 1e-8f) {
        const float inv = 1.0f / n;
        for (uint32_t i = 0; i < V4_PROJ32_DIM; ++i) a[i] *= inv;
    } else {
        std::memset(a, 0, sizeof(float) * V4_PROJ32_DIM);
    }
}

inline uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void append_bytes(std::vector<uint8_t>& out, const void* ptr, size_t n) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    out.insert(out.end(), p, p + n);
}

template <typename T>
inline bool read_pod(const uint8_t* data, size_t len, size_t& off, T& dst) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&dst, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

constexpr uint32_t kV4ASMagic   = 0x53413456u;  // "V4AS"
constexpr uint32_t kV4ASVersion = 3u;

}  // namespace

ActivitySilentTrace::ActivitySilentTrace(const ActivitySilentConfig& cfg) : cfg_(cfg) {}

void ActivitySilentTrace::set_config(const ActivitySilentConfig& cfg) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    cfg_ = cfg;
}

ActivitySilentConfig ActivitySilentTrace::config() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return cfg_;
}

uint8_t ActivitySilentTrace::scope_bucket_of(uint8_t scope_kind) {
    switch (scope_kind) {
        case 1u: return 1u;  // DIRECT_OBSERVED (strictly isolated from all non-direct scopes)
        case 2u: return 2u;  // REPORTED_CLAIM
        case 3u:             // DEPICTED_MEDIA
        case 4u: return 3u;  // FICTIONAL_WORLD
        case 5u: return 4u;  // RECORDING_ARCHIVE
        default: return 0u;  // UNKNOWN / HYPOTHETICAL / RECOLLECTION
    }
}

ActivitySilentTrace::ContextBank* ActivitySilentTrace::find_bank_locked(uint8_t scope_bucket,
                                                                        uint32_t time_domain_id) {
    for (auto& b : banks_) {
        if (b.scope_bucket == scope_bucket && b.time_domain_id == time_domain_id) return &b;
    }
    return nullptr;
}

const ActivitySilentTrace::ContextBank* ActivitySilentTrace::find_bank_locked(uint8_t scope_bucket,
                                                                              uint32_t time_domain_id) const {
    for (const auto& b : banks_) {
        if (b.scope_bucket == scope_bucket && b.time_domain_id == time_domain_id) return &b;
    }
    return nullptr;
}

ActivitySilentTrace::ContextBank* ActivitySilentTrace::get_or_create_bank_locked(uint8_t scope_bucket,
                                                                                 uint32_t time_domain_id) {
    if (auto* b = find_bank_locked(scope_bucket, time_domain_id)) return b;
    if (banks_.size() >= kMaxBanks) {
        // Evict the bank with the smallest obs_writes (never evict DIRECT_OBSERVED if alternatives exist).
        size_t victim = 0u;
        for (size_t i = 1u; i < banks_.size(); ++i) {
            const bool v_dir = (banks_[victim].scope_bucket == 1u);
            const bool i_dir = (banks_[i].scope_bucket == 1u);
            if (v_dir && !i_dir) { victim = i; continue; }
            if (!v_dir && i_dir) continue;
            if (banks_[i].obs_writes < banks_[victim].obs_writes) victim = i;
        }
        banks_[victim] = ContextBank{};
        banks_[victim].scope_bucket = scope_bucket;
        banks_[victim].time_domain_id = time_domain_id;
        return &banks_[victim];
    }
    ContextBank nb{};
    nb.scope_bucket = scope_bucket;
    nb.time_domain_id = time_domain_id;
    banks_.push_back(std::move(nb));
    return &banks_.back();
}

void ActivitySilentTrace::clear() {
    std::unique_lock<std::shared_mutex> lk(mu_);
    banks_.clear();
    sham_rng_ = 0xC03A5715ULL;
    last_sweep_ms_ = 0;
    stats_ = ActivitySilentStats{};
    atomic_queries_.store(0ULL, std::memory_order_relaxed);
    atomic_query_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_scope_rejects_.store(0ULL, std::memory_order_relaxed);
}

void ActivitySilentTrace::update_mean(ContextBank& bank, const float z[V4_DIM]) {
    bank.mu_count += 1ULL;
    const float alpha = (bank.mu_count < 32ULL) ? (1.0f / static_cast<float>(bank.mu_count)) : 0.03f;
    for (uint32_t i = 0; i < kDim; ++i) {
        bank.mu32[i] = (1.0f - alpha) * bank.mu32[i] + alpha * z[i];
    }
}

void ActivitySilentTrace::project_centered(const ContextBank& bank,
                                           const float z[V4_DIM],
                                           float out[kDim]) {
    const bool use_center = (bank.mu_count >= 16ULL);
    for (uint32_t i = 0; i < kDim; ++i) {
        out[i] = use_center ? (z[i] - bank.mu32[i]) : z[i];
    }
    normalize32(out);
}

float ActivitySilentTrace::apply_mat(const float W[kDim * kDim],
                                     const float x[kDim],
                                     float out[kDim]) {
    for (uint32_t r = 0; r < kDim; ++r) {
        const float* row = W + r * kDim;
        float s = 0.0f;
        for (uint32_t c = 0; c < kDim; ++c) s += row[c] * x[c];
        out[r] = s;
    }
    return norm32(out);
}

void ActivitySilentTrace::delta_write(float W[kDim * kDim],
                                      const float key[kDim],
                                      const float val[kDim],
                                      float eta) {
    float cur[kDim]{};
    apply_mat(W, key, cur);
    for (uint32_t r = 0; r < kDim; ++r) {
        const float err = val[r] - cur[r];
        float* row = W + r * kDim;
        for (uint32_t c = 0; c < kDim; ++c) {
            row[c] += eta * err * key[c];
        }
    }
}

float ActivitySilentTrace::frob_norm(const float W[kDim * kDim]) {
    double s = 0.0;
    for (uint32_t i = 0; i < kDim * kDim; ++i) {
        s += static_cast<double>(W[i]) * static_cast<double>(W[i]);
    }
    return static_cast<float>(std::sqrt(s));
}

void ActivitySilentTrace::cap_frob_norm(float W[kDim * kDim], float max_norm) {
    const float f = frob_norm(W);
    if (f > max_norm && f > 1e-8f) {
        const float scale = max_norm / f;
        for (uint32_t i = 0; i < kDim * kDim; ++i) W[i] *= scale;
    }
}

void ActivitySilentTrace::refresh_aggregate_norms_locked() {
    double s_obs = 0.0;
    double s_endo = 0.0;
    for (const auto& b : banks_) {
        const double fo = static_cast<double>(frob_norm(b.W_obs));
        const double fe = static_cast<double>(frob_norm(b.W_endo));
        s_obs += fo * fo;
        s_endo += fe * fe;
    }
    stats_.w_obs_frob = static_cast<float>(std::sqrt(s_obs));
    stats_.w_endo_frob = static_cast<float>(std::sqrt(s_endo));
}

float ActivitySilentTrace::observe_transition(const float z_prev[V4_DIM],
                                              const float z_curr[V4_DIM],
                                              uint32_t prev_time_domain_id,
                                              uint8_t prev_scope_kind,
                                              uint32_t curr_time_domain_id,
                                              uint8_t curr_scope_kind,
                                              uint64_t lifetime_ms,
                                              uint64_t public_release_seq) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (!cfg_.enabled || !z_prev || !z_curr) return 0.0f;

    const uint32_t prev_td = (prev_time_domain_id == 0u) ? 1u : prev_time_domain_id;
    const uint32_t curr_td = (curr_time_domain_id == 0u) ? 1u : curr_time_domain_id;
    const uint8_t prev_sb = scope_bucket_of(prev_scope_kind);
    const uint8_t curr_sb = scope_bucket_of(curr_scope_kind);
    if (prev_sb != curr_sb || prev_td != curr_td) {
        // Conservatively decline mixed-bank transition (prev and curr differ in scope or time domain).
        stats_.scope_domain_rejects += 1ULL;
        return 0.0f;
    }

    const uint32_t td = curr_td;
    const uint8_t sb = curr_sb;
    const uint8_t scope_kind = curr_scope_kind;
    ContextBank* bank = get_or_create_bank_locked(sb, td);

    update_mean(*bank, z_prev);
    update_mean(*bank, z_curr);

    float xp[kDim]{};
    float xc[kDim]{};
    project_centered(*bank, z_prev, xp);
    project_centered(*bank, z_curr, xc);

    float pred[kDim]{};
    const float pn = apply_mat(bank->W_obs, xp, pred);
    float surprise = 1.0f;
    if (pn > 1e-6f) {
        float pred_u[kDim]{};
        std::memcpy(pred_u, pred, sizeof(pred_u));
        normalize32(pred_u);
        surprise = v4_clamp(1.0f - dot32(pred_u, xc), 0.0f, 2.0f);
    }

    for (uint32_t i = 0; i < kDim * kDim; ++i) {
        bank->W_obs[i] *= cfg_.decay_obs;
    }
    const float gate = v4_clamp(0.25f + 0.75f * surprise, 0.25f, 1.5f);
    delta_write(bank->W_obs, xp, xc, cfg_.eta_obs * gate);
    cap_frob_norm(bank->W_obs, cfg_.max_endo_frob_norm * 1.25f);

    CueEntry ce{};
    std::memcpy(ce.x, xp, sizeof(ce.x));
    ce.hab = 0.0f;
    ce.release_seq = public_release_seq;
    ce.last_ms = lifetime_ms;
    ce.last_decay_ms = lifetime_ms;
    ce.time_domain_id = td;
    ce.scope_kind = scope_kind;
    if (bank->cues.size() < kMaxCues) {
        bank->cues.push_back(ce);
    } else {
        bank->cues[bank->cue_cursor % kMaxCues] = ce;
    }
    bank->cue_cursor = (bank->cue_cursor + 1u) % kMaxCues;

    bank->obs_writes += 1ULL;
    if (public_release_seq > bank->max_public_release_seq) {
        bank->max_public_release_seq = public_release_seq;
    }

    stats_.obs_writes += 1ULL;
    stats_.last_surprise = surprise;
    if (public_release_seq > stats_.max_public_release_seq) {
        stats_.max_public_release_seq = public_release_seq;
    }
    refresh_aggregate_norms_locked();
    return surprise;
}

bool ActivitySilentTrace::observe_endogenous_encounter(const float z_from[V4_DIM],
                                                       const float z_to[V4_DIM],
                                                       float encounter_strength,
                                                       uint32_t from_time_domain_id,
                                                       uint8_t from_scope_kind,
                                                       uint32_t to_time_domain_id,
                                                       uint8_t to_scope_kind,
                                                       uint64_t lifetime_ms,
                                                       uint64_t max_public_release_seq) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (!cfg_.enabled || cfg_.inhibit_sweeps || !z_from || !z_to) return false;

    const uint32_t from_td = (from_time_domain_id == 0u) ? 1u : from_time_domain_id;
    const uint32_t to_td   = (to_time_domain_id == 0u) ? 1u : to_time_domain_id;
    const uint8_t from_sb  = scope_bucket_of(from_scope_kind);
    const uint8_t to_sb    = scope_bucket_of(to_scope_kind);
    if (from_sb != to_sb || from_td != to_td) {
        // Conservatively decline mixed-bank endogenous encounter write.
        stats_.scope_domain_rejects += 1ULL;
        return false;
    }

    const uint32_t td = to_td;
    const uint8_t sb = to_sb;
    ContextBank* bank = find_bank_locked(sb, td);
    if (!bank || bank->obs_writes < 2ULL) return false;

    float xf[kDim]{};
    float xt[kDim]{};
    project_centered(*bank, z_from, xf);
    project_centered(*bank, z_to, xt);
    if (norm32(xf) < 1e-6f || norm32(xt) < 1e-6f) return false;

    // Anti-echo provenance guard: reject near-identical self-echo loops
    if (dot32(xf, xt) > 0.985f) return false;

    for (uint32_t i = 0; i < kDim * kDim; ++i) {
        bank->W_endo[i] *= cfg_.decay_endo;
    }

    if (cfg_.sham_sweep) {
        float rand_target[kDim]{};
        for (uint32_t i = 0; i < kDim; ++i) {
            const uint64_t rv = splitmix64_next(sham_rng_);
            rand_target[i] = static_cast<float>(static_cast<int32_t>(rv & 0xFFFFu) - 32768) / 32768.0f;
        }
        normalize32(rand_target);
        delta_write(bank->W_endo, xf, rand_target, cfg_.eta_encounter * v4_clamp(encounter_strength, 0.1f, 1.0f));
    } else {
        const float eff_eta = cfg_.eta_encounter * v4_clamp(encounter_strength, 0.1f, 1.0f);
        delta_write(bank->W_endo, xf, xt, eff_eta);
    }
    cap_frob_norm(bank->W_endo, cfg_.max_endo_frob_norm);

    (void)lifetime_ms;
    if (max_public_release_seq > bank->max_public_release_seq) {
        bank->max_public_release_seq = max_public_release_seq;
    }
    if (max_public_release_seq > stats_.max_public_release_seq) {
        stats_.max_public_release_seq = max_public_release_seq;
    }
    stats_.endo_encounters_written += 1ULL;
    refresh_aggregate_norms_locked();
    return true;
}

bool ActivitySilentTrace::maybe_tension_sweep(uint64_t lifetime_ms, uint64_t seq_cap) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (!cfg_.enabled || cfg_.inhibit_sweeps || banks_.empty()) return false;
    stats_.tension_checks += 1ULL;

    ContextBank* best_bank = nullptr;
    int best_idx = -1;
    float best_tension = -1.0f;
    float best_hop2[kDim]{};

    // Evaluate cues strictly within each isolated bank (never cross-multiply banks!).
    for (auto& bank : banks_) {
        if (bank.cues.empty() || bank.obs_writes < 2ULL) continue;
        for (size_t i = 0; i < bank.cues.size(); ++i) {
            CueEntry& c = bank.cues[i];
            if (seq_cap > 0ULL && c.release_seq > seq_cap) continue;

            // Cadence-invariant habituation decay: decay only over dt since last_decay_ms!
            if (lifetime_ms > c.last_decay_ms) {
                const float dt_s = static_cast<float>(lifetime_ms - c.last_decay_ms) * 0.001f;
                c.hab *= std::exp(-dt_s / 30.0f);
                c.last_decay_ms = lifetime_ms;
            }

            float y1[kDim]{};
            const float n1 = apply_mat(bank.W_obs, c.x, y1);
            if (n1 < 1e-5f) continue;
            normalize32(y1);

            float z2[kDim]{};
            const float n2 = apply_mat(bank.W_obs, y1, z2);
            if (n2 < 1e-5f) continue;
            normalize32(z2);

            float endo_p[kDim]{};
            const float ne = apply_mat(bank.W_endo, c.x, endo_p);
            float novel = 1.0f;
            if (ne > 1e-5f) {
                normalize32(endo_p);
                novel = v4_clamp(1.0f - dot32(endo_p, z2), 0.0f, 2.0f);
            }
            const float tension = novel * v4_clamp(n2, 0.0f, 1.0f) * (1.0f - v4_clamp(c.hab, 0.0f, 0.95f));
            if (tension > best_tension) {
                best_tension = tension;
                best_bank = &bank;
                best_idx = static_cast<int>(i);
                std::memcpy(best_hop2, z2, sizeof(best_hop2));
            }
        }
    }

    stats_.last_tension = v4_maxf(best_tension, 0.0f);
    if (!best_bank || best_idx < 0 || best_tension < cfg_.tension_threshold) {
        stats_.tension_quiet_skips += 1ULL;
        return false;
    }

    for (uint32_t i = 0; i < kDim * kDim; ++i) {
        best_bank->W_endo[i] *= cfg_.decay_endo;
    }

    CueEntry& winner = best_bank->cues[static_cast<size_t>(best_idx)];
    if (cfg_.sham_sweep) {
        float rand_target[kDim]{};
        for (uint32_t i = 0; i < kDim; ++i) {
            const uint64_t rv = splitmix64_next(sham_rng_);
            rand_target[i] = static_cast<float>(static_cast<int32_t>(rv & 0xFFFFu) - 32768) / 32768.0f;
        }
        normalize32(rand_target);
        delta_write(best_bank->W_endo, winner.x, rand_target, cfg_.eta_endo);
    } else {
        delta_write(best_bank->W_endo, winner.x, best_hop2, cfg_.eta_endo);
    }
    cap_frob_norm(best_bank->W_endo, cfg_.max_endo_frob_norm);

    winner.hab = v4_clamp(winner.hab + 0.55f, 0.0f, 0.95f);
    winner.last_ms = lifetime_ms;
    winner.last_decay_ms = lifetime_ms;
    last_sweep_ms_ = lifetime_ms;
    stats_.tension_sweeps += 1ULL;
    refresh_aggregate_norms_locked();
    return true;
}

bool ActivitySilentTrace::query_continuation(const float z_head[V4_DIM],
                                             uint32_t frontier_time_domain_id,
                                             uint8_t frontier_scope_kind,
                                             float out_z256[V4_DIM],
                                             float& out_strength,
                                             uint64_t* out_watermark) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    out_strength = 0.0f;
    if (out_watermark) *out_watermark = 0ULL;
    if (!cfg_.enabled || !z_head || !out_z256) return false;
    atomic_queries_.fetch_add(1ULL, std::memory_order_relaxed);

    const uint32_t td = (frontier_time_domain_id == 0u) ? 1u : frontier_time_domain_id;
    const uint8_t sb = scope_bucket_of(frontier_scope_kind);
    const ContextBank* bank = find_bank_locked(sb, td);
    if (!bank || bank->obs_writes < 2ULL) {
        if (stats_.obs_writes >= 2ULL) {
            atomic_scope_rejects_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        return false;
    }

    float x[kDim]{};
    project_centered(*bank, z_head, x);

    float y_obs[kDim]{};
    float y_endo[kDim]{};
    const float n_obs = apply_mat(bank->W_obs, x, y_obs);
    const float n_endo = apply_mat(bank->W_endo, x, y_endo);
    if (n_obs < 1e-4f && n_endo < 1e-4f) return false;

    float comb[kDim]{};
    const float w_e = (n_endo > 1e-4f) ? cfg_.alpha_endo_read : 0.0f;
    const float w_o = (n_endo > 1e-4f) ? (1.0f - cfg_.alpha_endo_read) : 1.0f;
    for (uint32_t i = 0; i < kDim; ++i) {
        comb[i] = w_o * y_obs[i] + w_e * y_endo[i];
    }
    const float cn = norm32(comb);
    if (cn < 1e-4f) return false;
    normalize32(comb);

    const bool use_center = (bank->mu_count >= 16ULL);
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (i < kDim) {
            out_z256[i] = use_center ? (bank->mu32[i] + 0.45f * comb[i]) : comb[i];
        } else {
            out_z256[i] = 0.50f * z_head[i];
        }
    }
    v4_normalize_safe(out_z256, out_z256, V4_DIM);

    out_strength = v4_clamp(cn, 0.0f, 1.0f);
    if (out_watermark) *out_watermark = bank->max_public_release_seq;
    atomic_query_hits_.fetch_add(1ULL, std::memory_order_relaxed);
    return true;
}

ActivitySilentStats ActivitySilentTrace::stats() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    ActivitySilentStats s = stats_;
    s.queries += atomic_queries_.load(std::memory_order_relaxed);
    s.query_hits += atomic_query_hits_.load(std::memory_order_relaxed);
    s.scope_domain_rejects += atomic_scope_rejects_.load(std::memory_order_relaxed);
    return s;
}

uint64_t ActivitySilentTrace::last_sweep_ms() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return last_sweep_ms_;
}

void ActivitySilentTrace::serialize(std::vector<uint8_t>& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    out.clear();
    ActivitySilentStats s = stats_;
    s.queries += atomic_queries_.load(std::memory_order_relaxed);
    s.query_hits += atomic_query_hits_.load(std::memory_order_relaxed);
    s.scope_domain_rejects += atomic_scope_rejects_.load(std::memory_order_relaxed);
    append_bytes(out, &kV4ASMagic, sizeof(kV4ASMagic));
    append_bytes(out, &kV4ASVersion, sizeof(kV4ASVersion));
    append_bytes(out, &sham_rng_, sizeof(sham_rng_));
    append_bytes(out, &last_sweep_ms_, sizeof(last_sweep_ms_));
    append_bytes(out, &s, sizeof(s));
    const uint32_t n_banks = static_cast<uint32_t>(banks_.size());
    append_bytes(out, &n_banks, sizeof(n_banks));
    for (const auto& b : banks_) {
        append_bytes(out, &b.scope_bucket, sizeof(b.scope_bucket));
        append_bytes(out, &b.time_domain_id, sizeof(b.time_domain_id));
        append_bytes(out, &b.mu_count, sizeof(b.mu_count));
        append_bytes(out, &b.obs_writes, sizeof(b.obs_writes));
        append_bytes(out, &b.max_public_release_seq, sizeof(b.max_public_release_seq));
        append_bytes(out, b.mu32, sizeof(b.mu32));
        append_bytes(out, b.W_obs, sizeof(b.W_obs));
        append_bytes(out, b.W_endo, sizeof(b.W_endo));
        const uint64_t cur = static_cast<uint64_t>(b.cue_cursor);
        append_bytes(out, &cur, sizeof(cur));
        const uint32_t nc = static_cast<uint32_t>(b.cues.size());
        append_bytes(out, &nc, sizeof(nc));
        if (nc > 0u) append_bytes(out, b.cues.data(), nc * sizeof(CueEntry));
    }
}

bool ActivitySilentTrace::deserialize(const uint8_t* data, size_t len) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (!data || len < 16u) return false;
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!read_pod(data, len, off, magic) || !read_pod(data, len, off, ver)) return false;
    if (magic != kV4ASMagic || ver != kV4ASVersion) return false;

    uint64_t sham_rng = 0, last_sweep_ms = 0;
    ActivitySilentStats st{};
    uint32_t n_banks = 0;
    if (!read_pod(data, len, off, sham_rng)) return false;
    if (!read_pod(data, len, off, last_sweep_ms)) return false;
    if (!read_pod(data, len, off, st)) return false;
    if (!read_pod(data, len, off, n_banks) || n_banks > kMaxBanks) return false;

    std::vector<ContextBank> loaded;
    loaded.reserve(n_banks);
    for (uint32_t bi = 0; bi < n_banks; ++bi) {
        ContextBank b{};
        uint64_t cur = 0;
        uint32_t nc = 0;
        if (!read_pod(data, len, off, b.scope_bucket)) return false;
        if (!read_pod(data, len, off, b.time_domain_id)) return false;
        if (!read_pod(data, len, off, b.mu_count)) return false;
        if (!read_pod(data, len, off, b.obs_writes)) return false;
        if (!read_pod(data, len, off, b.max_public_release_seq)) return false;
        if (off + sizeof(b.mu32) + sizeof(b.W_obs) + sizeof(b.W_endo) > len) return false;
        std::memcpy(b.mu32, data + off, sizeof(b.mu32)); off += sizeof(b.mu32);
        std::memcpy(b.W_obs, data + off, sizeof(b.W_obs)); off += sizeof(b.W_obs);
        std::memcpy(b.W_endo, data + off, sizeof(b.W_endo)); off += sizeof(b.W_endo);
        if (!read_pod(data, len, off, cur)) return false;
        if (!read_pod(data, len, off, nc) || nc > kMaxCues) return false;
        if (off + nc * sizeof(CueEntry) > len) return false;
        b.cues.resize(nc);
        if (nc > 0u) {
            std::memcpy(b.cues.data(), data + off, nc * sizeof(CueEntry));
            off += nc * sizeof(CueEntry);
        }
        b.cue_cursor = static_cast<size_t>(cur % kMaxCues);
        loaded.push_back(std::move(b));
    }
    if (off != len) return false;

    banks_ = std::move(loaded);
    sham_rng_ = sham_rng;
    last_sweep_ms_ = last_sweep_ms;
    stats_ = st;
    atomic_queries_.store(0ULL, std::memory_order_relaxed);
    atomic_query_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_scope_rejects_.store(0ULL, std::memory_order_relaxed);
    refresh_aggregate_norms_locked();
    return true;
}

}  // namespace v4
