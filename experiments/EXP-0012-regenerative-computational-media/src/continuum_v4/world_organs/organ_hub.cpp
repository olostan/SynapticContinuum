#include "organ_hub.hpp"

#include <cmath>
#include <cstring>

namespace v4 {

namespace {

inline uint64_t resp_dedup_key(const OrganResponse& resp, uint64_t seq) {
    uint64_t h = hash_logical_id(resp.intent_id.id);
    h = fnv1a64(&resp.wait_generation, sizeof(resp.wait_generation), h);
    h = fnv1a64(&resp.public_release_seq, sizeof(resp.public_release_seq), h);
    return fnv1a64(&seq, sizeof(seq), h);
}

inline bool unpack_check_finite_fp16(const uint16_t src[V4_DIM], float dst[V4_DIM]) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const float v = v4_f16_to_f32(src[i]);
        if (!v4_isfinite(v)) return false;
        dst[i] = v;
        n2 += v * v;
    }
    return v4_isfinite(n2);
}

}  // namespace

OrganHub::OrganHub() {}

void OrganHub::reset() {
    waits_.clear();
    seen_resp_keys_.clear();
    episodic_mem_.clear();
    shadow_pairs_.clear();
    shadow_validated_ = false;
    stats_ = OrganHubStats{};
}

bool OrganHub::register_capability(const CapabilityDesc& desc) {
    if (desc.cap_id == 0) return false;
    CapabilityDesc copy = desc;
    if (copy.max_outstanding == 0 || copy.max_outstanding > V4_MAX_OUTSTANDING_PER_CAP) {
        copy.max_outstanding = V4_MAX_OUTSTANDING_PER_CAP;
    }
    capabilities_[copy.cap_id] = copy;
    return true;
}

const CapabilityDesc* OrganHub::get_capability(uint32_t cap_id) const {
    auto it = capabilities_.find(cap_id);
    return it == capabilities_.end() ? nullptr : &it->second;
}

size_t OrganHub::open_wait_count() const {
    size_t c = 0;
    for (const auto& w : waits_) {
        if (w.state == WaitState::REGISTERED) ++c;
    }
    return c;
}

size_t OrganHub::count_open_for_cap(uint32_t cap_id) const {
    size_t c = 0;
    for (const auto& w : waits_) {
        if (w.state == WaitState::REGISTERED && w.cap_id == cap_id) ++c;
    }
    return c;
}

bool OrganHub::register_wait_and_dispatch(const IntentEnvelope& env,
                                          uint32_t cap_id,
                                          uint64_t now_ms,
                                          bool hint_influenced,
                                          std::string* err) {
    if (!env.intent_id.valid() || env.wait_generation == 0) {
        ++stats_.admitted_refused;
        if (err) *err = "invalid intent_id or zero wait_generation";
        return false;
    }
    const CapabilityDesc* cap = get_capability(cap_id);
    if (!cap || !cap->enabled) {
        ++stats_.admitted_refused;
        if (err) *err = "capability unavailable or disabled";
        return false;
    }
    if (open_wait_count() >= V4_MAX_OPEN_INTENTS) {
        ++stats_.admitted_refused;
        if (err) *err = "open intent cap (512) reached";
        return false;
    }
    if (count_open_for_cap(cap_id) >= cap->max_outstanding) {
        ++stats_.admitted_refused;
        if (err) *err = "capability outstanding cap reached";
        return false;
    }
    if (find_wait(env.intent_id) != nullptr) {
        ++stats_.admitted_refused;
        if (err) *err = "duplicate IntentId";
        return false;
    }

    // Strictly register wait BEFORE dispatch!
    WaitEntry we;
    we.intent_id       = env.intent_id;
    we.traj_id         = env.traj_id;
    we.source_act_id   = env.source_act_id;
    we.wait_generation = env.wait_generation;
    we.cap_id          = cap_id;
    we.created_ms      = now_ms;
    we.deadline_ms     = (env.deadline_ms > now_ms) ? env.deadline_ms : (now_ms + cap->timeout_ms);
    we.state           = WaitState::REGISTERED;
    we.hint_influenced = hint_influenced;
    waits_.push_back(we);

    ++stats_.dispatched;
    stats_.open_waits = open_wait_count();
    return true;
}

ResolveOutcome OrganHub::resolve_response(const OrganResponse& resp,
                                          uint64_t now_ms,
                                          ObservationPacket* out_late_obs,
                                          uint64_t response_dedup_seq) {
    // 1. Validate finiteness before touching wait state
    float vec_f32[V4_DIM];
    if (!unpack_check_finite_fp16(resp.result_fp16, vec_f32)) {
        ++stats_.nonfinite_rejects;
        return ResolveOutcome::REJECTED_NONFINITE;
    }

    // 2. Duplicate response dedup
    const uint64_t dk = resp_dedup_key(resp, response_dedup_seq);
    if (seen_resp_keys_.count(dk) > 0) {
        ++stats_.duplicates_dropped;
        return ResolveOutcome::IGNORED_DUPLICATE;
    }
    seen_resp_keys_.insert(dk);

    // 3. Locate registered wait entry
    WaitEntry* target = nullptr;
    for (auto& w : waits_) {
        if (w.intent_id == resp.intent_id) {
            target = &w;
            break;
        }
    }
    if (!target) {
        return ResolveOutcome::REJECTED_UNKNOWN_INTENT;
    }

    // 4. Foreign geometry check
    const CapabilityDesc* cap = get_capability(target->cap_id);
    if (cap && cap->geom_key.space_id != 0 && !resp.geom_key.compatible(cap->geom_key)) {
        ++stats_.foreign_rejects;
        return ResolveOutcome::REJECTED_FOREIGN_SPACE;
    }

    // 5. Cross-branch / generation mismatch check
    if (resp.wait_generation != target->wait_generation) {
        ++stats_.cross_branch_rejects;
        return ResolveOutcome::REJECTED_CROSS_BRANCH;
    }

    // 6. Single-winner state transition
    auto emit_late = [&]() {
        if (out_late_obs) {
            *out_late_obs = ObservationPacket{};
            out_late_obs->public_release_seq  = resp.public_release_seq;
            out_late_obs->geom_key            = resp.geom_key;
            out_late_obs->source_time_ms      = resp.received_ms;
            out_late_obs->receipt_lifetime_ms = now_ms;
            out_late_obs->time_domain         = TimeDomain::LIFETIME_MS;
            out_late_obs->role                = OccRole::OBSERVED_REPORT;
            std::memcpy(out_late_obs->z_256, vec_f32, sizeof(vec_f32));
            std::memcpy(out_late_obs->z_fp16, resp.result_fp16, sizeof(resp.result_fp16));
        }
        ++stats_.late_as_obs;
    };

    if (target->state == WaitState::REGISTERED) {
        if (now_ms > target->deadline_ms) {
            target->state = WaitState::EXPIRED;
            ++stats_.expired;
            stats_.open_waits = open_wait_count();
            emit_late();
            return ResolveOutcome::LATE_AS_OBSERVATION;
        }
        target->state = WaitState::RESUMED;
        target->winning_status = resp.status;
        ++stats_.resumed_exact;
        stats_.open_waits = open_wait_count();
        return ResolveOutcome::RESUMED_EXACT;
    }

    if (target->state == WaitState::EXPIRED || target->state == WaitState::ABANDONED) {
        emit_late();
        return ResolveOutcome::LATE_AS_OBSERVATION;
    }

    return ResolveOutcome::REJECTED_ALREADY_DECIDED;
}

size_t OrganHub::expire_due_waits(uint64_t now_ms) {
    size_t expired_now = 0;
    for (auto& w : waits_) {
        if (w.state == WaitState::REGISTERED && now_ms > w.deadline_ms) {
            w.state = WaitState::EXPIRED;
            ++expired_now;
            ++stats_.expired;
        }
    }
    stats_.open_waits = open_wait_count();
    return expired_now;
}

size_t OrganHub::abandon_inherited_waits() {
    size_t abandoned_now = 0;
    for (auto& w : waits_) {
        if (w.state == WaitState::REGISTERED) {
            w.state = WaitState::ABANDONED;
            ++abandoned_now;
            ++stats_.abandoned;
        }
    }
    stats_.open_waits = open_wait_count();
    return abandoned_now;
}

void OrganHub::ingest_public_memory(const EpisodicOrganEntry& entry) {
    if (episodic_mem_.size() >= 4096u) {
        episodic_mem_.erase(episodic_mem_.begin());
    }
    episodic_mem_.push_back(entry);
}

bool OrganHub::query_episodic_organ(const IntentEnvelope& env,
                                    uint64_t max_public_release_seq,
                                    uint64_t now_ms,
                                    bool weak_hint_applied,
                                    OrganResponse& out_resp,
                                    bool* out_shared_provenance) const {
    float q[V4_DIM];
    if (!unpack_check_finite_fp16(env.query_fp16, q)) return false;

    int best_idx = -1;
    float best_dot = -2.0f;
    for (size_t i = 0; i < episodic_mem_.size(); ++i) {
        const auto& e = episodic_mem_[i];
        // Enforce strict as-of public release cut: organ cannot leak future observations!
        if (e.public_release_seq > max_public_release_seq) continue;
        float dot = 0.0f;
        for (uint32_t d = 0; d < V4_DIM; ++d) dot += q[d] * e.z_256[d];
        if (dot > best_dot) {
            best_dot = dot;
            best_idx = static_cast<int>(i);
        }
    }
    if (best_idx < 0) return false;
    const auto& best = episodic_mem_[static_cast<size_t>(best_idx)];
    out_resp = OrganResponse{};
    out_resp.intent_id          = env.intent_id;
    out_resp.wait_generation    = env.wait_generation;
    out_resp.received_ms        = now_ms;
    out_resp.public_release_seq = best.public_release_seq;
    out_resp.organ_kind         = env.organ_kind;
    out_resp.status             = 0u;
    out_resp.geom_key           = best.geom_key;
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        out_resp.result_fp16[d] = v4_f32_to_f16(best.z_256[d]);
    }
    if (out_shared_provenance) {
        *out_shared_provenance = (weak_hint_applied || best.hint_influenced);
    }
    return true;
}

bool OrganHub::record_shadow_pair(const ShadowAnchorPair& pair) {
    if (shadow_pairs_.size() >= V4_MAX_SHADOW_PAIRS) return false;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (!v4_isfinite(pair.src_vec[i]) || !v4_isfinite(pair.dst_vec[i])) return false;
    }
    shadow_pairs_.push_back(pair);
    stats_.shadow_pairs_stored = shadow_pairs_.size();
    return true;
}

bool OrganHub::validate_shadow_commissioning(size_t min_pairs, float min_mean_cos) {
    if (shadow_pairs_.size() < min_pairs) {
        shadow_validated_ = false;
        stats_.shadow_validated = false;
        return false;
    }
    double sum_cos = 0.0;
    for (const auto& p : shadow_pairs_) {
        double dot = 0.0, ns2 = 0.0, nd2 = 0.0;
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            dot += static_cast<double>(p.src_vec[i]) * static_cast<double>(p.dst_vec[i]);
            ns2 += static_cast<double>(p.src_vec[i]) * static_cast<double>(p.src_vec[i]);
            nd2 += static_cast<double>(p.dst_vec[i]) * static_cast<double>(p.dst_vec[i]);
        }
        const double denom = std::sqrt(ns2 * nd2);
        sum_cos += (denom > 1e-12) ? (dot / denom) : 0.0;
    }
    const float mean_cos = static_cast<float>(sum_cos / static_cast<double>(shadow_pairs_.size()));
    shadow_validated_ = (mean_cos >= min_mean_cos);
    stats_.shadow_validated = shadow_validated_;
    return shadow_validated_;
}

const WaitEntry* OrganHub::find_wait(IntentId id) const {
    for (const auto& w : waits_) {
        if (w.intent_id == id) return &w;
    }
    return nullptr;
}

}  // namespace v4
