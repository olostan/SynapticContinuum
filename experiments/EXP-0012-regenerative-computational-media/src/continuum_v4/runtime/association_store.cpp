// SynapticContinuum V4 — AssociationStore (A1/A2/r_expr/A3/D1) implementation.

#include "association_store.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace v4 {

AssociationStore::AssociationStore(const AssociationConfig& cfg) : cfg_(cfg) {}

float AssociationStore::decay_val(float v, uint64_t t0_ms, uint64_t now_ms, float tau_ms) {
    if (v <= 0.0f || tau_ms <= 0.0f) return 0.0f;
    if (now_ms <= t0_ms) return v;
    const float dt = static_cast<float>(now_ms - t0_ms);
    return v * std::exp(-dt / tau_ms);
}

void AssociationStore::evict_a1_if_needed(uint64_t now_ms) {
    while (a1_map_.size() > cfg_.a1_max_entries && !a1_map_.empty()) {
        auto worst = a1_map_.begin();
        float worst_v = decay_val(worst->second.value, worst->second.last_ms, now_ms, cfg_.a1_tau_ms);
        for (auto it = std::next(a1_map_.begin()); it != a1_map_.end(); ++it) {
            float v = decay_val(it->second.value, it->second.last_ms, now_ms, cfg_.a1_tau_ms);
            if (v < worst_v) {
                worst_v = v;
                worst = it;
            }
        }
        a1_map_.erase(worst);
    }
}

void AssociationStore::pulse_a1(const A1PrimeKey& key,
                                ActId anchor_act_id,
                                const PhysHint& hint,
                                uint64_t now_ms,
                                LogicalId event_id,
                                uint64_t public_release_seq) {
    if (!cfg_.enable_a1 || !key.window_id.valid()) return;
    const uint64_t ev_hash = event_id.valid() ? hash_logical_id(event_id) : 0ULL;

    auto it = a1_map_.find(key);
    if (it != a1_map_.end()) {
        A1PrimeEntry& e = it->second;
        // Coalesce repeated cues from the exact same occurrence/event.
        if (ev_hash != 0ULL && e.last_event_hash == ev_hash) return;
        float decayed = decay_val(e.value, e.last_ms, now_ms, cfg_.a1_tau_ms);
        e.value = v4_clamp(decayed + cfg_.a1_pulse_gain * (1.0f - decayed), 0.0f, 1.0f);
        e.last_ms = (now_ms > e.last_ms) ? now_ms : e.last_ms;
        e.last_event_hash = ev_hash;
        if (hint.has_hint()) e.hint = hint;
        if (anchor_act_id.valid()) e.anchor_act_id = anchor_act_id;
        if (public_release_seq > e.max_public_release_seq) {
            e.max_public_release_seq = public_release_seq;
        }
    } else {
        A1PrimeEntry e;
        e.key = key;
        e.anchor_act_id = anchor_act_id;
        e.hint = hint;
        e.value = v4_clamp(cfg_.a1_pulse_gain, 0.0f, 1.0f);
        e.last_ms = now_ms;
        e.last_event_hash = ev_hash;
        e.max_public_release_seq = public_release_seq;
        a1_map_[key] = e;
        evict_a1_if_needed(now_ms);
    }
    if (public_release_seq > max_wm_a1_) max_wm_a1_ = public_release_seq;
}

float AssociationStore::query_a1(const A1PrimeKey& key, uint64_t now_ms) const {
    if (!cfg_.enable_a1) return 0.0f;
    auto it = a1_map_.find(key);
    if (it == a1_map_.end()) return 0.0f;
    return decay_val(it->second.value, it->second.last_ms, now_ms, cfg_.a1_tau_ms);
}

std::vector<ActivePrimedCandidate> AssociationStore::publish_active_primed(
    uint64_t now_ms,
    uint32_t max_k,
    uint64_t* out_watermark) const {
    std::vector<ActivePrimedCandidate> out;
    if (out_watermark) *out_watermark = 0;
    if (!cfg_.enable_a1) return out;

    const uint32_t k_cap = (max_k == 0) ? cfg_.a1_top_k : max_k;
    out.reserve(a1_map_.size());
    for (const auto& kv : a1_map_) {
        const A1PrimeEntry& e = kv.second;
        float p = decay_val(e.value, e.last_ms, now_ms, cfg_.a1_tau_ms);
        if (p < cfg_.a1_active_thresh) continue;
        ActivePrimedCandidate c;
        c.key = e.key;
        c.anchor_act_id = e.anchor_act_id;
        c.hint = e.hint;
        c.priming_val = p;
        c.max_public_release_seq = e.max_public_release_seq;
        out.push_back(c);
    }
    std::sort(out.begin(), out.end(), [](const ActivePrimedCandidate& a, const ActivePrimedCandidate& b) {
        if (a.priming_val != b.priming_val) return a.priming_val > b.priming_val;
        return b.key.window_id < a.key.window_id;
    });
    if (out.size() > k_cap) out.resize(k_cap);

    if (out_watermark) {
        uint64_t wm = 0;
        for (const auto& c : out) {
            if (c.max_public_release_seq > wm) wm = c.max_public_release_seq;
        }
        *out_watermark = wm;
    }
    return out;
}

float AssociationStore::query_ring(const std::array<A2RingEntry, kRingSize>& ring,
                                   const A2ContextKey& key,
                                   const float vec[V4_DIM],
                                   uint64_t now_ms,
                                   float tau_ms,
                                   uint64_t* out_watermark) const {
    if (out_watermark) *out_watermark = 0;
    if (!vec) return 0.0f;
    float best = 0.0f;
    uint64_t wm = 0;
    const float span = v4_maxf(cfg_.a2_cos_hi - cfg_.a2_cos_lo, 1e-4f);

    for (const auto& e : ring) {
        if (!e.valid) continue;
        if (!e.key.compatible(key)) continue;
        float decayed = decay_val(e.value, e.last_ms, now_ms, tau_ms);
        if (decayed <= 1e-5f) continue;

        float cos_sim = v4_vec_dot(e.vec, vec, V4_DIM);
        if (!v4_isfinite(cos_sim) || cos_sim <= cfg_.a2_cos_lo) continue;
        // Exact ordered context fingerprint match boosts taper; different history attenuates.
        float fp_factor = (e.key.ordered_fp == key.ordered_fp) ? 1.0f : 0.35f;
        float taper = v4_clamp((cos_sim - cfg_.a2_cos_lo) / span, 0.0f, 1.0f);
        float score = v4_clamp(decayed * taper * fp_factor, 0.0f, 1.0f);
        if (score > best) {
            best = score;
            wm = e.max_public_release_seq;
        }
    }
    if (out_watermark) *out_watermark = wm;
    return best;
}

void AssociationStore::pulse_ring(std::array<A2RingEntry, kRingSize>& ring,
                                  size_t& cursor,
                                  const A2ContextKey& key,
                                  const float vec[V4_DIM],
                                  uint64_t now_ms,
                                  float tau_ms,
                                  float pulse_gain,
                                  uint64_t public_release_seq) {
    if (!vec || !v4_vec_all_finite(vec, V4_DIM)) return;
    // Update existing compatible close match with matching ordered_fp if present.
    for (auto& e : ring) {
        if (!e.valid) continue;
        if (!e.key.compatible(key) || e.key.ordered_fp != key.ordered_fp) continue;
        float cos_sim = v4_vec_dot(e.vec, vec, V4_DIM);
        if (cos_sim >= cfg_.a2_cos_hi) {
            float d = decay_val(e.value, e.last_ms, now_ms, tau_ms);
            e.value = v4_clamp(d + pulse_gain * (1.0f - d), 0.0f, 1.0f);
            e.last_ms = (now_ms > e.last_ms) ? now_ms : e.last_ms;
            if (public_release_seq > e.max_public_release_seq) {
                e.max_public_release_seq = public_release_seq;
            }
            return;
        }
    }
    A2RingEntry& slot = ring[cursor % kRingSize];
    cursor = (cursor + 1u) % kRingSize;
    slot.key = key;
    std::memcpy(slot.vec, vec, sizeof(slot.vec));
    slot.value = v4_clamp(pulse_gain, 0.0f, 1.0f);
    slot.last_ms = now_ms;
    slot.max_public_release_seq = public_release_seq;
    slot.valid = 1u;
}

float AssociationStore::query_a2(const A2ContextKey& key,
                                 const float ctx_vec[V4_DIM],
                                 uint64_t now_ms,
                                 uint64_t* out_watermark) const {
    if (!cfg_.enable_a2) {
        if (out_watermark) *out_watermark = 0;
        return 0.0f;
    }
    return query_ring(a2_ring_, key, ctx_vec, now_ms, cfg_.a2_tau_ms, out_watermark);
}

void AssociationStore::pulse_a2(const A2ContextKey& key,
                                const float ctx_vec[V4_DIM],
                                uint64_t now_ms,
                                uint64_t public_release_seq) {
    if (!cfg_.enable_a2) return;
    pulse_ring(a2_ring_, a2_cursor_, key, ctx_vec, now_ms,
               cfg_.a2_tau_ms, cfg_.a2_pulse_gain, public_release_seq);
    if (public_release_seq > max_wm_a2_) max_wm_a2_ = public_release_seq;
}

float AssociationStore::query_expr_trace(const A2ContextKey& key,
                                         const float intent_vec[V4_DIM],
                                         uint64_t now_ms) const {
    return query_ring(expr_ring_, key, intent_vec, now_ms, cfg_.expr_tau_ms, nullptr);
}

void AssociationStore::pulse_expr_trace(const A2ContextKey& key,
                                        const float intent_vec[V4_DIM],
                                        uint64_t now_ms,
                                        uint64_t public_release_seq) {
    pulse_ring(expr_ring_, expr_cursor_, key, intent_vec, now_ms,
               cfg_.expr_tau_ms, cfg_.expr_pulse_gain, public_release_seq);
}

bool AssociationStore::nominate_bridge(const AssociativeBridge& br) {
    if (!cfg_.enable_a3 || !br.dst_window_id.valid()) return false;
    for (auto& existing : bridges_) {
        if (existing.src_key_hash == br.src_key_hash &&
            existing.dst_window_id == br.dst_window_id) {
            return false;  // Already nominated
        }
    }
    if (bridges_.size() >= cfg_.a3_max_bridges) {
        // Evict weakest unconsolidated bridge first
        size_t victim = 0;
        for (size_t i = 1; i < bridges_.size(); ++i) {
            if (bridges_[i].strength < bridges_[victim].strength) victim = i;
        }
        bridges_[victim] = br;
    } else {
        bridges_.push_back(br);
    }
    return true;
}

bool AssociationStore::consolidate_bridge(uint64_t src_key_hash,
                                          WindowId dst_window_id,
                                          uint64_t episode_key,
                                          uint64_t now_ms) {
    if (!cfg_.enable_a3) return false;
    for (auto& br : bridges_) {
        if (br.src_key_hash == src_key_hash && br.dst_window_id == dst_window_id) {
            // One bounded update per distinct episode/lineage group
            if (episode_key != 0ULL && br.last_episode_key == episode_key) return false;
            br.strength = v4_clamp(br.strength + cfg_.a3_eta * (1.0f - br.strength), 0.0f, 1.0f);
            br.reuse_count += 1u;
            br.last_episode_key = episode_key;
            br.last_used_ms = now_ms;
            if (br.reuse_count >= 2u) br.consolidated = 1u;
            return true;
        }
    }
    return false;
}

std::vector<AssociativeBridge> AssociationStore::query_bridges(uint64_t src_key_hash,
                                                               uint64_t now_ms,
                                                               uint32_t max_k) const {
    std::vector<AssociativeBridge> out;
    if (!cfg_.enable_a3) return out;
    for (const auto& br : bridges_) {
        if (br.src_key_hash != src_key_hash) continue;
        if (br.expiry_ms > 0 && now_ms > br.expiry_ms) continue;
        out.push_back(br);
    }
    std::sort(out.begin(), out.end(), [](const AssociativeBridge& a, const AssociativeBridge& b) {
        return a.strength > b.strength;
    });
    if (out.size() > max_k) out.resize(max_k);
    return out;
}

void AssociationStore::record_disposition(uint64_t key_hash,
                                          uint32_t action_code,
                                          uint64_t episode_key,
                                          float o_recruit,
                                          float o_discriminate,
                                          float o_cue_use,
                                          float o_overload,
                                          bool is_noop,
                                          uint64_t now_ms) {
    if (!cfg_.enable_d1) return;
    const uint64_t k = fnv1a64(&action_code, sizeof(action_code), key_hash);
    DispositionStats& ds = disp_map_[k];
    if (episode_key != 0ULL && ds.last_episode_key == episode_key) return;
    const float a = cfg_.d1_alpha;
    ds.key_hash = key_hash;
    ds.action_code = action_code;
    ds.support_count += 1u;
    if (is_noop) {
        ds.ema_noop_recruit = (1.0f - a) * ds.ema_noop_recruit + a * o_recruit;
    } else {
        ds.ema_recruit = (1.0f - a) * ds.ema_recruit + a * o_recruit;
        ds.ema_discriminate = (1.0f - a) * ds.ema_discriminate + a * o_discriminate;
        ds.ema_cue_use = (1.0f - a) * ds.ema_cue_use + a * o_cue_use;
        ds.ema_overload = (1.0f - a) * ds.ema_overload + a * o_overload;
    }
    ds.last_episode_key = episode_key;
    ds.updated_ms = now_ms;
}

float AssociationStore::query_disposition_offset(uint64_t key_hash, uint32_t action_code) const {
    if (!cfg_.enable_d1) return 0.0f;
    const uint64_t k = fnv1a64(&action_code, sizeof(action_code), key_hash);
    auto it = disp_map_.find(k);
    if (it == disp_map_.end() || it->second.support_count < cfg_.d1_min_support) return 0.0f;
    const DispositionStats& ds = it->second;
    return v4_clamp(ds.ema_recruit - ds.ema_noop_recruit, -1.0f, 1.0f);
}

void AssociationStore::clear_a1() {
    a1_map_.clear();
    max_wm_a1_ = 0;
}

void AssociationStore::clear_a2() {
    a2_ring_ = {};
    a2_cursor_ = 0;
    max_wm_a2_ = 0;
}

}  // namespace v4
