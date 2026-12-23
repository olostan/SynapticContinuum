// SynapticContinuum V4 — A3BridgeStore & D0/D1 DispositionStore implementation.

#include "assoc_durable.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cmath>

namespace v4 {

A3BridgeStore::A3BridgeStore(const A3BridgeConfig& cfg) : cfg_(cfg) {}

bool A3BridgeStore::nominate(uint64_t src_key_hash,
                             uint32_t src_key_version,
                             WindowId dst_window_id,
                             ActId dst_act_id,
                             const PhysHint& dst_hint,
                             OccRole origin_role,
                             uint64_t episode_key,
                             uint64_t now_ms,
                             uint64_t public_release_seq) {
    if (!cfg_.enabled || src_key_hash == 0ULL || !dst_window_id.valid()) return false;
    for (size_t i = 0; i < bridges_.size(); ++i) {
        if (bridges_[i].src_key_hash == src_key_hash &&
            bridges_[i].dst_window_id == dst_window_id) {
            return record_reuse(src_key_hash, dst_window_id, episode_key, now_ms, public_release_seq);
        }
    }
    AssociativeBridge br;
    br.src_key_hash = src_key_hash;
    br.src_key_version = src_key_version;
    br.reuse_count = 1u;
    br.dst_window_id = dst_window_id;
    br.dst_act_id = dst_act_id;
    br.dst_hint = dst_hint;
    br.origin_role = origin_role;
    br.consolidated = (cfg_.consolidate_reuses <= 1u) ? 1u : 0u;
    br.strength = v4_clamp(cfg_.init_strength, 0.0f, 1.0f);
    br.created_ms = now_ms;
    br.last_used_ms = now_ms;
    br.expiry_ms = (cfg_.default_ttl_ms > 0) ? (now_ms + cfg_.default_ttl_ms) : 0ULL;
    br.last_episode_key = episode_key;

    if (bridges_.size() >= cfg_.max_bridges) {
        size_t victim = 0;
        for (size_t i = 1; i < bridges_.size(); ++i) {
            if (bridges_[i].strength < bridges_[victim].strength) victim = i;
        }
        bridges_[victim] = br;
        wm_per_bridge_[victim] = public_release_seq;
    } else {
        bridges_.push_back(br);
        wm_per_bridge_.push_back(public_release_seq);
    }
    if (public_release_seq > max_wm_) max_wm_ = public_release_seq;
    return true;
}

bool A3BridgeStore::record_reuse(uint64_t src_key_hash,
                                 WindowId dst_window_id,
                                 uint64_t episode_key,
                                 uint64_t now_ms,
                                 uint64_t public_release_seq) {
    if (!cfg_.enabled) return false;
    for (size_t i = 0; i < bridges_.size(); ++i) {
        AssociativeBridge& br = bridges_[i];
        if (br.src_key_hash != src_key_hash || br.dst_window_id != dst_window_id) continue;
        // Repeated forks or duplicate same-episode references NEVER inflate strength!
        if (episode_key != 0ULL && br.last_episode_key == episode_key) return false;
        br.strength = v4_clamp(br.strength + cfg_.eta * (1.0f - br.strength), 0.0f, 1.0f);
        br.reuse_count += 1u;
        br.last_episode_key = episode_key;
        br.last_used_ms = now_ms;
        if (cfg_.default_ttl_ms > 0) br.expiry_ms = now_ms + cfg_.default_ttl_ms;
        if (br.reuse_count >= cfg_.consolidate_reuses) br.consolidated = 1u;
        if (public_release_seq > wm_per_bridge_[i]) wm_per_bridge_[i] = public_release_seq;
        if (public_release_seq > max_wm_) max_wm_ = public_release_seq;
        return true;
    }
    return false;
}

std::vector<AssociativeBridge> A3BridgeStore::query(uint64_t src_key_hash,
                                                    uint64_t now_ms,
                                                    uint32_t max_k,
                                                    uint64_t* out_watermark) const {
    std::vector<AssociativeBridge> out;
    if (out_watermark) *out_watermark = 0;
    if (!cfg_.enabled) return out;

    uint64_t wm = 0;
    for (size_t i = 0; i < bridges_.size(); ++i) {
        const AssociativeBridge& br = bridges_[i];
        if (br.src_key_hash != src_key_hash) continue;
        if (br.expiry_ms > 0 && now_ms > br.expiry_ms) continue;
        out.push_back(br);
        if (wm_per_bridge_[i] > wm) wm = wm_per_bridge_[i];
    }
    std::sort(out.begin(), out.end(), [](const AssociativeBridge& a, const AssociativeBridge& b) {
        if (a.consolidated != b.consolidated) return a.consolidated > b.consolidated;
        return a.strength > b.strength;
    });
    if (out.size() > max_k) out.resize(max_k);
    if (out_watermark) *out_watermark = wm;
    return out;
}

bool A3BridgeStore::remove_bridge(uint64_t src_key_hash, WindowId dst_window_id) {
    for (size_t i = 0; i < bridges_.size(); ++i) {
        if (bridges_[i].src_key_hash == src_key_hash &&
            bridges_[i].dst_window_id == dst_window_id) {
            bridges_.erase(bridges_.begin() + static_cast<ptrdiff_t>(i));
            wm_per_bridge_.erase(wm_per_bridge_.begin() + static_cast<ptrdiff_t>(i));
            return true;
        }
    }
    return false;
}

size_t A3BridgeStore::expire_before(uint64_t now_ms) {
    size_t removed = 0;
    for (size_t i = 0; i < bridges_.size();) {
        if (bridges_[i].expiry_ms > 0 && now_ms > bridges_[i].expiry_ms) {
            bridges_.erase(bridges_.begin() + static_cast<ptrdiff_t>(i));
            wm_per_bridge_.erase(wm_per_bridge_.begin() + static_cast<ptrdiff_t>(i));
            ++removed;
        } else {
            ++i;
        }
    }
    return removed;
}

void A3BridgeStore::clear() {
    bridges_.clear();
    wm_per_bridge_.clear();
    max_wm_ = 0;
}

size_t A3BridgeStore::consolidated_count() const {
    size_t n = 0;
    for (const auto& br : bridges_) {
        if (br.consolidated) ++n;
    }
    return n;
}

void A3BridgeStore::restore_all(const std::vector<AssociativeBridge>& brs, uint64_t max_wm) {
    bridges_ = brs;
    wm_per_bridge_.assign(bridges_.size(), max_wm);
    max_wm_ = max_wm;
}

// ---------------------------------------------------------------------------
// D0/D1 DispositionStore
// ---------------------------------------------------------------------------
DispositionStore::DispositionStore(const DispositionConfig& cfg) : cfg_(cfg) {}

bool DispositionStore::record(uint64_t key_hash,
                              uint32_t action_code,
                              uint64_t episode_key,
                              float o_recruit,
                              float o_discriminate,
                              float o_cue_use,
                              float o_overload,
                              bool is_noop,
                              uint64_t now_ms,
                              uint64_t public_release_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.enabled) return false;
    const uint64_t k = fnv1a64(&action_code, sizeof(action_code), key_hash);
    if (buckets_.find(k) == buckets_.end() && buckets_.size() >= cfg_.max_buckets) {
        return false;
    }
    DispositionStats& ds = buckets_[k];
    if (episode_key != 0ULL && ds.last_episode_key == episode_key) return false;

    const float a = v4_clamp(cfg_.alpha, 0.01f, 1.0f);
    ds.key_hash = key_hash;
    ds.action_code = action_code;
    bool updated_any = false;
    if (is_noop) {
        if (v4_isfinite(o_recruit)) {
            ds.ema_noop_recruit = (1.0f - a) * ds.ema_noop_recruit + a * o_recruit;
            updated_any = true;
        }
    } else {
        if (v4_isfinite(o_recruit)) {
            ds.ema_recruit = (1.0f - a) * ds.ema_recruit + a * o_recruit;
            updated_any = true;
        }
        if (v4_isfinite(o_discriminate)) {
            ds.ema_discriminate = (1.0f - a) * ds.ema_discriminate + a * o_discriminate;
            updated_any = true;
        }
        if (v4_isfinite(o_cue_use)) {
            ds.ema_cue_use = (1.0f - a) * ds.ema_cue_use + a * o_cue_use;
            updated_any = true;
        }
        if (v4_isfinite(o_overload)) {
            ds.ema_overload = (1.0f - a) * ds.ema_overload + a * o_overload;
            updated_any = true;
        }
    }
    if (!updated_any) return false;  // All channels masked/censored -> no update!
    ds.support_count += 1u;
    ds.last_episode_key = episode_key;
    ds.updated_ms = now_ms;
    ds.version += 1u;
    if (public_release_seq > max_wm_) max_wm_ = public_release_seq;
    return true;
}

float DispositionStore::query_offset(uint64_t key_hash, uint32_t action_code) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.enabled) return 0.0f;
    const uint64_t k = fnv1a64(&action_code, sizeof(action_code), key_hash);
    auto it = buckets_.find(k);
    if (it == buckets_.end() || it->second.support_count < cfg_.min_support) return 0.0f;
    const DispositionStats& ds = it->second;
    const float diff = (ds.ema_recruit - ds.ema_noop_recruit) + 0.5f * ds.ema_discriminate -
                       0.5f * ds.ema_overload;
    return v4_clamp(diff, -1.0f, 1.0f);
}

bool DispositionStore::get_stats(uint64_t key_hash, uint32_t action_code, DispositionStats& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t k = fnv1a64(&action_code, sizeof(action_code), key_hash);
    auto it = buckets_.find(k);
    if (it == buckets_.end()) return false;
    out = it->second;
    return true;
}

void DispositionStore::set_enabled(bool en) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.enabled = en;
}

bool DispositionStore::enabled() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_.enabled;
}

size_t DispositionStore::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return buckets_.size();
}

uint64_t DispositionStore::max_public_release_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_wm_;
}

void DispositionStore::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    buckets_.clear();
    max_wm_ = 0;
}

std::vector<DispositionStats> DispositionStore::snapshot_all() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<DispositionStats> out;
    out.reserve(buckets_.size());
    for (const auto& kv : buckets_) out.push_back(kv.second);
    return out;
}

void DispositionStore::restore_all(const std::vector<DispositionStats>& items, uint64_t max_wm) {
    std::lock_guard<std::mutex> lk(mu_);
    buckets_.clear();
    for (const auto& ds : items) {
        const uint64_t k = fnv1a64(&ds.action_code, sizeof(ds.action_code), ds.key_hash);
        buckets_[k] = ds;
    }
    max_wm_ = max_wm;
}

}  // namespace v4
