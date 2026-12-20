#pragma once
// SynapticContinuum V4 — Durable Associative Bridges (A3) & Contextual Dispositions (D0/D1).
// A3 bridges survive long after transient A1 priming decays (tau=10s).
// Distinct-episode reuse consolidation prevents fork inflation.
// D1 stores masked scoped contingency EMA (m(action) - m(no-op)); ZERO reply-count reward!

#include "../common/v4_records.hpp"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace v4 {

struct A3BridgeConfig {
    bool     enabled            = true;
    uint32_t max_bridges        = 16384u;
    float    init_strength      = 0.20f;
    float    eta                = 0.25f;   // w <- w + eta * (1 - w) on distinct-episode reuse
    uint32_t consolidate_reuses = 2u;
    uint64_t default_ttl_ms     = 3600ULL * 1000ULL;  // 1 hour default durable TTL
};

class A3BridgeStore {
public:
    A3BridgeConfig& mutable_config() { return cfg_; }
    explicit A3BridgeStore(const A3BridgeConfig& cfg = A3BridgeConfig{});

    // Nominate a weak unconfirmed bridge from actual cue->recall or causal contribution.
    bool nominate(uint64_t src_key_hash,
                  uint32_t src_key_version,
                  WindowId dst_window_id,
                  ActId dst_act_id,
                  const PhysHint& dst_hint,
                  OccRole origin_role,
                  uint64_t episode_key,
                  uint64_t now_ms,
                  uint64_t public_release_seq = 0);

    // Consolidate on distinct later episode reuse (repeated forks/same episode ignored!).
    bool record_reuse(uint64_t src_key_hash,
                      WindowId dst_window_id,
                      uint64_t episode_key,
                      uint64_t now_ms,
                      uint64_t public_release_seq = 0);

    // Query compatible bridges sorted by strength (survives after A1 decays!).
    std::vector<AssociativeBridge> query(uint64_t src_key_hash,
                                         uint64_t now_ms,
                                         uint32_t max_k = 8u,
                                         uint64_t* out_watermark = nullptr) const;

    // Remove a specific bridge (ablation / withdrawal control).
    bool remove_bridge(uint64_t src_key_hash, WindowId dst_window_id);

    // Expire stale bridges past expiry_ms.
    size_t expire_before(uint64_t now_ms);

    void clear();
    size_t size() const { return bridges_.size(); }
    size_t consolidated_count() const;
    uint64_t max_public_release_seq() const { return max_wm_; }
    const std::vector<AssociativeBridge>& all() const { return bridges_; }
    void restore_all(const std::vector<AssociativeBridge>& brs, uint64_t max_wm);

private:
    A3BridgeConfig                 cfg_;
    std::vector<AssociativeBridge> bridges_;
    std::vector<uint64_t>          wm_per_bridge_;
    uint64_t                       max_wm_ = 0;
};

struct DispositionConfig {
    bool     enabled     = true;
    float    alpha       = 0.20f;
    uint32_t min_support = 2u;
    uint32_t max_buckets = 4096u;
};

class DispositionStore {
public:
    explicit DispositionStore(const DispositionConfig& cfg = DispositionConfig{});

    // Record a single distinct-episode contingency observation.
    // Missing/censored channels pass NAN -> ignored (zero update, never treated as 0!).
    // Reply or silence alone is NEVER a reward or penalty.
    bool record(uint64_t key_hash,
                uint32_t action_code,
                uint64_t episode_key,
                float o_recruit,
                float o_discriminate,
                float o_cue_use,
                float o_overload,
                bool is_noop,
                uint64_t now_ms,
                uint64_t public_release_seq = 0);

    // Returns clipped supported difference (ema_recruit(action) - ema_noop_recruit),
    // or 0.0f if insufficient support or disabled (D0).
    float query_offset(uint64_t key_hash, uint32_t action_code) const;

    bool get_stats(uint64_t key_hash, uint32_t action_code, DispositionStats& out) const;
    void set_enabled(bool en) { cfg_.enabled = en; }
    bool enabled() const { return cfg_.enabled; }
    size_t size() const { return buckets_.size(); }
    uint64_t max_public_release_seq() const { return max_wm_; }
    void clear();
    std::vector<DispositionStats> snapshot_all() const;
    void restore_all(const std::vector<DispositionStats>& items, uint64_t max_wm);

private:
    DispositionConfig                                 cfg_;
    std::unordered_map<uint64_t, DispositionStats>    buckets_;
    uint64_t                                          max_wm_ = 0;
};

}  // namespace v4
