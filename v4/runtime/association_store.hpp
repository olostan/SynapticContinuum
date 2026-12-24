#pragma once
// SynapticContinuum V4 — Activity-silent priming (A1), approximate-context habituation (A2),
// separate expression intent trace (r_expr), and A3/D1 hooks.
// Zero external deps; carries conservative C5 max_public_release_seq watermarks.

#include "../common/v4_records.hpp"
#include "slab_store.hpp"

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace v4 {

// A1 key: (WindowId, OccRole, key_version) — NEVER bare fresh ActId or mutable centroid!
struct A1PrimeKey {
    WindowId window_id;
    OccRole  role        = OccRole::OBSERVED_REPORT;
    uint8_t  pad[3]      = {0, 0, 0};
    uint32_t key_version = 1u;

    bool operator==(const A1PrimeKey& o) const {
        return window_id == o.window_id && role == o.role && key_version == o.key_version;
    }
};

struct A1PrimeKeyHash {
    size_t operator()(const A1PrimeKey& k) const noexcept {
        uint64_t h = hash_logical_id(k.window_id.id);
        uint8_t r = static_cast<uint8_t>(k.role);
        h = fnv1a64(&r, sizeof(r), h);
        h = fnv1a64(&k.key_version, sizeof(k.key_version), h);
        return static_cast<size_t>(h);
    }
};

struct A1PrimeEntry {
    A1PrimeKey key;
    ActId      anchor_act_id;
    PhysHint   hint;
    float      value                  = 0.0f;
    uint64_t   last_ms                = 0;
    uint64_t   last_event_hash        = 0;  // event coalescing
    uint64_t   max_public_release_seq = 0;
};

struct ActivePrimedCandidate {
    A1PrimeKey key;
    ActId      anchor_act_id;
    PhysHint   hint;
    float      priming_val            = 0.0f;
    uint64_t   max_public_release_seq = 0;
};

// A2 approximate-context fingerprint (NOT bare z and NOT fresh ActId)
struct A2ContextKey {
    OccRole  role          = OccRole::IMAGINED;
    uint8_t  pad[3]        = {0, 0, 0};
    uint32_t target_kind   = 0;
    uint64_t group_hash    = 0;
    uint64_t space_id      = 0;
    uint64_t ordered_fp    = 0;  // hash of ordered context/history fingerprint
    uint32_t key_version   = 1u;
    uint32_t reserved      = 0;

    bool compatible(const A2ContextKey& o) const {
        return role == o.role && target_kind == o.target_kind &&
               group_hash == o.group_hash && space_id == o.space_id &&
               key_version == o.key_version;
    }
};

struct A2RingEntry {
    A2ContextKey key;
    float        vec[V4_DIM]{};
    float        value                  = 0.0f;
    uint64_t     last_ms                = 0;
    uint64_t     max_public_release_seq = 0;
    uint8_t      valid                  = 0;
};

struct AssociationConfig {
    bool     enable_a1          = true;
    bool     enable_a2          = true;
    bool     enable_a3          = false;  // full A3 consolidation enabled in S2/S3
    bool     enable_d1          = false;  // full D1 dispositions enabled in S3/S4
    float    a1_tau_ms          = 10000.0f;
    float    a1_pulse_gain      = 0.25f;
    float    a1_active_thresh   = 0.05f;
    uint32_t a1_top_k           = 16u;
    uint32_t a1_max_entries     = 4096u;
    float    a2_tau_ms          = 15000.0f;
    float    a2_pulse_gain      = 0.35f;
    float    a2_cos_lo          = 0.90f;
    float    a2_cos_hi          = 0.97f;
    float    expr_tau_ms        = 30000.0f;
    float    expr_pulse_gain    = 0.50f;
    uint32_t a3_max_bridges     = 16384u;
    float    a3_eta             = 0.25f;
    uint32_t d1_min_support     = 3u;
    float    d1_alpha           = 0.20f;
};

class AssociationStore {
public:
    static constexpr size_t kRingSize = 32u;

    explicit AssociationStore(const AssociationConfig& cfg = AssociationConfig{});

    // ---- A1 activity-silent priming ----
    void pulse_a1(const A1PrimeKey& key,
                  ActId anchor_act_id,
                  const PhysHint& hint,
                  uint64_t now_ms,
                  LogicalId event_id,
                  uint64_t public_release_seq);

    float query_a1(const A1PrimeKey& key, uint64_t now_ms) const;

    // Publish bounded top-K active primed entries (p >= thresh) for pre-shortlist discovery.
    std::vector<ActivePrimedCandidate> publish_active_primed(uint64_t now_ms,
                                                             uint32_t max_k = 0,
                                                             uint64_t* out_watermark = nullptr) const;

    // ---- A2 approximate-context habituation (separate ring from r_expr!) ----
    float query_a2(const A2ContextKey& key,
                   const float ctx_vec[V4_DIM],
                   uint64_t now_ms,
                   uint64_t* out_watermark = nullptr) const;

    void pulse_a2(const A2ContextKey& key,
                  const float ctx_vec[V4_DIM],
                  uint64_t now_ms,
                  uint64_t public_release_seq);

    // ---- E0 separate attempted-intent trace (r_expr, tau=30s) ----
    float query_expr_trace(const A2ContextKey& key,
                           const float intent_vec[V4_DIM],
                           uint64_t now_ms) const;

    void pulse_expr_trace(const A2ContextKey& key,
                          const float intent_vec[V4_DIM],
                          uint64_t now_ms,
                          uint64_t public_release_seq);

    // ---- A3 durable associative bridge hooks ----
    bool nominate_bridge(const AssociativeBridge& br);
    bool consolidate_bridge(uint64_t src_key_hash,
                            WindowId dst_window_id,
                            uint64_t episode_key,
                            uint64_t now_ms);
    std::vector<AssociativeBridge> query_bridges(uint64_t src_key_hash,
                                                 uint64_t now_ms,
                                                 uint32_t max_k = 8u) const;

    // ---- D0/D1 contextual disposition hooks ----
    void record_disposition(uint64_t key_hash,
                            uint32_t action_code,
                            uint64_t episode_key,
                            float o_recruit,
                            float o_discriminate,
                            float o_cue_use,
                            float o_overload,
                            bool is_noop,
                            uint64_t now_ms);
    float query_disposition_offset(uint64_t key_hash, uint32_t action_code) const;

    // Watermark & config accessors
    uint64_t max_watermark_a1() const { return max_wm_a1_; }
    uint64_t max_watermark_a2() const { return max_wm_a2_; }
    uint64_t max_watermark_a3() const { return max_wm_a3_; }
    uint64_t max_watermark_d1() const { return max_wm_d1_; }
    size_t a1_size() const { return a1_map_.size(); }
    size_t a3_size() const { return bridges_.size(); }
    size_t d1_size() const { return disp_map_.size(); }
    const AssociationConfig& config() const { return cfg_; }
    void set_config(const AssociationConfig& cfg) { cfg_ = cfg; }
    void clear_a1();
    void clear_a2();

private:
    static float decay_val(float v, uint64_t t0_ms, uint64_t now_ms, float tau_ms);
    float query_ring(const std::array<A2RingEntry, kRingSize>& ring,
                     const A2ContextKey& key,
                     const float vec[V4_DIM],
                     uint64_t now_ms,
                     float tau_ms,
                     uint64_t* out_watermark) const;
    void pulse_ring(std::array<A2RingEntry, kRingSize>& ring,
                    size_t& cursor,
                    const A2ContextKey& key,
                    const float vec[V4_DIM],
                    uint64_t now_ms,
                    float tau_ms,
                    float pulse_gain,
                    uint64_t public_release_seq);
    void evict_a1_if_needed(uint64_t now_ms);

    AssociationConfig cfg_;
    std::unordered_map<A1PrimeKey, A1PrimeEntry, A1PrimeKeyHash> a1_map_;
    std::array<A2RingEntry, kRingSize> a2_ring_{};
    size_t                             a2_cursor_ = 0;
    std::array<A2RingEntry, kRingSize> expr_ring_{};
    size_t                             expr_cursor_ = 0;

    std::vector<AssociativeBridge> bridges_;
    std::unordered_map<uint64_t, DispositionStats> disp_map_;

    uint64_t max_wm_a1_ = 0;
    uint64_t max_wm_a2_ = 0;
    uint64_t max_wm_a3_ = 0;
    uint64_t max_wm_d1_ = 0;
};

}  // namespace v4
