#pragma once
// SynapticContinuum V4 — Optional, derived, asynchronous RendezvousIndex (Wave B2).
// - Starts with zero centers; birth after 4 distinct mutually coherent uncovered windows.
// - 16 coarse spatial buckets (top-4 vector sign bits; NO full center scan!).
// - Many-to-many posting (up to 3 nearby centers).
// - Bounded lossy async visit queue (cap 1024) tracking enqueued/dropped visits.
// - Publishes immutable std::shared_ptr<const RendezvousSnapshot> for lock-free reads.
// - NEVER mutates authoritative SlabStore coordinates!

#include "../common/v4_records.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace v4 {

struct RendezvousPosting {
    WindowId window_id;
    ActId    act_id;
    PhysHint hint;
    OccRole  role               = OccRole::OBSERVED_REPORT;
    uint64_t time_ms            = 0;
    uint64_t public_release_seq = 0;
    TrajId   traj_id;
    GroupId  group_id;
};

struct RendezvousCenter {
    uint32_t center_id              = 0;
    uint32_t version                = 1;
    uint32_t bucket_id              = 0;
    uint64_t visit_count            = 0;
    uint64_t max_public_release_seq = 0;
    float    coord[V4_DIM]{};
    std::vector<RendezvousPosting> postings;
};

struct RendezvousSnapshot {
    static constexpr size_t kNumBuckets = 16u;
    uint64_t                                   generation             = 0;
    uint64_t                                   max_public_release_seq = 0;
    uint64_t                                   lag_ms                 = 0;
    bool                                       enabled                = true;
    std::vector<RendezvousCenter>              centers;
    std::array<std::vector<size_t>, kNumBuckets> buckets;

    std::vector<RendezvousPosting> query_shortlist(const float query_z[V4_DIM],
                                                   uint64_t now_ms,
                                                   uint32_t max_k = 32u,
                                                   uint64_t* out_watermark = nullptr) const;
};

struct RendezvousConfig {
    bool     enabled            = true;
    uint64_t lag_ms             = 0;
    uint32_t birth_min_support  = 4u;
    float    birth_cos_dist     = 0.08f;
    float    ema_alpha          = 0.05f;
    uint32_t max_centers        = 256u;
    uint32_t max_postings_each  = 64u;
    uint32_t max_pending_uncov  = 64u;
    uint32_t max_centers_per_post = 3u;
    size_t   visit_queue_cap    = 1024u;
};

class RendezvousIndex {
public:
    explicit RendezvousIndex(const RendezvousConfig& cfg = RendezvousConfig{});

    void set_enabled(bool en);
    bool enabled() const { return cfg_.enabled; }
    void set_lag_ms(uint64_t lag);
    uint64_t lag_ms() const { return cfg_.lag_ms; }
    void set_paused(bool p) { paused_.store(p); }
    bool is_paused() const { return paused_.load(); }

    // Synchronous visit intake (preserved for unit tests & direct callers).
    bool observe_visit(const RendezvousPosting& posting, const float z_fp32[V4_DIM]);

    // Bounded lossy async visit queue (accepts OBSERVED, IMAGINED, RECALLED!).
    bool try_enqueue_visit(const RendezvousPosting& posting, const float z_fp32[V4_DIM]);
    size_t process_visit_batch(size_t max_n = 64u);

    // Lock-free immutable snapshot for ContextBuilder.
    std::shared_ptr<const RendezvousSnapshot> snapshot() const;

    std::vector<RendezvousPosting> query_shortlist(const float query_z[V4_DIM],
                                                   uint64_t now_ms,
                                                   uint32_t max_k = 32u,
                                                   uint64_t* out_watermark = nullptr) const;

    void clear();

    size_t center_count() const;
    size_t pending_count() const;
    uint64_t max_public_release_seq() const;
    uint64_t visits_enqueued() const { return visits_enqueued_.load(); }
    uint64_t visits_dropped() const { return visits_dropped_.load(); }
    const RendezvousConfig& config() const { return cfg_; }
    const std::vector<RendezvousCenter>& centers() const { return centers_; }

    static uint32_t compute_bucket(const float z[V4_DIM]);

private:
    struct PendingUncovered {
        RendezvousPosting posting;
        float             coord[V4_DIM]{};
    };
    struct QueuedVisit {
        RendezvousPosting posting;
        float             coord[V4_DIM]{};
    };

    bool observe_visit_locked(const RendezvousPosting& posting, const float z_fp32[V4_DIM]);
    void publish_snapshot_locked();

    RendezvousConfig               cfg_;
    std::atomic<bool>              paused_{false};
    std::atomic<uint64_t>          visits_enqueued_{0};
    std::atomic<uint64_t>          visits_dropped_{0};

    mutable std::mutex             q_mu_;
    std::deque<QueuedVisit>        visit_queue_;

    mutable std::mutex             mu_;
    uint32_t                       next_center_id_ = 1u;
    uint64_t                       gen_ = 0;
    uint64_t                       max_wm_ = 0;
    size_t                         dirty_visits_since_pub_ = 0;
    size_t                         last_published_centers_ = 0;
    std::chrono::steady_clock::time_point last_publish_tp_{};
    std::vector<RendezvousCenter>  centers_;
    std::vector<PendingUncovered>  pending_;

    mutable std::mutex                        snap_mu_;
    std::shared_ptr<const RendezvousSnapshot> snap_;
};

}  // namespace v4
