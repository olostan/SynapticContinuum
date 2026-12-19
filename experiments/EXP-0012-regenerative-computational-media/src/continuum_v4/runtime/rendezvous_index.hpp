#pragma once
// SynapticContinuum V4 — Optional, derived, asynchronous RendezvousIndex.
// Starts with zero centers; birth after 4 distinct mutually coherent uncovered windows
// (cos_dist > 0.15). Bounded EMA update (alpha = 0.05). NEVER mutates occurrence coords!

#include "../common/v4_records.hpp"

#include <cstdint>
#include <vector>

namespace v4 {

struct RendezvousPosting {
    WindowId window_id;
    ActId    act_id;
    PhysHint hint;
    OccRole  role                   = OccRole::OBSERVED_REPORT;
    uint64_t time_ms                = 0;
    uint64_t public_release_seq     = 0;
};

struct RendezvousCenter {
    uint32_t center_id              = 0;
    uint32_t version                = 1;
    uint64_t visit_count            = 0;
    uint64_t max_public_release_seq = 0;
    float    coord[V4_DIM]{};
    std::vector<RendezvousPosting> postings;
};

struct RendezvousConfig {
    bool     enabled            = true;
    uint64_t lag_ms             = 0;       // optional simulated lag (only serve postings <= now - lag)
    uint32_t birth_min_support  = 4u;      // 4 distinct mutually coherent uncovered windows
    float    birth_cos_dist     = 0.15f;   // cosine distance > 0.15 from existing centers
    float    ema_alpha          = 0.05f;   // bounded normalized EMA center update
    uint32_t max_centers        = 256u;
    uint32_t max_postings_each  = 64u;
    uint32_t max_pending_uncov  = 64u;
};

class RendezvousIndex {
public:
    explicit RendezvousIndex(const RendezvousConfig& cfg = RendezvousConfig{});

    void set_enabled(bool en) { cfg_.enabled = en; }
    bool enabled() const { return cfg_.enabled; }
    void set_lag_ms(uint64_t lag) { cfg_.lag_ms = lag; }
    uint64_t lag_ms() const { return cfg_.lag_ms; }

    // Asynchronous visit intake (never modifies authoritative occurrence vectors).
    // Returns true if a new center was born or an existing center accepted the posting.
    bool observe_visit(const RendezvousPosting& posting, const float z_fp32[V4_DIM]);

    // Bounded approximate lookup returning postings referencing retained windows/acts.
    std::vector<RendezvousPosting> query_shortlist(const float query_z[V4_DIM],
                                                   uint64_t now_ms,
                                                   uint32_t max_k = 32u,
                                                   uint64_t* out_watermark = nullptr) const;

    // Delete all derived index state (must NEVER affect authoritative SlabStore history).
    void clear();

    size_t center_count() const { return centers_.size(); }
    size_t pending_count() const { return pending_.size(); }
    uint64_t max_public_release_seq() const { return max_wm_; }
    const RendezvousConfig& config() const { return cfg_; }
    const std::vector<RendezvousCenter>& centers() const { return centers_; }

private:
    struct PendingUncovered {
        RendezvousPosting posting;
        float             coord[V4_DIM]{};
    };

    RendezvousConfig               cfg_;
    uint32_t                       next_center_id_ = 1u;
    uint64_t                       max_wm_ = 0;
    std::vector<RendezvousCenter>  centers_;
    std::vector<PendingUncovered>  pending_;
};

}  // namespace v4
