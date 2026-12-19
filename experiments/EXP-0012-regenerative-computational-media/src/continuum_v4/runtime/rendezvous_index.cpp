// SynapticContinuum V4 — Derived RendezvousIndex implementation.

#include "rendezvous_index.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cstring>

namespace v4 {

RendezvousIndex::RendezvousIndex(const RendezvousConfig& cfg) : cfg_(cfg) {}

bool RendezvousIndex::observe_visit(const RendezvousPosting& posting, const float z_fp32[V4_DIM]) {
    if (!cfg_.enabled || !z_fp32) return false;
    float unit_z[V4_DIM];
    if (!v4_normalize_safe(z_fp32, unit_z, V4_DIM)) return false;

    if (posting.public_release_seq > max_wm_) max_wm_ = posting.public_release_seq;

    // Find nearest existing center by cosine similarity.
    int best_idx = -1;
    float best_sim = -2.0f;
    for (size_t i = 0; i < centers_.size(); ++i) {
        float sim = v4_vec_dot(centers_[i].coord, unit_z, V4_DIM);
        if (sim > best_sim) {
            best_sim = sim;
            best_idx = static_cast<int>(i);
        }
    }

    const float best_dist = (best_idx >= 0) ? (1.0f - best_sim) : 2.0f;
    if (best_idx >= 0 && best_dist <= cfg_.birth_cos_dist) {
        RendezvousCenter& c = centers_[static_cast<size_t>(best_idx)];
        // Bounded normalized EMA center update (alpha = 0.05)
        const float a = v4_clamp(cfg_.ema_alpha, 0.0f, 0.5f);
        float updated[V4_DIM];
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            updated[d] = (1.0f - a) * c.coord[d] + a * unit_z[d];
        }
        float norm_u[V4_DIM];
        if (v4_normalize_safe(updated, norm_u, V4_DIM)) {
            std::memcpy(c.coord, norm_u, sizeof(c.coord));
            c.version += 1u;
        }
        c.visit_count += 1ULL;
        if (posting.public_release_seq > c.max_public_release_seq) {
            c.max_public_release_seq = posting.public_release_seq;
        }
        // Nonexclusive bounded postings
        if (c.postings.size() >= cfg_.max_postings_each) {
            c.postings.erase(c.postings.begin());
        }
        c.postings.push_back(posting);
        return true;
    }

    // Uncovered neighborhood: buffer candidate and check for birth_min_support mutually coherent windows.
    PendingUncovered p;
    p.posting = posting;
    std::memcpy(p.coord, unit_z, sizeof(p.coord));
    if (pending_.size() >= cfg_.max_pending_uncov) {
        pending_.erase(pending_.begin());
    }
    pending_.push_back(p);

    if (centers_.size() >= cfg_.max_centers || pending_.size() < cfg_.birth_min_support) {
        return false;
    }

    // Find mutually coherent cluster around the newest uncovered sample.
    const float coh_sim_min = 1.0f - cfg_.birth_cos_dist;
    std::vector<size_t> members;
    members.push_back(pending_.size() - 1u);
    for (size_t i = 0; i + 1u < pending_.size(); ++i) {
        // Require distinct window or act identity
        if (pending_[i].posting.window_id.valid() &&
            pending_[i].posting.window_id == p.posting.window_id) {
            continue;
        }
        if (pending_[i].posting.act_id.valid() &&
            pending_[i].posting.act_id == p.posting.act_id) {
            continue;
        }
        if (v4_vec_dot(pending_[i].coord, p.coord, V4_DIM) >= coh_sim_min) {
            members.push_back(i);
        }
    }

    if (members.size() < cfg_.birth_min_support) {
        return false;
    }

    // Birth new center from normalized mean of coherent members.
    float mean[V4_DIM] = {};
    for (size_t idx : members) {
        for (uint32_t d = 0; d < V4_DIM; ++d) mean[d] += pending_[idx].coord[d];
    }
    RendezvousCenter nc;
    if (!v4_normalize_safe(mean, nc.coord, V4_DIM)) {
        return false;
    }
    nc.center_id = next_center_id_++;
    nc.version = 1u;
    nc.visit_count = static_cast<uint64_t>(members.size());
    for (size_t idx : members) {
        nc.postings.push_back(pending_[idx].posting);
        if (pending_[idx].posting.public_release_seq > nc.max_public_release_seq) {
            nc.max_public_release_seq = pending_[idx].posting.public_release_seq;
        }
    }
    centers_.push_back(std::move(nc));

    // Remove consumed pending entries (descending order).
    std::sort(members.begin(), members.end(), std::greater<size_t>());
    for (size_t idx : members) {
        pending_.erase(pending_.begin() + static_cast<ptrdiff_t>(idx));
    }
    return true;
}

std::vector<RendezvousPosting> RendezvousIndex::query_shortlist(const float query_z[V4_DIM],
                                                                uint64_t now_ms,
                                                                uint32_t max_k,
                                                                uint64_t* out_watermark) const {
    std::vector<RendezvousPosting> out;
    if (out_watermark) *out_watermark = 0;
    if (!cfg_.enabled || !query_z || centers_.empty()) return out;

    const uint64_t cutoff_ms = (now_ms > cfg_.lag_ms) ? (now_ms - cfg_.lag_ms) : 0ULL;

    struct ScoredCenter {
        size_t idx;
        float  sim;
    };
    std::vector<ScoredCenter> ranked;
    ranked.reserve(centers_.size());
    for (size_t i = 0; i < centers_.size(); ++i) {
        ranked.push_back(ScoredCenter{i, v4_vec_dot(centers_[i].coord, query_z, V4_DIM)});
    }
    std::sort(ranked.begin(), ranked.end(), [](const ScoredCenter& a, const ScoredCenter& b) {
        return a.sim > b.sim;
    });

    uint64_t wm = 0;
    for (const auto& sc : ranked) {
        const RendezvousCenter& c = centers_[sc.idx];
        for (const auto& p : c.postings) {
            if (cfg_.lag_ms > 0 && p.time_ms > cutoff_ms) continue;
            out.push_back(p);
            if (p.public_release_seq > wm) wm = p.public_release_seq;
            if (out.size() >= max_k) {
                if (out_watermark) *out_watermark = wm;
                return out;
            }
        }
    }
    if (out_watermark) *out_watermark = wm;
    return out;
}

void RendezvousIndex::clear() {
    centers_.clear();
    pending_.clear();
    max_wm_ = 0;
}

}  // namespace v4
