// SynapticContinuum V4 — Derived RendezvousIndex implementation (Wave B2).

#include "rendezvous_index.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cstring>

namespace v4 {

uint32_t RendezvousIndex::compute_bucket(const float z[V4_DIM]) {
    uint32_t b = 0;
    if (z[0] >= 0.0f) b |= 1u;
    if (z[1] >= 0.0f) b |= 2u;
    if (z[2] >= 0.0f) b |= 4u;
    if (z[3] >= 0.0f) b |= 8u;
    return b & 0xFu;
}

std::vector<RendezvousPosting> RendezvousSnapshot::query_shortlist(const float query_z[V4_DIM],
                                                                   uint64_t now_ms,
                                                                   uint32_t max_k,
                                                                   uint64_t* out_watermark) const {
    std::vector<RendezvousPosting> out;
    if (out_watermark) *out_watermark = 0;
    if (!enabled || !query_z || centers.empty()) return out;

    const uint64_t cutoff_ms = (now_ms > lag_ms) ? (now_ms - lag_ms) : 0ULL;
    const uint32_t qb = RendezvousIndex::compute_bucket(query_z);

    // Search home bucket + 1-bit Hamming neighbor buckets (5/16 buckets, no full scan!)
    std::vector<size_t> cand_idx;
    auto collect_b = [&](uint32_t bid) {
        const auto& v = buckets[bid & 0xFu];
        cand_idx.insert(cand_idx.end(), v.begin(), v.end());
    };
    collect_b(qb);
    for (uint32_t bit = 0; bit < 4u; ++bit) collect_b(qb ^ (1u << bit));
    if (cand_idx.empty()) {
        // Fallback when very few centers exist
        for (size_t i = 0; i < centers.size(); ++i) cand_idx.push_back(i);
    }

    struct ScoredCenter { size_t idx; float sim; };
    std::vector<ScoredCenter> ranked;
    ranked.reserve(cand_idx.size());
    for (size_t idx : cand_idx) {
        ranked.push_back(ScoredCenter{idx, v4_vec_dot(centers[idx].coord, query_z, V4_DIM)});
    }
    std::sort(ranked.begin(), ranked.end(), [](const ScoredCenter& a, const ScoredCenter& b) {
        return a.sim > b.sim;
    });

    uint64_t wm = 0;
    for (const auto& sc : ranked) {
        const RendezvousCenter& c = centers[sc.idx];
        for (const auto& p : c.postings) {
            if (lag_ms > 0 && p.time_ms > cutoff_ms) continue;
            if (p.public_release_seq > max_public_release_seq) continue;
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

RendezvousIndex::RendezvousIndex(const RendezvousConfig& cfg) : cfg_(cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    publish_snapshot_locked();
}

void RendezvousIndex::set_enabled(bool en) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.enabled = en;
    publish_snapshot_locked();
}

void RendezvousIndex::set_lag_ms(uint64_t lag) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.lag_ms = lag;
    publish_snapshot_locked();
}

void RendezvousIndex::publish_snapshot_locked() {
    auto s = std::make_shared<RendezvousSnapshot>();
    s->generation = ++gen_;
    s->max_public_release_seq = max_wm_;
    s->lag_ms = cfg_.lag_ms;
    s->enabled = cfg_.enabled;
    s->centers = centers_;
    for (size_t i = 0; i < centers_.size(); ++i) {
        s->buckets[centers_[i].bucket_id & 0xFu].push_back(i);
    }
    std::lock_guard<std::mutex> slk(snap_mu_);
    snap_ = std::move(s);
    dirty_visits_since_pub_ = 0;
    last_published_centers_ = centers_.size();
    last_publish_tp_ = std::chrono::steady_clock::now();
}

std::shared_ptr<const RendezvousSnapshot> RendezvousIndex::snapshot() const {
    std::lock_guard<std::mutex> slk(snap_mu_);
    return snap_;
}

bool RendezvousIndex::try_enqueue_visit(const RendezvousPosting& posting, const float z_fp32[V4_DIM]) {
    if (!cfg_.enabled || !z_fp32) return false;
    std::lock_guard<std::mutex> qlk(q_mu_);
    if (visit_queue_.size() >= cfg_.visit_queue_cap) {
        visits_dropped_.fetch_add(1ULL);
        return false;
    }
    QueuedVisit qv;
    qv.posting = posting;
    std::memcpy(qv.coord, z_fp32, sizeof(qv.coord));
    visit_queue_.push_back(qv);
    visits_enqueued_.fetch_add(1ULL);
    return true;
}

size_t RendezvousIndex::process_visit_batch(size_t max_n) {
    if (paused_.load()) return 0;
    std::vector<QueuedVisit> batch;
    {
        std::lock_guard<std::mutex> qlk(q_mu_);
        size_t take = std::min(max_n, visit_queue_.size());
        batch.reserve(take);
        for (size_t i = 0; i < take; ++i) {
            batch.push_back(visit_queue_.front());
            visit_queue_.pop_front();
        }
    }
    if (batch.empty()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& qv : batch) {
        observe_visit_locked(qv.posting, qv.coord);
    }
    dirty_visits_since_pub_ += batch.size();
    const auto now_tp = std::chrono::steady_clock::now();
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now_tp - last_publish_tp_).count();
    // Eventual-consistency coalesced snapshot publication: avoid deep-copying
    // all centers/postings on every tiny batch while keeping new center births prompt.
    if (dirty_visits_since_pub_ >= 128u ||
        centers_.size() != last_published_centers_ ||
        elapsed_ms >= 20) {
        publish_snapshot_locked();
    }
    return batch.size();
}

bool RendezvousIndex::observe_visit(const RendezvousPosting& posting, const float z_fp32[V4_DIM]) {
    std::lock_guard<std::mutex> lk(mu_);
    bool res = observe_visit_locked(posting, z_fp32);
    publish_snapshot_locked();
    return res;
}

bool RendezvousIndex::observe_visit_locked(const RendezvousPosting& posting, const float z_fp32[V4_DIM]) {
    if (!cfg_.enabled || !z_fp32) return false;
    float unit_z[V4_DIM];
    if (!v4_normalize_safe(z_fp32, unit_z, V4_DIM)) return false;

    if (posting.public_release_seq > max_wm_) max_wm_ = posting.public_release_seq;

    // Many-to-many match: post to up to max_centers_per_post centers within radius.
    struct Hit { size_t idx; float sim; };
    std::vector<Hit> hits;
    for (size_t i = 0; i < centers_.size(); ++i) {
        float sim = v4_vec_dot(centers_[i].coord, unit_z, V4_DIM);
        if ((1.0f - sim) <= cfg_.birth_cos_dist) {
            hits.push_back(Hit{i, sim});
        }
    }
    if (!hits.empty()) {
        std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.sim > b.sim; });
        const size_t n_post = std::min<size_t>(hits.size(), cfg_.max_centers_per_post);
        for (size_t k = 0; k < n_post; ++k) {
            RendezvousCenter& c = centers_[hits[k].idx];
            if (k == 0) {
                const float a = v4_clamp(cfg_.ema_alpha, 0.0f, 0.5f);
                float updated[V4_DIM];
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    updated[d] = (1.0f - a) * c.coord[d] + a * unit_z[d];
                }
                float norm_u[V4_DIM];
                if (v4_normalize_safe(updated, norm_u, V4_DIM)) {
                    std::memcpy(c.coord, norm_u, sizeof(c.coord));
                    c.bucket_id = compute_bucket(c.coord);
                    c.version += 1u;
                }
            }
            c.visit_count += 1ULL;
            if (posting.public_release_seq > c.max_public_release_seq) {
                c.max_public_release_seq = posting.public_release_seq;
            }
            if (c.postings.size() >= cfg_.max_postings_each) {
                c.postings.erase(c.postings.begin());
            }
            c.postings.push_back(posting);
        }
        return true;
    }

    // Uncovered neighborhood: buffer candidate & check coherent cluster birth.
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

    const float coh_sim_min = 1.0f - cfg_.birth_cos_dist;
    std::vector<size_t> members;
    members.push_back(pending_.size() - 1u);
    for (size_t i = 0; i + 1u < pending_.size(); ++i) {
        if (pending_[i].posting.window_id.valid() &&
            pending_[i].posting.window_id == p.posting.window_id) continue;
        if (pending_[i].posting.act_id.valid() &&
            pending_[i].posting.act_id == p.posting.act_id) continue;
        if (v4_vec_dot(pending_[i].coord, p.coord, V4_DIM) >= coh_sim_min) {
            members.push_back(i);
        }
    }
    if (members.size() < cfg_.birth_min_support) return false;

    float mean[V4_DIM] = {};
    for (size_t idx : members) {
        for (uint32_t d = 0; d < V4_DIM; ++d) mean[d] += pending_[idx].coord[d];
    }
    RendezvousCenter nc;
    if (!v4_normalize_safe(mean, nc.coord, V4_DIM)) return false;
    nc.center_id = next_center_id_++;
    nc.version = 1u;
    nc.bucket_id = compute_bucket(nc.coord);
    nc.visit_count = static_cast<uint64_t>(members.size());
    for (size_t idx : members) {
        nc.postings.push_back(pending_[idx].posting);
        if (pending_[idx].posting.public_release_seq > nc.max_public_release_seq) {
            nc.max_public_release_seq = pending_[idx].posting.public_release_seq;
        }
    }
    centers_.push_back(std::move(nc));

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
    auto s = snapshot();
    if (!s) {
        if (out_watermark) *out_watermark = 0;
        return {};
    }
    return s->query_shortlist(query_z, now_ms, max_k, out_watermark);
}

void RendezvousIndex::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    centers_.clear();
    pending_.clear();
    max_wm_ = 0;
    publish_snapshot_locked();
}

size_t RendezvousIndex::center_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return centers_.size();
}

size_t RendezvousIndex::pending_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pending_.size();
}

uint64_t RendezvousIndex::max_public_release_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_wm_;
}

}  // namespace v4
