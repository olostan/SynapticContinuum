#include "sample_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace v4 {

namespace {

inline uint64_t compute_recipe_hash(const StoredSample& s) {
    uint64_t h = hash_logical_id(s.recipe.anchor_act_id.id);
    h = fnv1a64(&s.target_release_seq, sizeof(s.target_release_seq), h);
    h = fnv1a64(&s.recipe.independent_group_key, sizeof(s.recipe.independent_group_key), h);
    return h;
}

inline bool vec_finite_nonzero(const float* v, uint32_t n) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        if (!v4_isfinite(v[i])) return false;
        n2 += v[i] * v[i];
    }
    return v4_isfinite(n2) && n2 > (V4_NORM_EPS * V4_NORM_EPS);
}

}  // namespace

SampleStore::SampleStore(const SampleStoreConfig& cfg) : cfg_(cfg) {}

bool SampleStore::check_finite(const StoredSample& s) const {
    if (!vec_finite_nonzero(s.anchor_z, V4_DIM)) return false;
    if (!vec_finite_nonzero(s.target_y, V4_DIM)) return false;
    if (s.has_f1) {
        for (uint32_t i = 0; i < V4_F1_BASE_DIM; ++i) {
            if (!v4_isfinite(s.base_f1[i])) return false;
        }
    }
    if (s.has_h) {
        const uint32_t hd = (s.h_dim <= V4_H_MAX_DIM) ? s.h_dim : V4_H_MAX_DIM;
        for (uint32_t i = 0; i < hd; ++i) {
            if (!v4_isfinite(s.h_vec[i])) return false;
        }
    }
    return true;
}

void SampleStore::evict_until_within_budget() {
    while (!samples_.empty() &&
           (total_bytes_ > cfg_.max_total_bytes || samples_.size() > cfg_.max_samples)) {
        const StoredSample& front = samples_.front();
        total_bytes_ -= (total_bytes_ >= front.entry_bytes) ? front.entry_bytes : total_bytes_;
        const uint64_t dsz = sizeof(StoredSample);
        descriptor_bytes_ -= (descriptor_bytes_ >= dsz) ? dsz : descriptor_bytes_;
        dep_bytes_ -= (dep_bytes_ >= front.dep_bytes) ? front.dep_bytes : dep_bytes_;
        seen_hashes_.erase(front.recipe_hash);
        auto git = group_credit_.find(front.recipe.independent_group_key);
        if (git != group_credit_.end()) {
            git->second -= front.recipe.effective_credit;
            if (git->second <= 1e-6f) group_credit_.erase(git);
        }
        samples_.erase(samples_.begin());
        ++evictions_;
    }
}

bool SampleStore::add_sample(const StoredSample& sample) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!check_finite(sample)) return false;
    const uint64_t h = sample.recipe_hash ? sample.recipe_hash : compute_recipe_hash(sample);
    if (seen_hashes_.count(h) > 0) {
        ++dedup_rejected_;
        return false;
    }

    // Independent-group credit normalization: sum(effective_credit) <= 1.0
    const uint32_t gkey = sample.recipe.independent_group_key;
    float& used = group_credit_[gkey];
    const float req = v4_clamp(sample.recipe.effective_credit, 0.0f, 1.0f);
    const float rem = v4_maxf(0.0f, 1.0f - used);
    if (rem <= 1e-6f || req <= 1e-6f) {
        ++credit_capped_;
        return false;
    }
    const float grant = v4_minf(req, rem);
    used += grant;

    StoredSample copy = sample;
    copy.recipe_hash = h;
    copy.recipe.effective_credit = grant;
    copy.dep_bytes = static_cast<uint64_t>(sample.recipe.pinned_bytes);
    copy.entry_bytes = static_cast<uint64_t>(sizeof(StoredSample)) + copy.dep_bytes;

    // Conservative transitive watermark includes target_release_seq only for
    // training provenance (never used to validate a past prospective prediction!).
    if (copy.target_release_seq > copy.recipe.max_public_release_seq) {
        copy.recipe.max_public_release_seq = copy.target_release_seq;
    }

    samples_.push_back(copy);
    seen_hashes_.insert(h);
    descriptor_bytes_ += sizeof(StoredSample);
    dep_bytes_        += copy.dep_bytes;
    total_bytes_      += copy.entry_bytes;
    ++accepted_count_;

    evict_until_within_budget();
    return true;
}

bool SampleStore::rematerialize_as_of(size_t sample_idx,
                                      SlabStore& slabs,
                                      float out_anchor_z[V4_DIM],
                                      float out_slot_vecs[V4_F1_SLOTS][V4_DIM],
                                      ResolveStatus& out_status) const {
    StoredSample s;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (sample_idx >= samples_.size()) {
            out_status = ResolveStatus::UNAVAILABLE;
            return false;
        }
        s = samples_[sample_idx];
    }
    std::vector<uint32_t> unique_slabs;
    auto push_slab = [&](const PhysHint& h) {
        if (!h.has_hint()) return;
        if (std::find(unique_slabs.begin(), unique_slabs.end(), h.slab_id) == unique_slabs.end()) {
            unique_slabs.push_back(h.slab_id);
        }
    };

    // Gather unique slab hints for C5 batch-epoch lease
    PhysHint anchor_hint;
    if (!slabs.lookup_hint(s.recipe.anchor_act_id, anchor_hint)) {
        out_status = ResolveStatus::EXPIRED_NOT_RETAINED;
        return false;
    }
    push_slab(anchor_hint);
    for (uint32_t i = 0; i < V4_F1_SLOTS; ++i) {
        const auto& sl = s.recipe.slots[i];
        if (!sl.present) continue;
        if (sl.is_summary != 0u || (sl.hint.flags & PHYS_HINT_COLD_SUMM) != 0u) continue;
        push_slab(sl.hint);
    }

    std::vector<SlabReadLease> leases;
    if (!unique_slabs.empty() &&
        !slabs.acquire_batch_leases(unique_slabs.data(),
                                    static_cast<uint32_t>(unique_slabs.size()),
                                    leases)) {
        out_status = ResolveStatus::UNAVAILABLE;
        return false;
    }

    bool ok = true;
    ResolveStatus final_status = ResolveStatus::EXACT;

    ResolveStatus ast = slabs.resolve_occurrence(s.recipe.anchor_act_id, anchor_hint, out_anchor_z, nullptr);
    if (ast != ResolveStatus::EXACT) {
        ok = false;
        final_status = (ast == ResolveStatus::EXPIRED_NOT_RETAINED) ? ast : ResolveStatus::EXPIRED_NOT_RETAINED;
    }

    if (ok) {
        for (uint32_t i = 0; i < V4_F1_SLOTS; ++i) {
            std::memset(out_slot_vecs[i], 0, sizeof(float) * V4_DIM);
            if (!s.recipe.slots[i].present) continue;
            if (s.recipe.slots[i].is_summary ||
                (s.recipe.slots[i].hint.flags & PHYS_HINT_COLD_SUMM) != 0u ||
                s.recipe.slots[i].discovery_route == DiscoveryRoute::COLD_SUMMARY) {
                SummaryEndpointRecord rec;
                ResolveStatus sst = slabs.resolve_summary_endpoint(
                    s.recipe.slots[i].act_id, s.recipe.slots[i].window_id, s.recipe.geom_key, rec);
                if (sst == ResolveStatus::SUMMARY) {
                    std::memcpy(out_slot_vecs[i], rec.z_fp32, sizeof(float) * V4_DIM);
                    if (final_status == ResolveStatus::EXACT) final_status = ResolveStatus::SUMMARY;
                    continue;
                }
                ok = false;
                final_status = (sst == ResolveStatus::INCOMPATIBLE)
                                   ? ResolveStatus::INCOMPATIBLE
                                   : ResolveStatus::EXPIRED_NOT_RETAINED;
                break;
            }
            ResolveStatus st = slabs.resolve_occurrence(
                s.recipe.slots[i].act_id, s.recipe.slots[i].hint, out_slot_vecs[i], nullptr);
            if (st != ResolveStatus::EXACT) {
                ok = false;
                final_status = (st == ResolveStatus::EXPIRED_NOT_RETAINED)
                                   ? ResolveStatus::EXPIRED_NOT_RETAINED
                                   : ResolveStatus::UNAVAILABLE;
                break;
            }
        }
    }

    if (!leases.empty()) slabs.release_batch_leases(leases);
    out_status = final_status;
    return ok;
}

std::vector<StoredSample> SampleStore::samples() const {
    std::lock_guard<std::mutex> lk(mu_);
    return samples_;
}

size_t SampleStore::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return samples_.size();
}

uint64_t SampleStore::accepted_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return accepted_count_;
}

SampleStoreStats SampleStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    SampleStoreStats st;
    st.count            = samples_.size();
    st.accepted_count   = accepted_count_;
    st.total_bytes      = total_bytes_;
    st.descriptor_bytes = descriptor_bytes_;
    st.dependency_bytes = dep_bytes_;
    st.dedup_rejected   = dedup_rejected_;
    st.credit_capped_count = credit_capped_;
    st.evictions        = evictions_;
    for (const auto& s : samples_) {
        if (s.recipe.max_public_release_seq > st.max_public_rel_seq) {
            st.max_public_rel_seq = s.recipe.max_public_release_seq;
        }
    }
    return st;
}

float SampleStore::group_credit_used(uint32_t independent_group_key) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = group_credit_.find(independent_group_key);
    return it == group_credit_.end() ? 0.0f : it->second;
}

void SampleStore::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    samples_.clear();
    seen_hashes_.clear();
    group_credit_.clear();
    total_bytes_ = 0;
    descriptor_bytes_ = 0;
    dep_bytes_ = 0;
}

void SampleStore::serialize_state(std::vector<uint8_t>& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto ser = [&](const auto& v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        out.insert(out.end(), p, p + sizeof(v));
    };
    const uint32_t magic = 0x53533456u;  // "V4SS"
    const uint32_t ver   = 1u;
    ser(magic);
    ser(ver);
    ser(total_bytes_);
    ser(descriptor_bytes_);
    ser(dep_bytes_);
    ser(dedup_rejected_);
    ser(credit_capped_);
    ser(evictions_);
    const uint32_t n = static_cast<uint32_t>(samples_.size());
    ser(n);
    for (const auto& s : samples_) ser(s);
    // Backward-compatible versioned tail carrying monotonic accepted_count_.
    const uint32_t tail_magic = 0x41433456u;  // "V4AC"
    const uint32_t tail_ver   = 1u;
    ser(tail_magic);
    ser(tail_ver);
    ser(accepted_count_);
}

bool SampleStore::deserialize_state(const uint8_t* data, size_t len) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t off = 0;
    auto des = [&](auto& v) -> bool {
        if (off + sizeof(v) > len) return false;
        std::memcpy(&v, data + off, sizeof(v));
        off += sizeof(v);
        return true;
    };
    uint32_t magic = 0, ver = 0;
    if (!des(magic) || !des(ver) || magic != 0x53533456u || ver != 1u) return false;
    uint32_t n = 0;
    if (!des(total_bytes_) || !des(descriptor_bytes_) || !des(dep_bytes_) ||
        !des(dedup_rejected_) || !des(credit_capped_) || !des(evictions_) ||
        !des(n) || n > cfg_.max_samples) return false;
    samples_.resize(n);
    seen_hashes_.clear();
    group_credit_.clear();
    for (uint32_t i = 0; i < n; ++i) {
        if (!des(samples_[i])) return false;
        seen_hashes_.insert(samples_[i].recipe_hash);
        group_credit_[samples_[i].recipe.independent_group_key] +=
            samples_[i].recipe.effective_credit;
    }
    accepted_count_ = static_cast<uint64_t>(samples_.size());
    if (off + sizeof(uint32_t) * 2u + sizeof(uint64_t) <= len) {
        uint32_t tail_magic = 0, tail_ver = 0;
        std::memcpy(&tail_magic, data + off, sizeof(uint32_t));
        if (tail_magic == 0x41433456u) {
            off += sizeof(uint32_t);
            std::memcpy(&tail_ver, data + off, sizeof(uint32_t));
            off += sizeof(uint32_t);
            if (tail_ver == 1u) {
                uint64_t ac = 0;
                if (des(ac)) accepted_count_ = ac;
            }
        }
    }
    return true;
}

}  // namespace v4
