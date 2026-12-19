// SynapticContinuum V4 — Immutable SoA SlabStore implementation.

#include "slab_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace v4 {

namespace {

constexpr size_t kExpiredRingCap = 8192u;

bool vec_finite_f32(const float v[V4_DIM]) {
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (!v4_isfinite(v[i])) return false;
    }
    return true;
}

bool vec_finite_f16(const uint16_t v[V4_DIM]) {
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (!v4_isfinite(v4_f16_to_f32(v[i]))) return false;
    }
    return true;
}

}  // namespace

SlabStore::SlabStore(const SlabStoreConfig& cfg)
    : cfg_(cfg), id_alloc_(cfg.initial_ns_epoch, 1ULL) {
    slabs_.resize(cfg_.n_slabs);
    for (uint32_t i = 0; i < cfg_.n_slabs; ++i) {
        SlabRecord& s = slabs_[i];
        s.slab_id = i;
        s.gen = 1ULL;
        s.lifecycle = SlabLifecycle::RECLAIMED;
        s.valid_len = 0;
        s.active_leases = 0;
        s.act_ids.assign(cfg_.rows_per_slab, ActId::zero());
        s.meta.resize(cfg_.rows_per_slab);
        s.z_fp16.assign(static_cast<size_t>(cfg_.rows_per_slab) * V4_DIM, 0u);
    }
}

uint32_t SlabStore::allocate_writing_slab(uint64_t now_ms) {
    std::lock_guard<std::shared_mutex> lk(mu_);
    for (auto& s : slabs_) {
        if (s.lifecycle == SlabLifecycle::RECLAIMED && s.active_leases == 0) {
            s.gen += 1ULL;
            if (s.gen == 0) s.gen = 1ULL;
            s.lifecycle = SlabLifecycle::WRITING;
            s.valid_len = 0;
            s.max_public_release_seq = 0;
            s.created_ms = now_ms;
            s.retired_ms = 0;
            std::fill(s.act_ids.begin(), s.act_ids.end(), ActId::zero());
            return s.slab_id;
        }
    }
    return V4_NO_SLOT;
}

bool SlabStore::publish_slab(uint32_t slab_id, uint64_t /*now_ms*/) {
    std::lock_guard<std::shared_mutex> lk(mu_);
    if (slab_id >= cfg_.n_slabs) return false;
    SlabRecord& s = slabs_[slab_id];
    if (s.lifecycle != SlabLifecycle::WRITING) return false;
    s.lifecycle = SlabLifecycle::PUBLISHED;
    return true;
}

bool SlabStore::request_retire(uint32_t slab_id, uint64_t now_ms) {
    std::lock_guard<std::shared_mutex> lk(mu_);
    if (slab_id >= cfg_.n_slabs) return false;
    SlabRecord& s = slabs_[slab_id];
    if (s.lifecycle != SlabLifecycle::PUBLISHED) return false;
    s.lifecycle = SlabLifecycle::RETIRING;
    s.retired_ms = now_ms;
    return true;
}

bool SlabStore::try_reclaim(uint32_t slab_id) {
    std::lock_guard<std::shared_mutex> lk(mu_);
    if (slab_id >= cfg_.n_slabs) return false;
    SlabRecord& s = slabs_[slab_id];
    if (s.lifecycle != SlabLifecycle::RETIRING) return false;
    // C5 slow-reader safety: CANNOT reclaim while any active lease holds this slab!
    if (s.active_leases > 0) {
        reclaim_deferred_ += 1ULL;
        return false;
    }
    for (uint32_t r = 0; r < s.valid_len; ++r) {
        const ActId aid = s.act_ids[r];
        if (!aid.valid()) continue;
        auto it = act_index_.find(aid.id);
        if (it != act_index_.end() && it->second.slab_id == slab_id &&
            it->second.expected_gen == s.gen) {
            act_index_.erase(it);
            if (expired_ids_.size() >= kExpiredRingCap) expired_ids_.pop_front();
            expired_ids_.push_back(aid.id);
        }
    }
    s.valid_len = 0;
    s.lifecycle = SlabLifecycle::RECLAIMED;
    return true;
}

uint32_t SlabStore::reclaim_retired_eligible() {
    uint32_t count = 0;
    for (uint32_t i = 0; i < cfg_.n_slabs; ++i) {
        if (try_reclaim(i)) ++count;
    }
    return count;
}

bool SlabStore::append_occurrence(uint32_t slab_id,
                                  const OccurrenceMeta& meta,
                                  const float z_fp32[V4_DIM],
                                  PhysHint& out_hint,
                                  std::string* err) {
    if (!z_fp32 || !vec_finite_f32(z_fp32)) {
        if (err) *err = "slab_store: non-finite z_fp32 rejected";
        return false;
    }
    uint16_t packed[V4_DIM];
    for (uint32_t d = 0; d < V4_DIM; ++d) packed[d] = v4_f32_to_f16(z_fp32[d]);
    return append_occurrence_fp16(slab_id, meta, packed, out_hint, err);
}

bool SlabStore::append_occurrence_fp16(uint32_t slab_id,
                                       const OccurrenceMeta& meta,
                                       const uint16_t z_fp16[V4_DIM],
                                       PhysHint& out_hint,
                                       std::string* err) {
    if (!z_fp16 || !vec_finite_f16(z_fp16)) {
        if (err) *err = "slab_store: non-finite z_fp16 rejected";
        return false;
    }
    if (!meta.act_id.valid()) {
        if (err) *err = "slab_store: invalid zero ActId";
        return false;
    }
    std::lock_guard<std::shared_mutex> lk(mu_);
    if (slab_id >= cfg_.n_slabs) {
        if (err) *err = "slab_store: slab_id out of range";
        return false;
    }
    SlabRecord& s = slabs_[slab_id];
    if (s.lifecycle != SlabLifecycle::WRITING && s.lifecycle != SlabLifecycle::PUBLISHED) {
        if (err) *err = "slab_store: slab not writable";
        return false;
    }
    if (s.valid_len >= cfg_.rows_per_slab) {
        if (err) *err = "slab_store: slab full";
        return false;
    }
    const uint32_t row = s.valid_len;
    s.act_ids[row] = meta.act_id;
    s.meta[row] = meta;
    std::memcpy(s.z_fp16.data() + static_cast<size_t>(row) * V4_DIM,
                z_fp16,
                V4_DIM * sizeof(uint16_t));
    s.valid_len += 1u;
    if (meta.max_public_release_seq > s.max_public_release_seq) {
        s.max_public_release_seq = meta.max_public_release_seq;
    }

    out_hint.slab_id = slab_id;
    out_hint.row_idx = row;
    out_hint.expected_gen = s.gen;
    out_hint.flags = PHYS_HINT_VALID | PHYS_HINT_READONLY;
    out_hint.reserved = 0;

    act_index_[meta.act_id.id] = out_hint;
    if (meta.extra_parent_count > 0) {
        ExtraParentEntry ep;
        ep.count = std::min<uint8_t>(meta.extra_parent_count, V4_EXTRA_PARENTS_MAX);
        for (uint8_t i = 0; i < ep.count; ++i) ep.parents[i] = meta.extra_parents[i];
        extra_parents_[meta.act_id.id] = ep;
    }
    total_occurrences_ += 1ULL;
    return true;
}

bool SlabStore::set_extra_parents(ActId act_id, const ActId* parents, uint8_t count) {
    if (!act_id.valid()) return false;
    std::lock_guard<std::shared_mutex> lk(mu_);
    ExtraParentEntry ep;
    ep.count = std::min<uint8_t>(count, V4_EXTRA_PARENTS_MAX);
    for (uint8_t i = 0; i < ep.count; ++i) {
        ep.parents[i] = parents ? parents[i] : ActId::zero();
    }
    extra_parents_[act_id.id] = ep;
    return true;
}

bool SlabStore::get_extra_parents(ActId act_id, ExtraParentEntry& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = extra_parents_.find(act_id.id);
    if (it == extra_parents_.end()) return false;
    out = it->second;
    return true;
}

bool SlabStore::acquire_batch_leases(const uint32_t* slab_ids,
                                     uint32_t count,
                                     std::vector<SlabReadLease>& out_leases) {
    out_leases.clear();
    if (count == 0 || !slab_ids) return true;

    // Deduplicate unique slab IDs before acquiring coarse epoch leases (C5)
    std::vector<uint32_t> unique_ids(slab_ids, slab_ids + count);
    std::sort(unique_ids.begin(), unique_ids.end());
    unique_ids.erase(std::unique(unique_ids.begin(), unique_ids.end()), unique_ids.end());

    std::lock_guard<std::shared_mutex> lk(mu_);
    bool all_ok = true;
    for (uint32_t sid : unique_ids) {
        if (sid >= cfg_.n_slabs) {
            lease_refusals_ += 1ULL;
            all_ok = false;
            continue;
        }
        SlabRecord& s = slabs_[sid];
        // New leases are REFUSED for RETIRING or RECLAIMED slabs!
        if (s.lifecycle != SlabLifecycle::PUBLISHED) {
            lease_refusals_ += 1ULL;
            all_ok = false;
            continue;
        }
        s.active_leases += 1u;
        SlabReadLease lease;
        lease.slab_id = sid;
        lease.epoch_gen = s.gen;
        lease.lease_id = next_lease_id_++;
        lease.ref_count = s.active_leases;
        lease.flags = 1u;
        out_leases.push_back(lease);
    }
    return all_ok;
}

void SlabStore::release_batch_leases(const std::vector<SlabReadLease>& leases) {
    std::lock_guard<std::shared_mutex> lk(mu_);
    for (const auto& l : leases) {
        if (l.flags == 0 || l.slab_id >= cfg_.n_slabs) continue;
        SlabRecord& s = slabs_[l.slab_id];
        if (s.active_leases > 0) {
            s.active_leases -= 1u;
        }
    }
}

ResolveStatus SlabStore::resolve_occurrence(ActId expected_id,
                                            const PhysHint& hint,
                                            float out_z_fp32[V4_DIM],
                                            OccurrenceMeta* out_meta) const {
    if (!expected_id.valid()) return ResolveStatus::UNAVAILABLE;
    std::shared_lock<std::shared_mutex> lk(mu_);

    if (hint.has_hint()) {
        if (hint.slab_id >= cfg_.n_slabs) return ResolveStatus::UNAVAILABLE;
        const SlabRecord& s = slabs_[hint.slab_id];
        if (s.lifecycle == SlabLifecycle::RECLAIMED) return ResolveStatus::EXPIRED_NOT_RETAINED;
        if (s.gen != hint.expected_gen) return ResolveStatus::UNAVAILABLE;
        if (hint.row_idx >= s.valid_len) return ResolveStatus::NOT_YET_PUBLISHED;
        if (s.act_ids[hint.row_idx] != expected_id) return ResolveStatus::UNAVAILABLE;
        if (out_z_fp32) {
            const uint16_t* src = s.z_fp16.data() + static_cast<size_t>(hint.row_idx) * V4_DIM;
            for (uint32_t d = 0; d < V4_DIM; ++d) out_z_fp32[d] = v4_f16_to_f32(src[d]);
        }
        if (out_meta) *out_meta = s.meta[hint.row_idx];
        return ResolveStatus::EXACT;
    }

    auto it = act_index_.find(expected_id.id);
    if (it != act_index_.end()) {
        const PhysHint& h = it->second;
        if (h.slab_id < cfg_.n_slabs) {
            const SlabRecord& s = slabs_[h.slab_id];
            if (s.gen == h.expected_gen && h.row_idx < s.valid_len &&
                s.act_ids[h.row_idx] == expected_id) {
                if (out_z_fp32) {
                    const uint16_t* src = s.z_fp16.data() + static_cast<size_t>(h.row_idx) * V4_DIM;
                    for (uint32_t d = 0; d < V4_DIM; ++d) out_z_fp32[d] = v4_f16_to_f32(src[d]);
                }
                if (out_meta) *out_meta = s.meta[h.row_idx];
                return ResolveStatus::EXACT;
            }
        }
    }

    for (const auto& eid : expired_ids_) {
        if (eid == expected_id.id) return ResolveStatus::EXPIRED_NOT_RETAINED;
    }
    return ResolveStatus::UNAVAILABLE;
}

bool SlabStore::lookup_hint(ActId act_id, PhysHint& out_hint) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = act_index_.find(act_id.id);
    if (it == act_index_.end()) return false;
    out_hint = it->second;
    return true;
}

bool SlabStore::get_slab_header(uint32_t slab_id, SlabHeader& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (slab_id >= cfg_.n_slabs) return false;
    const SlabRecord& s = slabs_[slab_id];
    out.slab_id = s.slab_id;
    out.gen = s.gen;
    out.lifecycle = s.lifecycle;
    out.valid_len = s.valid_len;
    out.active_leases = s.active_leases;
    out.max_public_release_seq = s.max_public_release_seq;
    out.created_ms = s.created_ms;
    out.retired_ms = s.retired_ms;
    return true;
}

bool SlabStore::reserve_output_span(uint32_t slab_id, uint32_t count, uint32_t& out_offset) {
    std::lock_guard<std::shared_mutex> lk(mu_);
    if (slab_id >= cfg_.n_slabs) return false;
    SlabRecord& s = slabs_[slab_id];
    if (s.lifecycle != SlabLifecycle::WRITING && s.lifecycle != SlabLifecycle::PUBLISHED) return false;
    if (s.valid_len + count > cfg_.rows_per_slab) return false;
    out_offset = s.valid_len;
    s.valid_len += count;
    return true;
}

bool SlabStore::commit_reserved_rows(uint32_t slab_id,
                                     uint32_t row_offset,
                                     uint32_t count,
                                     const OccurrenceMeta* metas,
                                     const uint16_t* z_fp16) {
    if (count == 0) return true;
    if (!metas || !z_fp16) return false;
    std::lock_guard<std::shared_mutex> lk(mu_);
    if (slab_id >= cfg_.n_slabs) return false;
    SlabRecord& s = slabs_[slab_id];
    if (row_offset > cfg_.rows_per_slab || count > cfg_.rows_per_slab - row_offset) return false;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t r = row_offset + i;
        s.act_ids[r] = metas[i].act_id;
        s.meta[r] = metas[i];
        std::memcpy(s.z_fp16.data() + static_cast<size_t>(r) * V4_DIM,
                    z_fp16 + static_cast<size_t>(i) * V4_DIM,
                    V4_DIM * sizeof(uint16_t));
        if (metas[i].max_public_release_seq > s.max_public_release_seq) {
            s.max_public_release_seq = metas[i].max_public_release_seq;
        }
        if (metas[i].act_id.valid()) {
            act_index_[metas[i].act_id.id] = PhysHint{slab_id, r, s.gen, PHYS_HINT_VALID | PHYS_HINT_READONLY, 0};
            total_occurrences_ += 1ULL;
        }
    }
    return true;
}

const SlabRecord* SlabStore::get_slab(uint32_t slab_id) const {
    if (slab_id >= cfg_.n_slabs) return nullptr;
    return &slabs_[slab_id];
}

bool SlabStore::store_warm_window(const WarmWindowEntry& entry, const GeometryProfile* geom) {
    if (entry.z_start_fp16.size() != V4_DIM || entry.z_end_fp16.size() != V4_DIM) {
        return false;
    }
    std::lock_guard<std::shared_mutex> lk(mu_);
    WarmWindowEntry w = entry;
    w.byte_size = static_cast<uint32_t>(
        sizeof(WarmWindowEntry) +
        (w.z_start_fp16.size() + w.z_end_fp16.size()) * sizeof(uint16_t) +
        w.interior_f32.size() * sizeof(float));
    warm_entries_.push_back(w);
    warm_bytes_ += w.byte_size;
    enforce_warm_budget_locked(geom);
    return true;
}

bool SlabStore::convert_warm_to_cold_locked(const WarmWindowEntry& w, const GeometryProfile* geom) {
    ColdWindowSummary cs{};
    std::memset(cs.z_start_fp16, 0, sizeof(cs.z_start_fp16));
    std::memset(cs.z_end_fp16, 0, sizeof(cs.z_end_fp16));
    std::memset(cs.proj32_interior, 0, sizeof(cs.proj32_interior));
    cs.window_id = w.window_id;
    cs.start_act_id = w.start_act_id;
    cs.end_act_id = w.end_act_id;
    cs.geom_key = w.geom_key;
    cs.role = w.role;
    cs.endpoints_exact = 1u;  // C4: exact 256D FP16 endpoints preserved
    cs.start_time_ms = w.start_time_ms;
    cs.end_time_ms = w.end_time_ms;
    cs.max_public_release_seq = w.max_public_release_seq;
    cs.proj32_version = geom ? geom->proj32_version : 0u;

    std::memcpy(cs.z_start_fp16, w.z_start_fp16.data(), V4_DIM * sizeof(uint16_t));
    std::memcpy(cs.z_end_fp16, w.z_end_fp16.data(), V4_DIM * sizeof(uint16_t));

    // Interior reduced to versioned proj32 samples (max V4_INTERIOR_SAMPLES = 4)
    if (geom && !w.interior_f32.empty()) {
        size_t n_int = w.interior_f32.size() / V4_DIM;
        uint8_t k = static_cast<uint8_t>(std::min<size_t>(n_int, V4_INTERIOR_SAMPLES));
        cs.interior_count = k;
        for (uint8_t i = 0; i < k; ++i) {
            geom->project_to_proj32(w.interior_f32.data() + static_cast<size_t>(i) * V4_DIM,
                                    cs.proj32_interior[i]);
        }
    }

    size_t idx = cold_summaries_.size();
    cold_summaries_.push_back(cs);
    cold_classes_.push_back(w.rclass);
    cold_index_[cs.window_id.id] = idx;
    cold_bytes_ += sizeof(ColdWindowSummary);
    enforce_cold_budget_locked();
    return true;
}

size_t SlabStore::pick_warm_victim_locked() const {
    if (warm_entries_.empty()) return SIZE_MAX;
    if (cfg_.retention_policy == RetentionPolicy::R0_RING) {
        return 0;  // FIFO ring eviction
    }
    // R1 stratified: protect PROTECTED and reserve ~10% optional slots for RARE_CONTRADICTORY
    size_t rare_cnt = 0;
    size_t opt_cnt = 0;
    for (const auto& w : warm_entries_) {
        if (w.rclass == RetentionClass::PROTECTED) continue;
        ++opt_cnt;
        if (w.rclass == RetentionClass::RARE_CONTRADICTORY) ++rare_cnt;
    }
    if (opt_cnt == 0) return SIZE_MAX;  // ALL entries PROTECTED — never overwrite index 0!
    const size_t rare_floor = static_cast<size_t>(
        std::ceil(static_cast<float>(opt_cnt) * cfg_.r1_rare_share));
    const bool protect_rare = (rare_cnt <= rare_floor);

    for (size_t i = 0; i < warm_entries_.size(); ++i) {
        if (warm_entries_[i].rclass == RetentionClass::PROTECTED) continue;
        if (protect_rare && warm_entries_[i].rclass == RetentionClass::RARE_CONTRADICTORY) continue;
        return i;
    }
    for (size_t i = 0; i < warm_entries_.size(); ++i) {
        if (warm_entries_[i].rclass != RetentionClass::PROTECTED) return i;
    }
    return SIZE_MAX;
}

size_t SlabStore::pick_cold_victim_locked() const {
    if (cold_summaries_.empty()) return SIZE_MAX;
    if (cfg_.retention_policy == RetentionPolicy::R0_RING) return 0;
    size_t rare_cnt = 0;
    size_t opt_cnt = 0;
    for (RetentionClass rc : cold_classes_) {
        if (rc == RetentionClass::PROTECTED) continue;
        ++opt_cnt;
        if (rc == RetentionClass::RARE_CONTRADICTORY) ++rare_cnt;
    }
    if (opt_cnt == 0) return SIZE_MAX;  // ALL entries PROTECTED — never overwrite index 0!
    const size_t rare_floor = static_cast<size_t>(
        std::ceil(static_cast<float>(opt_cnt) * cfg_.r1_rare_share));
    const bool protect_rare = (rare_cnt <= rare_floor);
    for (size_t i = 0; i < cold_classes_.size(); ++i) {
        if (cold_classes_[i] == RetentionClass::PROTECTED) continue;
        if (protect_rare && cold_classes_[i] == RetentionClass::RARE_CONTRADICTORY) continue;
        return i;
    }
    for (size_t i = 0; i < cold_classes_.size(); ++i) {
        if (cold_classes_[i] != RetentionClass::PROTECTED) return i;
    }
    return SIZE_MAX;
}

void SlabStore::enforce_warm_budget_locked(const GeometryProfile* geom) {
    while (warm_bytes_ > cfg_.max_warm_bytes && !warm_entries_.empty()) {
        size_t vidx = pick_warm_victim_locked();
        if (vidx == SIZE_MAX) {
            protected_declined_ += 1ULL;
            break;
        }
        WarmWindowEntry victim = std::move(warm_entries_[vidx]);
        warm_bytes_ -= std::min<uint64_t>(warm_bytes_, victim.byte_size);
        warm_entries_.erase(warm_entries_.begin() + static_cast<ptrdiff_t>(vidx));
        warm_evictions_ += 1ULL;
        convert_warm_to_cold_locked(victim, geom);
    }
}

void SlabStore::enforce_cold_budget_locked() {
    while (cold_bytes_ > cfg_.max_cold_bytes && !cold_summaries_.empty()) {
        size_t vidx = pick_cold_victim_locked();
        if (vidx == SIZE_MAX) {
            protected_declined_ += 1ULL;
            break;
        }
        LogicalId vid = cold_summaries_[vidx].window_id.id;
        cold_index_.erase(vid);
        cold_summaries_.erase(cold_summaries_.begin() + static_cast<ptrdiff_t>(vidx));
        cold_classes_.erase(cold_classes_.begin() + static_cast<ptrdiff_t>(vidx));
        cold_bytes_ -= std::min<uint64_t>(cold_bytes_, sizeof(ColdWindowSummary));
        cold_evictions_ += 1ULL;
        for (size_t i = vidx; i < cold_summaries_.size(); ++i) {
            cold_index_[cold_summaries_[i].window_id.id] = i;
        }
    }
}

bool SlabStore::get_cold_summary(WindowId id, ColdWindowSummary& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = cold_index_.find(id.id);
    if (it == cold_index_.end()) return false;
    out = cold_summaries_[it->second];
    return true;
}

void SlabStore::query_cold_catalog(const float query_z[V4_DIM],
                                   uint64_t /*now_ms*/,
                                   uint32_t max_k,
                                   std::vector<ColdWindowSummary>& out) const {
    out.clear();
    if (!query_z || max_k == 0) return;
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (cold_summaries_.empty()) return;
    struct Scored { size_t idx; float sim; };
    std::vector<Scored> ranked;
    ranked.reserve(cold_summaries_.size());
    for (size_t i = 0; i < cold_summaries_.size(); ++i) {
        const ColdWindowSummary& cs = cold_summaries_[i];
        if (!cs.endpoints_exact) continue;
        float dot = 0.0f;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            dot += query_z[d] * v4_f16_to_f32(cs.z_end_fp16[d]);
        }
        ranked.push_back(Scored{i, dot});
    }
    const size_t k = std::min<size_t>(max_k, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(k), ranked.end(),
                      [](const Scored& a, const Scored& b) { return a.sim > b.sim; });
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) out.push_back(cold_summaries_[ranked[i].idx]);
}

void SlabStore::serialize_state(std::vector<uint8_t>& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto put = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    const uint32_t magic = 0x56345332u;  // "V4S2"
    put(&magic, sizeof(magic));
    const uint32_t nc = static_cast<uint32_t>(cold_summaries_.size());
    put(&nc, sizeof(nc));
    for (size_t i = 0; i < cold_summaries_.size(); ++i) {
        put(&cold_summaries_[i], sizeof(ColdWindowSummary));
        uint8_t rc = static_cast<uint8_t>(cold_classes_[i]);
        put(&rc, sizeof(rc));
    }
    // Warm entries
    const uint32_t nw = static_cast<uint32_t>(warm_entries_.size());
    put(&nw, sizeof(nw));
    for (const auto& w : warm_entries_) {
        put(&w.window_id, sizeof(w.window_id));
        put(&w.start_act_id, sizeof(w.start_act_id));
        put(&w.end_act_id, sizeof(w.end_act_id));
        put(&w.geom_key, sizeof(w.geom_key));
        uint8_t role_u = static_cast<uint8_t>(w.role);
        uint8_t rcls_u = static_cast<uint8_t>(w.rclass);
        put(&role_u, sizeof(role_u));
        put(&rcls_u, sizeof(rcls_u));
        put(&w.start_time_ms, sizeof(w.start_time_ms));
        put(&w.end_time_ms, sizeof(w.end_time_ms));
        put(&w.max_public_release_seq, sizeof(w.max_public_release_seq));
        const uint32_t sz_s = static_cast<uint32_t>(w.z_start_fp16.size());
        const uint32_t sz_e = static_cast<uint32_t>(w.z_end_fp16.size());
        put(&sz_s, sizeof(sz_s));
        if (sz_s > 0) put(w.z_start_fp16.data(), sz_s * sizeof(uint16_t));
        put(&sz_e, sizeof(sz_e));
        if (sz_e > 0) put(w.z_end_fp16.data(), sz_e * sizeof(uint16_t));
    }
    // Non-RECLAIMED hot slabs with valid_len > 0 (capped to most recent <= 16 slabs, AUD-V4-031b)
    std::vector<const SlabRecord*> keep_slabs;
    for (const auto& s : slabs_) {
        if (s.lifecycle != SlabLifecycle::RECLAIMED && s.valid_len > 0) keep_slabs.push_back(&s);
    }
    if (keep_slabs.size() > 16u) {
        std::sort(keep_slabs.begin(), keep_slabs.end(),
                  [](const SlabRecord* a, const SlabRecord* b) {
                      if (a->max_public_release_seq != b->max_public_release_seq) {
                          return a->max_public_release_seq > b->max_public_release_seq;
                      }
                      return a->created_ms > b->created_ms;
                  });
        keep_slabs.resize(16u);
    }
    const uint32_t nh = static_cast<uint32_t>(keep_slabs.size());
    put(&nh, sizeof(nh));
    for (const SlabRecord* sp : keep_slabs) {
        const auto& s = *sp;
        put(&s.slab_id, sizeof(s.slab_id));
        put(&s.gen, sizeof(s.gen));
        uint8_t lc = static_cast<uint8_t>(s.lifecycle);
        put(&lc, sizeof(lc));
        put(&s.valid_len, sizeof(s.valid_len));
        put(&s.max_public_release_seq, sizeof(s.max_public_release_seq));
        put(&s.created_ms, sizeof(s.created_ms));
        put(s.act_ids.data(), static_cast<size_t>(s.valid_len) * sizeof(ActId));
        put(s.meta.data(), static_cast<size_t>(s.valid_len) * sizeof(OccurrenceMeta));
        put(s.z_fp16.data(), static_cast<size_t>(s.valid_len) * V4_DIM * sizeof(uint16_t));
    }
}

bool SlabStore::deserialize_state(const uint8_t* data, size_t len) {
    if (!data || len < 8) return false;
    size_t off = 0;
    auto get = [&](void* dst, size_t n) -> bool {
        if (off + n > len) return false;
        std::memcpy(dst, data + off, n);
        off += n;
        return true;
    };
    uint32_t magic = 0, nc = 0;
    if (!get(&magic, sizeof(magic)) || (magic != 0x56345353u && magic != 0x56345332u)) return false;
    if (!get(&nc, sizeof(nc)) || nc > 16384u) return false;
    std::vector<ColdWindowSummary> ctmp(nc);
    std::vector<RetentionClass> rtmp(nc);
    for (uint32_t i = 0; i < nc; ++i) {
        uint8_t rc = 0;
        if (!get(&ctmp[i], sizeof(ColdWindowSummary)) || !get(&rc, sizeof(rc))) return false;
        rtmp[i] = static_cast<RetentionClass>(rc);
    }

    std::vector<WarmWindowEntry> wtmp;
    struct HotSnap {
        uint32_t slab_id = 0, valid_len = 0;
        uint64_t gen = 0;
        uint8_t lifecycle = 0;
        uint64_t max_rel = 0, created_ms = 0;
        std::vector<ActId> act_ids;
        std::vector<OccurrenceMeta> meta;
        std::vector<uint16_t> z_fp16;
    };
    std::vector<HotSnap> htmp;

    if (magic == 0x56345332u) {
        uint32_t nw = 0;
        if (!get(&nw, sizeof(nw)) || nw > 65536u) return false;
        wtmp.resize(nw);
        for (uint32_t i = 0; i < nw; ++i) {
            auto& w = wtmp[i];
            uint8_t role_u = 0, rcls_u = 0;
            uint32_t sz_s = 0, sz_e = 0;
            if (!get(&w.window_id, sizeof(w.window_id)) ||
                !get(&w.start_act_id, sizeof(w.start_act_id)) ||
                !get(&w.end_act_id, sizeof(w.end_act_id)) ||
                !get(&w.geom_key, sizeof(w.geom_key)) ||
                !get(&role_u, sizeof(role_u)) ||
                !get(&rcls_u, sizeof(rcls_u)) ||
                !get(&w.start_time_ms, sizeof(w.start_time_ms)) ||
                !get(&w.end_time_ms, sizeof(w.end_time_ms)) ||
                !get(&w.max_public_release_seq, sizeof(w.max_public_release_seq)) ||
                !get(&sz_s, sizeof(sz_s)) || sz_s > V4_DIM * 4u) return false;
            w.role = static_cast<OccRole>(role_u);
            w.rclass = static_cast<RetentionClass>(rcls_u);
            w.z_start_fp16.resize(sz_s);
            if (sz_s > 0 && !get(w.z_start_fp16.data(), sz_s * sizeof(uint16_t))) return false;
            if (!get(&sz_e, sizeof(sz_e)) || sz_e > V4_DIM * 4u) return false;
            w.z_end_fp16.resize(sz_e);
            if (sz_e > 0 && !get(w.z_end_fp16.data(), sz_e * sizeof(uint16_t))) return false;
        }
        uint32_t nh = 0;
        if (!get(&nh, sizeof(nh)) || nh > cfg_.n_slabs) return false;
        htmp.resize(nh);
        for (uint32_t i = 0; i < nh; ++i) {
            auto& h = htmp[i];
            if (!get(&h.slab_id, sizeof(h.slab_id)) ||
                !get(&h.gen, sizeof(h.gen)) ||
                !get(&h.lifecycle, sizeof(h.lifecycle)) ||
                !get(&h.valid_len, sizeof(h.valid_len)) ||
                !get(&h.max_rel, sizeof(h.max_rel)) ||
                !get(&h.created_ms, sizeof(h.created_ms)) ||
                h.slab_id >= cfg_.n_slabs || h.valid_len > cfg_.rows_per_slab) return false;
            h.act_ids.resize(h.valid_len);
            h.meta.resize(h.valid_len);
            h.z_fp16.resize(static_cast<size_t>(h.valid_len) * V4_DIM);
            if (h.valid_len > 0) {
                if (!get(h.act_ids.data(), static_cast<size_t>(h.valid_len) * sizeof(ActId)) ||
                    !get(h.meta.data(), static_cast<size_t>(h.valid_len) * sizeof(OccurrenceMeta)) ||
                    !get(h.z_fp16.data(), static_cast<size_t>(h.valid_len) * V4_DIM * sizeof(uint16_t))) return false;
            }
        }
    }

    std::lock_guard<std::shared_mutex> lk(mu_);
    cold_summaries_ = std::move(ctmp);
    cold_classes_ = std::move(rtmp);
    cold_index_.clear();
    for (size_t i = 0; i < cold_summaries_.size(); ++i) {
        cold_index_[cold_summaries_[i].window_id.id] = i;
    }
    cold_bytes_ = static_cast<uint64_t>(cold_summaries_.size()) * sizeof(ColdWindowSummary);

    if (magic == 0x56345332u) {
        warm_entries_ = std::move(wtmp);
        warm_bytes_ = 0;
        for (const auto& w : warm_entries_) {
            warm_bytes_ += sizeof(WarmWindowEntry) +
                           (w.z_start_fp16.size() + w.z_end_fp16.size()) * sizeof(uint16_t);
        }
        act_index_.clear();
        extra_parents_.clear();
        total_occurrences_ = 0;
        for (auto& s : slabs_) {
            s.valid_len = 0;
            s.active_leases = 0;
            s.lifecycle = SlabLifecycle::RECLAIMED;
        }
        for (const auto& h : htmp) {
            SlabRecord& s = slabs_[h.slab_id];
            s.gen = h.gen;
            s.lifecycle = static_cast<SlabLifecycle>(h.lifecycle);
            s.valid_len = h.valid_len;
            s.active_leases = 0;
            s.max_public_release_seq = h.max_rel;
            s.created_ms = h.created_ms;
            std::copy(h.act_ids.begin(), h.act_ids.end(), s.act_ids.begin());
            std::copy(h.meta.begin(), h.meta.end(), s.meta.begin());
            std::copy(h.z_fp16.begin(), h.z_fp16.end(), s.z_fp16.begin());
            for (uint32_t r = 0; r < s.valid_len; ++r) {
                const auto& m = s.meta[r];
                if (m.act_id.valid()) {
                    act_index_[m.act_id.id] = PhysHint{s.slab_id, r, s.gen, PHYS_HINT_VALID | PHYS_HINT_READONLY, 0};
                    total_occurrences_ += 1ULL;
                }
                if (m.extra_parent_count > 0) {
                    ExtraParentEntry ep;
                    ep.count = std::min<uint8_t>(m.extra_parent_count, V4_EXTRA_PARENTS_MAX);
                    for (uint8_t k = 0; k < ep.count; ++k) ep.parents[k] = m.extra_parents[k];
                    extra_parents_[m.act_id.id] = ep;
                }
            }
        }
    }
    return true;
}

size_t SlabStore::warm_count() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return warm_entries_.size();
}

size_t SlabStore::cold_count() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return cold_summaries_.size();
}

SlabStoreStats SlabStore::stats() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    SlabStoreStats st;
    for (const auto& s : slabs_) {
        switch (s.lifecycle) {
            case SlabLifecycle::WRITING:   ++st.writing_slabs; break;
            case SlabLifecycle::PUBLISHED: ++st.published_slabs; break;
            case SlabLifecycle::RETIRING:  ++st.retiring_slabs; break;
            case SlabLifecycle::RECLAIMED: ++st.reclaimed_slabs; break;
        }
        st.active_leases += s.active_leases;
        st.hot_bytes += static_cast<uint64_t>(s.valid_len) * (V4_DIM * sizeof(uint16_t) + sizeof(ActId));
    }
    for (const auto& w : warm_entries_) {
        if (w.rclass == RetentionClass::RARE_CONTRADICTORY) ++st.rare_retained_count;
    }
    for (RetentionClass rc : cold_classes_) {
        if (rc == RetentionClass::RARE_CONTRADICTORY) ++st.rare_retained_count;
    }
    st.total_occurrences = total_occurrences_;
    st.warm_bytes = warm_bytes_;
    st.cold_bytes = cold_bytes_;
    st.warm_evictions = warm_evictions_;
    st.cold_evictions = cold_evictions_;
    st.lease_refusals = lease_refusals_;
    st.reclaim_deferred = reclaim_deferred_;
    st.protected_admission_declined = protected_declined_;
    return st;
}

void SlabStore::make_host_ptrs(std::vector<uint64_t>& gens,
                               std::vector<uint32_t>& valid_lens,
                               std::vector<ActId>& act_ids,
                               std::vector<uint16_t>& z_fp16) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    const size_t total_rows = static_cast<size_t>(cfg_.n_slabs) * cfg_.rows_per_slab;
    gens.resize(cfg_.n_slabs);
    valid_lens.resize(cfg_.n_slabs);
    act_ids.resize(total_rows);
    z_fp16.resize(total_rows * V4_DIM);
    for (uint32_t i = 0; i < cfg_.n_slabs; ++i) {
        gens[i] = slabs_[i].gen;
        valid_lens[i] = slabs_[i].valid_len;
        const size_t base = static_cast<size_t>(i) * cfg_.rows_per_slab;
        std::memcpy(act_ids.data() + base, slabs_[i].act_ids.data(),
                    cfg_.rows_per_slab * sizeof(ActId));
        std::memcpy(z_fp16.data() + base * V4_DIM, slabs_[i].z_fp16.data(),
                    static_cast<size_t>(cfg_.rows_per_slab) * V4_DIM * sizeof(uint16_t));
    }
}

}  // namespace v4
