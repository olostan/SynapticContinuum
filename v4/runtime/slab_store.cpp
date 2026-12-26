// SynapticContinuum V4 — Immutable SoA SlabStore implementation.

#include "slab_store.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <unordered_set>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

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
    : cfg_(cfg),
      id_alloc_(cfg.initial_ns_epoch, 1ULL),
      staging_rows_cap_(cfg.staging_rows_cap > 0 ? cfg.staging_rows_cap
                                                 : std::max<uint32_t>(cfg.rows_per_slab, 1024u)) {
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
    for (uint32_t k = 0; k < kNumSummaryStagingSlabs; ++k) {
        SummaryStagingSlab& st = staging_slabs_[k];
        st.slab_id = cfg_.n_slabs + k;
        st.gen = 1ULL;
        st.valid_len = 0;
        st.active_leases = 0;
        st.published = false;
        st.act_ids.assign(staging_rows_cap_, ActId::zero());
        st.z_fp16.assign(static_cast<size_t>(staging_rows_cap_) * V4_DIM, 0u);
        st.meta.resize(staging_rows_cap_);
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
        if (sid >= cfg_.n_slabs && sid < cfg_.n_slabs + kNumSummaryStagingSlabs) {
            std::lock_guard<std::shared_mutex> slk(staging_mu_);
            SummaryStagingSlab& st = staging_slabs_[sid - cfg_.n_slabs];
            if (!st.published || st.valid_len == 0) {
                lease_refusals_ += 1ULL;
                all_ok = false;
                continue;
            }
            st.active_leases += 1u;
            SlabReadLease lease;
            lease.slab_id = sid;
            lease.epoch_gen = st.gen;
            lease.lease_id = next_lease_id_++;
            lease.ref_count = st.active_leases;
            lease.flags = 1u;
            out_leases.push_back(lease);
            continue;
        }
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
        if (l.flags == 0) continue;
        if (l.slab_id >= cfg_.n_slabs && l.slab_id < cfg_.n_slabs + kNumSummaryStagingSlabs) {
            std::lock_guard<std::shared_mutex> slk(staging_mu_);
            SummaryStagingSlab& st = staging_slabs_[l.slab_id - cfg_.n_slabs];
            if (st.active_leases > 0) st.active_leases -= 1u;
            continue;
        }
        if (l.slab_id >= cfg_.n_slabs) continue;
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
    // Summary staging hints are NEVER exact historical occurrences!
    if ((hint.flags & PHYS_HINT_COLD_SUMM) != 0u) return ResolveStatus::UNAVAILABLE;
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

namespace {

inline void quantize_fp16_to_i8(const uint16_t* src_fp16, int8_t* dst_q8) {
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        float v = v4_clamp(v4_f16_to_f32(src_fp16[d]), -1.0f, 1.0f);
        int32_t q = static_cast<int32_t>(std::lrint(v * 127.0f));
        dst_q8[d] = static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q));
    }
}

inline void quantize_f32_to_i8(const float* src_f32, int8_t* dst_q8) {
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        float v = v4_clamp(src_f32[d], -1.0f, 1.0f);
        int32_t q = static_cast<int32_t>(std::lrint(v * 127.0f));
        dst_q8[d] = static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q));
    }
}

inline int32_t dot_i8_256(const int8_t* __restrict a, const int8_t* __restrict b) {
#if defined(__AVX2__)
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (uint32_t d = 0; d < V4_DIM; d += 32u) {
        __m128i a_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + d));
        __m128i b_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + d));
        __m128i a_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + d + 16u));
        __m128i b_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + d + 16u));
        __m256i a0 = _mm256_cvtepi8_epi16(a_lo);
        __m256i b0 = _mm256_cvtepi8_epi16(b_lo);
        __m256i a1 = _mm256_cvtepi8_epi16(a_hi);
        __m256i b1 = _mm256_cvtepi8_epi16(b_hi);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
    }
    __m256i sum256 = _mm256_add_epi32(acc0, acc1);
    __m128i lo = _mm256_castsi256_si128(sum256);
    __m128i hi = _mm256_extracti128_si256(sum256, 1);
    __m128i s128 = _mm_add_epi32(lo, hi);
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(s128);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (uint32_t d = 0; d < V4_DIM; d += 16u) {
        int8x16_t va = vld1q_s8(a + d);
        int8x16_t vb = vld1q_s8(b + d);
        int16x8_t p0 = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t p1 = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc0 = vpadalq_s16(acc0, p0);
        acc1 = vpadalq_s16(acc1, p1);
    }
    int32x4_t s = vaddq_s32(acc0, acc1);
    return vaddvq_s32(s);
#else
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint32_t d = 0; d < V4_DIM; d += 4u) {
        s0 += static_cast<int32_t>(a[d + 0u]) * static_cast<int32_t>(b[d + 0u]);
        s1 += static_cast<int32_t>(a[d + 1u]) * static_cast<int32_t>(b[d + 1u]);
        s2 += static_cast<int32_t>(a[d + 2u]) * static_cast<int32_t>(b[d + 2u]);
        s3 += static_cast<int32_t>(a[d + 3u]) * static_cast<int32_t>(b[d + 3u]);
    }
    return (s0 + s1) + (s2 + s3);
#endif
}

inline void dot_i8_256_x4(const int8_t* __restrict q0,
                          const int8_t* __restrict q1,
                          const int8_t* __restrict q2,
                          const int8_t* __restrict q3,
                          const int8_t* __restrict v,
                          int32_t& out0, int32_t& out1, int32_t& out2, int32_t& out3) {
#if defined(__AVX2__)
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    for (uint32_t d = 0; d < V4_DIM; d += 16u) {
        __m256i vv = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + d)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + d))), vv));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + d))), vv));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q2 + d))), vv));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q3 + d))), vv));
    }
    auto hsum = [](__m256i s256) -> int32_t {
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
        return _mm_cvtsi128_si32(s128);
    };
    out0 = hsum(a0); out1 = hsum(a1); out2 = hsum(a2); out3 = hsum(a3);
#else
    out0 = dot_i8_256(q0, v);
    out1 = dot_i8_256(q1, v);
    out2 = dot_i8_256(q2, v);
    out3 = dot_i8_256(q3, v);
#endif
}

struct TopKCands {
    struct Entry { size_t idx; int32_t score; };
    std::vector<Entry> buf;
    size_t cap = 32u;
    int32_t min_score = INT32_MIN;
    size_t min_pos = 0u;

    void init(size_t k) {
        cap = k;
        buf.clear();
        buf.reserve(k);
        min_score = INT32_MIN;
        min_pos = 0u;
    }

    inline void offer(size_t idx, int32_t score) {
        if (buf.size() < cap) {
            buf.push_back(Entry{idx, score});
            if (buf.size() == cap) recompute_min();
        } else if (score > min_score) {
            buf[min_pos] = Entry{idx, score};
            recompute_min();
        }
    }

    void recompute_min() {
        min_score = buf[0].score;
        min_pos = 0u;
        for (size_t i = 1u; i < buf.size(); ++i) {
            if (buf[i].score < min_score) {
                min_score = buf[i].score;
                min_pos = i;
            }
        }
    }
};

}  // namespace

void SlabStore::rebuild_warm_caches_locked() {
    const size_t n = warm_entries_.size();
    warm_seqs_.resize(n);
    warm_handles_.resize(n);
    warm_seq_to_idx_.clear();
    warm_seq_to_idx_.reserve(n + 16u);
    warm_all_list_.clear();
    warm_normal_list_.clear();
    warm_rare_list_.clear();
    warm_z_start_q8_.resize(n * V4_DIM);
    warm_z_end_q8_.resize(n * V4_DIM);
    warm_act_index_.clear();
    warm_act_index_.reserve(n * 3u + 16u);
    warm_opt_cnt_ = 0u;
    warm_rare_cnt_ = 0u;
    next_warm_seq_ = 1ULL;
    for (size_t i = 0; i < n; ++i) {
        const auto& w = warm_entries_[i];
        const uint64_t seq = next_warm_seq_++;
        warm_seqs_[i] = seq;
        warm_seq_to_idx_[seq] = i;
        RetListHandles h{};
        h.all_it = warm_all_list_.insert(warm_all_list_.end(), seq);
        if (w.rclass != RetentionClass::PROTECTED) {
            ++warm_opt_cnt_;
            if (w.rclass == RetentionClass::RARE_CONTRADICTORY) {
                ++warm_rare_cnt_;
                h.cls_it = warm_rare_list_.insert(warm_rare_list_.end(), seq);
                h.cls_kind = 2u;
            } else {
                h.cls_it = warm_normal_list_.insert(warm_normal_list_.end(), seq);
                h.cls_kind = 1u;
            }
        }
        warm_handles_[i] = h;
        if (w.z_start_fp16.size() == V4_DIM && w.z_end_fp16.size() == V4_DIM) {
            quantize_fp16_to_i8(w.z_start_fp16.data(), warm_z_start_q8_.data() + i * V4_DIM);
            quantize_fp16_to_i8(w.z_end_fp16.data(), warm_z_end_q8_.data() + i * V4_DIM);
        } else {
            std::memset(warm_z_start_q8_.data() + i * V4_DIM, 0, V4_DIM);
            std::memset(warm_z_end_q8_.data() + i * V4_DIM, 0, V4_DIM);
        }
        if (w.window_id.valid()) warm_act_index_[w.window_id.id] = i;
        if (w.start_act_id.valid()) warm_act_index_[w.start_act_id.id] = i;
        if (w.end_act_id.valid()) warm_act_index_[w.end_act_id.id] = i;
    }
}

void SlabStore::rebuild_cold_caches_locked() {
    const size_t n = cold_summaries_.size();
    cold_seqs_.resize(n);
    cold_handles_.resize(n);
    cold_seq_to_idx_.clear();
    cold_seq_to_idx_.reserve(n + 16u);
    cold_all_list_.clear();
    cold_normal_list_.clear();
    cold_rare_list_.clear();
    cold_exact_flags_.resize(n);
    cold_geom_keys_.resize(n);
    cold_z_start_q8_.resize(n * V4_DIM);
    cold_z_end_q8_.resize(n * V4_DIM);
    cold_index_.clear();
    cold_act_index_.clear();
    cold_index_.reserve(n + 16u);
    cold_act_index_.reserve(n * 2u + 16u);
    cold_opt_cnt_ = 0u;
    cold_rare_cnt_ = 0u;
    next_cold_seq_ = 1ULL;
    for (size_t i = 0; i < n; ++i) {
        const auto& cs = cold_summaries_[i];
        const uint64_t seq = next_cold_seq_++;
        cold_seqs_[i] = seq;
        cold_seq_to_idx_[seq] = i;
        RetListHandles h{};
        h.all_it = cold_all_list_.insert(cold_all_list_.end(), seq);
        cold_exact_flags_[i] = cs.endpoints_exact ? 1u : 0u;
        cold_geom_keys_[i] = cs.geom_key;
        if (i < cold_classes_.size() && cold_classes_[i] != RetentionClass::PROTECTED) {
            ++cold_opt_cnt_;
            if (cold_classes_[i] == RetentionClass::RARE_CONTRADICTORY) {
                ++cold_rare_cnt_;
                h.cls_it = cold_rare_list_.insert(cold_rare_list_.end(), seq);
                h.cls_kind = 2u;
            } else {
                h.cls_it = cold_normal_list_.insert(cold_normal_list_.end(), seq);
                h.cls_kind = 1u;
            }
        }
        cold_handles_[i] = h;
        if (cs.endpoints_exact) {
            quantize_fp16_to_i8(cs.z_start_fp16, cold_z_start_q8_.data() + i * V4_DIM);
            quantize_fp16_to_i8(cs.z_end_fp16, cold_z_end_q8_.data() + i * V4_DIM);
        } else {
            std::memset(cold_z_start_q8_.data() + i * V4_DIM, 0, V4_DIM);
            std::memset(cold_z_end_q8_.data() + i * V4_DIM, 0, V4_DIM);
        }
        cold_index_[cs.window_id.id] = i;
        if (cs.start_act_id.valid()) cold_act_index_[cs.start_act_id.id] = i;
        if (cs.end_act_id.valid()) cold_act_index_[cs.end_act_id.id] = i;
    }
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
    const size_t idx = warm_entries_.size();
    const uint64_t seq = next_warm_seq_++;
    warm_entries_.push_back(w);
    warm_seqs_.push_back(seq);
    warm_seq_to_idx_[seq] = idx;
    RetListHandles h{};
    h.all_it = warm_all_list_.insert(warm_all_list_.end(), seq);
    if (w.rclass != RetentionClass::PROTECTED) {
        ++warm_opt_cnt_;
        if (w.rclass == RetentionClass::RARE_CONTRADICTORY) {
            ++warm_rare_cnt_;
            h.cls_it = warm_rare_list_.insert(warm_rare_list_.end(), seq);
            h.cls_kind = 2u;
        } else {
            h.cls_it = warm_normal_list_.insert(warm_normal_list_.end(), seq);
            h.cls_kind = 1u;
        }
    }
    warm_handles_.push_back(h);
    warm_z_start_q8_.resize((idx + 1u) * V4_DIM);
    warm_z_end_q8_.resize((idx + 1u) * V4_DIM);
    quantize_fp16_to_i8(w.z_start_fp16.data(), warm_z_start_q8_.data() + idx * V4_DIM);
    quantize_fp16_to_i8(w.z_end_fp16.data(), warm_z_end_q8_.data() + idx * V4_DIM);
    if (w.window_id.valid()) warm_act_index_[w.window_id.id] = idx;
    if (w.start_act_id.valid()) warm_act_index_[w.start_act_id.id] = idx;
    if (w.end_act_id.valid()) warm_act_index_[w.end_act_id.id] = idx;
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
    const uint64_t seq = next_cold_seq_++;
    cold_summaries_.push_back(cs);
    cold_classes_.push_back(w.rclass);
    cold_seqs_.push_back(seq);
    cold_seq_to_idx_[seq] = idx;
    RetListHandles h{};
    h.all_it = cold_all_list_.insert(cold_all_list_.end(), seq);
    cold_exact_flags_.push_back(cs.endpoints_exact ? 1u : 0u);
    cold_geom_keys_.push_back(cs.geom_key);
    if (w.rclass != RetentionClass::PROTECTED) {
        ++cold_opt_cnt_;
        if (w.rclass == RetentionClass::RARE_CONTRADICTORY) {
            ++cold_rare_cnt_;
            h.cls_it = cold_rare_list_.insert(cold_rare_list_.end(), seq);
            h.cls_kind = 2u;
        } else {
            h.cls_it = cold_normal_list_.insert(cold_normal_list_.end(), seq);
            h.cls_kind = 1u;
        }
    }
    cold_handles_.push_back(h);
    cold_z_start_q8_.resize((idx + 1u) * V4_DIM);
    cold_z_end_q8_.resize((idx + 1u) * V4_DIM);
    quantize_fp16_to_i8(cs.z_start_fp16, cold_z_start_q8_.data() + idx * V4_DIM);
    quantize_fp16_to_i8(cs.z_end_fp16, cold_z_end_q8_.data() + idx * V4_DIM);
    cold_index_[cs.window_id.id] = idx;
    if (cs.start_act_id.valid()) cold_act_index_[cs.start_act_id.id] = idx;
    if (cs.end_act_id.valid()) cold_act_index_[cs.end_act_id.id] = idx;
    cold_bytes_ += sizeof(ColdWindowSummary);
    enforce_cold_budget_locked();
    return true;
}

void SlabStore::inject_cold_summary_for_test(const ColdWindowSummary& cs, RetentionClass rclass) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    const size_t idx = cold_summaries_.size();
    const uint64_t seq = next_cold_seq_++;
    cold_summaries_.push_back(cs);
    cold_classes_.push_back(rclass);
    cold_seqs_.push_back(seq);
    cold_seq_to_idx_[seq] = idx;
    RetListHandles h{};
    h.all_it = cold_all_list_.insert(cold_all_list_.end(), seq);
    cold_exact_flags_.push_back(cs.endpoints_exact ? 1u : 0u);
    cold_geom_keys_.push_back(cs.geom_key);
    if (rclass != RetentionClass::PROTECTED) {
        ++cold_opt_cnt_;
        if (rclass == RetentionClass::RARE_CONTRADICTORY) {
            ++cold_rare_cnt_;
            h.cls_it = cold_rare_list_.insert(cold_rare_list_.end(), seq);
            h.cls_kind = 2u;
        } else {
            h.cls_it = cold_normal_list_.insert(cold_normal_list_.end(), seq);
            h.cls_kind = 1u;
        }
    }
    cold_handles_.push_back(h);
    cold_z_start_q8_.resize((idx + 1u) * V4_DIM);
    cold_z_end_q8_.resize((idx + 1u) * V4_DIM);
    quantize_fp16_to_i8(cs.z_start_fp16, cold_z_start_q8_.data() + idx * V4_DIM);
    quantize_fp16_to_i8(cs.z_end_fp16, cold_z_end_q8_.data() + idx * V4_DIM);
    cold_index_[cs.window_id.id] = idx;
    if (cs.start_act_id.valid()) cold_act_index_[cs.start_act_id.id] = idx;
    if (cs.end_act_id.valid()) cold_act_index_[cs.end_act_id.id] = idx;
    cold_bytes_ += sizeof(ColdWindowSummary);
}

size_t SlabStore::pick_warm_victim_locked() {
    if (warm_entries_.empty()) return SIZE_MAX;
    if (cfg_.retention_policy == RetentionPolicy::R0_RING) {
        if (warm_all_list_.empty()) return SIZE_MAX;
        auto it = warm_seq_to_idx_.find(warm_all_list_.front());
        return (it != warm_seq_to_idx_.end()) ? it->second : SIZE_MAX;
    }
    if (warm_opt_cnt_ == 0u) return SIZE_MAX;
    const size_t rare_floor = static_cast<size_t>(
        std::ceil(static_cast<float>(warm_opt_cnt_) * cfg_.r1_rare_share));
    const bool protect_rare = (warm_rare_cnt_ <= rare_floor);

    const bool has_n = !warm_normal_list_.empty();
    const bool has_r = !warm_rare_list_.empty();
    if (protect_rare) {
        if (has_n) return warm_seq_to_idx_.at(warm_normal_list_.front());
        return has_r ? warm_seq_to_idx_.at(warm_rare_list_.front()) : SIZE_MAX;
    }
    if (has_n && has_r) {
        return (warm_normal_list_.front() <= warm_rare_list_.front())
            ? warm_seq_to_idx_.at(warm_normal_list_.front())
            : warm_seq_to_idx_.at(warm_rare_list_.front());
    }
    if (has_n) return warm_seq_to_idx_.at(warm_normal_list_.front());
    return has_r ? warm_seq_to_idx_.at(warm_rare_list_.front()) : SIZE_MAX;
}

size_t SlabStore::pick_cold_victim_locked() {
    if (cold_summaries_.empty()) return SIZE_MAX;
    if (cfg_.retention_policy == RetentionPolicy::R0_RING) {
        if (cold_all_list_.empty()) return SIZE_MAX;
        auto it = cold_seq_to_idx_.find(cold_all_list_.front());
        return (it != cold_seq_to_idx_.end()) ? it->second : SIZE_MAX;
    }
    if (cold_opt_cnt_ == 0u) return SIZE_MAX;
    const size_t rare_floor = static_cast<size_t>(
        std::ceil(static_cast<float>(cold_opt_cnt_) * cfg_.r1_rare_share));
    const bool protect_rare = (cold_rare_cnt_ <= rare_floor);

    const bool has_n = !cold_normal_list_.empty();
    const bool has_r = !cold_rare_list_.empty();
    if (protect_rare) {
        if (has_n) return cold_seq_to_idx_.at(cold_normal_list_.front());
        return has_r ? cold_seq_to_idx_.at(cold_rare_list_.front()) : SIZE_MAX;
    }
    if (has_n && has_r) {
        return (cold_normal_list_.front() <= cold_rare_list_.front())
            ? cold_seq_to_idx_.at(cold_normal_list_.front())
            : cold_seq_to_idx_.at(cold_rare_list_.front());
    }
    if (has_n) return cold_seq_to_idx_.at(cold_normal_list_.front());
    return has_r ? cold_seq_to_idx_.at(cold_rare_list_.front()) : SIZE_MAX;
}

void SlabStore::enforce_warm_budget_locked(const GeometryProfile* geom) {
    while (warm_bytes_ > cfg_.max_warm_bytes && !warm_entries_.empty()) {
        size_t vidx = pick_warm_victim_locked();
        if (vidx == SIZE_MAX) {
            protected_declined_ += 1ULL;
            break;
        }
        WarmWindowEntry victim = std::move(warm_entries_[vidx]);
        const uint64_t vseq = warm_seqs_[vidx];
        const RetListHandles vh = warm_handles_[vidx];
        warm_all_list_.erase(vh.all_it);
        if (vh.cls_kind == 1u) warm_normal_list_.erase(vh.cls_it);
        else if (vh.cls_kind == 2u) warm_rare_list_.erase(vh.cls_it);
        warm_seq_to_idx_.erase(vseq);
        if (victim.rclass != RetentionClass::PROTECTED) {
            if (warm_opt_cnt_ > 0u) --warm_opt_cnt_;
            if (victim.rclass == RetentionClass::RARE_CONTRADICTORY && warm_rare_cnt_ > 0u) --warm_rare_cnt_;
        }
        warm_bytes_ -= std::min<uint64_t>(warm_bytes_, victim.byte_size);
        auto erase_if_eq = [&](const LogicalId& id, size_t expected_idx) {
            if (!id.valid()) return;
            auto it = warm_act_index_.find(id);
            if (it != warm_act_index_.end() && it->second == expected_idx) warm_act_index_.erase(it);
        };
        erase_if_eq(victim.window_id.id, vidx);
        erase_if_eq(victim.start_act_id.id, vidx);
        erase_if_eq(victim.end_act_id.id, vidx);

        const size_t last = warm_entries_.size() - 1u;
        if (vidx != last) {
            warm_entries_[vidx] = std::move(warm_entries_[last]);
            warm_seqs_[vidx] = warm_seqs_[last];
            warm_handles_[vidx] = warm_handles_[last];
            warm_seq_to_idx_[warm_seqs_[vidx]] = vidx;
            std::memcpy(warm_z_start_q8_.data() + vidx * V4_DIM,
                        warm_z_start_q8_.data() + last * V4_DIM, V4_DIM);
            std::memcpy(warm_z_end_q8_.data() + vidx * V4_DIM,
                        warm_z_end_q8_.data() + last * V4_DIM, V4_DIM);
            const auto& moved = warm_entries_[vidx];
            if (moved.window_id.valid()) warm_act_index_[moved.window_id.id] = vidx;
            if (moved.start_act_id.valid()) warm_act_index_[moved.start_act_id.id] = vidx;
            if (moved.end_act_id.valid()) warm_act_index_[moved.end_act_id.id] = vidx;
        }
        warm_entries_.pop_back();
        warm_seqs_.pop_back();
        warm_handles_.pop_back();
        warm_z_start_q8_.resize(warm_entries_.size() * V4_DIM);
        warm_z_end_q8_.resize(warm_entries_.size() * V4_DIM);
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
        const ColdWindowSummary victim = cold_summaries_[vidx];
        const RetentionClass vrc = cold_classes_[vidx];
        const uint64_t vseq = cold_seqs_[vidx];
        const RetListHandles vh = cold_handles_[vidx];
        cold_all_list_.erase(vh.all_it);
        if (vh.cls_kind == 1u) cold_normal_list_.erase(vh.cls_it);
        else if (vh.cls_kind == 2u) cold_rare_list_.erase(vh.cls_it);
        cold_seq_to_idx_.erase(vseq);
        if (vrc != RetentionClass::PROTECTED) {
            if (cold_opt_cnt_ > 0u) --cold_opt_cnt_;
            if (vrc == RetentionClass::RARE_CONTRADICTORY && cold_rare_cnt_ > 0u) --cold_rare_cnt_;
        }
        cold_index_.erase(victim.window_id.id);
        auto erase_cold_act = [&](const LogicalId& id, size_t expected_idx) {
            if (!id.valid()) return;
            auto it = cold_act_index_.find(id);
            if (it != cold_act_index_.end() && it->second == expected_idx) cold_act_index_.erase(it);
        };
        erase_cold_act(victim.start_act_id.id, vidx);
        erase_cold_act(victim.end_act_id.id, vidx);

        const size_t last = cold_summaries_.size() - 1u;
        if (vidx != last) {
            cold_summaries_[vidx] = cold_summaries_[last];
            cold_classes_[vidx] = cold_classes_[last];
            cold_seqs_[vidx] = cold_seqs_[last];
            cold_handles_[vidx] = cold_handles_[last];
            cold_seq_to_idx_[cold_seqs_[vidx]] = vidx;
            cold_exact_flags_[vidx] = cold_exact_flags_[last];
            cold_geom_keys_[vidx] = cold_geom_keys_[last];
            std::memcpy(cold_z_start_q8_.data() + vidx * V4_DIM,
                        cold_z_start_q8_.data() + last * V4_DIM, V4_DIM);
            std::memcpy(cold_z_end_q8_.data() + vidx * V4_DIM,
                        cold_z_end_q8_.data() + last * V4_DIM, V4_DIM);
            const auto& moved = cold_summaries_[vidx];
            cold_index_[moved.window_id.id] = vidx;
            if (moved.start_act_id.valid()) cold_act_index_[moved.start_act_id.id] = vidx;
            if (moved.end_act_id.valid()) cold_act_index_[moved.end_act_id.id] = vidx;
        }
        cold_summaries_.pop_back();
        cold_classes_.pop_back();
        cold_seqs_.pop_back();
        cold_handles_.pop_back();
        cold_exact_flags_.pop_back();
        cold_geom_keys_.pop_back();
        cold_z_start_q8_.resize(cold_summaries_.size() * V4_DIM);
        cold_z_end_q8_.resize(cold_summaries_.size() * V4_DIM);
        cold_bytes_ -= std::min<uint64_t>(cold_bytes_, sizeof(ColdWindowSummary));
        cold_evictions_ += 1ULL;
    }
}

SlabStore::~SlabStore() {
    {
        std::lock_guard<std::mutex> dlk(async_disc_mu_);
        async_disc_stop_ = true;
    }
    async_disc_cv_.notify_all();
    if (deep_disc_thread_.joinable()) deep_disc_thread_.join();
}

void SlabStore::ensure_deep_disc_started() const {
    if (!async_disc_started_ && !async_disc_stop_) {
        async_disc_started_ = true;
        deep_disc_thread_ = std::thread([this]() { deep_disc_worker_loop(); });
    }
}

void SlabStore::deep_disc_worker_loop() const {
    uint64_t seen_epoch = 0ULL;
    // Reusable chunk buffers (allocated once on background thread; zero per-wake churn)
    constexpr size_t kChunkSize = 512u;
    constexpr size_t kChunksPerWake = 8u; // 4096 total entries per wake, releasing mu_ every 512!
    constexpr size_t kPromotePerQ = 16u;
    constexpr size_t kMaxWarmPool = 256u;
    std::vector<uint64_t> c_seqs;
    std::vector<uint8_t> c_exact;
    std::vector<GeometryKey> c_geom;
    std::vector<int8_t> c_zs;
    std::vector<int8_t> c_ze;
    c_seqs.reserve(kChunkSize);
    c_exact.reserve(kChunkSize);
    c_geom.reserve(kChunkSize);
    c_zs.reserve(kChunkSize * V4_DIM);
    c_ze.reserve(kChunkSize * V4_DIM);

    while (true) {
        int8_t local_q4[4][V4_DIM]{};
        uint32_t n_q = 0u;
        GeometryKey local_geom{};
        bool local_has_geom = false;
        {
            std::unique_lock<std::mutex> dlk(async_disc_mu_);
            async_disc_cv_.wait(dlk, [&]() {
                return async_disc_stop_ || async_query_epoch_ != seen_epoch;
            });
            if (async_disc_stop_) return;
            seen_epoch = async_query_epoch_;
            n_q = std::min<uint32_t>(4u, async_query_ring_count_);
            for (uint32_t qi = 0; qi < n_q; ++qi) {
                const uint32_t slot = (async_worker_q_cursor_ + qi) % async_query_ring_count_;
                std::memcpy(local_q4[qi], async_query_ring_[slot], V4_DIM);
            }
            if (async_query_ring_count_ > 0u) {
                async_worker_q_cursor_ = (async_worker_q_cursor_ + n_q) % async_query_ring_count_;
            }
            local_geom = async_query_geom_;
            local_has_geom = async_query_has_geom_;
        }
        if (n_q == 0u) continue;
        // Pad remaining lanes of 4-way SIMD query block if n_q < 4
        for (uint32_t qi = n_q; qi < 4u; ++qi) std::memcpy(local_q4[qi], local_q4[0], V4_DIM);

        TopKCands topk[4];
        for (uint32_t qi = 0; qi < n_q; ++qi) topk[qi].init(kPromotePerQ);
        std::vector<uint64_t> seq_pool;
        seq_pool.reserve(kChunksPerWake * kChunkSize);

        for (size_t ch = 0; ch < kChunksPerWake; ++ch) {
            c_seqs.clear(); c_exact.clear(); c_geom.clear(); c_zs.clear(); c_ze.clear();
            {
                // Short microsecond shared_lock ONLY for chunk memcpy — zero long lock hold!
                std::shared_lock<std::shared_mutex> lk(mu_);
                const size_t n_cold = cold_summaries_.size();
                if (n_cold <= 512u) break;
                const size_t span = std::min<size_t>(kChunkSize, n_cold);
                const size_t start = cold_rot_cursor_.fetch_add(span, std::memory_order_relaxed) % n_cold;
                c_seqs.resize(span);
                c_exact.resize(span);
                c_geom.resize(span);
                c_zs.resize(span * V4_DIM);
                c_ze.resize(span * V4_DIM);
                const size_t first_part = std::min<size_t>(span, n_cold - start);
                const size_t second_part = span - first_part;
                std::memcpy(c_seqs.data(), cold_seqs_.data() + start, first_part * sizeof(uint64_t));
                std::memcpy(c_exact.data(), cold_exact_flags_.data() + start, first_part * sizeof(uint8_t));
                std::memcpy(c_geom.data(), cold_geom_keys_.data() + start, first_part * sizeof(GeometryKey));
                std::memcpy(c_zs.data(), cold_z_start_q8_.data() + start * V4_DIM, first_part * V4_DIM);
                std::memcpy(c_ze.data(), cold_z_end_q8_.data() + start * V4_DIM, first_part * V4_DIM);
                if (second_part > 0u) {
                    std::memcpy(c_seqs.data() + first_part, cold_seqs_.data(), second_part * sizeof(uint64_t));
                    std::memcpy(c_exact.data() + first_part, cold_exact_flags_.data(), second_part * sizeof(uint8_t));
                    std::memcpy(c_geom.data() + first_part, cold_geom_keys_.data(), second_part * sizeof(GeometryKey));
                    std::memcpy(c_zs.data() + first_part * V4_DIM, cold_z_start_q8_.data(), second_part * V4_DIM);
                    std::memcpy(c_ze.data() + first_part * V4_DIM, cold_z_end_q8_.data(), second_part * V4_DIM);
                }
            }
            // 100% lock-free 4-way SIMD scan across diverse concerns outside mu_!
            const size_t base_id = seq_pool.size();
            seq_pool.insert(seq_pool.end(), c_seqs.begin(), c_seqs.end());
            for (size_t k = 0; k < c_seqs.size(); ++k) {
                if (!c_exact[k]) continue;
                if (local_has_geom && !c_geom[k].compatible(local_geom)) continue;
                int32_t s0, s1, s2, s3, e0, e1, e2, e3;
                dot_i8_256_x4(local_q4[0], local_q4[1], local_q4[2], local_q4[3],
                              c_zs.data() + k * V4_DIM, s0, s1, s2, s3);
                dot_i8_256_x4(local_q4[0], local_q4[1], local_q4[2], local_q4[3],
                              c_ze.data() + k * V4_DIM, e0, e1, e2, e3);
                const int32_t sc[4] = {
                    s0 > e0 ? s0 : e0, s1 > e1 ? s1 : e1,
                    s2 > e2 ? s2 : e2, s3 > e3 ? s3 : e3
                };
                for (uint32_t qi = 0; qi < n_q; ++qi) {
                    topk[qi].offer(base_id + k, sc[qi]);
                }
            }
        }

        std::vector<uint64_t> promoted;
        promoted.reserve(n_q * kPromotePerQ);
        for (uint32_t qi = 0; qi < n_q; ++qi) {
            for (const auto& e : topk[qi].buf) {
                if (e.idx < seq_pool.size()) promoted.push_back(seq_pool[e.idx]);
            }
        }
        if (!promoted.empty()) {
            std::lock_guard<std::mutex> dlk(async_disc_mu_);
            if (async_disc_stop_) return;
            for (uint64_t seq : promoted) {
                bool exists = false;
                for (uint64_t x : async_warm_pool_) { if (x == seq) { exists = true; break; } }
                if (!exists) async_warm_pool_.push_back(seq);
            }
            if (async_warm_pool_.size() > kMaxWarmPool) {
                const size_t drop = async_warm_pool_.size() - kMaxWarmPool;
                async_warm_pool_.erase(async_warm_pool_.begin(),
                                       async_warm_pool_.begin() + static_cast<ptrdiff_t>(drop));
            }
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

void SlabStore::query_cold_catalog_batch(const float* queries_z,
                                         uint32_t n_queries,
                                         uint64_t /*now_ms*/,
                                         uint32_t max_k,
                                         std::vector<std::vector<ColdWindowSummary>>& out_per_query,
                                         const GeometryKey* expected_geom,
                                         const std::function<void(size_t, const std::function<void(size_t, size_t)>&)>& parallel_chunks,
                                         bool exact_fp16_scan) const {
    out_per_query.assign(n_queries, {});
    if (!queries_z || n_queries == 0u || max_k == 0u) return;
    std::shared_lock<std::shared_mutex> lk(mu_);
    const size_t n_cold = cold_summaries_.size();
    if (n_cold == 0u) return;
    const bool check_geom = (expected_geom && expected_geom->space_id != 0);

    if (exact_fp16_scan) {
        struct Scored { size_t idx; float sim; uint64_t seq; };
        for (uint32_t q = 0; q < n_queries; ++q) {
            const float* qz = queries_z + static_cast<size_t>(q) * V4_DIM;
            std::vector<Scored> ranked;
            ranked.reserve(n_cold);
            for (size_t i = 0; i < n_cold; ++i) {
                const ColdWindowSummary& cs = cold_summaries_[i];
                if (!cs.endpoints_exact) continue;
                if (check_geom && !cs.geom_key.compatible(*expected_geom)) continue;
                float dot_end = 0.0f, dot_start = 0.0f;
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    dot_end += qz[d] * v4_f16_to_f32(cs.z_end_fp16[d]);
                    dot_start += qz[d] * v4_f16_to_f32(cs.z_start_fp16[d]);
                }
                ranked.push_back(Scored{i, std::max(dot_end, dot_start), cold_seqs_[i]});
            }
            const size_t k = std::min<size_t>(max_k, ranked.size());
            std::partial_sort(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(k), ranked.end(),
                              [](const Scored& a, const Scored& b) {
                                  if (std::fabs(a.sim - b.sim) > 1e-6f) return a.sim > b.sim;
                                  return a.seq > b.seq;
                              });
            auto& dst = out_per_query[q];
            dst.reserve(k);
            for (size_t i = 0; i < k; ++i) dst.push_back(cold_summaries_[ranked[i].idx]);
        }
        return;
    }

    std::vector<int8_t> q8(static_cast<size_t>(n_queries) * V4_DIM);
    for (uint32_t q = 0; q < n_queries; ++q) {
        quantize_f32_to_i8(queries_z + static_cast<size_t>(q) * V4_DIM,
                           q8.data() + static_cast<size_t>(q) * V4_DIM);
    }
    const size_t k_cand = std::min<size_t>(n_cold, std::max<size_t>(static_cast<size_t>(max_k) * 8u, 32u));
    const uint8_t* exact_base = cold_exact_flags_.data();
    const GeometryKey* geom_base = cold_geom_keys_.data();
    const int8_t* s_base = cold_z_start_q8_.data();
    const int8_t* e_base = cold_z_end_q8_.data();

    std::vector<TopKCands> heaps(n_queries);
    for (uint32_t q = 0; q < n_queries; ++q) heaps[q].init(k_cand);

    // PI Advisory (Async Hot/Warm/Cold Deep-Memory Discovery):
    // When n_cold > 1024, NEVER scan linear history synchronously!
    // Instead, assemble an O(1)-bounded candidate list from:
    //   (1) True chronologically newest 512 cold entries via cold_all_list_.rbegin() (immune to swap-pop!),
    //   (2) Up to 256 asynchronously discovered deep-memory cold_seqs from async_warm_pool_,
    // and asynchronously wake deep_disc_thread_ to explore deeper cold history in the background.
    // Preserves --exact-cold-scan (exact_fp16_scan=true) for full exact reference comparison.
    constexpr size_t kColdFastCutoff = 1024u;
    constexpr size_t kColdChronoRecency = 512u;
    std::vector<size_t> cand_indices;
    const bool use_async_bounded = (n_cold > kColdFastCutoff);
    if (use_async_bounded) {
        cand_indices.reserve(kColdChronoRecency + 256u);
        std::unordered_set<size_t> seen_idx;
        seen_idx.reserve(1024u);
        // 1. Chronologically newest 512 entries via cold_all_list_ (exact chronological order!)
        size_t added = 0u;
        for (auto rit = cold_all_list_.rbegin(); rit != cold_all_list_.rend() && added < kColdChronoRecency; ++rit) {
            auto it = cold_seq_to_idx_.find(*rit);
            if (it != cold_seq_to_idx_.end() && it->second < n_cold) {
                if (seen_idx.insert(it->second).second) {
                    cand_indices.push_back(it->second);
                    ++added;
                }
            }
        }
        // 2. Merge asynchronously discovered deep-memory candidates & notify background worker
        {
            std::lock_guard<std::mutex> dlk(async_disc_mu_);
            for (uint64_t seq : async_warm_pool_) {
                auto it = cold_seq_to_idx_.find(seq);
                if (it != cold_seq_to_idx_.end() && it->second < n_cold) {
                    if (seen_idx.insert(it->second).second) {
                        cand_indices.push_back(it->second);
                    }
                }
            }
            // Deposit up to 4 diverse queries from this batch (rotating offset) into the 8-slot ring
            // so EVERY independently evolving concern receives fair deep-memory discovery!
            const uint32_t n_push = std::min<uint32_t>(4u, n_queries);
            const uint32_t q_off = async_batch_q_rot_.fetch_add(n_push, std::memory_order_relaxed) % n_queries;
            for (uint32_t p = 0; p < n_push; ++p) {
                const uint32_t qi = (q_off + p) % n_queries;
                std::memcpy(async_query_ring_[async_query_ring_head_],
                            q8.data() + static_cast<size_t>(qi) * V4_DIM, V4_DIM);
                async_query_ring_head_ = (async_query_ring_head_ + 1u) % kAsyncQueryRing;
                if (async_query_ring_count_ < kAsyncQueryRing) ++async_query_ring_count_;
            }
            async_query_has_geom_ = check_geom;
            if (check_geom) async_query_geom_ = *expected_geom;
            async_query_epoch_ += 1ULL;
            ensure_deep_disc_started();
        }
        async_disc_cv_.notify_one();
    }
    const size_t scan_n = use_async_bounded ? cand_indices.size() : n_cold;
    auto map_cold_idx = [&](size_t s_i) -> size_t {
        return use_async_bounded ? cand_indices[s_i] : s_i;
    };

    if (parallel_chunks && scan_n >= 1024u) {
        std::mutex merge_mu;
        parallel_chunks(scan_n, [&](size_t beg, size_t end) {
            std::vector<TopKCands> local_heaps(n_queries);
            for (uint32_t q = 0; q < n_queries; ++q) local_heaps[q].init(k_cand);
            for (size_t s_i = beg; s_i < end; ++s_i) {
                const size_t i = map_cold_idx(s_i);
                if (!exact_base[i]) continue;
                if (check_geom && !geom_base[i].compatible(*expected_geom)) continue;
                const int8_t* zs = s_base + i * V4_DIM;
                const int8_t* ze = e_base + i * V4_DIM;
                uint32_t q = 0u;
                for (; q + 4u <= n_queries; q += 4u) {
                    const int8_t* q0 = q8.data() + static_cast<size_t>(q + 0u) * V4_DIM;
                    const int8_t* q1 = q8.data() + static_cast<size_t>(q + 1u) * V4_DIM;
                    const int8_t* q2 = q8.data() + static_cast<size_t>(q + 2u) * V4_DIM;
                    const int8_t* q3 = q8.data() + static_cast<size_t>(q + 3u) * V4_DIM;
                    int32_t s0, s1, s2, s3, e0, e1, e2, e3;
                    dot_i8_256_x4(q0, q1, q2, q3, zs, s0, s1, s2, s3);
                    dot_i8_256_x4(q0, q1, q2, q3, ze, e0, e1, e2, e3);
                    local_heaps[q + 0u].offer(i, s0 > e0 ? s0 : e0);
                    local_heaps[q + 1u].offer(i, s1 > e1 ? s1 : e1);
                    local_heaps[q + 2u].offer(i, s2 > e2 ? s2 : e2);
                    local_heaps[q + 3u].offer(i, s3 > e3 ? s3 : e3);
                }
                for (; q < n_queries; ++q) {
                    const int8_t* qptr = q8.data() + static_cast<size_t>(q) * V4_DIM;
                    const int32_t ds = dot_i8_256(qptr, zs);
                    const int32_t de = dot_i8_256(qptr, ze);
                    local_heaps[q].offer(i, ds > de ? ds : de);
                }
            }
            std::lock_guard<std::mutex> mlk(merge_mu);
            for (uint32_t q = 0; q < n_queries; ++q) {
                for (const auto& e : local_heaps[q].buf) heaps[q].offer(e.idx, e.score);
            }
        });
    } else {
        for (size_t s_i = 0; s_i < scan_n; ++s_i) {
            const size_t i = map_cold_idx(s_i);
            if (!exact_base[i]) continue;
            if (check_geom && !geom_base[i].compatible(*expected_geom)) continue;
            const int8_t* zs = s_base + i * V4_DIM;
            const int8_t* ze = e_base + i * V4_DIM;
            for (uint32_t q = 0; q < n_queries; ++q) {
                const int8_t* qptr = q8.data() + static_cast<size_t>(q) * V4_DIM;
                const int32_t ds = dot_i8_256(qptr, zs);
                const int32_t de = dot_i8_256(qptr, ze);
                heaps[q].offer(i, ds > de ? ds : de);
            }
        }
    }

    struct Scored { size_t idx; float sim; };
    std::vector<Scored> ranked;
    ranked.reserve(k_cand);
    for (uint32_t q = 0; q < n_queries; ++q) {
        const auto& cands = heaps[q].buf;
        if (cands.empty()) continue;
        ranked.clear();
        const float* qz = queries_z + static_cast<size_t>(q) * V4_DIM;
        for (const auto& ce : cands) {
            const ColdWindowSummary& cs = cold_summaries_[ce.idx];
            float dot_end = 0.0f;
            float dot_start = 0.0f;
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                dot_end += qz[d] * v4_f16_to_f32(cs.z_end_fp16[d]);
                dot_start += qz[d] * v4_f16_to_f32(cs.z_start_fp16[d]);
            }
            ranked.push_back(Scored{ce.idx, std::max(dot_end, dot_start)});
        }
        const size_t k = std::min<size_t>(max_k, ranked.size());
        std::partial_sort(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(k), ranked.end(),
                          [](const Scored& a, const Scored& b) {
                              if (std::fabs(a.sim - b.sim) > 1e-6f) return a.sim > b.sim;
                              return a.idx > b.idx;
                          });
        auto& dst = out_per_query[q];
        dst.reserve(k);
        for (size_t i = 0; i < k; ++i) dst.push_back(cold_summaries_[ranked[i].idx]);
    }
}

void SlabStore::query_cold_catalog(const float query_z[V4_DIM],
                                   uint64_t now_ms,
                                   uint32_t max_k,
                                   std::vector<ColdWindowSummary>& out,
                                   const GeometryKey* expected_geom) const {
    out.clear();
    if (!query_z || max_k == 0u) return;
    std::vector<std::vector<ColdWindowSummary>> batch_out;
    query_cold_catalog_batch(query_z, 1u, now_ms, max_k, batch_out, expected_geom, nullptr);
    if (!batch_out.empty()) out = std::move(batch_out[0]);
}

void SlabStore::query_warm_catalog_batch(const float* queries_z,
                                         uint32_t n_queries,
                                         uint64_t /*now_ms*/,
                                         uint32_t max_k,
                                         std::vector<std::vector<WarmWindowEntry>>& out_per_query,
                                         const GeometryKey* expected_geom,
                                         const std::function<void(size_t, const std::function<void(size_t, size_t)>&)>& parallel_chunks) const {
    out_per_query.assign(n_queries, {});
    if (!queries_z || n_queries == 0u || max_k == 0u) return;
    std::shared_lock<std::shared_mutex> lk(mu_);
    const size_t n_warm = warm_entries_.size();
    if (n_warm == 0u) return;

    std::vector<int8_t> q8(static_cast<size_t>(n_queries) * V4_DIM);
    for (uint32_t q = 0; q < n_queries; ++q) {
        quantize_f32_to_i8(queries_z + static_cast<size_t>(q) * V4_DIM,
                           q8.data() + static_cast<size_t>(q) * V4_DIM);
    }
    const size_t k_cand = std::min<size_t>(n_warm, std::max<size_t>(static_cast<size_t>(max_k) * 8u, 32u));
    const bool check_geom = (expected_geom && expected_geom->space_id != 0);
    const int8_t* s_base = warm_z_start_q8_.data();
    const int8_t* e_base = warm_z_end_q8_.data();

    std::vector<TopKCands> heaps(n_queries);
    for (uint32_t q = 0; q < n_queries; ++q) heaps[q].init(k_cand);

    if (parallel_chunks && n_warm >= 1024u) {
        std::mutex merge_mu;
        parallel_chunks(n_warm, [&](size_t beg, size_t end) {
            std::vector<TopKCands> local_heaps(n_queries);
            for (uint32_t q = 0; q < n_queries; ++q) local_heaps[q].init(k_cand);
            for (size_t i = beg; i < end; ++i) {
                const WarmWindowEntry& w = warm_entries_[i];
                if (w.z_end_fp16.size() != V4_DIM || w.z_start_fp16.size() != V4_DIM) continue;
                if (check_geom && !w.geom_key.compatible(*expected_geom)) continue;
                const int8_t* zs = s_base + i * V4_DIM;
                const int8_t* ze = e_base + i * V4_DIM;
                uint32_t q = 0u;
                for (; q + 4u <= n_queries; q += 4u) {
                    const int8_t* q0 = q8.data() + static_cast<size_t>(q + 0u) * V4_DIM;
                    const int8_t* q1 = q8.data() + static_cast<size_t>(q + 1u) * V4_DIM;
                    const int8_t* q2 = q8.data() + static_cast<size_t>(q + 2u) * V4_DIM;
                    const int8_t* q3 = q8.data() + static_cast<size_t>(q + 3u) * V4_DIM;
                    int32_t s0, s1, s2, s3, e0, e1, e2, e3;
                    dot_i8_256_x4(q0, q1, q2, q3, zs, s0, s1, s2, s3);
                    dot_i8_256_x4(q0, q1, q2, q3, ze, e0, e1, e2, e3);
                    local_heaps[q + 0u].offer(i, s0 > e0 ? s0 : e0);
                    local_heaps[q + 1u].offer(i, s1 > e1 ? s1 : e1);
                    local_heaps[q + 2u].offer(i, s2 > e2 ? s2 : e2);
                    local_heaps[q + 3u].offer(i, s3 > e3 ? s3 : e3);
                }
                for (; q < n_queries; ++q) {
                    const int8_t* qptr = q8.data() + static_cast<size_t>(q) * V4_DIM;
                    const int32_t ds = dot_i8_256(qptr, zs);
                    const int32_t de = dot_i8_256(qptr, ze);
                    local_heaps[q].offer(i, ds > de ? ds : de);
                }
            }
            std::lock_guard<std::mutex> mlk(merge_mu);
            for (uint32_t q = 0; q < n_queries; ++q) {
                for (const auto& e : local_heaps[q].buf) heaps[q].offer(e.idx, e.score);
            }
        });
    } else {
        for (size_t i = 0; i < n_warm; ++i) {
            const WarmWindowEntry& w = warm_entries_[i];
            if (w.z_end_fp16.size() != V4_DIM || w.z_start_fp16.size() != V4_DIM) continue;
            if (check_geom && !w.geom_key.compatible(*expected_geom)) continue;
            const int8_t* zs = s_base + i * V4_DIM;
            const int8_t* ze = e_base + i * V4_DIM;
            for (uint32_t q = 0; q < n_queries; ++q) {
                const int8_t* qptr = q8.data() + static_cast<size_t>(q) * V4_DIM;
                const int32_t ds = dot_i8_256(qptr, zs);
                const int32_t de = dot_i8_256(qptr, ze);
                heaps[q].offer(i, ds > de ? ds : de);
            }
        }
    }

    struct Scored { size_t idx; float sim; };
    std::vector<Scored> ranked;
    ranked.reserve(k_cand);
    for (uint32_t q = 0; q < n_queries; ++q) {
        const auto& cands = heaps[q].buf;
        if (cands.empty()) continue;
        ranked.clear();
        const float* qz = queries_z + static_cast<size_t>(q) * V4_DIM;
        for (const auto& ce : cands) {
            const WarmWindowEntry& w = warm_entries_[ce.idx];
            float dot_end = 0.0f;
            float dot_start = 0.0f;
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                dot_end += qz[d] * v4_f16_to_f32(w.z_end_fp16[d]);
                dot_start += qz[d] * v4_f16_to_f32(w.z_start_fp16[d]);
            }
            ranked.push_back(Scored{ce.idx, std::max(dot_end, dot_start)});
        }
        const size_t k = std::min<size_t>(max_k, ranked.size());
        std::partial_sort(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(k), ranked.end(),
                          [](const Scored& a, const Scored& b) {
                              if (std::fabs(a.sim - b.sim) > 1e-6f) return a.sim > b.sim;
                              return a.idx > b.idx;
                          });
        auto& dst = out_per_query[q];
        dst.reserve(k);
        for (size_t i = 0; i < k; ++i) dst.push_back(warm_entries_[ranked[i].idx]);
    }
}

void SlabStore::query_warm_catalog(const float query_z[V4_DIM],
                                   uint64_t now_ms,
                                   uint32_t max_k,
                                   std::vector<WarmWindowEntry>& out,
                                   const GeometryKey* expected_geom) const {
    out.clear();
    if (!query_z || max_k == 0u) return;
    std::vector<std::vector<WarmWindowEntry>> batch_out;
    query_warm_catalog_batch(query_z, 1u, now_ms, max_k, batch_out, expected_geom, nullptr);
    if (!batch_out.empty()) out = std::move(batch_out[0]);
}

ResolveStatus SlabStore::resolve_summary_endpoint(ActId expected_act_id,
                                                  WindowId expected_window_id,
                                                  const GeometryKey& expected_geom,
                                                  SummaryEndpointRecord& out) const {
    out = SummaryEndpointRecord{};
    if (!expected_act_id.valid() && !expected_window_id.valid()) {
        out.status = ResolveStatus::UNAVAILABLE;
        return out.status;
    }
    std::shared_lock<std::shared_mutex> lk(mu_);

    auto pack_out = [&](WindowId wid, ActId aid, const GeometryKey& gk, OccRole role,
                        uint64_t t_ms, uint64_t rel_seq, uint8_t from_cold, uint8_t is_start,
                        const uint16_t* src_fp16) -> ResolveStatus {
        if (expected_geom.space_id != 0 && gk.space_id != 0 && !gk.compatible(expected_geom)) {
            out.status = ResolveStatus::INCOMPATIBLE;
            return out.status;
        }
        if (!src_fp16 || !vec_finite_f16(src_fp16)) {
            out.status = ResolveStatus::UNAVAILABLE;
            return out.status;
        }
        out.status = ResolveStatus::SUMMARY;
        out.window_id = wid;
        out.logical_act_id = aid.valid() ? aid : expected_act_id;
        out.geom_key = gk;
        out.role = role;
        out.endpoint_time_ms = t_ms;
        out.max_public_release_seq = rel_seq;
        out.from_cold = from_cold;
        out.is_start_endpoint = is_start;
        std::memcpy(out.z_fp16, src_fp16, V4_DIM * sizeof(uint16_t));
        for (uint32_t d = 0; d < V4_DIM; ++d) out.z_fp32[d] = v4_f16_to_f32(src_fp16[d]);
        return out.status;
    };

    // 1. Check warm summaries first (O(1) hash lookup by act_id/window_id)
    bool saw_incompatible = false;
    auto try_warm_idx = [&](size_t idx) -> ResolveStatus {
        if (idx >= warm_entries_.size()) return ResolveStatus::UNAVAILABLE;
        const WarmWindowEntry& w = warm_entries_[idx];
        if (w.z_end_fp16.size() != V4_DIM || w.z_start_fp16.size() != V4_DIM) return ResolveStatus::UNAVAILABLE;
        const bool win_match = expected_window_id.valid() && (w.window_id == expected_window_id);
        const bool end_match = expected_act_id.valid() && (w.end_act_id == expected_act_id);
        const bool start_match = expected_act_id.valid() && (w.start_act_id == expected_act_id);
        if (!win_match && !end_match && !start_match) return ResolveStatus::UNAVAILABLE;
        const bool use_start = start_match && !end_match;
        const ActId aid = use_start ? w.start_act_id : w.end_act_id;
        const uint64_t t_ms = use_start ? w.start_time_ms : w.end_time_ms;
        const uint16_t* fp16 = use_start ? w.z_start_fp16.data() : w.z_end_fp16.data();
        return pack_out(w.window_id, aid, w.geom_key, w.role, t_ms,
                        w.max_public_release_seq, 0u, use_start ? 1u : 0u, fp16);
    };
    if (expected_act_id.valid()) {
        auto it = warm_act_index_.find(expected_act_id.id);
        if (it != warm_act_index_.end()) {
            ResolveStatus st = try_warm_idx(it->second);
            if (st == ResolveStatus::SUMMARY) return st;
            if (st == ResolveStatus::INCOMPATIBLE) saw_incompatible = true;
        }
    }
    if (expected_window_id.valid()) {
        auto it = warm_act_index_.find(expected_window_id.id);
        if (it != warm_act_index_.end()) {
            ResolveStatus st = try_warm_idx(it->second);
            if (st == ResolveStatus::SUMMARY) return st;
            if (st == ResolveStatus::INCOMPATIBLE) saw_incompatible = true;
        }
    }

    // 2. Check cold summaries (O(1) cold_index_ by window_id, O(1) cold_act_index_ by act_id)
    if (expected_window_id.valid()) {
        auto it = cold_index_.find(expected_window_id.id);
        if (it != cold_index_.end() && it->second < cold_summaries_.size()) {
            const ColdWindowSummary& cs = cold_summaries_[it->second];
            if (cs.endpoints_exact) {
                const bool start_match = expected_act_id.valid() &&
                                         (cs.start_act_id == expected_act_id) &&
                                         !(cs.end_act_id == expected_act_id);
                const ActId aid = start_match ? cs.start_act_id : cs.end_act_id;
                const uint64_t t_ms = start_match ? cs.start_time_ms : cs.end_time_ms;
                const uint16_t* fp16 = start_match ? cs.z_start_fp16 : cs.z_end_fp16;
                ResolveStatus st = pack_out(cs.window_id, aid, cs.geom_key, cs.role, t_ms,
                                            cs.max_public_release_seq, 1u, start_match ? 1u : 0u, fp16);
                if (st == ResolveStatus::SUMMARY) return st;
                if (st == ResolveStatus::INCOMPATIBLE) saw_incompatible = true;
            }
        }
    }
    if (expected_act_id.valid()) {
        auto it = cold_act_index_.find(expected_act_id.id);
        if (it != cold_act_index_.end() && it->second < cold_summaries_.size()) {
            const ColdWindowSummary& cs = cold_summaries_[it->second];
            if (cs.endpoints_exact) {
                const bool end_match = (cs.end_act_id == expected_act_id);
                const bool start_match = (cs.start_act_id == expected_act_id);
                if (end_match || start_match) {
                    const bool use_start = start_match && !end_match;
                    const ActId aid = use_start ? cs.start_act_id : cs.end_act_id;
                    const uint64_t t_ms = use_start ? cs.start_time_ms : cs.end_time_ms;
                    const uint16_t* fp16 = use_start ? cs.z_start_fp16 : cs.z_end_fp16;
                    ResolveStatus st = pack_out(cs.window_id, aid, cs.geom_key, cs.role, t_ms,
                                                cs.max_public_release_seq, 1u, use_start ? 1u : 0u, fp16);
                    if (st == ResolveStatus::SUMMARY) return st;
                    if (st == ResolveStatus::INCOMPATIBLE) saw_incompatible = true;
                }
            }
        }
    }

    if (saw_incompatible) {
        out.status = ResolveStatus::INCOMPATIBLE;
        return out.status;
    }
    if (expected_act_id.valid()) {
        for (const auto& eid : expired_ids_) {
            if (eid == expected_act_id.id) {
                out.status = ResolveStatus::EXPIRED_NOT_RETAINED;
                return out.status;
            }
        }
    }
    out.status = ResolveStatus::UNAVAILABLE;
    return out.status;
}

uint32_t SlabStore::begin_summary_staging(uint32_t staging_slot) {
    if (staging_slot >= kNumSummaryStagingSlabs) return V4_NO_SLOT;
    std::lock_guard<std::shared_mutex> lk(staging_mu_);
    SummaryStagingSlab& st = staging_slabs_[staging_slot];
    if (st.active_leases > 0) return V4_NO_SLOT;
    st.gen += 1ULL;
    if (st.gen == 0ULL) st.gen = 1ULL;
    st.valid_len = 0u;
    st.published = true;
    return st.slab_id;
}

bool SlabStore::stage_summary_endpoint(uint32_t staging_slot,
                                       const SummaryEndpointRecord& rec,
                                       PhysHint& out_hint) {
    out_hint = PhysHint{};
    if (staging_slot >= kNumSummaryStagingSlabs) return false;
    if (rec.status != ResolveStatus::SUMMARY) return false;
    if (!vec_finite_f16(rec.z_fp16)) return false;

    std::lock_guard<std::shared_mutex> lk(staging_mu_);
    SummaryStagingSlab& st = staging_slabs_[staging_slot];
    if (!st.published || st.active_leases > 0) return false;

    ActId eff_id = rec.logical_act_id;
    if (!eff_id.valid() && rec.window_id.valid()) {
        eff_id = ActId(rec.window_id.id);
    }

    // Deduplicate identical (window_id, logical_act_id) within the same batch staging buffer
    for (uint32_t r = 0; r < st.valid_len; ++r) {
        if (st.act_ids[r] == eff_id && st.meta[r].window_id == rec.window_id &&
            st.meta[r].from_cold == rec.from_cold) {
            out_hint.slab_id = st.slab_id;
            out_hint.row_idx = r;
            out_hint.expected_gen = st.gen;
            out_hint.flags = PHYS_HINT_VALID | PHYS_HINT_READONLY | PHYS_HINT_COLD_SUMM;
            out_hint.reserved = 0;
            return true;
        }
    }

    if (st.valid_len >= staging_rows_cap_) return false;
    const uint32_t row = st.valid_len;
    st.act_ids[row] = eff_id;
    std::memcpy(st.z_fp16.data() + static_cast<size_t>(row) * V4_DIM,
                rec.z_fp16,
                V4_DIM * sizeof(uint16_t));
    SummaryStagingRowMeta m{};
    m.window_id = rec.window_id;
    m.logical_act_id = eff_id;
    m.geom_key = rec.geom_key;
    m.role = rec.role;
    m.provenance = ResolveStatus::SUMMARY;
    m.from_cold = rec.from_cold;
    m.endpoint_time_ms = rec.endpoint_time_ms;
    m.max_public_release_seq = rec.max_public_release_seq;
    st.meta[row] = m;
    st.valid_len += 1u;

    out_hint.slab_id = st.slab_id;
    out_hint.row_idx = row;
    out_hint.expected_gen = st.gen;
    out_hint.flags = PHYS_HINT_VALID | PHYS_HINT_READONLY | PHYS_HINT_COLD_SUMM;
    out_hint.reserved = 0;
    return true;
}

bool SlabStore::get_summary_staging_upload(uint32_t staging_slot,
                                           uint32_t& out_slab_id,
                                           uint64_t& out_gen,
                                           uint32_t& out_valid_len,
                                           const ActId*& out_act_ids,
                                           const uint16_t*& out_z_fp16) const {
    if (staging_slot >= kNumSummaryStagingSlabs) return false;
    std::shared_lock<std::shared_mutex> lk(staging_mu_);
    const SummaryStagingSlab& st = staging_slabs_[staging_slot];
    if (!st.published) return false;
    out_slab_id = st.slab_id;
    out_gen = st.gen;
    out_valid_len = st.valid_len;
    out_act_ids = st.act_ids.data();
    out_z_fp16 = st.z_fp16.data();
    return true;
}

ResolveStatus SlabStore::resolve_slot_for_context(const ContextSlotRef& slot,
                                                  const GeometryKey& expected_geom,
                                                  float out_z_fp32[V4_DIM],
                                                  SummaryStagingRowMeta* out_summary_meta) const {
    if (!slot.present) return ResolveStatus::UNAVAILABLE;
    if ((slot.hint.flags & PHYS_HINT_COLD_SUMM) != 0u || slot.is_summary != 0u) {
        {
            std::shared_lock<std::shared_mutex> lk(staging_mu_);
            if (slot.hint.has_hint() &&
                slot.hint.slab_id >= cfg_.n_slabs &&
                slot.hint.slab_id < cfg_.n_slabs + kNumSummaryStagingSlabs) {
                const SummaryStagingSlab& st = staging_slabs_[slot.hint.slab_id - cfg_.n_slabs];
                if (st.published && st.gen == slot.hint.expected_gen &&
                    slot.hint.row_idx < st.valid_len &&
                    (!slot.act_id.valid() || st.act_ids[slot.hint.row_idx] == slot.act_id)) {
                    const SummaryStagingRowMeta& rm = st.meta[slot.hint.row_idx];
                    if (expected_geom.space_id != 0 && rm.geom_key.space_id != 0 &&
                        !rm.geom_key.compatible(expected_geom)) {
                        return ResolveStatus::INCOMPATIBLE;
                    }
                    if (out_z_fp32) {
                        const uint16_t* src = st.z_fp16.data() + static_cast<size_t>(slot.hint.row_idx) * V4_DIM;
                        for (uint32_t d = 0; d < V4_DIM; ++d) out_z_fp32[d] = v4_f16_to_f32(src[d]);
                    }
                    if (out_summary_meta) *out_summary_meta = rm;
                    return ResolveStatus::SUMMARY;
                }
            }
        }
        SummaryEndpointRecord rec;
        ResolveStatus rst = resolve_summary_endpoint(slot.act_id, slot.window_id, expected_geom, rec);
        if (rst == ResolveStatus::SUMMARY) {
            if (out_z_fp32) std::memcpy(out_z_fp32, rec.z_fp32, sizeof(rec.z_fp32));
            if (out_summary_meta) {
                out_summary_meta->window_id = rec.window_id;
                out_summary_meta->logical_act_id = rec.logical_act_id;
                out_summary_meta->geom_key = rec.geom_key;
                out_summary_meta->role = rec.role;
                out_summary_meta->provenance = ResolveStatus::SUMMARY;
                out_summary_meta->from_cold = rec.from_cold;
                out_summary_meta->endpoint_time_ms = rec.endpoint_time_ms;
                out_summary_meta->max_public_release_seq = rec.max_public_release_seq;
            }
        }
        return rst;
    }
    return resolve_occurrence(slot.act_id, slot.hint, out_z_fp32, nullptr);
}

void SlabStore::serialize_state(std::vector<uint8_t>& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto put = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    const uint32_t magic = 0x56345332u;  // "V4S2"
    put(&magic, sizeof(magic));
    // Serialize cold & warm entries in exact chronological logical insertion order
    // so restore preserves R0/R1 victim order bit-for-bit.
    std::vector<size_t> cold_ord(cold_summaries_.size());
    for (size_t i = 0; i < cold_ord.size(); ++i) cold_ord[i] = i;
    std::sort(cold_ord.begin(), cold_ord.end(), [&](size_t a, size_t b) {
        return cold_seqs_[a] < cold_seqs_[b];
    });
    const uint32_t nc = static_cast<uint32_t>(cold_ord.size());
    put(&nc, sizeof(nc));
    for (size_t idx : cold_ord) {
        put(&cold_summaries_[idx], sizeof(ColdWindowSummary));
        uint8_t rc = static_cast<uint8_t>(cold_classes_[idx]);
        put(&rc, sizeof(rc));
    }
    // Warm entries in exact chronological logical insertion order
    std::vector<size_t> warm_ord(warm_entries_.size());
    for (size_t i = 0; i < warm_ord.size(); ++i) warm_ord[i] = i;
    std::sort(warm_ord.begin(), warm_ord.end(), [&](size_t a, size_t b) {
        return warm_seqs_[a] < warm_seqs_[b];
    });
    const uint32_t nw = static_cast<uint32_t>(warm_ord.size());
    put(&nw, sizeof(nw));
    for (size_t idx : warm_ord) {
        const auto& w = warm_entries_[idx];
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
    const size_t cold_rec_bytes = sizeof(ColdWindowSummary) + sizeof(uint8_t);
    const size_t max_cold_cap = std::max<size_t>(
        static_cast<size_t>(cfg_.max_cold_bytes / sizeof(ColdWindowSummary)) + 4096u, 65536u);
    if (!get(&nc, sizeof(nc)) ||
        static_cast<size_t>(nc) > max_cold_cap ||
        static_cast<size_t>(nc) > (len - off) / cold_rec_bytes) {
        return false;
    }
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
        constexpr size_t kMinWarmRecBytes =
            sizeof(WindowId) + 2u * sizeof(ActId) + sizeof(GeometryKey) +
            2u * sizeof(uint8_t) + 3u * sizeof(uint64_t) + 2u * sizeof(uint32_t);
        const size_t max_warm_cap = std::max<size_t>(
            static_cast<size_t>(cfg_.max_warm_bytes / 128u) + 4096u, 65536u);
        if (!get(&nw, sizeof(nw)) ||
            static_cast<size_t>(nw) > max_warm_cap ||
            static_cast<size_t>(nw) > (len - off) / kMinWarmRecBytes) {
            return false;
        }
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
    rebuild_cold_caches_locked();
    cold_bytes_ = static_cast<uint64_t>(cold_summaries_.size()) * sizeof(ColdWindowSummary);

    if (magic == 0x56345332u) {
        warm_entries_ = std::move(wtmp);
        warm_bytes_ = 0;
        for (auto& w : warm_entries_) {
            w.byte_size = static_cast<uint32_t>(
                sizeof(WarmWindowEntry) +
                (w.z_start_fp16.size() + w.z_end_fp16.size()) * sizeof(uint16_t));
            warm_bytes_ += w.byte_size;
        }
        rebuild_warm_caches_locked();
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

size_t SlabStore::warm_aux_queue_size() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return warm_all_list_.size() + warm_normal_list_.size() + warm_rare_list_.size();
}

size_t SlabStore::cold_aux_queue_size() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return cold_all_list_.size() + cold_normal_list_.size() + cold_rare_list_.size();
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
