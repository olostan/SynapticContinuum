#pragma once
// SynapticContinuum V4 — Global Byte-Capped Immutable ContextRecipe Sample Store (W6).
// Deduplicates unique eligible recipes with independent-group credit normalization
// (sum <= 1.0), accounts jointly for descriptor + dependency bytes, and enforces
// strict as-of rematerialization from immutable SlabStore (never today's context).

#include "../common/v4_records.hpp"
#include "../runtime/slab_store.hpp"

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace v4 {

struct SampleStoreConfig {
    uint64_t max_total_bytes = 128ULL * 1024ULL * 1024ULL;
    size_t   max_samples     = 8192u;
};

struct StoredSample {
    ContextRecipe recipe;
    float         anchor_z[V4_DIM];
    float         target_y[V4_DIM];
    float         base_f1[V4_F1_BASE_DIM];
    float         h_vec[V4_H_MAX_DIM];
    uint64_t      h_mask             = 0;
    uint32_t      h_dim              = 0;
    uint32_t      h_version          = 0;
    uint8_t       has_f1             = 0;
    uint8_t       has_h              = 0;
    uint16_t      reserved           = 0;
    uint64_t      target_release_seq = 0;
    uint64_t      sample_time_ms     = 0;
    uint64_t      dep_bytes          = 0;
    uint64_t      entry_bytes        = 0;
    uint64_t      recipe_hash        = 0;
    OccRole       anchor_role        = OccRole::OBSERVED_REPORT;
};

struct SampleStoreStats {
    size_t   count                = 0;
    uint64_t accepted_count       = 0;
    uint64_t total_bytes          = 0;
    uint64_t descriptor_bytes     = 0;
    uint64_t dependency_bytes     = 0;
    uint64_t dedup_rejected       = 0;
    uint64_t credit_capped_count  = 0;
    uint64_t evictions            = 0;
    uint64_t max_public_rel_seq   = 0;
};

class SampleStore {
public:
    explicit SampleStore(const SampleStoreConfig& cfg = SampleStoreConfig{});

    // Add an eligible immutable sample. Deduplicates by (anchor, target_release_seq, group_key)
    // and normalizes independent-group credit so sum(effective_credit) <= 1.0.
    // Returns false if duplicate, non-finite, or zero remaining group credit.
    bool add_sample(const StoredSample& sample);

    // Strictly as-of rematerialization from immutable SlabStore under C5 batch leases.
    // If ANY present slot fails resolution (expired/unavailable/ID mismatch), returns false
    // with explicit ResolveStatus (EXPIRED_NOT_RETAINED / UNAVAILABLE) — NEVER substitutes
    // today's live context!
    bool rematerialize_as_of(size_t sample_idx,
                             SlabStore& slabs,
                             float out_anchor_z[V4_DIM],
                             float out_slot_vecs[V4_F1_SLOTS][V4_DIM],
                             ResolveStatus& out_status) const;

    // Binary persistence of immutable recipes & accounting metadata.
    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

    const std::vector<StoredSample>& samples() const { return samples_; }
    size_t size() const { return samples_.size(); }
    uint64_t accepted_count() const { return accepted_count_; }
    SampleStoreStats stats() const;
    float group_credit_used(uint32_t independent_group_key) const;
    void clear();

private:
    bool check_finite(const StoredSample& s) const;
    void evict_until_within_budget();

    SampleStoreConfig                  cfg_;
    std::vector<StoredSample>          samples_;
    std::unordered_set<uint64_t>       seen_hashes_;
    std::unordered_map<uint32_t, float> group_credit_;
    uint64_t                           total_bytes_       = 0;
    uint64_t                           descriptor_bytes_  = 0;
    uint64_t                           dep_bytes_         = 0;
    uint64_t                           dedup_rejected_    = 0;
    uint64_t                           credit_capped_     = 0;
    uint64_t                           evictions_         = 0;
    uint64_t                           accepted_count_    = 0;
};

}  // namespace v4
