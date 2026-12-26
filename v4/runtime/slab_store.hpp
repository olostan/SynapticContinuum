#pragma once
// SynapticContinuum V4 — Immutable SoA SlabStore, 128-bit LogicalId allocator,
// C5 batch-epoch SlabReadLease manager, C4 ColdWindowSummary tiering, and R0/R1 retention.

#include "../common/v4_batch_abi.hpp"
#include "../common/v4_geometry.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace v4 {

enum class RetentionPolicy : uint8_t {
    R0_RING       = 0,  // Recent-only ring eviction baseline
    R1_STRATIFIED = 1   // 4-class stratified retention (~10% rare/contradictory optional share)
};

enum class RetentionClass : uint8_t {
    PROTECTED          = 0,
    ORDINARY_OBSERVED  = 1,
    ENDOGENOUS         = 2,
    RARE_CONTRADICTORY = 3
};

// Monotonic 128-bit LogicalId allocator (never wraps or reuses; fresh ns_epoch on fork/restore).
class LogicalIdAllocator {
public:
    explicit LogicalIdAllocator(uint64_t ns_epoch = 1ULL, uint64_t start_seq = 1ULL)
        : ns_epoch_(ns_epoch == 0 ? 1ULL : ns_epoch), next_seq_(start_seq == 0 ? 1ULL : start_seq) {}

    void reset_for_new_epoch(uint64_t new_ns_epoch, uint64_t start_seq = 1ULL) {
        ns_epoch_ = new_ns_epoch == 0 ? (ns_epoch_ + 1ULL) : new_ns_epoch;
        if (ns_epoch_ == 0) ns_epoch_ = 1ULL;
        next_seq_ = start_seq == 0 ? 1ULL : start_seq;
    }

    uint64_t ns_epoch() const { return ns_epoch_; }
    uint64_t next_seq() const { return next_seq_; }

    bool alloc_one(LogicalId& out) {
        if (next_seq_ == UINT64_MAX) return false;  // Never wrap or reuse!
        out = LogicalId{ns_epoch_, next_seq_++};
        return true;
    }

    bool alloc_batch(uint32_t count, LogicalId& first_out) {
        if (count == 0) {
            first_out = LogicalId{0, 0};
            return true;
        }
        if (UINT64_MAX - next_seq_ < static_cast<uint64_t>(count)) {
            return false;  // Overflow forbidden — caller must register fresh ns_epoch
        }
        first_out = LogicalId{ns_epoch_, next_seq_};
        next_seq_ += static_cast<uint64_t>(count);
        return true;
    }

    template <typename Typed>
    bool alloc_typed(Typed& out) {
        LogicalId raw;
        if (!alloc_one(raw)) return false;
        out = Typed(raw);
        return true;
    }

private:
    uint64_t ns_epoch_ = 1ULL;
    uint64_t next_seq_ = 1ULL;
};

struct ExtraParentEntry {
    ActId   parents[V4_EXTRA_PARENTS_MAX];
    uint8_t count = 0;
};

struct SlabHeader {
    uint32_t      slab_id                = V4_NO_SLOT;
    uint64_t      gen                    = 1ULL;
    SlabLifecycle lifecycle              = SlabLifecycle::RECLAIMED;
    uint32_t      valid_len              = 0;
    uint32_t      active_leases          = 0;
    uint64_t      max_public_release_seq = 0;
    uint64_t      created_ms             = 0;
    uint64_t      retired_ms             = 0;
};

struct SlabRecord {
    uint32_t      slab_id   = V4_NO_SLOT;
    uint64_t      gen       = 1ULL;
    SlabLifecycle lifecycle = SlabLifecycle::RECLAIMED;
    uint32_t      valid_len = 0;
    uint32_t      active_leases = 0;
    uint64_t      max_public_release_seq = 0;
    uint64_t      created_ms = 0;
    uint64_t      retired_ms = 0;

    std::vector<ActId>          act_ids;
    std::vector<OccurrenceMeta> meta;
    std::vector<uint16_t>       z_fp16;  // [rows_per_slab * V4_DIM]
};

struct WarmWindowEntry {
    WindowId       window_id;
    ActId          start_act_id;
    ActId          end_act_id;
    GeometryKey    geom_key;
    OccRole        role = OccRole::OBSERVED_REPORT;
    RetentionClass rclass = RetentionClass::ORDINARY_OBSERVED;
    uint32_t       byte_size = 0;
    uint64_t       start_time_ms = 0;
    uint64_t       end_time_ms = 0;
    uint64_t       max_public_release_seq = 0;
    std::vector<uint16_t> z_start_fp16;  // 256D exact FP16
    std::vector<uint16_t> z_end_fp16;    // 256D exact FP16
    std::vector<float>    interior_f32;  // [k * 256] optional exact interior
};

// Materialized warm/cold summary endpoint with explicit SUMMARY provenance (never promoted to EXACT).
struct SummaryEndpointRecord {
    ResolveStatus status                 = ResolveStatus::UNAVAILABLE;
    WindowId      window_id;
    ActId         logical_act_id;
    GeometryKey   geom_key;
    OccRole       role                   = OccRole::OBSERVED_REPORT;
    uint64_t      endpoint_time_ms       = 0;
    uint64_t      max_public_release_seq = 0;
    uint8_t       from_cold              = 0;  // 0 = warm summary, 1 = cold summary
    uint8_t       is_start_endpoint      = 0;
    uint16_t      z_fp16[V4_DIM]{};
    float         z_fp32[V4_DIM]{};
};

struct SummaryStagingRowMeta {
    WindowId      window_id;
    ActId         logical_act_id;
    GeometryKey   geom_key;
    OccRole       role                   = OccRole::OBSERVED_REPORT;
    ResolveStatus provenance             = ResolveStatus::SUMMARY;
    uint8_t       from_cold              = 0;
    uint64_t      endpoint_time_ms       = 0;
    uint64_t      max_public_release_seq = 0;
};

struct SlabStoreConfig {
    uint32_t        n_slabs           = 16;
    uint32_t        rows_per_slab     = 4096;
    uint64_t        max_warm_bytes    = 16ULL * 1024ULL * 1024ULL;
    uint64_t        max_cold_bytes    = 32ULL * 1024ULL * 1024ULL;
    RetentionPolicy retention_policy  = RetentionPolicy::R1_STRATIFIED;
    float           r1_rare_share     = 0.10f;  // ~10% optional slots reserved for rare/contradictory
    uint64_t        initial_ns_epoch  = 1ULL;
    uint32_t        staging_rows_cap  = 0;      // 0 = max(rows_per_slab, 1024)
};

struct SlabStoreStats {
    uint32_t writing_slabs       = 0;
    uint32_t published_slabs     = 0;
    uint32_t retiring_slabs      = 0;
    uint32_t reclaimed_slabs     = 0;
    uint32_t active_leases       = 0;
    uint64_t total_occurrences   = 0;
    uint64_t hot_bytes           = 0;
    uint64_t warm_bytes          = 0;
    uint64_t cold_bytes          = 0;
    uint64_t warm_evictions      = 0;
    uint64_t cold_evictions      = 0;
    uint64_t rare_retained_count = 0;
    uint64_t lease_refusals               = 0;
    uint64_t reclaim_deferred             = 0;
    uint64_t protected_admission_declined = 0;
};

struct LogicalIdHash {
    size_t operator()(const LogicalId& id) const noexcept {
        return static_cast<size_t>(hash_logical_id(id));
    }
};

class SlabStore {
public:
    static constexpr uint32_t kNumSummaryStagingSlabs = 2u;

    explicit SlabStore(const SlabStoreConfig& cfg = SlabStoreConfig{});
    ~SlabStore();
    SlabStore(const SlabStore&) = delete;
    SlabStore& operator=(const SlabStore&) = delete;

    // Producer slab lifecycle
    uint32_t allocate_writing_slab(uint64_t now_ms = 0);
    bool publish_slab(uint32_t slab_id, uint64_t now_ms = 0);
    bool request_retire(uint32_t slab_id, uint64_t now_ms = 0);
    bool try_reclaim(uint32_t slab_id);
    uint32_t reclaim_retired_eligible();

    // Append immutable occurrence into a WRITING slab (or active append slab)
    bool append_occurrence(uint32_t slab_id,
                           const OccurrenceMeta& meta,
                           const float z_fp32[V4_DIM],
                           PhysHint& out_hint,
                           std::string* err = nullptr);

    bool append_occurrence_fp16(uint32_t slab_id,
                                const OccurrenceMeta& meta,
                                const uint16_t z_fp16[V4_DIM],
                                PhysHint& out_hint,
                                std::string* err = nullptr);

    // Extra parent sidecar (<= V4_EXTRA_PARENTS_MAX = 3)
    bool set_extra_parents(ActId act_id, const ActId* parents, uint8_t count);
    bool get_extra_parents(ActId act_id, ExtraParentEntry& out) const;

    // C5 coarse batch-epoch read lease acquire/release (unique slab set once per batch)
    bool acquire_batch_leases(const uint32_t* slab_ids,
                              uint32_t count,
                              std::vector<SlabReadLease>& out_leases);
    void release_batch_leases(const std::vector<SlabReadLease>& leases);

    // Read-only resolution checking logical identity (never trusts hint as identity)
    ResolveStatus resolve_occurrence(ActId expected_id,
                                     const PhysHint& hint,
                                     float out_z_fp32[V4_DIM],
                                     OccurrenceMeta* out_meta = nullptr) const;

    bool lookup_hint(ActId act_id, PhysHint& out_hint) const;
    bool get_slab_header(uint32_t slab_id, SlabHeader& out) const;
    bool reserve_output_span(uint32_t slab_id, uint32_t count, uint32_t& out_offset);
    bool commit_reserved_rows(uint32_t slab_id,
                              uint32_t row_offset,
                              uint32_t count,
                              const OccurrenceMeta* metas,
                              const uint16_t* z_fp16);
    const SlabRecord* get_slab(uint32_t slab_id) const;
    uint32_t n_slabs() const { return cfg_.n_slabs; }
    uint32_t rows_per_slab() const { return cfg_.rows_per_slab; }

    // Warm / Cold tiers with C4 exact endpoint ColdWindowSummary + R0/R1 eviction
    bool store_warm_window(const WarmWindowEntry& entry, const GeometryProfile* geom = nullptr);
    bool get_cold_summary(WindowId id, ColdWindowSummary& out) const;
    void query_cold_catalog(const float query_z[V4_DIM],
                            uint64_t now_ms,
                            uint32_t max_k,
                            std::vector<ColdWindowSummary>& out,
                            const GeometryKey* expected_geom = nullptr) const;
    void query_warm_catalog(const float query_z[V4_DIM],
                            uint64_t now_ms,
                            uint32_t max_k,
                            std::vector<WarmWindowEntry>& out,
                            const GeometryKey* expected_geom = nullptr) const;
    // Batched multi-query catalog search: reads flat quantized endpoint cache ONCE per batch
    // under a single shared_lock and reranks top candidates with exact FP16 dot products.
    void query_cold_catalog_batch(const float* queries_z,
                                  uint32_t n_queries,
                                  uint64_t now_ms,
                                  uint32_t max_k,
                                  std::vector<std::vector<ColdWindowSummary>>& out_per_query,
                                  const GeometryKey* expected_geom = nullptr,
                                  const std::function<void(size_t, const std::function<void(size_t, size_t)>&)>& parallel_chunks = nullptr,
                                  bool exact_fp16_scan = false) const;
    void query_warm_catalog_batch(const float* queries_z,
                                  uint32_t n_queries,
                                  uint64_t now_ms,
                                  uint32_t max_k,
                                  std::vector<std::vector<WarmWindowEntry>>& out_per_query,
                                  const GeometryKey* expected_geom = nullptr,
                                  const std::function<void(size_t, const std::function<void(size_t, size_t)>&)>& parallel_chunks = nullptr) const;

    // Resolve demoted warm or cold summary endpoint with explicit SUMMARY provenance (never EXACT).
    ResolveStatus resolve_summary_endpoint(ActId expected_act_id,
                                           WindowId expected_window_id,
                                           const GeometryKey& expected_geom,
                                           SummaryEndpointRecord& out) const;

    // Bounded read-only per-batch summary staging rows (slab IDs [n_slabs, n_slabs + 1]).
    uint32_t begin_summary_staging(uint32_t staging_slot);
    bool stage_summary_endpoint(uint32_t staging_slot,
                                const SummaryEndpointRecord& rec,
                                PhysHint& out_hint);
    bool get_summary_staging_upload(uint32_t staging_slot,
                                    uint32_t& out_slab_id,
                                    uint64_t& out_gen,
                                    uint32_t& out_valid_len,
                                    const ActId*& out_act_ids,
                                    const uint16_t*& out_z_fp16) const;
    ResolveStatus resolve_slot_for_context(const ContextSlotRef& slot,
                                           const GeometryKey& expected_geom,
                                           float out_z_fp32[V4_DIM],
                                           SummaryStagingRowMeta* out_summary_meta = nullptr) const;
    uint32_t staging_rows_cap() const { return staging_rows_cap_; }

    size_t warm_count() const;
    size_t cold_count() const;
    size_t warm_aux_queue_size() const;
    size_t cold_aux_queue_size() const;

    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

    // Allocator access (fresh epoch on fork/restore)
    LogicalIdAllocator& id_alloc() { return id_alloc_; }
    const LogicalIdAllocator& id_alloc() const { return id_alloc_; }
    void set_retention_policy(RetentionPolicy p) { cfg_.retention_policy = p; }
    RetentionPolicy retention_policy() const { return cfg_.retention_policy; }

    SlabStoreStats stats() const;

    // Build SlabDeviceView for CPU/debug inspection
    void make_host_ptrs(std::vector<uint64_t>& gens,
                        std::vector<uint32_t>& valid_lens,
                        std::vector<ActId>& act_ids,
                        std::vector<uint16_t>& z_fp16) const;

    // Test-only helper for large-history cold catalog scaling benchmarks
    void inject_cold_summary_for_test(const ColdWindowSummary& cs, RetentionClass rclass);

private:
    bool convert_warm_to_cold_locked(const WarmWindowEntry& w, const GeometryProfile* geom);
    void enforce_warm_budget_locked(const GeometryProfile* geom);
    void enforce_cold_budget_locked();

    SlabStoreConfig    cfg_;
    LogicalIdAllocator id_alloc_;
    mutable std::shared_mutex mu_;

    std::vector<SlabRecord> slabs_;
    uint64_t next_lease_id_ = 1ULL;
    uint64_t total_occurrences_ = 0ULL;
    uint64_t lease_refusals_ = 0ULL;
    uint64_t reclaim_deferred_ = 0ULL;
    uint64_t protected_declined_ = 0ULL;
    uint64_t warm_bytes_ = 0ULL;
    uint64_t cold_bytes_ = 0ULL;
    uint64_t warm_evictions_ = 0ULL;
    uint64_t cold_evictions_ = 0ULL;

    std::unordered_map<LogicalId, PhysHint, LogicalIdHash>         act_index_;
    std::unordered_map<LogicalId, ExtraParentEntry, LogicalIdHash> extra_parents_;
    std::deque<LogicalId>                                          expired_ids_;  // bounded ring

    void rebuild_warm_caches_locked();
    void rebuild_cold_caches_locked();
    size_t pick_warm_victim_locked();
    size_t pick_cold_victim_locked();

    struct RetListHandles {
        std::list<uint64_t>::iterator all_it;
        std::list<uint64_t>::iterator cls_it;
        uint8_t                       cls_kind = 0u;  // 0=protected/none, 1=normal, 2=rare
    };
    uint64_t                                                       next_warm_seq_     = 1ULL;
    uint64_t                                                       next_cold_seq_     = 1ULL;
    size_t                                                         warm_opt_cnt_      = 0u;
    size_t                                                         warm_rare_cnt_     = 0u;
    size_t                                                         cold_opt_cnt_      = 0u;
    size_t                                                         cold_rare_cnt_     = 0u;
    std::vector<WarmWindowEntry>                                   warm_entries_;
    std::vector<uint64_t>                                          warm_seqs_;        // logical insertion order
    std::vector<RetListHandles>                                    warm_handles_;     // O(1) exact list handles
    std::unordered_map<uint64_t, size_t>                           warm_seq_to_idx_;
    std::list<uint64_t>                                            warm_all_list_;
    std::list<uint64_t>                                            warm_normal_list_;
    std::list<uint64_t>                                            warm_rare_list_;
    std::vector<int8_t>                                            warm_z_start_q8_;  // [N_warm * V4_DIM]
    std::vector<int8_t>                                            warm_z_end_q8_;    // [N_warm * V4_DIM]
    std::unordered_map<LogicalId, size_t, LogicalIdHash>           warm_act_index_;   // act_id/window_id -> newest idx
    std::vector<ColdWindowSummary>                                 cold_summaries_;
    std::vector<RetentionClass>                                    cold_classes_;
    std::vector<uint64_t>                                          cold_seqs_;        // logical insertion order
    std::vector<RetListHandles>                                    cold_handles_;     // O(1) exact list handles
    std::unordered_map<uint64_t, size_t>                           cold_seq_to_idx_;
    std::list<uint64_t>                                            cold_all_list_;
    std::list<uint64_t>                                            cold_normal_list_;
    std::list<uint64_t>                                            cold_rare_list_;
    std::vector<uint8_t>                                           cold_exact_flags_; // [N_cold] compact SoA
    std::vector<GeometryKey>                                       cold_geom_keys_;   // [N_cold] compact SoA
    std::vector<int8_t>                                            cold_z_start_q8_;  // [N_cold * V4_DIM]
    std::vector<int8_t>                                            cold_z_end_q8_;    // [N_cold * V4_DIM]
    mutable std::atomic<size_t>                                    cold_rot_cursor_{0u}; // Deep-cold scan cursor
    // PI Advisory (Wave 4): Multi-query diverse, lock-free chunked async deep-memory discovery!
    // Stores logical cold_seq values (immune to swap-pop physical reordering or eviction).
    static constexpr uint32_t                                      kAsyncQueryRing = 8u;
    mutable std::mutex                                             async_disc_mu_;
    mutable std::condition_variable                                async_disc_cv_;
    mutable bool                                                   async_disc_stop_    = false;
    mutable bool                                                   async_disc_started_ = false;
    mutable uint64_t                                               async_query_epoch_  = 0ULL;
    mutable int8_t                                                 async_query_ring_[kAsyncQueryRing][V4_DIM]{};
    mutable uint32_t                                               async_query_ring_count_ = 0u;
    mutable uint32_t                                               async_query_ring_head_  = 0u;
    mutable uint32_t                                               async_worker_q_cursor_  = 0u;
    mutable std::atomic<uint32_t>                                  async_batch_q_rot_{0u};
    mutable GeometryKey                                            async_query_geom_{};
    mutable bool                                                   async_query_has_geom_ = false;
    mutable std::vector<uint64_t>                                  async_warm_pool_;   // bounded <= 256 cold_seqs
    mutable std::thread                                            deep_disc_thread_;
    void ensure_deep_disc_started() const;
    void deep_disc_worker_loop() const;
    std::unordered_map<LogicalId, size_t, LogicalIdHash>           cold_index_;
    std::unordered_map<LogicalId, size_t, LogicalIdHash>           cold_act_index_;   // act_id -> newest idx

    struct SummaryStagingSlab {
        uint32_t                           slab_id       = V4_NO_SLOT;
        uint64_t                           gen           = 1ULL;
        uint32_t                           valid_len     = 0;
        uint32_t                           active_leases = 0;
        bool                               published     = false;
        std::vector<ActId>                 act_ids;
        std::vector<uint16_t>              z_fp16;
        std::vector<SummaryStagingRowMeta> meta;
    };
    mutable std::shared_mutex staging_mu_;
    uint32_t           staging_rows_cap_ = 1024u;
    SummaryStagingSlab staging_slabs_[kNumSummaryStagingSlabs];
};

}  // namespace v4
