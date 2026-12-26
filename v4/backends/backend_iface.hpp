#pragma once
// SynapticContinuum V4 — Backend interface (CPU oracle, CUDA, Metal).
// Zero external dependencies; clean virtual ABI for S0–S5.

#include "../common/v4_batch_abi.hpp"
#include "../common/v4_sig_device.hpp"
#include "../common/v4_geometry.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace v4 {

// Exact 12-bucket batch-size histogram edges agreed across gpu-d, laws-b, obs-e:
// [1, 2..4, 5..8, 9..16, 17..32, 33..64, 65..128, 129..256, 257..512, 513..1024, 1025..4096, >4096]
constexpr uint32_t kBatchHistBuckets = 12u;

inline uint32_t v4_batch_hist_bucket(uint32_t n) {
    if (n <= 1u)    return 0u;
    if (n <= 4u)    return 1u;
    if (n <= 8u)    return 2u;
    if (n <= 16u)   return 3u;
    if (n <= 32u)   return 4u;
    if (n <= 64u)   return 5u;
    if (n <= 128u)  return 6u;
    if (n <= 256u)  return 7u;
    if (n <= 512u)  return 8u;
    if (n <= 1024u) return 9u;
    if (n <= 4096u) return 10u;
    return 11u;
}

// Additive, observer-neutral backend telemetry snapshot (zero extra sync barriers).
// Keeps common/v4_batch_abi.hpp untouched.
struct BackendTelemetry {
    // Counts (cumulative)
    uint64_t submitted_items          = 0;
    uint64_t evaluated_candidates     = 0;
    uint64_t emitted_primary          = 0;
    uint64_t emitted_alt              = 0;
    uint64_t discarded_nonfinite      = 0;
    uint64_t discarded_stale          = 0;
    uint64_t parked_items             = 0;

    // Batch & inflight overlap
    uint64_t batches_submitted        = 0;
    uint64_t batches_completed        = 0;
    uint32_t batches_inflight_max     = 0;
    uint64_t overlap_batches          = 0;
    uint64_t batch_size_hist[kBatchHistBuckets]{};

    // Stage timings (cumulative ms)
    double   host_prep_ms             = 0.0;
    double   h2d_ms                   = 0.0;
    double   kernel_ms                = 0.0;
    double   d2h_ms                   = 0.0;
    double   poll_wait_ms             = 0.0;
    double   slab_upload_ms           = 0.0;
    double   model_upload_ms          = 0.0;

    // Transfer bytes (cumulative)
    uint64_t h2d_bytes                = 0;
    uint64_t h2d_bytes_raw_equiv      = 0;
    uint64_t d2h_bytes                = 0;
    uint64_t slab_upload_bytes        = 0;
    uint64_t model_upload_bytes       = 0;
    uint64_t proj32_upload_bytes      = 0;

    // Async poll stats
    uint64_t poll_calls               = 0;
    uint64_t poll_not_ready           = 0;

    // Resource & occupancy snapshot
    uint64_t alloc_bytes              = 0;
    uint64_t lease_cap_bytes          = 0;
    uint64_t vram_free_bytes          = 0;
    uint64_t vram_total_bytes         = 0;
    float    occupancy_est            = 0.0f;
    uint32_t regs_per_thread          = 0;
    uint32_t local_spill_bytes        = 0;
};

struct AsyncBatchHandle {
    uint64_t ticket_id = 0;
    uint32_t slot      = 0;
    bool     valid     = false;
};

struct DeviceMetrics {
    std::string backend_name;
    std::string device_name;
    uint64_t    vram_total_bytes     = 0;
    uint64_t    vram_free_bytes      = 0;
    uint64_t    vram_allocated_bytes = 0;
    uint64_t    lease_cap_bytes      = 0;
    bool        unified_memory       = false;
    uint32_t    max_model_slots      = 0;
    uint32_t    max_slabs            = 0;
    uint32_t    rows_per_slab        = 0;
};

struct BackendInitConfig {
    int      device_index     = 0;
    uint32_t n_slabs          = 16;
    uint32_t rows_per_slab    = 4096;
    uint32_t max_model_slots  = 8;
    uint32_t max_batch_items  = 256;
    uint64_t lease_cap_bytes  = 0;      // 0 = backend dynamic safe default
    uint64_t headroom_bytes   = 384ULL * 1024ULL * 1024ULL;  // >= 384 MiB safety margin
};

class IBatchBackend {
public:
    virtual ~IBatchBackend() = default;

    virtual const char* name() const = 0;

    virtual bool init(const BackendInitConfig& cfg, std::string* err = nullptr) = 0;
    virtual void shutdown() = 0;

    virtual bool upload_slab_meta_and_rows(uint32_t slab_id,
                                           uint64_t gen,
                                           uint32_t valid_len,
                                           uint32_t row_offset,
                                           uint32_t row_count,
                                           const ActId* act_ids,
                                           const uint16_t* z_fp16,
                                           std::string* err = nullptr) = 0;

    virtual bool upload_model(uint32_t model_slot_idx,
                              const ModelWeightsPacket& weights,
                              std::string* err = nullptr) = 0;

    virtual bool upload_proj32(const GeometryProfile& geom,
                               std::string* err = nullptr) = 0;

    virtual bool execute_batch(const PreparedWorkQueueDescriptor& desc,
                               const PreparedContextItem* items,
                               const SlabReadLease* leases,
                               uint32_t lease_count,
                               BatchOutputItem* out_items,
                               BatchProfileStats* stats,
                               std::string* err = nullptr) = 0;

    virtual DeviceMetrics query_device_metrics() const = 0;

    // Optional observer-neutral cumulative telemetry (zero extra GPU sync barriers).
    virtual BackendTelemetry query_telemetry() const { return BackendTelemetry{}; }
    virtual void reset_telemetry() {}

    // Wave 5: Optional versioned device-resident batched GPU SignificanceField evaluation!
    // Uploads unchanged matrices ZERO times per batch (eventual consistency via bank_version).
    virtual bool supports_device_sig() const { return false; }
    virtual bool sync_sig_bank_snapshot(const DeviceSigBankSnapshot& /*snap*/, std::string* /*err*/ = nullptr) {
        return false;
    }
    virtual bool eval_sig_batch_device(const float* /*z_heads_host*/,
                                       uint32_t /*count*/,
                                       bool /*in_silence*/,
                                       DeviceSigQueryResult* /*out_host*/,
                                       std::string* /*err*/ = nullptr) {
        return false;
    }

    virtual bool download_slab_rows(uint32_t slab_id,
                                    uint32_t row_offset,
                                    uint32_t row_count,
                                    ActId* out_act_ids,
                                    uint16_t* out_z_fp16,
                                    std::string* err = nullptr) = 0;

    // Optional async batch submission API (default 2-slot synchronous fallback via execute_batch).
    virtual bool submit_batch_async(const PreparedWorkQueueDescriptor& desc,
                                    const PreparedContextItem* items,
                                    const SlabReadLease* leases,
                                    uint32_t lease_count,
                                    AsyncBatchHandle& out_handle,
                                    std::string* err = nullptr) {
        const uint32_t slot = static_cast<uint32_t>(sync_next_slot_ & 1u);
        sync_next_slot_ ^= 1u;
        PendingSlot& ps = sync_slots_[slot];
        ps.items.assign(desc.ready_count, BatchOutputItem{});
        ps.stats = BatchProfileStats{};
        bool ok = execute_batch(desc, items, leases, lease_count,
                                desc.ready_count ? ps.items.data() : nullptr,
                                &ps.stats, err);
        if (!ok) {
            out_handle = AsyncBatchHandle{};
            ps.items.clear();
            ps.valid = false;
            ps.ticket_id = 0u;
            return false;
        }
        ps.ticket_id = ++sync_ticket_seq_;
        ps.valid = true;
        out_handle.ticket_id = ps.ticket_id;
        out_handle.slot = slot;
        out_handle.valid = true;
        return true;
    }

    virtual bool poll_batch_async(const AsyncBatchHandle& handle,
                                  bool& out_done,
                                  BatchOutputItem* out_items,
                                  BatchProfileStats* stats,
                                  std::string* err = nullptr) {
        if (!handle.valid || handle.slot >= 2u) {
            out_done = false;
            if (err) *err = "invalid AsyncBatchHandle";
            return false;
        }
        PendingSlot& ps = sync_slots_[handle.slot];
        if (!ps.valid || ps.ticket_id != handle.ticket_id) {
            out_done = false;
            if (err) *err = "invalid or already consumed AsyncBatchHandle";
            return false;
        }
        out_done = true;
        if (out_items && !ps.items.empty()) {
            std::memcpy(out_items, ps.items.data(),
                        ps.items.size() * sizeof(BatchOutputItem));
        }
        if (stats) *stats = ps.stats;
        ps.items.clear();
        ps.valid = false;
        ps.ticket_id = 0u;
        return true;
    }

    virtual bool wait_batch_async(const AsyncBatchHandle& handle,
                                  BatchOutputItem* out_items,
                                  BatchProfileStats* stats,
                                  std::string* err = nullptr) {
        bool done = false;
        return poll_batch_async(handle, done, out_items, stats, err) && done;
    }

private:
    struct PendingSlot {
        uint64_t                     ticket_id = 0;
        bool                         valid     = false;
        std::vector<BatchOutputItem> items;
        BatchProfileStats            stats{};
    };
    uint64_t    sync_ticket_seq_ = 0;
    uint32_t    sync_next_slot_  = 0;
    PendingSlot sync_slots_[2];
};

}  // namespace v4
