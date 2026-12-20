#pragma once
// SynapticContinuum V4 — Backend interface (CPU oracle, CUDA, Metal).
// Zero external dependencies; clean virtual ABI for S0–S5.

#include "../common/v4_batch_abi.hpp"
#include "../common/v4_geometry.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace v4 {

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
