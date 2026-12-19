#pragma once
// SynapticContinuum V4 — Backend interface (CPU oracle, CUDA, Metal).
// Zero external dependencies; clean virtual ABI for S0–S5.

#include "../common/v4_batch_abi.hpp"
#include "../common/v4_geometry.hpp"

#include <cstdint>
#include <string>

namespace v4 {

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
};

}  // namespace v4
