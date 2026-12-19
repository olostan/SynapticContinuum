// SynapticContinuum V4 — CUDA Batch Backend Host Runtime (sm_86).
// Uses cudaHostAlloc pinned staging buffers for batch H2D/D2H transfers,
// dynamic cudaMemGetInfo clamping (>= 512 MiB headroom, <= 6 GiB default cap),
// and a dedicated CUDA stream with per-stage CUDA events.

#include "cuda_backend.hpp"
#include "cuda_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

namespace v4 {
namespace {

constexpr uint64_t kMinHeadroomBytes   = 512ULL * 1024ULL * 1024ULL;        // 512 MiB
constexpr uint64_t kDefaultMaxLeaseCap = 6ULL * 1024ULL * 1024ULL * 1024ULL; // 6 GiB

static inline bool cuda_ok(cudaError_t e, const char* what, std::string* err) {
    if (e == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

class CudaBatchBackend final : public IBatchBackend {
public:
    ~CudaBatchBackend() override { shutdown(); }

    const char* name() const override { return "cuda"; }

    bool init(const BackendInitConfig& cfg, std::string* err) override {
        shutdown();
        if (!cuda_ok(cudaSetDevice(cfg.device_index), "cudaSetDevice", err)) return false;

        cudaDeviceProp prop{};
        if (!cuda_ok(cudaGetDeviceProperties(&prop, cfg.device_index), "cudaGetDeviceProperties", err)) return false;
        device_index_ = cfg.device_index;
        device_name_  = prop.name;

        size_t free_b = 0, total_b = 0;
        if (!cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;

        const uint64_t headroom = std::max<uint64_t>(cfg.headroom_bytes, kMinHeadroomBytes);
        const uint64_t avail_after_headroom = (free_b > headroom) ? (free_b - headroom) : 0ULL;
        const uint64_t requested_cap = (cfg.lease_cap_bytes > 0) ? cfg.lease_cap_bytes : kDefaultMaxLeaseCap;
        lease_cap_bytes_  = std::min<uint64_t>(std::min<uint64_t>(requested_cap, kDefaultMaxLeaseCap),
                                               avail_after_headroom);
        vram_total_bytes_ = static_cast<uint64_t>(total_b);

        const uint64_t total_rows = static_cast<uint64_t>(cfg.n_slabs) * cfg.rows_per_slab;
        const uint64_t need_bytes =
            static_cast<uint64_t>(cfg.n_slabs) * (sizeof(uint64_t) + sizeof(uint32_t)) +
            total_rows * (sizeof(ActId) + static_cast<uint64_t>(V4_DIM) * sizeof(uint16_t)) +
            static_cast<uint64_t>(cfg.max_model_slots) * sizeof(ModelWeightsPacket) +
            static_cast<uint64_t>(V4_PROJ32_DIM * V4_DIM + V4_Q16_DIM * V4_DIM) * sizeof(float) +
            static_cast<uint64_t>(cfg.max_batch_items) * (sizeof(PreparedContextItem) + sizeof(BatchOutputItem));

        if (need_bytes > lease_cap_bytes_) {
            if (err) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "CUDA VRAM lease exceeded: need %.2f MiB > cap %.2f MiB (free %.2f MiB, headroom %.2f MiB)",
                              need_bytes / 1048576.0, lease_cap_bytes_ / 1048576.0,
                              free_b / 1048576.0, headroom / 1048576.0);
                *err = buf;
            }
            return false;
        }

        if (!cuda_ok(cudaStreamCreate(&stream_), "cudaStreamCreate", err)) return false;
        if (!cuda_ok(cudaEventCreate(&ev_start_), "cudaEventCreate(start)", err)) return false;
        if (!cuda_ok(cudaEventCreate(&ev_h2d_), "cudaEventCreate(h2d)", err)) return false;
        if (!cuda_ok(cudaEventCreate(&ev_kern_), "cudaEventCreate(kern)", err)) return false;
        if (!cuda_ok(cudaEventCreate(&ev_d2h_), "cudaEventCreate(d2h)", err)) return false;

        n_slabs_         = cfg.n_slabs;
        rows_per_slab_   = cfg.rows_per_slab;
        max_model_slots_ = cfg.max_model_slots;
        max_batch_items_ = cfg.max_batch_items;

        if (!alloc_dev(&d_slab_gen_, n_slabs_, "d_slab_gen", err)) return false;
        if (!alloc_dev(&d_slab_valid_len_, n_slabs_, "d_slab_valid_len", err)) return false;
        if (!alloc_dev(&d_slab_act_ids_, total_rows, "d_slab_act_ids", err)) return false;
        if (!alloc_dev(&d_slab_z_fp16_, total_rows * V4_DIM, "d_slab_z_fp16", err)) return false;
        if (max_model_slots_ > 0 && !alloc_dev(&d_models_, max_model_slots_, "d_models", err)) return false;
        if (!alloc_dev(&d_proj32_, V4_PROJ32_DIM * V4_DIM, "d_proj32", err)) return false;
        if (!alloc_dev(&d_q16_, V4_Q16_DIM * V4_DIM, "d_q16", err)) return false;
        if (max_batch_items_ > 0) {
            if (!alloc_dev(&d_items_, max_batch_items_, "d_items", err)) return false;
            if (!alloc_dev(&d_out_items_, max_batch_items_, "d_out_items", err)) return false;
            if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_items_pinned_),
                                       static_cast<size_t>(max_batch_items_) * sizeof(PreparedContextItem),
                                       cudaHostAllocDefault), "cudaHostAlloc(items)", err)) return false;
            if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_out_pinned_),
                                       static_cast<size_t>(max_batch_items_) * sizeof(BatchOutputItem),
                                       cudaHostAllocDefault), "cudaHostAlloc(out_items)", err)) return false;
        }

        if (!cuda_ok(cudaMemsetAsync(d_slab_gen_, 0, n_slabs_ * sizeof(uint64_t), stream_), "memset gen", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_slab_valid_len_, 0, n_slabs_ * sizeof(uint32_t), stream_), "memset valid_len", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_proj32_, 0, V4_PROJ32_DIM * V4_DIM * sizeof(float), stream_), "memset proj32", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_q16_, 0, V4_Q16_DIM * V4_DIM * sizeof(float), stream_), "memset q16", err)) return false;
        if (!cuda_ok(cudaStreamSynchronize(stream_), "init sync", err)) return false;

        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, cuda_detail::v4_batch_kernel) == cudaSuccess) {
            regs_per_thread_   = static_cast<uint32_t>(attr.numRegs);
            local_spill_bytes_ = static_cast<uint32_t>(attr.localSizeBytes);
            int max_blocks = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_blocks, cuda_detail::v4_batch_kernel, cuda_detail::kBlockThreads, 0) == cudaSuccess) {
                const int max_threads_sm = prop.maxThreadsPerMultiProcessor;
                occupancy_est_ = (max_threads_sm > 0)
                                     ? static_cast<float>(max_blocks * cuda_detail::kBlockThreads) /
                                           static_cast<float>(max_threads_sm)
                                     : 0.0f;
            }
        }
        initialized_ = true;
        return true;
    }

    void shutdown() override {
        if (stream_) {
            cudaSetDevice(device_index_);
            cudaStreamSynchronize(stream_);
        }
        free_dev(d_slab_gen_);
        free_dev(d_slab_valid_len_);
        free_dev(d_slab_act_ids_);
        free_dev(d_slab_z_fp16_);
        free_dev(d_models_);
        free_dev(d_proj32_);
        free_dev(d_q16_);
        free_dev(d_items_);
        free_dev(d_out_items_);
        if (h_items_pinned_) { cudaFreeHost(h_items_pinned_); h_items_pinned_ = nullptr; }
        if (h_out_pinned_)   { cudaFreeHost(h_out_pinned_);   h_out_pinned_   = nullptr; }
        if (ev_start_) { cudaEventDestroy(ev_start_); ev_start_ = nullptr; }
        if (ev_h2d_)   { cudaEventDestroy(ev_h2d_);   ev_h2d_   = nullptr; }
        if (ev_kern_)  { cudaEventDestroy(ev_kern_);  ev_kern_  = nullptr; }
        if (ev_d2h_)   { cudaEventDestroy(ev_d2h_);   ev_d2h_   = nullptr; }
        if (stream_)   { cudaStreamDestroy(stream_);  stream_   = nullptr; }
        vram_allocated_bytes_ = 0;
        n_slabs_ = rows_per_slab_ = max_model_slots_ = max_batch_items_ = 0;
        initialized_ = false;
    }

    bool upload_slab_meta_and_rows(uint32_t slab_id, uint64_t gen, uint32_t valid_len,
                                   uint32_t row_offset, uint32_t row_count,
                                   const ActId* act_ids, const uint16_t* z_fp16,
                                   std::string* err) override {
        if (!initialized_ || slab_id >= n_slabs_) {
            if (err) *err = "invalid slab_id or uninitialized CUDA backend";
            return false;
        }
        if (static_cast<uint64_t>(row_offset) + row_count > rows_per_slab_) {
            if (err) *err = "slab upload out of bounds";
            return false;
        }
        if (!cuda_ok(cudaMemcpyAsync(d_slab_gen_ + slab_id, &gen, sizeof(gen), cudaMemcpyHostToDevice, stream_), "upload gen", err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(d_slab_valid_len_ + slab_id, &valid_len, sizeof(valid_len), cudaMemcpyHostToDevice, stream_), "upload valid_len", err)) return false;
        if (row_count > 0 && act_ids) {
            const size_t off = static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset;
            if (!cuda_ok(cudaMemcpyAsync(d_slab_act_ids_ + off, act_ids, row_count * sizeof(ActId), cudaMemcpyHostToDevice, stream_), "upload act_ids", err)) return false;
        }
        if (row_count > 0 && z_fp16) {
            const size_t off = (static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset) * V4_DIM;
            if (!cuda_ok(cudaMemcpyAsync(d_slab_z_fp16_ + off, z_fp16, static_cast<size_t>(row_count) * V4_DIM * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_), "upload z_fp16", err)) return false;
        }
        return cuda_ok(cudaStreamSynchronize(stream_), "upload_slab sync", err);
    }

    bool upload_model(uint32_t model_slot_idx, const ModelWeightsPacket& weights, std::string* err) override {
        if (!initialized_ || model_slot_idx >= max_model_slots_) {
            if (err) *err = "invalid model_slot_idx or uninitialized CUDA backend";
            return false;
        }
        if (!cuda_ok(cudaMemcpyAsync(d_models_ + model_slot_idx, &weights, sizeof(weights), cudaMemcpyHostToDevice, stream_), "upload model", err)) return false;
        return cuda_ok(cudaStreamSynchronize(stream_), "upload_model sync", err);
    }

    bool upload_proj32(const GeometryProfile& geom, std::string* err) override {
        if (!initialized_) {
            if (err) *err = "uninitialized CUDA backend";
            return false;
        }
        if (!geom.validate(err)) return false;
        proj32_is_identity_scaled_ = (geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED) ? 1u : 0u;
        if (!cuda_ok(cudaMemcpyAsync(d_proj32_, geom.proj32_mat, sizeof(geom.proj32_mat), cudaMemcpyHostToDevice, stream_), "upload proj32", err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(d_q16_, geom.q16_mat, sizeof(geom.q16_mat), cudaMemcpyHostToDevice, stream_), "upload q16", err)) return false;
        return cuda_ok(cudaStreamSynchronize(stream_), "upload_proj32 sync", err);
    }

    bool execute_batch(const PreparedWorkQueueDescriptor& desc,
                       const PreparedContextItem* items,
                       const SlabReadLease* /*leases*/,
                       uint32_t /*lease_count*/,
                       BatchOutputItem* out_items,
                       BatchProfileStats* stats,
                       std::string* err) override {
        if (!initialized_) {
            if (err) *err = "uninitialized CUDA backend";
            return false;
        }
        if (desc.ready_count == 0u) {
            if (stats) *stats = BatchProfileStats{};
            return true;
        }
        if (desc.ready_count > max_batch_items_) {
            if (err) *err = "ready_count exceeds max_batch_items";
            return false;
        }

        const size_t h2d_bytes = static_cast<size_t>(desc.ready_count) * sizeof(PreparedContextItem);
        const size_t d2h_bytes = static_cast<size_t>(desc.ready_count) * sizeof(BatchOutputItem);

        // Stage through pinned host memory for true async DMA H2D/D2H
        std::memcpy(h_items_pinned_, items, h2d_bytes);

        cudaEventRecord(ev_start_, stream_);
        if (!cuda_ok(cudaMemcpyAsync(d_items_, h_items_pinned_, h2d_bytes, cudaMemcpyHostToDevice, stream_), "H2D items", err)) return false;
        cudaEventRecord(ev_h2d_, stream_);

        SlabDeviceView view{};
        view.n_slabs        = n_slabs_;
        view.rows_per_slab  = rows_per_slab_;
        view.slab_gen       = d_slab_gen_;
        view.slab_valid_len = d_slab_valid_len_;
        view.slab_act_ids   = d_slab_act_ids_;
        view.slab_z_fp16    = d_slab_z_fp16_;

        cuda_detail::v4_batch_kernel<<<desc.ready_count, cuda_detail::kBlockThreads, 0, stream_>>>(
            desc, view, d_slab_act_ids_, d_slab_z_fp16_,
            d_items_, d_models_, max_model_slots_,
            d_proj32_, proj32_is_identity_scaled_, d_q16_, d_out_items_);
        if (!cuda_ok(cudaGetLastError(), "v4_batch_kernel launch", err)) return false;
        cudaEventRecord(ev_kern_, stream_);

        if (!cuda_ok(cudaMemcpyAsync(h_out_pinned_, d_out_items_, d2h_bytes, cudaMemcpyDeviceToHost, stream_), "D2H out_items", err)) return false;
        cudaEventRecord(ev_d2h_, stream_);
        if (!cuda_ok(cudaEventSynchronize(ev_d2h_), "execute_batch sync", err)) return false;

        std::memcpy(out_items, h_out_pinned_, d2h_bytes);

        if (stats) {
            *stats = BatchProfileStats{};
            float h2d_ms = 0.0f, kern_ms = 0.0f, d2h_ms = 0.0f, tot_ms = 0.0f;
            cudaEventElapsedTime(&h2d_ms, ev_start_, ev_h2d_);
            cudaEventElapsedTime(&kern_ms, ev_h2d_, ev_kern_);
            cudaEventElapsedTime(&d2h_ms, ev_kern_, ev_d2h_);
            cudaEventElapsedTime(&tot_ms, ev_start_, ev_d2h_);
            stats->stage_upload_ms      = h2d_ms;
            stats->stage_compute_ms     = kern_ms;
            stats->stage_publish_ms     = d2h_ms;
            stats->total_ms             = tot_ms;
            stats->bytes_h2d            = h2d_bytes;
            stats->bytes_d2h            = d2h_bytes;
            stats->occupancy_est        = occupancy_est_;
            stats->registers_per_thread = regs_per_thread_;
            stats->local_spill_bytes    = local_spill_bytes_;
            stats->vram_allocated_bytes = vram_allocated_bytes_;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                stats->vram_free_bytes = static_cast<uint64_t>(free_b);
            }
            for (uint32_t i = 0; i < desc.ready_count; ++i) {
                stats->stale_hint_misses += out_items[i].stale_hint_misses;
                if (out_items[i].nonfinite_rejected) ++stats->nonfinite_rejects;
                if (out_items[i].emitted_primary) {
                    ++stats->useful_candidates;
                    if (!desc.shadow_only) ++stats->committed_occurrences;
                }
                if (out_items[i].emitted_alt) {
                    ++stats->useful_candidates;
                    if (!desc.shadow_only) ++stats->committed_occurrences;
                }
            }
        }
        return true;
    }

    DeviceMetrics query_device_metrics() const override {
        DeviceMetrics m;
        m.backend_name         = "cuda";
        m.device_name          = device_name_;
        m.vram_total_bytes     = vram_total_bytes_;
        m.vram_allocated_bytes = vram_allocated_bytes_;
        m.lease_cap_bytes      = lease_cap_bytes_;
        m.unified_memory       = false;
        m.max_model_slots      = max_model_slots_;
        m.max_slabs            = n_slabs_;
        m.rows_per_slab        = rows_per_slab_;
        if (initialized_) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                m.vram_free_bytes  = static_cast<uint64_t>(free_b);
                m.vram_total_bytes = static_cast<uint64_t>(total_b);
            }
        }
        return m;
    }

    bool download_slab_rows(uint32_t slab_id, uint32_t row_offset, uint32_t row_count,
                            ActId* out_act_ids, uint16_t* out_z_fp16,
                            std::string* err) override {
        if (!initialized_ || slab_id >= n_slabs_) {
            if (err) *err = "invalid slab_id or uninitialized CUDA backend";
            return false;
        }
        if (static_cast<uint64_t>(row_offset) + row_count > rows_per_slab_) {
            if (err) *err = "slab download out of bounds";
            return false;
        }
        if (row_count > 0 && out_act_ids) {
            const size_t off = static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset;
            if (!cuda_ok(cudaMemcpyAsync(out_act_ids, d_slab_act_ids_ + off, row_count * sizeof(ActId), cudaMemcpyDeviceToHost, stream_), "download act_ids", err)) return false;
        }
        if (row_count > 0 && out_z_fp16) {
            const size_t off = (static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset) * V4_DIM;
            if (!cuda_ok(cudaMemcpyAsync(out_z_fp16, d_slab_z_fp16_ + off, static_cast<size_t>(row_count) * V4_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_), "download z_fp16", err)) return false;
        }
        return cuda_ok(cudaStreamSynchronize(stream_), "download_slab sync", err);
    }

private:
    template <typename T>
    bool alloc_dev(T** ptr, size_t count, const char* what, std::string* err) {
        if (count == 0) { *ptr = nullptr; return true; }
        const size_t bytes = count * sizeof(T);
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), what, err)) return false;
        vram_allocated_bytes_ += bytes;
        return true;
    }

    template <typename T>
    static void free_dev(T*& ptr) {
        if (ptr) { cudaFree(ptr); ptr = nullptr; }
    }

    bool         initialized_ = false;
    int          device_index_ = 0;
    std::string  device_name_;
    uint32_t     n_slabs_ = 0;
    uint32_t     rows_per_slab_ = 0;
    uint32_t     max_model_slots_ = 0;
    uint32_t     max_batch_items_ = 0;
    uint8_t      proj32_is_identity_scaled_ = 1;
    uint64_t     vram_total_bytes_ = 0;
    uint64_t     vram_allocated_bytes_ = 0;
    uint64_t     lease_cap_bytes_ = 0;
    uint32_t     regs_per_thread_ = 0;
    uint32_t     local_spill_bytes_ = 0;
    float        occupancy_est_ = 0.0f;

    cudaStream_t stream_   = nullptr;
    cudaEvent_t  ev_start_ = nullptr;
    cudaEvent_t  ev_h2d_   = nullptr;
    cudaEvent_t  ev_kern_  = nullptr;
    cudaEvent_t  ev_d2h_   = nullptr;

    uint64_t*            d_slab_gen_       = nullptr;
    uint32_t*            d_slab_valid_len_ = nullptr;
    ActId*               d_slab_act_ids_   = nullptr;
    uint16_t*            d_slab_z_fp16_    = nullptr;
    ModelWeightsPacket*  d_models_         = nullptr;
    float*               d_proj32_         = nullptr;
    float*               d_q16_            = nullptr;
    PreparedContextItem* d_items_          = nullptr;
    BatchOutputItem*     d_out_items_      = nullptr;

    PreparedContextItem* h_items_pinned_   = nullptr;
    BatchOutputItem*     h_out_pinned_     = nullptr;
};

}  // namespace

std::unique_ptr<IBatchBackend> create_cuda_backend() {
    return std::unique_ptr<IBatchBackend>(new CudaBatchBackend());
}

}  // namespace v4
