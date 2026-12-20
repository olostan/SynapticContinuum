// SynapticContinuum V4 — CUDA Batch Backend Host Runtime (sm_86).
// Double-buffered pinned async staging (2 slots) + dual streams
// (`stream_upload_` for slab/model/proj32 + `stream_compute_` for kernels),
// ordered by `ev_upload_done_` + `cudaStreamWaitEvent` (zero per-delta blocking
// `cudaStreamSynchronize`). Dynamic `cudaMemGetInfo` clamping (>= 512 MiB
// headroom, <= 6 GiB default cap).

#include "cuda_backend.hpp"
#include "cuda_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

namespace v4 {
namespace {

constexpr uint64_t kMinHeadroomBytes   = 512ULL * 1024ULL * 1024ULL;        // 512 MiB
constexpr uint64_t kDefaultMaxLeaseCap = 6ULL * 1024ULL * 1024ULL * 1024ULL; // 6 GiB
constexpr uint32_t kNumAsyncSlots      = 2u;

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
            static_cast<uint64_t>(kNumAsyncSlots) * static_cast<uint64_t>(cfg.max_batch_items) *
                (sizeof(PreparedContextItem) + sizeof(BatchOutputItem));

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

        if (!cuda_ok(cudaStreamCreateWithFlags(&stream_upload_, cudaStreamNonBlocking), "create stream_upload", err)) return false;
        if (!cuda_ok(cudaStreamCreateWithFlags(&stream_compute_, cudaStreamNonBlocking), "create stream_compute", err)) return false;
        if (!cuda_ok(cudaEventCreateWithFlags(&ev_upload_done_, cudaEventDisableTiming), "create ev_upload_done", err)) return false;

        for (uint32_t s = 0; s < kNumAsyncSlots; ++s) {
            if (!cuda_ok(cudaEventCreate(&ev_start_[s]), "cudaEventCreate(start)", err)) return false;
            if (!cuda_ok(cudaEventCreate(&ev_h2d_[s]), "cudaEventCreate(h2d)", err)) return false;
            if (!cuda_ok(cudaEventCreate(&ev_kern_[s]), "cudaEventCreate(kern)", err)) return false;
            if (!cuda_ok(cudaEventCreate(&ev_d2h_[s]), "cudaEventCreate(d2h)", err)) return false;
            slot_busy_[s] = false;
            slot_ticket_[s] = 0;
            slot_ready_count_[s] = 0;
            slot_shadow_only_[s] = false;
        }

        n_slabs_         = cfg.n_slabs;
        rows_per_slab_   = cfg.rows_per_slab;
        max_model_slots_ = cfg.max_model_slots;
        max_batch_items_ = cfg.max_batch_items;

        if (!alloc_dev(&d_slab_gen_, n_slabs_, "d_slab_gen", err)) return false;
        if (!alloc_dev(&d_slab_valid_len_, n_slabs_, "d_slab_valid_len", err)) return false;
        if (n_slabs_ > 0) {
            if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_slab_gen_pinned_),
                                       static_cast<size_t>(n_slabs_) * sizeof(uint64_t),
                                       cudaHostAllocDefault), "cudaHostAlloc(slab_gen)", err)) return false;
            if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_slab_len_pinned_),
                                       static_cast<size_t>(n_slabs_) * sizeof(uint32_t),
                                       cudaHostAllocDefault), "cudaHostAlloc(slab_len)", err)) return false;
            std::memset(h_slab_gen_pinned_, 0, static_cast<size_t>(n_slabs_) * sizeof(uint64_t));
            std::memset(h_slab_len_pinned_, 0, static_cast<size_t>(n_slabs_) * sizeof(uint32_t));
        }
        if (!alloc_dev(&d_slab_act_ids_, total_rows, "d_slab_act_ids", err)) return false;
        if (!alloc_dev(&d_slab_z_fp16_, total_rows * V4_DIM, "d_slab_z_fp16", err)) return false;
        if (max_model_slots_ > 0 && !alloc_dev(&d_models_, max_model_slots_, "d_models", err)) return false;
        if (!alloc_dev(&d_proj32_, V4_PROJ32_DIM * V4_DIM, "d_proj32", err)) return false;
        if (!alloc_dev(&d_q16_, V4_Q16_DIM * V4_DIM, "d_q16", err)) return false;

        if (max_batch_items_ > 0) {
            for (uint32_t s = 0; s < kNumAsyncSlots; ++s) {
                if (!alloc_dev(&d_items_[s], max_batch_items_, "d_items", err)) return false;
                if (!alloc_dev(&d_out_items_[s], max_batch_items_, "d_out_items", err)) return false;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_items_pinned_[s]),
                                           static_cast<size_t>(max_batch_items_) * sizeof(PreparedContextItem),
                                           cudaHostAllocDefault), "cudaHostAlloc(items)", err)) return false;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_out_pinned_[s]),
                                           static_cast<size_t>(max_batch_items_) * sizeof(BatchOutputItem),
                                           cudaHostAllocDefault), "cudaHostAlloc(out_items)", err)) return false;
            }
        }

        if (!cuda_ok(cudaMemsetAsync(d_slab_gen_, 0, n_slabs_ * sizeof(uint64_t), stream_upload_), "memset gen", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_slab_valid_len_, 0, n_slabs_ * sizeof(uint32_t), stream_upload_), "memset valid_len", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_proj32_, 0, V4_PROJ32_DIM * V4_DIM * sizeof(float), stream_upload_), "memset proj32", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_q16_, 0, V4_Q16_DIM * V4_DIM * sizeof(float), stream_upload_), "memset q16", err)) return false;
        if (!cuda_ok(cudaEventRecord(ev_upload_done_, stream_upload_), "record ev_upload_done", err)) return false;
        upload_pending_ = true;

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
        if (initialized_) {
            cudaSetDevice(device_index_);
            if (stream_upload_) cudaStreamSynchronize(stream_upload_);
            if (stream_compute_) cudaStreamSynchronize(stream_compute_);
        }
        free_dev(d_slab_gen_);
        free_dev(d_slab_valid_len_);
        free_dev(d_slab_act_ids_);
        free_dev(d_slab_z_fp16_);
        free_dev(d_models_);
        free_dev(d_proj32_);
        free_dev(d_q16_);
        for (uint32_t s = 0; s < kNumAsyncSlots; ++s) {
            free_dev(d_items_[s]);
            free_dev(d_out_items_[s]);
            if (h_items_pinned_[s]) { cudaFreeHost(h_items_pinned_[s]); h_items_pinned_[s] = nullptr; }
            if (h_out_pinned_[s])   { cudaFreeHost(h_out_pinned_[s]);   h_out_pinned_[s]   = nullptr; }
            if (ev_start_[s]) { cudaEventDestroy(ev_start_[s]); ev_start_[s] = nullptr; }
            if (ev_h2d_[s])   { cudaEventDestroy(ev_h2d_[s]);   ev_h2d_[s]   = nullptr; }
            if (ev_kern_[s])  { cudaEventDestroy(ev_kern_[s]);  ev_kern_[s]  = nullptr; }
            if (ev_d2h_[s])   { cudaEventDestroy(ev_d2h_[s]);   ev_d2h_[s]   = nullptr; }
            slot_busy_[s] = false;
            slot_ticket_[s] = 0;
        }
        if (h_slab_gen_pinned_) { cudaFreeHost(h_slab_gen_pinned_); h_slab_gen_pinned_ = nullptr; }
        if (h_slab_len_pinned_) { cudaFreeHost(h_slab_len_pinned_); h_slab_len_pinned_ = nullptr; }
        if (ev_upload_done_) { cudaEventDestroy(ev_upload_done_); ev_upload_done_ = nullptr; }
        if (stream_upload_)  { cudaStreamDestroy(stream_upload_);  stream_upload_  = nullptr; }
        if (stream_compute_) { cudaStreamDestroy(stream_compute_); stream_compute_ = nullptr; }
        vram_allocated_bytes_ = 0;
        upload_pending_ = false;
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
        // AUD-V4-012: Strict payload-before-length async ordering on stream_upload_
        // (zero blocking default-stream host sync!).
        if (row_count > 0 && act_ids) {
            const size_t off = static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset;
            if (!cuda_ok(cudaMemcpyAsync(d_slab_act_ids_ + off, act_ids, row_count * sizeof(ActId),
                                         cudaMemcpyHostToDevice, stream_upload_), "upload act_ids", err)) return false;
        }
        if (row_count > 0 && z_fp16) {
            const size_t off = (static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset) * V4_DIM;
            if (!cuda_ok(cudaMemcpyAsync(d_slab_z_fp16_ + off, z_fp16,
                                         static_cast<size_t>(row_count) * V4_DIM * sizeof(uint16_t),
                                         cudaMemcpyHostToDevice, stream_upload_), "upload z_fp16", err)) return false;
        }
        h_slab_gen_pinned_[slab_id] = gen;
        h_slab_len_pinned_[slab_id] = valid_len;
        if (!cuda_ok(cudaMemcpyAsync(d_slab_gen_ + slab_id, h_slab_gen_pinned_ + slab_id, sizeof(uint64_t),
                                     cudaMemcpyHostToDevice, stream_upload_), "upload gen", err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(d_slab_valid_len_ + slab_id, h_slab_len_pinned_ + slab_id, sizeof(uint32_t),
                                     cudaMemcpyHostToDevice, stream_upload_), "upload valid_len", err)) return false;
        if (!cuda_ok(cudaEventRecord(ev_upload_done_, stream_upload_), "record ev_upload_done", err)) return false;
        upload_pending_ = true;
        return true;
    }

    bool upload_model(uint32_t model_slot_idx, const ModelWeightsPacket& weights, std::string* err) override {
        if (!initialized_ || model_slot_idx >= max_model_slots_) {
            if (err) *err = "invalid model_slot_idx or uninitialized CUDA backend";
            return false;
        }
        if (!cuda_ok(cudaMemcpyAsync(d_models_ + model_slot_idx, &weights, sizeof(weights),
                                     cudaMemcpyHostToDevice, stream_upload_), "upload model", err)) return false;
        if (!cuda_ok(cudaEventRecord(ev_upload_done_, stream_upload_), "record ev_upload_done", err)) return false;
        upload_pending_ = true;
        return true;
    }

    bool upload_proj32(const GeometryProfile& geom, std::string* err) override {
        if (!initialized_) {
            if (err) *err = "uninitialized CUDA backend";
            return false;
        }
        if (!geom.validate(err)) return false;
        proj32_is_identity_scaled_ = (geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED) ? 1u : 0u;
        if (!cuda_ok(cudaMemcpyAsync(d_proj32_, geom.proj32_mat, sizeof(geom.proj32_mat),
                                     cudaMemcpyHostToDevice, stream_upload_), "upload proj32", err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(d_q16_, geom.q16_mat, sizeof(geom.q16_mat),
                                     cudaMemcpyHostToDevice, stream_upload_), "upload q16", err)) return false;
        if (!cuda_ok(cudaEventRecord(ev_upload_done_, stream_upload_), "record ev_upload_done", err)) return false;
        upload_pending_ = true;
        return true;
    }

    bool submit_batch_async(const PreparedWorkQueueDescriptor& desc,
                            const PreparedContextItem* items,
                            const SlabReadLease* /*leases*/,
                            uint32_t /*lease_count*/,
                            AsyncBatchHandle& out_handle,
                            std::string* err) override {
        if (!initialized_) {
            if (err) *err = "uninitialized CUDA backend";
            return false;
        }
        if (desc.ready_count > max_batch_items_) {
            if (err) *err = "ready_count exceeds max_batch_items";
            return false;
        }
        uint32_t slot = next_slot_;
        if (slot_busy_[slot]) {
            const uint32_t other = (slot + 1u) % kNumAsyncSlots;
            if (!slot_busy_[other]) {
                slot = other;
            } else {
                if (err) *err = "all async CUDA staging slots busy";
                return false;
            }
        }
        next_slot_ = (slot + 1u) % kNumAsyncSlots;

        slot_busy_[slot]        = true;
        slot_ticket_[slot]      = ++ticket_seq_;
        slot_ready_count_[slot] = desc.ready_count;
        slot_shadow_only_[slot] = (desc.shadow_only != 0u);
        out_handle.ticket_id    = slot_ticket_[slot];
        out_handle.slot         = slot;
        out_handle.valid        = true;

        if (desc.ready_count == 0u) return true;

        const size_t h2d_bytes = static_cast<size_t>(desc.ready_count) * sizeof(PreparedContextItem);
        const size_t d2h_bytes = static_cast<size_t>(desc.ready_count) * sizeof(BatchOutputItem);

        // Order compute stream strictly after any queued slab/model/proj32 upload (zero host sync!)
        if (upload_pending_) {
            if (!cuda_ok(cudaStreamWaitEvent(stream_compute_, ev_upload_done_, 0), "wait ev_upload_done", err)) return false;
            upload_pending_ = false;
        }

        std::memcpy(h_items_pinned_[slot], items, h2d_bytes);
        cudaEventRecord(ev_start_[slot], stream_compute_);
        if (!cuda_ok(cudaMemcpyAsync(d_items_[slot], h_items_pinned_[slot], h2d_bytes,
                                     cudaMemcpyHostToDevice, stream_compute_), "H2D items", err)) return false;
        cudaEventRecord(ev_h2d_[slot], stream_compute_);

        SlabDeviceView view{};
        view.n_slabs        = n_slabs_;
        view.rows_per_slab  = rows_per_slab_;
        view.slab_gen       = d_slab_gen_;
        view.slab_valid_len = d_slab_valid_len_;
        view.slab_act_ids   = d_slab_act_ids_;
        view.slab_z_fp16    = d_slab_z_fp16_;

        cuda_detail::v4_batch_kernel<<<desc.ready_count, cuda_detail::kBlockThreads, 0, stream_compute_>>>(
            desc, view, d_slab_act_ids_, d_slab_z_fp16_,
            d_items_[slot], d_models_, max_model_slots_,
            d_proj32_, proj32_is_identity_scaled_, d_q16_, d_out_items_[slot]);
        if (!cuda_ok(cudaGetLastError(), "v4_batch_kernel launch", err)) return false;
        cudaEventRecord(ev_kern_[slot], stream_compute_);

        if (!cuda_ok(cudaMemcpyAsync(h_out_pinned_[slot], d_out_items_[slot], d2h_bytes,
                                     cudaMemcpyDeviceToHost, stream_compute_), "D2H out_items", err)) return false;
        cudaEventRecord(ev_d2h_[slot], stream_compute_);
        return true;
    }

    bool poll_batch_async(const AsyncBatchHandle& handle,
                          bool& out_done,
                          BatchOutputItem* out_items,
                          BatchProfileStats* stats,
                          std::string* err) override {
        out_done = false;
        if (!handle.valid || handle.slot >= kNumAsyncSlots ||
            !slot_busy_[handle.slot] || slot_ticket_[handle.slot] != handle.ticket_id) {
            if (err) *err = "invalid or already consumed CUDA AsyncBatchHandle";
            return false;
        }
        const uint32_t s = handle.slot;
        if (slot_ready_count_[s] > 0u) {
            cudaError_t q = cudaEventQuery(ev_d2h_[s]);
            if (q == cudaErrorNotReady) { out_done = false; return true; }
            if (!cuda_ok(q, "cudaEventQuery(d2h)", err)) return false;
        }
        finalize_slot(s, out_items, stats);
        out_done = true;
        return true;
    }

    bool wait_batch_async(const AsyncBatchHandle& handle,
                          BatchOutputItem* out_items,
                          BatchProfileStats* stats,
                          std::string* err) override {
        if (!handle.valid || handle.slot >= kNumAsyncSlots ||
            !slot_busy_[handle.slot] || slot_ticket_[handle.slot] != handle.ticket_id) {
            if (err) *err = "invalid or already consumed CUDA AsyncBatchHandle";
            return false;
        }
        const uint32_t s = handle.slot;
        if (slot_ready_count_[s] > 0u) {
            if (!cuda_ok(cudaEventSynchronize(ev_d2h_[s]), "cudaEventSynchronize(d2h)", err)) return false;
        }
        finalize_slot(s, out_items, stats);
        return true;
    }

    bool execute_batch(const PreparedWorkQueueDescriptor& desc,
                       const PreparedContextItem* items,
                       const SlabReadLease* leases,
                       uint32_t lease_count,
                       BatchOutputItem* out_items,
                       BatchProfileStats* stats,
                       std::string* err) override {
        AsyncBatchHandle h;
        if (!submit_batch_async(desc, items, leases, lease_count, h, err)) return false;
        return wait_batch_async(h, out_items, stats, err);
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
        if (upload_pending_) {
            if (!cuda_ok(cudaStreamWaitEvent(stream_compute_, ev_upload_done_, 0), "wait upload", err)) return false;
            upload_pending_ = false;
        }
        if (row_count > 0 && out_act_ids) {
            const size_t off = static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset;
            if (!cuda_ok(cudaMemcpyAsync(out_act_ids, d_slab_act_ids_ + off, row_count * sizeof(ActId),
                                         cudaMemcpyDeviceToHost, stream_compute_), "download act_ids", err)) return false;
        }
        if (row_count > 0 && out_z_fp16) {
            const size_t off = (static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset) * V4_DIM;
            if (!cuda_ok(cudaMemcpyAsync(out_z_fp16, d_slab_z_fp16_ + off,
                                         static_cast<size_t>(row_count) * V4_DIM * sizeof(uint16_t),
                                         cudaMemcpyDeviceToHost, stream_compute_), "download z_fp16", err)) return false;
        }
        return cuda_ok(cudaStreamSynchronize(stream_compute_), "download_slab sync", err);
    }

private:
    void finalize_slot(uint32_t s, BatchOutputItem* out_items, BatchProfileStats* stats) {
        const uint32_t n = slot_ready_count_[s];
        const bool shadow = slot_shadow_only_[s];
        if (n > 0u && out_items) {
            std::memcpy(out_items, h_out_pinned_[s], static_cast<size_t>(n) * sizeof(BatchOutputItem));
        }
        if (stats) {
            *stats = BatchProfileStats{};
            if (n > 0u) {
                float h2d_ms = 0.0f, kern_ms = 0.0f, d2h_ms = 0.0f, tot_ms = 0.0f;
                cudaEventElapsedTime(&h2d_ms, ev_start_[s], ev_h2d_[s]);
                cudaEventElapsedTime(&kern_ms, ev_h2d_[s], ev_kern_[s]);
                cudaEventElapsedTime(&d2h_ms, ev_kern_[s], ev_d2h_[s]);
                cudaEventElapsedTime(&tot_ms, ev_start_[s], ev_d2h_[s]);
                stats->stage_upload_ms  = h2d_ms;
                stats->stage_compute_ms = kern_ms;
                stats->stage_publish_ms = d2h_ms;
                stats->total_ms         = tot_ms;
                stats->bytes_h2d        = static_cast<uint64_t>(n) * sizeof(PreparedContextItem);
                stats->bytes_d2h        = static_cast<uint64_t>(n) * sizeof(BatchOutputItem);
                const BatchOutputItem* src = h_out_pinned_[s];
                for (uint32_t i = 0; i < n; ++i) {
                    stats->stale_hint_misses += src[i].stale_hint_misses;
                    if (src[i].nonfinite_rejected) ++stats->nonfinite_rejects;
                    if (src[i].emitted_primary) { ++stats->useful_candidates; if (!shadow) ++stats->committed_occurrences; }
                    if (src[i].emitted_alt)     { ++stats->useful_candidates; if (!shadow) ++stats->committed_occurrences; }
                }
            }
            stats->occupancy_est        = occupancy_est_;
            stats->registers_per_thread = regs_per_thread_;
            stats->local_spill_bytes    = local_spill_bytes_;
            stats->vram_allocated_bytes = vram_allocated_bytes_;
            const auto now_tp = std::chrono::steady_clock::now();
            if (!vram_free_valid_ || (now_tp - last_vram_query_tp_) >= std::chrono::seconds(1)) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    cached_vram_free_bytes_ = static_cast<uint64_t>(free_b);
                    vram_free_valid_ = true;
                    last_vram_query_tp_ = now_tp;
                }
            }
            stats->vram_free_bytes = cached_vram_free_bytes_;
        }
        slot_busy_[s]        = false;
        slot_ticket_[s]      = 0;
        slot_ready_count_[s] = 0;
    }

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
    bool         upload_pending_ = false;
    int          device_index_ = 0;
    std::string  device_name_;
    uint32_t     n_slabs_ = 0;
    uint32_t     rows_per_slab_ = 0;
    uint32_t     max_model_slots_ = 0;
    uint32_t     max_batch_items_ = 0;
    uint8_t      proj32_is_identity_scaled_ = 1;
    uint64_t     vram_total_bytes_ = 0;
    uint64_t     vram_allocated_bytes_ = 0;
    uint64_t     cached_vram_free_bytes_ = 0;
    bool         vram_free_valid_ = false;
    std::chrono::steady_clock::time_point last_vram_query_tp_{};
    uint64_t     lease_cap_bytes_ = 0;
    uint32_t     regs_per_thread_ = 0;
    uint32_t     local_spill_bytes_ = 0;
    float        occupancy_est_ = 0.0f;

    cudaStream_t stream_upload_  = nullptr;
    cudaStream_t stream_compute_ = nullptr;
    cudaEvent_t  ev_upload_done_ = nullptr;

    uint32_t     next_slot_  = 0;
    uint64_t     ticket_seq_ = 0;
    bool         slot_busy_[kNumAsyncSlots]{};
    uint64_t     slot_ticket_[kNumAsyncSlots]{};
    uint32_t     slot_ready_count_[kNumAsyncSlots]{};
    bool         slot_shadow_only_[kNumAsyncSlots]{};
    cudaEvent_t  ev_start_[kNumAsyncSlots]{};
    cudaEvent_t  ev_h2d_[kNumAsyncSlots]{};
    cudaEvent_t  ev_kern_[kNumAsyncSlots]{};
    cudaEvent_t  ev_d2h_[kNumAsyncSlots]{};

    uint64_t*            d_slab_gen_       = nullptr;
    uint32_t*            d_slab_valid_len_ = nullptr;
    ActId*               d_slab_act_ids_   = nullptr;
    uint16_t*            d_slab_z_fp16_    = nullptr;
    ModelWeightsPacket*  d_models_         = nullptr;
    float*               d_proj32_         = nullptr;
    float*               d_q16_            = nullptr;

    uint64_t*            h_slab_gen_pinned_ = nullptr;
    uint32_t*            h_slab_len_pinned_ = nullptr;
    PreparedContextItem* d_items_[kNumAsyncSlots]{};
    BatchOutputItem*     d_out_items_[kNumAsyncSlots]{};
    PreparedContextItem* h_items_pinned_[kNumAsyncSlots]{};
    BatchOutputItem*     h_out_pinned_[kNumAsyncSlots]{};
};

}  // namespace

std::unique_ptr<IBatchBackend> create_cuda_backend() {
    return std::unique_ptr<IBatchBackend>(new CudaBatchBackend());
}

}  // namespace v4
