// SynapticContinuum V4 — CUDA Batch Backend Host Runtime (sm_86).
// Double-buffered pinned async staging (2 slots) + dual streams
// (`stream_upload_` for slab/model/proj32 + `stream_compute_` for kernels),
// ordered by `ev_upload_done_` + `cudaStreamWaitEvent` (zero per-delta blocking
// `cudaStreamSynchronize`). Dynamic `cudaMemGetInfo` clamping (>= 512 MiB
// headroom, <= 6 GiB default cap).

#include "cuda_backend.hpp"
#include "cuda_kernels.cuh"
#include "cuda_sig_kernels.cuh"
#include "gpu_lease.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
        // Lease before any CUDA context. A refusal ends the process here, so no
        // caller can carry on without the GPU it asked for.
        if (const int rc = cuda_reserve_gpus({cfg.device_index})) std::exit(rc);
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

        const char* no_compact_env = std::getenv("V4_CUDA_NO_COMPACT_H2D");
        use_compact_h2d_ = !(no_compact_env && no_compact_env[0] == '1');

        const uint64_t total_rows = static_cast<uint64_t>(cfg.n_slabs) * cfg.rows_per_slab;
        const uint64_t per_slot_in_bytes = use_compact_h2d_
            ? static_cast<uint64_t>(cfg.max_batch_items) * sizeof(cuda_detail::CudaCompactContextItem)
            : static_cast<uint64_t>(cfg.max_batch_items) * sizeof(PreparedContextItem);
        const uint64_t inline_init_floats = use_compact_h2d_
            ? std::min<uint64_t>(static_cast<uint64_t>(cfg.max_batch_items) * V4_DIM,
                                 4ULL * 1024ULL * 1024ULL)  // <= 16 MiB per slot initial inline pool
            : 0ULL;
        const uint64_t need_bytes =
            static_cast<uint64_t>(cfg.n_slabs) * (sizeof(uint64_t) + sizeof(uint32_t)) +
            total_rows * (sizeof(ActId) + static_cast<uint64_t>(V4_DIM) * sizeof(uint16_t)) +
            static_cast<uint64_t>(cfg.max_model_slots) * sizeof(ModelWeightsPacket) +
            static_cast<uint64_t>(V4_PROJ32_DIM * V4_DIM + V4_Q16_DIM * V4_DIM) * sizeof(float) +
            static_cast<uint64_t>(kNumAsyncSlots) * (
                per_slot_in_bytes +
                inline_init_floats * sizeof(float) +
                static_cast<uint64_t>(cfg.max_batch_items) * (sizeof(BatchOutputItem) + sizeof(uint32_t)));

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

        if (n_slabs_ > 0) {
            if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_slab_gen_pinned_),
                                       static_cast<size_t>(n_slabs_) * sizeof(uint64_t),
                                       cudaHostAllocDefault), "cudaHostAlloc(slab_gen)", err)) return false;
            if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_slab_len_pinned_),
                                       static_cast<size_t>(n_slabs_) * sizeof(uint32_t),
                                       cudaHostAllocDefault), "cudaHostAlloc(slab_len)", err)) return false;
            std::memset(h_slab_gen_pinned_, 0, static_cast<size_t>(n_slabs_) * sizeof(uint64_t));
            std::memset(h_slab_len_pinned_, 0, static_cast<size_t>(n_slabs_) * sizeof(uint32_t));
            for (uint32_t s = 0; s < kNumAsyncSlots; ++s) {
                if (!alloc_dev(&d_slab_gen_slot_[s], n_slabs_, "d_slab_gen_slot", err)) return false;
                if (!alloc_dev(&d_slab_valid_len_slot_[s], n_slabs_, "d_slab_valid_len_slot", err)) return false;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_slab_gen_slot_[s]),
                                           static_cast<size_t>(n_slabs_) * sizeof(uint64_t),
                                           cudaHostAllocDefault), "cudaHostAlloc(slab_gen_slot)", err)) return false;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_slab_len_slot_[s]),
                                           static_cast<size_t>(n_slabs_) * sizeof(uint32_t),
                                           cudaHostAllocDefault), "cudaHostAlloc(slab_len_slot)", err)) return false;
                std::memset(h_slab_gen_slot_[s], 0, static_cast<size_t>(n_slabs_) * sizeof(uint64_t));
                std::memset(h_slab_len_slot_[s], 0, static_cast<size_t>(n_slabs_) * sizeof(uint32_t));
            }
        }
        if (!alloc_dev(&d_slab_act_ids_, total_rows, "d_slab_act_ids", err)) return false;
        if (!alloc_dev(&d_slab_z_fp16_, total_rows * V4_DIM, "d_slab_z_fp16", err)) return false;
        if (max_model_slots_ > 0 && !alloc_dev(&d_models_, max_model_slots_, "d_models", err)) return false;
        if (!alloc_dev(&d_proj32_, V4_PROJ32_DIM * V4_DIM, "d_proj32", err)) return false;
        if (!alloc_dev(&d_q16_, V4_Q16_DIM * V4_DIM, "d_q16", err)) return false;

        if (max_batch_items_ > 0) {
            for (uint32_t s = 0; s < kNumAsyncSlots; ++s) {
                if (use_compact_h2d_) {
                    if (!alloc_dev(&d_compact_items_[s], max_batch_items_, "d_compact_items", err)) return false;
                    if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_compact_pinned_[s]),
                                               static_cast<size_t>(max_batch_items_) * sizeof(cuda_detail::CudaCompactContextItem),
                                               cudaHostAllocDefault), "cudaHostAlloc(compact_items)", err)) return false;
                    if (inline_init_floats > 0) {
                        if (!alloc_dev(&d_inline_pool_[s], static_cast<size_t>(inline_init_floats), "d_inline_pool", err)) return false;
                        if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_inline_pinned_[s]),
                                                   static_cast<size_t>(inline_init_floats) * sizeof(float),
                                                   cudaHostAllocDefault), "cudaHostAlloc(inline_pool)", err)) return false;
                        inline_pool_cap_[s] = static_cast<size_t>(inline_init_floats);
                    }
                } else {
                    if (!alloc_dev(&d_items_[s], max_batch_items_, "d_items", err)) return false;
                    if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_items_pinned_[s]),
                                               static_cast<size_t>(max_batch_items_) * sizeof(PreparedContextItem),
                                               cudaHostAllocDefault), "cudaHostAlloc(items)", err)) return false;
                }
                if (!alloc_dev(&d_out_items_[s], max_batch_items_, "d_out_items", err)) return false;
                if (!alloc_dev(&d_eval_cands_[s], max_batch_items_, "d_eval_cands", err)) return false;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_out_pinned_[s]),
                                           static_cast<size_t>(max_batch_items_) * sizeof(BatchOutputItem),
                                           cudaHostAllocDefault), "cudaHostAlloc(out_items)", err)) return false;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_eval_pinned_[s]),
                                           static_cast<size_t>(max_batch_items_) * sizeof(uint32_t),
                                           cudaHostAllocDefault), "cudaHostAlloc(eval_cands)", err)) return false;
            }
        }

        for (uint32_t s = 0; s < kNumAsyncSlots; ++s) {
            if (d_slab_gen_slot_[s] && !cuda_ok(cudaMemsetAsync(d_slab_gen_slot_[s], 0, n_slabs_ * sizeof(uint64_t), stream_upload_), "memset gen_slot", err)) return false;
            if (d_slab_valid_len_slot_[s] && !cuda_ok(cudaMemsetAsync(d_slab_valid_len_slot_[s], 0, n_slabs_ * sizeof(uint32_t), stream_upload_), "memset valid_len_slot", err)) return false;
        }
        if (!cuda_ok(cudaMemsetAsync(d_proj32_, 0, V4_PROJ32_DIM * V4_DIM * sizeof(float), stream_upload_), "memset proj32", err)) return false;
        if (!cuda_ok(cudaMemsetAsync(d_q16_, 0, V4_Q16_DIM * V4_DIM * sizeof(float), stream_upload_), "memset q16", err)) return false;
        if (!cuda_ok(cudaEventRecord(ev_upload_done_, stream_upload_), "record ev_upload_done", err)) return false;
        slab_meta_ver_ = 1ULL;
        for (uint32_t s = 0; s < kNumAsyncSlots; ++s) slot_slab_meta_ver_[s] = 0ULL;
        upload_pending_ = true;

        cudaFuncAttributes attr{};
        const void* kptr = use_compact_h2d_
            ? reinterpret_cast<const void*>(cuda_detail::v4_batch_kernel_compact)
            : reinterpret_cast<const void*>(cuda_detail::v4_batch_kernel);
        if (cudaFuncGetAttributes(&attr, kptr) == cudaSuccess) {
            regs_per_thread_   = static_cast<uint32_t>(attr.numRegs);
            local_spill_bytes_ = static_cast<uint32_t>(attr.localSizeBytes);
            int max_blocks = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_blocks, kptr, cuda_detail::kBlockThreads, 0) == cudaSuccess) {
                const int max_threads_sm = prop.maxThreadsPerMultiProcessor;
                occupancy_est_ = (max_threads_sm > 0)
                                     ? static_cast<float>(max_blocks * cuda_detail::kBlockThreads) /
                                           static_cast<float>(max_threads_sm)
                                     : 0.0f;
            }
        }
        telemetry_ = BackendTelemetry{};
        telemetry_.alloc_bytes       = vram_allocated_bytes_;
        telemetry_.lease_cap_bytes   = lease_cap_bytes_;
        telemetry_.vram_total_bytes  = vram_total_bytes_;
        telemetry_.vram_free_bytes   = static_cast<uint64_t>(free_b);
        telemetry_.occupancy_est     = occupancy_est_;
        telemetry_.regs_per_thread   = regs_per_thread_;
        telemetry_.local_spill_bytes = local_spill_bytes_;
        initialized_ = true;
        return true;
    }

    void shutdown() override {
        if (initialized_) {
            gpu_lease::check();  // exits here if the lease was lost, before results are reported
            cudaSetDevice(device_index_);
            if (stream_upload_) cudaStreamSynchronize(stream_upload_);
            if (stream_compute_) cudaStreamSynchronize(stream_compute_);
        }
        free_dev(d_slab_act_ids_);
        free_dev(d_slab_z_fp16_);
        free_dev(d_models_);
        free_dev(d_proj32_);
        free_dev(d_q16_);
        for (uint32_t s = 0; s < kNumAsyncSlots; ++s) {
            free_dev(d_slab_gen_slot_[s]);
            free_dev(d_slab_valid_len_slot_[s]);
            if (h_slab_gen_slot_[s]) { cudaFreeHost(h_slab_gen_slot_[s]); h_slab_gen_slot_[s] = nullptr; }
            if (h_slab_len_slot_[s]) { cudaFreeHost(h_slab_len_slot_[s]); h_slab_len_slot_[s] = nullptr; }
            free_dev(d_items_[s]);
            free_dev(d_compact_items_[s]);
            free_dev(d_inline_pool_[s]);
            free_dev(d_out_items_[s]);
            free_dev(d_eval_cands_[s]);
            if (h_items_pinned_[s])   { cudaFreeHost(h_items_pinned_[s]);   h_items_pinned_[s]   = nullptr; }
            if (h_compact_pinned_[s]) { cudaFreeHost(h_compact_pinned_[s]); h_compact_pinned_[s] = nullptr; }
            if (h_inline_pinned_[s])  { cudaFreeHost(h_inline_pinned_[s]);  h_inline_pinned_[s]  = nullptr; }
            if (h_out_pinned_[s])     { cudaFreeHost(h_out_pinned_[s]);     h_out_pinned_[s]     = nullptr; }
            if (h_eval_pinned_[s])    { cudaFreeHost(h_eval_pinned_[s]);    h_eval_pinned_[s]    = nullptr; }
            inline_pool_cap_[s] = 0;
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
        if (stream_sig_)     { cudaStreamDestroy(stream_sig_);     stream_sig_     = nullptr; }
        if (d_sig_snap_)     { cudaFree(d_sig_snap_);              d_sig_snap_     = nullptr; }
        if (d_sig_z_)        { cudaFree(d_sig_z_);                 d_sig_z_        = nullptr; }
        if (d_sig_out_)      { cudaFree(d_sig_out_);               d_sig_out_      = nullptr; }
        if (h_sig_z_pinned_) { cudaFreeHost(h_sig_z_pinned_);      h_sig_z_pinned_ = nullptr; }
        if (h_sig_out_pinned_){ cudaFreeHost(h_sig_out_pinned_);   h_sig_out_pinned_= nullptr; }
        sig_batch_cap_ = 0u;
        uploaded_sig_version_ = 0ULL;
        vram_allocated_bytes_ = 0;
        upload_pending_ = false;
        upload_event_busy_ = false;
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
        // AUD-V4-012: Strict payload-before-length async ordering on stream_upload_.
        // Wait for any prior async slab upload before mutating pinned (gen, valid_len) staging.
        if (upload_event_busy_) {
            (void)cudaEventSynchronize(ev_upload_done_);
            upload_event_busy_ = false;
            upload_pending_ = false;
        }
        const auto tu0 = std::chrono::steady_clock::now();
        uint64_t up_bytes = sizeof(uint64_t) + sizeof(uint32_t);
        if (row_count > 0 && act_ids) {
            const size_t off = static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset;
            const size_t nb = row_count * sizeof(ActId);
            if (!cuda_ok(cudaMemcpyAsync(d_slab_act_ids_ + off, act_ids, nb,
                                         cudaMemcpyHostToDevice, stream_upload_), "upload act_ids", err)) return false;
            up_bytes += nb;
        }
        if (row_count > 0 && z_fp16) {
            const size_t off = (static_cast<size_t>(slab_id) * rows_per_slab_ + row_offset) * V4_DIM;
            const size_t nb = static_cast<size_t>(row_count) * V4_DIM * sizeof(uint16_t);
            if (!cuda_ok(cudaMemcpyAsync(d_slab_z_fp16_ + off, z_fp16, nb,
                                         cudaMemcpyHostToDevice, stream_upload_), "upload z_fp16", err)) return false;
            up_bytes += nb;
        }
        h_slab_gen_pinned_[slab_id] = gen;
        h_slab_len_pinned_[slab_id] = valid_len;
        slab_meta_ver_ += 1ULL;
        if (!cuda_ok(cudaEventRecord(ev_upload_done_, stream_upload_), "record ev_upload_done", err)) return false;
        const auto tu1 = std::chrono::steady_clock::now();
        telemetry_.slab_upload_bytes += up_bytes;
        telemetry_.slab_upload_ms += std::chrono::duration<double, std::milli>(tu1 - tu0).count();
        upload_pending_ = true;
        upload_event_busy_ = true;
        return true;
    }

    bool upload_model(uint32_t model_slot_idx, const ModelWeightsPacket& weights, std::string* err) override {
        if (!initialized_ || model_slot_idx >= max_model_slots_) {
            if (err) *err = "invalid model_slot_idx or uninitialized CUDA backend";
            return false;
        }
        const auto tu0 = std::chrono::steady_clock::now();
        if (!cuda_ok(cudaMemcpyAsync(d_models_ + model_slot_idx, &weights, sizeof(weights),
                                     cudaMemcpyHostToDevice, stream_upload_), "upload model", err)) return false;
        if (!cuda_ok(cudaEventRecord(ev_upload_done_, stream_upload_), "record ev_upload_done", err)) return false;
        const auto tu1 = std::chrono::steady_clock::now();
        telemetry_.model_upload_bytes += sizeof(weights);
        telemetry_.model_upload_ms += std::chrono::duration<double, std::milli>(tu1 - tu0).count();
        upload_pending_ = true;
        upload_event_busy_ = true;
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
        telemetry_.proj32_upload_bytes += sizeof(geom.proj32_mat) + sizeof(geom.q16_mat);
        upload_pending_ = true;
        return true;
    }

    bool submit_batch_async(const PreparedWorkQueueDescriptor& desc,
                            const PreparedContextItem* items,
                            const SlabReadLease* /*leases*/,
                            uint32_t /*lease_count*/,
                            AsyncBatchHandle& out_handle,
                            std::string* err) override {
        gpu_lease::park_if_lost();  // no new GPU work while the process is exiting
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

        const bool other_busy = slot_busy_[(slot + 1u) % kNumAsyncSlots];
        const uint32_t inflight_now = other_busy ? 2u : 1u;

        slot_busy_[slot]        = true;
        slot_ticket_[slot]      = ++ticket_seq_;
        slot_ready_count_[slot] = desc.ready_count;
        slot_shadow_only_[slot] = (desc.shadow_only != 0u);
        slot_h2d_bytes_[slot]   = 0u;
        slot_h2d_raw_equiv_[slot] = static_cast<uint64_t>(desc.ready_count) * sizeof(PreparedContextItem);
        out_handle.ticket_id    = slot_ticket_[slot];
        out_handle.slot         = slot;
        out_handle.valid        = true;

        telemetry_.batches_submitted += 1u;
        telemetry_.submitted_items += desc.ready_count;
        if (inflight_now > telemetry_.batches_inflight_max) telemetry_.batches_inflight_max = inflight_now;
        if (other_busy) telemetry_.overlap_batches += 1u;
        if (desc.ready_count > 0u) {
            telemetry_.batch_size_hist[v4_batch_hist_bucket(desc.ready_count)] += 1u;
        }

        if (desc.ready_count == 0u) return true;

        const size_t d2h_bytes = static_cast<size_t>(desc.ready_count) * sizeof(BatchOutputItem);
        const size_t eval_bytes = static_cast<size_t>(desc.ready_count) * sizeof(uint32_t);

        // Order compute stream strictly after any queued slab/model/proj32 upload (zero host sync!)
        if (upload_pending_) {
            if (!cuda_ok(cudaStreamWaitEvent(stream_compute_, ev_upload_done_, 0), "wait ev_upload_done", err)) return false;
            upload_pending_ = false;
        }
        // Snapshot slab metadata into this slot's immutable device arrays on stream_compute_
        // ONLY when slab metadata actually changed since this slot's last upload (C11 Wave 6A I106:
        // eliminates redundant tiny H2D cudaMemcpyAsync calls on steady-state/silence single-individual steps!).
        if (n_slabs_ > 0 && slot_slab_meta_ver_[slot] != slab_meta_ver_) {
            std::memcpy(h_slab_gen_slot_[slot], h_slab_gen_pinned_, static_cast<size_t>(n_slabs_) * sizeof(uint64_t));
            std::memcpy(h_slab_len_slot_[slot], h_slab_len_pinned_, static_cast<size_t>(n_slabs_) * sizeof(uint32_t));
            if (!cuda_ok(cudaMemcpyAsync(d_slab_gen_slot_[slot], h_slab_gen_slot_[slot],
                                         static_cast<size_t>(n_slabs_) * sizeof(uint64_t),
                                         cudaMemcpyHostToDevice, stream_compute_), "upload slot gen", err)) return false;
            if (!cuda_ok(cudaMemcpyAsync(d_slab_valid_len_slot_[slot], h_slab_len_slot_[slot],
                                         static_cast<size_t>(n_slabs_) * sizeof(uint32_t),
                                         cudaMemcpyHostToDevice, stream_compute_), "upload slot valid_len", err)) return false;
            slot_slab_meta_ver_[slot] = slab_meta_ver_;
        }

        SlabDeviceView view{};
        view.n_slabs        = n_slabs_;
        view.rows_per_slab  = rows_per_slab_;
        view.slab_gen       = d_slab_gen_slot_[slot];
        view.slab_valid_len = d_slab_valid_len_slot_[slot];
        view.slab_act_ids   = d_slab_act_ids_;
        view.slab_z_fp16    = d_slab_z_fp16_;

        const auto tp0 = std::chrono::steady_clock::now();
        if (use_compact_h2d_) {
            const uint32_t n = desc.ready_count;
            const bool need_p0_disp = (desc.pred_law == PredLaw::P0);
            const bool need_p1 = (desc.pred_law == PredLaw::P1 ||
                                  desc.pred_law == PredLaw::P2A ||
                                  desc.pred_law == PredLaw::P2B);
            const uint32_t p1_slots = (desc.pred_law == PredLaw::P1) ? V4_P1_MAX_CANDS : 3u;

            // Pass 1: count needed inline floats & pack compact headers into pinned memory
            size_t inline_count = 0u;
            cuda_detail::CudaCompactContextItem* dst_hdr = h_compact_pinned_[slot];
            for (uint32_t i = 0; i < n; ++i) {
                const PreparedContextItem& s = items[i];
                if (need_p1) {
                    for (uint32_t k = 0; k < p1_slots; ++k) {
                        const P1CandidateItem& pc = s.p1_candidates[k];
                        if (!pc.valid || !pc.scope_compatible || !pc.domain_compatible) continue;
                        if (!pc.z_hint.has_hint()) inline_count += V4_DIM;
                        if (!pc.y_hint.has_hint()) inline_count += V4_DIM;
                    }
                }
                if (need_p0_disp && s.has_recent_disp) inline_count += V4_DIM;
            }
            if (inline_count > inline_pool_cap_[slot]) {
                if (!grow_inline_pool(slot, inline_count, err)) return false;
            }
            float* dst_pool = h_inline_pinned_[slot];
            size_t pool_cursor = 0u;
            for (uint32_t i = 0; i < n; ++i) {
                const PreparedContextItem& s = items[i];
                cuda_detail::CudaCompactContextItem& d = dst_hdr[i];
                d.frontier = s.frontier;
                std::memcpy(d.slots, s.slots, sizeof(s.slots));
                for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
                    const P1CandidateItem& pc = s.p1_candidates[k];
                    cuda_detail::CudaCompactP1Meta& dp = d.p1_candidates[k];
                    dp.z_hint     = pc.z_hint;
                    dp.z_act_id   = pc.z_act_id;
                    dp.y_hint     = pc.y_hint;
                    dp.y_act_id   = pc.y_act_id;
                    dp.dt_ms      = pc.dt_ms;
                    dp.score      = pc.score;
                    dp.valid             = pc.valid;
                    dp.is_summary        = pc.is_summary;
                    dp.scope_compatible  = pc.scope_compatible;
                    dp.domain_compatible = pc.domain_compatible;
                    if (need_p1 && k < p1_slots && pc.valid && pc.scope_compatible && pc.domain_compatible && !pc.z_hint.has_hint()) {
                        dp.z_inline_off = static_cast<uint32_t>(pool_cursor);
                        std::memcpy(dst_pool + pool_cursor, pc.z_inline, V4_DIM * sizeof(float));
                        pool_cursor += V4_DIM;
                    } else {
                        dp.z_inline_off = cuda_detail::kNoInlineOff;
                    }
                    if (need_p1 && k < p1_slots && pc.valid && pc.scope_compatible && pc.domain_compatible && !pc.y_hint.has_hint()) {
                        dp.y_inline_off = static_cast<uint32_t>(pool_cursor);
                        std::memcpy(dst_pool + pool_cursor, pc.y_inline, V4_DIM * sizeof(float));
                        pool_cursor += V4_DIM;
                    } else {
                        dp.y_inline_off = cuda_detail::kNoInlineOff;
                    }
                }
                std::memcpy(d.p1_dt_ms, s.p1_dt_ms, sizeof(s.p1_dt_ms));
                std::memcpy(d.a1_priming, s.a1_priming, sizeof(s.a1_priming));
                d.a2_rep_hab     = s.a2_rep_hab;
                d.d1_disp_offset = s.d1_disp_offset;
                if (desc.pred_law == PredLaw::P2B && s.h_dim > 0u && s.h_mask != 0ULL) {
                    std::memcpy(d.h_vec, s.h_vec, sizeof(s.h_vec));
                }
                d.h_mask          = s.h_mask;
                d.h_dim           = s.h_dim;
                d.h_version       = s.h_version;
                d.horizon_ms      = s.horizon_ms;
                d.horizon_known   = s.horizon_known;
                d.has_recent_disp = s.has_recent_disp;
                d.reserved        = 0u;
                d.model_slot_idx  = s.model_slot_idx;
                d.recent_dt_ms    = s.recent_dt_ms;
                if (need_p0_disp && s.has_recent_disp) {
                    d.recent_disp_off = static_cast<uint32_t>(pool_cursor);
                    std::memcpy(dst_pool + pool_cursor, s.recent_disp, V4_DIM * sizeof(float));
                    pool_cursor += V4_DIM;
                } else {
                    d.recent_disp_off = cuda_detail::kNoInlineOff;
                }
                d.horizon_log_dt        = s.horizon_log_dt;
                d.horizon_fine_dt       = s.horizon_fine_dt;
                d.horizon_domain_compat = s.horizon_domain_compat;
                d.frontier_scope_kind   = s.frontier_scope_kind;
                d.active_rel_flags      = s.active_rel_flags;
                d.reserved_f2           = 0u;
                std::memcpy(d.rel_summary, s.rel_summary, sizeof(s.rel_summary));
                std::memcpy(d.route_density, s.route_density, sizeof(s.route_density));
            }
            const auto tp1 = std::chrono::steady_clock::now();
            telemetry_.host_prep_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

            const size_t hdr_bytes = static_cast<size_t>(n) * sizeof(cuda_detail::CudaCompactContextItem);
            const size_t pool_bytes = pool_cursor * sizeof(float);
            slot_h2d_bytes_[slot] = hdr_bytes + pool_bytes;

            const bool sample_timing = (slot_ticket_[slot] <= 4ULL || (slot_ticket_[slot] & 15ULL) == 0ULL);
            slot_sampled_timing_[slot] = sample_timing;
            if (sample_timing) cudaEventRecord(ev_start_[slot], stream_compute_);
            if (!cuda_ok(cudaMemcpyAsync(d_compact_items_[slot], h_compact_pinned_[slot], hdr_bytes,
                                         cudaMemcpyHostToDevice, stream_compute_), "H2D compact items", err)) return false;
            if (pool_bytes > 0u) {
                if (!cuda_ok(cudaMemcpyAsync(d_inline_pool_[slot], h_inline_pinned_[slot], pool_bytes,
                                             cudaMemcpyHostToDevice, stream_compute_), "H2D inline pool", err)) return false;
            }
            if (sample_timing) cudaEventRecord(ev_h2d_[slot], stream_compute_);

            cuda_detail::v4_batch_kernel_compact<<<n, cuda_detail::kBlockThreads, 0, stream_compute_>>>(
                desc, view, d_slab_act_ids_, d_slab_z_fp16_,
                d_compact_items_[slot], (pool_bytes > 0u ? d_inline_pool_[slot] : nullptr),
                d_models_, max_model_slots_,
                d_proj32_, proj32_is_identity_scaled_, d_q16_,
                d_out_items_[slot], d_eval_cands_[slot]);
        } else {
            const size_t h2d_bytes = static_cast<size_t>(desc.ready_count) * sizeof(PreparedContextItem);
            std::memcpy(h_items_pinned_[slot], items, h2d_bytes);
            const auto tp1 = std::chrono::steady_clock::now();
            telemetry_.host_prep_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            slot_h2d_bytes_[slot] = h2d_bytes;

            const bool sample_timing = (slot_ticket_[slot] <= 4ULL || (slot_ticket_[slot] & 15ULL) == 0ULL);
            slot_sampled_timing_[slot] = sample_timing;
            if (sample_timing) cudaEventRecord(ev_start_[slot], stream_compute_);
            if (!cuda_ok(cudaMemcpyAsync(d_items_[slot], h_items_pinned_[slot], h2d_bytes,
                                         cudaMemcpyHostToDevice, stream_compute_), "H2D items", err)) return false;
            if (sample_timing) cudaEventRecord(ev_h2d_[slot], stream_compute_);

            cuda_detail::v4_batch_kernel<<<desc.ready_count, cuda_detail::kBlockThreads, 0, stream_compute_>>>(
                desc, view, d_slab_act_ids_, d_slab_z_fp16_,
                d_items_[slot], d_models_, max_model_slots_,
                d_proj32_, proj32_is_identity_scaled_, d_q16_,
                d_out_items_[slot], d_eval_cands_[slot]);
        }
        if (!cuda_ok(cudaGetLastError(), "v4_batch_kernel launch", err)) return false;
        if (slot_sampled_timing_[slot]) cudaEventRecord(ev_kern_[slot], stream_compute_);

        if (!cuda_ok(cudaMemcpyAsync(h_out_pinned_[slot], d_out_items_[slot], d2h_bytes,
                                     cudaMemcpyDeviceToHost, stream_compute_), "D2H out_items", err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(h_eval_pinned_[slot], d_eval_cands_[slot], eval_bytes,
                                     cudaMemcpyDeviceToHost, stream_compute_), "D2H eval_cands", err)) return false;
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
        const auto tw0 = std::chrono::steady_clock::now();
        telemetry_.poll_calls += 1u;
        const uint32_t s = handle.slot;
        if (slot_ready_count_[s] > 0u) {
            cudaError_t q = cudaEventQuery(ev_d2h_[s]);
            if (q == cudaErrorNotReady) {
                telemetry_.poll_not_ready += 1u;
                const auto tw1 = std::chrono::steady_clock::now();
                telemetry_.poll_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
                out_done = false;
                return true;
            }
            if (!cuda_ok(q, "cudaEventQuery(d2h)", err)) return false;
        }
        const auto tw1 = std::chrono::steady_clock::now();
        telemetry_.poll_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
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
        const auto tw0 = std::chrono::steady_clock::now();
        const uint32_t s = handle.slot;
        if (slot_ready_count_[s] > 0u) {
            if (!cuda_ok(cudaEventSynchronize(ev_d2h_[s]), "cudaEventSynchronize(d2h)", err)) return false;
        }
        const auto tw1 = std::chrono::steady_clock::now();
        telemetry_.poll_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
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

    BackendTelemetry query_telemetry() const override {
        BackendTelemetry t = telemetry_;
        t.alloc_bytes       = vram_allocated_bytes_;
        t.lease_cap_bytes   = lease_cap_bytes_;
        t.vram_total_bytes  = vram_total_bytes_;
        t.vram_free_bytes   = cached_vram_free_bytes_;
        t.occupancy_est     = occupancy_est_;
        t.regs_per_thread   = regs_per_thread_;
        t.local_spill_bytes = local_spill_bytes_;
        return t;
    }

    void reset_telemetry() override {
        telemetry_ = BackendTelemetry{};
        telemetry_.alloc_bytes       = vram_allocated_bytes_;
        telemetry_.lease_cap_bytes   = lease_cap_bytes_;
        telemetry_.vram_total_bytes  = vram_total_bytes_;
        telemetry_.vram_free_bytes   = cached_vram_free_bytes_;
        telemetry_.occupancy_est     = occupancy_est_;
        telemetry_.regs_per_thread   = regs_per_thread_;
        telemetry_.local_spill_bytes = local_spill_bytes_;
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
    bool grow_inline_pool(uint32_t s, size_t need_floats, std::string* err) {
        size_t new_cap = std::max(need_floats, inline_pool_cap_[s] * 2u);
        const uint64_t new_bytes = static_cast<uint64_t>(new_cap) * sizeof(float);
        const uint64_t cur_bytes = static_cast<uint64_t>(inline_pool_cap_[s]) * sizeof(float);
        if (vram_allocated_bytes_ - cur_bytes + new_bytes > lease_cap_bytes_) {
            if (err) *err = "CUDA inline pool growth exceeds lease_cap_bytes";
            return false;
        }
        float* new_d = nullptr;
        float* new_h = nullptr;
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&new_d), new_bytes), "grow d_inline_pool", err)) return false;
        if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&new_h), new_bytes, cudaHostAllocDefault),
                     "grow h_inline_pool", err)) {
            cudaFree(new_d);
            return false;
        }
        if (d_inline_pool_[s]) {
            cudaFree(d_inline_pool_[s]);
            vram_allocated_bytes_ -= cur_bytes;
        }
        if (h_inline_pinned_[s]) cudaFreeHost(h_inline_pinned_[s]);
        d_inline_pool_[s] = new_d;
        h_inline_pinned_[s] = new_h;
        inline_pool_cap_[s] = new_cap;
        vram_allocated_bytes_ += new_bytes;
        return true;
    }

    void finalize_slot(uint32_t s, BatchOutputItem* out_items, BatchProfileStats* stats) {
        const uint32_t n = slot_ready_count_[s];
        const bool shadow = slot_shadow_only_[s];
        if (n > 0u && out_items) {
            std::memcpy(out_items, h_out_pinned_[s], static_cast<size_t>(n) * sizeof(BatchOutputItem));
        }
        telemetry_.batches_completed += 1u;
        float h2d_ms = 0.0f, kern_ms = 0.0f, d2h_ms = 0.0f, tot_ms = 0.0f;
        uint32_t stale_sum = 0u, nonfin_sum = 0u, eval_sum = 0u, prim_sum = 0u, alt_sum = 0u, park_sum = 0u;
        if (n > 0u) {
            if (slot_sampled_timing_[s]) {
                cudaEventElapsedTime(&h2d_ms, ev_start_[s], ev_h2d_[s]);
                cudaEventElapsedTime(&kern_ms, ev_h2d_[s], ev_kern_[s]);
                cudaEventElapsedTime(&d2h_ms, ev_kern_[s], ev_d2h_[s]);
                cudaEventElapsedTime(&tot_ms, ev_start_[s], ev_d2h_[s]);
                last_h2d_ms_ = h2d_ms; last_kern_ms_ = kern_ms; last_d2h_ms_ = d2h_ms; last_tot_ms_ = tot_ms;
            } else {
                h2d_ms = last_h2d_ms_; kern_ms = last_kern_ms_; d2h_ms = last_d2h_ms_; tot_ms = last_tot_ms_;
            }
            const uint64_t d2h_b = static_cast<uint64_t>(n) * (sizeof(BatchOutputItem) + sizeof(uint32_t));
            telemetry_.h2d_ms            += h2d_ms;
            telemetry_.kernel_ms         += kern_ms;
            telemetry_.d2h_ms            += d2h_ms;
            telemetry_.h2d_bytes         += slot_h2d_bytes_[s];
            telemetry_.h2d_bytes_raw_equiv += slot_h2d_raw_equiv_[s];
            telemetry_.d2h_bytes         += d2h_b;
            const BatchOutputItem* src = h_out_pinned_[s];
            const uint32_t* evs = h_eval_pinned_[s];
            for (uint32_t i = 0; i < n; ++i) {
                stale_sum += src[i].stale_hint_misses;
                if (src[i].nonfinite_rejected) ++nonfin_sum;
                if (src[i].emitted_primary) ++prim_sum;
                if (src[i].emitted_alt)     ++alt_sum;
                if (src[i].new_status == FrontierStatus::PARKED) ++park_sum;
                eval_sum += evs[i];
            }
            telemetry_.evaluated_candidates += eval_sum;
            telemetry_.emitted_primary      += prim_sum;
            telemetry_.emitted_alt          += alt_sum;
            telemetry_.discarded_nonfinite  += nonfin_sum;
            telemetry_.discarded_stale      += stale_sum;
            telemetry_.parked_items         += park_sum;
        }
        if (stats) {
            *stats = BatchProfileStats{};
            if (n > 0u) {
                stats->stage_upload_ms  = h2d_ms;
                stats->stage_compute_ms = kern_ms;
                stats->stage_publish_ms = d2h_ms;
                stats->total_ms         = tot_ms;
                stats->bytes_h2d        = slot_h2d_bytes_[s];
                stats->bytes_d2h        = static_cast<uint64_t>(n) * (sizeof(BatchOutputItem) + sizeof(uint32_t));
                stats->stale_hint_misses = stale_sum;
                stats->nonfinite_rejects = nonfin_sum;
                stats->useful_candidates = eval_sum;
                if (!shadow) stats->committed_occurrences = prim_sum + alt_sum;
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
    bool         upload_event_busy_ = false;
    bool         use_compact_h2d_ = true;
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
    uint64_t     slab_meta_ver_ = 1ULL;
    uint64_t     slot_slab_meta_ver_[kNumAsyncSlots]{};
    bool         slot_busy_[kNumAsyncSlots]{};
    uint64_t     slot_ticket_[kNumAsyncSlots]{};
    uint32_t     slot_ready_count_[kNumAsyncSlots]{};
    bool         slot_shadow_only_[kNumAsyncSlots]{};
    uint64_t     slot_h2d_bytes_[kNumAsyncSlots]{};
    uint64_t     slot_h2d_raw_equiv_[kNumAsyncSlots]{};
    cudaEvent_t  ev_start_[kNumAsyncSlots]{};
    cudaEvent_t  ev_h2d_[kNumAsyncSlots]{};
    cudaEvent_t  ev_kern_[kNumAsyncSlots]{};
    cudaEvent_t  ev_d2h_[kNumAsyncSlots]{};
    bool         slot_sampled_timing_[kNumAsyncSlots]{};
    float        last_h2d_ms_  = 0.0f;
    float        last_kern_ms_ = 0.0f;
    float        last_d2h_ms_  = 0.0f;
    float        last_tot_ms_  = 0.0f;

    uint64_t*            d_slab_gen_slot_[kNumAsyncSlots]{};
    uint32_t*            d_slab_valid_len_slot_[kNumAsyncSlots]{};
    ActId*               d_slab_act_ids_   = nullptr;
    uint16_t*            d_slab_z_fp16_    = nullptr;
    ModelWeightsPacket*  d_models_         = nullptr;
    float*               d_proj32_         = nullptr;
    float*               d_q16_            = nullptr;

    uint64_t*            h_slab_gen_pinned_ = nullptr;
    uint32_t*            h_slab_len_pinned_ = nullptr;
    uint64_t*            h_slab_gen_slot_[kNumAsyncSlots]{};
    uint32_t*            h_slab_len_slot_[kNumAsyncSlots]{};
    PreparedContextItem* d_items_[kNumAsyncSlots]{};
    cuda_detail::CudaCompactContextItem* d_compact_items_[kNumAsyncSlots]{};
    float*               d_inline_pool_[kNumAsyncSlots]{};
    size_t               inline_pool_cap_[kNumAsyncSlots]{};
    BatchOutputItem*     d_out_items_[kNumAsyncSlots]{};
    uint32_t*            d_eval_cands_[kNumAsyncSlots]{};
    PreparedContextItem* h_items_pinned_[kNumAsyncSlots]{};
    cuda_detail::CudaCompactContextItem* h_compact_pinned_[kNumAsyncSlots]{};
    float*               h_inline_pinned_[kNumAsyncSlots]{};
    BatchOutputItem*     h_out_pinned_[kNumAsyncSlots]{};
    uint32_t*            h_eval_pinned_[kNumAsyncSlots]{};
    bool supports_device_sig() const override {
        const char* dis = std::getenv("V4_DISABLE_GPU_SIG");
        return initialized_ && !(dis && dis[0] == '1');
    }

    bool ensure_sig_buffers(uint32_t need_count, std::string* err) {
        if (!stream_sig_) {
            if (!cuda_ok(cudaStreamCreateWithFlags(&stream_sig_, cudaStreamNonBlocking), "create stream_sig", err)) {
                return false;
            }
        }
        if (!d_sig_snap_) {
            if (!cuda_ok(cudaMalloc(&d_sig_snap_, sizeof(DeviceSigBankSnapshot)), "cudaMalloc(d_sig_snap)", err)) {
                return false;
            }
        }
        if (need_count > sig_batch_cap_) {
            const uint32_t new_cap = std::max<uint32_t>(64u, need_count);
            if (d_sig_z_)         { cudaFree(d_sig_z_);            d_sig_z_         = nullptr; }
            if (d_sig_out_)       { cudaFree(d_sig_out_);          d_sig_out_       = nullptr; }
            if (h_sig_z_pinned_)  { cudaFreeHost(h_sig_z_pinned_); h_sig_z_pinned_  = nullptr; }
            if (h_sig_out_pinned_){ cudaFreeHost(h_sig_out_pinned_); h_sig_out_pinned_ = nullptr; }
            if (!cuda_ok(cudaMalloc(&d_sig_z_, static_cast<size_t>(new_cap) * V4_DIM * sizeof(float)), "cudaMalloc(d_sig_z)", err)) return false;
            if (!cuda_ok(cudaMalloc(&d_sig_out_, static_cast<size_t>(new_cap) * sizeof(DeviceSigQueryResult)), "cudaMalloc(d_sig_out)", err)) return false;
            if (!cuda_ok(cudaHostAlloc(&h_sig_z_pinned_, static_cast<size_t>(new_cap) * V4_DIM * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc(h_sig_z)", err)) return false;
            if (!cuda_ok(cudaHostAlloc(&h_sig_out_pinned_, static_cast<size_t>(new_cap) * sizeof(DeviceSigQueryResult), cudaHostAllocDefault), "cudaHostAlloc(h_sig_out)", err)) return false;
            sig_batch_cap_ = new_cap;
        }
        return true;
    }

    bool sync_sig_bank_snapshot(const DeviceSigBankSnapshot& snap, std::string* err) override {
        if (!initialized_) return false;
        if (snap.version != 0ULL && snap.version == uploaded_sig_version_ && d_sig_snap_) return true;
        if (!ensure_sig_buffers(64u, err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(d_sig_snap_, &snap, sizeof(DeviceSigBankSnapshot),
                                     cudaMemcpyHostToDevice, stream_sig_), "upload d_sig_snap", err)) {
            return false;
        }
        uploaded_sig_version_ = snap.version;
        telemetry_.h2d_bytes += sizeof(DeviceSigBankSnapshot);
        return true;
    }

    bool eval_sig_batch_device(const float* z_heads_host,
                               uint32_t count,
                               bool in_silence,
                               DeviceSigQueryResult* out_host,
                               std::string* err) override {
        if (!initialized_ || !d_sig_snap_ || !z_heads_host || !out_host || count == 0u) return false;
        if (!ensure_sig_buffers(count, err)) return false;
        const size_t z_bytes = static_cast<size_t>(count) * V4_DIM * sizeof(float);
        const size_t o_bytes = static_cast<size_t>(count) * sizeof(DeviceSigQueryResult);
        std::memcpy(h_sig_z_pinned_, z_heads_host, z_bytes);
        if (!cuda_ok(cudaMemcpyAsync(d_sig_z_, h_sig_z_pinned_, z_bytes,
                                     cudaMemcpyHostToDevice, stream_sig_), "sig H2D", err)) return false;
        cuda_detail::sig_query_batch_kernel<<<count, 128u, 0, stream_sig_>>>(
            d_sig_snap_, d_sig_z_, count, in_silence ? 1u : 0u, d_sig_out_);
        if (!cuda_ok(cudaGetLastError(), "sig_query_batch_kernel launch", err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(h_sig_out_pinned_, d_sig_out_, o_bytes,
                                     cudaMemcpyDeviceToHost, stream_sig_), "sig D2H", err)) return false;
        if (!cuda_ok(cudaStreamSynchronize(stream_sig_), "sig stream sync", err)) return false;
        std::memcpy(out_host, h_sig_out_pinned_, o_bytes);
        return true;
    }

    BackendTelemetry     telemetry_{};
    cudaStream_t         stream_sig_           = nullptr;
    DeviceSigBankSnapshot* d_sig_snap_         = nullptr;
    float*               d_sig_z_              = nullptr;
    DeviceSigQueryResult* d_sig_out_           = nullptr;
    float*               h_sig_z_pinned_       = nullptr;
    DeviceSigQueryResult* h_sig_out_pinned_    = nullptr;
    uint32_t             sig_batch_cap_        = 0u;
    uint64_t             uploaded_sig_version_ = 0ULL;
};

}  // namespace

int cuda_reserve_gpus(const std::vector<int>& ordinals) {
    std::string sock, err;
    const int need = gpu_lease::discover(&sock, &err);  // the one discovery decision
    if (need == 0) return 0;  // no extra CUDA calls without a daemon
    if (need < 0) {
        std::fprintf(stderr, "[gpu-lease] ERROR: %s\n", err.c_str());
        return gpu_lease::kExitError;
    }
    std::vector<int> physical;
    for (const int ordinal : ordinals) {
        // Querying the PCI bus id creates no CUDA context. It already accounts for
        // CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER.
        char bus_id[32] = {};
        const cudaError_t e = cudaDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof(bus_id)), ordinal);
        if (e == cudaErrorInvalidDevice || e == cudaErrorNoDevice) {
            (void)cudaGetLastError();
            continue;  // no such GPU: cudaSetDevice reports it
        }
        const int index = (e == cudaSuccess) ? gpu_lease::pci_index(bus_id) : -1;
        if (index < 0) {
            std::fprintf(stderr, "[gpu-lease] ERROR: cannot identify CUDA device %d (%s).\n",
                         ordinal, e == cudaSuccess ? bus_id : cudaGetErrorString(e));
            return gpu_lease::kExitError;
        }
        physical.push_back(index);
    }
    return gpu_lease::acquire_on(sock, physical);
}

std::unique_ptr<IBatchBackend> create_cuda_backend() {
    return std::unique_ptr<IBatchBackend>(new CudaBatchBackend());
}

}  // namespace v4
