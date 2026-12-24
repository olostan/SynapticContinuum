// SynapticContinuum V4 — Apple Metal (MSL 3.2) unified-memory backend (Wave B1.2).
// Runtime shader compile via newLibraryWithSource (MTLLanguageVersion3_2);
// zero xcrun metal CLI dependency; MTLResourceStorageModeShared buffers.
// Double-buffered async command staging (submit_batch_async / poll / wait).
//
// C5 contract: coarse SlabReadLease validated on host at dispatch;
// ZERO per-row/per-thread lease atomics inside Metal compute kernels.

#include "metal_backend.hpp"
#include "metal_shader_src.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace v4 {

namespace {

constexpr uint64_t kDefaultMetalLeaseCapBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;  // <= 4 GiB
constexpr uint32_t kAsyncSlots = 2u;

struct V4MetalParamsHost {
    uint32_t n_slabs              = 0;
    uint32_t rows_per_slab        = 0;
    uint32_t max_model_slots      = 0;
    uint32_t proj32_is_identity   = 1;
    uint32_t ready_count          = 0;
    uint32_t pred_law             = 0;
    uint32_t sel_law              = 1;
    uint32_t feature_law          = 1;
    uint32_t tangent_control      = 0;
    uint32_t shadow_only          = 0;
    uint32_t output_slab_id       = V4_NO_SLOT;
    uint32_t output_row_offset    = 0;
    uint32_t output_capacity      = 0;
    uint32_t cadence_q_grant      = 1;
    uint64_t batch_lifetime_ms    = 0;
    uint64_t reserved_id_ns_epoch = 0;
    uint64_t reserved_id_base_seq = 0;
    uint64_t batch_id             = 0;
    float    mod_m[6]             = {0, 0, 0, 0, 0, 0};
    float    cadence_c0_ms        = V4_CADENCE_C0_MS;
    float    t1_alt_margin        = 0.15f;
    uint32_t reserved1[2]         = {0, 0};
};

constexpr uint32_t kNoInlineOff = 0xFFFFFFFFu;

struct MetalCompactP1Meta {
    PhysHint z_hint;
    ActId    z_act_id;
    PhysHint y_hint;
    ActId    y_act_id;
    float    dt_ms             = 0.0f;
    float    score             = 0.0f;
    uint8_t  valid             = 0;
    uint8_t  is_summary        = 0;
    uint8_t  scope_compatible  = 1;
    uint8_t  domain_compatible = 1;
    uint32_t z_inline_off      = kNoInlineOff;
    uint32_t y_inline_off      = kNoInlineOff;
};

struct MetalCompactContextItem {
    FrontierDesc       frontier;
    ContextSlotRef     slots[V4_F1_SLOTS];
    MetalCompactP1Meta p1_candidates[V4_P1_MAX_CANDS];
    float              p1_dt_ms[V4_P1_MAX_CANDS];
    float              a1_priming[V4_A1_SLOT_CAP];
    float              a2_rep_hab;
    float              d1_disp_offset;
    float              h_vec[V4_H_MAX_DIM];
    uint64_t           h_mask;
    uint32_t           h_dim;
    uint32_t           h_version;
    float              horizon_ms;
    uint8_t            horizon_known;
    uint8_t            has_recent_disp;
    uint16_t           reserved;
    uint32_t           model_slot_idx;
    float              recent_dt_ms;
    uint32_t           recent_disp_off;
    // Gen-2 F2 tail metadata
    float              horizon_log_dt;
    float              horizon_fine_dt;
    uint8_t            horizon_domain_compat;
    uint8_t            frontier_scope_kind;
    uint8_t            active_rel_flags;
    uint8_t            reserved_f2;
    float              rel_summary[8];
    float              route_density[V4_DISCOVERY_ROUTE_COUNT];
};

// Frozen Gen-2 ABI static assertions
static_assert(sizeof(V4MetalParamsHost)   == 128,   "V4MetalParamsHost size mismatch");
static_assert(sizeof(FrontierDesc)        == 216,   "FrontierDesc size mismatch");
static_assert(sizeof(ContextSlotRef)      == 120,   "ContextSlotRef size mismatch");
static_assert(sizeof(PreparedContextItem) == 11672, "PreparedContextItem size mismatch");
static_assert(sizeof(BatchOutputItem)     == 2208,  "BatchOutputItem size mismatch");
static_assert(sizeof(MetalCompactContextItem) < 2560, "MetalCompactContextItem too large");

class MetalBatchBackend final : public IBatchBackend {
public:
    MetalBatchBackend() {
        for (uint32_t s = 0; s < kAsyncSlots; ++s) {
            slot_busy_[s] = false;
            slot_done_[s].store(false, std::memory_order_relaxed);
            slot_err_[s].store(false, std::memory_order_relaxed);
            slot_ticket_[s] = 0;
            slot_ready_count_[s] = 0;
            slot_shadow_only_[s] = 0;
            slot_gpu_ms_[s] = 0.0;
            slot_cb_[s] = nil;
        }
    }
    ~MetalBatchBackend() override { shutdown(); }

    const char* name() const override { return "metal"; }

    bool init(const BackendInitConfig& cfg, std::string* err) override {
        shutdown();
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) {
                if (err) *err = "No Metal device available";
                return false;
            }
            const char* dname = [[device_ name] UTF8String];
            device_name_ = dname ? dname : "Apple Metal GPU";

            queue_ = [device_ newCommandQueue];
            if (!queue_) {
                if (err) *err = "Failed to create Metal command queue";
                return false;
            }

            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_2;
            NSError* cerr = nil;
            NSString* src = [NSString stringWithUTF8String:metal_detail::kV4MetalShaderSource];
            id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:opts error:&cerr];
            if (!lib) {
                if (err) {
                    *err = std::string("MSL 3.2 compile failed: ") +
                           (cerr ? [[cerr localizedDescription] UTF8String] : "unknown");
                }
                return false;
            }

            auto make_pso = [&](const char* fn_name) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
                if (!fn) {
                    if (err) *err = std::string("Missing Metal kernel: ") + fn_name;
                    return nil;
                }
                NSError* perr = nil;
                id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&perr];
                if (!pso && err) {
                    *err = std::string("Pipeline creation failed for ") + fn_name + ": " +
                           (perr ? [[perr localizedDescription] UTF8String] : "unknown");
                }
                return pso;
            };

            pso_abi_check_    = make_pso("v4_abi_check");
            pso_exec_         = make_pso("v4_execute_batch_kernel");
            pso_exec_compact_ = make_pso("v4_execute_batch_compact_kernel");
            if (!pso_abi_check_ || !pso_exec_ || !pso_exec_compact_) return false;

            const char* no_compact_env = std::getenv("V4_METAL_NO_COMPACT_H2D");
            use_compact_h2d_ = !(no_compact_env && no_compact_env[0] == '1');

            if (!verify_msl_abi(err)) {
                shutdown();
                return false;
            }

            cfg_ = cfg;
            uint64_t recommended = 0;
            if ([device_ respondsToSelector:@selector(recommendedMaxWorkingSetSize)]) {
                recommended = static_cast<uint64_t>([device_ recommendedMaxWorkingSetSize]);
            }
            uint64_t cap = (cfg.lease_cap_bytes > 0) ? cfg.lease_cap_bytes : kDefaultMetalLeaseCapBytes;
            if (recommended > cfg.headroom_bytes) {
                cap = std::min<uint64_t>(cap, recommended - cfg.headroom_bytes);
            }
            lease_cap_bytes_ = cap;

            const size_t total_rows = size_t(cfg.n_slabs) * size_t(cfg.rows_per_slab);
            const size_t b_gen   = size_t(cfg.n_slabs) * sizeof(uint64_t);
            const size_t b_vlen  = size_t(cfg.n_slabs) * sizeof(uint32_t);
            const size_t b_ids   = total_rows * sizeof(ActId);
            const size_t b_z     = total_rows * V4_DIM * sizeof(uint16_t);
            const size_t b_p32   = V4_PROJ32_DIM * V4_DIM * sizeof(float);
            const size_t b_q16   = V4_Q16_DIM * V4_DIM * sizeof(float);
            const size_t b_mod   = size_t(cfg.max_model_slots) * sizeof(ModelWeightsPacket);
            const size_t b_items = use_compact_h2d_
                ? (size_t(cfg.max_batch_items) * sizeof(MetalCompactContextItem))
                : (size_t(cfg.max_batch_items) * sizeof(PreparedContextItem));
            const size_t init_inline_floats = use_compact_h2d_
                ? std::min<size_t>(size_t(cfg.max_batch_items) * V4_DIM, 4ULL * 1024ULL * 1024ULL)
                : 0u;
            const size_t b_out   = size_t(cfg.max_batch_items) * sizeof(BatchOutputItem);
            const size_t b_eval  = size_t(cfg.max_batch_items) * sizeof(uint32_t);
            const size_t total_req = b_gen + b_vlen + b_ids + b_z + b_p32 + b_q16 + b_mod +
                                     kAsyncSlots * (sizeof(V4MetalParamsHost) + b_items +
                                                    init_inline_floats * sizeof(float) + b_out + b_eval);

            if (total_req > lease_cap_bytes_) {
                if (err) {
                    *err = "Metal requested buffers (" + std::to_string(total_req) +
                           " B) exceed lease cap (" + std::to_string(lease_cap_bytes_) + " B)";
                }
                return false;
            }

            auto mk = [&](size_t bytes) -> id<MTLBuffer> {
                size_t alloc = std::max<size_t>(bytes, 64u);
                id<MTLBuffer> buf = [device_ newBufferWithLength:alloc
                                                         options:MTLResourceStorageModeShared];
                if (buf) std::memset([buf contents], 0, [buf length]);
                return buf;
            };

            buf_slab_ids_ = mk(b_ids);
            buf_slab_z_   = mk(b_z);
            buf_proj32_   = mk(b_p32);
            buf_q16_      = mk(b_q16);
            buf_models_   = mk(b_mod);

            bool ok = (buf_slab_ids_ && buf_slab_z_ && buf_proj32_ && buf_q16_ && buf_models_);
            for (uint32_t s = 0; s < kAsyncSlots; ++s) {
                buf_slab_gen_[s] = mk(b_gen);
                buf_slab_len_[s] = mk(b_vlen);
                buf_params_[s] = mk(sizeof(V4MetalParamsHost));
                buf_items_[s]  = mk(b_items);
                buf_out_[s]    = mk(b_out);
                buf_eval_[s]   = mk(b_eval);
                buf_inline_pool_[s] = use_compact_h2d_ ? mk(init_inline_floats * sizeof(float)) : nil;
                inline_pool_cap_[s] = use_compact_h2d_ ? init_inline_floats : 0u;
                ok = ok && (buf_slab_gen_[s] && buf_slab_len_[s] &&
                            buf_params_[s] && buf_items_[s] && buf_out_[s] && buf_eval_[s]);
                if (use_compact_h2d_) ok = ok && (buf_inline_pool_[s] != nil);
            }
            if (!ok) {
                if (err) *err = "Failed to allocate Metal shared buffers";
                shutdown();
                return false;
            }

            proj32_is_identity_ = 1u;
            host_slab_gen_.assign(cfg.n_slabs, 0ULL);
            host_slab_len_.assign(cfg.n_slabs, 0u);
            ready_ = true;
            return true;
        }
    }

    void shutdown() override {
        // Wait for any in-flight command buffers before releasing Metal buffers
        for (uint32_t s = 0; s < kAsyncSlots; ++s) {
            if (slot_cb_[s]) {
                [slot_cb_[s] waitUntilCompleted];
                slot_cb_[s] = nil;
            }
            slot_busy_[s] = false;
            slot_done_[s].store(false, std::memory_order_relaxed);
            slot_err_[s].store(false, std::memory_order_relaxed);
        }
        @autoreleasepool {
            for (uint32_t s = 0; s < kAsyncSlots; ++s) {
                buf_slab_gen_[s]    = nil;
                buf_slab_len_[s]    = nil;
                buf_params_[s]      = nil;
                buf_items_[s]       = nil;
                buf_out_[s]         = nil;
                buf_eval_[s]        = nil;
                buf_inline_pool_[s] = nil;
                inline_pool_cap_[s] = 0u;
            }
            buf_slab_ids_     = nil;
            buf_slab_z_       = nil;
            buf_proj32_       = nil;
            buf_q16_          = nil;
            buf_models_       = nil;
            pso_abi_check_    = nil;
            pso_exec_         = nil;
            pso_exec_compact_ = nil;
            queue_         = nil;
            device_        = nil;
            ready_         = false;
            host_slab_gen_.clear();
            host_slab_len_.clear();
        }
    }

    bool upload_slab_meta_and_rows(uint32_t slab_id,
                                   uint64_t gen,
                                   uint32_t valid_len,
                                   uint32_t row_offset,
                                   uint32_t row_count,
                                   const ActId* act_ids,
                                   const uint16_t* z_fp16,
                                   std::string* err) override {
        if (!ready_) { if (err) *err = "Metal backend not initialized"; return false; }
        if (slab_id >= cfg_.n_slabs) { if (err) *err = "slab_id out of range"; return false; }
        if (row_offset + row_count > cfg_.rows_per_slab || valid_len > cfg_.rows_per_slab) {
            if (err) *err = "slab row span out of range";
            return false;
        }
        host_slab_gen_[slab_id] = gen;
        host_slab_len_[slab_id] = valid_len;

        const size_t base = size_t(slab_id) * size_t(cfg_.rows_per_slab) + size_t(row_offset);
        if (row_count > 0 && act_ids) {
            auto* d_ids = static_cast<ActId*>([buf_slab_ids_ contents]);
            std::memcpy(d_ids + base, act_ids, size_t(row_count) * sizeof(ActId));
        }
        if (row_count > 0 && z_fp16) {
            auto* d_z = static_cast<uint16_t*>([buf_slab_z_ contents]);
            std::memcpy(d_z + base * V4_DIM, z_fp16, size_t(row_count) * V4_DIM * sizeof(uint16_t));
        }
        return true;
    }

    bool upload_model(uint32_t model_slot_idx,
                      const ModelWeightsPacket& weights,
                      std::string* err) override {
        if (!ready_) { if (err) *err = "Metal backend not initialized"; return false; }
        if (model_slot_idx >= cfg_.max_model_slots) {
            if (err) *err = "model_slot_idx out of range";
            return false;
        }
        auto* d_mod = static_cast<ModelWeightsPacket*>([buf_models_ contents]);
        std::memcpy(d_mod + model_slot_idx, &weights, sizeof(ModelWeightsPacket));
        return true;
    }

    bool upload_proj32(const GeometryProfile& geom, std::string* err) override {
        if (!ready_) { if (err) *err = "Metal backend not initialized"; return false; }
        if (!geom.validate(err)) return false;
        std::memcpy([buf_proj32_ contents], geom.proj32_mat, sizeof(geom.proj32_mat));
        std::memcpy([buf_q16_ contents], geom.q16_mat, sizeof(geom.q16_mat));
        proj32_is_identity_ = (geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED) ? 1u : 0u;
        return true;
    }

    bool submit_batch_async(const PreparedWorkQueueDescriptor& desc,
                            const PreparedContextItem* items,
                            const SlabReadLease* leases,
                            uint32_t lease_count,
                            AsyncBatchHandle& out_handle,
                            std::string* err) override {
        out_handle = AsyncBatchHandle{};
        if (!ready_) { if (err) *err = "Metal backend not initialized"; return false; }
        if (desc.ready_count > cfg_.max_batch_items) {
            if (err) *err = "ready_count exceeds max_batch_items";
            return false;
        }
        for (uint32_t i = 0; i < lease_count; ++i) {
            const SlabReadLease& L = leases[i];
            if (L.flags == 0u || L.slab_id >= cfg_.n_slabs) {
                if (err) *err = "invalid SlabReadLease at dispatch";
                return false;
            }
            if (host_slab_gen_[L.slab_id] != L.epoch_gen) {
                if (err) *err = "SlabReadLease epoch mismatch at dispatch";
                return false;
            }
        }

        uint32_t s = next_slot_;
        if (slot_busy_[s]) {
            if (err) *err = "Metal async slot busy (max 2 in-flight)";
            return false;
        }
        next_slot_ = (s + 1u) % kAsyncSlots;

        slot_t0_[s]          = std::chrono::steady_clock::now();
        slot_ready_count_[s] = desc.ready_count;
        slot_shadow_only_[s] = desc.shadow_only;
        slot_ticket_[s]      = ++next_ticket_;
        slot_gpu_ms_[s]      = 0.0;
        slot_err_msg_[s].clear();
        slot_err_[s].store(false, std::memory_order_relaxed);
        slot_done_[s].store(false, std::memory_order_relaxed);
        slot_busy_[s]        = true;

        const bool other_busy = slot_busy_[(s + 1u) % kAsyncSlots];
        const uint32_t inflight_now = other_busy ? 2u : 1u;
        telemetry_.batches_submitted += 1u;
        telemetry_.submitted_items += desc.ready_count;
        if (inflight_now > telemetry_.batches_inflight_max) telemetry_.batches_inflight_max = inflight_now;
        if (other_busy) telemetry_.overlap_batches += 1u;
        if (desc.ready_count > 0u) {
            telemetry_.batch_size_hist[v4_batch_hist_bucket(desc.ready_count)] += 1u;
        }

        if (desc.ready_count == 0u) {
            slot_t_up_[s]   = slot_t0_[s];
            slot_t_kern_[s] = slot_t0_[s];
            slot_done_[s].store(true, std::memory_order_release);
            out_handle = AsyncBatchHandle{slot_ticket_[s], s, true};
            return true;
        }

        V4MetalParamsHost P{};
        P.n_slabs              = cfg_.n_slabs;
        P.rows_per_slab        = cfg_.rows_per_slab;
        P.max_model_slots      = cfg_.max_model_slots;
        P.proj32_is_identity   = proj32_is_identity_;
        P.ready_count          = desc.ready_count;
        P.pred_law             = static_cast<uint32_t>(desc.pred_law);
        P.sel_law              = static_cast<uint32_t>(desc.sel_law);
        P.feature_law          = static_cast<uint32_t>(desc.feature_law);
        P.tangent_control      = static_cast<uint32_t>(desc.tangent_control);
        P.shadow_only          = static_cast<uint32_t>(desc.shadow_only);
        P.output_slab_id       = desc.output_slab_id;
        P.output_row_offset    = desc.output_row_offset;
        P.output_capacity      = desc.output_capacity;
        P.cadence_q_grant      = desc.cadence_q_grant;
        P.batch_lifetime_ms    = desc.batch_lifetime_ms;
        P.reserved_id_ns_epoch = desc.reserved_id_ns_epoch;
        P.reserved_id_base_seq = desc.reserved_id_base_seq;
        P.batch_id             = desc.batch_id;
        for (uint32_t i = 0; i < 6u; ++i) P.mod_m[i] = desc.mod.m[i];
        P.cadence_c0_ms        = desc.cadence_c0_ms;
        P.t1_alt_margin        = desc.t1_alt_margin;

        size_t bytes_items = size_t(desc.ready_count) * sizeof(PreparedContextItem);
        // Per-slot immutable slab metadata snapshot (zero cross-command-buffer race)
        std::memcpy([buf_slab_gen_[s] contents], host_slab_gen_.data(), host_slab_gen_.size() * sizeof(uint64_t));
        std::memcpy([buf_slab_len_[s] contents], host_slab_len_.data(), host_slab_len_.size() * sizeof(uint32_t));
        std::memcpy([buf_params_[s] contents], &P, sizeof(P));
        if (use_compact_h2d_) {
            const uint32_t n = desc.ready_count;
            const bool need_p0_disp = (desc.pred_law == PredLaw::P0);
            const bool need_p1 = (desc.pred_law == PredLaw::P1 ||
                                  desc.pred_law == PredLaw::P2A ||
                                  desc.pred_law == PredLaw::P2B);
            const uint32_t p1_slots = (desc.pred_law == PredLaw::P1) ? V4_P1_MAX_CANDS : 3u;
            size_t inline_count = 0u;
            for (uint32_t i = 0; i < n; ++i) {
                const PreparedContextItem& it = items[i];
                if (need_p1) {
                    for (uint32_t k = 0; k < p1_slots; ++k) {
                        const P1CandidateItem& pc = it.p1_candidates[k];
                        if (!pc.valid || !pc.scope_compatible || !pc.domain_compatible) continue;
                        if (!pc.z_hint.has_hint()) inline_count += V4_DIM;
                        if (!pc.y_hint.has_hint()) inline_count += V4_DIM;
                    }
                }
                if (need_p0_disp && it.has_recent_disp) inline_count += V4_DIM;
            }
            if (inline_count > inline_pool_cap_[s]) {
                size_t new_cap = std::max(inline_count, inline_pool_cap_[s] * 2u);
                id<MTLBuffer> nb = [device_ newBufferWithLength:new_cap * sizeof(float)
                                                        options:MTLResourceStorageModeShared];
                if (!nb) {
                    if (err) *err = "Failed to grow Metal inline pool buffer";
                    slot_busy_[s] = false;
                    return false;
                }
                buf_inline_pool_[s] = nb;
                inline_pool_cap_[s] = new_cap;
            }
            auto* dst_hdr = static_cast<MetalCompactContextItem*>([buf_items_[s] contents]);
            auto* dst_pool = static_cast<float*>([buf_inline_pool_[s] contents]);
            size_t pool_cursor = 0u;
            for (uint32_t i = 0; i < n; ++i) {
                const PreparedContextItem& it = items[i];
                MetalCompactContextItem& d = dst_hdr[i];
                d.frontier = it.frontier;
                std::memcpy(d.slots, it.slots, sizeof(it.slots));
                for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
                    const P1CandidateItem& pc = it.p1_candidates[k];
                    MetalCompactP1Meta& dp = d.p1_candidates[k];
                    dp.z_hint = pc.z_hint; dp.z_act_id = pc.z_act_id;
                    dp.y_hint = pc.y_hint; dp.y_act_id = pc.y_act_id;
                    dp.dt_ms = pc.dt_ms; dp.score = pc.score;
                    dp.valid = pc.valid; dp.is_summary = pc.is_summary;
                    dp.scope_compatible = pc.scope_compatible; dp.domain_compatible = pc.domain_compatible;
                    if (need_p1 && k < p1_slots && pc.valid && pc.scope_compatible && pc.domain_compatible && !pc.z_hint.has_hint()) {
                        dp.z_inline_off = static_cast<uint32_t>(pool_cursor);
                        std::memcpy(dst_pool + pool_cursor, pc.z_inline, V4_DIM * sizeof(float));
                        pool_cursor += V4_DIM;
                    } else {
                        dp.z_inline_off = kNoInlineOff;
                    }
                    if (need_p1 && k < p1_slots && pc.valid && pc.scope_compatible && pc.domain_compatible && !pc.y_hint.has_hint()) {
                        dp.y_inline_off = static_cast<uint32_t>(pool_cursor);
                        std::memcpy(dst_pool + pool_cursor, pc.y_inline, V4_DIM * sizeof(float));
                        pool_cursor += V4_DIM;
                    } else {
                        dp.y_inline_off = kNoInlineOff;
                    }
                }
                std::memcpy(d.p1_dt_ms, it.p1_dt_ms, sizeof(it.p1_dt_ms));
                std::memcpy(d.a1_priming, it.a1_priming, sizeof(it.a1_priming));
                d.a2_rep_hab = it.a2_rep_hab; d.d1_disp_offset = it.d1_disp_offset;
                if (desc.pred_law == PredLaw::P2B && it.h_dim > 0u && it.h_mask != 0ULL) {
                    std::memcpy(d.h_vec, it.h_vec, sizeof(it.h_vec));
                }
                d.h_mask = it.h_mask; d.h_dim = it.h_dim; d.h_version = it.h_version;
                d.horizon_ms = it.horizon_ms; d.horizon_known = it.horizon_known;
                d.has_recent_disp = it.has_recent_disp; d.reserved = 0u;
                d.model_slot_idx = it.model_slot_idx; d.recent_dt_ms = it.recent_dt_ms;
                if (need_p0_disp && it.has_recent_disp) {
                    d.recent_disp_off = static_cast<uint32_t>(pool_cursor);
                    std::memcpy(dst_pool + pool_cursor, it.recent_disp, V4_DIM * sizeof(float));
                    pool_cursor += V4_DIM;
                } else {
                    d.recent_disp_off = kNoInlineOff;
                }
                d.horizon_log_dt        = it.horizon_log_dt;
                d.horizon_fine_dt       = it.horizon_fine_dt;
                d.horizon_domain_compat = it.horizon_domain_compat;
                d.frontier_scope_kind   = it.frontier_scope_kind;
                d.active_rel_flags      = it.active_rel_flags;
                d.reserved_f2           = 0u;
                std::memcpy(d.rel_summary, it.rel_summary, sizeof(it.rel_summary));
                std::memcpy(d.route_density, it.route_density, sizeof(it.route_density));
            }
            bytes_items = size_t(n) * sizeof(MetalCompactContextItem) + pool_cursor * sizeof(float);
        } else {
            std::memcpy([buf_items_[s] contents], items, bytes_items);
        }
        slot_h2d_bytes_[s] = uint64_t(bytes_items + sizeof(V4MetalParamsHost));
        slot_h2d_raw_equiv_[s] = uint64_t(size_t(desc.ready_count) * sizeof(PreparedContextItem) + sizeof(V4MetalParamsHost));
        slot_t_up_[s] = std::chrono::steady_clock::now();

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(use_compact_h2d_ ? pso_exec_compact_ : pso_exec_)];
            [enc setBuffer:buf_params_[s]    offset:0 atIndex:0];
            [enc setBuffer:buf_slab_gen_[s]  offset:0 atIndex:1];
            [enc setBuffer:buf_slab_len_[s]  offset:0 atIndex:2];
            [enc setBuffer:buf_slab_ids_  offset:0 atIndex:3];
            [enc setBuffer:buf_slab_z_    offset:0 atIndex:4];
            [enc setBuffer:buf_proj32_    offset:0 atIndex:5];
            [enc setBuffer:buf_q16_       offset:0 atIndex:6];
            [enc setBuffer:buf_models_    offset:0 atIndex:7];
            [enc setBuffer:buf_items_[s]  offset:0 atIndex:8];
            [enc setBuffer:buf_out_[s]    offset:0 atIndex:9];
            [enc setBuffer:buf_eval_[s]   offset:0 atIndex:10];
            if (use_compact_h2d_) {
                [enc setBuffer:buf_inline_pool_[s] offset:0 atIndex:11];
            }

            MTLSize grid = MTLSizeMake(desc.ready_count, 1, 1);
            MTLSize tgsz = MTLSizeMake(128, 1, 1);  // 4 simdgroups per batch item
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgsz];
            [enc endEncoding];

            slot_cb_[s] = cb;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done_cb) {
                if ([done_cb status] == MTLCommandBufferStatusError) {
                    NSError* cerr = [done_cb error];
                    slot_err_msg_[s] = std::string("Metal command buffer error: ") +
                                       (cerr ? [[cerr localizedDescription] UTF8String] : "unknown");
                    slot_err_[s].store(true, std::memory_order_release);
                } else {
                    const double gs = [done_cb GPUStartTime];
                    const double ge = [done_cb GPUEndTime];
                    if (ge > gs) slot_gpu_ms_[s] = (ge - gs) * 1000.0;
                }
                slot_t_kern_[s] = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    slot_done_[s].store(true, std::memory_order_release);
                }
                cv_.notify_all();
            }];
            [cb commit];
        }

        out_handle = AsyncBatchHandle{slot_ticket_[s], s, true};
        return true;
    }

    bool poll_batch_async(const AsyncBatchHandle& handle,
                          bool& out_done,
                          BatchOutputItem* out_items,
                          BatchProfileStats* stats,
                          std::string* err) override {
        out_done = false;
        if (!handle.valid || handle.slot >= kAsyncSlots || !slot_busy_[handle.slot] ||
            slot_ticket_[handle.slot] != handle.ticket_id) {
            if (err) *err = "invalid AsyncBatchHandle";
            return false;
        }
        const uint32_t s = handle.slot;
        const auto tw0 = std::chrono::steady_clock::now();
        telemetry_.poll_calls += 1u;
        if (!slot_done_[s].load(std::memory_order_acquire)) {
            telemetry_.poll_not_ready += 1u;
            const auto tw1 = std::chrono::steady_clock::now();
            telemetry_.poll_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            return true;
        }
        const auto tw1 = std::chrono::steady_clock::now();
        telemetry_.poll_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        out_done = true;
        return finalize_slot(s, out_items, stats, err);
    }

    bool wait_batch_async(const AsyncBatchHandle& handle,
                          BatchOutputItem* out_items,
                          BatchProfileStats* stats,
                          std::string* err) override {
        if (!handle.valid || handle.slot >= kAsyncSlots || !slot_busy_[handle.slot] ||
            slot_ticket_[handle.slot] != handle.ticket_id) {
            if (err) *err = "invalid AsyncBatchHandle";
            return false;
        }
        const uint32_t s = handle.slot;
        const auto tw0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return slot_done_[s].load(std::memory_order_acquire); });
        }
        const auto tw1 = std::chrono::steady_clock::now();
        telemetry_.poll_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        return finalize_slot(s, out_items, stats, err);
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
        m.backend_name    = "metal";
        m.device_name     = device_name_;
        m.unified_memory  = true;
        m.lease_cap_bytes = lease_cap_bytes_;
        m.max_model_slots = cfg_.max_model_slots;
        m.max_slabs       = cfg_.n_slabs;
        m.rows_per_slab   = cfg_.rows_per_slab;
        if (device_) {
            if ([device_ respondsToSelector:@selector(recommendedMaxWorkingSetSize)]) {
                m.vram_total_bytes = static_cast<uint64_t>([device_ recommendedMaxWorkingSetSize]);
            }
            m.vram_allocated_bytes = current_allocated_bytes();
            m.vram_free_bytes = (m.vram_total_bytes > m.vram_allocated_bytes)
                ? (m.vram_total_bytes - m.vram_allocated_bytes) : 0ULL;
        }
        return m;
    }

    BackendTelemetry query_telemetry() const override {
        BackendTelemetry t = telemetry_;
        t.alloc_bytes = current_allocated_bytes();
        t.lease_cap_bytes = lease_cap_bytes_;
        if (device_ && [device_ respondsToSelector:@selector(recommendedMaxWorkingSetSize)]) {
            t.vram_total_bytes = static_cast<uint64_t>([device_ recommendedMaxWorkingSetSize]);
            t.vram_free_bytes = (t.vram_total_bytes > t.alloc_bytes)
                ? (t.vram_total_bytes - t.alloc_bytes) : 0ULL;
        }
        return t;
    }

    void reset_telemetry() override {
        telemetry_ = BackendTelemetry{};
        telemetry_.lease_cap_bytes = lease_cap_bytes_;
    }

    bool download_slab_rows(uint32_t slab_id,
                            uint32_t row_offset,
                            uint32_t row_count,
                            ActId* out_act_ids,
                            uint16_t* out_z_fp16,
                            std::string* err) override {
        if (!ready_) { if (err) *err = "Metal backend not initialized"; return false; }
        if (slab_id >= cfg_.n_slabs || row_offset + row_count > cfg_.rows_per_slab) {
            if (err) *err = "download slab span out of range";
            return false;
        }
        const size_t base = size_t(slab_id) * size_t(cfg_.rows_per_slab) + size_t(row_offset);
        if (row_count > 0 && out_act_ids) {
            const auto* d_ids = static_cast<const ActId*>([buf_slab_ids_ contents]);
            std::memcpy(out_act_ids, d_ids + base, size_t(row_count) * sizeof(ActId));
        }
        if (row_count > 0 && out_z_fp16) {
            const auto* d_z = static_cast<const uint16_t*>([buf_slab_z_ contents]);
            std::memcpy(out_z_fp16, d_z + base * V4_DIM, size_t(row_count) * V4_DIM * sizeof(uint16_t));
        }
        return true;
    }

private:
    bool finalize_slot(uint32_t s, BatchOutputItem* out_items, BatchProfileStats* stats, std::string* err) {
        const bool had_err = slot_err_[s].load(std::memory_order_acquire);
        const uint32_t rc = slot_ready_count_[s];
        const uint8_t shadow = slot_shadow_only_[s];
        const double gpu_ms = slot_gpu_ms_[s];
        const auto t0 = slot_t0_[s];
        const auto t_up = slot_t_up_[s];
        const auto t_kern = slot_t_kern_[s];

        if (had_err) {
            if (err) *err = slot_err_msg_[s];
            slot_cb_[s] = nil;
            slot_busy_[s] = false;
            return false;
        }

        const size_t bytes_out   = size_t(rc) * sizeof(BatchOutputItem);
        const auto t_copy0 = std::chrono::steady_clock::now();
        if (rc > 0 && out_items) {
            std::memcpy(out_items, [buf_out_[s] contents], bytes_out);
        }
        const auto t_end = std::chrono::steady_clock::now();

        slot_cb_[s]   = nil;
        slot_busy_[s] = false;

        const double up_ms   = std::chrono::duration<double, std::milli>(t_up - t0).count();
        const double kern_ms = (gpu_ms > 0.0)
            ? gpu_ms
            : std::chrono::duration<double, std::milli>(t_kern - t_up).count();
        // Pure host copy-out time (excludes async host poll/scheduling lag between GPU completion and finalize_slot).
        const double pub_ms  = std::chrono::duration<double, std::milli>(t_end - t_copy0).count();
        const uint64_t h2d_b = slot_h2d_bytes_[s];
        const uint64_t h2d_raw = slot_h2d_raw_equiv_[s];
        const uint64_t d2h_b = uint64_t(bytes_out + size_t(rc) * sizeof(uint32_t));

        telemetry_.batches_completed += 1u;
        telemetry_.host_prep_ms      += up_ms;
        telemetry_.h2d_ms            += up_ms;
        telemetry_.kernel_ms         += kern_ms;
        telemetry_.d2h_ms            += pub_ms;
        telemetry_.h2d_bytes         += h2d_b;
        telemetry_.h2d_bytes_raw_equiv += h2d_raw;
        telemetry_.d2h_bytes         += d2h_b;
        uint32_t eval_sum = 0u;
        if (rc > 0) {
            const auto* src = out_items ? out_items : static_cast<const BatchOutputItem*>([buf_out_[s] contents]);
            const auto* evs = static_cast<const uint32_t*>([buf_eval_[s] contents]);
            for (uint32_t i = 0; i < rc; ++i) {
                if (src[i].emitted_primary) ++telemetry_.emitted_primary;
                if (src[i].emitted_alt)     ++telemetry_.emitted_alt;
                if (src[i].new_status == FrontierStatus::PARKED) ++telemetry_.parked_items;
                telemetry_.discarded_stale     += src[i].stale_hint_misses;
                telemetry_.discarded_nonfinite += src[i].nonfinite_rejected;
                eval_sum += evs[i];
            }
            telemetry_.evaluated_candidates += eval_sum;
        }

        if (stats) {
            *stats = BatchProfileStats{};
            stats->stage_upload_ms  = up_ms;
            stats->stage_compute_ms = kern_ms;
            stats->stage_publish_ms = pub_ms;
            stats->total_ms         = std::chrono::duration<double, std::milli>(t_end - t0).count();
            stats->bytes_h2d        = h2d_b;
            stats->bytes_d2h        = d2h_b;
            stats->occupancy_est    = std::min(1.0f, float(rc) / 64.0f);
            stats->vram_allocated_bytes = current_allocated_bytes();
            stats->vram_free_bytes = (lease_cap_bytes_ > stats->vram_allocated_bytes)
                ? (lease_cap_bytes_ - stats->vram_allocated_bytes) : 0ULL;

            uint32_t committed = 0, stale = 0, nonfin = 0;
            for (uint32_t i = 0; i < rc && out_items; ++i) {
                if (out_items[i].emitted_primary && !shadow) ++committed;
                if (out_items[i].emitted_alt && !shadow) ++committed;
                stale  += out_items[i].stale_hint_misses;
                nonfin += out_items[i].nonfinite_rejected;
            }
            stats->useful_candidates     = eval_sum;
            stats->committed_occurrences = committed;
            stats->stale_hint_misses     = stale;
            stats->nonfinite_rejects     = nonfin;
        }
        return true;
    }

    uint64_t current_allocated_bytes() const {
        if (device_ && [device_ respondsToSelector:@selector(currentAllocatedSize)]) {
            return static_cast<uint64_t>([device_ currentAllocatedSize]);
        }
        return 0ULL;
    }

    bool verify_msl_abi(std::string* err) {
        id<MTLBuffer> tmp = [device_ newBufferWithLength:64 options:MTLResourceStorageModeShared];
        std::memset([tmp contents], 0, 64);
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_abi_check_];
        [enc setBuffer:tmp offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const auto* s = static_cast<const uint32_t*>([tmp contents]);
        const uint32_t expected[10] = {
            uint32_t(sizeof(ActId)),
            uint32_t(sizeof(PhysHint)),
            uint32_t(sizeof(FrontierDesc)),
            uint32_t(sizeof(ContextSlotRef)),
            uint32_t(sizeof(P1CandidateItem)),
            uint32_t(sizeof(PreparedContextItem)),
            uint32_t(sizeof(ModelWeightsPacket)),
            uint32_t(sizeof(BatchOutputItem)),
            uint32_t(sizeof(V4MetalParamsHost)),
            uint32_t(sizeof(MetalCompactContextItem)),
        };
        const char* names[10] = {
            "LogicalId", "PhysHint", "FrontierDesc", "ContextSlotRef",
            "P1CandidateItem", "PreparedContextItem", "ModelWeightsPacket",
            "BatchOutputItem", "V4MetalParams", "MetalCompactContextItem"
        };
        for (int i = 0; i < 10; ++i) {
            if (s[i] != expected[i]) {
                if (err) {
                    *err = std::string("MSL ABI size mismatch for ") + names[i] +
                           ": msl=" + std::to_string(s[i]) + " cpp=" + std::to_string(expected[i]);
                }
                return false;
            }
        }
        return true;
    }

    id<MTLDevice>               device_        = nil;
    id<MTLCommandQueue>         queue_         = nil;
    id<MTLComputePipelineState> pso_abi_check_    = nil;
    id<MTLComputePipelineState> pso_exec_         = nil;
    id<MTLComputePipelineState> pso_exec_compact_ = nil;

    id<MTLBuffer> buf_slab_ids_ = nil;
    id<MTLBuffer> buf_slab_z_   = nil;
    id<MTLBuffer> buf_proj32_   = nil;
    id<MTLBuffer> buf_q16_      = nil;
    id<MTLBuffer> buf_models_   = nil;

    id<MTLBuffer>        buf_slab_gen_[kAsyncSlots]    = {nil, nil};
    id<MTLBuffer>        buf_slab_len_[kAsyncSlots]    = {nil, nil};
    id<MTLBuffer>        buf_params_[kAsyncSlots]      = {nil, nil};
    id<MTLBuffer>        buf_items_[kAsyncSlots]       = {nil, nil};
    id<MTLBuffer>        buf_inline_pool_[kAsyncSlots] = {nil, nil};
    id<MTLBuffer>        buf_out_[kAsyncSlots]         = {nil, nil};
    id<MTLBuffer>        buf_eval_[kAsyncSlots]        = {nil, nil};
    size_t               inline_pool_cap_[kAsyncSlots]{};
    uint64_t             slot_h2d_bytes_[kAsyncSlots]{};
    uint64_t             slot_h2d_raw_equiv_[kAsyncSlots]{};
    bool                 use_compact_h2d_ = true;
    id<MTLCommandBuffer> slot_cb_[kAsyncSlots]    = {nil, nil};
    bool                 slot_busy_[kAsyncSlots]{};
    std::atomic<bool>    slot_done_[kAsyncSlots];
    std::atomic<bool>    slot_err_[kAsyncSlots];
    std::string          slot_err_msg_[kAsyncSlots];
    uint64_t             slot_ticket_[kAsyncSlots]{};
    uint32_t             slot_ready_count_[kAsyncSlots]{};
    uint8_t              slot_shadow_only_[kAsyncSlots]{};
    double               slot_gpu_ms_[kAsyncSlots]{};
    std::chrono::steady_clock::time_point slot_t0_[kAsyncSlots]{};
    std::chrono::steady_clock::time_point slot_t_up_[kAsyncSlots]{};
    std::chrono::steady_clock::time_point slot_t_kern_[kAsyncSlots]{};
    std::mutex              mu_;
    std::condition_variable cv_;
    uint32_t                next_slot_   = 0;
    uint64_t                next_ticket_ = 0;

    BackendInitConfig cfg_;
    std::string device_name_;
    uint64_t lease_cap_bytes_    = kDefaultMetalLeaseCapBytes;
    uint32_t proj32_is_identity_ = 1u;
    bool ready_ = false;
    std::vector<uint64_t> host_slab_gen_;
    std::vector<uint32_t> host_slab_len_;
    BackendTelemetry      telemetry_{};
};

}  // namespace

std::unique_ptr<IBatchBackend> create_metal_backend() {
    return std::make_unique<MetalBatchBackend>();
}

}  // namespace v4
