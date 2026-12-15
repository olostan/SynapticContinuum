// ============================================================================
// SynapticContinuum — ContinuumCore v2: Apple Metal Backend Runtime (M5 Pro)
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
//
// ============================================================================
// ACTUAL APPLE METAL ARCHITECTURAL CHALLENGES (Design Notes for M5 Pro)
// ============================================================================
// 1. Unified Memory != Zero Sync / Zero Bandwidth Cost:
//    Apple Silicon (M1–M5 Pro) shares physical LPDDR5/LPDDR5X DRAM between CPU
//    and GPU, eliminating PCIe DMA copies. However, `MTLResourceStorageModeShared`
//    still suffers CPU/GPU cache-coherency snooping, System Level Cache (SLC)
//    evictions, and strict command-buffer fence visibility rules. Therefore,
//    hot SoA page pools (`NodePage`, `ActivationPage`, `TrajectoryPage`,
//    `EdgePage`, `DimGroupPage`, `IdMapEntry`) default to
//    `MTLResourceStorageModePrivate` with explicit `MTLBlitCommandEncoder`
//    transfers ONLY at sensory/checkpoint/morpho-commit boundaries, while
//    `MetalStoragePolicy::UNIFIED_SHARED_ZERO_COPY` remains selectable for
//    controlled empirical A/B bandwidth studies.
//
// 2. Variable `threads_per_simdgroup` Across Apple GPUs:
//    Metal never guarantees warp width == 32 across all Apple/macOS GPU
//    generations. Every kernel in `backend_metal.metal` parameterizes loops
//    and `simd_sum`/`simd_max`/`simd_min` reductions via
//    `[[threads_per_simdgroup]]`, `[[thread_index_in_simdgroup]]`, and
//    `[[simdgroup_index_in_threadgroup]]`. Host dispatch dynamically queries
//    `pipelineState.threadExecutionWidth` rather than hardcoding 32.
//
// 3. MSL Lack of 64-Bit Pointer Chasing, Native `double` (fp64), & `atomic_float`:
//    - MSL forbids host-style 64-bit pointer dereferencing across independent
//      arenas; all cross-page references use O(1) open-addressing `IdMapEntry`
//      lookups and generation-checked `(page_idx, slot_idx, generation)` handles.
//    - MSL compute shaders do NOT support `double` (`fp64`) arithmetic or buffer
//      fields. C++ `double` timestamps are mirrored as `uint64_t` IEEE-754 bit
//      patterns (`*_bits`) decoded via a 53-bit relative difference helper
//      (`f64_diff_to_f32`) so large simulation clocks preserve sub-second dt.
//    - Native `atomic_float` requires Metal 3.0 (`MTLLanguageVersion3_0`);
//      `sc_atomic_add_float` selects `atomic_fetch_add_explicit` on Metal 3.0+
//      and falls back to a lock-free `atomic_uint` CAS loop on older Metal.
//
// 4. Command-Buffer Batching vs. Rare-Fork Latency:
//    Every `MTLCommandBuffer` submit + `waitUntilCompleted` incurs ~30–80 us of
//    driver/scheduler roundtrip overhead, which would dominate ContinuumCore's
//    small-batch (`batch_size >= 1`) trajectories if invoked per activation.
//    Instead, Kernel 1 (`k_metal_work_compact_and_schedule`) writes homogeneous
//    `WorkBatchHeader`s AND `MTLDispatchThreadgroupsIndirectArguments` on-device,
//    allowing K2..K6 to chain inside ONE `MTLCommandBuffer` using
//    `dispatchThreadgroupsWithIndirectBuffer:` separated by
//    `memoryBarrierWithScope:MTLBarrierScopeBuffers`. `waitUntilCompleted` is
//    issued ONLY at sensory ingress, checkpoint, and morpho-commit boundaries.
//    Rare-priority items preserve anti-starvation latency via Kernel 1's
//    dedicated rare lane without forcing synchronous per-fork host stalls.
// ============================================================================

#include "backend_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <type_traits>

// ============================================================================
// Compile-Time C++20 <-> MSL ABI Parity Verification
// ============================================================================
static_assert(sizeof(so19::continuum::v2::Handle64) == 24, "Handle64 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::IdMapEntry) == 24, "IdMapEntry ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::DimGroupPage) == 12304, "DimGroupPage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::NodeRefSlot) == 32, "NodeRefSlot ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::NodePage) == 162312, "NodePage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::ActivationPage) == 167696, "ActivationPage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::TrajectoryPage) == 27208, "TrajectoryPage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::EdgePage) == 30216, "EdgePage ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::RegionV2) == 200, "RegionV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::PhysicalSegmentV2) == 224, "PhysicalSegmentV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::SegmentMessageV2) == 184, "SegmentMessageV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::ContinuumConfigV2) == 72, "ContinuumConfigV2 ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::WorkItem) == 72, "WorkItem ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::WorkBatchHeader) == 24, "WorkBatchHeader ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::MorphoProposal) == 320, "MorphoProposal ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::NodeDeltaRecord) == 160, "NodeDeltaRecord ABI mismatch with MSL");
static_assert(sizeof(so19::continuum::v2::AccountingStats) == 208, "AccountingStats ABI mismatch with MSL");

static_assert(offsetof(so19::continuum::v2::ActivationPage, logical_id) == 16, "ActivationPage pad0 mismatch");
static_assert(offsetof(so19::continuum::v2::WorkItem, traj_logical_id) == 16, "WorkItem pad0 mismatch");
static_assert(offsetof(so19::continuum::v2::MorphoProposal, primary_node_id) == 16, "MorphoProposal pad0 mismatch");
static_assert(offsetof(so19::continuum::v2::RegionV2, freeze_mask) == 64, "RegionV2 pad0 mismatch");
static_assert(offsetof(so19::continuum::v2::SegmentMessageV2, src_act_id) == 16, "SegmentMessageV2 pad mismatch");
static_assert(offsetof(so19::continuum::v2::ContinuumConfigV2, deterministic_reduction) == 68, "ContinuumConfigV2 offset mismatch");

// Namespace implementation begins
namespace so19::continuum::v2 {

#if defined(__APPLE__) && defined(SC_ENABLE_METAL)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#if __has_feature(objc_arc)
#define SC_MTL_RETAIN(x)  (x)
#define SC_MTL_RELEASE(x) ((x) = nil)
#else
#define SC_MTL_RETAIN(x)  [(x) retain]
#define SC_MTL_RELEASE(x) do { if (x) { [(x) release]; (x) = nil; } } while (0)
#endif

namespace {

constexpr uint32_t kMaxToKResolve = 6u;
constexpr uint32_t kMaxBatchDimGroups = 8u;
constexpr uint32_t kMaxBatchSlots = OP_COUNT * kMaxBatchDimGroups;

// Host mirrors of MSL-internal dispatch & runtime structs (must match backend_metal.metal)
struct MetalDispatchParamsHost {
    WorkBatchHeader batch_header{};
    uint64_t now_time_bits = 0;
    uint32_t in_work_count = 0;
    uint32_t max_dim_groups = 4;
    uint32_t node_page_count = 0;
    uint32_t act_page_count = 0;
    uint32_t traj_page_count = 0;
    uint32_t edge_page_count = 0;
    uint32_t dim_group_page_count = 0;
    uint32_t node_map_mask = 0;
    uint32_t act_map_mask = 0;
    uint32_t traj_map_mask = 0;
    uint32_t edge_map_mask = 0;
    uint32_t max_frontier_items = 0;
    uint32_t max_seg_messages = 0;
    uint32_t max_morpho_proposals = 0;
    uint32_t max_node_deltas = 0;
    uint32_t max_weak_forks_per_traj = 0;
    uint32_t max_horizon_cap = 0;
    uint32_t rare_quota_per_batch = 16;
    uint32_t simds_per_tg_dispatch = 4;
};

struct GeomResolveScratchHost {
    uint32_t found_count = 0;
    float    min_dist = 0.0f;
    uint64_t node_ids[kMaxToKResolve]{};
    uint32_t node_pages[kMaxToKResolve]{};
    uint32_t node_slots[kMaxToKResolve]{};
    float    affinities[kMaxToKResolve]{};
};

struct MetalRuntimeStateHost {
    uint32_t next_frontier_count = 0;
    uint32_t morpho_write_idx = 0;
    uint32_t delta_write_idx = 0;
    uint32_t msg_write_idx = 0;
    uint32_t ready_work_total = 0;
    uint32_t deferred_work_count = 0;
    uint32_t active_batch_count = 0;
    uint32_t _pad0 = 0;

    uint32_t stat_ops_executed = 0;
    uint32_t stat_batches_dispatched = 0;
    uint32_t stat_frontier_enqueued = 0;
    uint32_t stat_frontier_overflow_dropped = 0;
    uint32_t stat_frontier_expired = 0;
    uint32_t stat_seg_msgs_sent = 0;
    uint32_t stat_seg_msgs_delivered = 0;
    uint32_t stat_seg_msgs_dropped = 0;
    uint32_t stat_morpho_emitted = 0;
    uint32_t stat_morpho_dropped = 0;
    uint32_t stat_weak_forks_spawned = 0;
    uint32_t stat_weak_forks_promoted = 0;
    uint32_t stat_weak_forks_expired = 0;
    uint32_t stat_retro_revisions = 0;
    uint32_t stat_retro_branches_spawned = 0;
    uint32_t stat_cross_traj_factors_used = 0;
    uint32_t stat_geom_gap_triggers = 0;
};

inline uint64_t double_to_bits(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

template <uint32_t N>
inline void normalize_arr(float* a) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < N; ++i) n2 += a[i] * a[i];
    if (n2 > 1e-10f) {
        const float inv = 1.0f / std::sqrt(n2);
        for (uint32_t i = 0; i < N; ++i) a[i] *= inv;
    }
}

inline bool work_item_equal(const so19::continuum::v2::WorkItem& a,
                            const so19::continuum::v2::WorkItem& b) {
    return a.op_type == b.op_type &&
           a.dim_group_id == b.dim_group_id &&
           a.segment_id == b.segment_id &&
           a.region_id == b.region_id &&
           a.traj_logical_id == b.traj_logical_id &&
           a.act_logical_id == b.act_logical_id &&
           a.node_logical_id == b.node_logical_id &&
           a.ready_time == b.ready_time &&
           a.expire_time == b.expire_time &&
           a.priority == b.priority &&
           a.prob_env == b.prob_env &&
           a.is_rare_protected == b.is_rare_protected &&
           a.horizon_step == b.horizon_step &&
           a.flags == b.flags;
}

std::string load_metal_source(const MetalBackendConfig& cfg) {
    if (!cfg.metal_source_override.empty()) return cfg.metal_source_override;
    std::vector<std::string> candidates;
    if (!cfg.metal_source_path.empty()) candidates.push_back(cfg.metal_source_path);
    candidates.emplace_back("src/continuum/backends/backend_metal.metal");
    candidates.emplace_back("experiments/EXP-0012-regenerative-computational-media/src/continuum/backends/backend_metal.metal");
    candidates.emplace_back("backend_metal.metal");

    for (const auto& path : candidates) {
        std::ifstream ifs(path);
        if (ifs.is_open()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    throw std::runtime_error("MetalContinuumBackend: unable to locate backend_metal.metal (no silent CPU fallback)");
}

} // namespace

struct MetalContinuumBackend::Impl {
    id<MTLDevice>              device = nil;
    id<MTLCommandQueue>        queue = nil;
    id<MTLLibrary>             library = nil;

    id<MTLComputePipelineState> pso_work_compact = nil;
    id<MTLComputePipelineState> pso_geom_predict = nil;
    id<MTLComputePipelineState> pso_hist_attn = nil;
    id<MTLComputePipelineState> pso_frontier_prop = nil;
    id<MTLComputePipelineState> pso_retro_causal = nil;
    id<MTLComputePipelineState> pso_plasticity = nil;

    // Shared ingress/egress/control buffers
    id<MTLBuffer> cfg_buf = nil;
    id<MTLBuffer> rt_state_buf = nil;
    id<MTLBuffer> regions_buf = nil;
    id<MTLBuffer> segments_buf = nil;
    id<MTLBuffer> work_in_buf = nil;
    id<MTLBuffer> work_out_buf = nil;
    id<MTLBuffer> batch_headers_buf = nil;
    id<MTLBuffer> morpho_buf = nil;
    id<MTLBuffer> deltas_buf = nil;
    id<MTLBuffer> indirect_args_buf = nil;
    id<MTLBuffer> staging_buf = nil;
    size_t        staging_cap_bytes = 0;

    // Hot page pools (Private by default, or Shared under UNIFIED_SHARED_ZERO_COPY)
    id<MTLBuffer> node_pages_buf = nil;
    id<MTLBuffer> act_pages_buf = nil;
    id<MTLBuffer> traj_pages_buf = nil;
    id<MTLBuffer> edge_pages_buf = nil;
    id<MTLBuffer> dim_group_pages_buf = nil;
    id<MTLBuffer> node_map_buf = nil;
    id<MTLBuffer> act_map_buf = nil;
    id<MTLBuffer> traj_map_buf = nil;
    id<MTLBuffer> edge_map_buf = nil;
    id<MTLBuffer> seg_msgs_buf = nil;
    id<MTLBuffer> geom_scratch_buf = nil;

    uint32_t node_map_cap = 1024;
    uint32_t act_map_cap = 16384;
    uint32_t traj_map_cap = 1024;
    uint32_t edge_map_cap = 8192;
    uint32_t max_node_deltas = 2048;

    // Active page & map counts mirrored on device
    MetalDispatchParamsHost live_params{};

    // Active single-command-buffer batch state
    id<MTLCommandBuffer>         active_cmd_buf = nil;
    id<MTLComputeCommandEncoder> active_compute_enc = nil;
    uint32_t                     encoded_batches_in_cmd = 0;
    uint64_t                     pending_h2d_bytes = 0;
    uint64_t                     pending_d2h_bytes = 0;

    id<MTLBuffer> alloc_buf(size_t bytes, MTLResourceOptions opts) {
        size_t aligned = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:opts];
        if (!b) {
            throw std::runtime_error("MetalContinuumBackend: MTLBuffer allocation failed");
        }
        return SC_MTL_RETAIN(b);
    }

    void ensure_staging(size_t needed_bytes) {
        if (needed_bytes <= staging_cap_bytes && staging_buf != nil) return;
        SC_MTL_RELEASE(staging_buf);
        staging_cap_bytes = std::max<size_t>(needed_bytes, 4096);
        staging_buf = alloc_buf(staging_cap_bytes, MTLResourceStorageModeShared);
    }

    uint64_t copy_host_to_buf(const void* src, size_t bytes, id<MTLBuffer> dst, bool is_private) {
        if (bytes == 0) return 0;
        if (!is_private) {
            std::memcpy([dst contents], src, bytes);
            return bytes;
        }
        ensure_staging(bytes);
        std::memcpy([staging_buf contents], src, bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:staging_buf sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error("MetalContinuumBackend: H2D blit failed");
            }
        }
        return bytes;
    }

    uint64_t copy_buf_to_host(id<MTLBuffer> src, void* dst, size_t bytes, bool is_private) {
        if (bytes == 0) return 0;
        if (!is_private) {
            std::memcpy(dst, [src contents], bytes);
            return bytes;
        }
        ensure_staging(bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:src sourceOffset:0 toBuffer:staging_buf destinationOffset:0 size:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error("MetalContinuumBackend: D2H blit failed");
            }
        }
        std::memcpy(dst, [staging_buf contents], bytes);
        return bytes;
    }

    void bind_canonical_arena(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:cfg_buf             offset:0 atIndex:1];
        [enc setBuffer:rt_state_buf        offset:0 atIndex:2];
        [enc setBuffer:node_pages_buf      offset:0 atIndex:3];
        [enc setBuffer:act_pages_buf       offset:0 atIndex:4];
        [enc setBuffer:traj_pages_buf      offset:0 atIndex:5];
        [enc setBuffer:edge_pages_buf      offset:0 atIndex:6];
        [enc setBuffer:dim_group_pages_buf offset:0 atIndex:7];
        [enc setBuffer:node_map_buf        offset:0 atIndex:8];
        [enc setBuffer:act_map_buf         offset:0 atIndex:9];
        [enc setBuffer:traj_map_buf        offset:0 atIndex:10];
        [enc setBuffer:edge_map_buf        offset:0 atIndex:11];
        [enc setBuffer:regions_buf         offset:0 atIndex:12];
        [enc setBuffer:segments_buf        offset:0 atIndex:13];
        [enc setBuffer:seg_msgs_buf        offset:0 atIndex:14];
        [enc setBuffer:work_in_buf         offset:0 atIndex:15];
        [enc setBuffer:work_out_buf        offset:0 atIndex:16];
        [enc setBuffer:batch_headers_buf   offset:0 atIndex:17];
        [enc setBuffer:geom_scratch_buf    offset:0 atIndex:18];
        [enc setBuffer:morpho_buf          offset:0 atIndex:19];
        [enc setBuffer:deltas_buf          offset:0 atIndex:20];
        [enc setBuffer:indirect_args_buf   offset:0 atIndex:21];
    }

    void release_all() {
        if (active_compute_enc) {
            [active_compute_enc endEncoding];
            SC_MTL_RELEASE(active_compute_enc);
        }
        SC_MTL_RELEASE(active_cmd_buf);
        SC_MTL_RELEASE(pso_work_compact);
        SC_MTL_RELEASE(pso_geom_predict);
        SC_MTL_RELEASE(pso_hist_attn);
        SC_MTL_RELEASE(pso_frontier_prop);
        SC_MTL_RELEASE(pso_retro_causal);
        SC_MTL_RELEASE(pso_plasticity);
        SC_MTL_RELEASE(cfg_buf);
        SC_MTL_RELEASE(rt_state_buf);
        SC_MTL_RELEASE(regions_buf);
        SC_MTL_RELEASE(segments_buf);
        SC_MTL_RELEASE(work_in_buf);
        SC_MTL_RELEASE(work_out_buf);
        SC_MTL_RELEASE(batch_headers_buf);
        SC_MTL_RELEASE(morpho_buf);
        SC_MTL_RELEASE(deltas_buf);
        SC_MTL_RELEASE(indirect_args_buf);
        SC_MTL_RELEASE(staging_buf);
        SC_MTL_RELEASE(node_pages_buf);
        SC_MTL_RELEASE(act_pages_buf);
        SC_MTL_RELEASE(traj_pages_buf);
        SC_MTL_RELEASE(edge_pages_buf);
        SC_MTL_RELEASE(dim_group_pages_buf);
        SC_MTL_RELEASE(node_map_buf);
        SC_MTL_RELEASE(act_map_buf);
        SC_MTL_RELEASE(traj_map_buf);
        SC_MTL_RELEASE(edge_map_buf);
        SC_MTL_RELEASE(seg_msgs_buf);
        SC_MTL_RELEASE(geom_scratch_buf);
        SC_MTL_RELEASE(library);
        SC_MTL_RELEASE(queue);
        SC_MTL_RELEASE(device);
    }
};

MetalContinuumBackend::MetalContinuumBackend(MetalBackendConfig cfg)
    : impl_(std::make_unique<Impl>()),
      cfg_(std::move(cfg)),
      placement_(BackendPlacementTable::for_backend(BackendKind::METAL_GPU)) {}

MetalContinuumBackend::~MetalContinuumBackend() {
    shutdown();
}

MetalContinuumBackend::MetalContinuumBackend(MetalContinuumBackend&&) noexcept = default;
MetalContinuumBackend& MetalContinuumBackend::operator=(MetalContinuumBackend&&) noexcept = default;

bool MetalContinuumBackend::is_available() const noexcept {
    if (initialized_ && impl_ && impl_->device != nil) return true;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        bool ok = (dev != nil);
        return ok;
    }
}

void MetalContinuumBackend::initialize(const ResourceBudget& budget, const ContinuumConfigV2& cfg) {
    shutdown();
    budget_ = budget;
    active_cfg_ = cfg;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            throw std::runtime_error("MetalContinuumBackend: no Metal GPU device available (zero silent CPU fallback)");
        }
        impl_->device = SC_MTL_RETAIN(dev);
        impl_->queue = SC_MTL_RETAIN([dev newCommandQueue]);
        if (!impl_->queue) {
            throw std::runtime_error("MetalContinuumBackend: failed to create MTLCommandQueue");
        }

        // Compile backend_metal.metal directly via newLibraryWithSource (no xcrun CLI!)
        const std::string msl_src = load_metal_source(cfg_);
        NSString* ns_src = [NSString stringWithUTF8String:msl_src.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = cfg_.enable_fast_math ? YES : NO;
        bool metal3_ok = false;
        if (@available(macOS 13.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_0;
            metal3_ok = true;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:ns_src options:opts error:&err];
#if !__has_feature(objc_arc)
        [opts release];
#endif
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown MSL compile error";
            throw std::runtime_error("MetalContinuumBackend: newLibraryWithSource failed: " + msg);
        }
        impl_->library = SC_MTL_RETAIN(lib);

        auto make_pso = [&](const char* kname) -> id<MTLComputePipelineState> {
            NSString* fn_name = [NSString stringWithUTF8String:kname];
            id<MTLFunction> fn = [impl_->library newFunctionWithName:fn_name];
            if (!fn) {
                throw std::runtime_error(std::string("MetalContinuumBackend: missing kernel ") + kname);
            }
            NSError* p_err = nil;
            id<MTLComputePipelineState> pso = [impl_->device newComputePipelineStateWithFunction:fn error:&p_err];
#if !__has_feature(objc_arc)
            [fn release];
#endif
            if (!pso) {
                std::string pmsg = p_err ? [[p_err localizedDescription] UTF8String] : "PSO error";
                throw std::runtime_error(std::string("MetalContinuumBackend: PSO creation failed for ") + kname + ": " + pmsg);
            }
            return SC_MTL_RETAIN(pso);
        };

        impl_->pso_work_compact  = make_pso("k_metal_work_compact_and_schedule");
        impl_->pso_geom_predict  = make_pso("k_metal_geom_predict_resolve");
        impl_->pso_hist_attn     = make_pso("k_metal_hist_attn_deref");
        impl_->pso_frontier_prop = make_pso("k_metal_frontier_propagate_and_fork");
        impl_->pso_retro_causal  = make_pso("k_metal_retro_causal_traverse");
        impl_->pso_plasticity    = make_pso("k_metal_plasticity_geom_and_propose");

        // Query device & dynamic SIMD widths (never hardcode 32!)
        caps_.device_name = [impl_->device.name UTF8String];
        caps_.recommended_max_working_set_bytes = impl_->device.recommendedMaxWorkingSetSize;
        caps_.max_buffer_length_bytes = impl_->device.maxBufferLength;
        caps_.has_unified_memory = impl_->device.hasUnifiedMemory;
        caps_.supports_metal_3 = metal3_ok;
        caps_.supports_atomic_float = metal3_ok;
        caps_.max_threads_per_threadgroup = static_cast<uint32_t>(impl_->pso_hist_attn.maxTotalThreadsPerThreadgroup);

        const uint32_t widths[6] = {
            static_cast<uint32_t>(impl_->pso_work_compact.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_geom_predict.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_hist_attn.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_frontier_prop.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_retro_causal.threadExecutionWidth),
            static_cast<uint32_t>(impl_->pso_plasticity.threadExecutionWidth)
        };
        caps_.min_simd_width = *std::min_element(widths, widths + 6);
        caps_.max_simd_width = *std::max_element(widths, widths + 6);

        // Allocate Shared ingress/egress rings & Private/Shared hot page pools
        const MTLResourceOptions shared_opts = MTLResourceStorageModeShared;
        const MTLResourceOptions hot_opts =
            (cfg_.storage_policy == MetalStoragePolicy::PRIVATE_HOT_WITH_SHARED_RING)
                ? MTLResourceStorageModePrivate
                : MTLResourceStorageModeShared;

        impl_->cfg_buf           = impl_->alloc_buf(sizeof(ContinuumConfigV2), shared_opts);
        impl_->rt_state_buf      = impl_->alloc_buf(sizeof(MetalRuntimeStateHost), shared_opts);
        impl_->regions_buf       = impl_->alloc_buf(sizeof(RegionV2) * MAX_REGIONS_V2, shared_opts);
        impl_->segments_buf      = impl_->alloc_buf(sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2, shared_opts);
        impl_->work_in_buf       = impl_->alloc_buf(sizeof(WorkItem) * std::max(budget_.max_frontier_items, 64u), shared_opts);
        impl_->work_out_buf      = impl_->alloc_buf(sizeof(WorkItem) * std::max(budget_.max_frontier_items, 64u), shared_opts);
        impl_->batch_headers_buf = impl_->alloc_buf(sizeof(WorkBatchHeader) * kMaxBatchSlots, shared_opts);
        impl_->morpho_buf        = impl_->alloc_buf(sizeof(MorphoProposal) * std::max(budget_.max_morpho_proposals, 64u), shared_opts);
        impl_->max_node_deltas   = std::max(budget_.max_frontier_items * 2u, 1024u);
        impl_->deltas_buf        = impl_->alloc_buf(sizeof(NodeDeltaRecord) * impl_->max_node_deltas, shared_opts);
        impl_->indirect_args_buf = impl_->alloc_buf(sizeof(MTLDispatchThreadgroupsIndirectArguments) * kMaxBatchSlots, shared_opts);

        impl_->node_pages_buf      = impl_->alloc_buf(sizeof(NodePage) * std::max(budget_.max_node_pages, 1u), hot_opts);
        impl_->act_pages_buf       = impl_->alloc_buf(sizeof(ActivationPage) * std::max(budget_.max_act_pages, 1u), hot_opts);
        impl_->traj_pages_buf      = impl_->alloc_buf(sizeof(TrajectoryPage) * std::max(budget_.max_traj_pages, 1u), hot_opts);
        impl_->edge_pages_buf      = impl_->alloc_buf(sizeof(EdgePage) * std::max(budget_.max_edge_pages, 1u), hot_opts);
        impl_->dim_group_pages_buf = impl_->alloc_buf(sizeof(DimGroupPage) * std::max(budget_.max_dim_group_pages, 1u), hot_opts);

        auto next_pow2 = [](uint32_t v) {
            uint32_t p = 256u;
            while (p < v) p <<= 1u;
            return p;
        };
        impl_->node_map_cap = next_pow2(std::max(budget_.max_node_pages, 1u) * NODE_PAGE_CAP * 2u);
        impl_->act_map_cap  = next_pow2(std::max(budget_.max_act_pages, 1u) * ACT_PAGE_CAP * 2u);
        impl_->traj_map_cap = next_pow2(std::max(budget_.max_traj_pages, 1u) * TRAJ_PAGE_CAP * 2u);
        impl_->edge_map_cap = next_pow2(std::max(budget_.max_edge_pages, 1u) * EDGE_PAGE_CAP * 2u);

        impl_->node_map_buf     = impl_->alloc_buf(sizeof(IdMapEntry) * impl_->node_map_cap, hot_opts);
        impl_->act_map_buf      = impl_->alloc_buf(sizeof(IdMapEntry) * impl_->act_map_cap, hot_opts);
        impl_->traj_map_buf     = impl_->alloc_buf(sizeof(IdMapEntry) * impl_->traj_map_cap, hot_opts);
        impl_->edge_map_buf     = impl_->alloc_buf(sizeof(IdMapEntry) * impl_->edge_map_cap, hot_opts);
        impl_->seg_msgs_buf     = impl_->alloc_buf(sizeof(SegmentMessageV2) * std::max(budget_.max_seg_messages, 64u), hot_opts);
        impl_->geom_scratch_buf = impl_->alloc_buf(
            sizeof(GeomResolveScratchHost) * std::max(budget_.max_act_pages, 1u) * ACT_PAGE_CAP, hot_opts);

        std::memcpy([impl_->cfg_buf contents], &active_cfg_, sizeof(ContinuumConfigV2));
        MetalRuntimeStateHost zero_rt{};
        std::memcpy([impl_->rt_state_buf contents], &zero_rt, sizeof(zero_rt));
    }

    impl_->live_params.max_dim_groups = std::min(std::max(cfg_.max_dim_groups, 1u), kMaxBatchDimGroups);
    impl_->live_params.max_frontier_items = budget_.max_frontier_items;
    impl_->live_params.max_seg_messages = budget_.max_seg_messages;
    impl_->live_params.max_morpho_proposals = budget_.max_morpho_proposals;
    impl_->live_params.max_node_deltas = impl_->max_node_deltas;
    impl_->live_params.max_weak_forks_per_traj = budget_.max_weak_forks_per_traj;
    impl_->live_params.max_horizon_cap = budget_.max_horizon_cap;

    initialized_ = true;
}

void MetalContinuumBackend::shutdown() {
    if (impl_) impl_->release_all();
    initialized_ = false;
}

uint64_t MetalContinuumBackend::upload_full_state(const ContinuumArenaBindings& host_arena) {
    if (!initialized_) {
        throw std::runtime_error("MetalContinuumBackend::upload_full_state called before initialize()");
    }
    const bool priv = (cfg_.storage_policy == MetalStoragePolicy::PRIVATE_HOT_WITH_SHARED_RING);
    uint64_t bytes = 0;

    if (host_arena.config) {
        active_cfg_ = *host_arena.config;
        std::memcpy([impl_->cfg_buf contents], &active_cfg_, sizeof(ContinuumConfigV2));
        bytes += sizeof(ContinuumConfigV2);
    }
    if (host_arena.regions) {
        std::memcpy([impl_->regions_buf contents], host_arena.regions, sizeof(RegionV2) * MAX_REGIONS_V2);
        bytes += sizeof(RegionV2) * MAX_REGIONS_V2;
    }
    if (host_arena.segments) {
        std::memcpy([impl_->segments_buf contents], host_arena.segments, sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2);
        bytes += sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2;
    }

    auto upload_vec = [&](const auto* vec_ptr, id<MTLBuffer> dst, uint32_t max_pages, uint32_t& out_cnt) {
        if (!vec_ptr || vec_ptr->empty()) {
            out_cnt = 0;
            return;
        }
        out_cnt = std::min<uint32_t>(static_cast<uint32_t>(vec_ptr->size()), max_pages);
        bytes += impl_->copy_host_to_buf(
            vec_ptr->data(), out_cnt * sizeof(typename std::decay_t<decltype(*vec_ptr)>::value_type), dst, priv);
    };

    upload_vec(host_arena.node_pages, impl_->node_pages_buf, budget_.max_node_pages, impl_->live_params.node_page_count);
    upload_vec(host_arena.act_pages, impl_->act_pages_buf, budget_.max_act_pages, impl_->live_params.act_page_count);
    upload_vec(host_arena.traj_pages, impl_->traj_pages_buf, budget_.max_traj_pages, impl_->live_params.traj_page_count);
    upload_vec(host_arena.edge_pages, impl_->edge_pages_buf, budget_.max_edge_pages, impl_->live_params.edge_page_count);
    upload_vec(host_arena.dim_group_pages, impl_->dim_group_pages_buf, budget_.max_dim_group_pages, impl_->live_params.dim_group_page_count);

    auto upload_map = [&](const IdMapTable* tbl, id<MTLBuffer> dst, uint32_t cap, uint32_t& out_mask) {
        if (!tbl || tbl->entries.empty()) {
            out_mask = 0;
            return;
        }
        if (tbl->entries.size() > cap) {
            throw std::runtime_error("MetalContinuumBackend: IdMapTable exceeds device map buffer capacity");
        }
        out_mask = tbl->mask;
        bytes += impl_->copy_host_to_buf(tbl->entries.data(), tbl->entries.size() * sizeof(IdMapEntry), dst, priv);
    };

    upload_map(host_arena.node_id_map, impl_->node_map_buf, impl_->node_map_cap, impl_->live_params.node_map_mask);
    upload_map(host_arena.act_id_map, impl_->act_map_buf, impl_->act_map_cap, impl_->live_params.act_map_mask);
    upload_map(host_arena.traj_id_map, impl_->traj_map_buf, impl_->traj_map_cap, impl_->live_params.traj_map_mask);
    upload_map(host_arena.edge_id_map, impl_->edge_map_buf, impl_->edge_map_cap, impl_->live_params.edge_map_mask);

    if (host_arena.seg_messages && !host_arena.seg_messages->empty()) {
        uint32_t mcnt = std::min<uint32_t>(static_cast<uint32_t>(host_arena.seg_messages->size()), budget_.max_seg_messages);
        bytes += impl_->copy_host_to_buf(host_arena.seg_messages->data(), mcnt * sizeof(SegmentMessageV2), impl_->seg_msgs_buf, priv);
    }

    device_stats_.host_to_device_bytes += bytes;
    return bytes;
}

uint64_t MetalContinuumBackend::upload_sensory_and_control_delta(
    const ContinuumArenaBindings& host_arena,
    const std::vector<WorkItem>& ingress_work,
    double native_time)
{
    if (!initialized_) {
        throw std::runtime_error("MetalContinuumBackend::upload_sensory_and_control_delta before initialize()");
    }
    uint64_t bytes = 0;
    if (host_arena.config) {
        active_cfg_ = *host_arena.config;
        std::memcpy([impl_->cfg_buf contents], &active_cfg_, sizeof(ContinuumConfigV2));
        bytes += sizeof(ContinuumConfigV2);
    }
    if (host_arena.regions) {
        std::memcpy([impl_->regions_buf contents], host_arena.regions, sizeof(RegionV2) * MAX_REGIONS_V2);
        bytes += sizeof(RegionV2) * MAX_REGIONS_V2;
    }
    if (host_arena.segments) {
        std::memcpy([impl_->segments_buf contents], host_arena.segments, sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2);
        bytes += sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2;
    }

    const uint32_t raw_cnt = static_cast<uint32_t>(ingress_work.size());
    const uint32_t n_copy = std::min<uint32_t>(raw_cnt, budget_.max_frontier_items);
    if (n_copy > 0) {
        std::memcpy([impl_->work_in_buf contents], ingress_work.data(), n_copy * sizeof(WorkItem));
        bytes += n_copy * sizeof(WorkItem);
    }
    if (raw_cnt > budget_.max_frontier_items && host_arena.stats) {
        const uint32_t dropped = raw_cnt - budget_.max_frontier_items;
        host_arena.stats->frontier_overflow_dropped += dropped;
        device_stats_.frontier_overflow_dropped += dropped;
    }
    impl_->live_params.in_work_count = n_copy;
    impl_->live_params.now_time_bits = double_to_bits(native_time);
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    rt.next_frontier_count = n_copy;
    std::memcpy([impl_->rt_state_buf contents], &rt, sizeof(rt));
    synced_frontier_snapshot_ = ingress_work;
    frontier_dirty_host_ = false;
    device_stats_.host_to_device_bytes += bytes;
    impl_->pending_h2d_bytes += bytes;
    return bytes;
}

void MetalContinuumBackend::begin_command_batch() {
    if (!initialized_) {
        throw std::runtime_error("MetalContinuumBackend::begin_command_batch before initialize()");
    }
    if (impl_->active_cmd_buf != nil) return;
    @autoreleasepool {
        impl_->active_cmd_buf = SC_MTL_RETAIN([impl_->queue commandBuffer]);
        impl_->active_compute_enc = SC_MTL_RETAIN([impl_->active_cmd_buf computeCommandEncoder]);
        impl_->bind_canonical_arena(impl_->active_compute_enc);
        impl_->encoded_batches_in_cmd = 0;
        impl_->pending_h2d_bytes = 0;
        impl_->pending_d2h_bytes = 0;
    }
}

void MetalContinuumBackend::encode_compact_and_schedule(double native_time, uint32_t ingress_work_count) {
    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;

    const uint32_t simd_w = std::max<uint32_t>(static_cast<uint32_t>(impl_->pso_geom_predict.threadExecutionWidth), 1u);
    const uint32_t tg_threads = std::min<uint32_t>(256u, caps_.max_threads_per_threadgroup);
    const uint32_t simds_per_tg = std::max<uint32_t>(tg_threads / simd_w, 1u);

    MetalDispatchParamsHost p = impl_->live_params;
    p.now_time_bits = double_to_bits(native_time);
    p.in_work_count = std::min(ingress_work_count, budget_.max_frontier_items);
    p.simds_per_tg_dispatch = simds_per_tg;
    p.batch_header = WorkBatchHeader{};

    [enc setComputePipelineState:impl_->pso_work_compact];
    [enc setBytes:&p length:sizeof(p) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    impl_->encoded_batches_in_cmd += 1;
}

void MetalContinuumBackend::encode_native_step_sequence(
    double native_time,
    bool include_retro_pass,
    bool include_plasticity_pass)
{
    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;
    const uint64_t now_bits = double_to_bits(native_time);
    const uint32_t max_dg = impl_->live_params.max_dim_groups;

    auto dispatch_op = [&](OpTypeV2 op, id<MTLComputePipelineState> pso) {
        const uint32_t simd_w = std::max<uint32_t>(static_cast<uint32_t>(pso.threadExecutionWidth), 1u);
        const uint32_t tg_threads = std::min<uint32_t>(256u, caps_.max_threads_per_threadgroup);
        const uint32_t aligned_tg = std::max(simd_w, (tg_threads / simd_w) * simd_w);

        [enc setComputePipelineState:pso];
        for (uint32_t dg = 0; dg < max_dg; ++dg) {
            const uint32_t slot = static_cast<uint32_t>(op) * max_dg + dg;
            MetalDispatchParamsHost p = impl_->live_params;
            p.now_time_bits = now_bits;
            p.batch_header.op_type = op;
            p.batch_header.dim_group_id = static_cast<uint16_t>(dg);
            p.batch_header.item_count = INVALID_U32; // Signal kernel to read device-compacted batch_headers[slot]!
            p.batch_header.batch_native_time = native_time;

            [enc setBytes:&p length:sizeof(p) atIndex:0];
            [enc dispatchThreadgroupsWithIndirectBuffer:impl_->indirect_args_buf
                                   indirectBufferOffset:slot * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                                  threadsPerThreadgroup:MTLSizeMake(aligned_tg, 1, 1)];
            impl_->encoded_batches_in_cmd += 1;
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };

    // Single-command-buffer multi-step chain with device-side buffer barriers (zero host sync!)
    dispatch_op(OP_SEGMENT_MSG_DELIVER,   impl_->pso_frontier_prop);
    dispatch_op(OP_GEOM_PREDICT_RESOLVE,  impl_->pso_geom_predict);
    dispatch_op(OP_HIST_ATTN_DEREF,       impl_->pso_hist_attn);
    dispatch_op(OP_FRONTIER_PROPAGATE,    impl_->pso_frontier_prop);
    dispatch_op(OP_WEAK_FORK_EVAL,        impl_->pso_frontier_prop);
    if (include_retro_pass) {
        dispatch_op(OP_RETRO_CAUSAL_TRAVERSE, impl_->pso_retro_causal);
    }
    if (include_plasticity_pass) {
        dispatch_op(OP_PLASTICITY_GEOM_UPD, impl_->pso_plasticity);
    }
}

void MetalContinuumBackend::encode_quiet_consolidation_pass(double native_time) {
    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;
    const uint32_t simd_w = std::max<uint32_t>(static_cast<uint32_t>(impl_->pso_plasticity.threadExecutionWidth), 1u);
    const uint32_t tg_threads = std::min<uint32_t>(256u, caps_.max_threads_per_threadgroup);
    const uint32_t aligned_tg = std::max(simd_w, (tg_threads / simd_w) * simd_w);

    [enc setComputePipelineState:impl_->pso_plasticity];
    for (uint32_t dg = 0; dg < impl_->live_params.max_dim_groups; ++dg) {
        const uint32_t slot = static_cast<uint32_t>(OP_QUIET_CONSOLIDATE) * impl_->live_params.max_dim_groups + dg;
        MetalDispatchParamsHost p = impl_->live_params;
        p.now_time_bits = double_to_bits(native_time);
        p.batch_header.op_type = OP_QUIET_CONSOLIDATE;
        p.batch_header.dim_group_id = static_cast<uint16_t>(dg);
        p.batch_header.item_count = INVALID_U32;
        p.batch_header.batch_native_time = native_time;

        [enc setBytes:&p length:sizeof(p) atIndex:0];
        [enc dispatchThreadgroupsWithIndirectBuffer:impl_->indirect_args_buf
                               indirectBufferOffset:slot * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                              threadsPerThreadgroup:MTLSizeMake(aligned_tg, 1, 1)];
        impl_->encoded_batches_in_cmd += 1;
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

MetalStepResult MetalContinuumBackend::flush_and_wait(
    bool readback_proposals_and_deltas,
    bool readback_full_stats)
{
    MetalStepResult res{};
    if (!initialized_ || impl_->active_cmd_buf == nil) return res;

    @autoreleasepool {
        if (impl_->active_compute_enc != nil) {
            [impl_->active_compute_enc endEncoding];
            SC_MTL_RELEASE(impl_->active_compute_enc);
        }
        id<MTLCommandBuffer> cb = impl_->active_cmd_buf;
        [cb commit];
        [cb waitUntilCompleted]; // Boundary synchronization ONLY!
        if (cb.error) {
            std::string msg = [cb.error.localizedDescription UTF8String];
            SC_MTL_RELEASE(impl_->active_cmd_buf);
            throw std::runtime_error("MetalContinuumBackend: GPU command buffer execution failed: " + msg);
        }
        res.gpu_kernel_time_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        SC_MTL_RELEASE(impl_->active_cmd_buf);
    }

    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    uint64_t d2h = sizeof(rt);

    res.batches_executed = impl_->encoded_batches_in_cmd;
    res.items_executed = rt.ready_work_total;
    res.morpho_proposals_ready = std::min(rt.morpho_write_idx, budget_.max_morpho_proposals);
    res.node_deltas_ready = std::min(rt.delta_write_idx, impl_->max_node_deltas);
    res.next_frontier_count = std::min(rt.next_frontier_count, budget_.max_frontier_items);

    if (readback_proposals_and_deltas) {
        d2h += res.morpho_proposals_ready * sizeof(MorphoProposal);
        d2h += res.node_deltas_ready * sizeof(NodeDeltaRecord);
    }
    if (readback_full_stats) {
        device_stats_.total_ops_executed = rt.stat_ops_executed;
        device_stats_.batches_dispatched += impl_->encoded_batches_in_cmd;
        device_stats_.frontier_enqueued = rt.stat_frontier_enqueued;
        device_stats_.frontier_overflow_dropped = rt.stat_frontier_overflow_dropped;
        device_stats_.frontier_expired = rt.stat_frontier_expired;
        device_stats_.seg_msgs_sent = rt.stat_seg_msgs_sent;
        device_stats_.seg_msgs_delivered = rt.stat_seg_msgs_delivered;
        device_stats_.seg_msgs_dropped = rt.stat_seg_msgs_dropped;
        device_stats_.morpho_proposals_emitted = rt.stat_morpho_emitted;
        device_stats_.morpho_proposals_dropped = rt.stat_morpho_dropped;
        device_stats_.weak_forks_spawned = rt.stat_weak_forks_spawned;
        device_stats_.weak_forks_promoted = rt.stat_weak_forks_promoted;
        device_stats_.weak_forks_expired = rt.stat_weak_forks_expired;
        device_stats_.retro_revisions = rt.stat_retro_revisions;
        device_stats_.retro_branches_spawned = rt.stat_retro_branches_spawned;
        device_stats_.cross_traj_factors_used = rt.stat_cross_traj_factors_used;
        device_stats_.geom_gap_growth_triggers = rt.stat_geom_gap_triggers;
    }

    device_stats_.device_to_host_bytes += d2h;
    res.host_to_device_bytes_delta = impl_->pending_h2d_bytes;
    res.device_to_host_bytes_delta = d2h;

    // Next tick's `in_work_count` is device-populated in `work_in_buf`
    impl_->live_params.in_work_count = res.next_frontier_count;
    return res;
}

uint64_t MetalContinuumBackend::download_hot_pages(ContinuumArenaBindings& host_arena) {
    if (!initialized_) return 0;
    const bool priv = (cfg_.storage_policy == MetalStoragePolicy::PRIVATE_HOT_WITH_SHARED_RING);
    uint64_t bytes = 0;

    auto download_vec = [&](auto* vec_ptr, id<MTLBuffer> src, uint32_t cnt) {
        if (!vec_ptr || cnt == 0) return;
        vec_ptr->resize(cnt);
        bytes += impl_->copy_buf_to_host(
            src, vec_ptr->data(), cnt * sizeof(typename std::decay_t<decltype(*vec_ptr)>::value_type), priv);
    };

    download_vec(host_arena.node_pages, impl_->node_pages_buf, impl_->live_params.node_page_count);
    download_vec(host_arena.act_pages, impl_->act_pages_buf, impl_->live_params.act_page_count);
    download_vec(host_arena.traj_pages, impl_->traj_pages_buf, impl_->live_params.traj_page_count);
    download_vec(host_arena.edge_pages, impl_->edge_pages_buf, impl_->live_params.edge_page_count);
    download_vec(host_arena.dim_group_pages, impl_->dim_group_pages_buf, impl_->live_params.dim_group_page_count);

    if (host_arena.segments) {
        std::memcpy(host_arena.segments, [impl_->segments_buf contents], sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2);
        bytes += sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2;
    }
    device_stats_.device_to_host_bytes += bytes;
    return bytes;
}

void MetalContinuumBackend::drain_morpho_proposals(std::vector<MorphoProposal>& out_proposals) {
    out_proposals.clear();
    if (!initialized_) return;
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    const uint32_t n = std::min(rt.morpho_write_idx, budget_.max_morpho_proposals);
    if (n == 0) return;
    out_proposals.resize(n);
    std::memcpy(out_proposals.data(), [impl_->morpho_buf contents], n * sizeof(MorphoProposal));
}

void MetalContinuumBackend::drain_node_deltas(std::vector<NodeDeltaRecord>& out_deltas) {
    out_deltas.clear();
    if (!initialized_) return;
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    const uint32_t n = std::min(rt.delta_write_idx, impl_->max_node_deltas);
    if (n == 0) return;
    out_deltas.resize(n);
    std::memcpy(out_deltas.data(), [impl_->deltas_buf contents], n * sizeof(NodeDeltaRecord));
}

void MetalContinuumBackend::drain_next_frontier_items(std::vector<WorkItem>& out_items) {
    out_items.clear();
    if (!initialized_) return;
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    const uint32_t n = std::min(rt.next_frontier_count, budget_.max_frontier_items);
    if (n == 0) return;
    out_items.resize(n);
    std::memcpy(out_items.data(), [impl_->work_in_buf contents], n * sizeof(WorkItem));
    device_stats_.device_to_host_bytes += n * sizeof(WorkItem);
}

// ----------------------------------------------------------------------------
// IContinuumBackend interface adapters (zero silent CPU fallback!)
// ----------------------------------------------------------------------------
void MetalContinuumBackend::bind_state(ContinuumV2State* state) {
    if (!state) {
        throw std::invalid_argument("MetalContinuumBackend::bind_state: null ContinuumV2State");
    }
    bound_state_ = state;
    equiv_.deterministic_reduction = state->cfg.deterministic_reduction;
    frontier_dirty_host_ = true;
    synced_frontier_snapshot_.clear();
    if (!initialized_) {
        initialize(state->budget, state->cfg);
    }
}

void MetalContinuumBackend::sync_host_to_device() {
    if (!bound_state_) {
        throw std::runtime_error("MetalContinuumBackend::sync_host_to_device: no state bound");
    }
    ContinuumArenaBindings b = ContinuumArenaBindings::from_state(*bound_state_);
    uint64_t bytes = upload_full_state(b);
    const bool host_changed = frontier_dirty_host_ ||
        bound_state_->frontier.size() != synced_frontier_snapshot_.size() ||
        !std::equal(bound_state_->frontier.begin(), bound_state_->frontier.end(),
                    synced_frontier_snapshot_.begin(), work_item_equal);
    if (host_changed) {
        bytes += upload_sensory_and_control_delta(b, bound_state_->frontier, bound_state_->native_time);
    }
    bound_state_->stats.host_to_device_bytes += bytes;
}

void MetalContinuumBackend::sync_device_to_host() {
    if (!bound_state_) {
        throw std::runtime_error("MetalContinuumBackend::sync_device_to_host: no state bound");
    }
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/true, /*readback_full_stats=*/true);
        bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
    }
    ContinuumArenaBindings b = ContinuumArenaBindings::from_state(*bound_state_);
    const uint64_t bytes = download_hot_pages(b);
    drain_next_frontier_items(bound_state_->frontier);
    synced_frontier_snapshot_ = bound_state_->frontier;
    frontier_dirty_host_ = false;
    bound_state_->stats.device_to_host_bytes += bytes + bound_state_->frontier.size() * sizeof(WorkItem);
}

std::vector<WorkBatchHeader> MetalContinuumBackend::compact_and_schedule_batches(uint32_t max_batches) {
    if (!bound_state_) {
        throw std::runtime_error("MetalContinuumBackend::compact_and_schedule_batches: no state bound");
    }
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult pending = flush_and_wait(/*readback_proposals_and_deltas=*/true, /*readback_full_stats=*/true);
        bound_state_->stats.device_to_host_bytes += pending.device_to_host_bytes_delta;
    }

    const bool host_changed = frontier_dirty_host_ ||
        bound_state_->frontier.size() != synced_frontier_snapshot_.size() ||
        !std::equal(bound_state_->frontier.begin(), bound_state_->frontier.end(),
                    synced_frontier_snapshot_.begin(), work_item_equal);

    if (host_changed) {
        ContinuumArenaBindings b = ContinuumArenaBindings::from_state(*bound_state_);
        const uint64_t h2d = upload_sensory_and_control_delta(b, bound_state_->frontier, bound_state_->native_time);
        bound_state_->stats.host_to_device_bytes += h2d;
    } else {
        // Keep scalar control config/regions/segments fresh without overwriting GPU-resident work_in_buf
        active_cfg_ = bound_state_->cfg;
        std::memcpy([impl_->cfg_buf contents], &active_cfg_, sizeof(ContinuumConfigV2));
        std::memcpy([impl_->regions_buf contents], bound_state_->regions, sizeof(RegionV2) * MAX_REGIONS_V2);
        std::memcpy([impl_->segments_buf contents], bound_state_->segments, sizeof(PhysicalSegmentV2) * MAX_SEGMENTS_V2);
        impl_->live_params.now_time_bits = double_to_bits(bound_state_->native_time);
    }

    const uint32_t input_work_count = impl_->live_params.in_work_count;
    if (input_work_count == 0) {
        return {};
    }

    begin_command_batch();
    encode_compact_and_schedule(bound_state_->native_time, input_work_count);
    const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/false, /*readback_full_stats=*/true);
    bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;

    std::vector<WorkBatchHeader> raw(kMaxBatchSlots);
    std::memcpy(raw.data(), [impl_->batch_headers_buf contents], kMaxBatchSlots * sizeof(WorkBatchHeader));
    bound_state_->stats.device_to_host_bytes += kMaxBatchSlots * sizeof(WorkBatchHeader);

    std::vector<WorkBatchHeader> out;
    out.reserve(kMaxBatchSlots);
    std::vector<WorkItem> re_deferred;
    const WorkItem* wout_ptr = static_cast<const WorkItem*>([impl_->work_out_buf contents]);
    const uint32_t max_out = budget_.max_frontier_items;

    for (const auto& h : raw) {
        if (h.op_type == OP_NONE || h.item_count == 0) continue;
        if (max_batches == 0 || out.size() < max_batches) {
            out.push_back(h);
        } else if (h.item_offset < max_out) {
            // Re-defer unscheduled batches past max_batches back into work_in_buf (no silent drop!)
            const uint32_t avail = std::min(h.item_count, max_out - h.item_offset);
            re_deferred.insert(re_deferred.end(), wout_ptr + h.item_offset, wout_ptr + h.item_offset + avail);
            bound_state_->stats.device_to_host_bytes += avail * sizeof(WorkItem);
            device_stats_.device_to_host_bytes += avail * sizeof(WorkItem);
        }
    }

    if (!re_deferred.empty()) {
        MetalRuntimeStateHost rt{};
        std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
        const uint32_t cur_in = std::min(rt.next_frontier_count, budget_.max_frontier_items);
        const uint32_t room = (budget_.max_frontier_items > cur_in) ? (budget_.max_frontier_items - cur_in) : 0u;
        const uint32_t keep = std::min<uint32_t>(static_cast<uint32_t>(re_deferred.size()), room);
        if (keep > 0) {
            WorkItem* win_ptr = static_cast<WorkItem*>([impl_->work_in_buf contents]);
            std::memcpy(win_ptr + cur_in, re_deferred.data(), keep * sizeof(WorkItem));
        }
        const uint32_t overflow = static_cast<uint32_t>(re_deferred.size()) - keep;
        rt.next_frontier_count = cur_in + keep;
        if (overflow > 0) {
            rt.stat_frontier_overflow_dropped += overflow;
            device_stats_.frontier_overflow_dropped += overflow;
            bound_state_->stats.frontier_overflow_dropped += overflow;
        }
        std::memcpy([impl_->rt_state_buf contents], &rt, sizeof(rt));
        impl_->live_params.in_work_count = rt.next_frontier_count;
    }

    if (out.empty()) {
        drain_next_frontier_items(bound_state_->frontier);
        synced_frontier_snapshot_ = bound_state_->frontier;
        frontier_dirty_host_ = false;
    }
    return out;
}

void MetalContinuumBackend::execute_batch(const WorkBatchHeader& batch) {
    if (!bound_state_ || !initialized_) {
        throw std::runtime_error("MetalContinuumBackend::execute_batch: backend not bound/initialized");
    }
    if (batch.op_type == OP_NONE || batch.op_type >= OP_COUNT || batch.item_count == 0) return;

    const PlacementEntry& pe = placement_.op_placements[static_cast<uint32_t>(batch.op_type)];
    if (pe.placement == OpPlacement::HOST_ONLY_EXPLICIT) {
        throw std::runtime_error("MetalContinuumBackend::execute_batch: HOST_ONLY_EXPLICIT op cannot execute on device (zero silent CPU fallback)");
    }

    id<MTLComputePipelineState> pso = nil;
    switch (static_cast<OpTypeV2>(batch.op_type)) {
        case OP_GEOM_PREDICT_RESOLVE:  pso = impl_->pso_geom_predict;  break;
        case OP_HIST_ATTN_DEREF:       pso = impl_->pso_hist_attn;     break;
        case OP_FRONTIER_PROPAGATE:
        case OP_WEAK_FORK_EVAL:
        case OP_SEGMENT_MSG_DELIVER:   pso = impl_->pso_frontier_prop; break;
        case OP_RETRO_CAUSAL_TRAVERSE: pso = impl_->pso_retro_causal;  break;
        case OP_PLASTICITY_GEOM_UPD:   pso = impl_->pso_plasticity;    break;
        default:
            throw std::runtime_error("MetalContinuumBackend::execute_batch: unsupported OpTypeV2 (zero silent fallback)");
    }

    begin_command_batch();
    id<MTLComputeCommandEncoder> enc = impl_->active_compute_enc;
    const uint32_t simd_w = std::max<uint32_t>(static_cast<uint32_t>(pso.threadExecutionWidth), 1u);
    const uint32_t tg_threads = std::min<uint32_t>(256u, caps_.max_threads_per_threadgroup);
    const uint32_t aligned_tg = std::max(simd_w, (tg_threads / simd_w) * simd_w);
    const uint32_t simds_per_tg = std::max<uint32_t>(aligned_tg / simd_w, 1u);
    const uint32_t num_tg = (batch.item_count + simds_per_tg - 1u) / simds_per_tg;

    MetalDispatchParamsHost p = impl_->live_params;
    p.now_time_bits = double_to_bits(batch.batch_native_time);
    p.batch_header = batch;

    [enc setComputePipelineState:pso];
    [enc setBytes:&p length:sizeof(p) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(aligned_tg, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    impl_->encoded_batches_in_cmd += 1;
}

void MetalContinuumBackend::commit_deltas() {
    if (!bound_state_ || !initialized_) return;
    if (impl_->active_cmd_buf != nil) {
        const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/true, /*readback_full_stats=*/true);
        bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
    }
    // Sync GPU-generated frontier back to host at explicit host boundary
    drain_next_frontier_items(bound_state_->frontier);
    synced_frontier_snapshot_ = bound_state_->frontier;
    frontier_dirty_host_ = false;

    drain_node_deltas(bound_state_->delta_records);
    if (bound_state_->delta_records.empty()) return;

    // Reset delta_write_idx after draining so standalone execute_batch + commit_deltas won't double-apply
    MetalRuntimeStateHost rt{};
    std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
    rt.delta_write_idx = 0;
    std::memcpy([impl_->rt_state_buf contents], &rt, sizeof(rt));

    if (bound_state_->cfg.deterministic_reduction != 0) {
        std::sort(bound_state_->delta_records.begin(), bound_state_->delta_records.end(),
                  [](const NodeDeltaRecord& a, const NodeDeltaRecord& b) {
                      if (a.node_logical_id != b.node_logical_id) return a.node_logical_id < b.node_logical_id;
                      return a.act_logical_id < b.act_logical_id;
                  });
        for (const auto& rec : bound_state_->delta_records) {
            Handle64 nh{};
            if (!bound_state_->resolve_node_handle(rec.node_logical_id, nh, true)) continue;
            NodePage& np = bound_state_->node_pages[nh.page_idx];
            const uint32_t s = nh.slot_idx;
            if ((bound_state_->cfg.global_freeze_mask & FREEZE_GEOMETRY) == 0u) {
                for (uint32_t d = 0; d < DIM_TILE; ++d) {
                    np.embed[s][d] += rec.d_embed[d];
                }
                normalize_arr<DIM_TILE>(np.embed[s]);
                for (auto& dg : bound_state_->dim_group_pages) {
                    if (dg.node_page_idx == nh.page_idx && dg.group_id == 0u) {
                        std::memcpy(dg.coords[s], np.embed[s], sizeof(float) * DIM_TILE);
                        break;
                    }
                }
            }
            if ((bound_state_->cfg.global_freeze_mask & FREEZE_WEIGHTS) == 0u) {
                for (uint32_t d = 0; d < D_OUT_V2; ++d) {
                    np.y_proto[s][d] += rec.d_y_proto[d];
                }
                normalize_arr<D_OUT_V2>(np.y_proto[s]);
            }
            np.fatigue[s] = sc_clampf(np.fatigue[s] + rec.d_fatigue, 0.0f, 1.0f);
            np.meta_tag[s] = sc_clampf(np.meta_tag[s] + rec.d_meta_tag, 0.0f, 4.0f);
            np.err_ema[s] = 0.85f * np.err_ema[s] + 0.15f * rec.err_norm;
            np.maturity[s] = sc_clampf(np.maturity[s] + 0.02f, 0.0f, 1.0f);
        }
        const bool priv = (cfg_.storage_policy == MetalStoragePolicy::PRIVATE_HOT_WITH_SHARED_RING);
        if (!bound_state_->node_pages.empty()) {
            const uint32_t n_up = std::min<uint32_t>(
                static_cast<uint32_t>(bound_state_->node_pages.size()), budget_.max_node_pages);
            const uint64_t h2d = impl_->copy_host_to_buf(
                bound_state_->node_pages.data(),
                n_up * sizeof(NodePage),
                impl_->node_pages_buf,
                priv);
            bound_state_->stats.host_to_device_bytes += h2d;
            device_stats_.host_to_device_bytes += h2d;
        }
        if (!bound_state_->dim_group_pages.empty()) {
            const uint32_t dg_up = std::min<uint32_t>(
                static_cast<uint32_t>(bound_state_->dim_group_pages.size()), budget_.max_dim_group_pages);
            const uint64_t h2d_dg = impl_->copy_host_to_buf(
                bound_state_->dim_group_pages.data(),
                dg_up * sizeof(DimGroupPage),
                impl_->dim_group_pages_buf,
                priv);
            bound_state_->stats.host_to_device_bytes += h2d_dg;
            device_stats_.host_to_device_bytes += h2d_dg;
        }
        bound_state_->delta_records.clear();
    }
}

std::vector<MorphoProposal> MetalContinuumBackend::drain_proposals() {
    if (initialized_ && impl_->active_cmd_buf != nil) {
        const MetalStepResult res = flush_and_wait(/*readback_proposals_and_deltas=*/true, /*readback_full_stats=*/true);
        if (bound_state_) {
            bound_state_->stats.device_to_host_bytes += res.device_to_host_bytes_delta;
            drain_next_frontier_items(bound_state_->frontier);
            synced_frontier_snapshot_ = bound_state_->frontier;
            frontier_dirty_host_ = false;
        }
    }
    std::vector<MorphoProposal> out;
    drain_morpho_proposals(out);
    if (initialized_ && impl_->rt_state_buf != nil) {
        MetalRuntimeStateHost rt{};
        std::memcpy(&rt, [impl_->rt_state_buf contents], sizeof(rt));
        rt.morpho_write_idx = 0;
        std::memcpy([impl_->rt_state_buf contents], &rt, sizeof(rt));
    }
    if (bound_state_) {
        bound_state_->morpho_proposals = out;
    }
    return out;
}

#else // !(defined(__APPLE__) && defined(SC_ENABLE_METAL))

// Compile-safe explicit failure stub when built without SC_ENABLE_METAL
// (ZERO silent CPU fallback!).
struct MetalContinuumBackend::Impl {};

MetalContinuumBackend::MetalContinuumBackend(MetalBackendConfig cfg)
    : impl_(std::make_unique<Impl>()),
      cfg_(std::move(cfg)),
      placement_(BackendPlacementTable::for_backend(BackendKind::METAL_GPU)) {}

MetalContinuumBackend::~MetalContinuumBackend() = default;
MetalContinuumBackend::MetalContinuumBackend(MetalContinuumBackend&&) noexcept = default;
MetalContinuumBackend& MetalContinuumBackend::operator=(MetalContinuumBackend&&) noexcept = default;

bool MetalContinuumBackend::is_available() const noexcept { return false; }

void MetalContinuumBackend::bind_state(ContinuumV2State*) {
    throw std::runtime_error("MetalContinuumBackend unavailable: compiled without SC_ENABLE_METAL (no silent CPU fallback)");
}
void MetalContinuumBackend::sync_host_to_device() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
void MetalContinuumBackend::sync_device_to_host() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
std::vector<WorkBatchHeader> MetalContinuumBackend::compact_and_schedule_batches(uint32_t) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
void MetalContinuumBackend::execute_batch(const WorkBatchHeader&) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
void MetalContinuumBackend::commit_deltas() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}
std::vector<MorphoProposal> MetalContinuumBackend::drain_proposals() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::initialize(const ResourceBudget&, const ContinuumConfigV2&) {
    throw std::runtime_error("MetalContinuumBackend unavailable: compiled without SC_ENABLE_METAL on Apple Silicon (no silent CPU fallback)");
}

void MetalContinuumBackend::shutdown() { initialized_ = false; }

uint64_t MetalContinuumBackend::upload_full_state(const ContinuumArenaBindings&) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

uint64_t MetalContinuumBackend::upload_sensory_and_control_delta(
    const ContinuumArenaBindings&, const std::vector<WorkItem>&, double) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::begin_command_batch() {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::encode_compact_and_schedule(double, uint32_t) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::encode_native_step_sequence(double, bool, bool) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

void MetalContinuumBackend::encode_quiet_consolidation_pass(double) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

MetalStepResult MetalContinuumBackend::flush_and_wait(bool, bool) {
    throw std::runtime_error("MetalContinuumBackend unavailable (no silent CPU fallback)");
}

uint64_t MetalContinuumBackend::download_hot_pages(ContinuumArenaBindings&) { return 0; }
void MetalContinuumBackend::drain_morpho_proposals(std::vector<MorphoProposal>& out) { out.clear(); }
void MetalContinuumBackend::drain_node_deltas(std::vector<NodeDeltaRecord>& out) { out.clear(); }
void MetalContinuumBackend::drain_next_frontier_items(std::vector<WorkItem>& out) { out.clear(); }

#endif // defined(__APPLE__) && defined(SC_ENABLE_METAL)

} // namespace so19::continuum::v2
