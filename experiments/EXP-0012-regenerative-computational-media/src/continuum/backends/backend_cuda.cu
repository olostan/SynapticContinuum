// ============================================================================
// SynapticContinuum — ContinuumCore v2: NVIDIA CUDA Warp-Cooperative Kernels
// & Persistent Discrete VRAM Backend (x299 RTX 3080 Ti / RTX 3060, sm_86)
// [STATUS: ARCHITECTURAL CODE — UNCOMPILED / UNEXECUTED]
// ============================================================================
//
// ACTUAL CUDA HARDWARE CHALLENGES DISCOVERED & ARCHITECTURAL ACCOMMODATIONS
// ----------------------------------------------------------------------------
// 1. Warp Divergence in Variable-Depth Retrospective Walks (k_cuda_retro_causal_traverse):
//    - Challenge: Causal DAG depth (1..retro_max_depth) and convergence fan-in
//      (parent_act_id + alt_parent_act_id) vary dynamically across trajectories.
//      Assigning 1 thread per walk stalls up to 31/32 lanes on early-terminating
//      chains, while naive 1-warp-per-walk underutilizes lanes on fanout 1-2.
//    - Accommodation: Assign 1 warp (32 lanes) per implicated WorkItem with a
//      __shared__ bounded BFS queue (kRetroQueueCap=32) and __shared__ visited-ID
//      set. On each popped ancestor, all 32 lanes execute coalesced D_OUT_V2=16
//      MSE blame computation and parallel EdgePage scanning via __shfl_down_sync
//      reductions; early exits are strictly warp-uniform so __syncwarp() never
//      deadlocks under sm_86 Independent Thread Scheduling.
//
// 2. Atomic Contention on Hot Hub Nodes & Queue Appends (k_cuda_plasticity_geom_and_propose):
//    - Challenge: High-hit hub nodes and pinned exception anchors receive
//      simultaneous updates from concurrent trajectories, serializing global
//      atomicAdd into L2/DRAM and breaking bit-exact float reduction order.
//    - Accommodation: Dual-mode commit controlled by cfg.deterministic_reduction:
//      (==1) warps emit conflict-free NodeDeltaRecords for canonical
//      (node_logical_id, act_logical_id) host commit; (==0) warps atomicAdd into
//      isolated per-node accumulator arrays (d_node_*_accum) rather than live
//      w_x/embed/y_proto arrays, avoiding torn reads by concurrent geometry
//      resolution warps. All queue appends (d_proposal_count, d_next_frontier_count,
//      d_delta_count) use warp-aggregated __ballot_sync + __popc + single-lane
//      atomicAdd (cutting global atomic traffic up to 32x). Multiplicative
//      credit_weight scaling uses lock-free atomicCAS (dev_atomic_mul_clamp_f32),
//      and concurrent trajectory hash insertion uses atomicCAS on logical_id.
//
// 3. Discrete VRAM Page-Growth Reallocation Boundaries (x299 PCIe vs M5 Pro Unified):
//    - Challenge: Unlike CPU/Metal unified memory where page pools can append
//      in shared RAM, CUDA kernels operate on flat POD pointers inside
//      CudaDeviceArenaView; reallocating NodePage/ActivationPage/IdMapEntry
//      pools mid-kernel is invalid and would dangle in-flight pointers.
//    - Accommodation: Fixed-size SoA pages (NODE_PAGE_CAP=64, ACT_PAGE_CAP=256,
//      TRAJ_PAGE_CAP=64, EDGE_PAGE_CAP=256) bound local warp tiling without
//      imposing lifetime capacity caps. Kernels stay strictly within allocated
//      page bounds, emit MorphoProposals + explicit overflow/reclamation stats,
//      and keep the frequent activity loop 100% GPU-resident across steps.
//      Host-side CudaContinuumBackend::ensure_capacity() performs explicit
//      stream-fenced cudaMemcpyDeviceToDeviceAsync pool expansion between waves,
//      and dirty-page tracking transfers only mutated pages across PCIe.
// ============================================================================

#if defined(__CUDACC__) && !defined(SC_ENABLE_CUDA)
#define SC_ENABLE_CUDA 1
#endif

#include "backend_cuda.hpp"

#if defined(SC_ENABLE_CUDA)

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace so19::continuum::v2 {

namespace {

static constexpr uint32_t K_WARP_SIZE = 32u;
static constexpr uint32_t K_DIM_BUCKETS = 8u;
static constexpr uint32_t K_TOTAL_BUCKETS = OP_COUNT * K_DIM_BUCKETS; // 72
static constexpr uint32_t K_MAX_SPATIAL_CANDS = 6u;
static constexpr uint32_t K_RETRO_QUEUE_CAP = 32u;

inline CudaBackendStatus check_cuda(cudaError_t err) noexcept {
    if (err == cudaSuccess) return CudaBackendStatus::OK;
    if (err == cudaErrorMemoryAllocation) return CudaBackendStatus::DEVICE_OOM;
    if (err == cudaErrorNoDevice || err == cudaErrorInvalidDevice) {
        return CudaBackendStatus::NO_CUDA_DEVICE;
    }
    return CudaBackendStatus::CUDA_RUNTIME_ERROR;
}

// ============================================================================
// DEVICE-SIDE O(1) ID MAP LOOKUP, CONCURRENT INSERT & WARP PRIMITIVES
// ============================================================================
__device__ __forceinline__ uint32_t dev_hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<uint32_t>(x);
}

__device__ __forceinline__ bool dev_id_lookup(
    const IdMapEntry* __restrict__ table,
    uint32_t mask,
    uint64_t id,
    Handle64& out)
{
    if (id == 0 || table == nullptr || mask == 0) return false;
    uint32_t idx = dev_hash64(id) & mask;
    const uint32_t max_probes = (mask + 1u < 128u) ? (mask + 1u) : 128u;
    for (uint32_t probe = 0; probe < max_probes; ++probe) {
        const IdMapEntry e = table[idx];
        if (e.logical_id == 0ULL) return false;
        if (e.logical_id == id) {
            if (e.page_idx == INVALID_U32 || e.slot_idx == INVALID_U32) return false;
            out.logical_id = e.logical_id;
            out.page_idx = e.page_idx;
            out.slot_idx = e.slot_idx;
            out.generation = e.generation;
            out.flags = e.flags;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

// Resolves MERGED_TOMBSTONE -> remap_target_id chains (up to 4 hops) and verifies generation.
__device__ __forceinline__ bool dev_resolve_node_handle(
    const CudaDeviceArenaView& view,
    uint64_t node_id,
    Handle64& out)
{
    uint64_t cur_id = node_id;
    for (uint32_t hop = 0; hop < 4u; ++hop) {
        Handle64 h{};
        if (!dev_id_lookup(view.node_id_map, view.node_id_mask, cur_id, h)) return false;
        if (h.page_idx >= view.node_page_count || h.slot_idx >= NODE_PAGE_CAP) return false;
        const NodePage& np = view.node_pages[h.page_idx];
        if (np.generation[h.slot_idx] != h.generation) return false;
        const uint8_t st = np.status[h.slot_idx];
        if (st == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE)) {
            const uint64_t nxt = np.remap_target_id[h.slot_idx];
            if (nxt == 0 || nxt == cur_id) return false;
            cur_id = nxt;
            continue;
        }
        out = h;
        return st != static_cast<uint8_t>(NodeStatusV2::UNUSED);
    }
    return false;
}

// Lock-free concurrent open-addressing insert for GPU-spawned weak forks.
// Caller must execute __threadfence() before next kernel reads the slot.
__device__ __forceinline__ bool dev_id_insert_concurrent(
    IdMapEntry* __restrict__ table,
    uint32_t mask,
    const Handle64& h)
{
    if (h.logical_id == 0 || table == nullptr || mask == 0) return false;
    uint32_t idx = dev_hash64(h.logical_id) & mask;
    const uint32_t max_probes = (mask + 1u < 128u) ? (mask + 1u) : 128u;
    for (uint32_t probe = 0; probe < max_probes; ++probe) {
        unsigned long long* slot_id_ptr =
            reinterpret_cast<unsigned long long*>(&table[idx].logical_id);
        unsigned long long prev = atomicCAS(slot_id_ptr, 0ULL,
                                            static_cast<unsigned long long>(h.logical_id));
        if (prev == static_cast<unsigned long long>(UINT64_MAX)) {
            prev = atomicCAS(slot_id_ptr, static_cast<unsigned long long>(UINT64_MAX),
                             static_cast<unsigned long long>(h.logical_id));
        }
        if (prev == 0ULL || prev == static_cast<unsigned long long>(UINT64_MAX) ||
            prev == static_cast<unsigned long long>(h.logical_id)) {
            table[idx].page_idx = h.page_idx;
            table[idx].slot_idx = h.slot_idx;
            table[idx].generation = h.generation;
            table[idx].flags = h.flags;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

// Lock-free tombstone erase for recycled EXPIRED trajectory slots.
__device__ __forceinline__ void dev_id_erase_concurrent(
    IdMapEntry* __restrict__ table,
    uint32_t mask,
    uint64_t id)
{
    if (id == 0ULL || table == nullptr || mask == 0u) return;
    uint32_t idx = dev_hash64(id) & mask;
    const uint32_t max_probes = (mask + 1u < 128u) ? (mask + 1u) : 128u;
    for (uint32_t probe = 0u; probe < max_probes; ++probe) {
        const uint64_t cur = table[idx].logical_id;
        if (cur == 0ULL) return;
        if (cur == id) {
            unsigned long long* slot_id_ptr =
                reinterpret_cast<unsigned long long*>(&table[idx].logical_id);
            atomicCAS(slot_id_ptr,
                      static_cast<unsigned long long>(id),
                      static_cast<unsigned long long>(UINT64_MAX));
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

// Race-free 32-bit word-aligned atomic OR / set / CAS for uint8_t SoA arrays.
__device__ __forceinline__ void dev_atomic_or_u8(
    uint8_t* base_arr,
    uint32_t slot,
    uint8_t bit_mask)
{
    unsigned int* word_ptr = reinterpret_cast<unsigned int*>(base_arr + (slot & ~3u));
    const unsigned int shift = (slot & 3u) * 8u;
    atomicOr(word_ptr, static_cast<unsigned int>(bit_mask) << shift);
}

__device__ __forceinline__ void dev_atomic_set_u8(
    uint8_t* base_arr,
    uint32_t slot,
    uint8_t new_val)
{
    unsigned int* word_ptr = reinterpret_cast<unsigned int*>(base_arr + (slot & ~3u));
    const unsigned int shift = (slot & 3u) * 8u;
    const unsigned int byte_mask = 0xFFu << shift;
    unsigned int assumed = *word_ptr;
    unsigned int old_w;
    do {
        old_w = assumed;
        const unsigned int next_w = (old_w & ~byte_mask) | (static_cast<unsigned int>(new_val) << shift);
        assumed = atomicCAS(word_ptr, old_w, next_w);
    } while (assumed != old_w);
}

__device__ __forceinline__ bool dev_atomic_claim_u8_two(
    uint8_t* base_arr,
    uint32_t slot,
    uint8_t expect_a,
    uint8_t expect_b,
    uint8_t new_val)
{
    unsigned int* word_ptr = reinterpret_cast<unsigned int*>(base_arr + (slot & ~3u));
    const unsigned int shift = (slot & 3u) * 8u;
    const unsigned int byte_mask = 0xFFu << shift;
    unsigned int assumed = *word_ptr;
    for (;;) {
        const unsigned int old_w = assumed;
        const uint8_t cur = static_cast<uint8_t>((old_w >> shift) & 0xFFu);
        if (cur != expect_a && cur != expect_b) return false;
        const unsigned int next_w = (old_w & ~byte_mask) | (static_cast<unsigned int>(new_val) << shift);
        assumed = atomicCAS(word_ptr, old_w, next_w);
        if (assumed == old_w) return true;
    }
}

// Wrap-around scan for EMPTY or EXPIRED TrajectoryPage slots with generation bump.
__device__ __forceinline__ bool dev_alloc_traj_slot(
    const CudaDeviceArenaView& view,
    uint32_t& out_page,
    uint32_t& out_slot)
{
    if (view.d_traj_alloc_cursor == nullptr || view.traj_page_count == 0u) return false;
    const uint32_t max_traj_slots = view.traj_page_count * TRAJ_PAGE_CAP;
    if (max_traj_slots == 0u) return false;

    const uint32_t start = atomicAdd(view.d_traj_alloc_cursor, 1u);
    for (uint32_t probe = 0u; probe < max_traj_slots; ++probe) {
        const uint32_t raw_slot = (start + probe) % max_traj_slots;
        const uint32_t fp = raw_slot / TRAJ_PAGE_CAP;
        const uint32_t fs = raw_slot % TRAJ_PAGE_CAP;
        TrajectoryPage& ftp = view.traj_pages[fp];
        const uint8_t cur_st = ftp.status[fs];
        if (cur_st == static_cast<uint8_t>(TrajectoryStatusV2::EMPTY) ||
            cur_st == static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED)) {
            if (dev_atomic_claim_u8_two(
                    ftp.status, fs,
                    static_cast<uint8_t>(TrajectoryStatusV2::EMPTY),
                    static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED),
                    static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE))) {
                const uint64_t old_tid = ftp.logical_id[fs];
                if (old_tid != 0ULL) {
                    dev_id_erase_concurrent(view.traj_id_map, view.traj_id_mask, old_tid);
                    ftp.logical_id[fs] = 0ULL;
                }
                ftp.generation[fs] += 1u;
                ftp.fork_children_count[fs] = 0u;
                ftp.revision_count[fs] = 0u;
                ftp.converged_into_traj_id[fs] = 0ULL;
                ftp.eligibility[fs] = 0.0f;
                out_page = fp;
                out_slot = fs;
                return true;
            }
        }
    }
    return false;
}

// Gather segment-owned NodePages (local_node_pages[0..8) + d_seg_extra_pages CSR)
// and neighbor segment NodePages without global scans.
template <uint32_t CAP>
__device__ __forceinline__ uint32_t dev_gather_seg_and_neighbor_pages(
    const CudaDeviceArenaView& view,
    uint32_t center_sid,
    uint32_t* out_pages)
{
    if (view.segment_count == 0u) return 0u;
    const uint32_t sid = (center_sid < view.segment_count) ? center_sid : 0u;
    const PhysicalSegmentV2& seg = view.segments[sid];
    uint32_t cnt = 0u;

    auto push_unique = [&](uint32_t pid) {
        if (pid >= view.node_page_count || cnt >= CAP) return;
        for (uint32_t k = 0u; k < cnt; ++k) {
            if (out_pages[k] == pid) return;
        }
        out_pages[cnt++] = pid;
    };

    auto gather_one_seg = [&](uint32_t target_sid, const PhysicalSegmentV2& target_seg) {
        for (uint32_t p = 0u; p < target_seg.local_page_count && p < 8u && cnt < CAP; ++p) {
            push_unique(target_seg.local_node_pages[p]);
        }
        if (view.d_seg_extra_offsets != nullptr && view.d_seg_extra_pages != nullptr &&
            target_sid < MAX_SEGMENTS_V2) {
            const uint32_t ex_beg = view.d_seg_extra_offsets[target_sid];
            const uint32_t ex_end = view.d_seg_extra_offsets[target_sid + 1u];
            for (uint32_t ei = ex_beg; ei < ex_end && ei < view.seg_extra_total_count && cnt < CAP; ++ei) {
                push_unique(view.d_seg_extra_pages[ei]);
            }
        }
    };

    gather_one_seg(sid, seg);
    for (uint32_t n = 0u; n < seg.neighbor_seg_count && n < 8u && cnt < CAP; ++n) {
        const uint32_t nsid = seg.neighbor_segs[n];
        if (nsid >= view.segment_count || nsid == sid) continue;
        gather_one_seg(nsid, view.segments[nsid]);
    }
    return cnt;
}

// Lock-free multiplicative float update clamped to [lo, hi] via atomicCAS.
__device__ __forceinline__ void dev_atomic_mul_clamp_f32(
    float* addr,
    float factor,
    float lo,
    float hi)
{
    int* addr_i = reinterpret_cast<int*>(addr);
    int assumed = *addr_i;
    int old_val;
    do {
        old_val = assumed;
        float cur = __int_as_float(old_val);
        float nxt = sc_clampf(cur * factor, lo, hi);
        assumed = atomicCAS(addr_i, old_val, __float_as_int(nxt));
    } while (assumed != old_val);
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFFu, v, offset);
        if (other > v) v = other;
    }
    return v;
}

// Warp-wide argmax across 32 lanes (returns winner lane & value uniformly across warp).
__device__ __forceinline__ void warp_argmax_f32(
    float my_val,
    uint32_t lane,
    float& out_max_val,
    uint32_t& out_winner_lane)
{
    float best_v = my_val;
    uint32_t best_l = lane;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        uint32_t ol = __shfl_down_sync(0xFFFFFFFFu, best_l, offset);
        if (ov > best_v) {
            best_v = ov;
            best_l = ol;
        }
    }
    out_max_val = __shfl_sync(0xFFFFFFFFu, best_v, 0);
    out_winner_lane = __shfl_sync(0xFFFFFFFFu, best_l, 0);
}

// Warp-wide argmin across 32 lanes.
__device__ __forceinline__ void warp_argmin_f32(
    float my_val,
    uint32_t lane,
    float& out_min_val,
    uint32_t& out_winner_lane)
{
    float best_v = my_val;
    uint32_t best_l = lane;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        uint32_t ol = __shfl_down_sync(0xFFFFFFFFu, best_l, offset);
        if (ov < best_v) {
            best_v = ov;
            best_l = ol;
        }
    }
    out_min_val = __shfl_sync(0xFFFFFFFFu, best_v, 0);
    out_winner_lane = __shfl_sync(0xFFFFFFFFu, best_l, 0);
}

// Warp-aggregated enqueue into view.frontier_out (must be called uniformly by all 32 lanes).
__device__ __forceinline__ void warp_enqueue_work_item(
    const CudaDeviceArenaView& view,
    bool want_enqueue,
    const WorkItem& item)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, want_enqueue);
    if (mask == 0u) return;

    const uint32_t total = static_cast<uint32_t>(__popc(mask));
    const uint32_t prefix = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
    uint32_t base = 0u;
    if (lane == 0u) {
        base = atomicAdd(view.d_next_frontier_count, total);
    }
    base = __shfl_sync(0xFFFFFFFFu, base, 0);

    if (want_enqueue) {
        const uint32_t dst = base + prefix;
        if (dst < view.frontier_cap) {
            view.frontier_out[dst] = item;
            if (view.d_stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_enqueued), 1ULL);
            }
        } else if (view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_overflow_dropped), 1ULL);
        }
    }
}

// Warp-aggregated enqueue into view.proposals (must be called uniformly by all 32 lanes).
__device__ __forceinline__ void warp_enqueue_proposal(
    const CudaDeviceArenaView& view,
    bool want_emit,
    const MorphoProposal& prop)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, want_emit);
    if (mask == 0u) return;

    const uint32_t total = static_cast<uint32_t>(__popc(mask));
    const uint32_t prefix = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
    uint32_t base = 0u;
    if (lane == 0u) {
        base = atomicAdd(view.d_proposal_count, total);
    }
    base = __shfl_sync(0xFFFFFFFFu, base, 0);

    if (want_emit) {
        const uint32_t dst = base + prefix;
        if (dst < view.proposal_cap) {
            view.proposals[dst] = prop;
            if (view.d_stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->morpho_proposals_emitted), 1ULL);
            }
        } else if (view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->morpho_proposals_dropped), 1ULL);
        }
    }
}

// ============================================================================
// KERNEL 1: k_cuda_work_compact_and_schedule
// ============================================================================
// Device-side ready-work compaction into homogeneous (op_type, dim_group_id)
// WorkBatchHeaders with a protected rare-priority lane (is_rare_protected==1)
// so batching never starves rare hypotheses, plus explicit expire_time
// reclamation & overflow accounting. Non-ready future items are preserved into
// frontier_out without CPU round-trips.
// Launch: gridDim.x = 1, blockDim.x = 32 (1 cooperative warp).
// ============================================================================
__global__ void k_cuda_work_compact_and_schedule(
    CudaDeviceArenaView view,
    uint32_t raw_item_count,
    double current_native_time)
{
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ uint32_t s_rare_cnt[K_TOTAL_BUCKETS];
    __shared__ uint32_t s_norm_cnt[K_TOTAL_BUCKETS];
    __shared__ uint32_t s_rare_base[K_TOTAL_BUCKETS];
    __shared__ uint32_t s_norm_base[K_TOTAL_BUCKETS];
    __shared__ uint32_t s_rare_cap_end[K_TOTAL_BUCKETS];
    __shared__ uint32_t s_norm_cap_end[K_TOTAL_BUCKETS];
    __shared__ uint32_t s_rare_cursor[K_TOTAL_BUCKETS];
    __shared__ uint32_t s_norm_cursor[K_TOTAL_BUCKETS];
    __shared__ uint32_t s_total_rare_ready;
    __shared__ uint32_t s_batch_counter;
    __shared__ uint32_t s_expired_sum;
    __shared__ uint32_t s_overflow_sum;

    for (uint32_t b = lane; b < K_TOTAL_BUCKETS; b += K_WARP_SIZE) {
        s_rare_cnt[b] = 0u;
        s_norm_cnt[b] = 0u;
        s_rare_base[b] = 0u;
        s_norm_base[b] = 0u;
        s_rare_cap_end[b] = 0u;
        s_norm_cap_end[b] = 0u;
        s_rare_cursor[b] = 0u;
        s_norm_cursor[b] = 0u;
    }
    if (lane == 0u) {
        s_total_rare_ready = 0u;
        s_batch_counter = 0u;
        s_expired_sum = 0u;
        s_overflow_sum = 0u;
    }
    __syncwarp();

    const uint32_t n_in = (raw_item_count <= view.frontier_cap) ? raw_item_count : view.frontier_cap;
    if (lane == 0u && raw_item_count > view.frontier_cap) {
        s_overflow_sum += (raw_item_count - view.frontier_cap);
    }
    const uint32_t n_aligned = ((n_in + 31u) / 32u) * 32u;

    uint32_t local_expired = 0u;

    // Pass 1: Classify expired, future-deferred, and ready rare/normal buckets
    for (uint32_t base_i = 0u; base_i < n_aligned; base_i += K_WARP_SIZE) {
        const uint32_t idx = base_i + lane;
        WorkItem item{};
        bool valid = false;
        bool expired = false;
        bool future_deferred = false;
        bool ready = false;

        if (idx < n_in) {
            item = view.frontier_in[idx];
            valid = (item.op_type != OP_NONE && item.op_type < OP_COUNT);
            if (valid) {
                if (item.expire_time > 0.0 && current_native_time > item.expire_time) {
                    expired = true;
                    local_expired++;
                } else if (item.ready_time > current_native_time) {
                    future_deferred = true;
                } else {
                    ready = true;
                }
            }
        }

        // Preserve future cadence-delayed items directly in frontier_out
        warp_enqueue_work_item(view, future_deferred, item);

        if (ready) {
            const uint32_t dg = (item.dim_group_id < K_DIM_BUCKETS)
                                    ? static_cast<uint32_t>(item.dim_group_id)
                                    : (K_DIM_BUCKETS - 1u);
            const uint32_t bucket = static_cast<uint32_t>(item.op_type) * K_DIM_BUCKETS + dg;
            if (item.is_rare_protected != 0u) {
                atomicAdd(&s_rare_cnt[bucket], 1u);
            } else {
                atomicAdd(&s_norm_cnt[bucket], 1u);
            }
        }
    }
    __syncwarp();

    // Reduce expired count across warp
    float exp_f = warp_reduce_sum_f32(static_cast<float>(local_expired));
    if (lane == 0u) {
        s_expired_sum = static_cast<uint32_t>(exp_f + 0.5f);
    }
    __syncwarp();

    // Pass 2: Reserve rare-protected budget across all buckets first (anti-starvation),
    // then allocate remaining frontier_cap to normal items, and emit WorkBatchHeaders.
    if (lane == 0u) {
        uint32_t total_rare = 0u;
        for (uint32_t b = 0u; b < K_TOTAL_BUCKETS; ++b) {
            total_rare += s_rare_cnt[b];
        }
        s_total_rare_ready = total_rare;

        uint32_t rare_budget_left = view.frontier_cap;
        uint32_t norm_budget_left = (view.frontier_cap > total_rare)
                                        ? (view.frontier_cap - total_rare)
                                        : 0u;

        uint32_t write_cursor = 0u;
        uint32_t batch_idx = 0u;

        for (uint32_t b = 0u; b < K_TOTAL_BUCKETS; ++b) {
            const uint32_t rc = s_rare_cnt[b];
            const uint32_t nc = s_norm_cnt[b];
            if (rc == 0u && nc == 0u) continue;

            const uint32_t r_keep = (rc <= rare_budget_left) ? rc : rare_budget_left;
            rare_budget_left -= r_keep;
            if (rc > r_keep) s_overflow_sum += (rc - r_keep);

            const uint32_t n_keep = (nc <= norm_budget_left) ? nc : norm_budget_left;
            norm_budget_left -= n_keep;
            if (nc > n_keep) s_overflow_sum += (nc - n_keep);

            const uint32_t b_total = r_keep + n_keep;
            if (b_total == 0u) continue;

            // Place rare-protected items first inside the batch: [write_cursor, write_cursor + r_keep)
            s_rare_base[b] = write_cursor;
            s_rare_cursor[b] = write_cursor;
            s_rare_cap_end[b] = write_cursor + r_keep;

            s_norm_base[b] = write_cursor + r_keep;
            s_norm_cursor[b] = write_cursor + r_keep;
            s_norm_cap_end[b] = write_cursor + b_total;

            if (batch_idx < view.batch_header_cap) {
                WorkBatchHeader hdr{};
                hdr.op_type = static_cast<uint16_t>(b / K_DIM_BUCKETS);
                hdr.dim_group_id = static_cast<uint16_t>(b % K_DIM_BUCKETS);
                hdr.item_offset = write_cursor;
                hdr.item_count = b_total;
                hdr.rare_lane_count = r_keep;
                hdr.batch_native_time = current_native_time;
                view.batch_headers[batch_idx++] = hdr;
            }
            write_cursor += b_total;
        }
        s_batch_counter = batch_idx;
        if (view.d_compacted_count != nullptr) *view.d_compacted_count = write_cursor;
        if (view.d_batch_count != nullptr) *view.d_batch_count = batch_idx;
        if (view.d_stats != nullptr) {
            if (s_expired_sum > 0u) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_expired),
                          static_cast<unsigned long long>(s_expired_sum));
            }
            if (s_overflow_sum > 0u) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_overflow_dropped),
                          static_cast<unsigned long long>(s_overflow_sum));
            }
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->batches_dispatched),
                      static_cast<unsigned long long>(batch_idx));
        }
    }
    __syncwarp();

    // Pass 3: Coalesced scatter of ready items into homogeneous compacted array
    for (uint32_t base_i = 0u; base_i < n_aligned; base_i += K_WARP_SIZE) {
        const uint32_t idx = base_i + lane;
        if (idx < n_in) {
            const WorkItem item = view.frontier_in[idx];
            const bool valid = (item.op_type != OP_NONE && item.op_type < OP_COUNT);
            const bool expired = valid && (item.expire_time > 0.0 && current_native_time > item.expire_time);
            const bool future_deferred = valid && !expired && (item.ready_time > current_native_time);
            if (valid && !expired && !future_deferred) {
                const uint32_t dg = (item.dim_group_id < K_DIM_BUCKETS)
                                        ? static_cast<uint32_t>(item.dim_group_id)
                                        : (K_DIM_BUCKETS - 1u);
                const uint32_t b = static_cast<uint32_t>(item.op_type) * K_DIM_BUCKETS + dg;
                if (item.is_rare_protected != 0u) {
                    const uint32_t dst = atomicAdd(&s_rare_cursor[b], 1u);
                    if (dst < s_rare_cap_end[b]) {
                        view.frontier_compacted[dst] = item;
                    }
                } else {
                    const uint32_t dst = atomicAdd(&s_norm_cursor[b], 1u);
                    if (dst < s_norm_cap_end[b]) {
                        view.frontier_compacted[dst] = item;
                    }
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 2: k_cuda_geom_predict_resolve
// ============================================================================
// 1 warp (32 threads) per WorkItem.
// Computes continuous latent displacement z_next = sc_predict_next_geometry(...),
// searches ONLY segment-owned NodePages (local_node_pages + neighbor_segs,
// zero global node scan!), computes anisotropic sc_geom_affinity across lanes,
// reduces top-4 candidates via warp argmax, and emits MORPHO_SPROUT_SHADOW
// into d_proposals when minimum distance exceeds geom_unrepresented_thresh.
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__global__ void k_cuda_geom_predict_resolve(
    CudaDeviceArenaView view,
    WorkBatchHeader batch)
{
    const uint32_t batch_idx = blockIdx.x;
    if (batch_idx >= batch.item_count) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ WorkItem s_item;
    __shared__ float s_z_pred[DIM_TILE];
    __shared__ uint32_t s_seg_pages[128];
    __shared__ uint32_t s_seg_page_cnt;
    __shared__ uint32_t s_valid_item;
    __shared__ uint32_t s_freeze_mask;
    __shared__ float s_top4_aff[4];
    __shared__ uint64_t s_top4_id[4];

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_valid_item = 0u;
        s_seg_page_cnt = 0u;
        s_freeze_mask = view.cfg.global_freeze_mask;

        Handle64 traj_h{};
        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, s_item.traj_logical_id, traj_h) &&
            traj_h.page_idx < view.traj_page_count && traj_h.slot_idx < TRAJ_PAGE_CAP) {
            const TrajectoryPage& tp = view.traj_pages[traj_h.page_idx];
            if (tp.generation[traj_h.slot_idx] == traj_h.generation) {
                s_valid_item = 1u;
                const uint32_t rid = (s_item.region_id < view.region_count) ? s_item.region_id : 0u;
                const RegionV2& reg = view.regions[rid];
                s_freeze_mask |= reg.freeze_mask;

                sc_predict_next_geometry(
                    tp.z_head[traj_h.slot_idx],
                    tp.z_vel[traj_h.slot_idx],
                    tp.carried_ctx[traj_h.slot_idx],
                    reg.mod_local,
                    reg.law_mix,
                    reg.phase_re,
                    reg.phase_im,
                    s_z_pred);

                // Persist z_pred_next onto head activation if present
                Handle64 act_h{};
                if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, act_h) &&
                    act_h.page_idx < view.act_page_count && act_h.slot_idx < ACT_PAGE_CAP) {
                    ActivationPage& ap = view.act_pages[act_h.page_idx];
                    if (ap.generation[act_h.slot_idx] == act_h.generation) {
                        for (uint32_t d = 0; d < DIM_TILE; ++d) {
                            ap.z_pred_next[act_h.slot_idx][d] = s_z_pred[d];
                        }
                    }
                }
            }
        }

        // Gather ONLY segment-owned NodePages (local + CSR extra) + sparse neighbor segment pages (zero global scan)
        if (s_valid_item != 0u && view.segment_count > 0u) {
            s_seg_page_cnt = dev_gather_seg_and_neighbor_pages<128u>(
                view, s_item.segment_id, s_seg_pages);
        }
    }
    __syncwarp();
    if (s_valid_item == 0u) return;

    // Each lane keeps its top-4 local candidates across scanned segment pages
    float loc_aff[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
    uint64_t loc_nid[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    float loc_min_d2 = 1e9f;

    const float sigma = (view.cfg.spatial_sigma > 1e-3f) ? view.cfg.spatial_sigma : 1e-3f;
    const float inv_2sigma2 = 1.0f / (2.0f * sigma * sigma);

    for (uint32_t pi = 0u; pi < s_seg_page_cnt; ++pi) {
        const uint32_t page_idx = s_seg_pages[pi];
        const NodePage& np = view.node_pages[page_idx];

        // Optional DimGroupPage for anisotropic diagonal precision
        const DimGroupPage* dg_ptr = nullptr;
        for (uint32_t dg = 0u; dg < view.dim_group_page_count; ++dg) {
            if (view.dim_group_pages[dg].node_page_idx == page_idx &&
                view.dim_group_pages[dg].group_id == s_item.dim_group_id) {
                dg_ptr = &view.dim_group_pages[dg];
                break;
            }
        }

        // 2 coalesced passes of 32 threads cover NODE_PAGE_CAP (64)
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t slot = pass * K_WARP_SIZE + lane;
            if (slot >= NODE_PAGE_CAP) continue;
            const uint8_t st = np.status[slot];
            if (st == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
                st == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
                st == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
                continue;
            }
            const float* prec = (dg_ptr != nullptr) ? dg_ptr->diag_precision[slot] : nullptr;
            const float* z_node = (dg_ptr != nullptr && s_item.dim_group_id > 0u)
                                      ? dg_ptr->coords[slot]
                                      : np.embed[slot];
            const float aff = sc_geom_affinity(s_z_pred, z_node, prec, sigma);
            float d2 = 0.0f;
            for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                const float diff = s_z_pred[d] - z_node[d];
                const float p = (prec != nullptr && prec[d] > 0.05f) ? prec[d] : 1.0f;
                d2 += p * diff * diff;
            }
            if (d2 < loc_min_d2) loc_min_d2 = d2;

            // Insert into sorted 4-entry local list
            if (aff > loc_aff[3]) {
                const uint64_t nid = np.logical_id[slot];
                int pos = 3;
                while (pos > 0 && aff > loc_aff[pos - 1]) {
                    loc_aff[pos] = loc_aff[pos - 1];
                    loc_nid[pos] = loc_nid[pos - 1];
                    pos--;
                }
                loc_aff[pos] = aff;
                loc_nid[pos] = nid;
            }
        }
    }
    __syncwarp();

    // Warp reduction for global minimum squared distance across all 32 lanes
    float global_min_d2 = 0.0f;
    uint32_t min_lane = 0u;
    warp_argmin_f32(loc_min_d2, lane, global_min_d2, min_lane);

    // Extract top-4 candidates across all 32 lanes using 4 warp-argmax passes
    uint32_t head = 0u;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const float cand_v = (head < 4u) ? loc_aff[head] : -1.0f;
        const uint64_t cand_id = (head < 4u) ? loc_nid[head] : 0ULL;

        float best_v = -1.0f;
        uint32_t win_lane = 0u;
        warp_argmax_f32(cand_v, lane, best_v, win_lane);

        const uint32_t id_lo = static_cast<uint32_t>(cand_id & 0xFFFFFFFFULL);
        const uint32_t id_hi = static_cast<uint32_t>(cand_id >> 32);
        const uint64_t win_id =
            static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, id_lo, win_lane)) |
            (static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, id_hi, win_lane)) << 32);

        if (lane == win_lane && head < 4u) {
            head++;
        }
        if (lane == 0u) {
            s_top4_aff[k] = best_v;
            s_top4_id[k] = win_id;
        }
        __syncwarp();
    }

    // Check unrepresented geometric gap -> emit MORPHO_SPROUT_SHADOW
    const float thresh = view.cfg.geom_unrepresented_thresh;
    const float min_dist = sqrtf((global_min_d2 > 0.0f) ? global_min_d2 : 0.0f);
    const bool gap_exceeded = (s_top4_id[0] == 0ULL) || (min_dist > thresh);
    const bool can_morpho = ((s_freeze_mask & FREEZE_MORPHO_TOPO) == 0u);

    MorphoProposal prop{};
    bool want_emit = false;
    if (lane == 0u && gap_exceeded && can_morpho) {
        want_emit = true;
        prop.kind = MORPHO_SPROUT_SHADOW;
        prop.has_ctx = 0;
        prop.dim_group_id = s_item.dim_group_id;
        prop.segment_id = s_item.segment_id;
        prop.region_id = s_item.region_id;
        prop.primary_node_id = s_top4_id[0];
        prop.secondary_node_id = 0ULL;
        prop.trigger_act_id = s_item.act_logical_id;
        prop.score = (s_top4_id[0] == 0ULL) ? 1.5f : min_dist;
        for (uint32_t d = 0; d < DIM_TILE; ++d) prop.z_target[d] = s_z_pred[d];

        Handle64 act_h{};
        if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, act_h) &&
            act_h.page_idx < view.act_page_count && act_h.slot_idx < ACT_PAGE_CAP) {
            const ActivationPage& ap = view.act_pages[act_h.page_idx];
            if (ap.generation[act_h.slot_idx] == act_h.generation) {
                for (uint32_t d = 0; d < D_OBS_V2; ++d) prop.x_proto[d] = ap.x_obs[act_h.slot_idx][d];
                for (uint32_t d = 0; d < D_CTX_V2; ++d) prop.c_proto[d] = ap.c_obs[act_h.slot_idx][d];
                for (uint32_t d = 0; d < D_OUT_V2; ++d) prop.y_target[d] = ap.y_outcome[act_h.slot_idx][d];
                prop.consequence_mag = ap.consequence_mag[act_h.slot_idx];
                prop.has_ctx = (ap.flags[act_h.slot_idx] & 2u) ? 1u : 0u;
            }
        }
        if (view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->geom_gap_growth_triggers), 1ULL);
        }
    }
    warp_enqueue_proposal(view, want_emit, prop);

    if (lane == 0u && view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
    }
    (void)inv_2sigma2;
}

// ============================================================================
// KERNEL 3: k_cuda_hist_attn_deref
// ============================================================================
// 1 warp (32 threads) per WorkItem.
// Iterates anchor + top-k spatial-neighbor hist_refs (bounded NODE_REF_RING=32),
// dereferences ActivationPage -> TrajectoryPage fragments (m_snap, carried_ctx,
// causal_depth, native_time), performs warp-level shared-root deduplication
// (shared_ancestry_hits), applies sc_temporal_depth_weight &
// sc_corr_aware_factor_weight, and accumulates bimodal outcome & calibrated
// environmental probability (prob_env) strictly separate from exploration priority!
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__global__ void k_cuda_hist_attn_deref(
    CudaDeviceArenaView view,
    WorkBatchHeader batch)
{
    const uint32_t batch_idx = blockIdx.x;
    if (batch_idx >= batch.item_count) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ WorkItem s_item;
    __shared__ uint32_t s_valid;
    __shared__ uint32_t s_q_page[1 + K_MAX_SPATIAL_CANDS];
    __shared__ uint32_t s_q_slot[1 + K_MAX_SPATIAL_CANDS];
    __shared__ float    s_q_sw[1 + K_MAX_SPATIAL_CANDS];
    __shared__ uint32_t s_q_count;
    __shared__ uint32_t s_seg_pages[128];
    __shared__ uint32_t s_seg_page_cnt;
    __shared__ float    s_anchor_embed[DIM_TILE];
    __shared__ float    s_q_carry[D_CARRY_V2];
    __shared__ float    s_q_mod[D_MOD_V2];
    __shared__ float    s_reg_hist_infl;
    __shared__ float    s_reg_tau;
    __shared__ float    s_y1[D_OUT_V2];
    __shared__ float    s_y2[D_OUT_V2];
    __shared__ float    s_w1;
    __shared__ float    s_w2;
    __shared__ float    s_proto_dir[D_OUT_V2];
    __shared__ uint64_t s_seen_roots[32];
    __shared__ uint32_t s_seen_root_cnt;
    __shared__ uint32_t s_traj_page;
    __shared__ uint32_t s_traj_slot;

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_valid = 0u;
        s_q_count = 0u;
        s_seg_page_cnt = 0u;
        s_w1 = 0.0f;
        s_w2 = 0.0f;
        s_seen_root_cnt = 0u;
        s_traj_page = INVALID_U32;
        s_traj_slot = INVALID_U32;

        const uint32_t rid = (s_item.region_id < view.region_count) ? s_item.region_id : 0u;
        const RegionV2& reg = view.regions[rid];
        s_reg_hist_infl = reg.history_influence * view.cfg.history_influence_scale;
        s_reg_tau = reg.temporal_decay_tau * view.cfg.temporal_decay_scale;
        for (uint32_t m = 0u; m < D_MOD_V2; ++m) s_q_mod[m] = reg.mod_local[m];

        Handle64 traj_h{};
        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, s_item.traj_logical_id, traj_h) &&
            traj_h.page_idx < view.traj_page_count && traj_h.slot_idx < TRAJ_PAGE_CAP) {
            const TrajectoryPage& tp = view.traj_pages[traj_h.page_idx];
            if (tp.generation[traj_h.slot_idx] == traj_h.generation) {
                s_traj_page = traj_h.page_idx;
                s_traj_slot = traj_h.slot_idx;
                for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                    s_q_carry[c] = tp.carried_ctx[traj_h.slot_idx][c];
                }
            }
        }

        Handle64 node_h{};
        if (dev_resolve_node_handle(view, s_item.node_logical_id, node_h)) {
            s_valid = 1u;
            s_q_page[0] = node_h.page_idx;
            s_q_slot[0] = node_h.slot_idx;
            s_q_sw[0] = 1.0f;
            s_q_count = 1u;
            const NodePage& np = view.node_pages[node_h.page_idx];
            for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                s_anchor_embed[d] = np.embed[node_h.slot_idx][d];
            }
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                s_proto_dir[o] = np.y_proto[node_h.slot_idx][o];
                s_y1[o] = 0.0f;
                s_y2[o] = 0.0f;
            }

            if (view.segment_count > 0u) {
                s_seg_page_cnt = dev_gather_seg_and_neighbor_pages<128u>(
                    view, s_item.segment_id, s_seg_pages);
            }
        }
    }
    __syncwarp();
    if (s_valid == 0u) return;

    // 1. Find top-k spatial neighbors within segment-owned NodePages
    const uint32_t k_spatial = (view.cfg.k_spatial_neighbors <= K_MAX_SPATIAL_CANDS)
                                   ? view.cfg.k_spatial_neighbors
                                   : K_MAX_SPATIAL_CANDS;
    float nb_d2[K_MAX_SPATIAL_CANDS];
    uint32_t nb_p[K_MAX_SPATIAL_CANDS];
    uint32_t nb_s[K_MAX_SPATIAL_CANDS];
    for (uint32_t k = 0u; k < K_MAX_SPATIAL_CANDS; ++k) {
        nb_d2[k] = 1e9f;
        nb_p[k] = INVALID_U32;
        nb_s[k] = INVALID_U32;
    }

    for (uint32_t pi = 0u; pi < s_seg_page_cnt; ++pi) {
        const uint32_t page_idx = s_seg_pages[pi];
        const NodePage& np = view.node_pages[page_idx];
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t slot = pass * K_WARP_SIZE + lane;
            if (slot >= NODE_PAGE_CAP) continue;
            if (page_idx == s_q_page[0] && slot == s_q_slot[0]) continue;
            const uint8_t st = np.status[slot];
            if (st == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
                st == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
                st == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
                continue;
            }
            float d2 = 0.0f;
            for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                const float diff = s_anchor_embed[d] - np.embed[slot][d];
                d2 += diff * diff;
            }
            if (k_spatial > 0u && d2 < nb_d2[k_spatial - 1u]) {
                int pos = static_cast<int>(k_spatial) - 1;
                while (pos > 0 && d2 < nb_d2[pos - 1]) {
                    nb_d2[pos] = nb_d2[pos - 1];
                    nb_p[pos] = nb_p[pos - 1];
                    nb_s[pos] = nb_s[pos - 1];
                    pos--;
                }
                nb_d2[pos] = d2;
                nb_p[pos] = page_idx;
                nb_s[pos] = slot;
            }
        }
    }
    __syncwarp();

    const float sigma = (view.cfg.spatial_sigma > 1e-3f) ? view.cfg.spatial_sigma : 1e-3f;
    const float inv_2sigma2 = 1.0f / (2.0f * sigma * sigma);
    uint32_t nb_head = 0u;
    for (uint32_t r = 0u; r < k_spatial; ++r) {
        const float cand_d2 = (nb_head < k_spatial) ? nb_d2[nb_head] : 1e9f;
        float min_d2 = 1e9f;
        uint32_t win_lane = 0u;
        warp_argmin_f32(cand_d2, lane, min_d2, win_lane);
        if (min_d2 >= 1e8f) break;
        const uint32_t wp = __shfl_sync(0xFFFFFFFFu, (nb_head < k_spatial) ? nb_p[nb_head] : INVALID_U32, win_lane);
        const uint32_t ws = __shfl_sync(0xFFFFFFFFu, (nb_head < k_spatial) ? nb_s[nb_head] : INVALID_U32, win_lane);
        if (lane == win_lane && nb_head < k_spatial) nb_head++;
        if (lane == 0u && wp != INVALID_U32) {
            const uint32_t qi = s_q_count++;
            s_q_page[qi] = wp;
            s_q_slot[qi] = ws;
            s_q_sw[qi] = expf(-min_d2 * inv_2sigma2);
        }
        __syncwarp();
    }

    // 2. Iterate bounded hist_refs (32 slots == 32 warp lanes) across query nodes
    float local_mod_sal = 0.0f;
    float local_unc = 0.0f;
    float local_w_sum = 0.0f;
    uint32_t local_cross_traj = 0u;

    for (uint32_t qi = 0u; qi < s_q_count; ++qi) {
        const NodePage& np = view.node_pages[s_q_page[qi]];
        const uint32_t nslot = s_q_slot[qi];
        const uint32_t ref_cnt = (np.ref_count[nslot] < NODE_REF_RING) ? np.ref_count[nslot] : NODE_REF_RING;
        const float geom_aff = s_q_sw[qi];

        bool valid_ref = false;
        uint64_t my_act_id = 0ULL;
        uint64_t my_root_id = 0ULL;
        uint32_t my_act_page = INVALID_U32;
        uint32_t my_act_slot = INVALID_U32;
        float my_tau = s_reg_tau;
        float my_lambda = 4.0f;
        float my_ctx_cos = 0.0f;
        float my_mod_match = 0.5f;
        float my_dt = 0.0f;
        float my_depth = 1.0f;
        float my_credit = 1.0f;
        float my_sal = 0.0f;
        float my_unc = 0.5f;

        if (lane < ref_cnt) {
            const uint32_t ring_idx = (np.ref_head[nslot] + NODE_REF_RING - 1u - lane) % NODE_REF_RING;
            const NodeRefSlot ref = np.hist_refs[nslot][ring_idx];
            if (ref.act_logical_id != 0ULL &&
                ref.act_page_idx < view.act_page_count &&
                ref.act_slot_idx < ACT_PAGE_CAP) {
                const ActivationPage& ap = view.act_pages[ref.act_page_idx];
                if (ap.generation[ref.act_slot_idx] == ref.act_generation &&
                    ap.logical_id[ref.act_slot_idx] == ref.act_logical_id) {
                    valid_ref = true;
                    my_act_id = ref.act_logical_id;
                    my_act_page = ref.act_page_idx;
                    my_act_slot = ref.act_slot_idx;
                    my_dt = static_cast<float>(batch.batch_native_time - ap.native_time[my_act_slot]);
                    if (my_dt < 0.0f) my_dt = 0.0f;
                    my_depth = static_cast<float>(ap.causal_depth[my_act_slot]);
                    my_credit = ap.credit_weight[my_act_slot];
                    my_sal = ap.m_snap[my_act_slot][MOD_SALIENCE];
                    my_unc = ap.uncertainty[my_act_slot];

                    // Dereference source TrajectoryPage for root_act_id & carried_ctx
                    Handle64 th{};
                    my_root_id = ref.traj_logical_id;
                    if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, ref.traj_logical_id, th) &&
                        th.page_idx < view.traj_page_count && th.slot_idx < TRAJ_PAGE_CAP) {
                        const TrajectoryPage& tp = view.traj_pages[th.page_idx];
                        if (tp.generation[th.slot_idx] == th.generation) {
                            my_root_id = (tp.root_act_id[th.slot_idx] != 0ULL)
                                             ? tp.root_act_id[th.slot_idx]
                                             : ref.traj_logical_id;
                            my_tau = tp.temporal_tau[th.slot_idx] * view.cfg.temporal_decay_scale;
                            my_lambda = tp.depth_lambda[th.slot_idx];
                            if (ref.traj_logical_id != s_item.traj_logical_id) {
                                local_cross_traj++;
                            }
                            float dot_c = 0.0f, nc1 = 0.0f, nc2 = 0.0f;
                            for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                                const float a = s_q_carry[c];
                                const float b = tp.carried_ctx[th.slot_idx][c];
                                dot_c += a * b;
                                nc1 += a * a;
                                nc2 += b * b;
                            }
                            const float denom = sqrtf(nc1 * nc2);
                            my_ctx_cos = (denom > 1e-6f) ? (dot_c / denom) : 0.0f;
                        }
                    }

                    // Match modulation snapshot m_snap against current region modulation
                    float m_dot = 0.0f, nm1 = 0.0f, nm2 = 0.0f;
                    for (uint32_t m = 0u; m < D_MOD_V2; ++m) {
                        const float a = s_q_mod[m];
                        const float b = ap.m_snap[my_act_slot][m];
                        m_dot += a * b;
                        nm1 += a * a;
                        nm2 += b * b;
                    }
                    const float md = sqrtf(nm1 * nm2);
                    my_mod_match = (md > 1e-6f) ? sc_clampf(0.5f + 0.5f * (m_dot / md), 0.0f, 1.0f) : 0.5f;
                }
            }
        }

        // Warp-level shared-root & duplicate activation deduplication across 32 lanes
        uint32_t shared_hits = 0u;
        bool is_dup_act = false;
        for (uint32_t s = 0u; s < s_seen_root_cnt && s < 32u; ++s) {
            if (valid_ref && my_root_id != 0ULL && s_seen_roots[s] == my_root_id) {
                shared_hits++;
            }
        }
        const uint32_t r_lo = static_cast<uint32_t>(my_root_id & 0xFFFFFFFFULL);
        const uint32_t r_hi = static_cast<uint32_t>(my_root_id >> 32);
        const uint32_t a_lo = static_cast<uint32_t>(my_act_id & 0xFFFFFFFFULL);
        const uint32_t a_hi = static_cast<uint32_t>(my_act_id >> 32);
        for (uint32_t src = 0u; src < K_WARP_SIZE; ++src) {
            const uint64_t o_root = static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, r_lo, src)) |
                                    (static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, r_hi, src)) << 32);
            const uint64_t o_act = static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, a_lo, src)) |
                                   (static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, a_hi, src)) << 32);
            if (valid_ref && o_act != 0ULL) {
                if (src < lane && o_act == my_act_id) is_dup_act = true;
                if (src < lane && o_root != 0ULL && o_root == my_root_id) shared_hits++;
            }
            if (lane == 0u && o_root != 0ULL && s_seen_root_cnt < 32u) {
                bool seen_prev = false;
                for (uint32_t s = 0u; s < s_seen_root_cnt; ++s) {
                    if (s_seen_roots[s] == o_root) { seen_prev = true; break; }
                }
                if (!seen_prev) s_seen_roots[s_seen_root_cnt++] = o_root;
            }
        }
        __syncwarp();

        float w_frag = 0.0f;
        bool is_mode1 = true;
        if (valid_ref && !is_dup_act) {
            const float t_decay = sc_temporal_depth_weight(my_dt, my_depth, my_tau, my_lambda, my_sal);
            w_frag = s_reg_hist_infl * sc_corr_aware_factor_weight(
                geom_aff, my_ctx_cos, my_mod_match, t_decay, my_credit, shared_hits);
            local_w_sum += w_frag;
            local_mod_sal += w_frag * my_sal;
            local_unc += w_frag * my_unc;

            // Bimodal cluster assignment against node primary y_proto
            const ActivationPage& ap = view.act_pages[my_act_page];
            float ydot = 0.0f, ny1 = 0.0f, ny2 = 0.0f;
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                const float yv = ap.y_outcome[my_act_slot][o];
                const float pv = s_proto_dir[o];
                ydot += yv * pv;
                ny1 += yv * yv;
                ny2 += pv * pv;
            }
            const float yn = sqrtf(ny1 * ny2);
            const float ycos = (yn > 1e-6f) ? (ydot / yn) : 1.0f;
            is_mode1 = (ycos >= 0.25f);
        }

        // Accumulate bimodal y_mode1 / y_mode2 across warp via __shfl_down_sync
        const float w1_lane = is_mode1 ? w_frag : 0.0f;
        const float w2_lane = is_mode1 ? 0.0f : w_frag;
        const float w1_sum = warp_reduce_sum_f32(w1_lane);
        const float w2_sum = warp_reduce_sum_f32(w2_lane);
        if (lane == 0u) {
            s_w1 += w1_sum;
            s_w2 += w2_sum;
        }
        for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
            const float yo = (valid_ref && !is_dup_act)
                                 ? view.act_pages[my_act_page].y_outcome[my_act_slot][o]
                                 : 0.0f;
            const float sum1 = warp_reduce_sum_f32(w1_lane * yo);
            const float sum2 = warp_reduce_sum_f32(w2_lane * yo);
            if (lane == 0u) {
                s_y1[o] += sum1;
                s_y2[o] += sum2;
            }
        }
        __syncwarp();
    }

    const float tot_w = warp_reduce_sum_f32(local_w_sum);
    const float tot_sal = warp_reduce_sum_f32(local_mod_sal);
    const float tot_unc = warp_reduce_sum_f32(local_unc);
    const float tot_cross = warp_reduce_sum_f32(static_cast<float>(local_cross_traj));

    // Lane 0 commits calibrated prob_env strictly separate from sc_exploration_priority!
    if (lane == 0u && s_traj_page != INVALID_U32 && s_traj_slot != INVALID_U32) {
        TrajectoryPage& tp = view.traj_pages[s_traj_page];
        const float w_all = s_w1 + s_w2;
        if (w_all > 1e-6f) {
            tp.prob_env[s_traj_slot] = sc_clampf(s_w1 / w_all, 0.01f, 0.99f);
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                tp.last_y_pred[s_traj_slot][o] =
                    (s_w1 >= s_w2 && s_w1 > 1e-6f) ? (s_y1[o] / s_w1) :
                    (s_w2 > 1e-6f) ? (s_y2[o] / s_w2) : s_proto_dir[o];
            }
        } else {
            tp.prob_env[s_traj_slot] = 0.5f;
        }
        const float mean_unc = (tot_w > 1e-6f) ? sc_clampf(tot_unc / tot_w, 0.05f, 1.0f) : 0.85f;
        const float mean_sal = (tot_w > 1e-6f) ? (tot_sal / tot_w) : s_q_mod[MOD_SALIENCE];
        tp.uncertainty[s_traj_slot] = mean_unc;
        tp.priority[s_traj_slot] = sc_exploration_priority(
            mean_sal,
            mean_unc,
            s_q_mod[MOD_SURPRISE],
            s_q_mod[MOD_SALIENCE],
            s_q_mod[MOD_HABITUATION]);

        if (view.d_stats != nullptr) {
            if (tot_cross > 0.5f) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->cross_traj_factors_used),
                          static_cast<unsigned long long>(tot_cross + 0.5f));
            }
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
        }
    }
}

// ============================================================================
// KERNEL 4: k_cuda_frontier_propagate_and_fork
// ============================================================================
// Advances active & WEAK_SPECULATIVE trajectories concurrently in VRAM, updates
// z_head / z_vel / next_ready_time, spawns bounded WEAK_SPECULATIVE forks
// (sharing immutable branched_from_act_id), evaluates promotion/expiration,
// emits sparse cross-segment SegmentMessageV2s, and enqueues successor WorkItems
// directly on-device into d_next_frontier (GPU-resident across native steps!).
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__global__ void k_cuda_frontier_propagate_and_fork(
    CudaDeviceArenaView view,
    WorkBatchHeader batch)
{
    const uint32_t batch_idx = blockIdx.x;
    if (batch_idx >= batch.item_count) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ WorkItem s_item;
    __shared__ uint32_t s_valid;
    __shared__ uint32_t s_traj_page;
    __shared__ uint32_t s_traj_slot;
    __shared__ uint8_t  s_should_continue;
    __shared__ uint8_t  s_spawn_fork;
    __shared__ uint8_t  s_emit_msg;
    __shared__ uint32_t s_dst_seg;
    __shared__ WorkItem s_next_main;
    __shared__ WorkItem s_next_fork;
    __shared__ WorkItem s_next_msg;

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_valid = 0u;
        s_should_continue = 0u;
        s_spawn_fork = 0u;
        s_emit_msg = 0u;
        s_dst_seg = s_item.segment_id;

        Handle64 th{};
        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, s_item.traj_logical_id, th) &&
            th.page_idx < view.traj_page_count && th.slot_idx < TRAJ_PAGE_CAP) {
            TrajectoryPage& tp = view.traj_pages[th.page_idx];
            if (tp.generation[th.slot_idx] == th.generation) {
                s_valid = 1u;
                s_traj_page = th.page_idx;
                s_traj_slot = th.slot_idx;

                const uint32_t ts = th.slot_idx;
                const uint32_t rid = (tp.primary_region_id[ts] < view.region_count)
                                         ? tp.primary_region_id[ts]
                                         : 0u;
                const RegionV2& reg = view.regions[rid];
                const float cadence = (reg.cadence_rate * tp.cadence_scale[ts] > 0.05f)
                                          ? (reg.cadence_rate * tp.cadence_scale[ts])
                                          : 0.05f;
                const double dt_step = 1.0 / static_cast<double>(cadence);

                // Fetch predicted z_next if available on head activation
                float z_target[DIM_TILE];
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    z_target[d] = tp.z_head[ts][d] + 0.35f * tp.z_vel[ts][d];
                }
                Handle64 ah{};
                if (dev_id_lookup(view.act_id_map, view.act_id_mask, tp.head_act_id[ts], ah) &&
                    ah.page_idx < view.act_page_count && ah.slot_idx < ACT_PAGE_CAP) {
                    const ActivationPage& ap = view.act_pages[ah.page_idx];
                    if (ap.generation[ah.slot_idx] == ah.generation) {
                        for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                            z_target[d] = ap.z_pred_next[ah.slot_idx][d];
                        }
                    }
                }

                // Update continuous z_vel & z_head on unit sphere
                float n2 = 0.0f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    const float disp = z_target[d] - tp.z_head[ts][d];
                    tp.z_vel[ts][d] = 0.65f * tp.z_vel[ts][d] + 0.35f * disp;
                    tp.z_head[ts][d] = z_target[d];
                    n2 += tp.z_head[ts][d] * tp.z_head[ts][d];
                }
                const float inv_n = (n2 > 1e-8f) ? (1.0f / sqrtf(n2)) : 1.0f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) tp.z_head[ts][d] *= inv_n;

                tp.last_active_time[ts] = batch.batch_native_time;
                tp.next_ready_time[ts] = batch.batch_native_time + dt_step;
                tp.horizon_depth[ts] += 1u;
                tp.length[ts] += 1u;

                uint8_t st = tp.status[ts];
                if (st == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) {
                    if (tp.prob_env[ts] >= view.cfg.weak_fork_promote_thresh &&
                        tp.energy[ts] >= 0.40f) {
                        st = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
                        dev_atomic_set_u8(tp.status, ts, st);
                        tp.cadence_scale[ts] = 1.0f;
                        if (view.d_stats != nullptr) {
                            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->weak_forks_promoted), 1ULL);
                        }
                    } else if (tp.energy[ts] < view.cfg.weak_fork_expire_thresh ||
                               tp.horizon_depth[ts] >= tp.max_horizon_budget[ts]) {
                        st = static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED);
                        dev_atomic_set_u8(tp.status, ts, st);
                        if (view.d_stats != nullptr) {
                            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->weak_forks_expired), 1ULL);
                        }
                    }
                }

                // Check if trajectory continues into next resident step
                if ((st == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) ||
                     st == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) &&
                    tp.horizon_depth[ts] < tp.max_horizon_budget[ts]) {
                    s_should_continue = 1u;
                    s_next_main = s_item;
                    s_next_main.op_type = OP_GEOM_PREDICT_RESOLVE;
                    s_next_main.ready_time = tp.next_ready_time[ts];
                    s_next_main.expire_time = tp.next_ready_time[ts] + 8.0 * dt_step;
                    s_next_main.priority = tp.priority[ts];
                    s_next_main.prob_env = tp.prob_env[ts];
                    s_next_main.horizon_step = static_cast<uint8_t>(tp.horizon_depth[ts]);
                    s_next_main.is_rare_protected = (tp.priority[ts] >= 0.72f) ? 1u : s_item.is_rare_protected;
                }

                // Spawn bounded WEAK_SPECULATIVE fork sharing immutable branched_from_act_id
                if (st == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) &&
                    tp.uncertainty[ts] > 0.35f &&
                    tp.fork_children_count[ts] < 3u &&
                    tp.horizon_depth[ts] + 1u < tp.max_horizon_budget[ts] &&
                    view.d_traj_alloc_cursor != nullptr &&
                    view.d_next_logical_id != nullptr) {
                    uint32_t fp = 0u;
                    uint32_t fs = 0u;
                    if (dev_alloc_traj_slot(view, fp, fs)) {
                        TrajectoryPage& ftp = view.traj_pages[fp];
                        const uint64_t new_tid = static_cast<uint64_t>(
                            atomicAdd(reinterpret_cast<unsigned long long*>(view.d_next_logical_id), 1ULL));
                        ftp.logical_id[fs] = new_tid;
                        ftp.root_act_id[fs] = tp.root_act_id[ts];
                        ftp.head_act_id[fs] = tp.head_act_id[ts];
                        ftp.branched_from_act_id[fs] = tp.head_act_id[ts]; // Shared immutable ancestry!
                        ftp.parent_traj_id[fs] = tp.logical_id[ts];
                        ftp.primary_region_id[fs] = tp.primary_region_id[ts];
                        ftp.primary_segment_id[fs] = tp.primary_segment_id[ts];
                        ftp.length[fs] = tp.length[ts];
                        ftp.horizon_depth[fs] = tp.horizon_depth[ts];
                        ftp.max_horizon_budget[fs] = tp.max_horizon_budget[ts];
                        ftp.created_time[fs] = batch.batch_native_time;
                        ftp.last_active_time[fs] = batch.batch_native_time;
                        ftp.cadence_scale[fs] = view.cfg.weak_fork_cadence;
                        ftp.next_ready_time[fs] = batch.batch_native_time +
                                                  (1.0 / static_cast<double>(reg.cadence_rate * view.cfg.weak_fork_cadence));
                        ftp.energy[fs] = view.cfg.weak_fork_energy;
                        ftp.prob_env[fs] = 1.0f - tp.prob_env[ts];
                        ftp.priority[fs] = tp.priority[ts];
                        ftp.temporal_tau[fs] = tp.temporal_tau[ts];
                        ftp.depth_lambda[fs] = tp.depth_lambda[ts];
                        ftp.uncertainty[fs] = tp.uncertainty[ts];
                        for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                            ftp.z_head[fs][d] = tp.z_head[ts][d];
                            ftp.z_vel[fs][d] = -tp.z_vel[ts][(d + 1u) % DIM_TILE];
                        }
                        for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                            ftp.carried_ctx[fs][c] = tp.carried_ctx[ts][c];
                        }

                        Handle64 fh{new_tid, fp, fs, ftp.generation[fs], 0u};
                        if (dev_id_insert_concurrent(view.traj_id_map, view.traj_id_mask, fh)) {
                            tp.fork_children_count[ts] += 1u;
                            s_spawn_fork = 1u;
                            s_next_fork = s_item;
                            s_next_fork.op_type = OP_WEAK_FORK_EVAL;
                            s_next_fork.traj_logical_id = new_tid;
                            s_next_fork.ready_time = ftp.next_ready_time[fs];
                            s_next_fork.expire_time = ftp.next_ready_time[fs] + 10.0 * dt_step;
                            s_next_fork.priority = ftp.priority[fs];
                            s_next_fork.prob_env = ftp.prob_env[fs];
                            s_next_fork.is_rare_protected = (ftp.priority[fs] >= 0.72f) ? 1u : 0u;
                            if (view.d_stats != nullptr) {
                                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->weak_forks_spawned), 1ULL);
                            }
                        } else {
                            ftp.logical_id[fs] = 0ULL;
                            dev_atomic_set_u8(ftp.status, fs, static_cast<uint8_t>(TrajectoryStatusV2::EMPTY));
                        }
                    }
                }

                // Check sparse cross-segment routing against neighbor segment centroids
                if (view.segment_count > 1u && s_item.segment_id < view.segment_count) {
                    const PhysicalSegmentV2& cur_seg = view.segments[s_item.segment_id];
                    float best_dot = -1.0f;
                    uint32_t best_nseg = s_item.segment_id;
                    for (uint32_t n = 0u; n < cur_seg.neighbor_seg_count && n < 8u; ++n) {
                        const uint32_t nsid = cur_seg.neighbor_segs[n];
                        if (nsid >= view.segment_count || nsid == s_item.segment_id) continue;
                        float dot_s = 0.0f;
                        for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                            dot_s += tp.z_head[ts][d] * view.segments[nsid].centroid_geom[d];
                        }
                        if (dot_s > best_dot) {
                            best_dot = dot_s;
                            best_nseg = nsid;
                        }
                    }
                    if (best_nseg != s_item.segment_id && best_dot > 0.65f &&
                        view.d_seg_msg_count != nullptr) {
                        const uint32_t m_idx = atomicAdd(view.d_seg_msg_count, 1u);
                        if (m_idx < view.seg_message_cap) {
                            SegmentMessageV2& msg = view.seg_messages[m_idx];
                            msg.valid = 2u; // Queued in frontier for OP_SEGMENT_MSG_DELIVER
                            msg.src_seg = s_item.segment_id;
                            msg.dst_seg = best_nseg;
                            msg.src_act_id = tp.head_act_id[ts];
                            msg.target_traj_id = tp.logical_id[ts];
                            msg.delivery_time = tp.next_ready_time[ts];
                            msg.weight = best_dot * tp.energy[ts];
                            msg.priority = tp.priority[ts];
                            msg.phase_re = reg.phase_re;
                            msg.phase_im = reg.phase_im;
                            for (uint32_t d = 0u; d < DIM_TILE; ++d) msg.z_hint[d] = tp.z_head[ts][d];
                            for (uint32_t c = 0u; c < D_CARRY_V2; ++c) msg.payload[c] = tp.carried_ctx[ts][c];

                            s_emit_msg = 1u;
                            s_dst_seg = best_nseg;
                            s_next_msg = WorkItem{};
                            s_next_msg.op_type = OP_SEGMENT_MSG_DELIVER;
                            s_next_msg.dim_group_id = s_item.dim_group_id;
                            s_next_msg.segment_id = best_nseg;
                            s_next_msg.region_id = s_item.region_id;
                            s_next_msg.traj_logical_id = msg.target_traj_id;
                            s_next_msg.act_logical_id = static_cast<uint64_t>(m_idx);
                            s_next_msg.ready_time = msg.delivery_time;
                            s_next_msg.expire_time = msg.delivery_time + 20.0;
                            s_next_msg.priority = sc_clampf(msg.priority, 0.1f, 1.0f);
                            s_next_msg.prob_env = 0.5f;
                            s_next_msg.flags = 0x02u; // WFLAG_EXACT_MSG

                            if (view.d_stats != nullptr) {
                                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->seg_msgs_sent), 1ULL);
                            }
                        } else if (view.d_stats != nullptr) {
                            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->seg_msgs_dropped), 1ULL);
                        }
                    }
                }
            }
        }
    }
    __threadfence();
    __syncwarp();
    if (s_valid == 0u) return;

    // Enqueue successor items on-device (lane 0: main, lane 1: weak fork, lane 2: segment msg)
    const bool want_main = (lane == 0u && s_should_continue != 0u);
    const bool want_fork = (lane == 1u && s_spawn_fork != 0u);
    const bool want_msg  = (lane == 2u && s_emit_msg != 0u);
    const WorkItem to_push = (lane == 1u) ? s_next_fork : ((lane == 2u) ? s_next_msg : s_next_main);
    warp_enqueue_work_item(view, want_main || want_fork || want_msg, to_push);

    if (lane == 0u && view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
    }
    (void)s_dst_seg;
    (void)s_traj_page;
    (void)s_traj_slot;
}

// ============================================================================
// KERNEL 5: k_cuda_retro_causal_traverse
// ============================================================================
// Bounded backward causal traversal over parent_act_id / alt_parent_act_id
// and directed EdgePages (honoring FREEZE_RETRO_CREDIT), NEVER modifying
// OBSERVED y_outcome, reducing credit_weight via atomicCAS float scaling, and
// spawning runnable WEAK_SPECULATIVE alternative continuations into d_next_frontier!
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__global__ void k_cuda_retro_causal_traverse(
    CudaDeviceArenaView view,
    WorkBatchHeader batch)
{
    const uint32_t batch_idx = blockIdx.x;
    if (batch_idx >= batch.item_count) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ WorkItem s_item;
    __shared__ uint32_t s_valid;
    __shared__ uint32_t s_freeze_mask;
    __shared__ uint64_t s_q_act[K_RETRO_QUEUE_CAP];
    __shared__ uint32_t s_q_depth[K_RETRO_QUEUE_CAP];
    __shared__ uint64_t s_q_child_nid[K_RETRO_QUEUE_CAP];
    __shared__ uint64_t s_seen_acts[K_RETRO_QUEUE_CAP];
    __shared__ uint32_t s_q_head;
    __shared__ uint32_t s_q_tail;
    __shared__ uint32_t s_seen_cnt;
    __shared__ float    s_trig_y_obs[D_OUT_V2];
    __shared__ float    s_err_signal;
    __shared__ uint64_t s_implicated_anc_id;
    __shared__ uint64_t s_implicated_anc_nid;
    __shared__ float    s_best_anc_score;
    __shared__ uint32_t s_cur_anc_page;
    __shared__ uint32_t s_cur_anc_slot;
    __shared__ uint64_t s_cur_anc_nid;
    __shared__ uint64_t s_cur_child_nid;
    __shared__ uint32_t s_cur_depth;
    __shared__ uint8_t  s_cur_ok;
    __shared__ float    s_cur_reduction;
    __shared__ WorkItem s_alt_work;
    __shared__ uint8_t  s_spawn_alt;

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_valid = 0u;
        s_q_head = 0u;
        s_q_tail = 0u;
        s_seen_cnt = 0u;
        s_implicated_anc_id = 0ULL;
        s_implicated_anc_nid = 0ULL;
        s_best_anc_score = -1e9f;
        s_spawn_alt = 0u;

        const uint32_t rid = (s_item.region_id < view.region_count) ? s_item.region_id : 0u;
        s_freeze_mask = view.cfg.global_freeze_mask | view.regions[rid].freeze_mask;

        if ((s_freeze_mask & FREEZE_RETRO_CREDIT) == 0u) {
            Handle64 trig_h{};
            if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, trig_h) &&
                trig_h.page_idx < view.act_page_count && trig_h.slot_idx < ACT_PAGE_CAP) {
                const ActivationPage& ap = view.act_pages[trig_h.page_idx];
                if (ap.generation[trig_h.slot_idx] == trig_h.generation) {
                    float mse = 0.0f;
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                        s_trig_y_obs[o] = ap.y_outcome[trig_h.slot_idx][o];
                        const float d = ap.y_pred[trig_h.slot_idx][o] - s_trig_y_obs[o];
                        mse += d * d;
                    }
                    s_err_signal = sqrtf(mse / static_cast<float>(D_OUT_V2));
                    if (s_err_signal > view.cfg.retro_error_thresh) {
                        s_valid = 1u;
                        s_seen_acts[s_seen_cnt++] = s_item.act_logical_id;
                        const uint64_t p1 = ap.parent_act_id[trig_h.slot_idx];
                        const uint64_t p2 = ap.alt_parent_act_id[trig_h.slot_idx];
                        if (p1 != 0ULL && s_q_tail < K_RETRO_QUEUE_CAP) {
                            s_q_act[s_q_tail] = p1;
                            s_q_depth[s_q_tail] = 1u;
                            s_q_child_nid[s_q_tail] = ap.orig_node_logical_id[trig_h.slot_idx];
                            s_q_tail++;
                        }
                        if (p2 != 0ULL && p2 != p1 && s_q_tail < K_RETRO_QUEUE_CAP) {
                            s_q_act[s_q_tail] = p2;
                            s_q_depth[s_q_tail] = 1u;
                            s_q_child_nid[s_q_tail] = ap.orig_node_logical_id[trig_h.slot_idx];
                            s_q_tail++;
                        }
                    }
                }
            }
        }
    }
    __syncwarp();
    if (s_valid == 0u) return;

    const uint32_t max_depth = (view.cfg.retro_max_depth <= 8u) ? view.cfg.retro_max_depth : 8u;
    uint32_t revised_cnt = 0u;

    while (s_q_head < s_q_tail && revised_cnt < 16u) {
        if (lane == 0u) {
            s_cur_ok = 0u;
            const uint32_t qi = s_q_head++;
            const uint64_t aid = s_q_act[qi];
            const uint32_t dep = s_q_depth[qi];
            const uint64_t cnid = s_q_child_nid[qi];

            bool already_seen = false;
            for (uint32_t s = 0u; s < s_seen_cnt; ++s) {
                if (s_seen_acts[s] == aid) { already_seen = true; break; }
            }
            Handle64 ah{};
            if (!already_seen && aid != 0ULL && dep <= max_depth &&
                dev_id_lookup(view.act_id_map, view.act_id_mask, aid, ah) &&
                ah.page_idx < view.act_page_count && ah.slot_idx < ACT_PAGE_CAP) {
                const ActivationPage& ap = view.act_pages[ah.page_idx];
                if (ap.generation[ah.slot_idx] == ah.generation) {
                    if (s_seen_cnt < K_RETRO_QUEUE_CAP) s_seen_acts[s_seen_cnt++] = aid;
                    s_cur_ok = 1u;
                    s_cur_anc_page = ah.page_idx;
                    s_cur_anc_slot = ah.slot_idx;
                    s_cur_anc_nid = ap.orig_node_logical_id[ah.slot_idx];
                    s_cur_child_nid = cnid;
                    s_cur_depth = dep;
                }
            }
        }
        __syncwarp();
        if (s_cur_ok == 0u) continue;

        // Parallel D_OUT_V2 (16) MSE blame computation across lanes 0..15
        float d2_lane = 0.0f;
        if (lane < D_OUT_V2) {
            const float diff = view.act_pages[s_cur_anc_page].y_pred[s_cur_anc_slot][lane] - s_trig_y_obs[lane];
            d2_lane = diff * diff;
        }
        const float mse_sum = warp_reduce_sum_f32(d2_lane);

        if (lane == 0u) {
            const float anc_err = sqrtf(mse_sum / static_cast<float>(D_OUT_V2));
            const float depth_decay = 1.0f / static_cast<float>(s_cur_depth);
            const float mismatch = sc_clampf(0.50f * s_err_signal + 0.50f * anc_err, 0.10f, 1.50f);
            const float reduction = sc_clampf(1.0f - 0.35f * mismatch * depth_decay, 0.20f, 0.92f);
            s_cur_reduction = reduction;

            ActivationPage& ap = view.act_pages[s_cur_anc_page];
            // IMPORTANT: NEVER modify ap.y_outcome when OBSERVED; only update credit_weight & revised flag!
            dev_atomic_mul_clamp_f32(&ap.credit_weight[s_cur_anc_slot], reduction, 0.05f, 1.0f);
            dev_atomic_or_u8(ap.flags, s_cur_anc_slot, static_cast<uint8_t>(1u << 5)); // bit5 = revised (word-aligned atomic)

            const float anc_score = static_cast<float>(s_cur_depth) + 0.25f * mismatch;
            if (anc_score > s_best_anc_score) {
                s_best_anc_score = anc_score;
                s_implicated_anc_id = ap.logical_id[s_cur_anc_slot];
                s_implicated_anc_nid = s_cur_anc_nid;
            }

            if (s_cur_depth + 1u <= max_depth) {
                const uint64_t gp1 = ap.parent_act_id[s_cur_anc_slot];
                const uint64_t gp2 = ap.alt_parent_act_id[s_cur_anc_slot];
                if (gp1 != 0ULL && s_q_tail < K_RETRO_QUEUE_CAP) {
                    s_q_act[s_q_tail] = gp1;
                    s_q_depth[s_q_tail] = s_cur_depth + 1u;
                    s_q_child_nid[s_q_tail] = s_cur_anc_nid;
                    s_q_tail++;
                }
                if (gp2 != 0ULL && gp2 != gp1 && s_q_tail < K_RETRO_QUEUE_CAP) {
                    s_q_act[s_q_tail] = gp2;
                    s_q_depth[s_q_tail] = s_cur_depth + 1u;
                    s_q_child_nid[s_q_tail] = s_cur_anc_nid;
                    s_q_tail++;
                }
            }
            if (view.d_stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->retro_revisions), 1ULL);
            }
        }
        __syncwarp();

        // Parallel directed EdgePage weakening (A->B strictly distinct from B->A)
        if ((s_freeze_mask & FREEZE_EDGES) == 0u &&
            s_cur_anc_nid != 0ULL && s_cur_child_nid != 0ULL && s_cur_anc_nid != s_cur_child_nid) {
            const float red = s_cur_reduction;
            for (uint32_t ep_idx = 0u; ep_idx < view.edge_page_count; ++ep_idx) {
                EdgePage& ep = view.edge_pages[ep_idx];
                for (uint32_t base = 0u; base < EDGE_PAGE_CAP; base += K_WARP_SIZE) {
                    const uint32_t eslot = base + lane;
                    if (eslot < EDGE_PAGE_CAP && ep.active[eslot] != 0u &&
                        ep.kind[eslot] != static_cast<uint8_t>(EdgeKindV2::INHIBITORY_COMPETITION) &&
                        ep.src_node_id[eslot] == s_cur_anc_nid &&
                        ep.dst_node_id[eslot] == s_cur_child_nid) {
                        dev_atomic_mul_clamp_f32(&ep.weight[eslot], red, 0.02f, 2.0f);
                        dev_atomic_mul_clamp_f32(&ep.eligibility[eslot], red, 0.0f, 2.0f);
                    }
                }
            }
        }
        revised_cnt++;
        __syncwarp();
    }

    // Spawn a runnable WEAK_SPECULATIVE alternative continuation from implicated ancestor
    if (lane == 0u && s_implicated_anc_id != 0ULL &&
        view.d_traj_alloc_cursor != nullptr && view.d_next_logical_id != nullptr) {
        uint32_t fp = 0u;
        uint32_t fs = 0u;
        if (dev_alloc_traj_slot(view, fp, fs)) {
            TrajectoryPage& ftp = view.traj_pages[fp];
            const uint64_t new_tid = static_cast<uint64_t>(
                atomicAdd(reinterpret_cast<unsigned long long*>(view.d_next_logical_id), 1ULL));
            ftp.logical_id[fs] = new_tid;
            ftp.root_act_id[fs] = s_implicated_anc_id;
            ftp.head_act_id[fs] = s_implicated_anc_id;
            ftp.branched_from_act_id[fs] = s_implicated_anc_id;
            ftp.parent_traj_id[fs] = s_item.traj_logical_id;
            ftp.primary_region_id[fs] = s_item.region_id;
            ftp.primary_segment_id[fs] = s_item.segment_id;
            ftp.length[fs] = 1u;
            ftp.horizon_depth[fs] = 0u;
            ftp.max_horizon_budget[fs] = view.max_horizon_cap ? view.max_horizon_cap : 8u;
            ftp.created_time[fs] = batch.batch_native_time;
            ftp.last_active_time[fs] = batch.batch_native_time;
            ftp.cadence_scale[fs] = view.cfg.weak_fork_cadence;
            ftp.next_ready_time[fs] = batch.batch_native_time;
            ftp.energy[fs] = view.cfg.weak_fork_energy;
            ftp.prob_env[fs] = 0.5f;
            ftp.priority[fs] = sc_clampf(s_item.priority + 0.15f, 0.1f, 1.0f);
            ftp.temporal_tau[fs] = 20.0f;
            ftp.depth_lambda[fs] = 4.0f;

            Handle64 ah{};
            if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_implicated_anc_id, ah) &&
                ah.page_idx < view.act_page_count && ah.slot_idx < ACT_PAGE_CAP) {
                const ActivationPage& ap = view.act_pages[ah.page_idx];
                if (ap.generation[ah.slot_idx] == ah.generation) {
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                        ftp.z_head[fs][d] = ap.z_geom[ah.slot_idx][d];
                        ftp.z_vel[fs][d] = -ap.z_pred_next[ah.slot_idx][d] * 0.25f;
                    }
                    for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                        ftp.carried_ctx[fs][c] = ap.h_carry[ah.slot_idx][c];
                    }
                }
            }

            Handle64 fh{new_tid, fp, fs, ftp.generation[fs], 0u};
            if (dev_id_insert_concurrent(view.traj_id_map, view.traj_id_mask, fh)) {
                s_spawn_alt = 1u;
                s_alt_work = s_item;
                s_alt_work.op_type = OP_GEOM_PREDICT_RESOLVE;
                s_alt_work.traj_logical_id = new_tid;
                s_alt_work.act_logical_id = s_implicated_anc_id;
                s_alt_work.node_logical_id = s_implicated_anc_nid;
                s_alt_work.ready_time = batch.batch_native_time;
                s_alt_work.expire_time = batch.batch_native_time + 12.0;
                s_alt_work.priority = ftp.priority[fs];
                s_alt_work.is_rare_protected = (ftp.priority[fs] >= 0.72f) ? 1u : 0u;
                if (view.d_stats != nullptr) {
                    atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->retro_branches_spawned), 1ULL);
                }
            } else {
                ftp.logical_id[fs] = 0ULL;
                dev_atomic_set_u8(ftp.status, fs, static_cast<uint8_t>(TrajectoryStatusV2::EMPTY));
            }
        }
    }
    __threadfence();
    __syncwarp();

    warp_enqueue_work_item(view, (lane == 0u && s_spawn_alt != 0u), s_alt_work);
    if (lane == 0u && view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
    }
}

// ============================================================================
// KERNEL 6: k_cuda_plasticity_geom_and_propose
// ============================================================================
// Concurrent local plasticity & predictive-proximity geometry updates:
//   - deterministic_reduction == 1 -> writes NodeDeltaRecords into d_deltas
//     for canonical slot-ordered commit;
//   - deterministic_reduction == 0 -> atomicAdd into per-node device accumulators.
// Honors FreezeMask (FREEZE_WEIGHTS, FREEZE_GEOMETRY, FREEZE_DIM_EXPANSION,
// FREEZE_MORPHO_TOPO) and emits MorphoProposals (SPLIT, MERGE, EXPAND_DIM,
// PIN_EXCEPTION) for batched hybrid host-commit!
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__global__ void k_cuda_plasticity_geom_and_propose(
    CudaDeviceArenaView view,
    WorkBatchHeader batch)
{
    const uint32_t batch_idx = blockIdx.x;
    if (batch_idx >= batch.item_count) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ WorkItem s_item;
    __shared__ uint32_t s_valid;
    __shared__ uint32_t s_node_page;
    __shared__ uint32_t s_node_slot;
    __shared__ uint32_t s_act_page;
    __shared__ uint32_t s_act_slot;
    __shared__ uint32_t s_freeze_mask;
    __shared__ float    s_lr_eff;
    __shared__ float    s_d_embed[DIM_TILE];
    __shared__ float    s_d_yproto[D_OUT_V2];
    __shared__ float    s_err_norm;
    __shared__ uint64_t s_merge_partner_id;
    __shared__ float    s_merge_score;
    __shared__ uint8_t  s_emit_split;
    __shared__ uint8_t  s_emit_merge;
    __shared__ uint8_t  s_emit_expand;
    __shared__ uint8_t  s_emit_pin;

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_valid = 0u;
        s_merge_partner_id = 0ULL;
        s_merge_score = 0.0f;
        s_emit_split = 0u;
        s_emit_merge = 0u;
        s_emit_expand = 0u;
        s_emit_pin = 0u;

        Handle64 nh{}, ah{};
        if (dev_resolve_node_handle(view, s_item.node_logical_id, nh) &&
            dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, ah) &&
            ah.page_idx < view.act_page_count && ah.slot_idx < ACT_PAGE_CAP) {
            const ActivationPage& ap = view.act_pages[ah.page_idx];
            // Epistemic self-training guard: NEVER train on IMAGINED_FUTURE / WEAK_SPECULATIVE
            // or activations lacking grounded observed outcomes (flags & 0x04u == has_out).
            if (ap.generation[ah.slot_idx] == ah.generation &&
                ap.is_imagined_page == 0u &&
                ap.provenance[ah.slot_idx] == static_cast<uint8_t>(ProvenanceV2::OBSERVED) &&
                (ap.flags[ah.slot_idx] & 0x04u) != 0u) {
                s_valid = 1u;
                s_node_page = nh.page_idx;
                s_node_slot = nh.slot_idx;
                s_act_page = ah.page_idx;
                s_act_slot = ah.slot_idx;

                const uint32_t rid = (s_item.region_id < view.region_count) ? s_item.region_id : 0u;
                const RegionV2& reg = view.regions[rid];
                s_freeze_mask = view.cfg.global_freeze_mask | reg.freeze_mask;

                const float mod_drive = sc_clampf(
                    1.0f + 0.35f * (0.5f * reg.mod_local[MOD_SURPRISE] +
                                    0.3f * reg.mod_local[MOD_SALIENCE] +
                                    0.2f * reg.mod_local[MOD_NOVELTY]),
                    0.25f, 2.5f);
                const float meta = view.node_pages[nh.page_idx].meta_tag[nh.slot_idx];
                s_lr_eff = sc_clampf(0.05f * reg.lr_scale * mod_drive * (1.0f - 0.65f * meta), 0.005f, 0.25f);
            }
        }
    }
    __syncwarp();
    if (s_valid == 0u) return;

    const NodePage& np = view.node_pages[s_node_page];
    const ActivationPage& ap = view.act_pages[s_act_page];

    // Parallel D_OUT_V2 (16) error & y_proto delta + DIM_TILE (16) predictive-proximity embed delta
    float err_sq_lane = 0.0f;
    if (lane < D_OUT_V2) {
        const float err = ap.y_outcome[s_act_slot][lane] - np.y_proto[s_node_slot][lane];
        err_sq_lane = err * err;
        s_d_yproto[lane] = ((s_freeze_mask & FREEZE_WEIGHTS) == 0u &&
                            np.status[s_node_slot] != static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION))
                               ? (s_lr_eff * err)
                               : 0.0f;
    }
    if (lane < DIM_TILE) {
        s_d_embed[lane] = ((s_freeze_mask & FREEZE_GEOMETRY) == 0u)
                              ? (0.5f * s_lr_eff * (ap.z_geom[s_act_slot][lane] - np.embed[s_node_slot][lane]))
                              : 0.0f;
    }
    const float err_sq_sum = warp_reduce_sum_f32(err_sq_lane);
    if (lane == 0u) {
        s_err_norm = sqrtf(err_sq_sum / static_cast<float>(D_OUT_V2));
    }
    __syncwarp();

    // Commit plasticity & geometry deltas (deterministic record vs fast device accumulator)
    const uint32_t flat_nid = s_node_page * NODE_PAGE_CAP + s_node_slot;
    const float d_fatigue = 0.04f;
    const float d_meta = (s_err_norm > view.cfg.retro_error_thresh) ? -0.08f : 0.03f;

    if (view.cfg.deterministic_reduction != 0u) {
        if (lane == 0u && view.delta_records != nullptr && view.d_delta_count != nullptr) {
            const uint32_t d_idx = atomicAdd(view.d_delta_count, 1u);
            if (d_idx < view.delta_cap) {
                NodeDeltaRecord& rec = view.delta_records[d_idx];
                rec.node_logical_id = np.logical_id[s_node_slot];
                rec.act_logical_id = ap.logical_id[s_act_slot];
                rec.lr_eff = s_lr_eff;
                rec.err_norm = s_err_norm;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) rec.d_embed[d] = s_d_embed[d];
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) rec.d_y_proto[o] = s_d_yproto[o];
                rec.d_fatigue = d_fatigue;
                rec.d_meta_tag = d_meta;
            }
        }
    } else {
        // Fast device mode: atomicAdd into dedicated per-node accumulator arrays
        if (lane < DIM_TILE && view.d_node_embed_accum != nullptr) {
            atomicAdd(&view.d_node_embed_accum[flat_nid * DIM_TILE + lane], s_d_embed[lane]);
        }
        if (lane < D_OUT_V2 && view.d_node_yproto_accum != nullptr) {
            atomicAdd(&view.d_node_yproto_accum[flat_nid * D_OUT_V2 + lane], s_d_yproto[lane]);
        }
        if (lane == 0u) {
            if (view.d_node_fatigue_accum != nullptr) atomicAdd(&view.d_node_fatigue_accum[flat_nid], d_fatigue);
            if (view.d_node_meta_accum != nullptr)    atomicAdd(&view.d_node_meta_accum[flat_nid], d_meta);
            if (view.d_node_err_accum != nullptr)     atomicAdd(&view.d_node_err_accum[flat_nid], s_err_norm);
            if (view.d_node_accum_hits != nullptr)    atomicAdd(&view.d_node_accum_hits[flat_nid], 1u);
        }
    }

    // Evaluate local morphogenesis proposal triggers (SPLIT, EXPAND_DIM, PIN_EXCEPTION)
    if (lane == 0u) {
        const bool can_morpho = ((s_freeze_mask & FREEZE_MORPHO_TOPO) == 0u);
        const bool can_dim = ((s_freeze_mask & FREEZE_DIM_EXPANSION) == 0u);

        if (can_morpho &&
            np.alt_weight[s_node_slot] > 0.28f &&
            np.residual_consistency[s_node_slot] > 0.55f &&
            np.err_ema[s_node_slot] > view.cfg.retro_error_thresh) {
            s_emit_split = 1u;
        }
        if (can_dim && np.local_dim[s_node_slot] < D_LOCAL_TILE) {
            const uint32_t k_cur = np.local_dim[s_node_slot];
            if (np.hit_count[s_node_slot] >= 6ULL && np.subspace_var[s_node_slot][k_cur] > 0.004f) {
                s_emit_expand = 1u;
            }
        }
        if (can_morpho &&
            np.status[s_node_slot] != static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION) &&
            np.hit_count[s_node_slot] <= 4ULL &&
            (ap.priority[s_act_slot] > 0.85f || ap.consequence_mag[s_act_slot] > 1.8f)) {
            s_emit_pin = 1u;
        }
    }
    __syncwarp();

    // Parallel segment-local merge equivalence check (MORPHO_MERGE_EQUIV)
    // Covers both local_node_pages[0..8) and mirrored seg_extra_node_pages CSR.
    float local_best_merge = 0.0f;
    uint64_t local_best_partner = 0ULL;
    if ((s_freeze_mask & FREEZE_MORPHO_TOPO) == 0u &&
        np.maturity[s_node_slot] > 0.60f &&
        np.status[s_node_slot] == static_cast<uint8_t>(NodeStatusV2::ACTIVE) &&
        s_item.segment_id < view.segment_count) {
        const PhysicalSegmentV2& seg = view.segments[s_item.segment_id];
        auto scan_merge_page = [&](uint32_t pid) {
            if (pid >= view.node_page_count) return;
            const NodePage& cand_np = view.node_pages[pid];
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t cslot = pass * K_WARP_SIZE + lane;
                if (cslot >= NODE_PAGE_CAP) continue;
                if (pid == s_node_page && cslot == s_node_slot) continue;
                if (cand_np.status[cslot] != static_cast<uint8_t>(NodeStatusV2::ACTIVE) ||
                    cand_np.maturity[cslot] <= 0.60f) continue;

                float dot_e = 0.0f, ne1 = 0.0f, ne2 = 0.0f, dy2 = 0.0f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    const float a = np.embed[s_node_slot][d];
                    const float b = cand_np.embed[cslot][d];
                    dot_e += a * b;
                    ne1 += a * a;
                    ne2 += b * b;
                }
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    const float d = np.y_proto[s_node_slot][o] - cand_np.y_proto[cslot][o];
                    dy2 += d * d;
                }
                const float ecos = (ne1 * ne2 > 1e-8f) ? (dot_e / sqrtf(ne1 * ne2)) : 0.0f;
                if (ecos > 0.94f && dy2 < 0.04f && ecos > local_best_merge) {
                    local_best_merge = ecos;
                    local_best_partner = cand_np.logical_id[cslot];
                }
            }
        };
        for (uint32_t pi = 0u; pi < seg.local_page_count && pi < 8u; ++pi) {
            scan_merge_page(seg.local_node_pages[pi]);
        }
        if (view.d_seg_extra_offsets != nullptr && view.d_seg_extra_pages != nullptr &&
            s_item.segment_id < MAX_SEGMENTS_V2) {
            const uint32_t ex_beg = view.d_seg_extra_offsets[s_item.segment_id];
            const uint32_t ex_end = view.d_seg_extra_offsets[s_item.segment_id + 1u];
            for (uint32_t ei = ex_beg; ei < ex_end && ei < view.seg_extra_total_count; ++ei) {
                scan_merge_page(view.d_seg_extra_pages[ei]);
            }
        }
    }
    float win_merge = 0.0f;
    uint32_t win_lane = 0u;
    warp_argmax_f32(local_best_merge, lane, win_merge, win_lane);
    const uint32_t p_lo = static_cast<uint32_t>(local_best_partner & 0xFFFFFFFFULL);
    const uint32_t p_hi = static_cast<uint32_t>(local_best_partner >> 32);
    const uint64_t win_partner =
        static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, p_lo, win_lane)) |
        (static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, p_hi, win_lane)) << 32);
    if (lane == 0u && win_merge > 0.94f && win_partner != 0ULL &&
        np.logical_id[s_node_slot] < win_partner) {
        s_emit_merge = 1u;
        s_merge_score = win_merge;
        s_merge_partner_id = win_partner;
    }
    __syncwarp();

    // Lanes 0..3 build distinct MorphoProposals and submit via single warp-aggregated atomicAdd
    bool want_prop = false;
    MorphoProposal prop{};
    prop.dim_group_id = s_item.dim_group_id;
    prop.segment_id = s_item.segment_id;
    prop.region_id = s_item.region_id;
    prop.primary_node_id = np.logical_id[s_node_slot];
    prop.trigger_act_id = ap.logical_id[s_act_slot];
    prop.consequence_mag = ap.consequence_mag[s_act_slot];

    if (lane == 0u && s_emit_split != 0u) {
        want_prop = true;
        prop.kind = MORPHO_SPLIT_BIMODAL;
        prop.score = np.err_ema[s_node_slot];
        for (uint32_t d = 0u; d < DIM_TILE; ++d) prop.z_target[d] = ap.z_geom[s_act_slot][d];
        for (uint32_t o = 0u; o < D_OUT_V2; ++o) prop.y_target[o] = np.y_alt[s_node_slot][o];
    } else if (lane == 1u && s_emit_merge != 0u) {
        want_prop = true;
        prop.kind = MORPHO_MERGE_EQUIV;
        prop.secondary_node_id = s_merge_partner_id;
        prop.score = s_merge_score;
    } else if (lane == 2u && s_emit_expand != 0u) {
        want_prop = true;
        prop.kind = MORPHO_EXPAND_DIM;
        prop.score = np.subspace_var[s_node_slot][np.local_dim[s_node_slot]];
    } else if (lane == 3u && s_emit_pin != 0u) {
        want_prop = true;
        prop.kind = MORPHO_PIN_EXCEPTION;
        prop.score = ap.priority[s_act_slot];
        for (uint32_t d = 0u; d < D_OBS_V2; ++d) prop.x_proto[d] = ap.x_obs[s_act_slot][d];
        for (uint32_t d = 0u; d < D_CTX_V2; ++d) prop.c_proto[d] = ap.c_obs[s_act_slot][d];
        for (uint32_t o = 0u; o < D_OUT_V2; ++o) prop.y_target[o] = ap.y_outcome[s_act_slot][o];
    }
    warp_enqueue_proposal(view, want_prop, prop);

    if (lane == 0u && view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
    }
}

// ============================================================================
// KERNEL 7: k_cuda_segment_msg_deliver
// ============================================================================
// Delivers due SegmentMessageV2 items natively on-device (matching CPU_REF
// exec_segment_msg_deliver), updating target segment inbox & trajectory
// carried_ctx/energy, and enqueuing OP_FRONTIER_PROPAGATE wake WorkItems.
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__device__ __forceinline__ bool dev_deliver_segment_msg_lane(
    const CudaDeviceArenaView& view,
    const WorkItem& s_item,
    uint32_t m_idx,
    bool check_dst_seg,
    double native_time,
    WorkItem& out_wake)
{
    if (m_idx >= view.seg_message_cap) return false;
    SegmentMessageV2& msg = view.seg_messages[m_idx];
    if (msg.valid == 0u || msg.delivery_time > native_time) return false;
    if (check_dst_seg && msg.dst_seg != s_item.segment_id) return false;
    if (!dev_atomic_claim_u8_two(&msg.valid, 0u, 1u, 2u, 0u)) return false;

    if (msg.dst_seg < view.segment_count) {
        PhysicalSegmentV2& seg = view.segments[msg.dst_seg];
        atomicAdd(&seg.inbox_energy, msg.weight);
        for (uint32_t d = 0u; d < D_CARRY_V2; ++d) {
            atomicAdd(&seg.inbox_accum[d], msg.weight * msg.payload[d]);
        }
        seg.last_active_time = native_time;
    }
    if (msg.target_traj_id != 0ULL) {
        Handle64 th{};
        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, msg.target_traj_id, th) &&
            th.page_idx < view.traj_page_count && th.slot_idx < TRAJ_PAGE_CAP) {
            TrajectoryPage& tp = view.traj_pages[th.page_idx];
            if (tp.generation[th.slot_idx] == th.generation) {
                const float w = sc_clampf(msg.weight, 0.05f, 0.50f);
                for (uint32_t d = 0u; d < D_CARRY_V2; ++d) {
                    tp.carried_ctx[th.slot_idx][d] =
                        (1.0f - w) * tp.carried_ctx[th.slot_idx][d] + w * msg.payload[d];
                }
                tp.energy[th.slot_idx] = sc_clampf(tp.energy[th.slot_idx] + 0.15f * msg.weight, 0.0f, 1.0f);
            }
        }
    }
    out_wake = WorkItem{};
    out_wake.op_type = OP_FRONTIER_PROPAGATE;
    out_wake.dim_group_id = s_item.dim_group_id;
    out_wake.segment_id = msg.dst_seg;
    out_wake.region_id = s_item.region_id;
    out_wake.traj_logical_id = msg.target_traj_id;
    out_wake.act_logical_id = msg.src_act_id;
    out_wake.ready_time = native_time;
    out_wake.expire_time = native_time + 30.0;
    out_wake.priority = sc_clampf(msg.priority, 0.05f, 1.0f);
    out_wake.prob_env = 0.5f;
    if (view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->seg_msgs_delivered), 1ULL);
    }
    return true;
}

__global__ void k_cuda_segment_msg_deliver(
    CudaDeviceArenaView view,
    WorkBatchHeader batch)
{
    const uint32_t batch_idx = blockIdx.x;
    if (batch_idx >= batch.item_count) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ WorkItem s_item;
    __shared__ uint32_t s_msg_limit;
    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        uint32_t cnt = (view.d_seg_msg_count != nullptr) ? *view.d_seg_msg_count : view.seg_message_cap;
        if (cnt > view.seg_message_cap) cnt = view.seg_message_cap;
        s_msg_limit = cnt;
    }
    __syncwarp();

    const bool exact_msg = ((s_item.flags & 0x02u) != 0u); // WFLAG_EXACT_MSG
    if (exact_msg) {
        WorkItem wake{};
        const bool claimed = (lane == 0u && s_item.act_logical_id < static_cast<uint64_t>(view.seg_message_cap))
                                 ? dev_deliver_segment_msg_lane(
                                       view, s_item, static_cast<uint32_t>(s_item.act_logical_id),
                                       false, batch.batch_native_time, wake)
                                 : false;
        warp_enqueue_work_item(view, claimed, wake);
    } else {
        const uint32_t aligned = ((s_msg_limit + 31u) / 32u) * 32u;
        for (uint32_t base = 0u; base < aligned; base += K_WARP_SIZE) {
            const uint32_t m_idx = base + lane;
            WorkItem wake{};
            const bool claimed = (m_idx < s_msg_limit)
                                     ? dev_deliver_segment_msg_lane(
                                           view, s_item, m_idx,
                                           true, batch.batch_native_time, wake)
                                     : false;
            warp_enqueue_work_item(view, claimed, wake);
        }
    }

    if (lane == 0u && view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
    }
}

} // namespace

// ============================================================================
// KERNEL LAUNCHER WRAPPERS
// ============================================================================
void cuda_launch_work_compact_and_schedule(
    const CudaDeviceArenaView& view, uint32_t raw_item_count,
    double current_native_time, cudaStream_t stream)
{
    k_cuda_work_compact_and_schedule<<<1, K_WARP_SIZE, 0, stream>>>(
        view, raw_item_count, current_native_time);
}

void cuda_launch_geom_predict_resolve(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    if (batch.item_count == 0u) return;
    k_cuda_geom_predict_resolve<<<batch.item_count, K_WARP_SIZE, 0, stream>>>(view, batch);
}

void cuda_launch_hist_attn_deref(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    if (batch.item_count == 0u) return;
    k_cuda_hist_attn_deref<<<batch.item_count, K_WARP_SIZE, 0, stream>>>(view, batch);
}

void cuda_launch_frontier_propagate_and_fork(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    if (batch.item_count == 0u) return;
    k_cuda_frontier_propagate_and_fork<<<batch.item_count, K_WARP_SIZE, 0, stream>>>(view, batch);
}

void cuda_launch_retro_causal_traverse(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    if (batch.item_count == 0u) return;
    k_cuda_retro_causal_traverse<<<batch.item_count, K_WARP_SIZE, 0, stream>>>(view, batch);
}

void cuda_launch_plasticity_geom_and_propose(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    if (batch.item_count == 0u) return;
    k_cuda_plasticity_geom_and_propose<<<batch.item_count, K_WARP_SIZE, 0, stream>>>(view, batch);
}

void cuda_launch_segment_msg_deliver(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    if (batch.item_count == 0u) return;
    k_cuda_segment_msg_deliver<<<batch.item_count, K_WARP_SIZE, 0, stream>>>(view, batch);
}

// ============================================================================
// CudaContinuumBackend IMPLEMENTATION (Persistent VRAM + Zero Silent Fallback)
// ============================================================================
CudaContinuumBackend::CudaContinuumBackend(int device_ordinal)
    : device_ordinal_(device_ordinal),
      initialized_(false),
      last_status_(CudaBackendStatus::NOT_INITIALIZED),
      placement_(BackendPlacementTable::for_backend(BackendKind::CUDA_GPU)) {}

CudaContinuumBackend::~CudaContinuumBackend() {
    shutdown();
}

CudaBackendStatus CudaContinuumBackend::initialize(
    const ResourceBudget& budget,
    const ContinuumConfigV2& cfg)
{
    if (initialized_) shutdown();

    int dev_count = 0;
    CudaBackendStatus st = check_cuda(cudaGetDeviceCount(&dev_count));
    if (st != CudaBackendStatus::OK || dev_count <= 0 || device_ordinal_ >= dev_count) {
        last_status_ = CudaBackendStatus::NO_CUDA_DEVICE;
        return last_status_;
    }

    st = check_cuda(cudaSetDevice(device_ordinal_));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

    st = check_cuda(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
    if (st != CudaBackendStatus::OK) { shutdown(); last_status_ = st; return st; }
    st = check_cuda(cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking));
    if (st != CudaBackendStatus::OK) { shutdown(); last_status_ = st; return st; }
    st = check_cuda(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
    if (st != CudaBackendStatus::OK) { shutdown(); last_status_ = st; return st; }

    st = check_cuda(cudaEventCreateWithFlags(&ev_h2d_done_, cudaEventDisableTiming));
    if (st != CudaBackendStatus::OK) { shutdown(); last_status_ = st; return st; }
    st = check_cuda(cudaEventCreateWithFlags(&ev_compute_done_, cudaEventDisableTiming));
    if (st != CudaBackendStatus::OK) { shutdown(); last_status_ = st; return st; }
    st = check_cuda(cudaEventCreateWithFlags(&ev_d2h_done_, cudaEventDisableTiming));
    if (st != CudaBackendStatus::OK) { shutdown(); last_status_ = st; return st; }

    budget_ = budget;
    dev_ = CudaDeviceArenaView{};
    dev_.cfg = cfg;
    dev_.max_horizon_cap = budget.max_horizon_cap;
    allocated_vram_bytes_ = 0;
    frontier_out_pending_ = false;

    auto alloc_dev = [&](auto** ptr, size_t bytes) -> CudaBackendStatus {
        if (bytes == 0) { *ptr = nullptr; return CudaBackendStatus::OK; }
        CudaBackendStatus r = check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), bytes));
        if (r == CudaBackendStatus::OK) {
            allocated_vram_bytes_ += bytes;
            r = check_cuda(cudaMemset(*ptr, 0, bytes));
        }
        return r;
    };

    auto alloc_host = [&](auto** ptr, size_t bytes) -> CudaBackendStatus {
        if (bytes == 0) { *ptr = nullptr; return CudaBackendStatus::OK; }
        return check_cuda(cudaMallocHost(reinterpret_cast<void**>(ptr), bytes));
    };

    dev_.node_page_cap = std::max(1u, budget.max_node_pages);
    dev_.act_page_cap = std::max(1u, budget.max_act_pages);
    dev_.traj_page_cap = std::max(1u, budget.max_traj_pages);
    dev_.edge_page_cap = std::max(1u, budget.max_edge_pages);
    dev_.dim_group_page_cap = std::max(1u, budget.max_dim_group_pages);
    dev_.cold_page_cap = std::max(1u, budget.max_cold_pages);

    dev_.node_page_count = dev_.node_page_cap;
    dev_.act_page_count = dev_.act_page_cap;
    dev_.traj_page_count = dev_.traj_page_cap;
    dev_.edge_page_count = dev_.edge_page_cap;
    dev_.dim_group_page_count = dev_.dim_group_page_cap;
    dev_.cold_page_count = dev_.cold_page_cap;

    auto pow2_at_least = [](uint32_t v) -> uint32_t {
        uint32_t c = 256u;
        while (c < v) c <<= 1u;
        return c;
    };
    id_map_cap_node_ = pow2_at_least(dev_.node_page_cap * NODE_PAGE_CAP * 2u);
    id_map_cap_act_  = pow2_at_least(dev_.act_page_cap * ACT_PAGE_CAP * 2u);
    id_map_cap_traj_ = pow2_at_least(dev_.traj_page_cap * TRAJ_PAGE_CAP * 2u);
    id_map_cap_edge_ = pow2_at_least(dev_.edge_page_cap * EDGE_PAGE_CAP * 2u);
    dev_.node_id_mask = id_map_cap_node_ - 1u;
    dev_.act_id_mask  = id_map_cap_act_ - 1u;
    dev_.traj_id_mask = id_map_cap_traj_ - 1u;
    dev_.edge_id_mask = id_map_cap_edge_ - 1u;

    dev_.region_count = MAX_REGIONS_V2;
    dev_.segment_count = MAX_SEGMENTS_V2;
    dev_.seg_extra_pages_cap = std::max(64u, budget.max_node_pages);
    dev_.seg_extra_total_count = 0u;
    dev_.frontier_cap = std::max(64u, budget.max_frontier_items);
    dev_.batch_header_cap = K_TOTAL_BUCKETS;
    dev_.seg_message_cap = std::max(64u, budget.max_seg_messages);
    dev_.proposal_cap = std::max(64u, budget.max_morpho_proposals);
    dev_.delta_cap = dev_.frontier_cap;

    const uint32_t max_nodes = dev_.node_page_cap * NODE_PAGE_CAP;

    if ((st = alloc_dev(&dev_.node_pages, dev_.node_page_cap * sizeof(NodePage))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.act_pages, dev_.act_page_cap * sizeof(ActivationPage))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.traj_pages, dev_.traj_page_cap * sizeof(TrajectoryPage))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.edge_pages, dev_.edge_page_cap * sizeof(EdgePage))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.dim_group_pages, dev_.dim_group_page_cap * sizeof(DimGroupPage))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.cold_pages, dev_.cold_page_cap * sizeof(ColdSummaryPage))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.node_id_map, id_map_cap_node_ * sizeof(IdMapEntry))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.act_id_map, id_map_cap_act_ * sizeof(IdMapEntry))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.traj_id_map, id_map_cap_traj_ * sizeof(IdMapEntry))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.edge_id_map, id_map_cap_edge_ * sizeof(IdMapEntry))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.regions, MAX_REGIONS_V2 * sizeof(RegionV2))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.segments, MAX_SEGMENTS_V2 * sizeof(PhysicalSegmentV2))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_seg_extra_pages, dev_.seg_extra_pages_cap * sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_seg_extra_offsets, (MAX_SEGMENTS_V2 + 1u) * sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.frontier_in, dev_.frontier_cap * sizeof(WorkItem))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.frontier_out, dev_.frontier_cap * sizeof(WorkItem))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.frontier_compacted, dev_.frontier_cap * sizeof(WorkItem))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.batch_headers, dev_.batch_header_cap * sizeof(WorkBatchHeader))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.seg_messages, dev_.seg_message_cap * sizeof(SegmentMessageV2))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.proposals, dev_.proposal_cap * sizeof(MorphoProposal))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.delta_records, dev_.delta_cap * sizeof(NodeDeltaRecord))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_node_embed_accum, max_nodes * DIM_TILE * sizeof(float))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_node_yproto_accum, max_nodes * D_OUT_V2 * sizeof(float))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_node_fatigue_accum, max_nodes * sizeof(float))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_node_meta_accum, max_nodes * sizeof(float))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_node_err_accum, max_nodes * sizeof(float))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_node_accum_hits, max_nodes * sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_proposal_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_next_frontier_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_delta_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_batch_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_compacted_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_seg_msg_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_act_alloc_cursor, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_traj_alloc_cursor, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_next_logical_id, sizeof(uint64_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_stats, sizeof(AccountingStats))) != CudaBackendStatus::OK) {
        shutdown();
        last_status_ = st;
        return st;
    }

    pinned_.sensory_ingress_cap = dev_.frontier_cap;
    pinned_.proposals_cap = dev_.proposal_cap;
    pinned_.deltas_cap = dev_.delta_cap;
    pinned_.batch_headers_cap = dev_.batch_header_cap;

    if ((st = alloc_host(&pinned_.sensory_ingress, pinned_.sensory_ingress_cap * sizeof(WorkItem))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.proposals, pinned_.proposals_cap * sizeof(MorphoProposal))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.deltas, pinned_.deltas_cap * sizeof(NodeDeltaRecord))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.batch_headers, pinned_.batch_headers_cap * sizeof(WorkBatchHeader))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.stats, sizeof(AccountingStats))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.counters, 4u * sizeof(uint32_t))) != CudaBackendStatus::OK) {
        shutdown();
        last_status_ = st;
        return st;
    }

    dirty_.resize(dev_.node_page_cap, dev_.act_page_cap, dev_.traj_page_cap,
                  dev_.edge_page_cap, dev_.dim_group_page_cap);
    dirty_.mark_all_h2d();

    initialized_ = true;
    last_status_ = CudaBackendStatus::OK;
    return CudaBackendStatus::OK;
}

void CudaContinuumBackend::shutdown() {
    if (compute_stream_) cudaStreamSynchronize(compute_stream_);
    if (h2d_stream_) cudaStreamSynchronize(h2d_stream_);
    if (d2h_stream_) cudaStreamSynchronize(d2h_stream_);

    auto free_dev = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };

    free_dev(dev_.node_pages);
    free_dev(dev_.act_pages);
    free_dev(dev_.traj_pages);
    free_dev(dev_.edge_pages);
    free_dev(dev_.dim_group_pages);
    free_dev(dev_.cold_pages);
    free_dev(dev_.node_id_map);
    free_dev(dev_.act_id_map);
    free_dev(dev_.traj_id_map);
    free_dev(dev_.edge_id_map);
    free_dev(dev_.regions);
    free_dev(dev_.segments);
    free_dev(dev_.d_seg_extra_pages);
    free_dev(dev_.d_seg_extra_offsets);
    dev_.seg_extra_pages_cap = 0u;
    dev_.seg_extra_total_count = 0u;
    frontier_out_pending_ = false;
    free_dev(dev_.frontier_in);
    free_dev(dev_.frontier_out);
    free_dev(dev_.frontier_compacted);
    free_dev(dev_.batch_headers);
    free_dev(dev_.seg_messages);
    free_dev(dev_.proposals);
    free_dev(dev_.delta_records);
    free_dev(dev_.d_node_embed_accum);
    free_dev(dev_.d_node_yproto_accum);
    free_dev(dev_.d_node_fatigue_accum);
    free_dev(dev_.d_node_meta_accum);
    free_dev(dev_.d_node_err_accum);
    free_dev(dev_.d_node_accum_hits);
    free_dev(dev_.d_proposal_count);
    free_dev(dev_.d_next_frontier_count);
    free_dev(dev_.d_delta_count);
    free_dev(dev_.d_batch_count);
    free_dev(dev_.d_compacted_count);
    free_dev(dev_.d_seg_msg_count);
    free_dev(dev_.d_act_alloc_cursor);
    free_dev(dev_.d_traj_alloc_cursor);
    free_dev(dev_.d_next_logical_id);
    free_dev(dev_.d_stats);

    free_host(pinned_.sensory_ingress);
    free_host(pinned_.proposals);
    free_host(pinned_.deltas);
    free_host(pinned_.batch_headers);
    free_host(pinned_.stats);
    free_host(pinned_.counters);

    if (ev_h2d_done_)     { cudaEventDestroy(ev_h2d_done_);     ev_h2d_done_ = nullptr; }
    if (ev_compute_done_) { cudaEventDestroy(ev_compute_done_); ev_compute_done_ = nullptr; }
    if (ev_d2h_done_)     { cudaEventDestroy(ev_d2h_done_);     ev_d2h_done_ = nullptr; }
    if (compute_stream_)  { cudaStreamDestroy(compute_stream_); compute_stream_ = nullptr; }
    if (h2d_stream_)      { cudaStreamDestroy(h2d_stream_);     h2d_stream_ = nullptr; }
    if (d2h_stream_)      { cudaStreamDestroy(d2h_stream_);     d2h_stream_ = nullptr; }

    allocated_vram_bytes_ = 0;
    initialized_ = false;
}

CudaBackendStatus CudaContinuumBackend::ensure_capacity(
    const ResourceBudget& required,
    uint32_t required_node_id_cap,
    uint32_t required_act_id_cap,
    uint32_t required_traj_id_cap,
    uint32_t required_edge_id_cap)
{
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }
    synchronize();

    auto grow_pool = [&](auto*& d_ptr, uint32_t& cur_cap, uint32_t need_cap,
                         std::vector<uint8_t>& h2d_vec, std::vector<uint8_t>& d2h_vec) -> CudaBackendStatus {
        using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(d_ptr)>>;
        if (need_cap <= cur_cap) return CudaBackendStatus::OK;
        uint32_t new_cap = cur_cap;
        while (new_cap < need_cap) new_cap *= 2u;

        ElemT* new_ptr = nullptr;
        CudaBackendStatus st = check_cuda(cudaMalloc(reinterpret_cast<void**>(&new_ptr), new_cap * sizeof(ElemT)));
        if (st != CudaBackendStatus::OK) return st;
        st = check_cuda(cudaMemsetAsync(new_ptr + cur_cap, 0, (new_cap - cur_cap) * sizeof(ElemT), compute_stream_));
        if (st == CudaBackendStatus::OK) {
            st = check_cuda(cudaMemcpyAsync(new_ptr, d_ptr, cur_cap * sizeof(ElemT),
                                            cudaMemcpyDeviceToDevice, compute_stream_));
        }
        if (st != CudaBackendStatus::OK) {
            cudaFree(new_ptr);
            return st;
        }
        cudaStreamSynchronize(compute_stream_);
        cudaFree(d_ptr);
        d_ptr = new_ptr;
        allocated_vram_bytes_ += static_cast<uint64_t>(new_cap - cur_cap) * sizeof(ElemT);
        h2d_vec.resize(new_cap, 1u);
        d2h_vec.resize(new_cap, 0u);
        cur_cap = new_cap;
        return CudaBackendStatus::OK;
    };

    CudaBackendStatus st = CudaBackendStatus::OK;
    const uint32_t prev_node_cap = dev_.node_page_cap;
    if ((st = grow_pool(dev_.node_pages, dev_.node_page_cap, required.max_node_pages,
                        dirty_.node_h2d, dirty_.node_d2h)) != CudaBackendStatus::OK ||
        (st = grow_pool(dev_.act_pages, dev_.act_page_cap, required.max_act_pages,
                        dirty_.act_h2d, dirty_.act_d2h)) != CudaBackendStatus::OK ||
        (st = grow_pool(dev_.traj_pages, dev_.traj_page_cap, required.max_traj_pages,
                        dirty_.traj_h2d, dirty_.traj_d2h)) != CudaBackendStatus::OK ||
        (st = grow_pool(dev_.edge_pages, dev_.edge_page_cap, required.max_edge_pages,
                        dirty_.edge_h2d, dirty_.edge_d2h)) != CudaBackendStatus::OK ||
        (st = grow_pool(dev_.dim_group_pages, dev_.dim_group_page_cap, required.max_dim_group_pages,
                        dirty_.dim_h2d, dirty_.dim_d2h)) != CudaBackendStatus::OK) {
        last_status_ = st;
        return st;
    }

    if (dev_.node_page_cap > prev_node_cap) {
        const uint32_t old_nodes = prev_node_cap * NODE_PAGE_CAP;
        const uint32_t new_nodes = dev_.node_page_cap * NODE_PAGE_CAP;
        auto grow_accum = [&](auto*& ptr, uint32_t stride) -> CudaBackendStatus {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            T* np = nullptr;
            CudaBackendStatus r = check_cuda(cudaMalloc(reinterpret_cast<void**>(&np),
                                                        static_cast<size_t>(new_nodes) * stride * sizeof(T)));
            if (r != CudaBackendStatus::OK) return r;
            r = check_cuda(cudaMemsetAsync(np + static_cast<size_t>(old_nodes) * stride, 0,
                                           static_cast<size_t>(new_nodes - old_nodes) * stride * sizeof(T),
                                           compute_stream_));
            if (r == CudaBackendStatus::OK && ptr != nullptr) {
                r = check_cuda(cudaMemcpyAsync(np, ptr,
                                               static_cast<size_t>(old_nodes) * stride * sizeof(T),
                                               cudaMemcpyDeviceToDevice, compute_stream_));
            }
            if (r != CudaBackendStatus::OK) { cudaFree(np); return r; }
            cudaStreamSynchronize(compute_stream_);
            cudaFree(ptr);
            ptr = np;
            allocated_vram_bytes_ += static_cast<uint64_t>(new_nodes - old_nodes) * stride * sizeof(T);
            return CudaBackendStatus::OK;
        };
        if ((st = grow_accum(dev_.d_node_embed_accum, DIM_TILE)) != CudaBackendStatus::OK ||
            (st = grow_accum(dev_.d_node_yproto_accum, D_OUT_V2)) != CudaBackendStatus::OK ||
            (st = grow_accum(dev_.d_node_fatigue_accum, 1u)) != CudaBackendStatus::OK ||
            (st = grow_accum(dev_.d_node_meta_accum, 1u)) != CudaBackendStatus::OK ||
            (st = grow_accum(dev_.d_node_err_accum, 1u)) != CudaBackendStatus::OK ||
            (st = grow_accum(dev_.d_node_accum_hits, 1u)) != CudaBackendStatus::OK) {
            last_status_ = st;
            return st;
        }
    }

    auto grow_id_map = [&](IdMapEntry*& d_map, uint32_t& cur_cap, uint32_t& mask, uint32_t need) -> CudaBackendStatus {
        if (need <= cur_cap) return CudaBackendStatus::OK;
        uint32_t nc = std::max(cur_cap, 256u);
        while (nc < need) nc <<= 1u;
        const size_t new_bytes = static_cast<size_t>(nc) * sizeof(IdMapEntry);
        const size_t old_bytes = static_cast<size_t>(cur_cap) * sizeof(IdMapEntry);
        IdMapEntry* nm = nullptr;
        CudaBackendStatus r = check_cuda(cudaMalloc(reinterpret_cast<void**>(&nm), new_bytes));
        if (r != CudaBackendStatus::OK) return r;
        r = check_cuda(cudaMemsetAsync(nm, 0, new_bytes, h2d_stream_));
        if (r == CudaBackendStatus::OK) {
            r = check_cuda(cudaStreamSynchronize(h2d_stream_));
        }
        if (r != CudaBackendStatus::OK) {
            cudaFree(nm);
            return r;
        }
        cudaFree(d_map);
        d_map = nm;
        allocated_vram_bytes_ = (allocated_vram_bytes_ >= old_bytes)
                                    ? (allocated_vram_bytes_ - old_bytes + new_bytes)
                                    : new_bytes;
        cur_cap = nc;
        mask = nc - 1u;
        dirty_.id_maps_h2d = true;
        return CudaBackendStatus::OK;
    };

    dev_.max_horizon_cap = required.max_horizon_cap;

    if ((st = grow_id_map(dev_.node_id_map, id_map_cap_node_, dev_.node_id_mask, required_node_id_cap)) != CudaBackendStatus::OK ||
        (st = grow_id_map(dev_.act_id_map, id_map_cap_act_, dev_.act_id_mask, required_act_id_cap)) != CudaBackendStatus::OK ||
        (st = grow_id_map(dev_.traj_id_map, id_map_cap_traj_, dev_.traj_id_mask, required_traj_id_cap)) != CudaBackendStatus::OK ||
        (st = grow_id_map(dev_.edge_id_map, id_map_cap_edge_, dev_.edge_id_mask, required_edge_id_cap)) != CudaBackendStatus::OK) {
        last_status_ = st;
        return st;
    }

    last_status_ = CudaBackendStatus::OK;
    return last_status_;
}

CudaBackendStatus CudaContinuumBackend::upload_dirty_pages(const HostArenaMirror& host_mirror) {
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }

    uint64_t bytes_sent = 0ULL;
    auto sync_pool_h2d = [&](auto* d_pool, const auto* h_pool, uint32_t count, uint32_t cap,
                             std::vector<uint8_t>& flags) -> CudaBackendStatus {
        using ElemT = std::remove_pointer_t<decltype(d_pool)>;
        if (!h_pool) return CudaBackendStatus::OK;
        const uint32_t n = std::min(count, cap);
        for (uint32_t p = 0u; p < n; ++p) {
            if (!flags[p]) continue;
            CudaBackendStatus r = check_cuda(cudaMemcpyAsync(
                d_pool + p, h_pool + p, sizeof(ElemT), cudaMemcpyHostToDevice, h2d_stream_));
            if (r != CudaBackendStatus::OK) return r;
            flags[p] = 0u;
            bytes_sent += sizeof(ElemT);
        }
        return CudaBackendStatus::OK;
    };

    CudaBackendStatus st = CudaBackendStatus::OK;
    if ((st = sync_pool_h2d(dev_.node_pages, host_mirror.node_pages, host_mirror.node_page_count,
                            dev_.node_page_cap, dirty_.node_h2d)) != CudaBackendStatus::OK ||
        (st = sync_pool_h2d(dev_.act_pages, host_mirror.act_pages, host_mirror.act_page_count,
                            dev_.act_page_cap, dirty_.act_h2d)) != CudaBackendStatus::OK ||
        (st = sync_pool_h2d(dev_.traj_pages, host_mirror.traj_pages, host_mirror.traj_page_count,
                            dev_.traj_page_cap, dirty_.traj_h2d)) != CudaBackendStatus::OK ||
        (st = sync_pool_h2d(dev_.edge_pages, host_mirror.edge_pages, host_mirror.edge_page_count,
                            dev_.edge_page_cap, dirty_.edge_h2d)) != CudaBackendStatus::OK ||
        (st = sync_pool_h2d(dev_.dim_group_pages, host_mirror.dim_group_pages, host_mirror.dim_group_page_count,
                            dev_.dim_group_page_cap, dirty_.dim_h2d)) != CudaBackendStatus::OK) {
        last_status_ = st;
        return st;
    }

    dev_.node_page_count = std::min(host_mirror.node_page_count, dev_.node_page_cap);
    dev_.act_page_count  = std::min(host_mirror.act_page_count, dev_.act_page_cap);
    dev_.traj_page_count = std::min(host_mirror.traj_page_count, dev_.traj_page_cap);
    dev_.edge_page_count = std::min(host_mirror.edge_page_count, dev_.edge_page_cap);
    dev_.dim_group_page_count = std::min(host_mirror.dim_group_page_count, dev_.dim_group_page_cap);

    if (host_mirror.max_horizon_cap > 0u) {
        dev_.max_horizon_cap = host_mirror.max_horizon_cap;
    }

    if (dirty_.id_maps_h2d) {
        auto up_map = [&](IdMapEntry* d_m, const IdMapEntry* h_m, uint32_t cap, uint32_t d_cap,
                          uint32_t& out_mask) -> CudaBackendStatus {
            if (!h_m || cap == 0u) return CudaBackendStatus::OK;
            const uint32_t n = std::min(cap, d_cap);
            if (n > 0u && (n & (n - 1u)) == 0u) {
                out_mask = n - 1u;
            }
            bytes_sent += static_cast<uint64_t>(n) * sizeof(IdMapEntry);
            return check_cuda(cudaMemcpyAsync(d_m, h_m, n * sizeof(IdMapEntry), cudaMemcpyHostToDevice, h2d_stream_));
        };
        if ((st = up_map(dev_.node_id_map, host_mirror.node_id_map, host_mirror.node_id_cap, id_map_cap_node_, dev_.node_id_mask)) != CudaBackendStatus::OK ||
            (st = up_map(dev_.act_id_map,  host_mirror.act_id_map,  host_mirror.act_id_cap,  id_map_cap_act_,  dev_.act_id_mask))  != CudaBackendStatus::OK ||
            (st = up_map(dev_.traj_id_map, host_mirror.traj_id_map, host_mirror.traj_id_cap, id_map_cap_traj_, dev_.traj_id_mask)) != CudaBackendStatus::OK ||
            (st = up_map(dev_.edge_id_map, host_mirror.edge_id_map, host_mirror.edge_id_cap, id_map_cap_edge_, dev_.edge_id_mask)) != CudaBackendStatus::OK) {
            last_status_ = st;
            return st;
        }
        dirty_.id_maps_h2d = false;
    }

    if (dirty_.regions_h2d && host_mirror.regions != nullptr && host_mirror.region_count > 0u) {
        const uint32_t rc = std::min(host_mirror.region_count, MAX_REGIONS_V2);
        st = check_cuda(cudaMemcpyAsync(dev_.regions, host_mirror.regions,
                                        rc * sizeof(RegionV2), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        dev_.region_count = rc;
        bytes_sent += static_cast<uint64_t>(rc) * sizeof(RegionV2);
        dirty_.regions_h2d = false;
    }

    if (dirty_.segments_h2d && host_mirror.segments != nullptr && host_mirror.segment_count > 0u) {
        const uint32_t sc = std::min(host_mirror.segment_count, MAX_SEGMENTS_V2);
        st = check_cuda(cudaMemcpyAsync(dev_.segments, host_mirror.segments,
                                        sc * sizeof(PhysicalSegmentV2), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        dev_.segment_count = sc;
        bytes_sent += static_cast<uint64_t>(sc) * sizeof(PhysicalSegmentV2);

        // Mirror ContinuumV2State::seg_extra_node_pages (>8 node pages/segment) as flat CSR
        host_seg_extra_offsets_.assign(MAX_SEGMENTS_V2 + 1u, 0u);
        host_seg_extra_pages_.clear();
        if (host_mirror.seg_extra_node_pages != nullptr) {
            const uint32_t arr_n = std::min(host_mirror.seg_extra_array_count, MAX_SEGMENTS_V2);
            for (uint32_t s = 0u; s < arr_n; ++s) {
                host_seg_extra_offsets_[s] = static_cast<uint32_t>(host_seg_extra_pages_.size());
                const auto& vec = host_mirror.seg_extra_node_pages[s];
                host_seg_extra_pages_.insert(host_seg_extra_pages_.end(), vec.begin(), vec.end());
            }
            for (uint32_t s = arr_n; s <= MAX_SEGMENTS_V2; ++s) {
                host_seg_extra_offsets_[s] = static_cast<uint32_t>(host_seg_extra_pages_.size());
            }
        }
        const uint32_t total_extra = static_cast<uint32_t>(host_seg_extra_pages_.size());
        if (total_extra > dev_.seg_extra_pages_cap) {
            uint32_t new_cap = std::max(64u, dev_.seg_extra_pages_cap);
            while (new_cap < total_extra) new_cap *= 2u;
            uint32_t* new_ptr = nullptr;
            const size_t new_bytes = static_cast<size_t>(new_cap) * sizeof(uint32_t);
            const size_t old_bytes = static_cast<size_t>(dev_.seg_extra_pages_cap) * sizeof(uint32_t);
            st = check_cuda(cudaMalloc(reinterpret_cast<void**>(&new_ptr), new_bytes));
            if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
            cudaStreamSynchronize(compute_stream_);
            cudaFree(dev_.d_seg_extra_pages);
            dev_.d_seg_extra_pages = new_ptr;
            allocated_vram_bytes_ = (allocated_vram_bytes_ >= old_bytes)
                                        ? (allocated_vram_bytes_ - old_bytes + new_bytes)
                                        : new_bytes;
            dev_.seg_extra_pages_cap = new_cap;
        }
        if (dev_.d_seg_extra_offsets != nullptr) {
            st = check_cuda(cudaMemcpyAsync(dev_.d_seg_extra_offsets, host_seg_extra_offsets_.data(),
                                            (MAX_SEGMENTS_V2 + 1u) * sizeof(uint32_t),
                                            cudaMemcpyHostToDevice, h2d_stream_));
            if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
            bytes_sent += static_cast<uint64_t>(MAX_SEGMENTS_V2 + 1u) * sizeof(uint32_t);
        }
        if (total_extra > 0u && dev_.d_seg_extra_pages != nullptr) {
            st = check_cuda(cudaMemcpyAsync(dev_.d_seg_extra_pages, host_seg_extra_pages_.data(),
                                            static_cast<size_t>(total_extra) * sizeof(uint32_t),
                                            cudaMemcpyHostToDevice, h2d_stream_));
            if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
            bytes_sent += static_cast<uint64_t>(total_extra) * sizeof(uint32_t);
        }
        dev_.seg_extra_total_count = total_extra;
        dirty_.segments_h2d = false;
    }

    st = check_cuda(cudaEventRecord(ev_h2d_done_, h2d_stream_));
    if (st == CudaBackendStatus::OK) {
        st = check_cuda(cudaStreamWaitEvent(compute_stream_, ev_h2d_done_, 0u));
    }
    if (st == CudaBackendStatus::OK && bytes_sent > 0ULL && pinned_.stats != nullptr) {
        pinned_.stats->host_to_device_bytes += bytes_sent;
    }
    last_status_ = st;
    return st;
}

CudaBackendStatus CudaContinuumBackend::download_dirty_pages(HostArenaMirror& host_mirror) {
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }

    CudaBackendStatus st = check_cuda(cudaEventRecord(ev_compute_done_, compute_stream_));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
    st = check_cuda(cudaStreamWaitEvent(d2h_stream_, ev_compute_done_, 0u));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

    uint64_t bytes_recv = 0ULL;
    auto sync_pool_d2h = [&](const auto* d_pool, auto* h_pool, uint32_t count, uint32_t cap,
                             std::vector<uint8_t>& flags) -> CudaBackendStatus {
        using ElemT = std::remove_pointer_t<decltype(h_pool)>;
        if (!h_pool) return CudaBackendStatus::OK;
        const uint32_t n = std::min(count, cap);
        for (uint32_t p = 0u; p < n; ++p) {
            if (!flags[p]) continue;
            CudaBackendStatus r = check_cuda(cudaMemcpyAsync(
                h_pool + p, d_pool + p, sizeof(ElemT), cudaMemcpyDeviceToHost, d2h_stream_));
            if (r != CudaBackendStatus::OK) return r;
            flags[p] = 0u;
            bytes_recv += sizeof(ElemT);
        }
        return CudaBackendStatus::OK;
    };

    if ((st = sync_pool_d2h(dev_.node_pages, host_mirror.node_pages, host_mirror.node_page_count,
                            dev_.node_page_cap, dirty_.node_d2h)) != CudaBackendStatus::OK ||
        (st = sync_pool_d2h(dev_.act_pages, host_mirror.act_pages, host_mirror.act_page_count,
                            dev_.act_page_cap, dirty_.act_d2h)) != CudaBackendStatus::OK ||
        (st = sync_pool_d2h(dev_.traj_pages, host_mirror.traj_pages, host_mirror.traj_page_count,
                            dev_.traj_page_cap, dirty_.traj_d2h)) != CudaBackendStatus::OK) {
        last_status_ = st;
        return st;
    }

    st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st == CudaBackendStatus::OK && pinned_.stats != nullptr) {
        pinned_.stats->device_to_host_bytes += bytes_recv;
    }
    last_status_ = st;
    return st;
}

CudaBackendStatus CudaContinuumBackend::stage_sensory_ingress(const WorkItem* items, uint32_t count) {
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }
    if (count > 0u && items == nullptr) {
        last_status_ = CudaBackendStatus::INVALID_ARGUMENT;
        return last_status_;
    }
    if (count > pinned_.sensory_ingress_cap) {
        last_status_ = CudaBackendStatus::CAPACITY_EXCEEDED;
        return last_status_;
    }
    if (count == 0u) {
        dev_.current_frontier_in_count = 0u;
        frontier_out_pending_ = false;
        last_status_ = CudaBackendStatus::OK;
        return last_status_;
    }

    std::memcpy(pinned_.sensory_ingress, items, count * sizeof(WorkItem));
    CudaBackendStatus st = check_cuda(cudaMemcpyAsync(
        dev_.frontier_in, pinned_.sensory_ingress, count * sizeof(WorkItem),
        cudaMemcpyHostToDevice, h2d_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaEventRecord(ev_h2d_done_, h2d_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(compute_stream_, ev_h2d_done_, 0u));
    if (st == CudaBackendStatus::OK) {
        dev_.current_frontier_in_count = count;
        frontier_out_pending_ = false;
        if (pinned_.stats != nullptr) {
            pinned_.stats->host_to_device_bytes += static_cast<uint64_t>(count) * sizeof(WorkItem);
        }
    }
    last_status_ = st;
    return st;
}

CudaBackendStatus CudaContinuumBackend::compact_and_schedule_device(
    uint32_t raw_item_count,
    double native_time,
    uint32_t& out_batch_count)
{
    out_batch_count = 0u;
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }

    CudaBackendStatus st = check_cuda(cudaMemsetAsync(dev_.d_next_frontier_count, 0, sizeof(uint32_t), compute_stream_));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

    cuda_launch_work_compact_and_schedule(dev_, raw_item_count, native_time, compute_stream_);

    st = check_cuda(cudaMemcpyAsync(&pinned_.counters[3], dev_.d_batch_count, sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, compute_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
    if (st == CudaBackendStatus::OK) {
        out_batch_count = std::min(pinned_.counters[3], dev_.batch_header_cap);
        if (out_batch_count > 0u) {
            st = check_cuda(cudaMemcpyAsync(
                pinned_.batch_headers, dev_.batch_headers,
                out_batch_count * sizeof(WorkBatchHeader), cudaMemcpyDeviceToHost, compute_stream_));
            if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
        }
    }
    last_status_ = st;
    return st;
}

void CudaContinuumBackend::bind_state(ContinuumV2State* state) {
    state_ = state;
    frontier_out_pending_ = false;
    if (state_ != nullptr) {
        equiv_.deterministic_reduction = state_->cfg.deterministic_reduction;
        dev_.cfg = state_->cfg;
        dev_.current_native_time = state_->native_time;
        dev_.max_horizon_cap = state_->budget.max_horizon_cap;
        if (initialized_) {
            dirty_.resize(dev_.node_page_cap, dev_.act_page_cap, dev_.traj_page_cap,
                          dev_.edge_page_cap, dev_.dim_group_page_cap);
            dirty_.mark_all_h2d();
        }
    }
}

void CudaContinuumBackend::sync_host_to_device() {
    if (state_ == nullptr) {
        last_status_ = CudaBackendStatus::INVALID_ARGUMENT;
        throw std::runtime_error("CudaContinuumBackend::sync_host_to_device: state not bound");
    }
    if (!initialized_) {
        CudaBackendStatus st = initialize(state_->budget, state_->cfg);
        if (st != CudaBackendStatus::OK) {
            throw std::runtime_error(std::string("CudaContinuumBackend::initialize failed: ") + cuda_status_str(st));
        }
    }
    equiv_.deterministic_reduction = state_->cfg.deterministic_reduction;
    dev_.cfg = state_->cfg;
    dev_.current_native_time = state_->native_time;
    dev_.max_horizon_cap = state_->budget.max_horizon_cap;

    CudaBackendStatus st = ensure_capacity(
        state_->budget,
        static_cast<uint32_t>(state_->node_id_map.entries.size()),
        static_cast<uint32_t>(state_->act_id_map.entries.size()),
        static_cast<uint32_t>(state_->traj_id_map.entries.size()),
        static_cast<uint32_t>(state_->edge_id_map.entries.size()));
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::ensure_capacity failed: ") + cuda_status_str(st));
    }

    dirty_.mark_all_h2d();
    HostArenaMirror mirror = HostArenaMirror::from_state(*state_);
    st = upload_dirty_pages(mirror);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::upload_dirty_pages failed: ") + cuda_status_str(st));
    }

    if (!state_->frontier.empty()) {
        if (frontier_out_pending_) {
            st = check_cuda(cudaMemcpyAsync(
                &pinned_.counters[1], dev_.d_next_frontier_count,
                sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
            if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
            if (st != CudaBackendStatus::OK) {
                last_status_ = st;
                throw std::runtime_error(std::string("CudaContinuumBackend::sync_host_to_device frontier swap failed: ") + cuda_status_str(st));
            }
            std::swap(dev_.frontier_in, dev_.frontier_out);
            dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
            frontier_out_pending_ = false;

            const uint32_t room = (dev_.frontier_cap > dev_.current_frontier_in_count)
                                      ? (dev_.frontier_cap - dev_.current_frontier_in_count)
                                      : 0u;
            const uint32_t n_add = std::min<uint32_t>(static_cast<uint32_t>(state_->frontier.size()), room);
            if (n_add > 0u) {
                std::memcpy(pinned_.sensory_ingress, state_->frontier.data(), n_add * sizeof(WorkItem));
                st = check_cuda(cudaMemcpyAsync(
                    dev_.frontier_in + dev_.current_frontier_in_count,
                    pinned_.sensory_ingress, n_add * sizeof(WorkItem),
                    cudaMemcpyHostToDevice, h2d_stream_));
                if (st == CudaBackendStatus::OK) st = check_cuda(cudaEventRecord(ev_h2d_done_, h2d_stream_));
                if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(compute_stream_, ev_h2d_done_, 0u));
                if (st != CudaBackendStatus::OK) {
                    last_status_ = st;
                    throw std::runtime_error(std::string("CudaContinuumBackend::sync_host_to_device frontier append failed: ") + cuda_status_str(st));
                }
                dev_.current_frontier_in_count += n_add;
                if (pinned_.stats != nullptr) {
                    pinned_.stats->host_to_device_bytes += static_cast<uint64_t>(n_add) * sizeof(WorkItem);
                }
            }
        } else {
            const uint32_t n = std::min<uint32_t>(
                static_cast<uint32_t>(state_->frontier.size()), dev_.frontier_cap);
            st = stage_sensory_ingress(state_->frontier.data(), n);
            if (st != CudaBackendStatus::OK) {
                throw std::runtime_error(std::string("CudaContinuumBackend::stage_sensory_ingress failed: ") + cuda_status_str(st));
            }
        }
        state_->frontier.clear();
    } else if (!frontier_out_pending_) {
        dev_.current_frontier_in_count = 0u;
    }
}

void CudaContinuumBackend::sync_device_to_host() {
    if (state_ == nullptr || !initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::sync_device_to_host: not initialized");
    }
    HostArenaMirror mirror = HostArenaMirror::from_state(*state_);
    CudaBackendStatus st = download_dirty_pages(mirror);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::download_dirty_pages failed: ") + cuda_status_str(st));
    }
    AccountingStats dev_stats{};
    st = readback_stats(dev_stats);
    if (st == CudaBackendStatus::OK) {
        state_->stats = dev_stats;
    }
}

std::vector<WorkBatchHeader> CudaContinuumBackend::compact_and_schedule_batches(uint32_t max_batches) {
    if (state_ == nullptr || !initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::compact_and_schedule_batches: not initialized");
    }

    // Promote GPU-resident frontier_out from prior compact/execute step into frontier_in
    if (frontier_out_pending_) {
        CudaBackendStatus st_swap = check_cuda(cudaMemcpyAsync(
            &pinned_.counters[1], dev_.d_next_frontier_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
        if (st_swap == CudaBackendStatus::OK) {
            st_swap = check_cuda(cudaStreamSynchronize(compute_stream_));
        }
        if (st_swap != CudaBackendStatus::OK) {
            last_status_ = st_swap;
            throw std::runtime_error(std::string("CudaContinuumBackend::compact_and_schedule_batches swap failed: ") + cuda_status_str(st_swap));
        }
        std::swap(dev_.frontier_in, dev_.frontier_out);
        dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
        frontier_out_pending_ = false;
    }

    // Upload any host-dirtied pages (e.g. from commit_deltas()) before next GPU dispatch
    {
        auto any_dirty = [](const std::vector<uint8_t>& v) {
            for (uint8_t b : v) { if (b != 0u) return true; }
            return false;
        };
        if (dirty_.id_maps_h2d || dirty_.regions_h2d || dirty_.segments_h2d ||
            any_dirty(dirty_.node_h2d) || any_dirty(dirty_.act_h2d) ||
            any_dirty(dirty_.traj_h2d) || any_dirty(dirty_.edge_h2d) ||
            any_dirty(dirty_.dim_h2d)) {
            HostArenaMirror mirror = HostArenaMirror::from_state(*state_);
            CudaBackendStatus st_up = upload_dirty_pages(mirror);
            if (st_up != CudaBackendStatus::OK) {
                throw std::runtime_error(std::string("CudaContinuumBackend::upload_dirty_pages failed: ") + cuda_status_str(st_up));
            }
        }
    }

    // Append any newly queued host frontier items (e.g. queue_due_segment_messages)
    if (!state_->frontier.empty()) {
        const uint32_t room = (dev_.frontier_cap > dev_.current_frontier_in_count)
                                  ? (dev_.frontier_cap - dev_.current_frontier_in_count)
                                  : 0u;
        const uint32_t n_add = std::min<uint32_t>(static_cast<uint32_t>(state_->frontier.size()), room);
        if (n_add > 0u && pinned_.sensory_ingress != nullptr) {
            std::memcpy(pinned_.sensory_ingress, state_->frontier.data(), n_add * sizeof(WorkItem));
            CudaBackendStatus st_add = check_cuda(cudaMemcpyAsync(
                dev_.frontier_in + dev_.current_frontier_in_count,
                pinned_.sensory_ingress, n_add * sizeof(WorkItem),
                cudaMemcpyHostToDevice, h2d_stream_));
            if (st_add == CudaBackendStatus::OK) st_add = check_cuda(cudaEventRecord(ev_h2d_done_, h2d_stream_));
            if (st_add == CudaBackendStatus::OK) st_add = check_cuda(cudaStreamWaitEvent(compute_stream_, ev_h2d_done_, 0u));
            if (st_add != CudaBackendStatus::OK) {
                last_status_ = st_add;
                throw std::runtime_error(std::string("CudaContinuumBackend::compact_and_schedule_batches ingress append failed: ") + cuda_status_str(st_add));
            }
            dev_.current_frontier_in_count += n_add;
            if (pinned_.stats != nullptr) {
                pinned_.stats->host_to_device_bytes += static_cast<uint64_t>(n_add) * sizeof(WorkItem);
            }
        }
        state_->frontier.clear();
    }

    uint32_t batch_cnt = 0u;
    CudaBackendStatus st = compact_and_schedule_device(
        dev_.current_frontier_in_count, state_->native_time, batch_cnt);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::compact_and_schedule_device failed: ") + cuda_status_str(st));
    }
    frontier_out_pending_ = true;

    const uint32_t take = (max_batches > 0u) ? std::min(batch_cnt, max_batches) : batch_cnt;
    std::vector<WorkBatchHeader> out;
    if (take > 0u && pinned_.batch_headers != nullptr) {
        out.assign(pinned_.batch_headers, pinned_.batch_headers + take);
    }
    return out;
}

void CudaContinuumBackend::execute_batch(const WorkBatchHeader& batch) {
    const double t = (state_ != nullptr) ? state_->native_time : batch.batch_native_time;
    CudaBackendStatus st = dispatch_batch_status(batch, t);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::execute_batch failed: ") + cuda_status_str(st));
    }
}

void CudaContinuumBackend::commit_deltas() {
    if (state_ == nullptr || !initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::commit_deltas: not initialized");
    }
    synchronize();
    if (state_->cfg.deterministic_reduction != 0u) {
        std::vector<NodeDeltaRecord> deltas;
        CudaBackendStatus st = readback_deltas(deltas);
        if (st != CudaBackendStatus::OK) {
            throw std::runtime_error(std::string("CudaContinuumBackend::readback_deltas failed: ") + cuda_status_str(st));
        }
        std::sort(deltas.begin(), deltas.end(), [](const NodeDeltaRecord& a, const NodeDeltaRecord& b) {
            if (a.node_logical_id != b.node_logical_id) return a.node_logical_id < b.node_logical_id;
            return a.act_logical_id < b.act_logical_id;
        });
        for (const NodeDeltaRecord& rec : deltas) {
            Handle64 nh{};
            if (!state_->resolve_node_handle(rec.node_logical_id, nh, true)) continue;
            NodePage& pg = state_->node_pages[nh.page_idx];
            const uint32_t s = nh.slot_idx;

            for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                pg.embed[s][d] += rec.d_embed[d];
            }
            {
                float n2 = 0.0f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) n2 += pg.embed[s][d] * pg.embed[s][d];
                if (n2 > 1e-10f) {
                    const float inv = 1.0f / std::sqrt(n2);
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) pg.embed[s][d] *= inv;
                }
            }
            for (size_t dg_idx = 0; dg_idx < state_->dim_group_pages.size(); ++dg_idx) {
                DimGroupPage& dg = state_->dim_group_pages[dg_idx];
                if (dg.node_page_idx == nh.page_idx && dg.group_id == 0u) {
                    std::memcpy(dg.coords[s], pg.embed[s], sizeof(float) * DIM_TILE);
                    dirty_.mark_dim_h2d(static_cast<uint32_t>(dg_idx));
                    break;
                }
            }

            for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                pg.y_proto[s][o] += rec.d_y_proto[o];
            }
            {
                float n2 = 0.0f;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) n2 += pg.y_proto[s][o] * pg.y_proto[s][o];
                if (n2 > 1e-10f) {
                    const float inv = 1.0f / std::sqrt(n2);
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) pg.y_proto[s][o] *= inv;
                }
            }

            pg.fatigue[s] = sc_clampf(pg.fatigue[s] + rec.d_fatigue, 0.0f, 1.0f);
            pg.meta_tag[s] = sc_clampf(pg.meta_tag[s] + rec.d_meta_tag, 0.0f, 4.0f);
            pg.err_ema[s] = 0.85f * pg.err_ema[s] + 0.15f * rec.err_norm;
            pg.maturity[s] = sc_clampf(pg.maturity[s] + 0.02f, 0.0f, 1.0f);
            dirty_.mark_node_h2d(nh.page_idx);
        }
        state_->delta_records.clear();
    } else {
        dirty_.mark_all_d2h();
        sync_device_to_host();
    }
}

std::vector<MorphoProposal> CudaContinuumBackend::drain_proposals() {
    std::vector<MorphoProposal> out;
    CudaBackendStatus st = readback_proposals(out);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::drain_proposals failed: ") + cuda_status_str(st));
    }
    return out;
}

CudaBackendStatus CudaContinuumBackend::dispatch_batch_status(const WorkBatchHeader& batch, double native_time) {
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }
    if (batch.op_type >= OP_COUNT || !placement_.validate_no_silent_fallback()) {
        last_status_ = CudaBackendStatus::PLACEMENT_VIOLATION;
        return last_status_;
    }
    const OpPlacement pl = placement_.op_placements[batch.op_type].placement;
    if (pl == OpPlacement::HOST_ONLY_EXPLICIT) {
        last_status_ = CudaBackendStatus::PLACEMENT_VIOLATION;
        return last_status_;
    }

    dev_.current_native_time = native_time;
    switch (batch.op_type) {
        case OP_GEOM_PREDICT_RESOLVE:
            cuda_launch_geom_predict_resolve(dev_, batch, compute_stream_);
            break;
        case OP_HIST_ATTN_DEREF:
            cuda_launch_hist_attn_deref(dev_, batch, compute_stream_);
            break;
        case OP_FRONTIER_PROPAGATE:
        case OP_WEAK_FORK_EVAL:
            cuda_launch_frontier_propagate_and_fork(dev_, batch, compute_stream_);
            break;
        case OP_RETRO_CAUSAL_TRAVERSE:
            cuda_launch_retro_causal_traverse(dev_, batch, compute_stream_);
            break;
        case OP_PLASTICITY_GEOM_UPD:
            cuda_launch_plasticity_geom_and_propose(dev_, batch, compute_stream_);
            break;
        case OP_SEGMENT_MSG_DELIVER:
            cuda_launch_segment_msg_deliver(dev_, batch, compute_stream_);
            break;
        default:
            last_status_ = CudaBackendStatus::PLACEMENT_VIOLATION;
            return last_status_;
    }

    last_status_ = check_cuda(cudaGetLastError());
    return last_status_;
}

CudaBackendStatus CudaContinuumBackend::step_resident_chain(
    uint32_t max_native_steps,
    double step_dt,
    double& in_out_native_time)
{
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }

    for (uint32_t step = 0u; step < max_native_steps; ++step) {
        uint32_t batch_cnt = 0u;
        CudaBackendStatus st = compact_and_schedule_device(
            dev_.current_frontier_in_count, in_out_native_time, batch_cnt);
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

        if (batch_cnt == 0u) break;

        for (uint32_t bi = 0u; bi < batch_cnt; ++bi) {
            const WorkBatchHeader& hdr = pinned_.batch_headers[bi];
            if (placement_.op_placements[hdr.op_type].placement != OpPlacement::HOST_ONLY_EXPLICIT) {
                CudaBackendStatus dst = dispatch_batch_status(hdr, in_out_native_time);
                if (dst != CudaBackendStatus::OK) {
                    return dst;
                }
            }
        }

        // Swap frontier_in <-> frontier_out purely in VRAM device pointers (zero PCIe state transfer)
        st = check_cuda(cudaMemcpyAsync(&pinned_.counters[1], dev_.d_next_frontier_count,
                                        sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        st = check_cuda(cudaStreamSynchronize(compute_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

        std::swap(dev_.frontier_in, dev_.frontier_out);
        dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
        frontier_out_pending_ = false;
        in_out_native_time += step_dt;
        dev_.current_native_time = in_out_native_time;
    }

    last_status_ = CudaBackendStatus::OK;
    return last_status_;
}

void CudaContinuumBackend::synchronize() {
    if (compute_stream_) cudaStreamSynchronize(compute_stream_);
    if (h2d_stream_) cudaStreamSynchronize(h2d_stream_);
    if (d2h_stream_) cudaStreamSynchronize(d2h_stream_);
}

CudaBackendStatus CudaContinuumBackend::readback_proposals(std::vector<MorphoProposal>& out_proposals) {
    out_proposals.clear();
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }

    CudaBackendStatus st = check_cuda(cudaEventRecord(ev_compute_done_, compute_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(d2h_stream_, ev_compute_done_, 0u));
    if (st == CudaBackendStatus::OK) {
        st = check_cuda(cudaMemcpyAsync(&pinned_.counters[0], dev_.d_proposal_count,
                                        sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_));
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

    const uint32_t cnt = std::min(pinned_.counters[0], dev_.proposal_cap);
    if (cnt > 0u) {
        st = check_cuda(cudaMemcpyAsync(pinned_.proposals, dev_.proposals,
                                        cnt * sizeof(MorphoProposal), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        out_proposals.assign(pinned_.proposals, pinned_.proposals + cnt);
        if (pinned_.stats != nullptr) {
            pinned_.stats->device_to_host_bytes += static_cast<uint64_t>(cnt) * sizeof(MorphoProposal);
        }
    }
    st = check_cuda(cudaMemsetAsync(dev_.d_proposal_count, 0, sizeof(uint32_t), compute_stream_));
    last_status_ = st;
    return st;
}

CudaBackendStatus CudaContinuumBackend::readback_deltas(std::vector<NodeDeltaRecord>& out_deltas) {
    out_deltas.clear();
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }

    CudaBackendStatus st = check_cuda(cudaEventRecord(ev_compute_done_, compute_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(d2h_stream_, ev_compute_done_, 0u));
    if (st == CudaBackendStatus::OK) {
        st = check_cuda(cudaMemcpyAsync(&pinned_.counters[2], dev_.d_delta_count,
                                        sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_));
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

    const uint32_t cnt = std::min(pinned_.counters[2], dev_.delta_cap);
    if (cnt > 0u) {
        st = check_cuda(cudaMemcpyAsync(pinned_.deltas, dev_.delta_records,
                                        cnt * sizeof(NodeDeltaRecord), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        out_deltas.assign(pinned_.deltas, pinned_.deltas + cnt);
        if (pinned_.stats != nullptr) {
            pinned_.stats->device_to_host_bytes += static_cast<uint64_t>(cnt) * sizeof(NodeDeltaRecord);
        }
    }
    st = check_cuda(cudaMemsetAsync(dev_.d_delta_count, 0, sizeof(uint32_t), compute_stream_));
    last_status_ = st;
    return st;
}

CudaBackendStatus CudaContinuumBackend::readback_stats(AccountingStats& out_stats) {
    out_stats = AccountingStats{};
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }
    CudaBackendStatus st = check_cuda(cudaMemcpyAsync(
        pinned_.stats, dev_.d_stats, sizeof(AccountingStats), cudaMemcpyDeviceToHost, d2h_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st == CudaBackendStatus::OK && pinned_.stats != nullptr) {
        out_stats = *pinned_.stats;
    }
    last_status_ = st;
    return st;
}

void CudaContinuumBackend::update_config(const ContinuumConfigV2& cfg) {
    dev_.cfg = cfg;
}

} // namespace so19::continuum::v2

#endif // SC_ENABLE_CUDA
