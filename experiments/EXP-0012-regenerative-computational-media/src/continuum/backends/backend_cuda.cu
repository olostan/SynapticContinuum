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
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace so19::continuum::v2 {

namespace {

static constexpr uint32_t K_WARP_SIZE = 32u;
static constexpr uint32_t K_DIM_BUCKETS = 8u;
static constexpr uint32_t K_STAGE_BUCKETS = 6u; // stage_phase 0..5
static constexpr uint32_t K_TOTAL_BUCKETS = K_STAGE_BUCKETS * OP_COUNT * K_DIM_BUCKETS; // 432
static constexpr uint32_t K_MAX_SPATIAL_CANDS = 6u;
static constexpr uint32_t K_RETRO_QUEUE_CAP = 32u;
static constexpr uint16_t K_WFLAG_CONSEQUENCE_EVENT = static_cast<uint16_t>(WFLAG_PENDING_PRED_BOUND | (1u << 4));
static constexpr uint64_t K_IDMAP_LOCK_SENTINEL = UINT64_MAX - 1ULL;

__device__ __forceinline__ uint64_t dev_load_acquire_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned long long val;
    asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(val) : "l"(ptr));
    return static_cast<uint64_t>(val);
#else
    return static_cast<uint64_t>(atomicAdd(
        const_cast<unsigned long long*>(reinterpret_cast<const unsigned long long*>(ptr)), 0ULL));
#endif
}

__device__ __forceinline__ uint32_t dev_load_acquire_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned int val;
    asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return static_cast<uint32_t>(val);
#else
    return atomicAdd(const_cast<unsigned int*>(ptr), 0u);
#endif
}

static_assert(offsetof(PendingPrediction, learning_pending) == 5u,
              "PendingPrediction::learning_pending byte offset must match atomic word-claim offset");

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
    if (id == 0ULL || id >= K_IDMAP_LOCK_SENTINEL || table == nullptr || mask == 0u) return false;
    uint32_t idx = dev_hash64(id) & mask;
    const uint32_t max_probes = (mask + 1u < 128u) ? (mask + 1u) : 128u;
    for (uint32_t probe = 0u; probe < max_probes; ++probe) {
        const uint64_t lid = dev_load_acquire_u64(&table[idx].logical_id);
        if (lid == 0ULL) return false;
        if (lid == K_IDMAP_LOCK_SENTINEL || lid == UINT64_MAX) {
            idx = (idx + 1u) & mask;
            continue;
        }
        if (lid == id) {
            const IdMapEntry e = table[idx];
            if (e.page_idx == INVALID_U32 || e.slot_idx == INVALID_U32) return false;
            out.logical_id = lid;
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

// Dynamic device-side page count helpers (reflect device-allocated pages immediately!)
__device__ __forceinline__ uint32_t dev_node_page_count(const CudaDeviceArenaView& view) {
    return (view.d_node_page_count != nullptr)
               ? min(dev_load_acquire_u32(view.d_node_page_count), view.node_page_cap)
               : view.node_page_count;
}
__device__ __forceinline__ uint32_t dev_act_page_count(const CudaDeviceArenaView& view) {
    return (view.d_act_page_count != nullptr)
               ? min(dev_load_acquire_u32(view.d_act_page_count), view.act_page_cap)
               : view.act_page_count;
}
__device__ __forceinline__ uint32_t dev_traj_page_count(const CudaDeviceArenaView& view) {
    return (view.d_traj_page_count != nullptr)
               ? min(dev_load_acquire_u32(view.d_traj_page_count), view.traj_page_cap)
               : view.traj_page_count;
}
__device__ __forceinline__ uint32_t dev_edge_page_count(const CudaDeviceArenaView& view) {
    return (view.d_edge_page_count != nullptr)
               ? min(*view.d_edge_page_count, view.edge_page_cap)
               : view.edge_page_count;
}
__device__ __forceinline__ uint32_t dev_dim_group_page_count(const CudaDeviceArenaView& view) {
    return (view.d_dim_group_page_count != nullptr)
               ? min(*view.d_dim_group_page_count, view.dim_group_page_cap)
               : view.dim_group_page_count;
}
__device__ __forceinline__ uint32_t dev_cold_page_count(const CudaDeviceArenaView& view) {
    return (view.d_cold_page_count != nullptr)
               ? min(*view.d_cold_page_count, view.cold_page_cap)
               : view.cold_page_count;
}

// Resolves MERGED_TOMBSTONE -> remap_target_id chains (up to 4 hops) and verifies generation.
__device__ __forceinline__ bool dev_resolve_node_handle(
    const CudaDeviceArenaView& view,
    uint64_t node_id,
    Handle64& out)
{
    const uint32_t cur_node_pages = dev_node_page_count(view);
    uint64_t cur_id = node_id;
    for (uint32_t hop = 0; hop < 4u; ++hop) {
        Handle64 h{};
        if (!dev_id_lookup(view.node_id_map, view.node_id_mask, cur_id, h)) return false;
        if (h.page_idx >= cur_node_pages || h.slot_idx >= NODE_PAGE_CAP) return false;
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

// Disjoint device odd logical ID allocator (1, 3, 5, ... — zero collision with host even IDs).
__device__ __forceinline__ uint64_t dev_alloc_odd_logical_id(const CudaDeviceArenaView& view) {
    if (view.d_next_device_logical_id == nullptr) return 0ULL;
    const unsigned long long id = atomicAdd(
        reinterpret_cast<unsigned long long*>(view.d_next_device_logical_id), 2ULL);
    return static_cast<uint64_t>(id);
}

// Lock-free atomic min for fp64 timestamp scalars.
__device__ __forceinline__ void dev_atomic_min_f64(double* addr, double val) {
    if (addr == nullptr || !isfinite(val)) return;
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long assumed = *addr_ull;
    for (;;) {
        const double cur = __longlong_as_double(static_cast<long long>(assumed));
        if (cur <= val) return;
        const unsigned long long next_ull = static_cast<unsigned long long>(__double_as_longlong(val));
        const unsigned long long old_ull = atomicCAS(addr_ull, assumed, next_ull);
        if (old_ull == assumed) return;
        assumed = old_ull;
    }
}

// Lock-free concurrent open-addressing insert for GPU-spawned activations/trajectories.
// Claims empty/tombstone slot via K_IDMAP_LOCK_SENTINEL, populates payload, fences,
// then atomically publishes logical_id (zero torn reads under det=0).
__device__ __forceinline__ bool dev_id_insert_concurrent(
    IdMapEntry* __restrict__ table,
    uint32_t mask,
    const Handle64& h)
{
    if (h.logical_id == 0ULL || h.logical_id >= K_IDMAP_LOCK_SENTINEL ||
        table == nullptr || mask == 0u) return false;
    uint32_t idx = dev_hash64(h.logical_id) & mask;
    const uint32_t max_probes = (mask + 1u < 128u) ? (mask + 1u) : 128u;
    for (uint32_t probe = 0u; probe < max_probes; ++probe) {
        unsigned long long* slot_id_ptr =
            reinterpret_cast<unsigned long long*>(&table[idx].logical_id);
        const uint64_t cur = dev_load_acquire_u64(&table[idx].logical_id);
        if (cur == 0ULL || cur == UINT64_MAX || cur == h.logical_id) {
            const unsigned long long prev = atomicCAS(
                slot_id_ptr,
                static_cast<unsigned long long>(cur),
                static_cast<unsigned long long>(K_IDMAP_LOCK_SENTINEL));
            if (prev == static_cast<unsigned long long>(cur)) {
                table[idx].page_idx = h.page_idx;
                table[idx].slot_idx = h.slot_idx;
                table[idx].generation = h.generation;
                table[idx].flags = h.flags;
                __threadfence();
                atomicExch(slot_id_ptr, static_cast<unsigned long long>(h.logical_id));
                return true;
            }
            // Slot raced with another writer; advance probe to guarantee forward progress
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
    if (id == 0ULL || id >= K_IDMAP_LOCK_SENTINEL || table == nullptr || mask == 0u) return;
    uint32_t idx = dev_hash64(id) & mask;
    const uint32_t max_probes = (mask + 1u < 128u) ? (mask + 1u) : 128u;
    for (uint32_t probe = 0u; probe < max_probes; ++probe) {
        const uint64_t cur = dev_load_acquire_u64(&table[idx].logical_id);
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

__device__ __forceinline__ void dev_atomic_max_u8(
    uint8_t* base_arr,
    uint32_t slot,
    uint8_t min_val)
{
    unsigned int* word_ptr = reinterpret_cast<unsigned int*>(base_arr + (slot & ~3u));
    const unsigned int shift = (slot & 3u) * 8u;
    const unsigned int byte_mask = 0xFFu << shift;
    unsigned int assumed = *word_ptr;
    for (;;) {
        const unsigned int old_w = assumed;
        const uint8_t cur = static_cast<uint8_t>((old_w >> shift) & 0xFFu);
        if (cur >= min_val) return;
        const unsigned int next_w = (old_w & ~byte_mask) | (static_cast<unsigned int>(min_val) << shift);
        assumed = atomicCAS(word_ptr, old_w, next_w);
        if (assumed == old_w) return;
    }
}

// Race-free device ActivationPage slot allocator (returns slot exclusively claimed via sentinel UINT64_MAX).
// Caller must populate fields, set ap.logical_id[slot] = act_id, __threadfence(), and insert into act_id_map.
__device__ __forceinline__ bool dev_alloc_act_slot(
    const CudaDeviceArenaView& view,
    uint8_t is_imagined,
    uint32_t& out_page,
    uint32_t& out_slot)
{
    if (view.act_pages == nullptr || view.d_act_alloc_cursor == nullptr || view.act_page_cap == 0u) {
        return false;
    }
    const uint32_t cur_pages = dev_act_page_count(view);
    // Scan deterministically from slot 0 (zero hidden non-serialized cursor state across checkpoints)
    const uint32_t start = 0u;

    for (uint32_t p = 0u; p < cur_pages; ++p) {
        ActivationPage& ap = view.act_pages[p];
        if (ap.is_imagined_page != is_imagined) continue;
        if (ap.used_count >= ACT_PAGE_CAP) continue;
        for (uint32_t probe = 0u; probe < ACT_PAGE_CAP; ++probe) {
            const uint32_t s = (start + probe) % ACT_PAGE_CAP;
            if (ap.logical_id[s] == 0ULL) {
                unsigned long long prev = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&ap.logical_id[s]),
                    0ULL,
                    static_cast<unsigned long long>(UINT64_MAX));
                if (prev == 0ULL) {
                    ap.generation[s] = (ap.generation[s] == 0u) ? 1u : (ap.generation[s] + 1u);
                    ap.stage_completed_mask[s] = STAGE_NONE;
                    ap.parent_act_id[s] = 0ULL;
                    ap.alt_parent_act_id[s] = 0ULL;
                    ap.causal_succ_count[s] = 0u;
                    for (uint32_t k = 0u; k < CAUSAL_SUCC_CAP; ++k) ap.causal_succ_ids[s][k] = 0ULL;
                    ap.flags[s] = 0u;
                    ap.consequence_mag[s] = 0.0f;
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) ap.y_outcome[s][o] = 0.0f;
                    atomicAdd(&ap.used_count, 1u);
                    out_page = p;
                    out_slot = s;
                    return true;
                }
            }
        }
    }

    // Grow active ActivationPage count within pre-allocated VRAM budget under atomic page-init lock
    // so page metadata & slot 0 sentinel are fenced BEFORE d_act_page_count is published.
    if (view.d_act_page_count != nullptr && view.d_page_alloc_lock != nullptr) {
        while (atomicCAS(view.d_page_alloc_lock, 0u, 1u) != 0u) {}
        __threadfence();
        const uint32_t cur_p = dev_load_acquire_u32(view.d_act_page_count);
        bool allocated = false;
        if (cur_p < view.act_page_cap) {
            ActivationPage& nap = view.act_pages[cur_p];
            nap.page_idx = cur_p;
            nap.is_imagined_page = is_imagined;
            nap.used_count = 1u;
            nap.generation[0] = 1u;
            nap.stage_completed_mask[0] = STAGE_NONE;
            nap.logical_id[0] = UINT64_MAX;
            nap.parent_act_id[0] = 0ULL;
            nap.alt_parent_act_id[0] = 0ULL;
            nap.causal_succ_count[0] = 0u;
            for (uint32_t k = 0u; k < CAUSAL_SUCC_CAP; ++k) nap.causal_succ_ids[0][k] = 0ULL;
            nap.flags[0] = 0u;
            nap.consequence_mag[0] = 0.0f;
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) nap.y_outcome[0][o] = 0.0f;
            __threadfence();
            atomicExch(view.d_act_page_count, cur_p + 1u);
            __threadfence();
            out_page = cur_p;
            out_slot = 0u;
            allocated = true;
        }
        atomicExch(view.d_page_alloc_lock, 0u);
        if (allocated) return true;
    }
    return false;
}

// Race-free device causal_succ_ids append on parent ActivationPage.
__device__ __forceinline__ void dev_append_causal_succ(
    const CudaDeviceArenaView& view,
    uint64_t parent_act_id,
    uint64_t child_act_id)
{
    if (parent_act_id == 0ULL || child_act_id == 0ULL || parent_act_id == child_act_id) return;
    Handle64 ph{};
    if (!dev_id_lookup(view.act_id_map, view.act_id_mask, parent_act_id, ph)) return;
    const uint32_t cur_pages = dev_act_page_count(view);
    if (ph.page_idx >= cur_pages || ph.slot_idx >= ACT_PAGE_CAP) return;
    ActivationPage& pap = view.act_pages[ph.page_idx];
    if (pap.generation[ph.slot_idx] != ph.generation) return;

    for (uint32_t i = 0u; i < CAUSAL_SUCC_CAP; ++i) {
        const uint64_t cur = pap.causal_succ_ids[ph.slot_idx][i];
        if (cur == child_act_id) return;
        if (cur == 0ULL) {
            unsigned long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&pap.causal_succ_ids[ph.slot_idx][i]),
                0ULL,
                static_cast<unsigned long long>(child_act_id));
            if (prev == static_cast<unsigned long long>(child_act_id)) return;
            if (prev == 0ULL) {
                dev_atomic_max_u8(pap.causal_succ_count, ph.slot_idx, static_cast<uint8_t>(i + 1u));
                return;
            }
        }
    }
}

// Wrap-around scan for EMPTY or EXPIRED TrajectoryPage slots with generation bump (grows within traj_page_cap).
__device__ __forceinline__ bool dev_alloc_traj_slot(
    const CudaDeviceArenaView& view,
    uint32_t& out_page,
    uint32_t& out_slot)
{
    const uint32_t cur_pages = dev_traj_page_count(view);
    if (view.d_traj_alloc_cursor == nullptr || cur_pages == 0u) return false;
    const uint32_t max_traj_slots = cur_pages * TRAJ_PAGE_CAP;

    // Scan deterministically from slot 0 (zero hidden non-serialized cursor state across checkpoints)
    const uint32_t start = 0u;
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

    // Grow active TrajectoryPage count within pre-allocated VRAM budget under atomic page-init lock
    // so page metadata & slot 0 status are fenced BEFORE d_traj_page_count is published.
    if (view.d_traj_page_count != nullptr && view.d_page_alloc_lock != nullptr) {
        while (atomicCAS(view.d_page_alloc_lock, 0u, 1u) != 0u) {}
        __threadfence();
        const uint32_t cur_p = dev_load_acquire_u32(view.d_traj_page_count);
        bool allocated = false;
        if (cur_p < view.traj_page_cap) {
            TrajectoryPage& ntp = view.traj_pages[cur_p];
            ntp.page_idx = cur_p;
            ntp.active_count = 0u;
            ntp.generation[0] = 1u;
            dev_atomic_set_u8(ntp.status, 0u, static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE));
            ntp.fork_children_count[0] = 0u;
            ntp.revision_count[0] = 0u;
            ntp.converged_into_traj_id[0] = 0ULL;
            ntp.eligibility[0] = 0.0f;
            __threadfence();
            atomicExch(view.d_traj_page_count, cur_p + 1u);
            __threadfence();
            out_page = cur_p;
            out_slot = 0u;
            allocated = true;
        }
        atomicExch(view.d_page_alloc_lock, 0u);
        if (allocated) return true;
    }
    return false;
}

__device__ __forceinline__ const DimGroupPage* dev_find_dim_group_page(
    const CudaDeviceArenaView& view,
    uint32_t node_page_idx,
    uint32_t group_id)
{
    const uint32_t dg_cnt = dev_dim_group_page_count(view);
    for (uint32_t dg = 0u; dg < dg_cnt; ++dg) {
        if (view.dim_group_pages[dg].node_page_idx == node_page_idx &&
            view.dim_group_pages[dg].group_id == group_id) {
            return &view.dim_group_pages[dg];
        }
    }
    return nullptr;
}

__device__ __forceinline__ DimGroupPage* dev_find_dim_group_page_mut(
    const CudaDeviceArenaView& view,
    uint32_t node_page_idx,
    uint32_t group_id)
{
    const uint32_t dg_cnt = dev_dim_group_page_count(view);
    for (uint32_t dg = 0u; dg < dg_cnt; ++dg) {
        if (view.dim_group_pages[dg].node_page_idx == node_page_idx &&
            view.dim_group_pages[dg].group_id == group_id) {
            return &view.dim_group_pages[dg];
        }
    }
    return nullptr;
}

__device__ __forceinline__ void dev_node_local_predict(
    const NodePage& np,
    uint32_t s,
    const float* x_obs,
    float* y_out)
{
    const uint32_t ldim = (np.local_dim[s] < D_LOCAL_TILE) ? np.local_dim[s] : D_LOCAL_TILE;
    float proj[D_LOCAL_TILE]{};
    for (uint32_t k = 0u; k < ldim; ++k) {
        float p = 0.0f;
        for (uint32_t d = 0u; d < D_OBS_V2; ++d) {
            p += np.subspace[s][k][d] * (x_obs[d] - np.w_x[s][d]);
        }
        proj[k] = p;
    }
    const float aw = sc_clampf(np.alt_weight[s], 0.0f, 0.45f);
    float n2 = 0.0f;
    for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
        float corr = 0.0f;
        for (uint32_t k = 0u; k < ldim; ++k) {
            corr += np.W_local[s][o][k] * proj[k];
        }
        const float base = np.y_proto[s][o] + 0.35f * corr;
        const float v = (1.0f - aw) * base + aw * np.y_alt[s][o];
        y_out[o] = v;
        n2 += v * v;
    }
    if (n2 > 1e-10f) {
        const float inv = 1.0f / sqrtf(n2);
        for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_out[o] *= inv;
    }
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

    const uint32_t cur_node_pages = dev_node_page_count(view);
    auto push_unique = [&](uint32_t pid) {
        if (pid >= cur_node_pages || cnt >= CAP) return;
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
            if (view.d_min_next_ready_time != nullptr && item.op_type != OP_NONE) {
                dev_atomic_min_f64(view.d_min_next_ready_time, item.ready_time);
            }
            if (view.d_stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_enqueued), 1ULL);
            }
        } else if (view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_overflow_dropped), 1ULL);
        }
    }
}

// O(1) outgoing edge registration (called from single-writer local morpho commit)
__device__ __forceinline__ void dev_register_node_out_edge(
    const CudaDeviceArenaView& view,
    uint32_t node_page_idx,
    uint32_t node_slot_idx,
    uint64_t edge_id)
{
    const uint32_t cur_node_pages = dev_node_page_count(view);
    if (edge_id == 0ULL || node_page_idx >= cur_node_pages || node_slot_idx >= NODE_PAGE_CAP) return;
    NodePage& np = view.node_pages[node_page_idx];
    const uint32_t cnt = (np.out_edge_count[node_slot_idx] < NODE_OUT_EDGE_CAP)
                             ? np.out_edge_count[node_slot_idx]
                             : NODE_OUT_EDGE_CAP;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (np.out_edge_ids[node_slot_idx][i] == edge_id) return;
    }
    const uint32_t head = np.out_edge_head[node_slot_idx] % NODE_OUT_EDGE_CAP;
    np.out_edge_ids[node_slot_idx][head] = edge_id;
    np.out_edge_head[node_slot_idx] = (head + 1u) % NODE_OUT_EDGE_CAP;
    np.out_edge_count[node_slot_idx]++;
}

// Device-side O(1)-cached directed edge lookup (src -> dst)
__device__ __forceinline__ bool dev_find_directed_edge(
    const CudaDeviceArenaView& view,
    uint64_t src_node_id,
    uint64_t dst_node_id,
    uint32_t& out_ep,
    uint32_t& out_es)
{
    out_ep = INVALID_U32;
    out_es = INVALID_U32;
    if (src_node_id == 0ULL || dst_node_id == 0ULL || view.edge_pages == nullptr) return false;
    const uint32_t cur_edge_pages = dev_edge_page_count(view);

    Handle64 nh{};
    if (dev_resolve_node_handle(view, src_node_id, nh)) {
        const NodePage& np = view.node_pages[nh.page_idx];
        const uint32_t total_out = np.out_edge_count[nh.slot_idx];
        const uint32_t cached = (total_out < NODE_OUT_EDGE_CAP) ? total_out : NODE_OUT_EDGE_CAP;
        for (uint32_t i = 0u; i < cached; ++i) {
            const uint64_t eid = np.out_edge_ids[nh.slot_idx][i];
            if (eid == 0ULL) continue;
            Handle64 eh{};
            if (!dev_id_lookup(view.edge_id_map, view.edge_id_mask, eid, eh)) continue;
            if (eh.page_idx >= cur_edge_pages || eh.slot_idx >= EDGE_PAGE_CAP) continue;
            const EdgePage& ep = view.edge_pages[eh.page_idx];
            if (ep.generation[eh.slot_idx] == eh.generation &&
                ep.active[eh.slot_idx] != 0u &&
                ep.src_node_id[eh.slot_idx] == src_node_id &&
                ep.dst_node_id[eh.slot_idx] == dst_node_id) {
                out_ep = eh.page_idx;
                out_es = eh.slot_idx;
                return true;
            }
        }
        if (total_out <= NODE_OUT_EDGE_CAP) return false;
    }

    for (uint32_t ep_idx = 0u; ep_idx < cur_edge_pages; ++ep_idx) {
        const EdgePage& ep = view.edge_pages[ep_idx];
        for (uint32_t es = 0u; es < EDGE_PAGE_CAP; ++es) {
            if (ep.active[es] != 0u &&
                ep.src_node_id[es] == src_node_id &&
                ep.dst_node_id[es] == dst_node_id) {
                out_ep = ep_idx;
                out_es = es;
                return true;
            }
        }
    }
    return false;
}

// Device-side learned-geometry segment LSH plane init, Oja drift & bucket maintenance
__device__ __forceinline__ void dev_init_segment_lsh_planes(PhysicalSegmentV2& seg) {
    for (uint32_t b = 0u; b < SEG_LSH_BITS; ++b) {
        float n2 = 0.0f;
        for (uint32_t d = 0u; d < DIM_TILE; ++d) n2 += seg.lsh_planes[b][d] * seg.lsh_planes[b][d];
        if (n2 <= 1e-10f) {
            for (uint32_t d = 0u; d < DIM_TILE; ++d) seg.lsh_planes[b][d] = 0.0f;
            const uint32_t base = (b * 4u) & 15u;
            seg.lsh_planes[b][(base + 0u) & 15u] =  0.5f;
            seg.lsh_planes[b][(base + 1u) & 15u] =  0.5f;
            seg.lsh_planes[b][(base + 2u) & 15u] = -0.5f;
            seg.lsh_planes[b][(base + 3u) & 15u] = -0.5f;
        }
    }
}

__device__ __forceinline__ void dev_lsh_oja_update_planes(
    PhysicalSegmentV2& seg,
    const float* z,
    float lr = 0.01f)
{
    dev_init_segment_lsh_planes(seg);
    float dz[DIM_TILE];
    for (uint32_t d = 0u; d < DIM_TILE; ++d) dz[d] = z[d] - seg.centroid_geom[d];
    for (uint32_t b = 0u; b < SEG_LSH_BITS; ++b) {
        float y = 0.0f;
        for (uint32_t d = 0u; d < DIM_TILE; ++d) y += seg.lsh_planes[b][d] * dz[d];
        for (uint32_t d = 0u; d < DIM_TILE; ++d) {
            seg.lsh_planes[b][d] += lr * y * (dz[d] - y * seg.lsh_planes[b][d]);
        }
        for (uint32_t prev = 0u; prev < b; ++prev) {
            float proj = 0.0f;
            for (uint32_t d = 0u; d < DIM_TILE; ++d) proj += seg.lsh_planes[b][d] * seg.lsh_planes[prev][d];
            for (uint32_t d = 0u; d < DIM_TILE; ++d) seg.lsh_planes[b][d] -= proj * seg.lsh_planes[prev][d];
        }
        float n2 = 0.0f;
        for (uint32_t d = 0u; d < DIM_TILE; ++d) n2 += seg.lsh_planes[b][d] * seg.lsh_planes[b][d];
        if (n2 > 1e-10f) {
            const float inv = 1.0f / sqrtf(n2);
            for (uint32_t d = 0u; d < DIM_TILE; ++d) seg.lsh_planes[b][d] *= inv;
        }
    }
}

__device__ __forceinline__ void dev_lsh_remove_node(
    const CudaDeviceArenaView& view,
    uint32_t seg_id,
    uint32_t pidx,
    uint32_t sidx)
{
    const uint32_t cur_node_pages = dev_node_page_count(view);
    if (seg_id >= view.segment_count || seg_id >= MAX_SEGMENTS_V2 ||
        pidx >= cur_node_pages || sidx >= NODE_PAGE_CAP) return;
    NodePage& np = view.node_pages[pidx];
    const uint8_t old_b = np.lsh_bucket[sidx];
    if (old_b < SEG_LSH_BUCKETS) {
        PhysicalSegmentV2& seg = view.segments[seg_id];
        const uint32_t packed = sc_pack_node_ref(pidx, sidx);
        const uint8_t lim = (seg.lsh_bucket_count[old_b] < SEG_BUCKET_CAP)
                                ? seg.lsh_bucket_count[old_b]
                                : static_cast<uint8_t>(SEG_BUCKET_CAP);
        for (uint8_t i = 0u; i < lim; ++i) {
            if (seg.lsh_buckets[old_b][i] == packed) {
                seg.lsh_buckets[old_b][i] = seg.lsh_buckets[old_b][lim - 1u];
                seg.lsh_buckets[old_b][lim - 1u] = INVALID_U32;
                seg.lsh_bucket_count[old_b] = static_cast<uint8_t>(lim - 1u);
                break;
            }
        }
    }
    np.lsh_bucket[sidx] = 0xFFu;
}

__device__ __forceinline__ void dev_lsh_insert_node(
    const CudaDeviceArenaView& view,
    uint32_t seg_id,
    uint32_t pidx,
    uint32_t sidx)
{
    const uint32_t cur_node_pages = dev_node_page_count(view);
    if (seg_id >= view.segment_count || seg_id >= MAX_SEGMENTS_V2 ||
        pidx >= cur_node_pages || sidx >= NODE_PAGE_CAP) return;
    NodePage& np = view.node_pages[pidx];
    const uint8_t nst = np.status[sidx];
    if (nst == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
        nst == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
        nst == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
        dev_lsh_remove_node(view, seg_id, pidx, sidx);
        return;
    }
    PhysicalSegmentV2& seg = view.segments[seg_id];
    dev_init_segment_lsh_planes(seg);
    const uint32_t b = sc_canon_seg_lsh_bucket(seg, np.embed[sidx], nullptr);
    const uint32_t packed = sc_pack_node_ref(pidx, sidx);
    if (np.lsh_bucket[sidx] == static_cast<uint8_t>(b)) {
        const uint8_t lim = (seg.lsh_bucket_count[b] < SEG_BUCKET_CAP)
                                ? seg.lsh_bucket_count[b]
                                : static_cast<uint8_t>(SEG_BUCKET_CAP);
        for (uint8_t i = 0u; i < lim; ++i) {
            if (seg.lsh_buckets[b][i] == packed) return;
        }
    } else if (np.lsh_bucket[sidx] < SEG_LSH_BUCKETS) {
        dev_lsh_remove_node(view, seg_id, pidx, sidx);
    }
    uint8_t& cnt = seg.lsh_bucket_count[b];
    if (cnt < SEG_BUCKET_CAP) {
        seg.lsh_buckets[b][cnt++] = packed;
    } else {
        seg.lsh_overflow_mask |= (1u << b);
    }
    np.lsh_bucket[sidx] = static_cast<uint8_t>(b);
}

// Single-writer device NodePage slot allocator within pre-allocated VRAM pool (for local morpho)
__device__ __forceinline__ bool dev_alloc_node_slot(
    const CudaDeviceArenaView& view,
    uint32_t seg_id,
    uint32_t& out_page,
    uint32_t& out_slot)
{
    if (view.node_pages == nullptr || seg_id >= view.segment_count || seg_id >= MAX_SEGMENTS_V2) return false;
    const uint32_t cur_node_pages = dev_node_page_count(view);
    PhysicalSegmentV2& seg = view.segments[seg_id];

    // 1. Scan segment's local_node_pages[0..local_page_count)
    for (uint32_t lp = 0u; lp < seg.local_page_count && lp < 8u; ++lp) {
        const uint32_t pidx = seg.local_node_pages[lp];
        if (pidx >= cur_node_pages) continue;
        NodePage& np = view.node_pages[pidx];
        for (uint32_t s = 0u; s < NODE_PAGE_CAP; ++s) {
            if (np.status[s] == static_cast<uint8_t>(NodeStatusV2::UNUSED)) {
                out_page = pidx;
                out_slot = s;
                return true;
            }
        }
    }
    // 2. Scan CSR extra node pages for this segment
    if (view.d_seg_extra_offsets != nullptr && view.d_seg_extra_pages != nullptr) {
        const uint32_t beg = view.d_seg_extra_offsets[seg_id];
        const uint32_t end = view.d_seg_extra_offsets[seg_id + 1u];
        for (uint32_t ei = beg; ei < end && ei < view.seg_extra_total_count; ++ei) {
            const uint32_t pidx = view.d_seg_extra_pages[ei];
            if (pidx >= cur_node_pages) continue;
            NodePage& np = view.node_pages[pidx];
            for (uint32_t s = 0u; s < NODE_PAGE_CAP; ++s) {
                if (np.status[s] == static_cast<uint8_t>(NodeStatusV2::UNUSED)) {
                    out_page = pidx;
                    out_slot = s;
                    return true;
                }
            }
        }
    }
    // 3. Allocate a new NodePage inside pre-allocated pool if seg.local_page_count < 8
    if (view.d_node_page_count != nullptr && seg.local_page_count < 8u &&
        *view.d_node_page_count < view.node_page_cap) {
        const uint32_t new_p = (*view.d_node_page_count)++;
        NodePage& np = view.node_pages[new_p];
        np.page_idx = new_p;
        np.active_count = 0u;
        for (uint32_t s = 0u; s < NODE_PAGE_CAP; ++s) {
            np.logical_id[s] = 0ULL;
            np.generation[s] = 0u;
            np.status[s] = static_cast<uint8_t>(NodeStatusV2::UNUSED);
            np.out_edge_count[s] = 0u;
            np.out_edge_head[s] = 0u;
            np.lsh_bucket[s] = 0xFFu;
        }
        seg.local_node_pages[seg.local_page_count++] = new_p;

        // Attach primary DimGroupPage (group_id=0) if room in dim_group pool
        if (view.d_dim_group_page_count != nullptr && view.dim_group_pages != nullptr &&
            *view.d_dim_group_page_count < view.dim_group_page_cap) {
            const uint32_t dg_idx = (*view.d_dim_group_page_count)++;
            DimGroupPage& dg = view.dim_group_pages[dg_idx];
            dg.group_id = 0u;
            dg.node_page_idx = new_p;
            dg.geom_version = (view.d_geom_version != nullptr) ? *view.d_geom_version : view.current_geom_version;
            dg.active_dims = DIM_TILE;
            for (uint32_t s = 0u; s < NODE_PAGE_CAP; ++s) {
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    dg.coords[s][d] = 0.0f;
                    dg.velocity[s][d] = 0.0f;
                    dg.diag_precision[s][d] = 1.0f;
                }
            }
        }
        out_page = new_p;
        out_slot = 0u;
        return true;
    }
    return false;
}

// Single-writer device EdgePage slot allocator within pre-allocated VRAM pool
__device__ __forceinline__ bool dev_alloc_edge_slot(
    const CudaDeviceArenaView& view,
    uint32_t& out_ep,
    uint32_t& out_es)
{
    if (view.edge_pages == nullptr) return false;
    const uint32_t cur_edge_pages = dev_edge_page_count(view);
    for (uint32_t p = 0u; p < cur_edge_pages; ++p) {
        EdgePage& ep = view.edge_pages[p];
        if (ep.active_count >= EDGE_PAGE_CAP) continue;
        for (uint32_t s = 0u; s < EDGE_PAGE_CAP; ++s) {
            if (ep.active[s] == 0u) {
                out_ep = p;
                out_es = s;
                return true;
            }
        }
    }
    if (view.d_edge_page_count != nullptr && *view.d_edge_page_count < view.edge_page_cap) {
        const uint32_t new_p = (*view.d_edge_page_count)++;
        EdgePage& ep = view.edge_pages[new_p];
        ep.page_idx = new_p;
        ep.active_count = 0u;
        for (uint32_t s = 0u; s < EDGE_PAGE_CAP; ++s) {
            ep.logical_id[s] = 0ULL;
            ep.generation[s] = 0u;
            ep.active[s] = 0u;
        }
        out_ep = new_p;
        out_es = 0u;
        return true;
    }
    return false;
}

// Warp-cooperative O(1)-cached lookup of strongest active outgoing directed EdgePage entry (src -> dst).
// Uses NodePage::out_edge_ids[s][0..min(cnt, 8)] first; falls back to EdgePage scan ONLY if out_edge_count > NODE_OUT_EDGE_CAP.
__device__ __forceinline__ void warp_find_best_outgoing_edge(
    const CudaDeviceArenaView& view,
    uint64_t src_node_id,
    bool allow_speculative,
    uint32_t lane,
    uint32_t& out_ep_idx,
    uint32_t& out_es_idx,
    float& out_weight)
{
    float my_w = -1.0f;
    uint32_t my_ep = INVALID_U32;
    uint32_t my_es = INVALID_U32;

    if (src_node_id != 0ULL && view.edge_pages != nullptr) {
        const uint32_t cur_edge_pages = dev_edge_page_count(view);
        bool need_fallback_scan = true;
        Handle64 nh{};
        if (dev_resolve_node_handle(view, src_node_id, nh)) {
            const NodePage& np = view.node_pages[nh.page_idx];
            const uint32_t total_out = np.out_edge_count[nh.slot_idx];
            const uint32_t cached = (total_out < NODE_OUT_EDGE_CAP) ? total_out : NODE_OUT_EDGE_CAP;
            if (lane < cached) {
                const uint64_t eid = np.out_edge_ids[nh.slot_idx][lane];
                if (eid != 0ULL) {
                    Handle64 eh{};
                    if (dev_id_lookup(view.edge_id_map, view.edge_id_mask, eid, eh) &&
                        eh.page_idx < cur_edge_pages && eh.slot_idx < EDGE_PAGE_CAP) {
                        const EdgePage& ep = view.edge_pages[eh.page_idx];
                        if (ep.generation[eh.slot_idx] == eh.generation &&
                            ep.active[eh.slot_idx] != 0u &&
                            ep.src_node_id[eh.slot_idx] == src_node_id &&
                            ep.kind[eh.slot_idx] != static_cast<uint8_t>(EdgeKindV2::INHIBITORY_COMPETITION) &&
                            (allow_speculative ||
                             ep.kind[eh.slot_idx] != static_cast<uint8_t>(EdgeKindV2::SPECULATIVE_HYPOTHESIS))) {
                            my_w = ep.weight[eh.slot_idx];
                            my_ep = eh.page_idx;
                            my_es = eh.slot_idx;
                        }
                    }
                }
            }
            if (total_out <= NODE_OUT_EDGE_CAP) {
                need_fallback_scan = false;
            }
        }

        if (need_fallback_scan) {
            for (uint32_t ep_idx = 0u; ep_idx < cur_edge_pages; ++ep_idx) {
                const EdgePage& ep = view.edge_pages[ep_idx];
                for (uint32_t base = 0u; base < EDGE_PAGE_CAP; base += K_WARP_SIZE) {
                    const uint32_t es = base + lane;
                    if (es < EDGE_PAGE_CAP && ep.active[es] != 0u &&
                        ep.src_node_id[es] == src_node_id &&
                        ep.kind[es] != static_cast<uint8_t>(EdgeKindV2::INHIBITORY_COMPETITION) &&
                        (allow_speculative ||
                         ep.kind[es] != static_cast<uint8_t>(EdgeKindV2::SPECULATIVE_HYPOTHESIS))) {
                        const float w = ep.weight[es];
                        if (w > my_w) {
                            my_w = w;
                            my_ep = ep_idx;
                            my_es = es;
                        }
                    }
                }
            }
        }
    }

    float win_w = -1.0f;
    uint32_t win_lane = 0u;
    warp_argmax_f32(my_w, lane, win_w, win_lane);
    out_ep_idx = __shfl_sync(0xFFFFFFFFu, my_ep, win_lane);
    out_es_idx = __shfl_sync(0xFFFFFFFFu, my_es, win_lane);
    out_weight = (win_w > 0.0f) ? win_w : 0.0f;
}

__device__ __forceinline__ uint32_t dev_op_stage_order(uint16_t op_type) {
    switch (op_type) {
        case OP_SEGMENT_MSG_DELIVER:   return 0u;
        case OP_GEOM_PREDICT_RESOLVE:  return 1u;
        case OP_HIST_ATTN_DEREF:       return 2u;
        case OP_FRONTIER_PROPAGATE:    return 3u;
        case OP_WEAK_FORK_EVAL:        return 4u;
        case OP_RETRO_CAUSAL_TRAVERSE: return 5u;
        case OP_PLASTICITY_GEOM_UPD:   return 6u;
        case OP_QUIET_CONSOLIDATE:     return 7u;
        default:                       return 8u;
    }
}

__device__ __forceinline__ bool dev_work_item_better(
    const WorkItem& a, uint32_t idx_a,
    const WorkItem& b, uint32_t idx_b)
{
    if (a.stage_phase != b.stage_phase) return a.stage_phase < b.stage_phase;
    const uint32_t oa = dev_op_stage_order(a.op_type);
    const uint32_t ob = dev_op_stage_order(b.op_type);
    if (oa != ob) return oa < ob;
    if (a.is_rare_protected != b.is_rare_protected) return a.is_rare_protected > b.is_rare_protected;
    if (a.priority != b.priority) return a.priority > b.priority;
    if (a.ready_time != b.ready_time) return a.ready_time < b.ready_time;
    if (a.act_logical_id != b.act_logical_id) return a.act_logical_id < b.act_logical_id;
    return idx_a < idx_b;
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
// WorkBatchHeaders with:
//   - Protected rare-priority lane (is_rare_protected==1) anti-starvation
//   - Per-trajectory concurrency guard: at most ONE WorkItem per traj_logical_id
//     executes in the same concurrent wave (earliest stage_phase wins; siblings
//     are cleanly re-deferred into frontier_out)
//   - Zero silent drop past max_batches (omitted ready buckets re-enqueued into
//     frontier_out)
//   - Minimal scalar d_min_next_ready_time computation for query_next_ready_time
// Launch: gridDim.x = 1, blockDim.x = 32 (1 cooperative warp).
// ============================================================================
__global__ void k_cuda_work_compact_and_schedule(
    CudaDeviceArenaView view,
    uint32_t raw_item_count,
    double current_native_time,
    uint32_t max_batches)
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
    __shared__ uint8_t  s_bucket_selected[K_TOTAL_BUCKETS];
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
        s_bucket_selected[b] = 0u;
    }
    if (lane == 0u) {
        s_total_rare_ready = 0u;
        s_batch_counter = 0u;
        s_expired_sum = 0u;
        s_overflow_sum = 0u;
        if (view.d_min_next_ready_time != nullptr) *view.d_min_next_ready_time = 1e308;
        if (view.d_compacted_count != nullptr) *view.d_compacted_count = 0u;
        if (view.d_batch_count != nullptr) *view.d_batch_count = 0u;
    }
    __syncwarp();

    const uint32_t n_in = (raw_item_count <= view.frontier_cap) ? raw_item_count : view.frontier_cap;
    if (lane == 0u && raw_item_count > view.frontier_cap) {
        s_overflow_sum += (raw_item_count - view.frontier_cap);
    }
    const uint32_t n_aligned = ((n_in + 31u) / 32u) * 32u;
    const uint32_t cur_act_pages = (view.d_act_page_count != nullptr)
                                       ? min(*view.d_act_page_count, view.act_page_cap)
                                       : view.act_page_count;
    const uint32_t cur_traj_pages = (view.d_traj_page_count != nullptr)
                                        ? min(*view.d_traj_page_count, view.traj_page_cap)
                                        : view.traj_page_count;

    uint32_t local_expired = 0u;

    // Pass 1a: Classify each item into 0=skip/expired, 1=defer_to_frontier_out, 2=candidate_ready
    // Enforces explicit causal stage dependency gate (dep_act_id + dep_stage_required)!
    for (uint32_t base_i = 0u; base_i < n_aligned; base_i += K_WARP_SIZE) {
        const uint32_t idx = base_i + lane;
        if (idx < n_in) {
            const WorkItem item = view.frontier_in[idx];
            uint8_t state = 0u;
            if (item.op_type != OP_NONE && item.op_type < OP_COUNT) {
                if (item.expire_time > 0.0 && current_native_time > item.expire_time) {
                    local_expired++;
                    state = 0u;
                } else if (item.expected_traj_gen != 0u && item.traj_logical_id != 0ULL) {
                    Handle64 th{};
                    bool traj_ok = dev_id_lookup(view.traj_id_map, view.traj_id_mask, item.traj_logical_id, th) &&
                                   th.page_idx < cur_traj_pages && th.slot_idx < TRAJ_PAGE_CAP &&
                                   view.traj_pages[th.page_idx].generation[th.slot_idx] == item.expected_traj_gen;
                    if (!traj_ok) {
                        local_expired++;
                        state = 0u;
                    } else if (item.ready_time > current_native_time) {
                        state = 1u;
                    } else {
                        state = 2u;
                    }
                } else if (item.ready_time > current_native_time) {
                    state = 1u;
                } else {
                    state = 2u;
                }

                // Explicit causal dependency contract: never dispatch before dep_stage_required is satisfied!
                if (state == 2u && item.dep_act_id != 0ULL && item.dep_stage_required != 0u) {
                    bool dep_ready = false;
                    Handle64 dep_h{};
                    if (dev_id_lookup(view.act_id_map, view.act_id_mask, item.dep_act_id, dep_h) &&
                        dep_h.page_idx < cur_act_pages && dep_h.slot_idx < ACT_PAGE_CAP) {
                        const ActivationPage& dap = view.act_pages[dep_h.page_idx];
                        if (dap.generation[dep_h.slot_idx] == dep_h.generation) {
                            dep_ready = ((dap.stage_completed_mask[dep_h.slot_idx] & item.dep_stage_required) ==
                                         item.dep_stage_required);
                        }
                    }
                    if (!dep_ready) {
                        state = 1u; // Keep in deferred frontier (do NOT dispatch or drop!)
                    }
                }
            }
            if (view.d_compact_item_state != nullptr) {
                view.d_compact_item_state[idx] = state;
            }
        }
    }
    __syncwarp();

    // Pass 1b: Per-trajectory concurrency guard (at most ONE WorkItem per traj_logical_id per wave!)
    if (lane == 0u && view.d_compact_item_state != nullptr &&
        view.d_traj_seen_keys != nullptr && view.d_traj_seen_stamps != nullptr &&
        view.d_traj_seen_winners != nullptr && view.traj_seen_mask != 0u) {
        const uint32_t stamp = (view.compact_wave_stamp == 0u) ? 1u : view.compact_wave_stamp;
        const uint32_t max_probes = (view.traj_seen_mask + 1u < 256u)
                                        ? (view.traj_seen_mask + 1u)
                                        : 256u;
        for (uint32_t idx = 0u; idx < n_in; ++idx) {
            if (view.d_compact_item_state[idx] != 2u) continue;
            const WorkItem item = view.frontier_in[idx];
            if (item.traj_logical_id == 0ULL) continue;

            uint32_t hidx = dev_hash64(item.traj_logical_id) & view.traj_seen_mask;
            bool handled = false;
            for (uint32_t probe = 0u; probe < max_probes; ++probe) {
                if (view.d_traj_seen_stamps[hidx] != stamp) {
                    view.d_traj_seen_stamps[hidx] = stamp;
                    view.d_traj_seen_keys[hidx] = item.traj_logical_id;
                    view.d_traj_seen_winners[hidx] = idx;
                    handled = true;
                    break;
                }
                if (view.d_traj_seen_keys[hidx] == item.traj_logical_id) {
                    const uint32_t prev_idx = view.d_traj_seen_winners[hidx];
                    const WorkItem prev_item = view.frontier_in[prev_idx];
                    if (dev_work_item_better(item, idx, prev_item, prev_idx)) {
                        view.d_compact_item_state[prev_idx] = 1u;
                        view.d_traj_seen_winners[hidx] = idx;
                    } else {
                        view.d_compact_item_state[idx] = 1u;
                    }
                    handled = true;
                    break;
                }
                hidx = (hidx + 1u) & view.traj_seen_mask;
            }
            if (!handled) {
                view.d_compact_item_state[idx] = 1u;
            }
        }
    }
    __syncwarp();

    // Pass 1c: Count surviving ready items per (stage_phase, op_type, dim_group_id) bucket
    for (uint32_t base_i = 0u; base_i < n_aligned; base_i += K_WARP_SIZE) {
        const uint32_t idx = base_i + lane;
        if (idx < n_in && view.d_compact_item_state != nullptr &&
            view.d_compact_item_state[idx] == 2u) {
            const WorkItem item = view.frontier_in[idx];
            const uint32_t sp = (item.stage_phase < K_STAGE_BUCKETS)
                                    ? item.stage_phase
                                    : (K_STAGE_BUCKETS - 1u);
            const uint32_t dg = (item.dim_group_id < K_DIM_BUCKETS)
                                    ? static_cast<uint32_t>(item.dim_group_id)
                                    : (K_DIM_BUCKETS - 1u);
            const uint32_t bucket = (sp * OP_COUNT + static_cast<uint32_t>(item.op_type)) * K_DIM_BUCKETS + dg;
            if (item.is_rare_protected != 0u) {
                atomicAdd(&s_rare_cnt[bucket], 1u);
            } else {
                atomicAdd(&s_norm_cnt[bucket], 1u);
            }
        }
    }
    __syncwarp();

    // Reduce expired count across warp
    const float exp_f = warp_reduce_sum_f32(static_cast<float>(local_expired));
    if (lane == 0u) {
        s_expired_sum = static_cast<uint32_t>(exp_f + 0.5f);
    }
    __syncwarp();

    // Pass 2: Reserve rare-protected budget across selected buckets (honoring max_batches
    // without dropping omitted buckets; omitted buckets remain in frontier_out).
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

        const uint32_t batch_limit = (max_batches > 0u && max_batches < view.batch_header_cap)
                                         ? max_batches
                                         : view.batch_header_cap;
        uint32_t write_cursor = 0u;
        uint32_t batch_idx = 0u;

        for (uint32_t b = 0u; b < K_TOTAL_BUCKETS; ++b) {
            const uint32_t rc = s_rare_cnt[b];
            const uint32_t nc = s_norm_cnt[b];
            if (rc == 0u && nc == 0u) continue;
            if (batch_idx >= batch_limit) {
                // Omitted due to max_batches / header cap -> leave s_bucket_selected[b]=0 so Pass 3 re-enqueues!
                continue;
            }

            const uint32_t r_keep = (rc <= rare_budget_left) ? rc : rare_budget_left;
            rare_budget_left -= r_keep;

            const uint32_t n_keep = (nc <= norm_budget_left) ? nc : norm_budget_left;
            norm_budget_left -= n_keep;

            const uint32_t b_total = r_keep + n_keep;
            if (b_total == 0u) continue;

            s_bucket_selected[b] = 1u;
            s_rare_base[b] = write_cursor;
            s_rare_cursor[b] = write_cursor;
            s_rare_cap_end[b] = write_cursor + r_keep;

            s_norm_base[b] = write_cursor + r_keep;
            s_norm_cursor[b] = write_cursor + r_keep;
            s_norm_cap_end[b] = write_cursor + b_total;

            const uint32_t sp = b / (OP_COUNT * K_DIM_BUCKETS);
            const uint32_t rem = b % (OP_COUNT * K_DIM_BUCKETS);
            WorkBatchHeader hdr{};
            hdr.op_type = static_cast<uint16_t>(rem / K_DIM_BUCKETS);
            hdr.dim_group_id = static_cast<uint16_t>(rem % K_DIM_BUCKETS);
            hdr.stage_phase = sp;
            hdr.item_offset = write_cursor;
            hdr.item_count = b_total;
            hdr.rare_lane_count = r_keep;
            hdr.batch_native_time = current_native_time;
            view.batch_headers[batch_idx++] = hdr;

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
            if (batch_idx > 0u) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->batches_dispatched),
                          static_cast<unsigned long long>(batch_idx));
            }
        }
    }
    __syncwarp();

    // Pass 3: Scatter selected items into frontier_compacted AND preserve all deferred /
    // same-trajectory-demoted / omitted-past-max_batches items into frontier_out!
    for (uint32_t base_i = 0u; base_i < n_aligned; base_i += K_WARP_SIZE) {
        const uint32_t idx = base_i + lane;
        WorkItem item{};
        bool need_defer = false;

        if (idx < n_in && view.d_compact_item_state != nullptr) {
            item = view.frontier_in[idx];
            const uint8_t st = view.d_compact_item_state[idx];
            if (st == 2u) {
                const uint32_t sp = (item.stage_phase < K_STAGE_BUCKETS)
                                        ? item.stage_phase
                                        : (K_STAGE_BUCKETS - 1u);
                const uint32_t dg = (item.dim_group_id < K_DIM_BUCKETS)
                                        ? static_cast<uint32_t>(item.dim_group_id)
                                        : (K_DIM_BUCKETS - 1u);
                const uint32_t b = (sp * OP_COUNT + static_cast<uint32_t>(item.op_type)) * K_DIM_BUCKETS + dg;
                if (s_bucket_selected[b] != 0u) {
                    if (item.is_rare_protected != 0u) {
                        const uint32_t dst = atomicAdd(&s_rare_cursor[b], 1u);
                        if (dst < s_rare_cap_end[b]) {
                            view.frontier_compacted[dst] = item;
                        } else {
                            need_defer = true;
                        }
                    } else {
                        const uint32_t dst = atomicAdd(&s_norm_cursor[b], 1u);
                        if (dst < s_norm_cap_end[b]) {
                            view.frontier_compacted[dst] = item;
                        } else {
                            need_defer = true;
                        }
                    }
                } else {
                    // Omitted past max_batches -> cleanly re-enqueue into frontier_out!
                    need_defer = true;
                }
            } else if (st == 1u) {
                need_defer = true;
            }
        }

        warp_enqueue_work_item(view, need_defer, item);
    }
}

// ============================================================================
// KERNEL 2: k_cuda_geom_predict_resolve
// ============================================================================
// 1 warp (32 threads) per WorkItem.
// Computes continuous latent displacement via sc_canon_predict_geometry_with_transition
// (incorporating learned directed Edge::delta_z!), searches ONLY segment-owned
// NodePages (local_node_pages + neighbor_segs, zero global node scan!), uses
// sc_canon_multigroup_dist2 for extra DimGroupPage geometry, reduces top-4
// candidates via warp argmax, updates PendingPrediction::z_pred, and emits
// MORPHO_SPROUT_SHADOW when minimum distance exceeds geom_unrepresented_thresh.
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__device__ void dev_exec_geom_predict_resolve(
    const CudaDeviceArenaView& view,
    const WorkBatchHeader& batch,
    uint32_t batch_idx)
{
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
    __shared__ uint64_t s_src_node_id;
    __shared__ uint8_t s_is_weak;
    __shared__ uint32_t s_traj_page;
    __shared__ uint32_t s_traj_slot;
    __shared__ uint32_t s_q_node_page;
    __shared__ uint32_t s_q_node_slot;

    const uint32_t cur_act_pages = (view.d_act_page_count != nullptr)
                                       ? min(*view.d_act_page_count, view.act_page_cap)
                                       : view.act_page_count;
    const uint32_t cur_traj_pages = (view.d_traj_page_count != nullptr)
                                        ? min(*view.d_traj_page_count, view.traj_page_cap)
                                        : view.traj_page_count;

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_valid_item = 0u;
        s_seg_page_cnt = 0u;
        s_freeze_mask = view.cfg.global_freeze_mask;
        s_src_node_id = s_item.node_logical_id;
        s_is_weak = 0u;
        s_traj_page = INVALID_U32;
        s_traj_slot = INVALID_U32;
        s_q_node_page = INVALID_U32;
        s_q_node_slot = INVALID_U32;

        Handle64 traj_h{};
        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, s_item.traj_logical_id, traj_h) &&
            traj_h.page_idx < cur_traj_pages && traj_h.slot_idx < TRAJ_PAGE_CAP) {
            const TrajectoryPage& tp = view.traj_pages[traj_h.page_idx];
            if (tp.generation[traj_h.slot_idx] == traj_h.generation &&
                (s_item.expected_traj_gen == 0u || s_item.expected_traj_gen == tp.generation[traj_h.slot_idx])) {
                s_valid_item = 1u;
                s_traj_page = traj_h.page_idx;
                s_traj_slot = traj_h.slot_idx;
                s_is_weak = (tp.status[traj_h.slot_idx] ==
                             static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) ? 1u : 0u;

                Handle64 act_h{};
                if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, act_h) &&
                    act_h.page_idx < cur_act_pages && act_h.slot_idx < ACT_PAGE_CAP) {
                    const ActivationPage& ap = view.act_pages[act_h.page_idx];
                    if (ap.generation[act_h.slot_idx] == act_h.generation && s_src_node_id == 0ULL) {
                        s_src_node_id = ap.orig_node_logical_id[act_h.slot_idx];
                    }
                }
            }
        }
        if (s_src_node_id != 0ULL) {
            Handle64 qnh{};
            if (dev_resolve_node_handle(view, s_src_node_id, qnh)) {
                s_q_node_page = qnh.page_idx;
                s_q_node_slot = qnh.slot_idx;
            }
        }
    }
    __syncwarp();
    if (s_valid_item == 0u) return;

    // Warp-cooperative lookup of strongest learned directed outgoing edge (src -> dst)
    uint32_t edge_ep = INVALID_U32;
    uint32_t edge_es = INVALID_U32;
    float edge_w = 0.0f;
    warp_find_best_outgoing_edge(view, s_src_node_id, (s_is_weak != 0u), lane, edge_ep, edge_es, edge_w);

    if (lane == 0u) {
        const TrajectoryPage& tp = view.traj_pages[s_traj_page];
        const uint32_t rid = (s_item.region_id < view.region_count) ? s_item.region_id : 0u;
        const RegionV2& reg = view.regions[rid];
        s_freeze_mask |= reg.freeze_mask;

        float mod_vec[D_MOD_V2];
        for (uint32_t m = 0u; m < D_MOD_V2; ++m) {
            mod_vec[m] = 0.5f * (reg.mod_local[m] + tp.mod_summary[s_traj_slot][m]) * view.cfg.global_mod_override;
        }
        const float* edge_dz = (edge_ep != INVALID_U32 && edge_es != INVALID_U32)
                                   ? view.edge_pages[edge_ep].delta_z[edge_es]
                                   : nullptr;

        sc_canon_predict_geometry_with_transition(
            tp.z_head[s_traj_slot],
            tp.z_vel[s_traj_slot],
            edge_dz,
            edge_w,
            tp.carried_ctx[s_traj_slot],
            mod_vec,
            reg.law_mix,
            reg.phase_re,
            reg.phase_im,
            s_z_pred);

        // Persist z_pred_next onto head activation if present
        Handle64 act_h{};
        if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, act_h) &&
            act_h.page_idx < cur_act_pages && act_h.slot_idx < ACT_PAGE_CAP) {
            ActivationPage& ap = view.act_pages[act_h.page_idx];
            if (ap.generation[act_h.slot_idx] == act_h.generation) {
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    ap.z_pred_next[act_h.slot_idx][d] = s_z_pred[d];
                }
            }
        }

        // Update matching open PendingPrediction::z_pred
        if (view.d_pending_preds != nullptr && s_item.act_logical_id != 0ULL) {
            const uint32_t pp_lim = (view.d_pending_pred_count != nullptr)
                                        ? min(*view.d_pending_pred_count, view.pending_pred_cap)
                                        : view.pending_pred_cap;
            for (uint32_t pi = 0u; pi < pp_lim; ++pi) {
                PendingPrediction& pp = view.d_pending_preds[pi];
                if (pp.valid != 0u && pp.consumed == 0u && pp.pred_act_id == s_item.act_logical_id) {
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) pp.z_pred[d] = s_z_pred[d];
                    break;
                }
            }
        }

        // Gather ONLY segment-owned NodePages (local + CSR extra) + sparse neighbor segment pages (zero global scan)
        if (view.segment_count > 0u) {
            s_seg_page_cnt = dev_gather_seg_and_neighbor_pages<128u>(
                view, s_item.segment_id, s_seg_pages);
        }
    }
    __syncwarp();

    // Optional extra DimGroupPage coordinates for query node (Seed A multi-dimgroup geometry)
    const DimGroupPage* q_extra_dg = (s_q_node_page != INVALID_U32)
                                         ? dev_find_dim_group_page(view, s_q_node_page, 1u)
                                         : nullptr;
    const float* z_extra_q = (q_extra_dg != nullptr && s_q_node_slot < NODE_PAGE_CAP)
                                 ? q_extra_dg->coords[s_q_node_slot]
                                 : nullptr;

    // Multi-probe learned-geometry LSH lookup across local + neighbor segments:
    // primary bucket + 2 smallest-margin single-bit flips (24 candidates/segment evaluated in 1 warp pass).
    // Falls back to segment NodePage scan ONLY when a probed bucket overflowed and < k_spatial_neighbors
    // matches were found (or the segment is unindexed).
    __shared__ uint32_t s_seg_ids[10];
    __shared__ uint32_t s_seg_id_cnt;
    __shared__ uint32_t s_need_fallback;
    __shared__ uint32_t s_lsh_cands[24];
    __shared__ uint32_t s_lsh_cand_cnt;
    __shared__ uint32_t s_lsh_overflow;
    __shared__ uint32_t s_lsh_valid_total;

    if (lane == 0u) {
        s_seg_id_cnt = 0u;
        s_need_fallback = 0u;
        s_lsh_valid_total = 0u;
        if (view.segment_count > 0u && view.segments != nullptr) {
            const uint32_t center_sid = (s_item.segment_id < view.segment_count) ? s_item.segment_id : 0u;
            s_seg_ids[s_seg_id_cnt++] = center_sid;
            const PhysicalSegmentV2& cseg = view.segments[center_sid];
            for (uint32_t n = 0u; n < cseg.neighbor_seg_count && n < 8u && s_seg_id_cnt < 10u; ++n) {
                const uint32_t nsid = cseg.neighbor_segs[n];
                if (nsid < view.segment_count && nsid != center_sid) {
                    bool dup = false;
                    for (uint32_t k = 0u; k < s_seg_id_cnt; ++k) {
                        if (s_seg_ids[k] == nsid) { dup = true; break; }
                    }
                    if (!dup) s_seg_ids[s_seg_id_cnt++] = nsid;
                }
            }
        }
    }
    __syncwarp();

    // Each lane keeps its top-4 local candidates
    float loc_aff[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
    uint64_t loc_nid[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    float loc_min_d2 = 1e9f;

    const float sigma = (view.cfg.spatial_sigma > 1e-3f) ? view.cfg.spatial_sigma : 1e-3f;
    const float denom = fmaxf(2.0f * sigma * sigma, 1e-4f);
    const uint32_t cur_node_pages = dev_node_page_count(view);
    const uint32_t k_target = (view.cfg.k_spatial_neighbors > 0u) ? view.cfg.k_spatial_neighbors : 6u;

    auto eval_one_node = [&](uint32_t page_idx, uint32_t slot) -> bool {
        if (page_idx >= cur_node_pages || slot >= NODE_PAGE_CAP) return false;
        const NodePage& np = view.node_pages[page_idx];
        const uint8_t st = np.status[slot];
        if (st == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
            st == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
            st == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
            return false;
        }
        const uint64_t nid = np.logical_id[slot];
        if (nid == 0ULL) return false;
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (loc_nid[j] == nid) return true;
        }
        const DimGroupPage* dg_ptr = dev_find_dim_group_page(view, page_idx, s_item.dim_group_id);
        const DimGroupPage* dg_extra = dev_find_dim_group_page(view, page_idx, 1u);
        const float* prec = (dg_ptr != nullptr) ? dg_ptr->diag_precision[slot] : nullptr;
        const float* z_node = (dg_ptr != nullptr && s_item.dim_group_id > 0u)
                                  ? dg_ptr->coords[slot]
                                  : np.embed[slot];
        const float* z_extra_b = (dg_extra != nullptr && np.dim_group_count[slot] > 1u)
                                     ? dg_extra->coords[slot]
                                     : nullptr;
        const uint32_t extra_dims = (z_extra_q != nullptr && z_extra_b != nullptr && dg_extra != nullptr)
                                        ? dg_extra->active_dims
                                        : 0u;
        const float d2 = sc_canon_multigroup_dist2(s_z_pred, z_node, prec, z_extra_q, z_extra_b, extra_dims);
        const float aff = expf(-d2 / denom);
        if (d2 < loc_min_d2) loc_min_d2 = d2;

        if (aff > loc_aff[3]) {
            int pos = 3;
            while (pos > 0 && aff > loc_aff[pos - 1]) {
                loc_aff[pos] = loc_aff[pos - 1];
                loc_nid[pos] = loc_nid[pos - 1];
                pos--;
            }
            loc_aff[pos] = aff;
            loc_nid[pos] = nid;
        }
        return true;
    };

    for (uint32_t si = 0u; si < s_seg_id_cnt; ++si) {
        if (lane == 0u) {
            const PhysicalSegmentV2& seg = view.segments[s_seg_ids[si]];
            float margins[SEG_LSH_BITS]{};
            const uint32_t b0 = sc_canon_seg_lsh_bucket(seg, s_z_pred, margins);
            uint32_t bit1 = 0u, bit2 = 1u;
            if (margins[bit2] < margins[bit1]) { uint32_t t = bit1; bit1 = bit2; bit2 = t; }
            for (uint32_t b = 2u; b < SEG_LSH_BITS; ++b) {
                if (margins[b] < margins[bit1]) {
                    bit2 = bit1;
                    bit1 = b;
                } else if (margins[b] < margins[bit2]) {
                    bit2 = b;
                }
            }
            const uint32_t probe_buckets[3] = {b0, b0 ^ (1u << bit1), b0 ^ (1u << bit2)};
            uint32_t ccnt = 0u;
            uint32_t ovf = 0u;
            for (uint32_t pi = 0u; pi < 3u; ++pi) {
                const uint32_t pb = probe_buckets[pi];
                if ((seg.lsh_overflow_mask & (1u << pb)) != 0u) ovf = 1u;
                const uint32_t bcnt = (seg.lsh_bucket_count[pb] < SEG_BUCKET_CAP)
                                          ? seg.lsh_bucket_count[pb]
                                          : SEG_BUCKET_CAP;
                for (uint32_t bi = 0u; bi < bcnt && ccnt < 24u; ++bi) {
                    const uint32_t packed = seg.lsh_buckets[pb][bi];
                    if (packed != INVALID_U32) s_lsh_cands[ccnt++] = packed;
                }
            }
            if (ccnt == 0u && seg.active_node_count > 0u) {
                uint32_t tot_idx = 0u;
                for (uint32_t b = 0u; b < SEG_LSH_BUCKETS; ++b) tot_idx += seg.lsh_bucket_count[b];
                if (tot_idx == 0u) s_need_fallback = 1u;
            }
            s_lsh_cand_cnt = ccnt;
            s_lsh_overflow = ovf;
        }
        __syncwarp();

        bool my_hit = false;
        if (lane < s_lsh_cand_cnt) {
            const uint32_t packed = s_lsh_cands[lane];
            my_hit = eval_one_node(sc_unpack_node_page(packed), sc_unpack_node_slot(packed));
        }
        const uint32_t hit_cnt = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, my_hit)));
        if (lane == 0u) {
            s_lsh_valid_total += hit_cnt;
            if (s_lsh_overflow != 0u && s_lsh_valid_total < k_target) {
                s_need_fallback = 1u;
            }
        }
        __syncwarp();
    }

    if (s_need_fallback != 0u) {
        for (uint32_t pi = 0u; pi < s_seg_page_cnt; ++pi) {
            const uint32_t page_idx = s_seg_pages[pi];
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t slot = pass * K_WARP_SIZE + lane;
                eval_one_node(page_idx, slot);
            }
        }
        __syncwarp();
    }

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

    // Resolve head on WFLAG_RESOLVE_HEAD (1u << 0) & update PendingPrediction::target_node_id
    // Preserve unmatched geometry: NO forced nearest-node snapping when beyond geom_unrepresented_thresh!
    const float thresh = view.cfg.geom_unrepresented_thresh;
    const float min_dist = sqrtf((global_min_d2 > 0.0f) ? global_min_d2 : 0.0f);
    const bool matched = (s_top4_id[0] != 0ULL) && (min_dist <= thresh);
    const uint64_t resolved_nid = matched ? s_top4_id[0] : 0ULL;

    if (lane == 0u) {
        if (matched && (s_item.flags & WFLAG_RESOLVE_HEAD) != 0u) {
            if (view.d_pending_preds != nullptr && s_item.act_logical_id != 0ULL) {
                const uint32_t pp_lim = (view.d_pending_pred_count != nullptr)
                                            ? min(*view.d_pending_pred_count, view.pending_pred_cap)
                                            : view.pending_pred_cap;
                for (uint32_t pi = 0u; pi < pp_lim; ++pi) {
                    PendingPrediction& pp = view.d_pending_preds[pi];
                    if (pp.valid != 0u && pp.consumed == 0u && pp.pred_act_id == s_item.act_logical_id) {
                        pp.target_node_id = resolved_nid;
                        break;
                    }
                }
            }
        }
        // Mark STAGE_GEOM_DONE on head activation before enqueuing dependent OP_HIST_ATTN_DEREF
        if (s_item.act_logical_id != 0ULL) {
            Handle64 act_h{};
            if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, act_h) &&
                act_h.page_idx < cur_act_pages && act_h.slot_idx < ACT_PAGE_CAP) {
                ActivationPage& ap = view.act_pages[act_h.page_idx];
                if (ap.generation[act_h.slot_idx] == act_h.generation) {
                    atomicOr(&ap.stage_completed_mask[act_h.slot_idx], STAGE_GEOM_DONE);
                }
            }
        }
        __threadfence();
    }
    __syncwarp();

    // Check unrepresented geometric gap -> emit MORPHO_SPROUT_SHADOW
    const bool gap_exceeded = !matched;
    const bool can_morpho = ((s_freeze_mask & FREEZE_MORPHO_TOPO) == 0u);

    MorphoProposal prop{};
    bool want_emit = false;
    if (lane == 0u && gap_exceeded && can_morpho) {
        want_emit = true;
        prop.kind = MORPHO_SPROUT_SHADOW;
        prop.has_ctx = 0u;
        prop.dim_group_id = s_item.dim_group_id;
        prop.segment_id = s_item.segment_id;
        prop.region_id = s_item.region_id;
        prop.primary_node_id = s_top4_id[0];
        prop.secondary_node_id = 0ULL;
        prop.trigger_act_id = s_item.act_logical_id;
        prop.score = (s_top4_id[0] == 0ULL) ? 1.5f : sc_clampf(min_dist - thresh + 0.25f, 0.10f, 2.0f);
        for (uint32_t d = 0u; d < DIM_TILE; ++d) prop.z_target[d] = s_z_pred[d];

        Handle64 act_h{};
        if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, act_h) &&
            act_h.page_idx < cur_act_pages && act_h.slot_idx < ACT_PAGE_CAP) {
            const ActivationPage& ap = view.act_pages[act_h.page_idx];
            if (ap.generation[act_h.slot_idx] == act_h.generation) {
                for (uint32_t d = 0u; d < D_OBS_V2; ++d) prop.x_proto[d] = ap.x_obs[act_h.slot_idx][d];
                for (uint32_t d = 0u; d < D_CTX_V2; ++d) prop.c_proto[d] = ap.c_obs[act_h.slot_idx][d];
                for (uint32_t d = 0u; d < D_OUT_V2; ++d) prop.y_target[d] = ap.y_pred[act_h.slot_idx][d];
                prop.consequence_mag = ap.consequence_mag[act_h.slot_idx];
                prop.has_ctx = (ap.flags[act_h.slot_idx] & ACT_FLAG_HAS_CTX) ? 1u : 0u;
            }
        }
        if (view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->geom_gap_growth_triggers), 1ULL);
        }
    }
    warp_enqueue_proposal(view, want_emit, prop);

    // Enqueue dependent OP_HIST_ATTN_DEREF (stage_phase=1, dep_stage_required=STAGE_GEOM_DONE)
    WorkItem w_attn{};
    const bool want_attn = (lane == 0u);
    if (want_attn) {
        w_attn.op_type = OP_HIST_ATTN_DEREF;
        w_attn.dim_group_id = s_item.dim_group_id;
        w_attn.segment_id = s_item.segment_id;
        w_attn.region_id = s_item.region_id;
        w_attn.traj_logical_id = s_item.traj_logical_id;
        w_attn.act_logical_id = s_item.act_logical_id;
        w_attn.node_logical_id = (resolved_nid != 0ULL) ? resolved_nid : s_src_node_id;
        w_attn.dep_act_id = s_item.act_logical_id;
        w_attn.dep_stage_required = STAGE_GEOM_DONE;
        w_attn.expected_traj_gen = s_item.expected_traj_gen;
        w_attn.stage_phase = 1u;
        w_attn.event_correlation_id = s_item.event_correlation_id;
        w_attn.ready_time = batch.batch_native_time;
        w_attn.expire_time = (s_item.expire_time > batch.batch_native_time)
                                 ? s_item.expire_time
                                 : (batch.batch_native_time + 20.0);
        w_attn.priority = sc_clampf(s_item.priority + 0.05f, 0.1f, 1.0f);
        w_attn.prob_env = s_item.prob_env;
        w_attn.is_rare_protected = s_item.is_rare_protected;
        w_attn.horizon_step = s_item.horizon_step;
        w_attn.flags = WFLAG_NONE;
    }
    warp_enqueue_work_item(view, want_attn, w_attn);

    if (lane == 0u && view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
    }
    (void)s_top4_aff;
}

// ============================================================================
// KERNEL 3: k_cuda_hist_attn_deref
// ============================================================================
// 1 warp (32 threads) per WorkItem.
// Uses visit-specific ActivationPage fragments (h_carry, m_snap, z_geom,
// x_obs, c_obs), RELATIVE causal distance (head_depth - hist_depth), bimodal
// (y_mode1, y_mode2, p_mode1), ColdSummaryPage fallback when hot hits < 3,
// SlowManifoldV2 readout via sc_canon_slow_manifold_eval, and calibrated
// prob_env strictly separate from sc_exploration_priority.
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__device__ void dev_exec_hist_attn_deref(
    const CudaDeviceArenaView& view,
    const WorkBatchHeader& batch,
    uint32_t batch_idx)
{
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
    __shared__ float    s_q_z[DIM_TILE];
    __shared__ float    s_q_carry[D_CARRY_V2];
    __shared__ float    s_q_mod[D_MOD_V2];
    __shared__ float    s_q_x[D_OBS_V2];
    __shared__ float    s_q_c[D_CTX_V2];
    __shared__ uint32_t s_head_depth;
    __shared__ float    s_reg_hist_infl;
    __shared__ float    s_reg_tau;
    __shared__ float    s_y1[D_OUT_V2];
    __shared__ float    s_y2[D_OUT_V2];
    __shared__ float    s_h_hist[D_CARRY_V2];
    __shared__ float    s_w1;
    __shared__ float    s_w2;
    __shared__ uint32_t s_hot_hits;
    __shared__ float    s_proto_dir[D_OUT_V2];
    __shared__ float    s_node_err;
    __shared__ uint64_t s_seen_roots[32];
    __shared__ uint32_t s_seen_root_cnt;
    __shared__ uint32_t s_traj_page;
    __shared__ uint32_t s_traj_slot;
    __shared__ uint32_t s_act_page;
    __shared__ uint32_t s_act_slot;
    __shared__ uint64_t s_resolved_node_id;
    __shared__ uint32_t s_resolved_node_page;
    __shared__ uint32_t s_resolved_node_slot;
    __shared__ uint8_t  s_has_node;
    __shared__ uint8_t  s_enqueue_prop;
    __shared__ WorkItem s_w_prop;

    const uint32_t cur_act_pages = (view.d_act_page_count != nullptr)
                                       ? min(*view.d_act_page_count, view.act_page_cap)
                                       : view.act_page_count;
    const uint32_t cur_traj_pages = (view.d_traj_page_count != nullptr)
                                        ? min(*view.d_traj_page_count, view.traj_page_cap)
                                        : view.traj_page_count;

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_valid = 0u;
        s_q_count = 0u;
        s_seg_page_cnt = 0u;
        s_w1 = 0.0f;
        s_w2 = 0.0f;
        s_hot_hits = 0u;
        s_seen_root_cnt = 0u;
        s_head_depth = 0u;
        s_node_err = 0.45f;
        s_traj_page = INVALID_U32;
        s_traj_slot = INVALID_U32;
        s_act_page = INVALID_U32;
        s_act_slot = INVALID_U32;
        s_resolved_node_id = 0ULL;
        s_resolved_node_page = INVALID_U32;
        s_resolved_node_slot = INVALID_U32;
        s_has_node = 0u;
        s_enqueue_prop = 0u;

        const uint32_t rid = (s_item.region_id < view.region_count) ? s_item.region_id : 0u;
        const RegionV2& reg = view.regions[rid];
        s_reg_hist_infl = reg.history_influence * view.cfg.history_influence_scale;
        s_reg_tau = reg.temporal_decay_tau * view.cfg.temporal_decay_scale;
        for (uint32_t m = 0u; m < D_MOD_V2; ++m) s_q_mod[m] = reg.mod_local[m];
        for (uint32_t d = 0u; d < DIM_TILE; ++d) s_q_z[d] = 0.0f;
        for (uint32_t c = 0u; c < D_CARRY_V2; ++c) { s_q_carry[c] = 0.0f; s_h_hist[c] = 0.0f; }
        for (uint32_t d = 0u; d < D_OBS_V2; ++d) s_q_x[d] = 0.0f;
        for (uint32_t d = 0u; d < D_CTX_V2; ++d) s_q_c[d] = 0.0f;
        for (uint32_t o = 0u; o < D_OUT_V2; ++o) { s_proto_dir[o] = 0.0f; s_y1[o] = 0.0f; s_y2[o] = 0.0f; }

        Handle64 traj_h{};
        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, s_item.traj_logical_id, traj_h) &&
            traj_h.page_idx < cur_traj_pages && traj_h.slot_idx < TRAJ_PAGE_CAP) {
            const TrajectoryPage& tp = view.traj_pages[traj_h.page_idx];
            if (tp.generation[traj_h.slot_idx] == traj_h.generation) {
                s_traj_page = traj_h.page_idx;
                s_traj_slot = traj_h.slot_idx;
                s_head_depth = tp.length[traj_h.slot_idx];
                for (uint32_t d = 0u; d < DIM_TILE; ++d) s_q_z[d] = tp.z_head[traj_h.slot_idx][d];
                for (uint32_t c = 0u; c < D_CARRY_V2; ++c) s_q_carry[c] = tp.carried_ctx[traj_h.slot_idx][c];
                for (uint32_t m = 0u; m < D_MOD_V2; ++m) s_q_mod[m] = tp.mod_summary[traj_h.slot_idx][m];
            }
        }

        // Visit-specific ActivationPage fragments take precedence for query head!
        Handle64 act_h{};
        if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, act_h) &&
            act_h.page_idx < cur_act_pages && act_h.slot_idx < ACT_PAGE_CAP) {
            const ActivationPage& ap = view.act_pages[act_h.page_idx];
            if (ap.generation[act_h.slot_idx] == act_h.generation) {
                s_act_page = act_h.page_idx;
                s_act_slot = act_h.slot_idx;
                s_head_depth = ap.causal_depth[act_h.slot_idx];
                for (uint32_t d = 0u; d < DIM_TILE; ++d) s_q_z[d] = ap.z_geom[act_h.slot_idx][d];
                for (uint32_t c = 0u; c < D_CARRY_V2; ++c) s_q_carry[c] = ap.h_carry[act_h.slot_idx][c];
                for (uint32_t m = 0u; m < D_MOD_V2; ++m) s_q_mod[m] = ap.m_snap[act_h.slot_idx][m];
                for (uint32_t d = 0u; d < D_OBS_V2; ++d) s_q_x[d] = ap.x_obs[act_h.slot_idx][d];
                for (uint32_t d = 0u; d < D_CTX_V2; ++d) s_q_c[d] = ap.c_obs[act_h.slot_idx][d];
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
            s_resolved_node_id = np.logical_id[node_h.slot_idx];
            s_resolved_node_page = node_h.page_idx;
            s_resolved_node_slot = node_h.slot_idx;
            s_has_node = 1u;
            s_node_err = np.err_ema[node_h.slot_idx];
            if (s_act_page == INVALID_U32 && s_traj_page == INVALID_U32) {
                for (uint32_t d = 0u; d < DIM_TILE; ++d) s_q_z[d] = np.embed[node_h.slot_idx][d];
                for (uint32_t d = 0u; d < D_OBS_V2; ++d) s_q_x[d] = np.w_x[node_h.slot_idx][d];
            }
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                s_proto_dir[o] = np.y_proto[node_h.slot_idx][o];
            }
        } else if (s_act_page != INVALID_U32 || s_traj_page != INVALID_U32) {
            s_valid = 1u;
            if (s_act_page != INVALID_U32) {
                const uint64_t orig_nid = view.act_pages[s_act_page].orig_node_logical_id[s_act_slot];
                if (orig_nid != 0ULL && dev_resolve_node_handle(view, orig_nid, node_h)) {
                    s_q_page[0] = node_h.page_idx;
                    s_q_slot[0] = node_h.slot_idx;
                    s_q_sw[0] = 1.0f;
                    s_q_count = 1u;
                    const NodePage& np = view.node_pages[node_h.page_idx];
                    s_resolved_node_id = np.logical_id[node_h.slot_idx];
                    s_resolved_node_page = node_h.page_idx;
                    s_resolved_node_slot = node_h.slot_idx;
                    s_has_node = 1u;
                    s_node_err = np.err_ema[node_h.slot_idx];
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                        s_proto_dir[o] = np.y_proto[node_h.slot_idx][o];
                    }
                }
            }
        }

        if (s_valid != 0u && view.segment_count > 0u) {
            s_seg_page_cnt = dev_gather_seg_and_neighbor_pages<128u>(
                view, s_item.segment_id, s_seg_pages);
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

    const DimGroupPage* q_extra_dg = (s_q_count > 0u)
                                         ? dev_find_dim_group_page(view, s_q_page[0], 1u)
                                         : nullptr;
    const float* z_extra_q = (q_extra_dg != nullptr && s_q_count > 0u)
                                 ? q_extra_dg->coords[s_q_slot[0]]
                                 : nullptr;

    for (uint32_t pi = 0u; pi < s_seg_page_cnt; ++pi) {
        const uint32_t page_idx = s_seg_pages[pi];
        const NodePage& np = view.node_pages[page_idx];
        const DimGroupPage* dg_ptr = dev_find_dim_group_page(view, page_idx, s_item.dim_group_id);
        const DimGroupPage* dg_extra = dev_find_dim_group_page(view, page_idx, 1u);
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t slot = pass * K_WARP_SIZE + lane;
            if (slot >= NODE_PAGE_CAP) continue;
            if (s_q_count > 0u && page_idx == s_q_page[0] && slot == s_q_slot[0]) continue;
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
            const float* z_extra_b = (dg_extra != nullptr && np.dim_group_count[slot] > 1u)
                                         ? dg_extra->coords[slot]
                                         : nullptr;
            const uint32_t extra_dims = (z_extra_q != nullptr && z_extra_b != nullptr && dg_extra != nullptr)
                                            ? dg_extra->active_dims
                                            : 0u;
            const float d2 = sc_canon_multigroup_dist2(s_q_z, z_node, prec, z_extra_q, z_extra_b, extra_dims);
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
        if (lane == 0u && wp != INVALID_U32 && s_q_count < (1u + K_MAX_SPATIAL_CANDS)) {
            const uint32_t qi = s_q_count++;
            s_q_page[qi] = wp;
            s_q_slot[qi] = ws;
            s_q_sw[qi] = expf(-min_d2 * inv_2sigma2);
            if (s_has_node == 0u && qi == 0u && sqrtf(fmaxf(0.0f, min_d2)) <= view.cfg.geom_unrepresented_thresh) {
                s_has_node = 1u;
                s_resolved_node_id = view.node_pages[wp].logical_id[ws];
                s_resolved_node_page = wp;
                s_resolved_node_slot = ws;
                s_node_err = view.node_pages[wp].err_ema[ws];
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    s_proto_dir[o] = view.node_pages[wp].y_proto[ws][o];
                }
            }
        }
        __syncwarp();
    }

    // 2. Iterate bounded hist_refs (32 slots == 32 warp lanes) across query nodes
    float local_mod_sal = 0.0f;
    float local_max_ref_sal = 0.0f;
    float local_unc = 0.0f;
    float local_w_sum = 0.0f;
    float local_w2_sum = 0.0f;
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
        float my_rel_depth = 1.0f;
        float my_credit = 1.0f;
        float my_sal = 0.0f;
        float my_unc = 0.5f;
        float my_ref_ctx[D_CARRY_V2]{};

        if (lane < ref_cnt) {
            const uint32_t ring_idx = (np.ref_head[nslot] + NODE_REF_RING - 1u - lane) % NODE_REF_RING;
            const NodeRefSlot ref = np.hist_refs[nslot][ring_idx];
            if (ref.act_logical_id != 0ULL &&
                ref.act_logical_id != s_item.act_logical_id &&
                ref.act_page_idx < cur_act_pages &&
                ref.act_slot_idx < ACT_PAGE_CAP) {
                const ActivationPage& ap = view.act_pages[ref.act_page_idx];
                if (ap.generation[ref.act_slot_idx] == ref.act_generation &&
                    ap.logical_id[ref.act_slot_idx] == ref.act_logical_id &&
                    ap.is_imagined_page == 0u) {
                    valid_ref = true;
                    my_act_id = ref.act_logical_id;
                    my_act_page = ref.act_page_idx;
                    my_act_slot = ref.act_slot_idx;
                    my_dt = static_cast<float>(batch.batch_native_time - ap.native_time[my_act_slot]);
                    if (my_dt < 0.0f) my_dt = 0.0f;

                    // Relative causal distance (head_depth - hist_depth) per Review 3 P0 #1
                    const uint32_t hist_depth = ap.causal_depth[my_act_slot];
                    my_rel_depth = (s_head_depth > hist_depth)
                                       ? static_cast<float>(s_head_depth - hist_depth)
                                       : 0.0f;

                    my_credit = ap.credit_weight[my_act_slot];
                    my_sal = ap.m_snap[my_act_slot][MOD_SALIENCE];
                    if (ap.consequence_mag[my_act_slot] > local_max_ref_sal) {
                        local_max_ref_sal = ap.consequence_mag[my_act_slot];
                    }
                    my_unc = ap.uncertainty[my_act_slot];

                    for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                        my_ref_ctx[c] = ap.h_carry[my_act_slot][c];
                    }

                    // Dereference source TrajectoryPage fragment (combining visit h_carry + traj carried_ctx)
                    Handle64 th{};
                    my_root_id = ref.traj_logical_id;
                    if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, ref.traj_logical_id, th) &&
                        th.page_idx < cur_traj_pages && th.slot_idx < TRAJ_PAGE_CAP) {
                        const TrajectoryPage& tp = view.traj_pages[th.page_idx];
                        if (tp.generation[th.slot_idx] == th.generation) {
                            my_root_id = (tp.root_act_id[th.slot_idx] != 0ULL)
                                             ? tp.root_act_id[th.slot_idx]
                                             : ref.traj_logical_id;
                            my_tau = fmaxf(0.5f, tp.temporal_tau[th.slot_idx]) * view.cfg.temporal_decay_scale;
                            my_lambda = fmaxf(0.5f, tp.depth_lambda[th.slot_idx]);
                            if (ref.traj_logical_id != s_item.traj_logical_id) {
                                local_cross_traj++;
                            }
                            for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                                my_ref_ctx[c] = 0.65f * ap.h_carry[my_act_slot][c] +
                                                0.35f * tp.carried_ctx[th.slot_idx][c];
                            }
                        }
                    }

                    float dot_c = 0.0f, nc1 = 0.0f, nc2 = 0.0f;
                    for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                        const float a = s_q_carry[c];
                        const float b = my_ref_ctx[c];
                        dot_c += a * b;
                        nc1 += a * a;
                        nc2 += b * b;
                    }
                    const float denom = sqrtf(nc1 * nc2);
                    my_ctx_cos = (denom > 1e-6f) ? sc_clampf(dot_c / denom, -1.0f, 1.0f) : 0.0f;

                    // Match visit-specific m_snap against query modulation (L1 match matching CPU)
                    float mod_l1 = 0.0f;
                    for (uint32_t m = 0u; m < D_MOD_V2; ++m) {
                        mod_l1 += fabsf(s_q_mod[m] - ap.m_snap[my_act_slot][m]);
                    }
                    my_mod_match = 1.0f - sc_clampf(mod_l1 / static_cast<float>(D_MOD_V2), 0.0f, 1.0f);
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
        float y_ref[D_OUT_V2]{};
        if (valid_ref && !is_dup_act) {
            const float t_decay = sc_temporal_depth_weight(
                my_dt, my_rel_depth, my_tau, my_lambda, sc_clampf(my_sal, 0.0f, 1.0f));
            w_frag = s_reg_hist_infl * sc_corr_aware_factor_weight(
                geom_aff, my_ctx_cos, my_mod_match, t_decay, my_credit, shared_hits);
            if (w_frag > 1e-6f) {
                local_w_sum += w_frag;
                local_w2_sum += w_frag * w_frag;
                local_mod_sal += w_frag * my_sal;
                local_unc += w_frag * my_unc;

                const ActivationPage& ap = view.act_pages[my_act_page];
                const bool has_out = (ap.flags[my_act_slot] & ACT_FLAG_HAS_OUT) != 0u;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    y_ref[o] = has_out ? ap.y_outcome[my_act_slot][o] : ap.y_pred[my_act_slot][o];
                }

                // Bimodal cluster assignment against node primary y_proto
                float ydot = 0.0f, ny1 = 0.0f, ny2 = 0.0f;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    const float pv = s_proto_dir[o];
                    ydot += y_ref[o] * pv;
                    ny1 += y_ref[o] * y_ref[o];
                    ny2 += pv * pv;
                }
                const float yn = sqrtf(ny1 * ny2);
                const float ycos = (yn > 1e-6f) ? (ydot / yn) : 1.0f;
                is_mode1 = (ycos >= 0.25f);
            } else {
                w_frag = 0.0f;
            }
        }

        const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, w_frag > 1e-6f);
        if (lane == 0u) s_hot_hits += static_cast<uint32_t>(__popc(hit_mask));

        // Accumulate bimodal y_mode1 / y_mode2 + carried context across warp
        const float w1_lane = is_mode1 ? w_frag : 0.0f;
        const float w2_lane = is_mode1 ? 0.0f : w_frag;
        const float w1_sum = warp_reduce_sum_f32(w1_lane);
        const float w2_sum = warp_reduce_sum_f32(w2_lane);
        if (lane == 0u) {
            s_w1 += w1_sum;
            s_w2 += w2_sum;
        }
        for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
            const float sum1 = warp_reduce_sum_f32(w1_lane * y_ref[o]);
            const float sum2 = warp_reduce_sum_f32(w2_lane * y_ref[o]);
            if (lane == 0u) {
                s_y1[o] += sum1;
                s_y2[o] += sum2;
            }
        }
        for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
            const float hsum = warp_reduce_sum_f32(w_frag * my_ref_ctx[c]);
            if (lane == 0u) s_h_hist[c] += hsum;
        }
        __syncwarp();
    }

    // 3. ColdSummaryPage lookup fallback when hot hits < 3 (Review 3 P0 #1)
    uint32_t local_cold_hits = 0u;
    const uint32_t cur_cold_pages = dev_cold_page_count(view);
    if (s_hot_hits < 3u && view.cold_pages != nullptr && cur_cold_pages > 0u) {
        for (uint32_t cp_idx = 0u; cp_idx < cur_cold_pages; ++cp_idx) {
            const ColdSummaryPage& cp = view.cold_pages[cp_idx];
            const uint32_t cnt = (cp.count < COLD_PAGE_CAP) ? cp.count : COLD_PAGE_CAP;
            const uint32_t aligned_cnt = ((cnt + 31u) / 32u) * 32u;
            for (uint32_t base = 0u; base < aligned_cnt; base += K_WARP_SIZE) {
                const uint32_t cs = base + lane;
                float w_cold = 0.0f;
                bool cold_mode1 = true;
                float y_cold[D_OUT_V2]{};

                if (cs < cnt && cp.provenance[cs] == static_cast<uint8_t>(ProvenanceV2::OBSERVED)) {
                    const float g_aff = sc_geom_affinity(s_q_z, cp.z_geom[cs], nullptr, sigma);
                    if (cp.orig_node_logical_id[cs] == s_resolved_node_id || g_aff > 0.20f) {
                        float mod_l1 = 0.0f;
                        for (uint32_t m = 0u; m < D_MOD_V2; ++m) {
                            mod_l1 += fabsf(s_q_mod[m] - cp.m_snap[cs][m]);
                        }
                        const float mod_m = 1.0f - sc_clampf(mod_l1 / static_cast<float>(D_MOD_V2), 0.0f, 1.0f);
                        const float dt_c = fmaxf(0.0f, static_cast<float>(batch.batch_native_time - cp.native_time[cs]));
                        const float sal_c = sc_clampf(cp.m_snap[cs][MOD_SALIENCE], 0.0f, 1.0f);
                        const float t_dec = sc_temporal_depth_weight(dt_c, 1.0f, s_reg_tau, 6.0f, sal_c);
                        w_cold = s_reg_hist_infl * 0.85f * sc_corr_aware_factor_weight(
                            g_aff, 0.25f, mod_m, t_dec, cp.credit_weight[cs], 0u);
                        if (w_cold > 1e-4f) {
                            local_cold_hits++;
                            local_w_sum += w_cold;
                            local_w2_sum += w_cold * w_cold;
                            local_mod_sal += w_cold * sal_c;
                            if (cp.consequence_mag[cs] > local_max_ref_sal) {
                                local_max_ref_sal = cp.consequence_mag[cs];
                            }
                            local_unc += w_cold * 0.35f;

                            float ydot = 0.0f, ny1 = 0.0f, ny2 = 0.0f;
                            for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                                y_cold[o] = cp.y_outcome[cs][o];
                                ydot += y_cold[o] * s_proto_dir[o];
                                ny1 += y_cold[o] * y_cold[o];
                                ny2 += s_proto_dir[o] * s_proto_dir[o];
                            }
                            const float yn = sqrtf(ny1 * ny2);
                            const float ycos = (yn > 1e-6f) ? (ydot / yn) : 1.0f;
                            cold_mode1 = (ycos >= 0.25f);
                        } else {
                            w_cold = 0.0f;
                        }
                    }
                }

                const float wc1 = cold_mode1 ? w_cold : 0.0f;
                const float wc2 = cold_mode1 ? 0.0f : w_cold;
                const float wc1_sum = warp_reduce_sum_f32(wc1);
                const float wc2_sum = warp_reduce_sum_f32(wc2);
                if (lane == 0u) {
                    s_w1 += wc1_sum;
                    s_w2 += wc2_sum;
                }
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    const float sum1 = warp_reduce_sum_f32(wc1 * y_cold[o]);
                    const float sum2 = warp_reduce_sum_f32(wc2 * y_cold[o]);
                    if (lane == 0u) {
                        s_y1[o] += sum1;
                        s_y2[o] += sum2;
                    }
                }
                __syncwarp();
            }
        }
    }

    const float tot_w = warp_reduce_sum_f32(local_w_sum);
    const float tot_w2 = warp_reduce_sum_f32(local_w2_sum);
    const float tot_sal = warp_reduce_sum_f32(local_mod_sal);
    const float max_ref_sal = warp_reduce_max_f32(local_max_ref_sal);
    const float tot_unc = warp_reduce_sum_f32(local_unc);
    const float tot_cross = warp_reduce_sum_f32(static_cast<float>(local_cross_traj));
    const float tot_cold = warp_reduce_sum_f32(static_cast<float>(local_cold_hits));

    // Lane 0 forms canonical local+SlowManifold prior, bimodal (y_mode1, y_mode2, p_mode1),
    // and commits calibrated prob_env strictly separate from sc_exploration_priority!
    if (lane == 0u) {
        float y_local[D_OUT_V2]{};
        if (s_has_node != 0u && s_resolved_node_page != INVALID_U32 && s_resolved_node_slot < NODE_PAGE_CAP) {
            dev_node_local_predict(view.node_pages[s_resolved_node_page], s_resolved_node_slot, s_q_x, y_local);
        }
        float y_slow[D_OUT_V2]{};
        float slow_w = 0.0f;
        if (view.d_slow_manifold != nullptr) {
            sc_canon_slow_manifold_eval(*view.d_slow_manifold, s_q_x, s_q_c, y_slow);
            if (view.d_slow_manifold->step_count > 0ULL) {
                slow_w = sc_clampf(0.12f + 0.33f * view.d_slow_manifold->maturity, 0.0f, 0.45f);
            }
        }
        float y_prior[D_OUT_V2]{};
        float yp_n2 = 0.0f;
        for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
            const float v = (s_has_node != 0u)
                                ? ((1.0f - slow_w) * y_local[o] + slow_w * y_slow[o])
                                : y_slow[o];
            y_prior[o] = v;
            yp_n2 += v * v;
        }
        if (yp_n2 > 1e-10f) {
            const float inv = 1.0f / sqrtf(yp_n2);
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_prior[o] *= inv;
        }

        const float w_all = s_w1 + s_w2;
        float y_final[D_OUT_V2]{};
        float y_mode2[D_OUT_V2]{};
        float p_mode1 = 1.0f;

        if (w_all > 1e-5f) {
            float c1_w = s_w1;
            float c2_w = s_w2;
            float y_c1[D_OUT_V2]{};
            float y_c2[D_OUT_V2]{};
            if (c1_w > 1e-6f) {
                float n2 = 0.0f;
                const float inv1 = 1.0f / c1_w;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) { y_c1[o] = s_y1[o] * inv1; n2 += y_c1[o] * y_c1[o]; }
                if (n2 > 1e-10f) { const float in = 1.0f / sqrtf(n2); for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_c1[o] *= in; }
            }
            if (c2_w > 1e-6f) {
                float n2 = 0.0f;
                const float inv2 = 1.0f / c2_w;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) { y_c2[o] = s_y2[o] * inv2; n2 += y_c2[o] * y_c2[o]; }
                if (n2 > 1e-10f) { const float in = 1.0f / sqrtf(n2); for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_c2[o] *= in; }
            }
            if (c2_w > c1_w && c2_w > 1e-6f) {
                const float tw = c1_w; c1_w = c2_w; c2_w = tw;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) { const float tv = y_c1[o]; y_c1[o] = y_c2[o]; y_c2[o] = tv; }
            }
            const float gate = w_all / (0.65f + w_all);
            float yn2 = 0.0f;
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                y_final[o] = (1.0f - gate) * y_prior[o] + gate * y_c1[o];
                yn2 += y_final[o] * y_final[o];
            }
            if (yn2 > 1e-10f) {
                const float inv = 1.0f / sqrtf(yn2);
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_final[o] *= inv;
            }
            if (c2_w > 1e-5f) {
                float m2n = 0.0f;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    y_mode2[o] = (1.0f - 0.35f * gate) * y_c2[o] + (0.35f * gate) * y_prior[o];
                    m2n += y_mode2[o] * y_mode2[o];
                }
                if (m2n > 1e-10f) {
                    const float inv = 1.0f / sqrtf(m2n);
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_mode2[o] *= inv;
                }
                p_mode1 = sc_clampf(c1_w / (c1_w + c2_w), 0.50f, 0.96f);
            } else if (s_has_node != 0u && view.node_pages[s_resolved_node_page].alt_weight[s_resolved_node_slot] > 0.05f) {
                float m2n = 0.0f;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    y_mode2[o] = view.node_pages[s_resolved_node_page].y_alt[s_resolved_node_slot][o];
                    m2n += y_mode2[o] * y_mode2[o];
                }
                if (m2n > 1e-10f) {
                    const float inv = 1.0f / sqrtf(m2n);
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_mode2[o] *= inv;
                }
                p_mode1 = sc_clampf(1.0f - view.node_pages[s_resolved_node_page].alt_weight[s_resolved_node_slot], 0.52f, 0.96f);
            } else {
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_mode2[o] = y_final[o];
                p_mode1 = 1.0f;
            }
        } else {
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_final[o] = y_prior[o];
            if (s_has_node != 0u && view.node_pages[s_resolved_node_page].alt_weight[s_resolved_node_slot] > 0.05f) {
                float m2n = 0.0f;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    y_mode2[o] = view.node_pages[s_resolved_node_page].y_alt[s_resolved_node_slot][o];
                    m2n += y_mode2[o] * y_mode2[o];
                }
                if (m2n > 1e-10f) {
                    const float inv = 1.0f / sqrtf(m2n);
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_mode2[o] *= inv;
                }
                p_mode1 = sc_clampf(1.0f - view.node_pages[s_resolved_node_page].alt_weight[s_resolved_node_slot], 0.52f, 0.96f);
            } else {
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) y_mode2[o] = y_final[o];
                p_mode1 = 1.0f;
            }
        }

        const float eff_samples = (tot_w2 > 1e-8f) ? ((tot_w * tot_w) / tot_w2) : 0.0f;
        const float node_err_eff = (s_has_node != 0u) ? s_node_err : 0.45f;
        const float prob_env = sc_clampf(
            (0.25f + 0.55f * (eff_samples / (2.0f + eff_samples))) * (1.0f - 0.5f * sc_clampf(node_err_eff, 0.0f, 1.0f)),
            0.05f, 0.96f);
        const float confidence = sc_clampf(prob_env * (0.45f + 0.55f * p_mode1), 0.04f, 0.96f);
        const float mean_unc = sc_clampf(1.0f - confidence, 0.04f, 0.95f);
        const float sal_z = sc_canon_salience_zscore(max_ref_sal, view.cfg.mag_mean, view.cfg.mag_std);
        const float prio = sc_exploration_priority(
            sal_z,
            mean_unc,
            s_q_mod[MOD_SURPRISE],
            s_q_mod[MOD_SALIENCE],
            s_q_mod[MOD_HABITUATION]);
        (void)tot_sal;
        (void)tot_unc;

        // Compute genuine 2-step horizon y_horizon2 via a second sc_canon_predict_geometry_with_transition
        // step + segment-local nearest node / SlowManifoldV2 evaluation (NEVER duplicate y_final!)
        uint8_t has_h2 = 0u;
        float y_h2[D_OUT_V2]{};
        {
            const uint32_t rid = (s_item.region_id < view.region_count) ? s_item.region_id : 0u;
            const RegionV2& reg = view.regions[rid];
            float z_step1[DIM_TILE]{};
            float z_vel_h2[DIM_TILE]{};
            float z1_n2 = 0.0f;
            if (s_act_page != INVALID_U32 && s_act_slot != INVALID_U32) {
                const ActivationPage& ap = view.act_pages[s_act_page];
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    z_step1[d] = ap.z_pred_next[s_act_slot][d];
                    z1_n2 += z_step1[d] * z_step1[d];
                }
            }
            if (z1_n2 > 1e-6f) {
                if (s_traj_page != INVALID_U32 && s_traj_slot != INVALID_U32) {
                    const TrajectoryPage& tp = view.traj_pages[s_traj_page];
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) z_vel_h2[d] = tp.z_vel[s_traj_slot][d];
                } else {
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) z_vel_h2[d] = z_step1[d] - s_q_z[d];
                }

                float z_step2[DIM_TILE]{};
                sc_canon_predict_geometry_with_transition(
                    z_step1, z_vel_h2, nullptr, 0.0f,
                    s_q_carry, s_q_mod, reg.law_mix,
                    reg.phase_re, reg.phase_im, z_step2);

                float best_h2_d2 = 1e9f;
                uint32_t best_h2_p = INVALID_U32;
                uint32_t best_h2_s = INVALID_U32;
                for (uint32_t pi = 0u; pi < s_seg_page_cnt; ++pi) {
                    const uint32_t pidx = s_seg_pages[pi];
                    const NodePage& np = view.node_pages[pidx];
                    const DimGroupPage* dg_ptr = dev_find_dim_group_page(view, pidx, s_item.dim_group_id);
                    for (uint32_t ns = 0u; ns < NODE_PAGE_CAP; ++ns) {
                        const uint8_t st = np.status[ns];
                        if (st == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
                            st == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
                            st == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
                            continue;
                        }
                        const float* prec = (dg_ptr != nullptr) ? dg_ptr->diag_precision[ns] : nullptr;
                        const float* nz = (dg_ptr != nullptr) ? dg_ptr->coords[ns] : np.embed[ns];
                        const float d2 = sc_canon_multigroup_dist2(z_step2, nz, prec, nullptr, nullptr, 0u);
                        if (d2 < best_h2_d2) {
                            best_h2_d2 = d2;
                            best_h2_p = pidx;
                            best_h2_s = ns;
                        }
                    }
                }
                if (best_h2_p != INVALID_U32 && best_h2_s < NODE_PAGE_CAP &&
                    sqrtf(fmaxf(0.0f, best_h2_d2)) <= view.cfg.geom_unrepresented_thresh) {
                    dev_node_local_predict(view.node_pages[best_h2_p], best_h2_s, s_q_x, y_h2);
                    float h2_n2 = 0.0f;
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) h2_n2 += y_h2[o] * y_h2[o];
                    if (h2_n2 > 1e-8f) has_h2 = 1u;
                } else if (view.d_slow_manifold != nullptr) {
                    float x_h2[D_OBS_V2]{};
                    for (uint32_t i = 0u; i < D_OBS_V2; ++i) x_h2[i] = (i < DIM_TILE) ? z_step2[i] : s_q_x[i];
                    sc_canon_slow_manifold_eval(*view.d_slow_manifold, x_h2, s_q_c, y_h2);
                    float h2_n2 = 0.0f;
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) h2_n2 += y_h2[o] * y_h2[o];
                    if (h2_n2 > 1e-8f) has_h2 = 1u;
                }
            }
        }

        // Write leak-free outputs (NEVER reads or mutates query_act.y_outcome!)
        uint32_t stage_mask_now = STAGE_INGESTED | STAGE_GEOM_DONE | STAGE_HIST_DONE;
        if (s_act_page != INVALID_U32 && s_act_slot != INVALID_U32) {
            ActivationPage& ap = view.act_pages[s_act_page];
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) ap.y_pred[s_act_slot][o] = y_final[o];
            ap.prob_env[s_act_slot] = prob_env;
            ap.uncertainty[s_act_slot] = mean_unc;
            ap.priority[s_act_slot] = prio;
            stage_mask_now = atomicOr(&ap.stage_completed_mask[s_act_slot], STAGE_HIST_DONE) | STAGE_HIST_DONE;
        }
        if (s_traj_page != INVALID_U32 && s_traj_slot != INVALID_U32) {
            TrajectoryPage& tp = view.traj_pages[s_traj_page];
            tp.prob_env[s_traj_slot] = prob_env;
            tp.uncertainty[s_traj_slot] = mean_unc;
            tp.priority[s_traj_slot] = prio;
            for (uint32_t o = 0u; o < D_OUT_V2; ++o) tp.last_y_pred[s_traj_slot][o] = y_final[o];
            if (tot_w > 1e-5f) {
                const float inv_w = 1.0f / tot_w;
                for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                    tp.carried_ctx[s_traj_slot][c] =
                        0.80f * tp.carried_ctx[s_traj_slot][c] + 0.20f * (s_h_hist[c] * inv_w);
                }
            }
        }

        // Commit final y_final into matching PendingPrediction and mark pred_committed = 1
        if (view.d_pending_preds != nullptr && s_item.act_logical_id != 0ULL) {
            const uint32_t pp_lim = (view.d_pending_pred_count != nullptr)
                                        ? min(*view.d_pending_pred_count, view.pending_pred_cap)
                                        : view.pending_pred_cap;
            for (uint32_t pi = 0u; pi < pp_lim; ++pi) {
                PendingPrediction& pp = view.d_pending_preds[pi];
                if (pp.valid != 0u && pp.consumed == 0u && pp.pred_act_id == s_item.act_logical_id &&
                    (s_item.event_correlation_id == 0ULL || pp.event_correlation_id == s_item.event_correlation_id)) {
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) pp.y_pred[o] = y_final[o];
                    pp.prob_env = prob_env;
                    pp.uncertainty = mean_unc;
                    if (s_resolved_node_id != 0ULL) pp.target_node_id = s_resolved_node_id;
                    __threadfence();
                    pp.pred_committed = 1u;
                    break;
                }
            }
        }

        // Update ONLY the matching transaction-scoped d_readouts[slot] keyed by
        // (event_correlation_id, act_logical_id) — NEVER overwrite from speculative activations!
        if (view.d_readouts != nullptr && s_item.event_correlation_id != 0ULL && s_item.act_logical_id != 0ULL) {
            for (uint32_t rs = 0u; rs < READOUT_TABLE_CAP; ++rs) {
                BimodalReadout& ro = view.d_readouts[rs];
                if (ro.event_correlation_id == s_item.event_correlation_id &&
                    ro.act_logical_id == s_item.act_logical_id) {
                    ro.traj_logical_id = s_item.traj_logical_id;
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                        ro.y_mode1[o] = y_final[o];
                        ro.y_mode2[o] = y_mode2[o];
                        ro.y_horizon2[o] = (has_h2 != 0u) ? y_h2[o] : 0.0f;
                    }
                    ro.has_horizon2 = has_h2;
                    ro.p_mode1 = p_mode1;
                    ro.prob_env = prob_env;
                    ro.confidence = confidence;
                    ro.uncertainty = mean_unc;
                    ro.priority = prio;
                    ro.completed_stage = stage_mask_now;
                    __threadfence();
                    ro.status = READOUT_READY;
                    if (view.d_last_readout != nullptr) {
                        *view.d_last_readout = ro;
                    }
                    break;
                }
            }
        }

        // Enqueue dependent OP_FRONTIER_PROPAGATE (stage_phase=2, dep_stage_required=STAGE_HIST_DONE)
        if (s_traj_page != INVALID_U32 && s_traj_slot != INVALID_U32) {
            s_enqueue_prop = 1u;
            s_w_prop = WorkItem{};
            s_w_prop.op_type = OP_FRONTIER_PROPAGATE;
            s_w_prop.dim_group_id = s_item.dim_group_id;
            s_w_prop.segment_id = s_item.segment_id;
            s_w_prop.region_id = s_item.region_id;
            s_w_prop.traj_logical_id = s_item.traj_logical_id;
            s_w_prop.act_logical_id = s_item.act_logical_id;
            s_w_prop.node_logical_id = (s_resolved_node_id != 0ULL) ? s_resolved_node_id : s_item.node_logical_id;
            s_w_prop.dep_act_id = s_item.act_logical_id;
            s_w_prop.dep_stage_required = STAGE_HIST_DONE;
            s_w_prop.expected_traj_gen = s_item.expected_traj_gen;
            s_w_prop.stage_phase = 2u;
            s_w_prop.event_correlation_id = s_item.event_correlation_id;
            s_w_prop.ready_time = batch.batch_native_time;
            s_w_prop.expire_time = (s_item.expire_time > batch.batch_native_time)
                                       ? s_item.expire_time
                                       : (batch.batch_native_time + 20.0);
            s_w_prop.priority = prio;
            s_w_prop.prob_env = prob_env;
            s_w_prop.is_rare_protected = s_item.is_rare_protected;
            s_w_prop.horizon_step = s_item.horizon_step;
            s_w_prop.flags = WFLAG_NONE;
        }

        if (view.d_stats != nullptr) {
            if (tot_cross > 0.5f) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->cross_traj_factors_used),
                          static_cast<unsigned long long>(tot_cross + 0.5f));
            }
            if (tot_cold > 0.5f) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->cold_summary_hits),
                          static_cast<unsigned long long>(tot_cold + 0.5f));
            }
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
        }
    }
    __threadfence();
    __syncwarp();

    warp_enqueue_work_item(view, (lane == 0u && s_enqueue_prop != 0u), s_w_prop);
}

// ============================================================================
// KERNEL 4: k_cuda_frontier_propagate_and_fork
// ============================================================================
// Canonical trajectory advancement:
//   - Advances z_head/z_vel via sc_canon_predict_geometry_with_transition (using
//     learned directed Edge::delta_z!)
//   - Allocates a REAL first-class Activation in an imagined ActivationPage
//     (logical_id odd via d_next_device_logical_id, parent_act_id, provenance,
//      orig_node_logical_id, orig_geom_version, z_geom, h_carry, m_snap,
//      causal_depth, inserted into act_id_map via dev_id_insert_concurrent)
//   - Appends explicit causal_succ_ids on parent activation
//   - Schedules next work at sc_canon_next_ready_time (NEVER current time!)
//   - Enqueues recurring OP_GEOM_PREDICT_RESOLVE -> OP_HIST_ATTN_DEREF ->
//     OP_FRONTIER_PROPAGATE chain AND OP_WEAK_FORK_EVAL for BOTH ACTIVE and
//     WEAK_SPECULATIVE trajectories (delegating fork lifecycle to Kernel 4b!)
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__device__ void dev_exec_frontier_propagate_and_fork(
    const CudaDeviceArenaView& view,
    const WorkBatchHeader& batch,
    uint32_t batch_idx)
{
    if (batch_idx >= batch.item_count) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ WorkItem s_item;
    __shared__ uint32_t s_valid;
    __shared__ uint32_t s_traj_page;
    __shared__ uint32_t s_traj_slot;
    __shared__ uint32_t s_seg_pages[128];
    __shared__ uint32_t s_seg_page_cnt;
    __shared__ float    s_z_next[DIM_TILE];
    __shared__ float    s_mod_vec[D_MOD_V2];
    __shared__ uint64_t s_prev_head_id;
    __shared__ uint64_t s_prev_node_id;
    __shared__ uint32_t s_prev_depth;
    __shared__ uint8_t  s_cur_status;
    __shared__ uint8_t  s_stop_early;
    __shared__ uint8_t  s_enqueue_retro;
    __shared__ uint8_t  s_enqueue_chain;
    __shared__ uint8_t  s_enqueue_weak_eval;
    __shared__ uint8_t  s_emit_msg;
    __shared__ uint8_t  s_emit_edge_prop;
    __shared__ WorkItem s_w_geom;
    __shared__ WorkItem s_w_weak;
    __shared__ WorkItem s_w_msg;
    __shared__ WorkItem s_w_retro;
    __shared__ MorphoProposal s_edge_prop;

    const uint32_t cur_act_pages = (view.d_act_page_count != nullptr)
                                       ? min(*view.d_act_page_count, view.act_page_cap)
                                       : view.act_page_count;
    const uint32_t cur_traj_pages = (view.d_traj_page_count != nullptr)
                                        ? min(*view.d_traj_page_count, view.traj_page_cap)
                                        : view.traj_page_count;

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_valid = 0u;
        s_seg_page_cnt = 0u;
        s_prev_head_id = 0ULL;
        s_prev_node_id = s_item.node_logical_id;
        s_prev_depth = 0u;
        s_cur_status = 0u;
        s_stop_early = 0u;
        s_enqueue_retro = 0u;
        s_enqueue_chain = 0u;
        s_enqueue_weak_eval = 0u;
        s_emit_msg = 0u;
        s_emit_edge_prop = 0u;

        Handle64 th{};
        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, s_item.traj_logical_id, th) &&
            th.page_idx < cur_traj_pages && th.slot_idx < TRAJ_PAGE_CAP) {
            TrajectoryPage& tp = view.traj_pages[th.page_idx];
            if (tp.generation[th.slot_idx] == th.generation &&
                (s_item.expected_traj_gen == 0u || s_item.expected_traj_gen == tp.generation[th.slot_idx])) {
                if (tp.status[th.slot_idx] == static_cast<uint8_t>(TrajectoryStatusV2::INTERRUPTED)) {
                    dev_atomic_set_u8(tp.status, th.slot_idx, static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE));
                }
                const uint8_t st = tp.status[th.slot_idx];
                if (st == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) ||
                    st == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) {
                    s_valid = 1u;
                    s_traj_page = th.page_idx;
                    s_traj_slot = th.slot_idx;
                    s_cur_status = st;
                    s_prev_head_id = tp.head_act_id[th.slot_idx];
                    Handle64 pah{};
                    if (s_prev_head_id != 0ULL &&
                        dev_id_lookup(view.act_id_map, view.act_id_mask, s_prev_head_id, pah) &&
                        pah.page_idx < cur_act_pages && pah.slot_idx < ACT_PAGE_CAP) {
                        const ActivationPage& pap = view.act_pages[pah.page_idx];
                        if (pap.generation[pah.slot_idx] == pah.generation) {
                            s_prev_depth = pap.causal_depth[pah.slot_idx];
                            if (pap.orig_node_logical_id[pah.slot_idx] != 0ULL) {
                                s_prev_node_id = pap.orig_node_logical_id[pah.slot_idx];
                            }
                        }
                    }
                    if (view.segment_count > 0u) {
                        s_seg_page_cnt = dev_gather_seg_and_neighbor_pages<128u>(
                            view, tp.primary_segment_id[th.slot_idx], s_seg_pages);
                    }
                }
            }
        }
    }
    __syncwarp();
    if (s_valid == 0u) return;

    // 1. Warp-parallel directed Edge::delta_z lookup for sc_canon_predict_geometry_with_transition
    uint32_t edge_ep = INVALID_U32;
    uint32_t edge_es = INVALID_U32;
    float edge_w = 0.0f;
    warp_find_best_outgoing_edge(
        view, s_prev_node_id,
        (s_cur_status == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)),
        lane, edge_ep, edge_es, edge_w);

    if (lane == 0u) {
        TrajectoryPage& tp = view.traj_pages[s_traj_page];
        const uint32_t ts = s_traj_slot;
        const uint32_t rid = (tp.primary_region_id[ts] < view.region_count) ? tp.primary_region_id[ts] : 0u;
        const RegionV2& reg = view.regions[rid];

        for (uint32_t m = 0u; m < D_MOD_V2; ++m) {
            s_mod_vec[m] = 0.5f * (reg.mod_local[m] + tp.mod_summary[ts][m]) * view.cfg.global_mod_override;
        }

        const float* edge_dz = (edge_ep != INVALID_U32 && edge_es != INVALID_U32)
                                   ? view.edge_pages[edge_ep].delta_z[edge_es]
                                   : nullptr;
        sc_canon_predict_geometry_with_transition(
            tp.z_head[ts], tp.z_vel[ts], edge_dz, edge_w,
            tp.carried_ctx[ts], s_mod_vec, reg.law_mix,
            reg.phase_re, reg.phase_im, s_z_next);

        for (uint32_t d = 0u; d < DIM_TILE; ++d) {
            tp.z_vel[ts][d] = 0.70f * tp.z_vel[ts][d] + 0.30f * (s_z_next[d] - tp.z_head[ts][d]);
            tp.z_head[ts][d] = s_z_next[d];
        }
        for (uint32_t d = 0u; d < D_CARRY_V2; ++d) {
            const float target_c = 0.55f * reg.ambient_state[d] + 0.45f * s_z_next[d % DIM_TILE];
            tp.carried_ctx[ts][d] = 0.82f * tp.carried_ctx[ts][d] + 0.18f * target_c;
        }

        const double next_t = sc_canon_next_ready_time(batch.batch_native_time, reg.cadence_rate, tp.cadence_scale[ts]);
        tp.next_ready_time[ts] = next_t;
        tp.last_active_time[ts] = batch.batch_native_time;

        const float conf = tp.prob_env[ts] * (1.0f - tp.uncertainty[ts]);
        if (conf < 0.12f) {
            dev_atomic_set_u8(tp.status, ts, static_cast<uint8_t>(TrajectoryStatusV2::DEAD_END));
            s_stop_early = 1u;
            const uint32_t freeze = view.cfg.global_freeze_mask | reg.freeze_mask;
            if (tp.cumulative_surprise[ts] > view.cfg.retro_error_thresh &&
                (freeze & FREEZE_RETRO_CREDIT) == 0u) {
                s_enqueue_retro = 1u;
                s_w_retro = WorkItem{};
                s_w_retro.op_type = OP_RETRO_CAUSAL_TRAVERSE;
                s_w_retro.dim_group_id = s_item.dim_group_id;
                s_w_retro.segment_id = tp.primary_segment_id[ts];
                s_w_retro.region_id = rid;
                s_w_retro.traj_logical_id = tp.logical_id[ts];
                s_w_retro.act_logical_id = tp.head_act_id[ts];
                s_w_retro.expected_traj_gen = tp.generation[ts];
                s_w_retro.ready_time = batch.batch_native_time;
                s_w_retro.expire_time = batch.batch_native_time + 25.0;
                s_w_retro.priority = sc_clampf(tp.priority[ts] + 0.15f, 0.1f, 1.0f);
                s_w_retro.prob_env = tp.prob_env[ts];
                s_w_retro.is_rare_protected = s_item.is_rare_protected;
                s_w_retro.flags = WFLAG_RETRO_CONTRA;
            }
        } else {
            uint32_t dyn_budget = tp.max_horizon_budget[ts];
            if (dyn_budget == 0u) dyn_budget = 3u;
            if (tp.expected_info_gain[ts] > 0.55f && conf > 0.55f && dyn_budget < view.max_horizon_cap) {
                dyn_budget++;
            } else if (conf < 0.25f && dyn_budget > 2u) {
                dyn_budget--;
            }
            const float scaled = fmaxf(1.0f, static_cast<float>(dyn_budget) * view.cfg.branch_budget_scale);
            dyn_budget = min(static_cast<uint32_t>(scaled), view.max_horizon_cap);
            tp.max_horizon_budget[ts] = dyn_budget;

            if (s_item.horizon_step >= dyn_budget || tp.horizon_depth[ts] >= dyn_budget ||
                tp.energy[ts] < view.cfg.weak_fork_expire_thresh) {
                s_stop_early = 1u;
                // Let k_cuda_weak_fork_eval cleanly transition exhausted/low-energy WEAK_SPECULATIVE -> DORMANT/EXPIRED
                if (s_cur_status == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) {
                    s_enqueue_weak_eval = 1u;
                    s_w_weak = WorkItem{};
                    s_w_weak.op_type = OP_WEAK_FORK_EVAL;
                    s_w_weak.dim_group_id = s_item.dim_group_id;
                    s_w_weak.segment_id = tp.primary_segment_id[ts];
                    s_w_weak.region_id = rid;
                    s_w_weak.traj_logical_id = tp.logical_id[ts];
                    s_w_weak.act_logical_id = tp.head_act_id[ts];
                    s_w_weak.node_logical_id = s_prev_node_id;
                    s_w_weak.dep_act_id = tp.head_act_id[ts];
                    s_w_weak.expected_traj_gen = tp.generation[ts];
                    s_w_weak.stage_phase = 3u;
                    s_w_weak.ready_time = next_t;
                    s_w_weak.expire_time = next_t + 20.0;
                    s_w_weak.priority = sc_clampf(tp.priority[ts] * 0.85f, 0.05f, 0.95f);
                    s_w_weak.prob_env = tp.prob_env[ts];
                    s_w_weak.horizon_step = static_cast<uint8_t>(tp.horizon_depth[ts]);
                }
            }
        }
    }
    __syncwarp();

    if (s_stop_early != 0u) {
        if (lane == 0u && s_item.act_logical_id != 0ULL) {
            Handle64 ah_done{};
            if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, ah_done) &&
                ah_done.page_idx < cur_act_pages && ah_done.slot_idx < ACT_PAGE_CAP) {
                ActivationPage& ap_done = view.act_pages[ah_done.page_idx];
                if (ap_done.generation[ah_done.slot_idx] == ah_done.generation) {
                    atomicOr(&ap_done.stage_completed_mask[ah_done.slot_idx], STAGE_PROP_DONE);
                }
            }
        }
        const bool want_r = (lane == 0u && s_enqueue_retro != 0u);
        const bool want_w = (lane == 1u && s_enqueue_weak_eval != 0u);
        const WorkItem to_push = (lane == 1u) ? s_w_weak : s_w_retro;
        warp_enqueue_work_item(view, want_r || want_w, to_push);
        if (lane == 0u && view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
        }
        return;
    }

    // 2. Warp-parallel nearest local node resolution at s_z_next across segment-owned NodePages
    float loc_min_d2 = 1e9f;
    uint64_t loc_nid = 0ULL;
    uint32_t loc_np = INVALID_U32;
    uint32_t loc_ns = INVALID_U32;

    for (uint32_t pi = 0u; pi < s_seg_page_cnt; ++pi) {
        const uint32_t page_idx = s_seg_pages[pi];
        const NodePage& np = view.node_pages[page_idx];
        const DimGroupPage* dg_ptr = dev_find_dim_group_page(view, page_idx, s_item.dim_group_id);
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t slot = pass * K_WARP_SIZE + lane;
            if (slot >= NODE_PAGE_CAP) continue;
            const uint8_t nst = np.status[slot];
            if (nst == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
                nst == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
                nst == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
                continue;
            }
            const float* prec = (dg_ptr != nullptr) ? dg_ptr->diag_precision[slot] : nullptr;
            const float* z_node = (dg_ptr != nullptr && s_item.dim_group_id > 0u)
                                      ? dg_ptr->coords[slot]
                                      : np.embed[slot];
            const float d2 = sc_canon_multigroup_dist2(s_z_next, z_node, prec, nullptr, nullptr, 0u);
            if (d2 < loc_min_d2) {
                loc_min_d2 = d2;
                loc_nid = np.logical_id[slot];
                loc_np = page_idx;
                loc_ns = slot;
            }
        }
    }
    float best_d2 = 1e9f;
    uint32_t win_lane = 0u;
    warp_argmin_f32(loc_min_d2, lane, best_d2, win_lane);
    const uint32_t b_lo = static_cast<uint32_t>(loc_nid & 0xFFFFFFFFULL);
    const uint32_t b_hi = static_cast<uint32_t>(loc_nid >> 32);
    const uint64_t best_node_id =
        static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, b_lo, win_lane)) |
        (static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, b_hi, win_lane)) << 32);
    const uint32_t best_np = __shfl_sync(0xFFFFFFFFu, loc_np, win_lane);
    const uint32_t best_ns = __shfl_sync(0xFFFFFFFFu, loc_ns, win_lane);
    (void)best_d2;

    // 3. Allocate a real first-class Activation in imagined ActivationPage, link causal_succ_ids,
    //    and enqueue recurring chain + OP_WEAK_FORK_EVAL!
    if (lane == 0u) {
        TrajectoryPage& tp = view.traj_pages[s_traj_page];
        const uint32_t ts = s_traj_slot;
        const uint32_t rid = (tp.primary_region_id[ts] < view.region_count) ? tp.primary_region_id[ts] : 0u;
        const RegionV2& reg = view.regions[rid];
        const double next_t = tp.next_ready_time[ts];
        const double dt_step = next_t - batch.batch_native_time;

        uint32_t apidx = INVALID_U32;
        uint32_t asidx = INVALID_U32;
        uint64_t new_act_id = 0ULL;
        const uint64_t resolved_nid = (best_node_id != 0ULL) ? best_node_id : s_prev_node_id;

        if (dev_alloc_act_slot(view, 1u, apidx, asidx)) {
            new_act_id = dev_alloc_odd_logical_id(view);
            if (new_act_id != 0ULL) {
                ActivationPage& ap = view.act_pages[apidx];
                ap.logical_id[asidx] = new_act_id;
                ap.stage_completed_mask[asidx] = STAGE_INGESTED;
                ap.traj_logical_id[asidx] = tp.logical_id[ts];
                ap.parent_act_id[asidx] = s_prev_head_id;
                ap.alt_parent_act_id[asidx] = 0ULL;
                ap.orig_node_logical_id[asidx] = resolved_nid;
                ap.orig_geom_version[asidx] = view.current_geom_version;
                ap.segment_id[asidx] = tp.primary_segment_id[ts];
                ap.law_version[asidx] = view.current_law_version;
                ap.causal_depth[asidx] = s_prev_depth + 1u;
                ap.native_time[asidx] = batch.batch_native_time;
                ap.provenance[asidx] = (s_cur_status == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE))
                                           ? static_cast<uint8_t>(ProvenanceV2::WEAK_SPECULATIVE)
                                           : static_cast<uint8_t>(ProvenanceV2::IMAGINED_FUTURE);
                ap.flags[asidx] = 0u;
                ap.energy[asidx] = tp.energy[ts];
                ap.phase_re[asidx] = reg.phase_re;
                ap.phase_im[asidx] = reg.phase_im;
                ap.prob_env[asidx] = tp.prob_env[ts];
                ap.uncertainty[asidx] = tp.uncertainty[ts];
                ap.priority[asidx] = tp.priority[ts];
                ap.credit_weight[asidx] = 1.0f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) ap.z_geom[asidx][d] = s_z_next[d];
                for (uint32_t c = 0u; c < D_CARRY_V2; ++c) ap.h_carry[asidx][c] = tp.carried_ctx[ts][c];
                for (uint32_t m = 0u; m < D_MOD_V2; ++m) ap.m_snap[asidx][m] = s_mod_vec[m];
                if (best_np != INVALID_U32 && best_ns < NODE_PAGE_CAP) {
                    const NodePage& bnp = view.node_pages[best_np];
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                        ap.y_pred[asidx][o] = bnp.y_proto[best_ns][o];
                        tp.last_y_pred[ts][o] = bnp.y_proto[best_ns][o];
                    }
                }
                __threadfence();

                Handle64 ah_new{new_act_id, apidx, asidx, ap.generation[asidx], 0u};
                if (dev_id_insert_concurrent(view.act_id_map, view.act_id_mask, ah_new)) {
                    dev_append_causal_succ(view, s_prev_head_id, new_act_id);
                    tp.head_act_id[ts] = new_act_id;
                } else {
                    ap.logical_id[asidx] = 0ULL;
                    new_act_id = 0ULL;
                }
            } else {
                view.act_pages[apidx].logical_id[asidx] = 0ULL;
            }
        }

        tp.length[ts] += 1u;
        tp.horizon_depth[ts] += 1u;

        // Propose directed A->B edge if node transition occurred (never for weak forks!)
        const uint32_t freeze = view.cfg.global_freeze_mask | reg.freeze_mask;
        if (best_node_id != 0ULL && s_prev_node_id != 0ULL && best_node_id != s_prev_node_id &&
            (freeze & FREEZE_EDGES) == 0u && (freeze & FREEZE_MORPHO_TOPO) == 0u) {
            bool has_edge = false;
            for (uint32_t ep_idx = 0u; ep_idx < view.edge_page_count && !has_edge; ++ep_idx) {
                const EdgePage& ep = view.edge_pages[ep_idx];
                for (uint32_t es = 0u; es < EDGE_PAGE_CAP; ++es) {
                    if (ep.active[es] != 0u && ep.src_node_id[es] == s_prev_node_id &&
                        ep.dst_node_id[es] == best_node_id) {
                        has_edge = true;
                        break;
                    }
                }
            }
            if (!has_edge) {
                s_emit_edge_prop = 1u;
                s_edge_prop = MorphoProposal{};
                s_edge_prop.kind = MORPHO_SPAWN_EDGE;
                s_edge_prop.segment_id = tp.primary_segment_id[ts];
                s_edge_prop.region_id = rid;
                s_edge_prop.primary_node_id = s_prev_node_id;
                s_edge_prop.secondary_node_id = best_node_id;
                s_edge_prop.trigger_act_id = (new_act_id != 0ULL) ? new_act_id : tp.head_act_id[ts];
                s_edge_prop.score = tp.prob_env[ts];
            }
        }

        const uint64_t head_aid = (new_act_id != 0ULL) ? new_act_id : tp.head_act_id[ts];
        const float conf = tp.prob_env[ts] * (1.0f - tp.uncertainty[ts]);
        const uint8_t rare_flag = (tp.priority[ts] >= 0.72f) ? 1u : s_item.is_rare_protected;

        // Mark STAGE_PROP_DONE on the triggering activation
        if (s_item.act_logical_id != 0ULL) {
            Handle64 ah_done{};
            if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, ah_done) &&
                ah_done.page_idx < cur_act_pages && ah_done.slot_idx < ACT_PAGE_CAP) {
                ActivationPage& ap_done = view.act_pages[ah_done.page_idx];
                if (ap_done.generation[ah_done.slot_idx] == ah_done.generation) {
                    atomicOr(&ap_done.stage_completed_mask[ah_done.slot_idx], STAGE_PROP_DONE);
                }
            }
        }

        // Enqueue next-step OP_GEOM_PREDICT_RESOLVE at sc_canon_next_ready_time
        // (staged chain OP_GEOM -> OP_HIST_ATTN -> OP_FRONTIER_PROPAGATE advances via dep_stage_required;
        // speculative imagined heads use event_correlation_id=0 so they never overwrite sensory d_readouts!)
        if (tp.horizon_depth[ts] < tp.max_horizon_budget[ts] && conf >= 0.22f) {
            s_enqueue_chain = 1u;

            s_w_geom = WorkItem{};
            s_w_geom.op_type = OP_GEOM_PREDICT_RESOLVE;
            s_w_geom.dim_group_id = s_item.dim_group_id;
            s_w_geom.segment_id = tp.primary_segment_id[ts];
            s_w_geom.region_id = rid;
            s_w_geom.traj_logical_id = tp.logical_id[ts];
            s_w_geom.act_logical_id = head_aid;
            s_w_geom.node_logical_id = resolved_nid;
            s_w_geom.dep_act_id = head_aid;
            s_w_geom.dep_stage_required = STAGE_INGESTED;
            s_w_geom.expected_traj_gen = tp.generation[ts];
            s_w_geom.stage_phase = 0u;
            s_w_geom.event_correlation_id = 0ULL;
            s_w_geom.ready_time = next_t;
            s_w_geom.expire_time = next_t + 8.0 * dt_step;
            s_w_geom.priority = tp.priority[ts];
            s_w_geom.prob_env = tp.prob_env[ts];
            s_w_geom.is_rare_protected = rare_flag;
            s_w_geom.horizon_step = static_cast<uint8_t>(tp.horizon_depth[ts]);
        }

        // Enqueue OP_WEAK_FORK_EVAL for BOTH ACTIVE and WEAK_SPECULATIVE trajectories!
        const bool want_active_fork =
            (s_cur_status == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE)) &&
            (tp.uncertainty[ts] > 0.35f) &&
            (tp.fork_children_count[ts] < view.max_weak_forks_per_traj) &&
            (tp.horizon_depth[ts] < tp.max_horizon_budget[ts]);
        const bool want_weak_eval =
            (s_cur_status == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE));

        if (want_active_fork || want_weak_eval) {
            s_enqueue_weak_eval = 1u;
            s_w_weak = WorkItem{};
            s_w_weak.op_type = OP_WEAK_FORK_EVAL;
            s_w_weak.dim_group_id = s_item.dim_group_id;
            s_w_weak.segment_id = tp.primary_segment_id[ts];
            s_w_weak.region_id = rid;
            s_w_weak.traj_logical_id = tp.logical_id[ts];
            s_w_weak.act_logical_id = head_aid;
            s_w_weak.node_logical_id = resolved_nid;
            s_w_weak.dep_act_id = head_aid;
            s_w_weak.expected_traj_gen = tp.generation[ts];
            s_w_weak.stage_phase = 3u;
            s_w_weak.ready_time = next_t;
            s_w_weak.expire_time = next_t + 10.0 * dt_step;
            s_w_weak.priority = sc_clampf(tp.priority[ts] * 0.85f, 0.05f, 0.95f);
            s_w_weak.prob_env = tp.prob_env[ts];
            s_w_weak.is_rare_protected = (tp.priority[ts] >= 0.72f) ? 1u : 0u;
            s_w_weak.horizon_step = static_cast<uint8_t>(tp.horizon_depth[ts]);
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
            if (best_nseg != s_item.segment_id && best_dot > 0.65f && view.d_seg_msg_count != nullptr) {
                const uint32_t m_idx = atomicAdd(view.d_seg_msg_count, 1u);
                if (m_idx < view.seg_message_cap) {
                    SegmentMessageV2& msg = view.seg_messages[m_idx];
                    msg.valid = 2u;
                    msg.src_seg = s_item.segment_id;
                    msg.dst_seg = best_nseg;
                    msg.src_act_id = head_aid;
                    msg.target_traj_id = tp.logical_id[ts];
                    msg.delivery_time = next_t;
                    msg.weight = best_dot * tp.energy[ts];
                    msg.priority = tp.priority[ts];
                    msg.phase_re = reg.phase_re;
                    msg.phase_im = reg.phase_im;
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) msg.z_hint[d] = tp.z_head[ts][d];
                    for (uint32_t c = 0u; c < D_CARRY_V2; ++c) msg.payload[c] = tp.carried_ctx[ts][c];

                    s_emit_msg = 1u;
                    s_w_msg = WorkItem{};
                    s_w_msg.op_type = OP_SEGMENT_MSG_DELIVER;
                    s_w_msg.dim_group_id = s_item.dim_group_id;
                    s_w_msg.segment_id = best_nseg;
                    s_w_msg.region_id = s_item.region_id;
                    s_w_msg.traj_logical_id = msg.target_traj_id;
                    s_w_msg.act_logical_id = static_cast<uint64_t>(m_idx);
                    s_w_msg.expected_traj_gen = tp.generation[ts];
                    s_w_msg.ready_time = msg.delivery_time;
                    s_w_msg.expire_time = msg.delivery_time + 20.0;
                    s_w_msg.priority = sc_clampf(msg.priority, 0.1f, 1.0f);
                    s_w_msg.prob_env = 0.5f;
                    s_w_msg.flags = WFLAG_EXACT_MSG_IDX;

                    if (view.d_stats != nullptr) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->seg_msgs_sent), 1ULL);
                    }
                } else if (view.d_stats != nullptr) {
                    atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->seg_msgs_dropped), 1ULL);
                }
            }
        }
    }
    __threadfence();
    __syncwarp();

    warp_enqueue_proposal(view, (lane == 0u && s_emit_edge_prop != 0u), s_edge_prop);

    // Enqueue successor items on-device across lanes 0..2
    const bool want_item =
        (lane == 0u && s_enqueue_chain != 0u) ||
        (lane == 1u && s_enqueue_weak_eval != 0u) ||
        (lane == 2u && s_emit_msg != 0u);
    const WorkItem to_push = (lane == 0u) ? s_w_geom :
                             (lane == 1u) ? s_w_weak : s_w_msg;
    warp_enqueue_work_item(view, want_item, to_push);

    if (lane == 0u && view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
    }
}

// ============================================================================
// KERNEL 4b: k_cuda_weak_fork_eval (Dedicated Kernel — NOT merged into propagation!)
// ============================================================================
// Evaluates weak fork spawning (real WEAK_SPECULATIVE Trajectory records, NEVER
// MORPHO_SPAWN_EDGE!), DAG-valid convergence (allocates a NEW convergence
// Activation with parent_act_id = head_A and alt_parent_act_id = head_B, both
// strictly earlier, and links causal_succ_ids on BOTH parents), and canonical
// lifecycle transitions via sc_canon_eval_weak_fork_decision:
//   - Promotion -> ACTIVE + enqueue normal continuation
//   - Terminal horizon -> DORMANT (NOT DEAD_END!)
//   - Expiration -> EXPIRED without repeating decay at identical timestamp
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__device__ void dev_exec_weak_fork_eval(
    const CudaDeviceArenaView& view,
    const WorkBatchHeader& batch,
    uint32_t batch_idx)
{
    if (batch_idx >= batch.item_count) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ WorkItem s_item;
    __shared__ uint8_t  s_enqueue_next;
    __shared__ WorkItem s_next_work;

    const uint32_t cur_act_pages = (view.d_act_page_count != nullptr)
                                       ? min(*view.d_act_page_count, view.act_page_cap)
                                       : view.act_page_count;
    const uint32_t cur_traj_pages = (view.d_traj_page_count != nullptr)
                                        ? min(*view.d_traj_page_count, view.traj_page_cap)
                                        : view.traj_page_count;

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_enqueue_next = 0u;

        Handle64 th{};
        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, s_item.traj_logical_id, th) &&
            th.page_idx < cur_traj_pages && th.slot_idx < TRAJ_PAGE_CAP) {
            TrajectoryPage& tp = view.traj_pages[th.page_idx];
            const uint32_t ts = th.slot_idx;
            if (tp.generation[ts] == th.generation &&
                (s_item.expected_traj_gen == 0u || s_item.expected_traj_gen == tp.generation[ts])) {
                const uint32_t rid = (tp.primary_region_id[ts] < view.region_count) ? tp.primary_region_id[ts] : 0u;
                const RegionV2& reg = view.regions[rid];
                const uint8_t cur_st = tp.status[ts];

                if (cur_st == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE)) {
                    // Spawn a real WEAK_SPECULATIVE trajectory (NEVER MORPHO_SPAWN_EDGE!)
                    if (tp.fork_children_count[ts] < view.max_weak_forks_per_traj &&
                        view.d_traj_alloc_cursor != nullptr &&
                        view.d_next_device_logical_id != nullptr) {
                        uint32_t fp = 0u;
                        uint32_t fs = 0u;
                        if (dev_alloc_traj_slot(view, fp, fs)) {
                            const uint64_t fork_id = dev_alloc_odd_logical_id(view);
                            TrajectoryPage& ftp = view.traj_pages[fp];
                            if (fork_id != 0ULL) {
                                ftp.logical_id[fs] = fork_id;
                                ftp.root_act_id[fs] = tp.root_act_id[ts];
                                ftp.head_act_id[fs] = tp.head_act_id[ts];
                                ftp.branched_from_act_id[fs] = tp.head_act_id[ts];
                                ftp.parent_traj_id[fs] = tp.logical_id[ts];
                                ftp.converged_into_traj_id[fs] = 0ULL;
                                ftp.primary_region_id[fs] = rid;
                                ftp.primary_segment_id[fs] = tp.primary_segment_id[ts];
                                ftp.length[fs] = tp.length[ts];
                                ftp.horizon_depth[fs] = 0u;
                                ftp.max_horizon_budget[fs] = max(2u, min(view.max_horizon_cap, tp.max_horizon_budget[ts]));
                                ftp.revision_count[fs] = 0u;
                                ftp.fork_children_count[fs] = 0u;
                                ftp.created_time[fs] = batch.batch_native_time;
                                ftp.last_active_time[fs] = batch.batch_native_time;
                                ftp.prob_env[fs] = sc_clampf(tp.prob_env[ts] * 0.45f, 0.05f, 0.65f);
                                ftp.energy[fs] = view.cfg.weak_fork_energy;
                                ftp.cadence_scale[fs] = view.cfg.weak_fork_cadence;
                                ftp.priority[fs] = sc_clampf(tp.priority[ts] * 0.65f, 0.02f, 0.90f);
                                ftp.eligibility[fs] = tp.eligibility[ts] * 0.8f;
                                ftp.temporal_tau[fs] = tp.temporal_tau[ts];
                                ftp.depth_lambda[fs] = tp.depth_lambda[ts];
                                ftp.uncertainty[fs] = sc_clampf(tp.uncertainty[ts] + 0.10f, 0.05f, 0.98f);
                                ftp.expected_info_gain[fs] = sc_clampf(0.35f + 0.45f * ftp.uncertainty[fs], 0.0f, 1.0f);
                                ftp.next_ready_time[fs] = sc_canon_next_ready_time(
                                    batch.batch_native_time, reg.cadence_rate, ftp.cadence_scale[fs]);

                                const uint64_t h = static_cast<uint64_t>(
                                    dev_hash64(fork_id ^ tp.logical_id[ts] ^ static_cast<uint64_t>(s_item.horizon_step)));
                                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                                    const float sgn = ((h >> (d & 31u)) & 1ULL) ? 0.16f : -0.16f;
                                    ftp.z_head[fs][d] = tp.z_head[ts][d];
                                    ftp.z_vel[fs][d] = 0.5f * tp.z_vel[ts][d] + sgn;
                                }
                                for (uint32_t c = 0u; c < D_CARRY_V2; ++c) ftp.carried_ctx[fs][c] = tp.carried_ctx[ts][c];
                                for (uint32_t m = 0u; m < D_MOD_V2; ++m) ftp.mod_summary[fs][m] = tp.mod_summary[ts][m];
                                for (uint32_t o = 0u; o < D_OUT_V2; ++o) ftp.last_y_pred[fs][o] = tp.last_y_pred[ts][o];
                                __threadfence();

                                Handle64 fh{fork_id, fp, fs, ftp.generation[fs], 0u};
                                if (dev_id_insert_concurrent(view.traj_id_map, view.traj_id_mask, fh)) {
                                    tp.fork_children_count[ts] += 1u;
                                    s_enqueue_next = 1u;
                                    s_next_work = WorkItem{};
                                    s_next_work.op_type = OP_FRONTIER_PROPAGATE;
                                    s_next_work.dim_group_id = s_item.dim_group_id;
                                    s_next_work.segment_id = ftp.primary_segment_id[fs];
                                    s_next_work.region_id = rid;
                                    s_next_work.traj_logical_id = fork_id;
                                    s_next_work.act_logical_id = ftp.head_act_id[fs];
                                    s_next_work.node_logical_id = s_item.node_logical_id;
                                    s_next_work.dep_act_id = ftp.head_act_id[fs];
                                    s_next_work.expected_traj_gen = ftp.generation[fs];
                                    s_next_work.stage_phase = 2u;
                                    s_next_work.ready_time = ftp.next_ready_time[fs];
                                    s_next_work.expire_time = ftp.next_ready_time[fs] + 40.0;
                                    s_next_work.priority = ftp.priority[fs];
                                    s_next_work.prob_env = ftp.prob_env[fs];
                                    s_next_work.is_rare_protected = (ftp.priority[fs] >= 0.72f) ? 1u : 0u;
                                    if (view.d_stats != nullptr) {
                                        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->weak_forks_spawned), 1ULL);
                                    }
                                } else {
                                    ftp.logical_id[fs] = 0ULL;
                                    dev_atomic_set_u8(ftp.status, fs, static_cast<uint8_t>(TrajectoryStatusV2::EMPTY));
                                }
                            } else {
                                ftp.logical_id[fs] = 0ULL;
                                dev_atomic_set_u8(ftp.status, fs, static_cast<uint8_t>(TrajectoryStatusV2::EMPTY));
                            }
                        }
                    }
                } else if (cur_st == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) {
                    // Prevent repeating decay at identical timestamp!
                    if (batch.batch_native_time > tp.last_active_time[ts] + 1e-9) {
                        tp.energy[ts] = sc_clampf(
                            tp.energy[ts] * 0.90f + 0.08f * tp.expected_info_gain[ts], 0.0f, 1.0f);
                        tp.last_active_time[ts] = batch.batch_native_time;
                    }

                    // 1. Check DAG-valid convergence with parent trajectory
                    bool did_converge = false;
                    Handle64 pth{};
                    if (tp.parent_traj_id[ts] != 0ULL && tp.horizon_depth[ts] >= 1u &&
                        dev_id_lookup(view.traj_id_map, view.traj_id_mask, tp.parent_traj_id[ts], pth) &&
                        pth.page_idx < cur_traj_pages && pth.slot_idx < TRAJ_PAGE_CAP) {
                        TrajectoryPage& ptp = view.traj_pages[pth.page_idx];
                        const uint32_t ps = pth.slot_idx;
                        if (ptp.generation[ps] == pth.generation &&
                            ptp.status[ps] == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE)) {
                            const float aff = sc_geom_affinity(
                                tp.z_head[ts], ptp.z_head[ps], nullptr, view.cfg.spatial_sigma);
                            if (aff > 0.78f) {
                                // Integrate contexts & calibrated probabilities onto parent trajectory
                                const float w_conv = sc_clampf(
                                    tp.prob_env[ts] * (0.5f + 0.5f * tp.energy[ts]), 0.05f, 0.45f);
                                for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                                    ptp.carried_ctx[ps][c] =
                                        (1.0f - w_conv) * ptp.carried_ctx[ps][c] + w_conv * tp.carried_ctx[ts][c];
                                }
                                float yn2 = 0.0f;
                                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                                    ptp.last_y_pred[ps][o] =
                                        (1.0f - w_conv) * ptp.last_y_pred[ps][o] + w_conv * tp.last_y_pred[ts][o];
                                    yn2 += ptp.last_y_pred[ps][o] * ptp.last_y_pred[ps][o];
                                }
                                if (yn2 > 1e-10f) {
                                    const float inv = 1.0f / sqrtf(yn2);
                                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) ptp.last_y_pred[ps][o] *= inv;
                                }
                                ptp.prob_env[ps] = sc_clampf(
                                    ptp.prob_env[ps] + 0.25f * w_conv * tp.prob_env[ts], 0.01f, 0.99f);
                                ptp.uncertainty[ps] = sc_clampf(
                                    ptp.uncertainty[ps] * (1.0f - 0.20f * w_conv), 0.02f, 1.0f);

                                // Allocate NEW convergence Activation (NEVER mutate existing head's alt_parent!)
                                const uint64_t head_A = ptp.head_act_id[ps];
                                const uint64_t head_B = tp.head_act_id[ts];
                                uint32_t cp = INVALID_U32;
                                uint32_t cs = INVALID_U32;
                                if (head_A != 0ULL && dev_alloc_act_slot(view, 1u, cp, cs)) {
                                    const uint64_t conv_act_id = dev_alloc_odd_logical_id(view);
                                    if (conv_act_id != 0ULL) {
                                        uint32_t depth_A = 0u, depth_B = 0u;
                                        uint64_t node_A = 0ULL;
                                        Handle64 ha{}, hb{};
                                        if (dev_id_lookup(view.act_id_map, view.act_id_mask, head_A, ha) &&
                                            ha.page_idx < cur_act_pages && ha.slot_idx < ACT_PAGE_CAP) {
                                            depth_A = view.act_pages[ha.page_idx].causal_depth[ha.slot_idx];
                                            node_A = view.act_pages[ha.page_idx].orig_node_logical_id[ha.slot_idx];
                                        }
                                        if (head_B != 0ULL && head_B != head_A &&
                                            dev_id_lookup(view.act_id_map, view.act_id_mask, head_B, hb) &&
                                            hb.page_idx < cur_act_pages && hb.slot_idx < ACT_PAGE_CAP) {
                                            depth_B = view.act_pages[hb.page_idx].causal_depth[hb.slot_idx];
                                        }

                                        ActivationPage& cap = view.act_pages[cp];
                                        cap.logical_id[cs] = conv_act_id;
                                        cap.traj_logical_id[cs] = ptp.logical_id[ps];
                                        cap.parent_act_id[cs] = head_A;
                                        cap.alt_parent_act_id[cs] = (head_B != 0ULL && head_B != head_A) ? head_B : 0ULL;
                                        cap.orig_node_logical_id[cs] = node_A;
                                        cap.orig_geom_version[cs] = view.current_geom_version;
                                        cap.segment_id[cs] = ptp.primary_segment_id[ps];
                                        cap.law_version[cs] = view.current_law_version;
                                        cap.causal_depth[cs] = max(depth_A, depth_B) + 1u;
                                        cap.native_time[cs] = batch.batch_native_time;
                                        cap.provenance[cs] = static_cast<uint8_t>(ProvenanceV2::IMAGINED_FUTURE);
                                        cap.flags[cs] = 0u;
                                        cap.energy[cs] = ptp.energy[ps];
                                        cap.phase_re[cs] = reg.phase_re;
                                        cap.phase_im[cs] = reg.phase_im;
                                        cap.prob_env[cs] = ptp.prob_env[ps];
                                        cap.uncertainty[cs] = ptp.uncertainty[ps];
                                        cap.priority[cs] = ptp.priority[ps];
                                        cap.credit_weight[cs] = 1.0f;
                                        for (uint32_t d = 0u; d < DIM_TILE; ++d) cap.z_geom[cs][d] = ptp.z_head[ps][d];
                                        for (uint32_t c = 0u; c < D_CARRY_V2; ++c) cap.h_carry[cs][c] = ptp.carried_ctx[ps][c];
                                        for (uint32_t m = 0u; m < D_MOD_V2; ++m) cap.m_snap[cs][m] = reg.mod_local[m];
                                        for (uint32_t o = 0u; o < D_OUT_V2; ++o) cap.y_pred[cs][o] = ptp.last_y_pred[ps][o];
                                        __threadfence();

                                        Handle64 ch{conv_act_id, cp, cs, cap.generation[cs], 0u};
                                        if (dev_id_insert_concurrent(view.act_id_map, view.act_id_mask, ch)) {
                                            dev_append_causal_succ(view, head_A, conv_act_id);
                                            if (head_B != 0ULL && head_B != head_A) {
                                                dev_append_causal_succ(view, head_B, conv_act_id);
                                            }
                                            ptp.head_act_id[ps] = conv_act_id;
                                            ptp.length[ps] += 1u;
                                        } else {
                                            cap.logical_id[cs] = 0ULL;
                                        }
                                    } else {
                                        view.act_pages[cp].logical_id[cs] = 0ULL;
                                    }
                                }

                                dev_atomic_set_u8(tp.status, ts, static_cast<uint8_t>(TrajectoryStatusV2::CONVERGED));
                                tp.converged_into_traj_id[ts] = ptp.logical_id[ps];
                                if (view.d_stats != nullptr) {
                                    atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->convergence_events), 1ULL);
                                }
                                did_converge = true;
                            }
                        }
                    }

                    // 2. Canonical weak-fork lifecycle decision via sc_canon_eval_weak_fork_decision
                    if (!did_converge) {
                        const uint32_t max_b = (tp.max_horizon_budget[ts] > 0u)
                                                   ? tp.max_horizon_budget[ts]
                                                   : view.max_horizon_cap;
                        const uint8_t dec = sc_canon_eval_weak_fork_decision(
                            tp.energy[ts],
                            tp.prob_env[ts],
                            tp.priority[ts],
                            tp.horizon_depth[ts],
                            max_b,
                            view.cfg.weak_fork_promote_thresh,
                            view.cfg.weak_fork_expire_thresh);

                        if (dec == 1u) {
                            // Promote -> set ACTIVE AND enqueue normal continuation
                            dev_atomic_set_u8(tp.status, ts, static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE));
                            tp.cadence_scale[ts] = 1.0f;
                            tp.energy[ts] = sc_clampf(fmaxf(tp.energy[ts], 0.65f), 0.0f, 1.0f);
                            if (view.d_stats != nullptr) {
                                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->weak_forks_promoted), 1ULL);
                            }
                            const double next_t = sc_canon_next_ready_time(
                                batch.batch_native_time, reg.cadence_rate, tp.cadence_scale[ts]);
                            tp.next_ready_time[ts] = next_t;
                            s_enqueue_next = 1u;
                            s_next_work = WorkItem{};
                            s_next_work.op_type = OP_FRONTIER_PROPAGATE;
                            s_next_work.dim_group_id = s_item.dim_group_id;
                            s_next_work.segment_id = tp.primary_segment_id[ts];
                            s_next_work.region_id = rid;
                            s_next_work.traj_logical_id = tp.logical_id[ts];
                            s_next_work.act_logical_id = tp.head_act_id[ts];
                            s_next_work.node_logical_id = s_item.node_logical_id;
                            s_next_work.dep_act_id = tp.head_act_id[ts];
                            s_next_work.expected_traj_gen = tp.generation[ts];
                            s_next_work.stage_phase = 2u;
                            s_next_work.ready_time = next_t;
                            s_next_work.expire_time = next_t + 30.0;
                            s_next_work.priority = sc_clampf(tp.priority[ts] + 0.15f, 0.1f, 1.0f);
                            s_next_work.prob_env = tp.prob_env[ts];
                            s_next_work.is_rare_protected = (s_next_work.priority >= 0.72f) ? 1u : 0u;
                        } else if (dec == 3u) {
                            // Terminal horizon -> DORMANT (NOT DEAD_END!)
                            dev_atomic_set_u8(tp.status, ts, static_cast<uint8_t>(TrajectoryStatusV2::DORMANT));
                        } else if (dec == 2u) {
                            // Clean expiration
                            dev_atomic_set_u8(tp.status, ts, static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED));
                            if (view.d_stats != nullptr) {
                                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->weak_forks_expired), 1ULL);
                            }
                        }
                    }
                }
            }
        }
    }
    __threadfence();
    __syncwarp();

    warp_enqueue_work_item(view, (lane == 0u && s_enqueue_next != 0u), s_next_work);
    if (lane == 0u && view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
    }
}

// ============================================================================
// KERNEL 5: k_cuda_retro_causal_traverse
// ============================================================================
// Bounded backward causal traversal over parent_act_id / alt_parent_act_id
// and directed EdgePages (honoring FREEZE_RETRO_CREDIT & FREEZE_EDGES), NEVER
// modifying OBSERVED y_outcome, reducing credit_weight via atomicCAS float
// scaling, and spawning runnable WEAK_SPECULATIVE alternative continuations
// using odd device IDs & sc_canon_next_ready_time into d_next_frontier!
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__device__ void dev_exec_retro_causal_traverse(
    const CudaDeviceArenaView& view,
    const WorkBatchHeader& batch,
    uint32_t batch_idx)
{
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

    const uint32_t cur_act_pages = (view.d_act_page_count != nullptr)
                                       ? min(*view.d_act_page_count, view.act_page_cap)
                                       : view.act_page_count;
    const uint32_t cur_traj_pages = (view.d_traj_page_count != nullptr)
                                        ? min(*view.d_traj_page_count, view.traj_page_cap)
                                        : view.traj_page_count;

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
                trig_h.page_idx < cur_act_pages && trig_h.slot_idx < ACT_PAGE_CAP) {
                const ActivationPage& ap = view.act_pages[trig_h.page_idx];
                if (ap.generation[trig_h.slot_idx] == trig_h.generation) {
                    float mse = 0.0f;
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                        s_trig_y_obs[o] = ap.y_outcome[trig_h.slot_idx][o];
                        const float d = ap.y_pred[trig_h.slot_idx][o] - s_trig_y_obs[o];
                        mse += d * d;
                    }
                    s_err_signal = sqrtf(mse / static_cast<float>(D_OUT_V2));
                    if (s_err_signal > view.cfg.retro_error_thresh ||
                        (s_item.flags & WFLAG_RETRO_CONTRA) != 0u) {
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
                ah.page_idx < cur_act_pages && ah.slot_idx < ACT_PAGE_CAP) {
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
            dev_atomic_or_u8(ap.flags, s_cur_anc_slot, ACT_FLAG_REVISED);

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
        view.d_traj_alloc_cursor != nullptr && view.d_next_device_logical_id != nullptr) {
        const uint32_t rid = (s_item.region_id < view.region_count) ? s_item.region_id : 0u;
        const RegionV2& reg = view.regions[rid];
        bool allow_spawn = true;
        Handle64 pth{};
        if (s_item.traj_logical_id != 0ULL &&
            dev_id_lookup(view.traj_id_map, view.traj_id_mask, s_item.traj_logical_id, pth) &&
            pth.page_idx < cur_traj_pages && pth.slot_idx < TRAJ_PAGE_CAP) {
            TrajectoryPage& ptp = view.traj_pages[pth.page_idx];
            if (ptp.generation[pth.slot_idx] == pth.generation) {
                ptp.revision_count[pth.slot_idx] += 1u;
                if (ptp.fork_children_count[pth.slot_idx] >= view.max_weak_forks_per_traj) {
                    allow_spawn = false;
                }
            }
        }

        uint32_t fp = 0u;
        uint32_t fs = 0u;
        if (allow_spawn && dev_alloc_traj_slot(view, fp, fs)) {
            TrajectoryPage& ftp = view.traj_pages[fp];
            const uint64_t new_tid = dev_alloc_odd_logical_id(view);
            if (new_tid != 0ULL) {
                ftp.logical_id[fs] = new_tid;
                ftp.root_act_id[fs] = s_implicated_anc_id;
                ftp.head_act_id[fs] = s_implicated_anc_id;
                ftp.branched_from_act_id[fs] = s_implicated_anc_id;
                ftp.parent_traj_id[fs] = s_item.traj_logical_id;
                ftp.primary_region_id[fs] = rid;
                ftp.primary_segment_id[fs] = s_item.segment_id;
                ftp.length[fs] = 1u;
                ftp.horizon_depth[fs] = 0u;
                ftp.max_horizon_budget[fs] = view.max_horizon_cap ? view.max_horizon_cap : 8u;
                ftp.created_time[fs] = batch.batch_native_time;
                ftp.last_active_time[fs] = batch.batch_native_time;
                ftp.cadence_scale[fs] = view.cfg.weak_fork_cadence;
                ftp.next_ready_time[fs] = sc_canon_next_ready_time(
                    batch.batch_native_time, reg.cadence_rate, ftp.cadence_scale[fs]);
                ftp.energy[fs] = view.cfg.weak_fork_energy;
                ftp.prob_env[fs] = 0.35f;
                ftp.priority[fs] = sc_clampf(s_item.priority + 0.15f, 0.1f, 1.0f);
                ftp.temporal_tau[fs] = reg.temporal_decay_tau;
                ftp.depth_lambda[fs] = 4.0f;
                ftp.uncertainty[fs] = 0.55f;
                ftp.expected_info_gain[fs] = 0.60f;

                Handle64 ah{};
                if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_implicated_anc_id, ah) &&
                    ah.page_idx < cur_act_pages && ah.slot_idx < ACT_PAGE_CAP) {
                    const ActivationPage& ap = view.act_pages[ah.page_idx];
                    if (ap.generation[ah.slot_idx] == ah.generation) {
                        for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                            ftp.z_head[fs][d] = ap.z_geom[ah.slot_idx][d];
                            ftp.z_vel[fs][d] = -ap.z_pred_next[ah.slot_idx][d] * 0.25f;
                        }
                        for (uint32_t c = 0u; c < D_CARRY_V2; ++c) {
                            ftp.carried_ctx[fs][c] = ap.h_carry[ah.slot_idx][c];
                        }
                        for (uint32_t m = 0u; m < D_MOD_V2; ++m) {
                            ftp.mod_summary[fs][m] = ap.m_snap[ah.slot_idx][m];
                        }
                    }
                }
                __threadfence();

                Handle64 fh{new_tid, fp, fs, ftp.generation[fs], 0u};
                if (dev_id_insert_concurrent(view.traj_id_map, view.traj_id_mask, fh)) {
                    if (s_item.traj_logical_id != 0ULL &&
                        dev_id_lookup(view.traj_id_map, view.traj_id_mask, s_item.traj_logical_id, pth) &&
                        pth.page_idx < cur_traj_pages && pth.slot_idx < TRAJ_PAGE_CAP) {
                        view.traj_pages[pth.page_idx].fork_children_count[pth.slot_idx] += 1u;
                    }
                    s_spawn_alt = 1u;
                    s_alt_work = s_item;
                    s_alt_work.op_type = OP_FRONTIER_PROPAGATE;
                    s_alt_work.traj_logical_id = new_tid;
                    s_alt_work.act_logical_id = s_implicated_anc_id;
                    s_alt_work.node_logical_id = s_implicated_anc_nid;
                    s_alt_work.dep_act_id = s_implicated_anc_id;
                    s_alt_work.expected_traj_gen = ftp.generation[fs];
                    s_alt_work.stage_phase = 2u;
                    s_alt_work.ready_time = ftp.next_ready_time[fs];
                    s_alt_work.expire_time = ftp.next_ready_time[fs] + 35.0;
                    s_alt_work.priority = ftp.priority[fs];
                    s_alt_work.prob_env = ftp.prob_env[fs];
                    s_alt_work.is_rare_protected = (ftp.priority[fs] >= 0.72f) ? 1u : 0u;
                    if (view.d_stats != nullptr) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->retro_branches_spawned), 1ULL);
                        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->weak_forks_spawned), 1ULL);
                    }
                } else {
                    ftp.logical_id[fs] = 0ULL;
                    dev_atomic_set_u8(ftp.status, fs, static_cast<uint8_t>(TrajectoryStatusV2::EMPTY));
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
// Evidence-bound concurrent plasticity & predictive-proximity geometry updates:
//   - Strictly matches & atomically one-shot consumes PendingPrediction via
//     sc_canon_pending_pred_matches (NEVER trains ungrounded or imagined truth!)
//   - Refuses to overwrite ACT_FLAG_GROUNDED fields; locks ACT_FLAG_GROUNDED
//   - Calls sc_canon_update_region_mod_and_laws (all 6 mod_local dims +
//     law_logits adaptation with per-region spinlock!)
//   - Honors ALL 9 FreezeMask bits (WEIGHTS, GEOMETRY, RETRO_CREDIT, EDGES,
//     DIM_EXPANSION, CONSOLIDATION, MORPHO_TOPO, ORGAN_TRUST, LAW_SELECTION)
//   - Emits NodeDeltaRecords (deterministic_reduction=1) or atomic accumulators
//     (deterministic_reduction=0) for device-resident k_cuda_commit_deltas!
// Launch: gridDim.x = batch.item_count, blockDim.x = 32.
// ============================================================================
__device__ void dev_exec_plasticity_geom_and_propose(
    const CudaDeviceArenaView& view,
    const WorkBatchHeader& batch,
    uint32_t batch_idx)
{
    if (batch_idx >= batch.item_count) return;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ WorkItem s_item;
    __shared__ uint32_t s_valid;
    __shared__ uint32_t s_node_page;
    __shared__ uint32_t s_node_slot;
    __shared__ uint32_t s_act_page;
    __shared__ uint32_t s_act_slot;
    __shared__ uint32_t s_freeze_mask;
    __shared__ uint32_t s_region_id;
    __shared__ float    s_lr_eff;
    __shared__ float    s_pp_y_pred[D_OUT_V2];
    __shared__ float    s_d_embed[DIM_TILE];
    __shared__ float    s_d_yproto[D_OUT_V2];
    __shared__ float    s_err_norm;
    __shared__ float    s_novelty;
    __shared__ uint64_t s_merge_partner_id;
    __shared__ float    s_merge_score;
    __shared__ uint8_t  s_emit_split;
    __shared__ uint8_t  s_emit_merge;
    __shared__ uint8_t  s_emit_expand;
    __shared__ uint8_t  s_emit_pin;
    __shared__ uint8_t  s_emit_edge;
    __shared__ uint8_t  s_emit_retro;
    __shared__ MorphoProposal s_edge_prop;
    __shared__ WorkItem s_retro_work;

    const uint32_t cur_act_pages = (view.d_act_page_count != nullptr)
                                       ? min(*view.d_act_page_count, view.act_page_cap)
                                       : view.act_page_count;

    if (lane == 0u) {
        s_item = view.frontier_compacted[batch.item_offset + batch_idx];
        s_valid = 0u;
        s_merge_partner_id = 0ULL;
        s_merge_score = 0.0f;
        s_emit_split = 0u;
        s_emit_merge = 0u;
        s_emit_expand = 0u;
        s_emit_pin = 0u;
        s_emit_edge = 0u;
        s_emit_retro = 0u;

        Handle64 ah{};
        if (dev_id_lookup(view.act_id_map, view.act_id_mask, s_item.act_logical_id, ah) &&
            ah.page_idx < cur_act_pages && ah.slot_idx < ACT_PAGE_CAP) {
            ActivationPage& ap = view.act_pages[ah.page_idx];
            // Epistemic self-training guard: NEVER train IMAGINED_FUTURE / WEAK_SPECULATIVE
            // or activations lacking grounded observed outcomes (ACT_FLAG_HAS_OUT).
            if (ap.generation[ah.slot_idx] == ah.generation &&
                ap.is_imagined_page == 0u &&
                ap.provenance[ah.slot_idx] == static_cast<uint8_t>(ProvenanceV2::OBSERVED) &&
                (ap.flags[ah.slot_idx] & ACT_FLAG_HAS_OUT) != 0u) {
                // Handoff from one-shot consequence grounding: match pp.pred_act_id == act_id
                // && pp.learning_pending != 0, atomically clearing learning_pending (offset 5) -> 0!
                const uint32_t pp_lim = (view.d_pending_pred_count != nullptr)
                                            ? min(*view.d_pending_pred_count, view.pending_pred_cap)
                                            : view.pending_pred_cap;
                int matched_idx = -1;
                if (view.d_pending_preds != nullptr) {
                    for (uint32_t pi = 0u; pi < pp_lim; ++pi) {
                        const PendingPrediction& pp = view.d_pending_preds[pi];
                        if (pp.pred_act_id == ap.logical_id[ah.slot_idx] &&
                            pp.learning_pending != 0u &&
                            (s_item.event_correlation_id == 0ULL ||
                             pp.event_correlation_id == s_item.event_correlation_id)) {
                            if (dev_atomic_claim_u8_two(
                                    const_cast<uint8_t*>(&view.d_pending_preds[pi].valid),
                                    5u, 1u, 1u, 0u)) {
                                matched_idx = static_cast<int>(pi);
                                break;
                            }
                        }
                    }
                }

                if (matched_idx >= 0) {
                    PendingPrediction& pp = view.d_pending_preds[matched_idx];
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) s_pp_y_pred[o] = pp.y_pred[o];
                    pp.valid = 0u;

                    // Refuse to overwrite ACT_FLAG_GROUNDED fields; lock ACT_FLAG_GROUNDED on bind!
                    if ((ap.flags[ah.slot_idx] & ACT_FLAG_GROUNDED) == 0u) {
                        dev_atomic_or_u8(ap.flags, ah.slot_idx, ACT_FLAG_GROUNDED);
                    }
                    if (view.d_stats != nullptr) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->pending_preds_bound), 1ULL);
                    }

                    const uint64_t target_nid = (s_item.node_logical_id != 0ULL)
                                                    ? s_item.node_logical_id
                                                    : ap.orig_node_logical_id[ah.slot_idx];
                    Handle64 nh{};
                    if (dev_resolve_node_handle(view, target_nid, nh)) {
                        s_valid = 1u;
                        s_node_page = nh.page_idx;
                        s_node_slot = nh.slot_idx;
                        s_act_page = ah.page_idx;
                        s_act_slot = ah.slot_idx;

                        const uint32_t rid = (s_item.region_id < view.region_count) ? s_item.region_id : 0u;
                        s_region_id = rid;
                        const RegionV2& reg = view.regions[rid];
                        s_freeze_mask = view.cfg.global_freeze_mask | reg.freeze_mask;

                        const float mod_gain = sc_clampf(
                            1.0f + 0.45f * reg.mod_local[MOD_SURPRISE] +
                            0.30f * reg.mod_local[MOD_SALIENCE] -
                            0.25f * reg.mod_local[MOD_HABITUATION],
                            0.15f, 2.5f);
                        const float law_lr_gate = sc_clampf(
                            0.55f * reg.law_mix[LAW_PRED_CODE] +
                            0.30f * reg.law_mix[LAW_FAST_SENS] +
                            0.15f * reg.law_mix[LAW_CONSOL_SLOW],
                            0.10f, 1.5f);
                        const float meta_gate = 1.0f / (1.0f + 0.35f * view.node_pages[nh.page_idx].meta_tag[nh.slot_idx]);
                        s_lr_eff = sc_clampf(reg.lr_scale * mod_gain * law_lr_gate * meta_gate * 0.08f, 0.0f, 0.35f);
                        if ((s_freeze_mask & FREEZE_ORGAN_TRUST) != 0u &&
                            ap.provenance[ah.slot_idx] == static_cast<uint8_t>(ProvenanceV2::ORGAN_PROPOSAL)) {
                            s_lr_eff = 0.0f;
                        }
                    }
                }
            }
        }
    }
    __syncwarp();
    if (s_valid == 0u) return;

    const NodePage& np = view.node_pages[s_node_page];
    const ActivationPage& ap = view.act_pages[s_act_page];

    // Parallel D_OUT_V2 (16) error & y_proto delta + DIM_TILE (16) predictive-proximity embed delta
    float err_sq_lane = 0.0f;
    float nov_sq_lane = 0.0f;
    if (lane < D_OUT_V2) {
        const float err = ap.y_outcome[s_act_slot][lane] - s_pp_y_pred[lane];
        err_sq_lane = err * err;
        s_d_yproto[lane] = ((s_freeze_mask & FREEZE_WEIGHTS) == 0u &&
                            np.status[s_node_slot] != static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION))
                               ? (s_lr_eff * err)
                               : 0.0f;
    }
    if (lane < DIM_TILE) {
        const float dz = ap.z_geom[s_act_slot][lane] - np.embed[s_node_slot][lane];
        nov_sq_lane = dz * dz;
        const float geom_gate = s_lr_eff * (0.40f + 0.60f * view.regions[s_region_id].law_mix[LAW_GEOM_FLOW]);
        s_d_embed[lane] = ((s_freeze_mask & FREEZE_GEOMETRY) == 0u) ? (geom_gate * dz) : 0.0f;
    }
    const float err_sq_sum = warp_reduce_sum_f32(err_sq_lane);
    const float nov_sq_sum = warp_reduce_sum_f32(nov_sq_lane);

    if (lane == 0u) {
        s_err_norm = sqrtf(err_sq_sum / static_cast<float>(D_OUT_V2));
        s_novelty = sc_clampf(s_err_norm, 0.0f, 1.5f);
        (void)nov_sq_sum;

        // Update ALL 6 regional mod_local dims + law_logits via sc_canon_update_region_mod_and_laws!
        // Uses per-region CAS lock so concurrent blocks never tear RegionV2 phase/logits.
        if (view.d_region_locks != nullptr && s_region_id < MAX_REGIONS_V2) {
            while (atomicCAS(&view.d_region_locks[s_region_id], 0u, 1u) != 0u) {
            }
        }
        sc_canon_update_region_mod_and_laws(
            view.regions[s_region_id],
            s_err_norm,
            s_novelty,
            sc_clampf(ap.m_snap[s_act_slot][MOD_SALIENCE], 0.0f, 1.5f),
            sc_clampf(ap.uncertainty[s_act_slot], 0.0f, 1.5f),
            0.0f,
            view.cfg.global_mod_override,
            s_freeze_mask);
        view.regions[s_region_id].op_count += 1ULL;
        __threadfence();
        if (view.d_region_locks != nullptr && s_region_id < MAX_REGIONS_V2) {
            atomicExch(&view.d_region_locks[s_region_id], 0u);
        }

        // Update DimGroupPage group-0 velocity & anisotropic diagonal precision when geometry unfrozen
        if ((s_freeze_mask & FREEZE_GEOMETRY) == 0u) {
            for (uint32_t dg_idx = 0u; dg_idx < view.dim_group_page_count; ++dg_idx) {
                DimGroupPage& dg = view.dim_group_pages[dg_idx];
                if (dg.node_page_idx == s_node_page && dg.group_id == 0u) {
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                        const float disp = ap.z_geom[s_act_slot][d] - dg.coords[s_node_slot][d];
                        dg.velocity[s_node_slot][d] = 0.80f * dg.velocity[s_node_slot][d] + 0.20f * disp;
                        const float target_prec = 1.0f / fmaxf(0.05f, disp * disp + 0.25f);
                        dg.diag_precision[s_node_slot][d] = sc_clampf(
                            0.90f * dg.diag_precision[s_node_slot][d] + 0.10f * target_prec, 0.2f, 4.0f);
                    }
                    break;
                }
            }
        }

        // Update directed EdgePage eligibility/weight (parent_node -> cur_node), honoring FREEZE_EDGES
        if ((s_freeze_mask & FREEZE_EDGES) == 0u && ap.parent_act_id[s_act_slot] != 0ULL) {
            Handle64 pah{};
            if (dev_id_lookup(view.act_id_map, view.act_id_mask, ap.parent_act_id[s_act_slot], pah) &&
                pah.page_idx < cur_act_pages && pah.slot_idx < ACT_PAGE_CAP) {
                const ActivationPage& pap = view.act_pages[pah.page_idx];
                if (pap.generation[pah.slot_idx] == pah.generation) {
                    const uint64_t p_node = pap.orig_node_logical_id[pah.slot_idx];
                    const uint32_t p_seg = pap.segment_id[pah.slot_idx];
                    if (p_node != 0ULL && p_node != np.logical_id[s_node_slot]) {
                        bool found_edge = false;
                        const float reward = sc_clampf(1.0f - s_err_norm, -0.5f, 1.0f);
                        for (uint32_t ep_idx = 0u; ep_idx < view.edge_page_count && !found_edge; ++ep_idx) {
                            EdgePage& ep = view.edge_pages[ep_idx];
                            for (uint32_t es = 0u; es < EDGE_PAGE_CAP; ++es) {
                                if (ep.active[es] != 0u &&
                                    ep.src_node_id[es] == p_node &&
                                    ep.dst_node_id[es] == np.logical_id[s_node_slot]) {
                                    found_edge = true;
                                    const float cur_w = ep.weight[es];
                                    const float mul_w = (cur_w > 1e-4f)
                                                            ? sc_clampf((cur_w + 0.05f * reward) / cur_w, 0.5f, 1.5f)
                                                            : 1.0f;
                                    dev_atomic_mul_clamp_f32(&ep.weight[es], mul_w, 0.05f, 2.0f);
                                    ep.eligibility[es] = sc_clampf(0.85f * ep.eligibility[es] + 0.15f, 0.0f, 1.0f);
                                    break;
                                }
                            }
                        }
                        if (!found_edge && (s_freeze_mask & FREEZE_MORPHO_TOPO) == 0u) {
                            s_emit_edge = 1u;
                            s_edge_prop = MorphoProposal{};
                            s_edge_prop.kind = MORPHO_SPAWN_EDGE;
                            s_edge_prop.dim_group_id = s_item.dim_group_id;
                            s_edge_prop.segment_id = (p_seg < MAX_SEGMENTS_V2) ? p_seg : np.segment_id[s_node_slot];
                            s_edge_prop.region_id = s_region_id;
                            s_edge_prop.primary_node_id = p_node;
                            s_edge_prop.secondary_node_id = np.logical_id[s_node_slot];
                            s_edge_prop.trigger_act_id = ap.logical_id[s_act_slot];
                            s_edge_prop.score = sc_clampf(1.0f - s_err_norm, 0.1f, 1.0f);
                        }
                    }
                }
            }
        }
    }
    __syncwarp();

    // Emit NodeDeltaRecord (deterministic_reduction == 1) or atomicAdd per-node accumulators (== 0)
    const uint32_t flat_nid = s_node_page * NODE_PAGE_CAP + s_node_slot;
    const float d_fatigue = ((s_freeze_mask & FREEZE_CONSOLIDATION) == 0u) ? 0.04f : 0.0f;
    const float d_meta = (s_err_norm > 0.35f) ? -0.05f : 0.03f;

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

    // Evaluate local morphogenesis proposal triggers (honoring FREEZE_MORPHO_TOPO, FREEZE_DIM_EXPANSION)
    if (lane == 0u) {
        const bool can_morpho = ((s_freeze_mask & FREEZE_MORPHO_TOPO) == 0u);
        const bool can_dim = ((s_freeze_mask & FREEZE_DIM_EXPANSION) == 0u);

        if (can_morpho &&
            np.alt_weight[s_node_slot] > 0.28f &&
            np.residual_consistency[s_node_slot] > 0.55f &&
            np.err_ema[s_node_slot] > view.cfg.retro_error_thresh) {
            s_emit_split = 1u;
        }
        if (can_morpho && can_dim && np.local_dim[s_node_slot] < D_LOCAL_TILE) {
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

        // Trigger retrospective credit traversal on surprising contradiction (honoring FREEZE_RETRO_CREDIT!)
        if ((s_freeze_mask & FREEZE_RETRO_CREDIT) == 0u &&
            s_err_norm > view.cfg.retro_error_thresh &&
            ap.parent_act_id[s_act_slot] != 0ULL) {
            s_emit_retro = 1u;
            s_retro_work = WorkItem{};
            s_retro_work.op_type = OP_RETRO_CAUSAL_TRAVERSE;
            s_retro_work.dim_group_id = s_item.dim_group_id;
            s_retro_work.segment_id = np.segment_id[s_node_slot];
            s_retro_work.region_id = s_region_id;
            s_retro_work.traj_logical_id = ap.traj_logical_id[s_act_slot];
            s_retro_work.act_logical_id = ap.logical_id[s_act_slot];
            s_retro_work.node_logical_id = np.logical_id[s_node_slot];
            s_retro_work.dep_act_id = ap.logical_id[s_act_slot];
            s_retro_work.stage_phase = 4u;
            s_retro_work.ready_time = batch.batch_native_time;
            s_retro_work.expire_time = batch.batch_native_time + 25.0;
            s_retro_work.priority = sc_clampf(s_err_norm, 0.2f, 1.0f);
            s_retro_work.prob_env = ap.prob_env[s_act_slot];
            s_retro_work.is_rare_protected = (ap.consequence_mag[s_act_slot] > 1.8f) ? 1u : 0u;
            s_retro_work.flags = WFLAG_RETRO_CONTRA;
        }
    }
    __syncwarp();

    // Parallel segment-local merge equivalence check (MORPHO_MERGE_EQUIV)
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

    // Lanes 0..4 build distinct MorphoProposals and submit via single warp-aggregated atomicAdd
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
    } else if (lane == 4u && s_emit_edge != 0u) {
        want_prop = true;
        prop = s_edge_prop;
    }
    warp_enqueue_proposal(view, want_prop, prop);
    warp_enqueue_work_item(view, (lane == 0u && s_emit_retro != 0u), s_retro_work);

    if (lane == 0u) {
        atomicOr(&view.act_pages[s_act_page].stage_completed_mask[s_act_slot], STAGE_PLASTICITY_DONE);
        if (view.d_readouts != nullptr && s_item.event_correlation_id != 0ULL) {
            for (uint32_t rs = 0u; rs < READOUT_TABLE_CAP; ++rs) {
                BimodalReadout& ro = view.d_readouts[rs];
                if (ro.event_correlation_id == s_item.event_correlation_id &&
                    ro.act_logical_id == ap.logical_id[s_act_slot]) {
                    ro.completed_stage |= STAGE_PLASTICITY_DONE;
                    break;
                }
            }
        }
        if (view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
        }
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
        const uint32_t cur_traj_pages = (view.d_traj_page_count != nullptr)
                                            ? min(*view.d_traj_page_count, view.traj_page_cap)
                                            : view.traj_page_count;
        Handle64 th{};
        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, msg.target_traj_id, th) &&
            th.page_idx < cur_traj_pages && th.slot_idx < TRAJ_PAGE_CAP) {
            TrajectoryPage& tp = view.traj_pages[th.page_idx];
            if (tp.generation[th.slot_idx] == th.generation) {
                const float w = sc_clampf(msg.weight, 0.05f, 0.50f);
                for (uint32_t d = 0u; d < D_CARRY_V2; ++d) {
                    tp.carried_ctx[th.slot_idx][d] =
                        (1.0f - w) * tp.carried_ctx[th.slot_idx][d] + w * msg.payload[d];
                }
                tp.energy[th.slot_idx] = sc_clampf(tp.energy[th.slot_idx] + 0.15f * msg.weight, 0.0f, 1.0f);
                out_wake.expected_traj_gen = tp.generation[th.slot_idx];
            }
        }
    }
    out_wake.op_type = OP_FRONTIER_PROPAGATE;
    out_wake.dim_group_id = s_item.dim_group_id;
    out_wake.segment_id = msg.dst_seg;
    out_wake.region_id = s_item.region_id;
    out_wake.traj_logical_id = msg.target_traj_id;
    out_wake.act_logical_id = msg.src_act_id;
    out_wake.dep_act_id = msg.src_act_id;
    out_wake.stage_phase = 2u;
    out_wake.ready_time = native_time;
    out_wake.expire_time = native_time + 30.0;
    out_wake.priority = sc_clampf(msg.priority, 0.05f, 1.0f);
    out_wake.prob_env = 0.5f;
    if (view.d_stats != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->seg_msgs_delivered), 1ULL);
    }
    return true;
}

__device__ void dev_exec_segment_msg_deliver(
    const CudaDeviceArenaView& view,
    const WorkBatchHeader& batch,
    uint32_t batch_idx)
{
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

    const bool exact_msg = ((s_item.flags & WFLAG_EXACT_MSG_IDX) != 0u);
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

// ============================================================================
// KERNEL 8: k_cuda_commit_deltas (Device-Resident Deterministic & Fast Commit)
// ============================================================================
// Commits NodeDeltaRecords (when deterministic_reduction != 0, sorting in-place
// by (node_logical_id, act_logical_id) directly in VRAM!) or fast per-node
// atomic accumulators (when deterministic_reduction == 0):
//   - Normalizes NodePage::embed and NodePage::y_proto
//   - Syncs DimGroupPage group-0 coords
//   - Clamps fatigue [0, 1] and meta_tag [0, 4]
//   - Updates err_ema and maturity
// ZERO host readback / sort / reupload on every batch!
// Launch: gridDim.x = 1, blockDim.x = 256.
// ============================================================================
__global__ void k_cuda_commit_deltas(CudaDeviceArenaView view) {
    const uint32_t tid = threadIdx.x;
    const uint32_t cur_node_pages = dev_node_page_count(view);
    const uint32_t cur_dg_pages = dev_dim_group_page_count(view);
    __shared__ uint32_t s_lsh_mod_refs[256];
    __shared__ uint32_t s_lsh_mod_cnt;
    if (tid == 0u) s_lsh_mod_cnt = 0u;
    __syncthreads();

    if (view.cfg.deterministic_reduction != 0u) {
        if (view.delta_records == nullptr || view.d_delta_count == nullptr) return;
        const uint32_t n = min(*view.d_delta_count, view.delta_cap);
        if (n == 0u) return;

        // 1. Parallel odd-even transposition sort in VRAM by (node_logical_id, act_logical_id)
        for (uint32_t phase = 0u; phase < n; ++phase) {
            const uint32_t start = phase & 1u;
            for (uint32_t i = start + 2u * tid; i + 1u < n; i += 2u * blockDim.x) {
                const NodeDeltaRecord a = view.delta_records[i];
                const NodeDeltaRecord b = view.delta_records[i + 1u];
                const bool swap_needed =
                    (a.node_logical_id > b.node_logical_id) ||
                    (a.node_logical_id == b.node_logical_id && a.act_logical_id > b.act_logical_id);
                if (swap_needed) {
                    view.delta_records[i] = b;
                    view.delta_records[i + 1u] = a;
                }
            }
            __syncthreads();
        }

        // 2. Apply sorted delta runs sequentially per distinct node_logical_id
        for (uint32_t base = 0u; base < n; base += blockDim.x) {
            const uint32_t idx = base + tid;
            if (idx < n) {
                const uint64_t nid = view.delta_records[idx].node_logical_id;
                const bool is_run_start = (idx == 0u) || (view.delta_records[idx - 1u].node_logical_id != nid);
                if (is_run_start) {
                    Handle64 nh{};
                    if (dev_resolve_node_handle(view, nid, nh)) {
                        NodePage& pg = view.node_pages[nh.page_idx];
                        const uint32_t s = nh.slot_idx;

                        DimGroupPage* dg0 = nullptr;
                        for (uint32_t dg_idx = 0u; dg_idx < cur_dg_pages; ++dg_idx) {
                            if (view.dim_group_pages[dg_idx].node_page_idx == nh.page_idx &&
                                view.dim_group_pages[dg_idx].group_id == 0u) {
                                dg0 = &view.dim_group_pages[dg_idx];
                                break;
                            }
                        }

                        uint32_t cur = idx;
                        while (cur < n && view.delta_records[cur].node_logical_id == nid) {
                            const NodeDeltaRecord& rec = view.delta_records[cur];

                            float ne2 = 0.0f;
                            for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                                pg.embed[s][d] += rec.d_embed[d];
                                ne2 += pg.embed[s][d] * pg.embed[s][d];
                            }
                            if (ne2 > 1e-10f) {
                                const float inv = 1.0f / sqrtf(ne2);
                                for (uint32_t d = 0u; d < DIM_TILE; ++d) pg.embed[s][d] *= inv;
                            }
                            if (dg0 != nullptr) {
                                for (uint32_t d = 0u; d < DIM_TILE; ++d) dg0->coords[s][d] = pg.embed[s][d];
                            }

                            float ny2 = 0.0f;
                            for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                                pg.y_proto[s][o] += rec.d_y_proto[o];
                                ny2 += pg.y_proto[s][o] * pg.y_proto[s][o];
                            }
                            if (ny2 > 1e-10f) {
                                const float inv = 1.0f / sqrtf(ny2);
                                for (uint32_t o = 0u; o < D_OUT_V2; ++o) pg.y_proto[s][o] *= inv;
                            }

                            pg.fatigue[s] = sc_clampf(pg.fatigue[s] + rec.d_fatigue, 0.0f, 1.0f);
                            pg.meta_tag[s] = sc_clampf(pg.meta_tag[s] + rec.d_meta_tag, 0.0f, 4.0f);
                            pg.err_ema[s] = 0.85f * pg.err_ema[s] + 0.15f * rec.err_norm;
                            pg.maturity[s] = sc_clampf(pg.maturity[s] + 0.02f, 0.0f, 1.0f);
                            cur++;
                        }
                        const uint32_t mi = atomicAdd(&s_lsh_mod_cnt, 1u);
                        if (mi < 256u) s_lsh_mod_refs[mi] = sc_pack_node_ref(nh.page_idx, s);
                    }
                }
            }
            __syncthreads();
        }

        if (tid == 0u) *view.d_delta_count = 0u;
    } else {
        // Fast device mode: commit accumulated per-node atomic deltas in VRAM
        if (view.d_node_accum_hits == nullptr) return;
        const uint32_t max_nodes = cur_node_pages * NODE_PAGE_CAP;
        for (uint32_t flat_nid = tid; flat_nid < max_nodes; flat_nid += blockDim.x) {
            const uint32_t hits = view.d_node_accum_hits[flat_nid];
            if (hits == 0u) continue;
            const uint32_t p = flat_nid / NODE_PAGE_CAP;
            const uint32_t s = flat_nid % NODE_PAGE_CAP;
            NodePage& pg = view.node_pages[p];

            if (view.d_node_embed_accum != nullptr) {
                float ne2 = 0.0f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    pg.embed[s][d] += view.d_node_embed_accum[flat_nid * DIM_TILE + d];
                    view.d_node_embed_accum[flat_nid * DIM_TILE + d] = 0.0f;
                    ne2 += pg.embed[s][d] * pg.embed[s][d];
                }
                if (ne2 > 1e-10f) {
                    const float inv = 1.0f / sqrtf(ne2);
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) pg.embed[s][d] *= inv;
                }
                for (uint32_t dg_idx = 0u; dg_idx < cur_dg_pages; ++dg_idx) {
                    if (view.dim_group_pages[dg_idx].node_page_idx == p &&
                        view.dim_group_pages[dg_idx].group_id == 0u) {
                        for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                            view.dim_group_pages[dg_idx].coords[s][d] = pg.embed[s][d];
                        }
                        break;
                    }
                }
                const uint32_t mi = atomicAdd(&s_lsh_mod_cnt, 1u);
                if (mi < 256u) s_lsh_mod_refs[mi] = sc_pack_node_ref(p, s);
            }
            if (view.d_node_yproto_accum != nullptr) {
                float ny2 = 0.0f;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    pg.y_proto[s][o] += view.d_node_yproto_accum[flat_nid * D_OUT_V2 + o];
                    view.d_node_yproto_accum[flat_nid * D_OUT_V2 + o] = 0.0f;
                    ny2 += pg.y_proto[s][o] * pg.y_proto[s][o];
                }
                if (ny2 > 1e-10f) {
                    const float inv = 1.0f / sqrtf(ny2);
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) pg.y_proto[s][o] *= inv;
                }
            }
            if (view.d_node_fatigue_accum != nullptr) {
                pg.fatigue[s] = sc_clampf(pg.fatigue[s] + view.d_node_fatigue_accum[flat_nid], 0.0f, 1.0f);
                view.d_node_fatigue_accum[flat_nid] = 0.0f;
            }
            if (view.d_node_meta_accum != nullptr) {
                pg.meta_tag[s] = sc_clampf(pg.meta_tag[s] + view.d_node_meta_accum[flat_nid], 0.0f, 4.0f);
                view.d_node_meta_accum[flat_nid] = 0.0f;
            }
            if (view.d_node_err_accum != nullptr) {
                const float mean_err = view.d_node_err_accum[flat_nid] / static_cast<float>(hits);
                pg.err_ema[s] = 0.85f * pg.err_ema[s] + 0.15f * mean_err;
                view.d_node_err_accum[flat_nid] = 0.0f;
            }
            pg.maturity[s] = sc_clampf(pg.maturity[s] + 0.02f * static_cast<float>(hits), 0.0f, 1.0f);
            view.d_node_accum_hits[flat_nid] = 0u;
        }
    }
    __syncthreads();

    // Race-free LSH bucket + slow Oja plane update for nodes whose embed changed
    if (tid == 0u && view.segments != nullptr) {
        const uint32_t n_mod = (s_lsh_mod_cnt < 256u) ? s_lsh_mod_cnt : 256u;
        for (uint32_t i = 0u; i < n_mod; ++i) {
            const uint32_t packed = s_lsh_mod_refs[i];
            const uint32_t p = sc_unpack_node_page(packed);
            const uint32_t s = sc_unpack_node_slot(packed);
            if (p < cur_node_pages && s < NODE_PAGE_CAP) {
                const uint32_t sid = view.node_pages[p].segment_id[s];
                if (sid < view.segment_count && sid < MAX_SEGMENTS_V2) {
                    dev_lsh_oja_update_planes(view.segments[sid], view.node_pages[p].embed[s], 0.005f);
                    dev_lsh_insert_node(view, sid, p, s);
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 9: k_cuda_ingest_sensory_packet (Transactional VRAM Sensory Ingress)
// ============================================================================
// Performs full device-side staged sensory ingress (projection, node routing,
// trajectory select/create, activation allocation, PendingPrediction & scoped
// readout registration, OP_GEOM_PREDICT_RESOLVE enqueue) and device-side
// consequence correlation lookup & one-shot grounding (OP_PLASTICITY_GEOM_UPD
// enqueue) without clobbering device-owned hot pages or mutating m_snap.
// Launch: gridDim.x = 1, blockDim.x = 32.
// ============================================================================
__global__ void k_cuda_ingest_sensory_packet(CudaDeviceArenaView view) {
    if (threadIdx.x != 0u || view.d_sensory_packet == nullptr) return;
    const CudaSensoryPacket& pkt = *view.d_sensory_packet;

    const uint32_t cur_act_pages = (view.d_act_page_count != nullptr)
                                       ? min(*view.d_act_page_count, view.act_page_cap)
                                       : view.act_page_count;
    const uint32_t cur_traj_pages = (view.d_traj_page_count != nullptr)
                                        ? min(*view.d_traj_page_count, view.traj_page_cap)
                                        : view.traj_page_count;

    IngressResult res{};
    uint32_t f_cursor = view.current_frontier_in_count;

    auto append_frontier_in = [&](const WorkItem& wi) {
        if (f_cursor < view.frontier_cap && view.frontier_in != nullptr) {
            view.frontier_in[f_cursor++] = wi;
            if (view.d_min_next_ready_time != nullptr && wi.op_type != OP_NONE) {
                dev_atomic_min_f64(view.d_min_next_ready_time, wi.ready_time);
            }
            if (view.d_stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_enqueued), 1ULL);
            }
        } else if (view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_overflow_dropped), 1ULL);
        }
    };

    // 1. Device-side consequence correlation lookup & one-shot grounding
    //    (does NOT require pkt.bound_pred_act_id != 0; NEVER mutates m_snap!)
    if (pkt.has_consequence != 0u && view.d_pending_preds != nullptr) {
        const uint32_t pp_lim = (view.d_pending_pred_count != nullptr)
                                    ? min(*view.d_pending_pred_count, view.pending_pred_cap)
                                    : view.pending_pred_cap;
        int matched_pi = -1;
        if (pkt.bound_pred_act_id != 0ULL) {
            for (uint32_t pi = 0u; pi < pp_lim; ++pi) {
                const PendingPrediction& pp = view.d_pending_preds[pi];
                if (pp.pred_act_id == pkt.bound_pred_act_id &&
                    sc_canon_pending_pred_matches(pp, pkt.event_correlation_id, pkt.target_traj_id, pkt.event_time)) {
                    matched_pi = static_cast<int>(pi);
                    break;
                }
            }
        }
        if (matched_pi < 0) {
            for (uint32_t pi = 0u; pi < pp_lim; ++pi) {
                const PendingPrediction& pp = view.d_pending_preds[pi];
                if (sc_canon_pending_pred_matches(pp, pkt.event_correlation_id, pkt.target_traj_id, pkt.event_time)) {
                    matched_pi = static_cast<int>(pi);
                    break;
                }
            }
        }

        if (matched_pi >= 0) {
            PendingPrediction& pp = view.d_pending_preds[matched_pi];
            Handle64 bah{};
            if (pp.pred_act_id != 0ULL &&
                dev_id_lookup(view.act_id_map, view.act_id_mask, pp.pred_act_id, bah) &&
                bah.page_idx < cur_act_pages && bah.slot_idx < ACT_PAGE_CAP) {
                ActivationPage& bap = view.act_pages[bah.page_idx];
                const uint32_t s = bah.slot_idx;
                if (bap.generation[s] == bah.generation &&
                    bap.is_imagined_page == 0u &&
                    (bap.flags[s] & ACT_FLAG_GROUNDED) == 0u) {
                    pp.consumed = 1u;
                    pp.learning_pending = 1u;

                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) bap.y_outcome[s][o] = pkt.y_obs[o];
                    bap.consequence_mag[s] = pkt.consequence_mag;
                    bap.provenance[s] = static_cast<uint8_t>(ProvenanceV2::OBSERVED);
                    // INVARIANT: NEVER modify bap.m_snap[s] (write-once immutable on OBSERVED)!
                    dev_atomic_or_u8(bap.flags, s, ACT_FLAG_HAS_OUT | ACT_FLAG_GROUNDED);
                    atomicOr(&bap.stage_completed_mask[s], STAGE_GROUNDED);
                    dev_id_insert_concurrent(
                        view.act_id_map, view.act_id_mask,
                        Handle64{pp.pred_act_id, bah.page_idx, s,
                                 bap.generation[s], bah.flags | HFLAG_OBSERVED_IMMUT});

                    if (view.d_readouts != nullptr && pkt.event_correlation_id != 0ULL) {
                        for (uint32_t rs = 0u; rs < READOUT_TABLE_CAP; ++rs) {
                            BimodalReadout& ro = view.d_readouts[rs];
                            if (ro.event_correlation_id == pkt.event_correlation_id &&
                                ro.act_logical_id == pp.pred_act_id) {
                                ro.grounding_accepted = 1u;
                                ro.completed_stage |= STAGE_GROUNDED;
                                break;
                            }
                        }
                    }

                    uint32_t reg_id = (pkt.region_id < view.region_count) ? pkt.region_id : 0u;
                    uint32_t traj_gen = 0u;
                    if (pp.traj_id != 0ULL) {
                        Handle64 tth{};
                        if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, pp.traj_id, tth) &&
                            tth.page_idx < cur_traj_pages && tth.slot_idx < TRAJ_PAGE_CAP) {
                            const TrajectoryPage& ttp = view.traj_pages[tth.page_idx];
                            if (ttp.generation[tth.slot_idx] == tth.generation) {
                                reg_id = (ttp.primary_region_id[tth.slot_idx] < view.region_count)
                                             ? ttp.primary_region_id[tth.slot_idx]
                                             : reg_id;
                                traj_gen = ttp.generation[tth.slot_idx];
                            }
                        }
                    }

                    const uint64_t target_nid = (pp.target_node_id != 0ULL)
                                                    ? pp.target_node_id
                                                    : bap.orig_node_logical_id[s];
                    WorkItem w_plast{};
                    w_plast.op_type = OP_PLASTICITY_GEOM_UPD;
                    w_plast.dim_group_id = 0u;
                    w_plast.segment_id = bap.segment_id[s];
                    w_plast.region_id = reg_id;
                    w_plast.traj_logical_id = pp.traj_id;
                    w_plast.act_logical_id = pp.pred_act_id;
                    w_plast.node_logical_id = target_nid;
                    w_plast.dep_act_id = pp.pred_act_id;
                    w_plast.dep_stage_required = STAGE_GROUNDED;
                    w_plast.expected_traj_gen = traj_gen;
                    w_plast.stage_phase = 3u;
                    w_plast.event_correlation_id = pkt.event_correlation_id;
                    w_plast.ready_time = pkt.event_time;
                    w_plast.expire_time = pkt.event_time + 25.0;
                    w_plast.priority = 0.80f;
                    w_plast.prob_env = pp.prob_env;
                    w_plast.is_rare_protected = (pkt.consequence_mag > 1.8f) ? 1u : 0u;
                    w_plast.flags = K_WFLAG_CONSEQUENCE_EVENT;
                    append_frontier_in(w_plast);

                    res.act_logical_id = pp.pred_act_id;
                    res.traj_logical_id = pp.traj_id;
                    res.node_logical_id = target_nid;
                    res.bound_pred_act_id = pp.pred_act_id;
                    res.accepted = 1u;
                    res.created_traj = 0u;
                    res.pending_pred_registered = 0u;
                }
            }
        }
    }

    // 2. Device-side end-to-end staged sensory ingress (has_input != 0)
    if (pkt.has_input != 0u) {
        // 2a. Canonical observation -> z_in projection on device
        float z_in[DIM_TILE]{};
        sc_canon_project_obs_to_z(pkt.x_obs, pkt.c_obs, pkt.has_ctx, z_in);

        // 2b. Device-side native segment + node routing (matches CPU canonical routing)
        uint64_t best_node_id = 0ULL;
        uint32_t best_np = INVALID_U32;
        uint32_t best_ns = INVALID_U32;
        uint32_t best_seg = 0u;
        float min_d = 1e9f;
        bool node_matched = false;

        if (view.segment_count > 0u && view.segments != nullptr) {
            float best_seg_aff = -1.0f;
            const uint32_t n_seg = (view.segment_count < MAX_SEGMENTS_V2) ? view.segment_count : MAX_SEGMENTS_V2;
            for (uint32_t s = 0u; s < n_seg; ++s) {
                const float aff = sc_geom_affinity(
                    z_in, view.segments[s].centroid_geom, nullptr, view.cfg.spatial_sigma);
                if (aff > best_seg_aff) {
                    best_seg_aff = aff;
                    best_seg = s;
                }
            }
        }
        uint32_t best_reg = (view.region_count > 0u) ? (best_seg % view.region_count) : 0u;

        if (pkt.resolved_node_id != 0ULL) {
            Handle64 nh{};
            if (dev_resolve_node_handle(view, pkt.resolved_node_id, nh)) {
                const NodePage& np = view.node_pages[nh.page_idx];
                best_node_id = np.logical_id[nh.slot_idx];
                best_np = nh.page_idx;
                best_ns = nh.slot_idx;
                best_seg = (np.segment_id[nh.slot_idx] < view.segment_count) ? np.segment_id[nh.slot_idx] : best_seg;
                min_d = 0.0f;
                node_matched = true;
            }
        }
        if (!node_matched && view.node_pages != nullptr) {
            const uint32_t cur_node_pages = dev_node_page_count(view);
            float best_d2 = 1e9f;
            uint64_t cand_nid = 0ULL;
            uint32_t lsh_matches = 0u;
            bool need_seg_fallback = false;
            const uint32_t k_target = (view.cfg.k_spatial_neighbors > 0u) ? view.cfg.k_spatial_neighbors : 6u;

            auto eval_ingest_node = [&](uint32_t p, uint32_t s) {
                if (p >= cur_node_pages || s >= NODE_PAGE_CAP) return;
                const NodePage& np = view.node_pages[p];
                const uint8_t st = np.status[s];
                if (np.logical_id[s] == 0ULL ||
                    st == static_cast<uint8_t>(NodeStatusV2::UNUSED) ||
                    st == static_cast<uint8_t>(NodeStatusV2::MERGED_TOMBSTONE) ||
                    st == static_cast<uint8_t>(NodeStatusV2::DORMANT)) {
                    return;
                }
                const DimGroupPage* dg0 = dev_find_dim_group_page(view, p, 0u);
                const float* nz = (dg0 != nullptr) ? dg0->coords[s] : np.embed[s];
                const float* prec = (dg0 != nullptr) ? dg0->diag_precision[s] : nullptr;
                const float d2 = sc_canon_multigroup_dist2(z_in, nz, prec, nullptr, nullptr, 0u);
                lsh_matches++;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    cand_nid = np.logical_id[s];
                    best_np = p;
                    best_ns = s;
                }
            };

            // Multi-probe LSH across best_seg + neighbor_segs first
            if (view.segment_count > 0u && view.segments != nullptr) {
                uint32_t seg_ids[10];
                uint32_t seg_id_cnt = 0u;
                const uint32_t csid = (best_seg < view.segment_count) ? best_seg : 0u;
                seg_ids[seg_id_cnt++] = csid;
                const PhysicalSegmentV2& cseg = view.segments[csid];
                for (uint32_t n = 0u; n < cseg.neighbor_seg_count && n < 8u && seg_id_cnt < 10u; ++n) {
                    const uint32_t nsid = cseg.neighbor_segs[n];
                    if (nsid < view.segment_count && nsid != csid) seg_ids[seg_id_cnt++] = nsid;
                }
                bool any_ovf = false;
                for (uint32_t si = 0u; si < seg_id_cnt; ++si) {
                    const PhysicalSegmentV2& seg = view.segments[seg_ids[si]];
                    float margins[SEG_LSH_BITS]{};
                    const uint32_t b0 = sc_canon_seg_lsh_bucket(seg, z_in, margins);
                    uint32_t bit1 = 0u, bit2 = 1u;
                    if (margins[bit2] < margins[bit1]) { uint32_t t = bit1; bit1 = bit2; bit2 = t; }
                    for (uint32_t b = 2u; b < SEG_LSH_BITS; ++b) {
                        if (margins[b] < margins[bit1]) { bit2 = bit1; bit1 = b; }
                        else if (margins[b] < margins[bit2]) { bit2 = b; }
                    }
                    const uint32_t probe_buckets[3] = {b0, b0 ^ (1u << bit1), b0 ^ (1u << bit2)};
                    uint32_t probed = 0u;
                    for (uint32_t pi = 0u; pi < 3u; ++pi) {
                        const uint32_t pb = probe_buckets[pi];
                        if ((seg.lsh_overflow_mask & (1u << pb)) != 0u) any_ovf = true;
                        const uint32_t bcnt = (seg.lsh_bucket_count[pb] < SEG_BUCKET_CAP)
                                                  ? seg.lsh_bucket_count[pb]
                                                  : SEG_BUCKET_CAP;
                        for (uint32_t bi = 0u; bi < bcnt; ++bi) {
                            const uint32_t packed = seg.lsh_buckets[pb][bi];
                            if (packed == INVALID_U32) continue;
                            probed++;
                            eval_ingest_node(sc_unpack_node_page(packed), sc_unpack_node_slot(packed));
                        }
                    }
                    if (probed == 0u && seg.active_node_count > 0u) {
                        uint32_t tot_idx = 0u;
                        for (uint32_t b = 0u; b < SEG_LSH_BUCKETS; ++b) tot_idx += seg.lsh_bucket_count[b];
                        if (tot_idx == 0u) need_seg_fallback = true;
                    }
                }
                if (any_ovf && lsh_matches < k_target) need_seg_fallback = true;
            } else {
                need_seg_fallback = true;
            }

            if (need_seg_fallback || cand_nid == 0ULL) {
                uint32_t seg_pages[128];
                const uint32_t sp_cnt = dev_gather_seg_and_neighbor_pages<128u>(view, best_seg, seg_pages);
                for (uint32_t pi = 0u; pi < sp_cnt; ++pi) {
                    const uint32_t p = seg_pages[pi];
                    for (uint32_t s = 0u; s < NODE_PAGE_CAP; ++s) {
                        eval_ingest_node(p, s);
                    }
                }
            }
            if (cand_nid == 0ULL) {
                for (uint32_t p = 0u; p < cur_node_pages; ++p) {
                    for (uint32_t s = 0u; s < NODE_PAGE_CAP; ++s) {
                        eval_ingest_node(p, s);
                    }
                }
            }
            if (cand_nid != 0ULL) {
                min_d = sqrtf(fmaxf(0.0f, best_d2));
                node_matched = (min_d <= view.cfg.geom_unrepresented_thresh);
                best_node_id = node_matched ? cand_nid : 0ULL;
            }
        }
        if (best_np != INVALID_U32 && best_ns < NODE_PAGE_CAP) {
            const NodePage& np = view.node_pages[best_np];
            float best_rw = -1.0f;
            for (uint32_t r = 0u; r < view.region_count && r < MAX_REGIONS_V2; ++r) {
                if (np.region_weights[best_ns][r] > best_rw) {
                    best_rw = np.region_weights[best_ns][r];
                    best_reg = r;
                }
            }
        }

        // 2c. Device-side native trajectory select or create
        uint64_t traj_id = pkt.target_traj_id;
        Handle64 th{};
        bool has_traj = false;
        uint8_t created_traj = 0u;

        if (traj_id != 0ULL) {
            if (dev_id_lookup(view.traj_id_map, view.traj_id_mask, traj_id, th) &&
                th.page_idx < cur_traj_pages && th.slot_idx < TRAJ_PAGE_CAP &&
                view.traj_pages[th.page_idx].generation[th.slot_idx] == th.generation) {
                has_traj = true;
            }
        } else if (view.traj_pages != nullptr) {
            float best_t_aff = 0.62f;
            uint32_t match_tp = INVALID_U32;
            uint32_t match_ts = INVALID_U32;
            for (uint32_t p = 0u; p < cur_traj_pages; ++p) {
                const TrajectoryPage& tp = view.traj_pages[p];
                for (uint32_t s = 0u; s < TRAJ_PAGE_CAP; ++s) {
                    if (tp.logical_id[s] == 0ULL) continue;
                    if (tp.status[s] != static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE)) continue;
                    if (tp.primary_segment_id[s] != best_seg) continue;
                    const float aff = sc_geom_affinity(z_in, tp.z_head[s], nullptr, view.cfg.spatial_sigma);
                    if (aff > best_t_aff) {
                        best_t_aff = aff;
                        match_tp = p;
                        match_ts = s;
                    }
                }
            }
            if (match_tp != INVALID_U32 && match_ts < TRAJ_PAGE_CAP) {
                const TrajectoryPage& tp = view.traj_pages[match_tp];
                traj_id = tp.logical_id[match_ts];
                th = Handle64{traj_id, match_tp, match_ts, tp.generation[match_ts], 0u};
                has_traj = true;
            }
        }

        if (!has_traj) {
            uint32_t tpidx = INVALID_U32;
            uint32_t tsidx = INVALID_U32;
            if (dev_alloc_traj_slot(view, tpidx, tsidx)) {
                if (traj_id == 0ULL) traj_id = dev_alloc_odd_logical_id(view);
                TrajectoryPage& tp = view.traj_pages[tpidx];
                if (traj_id != 0ULL) {
                    const uint32_t rid = (best_reg < view.region_count) ? best_reg : 0u;
                    const RegionV2& reg = view.regions[rid];
                    tp.logical_id[tsidx] = traj_id;
                    tp.root_act_id[tsidx] = 0ULL;
                    tp.head_act_id[tsidx] = 0ULL;
                    tp.branched_from_act_id[tsidx] = 0ULL;
                    tp.parent_traj_id[tsidx] = 0ULL;
                    tp.converged_into_traj_id[tsidx] = 0ULL;
                    tp.primary_region_id[tsidx] = rid;
                    tp.primary_segment_id[tsidx] = best_seg;
                    dev_atomic_set_u8(tp.status, tsidx, static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE));
                    tp.length[tsidx] = 0u;
                    tp.horizon_depth[tsidx] = 0u;
                    tp.max_horizon_budget[tsidx] = (view.max_horizon_cap > 0u) ? min(4u, view.max_horizon_cap) : 4u;
                    tp.revision_count[tsidx] = 0u;
                    tp.fork_children_count[tsidx] = 0u;
                    tp.created_time[tsidx] = pkt.event_time;
                    tp.last_active_time[tsidx] = pkt.event_time;
                    tp.next_ready_time[tsidx] = pkt.event_time;
                    tp.prob_env[tsidx] = 0.5f;
                    tp.energy[tsidx] = 0.85f;
                    tp.priority[tsidx] = 0.60f;
                    tp.eligibility[tsidx] = 1.0f;
                    tp.cadence_scale[tsidx] = 1.0f;
                    tp.temporal_tau[tsidx] = reg.temporal_decay_tau;
                    tp.depth_lambda[tsidx] = 6.0f;
                    tp.uncertainty[tsidx] = 0.45f;
                    tp.cumulative_surprise[tsidx] = 0.0f;
                    tp.expected_info_gain[tsidx] = 0.0f;
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                        tp.z_head[tsidx][d] = z_in[d];
                        tp.z_vel[tsidx][d] = 0.0f;
                    }
                    for (uint32_t c = 0u; c < D_CARRY_V2; ++c) tp.carried_ctx[tsidx][c] = 0.0f;
                    for (uint32_t m = 0u; m < D_MOD_V2; ++m) tp.mod_summary[tsidx][m] = reg.mod_local[m];
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) tp.last_y_pred[tsidx][o] = 0.0f;
                    atomicAdd(&tp.active_count, 1u);
                    __threadfence();

                    Handle64 new_th{traj_id, tpidx, tsidx, tp.generation[tsidx], 0u};
                    if (dev_id_insert_concurrent(view.traj_id_map, view.traj_id_mask, new_th)) {
                        th = new_th;
                        has_traj = true;
                        created_traj = 1u;
                    } else {
                        tp.logical_id[tsidx] = 0ULL;
                        dev_atomic_set_u8(tp.status, tsidx, static_cast<uint8_t>(TrajectoryStatusV2::EMPTY));
                        traj_id = 0ULL;
                    }
                } else {
                    tp.logical_id[tsidx] = 0ULL;
                    dev_atomic_set_u8(tp.status, tsidx, static_cast<uint8_t>(TrajectoryStatusV2::EMPTY));
                }
            }
        }

        // 2d. Allocate real device-side Activation (odd act_id, generation-safe)
        uint64_t act_id = pkt.created_act_id;
        if (act_id == 0ULL) act_id = dev_alloc_odd_logical_id(view);

        uint64_t prev_head = 0ULL;
        uint32_t prev_depth = 0u;
        if (has_traj) {
            prev_head = view.traj_pages[th.page_idx].head_act_id[th.slot_idx];
            Handle64 pah{};
            if (prev_head != 0ULL &&
                dev_id_lookup(view.act_id_map, view.act_id_mask, prev_head, pah) &&
                pah.page_idx < cur_act_pages && pah.slot_idx < ACT_PAGE_CAP) {
                prev_depth = view.act_pages[pah.page_idx].causal_depth[pah.slot_idx];
            }
        }

        uint32_t apidx = INVALID_U32;
        uint32_t asidx = INVALID_U32;
        if (act_id != 0ULL && dev_alloc_act_slot(view, 0u, apidx, asidx)) {
            ActivationPage& ap = view.act_pages[apidx];
            const uint32_t rid = (best_reg < view.region_count) ? best_reg : 0u;
            const RegionV2& reg = view.regions[rid];
            ap.logical_id[asidx] = act_id;
            ap.stage_completed_mask[asidx] = STAGE_INGESTED;
            ap.traj_logical_id[asidx] = traj_id;
            ap.parent_act_id[asidx] = prev_head;
            ap.alt_parent_act_id[asidx] = 0ULL;
            ap.orig_node_logical_id[asidx] = best_node_id;
            ap.orig_geom_version[asidx] = view.current_geom_version;
            ap.segment_id[asidx] = best_seg;
            ap.law_version[asidx] = view.current_law_version;
            ap.causal_depth[asidx] = (prev_head != 0ULL) ? (prev_depth + 1u) : 0u;
            ap.native_time[asidx] = pkt.event_time;
            ap.provenance[asidx] = static_cast<uint8_t>(ProvenanceV2::OBSERVED);
            ap.flags[asidx] = static_cast<uint8_t>(
                ACT_FLAG_HAS_IN |
                (pkt.has_ctx ? ACT_FLAG_HAS_CTX : 0u));
            ap.energy[asidx] = 0.85f;
            ap.phase_re[asidx] = reg.phase_re;
            ap.phase_im[asidx] = reg.phase_im;
            ap.prob_env[asidx] = 0.5f;
            ap.uncertainty[asidx] = 0.45f;
            ap.priority[asidx] = 0.60f;
            ap.credit_weight[asidx] = 1.0f;
            for (uint32_t d = 0u; d < DIM_TILE; ++d) ap.z_geom[asidx][d] = z_in[d];
            for (uint32_t d = 0u; d < D_OBS_V2; ++d) ap.x_obs[asidx][d] = pkt.x_obs[d];
            for (uint32_t d = 0u; d < D_CTX_V2; ++d) ap.c_obs[asidx][d] = pkt.c_obs[d];
            for (uint32_t m = 0u; m < D_MOD_V2; ++m) ap.m_snap[asidx][m] = reg.mod_local[m];
            if (has_traj) {
                const TrajectoryPage& tp = view.traj_pages[th.page_idx];
                for (uint32_t c = 0u; c < D_CARRY_V2; ++c) ap.h_carry[asidx][c] = tp.carried_ctx[th.slot_idx][c];
            }

            if (node_matched && best_np != INVALID_U32 && best_ns < NODE_PAGE_CAP) {
                NodePage& np = view.node_pages[best_np];
                dev_node_local_predict(np, best_ns, pkt.x_obs, ap.y_pred[asidx]);
                np.hit_count[best_ns] += 1ULL;
                np.last_hit_time[best_ns] = pkt.event_time;
                const uint32_t rhead = np.ref_head[best_ns] % NODE_REF_RING;
                np.hist_refs[best_ns][rhead] = NodeRefSlot{
                    act_id, traj_id, apidx, asidx, ap.generation[asidx],
                    static_cast<float>(pkt.event_time)};
                np.ref_head[best_ns] = (rhead + 1u) % NODE_REF_RING;
                if (np.ref_count[best_ns] < NODE_REF_RING) np.ref_count[best_ns]++;
            } else if (view.d_slow_manifold != nullptr) {
                sc_canon_slow_manifold_eval(*view.d_slow_manifold, pkt.x_obs, pkt.c_obs, ap.y_pred[asidx]);
            }
            __threadfence();

            dev_id_insert_concurrent(
                view.act_id_map, view.act_id_mask,
                Handle64{act_id, apidx, asidx, ap.generation[asidx], 0u});
            dev_append_causal_succ(view, prev_head, act_id);

            uint32_t traj_gen = 0u;
            if (has_traj) {
                TrajectoryPage& tp = view.traj_pages[th.page_idx];
                if (tp.root_act_id[th.slot_idx] == 0ULL) tp.root_act_id[th.slot_idx] = act_id;
                tp.head_act_id[th.slot_idx] = act_id;
                tp.length[th.slot_idx] += 1u;
                dev_atomic_set_u8(tp.status, th.slot_idx, static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE));
                tp.last_active_time[th.slot_idx] = pkt.event_time;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    tp.z_vel[th.slot_idx][d] =
                        0.65f * tp.z_vel[th.slot_idx][d] + 0.35f * (z_in[d] - tp.z_head[th.slot_idx][d]);
                    tp.z_head[th.slot_idx][d] = z_in[d];
                }
                traj_gen = tp.generation[th.slot_idx];
            }

            // 2e. Register one-shot PendingPrediction (pred_committed=0 until HIST_ATTN_DEREF commits!)
            uint8_t pp_registered = 0u;
            if (view.d_pending_preds != nullptr && view.pending_pred_cap > 0u) {
                PendingPrediction pp{};
                pp.valid = 1u;
                pp.consumed = 0u;
                pp.is_same_event = pkt.bind_self_conseq;
                pp.provenance = static_cast<uint8_t>(ProvenanceV2::INFERRED);
                pp.pred_committed = 0u;
                pp.learning_pending = 0u;
                pp.event_correlation_id = pkt.event_correlation_id;
                pp.pred_act_id = act_id;
                pp.traj_id = traj_id;
                pp.target_node_id = best_node_id;
                pp.created_time = pkt.event_time;
                pp.expected_time = pkt.event_time + 1.0;
                pp.accept_window = 2.5;
                pp.horizon_step = 1u;
                pp.prob_env = 0.5f;
                pp.uncertainty = 0.45f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) pp.z_pred[d] = z_in[d];
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) pp.y_pred[o] = ap.y_pred[asidx][o];
                for (uint32_t c = 0u; c < D_CTX_V2; ++c) pp.c_ctx[c] = pkt.c_obs[c];

                const uint32_t pp_cnt = (view.d_pending_pred_count != nullptr)
                                            ? min(*view.d_pending_pred_count, view.pending_pred_cap)
                                            : 0u;
                bool placed = false;
                for (uint32_t pi = 0u; pi < pp_cnt; ++pi) {
                    const PendingPrediction& cur = view.d_pending_preds[pi];
                    if (cur.valid == 0u || (cur.consumed != 0u && cur.learning_pending == 0u)) {
                        view.d_pending_preds[pi] = pp;
                        placed = true;
                        break;
                    }
                }
                if (!placed && pp_cnt < view.pending_pred_cap && view.d_pending_pred_count != nullptr) {
                    view.d_pending_preds[pp_cnt] = pp;
                    *view.d_pending_pred_count = pp_cnt + 1u;
                    placed = true;
                }
                pp_registered = placed ? 1u : 0u;
            }

            // 2f. Initialize transaction-scoped d_readouts[slot] keyed by event_correlation_id
            if (view.d_readouts != nullptr) {
                uint32_t target_rs = INVALID_U32;
                if (pkt.event_correlation_id != 0ULL) {
                    for (uint32_t rs = 0u; rs < READOUT_TABLE_CAP; ++rs) {
                        if (view.d_readouts[rs].event_correlation_id == pkt.event_correlation_id) {
                            target_rs = rs;
                            break;
                        }
                    }
                }
                if (target_rs == INVALID_U32) {
                    const uint32_t start_rs = static_cast<uint32_t>(
                        ((pkt.event_correlation_id != 0ULL) ? pkt.event_correlation_id : act_id) % READOUT_TABLE_CAP);
                    for (uint32_t probe = 0u; probe < READOUT_TABLE_CAP; ++probe) {
                        const uint32_t rs = (start_rs + probe) % READOUT_TABLE_CAP;
                        if (view.d_readouts[rs].status == READOUT_EMPTY) {
                            target_rs = rs;
                            break;
                        }
                    }
                    if (target_rs == INVALID_U32) target_rs = start_rs;
                }
                BimodalReadout& ro = view.d_readouts[target_rs];
                ro = BimodalReadout{};
                ro.event_correlation_id = pkt.event_correlation_id;
                ro.act_logical_id = act_id;
                ro.traj_logical_id = traj_id;
                ro.completed_stage = STAGE_INGESTED;
                ro.status = READOUT_PENDING;
                ro.has_horizon2 = 0u;
                ro.grounding_accepted = 0u;
                ro.p_mode1 = 1.0f;
                ro.prob_env = ap.prob_env[asidx];
                ro.confidence = sc_clampf(1.0f - ap.uncertainty[asidx], 0.04f, 0.96f);
                ro.uncertainty = ap.uncertainty[asidx];
                ro.priority = ap.priority[asidx];
            }

            // 2g. Enqueue OP_GEOM_PREDICT_RESOLVE directly on device
            const float nov = sc_clampf(min_d, 0.0f, 1.5f);
            WorkItem w_geom{};
            w_geom.op_type = OP_GEOM_PREDICT_RESOLVE;
            w_geom.dim_group_id = 0u;
            w_geom.segment_id = best_seg;
            w_geom.region_id = rid;
            w_geom.traj_logical_id = traj_id;
            w_geom.act_logical_id = act_id;
            w_geom.node_logical_id = best_node_id;
            w_geom.dep_act_id = act_id;
            w_geom.dep_stage_required = STAGE_INGESTED;
            w_geom.expected_traj_gen = traj_gen;
            w_geom.stage_phase = 0u;
            w_geom.event_correlation_id = pkt.event_correlation_id;
            w_geom.ready_time = pkt.event_time;
            w_geom.expire_time = pkt.event_time + 20.0;
            w_geom.priority = sc_clampf(0.65f + 0.20f * nov, 0.2f, 1.0f);
            w_geom.prob_env = 0.5f;
            w_geom.is_rare_protected = (nov > view.cfg.geom_unrepresented_thresh) ? 1u : 0u;
            w_geom.horizon_step = 0u;
            w_geom.flags = WFLAG_RESOLVE_HEAD;
            append_frontier_in(w_geom);

            res.act_logical_id = act_id;
            res.traj_logical_id = traj_id;
            res.node_logical_id = best_node_id;
            res.accepted = 1u;
            res.created_traj = created_traj;
            res.pending_pred_registered = pp_registered;
            res.pad = 0u;
        }
    }

    if (view.d_ingress_result != nullptr) *view.d_ingress_result = res;
    if (view.d_ingress_frontier_count != nullptr) *view.d_ingress_frontier_count = f_cursor;
    __threadfence();
}

// ============================================================================
// SINGLE-BATCH __global__ WRAPPERS (Share 100% logic with dev_exec_*!)
// ============================================================================
__launch_bounds__(32)
__global__ void k_cuda_geom_predict_resolve(CudaDeviceArenaView view, WorkBatchHeader batch) {
    dev_exec_geom_predict_resolve(view, batch, blockIdx.x);
}
__launch_bounds__(32)
__global__ void k_cuda_hist_attn_deref(CudaDeviceArenaView view, WorkBatchHeader batch) {
    dev_exec_hist_attn_deref(view, batch, blockIdx.x);
}
__launch_bounds__(32)
__global__ void k_cuda_frontier_propagate_and_fork(CudaDeviceArenaView view, WorkBatchHeader batch) {
    dev_exec_frontier_propagate_and_fork(view, batch, blockIdx.x);
}
__launch_bounds__(32)
__global__ void k_cuda_weak_fork_eval(CudaDeviceArenaView view, WorkBatchHeader batch) {
    dev_exec_weak_fork_eval(view, batch, blockIdx.x);
}
__launch_bounds__(32)
__global__ void k_cuda_retro_causal_traverse(CudaDeviceArenaView view, WorkBatchHeader batch) {
    dev_exec_retro_causal_traverse(view, batch, blockIdx.x);
}
__launch_bounds__(32)
__global__ void k_cuda_plasticity_geom_and_propose(CudaDeviceArenaView view, WorkBatchHeader batch) {
    dev_exec_plasticity_geom_and_propose(view, batch, blockIdx.x);
}
__launch_bounds__(32)
__global__ void k_cuda_segment_msg_deliver(CudaDeviceArenaView view, WorkBatchHeader batch) {
    dev_exec_segment_msg_deliver(view, batch, blockIdx.x);
}

// ============================================================================
// KERNEL 10: k_cuda_quiet_consolidate (Device-Resident Endogenous Quiet)
// ============================================================================
// 256-thread cooperative block (8 warps):
//   1. Region modulation & law update (sc_canon_update_region_mod_and_laws)
//   2. Stratified SlowManifoldV2 Adam replay (up to 16 grounded observed acts,
//      SLOW_RANK_V2=24 mapped 1:1 to warp 0 lanes 0..23)
//   3. Dormant/interrupted trajectory reactivation + weak-fork recombination +
//      terminal trajectory slot reclamation when approaching capacity
//   4. Parallel 256-thread hot->cold ColdSummaryPage archival (eliminates
//      O(N_act * N_traj) 1-thread stall!) + parallel node fatigue decay (*= 0.92f)
//      + MORPHO_DORMANT_PRUNE emission
// ============================================================================
__device__ void dev_exec_quiet_consolidate(
    const CudaDeviceArenaView& view,
    uint32_t reg_id_in,
    uint32_t seg_id_in,
    uint32_t dim_group_id,
    double native_time,
    bool enqueue_to_frontier_in)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t nthreads = blockDim.x;
    const uint32_t lane = tid & 31u;
    const uint32_t reg_id = (reg_id_in < view.region_count && reg_id_in < MAX_REGIONS_V2) ? reg_id_in : 0u;
    const uint32_t freeze = view.cfg.global_freeze_mask |
                            ((view.regions != nullptr && reg_id < view.region_count) ? view.regions[reg_id].freeze_mask : 0u);
    const uint32_t cur_act_pages = dev_act_page_count(view);
    const uint32_t cur_traj_pages = dev_traj_page_count(view);
    const uint32_t cur_node_pages = dev_node_page_count(view);

    // 1. Region modulation & law adaptation
    if (tid == 0u && view.regions != nullptr && reg_id < view.region_count) {
        if ((freeze & FREEZE_CONSOLIDATION) == 0u) {
            sc_canon_update_region_mod_and_laws(
                view.regions[reg_id], 0.0f, 0.0f, 0.10f, 0.10f, 1.0f,
                view.cfg.global_mod_override, freeze);
        }
    }
    __syncthreads();

    // 2. Stratified SlowManifoldV2 Adam replay (SLOW_RANK_V2=24 mapped 1:1 to warp 0 lanes 0..23)
    __shared__ uint32_t s_ap[16];
    __shared__ uint32_t s_as[16];
    __shared__ uint32_t s_nsamples;
    __shared__ float s_x[D_OBS_V2];
    __shared__ float s_c[D_CTX_V2];
    __shared__ float s_y[D_OUT_V2];
    __shared__ float s_h[SLOW_RANK_V2];
    __shared__ float s_th_vx[SLOW_RANK_V2];
    __shared__ float s_th_wc[SLOW_RANK_V2];
    __shared__ float s_err[D_OUT_V2];
    __shared__ float s_dh[SLOW_RANK_V2];

    if (tid == 0u) {
        s_nsamples = 0u;
        if ((freeze & FREEZE_CONSOLIDATION) == 0u &&
            (freeze & FREEZE_WEIGHTS) == 0u &&
            view.d_slow_manifold != nullptr &&
            view.act_pages != nullptr && cur_act_pages > 0u) {
            uint64_t seen_nodes[16]{};
            uint32_t seen_cnt = 0u;
            const uint32_t qcur = (view.d_quiet_cursor != nullptr) ? *view.d_quiet_cursor : 0u;
            const uint32_t stride = (ACT_PAGE_CAP / 8u > 1u) ? (ACT_PAGE_CAP / 8u) : 1u;
            for (uint32_t pi = 0u; pi < cur_act_pages && s_nsamples < 16u; ++pi) {
                const uint32_t p = (qcur + pi) % cur_act_pages;
                const ActivationPage& ap = view.act_pages[p];
                if (ap.is_imagined_page != 0u) continue;
                const uint32_t start = static_cast<uint32_t>((view.d_slow_manifold->step_count + qcur + p) % stride);
                for (uint32_t s = start; s < ACT_PAGE_CAP && s_nsamples < 16u; s += stride) {
                    if (ap.logical_id[s] == 0ULL || (ap.flags[s] & ACT_FLAG_HAS_OUT) == 0u) continue;
                    const uint64_t nid = ap.orig_node_logical_id[s];
                    bool dup = false;
                    for (uint32_t k = 0u; k < seen_cnt; ++k) {
                        if (seen_nodes[k] == nid) { dup = true; break; }
                    }
                    if (dup && (ap.flags[s] & ACT_FLAG_PINNED_EXC) == 0u) continue;
                    if (seen_cnt < 16u) seen_nodes[seen_cnt++] = nid;
                    s_ap[s_nsamples] = p;
                    s_as[s_nsamples] = s;
                    s_nsamples++;
                }
            }
        }
    }
    __syncthreads();

    if (tid < 32u && s_nsamples > 0u && view.d_slow_manifold != nullptr) {
        SlowManifoldV2& sm = *view.d_slow_manifold;
        const float lr = sc_clampf(view.cfg.quiet_consol_lr, 1e-5f, 0.05f);
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-6f;

        for (uint32_t si = 0u; si < s_nsamples; ++si) {
            const ActivationPage& ap = view.act_pages[s_ap[si]];
            const uint32_t as = s_as[si];
            if (lane < D_OBS_V2) s_x[lane] = ap.x_obs[as][lane];
            if (lane < D_CTX_V2) s_c[lane] = ap.c_obs[as][lane];
            if (lane < D_OUT_V2) s_y[lane] = ap.y_outcome[as][lane];
            __syncwarp();

            // Forward pass: lanes 0..23 compute h[r] = tanh(V[r]*x) * tanh(W[r]*c)
            if (lane < SLOW_RANK_V2) {
                float vx = 0.0f;
                float wc = 0.0f;
                for (uint32_t i = 0u; i < D_OBS_V2; ++i) vx += sm.V[lane][i] * s_x[i];
                for (uint32_t j = 0u; j < D_CTX_V2; ++j) wc += sm.W[lane][j] * s_c[j];
                const float tvx = tanhf(vx);
                const float twc = tanhf(wc);
                s_th_vx[lane] = tvx;
                s_th_wc[lane] = twc;
                s_h[lane] = tvx * twc;
            }
            __syncwarp();

            // Output pass: lanes 0..15 compute output & error gradient
            if (lane < D_OUT_V2) {
                float acc = sm.b[lane];
                for (uint32_t r = 0u; r < SLOW_RANK_V2; ++r) acc += sm.U[lane][r] * s_h[r];
                const float yp = tanhf(acc);
                s_err[lane] = (yp - s_y[lane]) * (1.0f - yp * yp);
            }
            __syncwarp();

            // Backprop into hidden rank r BEFORE updating U
            if (lane < SLOW_RANK_V2) {
                float dh = 0.0f;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) dh += sm.U[o][lane] * s_err[o];
                s_dh[lane] = dh;
            }
            __syncwarp();

            const float t_step = static_cast<float>(sm.step_count + 1ULL);
            const float bc1 = 1.0f - powf(beta1, t_step);
            const float bc2 = 1.0f - powf(beta2, t_step);
            const float inv_bc1 = (bc1 > 1e-6f) ? (1.0f / bc1) : 1.0f;
            const float inv_bc2 = (bc2 > 1e-6f) ? (1.0f / bc2) : 1.0f;

            // Update U & b (lanes 0..15) and V & W (lanes 0..23) in parallel (disjoint arrays!)
            if (lane < D_OUT_V2) {
                const float gb = sc_clampf(s_err[lane], -2.0f, 2.0f);
                sm.mb[lane] = beta1 * sm.mb[lane] + (1.0f - beta1) * gb;
                sm.vb[lane] = beta2 * sm.vb[lane] + (1.0f - beta2) * gb * gb;
                const float mhat = sm.mb[lane] * inv_bc1;
                const float vhat = sm.vb[lane] * inv_bc2;
                sm.b[lane] = sc_clampf(sm.b[lane] - lr * mhat / (sqrtf(fmaxf(vhat, 0.0f)) + eps), -2.0f, 2.0f);

                for (uint32_t r = 0u; r < SLOW_RANK_V2; ++r) {
                    const float gu = sc_clampf(s_err[lane] * s_h[r], -2.0f, 2.0f);
                    sm.mU[lane][r] = beta1 * sm.mU[lane][r] + (1.0f - beta1) * gu;
                    sm.vU[lane][r] = beta2 * sm.vU[lane][r] + (1.0f - beta2) * gu * gu;
                    const float mu = sm.mU[lane][r] * inv_bc1;
                    const float vu = sm.vU[lane][r] * inv_bc2;
                    sm.U[lane][r] = sc_clampf(sm.U[lane][r] - lr * mu / (sqrtf(fmaxf(vu, 0.0f)) + eps), -2.0f, 2.0f);
                }
            }
            if (lane < SLOW_RANK_V2) {
                const float dh = s_dh[lane];
                const float tvx = s_th_vx[lane];
                const float twc = s_th_wc[lane];
                const float dvx = dh * twc * (1.0f - tvx * tvx);
                const float dwc = dh * tvx * (1.0f - twc * twc);
                for (uint32_t i = 0u; i < D_OBS_V2; ++i) {
                    const float gv = sc_clampf(dvx * s_x[i], -2.0f, 2.0f);
                    sm.mV[lane][i] = beta1 * sm.mV[lane][i] + (1.0f - beta1) * gv;
                    sm.vV[lane][i] = beta2 * sm.vV[lane][i] + (1.0f - beta2) * gv * gv;
                    const float mv = sm.mV[lane][i] * inv_bc1;
                    const float vv = sm.vV[lane][i] * inv_bc2;
                    sm.V[lane][i] = sc_clampf(sm.V[lane][i] - lr * mv / (sqrtf(fmaxf(vv, 0.0f)) + eps), -2.0f, 2.0f);
                }
                for (uint32_t j = 0u; j < D_CTX_V2; ++j) {
                    const float gw = sc_clampf(dwc * s_c[j], -2.0f, 2.0f);
                    sm.mW[lane][j] = beta1 * sm.mW[lane][j] + (1.0f - beta1) * gw;
                    sm.vW[lane][j] = beta2 * sm.vW[lane][j] + (1.0f - beta2) * gw * gw;
                    const float mw = sm.mW[lane][j] * inv_bc1;
                    const float vw = sm.vW[lane][j] * inv_bc2;
                    sm.W[lane][j] = sc_clampf(sm.W[lane][j] - lr * mw / (sqrtf(fmaxf(vw, 0.0f)) + eps), -2.0f, 2.0f);
                }
            }
            if (lane == 0u) {
                sm.step_count++;
                sm.maturity = sc_clampf(sm.maturity + 0.01f, 0.0f, 1.0f);
            }
            __syncwarp();
        }
    }

    __syncthreads();

    // 3. Dormant/interrupted reactivation + weak-fork recombination + terminal reclamation
    if (tid == 0u && view.traj_pages != nullptr && cur_traj_pages > 0u) {
        uint32_t reactivated = 0u;
        for (uint32_t p = 0u; p < cur_traj_pages && reactivated < 2u; ++p) {
            TrajectoryPage& tp = view.traj_pages[p];
            for (uint32_t s = 0u; s < TRAJ_PAGE_CAP && reactivated < 2u; ++s) {
                if (tp.logical_id[s] == 0ULL) continue;
                const uint8_t tst = tp.status[s];
                if (tst != static_cast<uint8_t>(TrajectoryStatusV2::DORMANT) &&
                    tst != static_cast<uint8_t>(TrajectoryStatusV2::INTERRUPTED)) continue;
                const uint32_t tseg = tp.primary_segment_id[s];
                const float inbox_e = (tseg < view.segment_count && view.segments != nullptr)
                                          ? view.segments[tseg].inbox_energy : 0.0f;
                if (tp.eligibility[s] > 0.12f || tp.cumulative_surprise[s] > 0.20f || inbox_e > 0.15f) {
                    tp.status[s] = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
                    tp.horizon_depth[s] = 0u;
                    tp.energy[s] = fmaxf(tp.energy[s], 0.45f);
                    tp.prob_env[s] = fmaxf(tp.prob_env[s], 0.35f);
                    tp.next_ready_time[s] = native_time;

                    Handle64 hah{};
                    if (tp.head_act_id[s] != 0ULL &&
                        dev_id_lookup(view.act_id_map, view.act_id_mask, tp.head_act_id[s], hah) &&
                        hah.page_idx < cur_act_pages && hah.slot_idx < ACT_PAGE_CAP) {
                        dev_atomic_or_u8(view.act_pages[hah.page_idx].flags, hah.slot_idx, ACT_FLAG_REACTIVATED);
                    }

                    WorkItem wake{};
                    wake.op_type = OP_FRONTIER_PROPAGATE;
                    wake.dim_group_id = static_cast<uint16_t>(dim_group_id);
                    wake.segment_id = tseg;
                    wake.region_id = tp.primary_region_id[s];
                    wake.traj_logical_id = tp.logical_id[s];
                    wake.act_logical_id = tp.head_act_id[s];
                    wake.expected_traj_gen = tp.generation[s];
                    wake.stage_phase = 1u;
                    wake.ready_time = native_time;
                    wake.expire_time = native_time + 30.0;
                    wake.priority = sc_clampf(tp.priority[s] + 0.10f, 0.1f, 0.95f);
                    wake.prob_env = tp.prob_env[s];

                    if (enqueue_to_frontier_in && view.d_frontier_in_count != nullptr) {
                        const uint32_t dst = atomicAdd(view.d_frontier_in_count, 1u);
                        if (dst < view.frontier_cap && view.frontier_in != nullptr) {
                            view.frontier_in[dst] = wake;
                            if (view.d_min_next_ready_time != nullptr) {
                                dev_atomic_min_f64(view.d_min_next_ready_time, wake.ready_time);
                            }
                            if (view.d_stats != nullptr) {
                                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_enqueued), 1ULL);
                            }
                        }
                    } else if (view.d_next_frontier_count != nullptr) {
                        const uint32_t dst = atomicAdd(view.d_next_frontier_count, 1u);
                        if (dst < view.frontier_cap && view.frontier_out != nullptr) {
                            view.frontier_out[dst] = wake;
                            if (view.d_min_next_ready_time != nullptr) {
                                dev_atomic_min_f64(view.d_min_next_ready_time, wake.ready_time);
                            }
                            if (view.d_stats != nullptr) {
                                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_enqueued), 1ULL);
                            }
                        }
                    }
                    reactivated++;
                }
            }
        }

        // Weak-fork recombination (bounded scan)
        uint32_t recombined = 0u;
        for (uint32_t p = 0u; p < cur_traj_pages && recombined < 2u; ++p) {
            TrajectoryPage& tp = view.traj_pages[p];
            for (uint32_t s = 0u; s < TRAJ_PAGE_CAP && recombined < 2u; ++s) {
                if (tp.logical_id[s] == 0ULL ||
                    tp.status[s] != static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE) ||
                    tp.energy[s] < 0.30f) continue;
                const uint32_t wseg = tp.primary_segment_id[s];
                for (uint32_t s2 = 0u; s2 < TRAJ_PAGE_CAP; ++s2) {
                    if (s2 == s || tp.logical_id[s2] == 0ULL ||
                        tp.status[s2] != static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) ||
                        tp.primary_segment_id[s2] != wseg) continue;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) dot += tp.z_head[s][d] * tp.z_head[s2][d];
                    if (dot > 0.85f) {
                        tp.energy[s2] = sc_clampf(tp.energy[s2] + 0.10f * tp.energy[s], 0.1f, 1.0f);
                        tp.prob_env[s2] = sc_clampf(tp.prob_env[s2] + 0.05f * tp.prob_env[s], 0.05f, 0.96f);
                        tp.status[s] = static_cast<uint8_t>(TrajectoryStatusV2::CONVERGED);
                        tp.converged_into_traj_id[s] = tp.logical_id[s2];
                        if (view.d_stats != nullptr) {
                            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->convergence_events), 1ULL);
                        }
                        recombined++;
                        break;
                    }
                }
            }
        }

        // Terminal trajectory slot reclamation when approaching capacity
        const uint32_t traj_reclaim_thresh = ((view.traj_page_cap * 3u) / 4u > 2u) ? ((view.traj_page_cap * 3u) / 4u) : 2u;
        if (cur_traj_pages >= traj_reclaim_thresh) {
            uint32_t reclaimed = 0u;
            for (uint32_t p = 0u; p < cur_traj_pages && reclaimed < 16u; ++p) {
                TrajectoryPage& tp = view.traj_pages[p];
                for (uint32_t s = 0u; s < TRAJ_PAGE_CAP && reclaimed < 16u; ++s) {
                    if (tp.logical_id[s] == 0ULL) continue;
                    const uint8_t tst = tp.status[s];
                    const bool is_term =
                        (tst == static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED)) ||
                        (tst == static_cast<uint8_t>(TrajectoryStatusV2::DEAD_END)) ||
                        (tst == static_cast<uint8_t>(TrajectoryStatusV2::CONVERGED));
                    const bool is_stale_dormant =
                        (tst == static_cast<uint8_t>(TrajectoryStatusV2::DORMANT)) &&
                        (tp.energy[s] <= view.cfg.weak_fork_expire_thresh) &&
                        ((native_time - tp.last_active_time[s]) > 15.0);
                    if (is_term || is_stale_dormant) {
                        dev_id_erase_concurrent(view.traj_id_map, view.traj_id_mask, tp.logical_id[s]);
                        tp.logical_id[s] = 0ULL;
                        tp.status[s] = static_cast<uint8_t>(TrajectoryStatusV2::EMPTY);
                        tp.generation[s]++;
                        if (tp.active_count > 0u) tp.active_count--;
                        reclaimed++;
                    }
                }
            }
        }
    }
    __syncthreads();

    // 4. Parallel 256-thread hot -> cold ColdSummaryPage archival + parallel node fatigue decay
    __shared__ uint32_t s_arch_p[32];
    __shared__ uint32_t s_arch_s[32];
    __shared__ uint64_t s_arch_aid[32];
    __shared__ uint32_t s_arch_prot[32];
    __shared__ uint32_t s_arch_cnt;

    const uint32_t qcur = (view.d_quiet_cursor != nullptr) ? *view.d_quiet_cursor : 0u;
    const uint32_t act_reclaim_thresh = ((view.act_page_cap * 3u) / 4u > 2u) ? ((view.act_page_cap * 3u) / 4u) : 2u;

    if (tid == 0u) s_arch_cnt = 0u;
    if (tid < 32u) s_arch_prot[tid] = 0u;
    __syncthreads();

    if ((freeze & FREEZE_CONSOLIDATION) == 0u &&
        view.act_pages != nullptr && cur_act_pages >= act_reclaim_thresh && cur_act_pages > 0u) {
        // Phase 4a: Parallel scan across 256 threads from rotating page cursor to collect up to 32 candidates
        const uint32_t start_page = qcur % cur_act_pages;
        const uint32_t total_act_slots = cur_act_pages * ACT_PAGE_CAP;
        for (uint32_t base = 0u; base < total_act_slots; base += nthreads) {
            if (s_arch_cnt >= 32u) break;
            const uint32_t idx = base + tid;
            if (idx < total_act_slots) {
                const uint32_t p = (start_page + (idx / ACT_PAGE_CAP)) % cur_act_pages;
                const uint32_t s = idx % ACT_PAGE_CAP;
                const ActivationPage& ap = view.act_pages[p];
                const uint64_t aid = ap.logical_id[s];
                if (aid != 0ULL && aid != UINT64_MAX &&
                    (ap.flags[s] & ACT_FLAG_PINNED_EXC) == 0u &&
                    (ap.is_imagined_page != 0u || (native_time - ap.native_time[s]) >= 10.0)) {
                    Handle64 ah{};
                    const bool pinned_h = dev_id_lookup(view.act_id_map, view.act_id_mask, aid, ah) &&
                                          ((ah.flags & HFLAG_PINNED_EXCEPTION) != 0u);
                    if (!pinned_h) {
                        const uint32_t cidx = atomicAdd(&s_arch_cnt, 1u);
                        if (cidx < 32u) {
                            s_arch_p[cidx] = p;
                            s_arch_s[cidx] = s;
                            s_arch_aid[cidx] = aid;
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();

        const uint32_t cand_cnt = min(s_arch_cnt, 32u);
        if (cand_cnt > 0u) {
            // Phase 4b: Parallel protection check against PendingPredictions
            if (view.d_pending_preds != nullptr) {
                const uint32_t pp_lim = (view.d_pending_pred_count != nullptr)
                                            ? min(*view.d_pending_pred_count, view.pending_pred_cap)
                                            : 0u;
                for (uint32_t pi = tid; pi < pp_lim; pi += nthreads) {
                    const PendingPrediction& pp = view.d_pending_preds[pi];
                    if (pp.valid == 0u) continue;
                    const uint64_t paid = pp.pred_act_id;
                    for (uint32_t c = 0u; c < cand_cnt; ++c) {
                        if (s_arch_aid[c] == paid) s_arch_prot[c] = 1u;
                    }
                }
            }
            // Phase 4c: Parallel protection check against live trajectories (256 threads -> O(N_traj/256)!)
            if (view.traj_pages != nullptr && cur_traj_pages > 0u) {
                const uint32_t total_traj_slots = cur_traj_pages * TRAJ_PAGE_CAP;
                for (uint32_t ti = tid; ti < total_traj_slots; ti += nthreads) {
                    const TrajectoryPage& tp = view.traj_pages[ti / TRAJ_PAGE_CAP];
                    const uint32_t ts = ti % TRAJ_PAGE_CAP;
                    if (tp.logical_id[ts] == 0ULL) continue;
                    const uint8_t tst = tp.status[ts];
                    if (tst == static_cast<uint8_t>(TrajectoryStatusV2::EMPTY) ||
                        tst == static_cast<uint8_t>(TrajectoryStatusV2::EXPIRED)) continue;
                    const uint64_t r_id = tp.root_act_id[ts];
                    const uint64_t h_id = tp.head_act_id[ts];
                    const uint64_t b_id = tp.branched_from_act_id[ts];
                    for (uint32_t c = 0u; c < cand_cnt; ++c) {
                        const uint64_t aid = s_arch_aid[c];
                        if (aid == r_id || aid == h_id || aid == b_id) {
                            s_arch_prot[c] = 1u;
                        }
                    }
                }
            }
            __syncthreads();

            // Phase 4d: Thread 0 commits up to 16 unprotected candidates to ColdSummaryPage
            if (tid == 0u) {
                uint32_t archived = 0u;
                for (uint32_t c = 0u; c < cand_cnt && archived < 16u; ++c) {
                    if (s_arch_prot[c] != 0u) continue;
                    const uint32_t p = s_arch_p[c];
                    const uint32_t s = s_arch_s[c];
                    const uint64_t aid = s_arch_aid[c];
                    ActivationPage& ap = view.act_pages[p];
                    if (ap.logical_id[s] != aid) continue;

                    if ((ap.is_imagined_page == 0u || ap.consequence_mag[s] > 0.1f) &&
                        view.cold_pages != nullptr && view.d_cold_page_count != nullptr) {
                        uint32_t ccnt = min(*view.d_cold_page_count, view.cold_page_cap);
                        if (ccnt == 0u || view.cold_pages[ccnt - 1u].count >= COLD_PAGE_CAP) {
                            if (ccnt < view.cold_page_cap) {
                                ColdSummaryPage& ncp = view.cold_pages[ccnt];
                                ncp.page_idx = ccnt;
                                ncp.count = 0u;
                                *view.d_cold_page_count = ccnt + 1u;
                                ccnt++;
                            }
                        }
                        if (ccnt > 0u && view.cold_pages[ccnt - 1u].count < COLD_PAGE_CAP) {
                            ColdSummaryPage& cp = view.cold_pages[ccnt - 1u];
                            const uint32_t cs = cp.count++;
                            cp.act_logical_id[cs] = aid;
                            cp.traj_logical_id[cs] = ap.traj_logical_id[s];
                            cp.orig_node_logical_id[cs] = ap.orig_node_logical_id[s];
                            cp.orig_geom_version[cs] = ap.orig_geom_version[s];
                            cp.native_time[cs] = ap.native_time[s];
                            cp.provenance[cs] = ap.provenance[s];
                            cp.credit_weight[cs] = ap.credit_weight[s];
                            cp.consequence_mag[cs] = ap.consequence_mag[s];
                            for (uint32_t d = 0u; d < DIM_TILE; ++d) cp.z_geom[cs][d] = ap.z_geom[s][d];
                            for (uint32_t m = 0u; m < D_MOD_V2; ++m) cp.m_snap[cs][m] = ap.m_snap[s][m];
                            for (uint32_t o = 0u; o < D_OUT_V2; ++o) cp.y_outcome[cs][o] = ap.y_outcome[s][o];
                            if (view.d_stats != nullptr) {
                                atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->cold_summaries_written), 1ULL);
                            }
                        }
                    }

                    dev_id_erase_concurrent(view.act_id_map, view.act_id_mask, aid);
                    ap.logical_id[s] = 0ULL;
                    ap.generation[s]++;
                    if (ap.used_count > 0u) ap.used_count--;
                    if (view.d_stats != nullptr) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->hot_acts_reclaimed), 1ULL);
                    }
                    archived++;
                }
            }
        }
    }
    __syncthreads();

    // 4e. Parallel 256-thread local segment node fatigue decay & MORPHO_DORMANT_PRUNE emission
    const uint32_t seg_id = (seg_id_in < view.segment_count && seg_id_in < MAX_SEGMENTS_V2)
                                ? seg_id_in
                                : (view.segment_count > 0u ? (qcur % view.segment_count) : 0u);
    if (view.segments != nullptr && seg_id < view.segment_count && view.node_pages != nullptr) {
        const PhysicalSegmentV2& seg = view.segments[seg_id];
        const uint32_t lp_cnt = (seg.local_page_count < 8u) ? seg.local_page_count : 8u;
        const uint32_t total_slots = lp_cnt * NODE_PAGE_CAP;
        for (uint32_t idx = tid; idx < total_slots; idx += nthreads) {
            const uint32_t lp = idx / NODE_PAGE_CAP;
            const uint32_t s = idx % NODE_PAGE_CAP;
            const uint32_t pidx = seg.local_node_pages[lp];
            if (pidx >= cur_node_pages) continue;
            NodePage& np = view.node_pages[pidx];
            if (np.status[s] != static_cast<uint8_t>(NodeStatusV2::ACTIVE)) continue;
            np.fatigue[s] *= 0.92f;
            if ((freeze & FREEZE_MORPHO_TOPO) == 0u &&
                np.hit_count[s] <= 1ULL &&
                (native_time - np.last_hit_time[s]) > 150.0 &&
                view.proposals != nullptr && view.d_proposal_count != nullptr) {
                const uint32_t dst = atomicAdd(view.d_proposal_count, 1u);
                if (dst < view.proposal_cap) {
                    MorphoProposal dp{};
                    dp.kind = MORPHO_DORMANT_PRUNE;
                    dp.segment_id = np.segment_id[s];
                    dp.region_id = reg_id;
                    dp.primary_node_id = np.logical_id[s];
                    dp.score = 0.5f;
                    view.proposals[dst] = dp;
                    if (view.d_stats != nullptr) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->morpho_proposals_emitted), 1ULL);
                    }
                } else if (view.d_stats != nullptr) {
                    atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->morpho_proposals_dropped), 1ULL);
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        if (view.d_quiet_cursor != nullptr) (*view.d_quiet_cursor)++;
        if (view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->total_ops_executed), 1ULL);
        }
    }
    __syncthreads();
}

__launch_bounds__(256)
__global__ void k_cuda_quiet_consolidate(CudaDeviceArenaView view, WorkBatchHeader batch) {
    if (blockIdx.x >= batch.item_count) return;
    __shared__ WorkItem s_item;
    if (threadIdx.x == 0u) s_item = view.frontier_compacted[batch.item_offset + blockIdx.x];
    __syncthreads();
    dev_exec_quiet_consolidate(view, s_item.region_id, s_item.segment_id, s_item.dim_group_id,
                               batch.batch_native_time, false);
}

// ============================================================================
// KERNEL 11: k_cuda_commit_morpho_local (Device-Resident Local Morphogenesis)
// ============================================================================
// Commits MORPHO_SPROUT_SHADOW, MORPHO_SPAWN_EDGE, MORPHO_DORMANT_PRUNE,
// MORPHO_PIN_EXCEPTION, MORPHO_SPLIT_BIMODAL, MORPHO_EXPAND_DIM inside
// pre-allocated VRAM pools; compacts ONLY MORPHO_MERGE_EQUIV or pool/IdMap-full
// overflow proposals into proposals[0..d_host_overflow_count).
// Launch: gridDim.x = 1, blockDim.x = 32.
// ============================================================================
__device__ void dev_commit_morpho_local(const CudaDeviceArenaView& view) {
    if (threadIdx.x != 0u) return;
    if (view.proposals == nullptr || view.d_proposal_count == nullptr) {
        if (view.d_host_overflow_count != nullptr) *view.d_host_overflow_count = 0u;
        return;
    }
    const uint32_t n = min(*view.d_proposal_count, view.proposal_cap);
    if (n == 0u) {
        if (view.d_host_overflow_count != nullptr) *view.d_host_overflow_count = 0u;
        return;
    }

    // Canonical insertion sort by (kind, primary_node_id, secondary_node_id, trigger_act_id)
    for (uint32_t i = 1u; i < n; ++i) {
        const MorphoProposal key = view.proposals[i];
        int j = static_cast<int>(i) - 1;
        while (j >= 0) {
            const MorphoProposal& cur = view.proposals[j];
            bool greater = false;
            if (cur.kind != key.kind) greater = (cur.kind > key.kind);
            else if (cur.primary_node_id != key.primary_node_id) greater = (cur.primary_node_id > key.primary_node_id);
            else if (cur.secondary_node_id != key.secondary_node_id) greater = (cur.secondary_node_id > key.secondary_node_id);
            else greater = (cur.trigger_act_id > key.trigger_act_id);
            if (!greater) break;
            view.proposals[j + 1] = cur;
            j--;
        }
        view.proposals[j + 1] = key;
    }

    const double cur_t = (view.d_native_time != nullptr && *view.d_native_time > view.current_native_time)
                             ? *view.d_native_time
                             : view.current_native_time;
    uint32_t overflow_cnt = 0u;

    for (uint32_t i = 0u; i < n; ++i) {
        const MorphoProposal prop = view.proposals[i];
        if (prop.kind == MORPHO_NONE) continue;
        if (i > 0u) {
            const MorphoProposal& prev = view.proposals[i - 1u];
            if (prev.kind == prop.kind &&
                prev.primary_node_id == prop.primary_node_id &&
                prev.secondary_node_id == prop.secondary_node_id &&
                prop.primary_node_id != 0ULL) {
                continue;
            }
        }

        const uint32_t rid = (prop.region_id < view.region_count && prop.region_id < MAX_REGIONS_V2) ? prop.region_id : 0u;
        const uint32_t freeze = view.cfg.global_freeze_mask |
                                ((view.regions != nullptr && rid < view.region_count) ? view.regions[rid].freeze_mask : 0u);

        switch (prop.kind) {
            case MORPHO_MERGE_EQUIV: {
                // Global equivalence merge always compacts to host overflow
                view.proposals[overflow_cnt++] = prop;
                break;
            }
            case MORPHO_SPROUT_SHADOW: {
                if ((freeze & FREEZE_MORPHO_TOPO) != 0u) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                const uint32_t seg = (prop.segment_id < view.segment_count && prop.segment_id < MAX_SEGMENTS_V2)
                                         ? prop.segment_id : 0u;
                uint32_t pidx = INVALID_U32, sidx = INVALID_U32;
                if (!dev_alloc_node_slot(view, seg, pidx, sidx)) {
                    view.proposals[overflow_cnt++] = prop;
                    break;
                }
                NodePage& np = view.node_pages[pidx];
                const uint64_t nid = dev_alloc_odd_logical_id(view);
                const uint32_t gen = (np.generation[sidx] + 1u > 1u) ? (np.generation[sidx] + 1u) : 1u;
                if (nid == 0ULL ||
                    !dev_id_insert_concurrent(view.node_id_map, view.node_id_mask, Handle64{nid, pidx, sidx, gen, 0u})) {
                    view.proposals[overflow_cnt++] = prop;
                    break;
                }
                const uint32_t gver = (view.d_geom_version != nullptr) ? *view.d_geom_version : view.current_geom_version;
                np.logical_id[sidx] = nid;
                np.generation[sidx] = gen;
                np.segment_id[sidx] = seg;
                np.geom_version[sidx] = gver;
                np.remap_target_id[sidx] = 0ULL;
                np.status[sidx] = static_cast<uint8_t>(NodeStatusV2::TENTATIVE_SHADOW);
                np.has_ctx[sidx] = prop.has_ctx;
                np.local_dim[sidx] = 2u;
                np.dim_group_count[sidx] = 1u;
                np.active_count++;

                float en2 = 0.0f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    np.embed[sidx][d] = prop.z_target[d];
                    en2 += prop.z_target[d] * prop.z_target[d];
                }
                if (en2 > 1e-10f) {
                    const float inv = 1.0f / sqrtf(en2);
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) np.embed[sidx][d] *= inv;
                }
                for (uint32_t d = 0u; d < D_OBS_V2; ++d) np.w_x[sidx][d] = prop.x_proto[d];
                for (uint32_t d = 0u; d < D_CTX_V2; ++d) np.w_c[sidx][d] = prop.c_proto[d];
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    np.y_proto[sidx][o] = prop.y_target[o];
                    np.y_alt[sidx][o] = prop.y_target[o];
                }
                np.alt_weight[sidx] = 0.0f;
                for (uint32_t r = 0u; r < MAX_REGIONS_V2; ++r) np.region_weights[sidx][r] = 0.0f;
                np.region_weights[sidx][rid] = 1.0f;
                np.maturity[sidx] = 0.15f;
                np.meta_tag[sidx] = 0.0f;
                np.fatigue[sidx] = 0.0f;
                np.spread_ema[sidx] = 0.25f;
                np.err_ema[sidx] = 0.20f;
                np.residual_consistency[sidx] = 1.0f;
                np.mag_ema[sidx] = prop.consequence_mag;
                np.hit_count[sidx] = 1ULL;
                np.first_hit_time[sidx] = cur_t;
                np.last_hit_time[sidx] = cur_t;
                np.out_edge_count[sidx] = 0u;
                np.out_edge_head[sidx] = 0u;
                np.lsh_bucket[sidx] = 0xFFu;

                if (DimGroupPage* dg0 = dev_find_dim_group_page_mut(view, pidx, 0u)) {
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                        dg0->coords[sidx][d] = np.embed[sidx][d];
                        dg0->velocity[sidx][d] = 0.0f;
                        dg0->diag_precision[sidx][d] = 1.0f;
                    }
                }
                if (view.segments != nullptr && seg < view.segment_count) {
                    PhysicalSegmentV2& pseg = view.segments[seg];
                    pseg.active_node_count++;
                    const float alpha = 1.0f / static_cast<float>(pseg.active_node_count > 0u ? pseg.active_node_count : 1u);
                    float cn2 = 0.0f;
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                        pseg.centroid_geom[d] = (1.0f - alpha) * pseg.centroid_geom[d] + alpha * np.embed[sidx][d];
                        cn2 += pseg.centroid_geom[d] * pseg.centroid_geom[d];
                    }
                    if (cn2 > 1e-10f) {
                        const float inv = 1.0f / sqrtf(cn2);
                        for (uint32_t d = 0u; d < DIM_TILE; ++d) pseg.centroid_geom[d] *= inv;
                    }
                    dev_lsh_oja_update_planes(pseg, np.embed[sidx], 0.01f);
                    dev_lsh_insert_node(view, seg, pidx, sidx);
                }
                if (view.d_stats != nullptr) view.d_stats->morpho_proposals_committed++;
                break;
            }
            case MORPHO_SPLIT_BIMODAL: {
                if ((freeze & FREEZE_MORPHO_TOPO) != 0u) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                Handle64 ph{};
                if (!dev_resolve_node_handle(view, prop.primary_node_id, ph)) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                const uint32_t seg = view.node_pages[ph.page_idx].segment_id[ph.slot_idx];
                uint32_t npidx = INVALID_U32, nsidx = INVALID_U32;
                if (!dev_alloc_node_slot(view, seg, npidx, nsidx)) {
                    view.proposals[overflow_cnt++] = prop;
                    break;
                }
                NodePage& parent_pg = view.node_pages[ph.page_idx];
                NodePage& child_pg = view.node_pages[npidx];
                const uint32_t ps = ph.slot_idx;
                const uint64_t new_id = dev_alloc_odd_logical_id(view);
                const uint32_t gen = (child_pg.generation[nsidx] + 1u > 1u) ? (child_pg.generation[nsidx] + 1u) : 1u;
                if (new_id == 0ULL ||
                    !dev_id_insert_concurrent(view.node_id_map, view.node_id_mask, Handle64{new_id, npidx, nsidx, gen, 0u})) {
                    view.proposals[overflow_cnt++] = prop;
                    break;
                }
                uint32_t gver = view.current_geom_version + 1u;
                if (view.d_geom_version != nullptr) {
                    (*view.d_geom_version)++;
                    gver = *view.d_geom_version;
                }
                child_pg.logical_id[nsidx] = new_id;
                child_pg.generation[nsidx] = gen;
                child_pg.segment_id[nsidx] = seg;
                child_pg.geom_version[nsidx] = gver;
                child_pg.remap_target_id[nsidx] = 0ULL;
                child_pg.status[nsidx] = static_cast<uint8_t>(NodeStatusV2::ACTIVE);
                child_pg.has_ctx[nsidx] = parent_pg.has_ctx[ps];
                child_pg.local_dim[nsidx] = parent_pg.local_dim[ps];
                child_pg.dim_group_count[nsidx] = 1u;
                child_pg.active_count++;

                for (uint32_t d = 0u; d < D_OBS_V2; ++d) child_pg.w_x[nsidx][d] = parent_pg.w_x[ps][d];
                for (uint32_t d = 0u; d < D_CTX_V2; ++d) child_pg.w_c[nsidx][d] = parent_pg.w_c[ps][d];
                for (uint32_t r = 0u; r < MAX_REGIONS_V2; ++r) child_pg.region_weights[nsidx][r] = parent_pg.region_weights[ps][r];
                for (uint32_t k = 0u; k < D_LOCAL_TILE; ++k) {
                    for (uint32_t d = 0u; d < D_OBS_V2; ++d) child_pg.subspace[nsidx][k][d] = parent_pg.subspace[ps][k][d];
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) child_pg.W_local[nsidx][o][k] = parent_pg.W_local[ps][o][k];
                }

                float zt_n2 = 0.0f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) zt_n2 += prop.z_target[d] * prop.z_target[d];
                float cn2 = 0.0f, pn2 = 0.0f;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    const float zt = (zt_n2 > 1e-6f) ? prop.z_target[d] : parent_pg.embed[ps][d];
                    const float delta = (d & 1u) ? 0.08f : -0.08f;
                    child_pg.embed[nsidx][d] = 0.70f * parent_pg.embed[ps][d] + 0.30f * zt + delta;
                    parent_pg.embed[ps][d] -= 0.5f * delta;
                    cn2 += child_pg.embed[nsidx][d] * child_pg.embed[nsidx][d];
                    pn2 += parent_pg.embed[ps][d] * parent_pg.embed[ps][d];
                }
                if (cn2 > 1e-10f) {
                    const float inv = 1.0f / sqrtf(cn2);
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) child_pg.embed[nsidx][d] *= inv;
                }
                if (pn2 > 1e-10f) {
                    const float inv = 1.0f / sqrtf(pn2);
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) parent_pg.embed[ps][d] *= inv;
                }

                float yt_n2 = 0.0f;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) yt_n2 += prop.y_target[o] * prop.y_target[o];
                float cy2 = 0.0f;
                for (uint32_t o = 0u; o < D_OUT_V2; ++o) {
                    child_pg.y_proto[nsidx][o] = (yt_n2 > 1e-6f) ? prop.y_target[o] : parent_pg.y_alt[ps][o];
                    child_pg.y_alt[nsidx][o] = child_pg.y_proto[nsidx][o];
                    cy2 += child_pg.y_proto[nsidx][o] * child_pg.y_proto[nsidx][o];
                }
                if (cy2 > 1e-10f) {
                    const float inv = 1.0f / sqrtf(cy2);
                    for (uint32_t o = 0u; o < D_OUT_V2; ++o) child_pg.y_proto[nsidx][o] *= inv;
                }
                parent_pg.alt_weight[ps] *= 0.25f;
                const uint64_t half_hits = (parent_pg.hit_count[ps] / 2ULL > 1ULL) ? (parent_pg.hit_count[ps] / 2ULL) : 1ULL;
                parent_pg.hit_count[ps] = half_hits;
                child_pg.hit_count[nsidx] = half_hits;
                child_pg.maturity[nsidx] = 0.5f * parent_pg.maturity[ps];
                child_pg.first_hit_time[nsidx] = cur_t;
                child_pg.last_hit_time[nsidx] = cur_t;
                child_pg.out_edge_count[nsidx] = 0u;
                child_pg.out_edge_head[nsidx] = 0u;
                child_pg.lsh_bucket[nsidx] = 0xFFu;

                if (DimGroupPage* dg = dev_find_dim_group_page_mut(view, npidx, 0u)) {
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                        dg->coords[nsidx][d] = child_pg.embed[nsidx][d];
                        dg->diag_precision[nsidx][d] = 1.0f;
                    }
                }
                if (DimGroupPage* pdg = dev_find_dim_group_page_mut(view, ph.page_idx, 0u)) {
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) pdg->coords[ps][d] = parent_pg.embed[ps][d];
                }
                if (view.segments != nullptr && seg < view.segment_count) {
                    view.segments[seg].active_node_count++;
                    dev_lsh_oja_update_planes(view.segments[seg], child_pg.embed[nsidx], 0.01f);
                    dev_lsh_insert_node(view, seg, ph.page_idx, ps);
                    dev_lsh_insert_node(view, seg, npidx, nsidx);
                }
                if (view.d_stats != nullptr) {
                    view.d_stats->splits++;
                    view.d_stats->morpho_proposals_committed++;
                }
                break;
            }
            case MORPHO_SPAWN_EDGE: {
                if ((freeze & FREEZE_EDGES) != 0u) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                Handle64 sh{}, dh{};
                if (!dev_resolve_node_handle(view, prop.primary_node_id, sh) ||
                    !dev_resolve_node_handle(view, prop.secondary_node_id, dh) ||
                    sh.logical_id == dh.logical_id) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                uint32_t ep_idx = INVALID_U32, es_idx = INVALID_U32;
                if (dev_find_directed_edge(view, sh.logical_id, dh.logical_id, ep_idx, es_idx)) {
                    EdgePage& ep = view.edge_pages[ep_idx];
                    ep.weight[es_idx] = sc_clampf(ep.weight[es_idx] + 0.12f, 0.05f, 1.0f);
                    ep.usage_ema[es_idx] = 0.85f * ep.usage_ema[es_idx] + 0.15f;
                    for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                        const float dz = view.node_pages[dh.page_idx].embed[dh.slot_idx][d] -
                                         view.node_pages[sh.page_idx].embed[sh.slot_idx][d];
                        ep.delta_z[es_idx][d] = 0.80f * ep.delta_z[es_idx][d] + 0.20f * dz;
                    }
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_committed++;
                    break;
                }
                if (!dev_alloc_edge_slot(view, ep_idx, es_idx)) {
                    view.proposals[overflow_cnt++] = prop;
                    break;
                }
                EdgePage& ep = view.edge_pages[ep_idx];
                const uint64_t eid = dev_alloc_odd_logical_id(view);
                const uint32_t gen = (ep.generation[es_idx] + 1u > 1u) ? (ep.generation[es_idx] + 1u) : 1u;
                if (eid == 0ULL ||
                    !dev_id_insert_concurrent(view.edge_id_map, view.edge_id_mask, Handle64{eid, ep_idx, es_idx, gen, 0u})) {
                    view.proposals[overflow_cnt++] = prop;
                    break;
                }
                ep.logical_id[es_idx] = eid;
                ep.generation[es_idx] = gen;
                ep.src_node_id[es_idx] = sh.logical_id;
                ep.dst_node_id[es_idx] = dh.logical_id;
                ep.src_segment_id[es_idx] = view.node_pages[sh.page_idx].segment_id[sh.slot_idx];
                ep.dst_segment_id[es_idx] = view.node_pages[dh.page_idx].segment_id[dh.slot_idx];
                ep.active[es_idx] = 1u;
                ep.kind[es_idx] = static_cast<uint8_t>(EdgeKindV2::DIRECTED_TRANSITION);
                ep.weight[es_idx] = sc_clampf(prop.score, 0.15f, 0.85f);
                ep.eligibility[es_idx] = 0.5f;
                ep.usage_ema[es_idx] = 0.2f;
                ep.age[es_idx] = 0u;
                for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                    ep.delta_z[es_idx][d] = view.node_pages[dh.page_idx].embed[dh.slot_idx][d] -
                                            view.node_pages[sh.page_idx].embed[sh.slot_idx][d];
                }
                ep.active_count++;
                dev_register_node_out_edge(view, sh.page_idx, sh.slot_idx, eid);
                if (view.d_stats != nullptr) view.d_stats->morpho_proposals_committed++;
                break;
            }
            case MORPHO_DORMANT_PRUNE: {
                if ((freeze & FREEZE_MORPHO_TOPO) != 0u) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                Handle64 nh{};
                if (!dev_resolve_node_handle(view, prop.primary_node_id, nh)) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                NodePage& np = view.node_pages[nh.page_idx];
                if (np.status[nh.slot_idx] == static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION)) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                np.status[nh.slot_idx] = static_cast<uint8_t>(NodeStatusV2::DORMANT);
                const uint32_t sid = np.segment_id[nh.slot_idx];
                dev_lsh_remove_node(view, sid, nh.page_idx, nh.slot_idx);
                if (view.segments != nullptr && sid < view.segment_count && view.segments[sid].active_node_count > 0u) {
                    view.segments[sid].active_node_count--;
                }
                if (view.d_stats != nullptr) {
                    view.d_stats->prunes++;
                    view.d_stats->morpho_proposals_committed++;
                }
                break;
            }
            case MORPHO_PIN_EXCEPTION: {
                Handle64 nh{};
                if (!dev_resolve_node_handle(view, prop.primary_node_id, nh)) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                NodePage& np = view.node_pages[nh.page_idx];
                np.status[nh.slot_idx] = static_cast<uint8_t>(NodeStatusV2::PROTECTED_EXCEPTION);
                dev_id_insert_concurrent(
                    view.node_id_map, view.node_id_mask,
                    Handle64{nh.logical_id, nh.page_idx, nh.slot_idx, nh.generation, nh.flags | HFLAG_PINNED_EXCEPTION});
                if (view.d_stats != nullptr) view.d_stats->morpho_proposals_committed++;
                break;
            }
            case MORPHO_EXPAND_DIM: {
                if ((freeze & FREEZE_DIM_EXPANSION) != 0u) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                Handle64 nh{};
                if (!dev_resolve_node_handle(view, prop.primary_node_id, nh)) {
                    if (view.d_stats != nullptr) view.d_stats->morpho_proposals_dropped++;
                    break;
                }
                NodePage& np = view.node_pages[nh.page_idx];
                const uint32_t s = nh.slot_idx;
                if (np.local_dim[s] < D_LOCAL_TILE) {
                    np.local_dim[s]++;
                    if (view.d_stats != nullptr) {
                        view.d_stats->dim_expansions++;
                        view.d_stats->morpho_proposals_committed++;
                    }
                } else if (view.d_dim_group_page_count != nullptr && view.dim_group_pages != nullptr &&
                           *view.d_dim_group_page_count < view.dim_group_page_cap) {
                    const uint32_t cur_dg = *view.d_dim_group_page_count;
                    uint32_t max_gid = 0u;
                    bool exists = false;
                    for (uint32_t dg_i = 0u; dg_i < cur_dg; ++dg_i) {
                        if (view.dim_group_pages[dg_i].node_page_idx == nh.page_idx) {
                            if (view.dim_group_pages[dg_i].group_id > max_gid) {
                                max_gid = view.dim_group_pages[dg_i].group_id;
                            }
                            exists = true;
                        }
                    }
                    DimGroupPage& new_dg = view.dim_group_pages[cur_dg];
                    new_dg.group_id = exists ? (max_gid + 1u) : 1u;
                    new_dg.node_page_idx = nh.page_idx;
                    new_dg.geom_version = (view.d_geom_version != nullptr) ? *view.d_geom_version : view.current_geom_version;
                    new_dg.active_dims = DIM_TILE;
                    for (uint32_t ns = 0u; ns < NODE_PAGE_CAP; ++ns) {
                        for (uint32_t d = 0u; d < DIM_TILE; ++d) {
                            new_dg.coords[ns][d] = 0.0f;
                            new_dg.velocity[ns][d] = 0.0f;
                            new_dg.diag_precision[ns][d] = 1.0f;
                        }
                    }
                    *view.d_dim_group_page_count = cur_dg + 1u;
                    np.dim_group_count[s]++;
                    if (view.d_stats != nullptr) {
                        view.d_stats->dim_expansions++;
                        view.d_stats->morpho_proposals_committed++;
                    }
                } else {
                    view.proposals[overflow_cnt++] = prop;
                }
                break;
            }
            default:
                break;
        }
    }

    if (view.d_host_overflow_count != nullptr) *view.d_host_overflow_count = overflow_cnt;
    *view.d_proposal_count = overflow_cnt;
    __threadfence();
}

__launch_bounds__(32)
__global__ void k_cuda_commit_morpho_local(CudaDeviceArenaView view) {
    dev_commit_morpho_local(view);
}

// ============================================================================
// KERNEL 12: k_cuda_apply_control_delta (448 B Live Control Patch, ZERO H2D)
// ============================================================================
__launch_bounds__(32)
__global__ void k_cuda_apply_control_delta(CudaDeviceArenaView view) {
    if (threadIdx.x != 0u || view.d_control_delta == nullptr) return;
    const ControlDeltaPacket& delta = *view.d_control_delta;
    if (view.d_native_time != nullptr &&
        delta.native_time_override >= 0.0 &&
        delta.native_time_override > *view.d_native_time) {
        *view.d_native_time = delta.native_time_override;
    }
    if ((delta.apply_mask & CTRL_REGION_PATCHES) != 0u && view.regions != nullptr) {
        const uint32_t pcnt = (delta.region_patch_count < 4u) ? delta.region_patch_count : 4u;
        bool touched_law = false;
        for (uint32_t i = 0u; i < pcnt; ++i) {
            const RegionControlPatch& rp = delta.region_patches[i];
            if (rp.region_id >= view.region_count || rp.region_id >= MAX_REGIONS_V2) continue;
            RegionV2& reg = view.regions[rp.region_id];
            const uint32_t fm = rp.field_mask;
            if (fm & RPATCH_FREEZE_MASK)        reg.freeze_mask = rp.freeze_mask;
            if (fm & RPATCH_ENABLED_LAW_MASK) {
                reg.enabled_law_mask = rp.enabled_law_mask;
                touched_law = true;
            }
            if (fm & RPATCH_INVESTIGATOR_FIXED) reg.investigator_fixed = rp.investigator_fixed;
            if (fm & RPATCH_OMEGA_PHASE)        reg.omega_phase = rp.omega_phase;
            if (fm & RPATCH_CADENCE_RATE)       reg.cadence_rate = rp.cadence_rate;
            if (fm & RPATCH_TAU_SENS)           reg.tau_sens = rp.tau_sens;
            if (fm & RPATCH_LR_SCALE)           reg.lr_scale = rp.lr_scale;
            if (fm & RPATCH_HISTORY_INFLUENCE)  reg.history_influence = rp.history_influence;
            if (fm & RPATCH_TEMPORAL_DECAY_TAU) reg.temporal_decay_tau = rp.temporal_decay_tau;
            if (fm & RPATCH_LAW_MIX) {
                for (uint32_t k = 0u; k < NUM_LAWS_V2; ++k) {
                    reg.law_mix[k] = rp.law_mix[k];
                    reg.law_logits[k] = logf(fmaxf(reg.law_mix[k], 1e-4f));
                }
                touched_law = true;
            }
            if (fm & RPATCH_MOD_LOCAL) {
                for (uint32_t m = 0u; m < D_MOD_V2; ++m) reg.mod_local[m] = rp.mod_local[m];
            }
        }
        if (touched_law && view.d_law_version != nullptr) {
            (*view.d_law_version)++;
        }
    }
    __threadfence();
}

// ============================================================================
// KERNEL 13: k_cuda_build_compact_summary (1856 B Telemetry, 256-Thread Parallel)
// ============================================================================
__launch_bounds__(256)
__global__ void k_cuda_build_compact_summary(CudaDeviceArenaView view) {
    if (view.d_compact_summary == nullptr) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nthreads = blockDim.x;
    CompactSummaryV2& out = *view.d_compact_summary;

    // 1. Thread 0 initializes header scalars & region summaries
    if (tid == 0u) {
        out = CompactSummaryV2{};
        out.native_time = (view.d_native_time != nullptr && *view.d_native_time > view.current_native_time)
                              ? *view.d_native_time
                              : view.current_native_time;
        if (view.d_stats != nullptr) {
            const AccountingStats& st = *view.d_stats;
            out.total_ops_executed = st.total_ops_executed;
            out.batches_dispatched = st.batches_dispatched;
            out.frontier_enqueued = st.frontier_enqueued;
            out.frontier_overflow_dropped = st.frontier_overflow_dropped;
            out.frontier_expired = st.frontier_expired;
            out.hot_acts_reclaimed = st.hot_acts_reclaimed;
            out.cold_summaries_written = st.cold_summaries_written;
            out.morpho_proposals_emitted = st.morpho_proposals_emitted;
            out.morpho_proposals_committed = st.morpho_proposals_committed;
            out.morpho_proposals_dropped = st.morpho_proposals_dropped;
            out.weak_forks_spawned = st.weak_forks_spawned;
            out.weak_forks_promoted = st.weak_forks_promoted;
            out.weak_forks_expired = st.weak_forks_expired;
            out.retro_revisions = st.retro_revisions;
            out.convergence_events = st.convergence_events;
            out.splits = static_cast<uint32_t>(st.splits);
            out.merges = static_cast<uint32_t>(st.merges);
            out.prunes = static_cast<uint32_t>(st.prunes);
            out.dim_expansions = static_cast<uint32_t>(st.dim_expansions);
        }
        out.geom_version = (view.d_geom_version != nullptr) ? *view.d_geom_version : view.current_geom_version;
        out.law_version = (view.d_law_version != nullptr) ? *view.d_law_version : view.current_law_version;
        out.active_region_count = view.region_count;
        out.active_segment_count = view.segment_count;
        out.frontier_size = (view.d_frontier_in_count != nullptr)
                                ? min(*view.d_frontier_in_count, view.frontier_cap)
                                : view.current_frontier_in_count;
        out.overflow_proposals_pending = (view.d_host_overflow_count != nullptr)
                                             ? *view.d_host_overflow_count
                                             : ((view.d_proposal_count != nullptr) ? min(*view.d_proposal_count, view.proposal_cap) : 0u);
        if (view.d_slow_manifold != nullptr) {
            out.slow_manifold_steps = static_cast<uint32_t>(view.d_slow_manifold->step_count);
            out.slow_manifold_maturity = view.d_slow_manifold->maturity;
        }
        const uint32_t rc = (view.region_count < MAX_REGIONS_V2) ? view.region_count : MAX_REGIONS_V2;
        if (view.regions != nullptr) {
            for (uint32_t r = 0u; r < rc; ++r) {
                const RegionV2& reg = view.regions[r];
                RegionSummaryV2& rs = out.regions[r];
                rs.region_id = reg.region_id;
                rs.enabled_law_mask = reg.enabled_law_mask;
                rs.op_count = reg.op_count;
                rs.err_ema = reg.err_ema;
                rs.cadence_rate = reg.cadence_rate;
                for (uint32_t k = 0u; k < NUM_LAWS_V2; ++k) rs.law_mix[k] = reg.law_mix[k];
                for (uint32_t m = 0u; m < D_MOD_V2; ++m) rs.mod_local[m] = reg.mod_local[m];
            }
        }
    }

    // Shared accumulators for 256-thread parallel reductions
    __shared__ uint32_t s_u32[16];
    __shared__ float    s_f32[3];
    if (tid < 16u) s_u32[tid] = 0u;
    if (tid < 3u)  s_f32[tid] = 0.0f;
    __syncthreads();

    // 2. Parallel NodePage scan
    uint32_t l_act_n = 0u, l_tent_n = 0u, l_dorm_n = 0u, l_tomb_n = 0u, l_prot_n = 0u;
    const uint32_t np_cnt = dev_node_page_count(view);
    if (view.node_pages != nullptr && np_cnt > 0u) {
        const uint32_t total = np_cnt * NODE_PAGE_CAP;
        for (uint32_t idx = tid; idx < total; idx += nthreads) {
            const uint8_t st = view.node_pages[idx / NODE_PAGE_CAP].status[idx % NODE_PAGE_CAP];
            switch (static_cast<NodeStatusV2>(st)) {
                case NodeStatusV2::ACTIVE:              l_act_n++; break;
                case NodeStatusV2::TENTATIVE_SHADOW:    l_tent_n++; break;
                case NodeStatusV2::DORMANT:             l_dorm_n++; break;
                case NodeStatusV2::MERGED_TOMBSTONE:    l_tomb_n++; break;
                case NodeStatusV2::PROTECTED_EXCEPTION: l_prot_n++; break;
                default: break;
            }
        }
    }

    // 3. Parallel ActivationPage scan
    uint32_t l_gnd_a = 0u, l_img_a = 0u;
    const uint32_t ap_cnt = dev_act_page_count(view);
    if (view.act_pages != nullptr && ap_cnt > 0u) {
        const uint32_t total = ap_cnt * ACT_PAGE_CAP;
        for (uint32_t idx = tid; idx < total; idx += nthreads) {
            const ActivationPage& ap = view.act_pages[idx / ACT_PAGE_CAP];
            const uint64_t lid = ap.logical_id[idx % ACT_PAGE_CAP];
            if (lid == 0ULL || lid == UINT64_MAX) continue;
            if (ap.is_imagined_page != 0u) l_img_a++;
            else l_gnd_a++;
        }
    }

    // 4. Parallel EdgePage scan
    uint32_t l_edges = 0u;
    const uint32_t ep_cnt = dev_edge_page_count(view);
    if (view.edge_pages != nullptr && ep_cnt > 0u) {
        const uint32_t total = ep_cnt * EDGE_PAGE_CAP;
        for (uint32_t idx = tid; idx < total; idx += nthreads) {
            if (view.edge_pages[idx / EDGE_PAGE_CAP].active[idx % EDGE_PAGE_CAP] != 0u) l_edges++;
        }
    }

    // 5. Parallel ColdSummaryPage, PendingPreds, SegMessages scans
    uint32_t l_cold = 0u, l_pp = 0u, l_sm = 0u;
    const uint32_t cp_cnt = dev_cold_page_count(view);
    if (view.cold_pages != nullptr) {
        for (uint32_t p = tid; p < cp_cnt; p += nthreads) l_cold += view.cold_pages[p].count;
    }
    if (view.d_pending_preds != nullptr) {
        const uint32_t pp_lim = (view.d_pending_pred_count != nullptr)
                                    ? min(*view.d_pending_pred_count, view.pending_pred_cap)
                                    : 0u;
        for (uint32_t i = tid; i < pp_lim; i += nthreads) {
            if (view.d_pending_preds[i].valid != 0u) l_pp++;
        }
    }
    if (view.seg_messages != nullptr) {
        const uint32_t sm_lim = (view.d_seg_msg_count != nullptr)
                                    ? min(*view.d_seg_msg_count, view.seg_message_cap)
                                    : 0u;
        for (uint32_t i = tid; i < sm_lim; i += nthreads) {
            if (view.seg_messages[i].valid != 0u) l_sm++;
        }
    }

    // 6. Parallel TrajectoryPage scan + per-thread top-2 candidate tracking
    uint32_t l_ta = 0u, l_tw = 0u, l_td = 0u, l_tc = 0u, l_te = 0u, l_live = 0u;
    float l_e = 0.0f, l_p = 0.0f, l_u = 0.0f;
    double   loc_t[2]  = {-1e300, -1e300};
    uint32_t loc_ps[2] = {INVALID_U32, INVALID_U32};

    const uint32_t tp_cnt = dev_traj_page_count(view);
    if (view.traj_pages != nullptr && tp_cnt > 0u) {
        const uint32_t total = tp_cnt * TRAJ_PAGE_CAP;
        for (uint32_t idx = tid; idx < total; idx += nthreads) {
            const uint32_t p = idx / TRAJ_PAGE_CAP;
            const uint32_t s = idx % TRAJ_PAGE_CAP;
            const TrajectoryPage& tp = view.traj_pages[p];
            if (tp.logical_id[s] == 0ULL) continue;
            const auto tst = static_cast<TrajectoryStatusV2>(tp.status[s]);
            switch (tst) {
                case TrajectoryStatusV2::ACTIVE:           l_ta++; break;
                case TrajectoryStatusV2::WEAK_SPECULATIVE: l_tw++; break;
                case TrajectoryStatusV2::DORMANT:          l_td++; break;
                case TrajectoryStatusV2::CONVERGED:        l_tc++; break;
                case TrajectoryStatusV2::DEAD_END:         l_te++; break;
                default: break;
            }
            if (tst == TrajectoryStatusV2::ACTIVE || tst == TrajectoryStatusV2::WEAK_SPECULATIVE) {
                l_e += tp.energy[s];
                l_p += tp.prob_env[s];
                l_u += tp.uncertainty[s];
                l_live++;
            }
            const double t_act = tp.last_active_time[s];
            const uint32_t packed = (p << 8u) | s;
            if (t_act > loc_t[0]) {
                loc_t[1] = loc_t[0]; loc_ps[1] = loc_ps[0];
                loc_t[0] = t_act;    loc_ps[0] = packed;
            } else if (t_act > loc_t[1]) {
                loc_t[1] = t_act;    loc_ps[1] = packed;
            }
        }
    }

    // Warp-reduce before shared atomicAdd (8 warps -> 8 atomicAdds instead of 256!)
    auto warp_add_u32 = [](uint32_t v) -> uint32_t {
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        return v;
    };
    l_act_n  = warp_add_u32(l_act_n);
    l_tent_n = warp_add_u32(l_tent_n);
    l_dorm_n = warp_add_u32(l_dorm_n);
    l_tomb_n = warp_add_u32(l_tomb_n);
    l_prot_n = warp_add_u32(l_prot_n);
    l_gnd_a  = warp_add_u32(l_gnd_a);
    l_img_a  = warp_add_u32(l_img_a);
    l_edges  = warp_add_u32(l_edges);
    l_cold   = warp_add_u32(l_cold);
    l_pp     = warp_add_u32(l_pp);
    l_sm     = warp_add_u32(l_sm);
    l_ta     = warp_add_u32(l_ta);
    l_tw     = warp_add_u32(l_tw);
    l_td     = warp_add_u32(l_td);
    l_tc     = warp_add_u32(l_tc);
    l_te     = warp_add_u32(l_te);
    l_live   = warp_add_u32(l_live);
    l_e      = warp_reduce_sum_f32(l_e);
    l_p      = warp_reduce_sum_f32(l_p);
    l_u      = warp_reduce_sum_f32(l_u);

    if ((tid & 31u) == 0u) {
        if (l_act_n)  atomicAdd(&s_u32[0],  l_act_n);
        if (l_tent_n) atomicAdd(&s_u32[1],  l_tent_n);
        if (l_dorm_n) atomicAdd(&s_u32[2],  l_dorm_n);
        if (l_tomb_n) atomicAdd(&s_u32[3],  l_tomb_n);
        if (l_prot_n) atomicAdd(&s_u32[4],  l_prot_n);
        if (l_gnd_a)  atomicAdd(&s_u32[5],  l_gnd_a);
        if (l_img_a)  atomicAdd(&s_u32[6],  l_img_a);
        if (l_edges)  atomicAdd(&s_u32[7],  l_edges);
        if (l_cold)   atomicAdd(&s_u32[8],  l_cold);
        if (l_pp)     atomicAdd(&s_u32[9],  l_pp);
        if (l_sm)     atomicAdd(&s_u32[10], l_sm);
        if (l_ta)     atomicAdd(&s_u32[11], l_ta);
        if (l_tw)     atomicAdd(&s_u32[12], l_tw);
        if (l_td)     atomicAdd(&s_u32[13], l_td);
        if (l_tc)     atomicAdd(&s_u32[14], l_tc);
        if (l_te)     atomicAdd(&s_u32[15], l_te);
        if (l_live)   atomicAdd(&out.top_traj_count, l_live); // temp scratch for live_cnt
        if (l_e != 0.0f) atomicAdd(&s_f32[0], l_e);
        if (l_p != 0.0f) atomicAdd(&s_f32[1], l_p);
        if (l_u != 0.0f) atomicAdd(&s_f32[2], l_u);
    }

    // Parallel top-8 trajectory selection across 256 threads via shared-mem argmax
    __shared__ double   s_cand_t[256];
    __shared__ uint32_t s_cand_ps[256];
    __shared__ uint32_t s_win_idx;
    uint32_t loc_head = 0u;
    __syncthreads();

    const uint32_t live_cnt = out.top_traj_count;
    if (tid == 0u) {
        out.active_nodes = s_u32[0];
        out.tentative_nodes = s_u32[1];
        out.dormant_nodes = s_u32[2];
        out.tombstone_nodes = s_u32[3];
        out.protected_exception_nodes = s_u32[4];
        out.grounded_activations = s_u32[5];
        out.imagined_activations = s_u32[6];
        out.active_edges = s_u32[7];
        out.cold_summaries = s_u32[8];
        out.open_pending_preds = s_u32[9];
        out.pending_seg_messages = s_u32[10];
        out.active_trajectories = s_u32[11];
        out.weak_speculative_trajectories = s_u32[12];
        out.dormant_trajectories = s_u32[13];
        out.converged_trajectories = s_u32[14];
        out.dead_end_trajectories = s_u32[15];
        out.top_traj_count = 0u;
        if (live_cnt > 0u) {
            const float inv = 1.0f / static_cast<float>(live_cnt);
            out.mean_traj_energy = s_f32[0] * inv;
            out.mean_traj_prob_env = s_f32[1] * inv;
            out.mean_traj_uncertainty = s_f32[2] * inv;
        }
    }
    __syncthreads();

    if (view.traj_pages != nullptr && tp_cnt > 0u) {
        for (uint32_t k = 0u; k < COMPACT_TRAJ_DIGEST_CAP; ++k) {
            s_cand_t[tid] = (loc_head < 2u) ? loc_t[loc_head] : -1e300;
            s_cand_ps[tid] = (loc_head < 2u) ? loc_ps[loc_head] : INVALID_U32;
            __syncthreads();
            if (tid == 0u) {
                double best_t = -1e299;
                uint32_t best_i = INVALID_U32;
                for (uint32_t i = 0u; i < 256u; ++i) {
                    if (s_cand_ps[i] != INVALID_U32 && s_cand_t[i] > best_t) {
                        best_t = s_cand_t[i];
                        best_i = i;
                    }
                }
                s_win_idx = best_i;
                if (best_i != INVALID_U32) {
                    const uint32_t packed = s_cand_ps[best_i];
                    const uint32_t p = packed >> 8u;
                    const uint32_t s = packed & 0xFFu;
                    const TrajectoryPage& tp = view.traj_pages[p];
                    TrajDigestV2 dig{};
                    dig.traj_logical_id = tp.logical_id[s];
                    dig.parent_traj_id = tp.parent_traj_id[s];
                    dig.branched_from_act_id = tp.branched_from_act_id[s];
                    dig.converged_into_traj_id = tp.converged_into_traj_id[s];
                    dig.length = tp.length[s];
                    dig.horizon_depth = tp.horizon_depth[s];
                    dig.primary_region_id = tp.primary_region_id[s];
                    dig.status = tp.status[s];
                    dig.prob_env = tp.prob_env[s];
                    dig.energy = tp.energy[s];
                    dig.priority = tp.priority[s];
                    dig.uncertainty = tp.uncertainty[s];
                    out.top_trajs[out.top_traj_count++] = dig;
                }
            }
            __syncthreads();
            if (s_win_idx == INVALID_U32) break;
            if (tid == s_win_idx && loc_head < 2u) loc_head++;
        }
    }
    if (tid == 0u) __threadfence();
}

// ============================================================================
// KERNEL 14: DEVICE-DRIVEN MULTI-WAVE RESIDENT QUANTUM (ZERO PER-WAVE SYNC!)
// ============================================================================
__launch_bounds__(32)
__global__ void k_cuda_quantum_begin_params(CudaDeviceArenaView view) {
    if (threadIdx.x != 0u || view.d_quantum_params == nullptr) return;
    const CudaQuantumParams qp = *view.d_quantum_params;
    if (view.d_frontier_parity != nullptr) *view.d_frontier_parity = (qp.init_frontier_parity & 1u);
    if (view.d_frontier_in_count != nullptr) *view.d_frontier_in_count = qp.init_frontier_in_count;
    if (view.d_next_frontier_count != nullptr) *view.d_next_frontier_count = 0u;
    if (view.d_native_time != nullptr) *view.d_native_time = qp.init_native_time;
    if (view.d_compact_wave_stamp != nullptr) {
        *view.d_compact_wave_stamp = (qp.init_wave_stamp == 0u) ? 1u : qp.init_wave_stamp;
    }
    if (view.d_quantum_ops_before != nullptr) {
        *view.d_quantum_ops_before = (view.d_stats != nullptr) ? view.d_stats->total_ops_executed : 0ULL;
    }
}

__launch_bounds__(32)
__global__ void k_cuda_chain_finalize(CudaDeviceArenaView view) {
    if (threadIdx.x != 0u || view.d_chain_readback == nullptr) return;
    CudaChainReadback& rb = *view.d_chain_readback;
    rb.native_time = (view.d_native_time != nullptr && *view.d_native_time > view.current_native_time)
                         ? *view.d_native_time
                         : view.current_native_time;
    rb.ops_before = (view.d_quantum_ops_before != nullptr) ? *view.d_quantum_ops_before : 0ULL;
    rb.ops_after = (view.d_stats != nullptr) ? view.d_stats->total_ops_executed : 0ULL;
    rb.frontier_size = (view.d_frontier_in_count != nullptr)
                           ? min(*view.d_frontier_in_count, view.frontier_cap)
                           : 0u;
    rb._pad = 0u;
    if (view.d_last_readout != nullptr) {
        rb.last_readout = *view.d_last_readout;
    } else {
        rb.last_readout = BimodalReadout{};
    }
}

__launch_bounds__(32)
__global__ void k_cuda_work_compact_and_schedule_resident(CudaDeviceArenaView view) {
    const uint32_t lane = threadIdx.x & 31u;
    if (view.d_frontier_parity != nullptr && ((*view.d_frontier_parity) & 1u) != 0u) {
        WorkItem* tmp = view.frontier_in;
        view.frontier_in = view.frontier_out;
        view.frontier_out = tmp;
    }

    __shared__ uint32_t s_op_rare_cnt[OP_COUNT];
    __shared__ uint32_t s_op_norm_cnt[OP_COUNT];
    __shared__ uint32_t s_op_rare_cur[OP_COUNT];
    __shared__ uint32_t s_op_norm_cur[OP_COUNT];
    __shared__ uint32_t s_op_rare_end[OP_COUNT];
    __shared__ uint32_t s_op_norm_end[OP_COUNT];
    __shared__ uint32_t s_ready_cnt;
    __shared__ double   s_min_future_t;
    __shared__ double   s_cur_t;
    __shared__ uint32_t s_n_in;

    if (lane < OP_COUNT) {
        s_op_rare_cnt[lane] = 0u;
        s_op_norm_cnt[lane] = 0u;
        s_op_rare_cur[lane] = 0u;
        s_op_norm_cur[lane] = 0u;
        s_op_rare_end[lane] = 0u;
        s_op_norm_end[lane] = 0u;
        if (view.d_op_headers != nullptr) view.d_op_headers[lane] = WorkBatchHeader{};
    }
    if (lane == 0u) {
        s_ready_cnt = 0u;
        s_min_future_t = 1e308;
        s_cur_t = (view.d_native_time != nullptr) ? *view.d_native_time : view.current_native_time;
        s_n_in = (view.d_frontier_in_count != nullptr)
                     ? min(*view.d_frontier_in_count, view.frontier_cap)
                     : 0u;
        if (view.d_next_frontier_count != nullptr) *view.d_next_frontier_count = 0u;
        if (view.d_min_next_ready_time != nullptr) *view.d_min_next_ready_time = 1e308;
        if (view.d_compacted_count != nullptr) *view.d_compacted_count = 0u;
        if (view.d_batch_count != nullptr) *view.d_batch_count = 0u;
    }
    __syncwarp();
    if (s_n_in == 0u) return;

    const uint32_t n_in = s_n_in;
    const uint32_t n_aligned = ((n_in + 31u) / 32u) * 32u;
    const uint32_t cur_act_pages = dev_act_page_count(view);
    const uint32_t cur_traj_pages = dev_traj_page_count(view);

    auto classify_pass = [&]() {
        if (lane == 0u) {
            s_ready_cnt = 0u;
            s_min_future_t = 1e308;
        }
        __syncwarp();
        uint32_t loc_exp = 0u;
        for (uint32_t base_i = 0u; base_i < n_aligned; base_i += K_WARP_SIZE) {
            const uint32_t idx = base_i + lane;
            if (idx < n_in) {
                const WorkItem item = view.frontier_in[idx];
                uint8_t st = 0u;
                if (item.op_type != OP_NONE && item.op_type < OP_COUNT) {
                    if (item.expire_time > 0.0 && s_cur_t > item.expire_time) {
                        loc_exp++;
                        st = 0u;
                    } else if (item.expected_traj_gen != 0u && item.traj_logical_id != 0ULL) {
                        Handle64 th{};
                        bool ok = dev_id_lookup(view.traj_id_map, view.traj_id_mask, item.traj_logical_id, th) &&
                                  th.page_idx < cur_traj_pages && th.slot_idx < TRAJ_PAGE_CAP &&
                                  view.traj_pages[th.page_idx].generation[th.slot_idx] == item.expected_traj_gen;
                        if (!ok) { loc_exp++; st = 0u; }
                        else if (item.ready_time > s_cur_t) { st = 1u; dev_atomic_min_f64(&s_min_future_t, item.ready_time); }
                        else st = 2u;
                    } else if (item.ready_time > s_cur_t) {
                        st = 1u;
                        dev_atomic_min_f64(&s_min_future_t, item.ready_time);
                    } else {
                        st = 2u;
                    }
                    if (st == 2u && item.dep_act_id != 0ULL && item.dep_stage_required != 0u) {
                        bool dep_ok = false;
                        Handle64 dh{};
                        if (dev_id_lookup(view.act_id_map, view.act_id_mask, item.dep_act_id, dh) &&
                            dh.page_idx < cur_act_pages && dh.slot_idx < ACT_PAGE_CAP) {
                            const ActivationPage& dap = view.act_pages[dh.page_idx];
                            if (dap.generation[dh.slot_idx] == dh.generation) {
                                dep_ok = ((dap.stage_completed_mask[dh.slot_idx] & item.dep_stage_required) == item.dep_stage_required);
                            }
                        }
                        if (!dep_ok) st = 1u;
                    }
                }
                if (st == 2u) atomicAdd(&s_ready_cnt, 1u);
                if (view.d_compact_item_state != nullptr) view.d_compact_item_state[idx] = st;
            }
        }
        const float exp_f = warp_reduce_sum_f32(static_cast<float>(loc_exp));
        if (lane == 0u && exp_f >= 0.5f && view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->frontier_expired),
                      static_cast<unsigned long long>(exp_f + 0.5f));
        }
        __syncwarp();
    };

    classify_pass();

    // If nothing is ready yet on the first idle wave (and time advance is enabled),
    // advance native_time to earliest future ready_time on GPU!
    const bool allow_time_adv = (view.d_quantum_params == nullptr || view.d_quantum_params->allow_time_advance != 0u);
    if (lane == 0u && allow_time_adv && s_ready_cnt == 0u && s_min_future_t < 1e300 && s_min_future_t > s_cur_t) {
        const uint64_t ops_now = (view.d_stats != nullptr) ? view.d_stats->total_ops_executed : 0ULL;
        const uint64_t ops_beg = (view.d_quantum_ops_before != nullptr) ? *view.d_quantum_ops_before : 0ULL;
        if (ops_now == ops_beg) {
            s_cur_t = s_min_future_t;
            if (view.d_native_time != nullptr) *view.d_native_time = s_cur_t;
        }
    }
    __syncwarp();
    if (allow_time_adv && s_ready_cnt == 0u && s_min_future_t < 1e300 && s_cur_t == s_min_future_t) {
        classify_pass();
    }

    // Pass 1b: Per-trajectory concurrency guard
    if (lane == 0u && s_ready_cnt > 0u && view.d_compact_item_state != nullptr &&
        view.d_traj_seen_keys != nullptr && view.d_traj_seen_stamps != nullptr &&
        view.d_traj_seen_winners != nullptr && view.traj_seen_mask != 0u) {
        const uint32_t stamp = (view.d_compact_wave_stamp != nullptr && *view.d_compact_wave_stamp != 0u)
                                   ? *view.d_compact_wave_stamp : 1u;
        const uint32_t max_probes = (view.traj_seen_mask + 1u < 256u) ? (view.traj_seen_mask + 1u) : 256u;
        for (uint32_t idx = 0u; idx < n_in; ++idx) {
            if (view.d_compact_item_state[idx] != 2u) continue;
            const WorkItem item = view.frontier_in[idx];
            if (item.traj_logical_id == 0ULL) continue;
            uint32_t hidx = dev_hash64(item.traj_logical_id) & view.traj_seen_mask;
            bool handled = false;
            for (uint32_t probe = 0u; probe < max_probes; ++probe) {
                if (view.d_traj_seen_stamps[hidx] != stamp) {
                    view.d_traj_seen_stamps[hidx] = stamp;
                    view.d_traj_seen_keys[hidx] = item.traj_logical_id;
                    view.d_traj_seen_winners[hidx] = idx;
                    handled = true;
                    break;
                }
                if (view.d_traj_seen_keys[hidx] == item.traj_logical_id) {
                    const uint32_t prev_idx = view.d_traj_seen_winners[hidx];
                    if (dev_work_item_better(item, idx, view.frontier_in[prev_idx], prev_idx)) {
                        view.d_compact_item_state[prev_idx] = 1u;
                        view.d_traj_seen_winners[hidx] = idx;
                    } else {
                        view.d_compact_item_state[idx] = 1u;
                    }
                    handled = true;
                    break;
                }
                hidx = (hidx + 1u) & view.traj_seen_mask;
            }
            if (!handled) view.d_compact_item_state[idx] = 1u;
        }
    }
    __syncwarp();

    // Pass 1c: Count surviving ready items per op_type
    for (uint32_t base_i = 0u; base_i < n_aligned; base_i += K_WARP_SIZE) {
        const uint32_t idx = base_i + lane;
        if (idx < n_in && view.d_compact_item_state != nullptr && view.d_compact_item_state[idx] == 2u) {
            const WorkItem item = view.frontier_in[idx];
            if (item.op_type < OP_COUNT) {
                if (item.is_rare_protected != 0u) atomicAdd(&s_op_rare_cnt[item.op_type], 1u);
                else atomicAdd(&s_op_norm_cnt[item.op_type], 1u);
            }
        }
    }
    __syncwarp();

    // Pass 2: Assign contiguous slices in frontier_compacted & write d_op_headers[op]
    if (lane == 0u && view.d_op_headers != nullptr) {
        uint32_t write_cur = 0u;
        uint32_t batches = 0u;
        const uint16_t stage_ops[8] = {
            OP_SEGMENT_MSG_DELIVER,
            OP_GEOM_PREDICT_RESOLVE,
            OP_HIST_ATTN_DEREF,
            OP_FRONTIER_PROPAGATE,
            OP_WEAK_FORK_EVAL,
            OP_RETRO_CAUSAL_TRAVERSE,
            OP_PLASTICITY_GEOM_UPD,
            OP_QUIET_CONSOLIDATE
        };
        for (uint32_t si = 0u; si < 8u; ++si) {
            const uint32_t op = stage_ops[si];
            const uint32_t rc = s_op_rare_cnt[op];
            const uint32_t nc = s_op_norm_cnt[op];
            const uint32_t tot = rc + nc;
            if (tot == 0u || write_cur >= view.frontier_cap) continue;
            const uint32_t avail = view.frontier_cap - write_cur;
            const uint32_t r_keep = (rc <= avail) ? rc : avail;
            const uint32_t n_keep = (nc <= (avail - r_keep)) ? nc : (avail - r_keep);
            const uint32_t kept = r_keep + n_keep;
            if (kept == 0u) continue;

            s_op_rare_cur[op] = write_cur;
            s_op_rare_end[op] = write_cur + r_keep;
            s_op_norm_cur[op] = write_cur + r_keep;
            s_op_norm_end[op] = write_cur + kept;

            WorkBatchHeader hdr{};
            hdr.op_type = static_cast<uint16_t>(op);
            hdr.dim_group_id = 0u;
            hdr.stage_phase = si;
            hdr.item_offset = write_cur;
            hdr.item_count = kept;
            hdr.rare_lane_count = r_keep;
            hdr.batch_native_time = s_cur_t;
            view.d_op_headers[op] = hdr;
            write_cur += kept;
            batches++;
        }
        if (view.d_compacted_count != nullptr) *view.d_compacted_count = write_cur;
        if (view.d_batch_count != nullptr) *view.d_batch_count = batches;
        if (batches > 0u && view.d_stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_stats->batches_dispatched),
                      static_cast<unsigned long long>(batches));
        }
    }
    __syncwarp();

    // Pass 3: Scatter selected items into frontier_compacted & defer remaining into frontier_out
    for (uint32_t base_i = 0u; base_i < n_aligned; base_i += K_WARP_SIZE) {
        const uint32_t idx = base_i + lane;
        WorkItem item{};
        bool need_defer = false;
        if (idx < n_in && view.d_compact_item_state != nullptr) {
            item = view.frontier_in[idx];
            const uint8_t st = view.d_compact_item_state[idx];
            if (st == 2u && item.op_type < OP_COUNT) {
                if (item.is_rare_protected != 0u) {
                    const uint32_t dst = atomicAdd(&s_op_rare_cur[item.op_type], 1u);
                    if (dst < s_op_rare_end[item.op_type]) view.frontier_compacted[dst] = item;
                    else need_defer = true;
                } else {
                    const uint32_t dst = atomicAdd(&s_op_norm_cur[item.op_type], 1u);
                    if (dst < s_op_norm_end[item.op_type]) view.frontier_compacted[dst] = item;
                    else need_defer = true;
                }
            } else if (st == 1u) {
                need_defer = true;
            }
        }
        warp_enqueue_work_item(view, need_defer, item);
    }
}

__launch_bounds__(32)
__global__ void k_cuda_wave_flip(CudaDeviceArenaView view) {
    if (threadIdx.x != 0u) return;
    if (view.d_frontier_parity != nullptr) (*view.d_frontier_parity) ^= 1u;
    if (view.d_frontier_in_count != nullptr && view.d_next_frontier_count != nullptr) {
        *view.d_frontier_in_count = min(*view.d_next_frontier_count, view.frontier_cap);
        *view.d_next_frontier_count = 0u;
    }
    if (view.d_compact_wave_stamp != nullptr) {
        uint32_t s = (*view.d_compact_wave_stamp) + 1u;
        if (s == 0u) s = 1u;
        *view.d_compact_wave_stamp = s;
    }
    __threadfence();
}

// Fixed-grid device-header resident op kernels (ZERO per-wave host waits!)
#define SC_DEFINE_RESIDENT_OP_KERNEL(KNAME, OP_ENUM, DEV_FN)                                   \
__launch_bounds__(32)                                                                          \
__global__ void KNAME(CudaDeviceArenaView view) {                                              \
    if (view.d_op_headers == nullptr) return;                                                  \
    const WorkBatchHeader hdr = view.d_op_headers[OP_ENUM];                                    \
    if (hdr.item_count == 0u || blockIdx.x >= hdr.item_count) return;                          \
    if (view.d_frontier_parity != nullptr && ((*view.d_frontier_parity) & 1u) != 0u) {         \
        WorkItem* tmp = view.frontier_in;                                                      \
        view.frontier_in = view.frontier_out;                                                  \
        view.frontier_out = tmp;                                                               \
    }                                                                                          \
    for (uint32_t idx = blockIdx.x; idx < hdr.item_count; idx += gridDim.x) {                  \
        DEV_FN(view, hdr, idx);                                                                \
        __syncwarp();                                                                          \
    }                                                                                          \
}

SC_DEFINE_RESIDENT_OP_KERNEL(k_cuda_resident_segment_msg_deliver,   OP_SEGMENT_MSG_DELIVER,   dev_exec_segment_msg_deliver)
SC_DEFINE_RESIDENT_OP_KERNEL(k_cuda_resident_geom_predict_resolve,  OP_GEOM_PREDICT_RESOLVE,  dev_exec_geom_predict_resolve)
SC_DEFINE_RESIDENT_OP_KERNEL(k_cuda_resident_hist_attn_deref,       OP_HIST_ATTN_DEREF,       dev_exec_hist_attn_deref)
SC_DEFINE_RESIDENT_OP_KERNEL(k_cuda_resident_frontier_propagate,    OP_FRONTIER_PROPAGATE,    dev_exec_frontier_propagate_and_fork)
SC_DEFINE_RESIDENT_OP_KERNEL(k_cuda_resident_weak_fork_eval,        OP_WEAK_FORK_EVAL,        dev_exec_weak_fork_eval)
SC_DEFINE_RESIDENT_OP_KERNEL(k_cuda_resident_retro_causal_traverse, OP_RETRO_CAUSAL_TRAVERSE, dev_exec_retro_causal_traverse)
SC_DEFINE_RESIDENT_OP_KERNEL(k_cuda_resident_plasticity_geom_upd,   OP_PLASTICITY_GEOM_UPD,   dev_exec_plasticity_geom_and_propose)
#undef SC_DEFINE_RESIDENT_OP_KERNEL

__launch_bounds__(256)
__global__ void k_cuda_resident_quiet_consolidate(CudaDeviceArenaView view) {
    if (view.d_op_headers == nullptr) return;
    const WorkBatchHeader hdr = view.d_op_headers[OP_QUIET_CONSOLIDATE];
    if (hdr.item_count == 0u) return;
    if (view.d_frontier_parity != nullptr && ((*view.d_frontier_parity) & 1u) != 0u) {
        WorkItem* tmp = view.frontier_in;
        view.frontier_in = view.frontier_out;
        view.frontier_out = tmp;
    }
    __shared__ WorkItem s_item;
    for (uint32_t idx = 0u; idx < hdr.item_count; ++idx) {
        if (threadIdx.x == 0u) s_item = view.frontier_compacted[hdr.item_offset + idx];
        __syncthreads();
        dev_exec_quiet_consolidate(view, s_item.region_id, s_item.segment_id, s_item.dim_group_id,
                                   hdr.batch_native_time, false);
    }
}

__launch_bounds__(256)
__global__ void k_cuda_auto_quiet_if_idle(CudaDeviceArenaView view) {
    __shared__ uint32_t s_should_run;
    __shared__ double s_t;
    __shared__ uint32_t s_seg;
    __shared__ uint32_t s_reg;
    if (threadIdx.x == 0u) {
        const uint64_t ops_now = (view.d_stats != nullptr) ? view.d_stats->total_ops_executed : 0ULL;
        const uint64_t ops_beg = (view.d_quantum_ops_before != nullptr) ? *view.d_quantum_ops_before : 0ULL;
        s_should_run = (ops_now == ops_beg) ? 1u : 0u;
        if (s_should_run != 0u) {
            double nt = (view.d_native_time != nullptr) ? *view.d_native_time : view.current_native_time;
            nt += 1.0;
            if (view.d_native_time != nullptr) *view.d_native_time = nt;
            s_t = nt;
            const uint32_t qcur = (view.d_quiet_cursor != nullptr) ? *view.d_quiet_cursor : 0u;
            s_seg = (view.segment_count > 0u) ? (qcur % view.segment_count) : 0u;
            s_reg = (view.region_count > 0u) ? (qcur % view.region_count) : 0u;
        }
    }
    __syncthreads();
    if (s_should_run == 0u) return;

    if (view.d_frontier_parity != nullptr && ((*view.d_frontier_parity) & 1u) != 0u) {
        WorkItem* tmp = view.frontier_in;
        view.frontier_in = view.frontier_out;
        view.frontier_out = tmp;
    }
    dev_exec_quiet_consolidate(view, s_reg, s_seg, 0u, s_t, true);
    dev_commit_morpho_local(view);
}

} // namespace

// ============================================================================
// KERNEL LAUNCHER WRAPPERS
// ============================================================================
void cuda_launch_work_compact_and_schedule(
    const CudaDeviceArenaView& view, uint32_t raw_item_count,
    double current_native_time, uint32_t max_batches, cudaStream_t stream)
{
    k_cuda_work_compact_and_schedule<<<1, K_WARP_SIZE, 0, stream>>>(
        view, raw_item_count, current_native_time, max_batches);
}

template <typename KernelFn>
inline void cuda_dispatch_batch_det_aware(
    KernelFn kernel,
    const CudaDeviceArenaView& view,
    const WorkBatchHeader& batch,
    cudaStream_t stream)
{
    if (batch.item_count == 0u) return;
    if (view.cfg.deterministic_reduction != 0u && batch.item_count > 1u) {
        for (uint32_t i = 0u; i < batch.item_count; ++i) {
            WorkBatchHeader sub = batch;
            sub.item_offset = batch.item_offset + i;
            sub.item_count = 1u;
            kernel<<<1, K_WARP_SIZE, 0, stream>>>(view, sub);
        }
        return;
    }
    kernel<<<batch.item_count, K_WARP_SIZE, 0, stream>>>(view, batch);
}

void cuda_launch_geom_predict_resolve(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    cuda_dispatch_batch_det_aware(k_cuda_geom_predict_resolve, view, batch, stream);
}

void cuda_launch_hist_attn_deref(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    cuda_dispatch_batch_det_aware(k_cuda_hist_attn_deref, view, batch, stream);
}

void cuda_launch_frontier_propagate_and_fork(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    cuda_dispatch_batch_det_aware(k_cuda_frontier_propagate_and_fork, view, batch, stream);
}

void cuda_launch_weak_fork_eval(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    cuda_dispatch_batch_det_aware(k_cuda_weak_fork_eval, view, batch, stream);
}

void cuda_launch_retro_causal_traverse(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    cuda_dispatch_batch_det_aware(k_cuda_retro_causal_traverse, view, batch, stream);
}

void cuda_launch_plasticity_geom_and_propose(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    cuda_dispatch_batch_det_aware(k_cuda_plasticity_geom_and_propose, view, batch, stream);
}

void cuda_launch_segment_msg_deliver(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    cuda_dispatch_batch_det_aware(k_cuda_segment_msg_deliver, view, batch, stream);
}

void cuda_launch_commit_deltas(
    const CudaDeviceArenaView& view, cudaStream_t stream)
{
    k_cuda_commit_deltas<<<1, 256, 0, stream>>>(view);
}

void cuda_launch_ingest_sensory_packet(
    const CudaDeviceArenaView& view, cudaStream_t stream)
{
    k_cuda_ingest_sensory_packet<<<1, K_WARP_SIZE, 0, stream>>>(view);
}

void cuda_launch_quiet_consolidate(
    const CudaDeviceArenaView& view, const WorkBatchHeader& batch, cudaStream_t stream)
{
    if (batch.item_count == 0u) return;
    k_cuda_quiet_consolidate<<<batch.item_count, 256, 0, stream>>>(view, batch);
}

void cuda_launch_commit_morpho_local(
    const CudaDeviceArenaView& view, cudaStream_t stream)
{
    k_cuda_commit_morpho_local<<<1, K_WARP_SIZE, 0, stream>>>(view);
}

void cuda_launch_build_compact_summary(
    const CudaDeviceArenaView& view, cudaStream_t stream)
{
    k_cuda_build_compact_summary<<<1, 256, 0, stream>>>(view);
}

void cuda_launch_apply_control_delta(
    const CudaDeviceArenaView& view, cudaStream_t stream)
{
    k_cuda_apply_control_delta<<<1, K_WARP_SIZE, 0, stream>>>(view);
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

    int sm_cnt = 0;
    if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, device_ordinal_) == cudaSuccess && sm_cnt > 0) {
        sm_count_ = sm_cnt;
    } else {
        sm_count_ = 28;
    }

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
    dev_.max_weak_forks_per_traj = budget.max_weak_forks_per_traj;
    dev_.current_geom_version = 1u;
    dev_.current_law_version = 1u;
    allocated_vram_bytes_ = 0;
    total_h2d_bytes_ = 0;
    total_d2h_bytes_ = 0;
    base_frontier_in_ = nullptr;
    base_frontier_out_ = nullptr;
    frontier_out_pending_ = false;
    ownership_ = DomainOwnership{};
    host_next_device_logical_id_ = 1ULL;
    compact_wave_stamp_ = 1u;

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
    dev_.pending_pred_cap = std::max(64u, budget.max_pending_preds);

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
    traj_seen_cap_ = pow2_at_least(dev_.frontier_cap * 2u);
    dev_.traj_seen_mask = traj_seen_cap_ - 1u;
    dev_.compact_wave_stamp = compact_wave_stamp_;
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
        (st = alloc_dev(&dev_.d_slow_manifold, sizeof(SlowManifoldV2))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_pending_preds, dev_.pending_pred_cap * sizeof(PendingPrediction))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_sensory_packet, sizeof(CudaSensoryPacket))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_last_readout, sizeof(BimodalReadout))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_readouts, READOUT_TABLE_CAP * sizeof(BimodalReadout))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_ingress_result, sizeof(IngressResult))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_ingress_frontier_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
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
        (st = alloc_dev(&dev_.d_pending_pred_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_act_page_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_traj_page_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_node_page_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_edge_page_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_dim_group_page_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_cold_page_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_geom_version, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_law_version, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_page_alloc_lock, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_host_overflow_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_frontier_parity, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_frontier_in_count, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_compact_wave_stamp, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_quiet_cursor, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_native_time, sizeof(double))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_quantum_ops_before, sizeof(uint64_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_op_headers, OP_COUNT * sizeof(WorkBatchHeader))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_compact_summary, sizeof(CompactSummaryV2))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_control_delta, sizeof(ControlDeltaPacket))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_quantum_params, sizeof(CudaQuantumParams))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_chain_readback, sizeof(CudaChainReadback))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_act_alloc_cursor, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_traj_alloc_cursor, sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_next_device_logical_id, sizeof(uint64_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_min_next_ready_time, sizeof(double))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_region_locks, MAX_REGIONS_V2 * sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_compact_item_state, dev_.frontier_cap * sizeof(uint8_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_traj_seen_keys, traj_seen_cap_ * sizeof(uint64_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_traj_seen_stamps, traj_seen_cap_ * sizeof(uint32_t))) != CudaBackendStatus::OK ||
        (st = alloc_dev(&dev_.d_traj_seen_winners, traj_seen_cap_ * sizeof(uint32_t))) != CudaBackendStatus::OK ||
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
        (st = alloc_host(&pinned_.sensory_packet, sizeof(CudaSensoryPacket))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.last_readout, sizeof(BimodalReadout))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.readouts, READOUT_TABLE_CAP * sizeof(BimodalReadout))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.ingress_result, sizeof(IngressResult))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.stats, sizeof(AccountingStats))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.compact_summary, sizeof(CompactSummaryV2))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.control_delta, sizeof(ControlDeltaPacket))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.quantum_params, sizeof(CudaQuantumParams))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.chain_readback, sizeof(CudaChainReadback))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.min_next_ready_time, sizeof(double))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.next_device_logical_id, sizeof(uint64_t))) != CudaBackendStatus::OK ||
        (st = alloc_host(&pinned_.counters, 16u * sizeof(uint32_t))) != CudaBackendStatus::OK) {
        shutdown();
        last_status_ = st;
        return st;
    }

    // Record canonical base frontier pointers for CUDA Graph parity tracking
    base_frontier_in_ = dev_.frontier_in;
    base_frontier_out_ = dev_.frontier_out;

    // Initialize disjoint odd ID allocator (1, 3, 5...), law_version=1, and min_next_ready sentinel
    *pinned_.next_device_logical_id = host_next_device_logical_id_;
    *pinned_.min_next_ready_time = 1e308;
    pinned_.counters[14] = dev_.current_law_version;
    if ((st = check_cuda(cudaMemcpy(dev_.d_next_device_logical_id, pinned_.next_device_logical_id,
                                    sizeof(uint64_t), cudaMemcpyHostToDevice))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpy(dev_.d_min_next_ready_time, pinned_.min_next_ready_time,
                                    sizeof(double), cudaMemcpyHostToDevice))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpy(dev_.d_law_version, &pinned_.counters[14],
                                    sizeof(uint32_t), cudaMemcpyHostToDevice))) != CudaBackendStatus::OK) {
        shutdown();
        last_status_ = st;
        return st;
    }
    total_h2d_bytes_ += sizeof(uint64_t) + sizeof(double) + sizeof(uint32_t);

    dirty_.resize(dev_.node_page_cap, dev_.act_page_cap, dev_.traj_page_cap,
                  dev_.edge_page_cap, dev_.dim_group_page_cap, dev_.cold_page_cap);
    dirty_.mark_all_h2d();

    initialized_ = true;
    last_status_ = CudaBackendStatus::OK;
    return CudaBackendStatus::OK;
}

void CudaContinuumBackend::invalidate_graphs() noexcept {
    for (auto& entry : graph_cache_) {
        if (entry.exec != nullptr) {
            cudaGraphExecDestroy(entry.exec);
            entry.exec = nullptr;
        }
    }
    graph_cache_.clear();
}

cudaGraphExec_t CudaContinuumBackend::get_or_capture_resident_graph(
    uint32_t max_waves,
    bool auto_quiet,
    bool is_det,
    bool is_chain,
    bool want_summary,
    CudaBackendStatus& out_status)
{
    out_status = CudaBackendStatus::OK;
    const uint8_t aq = auto_quiet ? 1u : 0u;
    const uint8_t dm = is_det ? 1u : 0u;
    const uint8_t ch = is_chain ? 1u : 0u;
    const uint8_t ws = want_summary ? 1u : 0u;
    for (const auto& entry : graph_cache_) {
        if (entry.max_waves == max_waves && entry.auto_quiet == aq &&
            entry.det_mode == dm && entry.is_chain == ch && entry.want_summary == ws &&
            entry.exec != nullptr) {
            return entry.exec;
        }
    }

    CudaDeviceArenaView graph_view = dev_;
    graph_view.frontier_in = base_frontier_in_;
    graph_view.frontier_out = base_frontier_out_;

    const uint32_t sm_u = static_cast<uint32_t>(std::max(1, sm_count_));
    const uint32_t g_main = is_det ? 1u : std::max(128u, std::min(1024u, sm_u * 8u));
    const uint32_t g_aux  = is_det ? 1u : std::max(64u,  std::min(512u,  sm_u * 4u));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t err = cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        out_status = check_cuda(err);
        return nullptr;
    }

    // Node 0: Upload compact per-launch CudaQuantumParams from fixed pinned staging
    cudaMemcpyAsync(dev_.d_quantum_params, pinned_.quantum_params,
                    sizeof(CudaQuantumParams), cudaMemcpyHostToDevice, compute_stream_);
    // Node 1: Initialize device quantum state from d_quantum_params
    k_cuda_quantum_begin_params<<<1, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);

    // Nodes 2..: W resident waves (full-SM occupancy under det=0, canonical single-warp under det=1)
    for (uint32_t w = 0u; w < max_waves; ++w) {
        k_cuda_work_compact_and_schedule_resident<<<1, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        k_cuda_resident_segment_msg_deliver<<<g_aux, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        k_cuda_resident_geom_predict_resolve<<<g_main, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        k_cuda_resident_hist_attn_deref<<<g_main, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        k_cuda_resident_frontier_propagate<<<g_main, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        k_cuda_resident_weak_fork_eval<<<g_main, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        k_cuda_resident_retro_causal_traverse<<<g_aux, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        k_cuda_resident_plasticity_geom_upd<<<g_main, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        k_cuda_resident_quiet_consolidate<<<1, 256, 0, compute_stream_>>>(graph_view);
        k_cuda_wave_flip<<<1, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        k_cuda_commit_deltas<<<1, 256, 0, compute_stream_>>>(graph_view);
    }

    if (!is_chain) {
        k_cuda_commit_morpho_local<<<1, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        if (auto_quiet) {
            k_cuda_auto_quiet_if_idle<<<1, 256, 0, compute_stream_>>>(graph_view);
        }
        if (want_summary) {
            k_cuda_build_compact_summary<<<1, 256, 0, compute_stream_>>>(graph_view);
            cudaMemcpyAsync(pinned_.compact_summary, dev_.d_compact_summary,
                            sizeof(CompactSummaryV2), cudaMemcpyDeviceToHost, compute_stream_);
        } else {
            k_cuda_chain_finalize<<<1, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
            cudaMemcpyAsync(pinned_.chain_readback, dev_.d_chain_readback,
                            sizeof(CudaChainReadback), cudaMemcpyDeviceToHost, compute_stream_);
        }
    } else {
        k_cuda_chain_finalize<<<1, K_WARP_SIZE, 0, compute_stream_>>>(graph_view);
        cudaMemcpyAsync(pinned_.chain_readback, dev_.d_chain_readback,
                        sizeof(CudaChainReadback), cudaMemcpyDeviceToHost, compute_stream_);
    }

    err = cudaStreamEndCapture(compute_stream_, &graph);
    if (err != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        out_status = check_cuda(err != cudaSuccess ? err : cudaErrorUnknown);
        return nullptr;
    }

    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess || exec == nullptr) {
        out_status = check_cuda(err != cudaSuccess ? err : cudaErrorUnknown);
        return nullptr;
    }

    CudaGraphCacheEntry entry{};
    entry.max_waves = max_waves;
    entry.auto_quiet = aq;
    entry.det_mode = dm;
    entry.is_chain = ch;
    entry.want_summary = ws;
    entry.exec = exec;
    graph_cache_.push_back(entry);
    return exec;
}

void CudaContinuumBackend::shutdown() {
    if (compute_stream_) cudaStreamSynchronize(compute_stream_);
    if (h2d_stream_) cudaStreamSynchronize(h2d_stream_);
    if (d2h_stream_) cudaStreamSynchronize(d2h_stream_);
    invalidate_graphs();

    auto free_dev = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };

    free_dev(dev_.node_pages);
    free_dev(dev_.act_pages);
    free_dev(dev_.traj_pages);
    free_dev(dev_.edge_pages);
    free_dev(dev_.dim_group_pages);
    free_dev(dev_.cold_pages);
    free_dev(dev_.d_slow_manifold);
    free_dev(dev_.d_pending_preds);
    free_dev(dev_.d_sensory_packet);
    free_dev(dev_.d_last_readout);
    free_dev(dev_.d_readouts);
    free_dev(dev_.d_ingress_result);
    free_dev(dev_.d_ingress_frontier_count);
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
    free_dev(dev_.d_pending_pred_count);
    free_dev(dev_.d_act_page_count);
    free_dev(dev_.d_traj_page_count);
    free_dev(dev_.d_node_page_count);
    free_dev(dev_.d_edge_page_count);
    free_dev(dev_.d_dim_group_page_count);
    free_dev(dev_.d_cold_page_count);
    free_dev(dev_.d_geom_version);
    free_dev(dev_.d_law_version);
    free_dev(dev_.d_page_alloc_lock);
    free_dev(dev_.d_host_overflow_count);
    free_dev(dev_.d_frontier_parity);
    free_dev(dev_.d_frontier_in_count);
    free_dev(dev_.d_compact_wave_stamp);
    free_dev(dev_.d_quiet_cursor);
    free_dev(dev_.d_native_time);
    free_dev(dev_.d_quantum_ops_before);
    free_dev(dev_.d_op_headers);
    free_dev(dev_.d_compact_summary);
    free_dev(dev_.d_control_delta);
    free_dev(dev_.d_quantum_params);
    free_dev(dev_.d_chain_readback);
    free_dev(dev_.d_act_alloc_cursor);
    free_dev(dev_.d_traj_alloc_cursor);
    free_dev(dev_.d_next_device_logical_id);
    free_dev(dev_.d_min_next_ready_time);
    free_dev(dev_.d_region_locks);
    free_dev(dev_.d_compact_item_state);
    free_dev(dev_.d_traj_seen_keys);
    free_dev(dev_.d_traj_seen_stamps);
    free_dev(dev_.d_traj_seen_winners);
    free_dev(dev_.d_stats);

    free_host(pinned_.sensory_ingress);
    free_host(pinned_.proposals);
    free_host(pinned_.deltas);
    free_host(pinned_.batch_headers);
    free_host(pinned_.sensory_packet);
    free_host(pinned_.last_readout);
    free_host(pinned_.readouts);
    free_host(pinned_.ingress_result);
    free_host(pinned_.stats);
    free_host(pinned_.compact_summary);
    free_host(pinned_.control_delta);
    free_host(pinned_.quantum_params);
    free_host(pinned_.chain_readback);
    free_host(pinned_.min_next_ready_time);
    free_host(pinned_.next_device_logical_id);
    free_host(pinned_.counters);

    if (ev_h2d_done_)     { cudaEventDestroy(ev_h2d_done_);     ev_h2d_done_ = nullptr; }
    if (ev_compute_done_) { cudaEventDestroy(ev_compute_done_); ev_compute_done_ = nullptr; }
    if (ev_d2h_done_)     { cudaEventDestroy(ev_d2h_done_);     ev_d2h_done_ = nullptr; }
    if (compute_stream_)  { cudaStreamDestroy(compute_stream_); compute_stream_ = nullptr; }
    if (h2d_stream_)      { cudaStreamDestroy(h2d_stream_);     h2d_stream_ = nullptr; }
    if (d2h_stream_)      { cudaStreamDestroy(d2h_stream_);     d2h_stream_ = nullptr; }

    base_frontier_in_ = nullptr;
    base_frontier_out_ = nullptr;
    allocated_vram_bytes_ = 0;
    total_h2d_bytes_ = 0;
    total_d2h_bytes_ = 0;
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
        invalidate_graphs();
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
                        dirty_.dim_h2d, dirty_.dim_d2h)) != CudaBackendStatus::OK ||
        (st = grow_pool(dev_.cold_pages, dev_.cold_page_cap, required.max_cold_pages,
                        dirty_.cold_h2d, dirty_.cold_d2h)) != CudaBackendStatus::OK) {
        last_status_ = st;
        return st;
    }

    if (required.max_pending_preds > dev_.pending_pred_cap) {
        std::vector<uint8_t> dummy_a, dummy_b;
        if ((st = grow_pool(dev_.d_pending_preds, dev_.pending_pred_cap, required.max_pending_preds,
                            dummy_a, dummy_b)) != CudaBackendStatus::OK) {
            last_status_ = st;
            return st;
        }
        dirty_.pending_preds_h2d = true;
    }

    if (required.max_seg_messages > dev_.seg_message_cap) {
        std::vector<uint8_t> dummy_a, dummy_b;
        if ((st = grow_pool(dev_.seg_messages, dev_.seg_message_cap, required.max_seg_messages,
                            dummy_a, dummy_b)) != CudaBackendStatus::OK) {
            last_status_ = st;
            return st;
        }
        dirty_.seg_messages_h2d = true;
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
        invalidate_graphs();
        return CudaBackendStatus::OK;
    };

    dev_.max_horizon_cap = required.max_horizon_cap;
    dev_.max_weak_forks_per_traj = required.max_weak_forks_per_traj;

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
                            dev_.dim_group_page_cap, dirty_.dim_h2d)) != CudaBackendStatus::OK ||
        (st = sync_pool_h2d(dev_.cold_pages, host_mirror.cold_pages, host_mirror.cold_page_count,
                            dev_.cold_page_cap, dirty_.cold_h2d)) != CudaBackendStatus::OK) {
        last_status_ = st;
        return st;
    }

    dev_.node_page_count = std::min(host_mirror.node_page_count, dev_.node_page_cap);
    dev_.act_page_count  = std::min(host_mirror.act_page_count, dev_.act_page_cap);
    dev_.traj_page_count = std::min(host_mirror.traj_page_count, dev_.traj_page_cap);
    dev_.edge_page_count = std::min(host_mirror.edge_page_count, dev_.edge_page_cap);
    dev_.dim_group_page_count = std::min(host_mirror.dim_group_page_count, dev_.dim_group_page_cap);
    dev_.cold_page_count = std::min(host_mirror.cold_page_count, dev_.cold_page_cap);

    if (dev_.d_act_page_count != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_act_page_count, &dev_.act_page_count,
                                        sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += sizeof(uint32_t);
    }
    if (dev_.d_traj_page_count != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_traj_page_count, &dev_.traj_page_count,
                                        sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += sizeof(uint32_t);
    }
    if (dev_.d_node_page_count != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_node_page_count, &dev_.node_page_count,
                                        sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += sizeof(uint32_t);
    }
    if (dev_.d_edge_page_count != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_edge_page_count, &dev_.edge_page_count,
                                        sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += sizeof(uint32_t);
    }
    if (dev_.d_dim_group_page_count != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_dim_group_page_count, &dev_.dim_group_page_count,
                                        sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += sizeof(uint32_t);
    }
    if (dev_.d_cold_page_count != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_cold_page_count, &dev_.cold_page_count,
                                        sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += sizeof(uint32_t);
    }
    if (dev_.d_geom_version != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_geom_version, &host_mirror.geom_version,
                                        sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += sizeof(uint32_t);
    }
    if (dev_.d_law_version != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_law_version, &host_mirror.law_version,
                                        sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += sizeof(uint32_t);
    }

    if (host_mirror.max_horizon_cap > 0u) dev_.max_horizon_cap = host_mirror.max_horizon_cap;
    if (host_mirror.max_weak_forks_per_traj > 0u) dev_.max_weak_forks_per_traj = host_mirror.max_weak_forks_per_traj;
    dev_.current_geom_version = host_mirror.geom_version;
    dev_.current_law_version = host_mirror.law_version;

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

    if (dirty_.slow_manifold_h2d && host_mirror.slow_manifold != nullptr && dev_.d_slow_manifold != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_slow_manifold, host_mirror.slow_manifold,
                                        sizeof(SlowManifoldV2), cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += sizeof(SlowManifoldV2);
        dirty_.slow_manifold_h2d = false;
    }

    if (dirty_.pending_preds_h2d && dev_.d_pending_preds != nullptr) {
        const uint32_t pc = (host_mirror.pending_preds != nullptr)
                                ? std::min(host_mirror.pending_pred_count, dev_.pending_pred_cap)
                                : 0u;
        if (pc > 0u) {
            st = check_cuda(cudaMemcpyAsync(dev_.d_pending_preds, host_mirror.pending_preds,
                                            pc * sizeof(PendingPrediction), cudaMemcpyHostToDevice, h2d_stream_));
            if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
            bytes_sent += static_cast<uint64_t>(pc) * sizeof(PendingPrediction);
        }
        dev_.current_pending_pred_count = pc;
        if (dev_.d_pending_pred_count != nullptr) {
            st = check_cuda(cudaMemcpyAsync(dev_.d_pending_pred_count, &pc,
                                            sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
            if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
            bytes_sent += sizeof(uint32_t);
        }
        dirty_.pending_preds_h2d = false;
    }

    if (dirty_.seg_messages_h2d && dev_.seg_messages != nullptr) {
        const uint32_t mc = (host_mirror.seg_messages != nullptr)
                                ? std::min(host_mirror.seg_msg_count, dev_.seg_message_cap)
                                : 0u;
        if (mc > 0u) {
            st = check_cuda(cudaMemcpyAsync(dev_.seg_messages, host_mirror.seg_messages,
                                            mc * sizeof(SegmentMessageV2), cudaMemcpyHostToDevice, h2d_stream_));
            if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
            bytes_sent += static_cast<uint64_t>(mc) * sizeof(SegmentMessageV2);
        }
        if (dev_.d_seg_msg_count != nullptr) {
            st = check_cuda(cudaMemcpyAsync(dev_.d_seg_msg_count, &mc,
                                            sizeof(uint32_t), cudaMemcpyHostToDevice, h2d_stream_));
            if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
            bytes_sent += sizeof(uint32_t);
        }
        dirty_.seg_messages_h2d = false;
    }

    if (dirty_.readouts_h2d && host_mirror.readouts != nullptr && dev_.d_readouts != nullptr) {
        st = check_cuda(cudaMemcpyAsync(dev_.d_readouts, host_mirror.readouts,
                                        READOUT_TABLE_CAP * sizeof(BimodalReadout),
                                        cudaMemcpyHostToDevice, h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += static_cast<uint64_t>(READOUT_TABLE_CAP) * sizeof(BimodalReadout);
        dirty_.readouts_h2d = false;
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
            invalidate_graphs();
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
    if (st == CudaBackendStatus::OK && bytes_sent > 0ULL) {
        total_h2d_bytes_ += bytes_sent;
        if (pinned_.stats != nullptr) pinned_.stats->host_to_device_bytes += bytes_sent;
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
                            dev_.traj_page_cap, dirty_.traj_d2h)) != CudaBackendStatus::OK ||
        (st = sync_pool_d2h(dev_.edge_pages, host_mirror.edge_pages, host_mirror.edge_page_count,
                            dev_.edge_page_cap, dirty_.edge_d2h)) != CudaBackendStatus::OK ||
        (st = sync_pool_d2h(dev_.dim_group_pages, host_mirror.dim_group_pages, host_mirror.dim_group_page_count,
                            dev_.dim_group_page_cap, dirty_.dim_d2h)) != CudaBackendStatus::OK ||
        (st = sync_pool_d2h(dev_.cold_pages, host_mirror.cold_pages, host_mirror.cold_page_count,
                            dev_.cold_page_cap, dirty_.cold_d2h)) != CudaBackendStatus::OK) {
        last_status_ = st;
        return st;
    }

    st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st == CudaBackendStatus::OK && bytes_recv > 0ULL) {
        total_d2h_bytes_ += bytes_recv;
        if (pinned_.stats != nullptr) pinned_.stats->device_to_host_bytes += bytes_recv;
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
        ownership_.frontier = DomainOwner::DEVICE;
        ownership_.frontier_ver++;
        mirror_ownership_to_state();
        total_h2d_bytes_ += static_cast<uint64_t>(count) * sizeof(WorkItem);
        if (pinned_.stats != nullptr) {
            pinned_.stats->host_to_device_bytes += static_cast<uint64_t>(count) * sizeof(WorkItem);
        }
    }
    last_status_ = st;
    return st;
}

CudaBackendStatus CudaContinuumBackend::ingest_event_to_device(
    const CudaSensoryPacket& pkt,
    const WorkItem* new_items,
    uint32_t new_count)
{
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }
    if (new_count > 0u && new_items == nullptr) {
        last_status_ = CudaBackendStatus::INVALID_ARGUMENT;
        return last_status_;
    }

    // Promote pending frontier_out on device first so existing queued work is preserved
    if (frontier_out_pending_) {
        CudaBackendStatus st_swap = check_cuda(cudaMemcpyAsync(
            &pinned_.counters[1], dev_.d_next_frontier_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
        if (st_swap == CudaBackendStatus::OK) st_swap = check_cuda(cudaStreamSynchronize(compute_stream_));
        if (st_swap != CudaBackendStatus::OK) {
            last_status_ = st_swap;
            return st_swap;
        }
        total_d2h_bytes_ += sizeof(uint32_t);
        std::swap(dev_.frontier_in, dev_.frontier_out);
        dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
        frontier_out_pending_ = false;
    }

    if (dev_.current_frontier_in_count + new_count > dev_.frontier_cap) {
        last_status_ = CudaBackendStatus::CAPACITY_EXCEEDED;
        return last_status_;
    }

    uint64_t bytes_sent = 0ULL;
    CudaBackendStatus st = CudaBackendStatus::OK;

    if (new_count > 0u) {
        std::memcpy(pinned_.sensory_ingress, new_items, new_count * sizeof(WorkItem));
        st = check_cuda(cudaMemcpyAsync(
            dev_.frontier_in + dev_.current_frontier_in_count,
            pinned_.sensory_ingress,
            new_count * sizeof(WorkItem),
            cudaMemcpyHostToDevice,
            h2d_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        bytes_sent += static_cast<uint64_t>(new_count) * sizeof(WorkItem);
    }

    *pinned_.sensory_packet = pkt;
    st = check_cuda(cudaMemcpyAsync(
        dev_.d_sensory_packet, pinned_.sensory_packet,
        sizeof(CudaSensoryPacket), cudaMemcpyHostToDevice, h2d_stream_));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
    bytes_sent += sizeof(CudaSensoryPacket);

    st = check_cuda(cudaEventRecord(ev_h2d_done_, h2d_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(compute_stream_, ev_h2d_done_, 0u));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

    dev_.current_frontier_in_count += new_count;
    dev_.current_native_time = std::max(dev_.current_native_time, pkt.event_time);
    cuda_launch_ingest_sensory_packet(dev_, compute_stream_);
    st = check_cuda(cudaGetLastError());
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

    // Read back compact 40-byte IngressResult + 4-byte frontier count (ZERO full D2H sync!)
    st = check_cuda(cudaEventRecord(ev_compute_done_, compute_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(d2h_stream_, ev_compute_done_, 0u));
    uint64_t bytes_recv = 0ULL;
    if (st == CudaBackendStatus::OK && dev_.d_ingress_result != nullptr && pinned_.ingress_result != nullptr) {
        st = check_cuda(cudaMemcpyAsync(
            pinned_.ingress_result, dev_.d_ingress_result,
            sizeof(IngressResult), cudaMemcpyDeviceToHost, d2h_stream_));
        bytes_recv += sizeof(IngressResult);
    }
    if (st == CudaBackendStatus::OK && dev_.d_ingress_frontier_count != nullptr && pinned_.counters != nullptr) {
        st = check_cuda(cudaMemcpyAsync(
            &pinned_.counters[3], dev_.d_ingress_frontier_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_));
        bytes_recv += sizeof(uint32_t);
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

    if (pinned_.counters != nullptr) {
        dev_.current_frontier_in_count = std::min(pinned_.counters[3], dev_.frontier_cap);
    }
    ownership_.frontier = DomainOwner::DEVICE;
    ownership_.hot_pages = DomainOwner::DEVICE;
    ownership_.id_maps = DomainOwner::DEVICE;
    ownership_.frontier_ver++;
    ownership_.hot_pages_ver++;
    ownership_.id_maps_ver++;
    mirror_ownership_to_state();

    total_h2d_bytes_ += bytes_sent;
    total_d2h_bytes_ += bytes_recv;
    if (pinned_.stats != nullptr) {
        pinned_.stats->host_to_device_bytes += bytes_sent;
        pinned_.stats->device_to_host_bytes += bytes_recv;
    }
    last_status_ = CudaBackendStatus::OK;
    return last_status_;
}

CudaBackendStatus CudaContinuumBackend::ingest_event_to_device(
    const CudaSensoryPacket& pkt,
    const std::vector<WorkItem>& new_items)
{
    return ingest_event_to_device(pkt, new_items.data(), static_cast<uint32_t>(new_items.size()));
}

IngressResult CudaContinuumBackend::ingest_event_to_device(
    const SensoryIngressPacket& pkt,
    const WorkItem* new_items,
    uint32_t new_count)
{
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::ingest_event_to_device: not initialized");
    }

    CudaSensoryPacket cpkt{};
    cpkt.event_time = pkt.native_time;
    cpkt.event_correlation_id = pkt.event_correlation_id;
    cpkt.target_traj_id = pkt.target_traj_id;
    cpkt.bound_pred_act_id = (pkt.has_consequence != 0u) ? pkt.pred_act_id : 0ULL;
    cpkt.created_act_id = (pkt.has_input != 0u) ? pkt.pred_act_id : 0ULL;
    cpkt.resolved_node_id = pkt.target_node_id;
    if (new_count > 0u && new_items != nullptr) {
        cpkt.segment_id = new_items[0].segment_id;
        cpkt.region_id = new_items[0].region_id;
    }
    cpkt.organ_id = 0u;
    cpkt.has_input = pkt.has_input;
    cpkt.has_consequence = pkt.has_consequence;
    cpkt.bind_self_conseq = (pkt.has_input != 0u && pkt.has_consequence != 0u) ? 1u : 0u;
    cpkt.has_ctx = pkt.has_ctx;
    cpkt.consequence_mag = pkt.consequence_mag;
    cpkt.salience_mod = 0.5f;
    std::memcpy(cpkt.x_obs, pkt.x_obs, sizeof(float) * D_OBS_V2);
    std::memcpy(cpkt.c_obs, pkt.c_obs, sizeof(float) * D_CTX_V2);
    std::memcpy(cpkt.y_obs, pkt.y_obs, sizeof(float) * D_OUT_V2);
    if (pkt.has_input != 0u) {
        sc_canon_project_obs_to_z(pkt.x_obs, pkt.c_obs, pkt.has_ctx, cpkt.z_geom);
    }

    CudaBackendStatus st = ingest_event_to_device(cpkt, new_items, new_count);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::ingest_event_to_device failed: ") + cuda_status_str(st));
    }

    ownership_.frontier = DomainOwner::DEVICE;
    mirror_ownership_to_state();
    if (state_ != nullptr) state_->frontier.clear();
    return (pinned_.ingress_result != nullptr) ? *pinned_.ingress_result : IngressResult{};
}

CudaBackendStatus CudaContinuumBackend::compact_and_schedule_device(
    uint32_t raw_item_count,
    double native_time,
    uint32_t max_batches,
    uint32_t& out_batch_count)
{
    out_batch_count = 0u;
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }

    CudaBackendStatus st = check_cuda(cudaMemsetAsync(dev_.d_next_frontier_count, 0, sizeof(uint32_t), compute_stream_));
    if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

    // Advance wave stamp cleanly for lock-free per-trajectory concurrency guard
    compact_wave_stamp_++;
    if (compact_wave_stamp_ == 0u) {
        compact_wave_stamp_ = 1u;
        st = check_cuda(cudaMemsetAsync(dev_.d_traj_seen_stamps, 0, traj_seen_cap_ * sizeof(uint32_t), compute_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
    }
    dev_.compact_wave_stamp = compact_wave_stamp_;

    cuda_launch_work_compact_and_schedule(dev_, raw_item_count, native_time, max_batches, compute_stream_);

    st = check_cuda(cudaMemcpyAsync(&pinned_.counters[3], dev_.d_batch_count, sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, compute_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
    if (st == CudaBackendStatus::OK) {
        total_d2h_bytes_ += sizeof(uint32_t);
        out_batch_count = std::min(pinned_.counters[3], dev_.batch_header_cap);
        if (out_batch_count > 0u) {
            st = check_cuda(cudaMemcpyAsync(
                pinned_.batch_headers, dev_.batch_headers,
                out_batch_count * sizeof(WorkBatchHeader), cudaMemcpyDeviceToHost, compute_stream_));
            if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
            if (st == CudaBackendStatus::OK) {
                total_d2h_bytes_ += static_cast<uint64_t>(out_batch_count) * sizeof(WorkBatchHeader);
            }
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
    return compact_and_schedule_device(raw_item_count, native_time, 0u, out_batch_count);
}

void CudaContinuumBackend::bind_state(ContinuumV2State* state) {
    state_ = state;
    frontier_out_pending_ = false;
    ownership_ = DomainOwnership{};
    mirror_ownership_to_state();
    if (state_ != nullptr) {
        equiv_.deterministic_reduction = state_->cfg.deterministic_reduction;
        dev_.cfg = state_->cfg;
        dev_.current_native_time = state_->native_time;
        dev_.max_horizon_cap = state_->budget.max_horizon_cap;
        dev_.max_weak_forks_per_traj = state_->budget.max_weak_forks_per_traj;
        dev_.current_geom_version = state_->geom_version;
        dev_.current_law_version = state_->law_version;
        if (initialized_) {
            dirty_.resize(dev_.node_page_cap, dev_.act_page_cap, dev_.traj_page_cap,
                          dev_.edge_page_cap, dev_.dim_group_page_cap, dev_.cold_page_cap);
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
    dev_.max_weak_forks_per_traj = state_->budget.max_weak_forks_per_traj;
    dev_.current_geom_version = state_->geom_version;
    dev_.current_law_version = state_->law_version;

    CudaBackendStatus st = ensure_capacity(
        state_->budget,
        static_cast<uint32_t>(state_->node_id_map.entries.size()),
        static_cast<uint32_t>(state_->act_id_map.entries.size()),
        static_cast<uint32_t>(state_->traj_id_map.entries.size()),
        static_cast<uint32_t>(state_->edge_id_map.entries.size()));
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::ensure_capacity failed: ") + cuda_status_str(st));
    }

    // Rehash host IdMapTables to exact device table capacities so upload mask == download mask
    // and GPU-side allocations never overflow initial small host maps.
    if (state_->node_id_map.entries.size() < id_map_cap_node_) state_->node_id_map.rehash(id_map_cap_node_);
    if (state_->act_id_map.entries.size()  < id_map_cap_act_)  state_->act_id_map.rehash(id_map_cap_act_);
    if (state_->traj_id_map.entries.size() < id_map_cap_traj_) state_->traj_id_map.rehash(id_map_cap_traj_);
    if (state_->edge_id_map.entries.size() < id_map_cap_edge_) state_->edge_id_map.rehash(id_map_cap_edge_);

    dirty_.mark_all_h2d();
    HostArenaMirror mirror = HostArenaMirror::from_state(*state_);
    st = upload_dirty_pages(mirror);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::upload_dirty_pages failed: ") + cuda_status_str(st));
    }

    // Ensure device odd ID allocator remains strictly odd, disjoint, and monotonic across checkpoints
    host_next_device_logical_id_ = (std::max(state_->next_device_logical_id, host_next_device_logical_id_) | 1ULL);
    state_->next_device_logical_id = host_next_device_logical_id_;
    *pinned_.next_device_logical_id = host_next_device_logical_id_;
    uint64_t sync_h2d = 0ULL;
    st = check_cuda(cudaMemcpyAsync(dev_.d_next_device_logical_id, pinned_.next_device_logical_id,
                                    sizeof(uint64_t), cudaMemcpyHostToDevice, h2d_stream_));
    if (st == CudaBackendStatus::OK) sync_h2d += sizeof(uint64_t);
    if (st == CudaBackendStatus::OK && dev_.d_stats != nullptr && pinned_.stats != nullptr) {
        AccountingStats upload_stats = state_->stats;
        upload_stats.host_to_device_bytes = 0ULL;
        upload_stats.device_to_host_bytes = 0ULL;
        *pinned_.stats = upload_stats;
        st = check_cuda(cudaMemcpyAsync(dev_.d_stats, pinned_.stats,
                                        sizeof(AccountingStats), cudaMemcpyHostToDevice, h2d_stream_));
        if (st == CudaBackendStatus::OK) sync_h2d += sizeof(AccountingStats);
    }
    if (st == CudaBackendStatus::OK && dev_.d_last_readout != nullptr && pinned_.last_readout != nullptr) {
        *pinned_.last_readout = state_->last_readout;
        st = check_cuda(cudaMemcpyAsync(dev_.d_last_readout, pinned_.last_readout,
                                        sizeof(BimodalReadout), cudaMemcpyHostToDevice, h2d_stream_));
        if (st == CudaBackendStatus::OK) sync_h2d += sizeof(BimodalReadout);
    }
    if (st == CudaBackendStatus::OK && ownership_.frontier == DomainOwner::HOST &&
        dev_.d_min_next_ready_time != nullptr && pinned_.min_next_ready_time != nullptr) {
        *pinned_.min_next_ready_time = 1e308;
        st = check_cuda(cudaMemcpyAsync(dev_.d_min_next_ready_time, pinned_.min_next_ready_time,
                                        sizeof(double), cudaMemcpyHostToDevice, h2d_stream_));
        if (st == CudaBackendStatus::OK) sync_h2d += sizeof(double);
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaEventRecord(ev_h2d_done_, h2d_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(compute_stream_, ev_h2d_done_, 0u));
    if (st != CudaBackendStatus::OK) {
        last_status_ = st;
        throw std::runtime_error(std::string("CudaContinuumBackend::sync_host_to_device ID/stats sync failed: ") + cuda_status_str(st));
    }
    total_h2d_bytes_ += sync_h2d;
    invalidate_graphs();

    if (ownership_.frontier == DomainOwner::HOST) {
        // Host owns the authoritative frontier (e.g. initial upload, checkpoint restore, or host quiet boundary):
        // replace device frontier_in cleanly (never append stale host snapshot onto live device frontier!).
        frontier_out_pending_ = false;
        const uint32_t n = std::min<uint32_t>(
            static_cast<uint32_t>(state_->frontier.size()), dev_.frontier_cap);
        if (n > 0u) {
            st = stage_sensory_ingress(state_->frontier.data(), n);
            if (st != CudaBackendStatus::OK) {
                throw std::runtime_error(std::string("CudaContinuumBackend::stage_sensory_ingress failed: ") + cuda_status_str(st));
            }
            state_->frontier.clear();
        } else {
            dev_.current_frontier_in_count = 0u;
        }
    }

    ownership_.hot_pages = DomainOwner::COHERENT_SHARED;
    ownership_.frontier = DomainOwner::DEVICE;
    ownership_.id_maps = DomainOwner::COHERENT_SHARED;
    ownership_.regions_mod = DomainOwner::COHERENT_SHARED;
    ownership_.hot_pages_ver++;
    ownership_.frontier_ver++;
    ownership_.id_maps_ver++;
    ownership_.regions_mod_ver++;
    mirror_ownership_to_state();
}

void CudaContinuumBackend::sync_device_to_host() {
    if (state_ == nullptr || !initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::sync_device_to_host: not initialized");
    }

    synchronize();

    // Promote pending frontier_out so frontier_in always holds the authoritative frontier
    if (frontier_out_pending_) {
        CudaBackendStatus st_swap = check_cuda(cudaMemcpy(
            &pinned_.counters[1], dev_.d_next_frontier_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (st_swap != CudaBackendStatus::OK) {
            last_status_ = st_swap;
            throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host frontier count failed: ") + cuda_status_str(st_swap));
        }
        total_d2h_bytes_ += sizeof(uint32_t);
        std::swap(dev_.frontier_in, dev_.frontier_out);
        dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
        frontier_out_pending_ = false;
    }

    // 1. Read back scalar device counters (act/traj/node/edge/dg/cold pages, geom_version, law_version, seg_msgs, pending_preds, next_device_logical_id, last_readout)
    CudaBackendStatus st = CudaBackendStatus::OK;
    if ((st = check_cuda(cudaMemcpyAsync(&pinned_.counters[4], dev_.d_act_page_count,
                                         sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpyAsync(&pinned_.counters[5], dev_.d_traj_page_count,
                                         sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpyAsync(&pinned_.counters[6], dev_.d_seg_msg_count,
                                         sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpyAsync(&pinned_.counters[7], dev_.d_pending_pred_count,
                                         sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpyAsync(&pinned_.counters[8], dev_.d_node_page_count,
                                         sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpyAsync(&pinned_.counters[9], dev_.d_edge_page_count,
                                         sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpyAsync(&pinned_.counters[10], dev_.d_dim_group_page_count,
                                         sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpyAsync(&pinned_.counters[11], dev_.d_cold_page_count,
                                         sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (st = check_cuda(cudaMemcpyAsync(&pinned_.counters[12], dev_.d_geom_version,
                                         sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (dev_.d_law_version != nullptr &&
         (st = check_cuda(cudaMemcpyAsync(&pinned_.counters[14], dev_.d_law_version,
                                          sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK) ||
        (st = check_cuda(cudaMemcpyAsync(pinned_.next_device_logical_id, dev_.d_next_device_logical_id,
                                         sizeof(uint64_t), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK ||
        (dev_.d_last_readout != nullptr && pinned_.last_readout != nullptr &&
         (st = check_cuda(cudaMemcpyAsync(pinned_.last_readout, dev_.d_last_readout,
                                          sizeof(BimodalReadout), cudaMemcpyDeviceToHost, d2h_stream_))) != CudaBackendStatus::OK) ||
        (st = check_cuda(cudaStreamSynchronize(d2h_stream_))) != CudaBackendStatus::OK) {
        last_status_ = st;
        throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host counters failed: ") + cuda_status_str(st));
    }
    total_d2h_bytes_ += 10ULL * sizeof(uint32_t) + sizeof(uint64_t) +
                        ((dev_.d_last_readout != nullptr && pinned_.last_readout != nullptr) ? sizeof(BimodalReadout) : 0ULL);

    const uint32_t dev_act_pages  = std::min(pinned_.counters[4], dev_.act_page_cap);
    const uint32_t dev_traj_pages = std::min(pinned_.counters[5], dev_.traj_page_cap);
    const uint32_t dev_seg_msgs   = std::min(pinned_.counters[6], dev_.seg_message_cap);
    const uint32_t dev_pending_preds = std::min(pinned_.counters[7], dev_.pending_pred_cap);
    const uint32_t dev_node_pages = std::min(pinned_.counters[8], dev_.node_page_cap);
    const uint32_t dev_edge_pages = std::min(pinned_.counters[9], dev_.edge_page_cap);
    const uint32_t dev_dg_pages   = std::min(pinned_.counters[10], dev_.dim_group_page_cap);
    const uint32_t dev_cold_pages = std::min(pinned_.counters[11], dev_.cold_page_cap);
    const uint32_t dev_geom_ver   = pinned_.counters[12];
    const uint32_t dev_law_ver    = (dev_.d_law_version != nullptr) ? pinned_.counters[14] : dev_.current_law_version;

    dev_.act_page_count       = std::max(dev_.act_page_count, dev_act_pages);
    dev_.traj_page_count      = std::max(dev_.traj_page_count, dev_traj_pages);
    dev_.node_page_count      = std::max(dev_.node_page_count, dev_node_pages);
    dev_.edge_page_count      = std::max(dev_.edge_page_count, dev_edge_pages);
    dev_.dim_group_page_count = std::max(dev_.dim_group_page_count, dev_dg_pages);
    dev_.cold_page_count      = std::max(dev_.cold_page_count, dev_cold_pages);
    dev_.current_law_version  = std::max(dev_.current_law_version, dev_law_ver);
    if (dev_geom_ver > state_->geom_version) state_->geom_version = dev_geom_ver;
    if (dev_law_ver > state_->law_version) state_->law_version = dev_law_ver;

    // Resize ALL host page vectors if device allocated additional pages within budget
    while (state_->node_pages.size() < dev_node_pages) {
        NodePage np{};
        np.page_idx = static_cast<uint32_t>(state_->node_pages.size());
        state_->node_pages.push_back(np);
    }
    while (state_->act_pages.size() < dev_act_pages) {
        ActivationPage ap{};
        ap.page_idx = static_cast<uint32_t>(state_->act_pages.size());
        state_->act_pages.push_back(ap);
    }
    while (state_->traj_pages.size() < dev_traj_pages) {
        TrajectoryPage tp{};
        tp.page_idx = static_cast<uint32_t>(state_->traj_pages.size());
        state_->traj_pages.push_back(tp);
    }
    while (state_->edge_pages.size() < dev_edge_pages) {
        EdgePage ep{};
        ep.page_idx = static_cast<uint32_t>(state_->edge_pages.size());
        state_->edge_pages.push_back(ep);
    }
    while (state_->dim_group_pages.size() < dev_dg_pages) {
        DimGroupPage dg{};
        state_->dim_group_pages.push_back(dg);
    }
    while (state_->cold_pages.size() < dev_cold_pages) {
        ColdSummaryPage cp{};
        cp.page_idx = static_cast<uint32_t>(state_->cold_pages.size());
        state_->cold_pages.push_back(cp);
    }
    dirty_.resize(dev_.node_page_cap, dev_.act_page_cap, dev_.traj_page_cap,
                  dev_.edge_page_cap, dev_.dim_group_page_cap, dev_.cold_page_cap);
    dirty_.mark_all_d2h();

    // 2. Download ALL hot pages
    HostArenaMirror mirror = HostArenaMirror::from_state(*state_);
    st = download_dirty_pages(mirror);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::download_dirty_pages failed: ") + cuda_status_str(st));
    }

    uint64_t bytes_recv = 0ULL;

    // 3. Download ALL IdMapTables and recompute host entry counts
    auto dl_map = [&](const IdMapEntry* d_m, IdMapTable& h_tbl, uint32_t d_cap) -> CudaBackendStatus {
        if (d_m == nullptr || d_cap == 0u) return CudaBackendStatus::OK;
        h_tbl.entries.resize(d_cap);
        h_tbl.mask = d_cap - 1u;
        CudaBackendStatus r = check_cuda(cudaMemcpyAsync(
            h_tbl.entries.data(), d_m, static_cast<size_t>(d_cap) * sizeof(IdMapEntry),
            cudaMemcpyDeviceToHost, d2h_stream_));
        if (r != CudaBackendStatus::OK) return r;
        bytes_recv += static_cast<uint64_t>(d_cap) * sizeof(IdMapEntry);
        return CudaBackendStatus::OK;
    };
    if ((st = dl_map(dev_.node_id_map, state_->node_id_map, id_map_cap_node_)) != CudaBackendStatus::OK ||
        (st = dl_map(dev_.act_id_map,  state_->act_id_map,  id_map_cap_act_))  != CudaBackendStatus::OK ||
        (st = dl_map(dev_.traj_id_map, state_->traj_id_map, id_map_cap_traj_)) != CudaBackendStatus::OK ||
        (st = dl_map(dev_.edge_id_map, state_->edge_id_map, id_map_cap_edge_)) != CudaBackendStatus::OK) {
        last_status_ = st;
        throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host id_maps failed: ") + cuda_status_str(st));
    }

    // 4. Download device frontier
    const uint32_t fcnt = std::min(dev_.current_frontier_in_count, dev_.frontier_cap);
    state_->frontier.resize(fcnt);
    if (fcnt > 0u) {
        st = check_cuda(cudaMemcpyAsync(
            state_->frontier.data(), dev_.frontier_in,
            static_cast<size_t>(fcnt) * sizeof(WorkItem), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st != CudaBackendStatus::OK) {
            last_status_ = st;
            throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host frontier failed: ") + cuda_status_str(st));
        }
        bytes_recv += static_cast<uint64_t>(fcnt) * sizeof(WorkItem);
    }

    // 5. Download pending_preds
    state_->pending_preds.resize(dev_pending_preds);
    if (dev_pending_preds > 0u && dev_.d_pending_preds != nullptr) {
        st = check_cuda(cudaMemcpyAsync(
            state_->pending_preds.data(), dev_.d_pending_preds,
            static_cast<size_t>(dev_pending_preds) * sizeof(PendingPrediction),
            cudaMemcpyDeviceToHost, d2h_stream_));
        if (st != CudaBackendStatus::OK) {
            last_status_ = st;
            throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host pending_preds failed: ") + cuda_status_str(st));
        }
        bytes_recv += static_cast<uint64_t>(dev_pending_preds) * sizeof(PendingPrediction);
    }

    // 6. Download seg_messages
    state_->seg_messages.resize(dev_seg_msgs);
    if (dev_seg_msgs > 0u && dev_.seg_messages != nullptr) {
        st = check_cuda(cudaMemcpyAsync(
            state_->seg_messages.data(), dev_.seg_messages,
            static_cast<size_t>(dev_seg_msgs) * sizeof(SegmentMessageV2),
            cudaMemcpyDeviceToHost, d2h_stream_));
        if (st != CudaBackendStatus::OK) {
            last_status_ = st;
            throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host seg_messages failed: ") + cuda_status_str(st));
        }
        bytes_recv += static_cast<uint64_t>(dev_seg_msgs) * sizeof(SegmentMessageV2);
    }

    // 7. Download regions & segments
    const uint32_t rc = std::min(dev_.region_count, MAX_REGIONS_V2);
    if (rc > 0u && dev_.regions != nullptr) {
        st = check_cuda(cudaMemcpyAsync(
            state_->regions, dev_.regions,
            static_cast<size_t>(rc) * sizeof(RegionV2), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st != CudaBackendStatus::OK) {
            last_status_ = st;
            throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host regions failed: ") + cuda_status_str(st));
        }
        bytes_recv += static_cast<uint64_t>(rc) * sizeof(RegionV2);
    }
    const uint32_t sc = std::min(dev_.segment_count, MAX_SEGMENTS_V2);
    if (sc > 0u && dev_.segments != nullptr) {
        st = check_cuda(cudaMemcpyAsync(
            state_->segments, dev_.segments,
            static_cast<size_t>(sc) * sizeof(PhysicalSegmentV2), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st != CudaBackendStatus::OK) {
            last_status_ = st;
            throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host segments failed: ") + cuda_status_str(st));
        }
        bytes_recv += static_cast<uint64_t>(sc) * sizeof(PhysicalSegmentV2);
    }

    // 7b. Download transaction-scoped readouts table & SlowManifoldV2 (trained on device during quiet!)
    if (dev_.d_readouts != nullptr) {
        st = check_cuda(cudaMemcpyAsync(
            state_->readouts, dev_.d_readouts,
            READOUT_TABLE_CAP * sizeof(BimodalReadout), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st != CudaBackendStatus::OK) {
            last_status_ = st;
            throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host readouts failed: ") + cuda_status_str(st));
        }
        bytes_recv += static_cast<uint64_t>(READOUT_TABLE_CAP) * sizeof(BimodalReadout);
    }
    if (dev_.d_slow_manifold != nullptr) {
        st = check_cuda(cudaMemcpyAsync(
            &state_->slow_manifold, dev_.d_slow_manifold,
            sizeof(SlowManifoldV2), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st != CudaBackendStatus::OK) {
            last_status_ = st;
            throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host slow_manifold failed: ") + cuda_status_str(st));
        }
        bytes_recv += sizeof(SlowManifoldV2);
    }

    st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st != CudaBackendStatus::OK) {
        last_status_ = st;
        throw std::runtime_error(std::string("CudaContinuumBackend::sync_device_to_host sync failed: ") + cuda_status_str(st));
    }
    total_d2h_bytes_ += bytes_recv;

    auto recount_map = [](IdMapTable& tbl) {
        uint32_t cnt = 0u;
        for (const auto& e : tbl.entries) {
            if (e.logical_id != 0ULL && e.logical_id != UINT64_MAX) cnt++;
        }
        tbl.count = cnt;
    };
    recount_map(state_->node_id_map);
    recount_map(state_->act_id_map);
    recount_map(state_->traj_id_map);
    recount_map(state_->edge_id_map);

    // 8. Sync d_next_device_logical_id & last_readout & stats & native_time
    const uint64_t dev_val = (*pinned_.next_device_logical_id) | 1ULL;
    state_->next_device_logical_id = (std::max(state_->next_device_logical_id, dev_val) | 1ULL);
    host_next_device_logical_id_ = state_->next_device_logical_id;
    if (dev_.d_last_readout != nullptr && pinned_.last_readout != nullptr &&
        pinned_.last_readout->act_logical_id != 0ULL) {
        state_->last_readout = *pinned_.last_readout;
    }
    state_->native_time = std::max(state_->native_time, dev_.current_native_time);

    AccountingStats dev_stats{};
    st = readback_stats(dev_stats);
    if (st == CudaBackendStatus::OK) {
        // Keep transport byte counters observer-neutral in state_->stats (header accounting is hashed)
        dev_stats.host_to_device_bytes = 0ULL;
        dev_stats.device_to_host_bytes = 0ULL;
        state_->stats = dev_stats;
    }

    // 9. Update DomainOwnership cleanly to HOST for checkpoint / quiet / inspect boundary
    ownership_.hot_pages = DomainOwner::HOST;
    ownership_.frontier = DomainOwner::HOST;
    ownership_.id_maps = DomainOwner::HOST;
    ownership_.regions_mod = DomainOwner::HOST;
    ownership_.deltas = DomainOwner::HOST;
    ownership_.proposals = DomainOwner::HOST;
    ownership_.hot_pages_ver++;
    ownership_.frontier_ver++;
    ownership_.id_maps_ver++;
    ownership_.regions_mod_ver++;
    mirror_ownership_to_state();
    last_status_ = CudaBackendStatus::OK;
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
        total_d2h_bytes_ += sizeof(uint32_t);
        std::swap(dev_.frontier_in, dev_.frontier_out);
        dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
        frontier_out_pending_ = false;
    }

    // Upload any host-dirtied pages before next GPU dispatch
    {
        auto any_dirty = [](const std::vector<uint8_t>& v) {
            for (uint8_t b : v) { if (b != 0u) return true; }
            return false;
        };
        if (dirty_.id_maps_h2d || dirty_.regions_h2d || dirty_.segments_h2d ||
            dirty_.slow_manifold_h2d || dirty_.pending_preds_h2d || dirty_.seg_messages_h2d ||
            dirty_.readouts_h2d ||
            any_dirty(dirty_.node_h2d) || any_dirty(dirty_.act_h2d) ||
            any_dirty(dirty_.traj_h2d) || any_dirty(dirty_.edge_h2d) ||
            any_dirty(dirty_.dim_h2d) || any_dirty(dirty_.cold_h2d)) {
            HostArenaMirror mirror = HostArenaMirror::from_state(*state_);
            CudaBackendStatus st_up = upload_dirty_pages(mirror);
            if (st_up != CudaBackendStatus::OK) {
                throw std::runtime_error(std::string("CudaContinuumBackend::upload_dirty_pages failed: ") + cuda_status_str(st_up));
            }
        }
    }

    // Append newly queued host frontier items WITHOUT dropping un-appended items beyond room!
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
            total_h2d_bytes_ += static_cast<uint64_t>(n_add) * sizeof(WorkItem);
            if (pinned_.stats != nullptr) {
                pinned_.stats->host_to_device_bytes += static_cast<uint64_t>(n_add) * sizeof(WorkItem);
            }
            state_->frontier.erase(
                state_->frontier.begin(),
                state_->frontier.begin() + static_cast<std::ptrdiff_t>(n_add));
        }
    }

    // Enforce max_batches INSIDE k_cuda_work_compact_and_schedule so omitted ready items
    // past max_batches are cleanly re-enqueued into frontier_out (NEVER silently dropped!)
    uint32_t batch_cnt = 0u;
    CudaBackendStatus st = compact_and_schedule_device(
        dev_.current_frontier_in_count, state_->native_time, max_batches, batch_cnt);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::compact_and_schedule_device failed: ") + cuda_status_str(st));
    }
    frontier_out_pending_ = true;
    ownership_.frontier = DomainOwner::DEVICE;
    mirror_ownership_to_state();

    std::vector<WorkBatchHeader> out;
    if (batch_cnt > 0u && pinned_.batch_headers != nullptr) {
        out.assign(pinned_.batch_headers, pinned_.batch_headers + batch_cnt);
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
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::commit_deltas: not initialized");
    }
    // Commit NodeDeltaRecords / atomic accumulators directly in VRAM (ZERO host readback/sort/reupload!)
    cuda_launch_commit_deltas(dev_, compute_stream_);
    CudaBackendStatus st = check_cuda(cudaGetLastError());
    if (st != CudaBackendStatus::OK) {
        last_status_ = st;
        throw std::runtime_error(std::string("CudaContinuumBackend::commit_deltas kernel failed: ") + cuda_status_str(st));
    }
    ownership_.hot_pages = DomainOwner::DEVICE;
    ownership_.deltas = DomainOwner::DEVICE;
    ownership_.hot_pages_ver++;
    mirror_ownership_to_state();
    last_status_ = CudaBackendStatus::OK;
}

void CudaContinuumBackend::commit_deltas_resident() {
    commit_deltas();
}

std::vector<MorphoProposal> CudaContinuumBackend::drain_proposals() {
    std::vector<MorphoProposal> out;
    CudaBackendStatus st = readback_proposals(out);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::drain_proposals failed: ") + cuda_status_str(st));
    }
    return out;
}

uint32_t CudaContinuumBackend::commit_morpho_local_resident() {
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::commit_morpho_local_resident: not initialized");
    }
    cuda_launch_commit_morpho_local(dev_, compute_stream_);
    CudaBackendStatus st = check_cuda(cudaGetLastError());
    if (st == CudaBackendStatus::OK) {
        st = check_cuda(cudaMemcpyAsync(&pinned_.counters[13], dev_.d_host_overflow_count,
                                        sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
    if (st != CudaBackendStatus::OK) {
        last_status_ = st;
        throw std::runtime_error(std::string("CudaContinuumBackend::commit_morpho_local_resident failed: ") + cuda_status_str(st));
    }
    total_d2h_bytes_ += sizeof(uint32_t);
    if (pinned_.stats != nullptr) {
        pinned_.stats->device_to_host_bytes += sizeof(uint32_t);
    }
    ownership_.hot_pages = DomainOwner::DEVICE;
    ownership_.id_maps = DomainOwner::DEVICE;
    ownership_.proposals = DomainOwner::DEVICE;
    mirror_ownership_to_state();
    last_status_ = CudaBackendStatus::OK;
    return std::min(pinned_.counters[13], dev_.proposal_cap);
}

bool CudaContinuumBackend::query_compact_summary(CompactSummaryV2& out_summary) const {
    if (!initialized_ || dev_.d_compact_summary == nullptr || pinned_.compact_summary == nullptr) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return false;
    }
    cuda_launch_build_compact_summary(dev_, compute_stream_);
    CudaBackendStatus st = check_cuda(cudaGetLastError());
    if (st == CudaBackendStatus::OK) {
        st = check_cuda(cudaMemcpyAsync(pinned_.compact_summary, dev_.d_compact_summary,
                                        sizeof(CompactSummaryV2), cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
    if (st != CudaBackendStatus::OK) {
        last_status_ = st;
        return false;
    }
    out_summary = *pinned_.compact_summary;
    total_d2h_bytes_ += sizeof(CompactSummaryV2);
    if (pinned_.stats != nullptr) {
        pinned_.stats->device_to_host_bytes += sizeof(CompactSummaryV2);
    }
    last_status_ = CudaBackendStatus::OK;
    return true;
}

void CudaContinuumBackend::apply_control_delta(const ControlDeltaPacket& delta) {
    if (!initialized_ || dev_.d_control_delta == nullptr || pinned_.control_delta == nullptr) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::apply_control_delta: not initialized");
    }
    if (delta.native_time_override >= 0.0 && delta.native_time_override > dev_.current_native_time) {
        dev_.current_native_time = delta.native_time_override;
    }
    const uint32_t mask = delta.apply_mask;
    if (mask & CTRL_GLOBAL_FREEZE)  dev_.cfg.global_freeze_mask = delta.global_freeze_mask;
    if (mask & CTRL_GLOBAL_MOD)     dev_.cfg.global_mod_override = delta.global_mod_override;
    if (mask & CTRL_HISTORY_SCALE)  dev_.cfg.history_influence_scale = delta.history_influence_scale;
    if (mask & CTRL_TEMPORAL_SCALE) dev_.cfg.temporal_decay_scale = delta.temporal_decay_scale;
    if (mask & CTRL_BRANCH_SCALE)   dev_.cfg.branch_budget_scale = delta.branch_budget_scale;
    if (mask & CTRL_QUIET_LR)       dev_.cfg.quiet_consol_lr = delta.quiet_consol_lr;
    if (mask & CTRL_MAG_STATS) {
        dev_.cfg.mag_mean = delta.mag_mean;
        dev_.cfg.mag_std = delta.mag_std;
    }
    if (mask & CTRL_DET_REDUCTION) {
        dev_.cfg.deterministic_reduction = delta.deterministic_reduction;
        equiv_.deterministic_reduction = delta.deterministic_reduction;
    }
    if ((mask & CTRL_REGION_PATCHES) != 0u) {
        const uint32_t pcnt = std::min(delta.region_patch_count, 4u);
        bool touched_law = false;
        for (uint32_t i = 0u; i < pcnt; ++i) {
            if ((delta.region_patches[i].field_mask & (RPATCH_ENABLED_LAW_MASK | RPATCH_LAW_MIX)) != 0u) {
                touched_law = true;
                break;
            }
        }
        if (touched_law) {
            dev_.current_law_version++;
            if (state_ != nullptr) {
                state_->law_version = std::max(state_->law_version + 1u, dev_.current_law_version);
            }
        }
    }
    if ((mask & ~CTRL_REGION_PATCHES) != 0u) {
        invalidate_graphs();
    }

    *pinned_.control_delta = delta;
    CudaBackendStatus st = check_cuda(cudaMemcpyAsync(
        dev_.d_control_delta, pinned_.control_delta,
        sizeof(ControlDeltaPacket), cudaMemcpyHostToDevice, compute_stream_));
    if (st == CudaBackendStatus::OK) {
        cuda_launch_apply_control_delta(dev_, compute_stream_);
        st = check_cuda(cudaGetLastError());
    }
    if (st != CudaBackendStatus::OK) {
        last_status_ = st;
        throw std::runtime_error(std::string("CudaContinuumBackend::apply_control_delta failed: ") + cuda_status_str(st));
    }
    total_h2d_bytes_ += sizeof(ControlDeltaPacket);
    if (pinned_.stats != nullptr) {
        pinned_.stats->host_to_device_bytes += sizeof(ControlDeltaPacket);
    }
    ownership_.regions_mod = DomainOwner::DEVICE;
    ownership_.regions_mod_ver++;
    mirror_ownership_to_state();
    last_status_ = CudaBackendStatus::OK;
}

uint32_t CudaContinuumBackend::execute_resident_quantum(
    uint32_t max_waves, bool auto_quiet, CompactSummaryV2* out_summary)
{
    if (max_waves == 0u) return 0u;
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::execute_resident_quantum: not initialized");
    }

    // Settle any legacy pending frontier_out once before entering device-driven quantum
    if (frontier_out_pending_) {
        CudaBackendStatus st_swap = check_cuda(cudaMemcpyAsync(
            &pinned_.counters[1], dev_.d_next_frontier_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
        if (st_swap == CudaBackendStatus::OK) st_swap = check_cuda(cudaStreamSynchronize(compute_stream_));
        if (st_swap != CudaBackendStatus::OK) {
            last_status_ = st_swap;
            throw std::runtime_error(std::string("CudaContinuumBackend::execute_resident_quantum frontier settle failed: ") + cuda_status_str(st_swap));
        }
        total_d2h_bytes_ += sizeof(uint32_t);
        std::swap(dev_.frontier_in, dev_.frontier_out);
        dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
        frontier_out_pending_ = false;
    }

    // Append any host-queued frontier items defensively before starting resident quantum
    if (state_ != nullptr && !state_->frontier.empty()) {
        const uint32_t room = (dev_.frontier_cap > dev_.current_frontier_in_count)
                                  ? (dev_.frontier_cap - dev_.current_frontier_in_count)
                                  : 0u;
        const uint32_t n_add = std::min<uint32_t>(static_cast<uint32_t>(state_->frontier.size()), room);
        if (n_add > 0u && pinned_.sensory_ingress != nullptr) {
            std::memcpy(pinned_.sensory_ingress, state_->frontier.data(), n_add * sizeof(WorkItem));
            CudaBackendStatus st_add = check_cuda(cudaMemcpyAsync(
                dev_.frontier_in + dev_.current_frontier_in_count,
                pinned_.sensory_ingress, n_add * sizeof(WorkItem),
                cudaMemcpyHostToDevice, compute_stream_));
            if (st_add != CudaBackendStatus::OK) {
                last_status_ = st_add;
                throw std::runtime_error(std::string("CudaContinuumBackend::execute_resident_quantum ingress append failed: ") + cuda_status_str(st_add));
            }
            dev_.current_frontier_in_count += n_add;
            total_h2d_bytes_ += static_cast<uint64_t>(n_add) * sizeof(WorkItem);
            if (pinned_.stats != nullptr) {
                pinned_.stats->host_to_device_bytes += static_cast<uint64_t>(n_add) * sizeof(WorkItem);
            }
            state_->frontier.erase(
                state_->frontier.begin(),
                state_->frontier.begin() + static_cast<std::ptrdiff_t>(n_add));
        }
    }

    const double native_t = (state_ != nullptr)
                                ? std::max(state_->native_time, dev_.current_native_time)
                                : dev_.current_native_time;
    const uint64_t ops_before_host = (state_ != nullptr) ? state_->stats.total_ops_executed : 0ULL;

    // Guard against 32-bit wave stamp wraparound
    if (compact_wave_stamp_ + max_waves + 1u <= compact_wave_stamp_) {
        CudaBackendStatus st_rst = check_cuda(cudaMemsetAsync(
            dev_.d_traj_seen_stamps, 0, traj_seen_cap_ * sizeof(uint32_t), compute_stream_));
        if (st_rst != CudaBackendStatus::OK) {
            last_status_ = st_rst;
            throw std::runtime_error(std::string("CudaContinuumBackend::execute_resident_quantum stamp reset failed: ") + cuda_status_str(st_rst));
        }
        compact_wave_stamp_ = 1u;
    } else {
        compact_wave_stamp_++;
        if (compact_wave_stamp_ == 0u) compact_wave_stamp_ = 1u;
    }

    const bool is_det = (dev_.cfg.deterministic_reduction != 0u);
    const uint32_t init_parity = (dev_.frontier_in != base_frontier_in_) ? 1u : 0u;
    pinned_.quantum_params->init_native_time = native_t;
    pinned_.quantum_params->init_frontier_in_count = dev_.current_frontier_in_count;
    pinned_.quantum_params->init_wave_stamp = compact_wave_stamp_;
    pinned_.quantum_params->init_frontier_parity = init_parity;
    pinned_.quantum_params->allow_time_advance = 1u;

    const bool want_summary = (out_summary != nullptr);
    // 1. Single-launch cached CUDA Graph (H2D params + W resident waves + morpho + auto_quiet + D2H summary/lite)!
    CudaBackendStatus st = CudaBackendStatus::OK;
    cudaGraphExec_t exec = get_or_capture_resident_graph(
        max_waves, auto_quiet, is_det, /*is_chain=*/false, want_summary, st);
    if (st == CudaBackendStatus::OK && exec != nullptr) {
        st = check_cuda(cudaGraphLaunch(exec, compute_stream_));
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
    if (st != CudaBackendStatus::OK) {
        last_status_ = st;
        throw std::runtime_error(std::string("CudaContinuumBackend::execute_resident_quantum failed: ") + cuda_status_str(st));
    }

    compact_wave_stamp_ += max_waves;
    if (compact_wave_stamp_ == 0u) compact_wave_stamp_ = 1u;

    // Reconcile deterministic ping-pong parity after max_waves flips
    if ((max_waves & 1u) != 0u) {
        std::swap(dev_.frontier_in, dev_.frontier_out);
    }
    frontier_out_pending_ = false;
    total_h2d_bytes_ += sizeof(CudaQuantumParams);
    if (pinned_.stats != nullptr) {
        pinned_.stats->host_to_device_bytes += sizeof(CudaQuantumParams);
    }

    uint64_t total_ops_after = ops_before_host;
    if (want_summary) {
        const CompactSummaryV2& summary = *pinned_.compact_summary;
        dev_.current_frontier_in_count = std::min(summary.frontier_size, dev_.frontier_cap);
        dev_.current_native_time = std::max(dev_.current_native_time, summary.native_time);
        total_ops_after = summary.total_ops_executed;
        total_d2h_bytes_ += sizeof(CompactSummaryV2);
        if (pinned_.stats != nullptr) {
            pinned_.stats->device_to_host_bytes += sizeof(CompactSummaryV2);
        }
        if (state_ != nullptr) {
            state_->native_time = std::max(state_->native_time, summary.native_time);
            state_->stats.total_ops_executed = summary.total_ops_executed;
            state_->frontier.clear();
        }
        *out_summary = summary;
    } else {
        const CudaChainReadback& rb = *pinned_.chain_readback;
        dev_.current_frontier_in_count = std::min(rb.frontier_size, dev_.frontier_cap);
        dev_.current_native_time = std::max(dev_.current_native_time, rb.native_time);
        total_ops_after = rb.ops_after;
        total_d2h_bytes_ += sizeof(CudaChainReadback);
        if (pinned_.stats != nullptr) {
            pinned_.stats->device_to_host_bytes += sizeof(CudaChainReadback);
        }
        if (state_ != nullptr) {
            state_->native_time = std::max(state_->native_time, rb.native_time);
            state_->stats.total_ops_executed = rb.ops_after;
            state_->frontier.clear();
        }
    }

    ownership_.hot_pages = DomainOwner::DEVICE;
    ownership_.frontier = DomainOwner::DEVICE;
    ownership_.id_maps = DomainOwner::DEVICE;
    ownership_.regions_mod = DomainOwner::DEVICE;
    ownership_.deltas = DomainOwner::DEVICE;
    ownership_.proposals = DomainOwner::DEVICE;
    ownership_.hot_pages_ver += max_waves;
    ownership_.frontier_ver += max_waves;
    ownership_.id_maps_ver += max_waves;
    ownership_.regions_mod_ver += max_waves;
    mirror_ownership_to_state();
    last_status_ = CudaBackendStatus::OK;

    const uint64_t ops_delta = (total_ops_after > ops_before_host)
                                   ? (total_ops_after - ops_before_host)
                                   : 0ULL;
    return (ops_delta > static_cast<uint64_t>(UINT32_MAX)) ? UINT32_MAX : static_cast<uint32_t>(ops_delta);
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
            cuda_launch_frontier_propagate_and_fork(dev_, batch, compute_stream_);
            break;
        case OP_WEAK_FORK_EVAL:
            cuda_launch_weak_fork_eval(dev_, batch, compute_stream_);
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
        case OP_QUIET_CONSOLIDATE:
            cuda_launch_quiet_consolidate(dev_, batch, compute_stream_);
            break;
        default:
            last_status_ = CudaBackendStatus::PLACEMENT_VIOLATION;
            return last_status_;
    }

    last_status_ = check_cuda(cudaGetLastError());
    return last_status_;
}

CudaBackendStatus CudaContinuumBackend::execute_resident_chain(
    uint32_t max_waves,
    uint32_t max_batches_per_wave,
    uint32_t* out_waves_executed,
    uint32_t* out_batches_executed)
{
    if (out_waves_executed) *out_waves_executed = 0u;
    if (out_batches_executed) *out_batches_executed = 0u;
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return last_status_;
    }

    // Promote any pending frontier_out from prior step into frontier_in before starting resident waves
    if (frontier_out_pending_) {
        CudaBackendStatus st_swap = check_cuda(cudaMemcpyAsync(
            &pinned_.counters[1], dev_.d_next_frontier_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
        if (st_swap == CudaBackendStatus::OK) st_swap = check_cuda(cudaStreamSynchronize(compute_stream_));
        if (st_swap != CudaBackendStatus::OK) { last_status_ = st_swap; return st_swap; }
        total_d2h_bytes_ += sizeof(uint32_t);
        std::swap(dev_.frontier_in, dev_.frontier_out);
        dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
        frontier_out_pending_ = false;
    }

    const double native_t = (state_ != nullptr) ? state_->native_time : dev_.current_native_time;
    uint32_t waves_done = 0u;
    uint32_t batches_done = 0u;

    for (uint32_t wave = 0u; wave < max_waves; ++wave) {
        if (dev_.current_frontier_in_count == 0u) break;

        uint32_t batch_cnt = 0u;
        CudaBackendStatus st = compact_and_schedule_device(
            dev_.current_frontier_in_count, native_t, max_batches_per_wave, batch_cnt);
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

        if (batch_cnt == 0u) {
            // Preserve future-scheduled items in frontier_in so query_next_ready_time / next wave finds them
            st = check_cuda(cudaMemcpyAsync(&pinned_.counters[1], dev_.d_next_frontier_count,
                                            sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
            if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
            if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
            total_d2h_bytes_ += sizeof(uint32_t);
            std::swap(dev_.frontier_in, dev_.frontier_out);
            dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
            frontier_out_pending_ = false;
            break;
        }

        for (uint32_t bi = 0u; bi < batch_cnt; ++bi) {
            const WorkBatchHeader& hdr = pinned_.batch_headers[bi];
            if (placement_.op_placements[hdr.op_type].placement == OpPlacement::HOST_ONLY_EXPLICIT) {
                last_status_ = CudaBackendStatus::PLACEMENT_VIOLATION;
                return last_status_;
            }
            CudaBackendStatus dst = dispatch_batch_status(hdr, native_t);
            if (dst != CudaBackendStatus::OK) return dst;
            batches_done++;
        }

        // Device-resident delta commit directly in VRAM (ZERO per-wave CPU readback/sort/reupload!)
        cuda_launch_commit_deltas(dev_, compute_stream_);
        st = check_cuda(cudaGetLastError());
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }

        // Swap frontier_in <-> frontier_out purely in VRAM on compute_stream_
        st = check_cuda(cudaMemcpyAsync(&pinned_.counters[1], dev_.d_next_frontier_count,
                                        sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        st = check_cuda(cudaStreamSynchronize(compute_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        total_d2h_bytes_ += sizeof(uint32_t);

        std::swap(dev_.frontier_in, dev_.frontier_out);
        dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
        frontier_out_pending_ = false;
        waves_done++;
    }

    ownership_.hot_pages = DomainOwner::DEVICE;
    ownership_.frontier = DomainOwner::DEVICE;
    ownership_.id_maps = DomainOwner::DEVICE;
    ownership_.regions_mod = DomainOwner::DEVICE;
    ownership_.deltas = DomainOwner::DEVICE;
    ownership_.hot_pages_ver += waves_done;
    ownership_.frontier_ver += waves_done;
    ownership_.id_maps_ver += waves_done;
    ownership_.regions_mod_ver += waves_done;
    mirror_ownership_to_state();
    if (state_ != nullptr) {
        state_->frontier.clear();
    }

    if (out_waves_executed) *out_waves_executed = waves_done;
    if (out_batches_executed) *out_batches_executed = batches_done;
    last_status_ = CudaBackendStatus::OK;
    return last_status_;
}

uint32_t CudaContinuumBackend::execute_resident_chain(
    uint32_t max_waves,
    uint32_t max_batches_per_wave)
{
    if (max_waves == 0u) return 0u;
    if (!initialized_) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        throw std::runtime_error("CudaContinuumBackend::execute_resident_chain: not initialized");
    }

    // Fast path: single-launch cached CUDA Graph for interactive sensory chains (e.g. predict/ground 4 waves)
    if (max_batches_per_wave == 0u || max_batches_per_wave >= OP_COUNT) {
        if (frontier_out_pending_) {
            CudaBackendStatus st_swap = check_cuda(cudaMemcpyAsync(
                &pinned_.counters[1], dev_.d_next_frontier_count,
                sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_stream_));
            if (st_swap == CudaBackendStatus::OK) st_swap = check_cuda(cudaStreamSynchronize(compute_stream_));
            if (st_swap != CudaBackendStatus::OK) {
                last_status_ = st_swap;
                throw std::runtime_error(std::string("CudaContinuumBackend::execute_resident_chain frontier settle failed: ") + cuda_status_str(st_swap));
            }
            total_d2h_bytes_ += sizeof(uint32_t);
            std::swap(dev_.frontier_in, dev_.frontier_out);
            dev_.current_frontier_in_count = std::min(pinned_.counters[1], dev_.frontier_cap);
            frontier_out_pending_ = false;
        }
        if (dev_.current_frontier_in_count == 0u) return 0u;

        if (compact_wave_stamp_ + max_waves + 1u <= compact_wave_stamp_) {
            CudaBackendStatus st_rst = check_cuda(cudaMemsetAsync(
                dev_.d_traj_seen_stamps, 0, traj_seen_cap_ * sizeof(uint32_t), compute_stream_));
            if (st_rst != CudaBackendStatus::OK) {
                last_status_ = st_rst;
                throw std::runtime_error(std::string("CudaContinuumBackend::execute_resident_chain stamp reset failed: ") + cuda_status_str(st_rst));
            }
            compact_wave_stamp_ = 1u;
        } else {
            compact_wave_stamp_++;
            if (compact_wave_stamp_ == 0u) compact_wave_stamp_ = 1u;
        }

        const double native_t = (state_ != nullptr) ? state_->native_time : dev_.current_native_time;
        const bool is_det = (dev_.cfg.deterministic_reduction != 0u);
        const uint32_t init_parity = (dev_.frontier_in != base_frontier_in_) ? 1u : 0u;
        pinned_.quantum_params->init_native_time = native_t;
        pinned_.quantum_params->init_frontier_in_count = dev_.current_frontier_in_count;
        pinned_.quantum_params->init_wave_stamp = compact_wave_stamp_;
        pinned_.quantum_params->init_frontier_parity = init_parity;
        pinned_.quantum_params->allow_time_advance = 0u;

        CudaBackendStatus st = CudaBackendStatus::OK;
        cudaGraphExec_t exec = get_or_capture_resident_graph(
            max_waves, /*auto_quiet=*/false, is_det, /*is_chain=*/true, /*want_summary=*/false, st);
        if (st == CudaBackendStatus::OK && exec != nullptr) {
            st = check_cuda(cudaGraphLaunch(exec, compute_stream_));
        }
        if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(compute_stream_));
        if (st != CudaBackendStatus::OK) {
            last_status_ = st;
            throw std::runtime_error(std::string("CudaContinuumBackend::execute_resident_chain graph failed: ") + cuda_status_str(st));
        }

        compact_wave_stamp_ += max_waves;
        if (compact_wave_stamp_ == 0u) compact_wave_stamp_ = 1u;
        if ((max_waves & 1u) != 0u) {
            std::swap(dev_.frontier_in, dev_.frontier_out);
        }

        const CudaChainReadback& rb = *pinned_.chain_readback;
        dev_.current_frontier_in_count = std::min(rb.frontier_size, dev_.frontier_cap);
        frontier_out_pending_ = false;

        total_h2d_bytes_ += sizeof(CudaQuantumParams);
        total_d2h_bytes_ += sizeof(CudaChainReadback);
        if (pinned_.stats != nullptr) {
            pinned_.stats->host_to_device_bytes += sizeof(CudaQuantumParams);
            pinned_.stats->device_to_host_bytes += sizeof(CudaChainReadback);
        }

        if (state_ != nullptr) {
            state_->stats.total_ops_executed = rb.ops_after;
            state_->frontier.clear();
            if (rb.last_readout.act_logical_id != 0ULL) {
                state_->last_readout = rb.last_readout;
            }
        }

        ownership_.hot_pages = DomainOwner::DEVICE;
        ownership_.frontier = DomainOwner::DEVICE;
        ownership_.id_maps = DomainOwner::DEVICE;
        ownership_.regions_mod = DomainOwner::DEVICE;
        ownership_.deltas = DomainOwner::DEVICE;
        ownership_.hot_pages_ver += max_waves;
        ownership_.frontier_ver += max_waves;
        ownership_.id_maps_ver += max_waves;
        ownership_.regions_mod_ver += max_waves;
        mirror_ownership_to_state();
        last_status_ = CudaBackendStatus::OK;

        const uint64_t ops_delta = (rb.ops_after > rb.ops_before) ? (rb.ops_after - rb.ops_before) : 0ULL;
        return (ops_delta > static_cast<uint64_t>(UINT32_MAX)) ? UINT32_MAX : static_cast<uint32_t>(ops_delta);
    }

    auto read_total_ops = [&](uint64_t& out_ops) {
        out_ops = 0ULL;
        if (dev_.d_stats == nullptr || pinned_.counters == nullptr) return;
        CudaBackendStatus st_op = check_cuda(cudaEventRecord(ev_compute_done_, compute_stream_));
        if (st_op == CudaBackendStatus::OK) st_op = check_cuda(cudaStreamWaitEvent(d2h_stream_, ev_compute_done_, 0u));
        if (st_op == CudaBackendStatus::OK) {
            st_op = check_cuda(cudaMemcpyAsync(
                pinned_.counters, &dev_.d_stats->total_ops_executed,
                sizeof(uint64_t), cudaMemcpyDeviceToHost, d2h_stream_));
        }
        if (st_op == CudaBackendStatus::OK) st_op = check_cuda(cudaStreamSynchronize(d2h_stream_));
        if (st_op != CudaBackendStatus::OK) {
            last_status_ = st_op;
            throw std::runtime_error(std::string("CudaContinuumBackend::execute_resident_chain ops readback failed: ") + cuda_status_str(st_op));
        }
        std::memcpy(&out_ops, pinned_.counters, sizeof(uint64_t));
        total_d2h_bytes_ += sizeof(uint64_t);
        if (pinned_.stats != nullptr) {
            pinned_.stats->device_to_host_bytes += sizeof(uint64_t);
        }
    };

    uint64_t ops_before = 0ULL;
    read_total_ops(ops_before);

    uint32_t waves_done = 0u;
    uint32_t batches_done = 0u;
    CudaBackendStatus st = execute_resident_chain(max_waves, max_batches_per_wave, &waves_done, &batches_done);
    if (st != CudaBackendStatus::OK) {
        throw std::runtime_error(std::string("CudaContinuumBackend::execute_resident_chain failed: ") + cuda_status_str(st));
    }
    if (waves_done == 0u && batches_done == 0u) {
        return 0u;
    }

    uint64_t ops_after = ops_before;
    read_total_ops(ops_after);
    if (state_ != nullptr) {
        state_->stats.total_ops_executed = ops_after;
    }

    if (state_ != nullptr && dev_.d_last_readout != nullptr && pinned_.last_readout != nullptr) {
        CudaBackendStatus st_ro = check_cuda(cudaMemcpyAsync(
            pinned_.last_readout, dev_.d_last_readout,
            sizeof(BimodalReadout), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st_ro == CudaBackendStatus::OK) st_ro = check_cuda(cudaStreamSynchronize(d2h_stream_));
        if (st_ro == CudaBackendStatus::OK) {
            total_d2h_bytes_ += sizeof(BimodalReadout);
            if (pinned_.stats != nullptr) {
                pinned_.stats->device_to_host_bytes += sizeof(BimodalReadout);
            }
            if (pinned_.last_readout->act_logical_id != 0ULL) {
                state_->last_readout = *pinned_.last_readout;
            }
        }
    }

    const uint64_t ops_delta = (ops_after > ops_before) ? (ops_after - ops_before) : 0ULL;
    const uint64_t ret = (ops_delta > 0ULL)
                             ? ops_delta
                             : static_cast<uint64_t>(batches_done > 0u ? batches_done : waves_done);
    return (ret > static_cast<uint64_t>(UINT32_MAX)) ? UINT32_MAX : static_cast<uint32_t>(ret);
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
        dev_.current_native_time = in_out_native_time;
        if (state_ != nullptr) state_->native_time = in_out_native_time;
        uint32_t waves_done = 0u;
        CudaBackendStatus st = execute_resident_chain(1u, 0u, &waves_done, nullptr);
        if (st != CudaBackendStatus::OK) return st;
        if (waves_done == 0u) break;
        in_out_native_time += step_dt;
        dev_.current_native_time = in_out_native_time;
    }

    last_status_ = CudaBackendStatus::OK;
    return last_status_;
}

bool CudaContinuumBackend::query_next_ready_time(double& out_next_time) const {
    out_next_time = 0.0;
    if (!initialized_ || dev_.d_min_next_ready_time == nullptr || pinned_.min_next_ready_time == nullptr) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return false;
    }

    uint64_t bytes_recv = 0ULL;
    CudaBackendStatus st = check_cuda(cudaEventRecord(ev_compute_done_, compute_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(d2h_stream_, ev_compute_done_, 0u));
    if (st == CudaBackendStatus::OK) {
        st = check_cuda(cudaMemcpyAsync(
            pinned_.min_next_ready_time, dev_.d_min_next_ready_time,
            sizeof(double), cudaMemcpyDeviceToHost, d2h_stream_));
        bytes_recv += sizeof(double);
    }
    if (st == CudaBackendStatus::OK && dev_.d_seg_msg_count != nullptr && pinned_.counters != nullptr) {
        st = check_cuda(cudaMemcpyAsync(
            &pinned_.counters[6], dev_.d_seg_msg_count,
            sizeof(uint32_t), cudaMemcpyDeviceToHost, d2h_stream_));
        bytes_recv += sizeof(uint32_t);
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st != CudaBackendStatus::OK) {
        last_status_ = st;
        return false;
    }

    bool found = false;
    double best = 0.0;
    auto consider_time = [&](double t) {
        if (!std::isfinite(t) || t >= 1e200) return;
        if (!found || t < best) {
            best = t;
            found = true;
        }
    };

    // 1. Device compacted/deferred frontier scalar minimum
    consider_time(*pinned_.min_next_ready_time);

    // 2. Any uncompacted / staged items in device frontier_in
    if (!frontier_out_pending_ && dev_.current_frontier_in_count > 0u && dev_.frontier_in != nullptr) {
        const uint32_t fcnt = std::min(dev_.current_frontier_in_count, dev_.frontier_cap);
        std::vector<WorkItem> staged(fcnt);
        st = check_cuda(cudaMemcpyAsync(
            staged.data(), dev_.frontier_in,
            static_cast<size_t>(fcnt) * sizeof(WorkItem), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
        if (st != CudaBackendStatus::OK) {
            last_status_ = st;
            return false;
        }
        bytes_recv += static_cast<uint64_t>(fcnt) * sizeof(WorkItem);
        for (const WorkItem& it : staged) {
            if (it.op_type == OP_NONE || it.op_type >= OP_COUNT) continue;
            if (it.expire_time > 0.0 && it.expire_time < it.ready_time) continue;
            consider_time(it.ready_time);
        }
    }

    // 3. Device-resident SegmentMessageV2 delivery times
    if (dev_.seg_messages != nullptr && dev_.d_seg_msg_count != nullptr && pinned_.counters != nullptr) {
        const uint32_t mc = std::min(pinned_.counters[6], dev_.seg_message_cap);
        if (mc > 0u) {
            std::vector<SegmentMessageV2> dev_msgs(mc);
            st = check_cuda(cudaMemcpyAsync(
                dev_msgs.data(), dev_.seg_messages,
                static_cast<size_t>(mc) * sizeof(SegmentMessageV2), cudaMemcpyDeviceToHost, d2h_stream_));
            if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
            if (st != CudaBackendStatus::OK) {
                last_status_ = st;
                return false;
            }
            bytes_recv += static_cast<uint64_t>(mc) * sizeof(SegmentMessageV2);
            for (const SegmentMessageV2& msg : dev_msgs) {
                if (msg.valid != 0u) {
                    consider_time(msg.delivery_time);
                }
            }
        }
    }

    // 4. Host-staged frontier items and SegmentMessageV2s (ONLY when host owns those domains)
    if (state_ != nullptr) {
        if (ownership_.frontier == DomainOwner::HOST) {
            for (const WorkItem& it : state_->frontier) {
                if (it.op_type == OP_NONE || it.op_type >= OP_COUNT) continue;
                if (it.expire_time > 0.0 && it.expire_time < it.ready_time) continue;
                consider_time(it.ready_time);
            }
        }
        if (ownership_.hot_pages == DomainOwner::HOST) {
            for (const SegmentMessageV2& msg : state_->seg_messages) {
                if (msg.valid != 0u) {
                    consider_time(msg.delivery_time);
                }
            }
        }
    }

    total_d2h_bytes_ += bytes_recv;
    if (pinned_.stats != nullptr) {
        pinned_.stats->device_to_host_bytes += bytes_recv;
    }
    last_status_ = CudaBackendStatus::OK;
    if (!found) return false;
    out_next_time = best;
    return true;
}

bool CudaContinuumBackend::query_prediction_readout(
    uint64_t event_correlation_id,
    BimodalReadout& out_readout) const
{
    out_readout = BimodalReadout{};
    if (!initialized_ || dev_.d_readouts == nullptr || pinned_.readouts == nullptr) {
        last_status_ = CudaBackendStatus::NOT_INITIALIZED;
        return false;
    }
    if (event_correlation_id == 0ULL) {
        last_status_ = CudaBackendStatus::INVALID_ARGUMENT;
        return false;
    }

    CudaBackendStatus st = check_cuda(cudaEventRecord(ev_compute_done_, compute_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(d2h_stream_, ev_compute_done_, 0u));
    if (st == CudaBackendStatus::OK) {
        st = check_cuda(cudaMemcpyAsync(
            pinned_.readouts, dev_.d_readouts,
            READOUT_TABLE_CAP * sizeof(BimodalReadout), cudaMemcpyDeviceToHost, d2h_stream_));
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st != CudaBackendStatus::OK) {
        last_status_ = st;
        return false;
    }

    total_d2h_bytes_ += static_cast<uint64_t>(READOUT_TABLE_CAP) * sizeof(BimodalReadout);
    if (pinned_.stats != nullptr) {
        pinned_.stats->device_to_host_bytes += static_cast<uint64_t>(READOUT_TABLE_CAP) * sizeof(BimodalReadout);
    }
    last_status_ = CudaBackendStatus::OK;

    for (uint32_t rs = 0u; rs < READOUT_TABLE_CAP; ++rs) {
        const BimodalReadout& r = pinned_.readouts[rs];
        if (r.event_correlation_id == event_correlation_id && r.status == READOUT_READY) {
            out_readout = r;
            return true;
        }
    }
    return false;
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
    total_d2h_bytes_ += sizeof(uint32_t);

    const uint32_t cnt = std::min(pinned_.counters[0], dev_.proposal_cap);
    if (cnt > 0u) {
        st = check_cuda(cudaMemcpyAsync(pinned_.proposals, dev_.proposals,
                                        cnt * sizeof(MorphoProposal), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        out_proposals.assign(pinned_.proposals, pinned_.proposals + cnt);
        total_d2h_bytes_ += static_cast<uint64_t>(cnt) * sizeof(MorphoProposal);
        if (pinned_.stats != nullptr) {
            pinned_.stats->device_to_host_bytes += static_cast<uint64_t>(cnt) * sizeof(MorphoProposal);
        }
    }
    st = check_cuda(cudaMemsetAsync(dev_.d_proposal_count, 0, sizeof(uint32_t), compute_stream_));
    if (st == CudaBackendStatus::OK && dev_.d_host_overflow_count != nullptr) {
        st = check_cuda(cudaMemsetAsync(dev_.d_host_overflow_count, 0, sizeof(uint32_t), compute_stream_));
    }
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
    total_d2h_bytes_ += sizeof(uint32_t);

    const uint32_t cnt = std::min(pinned_.counters[2], dev_.delta_cap);
    if (cnt > 0u) {
        st = check_cuda(cudaMemcpyAsync(pinned_.deltas, dev_.delta_records,
                                        cnt * sizeof(NodeDeltaRecord), cudaMemcpyDeviceToHost, d2h_stream_));
        if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
        if (st != CudaBackendStatus::OK) { last_status_ = st; return st; }
        out_deltas.assign(pinned_.deltas, pinned_.deltas + cnt);
        total_d2h_bytes_ += static_cast<uint64_t>(cnt) * sizeof(NodeDeltaRecord);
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
    CudaBackendStatus st = check_cuda(cudaEventRecord(ev_compute_done_, compute_stream_));
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamWaitEvent(d2h_stream_, ev_compute_done_, 0u));
    if (st == CudaBackendStatus::OK) {
        st = check_cuda(cudaMemcpyAsync(
            pinned_.stats, dev_.d_stats, sizeof(AccountingStats), cudaMemcpyDeviceToHost, d2h_stream_));
    }
    if (st == CudaBackendStatus::OK) st = check_cuda(cudaStreamSynchronize(d2h_stream_));
    if (st == CudaBackendStatus::OK && pinned_.stats != nullptr) {
        total_d2h_bytes_ += sizeof(AccountingStats);
        out_stats = *pinned_.stats;
        // Overlay dedicated host-side cumulative PCIe byte counters (never clobbered by dev_.d_stats!)
        out_stats.host_to_device_bytes = total_h2d_bytes_;
        out_stats.device_to_host_bytes = total_d2h_bytes_;
    }
    last_status_ = st;
    return st;
}

void CudaContinuumBackend::update_config(const ContinuumConfigV2& cfg) {
    dev_.cfg = cfg;
    invalidate_graphs();
}

} // namespace so19::continuum::v2

#endif // SC_ENABLE_CUDA
