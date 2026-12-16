// ============================================================================
// ContinuumGPU v3 Semantic Foundation — GPU-First B+D CUDA Engine (sm_86),
// 11-Test GPU Acceptance Suite (G01-G11), and Short Resident Smoke (Step L2)
// ============================================================================
// Compile:
//   nvcc -std=c++17 -O3 -arch=sm_86 \
//     -Iexperiments/EXP-0012-regenerative-computational-media/src/gpu_first \
//     experiments/EXP-0012-regenerative-computational-media/src/gpu_first/continuum_v3s_cuda.cu \
//     -o continuum_v3s_cuda
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "continuum_v3_semantic_contract.hpp"

using namespace so19::v3s;

static_assert(sizeof(unsigned long long) == sizeof(uint64_t),
              "CUDA 64-bit atomics require sizeof(unsigned long long) == sizeof(uint64_t)");

static constexpr uint32_t V3S_BLOCK_DIM      = 128u;
static constexpr uint32_t V3S_TILE_Q_CAP     = 256u;
static constexpr uint32_t V3S_MAILBOX_CAP    = 256u;
static constexpr uint32_t V3S_MAX_PACKETS    = 256u;
static constexpr uint32_t V3S_MAX_SEEN_ACTS      = 24u;
static constexpr uint32_t V3S_MAX_SEEN_PARS      = 12u;
static constexpr uint32_t V3S_MIN_DIR_CAP        = 16384u; // minimum power-of-2 open-addressing dir
static constexpr uint32_t V3S_RETAINED_DIR_PROBE = 64u;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                  \
                         __FILE__, __LINE__, cudaGetErrorString(err__));       \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ============================================================================
// Device Key Allocator State & Device Context
// ============================================================================
struct alignas(16) DeviceKeyCounters {
    uint64_t lineage_id;
    uint32_t epoch;
    uint32_t _pad;
    unsigned long long next_node_seq;
    unsigned long long next_act_seq;
    unsigned long long next_traj_seq;
    unsigned long long next_pred_seq;
    unsigned long long next_evid_seq;
    unsigned long long next_summary_seq;
};

struct V3SDeviceCtx {
    NodeV3S*             nodes;            // [num_nodes]
    __half*              node_z_fine;      // [num_nodes * S3_FINE_DIM] Matryoshka-256
    __half*              frontier_z_fine;  // [num_frontiers * S3_FINE_DIM]
    uint32_t*            node_locks;       // [num_nodes] bounded try-lock for hist_refs
    uint32_t*            hot_locks;        // [hot_act_cap] exclusive per-slot try-locks
    uint32_t*            cold_locks;       // [cold_cap] exclusive per-slot try-locks
    uint32_t*            prot_locks;       // [S3_MAX_PROTECTED] exclusive per-slot try-locks
    FrontierV3S*         frontiers;        // [num_frontiers]
    ActRecordV3S*        hot_acts;         // [hot_act_cap]
    ColdSummaryV3S*      cold_summaries;   // [cold_cap]
    PendingPredV3S*      pending_preds;    // [S3_MAX_PENDING]
    PendingSourceAnchor* pending_anchors;  // [S3_MAX_PENDING] immutable source anchors
    ActRecordV3S*        protected_rare;   // [S3_MAX_PROTECTED]
    NodeRemapRecord*     remaps;           // [S3_MAX_REMAPS]
    RegionParamsS3*      regions;          // [S3_NUM_REGIONS]
    MicroProgramV3S*     progs;            // [S3_MAX_PROGS]
    HeadSnapshotV3S*     head_snaps;       // [num_frontiers] immutable previous-wave heads
    RetainedDirEntry*    retained_dir;     // [dir_cap] exact dynamically-sized retained directory

    uint32_t*            sem_node_buckets; // [S3_SEM_BUCKETS * S3_BUCKET_CAP]
    uint32_t*            cold_bucket_idx;  // [S3_SEM_BUCKETS * S3_BUCKET_CAP]

    uint32_t*            mailbox_data[2];  // [num_tiles * mailbox_cap]
    uint32_t*            mailbox_count[2]; // [num_tiles]

    uint32_t*            hot_cursor;       // [1]
    uint32_t*            cold_cursor;      // [1]
    uint32_t*            protected_cursor; // [1]
    uint32_t*            remap_count;      // [1]
    uint32_t*            pending_cursor;   // [1]
    uint32_t*            sprout_cursor;    // [1]
    unsigned long long*  world_cursor;     // [1]
    unsigned long long*  fine_refine_hits; // [1]
    unsigned long long*  deferred_ready;   // [1]
    unsigned long long*  diag_eligible_unique;    // [1]
    unsigned long long*  diag_processed_unique;   // [1]
    unsigned long long*  dir_overflow_count;      // [1]
    unsigned long long*  evac_deferred;           // [1]
    unsigned long long*  endogenous_imagined_acts;// [1]

    DeviceKeyCounters*   key_counters;     // [1]
    GeometrySpaceMeta*   geom_meta;        // [1]
    SemanticStatsV3S*    stats;            // [1]
    CausalAblationConfig ablation;

    uint32_t             num_nodes;
    uint32_t             num_tiles;
    uint32_t             num_frontiers;
    uint32_t             hot_act_cap;
    uint32_t             cold_cap;
    uint32_t             dir_cap;
    uint32_t             dir_mask;
    uint32_t             mailbox_cap;
    uint32_t             use_fine_256;
};

// ============================================================================
// Device Helpers: Math, Atomics, Logical Keys & LSH
// ============================================================================
__device__ __forceinline__ void d_stat_inc(uint64_t* ptr, uint64_t delta = 1ULL) {
    atomicAdd(reinterpret_cast<unsigned long long*>(ptr),
              static_cast<unsigned long long>(delta));
}

__device__ __forceinline__ uint32_t d_minu(uint32_t a, uint32_t b) { return a < b ? a : b; }
__device__ __forceinline__ uint32_t d_maxu(uint32_t a, uint32_t b) { return a > b ? a : b; }
__device__ __forceinline__ float d_clampf(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}
__device__ __forceinline__ int64_t d_abs64(int64_t v) { return v < 0 ? -v : v; }

__device__ __forceinline__ bool d_geom_key_eq(GeometryKey a, GeometryKey b) {
    return a.space_id == b.space_id && a.version == b.version;
}

__device__ __forceinline__ uint64_t d_alloc_logical_key(
    unsigned long long* seq_ptr, uint64_t lineage_id, uint32_t /*epoch*/)
{
    // Strictly monotonic 48-bit sequence under fixed 16-bit lineage_id (zero XOR wrap alias)
    unsigned long long cur = atomicAdd(seq_ptr, 0ULL);
    if (static_cast<uint64_t>(cur) >= 0x0000FFFFFFFFFFFEULL) {
        return KEY_NONE;
    }
    unsigned long long prev = atomicAdd(seq_ptr, 1ULL);
    uint64_t local = static_cast<uint64_t>(prev) + 1ULL;
    if (local > 0x0000FFFFFFFFFFFEULL) {
        return KEY_NONE;
    }
    uint64_t hi = (lineage_id & 0xFFFFULL);
    if (hi == 0ULL) hi = 1ULL;
    return (hi << 48) | local;
}

__device__ __host__ __forceinline__ uint32_t v3s_dir_hash_key(ActKey k, uint32_t dir_mask) {
    uint64_t x = k;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<uint32_t>(x) & dir_mask;
}

__device__ __forceinline__ bool d_try_lock_slot(uint32_t* locks, uint32_t slot) {
    if (!locks) return true;
    for (int attempt = 0; attempt < 64; ++attempt) {
        if (atomicCAS(&locks[slot], 0u, 1u) == 0u) {
            __threadfence();
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ void d_unlock_slot(uint32_t* locks, uint32_t slot) {
    if (!locks) return;
    __threadfence();
    atomicExch(&locks[slot], 0u);
}

__device__ __forceinline__ bool d_dir_upsert(
    const V3SDeviceCtx& ctx, ActKey key, uint32_t slot, uint32_t gen, uint32_t tier)
{
    if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE || !ctx.retained_dir || ctx.dir_cap == 0u) {
        return false;
    }
    uint32_t h = v3s_dir_hash_key(key, ctx.dir_mask);
    uint32_t probe_lim = d_minu(V3S_RETAINED_DIR_PROBE, ctx.dir_cap);
    uint32_t first_tomb = S3_INVALID_SLOT;
    for (uint32_t k = 0u; k < probe_lim; ++k) {
        uint32_t idx = (h + k) & ctx.dir_mask;
        unsigned long long* kptr = reinterpret_cast<unsigned long long*>(&ctx.retained_dir[idx].key);
        unsigned long long cur = atomicAdd(kptr, 0ULL);
        if (cur == static_cast<unsigned long long>(key)) {
            ctx.retained_dir[idx].slot = slot;
            ctx.retained_dir[idx].gen  = gen;
            ctx.retained_dir[idx].tier = tier;
            __threadfence();
            return true;
        }
        if (cur == static_cast<unsigned long long>(DIR_KEY_TOMBSTONE)) {
            if (first_tomb == S3_INVALID_SLOT) first_tomb = idx;
            continue;
        }
        if (cur == static_cast<unsigned long long>(KEY_NONE)) {
            if (first_tomb != S3_INVALID_SLOT) {
                unsigned long long* tptr = reinterpret_cast<unsigned long long*>(&ctx.retained_dir[first_tomb].key);
                unsigned long long prev_t = atomicCAS(
                    tptr,
                    static_cast<unsigned long long>(DIR_KEY_TOMBSTONE),
                    static_cast<unsigned long long>(key));
                if (prev_t == static_cast<unsigned long long>(DIR_KEY_TOMBSTONE) ||
                    prev_t == static_cast<unsigned long long>(key)) {
                    ctx.retained_dir[first_tomb].slot = slot;
                    ctx.retained_dir[first_tomb].gen  = gen;
                    ctx.retained_dir[first_tomb].tier = tier;
                    __threadfence();
                    return true;
                }
                first_tomb = S3_INVALID_SLOT;
            }
            unsigned long long prev = atomicCAS(
                kptr,
                static_cast<unsigned long long>(KEY_NONE),
                static_cast<unsigned long long>(key));
            if (prev == static_cast<unsigned long long>(KEY_NONE) ||
                prev == static_cast<unsigned long long>(key)) {
                ctx.retained_dir[idx].slot = slot;
                ctx.retained_dir[idx].gen  = gen;
                ctx.retained_dir[idx].tier = tier;
                __threadfence();
                return true;
            }
        }
    }
    if (first_tomb != S3_INVALID_SLOT) {
        unsigned long long* tptr = reinterpret_cast<unsigned long long*>(&ctx.retained_dir[first_tomb].key);
        unsigned long long prev_t = atomicCAS(
            tptr,
            static_cast<unsigned long long>(DIR_KEY_TOMBSTONE),
            static_cast<unsigned long long>(key));
        if (prev_t == static_cast<unsigned long long>(DIR_KEY_TOMBSTONE) ||
            prev_t == static_cast<unsigned long long>(key)) {
            ctx.retained_dir[first_tomb].slot = slot;
            ctx.retained_dir[first_tomb].gen  = gen;
            ctx.retained_dir[first_tomb].tier = tier;
            __threadfence();
            return true;
        }
    }
    // NEVER overwrite an occupied foreign home slot!
    if (ctx.dir_overflow_count) {
        atomicAdd(ctx.dir_overflow_count, 1ULL);
    }
    return false;
}

__device__ __forceinline__ void d_dir_retire(
    const V3SDeviceCtx& ctx, ActKey key, uint32_t slot, uint32_t gen, uint32_t tier)
{
    if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE || !ctx.retained_dir || ctx.dir_cap == 0u) return;
    uint32_t h = v3s_dir_hash_key(key, ctx.dir_mask);
    uint32_t probe_lim = d_minu(V3S_RETAINED_DIR_PROBE, ctx.dir_cap);
    for (uint32_t k = 0u; k < probe_lim; ++k) {
        uint32_t idx = (h + k) & ctx.dir_mask;
        unsigned long long* kptr = reinterpret_cast<unsigned long long*>(&ctx.retained_dir[idx].key);
        unsigned long long cur = atomicAdd(kptr, 0ULL);
        if (cur == static_cast<unsigned long long>(KEY_NONE)) return;
        if (cur == static_cast<unsigned long long>(key)) {
            if (ctx.retained_dir[idx].slot == slot &&
                ctx.retained_dir[idx].gen  == gen &&
                ctx.retained_dir[idx].tier == tier) {
                ctx.retained_dir[idx].tier = TIER_EMPTY;
                __threadfence();
                atomicCAS(kptr,
                          static_cast<unsigned long long>(key),
                          static_cast<unsigned long long>(DIR_KEY_TOMBSTONE));
                __threadfence();
                return;
            }
        }
    }
}

__device__ __forceinline__ bool d_dir_lookup(
    const V3SDeviceCtx& ctx, ActKey key, RetainedDirEntry* out)
{
    if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE || !ctx.retained_dir || ctx.dir_cap == 0u) return false;
    uint32_t h = v3s_dir_hash_key(key, ctx.dir_mask);
    uint32_t probe_lim = d_minu(V3S_RETAINED_DIR_PROBE, ctx.dir_cap);
    for (uint32_t k = 0u; k < probe_lim; ++k) {
        uint32_t idx = (h + k) & ctx.dir_mask;
        unsigned long long* kptr = reinterpret_cast<unsigned long long*>(&ctx.retained_dir[idx].key);
        unsigned long long cur = atomicAdd(kptr, 0ULL);
        if (cur == static_cast<unsigned long long>(KEY_NONE)) return false;
        if (cur == static_cast<unsigned long long>(DIR_KEY_TOMBSTONE)) continue;
        if (cur == static_cast<unsigned long long>(key)) {
            RetainedDirEntry e = ctx.retained_dir[idx];
            __threadfence();
            if (e.key == key && e.tier != TIER_EMPTY) {
                *out = e;
                return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ uint32_t d_hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float d_signed_rand(uint32_t seed) {
    uint32_t h = d_hash32(seed);
    return (static_cast<float>(h & 0xFFFFu) / 32767.5f) - 1.0f;
}

__device__ __forceinline__ void d_vec_zero(float* v) {
    #pragma unroll
    for (uint32_t i = 0; i < S3_DIM; ++i) v[i] = 0.0f;
}

__device__ __forceinline__ void d_vec_copy(float* dst, const float* src) {
    #pragma unroll
    for (uint32_t i = 0; i < S3_DIM; ++i) dst[i] = src[i];
}

__device__ __forceinline__ float d_vec_dot(const float* a, const float* b) {
    float s = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < S3_DIM; ++i) s += a[i] * b[i];
    return s;
}

__device__ __forceinline__ float d_vec_dist_sq(const float* a, const float* b) {
    float s = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < S3_DIM; ++i) {
        float df = a[i] - b[i];
        s += df * df;
    }
    return s;
}

__device__ __forceinline__ float d_vec_dist(const float* a, const float* b) {
    return sqrtf(fmaxf(0.0f, d_vec_dist_sq(a, b)));
}

__device__ __forceinline__ void d_vec_normalize(float* v) {
    float n2 = d_vec_dot(v, v);
    if (n2 > 1e-12f) {
        float inv = rsqrtf(n2);
        #pragma unroll
        for (uint32_t i = 0; i < S3_DIM; ++i) v[i] *= inv;
    } else {
        d_vec_zero(v);
        v[0] = 1.0f;
    }
}

__device__ __forceinline__ bool d_vec_is_finite(const float* v) {
    for (uint32_t i = 0; i < S3_DIM; ++i) {
        if (!isfinite(v[i])) return false;
    }
    return true;
}

__device__ __forceinline__ uint32_t d_compute_sem_bucket(
    const float z[S3_DIM], const float planes[6][S3_DIM])
{
    uint32_t b = 0u;
    #pragma unroll
    for (uint32_t k = 0; k < 6u; ++k) {
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t d = 0; d < S3_DIM; ++d) dot += z[d] * planes[k][d];
        if (dot >= 0.0f) b |= (1u << k);
    }
    return b;
}

__device__ __forceinline__ float d_fine_cos_256(const __half* a, const __half* b) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (uint32_t d = 0; d < S3_FINE_DIM; ++d) {
        float fa = __half2float(a[d]);
        float fb = __half2float(b[d]);
        dot += fa * fb;
        na  += fa * fa;
        nb  += fb * fb;
    }
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return dot * rsqrtf(na * nb);
}

__device__ __forceinline__ bool d_verify_microprogram_s3(const MicroProgramV3S& p) {
    if (p.instr_count == 0u || p.instr_count > S3_MAX_PROG_LEN) return false;
    if (p.prog_id >= S3_MAX_PROGS) return false;
    if (!(p.cadence_scale > 0.05f && p.cadence_scale <= 16.0f)) return false;
    if (!isfinite(p.hist_weight) || !isfinite(p.vel_weight) ||
        !isfinite(p.fork_thresh) || !isfinite(p.retro_thresh) ||
        !isfinite(p.lr_mult) || p.lr_mult < 0.0f || p.lr_mult > 10.0f) {
        return false;
    }
    uint32_t emit_c = 0u, fork_c = 0u, morpho_c = 0u;
    for (uint32_t i = 0; i < p.instr_count; ++i) {
        const MicroInstrS3& ins = p.code[i];
        if (ins.opcode > SMOP_HALT) return false;
        if (ins.dst >= 8u || ins.src_a >= 8u || ins.src_b >= 8u) return false;
        if (ins.opcode == SMOP_EMIT_ACT)     ++emit_c;
        if (ins.opcode == SMOP_FORK_WEAK)    ++fork_c;
        if (ins.opcode == SMOP_MORPHO_CHECK) ++morpho_c;
    }
    if (emit_c > 1u || fork_c > 1u || morpho_c > 1u) return false;
    return true;
}

__device__ __forceinline__ uint32_t d_fnv_mix32(uint32_t h, uint32_t v) {
    h ^= v;
    h *= 16777619u;
    return h;
}

__device__ __forceinline__ uint32_t d_hash_program_s3(const MicroProgramV3S& p) {
    uint32_t h = 2166136261u;
    uint32_t n = d_minu(p.instr_count, S3_MAX_PROG_LEN);
    h = d_fnv_mix32(h, p.prog_id);
    h = d_fnv_mix32(h, p.instr_count);
    h = d_fnv_mix32(h, p.law_version);
    h = d_fnv_mix32(h, p.write_cap_mask);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t lo = uint32_t(p.code[i].opcode) | (uint32_t(p.code[i].dst) << 8)
                    | (uint32_t(p.code[i].src_a) << 16) | (uint32_t(p.code[i].src_b) << 24);
        uint32_t hi = uint32_t(p.code[i].imm16) | (uint32_t(p.code[i].aux16) << 16);
        h = d_fnv_mix32(h, lo);
        h = d_fnv_mix32(h, hi);
    }
    return h;
}

// ============================================================================
// Device Multi-Tier Memory & Zero-Aliasing Resolution
// ============================================================================
__device__ bool d_is_act_referenced_by_pending(const V3SDeviceCtx& ctx, ActKey key) {
    if (key == KEY_NONE) return false;
    for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
        const PendingPredV3S& p = ctx.pending_preds[i];
        uint32_t lc = atomicAdd(const_cast<uint32_t*>(&p.lifecycle), 0u);
        if ((lc == PEND_COMMITTED || lc == PEND_CLAIMED) && p.source_act_key == key) {
            return true;
        }
    }
    return false;
}

__device__ bool d_peek_hot_or_protected_valid(const V3SDeviceCtx& ctx, const HotRef& ref) {
    if (ref.expected_key == KEY_NONE) return false;
    if (ref.slot < ctx.hot_act_cap && d_try_lock_slot(ctx.hot_locks, ref.slot)) {
        const ActRecordV3S& r = ctx.hot_acts[ref.slot];
        bool ok = (r.act_key == ref.expected_key && r.gen == ref.gen && r.pub_state == 1u);
        d_unlock_slot(ctx.hot_locks, ref.slot);
        if (ok) return true;
    }
    RetainedDirEntry de{};
    if (d_dir_lookup(ctx, ref.expected_key, &de)) {
        if (de.tier == TIER_HOT && de.slot < ctx.hot_act_cap) {
            if (d_try_lock_slot(ctx.hot_locks, de.slot)) {
                const ActRecordV3S& r = ctx.hot_acts[de.slot];
                bool ok = (r.pub_state == 1u && r.act_key == ref.expected_key);
                d_unlock_slot(ctx.hot_locks, de.slot);
                if (ok) return true;
            }
        } else if (de.tier == TIER_PROTECTED && de.slot < S3_MAX_PROTECTED) {
            if (d_try_lock_slot(ctx.prot_locks, de.slot)) {
                const ActRecordV3S& pr = ctx.protected_rare[de.slot];
                bool ok = (pr.pub_state == 1u && pr.act_key == ref.expected_key);
                d_unlock_slot(ctx.prot_locks, de.slot);
                if (ok) return true;
            }
        }
    }
    return false;
}

__device__ void d_fill_proxy_from_cold(const ColdSummaryV3S& cs, ActRecordV3S* out) {
    if (!out) return;
    ActRecordV3S proxy{};
    proxy.act_key       = cs.rep_act_key;
    proxy.parent_a      = cs.boundary_parent;
    proxy.orig_node_key = cs.orig_node_key;
    proxy.orig_geom_key = cs.geom_key;
    proxy.local_time    = cs.time_max;
    proxy.pub_state     = 1u;
    proxy.provenance    = cs.provenance;
    proxy.sem_bucket    = cs.sem_bucket;
    proxy.salience      = cs.salience;
    d_vec_copy(proxy.z_visit, cs.z_rep);
    d_vec_copy(proxy.vel_out, cs.vel_out_rep);
    d_vec_copy(proxy.ctx_carry, cs.ctx_rep);
    for (uint32_t m = 0; m < S3_D_MOD; ++m) proxy.m_snap[m] = cs.m_snap_rep[m];
    *out = proxy;
}

__device__ void d_fill_record_from_pending_anchor(const PendingSourceAnchor& pa, ActRecordV3S* out) {
    if (!out) return;
    ActRecordV3S rec{};
    rec.act_key       = pa.act_key;
    rec.orig_node_key = pa.orig_node_key;
    rec.orig_geom_key = pa.orig_geom_key;
    rec.local_time    = pa.local_time;
    rec.pub_state     = 1u;
    rec.provenance    = pa.provenance;
    d_vec_copy(rec.z_visit, pa.z_visit);
    d_vec_copy(rec.vel_out, pa.vel_out);
    for (uint32_t m = 0; m < S3_D_MOD; ++m) rec.m_snap[m] = pa.m_snap[m];
    *out = rec;
}

__device__ ResolveStatus d_resolve_hot_ref(
    const V3SDeviceCtx& ctx,
    const HotRef& ref,
    ActRecordV3S* out,
    bool count_stats)
{
    if (ref.expected_key == KEY_NONE) {
        if (count_stats) d_stat_inc(&ctx.stats->expired_ref_resolutions);
        return RESOLVE_EXPIRED;
    }
    // 1. Exclusive per-slot try-locked hot ring fast path (zero torn reads)
    if (ref.slot < ctx.hot_act_cap && d_try_lock_slot(ctx.hot_locks, ref.slot)) {
        ActRecordV3S snap = ctx.hot_acts[ref.slot];
        d_unlock_slot(ctx.hot_locks, ref.slot);
        if (snap.pub_state == 1u && snap.gen == ref.gen && snap.act_key == ref.expected_key) {
            if (out) *out = snap;
            if (count_stats) d_stat_inc(&ctx.stats->retained_exact_hits);
            return RESOLVE_EXACT;
        }
        if (snap.pub_state == 0u && snap.gen == ref.gen && snap.act_key == ref.expected_key) {
            if (count_stats) d_stat_inc(&ctx.stats->unpublished_guards);
            return RESOLVE_NOT_YET_PUBLISHED;
        }
    }
    // 2. O(1) exact retained directory lookup across Hot / Protected / Cold tiers
    RetainedDirEntry de{};
    if (d_dir_lookup(ctx, ref.expected_key, &de)) {
        if (de.tier == TIER_HOT && de.slot < ctx.hot_act_cap) {
            if (d_try_lock_slot(ctx.hot_locks, de.slot)) {
                ActRecordV3S snap = ctx.hot_acts[de.slot];
                d_unlock_slot(ctx.hot_locks, de.slot);
                if (snap.pub_state == 1u && snap.act_key == ref.expected_key) {
                    if (out) *out = snap;
                    if (count_stats) d_stat_inc(&ctx.stats->retained_exact_hits);
                    return RESOLVE_EXACT;
                }
                if (snap.pub_state == 0u && snap.act_key == ref.expected_key) {
                    if (count_stats) d_stat_inc(&ctx.stats->unpublished_guards);
                    return RESOLVE_NOT_YET_PUBLISHED;
                }
            }
        } else if (de.tier == TIER_PROTECTED && de.slot < S3_MAX_PROTECTED) {
            if (d_try_lock_slot(ctx.prot_locks, de.slot)) {
                ActRecordV3S snap = ctx.protected_rare[de.slot];
                d_unlock_slot(ctx.prot_locks, de.slot);
                if (snap.pub_state == 1u && snap.act_key == ref.expected_key) {
                    if (out) *out = snap;
                    if (count_stats) d_stat_inc(&ctx.stats->retained_exact_hits);
                    return RESOLVE_EXACT;
                }
            }
        } else if (de.tier == TIER_COLD && de.slot < ctx.cold_cap) {
            if (d_try_lock_slot(ctx.cold_locks, de.slot)) {
                ColdSummaryV3S cs = ctx.cold_summaries[de.slot];
                d_unlock_slot(ctx.cold_locks, de.slot);
                if (cs.summary_key != KEY_NONE && cs.rep_act_key == ref.expected_key) {
                    d_fill_proxy_from_cold(cs, out);
                    if (count_stats) d_stat_inc(&ctx.stats->cold_summary_hits);
                    return RESOLVE_SUMMARY;
                }
            }
        }
    }
    if (count_stats) d_stat_inc(&ctx.stats->expired_ref_resolutions);
    return RESOLVE_EXPIRED;
}

__device__ ResolveStatus d_resolve_act_key(
    const V3SDeviceCtx& ctx,
    ActKey key,
    ActRecordV3S* out,
    uint32_t* out_hot_slot,
    bool count_stats)
{
    if (out_hot_slot) *out_hot_slot = S3_INVALID_SLOT;
    if (key == KEY_NONE) {
        if (count_stats) d_stat_inc(&ctx.stats->expired_ref_resolutions);
        return RESOLVE_EXPIRED;
    }
    RetainedDirEntry de{};
    if (d_dir_lookup(ctx, key, &de)) {
        if (de.tier == TIER_HOT && de.slot < ctx.hot_act_cap) {
            if (d_try_lock_slot(ctx.hot_locks, de.slot)) {
                ActRecordV3S snap = ctx.hot_acts[de.slot];
                d_unlock_slot(ctx.hot_locks, de.slot);
                if (snap.pub_state == 1u && snap.act_key == key) {
                    if (out) *out = snap;
                    if (out_hot_slot) *out_hot_slot = de.slot;
                    if (count_stats) d_stat_inc(&ctx.stats->retained_exact_hits);
                    return RESOLVE_EXACT;
                }
                if (snap.pub_state == 0u && snap.act_key == key) {
                    if (count_stats) d_stat_inc(&ctx.stats->unpublished_guards);
                    return RESOLVE_NOT_YET_PUBLISHED;
                }
            }
        } else if (de.tier == TIER_PROTECTED && de.slot < S3_MAX_PROTECTED) {
            if (d_try_lock_slot(ctx.prot_locks, de.slot)) {
                ActRecordV3S snap = ctx.protected_rare[de.slot];
                d_unlock_slot(ctx.prot_locks, de.slot);
                if (snap.pub_state == 1u && snap.act_key == key) {
                    if (out) *out = snap;
                    if (count_stats) d_stat_inc(&ctx.stats->retained_exact_hits);
                    return RESOLVE_EXACT;
                }
            }
        } else if (de.tier == TIER_COLD && de.slot < ctx.cold_cap) {
            if (d_try_lock_slot(ctx.cold_locks, de.slot)) {
                ColdSummaryV3S cs = ctx.cold_summaries[de.slot];
                d_unlock_slot(ctx.cold_locks, de.slot);
                if (cs.summary_key != KEY_NONE && cs.rep_act_key == key) {
                    d_fill_proxy_from_cold(cs, out);
                    if (count_stats) d_stat_inc(&ctx.stats->cold_summary_hits);
                    return RESOLVE_SUMMARY;
                }
            }
        }
    }
    // Protected fallback: dedicated immutable PendingSourceAnchor table
    if (ctx.pending_anchors) {
        for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
            const PendingSourceAnchor& pa = ctx.pending_anchors[i];
            if (atomicAdd(const_cast<uint32_t*>(&pa.valid), 0u) == 1u && pa.act_key == key) {
                d_fill_record_from_pending_anchor(pa, out);
                if (count_stats) d_stat_inc(&ctx.stats->retained_exact_hits);
                return RESOLVE_EXACT;
            }
        }
    }
    if (count_stats) d_stat_inc(&ctx.stats->expired_ref_resolutions);
    return RESOLVE_EXPIRED;
}

__device__ bool d_evacuate_to_protected(const V3SDeviceCtx& ctx, const ActRecordV3S& rec) {
    // Check if already present in protected_rare via directory fast check
    RetainedDirEntry existing_de{};
    if (d_dir_lookup(ctx, rec.act_key, &existing_de) &&
        existing_de.tier == TIER_PROTECTED && existing_de.slot < S3_MAX_PROTECTED) {
        if (d_try_lock_slot(ctx.prot_locks, existing_de.slot)) {
            bool already = (ctx.protected_rare[existing_de.slot].act_key == rec.act_key &&
                            ctx.protected_rare[existing_de.slot].pub_state == 1u);
            d_unlock_slot(ctx.prot_locks, existing_de.slot);
            if (already) return true;
        }
    }
    uint32_t base_slot = atomicAdd(ctx.protected_cursor, 1u) % S3_MAX_PROTECTED;
    // NEVER overwrite a pinned-rare or pending-protected slot: if all candidates are protected, defer explicitly
    uint32_t target = S3_INVALID_SLOT;
    for (uint32_t k = 0; k < 32u; ++k) {
        uint32_t cand = (base_slot + k) % S3_MAX_PROTECTED;
        if (!d_try_lock_slot(ctx.prot_locks, cand)) continue;
        const ActRecordV3S& cur = ctx.protected_rare[cand];
        ActKey existing = cur.act_key;
        bool can_evict = (existing == KEY_NONE) ||
                         (((cur.provenance & PROV_PINNED_RARE) == 0u) &&
                          !d_is_act_referenced_by_pending(ctx, existing));
        if (can_evict) {
            target = cand; // keep prot_locks[target] held!
            break;
        }
        d_unlock_slot(ctx.prot_locks, cand);
    }
    if (target == S3_INVALID_SLOT) {
        return false;
    }
    atomicExch(&ctx.protected_rare[target].pub_state, 0u);
    __threadfence();
    ActKey   old_key = ctx.protected_rare[target].act_key;
    uint32_t old_gen = ctx.protected_rare[target].gen;
    if (old_key != KEY_NONE) {
        d_dir_retire(ctx, old_key, target, old_gen, TIER_PROTECTED);
    }
    uint32_t next_pgen = old_gen + 1u;
    if (next_pgen == 0u) next_pgen = 1u;
    ActRecordV3S copy = rec;
    copy.gen       = next_pgen;
    copy.pub_state = 0u;
    ctx.protected_rare[target] = copy;
    __threadfence();
    atomicExch(&ctx.protected_rare[target].pub_state, 1u);
    __threadfence();
    (void)d_dir_upsert(ctx, copy.act_key, target, next_pgen, TIER_PROTECTED);
    d_unlock_slot(ctx.prot_locks, target);
    d_stat_inc(&ctx.stats->protected_rare_saved);
    return true;
}

__device__ void d_index_cold_summary(const V3SDeviceCtx& ctx, uint32_t cold_slot, uint32_t bucket) {
    if (bucket >= S3_SEM_BUCKETS || cold_slot >= ctx.cold_cap) return;
    uint32_t base = bucket * S3_BUCKET_CAP;
    for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
        if (ctx.cold_bucket_idx[base + j] == cold_slot) return;
    }
    for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
        if (atomicCAS(&ctx.cold_bucket_idx[base + j], S3_INVALID_SLOT, cold_slot) == S3_INVALID_SLOT) {
            return;
        }
    }
    uint32_t victim = cold_slot % S3_BUCKET_CAP;
    atomicExch(&ctx.cold_bucket_idx[base + victim], cold_slot);
}

__device__ uint32_t d_compress_to_cold(const V3SDeviceCtx& ctx, const ActRecordV3S& old) {
    uint32_t cslot = atomicAdd(ctx.cold_cursor, 1u) % ctx.cold_cap;
    if (!d_try_lock_slot(ctx.cold_locks, cslot)) {
        return S3_INVALID_SLOT;
    }
    ActKey evicted_rep = ctx.cold_summaries[cslot].rep_act_key;
    if (evicted_rep != KEY_NONE) {
        d_dir_retire(ctx, evicted_rep, cslot, 0u, TIER_COLD);
    }
    ColdSummaryV3S cs{};
    cs.summary_key     = d_alloc_logical_key(&ctx.key_counters->next_summary_seq,
                                             ctx.key_counters->lineage_id,
                                             ctx.key_counters->epoch);
    cs.orig_node_key   = old.orig_node_key;
    cs.rep_act_key     = old.act_key;
    cs.boundary_parent = old.parent_a;
    cs.geom_key        = old.orig_geom_key;
    cs.time_min        = old.local_time;
    cs.time_max        = old.local_time;
    cs.coverage_count  = 1u;
    cs.sem_bucket      = old.sem_bucket;
    cs.provenance      = old.provenance;
    cs.salience        = old.salience;
    d_vec_copy(cs.z_rep, old.z_visit);
    d_vec_copy(cs.vel_out_rep, old.vel_out);
    d_vec_copy(cs.ctx_rep, old.ctx_carry);
    for (uint32_t m = 0; m < S3_D_MOD; ++m) cs.m_snap_rep[m] = old.m_snap[m];
    ctx.cold_summaries[cslot] = cs;
    __threadfence();
    d_index_cold_summary(ctx, cslot, cs.sem_bucket);
    (void)d_dir_upsert(ctx, cs.rep_act_key, cslot, 0u, TIER_COLD);
    d_unlock_slot(ctx.cold_locks, cslot);
    d_stat_inc(&ctx.stats->cold_summaries_written);
    return cslot;
}

__device__ bool d_publish_activation(
    const V3SDeviceCtx& ctx,
    ActRecordV3S rec,
    bool publish_now,
    const float planes[6][S3_DIM],
    HotRef* out_ref)
{
    uint32_t slot = atomicAdd(ctx.hot_cursor, 1u) % ctx.hot_act_cap;
    if (!d_try_lock_slot(ctx.hot_locks, slot)) {
        if (ctx.evac_deferred) atomicAdd(ctx.evac_deferred, 1ULL);
        if (out_ref) *out_ref = HotRef{S3_INVALID_SLOT, 0u, KEY_NONE};
        return false;
    }

    // Exclusive owner of hot_acts[slot]: mark unpublished before reading/reclaiming
    uint32_t old_pub = atomicExch(&ctx.hot_acts[slot].pub_state, 0u);
    __threadfence();

    // Reclaim prior occupant cleanly before overwriting
    ActRecordV3S old = ctx.hot_acts[slot];
    if (old.act_key != KEY_NONE && old_pub == 1u) {
        bool is_pinned    = ((old.provenance & PROV_PINNED_RARE) != 0u);
        bool must_protect = is_pinned || d_is_act_referenced_by_pending(ctx, old.act_key);
        if (must_protect) {
            if (!d_evacuate_to_protected(ctx, old)) {
                if (is_pinned) {
                    // Safe evacuation failure: preserve old pinned record intact WITHOUT retiring or overwriting!
                    atomicExch(&ctx.hot_acts[slot].pub_state, 1u);
                    __threadfence();
                    d_unlock_slot(ctx.hot_locks, slot);
                    if (ctx.evac_deferred) atomicAdd(ctx.evac_deferred, 1ULL);
                    if (out_ref) *out_ref = HotRef{S3_INVALID_SLOT, 0u, KEY_NONE};
                    return false;
                }
                // Non-pinned pending source still protected by dedicated PendingSourceAnchor
                d_dir_retire(ctx, old.act_key, slot, old.gen, TIER_HOT);
            } else {
                d_dir_retire(ctx, old.act_key, slot, old.gen, TIER_HOT);
            }
        } else if (old.salience >= 0.40f ||
                   (old.provenance & (PROV_GROUNDED | PROV_CONVERGENCE | PROV_OBSERVED)) != 0u) {
            (void)d_compress_to_cold(ctx, old);
            d_dir_retire(ctx, old.act_key, slot, old.gen, TIER_HOT);
        } else {
            d_dir_retire(ctx, old.act_key, slot, old.gen, TIER_HOT);
        }
    } else if (old.act_key != KEY_NONE) {
        d_dir_retire(ctx, old.act_key, slot, old.gen, TIER_HOT);
    }

    uint32_t next_gen = old.gen + 1u;
    if (next_gen == 0u) next_gen = 1u;
    if (rec.act_key == KEY_NONE) {
        rec.act_key = d_alloc_logical_key(&ctx.key_counters->next_act_seq,
                                          ctx.key_counters->lineage_id,
                                          ctx.key_counters->epoch);
    }
    rec.gen        = next_gen;
    rec.pub_state  = 0u;
    rec.sem_bucket = d_compute_sem_bucket(rec.z_visit, planes);

    ctx.hot_acts[slot] = rec;
    __threadfence();

    if (publish_now) {
        atomicExch(&ctx.hot_acts[slot].pub_state, 1u);
        __threadfence();
        d_stat_inc(&ctx.stats->published_activations);
    }
    (void)d_dir_upsert(ctx, rec.act_key, slot, next_gen, TIER_HOT);
    d_unlock_slot(ctx.hot_locks, slot);
    if (out_ref) *out_ref = HotRef{slot, next_gen, rec.act_key};
    return true;
}

__device__ void d_index_node_semantic(
    const V3SDeviceCtx& ctx,
    uint32_t slot,
    const float planes[6][S3_DIM])
{
    if (slot >= ctx.num_nodes) return;
    uint32_t mat = ctx.nodes[slot].maturity;
    if (mat == NODE_EMPTY || mat == NODE_PRUNED) return;
    uint32_t b = d_compute_sem_bucket(ctx.nodes[slot].z_proto, planes);
    uint32_t base = b * S3_BUCKET_CAP;
    for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
        if (ctx.sem_node_buckets[base + j] == slot) return;
    }
    for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
        if (atomicCAS(&ctx.sem_node_buckets[base + j], S3_INVALID_SLOT, slot) == S3_INVALID_SLOT) {
            return;
        }
    }
    uint32_t victim = slot % S3_BUCKET_CAP;
    atomicExch(&ctx.sem_node_buckets[base + victim], slot);
}

__device__ __forceinline__ bool d_try_lock_node(uint32_t* node_locks, uint32_t node_slot) {
    for (int attempt = 0; attempt < 16; ++attempt) {
        if (atomicCAS(&node_locks[node_slot], 0u, 1u) == 0u) {
            __threadfence();
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ void d_unlock_node(uint32_t* node_locks, uint32_t node_slot) {
    __threadfence();
    atomicExch(&node_locks[node_slot], 0u);
}

__device__ void d_insert_node_hist_ref(
    const V3SDeviceCtx& ctx,
    uint32_t node_slot,
    const HotRef& href,
    uint32_t flags,
    float salience,
    uint64_t local_time)
{
    if (node_slot >= ctx.num_nodes) return;
    // Bounded try-lock (warp-safe: never spins indefinitely)
    if (!d_try_lock_node(ctx.node_locks, node_slot)) return;

    NodeHistEntry* refs = ctx.nodes[node_slot].hist_refs;
    uint32_t target = S3_INVALID_SLOT;
    for (uint32_t i = 0; i < S3_NODE_HIST_REFS; ++i) {
        if (refs[i].hot_ref.expected_key == KEY_NONE && refs[i].cold_ref.summary_key == KEY_NONE) {
            target = i;
            break;
        }
    }
    bool skip_write = false;
    if (target == S3_INVALID_SLOT) {
        float new_util = ((flags & PROV_PINNED_RARE) ? 1000.0f : 0.0f) + salience * 2.0f + 1.0f;
        float min_util = 1e30f;
        uint32_t victim = 0u;
        for (uint32_t i = 0; i < S3_NODE_HIST_REFS; ++i) {
            const NodeHistEntry& e = refs[i];
            bool rare = (e.flags & PROV_PINNED_RARE) != 0u;
            bool live = d_peek_hot_or_protected_valid(ctx, e.hot_ref);
            uint64_t age = (local_time > e.local_time) ? (local_time - e.local_time) : 0ULL;
            float recency = 1.0f / (1.0f + 0.02f * static_cast<float>(age));
            float u = (rare ? 1000.0f : 0.0f) + e.salience * 2.0f + recency - (live ? 0.0f : 0.75f);
            if (u < min_util) {
                min_util = u;
                victim = i;
            }
        }
        if (new_util < min_util && (refs[victim].flags & PROV_PINNED_RARE) != 0u) {
            skip_write = true;
        } else {
            target = victim;
        }
    }
    if (!skip_write && target != S3_INVALID_SLOT) {
        NodeHistEntry entry{};
        entry.hot_ref    = href;
        entry.cold_ref   = ColdRef{KEY_NONE, S3_INVALID_SLOT, 0u, {0u, 0u}};
        entry.flags      = flags;
        entry.salience   = salience;
        entry.local_time = local_time;
        refs[target]     = entry;
        __threadfence();
    }
    atomicExch(&ctx.node_locks[node_slot], 0u);
}

__device__ uint32_t d_find_node_by_key(const V3SDeviceCtx& ctx, NodeKey key) {
    if (key == KEY_NONE) return S3_INVALID_SLOT;
    for (uint32_t i = 0; i < ctx.num_nodes; ++i) {
        if (ctx.nodes[i].node_key == key &&
            ctx.nodes[i].maturity != NODE_EMPTY &&
            ctx.nodes[i].maturity != NODE_PRUNED) {
            return i;
        }
    }
    return S3_INVALID_SLOT;
}

__device__ uint32_t d_sprout_tentative_node(
    const V3SDeviceCtx& ctx,
    const float z[S3_DIM],
    const __half* z_fine_opt,
    GeometryKey gk,
    uint32_t region_id,
    const float planes[6][S3_DIM])
{
    uint32_t r = region_id % S3_NUM_REGIONS;
    if ((ctx.regions[r].freeze_mask & FREEZE_SPROUT) != 0u) return S3_INVALID_SLOT;

    uint32_t start = atomicAdd(ctx.sprout_cursor, 1u) % ctx.num_nodes;
    uint32_t slot = S3_INVALID_SLOT;
    uint32_t scan = d_minu(ctx.num_nodes, 1024u);
    for (uint32_t k = 0; k < scan; ++k) {
        uint32_t idx = (start + k) % ctx.num_nodes;
        if (atomicCAS(&ctx.nodes[idx].maturity, NODE_EMPTY, NODE_TENTATIVE) == NODE_EMPTY) {
            slot = idx;
            break;
        }
    }
    if (slot == S3_INVALID_SLOT) {
        for (uint32_t k = 0; k < scan; ++k) {
            uint32_t idx = (start + k) % ctx.num_nodes;
            if (atomicCAS(&ctx.nodes[idx].maturity, NODE_PRUNED, NODE_TENTATIVE) == NODE_PRUNED) {
                slot = idx;
                break;
            }
        }
    }
    if (slot == S3_INVALID_SLOT) return S3_INVALID_SLOT;

    NodeV3S& nd = ctx.nodes[slot];
    uint32_t next_gen = nd.gen + 1u;
    if (next_gen == 0u) next_gen = 1u;
    nd.node_key         = d_alloc_logical_key(&ctx.key_counters->next_node_seq,
                                              ctx.key_counters->lineage_id,
                                              ctx.key_counters->epoch);
    nd.remap_target_key = KEY_NONE;
    nd.geom_key         = gk;
    nd.gen              = next_gen;
    nd.region_id        = r;
    nd.tile_id          = slot / S3_TILE_NODES;
    nd.visit_count      = 1u;
    nd.useful_hits      = 1u;
    nd.elig             = 0.0f;
    nd.fatigue          = 0.0f;
    d_vec_copy(nd.z_proto, z);
    d_vec_normalize(nd.z_proto);
    for (uint32_t e = 0; e < S3_K_EDGES; ++e) {
        nd.edges[e].dst_key = KEY_NONE;
        nd.edges[e].dst_slot_hint = S3_INVALID_SLOT;
        nd.edges[e].grounded_updates = 0u;
        nd.edges[e].weight = 0.0f;
        d_vec_zero(nd.edges[e].delta_z);
    }
    for (uint32_t h = 0; h < S3_NODE_HIST_REFS; ++h) {
        nd.hist_refs[h].hot_ref = HotRef{S3_INVALID_SLOT, 0u, KEY_NONE};
        nd.hist_refs[h].cold_ref = ColdRef{KEY_NONE, S3_INVALID_SLOT, 0u, {0u, 0u}};
        nd.hist_refs[h].flags = 0u;
        nd.hist_refs[h].salience = 0.0f;
        nd.hist_refs[h].local_time = 0ULL;
    }
    if (ctx.node_z_fine && z_fine_opt) {
        __half* dst_f = ctx.node_z_fine + size_t(slot) * S3_FINE_DIM;
        for (uint32_t d = 0; d < S3_FINE_DIM; ++d) dst_f[d] = z_fine_opt[d];
    }
    __threadfence();
    d_index_node_semantic(ctx, slot, planes);
    d_stat_inc(&ctx.stats->nodes_sprouted_tentative);
    return slot;
}

__device__ uint32_t d_spawn_frontier(
    const V3SDeviceCtx& ctx,
    uint32_t status,
    uint32_t start_node_slot,
    const float z_init[S3_DIM],
    const float vel_init[S3_DIM],
    const float ctx_init[S3_DIM],
    const __half* z_fine_opt,
    uint64_t now_time,
    HotRef head_ref,
    float cadence_scale_mult)
{
    uint32_t f_idx = S3_INVALID_SLOT;
    for (uint32_t i = 0; i < ctx.num_frontiers; ++i) {
        if (atomicCAS(&ctx.frontiers[i].status, FRONTIER_EMPTY, status) == FRONTIER_EMPTY) {
            f_idx = i;
            break;
        }
    }
    if (f_idx == S3_INVALID_SLOT) {
        for (uint32_t i = 0; i < ctx.num_frontiers; ++i) {
            if (atomicCAS(&ctx.frontiers[i].status, FRONTIER_EXPIRED, status) == FRONTIER_EXPIRED) {
                f_idx = i;
                break;
            }
        }
    }
    if (f_idx == S3_INVALID_SLOT) return S3_INVALID_SLOT;

    uint32_t r = (start_node_slot < ctx.num_nodes)
               ? (ctx.nodes[start_node_slot].region_id % S3_NUM_REGIONS) : 0u;
    const RegionParamsS3& reg = ctx.regions[r];
    FrontierV3S& f = ctx.frontiers[f_idx];
    f.traj_key        = d_alloc_logical_key(&ctx.key_counters->next_traj_seq,
                                            ctx.key_counters->lineage_id,
                                            ctx.key_counters->epoch);
    f.head_ref        = head_ref;
    f.cur_node_slot   = (start_node_slot < ctx.num_nodes) ? start_node_slot : S3_INVALID_SLOT;
    f.cur_node_key    = (start_node_slot < ctx.num_nodes) ? ctx.nodes[start_node_slot].node_key : KEY_NONE;
    f.tile_id         = (start_node_slot < ctx.num_nodes) ? ctx.nodes[start_node_slot].tile_id : 0u;
    f.prog_id         = reg.default_prog_id;
    f.branch_budget   = (status == FRONTIER_ACTIVE) ? 2u : 0u;
    f.steps_done      = 0u;
    f.local_time      = now_time;
    f.cadence_dt      = reg.cadence_dt * cadence_scale_mult;
    f.tau_sens        = reg.tau_sens;
    f.omega_phase     = reg.omega_phase;
    f.phase_acc       = 0.0f;
    f.next_ready_time = now_time;
    f.energy          = (status == FRONTIER_WEAK) ? 0.55f : 1.0f;
    f.priority        = (status == FRONTIER_WEAK) ? 0.45f : 0.85f;
    f.uncertainty     = 0.50f;
    f.env_likelihood  = 0.50f;
    f.last_err        = 0.0f;
    f.geom_key        = ctx.geom_meta->key;
    d_vec_copy(f.z_head, z_init);
    d_vec_normalize(f.z_head);
    if (vel_init) d_vec_copy(f.vel_cur, vel_init); else d_vec_zero(f.vel_cur);
    if (ctx_init) { d_vec_copy(f.ctx_carry, ctx_init); d_vec_normalize(f.ctx_carry); }
    else d_vec_copy(f.ctx_carry, f.z_head);

    if (ctx.frontier_z_fine) {
        __half* dst_f = ctx.frontier_z_fine + size_t(f_idx) * S3_FINE_DIM;
        if (z_fine_opt) {
            for (uint32_t d = 0; d < S3_FINE_DIM; ++d) dst_f[d] = z_fine_opt[d];
        } else if (start_node_slot < ctx.num_nodes && ctx.node_z_fine) {
            const __half* src_f = ctx.node_z_fine + size_t(start_node_slot) * S3_FINE_DIM;
            for (uint32_t d = 0; d < S3_FINE_DIM; ++d) dst_f[d] = src_f[d];
        } else {
            for (uint32_t d = 0; d < S3_FINE_DIM; ++d) {
                dst_f[d] = (d < S3_DIM) ? __float2half(f.z_head[d]) : __float2half(0.0f);
            }
        }
    }
    __threadfence();
    return f_idx;
}

__device__ uint32_t d_alloc_pending_slot(const V3SDeviceCtx& ctx) {
    uint32_t start = atomicAdd(ctx.pending_cursor, 1u) % S3_MAX_PENDING;
    // Prefer empty slot
    for (uint32_t k = 0; k < S3_MAX_PENDING; ++k) {
        uint32_t idx = (start + k) % S3_MAX_PENDING;
        if (atomicCAS(&ctx.pending_preds[idx].lifecycle, PEND_FREE, PEND_WRITING) == PEND_FREE) {
            if (ctx.pending_anchors) {
                atomicExch(&ctx.pending_anchors[idx].valid, 0u);
                __threadfence();
            }
            return idx;
        }
    }
    // Prefer already grounded or expired slot
    for (uint32_t k = 0; k < S3_MAX_PENDING; ++k) {
        uint32_t idx = (start + k) % S3_MAX_PENDING;
        uint32_t lc = atomicAdd(&ctx.pending_preds[idx].lifecycle, 0u);
        if (lc == PEND_GROUNDED) {
            if (atomicCAS(&ctx.pending_preds[idx].lifecycle, PEND_GROUNDED, PEND_WRITING) == PEND_GROUNDED) {
                if (ctx.pending_anchors) {
                    atomicExch(&ctx.pending_anchors[idx].valid, 0u);
                    __threadfence();
                }
                return idx;
            }
        } else if (lc == PEND_EXPIRED) {
            if (atomicCAS(&ctx.pending_preds[idx].lifecycle, PEND_EXPIRED, PEND_WRITING) == PEND_EXPIRED) {
                if (ctx.pending_anchors) {
                    atomicExch(&ctx.pending_anchors[idx].valid, 0u);
                    __threadfence();
                }
                return idx;
            }
        }
    }
    return S3_INVALID_SLOT;
}

// ============================================================================
// Device 5-Source Causal Historical Factor Gather & Coarse-to-Fine Resolution
// ============================================================================
struct DeviceHistFactorResult {
    float    weighted_vel[S3_DIM];
    float    total_weight;
    ActKey   contributing_other_act_key; // nonzero ONLY when another trajectory causally contributed velocity
    uint32_t own_count;
    uint32_t same_node_count;
    uint32_t nearby_count;
    uint32_t cross_tile_count;
    uint32_t other_traj_count;
    uint32_t cold_count;
};

__device__ void d_accumulate_factor(
    DeviceHistFactorResult& res,
    const float vel[S3_DIM],
    float w,
    uint32_t factor_idx,
    uint32_t shuffle_flag)
{
    if (shuffle_flag) {
        uint32_t shift = (factor_idx * 7u + 13u) % S3_DIM;
        for (uint32_t d = 0; d < S3_DIM; ++d) {
            float sign = ((d + factor_idx) & 1u) ? -1.0f : 1.0f;
            float sv = sign * vel[(d + shift) % S3_DIM];
            res.weighted_vel[d] += w * sv;
        }
    } else {
        #pragma unroll
        for (uint32_t d = 0; d < S3_DIM; ++d) {
            res.weighted_vel[d] += w * vel[d];
        }
    }
    res.total_weight += w;
}

__device__ __forceinline__ bool d_seen_contains(const ActKey* arr, uint32_t n, ActKey k) {
    if (k == KEY_NONE) return false;
    for (uint32_t i = 0; i < n; ++i) {
        if (arr[i] == k) return true;
    }
    return false;
}

__device__ __forceinline__ void d_seen_insert(ActKey* arr, uint32_t& n, uint32_t cap, ActKey k) {
    if (k != KEY_NONE && n < cap) arr[n++] = k;
}

__device__ __forceinline__ void d_consider_top4(
    uint32_t top_slot[4],
    float top_d2[4],
    uint32_t gslot,
    float d2,
    float thresh_sq)
{
    if (d2 > thresh_sq) return;
    for (int k = 0; k < 4; ++k) {
        if (top_slot[k] == gslot) return;
    }
    int worst = 0;
    for (int k = 1; k < 4; ++k) {
        if (top_d2[k] > top_d2[worst]) worst = k;
    }
    if (d2 < top_d2[worst]) {
        top_d2[worst]   = d2;
        top_slot[worst] = gslot;
    }
}

__device__ DeviceHistFactorResult d_gather_hist_factors(
    const V3SDeviceCtx& ctx,
    const FrontierV3S& f,
    uint32_t f_idx,
    const RegionParamsS3& reg,
    const float s_planes[6][S3_DIM])
{
    DeviceHistFactorResult res{};
    d_vec_zero(res.weighted_vel);
    res.total_weight = 0.0f;
    res.contributing_other_act_key = KEY_NONE;

    ActKey seen_acts[V3S_MAX_SEEN_ACTS];
    ActKey seen_other_parents[V3S_MAX_SEEN_PARS];
    uint32_t n_seen_acts = 0u;
    uint32_t n_seen_pars = 0u;
    uint32_t factor_idx  = 0u;

    float recall_gain = d_clampf(reg.mod_vec[0] * (1.0f - 0.45f * reg.mod_vec[1]), 0.1f, 4.0f);

    // Source 1: Own causal ancestry (up to 4 hops)
    if (!ctx.ablation.disable_own_hist && f.head_ref.expected_key != KEY_NONE) {
        HotRef cur_ref = f.head_ref;
        ActKey next_key = KEY_NONE;
        float hop_decay = 0.90f;
        for (int hop = 0; hop < 4; ++hop) {
            ActRecordV3S anc{};
            ResolveStatus st = (hop == 0)
                ? d_resolve_hot_ref(ctx, cur_ref, &anc, false)
                : d_resolve_act_key(ctx, next_key, &anc, nullptr, false);
            if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) break;
            if (d_geom_key_eq(anc.orig_geom_key, f.geom_key) && !d_seen_contains(seen_acts, n_seen_acts, anc.act_key)) {
                d_seen_insert(seen_acts, n_seen_acts, V3S_MAX_SEEN_ACTS, anc.act_key);
                float ctx_sim = 0.35f + 0.65f * fmaxf(0.0f, d_vec_dot(anc.ctx_carry, f.ctx_carry));
                float w = hop_decay * ctx_sim * (0.5f + anc.salience) * recall_gain;
                d_accumulate_factor(res, anc.vel_out, w, factor_idx++, ctx.ablation.shuffle_hist_factors);
                res.own_count++;
                d_stat_inc(&ctx.stats->own_hist_factors_used);
            }
            next_key = anc.parent_a;
            if (next_key == KEY_NONE) break;
            hop_decay *= 0.60f;
        }
    }

    // Source 2: Same node's bounded NodeHistEntry[8]
    if (f.cur_node_slot < ctx.num_nodes) {
        uint32_t cmat = ctx.nodes[f.cur_node_slot].maturity;
        if (cmat != NODE_EMPTY && cmat != NODE_PRUNED) {
            const NodeV3S& cur_nd = ctx.nodes[f.cur_node_slot];
            for (uint32_t i = 0; i < S3_NODE_HIST_REFS; ++i) {
                const NodeHistEntry& he = cur_nd.hist_refs[i];
                if (he.hot_ref.expected_key == KEY_NONE) continue;
                ActRecordV3S rec{};
                ResolveStatus st = d_resolve_hot_ref(ctx, he.hot_ref, &rec, false);
                if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) continue;
                if (!d_geom_key_eq(rec.orig_geom_key, f.geom_key)) continue;
                if (d_seen_contains(seen_acts, n_seen_acts, rec.act_key)) continue;

                bool is_other_traj = (rec.traj_key != KEY_NONE && rec.traj_key != f.traj_key);
                if (is_other_traj) {
                    if (ctx.ablation.disable_other_traj_hist) continue;
                    if (d_seen_contains(seen_other_parents, n_seen_pars, rec.parent_a)) continue;
                    d_seen_insert(seen_other_parents, n_seen_pars, V3S_MAX_SEEN_PARS, rec.parent_a);
                }
                d_seen_insert(seen_acts, n_seen_acts, V3S_MAX_SEEN_ACTS, rec.act_key);

                float ctx_sim = 0.30f + 0.70f * fmaxf(0.0f, d_vec_dot(rec.ctx_carry, f.ctx_carry));
                float w = 0.65f * ctx_sim * (0.4f + rec.salience) * recall_gain;
                d_accumulate_factor(res, rec.vel_out, w, factor_idx++, ctx.ablation.shuffle_hist_factors);
                if (is_other_traj) {
                    res.other_traj_count++;
                    d_stat_inc(&ctx.stats->other_traj_factors_used);
                } else {
                    res.same_node_count++;
                    d_stat_inc(&ctx.stats->same_node_factors_used);
                }
            }
        }
    }

    // Source 3: Nearby nodes (intra-tile + cross-tile 64-bucket SemanticHashIndex)
    uint32_t sem_b = d_compute_sem_bucket(f.z_head, s_planes);
    if (!ctx.ablation.disable_nearby_hist) {
        uint32_t buckets_to_check[3] = { sem_b, sem_b ^ 1u, sem_b ^ 2u };
        for (uint32_t bi = 0; bi < 3u; ++bi) {
            uint32_t base = buckets_to_check[bi] * S3_BUCKET_CAP;
            for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                uint32_t nslot = ctx.sem_node_buckets[base + j];
                if (nslot == S3_INVALID_SLOT || nslot >= ctx.num_nodes || nslot == f.cur_node_slot) continue;
                const NodeV3S& nb = ctx.nodes[nslot];
                if (nb.maturity != NODE_MATURE && nb.maturity != NODE_TENTATIVE) continue;
                if (!d_geom_key_eq(nb.geom_key, f.geom_key)) continue;
                float cos_sim = d_vec_dot(f.z_head, nb.z_proto);
                if (cos_sim < 0.15f) continue;

                uint32_t gathered_here = 0u;
                for (uint32_t h = 0; h < S3_NODE_HIST_REFS && gathered_here < 2u; ++h) {
                    const NodeHistEntry& he = nb.hist_refs[h];
                    if (he.hot_ref.expected_key == KEY_NONE) continue;
                    ActRecordV3S rec{};
                    ResolveStatus st = d_resolve_hot_ref(ctx, he.hot_ref, &rec, false);
                    if (st != RESOLVE_EXACT && st != RESOLVE_SUMMARY) continue;
                    if (!d_geom_key_eq(rec.orig_geom_key, f.geom_key)) continue;
                    if (d_seen_contains(seen_acts, n_seen_acts, rec.act_key)) continue;
                    if (ctx.ablation.disable_other_traj_hist &&
                        rec.traj_key != KEY_NONE && rec.traj_key != f.traj_key) {
                        continue;
                    }
                    d_seen_insert(seen_acts, n_seen_acts, V3S_MAX_SEEN_ACTS, rec.act_key);
                    float ctx_sim = 0.30f + 0.70f * fmaxf(0.0f, d_vec_dot(rec.ctx_carry, f.ctx_carry));
                    float w = 0.60f * cos_sim * ctx_sim * (0.4f + rec.salience) * recall_gain;
                    d_accumulate_factor(res, rec.vel_out, w, factor_idx++, ctx.ablation.shuffle_hist_factors);
                    gathered_here++;
                    res.nearby_count++;
                    d_stat_inc(&ctx.stats->nearby_node_factors_used);
                    if (nb.tile_id != f.tile_id) {
                        res.cross_tile_count++;
                        d_stat_inc(&ctx.stats->cross_tile_nearby_hits);
                        d_stat_inc(&ctx.stats->cross_tile_msgs);
                    }
                }
            }
        }
    }

    // Source 4: Other trajectory fragments (previous-wave immutable head_snaps + bounded hot-ring scan)
    if (!ctx.ablation.disable_other_traj_hist) {
        uint32_t added_other = 0u;
        float best_other_contrib = 0.0f;
        // 4A: Previous-wave immutable HeadSnapshotV3S (causal DAG parent_b requires nonzero velocity contribution!)
        if (ctx.head_snaps && ctx.num_frontiers > 1u) {
            uint32_t snap_lim = d_minu(ctx.num_frontiers, 128u);
            uint32_t snap_off = (f_idx + 1u) % ctx.num_frontiers;
            for (uint32_t k = 0; k < snap_lim && added_other < 6u; ++k) {
                uint32_t g_idx = (snap_off + k) % ctx.num_frontiers;
                if (g_idx == f_idx) continue;
                const HeadSnapshotV3S& snap = ctx.head_snaps[g_idx];
                if (snap.valid == 0u || snap.act_key == KEY_NONE) continue;
                if (snap.act_key == f.head_ref.expected_key) continue;
                if (snap.traj_key == KEY_NONE || snap.traj_key == f.traj_key) continue;
                if (!d_geom_key_eq(snap.geom_key, f.geom_key)) continue;
                if (d_seen_contains(seen_acts, n_seen_acts, snap.act_key)) continue;

                float cos_sim = d_vec_dot(f.z_head, snap.z_head);
                if (cos_sim < 0.25f) continue;

                // Causal velocity contribution gate: mere proximity with zero velocity yields KEY_NONE
                float vel_norm2 = d_vec_dot(snap.vel_out, snap.vel_out);
                if (vel_norm2 <= 1e-8f) continue;

                d_seen_insert(seen_acts, n_seen_acts, V3S_MAX_SEEN_ACTS, snap.act_key);
                float ctx_sim = 0.30f + 0.70f * fmaxf(0.0f, d_vec_dot(snap.ctx_carry, f.ctx_carry));
                float w = 0.55f * cos_sim * ctx_sim * recall_gain;
                d_accumulate_factor(res, snap.vel_out, w, factor_idx++, ctx.ablation.shuffle_hist_factors);
                float contrib = w * sqrtf(vel_norm2);
                if (contrib > best_other_contrib) {
                    best_other_contrib = contrib;
                    res.contributing_other_act_key = snap.act_key;
                }
                added_other++;
                res.other_traj_count++;
                d_stat_inc(&ctx.stats->other_traj_factors_used);
            }
        }
        // 4B: Bounded recent hot-ring scan with exclusive per-slot try-lock + parent_a dedup
        uint32_t scan_lim = d_minu(ctx.hot_act_cap, 128u);
        uint32_t h_cur = *ctx.hot_cursor;
        for (uint32_t k = 0; k < scan_lim && added_other < 6u; ++k) {
            uint32_t idx = (h_cur + ctx.hot_act_cap - 1u - (k % ctx.hot_act_cap)) % ctx.hot_act_cap;
            if (!d_try_lock_slot(ctx.hot_locks, idx)) continue;
            ActRecordV3S snap = ctx.hot_acts[idx];
            d_unlock_slot(ctx.hot_locks, idx);
            if (snap.pub_state != 1u || snap.act_key == KEY_NONE) continue;
            if (snap.traj_key == KEY_NONE || snap.traj_key == f.traj_key) continue;
            if (!d_geom_key_eq(snap.orig_geom_key, f.geom_key)) continue;
            if (d_seen_contains(seen_acts, n_seen_acts, snap.act_key)) continue;
            if (d_seen_contains(seen_other_parents, n_seen_pars, snap.parent_a)) continue;

            float cos_sim = d_vec_dot(f.z_head, snap.z_visit);
            if (cos_sim < 0.25f) continue;

            d_seen_insert(seen_acts, n_seen_acts, V3S_MAX_SEEN_ACTS, snap.act_key);
            d_seen_insert(seen_other_parents, n_seen_pars, V3S_MAX_SEEN_PARS, snap.parent_a);
            float w = 0.55f * cos_sim * (0.4f + snap.salience) * recall_gain;
            d_accumulate_factor(res, snap.vel_out, w, factor_idx++, ctx.ablation.shuffle_hist_factors);
            added_other++;
            res.other_traj_count++;
            d_stat_inc(&ctx.stats->other_traj_factors_used);
        }
    }

    // Source 5: Semantic-bucketed ColdSummaryV3S
    if (!ctx.ablation.disable_cold_hist) {
        uint32_t cbuckets[2] = { sem_b, sem_b ^ 1u };
        for (uint32_t bi = 0; bi < 2u; ++bi) {
            uint32_t base = cbuckets[bi] * S3_BUCKET_CAP;
            for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                uint32_t cslot = ctx.cold_bucket_idx[base + j];
                if (cslot == S3_INVALID_SLOT || cslot >= ctx.cold_cap) continue;
                if (!d_try_lock_slot(ctx.cold_locks, cslot)) continue;
                ColdSummaryV3S cs = ctx.cold_summaries[cslot];
                d_unlock_slot(ctx.cold_locks, cslot);
                if (cs.summary_key == KEY_NONE) continue;
                if (!d_geom_key_eq(cs.geom_key, f.geom_key)) continue;
                if (d_seen_contains(seen_acts, n_seen_acts, cs.rep_act_key)) continue;
                float cos_sim = d_vec_dot(f.z_head, cs.z_rep);
                if (cos_sim < 0.15f) continue;

                d_seen_insert(seen_acts, n_seen_acts, V3S_MAX_SEEN_ACTS, cs.rep_act_key);
                float w = 0.55f * cos_sim * (0.35f + cs.salience) * recall_gain;
                d_accumulate_factor(res, cs.vel_out_rep, w, factor_idx++, ctx.ablation.shuffle_hist_factors);
                res.cold_count++;
                d_stat_inc(&ctx.stats->cold_summary_hits);
            }
        }
    }

    if (res.total_weight > 1e-6f) {
        float inv = 1.0f / res.total_weight;
        #pragma unroll
        for (uint32_t d = 0; d < S3_DIM; ++d) res.weighted_vel[d] *= inv;
    }
    return res;
}

// Coarse 32D SRAM top-4 selection + Cross-tile LSH + Fine 256D cosine refinement
__device__ uint32_t d_resolve_candidate_coarse_to_fine(
    const V3SDeviceCtx& ctx,
    const float z_query[S3_DIM],
    const __half* z_fine_query,
    GeometryKey gk,
    float thresh_sq,
    uint32_t tile_id,
    const __half s_node_z[S3_TILE_NODES][S3_DIM],
    const uint32_t s_maturity[S3_TILE_NODES],
    const float s_planes[6][S3_DIM])
{
    uint32_t top_slot[4] = {S3_INVALID_SLOT, S3_INVALID_SLOT, S3_INVALID_SLOT, S3_INVALID_SLOT};
    float    top_d2[4]   = {1e30f, 1e30f, 1e30f, 1e30f};

    // Stage 1A: Intra-tile 256-node coarse 32D SRAM scan (zero HBM traffic for z_proto!)
    uint32_t tile_base = tile_id * S3_TILE_NODES;
    uint32_t tile_len  = (tile_base < ctx.num_nodes) ? d_minu(S3_TILE_NODES, ctx.num_nodes - tile_base) : 0u;
    for (uint32_t ln = 0; ln < tile_len; ++ln) {
        uint32_t mat = s_maturity[ln];
        if (mat != NODE_MATURE && mat != NODE_TENTATIVE) continue;
        float d2 = 0.0f;
        #pragma unroll
        for (uint32_t d = 0; d < S3_DIM; ++d) {
            float df = z_query[d] - __half2float(s_node_z[ln][d]);
            d2 += df * df;
        }
        if (d2 <= thresh_sq) {
            uint32_t gslot = tile_base + ln;
            if (d_geom_key_eq(ctx.nodes[gslot].geom_key, gk)) {
                d_consider_top4(top_slot, top_d2, gslot, d2, thresh_sq);
            }
        }
    }

    // Stage 1B: Cross-tile semantic LSH buckets (64 buckets x 16)
    uint32_t b = d_compute_sem_bucket(z_query, s_planes);
    uint32_t bcheck[3] = {b, b ^ 1u, b ^ 2u};
    for (uint32_t bi = 0; bi < 3u; ++bi) {
        uint32_t base = bcheck[bi] * S3_BUCKET_CAP;
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
            uint32_t s = ctx.sem_node_buckets[base + j];
            if (s == S3_INVALID_SLOT || s >= ctx.num_nodes) continue;
            const NodeV3S& nd = ctx.nodes[s];
            if (nd.maturity != NODE_MATURE && nd.maturity != NODE_TENTATIVE) continue;
            if (!d_geom_key_eq(nd.geom_key, gk)) continue;
            float d2 = d_vec_dist_sq(z_query, nd.z_proto);
            d_consider_top4(top_slot, top_d2, s, d2, thresh_sq);
        }
    }

    // Count valid shortlist candidates
    uint32_t n_cands = 0u;
    uint32_t best_coarse_slot = S3_INVALID_SLOT;
    float    best_coarse_d2   = 1e30f;
    for (int k = 0; k < 4; ++k) {
        if (top_slot[k] != S3_INVALID_SLOT) {
            ++n_cands;
            if (top_d2[k] < best_coarse_d2) {
                best_coarse_d2   = top_d2[k];
                best_coarse_slot = top_slot[k];
            }
        }
    }
    if (n_cands == 0u) return S3_INVALID_SLOT;
    if (n_cands == 1u || !ctx.use_fine_256 || !ctx.node_z_fine || !z_fine_query) {
        return best_coarse_slot;
    }

    // Stage 2: Fine Matryoshka-256D cosine refinement over top-4 candidates
    uint32_t best_slot = best_coarse_slot;
    float    best_score = -1e30f;
    for (int k = 0; k < 4; ++k) {
        uint32_t s = top_slot[k];
        if (s == S3_INVALID_SLOT) continue;
        float coarse_cos = 1.0f - 0.5f * top_d2[k];
        float fine_cos   = d_fine_cos_256(z_fine_query, ctx.node_z_fine + size_t(s) * S3_FINE_DIM);
        float score      = 0.35f * coarse_cos + 0.65f * fine_cos;
        if (score > best_score) {
            best_score = score;
            best_slot  = s;
        }
    }
    if (ctx.fine_refine_hits) {
        atomicAdd(ctx.fine_refine_hits, 1ULL);
    }
    return best_slot;
}

// ============================================================================
// Core GPU Kernels
// ============================================================================

// Single authoritative cross-wave dispatcher + immutable previous-wave head snapshotter (Design B)
__global__ void k_v3s_dispatch_frontiers(
    V3SDeviceCtx ctx,
    uint32_t buf_idx,
    uint64_t now_time,
    uint32_t force_step,
    uint32_t only_frontier)
{
    uint32_t f_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (f_idx >= ctx.num_frontiers) return;

    const FrontierV3S& f = ctx.frontiers[f_idx];
    bool is_live = (f.status == FRONTIER_ACTIVE || f.status == FRONTIER_WEAK || f.status == FRONTIER_RETRO);

    // Snapshot previous-wave immutable head for every frontier (immutable during k_v3s_tile_step!)
    if (ctx.head_snaps) {
        HeadSnapshotV3S snap{};
        if (is_live && f.head_ref.expected_key != KEY_NONE && f.traj_key != KEY_NONE) {
            snap.act_key    = f.head_ref.expected_key;
            snap.traj_key   = f.traj_key;
            snap.node_key   = f.cur_node_key;
            snap.geom_key   = f.geom_key;
            snap.local_time = f.local_time;
            snap.valid      = 1u;
            snap.sem_bucket = d_compute_sem_bucket(f.z_head, ctx.geom_meta->lsh_planes);
            d_vec_copy(snap.z_head, f.z_head);
            d_vec_copy(snap.vel_out, f.vel_cur);
            d_vec_copy(snap.ctx_carry, f.ctx_carry);
        } else {
            snap.valid = 0u;
        }
        ctx.head_snaps[f_idx] = snap;
    }

    if (only_frontier != 0xFFFFFFFFu && f_idx != only_frontier) return;
    if (!is_live) return;
    if (!force_step && now_time < f.next_ready_time) return;

    if (ctx.diag_eligible_unique) {
        atomicAdd(ctx.diag_eligible_unique, 1ULL);
    }

    uint32_t tile    = f.tile_id % ctx.num_tiles;
    uint32_t eff_cap = d_minu(ctx.mailbox_cap, V3S_TILE_Q_CAP);
    uint32_t pos     = atomicAdd(&ctx.mailbox_count[buf_idx][tile], 1u);
    if (pos < eff_cap) {
        ctx.mailbox_data[buf_idx][tile * ctx.mailbox_cap + pos] = f_idx;
    } else if (ctx.deferred_ready) {
        // Excess stays eligible with unchanged next_ready_time and increments deferred_ready
        atomicAdd(ctx.deferred_ready, 1ULL);
    }
}

// GPU-First B+D Tile Kernel: 256 nodes/tile in SMEM, 128 threads/tile
__global__ void k_v3s_tile_step(
    V3SDeviceCtx ctx,
    uint32_t in_buf,
    uint32_t /*out_buf*/,
    uint32_t steps_per_wave,
    uint64_t base_time,
    uint64_t corr_id_opt,
    uint32_t target_frontier,
    uint32_t force_step,
    uint32_t is_silence,
    uint32_t* out_last_pred_slot)
{
    __shared__ __half   s_node_z[S3_TILE_NODES][S3_DIM]; // 16 KB coarse 32D SRAM
    __shared__ uint32_t s_maturity[S3_TILE_NODES];       // 1 KB
    __shared__ uint32_t s_region[S3_TILE_NODES];         // 1 KB
    __shared__ uint32_t s_local_q[2][V3S_TILE_Q_CAP];    // 2 KB ping-pong frontier queue
    __shared__ uint32_t s_q_count[2];
    __shared__ float    s_planes[6][S3_DIM];             // 768 B LSH planes

    uint32_t tile_id   = blockIdx.x;
    uint32_t tid       = threadIdx.x;
    uint32_t tile_base = tile_id * S3_TILE_NODES;

    // 1. Collaboratively load tile SRAM (256 nodes across 128 threads = 2 nodes/thread)
    for (uint32_t ln = tid; ln < S3_TILE_NODES; ln += blockDim.x) {
        uint32_t gslot = tile_base + ln;
        if (gslot < ctx.num_nodes) {
            const NodeV3S& nd = ctx.nodes[gslot];
            s_maturity[ln] = nd.maturity;
            s_region[ln]   = nd.region_id;
            #pragma unroll
            for (uint32_t d = 0; d < S3_DIM; ++d) {
                s_node_z[ln][d] = __float2half(nd.z_proto[d]);
            }
        } else {
            s_maturity[ln] = NODE_EMPTY;
            s_region[ln]   = 0u;
            #pragma unroll
            for (uint32_t d = 0; d < S3_DIM; ++d) {
                s_node_z[ln][d] = __float2half(0.0f);
            }
        }
    }

    // Load 6x32 LSH planes into SMEM
    for (uint32_t idx = tid; idx < 6u * S3_DIM; idx += blockDim.x) {
        uint32_t k = idx / S3_DIM;
        uint32_t d = idx % S3_DIM;
        s_planes[k][d] = ctx.geom_meta->lsh_planes[k][d];
    }

    // Load incoming mailbox into ping-pong queue 0
    if (tid == 0u) {
        uint32_t cnt = ctx.mailbox_count[in_buf][tile_id];
        if (cnt > ctx.mailbox_cap) cnt = ctx.mailbox_cap;
        if (cnt > V3S_TILE_Q_CAP)  cnt = V3S_TILE_Q_CAP;
        s_q_count[0] = cnt;
        s_q_count[1] = 0u;
        ctx.mailbox_count[in_buf][tile_id] = 0u;
    }
    __syncthreads();

    uint32_t init_q = s_q_count[0];
    for (uint32_t i = tid; i < init_q; i += blockDim.x) {
        s_local_q[0][i] = ctx.mailbox_data[in_buf][tile_id * ctx.mailbox_cap + i];
    }
    __syncthreads();

    // 2. Execute steps_per_wave ping-pong sub-steps resident in SRAM
    for (uint32_t sub = 0u; sub < steps_per_wave; ++sub) {
        uint32_t cur_q = sub & 1u;
        uint32_t nxt_q = cur_q ^ 1u;
        uint32_t q_len = s_q_count[cur_q];
        if (q_len == 0u) break;

        if (tid == 0u) s_q_count[nxt_q] = 0u;
        __syncthreads();

        uint64_t now_time = base_time + static_cast<uint64_t>(sub);

        for (uint32_t qi = tid; qi < q_len; qi += blockDim.x) {
            uint32_t f_idx = s_local_q[cur_q][qi];
            if (f_idx >= ctx.num_frontiers) continue;
            FrontierV3S& f = ctx.frontiers[f_idx];
            if (f.status != FRONTIER_ACTIVE && f.status != FRONTIER_WEAK && f.status != FRONTIER_RETRO) {
                continue;
            }
            if (!force_step && now_time < f.next_ready_time) continue;
            if (sub == 0u && ctx.diag_processed_unique) {
                atomicAdd(ctx.diag_processed_unique, 1ULL);
            }

            // Validate head_ref cleanly (updates exact/summary/expired stats)
            ActRecordV3S head_rec{};
            bool has_head_rec = false;
            if (f.head_ref.expected_key != KEY_NONE) {
                ResolveStatus hst = d_resolve_hot_ref(ctx, f.head_ref, &head_rec, true);
                has_head_rec = (hst == RESOLVE_EXACT || hst == RESOLVE_SUMMARY);
            }

            uint32_t r_id = 0u;
            if (f.cur_node_slot < ctx.num_nodes) {
                if (f.cur_node_slot >= tile_base && f.cur_node_slot < tile_base + S3_TILE_NODES) {
                    r_id = s_region[f.cur_node_slot - tile_base] % S3_NUM_REGIONS;
                } else {
                    r_id = ctx.nodes[f.cur_node_slot].region_id % S3_NUM_REGIONS;
                }
            }
            const RegionParamsS3& reg = ctx.regions[r_id];
            const MicroProgramV3S& prog = ctx.progs[f.prog_id % S3_MAX_PROGS];
            if (prog.law_version > 1u || prog.prog_id >= 4u) {
                d_stat_inc(&ctx.stats->custom_prog_execs);
            }

            // Decode verified MicroProgramV3S bytecode into fast opcode bitmask
            uint32_t op_mask = 0u;
            uint32_t n_ops = d_minu(prog.instr_count, S3_MAX_PROG_LEN);
            for (uint32_t ic = 0u; ic < n_ops; ++ic) {
                uint8_t op = prog.code[ic].opcode;
                if (op == SMOP_HALT) break;
                if (op < 32u) op_mask |= (1u << op);
            }
            const bool op_gather  = (op_mask & (1u << SMOP_GATHER_HIST))  != 0u;
            const bool op_mod     = (op_mask & (1u << SMOP_MOD_APPLY))    != 0u;
            const bool op_predict = (op_mask & (1u << SMOP_PREDICT_CONT)) != 0u;
            const bool op_resolve = (op_mask & (1u << SMOP_RESOLVE_CAND)) != 0u;
            const bool op_emit    = (op_mask & (1u << SMOP_EMIT_ACT))     != 0u;
            const bool op_fork    = (op_mask & (1u << SMOP_FORK_WEAK))    != 0u;
            const bool op_morpho  = (op_mask & (1u << SMOP_MORPHO_CHECK)) != 0u;

            // Step A: 5-source causal history gather
            DeviceHistFactorResult hf{};
            if (op_gather) {
                hf = d_gather_hist_factors(ctx, f, f_idx, reg, s_planes);
            }

            // Step B: 6D modulation & decoupled native timing
            float tempo   = op_mod ? fmaxf(0.15f, reg.mod_vec[2]) : 1.0f;
            float eff_dt  = d_clampf(f.cadence_dt * prog.cadence_scale / tempo, 0.25f, 32.0f);
            f.phase_acc  += f.omega_phase * eff_dt;
            float dt_step = d_clampf(0.35f * eff_dt, 0.10f, 0.75f);

            // Directed edge prior from current node
            float edge_vel[S3_DIM];
            d_vec_zero(edge_vel);
            bool has_edge_prior = false;
            if (op_predict && f.cur_node_slot < ctx.num_nodes && ctx.nodes[f.cur_node_slot].maturity != NODE_EMPTY) {
                float best_w = 0.0f;
                for (uint32_t e = 0; e < S3_K_EDGES; ++e) {
                    const EdgeV3S& ed = ctx.nodes[f.cur_node_slot].edges[e];
                    if (ed.dst_key != KEY_NONE && ed.grounded_updates > 0u && ed.weight > best_w) {
                        best_w = ed.weight;
                        d_vec_copy(edge_vel, ed.delta_z);
                        has_edge_prior = true;
                    }
                }
            }

            // Step C & D: Continuous movement forecast z_hat_h1 and conditional 2-step rollout z_hat_h2
            float z_hat_h1[S3_DIM];
            float z_hat_h2[S3_DIM];
            if (op_predict) {
                float vel_h1[S3_DIM];
                #pragma unroll
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    vel_h1[d] = prog.vel_weight * f.vel_cur[d]
                              + prog.hist_weight * hf.weighted_vel[d]
                              + (has_edge_prior ? 0.20f * edge_vel[d] : 0.0f)
                              + 0.08f * f.ctx_carry[d];
                    z_hat_h1[d] = f.z_head[d] + dt_step * vel_h1[d];
                }
                d_vec_normalize(z_hat_h1);

                // Genuine conditional 2-step rollout z_hat_h2
                float vel_mid[S3_DIM], ctx_mid[S3_DIM], vel_hist_h2[S3_DIM];
                d_vec_zero(vel_hist_h2);
                #pragma unroll
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    vel_mid[d] = z_hat_h1[d] - f.z_head[d];
                    ctx_mid[d] = 0.75f * f.ctx_carry[d] + 0.25f * z_hat_h1[d];
                }
                d_vec_normalize(ctx_mid);

                uint32_t b_h1 = d_compute_sem_bucket(z_hat_h1, s_planes);
                float w_h2_sum = 0.0f;
                uint32_t b_h1_base = b_h1 * S3_BUCKET_CAP;
                for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                    uint32_t ns_h1 = ctx.sem_node_buckets[b_h1_base + j];
                    if (ns_h1 == S3_INVALID_SLOT || ns_h1 >= ctx.num_nodes) continue;
                    const NodeV3S& nd = ctx.nodes[ns_h1];
                    if (nd.maturity != NODE_MATURE && nd.maturity != NODE_TENTATIVE) continue;
                    if (!d_geom_key_eq(nd.geom_key, f.geom_key)) continue;
                    float sim = fmaxf(0.0f, d_vec_dot(z_hat_h1, nd.z_proto));
                    if (sim > 0.2f && nd.edges[0].dst_key != KEY_NONE) {
                        #pragma unroll
                        for (uint32_t d = 0; d < S3_DIM; ++d) vel_hist_h2[d] += sim * nd.edges[0].delta_z[d];
                        w_h2_sum += sim;
                    }
                }
                if (w_h2_sum > 1e-5f) {
                    float inv = 1.0f / w_h2_sum;
                    #pragma unroll
                    for (uint32_t d = 0; d < S3_DIM; ++d) vel_hist_h2[d] *= inv;
                }
                float phase_turn = 0.12f * sinf(f.phase_acc + 0.5f);
                #pragma unroll
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    float rot_d = z_hat_h1[(d + 1u) % S3_DIM] - z_hat_h1[(d + S3_DIM - 1u) % S3_DIM];
                    float v2 = prog.vel_weight * vel_mid[d]
                             + prog.hist_weight * vel_hist_h2[d]
                             + 0.10f * ctx_mid[d]
                             + phase_turn * rot_d;
                    z_hat_h2[d] = z_hat_h1[d] + dt_step * v2;
                }
                d_vec_normalize(z_hat_h2);
            } else {
                d_vec_copy(z_hat_h1, f.z_head);
                d_vec_copy(z_hat_h2, f.z_head);
            }

            // Uncertainty, env_likelihood != priority
            float uncertainty    = d_clampf(0.85f / (1.0f + hf.total_weight) + 0.30f * f.last_err, 0.05f, 1.0f);
            float env_likelihood = d_clampf(1.0f - 0.65f * uncertainty, 0.05f, 0.99f);
            float priority       = op_mod
                ? d_clampf(
                    f.energy * (0.45f + 0.55f * uncertainty) * reg.mod_vec[0] * (1.0f - 0.35f * reg.mod_vec[1])
                    + 0.30f * reg.mod_vec[5],
                    0.01f, 10.0f)
                : d_clampf(f.energy * (0.45f + 0.55f * uncertainty), 0.01f, 10.0f);

            // Step E1: Prepare PendingPredV3S BEFORE candidate resolution and BEFORE observation
            // (Finalized with immutable source_act_key + PendingSourceAnchor BEFORE PEND_COMMITTED!)
            uint64_t dt_ticks    = static_cast<uint64_t>(fmaxf(1.0f, roundf(eff_dt)));
            uint32_t p_slot      = op_predict ? d_alloc_pending_slot(ctx) : S3_INVALID_SLOT;
            PredKey committed_pred_key = KEY_NONE;
            PendingPredV3S pp{};
            if (p_slot != S3_INVALID_SLOT) {
                pp.pred_key          = d_alloc_logical_key(&ctx.key_counters->next_pred_seq,
                                                           ctx.key_counters->lineage_id,
                                                           ctx.key_counters->epoch);
                committed_pred_key   = pp.pred_key;
                uint64_t use_corr = 0ULL;
                if (corr_id_opt != 0ULL && (target_frontier == 0xFFFFFFFFu || target_frontier == f_idx)) {
                    use_corr = (target_frontier == f_idx) ? corr_id_opt : (corr_id_opt + static_cast<uint64_t>(f_idx));
                }
                pp.corr_id           = use_corr;
                pp.source_act_key    = f.head_ref.expected_key;
                pp.traj_key          = f.traj_key;
                pp.resolved_node_key = KEY_NONE;
                pp.geom_key          = f.geom_key;
                pp.commit_time       = now_time;
                pp.expected_time     = now_time + dt_ticks;
                pp.accept_window     = static_cast<uint32_t>(fmaxf(4.0f, roundf(eff_dt * 4.0f)));
                pp.horizon_steps       = 2u;
                pp.lifecycle           = PEND_WRITING;
                pp.committed           = 0u;
                pp.grounded            = 0u;
                pp.expired             = 0u;
                pp.prompt_profile_hash = ctx.geom_meta->prompt_profile_hash;
                pp.uncertainty         = uncertainty;
                pp.env_likelihood      = env_likelihood;
                pp.pred_err_l2         = 0.0f;
                d_vec_copy(pp.z_hat_h1, z_hat_h1);
                d_vec_copy(pp.z_hat_h2, z_hat_h2);
                d_vec_zero(pp.z_observed);
            }

            // Step F: Optional sparse candidate resolution (read-only lookup before publish so failed publish has zero side effects)
            const __half* f_fine = ctx.frontier_z_fine ? (ctx.frontier_z_fine + size_t(f_idx) * S3_FINE_DIM) : nullptr;
            uint32_t resolved_slot = S3_INVALID_SLOT;
            NodeKey resolved_key   = KEY_NONE;
            if (op_resolve) {
                resolved_slot = d_resolve_candidate_coarse_to_fine(
                    ctx, z_hat_h1, f_fine, f.geom_key, reg.unmatched_thresh_sq,
                    tile_id, s_node_z, s_maturity, s_planes);
                if (resolved_slot != S3_INVALID_SLOT) {
                    resolved_key = ctx.nodes[resolved_slot].node_key;
                }
            }

            // Step G: Causal 2-parent DAG convergence strictly from previous-wave d_head_snaps velocity contribution
            ActKey conv_parent_b = KEY_NONE;
            if (op_emit &&
                hf.contributing_other_act_key != KEY_NONE &&
                hf.contributing_other_act_key != f.head_ref.expected_key) {
                conv_parent_b = hf.contributing_other_act_key;
            }

            // Step H: Publish immutable ActRecordV3S (propagate safe evacuation failure without committing side effects!)
            HotRef new_ref = f.head_ref;
            ActRecordV3S emitted_rec{};
            if (op_emit) {
                emitted_rec.parent_a      = f.head_ref.expected_key;
                emitted_rec.parent_b      = conv_parent_b;
                emitted_rec.traj_key      = f.traj_key;
                emitted_rec.orig_node_key = (resolved_slot != S3_INVALID_SLOT) ? resolved_key : f.cur_node_key;
                emitted_rec.orig_geom_key = f.geom_key;
                emitted_rec.pred_key      = committed_pred_key;
                emitted_rec.evid_key      = KEY_NONE;
                emitted_rec.local_time    = now_time;
                emitted_rec.provenance    = PROV_IMAGINED
                                          | (f.status == FRONTIER_WEAK ? PROV_WEAK_BRANCH : 0u)
                                          | (f.status == FRONTIER_RETRO ? PROV_RETRO_BRANCH : 0u)
                                          | (resolved_key == KEY_NONE ? PROV_UNMATCHED_GAP : 0u)
                                          | (conv_parent_b != KEY_NONE ? PROV_CONVERGENCE : 0u);
                emitted_rec.salience      = d_clampf(0.30f + 0.45f * uncertainty + (op_mod ? 0.20f * reg.mod_vec[5] : 0.0f), 0.05f, 1.0f);
                emitted_rec.energy_snap   = f.energy;
                d_vec_copy(emitted_rec.z_visit, z_hat_h1);
                d_vec_copy(emitted_rec.vel_in, f.vel_cur);
                #pragma unroll
                for (uint32_t d = 0; d < S3_DIM; ++d) emitted_rec.vel_out[d] = z_hat_h1[d] - f.z_head[d];
                d_vec_copy(emitted_rec.ctx_carry, f.ctx_carry);
                for (uint32_t m = 0; m < S3_D_MOD; ++m) emitted_rec.m_snap[m] = reg.mod_vec[m];

                if (!d_publish_activation(ctx, emitted_rec, true, s_planes, &new_ref)) {
                    // Safe evacuation failure: abort transition cleanly without committing side effects!
                    if (p_slot != S3_INVALID_SLOT) {
                        atomicExch(&ctx.pending_preds[p_slot].lifecycle, PEND_FREE);
                    }
                    continue;
                }
                if (ctx.endogenous_imagined_acts && (emitted_rec.provenance & PROV_IMAGINED) != 0u) {
                    atomicAdd(ctx.endogenous_imagined_acts, 1ULL);
                }
                if (conv_parent_b != KEY_NONE) {
                    d_stat_inc(&ctx.stats->convergences_created);
                }
            }

            // Commit candidate resolution / morphogenesis side effects after publish succeeded
            if (op_resolve) {
                if (resolved_slot != S3_INVALID_SLOT) {
                    atomicAdd(&ctx.nodes[resolved_slot].visit_count, 1u);
                    uint32_t hits = atomicAdd(&ctx.nodes[resolved_slot].useful_hits, 1u) + 1u;
                    if (op_morpho && hits >= 3u) {
                        if (atomicCAS(&ctx.nodes[resolved_slot].maturity, NODE_TENTATIVE, NODE_MATURE) == NODE_TENTATIVE) {
                            d_stat_inc(&ctx.stats->nodes_matured);
                        }
                    }
                } else {
                    d_stat_inc(&ctx.stats->unmatched_predictions);
                    if (op_morpho) {
                        uint32_t sprouted = d_sprout_tentative_node(ctx, z_hat_h1, f_fine, f.geom_key, r_id, s_planes);
                        if (sprouted != S3_INVALID_SLOT) {
                            resolved_slot = sprouted;
                        }
                    }
                }
            }
            if (op_emit && resolved_slot != S3_INVALID_SLOT) {
                d_insert_node_hist_ref(ctx, resolved_slot, new_ref, emitted_rec.provenance, emitted_rec.salience, now_time);
            }

            // Step E2: Finalize source_act_key & PendingSourceAnchor, THEN publish PEND_COMMITTED (never mutate after!)
            if (p_slot != S3_INVALID_SLOT) {
                ActKey final_src_key = op_emit ? new_ref.expected_key : f.head_ref.expected_key;
                pp.source_act_key    = final_src_key;
                pp.resolved_node_key = resolved_key;
                if (ctx.pending_anchors) {
                    PendingSourceAnchor pa{};
                    pa.act_key = final_src_key;
                    if (op_emit) {
                        pa.orig_node_key = emitted_rec.orig_node_key;
                        pa.orig_geom_key = emitted_rec.orig_geom_key;
                        pa.local_time    = emitted_rec.local_time;
                        pa.provenance    = emitted_rec.provenance;
                        d_vec_copy(pa.z_visit, emitted_rec.z_visit);
                        d_vec_copy(pa.vel_out, emitted_rec.vel_out);
                        for (uint32_t m = 0; m < S3_D_MOD; ++m) pa.m_snap[m] = emitted_rec.m_snap[m];
                        pa.valid = (final_src_key != KEY_NONE) ? 1u : 0u;
                    } else if (has_head_rec) {
                        pa.orig_node_key = head_rec.orig_node_key;
                        pa.orig_geom_key = head_rec.orig_geom_key;
                        pa.local_time    = head_rec.local_time;
                        pa.provenance    = head_rec.provenance;
                        d_vec_copy(pa.z_visit, head_rec.z_visit);
                        d_vec_copy(pa.vel_out, head_rec.vel_out);
                        for (uint32_t m = 0; m < S3_D_MOD; ++m) pa.m_snap[m] = head_rec.m_snap[m];
                        pa.valid = (final_src_key != KEY_NONE) ? 1u : 0u;
                    } else {
                        pa.orig_node_key = f.cur_node_key;
                        pa.orig_geom_key = f.geom_key;
                        pa.local_time    = now_time;
                        pa.provenance    = PROV_IMAGINED;
                        d_vec_copy(pa.z_visit, f.z_head);
                        d_vec_copy(pa.vel_out, f.vel_cur);
                        for (uint32_t m = 0; m < S3_D_MOD; ++m) pa.m_snap[m] = reg.mod_vec[m];
                        pa.valid = (final_src_key != KEY_NONE) ? 1u : 0u;
                    }
                    ctx.pending_anchors[p_slot] = pa;
                }
                ctx.pending_preds[p_slot] = pp;
                __threadfence();
                ctx.pending_preds[p_slot].committed = 1u;
                __threadfence();
                atomicExch(&ctx.pending_preds[p_slot].lifecycle, PEND_COMMITTED);
                __threadfence();
                d_stat_inc(&ctx.stats->predictions_committed);

                if (out_last_pred_slot && (target_frontier == 0xFFFFFFFFu || target_frontier == f_idx)) {
                    atomicExch(out_last_pred_slot, p_slot);
                }
            }

            // Step I: Advance frontier state & independent clock
            #pragma unroll
            for (uint32_t d = 0; d < S3_DIM; ++d) {
                f.vel_cur[d]   = z_hat_h1[d] - f.z_head[d];
                f.ctx_carry[d] = 0.80f * f.ctx_carry[d] + 0.20f * z_hat_h1[d];
            }
            d_vec_normalize(f.ctx_carry);
            d_vec_copy(f.z_head, z_hat_h1);
            f.head_ref       = new_ref;
            f.uncertainty    = uncertainty;
            f.env_likelihood = env_likelihood;
            f.priority       = priority;

            uint32_t new_tile = f.tile_id;
            if (resolved_slot != S3_INVALID_SLOT) {
                f.cur_node_slot = resolved_slot;
                f.cur_node_key  = ctx.nodes[resolved_slot].node_key;
                new_tile        = ctx.nodes[resolved_slot].tile_id % ctx.num_tiles;
                f.tile_id       = new_tile;
                // Track Matryoshka-256 fine geometry along frontier movement (0.75 frontier + 0.25 node, renorm)
                if (ctx.frontier_z_fine && ctx.node_z_fine) {
                    __half* dst_f = ctx.frontier_z_fine + size_t(f_idx) * S3_FINE_DIM;
                    const __half* src_n = ctx.node_z_fine + size_t(resolved_slot) * S3_FINE_DIM;
                    float n2 = 0.0f;
                    for (uint32_t d = 0; d < S3_FINE_DIM; ++d) {
                        float v = 0.75f * __half2float(dst_f[d]) + 0.25f * __half2float(src_n[d]);
                        n2 += v * v;
                    }
                    if (n2 > 1e-12f) {
                        float inv = rsqrtf(n2);
                        for (uint32_t d = 0; d < S3_FINE_DIM; ++d) {
                            float v = 0.75f * __half2float(dst_f[d]) + 0.25f * __half2float(src_n[d]);
                            dst_f[d] = __float2half(v * inv);
                        }
                    }
                }
            }
            f.steps_done++;
            f.local_time      = now_time;
            f.next_ready_time = now_time + dt_ticks;
            f.energy          = fmaxf(0.0f, f.energy - 0.04f);

            if (f.status == FRONTIER_WEAK) {
                if (f.energy < 0.05f) {
                    f.status = FRONTIER_EXPIRED;
                    d_stat_inc(&ctx.stats->weak_branches_expired);
                } else if (f.priority > 1.35f && f.env_likelihood > 0.65f) {
                    f.status = FRONTIER_ACTIVE;
                    d_stat_inc(&ctx.stats->weak_branches_promoted);
                }
            } else if (f.energy < 0.05f) {
                f.status = FRONTIER_QUIESCENT;
            }

            // Weak branch fork (independent 2.5x slower cadence)
            if (op_fork && f.status == FRONTIER_ACTIVE && f.branch_budget > 0u &&
                (reg.freeze_mask & FREEZE_FORK) == 0u &&
                (uncertainty + (op_mod ? 0.35f * reg.mod_vec[4] : 0.0f)) > prog.fork_thresh) {
                float alt_vel[S3_DIM];
                uint32_t seed = f_idx * 7919u + f.steps_done * 104729u + uint32_t(now_time);
                #pragma unroll
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    alt_vel[d] = f.vel_cur[(d + 1u) % S3_DIM] * 0.6f + 0.1f * d_signed_rand(seed + d * 31u);
                }
                uint32_t wf = d_spawn_frontier(
                    ctx, FRONTIER_WEAK, f.cur_node_slot, f.z_head, alt_vel, f.ctx_carry,
                    f_fine, now_time + 1ULL, f.head_ref, 2.5f);
                if (wf != S3_INVALID_SLOT) {
                    f.branch_budget--;
                    d_stat_inc(&ctx.stats->weak_branches_spawned);
                }
            }

            if (!d_vec_is_finite(f.z_head) || !d_vec_is_finite(z_hat_h2)) {
                atomicExch(&ctx.stats->finite_ok, 0u);
            }
            d_stat_inc(&ctx.stats->useful_transitions);
            if (is_silence) {
                d_stat_inc(&ctx.stats->silence_transitions);
            }
            atomicMax(ctx.world_cursor, static_cast<unsigned long long>(now_time));

            // Route frontier: cross-tile handled by next wave's single authoritative dispatcher;
            // intra-tile continues ping-pong within the current wave
            if (f.status == FRONTIER_ACTIVE || f.status == FRONTIER_WEAK || f.status == FRONTIER_RETRO) {
                if (new_tile != tile_id) {
                    d_stat_inc(&ctx.stats->cross_tile_msgs);
                } else if (sub + 1u < steps_per_wave) {
                    uint64_t next_t = now_time + 1ULL;
                    if (force_step || next_t >= f.next_ready_time) {
                        uint32_t lpos = atomicAdd(&s_q_count[nxt_q], 1u);
                        if (lpos < V3S_TILE_Q_CAP) {
                            s_local_q[nxt_q][lpos] = f_idx;
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Refresh tile SMEM maturity/z_proto if more sub-steps remain
        if (sub + 1u < steps_per_wave && s_q_count[nxt_q] > 0u) {
            for (uint32_t ln = tid; ln < S3_TILE_NODES; ln += blockDim.x) {
                uint32_t gslot = tile_base + ln;
                if (gslot < ctx.num_nodes) {
                    uint32_t m = ctx.nodes[gslot].maturity;
                    if (m != s_maturity[ln]) {
                        s_maturity[ln] = m;
                        #pragma unroll
                        for (uint32_t d = 0; d < S3_DIM; ++d) {
                            s_node_z[ln][d] = __float2half(ctx.nodes[gslot].z_proto[d]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// One-shot delayed grounding & sensory ingress kernel (NO CPU cognitive fallback)
__global__ void k_v3s_ingest_organ_packets(
    V3SDeviceCtx ctx,
    const OrganPacketV3S* packets,
    uint32_t count)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    const OrganPacketV3S& pkt = packets[tid];
    const GeometrySpaceMeta& gm = *ctx.geom_meta;

    // Enforce geometry space match, prompt_profile_hash match, reject unbridged/foreign organ spaces, and reject non-finite payloads
    if (!d_geom_key_eq(pkt.geom_key, gm.key) ||
        pkt.needs_learned_bridge != 0u ||
        (pkt.organ_space_key.space_id != 0u && !d_geom_key_eq(pkt.organ_space_key, gm.key)) ||
        (pkt.prompt_profile_hash != 0u && gm.prompt_profile_hash != 0u &&
         pkt.prompt_profile_hash != gm.prompt_profile_hash) ||
        !d_vec_is_finite(pkt.z_vec) ||
        !d_vec_is_finite(pkt.vel_obs)) {
        if (pkt.direction == 1u) d_stat_inc(&ctx.stats->evid_rejected_wrong);
        return;
    }

    if (pkt.direction == 0u) {
        // SENSORY_IN: perturb existing frontier or spawn new active frontier honoring tau_sens
        uint32_t f_idx = S3_INVALID_SLOT;
        if (pkt.origin_traj_key != KEY_NONE) {
            for (uint32_t i = 0; i < ctx.num_frontiers; ++i) {
                if (ctx.frontiers[i].traj_key == pkt.origin_traj_key &&
                    ctx.frontiers[i].status != FRONTIER_EMPTY) {
                    f_idx = i;
                    break;
                }
            }
        }

        float z_in[S3_DIM];
        d_vec_copy(z_in, pkt.z_vec);
        d_vec_normalize(z_in);

        // Fast semantic LSH lookup for nearest node
        uint32_t near_slot = S3_INVALID_SLOT;
        float best_d2 = ctx.regions[0].unmatched_thresh_sq;
        uint32_t b = d_compute_sem_bucket(z_in, gm.lsh_planes);
        uint32_t bcheck[3] = {b, b ^ 1u, b ^ 2u};
        for (uint32_t bi = 0; bi < 3u; ++bi) {
            uint32_t base = bcheck[bi] * S3_BUCKET_CAP;
            for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                uint32_t s = ctx.sem_node_buckets[base + j];
                if (s == S3_INVALID_SLOT || s >= ctx.num_nodes) continue;
                const NodeV3S& nd = ctx.nodes[s];
                if (nd.maturity != NODE_MATURE && nd.maturity != NODE_TENTATIVE) continue;
                if (!d_geom_key_eq(nd.geom_key, pkt.geom_key)) continue;
                float d2 = d_vec_dist_sq(z_in, nd.z_proto);
                if (d2 <= best_d2) { best_d2 = d2; near_slot = s; }
            }
        }

        if (f_idx != S3_INVALID_SLOT) {
            FrontierV3S& f = ctx.frontiers[f_idx];
            float alpha = d_clampf(1.0f / (1.0f + fmaxf(0.01f, f.tau_sens)), 0.05f, 0.98f);
            #pragma unroll
            for (uint32_t d = 0; d < S3_DIM; ++d) {
                f.z_head[d]  = (1.0f - alpha) * f.z_head[d] + alpha * z_in[d];
                f.vel_cur[d] = (1.0f - alpha) * f.vel_cur[d] + alpha * pkt.vel_obs[d];
            }
            d_vec_normalize(f.z_head);
            f.energy = fminf(1.0f, f.energy + 0.45f);
            if (f.status == FRONTIER_QUIESCENT) f.status = FRONTIER_ACTIVE;
            if (pkt.obs_time < f.next_ready_time) f.next_ready_time = pkt.obs_time;
        } else {
            f_idx = d_spawn_frontier(ctx, FRONTIER_ACTIVE, near_slot, z_in, pkt.vel_obs,
                                     z_in, nullptr, pkt.obs_time,
                                     HotRef{S3_INVALID_SLOT, 0u, KEY_NONE}, 1.0f);
            if (f_idx == S3_INVALID_SLOT) return;
        }

        ActRecordV3S srec{};
        srec.parent_a      = ctx.frontiers[f_idx].head_ref.expected_key;
        srec.traj_key      = ctx.frontiers[f_idx].traj_key;
        srec.orig_node_key = (near_slot != S3_INVALID_SLOT) ? ctx.nodes[near_slot].node_key : KEY_NONE;
        srec.orig_geom_key = pkt.geom_key;
        srec.local_time    = pkt.obs_time;
        srec.provenance    = PROV_OBSERVED | (pkt.is_rare_exception ? PROV_PINNED_RARE : 0u);
        srec.salience      = pkt.is_rare_exception ? 0.98f : 0.65f;
        srec.energy_snap   = ctx.frontiers[f_idx].energy;
        d_vec_copy(srec.z_visit, ctx.frontiers[f_idx].z_head);
        d_vec_copy(srec.vel_in, pkt.vel_obs);
        d_vec_copy(srec.vel_out, pkt.vel_obs);
        d_vec_copy(srec.ctx_carry, ctx.frontiers[f_idx].ctx_carry);

        HotRef sref{};
        if (d_publish_activation(ctx, srec, true, gm.lsh_planes, &sref)) {
            ctx.frontiers[f_idx].head_ref = sref;
            if (near_slot != S3_INVALID_SLOT) {
                d_insert_node_hist_ref(ctx, near_slot, sref, srec.provenance, srec.salience, pkt.obs_time);
            }
        }
        atomicMax(ctx.world_cursor, static_cast<unsigned long long>(pkt.obs_time));
        return;
    }

    if (pkt.direction == 1u) {
        // GROUNDING_IN: exact (target_pred_key, target_horizon) or unambiguous legacy corr_id;
        // single atomic PendingLifecycle state machine (100% mutually exclusive claim/expiry)
        uint32_t req_h = (pkt.target_horizon == 0u) ? 1u : pkt.target_horizon;
        if (req_h != 1u && req_h != 2u) {
            d_stat_inc(&ctx.stats->evid_rejected_wrong);
            return;
        }

        uint32_t match_idx = S3_INVALID_SLOT;
        if (pkt.target_pred_key != KEY_NONE) {
            for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
                uint32_t lc = atomicAdd(&ctx.pending_preds[i].lifecycle, 0u);
                if (lc >= PEND_COMMITTED && ctx.pending_preds[i].pred_key == pkt.target_pred_key) {
                    match_idx = i;
                    break;
                }
            }
            if (match_idx == S3_INVALID_SLOT) {
                d_stat_inc(&ctx.stats->evid_rejected_wrong);
                return;
            }
        } else {
            if (pkt.corr_id == 0ULL) {
                d_stat_inc(&ctx.stats->evid_rejected_wrong);
                return;
            }
            uint32_t committed_matches = 0u;
            uint32_t committed_idx     = S3_INVALID_SLOT;
            uint32_t grounded_idx      = S3_INVALID_SLOT;
            uint32_t expired_idx       = S3_INVALID_SLOT;
            for (uint32_t i = 0; i < S3_MAX_PENDING; ++i) {
                uint32_t lc = atomicAdd(&ctx.pending_preds[i].lifecycle, 0u);
                if (lc < PEND_COMMITTED) continue;
                if (ctx.pending_preds[i].corr_id != pkt.corr_id) continue;
                if (lc == PEND_COMMITTED) {
                    committed_matches++;
                    committed_idx = i;
                } else if (lc == PEND_CLAIMED || lc == PEND_GROUNDED) {
                    if (grounded_idx == S3_INVALID_SLOT) grounded_idx = i;
                } else if (lc == PEND_EXPIRED) {
                    if (expired_idx == S3_INVALID_SLOT) expired_idx = i;
                }
            }
            if (committed_matches > 1u) {
                // Ambiguous legacy corr_id shared by >1 active PEND_COMMITTED entries -> reject!
                d_stat_inc(&ctx.stats->evid_rejected_wrong);
                return;
            } else if (committed_matches == 1u) {
                match_idx = committed_idx;
            } else if (grounded_idx != S3_INVALID_SLOT) {
                d_stat_inc(&ctx.stats->evid_rejected_dup);
                return;
            } else if (expired_idx != S3_INVALID_SLOT) {
                d_stat_inc(&ctx.stats->evid_rejected_expired);
                return;
            } else {
                d_stat_inc(&ctx.stats->evid_rejected_wrong);
                return;
            }
        }

        PendingPredV3S& p = ctx.pending_preds[match_idx];
        // Validate horizon against committed prediction and prompt profile hash
        if (req_h > p.horizon_steps ||
            (pkt.prompt_profile_hash != 0u && p.prompt_profile_hash != 0u &&
             pkt.prompt_profile_hash != p.prompt_profile_hash)) {
            d_stat_inc(&ctx.stats->evid_rejected_wrong);
            return;
        }
        uint32_t cur_lc = atomicAdd(&p.lifecycle, 0u);
        if (cur_lc == PEND_CLAIMED || cur_lc == PEND_GROUNDED) {
            d_stat_inc(&ctx.stats->evid_rejected_dup);
            return;
        }
        if (cur_lc == PEND_EXPIRED) {
            d_stat_inc(&ctx.stats->evid_rejected_expired);
            return;
        }
        // Check expiry window
        int64_t dt_obs = static_cast<int64_t>(pkt.obs_time) - static_cast<int64_t>(p.expected_time);
        if (d_abs64(dt_obs) > static_cast<int64_t>(p.accept_window)) {
            if (atomicCAS(&p.lifecycle, PEND_COMMITTED, PEND_EXPIRED) == PEND_COMMITTED) {
                p.expired = 1u;
                __threadfence();
            }
            d_stat_inc(&ctx.stats->evid_rejected_expired);
            return;
        }
        // Single atomic mutually exclusive claim (PEND_COMMITTED -> PEND_CLAIMED)
        uint32_t prev_lc = atomicCAS(&p.lifecycle, PEND_COMMITTED, PEND_CLAIMED);
        if (prev_lc != PEND_COMMITTED) {
            if (prev_lc == PEND_EXPIRED) d_stat_inc(&ctx.stats->evid_rejected_expired);
            else d_stat_inc(&ctx.stats->evid_rejected_dup);
            return;
        }

        // Write immutable observed vector and compute error against requested horizon
        float z_obs[S3_DIM];
        d_vec_copy(z_obs, pkt.z_vec);
        d_vec_normalize(z_obs);
        d_vec_copy(p.z_observed, z_obs);
        const float* target_hat = (req_h == 2u) ? p.z_hat_h2 : p.z_hat_h1;
        p.pred_err_l2 = d_vec_dist(target_hat, p.z_observed);
        p.grounded = 1u;
        __threadfence();
        atomicExch(&p.lifecycle, PEND_GROUNDED);
        __threadfence();

        EvidKey evid_key = d_alloc_logical_key(&ctx.key_counters->next_evid_seq,
                                               ctx.key_counters->lineage_id,
                                               ctx.key_counters->epoch);
        d_stat_inc(&ctx.stats->outcomes_grounded);

        // Publish immutable grounded observation record
        ActRecordV3S grec{};
        grec.parent_a      = p.source_act_key;
        grec.traj_key      = p.traj_key;
        grec.orig_node_key = p.resolved_node_key;
        grec.orig_geom_key = p.geom_key;
        grec.pred_key      = p.pred_key;
        grec.evid_key      = evid_key;
        grec.local_time    = pkt.obs_time;
        grec.provenance    = PROV_OBSERVED | PROV_GROUNDED | (pkt.is_rare_exception ? PROV_PINNED_RARE : 0u);
        grec.salience      = d_clampf(0.55f + 0.40f * p.pred_err_l2, 0.50f, 1.0f);
        d_vec_copy(grec.z_visit, z_obs);
        d_vec_copy(grec.vel_out, pkt.vel_obs);
        d_vec_copy(grec.ctx_carry, z_obs);
        HotRef gref{};
        bool g_pub_ok = d_publish_activation(ctx, grec, true, gm.lsh_planes, &gref);

        // Evidence-bound plasticity (honoring FreezeMask!)
        uint32_t nslot = d_find_node_by_key(ctx, p.resolved_node_key);
        uint32_t r_id  = (nslot != S3_INVALID_SLOT) ? (ctx.nodes[nslot].region_id % S3_NUM_REGIONS) : 0u;
        const RegionParamsS3& reg = ctx.regions[r_id];
        const MicroProgramV3S& prog = ctx.progs[reg.default_prog_id % S3_MAX_PROGS];
        float eff_lr = reg.plasticity_lr * reg.mod_vec[3] * prog.lr_mult;

        if (nslot != S3_INVALID_SLOT) {
            if (g_pub_ok) {
                d_insert_node_hist_ref(ctx, nslot, gref, grec.provenance, grec.salience, pkt.obs_time);
            }
            if (eff_lr > 0.0f &&
                ((reg.freeze_mask & FREEZE_GEOM) == 0u || (reg.freeze_mask & FREEZE_EDGES) == 0u) &&
                d_try_lock_node(ctx.node_locks, nslot)) {
                NodeV3S& nd = ctx.nodes[nslot];
                if ((reg.freeze_mask & FREEZE_GEOM) == 0u) {
                    #pragma unroll
                    for (uint32_t d = 0; d < S3_DIM; ++d) {
                        nd.z_proto[d] += eff_lr * (z_obs[d] - nd.z_proto[d]);
                    }
                    d_vec_normalize(nd.z_proto);
                    d_index_node_semantic(ctx, nslot, gm.lsh_planes);
                }
                if ((reg.freeze_mask & FREEZE_EDGES) == 0u) {
                    EdgeV3S& ed = nd.edges[0];
                    if (ed.dst_key == KEY_NONE) ed.dst_key = nd.node_key;
                    #pragma unroll
                    for (uint32_t d = 0; d < S3_DIM; ++d) {
                        float target_dz = z_obs[d] - nd.z_proto[d];
                        ed.delta_z[d] += eff_lr * (target_dz - ed.delta_z[d]);
                    }
                    atomicAdd(&ed.grounded_updates, 1u);
                    ed.weight = d_clampf(ed.weight + 0.05f, 0.05f, 2.0f);
                }
                d_unlock_node(ctx.node_locks, nslot);
            }
        }

        // Update originating frontier's last_err & spawn read-only FRONTIER_RETRO on contradiction
        uint32_t f_prog_id = reg.default_prog_id;
        for (uint32_t i = 0; i < ctx.num_frontiers; ++i) {
            if (ctx.frontiers[i].traj_key == p.traj_key) {
                ctx.frontiers[i].last_err = p.pred_err_l2;
                f_prog_id = ctx.frontiers[i].prog_id;
                break;
            }
        }
        const MicroProgramV3S& fprog = ctx.progs[f_prog_id % S3_MAX_PROGS];
        if (p.pred_err_l2 > fprog.retro_thresh) {
            ActRecordV3S anc{};
            uint32_t anc_hot_slot = S3_INVALID_SLOT;
            ResolveStatus st = d_resolve_act_key(ctx, p.source_act_key, &anc, &anc_hot_slot, true);
            if (st == RESOLVE_EXACT || st == RESOLVE_SUMMARY) {
                float retro_vel[S3_DIM];
                #pragma unroll
                for (uint32_t d = 0; d < S3_DIM; ++d) retro_vel[d] = z_obs[d] - anc.z_visit[d];
                uint32_t anc_nslot = d_find_node_by_key(ctx, anc.orig_node_key);
                HotRef anc_ref{anc_hot_slot, (anc_hot_slot != S3_INVALID_SLOT) ? anc.gen : 0u, anc.act_key};
                uint32_t rf = d_spawn_frontier(
                    ctx, FRONTIER_RETRO, anc_nslot, anc.z_visit, retro_vel,
                    anc.ctx_carry, nullptr, pkt.obs_time + 1ULL, anc_ref, 1.25f);
                if (rf != S3_INVALID_SLOT) {
                    d_stat_inc(&ctx.stats->retro_branches_created);
                }
            } else {
                d_stat_inc(&ctx.stats->retro_expired_misses);
            }
        }

        atomicMax(ctx.world_cursor, static_cast<unsigned long long>(pkt.obs_time));
    }
}

__global__ void k_v3s_expire_pending(V3SDeviceCtx ctx, uint64_t now_time) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S3_MAX_PENDING) return;
    PendingPredV3S& p = ctx.pending_preds[i];
    if (atomicAdd(&p.lifecycle, 0u) == PEND_COMMITTED) {
        if (now_time > p.expected_time + static_cast<uint64_t>(p.accept_window)) {
            if (atomicCAS(&p.lifecycle, PEND_COMMITTED, PEND_EXPIRED) == PEND_COMMITTED) {
                p.expired = 1u;
                __threadfence();
            }
        }
    }
}

__global__ void k_v3s_apply_control_delta(
    V3SDeviceCtx ctx,
    ControlDeltaV3S d,
    uint32_t* out_accepted)
{
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t accepted = 0u;

    uint32_t r_begin = (d.target_region == 0xFFFFFFFFu) ? 0u : d.target_region;
    uint32_t r_end   = (d.target_region == 0xFFFFFFFFu) ? S3_NUM_REGIONS
                     : ((d.target_region < S3_NUM_REGIONS) ? (d.target_region + 1u) : 0u);

    switch (d.op) {
        case SCTRL_SET_MODULATION:
            for (uint32_t r = r_begin; r < r_end; ++r) {
                for (uint32_t m = 0; m < S3_D_MOD; ++m) {
                    if (isfinite(d.values[m])) {
                        ctx.regions[r].mod_vec[m] = d_clampf(d.values[m], 0.0f, 8.0f);
                    }
                }
            }
            accepted = 1u;
            break;

        case SCTRL_SET_FREEZE:
            for (uint32_t r = r_begin; r < r_end; ++r) {
                ctx.regions[r].freeze_mask = d.mask_or_flag;
            }
            accepted = 1u;
            break;

        case SCTRL_SWAP_PROGRAM:
            if (d.target_region < S3_NUM_REGIONS &&
                (ctx.regions[d.target_region].freeze_mask & FREEZE_LAWS) != 0u) {
                d_stat_inc(&ctx.stats->invalid_prog_rejected);
                accepted = 0u;
                break;
            }
            if (!d_verify_microprogram_s3(d.custom_prog)) {
                d_stat_inc(&ctx.stats->invalid_prog_rejected);
                accepted = 0u;
                break;
            }
            {
                MicroProgramV3S vp = d.custom_prog;
                vp.program_hash = d_hash_program_s3(vp);
                ctx.progs[vp.prog_id] = vp;
                atomicMax(&ctx.stats->law_version, vp.law_version);
                for (uint32_t r = r_begin; r < r_end; ++r) {
                    if ((ctx.regions[r].freeze_mask & FREEZE_LAWS) == 0u) {
                        ctx.regions[r].default_prog_id = vp.prog_id;
                        ctx.regions[r].law_version     = vp.law_version;
                    }
                }
                for (uint32_t i = 0; i < ctx.num_frontiers; ++i) {
                    if (ctx.frontiers[i].status == FRONTIER_EMPTY) continue;
                    uint32_t fr = (ctx.frontiers[i].cur_node_slot < ctx.num_nodes)
                                ? (ctx.nodes[ctx.frontiers[i].cur_node_slot].region_id % S3_NUM_REGIONS) : 0u;
                    if (d.target_region == 0xFFFFFFFFu || fr == d.target_region) {
                        ctx.frontiers[i].prog_id = vp.prog_id;
                    }
                }
                accepted = 1u;
            }
            break;

        case SCTRL_SET_REGION_LAW:
            if (d.target_prog >= S3_MAX_PROGS || !d_verify_microprogram_s3(ctx.progs[d.target_prog])) {
                d_stat_inc(&ctx.stats->invalid_prog_rejected);
                accepted = 0u;
                break;
            }
            for (uint32_t r = r_begin; r < r_end; ++r) {
                if ((ctx.regions[r].freeze_mask & FREEZE_LAWS) == 0u) {
                    ctx.regions[r].default_prog_id = d.target_prog;
                }
            }
            accepted = 1u;
            break;

        case SCTRL_SET_TIMING:
            for (uint32_t r = r_begin; r < r_end; ++r) {
                if (d.values[0] > 0.0f && isfinite(d.values[0])) ctx.regions[r].cadence_dt  = d.values[0];
                if (d.values[1] > 0.0f && isfinite(d.values[1])) ctx.regions[r].tau_sens    = d.values[1];
                if (d.values[2] > 0.0f && isfinite(d.values[2])) ctx.regions[r].omega_phase = d.values[2];
            }
            for (uint32_t i = 0; i < ctx.num_frontiers; ++i) {
                if (ctx.frontiers[i].status == FRONTIER_EMPTY) continue;
                uint32_t fr = (ctx.frontiers[i].cur_node_slot < ctx.num_nodes)
                            ? (ctx.nodes[ctx.frontiers[i].cur_node_slot].region_id % S3_NUM_REGIONS) : 0u;
                if (d.target_region == 0xFFFFFFFFu || fr == d.target_region) {
                    if (d.values[0] > 0.0f && isfinite(d.values[0])) ctx.frontiers[i].cadence_dt  = d.values[0];
                    if (d.values[1] > 0.0f && isfinite(d.values[1])) ctx.frontiers[i].tau_sens    = d.values[1];
                    if (d.values[2] > 0.0f && isfinite(d.values[2])) ctx.frontiers[i].omega_phase = d.values[2];
                }
            }
            accepted = 1u;
            break;

        default:
            accepted = 0u;
            break;
    }

    if (out_accepted) *out_accepted = accepted;
}

// GPU-side test helpers for G09/G12 (forced ring wrap, zero aliasing, unpublished guard, dir scale)
__global__ void k_v3s_test_publish_batch(
    V3SDeviceCtx ctx,
    const ActRecordV3S* in_recs,
    const uint32_t* publish_flags,
    uint32_t count,
    HotRef* out_refs)
{
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    for (uint32_t i = 0; i < count; ++i) {
        HotRef ref{};
        (void)d_publish_activation(ctx, in_recs[i], publish_flags[i] != 0u, ctx.geom_meta->lsh_planes, &ref);
        out_refs[i] = ref;
    }
}

__global__ void k_v3s_test_resolve_refs(
    V3SDeviceCtx ctx,
    const HotRef* in_refs,
    uint32_t count,
    uint32_t* out_statuses,
    ActKey* out_keys)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    ActRecordV3S rec{};
    ResolveStatus st = d_resolve_hot_ref(ctx, in_refs[i], &rec, true);
    out_statuses[i] = static_cast<uint32_t>(st);
    out_keys[i]     = (st == RESOLVE_EXACT || st == RESOLVE_SUMMARY) ? rec.act_key : KEY_NONE;
}

__global__ void k_v3s_test_resolve_keys(
    V3SDeviceCtx ctx,
    const ActKey* in_keys,
    uint32_t count,
    uint32_t* out_statuses,
    ActKey* out_keys)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    ActRecordV3S rec{};
    ResolveStatus st = d_resolve_act_key(ctx, in_keys[i], &rec, nullptr, true);
    out_statuses[i] = static_cast<uint32_t>(st);
    out_keys[i]     = (st == RESOLVE_EXACT || st == RESOLVE_SUMMARY) ? rec.act_key : KEY_NONE;
}

// ============================================================================
// Host Vector & Path Helpers
// ============================================================================
static inline void h_vec_zero(float* v, uint32_t d = S3_DIM) {
    for (uint32_t i = 0; i < d; ++i) v[i] = 0.0f;
}
static inline void h_vec_copy(float* dst, const float* src, uint32_t d = S3_DIM) {
    for (uint32_t i = 0; i < d; ++i) dst[i] = src[i];
}
static inline float h_vec_dot(const float* a, const float* b, uint32_t d = S3_DIM) {
    float s = 0.0f;
    for (uint32_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}
static inline float h_vec_dist_sq(const float* a, const float* b, uint32_t d = S3_DIM) {
    float s = 0.0f;
    for (uint32_t i = 0; i < d; ++i) { float df = a[i] - b[i]; s += df * df; }
    return s;
}
static inline float h_vec_dist(const float* a, const float* b, uint32_t d = S3_DIM) {
    return std::sqrt(std::max(0.0f, h_vec_dist_sq(a, b, d)));
}
static inline void h_vec_normalize(float* v, uint32_t d = S3_DIM) {
    float n2 = h_vec_dot(v, v, d);
    if (n2 > 1e-12f) {
        float inv = 1.0f / std::sqrt(n2);
        for (uint32_t i = 0; i < d; ++i) v[i] *= inv;
    } else if (d > 0u) {
        h_vec_zero(v, d);
        v[0] = 1.0f;
    }
}

static std::string expand_home_path(const std::string& p) {
    if (!p.empty() && p[0] == '~') {
        const char* home = std::getenv("HOME");
        if (home) return std::string(home) + p.substr(1);
    }
    return p;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

// ============================================================================
// ContinuumV3SCudaEngine — Host Controller for GPU-First B+D Semantic Engine
// ============================================================================
class ContinuumV3SCudaEngine {
public:
    V3SDeviceCtx                 ctx{};
    GeometrySpaceMeta            h_geom_meta{};
    std::vector<SourceAnchorV3S> host_anchors;
    bool                         initialized = false;
    uint32_t                     active_buf  = 0u;
    size_t                       vram_allocated_bytes = 0u;
    uint64_t                     host_transfers = 0ULL;
    uint64_t                     host_syncs     = 0ULL;

    // Staging device buffers for packets / control / small return values
    OrganPacketV3S*   d_pkt_staging   = nullptr;
    uint32_t*         d_ctrl_accepted = nullptr;
    uint32_t*         d_last_pred_slot = nullptr;

    ~ContinuumV3SCudaEngine() { destroy(); }

    void destroy() {
        if (!initialized) return;
        cudaFree(ctx.nodes);
        cudaFree(ctx.node_z_fine);
        cudaFree(ctx.frontier_z_fine);
        cudaFree(ctx.node_locks);
        cudaFree(ctx.hot_locks);
        cudaFree(ctx.cold_locks);
        cudaFree(ctx.prot_locks);
        cudaFree(ctx.frontiers);
        cudaFree(ctx.hot_acts);
        cudaFree(ctx.cold_summaries);
        cudaFree(ctx.pending_preds);
        cudaFree(ctx.pending_anchors);
        cudaFree(ctx.protected_rare);
        cudaFree(ctx.remaps);
        cudaFree(ctx.regions);
        cudaFree(ctx.progs);
        cudaFree(ctx.head_snaps);
        cudaFree(ctx.retained_dir);
        cudaFree(ctx.sem_node_buckets);
        cudaFree(ctx.cold_bucket_idx);
        cudaFree(ctx.mailbox_data[0]);
        cudaFree(ctx.mailbox_data[1]);
        cudaFree(ctx.mailbox_count[0]);
        cudaFree(ctx.mailbox_count[1]);
        cudaFree(ctx.hot_cursor);
        cudaFree(ctx.cold_cursor);
        cudaFree(ctx.protected_cursor);
        cudaFree(ctx.remap_count);
        cudaFree(ctx.pending_cursor);
        cudaFree(ctx.sprout_cursor);
        cudaFree(ctx.world_cursor);
        cudaFree(ctx.fine_refine_hits);
        cudaFree(ctx.deferred_ready);
        cudaFree(ctx.diag_eligible_unique);
        cudaFree(ctx.diag_processed_unique);
        cudaFree(ctx.dir_overflow_count);
        cudaFree(ctx.evac_deferred);
        cudaFree(ctx.endogenous_imagined_acts);
        cudaFree(ctx.key_counters);
        cudaFree(ctx.geom_meta);
        cudaFree(ctx.stats);
        cudaFree(d_pkt_staging);
        cudaFree(d_ctrl_accepted);
        cudaFree(d_last_pred_slot);
        ctx = V3SDeviceCtx{};
        host_anchors.clear();
        d_pkt_staging = nullptr;
        d_ctrl_accepted = nullptr;
        d_last_pred_slot = nullptr;
        vram_allocated_bytes = 0u;
        initialized = false;
    }

    template <typename T>
    void alloc_dev(T*& ptr, size_t count) {
        size_t bytes = count * sizeof(T);
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
        CUDA_CHECK(cudaMemset(ptr, 0, bytes));
        vram_allocated_bytes += bytes;
    }

    void allocate_device_buffers(
        uint32_t n_nodes,
        uint32_t n_frontiers,
        uint32_t h_cap,
        uint32_t c_cap)
    {
        destroy();
        ctx.num_nodes     = std::max(8u, n_nodes);
        ctx.num_tiles     = (ctx.num_nodes + S3_TILE_NODES - 1u) / S3_TILE_NODES;
        ctx.num_frontiers = std::max(4u, n_frontiers);
        ctx.hot_act_cap   = std::max(16u, h_cap);
        ctx.cold_cap      = std::max(16u, c_cap);
        ctx.dir_cap       = std::max(V3S_MIN_DIR_CAP, next_pow2_u32(2u * (ctx.hot_act_cap + ctx.cold_cap + S3_MAX_PROTECTED)));
        ctx.dir_mask      = ctx.dir_cap - 1u;
        ctx.mailbox_cap   = std::max(V3S_MAILBOX_CAP, std::min(ctx.num_frontiers, 2048u));
        ctx.use_fine_256  = 1u;
        ctx.ablation      = CausalAblationConfig{};
        active_buf        = 0u;
        vram_allocated_bytes = 0u;

        alloc_dev(ctx.nodes, ctx.num_nodes);
        alloc_dev(ctx.node_z_fine, size_t(ctx.num_nodes) * S3_FINE_DIM);
        alloc_dev(ctx.frontier_z_fine, size_t(ctx.num_frontiers) * S3_FINE_DIM);
        alloc_dev(ctx.node_locks, ctx.num_nodes);
        alloc_dev(ctx.hot_locks, ctx.hot_act_cap);
        alloc_dev(ctx.cold_locks, ctx.cold_cap);
        alloc_dev(ctx.prot_locks, S3_MAX_PROTECTED);
        alloc_dev(ctx.frontiers, ctx.num_frontiers);
        alloc_dev(ctx.hot_acts, ctx.hot_act_cap);
        alloc_dev(ctx.cold_summaries, ctx.cold_cap);
        alloc_dev(ctx.pending_preds, S3_MAX_PENDING);
        alloc_dev(ctx.pending_anchors, S3_MAX_PENDING);
        alloc_dev(ctx.protected_rare, S3_MAX_PROTECTED);
        alloc_dev(ctx.remaps, S3_MAX_REMAPS);
        alloc_dev(ctx.regions, S3_NUM_REGIONS);
        alloc_dev(ctx.progs, S3_MAX_PROGS);
        alloc_dev(ctx.head_snaps, ctx.num_frontiers);
        alloc_dev(ctx.retained_dir, ctx.dir_cap);
        alloc_dev(ctx.sem_node_buckets, S3_SEM_BUCKETS * S3_BUCKET_CAP);
        alloc_dev(ctx.cold_bucket_idx, S3_SEM_BUCKETS * S3_BUCKET_CAP);
        alloc_dev(ctx.mailbox_data[0], size_t(ctx.num_tiles) * ctx.mailbox_cap);
        alloc_dev(ctx.mailbox_data[1], size_t(ctx.num_tiles) * ctx.mailbox_cap);
        alloc_dev(ctx.mailbox_count[0], ctx.num_tiles);
        alloc_dev(ctx.mailbox_count[1], ctx.num_tiles);
        alloc_dev(ctx.hot_cursor, 1);
        alloc_dev(ctx.cold_cursor, 1);
        alloc_dev(ctx.protected_cursor, 1);
        alloc_dev(ctx.remap_count, 1);
        alloc_dev(ctx.pending_cursor, 1);
        alloc_dev(ctx.sprout_cursor, 1);
        alloc_dev(ctx.world_cursor, 1);
        alloc_dev(ctx.fine_refine_hits, 1);
        alloc_dev(ctx.deferred_ready, 1);
        alloc_dev(ctx.diag_eligible_unique, 1);
        alloc_dev(ctx.diag_processed_unique, 1);
        alloc_dev(ctx.dir_overflow_count, 1);
        alloc_dev(ctx.evac_deferred, 1);
        alloc_dev(ctx.endogenous_imagined_acts, 1);
        alloc_dev(ctx.key_counters, 1);
        alloc_dev(ctx.geom_meta, 1);
        alloc_dev(ctx.stats, 1);
        alloc_dev(d_pkt_staging, V3S_MAX_PACKETS);
        alloc_dev(d_ctrl_accepted, 1);
        alloc_dev(d_last_pred_slot, 1);

        initialized = true;
    }

    void init(
        uint32_t n_nodes,
        uint32_t n_frontiers,
        uint32_t h_cap,
        uint32_t c_cap,
        uint64_t seed,
        const EmbeddingGemma2Dataset* eg2_opt = nullptr,
        const ClipEmbeddingDataset* clip_opt  = nullptr)
    {
        allocate_device_buffers(n_nodes, n_frontiers, h_cap, c_cap);
        host_transfers = 0ULL;
        host_syncs     = 0ULL;

        uint64_t rng = (seed == 0ULL) ? 0x5019C0DAULL : seed;
        auto next_u64 = [&]() -> uint64_t {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return rng;
        };
        auto next_signed_f = [&]() -> float {
            return float(int32_t(next_u64() >> 33)) / float(1u << 30) - 1.0f;
        };

        // GeometrySpaceMeta & retained source anchors
        h_geom_meta = GeometrySpaceMeta{};
        host_anchors.clear();
        if (eg2_opt && eg2_opt->n > 0u &&
            eg2_opt->coarse_32.size() >= size_t(eg2_opt->n) * S3_DIM &&
            eg2_opt->fine_256.size() >= size_t(eg2_opt->n) * S3_FINE_DIM) {
            h_geom_meta  = eg2_opt->meta;
            host_anchors = eg2_opt->anchors;
        } else if (clip_opt && clip_opt->n > 0u &&
                   clip_opt->proj_vecs.size() >= size_t(clip_opt->n) * S3_DIM) {
            h_geom_meta = clip_opt->meta;
        } else {
            h_geom_meta.key             = {2u, 1u};
            h_geom_meta.src_dim         = S3_FINE_DIM;
            h_geom_meta.native_dim      = S3_DIM;
            h_geom_meta.native_fine_dim = S3_FINE_DIM;
            h_geom_meta.metric          = 1u;
            std::snprintf(h_geom_meta.model_id, sizeof(h_geom_meta.model_id), "synthetic-matryoshka-256-32");
            std::snprintf(h_geom_meta.source_sha256, sizeof(h_geom_meta.source_sha256), "deterministic-seed");
            std::snprintf(h_geom_meta.prompt_profile, sizeof(h_geom_meta.prompt_profile), "synthetic_default");
            std::snprintf(h_geom_meta.normalization, sizeof(h_geom_meta.normalization), "L2_unit_sphere");
            h_geom_meta.prompt_profile_hash = fnv1a32_str(h_geom_meta.prompt_profile);
            for (uint32_t k = 0; k < 6u; ++k) {
                for (uint32_t d = 0; d < S3_DIM; ++d) h_geom_meta.lsh_planes[k][d] = next_signed_f();
                h_vec_normalize(h_geom_meta.lsh_planes[k]);
            }
        }

        LineageNamespace ns{};
        ns.lineage_id = 1ULL;
        ns.epoch      = 0u;

        // Regions & default MicroProgramV3S
        RegionParamsS3 h_regions[S3_NUM_REGIONS]{};
        for (uint32_t r = 0; r < S3_NUM_REGIONS; ++r) {
            auto& reg = h_regions[r];
            reg.mod_vec[0] = 1.0f;  // gain
            reg.mod_vec[1] = 0.10f; // inhibit
            reg.mod_vec[2] = 1.0f;  // tempo
            reg.mod_vec[3] = 1.0f;  // lr_scale
            reg.mod_vec[4] = 0.20f; // fork_bias
            reg.mod_vec[5] = 0.25f; // novelty_bias
            reg.unmatched_thresh_sq = 0.65f;
            reg.plasticity_lr       = 0.08f;
            reg.cadence_dt          = 1.0f + 0.1f * float(r % 4u);
            reg.tau_sens            = 0.35f + 0.05f * float(r % 4u);
            reg.omega_phase         = 0.25f + 0.04f * float(r % 4u);
            reg.default_prog_id     = r % 4u;
            reg.law_version         = 1u;
            reg.freeze_mask         = 0u;
        }
        MicroProgramV3S h_progs[S3_MAX_PROGS]{};
        for (uint32_t p = 0; p < S3_MAX_PROGS; ++p) {
            h_progs[p] = make_default_program_s3(p % 4u, 1u);
            h_progs[p].prog_id      = p;
            h_progs[p].program_hash = hash_program_s3(h_progs[p]);
        }

        // Semantic LSH buckets
        std::vector<uint32_t> h_sem_nodes(S3_SEM_BUCKETS * S3_BUCKET_CAP, S3_INVALID_SLOT);
        std::vector<uint32_t> h_cold_idx(S3_SEM_BUCKETS * S3_BUCKET_CAP, S3_INVALID_SLOT);

        // Nodes + Matryoshka-256 fine geometry
        std::vector<NodeV3S> h_nodes(ctx.num_nodes, NodeV3S{});
        std::vector<__half>  h_node_fine(size_t(ctx.num_nodes) * S3_FINE_DIM, __float2half(0.0f));
        uint32_t init_mature = (ctx.num_nodes > 16u) ? (ctx.num_nodes * 4u) / 5u : (ctx.num_nodes - 4u);

        for (uint32_t i = 0; i < ctx.num_nodes; ++i) {
            h_nodes[i].gen       = 1u;
            h_nodes[i].maturity  = NODE_EMPTY;
            h_nodes[i].tile_id   = i / S3_TILE_NODES;
            h_nodes[i].region_id = i % S3_NUM_REGIONS;
            for (uint32_t e = 0; e < S3_K_EDGES; ++e) {
                h_nodes[i].edges[e].dst_key       = KEY_NONE;
                h_nodes[i].edges[e].dst_slot_hint = S3_INVALID_SLOT;
            }
            for (uint32_t h = 0; h < S3_NODE_HIST_REFS; ++h) {
                h_nodes[i].hist_refs[h].hot_ref  = {S3_INVALID_SLOT, 0u, KEY_NONE};
                h_nodes[i].hist_refs[h].cold_ref = {KEY_NONE, S3_INVALID_SLOT, 0u, {0u, 0u}};
            }
        }

        std::vector<float> tmp_fine(S3_FINE_DIM, 0.0f);
        for (uint32_t i = 0; i < init_mature; ++i) {
            NodeV3S& nd = h_nodes[i];
            nd.node_key    = alloc_logical_key(ns, ns.next_node_seq);
            nd.geom_key    = h_geom_meta.key;
            nd.maturity    = NODE_MATURE;
            nd.useful_hits = 3u;

            if (eg2_opt && eg2_opt->n > 0u) {
                uint32_t src_i = i % eg2_opt->n;
                h_vec_copy(nd.z_proto, &eg2_opt->coarse_32[size_t(src_i) * S3_DIM], S3_DIM);
                h_vec_copy(tmp_fine.data(), &eg2_opt->fine_256[size_t(src_i) * S3_FINE_DIM], S3_FINE_DIM);
                if (i >= eg2_opt->n) {
                    for (uint32_t d = 0; d < S3_DIM; ++d) nd.z_proto[d] += 0.03f * next_signed_f();
                    h_vec_normalize(nd.z_proto, S3_DIM);
                    for (uint32_t d = 0; d < S3_FINE_DIM; ++d) tmp_fine[d] += 0.02f * next_signed_f();
                    h_vec_normalize(tmp_fine.data(), S3_FINE_DIM);
                }
            } else if (clip_opt && clip_opt->n > 0u) {
                uint32_t src_i = i % clip_opt->n;
                h_vec_copy(nd.z_proto, &clip_opt->proj_vecs[size_t(src_i) * S3_DIM], S3_DIM);
                uint32_t copy_d = std::min(clip_opt->src_dim, S3_FINE_DIM);
                h_vec_zero(tmp_fine.data(), S3_FINE_DIM);
                for (uint32_t d = 0; d < copy_d; ++d) {
                    tmp_fine[d] = clip_opt->raw_vecs[size_t(src_i) * clip_opt->src_dim + d];
                }
                if (i >= clip_opt->n) {
                    for (uint32_t d = 0; d < S3_DIM; ++d) nd.z_proto[d] += 0.03f * next_signed_f();
                    h_vec_normalize(nd.z_proto, S3_DIM);
                    for (uint32_t d = 0; d < S3_FINE_DIM; ++d) tmp_fine[d] += 0.02f * next_signed_f();
                }
                h_vec_normalize(tmp_fine.data(), S3_FINE_DIM);
            } else {
                for (uint32_t d = 0; d < S3_FINE_DIM; ++d) tmp_fine[d] = next_signed_f();
                h_vec_copy(nd.z_proto, tmp_fine.data(), S3_DIM);
                h_vec_normalize(nd.z_proto, S3_DIM);
                h_vec_normalize(tmp_fine.data(), S3_FINE_DIM);
            }
            for (uint32_t d = 0; d < S3_FINE_DIM; ++d) {
                h_node_fine[size_t(i) * S3_FINE_DIM + d] = __float2half(tmp_fine[d]);
            }

            // Index node into 64-bucket semantic LSH (prefer keeping tile diversity)
            uint32_t b = compute_sem_bucket(nd.z_proto, h_geom_meta.lsh_planes);
            uint32_t base = b * S3_BUCKET_CAP;
            bool placed = false;
            for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
                if (h_sem_nodes[base + j] == S3_INVALID_SLOT) {
                    h_sem_nodes[base + j] = i;
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                h_sem_nodes[base + (i % S3_BUCKET_CAP)] = i;
            }
        }

        // Initial directed edges among mature nodes
        for (uint32_t i = 0; i < init_mature; ++i) {
            for (uint32_t e = 0; e < std::min(S3_K_EDGES, 4u); ++e) {
                uint32_t dst = (i + e + 1u) % init_mature;
                if (dst == i) continue;
                EdgeV3S& ed = h_nodes[i].edges[e];
                ed.dst_key          = h_nodes[dst].node_key;
                ed.dst_slot_hint    = dst;
                ed.grounded_updates = 0u;
                ed.weight           = 0.25f;
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    ed.delta_z[d] = h_nodes[dst].z_proto[d] - h_nodes[i].z_proto[d];
                }
            }
        }

        // Hot acts initial gen = 1
        std::vector<ActRecordV3S> h_hot(ctx.hot_act_cap, ActRecordV3S{});
        for (uint32_t i = 0; i < ctx.hot_act_cap; ++i) {
            h_hot[i].gen       = 1u;
            h_hot[i].pub_state = 0u;
            h_hot[i].act_key   = KEY_NONE;
        }

        SemanticStatsV3S h_stats{};
        h_stats.law_version = 1u;
        h_stats.finite_ok   = 1u;

        DeviceKeyCounters h_kc{};
        h_kc.lineage_id       = ns.lineage_id;
        h_kc.epoch            = ns.epoch;
        h_kc.next_node_seq    = ns.next_node_seq;
        h_kc.next_act_seq     = ns.next_act_seq;
        h_kc.next_traj_seq    = ns.next_traj_seq;
        h_kc.next_pred_seq    = ns.next_pred_seq;
        h_kc.next_evid_seq    = ns.next_evid_seq;
        h_kc.next_summary_seq = ns.next_summary_seq;

        // Upload initial state to GPU
        CUDA_CHECK(cudaMemcpy(ctx.nodes, h_nodes.data(), h_nodes.size() * sizeof(NodeV3S), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.node_z_fine, h_node_fine.data(), h_node_fine.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.hot_acts, h_hot.data(), h_hot.size() * sizeof(ActRecordV3S), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.regions, h_regions, sizeof(h_regions), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.progs, h_progs, sizeof(h_progs), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.sem_node_buckets, h_sem_nodes.data(), h_sem_nodes.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.cold_bucket_idx, h_cold_idx.data(), h_cold_idx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.geom_meta, &h_geom_meta, sizeof(GeometrySpaceMeta), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.stats, &h_stats, sizeof(SemanticStatsV3S), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.key_counters, &h_kc, sizeof(DeviceKeyCounters), cudaMemcpyHostToDevice));
        host_transfers += 10ULL;
    }

    void set_ablation(const CausalAblationConfig& ab) { ctx.ablation = ab; }

    void sync() {
        CUDA_CHECK(cudaDeviceSynchronize());
        host_syncs++;
    }

    void expire_pending_gpu(uint64_t now_time) {
        uint32_t blocks = (S3_MAX_PENDING + 127u) / 128u;
        k_v3s_expire_pending<<<blocks, 128u>>>(ctx, now_time);
        CUDA_CHECK(cudaGetLastError());
    }

    void step_wave(
        uint64_t base_time,
        uint32_t steps_per_wave = 1u,
        bool force_step = false,
        bool is_silence = false,
        uint64_t corr_id_opt = 0ULL,
        uint32_t only_frontier = 0xFFFFFFFFu,
        uint32_t* out_last_pred_slot_host = nullptr)
    {
        uint32_t in_buf  = active_buf;
        uint32_t out_buf = active_buf ^ 1u;

        // Single authoritative cross-wave dispatcher: clear in_buf counts in-stream first
        CUDA_CHECK(cudaMemsetAsync(ctx.mailbox_count[in_buf], 0, ctx.num_tiles * sizeof(uint32_t)));

        // Dispatch runnable frontiers ONCE into in_buf mailboxes & snapshot previous-wave heads
        uint32_t f_blocks = (ctx.num_frontiers + 127u) / 128u;
        k_v3s_dispatch_frontiers<<<f_blocks, 128u>>>(
            ctx, in_buf, base_time, force_step ? 1u : 0u, only_frontier);
        CUDA_CHECK(cudaGetLastError());

        uint32_t sentinel = S3_INVALID_SLOT;
        if (out_last_pred_slot_host) {
            CUDA_CHECK(cudaMemcpy(d_last_pred_slot, &sentinel, sizeof(uint32_t), cudaMemcpyHostToDevice));
            host_transfers++;
        }

        // Launch GPU-First B+D Tile Kernel (1 block per 256-node tile, 128 threads/block)
        k_v3s_tile_step<<<ctx.num_tiles, V3S_BLOCK_DIM>>>(
            ctx, in_buf, out_buf, steps_per_wave, base_time,
            corr_id_opt, only_frontier, force_step ? 1u : 0u, is_silence ? 1u : 0u,
            out_last_pred_slot_host ? d_last_pred_slot : nullptr);
        CUDA_CHECK(cudaGetLastError());

        active_buf = out_buf;

        if (out_last_pred_slot_host) {
            CUDA_CHECK(cudaMemcpy(out_last_pred_slot_host, d_last_pred_slot, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            host_transfers++;
            host_syncs++;
        }
    }

    void step_silence(uint64_t now_time, uint32_t steps_per_wave = 1u) {
        expire_pending_gpu(now_time);
        step_wave(now_time, steps_per_wave, false, true, 0ULL, 0xFFFFFFFFu, nullptr);
    }

    void ingest_packets(const std::vector<OrganPacketV3S>& pkts) {
        if (pkts.empty()) return;
        size_t offset = 0;
        while (offset < pkts.size()) {
            uint32_t batch = static_cast<uint32_t>(std::min<size_t>(pkts.size() - offset, V3S_MAX_PACKETS));
            CUDA_CHECK(cudaMemcpy(d_pkt_staging, pkts.data() + offset, batch * sizeof(OrganPacketV3S), cudaMemcpyHostToDevice));
            host_transfers++;
            uint32_t blocks = (batch + 63u) / 64u;
            k_v3s_ingest_organ_packets<<<blocks, 64u>>>(ctx, d_pkt_staging, batch);
            CUDA_CHECK(cudaGetLastError());
            offset += batch;
        }
    }

    bool apply_control_delta(const ControlDeltaV3S& delta) {
        uint32_t zero = 0u;
        CUDA_CHECK(cudaMemcpy(d_ctrl_accepted, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));
        host_transfers++;
        k_v3s_apply_control_delta<<<1, 1>>>(ctx, delta, d_ctrl_accepted);
        CUDA_CHECK(cudaGetLastError());
        uint32_t acc = 0u;
        CUDA_CHECK(cudaMemcpy(&acc, d_ctrl_accepted, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return acc != 0u;
    }

    SemanticStatsV3S fetch_stats() {
        SemanticStatsV3S st{};
        CUDA_CHECK(cudaMemcpy(&st, ctx.stats, sizeof(SemanticStatsV3S), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return st;
    }

    uint64_t fetch_fine_refine_hits() {
        unsigned long long v = 0ULL;
        CUDA_CHECK(cudaMemcpy(&v, ctx.fine_refine_hits, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return static_cast<uint64_t>(v);
    }

    uint64_t fetch_deferred_ready() {
        unsigned long long v = 0ULL;
        CUDA_CHECK(cudaMemcpy(&v, ctx.deferred_ready, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return static_cast<uint64_t>(v);
    }

    uint64_t fetch_dir_overflow_count() {
        unsigned long long v = 0ULL;
        CUDA_CHECK(cudaMemcpy(&v, ctx.dir_overflow_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return static_cast<uint64_t>(v);
    }

    uint64_t fetch_evac_deferred() {
        unsigned long long v = 0ULL;
        CUDA_CHECK(cudaMemcpy(&v, ctx.evac_deferred, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return static_cast<uint64_t>(v);
    }

    uint64_t fetch_endogenous_imagined_acts() {
        unsigned long long v = 0ULL;
        CUDA_CHECK(cudaMemcpy(&v, ctx.endogenous_imagined_acts, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return static_cast<uint64_t>(v);
    }

    void reset_diag_counters() {
        CUDA_CHECK(cudaMemsetAsync(ctx.deferred_ready, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemsetAsync(ctx.diag_eligible_unique, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemsetAsync(ctx.diag_processed_unique, 0, sizeof(unsigned long long)));
    }

    void fetch_diag_counters(uint64_t& eligible, uint64_t& processed, uint64_t& deferred) {
        unsigned long long e = 0ULL, p = 0ULL, d = 0ULL;
        CUDA_CHECK(cudaMemcpy(&e, ctx.diag_eligible_unique, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&p, ctx.diag_processed_unique, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&d, ctx.deferred_ready, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        host_transfers += 3ULL;
        host_syncs += 3ULL;
        eligible  = static_cast<uint64_t>(e);
        processed = static_cast<uint64_t>(p);
        deferred  = static_cast<uint64_t>(d);
    }

    uint64_t fetch_world_cursor() {
        unsigned long long v = 0ULL;
        CUDA_CHECK(cudaMemcpy(&v, ctx.world_cursor, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return static_cast<uint64_t>(v);
    }

    NodeV3S fetch_node(uint32_t slot) {
        NodeV3S nd{};
        CUDA_CHECK(cudaMemcpy(&nd, ctx.nodes + slot, sizeof(NodeV3S), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return nd;
    }

    void upload_node(uint32_t slot, const NodeV3S& nd) {
        CUDA_CHECK(cudaMemcpy(ctx.nodes + slot, &nd, sizeof(NodeV3S), cudaMemcpyHostToDevice));
        host_transfers++;
    }

    void upload_node_fine(uint32_t slot, const float fine_256[S3_FINE_DIM]) {
        __half tmp[S3_FINE_DIM];
        for (uint32_t d = 0; d < S3_FINE_DIM; ++d) tmp[d] = __float2half(fine_256[d]);
        CUDA_CHECK(cudaMemcpy(ctx.node_z_fine + size_t(slot) * S3_FINE_DIM, tmp, sizeof(tmp), cudaMemcpyHostToDevice));
        host_transfers++;
    }

    FrontierV3S fetch_frontier(uint32_t idx) {
        FrontierV3S f{};
        CUDA_CHECK(cudaMemcpy(&f, ctx.frontiers + idx, sizeof(FrontierV3S), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return f;
    }

    void upload_frontier(uint32_t idx, const FrontierV3S& f) {
        CUDA_CHECK(cudaMemcpy(ctx.frontiers + idx, &f, sizeof(FrontierV3S), cudaMemcpyHostToDevice));
        host_transfers++;
    }

    void upload_frontier_fine(uint32_t idx, const float fine_256[S3_FINE_DIM]) {
        __half tmp[S3_FINE_DIM];
        for (uint32_t d = 0; d < S3_FINE_DIM; ++d) tmp[d] = __float2half(fine_256[d]);
        CUDA_CHECK(cudaMemcpy(ctx.frontier_z_fine + size_t(idx) * S3_FINE_DIM, tmp, sizeof(tmp), cudaMemcpyHostToDevice));
        host_transfers++;
    }

    PendingPredV3S fetch_pending(uint32_t slot) {
        PendingPredV3S p{};
        CUDA_CHECK(cudaMemcpy(&p, ctx.pending_preds + slot, sizeof(PendingPredV3S), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return p;
    }

    void upload_pending(uint32_t slot, const PendingPredV3S& p) {
        CUDA_CHECK(cudaMemcpy(ctx.pending_preds + slot, &p, sizeof(PendingPredV3S), cudaMemcpyHostToDevice));
        host_transfers++;
    }

    ActRecordV3S fetch_hot_act(uint32_t slot) {
        ActRecordV3S a{};
        CUDA_CHECK(cudaMemcpy(&a, ctx.hot_acts + slot, sizeof(ActRecordV3S), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return a;
    }

    RegionParamsS3 fetch_region(uint32_t r) {
        RegionParamsS3 reg{};
        CUDA_CHECK(cudaMemcpy(&reg, ctx.regions + r, sizeof(RegionParamsS3), cudaMemcpyDeviceToHost));
        host_transfers++;
        host_syncs++;
        return reg;
    }

    void upload_region(uint32_t r, const RegionParamsS3& reg) {
        CUDA_CHECK(cudaMemcpy(ctx.regions + r, &reg, sizeof(RegionParamsS3), cudaMemcpyHostToDevice));
        host_transfers++;
    }

    void index_node_in_sem_bucket_host(uint32_t slot, const float z[S3_DIM]) {
        uint32_t b = compute_sem_bucket(z, h_geom_meta.lsh_planes);
        uint32_t bucket[S3_BUCKET_CAP];
        CUDA_CHECK(cudaMemcpy(bucket, ctx.sem_node_buckets + b * S3_BUCKET_CAP, sizeof(bucket), cudaMemcpyDeviceToHost));
        host_transfers++;
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
            if (bucket[j] == slot) return;
        }
        bool placed = false;
        for (uint32_t j = 0; j < S3_BUCKET_CAP; ++j) {
            if (bucket[j] == S3_INVALID_SLOT) { bucket[j] = slot; placed = true; break; }
        }
        if (!placed) bucket[slot % S3_BUCKET_CAP] = slot;
        CUDA_CHECK(cudaMemcpy(ctx.sem_node_buckets + b * S3_BUCKET_CAP, bucket, sizeof(bucket), cudaMemcpyHostToDevice));
        host_transfers++;
    }

    bool rebuild_retained_dir_host(
        const ActRecordV3S* hot, uint32_t hot_n,
        const ActRecordV3S* prot, uint32_t prot_n,
        const ColdSummaryV3S* cold, uint32_t cold_n)
    {
        uint32_t needed_cap = std::max(
            V3S_MIN_DIR_CAP,
            next_pow2_u32(2u * (hot_n + cold_n + std::max(prot_n, S3_MAX_PROTECTED))));
        if (!ctx.retained_dir || ctx.dir_cap != needed_cap) {
            if (ctx.retained_dir) {
                cudaFree(ctx.retained_dir);
                ctx.retained_dir = nullptr;
            }
            ctx.dir_cap  = needed_cap;
            ctx.dir_mask = needed_cap - 1u;
            alloc_dev(ctx.retained_dir, ctx.dir_cap);
        }

        std::vector<RetainedDirEntry> h_dir(ctx.dir_cap, RetainedDirEntry{});
        const uint32_t probe_lim = std::min(V3S_RETAINED_DIR_PROBE, ctx.dir_cap);

        auto upsert = [&](ActKey key, uint32_t slot, uint32_t gen, uint32_t tier) -> bool {
            if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE) return true;
            uint32_t h = v3s_dir_hash_key(key, ctx.dir_mask);
            for (uint32_t k = 0u; k < probe_lim; ++k) {
                uint32_t idx = (h + k) & ctx.dir_mask;
                if (h_dir[idx].key == KEY_NONE || h_dir[idx].key == DIR_KEY_TOMBSTONE || h_dir[idx].key == key) {
                    h_dir[idx].key  = key;
                    h_dir[idx].slot = slot;
                    h_dir[idx].gen  = gen;
                    h_dir[idx].tier = tier;
                    return true;
                }
            }
            return false; // NO lossy home overwrite!
        };

        auto lookup = [&](ActKey key) -> bool {
            if (key == KEY_NONE || key == DIR_KEY_TOMBSTONE) return true;
            uint32_t h = v3s_dir_hash_key(key, ctx.dir_mask);
            for (uint32_t k = 0u; k < probe_lim; ++k) {
                uint32_t idx = (h + k) & ctx.dir_mask;
                if (h_dir[idx].key == KEY_NONE) return false;
                if (h_dir[idx].key == DIR_KEY_TOMBSTONE) continue;
                if (h_dir[idx].key == key && h_dir[idx].tier != TIER_EMPTY) return true;
            }
            return false;
        };

        for (uint32_t i = 0; i < cold_n; ++i) {
            if (cold[i].summary_key != KEY_NONE && cold[i].rep_act_key != KEY_NONE) {
                if (!upsert(cold[i].rep_act_key, i, 0u, TIER_COLD)) return false;
            }
        }
        for (uint32_t i = 0; i < prot_n; ++i) {
            if (prot[i].pub_state == 1u && prot[i].act_key != KEY_NONE) {
                if (!upsert(prot[i].act_key, i, prot[i].gen, TIER_PROTECTED)) return false;
            }
        }
        for (uint32_t i = 0; i < hot_n; ++i) {
            if (hot[i].act_key != KEY_NONE) {
                if (!upsert(hot[i].act_key, i, hot[i].gen, TIER_HOT)) return false;
            }
        }

        // Verify EVERY retained hot, protected, and cold key is findable!
        for (uint32_t i = 0; i < cold_n; ++i) {
            if (cold[i].summary_key != KEY_NONE && cold[i].rep_act_key != KEY_NONE) {
                if (!lookup(cold[i].rep_act_key)) return false;
            }
        }
        for (uint32_t i = 0; i < prot_n; ++i) {
            if (prot[i].pub_state == 1u && prot[i].act_key != KEY_NONE) {
                if (!lookup(prot[i].act_key)) return false;
            }
        }
        for (uint32_t i = 0; i < hot_n; ++i) {
            if (hot[i].act_key != KEY_NONE) {
                if (!lookup(hot[i].act_key)) return false;
            }
        }

        CUDA_CHECK(cudaMemcpy(ctx.retained_dir, h_dir.data(), h_dir.size() * sizeof(RetainedDirEntry), cudaMemcpyHostToDevice));
        host_transfers++;
        return true;
    }

    static uint64_t compute_sc19v4s_hash(const Sc19V4SHeader& hdr, const void* payload, size_t payload_len) {
        uint64_t h = fnv1a64_s3(&hdr.magic, sizeof(hdr.magic));
        h = fnv1a64_s3(&hdr.version, sizeof(hdr.version), h);
        h = fnv1a64_s3(&hdr.num_nodes, sizeof(hdr.num_nodes), h);
        h = fnv1a64_s3(&hdr.num_frontiers, sizeof(hdr.num_frontiers), h);
        h = fnv1a64_s3(&hdr.hot_act_cap, sizeof(hdr.hot_act_cap), h);
        h = fnv1a64_s3(&hdr.cold_cap, sizeof(hdr.cold_cap), h);
        h = fnv1a64_s3(&hdr.pending_cap, sizeof(hdr.pending_cap), h);
        h = fnv1a64_s3(&hdr.protected_cap, sizeof(hdr.protected_cap), h);
        h = fnv1a64_s3(&hdr.remap_count, sizeof(hdr.remap_count), h);
        h = fnv1a64_s3(&hdr.hot_cursor, sizeof(hdr.hot_cursor), h);
        h = fnv1a64_s3(&hdr.cold_cursor, sizeof(hdr.cold_cursor), h);
        h = fnv1a64_s3(&hdr.protected_cursor, sizeof(hdr.protected_cursor), h);
        h = fnv1a64_s3(&hdr.world_cursor, sizeof(hdr.world_cursor), h);
        h = fnv1a64_s3(&hdr.ns, sizeof(hdr.ns), h);
        h = fnv1a64_s3(&hdr.geom_meta, sizeof(hdr.geom_meta), h);
        h = fnv1a64_s3(&hdr.fine_sec, sizeof(hdr.fine_sec), h);
        h = fnv1a64_s3(&hdr.payload_bytes, sizeof(hdr.payload_bytes), h);
        h = fnv1a64_s3(payload, payload_len, h);
        return h;
    }

    // Coherent-cut SC19V4S v5 checkpoint save (persists exact raw fp16 fine state + anchors + atomic POSIX write)
    bool save_sc19v4s(const std::string& path) {
        if (!initialized) return false;
        sync();

        std::vector<NodeV3S>         h_nodes(ctx.num_nodes);
        std::vector<FrontierV3S>     h_frontiers(ctx.num_frontiers);
        std::vector<ActRecordV3S>       h_hot(ctx.hot_act_cap);
        std::vector<ColdSummaryV3S>     h_cold(ctx.cold_cap);
        std::vector<PendingPredV3S>     h_pend(S3_MAX_PENDING);
        std::vector<PendingSourceAnchor> h_pend_anchors(S3_MAX_PENDING);
        std::vector<ActRecordV3S>       h_prot(S3_MAX_PROTECTED);
        uint32_t h_remap_cnt = 0u;
        CUDA_CHECK(cudaMemcpy(&h_remap_cnt, ctx.remap_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_remap_cnt > S3_MAX_REMAPS) h_remap_cnt = S3_MAX_REMAPS;
        std::vector<NodeRemapRecord> h_remaps(h_remap_cnt);

        RegionParamsS3   h_regions[S3_NUM_REGIONS];
        MicroProgramV3S  h_progs[S3_MAX_PROGS];
        uint32_t         h_sem_nodes[S3_SEM_BUCKETS * S3_BUCKET_CAP];
        uint32_t         h_cold_idx[S3_SEM_BUCKETS * S3_BUCKET_CAP];
        SemanticStatsV3S h_stats{};
        DeviceKeyCounters h_kc{};
        uint32_t h_hot_cur = 0u, h_cold_cur = 0u, h_prot_cur = 0u;
        unsigned long long h_world_cur = 0ULL;

        std::vector<__half> h_node_fine;
        std::vector<__half> h_frontier_fine;
        if (ctx.use_fine_256 && ctx.node_z_fine && ctx.frontier_z_fine) {
            h_node_fine.resize(size_t(ctx.num_nodes) * S3_FINE_DIM);
            h_frontier_fine.resize(size_t(ctx.num_frontiers) * S3_FINE_DIM);
            CUDA_CHECK(cudaMemcpy(h_node_fine.data(), ctx.node_z_fine, h_node_fine.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_frontier_fine.data(), ctx.frontier_z_fine, h_frontier_fine.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            host_transfers += 2ULL;
        }

        CUDA_CHECK(cudaMemcpy(h_nodes.data(), ctx.nodes, h_nodes.size() * sizeof(NodeV3S), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_frontiers.data(), ctx.frontiers, h_frontiers.size() * sizeof(FrontierV3S), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_hot.data(), ctx.hot_acts, h_hot.size() * sizeof(ActRecordV3S), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cold.data(), ctx.cold_summaries, h_cold.size() * sizeof(ColdSummaryV3S), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pend.data(), ctx.pending_preds, h_pend.size() * sizeof(PendingPredV3S), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pend_anchors.data(), ctx.pending_anchors, h_pend_anchors.size() * sizeof(PendingSourceAnchor), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_prot.data(), ctx.protected_rare, h_prot.size() * sizeof(ActRecordV3S), cudaMemcpyDeviceToHost));
        if (h_remap_cnt > 0u) {
            CUDA_CHECK(cudaMemcpy(h_remaps.data(), ctx.remaps, h_remap_cnt * sizeof(NodeRemapRecord), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaMemcpy(h_regions, ctx.regions, sizeof(h_regions), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_progs, ctx.progs, sizeof(h_progs), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sem_nodes, ctx.sem_node_buckets, sizeof(h_sem_nodes), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cold_idx, ctx.cold_bucket_idx, sizeof(h_cold_idx), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_stats, ctx.stats, sizeof(SemanticStatsV3S), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_kc, ctx.key_counters, sizeof(DeviceKeyCounters), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_hot_cur, ctx.hot_cursor, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_cold_cur, ctx.cold_cursor, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_prot_cur, ctx.protected_cursor, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_world_cur, ctx.world_cursor, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        host_transfers += 17ULL;

        std::vector<uint8_t> payload;
        auto append_raw = [&](const void* ptr, size_t nbytes) {
            if (nbytes == 0) return;
            size_t old = payload.size();
            payload.resize(old + nbytes);
            std::memcpy(payload.data() + old, ptr, nbytes);
        };
        append_raw(h_nodes.data(), h_nodes.size() * sizeof(NodeV3S));
        append_raw(h_frontiers.data(), h_frontiers.size() * sizeof(FrontierV3S));
        append_raw(h_hot.data(), h_hot.size() * sizeof(ActRecordV3S));
        append_raw(h_cold.data(), h_cold.size() * sizeof(ColdSummaryV3S));
        append_raw(h_pend.data(), h_pend.size() * sizeof(PendingPredV3S));
        append_raw(h_prot.data(), h_prot.size() * sizeof(ActRecordV3S));
        append_raw(h_remaps.data(), h_remaps.size() * sizeof(NodeRemapRecord));
        append_raw(h_regions, sizeof(h_regions));
        append_raw(h_progs, sizeof(h_progs));
        append_raw(h_sem_nodes, sizeof(h_sem_nodes));
        append_raw(h_cold_idx, sizeof(h_cold_idx));
        append_raw(&h_stats, sizeof(h_stats));

        uint64_t node_fine_bytes     = h_node_fine.size() * sizeof(__half);
        uint64_t frontier_fine_bytes = h_frontier_fine.size() * sizeof(__half);
        uint64_t anchor_bytes        = host_anchors.size() * sizeof(SourceAnchorV3S);
        append_raw(h_node_fine.data(), static_cast<size_t>(node_fine_bytes));
        append_raw(h_frontier_fine.data(), static_cast<size_t>(frontier_fine_bytes));
        append_raw(host_anchors.data(), static_cast<size_t>(anchor_bytes));
        append_raw(h_pend_anchors.data(), h_pend_anchors.size() * sizeof(PendingSourceAnchor));

        Sc19V4SHeader hdr{};
        hdr.magic            = SC19V4S_MAGIC;
        hdr.version          = SC19V4S_VERSION;
        hdr.num_nodes        = ctx.num_nodes;
        hdr.num_frontiers    = ctx.num_frontiers;
        hdr.hot_act_cap      = ctx.hot_act_cap;
        hdr.cold_cap         = ctx.cold_cap;
        hdr.pending_cap      = S3_MAX_PENDING;
        hdr.protected_cap    = S3_MAX_PROTECTED;
        hdr.remap_count      = h_remap_cnt;
        hdr.hot_cursor       = h_hot_cur;
        hdr.cold_cursor      = h_cold_cur;
        hdr.protected_cursor = h_prot_cur;
        hdr.world_cursor     = static_cast<uint64_t>(h_world_cur);
        hdr.ns.lineage_id       = h_kc.lineage_id;
        hdr.ns.epoch            = h_kc.epoch;
        hdr.ns.next_node_seq    = h_kc.next_node_seq;
        hdr.ns.next_act_seq     = h_kc.next_act_seq;
        hdr.ns.next_traj_seq    = h_kc.next_traj_seq;
        hdr.ns.next_pred_seq    = h_kc.next_pred_seq;
        hdr.ns.next_evid_seq    = h_kc.next_evid_seq;
        hdr.ns.next_summary_seq = h_kc.next_summary_seq;
        hdr.geom_meta        = h_geom_meta;
        hdr.fine_sec.fine_dim       = (node_fine_bytes > 0ULL) ? S3_FINE_DIM : 0u;
        hdr.fine_sec.flags          = ((node_fine_bytes > 0ULL) ? (FINE_FLAG_NODE | FINE_FLAG_FRONTIER) : 0u)
                                    | (host_anchors.empty() ? 0u : FINE_FLAG_ANCHORS);
        hdr.fine_sec.node_bytes     = node_fine_bytes;
        hdr.fine_sec.frontier_bytes = frontier_fine_bytes;
        hdr.fine_sec.anchor_bytes   = anchor_bytes;
        hdr.payload_bytes    = static_cast<uint64_t>(payload.size());
        hdr.payload_fnv1a64  = compute_sc19v4s_hash(hdr, payload.data(), payload.size());

        return write_atomic_sc19v4s(path, hdr, payload.data(), payload.size());
    }

    // Coherent-cut SC19V4S v5 restore (validates version, fine_sec & checksum BEFORE mutating GPU state)
    bool load_sc19v4s(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        std::streamoff total_size = f.tellg();
        if (total_size < static_cast<std::streamoff>(sizeof(Sc19V4SHeader))) return false;
        f.seekg(0, std::ios::beg);

        Sc19V4SHeader hdr{};
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!f.good()) return false;

        if (hdr.magic != SC19V4S_MAGIC || hdr.version != SC19V4S_VERSION) return false;
        if (hdr.num_nodes == 0u || hdr.num_nodes > 1000000u ||
            hdr.num_frontiers == 0u || hdr.num_frontiers > 1000000u ||
            hdr.hot_act_cap == 0u || hdr.cold_cap == 0u ||
            hdr.pending_cap != S3_MAX_PENDING || hdr.protected_cap != S3_MAX_PROTECTED ||
            hdr.remap_count > S3_MAX_REMAPS) {
            return false;
        }

        // Validate FineStateSection sizes & fine-mode contract
        if (hdr.geom_meta.native_fine_dim > 0u && hdr.fine_sec.fine_dim == 0u) {
            return false; // fine-mode expected but fine section missing
        }
        if (hdr.fine_sec.fine_dim == S3_FINE_DIM) {
            uint64_t exp_node_f = uint64_t(hdr.num_nodes) * S3_FINE_DIM * sizeof(__half);
            uint64_t exp_fr_f   = uint64_t(hdr.num_frontiers) * S3_FINE_DIM * sizeof(__half);
            if ((hdr.fine_sec.flags & (FINE_FLAG_NODE | FINE_FLAG_FRONTIER)) != (FINE_FLAG_NODE | FINE_FLAG_FRONTIER)) {
                return false;
            }
            if (hdr.fine_sec.node_bytes != exp_node_f || hdr.fine_sec.frontier_bytes != exp_fr_f) {
                return false;
            }
        } else if (hdr.fine_sec.fine_dim == 0u) {
            if (hdr.fine_sec.node_bytes != 0ULL || hdr.fine_sec.frontier_bytes != 0ULL) return false;
        } else {
            return false;
        }
        if ((hdr.fine_sec.flags & FINE_FLAG_ANCHORS) != 0u) {
            if (hdr.fine_sec.anchor_bytes == 0ULL ||
                (hdr.fine_sec.anchor_bytes % sizeof(SourceAnchorV3S)) != 0ULL ||
                (hdr.fine_sec.anchor_bytes / sizeof(SourceAnchorV3S)) > 4096ULL) {
                return false;
            }
        } else {
            if (hdr.fine_sec.anchor_bytes != 0ULL) return false;
        }

        uint64_t expected_bytes_legacy =
            uint64_t(hdr.num_nodes) * sizeof(NodeV3S) +
            uint64_t(hdr.num_frontiers) * sizeof(FrontierV3S) +
            uint64_t(hdr.hot_act_cap) * sizeof(ActRecordV3S) +
            uint64_t(hdr.cold_cap) * sizeof(ColdSummaryV3S) +
            uint64_t(hdr.pending_cap) * sizeof(PendingPredV3S) +
            uint64_t(hdr.protected_cap) * sizeof(ActRecordV3S) +
            uint64_t(hdr.remap_count) * sizeof(NodeRemapRecord) +
            sizeof(RegionParamsS3) * S3_NUM_REGIONS +
            sizeof(MicroProgramV3S) * S3_MAX_PROGS +
            sizeof(uint32_t) * S3_SEM_BUCKETS * S3_BUCKET_CAP +
            sizeof(uint32_t) * S3_SEM_BUCKETS * S3_BUCKET_CAP +
            sizeof(SemanticStatsV3S) +
            hdr.fine_sec.node_bytes +
            hdr.fine_sec.frontier_bytes +
            hdr.fine_sec.anchor_bytes;
        uint64_t pending_anchor_bytes = uint64_t(hdr.pending_cap) * sizeof(PendingSourceAnchor);
        bool has_pending_anchors = (hdr.payload_bytes == expected_bytes_legacy + pending_anchor_bytes);
        uint64_t expected_bytes = has_pending_anchors ? (expected_bytes_legacy + pending_anchor_bytes) : expected_bytes_legacy;

        if (hdr.payload_bytes != expected_bytes) return false;
        if (static_cast<uint64_t>(total_size) != sizeof(Sc19V4SHeader) + expected_bytes) return false;

        std::vector<uint8_t> payload(static_cast<size_t>(expected_bytes), uint8_t(0));
        f.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(expected_bytes));
        if (!f.good()) return false;

        uint64_t computed_hash = compute_sc19v4s_hash(hdr, payload.data(), payload.size());
        if (computed_hash != hdr.payload_fnv1a64) return false;

        // Verified! Now commit atomically to GPU
        if (!initialized || ctx.num_nodes != hdr.num_nodes ||
            ctx.num_frontiers != hdr.num_frontiers ||
            ctx.hot_act_cap != hdr.hot_act_cap ||
            ctx.cold_cap != hdr.cold_cap) {
            allocate_device_buffers(hdr.num_nodes, hdr.num_frontiers, hdr.hot_act_cap, hdr.cold_cap);
        } else {
            active_buf = 0u;
            CUDA_CHECK(cudaMemset(ctx.mailbox_count[0], 0, ctx.num_tiles * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(ctx.mailbox_count[1], 0, ctx.num_tiles * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(ctx.pending_cursor, 0, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(ctx.node_locks, 0, ctx.num_nodes * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(ctx.hot_locks, 0, ctx.hot_act_cap * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(ctx.cold_locks, 0, ctx.cold_cap * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(ctx.prot_locks, 0, S3_MAX_PROTECTED * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(ctx.fine_refine_hits, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(ctx.dir_overflow_count, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(ctx.evac_deferred, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(ctx.endogenous_imagined_acts, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(ctx.head_snaps, 0, ctx.num_frontiers * sizeof(HeadSnapshotV3S)));
        }

        size_t off = 0;
        auto upload_slice = [&](void* dst_dev, size_t nbytes) -> const uint8_t* {
            const uint8_t* ptr = payload.data() + off;
            if (nbytes > 0) {
                CUDA_CHECK(cudaMemcpy(dst_dev, ptr, nbytes, cudaMemcpyHostToDevice));
                off += nbytes;
                host_transfers++;
            }
            return ptr;
        };

        (void)upload_slice(ctx.nodes, size_t(hdr.num_nodes) * sizeof(NodeV3S));
        (void)upload_slice(ctx.frontiers, size_t(hdr.num_frontiers) * sizeof(FrontierV3S));
        const ActRecordV3S*   hot_ptr  = reinterpret_cast<const ActRecordV3S*>(upload_slice(ctx.hot_acts, size_t(hdr.hot_act_cap) * sizeof(ActRecordV3S)));
        const ColdSummaryV3S* cold_ptr = reinterpret_cast<const ColdSummaryV3S*>(upload_slice(ctx.cold_summaries, size_t(hdr.cold_cap) * sizeof(ColdSummaryV3S)));
        (void)upload_slice(ctx.pending_preds, size_t(hdr.pending_cap) * sizeof(PendingPredV3S));
        const ActRecordV3S*   prot_ptr = reinterpret_cast<const ActRecordV3S*>(upload_slice(ctx.protected_rare, size_t(hdr.protected_cap) * sizeof(ActRecordV3S)));
        (void)upload_slice(ctx.remaps, size_t(hdr.remap_count) * sizeof(NodeRemapRecord));
        (void)upload_slice(ctx.regions, sizeof(RegionParamsS3) * S3_NUM_REGIONS);
        (void)upload_slice(ctx.progs, sizeof(MicroProgramV3S) * S3_MAX_PROGS);
        (void)upload_slice(ctx.sem_node_buckets, sizeof(uint32_t) * S3_SEM_BUCKETS * S3_BUCKET_CAP);
        (void)upload_slice(ctx.cold_bucket_idx, sizeof(uint32_t) * S3_SEM_BUCKETS * S3_BUCKET_CAP);
        (void)upload_slice(ctx.stats, sizeof(SemanticStatsV3S));

        // Upload exact raw fp16 fine state & restore anchors
        ctx.use_fine_256 = (hdr.fine_sec.fine_dim == S3_FINE_DIM) ? 1u : 0u;
        if (hdr.fine_sec.node_bytes > 0ULL) {
            (void)upload_slice(ctx.node_z_fine, static_cast<size_t>(hdr.fine_sec.node_bytes));
        } else {
            CUDA_CHECK(cudaMemset(ctx.node_z_fine, 0, size_t(ctx.num_nodes) * S3_FINE_DIM * sizeof(__half)));
        }
        if (hdr.fine_sec.frontier_bytes > 0ULL) {
            (void)upload_slice(ctx.frontier_z_fine, static_cast<size_t>(hdr.fine_sec.frontier_bytes));
        } else {
            CUDA_CHECK(cudaMemset(ctx.frontier_z_fine, 0, size_t(ctx.num_frontiers) * S3_FINE_DIM * sizeof(__half)));
        }
        host_anchors.clear();
        if (hdr.fine_sec.anchor_bytes > 0ULL) {
            size_t n_anc = static_cast<size_t>(hdr.fine_sec.anchor_bytes / sizeof(SourceAnchorV3S));
            host_anchors.resize(n_anc);
            std::memcpy(host_anchors.data(), payload.data() + off, static_cast<size_t>(hdr.fine_sec.anchor_bytes));
            off += static_cast<size_t>(hdr.fine_sec.anchor_bytes);
        }

        if (has_pending_anchors) {
            (void)upload_slice(ctx.pending_anchors, static_cast<size_t>(pending_anchor_bytes));
        } else {
            CUDA_CHECK(cudaMemset(ctx.pending_anchors, 0, S3_MAX_PENDING * sizeof(PendingSourceAnchor)));
        }

        // Rebuild exact dynamically-sized retained directory from loaded hot/protected/cold records
        // and verify EVERY retained key is findable!
        if (!rebuild_retained_dir_host(hot_ptr, hdr.hot_act_cap, prot_ptr, hdr.protected_cap, cold_ptr, hdr.cold_cap)) {
            return false;
        }

        h_geom_meta = hdr.geom_meta;
        CUDA_CHECK(cudaMemcpy(ctx.geom_meta, &h_geom_meta, sizeof(GeometrySpaceMeta), cudaMemcpyHostToDevice));

        DeviceKeyCounters h_kc{};
        h_kc.lineage_id       = hdr.ns.lineage_id;
        h_kc.epoch            = hdr.ns.epoch;
        h_kc.next_node_seq    = hdr.ns.next_node_seq;
        h_kc.next_act_seq     = hdr.ns.next_act_seq;
        h_kc.next_traj_seq    = hdr.ns.next_traj_seq;
        h_kc.next_pred_seq    = hdr.ns.next_pred_seq;
        h_kc.next_evid_seq    = hdr.ns.next_evid_seq;
        h_kc.next_summary_seq = hdr.ns.next_summary_seq;
        CUDA_CHECK(cudaMemcpy(ctx.key_counters, &h_kc, sizeof(DeviceKeyCounters), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.hot_cursor, &hdr.hot_cursor, sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.cold_cursor, &hdr.cold_cursor, sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.protected_cursor, &hdr.protected_cursor, sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx.remap_count, &hdr.remap_count, sizeof(uint32_t), cudaMemcpyHostToDevice));
        unsigned long long wc = static_cast<unsigned long long>(hdr.world_cursor);
        CUDA_CHECK(cudaMemcpy(ctx.world_cursor, &wc, sizeof(unsigned long long), cudaMemcpyHostToDevice));
        host_transfers += 7ULL;
        sync();
        return true;
    }
};

// ============================================================================
// 11-Test GPU Semantic Acceptance Suite (G01–G11)
// ============================================================================
struct GpuTestResult {
    std::string id;
    std::string name;
    bool        passed = false;
    std::string detail;
};

static void h_make_basis(float out[S3_DIM], uint32_t idx, float scale = 1.0f) {
    h_vec_zero(out, S3_DIM);
    out[idx % S3_DIM] = scale;
}

static FrontierV3S make_host_frontier(
    uint64_t traj_key,
    uint32_t node_slot,
    const NodeV3S& nd,
    const float z[S3_DIM],
    const float vel[S3_DIM],
    const float ctx[S3_DIM],
    GeometryKey gk,
    uint64_t now_time)
{
    FrontierV3S f{};
    f.traj_key        = traj_key;
    f.head_ref        = HotRef{S3_INVALID_SLOT, 0u, KEY_NONE};
    f.cur_node_slot   = node_slot;
    f.cur_node_key    = nd.node_key;
    f.tile_id         = nd.tile_id;
    f.prog_id         = 0u;
    f.status          = FRONTIER_ACTIVE;
    f.branch_budget   = 2u;
    f.steps_done      = 0u;
    f.local_time      = now_time;
    f.next_ready_time = now_time;
    f.cadence_dt      = 1.0f;
    f.tau_sens        = 0.35f;
    f.omega_phase     = 0.25f;
    f.phase_acc       = 0.0f;
    f.energy          = 1.0f;
    f.priority        = 0.85f;
    f.uncertainty     = 0.50f;
    f.env_likelihood  = 0.50f;
    f.last_err        = 0.0f;
    f.geom_key        = gk;
    h_vec_copy(f.z_head, z, S3_DIM);
    h_vec_normalize(f.z_head, S3_DIM);
    h_vec_copy(f.vel_cur, vel, S3_DIM);
    h_vec_copy(f.ctx_carry, ctx, S3_DIM);
    h_vec_normalize(f.ctx_carry, S3_DIM);
    return f;
}

// G01: EmbeddingGemma-2 768D->256D/32D ingress & coarse-to-fine refinement on GPU
static GpuTestResult run_g01_eg2_coarse_to_fine(
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip,
    const std::string& ds_source)
{
    GpuTestResult tr{"G01", "eg2_ingress_and_coarse_to_fine_gpu", false, ""};
    ContinuumV3SCudaEngine eng;
    eng.init(256, 16, 128, 64, 101ULL, eg2, clip);

    // Tight threshold so only our two coarse-tied candidates enter the shortlist
    RegionParamsS3 reg = eng.fetch_region(0);
    reg.unmatched_thresh_sq = 0.08f;
    eng.upload_region(0, reg);

    float z_base[S3_DIM];
    if (eg2 && eg2->n > 0u) {
        h_vec_copy(z_base, &eg2->coarse_32[0], S3_DIM);
    } else {
        h_make_basis(z_base, 0);
    }
    h_vec_normalize(z_base, S3_DIM);

    // Ensure no unrelated node crowds the coarse 32D shortlist around z_base, then place Node 10 (target) & Node 11 (distractor)
    {
        std::vector<NodeV3S> all_nd(256);
        CUDA_CHECK(cudaMemcpy(all_nd.data(), eng.ctx.nodes, 256 * sizeof(NodeV3S), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < 256u; ++i) {
            if (i == 10u || i == 11u || all_nd[i].maturity != NODE_MATURE) continue;
            if (h_vec_dist_sq(all_nd[i].z_proto, z_base) < 0.12f) {
                all_nd[i].z_proto[30] += 0.65f;
                h_vec_normalize(all_nd[i].z_proto, S3_DIM);
            }
        }
        CUDA_CHECK(cudaMemcpy(eng.ctx.nodes, all_nd.data(), 256 * sizeof(NodeV3S), cudaMemcpyHostToDevice));
    }
    NodeV3S nd10 = eng.fetch_node(10);
    NodeV3S nd11 = eng.fetch_node(11);
    h_vec_copy(nd10.z_proto, z_base, S3_DIM);
    h_vec_copy(nd11.z_proto, z_base, S3_DIM);
    // Make Node 10 slightly perturbed in 32D so coarse-only would prefer Node 11, forcing 256D fine to win!
    nd10.z_proto[1] += 0.01f;
    h_vec_normalize(nd10.z_proto, S3_DIM);
    nd10.maturity = NODE_MATURE;
    nd11.maturity = NODE_MATURE;
    eng.upload_node(10, nd10);
    eng.upload_node(11, nd11);
    eng.index_node_in_sem_bucket_host(10, nd10.z_proto);
    eng.index_node_in_sem_bucket_host(11, nd11.z_proto);

    // Fine 256D: Node 10 matches query exactly; Node 11 is orthogonal in dims 32..255
    float fine_q[S3_FINE_DIM]{}, fine_10[S3_FINE_DIM]{}, fine_11[S3_FINE_DIM]{};
    for (uint32_t d = 0; d < S3_DIM; ++d) {
        fine_q[d]  = 0.25f * z_base[d];
        fine_10[d] = 0.25f * z_base[d];
        fine_11[d] = 0.25f * z_base[d];
    }
    for (uint32_t d = 32; d < 144; ++d) {
        fine_q[d]  = 1.0f;
        fine_10[d] = 1.0f;
    }
    for (uint32_t d = 144; d < S3_FINE_DIM; ++d) {
        fine_11[d] = 1.0f;
    }
    h_vec_normalize(fine_q, S3_FINE_DIM);
    h_vec_normalize(fine_10, S3_FINE_DIM);
    h_vec_normalize(fine_11, S3_FINE_DIM);
    eng.upload_node_fine(10, fine_10);
    eng.upload_node_fine(11, fine_11);

    float zero_v[S3_DIM]{};
    FrontierV3S f0 = make_host_frontier(1001ULL, 11u, nd11, z_base, zero_v, z_base, eng.h_geom_meta.key, 0ULL);
    eng.upload_frontier(0, f0);
    eng.upload_frontier_fine(0, fine_q);

    eng.step_wave(1ULL, 1u, true, false, 0ULL, 0u, nullptr);
    eng.sync();

    FrontierV3S f0_after = eng.fetch_frontier(0);
    SemanticStatsV3S st  = eng.fetch_stats();
    uint64_t fine_hits   = eng.fetch_fine_refine_hits();

    bool fine_won = (f0_after.cur_node_slot == 10u) && (fine_hits >= 1ULL);
    bool geom_ok  = (eng.h_geom_meta.key.space_id >= 1u && eng.h_geom_meta.native_fine_dim == S3_FINE_DIM);
    tr.passed = fine_won && geom_ok && (st.finite_ok == 1u);

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "source=%s resolved_slot=%u fine_refine_hits=%llu fine_knn_recall=%.4f proj_knn_recall=%.4f",
                  ds_source.c_str(), f0_after.cur_node_slot, (unsigned long long)fine_hits,
                  eng.h_geom_meta.fine_knn_recall, eng.h_geom_meta.proj_knn_recall);
    tr.detail = buf;
    return tr;
}

// G02: Context-conditioned z_hat_h1, conditional z_hat_h2, env_likelihood != priority
static GpuTestResult run_g02_context_h1_h2(
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip)
{
    GpuTestResult tr{"G02", "context_conditioned_h1_h2_gpu", false, ""};
    ContinuumV3SCudaEngine eng;
    eng.init(128, 16, 128, 64, 202ULL, eg2, clip);

    NodeV3S nd0 = eng.fetch_node(0);
    float velA[S3_DIM]{}, velB[S3_DIM]{}, ctxA[S3_DIM]{}, ctxB[S3_DIM]{};
    h_make_basis(velA, 1, 0.35f);
    h_make_basis(velB, 2, 0.35f);
    h_make_basis(ctxA, 1, 1.0f);
    h_make_basis(ctxB, 2, 1.0f);

    FrontierV3S fA = make_host_frontier(2001ULL, 0u, nd0, nd0.z_proto, velA, ctxA, eng.h_geom_meta.key, 0ULL);
    FrontierV3S fB = make_host_frontier(2002ULL, 0u, nd0, nd0.z_proto, velB, ctxB, eng.h_geom_meta.key, 0ULL);
    eng.upload_frontier(0, fA);
    eng.upload_frontier(1, fB);

    uint32_t pA = S3_INVALID_SLOT, pB = S3_INVALID_SLOT;
    eng.step_wave(1ULL, 1u, true, false, 201ULL, 0u, &pA);
    eng.step_wave(1ULL, 1u, true, false, 202ULL, 1u, &pB);

    bool slots_ok = (pA < S3_MAX_PENDING && pB < S3_MAX_PENDING);
    PendingPredV3S ppA = slots_ok ? eng.fetch_pending(pA) : PendingPredV3S{};
    PendingPredV3S ppB = slots_ok ? eng.fetch_pending(pB) : PendingPredV3S{};
    FrontierV3S fA_after = eng.fetch_frontier(0);

    float h1_div = h_vec_dist(ppA.z_hat_h1, ppB.z_hat_h1);
    // Check h2 is NOT naive linear extrapolation 2*h1 - z0
    float lin_h2[S3_DIM];
    for (uint32_t d = 0; d < S3_DIM; ++d) lin_h2[d] = 2.0f * ppA.z_hat_h1[d] - nd0.z_proto[d];
    h_vec_normalize(lin_h2, S3_DIM);
    float h2_nonlin = h_vec_dist(ppA.z_hat_h2, lin_h2);
    float prio_diff = std::fabs(ppA.env_likelihood - fA_after.priority);

    tr.passed = slots_ok &&
                (ppA.pred_key != KEY_NONE && ppA.committed == 1u) &&
                (h1_div > 0.02f) &&
                (h2_nonlin > 1e-3f) &&
                (prio_diff > 1e-3f);

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "h1_div=%.4f h2_nonlin=%.4f env_lik=%.4f priority=%.4f unc=%.4f",
                  h1_div, h2_nonlin, ppA.env_likelihood, fA_after.priority, ppA.uncertainty);
    tr.detail = buf;
    return tr;
}

// G03: GPU 5-source causal history ablations (own / nearby / other / cold / shuffle)
static GpuTestResult run_g03_causal_ablations(const std::string& ckpt_tmp) {
    GpuTestResult tr{"G03", "causal_history_ablations_gpu", false, ""};
    ContinuumV3SCudaEngine eng;
    eng.init(128, 16, 64, 64, 303ULL, nullptr, nullptr);

    float z0[S3_DIM], z1[S3_DIM];
    h_make_basis(z0, 0, 1.0f);
    h_vec_copy(z1, z0, S3_DIM);
    z1[1] = 0.25f;
    h_vec_normalize(z1, S3_DIM);

    NodeV3S nd0 = eng.fetch_node(0);
    NodeV3S nd1 = eng.fetch_node(1);
    h_vec_copy(nd0.z_proto, z0, S3_DIM);
    h_vec_copy(nd1.z_proto, z1, S3_DIM);
    eng.upload_node(0, nd0);
    eng.upload_node(1, nd1);
    eng.index_node_in_sem_bucket_host(0, z0);
    eng.index_node_in_sem_bucket_host(1, z1);

    // Seed 3 activations on GPU via test publish: (0) own ancestry, (1) nearby node, (2) other traj
    ActRecordV3S recs[3]{};
    uint32_t pub_flags[3] = {1u, 1u, 1u};
    // Own ancestry
    recs[0].traj_key      = 3001ULL;
    recs[0].orig_node_key = nd0.node_key;
    recs[0].orig_geom_key = eng.h_geom_meta.key;
    recs[0].local_time    = 1ULL;
    recs[0].provenance    = PROV_OBSERVED;
    recs[0].salience      = 0.85f;
    h_vec_copy(recs[0].z_visit, z0);
    h_make_basis(recs[0].vel_out, 3, 0.50f);
    h_vec_copy(recs[0].ctx_carry, z0);

    // Nearby node (Node 1)
    recs[1].traj_key      = 3001ULL;
    recs[1].orig_node_key = nd1.node_key;
    recs[1].orig_geom_key = eng.h_geom_meta.key;
    recs[1].local_time    = 1ULL;
    recs[1].provenance    = PROV_OBSERVED;
    recs[1].salience      = 0.85f;
    h_vec_copy(recs[1].z_visit, z1);
    h_make_basis(recs[1].vel_out, 4, 0.50f);
    h_vec_copy(recs[1].ctx_carry, z0);

    // Other trajectory
    recs[2].traj_key      = 3002ULL;
    recs[2].parent_a      = 99001ULL;
    recs[2].orig_node_key = nd0.node_key;
    recs[2].orig_geom_key = eng.h_geom_meta.key;
    recs[2].local_time    = 1ULL;
    recs[2].provenance    = PROV_OBSERVED;
    recs[2].salience      = 0.85f;
    h_vec_copy(recs[2].z_visit, z0);
    h_make_basis(recs[2].vel_out, 5, 0.50f);
    h_vec_copy(recs[2].ctx_carry, z0);

    ActRecordV3S* d_recs = nullptr;
    uint32_t* d_flags = nullptr;
    HotRef* d_refs = nullptr;
    HotRef h_refs[3]{};
    CUDA_CHECK(cudaMalloc(&d_recs, sizeof(recs)));
    CUDA_CHECK(cudaMalloc(&d_flags, sizeof(pub_flags)));
    CUDA_CHECK(cudaMalloc(&d_refs, sizeof(h_refs)));
    CUDA_CHECK(cudaMemcpy(d_recs, recs, sizeof(recs), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_flags, pub_flags, sizeof(pub_flags), cudaMemcpyHostToDevice));
    k_v3s_test_publish_batch<<<1, 1>>>(eng.ctx, d_recs, d_flags, 3u, d_refs);
    CUDA_CHECK(cudaMemcpy(h_refs, d_refs, sizeof(h_refs), cudaMemcpyDeviceToHost));
    cudaFree(d_recs); cudaFree(d_flags); cudaFree(d_refs);

    // Attach nearby ref to Node 1's hist_refs[0]
    nd1.hist_refs[0].hot_ref    = h_refs[1];
    nd1.hist_refs[0].flags      = PROV_OBSERVED;
    nd1.hist_refs[0].salience   = 0.85f;
    nd1.hist_refs[0].local_time = 1ULL;
    eng.upload_node(1, nd1);

    // Seed semantic-bucketed cold summary in cold_summaries[0]
    uint32_t sem_b = compute_sem_bucket(z0, eng.h_geom_meta.lsh_planes);
    ColdSummaryV3S cs{};
    cs.summary_key    = 88001ULL;
    cs.orig_node_key  = nd0.node_key;
    cs.rep_act_key    = 88002ULL;
    cs.geom_key       = eng.h_geom_meta.key;
    cs.coverage_count = 1u;
    cs.sem_bucket     = sem_b;
    cs.salience       = 0.80f;
    h_vec_copy(cs.z_rep, z0);
    h_make_basis(cs.vel_out_rep, 6, 0.50f);
    h_vec_copy(cs.ctx_rep, z0);
    CUDA_CHECK(cudaMemcpy(eng.ctx.cold_summaries, &cs, sizeof(cs), cudaMemcpyHostToDevice));
    uint32_t zero_slot = 0u;
    CUDA_CHECK(cudaMemcpy(eng.ctx.cold_bucket_idx + sem_b * S3_BUCKET_CAP, &zero_slot, sizeof(uint32_t), cudaMemcpyHostToDevice));
    uint32_t one_cur = 1u;
    CUDA_CHECK(cudaMemcpy(eng.ctx.cold_cursor, &one_cur, sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Setup Frontier 0 with own head_ref = h_refs[0]
    float zero_v[S3_DIM]{};
    FrontierV3S f0 = make_host_frontier(3001ULL, 0u, nd0, z0, zero_v, z0, eng.h_geom_meta.key, 1ULL);
    f0.head_ref = h_refs[0];
    eng.upload_frontier(0, f0);

    // Reset stats to 0 before saving clean baseline checkpoint
    SemanticStatsV3S clean_st{};
    clean_st.law_version = 1u;
    clean_st.finite_ok   = 1u;
    CUDA_CHECK(cudaMemcpy(eng.ctx.stats, &clean_st, sizeof(clean_st), cudaMemcpyHostToDevice));
    eng.save_sc19v4s(ckpt_tmp);

    auto run_with_ablation = [&](const CausalAblationConfig& ab, PendingPredV3S& out_pp, SemanticStatsV3S& out_st) {
        eng.load_sc19v4s(ckpt_tmp);
        eng.set_ablation(ab);
        uint32_t pslot = S3_INVALID_SLOT;
        eng.step_wave(2ULL, 1u, true, false, 0ULL, 0u, &pslot);
        out_pp = (pslot < S3_MAX_PENDING) ? eng.fetch_pending(pslot) : PendingPredV3S{};
        out_st = eng.fetch_stats();
    };

    PendingPredV3S pp_base{}, pp_own{}, pp_near{}, pp_other{}, pp_cold{}, pp_shuf{};
    SemanticStatsV3S st_base{}, st_own{}, st_near{}, st_other{}, st_cold{}, st_shuf{};

    run_with_ablation(CausalAblationConfig{}, pp_base, st_base);
    { CausalAblationConfig a{}; a.disable_own_hist = 1u;        run_with_ablation(a, pp_own,   st_own);   }
    { CausalAblationConfig a{}; a.disable_nearby_hist = 1u;     run_with_ablation(a, pp_near,  st_near);  }
    { CausalAblationConfig a{}; a.disable_other_traj_hist = 1u; run_with_ablation(a, pp_other, st_other); }
    { CausalAblationConfig a{}; a.disable_cold_hist = 1u;       run_with_ablation(a, pp_cold,  st_cold);  }
    { CausalAblationConfig a{}; a.shuffle_hist_factors = 1u;    run_with_ablation(a, pp_shuf,  st_shuf);  }

    float shuf_shift = h_vec_dist(pp_base.z_hat_h1, pp_shuf.z_hat_h1);
    float own_shift  = h_vec_dist(pp_base.z_hat_h1, pp_own.z_hat_h1);

    bool base_ok = (st_base.own_hist_factors_used > 0 && st_base.nearby_node_factors_used > 0 &&
                    st_base.other_traj_factors_used > 0 && st_base.cold_summary_hits > 0);
    bool abl_ok  = (st_own.own_hist_factors_used == 0 &&
                    st_near.nearby_node_factors_used == 0 &&
                    st_other.other_traj_factors_used == 0 &&
                    st_cold.cold_summary_hits == 0 &&
                    shuf_shift > 1e-3f && own_shift > 1e-3f);
    tr.passed = base_ok && abl_ok;

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "base(own=%llu near=%llu other=%llu cold=%llu) own_shift=%.4f shuf_shift=%.4f",
                  (unsigned long long)st_base.own_hist_factors_used,
                  (unsigned long long)st_base.nearby_node_factors_used,
                  (unsigned long long)st_base.other_traj_factors_used,
                  (unsigned long long)st_base.cold_summary_hits,
                  own_shift, shuf_shift);
    tr.detail = buf;
    return tr;
}

// G04: Cross-tile semantic LSH hit on GPU (Tile 0 -> Tile 1)
static GpuTestResult run_g04_cross_tile_lsh() {
    GpuTestResult tr{"G04", "cross_tile_semantic_lsh_gpu", false, ""};
    ContinuumV3SCudaEngine eng;
    eng.init(512, 16, 64, 64, 404ULL, nullptr, nullptr);

    float z0[S3_DIM], z1[S3_DIM];
    h_make_basis(z0, 0, 1.0f);
    h_vec_copy(z1, z0, S3_DIM);
    z1[1] = 0.20f;
    h_vec_normalize(z1, S3_DIM);

    // Node 0 in Tile 0, Node 300 in Tile 1
    NodeV3S nd0   = eng.fetch_node(0);
    NodeV3S nd300 = eng.fetch_node(300);
    h_vec_copy(nd0.z_proto, z0, S3_DIM);
    h_vec_copy(nd300.z_proto, z1, S3_DIM);
    nd300.maturity = NODE_MATURE;
    eng.upload_node(0, nd0);
    eng.upload_node(300, nd300);
    eng.index_node_in_sem_bucket_host(0, z0);
    eng.index_node_in_sem_bucket_host(300, z1);

    // Publish an activation on Node 300 (Tile 1)
    ActRecordV3S rec{};
    rec.traj_key      = 4001ULL;
    rec.orig_node_key = nd300.node_key;
    rec.orig_geom_key = eng.h_geom_meta.key;
    rec.local_time    = 1ULL;
    rec.provenance    = PROV_OBSERVED;
    rec.salience      = 0.90f;
    h_vec_copy(rec.z_visit, z1);
    h_make_basis(rec.vel_out, 7, 0.50f);
    h_vec_copy(rec.ctx_carry, z0);

    ActRecordV3S* d_rec = nullptr;
    uint32_t* d_flg = nullptr;
    HotRef* d_ref = nullptr;
    uint32_t one = 1u;
    HotRef href{};
    CUDA_CHECK(cudaMalloc(&d_rec, sizeof(rec)));
    CUDA_CHECK(cudaMalloc(&d_flg, sizeof(one)));
    CUDA_CHECK(cudaMalloc(&d_ref, sizeof(href)));
    CUDA_CHECK(cudaMemcpy(d_rec, &rec, sizeof(rec), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_flg, &one, sizeof(one), cudaMemcpyHostToDevice));
    k_v3s_test_publish_batch<<<1, 1>>>(eng.ctx, d_rec, d_flg, 1u, d_ref);
    CUDA_CHECK(cudaMemcpy(&href, d_ref, sizeof(href), cudaMemcpyDeviceToHost));
    cudaFree(d_rec); cudaFree(d_flg); cudaFree(d_ref);

    nd300.hist_refs[0].hot_ref    = href;
    nd300.hist_refs[0].flags      = PROV_OBSERVED;
    nd300.hist_refs[0].salience   = 0.90f;
    nd300.hist_refs[0].local_time = 1ULL;
    eng.upload_node(300, nd300);

    float zero_v[S3_DIM]{};
    FrontierV3S f0 = make_host_frontier(4001ULL, 0u, nd0, z0, zero_v, z0, eng.h_geom_meta.key, 1ULL);
    eng.upload_frontier(0, f0);

    eng.step_wave(2ULL, 1u, true, false, 0ULL, 0u, nullptr);
    eng.sync();
    SemanticStatsV3S st = eng.fetch_stats();

    tr.passed = (st.cross_tile_nearby_hits > 0ULL && st.cross_tile_msgs > 0ULL);
    char buf[192];
    std::snprintf(buf, sizeof(buf), "cross_tile_nearby_hits=%llu cross_tile_msgs=%llu",
                  (unsigned long long)st.cross_tile_nearby_hits,
                  (unsigned long long)st.cross_tile_msgs);
    tr.detail = buf;
    return tr;
}

// G05: Unmatched hypothesis & tentative -> mature morphogenesis on GPU
static GpuTestResult run_g05_unmatched_and_morphogenesis() {
    GpuTestResult tr{"G05", "unmatched_hypothesis_and_morphogenesis_gpu", false, ""};
    ContinuumV3SCudaEngine eng;
    eng.init(128, 16, 64, 64, 505ULL, nullptr, nullptr);

    // Ensure all initial mature nodes have z_proto[31] == 0 so e_31 is strictly unmatched
    std::vector<NodeV3S> h_nodes(128);
    CUDA_CHECK(cudaMemcpy(h_nodes.data(), eng.ctx.nodes, 128 * sizeof(NodeV3S), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < 128; ++i) {
        if (h_nodes[i].maturity == NODE_MATURE) {
            h_nodes[i].z_proto[31] = 0.0f;
            h_vec_normalize(h_nodes[i].z_proto, S3_DIM);
        }
    }
    CUDA_CHECK(cudaMemcpy(eng.ctx.nodes, h_nodes.data(), 128 * sizeof(NodeV3S), cudaMemcpyHostToDevice));

    RegionParamsS3 reg = eng.fetch_region(0);
    reg.unmatched_thresh_sq = 0.15f;
    eng.upload_region(0, reg);

    float z_nov[S3_DIM], zero_v[S3_DIM]{};
    h_make_basis(z_nov, 31, 1.0f);
    FrontierV3S f0 = make_host_frontier(5001ULL, 0u, h_nodes[0], z_nov, zero_v, z_nov, eng.h_geom_meta.key, 0ULL);
    eng.upload_frontier(0, f0);

    // Step 1: UNMATCHED -> resolved_node_key == 0 -> sprouts NODE_TENTATIVE
    uint32_t p1 = S3_INVALID_SLOT;
    eng.step_wave(1ULL, 1u, true, false, 501ULL, 0u, &p1);
    PendingPredV3S pp1 = (p1 < S3_MAX_PENDING) ? eng.fetch_pending(p1) : PendingPredV3S{};
    FrontierV3S f_after1 = eng.fetch_frontier(0);
    uint32_t sprouted_slot = f_after1.cur_node_slot;
    NodeV3S sprouted_nd = (sprouted_slot < 128u) ? eng.fetch_node(sprouted_slot) : NodeV3S{};
    bool step1_ok = (pp1.resolved_node_key == KEY_NONE) &&
                    (sprouted_slot < 128u && sprouted_nd.maturity == NODE_TENTATIVE);

    // Steps 2 & 3: revisit sprouted node -> useful_hits reaches 3 -> NODE_MATURE
    eng.step_wave(2ULL, 1u, true, false, 0ULL, 0u, nullptr);
    eng.step_wave(3ULL, 1u, true, false, 0ULL, 0u, nullptr);
    eng.sync();

    NodeV3S matured_nd = (sprouted_slot < 128u) ? eng.fetch_node(sprouted_slot) : NodeV3S{};
    SemanticStatsV3S st = eng.fetch_stats();

    tr.passed = step1_ok &&
                (st.unmatched_predictions >= 1ULL) &&
                (st.nodes_sprouted_tentative >= 1ULL) &&
                (st.nodes_matured >= 1ULL) &&
                (matured_nd.maturity == NODE_MATURE);

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "unmatched=%llu sprouted=%llu matured=%llu sprouted_slot=%u final_mat=%u",
                  (unsigned long long)st.unmatched_predictions,
                  (unsigned long long)st.nodes_sprouted_tentative,
                  (unsigned long long)st.nodes_matured,
                  sprouted_slot, matured_nd.maturity);
    tr.detail = buf;
    return tr;
}

// G06: Weak branch independent cadence & true 2-parent DAG convergence on GPU
static GpuTestResult run_g06_weak_cadence_and_convergence() {
    GpuTestResult tr{"G06", "weak_branch_cadence_and_dag_convergence_gpu", false, ""};
    ContinuumV3SCudaEngine eng;
    eng.init(128, 16, 128, 64, 606ULL, nullptr, nullptr);

    // Lower fork_thresh on prog 0 so Frontier 0 forks a weak branch on step 1
    MicroProgramV3S p0 = make_default_program_s3(0u, 1u);
    p0.fork_thresh = 0.10f;
    p0.program_hash = hash_program_s3(p0);
    CUDA_CHECK(cudaMemcpy(eng.ctx.progs, &p0, sizeof(p0), cudaMemcpyHostToDevice));

    NodeV3S nd0 = eng.fetch_node(0);
    float vel0[S3_DIM]{};
    h_make_basis(vel0, 1, 0.15f);
    FrontierV3S f0 = make_host_frontier(6001ULL, 0u, nd0, nd0.z_proto, vel0, nd0.z_proto, eng.h_geom_meta.key, 0ULL);
    eng.upload_frontier(0, f0);

    // Step at t = 1..10 honoring next_ready_time
    for (uint64_t t = 1ULL; t <= 10ULL; ++t) {
        eng.step_wave(t, 1u, false, false, 0ULL, 0xFFFFFFFFu, nullptr);
    }
    eng.sync();

    SemanticStatsV3S st1 = eng.fetch_stats();
    FrontierV3S f0_end = eng.fetch_frontier(0);
    uint32_t weak_idx = S3_INVALID_SLOT;
    FrontierV3S f_weak{};
    for (uint32_t i = 1; i < 16u; ++i) {
        FrontierV3S fi = eng.fetch_frontier(i);
        if (fi.status == FRONTIER_WEAK || fi.cadence_dt > 1.8f) {
            weak_idx = i;
            f_weak = fi;
            break;
        }
    }
    bool weak_ok = (st1.weak_branches_spawned >= 1ULL) &&
                   (weak_idx != S3_INVALID_SLOT) &&
                   (f_weak.cadence_dt > f0_end.cadence_dt * 2.0f) &&
                   (f0_end.steps_done > f_weak.steps_done) &&
                   (f_weak.steps_done >= 1u);

    // Part B: Causal-only 2-parent DAG convergence from previous-wave d_head_snaps
    // Isolated engine so only fA (slot 8) and fB (slot 9) are present
    ContinuumV3SCudaEngine eng_conv;
    eng_conv.init(128, 16, 128, 64, 607ULL, nullptr, nullptr);
    NodeV3S ndc0 = eng_conv.fetch_node(0);

    float zc[S3_DIM], zv_zero[S3_DIM]{}, zv_causal[S3_DIM]{};
    h_make_basis(zc, 0, 1.0f);
    h_make_basis(zv_causal, 2, 0.35f);

    // B1: Mere proximity encounter (fB has zero velocity -> parent_b MUST be KEY_NONE!)
    FrontierV3S fA = make_host_frontier(6101ULL, 0u, ndc0, zc, zv_zero, zc, eng_conv.h_geom_meta.key, 20ULL);
    FrontierV3S fB = make_host_frontier(6102ULL, 0u, ndc0, zc, zv_zero, zc, eng_conv.h_geom_meta.key, 20ULL);
    fA.head_ref = HotRef{0u, 1u, 61001ULL};
    fB.head_ref = HotRef{1u, 1u, 61002ULL};
    fA.branch_budget = 0u;
    fB.branch_budget = 0u;
    eng_conv.upload_frontier(8, fA);
    eng_conv.upload_frontier(9, fB);

    eng_conv.step_wave(21ULL, 1u, true, false, 0ULL, 8u, nullptr);
    eng_conv.sync();

    FrontierV3S fA_prox = eng_conv.fetch_frontier(8);
    ActRecordV3S prox_rec = (fA_prox.head_ref.slot < eng_conv.ctx.hot_act_cap)
                          ? eng_conv.fetch_hot_act(fA_prox.head_ref.slot) : ActRecordV3S{};
    bool prox_ok = (prox_rec.parent_b == KEY_NONE) && ((prox_rec.provenance & PROV_CONVERGENCE) == 0u);

    // B2: Causal velocity contribution (fB has nonzero vel_cur -> d_head_snaps contributes -> parent_b == 61002!)
    h_vec_copy(fB.vel_cur, zv_causal, S3_DIM);
    eng_conv.upload_frontier(8, fA);
    eng_conv.upload_frontier(9, fB);

    eng_conv.step_wave(22ULL, 1u, true, false, 0ULL, 8u, nullptr);
    eng_conv.sync();

    FrontierV3S fA_after = eng_conv.fetch_frontier(8);
    ActRecordV3S conv_rec = (fA_after.head_ref.slot < eng_conv.ctx.hot_act_cap)
                          ? eng_conv.fetch_hot_act(fA_after.head_ref.slot) : ActRecordV3S{};
    SemanticStatsV3S st2 = eng_conv.fetch_stats();

    bool conv_ok = prox_ok &&
                   (st2.convergences_created >= 1ULL) &&
                   ((conv_rec.provenance & PROV_CONVERGENCE) != 0u) &&
                   (conv_rec.parent_a == 61001ULL) &&
                   (conv_rec.parent_b == 61002ULL) &&
                   (conv_rec.parent_a != conv_rec.parent_b);

    tr.passed = weak_ok && conv_ok;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "weak_spawned=%llu parent_steps=%u weak_steps=%u weak_dt=%.2f prox_pb=%llu conv=%llu pa=%llu pb=%llu",
                  (unsigned long long)st1.weak_branches_spawned, f0_end.steps_done, f_weak.steps_done,
                  f_weak.cadence_dt, (unsigned long long)prox_rec.parent_b,
                  (unsigned long long)st2.convergences_created,
                  (unsigned long long)conv_rec.parent_a, (unsigned long long)conv_rec.parent_b);
    tr.detail = buf;
    return tr;
}

// G07: Delayed grounding, wrong/dup/expired rejection & silence = 0 grounding on GPU
static GpuTestResult run_g07_grounding_and_silence() {
    GpuTestResult tr{"G07", "delayed_grounding_rejections_and_silence_gpu", false, ""};
    ContinuumV3SCudaEngine eng;
    eng.init(128, 16, 128, 64, 707ULL, nullptr, nullptr);

    NodeV3S nd0 = eng.fetch_node(0);
    float vel0[S3_DIM]{};
    h_make_basis(vel0, 2, 0.20f);
    FrontierV3S f0 = make_host_frontier(7001ULL, 0u, nd0, nd0.z_proto, vel0, nd0.z_proto, eng.h_geom_meta.key, 0ULL);
    eng.upload_frontier(0, f0);

    // Commit prediction with corr_id = 777
    uint32_t pslot = S3_INVALID_SLOT;
    eng.step_wave(1ULL, 1u, true, false, 777ULL, 0u, &pslot);
    PendingPredV3S pp = eng.fetch_pending(pslot);

    // 5 silence steps -> zero fabricated ground truth!
    for (uint64_t t = 2ULL; t <= 6ULL; ++t) {
        eng.step_silence(t, 1u);
    }
    eng.sync();
    SemanticStatsV3S st_sil = eng.fetch_stats();
    bool silence_ok = (st_sil.silence_transitions > 0ULL && st_sil.outcomes_grounded == 0ULL);

    // Wrong corr_id
    OrganPacketV3S wrong_pkt{};
    wrong_pkt.corr_id   = 9999ULL;
    wrong_pkt.geom_key  = eng.h_geom_meta.key;
    wrong_pkt.direction = 1u;
    wrong_pkt.obs_time  = pp.expected_time;
    h_vec_copy(wrong_pkt.z_vec, pp.z_hat_h1);
    eng.ingest_packets({wrong_pkt});

    // Wrong horizon (target_horizon = 3 > 2 -> must reject!)
    OrganPacketV3S wrong_h_pkt = wrong_pkt;
    wrong_h_pkt.corr_id         = 0ULL;
    wrong_h_pkt.target_pred_key = pp.pred_key;
    wrong_h_pkt.target_horizon  = 3u;
    eng.ingest_packets({wrong_h_pkt});

    // Wrong prompt_profile_hash -> must reject!
    OrganPacketV3S wrong_prof_pkt = wrong_pkt;
    wrong_prof_pkt.corr_id             = 0ULL;
    wrong_prof_pkt.target_pred_key     = pp.pred_key;
    wrong_prof_pkt.target_horizon      = 1u;
    wrong_prof_pkt.prompt_profile_hash = eng.h_geom_meta.prompt_profile_hash ^ 0x12345678u;
    if (wrong_prof_pkt.prompt_profile_hash == 0u) wrong_prof_pkt.prompt_profile_hash = 1u;
    eng.ingest_packets({wrong_prof_pkt});

    // Valid grounding within window via exact (target_pred_key, target_horizon=1) + matching prompt_profile_hash
    OrganPacketV3S valid_pkt = wrong_pkt;
    valid_pkt.corr_id             = 777ULL;
    valid_pkt.target_pred_key     = pp.pred_key;
    valid_pkt.target_horizon      = 1u;
    valid_pkt.prompt_profile_hash = eng.h_geom_meta.prompt_profile_hash;
    h_make_basis(valid_pkt.z_vec, 4, 1.0f);
    eng.ingest_packets({valid_pkt});
    eng.sync();
    PendingPredV3S pp_grounded = eng.fetch_pending(pslot);

    // Duplicate grounding (must reject and keep z_observed immutable)
    OrganPacketV3S dup_pkt = valid_pkt;
    h_make_basis(dup_pkt.z_vec, 9, 1.0f);
    eng.ingest_packets({dup_pkt});
    eng.sync();
    PendingPredV3S pp_after_dup = eng.fetch_pending(pslot);
    bool immut_obs = (h_vec_dist(pp_grounded.z_observed, pp_after_dup.z_observed) < 1e-6f);

    // Second prediction that expires
    uint32_t pslot2 = S3_INVALID_SLOT;
    eng.step_wave(10ULL, 1u, true, false, 778ULL, 0u, &pslot2);
    PendingPredV3S pp2 = eng.fetch_pending(pslot2);
    OrganPacketV3S late_pkt = valid_pkt;
    late_pkt.target_pred_key = pp2.pred_key;
    late_pkt.corr_id         = 778ULL;
    late_pkt.obs_time        = pp2.expected_time + uint64_t(pp2.accept_window) + 10ULL;
    eng.ingest_packets({late_pkt});

    // Ambiguous legacy corr_id: two PEND_COMMITTED entries sharing corr_id = 779 -> must reject!
    uint32_t pslot3a = S3_INVALID_SLOT, pslot3b = S3_INVALID_SLOT;
    eng.step_wave(15ULL, 1u, true, false, 779ULL, 0u, &pslot3a);
    eng.step_wave(16ULL, 1u, true, false, 779ULL, 0u, &pslot3b);
    PendingPredV3S pp3a = eng.fetch_pending(pslot3a);
    OrganPacketV3S ambig_pkt{};
    ambig_pkt.corr_id             = 779ULL;
    ambig_pkt.target_pred_key     = KEY_NONE; // legacy corr_id lookup
    ambig_pkt.target_horizon      = 1u;
    ambig_pkt.prompt_profile_hash = eng.h_geom_meta.prompt_profile_hash;
    ambig_pkt.geom_key            = eng.h_geom_meta.key;
    ambig_pkt.direction           = 1u;
    ambig_pkt.obs_time            = pp3a.expected_time;
    h_vec_copy(ambig_pkt.z_vec, pp3a.z_hat_h1);
    eng.ingest_packets({ambig_pkt});
    eng.sync();

    SemanticStatsV3S st = eng.fetch_stats();
    tr.passed = silence_ok && immut_obs &&
                (st.outcomes_grounded == 1ULL) &&
                (st.evid_rejected_wrong == 4ULL) &&
                (st.evid_rejected_dup == 1ULL) &&
                (st.evid_rejected_expired == 1ULL);

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "silence_tr=%llu grounded=%llu rej_wrong=%llu rej_dup=%llu rej_exp=%llu immut=%d",
                  (unsigned long long)st_sil.silence_transitions,
                  (unsigned long long)st.outcomes_grounded,
                  (unsigned long long)st.evid_rejected_wrong,
                  (unsigned long long)st.evid_rejected_dup,
                  (unsigned long long)st.evid_rejected_expired,
                  int(immut_obs));
    tr.detail = buf;
    return tr;
}

// G08: Read-only retro reactivation, immutable evidence & expired retro miss on GPU
static GpuTestResult run_g08_retro_and_expired_miss() {
    GpuTestResult tr{"G08", "retro_readonly_immutable_and_expired_miss_gpu", false, ""};
    ContinuumV3SCudaEngine eng;
    eng.init(128, 16, 128, 64, 808ULL, nullptr, nullptr);

    NodeV3S nd0 = eng.fetch_node(0);
    float vel0[S3_DIM]{};
    h_make_basis(vel0, 1, 0.15f);
    FrontierV3S f0 = make_host_frontier(8001ULL, 0u, nd0, nd0.z_proto, vel0, nd0.z_proto, eng.h_geom_meta.key, 0ULL);
    eng.upload_frontier(0, f0);

    uint32_t pslot = S3_INVALID_SLOT;
    eng.step_wave(1ULL, 1u, true, false, 888ULL, 0u, &pslot);
    PendingPredV3S pp = eng.fetch_pending(pslot);
    FrontierV3S f0_s1 = eng.fetch_frontier(0);
    ActRecordV3S orig_act = eng.fetch_hot_act(f0_s1.head_ref.slot);

    // Send strongly contradicting observation (-z_hat_h1 => L2 error = 2.0 > retro_thresh)
    OrganPacketV3S contra{};
    contra.corr_id   = 888ULL;
    contra.geom_key  = eng.h_geom_meta.key;
    contra.direction = 1u;
    contra.obs_time  = pp.expected_time;
    for (uint32_t d = 0; d < S3_DIM; ++d) contra.z_vec[d] = -pp.z_hat_h1[d];
    eng.ingest_packets({contra});
    eng.sync();

    PendingPredV3S pp_g = eng.fetch_pending(pslot);
    // Step the spawned retro frontier
    eng.step_wave(pp.expected_time + 2ULL, 1u, true, false, 0ULL, 0xFFFFFFFFu, nullptr);
    eng.sync();

    ActRecordV3S orig_act_after = eng.fetch_hot_act(f0_s1.head_ref.slot);
    PendingPredV3S pp_g_after   = eng.fetch_pending(pslot);
    bool act_immut = (orig_act_after.act_key == orig_act.act_key) &&
                     (h_vec_dist(orig_act_after.z_visit, orig_act.z_visit) < 1e-6f);
    bool obs_immut = (h_vec_dist(pp_g_after.z_observed, pp_g.z_observed) < 1e-6f);

    // Second contradicting prediction whose source_act_key is expired/missing -> retro_expired_misses++
    uint32_t pslot2 = S3_INVALID_SLOT;
    eng.step_wave(20ULL, 1u, true, false, 889ULL, 0u, &pslot2);
    PendingPredV3S pp2 = eng.fetch_pending(pslot2);
    pp2.source_act_key = 0xDEAD000000001234ULL; // missing/expired key
    eng.upload_pending(pslot2, pp2);

    OrganPacketV3S contra2 = contra;
    contra2.corr_id  = 889ULL;
    contra2.obs_time = pp2.expected_time;
    for (uint32_t d = 0; d < S3_DIM; ++d) contra2.z_vec[d] = -pp2.z_hat_h1[d];
    eng.ingest_packets({contra2});
    eng.sync();

    SemanticStatsV3S st = eng.fetch_stats();
    tr.passed = (st.retro_branches_created >= 1ULL) &&
                (st.retro_expired_misses >= 1ULL) &&
                act_immut && obs_immut;

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "retro_created=%llu retro_exp_miss=%llu act_immut=%d obs_immut=%d",
                  (unsigned long long)st.retro_branches_created,
                  (unsigned long long)st.retro_expired_misses,
                  int(act_immut), int(obs_immut));
    tr.detail = buf;
    return tr;
}

// G09: Forced hot-ring wrap zero-aliasing (RESOLVE_EXPIRED) + ProtectedRareStore + cold hit + unpub guard
static GpuTestResult run_g09_wrap_zero_aliasing_and_tiers() {
    GpuTestResult tr{"G09", "forced_wrap_zero_aliasing_protected_and_cold_gpu", false, ""};
    ContinuumV3SCudaEngine eng;
    eng.init(64, 8, 16, 32, 909ULL, nullptr, nullptr);

    std::vector<ActRecordV3S> batch(28, ActRecordV3S{});
    std::vector<uint32_t> flags(28, 1u);
    float z0[S3_DIM];
    h_make_basis(z0, 0, 1.0f);

    // 0: low-salience -> should EXPIRE on wrap
    batch[0].orig_geom_key = eng.h_geom_meta.key;
    batch[0].provenance    = PROV_IMAGINED;
    batch[0].salience      = 0.15f;
    h_vec_copy(batch[0].z_visit, z0);

    // 1: PROV_PINNED_RARE -> should evacuate to ProtectedRareStore (RESOLVE_EXACT)
    batch[1].orig_geom_key = eng.h_geom_meta.key;
    batch[1].provenance    = PROV_OBSERVED | PROV_PINNED_RARE;
    batch[1].salience      = 0.95f;
    h_vec_copy(batch[1].z_visit, z0);

    // 2: high-salience PROV_OBSERVED -> should compress to ColdSummaryStore (RESOLVE_SUMMARY)
    batch[2].orig_geom_key = eng.h_geom_meta.key;
    batch[2].provenance    = PROV_OBSERVED;
    batch[2].salience      = 0.85f;
    h_vec_copy(batch[2].z_visit, z0);

    // 3..26: 24 low-salience fillers to force full wrap of 16-slot hot ring
    for (size_t i = 3; i < 27; ++i) {
        batch[i].orig_geom_key = eng.h_geom_meta.key;
        batch[i].provenance    = PROV_IMAGINED;
        batch[i].salience      = 0.10f;
        h_vec_copy(batch[i].z_visit, z0);
    }

    // 27: unpublished guard record (pub_state = 0 -> RESOLVE_NOT_YET_PUBLISHED)
    batch[27].orig_geom_key = eng.h_geom_meta.key;
    batch[27].provenance    = PROV_IMAGINED;
    batch[27].salience      = 0.50f;
    h_vec_copy(batch[27].z_visit, z0);
    flags[27] = 0u;

    ActRecordV3S* d_recs = nullptr;
    uint32_t* d_flgs = nullptr;
    HotRef* d_refs = nullptr;
    std::vector<HotRef> h_refs(28);
    CUDA_CHECK(cudaMalloc(&d_recs, 28 * sizeof(ActRecordV3S)));
    CUDA_CHECK(cudaMalloc(&d_flgs, 28 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_refs, 28 * sizeof(HotRef)));
    CUDA_CHECK(cudaMemcpy(d_recs, batch.data(), 28 * sizeof(ActRecordV3S), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_flgs, flags.data(), 28 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    k_v3s_test_publish_batch<<<1, 1>>>(eng.ctx, d_recs, d_flgs, 28u, d_refs);
    CUDA_CHECK(cudaMemcpy(h_refs.data(), d_refs, 28 * sizeof(HotRef), cudaMemcpyDeviceToHost));
    cudaFree(d_recs); cudaFree(d_flgs); cudaFree(d_refs);

    // Resolve {ref_expire, ref_rare, ref_cold, ref_unpub} on GPU
    HotRef q_refs[4] = { h_refs[0], h_refs[1], h_refs[2], h_refs[27] };
    HotRef* d_q = nullptr;
    uint32_t* d_st = nullptr;
    ActKey* d_keys = nullptr;
    uint32_t h_st[4]{};
    ActKey h_keys[4]{};
    CUDA_CHECK(cudaMalloc(&d_q, sizeof(q_refs)));
    CUDA_CHECK(cudaMalloc(&d_st, sizeof(h_st)));
    CUDA_CHECK(cudaMalloc(&d_keys, sizeof(h_keys)));
    CUDA_CHECK(cudaMemcpy(d_q, q_refs, sizeof(q_refs), cudaMemcpyHostToDevice));
    k_v3s_test_resolve_refs<<<1, 4>>>(eng.ctx, d_q, 4u, d_st, d_keys);
    CUDA_CHECK(cudaMemcpy(h_st, d_st, sizeof(h_st), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_keys, d_keys, sizeof(h_keys), cudaMemcpyDeviceToHost));
    cudaFree(d_q); cudaFree(d_st); cudaFree(d_keys);

    SemanticStatsV3S st = eng.fetch_stats();
    bool ok = (h_st[0] == RESOLVE_EXPIRED && h_keys[0] == KEY_NONE) &&
              (h_st[1] == RESOLVE_EXACT   && h_keys[1] == h_refs[1].expected_key) &&
              (h_st[2] == RESOLVE_SUMMARY && h_keys[2] == h_refs[2].expected_key) &&
              (h_st[3] == RESOLVE_NOT_YET_PUBLISHED) &&
              (st.protected_rare_saved >= 1ULL) &&
              (st.cold_summaries_written >= 1ULL) &&
              (st.cold_summary_hits >= 1ULL) &&
              (st.unpublished_guards >= 1ULL);
    tr.passed = ok;

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "st=[%u,%u,%u,%u] prot_saved=%llu cold_w=%llu cold_hits=%llu unpub=%llu",
                  h_st[0], h_st[1], h_st[2], h_st[3],
                  (unsigned long long)st.protected_rare_saved,
                  (unsigned long long)st.cold_summaries_written,
                  (unsigned long long)st.cold_summary_hits,
                  (unsigned long long)st.unpublished_guards);
    tr.detail = buf;
    return tr;
}

// G10: 6D modulation & Design D MicroProgramV3S behavioral effect + invalid program rejection
static GpuTestResult run_g10_modulation_and_microprogram() {
    GpuTestResult tr{"G10", "modulation_microprogram_behavior_and_reject_gpu", false, ""};
    ContinuumV3SCudaEngine engA, engB;
    engA.init(128, 16, 64, 64, 1010ULL, nullptr, nullptr);
    engB.init(128, 16, 64, 64, 1010ULL, nullptr, nullptr);

    NodeV3S nd0 = engA.fetch_node(0);
    float vel0[S3_DIM]{};
    h_make_basis(vel0, 3, 0.30f);
    FrontierV3S f0 = make_host_frontier(10001ULL, 0u, nd0, nd0.z_proto, vel0, nd0.z_proto, engA.h_geom_meta.key, 0ULL);
    engA.upload_frontier(0, f0);
    engB.upload_frontier(0, f0);

    // Run A: baseline
    uint32_t pA = S3_INVALID_SLOT;
    engA.step_wave(1ULL, 1u, true, false, 0ULL, 0u, &pA);
    FrontierV3S fA = engA.fetch_frontier(0);

    // Run B: 6D modulation + verified custom MicroProgramV3S (law_version = 2)
    ControlDeltaV3S mod_d{};
    mod_d.op            = SCTRL_SET_MODULATION;
    mod_d.target_region = 0xFFFFFFFFu;
    mod_d.values[0]     = 2.6f; // gain
    mod_d.values[1]     = 0.0f; // inhibit
    mod_d.values[2]     = 2.5f; // tempo
    mod_d.values[3]     = 1.5f; // lr_scale
    mod_d.values[4]     = 0.4f; // fork_bias
    mod_d.values[5]     = 0.9f; // novelty_bias
    bool mod_ok = engB.apply_control_delta(mod_d);

    ControlDeltaV3S prog_d{};
    prog_d.op            = SCTRL_SWAP_PROGRAM;
    prog_d.target_region = 0xFFFFFFFFu;
    prog_d.custom_prog   = make_default_program_s3(5u, 2u);
    prog_d.custom_prog.prog_id       = 5u;
    prog_d.custom_prog.law_version   = 2u;
    prog_d.custom_prog.cadence_scale = 0.5f;
    prog_d.custom_prog.vel_weight    = 0.65f;
    prog_d.custom_prog.program_hash  = hash_program_s3(prog_d.custom_prog);
    bool swap_ok = engB.apply_control_delta(prog_d);

    uint32_t pB = S3_INVALID_SLOT;
    engB.step_wave(1ULL, 1u, true, false, 0ULL, 0u, &pB);
    FrontierV3S fB = engB.fetch_frontier(0);

    // Invalid program rejection test (bad opcode + negative cadence_scale)
    ControlDeltaV3S bad_d{};
    bad_d.op = SCTRL_SWAP_PROGRAM;
    bad_d.target_region = 0xFFFFFFFFu;
    bad_d.custom_prog = prog_d.custom_prog;
    bad_d.custom_prog.code[0].opcode = 99u;
    bad_d.custom_prog.cadence_scale  = -1.0f;
    bool bad_accepted = engB.apply_control_delta(bad_d);

    SemanticStatsV3S stB = engB.fetch_stats();
    tr.passed = mod_ok && swap_ok && !bad_accepted &&
                (fB.priority > fA.priority * 1.3f) &&
                (stB.custom_prog_execs >= 1ULL) &&
                (stB.law_version == 2u) &&
                (stB.invalid_prog_rejected >= 1ULL);

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "prioA=%.3f prioB=%.3f custom_execs=%llu law_v=%u invalid_rej=%llu bad_acc=%d",
                  fA.priority, fB.priority, (unsigned long long)stB.custom_prog_execs,
                  stB.law_version, (unsigned long long)stB.invalid_prog_rejected, int(bad_accepted));
    tr.detail = buf;
    return tr;
}

// G11: Coherent-cut SC19V4S save/restore with pending pred + malformed checkpoint rejection
static GpuTestResult run_g11_sc19v4s_and_malformed(const std::string& ckpt_path) {
    GpuTestResult tr{"G11", "sc19v4s_save_restore_and_malformed_reject_gpu", false, ""};
    ContinuumV3SCudaEngine eng1;
    eng1.init(128, 16, 64, 64, 1111ULL, nullptr, nullptr);

    NodeV3S nd0 = eng1.fetch_node(0);
    float vel0[S3_DIM]{};
    h_make_basis(vel0, 2, 0.25f);
    FrontierV3S f0 = make_host_frontier(11001ULL, 0u, nd0, nd0.z_proto, vel0, nd0.z_proto, eng1.h_geom_meta.key, 0ULL);
    eng1.upload_frontier(0, f0);

    uint32_t pslot = S3_INVALID_SLOT;
    eng1.step_wave(5ULL, 1u, true, false, 1111ULL, 0u, &pslot);
    PendingPredV3S pp1 = eng1.fetch_pending(pslot);
    SemanticStatsV3S st1 = eng1.fetch_stats();
    uint64_t wc1 = eng1.fetch_world_cursor();

    // Populate distinctive non-zero fp16 fine-tail dims 32..255 on Node 0 and Frontier 0 before atomic save
    float node0_fine[S3_FINE_DIM]{}, fr0_fine[S3_FINE_DIM]{};
    for (uint32_t d = 0; d < S3_FINE_DIM; ++d) {
        node0_fine[d] = (d < S3_DIM) ? nd0.z_proto[d] : (0.125f * std::sin(float(d) * 0.37f) + 0.05f);
        fr0_fine[d]   = (d < S3_DIM) ? f0.z_head[d]   : (0.175f * std::cos(float(d) * 0.29f) - 0.04f);
    }
    eng1.upload_node_fine(0, node0_fine);
    eng1.upload_frontier_fine(0, fr0_fine);
    eng1.sync();

    uint16_t n0_bits_before[S3_FINE_DIM]{}, f0_bits_before[S3_FINE_DIM]{};
    CUDA_CHECK(cudaMemcpy(n0_bits_before, eng1.ctx.node_z_fine, S3_FINE_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f0_bits_before, eng1.ctx.frontier_z_fine, S3_FINE_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    bool saved = eng1.save_sc19v4s(ckpt_path);

    // Restore into fresh GPU engine
    ContinuumV3SCudaEngine eng2;
    bool loaded = eng2.load_sc19v4s(ckpt_path);
    SemanticStatsV3S st2 = loaded ? eng2.fetch_stats() : SemanticStatsV3S{};
    uint64_t wc2 = loaded ? eng2.fetch_world_cursor() : 0ULL;

    // Verify bit-exact fp16 fine-tail dims 32..255 preservation across atomic SC19V4S restore!
    bool fine_tail_exact = loaded;
    if (loaded) {
        uint16_t n0_bits_after[S3_FINE_DIM]{}, f0_bits_after[S3_FINE_DIM]{};
        CUDA_CHECK(cudaMemcpy(n0_bits_after, eng2.ctx.node_z_fine, S3_FINE_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(f0_bits_after, eng2.ctx.frontier_z_fine, S3_FINE_DIM * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        uint32_t nonzero_tail = 0u;
        for (uint32_t d = 32u; d < S3_FINE_DIM; ++d) {
            if (n0_bits_before[d] != n0_bits_after[d] || f0_bits_before[d] != f0_bits_after[d]) {
                fine_tail_exact = false;
                break;
            }
            if (n0_bits_after[d] != 0u && f0_bits_after[d] != 0u) ++nonzero_tail;
        }
        if (nonzero_tail < 200u) fine_tail_exact = false;
    }

    // Ground the pending prediction on the restored GPU engine!
    OrganPacketV3S gpkt{};
    gpkt.corr_id             = 1111ULL;
    gpkt.target_pred_key     = pp1.pred_key;
    gpkt.target_horizon      = 1u;
    gpkt.prompt_profile_hash = eng2.h_geom_meta.prompt_profile_hash;
    gpkt.geom_key            = eng2.h_geom_meta.key;
    gpkt.direction           = 1u;
    gpkt.obs_time            = pp1.expected_time;
    h_vec_copy(gpkt.z_vec, pp1.z_hat_h1);
    eng2.ingest_packets({gpkt});
    eng2.sync();
    SemanticStatsV3S st2_after = eng2.fetch_stats();

    // Malformed checkpoint tests: (1) bad magic, (2) truncated, (3) corrupted payload byte
    std::ifstream orig_in(ckpt_path, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(orig_in)), std::istreambuf_iterator<char>());
    orig_in.close();

    auto write_bytes = [](const std::string& p, const std::vector<uint8_t>& b) {
        std::ofstream o(p, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    };

    std::string p_badmagic = ckpt_path + ".badmagic";
    std::string p_trunc    = ckpt_path + ".trunc";
    std::string p_corrupt  = ckpt_path + ".corrupt";
    bool rej_magic = false, rej_trunc = false, rej_corrupt = false;
    if (raw.size() > sizeof(Sc19V4SHeader) + 32u) {
        auto b1 = raw; b1[0] ^= 0xFFu; write_bytes(p_badmagic, b1);
        rej_magic = !eng2.load_sc19v4s(p_badmagic);

        auto b2 = raw; b2.resize(raw.size() / 2); write_bytes(p_trunc, b2);
        rej_trunc = !eng2.load_sc19v4s(p_trunc);

        auto b3 = raw; b3[sizeof(Sc19V4SHeader) + 16u] ^= 0x5Au; write_bytes(p_corrupt, b3);
        rej_corrupt = !eng2.load_sc19v4s(p_corrupt);
    }
    SemanticStatsV3S st2_final = eng2.fetch_stats();

    tr.passed = saved && loaded && fine_tail_exact &&
                (wc1 == wc2) &&
                (st1.predictions_committed == st2.predictions_committed) &&
                (st2_after.outcomes_grounded == st2.outcomes_grounded + 1ULL) &&
                rej_magic && rej_trunc && rej_corrupt &&
                (st2_final.outcomes_grounded == st2_after.outcomes_grounded);

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "saved=%d loaded=%d fine_tail_exact=%d wc=%llu grounded_post_restore=%llu rej(magic=%d trunc=%d crc=%d)",
                  int(saved), int(loaded), int(fine_tail_exact), (unsigned long long)wc2,
                  (unsigned long long)st2_after.outcomes_grounded,
                  int(rej_magic), int(rej_trunc), int(rej_corrupt));
    tr.detail = buf;
    return tr;
}

static GpuTestResult run_g12_dir_scale_and_protected_full(const std::string& ckpt_path) {
    GpuTestResult tr{"G12", "dir_scale_and_protected_full", false, ""};

    // (a) Dynamic directory scaling (>16K keys), retire/wrap with tombstones, and SC19V4S rebuild verification
    ContinuumV3SCudaEngine eng;
    eng.init(64u, 16u, 20480u, 1024u, 2026121612ULL);
    bool dir_cap_ok = (eng.ctx.dir_cap == 65536u);

    auto publish_batch = [&](ContinuumV3SCudaEngine& e, const std::vector<ActRecordV3S>& recs,
                             const std::vector<uint32_t>& flags) -> std::vector<HotRef> {
        uint32_t n = static_cast<uint32_t>(recs.size());
        ActRecordV3S* d_recs  = nullptr;
        uint32_t*     d_flags = nullptr;
        HotRef*       d_refs  = nullptr;
        CUDA_CHECK(cudaMalloc(&d_recs,  n * sizeof(ActRecordV3S)));
        CUDA_CHECK(cudaMalloc(&d_flags, n * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_refs,  n * sizeof(HotRef)));
        CUDA_CHECK(cudaMemcpy(d_recs,  recs.data(),  n * sizeof(ActRecordV3S), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_flags, flags.data(), n * sizeof(uint32_t),     cudaMemcpyHostToDevice));
        k_v3s_test_publish_batch<<<1, 1>>>(e.ctx, d_recs, d_flags, n, d_refs);
        CUDA_CHECK(cudaGetLastError());
        std::vector<HotRef> out(n);
        CUDA_CHECK(cudaMemcpy(out.data(), d_refs, n * sizeof(HotRef), cudaMemcpyDeviceToHost));
        cudaFree(d_recs);
        cudaFree(d_flags);
        cudaFree(d_refs);
        return out;
    };

    auto resolve_refs = [&](ContinuumV3SCudaEngine& e, const std::vector<HotRef>& refs,
                            std::vector<uint32_t>& out_st, std::vector<ActKey>& out_k) {
        uint32_t n = static_cast<uint32_t>(refs.size());
        HotRef*   d_refs = nullptr;
        uint32_t* d_st   = nullptr;
        ActKey*   d_k    = nullptr;
        CUDA_CHECK(cudaMalloc(&d_refs, n * sizeof(HotRef)));
        CUDA_CHECK(cudaMalloc(&d_st,   n * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_k,    n * sizeof(ActKey)));
        CUDA_CHECK(cudaMemcpy(d_refs, refs.data(), n * sizeof(HotRef), cudaMemcpyHostToDevice));
        uint32_t blocks = (n + 127u) / 128u;
        k_v3s_test_resolve_refs<<<blocks, 128u>>>(e.ctx, d_refs, n, d_st, d_k);
        CUDA_CHECK(cudaGetLastError());
        out_st.resize(n);
        out_k.resize(n);
        CUDA_CHECK(cudaMemcpy(out_st.data(), d_st, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_k.data(),  d_k,  n * sizeof(ActKey),   cudaMemcpyDeviceToHost));
        cudaFree(d_refs);
        cudaFree(d_st);
        cudaFree(d_k);
    };

    const uint32_t N1 = 18000u;
    std::vector<ActRecordV3S> batch1(N1, ActRecordV3S{});
    std::vector<uint32_t> flags1(N1, 1u);
    for (uint32_t i = 0; i < N1; ++i) {
        batch1[i].orig_geom_key = eng.h_geom_meta.key;
        batch1[i].local_time    = uint64_t(i + 1u);
        batch1[i].provenance    = PROV_IMAGINED;
        batch1[i].salience      = 0.20f;
        h_make_basis(batch1[i].z_visit, i % S3_DIM, 1.0f);
    }
    std::vector<HotRef> refs1 = publish_batch(eng, batch1, flags1);
    std::vector<uint32_t> st1;
    std::vector<ActKey>   k1;
    resolve_refs(eng, refs1, st1, k1);
    uint32_t hits_18k = 0u;
    for (uint32_t i = 0; i < N1; ++i) {
        if (st1[i] == RESOLVE_EXACT && k1[i] == refs1[i].expected_key && refs1[i].expected_key != KEY_NONE) {
            ++hits_18k;
        }
    }

    // Wrap hot ring by 1,520 slots (publish 4,000 more -> 22,000 total > 20,480) to exercise retire/tombstones
    const uint32_t N2 = 4000u;
    std::vector<ActRecordV3S> batch2(N2, ActRecordV3S{});
    std::vector<uint32_t> flags2(N2, 1u);
    for (uint32_t i = 0; i < N2; ++i) {
        batch2[i].orig_geom_key = eng.h_geom_meta.key;
        batch2[i].local_time    = uint64_t(N1 + i + 1u);
        batch2[i].provenance    = PROV_IMAGINED;
        batch2[i].salience      = 0.20f;
        h_make_basis(batch2[i].z_visit, (N1 + i) % S3_DIM, 1.0f);
    }
    std::vector<HotRef> refs2 = publish_batch(eng, batch2, flags2);

    // Collect the exact 20,480 still-resident hot refs (refs1[1520..17999] + refs2[0..3999])
    std::vector<HotRef> retained_refs;
    retained_refs.reserve(20480u);
    for (uint32_t i = 1520u; i < N1; ++i) retained_refs.push_back(refs1[i]);
    for (uint32_t i = 0u; i < N2; ++i)    retained_refs.push_back(refs2[i]);

    std::vector<uint32_t> st_wrap;
    std::vector<ActKey>   k_wrap;
    resolve_refs(eng, retained_refs, st_wrap, k_wrap);
    uint32_t hits_wrap = 0u;
    for (size_t i = 0; i < retained_refs.size(); ++i) {
        if (st_wrap[i] == RESOLVE_EXACT && k_wrap[i] == retained_refs[i].expected_key) ++hits_wrap;
    }
    uint64_t dir_overflows = eng.fetch_dir_overflow_count();

    // SC19V4S save & restore rebuild verification
    bool saved = eng.save_sc19v4s(ckpt_path);
    ContinuumV3SCudaEngine eng_r;
    bool loaded = saved && eng_r.load_sc19v4s(ckpt_path);
    uint32_t hits_restore = 0u;
    if (loaded) {
        std::vector<uint32_t> st_r;
        std::vector<ActKey>   k_r;
        resolve_refs(eng_r, retained_refs, st_r, k_r);
        for (size_t i = 0; i < retained_refs.size(); ++i) {
            if (st_r[i] == RESOLVE_EXACT && k_r[i] == retained_refs[i].expected_key) ++hits_restore;
        }
    }
    bool restore_ok = loaded && (eng_r.ctx.dir_cap == 65536u) && (hits_restore == 20480u);

    // (b) Fill all 512 protected_rare slots + 64 hot_acts slots with PROV_PINNED_RARE,
    // then attempt to overwrite another pinned hot record -> verify evac_deferred > 0 & old pinned intact
    ContinuumV3SCudaEngine eng_p;
    eng_p.init(64u, 16u, 64u, 64u, 2026121613ULL);
    const uint32_t N_PIN = S3_MAX_PROTECTED + 64u; // 576 pinned records: 512 in protected_rare + 64 in hot_acts
    std::vector<ActRecordV3S> pin_recs(N_PIN, ActRecordV3S{});
    std::vector<uint32_t> pin_flags(N_PIN, 1u);
    for (uint32_t i = 0; i < N_PIN; ++i) {
        pin_recs[i].orig_geom_key = eng_p.h_geom_meta.key;
        pin_recs[i].local_time    = uint64_t(i + 1u);
        pin_recs[i].provenance    = PROV_OBSERVED | PROV_PINNED_RARE;
        pin_recs[i].salience      = 0.99f;
        h_make_basis(pin_recs[i].z_visit, i % S3_DIM, 1.0f);
    }
    std::vector<HotRef> pin_refs = publish_batch(eng_p, pin_recs, pin_flags);
    HotRef victim_ref = pin_refs[S3_MAX_PROTECTED]; // sits in hot_acts[0], next slot hot_cursor targets

    // Attempt to overwrite hot_acts[0] when protected_rare is 100% full of PROV_PINNED_RARE
    std::vector<ActRecordV3S> extra_rec(1, ActRecordV3S{});
    extra_rec[0].orig_geom_key = eng_p.h_geom_meta.key;
    extra_rec[0].local_time    = 9999ULL;
    extra_rec[0].provenance    = PROV_IMAGINED;
    extra_rec[0].salience      = 0.50f;
    h_make_basis(extra_rec[0].z_visit, 3u, 1.0f);
    std::vector<HotRef> extra_ref = publish_batch(eng_p, extra_rec, {1u});
    uint64_t evac_def = eng_p.fetch_evac_deferred();

    std::vector<uint32_t> victim_st;
    std::vector<ActKey>   victim_k;
    resolve_refs(eng_p, {victim_ref}, victim_st, victim_k);
    bool pinned_preserved = (extra_ref[0].expected_key == KEY_NONE) &&
                            (evac_def > 0ULL) &&
                            (victim_st[0] == RESOLVE_EXACT) &&
                            (victim_k[0] == victim_ref.expected_key);

    // (c) Verify a PEND_COMMITTED prediction retains its PendingSourceAnchor across hot-ring wrap
    ContinuumV3SCudaEngine eng_a;
    eng_a.init(64u, 8u, 32u, 16u, 2026121614ULL);
    std::vector<NodeV3S> a_nodes(64u);
    CUDA_CHECK(cudaMemcpy(a_nodes.data(), eng_a.ctx.nodes, 64u * sizeof(NodeV3S), cudaMemcpyDeviceToHost));
    float vel_a[S3_DIM];
    h_make_basis(vel_a, 2u, 0.25f);
    FrontierV3S fa = make_host_frontier(0xA1201ULL, 0u, a_nodes[0], a_nodes[0].z_proto, vel_a, a_nodes[0].z_proto, eng_a.h_geom_meta.key, 0ULL);
    eng_a.upload_frontier(0u, fa);

    uint32_t p_slot = S3_INVALID_SLOT;
    eng_a.step_wave(1ULL, 1u, true, false, 0ULL, 0u, &p_slot);
    eng_a.sync();

    bool anchor_ok = false;
    if (p_slot != S3_INVALID_SLOT && p_slot < S3_MAX_PENDING) {
        PendingPredV3S pp{};
        PendingSourceAnchor pa{};
        CUDA_CHECK(cudaMemcpy(&pp, eng_a.ctx.pending_preds + p_slot, sizeof(PendingPredV3S), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&pa, eng_a.ctx.pending_anchors + p_slot, sizeof(PendingSourceAnchor), cudaMemcpyDeviceToHost));

        // Wrap hot ring completely (64 > 32)
        std::vector<ActRecordV3S> wrap_recs(64u, ActRecordV3S{});
        std::vector<uint32_t> wrap_flags(64u, 1u);
        for (uint32_t i = 0; i < 64u; ++i) {
            wrap_recs[i].orig_geom_key = eng_a.h_geom_meta.key;
            wrap_recs[i].local_time    = uint64_t(100u + i);
            wrap_recs[i].provenance    = PROV_IMAGINED;
            wrap_recs[i].salience      = 0.15f;
            h_make_basis(wrap_recs[i].z_visit, i % S3_DIM, 1.0f);
        }
        (void)publish_batch(eng_a, wrap_recs, wrap_flags);

        // Verify PendingSourceAnchor is still intact and d_resolve_act_key resolves pp.source_act_key
        PendingSourceAnchor pa_after{};
        CUDA_CHECK(cudaMemcpy(&pa_after, eng_a.ctx.pending_anchors + p_slot, sizeof(PendingSourceAnchor), cudaMemcpyDeviceToHost));

        ActKey*   d_in_k  = nullptr;
        uint32_t* d_out_s = nullptr;
        ActKey*   d_out_k = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in_k,  sizeof(ActKey)));
        CUDA_CHECK(cudaMalloc(&d_out_s, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_out_k, sizeof(ActKey)));
        CUDA_CHECK(cudaMemcpy(d_in_k, &pp.source_act_key, sizeof(ActKey), cudaMemcpyHostToDevice));
        k_v3s_test_resolve_keys<<<1, 1>>>(eng_a.ctx, d_in_k, 1u, d_out_s, d_out_k);
        CUDA_CHECK(cudaGetLastError());
        uint32_t st_a = RESOLVE_EXPIRED;
        ActKey   rk_a = KEY_NONE;
        CUDA_CHECK(cudaMemcpy(&st_a, d_out_s, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&rk_a, d_out_k, sizeof(ActKey),   cudaMemcpyDeviceToHost));
        cudaFree(d_in_k);
        cudaFree(d_out_s);
        cudaFree(d_out_k);

        anchor_ok = (pp.lifecycle == PEND_COMMITTED) &&
                    (pp.source_act_key != KEY_NONE) &&
                    (pa.valid == 1u && pa.act_key == pp.source_act_key) &&
                    (pa_after.valid == 1u && pa_after.act_key == pp.source_act_key) &&
                    (st_a == RESOLVE_EXACT && rk_a == pp.source_act_key);
    }

    tr.passed = dir_cap_ok && (hits_18k == N1) && (hits_wrap == 20480u) && (dir_overflows == 0ULL) &&
                restore_ok && pinned_preserved && anchor_ok;
    char buf[384];
    std::snprintf(buf, sizeof(buf),
                  "dir_cap=%u hits_18k=%u/%u hits_wrap=%u/20480 overflows=%llu restore_ok=%d(%u/20480) "
                  "evac_deferred=%llu pinned_preserved=%d anchor_ok=%d",
                  eng.ctx.dir_cap, hits_18k, N1, hits_wrap, (unsigned long long)dir_overflows,
                  int(restore_ok), hits_restore, (unsigned long long)evac_def,
                  int(pinned_preserved), int(anchor_ok));
    tr.detail = buf;
    return tr;
}

static int run_accept_suite(
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip,
    const std::string& ds_source,
    const std::string& ckpt_path,
    int device_id)
{
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    std::vector<GpuTestResult> results;
    results.push_back(run_g01_eg2_coarse_to_fine(eg2, clip, ds_source));
    results.push_back(run_g02_context_h1_h2(eg2, clip));
    results.push_back(run_g03_causal_ablations(ckpt_path + ".g03"));
    results.push_back(run_g04_cross_tile_lsh());
    results.push_back(run_g05_unmatched_and_morphogenesis());
    results.push_back(run_g06_weak_cadence_and_convergence());
    results.push_back(run_g07_grounding_and_silence());
    results.push_back(run_g08_retro_and_expired_miss());
    results.push_back(run_g09_wrap_zero_aliasing_and_tiers());
    results.push_back(run_g10_modulation_and_microprogram());
    results.push_back(run_g11_sc19v4s_and_malformed(ckpt_path));
    results.push_back(run_g12_dir_scale_and_protected_full(ckpt_path + ".g12"));

    uint32_t passed = 0u;
    for (const auto& r : results) if (r.passed) ++passed;
    bool all_passed = (passed == results.size());

    std::printf("{\n");
    std::printf("  \"mode\": \"accept\",\n");
    std::printf("  \"device_id\": %d,\n", device_id);
    std::printf("  \"device_name\": \"%s\",\n", json_escape(prop.name).c_str());
    std::printf("  \"dataset_source\": \"%s\",\n", json_escape(ds_source).c_str());
    std::printf("  \"passed\": %u,\n", passed);
    std::printf("  \"total\": %u,\n", static_cast<uint32_t>(results.size()));
    std::printf("  \"all_passed\": %s,\n", all_passed ? "true" : "false");
    std::printf("  \"tests\": [\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::printf("    {\"id\": \"%s\", \"name\": \"%s\", \"passed\": %s, \"detail\": \"%s\"}%s\n",
                    r.id.c_str(), r.name.c_str(), r.passed ? "true" : "false",
                    json_escape(r.detail).c_str(),
                    (i + 1 < results.size()) ? "," : "");
    }
    std::printf("  ]\n");
    std::printf("}\n");
    return all_passed ? 0 : 1;
}

// ============================================================================
// Short Resident GPU Smoke (--mode smoke)
// ============================================================================
static int run_smoke(
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip,
    const std::string& ds_source,
    uint32_t num_nodes,
    uint32_t num_frontiers,
    double smoke_sec,
    const std::string& ckpt_path,
    int device_id)
{
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    uint32_t hot_cap  = std::max(4096u, num_frontiers * 32u);
    uint32_t cold_cap = std::max(1024u, num_frontiers * 8u);

    ContinuumV3SCudaEngine eng;
    eng.init(num_nodes, num_frontiers, hot_cap, cold_cap, 20261215ULL, eg2, clip);

    // Fetch initial nodes once to seed half of the frontier pool across all tiles
    std::vector<NodeV3S> init_nodes(num_nodes);
    CUDA_CHECK(cudaMemcpy(init_nodes.data(), eng.ctx.nodes, num_nodes * sizeof(NodeV3S), cudaMemcpyDeviceToHost));
    eng.host_transfers++;

    uint32_t init_mature = (num_nodes > 16u) ? (num_nodes * 4u) / 5u : (num_nodes - 4u);
    uint32_t seed_f      = std::max(4u, num_frontiers / 2u);
    std::vector<FrontierV3S> h_frontiers(num_frontiers, FrontierV3S{});

    uint64_t rng = 0x50195019ULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return float(int32_t(rng >> 33)) / float(1u << 30) - 1.0f;
    };

    for (uint32_t i = 0; i < seed_f; ++i) {
        uint32_t nslot = (i * 97u) % init_mature;
        float vel[S3_DIM];
        for (uint32_t d = 0; d < S3_DIM; ++d) vel[d] = 0.12f * next_f();
        h_frontiers[i] = make_host_frontier(
            0x100000ULL + uint64_t(i + 1u), nslot, init_nodes[nslot],
            init_nodes[nslot].z_proto, vel, init_nodes[nslot].z_proto,
            eng.h_geom_meta.key, 0ULL);
        h_frontiers[i].prog_id = i % 4u;
    }
    CUDA_CHECK(cudaMemcpy(eng.ctx.frontiers, h_frontiers.data(), num_frontiers * sizeof(FrontierV3S), cudaMemcpyHostToDevice));
    eng.host_transfers++;

    // Copy node fine vectors to seeded frontiers on GPU
    std::vector<__half> h_n_fine(size_t(num_nodes) * S3_FINE_DIM);
    std::vector<__half> h_f_fine(size_t(num_frontiers) * S3_FINE_DIM, __float2half(0.0f));
    CUDA_CHECK(cudaMemcpy(h_n_fine.data(), eng.ctx.node_z_fine, h_n_fine.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < seed_f; ++i) {
        uint32_t nslot = h_frontiers[i].cur_node_slot;
        std::memcpy(&h_f_fine[size_t(i) * S3_FINE_DIM], &h_n_fine[size_t(nslot) * S3_FINE_DIM], S3_FINE_DIM * sizeof(__half));
    }
    CUDA_CHECK(cudaMemcpy(eng.ctx.frontier_z_fine, h_f_fine.data(), h_f_fine.size() * sizeof(__half), cudaMemcpyHostToDevice));
    eng.host_transfers += 2ULL;
    eng.sync();

    // Reset transfer/sync counters to measure resident smoke loop cleanly
    uint64_t setup_transfers = eng.host_transfers;
    uint64_t setup_syncs     = eng.host_syncs;
    eng.host_transfers = 0ULL;
    eng.host_syncs     = 0ULL;

    auto t_start = std::chrono::steady_clock::now();
    uint64_t sim_time   = 1ULL;
    uint64_t wave_idx   = 0ULL;
    uint64_t next_corr  = 50000ULL;
    bool     swapped_law = false;
    uint64_t pending_corr_to_ground = 0ULL;
    uint64_t pending_corr_time      = 0ULL;

    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (elapsed >= smoke_sec && wave_idx >= 12ULL) break;

        // Mid-run live ControlDeltaV3S: 6D modulation + verified custom MicroProgramV3S
        if (!swapped_law && elapsed >= smoke_sec * 0.4) {
            ControlDeltaV3S mod_d{};
            mod_d.op            = SCTRL_SET_MODULATION;
            mod_d.target_region = 0xFFFFFFFFu;
            mod_d.values[0]     = 1.45f; // gain
            mod_d.values[1]     = 0.08f; // inhibit
            mod_d.values[2]     = 1.35f; // tempo
            mod_d.values[3]     = 1.15f; // lr_scale
            mod_d.values[4]     = 0.30f; // fork_bias
            mod_d.values[5]     = 0.45f; // novelty_bias
            (void)eng.apply_control_delta(mod_d);

            ControlDeltaV3S prog_d{};
            prog_d.op            = SCTRL_SWAP_PROGRAM;
            prog_d.target_region = 0u;
            prog_d.custom_prog   = make_default_program_s3(6u, 2u);
            prog_d.custom_prog.prog_id       = 6u;
            prog_d.custom_prog.law_version   = 2u;
            prog_d.custom_prog.cadence_scale = 0.85f;
            prog_d.custom_prog.program_hash  = hash_program_s3(prog_d.custom_prog);
            (void)eng.apply_control_delta(prog_d);
            swapped_law = true;
        }

        // Every 6th wave: true silence interval (zero packets injected)
        if ((wave_idx % 6ULL) == 5ULL) {
            eng.step_silence(sim_time, 4u);
            sim_time += 4ULL;
        } else {
            // Normal GPU-resident 4-substep wave; periodically tag frontier 0 for delayed grounding
            uint64_t tag_corr = 0ULL;
            if ((wave_idx % 4ULL) == 0ULL && pending_corr_to_ground == 0ULL) {
                tag_corr = next_corr++;
                pending_corr_to_ground = tag_corr;
                pending_corr_time      = sim_time + 1ULL;
            }
            eng.step_wave(sim_time, 4u, false, false, tag_corr, 0xFFFFFFFFu, nullptr);
            sim_time += 4ULL;

            // Every 2nd wave: send bounded sensory perturbations + delayed grounding packet
            if ((wave_idx % 2ULL) == 1ULL) {
                std::vector<OrganPacketV3S> pkts;
                pkts.reserve(9);
                for (uint32_t s = 0; s < 8u; ++s) {
                    uint32_t target_f = (s == 0u) ? 0u : static_cast<uint32_t>((wave_idx * 13u + s * 37u) % seed_f);
                    uint32_t src_n    = static_cast<uint32_t>((wave_idx * 29u + s * 53u) % init_mature);
                    OrganPacketV3S sp{};
                    sp.origin_traj_key   = 0x100000ULL + uint64_t(target_f + 1u);
                    sp.geom_key          = eng.h_geom_meta.key;
                    sp.organ_space_key   = eng.h_geom_meta.key;
                    sp.direction         = 0u; // SENSORY_IN
                    sp.is_rare_exception = (s == 0u && (wave_idx % 10ULL) == 1ULL) ? 1u : 0u;
                    sp.obs_time          = sim_time;
                    h_vec_copy(sp.z_vec, init_nodes[src_n].z_proto, S3_DIM);
                    for (uint32_t d = 0; d < S3_DIM; ++d) sp.vel_obs[d] = 0.10f * next_f();
                    pkts.push_back(sp);
                }
                if (pending_corr_to_ground != 0ULL) {
                    OrganPacketV3S gp{};
                    gp.corr_id         = pending_corr_to_ground;
                    gp.geom_key        = eng.h_geom_meta.key;
                    gp.organ_space_key = eng.h_geom_meta.key;
                    gp.direction       = 1u; // GROUNDING_IN
                    gp.obs_time        = pending_corr_time;
                    uint32_t src_n     = static_cast<uint32_t>(wave_idx % init_mature);
                    h_vec_copy(gp.z_vec, init_nodes[src_n].z_proto, S3_DIM);
                    pkts.push_back(gp);
                    pending_corr_to_ground = 0ULL;
                }
                eng.ingest_packets(pkts);
            }
        }
        ++wave_idx;
        if ((wave_idx % 8ULL) == 0ULL) {
            eng.sync();
        }
    }
    eng.sync();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    uint64_t smoke_transfers = eng.host_transfers;
    uint64_t smoke_syncs     = eng.host_syncs;
    SemanticStatsV3S st      = eng.fetch_stats();
    uint64_t fine_hits       = eng.fetch_fine_refine_hits();

    // Visit concentration across active/mature/tentative nodes
    std::vector<NodeV3S> final_nodes(num_nodes);
    CUDA_CHECK(cudaMemcpy(final_nodes.data(), eng.ctx.nodes, num_nodes * sizeof(NodeV3S), cudaMemcpyDeviceToHost));
    std::vector<uint32_t> visits;
    visits.reserve(num_nodes);
    uint64_t total_visits = 0ULL;
    uint32_t visited_nodes = 0u;
    uint32_t max_visits = 0u;
    for (const auto& nd : final_nodes) {
        if (nd.maturity == NODE_MATURE || nd.maturity == NODE_TENTATIVE) {
            visits.push_back(nd.visit_count);
            total_visits += nd.visit_count;
            if (nd.visit_count > 0u) ++visited_nodes;
            if (nd.visit_count > max_visits) max_visits = nd.visit_count;
        }
    }
    std::sort(visits.begin(), visits.end(), std::greater<uint32_t>());
    uint32_t top1_k = std::max(1u, static_cast<uint32_t>(visits.size() / 100u));
    uint64_t top1_sum = 0ULL;
    for (uint32_t i = 0; i < top1_k && i < visits.size(); ++i) top1_sum += visits[i];
    double top1_share = (total_visits > 0ULL) ? double(top1_sum) / double(total_visits) : 0.0;
    double mean_visits = (!visits.empty()) ? double(total_visits) / double(visits.size()) : 0.0;

    // Coherent-cut SC19V4S roundtrip verification
    bool ckpt_saved = eng.save_sc19v4s(ckpt_path);
    ContinuumV3SCudaEngine eng_verify;
    bool ckpt_loaded = ckpt_saved && eng_verify.load_sc19v4s(ckpt_path);
    bool ckpt_ok = ckpt_loaded &&
                   (eng_verify.fetch_stats().useful_transitions == st.useful_transitions) &&
                   (eng_verify.fetch_stats().published_activations == st.published_activations);

    size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    double vram_alloc_mb = double(eng.vram_allocated_bytes) / (1024.0 * 1024.0);
    double vram_used_mb  = double(total_vram - free_vram) / (1024.0 * 1024.0);
    double tr_per_sec    = (wall_sec > 1e-6) ? double(st.useful_transitions) / wall_sec : 0.0;
    double grounding_rate = (st.predictions_committed > 0ULL)
                          ? double(st.outcomes_grounded) / double(st.predictions_committed) : 0.0;

    std::printf("{\n");
    std::printf("  \"mode\": \"smoke\",\n");
    std::printf("  \"device_id\": %d,\n", device_id);
    std::printf("  \"device_name\": \"%s\",\n", json_escape(prop.name).c_str());
    std::printf("  \"dataset_source\": \"%s\",\n", json_escape(ds_source).c_str());
    std::printf("  \"num_nodes\": %u,\n", num_nodes);
    std::printf("  \"num_tiles\": %u,\n", eng.ctx.num_tiles);
    std::printf("  \"num_frontiers\": %u,\n", num_frontiers);
    std::printf("  \"wall_sec\": %.3f,\n", wall_sec);
    std::printf("  \"waves_executed\": %llu,\n", (unsigned long long)wave_idx);
    std::printf("  \"useful_transitions\": %llu,\n", (unsigned long long)st.useful_transitions);
    std::printf("  \"published_activations\": %llu,\n", (unsigned long long)st.published_activations);
    std::printf("  \"transitions_per_sec\": %.1f,\n", tr_per_sec);
    std::printf("  \"refs\": {\n");
    std::printf("    \"retained_exact_hits\": %llu,\n", (unsigned long long)st.retained_exact_hits);
    std::printf("    \"cold_summary_hits\": %llu,\n", (unsigned long long)st.cold_summary_hits);
    std::printf("    \"expired_ref_resolutions\": %llu,\n", (unsigned long long)st.expired_ref_resolutions);
    std::printf("    \"unpublished_guards\": %llu,\n", (unsigned long long)st.unpublished_guards);
    std::printf("    \"protected_rare_saved\": %llu,\n", (unsigned long long)st.protected_rare_saved);
    std::printf("    \"cold_summaries_written\": %llu\n", (unsigned long long)st.cold_summaries_written);
    std::printf("  },\n");
    std::printf("  \"historical_hits\": {\n");
    std::printf("    \"own\": %llu,\n", (unsigned long long)st.own_hist_factors_used);
    std::printf("    \"same_node\": %llu,\n", (unsigned long long)st.same_node_factors_used);
    std::printf("    \"nearby_node\": %llu,\n", (unsigned long long)st.nearby_node_factors_used);
    std::printf("    \"cross_tile_nearby\": %llu,\n", (unsigned long long)st.cross_tile_nearby_hits);
    std::printf("    \"other_traj\": %llu\n", (unsigned long long)st.other_traj_factors_used);
    std::printf("  },\n");
    std::printf("  \"prediction_and_grounding\": {\n");
    std::printf("    \"predictions_committed\": %llu,\n", (unsigned long long)st.predictions_committed);
    std::printf("    \"unmatched_predictions\": %llu,\n", (unsigned long long)st.unmatched_predictions);
    std::printf("    \"outcomes_grounded\": %llu,\n", (unsigned long long)st.outcomes_grounded);
    std::printf("    \"grounding_rate\": %.6f,\n", grounding_rate);
    std::printf("    \"evid_rejected_wrong\": %llu,\n", (unsigned long long)st.evid_rejected_wrong);
    std::printf("    \"evid_rejected_dup\": %llu,\n", (unsigned long long)st.evid_rejected_dup);
    std::printf("    \"evid_rejected_expired\": %llu\n", (unsigned long long)st.evid_rejected_expired);
    std::printf("  },\n");
    std::printf("  \"branch_lifecycle\": {\n");
    std::printf("    \"weak_spawned\": %llu,\n", (unsigned long long)st.weak_branches_spawned);
    std::printf("    \"weak_promoted\": %llu,\n", (unsigned long long)st.weak_branches_promoted);
    std::printf("    \"weak_expired\": %llu,\n", (unsigned long long)st.weak_branches_expired);
    std::printf("    \"convergences_created\": %llu,\n", (unsigned long long)st.convergences_created);
    std::printf("    \"retro_created\": %llu,\n", (unsigned long long)st.retro_branches_created);
    std::printf("    \"retro_expired_misses\": %llu\n", (unsigned long long)st.retro_expired_misses);
    std::printf("  },\n");
    std::printf("  \"geometry_growth\": {\n");
    std::printf("    \"nodes_sprouted_tentative\": %llu,\n", (unsigned long long)st.nodes_sprouted_tentative);
    std::printf("    \"nodes_matured\": %llu,\n", (unsigned long long)st.nodes_matured);
    std::printf("    \"nodes_pruned\": %llu,\n", (unsigned long long)st.nodes_pruned);
    std::printf("    \"fine_refine_hits\": %llu\n", (unsigned long long)fine_hits);
    std::printf("  },\n");
    std::printf("  \"visit_concentration\": {\n");
    std::printf("    \"active_nodes\": %zu,\n", visits.size());
    std::printf("    \"visited_nodes\": %u,\n", visited_nodes);
    std::printf("    \"max_visits\": %u,\n", max_visits);
    std::printf("    \"mean_visits\": %.2f,\n", mean_visits);
    std::printf("    \"top1pct_visit_share\": %.4f\n", top1_share);
    std::printf("  },\n");
    std::printf("  \"cross_tile_msgs\": %llu,\n", (unsigned long long)st.cross_tile_msgs);
    std::printf("  \"silence_transitions\": %llu,\n", (unsigned long long)st.silence_transitions);
    std::printf("  \"custom_prog_execs\": %llu,\n", (unsigned long long)st.custom_prog_execs);
    std::printf("  \"law_version\": %u,\n", st.law_version);
    std::printf("  \"finite_ok\": %s,\n", (st.finite_ok == 1u) ? "true" : "false");
    std::printf("  \"host_transfers_resident\": %llu,\n", (unsigned long long)smoke_transfers);
    std::printf("  \"host_syncs_resident\": %llu,\n", (unsigned long long)smoke_syncs);
    std::printf("  \"host_transfers_setup\": %llu,\n", (unsigned long long)setup_transfers);
    std::printf("  \"host_syncs_setup\": %llu,\n", (unsigned long long)setup_syncs);
    std::printf("  \"vram_allocated_mb\": %.2f,\n", vram_alloc_mb);
    std::printf("  \"vram_used_mb\": %.2f,\n", vram_used_mb);
    std::printf("  \"ckpt_roundtrip_ok\": %s\n", ckpt_ok ? "true" : "false");
    std::printf("}\n");

    return (st.finite_ok == 1u && ckpt_ok && st.useful_transitions > 0ULL) ? 0 : 1;
}

// ============================================================================
// Runtime Diagnostics (--mode diag): Occupancy, Attributes & 8K/1K vs 64K/8K
// ============================================================================
static int run_diag(
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip,
    const std::string& ds_source,
    uint32_t quantum,
    int device_id)
{
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    cudaFuncAttributes attr_tile{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr_tile, k_v3s_tile_step));
    int max_active_blocks_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_blocks_sm, k_v3s_tile_step, int(V3S_BLOCK_DIM), 0));

    struct DiagProfile {
        const char* label;
        uint32_t    nodes;
        uint32_t    frontiers;
    };
    const DiagProfile profiles[2] = {
        {"8K/1K",  8192u,  1024u},
        {"64K/8K", 65536u, 8192u}
    };
    const uint32_t waves = 24u;
    const uint32_t q_steps = std::max(1u, quantum);

    std::printf("{\n");
    std::printf("  \"mode\": \"diag\",\n");
    std::printf("  \"device_id\": %d,\n", device_id);
    std::printf("  \"device_name\": \"%s\",\n", json_escape(prop.name).c_str());
    std::printf("  \"dataset_source\": \"%s\",\n", json_escape(ds_source).c_str());
    std::printf("  \"sm_count\": %d,\n", prop.multiProcessorCount);
    std::printf("  \"kernel_attrs\": {\n");
    std::printf("    \"block_dim\": %u,\n", V3S_BLOCK_DIM);
    std::printf("    \"numRegs\": %d,\n", attr_tile.numRegs);
    std::printf("    \"localSizeBytes\": %zu,\n", attr_tile.localSizeBytes);
    std::printf("    \"sharedSizeBytes\": %zu,\n", attr_tile.sharedSizeBytes);
    std::printf("    \"maxActiveBlocksPerMultiprocessor\": %d,\n", max_active_blocks_sm);
    std::printf("    \"maxActiveThreadsPerSM\": %d\n", max_active_blocks_sm * int(V3S_BLOCK_DIM));
    std::printf("  },\n");
    std::printf("  \"profiles\": [\n");

    for (int pi = 0; pi < 2; ++pi) {
        const auto& prof = profiles[pi];
        uint32_t hot_cap  = std::max(4096u, prof.frontiers * 16u);
        uint32_t cold_cap = std::max(1024u, prof.frontiers * 4u);

        ContinuumV3SCudaEngine eng;
        eng.init(prof.nodes, prof.frontiers, hot_cap, cold_cap, 20261216ULL + uint64_t(pi), eg2, clip);

        std::vector<NodeV3S> init_nodes(prof.nodes);
        CUDA_CHECK(cudaMemcpy(init_nodes.data(), eng.ctx.nodes, prof.nodes * sizeof(NodeV3S), cudaMemcpyDeviceToHost));
        uint32_t init_mature = (prof.nodes > 16u) ? (prof.nodes * 4u) / 5u : (prof.nodes - 4u);
        uint32_t seed_f      = std::max(4u, prof.frontiers / 2u);
        std::vector<FrontierV3S> h_frontiers(prof.frontiers, FrontierV3S{});

        uint64_t rng = 0xD1A60001ULL + uint64_t(pi);
        auto next_f = [&]() -> float {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return float(int32_t(rng >> 33)) / float(1u << 30) - 1.0f;
        };

        for (uint32_t i = 0; i < seed_f; ++i) {
            uint32_t nslot = (i * 97u) % init_mature;
            float vel[S3_DIM];
            for (uint32_t d = 0; d < S3_DIM; ++d) vel[d] = 0.12f * next_f();
            h_frontiers[i] = make_host_frontier(
                0x200000ULL + uint64_t(i + 1u), nslot, init_nodes[nslot],
                init_nodes[nslot].z_proto, vel, init_nodes[nslot].z_proto,
                eng.h_geom_meta.key, 0ULL);
            h_frontiers[i].prog_id = i % 4u;
        }
        CUDA_CHECK(cudaMemcpy(eng.ctx.frontiers, h_frontiers.data(), prof.frontiers * sizeof(FrontierV3S), cudaMemcpyHostToDevice));
        eng.reset_diag_counters();
        eng.sync();

        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));

        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(ev_start));

        uint64_t sim_time = 1ULL;
        for (uint32_t w = 0; w < waves; ++w) {
            eng.step_wave(sim_time, q_steps, false, false, 0ULL, 0xFFFFFFFFu, nullptr);
            sim_time += uint64_t(q_steps);
        }

        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        float gpu_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev_start, ev_stop));
        CUDA_CHECK(cudaEventDestroy(ev_start));
        CUDA_CHECK(cudaEventDestroy(ev_stop));

        uint64_t eligible_unique = 0ULL, processed_unique = 0ULL, deferred_ready = 0ULL;
        eng.fetch_diag_counters(eligible_unique, processed_unique, deferred_ready);
        SemanticStatsV3S st = eng.fetch_stats();

        // Inspect frontier statuses & per-tile ready histogram
        std::vector<FrontierV3S> final_f(prof.frontiers);
        CUDA_CHECK(cudaMemcpy(final_f.data(), eng.ctx.frontiers, prof.frontiers * sizeof(FrontierV3S), cudaMemcpyDeviceToHost));
        uint32_t cnt_active = 0u, cnt_weak = 0u, cnt_retro = 0u, cnt_quiescent = 0u, cnt_expired = 0u;
        std::vector<uint32_t> tile_ready(eng.ctx.num_tiles, 0u);
        for (const auto& f : final_f) {
            if (f.status == FRONTIER_ACTIVE)         { ++cnt_active; tile_ready[f.tile_id % eng.ctx.num_tiles]++; }
            else if (f.status == FRONTIER_WEAK)      { ++cnt_weak;   tile_ready[f.tile_id % eng.ctx.num_tiles]++; }
            else if (f.status == FRONTIER_RETRO)     { ++cnt_retro;  tile_ready[f.tile_id % eng.ctx.num_tiles]++; }
            else if (f.status == FRONTIER_QUIESCENT) { ++cnt_quiescent; }
            else if (f.status == FRONTIER_EXPIRED)   { ++cnt_expired; }
        }
        std::sort(tile_ready.begin(), tile_ready.end());
        uint32_t nt = eng.ctx.num_tiles;
        uint32_t t_min = nt ? tile_ready[0] : 0u;
        uint32_t t_p50 = nt ? tile_ready[nt / 2] : 0u;
        uint32_t t_p95 = nt ? tile_ready[std::min(nt - 1u, (nt * 95u) / 100u)] : 0u;
        uint32_t t_max = nt ? tile_ready[nt - 1u] : 0u;
        uint32_t nonempty_tiles = 0u;
        uint64_t sum_ready = 0ULL;
        for (uint32_t c : tile_ready) {
            if (c > 0u) ++nonempty_tiles;
            sum_ready += c;
        }
        double t_mean = nt ? double(sum_ready) / double(nt) : 0.0;
        double tr_per_sec_gpu = (gpu_ms > 1e-3f) ? (double(st.useful_transitions) / (double(gpu_ms) * 1e-3)) : 0.0;

        std::printf("    {\n");
        std::printf("      \"label\": \"%s\",\n", prof.label);
        std::printf("      \"num_nodes\": %u,\n", prof.nodes);
        std::printf("      \"num_tiles\": %u,\n", nt);
        std::printf("      \"num_frontiers\": %u,\n", prof.frontiers);
        std::printf("      \"waves\": %u,\n", waves);
        std::printf("      \"quantum\": %u,\n", q_steps);
        std::printf("      \"gpu_device_ms\": %.3f,\n", double(gpu_ms));
        std::printf("      \"wall_ms\": %.3f,\n", wall_ms);
        std::printf("      \"transitions_per_sec_gpu\": %.1f,\n", tr_per_sec_gpu);
        std::printf("      \"eligible_unique\": %llu,\n", (unsigned long long)eligible_unique);
        std::printf("      \"processed_unique\": %llu,\n", (unsigned long long)processed_unique);
        std::printf("      \"completed_useful\": %llu,\n", (unsigned long long)st.useful_transitions);
        std::printf("      \"deferred_ready\": %llu,\n", (unsigned long long)deferred_ready);
        std::printf("      \"frontier_counts\": {\"active\": %u, \"weak\": %u, \"retro\": %u, \"quiescent\": %u, \"expired\": %u},\n",
                    cnt_active, cnt_weak, cnt_retro, cnt_quiescent, cnt_expired);
        std::printf("      \"per_tile_ready_hist\": {\"min\": %u, \"p50\": %u, \"p95\": %u, \"max\": %u, \"mean\": %.2f, \"nonempty_tiles\": %u}\n",
                    t_min, t_p50, t_p95, t_max, t_mean, nonempty_tiles);
        std::printf("    }%s\n", (pi == 0) ? "," : "");
    }

    std::printf("  ]\n");
    std::printf("}\n");
    return 0;
}

// ============================================================================
// Minimal Reusable Headless Resident Runner (--mode live)
// ============================================================================
static int run_live(
    const EmbeddingGemma2Dataset* eg2,
    const ClipEmbeddingDataset* clip,
    uint32_t num_nodes,
    uint32_t num_frontiers,
    uint32_t quantum,
    double duration_sec,
    double ckpt_interval_sec,
    double obs_interval_sec,
    double sensory_interval_sec,
    const std::string& ckpt_in,
    const std::string& ckpt_out)
{
    ContinuumV3SCudaEngine eng;
    uint64_t sim_time = 1ULL;
    bool resumed = false;

    if (!ckpt_in.empty()) {
        if (!eng.load_sc19v4s(ckpt_in)) {
            std::fprintf(stderr, "Failed to load --ckpt-in '%s'\n", ckpt_in.c_str());
            return 1;
        }
        sim_time = eng.fetch_world_cursor() + 1ULL;
        resumed = true;
    } else {
        uint32_t hot_cap  = std::max(4096u, num_frontiers * 32u);
        uint32_t cold_cap = std::max(1024u, num_frontiers * 8u);
        eng.init(num_nodes, num_frontiers, hot_cap, cold_cap, 20261216ULL, eg2, clip);

        std::vector<NodeV3S> init_nodes(eng.ctx.num_nodes);
        CUDA_CHECK(cudaMemcpy(init_nodes.data(), eng.ctx.nodes, eng.ctx.num_nodes * sizeof(NodeV3S), cudaMemcpyDeviceToHost));
        uint32_t init_mature = (eng.ctx.num_nodes > 16u) ? (eng.ctx.num_nodes * 4u) / 5u : (eng.ctx.num_nodes - 4u);
        uint32_t seed_f      = std::max(4u, eng.ctx.num_frontiers / 2u);
        std::vector<FrontierV3S> h_frontiers(eng.ctx.num_frontiers, FrontierV3S{});

        uint64_t rng = 0x501911AEULL;
        auto next_f = [&]() -> float {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return float(int32_t(rng >> 33)) / float(1u << 30) - 1.0f;
        };

        for (uint32_t i = 0; i < seed_f; ++i) {
            uint32_t nslot = (i * 97u) % init_mature;
            float vel[S3_DIM];
            for (uint32_t d = 0; d < S3_DIM; ++d) vel[d] = 0.12f * next_f();
            h_frontiers[i] = make_host_frontier(
                0x300000ULL + uint64_t(i + 1u), nslot, init_nodes[nslot],
                init_nodes[nslot].z_proto, vel, init_nodes[nslot].z_proto,
                eng.h_geom_meta.key, 0ULL);
            h_frontiers[i].prog_id = i % 4u;
        }
        CUDA_CHECK(cudaMemcpy(eng.ctx.frontiers, h_frontiers.data(), eng.ctx.num_frontiers * sizeof(FrontierV3S), cudaMemcpyHostToDevice));

        std::vector<__half> h_n_fine(size_t(eng.ctx.num_nodes) * S3_FINE_DIM);
        std::vector<__half> h_f_fine(size_t(eng.ctx.num_frontiers) * S3_FINE_DIM, __float2half(0.0f));
        CUDA_CHECK(cudaMemcpy(h_n_fine.data(), eng.ctx.node_z_fine, h_n_fine.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < seed_f; ++i) {
            uint32_t nslot = h_frontiers[i].cur_node_slot;
            std::memcpy(&h_f_fine[size_t(i) * S3_FINE_DIM], &h_n_fine[size_t(nslot) * S3_FINE_DIM], S3_FINE_DIM * sizeof(__half));
        }
        CUDA_CHECK(cudaMemcpy(eng.ctx.frontier_z_fine, h_f_fine.data(), h_f_fine.size() * sizeof(__half), cudaMemcpyHostToDevice));
        eng.sync();
    }

    // Prepare independent external sensory stimulus bank (NEVER derived from z_hat_h1!)
    std::vector<float> ext_vecs;
    uint32_t ext_n = 0u;
    if (eg2 && eg2->n > 0u) {
        ext_n = eg2->n;
        ext_vecs = eg2->coarse_32;
    } else if (clip && clip->n > 0u) {
        ext_n = clip->n;
        ext_vecs = clip->proj_vecs;
    } else {
        ext_n = 64u;
        ext_vecs.resize(size_t(ext_n) * S3_DIM, 0.0f);
        uint64_t srng = 0xE87E8701ULL;
        for (uint32_t i = 0; i < ext_n; ++i) {
            float* v = &ext_vecs[size_t(i) * S3_DIM];
            for (uint32_t d = 0; d < S3_DIM; ++d) {
                srng = srng * 6364136223846793005ULL + 1442695040888963407ULL;
                v[d] = float(int32_t(srng >> 33)) / float(1u << 30) - 1.0f;
            }
            h_vec_normalize(v, S3_DIM);
        }
    }

    const uint32_t q_steps    = std::max(1u, quantum);
    const bool sensory_enabled = (sensory_interval_sec > 0.0);
    const char* ext_sched_mode = sensory_enabled ? "periodic_pulse_stateless" : "silence_only";
    double safe_obs_iv         = (obs_interval_sec > 0.05) ? obs_interval_sec : 1.0;
    double safe_sens_iv        = sensory_enabled ? std::max(0.05, sensory_interval_sec) : 0.0;
    double safe_ckpt_iv        = (ckpt_interval_sec > 0.5) ? ckpt_interval_sec : 30.0;

    auto t_start      = std::chrono::steady_clock::now();
    double next_obs   = safe_obs_iv;
    double next_sens  = sensory_enabled ? safe_sens_iv : 1e30;
    double next_ck    = safe_ckpt_iv;
    uint64_t wave_i   = 0ULL;
    uint64_t ext_cursor = resumed ? (sim_time % ext_n) : 0ULL;
    uint64_t observed_packets_ingested = 0ULL;

    std::vector<FrontierV3S> h_f_buf(eng.ctx.num_frontiers);

    auto emit_summary = [&](double wall_sec) {
        eng.sync();
        SemanticStatsV3S st           = eng.fetch_stats();
        uint64_t deferred             = eng.fetch_deferred_ready();
        uint64_t fine_hits            = eng.fetch_fine_refine_hits();
        uint64_t endogenous_imagined  = eng.fetch_endogenous_imagined_acts();
        CUDA_CHECK(cudaMemcpy(h_f_buf.data(), eng.ctx.frontiers, h_f_buf.size() * sizeof(FrontierV3S), cudaMemcpyDeviceToHost));
        uint32_t c_active = 0u, c_weak = 0u, c_quiescent = 0u;
        for (const auto& f : h_f_buf) {
            if (f.status == FRONTIER_ACTIVE || f.status == FRONTIER_RETRO) ++c_active;
            else if (f.status == FRONTIER_WEAK)      ++c_weak;
            else if (f.status == FRONTIER_QUIESCENT) ++c_quiescent;
        }
        std::printf(
            "{\"wall_sec\":%.3f,\"external_schedule_mode\":\"%s\","
            "\"active\":%u,\"weak\":%u,\"quiescent\":%u,"
            "\"useful_transitions\":%llu,\"endogenous_imagined_acts\":%llu,"
            "\"observed_packets_ingested\":%llu,\"pred_attempts\":%llu,"
            "\"outcomes_grounded\":%llu,\"deferred_ready\":%llu,\"fine_refine_hits\":%llu}\n",
            wall_sec, ext_sched_mode, c_active, c_weak, c_quiescent,
            (unsigned long long)st.useful_transitions,
            (unsigned long long)endogenous_imagined,
            (unsigned long long)observed_packets_ingested,
            (unsigned long long)st.predictions_committed,
            (unsigned long long)st.outcomes_grounded,
            (unsigned long long)deferred,
            (unsigned long long)fine_hits);
        std::fflush(stdout);
    };

    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (elapsed >= duration_sec) break;

        // Run bounded native quantum (NO forced energy top-up; expire overdue pending predictions)
        if (!sensory_enabled || (wave_i % 4ULL) == 3ULL) {
            eng.step_silence(sim_time, q_steps);
        } else {
            eng.expire_pending_gpu(sim_time);
            eng.step_wave(sim_time, q_steps, false, false, 0ULL, 0xFFFFFFFFu, nullptr);
        }
        sim_time += uint64_t(q_steps);
        ++wave_i;

        if ((wave_i % 4ULL) == 0ULL) {
            eng.sync();
        }

        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        // Independent external sensory ingress (ONLY when --sensory-interval-sec > 0; ZERO arbitrary fixture grounding!)
        if (sensory_enabled && elapsed >= next_sens) {
            std::vector<OrganPacketV3S> pkts;
            pkts.reserve(4);
            for (uint32_t s = 0; s < 4u; ++s) {
                uint32_t idx = static_cast<uint32_t>((ext_cursor++) % ext_n);
                OrganPacketV3S sp{};
                sp.geom_key            = eng.h_geom_meta.key;
                sp.organ_space_key     = eng.h_geom_meta.key;
                sp.prompt_profile_hash = eng.h_geom_meta.prompt_profile_hash;
                sp.direction           = 0u; // SENSORY_IN only; zero grounding without explicit (target_pred_key, target_horizon)
                sp.obs_time            = sim_time;
                h_vec_copy(sp.z_vec, &ext_vecs[size_t(idx) * S3_DIM], S3_DIM);
                uint32_t idx_prev = (idx + ext_n - 1u) % ext_n;
                for (uint32_t d = 0; d < S3_DIM; ++d) {
                    sp.vel_obs[d] = 0.25f * (ext_vecs[size_t(idx) * S3_DIM + d] - ext_vecs[size_t(idx_prev) * S3_DIM + d]);
                }
                pkts.push_back(sp);
            }
            eng.ingest_packets(pkts);
            observed_packets_ingested += pkts.size();
            while (next_sens <= elapsed) next_sens += safe_sens_iv;
        }

        // Telemetry print cadence (--obs-interval-sec, completely decoupled from sensory ingress)
        if (elapsed >= next_obs) {
            emit_summary(elapsed);
            while (next_obs <= elapsed) next_obs += safe_obs_iv;
        }

        if (!ckpt_out.empty() && elapsed >= next_ck) {
            (void)eng.save_sc19v4s(ckpt_out);
            while (next_ck <= elapsed) next_ck += safe_ckpt_iv;
        }
    }

    double final_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    emit_summary(final_wall);

    bool ckpt_ok = true;
    if (!ckpt_out.empty()) {
        ckpt_ok = eng.save_sc19v4s(ckpt_out);
    }
    SemanticStatsV3S st_final = eng.fetch_stats();
    return (st_final.finite_ok == 1u && ckpt_ok) ? 0 : 1;
}

// ============================================================================
// Main CLI Entrypoint
// ============================================================================
int main(int argc, char** argv) {
    std::string mode              = "accept";
    int         device_id         = 0;
    std::string eg2_bin           = "~/.cache/synaptic-continuum/so19_embeddinggemma2/eg2_fixture.bin";
    uint32_t    nodes             = 8192u;
    uint32_t    frontiers         = 1024u;
    uint32_t    quantum           = 4u;
    double      smoke_sec         = 15.0;
    double      duration_sec      = 60.0;
    double      ckpt_interval_sec    = 30.0;
    double      obs_interval_sec     = 1.0;
    double      sensory_interval_sec = 0.0;
    std::string ckpt_path         = "/tmp/so19_v3s_cuda.sc19v4s";
    std::string ckpt_in           = "";
    std::string ckpt_out          = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--mode") {
            mode = need_val("--mode");
        } else if (arg == "--device") {
            device_id = std::atoi(need_val("--device"));
        } else if (arg == "--eg2-bin") {
            eg2_bin = need_val("--eg2-bin");
        } else if (arg == "--nodes") {
            nodes = static_cast<uint32_t>(std::strtoul(need_val("--nodes"), nullptr, 10));
        } else if (arg == "--frontiers") {
            frontiers = static_cast<uint32_t>(std::strtoul(need_val("--frontiers"), nullptr, 10));
        } else if (arg == "--quantum") {
            quantum = static_cast<uint32_t>(std::strtoul(need_val("--quantum"), nullptr, 10));
        } else if (arg == "--smoke-sec") {
            smoke_sec = std::atof(need_val("--smoke-sec"));
        } else if (arg == "--duration-sec") {
            duration_sec = std::atof(need_val("--duration-sec"));
        } else if (arg == "--ckpt-interval-sec") {
            ckpt_interval_sec = std::atof(need_val("--ckpt-interval-sec"));
        } else if (arg == "--obs-interval-sec") {
            obs_interval_sec = std::atof(need_val("--obs-interval-sec"));
        } else if (arg == "--sensory-interval-sec") {
            sensory_interval_sec = std::atof(need_val("--sensory-interval-sec"));
        } else if (arg == "--ckpt") {
            ckpt_path = need_val("--ckpt");
        } else if (arg == "--ckpt-in") {
            ckpt_in = need_val("--ckpt-in");
        } else if (arg == "--ckpt-out") {
            ckpt_out = need_val("--ckpt-out");
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: %s [--mode accept|smoke|live|diag] [--device D] [--eg2-bin PATH] "
                        "[--nodes N] [--frontiers F] [--quantum Q] [--smoke-sec S] [--duration-sec S] "
                        "[--ckpt PATH] [--ckpt-in PATH] [--ckpt-out PATH] "
                        "[--ckpt-interval-sec C] [--obs-interval-sec O] [--sensory-interval-sec S]\n", argv[0]);
            return 0;
        }
    }

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0 || device_id < 0 || device_id >= dev_count) {
        std::fprintf(stderr, "Invalid CUDA device %d (available: %d)\n", device_id, dev_count);
        return 2;
    }
    CUDA_CHECK(cudaSetDevice(device_id));

    // Load EmbeddingGemma-2 dataset with graceful fallback to CLIP -> synthetic
    EmbeddingGemma2Dataset eg2_ds;
    ClipEmbeddingDataset   clip_ds;
    const EmbeddingGemma2Dataset* eg2_ptr  = nullptr;
    const ClipEmbeddingDataset*   clip_ptr = nullptr;
    std::string ds_source = "synthetic";

    std::string resolved_eg2 = expand_home_path(eg2_bin);
    if (load_embeddinggemma2_dataset(resolved_eg2, eg2_ds)) {
        eg2_ptr   = &eg2_ds;
        ds_source = "embeddinggemma2";
    } else {
        std::string clip_fallback = expand_home_path(
            "~/.cache/synaptic-continuum/so19_clip_vit_b32/clip_vit_b32_512d.bin");
        if (load_cached_clip_dataset(clip_fallback, clip_ds)) {
            clip_ptr  = &clip_ds;
            ds_source = "clip_fallback";
        }
    }

    if (mode == "accept") {
        return run_accept_suite(eg2_ptr, clip_ptr, ds_source, ckpt_path, device_id);
    } else if (mode == "smoke") {
        return run_smoke(eg2_ptr, clip_ptr, ds_source, nodes, frontiers, smoke_sec, ckpt_path, device_id);
    } else if (mode == "diag") {
        return run_diag(eg2_ptr, clip_ptr, ds_source, quantum, device_id);
    } else if (mode == "live") {
        return run_live(eg2_ptr, clip_ptr, nodes, frontiers, quantum, duration_sec,
                        ckpt_interval_sec, obs_interval_sec, sensory_interval_sec, ckpt_in, ckpt_out);
    } else {
        std::fprintf(stderr, "Unknown --mode '%s' (expected 'accept', 'smoke', 'live', or 'diag')\n", mode.c_str());
        return 2;
    }
}
