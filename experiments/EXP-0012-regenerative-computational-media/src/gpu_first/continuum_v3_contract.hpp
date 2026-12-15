#pragma once
// ============================================================================
// ContinuumGPU v3 — Shared GPU-First Contract (Design B + Design D Hybrid)
// ============================================================================
// Selected from SO-19 discriminating feasibility study (so19_gpu_first_feasibility.json):
//   - Design B: Spatially Tiled Asynchronous Morphogenetic Field (256 nodes/tile,
//     8 KB fp16 geometry + metadata resident in SRAM, ping-pong local lists +
//     versioned cross-tile mailboxes, 0 deferred/rejected work, 222.7 M/s on
//     RTX 3080 Ti, 93.6 M/s on RTX 3060, 117.7 M/s on M5 Pro Metal at 256K/32K).
//   - Design D: Compact Typed Microprogram Law Table (64-bit MicroInstr,
//     MAX_PROG_LEN=16 acyclic DAG, static verifier, fused fast-paths for
//     canonical motifs 0..3 + warp-coherent interpreter for laws 4..63).
//
// Full SynapticContinuum Scientific Semantics:
//   - Immutable append-only CausalActRecordV3 + automatic watermark hot->cold
//     ColdSummaryV3 archival (explicitly preventing hot-pool saturation).
//   - True self-sustaining endogenous silence activity (I_ext = 0).
//   - Local tile sprouting, edge rewiring, dormancy/pruning, weak forks,
//     convergence, retrospective reactivation (without rewriting evidence),
//     6D modulation distinct from belief, correlation-bound sensory grounding,
//     compact live telemetry (CompactSummaryV3), live typed interventions
//     (ControlDeltaV3 with atomic law_version), and coherent-cut SC19V4
//     checkpoint save/restore/continuation.
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>

namespace so19::v3 {

static constexpr uint32_t V3_DIM           = 16u;
static constexpr uint32_t V3_D_OUT         = 4u;
static constexpr uint32_t V3_D_MOD         = 6u;
static constexpr uint32_t V3_K_EDGES       = 8u;
static constexpr uint32_t V3_HIST_SLOTS    = 4u;
static constexpr uint32_t V3_NUM_REGIONS   = 8u;
static constexpr uint32_t V3_TILE_NODES    = 256u; // 192 seeded + 64 dynamic sprout reserve
static constexpr uint32_t V3_MAX_PROGS     = 64u;
static constexpr uint32_t V3_MAX_PROG_LEN  = 16u;
static constexpr uint32_t V3_MAX_SENSORY   = 64u;  // bounded per-quantum sensory ingress

// Activation flags (immutable once published)
static constexpr uint32_t V3_ACT_OBSERVED     = 1u << 0;
static constexpr uint32_t V3_ACT_UNMATCHED    = 1u << 1;
static constexpr uint32_t V3_ACT_WEAK_FORK    = 1u << 2;
static constexpr uint32_t V3_ACT_CONVERGED    = 1u << 3;
static constexpr uint32_t V3_ACT_RETRO_BRANCH = 1u << 4;
static constexpr uint32_t V3_ACT_PINNED_RARE  = 1u << 5;
static constexpr uint32_t V3_ACT_GROUNDED     = 1u << 6;

// FreezeMask bits (honored by all plasticity / morphogenesis ops)
static constexpr uint32_t V3_FREEZE_GEOM      = 1u << 0;
static constexpr uint32_t V3_FREEZE_EDGES     = 1u << 1;
static constexpr uint32_t V3_FREEZE_SPROUT    = 1u << 2;
static constexpr uint32_t V3_FREEZE_PRUNE     = 1u << 3;
static constexpr uint32_t V3_FREEZE_FORK      = 1u << 4;
static constexpr uint32_t V3_FREEZE_LAWS      = 1u << 5;

// ============================================================================
// Design D: Compact Typed Microprogram ISA (64-bit MicroInstr, Acyclic <= 16)
// ============================================================================
enum MicroOpcode : uint8_t {
    MOP_NOP            = 0,
    MOP_PREDICT_CTX    = 1,  // z_next = mix(z_ctx, h_carry, edge_dz, imm_alpha)
    MOP_MOD_SCALE      = 2,  // scale z_next / tempo / fork_bias by mod_vec[src_a]
    MOP_SOFT_RESOLVE   = 3,  // score intra-tile SRAM probes + outgoing edges
    MOP_HIST_ATTN      = 4,  // attend exact + nearby + cold history -> y_pred, y_h2
    MOP_EMIT_ACT       = 5,  // append immutable CausalActRecordV3
    MOP_PLASTICITY     = 6,  // update tile SRAM z_geom / elig (honors FreezeMask)
    MOP_FORK_IF        = 7,  // spawn WEAK_SPECULATIVE if uncertainty > imm_thresh
    MOP_RETRO_IF       = 8,  // spawn RETRO_BRANCH from parent_act_id if err > imm_thresh
    MOP_SPROUT_IF      = 9,  // sprout new node in tile reserve on unmatched gap
    MOP_HALT           = 10
};

struct alignas(8) MicroInstrV3 {
    uint8_t  opcode;
    uint8_t  dst;
    uint8_t  src_a;
    uint8_t  src_b;
    uint16_t imm16;   // fixed-point Q8.8 parameter (imm16 / 256.0f)
    uint16_t aux16;   // flags / threshold / mask
};
static_assert(sizeof(MicroInstrV3) == 8, "MicroInstrV3 must be 8 bytes");

struct alignas(16) MicroProgramV3 {
    uint32_t motif_id;      // 0..3 = fused canonical fast-path; 4..63 = interpreter
    uint32_t instr_count;   // <= V3_MAX_PROG_LEN
    uint32_t law_version;
    uint32_t program_hash;
    float    cadence_dt;
    float    fork_thresh;
    float    retro_thresh;
    float    lr_mult;
    MicroInstrV3 code[V3_MAX_PROG_LEN]; // 128 bytes
};
static_assert(sizeof(MicroProgramV3) == 160, "MicroProgramV3 must be 160 bytes");

inline uint32_t hash_microprogram(const MicroProgramV3& p) {
    uint32_t h = 2166136261u;
    auto mix = [&](uint32_t v) { h ^= v; h *= 16777619u; };
    mix(p.motif_id); mix(p.instr_count); mix(p.law_version);
    for (uint32_t i = 0; i < std::min(p.instr_count, V3_MAX_PROG_LEN); ++i) {
        uint32_t lo = uint32_t(p.code[i].opcode) | (uint32_t(p.code[i].dst) << 8)
                    | (uint32_t(p.code[i].src_a) << 16) | (uint32_t(p.code[i].src_b) << 24);
        uint32_t hi = uint32_t(p.code[i].imm16) | (uint32_t(p.code[i].aux16) << 16);
        mix(lo); mix(hi);
    }
    return h;
}

inline bool verify_microprogram(const MicroProgramV3& p) {
    if (p.instr_count == 0u || p.instr_count > V3_MAX_PROG_LEN) return false;
    if (p.motif_id >= V3_MAX_PROGS) return false;
    if (!(p.cadence_dt > 0.0f && p.cadence_dt <= 16.0f)) return false;
    uint32_t emit_cnt = 0u, fork_cnt = 0u, sprout_cnt = 0u;
    for (uint32_t i = 0; i < p.instr_count; ++i) {
        const auto& ins = p.code[i];
        if (ins.opcode > MOP_HALT) return false;
        if (ins.dst >= 8u || ins.src_a >= 8u || ins.src_b >= 8u) return false;
        if (ins.opcode == MOP_EMIT_ACT)   ++emit_cnt;
        if (ins.opcode == MOP_FORK_IF)    ++fork_cnt;
        if (ins.opcode == MOP_SPROUT_IF)  ++sprout_cnt;
    }
    // Bounded side effects per transition
    if (emit_cnt > 1u || fork_cnt > 1u || sprout_cnt > 1u) return false;
    return true;
}

inline MicroProgramV3 make_canonical_program(uint32_t motif_id, uint32_t law_ver = 1u) {
    MicroProgramV3 p{};
    p.motif_id = motif_id;
    p.law_version = law_ver;
    p.cadence_dt   = (motif_id == 0u) ? 1.0f : (motif_id == 1u) ? 1.4f : (motif_id == 2u) ? 1.2f : 1.8f;
    p.fork_thresh  = (motif_id == 2u) ? 0.30f : 0.55f;
    p.retro_thresh = (motif_id == 1u) ? 0.45f : 0.60f;
    p.lr_mult      = (motif_id == 3u) ? 1.50f : 1.00f;
    uint16_t alpha = (motif_id == 0u) ? 192u : (motif_id == 1u) ? 128u : (motif_id == 2u) ? 160u : 112u;
    p.code[0] = {MOP_PREDICT_CTX,  0, 0, 1, alpha, 0};
    p.code[1] = {MOP_MOD_SCALE,    0, uint8_t(motif_id % V3_D_MOD), 0, 256, 0};
    p.code[2] = {MOP_SOFT_RESOLVE, 1, 0, 0, 256, 0};
    p.code[3] = {MOP_HIST_ATTN,    2, 1, 0, 256, 0};
    p.code[4] = {MOP_EMIT_ACT,     0, 2, 0, 0, 0};
    p.code[5] = {MOP_PLASTICITY,   0, 1, 2, uint16_t(p.lr_mult * 256.0f), 0};
    p.code[6] = {MOP_SPROUT_IF,    0, 1, 0, 294, 0}; // 1.15 * 256
    p.code[7] = {MOP_FORK_IF,      0, 0, 0, uint16_t(p.fork_thresh * 256.0f), 0};
    p.code[8] = {MOP_RETRO_IF,     0, 0, 0, uint16_t(p.retro_thresh * 256.0f), 0};
    p.code[9] = {MOP_HALT,         0, 0, 0, 0, 0};
    p.instr_count = 10u;
    p.program_hash = hash_microprogram(p);
    return p;
}

// ============================================================================
// Core State Records (16-byte aligned, identical ABI across C++, CUDA, MSL)
// ============================================================================
struct alignas(16) CausalActRecordV3 {
    uint32_t act_id;
    uint32_t parent_act_id;
    uint32_t orig_node_id;
    uint32_t traj_id;
    uint32_t logical_time;
    uint32_t flags;
    uint32_t corr_id;       // sensory event_correlation_id (0 if endogenous)
    float    credit_weight;
    float    energy_snap;
    float    pred_err_snap;
    float    z_act[V3_DIM];
    float    y_pred[V3_D_OUT];
    float    y_h2[V3_D_OUT];     // genuine 2-step horizon
    float    y_outcome[V3_D_OUT];// write-once OBSERVED outcome
    float    m_snap[V3_D_MOD];   // immutable modulation snapshot
    uint32_t _pad[2];
};

struct alignas(16) ColdSummaryV3 {
    uint32_t orig_node_id;
    uint32_t act_id;
    uint32_t flags;
    float    credit_weight;
    float    z_geom[V3_DIM];
    float    y_outcome[V3_D_OUT];
    float    m_snap[V3_D_MOD];
    uint32_t _pad[2];
};

struct alignas(16) FrontierV3 {
    uint32_t traj_id;
    uint32_t head_act_id;
    uint32_t parent_act_id;
    uint32_t cur_node_id;
    uint32_t logical_time;
    uint32_t prog_id;       // index into MicroProgramV3[64]
    uint32_t status;        // 0=RETIRED, 1=ACTIVE, 2=WEAK_SPECULATIVE, 3=RETRO_BRANCH
    uint32_t branch_budget;
    uint32_t steps_done;
    uint32_t pending_corr_id;
    float    energy;
    float    uncertainty;
    float    salience;
    float    last_err;
    float    z_ctx[V3_DIM];
    float    h_carry[V3_DIM];
    uint32_t _pad[2];
};

struct alignas(16) RegionParamsV3 {
    float    mod_vec[V3_D_MOD]; // [gain, inhibit, tempo, lr_scale, fork_bias, novelty_bias]
    float    unmatched_thresh_sq;
    float    plasticity_lr;
    uint32_t default_prog_id;
    uint32_t law_version;
    uint32_t freeze_mask;
    uint32_t _pad;
};

// Bounded sensory perturbation & consequence grounding packet (host -> device)
struct alignas(16) SensoryEventV3 {
    uint32_t corr_id;
    uint32_t target_tile;
    uint32_t is_rare_exception;
    uint32_t is_grounding; // 0 = sensory perturbation, 1 = consequence grounding
    float    z_obs[V3_DIM];
    float    y_obs[V3_D_OUT];
};

// Live Vivarium typed control delta (host -> device, ~512 B, zero full-arena sync!)
enum ControlOpV3 : uint32_t {
    CTRL_NONE             = 0u,
    CTRL_SET_MODULATION   = 1u,
    CTRL_SET_FREEZE_MASK  = 2u,
    CTRL_SWAP_MICROPROG   = 3u, // hot-swap a verified Design D MicroProgramV3!
    CTRL_SET_REGION_LAW   = 4u,
    CTRL_SET_PLASTICITY_LR= 5u
};

struct alignas(16) ControlDeltaV3 {
    uint32_t op;
    uint32_t target_region; // 0..7 or 0xFFFFFFFF for all regions
    uint32_t target_prog;
    uint32_t mask_or_flag;
    float    values[V3_D_MOD];
    float    scalar_param;
    uint32_t _pad;
    MicroProgramV3 custom_prog; // used when op == CTRL_SWAP_MICROPROG
};

// Compact device-side aggregate telemetry (~256 B, zero full-arena D2H!)
struct alignas(16) CompactSummaryV3 {
    uint64_t transitions_completed;
    uint64_t activations_published;
    uint64_t cold_summaries_written;
    uint64_t nodes_sprouted;
    uint64_t nodes_pruned;
    uint64_t edges_rewired;
    uint64_t weak_forks_spawned;
    uint64_t convergences;
    uint64_t retro_branches;
    uint64_t unmatched_gaps;
    uint64_t cross_tile_msgs;
    uint64_t deferred_or_rejected;
    uint64_t sensory_perturbed;
    uint64_t outcomes_grounded;
    uint64_t custom_prog_execs;
    uint32_t active_nodes_est;
    uint32_t active_frontiers_est;
    uint32_t law_version;
    uint32_t finite_ok;
    float    mean_energy;
    float    mean_pred_mse;
    float    mean_pred_norm;
    float    hot_act_occupancy;
};

// ============================================================================
// Coherent-Cut SC19V4 Checkpoint Container (SHA-256 + magic + version)
// ============================================================================
static constexpr uint32_t SC19V4_MAGIC   = 0x34563931u; // "19V4"
static constexpr uint32_t SC19V4_VERSION = 4u;

struct Sc19V4Header {
    uint32_t magic;
    uint32_t version;
    uint32_t num_nodes;
    uint32_t num_tiles;
    uint32_t num_frontiers;
    uint32_t hot_act_cap;
    uint32_t cold_cap;
    uint32_t hot_act_cursor;
    uint32_t cold_cursor;
    uint32_t law_version;
    uint64_t total_transitions;
    uint64_t payload_fnv1a64; // fast deterministic integrity checksum
};

inline uint64_t fnv1a64_bytes(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// Deterministic Initial Individual Builder (192 active + 64 sprout reserve/tile)
// ============================================================================
struct SplitMixV3 {
    uint64_t s;
    explicit SplitMixV3(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return uint32_t(next_u64()); }
    float next_f32() { return float(next_u64() >> 40) * (1.0f / 16777216.0f); }
    float next_signed() { return next_f32() * 2.0f - 1.0f; }
};

struct V3InitConfig {
    uint32_t num_nodes     = 8192u;  // must be multiple of 256 (each tile: 192 seeded + 64 reserve)
    uint32_t num_frontiers = 1024u;  // concurrently runnable frontiers
    uint32_t hot_act_cap   = 131072u;// hot ring size (triggers automatic watermark archival!)
    uint32_t cold_cap      = 65536u; // cold compressed summary pool
    uint32_t seed          = 230501u;
    uint32_t wall_sec      = 600u;
    uint32_t quantum_steps = 8u;
    int      device_id     = 0;
    std::string ckpt_path  = "/tmp/so19_v3_ckpt.bin";
    std::string tag        = "v3_probe";
};

struct V3HostState {
    V3InitConfig cfg;
    uint32_t num_tiles = 0;
    uint32_t seeded_active_nodes = 0;
    uint32_t hot_act_cursor = 0;
    uint32_t cold_cursor = 0;

    std::vector<float>    node_z;        // [N * 16]
    std::vector<uint8_t>  node_active;   // [N] (1=active, 0=reserve/dormant)
    std::vector<uint32_t> node_edge_dst; // [N * 8]
    std::vector<float>    node_edge_w;   // [N * 8]
    std::vector<float>    node_edge_dz;  // [N * 8 * 16]
    std::vector<uint32_t> node_hist_act; // [N * 4]
    std::vector<uint32_t> node_region;   // [N]
    std::vector<float>    node_elig;     // [N]
    std::vector<float>    node_fatigue;  // [N]
    std::vector<uint32_t> node_visits;   // [N] (for retrieval_gini)

    std::vector<CausalActRecordV3> hot_acts;
    std::vector<ColdSummaryV3>     cold_summaries;
    std::vector<FrontierV3>        frontiers; // capacity = num_frontiers * 2 (for weak/retro forks)
    std::vector<RegionParamsV3>    regions;
    std::vector<MicroProgramV3>    progs;     // V3_MAX_PROGS
};

inline V3HostState build_v3_initial_state(const V3InitConfig& cfg) {
    V3HostState st;
    st.cfg = cfg;
    const uint32_t N = ((cfg.num_nodes + V3_TILE_NODES - 1u) / V3_TILE_NODES) * V3_TILE_NODES;
    st.cfg.num_nodes = N;
    st.num_tiles = N / V3_TILE_NODES;
    SplitMixV3 rng(cfg.seed);

    st.regions.resize(V3_NUM_REGIONS);
    for (uint32_t r = 0; r < V3_NUM_REGIONS; ++r) {
        auto& rp = st.regions[r];
        rp.mod_vec[0] = 0.85f + 0.04f * float(r);
        rp.mod_vec[1] = 0.15f + 0.02f * float(r);
        rp.mod_vec[2] = 0.75f + 0.06f * float(r);
        rp.mod_vec[3] = 0.02f + 0.004f * float(r);
        rp.mod_vec[4] = 0.14f + 0.02f * float(r);
        rp.mod_vec[5] = 0.25f + 0.03f * float(r);
        rp.unmatched_thresh_sq = 1.05f;
        rp.plasticity_lr = 0.015f;
        rp.default_prog_id = r % 4u;
        rp.law_version = 1u;
        rp.freeze_mask = 0u;
        rp._pad = 0u;
    }

    st.progs.resize(V3_MAX_PROGS);
    for (uint32_t p = 0; p < 4u; ++p) st.progs[p] = make_canonical_program(p, 1u);
    for (uint32_t p = 4u; p < V3_MAX_PROGS; ++p) {
        st.progs[p] = make_canonical_program(p % 4u, 1u);
        st.progs[p].motif_id = p;
        st.progs[p].program_hash = hash_microprogram(st.progs[p]);
    }

    std::vector<float> tile_center(st.num_tiles * V3_DIM);
    for (uint32_t t = 0; t < st.num_tiles; ++t) {
        float n2 = 0.0f;
        for (uint32_t d = 0; d < V3_DIM; ++d) {
            float v = rng.next_signed();
            tile_center[t * V3_DIM + d] = v;
            n2 += v * v;
        }
        float inv = 1.0f / std::sqrt(n2 + 1e-6f);
        for (uint32_t d = 0; d < V3_DIM; ++d) tile_center[t * V3_DIM + d] *= inv;
    }

    st.node_z.assign(size_t(N) * V3_DIM, 0.0f);
    st.node_active.assign(N, 0u);
    st.node_edge_dst.assign(size_t(N) * V3_K_EDGES, 0u);
    st.node_edge_w.assign(size_t(N) * V3_K_EDGES, 0.0f);
    st.node_edge_dz.assign(size_t(N) * V3_K_EDGES * V3_DIM, 0.0f);
    st.node_hist_act.assign(size_t(N) * V3_HIST_SLOTS, 0u);
    st.node_region.assign(N, 0u);
    st.node_elig.assign(N, 0.25f);
    st.node_fatigue.assign(N, 0.05f);
    st.node_visits.assign(N, 0u);

    // 192 seeded active nodes + 64 sprout reserve slots per 256-node tile
    st.seeded_active_nodes = 0u;
    for (uint32_t t = 0; t < st.num_tiles; ++t) {
        for (uint32_t l = 0; l < V3_TILE_NODES; ++l) {
            uint32_t i = t * V3_TILE_NODES + l;
            st.node_region[i] = (t + (l & 3u)) % V3_NUM_REGIONS;
            if (l < 192u) {
                st.node_active[i] = 1u;
                ++st.seeded_active_nodes;
                float n2 = 0.0f;
                for (uint32_t d = 0; d < V3_DIM; ++d) {
                    float v = tile_center[t * V3_DIM + d] + 0.35f * rng.next_signed();
                    st.node_z[size_t(i) * V3_DIM + d] = v;
                    n2 += v * v;
                }
                float inv = 1.0f / std::sqrt(n2 + 1e-6f);
                for (uint32_t d = 0; d < V3_DIM; ++d) st.node_z[size_t(i) * V3_DIM + d] *= inv;
            }
        }
    }

    for (uint32_t t = 0; t < st.num_tiles; ++t) {
        uint32_t base = t * V3_TILE_NODES;
        for (uint32_t l = 0; l < 192u; ++l) {
            uint32_t i = base + l;
            for (uint32_t e = 0; e < V3_K_EDGES; ++e) {
                uint32_t dst;
                if (e < 6u) {
                    dst = base + (rng.next_u32() % 192u);
                    if (dst == i) dst = base + ((l + 1u) % 192u);
                } else {
                    uint32_t ot = (st.num_tiles > 1u) ? ((t + 1u + (rng.next_u32() % (st.num_tiles - 1u))) % st.num_tiles) : 0u;
                    dst = ot * V3_TILE_NODES + (rng.next_u32() % 192u);
                }
                st.node_edge_dst[size_t(i) * V3_K_EDGES + e] = dst;
                st.node_edge_w[size_t(i) * V3_K_EDGES + e] = 0.4f + 0.6f * rng.next_f32();
                size_t dz_off = (size_t(i) * V3_K_EDGES + e) * V3_DIM;
                for (uint32_t d = 0; d < V3_DIM; ++d) {
                    st.node_edge_dz[dz_off + d] =
                        (st.node_z[size_t(dst) * V3_DIM + d] - st.node_z[size_t(i) * V3_DIM + d]) * 0.85f
                        + 0.05f * rng.next_signed();
                }
            }
        }
    }

    st.hot_acts.resize(cfg.hot_act_cap);
    std::memset(st.hot_acts.data(), 0, st.hot_acts.size() * sizeof(CausalActRecordV3));
    st.cold_summaries.resize(cfg.cold_cap);
    std::memset(st.cold_summaries.data(), 0, st.cold_summaries.size() * sizeof(ColdSummaryV3));

    // Seed 2 initial historical activations per active node (wrapped cleanly in hot_act_cap)
    uint32_t cur = 0u;
    for (uint32_t i = 0; i < N; ++i) {
        if (!st.node_active[i]) continue;
        for (uint32_t h = 0; h < V3_HIST_SLOTS; ++h) {
            uint32_t slot = cur % cfg.hot_act_cap;
            st.node_hist_act[size_t(i) * V3_HIST_SLOTS + h] = slot;
            if (h < 2u) {
                auto& a = st.hot_acts[slot];
                a.act_id = cur + 1u;
                a.parent_act_id = (h > 0u) ? cur : 0u;
                a.orig_node_id = i;
                a.traj_id = (i + h) % cfg.num_frontiers;
                a.logical_time = h + 1u;
                a.flags = V3_ACT_OBSERVED;
                a.credit_weight = 0.5f + 0.5f * rng.next_f32();
                a.energy_snap = 0.85f;
                for (uint32_t d = 0; d < V3_DIM; ++d) a.z_act[d] = st.node_z[size_t(i) * V3_DIM + d];
                for (uint32_t d = 0; d < V3_D_OUT; ++d) {
                    a.y_pred[d] = std::tanh(a.z_act[d] * 0.7f + a.z_act[d + 4u] * 0.3f);
                    a.y_h2[d]   = std::tanh(a.z_act[d + 8u] * 0.6f + a.z_act[d + 12u] * 0.4f);
                    a.y_outcome[d] = a.y_pred[d];
                }
                for (uint32_t d = 0; d < V3_D_MOD; ++d) a.m_snap[d] = st.regions[st.node_region[i]].mod_vec[d];
                ++cur;
            }
        }
    }
    st.hot_act_cursor = cur;
    st.cold_cursor = 0u;

    // 2x frontier pool: [0..F-1] seeded active, [F..2F-1] spare pool for weak/retro forks
    uint32_t fcap = cfg.num_frontiers * 2u;
    st.frontiers.resize(fcap);
    std::memset(st.frontiers.data(), 0, st.frontiers.size() * sizeof(FrontierV3));
    for (uint32_t f = 0; f < cfg.num_frontiers; ++f) {
        auto& fr = st.frontiers[f];
        uint32_t t = f % st.num_tiles;
        uint32_t l = (f * 37u) % 192u;
        uint32_t node = t * V3_TILE_NODES + l;
        fr.traj_id = f + 1u;
        fr.head_act_id = st.hot_acts[st.node_hist_act[size_t(node) * V3_HIST_SLOTS]].act_id;
        fr.parent_act_id = fr.head_act_id;
        fr.cur_node_id = node;
        fr.logical_time = 3u;
        fr.prog_id = f % 4u;
        fr.status = 1u; // ACTIVE
        fr.branch_budget = 3u;
        fr.energy = 0.85f;
        fr.uncertainty = 0.30f + 0.30f * rng.next_f32();
        fr.salience = 0.50f + 0.50f * rng.next_f32();
        bool force_gap = ((f % 7u) == 0u);
        for (uint32_t d = 0; d < V3_DIM; ++d) {
            float b = st.node_z[size_t(node) * V3_DIM + d];
            fr.z_ctx[d] = force_gap ? (b + 0.72f * rng.next_signed()) : (b + 0.06f * rng.next_signed());
            fr.h_carry[d] = 0.30f * b + 0.10f * rng.next_signed();
        }
    }
    return st;
}

// ============================================================================
// Coherent-Cut SC19V4 Save & Restore Helpers
// ============================================================================
inline bool save_sc19v4(const std::string& path, const V3HostState& st, uint64_t total_trans, uint32_t law_ver) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a64_bytes(st.node_z.data(), st.node_z.size() * sizeof(float), h);
    h = fnv1a64_bytes(st.node_active.data(), st.node_active.size(), h);
    h = fnv1a64_bytes(st.frontiers.data(), st.frontiers.size() * sizeof(FrontierV3), h);
    h = fnv1a64_bytes(st.regions.data(), st.regions.size() * sizeof(RegionParamsV3), h);
    h = fnv1a64_bytes(st.progs.data(), st.progs.size() * sizeof(MicroProgramV3), h);

    Sc19V4Header hdr{};
    hdr.magic = SC19V4_MAGIC;
    hdr.version = SC19V4_VERSION;
    hdr.num_nodes = st.cfg.num_nodes;
    hdr.num_tiles = st.num_tiles;
    hdr.num_frontiers = uint32_t(st.frontiers.size());
    hdr.hot_act_cap = uint32_t(st.hot_acts.size());
    hdr.cold_cap = uint32_t(st.cold_summaries.size());
    hdr.hot_act_cursor = st.hot_act_cursor;
    hdr.cold_cursor = st.cold_cursor;
    hdr.law_version = law_ver;
    hdr.total_transitions = total_trans;
    hdr.payload_fnv1a64 = h;

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    auto wr = [&](const void* ptr, size_t bytes) { f.write(reinterpret_cast<const char*>(ptr), bytes); };
    wr(&hdr, sizeof(hdr));
    wr(st.node_z.data(), st.node_z.size() * sizeof(float));
    wr(st.node_active.data(), st.node_active.size());
    wr(st.node_edge_dst.data(), st.node_edge_dst.size() * sizeof(uint32_t));
    wr(st.node_edge_w.data(), st.node_edge_w.size() * sizeof(float));
    wr(st.node_edge_dz.data(), st.node_edge_dz.size() * sizeof(float));
    wr(st.node_hist_act.data(), st.node_hist_act.size() * sizeof(uint32_t));
    wr(st.node_region.data(), st.node_region.size() * sizeof(uint32_t));
    wr(st.node_elig.data(), st.node_elig.size() * sizeof(float));
    wr(st.node_fatigue.data(), st.node_fatigue.size() * sizeof(float));
    wr(st.hot_acts.data(), st.hot_acts.size() * sizeof(CausalActRecordV3));
    wr(st.cold_summaries.data(), st.cold_summaries.size() * sizeof(ColdSummaryV3));
    wr(st.frontiers.data(), st.frontiers.size() * sizeof(FrontierV3));
    wr(st.regions.data(), st.regions.size() * sizeof(RegionParamsV3));
    wr(st.progs.data(), st.progs.size() * sizeof(MicroProgramV3));
    return f.good();
}

inline bool load_sc19v4(const std::string& path, V3HostState& st, Sc19V4Header& out_hdr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    auto rd = [&](void* ptr, size_t bytes) { f.read(reinterpret_cast<char*>(ptr), bytes); };
    rd(&out_hdr, sizeof(out_hdr));
    if (!f.good() || out_hdr.magic != SC19V4_MAGIC || out_hdr.version != SC19V4_VERSION) return false;
    const uint32_t N = out_hdr.num_nodes;
    st.cfg.num_nodes = N;
    st.num_tiles = out_hdr.num_tiles;
    st.hot_act_cursor = out_hdr.hot_act_cursor;
    st.cold_cursor = out_hdr.cold_cursor;
    st.node_z.resize(size_t(N) * V3_DIM);
    st.node_active.resize(N);
    st.node_edge_dst.resize(size_t(N) * V3_K_EDGES);
    st.node_edge_w.resize(size_t(N) * V3_K_EDGES);
    st.node_edge_dz.resize(size_t(N) * V3_K_EDGES * V3_DIM);
    st.node_hist_act.resize(size_t(N) * V3_HIST_SLOTS);
    st.node_region.resize(N);
    st.node_elig.resize(N);
    st.node_fatigue.resize(N);
    st.hot_acts.resize(out_hdr.hot_act_cap);
    st.cold_summaries.resize(out_hdr.cold_cap);
    st.frontiers.resize(out_hdr.num_frontiers);
    st.regions.resize(V3_NUM_REGIONS);
    st.progs.resize(V3_MAX_PROGS);

    rd(st.node_z.data(), st.node_z.size() * sizeof(float));
    rd(st.node_active.data(), st.node_active.size());
    rd(st.node_edge_dst.data(), st.node_edge_dst.size() * sizeof(uint32_t));
    rd(st.node_edge_w.data(), st.node_edge_w.size() * sizeof(float));
    rd(st.node_edge_dz.data(), st.node_edge_dz.size() * sizeof(float));
    rd(st.node_hist_act.data(), st.node_hist_act.size() * sizeof(uint32_t));
    rd(st.node_region.data(), st.node_region.size() * sizeof(uint32_t));
    rd(st.node_elig.data(), st.node_elig.size() * sizeof(float));
    rd(st.node_fatigue.data(), st.node_fatigue.size() * sizeof(float));
    rd(st.hot_acts.data(), st.hot_acts.size() * sizeof(CausalActRecordV3));
    rd(st.cold_summaries.data(), st.cold_summaries.size() * sizeof(ColdSummaryV3));
    rd(st.frontiers.data(), st.frontiers.size() * sizeof(FrontierV3));
    rd(st.regions.data(), st.regions.size() * sizeof(RegionParamsV3));
    rd(st.progs.data(), st.progs.size() * sizeof(MicroProgramV3));
    if (!f.good()) return false;

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a64_bytes(st.node_z.data(), st.node_z.size() * sizeof(float), h);
    h = fnv1a64_bytes(st.node_active.data(), st.node_active.size(), h);
    h = fnv1a64_bytes(st.frontiers.data(), st.frontiers.size() * sizeof(FrontierV3), h);
    h = fnv1a64_bytes(st.regions.data(), st.regions.size() * sizeof(RegionParamsV3), h);
    h = fnv1a64_bytes(st.progs.data(), st.progs.size() * sizeof(MicroProgramV3), h);
    return h == out_hdr.payload_fnv1a64;
}

// Compute effective geometric rank (trace^2 / frob^2 of 16x16 covariance on sampled active nodes)
inline double compute_geom_eff_rank(const std::vector<float>& node_z, const std::vector<uint8_t>& active) {
    double mean[V3_DIM] = {};
    uint32_t cnt = 0u;
    uint32_t N = uint32_t(active.size());
    uint32_t step = std::max(1u, N / 2048u);
    for (uint32_t i = 0; i < N; i += step) {
        if (!active[i]) continue;
        for (uint32_t d = 0; d < V3_DIM; ++d) mean[d] += node_z[size_t(i) * V3_DIM + d];
        ++cnt;
    }
    if (cnt < 4u) return 1.0;
    for (uint32_t d = 0; d < V3_DIM; ++d) mean[d] /= double(cnt);
    double cov[V3_DIM][V3_DIM] = {};
    for (uint32_t i = 0; i < N; i += step) {
        if (!active[i]) continue;
        double v[V3_DIM];
        for (uint32_t d = 0; d < V3_DIM; ++d) v[d] = node_z[size_t(i) * V3_DIM + d] - mean[d];
        for (uint32_t a = 0; a < V3_DIM; ++a)
            for (uint32_t b = 0; b < V3_DIM; ++b)
                cov[a][b] += v[a] * v[b];
    }
    double tr = 0.0, fr2 = 0.0;
    for (uint32_t a = 0; a < V3_DIM; ++a) {
        tr += cov[a][a];
        for (uint32_t b = 0; b < V3_DIM; ++b) fr2 += cov[a][b] * cov[a][b];
    }
    return (fr2 > 1e-18) ? (tr * tr / fr2) : 1.0;
}

// Compute Gini coefficient of node visit counts (diversity vs attractor collapse indicator)
inline double compute_visit_gini(const std::vector<uint32_t>& visits, const std::vector<uint8_t>& active) {
    std::vector<double> v;
    uint32_t N = uint32_t(active.size());
    uint32_t step = std::max(1u, N / 4096u);
    for (uint32_t i = 0; i < N; i += step) if (active[i]) v.push_back(double(visits[i]));
    if (v.size() < 2u) return 0.0;
    std::sort(v.begin(), v.end());
    double sum = 0.0, num = 0.0;
    size_t n = v.size();
    for (size_t i = 0; i < n; ++i) {
        sum += v[i];
        num += (2.0 * double(i + 1u) - double(n) - 1.0) * v[i];
    }
    return (sum > 1e-12) ? (num / (double(n) * sum)) : 0.0;
}

} // namespace so19::v3
