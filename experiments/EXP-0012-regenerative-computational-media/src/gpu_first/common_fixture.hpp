#pragma once
// ============================================================================
// SO-19 GPU-First Discriminating Feasibility Harness — Common Fixture & Contract
// ============================================================================
// Shared by Design A (Trajectory-Centric Persistent SIMT),
//           Design B (Spatially Tiled Asynchronous Morphogenetic Field),
//           Design C (Vectorized Population / Dataflow Medium),
//       and Design D (Programmable Local Microprograms).
//
// Guarantees identical initial state, identical native transition semantics,
// matched finite work budgets, and identical per-operator telemetry definitions
// across CUDA (RTX 3080 Ti / RTX 3060) and Apple Metal (M5 Pro).
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>

namespace so19::gpu_first {

static constexpr uint32_t GF_DIM          = 16u;
static constexpr uint32_t GF_D_OUT        = 4u;
static constexpr uint32_t GF_D_MOD        = 6u;
static constexpr uint32_t GF_K_EDGES      = 8u;
static constexpr uint32_t GF_HIST_SLOTS   = 4u;
static constexpr uint32_t GF_NUM_LAWS     = 4u;
static constexpr uint32_t GF_NUM_REGIONS  = 8u;
static constexpr uint32_t GF_TILE_NODES   = 256u; // physical neighborhood size

enum LawClass : uint32_t {
    LAW_FAST_PRED   = 0u, // fast cadence, geometry-heavy
    LAW_HIST_ASSOC  = 1u, // historical associative heavy
    LAW_EXPLORE_FORK= 2u, // high branching / novelty sensitivity
    LAW_CONSOLIDATE = 3u  // slow cadence, high plasticity/retention
};

// Append-only immutable causal activation record (128 bytes aligned)
struct alignas(16) CausalActRecord {
    uint32_t act_id;
    uint32_t parent_act_id;
    uint32_t orig_node_id;
    uint32_t traj_id;
    uint32_t logical_time;
    uint32_t flags;       // bit0=observed, bit1=unmatched_gap, bit2=weak_fork, bit3=converged
    float    credit_weight;
    float    energy_snap;
    float    z_act[GF_DIM];    // 64 B
    float    y_pred[GF_D_OUT]; // 16 B
    float    m_snap[GF_D_MOD]; // 24 B
    uint32_t _pad[2];          // 8 B -> total 144 B (multiple of 16)
};

// Hot runnable trajectory frontier record (SoA-convertible, 160 bytes)
struct alignas(16) FrontierRecord {
    uint32_t traj_id;
    uint32_t head_act_id;
    uint32_t cur_node_id;
    uint32_t logical_time;
    uint32_t law_class;
    uint32_t status;      // 1=ACTIVE, 2=WEAK_SPECULATIVE, 0=RETIRED
    uint32_t branch_budget;
    uint32_t steps_done;
    float    energy;
    float    uncertainty;
    float    cadence_dt;
    float    salience;
    float    z_ctx[GF_DIM];
    float    h_carry[GF_DIM];
};

// Region law & modulation parameters
struct alignas(16) RegionParams {
    float mod_vec[GF_D_MOD];    // [gain, inhibit, tempo, lr_scale, fork_bias, novelty_bias]
    float law_weights[GF_NUM_LAWS];
    float unmatched_thresh_sq;  // dist^2 threshold for unmatched gap -> sprout
    float plasticity_lr;
    uint32_t law_version;
    uint32_t freeze_mask;
};

struct FixtureConfig {
    uint32_t num_nodes          = 8192u;
    uint32_t num_frontiers      = 1024u;
    uint32_t target_transitions = 1048576u; // 1M matched transitions
    uint32_t max_act_log        = 2097152u; // 2M ring-backed append-only log
    uint32_t seed               = 230501u;
    uint32_t steps_per_quantum  = 8u;
    bool     free_run_silence   = false;
    uint32_t free_run_ms        = 3000u;
    int      mapping_mode       = 0;        // design-specific (e.g., 0=lane, 1=warp for A)
};

// Flat SoA host fixture uploaded identically to A, B, and C
struct CommonFixture {
    FixtureConfig cfg;
    uint32_t num_tiles = 0;
    uint32_t init_act_count = 0;

    // Node geometry & sparse directed adjacency (SoA)
    std::vector<float>    node_z;          // [num_nodes * GF_DIM]
    std::vector<uint32_t> node_edge_dst;   // [num_nodes * GF_K_EDGES]
    std::vector<float>    node_edge_w;     // [num_nodes * GF_K_EDGES]
    std::vector<float>    node_edge_dz;    // [num_nodes * GF_K_EDGES * GF_DIM]
    std::vector<uint32_t> node_hist_act;   // [num_nodes * GF_HIST_SLOTS]
    std::vector<uint32_t> node_law;        // [num_nodes]
    std::vector<uint32_t> node_region;     // [num_nodes]
    std::vector<float>    node_elig;       // [num_nodes]
    std::vector<float>    node_fatigue;    // [num_nodes]

    // Initial append-only causal activation history
    std::vector<CausalActRecord> init_acts;

    // Initial ready runnable frontiers (ALL num_frontiers are ACTIVE at t=0)
    std::vector<FrontierRecord> init_frontiers;

    // Regions
    std::vector<RegionParams> regions;
};

// Deterministic splitmix64 PRNG for identical fixture generation
struct SplitMix {
    uint64_t s;
    explicit SplitMix(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }
    float next_f32() { return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f); }
    float next_signed() { return next_f32() * 2.0f - 1.0f; }
};

inline CommonFixture build_common_fixture(const FixtureConfig& cfg) {
    CommonFixture fx;
    fx.cfg = cfg;
    const uint32_t N = cfg.num_nodes;
    const uint32_t F = cfg.num_frontiers;
    fx.num_tiles = (N + GF_TILE_NODES - 1u) / GF_TILE_NODES;

    SplitMix rng(cfg.seed);

    // 1. Regions
    fx.regions.resize(GF_NUM_REGIONS);
    for (uint32_t r = 0; r < GF_NUM_REGIONS; ++r) {
        auto& rp = fx.regions[r];
        rp.mod_vec[0] = 0.85f + 0.04f * float(r);  // gain
        rp.mod_vec[1] = 0.15f + 0.02f * float(r);  // inhibit
        rp.mod_vec[2] = 0.70f + 0.08f * float(r);  // tempo
        rp.mod_vec[3] = 0.02f + 0.005f * float(r); // lr_scale
        rp.mod_vec[4] = 0.12f + 0.02f * float(r);  // fork_bias
        rp.mod_vec[5] = 0.25f + 0.03f * float(r);  // novelty_bias
        for (uint32_t l = 0; l < GF_NUM_LAWS; ++l)
            rp.law_weights[l] = (l == (r % GF_NUM_LAWS)) ? 0.55f : 0.15f;
        rp.unmatched_thresh_sq = 1.15f;
        rp.plasticity_lr = 0.015f;
        rp.law_version = 1u;
        rp.freeze_mask = 0u;
    }

    // 2. Tile centers for learned spatial locality
    std::vector<float> tile_center(fx.num_tiles * GF_DIM);
    for (uint32_t t = 0; t < fx.num_tiles; ++t) {
        float norm2 = 0.0f;
        for (uint32_t d = 0; d < GF_DIM; ++d) {
            float v = rng.next_signed();
            tile_center[t * GF_DIM + d] = v;
            norm2 += v * v;
        }
        float inv = 1.0f / std::sqrt(norm2 + 1e-6f);
        for (uint32_t d = 0; d < GF_DIM; ++d) tile_center[t * GF_DIM + d] *= inv;
    }

    // 3. Nodes: geometry clustered per tile, 75% intra-tile edges + 25% cross-tile edges
    fx.node_z.resize(size_t(N) * GF_DIM);
    fx.node_edge_dst.resize(size_t(N) * GF_K_EDGES);
    fx.node_edge_w.resize(size_t(N) * GF_K_EDGES);
    fx.node_edge_dz.resize(size_t(N) * GF_K_EDGES * GF_DIM);
    fx.node_hist_act.resize(size_t(N) * GF_HIST_SLOTS);
    fx.node_law.resize(N);
    fx.node_region.resize(N);
    fx.node_elig.assign(N, 0.25f);
    fx.node_fatigue.assign(N, 0.05f);

    for (uint32_t i = 0; i < N; ++i) {
        uint32_t tile = i / GF_TILE_NODES;
        float norm2 = 0.0f;
        for (uint32_t d = 0; d < GF_DIM; ++d) {
            float v = tile_center[tile * GF_DIM + d] + 0.35f * rng.next_signed();
            fx.node_z[size_t(i) * GF_DIM + d] = v;
            norm2 += v * v;
        }
        float inv = 1.0f / std::sqrt(norm2 + 1e-6f);
        for (uint32_t d = 0; d < GF_DIM; ++d) fx.node_z[size_t(i) * GF_DIM + d] *= inv;

        fx.node_law[i] = i % GF_NUM_LAWS;
        fx.node_region[i] = (tile + (i & 3u)) % GF_NUM_REGIONS;
    }

    for (uint32_t i = 0; i < N; ++i) {
        uint32_t tile = i / GF_TILE_NODES;
        uint32_t tile_base = tile * GF_TILE_NODES;
        uint32_t tile_len  = std::min(GF_TILE_NODES, N - tile_base);
        for (uint32_t e = 0; e < GF_K_EDGES; ++e) {
            uint32_t dst;
            if (e < 6u) {
                // 75% local intra-tile edge
                dst = tile_base + (rng.next_u32() % tile_len);
                if (dst == i) dst = tile_base + ((i - tile_base + 1u) % tile_len);
            } else {
                // 25% cross-tile / cross-shard edge
                dst = rng.next_u32() % N;
                if (dst / GF_TILE_NODES == tile && fx.num_tiles > 1u) {
                    uint32_t other_tile = (tile + 1u + (rng.next_u32() % (fx.num_tiles - 1u))) % fx.num_tiles;
                    dst = std::min(N - 1u, other_tile * GF_TILE_NODES + (rng.next_u32() % GF_TILE_NODES));
                }
            }
            fx.node_edge_dst[size_t(i) * GF_K_EDGES + e] = dst;
            fx.node_edge_w[size_t(i) * GF_K_EDGES + e] = 0.4f + 0.6f * rng.next_f32();
            size_t dz_off = (size_t(i) * GF_K_EDGES + e) * GF_DIM;
            for (uint32_t d = 0; d < GF_DIM; ++d) {
                fx.node_edge_dz[dz_off + d] =
                    (fx.node_z[size_t(dst) * GF_DIM + d] - fx.node_z[size_t(i) * GF_DIM + d]) * 0.85f
                    + 0.05f * rng.next_signed();
            }
        }
    }

    // 4. Initial causal activation history (GF_HIST_SLOTS per node, capped cleanly if huge)
    fx.init_act_count = N * GF_HIST_SLOTS;
    fx.init_acts.resize(fx.init_act_count);
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t h = 0; h < GF_HIST_SLOTS; ++h) {
            uint32_t aid = i * GF_HIST_SLOTS + h;
            fx.node_hist_act[size_t(i) * GF_HIST_SLOTS + h] = aid;
            auto& a = fx.init_acts[aid];
            a.act_id = aid + 1u;
            a.parent_act_id = (h > 0u) ? aid : 0u;
            a.orig_node_id = i;
            a.traj_id = (i + h) % F;
            a.logical_time = h + 1u;
            a.flags = 1u; // observed seed history
            a.credit_weight = 0.5f + 0.5f * rng.next_f32();
            a.energy_snap = 0.8f;
            for (uint32_t d = 0; d < GF_DIM; ++d)
                a.z_act[d] = fx.node_z[size_t(i) * GF_DIM + d] + 0.08f * rng.next_signed();
            for (uint32_t d = 0; d < GF_D_OUT; ++d)
                a.y_pred[d] = std::tanh(a.z_act[d] * 0.7f + a.z_act[d + 4u] * 0.3f);
            for (uint32_t d = 0; d < GF_D_MOD; ++d)
                a.m_snap[d] = fx.regions[fx.node_region[i]].mod_vec[d];
            a._pad[0] = 0u; a._pad[1] = 0u;
        }
    }

    // 5. Initial ready runnable frontiers (ALL F active at t=0; ~15% perturbed for unmatched path)
    fx.init_frontiers.resize(F);
    for (uint32_t f = 0; f < F; ++f) {
        auto& fr = fx.init_frontiers[f];
        uint32_t node = (f * 2654435761u) % N;
        fr.traj_id = f + 1u;
        fr.head_act_id = fx.node_hist_act[size_t(node) * GF_HIST_SLOTS + (GF_HIST_SLOTS - 1u)] + 1u;
        fr.cur_node_id = node;
        fr.logical_time = GF_HIST_SLOTS + 1u;
        fr.law_class = f % GF_NUM_LAWS;
        fr.status = 1u; // ACTIVE
        fr.branch_budget = 2u;
        fr.steps_done = 0u;
        fr.energy = 0.85f;
        fr.uncertainty = 0.25f + 0.35f * rng.next_f32();
        fr.cadence_dt = (fr.law_class == LAW_FAST_PRED) ? 1.0f :
                        (fr.law_class == LAW_HIST_ASSOC) ? 1.5f :
                        (fr.law_class == LAW_EXPLORE_FORK) ? 1.25f : 2.0f;
        fr.salience = 0.5f + 0.5f * rng.next_f32();
        bool force_gap = ((f % 7u) == 0u); // ~14.3% unmatched/gap seeds
        for (uint32_t d = 0; d < GF_DIM; ++d) {
            float base = fx.node_z[size_t(node) * GF_DIM + d];
            fr.z_ctx[d] = force_gap ? (base + 0.75f * rng.next_signed()) : (base + 0.05f * rng.next_signed());
            fr.h_carry[d] = 0.3f * base + 0.1f * rng.next_signed();
        }
    }
    return fx;
}

// Standardized metrics across all designs & backends
struct BenchmarkMetrics {
    std::string design;
    std::string backend;
    std::string device_name;
    std::string mode;
    uint32_t num_nodes = 0;
    uint32_t num_frontiers = 0;
    uint32_t target_transitions = 0;
    uint32_t steps_per_quantum = 0;
    int      mapping_mode = 0;

    double   wall_ms = 0.0;
    uint64_t transitions_completed = 0;
    uint64_t activations_published = 0;
    uint64_t geom_predict_ops = 0;
    uint64_t soft_resolve_ops = 0;
    uint64_t hist_attn_ops = 0;
    uint64_t plasticity_ops = 0;
    uint64_t weak_forks_spawned = 0;
    uint64_t convergences = 0;
    uint64_t unmatched_gaps = 0;
    uint64_t structural_commits = 0;
    uint64_t cross_shard_msgs = 0;
    uint64_t deferred_or_rejected = 0;

    uint64_t physical_waves = 0;
    uint64_t kernel_launches = 0;
    uint64_t host_syncs = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    double   host_wait_ms = 0.0;

    // Approximate working-set bytes touched per transition (computed honestly from structure sizes)
    double   est_bytes_per_transition = 0.0;
    double   mean_energy_end = 0.0;
    double   mean_pred_norm = 0.0;
    bool     finite_ok = true;
    bool     causal_links_ok = true;
};

inline void print_metrics_json(const BenchmarkMetrics& m) {
    double sec = (m.wall_ms > 0.0) ? (m.wall_ms * 1e-3) : 1e-9;
    double trans_s = double(m.transitions_completed) / sec;
    double acts_s  = double(m.activations_published) / sec;
    double bw_gbs  = (double(m.transitions_completed) * m.est_bytes_per_transition) / (sec * 1e9);
    std::printf(
        "{\n"
        "  \"design\": \"%s\",\n"
        "  \"backend\": \"%s\",\n"
        "  \"device_name\": \"%s\",\n"
        "  \"mode\": \"%s\",\n"
        "  \"num_nodes\": %u,\n"
        "  \"num_frontiers\": %u,\n"
        "  \"target_transitions\": %u,\n"
        "  \"steps_per_quantum\": %u,\n"
        "  \"mapping_mode\": %d,\n"
        "  \"wall_ms\": %.3f,\n"
        "  \"transitions_completed\": %llu,\n"
        "  \"transitions_per_sec\": %.1f,\n"
        "  \"activations_published\": %llu,\n"
        "  \"activations_per_sec\": %.1f,\n"
        "  \"per_op\": {\n"
        "    \"geom_predict\": %llu,\n"
        "    \"soft_resolve\": %llu,\n"
        "    \"hist_attn\": %llu,\n"
        "    \"plasticity\": %llu,\n"
        "    \"weak_forks\": %llu,\n"
        "    \"convergences\": %llu,\n"
        "    \"unmatched_gaps\": %llu,\n"
        "    \"structural_commits\": %llu,\n"
        "    \"cross_shard_msgs\": %llu,\n"
        "    \"deferred_or_rejected\": %llu\n"
        "  },\n"
        "  \"execution\": {\n"
        "    \"physical_waves\": %llu,\n"
        "    \"kernel_launches\": %llu,\n"
        "    \"host_syncs\": %llu,\n"
        "    \"h2d_bytes\": %llu,\n"
        "    \"d2h_bytes\": %llu,\n"
        "    \"host_wait_ms\": %.3f,\n"
        "    \"est_bw_gb_s\": %.2f\n"
        "  },\n"
        "  \"health\": {\n"
        "    \"mean_energy_end\": %.4f,\n"
        "    \"mean_pred_norm\": %.4f,\n"
        "    \"finite_ok\": %s,\n"
        "    \"causal_links_ok\": %s\n"
        "  }\n"
        "}\n",
        m.design.c_str(), m.backend.c_str(), m.device_name.c_str(), m.mode.c_str(),
        m.num_nodes, m.num_frontiers, m.target_transitions, m.steps_per_quantum, m.mapping_mode,
        m.wall_ms,
        (unsigned long long)m.transitions_completed, trans_s,
        (unsigned long long)m.activations_published, acts_s,
        (unsigned long long)m.geom_predict_ops,
        (unsigned long long)m.soft_resolve_ops,
        (unsigned long long)m.hist_attn_ops,
        (unsigned long long)m.plasticity_ops,
        (unsigned long long)m.weak_forks_spawned,
        (unsigned long long)m.convergences,
        (unsigned long long)m.unmatched_gaps,
        (unsigned long long)m.structural_commits,
        (unsigned long long)m.cross_shard_msgs,
        (unsigned long long)m.deferred_or_rejected,
        (unsigned long long)m.physical_waves,
        (unsigned long long)m.kernel_launches,
        (unsigned long long)m.host_syncs,
        (unsigned long long)m.h2d_bytes,
        (unsigned long long)m.d2h_bytes,
        m.host_wait_ms, bw_gbs,
        m.mean_energy_end, m.mean_pred_norm,
        m.finite_ok ? "true" : "false",
        m.causal_links_ok ? "true" : "false"
    );
}

} // namespace so19::gpu_first
