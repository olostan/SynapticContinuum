// ============================================================================
// ContinuumGPU v3 — CPU Reference & Diagnostic Instrument (Design B+D Hybrid)
// ============================================================================
// Implements the exact conceptual Design B (Spatially Tiled Asynchronous
// Morphogenetic Field) + Design D (Compact Typed Microprogram Law Table)
// semantics defined in continuum_v3_contract.hpp:
//   - Canonical fast-path (prog_id < 4) + verified Design D interpreter (>= 4)
//   - Immutable append-only CausalActRecordV3 + watermark hot->cold archival
//   - Local tile sprouting, edge rewiring, dormancy/pruning
//   - Weak speculative forks, trajectory convergence, retrospective branching
//     (read-only parent evidence, never rewriting historical records)
//   - 6D modulation distinct from belief state
//   - Correlation-bound sensory perturbation & write-once consequence grounding
//   - 5 live ControlDeltaV3 interventions without reset
//   - Coherent-cut SC19V4 save / restore / 32-wave continuation verification
// ============================================================================

#include "continuum_v3_contract.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

namespace so19::v3 {

namespace {

inline float clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : (x > hi ? hi : x);
}

inline bool is_finite_f(float x) {
    return std::isfinite(x);
}

inline float det_noise(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = a * 747796405u + b * 2891336453u + c * 277803737u + 1u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return float(h & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f;
}

inline void normalize_vec16(float v[V3_DIM]) {
    float n2 = 0.0f;
    for (uint32_t d = 0; d < V3_DIM; ++d) n2 += v[d] * v[d];
    float inv = 1.0f / std::sqrt(n2 + 1e-6f);
    for (uint32_t d = 0; d < V3_DIM; ++d) v[d] *= inv;
}

inline float dist_sq_16(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t d = 0; d < V3_DIM; ++d) {
        float diff = a[d] - b[d];
        s += diff * diff;
    }
    return s;
}

struct CorrSlotEntry {
    uint32_t corr_id = 0u;
    uint32_t act_slot = 0u;
};

struct StepScratch {
    float    z_next[V3_DIM] = {};
    float    y_pred[V3_D_OUT] = {};
    float    y_h2[V3_D_OUT] = {};
    uint32_t cur_node = 0u;
    uint32_t best_node = 0u;
    uint32_t best_edge_idx = 0u;
    uint32_t worst_edge_idx = 0u;
    float    best_dist_sq = 1e9f;
    float    worst_edge_dist_sq = -1.0f;
    uint32_t best_probe_node = 0u;
    float    best_probe_dist_sq = 1e9f;
    float    pred_err = 0.0f;
    float    tempo_scale = 1.0f;
    float    lr_scale_eff = 1.0f;
    float    fork_bias_eff = 0.0f;
    float    novelty_eff = 0.25f;
    uint32_t new_act_id = 0u;
    uint32_t new_act_slot = 0u;
    bool     emitted = false;
};

class ContinuumV3CpuEngine {
public:
    V3HostState      st;
    CompactSummaryV3 summary{};
    uint32_t         current_law_version = 1u;
    uint32_t         archive_cursor = 0u;
    uint32_t         spare_frontier_cursor = 0u;
    uint32_t         next_traj_id = 1u;
    uint32_t         prune_tile_cursor = 0u;
    uint32_t         fatigue_node_cursor = 0u;
    SplitMixV3       rng;

    // Lightweight runtime indices (rebuilt deterministically on checkpoint restore)
    std::vector<uint32_t>      node_last_traj;
    std::vector<uint32_t>      node_last_time;
    std::vector<uint32_t>      tile_active_count;
    std::vector<uint32_t>      cold_tile_ring;   // [num_tiles * 4]
    std::vector<uint8_t>       frontier_rare_flag;
    std::vector<CorrSlotEntry> corr_table;       // open table modulo 4096

    double acc_energy = 0.0;
    double acc_pred_mse = 0.0;
    double acc_pred_norm = 0.0;
    uint64_t acc_samples = 0u;

    explicit ContinuumV3CpuEngine(const V3InitConfig& cfg)
        : st(build_v3_initial_state(cfg)), rng(cfg.seed ^ 0x9e3779b97f4a7c15ULL) {
        init_runtime_indices();
    }

    explicit ContinuumV3CpuEngine(V3HostState&& restored, uint32_t law_ver, uint64_t seed)
        : st(std::move(restored)), current_law_version(law_ver), rng(seed ^ 0x517cc1b727220a95ULL) {
        init_runtime_indices();
    }

    void init_runtime_indices() {
        const uint32_t N = st.cfg.num_nodes;
        const uint32_t T = st.num_tiles;
        const uint32_t Fcap = uint32_t(st.frontiers.size());

        node_last_traj.assign(N, 0u);
        node_last_time.assign(N, 0u);
        tile_active_count.assign(T, 0u);
        for (uint32_t i = 0; i < N; ++i) {
            if (st.node_active[i]) tile_active_count[i / V3_TILE_NODES]++;
        }
        cold_tile_ring.assign(size_t(T) * 4u, 0xFFFFFFFFu);
        frontier_rare_flag.assign(Fcap, 0u);
        corr_table.assign(4096u, CorrSlotEntry{});

        // Recover archive_cursor relative to current hot_act_cursor
        archive_cursor = (st.hot_act_cursor > st.cfg.hot_act_cap / 2u)
                       ? (st.hot_act_cursor - st.cfg.hot_act_cap / 2u)
                       : 0u;
        spare_frontier_cursor = Fcap / 2u;
        next_traj_id = Fcap + 1u;
        for (const auto& fr : st.frontiers) {
            if (fr.traj_id >= next_traj_id) next_traj_id = fr.traj_id + 1u;
        }
        summary.law_version = current_law_version;
        summary.finite_ok = 1u;
    }

    // ------------------------------------------------------------------------
    // Live Typed ControlDeltaV3 (5 interventions, zero reset)
    // ------------------------------------------------------------------------
    bool apply_control_delta(const ControlDeltaV3& d) {
        auto apply_regions = [&](auto fn) {
            if (d.target_region == 0xFFFFFFFFu) {
                for (uint32_t r = 0; r < V3_NUM_REGIONS; ++r) fn(r);
            } else if (d.target_region < V3_NUM_REGIONS) {
                fn(d.target_region);
            }
        };

        switch (d.op) {
            case CTRL_SET_MODULATION:
                apply_regions([&](uint32_t r) {
                    for (uint32_t m = 0; m < V3_D_MOD; ++m) {
                        st.regions[r].mod_vec[m] = clampf(d.values[m], 0.01f, 3.0f);
                    }
                    st.regions[r].law_version = current_law_version + 1u;
                });
                ++current_law_version;
                summary.law_version = current_law_version;
                return true;

            case CTRL_SET_FREEZE_MASK:
                apply_regions([&](uint32_t r) {
                    st.regions[r].freeze_mask = d.mask_or_flag;
                    st.regions[r].law_version = current_law_version + 1u;
                });
                ++current_law_version;
                summary.law_version = current_law_version;
                return true;

            case CTRL_SWAP_MICROPROG: {
                if (d.target_prog >= V3_MAX_PROGS) return false;
                MicroProgramV3 prog = d.custom_prog;
                prog.motif_id = d.target_prog;
                prog.law_version = current_law_version + 1u;
                prog.program_hash = hash_microprogram(prog);
                if (!verify_microprogram(prog)) return false;
                st.progs[d.target_prog] = prog;
                ++current_law_version;
                summary.law_version = current_law_version;
                return true;
            }

            case CTRL_SET_REGION_LAW: {
                if (d.target_prog >= V3_MAX_PROGS) return false;
                apply_regions([&](uint32_t r) {
                    if (!(st.regions[r].freeze_mask & V3_FREEZE_LAWS)) {
                        st.regions[r].default_prog_id = d.target_prog;
                        st.regions[r].law_version = current_law_version + 1u;
                    }
                });
                // Live-rebind active frontiers whose current node is in target region(s)
                for (auto& fr : st.frontiers) {
                    if (fr.status == 0u) continue;
                    uint32_t r = st.node_region[fr.cur_node_id];
                    if ((d.target_region == 0xFFFFFFFFu || d.target_region == r) &&
                        !(st.regions[r].freeze_mask & V3_FREEZE_LAWS)) {
                        fr.prog_id = d.target_prog;
                    }
                }
                ++current_law_version;
                summary.law_version = current_law_version;
                return true;
            }

            case CTRL_SET_PLASTICITY_LR:
                apply_regions([&](uint32_t r) {
                    st.regions[r].plasticity_lr = clampf(d.scalar_param, 0.0005f, 0.25f);
                    st.regions[r].law_version = current_law_version + 1u;
                });
                ++current_law_version;
                summary.law_version = current_law_version;
                return true;

            default:
                return false;
        }
    }

    // ------------------------------------------------------------------------
    // Bounded Sensory Perturbation & Write-Once Consequence Grounding
    // ------------------------------------------------------------------------
    void ingest_sensory_events(const std::vector<SensoryEventV3>& events) {
        const uint32_t count = std::min(uint32_t(events.size()), V3_MAX_SENSORY);
        for (uint32_t i = 0; i < count; ++i) {
            const auto& ev = events[i];
            if (ev.is_grounding == 0u) {
                // Sensory perturbation: bind corr_id to a frontier in target_tile
                uint32_t target_tile = ev.target_tile % st.num_tiles;
                uint32_t chosen = 0xFFFFFFFFu;
                const uint32_t Fcap = uint32_t(st.frontiers.size());
                uint32_t start = (ev.corr_id * 17u) % Fcap;
                for (uint32_t k = 0; k < Fcap; ++k) {
                    uint32_t idx = (start + k) % Fcap;
                    if (st.frontiers[idx].status == 1u &&
                        (st.frontiers[idx].cur_node_id / V3_TILE_NODES) == target_tile) {
                        chosen = idx;
                        break;
                    }
                }
                if (chosen == 0xFFFFFFFFu) {
                    // Fallback: perturb any active primary frontier
                    for (uint32_t k = 0; k < Fcap; ++k) {
                        uint32_t idx = (start + k) % Fcap;
                        if (st.frontiers[idx].status == 1u) {
                            chosen = idx;
                            break;
                        }
                    }
                }
                if (chosen != 0xFFFFFFFFu) {
                    auto& fr = st.frontiers[chosen];
                    for (uint32_t d = 0; d < V3_DIM; ++d) {
                        fr.z_ctx[d] = 0.55f * fr.z_ctx[d] + 0.45f * ev.z_obs[d];
                    }
                    normalize_vec16(fr.z_ctx);
                    fr.pending_corr_id = ev.corr_id;
                    fr.salience = clampf(fr.salience + (ev.is_rare_exception ? 0.35f : 0.15f), 0.1f, 1.5f);
                    fr.energy = clampf(fr.energy + 0.12f, 0.2f, 1.0f);
                    frontier_rare_flag[chosen] = ev.is_rare_exception ? 1u : 0u;
                    summary.sensory_perturbed++;
                }
            } else {
                // Consequence grounding: match corr_id, write-once y_outcome
                uint32_t slot = 0xFFFFFFFFu;
                const auto& entry = corr_table[ev.corr_id & 4095u];
                if (entry.corr_id == ev.corr_id && entry.act_slot < st.cfg.hot_act_cap) {
                    if (st.hot_acts[entry.act_slot].corr_id == ev.corr_id) {
                        slot = entry.act_slot;
                    }
                }
                if (slot != 0xFFFFFFFFu) {
                    auto& act = st.hot_acts[slot];
                    // Write-once: never overwrite already grounded/observed evidence
                    if (!(act.flags & V3_ACT_GROUNDED)) {
                        float g_err = 0.0f;
                        for (uint32_t d = 0; d < V3_D_OUT; ++d) {
                            act.y_outcome[d] = ev.y_obs[d];
                            float diff = ev.y_obs[d] - act.y_pred[d];
                            g_err += diff * diff;
                        }
                        act.flags |= (V3_ACT_OBSERVED | V3_ACT_GROUNDED);
                        act.credit_weight = clampf(act.credit_weight + 0.25f / (1.0f + g_err), 0.1f, 2.0f);
                        if (act.orig_node_id < st.cfg.num_nodes) {
                            st.node_elig[act.orig_node_id] = clampf(
                                st.node_elig[act.orig_node_id] + 0.10f / (1.0f + g_err), 0.05f, 1.0f);
                        }
                        summary.outcomes_grounded++;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Watermark Hot -> Cold Archival (prevents hot-pool saturation)
    // ------------------------------------------------------------------------
    void maybe_archive_hot_to_cold() {
        const uint32_t cap = st.cfg.hot_act_cap;
        const uint32_t watermark = (cap * 3u) / 4u;
        if (st.hot_act_cursor < archive_cursor) {
            archive_cursor = st.hot_act_cursor;
            return;
        }
        if ((st.hot_act_cursor - archive_cursor) < watermark) return;

        const uint32_t batch = std::max(1u, cap / 4u);
        for (uint32_t k = 0; k < batch && archive_cursor < st.hot_act_cursor; ++k) {
            uint32_t hot_slot = archive_cursor % cap;
            const auto& a = st.hot_acts[hot_slot];
            uint32_t cold_slot = st.cold_cursor % st.cfg.cold_cap;
            auto& cs = st.cold_summaries[cold_slot];
            cs.orig_node_id = a.orig_node_id;
            cs.act_id = a.act_id;
            cs.flags = a.flags;
            cs.credit_weight = a.credit_weight;
            for (uint32_t d = 0; d < V3_DIM; ++d) cs.z_geom[d] = a.z_act[d];
            for (uint32_t d = 0; d < V3_D_OUT; ++d) cs.y_outcome[d] = a.y_outcome[d];
            for (uint32_t d = 0; d < V3_D_MOD; ++d) cs.m_snap[d] = a.m_snap[d];
            cs._pad[0] = 0u;
            cs._pad[1] = 0u;

            uint32_t tile = (a.orig_node_id < st.cfg.num_nodes) ? (a.orig_node_id / V3_TILE_NODES) : 0u;
            cold_tile_ring[size_t(tile) * 4u + (st.cold_cursor & 3u)] = cold_slot;

            st.cold_cursor++;
            archive_cursor++;
            summary.cold_summaries_written++;
        }
    }

    // ------------------------------------------------------------------------
    // Micro-Operations (shared by Canonical Fast-Path & Design D Interpreter)
    // ------------------------------------------------------------------------
    void op_predict_ctx(const FrontierV3& fr, const RegionParamsV3& rp, float alpha, StepScratch& sc) {
        sc.cur_node = fr.cur_node_id;
        uint32_t e_pick = (fr.traj_id + fr.steps_done) % V3_K_EDGES;
        const float* nz = &st.node_z[size_t(sc.cur_node) * V3_DIM];
        const float* dz = &st.node_edge_dz[(size_t(sc.cur_node) * V3_K_EDGES + e_pick) * V3_DIM];
        float nov = 0.08f + 0.14f * rp.mod_vec[5] * clampf(fr.uncertainty, 0.1f, 1.2f);
        for (uint32_t d = 0; d < V3_DIM; ++d) {
            float drift = nov * det_noise(fr.traj_id, fr.logical_time, d);
            sc.z_next[d] = alpha * fr.z_ctx[d]
                         + (1.0f - alpha) * (0.55f * fr.h_carry[d] + 0.45f * (nz[d] + dz[d]))
                         + drift;
        }
        normalize_vec16(sc.z_next);
    }

    void op_mod_scale(FrontierV3& fr, const RegionParamsV3& rp, uint8_t mod_idx, float scale, StepScratch& sc) {
        float m_sel = rp.mod_vec[mod_idx % V3_D_MOD] * scale;
        sc.tempo_scale   = clampf(rp.mod_vec[2] * scale, 0.25f, 2.5f);
        sc.lr_scale_eff  = clampf(rp.mod_vec[3] * 10.0f * scale, 0.1f, 3.0f);
        sc.fork_bias_eff = rp.mod_vec[4];
        sc.novelty_eff   = rp.mod_vec[5];

        // Modulate prediction gain without conflating modulation vector into belief
        float gain_push = clampf(0.10f * (rp.mod_vec[0] - 0.85f) + 0.04f * (m_sel - 0.5f), -0.15f, 0.15f);
        for (uint32_t d = 0; d < V3_DIM; ++d) {
            sc.z_next[d] += gain_push * fr.h_carry[d];
        }
        normalize_vec16(sc.z_next);

        float fat = st.node_fatigue[sc.cur_node];
        if (fr.status == 1u) {
            // Self-sustaining homeostatic energy for primary frontiers (I_ext = 0 safe)
            float e = fr.energy * (1.0f - 0.08f * (0.25f + rp.mod_vec[1]))
                    + 0.030f * rp.mod_vec[0] * (1.0f - 0.35f * fat);
            fr.energy = clampf(e, 0.25f, 0.96f);
        } else {
            // Weak speculative & retro branches decay unless reinforced by convergence
            fr.energy = clampf(fr.energy * (0.93f - 0.02f * rp.mod_vec[1]), 0.0f, 1.0f);
        }
    }

    void op_soft_resolve(FrontierV3& fr, StepScratch& sc) {
        const uint32_t cur = sc.cur_node;
        const uint32_t tile = cur / V3_TILE_NODES;
        const uint32_t base = tile * V3_TILE_NODES;

        sc.best_node = cur;
        sc.best_dist_sq = 1e9f;
        sc.best_edge_idx = 0u;
        sc.worst_edge_idx = 0u;
        sc.worst_edge_dist_sq = -1.0f;

        // 1. Score all K=8 outgoing edges
        for (uint32_t e = 0; e < V3_K_EDGES; ++e) {
            uint32_t dst = st.node_edge_dst[size_t(cur) * V3_K_EDGES + e];
            if (dst >= st.cfg.num_nodes || !st.node_active[dst]) continue;
            float d2 = dist_sq_16(sc.z_next, &st.node_z[size_t(dst) * V3_DIM]);
            bool is_cross = (dst / V3_TILE_NODES) != tile;
            float cross_bonus = is_cross ? (0.35f * sc.novelty_eff) : 0.0f;
            float score = d2 + 0.45f * st.node_fatigue[dst] - 0.12f * st.node_edge_w[size_t(cur) * V3_K_EDGES + e] - cross_bonus;
            if (score < sc.best_dist_sq) {
                sc.best_dist_sq = score;
                sc.best_node = dst;
                sc.best_edge_idx = e;
            }
            if (d2 > sc.worst_edge_dist_sq) {
                sc.worst_edge_dist_sq = d2;
                sc.worst_edge_idx = e;
            }
        }

        // 2. Bounded intra-tile SRAM probes (8 probes in tile)
        sc.best_probe_node = cur;
        sc.best_probe_dist_sq = 1e9f;
        uint32_t probe_start = (cur + fr.logical_time * 13u + fr.traj_id * 7u) % V3_TILE_NODES;
        for (uint32_t p = 0; p < 8u; ++p) {
            uint32_t cand = base + ((probe_start + p * 29u) % V3_TILE_NODES);
            if (cand == cur || !st.node_active[cand]) continue;
            float d2 = dist_sq_16(sc.z_next, &st.node_z[size_t(cand) * V3_DIM]);
            if (d2 < sc.best_probe_dist_sq) {
                sc.best_probe_dist_sq = d2;
                sc.best_probe_node = cand;
            }
            float score = d2 + 0.40f * st.node_fatigue[cand];
            if (score < sc.best_dist_sq) {
                sc.best_dist_sq = score;
                sc.best_node = cand;
            }
        }

        // Raw geometric distance to chosen node (for unmatched gap / sprouting)
        float raw_d2 = dist_sq_16(sc.z_next, &st.node_z[size_t(sc.best_node) * V3_DIM]);
        sc.best_dist_sq = raw_d2;

        if ((sc.best_node / V3_TILE_NODES) != tile) {
            summary.cross_tile_msgs++;
        }
        fr.uncertainty = clampf(0.65f * fr.uncertainty + 0.35f * std::min(1.8f, raw_d2), 0.05f, 1.8f);
    }

    void op_hist_attn(FrontierV3& fr, StepScratch& sc) {
        const uint32_t target = sc.best_node;
        const uint32_t tile = target / V3_TILE_NODES;

        float w_sum = 0.0f;
        float y1_acc[V3_D_OUT] = {};
        float y2_acc[V3_D_OUT] = {};
        float out_acc[V3_D_OUT] = {};

        // Attend over 4 hot history slots on target node
        for (uint32_t h = 0; h < V3_HIST_SLOTS; ++h) {
            uint32_t slot = st.node_hist_act[size_t(target) * V3_HIST_SLOTS + h];
            if (slot >= st.cfg.hot_act_cap) continue;
            const auto& a = st.hot_acts[slot];
            if (a.act_id == 0u) continue;
            float d2 = dist_sq_16(sc.z_next, a.z_act);
            float w = std::exp(-1.25f * std::min(d2, 8.0f)) * std::max(0.1f, a.credit_weight);
            w_sum += w;
            for (uint32_t d = 0; d < V3_D_OUT; ++d) {
                y1_acc[d]  += w * a.y_pred[d];
                y2_acc[d]  += w * a.y_h2[d];
                out_acc[d] += w * a.y_outcome[d];
            }
        }

        // Attend over up to 2 recent cold summaries in this tile
        for (uint32_t c = 0; c < 2u; ++c) {
            uint32_t cslot = cold_tile_ring[size_t(tile) * 4u + c];
            if (cslot >= st.cfg.cold_cap) continue;
            const auto& cs = st.cold_summaries[cslot];
            if (cs.act_id == 0u) continue;
            float d2 = dist_sq_16(sc.z_next, cs.z_geom);
            float w = 0.5f * std::exp(-1.25f * std::min(d2, 8.0f)) * std::max(0.1f, cs.credit_weight);
            w_sum += w;
            for (uint32_t d = 0; d < V3_D_OUT; ++d) {
                y1_acc[d]  += w * cs.y_outcome[d];
                y2_acc[d]  += w * cs.y_outcome[d];
                out_acc[d] += w * cs.y_outcome[d];
            }
        }

        float inv_w = (w_sum > 1e-6f) ? (1.0f / w_sum) : 0.0f;
        float err = 0.0f;
        for (uint32_t d = 0; d < V3_D_OUT; ++d) {
            float direct1 = std::tanh(sc.z_next[d] * 0.7f + sc.z_next[d + 4u] * 0.3f);
            float direct2 = std::tanh(sc.z_next[d + 8u] * 0.55f + fr.h_carry[d + 12u] * 0.45f);
            sc.y_pred[d] = (inv_w > 0.0f) ? (0.45f * direct1 + 0.55f * y1_acc[d] * inv_w) : direct1;
            sc.y_h2[d]   = (inv_w > 0.0f) ? (0.50f * direct2 + 0.50f * y2_acc[d] * inv_w) : direct2;
            float ref_y  = (inv_w > 0.0f) ? (out_acc[d] * inv_w) : direct1;
            float diff   = sc.y_pred[d] - ref_y;
            err += diff * diff;
        }
        sc.pred_err = 0.5f * err + 0.35f * sc.best_dist_sq;
        fr.last_err = sc.pred_err;
    }

    void op_emit_act(uint32_t f_idx, FrontierV3& fr, const RegionParamsV3& rp, StepScratch& sc) {
        const uint32_t cap = st.cfg.hot_act_cap;
        const uint32_t slot = st.hot_act_cursor % cap;
        const uint32_t act_id = st.hot_act_cursor + 1u;
        const uint32_t target = sc.best_node;

        auto& a = st.hot_acts[slot];
        a.act_id        = act_id;
        a.parent_act_id = fr.head_act_id;
        a.orig_node_id  = target;
        a.traj_id       = fr.traj_id;
        a.logical_time  = fr.logical_time;

        uint32_t flags = 0u;
        if (sc.best_dist_sq > rp.unmatched_thresh_sq) flags |= V3_ACT_UNMATCHED;
        if (fr.status == 2u) flags |= V3_ACT_WEAK_FORK;
        if (fr.status == 3u) flags |= V3_ACT_RETRO_BRANCH;
        if (frontier_rare_flag[f_idx]) flags |= V3_ACT_PINNED_RARE;

        a.flags         = flags;
        a.corr_id       = fr.pending_corr_id;
        a.credit_weight = clampf(0.5f + 0.5f * st.node_elig[target], 0.1f, 2.0f);
        a.energy_snap   = fr.energy;
        a.pred_err_snap = sc.pred_err;
        for (uint32_t d = 0; d < V3_DIM; ++d) a.z_act[d] = sc.z_next[d];
        for (uint32_t d = 0; d < V3_D_OUT; ++d) {
            a.y_pred[d] = sc.y_pred[d];
            a.y_h2[d]   = sc.y_h2[d];
            a.y_outcome[d] = sc.y_pred[d]; // provisional until grounded (V3_ACT_GROUNDED unset)
        }
        for (uint32_t d = 0; d < V3_D_MOD; ++d) a.m_snap[d] = rp.mod_vec[d];
        a._pad[0] = 0u;
        a._pad[1] = 0u;

        if (fr.pending_corr_id != 0u) {
            corr_table[fr.pending_corr_id & 4095u] = CorrSlotEntry{fr.pending_corr_id, slot};
            fr.pending_corr_id = 0u;
            frontier_rare_flag[f_idx] = 0u;
        }

        uint32_t hslot = st.node_visits[target] % V3_HIST_SLOTS;
        st.node_hist_act[size_t(target) * V3_HIST_SLOTS + hslot] = slot;
        st.node_visits[target]++;

        st.hot_act_cursor++;
        summary.activations_published++;

        sc.new_act_id = act_id;
        sc.new_act_slot = slot;
        sc.emitted = true;

        // Convergence check for weak / retro branches
        if ((fr.status == 2u || fr.status == 3u) &&
            node_last_traj[target] != 0u &&
            node_last_traj[target] != fr.traj_id &&
            fr.logical_time <= node_last_time[target] + 12u) {
            a.flags |= V3_ACT_CONVERGED;
            st.node_elig[target] = clampf(st.node_elig[target] + 0.08f, 0.05f, 1.0f);
            fr.status = 0u; // retire converged weak/retro branch
            summary.convergences++;
        } else {
            node_last_traj[target] = fr.traj_id;
            node_last_time[target] = fr.logical_time;
        }

        // Advance frontier state
        fr.parent_act_id = fr.head_act_id;
        fr.head_act_id   = act_id;
        fr.cur_node_id   = target;
        fr.logical_time += 1u;
        fr.steps_done   += 1u;
        for (uint32_t d = 0; d < V3_DIM; ++d) {
            fr.h_carry[d] = 0.70f * fr.h_carry[d] + 0.30f * sc.z_next[d];
            fr.z_ctx[d]   = sc.z_next[d];
        }
        normalize_vec16(fr.h_carry);

        // Retire depleted or expired weak/retro branches to recycle spare frontier pool
        if (fr.status >= 2u && (fr.energy < 0.14f || fr.steps_done > 48u)) {
            fr.status = 0u;
        }
        // Replenish branch budget periodically on primary frontiers
        if (fr.status == 1u && (fr.steps_done & 31u) == 0u && fr.branch_budget < 3u) {
            fr.branch_budget++;
        }

        maybe_archive_hot_to_cold();
    }

    void op_plasticity(const RegionParamsV3& rp, float lr_mult, const StepScratch& sc) {
        const uint32_t cur = sc.cur_node;
        const uint32_t dst = sc.best_node;

        st.node_fatigue[dst] = clampf(st.node_fatigue[dst] + 0.035f, 0.0f, 0.95f);
        st.node_fatigue[cur] = clampf(st.node_fatigue[cur] * 0.96f, 0.0f, 0.95f);

        if (!(rp.freeze_mask & V3_FREEZE_GEOM)) {
            float eta = clampf(rp.plasticity_lr * sc.lr_scale_eff * lr_mult * 0.25f, 0.0f, 0.08f);
            float* dz_node = &st.node_z[size_t(dst) * V3_DIM];
            for (uint32_t d = 0; d < V3_DIM; ++d) {
                dz_node[d] += eta * (sc.z_next[d] - dz_node[d]);
            }
            normalize_vec16(dz_node);
            st.node_elig[dst] = clampf(
                0.94f * st.node_elig[dst] + 0.06f / (1.0f + sc.pred_err), 0.05f, 1.0f);
        }

        if (!(rp.freeze_mask & V3_FREEZE_EDGES)) {
            size_t e_off = size_t(cur) * V3_K_EDGES + sc.best_edge_idx;
            st.node_edge_w[e_off] = clampf(
                st.node_edge_w[e_off] + 0.02f * (1.0f / (1.0f + sc.pred_err) - 0.5f), 0.1f, 1.5f);

            // Rewire weakest edge to better intra-tile probe when advantageous
            if (sc.best_probe_node != cur &&
                sc.best_probe_node < st.cfg.num_nodes &&
                st.node_active[sc.best_probe_node] &&
                sc.best_probe_dist_sq + 0.10f < sc.worst_edge_dist_sq) {
                size_t w_off = size_t(cur) * V3_K_EDGES + sc.worst_edge_idx;
                st.node_edge_dst[w_off] = sc.best_probe_node;
                st.node_edge_w[w_off]   = 0.55f;
                size_t dz_off = w_off * V3_DIM;
                for (uint32_t d = 0; d < V3_DIM; ++d) {
                    st.node_edge_dz[dz_off + d] =
                        (st.node_z[size_t(sc.best_probe_node) * V3_DIM + d] -
                         st.node_z[size_t(cur) * V3_DIM + d]) * 0.85f;
                }
                summary.edges_rewired++;
            }
        }
    }

    void op_sprout_if(const RegionParamsV3& rp, float thresh, const StepScratch& sc) {
        float eff_thresh = std::min(rp.unmatched_thresh_sq, thresh);
        if (sc.best_dist_sq <= eff_thresh) return;

        summary.unmatched_gaps++;
        if (rp.freeze_mask & V3_FREEZE_SPROUT) return;

        const uint32_t cur = sc.cur_node;
        const uint32_t tile = cur / V3_TILE_NODES;
        const uint32_t base = tile * V3_TILE_NODES;
        if (tile_active_count[tile] >= V3_TILE_NODES) return;

        // Scan tile reserve slots first [192..255], then any dormant slot [0..191]
        uint32_t slot = 0xFFFFFFFFu;
        for (uint32_t l = 192u; l < V3_TILE_NODES; ++l) {
            if (!st.node_active[base + l]) { slot = base + l; break; }
        }
        if (slot == 0xFFFFFFFFu) {
            for (uint32_t l = 0u; l < 192u; ++l) {
                if (!st.node_active[base + l]) { slot = base + l; break; }
            }
        }
        if (slot == 0xFFFFFFFFu) return;

        st.node_active[slot] = 1u;
        tile_active_count[tile]++;
        st.node_region[slot] = st.node_region[cur];
        st.node_elig[slot]   = 0.55f;
        st.node_fatigue[slot]= 0.02f;
        st.node_visits[slot] = 1u;
        for (uint32_t d = 0; d < V3_DIM; ++d) {
            st.node_z[size_t(slot) * V3_DIM + d] = sc.z_next[d];
        }
        for (uint32_t h = 0; h < V3_HIST_SLOTS; ++h) {
            st.node_hist_act[size_t(slot) * V3_HIST_SLOTS + h] = sc.new_act_slot;
        }
        // Wire 8 outgoing edges (6 intra-tile + 2 cross-tile)
        for (uint32_t e = 0; e < V3_K_EDGES; ++e) {
            uint32_t dst;
            if (e == 0u) {
                dst = cur;
            } else if (e < 6u) {
                dst = base + ((slot + e * 31u) % 192u);
            } else {
                uint32_t ot = (st.num_tiles > 1u) ? ((tile + e) % st.num_tiles) : 0u;
                dst = ot * V3_TILE_NODES + ((slot + e * 17u) % 192u);
            }
            size_t e_off = size_t(slot) * V3_K_EDGES + e;
            st.node_edge_dst[e_off] = dst;
            st.node_edge_w[e_off]   = 0.55f;
            for (uint32_t d = 0; d < V3_DIM; ++d) {
                st.node_edge_dz[e_off * V3_DIM + d] =
                    (st.node_z[size_t(dst) * V3_DIM + d] - sc.z_next[d]) * 0.85f;
            }
        }
        // Connect cur_node's weakest edge to newly sprouted node
        if (!(rp.freeze_mask & V3_FREEZE_EDGES)) {
            size_t w_off = size_t(cur) * V3_K_EDGES + sc.worst_edge_idx;
            st.node_edge_dst[w_off] = slot;
            st.node_edge_w[w_off]   = 0.65f;
            for (uint32_t d = 0; d < V3_DIM; ++d) {
                st.node_edge_dz[w_off * V3_DIM + d] =
                    (sc.z_next[d] - st.node_z[size_t(cur) * V3_DIM + d]) * 0.85f;
            }
            summary.edges_rewired++;
        }
        summary.nodes_sprouted++;
    }

    uint32_t alloc_spare_frontier() {
        const uint32_t Fcap = uint32_t(st.frontiers.size());
        for (uint32_t k = 0; k < 32u; ++k) {
            uint32_t idx = (spare_frontier_cursor + k) % Fcap;
            if (st.frontiers[idx].status == 0u) {
                spare_frontier_cursor = (idx + 1u) % Fcap;
                return idx;
            }
        }
        return 0xFFFFFFFFu;
    }

    void op_fork_if(FrontierV3& fr, const RegionParamsV3& rp, float thresh, const StepScratch& sc) {
        if (rp.freeze_mask & V3_FREEZE_FORK) return;
        if (fr.status != 1u || fr.branch_budget == 0u) return;
        if ((fr.uncertainty + sc.fork_bias_eff * 0.6f) <= thresh) return;

        uint32_t slot = alloc_spare_frontier();
        if (slot == 0xFFFFFFFFu) return;

        auto& child = st.frontiers[slot];
        child.traj_id         = next_traj_id++;
        child.head_act_id     = sc.new_act_id;
        child.parent_act_id   = sc.new_act_id;
        child.cur_node_id     = fr.cur_node_id;
        child.logical_time    = fr.logical_time;
        child.prog_id         = fr.prog_id;
        child.status          = 2u; // WEAK_SPECULATIVE
        child.branch_budget   = fr.branch_budget - 1u;
        child.steps_done      = 0u;
        child.pending_corr_id = 0u;
        child.energy          = clampf(fr.energy * 0.78f, 0.25f, 0.90f);
        child.uncertainty     = fr.uncertainty;
        child.salience        = fr.salience * 0.9f;
        child.last_err        = fr.last_err;
        for (uint32_t d = 0; d < V3_DIM; ++d) {
            child.z_ctx[d]   = fr.z_ctx[d] + 0.22f * det_noise(child.traj_id, fr.logical_time, d);
            child.h_carry[d] = fr.h_carry[d];
        }
        normalize_vec16(child.z_ctx);
        frontier_rare_flag[slot] = 0u;

        fr.branch_budget--;
        summary.weak_forks_spawned++;
    }

    void op_retro_if(FrontierV3& fr, const RegionParamsV3& rp, float thresh, const StepScratch& sc) {
        if (rp.freeze_mask & V3_FREEZE_FORK) return;
        if (fr.status != 1u || fr.parent_act_id == 0u) return;
        if (sc.pred_err <= thresh) return;

        // Read-only lookup of historical parent evidence (NEVER rewrite evidence!)
        uint32_t pslot = (fr.parent_act_id - 1u) % st.cfg.hot_act_cap;
        const auto& parent = st.hot_acts[pslot];
        if (parent.act_id != fr.parent_act_id || parent.orig_node_id >= st.cfg.num_nodes) return;

        uint32_t slot = alloc_spare_frontier();
        if (slot == 0xFFFFFFFFu) return;

        auto& retro = st.frontiers[slot];
        retro.traj_id         = next_traj_id++;
        retro.head_act_id     = parent.act_id;
        retro.parent_act_id   = parent.act_id;
        retro.cur_node_id     = parent.orig_node_id;
        retro.logical_time    = fr.logical_time;
        retro.prog_id         = fr.prog_id;
        retro.status          = 3u; // RETRO_BRANCH
        retro.branch_budget   = 0u;
        retro.steps_done      = 0u;
        retro.pending_corr_id = 0u;
        retro.energy          = 0.72f;
        retro.uncertainty     = clampf(fr.uncertainty * 0.9f, 0.1f, 1.5f);
        retro.salience        = fr.salience;
        retro.last_err        = sc.pred_err;
        for (uint32_t d = 0; d < V3_DIM; ++d) {
            retro.z_ctx[d]   = parent.z_act[d] + 0.25f * (sc.z_next[d] - parent.z_act[d]);
            retro.h_carry[d] = fr.h_carry[d];
        }
        normalize_vec16(retro.z_ctx);
        frontier_rare_flag[slot] = 0u;

        summary.retro_branches++;
    }

    // ------------------------------------------------------------------------
    // Execute Single Frontier Transition (Canonical < 4 vs Interpreter >= 4)
    // ------------------------------------------------------------------------
    void step_frontier(uint32_t f_idx) {
        auto& fr = st.frontiers[f_idx];
        if (fr.status == 0u) return;

        const uint32_t r = st.node_region[fr.cur_node_id];
        const auto& rp = st.regions[r];
        const uint32_t pid = (fr.prog_id < V3_MAX_PROGS) ? fr.prog_id : rp.default_prog_id;
        const auto& prog = st.progs[pid];

        StepScratch sc{};
        if (pid < 4u) {
            // Canonical fused fast-path (motifs 0..3)
            float alpha = float(prog.code[0].imm16) * (1.0f / 256.0f);
            op_predict_ctx(fr, rp, alpha, sc);
            op_mod_scale(fr, rp, uint8_t(pid % V3_D_MOD), 1.0f, sc);
            op_soft_resolve(fr, sc);
            op_hist_attn(fr, sc);
            op_emit_act(f_idx, fr, rp, sc);
            op_plasticity(rp, prog.lr_mult, sc);
            op_sprout_if(rp, 1.15f, sc);
            op_fork_if(fr, rp, prog.fork_thresh, sc);
            op_retro_if(fr, rp, prog.retro_thresh, sc);
        } else {
            // Design D verified microprogram interpreter (prog_id >= 4)
            summary.custom_prog_execs++;
            const uint32_t n_ins = std::min(prog.instr_count, V3_MAX_PROG_LEN);
            for (uint32_t pc = 0; pc < n_ins; ++pc) {
                const auto& ins = prog.code[pc];
                float imm = float(ins.imm16) * (1.0f / 256.0f);
                switch (ins.opcode) {
                    case MOP_NOP:          break;
                    case MOP_PREDICT_CTX:  op_predict_ctx(fr, rp, clampf(imm, 0.05f, 0.95f), sc); break;
                    case MOP_MOD_SCALE:    op_mod_scale(fr, rp, ins.src_a, clampf(imm, 0.1f, 3.0f), sc); break;
                    case MOP_SOFT_RESOLVE: op_soft_resolve(fr, sc); break;
                    case MOP_HIST_ATTN:    op_hist_attn(fr, sc); break;
                    case MOP_EMIT_ACT:     op_emit_act(f_idx, fr, rp, sc); break;
                    case MOP_PLASTICITY:   op_plasticity(rp, clampf(imm, 0.1f, 4.0f), sc); break;
                    case MOP_SPROUT_IF:    op_sprout_if(rp, clampf(imm, 0.1f, 4.0f), sc); break;
                    case MOP_FORK_IF:      op_fork_if(fr, rp, clampf(imm, 0.05f, 2.0f), sc); break;
                    case MOP_RETRO_IF:     op_retro_if(fr, rp, clampf(imm, 0.05f, 2.0f), sc); break;
                    case MOP_HALT:         pc = n_ins; break;
                    default:               pc = n_ins; break;
                }
            }
        }

        summary.transitions_completed++;
        float pnorm = 0.0f;
        for (uint32_t d = 0; d < V3_D_OUT; ++d) pnorm += sc.y_pred[d] * sc.y_pred[d];
        pnorm = std::sqrt(pnorm);
        if (!is_finite_f(fr.energy) || !is_finite_f(sc.pred_err) || !is_finite_f(pnorm)) {
            summary.finite_ok = 0u;
        } else {
            acc_energy += fr.energy;
            acc_pred_mse += sc.pred_err;
            acc_pred_norm += pnorm;
            acc_samples++;
        }
    }

    // ------------------------------------------------------------------------
    // Periodic Dormancy / Pruning & Fatigue Decay
    // ------------------------------------------------------------------------
    void maintenance_pass() {
        // Check 2 tiles per wave for dormancy/pruning if tile is heavily sprouted
        for (uint32_t k = 0; k < 2u; ++k) {
            uint32_t tile = prune_tile_cursor % st.num_tiles;
            prune_tile_cursor++;
            if (tile_active_count[tile] <= 196u) continue;

            uint32_t base = tile * V3_TILE_NODES;
            uint32_t r = st.node_region[base];
            if (st.regions[r].freeze_mask & V3_FREEZE_PRUNE) continue;

            uint32_t victim = 0xFFFFFFFFu;
            float worst_score = -1e9f;
            for (uint32_t l = 128u; l < V3_TILE_NODES; ++l) {
                uint32_t idx = base + l;
                if (!st.node_active[idx]) continue;
                float s = st.node_fatigue[idx] - st.node_elig[idx];
                if (s > worst_score) {
                    worst_score = s;
                    victim = idx;
                }
            }
            if (victim != 0xFFFFFFFFu) {
                st.node_active[victim] = 0u;
                tile_active_count[tile]--;
                summary.nodes_pruned++;
            }
        }

        // Gentle fatigue decay on a rotating slice of 256 nodes
        const uint32_t N = st.cfg.num_nodes;
        for (uint32_t k = 0; k < 256u; ++k) {
            uint32_t idx = (fatigue_node_cursor + k) % N;
            st.node_fatigue[idx] *= 0.94f;
        }
        fatigue_node_cursor = (fatigue_node_cursor + 256u) % N;
    }

    // ------------------------------------------------------------------------
    // Execute One Wave (quantum_steps per active frontier)
    // ------------------------------------------------------------------------
    void run_wave(uint32_t quantum_steps) {
        const uint32_t Fcap = uint32_t(st.frontiers.size());
        for (uint32_t step = 0; step < quantum_steps; ++step) {
            for (uint32_t f = 0; f < Fcap; ++f) {
                if (st.frontiers[f].status != 0u) {
                    step_frontier(f);
                }
            }
        }
        maintenance_pass();
    }

    // ------------------------------------------------------------------------
    // Finalize CompactSummaryV3 Telemetry
    // ------------------------------------------------------------------------
    void refresh_summary() {
        uint32_t act_nodes = 0u;
        for (uint32_t t = 0; t < st.num_tiles; ++t) act_nodes += tile_active_count[t];
        uint32_t act_frontiers = 0u;
        for (const auto& fr : st.frontiers) if (fr.status != 0u) act_frontiers++;

        summary.active_nodes_est     = act_nodes;
        summary.active_frontiers_est = act_frontiers;
        summary.law_version          = current_law_version;
        summary.mean_energy          = (acc_samples > 0u) ? float(acc_energy / double(acc_samples)) : 0.0f;
        summary.mean_pred_mse        = (acc_samples > 0u) ? float(acc_pred_mse / double(acc_samples)) : 0.0f;
        summary.mean_pred_norm       = (acc_samples > 0u) ? float(acc_pred_norm / double(acc_samples)) : 0.0f;
        uint32_t unarchived          = (st.hot_act_cursor >= archive_cursor) ? (st.hot_act_cursor - archive_cursor) : 0u;
        summary.hot_act_occupancy    = float(unarchived) / float(st.cfg.hot_act_cap);

        // Spot-check finiteness across node geometry and active frontiers
        for (uint32_t i = 0; i < st.cfg.num_nodes; i += std::max(1u, st.cfg.num_nodes / 512u)) {
            if (!st.node_active[i]) continue;
            for (uint32_t d = 0; d < V3_DIM; ++d) {
                if (!is_finite_f(st.node_z[size_t(i) * V3_DIM + d])) summary.finite_ok = 0u;
            }
        }
    }
};

// Build a custom verified Design D microprogram (prog_id = 4) for live swap test
MicroProgramV3 make_custom_design_d_program(uint32_t prog_id, uint32_t law_ver) {
    MicroProgramV3 p{};
    p.motif_id     = prog_id;
    p.law_version  = law_ver;
    p.cadence_dt   = 1.15f;
    p.fork_thresh  = 0.34f;
    p.retro_thresh = 0.42f;
    p.lr_mult      = 1.25f;
    p.code[0] = {MOP_PREDICT_CTX,  0, 0, 1, 152, 0}; // alpha = 0.594
    p.code[1] = {MOP_MOD_SCALE,    0, 5, 0, 282, 0}; // novelty_bias * 1.10
    p.code[2] = {MOP_SOFT_RESOLVE, 1, 0, 0, 256, 0};
    p.code[3] = {MOP_HIST_ATTN,    2, 1, 0, 256, 0};
    p.code[4] = {MOP_EMIT_ACT,     0, 2, 0, 0,   0};
    p.code[5] = {MOP_PLASTICITY,   0, 1, 2, 320, 0}; // lr_mult = 1.25
    p.code[6] = {MOP_SPROUT_IF,    0, 1, 0, 250, 0}; // thresh = 0.976 (eager sprouting)
    p.code[7] = {MOP_FORK_IF,      0, 0, 0, 87,  0}; // fork_thresh = 0.34
    p.code[8] = {MOP_RETRO_IF,     0, 0, 0, 108, 0}; // retro_thresh = 0.42
    p.code[9] = {MOP_HALT,         0, 0, 0, 0,   0};
    p.instr_count  = 10u;
    p.program_hash = hash_microprogram(p);
    return p;
}

V3InitConfig parse_args(int argc, char** argv) {
    V3InitConfig cfg{};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&]() -> const char* {
            if (i + 1 < argc) return argv[++i];
            return "";
        };
        if (a == "--nodes")          cfg.num_nodes     = uint32_t(std::strtoul(need_val(), nullptr, 10));
        else if (a == "--frontiers") cfg.num_frontiers = uint32_t(std::strtoul(need_val(), nullptr, 10));
        else if (a == "--wall-sec")  cfg.wall_sec      = uint32_t(std::strtoul(need_val(), nullptr, 10));
        else if (a == "--quantum")   cfg.quantum_steps = uint32_t(std::strtoul(need_val(), nullptr, 10));
        else if (a == "--seed")      cfg.seed          = uint32_t(std::strtoul(need_val(), nullptr, 10));
        else if (a == "--tag")       cfg.tag           = need_val();
        else if (a == "--ckpt")      cfg.ckpt_path     = need_val();
        else if (a == "--device")    cfg.device_id     = std::atoi(need_val());
        else if (a == "--hot-cap")   cfg.hot_act_cap   = uint32_t(std::strtoul(need_val(), nullptr, 10));
        else if (a == "--cold-cap")  cfg.cold_cap      = uint32_t(std::strtoul(need_val(), nullptr, 10));
    }
    if (cfg.num_nodes < V3_TILE_NODES) cfg.num_nodes = V3_TILE_NODES;
    if (cfg.num_frontiers < 1u)        cfg.num_frontiers = 1u;
    if (cfg.quantum_steps < 1u)        cfg.quantum_steps = 1u;
    return cfg;
}

} // namespace

} // namespace so19::v3

int main(int argc, char** argv) {
    using namespace so19::v3;
    using Clock = std::chrono::steady_clock;

    V3InitConfig cfg = parse_args(argc, argv);
    ContinuumV3CpuEngine eng(cfg);

    const double total_budget_sec = std::max(0.5, double(cfg.wall_sec));
    const double t_sil1_end   = total_budget_sec * 0.20;
    const double t_sens_end   = total_budget_sec * 0.45;
    const double t_ctrl_end   = total_budget_sec * 0.75;

    uint64_t waves_completed = 0u;
    uint64_t silence1_new_acts = 0u;
    uint64_t silence1_transitions = 0u;
    uint64_t silence2_start_acts = 0u;
    uint64_t silence2_start_trans = 0u;
    uint64_t silence2_new_acts = 0u;
    uint64_t silence2_transitions = 0u;
    bool     sil1_closed = false;
    bool     sil2_started = false;

    uint32_t interventions_applied = 0u;
    bool     ctrl_done[5] = {false, false, false, false, false};

    uint32_t next_corr_id = 1001u;
    std::vector<uint32_t> pending_ground_corr;
    SplitMixV3 sens_rng(cfg.seed ^ 0xA5A5A5A5ULL);

    auto t0 = Clock::now();
    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(Clock::now() - t0).count();
    };

    while (true) {
        double el = elapsed_sec();
        if (el >= total_budget_sec && waves_completed >= 8u && interventions_applied >= 5u) {
            break;
        }

        // Phase 1: Endogenous Silence 1 (I_ext = 0)
        if (!sil1_closed && el >= t_sil1_end) {
            silence1_new_acts    = eng.summary.activations_published;
            silence1_transitions = eng.summary.transitions_completed;
            sil1_closed = true;
        }

        // Phase 2: Correlation-bound sensory perturbation & delayed consequence grounding
        if (sil1_closed && el < t_sens_end) {
            std::vector<SensoryEventV3> batch;
            // Ground previous correlation IDs
            for (uint32_t cid : pending_ground_corr) {
                SensoryEventV3 g{};
                g.corr_id = cid;
                g.target_tile = cid % eng.st.num_tiles;
                g.is_rare_exception = 0u;
                g.is_grounding = 1u;
                for (uint32_t d = 0; d < V3_D_OUT; ++d) {
                    g.y_obs[d] = std::tanh(sens_rng.next_signed() * 0.9f);
                }
                batch.push_back(g);
            }
            pending_ground_corr.clear();

            // Inject 4 new bounded sensory perturbations (1 rare exception)
            for (uint32_t k = 0; k < 4u; ++k) {
                SensoryEventV3 ev{};
                ev.corr_id = next_corr_id++;
                ev.target_tile = sens_rng.next_u32() % eng.st.num_tiles;
                ev.is_rare_exception = (k == 0u) ? 1u : 0u;
                ev.is_grounding = 0u;
                float n2 = 0.0f;
                for (uint32_t d = 0; d < V3_DIM; ++d) {
                    ev.z_obs[d] = sens_rng.next_signed();
                    n2 += ev.z_obs[d] * ev.z_obs[d];
                }
                float inv = 1.0f / std::sqrt(n2 + 1e-6f);
                for (uint32_t d = 0; d < V3_DIM; ++d) ev.z_obs[d] *= inv;
                batch.push_back(ev);
                pending_ground_corr.push_back(ev.corr_id);
            }
            eng.ingest_sensory_events(batch);
        }

        // Phase 3: 5 Live ControlDeltaV3 Interventions without reset
        if (el >= t_sens_end) {
            double ctrl_span = std::max(0.05, t_ctrl_end - t_sens_end);
            double frac = (el - t_sens_end) / ctrl_span;

            if (!ctrl_done[0] && frac >= 0.00) {
                ControlDeltaV3 d{};
                d.op = CTRL_SET_MODULATION;
                d.target_region = 0u;
                d.values[0] = 1.12f; // gain
                d.values[1] = 0.12f; // inhibit
                d.values[2] = 0.95f; // tempo
                d.values[3] = 0.04f; // lr_scale
                d.values[4] = 0.28f; // fork_bias
                d.values[5] = 0.42f; // novelty_bias
                if (eng.apply_control_delta(d)) { ctrl_done[0] = true; interventions_applied++; }
            }
            if (!ctrl_done[1] && frac >= 0.20) {
                ControlDeltaV3 d{};
                d.op = CTRL_SET_FREEZE_MASK;
                d.target_region = 2u;
                d.mask_or_flag = V3_FREEZE_GEOM; // freeze geometry on region 2 only
                if (eng.apply_control_delta(d)) { ctrl_done[1] = true; interventions_applied++; }
            }
            if (!ctrl_done[2] && frac >= 0.40) {
                ControlDeltaV3 d{};
                d.op = CTRL_SWAP_MICROPROG;
                d.target_region = 0xFFFFFFFFu;
                d.target_prog = 4u; // custom Design D microprogram slot >= 4
                d.custom_prog = make_custom_design_d_program(4u, eng.current_law_version + 1u);
                if (eng.apply_control_delta(d)) { ctrl_done[2] = true; interventions_applied++; }
            }
            if (!ctrl_done[3] && frac >= 0.60) {
                ControlDeltaV3 d{};
                d.op = CTRL_SET_REGION_LAW;
                d.target_region = 0xFFFFFFFFu; // assign all unfrozen regions to custom prog 4
                d.target_prog = 4u;
                if (eng.apply_control_delta(d)) { ctrl_done[3] = true; interventions_applied++; }
            }
            if (!ctrl_done[4] && frac >= 0.80) {
                ControlDeltaV3 d{};
                d.op = CTRL_SET_PLASTICITY_LR;
                d.target_region = 0xFFFFFFFFu;
                d.scalar_param = 0.022f;
                if (eng.apply_control_delta(d)) { ctrl_done[4] = true; interventions_applied++; }
            }
        }

        // Phase 4: Endogenous Silence 2 (I_ext = 0 after sensory & live law interventions)
        if (!sil2_started && el >= t_ctrl_end) {
            // Flush any final pending grounding before silence 2 begins
            if (!pending_ground_corr.empty()) {
                std::vector<SensoryEventV3> flush;
                for (uint32_t cid : pending_ground_corr) {
                    SensoryEventV3 g{};
                    g.corr_id = cid;
                    g.target_tile = cid % eng.st.num_tiles;
                    g.is_grounding = 1u;
                    for (uint32_t d = 0; d < V3_D_OUT; ++d) g.y_obs[d] = std::tanh(sens_rng.next_signed() * 0.9f);
                    flush.push_back(g);
                }
                pending_ground_corr.clear();
                eng.ingest_sensory_events(flush);
            }
            silence2_start_acts  = eng.summary.activations_published;
            silence2_start_trans = eng.summary.transitions_completed;
            sil2_started = true;
        }

        eng.run_wave(cfg.quantum_steps);
        waves_completed++;
    }

    double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (!sil1_closed) {
        silence1_new_acts    = eng.summary.activations_published;
        silence1_transitions = eng.summary.transitions_completed;
    }
    if (sil2_started) {
        silence2_new_acts    = eng.summary.activations_published - silence2_start_acts;
        silence2_transitions = eng.summary.transitions_completed - silence2_start_trans;
    }

    eng.refresh_summary();
    double geom_eff_rank = compute_geom_eff_rank(eng.st.node_z, eng.st.node_active);
    double visit_gini    = compute_visit_gini(eng.st.node_visits, eng.st.node_active);

    // ------------------------------------------------------------------------
    // Phase 5: Coherent-Cut SC19V4 Save / Restore / 32-Wave Continuation
    // ------------------------------------------------------------------------
    bool save_ok = save_sc19v4(cfg.ckpt_path, eng.st, eng.summary.transitions_completed, eng.current_law_version);
    V3HostState restored_state{};
    Sc19V4Header restored_hdr{};
    bool load_ok = save_ok && load_sc19v4(cfg.ckpt_path, restored_state, restored_hdr);

    bool roundtrip_ok = false;
    uint64_t post_restore_transitions = 0u;
    bool post_restore_finite_ok = false;
    constexpr uint32_t kContinueWaves = 32u;

    if (load_ok) {
        bool meta_match = (restored_hdr.num_nodes == eng.st.cfg.num_nodes) &&
                          (restored_hdr.num_tiles == eng.st.num_tiles) &&
                          (restored_hdr.law_version == eng.current_law_version) &&
                          (restored_hdr.total_transitions == eng.summary.transitions_completed);
        if (meta_match) {
            restored_state.cfg = eng.st.cfg;
            restored_state.node_visits.assign(restored_state.cfg.num_nodes, 0u);
            ContinuumV3CpuEngine cont_eng(std::move(restored_state), restored_hdr.law_version, cfg.seed + 777u);
            for (uint32_t w = 0; w < kContinueWaves; ++w) {
                cont_eng.run_wave(cfg.quantum_steps);
            }
            cont_eng.refresh_summary();
            post_restore_transitions = cont_eng.summary.transitions_completed;
            post_restore_finite_ok   = (cont_eng.summary.finite_ok != 0u);
            roundtrip_ok = (post_restore_transitions > 0u) && post_restore_finite_ok;
        }
    }

    double tps = (wall_ms > 0.0) ? (double(eng.summary.transitions_completed) / (wall_ms * 1e-3)) : 0.0;

    std::printf(
        "{\n"
        "  \"design\": \"B+D_hybrid_v3\",\n"
        "  \"backend\": \"cpu\",\n"
        "  \"device_name\": \"CPU_REF\",\n"
        "  \"tag\": \"%s\",\n"
        "  \"num_nodes\": %u,\n"
        "  \"num_tiles\": %u,\n"
        "  \"num_frontiers\": %u,\n"
        "  \"hot_act_cap\": %u,\n"
        "  \"cold_cap\": %u,\n"
        "  \"quantum_steps\": %u,\n"
        "  \"seed\": %u,\n"
        "  \"wall_sec_target\": %u,\n"
        "  \"wall_ms\": %.3f,\n"
        "  \"waves_completed\": %llu,\n"
        "  \"transitions_completed\": %llu,\n"
        "  \"transitions_per_sec\": %.2f,\n"
        "  \"activations_published\": %llu,\n"
        "  \"cold_summaries_written\": %llu,\n"
        "  \"nodes_sprouted\": %llu,\n"
        "  \"nodes_pruned\": %llu,\n"
        "  \"edges_rewired\": %llu,\n"
        "  \"weak_forks_spawned\": %llu,\n"
        "  \"convergences\": %llu,\n"
        "  \"retro_branches\": %llu,\n"
        "  \"unmatched_gaps\": %llu,\n"
        "  \"cross_tile_msgs\": %llu,\n"
        "  \"deferred_or_rejected\": %llu,\n"
        "  \"sensory_perturbed\": %llu,\n"
        "  \"outcomes_grounded\": %llu,\n"
        "  \"custom_prog_execs\": %llu,\n"
        "  \"active_nodes_est\": %u,\n"
        "  \"active_frontiers_est\": %u,\n"
        "  \"law_version\": %u,\n"
        "  \"interventions_applied\": %u,\n"
        "  \"silence1_new_acts\": %llu,\n"
        "  \"silence1_transitions\": %llu,\n"
        "  \"silence2_new_acts\": %llu,\n"
        "  \"silence2_transitions\": %llu,\n"
        "  \"mean_energy\": %.6f,\n"
        "  \"mean_pred_mse\": %.6f,\n"
        "  \"mean_pred_norm\": %.6f,\n"
        "  \"hot_act_occupancy\": %.6f,\n"
        "  \"geom_eff_rank\": %.6f,\n"
        "  \"visit_gini\": %.6f,\n"
        "  \"finite_ok\": %s,\n"
        "  \"sc19v4_roundtrip\": \"%s\",\n"
        "  \"sc19v4_post_restore_waves\": %u,\n"
        "  \"sc19v4_post_restore_transitions\": %llu,\n"
        "  \"sc19v4_post_restore_finite_ok\": %s,\n"
        "  \"ckpt_path\": \"%s\"\n"
        "}\n",
        cfg.tag.c_str(),
        eng.st.cfg.num_nodes,
        eng.st.num_tiles,
        cfg.num_frontiers,
        cfg.hot_act_cap,
        cfg.cold_cap,
        cfg.quantum_steps,
        cfg.seed,
        cfg.wall_sec,
        wall_ms,
        static_cast<unsigned long long>(waves_completed),
        static_cast<unsigned long long>(eng.summary.transitions_completed),
        tps,
        static_cast<unsigned long long>(eng.summary.activations_published),
        static_cast<unsigned long long>(eng.summary.cold_summaries_written),
        static_cast<unsigned long long>(eng.summary.nodes_sprouted),
        static_cast<unsigned long long>(eng.summary.nodes_pruned),
        static_cast<unsigned long long>(eng.summary.edges_rewired),
        static_cast<unsigned long long>(eng.summary.weak_forks_spawned),
        static_cast<unsigned long long>(eng.summary.convergences),
        static_cast<unsigned long long>(eng.summary.retro_branches),
        static_cast<unsigned long long>(eng.summary.unmatched_gaps),
        static_cast<unsigned long long>(eng.summary.cross_tile_msgs),
        static_cast<unsigned long long>(eng.summary.deferred_or_rejected),
        static_cast<unsigned long long>(eng.summary.sensory_perturbed),
        static_cast<unsigned long long>(eng.summary.outcomes_grounded),
        static_cast<unsigned long long>(eng.summary.custom_prog_execs),
        eng.summary.active_nodes_est,
        eng.summary.active_frontiers_est,
        eng.summary.law_version,
        interventions_applied,
        static_cast<unsigned long long>(silence1_new_acts),
        static_cast<unsigned long long>(silence1_transitions),
        static_cast<unsigned long long>(silence2_new_acts),
        static_cast<unsigned long long>(silence2_transitions),
        eng.summary.mean_energy,
        eng.summary.mean_pred_mse,
        eng.summary.mean_pred_norm,
        eng.summary.hot_act_occupancy,
        geom_eff_rank,
        visit_gini,
        (eng.summary.finite_ok != 0u) ? "true" : "false",
        roundtrip_ok ? "PASS" : "FAIL",
        kContinueWaves,
        static_cast<unsigned long long>(post_restore_transitions),
        post_restore_finite_ok ? "true" : "false",
        cfg.ckpt_path.c_str()
    );

    return (eng.summary.finite_ok != 0u && roundtrip_ok) ? 0 : 1;
}
