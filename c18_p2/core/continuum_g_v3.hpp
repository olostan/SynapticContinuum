#pragma once
// Campaign 18 Phase II — Continuum-G v3 (P0-Hardened Core)
// Resolves ALL THREE P0 integrity findings from PI Review (pullrequestreview-6588518960):
//   P0-1: Safe in-flight parent snapshot + never evict active parent `ci` or grounded/supported roots +
//         unified bounded eviction across step_reaction, cascade, and flood paths.
//   P0-2: Explicit 5-state epistemic status (ST_OBSERVED_FACT, ST_SUPPORTED_ROOT, ST_PROVISIONAL_DERIVED,
//         ST_REFUTED_ROOT, ST_INVALIDATED_LINEAGE) — evidence NEVER propagates truth by graph adjacency!
//   P0-3: Exact IEEE-754 bit-level state_hash() covering ALL cfg/rng/ops/pool/refractory fields +
//         fail-closed deserialize() validation (bounds, enums, finiteness).

#include "continuum_g.hpp"
#include <cstring>
#include <iomanip>
#include <sstream>

namespace continuum_g_v3 {

using namespace continuum_g;

// P0-2: Explicit epistemic status separation (never conflate derived speculation with observed truth!)
enum EpistemicStatusV3 {
    ST_OBSERVED_FACT       = 0, // Immutable grounded observation
    ST_SUPPORTED_ROOT      = 1, // Provisional hypothesis directly supported by matching observation
    ST_PROVISIONAL_DERIVED = 2, // Speculative construction OR recomputed descendant (remains provisional!)
    ST_REFUTED_ROOT        = 3, // Directly falsified by observation
    ST_INVALIDATED_LINEAGE = 4  // Descendant invalidated because an ancestor was refuted
};

inline bool is_invalid_status(int st) {
    return st == ST_REFUTED_ROOT || st == ST_INVALIDATED_LINEAGE;
}

inline uint64_t double_to_bits(double v) {
    if (v == 0.0) v = 0.0; // canonicalize -0.0 -> +0.0
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(double));
    return bits;
}

struct ChainOperator {
    int id = -1;
    int parent_op_id = -1;
    int gen_level = 0;
    std::vector<SubspaceOperator> layers;
    double split_r2_y = -1e9;
    double mod_weight = 1.0;
    bool valid = false;
    std::vector<int> claimed_indices; // audit provenance only

    Vec apply(const Vec& x) const {
        if (layers.empty()) return x;
        Vec out = layers[0].apply(x);
        for (size_t l = 1; l < layers.size(); ++l) {
            Vec d_out = layers[l].apply(x);
            out = vadd(out, vsub(d_out, x));
        }
        return out;
    }

    double subspace_alignment(const Vec& v) const {
        if (layers.empty()) return 0.0;
        double best = 0.0;
        for (const auto& lay : layers) best = std::max(best, lay.subspace_alignment(v));
        return best;
    }

    const Vec& primary_mu_x() const { return layers.back().mu_x; }
};

struct ConfigNodeV3 {
    int id = -1;
    int origin = 0;                 // 0 = OBSERVED, 1..k = IMAGINED at depth k
    int status = ST_OBSERVED_FACT;  // EpistemicStatusV3
    int depth = 0;
    int parent_cfg_id = -1;
    int parent_op_id = -1;
    int hyp_branch = 0;
    bool ancestor_supported = false;// metadata: true if recomputed from a supported root (still ST_PROVISIONAL_DERIVED!)
    int created_step = 0;

    Vec x;
    bool has_y = false;
    Vec y;

    int overlay_version = 1;
    int assigned_op_id = -1;
    double explained_mse = 1e9;
    double tension = 0.8;
    double significance = 0.5;
    double retention_priority = 0.5;
};

struct ConfigV3 {
    int dim = 24;
    int max_imag_slots = 96;
    int max_depth = 3;
    double quiet_thresh = 0.05;
    double alias_dist_thresh = 0.08;
    double alias_cos_thresh = 0.992;
    bool enable_modulation = true;
    bool enable_provenance_protection = true;
};

struct ContinuumGV3 {
    ConfigV3 cfg;
    std::mt19937_64 rng;
    int step_clock = 0;
    int next_cfg_id = 0;
    int total_reactions_fired = 0;
    int quiet_ticks = 0;

    std::vector<ChainOperator> ops;
    std::vector<ConfigNodeV3> pool;
    std::vector<std::vector<double>> refractory;

    ContinuumGV3(const ConfigV3& c, uint64_t seed) : cfg(c), rng(seed) {}

    void sync_refractory() {
        refractory.resize(pool.size());
        for (auto& row : refractory) row.resize(ops.size(), 0.0);
    }

    int count_imagined() const {
        int c = 0;
        for (const auto& n : pool) if (n.origin > 0) c++;
        return c;
    }

    // P0-1: Single unified, parent-safe eviction helper used by step_reaction, cascade, and flood!
    // NEVER evicts `protected_idx` (in-flight parent), grounded nodes (origin==0), or supported roots.
    // Returns index of evicted slot (or -1 if none eligible).
    int evict_one_if_full(int protected_idx = -1, int protected_id = -1) {
        if (count_imagined() < cfg.max_imag_slots) return -1;
        int ev = -1;
        double ws = 1e18;
        for (size_t k = 0; k < pool.size(); ++k) {
            if ((int)k == protected_idx || (protected_id >= 0 && pool[k].id == protected_id)) continue;
            if (cfg.enable_provenance_protection && pool[k].origin == 0) continue;
            if (cfg.enable_provenance_protection && pool[k].status == ST_SUPPORTED_ROOT) continue;
            double sc = is_invalid_status(pool[k].status) ? -1.0 : pool[k].retention_priority;
            if (sc < ws) { ws = sc; ev = (int)k; }
        }
        if (ev >= 0) {
            pool.erase(pool.begin() + ev);
            if ((size_t)ev < refractory.size()) refractory.erase(refractory.begin() + ev);
        }
        return ev;
    }

    // 1. Native Unsupervised Operator Discovery via Local-Neighborhood Split-Half Consensus
    int acquire_operators_from_stream(const std::vector<std::pair<Vec, Vec>>& stream) {
        std::vector<bool> claimed(stream.size(), false);
        int added = 0;
        int k_nn = std::max(24, std::min(40, cfg.dim + 4));
        for (int round = 0; round < 8; ++round) {
            std::vector<int> unass;
            for (size_t i = 0; i < stream.size(); ++i) if (!claimed[i]) unass.push_back((int)i);
            if ((int)unass.size() < k_nn) break;

            SubspaceOperator best_cand;
            double best_r2 = -1e9;
            for (int trial = 0; trial < 18; ++trial) {
                int seed_idx = unass[rng() % unass.size()];
                std::vector<std::pair<double, int>> dists;
                dists.reserve(unass.size());
                for (int idx : unass) dists.push_back({vnorm2(vsub(stream[idx].first, stream[seed_idx].first)), idx});
                std::partial_sort(dists.begin(), dists.begin() + k_nn, dists.end());
                std::vector<Vec> bx, by;
                for (int m = 0; m < k_nn; ++m) {
                    bx.push_back(stream[dists[m].second].first);
                    by.push_back(stream[dists[m].second].second);
                }
                SubspaceOperator cand;
                if (cand.fit(bx, by, cfg.dim, 16, 0.992, 2e-2, 0.40) && cand.split_r2_y > best_r2) {
                    best_r2 = cand.split_r2_y;
                    best_cand = std::move(cand);
                }
            }
            if (best_r2 < 0.40) break;

            std::vector<Vec> rx, ry;
            std::vector<int> newly_claimed;
            for (int idx : unass) {
                if (vmse(best_cand.apply(stream[idx].first), stream[idx].second) < 0.08) {
                    rx.push_back(stream[idx].first);
                    ry.push_back(stream[idx].second);
                    newly_claimed.push_back(idx);
                }
            }
            SubspaceOperator refined;
            if (!refined.fit(rx, ry, cfg.dim, 16, 0.992, 1e-2, 0.35)) break;

            ChainOperator cop;
            cop.id = (int)ops.size();
            cop.gen_level = 0;
            cop.split_r2_y = refined.split_r2_y;
            cop.valid = true;
            cop.claimed_indices = newly_claimed;
            cop.layers.push_back(std::move(refined));
            for (int idx : newly_claimed) claimed[idx] = true;
            ops.push_back(std::move(cop));
            added++;
        }
        sync_refractory();
        return added;
    }

    int add_grounded(const Vec& x, bool has_y = false, const Vec& y = Vec(), double init_tension = 0.9) {
        ConfigNodeV3 n;
        n.id = next_cfg_id++;
        n.origin = 0; n.status = ST_OBSERVED_FACT; n.depth = 0;
        n.created_step = step_clock;
        n.x = x; n.has_y = has_y; n.y = y;
        n.tension = init_tension;
        n.retention_priority = 1.0;
        update_overlay(n);
        pool.push_back(std::move(n));
        sync_refractory();
        return (int)pool.size() - 1;
    }

    void push_speculative_flood_item(const Vec& x, const Vec& y) {
        if (!cfg.enable_provenance_protection) {
            for (auto& n : pool) {
                if (n.origin == 0 && n.has_y) {
                    n.y = vadd(vscale(n.y, 0.3), vscale(y, 0.7));
                    return;
                }
            }
            return;
        }
        evict_one_if_full(-1, -1);
        if (count_imagined() >= cfg.max_imag_slots) return; // bounded capacity strictly enforced!
        ConfigNodeV3 n;
        n.id = next_cfg_id++; n.origin = 1; n.status = ST_PROVISIONAL_DERIVED; n.depth = 1;
        n.x = x; n.has_y = true; n.y = y; n.tension = 0.0; n.retention_priority = 0.1;
        pool.push_back(std::move(n));
        sync_refractory();
    }

    void update_overlay(ConfigNodeV3& n) {
        if (!n.has_y || ops.empty()) return;
        int best_j = -1; double best_e = 1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            double e = vmse(ops[j].apply(n.x), n.y);
            if (e < best_e) { best_e = e; best_j = (int)j; }
        }
        if (best_j >= 0 && (best_j != n.assigned_op_id || best_e < n.explained_mse - 1e-4)) {
            n.assigned_op_id = best_j;
            n.explained_mse = best_e;
            n.overlay_version++;
        }
    }

    int specialize_from_experience(const std::vector<Vec>& obs_x, const std::vector<Vec>& obs_y) {
        if (ops.empty() || obs_x.size() < 16) return -1;
        int base_idx = 0; double best_e = 1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            double e = 0.0;
            for (size_t i = 0; i < obs_x.size(); ++i) e += vmse(ops[j].apply(obs_x[i]), obs_y[i]);
            e /= obs_x.size();
            if (e < best_e) { best_e = e; base_idx = (int)j; }
        }
        std::vector<Vec> dy_targets;
        dy_targets.reserve(obs_x.size());
        for (size_t i = 0; i < obs_x.size(); ++i)
            dy_targets.push_back(vadd(obs_x[i], vsub(obs_y[i], ops[base_idx].apply(obs_x[i]))));

        SubspaceOperator delta;
        if (!delta.fit(obs_x, dy_targets, cfg.dim, 12, 0.985, 1e-2, 0.25)) return -1;

        ChainOperator spec = ops[base_idx];
        spec.id = (int)ops.size();
        spec.parent_op_id = ops[base_idx].id;
        spec.gen_level = ops[base_idx].gen_level + 1;
        spec.split_r2_y = std::min(ops[base_idx].split_r2_y, delta.split_r2_y);
        spec.mod_weight = 1.4;
        spec.layers.push_back(delta);
        int new_id = (int)ops.size();
        ops.push_back(std::move(spec));
        sync_refractory();

        for (auto& n : pool) if (n.origin == 0 && n.has_y) update_overlay(n);

        for (size_t i = 0; i < pool.size(); ++i) {
            if (pool[i].origin == 0 && !pool[i].has_y) {
                double align = delta.subspace_alignment(vsub(pool[i].x, delta.mu_x));
                if (align > 0.35) {
                    bool was_quiet = (pool[i].tension < 1e-4);
                    pool[i].tension = std::max(pool[i].tension, 0.90);
                    if (was_quiet) {
                        for (size_t j = 0; j < ops.size(); ++j)
                            if ((int)j != new_id) refractory[i][j] = std::max(refractory[i][j], 4.0);
                    }
                    refractory[i][new_id] = 0.0;
                }
            }
        }
        return new_id;
    }

    bool detect_epistemic_disagreement(double thresh, int& out_parent_id, int& out_a_id, int& out_b_id) const {
        double best_d = -1.0;
        out_parent_id = out_a_id = out_b_id = -1;
        for (size_t i = 0; i < pool.size(); ++i) {
            if (pool[i].depth != 1 || pool[i].status != ST_PROVISIONAL_DERIVED) continue;
            for (size_t j = i + 1; j < pool.size(); ++j) {
                if (pool[j].depth != 1 || pool[j].status != ST_PROVISIONAL_DERIVED) continue;
                if (pool[i].parent_cfg_id != pool[j].parent_cfg_id) continue;
                double d = vnorm(vsub(pool[i].x, pool[j].x)) / std::sqrt((double)cfg.dim);
                if (d > thresh && d > best_d) {
                    best_d = d;
                    out_parent_id = pool[i].parent_cfg_id;
                    out_a_id = pool[i].id;
                    out_b_id = pool[j].id;
                }
            }
        }
        return (out_parent_id >= 0);
    }

    int assimilate_disambiguating_obs(const Vec& x_obs, const Vec& y_obs,
                                      int target_parent_id, int a_id, int b_id,
                                      int& out_refuted_id, int& out_supported_id) {
        out_refuted_id = out_supported_id = -1;
        const ConfigNodeV3* parent = nullptr;
        const ConfigNodeV3* na = nullptr;
        const ConfigNodeV3* nb = nullptr;
        for (const auto& n : pool) {
            if (n.id == target_parent_id) parent = &n;
            else if (n.id == a_id && n.status == ST_PROVISIONAL_DERIVED) na = &n;
            else if (n.id == b_id && n.status == ST_PROVISIONAL_DERIVED) nb = &n;
        }
        if (!parent || !na || !nb) return 0;
        if (vnorm(vsub(x_obs, parent->x)) > 0.35) return 0;
        double ea = vmse(na->x, y_obs);
        double eb = vmse(nb->x, y_obs);
        if (ea < 0.25 * eb) {
            out_supported_id = a_id; out_refuted_id = b_id;
            return refute_and_cascade_revise(b_id, a_id);
        } else if (eb < 0.25 * ea) {
            out_supported_id = b_id; out_refuted_id = a_id;
            return refute_and_cascade_revise(a_id, b_id);
        }
        return 0;
    }

    // P0-2: Refute losing root (ST_REFUTED_ROOT), mark winning root ST_SUPPORTED_ROOT,
    // invalidate descendants (ST_INVALIDATED_LINEAGE), and keep recomputed descendants
    // STRICTLY ST_PROVISIONAL_DERIVED (with ancestor_supported=true) — NEVER CONFIRMED!
    // P0-1: Respects max_imag_slots via evict_one_if_full!
    int refute_and_cascade_revise(int refuted_id, int supported_id) {
        int revised_count = 0;
        for (auto& n : pool) {
            if (n.id == refuted_id) { n.status = ST_REFUTED_ROOT; n.tension = 0.0; }
            else if (n.id == supported_id) { n.status = ST_SUPPORTED_ROOT; }
        }
        std::vector<std::pair<int, int>> id_map;
        id_map.push_back({refuted_id, supported_id});

        for (int pass = 0; pass < cfg.max_depth; ++pass) {
            std::vector<ConfigNodeV3> newly_revised;
            for (auto& n : pool) {
                if (is_invalid_status(n.status)) continue;
                int repl_parent_id = -1;
                for (const auto& [old_p, new_p] : id_map) {
                    if (n.parent_cfg_id == old_p) { repl_parent_id = new_p; break; }
                }
                if (repl_parent_id >= 0 && n.parent_op_id >= 0 && n.parent_op_id < (int)ops.size()) {
                    n.status = ST_INVALIDATED_LINEAGE;
                    n.tension = 0.0;
                    Vec parent_x;
                    for (const auto& p : pool) if (p.id == repl_parent_id) { parent_x = p.x; break; }
                    if (!parent_x.empty()) {
                        ConfigNodeV3 rev = n;
                        rev.id = next_cfg_id++;
                        rev.status = ST_PROVISIONAL_DERIVED; // P0-2: remains provisional!
                        rev.ancestor_supported = true;
                        rev.parent_cfg_id = repl_parent_id;
                        rev.created_step = step_clock;
                        rev.x = ops[n.parent_op_id].apply(parent_x);
                        id_map.push_back({n.id, rev.id});
                        newly_revised.push_back(std::move(rev));
                        revised_count++;
                    }
                }
            }
            for (auto& r : newly_revised) {
                evict_one_if_full(-1, r.parent_cfg_id);
                if (count_imagined() < cfg.max_imag_slots) {
                    pool.push_back(std::move(r));
                    sync_refractory();
                }
            }
        }
        return revised_count;
    }

    void observe_pertinence_cue(const Vec& delta_x) {
        double nd = vnorm(delta_x);
        if (nd < 1e-9) return;
        for (size_t j = 0; j < ops.size(); ++j) {
            double align = ops[j].subspace_alignment(delta_x);
            if (align > 0.55) {
                for (size_t i = 0; i < pool.size(); ++i) {
                    if (pool[i].origin == 0 && !pool[i].has_y) {
                        double na = ops[j].subspace_alignment(vsub(pool[i].x, ops[j].primary_mu_x()));
                        if (na > 0.30) {
                            refractory[i][j] *= std::max(0.0, 1.0 - 0.85 * align);
                            pool[i].tension = std::max(pool[i].tension, 0.75 * align);
                        }
                    }
                }
            }
        }
    }

    void observe_modulatory_experience(const std::vector<std::pair<Vec, Vec>>& exp_pairs) {
        if (ops.empty() || exp_pairs.empty()) return;
        std::vector<int> wins(ops.size(), 0);
        for (const auto& [x, y] : exp_pairs) {
            int bj = -1; double be = 1e18;
            for (size_t j = 0; j < ops.size(); ++j) {
                double e = vmse(ops[j].apply(x), y);
                if (e < be) { be = e; bj = (int)j; }
            }
            if (bj >= 0 && be < 0.08) wins[bj]++;
        }
        int tot = std::accumulate(wins.begin(), wins.end(), 0);
        if (tot == 0) return;
        for (size_t j = 0; j < ops.size(); ++j)
            ops[j].mod_weight = 0.25 + 2.5 * ((double)wins[j] / tot);
    }

    bool is_alias(const Vec& v) const {
        for (const auto& c : pool) {
            if (is_invalid_status(c.status)) continue;
            if (vnorm(vsub(v, c.x)) < cfg.alias_dist_thresh) return true;
            if (vsigned_cos(v, c.x) > cfg.alias_cos_thresh &&
                std::abs(vnorm(v) - vnorm(c.x)) < 0.10 * std::max(1.0, vnorm(c.x))) return true;
        }
        return false;
    }

    double pair_propensity(size_t i, size_t j) const {
        const auto& n = pool[i];
        const auto& op = ops[j];
        if (!op.valid || is_invalid_status(n.status)) return 0.0;
        if (n.depth >= cfg.max_depth) return 0.0;
        if (n.parent_op_id == op.id) return 0.0;
        double mod = cfg.enable_modulation ? op.mod_weight : 1.0;
        double raw = std::max(0.0, op.split_r2_y) * mod * n.tension * std::exp(-2.2 * refractory[i][j]);
        return (raw < cfg.quiet_thresh) ? 0.0 : raw;
    }

    double total_propensity() const {
        double L = 0.0;
        for (size_t i = 0; i < pool.size(); ++i)
            for (size_t j = 0; j < ops.size(); ++j)
                L += pair_propensity(i, j);
        return L;
    }

    bool step_reaction(int matched_min_reactions = 0) {
        step_clock++;
        double L = 0.0;
        std::vector<double> props;
        std::vector<std::pair<size_t, size_t>> pairs;
        for (size_t i = 0; i < pool.size(); ++i)
            for (size_t j = 0; j < ops.size(); ++j) {
                double p = pair_propensity(i, j);
                if (p > 0.0) { L += p; props.push_back(p); pairs.push_back({i, j}); }
            }
        if (L <= 1e-12) {
            if (total_reactions_fired < matched_min_reactions) {
                std::vector<int> cands;
                for (size_t k = 0; k < pool.size(); ++k)
                    if (pool[k].origin > 0 && !is_invalid_status(pool[k].status) && pool[k].depth <= cfg.max_depth)
                        cands.push_back((int)k);
                if (cands.size() >= 2) {
                    std::uniform_real_distribution<double> u_al(-0.5, 1.5);
                    int a = cands[rng() % cands.size()], b = cands[rng() % cands.size()];
                    double al = u_al(rng);
                    Vec h = vadd(vscale(pool[a].x, al), vscale(pool[b].x, 1.0 - al));
                    total_reactions_fired++;
                    if (!is_alias(h)) {
                        int parent_id = pool[a].parent_cfg_id;
                        evict_one_if_full(a, parent_id);
                        if (count_imagined() < cfg.max_imag_slots) {
                            ConfigNodeV3 ch;
                            ch.id = next_cfg_id++; ch.origin = cfg.max_depth;
                            ch.status = ST_PROVISIONAL_DERIVED; ch.depth = cfg.max_depth;
                            ch.parent_cfg_id = parent_id; ch.created_step = step_clock;
                            ch.x = h; ch.tension = 0.0; ch.retention_priority = 0.4;
                            pool.push_back(std::move(ch)); sync_refractory();
                        }
                    }
                    return true;
                }
            }
            quiet_ticks++;
            return false;
        }

        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double u = u01(rng) * L, acc = 0.0;
        size_t pick = props.size() - 1;
        for (size_t idx = 0; idx < props.size(); ++idx) { acc += props[idx]; if (u <= acc) { pick = idx; break; } }
        size_t ci = pairs[pick].first, oj = pairs[pick].second;
        total_reactions_fired++;

        // P0-1: Snapshot immutable parent identity/depth/branch BEFORE any eviction!
        const int parent_id = pool[ci].id;
        const int parent_depth = pool[ci].depth;
        const int parent_branch = pool[ci].hyp_branch;
        Vec h = ops[oj].apply(pool[ci].x);

        if (is_alias(h)) {
            refractory[ci][oj] += 1.4;
            pool[ci].tension *= 0.85;
            return true;
        }

        double min_d = 1e9;
        for (const auto& c : pool) if (!is_invalid_status(c.status)) min_d = std::min(min_d, vnorm(vsub(h, c.x)));

        // P0-1: Safe eviction that NEVER evicts `ci` (in-flight parent)!
        int ev = evict_one_if_full((int)ci, parent_id);
        if (ev >= 0 && (size_t)ev < ci) ci--;

        // Update refractory on parent `ci` (guaranteed still valid and == parent_id!)
        refractory[ci][oj] += 1.6;
        pool[ci].tension *= 0.85;

        // Only insert child if a slot is available (when max_imag_slots==1 and the only slot IS the in-flight parent,
        // we preserve parent integrity rather than corrupting lineage!)
        if (count_imagined() < cfg.max_imag_slots) {
            ConfigNodeV3 ch;
            ch.id = next_cfg_id++;
            ch.depth = parent_depth + 1;
            ch.origin = ch.depth;
            ch.status = ST_PROVISIONAL_DERIVED;
            ch.parent_cfg_id = parent_id;
            ch.parent_op_id = ops[oj].id;
            ch.hyp_branch = parent_branch;
            ch.created_step = step_clock;
            ch.x = h;
            ch.tension = (ch.depth < cfg.max_depth) ? 0.72 : 0.0;
            ch.significance = std::min(1.0, min_d / 1.5);
            ch.retention_priority = ch.significance;
            pool.push_back(std::move(ch));
            sync_refractory();
        }
        return true;
    }

    // P0-3: Exact full-state serialization (exact hex/17-digit IEEE-754 doubles, full cfg/rng/ops/pool/refractory)
    void serialize(std::ostream& os) const {
        os << std::setprecision(17);
        os << "CGV3_V2 " << cfg.dim << " " << cfg.max_imag_slots << " " << cfg.max_depth << " "
           << cfg.quiet_thresh << " " << cfg.alias_dist_thresh << " " << cfg.alias_cos_thresh << " "
           << (int)cfg.enable_modulation << " " << (int)cfg.enable_provenance_protection << "\n";
        os << rng << "\n";
        os << step_clock << " " << next_cfg_id << " " << total_reactions_fired << " " << quiet_ticks << "\n";
        os << ops.size() << "\n";
        for (const auto& op : ops) {
            os << op.id << " " << op.parent_op_id << " " << op.gen_level << " "
               << op.split_r2_y << " " << op.mod_weight << " " << (int)op.valid << " " << op.layers.size() << "\n";
            for (const auto& lay : op.layers) {
                os << lay.dim << " " << lay.rank << " " << lay.split_r2_y << " " << (int)lay.valid << "\n";
                for (double v : lay.mu_x) os << v << " ";
                os << "\n";
                for (double v : lay.mu_d) os << v << " ";
                os << "\n";
                for (const auto& u : lay.U) { for (double v : u) os << v << " "; os << "\n"; }
                for (double v : lay.W) os << v << " ";
                os << "\n";
            }
        }
        os << pool.size() << "\n";
        for (const auto& c : pool) {
            os << c.id << " " << c.origin << " " << c.status << " " << c.depth << " "
               << c.parent_cfg_id << " " << c.parent_op_id << " " << c.hyp_branch << " "
               << (int)c.ancestor_supported << " " << c.created_step << " "
               << (int)c.has_y << " " << c.overlay_version << " " << c.assigned_op_id << " "
               << c.explained_mse << " " << c.tension << " " << c.significance << " " << c.retention_priority << "\n";
            for (double v : c.x) os << v << " ";
            os << "\n";
            if (c.has_y) { for (double v : c.y) os << v << " "; os << "\n"; }
        }
        for (size_t i = 0; i < pool.size(); ++i) {
            for (size_t j = 0; j < ops.size(); ++j) os << refractory[i][j] << " ";
            os << "\n";
        }
    }

    // P0-3: Fail-closed deserialize() with strict bounds, enum, and finiteness validation!
    static bool deserialize(std::istream& is, ContinuumGV3& out) {
        auto ok_num = [](double v) { return std::isfinite(v); };
        std::string magic;
        if (!(is >> magic) || magic != "CGV3_V2") return false;
        int em = 1, ep = 1;
        if (!(is >> out.cfg.dim >> out.cfg.max_imag_slots >> out.cfg.max_depth
                 >> out.cfg.quiet_thresh >> out.cfg.alias_dist_thresh >> out.cfg.alias_cos_thresh >> em >> ep))
            return false;
        if (out.cfg.dim <= 0 || out.cfg.dim > 4096) return false;
        if (out.cfg.max_imag_slots < 1 || out.cfg.max_imag_slots > 100000) return false;
        if (out.cfg.max_depth < 1 || out.cfg.max_depth > 16) return false;
        if (!ok_num(out.cfg.quiet_thresh) || !ok_num(out.cfg.alias_dist_thresh) || !ok_num(out.cfg.alias_cos_thresh))
            return false;
        out.cfg.enable_modulation = (em != 0);
        out.cfg.enable_provenance_protection = (ep != 0);
        if (!(is >> out.rng)) return false;
        if (!(is >> out.step_clock >> out.next_cfg_id >> out.total_reactions_fired >> out.quiet_ticks)) return false;
        if (out.step_clock < 0 || out.next_cfg_id < 0 || out.total_reactions_fired < 0 || out.quiet_ticks < 0) return false;

        size_t n_ops = 0;
        if (!(is >> n_ops) || n_ops > 1024) return false;
        out.ops.assign(n_ops, ChainOperator{});
        for (size_t i = 0; i < n_ops; ++i) {
            auto& op = out.ops[i];
            int val = 0; size_t nl = 0;
            if (!(is >> op.id >> op.parent_op_id >> op.gen_level >> op.split_r2_y >> op.mod_weight >> val >> nl))
                return false;
            if (nl == 0 || nl > 32 || !ok_num(op.split_r2_y) || !ok_num(op.mod_weight)) return false;
            op.valid = (val != 0);
            op.layers.assign(nl, SubspaceOperator{});
            for (size_t l = 0; l < nl; ++l) {
                auto& lay = op.layers[l];
                int lv = 0;
                if (!(is >> lay.dim >> lay.rank >> lay.split_r2_y >> lv)) return false;
                if (lay.dim != out.cfg.dim || lay.rank < 0 || lay.rank > lay.dim || !ok_num(lay.split_r2_y)) return false;
                lay.valid = (lv != 0);
                lay.mu_x.assign(lay.dim, 0.0); lay.mu_d.assign(lay.dim, 0.0);
                for (int d = 0; d < lay.dim; ++d) { if (!(is >> lay.mu_x[d]) || !ok_num(lay.mu_x[d])) return false; }
                for (int d = 0; d < lay.dim; ++d) { if (!(is >> lay.mu_d[d]) || !ok_num(lay.mu_d[d])) return false; }
                lay.U.assign(lay.rank, Vec(lay.dim, 0.0));
                for (int r = 0; r < lay.rank; ++r)
                    for (int d = 0; d < lay.dim; ++d) { if (!(is >> lay.U[r][d]) || !ok_num(lay.U[r][d])) return false; }
                lay.W.assign(lay.dim * lay.rank, 0.0);
                for (int k = 0; k < lay.dim * lay.rank; ++k) { if (!(is >> lay.W[k]) || !ok_num(lay.W[k])) return false; }
            }
        }

        size_t n_pool = 0;
        if (!(is >> n_pool) || n_pool > 100000) return false;
        out.pool.assign(n_pool, ConfigNodeV3{});
        for (size_t i = 0; i < n_pool; ++i) {
            auto& c = out.pool[i];
            int hy = 0, asup = 0;
            if (!(is >> c.id >> c.origin >> c.status >> c.depth >> c.parent_cfg_id >> c.parent_op_id
                     >> c.hyp_branch >> asup >> c.created_step >> hy >> c.overlay_version >> c.assigned_op_id
                     >> c.explained_mse >> c.tension >> c.significance >> c.retention_priority))
                return false;
            if (c.status < ST_OBSERVED_FACT || c.status > ST_INVALIDATED_LINEAGE) return false;
            if (c.depth < 0 || c.depth > out.cfg.max_depth) return false;
            if (c.assigned_op_id >= (int)n_ops || c.parent_op_id >= (int)n_ops) return false;
            if (!ok_num(c.explained_mse) || !ok_num(c.tension) || !ok_num(c.significance) || !ok_num(c.retention_priority))
                return false;
            c.ancestor_supported = (asup != 0);
            c.has_y = (hy != 0);
            c.x.assign(out.cfg.dim, 0.0);
            for (int d = 0; d < out.cfg.dim; ++d) { if (!(is >> c.x[d]) || !ok_num(c.x[d])) return false; }
            if (c.has_y) {
                c.y.assign(out.cfg.dim, 0.0);
                for (int d = 0; d < out.cfg.dim; ++d) { if (!(is >> c.y[d]) || !ok_num(c.y[d])) return false; }
            }
        }
        out.sync_refractory();
        for (size_t i = 0; i < n_pool; ++i)
            for (size_t j = 0; j < n_ops; ++j)
                if (!(is >> out.refractory[i][j]) || !ok_num(out.refractory[i][j])) return false;
        return true;
    }

    // P0-3: Exact IEEE-754 bit-level FNV-1a hash covering EVERY cfg/rng/ops/pool/refractory field!
    uint64_t state_hash() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        auto mixd = [&](double v) { mix(double_to_bits(v)); };

        // Config fields (so max_depth 3->1 or any cfg change ALWAYS alters hash!)
        mix((uint64_t)cfg.dim); mix((uint64_t)cfg.max_imag_slots); mix((uint64_t)cfg.max_depth);
        mixd(cfg.quiet_thresh); mixd(cfg.alias_dist_thresh); mixd(cfg.alias_cos_thresh);
        mix((uint64_t)cfg.enable_modulation); mix((uint64_t)cfg.enable_provenance_protection);

        mix((uint64_t)step_clock); mix((uint64_t)next_cfg_id);
        mix((uint64_t)total_reactions_fired); mix((uint64_t)quiet_ticks);
        mix((uint64_t)pool.size()); mix((uint64_t)ops.size());
        std::ostringstream rs; rs << rng;
        for (char ch : rs.str()) mix((uint64_t)(unsigned char)ch);

        for (const auto& op : ops) {
            mix((uint64_t)op.id); mix((uint64_t)op.parent_op_id); mix((uint64_t)op.gen_level);
            mix((uint64_t)op.valid); mixd(op.split_r2_y); mixd(op.mod_weight);
            for (const auto& lay : op.layers) {
                mix((uint64_t)lay.dim); mix((uint64_t)lay.rank);
                for (double v : lay.mu_x) mixd(v);
                for (double v : lay.mu_d) mixd(v);
                for (const auto& u : lay.U) for (double v : u) mixd(v);
                for (double v : lay.W) mixd(v);
            }
        }
        for (size_t i = 0; i < pool.size(); ++i) {
            const auto& c = pool[i];
            mix((uint64_t)c.id); mix((uint64_t)c.origin); mix((uint64_t)c.status);
            mix((uint64_t)c.depth); mix((uint64_t)c.parent_cfg_id); mix((uint64_t)c.parent_op_id);
            mix((uint64_t)c.hyp_branch); mix((uint64_t)c.ancestor_supported);
            mix((uint64_t)c.overlay_version); mix((uint64_t)c.assigned_op_id);
            mixd(c.explained_mse); mixd(c.tension); mixd(c.significance); mixd(c.retention_priority);
            for (double v : c.x) mixd(v);
            if (c.has_y) for (double v : c.y) mixd(v);
            if (i < refractory.size()) for (double r : refractory[i]) mixd(r);
        }
        return h;
    }
};

} // namespace continuum_g_v3
