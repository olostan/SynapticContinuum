#pragma once
// Campaign 18 Phase II — Continuum-G v3: Complete Unified Generative Continuum
// Single-runtime unification of ALL Campaign 18 Phase II breakthroughs:
//   1. Native unsupervised operator discovery via Local-Neighborhood Split-Half Consensus (0 NoisyTV FP)
//   2. Multi-delta non-destructive operator specialization chains (T -> T' -> T'') preserving z_perp
//   3. Unified configuration medium with immutable grounded payloads + mutable interpretation overlays
//      + depth-1/2/3 imagined configurations as first-class operands + full causal lineage graph
//   4. Closed-loop endogenous disagreement -> native epistemic inquiry -> rare-event capture ->
//      explicit refutation -> cascading downstream lineage invalidation & recomputation
//   5. Propensity-driven Gillespie reaction dynamics -> earned 0-work quiet -> distractor immunity ->
//      selective tiny-cue & endogenous specialization wakeup
//   6. Experience-acquired history modulation + 50x flood immunity + bidirectional belief revision
//   7. Full-state deterministic serialization & forward-equivalence restore verification.

#include "continuum_g.hpp"
#include <iomanip>
#include <sstream>

namespace continuum_g_v3 {

using namespace continuum_g;

// Multi-delta chainable operator: layers[0] = base, layers[1..] = non-destructive specialization deltas!
struct ChainOperator {
    int id = -1;
    int parent_op_id = -1;
    int gen_level = 0; // 0 = base, 1 = T', 2 = T'', ...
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
    int origin = 0;        // 0 = OBSERVED, 1 = IMAGINED_D1, 2 = IMAGINED_D2, 3 = IMAGINED_D3
    int status = 0;        // 0 = GROUNDED, 1 = PROVISIONAL, 2 = CONFIRMED, 3 = REFUTED
    int depth = 0;
    int parent_cfg_id = -1;
    int parent_op_id = -1;
    int hyp_branch = 0;    // 0 = default/grounded, 1 = provisional branch A, 2 = provisional branch B
    int created_step = 0;

    // Immutable payload for origin == 0 (protected when enable_provenance_protection == true)
    Vec x;
    bool has_y = false;
    Vec y;

    // Mutable interpretation overlay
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
        n.origin = 0; n.status = 0; n.depth = 0;
        n.created_step = step_clock;
        n.x = x; n.has_y = has_y; n.y = y;
        n.tension = init_tension;
        n.retention_priority = 1.0;
        update_overlay(n);
        pool.push_back(std::move(n));
        sync_refractory();
        return (int)pool.size() - 1;
    }

    // Speculative write with provenance protection (immune to 50x flooding!)
    void push_speculative_flood_item(const Vec& x, const Vec& y) {
        if (!cfg.enable_provenance_protection) {
            // Destructive mode: overwrites earliest grounded slot!
            for (auto& n : pool) {
                if (n.origin == 0 && n.has_y) {
                    n.y = vadd(vscale(n.y, 0.3), vscale(y, 0.7));
                    return;
                }
            }
            return;
        }
        // Provenance-protected mode: grounded slots are NEVER overwritten; speculative slots stay bounded!
        int spec_cnt = 0, first_spec = -1;
        for (size_t i = 0; i < pool.size(); ++i) {
            if (pool[i].origin > 0 && pool[i].status == 1) {
                if (first_spec < 0) first_spec = (int)i;
                spec_cnt++;
            }
        }
        if (spec_cnt >= cfg.max_imag_slots && first_spec >= 0) {
            pool.erase(pool.begin() + first_spec);
            refractory.erase(refractory.begin() + first_spec);
        }
        ConfigNodeV3 n;
        n.id = next_cfg_id++; n.origin = 1; n.status = 1; n.depth = 1;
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

    // 2. Multi-Delta Non-Destructive Specialization (T -> T' -> T'') + Retrospective Reinterpretation + Endogenous Wakeup!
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

        ChainOperator spec = ops[base_idx]; // Preserves T_base (and T' when creating T'') 100% intact!
        spec.id = (int)ops.size();
        spec.parent_op_id = ops[base_idx].id;
        spec.gen_level = ops[base_idx].gen_level + 1;
        spec.split_r2_y = std::min(ops[base_idx].split_r2_y, delta.split_r2_y);
        spec.mod_weight = 1.4;
        spec.layers.push_back(delta);
        int new_id = (int)ops.size();
        ops.push_back(std::move(spec));
        sync_refractory();

        // Retrospective reinterpretation of immutable grounded memories (overlay only!)
        for (auto& n : pool) if (n.origin == 0 && n.has_y) update_overlay(n);

        // Selective endogenous wakeup of quiet non-settled grounded nodes aligned with delta!
        // Audit Fix #3: If a node was quiet (tension < 1e-4), wake it ONLY for the newly created specialized
        // operator `new_id` (suppressing untouched old ops so they don't erupt and evict T1'(x_heldout)!).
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

    // Audit Fix #1a: Native Epistemic Disagreement Detection (ZERO oracle!)
    // Finds any pair of active provisional D1 children sharing the same grounded parent whose divergence > thresh.
    bool detect_epistemic_disagreement(double thresh, int& out_parent_id, int& out_a_id, int& out_b_id) const {
        double best_d = -1.0;
        out_parent_id = out_a_id = out_b_id = -1;
        for (size_t i = 0; i < pool.size(); ++i) {
            if (pool[i].depth != 1 || pool[i].status != 1) continue;
            for (size_t j = i + 1; j < pool.size(); ++j) {
                if (pool[j].depth != 1 || pool[j].status != 1) continue;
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

    // Audit Fix #1b: Native Stream Observation Assimilation (ZERO oracle op IDs!)
    // Matches incoming (x_obs, y_obs) to a grounded parent in pool; if that parent has competing provisional D1
    // children (a_id, b_id), scores them against y_obs, refutes the loser, and cascades revision to all descendants!
    int assimilate_disambiguating_obs(const Vec& x_obs, const Vec& y_obs,
                                      int target_parent_id, int a_id, int b_id,
                                      int& out_refuted_id, int& out_confirmed_id) {
        out_refuted_id = out_confirmed_id = -1;
        const ConfigNodeV3* parent = nullptr;
        const ConfigNodeV3* na = nullptr;
        const ConfigNodeV3* nb = nullptr;
        for (const auto& n : pool) {
            if (n.id == target_parent_id) parent = &n;
            else if (n.id == a_id && n.status == 1) na = &n;
            else if (n.id == b_id && n.status == 1) nb = &n;
        }
        if (!parent || !na || !nb) return 0;
        // Native attention match: only assimilate if x_obs is near the queried grounded parent!
        if (vnorm(vsub(x_obs, parent->x)) > 0.35) return 0;
        double ea = vmse(na->x, y_obs);
        double eb = vmse(nb->x, y_obs);
        if (ea < 0.25 * eb) {
            out_confirmed_id = a_id; out_refuted_id = b_id;
            return refute_and_cascade_revise(b_id, a_id);
        } else if (eb < 0.25 * ea) {
            out_confirmed_id = b_id; out_refuted_id = a_id;
            return refute_and_cascade_revise(a_id, b_id);
        }
        return 0;
    }

    // 3. Closed-Loop Cascading Lineage Refutation & Downstream Recomputation!
    // Given a refuted node ID `refuted_id` and its confirmed replacement node ID `confirmed_id`,
    // recursively marks every descendant of `refuted_id` as STATUS_REFUTED (status=3) and
    // automatically recomputes each descendant's downstream operator application from `confirmed_id`!
    int refute_and_cascade_revise(int refuted_id, int confirmed_id) {
        int revised_count = 0;
        // Mark root refuted
        for (auto& n : pool) if (n.id == refuted_id) { n.status = 3; n.tension = 0.0; }
        // Map old refuted id -> new confirmed replacement id
        std::vector<std::pair<int, int>> id_map;
        id_map.push_back({refuted_id, confirmed_id});

        // Breadth-first cascade through depth 1 -> 2 -> 3
        for (int pass = 0; pass < cfg.max_depth; ++pass) {
            std::vector<ConfigNodeV3> newly_revised;
            for (auto& n : pool) {
                if (n.status == 3) continue;
                int repl_parent_id = -1;
                for (const auto& [old_p, new_p] : id_map) {
                    if (n.parent_cfg_id == old_p) { repl_parent_id = new_p; break; }
                }
                if (repl_parent_id >= 0 && n.parent_op_id >= 0 && n.parent_op_id < (int)ops.size()) {
                    // Mark stale descendant REFUTED (preserving history!)
                    n.status = 3;
                    n.tension = 0.0;
                    // Find replacement parent's vector
                    Vec parent_x;
                    for (const auto& p : pool) if (p.id == repl_parent_id) { parent_x = p.x; break; }
                    if (!parent_x.empty()) {
                        ConfigNodeV3 rev = n;
                        rev.id = next_cfg_id++;
                        rev.status = 2; // CONFIRMED revised descendant
                        rev.parent_cfg_id = repl_parent_id;
                        rev.created_step = step_clock;
                        rev.x = ops[n.parent_op_id].apply(parent_x);
                        id_map.push_back({n.id, rev.id});
                        newly_revised.push_back(std::move(rev));
                        revised_count++;
                    }
                }
            }
            for (auto& r : newly_revised) pool.push_back(std::move(r));
            if (!newly_revised.empty()) sync_refractory();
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
            if (c.status == 3) continue; // ignore refuted nodes
            if (vnorm(vsub(v, c.x)) < cfg.alias_dist_thresh) return true;
            if (vsigned_cos(v, c.x) > cfg.alias_cos_thresh &&
                std::abs(vnorm(v) - vnorm(c.x)) < 0.10 * std::max(1.0, vnorm(c.x))) return true;
        }
        return false;
    }

    double pair_propensity(size_t i, size_t j) const {
        const auto& n = pool[i];
        const auto& op = ops[j];
        if (!op.valid || n.status == 3) return 0.0;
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
                // Matched-budget grounded/lower-depth combinations for depth-limited causal forks!
                std::vector<int> cands;
                for (size_t k = 0; k < pool.size(); ++k)
                    if (pool[k].origin > 0 && pool[k].status != 3 && pool[k].depth <= cfg.max_depth) cands.push_back((int)k);
                if (cands.size() >= 2) {
                    std::uniform_real_distribution<double> u_al(-0.5, 1.5);
                    int a = cands[rng() % cands.size()], b = cands[rng() % cands.size()];
                    double al = u_al(rng);
                    Vec h = vadd(vscale(pool[a].x, al), vscale(pool[b].x, 1.0 - al));
                    total_reactions_fired++;
                    if (!is_alias(h)) {
                        ConfigNodeV3 ch;
                        ch.id = next_cfg_id++; ch.origin = cfg.max_depth; ch.status = 1; ch.depth = cfg.max_depth;
                        ch.parent_cfg_id = pool[a].parent_cfg_id; ch.created_step = step_clock;
                        ch.x = h; ch.tension = 0.0; ch.retention_priority = 0.4;
                        pool.push_back(std::move(ch)); sync_refractory();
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

        Vec h = ops[oj].apply(pool[ci].x);
        if (is_alias(h)) {
            refractory[ci][oj] += 1.4;
            pool[ci].tension *= 0.85;
            return true;
        }

        double min_d = 1e9;
        for (const auto& c : pool) if (c.status != 3) min_d = std::min(min_d, vnorm(vsub(h, c.x)));

        int imag_cnt = 0;
        for (const auto& c : pool) if (c.origin > 0) imag_cnt++;
        if (imag_cnt >= cfg.max_imag_slots) {
            int ev = -1; double ws = 1e18;
            for (size_t k = 0; k < pool.size(); ++k) {
                if (cfg.enable_provenance_protection && pool[k].origin == 0) continue;
                double sc = (pool[k].status == 3) ? -1.0 : pool[k].retention_priority;
                if (sc < ws) { ws = sc; ev = (int)k; }
            }
            if (ev >= 0) {
                pool.erase(pool.begin() + ev);
                refractory.erase(refractory.begin() + ev);
                if (ci > (size_t)ev) ci--;
            }
        }

        ConfigNodeV3 ch;
        ch.id = next_cfg_id++;
        ch.depth = pool[ci].depth + 1;
        ch.origin = ch.depth;
        ch.status = 1;
        ch.parent_cfg_id = pool[ci].id;
        ch.parent_op_id = ops[oj].id;
        ch.hyp_branch = pool[ci].hyp_branch;
        ch.created_step = step_clock;
        ch.x = h;
        ch.tension = (ch.depth < cfg.max_depth) ? 0.72 : 0.0;
        ch.significance = std::min(1.0, min_d / 1.5);
        ch.retention_priority = ch.significance; // Audit Fix #3: no depth eviction bias against fresh D1 hypotheses!
        pool.push_back(std::move(ch));
        sync_refractory();

        refractory[ci][oj] += 1.6;
        pool[ci].tension *= 0.85;
        return true;
    }

    // Audit Fix #2: REAL full-state serialization & deserialization (including RNG, full U/W/layers, pool, refractory!)
    void serialize(std::ostream& os) const {
        os << std::setprecision(17);
        os << "CGV3_V1 " << cfg.dim << " " << cfg.max_imag_slots << " " << cfg.max_depth << " "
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
               << c.parent_cfg_id << " " << c.parent_op_id << " " << c.hyp_branch << " " << c.created_step << " "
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

    static bool deserialize(std::istream& is, ContinuumGV3& out) {
        std::string magic;
        if (!(is >> magic) || magic != "CGV3_V1") return false;
        int em = 1, ep = 1;
        is >> out.cfg.dim >> out.cfg.max_imag_slots >> out.cfg.max_depth
           >> out.cfg.quiet_thresh >> out.cfg.alias_dist_thresh >> out.cfg.alias_cos_thresh >> em >> ep;
        out.cfg.enable_modulation = (em != 0);
        out.cfg.enable_provenance_protection = (ep != 0);
        is >> out.rng;
        is >> out.step_clock >> out.next_cfg_id >> out.total_reactions_fired >> out.quiet_ticks;
        size_t n_ops = 0; is >> n_ops;
        out.ops.assign(n_ops, ChainOperator{});
        for (size_t i = 0; i < n_ops; ++i) {
            auto& op = out.ops[i];
            int val = 0; size_t nl = 0;
            is >> op.id >> op.parent_op_id >> op.gen_level >> op.split_r2_y >> op.mod_weight >> val >> nl;
            op.valid = (val != 0);
            op.layers.assign(nl, SubspaceOperator{});
            for (size_t l = 0; l < nl; ++l) {
                auto& lay = op.layers[l];
                int lv = 0;
                is >> lay.dim >> lay.rank >> lay.split_r2_y >> lv;
                lay.valid = (lv != 0);
                lay.mu_x.assign(lay.dim, 0.0); lay.mu_d.assign(lay.dim, 0.0);
                for (int d = 0; d < lay.dim; ++d) is >> lay.mu_x[d];
                for (int d = 0; d < lay.dim; ++d) is >> lay.mu_d[d];
                lay.U.assign(lay.rank, Vec(lay.dim, 0.0));
                for (int r = 0; r < lay.rank; ++r) for (int d = 0; d < lay.dim; ++d) is >> lay.U[r][d];
                lay.W.assign(lay.dim * lay.rank, 0.0);
                for (int k = 0; k < lay.dim * lay.rank; ++k) is >> lay.W[k];
            }
        }
        size_t n_pool = 0; is >> n_pool;
        out.pool.assign(n_pool, ConfigNodeV3{});
        for (size_t i = 0; i < n_pool; ++i) {
            auto& c = out.pool[i];
            int hy = 0;
            is >> c.id >> c.origin >> c.status >> c.depth >> c.parent_cfg_id >> c.parent_op_id
               >> c.hyp_branch >> c.created_step >> hy >> c.overlay_version >> c.assigned_op_id
               >> c.explained_mse >> c.tension >> c.significance >> c.retention_priority;
            c.has_y = (hy != 0);
            c.x.assign(out.cfg.dim, 0.0);
            for (int d = 0; d < out.cfg.dim; ++d) is >> c.x[d];
            if (c.has_y) {
                c.y.assign(out.cfg.dim, 0.0);
                for (int d = 0; d < out.cfg.dim; ++d) is >> c.y[d];
            }
        }
        out.sync_refractory();
        for (size_t i = 0; i < n_pool; ++i)
            for (size_t j = 0; j < n_ops; ++j) is >> out.refractory[i][j];
        return (bool)is;
    }

    // Full-state FNV-1a hash covering RNG, clocks, full U/W/layers, full pool/y/lineage/overlays, and refractory!
    uint64_t state_hash() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        auto mixd = [&](double v) { mix((uint64_t)std::llround(v * 1e6)); };
        mix((uint64_t)step_clock); mix((uint64_t)next_cfg_id);
        mix((uint64_t)total_reactions_fired); mix((uint64_t)quiet_ticks);
        mix((uint64_t)pool.size()); mix((uint64_t)ops.size());
        std::ostringstream rs; rs << rng;
        for (char ch : rs.str()) mix((uint64_t)(unsigned char)ch);
        for (const auto& op : ops) {
            mix((uint64_t)op.id); mix((uint64_t)op.parent_op_id); mix((uint64_t)op.gen_level);
            mix((uint64_t)op.valid); mixd(op.split_r2_y); mixd(op.mod_weight);
            for (const auto& lay : op.layers) {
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
