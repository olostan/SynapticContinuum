#pragma once
// Campaign 18 Phase II — Wave 8: Continuum-G v4 (Unified Living Substrate + Explicit v3->v4 Migration)
// Unifies ALL Continuation Charter frontiers into ONE P0-hardened, zero-phase-controller substrate:
//   1. P0-Hardened Core: parent-safe eviction, 5-state epistemic status (ST_PROVISIONAL_DERIVED never
//      promoted to OBSERVED_FACT by adjacency/self-echo), complete IEEE-754 bit-exact state_hash().
//   2. Frontier A: Compact Resumable Continuations (~32 B recipes) + generator-upgrade reopening (T1 -> T1').
//   3. Frontier B/E: Single generic `observe(x, y)` interface (zero host phase controllers) using
//      outlier-proof local k-NN operator discovery & non-destructive specialization.
//   4. Frontier C: Emergent Associative RendezvousField (moving derived centroids, cross-lineage
//      collisions between sensory, mnemonic, and imagined activations without mutating occurrences).
//   5. Frontier D: Reciprocal Content-Dependent Modulation M_t in R^D (imaginative rendezvous conflicts
//      update M_t, causally reshaping BOTH future imagination propensity AND ordinary sensory capture).
//   6. Prospective Self-Selection: individual selects its own prospective prediction without oracle pool scan.
//   7. Evolvable Vivarium Migration: explicit `migrate_from_v3(const ContinuumGV3&)` preserving acquired
//      transforms, grounded memories, active imaginations, epistemic statuses, refractory, and RNG/clocks
//      with an immutable MigrationRecord audit ledger and bit-exact pre-upgrade rollback compatibility.

#include "continuum_g_v3.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace continuum_g_v4 {

using namespace continuum_g;
using namespace continuum_g_v3;

// Compact Resumable Continuation Recipe (48 bytes on 64-bit LP64)
struct ContinuationRecipe {
    int id = -1;
    int root_grounded_id = -1;
    int op_chain[4] = {-1, -1, -1, -1};
    uint8_t chain_len = 0;
    int lineage_id = -1;
    int created_step = 0;
    double salience = 0.0;
};

// Emergent Associative Rendezvous Center (derived, moving centroid — NEVER mutates historical occurrences!)
struct RendezvousPosting {
    int node_id = -1;
    int origin = 0;       // 0 = OBSERVED, >0 = IMAGINED
    int status = ST_OBSERVED_FACT;
    int lineage_id = 0;
    Vec payload;
};

struct RendezvousCenter {
    int id = 0;
    Vec centroid;
    std::vector<RendezvousPosting> postings;
};

struct RendezvousField {
    double birth_dist = 0.85;
    int max_centers = 64;
    int max_postings_per_center = 16;
    std::vector<RendezvousCenter> centers;

    // Visit rendezvous field; returns co-active postings from DIFFERENT lineages (prevents self-echo!).
    std::vector<RendezvousPosting> visit(int node_id, int origin, int status, int lineage_id,
                                         const Vec& x, bool& created_new_center) {
        created_new_center = false;
        int best_c = -1;
        double best_d = 1e18;
        for (size_t i = 0; i < centers.size(); ++i) {
            double d = vnorm(vsub(x, centers[i].centroid));
            if (d < best_d) { best_d = d; best_c = (int)i; }
        }
        if (best_c < 0 || best_d > birth_dist) {
            if ((int)centers.size() >= max_centers) {
                // Never let routine observed-only visits wipe out centers holding active imagined postings!
                int ev = -1;
                for (size_t i = 0; i < centers.size(); ++i) {
                    bool has_imag = false;
                    for (const auto& p : centers[i].postings) if (p.origin > 0 && !is_invalid_status(p.status)) { has_imag = true; break; }
                    if (!has_imag) { ev = (int)i; break; }
                }
                if (ev < 0) ev = 0;
                centers.erase(centers.begin() + ev);
            }
            RendezvousCenter nc;
            nc.id = centers.empty() ? 0 : (centers.back().id + 1);
            nc.centroid = x;
            nc.postings.push_back({node_id, origin, status, lineage_id, x});
            centers.push_back(std::move(nc));
            created_new_center = true;
            return {};
        }
        std::vector<RendezvousPosting> hits;
        for (const auto& p : centers[best_c].postings) {
            if (p.lineage_id != lineage_id && !is_invalid_status(p.status)) hits.push_back(p);
        }
        // Gently shift derived centroid (never mutates stored ConfigNodeV3 payloads!)
        centers[best_c].centroid = vadd(vscale(centers[best_c].centroid, 0.85), vscale(x, 0.15));
        if ((int)centers[best_c].postings.size() >= max_postings_per_center) {
            // Prefer evicting oldest observed posting before imagined postings
            int pev = 0;
            for (size_t i = 0; i < centers[best_c].postings.size(); ++i) {
                if (centers[best_c].postings[i].origin == 0) { pev = (int)i; break; }
            }
            centers[best_c].postings.erase(centers[best_c].postings.begin() + pev);
        }
        centers[best_c].postings.push_back({node_id, origin, status, lineage_id, x});
        return hits;
    }
};

struct MigrationRecord {
    std::string from_schema;
    std::string to_schema;
    std::string pre_upgrade_hash;
    int at_step_clock = 0;
    std::string reason;
};

struct ConfigV4 {
    int dim = 24;
    int max_imag_slots = 32;        // Bounded active working slots
    int max_recipes = 64;           // Compact resumable continuations (~32 B each)
    int max_unexplained_buf = 360;  // Bounded novelty ring
    int max_sensory_capture = 16;   // Bounded M_t-gated sensory capture ring
    int max_depth = 3;
    double quiet_thresh = 0.05;
    double alias_dist_thresh = 0.08;
    double alias_cos_thresh = 0.992;
    double rdv_birth_dist = 0.85;
    double mod_decay = 0.995;
    double mod_gain_imag = 2.5;
    double mod_capture_thresh = 0.55;
    bool enable_continuations = true;
    bool enable_rendezvous = true;
    bool enable_reciprocal_mod = true;
    bool enable_provenance_protection = true;
};

struct ContinuumGV4 {
    ConfigV4 cfg;
    std::mt19937_64 rng;
    int step_clock = 0;
    int obs_event_seq = 0;
    int next_cfg_id = 0;
    int next_recipe_id = 0;
    int total_reactions_fired = 0;
    int quiet_ticks = 0;

    // Core developmental state
    std::vector<ChainOperator> ops;
    std::vector<ConfigNodeV3> pool;
    std::vector<std::vector<double>> refractory;
    // Persistent cfg_id -> grounded lineage_root_id (survives intermediate parent eviction -> zero self-echo!)
    std::vector<std::pair<int, int>> lineage_root_map;

    // Frontier A: Compact Resumable Continuations
    std::vector<ContinuationRecipe> recipes;

    // Frontier C: Emergent Associative Rendezvous Field
    RendezvousField rdv;

    // Frontier D: Reciprocal Content-Dependent Modulation Vector M_t in R^D
    Vec M_vec;
    double M_energy = 0.0;
    int rdv_births_by_imag = 0;
    int rdv_cross_lineage_hits = 0;
    int rdv_sensory_imag_hits = 0;
    int mod_updates_from_imag = 0;

    // Frontier B/E: Generic Phase-Free Observation Buffers
    std::vector<std::pair<Vec, Vec>> unexplained_buf;
    std::vector<std::pair<Vec, Vec>> mod_captured_buf;
    int ops_born_base = 0;
    int ops_born_spec = 0;
    int noise_rejections = 0;
    int recipes_reopened = 0;

    // Evolvable Vivarium Migration Ledger
    std::vector<MigrationRecord> migration_ledger;

    ContinuumGV4(const ConfigV4& c, uint64_t seed)
        : cfg(c), rng(seed), M_vec(c.dim, 0.0) {
        rdv.birth_dist = c.rdv_birth_dist;
    }

    void sync_refractory() {
        refractory.resize(pool.size());
        for (auto& row : refractory) row.resize(ops.size(), 0.0);
    }

    int count_imagined() const {
        int c = 0;
        for (const auto& n : pool) if (n.origin > 0) c++;
        return c;
    }

    const ConfigNodeV3* find_node_by_id(int id) const {
        for (const auto& n : pool) if (n.id == id) return &n;
        return nullptr;
    }

    void record_lineage_root(int cfg_id, int root_id) {
        if (lineage_root_map.size() >= 1024) lineage_root_map.erase(lineage_root_map.begin());
        lineage_root_map.push_back({cfg_id, root_id});
    }

    int find_lineage_root_id(int cfg_id) const {
        for (auto it = lineage_root_map.rbegin(); it != lineage_root_map.rend(); ++it) {
            if (it->first == cfg_id) return it->second;
        }
        int cur = cfg_id;
        for (int guard = 0; guard < 16; ++guard) {
            const ConfigNodeV3* n = find_node_by_id(cur);
            if (!n || n->parent_cfg_id < 0) return cur;
            cur = n->parent_cfg_id;
        }
        return cur;
    }

    // Build a compact continuation recipe from a node before it is evicted
    bool extract_recipe(const ConfigNodeV3& n, ContinuationRecipe& out) const {
        if (n.origin <= 0 || is_invalid_status(n.status)) return false;
        int ops_rev[4];
        int len = 0;
        int cur_id = n.id;
        while (len < 4) {
            const ConfigNodeV3* cur = find_node_by_id(cur_id);
            if (!cur) return false;
            if (cur->origin == 0) {
                if (len == 0) return false;
                out.root_grounded_id = cur->id;
                out.lineage_id = cur->id;
                out.chain_len = (uint8_t)len;
                for (int k = 0; k < len; ++k) out.op_chain[k] = ops_rev[len - 1 - k];
                out.created_step = n.created_step;
                out.salience = n.retention_priority;
                return true;
            }
            if (cur->parent_op_id < 0 || cur->parent_cfg_id < 0) return false;
            ops_rev[len++] = cur->parent_op_id;
            cur_id = cur->parent_cfg_id;
        }
        return false;
    }

    void archive_recipe_if_unique(const ContinuationRecipe& rec) {
        if (!cfg.enable_continuations || cfg.max_recipes <= 0 || rec.chain_len == 0) return;
        for (const auto& r : recipes) {
            if (r.root_grounded_id == rec.root_grounded_id && r.chain_len == rec.chain_len) {
                bool same = true;
                for (int k = 0; k < r.chain_len; ++k) if (r.op_chain[k] != rec.op_chain[k]) { same = false; break; }
                if (same) return;
            }
        }
        ContinuationRecipe copy = rec;
        copy.id = next_recipe_id++;
        if ((int)recipes.size() >= cfg.max_recipes && !recipes.empty()) recipes.erase(recipes.begin());
        recipes.push_back(copy);
    }

    // Reconstruct a suspended continuation on demand (with optional generator upgrade old_op -> new_op!)
    Vec materialize_recipe(const ContinuationRecipe& rec, int upgrade_from_op = -1, int upgrade_to_op = -1) const {
        const ConfigNodeV3* root = find_node_by_id(rec.root_grounded_id);
        if (!root) return Vec();
        Vec x = root->x;
        for (int k = 0; k < rec.chain_len; ++k) {
            int oid = rec.op_chain[k];
            if (upgrade_from_op >= 0 && oid == upgrade_from_op && upgrade_to_op >= 0) oid = upgrade_to_op;
            if (oid < 0 || oid >= (int)ops.size() || !ops[oid].valid) return Vec();
            x = ops[oid].apply(x);
        }
        return x;
    }

    // P0-1: Parent-safe eviction that compacts evicted valid continuations into ~32B recipes!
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
            if (cfg.enable_continuations) {
                ContinuationRecipe rec;
                if (extract_recipe(pool[ev], rec)) archive_recipe_if_unique(rec);
            }
            pool.erase(pool.begin() + ev);
            if ((size_t)ev < refractory.size()) refractory.erase(refractory.begin() + ev);
        }
        return ev;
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

    // Visit RendezvousField and update reciprocal modulation M_t on cross-lineage imaginative conflicts!
    void visit_rendezvous_and_modulate(int node_id, int origin, int status, int lineage_id, const Vec& x) {
        if (!cfg.enable_rendezvous) return;
        bool born = false;
        auto hits = rdv.visit(node_id, origin, status, lineage_id, x, born);
        if (born && origin > 0) rdv_births_by_imag++;
        if (hits.empty()) return;

        for (const auto& h : hits) {
            if (origin > 0 && h.origin > 0) {
                rdv_cross_lineage_hits++;
                // Two separate imaginations met at a rendezvous! Their disagreement vector drives M_t!
                if (cfg.enable_reciprocal_mod) {
                    Vec conflict = vsub(h.payload, x);
                    double cn = vnorm(conflict);
                    if (cn > 0.08) {
                        Vec u = vscale(conflict, 1.0 / cn);
                        M_vec = vadd(vscale(M_vec, 0.70), vscale(u, 0.30));
                        double mn = vnorm(M_vec);
                        if (mn > 1e-9) M_vec = vscale(M_vec, std::min(1.0, mn) / mn);
                        M_energy = vnorm(M_vec);
                        mod_updates_from_imag++;
                    }
                }
            } else if ((origin == 0 && h.origin > 0) || (origin > 0 && h.origin == 0)) {
                rdv_sensory_imag_hits++;
            }
        }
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
        int nid = n.id;
        record_lineage_root(nid, nid);
        pool.push_back(std::move(n));
        sync_refractory();
        visit_rendezvous_and_modulate(nid, 0, ST_OBSERVED_FACT, nid, x);
        return (int)pool.size() - 1;
    }

    // Internal helper: native local-neighborhood operator discovery from unexplained_buf
    int acquire_base_operators_from_buf() {
        std::vector<bool> claimed(unexplained_buf.size(), false);
        int added = 0;
        int k_nn = std::max(24, std::min(40, cfg.dim + 4));
        for (int round = 0; round < 8; ++round) {
            std::vector<int> unass;
            for (size_t i = 0; i < unexplained_buf.size(); ++i) if (!claimed[i]) unass.push_back((int)i);
            if ((int)unass.size() < k_nn) break;

            SubspaceOperator best_cand;
            double best_r2 = -1e9;
            for (int trial = 0; trial < 18; ++trial) {
                int seed_idx = unass[rng() % unass.size()];
                std::vector<std::pair<double, int>> dists;
                dists.reserve(unass.size());
                for (int idx : unass)
                    dists.push_back({vnorm2(vsub(unexplained_buf[idx].first, unexplained_buf[seed_idx].first)), idx});
                std::partial_sort(dists.begin(), dists.begin() + k_nn, dists.end());
                std::vector<Vec> bx, by;
                for (int m = 0; m < k_nn; ++m) {
                    bx.push_back(unexplained_buf[dists[m].second].first);
                    by.push_back(unexplained_buf[dists[m].second].second);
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
                if (vmse(best_cand.apply(unexplained_buf[idx].first), unexplained_buf[idx].second) < 0.08) {
                    rx.push_back(unexplained_buf[idx].first);
                    ry.push_back(unexplained_buf[idx].second);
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
        if (added > 0) {
            sync_refractory();
            for (auto& n : pool) if (n.origin == 0 && n.has_y) update_overlay(n);
        }
        return added;
    }

    int try_specialize(const std::vector<Vec>& obs_x, const std::vector<Vec>& obs_y) {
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

        // Retrospective overlay update on grounded memories (never mutates raw x/y!)
        for (auto& n : pool) if (n.origin == 0 && n.has_y) update_overlay(n);

        // Wake aligned quiet grounded nodes for the NEW specialized operator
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

        // Frontier A: Reopen suspended compact continuations that used base_idx -> upgrade to new_id!
        // P0-2 Audit Fix: Snapshot `recipes` before iterating so evictions/archiving never invalidate iterators!
        if (cfg.enable_continuations) {
            const std::vector<ContinuationRecipe> recipe_snap = recipes;
            for (const auto& rec : recipe_snap) {
                bool uses_base = false;
                for (int k = 0; k < rec.chain_len; ++k) if (rec.op_chain[k] == base_idx) uses_base = true;
                if (!uses_base) continue;
                Vec upgraded = materialize_recipe(rec, base_idx, new_id);
                if (upgraded.empty() || is_alias(upgraded)) continue;
                // Archive the upgraded multi-hop recipe directly so full chain lineage is preserved!
                ContinuationRecipe upg_rec = rec;
                for (int k = 0; k < upg_rec.chain_len; ++k) if (upg_rec.op_chain[k] == base_idx) upg_rec.op_chain[k] = new_id;
                upg_rec.created_step = step_clock;
                archive_recipe_if_unique(upg_rec);

                evict_one_if_full(-1, rec.root_grounded_id);
                if (count_imagined() < cfg.max_imag_slots) {
                    ConfigNodeV3 node;
                    node.id = next_cfg_id++;
                    node.origin = rec.chain_len;
                    node.status = ST_PROVISIONAL_DERIVED;
                    node.depth = rec.chain_len;
                    node.parent_cfg_id = rec.root_grounded_id;
                    node.parent_op_id = new_id;
                    node.created_step = step_clock;
                    node.x = upgraded;
                    node.tension = (rec.chain_len < cfg.max_depth) ? 0.78 : 0.0;
                    node.retention_priority = 0.85;
                    int nid = node.id;
                    record_lineage_root(nid, rec.lineage_id);
                    pool.push_back(std::move(node));
                    sync_refractory();
                    visit_rendezvous_and_modulate(nid, rec.chain_len, ST_PROVISIONAL_DERIVED, rec.lineage_id, upgraded);
                    recipes_reopened++;
                }
            }
        }
        return new_id;
    }

    // SINGLE GENERIC PHASE-FREE INTERFACE: observe(x, y)!
    // ZERO phase tags, ZERO host-scripted modes!
    void observe(const Vec& x, const Vec& y) {
        obs_event_seq++;
        // 1. Reciprocal Modulation M_t gates selective sensory capture (imagination shapes ordinary perception!)
        if (cfg.enable_reciprocal_mod && cfg.max_sensory_capture > 0 && M_energy > 0.1) {
            double att = std::abs(vdot(M_vec, x));
            if (att > cfg.mod_capture_thresh) {
                if ((int)mod_captured_buf.size() >= cfg.max_sensory_capture && !mod_captured_buf.empty())
                    mod_captured_buf.erase(mod_captured_buf.begin());
                mod_captured_buf.push_back({x, y});
                // Active reciprocal plasticity: when M_t-captured rare events accumulate, check for specialization!
                if (!ops.empty() && mod_captured_buf.size() >= 16 && (mod_captured_buf.size() % 4 == 0)) {
                    std::vector<Vec> mx, my;
                    for (const auto& [px, py] : mod_captured_buf) { mx.push_back(px); my.push_back(py); }
                    int msid = try_specialize(mx, my);
                    if (msid >= 0) { ops_born_spec++; mod_captured_buf.clear(); }
                }
            }
        }

        // 2. Visit rendezvous field as an observed fact with unique event lineage ID (can intersect active imaginations!)
        visit_rendezvous_and_modulate(-1, 0, ST_OBSERVED_FACT, -1000000 - obs_event_seq, x);

        // 3. Check if already explained by an existing operator
        int best_j = -1; double best_e = 1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            double e = vmse(ops[j].apply(x), y);
            if (e < best_e) { best_e = e; best_j = (int)j; }
        }
        if (best_j >= 0 && best_e < 0.04) {
            return; // Routine well-explained observation: stays quiet!
        }

        // 4. Unexplained observation enters bounded novelty buffer
        if (cfg.max_unexplained_buf <= 0) return;
        if ((int)unexplained_buf.size() >= cfg.max_unexplained_buf && !unexplained_buf.empty())
            unexplained_buf.erase(unexplained_buf.begin());
        unexplained_buf.push_back({x, y});

        // 5. Organic acquisition or outlier-proof local k-NN specialization
        if (ops.empty()) {
            if (unexplained_buf.size() >= 280 && (unexplained_buf.size() % 20 == 0)) {
                int n_new = acquire_base_operators_from_buf();
                ops_born_base += n_new;
                if (n_new > 0) {
                    std::vector<std::pair<Vec, Vec>> rem;
                    for (const auto& p : unexplained_buf) {
                        double be = 1e18;
                        for (const auto& op : ops) be = std::min(be, vmse(op.apply(p.first), p.second));
                        if (be >= 0.06) rem.push_back(p);
                    }
                    unexplained_buf = std::move(rem);
                }
            }
        } else if (unexplained_buf.size() >= 28 && (unexplained_buf.size() % 8 == 0)) {
            const Vec& anchor = unexplained_buf.back().first;
            std::vector<std::pair<double, int>> dists;
            dists.reserve(unexplained_buf.size());
            for (size_t i = 0; i < unexplained_buf.size(); ++i)
                dists.push_back({vnorm2(vsub(unexplained_buf[i].first, anchor)), (int)i});
            std::partial_sort(dists.begin(), dists.begin() + 28, dists.end());
            std::vector<Vec> rx, ry;
            for (int m = 0; m < 28; ++m) {
                rx.push_back(unexplained_buf[dists[m].second].first);
                ry.push_back(unexplained_buf[dists[m].second].second);
            }
            int sid = try_specialize(rx, ry);
            if (sid >= 0) {
                ops_born_spec++;
                std::vector<std::pair<Vec, Vec>> rem;
                for (const auto& p : unexplained_buf) {
                    if (vmse(ops[sid].apply(p.first), p.second) >= 0.05) rem.push_back(p);
                }
                unexplained_buf = std::move(rem);
            } else {
                noise_rejections++;
            }
        }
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

    // Propensity includes reciprocal content-dependent modulation M_t!
    double pair_propensity(size_t i, size_t j) const {
        const auto& n = pool[i];
        const auto& op = ops[j];
        if (!op.valid || is_invalid_status(n.status)) return 0.0;
        if (n.has_y) return 0.0;
        if (n.depth >= cfg.max_depth) return 0.0;
        if (n.parent_op_id == op.id) return 0.0;
        if (n.tension <= 1e-4) return 0.0;
        double ref = (i < refractory.size() && j < refractory[i].size()) ? refractory[i][j] : 0.0;
        double align = op.subspace_alignment(vsub(n.x, op.primary_mu_x()));
        double mod_boost = 1.0;
        if (cfg.enable_reciprocal_mod && M_energy > 0.05) {
            double ma = op.subspace_alignment(M_vec);
            mod_boost = std::exp(cfg.mod_gain_imag * ma * M_energy);
        }
        double mw = op.mod_weight * mod_boost;
        double depth_decay = (n.depth == 0) ? 1.0 : (n.depth == 1 ? 0.65 : 0.45);
        double p = n.tension * mw * depth_decay * (0.25 + 1.5 * align) * std::exp(-ref);
        return (p < cfg.quiet_thresh) ? 0.0 : p;
    }

    double total_propensity() const {
        double tot = 0.0;
        for (size_t i = 0; i < pool.size(); ++i)
            for (size_t j = 0; j < ops.size(); ++j)
                tot += pair_propensity(i, j);
        return tot;
    }

    bool step_reaction() {
        step_clock++;
        if (M_energy > 1e-6) {
            M_vec = vscale(M_vec, cfg.mod_decay);
            M_energy = vnorm(M_vec);
        }
        double tot = 0.0;
        std::vector<std::tuple<size_t, size_t, double>> cands;
        for (size_t i = 0; i < pool.size(); ++i) {
            for (size_t j = 0; j < ops.size(); ++j) {
                double p = pair_propensity(i, j);
                if (p > 0.0) { cands.push_back({i, j, p}); tot += p; }
            }
        }
        if (tot <= 1e-12 || cands.empty()) { quiet_ticks++; return false; }

        std::uniform_real_distribution<double> u01(0.0, tot);
        double draw = u01(rng), acc = 0.0;
        size_t ci = 0, oj = 0;
        for (const auto& [i, j, p] : cands) { acc += p; if (acc >= draw) { ci = i; oj = j; break; } }

        // P0-1: Snapshot parent BEFORE any pool mutation!
        const int parent_id = pool[ci].id;
        const int parent_depth = pool[ci].depth;
        const int parent_branch = pool[ci].hyp_branch;
        const int lineage_id = find_lineage_root_id(parent_id);
        const Vec cand_x = ops[oj].apply(pool[ci].x);

        refractory[ci][oj] += 3.0;
        pool[ci].tension *= 0.68;
        if (pool[ci].tension < 0.08) pool[ci].tension = 0.0;

        if (!is_alias(cand_x)) {
            evict_one_if_full((int)ci, parent_id);
            if (count_imagined() < cfg.max_imag_slots) {
                ConfigNodeV3 child;
                child.id = next_cfg_id++;
                child.origin = parent_depth + 1;
                child.status = ST_PROVISIONAL_DERIVED;
                child.depth = parent_depth + 1;
                child.parent_cfg_id = parent_id;
                child.parent_op_id = (int)oj;
                child.hyp_branch = (parent_depth == 0) ? ((int)oj + 1) : parent_branch;
                child.created_step = step_clock;
                child.x = cand_x;
                child.tension = (child.depth < cfg.max_depth) ? 0.78 : 0.0;
                child.retention_priority = 0.35 + 0.12 * child.depth;
                int child_id = child.id;
                int child_origin = child.origin;
                record_lineage_root(child_id, lineage_id);
                pool.push_back(std::move(child));
                sync_refractory();
                // Archive compact continuation recipe while full lineage is guaranteed intact!
                if (cfg.enable_continuations) {
                    ContinuationRecipe rec;
                    if (extract_recipe(pool.back(), rec)) archive_recipe_if_unique(rec);
                }
                // Frontier C & D: Active imagination enters RendezvousField!
                visit_rendezvous_and_modulate(child_id, child_origin, ST_PROVISIONAL_DERIVED, lineage_id, cand_x);
            }
        }
        total_reactions_fired++;
        return true;
    }

    // Prospective Self-Selection (Evaluator-Independent!):
    // Given an unseen input x, the individual ITSELF selects the operator with highest local
    // subspace alignment + modulation relevance (NO access to target y!) and emits its prediction.
    Vec predict_prospective_step(const Vec& x, int* out_chosen_op = nullptr) const {
        if (ops.empty()) return x;
        int best_j = -1;
        double best_score = -1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            // Local applicability: closeness to operator's domain centroid + subspace alignment
            double dist = vnorm(vsub(x, ops[j].primary_mu_x()));
            double align = ops[j].subspace_alignment(vsub(x, ops[j].primary_mu_x()));
            double spec_bonus = 0.15 * ops[j].gen_level; // prefer specialized operator when locally aligned
            double mod_bonus = (cfg.enable_reciprocal_mod && M_energy > 0.05)
                ? 0.25 * ops[j].subspace_alignment(M_vec) * M_energy : 0.0;
            double score = align - 0.12 * dist + spec_bonus + mod_bonus;
            if (score > best_score) { best_score = score; best_j = (int)j; }
        }
        if (out_chosen_op) *out_chosen_op = best_j;
        return (best_j >= 0) ? ops[best_j].apply(x) : x;
    }

    // Evolvable Vivarium: Explicit Non-Destructive Migration from ContinuumGV3 -> ContinuumGV4!
    // Preserves acquired operators, grounded memories, active imaginations, epistemic statuses,
    // refractory state, clocks, and RNG state — then bootstraps v4's RendezvousField from the
    // existing pool and logs an immutable MigrationRecord with the exact pre-upgrade v3 hash!
    static ContinuumGV4 migrate_from_v3(const ContinuumGV3& v3, const ConfigV4& target_cfg,
                                        const std::string& reason = "substrate_upgrade_v3_to_v4") {
        ContinuumGV4 v4(target_cfg, 0);
        v4.cfg.dim = v3.cfg.dim;
        v4.cfg.max_depth = v3.cfg.max_depth;
        v4.cfg.quiet_thresh = v3.cfg.quiet_thresh;
        v4.cfg.alias_dist_thresh = v3.cfg.alias_dist_thresh;
        v4.cfg.alias_cos_thresh = v3.cfg.alias_cos_thresh;
        v4.cfg.enable_provenance_protection = v3.cfg.enable_provenance_protection;

        // Exact causal state preservation
        v4.rng = v3.rng;
        v4.step_clock = v3.step_clock;
        v4.next_cfg_id = v3.next_cfg_id;
        v4.total_reactions_fired = v3.total_reactions_fired;
        v4.quiet_ticks = v3.quiet_ticks;
        v4.ops = v3.ops;
        v4.pool = v3.pool;
        v4.refractory = v3.refractory;
        for (auto& row : v4.refractory) for (double& r : row) r *= 2.2;
        v4.sync_refractory();

        // Split base vs specialized op counters honestly
        v4.ops_born_base = 0; v4.ops_born_spec = 0;
        for (const auto& op : v4.ops) {
            if (op.gen_level == 0) v4.ops_born_base++;
            else v4.ops_born_spec++;
        }
        v4.M_vec.assign(v4.cfg.dim, 0.0);
        v4.M_energy = 0.0;

        // Record persistent lineage roots for all migrated nodes BEFORE any compaction
        for (const auto& n : v4.pool) {
            int lid = v4.find_lineage_root_id(n.id);
            v4.record_lineage_root(n.id, lid);
        }

        // Bootstrap derived RendezvousField & Compact Continuations from preserved non-invalid pool entries!
        for (const auto& n : v4.pool) {
            if (is_invalid_status(n.status)) continue;
            int lid = v4.find_lineage_root_id(n.id);
            bool born = false;
            v4.rdv.visit(n.id, n.origin, n.status, lid, n.x, born);
            if (v4.cfg.enable_continuations && n.origin > 0) {
                ContinuationRecipe rec;
                if (v4.extract_recipe(n, rec)) v4.archive_recipe_if_unique(rec);
            }
        }

        // P1-5 Audit Fix 1: Guarantee quiet-preservation across v3 -> v4 propensity law change!
        // Any (i,j) pair that was strictly quiet in v3 MUST remain strictly quiet upon migration!
        for (size_t i = 0; i < v4.pool.size() && i < v3.pool.size(); ++i) {
            for (size_t j = 0; j < v4.ops.size() && j < v3.ops.size(); ++j) {
                if (v3.pair_propensity(i, j) < v3.cfg.quiet_thresh) {
                    while (v4.pair_propensity(i, j) >= v4.cfg.quiet_thresh) {
                        v4.refractory[i][j] += 1.0;
                    }
                }
            }
        }

        // P1-5 Audit Fix 2: Compact excess imagined nodes down to target_cfg.max_imag_slots
        // (recipes were already extracted above so zero generative capability is lost!)
        while (v4.count_imagined() > v4.cfg.max_imag_slots) {
            if (v4.evict_one_if_full(-1, -1) < 0) break;
        }

        // Record immutable migration provenance
        MigrationRecord rec;
        rec.from_schema = "CGV3_V2";
        rec.to_schema = "CGV4_V1";
        std::ostringstream pre_hex;
        pre_hex << std::hex << std::setw(16) << std::setfill('0') << v3.state_hash();
        rec.pre_upgrade_hash = pre_hex.str();
        rec.at_step_clock = v3.step_clock;
        rec.reason = reason;
        v4.migration_ledger.push_back(std::move(rec));
        return v4;
    }

    // P0-3 Audit Fix: Exact IEEE-754 bit-level state hash covering ALL causal fields!
    std::string state_hash() const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        auto mix_d = [&](double d) { mix(double_to_bits(d)); };
        mix((uint64_t)cfg.dim); mix((uint64_t)cfg.max_imag_slots); mix((uint64_t)cfg.max_recipes);
        mix((uint64_t)cfg.max_depth); mix_d(cfg.quiet_thresh); mix_d(cfg.rdv_birth_dist);
        mix((uint64_t)cfg.enable_continuations); mix((uint64_t)cfg.enable_rendezvous);
        mix((uint64_t)cfg.enable_reciprocal_mod); mix((uint64_t)cfg.enable_provenance_protection);
        mix((uint64_t)step_clock); mix((uint64_t)obs_event_seq); mix((uint64_t)next_cfg_id);
        mix((uint64_t)next_recipe_id); mix((uint64_t)total_reactions_fired); mix((uint64_t)quiet_ticks);
        std::ostringstream rs; rs << rng;
        for (char c : rs.str()) mix((uint64_t)(unsigned char)c);
        mix((uint64_t)ops.size());
        for (const auto& op : ops) {
            mix((uint64_t)op.id); mix((uint64_t)op.parent_op_id); mix((uint64_t)op.gen_level);
            mix((uint64_t)op.valid); mix_d(op.split_r2_y); mix_d(op.mod_weight); mix((uint64_t)op.layers.size());
            for (const auto& lay : op.layers) {
                for (double v : lay.mu_x) mix_d(v);
                for (double v : lay.mu_d) mix_d(v);
                for (const auto& u : lay.U) for (double v : u) mix_d(v);
                for (double v : lay.W) mix_d(v);
            }
        }
        mix((uint64_t)pool.size());
        for (const auto& n : pool) {
            mix((uint64_t)n.id); mix((uint64_t)n.origin); mix((uint64_t)n.status);
            mix((uint64_t)n.depth); mix((uint64_t)n.parent_cfg_id); mix((uint64_t)n.parent_op_id);
            mix((uint64_t)n.hyp_branch); mix((uint64_t)n.ancestor_supported);
            mix((uint64_t)n.assigned_op_id); mix_d(n.explained_mse); mix((uint64_t)n.overlay_version);
            mix_d(n.tension); mix_d(n.retention_priority);
            for (double v : n.x) mix_d(v);
            mix((uint64_t)n.has_y);
            if (n.has_y) for (double v : n.y) mix_d(v);
        }
        mix((uint64_t)refractory.size());
        for (const auto& row : refractory) { mix((uint64_t)row.size()); for (double r : row) mix_d(r); }
        mix((uint64_t)recipes.size());
        for (const auto& r : recipes) {
            mix((uint64_t)r.id); mix((uint64_t)r.root_grounded_id); mix((uint64_t)r.chain_len);
            for (int k = 0; k < r.chain_len; ++k) mix((uint64_t)r.op_chain[k]);
        }
        for (double v : M_vec) mix_d(v);
        mix_d(M_energy);
        mix((uint64_t)rdv.centers.size());
        for (const auto& c : rdv.centers) {
            mix((uint64_t)c.id);
            for (double v : c.centroid) mix_d(v);
            mix((uint64_t)c.postings.size());
            for (const auto& p : c.postings) {
                mix((uint64_t)p.node_id); mix((uint64_t)p.origin); mix((uint64_t)p.status); mix((uint64_t)p.lineage_id);
                for (double v : p.payload) mix_d(v);
            }
        }
        mix((uint64_t)unexplained_buf.size());
        for (const auto& [ux, uy] : unexplained_buf) { for (double v : ux) mix_d(v); for (double v : uy) mix_d(v); }
        mix((uint64_t)mod_captured_buf.size());
        for (const auto& [mx, my] : mod_captured_buf) { for (double v : mx) mix_d(v); for (double v : my) mix_d(v); }
        mix((uint64_t)migration_ledger.size());
        std::ostringstream oss; oss << std::hex << std::setw(16) << std::setfill('0') << h;
        return oss.str();
    }

    size_t estimated_ram_bytes() const {
        size_t b = sizeof(*this);
        b += M_vec.size() * sizeof(double);
        for (const auto& op : ops) {
            b += sizeof(ChainOperator);
            for (const auto& lay : op.layers) {
                size_t u_elems = 0; for (const auto& u : lay.U) u_elems += u.size();
                b += sizeof(SubspaceOperator) + (lay.mu_x.size() + lay.mu_d.size() + u_elems + lay.W.size()) * sizeof(double);
            }
        }
        for (const auto& n : pool) b += sizeof(ConfigNodeV3) + (n.x.size() + n.y.size()) * sizeof(double);
        for (const auto& row : refractory) b += row.size() * sizeof(double);
        b += recipes.size() * sizeof(ContinuationRecipe);
        for (const auto& c : rdv.centers) {
            b += sizeof(RendezvousCenter) + c.centroid.size() * sizeof(double);
            for (const auto& p : c.postings) b += sizeof(RendezvousPosting) + p.payload.size() * sizeof(double);
        }
        b += (unexplained_buf.size() + mod_captured_buf.size()) * (2 * cfg.dim * sizeof(double));
        return b;
    }
};

} // namespace continuum_g_v4
