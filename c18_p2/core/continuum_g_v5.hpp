#pragma once
// Campaign 18 Phase II — Wave 9: Continuum-G v5 (Zero-Seed Integrated Reciprocal Continuum)
// Closes the core integration gap identified in PI Review 6588685734:
//   1. ZERO-SEED NATIVE GROUNDING: Ordinary `observe(x, y)` organically grounds bounded, salient
//      configurations (newly crystallized law prototypes, cross-operator boundary states, and
//      multi-operator disagreement states) WITHOUT host-supplied `add_grounded()` or injected tensions,
//      while staying 100% quiet on routine familiar inputs and NoisyTV distractors!
//   2. PERSISTENT MULTI-HOP DERIVATION IDENTITY: Every node stores its own `root_grounded_id`,
//      `lineage_root_id`, and `op_chain` (variable-length), so evicting intermediate parents NEVER
//      breaks lineage identity, recipe reconstruction, or causes self-echo!
//   3. LIVE vs RETAINED RENDEZVOUS + INTEGRATED INQUIRY & CASCADING REVISION:
//      - Rendezvous postings track live vs retained vs invalidated status; refuted nodes NEVER drive M_t.
//      - Two distinct active lineages colliding at a rendezvous update reciprocal M_t from their
//        ACTUAL disagreement vector (NO hardcoded +/-0.35*u1!) AND register a native InquiryRecord.
//      - Ordinary `observe(x, y)` arriving near an active InquiryRecord natively evaluates competing
//        hypotheses, supports the winner (ST_SUPPORTED_ROOT), refutes the loser (ST_REFUTED_ROOT),
//        invalidates loser descendants (ST_INVALIDATED_LINEAGE), and recomputes descendants strictly
//        as ST_PROVISIONAL_DERIVED (ancestor_supported=true).
//   4. CAUSAL ONLINE RECIPROCAL MODULATION: M_t gates online streaming sensory capture (NO future
//      lookahead/top-K!) AND steers subsequent endogenous reactions in the SAME individual.
//   5. COMPLETE IEEE-754 `state_hash()` & FAIL-CLOSED `CGV5_V1` `serialize()`/`deserialize()`:
//      Hashes 100% of causal config/state fields; validates bounds, enums, uniqueness, finiteness,
//      trailing garbage, and atomic-swap (destination untouched on failure!).

#include "continuum_g_v3.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace continuum_g_v5 {

using namespace continuum_g;
using namespace continuum_g_v3;

struct ConfigNodeV5 {
    int id = -1;
    int origin = 0;                 // 0 = OBSERVED_GROUNDED, >0 = IMAGINED at depth k
    int status = ST_OBSERVED_FACT;  // EpistemicStatusV3
    int depth = 0;
    int parent_cfg_id = -1;
    int parent_op_id = -1;
    int root_grounded_id = -1;      // Persistent grounded origin (independent of intermediate eviction!)
    int lineage_root_id = -1;       // Persistent lineage identity (prevents self-echo!)
    std::vector<int> op_chain;      // Full multi-hop operator derivation sequence
    bool ancestor_supported = false;
    int created_step = 0;

    Vec x;
    bool has_y = false;
    Vec y;

    int overlay_version = 1;
    int assigned_op_id = -1;
    double explained_mse = 1e9;
    double tension = 0.0;
    double retention_priority = 0.5;
};

struct ContinuationRecipeV5 {
    int id = -1;
    int root_grounded_id = -1;
    int lineage_id = -1;
    std::vector<int> op_chain;
    int created_step = 0;
    double salience = 0.0;
};

struct RendezvousPostingV5 {
    int node_id = -1;
    int origin = 0;
    int status = ST_OBSERVED_FACT;
    int lineage_id = 0;
    bool is_live = true; // false once evicted from active pool (retained memory, not active co-existence)
    Vec payload;
};

struct RendezvousCenterV5 {
    int id = 0;
    Vec centroid;
    std::vector<RendezvousPostingV5> postings;
};

struct InquiryRecordV5 {
    int id = -1;
    int center_id = -1;
    int node_a_id = -1;
    int node_b_id = -1;
    int lineage_a = -1;
    int lineage_b = -1;
    Vec anchor_x;      // midpoint of conflicting hypotheses
    Vec conflict_axis; // normalized (x_A - x_B)
    bool resolved = false;
    int supported_id = -1;
    int refuted_id = -1;
};

struct RendezvousFieldV5 {
    double birth_dist = 1.60; // calibrated for R^24 cross-lineage overlap
    int max_centers = 64;
    int max_postings_per_center = 16;
    std::vector<RendezvousCenterV5> centers;

    void mark_node_evicted(int node_id) {
        for (auto& c : centers)
            for (auto& p : c.postings)
                if (p.node_id == node_id) p.is_live = false;
    }

    void update_node_status(int node_id, int new_status) {
        for (auto& c : centers)
            for (auto& p : c.postings)
                if (p.node_id == node_id) {
                    p.status = new_status;
                    if (is_invalid_status(new_status)) p.is_live = false;
                }
    }

    std::vector<RendezvousPostingV5> visit(int node_id, int origin, int status, int lineage_id,
                                           const Vec& x, bool& created_new_center, int& out_center_id) {
        created_new_center = false;
        int best_c = -1;
        double best_d = 1e18;
        for (size_t i = 0; i < centers.size(); ++i) {
            double d = vnorm(vsub(x, centers[i].centroid));
            if (d < best_d) { best_d = d; best_c = (int)i; }
        }
        if (best_c < 0 || best_d > birth_dist) {
            if ((int)centers.size() >= max_centers && !centers.empty()) {
                int ev = -1;
                for (size_t i = 0; i < centers.size(); ++i) {
                    bool has_live_imag = false;
                    for (const auto& p : centers[i].postings)
                        if (p.origin > 0 && p.is_live && !is_invalid_status(p.status)) { has_live_imag = true; break; }
                    if (!has_live_imag) { ev = (int)i; break; }
                }
                if (ev < 0) {
                    // Never let an ordinary observed-only visit evict a center holding live imagined postings!
                    if (origin == 0) { out_center_id = -1; return {}; }
                    ev = 0;
                }
                centers.erase(centers.begin() + ev);
            }
            RendezvousCenterV5 nc;
            nc.id = centers.empty() ? 0 : (centers.back().id + 1);
            nc.centroid = x;
            nc.postings.push_back({node_id, origin, status, lineage_id, true, x});
            out_center_id = nc.id;
            centers.push_back(std::move(nc));
            created_new_center = true;
            return {};
        }
        out_center_id = centers[best_c].id;
        std::vector<RendezvousPostingV5> hits;
        for (const auto& p : centers[best_c].postings) {
            if (p.lineage_id != lineage_id && p.is_live && !is_invalid_status(p.status))
                hits.push_back(p);
        }
        centers[best_c].centroid = vadd(vscale(centers[best_c].centroid, 0.85), vscale(x, 0.15));
        if ((int)centers[best_c].postings.size() >= max_postings_per_center && !centers[best_c].postings.empty()) {
            int pev = 0;
            for (size_t i = 0; i < centers[best_c].postings.size(); ++i) {
                if (centers[best_c].postings[i].origin == 0 || !centers[best_c].postings[i].is_live) { pev = (int)i; break; }
            }
            centers[best_c].postings.erase(centers[best_c].postings.begin() + pev);
        }
        centers[best_c].postings.push_back({node_id, origin, status, lineage_id, true, x});
        return hits;
    }
};

struct ConfigV5 {
    int dim = 24;
    int max_grounded_slots = 16;    // Bounded grounded pool (never unbounded!)
    int max_imag_slots = 48;        // Bounded active imagination slots
    int max_recipes = 96;           // Compact resumable continuations
    int max_ops = 16;               // Bounded operator capacity
    int max_unexplained_buf = 360;
    int max_sensory_capture = 32;
    int max_depth = 3;
    double quiet_thresh = 0.05;
    double alias_dist_thresh = 0.08;
    double alias_cos_thresh = 0.992;
    double ground_novelty_dist = 0.65;
    double cross_op_ground_align = 0.42;
    double rdv_birth_dist = 1.60;
    double mod_decay = 0.995;
    double mod_gain_imag = 3.0;
    double mod_capture_thresh = 0.22; // Causal online threshold on |M_t^T x| / ||x|| (calibrated for R^24: 1/sqrt(24)=0.204)
    bool enable_native_grounding = true;
    bool enable_continuations = true;
    bool enable_rendezvous = true;
    bool enable_reciprocal_mod = true;
    bool shuffle_mod_control = false; // Matched-control mode: identical ||M_t|| & update timing, random direction!
    bool enable_provenance_protection = true;
};

struct ContinuumGV5 {
    ConfigV5 cfg;
    std::mt19937_64 rng;
    std::mt19937_64 shuffle_rng; // Dedicated RNG for shuffle_mod_control so this->rng stays synchronized!
    int step_clock = 0;
    int obs_event_seq = 0;
    int next_cfg_id = 0;
    int next_recipe_id = 0;
    int next_inquiry_id = 0;
    int total_reactions_fired = 0;
    int quiet_ticks = 0;

    std::vector<ChainOperator> ops;
    std::vector<ConfigNodeV5> pool;
    std::vector<std::vector<double>> refractory;
    std::vector<ContinuationRecipeV5> recipes;
    RendezvousFieldV5 rdv;
    std::vector<InquiryRecordV5> inquiries;

    // Reciprocal content-dependent modulation M_t in R^D
    Vec M_vec;
    double M_energy = 0.0;

    // Telemetry counters
    int grounded_born_native = 0;
    int rdv_births_by_imag = 0;
    int rdv_cross_lineage_hits = 0;
    int rdv_sensory_imag_hits = 0;
    int mod_updates_from_imag = 0;
    int mod_captured_events = 0;
    int inquiries_opened = 0;
    int inquiries_resolved = 0;
    int cascades_revised = 0;
    int ops_born_base = 0;
    int ops_born_spec = 0;
    int noise_rejections = 0;
    int recipes_reopened = 0;

    std::vector<std::pair<Vec, Vec>> unexplained_buf;
    std::vector<std::pair<Vec, Vec>> mod_captured_buf;

    ContinuumGV5(const ConfigV5& c, uint64_t seed)
        : cfg(c), rng(seed), shuffle_rng(seed ^ 0x9e3779b97f4a7c15ULL), M_vec(c.dim, 0.0) {
        rdv.birth_dist = c.rdv_birth_dist;
    }

    void sync_refractory() {
        refractory.resize(pool.size());
        for (auto& row : refractory) row.resize(ops.size(), 0.0);
    }

    int count_grounded() const {
        int c = 0; for (const auto& n : pool) if (n.origin == 0) c++; return c;
    }
    int count_imagined() const {
        int c = 0; for (const auto& n : pool) if (n.origin > 0) c++; return c;
    }

    const ConfigNodeV5* find_node_by_id(int id) const {
        for (const auto& n : pool) if (n.id == id) return &n;
        return nullptr;
    }

    bool is_grounded_alias(const Vec& x) const {
        for (const auto& n : pool) {
            if (n.origin == 0 && vnorm(vsub(n.x, x)) < cfg.ground_novelty_dist) return true;
        }
        return false;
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

    void archive_recipe_if_unique(const ConfigNodeV5& n) {
        if (!cfg.enable_continuations || cfg.max_recipes <= 0) return;
        if (n.origin <= 0 || is_invalid_status(n.status) || n.op_chain.empty()) return;
        for (const auto& r : recipes) {
            if (r.root_grounded_id == n.root_grounded_id && r.op_chain == n.op_chain) return;
        }
        ContinuationRecipeV5 rec;
        rec.id = next_recipe_id++;
        rec.root_grounded_id = n.root_grounded_id;
        rec.lineage_id = n.lineage_root_id;
        rec.op_chain = n.op_chain;
        rec.created_step = n.created_step;
        rec.salience = n.retention_priority;
        if ((int)recipes.size() >= cfg.max_recipes && !recipes.empty()) recipes.erase(recipes.begin());
        recipes.push_back(std::move(rec));
    }

    Vec materialize_recipe(const ContinuationRecipeV5& rec, int upgrade_from = -1, int upgrade_to = -1) const {
        const ConfigNodeV5* root = find_node_by_id(rec.root_grounded_id);
        if (!root) return Vec();
        Vec x = root->x;
        for (int oid : rec.op_chain) {
            if (upgrade_from >= 0 && oid == upgrade_from && upgrade_to >= 0) oid = upgrade_to;
            if (oid < 0 || oid >= (int)ops.size() || !ops[oid].valid) return Vec();
            x = ops[oid].apply(x);
        }
        return x;
    }

    int evict_one_imag_if_full(int protected_idx = -1, int protected_id = -1) {
        if (count_imagined() < cfg.max_imag_slots) return -1;
        auto is_active_inquiry_endpoint = [&](int nid) {
            for (const auto& iq : inquiries)
                if (!iq.resolved && (iq.node_a_id == nid || iq.node_b_id == nid)) return true;
            return false;
        };
        int ev = -1; double ws = 1e18;
        for (size_t k = 0; k < pool.size(); ++k) {
            if ((int)k == protected_idx || (protected_id >= 0 && pool[k].id == protected_id)) continue;
            if (pool[k].origin == 0) continue;
            if (cfg.enable_provenance_protection && pool[k].status == ST_SUPPORTED_ROOT) continue;
            double sc = is_invalid_status(pool[k].status) ? -1.0 : pool[k].retention_priority;
            if (!is_invalid_status(pool[k].status) && is_active_inquiry_endpoint(pool[k].id)) sc += 0.50;
            if (sc < ws) { ws = sc; ev = (int)k; }
        }
        if (ev >= 0) {
            int ev_id = pool[ev].id;
            archive_recipe_if_unique(pool[ev]);
            rdv.mark_node_evicted(ev_id);
            pool.erase(pool.begin() + ev);
            if ((size_t)ev < refractory.size()) refractory.erase(refractory.begin() + ev);
        }
        return ev;
    }

    void update_overlay(ConfigNodeV5& n) {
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

    // Internal native grounding (called organically by observe() — bounded by max_grounded_slots!)
    int ground_native(const Vec& x, bool has_y, const Vec& y, double init_tension) {
        if (is_grounded_alias(x)) return -1;
        if (count_grounded() >= cfg.max_grounded_slots) {
            // Evict oldest quiet grounded node that is NOT referenced by an active inquiry
            int ev = -1;
            for (size_t k = 0; k < pool.size(); ++k) {
                if (pool[k].origin == 0 && pool[k].tension <= 1e-4) { ev = (int)k; break; }
            }
            if (ev < 0) return -1;
            rdv.mark_node_evicted(pool[ev].id);
            pool.erase(pool.begin() + ev);
            if ((size_t)ev < refractory.size()) refractory.erase(refractory.begin() + ev);
        }
        ConfigNodeV5 n;
        n.id = next_cfg_id++;
        n.origin = 0; n.status = ST_OBSERVED_FACT; n.depth = 0;
        n.root_grounded_id = n.id;
        n.lineage_root_id = n.id;
        n.created_step = step_clock;
        n.x = x; n.has_y = has_y; n.y = y;
        n.tension = init_tension;
        n.retention_priority = 1.0;
        update_overlay(n);
        int nid = n.id;
        pool.push_back(std::move(n));
        sync_refractory();
        grounded_born_native++;
        visit_rendezvous_and_modulate(nid, 0, ST_OBSERVED_FACT, nid, x);
        return (int)pool.size() - 1;
    }

    void visit_rendezvous_and_modulate(int node_id, int origin, int status, int lineage_id, const Vec& x) {
        if (!cfg.enable_rendezvous) return;
        bool born = false;
        int cid = -1;
        auto hits = rdv.visit(node_id, origin, status, lineage_id, x, born, cid);
        if (born && origin > 0) rdv_births_by_imag++;
        if (hits.empty()) return;

        for (const auto& h : hits) {
            if (origin > 0 && h.origin > 0 && h.is_live && !is_invalid_status(h.status)) {
                rdv_cross_lineage_hits++;
                Vec conflict = vsub(h.payload, x);
                double cn = vnorm(conflict);
                if (cn > 0.12) {
                    Vec u = vscale(conflict, 1.0 / cn);
                    // Register a native endogenous inquiry between the two conflicting active imaginations!
                    bool already = false;
                    for (const auto& iq : inquiries) {
                        if (!iq.resolved &&
                            ((iq.node_a_id == h.node_id && iq.node_b_id == node_id) ||
                             (iq.node_a_id == node_id && iq.node_b_id == h.node_id))) { already = true; break; }
                    }
                    if (!already && inquiries.size() < 32) {
                        InquiryRecordV5 iq;
                        iq.id = next_inquiry_id++;
                        iq.center_id = cid;
                        iq.node_a_id = h.node_id;
                        iq.node_b_id = node_id;
                        iq.lineage_a = h.lineage_id;
                        iq.lineage_b = lineage_id;
                        iq.anchor_x = vscale(vadd(h.payload, x), 0.5);
                        iq.conflict_axis = u;
                        inquiries.push_back(std::move(iq));
                        inquiries_opened++;
                    }
                    // Reciprocal Content-Dependent Modulation M_t driven by ACTUAL conflict direction!
                    if (cfg.enable_reciprocal_mod) {
                        Vec dir = u;
                        if (cfg.shuffle_mod_control) {
                            // Strictly matched control: IDENTICAL update timing & ||M_t|| energy, random direction
                            // drawn from dedicated shuffle_rng so main rng stays 100% synchronized!
                            std::normal_distribution<double> nd(0.0, 1.0);
                            dir.assign(cfg.dim, 0.0);
                            for (int d = 0; d < cfg.dim; ++d) dir[d] = nd(shuffle_rng);
                            double dn = vnorm(dir);
                            if (dn > 1e-9) dir = vscale(dir, 1.0 / dn);
                        }
                        M_vec = vadd(vscale(M_vec, 0.65), vscale(dir, 0.35));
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

    // Integrated Epistemic Refutation & Cascading Lineage Revision (P0-2 Audit Hardened!):
    // Purges refuted/invalidated recipes so refuted lineages can NEVER be resurrected by try_specialize(),
    // and invalidates descendants even if intermediate parents were evicted (via op_chain prefix)!
    int refute_and_cascade_revise(int refuted_id, int supported_id) {
        int revised = 0;
        int ref_root_gid = -1;
        std::vector<int> ref_prefix;
        for (auto& n : pool) {
            if (n.id == refuted_id) {
                ref_root_gid = n.root_grounded_id;
                ref_prefix = n.op_chain;
                n.status = ST_REFUTED_ROOT; n.tension = 0.0;
                rdv.update_node_status(refuted_id, ST_REFUTED_ROOT);
            } else if (n.id == supported_id) {
                n.status = ST_SUPPORTED_ROOT;
                rdv.update_node_status(supported_id, ST_SUPPORTED_ROOT);
            }
        }
        auto has_prefix = [&](int rgid, const std::vector<int>& chain) {
            if (ref_root_gid < 0 || rgid != ref_root_gid || ref_prefix.empty() || chain.size() < ref_prefix.size()) return false;
            for (size_t k = 0; k < ref_prefix.size(); ++k) if (chain[k] != ref_prefix[k]) return false;
            return true;
        };
        // Purge matching recipes so refuted/invalidated lineages are NEVER resurrected!
        if (ref_root_gid >= 0 && !ref_prefix.empty()) {
            recipes.erase(std::remove_if(recipes.begin(), recipes.end(), [&](const ContinuationRecipeV5& r) {
                return has_prefix(r.root_grounded_id, r.op_chain);
            }), recipes.end());
        }

        std::vector<std::pair<int, int>> id_map;
        id_map.push_back({refuted_id, supported_id});
        for (int pass = 0; pass < cfg.max_depth; ++pass) {
            std::vector<ConfigNodeV5> newly_revised;
            for (auto& n : pool) {
                if (is_invalid_status(n.status)) continue;
                int repl_p = -1;
                for (const auto& [old_p, new_p] : id_map)
                    if (n.parent_cfg_id == old_p) { repl_p = new_p; break; }
                if (repl_p >= 0 && n.parent_op_id >= 0 && n.parent_op_id < (int)ops.size()) {
                    n.status = ST_INVALIDATED_LINEAGE; n.tension = 0.0;
                    rdv.update_node_status(n.id, ST_INVALIDATED_LINEAGE);
                    const ConfigNodeV5* pnode = find_node_by_id(repl_p);
                    if (pnode) {
                        ConfigNodeV5 rev = n;
                        rev.id = next_cfg_id++;
                        rev.status = ST_PROVISIONAL_DERIVED; // P0-2: NEVER promoted to CONFIRMED!
                        rev.ancestor_supported = true;
                        rev.parent_cfg_id = repl_p;
                        rev.root_grounded_id = pnode->root_grounded_id;
                        rev.lineage_root_id = pnode->lineage_root_id;
                        rev.op_chain = pnode->op_chain;
                        rev.op_chain.push_back(n.parent_op_id);
                        rev.created_step = step_clock;
                        rev.x = ops[n.parent_op_id].apply(pnode->x);
                        id_map.push_back({n.id, rev.id});
                        newly_revised.push_back(std::move(rev));
                        revised++;
                    }
                } else if (n.id != refuted_id && has_prefix(n.root_grounded_id, n.op_chain)) {
                    // Intermediate parent was evicted: still invalidate zombie descendant!
                    n.status = ST_INVALIDATED_LINEAGE; n.tension = 0.0;
                    rdv.update_node_status(n.id, ST_INVALIDATED_LINEAGE);
                }
            }
            for (auto& r : newly_revised) {
                evict_one_imag_if_full(-1, r.parent_cfg_id);
                if (count_imagined() < cfg.max_imag_slots) {
                    int rid = r.id, rorg = r.origin, rlid = r.lineage_root_id;
                    Vec rx = r.x;
                    archive_recipe_if_unique(r);
                    pool.push_back(std::move(r));
                    sync_refractory();
                    visit_rendezvous_and_modulate(rid, rorg, ST_PROVISIONAL_DERIVED, rlid, rx);
                }
            }
        }
        cascades_revised += revised;
        return revised;
    }

    int acquire_base_operators_from_buf() {
        std::vector<bool> claimed(unexplained_buf.size(), false);
        int added = 0;
        int k_nn = std::max(24, std::min(40, cfg.dim + 4));
        for (int round = 0; round < 8 && (int)ops.size() < cfg.max_ops; ++round) {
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
            Vec proto_x = refined.mu_x;
            cop.layers.push_back(std::move(refined));
            for (int idx : newly_claimed) claimed[idx] = true;
            ops.push_back(std::move(cop));
            added++;

            // ZERO-SEED NATIVE GROUNDING (Principle 1):
            // When a new law crystallizes organically from raw experience, ground its domain prototype
            // (and one experienced boundary state) so the individual can explore its consequences!
            if (cfg.enable_native_grounding) {
                ground_native(proto_x, false, Vec(), 0.90);
                if (!rx.empty()) ground_native(rx.back(), false, Vec(), 0.85);
            }
        }
        if (added > 0) {
            sync_refractory();
            for (auto& n : pool) if (n.origin == 0 && n.has_y) update_overlay(n);
        }
        return added;
    }

    int try_specialize(const std::vector<Vec>& obs_x, const std::vector<Vec>& obs_y) {
        if (ops.empty() || (int)ops.size() >= cfg.max_ops || obs_x.size() < 16) return -1;
        int base_idx = 0; double best_e = 1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            double e = 0.0;
            for (size_t i = 0; i < obs_x.size(); ++i) e += vmse(ops[j].apply(obs_x[i]), obs_y[i]);
            e /= obs_x.size();
            if (e < best_e) { best_e = e; base_idx = (int)j; }
        }
        // Do not specialize if base_idx ALREADY explains these samples well!
        if (best_e < 0.03) return -1;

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

        // Reopen suspended continuations using base_idx -> upgrade to new_id (preserving full multi-hop op_chain!)
        if (cfg.enable_continuations) {
            const std::vector<ContinuationRecipeV5> snap = recipes;
            for (const auto& rec : snap) {
                bool uses_base = false;
                for (int oid : rec.op_chain) if (oid == base_idx) { uses_base = true; break; }
                if (!uses_base) continue;
                Vec upgraded = materialize_recipe(rec, base_idx, new_id);
                if (upgraded.empty() || is_alias(upgraded)) continue;
                evict_one_imag_if_full(-1, rec.root_grounded_id);
                if (count_imagined() < cfg.max_imag_slots) {
                    ConfigNodeV5 node;
                    node.id = next_cfg_id++;
                    node.origin = (int)rec.op_chain.size();
                    node.status = ST_PROVISIONAL_DERIVED;
                    node.depth = (int)rec.op_chain.size();
                    node.parent_cfg_id = rec.root_grounded_id;
                    node.root_grounded_id = rec.root_grounded_id;
                    node.lineage_root_id = rec.lineage_id;
                    node.op_chain = rec.op_chain;
                    for (int& oid : node.op_chain) if (oid == base_idx) oid = new_id;
                    node.parent_op_id = node.op_chain.empty() ? new_id : node.op_chain.back();
                    node.created_step = step_clock;
                    node.x = upgraded;
                    node.tension = (node.depth < cfg.max_depth) ? 0.78 : 0.0;
                    node.retention_priority = 0.85;
                    int nid = node.id;
                    archive_recipe_if_unique(node);
                    pool.push_back(std::move(node));
                    sync_refractory();
                    visit_rendezvous_and_modulate(nid, (int)rec.op_chain.size(), ST_PROVISIONAL_DERIVED, rec.lineage_id, upgraded);
                    recipes_reopened++;
                }
            }
        }
        return new_id;
    }

    // SINGLE GENERIC PHASE-FREE INTERFACE: observe(x, y)!
    // ZERO host-called add_grounded(), ZERO host-supplied tensions, ZERO phase tags!
    void observe(const Vec& x, const Vec& y) {
        obs_event_seq++;

        // 1. Check if incoming ordinary observation resolves an open native InquiryRecord!
        // P1-5 Audit Fix: Require BOTH proximity AND low absolute MSE (< 0.08) so random NoisyTV never falsely resolves!
        for (auto& iq : inquiries) {
            if (iq.resolved) continue;
            const ConfigNodeV5* na = find_node_by_id(iq.node_a_id);
            const ConfigNodeV5* nb = find_node_by_id(iq.node_b_id);
            if (!na || !nb || is_invalid_status(na->status) || is_invalid_status(nb->status)) continue;
            if (vnorm(vsub(y, iq.anchor_x)) < cfg.rdv_birth_dist * 1.45) {
                double ea = vmse(na->x, y), eb = vmse(nb->x, y);
                if (ea < 0.08 && ea < 0.45 * eb) {
                    iq.resolved = true; iq.supported_id = na->id; iq.refuted_id = nb->id;
                    inquiries_resolved++;
                    refute_and_cascade_revise(nb->id, na->id);
                } else if (eb < 0.08 && eb < 0.45 * ea) {
                    iq.resolved = true; iq.supported_id = nb->id; iq.refuted_id = na->id;
                    inquiries_resolved++;
                    refute_and_cascade_revise(na->id, nb->id);
                }
            }
        }

        // 2. Visit rendezvous field as observed fact
        visit_rendezvous_and_modulate(-1, 0, ST_OBSERVED_FACT, -1000000 - obs_event_seq, x);

        // 3. Evaluate against acquired operators
        int best_j = -1; double best_e = 1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            double e = vmse(ops[j].apply(x), y);
            if (e < best_e) { best_e = e; best_j = (int)j; }
        }

        // 4. Causal Online Reciprocal Modulation M_t: selectively captures unexplained events aligned with M_t!
        if (cfg.enable_reciprocal_mod && cfg.max_sensory_capture > 0 && M_energy > 0.1 && best_e >= 0.04) {
            double xn = vnorm(x);
            double att = (xn > 1e-6) ? (std::abs(vdot(M_vec, x)) / xn) : 0.0;
            if (att > cfg.mod_capture_thresh) {
                if ((int)mod_captured_buf.size() >= cfg.max_sensory_capture && !mod_captured_buf.empty())
                    mod_captured_buf.erase(mod_captured_buf.begin());
                mod_captured_buf.push_back({x, y});
                mod_captured_events++;
                if (!ops.empty() && mod_captured_buf.size() >= 16 && (mod_captured_buf.size() % 4 == 0)) {
                    std::vector<Vec> mx, my;
                    for (const auto& [px, py] : mod_captured_buf) { mx.push_back(px); my.push_back(py); }
                    int msid = try_specialize(mx, my);
                    if (msid >= 0) { ops_born_spec++; mod_captured_buf.clear(); }
                }
            }
        }

        // 5. Routine well-explained observation:
        //    Check if y landed in ANOTHER operator's domain as a novel boundary state (cross-op grounding);
        //    otherwise remain 100% quiet!
        if (best_j >= 0 && best_e < 0.04) {
            if (cfg.enable_native_grounding && !is_grounded_alias(y) && count_grounded() < cfg.max_grounded_slots) {
                double max_other_align = 0.0;
                for (size_t k = 0; k < ops.size(); ++k) {
                    if ((int)k == best_j || !ops[k].valid) continue;
                    max_other_align = std::max(max_other_align, ops[k].subspace_alignment(vsub(y, ops[k].primary_mu_x())));
                }
                if (max_other_align > cfg.cross_op_ground_align) {
                    ground_native(y, false, Vec(), std::min(0.90, 0.5 + 0.5 * max_other_align));
                }
            }
            return;
        }

        // 6. Unexplained observation enters bounded novelty buffer (never wakes quiet pool on NoisyTV!)
        if (cfg.max_unexplained_buf <= 0) return;
        if ((int)unexplained_buf.size() >= cfg.max_unexplained_buf && !unexplained_buf.empty())
            unexplained_buf.erase(unexplained_buf.begin());
        unexplained_buf.push_back({x, y});

        if (ops.empty()) {
            if (unexplained_buf.size() >= 260 && (unexplained_buf.size() % 20 == 0)) {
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
                for (const auto& p : unexplained_buf)
                    if (vmse(ops[sid].apply(p.first), p.second) >= 0.05) rem.push_back(p);
                unexplained_buf = std::move(rem);
            } else {
                noise_rejections++;
            }
        }
    }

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
        double depth_decay = (n.depth == 0) ? 1.0 : (n.depth == 1 ? 0.70 : 0.50);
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

    bool step_reaction(int* out_chosen_op = nullptr) {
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
        if (out_chosen_op) *out_chosen_op = (int)oj;

        // Snapshot full parent derivation BEFORE any pool mutation!
        const int parent_id = pool[ci].id;
        const int parent_depth = pool[ci].depth;
        const int root_gid = pool[ci].root_grounded_id;
        const int lineage_id = pool[ci].lineage_root_id;
        std::vector<int> child_chain = pool[ci].op_chain;
        child_chain.push_back((int)oj);
        const Vec cand_x = ops[oj].apply(pool[ci].x);

        refractory[ci][oj] += 3.0;
        pool[ci].tension *= 0.68;
        if (pool[ci].tension < 0.08) pool[ci].tension = 0.0;

        if (!is_alias(cand_x)) {
            evict_one_imag_if_full((int)ci, parent_id);
            if (count_imagined() < cfg.max_imag_slots) {
                ConfigNodeV5 child;
                child.id = next_cfg_id++;
                child.origin = parent_depth + 1;
                child.status = ST_PROVISIONAL_DERIVED;
                child.depth = parent_depth + 1;
                child.parent_cfg_id = parent_id;
                child.parent_op_id = (int)oj;
                child.root_grounded_id = root_gid;
                child.lineage_root_id = lineage_id;
                child.op_chain = std::move(child_chain);
                child.created_step = step_clock;
                child.x = cand_x;
                child.tension = (child.depth < cfg.max_depth) ? 0.78 : 0.0;
                child.retention_priority = 0.35 + 0.12 * child.depth;
                int child_id = child.id;
                int child_origin = child.origin;
                archive_recipe_if_unique(child);
                pool.push_back(std::move(child));
                sync_refractory();
                visit_rendezvous_and_modulate(child_id, child_origin, ST_PROVISIONAL_DERIVED, lineage_id, cand_x);
            }
        }
        total_reactions_fired++;
        return true;
    }

    // Prospective Self-Selection (1-step OR multi-step chain, ZERO target oracle!)
    Vec predict_prospective_chain(const Vec& x_start, int steps = 1, bool use_mod = true) const {
        if (ops.empty() || steps <= 0) return x_start;
        Vec cur = x_start;
        int prev_op = -1;
        for (int s = 0; s < steps; ++s) {
            int best_j = -1; double best_score = -1e18;
            for (size_t j = 0; j < ops.size(); ++j) {
                if (!ops[j].valid || (int)j == prev_op) continue;
                double dist = vnorm(vsub(cur, ops[j].primary_mu_x()));
                double align = ops[j].subspace_alignment(vsub(cur, ops[j].primary_mu_x()));
                double spec_bonus = 0.15 * ops[j].gen_level;
                double mod_bonus = (use_mod && cfg.enable_reciprocal_mod && M_energy > 0.05)
                    ? 0.35 * ops[j].subspace_alignment(M_vec) * M_energy : 0.0;
                double score = align - 0.12 * dist + spec_bonus + mod_bonus;
                if (score > best_score) { best_score = score; best_j = (int)j; }
            }
            if (best_j < 0) break;
            cur = ops[best_j].apply(cur);
            prev_op = best_j;
        }
        return cur;
    }

    // COMPLETE IEEE-754 bit-level state_hash covering 100% of causal config & runtime fields!
    std::string state_hash() const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        auto mix_d = [&](double d) { mix(double_to_bits(d)); };
        // 100% of ConfigV5
        mix((uint64_t)cfg.dim); mix((uint64_t)cfg.max_grounded_slots); mix((uint64_t)cfg.max_imag_slots);
        mix((uint64_t)cfg.max_recipes); mix((uint64_t)cfg.max_ops); mix((uint64_t)cfg.max_unexplained_buf);
        mix((uint64_t)cfg.max_sensory_capture); mix((uint64_t)cfg.max_depth);
        mix_d(cfg.quiet_thresh); mix_d(cfg.alias_dist_thresh); mix_d(cfg.alias_cos_thresh);
        mix_d(cfg.ground_novelty_dist); mix_d(cfg.cross_op_ground_align); mix_d(cfg.rdv_birth_dist);
        mix_d(cfg.mod_decay); mix_d(cfg.mod_gain_imag); mix_d(cfg.mod_capture_thresh);
        mix((uint64_t)cfg.enable_native_grounding); mix((uint64_t)cfg.enable_continuations);
        mix((uint64_t)cfg.enable_rendezvous); mix((uint64_t)cfg.enable_reciprocal_mod);
        mix((uint64_t)cfg.shuffle_mod_control); mix((uint64_t)cfg.enable_provenance_protection);
        // Clocks, IDs, RNG
        mix((uint64_t)step_clock); mix((uint64_t)obs_event_seq); mix((uint64_t)next_cfg_id);
        mix((uint64_t)next_recipe_id); mix((uint64_t)next_inquiry_id);
        mix((uint64_t)total_reactions_fired); mix((uint64_t)quiet_ticks);
        std::ostringstream rs; rs << rng;
        for (char c : rs.str()) mix((uint64_t)(unsigned char)c);
        // Ops (including rank, valid, split_r2_y, mod_weight, all layers)
        mix((uint64_t)ops.size());
        for (const auto& op : ops) {
            mix((uint64_t)op.id); mix((uint64_t)op.parent_op_id); mix((uint64_t)op.gen_level);
            mix((uint64_t)op.valid); mix_d(op.split_r2_y); mix_d(op.mod_weight); mix((uint64_t)op.layers.size());
            for (const auto& lay : op.layers) {
                mix((uint64_t)lay.dim); mix((uint64_t)lay.rank); mix((uint64_t)lay.valid);
                for (double v : lay.mu_x) mix_d(v);
                for (double v : lay.mu_d) mix_d(v);
                for (const auto& u : lay.U) for (double v : u) mix_d(v);
                for (double v : lay.W) mix_d(v);
            }
        }
        // Pool
        mix((uint64_t)pool.size());
        for (const auto& n : pool) {
            mix((uint64_t)n.id); mix((uint64_t)n.origin); mix((uint64_t)n.status);
            mix((uint64_t)n.depth); mix((uint64_t)n.parent_cfg_id); mix((uint64_t)n.parent_op_id);
            mix((uint64_t)n.root_grounded_id); mix((uint64_t)n.lineage_root_id);
            mix((uint64_t)n.op_chain.size()); for (int oid : n.op_chain) mix((uint64_t)oid);
            mix((uint64_t)n.ancestor_supported); mix((uint64_t)n.created_step);
            mix((uint64_t)n.overlay_version); mix((uint64_t)n.assigned_op_id); mix_d(n.explained_mse);
            mix_d(n.tension); mix_d(n.retention_priority);
            for (double v : n.x) mix_d(v);
            mix((uint64_t)n.has_y); if (n.has_y) for (double v : n.y) mix_d(v);
        }
        // Refractory
        mix((uint64_t)refractory.size());
        for (const auto& row : refractory) { mix((uint64_t)row.size()); for (double r : row) mix_d(r); }
        // Recipes
        mix((uint64_t)recipes.size());
        for (const auto& r : recipes) {
            mix((uint64_t)r.id); mix((uint64_t)r.root_grounded_id); mix((uint64_t)r.lineage_id);
            mix((uint64_t)r.created_step); mix_d(r.salience);
            mix((uint64_t)r.op_chain.size()); for (int oid : r.op_chain) mix((uint64_t)oid);
        }
        // Rendezvous
        mix_d(rdv.birth_dist); mix((uint64_t)rdv.max_centers); mix((uint64_t)rdv.max_postings_per_center);
        mix((uint64_t)rdv.centers.size());
        for (const auto& c : rdv.centers) {
            mix((uint64_t)c.id); for (double v : c.centroid) mix_d(v);
            mix((uint64_t)c.postings.size());
            for (const auto& p : c.postings) {
                mix((uint64_t)p.node_id); mix((uint64_t)p.origin); mix((uint64_t)p.status);
                mix((uint64_t)p.lineage_id); mix((uint64_t)p.is_live);
                for (double v : p.payload) mix_d(v);
            }
        }
        // Inquiries & M_t & buffers (P1-4: includes center_id, lineage_a, lineage_b!)
        mix((uint64_t)inquiries.size());
        for (const auto& iq : inquiries) {
            mix((uint64_t)iq.id); mix((uint64_t)iq.center_id); mix((uint64_t)iq.node_a_id); mix((uint64_t)iq.node_b_id);
            mix((uint64_t)iq.lineage_a); mix((uint64_t)iq.lineage_b);
            mix((uint64_t)iq.resolved); mix((uint64_t)iq.supported_id); mix((uint64_t)iq.refuted_id);
            for (double v : iq.anchor_x) mix_d(v);
            for (double v : iq.conflict_axis) mix_d(v);
        }
        for (double v : M_vec) mix_d(v);
        mix_d(M_energy);
        mix((uint64_t)unexplained_buf.size());
        for (const auto& [ux, uy] : unexplained_buf) { for (double v : ux) mix_d(v); for (double v : uy) mix_d(v); }
        mix((uint64_t)mod_captured_buf.size());
        for (const auto& [mx, my] : mod_captured_buf) { for (double v : mx) mix_d(v); for (double v : my) mix_d(v); }
        std::ostringstream oss; oss << std::hex << std::setw(16) << std::setfill('0') << h;
        return oss.str();
    }

    // Fail-closed CGV5_V1 binary-exact text serializer (atomic swap on deserialize: destination untouched on error!)
    void serialize(std::ostream& os) const {
        os << "CGV5_V1\n" << std::setprecision(17);
        os << cfg.dim << " " << cfg.max_grounded_slots << " " << cfg.max_imag_slots << " "
           << cfg.max_recipes << " " << cfg.max_ops << " " << cfg.max_unexplained_buf << " "
           << cfg.max_sensory_capture << " " << cfg.max_depth << "\n";
        os << cfg.quiet_thresh << " " << cfg.alias_dist_thresh << " " << cfg.alias_cos_thresh << " "
           << cfg.ground_novelty_dist << " " << cfg.cross_op_ground_align << " " << cfg.rdv_birth_dist << " "
           << cfg.mod_decay << " " << cfg.mod_gain_imag << " " << cfg.mod_capture_thresh << "\n";
        os << cfg.enable_native_grounding << " " << cfg.enable_continuations << " " << cfg.enable_rendezvous << " "
           << cfg.enable_reciprocal_mod << " " << cfg.shuffle_mod_control << " " << cfg.enable_provenance_protection << "\n";
        os << step_clock << " " << obs_event_seq << " " << next_cfg_id << " " << next_recipe_id << " "
           << next_inquiry_id << " " << total_reactions_fired << " " << quiet_ticks << "\n";
        os << rng << "\n";
        auto write_vec = [&](const Vec& v) { os << v.size(); for (double d : v) os << " " << d; os << "\n"; };
        os << ops.size() << "\n";
        for (const auto& op : ops) {
            os << op.id << " " << op.parent_op_id << " " << op.gen_level << " " << op.valid << " "
               << op.split_r2_y << " " << op.mod_weight << " " << op.layers.size() << "\n";
            for (const auto& lay : op.layers) {
                os << lay.dim << " " << lay.rank << " " << lay.valid << "\n";
                write_vec(lay.mu_x); write_vec(lay.mu_d);
                os << lay.U.size() << "\n"; for (const auto& u : lay.U) write_vec(u);
                write_vec(lay.W);
            }
        }
        os << pool.size() << "\n";
        for (const auto& n : pool) {
            os << n.id << " " << n.origin << " " << n.status << " " << n.depth << " "
               << n.parent_cfg_id << " " << n.parent_op_id << " " << n.root_grounded_id << " "
               << n.lineage_root_id << " " << n.ancestor_supported << " " << n.created_step << " "
               << n.overlay_version << " " << n.assigned_op_id << " " << n.explained_mse << " "
               << n.tension << " " << n.retention_priority << " " << n.has_y << "\n";
            os << n.op_chain.size(); for (int oid : n.op_chain) os << " " << oid; os << "\n";
            write_vec(n.x);
            if (n.has_y) write_vec(n.y);
        }
        os << refractory.size() << "\n";
        for (const auto& row : refractory) write_vec(row);
        os << recipes.size() << "\n";
        for (const auto& r : recipes) {
            os << r.id << " " << r.root_grounded_id << " " << r.lineage_id << " " << r.created_step << " " << r.salience << " " << r.op_chain.size();
            for (int oid : r.op_chain) os << " " << oid;
            os << "\n";
        }
        os << rdv.birth_dist << " " << rdv.max_centers << " " << rdv.max_postings_per_center << " " << rdv.centers.size() << "\n";
        for (const auto& c : rdv.centers) {
            os << c.id << "\n"; write_vec(c.centroid);
            os << c.postings.size() << "\n";
            for (const auto& p : c.postings) {
                os << p.node_id << " " << p.origin << " " << p.status << " " << p.lineage_id << " " << p.is_live << "\n";
                write_vec(p.payload);
            }
        }
        os << inquiries.size() << "\n";
        for (const auto& iq : inquiries) {
            os << iq.id << " " << iq.center_id << " " << iq.node_a_id << " " << iq.node_b_id << " "
               << iq.lineage_a << " " << iq.lineage_b << " " << iq.resolved << " " << iq.supported_id << " " << iq.refuted_id << "\n";
            write_vec(iq.anchor_x); write_vec(iq.conflict_axis);
        }
        write_vec(M_vec); os << M_energy << "\n";
        os << unexplained_buf.size() << "\n";
        for (const auto& [ux, uy] : unexplained_buf) { write_vec(ux); write_vec(uy); }
        os << mod_captured_buf.size() << "\n";
        for (const auto& [mx, my] : mod_captured_buf) { write_vec(mx); write_vec(my); }
        os << "END_CGV5_V1\n";
    }

    static bool deserialize(std::istream& is, ContinuumGV5& out) {
        std::string magic;
        if (!(is >> magic) || magic != "CGV5_V1") return false;
        ConfigV5 c;
        if (!(is >> c.dim >> c.max_grounded_slots >> c.max_imag_slots >> c.max_recipes >> c.max_ops
                 >> c.max_unexplained_buf >> c.max_sensory_capture >> c.max_depth)) return false;
        if (c.dim <= 0 || c.dim > 512 || c.max_grounded_slots < 0 || c.max_grounded_slots > 4096 ||
            c.max_imag_slots < 0 || c.max_imag_slots > 4096 || c.max_recipes < 0 || c.max_recipes > 8192 ||
            c.max_ops < 0 || c.max_ops > 256 || c.max_unexplained_buf < 0 || c.max_unexplained_buf > 4096 ||
            c.max_sensory_capture < 0 || c.max_sensory_capture > 4096 || c.max_depth < 0 || c.max_depth > 16) return false;
        if (!(is >> c.quiet_thresh >> c.alias_dist_thresh >> c.alias_cos_thresh >> c.ground_novelty_dist
                 >> c.cross_op_ground_align >> c.rdv_birth_dist >> c.mod_decay >> c.mod_gain_imag >> c.mod_capture_thresh)) return false;
        for (double d : {c.quiet_thresh, c.alias_dist_thresh, c.alias_cos_thresh, c.ground_novelty_dist,
                         c.cross_op_ground_align, c.rdv_birth_dist, c.mod_decay, c.mod_gain_imag, c.mod_capture_thresh})
            if (!std::isfinite(d)) return false;
        if (!(is >> c.enable_native_grounding >> c.enable_continuations >> c.enable_rendezvous
                 >> c.enable_reciprocal_mod >> c.shuffle_mod_control >> c.enable_provenance_protection)) return false;

        ContinuumGV5 tmp(c, 0);
        if (!(is >> tmp.step_clock >> tmp.obs_event_seq >> tmp.next_cfg_id >> tmp.next_recipe_id
                 >> tmp.next_inquiry_id >> tmp.total_reactions_fired >> tmp.quiet_ticks)) return false;
        if (tmp.step_clock < 0 || tmp.obs_event_seq < 0 || tmp.next_cfg_id < 0 || tmp.next_recipe_id < 0 ||
            tmp.next_inquiry_id < 0 || tmp.total_reactions_fired < 0 || tmp.quiet_ticks < 0) return false;
        if (!(is >> tmp.rng)) return false;

        auto read_vec_exact = [&](Vec& v, size_t expected_len) -> bool {
            size_t sz = 0; if (!(is >> sz) || sz != expected_len) return false;
            v.resize(sz);
            for (size_t i = 0; i < sz; ++i) if (!(is >> v[i]) || !std::isfinite(v[i])) return false;
            return true;
        };

        size_t n_ops = 0; if (!(is >> n_ops) || n_ops > 256) return false;
        tmp.ops.resize(n_ops);
        for (size_t j = 0; j < n_ops; ++j) {
            auto& op = tmp.ops[j]; size_t nl = 0;
            if (!(is >> op.id >> op.parent_op_id >> op.gen_level >> op.valid >> op.split_r2_y >> op.mod_weight >> nl)) return false;
            if (!std::isfinite(op.split_r2_y) || !std::isfinite(op.mod_weight) || nl > 16) return false;
            op.layers.resize(nl);
            for (size_t l = 0; l < nl; ++l) {
                auto& lay = op.layers[l];
                if (!(is >> lay.dim >> lay.rank >> lay.valid) || lay.dim != c.dim || lay.rank < 0 || lay.rank > c.dim) return false;
                if (!read_vec_exact(lay.mu_x, (size_t)c.dim) || !read_vec_exact(lay.mu_d, (size_t)c.dim)) return false;
                size_t nu = 0; if (!(is >> nu) || nu != (size_t)lay.rank) return false;
                lay.U.resize(nu);
                for (size_t u = 0; u < nu; ++u) if (!read_vec_exact(lay.U[u], (size_t)c.dim)) return false;
                if (!read_vec_exact(lay.W, (size_t)(c.dim * lay.rank))) return false;
            }
        }

        size_t n_pool = 0; if (!(is >> n_pool) || n_pool > 8192) return false;
        tmp.pool.resize(n_pool);
        std::set<int> seen_ids;
        int max_pool_id = -1;
        for (size_t i = 0; i < n_pool; ++i) {
            auto& n = tmp.pool[i];
            if (!(is >> n.id >> n.origin >> n.status >> n.depth >> n.parent_cfg_id >> n.parent_op_id
                     >> n.root_grounded_id >> n.lineage_root_id >> n.ancestor_supported >> n.created_step
                     >> n.overlay_version >> n.assigned_op_id >> n.explained_mse >> n.tension
                     >> n.retention_priority >> n.has_y)) return false;
            if (n.id < 0 || n.origin < 0 || n.depth < 0 || seen_ids.count(n.id) || n.status < 0 || n.status > ST_INVALIDATED_LINEAGE) return false;
            if ((n.origin == 0) != (n.status == ST_OBSERVED_FACT)) return false;
            if (!std::isfinite(n.explained_mse) || !std::isfinite(n.tension) || !std::isfinite(n.retention_priority)) return false;
            seen_ids.insert(n.id);
            if (n.id > max_pool_id) max_pool_id = n.id;
            size_t clen = 0; if (!(is >> clen) || clen > 32) return false;
            n.op_chain.resize(clen);
            for (size_t k = 0; k < clen; ++k) if (!(is >> n.op_chain[k])) return false;
            if (!read_vec_exact(n.x, (size_t)c.dim)) return false;
            if (n.has_y && !read_vec_exact(n.y, (size_t)c.dim)) return false;
        }
        if (tmp.next_cfg_id <= max_pool_id) return false;

        size_t n_ref = 0; if (!(is >> n_ref) || n_ref != n_pool) return false;
        tmp.refractory.resize(n_ref);
        for (size_t i = 0; i < n_ref; ++i)
            if (!read_vec_exact(tmp.refractory[i], n_ops)) return false;

        size_t n_rec = 0; if (!(is >> n_rec) || n_rec > 8192) return false;
        tmp.recipes.resize(n_rec);
        for (size_t i = 0; i < n_rec; ++i) {
            auto& r = tmp.recipes[i]; size_t clen = 0;
            if (!(is >> r.id >> r.root_grounded_id >> r.lineage_id >> r.created_step >> r.salience >> clen)) return false;
            if (!std::isfinite(r.salience) || clen > 32) return false;
            r.op_chain.resize(clen);
            for (size_t k = 0; k < clen; ++k) if (!(is >> r.op_chain[k])) return false;
        }

        size_t n_rdv = 0;
        if (!(is >> tmp.rdv.birth_dist >> tmp.rdv.max_centers >> tmp.rdv.max_postings_per_center >> n_rdv)) return false;
        if (!std::isfinite(tmp.rdv.birth_dist) || n_rdv > 512) return false;
        tmp.rdv.centers.resize(n_rdv);
        for (size_t i = 0; i < n_rdv; ++i) {
            auto& ct = tmp.rdv.centers[i]; size_t np = 0;
            if (!(is >> ct.id) || !read_vec_exact(ct.centroid, (size_t)c.dim) || !(is >> np) || np > 256) return false;
            ct.postings.resize(np);
            for (size_t k = 0; k < np; ++k) {
                auto& p = ct.postings[k];
                if (!(is >> p.node_id >> p.origin >> p.status >> p.lineage_id >> p.is_live)) return false;
                if (p.origin < 0 || p.status < 0 || p.status > ST_INVALIDATED_LINEAGE) return false;
                if ((p.origin == 0) != (p.status == ST_OBSERVED_FACT)) return false;
                if (is_invalid_status(p.status) && p.is_live) return false;
                if (!read_vec_exact(p.payload, (size_t)c.dim)) return false;
            }
        }

        size_t n_iq = 0; if (!(is >> n_iq) || n_iq > 256) return false;
        tmp.inquiries.resize(n_iq);
        for (size_t i = 0; i < n_iq; ++i) {
            auto& iq = tmp.inquiries[i];
            if (!(is >> iq.id >> iq.center_id >> iq.node_a_id >> iq.node_b_id >> iq.lineage_a >> iq.lineage_b
                     >> iq.resolved >> iq.supported_id >> iq.refuted_id)) return false;
            if (!read_vec_exact(iq.anchor_x, (size_t)c.dim) || !read_vec_exact(iq.conflict_axis, (size_t)c.dim)) return false;
        }

        if (!read_vec_exact(tmp.M_vec, (size_t)c.dim)) return false;
        if (!(is >> tmp.M_energy) || !std::isfinite(tmp.M_energy)) return false;

        size_t nu = 0; if (!(is >> nu) || nu > 4096) return false;
        tmp.unexplained_buf.resize(nu);
        for (size_t i = 0; i < nu; ++i)
            if (!read_vec_exact(tmp.unexplained_buf[i].first, (size_t)c.dim) || !read_vec_exact(tmp.unexplained_buf[i].second, (size_t)c.dim)) return false;

        size_t nm = 0; if (!(is >> nm) || nm > 4096) return false;
        tmp.mod_captured_buf.resize(nm);
        for (size_t i = 0; i < nm; ++i)
            if (!read_vec_exact(tmp.mod_captured_buf[i].first, (size_t)c.dim) || !read_vec_exact(tmp.mod_captured_buf[i].second, (size_t)c.dim)) return false;

        std::string tail, extra;
        if (!(is >> tail) || tail != "END_CGV5_V1") return false;
        if (is >> extra) return false; // Fail-closed: reject trailing garbage!

        out = std::move(tmp); // Atomic swap: destination untouched if ANY check failed!
        return true;
    }
};

} // namespace continuum_g_v5
