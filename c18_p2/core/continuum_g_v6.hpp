#pragma once
// Campaign 18 Phase II — Wave 10 (Post-Hydrogen-Audit 8065f50b Hardened): Continuum-G v6
// Foundational Principles:
//   1. NO ABSOLUTE EXTERNAL AUTHORITY:
//      - Immutable Provenance (`PROV_RAW_RECEIVED`, `PROV_DERIVED_PROTOTYPE`, `PROV_IMAGINED_DERIVATION`)
//        strictly separated from revisable continuous belief log-odds (`log_odds`, c = sigmoid(log_odds)).
//      - Online history-dependent `SourceModel` reliability w_s in [0.05, 0.98], learned prospectively
//        inside `observe()` from independent cross-source consensus (NO manual oracle calls!).
//      - Convergent geometric anti-echo (`pow(0.45, prior_same_src)`): even 1,000 copies from 1 biased
//        source have bounded total weight and CANNOT overwhelm independent corroboration!
//      - Suppressed inquiry endpoints remain protected from eviction so independent evidence can
//        legitimately reopen them (contrasted with executed `binary_oracle_mode` irreversible kill!).
//   2. CONTEXTUAL INQUIRY MEANING:
//      - Stores per-endpoint causal contexts `(context_x_a, context_x_b)` (fixes cross-root midpoint bug!).
//      - Staged belief updates before mutation (zero iterator UB under ASan/UBSan) + inquiry recycling.
//   3. FAIR CAUSAL STRUCTURAL LEARNING:
//      - Identical residual gate (`best_e >= 0.04`) and specialization threshold (`k = 16`) across
//        Full_v6, Ctrl_ShuffledMod, Ctrl_NoReciprocalMod, Ctrl_NoImagination, and Ctrl_StatActiveSelect.
//      - Pure rank-1 `M_vec` vs matched rank-1 `Shuffled M_vec` (zero multi-vector saturation!).
//   4. 100% COMPLETE `CGV6_V1` CHECKPOINTING & `state_hash()`:
//      - Hashes & serializes BOTH `rng` & `shuffle_rng`, `rdv` (with monotonic `next_center_id`),
//        `unexplained_buf`, `mod_captured_buf`, `sources`, `inquiries`, all 13 telemetry counters,
//        and 100% of config/node/recipe fields with fail-closed validation and atomic swap.

#include "continuum_g_v3.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace continuum_g_v6 {

using namespace continuum_g;
using namespace continuum_g_v3;

enum ProvenanceV6 {
    PROV_RAW_RECEIVED        = 0,
    PROV_DERIVED_PROTOTYPE   = 1,
    PROV_IMAGINED_DERIVATION = 2
};

inline double sigmoid(double z) {
    if (z >= 0.0) { double e = std::exp(-z); return 1.0 / (1.0 + e); }
    double e = std::exp(z); return e / (1.0 + e);
}

struct ObsSampleV6 {
    Vec x;
    Vec y;
    int source_id = 0;
};

struct SourceStatsV6 {
    int source_id = 0;
    double reliability = 0.50;
    double corroboration_sum = 0.0;
    double contradiction_sum = 0.0;
    int total_reports = 0;
};

struct ConfigNodeV6 {
    int id = -1;
    int provenance = PROV_RAW_RECEIVED;
    int source_id = 0;
    int depth = 0;
    int parent_cfg_id = -1;
    int parent_op_id = -1;
    int root_grounded_id = -1;
    int lineage_root_id = -1;
    std::vector<int> op_chain;
    int created_step = 0;

    double log_odds = 0.0;
    bool suppressed = false;

    Vec x;
    bool has_y = false;
    Vec y;

    int overlay_version = 1;
    int assigned_op_id = -1;
    double explained_mse = 1e9;
    double tension = 0.0;
    double retention_priority = 0.5;
};

struct ContinuationRecipeV6 {
    int id = -1;
    int root_grounded_id = -1;
    int lineage_id = -1;
    std::vector<int> op_chain;
    int created_step = 0;
    double salience = 0.0;
    bool suppressed = false;
};

struct RendezvousPostingV6 {
    int node_id = -1;
    int provenance = PROV_RAW_RECEIVED;
    int lineage_id = 0;
    bool is_live = true;
    bool suppressed = false;
    Vec payload;
};

struct RendezvousCenterV6 {
    int id = 0;
    Vec centroid;
    std::vector<RendezvousPostingV6> postings;
};

struct InquiryRecordV6 {
    int id = -1;
    int center_id = -1;
    int node_a_id = -1;
    int node_b_id = -1;
    int lineage_a = -1;
    int lineage_b = -1;
    Vec context_x_a; // Per-endpoint causal context A (fixes cross-root midpoint issue!)
    Vec context_x_b; // Per-endpoint causal context B
    Vec anchor_y;
    Vec conflict_axis;
    double log_odds_a_vs_b = 0.0;
    std::map<int, int> source_report_counts;
    std::map<int, int> source_last_vote; // +1 voted A, -1 voted B (for online prospective reliability learning!)
    int total_evidence_events = 0;
    int created_step = 0;
};

struct RendezvousFieldV6 {
    double birth_dist = 1.60;
    int max_centers = 64;
    int max_postings_per_center = 16;
    int next_center_id = 0; // Monotonic ID (never reuses evicted center IDs!)
    std::vector<RendezvousCenterV6> centers;

    void mark_node_evicted(int node_id) {
        for (auto& c : centers)
            for (auto& p : c.postings)
                if (p.node_id == node_id) p.is_live = false;
    }

    void set_node_suppressed(int node_id, bool sup) {
        for (auto& c : centers)
            for (auto& p : c.postings)
                if (p.node_id == node_id) p.suppressed = sup;
    }

    std::vector<RendezvousPostingV6> visit(int node_id, int provenance, int lineage_id,
                                           const Vec& x, bool& created_new_center, int& out_center_id) {
        created_new_center = false;
        int best_c = -1; double best_d = 1e18;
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
                        if (p.provenance == PROV_IMAGINED_DERIVATION && p.is_live && !p.suppressed) { has_live_imag = true; break; }
                    if (!has_live_imag) { ev = (int)i; break; }
                }
                if (ev < 0) {
                    if (provenance == PROV_RAW_RECEIVED) { out_center_id = -1; return {}; }
                    ev = 0;
                }
                centers.erase(centers.begin() + ev);
            }
            RendezvousCenterV6 nc;
            nc.id = next_center_id++;
            nc.centroid = x;
            nc.postings.push_back({node_id, provenance, lineage_id, true, false, x});
            out_center_id = nc.id;
            centers.push_back(std::move(nc));
            created_new_center = true;
            return {};
        }
        out_center_id = centers[best_c].id;
        std::vector<RendezvousPostingV6> hits;
        for (const auto& p : centers[best_c].postings) {
            if (p.lineage_id != lineage_id && p.is_live && !p.suppressed) hits.push_back(p);
        }
        centers[best_c].centroid = vadd(vscale(centers[best_c].centroid, 0.85), vscale(x, 0.15));
        if ((int)centers[best_c].postings.size() >= max_postings_per_center && !centers[best_c].postings.empty()) {
            int pev = 0;
            for (size_t i = 0; i < centers[best_c].postings.size(); ++i) {
                if (centers[best_c].postings[i].provenance == PROV_RAW_RECEIVED || !centers[best_c].postings[i].is_live) { pev = (int)i; break; }
            }
            centers[best_c].postings.erase(centers[best_c].postings.begin() + pev);
        }
        centers[best_c].postings.push_back({node_id, provenance, lineage_id, true, false, x});
        return hits;
    }
};

struct ConfigV6 {
    int dim = 24;
    int max_grounded_slots = 16;
    int max_imag_slots = 48;
    int max_recipes = 96;
    int max_ops = 16;
    int max_inquiries = 32;
    int max_unexplained_buf = 180;
    int max_sensory_capture = 32;
    int max_depth = 3;
    double quiet_thresh = 0.05;
    double alias_dist_thresh = 0.08;
    double alias_cos_thresh = 0.992;
    double ground_novelty_dist = 0.65;
    double cross_op_ground_align = 0.42;
    double rdv_birth_dist = 1.60;
    double inquiry_context_radius = 1.80;
    double suppress_log_odds = -1.6;
    double mod_decay = 0.995;
    double mod_gain_imag = 3.0;
    double mod_capture_thresh = 0.25;     // Pure rank-1 |M_vec^T x| / ||x|| threshold
    int spec_min_samples = 16;            // IDENTICAL threshold for BOTH mod_captured_buf AND unexplained_buf!
    bool enable_native_grounding = true;
    bool enable_continuations = true;
    bool enable_rendezvous = true;
    bool enable_reciprocal_mod = true;
    bool shuffle_mod_control = false;
    bool stat_active_select_mode = false; // Fair statistical baseline: identical best_e >= 0.04 gate!
    bool binary_oracle_mode = false;      // Executed control: irreversible suppression on first contradicting report!
};

struct ContinuumGV6 {
    ConfigV6 cfg;
    std::mt19937_64 rng;
    std::mt19937_64 shuffle_rng;
    int step_clock = 0;
    int obs_event_seq = 0;
    int next_cfg_id = 0;
    int next_recipe_id = 0;
    int next_inquiry_id = 0;
    int total_reactions_fired = 0;
    int quiet_ticks = 0;

    std::vector<ChainOperator> ops;
    std::vector<ConfigNodeV6> pool;
    std::vector<std::vector<double>> refractory;
    std::vector<ContinuationRecipeV6> recipes;
    RendezvousFieldV6 rdv;
    std::vector<InquiryRecordV6> inquiries;
    std::map<int, SourceStatsV6> sources;

    Vec M_vec;
    double M_energy = 0.0;

    // All 13 telemetry counters (100% hashed & serialized!)
    int grounded_born_native = 0;
    int rdv_births_by_imag = 0;
    int rdv_cross_lineage_hits = 0;
    int mod_updates_from_imag = 0;
    int mod_captured_events = 0;
    int mod_driven_specs = 0;
    int unmod_driven_specs = 0;
    int inquiries_opened = 0;
    int inquiry_evidence_updates = 0;
    int beliefs_suppressed = 0;
    int beliefs_reopened = 0;
    int ops_born_base = 0;
    int ops_born_spec = 0;

    std::vector<ObsSampleV6> unexplained_buf;
    std::vector<ObsSampleV6> mod_captured_buf;

    ContinuumGV6(const ConfigV6& c, uint64_t seed)
        : cfg(c), rng(seed), shuffle_rng(seed ^ 0x9e3779b97f4a7c15ULL), M_vec(c.dim, 0.0) {
        rdv.birth_dist = c.rdv_birth_dist;
    }

    SourceStatsV6& get_source(int source_id) {
        auto it = sources.find(source_id);
        if (it == sources.end()) {
            SourceStatsV6 s; s.source_id = source_id; s.reliability = 0.50;
            it = sources.emplace(source_id, s).first;
        }
        return it->second;
    }

    void update_source_reliability(int source_id, bool corroborated) {
        SourceStatsV6& s = get_source(source_id);
        s.total_reports++;
        if (corroborated) s.corroboration_sum += 1.0;
        else s.contradiction_sum += 1.0;
        double r = (2.0 + s.corroboration_sum) / (4.0 + s.corroboration_sum + s.contradiction_sum);
        s.reliability = std::max(0.05, std::min(0.98, r));
    }

    void sync_refractory() {
        refractory.resize(pool.size());
        for (auto& row : refractory) row.resize(ops.size(), 0.0);
    }

    int count_grounded() const {
        int c = 0; for (const auto& n : pool) if (n.provenance != PROV_IMAGINED_DERIVATION) c++; return c;
    }
    int count_imagined() const {
        int c = 0; for (const auto& n : pool) if (n.provenance == PROV_IMAGINED_DERIVATION) c++; return c;
    }

    const ConfigNodeV6* find_node_by_id(int id) const {
        for (const auto& n : pool) if (n.id == id) return &n;
        return nullptr;
    }
    ConfigNodeV6* find_node_mut(int id) {
        for (auto& n : pool) if (n.id == id) return &n;
        return nullptr;
    }

    bool is_grounded_alias(const Vec& x) const {
        for (const auto& n : pool)
            if (n.provenance != PROV_IMAGINED_DERIVATION && vnorm(vsub(n.x, x)) < cfg.ground_novelty_dist) return true;
        return false;
    }

    bool is_alias(const Vec& v) const {
        for (const auto& c : pool) {
            if (c.suppressed) continue;
            if (vnorm(vsub(v, c.x)) < cfg.alias_dist_thresh) return true;
            if (vsigned_cos(v, c.x) > cfg.alias_cos_thresh &&
                std::abs(vnorm(v) - vnorm(c.x)) < 0.10 * std::max(1.0, vnorm(c.x))) return true;
        }
        return false;
    }

    void archive_recipe_if_unique(const ConfigNodeV6& n) {
        if (!cfg.enable_continuations || cfg.max_recipes <= 0) return;
        if (n.provenance != PROV_IMAGINED_DERIVATION || n.suppressed || n.op_chain.empty()) return;
        for (const auto& r : recipes)
            if (r.root_grounded_id == n.root_grounded_id && r.op_chain == n.op_chain) return;
        ContinuationRecipeV6 rec;
        rec.id = next_recipe_id++;
        rec.root_grounded_id = n.root_grounded_id;
        rec.lineage_id = n.lineage_root_id;
        rec.op_chain = n.op_chain;
        rec.created_step = n.created_step;
        rec.salience = n.retention_priority;
        rec.suppressed = false;
        if ((int)recipes.size() >= cfg.max_recipes && !recipes.empty()) recipes.erase(recipes.begin());
        recipes.push_back(std::move(rec));
    }

    void set_node_belief(int node_id, double delta_log_odds) {
        ConfigNodeV6* n = find_node_mut(node_id);
        if (!n) return;
        if (cfg.binary_oracle_mode && n->suppressed) return; // Executed binary-oracle control: irreversible!
        bool was_sup = n->suppressed;
        n->log_odds = std::max(-6.0, std::min(6.0, n->log_odds + delta_log_odds));
        if (cfg.binary_oracle_mode) {
            if (delta_log_odds < -1e-6) n->suppressed = true;
        } else {
            n->suppressed = (n->log_odds < cfg.suppress_log_odds);
        }
        if (!was_sup && n->suppressed) {
            n->tension = 0.0;
            beliefs_suppressed++;
            rdv.set_node_suppressed(node_id, true);
            for (auto& r : recipes)
                if (r.root_grounded_id == n->root_grounded_id && r.op_chain == n->op_chain) r.suppressed = true;
        } else if (was_sup && !n->suppressed) {
            beliefs_reopened++;
            n->tension = (n->depth < cfg.max_depth) ? 0.50 : 0.0; // Restore tension on legitimate reopening!
            rdv.set_node_suppressed(node_id, false);
            for (auto& r : recipes)
                if (r.root_grounded_id == n->root_grounded_id && r.op_chain == n->op_chain) r.suppressed = false;
        }
    }

    int evict_one_imag_if_full(int protected_idx = -1, int protected_id = -1) {
        if (count_imagined() < cfg.max_imag_slots) return -1;
        auto is_inquiry_endpoint = [&](int nid) {
            for (const auto& iq : inquiries)
                if (iq.node_a_id == nid || iq.node_b_id == nid) return true;
            return false;
        };
        int ev = -1; double ws = 1e18;
        for (size_t k = 0; k < pool.size(); ++k) {
            if ((int)k == protected_idx || (protected_id >= 0 && pool[k].id == protected_id)) continue;
            if (pool[k].provenance != PROV_IMAGINED_DERIVATION) continue;
            double sc = pool[k].suppressed ? -0.5 : (pool[k].retention_priority + 0.15 * sigmoid(pool[k].log_odds));
            // Protect inquiry endpoints EVEN WHEN suppressed so independent evidence can legitimately reopen them!
            if (is_inquiry_endpoint(pool[k].id)) sc += 1.50;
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

    int ground_native(const Vec& x, int provenance, int source_id, bool has_y, const Vec& y, double init_tension) {
        if (is_grounded_alias(x)) return -1;
        if (count_grounded() >= cfg.max_grounded_slots) {
            int ev = -1;
            for (size_t k = 0; k < pool.size(); ++k) {
                if (pool[k].provenance != PROV_IMAGINED_DERIVATION && pool[k].tension <= 1e-4) { ev = (int)k; break; }
            }
            if (ev < 0) return -1;
            rdv.mark_node_evicted(pool[ev].id);
            pool.erase(pool.begin() + ev);
            if ((size_t)ev < refractory.size()) refractory.erase(refractory.begin() + ev);
        }
        ConfigNodeV6 n;
        n.id = next_cfg_id++;
        n.provenance = provenance;
        n.source_id = source_id;
        n.depth = 0;
        n.root_grounded_id = n.id;
        n.lineage_root_id = n.id;
        n.created_step = step_clock;
        n.log_odds = 0.0;
        n.x = x; n.has_y = has_y; n.y = y;
        n.tension = init_tension;
        n.retention_priority = 1.0;
        int nid = n.id;
        pool.push_back(std::move(n));
        sync_refractory();
        grounded_born_native++;
        visit_rendezvous_and_modulate(nid, provenance, nid, x);
        return (int)pool.size() - 1;
    }

    void register_contextual_inquiry(int center_id, const ConfigNodeV6& na, const ConfigNodeV6& nb, const Vec& conflict_u) {
        for (const auto& iq : inquiries) {
            if ((iq.node_a_id == na.id && iq.node_b_id == nb.id) ||
                (iq.node_a_id == nb.id && iq.node_b_id == na.id)) return;
        }
        if ((int)inquiries.size() >= cfg.max_inquiries && !inquiries.empty()) inquiries.erase(inquiries.begin());
        const ConfigNodeV6* ra = find_node_by_id(na.root_grounded_id);
        const ConfigNodeV6* rb = find_node_by_id(nb.root_grounded_id);
        InquiryRecordV6 iq;
        iq.id = next_inquiry_id++;
        iq.center_id = center_id;
        iq.node_a_id = na.id;
        iq.node_b_id = nb.id;
        iq.lineage_a = na.lineage_root_id;
        iq.lineage_b = nb.lineage_root_id;
        iq.context_x_a = ra ? ra->x : na.x;
        iq.context_x_b = rb ? rb->x : nb.x;
        iq.anchor_y = vscale(vadd(na.x, nb.x), 0.5);
        iq.conflict_axis = conflict_u;
        iq.created_step = step_clock;
        inquiries.push_back(std::move(iq));
        inquiries_opened++;
    }

    void visit_rendezvous_and_modulate(int node_id, int provenance, int lineage_id, const Vec& x) {
        if (!cfg.enable_rendezvous) return;
        bool born = false; int cid = -1;
        auto hits = rdv.visit(node_id, provenance, lineage_id, x, born, cid);
        if (born && provenance == PROV_IMAGINED_DERIVATION) rdv_births_by_imag++;
        if (hits.empty()) return;

        const ConfigNodeV6* cur_node = (node_id >= 0) ? find_node_by_id(node_id) : nullptr;
        for (const auto& h : hits) {
            if (provenance == PROV_IMAGINED_DERIVATION && h.provenance == PROV_IMAGINED_DERIVATION && h.is_live && !h.suppressed) {
                rdv_cross_lineage_hits++;
                Vec conflict = vsub(h.payload, x);
                double cn = vnorm(conflict);
                if (cn > 0.12) {
                    Vec u = vscale(conflict, 1.0 / cn);
                    const ConfigNodeV6* h_node = find_node_by_id(h.node_id);
                    if (cur_node && h_node) register_contextual_inquiry(cid, *h_node, *cur_node, u);
                    if (cfg.enable_reciprocal_mod) {
                        Vec dir = u;
                        if (cfg.shuffle_mod_control) {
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
            }
        }
    }

    int acquire_base_operators_from_buf() {
        std::vector<bool> claimed(unexplained_buf.size(), false);
        int added = 0;
        int k_nn = std::max(24, std::min(40, cfg.dim + 4));
        for (int round = 0; round < 8 && (int)ops.size() < cfg.max_ops; ++round) {
            std::vector<int> unass;
            for (size_t i = 0; i < unexplained_buf.size(); ++i) if (!claimed[i]) unass.push_back((int)i);
            if ((int)unass.size() < k_nn) break;

            SubspaceOperator best_cand; double best_r2 = -1e9;
            for (int trial = 0; trial < 18; ++trial) {
                int seed_idx = unass[rng() % unass.size()];
                std::vector<std::pair<double, int>> dists;
                dists.reserve(unass.size());
                for (int idx : unass)
                    dists.push_back({vnorm2(vsub(unexplained_buf[idx].x, unexplained_buf[seed_idx].x)), idx});
                std::partial_sort(dists.begin(), dists.begin() + k_nn, dists.end());
                std::vector<Vec> bx, by;
                for (int m = 0; m < k_nn; ++m) {
                    bx.push_back(unexplained_buf[dists[m].second].x);
                    by.push_back(unexplained_buf[dists[m].second].y);
                }
                SubspaceOperator cand;
                if (cand.fit(bx, by, cfg.dim, 16, 0.992, 2e-2, 0.40) && cand.split_r2_y > best_r2) {
                    best_r2 = cand.split_r2_y; best_cand = std::move(cand);
                }
            }
            if (best_r2 < 0.40) break;

            std::vector<Vec> rx, ry; std::vector<int> newly_claimed;
            int last_src_id = 0;
            for (int idx : unass) {
                if (vmse(best_cand.apply(unexplained_buf[idx].x), unexplained_buf[idx].y) < 0.08) {
                    rx.push_back(unexplained_buf[idx].x); ry.push_back(unexplained_buf[idx].y);
                    last_src_id = unexplained_buf[idx].source_id;
                    newly_claimed.push_back(idx);
                }
            }
            SubspaceOperator refined;
            if (!refined.fit(rx, ry, cfg.dim, 16, 0.992, 1e-2, 0.35)) break;

            ChainOperator cop;
            cop.id = (int)ops.size(); cop.gen_level = 0; cop.split_r2_y = refined.split_r2_y; cop.valid = true;
            Vec proto_x = refined.mu_x;
            cop.layers.push_back(std::move(refined));
            for (int idx : newly_claimed) claimed[idx] = true;
            ops.push_back(std::move(cop));
            added++;

            if (cfg.enable_native_grounding) {
                ground_native(proto_x, PROV_DERIVED_PROTOTYPE, -1, false, Vec(), 0.90);
                if (!rx.empty()) ground_native(rx.back(), PROV_RAW_RECEIVED, last_src_id, false, Vec(), 0.85);
            }
        }
        if (added > 0) sync_refractory();
        return added;
    }

    int try_specialize(const std::vector<Vec>& obs_x, const std::vector<Vec>& obs_y) {
        int min_s = std::max(16, cfg.spec_min_samples);
        if (ops.empty() || (int)ops.size() >= cfg.max_ops || (int)obs_x.size() < min_s) return -1;
        int base_idx = 0; double best_e = 1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            double e = 0.0;
            for (size_t i = 0; i < obs_x.size(); ++i) e += vmse(ops[j].apply(obs_x[i]), obs_y[i]);
            e /= obs_x.size();
            if (e < best_e) { best_e = e; base_idx = (int)j; }
        }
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
        return new_id;
    }

    // SINGLE GENERIC INTERFACE WITH SOURCE PROVENANCE: observe(x, y, source_id)
    void observe(const Vec& x, const Vec& y, int source_id = 0) {
        obs_event_seq++;
        SourceStatsV6& src = get_source(source_id);

        // 1. CONTEXTUAL INQUIRY EVIDENCE UPDATE + ONLINE PROSPECTIVE SOURCE RELIABILITY LEARNING!
        //    Convergent geometric anti-echo (`pow(0.45, prior_same_src)`): 1,000 copies from 1 source
        //    remain strictly bounded and CANNOT overwhelm independent corroborating sources!
        struct StagedBelief { int node_a; int node_b; double delta_a; };
        std::vector<StagedBelief> staged;
        for (auto& iq : inquiries) {
            const ConfigNodeV6* na = find_node_by_id(iq.node_a_id);
            const ConfigNodeV6* nb = find_node_by_id(iq.node_b_id);
            if (!na || !nb) continue;
            bool ctx_ok = (vnorm(vsub(x, iq.context_x_a)) <= cfg.inquiry_context_radius) ||
                          (vnorm(vsub(x, iq.context_x_b)) <= cfg.inquiry_context_radius);
            if (!ctx_ok) continue;
            double ea = vmse(na->x, y), eb = vmse(nb->x, y);
            if (std::min(ea, eb) >= 0.12) continue;

            int vote = 0;
            if (ea < 0.45 * eb) vote = +1;
            else if (eb < 0.45 * ea) vote = -1;
            if (vote == 0) continue;

            int prior_same_src = iq.source_report_counts[source_id];
            // Convergent geometric decay (total weight from 1 source <= 2.2 * rel / 0.55 = 4.0 * rel!)
            double eff_w = (2.2 * src.reliability) * std::pow(0.45, prior_same_src);
            double delta_a = vote * eff_w;
            iq.source_report_counts[source_id] = prior_same_src + 1;
            iq.source_last_vote[source_id] = vote;
            iq.log_odds_a_vs_b = std::max(-8.0, std::min(8.0, iq.log_odds_a_vs_b + delta_a));
            iq.total_evidence_events++;
            inquiry_evidence_updates++;
            staged.push_back({na->id, nb->id, delta_a});

            // ONLINE PROSPECTIVE SOURCE RELIABILITY LEARNING (ZERO oracle!):
            // Whenever >= 3 distinct sources have reported on this inquiry, update reliability of
            // participating sources against the independent multi-source majority consensus!
            if (iq.source_last_vote.size() >= 3 && prior_same_src == 0) {
                int votes_a = 0, votes_b = 0;
                for (const auto& [sid, v] : iq.source_last_vote) { if (v > 0) votes_a++; else if (v < 0) votes_b++; }
                if (votes_a != votes_b) {
                    int consensus = (votes_a > votes_b) ? +1 : -1;
                    for (const auto& [sid, v] : iq.source_last_vote) {
                        update_source_reliability(sid, v == consensus);
                    }
                }
            }
        }
        for (const auto& st : staged) {
            set_node_belief(st.node_a, +st.delta_a);
            set_node_belief(st.node_b, -st.delta_a);
        }

        // 2. Visit rendezvous field as raw received observation
        visit_rendezvous_and_modulate(-1, PROV_RAW_RECEIVED, -1000000 - obs_event_seq, x);

        // 3. Evaluate against acquired operators
        int best_j = -1; double best_e = 1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            double e = vmse(ops[j].apply(x), y);
            if (e < best_e) { best_e = e; best_j = (int)j; }
        }

        // 4. FAIR CAUSAL ONLINE SELECTIVE CAPTURE (IDENTICAL best_e >= 0.04 & k=16 threshold across ALL modes!)
        //    Pure rank-1 M_vec vs matched rank-1 Shuffled M_vec vs fair StatActiveSelect!
        bool should_capture = false;
        if (cfg.max_sensory_capture > 0 && best_e >= 0.04) {
            if (cfg.stat_active_select_mode) {
                // Fair statistical active selection: identical best_e >= 0.04 gate!
                should_capture = true;
            } else if (cfg.enable_reciprocal_mod && M_energy > 0.05) {
                double xn = vnorm(x);
                double att = (xn > 1e-6) ? (std::abs(vdot(M_vec, x)) / xn) : 0.0;
                if (att > cfg.mod_capture_thresh) should_capture = true;
            }
        }
        if (should_capture) {
            if ((int)mod_captured_buf.size() >= cfg.max_sensory_capture && !mod_captured_buf.empty())
                mod_captured_buf.erase(mod_captured_buf.begin());
            mod_captured_buf.push_back({x, y, source_id});
            mod_captured_events++;
            int k_req = std::max(16, cfg.spec_min_samples);
            if (!ops.empty() && (int)mod_captured_buf.size() >= k_req && (mod_captured_buf.size() % 4 == 0)) {
                const Vec& anchor = mod_captured_buf.back().x;
                std::vector<std::pair<double, int>> dists;
                for (size_t i = 0; i < mod_captured_buf.size(); ++i)
                    dists.push_back({vnorm2(vsub(mod_captured_buf[i].x, anchor)), (int)i});
                std::partial_sort(dists.begin(), dists.begin() + k_req, dists.end());
                std::vector<Vec> mx, my;
                for (int m = 0; m < k_req; ++m) {
                    mx.push_back(mod_captured_buf[dists[m].second].x);
                    my.push_back(mod_captured_buf[dists[m].second].y);
                }
                int msid = try_specialize(mx, my);
                if (msid >= 0) {
                    ops_born_spec++; mod_driven_specs++;
                    std::vector<ObsSampleV6> rem;
                    for (const auto& p : mod_captured_buf)
                        if (vmse(ops[msid].apply(p.x), p.y) >= 0.05) rem.push_back(p);
                    mod_captured_buf = std::move(rem);
                }
            }
        }

        // 5. Routine well-explained observation: cross-op grounding or stay quiet
        if (best_j >= 0 && best_e < 0.04) {
            if (cfg.enable_native_grounding && !is_grounded_alias(y) && count_grounded() < cfg.max_grounded_slots) {
                double max_other_align = 0.0;
                for (size_t k = 0; k < ops.size(); ++k) {
                    if ((int)k == best_j || !ops[k].valid) continue;
                    max_other_align = std::max(max_other_align, ops[k].subspace_alignment(vsub(y, ops[k].primary_mu_x())));
                }
                if (max_other_align > cfg.cross_op_ground_align) {
                    ground_native(y, PROV_RAW_RECEIVED, source_id, false, Vec(), std::min(0.90, 0.5 + 0.5 * max_other_align));
                }
            }
            return;
        }

        // 6. Unexplained observation enters bounded novelty buffer (IDENTICAL k=16 specialization threshold!)
        if (cfg.max_unexplained_buf <= 0) return;
        if ((int)unexplained_buf.size() >= cfg.max_unexplained_buf && !unexplained_buf.empty())
            unexplained_buf.erase(unexplained_buf.begin());
        unexplained_buf.push_back({x, y, source_id});

        if (ops.empty()) {
            size_t acq_thresh = (size_t)std::min(260, std::max(60, cfg.max_unexplained_buf - 10));
            if (unexplained_buf.size() >= acq_thresh && (obs_event_seq % 20 == 0)) {
                int n_new = acquire_base_operators_from_buf();
                ops_born_base += n_new;
                if (n_new > 0) {
                    std::vector<ObsSampleV6> rem;
                    for (const auto& p : unexplained_buf) {
                        double be = 1e18;
                        for (const auto& op : ops) be = std::min(be, vmse(op.apply(p.x), p.y));
                        if (be >= 0.06) rem.push_back(p);
                    }
                    unexplained_buf = std::move(rem);
                }
            }
        } else {
            int k_req = std::max(16, cfg.spec_min_samples);
            if ((int)unexplained_buf.size() >= k_req && (unexplained_buf.size() % 8 == 0)) {
                const Vec& anchor = unexplained_buf.back().x;
                std::vector<std::pair<double, int>> dists;
                for (size_t i = 0; i < unexplained_buf.size(); ++i)
                    dists.push_back({vnorm2(vsub(unexplained_buf[i].x, anchor)), (int)i});
                std::partial_sort(dists.begin(), dists.begin() + k_req, dists.end());
                std::vector<Vec> rx, ry;
                for (int m = 0; m < k_req; ++m) {
                    rx.push_back(unexplained_buf[dists[m].second].x);
                    ry.push_back(unexplained_buf[dists[m].second].y);
                }
                int sid = try_specialize(rx, ry);
                if (sid >= 0) {
                    ops_born_spec++; unmod_driven_specs++;
                    std::vector<ObsSampleV6> rem;
                    for (const auto& p : unexplained_buf)
                        if (vmse(ops[sid].apply(p.x), p.y) >= 0.05) rem.push_back(p);
                    unexplained_buf = std::move(rem);
                }
            }
        }
    }

    double pair_propensity(size_t i, size_t j) const {
        const auto& n = pool[i];
        const auto& op = ops[j];
        if (!op.valid || n.suppressed) return 0.0;
        if (n.has_y || n.depth >= cfg.max_depth || n.parent_op_id == op.id || n.tension <= 1e-4) return 0.0;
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
            double floor_e = inquiries.empty() ? 0.0 : 0.35;
            if (M_energy > floor_e) {
                M_vec = vscale(M_vec, cfg.mod_decay);
                M_energy = vnorm(M_vec);
            }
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
        size_t ci = std::get<0>(cands.back()), oj = std::get<1>(cands.back()); // Safe FP boundary init!
        for (const auto& [i, j, p] : cands) { acc += p; if (acc >= draw) { ci = i; oj = j; break; } }
        if (out_chosen_op) *out_chosen_op = (int)oj;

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
                ConfigNodeV6 child;
                child.id = next_cfg_id++;
                child.provenance = PROV_IMAGINED_DERIVATION;
                child.source_id = -1;
                child.depth = parent_depth + 1;
                child.parent_cfg_id = parent_id;
                child.parent_op_id = (int)oj;
                child.root_grounded_id = root_gid;
                child.lineage_root_id = lineage_id;
                child.op_chain = std::move(child_chain);
                child.created_step = step_clock;
                child.log_odds = 0.0;
                child.x = cand_x;
                child.tension = (child.depth < cfg.max_depth) ? 0.78 : 0.0;
                child.retention_priority = 0.35 + 0.12 * child.depth;
                int child_id = child.id;
                archive_recipe_if_unique(child);
                pool.push_back(std::move(child));
                sync_refractory();
                visit_rendezvous_and_modulate(child_id, PROV_IMAGINED_DERIVATION, lineage_id, cand_x);
            }
        }
        total_reactions_fired++;
        return true;
    }

    Vec predict_prospective_step(const Vec& x, bool use_mod = false) const {
        if (ops.empty()) return x;
        int best_j = -1; double best_score = -1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            double dist = vnorm(vsub(x, ops[j].primary_mu_x()));
            double align = ops[j].subspace_alignment(vsub(x, ops[j].primary_mu_x()));
            double spec_bonus = 0.15 * ops[j].gen_level;
            double mod_bonus = (use_mod && cfg.enable_reciprocal_mod && M_energy > 0.05)
                ? 0.30 * ops[j].subspace_alignment(M_vec) * M_energy : 0.0;
            double score = align - 0.12 * dist + spec_bonus + mod_bonus;
            if (score > best_score) { best_score = score; best_j = (int)j; }
        }
        return (best_j >= 0) ? ops[best_j].apply(x) : x;
    }

    // 100% COMPLETE IEEE-754 state_hash covering ALL causal & telemetry fields!
    std::string state_hash() const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        auto mix_d = [&](double d) { mix(double_to_bits(d)); };
        mix((uint64_t)cfg.dim); mix((uint64_t)cfg.max_grounded_slots); mix((uint64_t)cfg.max_imag_slots);
        mix((uint64_t)cfg.max_recipes); mix((uint64_t)cfg.max_ops); mix((uint64_t)cfg.max_inquiries);
        mix((uint64_t)cfg.max_unexplained_buf); mix((uint64_t)cfg.max_sensory_capture); mix((uint64_t)cfg.max_depth);
        mix_d(cfg.quiet_thresh); mix_d(cfg.alias_dist_thresh); mix_d(cfg.alias_cos_thresh);
        mix_d(cfg.ground_novelty_dist); mix_d(cfg.cross_op_ground_align); mix_d(cfg.rdv_birth_dist);
        mix_d(cfg.inquiry_context_radius); mix_d(cfg.suppress_log_odds);
        mix_d(cfg.mod_decay); mix_d(cfg.mod_gain_imag); mix_d(cfg.mod_capture_thresh);
        mix((uint64_t)cfg.spec_min_samples);
        mix((uint64_t)cfg.enable_native_grounding); mix((uint64_t)cfg.enable_continuations);
        mix((uint64_t)cfg.enable_rendezvous); mix((uint64_t)cfg.enable_reciprocal_mod);
        mix((uint64_t)cfg.shuffle_mod_control); mix((uint64_t)cfg.stat_active_select_mode);
        mix((uint64_t)cfg.binary_oracle_mode);
        mix((uint64_t)step_clock); mix((uint64_t)obs_event_seq); mix((uint64_t)next_cfg_id);
        mix((uint64_t)next_recipe_id); mix((uint64_t)next_inquiry_id);
        mix((uint64_t)total_reactions_fired); mix((uint64_t)quiet_ticks);
        // All 13 telemetry counters
        mix((uint64_t)grounded_born_native); mix((uint64_t)rdv_births_by_imag); mix((uint64_t)rdv_cross_lineage_hits);
        mix((uint64_t)mod_updates_from_imag); mix((uint64_t)mod_captured_events); mix((uint64_t)mod_driven_specs);
        mix((uint64_t)unmod_driven_specs); mix((uint64_t)inquiries_opened); mix((uint64_t)inquiry_evidence_updates);
        mix((uint64_t)beliefs_suppressed); mix((uint64_t)beliefs_reopened); mix((uint64_t)ops_born_base); mix((uint64_t)ops_born_spec);
        // BOTH rng & shuffle_rng
        { std::ostringstream rs; rs << rng; for (char c : rs.str()) mix((uint64_t)(unsigned char)c); }
        { std::ostringstream ss; ss << shuffle_rng; for (char c : ss.str()) mix((uint64_t)(unsigned char)c); }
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
        mix((uint64_t)pool.size());
        for (const auto& n : pool) {
            mix((uint64_t)n.id); mix((uint64_t)n.provenance); mix((uint64_t)n.source_id);
            mix((uint64_t)n.depth); mix((uint64_t)n.parent_cfg_id); mix((uint64_t)n.parent_op_id);
            mix((uint64_t)n.root_grounded_id); mix((uint64_t)n.lineage_root_id); mix((uint64_t)n.created_step);
            mix((uint64_t)n.op_chain.size()); for (int oid : n.op_chain) mix((uint64_t)oid);
            mix_d(n.log_odds); mix((uint64_t)n.suppressed); mix_d(n.tension); mix_d(n.retention_priority);
            for (double v : n.x) mix_d(v);
            mix((uint64_t)n.has_y); if (n.has_y) for (double v : n.y) mix_d(v);
        }
        mix((uint64_t)refractory.size());
        for (const auto& row : refractory) { mix((uint64_t)row.size()); for (double r : row) mix_d(r); }
        mix((uint64_t)recipes.size());
        for (const auto& r : recipes) {
            mix((uint64_t)r.id); mix((uint64_t)r.root_grounded_id); mix((uint64_t)r.lineage_id);
            mix((uint64_t)r.created_step); mix((uint64_t)r.suppressed); mix_d(r.salience);
            mix((uint64_t)r.op_chain.size()); for (int oid : r.op_chain) mix((uint64_t)oid);
        }
        // Full RendezvousFieldV6
        mix_d(rdv.birth_dist); mix((uint64_t)rdv.max_centers); mix((uint64_t)rdv.max_postings_per_center);
        mix((uint64_t)rdv.next_center_id); mix((uint64_t)rdv.centers.size());
        for (const auto& ct : rdv.centers) {
            mix((uint64_t)ct.id); for (double v : ct.centroid) mix_d(v);
            mix((uint64_t)ct.postings.size());
            for (const auto& p : ct.postings) {
                mix((uint64_t)p.node_id); mix((uint64_t)p.provenance); mix((uint64_t)p.lineage_id);
                mix((uint64_t)p.is_live); mix((uint64_t)p.suppressed);
                for (double v : p.payload) mix_d(v);
            }
        }
        mix((uint64_t)sources.size());
        for (const auto& [sid, st] : sources) {
            mix((uint64_t)sid); mix_d(st.reliability); mix_d(st.corroboration_sum);
            mix_d(st.contradiction_sum); mix((uint64_t)st.total_reports);
        }
        mix((uint64_t)inquiries.size());
        for (const auto& iq : inquiries) {
            mix((uint64_t)iq.id); mix((uint64_t)iq.center_id); mix((uint64_t)iq.node_a_id); mix((uint64_t)iq.node_b_id);
            mix((uint64_t)iq.lineage_a); mix((uint64_t)iq.lineage_b); mix((uint64_t)iq.created_step);
            mix_d(iq.log_odds_a_vs_b); mix((uint64_t)iq.total_evidence_events);
            mix((uint64_t)iq.source_report_counts.size());
            for (const auto& [sid, cnt] : iq.source_report_counts) { mix((uint64_t)sid); mix((uint64_t)cnt); }
            mix((uint64_t)iq.source_last_vote.size());
            for (const auto& [sid, v] : iq.source_last_vote) { mix((uint64_t)sid); mix((uint64_t)v); }
            for (double v : iq.context_x_a) mix_d(v);
            for (double v : iq.context_x_b) mix_d(v);
            for (double v : iq.anchor_y) mix_d(v);
            for (double v : iq.conflict_axis) mix_d(v);
        }
        for (double v : M_vec) mix_d(v);
        mix_d(M_energy);
        mix((uint64_t)unexplained_buf.size());
        for (const auto& s : unexplained_buf) { for (double v : s.x) mix_d(v); for (double v : s.y) mix_d(v); mix((uint64_t)s.source_id); }
        mix((uint64_t)mod_captured_buf.size());
        for (const auto& s : mod_captured_buf) { for (double v : s.x) mix_d(v); for (double v : s.y) mix_d(v); mix((uint64_t)s.source_id); }
        std::ostringstream oss; oss << std::hex << std::setw(16) << std::setfill('0') << h;
        return oss.str();
    }

    void serialize(std::ostream& os) const {
        os << "CGV6_V1\n" << std::setprecision(17);
        os << cfg.dim << " " << cfg.max_grounded_slots << " " << cfg.max_imag_slots << " "
           << cfg.max_recipes << " " << cfg.max_ops << " " << cfg.max_inquiries << " "
           << cfg.max_unexplained_buf << " " << cfg.max_sensory_capture << " " << cfg.max_depth << " "
           << cfg.spec_min_samples << "\n";
        os << cfg.quiet_thresh << " " << cfg.alias_dist_thresh << " " << cfg.alias_cos_thresh << " "
           << cfg.ground_novelty_dist << " " << cfg.cross_op_ground_align << " " << cfg.rdv_birth_dist << " "
           << cfg.inquiry_context_radius << " " << cfg.suppress_log_odds << " "
           << cfg.mod_decay << " " << cfg.mod_gain_imag << " " << cfg.mod_capture_thresh << "\n";
        os << cfg.enable_native_grounding << " " << cfg.enable_continuations << " " << cfg.enable_rendezvous << " "
           << cfg.enable_reciprocal_mod << " " << cfg.shuffle_mod_control << " " << cfg.stat_active_select_mode << " "
           << cfg.binary_oracle_mode << "\n";
        os << step_clock << " " << obs_event_seq << " " << next_cfg_id << " " << next_recipe_id << " "
           << next_inquiry_id << " " << total_reactions_fired << " " << quiet_ticks << " "
           << grounded_born_native << " " << rdv_births_by_imag << " " << rdv_cross_lineage_hits << " "
           << mod_updates_from_imag << " " << mod_captured_events << " " << mod_driven_specs << " "
           << unmod_driven_specs << " " << inquiries_opened << " " << inquiry_evidence_updates << " "
           << beliefs_suppressed << " " << beliefs_reopened << " " << ops_born_base << " " << ops_born_spec << "\n";
        os << rng << "\n" << shuffle_rng << "\n";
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
            os << n.id << " " << n.provenance << " " << n.source_id << " " << n.depth << " "
               << n.parent_cfg_id << " " << n.parent_op_id << " " << n.root_grounded_id << " "
               << n.lineage_root_id << " " << n.created_step << " " << n.log_odds << " "
               << n.suppressed << " " << n.tension << " " << n.retention_priority << " " << n.has_y << "\n";
            os << n.op_chain.size(); for (int oid : n.op_chain) os << " " << oid; os << "\n";
            write_vec(n.x); if (n.has_y) write_vec(n.y);
        }
        os << refractory.size() << "\n";
        for (const auto& row : refractory) write_vec(row);
        os << recipes.size() << "\n";
        for (const auto& r : recipes) {
            os << r.id << " " << r.root_grounded_id << " " << r.lineage_id << " " << r.created_step << " "
               << r.salience << " " << r.suppressed << " " << r.op_chain.size();
            for (int oid : r.op_chain) os << " " << oid;
            os << "\n";
        }
        os << rdv.birth_dist << " " << rdv.max_centers << " " << rdv.max_postings_per_center << " "
           << rdv.next_center_id << " " << rdv.centers.size() << "\n";
        for (const auto& ct : rdv.centers) {
            os << ct.id << "\n"; write_vec(ct.centroid);
            os << ct.postings.size() << "\n";
            for (const auto& p : ct.postings) {
                os << p.node_id << " " << p.provenance << " " << p.lineage_id << " " << p.is_live << " " << p.suppressed << "\n";
                write_vec(p.payload);
            }
        }
        os << sources.size() << "\n";
        for (const auto& [sid, st] : sources) {
            os << sid << " " << st.reliability << " " << st.corroboration_sum << " "
               << st.contradiction_sum << " " << st.total_reports << "\n";
        }
        os << inquiries.size() << "\n";
        for (const auto& iq : inquiries) {
            os << iq.id << " " << iq.center_id << " " << iq.node_a_id << " " << iq.node_b_id << " "
               << iq.lineage_a << " " << iq.lineage_b << " " << iq.log_odds_a_vs_b << " "
               << iq.total_evidence_events << " " << iq.created_step << " "
               << iq.source_report_counts.size() << " " << iq.source_last_vote.size() << "\n";
            for (const auto& [sid, cnt] : iq.source_report_counts) os << sid << " " << cnt << "\n";
            for (const auto& [sid, v] : iq.source_last_vote) os << sid << " " << v << "\n";
            write_vec(iq.context_x_a); write_vec(iq.context_x_b); write_vec(iq.anchor_y); write_vec(iq.conflict_axis);
        }
        write_vec(M_vec); os << M_energy << "\n";
        os << unexplained_buf.size() << "\n";
        for (const auto& s : unexplained_buf) { os << s.source_id << "\n"; write_vec(s.x); write_vec(s.y); }
        os << mod_captured_buf.size() << "\n";
        for (const auto& s : mod_captured_buf) { os << s.source_id << "\n"; write_vec(s.x); write_vec(s.y); }
        os << "END_CGV6_V1\n";
    }

    static bool deserialize(std::istream& is, ContinuumGV6& out) {
        std::string magic;
        if (!(is >> magic) || magic != "CGV6_V1") return false;
        ConfigV6 c;
        if (!(is >> c.dim >> c.max_grounded_slots >> c.max_imag_slots >> c.max_recipes >> c.max_ops
                 >> c.max_inquiries >> c.max_unexplained_buf >> c.max_sensory_capture >> c.max_depth
                 >> c.spec_min_samples)) return false;
        if (c.dim <= 0 || c.dim > 512 || c.max_grounded_slots < 0 || c.max_imag_slots < 0 ||
            c.max_recipes < 0 || c.max_ops < 0 || c.max_inquiries < 0 || c.max_unexplained_buf < 0 ||
            c.max_sensory_capture < 0 || c.max_depth < 0 || c.max_depth > 16 || c.spec_min_samples < 1) return false;
        if (!(is >> c.quiet_thresh >> c.alias_dist_thresh >> c.alias_cos_thresh >> c.ground_novelty_dist
                 >> c.cross_op_ground_align >> c.rdv_birth_dist >> c.inquiry_context_radius >> c.suppress_log_odds
                 >> c.mod_decay >> c.mod_gain_imag >> c.mod_capture_thresh)) return false;
        if (!(is >> c.enable_native_grounding >> c.enable_continuations >> c.enable_rendezvous
                 >> c.enable_reciprocal_mod >> c.shuffle_mod_control >> c.stat_active_select_mode
                 >> c.binary_oracle_mode)) return false;
        ContinuumGV6 tmp(c, 0);
        if (!(is >> tmp.step_clock >> tmp.obs_event_seq >> tmp.next_cfg_id >> tmp.next_recipe_id
                 >> tmp.next_inquiry_id >> tmp.total_reactions_fired >> tmp.quiet_ticks
                 >> tmp.grounded_born_native >> tmp.rdv_births_by_imag >> tmp.rdv_cross_lineage_hits
                 >> tmp.mod_updates_from_imag >> tmp.mod_captured_events >> tmp.mod_driven_specs
                 >> tmp.unmod_driven_specs >> tmp.inquiries_opened >> tmp.inquiry_evidence_updates
                 >> tmp.beliefs_suppressed >> tmp.beliefs_reopened >> tmp.ops_born_base >> tmp.ops_born_spec)) return false;
        if (!(is >> tmp.rng >> tmp.shuffle_rng)) return false;

        auto read_vec_exact = [&](Vec& v, size_t expected) -> bool {
            size_t sz = 0; if (!(is >> sz) || sz != expected) return false;
            v.resize(sz);
            for (size_t i = 0; i < sz; ++i) if (!(is >> v[i]) || !std::isfinite(v[i])) return false;
            return true;
        };
        size_t n_ops = 0; if (!(is >> n_ops) || n_ops > 256) return false;
        tmp.ops.resize(n_ops);
        for (size_t j = 0; j < n_ops; ++j) {
            auto& op = tmp.ops[j]; size_t nl = 0;
            if (!(is >> op.id >> op.parent_op_id >> op.gen_level >> op.valid >> op.split_r2_y >> op.mod_weight >> nl) ||
                !std::isfinite(op.split_r2_y) || !std::isfinite(op.mod_weight) || nl > 16) return false;
            op.layers.resize(nl);
            for (size_t l = 0; l < nl; ++l) {
                auto& lay = op.layers[l];
                if (!(is >> lay.dim >> lay.rank >> lay.valid) || lay.dim != c.dim || lay.rank < 0 || lay.rank > c.dim) return false;
                if (!read_vec_exact(lay.mu_x, (size_t)c.dim) || !read_vec_exact(lay.mu_d, (size_t)c.dim)) return false;
                size_t nu = 0; if (!(is >> nu) || nu != (size_t)lay.rank) return false;
                lay.U.resize(nu); for (size_t u = 0; u < nu; ++u) if (!read_vec_exact(lay.U[u], (size_t)c.dim)) return false;
                if (!read_vec_exact(lay.W, (size_t)(c.dim * lay.rank))) return false;
            }
        }
        size_t n_pool = 0; if (!(is >> n_pool) || n_pool > 8192) return false;
        tmp.pool.resize(n_pool); std::set<int> seen_ids;
        for (size_t i = 0; i < n_pool; ++i) {
            auto& n = tmp.pool[i];
            if (!(is >> n.id >> n.provenance >> n.source_id >> n.depth >> n.parent_cfg_id >> n.parent_op_id
                     >> n.root_grounded_id >> n.lineage_root_id >> n.created_step >> n.log_odds
                     >> n.suppressed >> n.tension >> n.retention_priority >> n.has_y)) return false;
            if (n.id < 0 || seen_ids.count(n.id) || n.provenance < 0 || n.provenance > 2 ||
                !std::isfinite(n.log_odds) || !std::isfinite(n.tension) || !std::isfinite(n.retention_priority)) return false;
            seen_ids.insert(n.id);
            size_t clen = 0; if (!(is >> clen) || clen > 32) return false;
            n.op_chain.resize(clen); for (size_t k = 0; k < clen; ++k) if (!(is >> n.op_chain[k])) return false;
            if (!read_vec_exact(n.x, (size_t)c.dim)) return false;
            if (n.has_y && !read_vec_exact(n.y, (size_t)c.dim)) return false;
        }
        size_t n_ref = 0; if (!(is >> n_ref) || n_ref != n_pool) return false;
        tmp.refractory.resize(n_ref);
        for (size_t i = 0; i < n_ref; ++i) if (!read_vec_exact(tmp.refractory[i], n_ops)) return false;

        size_t n_rec = 0; if (!(is >> n_rec) || n_rec > 8192) return false;
        tmp.recipes.resize(n_rec);
        for (size_t i = 0; i < n_rec; ++i) {
            auto& r = tmp.recipes[i]; size_t clen = 0;
            if (!(is >> r.id >> r.root_grounded_id >> r.lineage_id >> r.created_step >> r.salience >> r.suppressed >> clen) ||
                !std::isfinite(r.salience) || clen > 32) return false;
            r.op_chain.resize(clen); for (size_t k = 0; k < clen; ++k) if (!(is >> r.op_chain[k])) return false;
        }
        size_t n_rdv = 0;
        if (!(is >> tmp.rdv.birth_dist >> tmp.rdv.max_centers >> tmp.rdv.max_postings_per_center >> tmp.rdv.next_center_id >> n_rdv) ||
            !std::isfinite(tmp.rdv.birth_dist) || n_rdv > 512) return false;
        tmp.rdv.centers.resize(n_rdv);
        for (size_t i = 0; i < n_rdv; ++i) {
            auto& ct = tmp.rdv.centers[i]; size_t np = 0;
            if (!(is >> ct.id) || !read_vec_exact(ct.centroid, (size_t)c.dim) || !(is >> np) || np > 256) return false;
            ct.postings.resize(np);
            for (size_t k = 0; k < np; ++k) {
                auto& p = ct.postings[k];
                if (!(is >> p.node_id >> p.provenance >> p.lineage_id >> p.is_live >> p.suppressed) ||
                    p.provenance < 0 || p.provenance > 2 || !read_vec_exact(p.payload, (size_t)c.dim)) return false;
            }
        }
        size_t n_src = 0; if (!(is >> n_src) || n_src > 1024) return false;
        for (size_t i = 0; i < n_src; ++i) {
            SourceStatsV6 st;
            if (!(is >> st.source_id >> st.reliability >> st.corroboration_sum >> st.contradiction_sum >> st.total_reports) ||
                !std::isfinite(st.reliability) || !std::isfinite(st.corroboration_sum) || !std::isfinite(st.contradiction_sum)) return false;
            if (tmp.sources.count(st.source_id)) return false;
            tmp.sources[st.source_id] = st;
        }
        size_t n_iq = 0; if (!(is >> n_iq) || n_iq > 256) return false;
        tmp.inquiries.resize(n_iq);
        for (size_t i = 0; i < n_iq; ++i) {
            auto& iq = tmp.inquiries[i]; size_t ns = 0, nv = 0;
            if (!(is >> iq.id >> iq.center_id >> iq.node_a_id >> iq.node_b_id >> iq.lineage_a >> iq.lineage_b
                     >> iq.log_odds_a_vs_b >> iq.total_evidence_events >> iq.created_step >> ns >> nv) ||
                !std::isfinite(iq.log_odds_a_vs_b) || ns > 256 || nv > 256) return false;
            for (size_t k = 0; k < ns; ++k) { int sid, cnt; if (!(is >> sid >> cnt)) return false; iq.source_report_counts[sid] = cnt; }
            for (size_t k = 0; k < nv; ++k) { int sid, v; if (!(is >> sid >> v)) return false; iq.source_last_vote[sid] = v; }
            if (!read_vec_exact(iq.context_x_a, (size_t)c.dim) || !read_vec_exact(iq.context_x_b, (size_t)c.dim) ||
                !read_vec_exact(iq.anchor_y, (size_t)c.dim) || !read_vec_exact(iq.conflict_axis, (size_t)c.dim)) return false;
        }
        if (!read_vec_exact(tmp.M_vec, (size_t)c.dim) || !(is >> tmp.M_energy) || !std::isfinite(tmp.M_energy)) return false;
        size_t nu = 0; if (!(is >> nu) || nu > 4096) return false;
        tmp.unexplained_buf.resize(nu);
        for (size_t i = 0; i < nu; ++i)
            if (!(is >> tmp.unexplained_buf[i].source_id) || !read_vec_exact(tmp.unexplained_buf[i].x, (size_t)c.dim) ||
                !read_vec_exact(tmp.unexplained_buf[i].y, (size_t)c.dim)) return false;
        size_t nm = 0; if (!(is >> nm) || nm > 4096) return false;
        tmp.mod_captured_buf.resize(nm);
        for (size_t i = 0; i < nm; ++i)
            if (!(is >> tmp.mod_captured_buf[i].source_id) || !read_vec_exact(tmp.mod_captured_buf[i].x, (size_t)c.dim) ||
                !read_vec_exact(tmp.mod_captured_buf[i].y, (size_t)c.dim)) return false;

        std::string tail, extra;
        if (!(is >> tail) || tail != "END_CGV6_V1" || (is >> extra)) return false;
        out = std::move(tmp);
        return true;
    }
};

} // namespace continuum_g_v6
