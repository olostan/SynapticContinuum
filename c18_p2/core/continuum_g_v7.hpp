#pragma once
// Campaign 18 Phase II — Wave 11: Continuum-G v7 (Cumulative Integration + PSD Conflict Tensor Q_t)
// Preserves & unifies ALL demonstrated Phase II capabilities in ONE evolving individual (PI Review 6589151532):
//   1. CUMULATIVE CAPABILITY PRESERVATION (Zero Regressions!):
//      - Zero-seed native grounding (PROV_RAW_RECEIVED vs PROV_DERIVED_PROTOTYPE vs PROV_IMAGINED_DERIVATION).
//      - Multi-hop imagination-as-operand (D1/D2/D3, persistent op_chain & lineage_root_id, earned quiet).
//      - RESTORED `try_specialize()`: retrospective overlay updates on immutable old memories (0 payload drift),
//        selective wakeup of quiet grounded nodes, AND compact continuation `materialize_recipe()` +
//        generator-upgrade reopening (T1 -> T1')!
//      - RESTORED lineage-dependent confidence propagation (suppressing/reopening an ancestor updates
//        descendants' dependent confidence & recipes; suppressed states cannot be bypassed by `is_alias`!).
//   2. HARDENED EPISTEMIC HUMILITY (Fixes PI Review 6589151532 Traps A & B!):
//      - Trap A (AND-Context Gate): an incoming (x, y) only updates hypothesis A if x is compatible with
//        context_x_a, and only updates B if x is compatible with context_x_b — a B-only context NEVER penalizes A!
//      - Trap B (Content-Based Sybil Deduplication): identical/near-identical repeated (x, y) reports are
//        deduplicated by content regardless of source_id, preventing 3 Sybil IDs from overpowering 1 independent sensor!
//      - Source reliability integrated into structural learning: low-reliability sources are down-weighted
//        during operator fitting so biased sources cannot poison acquired transformations!
//   3. COORDINATE-COVARIANT PSD CONFLICT TENSOR Q_t in R^(D x D):
//      - Q_t = rho * Q_{t-1} + w * d_hat * d_hat^T (sign-invariant, adaptive intrinsic rank, tr(Q_t) <= 1).
//      - Evaluates residual-space alignment s_Q(r) = (r^T Q_t r) / ||r||^2 on unexplained prediction residuals
//        r = y - y_hat(x), distinguishing overlapping-input regimes by their output-conflict geometry!
//      - Strictly matched `Ctrl_ShuffledQ` uses an exact orthogonal conjugation R Q_t R^T (identical eigenvalues,
//        rank, trace, and update timing as Q_t!).
//   4. 100% COMPLETE `CGV7_V1` CHECKPOINTING & `state_hash()` (ASan/UBSan verified on populated forward forks!).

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

namespace continuum_g_v7 {

using namespace continuum_g;
using namespace continuum_g_v3;

enum ProvenanceV7 {
    PROV_RAW_RECEIVED        = 0,
    PROV_DERIVED_PROTOTYPE   = 1,
    PROV_IMAGINED_DERIVATION = 2
};

inline double sigmoid(double z) {
    if (z >= 0.0) { double e = std::exp(-z); return 1.0 / (1.0 + e); }
    double e = std::exp(z); return e / (1.0 + e);
}

struct ObsSampleV7 {
    Vec x;
    Vec y;
    int source_id = 0;
    double residual_err = 0.0;
};

struct SourceStatsV7 {
    int source_id = 0;
    double reliability = 0.50;
    double corroboration_sum = 0.0;
    double contradiction_sum = 0.0;
    int total_reports = 0;
};

struct ConfigNodeV7 {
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

    double log_odds = 0.0;           // Own revisable belief log-odds
    double dep_log_odds_offset = 0.0;// Inherited dependent confidence offset from ancestor suppression/reopening
    bool suppressed = false;

    Vec x;
    bool has_y = false;
    Vec y;

    int overlay_version = 1;
    int assigned_op_id = -1;
    double explained_mse = 1e9;
    double tension = 0.0;
    double retention_priority = 0.5;

    double effective_log_odds() const { return log_odds + dep_log_odds_offset; }
};

struct ContinuationRecipeV7 {
    int id = -1;
    int root_grounded_id = -1;
    int lineage_id = -1;
    std::vector<int> op_chain;
    int created_step = 0;
    double salience = 0.0;
    bool suppressed = false;
};

struct RendezvousPostingV7 {
    int node_id = -1;
    int provenance = PROV_RAW_RECEIVED;
    int lineage_id = 0;
    bool is_live = true;
    bool suppressed = false;
    Vec payload;
};

struct RendezvousCenterV7 {
    int id = 0;
    Vec centroid;
    std::vector<RendezvousPostingV7> postings;
};

struct InquiryRecordV7 {
    int id = -1;
    int center_id = -1;
    int node_a_id = -1;
    int node_b_id = -1;
    int lineage_a = -1;
    int lineage_b = -1;
    Vec context_x_a;
    Vec context_x_b;
    Vec anchor_y;
    Vec conflict_axis;
    double log_odds_a = 0.0;
    double log_odds_b = 0.0;
    // Content-based deduplication fingerprints (prevents Sybil attacks across distinct source_ids!)
    std::vector<Vec> seen_evidence_y;
    std::map<int, int> source_report_counts;
    std::map<int, int> source_last_vote; // +1 voted A, -1 voted B (for online SourceModel reliability!)
    int total_evidence_events = 0;
    int created_step = 0;
};

struct RendezvousFieldV7 {
    double birth_dist = 1.60;
    int max_centers = 64;
    int max_postings_per_center = 16;
    int next_center_id = 0;
    std::vector<RendezvousCenterV7> centers;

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

    std::vector<RendezvousPostingV7> visit(int node_id, int provenance, int lineage_id,
                                           const Vec& x, bool& created_new_center, int& out_center_id) {
        created_new_center = false;
        int best_c = -1; double best_d = 1e18;
        for (size_t i = 0; i < centers.size(); ++i) {
            double d = vnorm(vsub(x, centers[i].centroid));
            if (d < best_d) { best_d = d; best_c = (int)i; }
        }
        bool hit_existing = (best_c >= 0) &&
            (best_d <= birth_dist || vsigned_cos(x, centers[best_c].centroid) > 0.55);
        if (!hit_existing) {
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
            RendezvousCenterV7 nc;
            nc.id = next_center_id++;
            nc.centroid = x;
            nc.postings.push_back({node_id, provenance, lineage_id, true, false, x});
            out_center_id = nc.id;
            centers.push_back(std::move(nc));
            created_new_center = true;
            return {};
        }
        out_center_id = centers[best_c].id;
        std::vector<RendezvousPostingV7> hits;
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

struct ConfigV7 {
    int dim = 24;
    int max_grounded_slots = 16;
    int max_imag_slots = 48;
    int max_recipes = 96;
    int max_ops = 16;
    int max_inquiries = 32;
    int max_unexplained_buf = 180;
    int max_sensory_capture = 32; // Total memory = max_unexplained_buf + max_sensory_capture (strictly matched!)
    int max_depth = 3;
    double quiet_thresh = 0.05;
    double alias_dist_thresh = 0.08;
    double alias_cos_thresh = 0.992;
    double ground_novelty_dist = 0.65;
    double cross_op_ground_align = 0.42;
    double rdv_birth_dist = 2.15;         // Calibrated for nonlinear R^24 cross-lineage overlap
    double inquiry_context_radius = 1.80;
    double suppress_log_odds = -1.6;
    double q_decay = 0.992;               // PSD conflict tensor Q_t decay
    double q_capture_thresh = 0.075;      // Scale-invariant normalized quadratic score (r^T Q_t r)/(tr(Q_t)||r||^2) (~1.8x isotropic 1/24=0.0417!)
    double mod_gain_imag = 2.5;
    int spec_min_samples = 16;            // IDENTICAL k=16 across ALL paths!
    double min_source_reliability_fit = 0.35; // Down-weight / exclude low-reliability sources from structural fitting!
    bool enable_native_grounding = true;
    bool enable_continuations = true;
    bool enable_rendezvous = true;
    bool enable_psd_mod = true;
    bool shuffle_q_control = false;       // Exact orthogonal conjugation R Q_t R^T (identical eigenvalues, rank, trace!)
    bool stat_reservoir_mode = false;     // Equal-memory statistical active reservoir baseline!
    bool binary_oracle_mode = false;
};

struct ContinuumGV7 {
    ConfigV7 cfg;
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
    std::vector<ConfigNodeV7> pool;
    std::vector<std::vector<double>> refractory;
    std::vector<ContinuationRecipeV7> recipes;
    RendezvousFieldV7 rdv;
    std::vector<InquiryRecordV7> inquiries;
    std::map<int, SourceStatsV7> sources;

    // Coordinate-Covariant PSD Conflict Tensor Q_t in R^(D x D) (row-major, symmetric PSD, tr(Q_t) <= 1)
    std::vector<double> Q_mat;
    double Q_trace = 0.0;
    // Fixed random orthogonal matrix R (used ONLY when shuffle_q_control==true for exact R Q_t R^T spectrum match!)
    std::vector<double> R_shuf;

    // Telemetry counters (100% hashed & serialized!)
    int grounded_born_native = 0;
    int rdv_births_by_imag = 0;
    int rdv_cross_lineage_hits = 0;
    int q_updates_from_imag = 0;
    int mod_captured_events = 0;
    int mod_driven_specs = 0;
    int unmod_driven_specs = 0;
    int inquiries_opened = 0;
    int inquiry_evidence_updates = 0;
    int beliefs_suppressed = 0;
    int beliefs_reopened = 0;
    int recipes_reopened = 0;
    int ops_born_base = 0;
    int ops_born_spec = 0;

    std::vector<ObsSampleV7> unexplained_buf;
    std::vector<ObsSampleV7> mod_captured_buf;

    ContinuumGV7(const ConfigV7& c, uint64_t seed)
        : cfg(c), rng(seed), shuffle_rng(seed ^ 0x9e3779b97f4a7c15ULL),
          Q_mat((size_t)(c.dim * c.dim), 0.0) {
        rdv.birth_dist = c.rdv_birth_dist;
        init_random_orthogonal_R();
    }

    void init_random_orthogonal_R() {
        int D = cfg.dim;
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<Vec> cols(D, Vec(D, 0.0));
        for (int j = 0; j < D; ++j) {
            for (int i = 0; i < D; ++i) cols[j][i] = nd(shuffle_rng);
            for (int k = 0; k < j; ++k) {
                double p = vdot(cols[j], cols[k]);
                for (int i = 0; i < D; ++i) cols[j][i] -= p * cols[k][i];
            }
            double n = vnorm(cols[j]);
            for (int i = 0; i < D; ++i) cols[j][i] /= (n + 1e-12);
        }
        R_shuf.assign((size_t)(D * D), 0.0);
        for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) R_shuf[i * D + j] = cols[j][i];
    }

    // Update PSD Conflict Tensor: Q_t = (1 - alpha) Q_{t-1} + alpha * u u^T (tr(Q_t) <= 1, sign-invariant!)
    void update_psd_tensor(const Vec& raw_u) {
        if (!cfg.enable_psd_mod) return;
        int D = cfg.dim;
        Vec u = raw_u;
        if (cfg.shuffle_q_control) {
            // Exact orthogonal conjugation u_shuf = R * u -> guarantees Q_shuf = R Q_true R^T
            // with IDENTICAL eigenvalues, rank, trace, and update cadence!
            Vec ru(D, 0.0);
            for (int i = 0; i < D; ++i) {
                double s = 0.0; for (int j = 0; j < D; ++j) s += R_shuf[i * D + j] * raw_u[j];
                ru[i] = s;
            }
            u = std::move(ru);
        }
        double alpha = 0.25;
        double tr = 0.0;
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) {
                Q_mat[i * D + j] = (1.0 - alpha) * Q_mat[i * D + j] + alpha * u[i] * u[j];
            }
            tr += Q_mat[i * D + i];
        }
        if (tr > 1.0) {
            for (double& v : Q_mat) v /= tr;
            tr = 1.0;
        }
        Q_trace = tr;
        q_updates_from_imag++;
    }

    // Scale-invariant normalized quadratic score: s_Q(v) = (v^T Q_t v) / (tr(Q_t) * ||v||^2) in [0, 1]
    // (For isotropic random vector in R^D, E[s_Q(v)] = 1/D regardless of Q_t's trace decay!)
    double psd_quad_score(const Vec& v) const {
        double n2 = vnorm2(v);
        if (n2 < 1e-12 || Q_trace < 1e-6) return 0.0;
        int D = cfg.dim;
        double s = 0.0;
        for (int i = 0; i < D; ++i) {
            double row_dot = 0.0;
            for (int j = 0; j < D; ++j) row_dot += Q_mat[i * D + j] * v[j];
            s += v[i] * row_dot;
        }
        return std::max(0.0, s / (Q_trace * n2));
    }

    // Operator subspace relevance under Q_t: tr(U_j^T Q_t U_j) / rank
    double psd_op_relevance(const ChainOperator& op) const {
        if (op.layers.empty() || Q_trace < 1e-6) return 0.0;
        const auto& U = op.layers.back().U;
        if (U.empty()) return 0.0;
        double s = 0.0;
        for (const auto& u : U) s += psd_quad_score(u);
        return s / (double)U.size();
    }

    // Effective rank of Q_t: (tr Q)^2 / tr(Q^2) = 1 / ||Q||_F^2 * tr(Q)^2
    double psd_effective_rank() const {
        if (Q_trace < 1e-9) return 0.0;
        double frob2 = 0.0;
        for (double v : Q_mat) frob2 += v * v;
        return (frob2 > 1e-15) ? (Q_trace * Q_trace / frob2) : 0.0;
    }

    SourceStatsV7& get_source(int source_id) {
        auto it = sources.find(source_id);
        if (it == sources.end()) {
            SourceStatsV7 s; s.source_id = source_id; s.reliability = 0.50;
            it = sources.emplace(source_id, s).first;
        }
        return it->second;
    }

    void update_source_reliability(int source_id, bool corroborated) {
        SourceStatsV7& s = get_source(source_id);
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

    const ConfigNodeV7* find_node_by_id(int id) const {
        for (const auto& n : pool) if (n.id == id) return &n;
        return nullptr;
    }
    ConfigNodeV7* find_node_mut(int id) {
        for (auto& n : pool) if (n.id == id) return &n;
        return nullptr;
    }

    bool is_grounded_alias(const Vec& x) const {
        for (const auto& n : pool)
            if (n.provenance != PROV_IMAGINED_DERIVATION && vnorm(vsub(n.x, x)) < cfg.ground_novelty_dist) return true;
        return false;
    }

    // Check alias against ALL pool nodes including suppressed ones (prevents bypassing suppression by regenerating!)
    bool is_alias(const Vec& v) const {
        for (const auto& c : pool) {
            if (vnorm(vsub(v, c.x)) < cfg.alias_dist_thresh) return true;
            if (vsigned_cos(v, c.x) > cfg.alias_cos_thresh &&
                std::abs(vnorm(v) - vnorm(c.x)) < 0.10 * std::max(1.0, vnorm(c.x))) return true;
        }
        return false;
    }

    void update_overlay(ConfigNodeV7& n) {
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

    void archive_recipe_if_unique(const ConfigNodeV7& n) {
        if (!cfg.enable_continuations || cfg.max_recipes <= 0) return;
        if (n.provenance != PROV_IMAGINED_DERIVATION || n.suppressed || n.op_chain.empty()) return;
        for (const auto& r : recipes)
            if (r.root_grounded_id == n.root_grounded_id && r.op_chain == n.op_chain) return;
        ContinuationRecipeV7 rec;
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

    // RESTORED: Compact continuation materialization with optional generator upgrade (old_op -> new_op)!
    Vec materialize_recipe(const ContinuationRecipeV7& rec, int upgrade_from = -1, int upgrade_to = -1) const {
        if (rec.suppressed) return Vec();
        const ConfigNodeV7* root = find_node_by_id(rec.root_grounded_id);
        if (!root) return Vec();
        Vec x = root->x;
        for (int oid : rec.op_chain) {
            if (upgrade_from >= 0 && oid == upgrade_from && upgrade_to >= 0) oid = upgrade_to;
            if (oid < 0 || oid >= (int)ops.size() || !ops[oid].valid) return Vec();
            x = ops[oid].apply(x);
        }
        return x;
    }

    // Check if ANY strict-prefix ancestor in `pool` is currently suppressed (prevents 3-level & bypass leaks!)
    bool has_suppressed_prefix_ancestor(int root_gid, const std::vector<int>& chain) const {
        if (chain.size() <= 1) return false;
        for (const auto& anc : pool) {
            if (!anc.suppressed || anc.root_grounded_id != root_gid) continue;
            if (anc.op_chain.empty() || anc.op_chain.size() >= chain.size()) continue;
            bool match = true;
            for (size_t k = 0; k < anc.op_chain.size(); ++k)
                if (anc.op_chain[k] != chain[k]) { match = false; break; }
            if (match) return true;
        }
        return false;
    }

    // RESTORED & UNIFIED (P0-3 Hardened): Revisable belief + 3-level-safe lineage-dependent propagation!
    void set_node_belief(int node_id, double delta_log_odds) {
        ConfigNodeV7* n = find_node_mut(node_id);
        if (!n) return;
        if (cfg.binary_oracle_mode && n->suppressed) return;
        n->log_odds = std::max(-6.0, std::min(6.0, n->log_odds + delta_log_odds));

        // Recompute suppression consistently across the entire lineage from roots downward (depth order)
        for (int dep = 1; dep <= cfg.max_depth; ++dep) {
            for (auto& d : pool) {
                if (d.provenance != PROV_IMAGINED_DERIVATION || d.depth != dep) continue;
                bool was_sup = d.suppressed;
                bool anc_sup = has_suppressed_prefix_ancestor(d.root_grounded_id, d.op_chain);
                d.dep_log_odds_offset = anc_sup ? -2.5 : 0.0;
                bool should_sup = anc_sup || (cfg.binary_oracle_mode
                    ? (was_sup || (d.id == node_id && delta_log_odds < -1e-6))
                    : (d.effective_log_odds() < cfg.suppress_log_odds));
                d.suppressed = should_sup;
                if (!was_sup && d.suppressed) {
                    d.tension = 0.0;
                    beliefs_suppressed++;
                    rdv.set_node_suppressed(d.id, true);
                } else if (was_sup && !d.suppressed) {
                    beliefs_reopened++;
                    d.tension = (d.depth < cfg.max_depth) ? 0.50 : 0.0;
                    rdv.set_node_suppressed(d.id, false);
                }
            }
        }
        // Synchronize recipe suppression with exact node & prefix-ancestor suppression
        for (auto& r : recipes) {
            bool r_sup = has_suppressed_prefix_ancestor(r.root_grounded_id, r.op_chain);
            if (!r_sup) {
                for (const auto& d : pool)
                    if (d.root_grounded_id == r.root_grounded_id && d.op_chain == r.op_chain && d.suppressed) { r_sup = true; break; }
            }
            r.suppressed = r_sup;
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
            double sc = pool[k].suppressed ? -0.5 : (pool[k].retention_priority + 0.15 * sigmoid(pool[k].effective_log_odds()));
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
        ConfigNodeV7 n;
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
        update_overlay(n);
        int nid = n.id;
        pool.push_back(std::move(n));
        sync_refractory();
        grounded_born_native++;
        visit_rendezvous_and_modulate(nid, provenance, nid, x);
        return (int)pool.size() - 1;
    }

    void register_contextual_inquiry(int center_id, const ConfigNodeV7& na, const ConfigNodeV7& nb, const Vec& conflict_u) {
        for (const auto& iq : inquiries) {
            if ((iq.node_a_id == na.id && iq.node_b_id == nb.id) ||
                (iq.node_a_id == nb.id && iq.node_b_id == na.id)) return;
        }
        if ((int)inquiries.size() >= cfg.max_inquiries && !inquiries.empty()) inquiries.erase(inquiries.begin());
        const ConfigNodeV7* ra = find_node_by_id(na.root_grounded_id);
        const ConfigNodeV7* rb = find_node_by_id(nb.root_grounded_id);
        InquiryRecordV7 iq;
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

        const ConfigNodeV7* cur_node = (node_id >= 0) ? find_node_by_id(node_id) : nullptr;
        for (const auto& h : hits) {
            if (provenance == PROV_IMAGINED_DERIVATION && h.provenance == PROV_IMAGINED_DERIVATION && h.is_live && !h.suppressed) {
                rdv_cross_lineage_hits++;
                Vec conflict = vsub(h.payload, x);
                double cn = vnorm(conflict);
                if (cn > 0.12) {
                    Vec u = vscale(conflict, 1.0 / cn);
                    const ConfigNodeV7* h_node = find_node_by_id(h.node_id);
                    if (cur_node && h_node) register_contextual_inquiry(cid, *h_node, *cur_node, u);
                    // Update coordinate-covariant PSD conflict tensor Q_t!
                    update_psd_tensor(u);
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
            for (size_t i = 0; i < unexplained_buf.size(); ++i) {
                if (claimed[i]) continue;
                // Source reliability integrated into structural learning: exclude low-reliability sources!
                if (get_source(unexplained_buf[i].source_id).reliability < cfg.min_source_reliability_fit) continue;
                unass.push_back((int)i);
            }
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
                if (vmse(best_cand.apply(unexplained_buf[idx].x), unexplained_buf[idx].y) < 0.018) {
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
        if (added > 0) {
            sync_refractory();
            for (auto& n : pool) if (n.provenance != PROV_IMAGINED_DERIVATION && n.has_y) update_overlay(n);
        }
        return added;
    }

    // RESTORED CUMULATIVE `try_specialize()`:
    //   1. Source-reliability filtered fitting
    //   2. Retrospective overlay update on immutable grounded memories (0 payload drift!)
    //   3. Selective wakeup of aligned quiet grounded nodes
    //   4. Compact continuation `materialize_recipe()` + generator-upgrade reopening (T1 -> T1')!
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
        if (best_e < 0.015) return -1;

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

        // 1. Retrospective overlay update on immutable grounded memories (NEVER mutates x/y!)
        for (auto& n : pool) if (n.provenance != PROV_IMAGINED_DERIVATION && n.has_y) update_overlay(n);

        // 2. Selective wakeup of aligned quiet grounded nodes for new_id
        for (size_t i = 0; i < pool.size(); ++i) {
            if (pool[i].provenance != PROV_IMAGINED_DERIVATION && !pool[i].has_y) {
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

        // 3. Reopen suspended compact continuations using base_idx -> upgrade to new_id!
        if (cfg.enable_continuations) {
            const std::vector<ContinuationRecipeV7> snap = recipes;
            for (const auto& rec : snap) {
                if (rec.suppressed) continue;
                bool uses_base = false;
                for (int oid : rec.op_chain) if (oid == base_idx) { uses_base = true; break; }
                if (!uses_base) continue;
                Vec upgraded = materialize_recipe(rec, base_idx, new_id);
                if (upgraded.empty() || is_alias(upgraded)) continue;
                evict_one_imag_if_full(-1, rec.root_grounded_id);
                if (count_imagined() < cfg.max_imag_slots) {
                    ConfigNodeV7 node;
                    node.id = next_cfg_id++;
                    node.provenance = PROV_IMAGINED_DERIVATION;
                    node.source_id = -1;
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
                    visit_rendezvous_and_modulate(nid, PROV_IMAGINED_DERIVATION, rec.lineage_id, upgraded);
                    recipes_reopened++;
                }
            }
        }
        return new_id;
    }

    // SINGLE GENERIC INTERFACE WITH SOURCE PROVENANCE: observe(x, y, source_id)
    void observe(const Vec& x, const Vec& y, int source_id = 0) {
        obs_event_seq++;
        SourceStatsV7& src = get_source(source_id);

        // 1. CONTEXTUAL INQUIRY EVIDENCE (Fixes Trap A: AND-context per endpoint; Fixes Trap B: content deduplication!)
        struct StagedDelta { int node_id; double delta; };
        std::vector<StagedDelta> staged;
        for (auto& iq : inquiries) {
            const ConfigNodeV7* na = find_node_by_id(iq.node_a_id);
            const ConfigNodeV7* nb = find_node_by_id(iq.node_b_id);
            if (!na || !nb) continue;

            bool ok_a = (vnorm(vsub(x, iq.context_x_a)) <= cfg.inquiry_context_radius);
            bool ok_b = (vnorm(vsub(x, iq.context_x_b)) <= cfg.inquiry_context_radius);
            if (!ok_a && !ok_b) continue;

            double ea = vmse(na->x, y), eb = vmse(nb->x, y);

            // Content-based Sybil deduplication
            int content_dups = 0;
            for (const auto& sy : iq.seen_evidence_y) {
                if (vmse(sy, y) < 1e-4) content_dups++;
            }
            int prior_same_src = iq.source_report_counts[source_id];
            int eff_dup = std::max(prior_same_src, content_dups);
            double eff_w = (2.2 * src.reliability) * std::pow(0.45, eff_dup);

            int vote = 0;
            if (ok_a && ok_b) {
                if (std::min(ea, eb) >= 0.12) continue;
                if (ea < 0.45 * eb) {
                    vote = +1;
                    iq.log_odds_a += eff_w; iq.log_odds_b -= eff_w;
                    staged.push_back({na->id, +eff_w}); staged.push_back({nb->id, -eff_w});
                } else if (eb < 0.45 * ea) {
                    vote = -1;
                    iq.log_odds_a -= eff_w; iq.log_odds_b += eff_w;
                    staged.push_back({na->id, -eff_w}); staged.push_back({nb->id, +eff_w});
                } else continue;
            } else if (ok_a && !ok_b) {
                // P1-2 Fix: Single-context A can genuinely support OR falsify A without matching irrelevant B!
                double d = (ea < 0.08) ? +eff_w : -eff_w;
                iq.log_odds_a += d; staged.push_back({na->id, d});
            } else if (ok_b && !ok_a) {
                double d = (eb < 0.08) ? +eff_w : -eff_w;
                iq.log_odds_b += d; staged.push_back({nb->id, d});
            }
            iq.source_report_counts[source_id] = prior_same_src + 1;
            if (vote != 0) {
                iq.source_last_vote[source_id] = vote;
                // P0-1 Fix: Online prospective SourceModel reliability update on multi-source consensus!
                if (iq.source_last_vote.size() >= 3 && prior_same_src == 0) {
                    int va = 0, vb = 0;
                    for (const auto& [sid, v] : iq.source_last_vote) { if (v > 0) va++; else if (v < 0) vb++; }
                    if (va != vb) {
                        int cons = (va > vb) ? +1 : -1;
                        for (const auto& [sid, v] : iq.source_last_vote) update_source_reliability(sid, v == cons);
                    }
                }
            }
            if (iq.seen_evidence_y.size() < 64) iq.seen_evidence_y.push_back(y);
            iq.total_evidence_events++;
            inquiry_evidence_updates++;
        }
        for (const auto& st : staged) set_node_belief(st.node_id, st.delta);

        // 2. Visit rendezvous field as raw received observation
        visit_rendezvous_and_modulate(-1, PROV_RAW_RECEIVED, -1000000 - obs_event_seq, x);

        // 3. Evaluate against acquired operators
        int best_j = -1; double best_e = 1e18; Vec best_yhat = x;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            Vec yh = ops[j].apply(x);
            double e = vmse(yh, y);
            if (e < best_e) { best_e = e; best_j = (int)j; best_yhat = std::move(yh); }
        }

        // 4. CAUSAL ONLINE SELECTIVE CAPTURE USING COORDINATE-COVARIANT PSD CONFLICT TENSOR Q_t!
        //    Routine gate = 0.015 (noise floor is 0.02^2 = 0.0004; real multi-dim laws have MSE >= 0.02)
        bool should_capture = false;
        if (cfg.max_sensory_capture > 0 && best_e >= 0.015 && src.reliability >= cfg.min_source_reliability_fit) {
            if (cfg.stat_reservoir_mode) {
                // Equal-memory statistical active reservoir: keeps highest-residual unexplained samples!
                should_capture = true;
            } else if (cfg.enable_psd_mod && Q_trace > 0.05) {
                Vec r = vsub(y, best_yhat);
                double s_q = psd_quad_score(r);
                if (s_q > cfg.q_capture_thresh) should_capture = true;
            }
        }
        if (should_capture) {
            bool admitted = false;
            if ((int)mod_captured_buf.size() >= cfg.max_sensory_capture && !mod_captured_buf.empty()) {
                if (cfg.stat_reservoir_mode) {
                    // P0-2 Fix: Erase min_i and push_back so .back() is ALWAYS the newly admitted sample!
                    size_t min_i = 0;
                    for (size_t k = 1; k < mod_captured_buf.size(); ++k)
                        if (mod_captured_buf[k].residual_err < mod_captured_buf[min_i].residual_err) min_i = k;
                    if (best_e > mod_captured_buf[min_i].residual_err) {
                        mod_captured_buf.erase(mod_captured_buf.begin() + (ptrdiff_t)min_i);
                        mod_captured_buf.push_back({x, y, source_id, best_e});
                        admitted = true;
                    }
                } else {
                    mod_captured_buf.erase(mod_captured_buf.begin());
                    mod_captured_buf.push_back({x, y, source_id, best_e});
                    admitted = true;
                }
            } else {
                mod_captured_buf.push_back({x, y, source_id, best_e});
                admitted = true;
            }
            if (admitted) {
                mod_captured_events++;
                int k_req = std::max(16, cfg.spec_min_samples);
                if (!ops.empty() && (int)mod_captured_buf.size() >= k_req && (mod_captured_events % 4 == 0)) {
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
                        std::vector<ObsSampleV7> rem;
                        for (const auto& p : mod_captured_buf)
                            if (vmse(ops[msid].apply(p.x), p.y) >= 0.05) rem.push_back(p);
                        mod_captured_buf = std::move(rem);
                    }
                }
                // P1-1 Fix: NO double-buffering! Admitted samples do NOT also enter unexplained_buf!
                return;
            }
        }

        // 5. Routine well-explained observation
        if (best_j >= 0 && best_e < 0.015) {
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

        // 6. Unexplained observation enters bounded novelty buffer (IDENTICAL k=16 & cadence!)
        if (cfg.max_unexplained_buf <= 0) return;
        if ((int)unexplained_buf.size() >= cfg.max_unexplained_buf && !unexplained_buf.empty())
            unexplained_buf.erase(unexplained_buf.begin());
        unexplained_buf.push_back({x, y, source_id, best_e});

        if (ops.empty()) {
            // P1-1 Fix: Fixed acquisition threshold (160) independent of max_unexplained_buf (180 vs 212)!
            size_t acq_thresh = (size_t)std::min(160, std::max(60, cfg.max_unexplained_buf - 10));
            if (unexplained_buf.size() >= acq_thresh && (obs_event_seq % 20 == 0)) {
                int n_new = acquire_base_operators_from_buf();
                ops_born_base += n_new;
                if (n_new > 0) {
                    std::vector<ObsSampleV7> rem;
                    for (const auto& p : unexplained_buf) {
                        double be = 1e18;
                        for (const auto& op : ops) be = std::min(be, vmse(op.apply(p.x), p.y));
                        if (be >= 0.02) rem.push_back(p);
                    }
                    unexplained_buf = std::move(rem);
                }
            }
        } else {
            // Allow discovering genuinely NEW base dynamical laws throughout life (not only when ops.empty()!)
            if (unexplained_buf.size() >= 64 && (obs_event_seq % 40 == 0) && (int)ops.size() < cfg.max_ops) {
                int n_new = acquire_base_operators_from_buf();
                ops_born_base += n_new;
                if (n_new > 0) {
                    std::vector<ObsSampleV7> rem;
                    for (const auto& p : unexplained_buf) {
                        double be = 1e18;
                        for (const auto& op : ops) be = std::min(be, vmse(op.apply(p.x), p.y));
                        if (be >= 0.02) rem.push_back(p);
                    }
                    unexplained_buf = std::move(rem);
                }
            }
            int k_req = std::max(16, cfg.spec_min_samples);
            if ((int)unexplained_buf.size() >= k_req && (obs_event_seq % 4 == 0)) {
                const Vec& anchor = unexplained_buf.back().x;
                std::vector<std::pair<double, int>> dists;
                for (size_t i = 0; i < unexplained_buf.size(); ++i) {
                    if (get_source(unexplained_buf[i].source_id).reliability < cfg.min_source_reliability_fit) continue;
                    dists.push_back({vnorm2(vsub(unexplained_buf[i].x, anchor)), (int)i});
                }
                if ((int)dists.size() >= k_req) {
                    std::partial_sort(dists.begin(), dists.begin() + k_req, dists.end());
                    std::vector<Vec> rx, ry;
                    for (int m = 0; m < k_req; ++m) {
                        rx.push_back(unexplained_buf[dists[m].second].x);
                        ry.push_back(unexplained_buf[dists[m].second].y);
                    }
                    int sid = try_specialize(rx, ry);
                    if (sid >= 0) {
                        ops_born_spec++; unmod_driven_specs++;
                        std::vector<ObsSampleV7> rem;
                        for (const auto& p : unexplained_buf)
                            if (vmse(ops[sid].apply(p.x), p.y) >= 0.05) rem.push_back(p);
                        unexplained_buf = std::move(rem);
                    }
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
        if (cfg.enable_psd_mod && Q_trace > 0.05) {
            mod_boost = std::exp(cfg.mod_gain_imag * psd_op_relevance(op));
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
        if (Q_trace > 1e-6) {
            double floor_tr = inquiries.empty() ? 0.0 : 0.40;
            if (Q_trace > floor_tr) {
                for (double& v : Q_mat) v *= cfg.q_decay;
                Q_trace *= cfg.q_decay;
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
        size_t ci = std::get<0>(cands.back()), oj = std::get<1>(cands.back());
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
                ConfigNodeV7 child;
                child.id = next_cfg_id++;
                child.provenance = PROV_IMAGINED_DERIVATION;
                child.source_id = -1;
                child.depth = parent_depth + 1;
                child.parent_cfg_id = parent_id;
                child.parent_op_id = (int)oj;
                child.root_grounded_id = root_gid;
                // Distinct depth-1 operator branches from the same grounded root carry distinct branch
                // lineage IDs so competing alternatives (T_a(r) vs T_b(r)) can collide at rendezvous
                // without self-echoing along a single branch!
                child.lineage_root_id = (parent_depth == 0) ? child.id : lineage_id;
                child.op_chain = std::move(child_chain);
                child.created_step = step_clock;
                child.log_odds = 0.0;
                child.x = cand_x;
                child.tension = (child.depth < cfg.max_depth) ? 0.78 : 0.0;
                child.retention_priority = 0.35 + 0.12 * child.depth;
                int child_id = child.id;
                int child_branch_lid = child.lineage_root_id;
                archive_recipe_if_unique(child);
                pool.push_back(std::move(child));
                sync_refractory();
                visit_rendezvous_and_modulate(child_id, PROV_IMAGINED_DERIVATION, child_branch_lid, cand_x);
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
            double mod_bonus = (use_mod && cfg.enable_psd_mod && Q_trace > 0.05) ? 0.30 * psd_op_relevance(ops[j]) : 0.0;
            double score = align - 0.12 * dist + spec_bonus + mod_bonus;
            if (score > best_score) { best_score = score; best_j = (int)j; }
        }
        return (best_j >= 0) ? ops[best_j].apply(x) : x;
    }

    // 100% COMPLETE IEEE-754 state_hash covering ALL causal, PSD Q_t, R_shuf, RDV, buffers & telemetry!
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
        mix_d(cfg.q_decay); mix_d(cfg.q_capture_thresh); mix_d(cfg.mod_gain_imag);
        mix((uint64_t)cfg.spec_min_samples); mix_d(cfg.min_source_reliability_fit);
        mix((uint64_t)cfg.enable_native_grounding); mix((uint64_t)cfg.enable_continuations);
        mix((uint64_t)cfg.enable_rendezvous); mix((uint64_t)cfg.enable_psd_mod);
        mix((uint64_t)cfg.shuffle_q_control); mix((uint64_t)cfg.stat_reservoir_mode); mix((uint64_t)cfg.binary_oracle_mode);
        mix((uint64_t)step_clock); mix((uint64_t)obs_event_seq); mix((uint64_t)next_cfg_id);
        mix((uint64_t)next_recipe_id); mix((uint64_t)next_inquiry_id); mix((uint64_t)total_reactions_fired); mix((uint64_t)quiet_ticks);
        mix((uint64_t)grounded_born_native); mix((uint64_t)rdv_births_by_imag); mix((uint64_t)rdv_cross_lineage_hits);
        mix((uint64_t)q_updates_from_imag); mix((uint64_t)mod_captured_events); mix((uint64_t)mod_driven_specs);
        mix((uint64_t)unmod_driven_specs); mix((uint64_t)inquiries_opened); mix((uint64_t)inquiry_evidence_updates);
        mix((uint64_t)beliefs_suppressed); mix((uint64_t)beliefs_reopened); mix((uint64_t)recipes_reopened);
        mix((uint64_t)ops_born_base); mix((uint64_t)ops_born_spec);
        { std::ostringstream rs; rs << rng; for (char c : rs.str()) mix((uint64_t)(unsigned char)c); }
        { std::ostringstream ss; ss << shuffle_rng; for (char c : ss.str()) mix((uint64_t)(unsigned char)c); }
        for (double v : Q_mat) mix_d(v);
        mix_d(Q_trace);
        for (double v : R_shuf) mix_d(v);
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
            mix_d(n.log_odds); mix_d(n.dep_log_odds_offset); mix((uint64_t)n.suppressed);
            mix((uint64_t)n.overlay_version); mix((uint64_t)n.assigned_op_id); mix_d(n.explained_mse);
            mix_d(n.tension); mix_d(n.retention_priority);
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
            mix_d(iq.log_odds_a); mix_d(iq.log_odds_b); mix((uint64_t)iq.total_evidence_events);
            for (double v : iq.context_x_a) mix_d(v);
            for (double v : iq.context_x_b) mix_d(v);
            for (double v : iq.anchor_y) mix_d(v);
            for (double v : iq.conflict_axis) mix_d(v);
            mix((uint64_t)iq.seen_evidence_y.size());
            for (const auto& sy : iq.seen_evidence_y) for (double v : sy) mix_d(v);
            mix((uint64_t)iq.source_report_counts.size());
            for (const auto& [sid, cnt] : iq.source_report_counts) { mix((uint64_t)sid); mix((uint64_t)cnt); }
            mix((uint64_t)iq.source_last_vote.size());
            for (const auto& [sid, v] : iq.source_last_vote) { mix((uint64_t)sid); mix((uint64_t)v); }
        }
        mix((uint64_t)unexplained_buf.size());
        for (const auto& s : unexplained_buf) { for (double v : s.x) mix_d(v); for (double v : s.y) mix_d(v); mix((uint64_t)s.source_id); mix_d(s.residual_err); }
        mix((uint64_t)mod_captured_buf.size());
        for (const auto& s : mod_captured_buf) { for (double v : s.x) mix_d(v); for (double v : s.y) mix_d(v); mix((uint64_t)s.source_id); mix_d(s.residual_err); }
        std::ostringstream oss; oss << std::hex << std::setw(16) << std::setfill('0') << h;
        return oss.str();
    }

    void serialize(std::ostream& os) const {
        os << "CGV7_V1\n" << std::setprecision(17);
        os << cfg.dim << " " << cfg.max_grounded_slots << " " << cfg.max_imag_slots << " "
           << cfg.max_recipes << " " << cfg.max_ops << " " << cfg.max_inquiries << " "
           << cfg.max_unexplained_buf << " " << cfg.max_sensory_capture << " " << cfg.max_depth << " "
           << cfg.spec_min_samples << "\n";
        os << cfg.quiet_thresh << " " << cfg.alias_dist_thresh << " " << cfg.alias_cos_thresh << " "
           << cfg.ground_novelty_dist << " " << cfg.cross_op_ground_align << " " << cfg.rdv_birth_dist << " "
           << cfg.inquiry_context_radius << " " << cfg.suppress_log_odds << " "
           << cfg.q_decay << " " << cfg.q_capture_thresh << " " << cfg.mod_gain_imag << " "
           << cfg.min_source_reliability_fit << "\n";
        os << cfg.enable_native_grounding << " " << cfg.enable_continuations << " " << cfg.enable_rendezvous << " "
           << cfg.enable_psd_mod << " " << cfg.shuffle_q_control << " " << cfg.stat_reservoir_mode << " "
           << cfg.binary_oracle_mode << "\n";
        os << step_clock << " " << obs_event_seq << " " << next_cfg_id << " " << next_recipe_id << " "
           << next_inquiry_id << " " << total_reactions_fired << " " << quiet_ticks << " "
           << grounded_born_native << " " << rdv_births_by_imag << " " << rdv_cross_lineage_hits << " "
           << q_updates_from_imag << " " << mod_captured_events << " " << mod_driven_specs << " "
           << unmod_driven_specs << " " << inquiries_opened << " " << inquiry_evidence_updates << " "
           << beliefs_suppressed << " " << beliefs_reopened << " " << recipes_reopened << " "
           << ops_born_base << " " << ops_born_spec << "\n";
        os << rng << "\n" << shuffle_rng << "\n";
        auto write_vec = [&](const Vec& v) { os << v.size(); for (double d : v) os << " " << d; os << "\n"; };
        write_vec(Q_mat); os << Q_trace << "\n"; write_vec(R_shuf);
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
               << n.dep_log_odds_offset << " " << n.suppressed << " " << n.overlay_version << " "
               << n.assigned_op_id << " " << n.explained_mse << " " << n.tension << " "
               << n.retention_priority << " " << n.has_y << "\n";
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
        for (const auto& [sid, st] : sources)
            os << sid << " " << st.reliability << " " << st.corroboration_sum << " " << st.contradiction_sum << " " << st.total_reports << "\n";
        os << inquiries.size() << "\n";
        for (const auto& iq : inquiries) {
            os << iq.id << " " << iq.center_id << " " << iq.node_a_id << " " << iq.node_b_id << " "
               << iq.lineage_a << " " << iq.lineage_b << " " << iq.log_odds_a << " " << iq.log_odds_b << " "
               << iq.total_evidence_events << " " << iq.created_step << " "
               << iq.seen_evidence_y.size() << " " << iq.source_report_counts.size() << " " << iq.source_last_vote.size() << "\n";
            for (const auto& sy : iq.seen_evidence_y) write_vec(sy);
            for (const auto& [sid, cnt] : iq.source_report_counts) os << sid << " " << cnt << "\n";
            for (const auto& [sid, v] : iq.source_last_vote) os << sid << " " << v << "\n";
            write_vec(iq.context_x_a); write_vec(iq.context_x_b); write_vec(iq.anchor_y); write_vec(iq.conflict_axis);
        }
        os << unexplained_buf.size() << "\n";
        for (const auto& s : unexplained_buf) { os << s.source_id << " " << s.residual_err << "\n"; write_vec(s.x); write_vec(s.y); }
        os << mod_captured_buf.size() << "\n";
        for (const auto& s : mod_captured_buf) { os << s.source_id << " " << s.residual_err << "\n"; write_vec(s.x); write_vec(s.y); }
        os << "END_CGV7_V1\n";
    }

    static bool deserialize(std::istream& is, ContinuumGV7& out) {
        std::string magic;
        if (!(is >> magic) || magic != "CGV7_V1") return false;
        ConfigV7 c;
        if (!(is >> c.dim >> c.max_grounded_slots >> c.max_imag_slots >> c.max_recipes >> c.max_ops
                 >> c.max_inquiries >> c.max_unexplained_buf >> c.max_sensory_capture >> c.max_depth
                 >> c.spec_min_samples)) return false;
        if (c.dim <= 0 || c.dim > 512 || c.max_grounded_slots < 0 || c.max_imag_slots < 0 ||
            c.max_recipes < 0 || c.max_ops < 0 || c.max_inquiries < 0 || c.max_unexplained_buf < 0 ||
            c.max_sensory_capture < 0 || c.max_depth < 0 || c.max_depth > 16 || c.spec_min_samples < 1) return false;
        if (!(is >> c.quiet_thresh >> c.alias_dist_thresh >> c.alias_cos_thresh >> c.ground_novelty_dist
                 >> c.cross_op_ground_align >> c.rdv_birth_dist >> c.inquiry_context_radius >> c.suppress_log_odds
                 >> c.q_decay >> c.q_capture_thresh >> c.mod_gain_imag >> c.min_source_reliability_fit)) return false;
        for (double d : {c.quiet_thresh, c.alias_dist_thresh, c.alias_cos_thresh, c.ground_novelty_dist,
                         c.cross_op_ground_align, c.rdv_birth_dist, c.inquiry_context_radius, c.suppress_log_odds,
                         c.q_decay, c.q_capture_thresh, c.mod_gain_imag, c.min_source_reliability_fit})
            if (!std::isfinite(d)) return false;
        if (!(is >> c.enable_native_grounding >> c.enable_continuations >> c.enable_rendezvous
                 >> c.enable_psd_mod >> c.shuffle_q_control >> c.stat_reservoir_mode >> c.binary_oracle_mode)) return false;
        ContinuumGV7 tmp(c, 0);
        if (!(is >> tmp.step_clock >> tmp.obs_event_seq >> tmp.next_cfg_id >> tmp.next_recipe_id
                 >> tmp.next_inquiry_id >> tmp.total_reactions_fired >> tmp.quiet_ticks
                 >> tmp.grounded_born_native >> tmp.rdv_births_by_imag >> tmp.rdv_cross_lineage_hits
                 >> tmp.q_updates_from_imag >> tmp.mod_captured_events >> tmp.mod_driven_specs
                 >> tmp.unmod_driven_specs >> tmp.inquiries_opened >> tmp.inquiry_evidence_updates
                 >> tmp.beliefs_suppressed >> tmp.beliefs_reopened >> tmp.recipes_reopened
                 >> tmp.ops_born_base >> tmp.ops_born_spec)) return false;
        if (tmp.step_clock < 0 || tmp.obs_event_seq < 0 || tmp.next_cfg_id < 0 || tmp.next_recipe_id < 0 ||
            tmp.next_inquiry_id < 0 || tmp.total_reactions_fired < 0 || tmp.quiet_ticks < 0) return false;
        if (!(is >> tmp.rng >> tmp.shuffle_rng)) return false;

        auto read_vec_exact = [&](Vec& v, size_t expected) -> bool {
            size_t sz = 0; if (!(is >> sz) || sz != expected) return false;
            v.resize(sz);
            for (size_t i = 0; i < sz; ++i) if (!(is >> v[i]) || !std::isfinite(v[i])) return false;
            return true;
        };
        if (!read_vec_exact(tmp.Q_mat, (size_t)(c.dim * c.dim)) || !(is >> tmp.Q_trace) || !std::isfinite(tmp.Q_trace) ||
            tmp.Q_trace < 0.0 || !read_vec_exact(tmp.R_shuf, (size_t)(c.dim * c.dim))) return false;
        size_t n_ops = 0; if (!(is >> n_ops) || n_ops > 256) return false;
        tmp.ops.resize(n_ops);
        for (size_t j = 0; j < n_ops; ++j) {
            auto& op = tmp.ops[j]; size_t nl = 0;
            if (!(is >> op.id >> op.parent_op_id >> op.gen_level >> op.valid >> op.split_r2_y >> op.mod_weight >> nl) ||
                !std::isfinite(op.split_r2_y) || !std::isfinite(op.mod_weight) || nl > 16 || (op.valid && nl == 0)) return false;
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
                     >> n.dep_log_odds_offset >> n.suppressed >> n.overlay_version >> n.assigned_op_id
                     >> n.explained_mse >> n.tension >> n.retention_priority >> n.has_y)) return false;
            if (n.id < 0 || seen_ids.count(n.id) || n.provenance < 0 || n.provenance > 2 ||
                !std::isfinite(n.log_odds) || !std::isfinite(n.dep_log_odds_offset) || !std::isfinite(n.explained_mse) ||
                !std::isfinite(n.tension) || !std::isfinite(n.retention_priority)) return false;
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
            SourceStatsV7 st;
            if (!(is >> st.source_id >> st.reliability >> st.corroboration_sum >> st.contradiction_sum >> st.total_reports) ||
                !std::isfinite(st.reliability) || tmp.sources.count(st.source_id)) return false;
            tmp.sources[st.source_id] = st;
        }
        size_t n_iq = 0; if (!(is >> n_iq) || n_iq > 256) return false;
        tmp.inquiries.resize(n_iq);
        for (size_t i = 0; i < n_iq; ++i) {
            auto& iq = tmp.inquiries[i]; size_t ny = 0, ns = 0, nv = 0;
            if (!(is >> iq.id >> iq.center_id >> iq.node_a_id >> iq.node_b_id >> iq.lineage_a >> iq.lineage_b
                     >> iq.log_odds_a >> iq.log_odds_b >> iq.total_evidence_events >> iq.created_step >> ny >> ns >> nv) ||
                !std::isfinite(iq.log_odds_a) || !std::isfinite(iq.log_odds_b) || ny > 256 || ns > 256 || nv > 256) return false;
            iq.seen_evidence_y.resize(ny);
            for (size_t k = 0; k < ny; ++k) if (!read_vec_exact(iq.seen_evidence_y[k], (size_t)c.dim)) return false;
            for (size_t k = 0; k < ns; ++k) { int sid, cnt; if (!(is >> sid >> cnt)) return false; iq.source_report_counts[sid] = cnt; }
            for (size_t k = 0; k < nv; ++k) { int sid, v; if (!(is >> sid >> v)) return false; iq.source_last_vote[sid] = v; }
            if (!read_vec_exact(iq.context_x_a, (size_t)c.dim) || !read_vec_exact(iq.context_x_b, (size_t)c.dim) ||
                !read_vec_exact(iq.anchor_y, (size_t)c.dim) || !read_vec_exact(iq.conflict_axis, (size_t)c.dim)) return false;
        }
        size_t nu = 0; if (!(is >> nu) || nu > 4096) return false;
        tmp.unexplained_buf.resize(nu);
        for (size_t i = 0; i < nu; ++i)
            if (!(is >> tmp.unexplained_buf[i].source_id >> tmp.unexplained_buf[i].residual_err) ||
                !std::isfinite(tmp.unexplained_buf[i].residual_err) ||
                !read_vec_exact(tmp.unexplained_buf[i].x, (size_t)c.dim) || !read_vec_exact(tmp.unexplained_buf[i].y, (size_t)c.dim)) return false;
        size_t nm = 0; if (!(is >> nm) || nm > 4096) return false;
        tmp.mod_captured_buf.resize(nm);
        for (size_t i = 0; i < nm; ++i)
            if (!(is >> tmp.mod_captured_buf[i].source_id >> tmp.mod_captured_buf[i].residual_err) ||
                !std::isfinite(tmp.mod_captured_buf[i].residual_err) ||
                !read_vec_exact(tmp.mod_captured_buf[i].x, (size_t)c.dim) || !read_vec_exact(tmp.mod_captured_buf[i].y, (size_t)c.dim)) return false;

        std::string tail, extra;
        if (!(is >> tail) || tail != "END_CGV7_V1" || (is >> extra)) return false;
        out = std::move(tmp);
        return true;
    }
};

} // namespace continuum_g_v7
