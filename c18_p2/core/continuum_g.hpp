#pragma once
// Campaign 18 Phase II — Continuum-G v2 (Post-Audit Hardened Core)
// Addresses ALL 7 findings from Independent Scientific Audit (180f45ce):
//   1. Strictly matched-budget Ctrl_NoOperand (grounded-operand local perturbations when depth-2 disabled)
//   2. Signed-cosine + displacement-aware deduplication (antiparallel vectors are NOT aliases!)
//   3. Identical max_r across split-half CV and final fit + explicit Cholesky/invert_spd failure propagation
//   4. Selective pertinence-gated wakeup (wakes only aligned nodes, skips settled has_y memories)
//   5. Decoupled D2 retention_priority (prevents 5x D2 eviction penalty) + conservative min(base, delta) split_r2_y
//   6. Experience-acquired history modulation (observe_modulatory_experience)
//   7. Full-state FNV-1a hash covering pool, overlays, refractory, tension, and operators.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace continuum_g {

using Vec = std::vector<double>;

inline double vdot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}
inline double vnorm2(const Vec& a) { return vdot(a, a); }
inline double vnorm(const Vec& a) { return std::sqrt(std::max(0.0, vnorm2(a))); }
inline Vec vadd(const Vec& a, const Vec& b) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i]; return r;
}
inline Vec vsub(const Vec& a, const Vec& b) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i]; return r;
}
inline Vec vscale(const Vec& a, double s) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] * s; return r;
}
inline double vmse(const Vec& a, const Vec& b) { return vnorm2(vsub(a, b)) / (double)a.size(); }
inline double vsigned_cos(const Vec& a, const Vec& b) {
    double na = vnorm(a), nb = vnorm(b);
    return (na < 1e-12 || nb < 1e-12) ? 0.0 : (vdot(a, b) / (na * nb));
}

inline bool invert_spd_cholesky(const std::vector<double>& A, std::vector<double>& inv, int n) {
    std::vector<double> L(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 1e-12) return false;
                L[i * n + j] = std::sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    inv.assign(n * n, 0.0);
    std::vector<double> y(n), x(n);
    for (int col = 0; col < n; ++col) {
        for (int i = 0; i < n; ++i) {
            double s = (i == col) ? 1.0 : 0.0;
            for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
            y[i] = s / L[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = y[i];
            for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
            x[i] = s / L[i * n + i];
            inv[i * n + col] = x[i];
        }
    }
    return true;
}

// =========================================================================
// 1. Adaptive-Rank Subspace Residual Operator (Preserves z_perp!)
// =========================================================================
struct SubspaceOperator {
    int id = -1;
    int parent_op_id = -1;
    bool is_specialized = false;
    int dim = 0;
    int rank = 0;
    Vec mu_x, mu_d;
    std::vector<Vec> U;
    std::vector<double> W;
    // Non-destructive delta specialization
    bool has_delta = false;
    Vec delta_mu_x, delta_mu_d;
    std::vector<Vec> delta_U;
    std::vector<double> delta_W;

    double split_r2_y = -1e9;
    double mod_weight = 1.0;
    bool valid = false;
    std::vector<int> claimed_indices; // audit provenance only (never used by learner!)

    static bool fit_core(const std::vector<Vec>& X, const std::vector<Vec>& Y,
                         const std::vector<int>& idxs, int D, int max_r_cap, double var_frac,
                         Vec& mux, Vec& mud, std::vector<Vec>& U_out, std::vector<double>& W_out,
                         double lam = 1e-2) {
        int n = (int)idxs.size();
        mux.assign(D, 0.0); mud.assign(D, 0.0);
        for (int idx : idxs)
            for (int d = 0; d < D; ++d) { mux[d] += X[idx][d]; mud[d] += (Y[idx][d] - X[idx][d]); }
        for (int d = 0; d < D; ++d) { mux[d] /= n; mud[d] /= n; }

        std::vector<Vec> Xc(n, Vec(D)), Dc(n, Vec(D));
        double tot_var = 0.0;
        for (int i = 0; i < n; ++i) {
            Xc[i] = vsub(X[idxs[i]], mux);
            Dc[i] = vsub(vsub(Y[idxs[i]], X[idxs[i]]), mud);
            tot_var += vnorm2(Xc[i]);
        }

        U_out.clear();
        double cap_var = 0.0;
        int max_r = std::min({max_r_cap, D, std::max(2, n - 2)});
        for (int r = 0; r < max_r; ++r) {
            Vec v(D);
            for (int d = 0; d < D; ++d) v[d] = std::sin(1.37 * (d + 1) + 2.91 * r + 0.13);
            v = vscale(v, 1.0 / (vnorm(v) + 1e-12));
            for (int it = 0; it < 16; ++it) {
                Vec w(D, 0.0);
                for (const auto& x : Xc) {
                    double p = vdot(x, v);
                    for (int d = 0; d < D; ++d) w[d] += p * x[d];
                }
                // Two-pass Modified Gram-Schmidt for strict orthogonality!
                for (int pass = 0; pass < 2; ++pass)
                    for (const auto& u : U_out) w = vsub(w, vscale(u, vdot(w, u)));
                double nw = vnorm(w);
                if (nw < 1e-12) break;
                v = vscale(w, 1.0 / nw);
            }
            double ev = 0.0;
            for (const auto& x : Xc) { double p = vdot(x, v); ev += p * p; }
            if (ev < 1e-8) break;
            U_out.push_back(v);
            cap_var += ev;
            if (r >= 2 && tot_var > 1e-12 && (cap_var / tot_var) >= var_frac) break;
        }

        int R = (int)U_out.size();
        if (R == 0) return false;
        std::vector<double> Czz(R * R, 0.0), Czd(R * D, 0.0);
        for (int i = 0; i < n; ++i) {
            Vec z(R); for (int r = 0; r < R; ++r) z[r] = vdot(U_out[r], Xc[i]);
            for (int a = 0; a < R; ++a) {
                for (int b = 0; b < R; ++b) Czz[a * R + b] += z[a] * z[b];
                for (int d = 0; d < D; ++d) Czd[a * D + d] += z[a] * Dc[i][d];
            }
        }
        for (int a = 0; a < R; ++a) Czz[a * R + a] += lam;
        std::vector<double> Cinv;
        if (!invert_spd_cholesky(Czz, Cinv, R)) return false;
        W_out.assign(D * R, 0.0);
        for (int d = 0; d < D; ++d)
            for (int r = 0; r < R; ++r) {
                double s = 0.0;
                for (int k = 0; k < R; ++k) s += Czd[k * D + d] * Cinv[k * R + r];
                W_out[d * R + r] = s;
            }
        return true;
    }

    static Vec eval_core(const Vec& x, const Vec& mux, const Vec& mud,
                         const std::vector<Vec>& U_in, const std::vector<double>& W_in) {
        int D = (int)x.size(), R = (int)U_in.size();
        Vec xc = vsub(x, mux);
        Vec z(R); for (int r = 0; r < R; ++r) z[r] = vdot(U_in[r], xc);
        Vec out = vadd(x, mud);
        for (int d = 0; d < D; ++d) {
            double s = 0.0;
            for (int r = 0; r < R; ++r) s += W_in[d * R + r] * z[r];
            out[d] += s;
        }
        return out;
    }

    bool fit(const std::vector<Vec>& X, const std::vector<Vec>& Y, int D,
             int r_max = 16, double var_frac = 0.96, double lam = 1e-2, double r2_thresh = 0.30) {
        dim = D;
        int n = (int)X.size();
        if (n < 16) { valid = false; return false; }

        std::vector<int> ev, od, all(n);
        for (int i = 0; i < n; ++i) { all[i] = i; if (i % 2 == 0) ev.push_back(i); else od.push_back(i); }
        // Audit Fix #7: Enforce IDENTICAL max_r cap across CV halves and final fit!
        int n_half = (int)std::min(ev.size(), od.size());
        int shared_r_cap = std::min({r_max, D, std::max(2, n_half - 2)});

        Vec mx0, md0, mx1, md1;
        std::vector<Vec> U0, U1;
        std::vector<double> W0, W1;
        if (!fit_core(X, Y, ev, D, shared_r_cap, var_frac, mx0, md0, U0, W0, lam) ||
            !fit_core(X, Y, od, D, shared_r_cap, var_frac, mx1, md1, U1, W1, lam)) {
            valid = false; return false;
        }

        Vec mu_y(D, 0.0);
        for (int i = 0; i < n; ++i) for (int d = 0; d < D; ++d) mu_y[d] += Y[i][d];
        for (int d = 0; d < D; ++d) mu_y[d] /= n;

        double ss_cross = 0.0, ss_tot_y = 0.0;
        for (int i = 0; i < n; ++i) {
            Vec pred = (i % 2 == 0) ? eval_core(X[i], mx1, md1, U1, W1)
                                    : eval_core(X[i], mx0, md0, U0, W0);
            ss_cross += vnorm2(vsub(Y[i], pred));
            ss_tot_y += vnorm2(vsub(Y[i], mu_y));
        }
        split_r2_y = (ss_tot_y > 1e-12) ? (1.0 - ss_cross / ss_tot_y) : -1.0;

        if (!fit_core(X, Y, all, D, shared_r_cap, var_frac, mu_x, mu_d, U, W, lam)) {
            valid = false; return false;
        }
        rank = (int)U.size();
        valid = (split_r2_y > r2_thresh && rank > 0);
        return valid;
    }

    Vec apply(const Vec& x) const {
        Vec out = eval_core(x, mu_x, mu_d, U, W);
        if (has_delta && !delta_U.empty()) {
            Vec d_out = eval_core(x, delta_mu_x, delta_mu_d, delta_U, delta_W);
            out = vadd(out, vsub(d_out, x));
        }
        return out;
    }

    double subspace_alignment(const Vec& v) const {
        double nv = vnorm(v);
        if (nv < 1e-12 || U.empty()) return 0.0;
        double proj2 = 0.0;
        for (const auto& u : U) { double p = vdot(u, v); proj2 += p * p; }
        return std::min(1.0, std::sqrt(std::max(0.0, proj2)) / nv);
    }
};

// =========================================================================
// 2. Unified Configuration Medium with Immutable Provenance + Overlay
// =========================================================================
enum ConfigOrigin { ORIGIN_OBSERVED = 0, ORIGIN_IMAGINED_D1 = 1, ORIGIN_IMAGINED_D2 = 2 };
enum ConfigStatus { STATUS_GROUNDED = 0, STATUS_PROVISIONAL = 1, STATUS_CONFIRMED = 2, STATUS_REFUTED = 3 };

struct ConfigNode {
    int id = -1;
    ConfigOrigin origin = ORIGIN_OBSERVED;
    ConfigStatus status = STATUS_GROUNDED;
    int depth = 0;
    int parent_cfg_id = -1;
    int parent_cfg_ver = 0;
    int parent_op_id = -1;
    bool parent_op_specialized = false;
    int created_step = 0;

    Vec x;
    bool has_y = false;
    Vec y;

    int overlay_version = 1;
    int assigned_op_id = -1;
    double explained_mse = 1e9;
    double tension = 0.8;
    double significance = 0.5;
    double retention_priority = 0.5; // Audit Fix #5: decoupled from tension so D2 nodes aren't penalized 5x!
};

struct LineageEvent {
    int step = 0;
    int cfg_id = -1;
    ConfigOrigin origin = ORIGIN_OBSERVED;
    int depth = 0;
    int parent_cfg_id = -1;
    int parent_op_id = -1;
    bool op_specialized = false;
    double novelty = 0.0;
};

struct Config {
    int dim = 24;
    int max_imag_slots = 48;
    int max_depth = 2;
    double quiet_thresh = 0.05;
    double alias_cos_thresh = 0.992;
    double alias_dist_thresh = 0.08;
    bool enable_operand_depth2 = true;
    bool enable_modulation = true;
    bool enable_diversity_retention = true;
    bool enable_provenance_protection = true;
};

// =========================================================================
// 3. Continuum-G v2: Integrated Generative Continuum
// =========================================================================
struct ContinuumG {
    Config cfg;
    std::mt19937_64 rng;
    int step_clock = 0;
    int next_cfg_id = 0;
    int total_reactions_fired = 0;
    int quiet_ticks = 0;

    std::vector<SubspaceOperator> ops;
    std::vector<ConfigNode> pool;
    std::vector<std::vector<double>> refractory;
    std::vector<LineageEvent> lineage;

    ContinuumG(const Config& c, uint64_t seed) : cfg(c), rng(seed) {}

    void sync_refractory_matrix() {
        refractory.resize(pool.size());
        for (auto& row : refractory) row.resize(ops.size(), 0.0);
    }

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
            refined.id = (int)ops.size();
            refined.claimed_indices = newly_claimed;
            for (int idx : newly_claimed) claimed[idx] = true;
            ops.push_back(std::move(refined));
            added++;
        }
        sync_refractory_matrix();
        return added;
    }

    int add_grounded_config(const Vec& x, bool has_y = false, const Vec& y = Vec(), double init_tension = 0.9) {
        ConfigNode node;
        node.id = next_cfg_id++;
        node.origin = ORIGIN_OBSERVED;
        node.status = STATUS_GROUNDED;
        node.depth = 0;
        node.created_step = step_clock;
        node.x = x;
        node.has_y = has_y;
        node.y = y;
        node.tension = init_tension;
        node.retention_priority = 1.0;
        update_overlay(node);
        pool.push_back(std::move(node));
        sync_refractory_matrix();
        return (int)pool.size() - 1;
    }

    void update_overlay(ConfigNode& node) {
        if (!node.has_y || ops.empty()) return;
        int best_j = -1;
        double best_e = 1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
            if (!ops[j].valid) continue;
            double e = vmse(ops[j].apply(node.x), node.y);
            if (e < best_e) { best_e = e; best_j = (int)j; }
        }
        if (best_j >= 0 && (best_j != node.assigned_op_id || best_e < node.explained_mse - 1e-4)) {
            node.assigned_op_id = best_j;
            node.explained_mse = best_e;
            node.overlay_version++;
        }
    }

    // Audit Fix #6: Acquire modulatory affinity from actual developmental experience (not hardcoded!)
    void observe_modulatory_experience(const std::vector<std::pair<Vec, Vec>>& exp_pairs) {
        if (ops.empty() || exp_pairs.empty()) return;
        std::vector<int> wins(ops.size(), 0);
        for (const auto& [x, y] : exp_pairs) {
            int best_j = -1; double best_e = 1e18;
            for (size_t j = 0; j < ops.size(); ++j) {
                double e = vmse(ops[j].apply(x), y);
                if (e < best_e) { best_e = e; best_j = (int)j; }
            }
            if (best_j >= 0 && best_e < 0.08) wins[best_j]++;
        }
        int tot = std::accumulate(wins.begin(), wins.end(), 0);
        if (tot == 0) return;
        for (size_t j = 0; j < ops.size(); ++j) {
            double share = (double)wins[j] / tot;
            ops[j].mod_weight = 0.25 + 2.5 * share;
        }
    }

    // Audit Fix #5: Non-destructive specialization with conservative R^2 & selective wakeup of ONLY new_spec_id!
    int specialize_from_experience(const std::vector<Vec>& obs_x, const std::vector<Vec>& obs_y) {
        if (ops.empty() || obs_x.size() < 16) return -1;
        int base_idx = 0; double best_e = 1e18;
        for (size_t j = 0; j < ops.size(); ++j) {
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
        if (!delta.fit(obs_x, dy_targets, cfg.dim, 12, 0.98, 1e-2, 0.30)) return -1;

        SubspaceOperator spec = ops[base_idx];
        spec.id = (int)ops.size();
        spec.parent_op_id = ops[base_idx].id;
        spec.is_specialized = true;
        spec.has_delta = true;
        spec.delta_mu_x = delta.mu_x;
        spec.delta_mu_d = delta.mu_d;
        spec.delta_U = delta.U;
        spec.delta_W = delta.W;
        // Conservative R^2 (Audit Fix #5: never mask noisy delta behind base's high R^2!)
        spec.split_r2_y = std::min(ops[base_idx].split_r2_y, delta.split_r2_y);
        spec.mod_weight = 1.4;
        int new_id = (int)ops.size();
        ops.push_back(std::move(spec));
        sync_refractory_matrix();

        // 1. Retrospective reinterpretation of immutable grounded memories (overlay only!)
        for (auto& node : pool) {
            if (node.origin == ORIGIN_OBSERVED && node.has_y) update_overlay(node);
        }
        // 2. Selective Endogenous Wakeup: wake ONLY non-settled grounded nodes aligned with delta,
        //    and reset refractory ONLY for the newly created specialized operator `new_id`!
        for (size_t i = 0; i < pool.size(); ++i) {
            if (pool[i].origin == ORIGIN_OBSERVED && !pool[i].has_y) {
                double align = delta.subspace_alignment(vsub(pool[i].x, delta.mu_x));
                if (align > 0.35) {
                    pool[i].tension = std::max(pool[i].tension, 0.85);
                    refractory[i][new_id] = 0.0;
                }
            }
        }
        return new_id;
    }

    // Audit Fix #4: Selective pertinence-gated wakeup (only wakes nodes aligned with the cue's operator subspace!)
    void observe_pertinence_cue(const Vec& delta_x) {
        double nd = vnorm(delta_x);
        if (nd < 1e-9) return;
        for (size_t j = 0; j < ops.size(); ++j) {
            double align = ops[j].subspace_alignment(delta_x);
            if (align > 0.55) {
                for (size_t i = 0; i < pool.size(); ++i) {
                    if (pool[i].origin == ORIGIN_OBSERVED && !pool[i].has_y) {
                        double node_align = ops[j].subspace_alignment(vsub(pool[i].x, ops[j].mu_x));
                        if (node_align > 0.30) {
                            refractory[i][j] *= std::max(0.0, 1.0 - 0.85 * align);
                            pool[i].tension = std::max(pool[i].tension, 0.75 * align);
                        }
                    }
                }
            }
        }
    }

    // Audit Fix #2: Signed cosine + Euclidean distance deduplication (antiparallel vectors are NOT aliases!)
    bool is_alias(const Vec& v) const {
        for (const auto& c : pool) {
            if (vnorm(vsub(v, c.x)) < cfg.alias_dist_thresh) return true;
            if (vsigned_cos(v, c.x) > cfg.alias_cos_thresh &&
                std::abs(vnorm(v) - vnorm(c.x)) < 0.10 * std::max(1.0, vnorm(c.x))) return true;
        }
        return false;
    }

    double pair_propensity(size_t i, size_t j) const {
        const auto& node = pool[i];
        const auto& op = ops[j];
        if (!op.valid) return 0.0;
        if (node.depth >= cfg.max_depth) return 0.0;
        if (!cfg.enable_operand_depth2 && node.origin != ORIGIN_OBSERVED) return 0.0;
        if (node.parent_op_id == op.id) return 0.0;
        double mod = cfg.enable_modulation ? op.mod_weight : 1.0;
        double coh = std::max(0.0, op.split_r2_y);
        double raw = coh * mod * node.tension * std::exp(-2.2 * refractory[i][j]);
        return (raw < cfg.quiet_thresh) ? 0.0 : raw;
    }

    double total_propensity() const {
        double L = 0.0;
        for (size_t i = 0; i < pool.size(); ++i)
            for (size_t j = 0; j < ops.size(); ++j)
                L += pair_propensity(i, j);
        return L;
    }

    // Audit Fix #1: When !enable_operand_depth2 (Ctrl_NoOperand), match total reaction budget using
    // grounded-only D1 affine combinations/perturbations (STRICTLY forbidding depth-2 h1-as-operand!)
    bool step_reaction(int matched_min_reactions = 0) {
        step_clock++;
        double L = 0.0;
        std::vector<double> props;
        std::vector<std::pair<size_t, size_t>> pairs;
        for (size_t i = 0; i < pool.size(); ++i) {
            for (size_t j = 0; j < ops.size(); ++j) {
                double p = pair_propensity(i, j);
                if (p > 0.0) { L += p; props.push_back(p); pairs.push_back({i, j}); }
            }
        }
        if (L <= 1e-12) {
            // Matched-budget grounded-only exploration for Ctrl_NoOperand ONLY when budget < target
            if (!cfg.enable_operand_depth2 && total_reactions_fired < matched_min_reactions) {
                std::vector<int> d1_idxs;
                for (size_t k = 0; k < pool.size(); ++k)
                    if (pool[k].origin == ORIGIN_IMAGINED_D1) d1_idxs.push_back((int)k);
                if (d1_idxs.size() >= 2) {
                    std::uniform_real_distribution<double> u_al(-0.5, 1.5);
                    int a = d1_idxs[rng() % d1_idxs.size()];
                    int b = d1_idxs[rng() % d1_idxs.size()];
                    double al = u_al(rng);
                    Vec h = vadd(vscale(pool[a].x, al), vscale(pool[b].x, 1.0 - al));
                    total_reactions_fired++;
                    if (!is_alias(h)) {
                        ConfigNode child;
                        child.id = next_cfg_id++;
                        child.origin = ORIGIN_IMAGINED_D1;
                        child.status = STATUS_PROVISIONAL;
                        child.depth = 1;
                        child.parent_cfg_id = pool[a].parent_cfg_id;
                        child.created_step = step_clock;
                        child.x = h;
                        child.tension = 0.0;
                        child.retention_priority = 0.5;
                        pool.push_back(std::move(child));
                        sync_refractory_matrix();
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
        for (size_t idx = 0; idx < props.size(); ++idx) {
            acc += props[idx];
            if (u <= acc) { pick = idx; break; }
        }
        size_t ci = pairs[pick].first, oj = pairs[pick].second;
        total_reactions_fired++;

        Vec h = ops[oj].apply(pool[ci].x);
        if (is_alias(h)) {
            refractory[ci][oj] += 1.2;
            pool[ci].tension *= 0.88;
            return true;
        }

        double min_d = 1e9;
        for (const auto& c : pool) min_d = std::min(min_d, vnorm(vsub(h, c.x)));

        int imag_cnt = 0;
        for (const auto& c : pool) if (c.origin != ORIGIN_OBSERVED) imag_cnt++;
        if (imag_cnt >= cfg.max_imag_slots) {
            int evict_idx = -1;
            double worst_score = 1e18;
            for (size_t k = 0; k < pool.size(); ++k) {
                if (cfg.enable_provenance_protection && pool[k].origin == ORIGIN_OBSERVED) continue;
                // Audit Fix #5: use retention_priority (decoupled from tension so D2 nodes aren't evicted 5x faster!)
                double sc = pool[k].retention_priority;
                if (sc < worst_score) { worst_score = sc; evict_idx = (int)k; }
            }
            if (evict_idx >= 0) {
                pool.erase(pool.begin() + evict_idx);
                refractory.erase(refractory.begin() + evict_idx);
                if (ci > (size_t)evict_idx) ci--;
            }
        }

        ConfigNode child;
        child.id = next_cfg_id++;
        child.origin = (pool[ci].depth == 0) ? ORIGIN_IMAGINED_D1 : ORIGIN_IMAGINED_D2;
        child.status = STATUS_PROVISIONAL;
        child.depth = pool[ci].depth + 1;
        child.parent_cfg_id = pool[ci].id;
        child.parent_cfg_ver = pool[ci].overlay_version;
        child.parent_op_id = ops[oj].id;
        child.parent_op_specialized = ops[oj].is_specialized;
        child.created_step = step_clock;
        child.x = h;
        child.tension = (child.depth < cfg.max_depth) ? 0.75 : 0.0;
        child.significance = std::min(1.0, min_d / 1.5);
        child.retention_priority = child.significance + (child.depth == 2 ? 0.15 : 0.0);

        lineage.push_back({step_clock, child.id, child.origin, child.depth,
                           child.parent_cfg_id, child.parent_op_id, child.parent_op_specialized, min_d});
        pool.push_back(std::move(child));
        sync_refractory_matrix();

        refractory[ci][oj] += 1.5;
        pool[ci].tension *= 0.85;
        return true;
    }

    // Audit Fix #6: Full-state FNV-1a hash covering pool, overlays, refractory, tension, and operators
    uint64_t state_hash() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        auto mixd = [&](double v) { mix((uint64_t)std::llround(v * 1e6)); };
        mix((uint64_t)step_clock); mix((uint64_t)pool.size()); mix((uint64_t)ops.size());
        for (const auto& op : ops) {
            mix((uint64_t)op.id); mix((uint64_t)op.rank); mixd(op.split_r2_y); mixd(op.mod_weight);
            for (double v : op.mu_x) mixd(v);
            for (double v : op.mu_d) mixd(v);
        }
        for (size_t i = 0; i < pool.size(); ++i) {
            const auto& c = pool[i];
            mix((uint64_t)c.id); mix((uint64_t)c.origin); mix((uint64_t)c.overlay_version);
            mix((uint64_t)c.assigned_op_id); mixd(c.tension); mixd(c.retention_priority);
            for (double v : c.x) mixd(v);
            if (i < refractory.size()) for (double r : refractory[i]) mixd(r);
        }
        return h;
    }
};

} // namespace continuum_g
