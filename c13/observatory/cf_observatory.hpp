#pragma once
// Campaign 13 — Strictly Read-Only Passive Observatory for Continuum-F
// Operates exclusively on HostSnapshot copies — ZERO mutation of the living GPU medium!

#include "../core/cf_medium.hpp"
#include "../worlds/cf_world_gen.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace cf {

struct ProbeReport {
    double era1_ret_mse = 0.0;
    double era2_ret_mse = 0.0;
    double contra_both_mse = 0.0;  // max(err_pos, err_neg) — small ONLY if BOTH competing fibers preserved!
    double doubt_contra = 0.0;
    double doubt_consistent = 0.0;
    double info_need_align = 0.0;  // |cos(twin_diff, v_struct)|
    double era4_meta_mse = 0.0;
    int cross_exp_bridges = 0;     // endogenously discovered intertwiners with tension < 0.08
    double best_bridge_tension = 1.0;
    double bridge_comm_err = 1.0;  // held-out commutative-square error ||C(A1 x) - A2(C x)||^2 / ||C x||^2
};

class PassiveObservatory {
public:
    static LiveStats summarize_ro(const HostSnapshot& h) {
        LiveStats st;
        st.elapsed_physical_sec = h.elapsed_physical_sec;
        st.total_obs = h.total_obs;
        st.total_endo_rounds = h.total_endo_rounds;
        st.total_endo_active_updates = h.total_endo_active_updates;
        st.active_queue_len = h.q_curr_len;

        double sum_k = 0.0, sum_d = 0.0, sum_lw = 0.0, sum_t = 0.0;
        int n_inter = 0;
        for (int k = 0; k < h.K; ++k) {
            if (!std::isfinite(h.s[k]) || !std::isfinite(h.kappa[k]) || !std::isfinite(h.doubt[k]))
                st.all_finite = false;
            if (h.role[k] == ROLE_FREE) continue;
            st.active_charts++;
            if (h.role[k] == ROLE_EMPIRICAL) st.empirical_charts++;
            if (h.role[k] == ROLE_FIBER_TWIN) st.fiber_twins++;
            if (h.role[k] == ROLE_INTERTWINER) {
                st.intertwiners++;
                n_inter++;
                sum_t += h.tension[k];
                if (h.tension[k] < 0.08f) st.resolved_bridges++;
            }
            sum_k += h.kappa[k];
            sum_d += h.doubt[k];
            if (h.doubt[k] > st.max_doubt) st.max_doubt = h.doubt[k];
            sum_lw += h.lens_w[k];
        }
        if (st.active_charts > 0) {
            st.mean_kappa = (float)(sum_k / st.active_charts);
            st.mean_doubt = (float)(sum_d / st.active_charts);
            st.mean_lens_w = (float)(sum_lw / st.active_charts);
        }
        if (n_inter > 0) st.mean_tension = (float)(sum_t / n_inter);
        return st;
    }

    static void predict_chart_ro(const HostSnapshot& h, int k, const float* x, float* y) {
        float dx[D], udx[D];
        const float* c = &h.center[k * D];
        const float* b = &h.b[k * D];
        for (int i = 0; i < D; ++i) dx[i] = x[i] - c[i];
        slr_apply(h.s[k], &h.L[k * D * R], &h.R_mat[k * D * R], dx, udx);
        for (int i = 0; i < D; ++i) y[i] = c[i] + udx[i] + b[i];
    }

    static float best_fiber_err2_ro(const HostSnapshot& h, const float* x, const float* y) {
        float best = 1e30f;
        int nearest = -1;
        float best_cd = 1e30f;
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_EMPIRICAL && h.role[k] != ROLE_FIBER_TWIN) continue;
            float cd = vec_dist2(x, &h.center[k * D]);
            if (cd < best_cd) { best_cd = cd; nearest = k; }
            if (cd > 25.0f) continue;
            float p[D];
            predict_chart_ro(h, k, x, p);
            float e2 = vec_dist2(y, p);
            if (e2 < best) best = e2;
        }
        if (best >= 1e29f && nearest >= 0) {
            float p[D];
            predict_chart_ro(h, nearest, x, p);
            best = vec_dist2(y, p);
        }
        return best;
    }

    static ProbeReport evaluate_world_ro(const HostSnapshot& h, const MultiEraWorld64& w) {
        ProbeReport rep;
        auto mean_mse = [&](const std::vector<Obs64>& ps) {
            double s = 0.0;
            for (const auto& p : ps) s += best_fiber_err2_ro(h, p.x.v, p.y.v) / (double)D;
            return s / (double)ps.size();
        };
        rep.era1_ret_mse = mean_mse(w.probe_era1);
        rep.era2_ret_mse = mean_mse(w.probe_era2);
        double ep = mean_mse(w.probe_contra_pos);
        double en = mean_mse(w.probe_contra_neg);
        rep.contra_both_mse = std::max(ep, en);
        rep.era4_meta_mse = mean_mse(w.probe_era4);

        // Epistemic doubt contrast: contradictory region c3 vs consistent region c1
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_EMPIRICAL && h.role[k] != ROLE_FIBER_TWIN) continue;
            if (vec_dist2(w.c3.v, &h.center[k * D]) < 9.0f)
                rep.doubt_contra = std::max(rep.doubt_contra, (double)h.doubt[k]);
            if (vec_dist2(w.c1.v, &h.center[k * D]) < 9.0f)
                rep.doubt_consistent = std::max(rep.doubt_consistent, (double)h.doubt[k]);
        }

        // Emergent information-need alignment at c3 (difference between competing twin fibers!)
        float best_gap = 0.0f;
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_EMPIRICAL && h.role[k] != ROLE_FIBER_TWIN) continue;
            int tw = h.twin_idx[k];
            if (tw < 0 || tw >= h.K) continue;
            if (vec_dist2(w.c3.v, &h.center[k * D]) > 9.0f) continue;
            float y1[D], y2[D], diff[D];
            predict_chart_ro(h, k, w.c3.v, y1);
            predict_chart_ro(h, tw, w.c3.v, y2);
            for (int i = 0; i < D; ++i) diff[i] = y1[i] - y2[i];
            float g = vec_norm(diff);
            if (g > best_gap) {
                best_gap = g;
                rep.info_need_align = std::fabs(vec_dot(diff, w.v_struct.v)) / (g + 1e-8f);
            }
        }

        // Cross-experience endogenous bridges (STRICT non-trivial cross-domain audit!)
        // Normalizes ||C(A_src x) - A_dst(C x)||^2 by the trivial C=I baseline ||(A_src - A_dst) x||^2
        // so a trivial identity map scores 1.000 (NEVER 0.000!), and requires distinct domains!
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_INTERTWINER) continue;
            int src = h.rel_src[k], dst = h.rel_dst[k];
            if (src < 0 || dst < 0 || src >= h.K || dst >= h.K) continue;
            if (vec_dist2(&h.center[src * D], &h.center[dst * D]) < 18.0f) continue; // must be distinct domains!
            double num = 0.0, den_id = 0.0, norm_c = 0.0, norm_x = 0.0;
            // Evaluate on src's true active subspace (columns of Q1 or R_src) so 100% of probe is non-trivial!
            for (int t = 0; t < R; ++t) {
                float dx[D], Ax[D], Bx[D], CAx[D], Cx[D], BCx[D];
                float nx2 = 0.0f;
                for (int i = 0; i < D; ++i) {
                    dx[i] = h.R_mat[src * D * R + i * R + t];
                    nx2 += dx[i] * dx[i];
                }
                if (nx2 < 1e-8f) continue;
                float inv = 1.0f / std::sqrt(nx2);
                for (int i = 0; i < D; ++i) dx[i] *= inv;
                slr_apply(h.s[src], &h.L[src * D * R], &h.R_mat[src * D * R], dx, Ax);
                slr_apply(h.s[dst], &h.L[dst * D * R], &h.R_mat[dst * D * R], dx, Bx);
                slr_apply(h.s[k], &h.L[k * D * R], &h.R_mat[k * D * R], Ax, CAx);
                slr_apply(h.s[k], &h.L[k * D * R], &h.R_mat[k * D * R], dx, Cx);
                slr_apply(h.s[dst], &h.L[dst * D * R], &h.R_mat[dst * D * R], Cx, BCx);
                num += vec_dist2(CAx, BCx);
                den_id += vec_dist2(Ax, Bx);
                norm_c += vec_norm2(Cx);
                norm_x += vec_norm2(dx);
            }
            // Reject collapsed C -> 0 (must preserve energy: norm_c / norm_x > 0.50)
            double ratio = (den_id > 1e-6 && norm_c > 0.50 * norm_x) ? (num / den_id) : 1.0;
            if (ratio < 0.35) rep.cross_exp_bridges++;
            if (ratio < rep.bridge_comm_err) {
                rep.bridge_comm_err = ratio;
                rep.best_bridge_tension = h.tension[k];
            }
        }
        return rep;
    }

    // Verify bit-exact equivalence across two HostSnapshots (for crash-safe cold-restart drill!)
    static int count_bit_mismatches(const HostSnapshot& a, const HostSnapshot& b, double& max_abs_diff) {
        int mm = 0;
        max_abs_diff = 0.0;
        auto cmpf = [&](const std::vector<float>& va, const std::vector<float>& vb) {
            for (size_t i = 0; i < va.size(); ++i) {
                if (va[i] != vb[i]) {
                    mm++;
                    double d = std::fabs((double)va[i] - (double)vb[i]);
                    if (d > max_abs_diff) max_abs_diff = d;
                }
            }
        };
        cmpf(a.s, b.s); cmpf(a.L, b.L); cmpf(a.R_mat, b.R_mat);
        cmpf(a.b, b.b); cmpf(a.center, b.center); cmpf(a.h, b.h);
        cmpf(a.omega_dir, b.omega_dir); cmpf(a.lens_q, b.lens_q); cmpf(a.lens_w, b.lens_w);
        cmpf(a.kappa, b.kappa); cmpf(a.rho, b.rho); cmpf(a.doubt, b.doubt);
        cmpf(a.trace_err, b.trace_err); cmpf(a.tension, b.tension);
        return mm;
    }
};

} // namespace cf
