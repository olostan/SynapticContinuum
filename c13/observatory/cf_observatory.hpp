#pragma once
// Campaign 14 — Strictly Read-Only Passive Observatory & Native Port Evaluators for Continuum-F v3
// Operates exclusively on HostSnapshot copies — ZERO mutation of the living GPU medium!
// Separates:
//   - sealed_prospective_forecast_ro(h, z_curr): genuine prospective forecast BEFORE seeing z_{t+1}
//   - extract_native_inquiry_ro(h): native epistemic inquiry emitted purely from committed medium state
//   - best_fiber_err2_ro(h, x, y): oracle branch-coverage MSE (multi-hypothesis coverage diagnostic)
//   - count_bit_mismatches: exact byte-level memcmp across ALL consequential buffers + config + queue

#include "../core/cf_medium.hpp"
#include "../worlds/cf_world_gen.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace cf {

struct ProbeReport {
    double era1_ret_mse = 0.0;        // oracle branch-coverage MSE
    double era2_ret_mse = 0.0;        // oracle branch-coverage MSE
    double contra_both_mse = 0.0;     // max(oracle_cov_pos, oracle_cov_neg)
    double doubt_contra = 0.0;
    double doubt_consistent = 0.0;
    double info_need_align = 0.0;     // |cos(twin_diff, v_struct)|
    double era4_meta_mse = 0.0;       // oracle branch-coverage MSE
    int cross_exp_bridges = 0;        // qualifying cross-domain bridges with ratio < 0.35
    double best_bridge_tension = 1.0;
    double bridge_comm_err = 1.0;     // best qualifying cross-domain bridge ratio vs C=I (1.0 if none)
};

class PassiveObservatory {
public:
    static bool check_all_finite_ro(const HostSnapshot& h) {
        auto chk = [](const std::vector<float>& v) {
            for (float x : v) if (!std::isfinite(x)) return false;
            return true;
        };
        return chk(h.s) && chk(h.L) && chk(h.R_mat) && chk(h.b) && chk(h.center) &&
               chk(h.h) && chk(h.omega_dir) && chk(h.lens_q) && chk(h.lens_w) &&
               chk(h.gate_w) && chk(h.anc_x) && chk(h.anc_y) && chk(h.kappa) &&
               chk(h.rho) && chk(h.doubt) && chk(h.trace_err) && chk(h.tension) &&
               chk(h.refractory) && chk(h.sig) && chk(h.src_claim_sign) &&
               chk(h.h_live) && chk(h.last_z) && chk(h.source_cred);
    }

    static LiveStats summarize_ro(const HostSnapshot& h) {
        LiveStats st;
        st.elapsed_physical_sec = h.elapsed_physical_sec;
        st.total_obs = h.total_obs;
        st.total_endo_rounds = h.total_endo_rounds;
        st.total_endo_active_updates = h.total_endo_active_updates;
        st.capacity_exhausted_events = h.capacity_exhausted_events;
        st.retro_spawns = h.retro_spawns;
        st.consolidations = h.consolidations;
        st.active_queue_len = h.q_curr_len;
        st.all_finite = check_all_finite_ro(h);

        double sum_k = 0.0, sum_d = 0.0, sum_lw = 0.0, sum_t = 0.0;
        int n_inter = 0;
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] == ROLE_FREE) continue;
            st.active_charts++;
            if (h.role[k] == ROLE_EMPIRICAL) st.empirical_charts++;
            if (h.role[k] == ROLE_FIBER_TWIN) {
                st.fiber_twins++;
                if (h.grounded[k]) st.grounded_twins++;
                else st.retro_hyp_twins++;
            }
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

    // Genuine SEALED prospective forecast produced strictly from z_curr and committed medium state,
    // NEVER peeking at target z_{t+1}! Routes by spatial proximity + native temporal context gate.
    static ProspectiveForecast sealed_prospective_forecast_ro(const HostSnapshot& h, const float* z_curr) {
        ProspectiveForecast pf;
        int nearest = -1;
        float best_cd = 1e30f;
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_EMPIRICAL && h.role[k] != ROLE_FIBER_TWIN) continue;
            float cd = vec_dist2(z_curr, &h.center[k * D]);
            if (cd < best_cd) { best_cd = cd; nearest = k; }
        }
        if (nearest < 0) return pf;
        int tw = h.twin_idx[nearest];
        int primary = (tw >= 0 && tw < nearest) ? tw : nearest;
        int secondary = (tw >= 0) ? ((primary == nearest) ? tw : nearest) : -1;

        pf.primary_chart = primary;
        pf.secondary_chart = secondary;
        pf.has_twin = (secondary >= 0);
        pf.epistemic_doubt = h.doubt[primary];
        pf.valid = true;

        predict_chart_ro(h, primary, z_curr, pf.pred_primary);
        if (pf.has_twin) {
            predict_chart_ro(h, secondary, z_curr, pf.pred_secondary);
            float h_ctx[D];
            for (int i = 0; i < D; ++i) h_ctx[i] = h.h[primary * D + i] + 0.5f * h.h_live[i];
            float g_score = vec_dot(&h.gate_w[primary * D], h_ctx);
            pf.p_primary = 1.0f / (1.0f + std::exp(-2.0f * g_score));
            float p1 = pf.p_primary, p2 = 1.0f - p1;
            for (int i = 0; i < D; ++i) {
                pf.pred_mean[i] = p1 * pf.pred_primary[i] + p2 * pf.pred_secondary[i];
                pf.pred_map[i]  = (p1 >= 0.5f) ? pf.pred_primary[i] : pf.pred_secondary[i];
            }
        } else {
            pf.p_primary = 1.0f;
            for (int i = 0; i < D; ++i) {
                pf.pred_secondary[i] = pf.pred_primary[i];
                pf.pred_mean[i] = pf.pred_primary[i];
                pf.pred_map[i]  = pf.pred_primary[i];
            }
        }
        return pf;
    }

    // Extract state-derived inquiry eligibility/proposal via global snapshot polling (read-only).
    // Returns active=false (REFRAIN) when no chart pair meets doubt/refractory/gap thresholds.
    // Note: snapshot-derived proposal, not yet a medium-originated persistent request event.
    static NativeInquiry extract_native_inquiry_ro(const HostSnapshot& h) {
        NativeInquiry inq;
        float best_urg = h.cfg.inq_urgency_thresh;
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_EMPIRICAL && h.role[k] != ROLE_FIBER_TWIN) continue;
            int tw = h.twin_idx[k];
            if (tw < 0 || tw >= h.K || k > tw) continue; // inspect each twin pair once (primary k < tw)
            float d = h.doubt[k];
            float ref = h.refractory[k];
            if (d < 0.25f || ref > 0.85f) continue;
            float y1[D], y2[D], diff[D];
            predict_chart_ro(h, k, &h.center[k * D], y1);
            predict_chart_ro(h, tw, &h.center[k * D], y2);
            for (int i = 0; i < D; ++i) diff[i] = y1[i] - y2[i];
            float gap = vec_norm(diff);
            float urg = d * (1.0f - ref) * std::min(2.0f, gap);
            if (urg > best_urg && gap > 0.15f) {
                best_urg = urg;
                inq.active = true;
                inq.chart_id = k;
                inq.twin_id = tw;
                inq.urgency = urg;
                inq.doubt = d;
                float inv = 1.0f / (gap + 1e-8f);
                for (int i = 0; i < D; ++i) {
                    inq.center[i] = h.center[k * D + i];
                    inq.query_dir[i] = diff[i] * inv;
                }
            }
        }
        return inq;
    }

    // Oracle branch-coverage squared error: selects closest fiber using target y.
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

        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_EMPIRICAL && h.role[k] != ROLE_FIBER_TWIN) continue;
            if (vec_dist2(w.c3.v, &h.center[k * D]) < 9.0f)
                rep.doubt_contra = std::max(rep.doubt_contra, (double)h.doubt[k]);
            if (vec_dist2(w.c1.v, &h.center[k * D]) < 9.0f)
                rep.doubt_consistent = std::max(rep.doubt_consistent, (double)h.doubt[k]);
        }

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

        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_INTERTWINER) continue;
            int src = h.rel_src[k], dst = h.rel_dst[k];
            if (src < 0 || dst < 0 || src >= h.K || dst >= h.K) continue;
            if (vec_dist2(&h.center[src * D], &h.center[dst * D]) < 18.0f) continue;
            double num = 0.0, den_id = 0.0, norm_c = 0.0, norm_x = 0.0;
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
            double ratio = (den_id > 1e-6 && norm_c > 0.50 * norm_x) ? (num / den_id) : 1.0;
            if (ratio < 0.35) rep.cross_exp_bridges++;
            if (ratio < rep.bridge_comm_err) {
                rep.bridge_comm_err = ratio;
                rep.best_bridge_tension = h.tension[k];
            }
        }
        return rep;
    }

    // Exact byte-level memcmp verification across ALL consequential device buffers + config + queue + counters!
    static int count_bit_mismatches(const HostSnapshot& a, const HostSnapshot& b, double& max_abs_diff) {
        int mm = 0;
        max_abs_diff = 0.0;
        if (std::memcmp(&a.cfg, &b.cfg, sizeof(MediumConfig)) != 0) mm++;
        if (a.K != b.K || a.q_curr_len != b.q_curr_len || a.has_last_z != b.has_last_z ||
            a.elapsed_physical_sec != b.elapsed_physical_sec ||
            a.total_obs != b.total_obs || a.total_endo_rounds != b.total_endo_rounds ||
            a.total_endo_active_updates != b.total_endo_active_updates ||
            a.capacity_exhausted_events != b.capacity_exhausted_events ||
            a.retro_spawns != b.retro_spawns || a.consolidations != b.consolidations) mm++;

        auto cmpf = [&](const std::vector<float>& va, const std::vector<float>& vb) {
            if (va.size() != vb.size()) { mm++; return; }
            for (size_t i = 0; i < va.size(); ++i) {
                if (std::memcmp(&va[i], &vb[i], sizeof(float)) != 0) {
                    mm++;
                    double d = std::fabs((double)va[i] - (double)vb[i]);
                    if (d > max_abs_diff) max_abs_diff = d;
                }
            }
        };
        auto cmp_raw = [&](const auto& va, const auto& vb) {
            if (va.size() != vb.size()) { mm++; return; }
            for (size_t i = 0; i < va.size(); ++i) {
                if (std::memcmp(&va[i], &vb[i], sizeof(va[0])) != 0) mm++;
            }
        };

        cmpf(a.s, b.s); cmpf(a.L, b.L); cmpf(a.R_mat, b.R_mat);
        cmpf(a.b, b.b); cmpf(a.center, b.center); cmpf(a.h, b.h);
        cmpf(a.omega_dir, b.omega_dir); cmpf(a.lens_q, b.lens_q); cmpf(a.lens_w, b.lens_w);
        cmpf(a.gate_w, b.gate_w); cmpf(a.anc_x, b.anc_x); cmpf(a.anc_y, b.anc_y);
        cmpf(a.kappa, b.kappa); cmpf(a.rho, b.rho); cmpf(a.doubt, b.doubt);
        cmpf(a.trace_err, b.trace_err); cmpf(a.tension, b.tension); cmpf(a.refractory, b.refractory);
        cmpf(a.sig, b.sig); cmpf(a.src_claim_sign, b.src_claim_sign);
        cmpf(a.h_live, b.h_live); cmpf(a.last_z, b.last_z); cmpf(a.source_cred, b.source_cred);
        cmp_raw(a.twin_idx, b.twin_idx); cmp_raw(a.anc_count, b.anc_count);
        cmp_raw(a.rel_src, b.rel_src); cmp_raw(a.rel_dst, b.rel_dst);
        cmp_raw(a.nbrs, b.nbrs); cmp_raw(a.src_claim_id, b.src_claim_id);
        cmp_raw(a.q_curr_prefix, b.q_curr_prefix);
        cmp_raw(a.in_curr_q, b.in_curr_q); cmp_raw(a.role, b.role);
        cmp_raw(a.grounded, b.grounded); cmp_raw(a.rng, b.rng);
        return mm;
    }
};

} // namespace cf
