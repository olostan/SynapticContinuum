// Campaign 15 — Continuum-F^2 Endogenous Silence Phase-1 Kernel (Read/Propose Only!)
// Strict 2-phase barrier-separated concurrency: reads committed state, writes ONLY *_next
// staging buffers and atomicCAS spawn_claimed locks. Zero read-write races!
// Implements:
//   1. Covariate-free 4-way intrinsic epistemic diagnosis on frame-preserved raw anchors.
//   2. Local regional compositional discovery (COMP_ADD_RESIDUAL & COMP_SEQUENTIAL) with
//      cumulative sequential alpha-spending (eval_tests[k]) and grounded=0 quarantine.
//   3. Retrospective LATENT_SHEET twin staging (grounded=0).
//   4. Medium-originated persistent InquiryRequest staging (INQ_CONTRADICTION / COMP_GAP / CURVATURE).

#include "cf2_math.cuh"
#include "cf2_types.hpp"
#include <cuda_runtime.h>

namespace cf2 {

__device__ inline int claim_free_slot_cas(DeviceFieldSoA& f) {
    for (int k = 0; k < f.K; ++k) {
        if (f.role[k] == ROLE_FREE) {
            if (atomicCAS(&f.spawn_claimed[k], 0, 1) == 0) {
                if (f.role[k] == ROLE_FREE) return k;
                atomicExch(&f.spawn_claimed[k], 0);
            }
        }
    }
    atomicAdd((unsigned long long*)f.d_cap_exhausted, 1ULL);
    return -1;
}

__global__ void k_endo_phase1(DeviceFieldSoA f, MediumConfig cfg, int active_len) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= active_len) return;
    int k = f.q_curr[tid];
    if (k < 0 || k >= f.K) return;
    if (f.role[k] != ROLE_EMPIRICAL) return;

    int n_anc = f.anc_count[k];
    if (n_anc > N_ANC) n_anc = N_ANC;
    if (n_anc < 12) return;

    // 1. Compute current residuals of chart k (or its current compositional explanation!) on raw anchors
    int cur_op = (f.explained_by[k] >= 0) ? f.explained_by[k] : k;
    float E[N_ANC][D];
    float base_err[N_ANC];
    double tot_mse = 0.0;
    for (int a = 0; a < n_anc; ++a) {
        const float* ax = f.anc_x + ((size_t)k * N_ANC + a) * D;
        const float* ay = f.anc_y + ((size_t)k * N_ANC + a) * D;
        float yp[D];
        eval_unit_op(cur_op, cfg.enable_regional_trunks, f.role, f.comp_mode, f.comp_a, f.comp_b,
                     f.parent_trunk, f.tr_s, f.tr_L, f.tr_R, f.s, f.L, f.R_mat, f.b, f.center, ax, yp);
        float e2 = 0.0f;
        for (int i = 0; i < D; ++i) {
            E[a][i] = ay[i] - yp[i];
            e2 += E[a][i] * E[a][i];
        }
        base_err[a] = e2;
        tot_mse += (double)e2;
    }
    tot_mse /= (double)n_anc;
    float var_per_dim = (float)(tot_mse / (double)D);

    // 2. Covariate-Free 4-Way Epistemic Diagnosis on residuals E[0..n_anc-1]
    int half = n_anc / 2;
    // Top PC u of residuals on first half [0..half-1]
    float u[D];
    for (int i = 0; i < D; ++i) u[i] = (i == 0) ? 1.0f : 0.05f * ((i & 1) ? 1.0f : -1.0f);
    for (int it = 0; it < 12; ++it) {
        float w[D];
        for (int i = 0; i < D; ++i) w[i] = 0.0f;
        for (int a = 0; a < half; ++a) {
            float p = vdot(E[a], u);
            for (int i = 0; i < D; ++i) w[i] += p * E[a][i];
        }
        float nrm = sqrtf(vnorm2(w) + 1e-12f);
        for (int i = 0; i < D; ++i) u[i] = w[i] / nrm;
    }

    float proj[N_ANC];
    float pmean = 0.0f;
    for (int a = 0; a < n_anc; ++a) proj[a] = vdot(E[a], u);
    for (int a = half; a < n_anc; ++a) pmean += proj[a];
    pmean /= (float)(n_anc - half);
    float pvar = 0.0f;
    for (int a = half; a < n_anc; ++a) {
        float d = proj[a] - pmean;
        pvar += d * d;
    }
    pvar /= (float)(n_anc - half);

    // Spatial Smoothness R^2 along u on held-out [half..n_anc-1] (temporal gap |j - a| > 2)
    float sse_sp = 0.0f, sst_sp = 0.0f;
    for (int a = half; a < n_anc; ++a) {
        const float* ax = f.anc_x + ((size_t)k * N_ANC + a) * D;
        int nn0 = -1, nn1 = -1;
        float d0 = 1e30f, d1 = 1e30f;
        for (int j = 0; j < n_anc; ++j) {
            if (abs(j - a) <= 2) continue;
            float d2 = vdist2(ax, f.anc_x + ((size_t)k * N_ANC + j) * D);
            if (d2 < d0) { d1 = d0; nn1 = nn0; d0 = d2; nn0 = j; }
            else if (d2 < d1) { d1 = d2; nn1 = j; }
        }
        float pred_p = pmean;
        if (nn0 >= 0) {
            float sc = fmaxf(0.05f, d0 + 1e-6f);
            float w0 = expf(-d0 / (2.0f * sc));
            float w1 = (nn1 >= 0) ? expf(-d1 / (2.0f * sc)) : 0.0f;
            pred_p = (w0 * proj[nn0] + ((nn1 >= 0) ? w1 * proj[nn1] : 0.0f)) / (w0 + w1 + 1e-9f);
        }
        float de = proj[a] - pred_p;
        float dm = proj[a] - pmean;
        sse_sp += de * de;
        sst_sp += dm * dm;
    }
    float sp_r2 = (sst_sp > 1e-6f) ? (1.0f - sse_sp / sst_sp) : 0.0f;

    // Split-half Bimodal Fisher Discriminant S_bimodal on held-out [half..n_anc-1]
    float m_pos = 0.0f, m_neg = 0.0f;
    int c_pos = 0, c_neg = 0;
    for (int a = half; a < n_anc; ++a) {
        float v = proj[a] - pmean;
        if (v >= 0.0f) { m_pos += v; c_pos++; }
        else { m_neg += v; c_neg++; }
    }
    float s_bi = 0.0f;
    if (c_pos >= 3 && c_neg >= 3) {
        m_pos /= (float)c_pos;
        m_neg /= (float)c_neg;
        float vw = 0.0f;
        for (int a = half; a < n_anc; ++a) {
            float v = proj[a] - pmean;
            float d = (v >= 0.0f) ? (v - m_pos) : (v - m_neg);
            vw += d * d;
        }
        vw /= (float)(c_pos + c_neg);
        float gap = m_pos - m_neg;
        s_bi = (gap * gap) / (4.0f * vw + 1e-4f);
    }

    // Temporal Lag-1 Autocorrelation R^2 on held-out [half..n_anc-1]
    float s1 = 0, s2 = 0, s11 = 0, s22 = 0, s12 = 0;
    int m_lag = (n_anc - half) - 1;
    if (m_lag >= 4) {
        for (int a = half; a < n_anc - 1; ++a) {
            float v1 = proj[a], v2 = proj[a + 1];
            s1 += v1; s2 += v2; s11 += v1 * v1; s22 += v2 * v2; s12 += v1 * v2;
        }
        float invm = 1.0f / (float)m_lag;
        float cov = s12 * invm - (s1 * invm) * (s2 * invm);
        float v1 = s11 * invm - (s1 * invm) * (s1 * invm);
        float v2 = s22 * invm - (s2 * invm) * (s2 * invm);
        float r = (v1 > 1e-7f && v2 > 1e-7f) ? (cov / sqrtf(v1 * v2)) : 0.0f;
        s1 = (r > 0.0f) ? (r * r) : 0.0f;
    } else {
        s1 = 0.0f;
    }
    float tmp_r2 = s1;

    uint8_t ep_cls = EP_FLAT_NOISY;
    if (pvar < 0.025f && tot_mse < 0.08) {
        ep_cls = EP_FLAT_NOISY;
    } else if (sp_r2 > cfg.spatial_r2_thresh) {
        ep_cls = EP_NONLINEAR_CURVATURE;
    } else if (s_bi > cfg.retro_s_thresh) {
        ep_cls = EP_LATENT_SHEET;
    } else if (tmp_r2 > cfg.temp_r2_thresh) {
        ep_cls = EP_PATH_HYSTERESIS;
    } else {
        ep_cls = EP_FLAT_NOISY;
    }

    uint8_t dmask = DIRTY_EP;
    f.ep_class_next[k] = ep_cls;
    f.ep_sp_next[k] = sp_r2;
    f.ep_bi_next[k] = s_bi;
    f.ep_tmp_next[k] = tmp_r2;
    float new_doubt = f.doubt[k];
    int tests_done = f.eval_tests[k];

    // 3. Local Regional Compositional Discovery (Self-Renewing Developmental Opportunity!)
    // Triggers whenever chart k (or its current compositional explanation!) STILL has genuine
    // unexplained residual (tot_mse > cfg.comp_min_var). Strictly guarded by cumulative eval_tests[k]!
    bool found_comp = false;
    if (cfg.enable_comp_silence && tot_mse > (double)cfg.comp_min_var) {
        int p = f.parent_trunk[k];
        if (p >= 0 && p < P_MAX) {
            int mcnt = f.tr_member_cnt[p];
            if (mcnt > MAX_REG_MEMBERS) mcnt = MAX_REG_MEMBERS;

            // Gather eligible local candidate operators in regional trunk p (excluding k itself!)
            // If enable_comp_reuse == false (causal ablation!), exclude ROLE_COMP_OPs!
            int cands[16];
            int nc = 0;
            for (int i = 0; i < mcnt && nc < 16; ++i) {
                int m = f.tr_members[p * MAX_REG_MEMBERS + i];
                if (m < 0 || m >= f.K || m == k) continue;
                uint8_t mr = f.role[m];
                if (mr == ROLE_EMPIRICAL) {
                    // Only well-learned empirical charts can serve as constituent operators
                    if (f.rho[m] >= 12.0f && f.trace_err[m] < 0.35f) cands[nc++] = m;
                } else if (mr == ROLE_COMP_OP && cfg.enable_comp_reuse) {
                    if (f.comp_depth[m] < 3) cands[nc++] = m;
                }
            }

            // Evaluate ordered pairs (A, B) under BOTH COMP_ADD_RESIDUAL and COMP_SEQUENTIAL
            // on held-out second half [half..n_anc-1] with cumulative sequential alpha-spending!
            int best_a = -1, best_b = -1;
            uint8_t best_mode = COMP_NONE;
            float best_rel_gain = 0.0f;
            int n_eval = n_anc - half;
            const float* ck_frame = f.center + (size_t)k * D;

            for (int ia = 0; ia < nc; ++ia) {
                int ca = cands[ia];
                for (int ib = 0; ib < nc; ++ib) {
                    int cb = cands[ib];
                    if (ca == cb) continue;

                    for (int mode = 1; mode <= 2; ++mode) {
                        // Avoid symmetric duplicate for additive residual (ia < ib)
                        if (mode == COMP_ADD_RESIDUAL && ib < ia) continue;
                        tests_done++;

                        float mean_diff = 0.0f, sum_diff2 = 0.0f;
                        float sum_base = 0.0f, sum_cand = 0.0f;
                        for (int a = half; a < n_anc; ++a) {
                            const float* ax = f.anc_x + ((size_t)k * N_ANC + a) * D;
                            const float* ay = f.anc_y + ((size_t)k * N_ANC + a) * D;
                            float ya[D], yb[D], yc[D];
                            eval_unit_op_frame(ca, cfg.enable_regional_trunks, f.role, f.comp_mode, f.comp_a, f.comp_b,
                                               f.parent_trunk, f.tr_s, f.tr_L, f.tr_R, f.s, f.L, f.R_mat, f.b, f.center,
                                               ck_frame, ax, ya);
                            if (mode == COMP_SEQUENTIAL) {
                                eval_unit_op_frame(cb, cfg.enable_regional_trunks, f.role, f.comp_mode, f.comp_a, f.comp_b,
                                                   f.parent_trunk, f.tr_s, f.tr_L, f.tr_R, f.s, f.L, f.R_mat, f.b, f.center,
                                                   ck_frame, ya, yc);
                            } else {
                                eval_unit_op_frame(cb, cfg.enable_regional_trunks, f.role, f.comp_mode, f.comp_a, f.comp_b,
                                                   f.parent_trunk, f.tr_s, f.tr_L, f.tr_R, f.s, f.L, f.R_mat, f.b, f.center,
                                                   ck_frame, ax, yb);
                                for (int d = 0; d < D; ++d) yc[d] = ax[d] + (ya[d] - ax[d]) + (yb[d] - ax[d]);
                            }
                            float ec = vdist2(ay, yc);
                            float diff = base_err[a] - ec;
                            mean_diff += diff;
                            sum_diff2 += diff * diff;
                            sum_base += base_err[a];
                            sum_cand += ec;
                        }
                        mean_diff /= (float)n_eval;
                        float var_diff = fmaxf(1e-8f, (sum_diff2 / (float)n_eval) - mean_diff * mean_diff);
                        float t_stat = (mean_diff > 0.0f) ? (mean_diff * sqrtf((float)n_eval / var_diff)) : 0.0f;
                        float rel_gain = (sum_base > 1e-8f) ? ((sum_base - sum_cand) / sum_base) : 0.0f;

                        // Cumulative sequential alpha-spending threshold (NEVER resets!)
                        float t_crit = cfg.comp_t_base + cfg.comp_alpha_slope * sqrtf(logf(1.0f + (float)tests_done));
                        if (t_stat > t_crit && rel_gain > cfg.comp_min_rel_gain && rel_gain > best_rel_gain) {
                            best_rel_gain = rel_gain;
                            best_a = ca;
                            best_b = cb;
                            best_mode = (uint8_t)mode;
                        }
                    }
                }
            }

            if (best_a >= 0 && best_b >= 0) {
                int slot = claim_free_slot_cas(f);
                if (slot >= 0) {
                    int da = f.comp_depth[best_a];
                    int db = f.comp_depth[best_b];
                    int depth = 1 + ((da > db) ? da : db);
                    f.spawn_kind[slot] = SPAWN_COMP_OP;
                    f.spawn_comp_mode[slot] = best_mode;
                    f.spawn_a[slot] = best_a;
                    f.spawn_b[slot] = best_b;
                    f.spawn_parent_chart[slot] = k;
                    f.spawn_trunk[slot] = p;
                    f.spawn_depth[slot] = depth;
                    f.spawn_gain[slot] = best_rel_gain;
                    f.dirty[slot] |= DIRTY_SPAWN;

                    f.explained_by_next[k] = slot;
                    dmask |= DIRTY_OP;
                    new_doubt = fmaxf(0.10f, new_doubt * (1.0f - 0.6f * best_rel_gain));
                    found_comp = true;
                }
            }
        }
    }

    // 4. Retrospective LATENT_SHEET Twin Staging (grounded = 0!)
    if (!found_comp && cfg.enable_retro_silence && ep_cls == EP_LATENT_SHEET && f.twin_idx[k] < 0) {
        int tslot = claim_free_slot_cas(f);
        if (tslot >= 0) {
            f.spawn_kind[tslot] = SPAWN_RETRO_TWIN;
            f.spawn_parent_chart[tslot] = k;
            f.spawn_trunk[tslot] = f.parent_trunk[k];
            // Store mean shift direction along u in b_next[tslot] and -b_next[k]
            float shift = 0.5f * (m_pos - m_neg);
            for (int i = 0; i < D; ++i) {
                f.b_next[(size_t)tslot * D + i] = f.b[(size_t)k * D + i] + shift * u[i];
                f.b_next[(size_t)k * D + i] = f.b[(size_t)k * D + i] - 0.5f * shift * u[i];
            }
            f.dirty[tslot] |= DIRTY_SPAWN;
            f.twin_next[k] = tslot;
            dmask |= DIRTY_OP;
            new_doubt = fmaxf(new_doubt, 0.80f);
        }
    }

    // 5. Medium-Originated Persistent Inquiry Request Staging (when unresolved structured doubt remains!)
    bool has_active_inq = false;
    for (int r = 0; r < MAX_INQ; ++r) {
        uint8_t st = f.d_inq[r].status;
        if (f.d_inq[r].chart_id == k && (st == REQ_OPEN || st == REQ_WAITING || st == REQ_ANSWERED)) {
            has_active_inq = true;
            break;
        }
    }
    if (!has_active_inq && !found_comp && f.refractory[k] < 0.35f) {
        uint8_t orig = INQ_NONE;
        float urg = 0.0f;
        if (ep_cls == EP_LATENT_SHEET || f.twin_idx[k] >= 0) {
            orig = INQ_CONTRADICTION;
            urg = fmaxf(new_doubt, 0.65f) * (1.0f - f.refractory[k]);
        } else if (ep_cls == EP_NONLINEAR_CURVATURE && var_per_dim > 0.002f) {
            orig = INQ_CURVATURE;
            urg = clampf(sp_r2 * 1.1f, 0.0f, 0.95f) * (1.0f - f.refractory[k]);
        } else if (tot_mse > (double)(2.5f * cfg.comp_min_var) && ep_cls != EP_FLAT_NOISY) {
            orig = INQ_COMP_GAP;
            urg = clampf(sqrtf((float)tot_mse) * 0.6f, 0.0f, 0.90f) * (1.0f - f.refractory[k]);
        }
        if (orig != INQ_NONE && urg >= cfg.inq_urgency_thresh) {
            f.stg_inq_valid[k] = 1;
            f.stg_inq_origin[k] = orig;
            f.stg_inq_urg[k] = urg;
            for (int i = 0; i < D; ++i) f.stg_inq_dir[(size_t)k * D + i] = u[i];
            dmask |= DIRTY_INQ;
            new_doubt = fmaxf(new_doubt, urg);
        }
    }

    f.doubt_next[k] = clampf(new_doubt, 0.0f, 1.0f);
    f.eval_tests_next[k] = tests_done;
    f.dirty[k] |= dmask;
}

void launch_endo_phase1(DeviceFieldSoA f, MediumConfig cfg, int active_len) {
    if (active_len <= 0) return;
    int bs = 64;
    int gs = (active_len + bs - 1) / bs;
    k_endo_phase1<<<gs, bs>>>(f, cfg, active_len);
}

} // namespace cf2
