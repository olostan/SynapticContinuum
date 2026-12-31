// Campaign 15 — Continuum-F^2 Sensory Ingress Kernel
// Handles paired & streaming observations, causal Bayesian regional trunk routing + covariant mitosis,
// empirical chart spawning & local residual SLR learning, frame-preserved raw anchor recording,
// direct grounded contradiction twin spawning, I50 prospective confirmation of grounded=0 hypotheses,
// and closed-loop persistent inquiry verification + source credibility updates.

#include "cf2_math.cuh"
#include "cf2_types.hpp"
#include <cuda_runtime.h>

namespace cf2 {

__device__ inline void enqueue_next_dedup(DeviceFieldSoA& f, int idx) {
    if (idx < 0 || idx >= f.K) return;
    if (atomicCAS(&f.in_next_q[idx], 0, 1) == 0) {
        int pos = atomicAdd(f.q_next_len, 1);
        if (pos < f.K) f.q_next[pos] = idx;
    }
}

__device__ inline void enqueue_curr_dedup(DeviceFieldSoA& f, int idx) {
    if (idx < 0 || idx >= f.K) return;
    if (atomicCAS(&f.in_curr_q[idx], 0, 1) == 0) {
        int pos = atomicAdd(f.q_curr_len, 1);
        if (pos < f.K) f.q_curr[pos] = idx;
    }
}

__device__ inline void add_trunk_member(DeviceFieldSoA& f, int p, int chart_id) {
    if (p < 0 || p >= P_MAX || chart_id < 0 || chart_id >= f.K) return;
    int cnt = f.tr_member_cnt[p];
    for (int i = 0; i < cnt && i < MAX_REG_MEMBERS; ++i) {
        if (f.tr_members[p * MAX_REG_MEMBERS + i] == chart_id) return;
    }
    if (cnt < MAX_REG_MEMBERS) {
        f.tr_members[p * MAX_REG_MEMBERS + cnt] = chart_id;
        f.tr_member_cnt[p] = cnt + 1;
    }
}

__device__ inline int find_free_slot(DeviceFieldSoA& f) {
    for (int k = 0; k < f.K; ++k) {
        if (f.role[k] == ROLE_FREE && f.spawn_claimed[k] == 0) return k;
    }
    atomicAdd((unsigned long long*)f.d_cap_exhausted, 1ULL);
    return -1;
}

__global__ void k_sensory_step(DeviceFieldSoA f, MediumConfig cfg, int is_stream) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    float x[D], y[D];
    if (is_stream) {
        for (int i = 0; i < D; ++i) y[i] = f.d_obs_y[i];
        if (*f.d_has_last_z == 0) {
            for (int i = 0; i < D; ++i) {
                f.d_last_z[i] = y[i];
                f.d_h_live[i] = 0.7f * f.d_h_live[i] + 0.3f * y[i];
            }
            *f.d_has_last_z = 1;
            return;
        }
        for (int i = 0; i < D; ++i) {
            x[i] = f.d_last_z[i];
            f.d_last_z[i] = y[i];
        }
    } else {
        for (int i = 0; i < D; ++i) {
            x[i] = f.d_obs_x[i];
            y[i] = f.d_obs_y[i];
        }
    }

    // Update norm-bounded continuous trajectory state h_live
    float h2 = 0.0f;
    for (int i = 0; i < D; ++i) {
        f.d_h_live[i] = 0.72f * f.d_h_live[i] + 0.28f * (y[i] - x[i]);
        h2 += f.d_h_live[i] * f.d_h_live[i];
    }
    if (h2 > 16.0f) {
        float sc = 4.0f / sqrtf(h2 + 1e-12f);
        for (int i = 0; i < D; ++i) f.d_h_live[i] *= sc;
    }

    // 1. Dynamically Acquired Regional Trunk Routing + Covariant Mitosis
    int best_p = 0;
    if (cfg.enable_regional_trunks) {
        int nt = *f.num_trunks;
        if (nt == 0) {
            for (int i = 0; i < D; ++i) {
                f.tr_center[i] = x[i];
                f.tr_b[i] = 0.0f;
            }
            f.tr_s[0] = 0.90f;
            for (int r = 0; r < R; ++r) {
                for (int i = 0; i < D; ++i) {
                    float v = ((i % R) == r) ? 0.025f : 0.0f;
                    f.tr_L[r * D + i] = v;
                    f.tr_R[r * D + i] = v;
                }
            }
            f.tr_rho[0] = 0.0f;
            f.tr_kappa[0] = 0.0f;
            f.tr_err_ema[0] = 0.25f;
            f.tr_log_post[0] = 0.0f;
            f.tr_member_cnt[0] = 0;
            *f.num_trunks = 1;
            nt = 1;
        }
        // Update strictly causal streaming log-posterior over trunks
        float max_lp = -1e30f;
        float py[D];
        for (int p = 0; p < nt; ++p) {
            eval_trunk_raw(p, f.tr_s, f.tr_L, f.tr_R, f.tr_b, f.tr_center, x, py);
            float err = vdist2(y, py);
            f.tr_log_post[p] = 0.65f * f.tr_log_post[p] - 3.5f * err;
            if (f.tr_log_post[p] > max_lp) { max_lp = f.tr_log_post[p]; best_p = p; }
        }
        for (int p = 0; p < nt; ++p) f.tr_log_post[p] = fmaxf(-12.0f, f.tr_log_post[p] - max_lp);

        eval_trunk_raw(best_p, f.tr_s, f.tr_L, f.tr_R, f.tr_b, f.tr_center, x, py);
        float err_p = vdist2(y, py);

        // Covariant Regional Mitosis: if mature stiffened trunk faces sustained dynamical mismatch, clone it!
        if (f.tr_rho[best_p] >= (float)cfg.trunk_mature_n &&
            err_p > 1.15f * f.tr_err_ema[best_p] && err_p > cfg.trunk_mitosis_err) {
            (*f.tr_mismatch_streak)++;
        } else if (*f.tr_mismatch_streak > 0) {
            (*f.tr_mismatch_streak)--;
        }
        if (*f.tr_mismatch_streak >= cfg.trunk_mitosis_streak && nt < P_MAX) {
            int np = nt;
            f.tr_s[np] = f.tr_s[best_p];
            for (int i = 0; i < D * R; ++i) {
                f.tr_L[(size_t)np * D * R + i] = f.tr_L[(size_t)best_p * D * R + i];
                f.tr_R[(size_t)np * D * R + i] = f.tr_R[(size_t)best_p * D * R + i];
            }
            for (int i = 0; i < D; ++i) {
                f.tr_center[(size_t)np * D + i] = f.tr_center[(size_t)best_p * D + i];
                f.tr_b[(size_t)np * D + i] = f.tr_b[(size_t)best_p * D + i];
            }
            f.tr_rho[np] = 16.0f;
            f.tr_kappa[np] = 0.0f;
            f.tr_err_ema[np] = err_p;
            // Inherit well-learned empirical members from parent regional trunk so child trunk can compose them!
            int inherited = 0;
            int pcnt = f.tr_member_cnt[best_p];
            for (int i = 0; i < pcnt && inherited < 12; ++i) {
                int m = f.tr_members[best_p * MAX_REG_MEMBERS + i];
                if (m >= 0 && m < f.K && f.role[m] == ROLE_EMPIRICAL && f.rho[m] >= 12.0f) {
                    f.tr_members[np * MAX_REG_MEMBERS + inherited++] = m;
                }
            }
            f.tr_member_cnt[np] = inherited;
            for (int p = 0; p < nt; ++p) f.tr_log_post[p] = -3.0f;
            f.tr_log_post[np] = 0.0f;
            *f.num_trunks = nt + 1;
            *f.tr_mismatch_streak = 0;
            best_p = np;
        }

        // Update winning regional trunk (stiffness-protected once mature!)
        f.tr_rho[best_p] += 1.0f;
        float rn = f.tr_rho[best_p];
        f.tr_kappa[best_p] = (rn < (float)cfg.trunk_mature_n)
            ? fminf(0.55f, 0.006f * rn) : 0.97f;
        float plast = 1.0f - f.tr_kappa[best_p];
        float ac = (1.0f / fminf(rn, 60.0f)) * plast;
        float* cp = f.tr_center + (size_t)best_p * D;
        float* bp = f.tr_b + (size_t)best_p * D;
        for (int i = 0; i < D; ++i) cp[i] = (1.0f - ac) * cp[i] + ac * x[i];

        float dxp[D], rt[D];
        for (int i = 0; i < D; ++i) dxp[i] = x[i] - cp[i];
        eval_trunk_raw(best_p, f.tr_s, f.tr_L, f.tr_R, f.tr_b, f.tr_center, x, py);
        float new_err = vdist2(y, py);
        f.tr_err_ema[best_p] = 0.94f * f.tr_err_ema[best_p] + 0.06f * new_err;
        for (int i = 0; i < D; ++i) {
            rt[i] = y[i] - py[i];
            bp[i] += 0.06f * plast * rt[i];
        }
        update_slr(f.tr_s[best_p], f.tr_L + (size_t)best_p * D * R,
                   f.tr_R + (size_t)best_p * D * R, dxp, rt,
                   cfg.lr_trunk * plast, cfg.max_sigma);
    }

    // 2. Local Empirical Chart Routing (within regional trunk best_p, or global if trunks disabled)
    int best_k = -1;
    float best_d2 = 1e30f;
    for (int k = 0; k < f.K; ++k) {
        if (f.role[k] != ROLE_EMPIRICAL) continue;
        if (cfg.enable_regional_trunks && f.parent_trunk[k] != best_p) continue;
        float d2 = vdist2(x, f.center + (size_t)k * D);
        if (d2 < best_d2) { best_d2 = d2; best_k = k; }
    }

    if (best_k < 0 || best_d2 > cfg.new_chart_dist2) {
        int slot = find_free_slot(f);
        if (slot < 0) return;
        f.role[slot] = ROLE_EMPIRICAL;
        f.grounded[slot] = 1;
        f.parent_trunk[slot] = best_p;
        f.s[slot] = cfg.enable_regional_trunks ? 0.0f : 0.6f;
        for (int r = 0; r < R; ++r) {
            for (int i = 0; i < D; ++i) {
                float v = ((i % R) == r) ? 0.025f : 0.0f;
                f.L[(size_t)slot * D * R + r * D + i] = v;
                f.R_mat[(size_t)slot * D * R + r * D + i] = v;
            }
        }
        for (int i = 0; i < D; ++i) {
            f.center[(size_t)slot * D + i] = x[i];
            f.b[(size_t)slot * D + i] = 0.0f;
            f.h[(size_t)slot * D + i] = 0.0f;
            f.omega_dir[(size_t)slot * D + i] = 0.0f;
            f.gate_w[(size_t)slot * D + i] = 0.0f;
        }
        f.r2_ema[slot] = 0.15f;
        f.rho[slot] = 0.0f;
        f.kappa[slot] = 0.0f;
        f.doubt[slot] = 0.0f;
        f.trace_err[slot] = 0.10f;
        f.refractory[slot] = 0.0f;
        f.twin_idx[slot] = -1;
        f.explained_by[slot] = -1;
        f.comp_mode[slot] = COMP_NONE;
        f.comp_a[slot] = -1;
        f.comp_b[slot] = -1;
        f.comp_depth[slot] = 0;
        f.eval_tests[slot] = 0;
        f.anc_count[slot] = 0;
        f.ep_class[slot] = EP_UNKNOWN;
        f.src_claim_id[slot] = -1;
        f.src_claim_sign[slot] = 0.0f;
        add_trunk_member(f, best_p, slot);
        best_k = slot;
        best_d2 = 0.0f;
    }

    // 3. I50 Prospective Confirmation of Endogenous Hypotheses (grounded = 0 -> 1!)
    // Before mutating local chart, check if chart best_k has an endogenous compositional explanation
    // OR a retrospective twin (grounded = 0), and verify prospectively against actual outcome y!
    int exp_op = f.explained_by[best_k];
    if (exp_op >= 0 && exp_op < f.K && f.role[exp_op] == ROLE_COMP_OP && f.grounded[exp_op] == 0) {
        float y_comp[D], y_leaf[D];
        eval_unit_op(exp_op, cfg.enable_regional_trunks, f.role, f.comp_mode, f.comp_a, f.comp_b,
                     f.parent_trunk, f.tr_s, f.tr_L, f.tr_R, f.s, f.L, f.R_mat, f.b, f.center, x, y_comp);
        eval_chart_leaf(best_k, cfg.enable_regional_trunks, f.parent_trunk, f.tr_s, f.tr_L, f.tr_R,
                        f.s, f.L, f.R_mat, f.b, f.center, x, y_leaf);
        float e_comp = vdist2(y, y_comp);
        float e_leaf = vdist2(y, y_leaf);
        if (e_comp < 0.70f * e_leaf && e_comp < 0.35f) {
            f.grounded[exp_op] = 1; // Prospectively confirmed by fresh external observation!
            atomicAdd((unsigned long long*)f.d_comp_confirmed, 1ULL);
        }
    }

    // Check twin routing & retrospective twin confirmation + source credibility verification
    int active_k = best_k;
    int tw = f.twin_idx[best_k];
    if (tw >= 0 && tw < f.K && f.role[tw] == ROLE_FIBER_TWIN) {
        float y1[D], y2[D];
        eval_chart_leaf(best_k, cfg.enable_regional_trunks, f.parent_trunk, f.tr_s, f.tr_L, f.tr_R,
                        f.s, f.L, f.R_mat, f.b, f.center, x, y1);
        eval_chart_leaf(tw, cfg.enable_regional_trunks, f.parent_trunk, f.tr_s, f.tr_L, f.tr_R,
                        f.s, f.L, f.R_mat, f.b, f.center, x, y2);
        float e1 = vdist2(y, y1);
        float e2 = vdist2(y, y2);
        active_k = (e2 < e1) ? tw : best_k;
        if (active_k == tw && f.grounded[tw] == 0 && e2 < 0.50f * e1 + 0.25f) {
            f.grounded[tw] = 1; // Prospective confirmation of retrospective twin!
        }
        // Train logistic temporal context gate on h_live
        float logit = vdot(f.gate_w + (size_t)best_k * D, f.d_h_live);
        float prob = 1.0f / (1.0f + expf(-clampf(logit, -8.0f, 8.0f)));
        float tgt = (active_k == best_k) ? 1.0f : 0.0f;
        float gerr = tgt - prob;
        for (int i = 0; i < D; ++i) {
            f.gate_w[(size_t)best_k * D + i] += 0.12f * gerr * f.d_h_live[i];
        }
        // Verify any provisional source claim on best_k
        int sid = f.src_claim_id[best_k];
        if (sid >= 0 && sid < MAX_SOURCES && fabsf(f.src_claim_sign[best_k]) > 0.01f) {
            float obs_sign = (active_k == best_k) ? +1.0f : -1.0f;
            bool agree = (obs_sign * f.src_claim_sign[best_k] > 0.0f);
            float& cred = f.d_source_cred[sid];
            cred = clampf(agree ? (cred + 0.14f * (0.98f - cred)) : (cred * 0.55f), 0.05f, 0.98f);
            // Update matching persistent inquiry request status
            for (int r = 0; r < MAX_INQ; ++r) {
                if (f.d_inq[r].status == REQ_ANSWERED && f.d_inq[r].chart_id == best_k) {
                    f.d_inq[r].status = agree ? REQ_RESOLVED : REQ_REFUTED;
                }
            }
            f.src_claim_id[best_k] = -1;
            f.src_claim_sign[best_k] = 0.0f;
        }
    }

    // 4. Record Frame-Preserved Raw Episodic Anchor on best_k (strictly raw x, y + monotone occ_id!)
    uint64_t occ = atomicAdd((unsigned long long*)f.d_next_occ_id, 1ULL);
    int acnt = f.anc_count[best_k];
    int aslot = acnt % N_ANC;
    float* ax = f.anc_x + ((size_t)best_k * N_ANC + aslot) * D;
    float* ay = f.anc_y + ((size_t)best_k * N_ANC + aslot) * D;
    for (int i = 0; i < D; ++i) { ax[i] = x[i]; ay[i] = y[i]; }
    f.anc_occ[(size_t)best_k * N_ANC + aslot] = occ;
    f.anc_count[best_k] = acnt + 1;

    // 5. Local Chart Update (doubt-modulated plasticity!)
    f.rho[active_k] += 1.0f;
    float rk = f.rho[active_k];
    float d_mod = 1.0f - 0.55f * f.doubt[active_k];
    f.kappa[active_k] = fminf(0.90f, f.kappa[active_k] + 0.015f * d_mod * (1.0f - f.kappa[active_k]));
    float plast = (1.0f - 0.70f * f.kappa[active_k]);
    float ac_c = (1.0f / fminf(rk, 32.0f)) * plast;
    float* ck = f.center + (size_t)active_k * D;
    float* bk = f.b + (size_t)active_k * D;
    if (active_k == best_k) {
        for (int i = 0; i < D; ++i) ck[i] = (1.0f - ac_c) * ck[i] + ac_c * x[i];
    }
    float dx[D], pred[D], err[D];
    for (int i = 0; i < D; ++i) dx[i] = x[i] - ck[i];
    float cur_d2 = vnorm2(dx);
    f.r2_ema[active_k] = 0.90f * f.r2_ema[active_k] + 0.10f * cur_d2;

    eval_chart_leaf(active_k, cfg.enable_regional_trunks, f.parent_trunk, f.tr_s, f.tr_L, f.tr_R,
                    f.s, f.L, f.R_mat, f.b, f.center, x, pred);
    float e2 = 0.0f;
    for (int i = 0; i < D; ++i) { err[i] = y[i] - pred[i]; e2 += err[i] * err[i]; }
    f.trace_err[active_k] = 0.90f * f.trace_err[active_k] + 0.10f * e2;

    // Direct grounded contradiction detection (if no twin yet)
    if (active_k == best_k && f.twin_idx[best_k] < 0 && rk >= 10.0f) {
        float en = sqrtf(e2 + 1e-12f);
        float* om = f.omega_dir + (size_t)best_k * D;
        float proj = vdot(om, err);
        float sgn = (proj >= 0.0f) ? 1.0f : -1.0f;
        for (int i = 0; i < D; ++i) om[i] = 0.85f * om[i] + 0.15f * sgn * (err[i] / en);
        float coh = sqrtf(vnorm2(om));
        if (coh > cfg.contra_coh_thresh && sqrtf(f.trace_err[best_k]) > cfg.contra_rms_thresh) {
            int tslot = find_free_slot(f);
            if (tslot >= 0) {
                f.role[tslot] = ROLE_FIBER_TWIN;
                f.grounded[tslot] = 1;
                f.parent_trunk[tslot] = best_p;
                f.s[tslot] = f.s[best_k];
                for (int i = 0; i < D * R; ++i) {
                    f.L[(size_t)tslot * D * R + i] = f.L[(size_t)best_k * D * R + i];
                    f.R_mat[(size_t)tslot * D * R + i] = f.R_mat[(size_t)best_k * D * R + i];
                }
                for (int i = 0; i < D; ++i) {
                    f.center[(size_t)tslot * D + i] = ck[i];
                    f.b[(size_t)tslot * D + i] = bk[i] + 0.5f * err[i];
                    bk[i] -= 0.25f * err[i];
                    f.h[(size_t)tslot * D + i] = 0.0f;
                }
                f.r2_ema[tslot] = f.r2_ema[best_k];
                f.rho[tslot] = 1.0f;
                f.kappa[tslot] = 0.0f;
                f.doubt[tslot] = 0.75f;
                f.doubt[best_k] = 0.85f;
                f.trace_err[tslot] = e2;
                f.twin_idx[best_k] = tslot;
                f.twin_idx[tslot] = best_k;
                f.ep_class[best_k] = EP_LATENT_SHEET;
                enqueue_curr_dedup(f, best_k);
                return;
            }
        }
    }

    // Standard local residual SLR + bias update
    for (int i = 0; i < D; ++i) bk[i] += 0.12f * plast * err[i];
    update_slr(f.s[active_k], f.L + (size_t)active_k * D * R,
               f.R_mat + (size_t)active_k * D * R, dx, err,
               cfg.lr_local * plast, cfg.max_sigma);

    // Enqueue best_k for endogenous evaluation in silence whenever residual or anchors are fresh
    if (f.anc_count[best_k] >= 12) {
        enqueue_curr_dedup(f, best_k);
    }
}

void launch_sensory_step(DeviceFieldSoA f, MediumConfig cfg, int is_stream) {
    k_sensory_step<<<1, 1>>>(f, cfg, is_stream);
}

} // namespace cf2
