// Campaign 14 — Continuum-F v3 Sensory, Streaming, Inquiry & Consolidation Kernel
// Supports both paired observe(x,y) and continuous streaming observe_stream(z_t),
// immutable raw grounded episodic anchors (N_ANC=16), doubt-modulated plasticity,
// retrospective hypothesis confirmation, fallible-source vigilance, and safe
// redundancy-sensitive consolidation under finite capacity.

#include "cf_math.cuh"
#include <cuda_runtime.h>

namespace cf {

__device__ inline void enqueue_curr_s(DeviceFieldSoA f, int idx) {
    if (idx < 0 || idx >= f.K) return;
    if (atomicCAS(&f.in_curr_q[idx], 0, 1) == 0) {
        int pos = atomicAdd(f.q_curr_len, 1);
        if (pos < f.K) f.q_curr[pos] = idx;
    }
}

__device__ inline void chart_predict_s(const DeviceFieldSoA& f, int k, const float* x, float* y_hat) {
    float dx[D], udx[D];
    const float* c = &f.center[k * D];
    const float* b = &f.b[k * D];
    for (int i = 0; i < D; ++i) dx[i] = x[i] - c[i];
    slr_apply(f.s[k], &f.L[k * D * R], &f.R_mat[k * D * R], dx, udx);
    for (int i = 0; i < D; ++i) y_hat[i] = c[i] + udx[i] + b[i];
}

// Opt-in archival experimental destructive approximate slot recycling (disabled by default!).
// Protects active source/nearest/donor slots, live bridge endpoints, twins, high-doubt charts,
// and slots currently queued in q_curr/q_next; discards victim model/anchors and adds rho to keeper.
__device__ inline int try_consolidate_redundant(DeviceFieldSoA f, MediumConfig cfg,
                                                int prot0, int prot1, int prot2) {
    auto is_protected = [&](int idx) {
        return idx == prot0 || idx == prot1 || idx == prot2 ||
               f.in_curr_q[idx] != 0 || f.in_next_q[idx] != 0 || f.spawn_claimed[idx] != 0;
    };
    int best_a = -1, best_b = -1;
    float best_score = 1e30f;
    for (int a = 0; a < f.K; ++a) {
        if (f.role[a] != ROLE_EMPIRICAL || f.twin_idx[a] >= 0 || f.doubt[a] > 0.25f) continue;
        for (int b = a + 1; b < f.K; ++b) {
            if (f.role[b] != ROLE_EMPIRICAL || f.twin_idx[b] >= 0 || f.doubt[b] > 0.25f) continue;
            int cand_vict = (f.kappa[a] >= f.kappa[b]) ? b : a;
            if (is_protected(cand_vict)) continue;
            float cd = vec_dist2(&f.center[a * D], &f.center[b * D]);
            if (cd > cfg.new_region_dist2 * 1.55f) continue;
            float sd = sig_dist2(&f.sig[a * SIG_DIM], &f.sig[b * SIG_DIM]);
            if (sd > 0.08f) continue;
            float sc = cd + 10.0f * sd;
            if (sc < best_score) { best_score = sc; best_a = a; best_b = b; }
        }
    }
    if (best_a < 0 || best_b < 0) return -1;
    int keep = (f.kappa[best_a] >= f.kappa[best_b]) ? best_a : best_b;
    int vict = (keep == best_a) ? best_b : best_a;
    if (is_protected(vict)) return -1;
    for (int k = 0; k < f.K; ++k) {
        if (f.role[k] == ROLE_INTERTWINER && (f.rel_src[k] == vict || f.rel_dst[k] == vict))
            return -1;
        if (f.twin_idx[k] == vict) return -1;
    }
    f.rho[keep] += f.rho[vict];
    f.role[vict] = ROLE_FREE;
    f.grounded[vict] = 0;
    f.twin_idx[vict] = -1;
    f.rel_src[vict] = -1;
    f.rel_dst[vict] = -1;
    f.anc_count[vict] = 0;
    f.kappa[vict] = 0.0f;
    f.rho[vict] = 0.0f;
    f.doubt[vict] = 0.0f;
    f.trace_err[vict] = 0.0f;
    f.tension[vict] = 0.0f;
    f.lens_w[vict] = 0.0f;
    f.refractory[vict] = 0.0f;
    f.src_claim_id[vict] = -1;
    f.src_claim_sign[vict] = 0.0f;
    for (int i = 0; i < D; ++i) {
        f.b[vict * D + i] = 0.0f;
        f.h[vict * D + i] = 0.0f;
        f.omega_dir[vict * D + i] = 0.0f;
        f.lens_q[vict * D + i] = 0.0f;
        f.gate_w[vict * D + i] = 0.0f;
    }
    for (int j = 0; j < SIG_DIM; ++j) f.sig[vict * SIG_DIM + j] = 0.0f;
    (*f.d_consolidations)++;
    return vict;
}

// Unified sensory step: handles both paired (is_stream=false) and streaming (is_stream=true) observations.
__global__ void k_sensory_step(DeviceFieldSoA f, MediumConfig cfg, int is_stream) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    float x[D], y[D];
    if (is_stream) {
        if (*f.d_has_last_z == 0) {
            for (int i = 0; i < D; ++i) f.d_last_z[i] = f.d_obs_y[i];
            *f.d_has_last_z = 1;
            return;
        }
        for (int i = 0; i < D; ++i) {
            x[i] = f.d_last_z[i];
            y[i] = f.d_obs_y[i];
            f.d_last_z[i] = y[i];
        }
    } else {
        for (int i = 0; i < D; ++i) {
            x[i] = f.d_obs_x[i];
            y[i] = f.d_obs_y[i];
        }
    }

    int best = -1;
    float best_score = 1e30f;
    int best_center = -1;
    float best_cd = 1e30f;
    int best_lens_donor = -1;
    float best_lens_w = 0.0f;
    int free_slot = -1;

    for (int k = 0; k < f.K; ++k) {
        uint8_t r = f.role[k];
        if (r == ROLE_FREE) {
            if (free_slot < 0) free_slot = k;
            continue;
        }
        if (f.lens_w[k] > best_lens_w) {
            best_lens_w = f.lens_w[k];
            best_lens_donor = k;
        }
        if (r != ROLE_EMPIRICAL && r != ROLE_FIBER_TWIN) continue;
        float cd = vec_dist2(x, &f.center[k * D]);
        if (cd < best_cd) {
            best_cd = cd;
            best_center = k;
        }
        if (cd < cfg.new_region_dist2 * 1.6f) {
            float pred[D], err[D];
            chart_predict_s(f, k, x, pred);
            for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
            float sc = lens_dist2(err, &f.lens_q[k * D], f.lens_w[k]) + 0.25f * cd;
            if (sc < best_score) {
                best_score = sc;
                best = k;
            }
        }
    }

    auto alloc_free_slot = [&](int prot0, int prot1, int prot2) -> int {
        if (free_slot >= 0) {
            int s = free_slot;
            free_slot = -1;
            return s;
        }
        if (cfg.enable_consolidation) {
            int c = try_consolidate_redundant(f, cfg, prot0, prot1, prot2);
            if (c >= 0) return c;
        }
        (*f.d_cap_exhausted)++;
        return -1;
    };

    if (best_center < 0 || best_cd > cfg.new_region_dist2) {
        int s = alloc_free_slot(best, best_center, best_lens_donor);
        if (s < 0) {
            if (best_center < 0) return;
            best = best_center;
        } else {
            f.role[s] = ROLE_EMPIRICAL;
            f.grounded[s] = 1;
            f.s[s] = 0.85f;
            f.kappa[s] = 0.12f;
            f.rho[s] = 1.0f;
            f.doubt[s] = 0.0f;
            f.trace_err[s] = 0.0f;
            f.tension[s] = 0.0f;
            f.refractory[s] = 0.0f;
            f.src_claim_id[s] = -1;
            f.src_claim_sign[s] = 0.0f;
            f.twin_idx[s] = -1;
            f.anc_count[s] = 0;
            f.rel_src[s] = -1;
            f.rel_dst[s] = -1;
            uint32_t rng = f.d_rng[s];
            for (int i = 0; i < D * R; ++i) {
                f.L[s * D * R + i] = (rand_uniform(rng) - 0.5f) * 0.24f;
                f.R_mat[s * D * R + i] = (rand_uniform(rng) - 0.5f) * 0.24f;
            }
            f.d_rng[s] = rng;
            for (int i = 0; i < D; ++i) {
                f.center[s * D + i] = x[i];
                f.b[s * D + i] = 0.0f;
                f.h[s * D + i] = 0.0f;
                f.omega_dir[s * D + i] = 0.0f;
                f.gate_w[s * D + i] = 0.0f;
                f.lens_q[s * D + i] = (best_lens_donor >= 0) ? f.lens_q[best_lens_donor * D + i] : 0.0f;
            }
            f.lens_w[s] = (best_lens_donor >= 0) ? (best_lens_w * 0.45f) : 0.0f;
            if (best_center >= 0) {
                f.nbrs[s * DEG + 0] = best_center;
                f.nbrs[best_center * DEG + 0] = s;
            }
            best = s;
        }
    } else {
        if (best < 0) best = best_center;
        float pred[D], err[D];
        chart_predict_s(f, best, x, pred);
        for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
        float raw_err = vec_norm(err);
        float eff_err = sqrtf(lens_dist2(err, &f.lens_q[best * D], f.lens_w[best]));

        f.trace_err[best] = 0.88f * f.trace_err[best] + 0.12f * (raw_err * raw_err);
        float rms_e = sqrtf(f.trace_err[best] + 1e-8f);
        float* om = &f.omega_dir[best * D];
        float om_n = vec_norm(om);
        float sgn = (om_n < 1e-6f || vec_dot(om, err) >= 0.0f) ? 1.0f : -1.0f;
        for (int i = 0; i < D; ++i) om[i] = 0.82f * om[i] + 0.18f * sgn * err[i];
        float coh_ratio = vec_norm(om) / (rms_e + 1e-4f);

        float lens_proj = (f.lens_w[best] > 0.05f) ? fabsf(vec_dot(err, &f.lens_q[best * D])) : 0.0f;
        bool lens_aligned_contra = (f.lens_w[best] > 0.25f) && (lens_proj > 0.40f) &&
                                   (f.rho[best] >= 12.0f) && (f.twin_idx[best] < 0);

        bool is_grounded_contra =
            (f.grounded[best] == 1) && (f.rho[best] >= 20.0f) && (f.twin_idx[best] < 0) &&
            ((eff_err > 0.65f && rms_e > cfg.contra_rms_thresh && coh_ratio > cfg.contra_coh_thresh) ||
             lens_aligned_contra);

        if (is_grounded_contra) {
            int s = alloc_free_slot(best, best_center, best_lens_donor);
            if (s >= 0 && s != best) {
                float axis[D];
                if (lens_aligned_contra) {
                    for (int i = 0; i < D; ++i) axis[i] = f.lens_q[best * D + i];
                } else {
                    float inv = 1.0f / (vec_norm(om) + 1e-8f);
                    for (int i = 0; i < D; ++i) axis[i] = om[i] * inv;
                }
                float shift = fabsf(vec_dot(err, axis));

                f.role[s] = ROLE_FIBER_TWIN;
                f.grounded[s] = 1;
                f.s[s] = f.s[best];
                for (int i = 0; i < D * R; ++i) {
                    f.L[s * D * R + i] = f.L[best * D * R + i];
                    f.R_mat[s * D * R + i] = f.R_mat[best * D * R + i];
                }
                for (int i = 0; i < D; ++i) {
                    f.center[s * D + i] = f.center[best * D + i];
                    f.h[s * D + i] = f.h[best * D + i];
                    f.b[s * D + i] = f.b[best * D + i] + 0.85f * shift * axis[i];
                    f.b[best * D + i] = f.b[best * D + i] - 0.85f * shift * axis[i];
                    f.omega_dir[s * D + i] = axis[i];
                    f.lens_q[best * D + i] = axis[i];
                    f.lens_q[s * D + i] = axis[i];
                    f.gate_w[s * D + i] = 0.0f;
                }
                f.lens_w[best] = fminf(0.90f, f.lens_w[best] + 0.65f);
                f.lens_w[s] = f.lens_w[best];
                f.rho[s] = 4.0f;
                f.kappa[s] = 0.35f;
                f.twin_idx[s] = best;
                f.twin_idx[best] = s;
                f.doubt[s] = 0.85f;
                f.doubt[best] = 0.85f;
                f.refractory[s] = 0.0f;
                f.refractory[best] = 0.0f;
                f.src_claim_id[s] = -1;
                f.src_claim_sign[s] = 0.0f;
                f.anc_count[s] = 0;
                f.rel_src[s] = -1;
                f.rel_dst[s] = -1;
                f.nbrs[s * DEG + 8] = best;
                f.nbrs[best * DEG + 8] = s;

                float p1[D], p2[D], e1[D], e2[D];
                chart_predict_s(f, best, x, p1);
                chart_predict_s(f, s, x, p2);
                for (int i = 0; i < D; ++i) { e1[i] = y[i] - p1[i]; e2[i] = y[i] - p2[i]; }
                float d1 = lens_dist2(e1, &f.lens_q[best * D], f.lens_w[best]);
                float d2 = lens_dist2(e2, &f.lens_q[s * D], f.lens_w[s]);
                best = (d2 < d1) ? s : best;
                enqueue_curr_s(f, s);
                enqueue_curr_s(f, f.twin_idx[s]);
            }
        } else if (f.twin_idx[best] >= 0) {
            int tw = f.twin_idx[best];
            int primary = (best < tw) ? best : tw;
            int secondary = (best < tw) ? tw : best;
            float p1[D], p2[D], e1[D], e2[D];
            chart_predict_s(f, primary, x, p1);
            chart_predict_s(f, secondary, x, p2);
            for (int i = 0; i < D; ++i) { e1[i] = y[i] - p1[i]; e2[i] = y[i] - p2[i]; }
            float d1 = lens_dist2(e1, &f.lens_q[primary * D], f.lens_w[primary]);
            float d2 = lens_dist2(e2, &f.lens_q[secondary * D], f.lens_w[secondary]);
            int winner = (d2 < d1) ? secondary : primary;
            float label = (winner == primary) ? 1.0f : -1.0f;

            // Epistemic vigilance: verify provisional fallible-source claim against direct grounded outcome!
            int sid = f.src_claim_id[primary];
            if (sid >= 0 && sid < MAX_SOURCES) {
                float expected_sign = f.src_claim_sign[primary];
                if (expected_sign * label > 0.0f) {
                    f.d_source_cred[sid] = fminf(0.98f, f.d_source_cred[sid] + 0.08f * (1.0f - f.d_source_cred[sid]));
                } else if (expected_sign * label < 0.0f) {
                    f.d_source_cred[sid] = fmaxf(0.05f, f.d_source_cred[sid] * 0.50f);
                    f.doubt[primary] = fmaxf(f.doubt[primary], 0.80f);
                }
                f.src_claim_id[primary] = -1;
                f.src_claim_sign[primary] = 0.0f;
            }

            // Temporal context gate operates on combined local + live continuous experiential state
            float h_ctx[D];
            for (int i = 0; i < D; ++i) h_ctx[i] = f.h[primary * D + i] + 0.5f * f.d_h_live[i];
            float g_score = vec_dot(&f.gate_w[primary * D], h_ctx);
            float g_pred = tanhf(g_score);
            float g_err = label - g_pred;
            float h_norm2 = vec_norm2(h_ctx) + 0.5f;
            for (int i = 0; i < D; ++i) {
                f.gate_w[primary * D + i] = fmaxf(-4.0f, fminf(4.0f,
                    f.gate_w[primary * D + i] + (0.25f / h_norm2) * g_err * h_ctx[i]));
            }
            float gate_conf = fabsf(g_pred) * ((label * g_score > 0.0f) ? 1.0f : 0.0f);
            float target_doubt = fmaxf(0.10f, 0.85f * (1.0f - 0.82f * gate_conf));
            f.doubt[primary] = 0.88f * f.doubt[primary] + 0.12f * target_doubt;
            f.doubt[secondary] = f.doubt[primary];
            best = winner;
        }
    }

    float dx[D], pred[D], err[D], g_err[D];
    for (int i = 0; i < D; ++i) dx[i] = x[i] - f.center[best * D + i];
    chart_predict_s(f, best, x, pred);
    for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
    lens_apply(err, &f.lens_q[best * D], f.lens_w[best], g_err);

    // If best was a retrospective hypothesis twin (grounded==0), direct confirming observation grounds it!
    float err_n = vec_norm(err);
    if (f.grounded[best] == 0 && f.role[best] == ROLE_FIBER_TWIN && err_n < 0.90f) {
        f.grounded[best] = 1;
    }

    // Update norm-bounded local temporal state h AND global continuous experiential state h_live
    int h_owner = (f.twin_idx[best] >= 0 && f.twin_idx[best] < best) ? f.twin_idx[best] : best;
    float uh[D];
    slr_apply(f.s[h_owner], &f.L[h_owner * D * R], &f.R_mat[h_owner * D * R], &f.h[h_owner * D], uh);
    for (int i = 0; i < D; ++i) f.h[h_owner * D + i] = uh[i] + dx[i];
    phi_dissipative(&f.h[h_owner * D], cfg.rmax_state);
    if (f.twin_idx[best] >= 0) {
        int other = (h_owner == best) ? f.twin_idx[best] : best;
        for (int i = 0; i < D; ++i) f.h[other * D + i] = f.h[h_owner * D + i];
    }
    for (int i = 0; i < D; ++i) {
        f.d_h_live[i] = 0.78f * f.d_h_live[i] + 0.22f * dx[i] + 0.15f * err[i];
    }
    phi_dissipative(f.d_h_live, cfg.rmax_state);

    // Doubt-modulated plasticity: high doubt keeps learning open, low doubt consolidates!
    float eff_kappa = f.kappa[best] * (1.0f - 0.35f * f.doubt[best]);
    float lr = cfg.lr_base * (1.0f - 0.82f * eff_kappa);
    float dx2 = 0.20f * vec_norm2(dx) + 0.5f;
    float lr_op = lr / dx2;

    // Update branch offset b with lens-amplified g_err, but update dynamical operator U=(s,L,R)
    // with un-amplified err (damped when twinned) so autoregressive branch offsets never distort U's spectrum!
    float lr_u = (f.twin_idx[best] >= 0 && f.rho[best] >= 40.0f) ? (lr_op * 0.25f) : lr_op;
    float e_dot_dx = vec_dot(err, dx);
    f.s[best] += lr_u * 0.25f * e_dot_dx;
    for (int i = 0; i < D; ++i) f.b[best * D + i] += lr * 0.55f * g_err[i];

    float* Lk = &f.L[best * D * R];
    float* Rk = &f.R_mat[best * D * R];
    float rdx[R], le[R];
    for (int j = 0; j < R; ++j) {
        float a = 0.0f, bv = 0.0f;
        for (int i = 0; i < D; ++i) {
            a += Rk[i * R + j] * dx[i];
            bv += Lk[i * R + j] * err[i];
        }
        rdx[j] = a; le[j] = bv;
    }
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < R; ++j) {
            Lk[i * R + j] += lr_u * err[i] * rdx[j];
            Rk[i * R + j] += lr_u * dx[i] * le[j];
        }
    }
    slr_spectral_cap(f.s[best], Lk, Rk, cfg.max_sigma);

    // Preserve IMMUTABLE raw centered grounded occurrence (dx, dy = y - c_k) — NEVER subtracts mutable b!
    int slot = f.anc_count[best] % N_ANC;
    for (int i = 0; i < D; ++i) {
        f.anc_x[best * N_ANC * D + slot * D + i] = dx[i];
        f.anc_y[best * N_ANC * D + slot * D + i] = y[i] - f.center[best * D + i];
    }
    f.anc_count[best] = f.anc_count[best] + 1;

    f.rho[best] += 1.0f;
    // Doubt- and coherence-modulated stiffening:
    // Protect mature charts from having their operator washed out by incoherent isotropic nuisance noise,
    // while re-opening plasticity whenever coherent mismatch or epistemic doubt is present!
    float rms_now = sqrtf(f.trace_err[best] + 1e-8f);
    float coh_now = vec_norm(&f.omega_dir[best * D]) / (rms_now + 1e-4f);
    if (err_n < 0.65f) {
        f.kappa[best] = fminf(0.92f, f.kappa[best] + 0.04f * (1.0f - f.kappa[best]) * (1.0f - 0.65f * f.doubt[best]));
    } else if (f.rho[best] >= 30.0f && coh_now < 0.50f && f.doubt[best] < 0.25f) {
        // Incoherent background nuisance noise on a mature chart: hold stiffness steady!
        f.kappa[best] = fminf(0.92f, f.kappa[best] + 0.005f * (1.0f - f.kappa[best]));
    } else {
        // Protect already-established twinned charts' dynamical operator U_k from being washed out by doubt
        float k_floor = (f.twin_idx[best] >= 0 && f.rho[best] >= 40.0f) ? 0.45f : 0.05f;
        f.kappa[best] = fmaxf(k_floor, f.kappa[best] - 0.008f - 0.015f * f.doubt[best]);
    }
    if (f.rho[best] < 12.0f) {
        for (int i = 0; i < D; ++i) f.center[best * D + i] = 0.92f * f.center[best * D + i] + 0.08f * x[i];
    }
    slr_spectral_signature(f.s[best], Lk, Rk, &f.sig[best * SIG_DIM]);

    // Slowly relax local inquiry refractory on new direct experience
    f.refractory[best] *= 0.85f;

    enqueue_curr_s(f, best);
    for (int j = 0; j < DEG; ++j) enqueue_curr_s(f, f.nbrs[best * DEG + j]);
}

// Closed-loop fallible inquiry response assimilation (no oracle; respects source credibility & unavailability!)
__global__ void k_apply_inquiry_response(DeviceFieldSoA f, int chart_id, int resp_type, float resp_val, int source_id) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (chart_id < 0 || chart_id >= f.K) return;
    int tw = f.twin_idx[chart_id];
    if (tw < 0 || tw >= f.K) return;
    int primary = (chart_id < tw) ? chart_id : tw;
    int secondary = (chart_id < tw) ? tw : chart_id;

    if (resp_type == RESP_UNAVAILABLE) {
        // Unavailable answer: preserve contradiction & doubt, raise refractory so individual stops nagging!
        f.refractory[primary] = fminf(1.0f, f.refractory[primary] + 0.55f);
        f.refractory[secondary] = f.refractory[primary];
        return;
    }

    if (source_id < 0 || source_id >= MAX_SOURCES) return;
    float cred = f.d_source_cred[source_id];
    if (cred < 0.25f) {
        // Untrusted source: ignore claim, raise refractory slightly
        f.refractory[primary] = fminf(1.0f, f.refractory[primary] + 0.30f);
        f.refractory[secondary] = f.refractory[primary];
        return;
    }

    // resp_val > 0 favors chart_id, < 0 favors tw; translate to primary sign (+1 primary, -1 secondary)
    float sign_for_primary = ((chart_id == primary) ? 1.0f : -1.0f) * ((resp_val >= 0.0f) ? 1.0f : -1.0f);
    f.src_claim_id[primary] = source_id;
    f.src_claim_sign[primary] = sign_for_primary;

    // Modulate belief & doubt proportionally to learned source credibility (never overwrites grounded weights!)
    float h_ctx[D];
    for (int i = 0; i < D; ++i) h_ctx[i] = f.h[primary * D + i] + 0.5f * f.d_h_live[i];
    float hn2 = vec_norm2(h_ctx) + 0.5f;
    for (int i = 0; i < D; ++i) {
        f.gate_w[primary * D + i] = fmaxf(-4.0f, fminf(4.0f,
            f.gate_w[primary * D + i] + (0.35f * cred / hn2) * sign_for_primary * h_ctx[i]));
    }
    f.doubt[primary] = fmaxf(0.12f, f.doubt[primary] * (1.0f - 0.55f * cred));
    f.doubt[secondary] = f.doubt[primary];
    f.refractory[primary] = fminf(1.0f, f.refractory[primary] + 0.35f);
    f.refractory[secondary] = f.refractory[primary];
}

void launch_sensory_step(DeviceFieldSoA f, MediumConfig cfg, int is_stream) {
    k_sensory_step<<<1, 1>>>(f, cfg, is_stream);
}

void launch_apply_inquiry_response(DeviceFieldSoA f, int chart_id, int resp_type, float resp_val, int source_id) {
    k_apply_inquiry_response<<<1, 1>>>(f, chart_id, resp_type, resp_val, source_id);
}

} // namespace cf
