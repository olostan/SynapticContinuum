// Campaign 14 — Continuum-F v3 Phase-1 Endogenous Physics Kernel
// Strictly Read-Committed / Write-Staged (zero cross-unit read-write races!):
//   (A) Pull-based acquired-lens propagation & parallel transport across resolved bridges
//   (B) Endogenous retrospective episodic re-evaluation in silence (2D eigen-plane centralizer-invariant
//       bimodal detection over immutable preserved grounded anchors -> spawns grounded=0 hypothesis twin!)
//   (C) Spectral-resonance 2-hop accessibility rewiring & staged bridge spawn
//   (D) Matrix-free commutative-square pathway tension & path-composition holonomy on intertwiners

#include "cf_math.cuh"
#include <cuda_runtime.h>

namespace cf {

__device__ inline void enqueue_next_e(DeviceFieldSoA f, int idx) {
    if (idx < 0 || idx >= f.K) return;
    if (atomicCAS(&f.in_next_q[idx], 0, 1) == 0) {
        int pos = atomicAdd(f.q_next_len, 1);
        if (pos < f.K) f.q_next[pos] = idx;
    }
}

__global__ void k_endo_event_step(DeviceFieldSoA f, MediumConfig cfg) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *f.q_curr_len;
    if (tid >= qlen) return;

    int k = f.q_curr[tid];
    if (k < 0 || k >= f.K) return;
    uint8_t r = f.role[k];
    if (r == ROLE_FREE) return;

    uint8_t dmask = DIRTY_NONE;

    // (A) Pull-Based Acquired-Lens Propagation & Parallel Transport across local DEG neighbors
    if (r != ROLE_INTERTWINER) {
        float best_w = f.lens_w[k];
        float new_q[D];
        bool pull_lens = false;
        for (int j = 0; j < DEG; ++j) {
            int nb0 = f.nbrs[k * DEG + j];
            if (nb0 < 0 || nb0 >= f.K || f.role[nb0] == ROLE_FREE) continue;
            for (int hop = 0; hop < 2; ++hop) {
                int nb = (hop == 0) ? nb0 : f.nbrs[nb0 * DEG + 9];
                if (nb < 0 || nb >= f.K || f.role[nb] == ROLE_FREE) continue;
                if (f.role[nb] == ROLE_INTERTWINER && f.tension[nb] < 0.45f) {
                    // Bidirectional quality-weighted parallel transport: C maps src->dst; C^T maps dst->src!
                    int other = -1;
                    bool forward = true;
                    if (f.rel_dst[nb] == k)      { other = f.rel_src[nb]; forward = true; }
                    else if (f.rel_src[nb] == k) { other = f.rel_dst[nb]; forward = false; }
                    float cand_w = (other >= 0 && other < f.K) ? (f.lens_w[other] * 0.92f * fmaxf(0.50f, 1.0f - f.tension[nb])) : 0.0f;
                    if (other >= 0 && other < f.K && cand_w > best_w + 0.02f) {
                        float tq[D];
                        if (forward)
                            slr_apply(f.s[nb], &f.L[nb * D * R], &f.R_mat[nb * D * R], &f.lens_q[other * D], tq);
                        else
                            slr_apply_T(f.s[nb], &f.L[nb * D * R], &f.R_mat[nb * D * R], &f.lens_q[other * D], tq);
                        float tn = vec_norm(tq);
                        if (tn > 1e-5f) {
                            float inv = 1.0f / tn;
                            for (int i = 0; i < D; ++i) new_q[i] = tq[i] * inv;
                            best_w = cand_w;
                            pull_lens = true;
                        }
                    }
                } else if (hop == 0 && f.role[nb] != ROLE_INTERTWINER && f.lens_w[nb] * 0.45f > best_w + 0.08f) {
                    for (int i = 0; i < D; ++i) new_q[i] = f.lens_q[nb * D + i];
                    best_w = f.lens_w[nb] * 0.45f;
                    pull_lens = true;
                }
            }
        }
        if (pull_lens) {
            for (int i = 0; i < D; ++i) f.lens_q_next[k * D + i] = new_q[i];
            f.lens_w_next[k] = best_w;
            dmask |= DIRTY_LENS;
            // Wake self for next-round retrospective episodic re-evaluation + neighbors!
            enqueue_next_e(f, k);
            for (int j = 0; j < DEG; ++j) enqueue_next_e(f, f.nbrs[k * DEG + j]);
        }
    }

    // (B) Endogenous Retrospective Episodic Re-Evaluation in Silence!
    // Uses centralizer-invariant 2D dynamical eigen-plane over immutable preserved grounded anchors.
    // Never modifies anc_x/anc_y; spawns a grounded=0 hypothesis twin via 2-phase spawn_claimed CAS!
    if (cfg.enable_retro_silence && r == ROLE_EMPIRICAL && f.grounded[k] == 1 &&
        f.twin_idx[k] < 0 && f.anc_count[k] >= 8 && f.lens_w[k] >= 0.30f && !(dmask & DIRTY_LENS)) {
        RetroBimodalFit fit = eval_retro_2d_bimodal(
            f.s[k], &f.L[k * D * R], &f.R_mat[k * D * R], &f.b[k * D],
            &f.anc_x[k * N_ANC * D], &f.anc_y[k * N_ANC * D], f.anc_count[k],
            &f.lens_q[k * D], cfg.retro_s_thresh, cfg.retro_gap_thresh);
        if (fit.triggered) {
            for (int j = 0; j < DEG; ++j) {
                int nb = f.nbrs[k * DEG + j];
                if (nb >= 0 && nb < f.K && f.role[nb] == ROLE_FREE) {
                    if (atomicCAS(&f.spawn_claimed[nb], 0, 1) == 0) {
                        f.spawn_kind[nb] = SPAWN_RETRO_HYP;
                        f.spawn_src[nb] = k;
                        f.spawn_dst[nb] = k;
                        f.s_next[nb] = f.s[k];
                        for (int i = 0; i < D * R; ++i) {
                            f.L_next[nb * D * R + i] = f.L[k * D * R + i];
                            f.R_next[nb * D * R + i] = f.R_mat[k * D * R + i];
                        }
                        for (int i = 0; i < D; ++i) {
                            f.b_next[nb * D + i] = f.b[k * D + i] + fit.mu_pos * fit.q_opt[i];
                            f.b_next[k * D + i]  = f.b[k * D + i] + fit.mu_neg * fit.q_opt[i];
                            f.lens_q_next[nb * D + i] = fit.q_opt[i];
                            f.lens_q_next[k * D + i]  = fit.q_opt[i];
                        }
                        float lw_new = fminf(0.90f, fmaxf(f.lens_w[k], 0.72f));
                        f.lens_w_next[nb] = lw_new;
                        f.lens_w_next[k]  = lw_new;
                        f.kappa_next[nb]  = 0.30f;
                        f.kappa_next[k]   = fminf(f.kappa[k], 0.55f); // Doubt re-opens plasticity!
                        f.doubt_next[nb]  = 0.85f;
                        f.doubt_next[k]   = 0.85f;
                        f.tension_next[nb] = 0.0f;
                        f.tension_next[k]  = f.tension[k];
                        f.twin_next[k]    = nb;
                        f.dirty[nb]       = DIRTY_SPAWN;
                        dmask |= (DIRTY_B | DIRTY_LENS | DIRTY_META | DIRTY_TWIN);
                        atomicAdd((unsigned long long*)f.d_retro_spawns, 1ULL);
                        enqueue_next_e(f, nb);
                        enqueue_next_e(f, k);
                    }
                    break;
                }
            }
        }
    }

    // (C) Spectral-Resonance 2-Hop Accessibility Rewiring & Staged Bridge Spawn
    if (r == ROLE_EMPIRICAL && f.rho[k] >= 15.0f && f.kappa[k] >= 0.35f) {
        int best_res = -1;
        float best_sd = cfg.bridge_sig_thresh;
        for (int j = 0; j < DEG; ++j) {
            int nb = f.nbrs[k * DEG + j];
            if (nb < 0 || nb >= f.K) continue;
            for (int h2 = -1; h2 < 4; ++h2) {
                int cand = (h2 < 0) ? nb : f.nbrs[nb * DEG + h2];
                if (cand == k || cand < 0 || cand >= f.K) continue;
                if (f.role[cand] != ROLE_EMPIRICAL || f.rho[cand] < 15.0f) continue;
                if (vec_dist2(&f.center[k * D], &f.center[cand * D]) < cfg.new_region_dist2 * 0.9f) continue;
                float sd = sig_dist2(&f.sig[k * SIG_DIM], &f.sig[cand * SIG_DIM]);
                if (sd < best_sd) { best_sd = sd; best_res = cand; }
            }
        }
        if (best_res >= 0) {
            if (f.nbrs[k * DEG + 4] != best_res) {
                f.nbr4_next[k] = best_res;
                dmask |= DIRTY_NBR4;
                enqueue_next_e(f, k);
                enqueue_next_e(f, best_res);
            }
            bool has_bridge = false;
            for (int j = 0; j < DEG; ++j) {
                int nb = f.nbrs[k * DEG + j];
                if (nb >= 0 && nb < f.K && f.role[nb] == ROLE_INTERTWINER &&
                    f.rel_src[nb] == k && f.rel_dst[nb] == best_res) {
                    has_bridge = true;
                    break;
                }
            }
            if (!has_bridge) {
                for (int j = 0; j < DEG; ++j) {
                    int nb = f.nbrs[k * DEG + j];
                    if (nb >= 0 && nb < f.K && f.role[nb] == ROLE_FREE) {
                        if (atomicCAS(&f.spawn_claimed[nb], 0, 1) == 0) {
                            f.spawn_kind[nb] = SPAWN_BRIDGE;
                            f.spawn_src[nb] = k;
                            f.spawn_dst[nb] = best_res;
                            f.s_next[nb] = 0.0f;
                            f.kappa_next[nb] = 0.08f;
                            f.doubt_next[nb] = 0.50f;
                            f.tension_next[nb] = 1.0f;
                            float U_src[D * R], U_dst[D * R];
                            for (int i = 0; i < D * R; ++i) {
                                U_src[i] = f.R_mat[k * D * R + i];
                                U_dst[i] = f.R_mat[best_res * D * R + i];
                            }
                            orthonormalize_cols(U_src);
                            orthonormalize_cols(U_dst);
                            for (int i = 0; i < D * R; ++i) {
                                f.L_next[nb * D * R + i] = U_dst[i];
                                f.R_next[nb * D * R + i] = U_src[i];
                            }
                            f.dirty[nb] = DIRTY_SPAWN;
                            f.nbr9_next[k] = nb;
                            dmask |= DIRTY_NBR9;
                            enqueue_next_e(f, nb);
                        }
                        break;
                    }
                }
            }
        }
    }

    // (D) Matrix-Free Commutative-Square Pathway Tension + Path-Composition Residual on Intertwiners
    if (r == ROLE_INTERTWINER) {
        int src = f.rel_src[k];
        int dst = f.rel_dst[k];
        if (src >= 0 && dst >= 0 && src < f.K && dst < f.K) {
            float s_k = f.s[k];
            float Lk[D * R], Rk[D * R];
            for (int i = 0; i < D * R; ++i) {
                Lk[i] = f.L[k * D * R + i];
                Rk[i] = f.R_mat[k * D * R + i];
            }

            float X_basis[D * R];
            for (int i = 0; i < D * R; ++i) X_basis[i] = f.R_mat[src * D * R + i];
            orthonormalize_cols(X_basis);

            float total_tens = 0.0f;
            float base_diff = 0.0f;
            float gL[D * R], gR[D * R];
            for (int i = 0; i < D * R; ++i) { gL[i] = 0.0f; gR[i] = 0.0f; }

            int hol_c23 = -1, hol_c13 = -1;
            for (int j = 0; j < DEG; ++j) {
                int nb = f.nbrs[dst * DEG + j];
                if (nb >= 0 && nb < f.K && f.role[nb] == ROLE_INTERTWINER && f.rel_src[nb] == dst) {
                    int third = f.rel_dst[nb];
                    for (int m = 0; m < DEG; ++m) {
                        int b13 = f.nbrs[src * DEG + m];
                        if (b13 >= 0 && b13 < f.K && f.role[b13] == ROLE_INTERTWINER &&
                            f.rel_src[b13] == src && f.rel_dst[b13] == third) {
                            hol_c23 = nb;
                            hol_c13 = b13;
                            break;
                        }
                    }
                    if (hol_c23 >= 0) break;
                }
            }

            float next_kappa = f.kappa[k];
            float next_doubt = f.doubt[k];
            bool hard_doubt_raised = false;

            for (int a = 0; a < R; ++a) {
                float x[D];
                for (int i = 0; i < D; ++i) x[i] = X_basis[i * R + a];
                if (vec_norm2(x) < 0.5f) continue;

                float Ax[D], Bx[D], CAx[D], Cx[D], BCx[D], E[D], BTE[D];
                slr_apply(f.s[src], &f.L[src * D * R], &f.R_mat[src * D * R], x, Ax);
                slr_apply(f.s[dst], &f.L[dst * D * R], &f.R_mat[dst * D * R], x, Bx);
                slr_apply(s_k, Lk, Rk, Ax, CAx);
                slr_apply(s_k, Lk, Rk, x, Cx);
                slr_apply(f.s[dst], &f.L[dst * D * R], &f.R_mat[dst * D * R], Cx, BCx);

                for (int i = 0; i < D; ++i) E[i] = CAx[i] - BCx[i];
                total_tens += vec_norm2(E);
                base_diff += vec_dist2(Ax, Bx);

                slr_apply_T(f.s[dst], &f.L[dst * D * R], &f.R_mat[dst * D * R], E, BTE);

                float norm_diff = vec_norm2(Cx) - 1.0f;
                float w_iso = 0.25f * norm_diff;

                float hol_pull[D];
                for (int i = 0; i < D; ++i) hol_pull[i] = 0.0f;
                if (hol_c23 >= 0 && hol_c13 >= 0) {
                    float C23Cx[D], C13x[D], Om[D];
                    slr_apply(f.s[hol_c23], &f.L[hol_c23 * D * R], &f.R_mat[hol_c23 * D * R], Cx, C23Cx);
                    slr_apply(f.s[hol_c13], &f.L[hol_c13 * D * R], &f.R_mat[hol_c13 * D * R], x, C13x);
                    for (int i = 0; i < D; ++i) Om[i] = C23Cx[i] - C13x[i];
                    float om2 = vec_norm2(Om);
                    if (f.kappa[k] < 0.70f && f.kappa[k] < fminf(f.kappa[hol_c23], f.kappa[hol_c13])) {
                        slr_apply_T(f.s[hol_c23], &f.L[hol_c23 * D * R], &f.R_mat[hol_c23 * D * R], Om, hol_pull);
                        total_tens += om2;
                    } else if (om2 > 0.20f) {
                        next_doubt = fminf(0.95f, next_doubt + 0.18f);
                        hard_doubt_raised = true;
                    }
                }

                float r_Ax[R], r_x[R], l_E[R], l_BTE[R], l_Cx[R], l_hol[R];
                for (int j = 0; j < R; ++j) {
                    float a1 = 0, a2 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0;
                    for (int i = 0; i < D; ++i) {
                        float rv = Rk[i * R + j], lv = Lk[i * R + j];
                        a1 += rv * Ax[i]; a2 += rv * x[i];
                        b1 += lv * E[i];  b2 += lv * BTE[i];
                        b3 += lv * Cx[i]; b4 += lv * hol_pull[i];
                    }
                    r_Ax[j] = a1; r_x[j] = a2;
                    l_E[j] = b1;  l_BTE[j] = b2;
                    l_Cx[j] = b3; l_hol[j] = b4;
                }
                for (int i = 0; i < D; ++i) {
                    for (int j = 0; j < R; ++j) {
                        gL[i * R + j] += E[i] * r_Ax[j] - BTE[i] * r_x[j] +
                                         w_iso * Cx[i] * r_x[j] + hol_pull[i] * r_x[j];
                        gR[i * R + j] += Ax[i] * l_E[j] - x[i] * l_BTE[j] +
                                         w_iso * x[i] * l_Cx[j] + x[i] * l_hol[j];
                    }
                }
            }

            float rel_tens = total_tens / (base_diff + 1e-4f);
            float prev_tens = f.tension[k];
            f.tension_next[k] = rel_tens;
            dmask |= DIRTY_META;

            if (hard_doubt_raised && next_doubt < 0.85f) enqueue_next_e(f, k);

            float eta = cfg.lr_rel * (1.0f - 0.80f * f.kappa[k]) / (float)R;
            float step_norm2 = 0.0f;
            for (int i = 0; i < D * R; ++i) {
                float dL = -eta * gL[i];
                float dR = -eta * gR[i];
                Lk[i] += dL;
                Rk[i] += dR;
                step_norm2 += dL * dL + dR * dR;
            }
            orthonormalize_cols(Lk);
            orthonormalize_cols(Rk);

            bool making_progress = (prev_tens - rel_tens > 2e-4f) || (f.kappa[k] < 0.14f && rel_tens > 0.25f);
            if (step_norm2 > cfg.event_eps * cfg.event_eps && rel_tens > 0.02f && making_progress) {
                f.s_next[k] = 0.0f;
                for (int i = 0; i < D * R; ++i) {
                    f.L_next[k * D * R + i] = Lk[i];
                    f.R_next[k * D * R + i] = Rk[i];
                }
                dmask |= DIRTY_OP;
                if (rel_tens < 0.45f) {
                    next_kappa = fminf(0.90f, next_kappa + 0.02f * (1.0f - next_kappa));
                    next_doubt = fmaxf(0.05f, next_doubt * 0.95f);
                    enqueue_next_e(f, src);
                    enqueue_next_e(f, dst);
                } else {
                    next_kappa = fminf(0.15f, next_kappa + 0.005f);
                }
                enqueue_next_e(f, k);
            }
            f.kappa_next[k] = next_kappa;
            f.doubt_next[k] = next_doubt;
        }
    }

    if (dmask != DIRTY_NONE) f.dirty[k] = dmask;
}

void launch_endo_phase1(DeviceFieldSoA f, MediumConfig cfg, int active_len) {
    if (active_len <= 0) return;
    int blk = 64;
    int grd = (active_len + blk - 1) / blk;
    k_endo_event_step<<<grd, blk>>>(f, cfg);
}

} // namespace cf
