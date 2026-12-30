// Campaign 13 — Continuum-F GPU-Native Kernels (Hardened v2)
// Matrix-free 64D SLR (r=8) + Dual-Response Obstruction Law + Acquired-Lens Metric +
// Spectral-Resonance 2-Hop Accessibility + Strict 2-Phase Barrier-Separated Commit +
// Lossless Deduplicated Event Queue + Fail-Closed Slot Capacity.
//
// Concurrency contract:
//   - Phase 1 (k_endo_event_step): reads ONLY committed buffers; writes ONLY to per-unit *_next /
//     spawn_* staging buffers and dirty[] bitmask. New bridge slot allocation uses atomicCAS on
//     spawn_claimed[nb] (if two empirical units contend for the exact same ROLE_FREE neighbor nb in
//     one round, the CAS winner claims nb; the loser retries on a subsequent round).
//   - Phase 2 (k_commit_active_only + k_commit_spawns): executes strictly AFTER Phase 1 completes,
//     publishing dirty staging buffers into committed buffers and clearing in_curr_q / spawn_claimed.
//   - Consequently, no concurrent thread in Phase 1 can ever observe half-written cross-unit fields
//     or partially initialized newly spawned units.

#include "cf_math.cuh"
#include <cuda_runtime.h>
#include <cstdio>

namespace cf {

__device__ inline void enqueue_curr(DeviceFieldSoA f, int idx) {
    if (idx < 0 || idx >= f.K) return;
    if (atomicCAS(&f.in_curr_q[idx], 0, 1) == 0) {
        int pos = atomicAdd(f.q_curr_len, 1);
        if (pos < f.K) f.q_curr[pos] = idx;
    }
}

__device__ inline void enqueue_next(DeviceFieldSoA f, int idx) {
    if (idx < 0 || idx >= f.K) return;
    if (atomicCAS(&f.in_next_q[idx], 0, 1) == 0) {
        int pos = atomicAdd(f.q_next_len, 1);
        if (pos < f.K) f.q_next[pos] = idx;
    }
}

// 1. Initialize field state & sparse small-world topology (deg = DEG = 12)
__global__ void k_init_field(DeviceFieldSoA f, uint32_t seed) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= f.K) return;

    uint32_t rng = seed ^ (uint32_t)(k * 2654435761u + 1013904223u);
    xorshift32(rng);

    f.s[k] = 0.85f;
    f.s_next[k] = 0.85f;
    for (int i = 0; i < D * R; ++i) {
        float lv = (rand_uniform(rng) - 0.5f) * 0.24f;
        float rv = (rand_uniform(rng) - 0.5f) * 0.24f;
        f.L[k * D * R + i] = lv;
        f.R_mat[k * D * R + i] = rv;
        f.L_next[k * D * R + i] = lv;
        f.R_next[k * D * R + i] = rv;
    }
    for (int i = 0; i < D; ++i) {
        f.b[k * D + i] = 0.0f;
        f.center[k * D + i] = 0.0f;
        f.h[k * D + i] = 0.0f;
        f.omega_dir[k * D + i] = 0.0f;
        f.lens_q[k * D + i] = 0.0f;
        f.lens_q_next[k * D + i] = 0.0f;
        f.gate_w[k * D + i] = 0.0f;
    }
    for (int a = 0; a < N_ANC * D; ++a) {
        f.anc_x[k * N_ANC * D + a] = 0.0f;
        f.anc_y[k * N_ANC * D + a] = 0.0f;
    }
    for (int j = 0; j < SIG_DIM; ++j) f.sig[k * SIG_DIM + j] = 0.0f;

    f.lens_w[k] = 0.0f;
    f.lens_w_next[k] = 0.0f;
    f.twin_idx[k] = -1;
    f.anc_count[k] = 0;
    f.kappa[k] = 0.0f;
    f.kappa_next[k] = 0.0f;
    f.rho[k] = 0.0f;
    f.doubt[k] = 0.0f;
    f.doubt_next[k] = 0.0f;
    f.trace_err[k] = 0.0f;
    f.tension[k] = 0.0f;
    f.tension_next[k] = 0.0f;
    f.role[k] = ROLE_FREE;
    f.grounded[k] = 0;
    f.rel_src[k] = -1;
    f.rel_dst[k] = -1;
    f.nbr4_next[k] = -1;
    f.nbr9_next[k] = -1;
    f.spawn_src[k] = -1;
    f.spawn_dst[k] = -1;
    f.spawn_claimed[k] = 0;
    f.in_curr_q[k] = 0;
    f.in_next_q[k] = 0;
    f.dirty[k] = DIRTY_NONE;

    int K = f.K;
    f.nbrs[k * DEG + 0] = (k + 1) % K;
    f.nbrs[k * DEG + 1] = (k + K - 1) % K;
    f.nbrs[k * DEG + 2] = (k + 2) % K;
    f.nbrs[k * DEG + 3] = (k + K - 2) % K;
    for (int j = 4; j < DEG; ++j) {
        f.nbrs[k * DEG + j] = (int)(xorshift32(rng) % (uint32_t)K);
    }
    f.d_rng[k] = rng;
}

// Helper: predict y_hat = center + U*(x - center) + b
__device__ inline void chart_predict(const DeviceFieldSoA& f, int k, const float* x, float* y_hat) {
    float dx[D], udx[D];
    const float* c = &f.center[k * D];
    const float* b = &f.b[k * D];
    for (int i = 0; i < D; ++i) dx[i] = x[i] - c[i];
    slr_apply(f.s[k], &f.L[k * D * R], &f.R_mat[k * D * R], dx, udx);
    for (int i = 0; i < D; ++i) y_hat[i] = c[i] + udx[i] + b[i];
}

// 2. Single-observation sensory routing, Dual-Response Obstruction Law & SLR update
// Note: scans active charts globally (appropriate for K<=16384 prototype; not yet O(deg) local routing).
// Enqueues updated chart + neighbors directly into q_curr (lossless deduplicated union across observe() calls!).
// Slot allocation is strictly FAIL-CLOSED when no ROLE_FREE slot exists (zero silent aliasing!).
__global__ void k_sensory_step(DeviceFieldSoA f, MediumConfig cfg) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    float x[D], y[D];
    for (int i = 0; i < D; ++i) {
        x[i] = f.d_obs_x[i];
        y[i] = f.d_obs_y[i];
    }

    int best = -1;
    float best_score = 1e30f;
    int best_center = -1;
    float best_cd = 1e30f;
    // Global strongest-lens donor across active array (global birth inheritance, distinct from local transport!)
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
            chart_predict(f, k, x, pred);
            for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
            float sc = lens_dist2(err, &f.lens_q[k * D], f.lens_w[k]) + 0.25f * cd;
            if (sc < best_score) {
                best_score = sc;
                best = k;
            }
        }
    }

    // Fail-closed slot allocation: returns -1 when full instead of silently aliasing existing twin/bridge IDs!
    auto alloc_free_slot = [&]() -> int {
        if (free_slot >= 0) {
            int s = free_slot;
            free_slot = -1;
            return s;
        }
        (*f.d_cap_exhausted)++;
        return -1;
    };

    if (best_center < 0 || best_cd > cfg.new_region_dist2) {
        int s = alloc_free_slot();
        if (s < 0) {
            // Fail-closed capacity: if no existing chart at all, abort safely; otherwise update nearest without aliasing!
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
        chart_predict(f, best, x, pred);
        for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
        float raw_err = vec_norm(err);
        float eff_err = sqrtf(lens_dist2(err, &f.lens_q[best * D], f.lens_w[best]));

        // Sign-aligned residual coherence heuristic (cancels isotropic noise, reinforces ±v_struct)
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
            int s = alloc_free_slot();
            if (s >= 0) {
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
                f.anc_count[s] = 0;
                f.rel_src[s] = -1;
                f.rel_dst[s] = -1;
                f.nbrs[s * DEG + 8] = best;
                f.nbrs[best * DEG + 8] = s;

                float p1[D], p2[D], e1[D], e2[D];
                chart_predict(f, best, x, p1);
                chart_predict(f, s, x, p2);
                for (int i = 0; i < D; ++i) { e1[i] = y[i] - p1[i]; e2[i] = y[i] - p2[i]; }
                float d1 = lens_dist2(e1, &f.lens_q[best * D], f.lens_w[best]);
                float d2 = lens_dist2(e2, &f.lens_q[s * D], f.lens_w[s]);
                best = (d2 < d1) ? s : best;
                enqueue_curr(f, s);
                enqueue_curr(f, f.twin_idx[s]);
            }
            // If s < 0 (capacity exhausted): fail closed without corrupting best!
        } else if (f.twin_idx[best] >= 0) {
            int tw = f.twin_idx[best];
            int primary = (best < tw) ? best : tw;
            int secondary = (best < tw) ? tw : best;
            float p1[D], p2[D], e1[D], e2[D];
            chart_predict(f, primary, x, p1);
            chart_predict(f, secondary, x, p2);
            for (int i = 0; i < D; ++i) { e1[i] = y[i] - p1[i]; e2[i] = y[i] - p2[i]; }
            float d1 = lens_dist2(e1, &f.lens_q[primary * D], f.lens_w[primary]);
            float d2 = lens_dist2(e2, &f.lens_q[secondary * D], f.lens_w[secondary]);
            int winner = (d2 < d1) ? secondary : primary;
            float label = (winner == primary) ? 1.0f : -1.0f;
            float g_score = vec_dot(&f.gate_w[primary * D], &f.h[primary * D]);
            float g_pred = tanhf(g_score);
            float g_err = label - g_pred;
            float h_norm2 = vec_norm2(&f.h[primary * D]) + 0.5f;
            for (int i = 0; i < D; ++i) {
                f.gate_w[primary * D + i] = fmaxf(-4.0f, fminf(4.0f,
                    f.gate_w[primary * D + i] + (0.25f / h_norm2) * g_err * f.h[primary * D + i]));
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
    chart_predict(f, best, x, pred);
    for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
    lens_apply(err, &f.lens_q[best * D], f.lens_w[best], g_err);

    // Update norm-bounded temporal state h = phi(U * h + dx) (synchronized across twin fibers)
    int h_owner = (f.twin_idx[best] >= 0 && f.twin_idx[best] < best) ? f.twin_idx[best] : best;
    float uh[D];
    slr_apply(f.s[h_owner], &f.L[h_owner * D * R], &f.R_mat[h_owner * D * R], &f.h[h_owner * D], uh);
    for (int i = 0; i < D; ++i) f.h[h_owner * D + i] = uh[i] + dx[i];
    phi_dissipative(&f.h[h_owner * D], cfg.rmax_state);
    if (f.twin_idx[best] >= 0) {
        int other = (h_owner == best) ? f.twin_idx[best] : best;
        for (int i = 0; i < D; ++i) f.h[other * D + i] = f.h[h_owner * D + i];
    }

    float lr = cfg.lr_base * (1.0f - 0.82f * f.kappa[best]);
    float dx2 = 0.20f * vec_norm2(dx) + 0.5f;
    float lr_op = lr / dx2;

    float g_dot_dx = vec_dot(g_err, dx);
    f.s[best] += lr_op * 0.25f * g_dot_dx;
    for (int i = 0; i < D; ++i) f.b[best * D + i] += lr * 0.55f * g_err[i];

    float* Lk = &f.L[best * D * R];
    float* Rk = &f.R_mat[best * D * R];
    float rdx[R], lge[R];
    for (int j = 0; j < R; ++j) {
        float a = 0.0f, b = 0.0f;
        for (int i = 0; i < D; ++i) {
            a += Rk[i * R + j] * dx[i];
            b += Lk[i * R + j] * g_err[i];
        }
        rdx[j] = a; lge[j] = b;
    }
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < R; ++j) {
            Lk[i * R + j] += lr_op * g_err[i] * rdx[j];
            Rk[i * R + j] += lr_op * dx[i] * lge[j];
        }
    }
    slr_spectral_cap(f.s[best], Lk, Rk, cfg.max_sigma);

    int slot = f.anc_count[best] % N_ANC;
    for (int i = 0; i < D; ++i) {
        f.anc_x[best * N_ANC * D + slot * D + i] = dx[i];
        f.anc_y[best * N_ANC * D + slot * D + i] = y[i] - f.center[best * D + i] - f.b[best * D + i];
    }
    f.anc_count[best] = f.anc_count[best] + 1;

    f.rho[best] += 1.0f;
    float err_n = vec_norm(err);
    if (err_n < 0.65f) {
        f.kappa[best] = fminf(0.92f, f.kappa[best] + 0.04f * (1.0f - f.kappa[best]));
    } else {
        f.kappa[best] = fmaxf(0.05f, f.kappa[best] - 0.008f);
    }
    if (f.rho[best] < 12.0f) {
        for (int i = 0; i < D; ++i) f.center[best * D + i] = 0.92f * f.center[best * D + i] + 0.08f * x[i];
    }
    slr_spectral_signature(f.s[best], Lk, Rk, &f.sig[best * SIG_DIM]);

    // Enqueue updated chart + neighbors into q_curr (lossless deduplicated union!)
    enqueue_curr(f, best);
    for (int j = 0; j < DEG; ++j) enqueue_curr(f, f.nbrs[best * DEG + j]);
}

// Gram-Schmidt orthonormalize D x R columns in-place.
// Note: zeros any rank-deficient column (n2 <= 1e-8), so unit singular values hold on full-rank columns.
__device__ inline void orthonormalize_cols(float* M) {
    for (int j = 0; j < R; ++j) {
        for (int p = 0; p < j; ++p) {
            float dp = 0.0f;
            for (int i = 0; i < D; ++i) dp += M[i * R + j] * M[i * R + p];
            for (int i = 0; i < D; ++i) M[i * R + j] -= dp * M[i * R + p];
        }
        float n2 = 0.0f;
        for (int i = 0; i < D; ++i) n2 += M[i * R + j] * M[i * R + j];
        if (n2 > 1e-8f) {
            float inv = rsqrtf(n2);
            for (int i = 0; i < D; ++i) M[i * R + j] *= inv;
        } else {
            for (int i = 0; i < D; ++i) M[i * R + j] = 0.0f;
        }
    }
}

// 3. Phase 1 — Strictly Read-Committed / Write-Staged Endogenous Event Kernel
// Reads ONLY committed buffers; writes ONLY to *_next / spawn_* staging buffers and dirty[]!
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
                if (f.role[nb] == ROLE_INTERTWINER && f.rel_dst[nb] == k && f.tension[nb] < 0.40f) {
                    int src = f.rel_src[nb];
                    if (src >= 0 && src < f.K && f.lens_w[src] * 0.92f > best_w + 0.05f) {
                        float tq[D];
                        slr_apply(f.s[nb], &f.L[nb * D * R], &f.R_mat[nb * D * R], &f.lens_q[src * D], tq);
                        float tn = vec_norm(tq);
                        if (tn > 1e-5f) {
                            float inv = 1.0f / tn;
                            for (int i = 0; i < D; ++i) new_q[i] = tq[i] * inv;
                            best_w = f.lens_w[src] * 0.92f;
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
            for (int j = 0; j < DEG; ++j) enqueue_next(f, f.nbrs[k * DEG + j]);
        }
    }

    // (B) Spectral-Resonance 2-Hop Accessibility Rewiring & Staged Bridge Spawn
    if (r == ROLE_EMPIRICAL && f.rho[k] >= 15.0f && f.kappa[k] >= 0.35f) {
        int best_res = -1;
        float best_sd = 0.08f;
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
                enqueue_next(f, k);
                enqueue_next(f, best_res);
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
                        // Exclusive slot claim via spawn_claimed (decoupled from queue!).
                        // Writes ONLY to *_next / spawn_* buffers; committed role[nb] remains ROLE_FREE in Phase 1!
                        if (atomicCAS(&f.spawn_claimed[nb], 0, 1) == 0) {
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
                            enqueue_next(f, nb);
                        }
                        break;
                    }
                }
            }
        }
    }

    // (C) Matrix-Free Commutative-Square Pathway Tension + Path-Composition Residual on Intertwiners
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

            if (hard_doubt_raised && next_doubt < 0.85f) enqueue_next(f, k);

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

            // Heuristic progress gate (not a formal Lyapunov convergence proof)
            bool making_progress = (prev_tens - rel_tens > 2e-4f) || (f.kappa[k] < 0.14f && rel_tens > 0.25f);
            if (step_norm2 > cfg.event_eps * cfg.event_eps && rel_tens > 0.02f && making_progress) {
                f.s_next[k] = 0.0f;
                for (int i = 0; i < D * R; ++i) {
                    f.L_next[k * D * R + i] = Lk[i];
                    f.R_next[k * D * R + i] = Rk[i];
                }
                dmask |= DIRTY_OP;
                if (rel_tens < 0.35f) {
                    next_kappa = fminf(0.90f, next_kappa + 0.02f * (1.0f - next_kappa));
                    next_doubt = fmaxf(0.05f, next_doubt * 0.95f);
                    enqueue_next(f, dst);
                } else {
                    next_kappa = fminf(0.15f, next_kappa + 0.005f);
                }
                enqueue_next(f, k);
            }
            f.kappa_next[k] = next_kappa;
            f.doubt_next[k] = next_doubt;
        }
    }

    if (dmask != DIRTY_NONE) f.dirty[k] = dmask;
}

// 4a. Phase 2a — Commit dirty existing units in q_curr and clear in_curr_q[]
__global__ void k_commit_active_only(DeviceFieldSoA f) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *f.q_curr_len;
    if (tid >= qlen) return;
    int k = f.q_curr[tid];
    if (k < 0 || k >= f.K) return;

    f.in_curr_q[k] = 0;
    // Never consume DIRTY_SPAWN in existing-unit commit: a ROLE_FREE slot may appear in q_curr
    // in the same round it is claimed as a new bridge for publication by k_commit_spawns!
    if (f.role[k] == ROLE_FREE) return;
    uint8_t dm = f.dirty[k] & (uint8_t)(~DIRTY_SPAWN);
    if (dm == DIRTY_NONE) return;

    if (dm & DIRTY_OP) {
        f.s[k] = f.s_next[k];
        for (int i = 0; i < D * R; ++i) {
            f.L[k * D * R + i] = f.L_next[k * D * R + i];
            f.R_mat[k * D * R + i] = f.R_next[k * D * R + i];
        }
    }
    if (dm & DIRTY_LENS) {
        for (int i = 0; i < D; ++i) f.lens_q[k * D + i] = f.lens_q_next[k * D + i];
        f.lens_w[k] = f.lens_w_next[k];
    }
    if (dm & DIRTY_META) {
        f.kappa[k] = f.kappa_next[k];
        f.doubt[k] = f.doubt_next[k];
        f.tension[k] = f.tension_next[k];
    }
    if (dm & DIRTY_NBR4) f.nbrs[k * DEG + 4] = f.nbr4_next[k];
    if (dm & DIRTY_NBR9) f.nbrs[k * DEG + 9] = f.nbr9_next[k];
    f.dirty[k] &= DIRTY_SPAWN;
}

// 4b. Phase 2b — Publish newly spawned ROLE_INTERTWINER slots staged in q_next!
// Strictly runs AFTER Phase 1 barrier, so no Phase 1 reader can ever see partially initialized state.
__global__ void k_commit_spawns(DeviceFieldSoA f) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *f.q_next_len;
    if (tid >= qlen) return;
    int nb = f.q_next[tid];
    if (nb < 0 || nb >= f.K) return;

    if (f.dirty[nb] & DIRTY_SPAWN) {
        int src = f.spawn_src[nb];
        int dst = f.spawn_dst[nb];
        f.role[nb] = ROLE_INTERTWINER;
        f.grounded[nb] = 0; // STRICT EPISTEMIC HYGIENE: never grounded in silence!
        f.rel_src[nb] = src;
        f.rel_dst[nb] = dst;
        f.kappa[nb] = f.kappa_next[nb];
        f.rho[nb] = 0.0f;
        f.doubt[nb] = f.doubt_next[nb];
        f.tension[nb] = f.tension_next[nb];
        f.s[nb] = f.s_next[nb];
        for (int i = 0; i < D * R; ++i) {
            f.L[nb * D * R + i] = f.L_next[nb * D * R + i];
            f.R_mat[nb * D * R + i] = f.R_next[nb * D * R + i];
        }
        f.nbrs[nb * DEG + 0] = src;
        f.nbrs[nb * DEG + 1] = dst;
        f.dirty[nb] = DIRTY_NONE;
        f.spawn_claimed[nb] = 0;
    }
}

// 5. Passive Physical-Time Awareness (<= 1 Hz):
// Relaxes activity-silent residual traces with elapsed physical time dt_sec.
// STRICT INVARIANT: NEVER modifies event queues or triggers cognitive work!
__global__ void k_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= f.K || f.role[k] == ROLE_FREE) return;
    float decay = expf(-dt_sec / fmaxf(1.0f, tau_sec));
    f.trace_err[k] *= decay;
}

// Host-callable C++ launchers
void launch_init_field(DeviceFieldSoA f, uint32_t seed) {
    int blk = 128;
    int grd = (f.K + blk - 1) / blk;
    k_init_field<<<grd, blk>>>(f, seed);
}

void launch_sensory_step(DeviceFieldSoA f, MediumConfig cfg) {
    k_sensory_step<<<1, 1>>>(f, cfg);
}

void launch_endo_phase1(DeviceFieldSoA f, MediumConfig cfg, int active_len) {
    if (active_len <= 0) return;
    int blk = 64;
    int grd = (active_len + blk - 1) / blk;
    k_endo_event_step<<<grd, blk>>>(f, cfg);
}

void launch_endo_phase2(DeviceFieldSoA f, int active_len, int next_len) {
    int blk = 64;
    if (active_len > 0) {
        int grd = (active_len + blk - 1) / blk;
        k_commit_active_only<<<grd, blk>>>(f);
    }
    if (next_len > 0) {
        int grd2 = (next_len + blk - 1) / blk;
        k_commit_spawns<<<grd2, blk>>>(f);
    }
}

void launch_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec) {
    int blk = 128;
    int grd = (f.K + blk - 1) / blk;
    k_passive_physical_time<<<grd, blk>>>(f, dt_sec, tau_sec);
}

} // namespace cf
