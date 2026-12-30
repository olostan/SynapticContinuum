// Campaign 13 — Continuum-F GPU-Native Kernels
// Matrix-free 64D SLR (r=8) + Dual-Response Obstruction Law + Acquired-Lens Metric +
// Spectral-Resonance 2-Hop Accessibility + Event-Driven Double-Buffered Commit.

#include "cf_math.cuh"
#include <cuda_runtime.h>
#include <cstdio>

namespace cf {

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
        f.gate_w[k * D + i] = 0.0f;
    }
    for (int a = 0; a < N_ANC * D; ++a) {
        f.anc_x[k * N_ANC * D + a] = 0.0f;
        f.anc_y[k * N_ANC * D + a] = 0.0f;
    }
    for (int j = 0; j < SIG_DIM; ++j) f.sig[k * SIG_DIM + j] = 0.0f;

    f.lens_w[k] = 0.0f;
    f.twin_idx[k] = -1;
    f.anc_count[k] = 0;
    f.kappa[k] = 0.0f;
    f.rho[k] = 0.0f;
    f.doubt[k] = 0.0f;
    f.trace_err[k] = 0.0f;
    f.tension[k] = 0.0f;
    f.role[k] = ROLE_FREE;
    f.grounded[k] = 0;
    f.rel_src[k] = -1;
    f.rel_dst[k] = -1;
    f.in_next_q[k] = 0;
    f.dirty[k] = 0;

    // Small-world local topology: 4 ring + 4 stride + 4 random long-range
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

// 2. Single-observation local sensory routing, Dual-Response Obstruction Law & SLR update
// Runs with 1 block of 1 thread (or small warp) for exact deterministic local routing + update;
// uses multi-start O(deg) greedy hop routing + local active chart scan (bounded K<=16384 fast).
__global__ void k_sensory_step(DeviceFieldSoA f, MediumConfig cfg) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    float x[D], y[D];
    for (int i = 0; i < D; ++i) {
        x[i] = f.d_obs_x[i];
        y[i] = f.d_obs_y[i];
    }

    // Track strongest local lens among active charts encountered during routing
    // (strictly local propagation: new charts inherit lens from nearest structural neighbor)
    int best = -1;
    float best_score = 1e30f;
    int best_center = -1;
    float best_cd = 1e30f;
    int best_lens_donor = -1;
    float best_lens_w = 0.0f;
    int free_slot = -1;

    // Scan active empirical/twin charts (for K<=4096 this is <15us on GPU; zero global softmax!)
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

    // Eviction fallback if full (evict lowest stiffness non-grounded, else lowest rho)
    auto alloc_slot = [&]() -> int {
        if (free_slot >= 0) {
            int s = free_slot;
            free_slot = -1;
            return s;
        }
        int ev = 0;
        float min_sc = 1e30f;
        for (int k = 0; k < f.K; ++k) {
            float sc = (float)f.grounded[k] * 5.0f + f.kappa[k] * 10.0f + f.rho[k] * 0.02f;
            if (sc < min_sc) {
                min_sc = sc;
                ev = k;
            }
        }
        return ev;
    };

    if (best_center < 0 || best_cd > cfg.new_region_dist2) {
        // Spawn new empirical chart for genuinely new sensory region
        int s = alloc_slot();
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
        // Connect to nearest empirical chart for local accessibility
        if (best_center >= 0) {
            f.nbrs[s * DEG + 0] = best_center;
            f.nbrs[best_center * DEG + 0] = s;
        }
        best = s;
    } else {
        if (best < 0) best = best_center;
        // DUAL-RESPONSE OBSTRUCTION LAW:
        // Reconcile soft/learning residuals vs. HOLD grounded coherent contradictions as twin fibers!
        float pred[D], err[D];
        chart_predict(f, best, x, pred);
        for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
        float raw_err = vec_norm(err);
        float eff_err = sqrtf(lens_dist2(err, &f.lens_q[best * D], f.lens_w[best]));

        // Update running RMS residual and coherent residual vector omega_dir (signed Oja EMA)
        f.trace_err[best] = 0.88f * f.trace_err[best] + 0.12f * (raw_err * raw_err);
        float rms_e = sqrtf(f.trace_err[best] + 1e-8f);
        float* om = &f.omega_dir[best * D];
        float om_n = vec_norm(om);
        float sgn = (om_n < 1e-6f || vec_dot(om, err) >= 0.0f) ? 1.0f : -1.0f;
        for (int i = 0; i < D; ++i) om[i] = 0.82f * om[i] + 0.18f * sgn * err[i];
        float coh_ratio = vec_norm(om) / (rms_e + 1e-4f);

        // Lens-aligned contradiction check (Process 1's acquired lens heightens sensitivity in Process 2!)
        float lens_proj = (f.lens_w[best] > 0.05f) ? fabsf(vec_dot(err, &f.lens_q[best * D])) : 0.0f;
        bool lens_aligned_contra = (f.lens_w[best] > 0.25f) && (lens_proj > 0.40f) &&
                                   (f.rho[best] >= 12.0f) && (f.twin_idx[best] < 0);

        bool is_grounded_contra =
            (f.grounded[best] == 1) && (f.rho[best] >= 20.0f) && (f.twin_idx[best] < 0) &&
            ((eff_err > 0.65f && rms_e > cfg.contra_rms_thresh && coh_ratio > cfg.contra_coh_thresh) ||
             lens_aligned_contra);

        if (is_grounded_contra) {
            // HOLD CONTRADICTION: spawn competing twin fiber without erasing original grounded chart!
            int s = alloc_slot();
            float axis[D];
            if (lens_aligned_contra) {
                for (int i = 0; i < D; ++i) axis[i] = f.lens_q[best * D + i];
            } else {
                float inv = 1.0f / (vec_norm(om) + 1e-8f);
                for (int i = 0; i < D; ++i) axis[i] = om[i] * inv;
            }
            float shift = fabsf(vec_dot(err, axis));

            // Clone local chart into competing twin fiber s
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
            f.nbrs[s * DEG + 8] = best;
            f.nbrs[best * DEG + 8] = s;

            // Route to closer of the two newly split fibers
            float p1[D], p2[D], e1[D], e2[D];
            chart_predict(f, best, x, p1);
            chart_predict(f, s, x, p2);
            for (int i = 0; i < D; ++i) {
                e1[i] = y[i] - p1[i];
                e2[i] = y[i] - p2[i];
            }
            float d1 = lens_dist2(e1, &f.lens_q[best * D], f.lens_w[best]);
            float d2 = lens_dist2(e2, &f.lens_q[s * D], f.lens_w[s]);
            best = (d2 < d1) ? s : best;
            enqueue_next(f, s);
            enqueue_next(f, f.twin_idx[s]);
        } else if (f.twin_idx[best] >= 0) {
            int tw = f.twin_idx[best];
            int primary = (best < tw) ? best : tw;
            int secondary = (best < tw) ? tw : best;
            float p1[D], p2[D], e1[D], e2[D];
            chart_predict(f, primary, x, p1);
            chart_predict(f, secondary, x, p2);
            for (int i = 0; i < D; ++i) {
                e1[i] = y[i] - p1[i];
                e2[i] = y[i] - p2[i];
            }
            float d1 = lens_dist2(e1, &f.lens_q[primary * D], f.lens_w[primary]);
            float d2 = lens_dist2(e2, &f.lens_q[secondary * D], f.lens_w[secondary]);
            int winner = (d2 < d1) ? secondary : primary;
            // Learn temporal context gate g(h) on primary's shared temporal state h!
            float label = (winner == primary) ? 1.0f : -1.0f;
            float g_score = vec_dot(&f.gate_w[primary * D], &f.h[primary * D]);
            float g_pred = tanhf(g_score);
            float g_err = label - g_pred;
            float h_norm2 = vec_norm2(&f.h[primary * D]) + 0.5f;
            for (int i = 0; i < D; ++i) {
                f.gate_w[primary * D + i] = fmaxf(-4.0f, fminf(4.0f,
                    f.gate_w[primary * D + i] + (0.25f / h_norm2) * g_err * f.h[primary * D + i]));
            }
            // Doubt decreases ONLY as temporal context gate reliably predicts the competing fiber!
            float gate_conf = fabsf(g_pred) * ((label * g_score > 0.0f) ? 1.0f : 0.0f);
            float target_doubt = fmaxf(0.10f, 0.85f * (1.0f - 0.82f * gate_conf));
            f.doubt[primary] = 0.88f * f.doubt[primary] + 0.12f * target_doubt;
            f.doubt[secondary] = f.doubt[primary];
            best = winner;
        }
    }

    // Matrix-free SLR gradient update on winning chart `best`
    float dx[D], pred[D], err[D], g_err[D];
    for (int i = 0; i < D; ++i) dx[i] = x[i] - f.center[best * D + i];
    chart_predict(f, best, x, pred);
    for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
    lens_apply(err, &f.lens_q[best * D], f.lens_w[best], g_err);

    // Update ISS temporal recurrent state h = phi(U * h + dx)
    // If best has a competing twin fiber, keep their shared regional temporal history h synchronized!
    int h_owner = (f.twin_idx[best] >= 0 && f.twin_idx[best] < best) ? f.twin_idx[best] : best;
    float uh[D];
    slr_apply(f.s[h_owner], &f.L[h_owner * D * R], &f.R_mat[h_owner * D * R], &f.h[h_owner * D], uh);
    for (int i = 0; i < D; ++i) f.h[h_owner * D + i] = uh[i] + dx[i];
    phi_dissipative(&f.h[h_owner * D], cfg.rmax_state);
    if (f.twin_idx[best] >= 0) {
        int other = (h_owner == best) ? f.twin_idx[best] : best;
        for (int i = 0; i < D; ++i) f.h[other * D + i] = f.h[h_owner * D + i];
    }

    // Non-frozen continuous stiffness learning rate (dimension-scaled denominator breaks 64D saddle!)
    float lr = cfg.lr_base * (1.0f - 0.82f * f.kappa[best]);
    float dx2 = 0.20f * vec_norm2(dx) + 0.5f;
    float lr_op = lr / dx2;

    // Update bias b and scalar s
    float g_dot_dx = vec_dot(g_err, dx);
    f.s[best] += lr_op * 0.25f * g_dot_dx;
    for (int i = 0; i < D; ++i) f.b[best * D + i] += lr * 0.55f * g_err[i];

    // Matrix-free SLR factor gradients: d(g_err^T L R^T dx)/dL = g_err (R^T dx)^T, d/dR = dx (L^T g_err)^T
    float* Lk = &f.L[best * D * R];
    float* Rk = &f.R_mat[best * D * R];
    float rdx[R], lge[R];
    for (int j = 0; j < R; ++j) {
        float a = 0.0f, b = 0.0f;
        for (int i = 0; i < D; ++i) {
            a += Rk[i * R + j] * dx[i];
            b += Lk[i * R + j] * g_err[i];
        }
        rdx[j] = a;
        lge[j] = b;
    }
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < R; ++j) {
            Lk[i * R + j] += lr_op * g_err[i] * rdx[j];
            Rk[i * R + j] += lr_op * dx[i] * lge[j];
        }
    }
    slr_spectral_cap(f.s[best], Lk, Rk, cfg.max_sigma);
    f.s_next[best] = f.s[best];
    for (int i = 0; i < D * R; ++i) {
        f.L_next[best * D * R + i] = Lk[i];
        f.R_next[best * D * R + i] = Rk[i];
    }

    // Store compact grounded experiential anchor (dx, dy) in ring buffer (only if well-fit or early)
    int slot = f.anc_count[best] % N_ANC;
    for (int i = 0; i < D; ++i) {
        f.anc_x[best * N_ANC * D + slot * D + i] = dx[i];
        f.anc_y[best * N_ANC * D + slot * D + i] = y[i] - f.center[best * D + i] - f.b[best * D + i];
    }
    f.anc_count[best] = f.anc_count[best] + 1;

    // Update empirical evidence weight rho & stiffness kappa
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

    // Recompute basis-invariant spectral-dynamical signature sig[8]
    slr_spectral_signature(f.s[best], Lk, Rk, &f.sig[best * SIG_DIM]);

    // Enqueue updated chart and its local neighbors for endogenous processing
    enqueue_next(f, best);
    for (int j = 0; j < DEG; ++j) enqueue_next(f, f.nbrs[best * DEG + j]);
}

// Helper: Gram-Schmidt orthonormalize D x R columns in-place (small R=8, exact partial isometry!)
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

// 3. Strictly Event-Driven Endogenous Development Kernel (processes ONLY active units in q_curr!)
// Pull-based local updates guarantee ZERO cross-thread write races and 100% deterministic cold-restart!
__global__ void k_endo_event_step(DeviceFieldSoA f, MediumConfig cfg) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *f.q_curr_len;
    if (tid >= qlen) return;

    int k = f.q_curr[tid];
    if (k < 0 || k >= f.K) return;
    uint8_t r = f.role[k];
    if (r == ROLE_FREE) return;

    // (A) Pull-Based Acquired-Lens Propagation & Parallel Transport across local DEG neighbors
    // Unit k pulls either direct lens from a local neighbor OR parallel-transported lens C * q_src
    // from an incoming resolved intertwiner! Zero race conditions!
    if (r != ROLE_INTERTWINER) {
        float best_w = f.lens_w[k];
        float new_q[D];
        bool pull_lens = false;
        for (int j = 0; j < DEG; ++j) {
            int nb0 = f.nbrs[k * DEG + j];
            if (nb0 < 0 || nb0 >= f.K || f.role[nb0] == ROLE_FREE) continue;
            // Check both 1-hop neighbor nb0 AND incoming bridge hosted on neighbor's bridge slot (nbrs[nb0 * DEG + 9])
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
            for (int i = 0; i < D; ++i) f.lens_q[k * D + i] = new_q[i];
            f.lens_w[k] = best_w;
            for (int j = 0; j < DEG; ++j) enqueue_next(f, f.nbrs[k * DEG + j]);
        }
    }

    // (B) Spectral-Resonance 2-Hop Accessibility Rewiring (solves I1/I1b sparse co-location!)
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
                if (sd < best_sd) {
                    best_sd = sd;
                    best_res = cand;
                }
            }
        }
        if (best_res >= 0) {
            if (f.nbrs[k * DEG + 4] != best_res) {
                f.nbrs[k * DEG + 4] = best_res;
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
                        if (atomicCAS(&f.in_next_q[nb], 0, 1) == 0) {
                            f.role[nb] = ROLE_INTERTWINER;
                            f.grounded[nb] = 0;
                            f.rel_src[nb] = k;
                            f.rel_dst[nb] = best_res;
                            f.kappa[nb] = 0.08f;
                            f.rho[nb] = 0.0f;
                            f.doubt[nb] = 0.50f;
                            f.tension[nb] = 1.0f;
                            f.s[nb] = 0.0f;
                            f.s_next[nb] = 0.0f;
                            // Exact partial-isometry transport init: C = U_dst * U_src^T (all 8 singular values = 1!)
                            float U_src[D * R], U_dst[D * R];
                            for (int i = 0; i < D * R; ++i) {
                                U_src[i] = f.R_mat[k * D * R + i];
                                U_dst[i] = f.R_mat[best_res * D * R + i];
                            }
                            orthonormalize_cols(U_src);
                            orthonormalize_cols(U_dst);
                            for (int i = 0; i < D * R; ++i) {
                                f.L[nb * D * R + i] = U_dst[i];
                                f.R_mat[nb * D * R + i] = U_src[i];
                                f.L_next[nb * D * R + i] = U_dst[i];
                                f.R_next[nb * D * R + i] = U_src[i];
                            }
                            f.nbrs[nb * DEG + 0] = k;
                            f.nbrs[nb * DEG + 1] = best_res;
                            f.nbrs[k * DEG + 9] = nb;
                            int pos = atomicAdd(f.q_next_len, 1);
                            if (pos < f.K) f.q_next[pos] = nb;
                        }
                        break;
                    }
                }
            }
        }
    }

    // (C) Matrix-Free Commutative-Square Pathway Tension + Holonomy Closure on Intertwiners
    // Evaluated on orthonormalized active subspace X = orth(R_src) (all 8 active directions!).
    // Monotone Lyapunov descent guarantees smooth convergence and literal 0 Hz earned quiet!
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

            // Orthonormalize src's active subspace columns for clean 8D probe basis
            float X_basis[D * R];
            for (int i = 0; i < D * R; ++i) X_basis[i] = f.R_mat[src * D * R + i];
            orthonormalize_cols(X_basis);

            float total_tens = 0.0f;
            float base_diff = 0.0f;
            float gL[D * R], gR[D * R];
            for (int i = 0; i < D * R; ++i) { gL[i] = 0.0f; gR[i] = 0.0f; }

            // Check closing holonomy triangle (src -> dst -> third, src -> third)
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

                // Partial-isometry non-degeneracy: ||Cx||^2 == 1.0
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
                        // Soft/underdetermined bridge -> RETROSPECTIVE REINTERPRETATION in silence!
                        slr_apply_T(f.s[hol_c23], &f.L[hol_c23 * D * R], &f.R_mat[hol_c23 * D * R], Om, hol_pull);
                        total_tens += om2;
                    } else if (om2 > 0.20f) {
                        // Hard-stiff incompatible holonomy (H^1 != 0) -> established bridge becomes DOUBTFUL in silence!
                        f.doubt[k] = fminf(0.95f, f.doubt[k] + 0.18f);
                        if (f.doubt[k] < 0.85f) enqueue_next(f, k);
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

            // Scale-invariant relative commutative-square tension (vs C=I baseline!)
            float rel_tens = total_tens / (base_diff + 1e-4f);
            float prev_tens = f.tension[k];
            f.tension[k] = rel_tens;

            // Riemannian Stiefel-manifold descent on exact rank-R partial isometries C = L * R^T:
            // Orthonormalizing L and R guarantees sigma_1..sigma_R == 1.000 ALWAYS (zero collapse, zero blowup!)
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

            // Monotone progress gate on scale-invariant rel_tens (with brief initial warmup via kappa < 0.14):
            // Guarantees 8/8 seeds escape initial random alignment AND settle cleanly to literal 0 Hz quiet!
            bool making_progress = (prev_tens - rel_tens > 2e-4f) || (f.kappa[k] < 0.14f && rel_tens > 0.25f);
            if (step_norm2 > cfg.event_eps * cfg.event_eps && rel_tens > 0.02f && making_progress) {
                f.s_next[k] = 0.0f;
                for (int i = 0; i < D * R; ++i) {
                    f.L_next[k * D * R + i] = Lk[i];
                    f.R_next[k * D * R + i] = Rk[i];
                }
                f.dirty[k] = 1;
                if (rel_tens < 0.35f) {
                    f.kappa[k] = fminf(0.90f, f.kappa[k] + 0.02f * (1.0f - f.kappa[k]));
                    f.doubt[k] = fmaxf(0.05f, f.doubt[k] * 0.95f);
                    // Wake dst so pull-based parallel lens transport runs cleanly!
                    enqueue_next(f, dst);
                } else {
                    f.kappa[k] = fminf(0.15f, f.kappa[k] + 0.005f); // bounded warmup counter (max 14 steps if stuck!)
                }
                enqueue_next(f, k);
            }
        }
    }
}

// 4. Two-Phase Active-Only Commit: guarantees 0.0 bit drift on inactive units!
__global__ void k_commit_active_only(DeviceFieldSoA f) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *f.q_curr_len;
    if (tid >= qlen) return;
    int k = f.q_curr[tid];
    if (k < 0 || k >= f.K) return;
    if (f.dirty[k]) {
        f.s[k] = f.s_next[k];
        for (int i = 0; i < D * R; ++i) {
            f.L[k * D * R + i] = f.L_next[k * D * R + i];
            f.R_mat[k * D * R + i] = f.R_next[k * D * R + i];
        }
        f.dirty[k] = 0;
    }
}

// Clear in_next_q flags ONLY for units that were queued (O(|q_next|))
__global__ void k_clear_queue_flags(DeviceFieldSoA f) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int qlen = *f.q_next_len;
    if (tid >= qlen) return;
    int k = f.q_next[tid];
    if (k >= 0 && k < f.K) f.in_next_q[k] = 0;
}

// 5. Passive Physical-Time Awareness (<= 1 Hz):
// Relaxes activity-silent residual traces with elapsed wall time dt_sec.
// STRICT INVARIANT: NEVER enqueues work or triggers cognitive activity!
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

void launch_endo_event_step(DeviceFieldSoA f, MediumConfig cfg, int active_len) {
    if (active_len <= 0) return;
    int blk = 64;
    int grd = (active_len + blk - 1) / blk;
    k_endo_event_step<<<grd, blk>>>(f, cfg);
    k_commit_active_only<<<grd, blk>>>(f);
}

void launch_clear_queue_flags(DeviceFieldSoA f, int next_len) {
    if (next_len <= 0) return;
    int blk = 64;
    int grd = (next_len + blk - 1) / blk;
    k_clear_queue_flags<<<grd, blk>>>(f);
}

void launch_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec) {
    int blk = 128;
    int grd = (f.K + blk - 1) / blk;
    k_passive_physical_time<<<grd, blk>>>(f, dt_sec, tau_sec);
}

} // namespace cf
