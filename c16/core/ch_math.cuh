#pragma once
// Campaign 16 — Continuum-H Unified Mathematical Primitives (Host + Device)
// Exact Dual Woodbury Fiber Ridge, Debiased Coefficient-Regressed Sparse-OMP,
// Split-Half Bimodality S_bi, and Top-PC Projected Spatial Curvature R^2.

#include "ch_types.hpp"
#include <cmath>
#include <algorithm>

#ifdef __CUDACC__
#define CH_HD __host__ __device__
#define CH_NOINLINE __noinline__
#else
#define CH_HD
#define CH_NOINLINE
#endif

namespace ch {

CH_HD inline float vdot(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

CH_HD inline float vnorm2(const float* a) { return vdot(a, a); }

CH_HD inline float vdist2(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) { float d = a[i] - b[i]; s += d * d; }
    return s;
}

CH_HD inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

CH_HD inline float sigmoidf_safe(float z) {
    z = clampf(z, -15.0f, 15.0f);
    return 1.0f / (1.0f + expf(-z));
}

// Predict using Regional Trunk prior: y = x + tr.b + tr.W * x
CH_HD inline void eval_trunk_prior(const RegionalTrunk* tr, const float* x, float* y_out) {
    if (!tr || !tr->active) {
        for (int i = 0; i < D; ++i) y_out[i] = x[i];
        return;
    }
    for (int i = 0; i < D; ++i) {
        float s = x[i] + tr->b[i];
        const float* Wi = tr->W + i * D;
        for (int j = 0; j < D; ++j) s += Wi[j] * x[j];
        y_out[i] = s;
    }
}

// Exact Dual Woodbury Fiber evaluation (frame-transportable to target center c_eval!):
//   y_hat(x) = y_prior(x) + sum_{s=0}^{n-1} (dot(x - c_eval, anc_x[s] - c_chart) + 1) * alpha[s]
// When c_eval == c_chart, this is exact local Dual Ridge; when c_eval != c_chart, it is
// parallel-transported fiber action without pulling x back toward c_chart!
CH_HD CH_NOINLINE inline void eval_dual_fiber(const float* c_chart, const float* c_eval,
                                  const float* anc_x, const float* alpha, int anc_count,
                                  const RegionalTrunk* tr_prior,
                                  const float* x, float* y_out) {
    eval_trunk_prior(tr_prior, x, y_out);
    int n = (anc_count < N_ANC) ? anc_count : N_ANC;
    for (int s = 0; s < n; ++s) {
        const float* xs = anc_x + s * D;
        float dot = 0.0f;
        for (int i = 0; i < D; ++i) dot += (x[i] - c_eval[i]) * (xs[i] - c_chart[i]);
        float k = dot + 1.0f;
        const float* as = alpha + s * D;
        for (int i = 0; i < D; ++i) y_out[i] += k * as[i];
    }
}

// Exact Dual Woodbury Solver for n <= N_ANC (48) anchors, O(n^3) independent of D!
// Solves (K + lam * I_n) * alpha = R_prior in float64 precision.
inline void solve_dual_woodbury_host(const float* center, const float* anc_x, const float* anc_y,
                                     int anc_count, float lam, const RegionalTrunk* tr_prior,
                                     float* alpha_out, int max_n = -1) {
    int n = (anc_count < N_ANC) ? anc_count : N_ANC;
    if (max_n > 0 && max_n < n) n = max_n;
    if (n <= 0) return;

    double K[N_ANC * N_ANC];
    double R[N_ANC * D];
    float yp[D];

    for (int s = 0; s < n; ++s) {
        const float* xs = anc_x + s * D;
        const float* ys = anc_y + s * D;
        for (int t = s; t < n; ++t) {
            const float* xt = anc_x + t * D;
            double dot = 0.0;
            for (int i = 0; i < D; ++i) dot += (double)(xs[i] - center[i]) * (double)(xt[i] - center[i]);
            double kv = dot + 1.0;
            K[s * n + t] = kv;
            K[t * n + s] = kv;
        }
        K[s * n + s] += (double)lam;
        eval_trunk_prior(tr_prior, xs, yp);
        for (int d = 0; d < D; ++d) R[s * D + d] = (double)(ys[d] - yp[d]);
    }

    for (int i = 0; i < n; ++i) {
        int piv = i;
        double best = fabs(K[i * n + i]);
        for (int r = i + 1; r < n; ++r) {
            double v = fabs(K[r * n + i]);
            if (v > best) { best = v; piv = r; }
        }
        if (piv != i) {
            for (int j = i; j < n; ++j) std::swap(K[i * n + j], K[piv * n + j]);
            for (int d = 0; d < D; ++d) std::swap(R[i * D + d], R[piv * D + d]);
        }
        double pv = K[i * n + i];
        if (fabs(pv) < 1e-12) continue;
        for (int j = i; j < n; ++j) K[i * n + j] /= pv;
        for (int d = 0; d < D; ++d) R[i * D + d] /= pv;
        for (int r = 0; r < n; ++r) {
            if (r == i) continue;
            double f = K[r * n + i];
            for (int j = i; j < n; ++j) K[r * n + j] -= f * K[i * n + j];
            for (int d = 0; d < D; ++d) R[r * D + d] -= f * R[i * D + d];
        }
    }
    for (int s = 0; s < n; ++s)
        for (int d = 0; d < D; ++d)
            alpha_out[s * D + d] = (float)R[s * D + d];
}

// Device/Host Debiased Coefficient-Regressed Sparse-OMP (or Raw OMP / GlobalSpan ablation)
// Projects residuals E[0..N-1][D] modulo Generator Field G[0..n_gens-1].
CH_HD CH_NOINLINE inline void project_residuals_mod_g(float* E, int N,
                                          const Generator* gens, int n_gens,
                                          bool use_debiased, bool use_global_span,
                                          float min_rel_e, float min_init_e) {
    if (N <= 0 || n_gens <= 0) return;

    // Mean-center E into Ec (save original centered copy for debiasing)
    float mu[D];
    for (int d = 0; d < D; ++d) mu[d] = 0.0f;
    for (int t = 0; t < N; ++t)
        for (int d = 0; d < D; ++d) mu[d] += E[t * D + d] / (float)N;
    float Ec[N_ANC * D];
    for (int t = 0; t < N; ++t)
        for (int d = 0; d < D; ++d) {
            float v = E[t * D + d] - mu[d];
            E[t * D + d] = v;
            Ec[t * D + d] = v;
        }

    if (use_global_span) {
        // Gram-Schmidt over ALL GEN_DIFF / GEN_EXC directions (tests Subspace Ossification!)
        float Q[D * D];
        int nQ = 0;
        for (int g = 0; g < n_gens && nQ < D; ++g) {
            if (gens[g].kind != GEN_DIFF && gens[g].kind != GEN_EXC) continue;
            float v[D];
            for (int d = 0; d < D; ++d) v[d] = gens[g].db[d];
            for (int q = 0; q < nQ; ++q) {
                float p = vdot(v, Q + q * D);
                for (int d = 0; d < D; ++d) v[d] -= p * Q[q * D + d];
            }
            float n2 = vnorm2(v);
            if (n2 > 1e-4f) {
                float inv = 1.0f / sqrtf(n2);
                for (int d = 0; d < D; ++d) Q[nQ * D + d] = v[d] * inv;
                nQ++;
            }
        }
        for (int t = 0; t < N; ++t) {
            float* rt = E + t * D;
            for (int q = 0; q < nQ; ++q) {
                float p = vdot(rt, Q + q * D);
                for (int d = 0; d < D; ++d) rt[d] -= p * Q[q * D + d];
            }
        }
        return;
    }

    // Sparse-OMP: pick at most MAX_OMP_S active atoms explaining >= min_rel_e of remaining
    // AND >= min_init_e of initial variance.
    float init_e = 0.0f;
    for (int t = 0; t < N; ++t) init_e += vnorm2(E + t * D);
    if (init_e < 1e-8f) return;

    float chosen_q[MAX_OMP_S * D];
    int used_g[MAX_OMP_S];
    int S = 0;

    for (int step = 0; step < MAX_OMP_S; ++step) {
        float tot_e = 0.0f;
        for (int t = 0; t < N; ++t) tot_e += vnorm2(E + t * D);
        if (tot_e < 1e-8f) break;

        int best_g = -1;
        float best_exp = 0.0f;
        float best_q[D];

        for (int g = 0; g < n_gens; ++g) {
            if (gens[g].kind != GEN_DIFF && gens[g].kind != GEN_EXC) continue;
            bool already = false;
            for (int s = 0; s < S; ++s) if (used_g[s] == g) { already = true; break; }
            if (already) continue;

            float q[D];
            for (int d = 0; d < D; ++d) q[d] = gens[g].db[d];
            for (int s = 0; s < S; ++s) {
                float p = vdot(q, chosen_q + s * D);
                for (int d = 0; d < D; ++d) q[d] -= p * chosen_q[s * D + d];
            }
            float n2 = vnorm2(q);
            if (n2 < 1e-4f) continue;
            float inv = 1.0f / sqrtf(n2);
            for (int d = 0; d < D; ++d) q[d] *= inv;

            float exp_e = 0.0f;
            for (int t = 0; t < N; ++t) {
                float pr = vdot(E + t * D, q);
                exp_e += pr * pr;
            }
            if (exp_e > best_exp) {
                best_exp = exp_e;
                best_g = g;
                for (int d = 0; d < D; ++d) best_q[d] = q[d];
            }
        }
        if (best_g < 0 || best_exp < min_rel_e * tot_e || best_exp < min_init_e * init_e) break;
        used_g[S] = best_g;
        for (int d = 0; d < D; ++d) chosen_q[S * D + d] = best_q[d];
        for (int t = 0; t < N; ++t) {
            float* rt = E + t * D;
            float pr = vdot(rt, best_q);
            for (int d = 0; d < D; ++d) rt[d] -= pr * best_q[d];
        }
        S++;
    }

    if (!use_debiased || S == 0) return;

    // Debiased Coefficient-Regressed Sparse-OMP:
    // Regress Ec on C[t, a] = dot(Ec[t], chosen_q[a]) via exact S x S solve (S <= 4!)
    // Removes 100% of angular estimation leakage from noisy organic generators!
    float C[N_ANC * MAX_OMP_S];
    for (int t = 0; t < N; ++t)
        for (int a = 0; a < S; ++a)
            C[t * S + a] = vdot(Ec + t * D, chosen_q + a * D);

    double A[MAX_OMP_S * MAX_OMP_S];
    double B[MAX_OMP_S * D];
    for (int i = 0; i < S * S; ++i) A[i] = 0.0;
    for (int i = 0; i < S * D; ++i) B[i] = 0.0;
    for (int a = 0; a < S; ++a) A[a * S + a] = 1e-4;
    for (int t = 0; t < N; ++t) {
        for (int a = 0; a < S; ++a) {
            double ca = (double)C[t * S + a];
            for (int b = 0; b < S; ++b) A[a * S + b] += ca * (double)C[t * S + b];
            for (int d = 0; d < D; ++d) B[a * D + d] += ca * (double)Ec[t * D + d];
        }
    }
    for (int i = 0; i < S; ++i) {
        int piv = i;
        double best = fabs(A[i * S + i]);
        for (int r = i + 1; r < S; ++r) {
            double v = fabs(A[r * S + i]);
            if (v > best) { best = v; piv = r; }
        }
        if (piv != i) {
            for (int j = i; j < S; ++j) { double tmp = A[i * S + j]; A[i * S + j] = A[piv * S + j]; A[piv * S + j] = tmp; }
            for (int d = 0; d < D; ++d) { double tmp = B[i * D + d]; B[i * D + d] = B[piv * D + d]; B[piv * D + d] = tmp; }
        }
        double pv = A[i * S + i];
        if (fabs(pv) < 1e-12) continue;
        for (int j = i; j < S; ++j) A[i * S + j] /= pv;
        for (int d = 0; d < D; ++d) B[i * D + d] /= pv;
        for (int r = 0; r < S; ++r) {
            if (r == i) continue;
            double f = A[r * S + i];
            for (int j = i; j < S; ++j) A[r * S + j] -= f * A[i * S + j];
            for (int d = 0; d < D; ++d) B[r * D + d] -= f * B[i * D + d];
        }
    }
    for (int t = 0; t < N; ++t) {
        for (int d = 0; d < D; ++d) {
            double pred = 0.0;
            for (int a = 0; a < S; ++a) pred += (double)C[t * S + a] * B[a * D + d];
            E[t * D + d] = (float)((double)Ec[t * D + d] - pred);
        }
    }
}

// Split-half bimodal Fisher discriminant S_bi + Top-PC Projected Spatial Curvature R^2!
CH_HD CH_NOINLINE inline void analyze_residual_structure(const float* E, const float* anc_x, int N,
                                             float* out_u, float& out_sbi, float& out_shift,
                                             float& out_var, float& out_spr2) {
    out_sbi = 0.0f; out_shift = 0.0f; out_var = 0.0f; out_spr2 = -1.0f;
    int half = N / 2;
    if (half < 6) return;

    float mu[D];
    for (int d = 0; d < D; ++d) mu[d] = 0.0f;
    for (int t = 0; t < half; ++t)
        for (int d = 0; d < D; ++d) mu[d] += E[t * D + d] / (float)half;

    float vsum = 0.0f;
    for (int t = half; t < N; ++t) {
        float s = 0.0f;
        for (int d = 0; d < D; ++d) { float df = E[t * D + d] - mu[d]; s += df * df; }
        vsum += s;
    }
    out_var = vsum / (float)(N - half);

    // Top residual PC fit strictly on first half [0..half-1]
    float u[D];
    for (int d = 0; d < D; ++d) u[d] = (d == 0) ? 1.0f : 0.07f * ((d & 1) ? 1.0f : -1.0f);
    for (int it = 0; it < 20; ++it) {
        float w[D];
        for (int d = 0; d < D; ++d) w[d] = 0.0f;
        for (int t = 0; t < half; ++t) {
            float p = 0.0f;
            for (int d = 0; d < D; ++d) p += (E[t * D + d] - mu[d]) * u[d];
            for (int d = 0; d < D; ++d) w[d] += p * (E[t * D + d] - mu[d]);
        }
        float nrm = sqrtf(vnorm2(w) + 1e-12f);
        for (int d = 0; d < D; ++d) u[d] = w[d] / nrm;
    }
    for (int d = 0; d < D; ++d) out_u[d] = u[d];

    // Held-out second half [half..N-1] projections
    float proj[N_ANC];
    float pmean = 0.0f;
    int m = N - half;
    for (int t = 0; t < m; ++t) {
        float p = 0.0f;
        for (int d = 0; d < D; ++d) p += (E[(half + t) * D + d] - mu[d]) * u[d];
        proj[t] = p;
        pmean += p;
    }
    pmean /= (float)m;

    // 1. Bimodal Fisher discriminant S_bi
    int n_po = 0, n_ne = 0;
    float m1 = 0.0f, m2 = 0.0f;
    for (int t = 0; t < m; ++t) {
        float v = proj[t] - pmean;
        if (v >= 0.0f) { m1 += v; n_po++; } else { m2 += v; n_ne++; }
    }
    if (n_po >= 3 && n_ne >= 3) {
        m1 /= (float)n_po; m2 /= (float)n_ne;
        float vw = 0.0f;
        for (int t = 0; t < m; ++t) {
            float v = proj[t] - pmean;
            float df = (v >= 0.0f) ? (v - m1) : (v - m2);
            vw += df * df;
        }
        vw /= (float)m;
        float gap = m1 - m2;
        out_shift = 0.5f * gap;
        out_sbi = (gap * gap) / (4.0f * vw + 1e-4f);
    }

    // 2. Top-PC Projected Leave-One-Out Spatial Smoothness R^2 (with temporal gap |j - t| > 3!)
    if (anc_x) {
        float sse = 0.0f, sst = 0.0f;
        for (int t = 0; t < m; ++t) {
            float d1 = 1e30f, d2 = 1e30f;
            int j1 = -1, j2 = -1;
            const float* xt = anc_x + (half + t) * D;
            for (int j = 0; j < m; ++j) {
                if (abs(j - t) <= 3) continue; // strict temporal gap against hysteresis!
                float dist = vdist2(xt, anc_x + (half + j) * D);
                if (dist < d1) { d2 = d1; j2 = j1; d1 = dist; j1 = j; }
                else if (dist < d2) { d2 = dist; j2 = j; }
            }
            float pred = pmean;
            if (j1 >= 0 && j2 >= 0) pred = 0.5f * (proj[j1] + proj[j2]);
            else if (j1 >= 0) pred = proj[j1];
            float err = proj[t] - pred;
            float dev = proj[t] - pmean;
            sse += err * err;
            sst += dev * dev;
        }
        if (sst > 1e-6f) out_spr2 = 1.0f - sse / sst;
    }
}

} // namespace ch
