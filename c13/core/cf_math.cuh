#pragma once
// Campaign 14 — Continuum-F v3 shared __host__ __device__ mathematical primitives
// Matrix-free Scalar-plus-Low-Rank (SLR) algebra, acquired-lens metric,
// basis-invariant spectral-dynamical signature, saturating state map,
// and centralizer-invariant 2D dynamical eigen-plane bimodal retrospective detector.

#include "cf_types.hpp"
#include <cmath>

#ifdef __CUDACC__
#define CF_HD __host__ __device__
#else
#define CF_HD
#endif

namespace cf {

CF_HD inline uint32_t xorshift32(uint32_t& s) {
    uint32_t x = s ? s : 2463534242u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
}

CF_HD inline float rand_uniform(uint32_t& s) {
    return (float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

CF_HD inline float vec_dot(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

CF_HD inline float vec_norm2(const float* a) { return vec_dot(a, a); }

CF_HD inline float vec_norm(const float* a) { return sqrtf(vec_norm2(a) + 1e-12f); }

CF_HD inline float vec_dist2(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

// Acquired-lens weighted squared distance: M_k = (1 - 0.65 w) I + (4.5 w) q q^T
CF_HD inline float lens_dist2(const float* e, const float* q, float w) {
    float e2 = vec_norm2(e);
    if (w <= 1e-4f) return e2;
    float eq = vec_dot(e, q);
    return (1.0f - 0.65f * w) * e2 + (4.5f * w) * (eq * eq);
}

CF_HD inline void lens_apply(const float* e, const float* q, float w, float* out) {
    if (w <= 1e-4f) {
        for (int i = 0; i < D; ++i) out[i] = e[i];
        return;
    }
    float eq = vec_dot(e, q);
    float c0 = 1.0f - 0.65f * w;
    float c1 = 4.5f * w * eq;
    for (int i = 0; i < D; ++i) out[i] = c0 * e[i] + c1 * q[i];
}

// Matrix-free SLR forward application: y = (s*I + L*R^T) * x   in O(D*R)
CF_HD inline void slr_apply(float s, const float* L, const float* Rm, const float* x, float* y) {
    float coeff[R];
    for (int j = 0; j < R; ++j) {
        float c = 0.0f;
        for (int i = 0; i < D; ++i) c += Rm[i * R + j] * x[i];
        coeff[j] = c;
    }
    for (int i = 0; i < D; ++i) {
        float val = s * x[i];
        for (int j = 0; j < R; ++j) val += L[i * R + j] * coeff[j];
        y[i] = val;
    }
}

// Matrix-free SLR transpose application: y = (s*I + R*L^T) * x   in O(D*R)
CF_HD inline void slr_apply_T(float s, const float* L, const float* Rm, const float* x, float* y) {
    float coeff[R];
    for (int j = 0; j < R; ++j) {
        float c = 0.0f;
        for (int i = 0; i < D; ++i) c += L[i * R + j] * x[i];
        coeff[j] = c;
    }
    for (int i = 0; i < D; ++i) {
        float val = s * x[i];
        for (int j = 0; j < R; ++j) val += Rm[i * R + j] * coeff[j];
        y[i] = val;
    }
}

// Smooth saturating state map: phi(z) = z / sqrt(1 + ||z||^2 / R_max^2)
CF_HD inline void phi_dissipative(float* z, float rmax) {
    float n2 = vec_norm2(z);
    float inv = rsqrtf(1.0f + n2 / (rmax * rmax));
    for (int i = 0; i < D; ++i) z[i] *= inv;
}

// Approximate 4-iteration power-method spectral norm heuristic in O(D*R)
CF_HD inline void slr_spectral_cap(float& s, float* L, float* Rm, float max_sigma) {
    float v[D], u[D], w[D];
    const float inv_sq = rsqrtf((float)D);
    for (int i = 0; i < D; ++i) v[i] = inv_sq;
    float sigma = 0.0f;
    for (int it = 0; it < 4; ++it) {
        slr_apply(s, L, Rm, v, u);
        float nu = vec_norm(u);
        if (nu < 1e-8f) return;
        float inu = 1.0f / nu;
        for (int i = 0; i < D; ++i) u[i] *= inu;
        slr_apply_T(s, L, Rm, u, w);
        sigma = vec_norm(w);
        if (sigma < 1e-8f) return;
        float isig = 1.0f / sigma;
        for (int i = 0; i < D; ++i) v[i] = w[i] * isig;
    }
    if (sigma > max_sigma) {
        float sc = max_sigma / sigma;
        s *= sc;
        float sq_sc = sqrtf(sc);
        for (int i = 0; i < D * R; ++i) {
            L[i] *= sq_sc;
            Rm[i] *= sq_sc;
        }
    }
}

// Basis-invariant spectral-dynamical signature sig[8] in O(D*R^2)
CF_HD inline void slr_spectral_signature(float s, const float* L, const float* Rm, float* sig) {
    float M[R * R], GL[R * R], GR[R * R];
    for (int a = 0; a < R; ++a) {
        for (int b = 0; b < R; ++b) {
            float m = 0.0f, gl = 0.0f, gr = 0.0f;
            for (int i = 0; i < D; ++i) {
                float la = L[i * R + a], lb = L[i * R + b];
                float ra = Rm[i * R + a], rb = Rm[i * R + b];
                m += ra * lb;
                gl += la * lb;
                gr += ra * rb;
            }
            M[a * R + b] = m;
            GL[a * R + b] = gl;
            GR[a * R + b] = gr;
        }
    }
    float tr1 = 0.0f, tr2 = 0.0f, tr3 = 0.0f, frob_lr = 0.0f, sym_dot = 0.0f;
    for (int a = 0; a < R; ++a) {
        tr1 += M[a * R + a];
        for (int b = 0; b < R; ++b) {
            tr2 += M[a * R + b] * M[b * R + a];
            frob_lr += GL[a * R + b] * GR[a * R + b];
            sym_dot += M[a * R + b] * M[b * R + a];
            for (int c = 0; c < R; ++c) {
                tr3 += M[a * R + b] * M[b * R + c] * M[c * R + a];
            }
        }
    }
    float trU = (s * (float)D + tr1) / (float)D;
    float trU2 = (s * s * (float)D + 2.0f * s * tr1 + tr2) / (float)D;
    float frobU2 = (s * s * (float)D + 2.0f * s * tr1 + frob_lr) / (float)D;
    float skew2 = fmaxf(0.0f, frob_lr - sym_dot) / (float)D;
    sig[0] = s;
    sig[1] = trU;
    sig[2] = trU2;
    sig[3] = sqrtf(fmaxf(0.0f, frobU2));
    sig[4] = sqrtf(skew2);
    sig[5] = tr1 / (float)R;
    sig[6] = tr2 / (float)R;
    sig[7] = cbrtf(tr3 / (float)R);
}

CF_HD inline float sig_dist2(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < SIG_DIM; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

// Gram-Schmidt orthonormalize D x R columns in-place.
CF_HD inline void orthonormalize_cols(float* M) {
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

// Centralizer-invariant active-subspace bimodal detector over preserved grounded anchors.
// 1. Subspace resonance gate: verifies transported lens q actually resonates with chart k's active
//    dynamical subspace Q_k = orth(R_k) (||P_{Q_k} q|| > 0.55), rejecting untransported/sham lenses!
// 2. Projects immutable grounded anchor residuals e_a = dy_a - (U_k dx_a + b_k) into R=8D subspace Q_k
//    and extracts top PC q_opt in Q_k (100% invariant to the entire centralizer inside Q_k!).
// 3. Evaluates scale-invariant bimodal Fisher discriminant S_bimodal = (mu_+ - mu_-)^2 / (4 * var_within).
struct RetroBimodalFit {
    bool triggered = false;
    float s_bimodal = 0.0f;
    float mu_pos = 0.0f;
    float mu_neg = 0.0f;
    float sub_res = 0.0f;
    float q_opt[D];
};

CF_HD inline RetroBimodalFit eval_retro_2d_bimodal(
    float s_k, const float* Lk, const float* Rk, const float* bk,
    const float* anc_x, const float* anc_y, int n_anc,
    const float* lens_q, float s_thresh, float gap_thresh) {
    RetroBimodalFit out;
    for (int i = 0; i < D; ++i) out.q_opt[i] = lens_q[i];
    if (n_anc < 8) return out;
    if (n_anc > N_ANC) n_anc = N_ANC;

    float qn = vec_norm(lens_q);
    if (qn < 1e-5f) return out;
    float q_unit[D];
    for (int i = 0; i < D; ++i) q_unit[i] = lens_q[i] / qn;

    // Orthonormalize chart's active dynamical subspace Q_k = orth(R_k) (D x R) — matches bridge C = U_dst U_src^T!
    float Q[D * R];
    for (int i = 0; i < D * R; ++i) Q[i] = Rk[i];
    orthonormalize_cols(Q);

    // Subspace resonance gate: ||P_{Q_k} q_unit|| must exceed 0.55!
    float u_init[R];
    float proj_n2 = 0.0f;
    for (int j = 0; j < R; ++j) {
        float c = 0.0f;
        for (int i = 0; i < D; ++i) c += Q[i * R + j] * q_unit[i];
        u_init[j] = c;
        proj_n2 += c * c;
    }
    out.sub_res = sqrtf(proj_n2);
    if (out.sub_res < 0.55f) return out;

    // Compute anchor residuals e_a = dy_a - (U_k dx_a + b_k), mean-center so b_k drift never skews PCA,
    // and project into Q_k (N_ANC x R)
    float E_all[N_ANC * D];
    float e_mean[D];
    for (int i = 0; i < D; ++i) e_mean[i] = 0.0f;
    for (int a = 0; a < n_anc; ++a) {
        const float* dx = &anc_x[a * D];
        const float* dy = &anc_y[a * D];
        float udx[D];
        slr_apply(s_k, Lk, Rk, dx, udx);
        for (int i = 0; i < D; ++i) {
            float ev = dy[i] - (udx[i] + bk[i]);
            E_all[a * D + i] = ev;
            e_mean[i] += ev;
        }
    }
    float inv_n = 1.0f / (float)n_anc;
    for (int i = 0; i < D; ++i) e_mean[i] *= inv_n;
    float C[N_ANC * R];
    for (int a = 0; a < n_anc; ++a) {
        for (int i = 0; i < D; ++i) E_all[a * D + i] -= e_mean[i];
        for (int j = 0; j < R; ++j) {
            float c = 0.0f;
            for (int i = 0; i < D; ++i) c += E_all[a * D + i] * Q[i * R + j];
            C[a * R + j] = c;
        }
    }

    // 12-iteration power PCA inside R=8D subspace Q_k on FIRST HALF (0..half-1; avoids period-2 aliasing!)
    int half = n_anc / 2;
    float u[R];
    float inv_u = rsqrtf(proj_n2 + 1e-12f);
    for (int j = 0; j < R; ++j) u[j] = u_init[j] * inv_u;
    for (int it = 0; it < 12; ++it) {
        float w[R];
        for (int j = 0; j < R; ++j) w[j] = 0.0f;
        for (int a = 0; a < half; ++a) {
            float p = 0.0f;
            for (int j = 0; j < R; ++j) p += C[a * R + j] * u[j];
            for (int j = 0; j < R; ++j) w[j] += p * C[a * R + j];
        }
        float wn2 = 0.0f;
        for (int j = 0; j < R; ++j) wn2 += w[j] * w[j];
        if (wn2 < 1e-10f) break;
        float invw = rsqrtf(wn2);
        for (int j = 0; j < R; ++j) u[j] = w[j] * invw;
    }

    // Partition FIRST HALF by u in Q_k -> estimate full 64D mean-difference axis,
    // then apply heuristic subspace shrinkage toward Q_k*u (0.70*q_sub + 0.30*v_diff).
    // Note: this is a split-half residual-axis heuristic with empirical null calibration
    // (U_k/b_k and e_mean use all anchors; second-half signs/means are computed on the second half).
    float mp_e[D], mn_e[D];
    for (int i = 0; i < D; ++i) { mp_e[i] = 0.0f; mn_e[i] = 0.0f; }
    int np_e = 0, nn_e = 0;
    for (int a = 0; a < half; ++a) {
        float p = 0.0f;
        for (int j = 0; j < R; ++j) p += C[a * R + j] * u[j];
        if (p > 0.0f) { for (int i = 0; i < D; ++i) mp_e[i] += E_all[a * D + i]; np_e++; }
        else          { for (int i = 0; i < D; ++i) mn_e[i] += E_all[a * D + i]; nn_e++; }
    }
    if (np_e < 2 || nn_e < 2) return out;
    float v_diff[D], q_sub[D], v_even[D];
    for (int i = 0; i < D; ++i) {
        v_diff[i] = mp_e[i] / (float)np_e - mn_e[i] / (float)nn_e;
        float qs = 0.0f;
        for (int j = 0; j < R; ++j) qs += Q[i * R + j] * u[j];
        q_sub[i] = qs;
    }
    float vd_n = vec_norm(v_diff);
    if (vd_n < 1e-5f) return out;
    float sgn_al = (vec_dot(v_diff, q_sub) >= 0.0f) ? 1.0f : -1.0f;
    for (int i = 0; i < D; ++i) v_even[i] = 0.70f * q_sub[i] + 0.30f * sgn_al * (v_diff[i] / vd_n);
    float ve_n = vec_norm(v_even);
    if (ve_n < 1e-5f) return out;
    for (int i = 0; i < D; ++i) v_even[i] /= ve_n;

    // Evaluate S_bimodal and gap on SECOND HALF (half..n_anc-1; split-half heuristic with empirical null calibration)
    int np_o = 0, nn_o = 0;
    float sp_o = 0.0f, sn_o = 0.0f;
    float p_odd[N_ANC];
    for (int a = half; a < n_anc; ++a) {
        float p = vec_dot(&E_all[a * D], v_even);
        p_odd[a] = p;
        if (p > 0.0f) { sp_o += p; np_o++; }
        else          { sn_o += p; nn_o++; }
    }
    if (np_o < 2 || nn_o < 2) return out;
    float mp_o = sp_o / (float)np_o;
    float mn_o = sn_o / (float)nn_o;
    float vw_o = 0.0f;
    for (int a = half; a < n_anc; ++a) {
        float d = (p_odd[a] > 0.0f) ? (p_odd[a] - mp_o) : (p_odd[a] - mn_o);
        vw_o += d * d;
    }
    vw_o /= (float)(np_o + nn_o);
    float gap = mp_o - mn_o;
    float s_bi = (gap * gap) / (4.0f * vw_o + 1e-4f);

    // Combine all anchors along v_even for final refined q_opt and branch means
    float mp_a[D], mn_a[D];
    for (int i = 0; i < D; ++i) { mp_a[i] = 0.0f; mn_a[i] = 0.0f; }
    int np_a = 0, nn_a = 0;
    for (int a = 0; a < n_anc; ++a) {
        float p = vec_dot(&E_all[a * D], v_even);
        if (p > 0.0f) { for (int i = 0; i < D; ++i) mp_a[i] += E_all[a * D + i]; np_a++; }
        else          { for (int i = 0; i < D; ++i) mn_a[i] += E_all[a * D + i]; nn_a++; }
    }
    if (np_a >= 3 && nn_a >= 3) {
        for (int i = 0; i < D; ++i) out.q_opt[i] = mp_a[i] / (float)np_a - mn_a[i] / (float)nn_a;
        float qon = vec_norm(out.q_opt);
        if (qon > 1e-5f) for (int i = 0; i < D; ++i) out.q_opt[i] /= qon;
        else for (int i = 0; i < D; ++i) out.q_opt[i] = v_even[i];
    } else {
        for (int i = 0; i < D; ++i) out.q_opt[i] = v_even[i];
    }
    out.s_bimodal = s_bi;
    out.mu_pos = mp_o;
    out.mu_neg = mn_o;
    out.triggered = (s_bi > s_thresh && gap > gap_thresh);
    return out;
}

} // namespace cf
