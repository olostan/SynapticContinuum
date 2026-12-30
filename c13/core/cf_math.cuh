#pragma once
// Campaign 13 — Continuum-F shared __host__ __device__ mathematical primitives
// Matrix-free Scalar-plus-Low-Rank (SLR) algebra, acquired-lens metric,
// spectral-dynamical signature, and ISS dissipative state map.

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
// Amplifies discrepancy along acquired structural axis q, damps orthogonal nuisance noise!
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
// Bounds ||z|| < R_max unconditionally under finite arithmetic (norm bound, not a full ISS stability proof).
CF_HD inline void phi_dissipative(float* z, float rmax) {
    float n2 = vec_norm2(z);
    float inv = rsqrtf(1.0f + n2 / (rmax * rmax));
    for (int i = 0; i < D; ++i) z[i] *= inv;
}

// Approximate 4-iteration power-method spectral norm heuristic in O(D*R)
// (empirical heuristic cap from fixed start vector, not a certified exact SVD upper bound).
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

// Compute basis-invariant spectral-dynamical signature sig[8] in O(D*R^2)
// Uses low-rank overlap moments tr(U), tr(U^2), ||U||_F, ||U - U^T||_F (rotational skew!),
// so two conjugated operators A2 = C A1 C^T have IDENTICAL signatures!
CF_HD inline void slr_spectral_signature(float s, const float* L, const float* Rm, float* sig) {
    // M = R^T L (R x R), GL = L^T L (R x R), GR = R^T R (R x R)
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
            sym_dot += M[a * R + b] * M[b * R + a]; // tr((LR^T)^2)
            for (int c = 0; c < R; ++c) {
                tr3 += M[a * R + b] * M[b * R + c] * M[c * R + a];
            }
        }
    }
    // Full-operator invariants normalized by D so magnitudes are O(1)
    float trU = (s * (float)D + tr1) / (float)D;
    float trU2 = (s * s * (float)D + 2.0f * s * tr1 + tr2) / (float)D;
    float frobU2 = (s * s * (float)D + 2.0f * s * tr1 + frob_lr) / (float)D;
    float skew2 = fmaxf(0.0f, frob_lr - sym_dot) / (float)D; // rotational energy!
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

} // namespace cf
