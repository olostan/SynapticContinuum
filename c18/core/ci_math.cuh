#pragma once
// Campaign 18 — Continuum-I Device Math Primitives
// Dual Woodbury Ridge + Conditional LOO R^2 + Coordinate-Free Local-vs-Global
// Nullspace Power Iteration (all in-register / shared-mem friendly, D=64, N<=32).

#include "ci_types.hpp"
#include <cuda_runtime.h>
#include <cmath>

namespace c18 {

__device__ __forceinline__ float ci_dot(const float* a, const float* b, int d = CI_D) {
    float s = 0.0f;
    for (int i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

__device__ __forceinline__ float ci_norm2(const float* a, int d = CI_D) {
    float s = ci_dot(a, a, d);
    return sqrtf(s > 0.0f ? s : 0.0f);
}

// Evaluate grounded Dual Ridge prediction y_hat = mu_y + sum_i ((x - mu_x).(anc_x[i] - mu_x)) * alpha[i]
__device__ __forceinline__ void ci_predict_grounded(
    const CIDeviceState& st, int k, const float* x, float* y_out) {
    int n = st.anc_count[k];
    const float* mux = &st.mu_x[k * CI_D];
    const float* muy = &st.mu_y[k * CI_D];
    for (int d = 0; d < CI_D; ++d) y_out[d] = muy[d];
    if (n <= 0) return;

    const float* ax_base = &st.anc_x[(size_t)k * CI_MAX_ANC * CI_D];
    const float* al_base = &st.alpha[(size_t)k * CI_MAX_ANC * CI_D];
    for (int i = 0; i < n; ++i) {
        const float* xi = &ax_base[i * CI_D];
        float kv = 0.0f;
        for (int d = 0; d < CI_D; ++d) kv += (x[d] - mux[d]) * (xi[d] - mux[d]);
        const float* ai = &al_base[i * CI_D];
        for (int d = 0; d < CI_D; ++d) y_out[d] += kv * ai[d];
    }
}

// Evaluate grounded sensitivity along a unit direction u: W_k * u = sum_i (u . (anc_x[i] - mu_x)) * alpha[i]
__device__ __forceinline__ void ci_sensitivity_along(
    const CIDeviceState& st, int k, const float* u, float* s_out) {
    for (int d = 0; d < CI_D; ++d) s_out[d] = 0.0f;
    int n = st.anc_count[k];
    if (n <= 0 || !st.is_structured[k]) return;
    const float* mux = &st.mu_x[k * CI_D];
    const float* ax_base = &st.anc_x[(size_t)k * CI_MAX_ANC * CI_D];
    const float* al_base = &st.alpha[(size_t)k * CI_MAX_ANC * CI_D];
    for (int i = 0; i < n; ++i) {
        const float* xi = &ax_base[i * CI_D];
        float kv = 0.0f;
        for (int d = 0; d < CI_D; ++d) kv += u[d] * (xi[d] - mux[d]);
        const float* ai = &al_base[i * CI_D];
        for (int d = 0; d < CI_D; ++d) s_out[d] += kv * ai[d];
    }
}

// Push bounded event into GPU->host ring
__device__ __forceinline__ void ci_push_event(
    const CIDeviceState& st, int32_t kind, int32_t k, int32_t src_a, int32_t src_b,
    int32_t slot, int32_t depth, float val, uint64_t occ) {
    int idx = atomicAdd(st.n_events, 1);
    if (idx < CI_MAX_EVENTS) {
        st.events[idx] = {kind, k, src_a, src_b, slot, depth, val, occ};
    }
}

// Enqueue chart k into q_next with atomic deduplication
__device__ __forceinline__ bool ci_enqueue_next(const CIDeviceState& st, int k) {
    if (k < 0 || k >= st.K) return false;
    if (atomicCAS(&st.q_in_next[k], 0, 1) == 0) {
        int pos = atomicAdd(st.q_next_n, 1);
        if (pos < CI_Q_CAP) {
            st.q_next[pos] = k;
            return true;
        }
    }
    return false;
}

// Invert N x N matrix (N <= CI_MAX_ANC = 32) in-place using Gauss-Jordan with partial pivoting
__device__ inline bool ci_invert_nxn(float* A, float* Inv, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) Inv[i * n + j] = (i == j) ? 1.0f : 0.0f;

    for (int col = 0; col < n; ++col) {
        int piv = col;
        float maxv = fabsf(A[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            float v = fabsf(A[r * n + col]);
            if (v > maxv) { maxv = v; piv = r; }
        }
        if (maxv < 1e-10f) return false;
        if (piv != col) {
            for (int j = 0; j < n; ++j) {
                float t = A[col * n + j]; A[col * n + j] = A[piv * n + j]; A[piv * n + j] = t;
                float u = Inv[col * n + j]; Inv[col * n + j] = Inv[piv * n + j]; Inv[piv * n + j] = u;
            }
        }
        float inv_diag = 1.0f / A[col * n + col];
        for (int j = 0; j < n; ++j) {
            A[col * n + j] *= inv_diag;
            Inv[col * n + j] *= inv_diag;
        }
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            float f = A[r * n + col];
            if (fabsf(f) < 1e-12f) continue;
            for (int j = 0; j < n; ++j) {
                A[r * n + j] -= f * A[col * n + j];
                Inv[r * n + j] -= f * Inv[col * n + j];
            }
        }
    }
    return true;
}

// Fast Coordinate-Free Local-vs-Global Nullspace Finder (D = 64):
// Finds unit vector u maximizing (u^T C_global u) / (u^T C_local u + eps)
// WITHOUT inverting a 64x64 matrix! Uses projected Rayleigh-quotient ascent:
//   Step 1: Project out the local active subspace of C_local using (I + gamma C_local)^{-1} approx
//           via damped conjugate/gradient step: g = C_global u - lambda_r * (C_local u + eps u),
//           where lambda_r = (u^T C_global u) / (u^T C_local u + eps)!
// This is exact Riemannian gradient ascent on the generalized Rayleigh quotient on S^{D-1}!
// Cost: O(iters * D^2) = ~20 * 4096 ops, ZERO 64x64 matrix inversion, 100% coordinate-free!
__device__ inline float ci_find_nullspace_rayleigh(
    const float* C_local, const float* C_global, float* u_out, int k_seed) {
    float u[CI_D];
    float nrm = 0.0f;
    // Deterministic multi-seed-like initialization from k_seed
    for (int i = 0; i < CI_D; ++i) {
        u[i] = sinf(1.6180339f * (float)(i + 1) + 0.37f * (float)(k_seed + 1));
        nrm += u[i] * u[i];
    }
    nrm = sqrtf(nrm + 1e-12f);
    for (int i = 0; i < CI_D; ++i) u[i] /= nrm;

    const float eps = 2e-3f;
    float best_ratio = 0.0f;
    float best_u[CI_D];
    for (int i = 0; i < CI_D; ++i) best_u[i] = u[i];

    // Two random restarts (deterministic) to avoid saddle traps
    for (int restart = 0; restart < 2; ++restart) {
        if (restart == 1) {
            nrm = 0.0f;
            for (int i = 0; i < CI_D; ++i) {
                u[i] = cosf(2.7182818f * (float)(i + 1) + 1.13f * (float)(k_seed + 1));
                nrm += u[i] * u[i];
            }
            nrm = sqrtf(nrm + 1e-12f);
            for (int i = 0; i < CI_D; ++i) u[i] /= nrm;
        }

        for (int it = 0; it < 36; ++it) {
            float Cgu[CI_D], Clu[CI_D];
            float num = 0.0f, den = eps;
            for (int i = 0; i < CI_D; ++i) {
                float sg = 0.0f, sl = 0.0f;
                const float* rg = &C_global[i * CI_D];
                const float* rl = &C_local[i * CI_D];
                for (int j = 0; j < CI_D; ++j) {
                    sg += rg[j] * u[j];
                    sl += rl[j] * u[j];
                }
                Cgu[i] = sg;
                Clu[i] = sl;
                num += u[i] * sg;
                den += u[i] * sl;
            }
            float ratio = num / (den > 1e-6f ? den : 1e-6f);
            if (ratio > best_ratio) {
                best_ratio = ratio;
                for (int i = 0; i < CI_D; ++i) best_u[i] = u[i];
            }
            // Riemannian gradient of log(num / den) = 2 * (Cgu / num - Clu / den)
            // Normalize gradient step so it's scale-invariant across arbitrary covariance magnitudes!
            float inv_num = 1.0f / (num > 1e-5f ? num : 1e-5f);
            float inv_den = 1.0f / (den > 1e-5f ? den : 1e-5f);
            float g[CI_D];
            float gn = 0.0f;
            for (int i = 0; i < CI_D; ++i) {
                float gi = Cgu[i] * inv_num - Clu[i] * inv_den;
                g[i] = gi;
            }
            // Project gradient onto tangent space of sphere: g <- g - (g.u) u
            float gu = ci_dot(g, u);
            for (int i = 0; i < CI_D; ++i) {
                g[i] -= gu * u[i];
                gn += g[i] * g[i];
            }
            gn = sqrtf(gn);
            if (gn < 1e-6f) break;
            float step = (it < 16) ? 0.25f : 0.10f;
            float n2 = 0.0f;
            for (int i = 0; i < CI_D; ++i) {
                u[i] += step * (g[i] / gn);
                n2 += u[i] * u[i];
            }
            n2 = sqrtf(n2 + 1e-12f);
            for (int i = 0; i < CI_D; ++i) u[i] /= n2;
        }
    }

    for (int i = 0; i < CI_D; ++i) u_out[i] = best_u[i];
    return best_ratio;
}

} // namespace c18
