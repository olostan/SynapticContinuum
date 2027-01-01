#pragma once
// Campaign 17 — Continuum-Q (DETF)
// Module 2: Shared __host__ __device__ mathematical primitives (<270 lines).
//   - Adaptive Linear / Hybrid-RBF Dual Woodbury Ridge + exact O(n) Dual LOO R^2
//   - Exact Dual Posterior Predictive Variance v_k(x)
//   - Debiased Coefficient-Regressed Sparse-OMP (cures Organic Estimation Leakage)

#include "cq_types.hpp"
#include <cmath>

#ifndef __CUDACC__
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __noinline__
#define __noinline__
#endif
#endif

namespace cq {

__host__ __device__ inline float vdot(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) s += a[d] * b[d];
    return s;
}

__host__ __device__ inline float vnorm2(const float* a) {
    return vdot(a, a);
}

__host__ __device__ inline float vdist2(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) {
        float df = a[d] - b[d];
        s += df * df;
    }
    return s;
}

__host__ __device__ inline float dual_kernel(const float* x1, const float* x2, const float* center,
                                             uint8_t kmode, float rbf_beta, float inv_2s2) {
    float dot = 0.0f;
    float d2 = 0.0f;
    for (int d = 0; d < D; ++d) {
        float u = x1[d] - center[d];
        float v = x2[d] - center[d];
        dot += u * v;
        float df = u - v;
        d2 += df * df;
    }
    float k = dot + 0.25f; // Affine intercept term so linear dual fibers are exact affine!
    if (kmode == KERN_HYBRID_RBF && rbf_beta > 0.0f) {
        k += rbf_beta * expf(-d2 * inv_2s2);
    }
    return k;
}

// Low-stack Cholesky inversion of SPD n x n matrix A -> Ainv (n <= N_ANC = 48).
// Uses O(n) stack instead of O(n^2) stack so CUDA kernels stay L1-resident with zero stack overflow!
__host__ __device__ __noinline__ inline bool cholesky_invert_n(const float* A, float* Ainv, int n, int out_stride) {
    // Factor A = L L^T in-place inside Ainv's lower triangle
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= Ainv[i * out_stride + k] * Ainv[j * out_stride + k];
            if (i == j) {
                if (!(s > 1e-9f) || !(s < 1e30f)) return false;
                Ainv[i * out_stride + j] = sqrtf(s);
            } else {
                Ainv[i * out_stride + j] = s / Ainv[j * out_stride + j];
            }
        }
    }
    // Invert L in-place into lower triangle of Ainv
    for (int i = 0; i < n; ++i) {
        Ainv[i * out_stride + i] = 1.0f / Ainv[i * out_stride + i];
        for (int j = i + 1; j < n; ++j) {
            float s = 0.0f;
            for (int k = i; k < j; ++k) s -= Ainv[j * out_stride + k] * Ainv[k * out_stride + i];
            Ainv[j * out_stride + i] = s / Ainv[j * out_stride + j];
        }
    }
    // Compute Ainv = Linv^T * Linv into upper triangle, then mirror to lower triangle!
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            float s = 0.0f;
            for (int k = j; k < n; ++k) s += Ainv[k * out_stride + i] * Ainv[k * out_stride + j];
            Ainv[i * out_stride + j] = s;
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j)
            Ainv[i * out_stride + j] = Ainv[j * out_stride + i];
    return true;
}

// Fit Dual Woodbury Fiber for chart k on its n raw anchors, shrinking toward mean b_mean.
// Writes Kinv [N_ANC * N_ANC], alpha [N_ANC * D], returns exact Dual LOO R^2 and train MSE!
__host__ __device__ __noinline__ inline void fit_dual_woodbury(
    const float* anc_x, const float* anc_y, int n, const float* center, const float* b_mean,
    uint8_t kmode, float lam, float rbf_beta, float rbf_sigma,
    float* Kinv_out, float* alpha_out, float& out_train_mse, float& out_loo_r2)
{
    out_train_mse = 0.0f;
    out_loo_r2 = 0.0f;
    if (n <= 0) return;
    float inv_2s2 = 0.5f / (rbf_sigma * rbf_sigma + 1e-6f);
    float K[N_ANC * N_ANC];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            float kv = dual_kernel(&anc_x[i * D], &anc_x[j * D], center, kmode, rbf_beta, inv_2s2);
            K[i * n + j] = kv;
            K[j * n + i] = kv;
        }
        K[i * n + i] += lam;
    }
    if (!cholesky_invert_n(K, Kinv_out, n, N_ANC)) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                Kinv_out[i * N_ANC + j] = (i == j) ? (1.0f / (lam + 1.0f)) : 0.0f;
    }

    // Residual targets Y_res = anc_y - b_mean
    float ss_tot = 0.0f, ss_loo = 0.0f, ss_tr = 0.0f;
    for (int d = 0; d < D; ++d) {
        float yres[N_ANC];
        for (int i = 0; i < n; ++i) {
            yres[i] = anc_y[i * D + d] - b_mean[d];
            ss_tot += yres[i] * yres[i];
        }
        for (int i = 0; i < n; ++i) {
            float a = 0.0f;
            for (int j = 0; j < n; ++j) a += Kinv_out[i * N_ANC + j] * yres[j];
            alpha_out[i * D + d] = a;
            float diag = Kinv_out[i * N_ANC + i];
            float r_loo = (diag > 1e-6f) ? (a / diag) : yres[i];
            ss_loo += r_loo * r_loo;
            float r_tr = lam * a;
            ss_tr += r_tr * r_tr;
        }
    }
    out_train_mse = ss_tr / (float)(n * D);
    out_loo_r2 = (ss_tot > 1e-8f) ? (1.0f - ss_loo / ss_tot) : 0.0f;
}

// Predict y = b_mean + sum_i k(x_i, x) * alpha_i
__host__ __device__ __noinline__ inline void predict_dual_fiber(
    const float* anc_x, const float* alpha, int n, const float* center, const float* b_mean,
    uint8_t kmode, float rbf_beta, float rbf_sigma, const float* x, float* y_out)
{
    float inv_2s2 = 0.5f / (rbf_sigma * rbf_sigma + 1e-6f);
    float kv[N_ANC];
    for (int i = 0; i < n; ++i) {
        kv[i] = dual_kernel(&anc_x[i * D], x, center, kmode, rbf_beta, inv_2s2);
    }
    for (int d = 0; d < D; ++d) {
        float s = b_mean[d];
        for (int i = 0; i < n; ++i) s += kv[i] * alpha[i * D + d];
        y_out[d] = s;
    }
}

// Exact Dual Posterior Predictive Variance: v(x) = (k(x,x) - k^T Kinv k) / lam
__host__ __device__ __noinline__ inline float dual_post_var(
    const float* anc_x, const float* Kinv, int n, const float* center,
    uint8_t kmode, float lam, float rbf_beta, float rbf_sigma, const float* x)
{
    if (n <= 0) return 1.0f;
    float inv_2s2 = 0.5f / (rbf_sigma * rbf_sigma + 1e-6f);
    float kxx = dual_kernel(x, x, center, kmode, rbf_beta, inv_2s2);
    float kv[N_ANC];
    for (int i = 0; i < n; ++i) kv[i] = dual_kernel(&anc_x[i * D], x, center, kmode, rbf_beta, inv_2s2);
    float quad = 0.0f;
    for (int i = 0; i < n; ++i) {
        float s = 0.0f;
        for (int j = 0; j < n; ++j) s += Kinv[i * N_ANC + j] * kv[j];
        quad += kv[i] * s;
    }
    float v = (kxx - quad) / (lam + 1e-6f);
    return (v > 0.0f) ? v : 0.0f;
}

// Debiased Coefficient-Regressed Sparse-OMP (C16 Lab 2 cure for Organic Estimation Leakage)
// Given n residual vectors R [n * D] and generator pool G [num_g], finds top residual PC after
// regressing out up to MAX_OMP_S active generator coefficients.
__host__ __device__ __noinline__ inline float debiased_omp_residual_pc(
    const float* R_in, int n, const Generator* gens, int num_g, float* pc_out, float& sbi_out)
{
    for (int d = 0; d < D; ++d) pc_out[d] = 0.0f;
    sbi_out = 0.0f;
    if (n < 10) return 0.0f;

    // Copy & center residuals
    float R[N_ANC * D];
    float mean_r[D];
    for (int d = 0; d < D; ++d) mean_r[d] = 0.0f;
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < D; ++d) mean_r[d] += R_in[i * D + d] / (float)n;
    float tot_e = 0.0f;
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < D; ++d) {
            float v = R_in[i * D + d] - mean_r[d];
            R[i * D + d] = v;
            tot_e += v * v;
        }
    if (tot_e < 1e-6f) return 0.0f;

    // Select up to MAX_OMP_S active grounded generators explaining residual variance
    int sel[MAX_OMP_S];
    int n_sel = 0;
    for (int s = 0; s < MAX_OMP_S; ++s) {
        int best_g = -1;
        float best_e = 0.04f * tot_e; // 4% init_e guard from C16 Lab 2
        for (int g = 0; g < num_g; ++g) {
            if (gens[g].kind == GEN_FREE || !gens[g].grounded) continue;
            bool used = false;
            for (int u = 0; u < n_sel; ++u) if (sel[u] == g) used = true;
            if (used) continue;
            float ge = 0.0f;
            for (int i = 0; i < n; ++i) {
                float c = vdot(&R[i * D], gens[g].db);
                ge += c * c;
            }
            if (ge > best_e) { best_e = ge; best_g = g; }
        }
        if (best_g < 0) break;
        sel[n_sel++] = best_g;
        // Coefficient-regressed debiasing: regress R on scalar projection c_i = <R_i, g>
        float cc = 1e-6f;
        float coeff[N_ANC];
        for (int i = 0; i < n; ++i) {
            coeff[i] = vdot(&R[i * D], gens[best_g].db);
            cc += coeff[i] * coeff[i];
        }
        for (int d = 0; d < D; ++d) {
            float beta = 0.0f;
            for (int i = 0; i < n; ++i) beta += coeff[i] * R[i * D + d];
            beta /= cc;
            for (int i = 0; i < n; ++i) R[i * D + d] -= beta * coeff[i];
        }
    }

    // Power iteration for top principal component of remaining residual R
    float u[D];
    for (int d = 0; d < D; ++d) u[d] = R[d];
    float n2 = vnorm2(u);
    if (n2 < 1e-9f) {
        for (int d = 0; d < D; ++d) u[d] = (d == 0) ? 1.0f : 0.0f;
    } else {
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < D; ++d) u[d] *= inv;
    }
    for (int it = 0; it < 10; ++it) {
        float nxt[D];
        for (int d = 0; d < D; ++d) nxt[d] = 0.0f;
        for (int i = 0; i < n; ++i) {
            float c = vdot(&R[i * D], u);
            for (int d = 0; d < D; ++d) nxt[d] += c * R[i * D + d];
        }
        float nn = sqrtf(vnorm2(nxt) + 1e-12f);
        for (int d = 0; d < D; ++d) u[d] = nxt[d] / nn;
    }

    // Compute variance fraction & Sarle-style bimodality along u
    float proj[N_ANC];
    float var_u = 0.0f, m4 = 0.0f;
    for (int i = 0; i < n; ++i) {
        proj[i] = vdot(&R[i * D], u);
        var_u += proj[i] * proj[i];
    }
    var_u /= (float)n;
    for (int i = 0; i < n; ++i) {
        float z = proj[i] / sqrtf(var_u + 1e-8f);
        m4 += z * z * z * z;
    }
    float kurt = m4 / (float)n;
    sbi_out = (kurt > 1e-4f) ? (1.0f / kurt) : 0.0f; // > 0.50 indicates bimodal split!
    for (int d = 0; d < D; ++d) pc_out[d] = u[d];
    return var_u / (tot_e / (float)n + 1e-8f);
}

} // namespace cq
