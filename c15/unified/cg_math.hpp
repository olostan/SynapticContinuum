#pragma once
// Campaign 15 Phase II — Continuum-G Mathematical Primitives
// Exact local ridge solver (for SO(D) non-commutative rotations), orthonormal Gram-Schmidt
// projection modulo G (residual-modulo-understanding), split-half bimodality S_bi,
// and GPU-accelerated batch evaluation hooks.

#include "cg_types.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace cg {

inline float vdot(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

inline float vnorm2(const float* a) { return vdot(a, a); }

inline float vdist2(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) { float d = a[i] - b[i]; s += d * d; }
    return s;
}

inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// Apply affine operator y = c + b + U * (x - c)
inline void apply_affine(const float* U, const float* b, const float* c,
                         const float* x, float* y) {
    float dx[D];
    for (int i = 0; i < D; ++i) dx[i] = x[i] - c[i];
    for (int i = 0; i < D; ++i) {
        float s = c[i] + b[i];
        const float* Ui = U + i * D;
        for (int j = 0; j < D; ++j) s += Ui[j] * dx[j];
        y[i] = s;
    }
}

// Exact matrix product C = B * A (non-commutative operator composition!)
inline void matmul_dd(const float* B, const float* A, float* C) {
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            float s = 0.0f;
            for (int k = 0; k < D; ++k) s += B[i * D + k] * A[k * D + j];
            C[i * D + j] = s;
        }
    }
}

// Exact local ridge regression over a chart's preserved raw anchors:
//   min_{U, b} sum_t || (y_t - c) - U (x_t - c) - b ||^2 + lam (||U - I||_F^2 + ||b||^2)
// Shrinks U toward Identity I (persistence prior!) so underdetermined charts remain well-conditioned
// while well-sampled charts converge exact non-commutative SO(D) rotations!
inline void fit_chart_ridge(Chart& ch, float lam, int max_n = -1) {
    int n = std::min(ch.anc_count, N_ANC);
    if (max_n > 0 && max_n < n) n = max_n;
    if (n <= 0) return;
    const int P = D + 1;
    std::vector<double> A((size_t)P * P, 0.0);
    std::vector<double> B((size_t)P * D, 0.0);

    for (int i = 0; i < P; ++i) A[(size_t)i * P + i] = (double)lam;
    // Prior toward Identity I on U (zero prior on b)
    for (int i = 0; i < D; ++i) B[(size_t)i * D + i] = (double)lam;

    for (int t = 0; t < n; ++t) {
        const float* ax = ch.anc_x + (size_t)t * D;
        const float* ay = ch.anc_y + (size_t)t * D;
        double xp[P];
        for (int i = 0; i < D; ++i) xp[i] = (double)(ax[i] - ch.center[i]);
        xp[D] = 1.0;
        for (int i = 0; i < P; ++i) {
            for (int j = 0; j < P; ++j) A[(size_t)i * P + j] += xp[i] * xp[j];
            for (int k = 0; k < D; ++k) B[(size_t)i * D + k] += xp[i] * (double)(ay[k] - ch.center[k]);
        }
    }
    // Partial-pivoting Gauss-Jordan
    for (int i = 0; i < P; ++i) {
        int piv = i;
        for (int r = i + 1; r < P; ++r)
            if (std::fabs(A[(size_t)r * P + i]) > std::fabs(A[(size_t)piv * P + i])) piv = r;
        if (piv != i) {
            for (int j = i; j < P; ++j) std::swap(A[(size_t)i * P + j], A[(size_t)piv * P + j]);
            for (int k = 0; k < D; ++k) std::swap(B[(size_t)i * D + k], B[(size_t)piv * D + k]);
        }
        double pv = A[(size_t)i * P + i];
        if (std::fabs(pv) < 1e-12) continue;
        for (int j = i; j < P; ++j) A[(size_t)i * P + j] /= pv;
        for (int k = 0; k < D; ++k) B[(size_t)i * D + k] /= pv;
        for (int r = 0; r < P; ++r) {
            if (r == i) continue;
            double f = A[(size_t)r * P + i];
            for (int j = i; j < P; ++j) A[(size_t)r * P + j] -= f * A[(size_t)i * P + j];
            for (int k = 0; k < D; ++k) B[(size_t)r * D + k] -= f * B[(size_t)i * D + k];
        }
    }
    for (int k = 0; k < D; ++k) {
        for (int j = 0; j < D; ++j) ch.U[k * D + j] = (float)B[(size_t)j * D + k];
        ch.b[k] = (float)B[(size_t)D * D + k];
    }
    ch.ridge_dirty = false;
}

// Build orthonormal basis Q for span of acquired displacement generators in G (Gram-Schmidt)
inline std::vector<std::vector<float>> build_gen_subspace(const Generator* gens, int n_gens) {
    std::vector<std::vector<float>> Q;
    for (int g = 0; g < n_gens; ++g) {
        if (gens[g].kind != GEN_DIFF) continue;
        std::vector<float> v(D);
        for (int i = 0; i < D; ++i) v[i] = gens[g].db[i];
        for (const auto& q : Q) {
            float pr = vdot(v.data(), q.data());
            for (int i = 0; i < D; ++i) v[i] -= pr * q[i];
        }
        float n2 = vnorm2(v.data());
        if (n2 > 1e-4f) {
            float inv = 1.0f / std::sqrt(n2);
            for (int i = 0; i < D; ++i) v[i] *= inv;
            Q.push_back(std::move(v));
        }
    }
    return Q;
}

// Split-half bimodal Fisher discriminant S_bi on residuals E[0..N-1] (top PC fit on 0..half-1, scored on half..N-1)
inline double split_half_bimodal(const std::vector<std::vector<float>>& E,
                                 float* out_axis, float& out_shift, double& out_var) {
    int N = (int)E.size();
    int half = N / 2;
    out_shift = 0.0f;
    out_var = 0.0;
    if (half < 6) return 0.0;

    float mu[D] = {0};
    for (int t = 0; t < half; ++t)
        for (int i = 0; i < D; ++i) mu[i] += E[t][i] / (float)half;
    for (int t = half; t < N; ++t) {
        float d[D];
        for (int i = 0; i < D; ++i) d[i] = E[t][i] - mu[i];
        out_var += (double)vnorm2(d) / (double)(N - half);
    }

    float u[D];
    for (int i = 0; i < D; ++i) u[i] = (i == 0) ? 1.0f : 0.07f * ((i & 1) ? 1.0f : -1.0f);
    for (int it = 0; it < 20; ++it) {
        float w[D] = {0};
        for (int t = 0; t < half; ++t) {
            float d[D]; for (int i = 0; i < D; ++i) d[i] = E[t][i] - mu[i];
            float p = vdot(d, u);
            for (int i = 0; i < D; ++i) w[i] += p * d[i];
        }
        float nrm = std::sqrt(vnorm2(w) + 1e-12f);
        for (int i = 0; i < D; ++i) u[i] = w[i] / nrm;
    }
    if (out_axis) for (int i = 0; i < D; ++i) out_axis[i] = u[i];

    std::vector<double> proj(N - half);
    double pmean = 0.0;
    for (int t = half; t < N; ++t) {
        float d[D]; for (int i = 0; i < D; ++i) d[i] = E[t][i] - mu[i];
        proj[t - half] = (double)vdot(d, u);
        pmean += proj[t - half];
    }
    pmean /= (double)(N - half);
    std::vector<double> po, ne;
    for (double v : proj) {
        if (v - pmean >= 0.0) po.push_back(v - pmean); else ne.push_back(v - pmean);
    }
    if (po.size() < 3 || ne.size() < 3) return 0.0;
    double m1 = 0, m2 = 0;
    for (double v : po) m1 += v; m1 /= (double)po.size();
    for (double v : ne) m2 += v; m2 /= (double)ne.size();
    double vw = 0.0;
    for (double v : po) vw += (v - m1) * (v - m1);
    for (double v : ne) vw += (v - m2) * (v - m2);
    vw /= (double)(po.size() + ne.size());
    double gap = m1 - m2;
    out_shift = (float)(0.5 * gap);
    return (gap * gap) / (4.0 * vw + 1e-4);
}

// GPU-accelerated batch candidate matrix evaluation (implemented in cg_gpu_ops.cu)
void gpu_score_seq_candidates(int gpu_id, const float* h_anc_x, const float* h_anc_y, int n_anc,
                              const float* h_center, const float* h_cand_U, const float* h_cand_b,
                              int n_cands, float* h_out_err);

} // namespace cg
