#pragma once
// Campaign 15 — Continuum-F^2 Compact Device/Host Math Primitives
// SLR operators U = s*I + L*R^T, hierarchical prediction, exact-Lagrange barycentric solver,
// and recursive compositional operator evaluation (depth <= 4, cycle-safe).

#include "cf2_types.hpp"
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define CF2_HD __host__ __device__
#else
#define CF2_HD
#endif

namespace cf2 {

CF2_HD inline float vdot(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

CF2_HD inline float vnorm2(const float* a) { return vdot(a, a); }

CF2_HD inline float vdist2(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

CF2_HD inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

CF2_HD inline uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state ? state : 2463534242u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

// Apply SLR linear operator y_out += (s * I + L * R^T) * dx
CF2_HD inline void apply_slr_add(float s, const float* L, const float* Rm,
                                 const float* dx, float* y_out) {
    float z[R];
    for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        const float* Rr = Rm + r * D;
        for (int j = 0; j < D; ++j) acc += Rr[j] * dx[j];
        z[r] = acc;
    }
    for (int i = 0; i < D; ++i) {
        float acc = s * dx[i];
        for (int r = 0; r < R; ++r) acc += L[r * D + i] * z[r];
        y_out[i] += acc;
    }
}

// Online SLR rank-R gradient step with soft spectral cap
CF2_HD inline void update_slr(float& s, float* L, float* Rm,
                              const float* dx, const float* err,
                              float lr, float max_sigma) {
    float dn = vnorm2(dx) + 0.5f;
    float step = lr / dn;

    // Scalar diagonal update
    float de = vdot(err, dx);
    s = clampf(s + 0.35f * step * de, -max_sigma, max_sigma);

    // Precompute projections onto L and R
    float zR[R], zL[R];
    for (int r = 0; r < R; ++r) {
        float aR = 0.0f, aL = 0.0f;
        const float* Lr = L + r * D;
        const float* Rr = Rm + r * D;
        for (int i = 0; i < D; ++i) {
            aR += Rr[i] * dx[i];
            aL += Lr[i] * err[i];
        }
        zR[r] = aR;
        zL[r] = aL;
    }
    float reg = 1.0f - 0.002f * lr;
    for (int r = 0; r < R; ++r) {
        float* Lr = L + r * D;
        float* Rr = Rm + r * D;
        float nL2 = 0.0f, nR2 = 0.0f;
        for (int i = 0; i < D; ++i) {
            Lr[i] = reg * Lr[i] + step * err[i] * zR[r];
            Rr[i] = reg * Rr[i] + step * dx[i] * zL[r];
            nL2 += Lr[i] * Lr[i];
            nR2 += Rr[i] * Rr[i];
        }
        float cap = max_sigma / (float)R;
        if (nL2 > cap * cap) {
            float sc = cap / sqrtf(nL2 + 1e-12f);
            for (int i = 0; i < D; ++i) Lr[i] *= sc;
        }
        if (nR2 > cap * cap) {
            float sc = cap / sqrtf(nR2 + 1e-12f);
            for (int i = 0; i < D; ++i) Rr[i] *= sc;
        }
    }
}

// Predict using a single Regional Trunk p: y = c_p + b_p + U_p (x - c_p)
CF2_HD inline void eval_trunk_raw(int p, const float* tr_s, const float* tr_L,
                                  const float* tr_R, const float* tr_b,
                                  const float* tr_center, const float* x, float* y) {
    const float* cp = tr_center + (size_t)p * D;
    const float* bp = tr_b + (size_t)p * D;
    float dx[D];
    for (int i = 0; i < D; ++i) {
        dx[i] = x[i] - cp[i];
        y[i] = cp[i] + bp[i];
    }
    apply_slr_add(tr_s[p], tr_L + (size_t)p * D * R, tr_R + (size_t)p * D * R, dx, y);
}

// Predict using an empirical/twin chart k in a target frame center c_frame (parallel-transported fiber action!):
//   T_{k -> frame}(x) = c_frame + b_k + (U_parent(k) + dU_k) * (x - c_frame)
// When c_frame == center[k], this is the exact local chart T_k(x).
// When c_frame == center[target], it parallel-transports operator (U_k, b_k) to target's frame with ZERO pull toward c_k!
#ifdef __CUDACC__
__noinline__
#endif
CF2_HD inline void eval_chart_leaf_frame(int k, bool use_trunks,
                                         const int* parent_trunk,
                                         const float* tr_s, const float* tr_L, const float* tr_R,
                                         const float* s, const float* L, const float* R_mat,
                                         const float* b, const float* c_frame,
                                         const float* x, float* y) {
    const float* bk = b + (size_t)k * D;
    float dx[D];
    for (int i = 0; i < D; ++i) {
        dx[i] = x[i] - c_frame[i];
        y[i] = c_frame[i] + bk[i];
    }
    if (use_trunks) {
        int p = parent_trunk[k];
        if (p >= 0 && p < P_MAX) {
            apply_slr_add(tr_s[p], tr_L + (size_t)p * D * R, tr_R + (size_t)p * D * R, dx, y);
        }
    }
    apply_slr_add(s[k], L + (size_t)k * D * R, R_mat + (size_t)k * D * R, dx, y);
}

CF2_HD inline void eval_chart_leaf(int k, bool use_trunks,
                                   const int* parent_trunk,
                                   const float* tr_s, const float* tr_L, const float* tr_R,
                                   const float* s, const float* L, const float* R_mat,
                                   const float* b, const float* center,
                                   const float* x, float* y) {
    eval_chart_leaf_frame(k, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                          s, L, R_mat, b, center + (size_t)k * D, x, y);
}

// Evaluate ANY unit k (empirical chart, twin, OR recursive ROLE_COMP_OP up to depth 3!)
// in the target frame c_frame (if c_frame == nullptr, uses center[k]).
#ifdef __CUDACC__
__noinline__
#endif
CF2_HD inline void eval_unit_op_frame(int k, bool use_trunks,
                                      const uint8_t* role, const uint8_t* comp_mode,
                                      const int* comp_a, const int* comp_b,
                                      const int* parent_trunk,
                                      const float* tr_s, const float* tr_L, const float* tr_R,
                                      const float* s, const float* L, const float* R_mat,
                                      const float* b, const float* center,
                                      const float* c_frame, const float* x, float* y, int max_depth = 3) {
    const float* cf = c_frame ? c_frame : (center + (size_t)k * D);
    if (role[k] != ROLE_COMP_OP || max_depth <= 0) {
        eval_chart_leaf_frame(k, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                              s, L, R_mat, b, cf, x, y);
        return;
    }
    int a = comp_a[k];
    int bb = comp_b[k];
    uint8_t m = comp_mode[k];
    if (a < 0 || bb < 0) {
        for (int i = 0; i < D; ++i) y[i] = x[i];
        return;
    }
    float ya[D], yb[D];
    if (role[a] != ROLE_COMP_OP || max_depth == 1) {
        eval_chart_leaf_frame(a, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                              s, L, R_mat, b, cf, x, ya);
    } else {
        int a1 = comp_a[a], a2 = comp_b[a];
        float t1[D], t2[D];
        eval_chart_leaf_frame(a1, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                              s, L, R_mat, b, cf, x, t1);
        if (comp_mode[a] == COMP_SEQUENTIAL) {
            eval_chart_leaf_frame(a2, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                  s, L, R_mat, b, cf, t1, ya);
        } else {
            eval_chart_leaf_frame(a2, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                  s, L, R_mat, b, cf, x, t2);
            for (int i = 0; i < D; ++i) ya[i] = x[i] + (t1[i] - x[i]) + (t2[i] - x[i]);
        }
    }

    if (m == COMP_SEQUENTIAL) {
        if (role[bb] != ROLE_COMP_OP || max_depth == 1) {
            eval_chart_leaf_frame(bb, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                  s, L, R_mat, b, cf, ya, y);
        } else {
            int b1 = comp_a[bb], b2 = comp_b[bb];
            float t1[D], t2[D];
            eval_chart_leaf_frame(b1, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                  s, L, R_mat, b, cf, ya, t1);
            if (comp_mode[bb] == COMP_SEQUENTIAL) {
                eval_chart_leaf_frame(b2, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                      s, L, R_mat, b, cf, t1, y);
            } else {
                eval_chart_leaf_frame(b2, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                      s, L, R_mat, b, cf, ya, t2);
                for (int i = 0; i < D; ++i) y[i] = ya[i] + (t1[i] - ya[i]) + (t2[i] - ya[i]);
            }
        }
    } else {
        if (role[bb] != ROLE_COMP_OP || max_depth == 1) {
            eval_chart_leaf_frame(bb, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                  s, L, R_mat, b, cf, x, yb);
        } else {
            int b1 = comp_a[bb], b2 = comp_b[bb];
            float t1[D], t2[D];
            eval_chart_leaf_frame(b1, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                  s, L, R_mat, b, cf, x, t1);
            if (comp_mode[bb] == COMP_SEQUENTIAL) {
                eval_chart_leaf_frame(b2, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                      s, L, R_mat, b, cf, t1, yb);
            } else {
                eval_chart_leaf_frame(b2, use_trunks, parent_trunk, tr_s, tr_L, tr_R,
                                      s, L, R_mat, b, cf, x, t2);
                for (int i = 0; i < D; ++i) yb[i] = x[i] + (t1[i] - x[i]) + (t2[i] - x[i]);
            }
        }
        for (int i = 0; i < D; ++i) y[i] = x[i] + (ya[i] - x[i]) + (yb[i] - x[i]);
    }
}

CF2_HD inline void eval_unit_op(int k, bool use_trunks,
                                const uint8_t* role, const uint8_t* comp_mode,
                                const int* comp_a, const int* comp_b,
                                const int* parent_trunk,
                                const float* tr_s, const float* tr_L, const float* tr_R,
                                const float* s, const float* L, const float* R_mat,
                                const float* b, const float* center,
                                const float* x, float* y, int max_depth = 3) {
    eval_unit_op_frame(k, use_trunks, role, comp_mode, comp_a, comp_b,
                       parent_trunk, tr_s, tr_L, tr_R, s, L, R_mat, b, center,
                       center + (size_t)k * D, x, y, max_depth);
}

// Host-side exact-Lagrange constrained ridge solver for support-gated affine barycentric synthesis
// min ||C w - x||^2 + lam ||w||^2   s.t.   sum(w) = 1 (exact zero reg on Lagrange multiplier!)
inline void solve_exact_affine_host(const float* centers_flat, int M, const float* x,
                                    float lam, float* w_out) {
    if (M <= 0) return;
    if (M == 1) { w_out[0] = 1.0f; return; }
    constexpr int MAX_M = 32;
    int m = (M > MAX_M) ? MAX_M : M;
    int P = m + 1;
    double A[(MAX_M + 1) * (MAX_M + 1)];
    double rhs[MAX_M + 1];
    for (int i = 0; i < P * P; ++i) A[i] = 0.0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            A[i * P + j] = (double)vdot(centers_flat + (size_t)i * D, centers_flat + (size_t)j * D)
                         + ((i == j) ? (double)lam : 0.0);
        }
        A[i * P + m] = 1.0;
        A[m * P + i] = 1.0;
        rhs[i] = (double)vdot(centers_flat + (size_t)i * D, x);
    }
    A[m * P + m] = 0.0;
    rhs[m] = 1.0;

    for (int i = 0; i < P; ++i) {
        int piv = i;
        for (int r = i + 1; r < P; ++r)
            if (std::fabs(A[r * P + i]) > std::fabs(A[piv * P + i])) piv = r;
        if (piv != i) {
            for (int j = i; j < P; ++j) { double t = A[i * P + j]; A[i * P + j] = A[piv * P + j]; A[piv * P + j] = t; }
            double t = rhs[i]; rhs[i] = rhs[piv]; rhs[piv] = t;
        }
        double d = A[i * P + i];
        if (std::fabs(d) < 1e-12) continue;
        for (int j = i; j < P; ++j) A[i * P + j] /= d;
        rhs[i] /= d;
        for (int r = 0; r < P; ++r) {
            if (r == i) continue;
            double f = A[r * P + i];
            for (int j = i; j < P; ++j) A[r * P + j] -= f * A[i * P + j];
            rhs[r] -= f * rhs[i];
        }
    }
    for (int i = 0; i < m; ++i) w_out[i] = (float)rhs[i];
}

} // namespace cf2
