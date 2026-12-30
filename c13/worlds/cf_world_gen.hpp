#pragma once
// Campaign 13 — 64D Continuous Experiential Worlds & Matched MoRNN Baseline
// Zero domain labels or ground-truth hints are ever passed to the living medium.

#include "../core/cf_math.cuh"
#include "../core/cf_types.hpp"
#include <array>
#include <cmath>
#include <random>
#include <vector>

namespace cf {

struct Vec64 {
    float v[D];
    Vec64() { for (int i = 0; i < D; ++i) v[i] = 0.0f; }
};

struct Obs64 {
    Vec64 x;
    Vec64 y;
    int hidden_branch = 0; // ONLY for offline read-only observatory evaluation!
};

// Factored rank-R 64D operator generator (matches realistic low-rank subspace dynamics in 64D)
struct WorldOp {
    float s = 0.85f;
    float L[D * R];
    float Rm[D * R];

    void apply(const float* x, float* y) const { slr_apply(s, L, Rm, x, y); }
};

static inline Vec64 rand_unit_vec(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Vec64 v;
    for (int i = 0; i < D; ++i) v.v[i] = nd(rng);
    float inv = 1.0f / (vec_norm(v.v) + 1e-8f);
    for (int i = 0; i < D; ++i) v.v[i] *= inv;
    return v;
}

static inline Vec64 rand_gauss_vec(std::mt19937& rng, float sigma) {
    std::normal_distribution<float> nd(0.0f, sigma);
    Vec64 v;
    for (int i = 0; i < D; ++i) v.v[i] = nd(rng);
    return v;
}

// Create an orthonormal D x R basis Q
static inline void make_orth_basis(std::mt19937& rng, float* Q) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int c = 0; c < R; ++c) {
        float v[D];
        for (int r = 0; r < D; ++r) v[r] = nd(rng);
        for (int j = 0; j < c; ++j) {
            float dp = 0.0f;
            for (int r = 0; r < D; ++r) dp += v[r] * Q[r * R + j];
            for (int r = 0; r < D; ++r) v[r] -= dp * Q[r * R + j];
        }
        float inv = 1.0f / (vec_norm(v) + 1e-8f);
        for (int r = 0; r < D; ++r) Q[r * R + c] = v[r] * inv;
    }
}

// Build a non-orthogonal dissipative-rotational rank-R operator on basis Q
static inline WorldOp make_op_on_basis(const float* Q, float s_base, float rot_angle, float diss) {
    WorldOp op;
    op.s = s_base;
    // Active 8D subspace transformation M_r (4 coupled 2D damped rotations + shear)
    float M[R * R];
    for (int i = 0; i < R * R; ++i) M[i] = 0.0f;
    for (int i = 0; i < R; i += 2) {
        float a = rot_angle * (0.7f + 0.6f * (float)(i + 2) / (float)R);
        float ca = std::cos(a), sa = std::sin(a);
        // Operator acts as s_base*I + Q*(M - s_base*I)*Q^T
        M[i * R + i] = diss * ca - s_base;
        M[i * R + (i + 1)] = -diss * sa;
        M[(i + 1) * R + i] = diss * sa;
        M[(i + 1) * R + (i + 1)] = diss * ca - s_base;
    }
    M[0 * R + 2] = 0.14f; // non-normal shear
    // L = Q * M, R_mat = Q
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < R; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < R; ++k) sum += Q[i * R + k] * M[k * R + j];
            op.L[i * R + j] = sum;
            op.Rm[i * R + j] = Q[i * R + j];
        }
    }
    return op;
}

struct MultiEraWorld64 {
    Vec64 c1, c2, c3, c4, c5;
    float Q1[D * R], Q2[D * R], Q3[D * R]; // 3 distinct subspaces sharing the EXACT same dynamical law (conjugated!)
    WorldOp A1, A2, A3, A_contra;
    Vec64 v_struct; // true hidden contradiction / structural axis shared by Era 3 & Era 4
    Vec64 b3_pos, b3_neg, b4_pos, b4_neg;

    std::vector<Obs64> era1, era2, era3, era4, era5;
    std::vector<Obs64> probe_era1, probe_era2, probe_contra_pos, probe_contra_neg, probe_era4;

    void build(uint32_t seed) {
        std::mt19937 rng(seed);
        auto scaled_unit = [&](float sc) {
            Vec64 u = rand_unit_vec(rng);
            for (int i = 0; i < D; ++i) u.v[i] *= sc;
            return u;
        };
        c1 = scaled_unit(4.5f);
        c2 = scaled_unit(4.5f);
        c3 = scaled_unit(4.5f);
        c4 = scaled_unit(4.5f);
        c5 = scaled_unit(4.5f);
        v_struct = rand_unit_vec(rng);

        make_orth_basis(rng, Q1);
        make_orth_basis(rng, Q2);
        make_orth_basis(rng, Q3);

        // A1, A2, A3 are structurally isomorphic (identical spectrum!) on distinct 8D subspaces Q1, Q2, Q3!
        A1 = make_op_on_basis(Q1, 0.82f, 0.90f, 0.92f);
        A2 = make_op_on_basis(Q2, 0.82f, 0.90f, 0.92f);
        A3 = make_op_on_basis(Q3, 0.82f, 0.90f, 0.92f);

        float Q4[D * R];
        make_orth_basis(rng, Q4);
        A_contra = make_op_on_basis(Q4, 0.84f, 0.45f, 0.88f);

        for (int i = 0; i < D; ++i) {
            b3_pos.v[i] = +1.15f * v_struct.v[i];
            b3_neg.v[i] = -1.15f * v_struct.v[i];
            b4_pos.v[i] = +0.65f * v_struct.v[i];
            b4_neg.v[i] = -0.65f * v_struct.v[i];
        }

        auto make_obs = [&](const Vec64& c, const WorldOp& op, const Vec64* bias, float noise_sig, int br) {
            Obs64 o;
            o.hidden_branch = br;
            Vec64 dx = rand_gauss_vec(rng, 0.30f);
            Vec64 dy, eps = rand_gauss_vec(rng, noise_sig);
            op.apply(dx.v, dy.v);
            for (int i = 0; i < D; ++i) {
                o.x.v[i] = c.v[i] + dx.v[i];
                o.y.v[i] = c.v[i] + dy.v[i] + (bias ? bias->v[i] : 0.0f) + eps.v[i];
            }
            return o;
        };

        // Era 1: Domain 1 (640 obs -> 10 samples/dim in 64D so 8D active subspace is well-grounded!)
        for (int t = 0; t < 640; ++t) era1.push_back(make_obs(c1, A1, nullptr, 0.03f, 0));
        // Era 2: Domain 2 — isomorphic to Domain 1 in a completely different 8D subspace! (640 obs)
        for (int t = 0; t < 640; ++t) era2.push_back(make_obs(c2, A2, nullptr, 0.03f, 0));
        // Era 3: Grounded Contradiction on c3 (alternating episodes of +v_struct vs -v_struct, 240 obs)
        for (int t = 0; t < 240; ++t) {
            int br = (t / 6) % 2;
            era3.push_back(make_obs(c3, A_contra, br ? &b3_pos : &b3_neg, 0.03f, br));
        }
        // Era 4: Subtle distinction along v_struct on c4, buried in strong orthogonal nuisance noise! (160 obs)
        for (int t = 0; t < 160; ++t) {
            int br = (t / 6) % 2;
            Obs64 o;
            o.hidden_branch = br;
            Vec64 dx = rand_gauss_vec(rng, 0.25f);
            Vec64 nuis = rand_gauss_vec(rng, 0.22f); // total nuisance norm ~ 0.22*sqrt(64) = 1.76 >> signal 0.65!
            float proj = vec_dot(nuis.v, v_struct.v);
            for (int i = 0; i < D; ++i) {
                nuis.v[i] -= proj * v_struct.v[i]; // strictly orthogonal to v_struct
                o.x.v[i] = c4.v[i] + dx.v[i];
                o.y.v[i] = c4.v[i] + 0.82f * dx.v[i] + (br ? b4_pos.v[i] : b4_neg.v[i]) + nuis.v[i];
            }
            era4.push_back(o);
        }
        // Era 5: Domain 3 — closes the 3-domain isomorphic triangle (A1, A2, A3) for holonomy! (640 obs)
        for (int t = 0; t < 640; ++t) era5.push_back(make_obs(c5, A3, nullptr, 0.03f, 0));

        // Clean read-only held-out probes
        for (int t = 0; t < 48; ++t) {
            probe_era1.push_back(make_obs(c1, A1, nullptr, 0.0f, 0));
            probe_era2.push_back(make_obs(c2, A2, nullptr, 0.0f, 0));
            Obs64 p_pos = make_obs(c3, A_contra, &b3_pos, 0.0f, 1);
            Obs64 p_neg = p_pos;
            p_neg.hidden_branch = 0;
            for (int i = 0; i < D; ++i) p_neg.y.v[i] = p_pos.y.v[i] - b3_pos.v[i] + b3_neg.v[i];
            probe_contra_pos.push_back(p_pos);
            probe_contra_neg.push_back(p_neg);

            Obs64 p4;
            int br = t % 2;
            p4.hidden_branch = br;
            Vec64 dx = rand_gauss_vec(rng, 0.25f);
            for (int i = 0; i < D; ++i) {
                p4.x.v[i] = c4.v[i] + dx.v[i];
                p4.y.v[i] = c4.v[i] + 0.82f * dx.v[i] + (br ? b4_pos.v[i] : b4_neg.v[i]);
            }
            probe_era4.push_back(p4);
        }
    }
};

// Honest Matched-Capacity Conventional Baseline: Mixture of Online Dissipative RNNs (MoRNN) in 64D
struct MoRNN64 {
    struct Expert {
        float s = 0.85f;
        float L[D * R], Rm[D * R];
        float b[D], center[D], h[D];
        bool active = false;
        Expert() {
            for (int i = 0; i < D * R; ++i) { L[i] = 0.0f; Rm[i] = 0.0f; }
            for (int i = 0; i < D; ++i) { b[i] = 0.0f; center[i] = 0.0f; h[i] = 0.0f; }
        }
        void predict(const float* x, float* y) const {
            float dx[D], udx[D];
            for (int i = 0; i < D; ++i) dx[i] = x[i] - center[i];
            slr_apply(s, L, Rm, dx, udx);
            for (int i = 0; i < D; ++i) y[i] = center[i] + udx[i] + b[i];
        }
    };
    std::vector<Expert> ex;
    std::mt19937 rng;

    MoRNN64(int K_ex, uint32_t seed) : ex(K_ex), rng(seed) {}

    void observe(const Obs64& o) {
        int best = -1, free_i = -1;
        float best_cd = 1e30f;
        for (size_t i = 0; i < ex.size(); ++i) {
            if (!ex[i].active) { if (free_i < 0) free_i = (int)i; continue; }
            float cd = vec_dist2(o.x.v, ex[i].center);
            if (cd < best_cd) { best_cd = cd; best = (int)i; }
        }
        if (best < 0 || best_cd > 10.0f) {
            best = (free_i >= 0) ? free_i : 0;
            ex[best] = Expert();
            ex[best].active = true;
            std::uniform_real_distribution<float> ud(-0.12f, 0.12f);
            for (int i = 0; i < D * R; ++i) { ex[best].L[i] = ud(rng); ex[best].Rm[i] = ud(rng); }
            for (int i = 0; i < D; ++i) ex[best].center[i] = o.x.v[i];
        }
        Expert& e = ex[best];
        float dx[D], pred[D], err[D];
        for (int i = 0; i < D; ++i) dx[i] = o.x.v[i] - e.center[i];
        e.predict(o.x.v, pred);
        for (int i = 0; i < D; ++i) err[i] = o.y.v[i] - pred[i];
        float lr = 0.12f;
        float lr_op = lr / (0.20f * vec_norm2(dx) + 0.5f);
        e.s += lr_op * 0.25f * vec_dot(err, dx);
        for (int i = 0; i < D; ++i) e.b[i] += lr * 0.55f * err[i];
        float rdx[R], le[R];
        for (int j = 0; j < R; ++j) {
            float a = 0, b = 0;
            for (int i = 0; i < D; ++i) { a += e.Rm[i * R + j] * dx[i]; b += e.L[i * R + j] * err[i]; }
            rdx[j] = a; le[j] = b;
        }
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < R; ++j) {
                e.L[i * R + j] += lr_op * err[i] * rdx[j];
                e.Rm[i * R + j] += lr_op * dx[i] * le[j];
            }
        slr_spectral_cap(e.s, e.L, e.Rm, 0.98f);
    }

    float best_err2_ro(const float* x, const float* y) const {
        float best = 1e30f;
        int nearest = -1;
        float best_cd = 1e30f;
        for (size_t i = 0; i < ex.size(); ++i) {
            if (!ex[i].active) continue;
            float cd = vec_dist2(x, ex[i].center);
            if (cd < best_cd) { best_cd = cd; nearest = (int)i; }
            if (cd > 25.0f) continue;
            float p[D];
            ex[i].predict(x, p);
            float e2 = vec_dist2(y, p);
            if (e2 < best) best = e2;
        }
        if (best >= 1e29f && nearest >= 0) {
            float p[D];
            ex[nearest].predict(x, p);
            best = vec_dist2(y, p);
        }
        return best;
    }
};

} // namespace cf
