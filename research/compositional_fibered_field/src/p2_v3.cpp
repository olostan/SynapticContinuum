// Pre-C15 Probe P2: Single-Winner Charts vs Additive Sparse Coalitions vs Sequential Compositional Field vs OnlineGRU
// Strictly unsupervised (ZERO ground-truth factor IDs!), strictly sealed prospective forecasts BEFORE seeing z_{t+1}!
// Tests BOTH Regime 2A (Additive Overlapping Factors) and Regime 2B (Multiplicative/Compositional Context Modulation).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

constexpr int D = 64;
constexpr int R = 6; // low-rank factor rank

static float vdot(const float* a, const float* b, int n = D) {
    float s = 0.0f; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s;
}
static float vnorm2(const float* a, int n = D) { return vdot(a, a, n); }
static float vnorm(const float* a, int n = D) { return std::sqrt(vnorm2(a, n) + 1e-12f); }
static float vdist2(const float* a, const float* b, int n = D) {
    float s = 0.0f; for (int i = 0; i < n; ++i) { float d = a[i] - b[i]; s += d * d; } return s;
}

struct Vec { float v[D]; Vec() { for (int i = 0; i < D; ++i) v[i] = 0.0f; } };

static Vec rand_unit(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Vec x; for (int i = 0; i < D; ++i) x.v[i] = nd(rng);
    float inv = 1.0f / vnorm(x.v); for (int i = 0; i < D; ++i) x.v[i] *= inv;
    return x;
}
static Vec rand_gauss(std::mt19937& rng, float sig) {
    std::normal_distribution<float> nd(0.0f, sig);
    Vec x; for (int i = 0; i < D; ++i) x.v[i] = nd(rng);
    return x;
}

// Low-rank delta operator: Delta(x) = L * (R^T * x) + b
struct LowRankOp {
    float L[D * R], Rm[D * R], b[D], key[D];
    float usage = 0.0f;
    bool active = false;
    LowRankOp() {
        for (int i = 0; i < D * R; ++i) { L[i] = 0; Rm[i] = 0; }
        for (int i = 0; i < D; ++i) { b[i] = 0; key[i] = 0; }
    }
    void init(std::mt19937& rng, const float* k0) {
        std::uniform_real_distribution<float> ud(-0.08f, 0.08f);
        for (int i = 0; i < D * R; ++i) { L[i] = ud(rng); Rm[i] = ud(rng); }
        for (int i = 0; i < D; ++i) { b[i] = 0.0f; key[i] = k0[i]; }
        active = true; usage = 1.0f;
    }
    void apply_delta(const float* x, float* out) const {
        float c[R];
        for (int j = 0; j < R; ++j) {
            float s = 0; for (int i = 0; i < D; ++i) s += Rm[i * R + j] * (x[i] - key[i]);
            c[j] = s;
        }
        for (int i = 0; i < D; ++i) {
            float s = b[i];
            for (int j = 0; j < R; ++j) s += L[i * R + j] * c[j];
            out[i] = s;
        }
    }
    void apply_delta_dx(const float* dx, float* out) const {
        float c[R];
        for (int j = 0; j < R; ++j) {
            float s = 0; for (int i = 0; i < D; ++i) s += Rm[i * R + j] * dx[i];
            c[j] = s;
        }
        for (int i = 0; i < D; ++i) {
            float s = b[i];
            for (int j = 0; j < R; ++j) s += L[i * R + j] * c[j];
            out[i] = s;
        }
    }
    void update_dx(const float* dx, const float* err, float lr, float w_scale = 1.0f) {
        float norm_d = 0.25f * vnorm2(dx) + 0.5f;
        float eff_lr = lr * w_scale / norm_d;
        float rdx[R], le[R];
        for (int j = 0; j < R; ++j) {
            float a = 0, bv = 0;
            for (int i = 0; i < D; ++i) { a += Rm[i * R + j] * dx[i]; bv += L[i * R + j] * err[i]; }
            rdx[j] = a; le[j] = bv;
        }
        for (int i = 0; i < D; ++i) {
            b[i] += lr * w_scale * 0.45f * err[i];
            for (int j = 0; j < R; ++j) {
                L[i * R + j]  += eff_lr * err[i] * rdx[j];
                Rm[i * R + j] += eff_lr * dx[i] * le[j];
            }
        }
        float ln2 = 0, rn2 = 0;
        for (int i = 0; i < D * R; ++i) { ln2 += L[i]*L[i]; rn2 += Rm[i]*Rm[i]; }
        if (ln2 > 16.0f) { float sc = 4.0f / std::sqrt(ln2); for (int i = 0; i < D * R; ++i) L[i] *= sc; }
        if (rn2 > 16.0f) { float sc = 4.0f / std::sqrt(rn2); for (int i = 0; i < D * R; ++i) Rm[i] *= sc; }
        usage += w_scale;
    }
    // Linear Jacobian-transpose pull: out = (I + R L^T) * g
    void apply_JT(const float* g, float* out) const {
        float c[R];
        for (int j = 0; j < R; ++j) {
            float s = 0; for (int i = 0; i < D; ++i) s += L[i * R + j] * g[i];
            c[j] = s;
        }
        for (int i = 0; i < D; ++i) {
            float s = g[i];
            for (int j = 0; j < R; ++j) s += Rm[i * R + j] * c[j];
            out[i] = s;
        }
    }
    void update(const float* x, const float* err, float lr, float w_scale = 1.0f) {
        float dx[D]; for (int i = 0; i < D; ++i) dx[i] = x[i] - key[i];
        float norm_d = 0.25f * vnorm2(dx) + 0.5f;
        float eff_lr = lr * w_scale / norm_d;
        float rdx[R], le[R];
        for (int j = 0; j < R; ++j) {
            float a = 0, bv = 0;
            for (int i = 0; i < D; ++i) { a += Rm[i * R + j] * dx[i]; bv += L[i * R + j] * err[i]; }
            rdx[j] = a; le[j] = bv;
        }
        for (int i = 0; i < D; ++i) {
            b[i] += lr * w_scale * 0.45f * err[i];
            for (int j = 0; j < R; ++j) {
                L[i * R + j]  += eff_lr * err[i] * rdx[j];
                Rm[i * R + j] += eff_lr * dx[i] * le[j];
            }
        }
        // Soft norm cap on L, R to prevent blowup
        float ln2 = 0, rn2 = 0;
        for (int i = 0; i < D * R; ++i) { ln2 += L[i]*L[i]; rn2 += Rm[i]*Rm[i]; }
        if (ln2 > 16.0f) { float s = 4.0f / std::sqrt(ln2); for (int i = 0; i < D * R; ++i) L[i] *= s; }
        if (rn2 > 16.0f) { float s = 4.0f / std::sqrt(rn2); for (int i = 0; i < D * R; ++i) Rm[i] *= s; }
        usage += w_scale;
    }
};

// Multi-Factor Compositional World: 4 Entities x 4 Settings (16 total; 10 train, 6 held-out unseen combinations!)
// ZERO factor IDs are ever passed to learners!
struct MultiFactorWorld {
    Vec e_cent[4], s_cent[4];
    float Qe[4][D * 4], Qs[4][D * 4]; // 4D dynamical subspaces per entity and setting
    bool is_multiplicative = false;

    void make_orth(std::mt19937& rng, float* Q, int cols) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < cols; ++c) {
            float v[D]; for (int i = 0; i < D; ++i) v[i] = nd(rng);
            for (int p = 0; p < c; ++p) {
                float dp = 0; for (int i = 0; i < D; ++i) dp += v[i] * Q[i * cols + p];
                for (int i = 0; i < D; ++i) v[i] -= dp * Q[i * cols + p];
            }
            float inv = 1.0f / vnorm(v);
            for (int i = 0; i < D; ++i) Q[i * cols + c] = v[i] * inv;
        }
    }

    // Apply 2D+2D damped rotation inside 4D subspace Q
    void apply_sub_rot(const float* Q, float ang, float scale, const float* x, float* out) const {
        float c[4];
        for (int j = 0; j < 4; ++j) {
            float s = 0; for (int i = 0; i < D; ++i) s += Q[i * 4 + j] * x[i];
            c[j] = s;
        }
        float ca = std::cos(ang), sa = std::sin(ang);
        float r[4] = {
            scale * (ca * c[0] - sa * c[1]) - c[0],
            scale * (sa * c[0] + ca * c[1]) - c[1],
            scale * (ca * c[2] - sa * c[3]) - c[2],
            scale * (sa * c[2] + ca * c[3]) - c[3]
        };
        for (int i = 0; i < D; ++i) {
            float s = 0; for (int j = 0; j < 4; ++j) s += Q[i * 4 + j] * r[j];
            out[i] = s;
        }
    }

    void build(uint32_t seed, bool mult_mode) {
        is_multiplicative = mult_mode;
        std::mt19937 rng(seed);
        // Entities live primarily in dims 0..31, Settings in dims 32..63 (rotated by a random orthogonal O(64)
        // so NO learner can exploit coordinate axis alignment — completely basis-free!)
        float O[D * D];
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < D; ++c) {
            float v[D]; for (int i = 0; i < D; ++i) v[i] = nd(rng);
            for (int p = 0; p < c; ++p) {
                float dp = 0; for (int i = 0; i < D; ++i) dp += v[i] * O[i * D + p];
                for (int i = 0; i < D; ++i) v[i] -= dp * O[i * D + p];
            }
            float inv = 1.0f / vnorm(v);
            for (int i = 0; i < D; ++i) O[i * D + c] = v[i] * inv;
        }
        auto lift_half = [&](int start_col, float mag) {
            float raw[D] = {0};
            for (int j = 0; j < 32; ++j) raw[start_col + j] = nd(rng);
            float inv = mag / vnorm(raw);
            Vec out;
            for (int i = 0; i < D; ++i) {
                float s = 0; for (int j = 0; j < D; ++j) s += O[i * D + j] * (raw[j] * inv);
                out.v[i] = s;
            }
            return out;
        };
        for (int e = 0; e < 4; ++e) { e_cent[e] = lift_half(0, 3.0f); make_orth(rng, Qe[e], 4); }
        for (int s = 0; s < 4; ++s) { s_cent[s] = lift_half(32, 3.0f); make_orth(rng, Qs[s], 4); }
    }

    struct Pair { Vec x, y; };
    Pair sample(int e, int s, std::mt19937& rng, float noise_sig = 0.02f) const {
        Pair p;
        Vec dx = rand_gauss(rng, 0.45f), eps = rand_gauss(rng, noise_sig);
        for (int i = 0; i < D; ++i) p.x.v[i] = e_cent[e].v[i] + s_cent[s].v[i] + dx.v[i];
        float de[D], ds[D];
        apply_sub_rot(Qe[e], 0.65f + 0.15f * e, 0.90f, dx.v, de);
        if (!is_multiplicative) {
            // Regime 2A: Additive overlapping dynamics
            apply_sub_rot(Qs[s], 0.55f + 0.15f * s, 0.88f, dx.v, ds);
            for (int i = 0; i < D; ++i) p.y.v[i] = p.x.v[i] + de[i] + ds[i] + eps.v[i];
        } else {
            // Regime 2B: Multiplicative / Compositional (Setting operator acts on Entity-transformed state!)
            // Strongly non-additive: Setting modulates Entity's active subspace directly (rotated in Qe[e]!)
            float de_mod[D];
            apply_sub_rot(Qe[e], 0.50f + 0.55f * s, 0.92f, de, de_mod);
            apply_sub_rot(Qs[s], 0.70f + 0.18f * s, 0.88f, dx.v, ds);
            for (int i = 0; i < D; ++i) p.y.v[i] = p.x.v[i] + de[i] + de_mod[i] + ds[i] + eps.v[i];
        }
        return p;
    }
};

// Model 1: Single-Winner Local Charts (Continuum-F v3 style)
struct SingleWinnerCharts {
    std::vector<LowRankOp> charts;
    std::mt19937 rng;
    SingleWinnerCharts(int K, uint32_t sd) : charts(K), rng(sd) {}
    int route_ro(const float* x) const {
        int best = -1; float bd = 1e30f;
        for (size_t k = 0; k < charts.size(); ++k) {
            if (!charts[k].active) continue;
            float d = vdist2(x, charts[k].key);
            if (d < bd) { bd = d; best = (int)k; }
        }
        return best;
    }
    void predict_ro(const float* x, float* y) const {
        int k = route_ro(x);
        if (k < 0) { for (int i = 0; i < D; ++i) y[i] = x[i]; return; }
        float d[D]; charts[k].apply_delta(x, d);
        for (int i = 0; i < D; ++i) y[i] = x[i] + d[i];
    }
    void observe(const float* x, const float* y) {
        int best = -1, free_s = -1; float bd = 1e30f;
        for (size_t k = 0; k < charts.size(); ++k) {
            if (!charts[k].active) { if (free_s < 0) free_s = (int)k; continue; }
            float d = vdist2(x, charts[k].key);
            if (d < bd) { bd = d; best = (int)k; }
        }
        if ((best < 0 || bd > 10.0f) && free_s >= 0) { charts[free_s].init(rng, x); best = free_s; }
        if (best < 0) return;
        float pred[D], err[D]; predict_ro(x, pred);
        for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
        float lr = 0.14f / (1.0f + 0.012f * charts[best].usage);
        charts[best].update(x, err, lr, 1.0f);
    }
    int active_count() const { int c = 0; for (auto& ch : charts) if (ch.active) c++; return c; }
};

// Model 2 & 3: Sparse Overlapping Coalition (Additive vs Sequential Compositional!)
// Uses Orthogonal Matching Pursuit (OMP) on keys PURELY from x (zero target leakage!) to pick 2 co-active factors!
struct SparseFactorField {
    std::vector<LowRankOp> factors;
    bool sequential_comp = false;
    std::mt19937 rng;
    SparseFactorField(int K, bool seq, uint32_t sd) : factors(K), sequential_comp(seq), rng(sd) {}

    // Purely x-driven greedy 2-factor OMP decomposition of x into overlapping reusable prototypes!
    void select_coalition_ro(const float* x, int& k1, int& k2, float& a1, float& a2) const {
        k1 = -1; k2 = -1; a1 = 0; a2 = 0;
        float best1 = 0.25f;
        for (size_t k = 0; k < factors.size(); ++k) {
            if (!factors[k].active) continue;
            float n2 = vnorm2(factors[k].key) + 1e-6f;
            float c = vdot(x, factors[k].key) / std::sqrt(n2 * (vnorm2(x) + 1e-6f));
            if (c > best1) { best1 = c; k1 = (int)k; a1 = vdot(x, factors[k].key) / n2; }
        }
        if (k1 < 0) return;
        // Residual of x after projecting out k1's prototype -> reveals the SECOND overlapping factor!
        float xr[D];
        for (int i = 0; i < D; ++i) xr[i] = x[i] - a1 * factors[k1].key[i];
        float xr_n = vnorm(xr);
        if (xr_n < 0.5f) return;
        float best2 = 0.25f;
        for (size_t k = 0; k < factors.size(); ++k) {
            if (!factors[k].active || (int)k == k1) continue;
            float n2 = vnorm2(factors[k].key) + 1e-6f;
            float c = vdot(xr, factors[k].key) / std::sqrt(n2 * (xr_n * xr_n + 1e-6f));
            if (c > best2) { best2 = c; k2 = (int)k; a2 = vdot(xr, factors[k].key) / n2; }
        }
    }

    void predict_ro(const float* x, float* y) const {
        int k1, k2; float a1, a2;
        select_coalition_ro(x, k1, k2, a1, a2);
        if (k1 < 0) { for (int i = 0; i < D; ++i) y[i] = x[i]; return; }
        float dx[D];
        for (int i = 0; i < D; ++i) dx[i] = x[i] - a1 * factors[k1].key[i] - (k2 >= 0 ? a2 * factors[k2].key[i] : 0.0f);
        float d1[D]; factors[k1].apply_delta_dx(dx, d1);
        if (k2 < 0) {
            for (int i = 0; i < D; ++i) y[i] = x[i] + d1[i];
            return;
        }
        if (!sequential_comp) {
            float d2[D]; factors[k2].apply_delta_dx(dx, d2);
            for (int i = 0; i < D; ++i) y[i] = x[i] + d1[i] + d2[i];
        } else {
            float mid[D], d2[D];
            for (int i = 0; i < D; ++i) mid[i] = dx[i] + d1[i];
            factors[k2].apply_delta_dx(mid, d2);
            for (int i = 0; i < D; ++i) y[i] = x[i] + d1[i] + d2[i];
        }
    }

    void observe(const float* x, const float* y) {
        int k1, k2; float a1, a2;
        select_coalition_ro(x, k1, k2, a1, a2);
        // Compute x-residual after active coalition -> spawn new factor if unexplained x-component is large!
        float xr[D];
        for (int i = 0; i < D; ++i) xr[i] = x[i];
        if (k1 >= 0) for (int i = 0; i < D; ++i) xr[i] -= a1 * factors[k1].key[i];
        if (k2 >= 0) for (int i = 0; i < D; ++i) xr[i] -= a2 * factors[k2].key[i];

        float xrn = vnorm(xr);
        if (k1 < 0 || (k2 < 0 && xrn > 2.2f)) {
            int free_s = -1;
            for (size_t k = 0; k < factors.size(); ++k) if (!factors[k].active) { free_s = (int)k; break; }
            if (free_s >= 0) {
                // Spawn new factor on the RESIDUAL x-component (discovers individual reusable factors!)
                factors[free_s].init(rng, (k1 < 0) ? x : xr);
                if (k1 < 0) k1 = free_s; else k2 = free_s;
            }
        }
        // Gently refine factor prototypes toward their matched residual component (online dictionary learning!)
        if (k1 >= 0 && k2 >= 0) {
            float target1[D], target2[D];
            for (int i = 0; i < D; ++i) {
                target1[i] = x[i] - a2 * factors[k2].key[i];
                target2[i] = x[i] - a1 * factors[k1].key[i];
                factors[k1].key[i] = 0.94f * factors[k1].key[i] + 0.06f * target1[i];
                factors[k2].key[i] = 0.94f * factors[k2].key[i] + 0.06f * target2[i];
            }
        }
        if (k1 < 0) return;

        // Predict & update operators on coalition-centered dx (invariant to partner centers!)
        float dx[D];
        for (int i = 0; i < D; ++i) dx[i] = x[i] - a1 * factors[k1].key[i] - (k2 >= 0 ? a2 * factors[k2].key[i] : 0.0f);
        float pred[D], err[D]; predict_ro(x, pred);
        for (int i = 0; i < D; ++i) err[i] = y[i] - pred[i];
        if (k2 < 0) {
            float lr1 = 0.14f / (1.0f + 0.005f * factors[k1].usage);
            factors[k1].update_dx(dx, err, lr1, 1.0f);
        } else if (!sequential_comp) {
            float lr1 = 0.14f / (1.0f + 0.005f * factors[k1].usage);
            float lr2 = 0.14f / (1.0f + 0.005f * factors[k2].usage);
            factors[k1].update_dx(dx, err, lr1, 0.60f);
            factors[k2].update_dx(dx, err, lr2, 0.60f);
        } else {
            float d1[D], mid[D], err1[D];
            factors[k1].apply_delta_dx(dx, d1);
            for (int i = 0; i < D; ++i) mid[i] = dx[i] + d1[i];
            factors[k2].apply_JT(err, err1);
            float lr1 = 0.14f / (1.0f + 0.005f * factors[k1].usage);
            float lr2 = 0.14f / (1.0f + 0.005f * factors[k2].usage);
            factors[k2].update_dx(mid, err, lr2, 0.60f);
            factors[k1].update_dx(dx, err1, lr1, 0.60f);
        }
    }
    int active_count() const { int c = 0; for (auto& f : factors) if (f.active) c++; return c; }
};

// Model 4: Matched-Capacity OnlineGRU64 (H=64, 28,928 params)
struct OnlineGRU64 {
    static constexpr int H = 64;
    std::vector<float> Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wout, bout;
    float h[H];
    OnlineGRU64(uint32_t sd) {
        std::mt19937 rng(sd);
        std::normal_distribution<float> nd(0.0f, 0.044f);
        auto im = [&](std::vector<float>& m, int n) { m.resize(n); for (int i = 0; i < n; ++i) m[i] = nd(rng); };
        im(Wz, H*D); im(Wr, H*D); im(Wh, H*D); im(Uz, H*H); im(Ur, H*H); im(Uh, H*H); im(Wout, D*H);
        bz.assign(H, 0); br.assign(H, 0); bh.assign(H, 0); bout.assign(D, 0);
        for (int i = 0; i < H; ++i) h[i] = 0;
    }
    static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, x)))); }
    void predict_ro(const float* x, float* y, float* hn_o = nullptr, float* zg_o = nullptr, float* rg_o = nullptr, float* ht_o = nullptr) const {
        float zg[H], rg[H], ht[H], hn[H];
        for (int i = 0; i < H; ++i) {
            float sz = bz[i], sr = br[i];
            for (int j = 0; j < D; ++j) { sz += Wz[i*D+j]*x[j]; sr += Wr[i*D+j]*x[j]; }
            for (int j = 0; j < H; ++j) { sz += Uz[i*H+j]*h[j]; sr += Ur[i*H+j]*h[j]; }
            zg[i] = sigm(sz); rg[i] = sigm(sr);
        }
        for (int i = 0; i < H; ++i) {
            float sh = bh[i];
            for (int j = 0; j < D; ++j) sh += Wh[i*D+j]*x[j];
            for (int j = 0; j < H; ++j) sh += Uh[i*H+j]*(rg[j]*h[j]);
            ht[i] = std::tanh(sh); hn[i] = (1.0f - zg[i])*h[i] + zg[i]*ht[i];
        }
        for (int i = 0; i < D; ++i) {
            float s = bout[i] + x[i];
            for (int j = 0; j < H; ++j) s += Wout[i*H+j]*hn[j];
            y[i] = s;
        }
        if (hn_o) for (int i = 0; i < H; ++i) hn_o[i] = hn[i];
        if (zg_o) for (int i = 0; i < H; ++i) zg_o[i] = zg[i];
        if (rg_o) for (int i = 0; i < H; ++i) rg_o[i] = rg[i];
        if (ht_o) for (int i = 0; i < H; ++i) ht_o[i] = ht[i];
    }
    void observe(const float* x, const float* y) {
        float pred[D], hn[H], zg[H], rg[H], ht[H];
        predict_ro(x, pred, hn, zg, rg, ht);
        float dy[D], gn2 = 0;
        for (int i = 0; i < D; ++i) { dy[i] = pred[i] - y[i]; gn2 += dy[i]*dy[i]; }
        float step = 0.03f * (gn2 > 16.0f ? 4.0f/std::sqrt(gn2) : 1.0f) / (float)D;
        float dhn[H] = {0}, dz[H], dht[H], dr[H] = {0};
        for (int j = 0; j < H; ++j) for (int i = 0; i < D; ++i) dhn[j] += Wout[i*H+j]*dy[i];
        for (int i = 0; i < D; ++i) { bout[i] -= step*dy[i]; for (int j = 0; j < H; ++j) Wout[i*H+j] -= step*dy[i]*hn[j]; }
        for (int i = 0; i < H; ++i) { dz[i] = dhn[i]*(ht[i]-h[i])*zg[i]*(1-zg[i]); dht[i] = dhn[i]*zg[i]*(1-ht[i]*ht[i]); }
        for (int j = 0; j < H; ++j) { float s = 0; for (int i = 0; i < H; ++i) s += Uh[i*H+j]*dht[i]; dr[j] = s*h[j]*rg[j]*(1-rg[j]); }
        float sg = step * 0.6f;
        for (int i = 0; i < H; ++i) {
            bz[i] -= sg*dz[i]; br[i] -= sg*dr[i]; bh[i] -= sg*dht[i];
            for (int j = 0; j < D; ++j) { Wz[i*D+j]-=sg*dz[i]*x[j]; Wr[i*D+j]-=sg*dr[i]*x[j]; Wh[i*D+j]-=sg*dht[i]*x[j]; }
            for (int j = 0; j < H; ++j) { Uz[i*H+j]-=sg*dz[i]*h[j]; Ur[i*H+j]-=sg*dr[i]*h[j]; Uh[i*H+j]-=sg*dht[i]*(rg[j]*h[j]); }
            h[i] = hn[i];
        }
    }
};

static void run_regime(const char* name, bool mult_mode, int n_seeds) {
    // 10 training (e,s) pairs covering all 4 entities & all 4 settings; 6 strictly held-out unseen combinations!
    std::vector<std::pair<int,int>> train_pairs = {{0,0},{0,1},{1,0},{1,2},{2,1},{2,2},{3,2},{3,3},{0,3},{1,1}};
    std::vector<std::pair<int,int>> unseen_pairs = {{0,2},{1,3},{2,0},{2,3},{3,0},{3,1}};

    double sw_ret=0, ad_ret=0, cp_ret=0, gr_ret=0;
    double sw_uns=0, ad_uns=0, cp_uns=0, gr_uns=0;
    double sw_cnt=0, ad_cnt=0, cp_cnt=0;

    for (int s = 0; s < n_seeds; ++s) {
        uint32_t sd = 152001u + s * 31u;
        MultiFactorWorld w; w.build(sd, mult_mode);
        std::mt19937 rng(sd + 77);
        SingleWinnerCharts sw(32, sd);
        SparseFactorField ad(32, false, sd);
        SparseFactorField cp(32, true, sd);
        OnlineGRU64 gr(sd);

        // Two-pass childhood exposure across the 10 training pairs (160 obs per pair x 2 passes = same 3200 obs!)
        for (int pass = 0; pass < 2; ++pass)
        for (auto [e, st] : train_pairs) {
            for (int t = 0; t < 160; ++t) {
                auto p = w.sample(e, st, rng, 0.02f);
                sw.observe(p.x.v, p.y.v);
                ad.observe(p.x.v, p.y.v);
                cp.observe(p.x.v, p.y.v);
                gr.observe(p.x.v, p.y.v);
            }
        }
        auto eval_pairs = [&](auto& model, const std::vector<std::pair<int,int>>& ps) {
            double acc = 0; int cnt = 0;
            for (auto [e, st] : ps) {
                for (int t = 0; t < 24; ++t) {
                    auto p = w.sample(e, st, rng, 0.0f);
                    float y_hat[D]; model.predict_ro(p.x.v, y_hat);
                    acc += vdist2(p.y.v, y_hat) / (double)D; cnt++;
                }
            }
            return acc / cnt;
        };
        std::vector<std::pair<int,int>> first_pair = {train_pairs[0]};
        sw_ret += eval_pairs(sw, first_pair); ad_ret += eval_pairs(ad, first_pair);
        cp_ret += eval_pairs(cp, first_pair); gr_ret += eval_pairs(gr, first_pair);

        sw_uns += eval_pairs(sw, unseen_pairs); ad_uns += eval_pairs(ad, unseen_pairs);
        cp_uns += eval_pairs(cp, unseen_pairs); gr_uns += eval_pairs(gr, unseen_pairs);
        // Persistence baseline y_hat = x
        struct Pers { void predict_ro(const float* x, float* y) const { for (int i=0;i<D;++i) y[i]=x[i]; } } pers;
        if (s == 0) std::printf("  [Persistence y_hat=x Unseen MSE = %.5f]\n", eval_pairs(pers, unseen_pairs));

        sw_cnt += sw.active_count(); ad_cnt += ad.active_count(); cp_cnt += cp.active_count();
    }
    double N = n_seeds;
    std::printf("=== %s (n=%d seeds, ZERO factor labels, sealed prospective MSE) ===\n", name, n_seeds);
    std::printf("  Unseen Compositional 6-Pair MSE: SW_CF=%.5f | ADD_SC=%.5f | COMP_SEQ=%.5f | GRU=%.5f\n",
        sw_uns/N, ad_uns/N, cp_uns/N, gr_uns/N);
    std::printf("  Early-Pair (E0,S0) Retention:    SW_CF=%.5f | ADD_SC=%.5f | COMP_SEQ=%.5f | GRU=%.5f\n",
        sw_ret/N, ad_ret/N, cp_ret/N, gr_ret/N);
    std::printf("  Active Charts/Factors Used:      SW_CF=%4.1f  | ADD_SC=%4.1f  | COMP_SEQ=%4.1f  (true factors=8, train pairs=10)\n\n",
        sw_cnt/N, ad_cnt/N, cp_cnt/N);
}

int main() {
    run_regime("Regime 2A: Additive Overlapping Multi-Factor", false, 8);
    run_regime("Regime 2B: Multiplicative / Compositional Context-Modulated", true, 8);
    return 0;
}
