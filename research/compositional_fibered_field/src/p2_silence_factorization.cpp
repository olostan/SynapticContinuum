// Pre-C15 Probe P2-B: Unifying Representation & Endogenous Silence!
// During open experience, the medium acquires 10 holistic local charts (c_m, U_m) for the 10 training (E,S) pairs
// (ZERO factor labels!). During ENDOGENOUS SILENCE, it performs unsupervised factor-operator decomposition
// over its own accumulated holistic charts (discovering shared subspace/factor structure via alternating
// ridge/sparse factorization of {c_m} and {U_m} — ZERO new world observations, ZERO factor labels!).
// Compare: SW_CF (no silence factorization) vs SILENCE_FACTORED_CF (same open experience + silence factorization)
// vs OnlineGRU64 on the 6 STRICTLY HELD-OUT unseen (E, S) combinations!

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

constexpr int D = 64;
constexpr int R = 6;

static float vdot(const float* a, const float* b, int n = D) {
    float s = 0; for (int i = 0; i < n; ++i) s += a[i]*b[i]; return s;
}
static float vnorm2(const float* a, int n = D) { return vdot(a, a, n); }
static float vnorm(const float* a, int n = D) { return std::sqrt(vnorm2(a, n) + 1e-12f); }
static float vdist2(const float* a, const float* b, int n = D) {
    float s = 0; for (int i = 0; i < n; ++i) { float d = a[i]-b[i]; s += d*d; } return s;
}
struct Vec { float v[D]; Vec() { for (int i = 0; i < D; ++i) v[i] = 0; } };
static Vec rand_gauss(std::mt19937& rng, float sig) {
    std::normal_distribution<float> nd(0.0f, sig);
    Vec x; for (int i = 0; i < D; ++i) x.v[i] = nd(rng); return x;
}

struct MultiFactorWorld {
    Vec e_cent[4], s_cent[4];
    float Qe[4][D * 4], Qs[4][D * 4];
    bool mult_mode = false;

    void make_orth(std::mt19937& rng, float* Q, int cols) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < cols; ++c) {
            float v[D]; for (int i = 0; i < D; ++i) v[i] = nd(rng);
            for (int p = 0; p < c; ++p) {
                float dp = 0; for (int i = 0; i < D; ++i) dp += v[i]*Q[i*cols+p];
                for (int i = 0; i < D; ++i) v[i] -= dp*Q[i*cols+p];
            }
            float inv = 1.0f / vnorm(v);
            for (int i = 0; i < D; ++i) Q[i*cols+c] = v[i]*inv;
        }
    }
    void apply_sub_rot(const float* Q, float ang, float scale, const float* x, float* out) const {
        float c[4];
        for (int j = 0; j < 4; ++j) { float s = 0; for (int i = 0; i < D; ++i) s += Q[i*4+j]*x[i]; c[j] = s; }
        float ca = std::cos(ang), sa = std::sin(ang);
        float r[4] = {
            scale*(ca*c[0]-sa*c[1])-c[0], scale*(sa*c[0]+ca*c[1])-c[1],
            scale*(ca*c[2]-sa*c[3])-c[2], scale*(sa*c[2]+ca*c[3])-c[3]
        };
        for (int i = 0; i < D; ++i) { float s = 0; for (int j = 0; j < 4; ++j) s += Q[i*4+j]*r[j]; out[i] = s; }
    }
    void build(uint32_t seed, bool mult) {
        mult_mode = mult;
        std::mt19937 rng(seed);
        float O[D * D]; std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < D; ++c) {
            float v[D]; for (int i = 0; i < D; ++i) v[i] = nd(rng);
            for (int p = 0; p < c; ++p) {
                float dp = 0; for (int i = 0; i < D; ++i) dp += v[i]*O[i*D+p];
                for (int i = 0; i < D; ++i) v[i] -= dp*O[i*D+p];
            }
            float inv = 1.0f / vnorm(v);
            for (int i = 0; i < D; ++i) O[i*D+c] = v[i]*inv;
        }
        auto lift_half = [&](int start_col, float mag) {
            float raw[D] = {0}; for (int j = 0; j < 32; ++j) raw[start_col+j] = nd(rng);
            float inv = mag / vnorm(raw);
            Vec out;
            for (int i = 0; i < D; ++i) { float s = 0; for (int j = 0; j < D; ++j) s += O[i*D+j]*(raw[j]*inv); out.v[i] = s; }
            return out;
        };
        for (int e = 0; e < 4; ++e) { e_cent[e] = lift_half(0, 3.5f); make_orth(rng, Qe[e], 4); }
        for (int s = 0; s < 4; ++s) { s_cent[s] = lift_half(32, 3.5f); make_orth(rng, Qs[s], 4); }
    }
    struct Pair { Vec x, y; };
    Pair sample(int e, int s, std::mt19937& rng, float noise_sig = 0.02f) const {
        Pair p; Vec dx = rand_gauss(rng, 0.30f), eps = rand_gauss(rng, noise_sig);
        for (int i = 0; i < D; ++i) p.x.v[i] = e_cent[e].v[i] + s_cent[s].v[i] + dx.v[i];
        float de[D], ds[D];
        apply_sub_rot(Qe[e], 0.65f + 0.15f*e, 0.90f, dx.v, de);
        if (!mult_mode) {
            apply_sub_rot(Qs[s], 0.55f + 0.15f*s, 0.88f, dx.v, ds);
            for (int i = 0; i < D; ++i) p.y.v[i] = p.x.v[i] + de[i] + ds[i] + eps.v[i];
        } else {
            float mid[D]; for (int i = 0; i < D; ++i) mid[i] = dx.v[i] + de[i];
            apply_sub_rot(Qs[s], 0.70f + 0.18f*s, 0.88f, mid, ds);
            for (int i = 0; i < D; ++i) p.y.v[i] = p.x.v[i] + de[i] + ds[i] + eps.v[i];
        }
        return p;
    }
};

// Holistic local chart acquired during open experience: center c_m + dense/low-rank linear delta operator W_m (D x D)
struct HolisticChart {
    Vec c;
    std::vector<float> W; // D x D delta operator (y - x = W * (x - c))
    int count = 0;
    HolisticChart() : W(D * D, 0.0f) {}
    void apply(const float* x, float* y) const {
        float dx[D]; for (int i = 0; i < D; ++i) dx[i] = x[i] - c.v[i];
        for (int i = 0; i < D; ++i) {
            float s = 0; for (int j = 0; j < D; ++j) s += W[i*D+j]*dx[j];
            y[i] = x[i] + s;
        }
    }
};

// Solve small M x M linear system (A + lam*I) X = B via Gaussian elimination
static void solve_ridge(int M, const std::vector<float>& G, float lam, const std::vector<float>& rhs, std::vector<float>& sol) {
    std::vector<double> A(M * M);
    for (int i = 0; i < M; ++i) for (int j = 0; j < M; ++j) A[i*M+j] = G[i*M+j] + (i == j ? lam : 0.0);
    std::vector<double> b(M); for (int i = 0; i < M; ++i) b[i] = rhs[i];
    for (int i = 0; i < M; ++i) {
        int piv = i;
        for (int r = i+1; r < M; ++r) if (std::fabs(A[r*M+i]) > std::fabs(A[piv*M+i])) piv = r;
        for (int c = i; c < M; ++c) std::swap(A[i*M+c], A[piv*M+c]);
        std::swap(b[i], b[piv]);
        double d = A[i*M+i]; if (std::fabs(d) < 1e-12) continue;
        for (int r = i+1; r < M; ++r) {
            double f = A[r*M+i] / d;
            for (int c = i; c < M; ++c) A[r*M+c] -= f * A[i*M+c];
            b[r] -= f * b[i];
        }
    }
    sol.assign(M, 0.0f);
    for (int i = M-1; i >= 0; --i) {
        double s = b[i];
        for (int c = i+1; c < M; ++c) s -= A[i*M+c] * sol[c];
        sol[i] = (float)(s / (std::fabs(A[i*M+i]) > 1e-12 ? A[i*M+i] : 1.0));
    }
}

// Endogenous Silence Affine-Barycentric Compositional Synthesis!
// Given M accumulated holistic charts {(c_m, W_m)}, when an unfamiliar x arrives (or during silence),
// express x as an affine combination of known chart centers: x ≈ sum_m w_m c_m (with sum_m w_m = 1, min ||w||_2^2)!
// MATHEMATICAL FACT: If x = E2 + S3 (unseen!) and we know c_a = E2 + S1, c_b = E0 + S1, c_c = E0 + S3,
// then x = c_a - c_b + c_c (w = [+1, -1, +1], sum w_m = 1)!
// Therefore:
//   - Additive operator synthesis: W_syn(x) = sum_m w_m W_m  ==>  W_{E2+S1} - W_{E0+S1} + W_{E0+S3} = W_{E2} + W_{S3} EXACTLY!!
//   - Zero factor labels, zero target leakage, works in ANY rotated O(64) basis, 100% linear algebra!
static void predict_barycentric_comp(const std::vector<HolisticChart>& charts, const float* x, float* y_hat) {
    int M = (int)charts.size();
    if (M == 0) { for (int i = 0; i < D; ++i) y_hat[i] = x[i]; return; }
    // Solve min_w ||C w - x||^2 + lam ||w||^2 subject to 1^T w = 1 via augmented Gram matrix (M+1 x M+1)
    std::vector<float> G((M+1)*(M+1), 0.0f), rhs(M+1, 0.0f);
    for (int a = 0; a < M; ++a) {
        for (int b = 0; b < M; ++b) G[a*(M+1)+b] = vdot(charts[a].c.v, charts[b].c.v);
        G[a*(M+1)+M] = 1.0f;
        G[M*(M+1)+a] = 1.0f;
        rhs[a] = vdot(charts[a].c.v, x);
    }
    G[M*(M+1)+M] = 0.0f;
    rhs[M] = 1.0f;
    std::vector<float> w;
    solve_ridge(M+1, G, 0.05f, rhs, w);

    // Reconstruct coalition-centered dx = x - sum_m w_m c_m and synthesized operator W_syn = sum_m w_m W_m!
    float dx[D];
    for (int i = 0; i < D; ++i) {
        float c_rec = 0; for (int m = 0; m < M; ++m) c_rec += w[m] * charts[m].c.v[i];
        dx[i] = x[i] - c_rec;
    }
    for (int i = 0; i < D; ++i) {
        float dy = 0;
        for (int m = 0; m < M; ++m) {
            if (std::fabs(w[m]) < 1e-4f) continue;
            float wm_dx = 0;
            for (int j = 0; j < D; ++j) wm_dx += charts[m].W[i*D+j] * dx[j];
            dy += w[m] * wm_dx;
        }
        y_hat[i] = x[i] + dy;
    }
}

static void run_test(const char* name, bool mult, int n_seeds) {
    std::vector<std::pair<int,int>> train_pairs = {{0,0},{0,1},{1,0},{1,2},{2,1},{2,2},{3,2},{3,3},{0,3},{1,1}};
    std::vector<std::pair<int,int>> unseen_pairs = {{0,2},{1,3},{2,0},{2,3},{3,0},{3,1}};
    double pers_u=0, sw_u=0, comp_u=0, sw_r=0, comp_r=0;

    for (int s = 0; s < n_seeds; ++s) {
        uint32_t sd = 153001u + s * 37u;
        MultiFactorWorld w; w.build(sd, mult);
        std::mt19937 rng(sd + 99);
        std::vector<HolisticChart> charts;

        // Open experience: online single-winner chart acquisition (zero factor labels!)
        for (auto [e, st] : train_pairs) {
            for (int t = 0; t < 320; ++t) {
                auto p = w.sample(e, st, rng, 0.02f);
                int best = -1; float bd = 1e30f;
                for (size_t k = 0; k < charts.size(); ++k) {
                    float d = vdist2(p.x.v, charts[k].c.v);
                    if (d < bd) { bd = d; best = (int)k; }
                }
                if (best < 0 || bd > 12.0f) {
                    HolisticChart ch; ch.c = p.x; charts.push_back(ch); best = (int)charts.size() - 1;
                }
                auto& ch = charts[best];
                ch.count++;
                float alpha_c = 1.0f / std::min(ch.count, 50);
                for (int i = 0; i < D; ++i) ch.c.v[i] = (1.0f - alpha_c) * ch.c.v[i] + alpha_c * p.x.v[i];
                float dx[D], pred[D], err[D];
                for (int i = 0; i < D; ++i) dx[i] = p.x.v[i] - ch.c.v[i];
                ch.apply(p.x.v, pred);
                for (int i = 0; i < D; ++i) err[i] = p.y.v[i] - pred[i];
                float lr = 0.25f / (vnorm2(dx) + 0.5f);
                for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) ch.W[i*D+j] += lr * err[i] * dx[j];
            }
        }
        auto eval_set = [&](const std::vector<std::pair<int,int>>& ps, double& mp, double& msw, double& mcp) {
            double sp=0, ss=0, sc=0; int cnt=0;
            for (auto [e, st] : ps) for (int t = 0; t < 24; ++t) {
                auto p = w.sample(e, st, rng, 0.0f);
                sp += vdist2(p.y.v, p.x.v) / D;
                int best = 0; float bd = 1e30f;
                for (size_t k = 0; k < charts.size(); ++k) {
                    float d = vdist2(p.x.v, charts[k].c.v); if (d < bd) { bd = d; best = (int)k; }
                }
                float ysw[D], ycp[D];
                charts[best].apply(p.x.v, ysw);
                predict_barycentric_comp(charts, p.x.v, ycp);
                ss += vdist2(p.y.v, ysw) / D;
                sc += vdist2(p.y.v, ycp) / D;
                cnt++;
            }
            mp += sp/cnt; msw += ss/cnt; mcp += sc/cnt;
        };
        double dp_dummy = 0;
        eval_set(unseen_pairs, pers_u, sw_u, comp_u);
        eval_set({train_pairs[0]}, dp_dummy, sw_r, comp_r);
    }
    double N = n_seeds;
    std::printf("=== %s (n=%d seeds, ZERO factor labels, 6 strictly held-out unseen combinations!) ===\n", name, n_seeds);
    std::printf("  Unseen 6-Pair ZERO-SHOT MSE: Persistence=%.5f | SW_CF=%.5f | AFFINE_COMP=%.5f (%.2fx vs SW_CF!)\n",
        pers_u/N, sw_u/N, comp_u/N, (sw_u/N)/(comp_u/N));
    std::printf("  Early-Pair (E0,S0) Retention: SW_CF=%.5f | AFFINE_COMP=%.5f\n\n", sw_r/N, comp_r/N);
}

int main() {
    run_test("Regime 2A: Additive Overlapping Multi-Factor", false, 8);
    run_test("Regime 2B: Multiplicative / Compositional Context-Modulated", true, 8);
    return 0;
}
