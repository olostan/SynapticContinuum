// Campaign 16 — Track-A Lab 1: Unified Dual Woodbury Fiber Ridge vs. Strong Nonlinear Online MLP+Replay
// Tests:
//   (A) Real cached D=256 5-Era Prose (CONJ -> LIN -> HSTA -> HSTB -> SHUF) with BOTH cold-return
//       and warm-context return (separating parameter retention from routing recovery!).
//   (B) Non-commutative SO(3) operator convergence & exact dual composition T_B(T_A(x)) without D x D matrices!
//
// Honest scientific shootout: if OnlineMLPReplay beats DualWoodbury on real D=256 prose, we report it!

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct ProseEra {
    std::string name;
    int N = 0;
    int D = 0;
    std::vector<float> X;
    std::vector<float> Y;
};

static bool load_bin_mat(const std::string& path, int& N, int& D, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[2] = {0, 0};
    f.read(reinterpret_cast<char*>(hdr), 8);
    if (!f) return false;
    N = (int)hdr[0];
    D = (int)hdr[1];
    out.resize((size_t)N * D);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)out.size() * sizeof(float));
    return (bool)f;
}

static bool load_era(const std::string& name, const std::string& p_prev, const std::string& p_curr, ProseEra& era) {
    int n1, d1, n2, d2;
    if (!load_bin_mat(p_prev, n1, d1, era.X)) return false;
    if (!load_bin_mat(p_curr, n2, d2, era.Y)) return false;
    if (n1 != n2 || d1 != d2) return false;
    era.name = name;
    era.N = n1;
    era.D = d1;
    return true;
}

static float vdot(const float* a, const float* b, int D) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

static float vdist2(const float* a, const float* b, int D) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) { float d = a[i] - b[i]; s += d * d; }
    return s;
}

// ============================================================================
// 1. Dual Woodbury Fiber Ridge Chart (exact at ANY dimension D in O(N_anc^3)!)
//    Predicts: y_hat(x) = x + b_prior + sum_t (dot(x-c, x_t-c) + 1) * alpha_t
// ============================================================================
struct DualChart {
    int D = 0;
    int max_anc = 48;
    int anc_count = 0;
    int trunk_id = 0;
    float rho = 0.0f;
    std::vector<float> center;
    std::vector<float> anc_x; // [max_anc * D]
    std::vector<float> anc_y; // [max_anc * D]
    std::vector<float> alpha; // [max_anc * D]
    bool dirty = true;

    void init(int dim, const float* c0, int tr) {
        D = dim;
        trunk_id = tr;
        center.assign(c0, c0 + D);
        anc_x.assign((size_t)max_anc * D, 0.0f);
        anc_y.assign((size_t)max_anc * D, 0.0f);
        alpha.assign((size_t)max_anc * D, 0.0f);
        anc_count = 0;
        rho = 0.0f;
        dirty = true;
    }

    void add_anchor(const float* x, const float* y) {
        int slot = anc_count % max_anc;
        std::memcpy(anc_x.data() + (size_t)slot * D, x, (size_t)D * sizeof(float));
        std::memcpy(anc_y.data() + (size_t)slot * D, y, (size_t)D * sizeof(float));
        anc_count++;
        rho += 1.0f;
        float lr_c = 1.0f / std::min(rho, 48.0f);
        for (int i = 0; i < D; ++i) center[i] += lr_c * (x[i] - center[i]);
        dirty = true;
    }

    // Solve (K + lam * I) * alpha = R_prior in O(n^3) where n <= 48!
    void solve_dual(float lam, const float* prior_b, const float* prior_W_flat = nullptr) {
        int n = std::min(anc_count, max_anc);
        if (n <= 0) { dirty = false; return; }
        std::vector<double> K((size_t)n * n, 0.0);
        std::vector<double> R((size_t)n * D, 0.0);

        for (int s = 0; s < n; ++s) {
            const float* xs = anc_x.data() + (size_t)s * D;
            const float* ys = anc_y.data() + (size_t)s * D;
            for (int t = s; t < n; ++t) {
                const float* xt = anc_x.data() + (size_t)t * D;
                double dot = 0.0;
                for (int i = 0; i < D; ++i) dot += (double)(xs[i] - center[i]) * (double)(xt[i] - center[i]);
                double kval = dot + 1.0;
                K[(size_t)s * n + t] = kval;
                K[(size_t)t * n + s] = kval;
            }
            K[(size_t)s * n + s] += (double)lam;
            for (int i = 0; i < D; ++i) {
                double pred_p = (double)xs[i] + (prior_b ? (double)prior_b[i] : 0.0);
                if (prior_W_flat) {
                    const float* Wi = prior_W_flat + (size_t)i * D;
                    double wx = 0.0;
                    for (int j = 0; j < D; ++j) wx += (double)Wi[j] * (double)(xs[j] - center[j]);
                    pred_p += wx;
                }
                R[(size_t)s * D + i] = (double)ys[i] - pred_p;
            }
        }
        // Gauss-Jordan on small n x n matrix (n <= 48!)
        for (int i = 0; i < n; ++i) {
            int piv = i;
            for (int r = i + 1; r < n; ++r)
                if (std::fabs(K[(size_t)r * n + i]) > std::fabs(K[(size_t)piv * n + i])) piv = r;
            if (piv != i) {
                for (int j = i; j < n; ++j) std::swap(K[(size_t)i * n + j], K[(size_t)piv * n + j]);
                for (int d = 0; d < D; ++d) std::swap(R[(size_t)i * D + d], R[(size_t)piv * D + d]);
            }
            double pv = K[(size_t)i * n + i];
            if (std::fabs(pv) < 1e-12) continue;
            for (int j = i; j < n; ++j) K[(size_t)i * n + j] /= pv;
            for (int d = 0; d < D; ++d) R[(size_t)i * D + d] /= pv;
            for (int r = 0; r < n; ++r) {
                if (r == i) continue;
                double f = K[(size_t)r * n + i];
                for (int j = i; j < n; ++j) K[(size_t)r * n + j] -= f * K[(size_t)i * n + j];
                for (int d = 0; d < D; ++d) R[(size_t)r * D + d] -= f * R[(size_t)i * D + d];
            }
        }
        for (int s = 0; s < n; ++s)
            for (int d = 0; d < D; ++d)
                alpha[(size_t)s * D + d] = (float)R[(size_t)s * D + d];
        dirty = false;
    }

    void predict(const float* x, float* y_out, const float* prior_b = nullptr, const float* prior_W_flat = nullptr) const {
        for (int i = 0; i < D; ++i) {
            float v = x[i] + (prior_b ? prior_b[i] : 0.0f);
            if (prior_W_flat) {
                const float* Wi = prior_W_flat + (size_t)i * D;
                float wx = 0.0f;
                for (int j = 0; j < D; ++j) wx += Wi[j] * (x[j] - center[j]);
                v += wx;
            }
            y_out[i] = v;
        }
        int n = std::min(anc_count, max_anc);
        for (int s = 0; s < n; ++s) {
            const float* xs = anc_x.data() + (size_t)s * D;
            float dot = 0.0f;
            for (int i = 0; i < D; ++i) dot += (x[i] - center[i]) * (xs[i] - center[i]);
            float k = dot + 1.0f;
            const float* as = alpha.data() + (size_t)s * D;
            for (int i = 0; i < D; ++i) y_out[i] += k * as[i];
        }
    }
};

// ============================================================================
// 2. Regional Trunk + Dual Woodbury System (Unified C16 Candidate)
// ============================================================================
struct RegionalTrunk {
    int D = 0;
    float rho = 0.0f;
    float kappa = 0.0f;
    float err_ema = 0.35f;
    float log_post = 0.0f;
    std::vector<float> b;
    std::vector<float> W; // [D * D] residual linear map (delta_y = W*(x) + b)
    void init(int dim) {
        D = dim;
        b.assign(D, 0.0f);
        W.assign((size_t)D * D, 0.0f);
        rho = 0.0f; kappa = 0.0f; err_ema = 0.35f; log_post = 0.0f;
    }
    void predict(const float* x, float* y) const {
        for (int i = 0; i < D; ++i) {
            float s = x[i] + b[i];
            const float* Wi = W.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) s += Wi[j] * x[j];
            y[i] = s;
        }
    }
    void update(const float* x, const float* y, float lr) {
        std::vector<float> yp(D);
        predict(x, yp.data());
        float eff = lr * (1.0f - kappa);
        float xn2 = vdot(x, x, D) + 1.0f;
        float step = eff / xn2;
        for (int i = 0; i < D; ++i) {
            float err = y[i] - yp[i];
            b[i] += step * err;
            float* Wi = W.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) Wi[j] += step * err * x[j];
        }
        rho += 1.0f;
        if (rho > 110.0f) kappa = std::min(0.97f, kappa + 0.03f);
    }
};

struct ContinuumDualField {
    int D = 0;
    bool use_trunks = true;
    float lam = 1.2f;
    std::vector<RegionalTrunk> trunks;
    std::vector<DualChart> charts;
    int mismatch_streak = 0;

    void init(int dim, bool trunks_on, float ridge_lam) {
        D = dim; use_trunks = trunks_on; lam = ridge_lam;
        trunks.clear(); charts.clear(); mismatch_streak = 0;
        RegionalTrunk t0; t0.init(D);
        trunks.push_back(std::move(t0));
    }

    void reset_posterior() {
        for (auto& t : trunks) t.log_post = 0.0f;
    }

    int best_trunk() const {
        int bp = 0;
        for (int p = 1; p < (int)trunks.size(); ++p)
            if (trunks[p].log_post > trunks[bp].log_post) bp = p;
        return bp;
    }

    void predict(const float* x, float* y_out) {
        int bp = use_trunks ? best_trunk() : 0;
        // Find best chart in bp (or globally if no chart in bp)
        int best_c = -1;
        float best_score = 1e30f;
        for (int c = 0; c < (int)charts.size(); ++c) {
            if (use_trunks && charts[c].trunk_id != bp) continue;
            float d2 = vdist2(x, charts[c].center.data(), D);
            float sc = d2 - 0.01f * std::min(charts[c].rho, 20.0f);
            if (sc < best_score) { best_score = sc; best_c = c; }
        }
        if (best_c >= 0 && best_score < 1.2f) {
            if (charts[best_c].dirty) {
                if (use_trunks) charts[best_c].solve_dual(lam, trunks[bp].b.data(), trunks[bp].W.data());
                else charts[best_c].solve_dual(lam, nullptr, nullptr);
            }
            if (use_trunks) charts[best_c].predict(x, y_out, trunks[bp].b.data(), trunks[bp].W.data());
            else charts[best_c].predict(x, y_out, nullptr, nullptr);
        } else {
            trunks[bp].predict(x, y_out);
        }
    }

    void observe(const float* x, const float* y) {
        // 1. Update causal Bayesian streaming posterior over trunks
        std::vector<float> yp(D);
        float max_lp = -1e30f;
        int bp = best_trunk();
        float bp_err = 0.0f;
        for (int p = 0; p < (int)trunks.size(); ++p) {
            trunks[p].predict(x, yp.data());
            float err2 = vdist2(y, yp.data(), D);
            if (p == bp) bp_err = err2;
            trunks[p].log_post = 0.88f * trunks[p].log_post - 2.5f * err2;
            if (trunks[p].log_post > max_lp) max_lp = trunks[p].log_post;
        }
        for (auto& t : trunks) t.log_post -= max_lp;
        bp = best_trunk();

        // 2. Covariant regional mitosis if mature trunk faces sustained dynamical mismatch
        if (use_trunks && trunks.size() < 12 && trunks[bp].kappa > 0.85f && bp_err > 1.30f * trunks[bp].err_ema) {
            mismatch_streak++;
            if (mismatch_streak >= 6) {
                RegionalTrunk child = trunks[bp];
                child.rho = 0.0f;
                child.kappa = 0.0f;
                child.err_ema = bp_err;
                child.log_post = 0.5f;
                trunks.push_back(std::move(child));
                bp = (int)trunks.size() - 1;
                mismatch_streak = 0;
            }
        } else {
            mismatch_streak = std::max(0, mismatch_streak - 1);
            trunks[bp].err_ema = 0.94f * trunks[bp].err_ema + 0.06f * bp_err;
        }

        // 3. Update active trunk
        trunks[bp].update(x, y, 0.22f);

        // 4. Route to nearest local chart in trunk bp or spawn new chart
        int best_c = -1;
        float best_d2 = 1e30f;
        for (int c = 0; c < (int)charts.size(); ++c) {
            if (use_trunks && charts[c].trunk_id != bp) continue;
            float d2 = vdist2(x, charts[c].center.data(), D);
            if (d2 < best_d2) { best_d2 = d2; best_c = c; }
        }
        if (best_c < 0 || (best_d2 > 0.95f && (int)charts.size() < 64)) {
            DualChart nc;
            nc.init(D, x, bp);
            nc.add_anchor(x, y);
            charts.push_back(std::move(nc));
        } else {
            charts[best_c].add_anchor(x, y);
        }
    }
};

// ============================================================================
// 3. Strong Nonlinear Competitor: Regularized 2-Layer Residual MLP + Surprise-Gated Replay
//    y_hat = x + W2 * tanh(W1 * x + b1) + b2, with reservoir replay buffer!
// ============================================================================
struct OnlineMLPReplay {
    int D = 0, H = 96;
    std::vector<float> W1, b1, W2, b2;
    std::vector<std::vector<float>> rep_x, rep_y;
    std::vector<float> rep_surp;
    int max_rep = 256;
    std::mt19937 rng;

    void init(int dim, int hid, uint32_t seed) {
        D = dim; H = hid;
        rng.seed(seed);
        std::normal_distribution<float> nd1(0.0f, 1.0f / std::sqrt((float)D));
        std::normal_distribution<float> nd2(0.0f, 0.1f / std::sqrt((float)H));
        W1.resize((size_t)H * D); b1.assign(H, 0.0f);
        W2.resize((size_t)D * H); b2.assign(D, 0.0f);
        for (float& v : W1) v = nd1(rng);
        for (float& v : W2) v = nd2(rng);
        rep_x.clear(); rep_y.clear(); rep_surp.clear();
    }

    void predict(const float* x, float* y_out, std::vector<float>* h_save = nullptr) const {
        std::vector<float> h(H);
        for (int i = 0; i < H; ++i) {
            float s = b1[i];
            const float* w = W1.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) s += w[j] * x[j];
            h[i] = std::tanh(s);
        }
        for (int i = 0; i < D; ++i) {
            float s = x[i] + b2[i];
            const float* w = W2.data() + (size_t)i * H;
            for (int j = 0; j < H; ++j) s += w[j] * h[j];
            y_out[i] = s;
        }
        if (h_save) *h_save = std::move(h);
    }

    void sgd_step(const float* x, const float* y, float lr, float wd) {
        std::vector<float> yp(D), h(H);
        predict(x, yp.data(), &h);
        std::vector<float> dy(D), dh(H, 0.0f);
        for (int i = 0; i < D; ++i) dy[i] = y[i] - yp[i];
        for (int i = 0; i < D; ++i) {
            b2[i] += lr * (dy[i] - wd * b2[i]);
            float* w = W2.data() + (size_t)i * H;
            for (int j = 0; j < H; ++j) {
                dh[j] += dy[i] * w[j];
                w[j] += lr * (dy[i] * h[j] - wd * w[j]);
            }
        }
        for (int i = 0; i < H; ++i) {
            float dpre = dh[i] * (1.0f - h[i] * h[i]);
            b1[i] += lr * (dpre - wd * b1[i]);
            float* w = W1.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) w[j] += lr * (dpre * x[j] - wd * w[j]);
        }
    }

    void observe(const float* x, const float* y, int replay_steps = 4) {
        std::vector<float> yp(D);
        predict(x, yp.data());
        float err2 = vdist2(y, yp.data(), D);
        sgd_step(x, y, 0.035f, 1e-3f);
        // Surprise-gated reservoir insert
        if ((int)rep_x.size() < max_rep) {
            rep_x.emplace_back(x, x + D);
            rep_y.emplace_back(y, y + D);
            rep_surp.push_back(err2);
        } else {
            // Replace lowest-surprise or random slot with prob 0.35
            int idx = (int)(rng() % max_rep);
            if (err2 > rep_surp[idx] || (rng() % 100) < 15) {
                rep_x[idx].assign(x, x + D);
                rep_y[idx].assign(y, y + D);
                rep_surp[idx] = err2;
            }
        }
        // Experience replay
        for (int r = 0; r < replay_steps && !rep_x.empty(); ++r) {
            int idx = (int)(rng() % rep_x.size());
            sgd_step(rep_x[idx].data(), rep_y[idx].data(), 0.015f, 1e-3f);
        }
    }
};

// ============================================================================
// Part B: Non-Commutative SO(3) Composition Test via Dual Woodbury (no D x D matrix!)
// ============================================================================
static void make_block_rot(int D, int plane0, float theta, std::vector<float>& R) {
    R.assign((size_t)D * D, 0.0f);
    for (int i = 0; i < D; ++i) R[(size_t)i * D + i] = 1.0f;
    float c = std::cos(theta), s = std::sin(theta);
    R[(size_t)plane0 * D + plane0] = c;
    R[(size_t)plane0 * D + (plane0 + 1)] = -s;
    R[(size_t)(plane0 + 1) * D + plane0] = s;
    R[(size_t)(plane0 + 1) * D + (plane0 + 1)] = c;
}

static void apply_mat(const std::vector<float>& M, const float* x, float* y, int D) {
    for (int i = 0; i < D; ++i) {
        float s = 0.0f;
        for (int j = 0; j < D; ++j) s += M[(size_t)i * D + j] * x[j];
        y[i] = s;
    }
}

static void run_so3_dual_test() {
    printf("\n=== PART B: Non-Commutative SO(3) Composition via Dual Woodbury (D=64, zero D x D matrices!) ===\n");
    const int D = 64;
    const int seeds = 16;
    double sum_persist = 0, sum_local_only = 0, sum_comp_ba = 0, sum_wrong_ab = 0;
    int wins_order = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int sd = 0; sd < seeds; ++sd) {
        std::mt19937 rng(160100 + sd);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::normal_distribution<float> eps(0.0f, 0.01f);

        // Non-commuting 3D rotations on shared planes (0,1) and (1,2), plus (3,4)&(4,5), (6,7)&(7,8)
        std::vector<float> Ra(D * D, 0.0f), Rb(D * D, 0.0f);
        for (int i = 0; i < D; ++i) { Ra[i * D + i] = 1.0f; Rb[i * D + i] = 1.0f; }
        for (int b = 0; b < 3; ++b) {
            int p = b * 3;
            float ca = std::cos(0.9f), sa = std::sin(0.9f);
            Ra[p * D + p] = ca; Ra[p * D + p + 1] = -sa; Ra[(p + 1) * D + p] = sa; Ra[(p + 1) * D + p + 1] = ca;
            float cb = std::cos(0.85f), sb = std::sin(0.85f);
            Rb[(p + 1) * D + p + 1] = cb; Rb[(p + 1) * D + p + 2] = -sb; Rb[(p + 2) * D + p + 1] = sb; Rb[(p + 2) * D + p + 2] = cb;
        }

        std::vector<float> zero_c(D, 0.0f);
        DualChart chA, chB, chD;
        chA.init(D, zero_c.data(), 0);
        chB.init(D, zero_c.data(), 0);
        chD.init(D, zero_c.data(), 0);

        // 48 observations of A and B (enough to span rotated planes in D=64 via dual kernel!)
        std::vector<float> x(D), y(D), tmp(D);
        for (int t = 0; t < 48; ++t) {
            for (int i = 0; i < D; ++i) x[i] = nd(rng);
            apply_mat(Ra, x.data(), y.data(), D);
            for (int i = 0; i < D; ++i) y[i] += eps(rng);
            chA.add_anchor(x.data(), y.data());

            for (int i = 0; i < D; ++i) x[i] = nd(rng);
            apply_mat(Rb, x.data(), y.data(), D);
            for (int i = 0; i < D; ++i) y[i] += eps(rng);
            chB.add_anchor(x.data(), y.data());
        }
        // Only 6 observations of composed D = R_B o R_A (sparse!)
        for (int t = 0; t < 6; ++t) {
            for (int i = 0; i < D; ++i) x[i] = nd(rng);
            apply_mat(Ra, x.data(), tmp.data(), D);
            apply_mat(Rb, tmp.data(), y.data(), D);
            for (int i = 0; i < D; ++i) y[i] += eps(rng);
            chD.add_anchor(x.data(), y.data());
        }
        chA.solve_dual(0.05f, nullptr);
        chB.solve_dual(0.05f, nullptr);
        chD.solve_dual(0.05f, nullptr);

        // Evaluate on 40 held-out queries of D = R_B o R_A
        double e_pers = 0, e_loc = 0, e_ba = 0, e_ab = 0;
        std::vector<float> y_loc(D), y_ba(D), y_ab(D), mid(D);
        for (int q = 0; q < 40; ++q) {
            for (int i = 0; i < D; ++i) x[i] = nd(rng);
            apply_mat(Ra, x.data(), tmp.data(), D);
            apply_mat(Rb, tmp.data(), y.data(), D);

            chD.predict(x.data(), y_loc.data());
            // Exact Dual Composition: T_B(T_A(x)) — ZERO D x D matrix multiply!
            chA.predict(x.data(), mid.data());
            chB.predict(mid.data(), y_ba.data());
            // Wrong order: T_A(T_B(x))
            chB.predict(x.data(), mid.data());
            chA.predict(mid.data(), y_ab.data());

            e_pers += vdist2(x.data(), y.data(), D) / 40.0;
            e_loc  += vdist2(y_loc.data(), y.data(), D) / 40.0;
            e_ba   += vdist2(y_ba.data(), y.data(), D) / 40.0;
            e_ab   += vdist2(y_ab.data(), y.data(), D) / 40.0;
        }
        sum_persist += e_pers / seeds;
        sum_local_only += e_loc / seeds;
        sum_comp_ba += e_ba / seeds;
        sum_wrong_ab += e_ab / seeds;
        if (e_ba < e_loc * 0.75 && e_ba < e_ab * 0.65) wins_order++;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("  D=64 SO(3) (n=16 seeds, %.1f ms total):\n", ms);
    printf("    Persistence:      %.5f\n", sum_persist);
    printf("    Local-6-obs Dual: %.5f\n", sum_local_only);
    printf("    Dual T_B(T_A(x)): %.5f  (%.2fx better than local!)\n", sum_comp_ba, sum_local_only / std::max(1e-9, sum_comp_ba));
    printf("    Wrong T_A(T_B(x)):%.5f  (order-sensitive margin: %.2fx)\n", sum_wrong_ab, sum_wrong_ab / std::max(1e-9, sum_comp_ba));
    printf("    Order-sensitive wins: %d / %d\n", wins_order, seeds);
}

int main() {
    printf("=== Campaign 16 Track-A Lab 1: Dual Woodbury Fiber Ridge vs. OnlineMLPReplay ===\n");
    std::vector<ProseEra> eras(5);
    bool ok = true;
    ok &= load_era("CONJ", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_prev.bin",
                   "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_curr.bin", eras[0]);
    ok &= load_era("LIN",  "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_prev.bin",
                   "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_curr.bin", eras[1]);
    ok &= load_era("HSTA", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_prev.bin",
                   "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_curr.bin", eras[2]);
    ok &= load_era("HSTB", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_prev.bin",
                   "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_curr.bin", eras[3]);
    ok &= load_era("SHUF", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_prev.bin",
                   "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_curr.bin", eras[4]);
    if (!ok) {
        fprintf(stderr, "Failed to load cached D=256 prose eras!\n");
        return 1;
    }

    const int D = eras[0].D;
    const int n_train = 180, n_eval = 60;

    ContinuumDualField m_dual_reg, m_dual_global, m_flat_dual;
    m_dual_reg.init(D, true, 1.5f);
    m_dual_global.init(D, false, 1.5f); // 1 global trunk + dual charts
    m_flat_dual.init(D, false, 1.5f);
    OnlineMLPReplay m_mlp;
    m_mlp.init(D, 96, 160101u);

    auto eval_era = [&](int e_idx, bool warm_ctx) {
        const auto& era = eras[e_idx];
        double e_pers = 0, e_reg = 0, e_glob = 0, e_mlp = 0;
        std::vector<float> yp(D);

        // Optional 5-step warm-context return (without learning!) to separate routing from retention
        if (warm_ctx) {
            for (int t = n_train - 5; t < n_train; ++t) {
                const float* x = era.X.data() + (size_t)t * D;
                const float* y = era.Y.data() + (size_t)t * D;
                float max_lp = -1e30f;
                for (auto& tr : m_dual_reg.trunks) {
                    tr.predict(x, yp.data());
                    tr.log_post = 0.88f * tr.log_post - 2.5f * vdist2(y, yp.data(), D);
                    if (tr.log_post > max_lp) max_lp = tr.log_post;
                }
                for (auto& tr : m_dual_reg.trunks) tr.log_post -= max_lp;
            }
        }
        for (int t = n_train; t < n_train + n_eval; ++t) {
            const float* x = era.X.data() + (size_t)t * D;
            const float* y = era.Y.data() + (size_t)t * D;
            e_pers += vdist2(x, y, D) / n_eval;
            m_dual_reg.predict(x, yp.data());    e_reg  += vdist2(yp.data(), y, D) / n_eval;
            m_dual_global.predict(x, yp.data()); e_glob += vdist2(yp.data(), y, D) / n_eval;
            m_mlp.predict(x, yp.data());         e_mlp  += vdist2(yp.data(), y, D) / n_eval;
        }
        return std::vector<double>{e_pers, e_reg, e_glob, e_mlp};
    };

    printf("\n=== PART A: Real Cached D=256 5-Era Prose Showdown ===\n");
    printf("%-18s | %8s | %12s | %12s | %12s\n", "Era", "Persist", "DualReg(Tr)", "DualGlobal", "OnlineMLP+Rep");
    std::vector<double> era1_imm;
    for (int e = 0; e < 5; ++e) {
        const auto& era = eras[e];
        for (int t = 0; t < n_train; ++t) {
            const float* x = era.X.data() + (size_t)t * D;
            const float* y = era.Y.data() + (size_t)t * D;
            m_dual_reg.observe(x, y);
            m_dual_global.observe(x, y);
            m_mlp.observe(x, y, 4);
        }
        auto sc = eval_era(e, false);
        if (e == 0) era1_imm = sc;
        printf("%-18s | %8.4f | %8.4f(%2zu) | %12.4f | %12.4f\n",
               era.name.c_str(), sc[0], sc[1], m_dual_reg.trunks.size(), sc[2], sc[3]);
    }

    // Era-1 Return: Cold posterior vs Warm 5-step context recovery (ZERO parameter updates!)
    m_dual_reg.reset_posterior();
    auto e1_cold = eval_era(0, false);
    m_dual_reg.reset_posterior();
    auto e1_warm = eval_era(0, true);
    printf("\n--- Era-1 (CONJ) Retention After Eras 2..5 (NO learning during return!) ---\n");
    printf("  Cold-Return (uniform post): DualReg=%.4f (%+.4f) | DualGlobal=%.4f (%+.4f) | MLP+Rep=%.4f (%+.4f)\n",
           e1_cold[1], e1_cold[1] - era1_imm[1],
           e1_cold[2], e1_cold[2] - era1_imm[2],
           e1_cold[3], e1_cold[3] - era1_imm[3]);
    printf("  Warm-5-Step (context ID):   DualReg=%.4f (%+.4f) | DualGlobal=%.4f (%+.4f) | MLP+Rep=%.4f (%+.4f)\n",
           e1_warm[1], e1_warm[1] - era1_imm[1],
           e1_warm[2], e1_warm[2] - era1_imm[2],
           e1_warm[3], e1_warm[3] - era1_imm[3]);

    run_so3_dual_test();
    return 0;
}
