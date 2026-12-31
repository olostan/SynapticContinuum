// Campaign 16 — Track-A Lab 3 (m5):
//   Part A: Competence-Preserving Memory Compression / Rare-Exception Anchor Retention
//           (FIFO Ring vs. Residual-Core High-Leverage Retention vs. Pure Summary Stats over 300 obs)
//   Part B: Honest Nonlinearity Failure Boundary of Debiased Sparse-OMP
//           (Cross-term quadratic interaction alpha * (s0 * s1) * g_cross + tanh saturation!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

constexpr int D = 32;

static float vdot(const float* a, const float* b) {
    float s = 0.0f; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static float vnorm2(const float* a) { return vdot(a, a); }
static float vdist2(const float* a, const float* b) {
    float s = 0.0f; for (int i = 0; i < D; ++i) { float d = a[i] - b[i]; s += d * d; } return s;
}
static void make_unit(std::mt19937& rng, std::vector<float>& v) {
    v.resize(D);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < D; ++i) v[i] = nd(rng);
    float n = std::sqrt(vnorm2(v.data()) + 1e-12f);
    for (int i = 0; i < D; ++i) v[i] /= n;
}

// Dual Woodbury solver on arbitrary anchor subset
static void solve_dual(const std::vector<std::vector<float>>& ax,
                       const std::vector<std::vector<float>>& ay,
                       float lam, std::vector<std::vector<float>>& alpha) {
    int n = (int)ax.size();
    alpha.assign(n, std::vector<float>(D, 0.0f));
    if (n == 0) return;
    std::vector<double> K((size_t)n * n, 0.0), R((size_t)n * D, 0.0);
    for (int s = 0; s < n; ++s) {
        for (int t = s; t < n; ++t) {
            double kv = (double)vdot(ax[s].data(), ax[t].data()) + 1.0;
            K[(size_t)s * n + t] = kv; K[(size_t)t * n + s] = kv;
        }
        K[(size_t)s * n + s] += (double)lam;
        for (int d = 0; d < D; ++d) R[(size_t)s * D + d] = (double)(ay[s][d] - ax[s][d]);
    }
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
        for (int d = 0; d < D; ++d) alpha[s][d] = (float)R[(size_t)s * D + d];
}

static void predict_dual(const std::vector<std::vector<float>>& ax,
                         const std::vector<std::vector<float>>& alpha,
                         const std::vector<float>& x, std::vector<float>& y) {
    y = x;
    for (size_t s = 0; s < ax.size(); ++s) {
        float k = vdot(x.data(), ax[s].data()) + 1.0f;
        for (int d = 0; d < D; ++d) y[d] += k * alpha[s][d];
    }
}

// Part A: Rare-Exception Anchor Retention over Long Horizon (300 obs into N_ANC=48 budget!)
static void run_part_a_compression() {
    printf("=== PART A: Competence-Preserving Anchor Retention (300 obs into N_ANC=48 budget, n=16 seeds) ===\n");
    const int N_BUDGET = 48;
    const int seeds = 16;
    double fifo_norm = 0, fifo_rare = 0;
    double core_norm = 0, core_rare = 0;
    double stat_norm = 0, stat_rare = 0;

    for (int sd = 0; sd < seeds; ++sd) {
        std::mt19937 rng(163000 + sd);
        std::normal_distribution<float> nd(0.0f, 0.25f), eps(0.0f, 0.01f);
        // Normal rule: linear map A; Rare exception rule (only seen at t=10..19 in a specific corner x_rare!): map B!
        std::vector<float> u_norm, u_rare, x_rare_center;
        make_unit(rng, u_norm); make_unit(rng, u_rare); make_unit(rng, x_rare_center);
        for (int d = 0; d < D; ++d) x_rare_center[d] *= 1.4f;

        std::vector<std::vector<float>> fifo_x, fifo_y;
        std::vector<std::vector<float>> core_x, core_y;
        std::vector<float> core_lev;
        std::vector<float> mean_b(D, 0.0f);
        int n_seen = 0;

        auto gen_pt = [&](bool is_rare, std::vector<float>& x, std::vector<float>& y) {
            x.resize(D); y.resize(D);
            for (int d = 0; d < D; ++d) x[d] = (is_rare ? x_rare_center[d] : 0.0f) + nd(rng);
            float p = vdot(x.data(), is_rare ? x_rare_center.data() : u_norm.data());
            for (int d = 0; d < D; ++d) {
                y[d] = x[d] + (is_rare ? (1.6f * u_rare[d] + 0.3f * p * u_rare[d]) : (0.8f * u_norm[d] + 0.3f * p * u_norm[d])) + eps(rng);
            }
        };

        for (int t = 0; t < 300; ++t) {
            bool is_rare = (t >= 10 && t < 22);
            std::vector<float> x, y;
            gen_pt(is_rare, x, y);
            n_seen++;
            for (int d = 0; d < D; ++d) mean_b[d] += ((y[d] - x[d]) - mean_b[d]) / (float)n_seen;

            // 1. FIFO Ring
            if ((int)fifo_x.size() < N_BUDGET) { fifo_x.push_back(x); fifo_y.push_back(y); }
            else { int slot = t % N_BUDGET; fifo_x[slot] = x; fifo_y[slot] = y; }

            // 2. Residual-Core Retention: keep half (24) recent FIFO + half (24) highest-residual/leverage core!
            float res2 = 0.0f;
            for (int d = 0; d < D; ++d) { float df = (y[d] - x[d]) - mean_b[d]; res2 += df * df; }
            if ((int)core_x.size() < N_BUDGET) {
                core_x.push_back(x); core_y.push_back(y); core_lev.push_back(res2);
            } else {
                // Slot 0..23 = recent ring; Slot 24..47 = protected high-residual core!
                int recent_slot = t % 24;
                core_x[recent_slot] = x; core_y[recent_slot] = y; core_lev[recent_slot] = res2;
                int min_core = 24;
                for (int c = 25; c < N_BUDGET; ++c) if (core_lev[c] < core_lev[min_core]) min_core = c;
                if (res2 > core_lev[min_core] * 1.15f) {
                    core_x[min_core] = x; core_y[min_core] = y; core_lev[min_core] = res2;
                }
            }
        }

        std::vector<std::vector<float>> a_fifo, a_core;
        solve_dual(fifo_x, fifo_y, 0.1f, a_fifo);
        solve_dual(core_x, core_y, 0.1f, a_core);

        for (int q = 0; q < 30; ++q) {
            std::vector<float> xn, yn, xr, yr, yp;
            gen_pt(false, xn, yn);
            gen_pt(true, xr, yr);

            predict_dual(fifo_x, a_fifo, xn, yp); fifo_norm += vdist2(yp.data(), yn.data()) / (30.0 * seeds);
            predict_dual(fifo_x, a_fifo, xr, yp); fifo_rare += vdist2(yp.data(), yr.data()) / (30.0 * seeds);
            predict_dual(core_x, a_core, xn, yp); core_norm += vdist2(yp.data(), yn.data()) / (30.0 * seeds);
            predict_dual(core_x, a_core, xr, yp); core_rare += vdist2(yp.data(), yr.data()) / (30.0 * seeds);
            std::vector<float> ys_n(D), ys_r(D);
            for (int d = 0; d < D; ++d) { ys_n[d] = xn[d] + mean_b[d]; ys_r[d] = xr[d] + mean_b[d]; }
            stat_norm += vdist2(ys_n.data(), yn.data()) / (30.0 * seeds);
            stat_rare += vdist2(ys_r.data(), yr.data()) / (30.0 * seeds);
        }
    }
    printf("  FIFO Ring (N=48):          Normal MSE=%.4f | Early Rare-Exception MSE=%.4f\n", fifo_norm, fifo_rare);
    printf("  Residual-Core (24+24=48):  Normal MSE=%.4f | Early Rare-Exception MSE=%.4f (%.2fx better!)\n",
           core_norm, core_rare, fifo_rare / std::max(1e-9, core_rare));
    printf("  Pure Summary Stats:        Normal MSE=%.4f | Early Rare-Exception MSE=%.4f\n", stat_norm, stat_rare);
}

// Part B: Honest Nonlinearity Failure Boundary of Debiased Sparse-OMP
static void run_part_b_nonlinearity() {
    printf("\n=== PART B: Honest Nonlinearity Failure Boundary of Debiased Sparse-OMP (n=16 seeds) ===\n");
    // Background = s0*g0 + s1*g1 + gamma * (s0*s1) * g_cross (multiplicative nonlinear interaction!) + buried 0.6*v_exc
    const float gammas[] = {0.0f, 0.15f, 0.30f, 0.50f, 0.80f};
    const int seeds = 16;

    for (float gamma : gammas) {
        int true_axis_hit = 0, cross_hijack = 0;
        double cos_exc = 0.0, cos_cross = 0.0;
        for (int sd = 0; sd < seeds; ++sd) {
            std::mt19937 rng(163500 + sd * 17 + (int)(gamma * 100));
            std::normal_distribution<float> eps(0.0f, 0.03f);
            std::vector<float> g0, g1, g_cross, v_exc;
            make_unit(rng, g0); make_unit(rng, g1); make_unit(rng, g_cross); make_unit(rng, v_exc);

            // Generate 48 anchors
            std::vector<std::vector<float>> E(48, std::vector<float>(D, 0.0f));
            for (int t = 0; t < 48; ++t) {
                float s0 = (t & 1) ? 2.0f : -2.0f;
                float s1 = (t & 2) ? 1.8f : -1.8f;
                float se = (t & 4) ? 0.60f : -0.60f;
                for (int d = 0; d < D; ++d)
                    E[t][d] = s0 * g0[d] + s1 * g1[d] + gamma * (s0 * s1 * 0.25f) * g_cross[d] + se * v_exc[d] + eps(rng);
            }
            // Debiased OMP removes linear g0 and g1 cleanly -> what remains is gamma*(s0*s1/4)*g_cross + se*v_exc!
            for (int t = 0; t < 48; ++t) {
                float p0 = vdot(E[t].data(), g0.data());
                float p1 = vdot(E[t].data(), g1.data());
                for (int d = 0; d < D; ++d) E[t][d] -= p0 * g0[d] + p1 * g1[d];
            }
            // Top PC on first half
            std::vector<float> u(D, 0.0f); u[0] = 1.0f;
            for (int it = 0; it < 20; ++it) {
                std::vector<float> w(D, 0.0f);
                for (int t = 0; t < 24; ++t) {
                    float p = vdot(E[t].data(), u.data());
                    for (int d = 0; d < D; ++d) w[d] += p * E[t][d];
                }
                float n = std::sqrt(vnorm2(w.data()) + 1e-12f);
                for (int d = 0; d < D; ++d) u[d] = w[d] / n;
            }
            float ce = std::fabs(vdot(u.data(), v_exc.data()));
            float cc = std::fabs(vdot(u.data(), g_cross.data()));
            cos_exc += ce / seeds;
            cos_cross += cc / seeds;
            if (ce > 0.75f) true_axis_hit++;
            else if (cc > 0.75f) cross_hijack++;
        }
        printf("  cross_gamma=%.2f | Recovered v_exc: %2d/16 (|cos|=%.3f) | Exposed Nonlinear Cross-Term g_cross: %2d/16 (|cos|=%.3f)\n",
               gamma, true_axis_hit, cos_exc, cross_hijack, cos_cross);
    }
}

int main() {
    run_part_a_compression();
    run_part_b_nonlinearity();
    return 0;
}
