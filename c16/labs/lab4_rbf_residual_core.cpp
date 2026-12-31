// Campaign 16 — Track-A Lab 4 (m5):
// Follow-up to Lab 3's honest falsification of Linear Residual-Core anchor retention!
// Tests whether a LOCALIZED RBF Dual Kernel K(x, x') = exp(-||x - x'||^2 / (2*sigma^2))
// combined with Residual-Core (24 recent + 24 high-residual core) rescues early rare exceptions
// inside a single fixed-budget chart (300 obs into N_ANC=48) — vs. FIFO and Linear Dual!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

static void solve_kernel(const std::vector<std::vector<float>>& ax,
                         const std::vector<std::vector<float>>& ay,
                         bool use_rbf, float rbf_gamma, float lam,
                         std::vector<std::vector<float>>& alpha) {
    int n = (int)ax.size();
    alpha.assign(n, std::vector<float>(D, 0.0f));
    if (n == 0) return;
    std::vector<double> K((size_t)n * n, 0.0), R((size_t)n * D, 0.0);
    for (int s = 0; s < n; ++s) {
        for (int t = s; t < n; ++t) {
            double kv = use_rbf
                ? std::exp(-(double)rbf_gamma * (double)vdist2(ax[s].data(), ax[t].data()))
                : ((double)vdot(ax[s].data(), ax[t].data()) + 1.0);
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

static void predict_kernel(const std::vector<std::vector<float>>& ax,
                           const std::vector<std::vector<float>>& alpha,
                           bool use_rbf, float rbf_gamma,
                           const std::vector<float>& x, std::vector<float>& y) {
    y = x;
    for (size_t s = 0; s < ax.size(); ++s) {
        float k = use_rbf
            ? std::exp(-rbf_gamma * vdist2(x.data(), ax[s].data()))
            : (vdot(x.data(), ax[s].data()) + 1.0f);
        for (int d = 0; d < D; ++d) y[d] += k * alpha[s][d];
    }
}

int main() {
    printf("=== Campaign 16 Lab 4 (m5): RBF Dual Kernel + Residual-Core Anchor Retention (n=16 seeds) ===\n");
    const int N_BUDGET = 48, seeds = 16;
    double lin_fifo_n = 0, lin_fifo_r = 0, lin_core_n = 0, lin_core_r = 0;
    double rbf_fifo_n = 0, rbf_fifo_r = 0, rbf_core_n = 0, rbf_core_r = 0;

    for (int sd = 0; sd < seeds; ++sd) {
        std::mt19937 rng(164000 + sd);
        std::normal_distribution<float> nd(0.0f, 0.25f), eps(0.0f, 0.01f);
        std::vector<float> u_norm, u_rare, x_rare_center;
        make_unit(rng, u_norm); make_unit(rng, u_rare); make_unit(rng, x_rare_center);
        for (int d = 0; d < D; ++d) x_rare_center[d] *= 1.4f;

        std::vector<std::vector<float>> fifo_x, fifo_y, core_x, core_y;
        std::vector<float> core_lev, mean_b(D, 0.0f);
        int n_seen = 0;

        auto gen_pt = [&](bool is_rare, std::vector<float>& x, std::vector<float>& y) {
            x.resize(D); y.resize(D);
            for (int d = 0; d < D; ++d) x[d] = (is_rare ? x_rare_center[d] : 0.0f) + nd(rng);
            float p = vdot(x.data(), is_rare ? x_rare_center.data() : u_norm.data());
            for (int d = 0; d < D; ++d)
                y[d] = x[d] + (is_rare ? (1.6f * u_rare[d] + 0.3f * p * u_rare[d]) : (0.8f * u_norm[d] + 0.3f * p * u_norm[d])) + eps(rng);
        };

        for (int t = 0; t < 300; ++t) {
            bool is_rare = (t >= 10 && t < 22);
            std::vector<float> x, y; gen_pt(is_rare, x, y);
            n_seen++;
            for (int d = 0; d < D; ++d) mean_b[d] += ((y[d] - x[d]) - mean_b[d]) / (float)n_seen;
            if ((int)fifo_x.size() < N_BUDGET) { fifo_x.push_back(x); fifo_y.push_back(y); }
            else { int slot = t % N_BUDGET; fifo_x[slot] = x; fifo_y[slot] = y; }
            float res2 = 0.0f;
            for (int d = 0; d < D; ++d) { float df = (y[d] - x[d]) - mean_b[d]; res2 += df * df; }
            if ((int)core_x.size() < N_BUDGET) {
                core_x.push_back(x); core_y.push_back(y); core_lev.push_back(res2);
            } else {
                int rs = t % 24; core_x[rs] = x; core_y[rs] = y; core_lev[rs] = res2;
                int mc = 24;
                for (int c = 25; c < N_BUDGET; ++c) if (core_lev[c] < core_lev[mc]) mc = c;
                if (res2 > core_lev[mc] * 1.15f) { core_x[mc] = x; core_y[mc] = y; core_lev[mc] = res2; }
            }
        }
        std::vector<std::vector<float>> a_lf, a_lc, a_rf, a_rc;
        solve_kernel(fifo_x, fifo_y, false, 0.0f, 0.1f, a_lf);
        solve_kernel(core_x, core_y, false, 0.0f, 0.1f, a_lc);
        solve_kernel(fifo_x, fifo_y, true,  0.35f, 0.05f, a_rf);
        solve_kernel(core_x, core_y, true,  0.35f, 0.05f, a_rc);

        for (int q = 0; q < 30; ++q) {
            std::vector<float> xn, yn, xr, yr, yp;
            gen_pt(false, xn, yn); gen_pt(true, xr, yr);
            predict_kernel(fifo_x, a_lf, false, 0.0f,  xn, yp); lin_fifo_n += vdist2(yp.data(), yn.data()) / (30.0 * seeds);
            predict_kernel(fifo_x, a_lf, false, 0.0f,  xr, yp); lin_fifo_r += vdist2(yp.data(), yr.data()) / (30.0 * seeds);
            predict_kernel(core_x, a_lc, false, 0.0f,  xn, yp); lin_core_n += vdist2(yp.data(), yn.data()) / (30.0 * seeds);
            predict_kernel(core_x, a_lc, false, 0.0f,  xr, yp); lin_core_r += vdist2(yp.data(), yr.data()) / (30.0 * seeds);
            predict_kernel(fifo_x, a_rf, true,  0.35f, xn, yp); rbf_fifo_n += vdist2(yp.data(), yn.data()) / (30.0 * seeds);
            predict_kernel(fifo_x, a_rf, true,  0.35f, xr, yp); rbf_fifo_r += vdist2(yp.data(), yr.data()) / (30.0 * seeds);
            predict_kernel(core_x, a_rc, true,  0.35f, xn, yp); rbf_core_n += vdist2(yp.data(), yn.data()) / (30.0 * seeds);
            predict_kernel(core_x, a_rc, true,  0.35f, xr, yp); rbf_core_r += vdist2(yp.data(), yr.data()) / (30.0 * seeds);
        }
    }
    printf("  Linear + FIFO (N=48):          Normal=%.4f | Early Rare=%.4f\n", lin_fifo_n, lin_fifo_r);
    printf("  Linear + Residual-Core (24+24):Normal=%.4f | Early Rare=%.4f (%.2fx)\n", lin_core_n, lin_core_r, lin_fifo_r / std::max(1e-9, lin_core_r));
    printf("  RBF    + FIFO (N=48):          Normal=%.4f | Early Rare=%.4f\n", rbf_fifo_n, rbf_fifo_r);
    printf("  RBF    + Residual-Core (24+24):Normal=%.4f | Early Rare=%.4f (%.2fx vs FIFO, %.2fx vs Linear!)\n",
           rbf_core_n, rbf_core_r, rbf_fifo_r / std::max(1e-9, rbf_core_r), lin_core_r / std::max(1e-9, rbf_core_r));
    return 0;
}
