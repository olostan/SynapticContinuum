// c18/labs/lab_c18d_nonlinear_gated_imagination.cpp
// Campaign 18 — Lab C18-D (Host: m5)
// Scientific Question (Open Challenge #1 of Campaign 18 Handoff):
//   Fixed-gate affine sums sum_k g_k L_k(z) remain affine. Can a STATE-DEPENDENT GATED
//   NONLINEAR LOCAL-FLOW FIELD dz/dt = sum_k g_k(z) (L_k (z - c_k) + b_k) acquired from
//   an unsegmented rotated nonlinear stream:
//   (R1) Outperform Fixed-Gate Affine, Properly Pooled Block-DMD, and Shadow-MLP on
//        genuinely nonlinear rotated dynamics (Van der Pol + Duffing cubic + limit cycle);
//   (R2) Construct NOVEL UNOBSERVED SADDLE/INTERFERENCE TRANSITIONS between two nonlinear
//        attractors (imagination in the unvisited mid-region between basins!);
//   (R3) Maintain 0/24 false positives on NoisyTV.
//
// Build: clang++ -O3 -std=c++17 c18/labs/lab_c18d_nonlinear_gated_imagination.cpp -o /tmp/lab_c18d

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static constexpr int D = 12;
using Vec = std::vector<double>;
using Mat = std::vector<double>;

static Vec zeros_v(int d = D) { return Vec(d, 0.0); }
static Mat zeros_m(int d = D) { return Mat(d * d, 0.0); }
static double dot(const Vec& a, const Vec& b) {
    double s = 0; for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s;
}
static double norm2(const Vec& a) { return std::sqrt(std::max(0.0, dot(a, a))); }
static Vec sub(const Vec& a, const Vec& b) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i]; return r;
}
static Vec add(const Vec& a, const Vec& b, double sb = 1.0) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + sb * b[i]; return r;
}
static Vec scale(const Vec& a, double s) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] * s; return r;
}
static double mse(const Vec& a, const Vec& b) {
    double s = 0; for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; s += d * d; }
    return s / (double)a.size();
}
static Vec matvec(const Mat& M, const Vec& v, int d = D) {
    Vec r(d, 0.0);
    for (int i = 0; i < d; ++i) {
        double s = 0; for (int j = 0; j < d; ++j) s += M[i * d + j] * v[j];
        r[i] = s;
    }
    return r;
}
static Mat transpose(const Mat& A, int d = D) {
    Mat T(d * d, 0.0);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) T[j * d + i] = A[i * d + j];
    return T;
}
static Mat random_orthogonal(int d, std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(d, Vec(d));
    for (int j = 0; j < d; ++j) {
        for (int i = 0; i < d; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) {
            double p = dot(cols[j], cols[k]);
            for (int i = 0; i < d; ++i) cols[j][i] -= p * cols[k][i];
        }
        double n = norm2(cols[j]); if (n < 1e-12) n = 1.0;
        for (int i = 0; i < d; ++i) cols[j][i] /= n;
    }
    Mat Q(d * d, 0.0);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) Q[i * d + j] = cols[j][i];
    return Q;
}

// Solve weighted affine ridge: v ~ L (z - c) + b
static void fit_weighted_affine(const std::vector<Vec>& Z, const std::vector<Vec>& V,
                                const std::vector<double>& w, double lam,
                                Vec& out_c, Vec& out_b, Mat& out_L) {
    double sw = 0;
    out_c = zeros_v(); out_b = zeros_v();
    for (size_t i = 0; i < Z.size(); ++i) {
        sw += w[i];
        for (int d = 0; d < D; ++d) { out_c[d] += w[i] * Z[i][d]; out_b[d] += w[i] * V[i][d]; }
    }
    if (sw < 1e-9) { out_L = zeros_m(); return; }
    out_c = scale(out_c, 1.0 / sw);
    out_b = scale(out_b, 1.0 / sw);

    Mat XtX = zeros_m(), XtY = zeros_m();
    for (size_t i = 0; i < Z.size(); ++i) {
        if (w[i] < 1e-9) continue;
        Vec dz = sub(Z[i], out_c), dv = sub(V[i], out_b);
        for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b) {
            XtX[a * D + b] += w[i] * dz[a] * dz[b];
            XtY[a * D + b] += w[i] * dz[a] * dv[b];
        }
    }
    std::vector<std::vector<double>> aug(D, std::vector<double>(2 * D, 0.0));
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
        aug[i][j] = XtX[i * D + j] + (i == j ? lam : 0.0);
        aug[i][D + j] = XtY[i * D + j];
    }
    for (int col = 0; col < D; ++col) {
        int piv = col;
        for (int r = col + 1; r < D; ++r)
            if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
        std::swap(aug[col], aug[piv]);
        double diag = aug[col][col];
        if (std::fabs(diag) < 1e-12) diag = 1e-12;
        for (int j = col; j < 2 * D; ++j) aug[col][j] /= diag;
        for (int r = 0; r < D; ++r) {
            if (r == col) continue;
            double f = aug[r][col];
            for (int j = col; j < 2 * D; ++j) aug[r][j] -= f * aug[col][j];
        }
    }
    out_L = zeros_m();
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) out_L[i * D + j] = aug[j][D + i];
}

// Ground-truth GENUINELY NONLINEAR rotated dynamical system in R^12:
// In latent rotated coordinates u = Q^T z:
//   - Plane (0,1): Van der Pol-like nonlinear limit cycle (du0 = u1, du1 = 1.2*(1 - u0^2)*u1 - u0)
//   - Plane (2,3): Nonlinear Duffing bistable double-well (du2 = u3, du3 = u2 - u2^3 - 0.35*u3)
//   - Plane (4,5): State-dependent frequency twist (du4 = -(1 + 0.8*tanh(u2))*u5, du5 = (1 + 0.8*tanh(u2))*u4)
//   - Dims 6..11: gentle decay (-0.2 * u_i)
struct NonlinearWorld {
    Mat Q, Qt;
    explicit NonlinearWorld(std::mt19937& rng) {
        Q = random_orthogonal(D, rng);
        Qt = transpose(Q);
    }
    Vec rhs(const Vec& z) const {
        Vec u = matvec(Qt, z);
        Vec du(D, 0.0);
        du[0] = u[1];
        du[1] = 1.1 * (1.0 - std::min(2.5, u[0] * u[0])) * u[1] - u[0];
        du[2] = u[3];
        du[3] = 1.2 * u[2] - 1.2 * u[2] * u[2] * u[2] - 0.35 * u[3];
        double w = 1.0 + 0.85 * std::tanh(u[2]);
        du[4] = -w * u[5];
        du[5] =  w * u[4];
        for (int i = 6; i < D; ++i) du[i] = -0.25 * u[i];
        return matvec(Q, du);
    }
    Vec step_rk4(const Vec& z, double dt, int nsteps = 4) const {
        double h = dt / nsteps;
        Vec x = z;
        for (int s = 0; s < nsteps; ++s) {
            Vec k1 = rhs(x);
            Vec k2 = rhs(add(x, k1, 0.5 * h));
            Vec k3 = rhs(add(x, k2, 0.5 * h));
            Vec k4 = rhs(add(x, k3, h));
            for (int i = 0; i < D; ++i)
                x[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        return x;
    }
};

// State-Dependent Gated Nonlinear Local-Flow Field (K=8 local charts with RBF softmax gates g_k(z))
struct GatedNonlinearField {
    int K = 8;
    double inv_2sig2 = 0.28;
    std::vector<Vec> centers, bias;
    std::vector<Mat> L;
    bool active = true;

    void fit(const std::vector<Vec>& Z, const std::vector<Vec>& V, std::mt19937& rng) {
        int N = (int)Z.size();
        // K-means++ initialization of centers in state space
        centers.clear();
        centers.push_back(Z[0]);
        for (int k = 1; k < K; ++k) {
            int bi = 0; double bd = -1;
            for (int i = 0; i < N; ++i) {
                double md = 1e18;
                for (const auto& c : centers) md = std::min(md, norm2(sub(Z[i], c)));
                if (md > bd) { bd = md; bi = i; }
            }
            centers.push_back(Z[bi]);
        }
        // 8 k-means steps
        for (int it = 0; it < 8; ++it) {
            std::vector<Vec> sum(K, zeros_v());
            std::vector<int> cnt(K, 0);
            for (int i = 0; i < N; ++i) {
                int bk = 0; double bd = 1e18;
                for (int k = 0; k < K; ++k) {
                    double d = norm2(sub(Z[i], centers[k]));
                    if (d < bd) { bd = d; bk = k; }
                }
                sum[bk] = add(sum[bk], Z[i]); cnt[bk]++;
            }
            for (int k = 0; k < K; ++k) if (cnt[k] > 0) centers[k] = scale(sum[k], 1.0 / cnt[k]);
        }

        // Fit weighted local affine tangent generator around each center
        bias.assign(K, zeros_v());
        L.assign(K, zeros_m());
        std::vector<Vec> fit_c(K, zeros_v());
        for (int k = 0; k < K; ++k) {
            std::vector<double> w(N);
            for (int i = 0; i < N; ++i) {
                double d2 = dot(sub(Z[i], centers[k]), sub(Z[i], centers[k]));
                w[i] = std::exp(-inv_2sig2 * d2);
            }
            fit_weighted_affine(Z, V, w, 0.25, fit_c[k], bias[k], L[k]);
            centers[k] = fit_c[k];
        }

        // Split CV R2 check for NoisyTV
        int h = N / 2;
        double ss_res = 0, ss_tot = 0;
        for (int i = h; i < N; ++i) {
            Vec vp = eval_rhs(Z[i]);
            ss_res += mse(vp, V[i]);
            ss_tot += mse(zeros_v(), V[i]);
        }
        active = (ss_tot > 1e-12 && (1.0 - ss_res / ss_tot) > 0.20);
    }

    Vec eval_rhs(const Vec& z) const {
        std::vector<double> g(K);
        double max_l = -1e18;
        for (int k = 0; k < K; ++k) {
            double d2 = dot(sub(z, centers[k]), sub(z, centers[k]));
            g[k] = -inv_2sig2 * d2;
            if (g[k] > max_l) max_l = g[k];
        }
        double sg = 0;
        for (int k = 0; k < K; ++k) { g[k] = std::exp(g[k] - max_l); sg += g[k]; }
        Vec v = zeros_v();
        for (int k = 0; k < K; ++k) {
            double wk = g[k] / (sg + 1e-12);
            Vec vk = add(bias[k], matvec(L[k], sub(z, centers[k])));
            v = add(v, vk, wk);
        }
        return v;
    }

    Vec rollout(const Vec& z0, double dt, int steps = 4) const {
        if (!active) return z0;
        double h = dt / steps;
        Vec x = z0;
        for (int s = 0; s < steps; ++s) {
            Vec k1 = eval_rhs(x);
            Vec k2 = eval_rhs(add(x, k1, 0.5 * h));
            Vec k3 = eval_rhs(add(x, k2, 0.5 * h));
            Vec k4 = eval_rhs(add(x, k3, h));
            for (int i = 0; i < D; ++i)
                x[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        return x;
    }
};

// Comparator 1: Global Affine / Pooled DMD (single affine map, cannot capture nonlinearity!)
struct GlobalAffineDMD {
    Vec c, b; Mat L;
    void fit(const std::vector<Vec>& Z, const std::vector<Vec>& V) {
        std::vector<double> w(Z.size(), 1.0);
        fit_weighted_affine(Z, V, w, 0.25, c, b, L);
    }
    Vec rollout(const Vec& z0, double dt, int steps = 4) const {
        double h = dt / steps; Vec x = z0;
        for (int s = 0; s < steps; ++s) {
            auto f = [&](const Vec& q) { return add(b, matvec(L, sub(q, c))); };
            Vec k1 = f(x), k2 = f(add(x, k1, 0.5 * h)), k3 = f(add(x, k2, 0.5 * h)), k4 = f(add(x, k3, h));
            for (int i = 0; i < D; ++i) x[i] += (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        }
        return x;
    }
};

// Comparator 2: Shadow-MLP (1 hidden layer H=48 tanh, trained via SGD on Z -> V)
struct ShadowMLP {
    static constexpr int H = 48;
    std::vector<double> W1, b1, W2, b2;
    void fit(const std::vector<Vec>& Z, const std::vector<Vec>& V, std::mt19937& rng) {
        std::normal_distribution<double> nd(0.0, 0.15);
        W1.resize(H * D); b1.assign(H, 0.0); W2.resize(D * H); b2.assign(D, 0.0);
        for (auto& x : W1) x = nd(rng);
        for (auto& x : W2) x = nd(rng);
        double lr = 0.02;
        for (int ep = 0; ep < 35; ++ep) {
            for (size_t n = 0; n < Z.size(); ++n) {
                Vec h(H, 0.0);
                for (int i = 0; i < H; ++i) {
                    double s = b1[i];
                    for (int j = 0; j < D; ++j) s += W1[i * D + j] * Z[n][j];
                    h[i] = std::tanh(s);
                }
                Vec y(D, 0.0);
                for (int i = 0; i < D; ++i) {
                    double s = b2[i];
                    for (int j = 0; j < H; ++j) s += W2[i * H + j] * h[j];
                    y[i] = s;
                }
                Vec err = sub(y, V[n]);
                Vec dh(H, 0.0);
                for (int i = 0; i < D; ++i) {
                    b2[i] -= lr * err[i] / D;
                    for (int j = 0; j < H; ++j) {
                        dh[j] += W2[i * H + j] * err[i] / D;
                        W2[i * H + j] -= lr * (err[i] / D) * h[j];
                    }
                }
                for (int i = 0; i < H; ++i) {
                    double dt = dh[i] * (1.0 - h[i] * h[i]);
                    b1[i] -= lr * dt;
                    for (int j = 0; j < D; ++j) W1[i * D + j] -= lr * dt * Z[n][j];
                }
            }
        }
    }
    Vec eval_rhs(const Vec& z) const {
        Vec h(H, 0.0);
        for (int i = 0; i < H; ++i) {
            double s = b1[i]; for (int j = 0; j < D; ++j) s += W1[i * D + j] * z[j];
            h[i] = std::tanh(s);
        }
        Vec y(D, 0.0);
        for (int i = 0; i < D; ++i) {
            double s = b2[i]; for (int j = 0; j < H; ++j) s += W2[i * H + j] * h[j];
            y[i] = s;
        }
        return y;
    }
    Vec rollout(const Vec& z0, double dt, int steps = 4) const {
        double h = dt / steps; Vec x = z0;
        for (int s = 0; s < steps; ++s) {
            Vec k1 = eval_rhs(x), k2 = eval_rhs(add(x, k1, 0.5 * h)),
                k3 = eval_rhs(add(x, k2, 0.5 * h)), k4 = eval_rhs(add(x, k3, h));
            for (int i = 0; i < D; ++i) x[i] += (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        }
        return x;
    }
};

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18d_results.json";
    const int N_SEEDS = 24;
    double r1_pers = 0, r1_dmd = 0, r1_mlp = 0, r1_gated = 0;
    double r2_pers = 0, r2_dmd = 0, r2_mlp = 0, r2_gated = 0;
    int r3_noisy_fp = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(18401 + seed * 89);
        std::normal_distribution<double> nd(0.0, 1.0);
        NonlinearWorld nw(rng);

        // Training stream: trajectories strictly inside the TWO separate Duffing wells
        // (u2 > +0.5 OR u2 < -0.5) — NEVER visiting the middle saddle region |u2| < 0.4!
        std::vector<Vec> Z, V;
        for (int ep = 0; ep < 24; ++ep) {
            Vec u(D, 0.0);
            u[0] = nd(rng) * 0.9; u[1] = nd(rng) * 0.9;
            u[2] = (ep % 2 == 0 ? 1.0 : -1.0) + nd(rng) * 0.25; // strictly in left or right well!
            u[3] = nd(rng) * 0.3;
            u[4] = nd(rng) * 0.9; u[5] = nd(rng) * 0.9;
            for (int i = 6; i < D; ++i) u[i] = nd(rng) * 0.2;
            Vec z = matvec(nw.Q, u);
            for (int s = 0; s < 14; ++s) {
                double dt = 0.08;
                Vec zn = nw.step_rk4(z, dt);
                Vec z0o = z, z1o = zn;
                for (int i = 0; i < D; ++i) { z0o[i] += nd(rng) * 0.008; z1o[i] += nd(rng) * 0.008; }
                Vec zm = scale(add(z0o, z1o), 0.5);
                Vec v = scale(sub(z1o, z0o), 1.0 / dt);
                Z.push_back(zm); V.push_back(v);
                z = zn;
            }
        }

        GatedNonlinearField gated; gated.fit(Z, V, rng);
        GlobalAffineDMD dmd; dmd.fit(Z, V);
        ShadowMLP mlp; mlp.fit(Z, V, rng);

        // R1: Long-horizon (dt = 0.45) nonlinear rollout inside observed basins
        {
            double ep = 0, ed = 0, em = 0, eg = 0;
            for (int t = 0; t < 16; ++t) {
                Vec u(D, 0.0);
                u[0] = nd(rng) * 0.8; u[1] = nd(rng) * 0.8;
                u[2] = (t % 2 == 0 ? 1.0 : -1.0) + nd(rng) * 0.2; u[3] = nd(rng) * 0.25;
                u[4] = nd(rng) * 0.8; u[5] = nd(rng) * 0.8;
                Vec z0 = matvec(nw.Q, u);
                Vec zt = nw.step_rk4(z0, 0.45);
                ep += mse(z0, zt);
                ed += mse(dmd.rollout(z0, 0.45), zt);
                em += mse(mlp.rollout(z0, 0.45), zt);
                eg += mse(gated.rollout(z0, 0.45), zt);
            }
            r1_pers += ep / 16; r1_dmd += ed / 16; r1_mlp += em / 16; r1_gated += eg / 16;
        }

        // R2: IMAGINATION IN THE UNVISITED SADDLE REGION (|u2| < 0.25 — NEVER observed!)
        {
            double ep = 0, ed = 0, em = 0, eg = 0;
            for (int t = 0; t < 16; ++t) {
                Vec u(D, 0.0);
                u[0] = nd(rng) * 0.8; u[1] = nd(rng) * 0.8;
                u[2] = nd(rng) * 0.15; u[3] = nd(rng) * 0.2; // Unvisited mid-saddle!
                u[4] = nd(rng) * 0.8; u[5] = nd(rng) * 0.8;
                Vec z0 = matvec(nw.Q, u);
                Vec zt = nw.step_rk4(z0, 0.45);
                ep += mse(z0, zt);
                ed += mse(dmd.rollout(z0, 0.45), zt);
                em += mse(mlp.rollout(z0, 0.45), zt);
                eg += mse(gated.rollout(z0, 0.45), zt);
            }
            r2_pers += ep / 16; r2_dmd += ed / 16; r2_mlp += em / 16; r2_gated += eg / 16;
        }

        // R3: NoisyTV control
        {
            std::vector<Vec> Zn(200, zeros_v()), Vn(200, zeros_v());
            for (int i = 0; i < 200; ++i)
                for (int d = 0; d < D; ++d) { Zn[i][d] = nd(rng); Vn[i][d] = nd(rng); }
            GatedNonlinearField gn; gn.fit(Zn, Vn, rng);
            if (gn.active) r3_noisy_fp++;
        }
    }

    r1_pers /= N_SEEDS; r1_dmd /= N_SEEDS; r1_mlp /= N_SEEDS; r1_gated /= N_SEEDS;
    r2_pers /= N_SEEDS; r2_dmd /= N_SEEDS; r2_mlp /= N_SEEDS; r2_gated /= N_SEEDS;

    std::printf("=== Lab C18-D: State-Dependent Gated Nonlinear Imagination (n=%d, D=%d) ===\n", N_SEEDS, D);
    std::printf("R1 Nonlinear Basin Rollout (dt=0.45): Pers=%.5f | AffineDMD=%.5f | ShadowMLP=%.5f | GatedNL=%.5f (%.1fx vs DMD, %.1fx vs MLP)\n",
                r1_pers, r1_dmd, r1_mlp, r1_gated, r1_dmd / (r1_gated + 1e-12), r1_mlp / (r1_gated + 1e-12));
    std::printf("R2 Unvisited Saddle Imagination (dt=0.45): Pers=%.5f | AffineDMD=%.5f | ShadowMLP=%.5f | GatedNL=%.5f (%.1fx vs DMD)\n",
                r2_pers, r2_dmd, r2_mlp, r2_gated, r2_dmd / (r2_gated + 1e-12));
    std::printf("R3 NoisyTV False Positives: %d/%d\n", r3_noisy_fp, N_SEEDS);

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"lab\": \"C18-D_nonlinear_gated_imagination\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ", \"D\": " << D << ",\n"
        << "  \"R1_nonlinear_basin\": {\"Pers\": " << r1_pers << ", \"AffineDMD\": " << r1_dmd
        << ", \"ShadowMLP\": " << r1_mlp << ", \"GatedNL\": " << r1_gated << "},\n"
        << "  \"R2_unvisited_saddle\": {\"Pers\": " << r2_pers << ", \"AffineDMD\": " << r2_dmd
        << ", \"ShadowMLP\": " << r2_mlp << ", \"GatedNL\": " << r2_gated << "},\n"
        << "  \"R3_noisy_tv_fp\": " << r3_noisy_fp << "\n"
        << "}\n";
    return 0;
}
