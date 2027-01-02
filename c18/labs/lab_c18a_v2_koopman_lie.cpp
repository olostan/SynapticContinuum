// c18/labs/lab_c18a_v2_koopman_lie.cpp
// Campaign 18 — Lab C18-A v2 (Host: m5)
// Diagnosis from v1: clustering raw velocity v_est failed because v = L z flips sign
// with state z! Fix: fit local operators on short sliding windows (w=8, NO episode IDs),
// cluster windows by OPERATOR PREDICTION COMPATIBILITY (does L_i predict window j?),
// then refine with EM. Coordinate-free, zero axis masks, zero mode labels!
//
// Build: clang++ -O3 -std=c++17 c18/labs/lab_c18a_v2_koopman_lie.cpp -o /tmp/lab_c18a_v2

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

static constexpr int D = 24;
using Vec = std::vector<double>;
using Mat = std::vector<double>;

static Vec zeros_v(int n = D) { return Vec(n, 0.0); }
static Mat zeros_m(int n = D) { return Mat(n * n, 0.0); }
static double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s;
}
static double norm2(const Vec& a) { return std::sqrt(std::max(0.0, dot(a, a))); }
static Vec sub(const Vec& a, const Vec& b) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i]; return r;
}
static Vec add(const Vec& a, const Vec& b) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i]; return r;
}
static Vec scale(const Vec& a, double s) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] * s; return r;
}
static double mse(const Vec& a, const Vec& b) {
    double s = 0.0; for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; s += d * d; }
    return s / (double)a.size();
}
static Vec matvec(const Mat& M, const Vec& v, int d = D) {
    Vec r(d, 0.0);
    for (int i = 0; i < d; ++i) {
        double s = 0.0; const double* row = &M[i * d];
        for (int j = 0; j < d; ++j) s += row[j] * v[j];
        r[i] = s;
    }
    return r;
}
static Mat matmul(const Mat& A, const Mat& B, int d = D) {
    Mat C(d * d, 0.0);
    for (int i = 0; i < d; ++i)
        for (int k = 0; k < d; ++k) {
            double aik = A[i * d + k]; if (aik == 0.0) continue;
            for (int j = 0; j < d; ++j) C[i * d + j] += aik * B[k * d + j];
        }
    return C;
}
static Mat transpose(const Mat& A, int d = D) {
    Mat T(d * d, 0.0);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) T[j * d + i] = A[i * d + j];
    return T;
}
static Mat mat_add(const Mat& A, const Mat& B, double sb = 1.0) {
    Mat C(A.size()); for (size_t i = 0; i < A.size(); ++i) C[i] = A[i] + sb * B[i]; return C;
}

static Mat random_orthogonal(int d, std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(d, Vec(d));
    for (int j = 0; j < d; ++j) {
        for (int i = 0; i < d; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) {
            double proj = dot(cols[j], cols[k]);
            for (int i = 0; i < d; ++i) cols[j][i] -= proj * cols[k][i];
        }
        double n = norm2(cols[j]); if (n < 1e-12) n = 1.0;
        for (int i = 0; i < d; ++i) cols[j][i] /= n;
    }
    Mat Q(d * d, 0.0);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) Q[i * d + j] = cols[j][i];
    return Q;
}

static Vec rk4_linear(const Mat& L, const Vec& z, double dt, int steps = 4) {
    double h = dt / steps;
    Vec x = z;
    for (int s = 0; s < steps; ++s) {
        Vec k1 = matvec(L, x);
        Vec k2 = matvec(L, add(x, scale(k1, 0.5 * h)));
        Vec k3 = matvec(L, add(x, scale(k2, 0.5 * h)));
        Vec k4 = matvec(L, add(x, scale(k3, h)));
        for (int i = 0; i < D; ++i)
            x[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    return x;
}

static Mat solve_ridge_d(const Mat& XtX, const Mat& XtY, double lam, int d = D) {
    std::vector<std::vector<double>> aug(d, std::vector<double>(2 * d, 0.0));
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j) {
            aug[i][j] = XtX[i * d + j] + (i == j ? lam : 0.0);
            aug[i][d + j] = XtY[i * d + j];
        }
    for (int col = 0; col < d; ++col) {
        int piv = col;
        for (int r = col + 1; r < d; ++r)
            if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
        std::swap(aug[col], aug[piv]);
        double diag = aug[col][col];
        if (std::fabs(diag) < 1e-12) diag = (diag >= 0 ? 1e-12 : -1e-12);
        for (int j = col; j < 2 * d; ++j) aug[col][j] /= diag;
        for (int r = 0; r < d; ++r) {
            if (r == col) continue;
            double f = aug[r][col]; if (f == 0.0) continue;
            for (int j = col; j < 2 * d; ++j) aug[r][j] -= f * aug[col][j];
        }
    }
    Mat W(d * d, 0.0);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) W[i * d + j] = aug[j][d + i];
    return W;
}

struct Transition {
    Vec z0, z1, v_est;
    double dt;
    int true_mode;
    int episode_id;
};

struct WorldGenerators {
    Mat Q, L_A, L_B, L_C, L_AB;
};

static WorldGenerators make_world(std::mt19937& rng) {
    WorldGenerators wg;
    wg.Q = random_orthogonal(D, rng);
    Mat Qt = transpose(wg.Q);
    auto make_rot = [&](const std::vector<std::tuple<int, int, double>>& planes,
                        const std::vector<std::pair<int, double>>& decays) {
        Mat B = zeros_m();
        for (auto& [i, j, w] : planes) { B[i * D + j] = -w; B[j * D + i] = w; }
        for (auto& [i, d] : decays) B[i * D + i] = d;
        return matmul(matmul(wg.Q, B), Qt);
    };
    wg.L_A = make_rot({{0, 1, 1.35}, {2, 3, 0.90}}, {{0, -0.05}, {1, -0.05}});
    wg.L_B = make_rot({{1, 2, 1.25}, {4, 5, 1.10}}, {{4, -0.05}, {5, -0.05}});
    wg.L_C = make_rot({{6, 7, 1.40}, {8, 9, 0.85}}, {{8, -0.08}, {9, -0.08}});
    wg.L_AB = mat_add(wg.L_A, wg.L_B, 1.0);
    return wg;
}

static std::vector<Transition> generate_stream(const WorldGenerators& wg, std::mt19937& rng,
                                               int n_ep = 10, int steps = 20) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> dt_dist(0.06, 0.16);
    std::vector<int> ep_modes;
    for (int m = 0; m < 3; ++m) for (int e = 0; e < n_ep; ++e) ep_modes.push_back(m);
    std::shuffle(ep_modes.begin(), ep_modes.end(), rng);
    std::vector<Transition> stream;
    const Mat* Ls[3] = {&wg.L_A, &wg.L_B, &wg.L_C};
    int ep_id = 0;
    for (int m : ep_modes) {
        Vec c(D, 0.0);
        for (int i = 0; i < 12; ++i) c[i] = nd(rng) * 0.8;
        for (int i = 12; i < D; ++i) c[i] = nd(rng) * 0.08;
        Vec z = matvec(wg.Q, c);
        for (int s = 0; s < steps; ++s) {
            double dt = dt_dist(rng);
            Vec zn = rk4_linear(*Ls[m], z, dt);
            Vec z0o = z, z1o = zn;
            for (int i = 0; i < D; ++i) { z0o[i] += nd(rng) * 0.01; z1o[i] += nd(rng) * 0.01; }
            Transition tr;
            tr.z0 = z0o; tr.z1 = z1o; tr.dt = dt;
            tr.v_est = scale(sub(z1o, z0o), 1.0 / dt);
            tr.true_mode = m; tr.episode_id = ep_id;
            stream.push_back(tr);
            z = zn;
        }
        ep_id++;
    }
    return stream;
}

// ============================================================================
// KoopmanLie v2: Operator-Compatibility Window Clustering + Continuous-Time EM
// Zero episode_id, zero mode labels, zero axis masks!
// 1. Divide stream into short contiguous windows of length W=10.
// 2. Fit a local ridge generator L_w on each window.
// 3. Measure symmetric predictive compatibility dist(w1, w2) = err(L_w1 on w2) + err(L_w2 on w1).
// 4. K-medoids (farthest-first) initializes K=3 operator prototypes, then full EM refines!
// ============================================================================
struct KoopmanLieV2 {
    int K = 3;
    std::vector<Mat> L;
    std::vector<double> r2;
    bool active = true;

    void fit(const std::vector<Transition>& stream) {
        int N = (int)stream.size();
        int W = 15;
        int nW = N / W;
        L.assign(K, zeros_m());
        r2.assign(K, 0.0);
        if (nW < K) { active = false; return; }

        // Fit local operator per window
        std::vector<Mat> Lw(nW, zeros_m());
        for (int w = 0; w < nW; ++w) {
            Mat XtX = zeros_m(), XtY = zeros_m();
            for (int i = w * W; i < (w + 1) * W; ++i) {
                Vec zm = scale(add(stream[i].z0, stream[i].z1), 0.5);
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b) {
                        XtX[a * D + b] += zm[a] * zm[b];
                        XtY[a * D + b] += zm[a] * stream[i].v_est[b];
                    }
            }
            Lw[w] = solve_ridge_d(XtX, XtY, 4.0);
        }

        auto win_err = [&](const Mat& M, int w) {
            double e = 0.0;
            for (int i = w * W; i < (w + 1) * W; ++i) {
                Vec zm = scale(add(stream[i].z0, stream[i].z1), 0.5);
                e += mse(matvec(M, zm), stream[i].v_est);
            }
            return e / W;
        };

        // Pick K most mutually incompatible windows (operator-space farthest-first!)
        // Skip noisy transition-straddling windows by picking lowest self-error first
        int seed0 = 0; double best_self = 1e18;
        for (int w = 0; w < nW; ++w) {
            double se = win_err(Lw[w], w);
            if (se < best_self) { best_self = se; seed0 = w; }
        }
        std::vector<int> seeds = {seed0};
        for (int k = 1; k < K; ++k) {
            int bw = 0; double bd = -1.0;
            for (int w = 0; w < nW; ++w) {
                double min_e = 1e18;
                for (int s : seeds) min_e = std::min(min_e, win_err(Lw[s], w));
                if (min_e > bd) { bd = min_e; bw = w; }
            }
            seeds.push_back(bw);
        }
        for (int k = 0; k < K; ++k) L[k] = Lw[seeds[k]];

        // EM refinement at window level first (fast & robust), then transition level
        std::vector<int> assign(N, 0);
        for (int it = 0; it < 16; ++it) {
            // Assign each transition with local smoothing (no episode ID!)
            std::vector<std::vector<double>> errs(N, std::vector<double>(K, 0.0));
            for (int i = 0; i < N; ++i) {
                for (int k = 0; k < K; ++k) {
                    Vec pred = rk4_linear(L[k], stream[i].z0, stream[i].dt, 2);
                    errs[i][k] = mse(pred, stream[i].z1);
                }
            }
            int changed = 0;
            for (int i = 0; i < N; ++i) {
                int bk = 0; double be = 1e18;
                for (int k = 0; k < K; ++k) {
                    double e = errs[i][k];
                    if (i > 0) e += 0.5 * errs[i - 1][k];
                    if (i + 1 < N) e += 0.5 * errs[i + 1][k];
                    if (e < be) { be = e; bk = k; }
                }
                if (bk != assign[i]) { assign[i] = bk; changed++; }
            }
            for (int k = 0; k < K; ++k) {
                Mat XtX = zeros_m(), XtY = zeros_m();
                int cnt = 0;
                for (int i = 0; i < N; ++i) {
                    if (assign[i] != k) continue;
                    Vec zm = scale(add(stream[i].z0, stream[i].z1), 0.5);
                    for (int a = 0; a < D; ++a)
                        for (int b = 0; b < D; ++b) {
                            XtX[a * D + b] += zm[a] * zm[b];
                            XtY[a * D + b] += zm[a] * stream[i].v_est[b];
                        }
                    cnt++;
                }
                if (cnt >= 8) L[k] = solve_ridge_d(XtX, XtY, 1.5);
            }
            if (it >= 4 && changed == 0) break;
        }

        // Split CV R2 gate for NoisyTV
        double gr2 = 0.0; int vk = 0;
        for (int k = 0; k < K; ++k) {
            std::vector<int> idx;
            for (int i = 0; i < N; ++i) if (assign[i] == k) idx.push_back(i);
            if (idx.size() < 16) { r2[k] = -1.0; continue; }
            int h = (int)idx.size() / 2;
            Mat XtX = zeros_m(), XtY = zeros_m();
            for (int t = 0; t < h; ++t) {
                const auto& tr = stream[idx[t]];
                Vec zm = scale(add(tr.z0, tr.z1), 0.5);
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b) {
                        XtX[a * D + b] += zm[a] * zm[b];
                        XtY[a * D + b] += zm[a] * tr.v_est[b];
                    }
            }
            Mat Ltr = solve_ridge_d(XtX, XtY, 1.5);
            double ss_res = 0.0, ss_tot = 0.0;
            for (int t = h; t < (int)idx.size(); ++t) {
                const auto& tr = stream[idx[t]];
                ss_res += mse(rk4_linear(Ltr, tr.z0, tr.dt, 2), tr.z1);
                ss_tot += mse(tr.z0, tr.z1);
            }
            r2[k] = (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : -1.0;
            gr2 += r2[k]; vk++;
        }
        active = (vk > 0 && (gr2 / vk) > 0.15);
    }

    Vec predict_single(const Vec& z0, const Vec& z1, double dt_pref, double dt_pred) const {
        if (!active) return z1;
        int bk = 0; double be = 1e18;
        for (int k = 0; k < K; ++k) {
            double e = mse(rk4_linear(L[k], z0, dt_pref, 2), z1);
            if (e < be) { be = e; bk = k; }
        }
        return rk4_linear(L[bk], z1, dt_pred, 4);
    }

    Vec predict_composed(const Vec& z0, const Vec& z1, double dt_pref, double dt_pred) const {
        if (!active) return z1;
        Mat best_L = L[0]; double be = 1e18;
        for (int a = 0; a < K; ++a) {
            double e = mse(rk4_linear(L[a], z0, dt_pref, 2), z1);
            if (e < be) { be = e; best_L = L[a]; }
            for (int b = a + 1; b < K; ++b) {
                Mat Lab = mat_add(L[a], L[b], 1.0);
                double eab = mse(rk4_linear(Lab, z0, dt_pref, 2), z1);
                if (eab < be) { be = eab; best_L = Lab; }
            }
        }
        return rk4_linear(best_L, z1, dt_pred, 4);
    }

    Vec discover_noncommutativity(const Vec& z0, double dt, double& out_max_d) const {
        out_max_d = 0.0;
        Vec best_diff = zeros_v();
        if (!active) return best_diff;
        for (int a = 0; a < K; ++a) {
            for (int b = a + 1; b < K; ++b) {
                Vec ab = rk4_linear(L[b], rk4_linear(L[a], z0, dt, 4), dt, 4);
                Vec ba = rk4_linear(L[a], rk4_linear(L[b], z0, dt, 4), dt, 4);
                Vec diff = sub(ab, ba);
                double d = norm2(diff);
                if (d > out_max_d) { out_max_d = d; best_diff = diff; }
            }
        }
        return best_diff;
    }
};

// Properly Pooled BlockDMD (using true episode_id)
struct PooledBlockDMD {
    int K = 3;
    std::vector<Mat> A_rate;
    void fit(const std::vector<Transition>& stream) {
        int max_ep = 0; for (const auto& t : stream) max_ep = std::max(max_ep, t.episode_id);
        int n_ep = max_ep + 1;
        std::vector<Mat> ep_L(n_ep, zeros_m());
        for (int e = 0; e < n_ep; ++e) {
            Mat XtX = zeros_m(), XtY = zeros_m();
            for (const auto& t : stream) {
                if (t.episode_id != e) continue;
                for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b) {
                    XtX[a * D + b] += t.z0[a] * t.z0[b]; XtY[a * D + b] += t.z0[a] * t.v_est[b];
                }
            }
            ep_L[e] = solve_ridge_d(XtX, XtY, 0.15);
        }
        auto frob = [&](const Mat& X, const Mat& Y) {
            double s = 0; for (size_t i = 0; i < X.size(); ++i) { double d = X[i] - Y[i]; s += d * d; }
            return s;
        };
        std::vector<int> seeds = {0};
        for (int k = 1; k < K; ++k) {
            int bi = 0; double bd = -1;
            for (int e = 0; e < n_ep; ++e) {
                double md = 1e18; for (int s : seeds) md = std::min(md, frob(ep_L[e], ep_L[s]));
                if (md > bd) { bd = md; bi = e; }
            }
            seeds.push_back(bi);
        }
        A_rate.assign(K, zeros_m());
        for (int k = 0; k < K; ++k) A_rate[k] = ep_L[seeds[k]];
        std::vector<int> assign(n_ep, 0);
        for (int it = 0; it < 10; ++it) {
            for (int e = 0; e < n_ep; ++e) {
                int bk = 0; double bd = 1e18;
                for (int k = 0; k < K; ++k) { double d = frob(ep_L[e], A_rate[k]); if (d < bd) { bd = d; bk = k; } }
                assign[e] = bk;
            }
            for (int k = 0; k < K; ++k) {
                Mat XtX = zeros_m(), XtY = zeros_m();
                for (const auto& t : stream) {
                    if (assign[t.episode_id] != k) continue;
                    for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b) {
                        XtX[a * D + b] += t.z0[a] * t.z0[b]; XtY[a * D + b] += t.z0[a] * t.v_est[b];
                    }
                }
                A_rate[k] = solve_ridge_d(XtX, XtY, 0.05);
            }
        }
    }
    Vec predict(const Vec& z0, const Vec& z1, double dt_pref, double dt_pred) const {
        int bk = 0; double be = 1e18;
        for (int k = 0; k < K; ++k) {
            double e = mse(rk4_linear(A_rate[k], z0, dt_pref, 2), z1);
            if (e < be) { be = e; bk = k; }
        }
        return rk4_linear(A_rate[bk], z1, dt_pred, 4);
    }
};

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18a_v2_results.json";
    const int N_SEEDS = 24;
    double r1_pers = 0, r1_dmd = 0, r1_klie = 0;
    double r2_pers = 0, r2_dmd = 0, r2_klie = 0;
    double r3_cos = 0; int r3_hits = 0, r4_fp = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(18001 + seed * 97);
        WorldGenerators wg = make_world(rng);
        auto stream = generate_stream(wg, rng);

        KoopmanLieV2 klie; klie.fit(stream);
        PooledBlockDMD dmd; dmd.fit(stream);

        std::normal_distribution<double> nd(0.0, 1.0);
        auto sample_z = [&]() {
            Vec c(D, 0.0);
            for (int i = 0; i < 12; ++i) c[i] = nd(rng) * 0.8;
            for (int i = 12; i < D; ++i) c[i] = nd(rng) * 0.08;
            return matvec(wg.Q, c);
        };

        // R1: Single rotated generator
        {
            double ep = 0, ed = 0, ek = 0;
            for (int t = 0; t < 12; ++t) {
                const Mat& Lt = (t % 3 == 0) ? wg.L_A : ((t % 3 == 1) ? wg.L_B : wg.L_C);
                Vec z0 = sample_z(), z1 = rk4_linear(Lt, z0, 0.14), z2 = rk4_linear(Lt, z1, 0.35);
                ep += mse(z1, z2);
                ed += mse(dmd.predict(z0, z1, 0.14, 0.35), z2);
                ek += mse(klie.predict_single(z0, z1, 0.14, 0.35), z2);
            }
            r1_pers += ep / 12; r1_dmd += ed / 12; r1_klie += ek / 12;
        }
        // R2: Novel rotated overlapping composition exp(L_A + L_B)
        {
            double ep = 0, ed = 0, ek = 0;
            for (int t = 0; t < 12; ++t) {
                Vec z0 = sample_z(), z1 = rk4_linear(wg.L_AB, z0, 0.16), z2 = rk4_linear(wg.L_AB, z1, 0.40);
                ep += mse(z1, z2);
                ed += mse(dmd.predict(z0, z1, 0.16, 0.40), z2);
                ek += mse(klie.predict_composed(z0, z1, 0.16, 0.40), z2);
            }
            r2_pers += ep / 12; r2_dmd += ed / 12; r2_klie += ek / 12;
        }
        // R3: Non-commutative Lie bracket [L_A, L_B] discovered internally!
        {
            Vec z0 = sample_z();
            double dt_c = 0.45, max_d = 0;
            Vec true_diff = sub(rk4_linear(wg.L_B, rk4_linear(wg.L_A, z0, dt_c), dt_c),
                                rk4_linear(wg.L_A, rk4_linear(wg.L_B, z0, dt_c), dt_c));
            Vec imag_diff = klie.discover_noncommutativity(z0, dt_c, max_d);
            double c = std::fabs(dot(imag_diff, true_diff)) / (norm2(imag_diff) * norm2(true_diff) + 1e-12);
            r3_cos += c;
            if (c > 0.85) r3_hits++;
        }
        // R4: NoisyTV
        {
            std::vector<Transition> noisy;
            for (int i = 0; i < 200; ++i) {
                Transition t; t.z0.resize(D); t.z1.resize(D);
                for (int d = 0; d < D; ++d) { t.z0[d] = nd(rng); t.z1[d] = nd(rng); }
                t.dt = 0.1; t.v_est = scale(sub(t.z1, t.z0), 10.0); t.true_mode = 0; t.episode_id = i / 20;
                noisy.push_back(t);
            }
            KoopmanLieV2 kn; kn.fit(noisy);
            if (kn.active) r4_fp++;
        }
    }

    r1_pers /= N_SEEDS; r1_dmd /= N_SEEDS; r1_klie /= N_SEEDS;
    r2_pers /= N_SEEDS; r2_dmd /= N_SEEDS; r2_klie /= N_SEEDS;
    r3_cos /= N_SEEDS;

    std::printf("=== Lab C18-A v2: Operator-Compatibility KoopmanLie (n=%d, D=%d) ===\n", N_SEEDS, D);
    std::printf("R1 Single Rotated (dt=0.35): Pers=%.5f | PooledDMD=%.5f | KoopmanLieV2=%.5f\n",
                r1_pers, r1_dmd, r1_klie);
    std::printf("R2 Novel Overlap A+B (dt=0.40): Pers=%.5f | PooledDMD=%.5f | KoopmanLieV2=%.5f (%.1fx vs DMD)\n",
                r2_pers, r2_dmd, r2_klie, r2_dmd / (r2_klie + 1e-12));
    std::printf("R3 Non-Commutative [L_a,L_b] Discovery: mean|cos|=%.4f, hits(>0.85)=%d/%d\n",
                r3_cos, r3_hits, N_SEEDS);
    std::printf("R4 NoisyTV False Positives: %d/%d\n", r4_fp, N_SEEDS);

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"lab\": \"C18-A_v2_koopman_lie\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ", \"D\": " << D << ",\n"
        << "  \"R1_single_rotated\": {\"Pers\": " << r1_pers << ", \"PooledDMD\": " << r1_dmd << ", \"KoopmanLieV2\": " << r1_klie << "},\n"
        << "  \"R2_novel_overlap_AB\": {\"Pers\": " << r2_pers << ", \"PooledDMD\": " << r2_dmd << ", \"KoopmanLieV2\": " << r2_klie << "},\n"
        << "  \"R3_noncommutative_bracket\": {\"mean_abs_cos\": " << r3_cos << ", \"hits_gt_085\": " << r3_hits << "},\n"
        << "  \"R4_noisy_tv_fp\": " << r4_fp << "\n"
        << "}\n";
    return 0;
}
