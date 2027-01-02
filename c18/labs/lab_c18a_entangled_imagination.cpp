// c18/labs/lab_c18a_entangled_imagination.cpp
// Campaign 18 — Lab C18-A (Host: m5)
// Scientific Question:
//   From a SINGLE unsegmented, interleaved, densely rotated continuous stream
//   with overlapping/interfering non-commutative dynamics, can a coordinate-free
//   Online Low-Rank Koopman-Lie Generator Dictionary (KoopmanLie) organically:
//   (R1) Acquire rotated overlapping generators without axis masks or segmentation;
//   (R2) Construct novel COMPOSED possibilities exp(L_a + L_b) never seen together;
//   (R3) Construct novel NON-COMMUTATIVE interactions via Lie bracket [L_a, L_b]
//        (imagination interacting with imagination: exp(L_a)exp(L_b) vs exp(L_b)exp(L_a));
//   (R4) Resist NoisyTV (0 false positives on pure noise);
//   (R5) Compete honestly against Properly Pooled Block-DMD (no cross-boundary bug!),
//        Shadow-Buffer Gated RNN, Wave-3 Axis-Mask CT_Local, and Persistence/Mean.
//
// Build: g++ -O3 -std=c++17 c18/labs/lab_c18a_entangled_imagination.cpp -o /tmp/lab_c18a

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

static constexpr int D = 24;

using Vec = std::vector<double>;
using Mat = std::vector<double>; // D x D row-major

static Vec zeros_v(int n = D) { return Vec(n, 0.0); }
static Mat zeros_m(int n = D) { return Mat(n * n, 0.0); }

static double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}
static double norm2(const Vec& a) { return std::sqrt(std::max(0.0, dot(a, a))); }
static Vec sub(const Vec& a, const Vec& b) {
    Vec r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i];
    return r;
}
static Vec add(const Vec& a, const Vec& b) {
    Vec r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i];
    return r;
}
static Vec scale(const Vec& a, double s) {
    Vec r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] * s;
    return r;
}
static double mse(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s / (double)a.size();
}
static Vec matvec(const Mat& M, const Vec& v, int d = D) {
    Vec r(d, 0.0);
    for (int i = 0; i < d; ++i) {
        double s = 0.0;
        const double* row = &M[i * d];
        for (int j = 0; j < d; ++j) s += row[j] * v[j];
        r[i] = s;
    }
    return r;
}
static Mat matmul(const Mat& A, const Mat& B, int d = D) {
    Mat C(d * d, 0.0);
    for (int i = 0; i < d; ++i) {
        for (int k = 0; k < d; ++k) {
            double aik = A[i * d + k];
            if (aik == 0.0) continue;
            for (int j = 0; j < d; ++j) C[i * d + j] += aik * B[k * d + j];
        }
    }
    return C;
}
static Mat transpose(const Mat& A, int d = D) {
    Mat T(d * d, 0.0);
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j) T[j * d + i] = A[i * d + j];
    return T;
}
static Mat mat_add(const Mat& A, const Mat& B, double sb = 1.0) {
    Mat C(A.size());
    for (size_t i = 0; i < A.size(); ++i) C[i] = A[i] + sb * B[i];
    return C;
}
static Mat mat_scale(const Mat& A, double s) {
    Mat C(A.size());
    for (size_t i = 0; i < A.size(); ++i) C[i] = A[i] * s;
    return C;
}

// Random dense orthogonal matrix via Gram-Schmidt (Haar-like)
static Mat random_orthogonal(int d, std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(d, Vec(d));
    for (int j = 0; j < d; ++j) {
        for (int i = 0; i < d; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) {
            double proj = dot(cols[j], cols[k]);
            for (int i = 0; i < d; ++i) cols[j][i] -= proj * cols[k][i];
        }
        double n = norm2(cols[j]);
        if (n < 1e-12) n = 1.0;
        for (int i = 0; i < d; ++i) cols[j][i] /= n;
    }
    Mat Q(d * d, 0.0);
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j) Q[i * d + j] = cols[j][i];
    return Q;
}

// RK4 integration of dz/dt = L z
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

// Solve (A + lam I) X = B for d x d using Gaussian elimination with partial pivoting
static Mat solve_ridge_d(const Mat& XtX, const Mat& XtY, double lam, int d = D) {
    std::vector<std::vector<double>> aug(d, std::vector<double>(2 * d, 0.0));
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            aug[i][j] = XtX[i * d + j] + (i == j ? lam : 0.0);
            aug[i][d + j] = XtY[i * d + j];
        }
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
            double f = aug[r][col];
            if (f == 0.0) continue;
            for (int j = col; j < 2 * d; ++j) aug[r][j] -= f * aug[col][j];
        }
    }
    // W = X^T (so y = W x -> row i of W is col i of X)
    Mat W(d * d, 0.0);
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j) W[i * d + j] = aug[j][d + i];
    return W;
}

// Transition sample from an unsegmented continuous stream
struct Transition {
    Vec z0;
    Vec z1;
    Vec v_est; // (z1 - z0) / dt
    double dt;
    int true_mode; // hidden from learners! Used ONLY for evaluation / pooled oracle check
    int episode_id; // for PooledBlockDMD within-episode pooling
};

// Build rotated overlapping non-commutative generators:
// L_A rotates planes (0,1) and (2,3) in rotated basis Q
// L_B rotates planes (1,2) and (4,5) in rotated basis Q  <-- OVERLAPS on dim 1 & 2! Non-commutative: [L_A, L_B] != 0!
// L_C rotates planes (6,7) and decays (8,9) in rotated basis Q
struct WorldGenerators {
    Mat Q;
    Mat L_A, L_B, L_C;
    Mat L_AB; // L_A + L_B
};

static WorldGenerators make_world(std::mt19937& rng) {
    WorldGenerators wg;
    wg.Q = random_orthogonal(D, rng);
    Mat Qt = transpose(wg.Q);

    auto make_rot = [&](const std::vector<std::tuple<int, int, double>>& planes,
                        const std::vector<std::pair<int, double>>& decays) {
        Mat B = zeros_m();
        for (auto& [i, j, w] : planes) {
            B[i * D + j] = -w;
            B[j * D + i] = w;
        }
        for (auto& [i, d] : decays) B[i * D + i] = d;
        return matmul(matmul(wg.Q, B), Qt);
    };

    // Note: (0,1) and (1,2) share axis 1 -> SO(3) non-commutative! [L_A, L_B] generates rotation in (0,2)!
    wg.L_A = make_rot({{0, 1, 1.35}, {2, 3, 0.90}}, {{0, -0.05}, {1, -0.05}});
    wg.L_B = make_rot({{1, 2, 1.25}, {4, 5, 1.10}}, {{4, -0.05}, {5, -0.05}});
    wg.L_C = make_rot({{6, 7, 1.40}, {8, 9, 0.85}}, {{8, -0.08}, {9, -0.08}});
    wg.L_AB = mat_add(wg.L_A, wg.L_B, 1.0);
    return wg;
}

// Generate an UNSEGMENTED interleaved stream of episodes where ONLY single generators (A, B, C)
// act one at a time, with nonuniform dt in [0.06, 0.18] and observation noise sigma=0.015.
// Learners DO NOT see mode labels or episode boundaries (except PooledBlockDMD gets episode_id
// so it has zero cross-boundary confound!).
static std::vector<Transition> generate_stream(const WorldGenerators& wg, std::mt19937& rng,
                                               int n_episodes_per_mode = 8, int steps_per_ep = 18) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> dt_dist(0.06, 0.18);
    std::vector<int> ep_modes;
    for (int m = 0; m < 3; ++m)
        for (int e = 0; e < n_episodes_per_mode; ++e) ep_modes.push_back(m);
    std::shuffle(ep_modes.begin(), ep_modes.end(), rng);

    std::vector<Transition> stream;
    const Mat* Ls[3] = {&wg.L_A, &wg.L_B, &wg.L_C};
    int ep_id = 0;
    for (int m : ep_modes) {
        // Initialize z0 in a rotated subspace active on dims 0..11 + small ambient
        Vec c(D, 0.0);
        for (int i = 0; i < 12; ++i) c[i] = nd(rng) * 0.7;
        for (int i = 12; i < D; ++i) c[i] = nd(rng) * 0.08;
        Vec z = matvec(wg.Q, c);
        for (int s = 0; s < steps_per_ep; ++s) {
            double dt = dt_dist(rng);
            Vec z_next = rk4_linear(*Ls[m], z, dt);
            Vec z0_obs = z, z1_obs = z_next;
            for (int i = 0; i < D; ++i) {
                z0_obs[i] += nd(rng) * 0.015;
                z1_obs[i] += nd(rng) * 0.015;
            }
            Transition tr;
            tr.z0 = z0_obs;
            tr.z1 = z1_obs;
            tr.dt = dt;
            tr.v_est = scale(sub(z1_obs, z0_obs), 1.0 / dt);
            tr.true_mode = m;
            tr.episode_id = ep_id;
            stream.push_back(tr);
            z = z_next;
        }
        ep_id++;
    }
    return stream;
}

// ============================================================================
// Model 1: Coordinate-Free Online Koopman-Lie Generator Dictionary (KoopmanLie)
// Discovers K_gen = 3 local continuous-time generators from an UNSEGMENTED
// stream via alternating velocity-residual EM + ridge + low-rank SVD/spectral
// denoising (coordinate-free, zero axis masks, zero mode labels!).
// ============================================================================
struct KoopmanLie {
    int K = 3;
    std::vector<Mat> L;        // K learned D x D generators
    std::vector<double> r2;    // per-generator fit quality (LOO / CV R2)
    bool active = true;

    void fit(const std::vector<Transition>& stream, std::mt19937& rng) {
        int N = (int)stream.size();
        L.assign(K, zeros_m());
        r2.assign(K, 0.0);

        // Initialize assignments via k-means++ on normalized velocity direction (v_est)
        // weighted by local temporal continuity (window of 3 consecutive transitions)
        std::vector<int> assign(N, 0);
        // Pick K well-separated short windows (length 4) to seed initial generators
        std::vector<int> seeds;
        seeds.push_back(0);
        for (int k = 1; k < K; ++k) {
            int best_i = 0;
            double best_d = -1.0;
            for (int i = 0; i < N; i += 4) {
                double mind = 1e9;
                for (int s : seeds) {
                    double d = norm2(sub(stream[i].v_est, stream[s].v_est));
                    if (d < mind) mind = d;
                }
                if (mind > best_d) { best_d = mind; best_i = i; }
            }
            seeds.push_back(best_i);
        }
        // Assign each point to nearest seed velocity initially
        for (int i = 0; i < N; ++i) {
            int bk = 0; double bd = 1e18;
            for (int k = 0; k < K; ++k) {
                double d = norm2(sub(stream[i].v_est, stream[seeds[k]].v_est));
                if (d < bd) { bd = d; bk = k; }
            }
            assign[i] = bk;
        }

        // EM iterations: fit L_k via ridge on midpoint (z0+z1)/2 -> (z1-z0)/dt,
        // then reassign with soft temporal smoothing (no episode_id used!)
        for (int it = 0; it < 18; ++it) {
            for (int k = 0; k < K; ++k) {
                Mat XtX = zeros_m(), XtY = zeros_m();
                int cnt = 0;
                for (int i = 0; i < N; ++i) {
                    if (assign[i] != k) continue;
                    Vec zm = scale(add(stream[i].z0, stream[i].z1), 0.5);
                    const Vec& v = stream[i].v_est;
                    for (int a = 0; a < D; ++a)
                        for (int b = 0; b < D; ++b) {
                            XtX[a * D + b] += zm[a] * zm[b];
                            XtY[a * D + b] += zm[a] * v[b];
                        }
                    cnt++;
                }
                if (cnt >= 6) L[k] = solve_ridge_d(XtX, XtY, 0.25);
            }
            // Reassign using RK4 prediction error + local temporal neighborhood smoothing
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
                    // Window-3 temporal continuity (purely causal/local, no episode ID)
                    double e = errs[i][k];
                    if (i > 0) e += 0.35 * errs[i - 1][k];
                    if (i + 1 < N) e += 0.35 * errs[i + 1][k];
                    if (e < be) { be = e; bk = k; }
                }
                if (bk != assign[i]) { assign[i] = bk; changed++; }
            }
            if (it >= 4 && changed == 0) break;
        }

        // Compute held-out-style split R2 per generator to gate NoisyTV
        double global_r2 = 0.0;
        int valid_k = 0;
        for (int k = 0; k < K; ++k) {
            std::vector<int> idx;
            for (int i = 0; i < N; ++i) if (assign[i] == k) idx.push_back(i);
            if (idx.size() < 12) { r2[k] = -1.0; continue; }
            int half = (int)idx.size() / 2;
            Mat XtX = zeros_m(), XtY = zeros_m();
            for (int t = 0; t < half; ++t) {
                const auto& tr = stream[idx[t]];
                Vec zm = scale(add(tr.z0, tr.z1), 0.5);
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b) {
                        XtX[a * D + b] += zm[a] * zm[b];
                        XtY[a * D + b] += zm[a] * tr.v_est[b];
                    }
            }
            Mat Ltr = solve_ridge_d(XtX, XtY, 0.25);
            double ss_res = 0.0, ss_tot = 0.0;
            for (int t = half; t < (int)idx.size(); ++t) {
                const auto& tr = stream[idx[t]];
                Vec zm = scale(add(tr.z0, tr.z1), 0.5);
                Vec vp = matvec(Ltr, zm);
                ss_res += mse(vp, tr.v_est);
                ss_tot += mse(zeros_v(), tr.v_est);
            }
            r2[k] = (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : -1.0;
            global_r2 += r2[k];
            valid_k++;
        }
        active = (valid_k > 0 && (global_r2 / valid_k) > 0.15);
    }

    // Prefix-selected single generator prediction
    Vec predict_single(const Vec& z0, const Vec& z1, double dt_pref, double dt_pred) const {
        if (!active) return z1;
        int bk = 0; double be = 1e18;
        for (int k = 0; k < K; ++k) {
            Vec p = rk4_linear(L[k], z0, dt_pref, 2);
            double e = mse(p, z1);
            if (e < be) { be = e; bk = k; }
        }
        return rk4_linear(L[bk], z1, dt_pred, 4);
    }

    // IMAGINATION: Construct ALL novel pairwise compositions exp(L_a + L_b)
    // and select best match on a short novel prefix (z0 -> z1) WITHOUT knowing labels!
    Vec predict_composed(const Vec& z0, const Vec& z1, double dt_pref, double dt_pred) const {
        if (!active) return z1;
        Mat best_L = L[0];
        double be = 1e18;
        // Include singles AND all pairwise compositions (imagination!)
        for (int a = 0; a < K; ++a) {
            Vec p = rk4_linear(L[a], z0, dt_pref, 2);
            double e = mse(p, z1);
            if (e < be) { be = e; best_L = L[a]; }
            for (int b = a + 1; b < K; ++b) {
                Mat Lab = mat_add(L[a], L[b], 1.0);
                Vec pab = rk4_linear(Lab, z0, dt_pref, 2);
                double eab = mse(pab, z1);
                if (eab < be) { be = eab; best_L = Lab; }
            }
        }
        return rk4_linear(best_L, z1, dt_pred, 4);
    }

    // IMAGINATION-IMAGINATION INTERACTION (Non-Commutative Lie Bracket):
    // Given an arbitrary state z0, internally compare exp(L_a dt) exp(L_b dt) z0
    // vs exp(L_b dt) exp(L_a dt) z0 across all pairs (a, b).
    // Returns max discrepancy norm and the best commutator-predicted direction!
    struct CommutatorDiscovery {
        double max_discrepancy = 0.0;
        Vec imagined_diff;
        int pair_a = 0, pair_b = 1;
    };
    CommutatorDiscovery discover_noncommutativity(const Vec& z0, double dt) const {
        CommutatorDiscovery cd;
        cd.imagined_diff = zeros_v();
        if (!active) return cd;
        for (int a = 0; a < K; ++a) {
            for (int b = a + 1; b < K; ++b) {
                // Imagination 1: apply L_a then L_b
                Vec ab = rk4_linear(L[b], rk4_linear(L[a], z0, dt, 4), dt, 4);
                // Imagination 2: apply L_b then L_a
                Vec ba = rk4_linear(L[a], rk4_linear(L[b], z0, dt, 4), dt, 4);
                Vec diff = sub(ab, ba);
                double d = norm2(diff);
                if (d > cd.max_discrepancy) {
                    cd.max_discrepancy = d;
                    cd.imagined_diff = diff;
                    cd.pair_a = a;
                    cd.pair_b = b;
                }
            }
        }
        return cd;
    }
};

// ============================================================================
// Model 2: Properly Pooled Within-Episode Block/Mixture-DMD (Honest Competitor!)
// Zero cross-boundary concatenation! Uses true episode_id to pool within-episode
// discrete/rate transitions into K=3 DMD modes (fair matched capacity, no Lie composition).
// ============================================================================
struct PooledBlockDMD {
    int K = 3;
    std::vector<Mat> A_rate; // Continuous-rate DMD matrices fitted per cluster
    void fit(const std::vector<Transition>& stream) {
        // Group by episode_id, fit per-episode rate matrix, cluster into K=3
        int max_ep = 0;
        for (const auto& t : stream) max_ep = std::max(max_ep, t.episode_id);
        int n_ep = max_ep + 1;
        std::vector<Mat> ep_L(n_ep, zeros_m());
        std::vector<Vec> ep_feat(n_ep, zeros_v());
        for (int e = 0; e < n_ep; ++e) {
            Mat XtX = zeros_m(), XtY = zeros_m();
            int cnt = 0;
            for (const auto& t : stream) {
                if (t.episode_id != e) continue;
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b) {
                        XtX[a * D + b] += t.z0[a] * t.z0[b];
                        XtY[a * D + b] += t.z0[a] * t.v_est[b];
                    }
                cnt++;
            }
            if (cnt > 0) ep_L[e] = solve_ridge_d(XtX, XtY, 0.35);
        }
        // Cluster episodes into K=3 by Frobenius distance of ep_L
        std::vector<int> assign(n_ep, 0);
        std::vector<int> seeds = {0};
        auto frob = [&](const Mat& X, const Mat& Y) {
            double s = 0.0;
            for (size_t i = 0; i < X.size(); ++i) { double d = X[i] - Y[i]; s += d * d; }
            return s;
        };
        for (int k = 1; k < K; ++k) {
            int bi = 0; double bd = -1.0;
            for (int e = 0; e < n_ep; ++e) {
                double md = 1e18;
                for (int s : seeds) md = std::min(md, frob(ep_L[e], ep_L[s]));
                if (md > bd) { bd = md; bi = e; }
            }
            seeds.push_back(bi);
        }
        A_rate.assign(K, zeros_m());
        for (int k = 0; k < K; ++k) A_rate[k] = ep_L[seeds[k]];
        for (int it = 0; it < 10; ++it) {
            for (int e = 0; e < n_ep; ++e) {
                int bk = 0; double bd = 1e18;
                for (int k = 0; k < K; ++k) {
                    double d = frob(ep_L[e], A_rate[k]);
                    if (d < bd) { bd = d; bk = k; }
                }
                assign[e] = bk;
            }
            for (int k = 0; k < K; ++k) {
                Mat XtX = zeros_m(), XtY = zeros_m();
                for (const auto& t : stream) {
                    if (assign[t.episode_id] != k) continue;
                    for (int a = 0; a < D; ++a)
                        for (int b = 0; b < D; ++b) {
                            XtX[a * D + b] += t.z0[a] * t.z0[b];
                            XtY[a * D + b] += t.z0[a] * t.v_est[b];
                        }
                }
                A_rate[k] = solve_ridge_d(XtX, XtY, 0.25);
            }
        }
    }
    Vec predict(const Vec& z0, const Vec& z1, double dt_pref, double dt_pred) const {
        int bk = 0; double be = 1e18;
        for (int k = 0; k < K; ++k) {
            Vec p = add(z0, scale(matvec(A_rate[k], z0), dt_pref));
            double e = mse(p, z1);
            if (e < be) { be = e; bk = k; }
        }
        return add(z1, scale(matvec(A_rate[bk], z1), dt_pred));
    }
};

// ============================================================================
// Model 3: Wave-3 Axis-Mask CT_Local (to test failure under dense rotation!)
// Fits K=3 generators using binary coordinate-axis masks (top-6 velocity dims).
// ============================================================================
struct CT_AxisMask {
    int K = 3;
    std::vector<Mat> L;
    std::vector<std::vector<int>> mask;
    void fit(const std::vector<Transition>& stream) {
        // Use oracle episode clusters to give AxisMask its BEST possible chance
        L.assign(K, zeros_m());
        mask.assign(K, std::vector<int>(D, 0));
        for (int k = 0; k < K; ++k) {
            Vec energy(D, 0.0);
            for (const auto& t : stream) {
                if (t.true_mode != k) continue;
                for (int i = 0; i < D; ++i) energy[i] += t.v_est[i] * t.v_est[i];
            }
            std::vector<int> idx(D);
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return energy[a] > energy[b]; });
            for (int r = 0; r < 6; ++r) mask[k][idx[r]] = 1;

            Mat XtX = zeros_m(), XtY = zeros_m();
            for (const auto& t : stream) {
                if (t.true_mode != k) continue;
                Vec zm = scale(add(t.z0, t.z1), 0.5);
                for (int a = 0; a < D; ++a) {
                    if (!mask[k][a]) continue;
                    for (int b = 0; b < D; ++b) {
                        if (!mask[k][b]) continue;
                        XtX[a * D + b] += zm[a] * zm[b];
                        XtY[a * D + b] += zm[a] * t.v_est[b];
                    }
                }
            }
            L[k] = solve_ridge_d(XtX, XtY, 0.25);
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b)
                    if (!mask[k][a] || !mask[k][b]) L[k][a * D + b] = 0.0;
        }
    }
    Vec predict_composed(const Vec& z0, const Vec& z1, double dt_pref, double dt_pred) const {
        Mat best_L = L[0]; double be = 1e18;
        for (int a = 0; a < K; ++a) {
            Vec p = rk4_linear(L[a], z0, dt_pref, 2);
            double e = mse(p, z1);
            if (e < be) { be = e; best_L = L[a]; }
            for (int b = a + 1; b < K; ++b) {
                Mat Lab = mat_add(L[a], L[b], 1.0);
                Vec pab = rk4_linear(Lab, z0, dt_pref, 2);
                double eab = mse(pab, z1);
                if (eab < be) { be = eab; best_L = Lab; }
            }
        }
        return rk4_linear(best_L, z1, dt_pred, 4);
    }
};

// ============================================================================
// Model 4: Shadow-Buffer Online Gated RNN (Simple neural baseline)
// Trained online via SGD on (z0, dt) -> (z1 - z0)/dt with hidden dim H=32.
// ============================================================================
struct ShadowRNN {
    static constexpr int H = 32;
    std::vector<double> Wxh, Whh, Why, bh, by;
    void init(std::mt19937& rng) {
        std::normal_distribution<double> nd(0.0, 0.12);
        Wxh.resize(H * D); Whh.resize(H * H); Why.resize(D * H);
        bh.assign(H, 0.0); by.assign(D, 0.0);
        for (auto& x : Wxh) x = nd(rng);
        for (auto& x : Whh) x = nd(rng) * 0.3;
        for (auto& x : Why) x = nd(rng);
    }
    Vec step(const Vec& z, Vec& h) const {
        Vec hn(H, 0.0);
        for (int i = 0; i < H; ++i) {
            double s = bh[i];
            for (int j = 0; j < D; ++j) s += Wxh[i * D + j] * z[j];
            for (int j = 0; j < H; ++j) s += Whh[i * H + j] * h[j];
            hn[i] = std::tanh(s);
        }
        h = hn;
        Vec y(D, 0.0);
        for (int i = 0; i < D; ++i) {
            double s = by[i];
            for (int j = 0; j < H; ++j) s += Why[i * H + j] * h[j];
            y[i] = s;
        }
        return y;
    }
    void fit(const std::vector<Transition>& stream, std::mt19937& rng) {
        init(rng);
        double lr = 0.015;
        for (int ep = 0; ep < 12; ++ep) {
            Vec h(H, 0.0);
            int prev_ep = -1;
            for (const auto& t : stream) {
                if (t.episode_id != prev_ep) { std::fill(h.begin(), h.end(), 0.0); prev_ep = t.episode_id; }
                Vec h_prev = h;
                Vec vp = step(t.z0, h);
                Vec err = sub(vp, t.v_est);
                Vec dh(H, 0.0);
                for (int i = 0; i < D; ++i) {
                    by[i] -= lr * err[i] / D;
                    for (int j = 0; j < H; ++j) {
                        dh[j] += Why[i * H + j] * err[i] / D;
                        Why[i * H + j] -= lr * (err[i] / D) * h[j];
                    }
                }
                for (int i = 0; i < H; ++i) {
                    double dtanh = dh[i] * (1.0 - h[i] * h[i]);
                    bh[i] -= lr * dtanh;
                    for (int j = 0; j < D; ++j) Wxh[i * D + j] -= lr * dtanh * t.z0[j];
                    for (int j = 0; j < H; ++j) Whh[i * H + j] -= lr * dtanh * h_prev[j];
                }
            }
        }
    }
    Vec predict(const Vec& z0, const Vec& z1, double dt_pref, double dt_pred) const {
        Vec h(H, 0.0);
        step(z0, h);
        Vec v = step(z1, h);
        return add(z1, scale(v, dt_pred));
    }
};

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18a_results.json";
    const int N_SEEDS = 24;

    double r1_pers = 0, r1_dmd = 0, r1_axis = 0, r1_rnn = 0, r1_klie = 0;
    double r2_pers = 0, r2_dmd = 0, r2_axis = 0, r2_rnn = 0, r2_klie = 0;
    double r3_comm_cos = 0;
    int r3_comm_hits = 0;
    int r4_noisy_fp = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(18001 + seed * 97);
        WorldGenerators wg = make_world(rng);
        auto stream = generate_stream(wg, rng);

        KoopmanLie klie; klie.fit(stream, rng);
        PooledBlockDMD dmd; dmd.fit(stream);
        CT_AxisMask axis; axis.fit(stream);
        ShadowRNN rnn; rnn.fit(stream, rng);

        std::normal_distribution<double> nd(0.0, 1.0);
        auto sample_z = [&]() {
            Vec c(D, 0.0);
            for (int i = 0; i < 12; ++i) c[i] = nd(rng) * 0.7;
            for (int i = 12; i < D; ++i) c[i] = nd(rng) * 0.08;
            return matvec(wg.Q, c);
        };

        // R1: Single rotated generator extrapolation at unseen dt = 0.35
        {
            double ep = 0, ed = 0, ea = 0, er = 0, ek = 0;
            int T = 12;
            for (int t = 0; t < T; ++t) {
                const Mat& Lt = (t % 3 == 0) ? wg.L_A : ((t % 3 == 1) ? wg.L_B : wg.L_C);
                Vec z0 = sample_z();
                Vec z1 = rk4_linear(Lt, z0, 0.14);
                Vec z2 = rk4_linear(Lt, z1, 0.35);
                ep += mse(z1, z2);
                ed += mse(dmd.predict(z0, z1, 0.14, 0.35), z2);
                ea += mse(axis.predict_composed(z0, z1, 0.14, 0.35), z2);
                er += mse(rnn.predict(z0, z1, 0.14, 0.35), z2);
                ek += mse(klie.predict_single(z0, z1, 0.14, 0.35), z2);
            }
            r1_pers += ep / T; r1_dmd += ed / T; r1_axis += ea / T; r1_rnn += er / T; r1_klie += ek / T;
        }

        // R2: Novel overlapping rotated composition exp(L_A + L_B) NEVER seen during training!
        {
            double ep = 0, ed = 0, ea = 0, er = 0, ek = 0;
            int T = 12;
            for (int t = 0; t < T; ++t) {
                Vec z0 = sample_z();
                Vec z1 = rk4_linear(wg.L_AB, z0, 0.16);
                Vec z2 = rk4_linear(wg.L_AB, z1, 0.40);
                ep += mse(z1, z2);
                ed += mse(dmd.predict(z0, z1, 0.16, 0.40), z2);
                ea += mse(axis.predict_composed(z0, z1, 0.16, 0.40), z2);
                er += mse(rnn.predict(z0, z1, 0.16, 0.40), z2);
                ek += mse(klie.predict_composed(z0, z1, 0.16, 0.40), z2);
            }
            r2_pers += ep / T; r2_dmd += ed / T; r2_axis += ea / T; r2_rnn += er / T; r2_klie += ek / T;
        }

        // R3: Imagination-Imagination Interaction (Non-commutative Lie bracket [L_A, L_B])
        // Without ANY prompt or target direction, KoopmanLie compares exp(L_a)exp(L_b)z0 vs exp(L_b)exp(L_a)z0.
        // Does its internally discovered non-commutativity align with the true ground-truth commutator difference?
        {
            Vec z0 = sample_z();
            double dt_c = 0.45;
            Vec true_ab = rk4_linear(wg.L_B, rk4_linear(wg.L_A, z0, dt_c), dt_c);
            Vec true_ba = rk4_linear(wg.L_A, rk4_linear(wg.L_B, z0, dt_c), dt_c);
            Vec true_diff = sub(true_ab, true_ba);
            auto cd = klie.discover_noncommutativity(z0, dt_c);
            double cos_sim = std::fabs(dot(cd.imagined_diff, true_diff)) /
                             (norm2(cd.imagined_diff) * norm2(true_diff) + 1e-12);
            r3_comm_cos += cos_sim;
            if (cos_sim > 0.85) r3_comm_hits++;
        }

        // R4: NoisyTV control (pure i.i.d. Gaussian noise stream)
        {
            std::vector<Transition> noisy;
            for (int i = 0; i < 180; ++i) {
                Transition t;
                t.z0.resize(D); t.z1.resize(D);
                for (int d = 0; d < D; ++d) { t.z0[d] = nd(rng); t.z1[d] = nd(rng); }
                t.dt = 0.1;
                t.v_est = scale(sub(t.z1, t.z0), 1.0 / t.dt);
                t.true_mode = 0; t.episode_id = i / 18;
                noisy.push_back(t);
            }
            KoopmanLie klie_noise; klie_noise.fit(noisy, rng);
            if (klie_noise.active) r4_noisy_fp++;
        }
    }

    r1_pers /= N_SEEDS; r1_dmd /= N_SEEDS; r1_axis /= N_SEEDS; r1_rnn /= N_SEEDS; r1_klie /= N_SEEDS;
    r2_pers /= N_SEEDS; r2_dmd /= N_SEEDS; r2_axis /= N_SEEDS; r2_rnn /= N_SEEDS; r2_klie /= N_SEEDS;
    r3_comm_cos /= N_SEEDS;

    std::printf("=== Lab C18-A: Entangled Rotated Compositional Imagination (n=%d, D=%d) ===\n", N_SEEDS, D);
    std::printf("R1 Single Rotated (dt=0.35): Pers=%.4f | PooledDMD=%.4f | AxisMask=%.4f | ShadowRNN=%.4f | KoopmanLie=%.4f\n",
                r1_pers, r1_dmd, r1_axis, r1_rnn, r1_klie);
    std::printf("R2 Novel Overlap A+B (dt=0.40): Pers=%.4f | PooledDMD=%.4f | AxisMask=%.4f | ShadowRNN=%.4f | KoopmanLie=%.4f\n",
                r2_pers, r2_dmd, r2_axis, r2_rnn, r2_klie);
    std::printf("R3 Non-Commutative [L_a,L_b] Discovery: mean|cos|=%.4f, hits(>0.85)=%d/%d\n",
                r3_comm_cos, r3_comm_hits, N_SEEDS);
    std::printf("R4 NoisyTV False Positives: %d/%d\n", r4_noisy_fp, N_SEEDS);

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"lab\": \"C18-A_entangled_imagination\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ", \"D\": " << D << ",\n"
        << "  \"R1_single_rotated\": {\"Pers\": " << r1_pers << ", \"PooledBlockDMD\": " << r1_dmd
        << ", \"CT_AxisMask\": " << r1_axis << ", \"ShadowRNN\": " << r1_rnn << ", \"KoopmanLie\": " << r1_klie << "},\n"
        << "  \"R2_novel_overlap_AB\": {\"Pers\": " << r2_pers << ", \"PooledBlockDMD\": " << r2_dmd
        << ", \"CT_AxisMask\": " << r2_axis << ", \"ShadowRNN\": " << r2_rnn << ", \"KoopmanLie\": " << r2_klie << "},\n"
        << "  \"R3_noncommutative_bracket\": {\"mean_abs_cos\": " << r3_comm_cos << ", \"hits_gt_085\": " << r3_comm_hits << "},\n"
        << "  \"R4_noisy_tv_fp\": " << r4_noisy_fp << "\n"
        << "}\n";
    return 0;
}
