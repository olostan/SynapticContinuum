// c18/labs/lab_c18b_v2_wrong_imagination_resonance.cpp
// Campaign 18 — Lab C18-B v2 (Host: lenobox)
// Scientific Question:
//   What if EVERY SINGLE imagined hypothesis constructed by the individual is WRONG?!
//   Can the INTERACTION (disagreement tensor U_k = sum (H_a - H_b)^T (H_a - H_b))
//   among WRONG imagined possibilities STILL generate an attentional resonance filter
//   s_k(x) = x^T U_k x that catches rare naturally-arriving disambiguating events in a
//   noisy continuous stream (ZERO Q&A oracle!), refutes its own wrong imaginations,
//   learns the true novel rule, satiates (U_k -> 0), and unlocks Q2?
//
// Compares (matched stream, matched capture capacity B_cap = 8 out of 400 stream events):
//   1. WrongImag_Resonance: Constructs WRONG imaginations along local nullspace u_null,
//      computes imagination-disagreement tensor U_k, captures top-resonating natural
//      stream events into its grounded episodic anchor ring, refits grounded operator!
//   2. Passive_FIFO: Standard recency ring (no imagination-guided attention).
//   3. Random_Capture: Same B_cap = 8 capture budget, uniform random selection.
//   4. SingleImag_NoInteract: Only 1 imagination (no imagination-imagination disagreement -> U_k = 0).
//
// Build: g++ -O3 -std=c++17 c18/labs/lab_c18b_v2_wrong_imagination_resonance.cpp -o /tmp/lab_c18b_v2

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

static constexpr int D = 16;
using Vec = std::vector<double>;
using Mat = std::vector<double>;

static Vec zeros_v(int d = D) { return Vec(d, 0.0); }
static Mat zeros_m(int d = D) { return Mat(d * d, 0.0); }
static double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s;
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
    double s = 0.0; for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; s += d * d; }
    return s / (double)a.size();
}
static Vec matvec(const Mat& M, const Vec& v, int d = D) {
    Vec r(d, 0.0);
    for (int i = 0; i < d; ++i) {
        double s = 0.0; for (int j = 0; j < d; ++j) s += M[i * d + j] * v[j];
        r[i] = s;
    }
    return r;
}
static Mat outer(const Vec& a, const Vec& b) {
    Mat M = zeros_m();
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) M[i * D + j] = a[i] * b[j];
    return M;
}
static Mat solve_ridge(const std::vector<Vec>& X, const std::vector<Vec>& Y, double lam) {
    Mat XtX = zeros_m(), XtY = zeros_m();
    for (size_t n = 0; n < X.size(); ++n)
        for (int a = 0; a < D; ++a) for (int b = 0; b < D; ++b) {
            XtX[a * D + b] += X[n][a] * X[n][b];
            XtY[a * D + b] += X[n][a] * Y[n][b];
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
    Mat W = zeros_m();
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) W[i * D + j] = aug[j][D + i];
    return W;
}

static Mat cov_mat(const std::vector<Vec>& X) {
    Mat C = zeros_m();
    if (X.empty()) return C;
    Vec mu = zeros_v();
    for (const auto& x : X) mu = add(mu, x);
    mu = scale(mu, 1.0 / X.size());
    for (const auto& x : X) {
        Vec d = sub(x, mu);
        for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) C[i * D + j] += d[i] * d[j];
    }
    for (auto& v : C) v /= (double)X.size();
    return C;
}

static std::pair<double, Vec> find_nullspace_dir(const Mat& C_k, const Mat& C_g) {
    std::vector<std::vector<double>> aug(D, std::vector<double>(2 * D, 0.0));
    double eps = 1e-3;
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
        aug[i][j] = C_k[i * D + j] + (i == j ? eps : 0.0);
        aug[i][D + j] = (i == j ? 1.0 : 0.0);
    }
    for (int col = 0; col < D; ++col) {
        int piv = col;
        for (int r = col + 1; r < D; ++r)
            if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
        std::swap(aug[col], aug[piv]);
        double diag = aug[col][col];
        for (int j = col; j < 2 * D; ++j) aug[col][j] /= diag;
        for (int r = 0; r < D; ++r) {
            if (r == col) continue;
            double f = aug[r][col];
            for (int j = col; j < 2 * D; ++j) aug[r][j] -= f * aug[col][j];
        }
    }
    Mat InvCk = zeros_m();
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) InvCk[i * D + j] = aug[i][D + j];
    Mat M = zeros_m();
    for (int i = 0; i < D; ++i) for (int k = 0; k < D; ++k) for (int j = 0; j < D; ++j)
        M[i * D + j] += InvCk[i * D + k] * C_g[k * D + j];
    Vec v(D, 0.0);
    for (int i = 0; i < D; ++i) v[i] = std::cos(2.3 * (i + 1));
    v = scale(v, 1.0 / (norm2(v) + 1e-12));
    for (int it = 0; it < 50; ++it) {
        Vec w = matvec(M, v);
        double nw = norm2(w); if (nw < 1e-12) break;
        v = scale(w, 1.0 / nw);
    }
    double ratio = dot(v, matvec(C_g, v)) / (dot(v, matvec(C_k, v)) + 1e-3);
    return {ratio, v};
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18b_v2_results.json";
    const int N_SEEDS = 24;

    double mse_passive = 0, mse_random = 0, mse_single_imag = 0, mse_wrong_imag_res = 0;
    double rare_recall_res = 0, rare_recall_rand = 0;
    double satiation_ratio = 0;
    int all_imag_wrong_verified = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(18301 + seed * 101);
        std::normal_distribution<double> nd(0.0, 1.0);

        // Random orthonormal basis U[0..3] and output basis V[0..3]
        std::vector<Vec> U(4, zeros_v()), V(4, zeros_v());
        for (int k = 0; k < 4; ++k) {
            for (int i = 0; i < D; ++i) { U[k][i] = nd(rng); V[k][i] = nd(rng); }
            for (int j = 0; j < k; ++j) {
                U[k] = sub(U[k], scale(U[j], dot(U[k], U[j])));
                V[k] = sub(V[k], scale(V[j], dot(V[k], V[j])));
            }
            U[k] = scale(U[k], 1.0 / norm2(U[k]));
            V[k] = scale(V[k], 1.0 / norm2(V[k]));
        }

        // Peer P1 has sensitivity V[1] along u2.
        // True rule of M1 has sensitivity V[3] (COMPLETELY ORTHOGONAL to V[1] and V[2]!) along u2!
        // So EVERY imagined hypothesis built from P1 (V[1]) or P2 (V[2]) is 100% WRONG!
        Mat W_true = zeros_m();
        {
            Mat A = outer(V[0], U[0]), B = outer(V[3], U[2]);
            for (size_t i = 0; i < W_true.size(); ++i) W_true[i] = A[i] + B[i];
        }

        // Initial grounded experience of M1 (only u0, u1, u3 — u2 is in nullspace!)
        std::vector<Vec> X_init, Y_init, X_glob;
        for (int i = 0; i < 32; ++i) {
            Vec x = add(add(scale(U[0], nd(rng)), scale(U[1], nd(rng))), scale(U[3], nd(rng)));
            for (int d = 0; d < D; ++d) x[d] += nd(rng) * 0.01;
            Vec y = matvec(W_true, x);
            for (int d = 0; d < D; ++d) y[d] += nd(rng) * 0.01;
            X_init.push_back(x); Y_init.push_back(y); X_glob.push_back(x);
        }
        // Global experience includes u2 (from other worlds P1, P2)
        for (int i = 0; i < 64; ++i) {
            Vec x = add(add(scale(U[0], nd(rng)), scale(U[2], nd(rng))), scale(U[3], nd(rng)));
            X_glob.push_back(x);
        }

        Mat W_init = solve_ridge(X_init, Y_init, 0.05);
        Mat C_k = cov_mat(X_init), C_g = cov_mat(X_glob);
        auto [ratio_pre, u_null] = find_nullspace_dir(C_k, C_g);

        // Construct TWO WRONG imaginations along u_null:
        // H1 uses V[1] (wrong!), H2 uses V[2] (wrong!) — both orthogonal to true V[3]!
        Mat H1 = W_init, H2 = W_init;
        Mat d1 = outer(V[1], u_null), d2 = outer(V[2], u_null);
        for (size_t i = 0; i < H1.size(); ++i) { H1[i] += d1[i]; H2[i] += d2[i]; }

        // Verify both H1 and H2 are genuinely WRONG on u2!
        double e_h1 = mse(matvec(H1, U[2]), matvec(W_true, U[2]));
        double e_h2 = mse(matvec(H2, U[2]), matvec(W_true, U[2]));
        if (e_h1 > 0.08 && e_h2 > 0.08) all_imag_wrong_verified++;

        // Imagination-Imagination Disagreement Tensor: U_k = (H1 - H2)^T (H1 - H2)
        Mat diff_H(D * D, 0.0);
        for (size_t i = 0; i < diff_H.size(); ++i) diff_H[i] = H1[i] - H2[i];
        Mat U_tens = zeros_m();
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) {
                double s = 0;
                for (int r = 0; r < D; ++r) s += diff_H[r * D + i] * diff_H[r * D + j];
                U_tens[i * D + j] = s;
            }

        // Now run a 400-step natural noisy stream (ZERO oracle!):
        // 392 routine events (only u0, u1, u3) + 8 RARE naturally-arriving disambiguating events (with u2!)
        // Each learner has a bounded capture budget B_cap = 8 slots to add to its grounded anchors!
        const int N_STREAM = 400;
        const int B_CAP = 8;
        std::vector<Vec> S_x(N_STREAM), S_y(N_STREAM);
        std::vector<int> is_rare(N_STREAM, 0);
        std::vector<int> perm(N_STREAM); std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int r = 0; r < 8; ++r) is_rare[perm[r]] = 1;

        for (int t = 0; t < N_STREAM; ++t) {
            Vec x = add(add(scale(U[0], nd(rng)), scale(U[1], nd(rng))), scale(U[3], nd(rng)));
            if (is_rare[t]) x = add(x, scale(U[2], (nd(rng) >= 0 ? 1.5 : -1.5)));
            for (int d = 0; d < D; ++d) x[d] += nd(rng) * 0.01;
            Vec y = matvec(W_true, x);
            for (int d = 0; d < D; ++d) y[d] += nd(rng) * 0.01;
            S_x[t] = x; S_y[t] = y;
        }

        auto eval_cf = [&](const Mat& W) {
            double e = 0.0;
            for (int t = 0; t < 20; ++t) {
                Vec x = add(scale(U[0], nd(rng)), scale(U[2], nd(rng)));
                e += mse(matvec(W, x), matvec(W_true, x));
            }
            return e / 20.0;
        };

        // 1. WrongImag_Resonance: scores every natural event by s(x) = x^T U_tens x (NO target y used!)
        //    Captures top-8 resonating events into its grounded anchor ring and refits!
        {
            std::vector<std::pair<double, int>> scored(N_STREAM);
            for (int t = 0; t < N_STREAM; ++t) {
                double s = dot(S_x[t], matvec(U_tens, S_x[t]));
                scored[t] = {s, t};
            }
            std::sort(scored.begin(), scored.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::vector<Vec> Xc = X_init, Yc = Y_init;
            int rare_caught = 0;
            for (int k = 0; k < B_CAP; ++k) {
                int idx = scored[k].second;
                Xc.push_back(S_x[idx]); Yc.push_back(S_y[idx]);
                if (is_rare[idx]) rare_caught++;
            }
            rare_recall_res += (double)rare_caught / 8.0;
            Mat W_new = solve_ridge(Xc, Yc, 0.05);
            mse_wrong_imag_res += eval_cf(W_new);

            // Check satiation: after capturing those natural events, does nullspace ratio drop?
            auto [ratio_post, _] = find_nullspace_dir(cov_mat(Xc), C_g);
            satiation_ratio += ratio_post / (ratio_pre + 1e-12);
        }

        // 2. Passive_FIFO: takes last 8 events of stream
        {
            std::vector<Vec> Xc = X_init, Yc = Y_init;
            for (int t = N_STREAM - B_CAP; t < N_STREAM; ++t) { Xc.push_back(S_x[t]); Yc.push_back(S_y[t]); }
            mse_passive += eval_cf(solve_ridge(Xc, Yc, 0.05));
        }

        // 3. Random_Capture: takes 8 uniform random events
        {
            std::vector<int> ridx(N_STREAM); std::iota(ridx.begin(), ridx.end(), 0);
            std::shuffle(ridx.begin(), ridx.end(), rng);
            std::vector<Vec> Xc = X_init, Yc = Y_init;
            int rare_caught = 0;
            for (int k = 0; k < B_CAP; ++k) {
                Xc.push_back(S_x[ridx[k]]); Yc.push_back(S_y[ridx[k]]);
                if (is_rare[ridx[k]]) rare_caught++;
            }
            rare_recall_rand += (double)rare_caught / 8.0;
            mse_random += eval_cf(solve_ridge(Xc, Yc, 0.05));
        }

        // 4. SingleImag_NoInteract: only 1 imagination H1, no disagreement -> no resonance capture
        mse_single_imag += eval_cf(W_init);
    }

    mse_passive /= N_SEEDS; mse_random /= N_SEEDS;
    mse_single_imag /= N_SEEDS; mse_wrong_imag_res /= N_SEEDS;
    rare_recall_res /= N_SEEDS; rare_recall_rand /= N_SEEDS;
    satiation_ratio /= N_SEEDS;

    std::printf("=== Lab C18-B v2: Productive WRONG Imaginations + Zero-Oracle Resonance (n=%d) ===\n", N_SEEDS);
    std::printf("All Initial Imaginations Verified WRONG: %d/%d\n", all_imag_wrong_verified, N_SEEDS);
    std::printf("Rare Event Capture Recall (8/400 stream): Random=%.3f | WrongImag_Resonance=%.3f\n",
                rare_recall_rand, rare_recall_res);
    std::printf("Post-Stream CF-MSE: Passive=%.5f | Random=%.5f | SingleImag(NoInteract)=%.5f | WrongImag_Resonance=%.5f (%.1fx vs Rand)\n",
                mse_passive, mse_random, mse_single_imag, mse_wrong_imag_res,
                mse_random / (mse_wrong_imag_res + 1e-12));
    std::printf("Post-Resolution Nullspace Satiation (ratio_post/ratio_pre): %.4f\n", satiation_ratio);

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"lab\": \"C18-B_v2_wrong_imagination_resonance\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ",\n"
        << "  \"all_imag_wrong_verified\": " << all_imag_wrong_verified << ",\n"
        << "  \"rare_recall\": {\"Random\": " << rare_recall_rand << ", \"WrongImag_Resonance\": " << rare_recall_res << "},\n"
        << "  \"cf_mse\": {\"Passive\": " << mse_passive << ", \"Random\": " << mse_random
        << ", \"SingleImag_NoInteract\": " << mse_single_imag << ", \"WrongImag_Resonance\": " << mse_wrong_imag_res << "},\n"
        << "  \"satiation_ratio\": " << satiation_ratio << "\n"
        << "}\n";
    return 0;
}
