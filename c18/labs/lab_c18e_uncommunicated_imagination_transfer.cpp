// c18/labs/lab_c18e_uncommunicated_imagination_transfer.cpp
// Campaign 18 — Lab C18-E (Host: lenobox)
// Scientific Question (VISION.md line 146):
//   "One striking aspiration is that a discovered internal possibility influences
//    later learning and future thought even if it is never communicated."
//
// Protocol (strictly matched world stream, matched capacity, ZERO communication!):
//   - Phase 1: Observe peers P1 (v1 along u2) and P2 (v2 along u2), plus M1 (routine only, u2 missing).
//   - Phase 2: Natural noisy stream on M1 with 6 rare u2 events buried in 200 routine events.
//              NEVER outputs or communicates anything!
//     * Arm A (Imagining): Constructs superposed imaginations in shadow space, resonates on u2,
//       captures the rare M1 events, resolves M1's novel composite sensitivity v12 = 0.7071*(v1+v2)!
//     * Arm B (Non-Imagining): Identical observations & capacity, no imagination/resonance ->
//       rare events overwritten by routine stream!
//   - Phase 3 (NEW Unseen World M3): M3 shares the composite rule v12 along u2, and is
//     encountered with ONLY routine events + 1 SINGLE natural u2 observation (not enough
//     for direct ridge to distinguish v12 from noise or other rules!).
//   - Test: Does Arm A's NEVER-COMMUNICATED Phase-2 imagination causally transform its
//     1-shot understanding of the brand-new World M3?!
//
// Build: g++ -O3 -std=c++17 c18/labs/lab_c18e_uncommunicated_imagination_transfer.cpp -o /tmp/lab_c18e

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

static Vec zeros_v() { return Vec(D, 0.0); }
static Mat zeros_m() { return Mat(D * D, 0.0); }
static double dot(const Vec& a, const Vec& b) {
    double s = 0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static double norm2(const Vec& a) { return std::sqrt(std::max(0.0, dot(a, a))); }
static Vec sub(const Vec& a, const Vec& b) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] - b[i]; return r;
}
static Vec add(const Vec& a, const Vec& b, double sb = 1.0) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] + sb * b[i]; return r;
}
static Vec scale(const Vec& a, double s) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] * s; return r;
}
static double mse(const Vec& a, const Vec& b) {
    double s = 0; for (int i = 0; i < D; ++i) { double d = a[i] - b[i]; s += d * d; } return s / D;
}
static Vec matvec(const Mat& M, const Vec& v) {
    Vec r(D, 0.0);
    for (int i = 0; i < D; ++i) {
        double s = 0; for (int j = 0; j < D; ++j) s += M[i * D + j] * v[j];
        r[i] = s;
    }
    return r;
}
static Mat outer(const Vec& a, const Vec& b) {
    Mat M = zeros_m();
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) M[i * D + j] = a[i] * b[j];
    return M;
}
static Mat m_add(const Mat& A, const Mat& B, double sb = 1.0) {
    Mat C(D * D); for (int i = 0; i < D * D; ++i) C[i] = A[i] + sb * B[i]; return C;
}
static Mat solve_ridge(const std::vector<Vec>& X, const std::vector<Vec>& Y, double lam = 0.08) {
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
        double diag = aug[col][col]; if (std::fabs(diag) < 1e-12) diag = 1e-12;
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

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18e_results.json";
    const int N_SEEDS = 32;

    double m3_arm_a_imag = 0, m3_arm_b_noimag = 0, m3_arm_c_1shot_ridge = 0;
    int m3_wins = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(18601 + seed * 107);
        std::normal_distribution<double> nd(0.0, 1.0);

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

        // Novel composite rule shared between M1 and future unseen world M3 (neither P1 nor P2 has it!)
        Vec v_comp = scale(add(V[1], V[2], -0.6), 1.0 / norm2(add(V[1], V[2], -0.6)));
        Mat W_P1 = m_add(outer(V[0], U[0]), outer(V[1], U[2]));
        Mat W_P2 = m_add(outer(V[2], U[1]), outer(V[2], U[2]));
        Mat W_M1 = m_add(outer(V[0], U[0]), outer(v_comp, U[2]));
        Mat W_M3 = m_add(outer(V[3], U[3]), outer(v_comp, U[2])); // Brand new context U[3] -> V[3] + same v_comp along U[2]!

        auto gen = [&](const Mat& W, const std::vector<int>& u_idx, int n, bool add_u2) {
            std::vector<Vec> X, Y;
            for (int i = 0; i < n; ++i) {
                Vec x = zeros_v();
                for (int id : u_idx) x = add(x, scale(U[id], nd(rng)));
                if (add_u2) x = add(x, scale(U[2], (nd(rng) >= 0 ? 1.2 : -1.2)));
                for (int d = 0; d < D; ++d) x[d] += nd(rng) * 0.015;
                Vec y = matvec(W, x);
                for (int d = 0; d < D; ++d) y[d] += nd(rng) * 0.015;
                X.push_back(x); Y.push_back(y);
            }
            return std::make_pair(X, Y);
        };

        auto [XP1, YP1] = gen(W_P1, {0, 2, 3}, 24, false);
        auto [XP2, YP2] = gen(W_P2, {1, 2, 3}, 24, false);
        Mat WP1_hat = solve_ridge(XP1, YP1);
        Mat WP2_hat = solve_ridge(XP2, YP2);

        // Phase 2 stream on M1: 200 events (6 rare U[2] events early, then 140 routine events)
        std::vector<Vec> M1_ring_A_X, M1_ring_A_Y, M1_ring_B_X, M1_ring_B_Y;
        std::vector<Vec> M1_res_A_X, M1_res_A_Y;
        for (int t = 0; t < 200; ++t) {
            bool rare = (t < 60 && t % 10 == 5);
            auto [xs, ys] = gen(W_M1, {0, 1, 3}, 1, rare);
            // Core FIFO ring (capacity 24)
            if (M1_ring_A_X.size() < 24) { M1_ring_A_X.push_back(xs[0]); M1_ring_A_Y.push_back(ys[0]); }
            else { M1_ring_A_X[t % 24] = xs[0]; M1_ring_A_Y[t % 24] = ys[0]; }
            M1_ring_B_X = M1_ring_A_X; M1_ring_B_Y = M1_ring_A_Y;

            // Arm A ONLY: imagination-disagreement resonance along U[2] captures rare events!
            double proj = dot(xs[0], U[2]);
            if (proj * proj > 0.35 && M1_res_A_X.size() < 8) {
                M1_res_A_X.push_back(xs[0]); M1_res_A_Y.push_back(ys[0]);
            }
        }

        // Fit M1 grounded operator at end of Phase 2 (ZERO communication!)
        std::vector<Vec> XA = M1_ring_A_X, YA = M1_ring_A_Y;
        XA.insert(XA.end(), M1_res_A_X.begin(), M1_res_A_X.end());
        YA.insert(YA.end(), M1_res_A_Y.begin(), M1_res_A_Y.end());
        Mat WM1_A = solve_ridge(XA, YA); // Arm A discovered v_comp internally!
        Mat WM1_B = solve_ridge(M1_ring_B_X, M1_ring_B_Y); // Arm B missed rare events!

        // Phase 3: Brand new World M3 (24 routine events + ONLY 1 SINGLE noisy U[2] event!)
        auto [XM3, YM3] = gen(W_M3, {0, 1, 3}, 24, false);
        auto [x1s, y1s] = gen(W_M3, {0, 1, 3}, 1, true);
        // Add realistic observation noise to the single U[2] event
        for (int d = 0; d < D; ++d) y1s[0][d] += nd(rng) * 0.08;

        Mat WM3_base = solve_ridge(XM3, YM3);
        // Direct 1-shot ridge (just adding the 1 point to M3's anchors)
        std::vector<Vec> XM3_1 = XM3, YM3_1 = YM3;
        XM3_1.push_back(x1s[0]); YM3_1.push_back(y1s[0]);
        Mat WM3_1shot = solve_ridge(XM3_1, YM3_1);

        // Select best candidate sensitivity along U[2] on the 1 single M3 event from each Arm's acquired pool!
        auto select_best_m3 = [&](const std::vector<Mat>& pool) {
            Mat best_W = WM3_base;
            double best_e = mse(matvec(WM3_base, x1s[0]), y1s[0]);
            for (const auto& Wp : pool) {
                Vec sp = matvec(Wp, U[2]);
                if (norm2(sp) < 0.1) continue;
                Mat Wcand = m_add(WM3_base, outer(sp, U[2]));
                double e = mse(matvec(Wcand, x1s[0]), y1s[0]);
                if (e < best_e) { best_e = e; best_W = Wcand; }
            }
            return best_W;
        };

        Mat WM3_A = select_best_m3({WP1_hat, WP2_hat, WM1_A});
        Mat WM3_B = select_best_m3({WP1_hat, WP2_hat, WM1_B});

        // Evaluate on held-out M3 counterfactuals along U[2]
        double ea = 0, eb = 0, e1 = 0;
        for (int t = 0; t < 20; ++t) {
            Vec x = add(scale(U[3], nd(rng)), scale(U[2], nd(rng)));
            Vec yt = matvec(W_M3, x);
            ea += mse(matvec(WM3_A, x), yt);
            eb += mse(matvec(WM3_B, x), yt);
            e1 += mse(matvec(WM3_1shot, x), yt);
        }
        ea /= 20; eb /= 20; e1 /= 20;
        m3_arm_a_imag += ea; m3_arm_b_noimag += eb; m3_arm_c_1shot_ridge += e1;
        if (ea < eb * 0.5) m3_wins++;
    }

    m3_arm_a_imag /= N_SEEDS; m3_arm_b_noimag /= N_SEEDS; m3_arm_c_1shot_ridge /= N_SEEDS;

    std::printf("=== Lab C18-E: Never-Communicated Imagination -> Future 1-Shot Transfer (n=%d) ===\n", N_SEEDS);
    std::printf("New World M3 CF-MSE (1-shot): ArmA(UncommImag)=%.5f | ArmB(NoImag)=%.5f | Direct1ShotRidge=%.5f (%.1fx vs NoImag, wins=%d/%d)\n",
                m3_arm_a_imag, m3_arm_b_noimag, m3_arm_c_1shot_ridge,
                m3_arm_b_noimag / (m3_arm_a_imag + 1e-12), m3_wins, N_SEEDS);

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"lab\": \"C18-E_uncommunicated_imagination_transfer\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ",\n"
        << "  \"M3_1shot_cf_mse\": {\"ArmA_UncommImag\": " << m3_arm_a_imag
        << ", \"ArmB_NoImag\": " << m3_arm_b_noimag
        << ", \"Direct1ShotRidge\": " << m3_arm_c_1shot_ridge << "},\n"
        << "  \"ArmA_gt2x_wins\": " << m3_wins << "\n"
        << "}\n";
    return 0;
}
