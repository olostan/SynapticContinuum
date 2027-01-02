// c18/labs/lab_c18g_holonomy_curvature_imagination.cpp
// Campaign 18 — Lab C18-G (Host: m5)
// Scientific Question (Differential Geometry — Origin of Questions in Pure Silence):
//   Can an individual with ZERO prediction error on every acquired local map
//   (T_AB: A->B, T_BC: B->C, T_AC: A->C) discover a hidden context/regime split
//   DURING PURE SILENCE purely by computing the imagined loop HOLONOMY DEFECT:
//       H(x) = || T_BC(T_AB(x)) - T_AC(x) ||
//   and use that imagined contradiction to generate a targeted question that
//   identifies the hidden mediating context variable without any external prompt?
//
// Regimes (n=32 seeds, D=16):
//   R1 (Curved / Context-Split World): T_AB, T_BC, T_AC all have ~0 train MSE on
//      their own observed episodes, yet T_BC o T_AB != T_AC because an unobserved
//      latent context shift occurs on the direct path!
//   R2 (Flat / Commuting World): T_BC o T_AB == T_AC (zero holonomy -> MUST stay quiet!).
//   R3 (NoisyTV Triangle): Pure random maps (LOO R2 < 0 -> MUST stay quiet!).
//   R4 (Prospective Payoff): Does holonomy-triggered inquiry along the maximal
//      holonomy eigenvector u_hol beat Random Inquiry and Passive baseline?
//
// Build: clang++ -O3 -std=c++17 c18/labs/lab_c18g_holonomy_curvature_imagination.cpp -o /tmp/lab_c18g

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
static Mat matmul(const Mat& A, const Mat& B) {
    Mat C = zeros_m();
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k)
            for (int j = 0; j < D; ++j) C[i * D + j] += A[i * D + k] * B[k * D + j];
    return C;
}
static Mat outer(const Vec& a, const Vec& b) {
    Mat M = zeros_m();
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) M[i * D + j] = a[i] * b[j];
    return M;
}
static Mat random_ortho(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(D, zeros_v());
    for (int j = 0; j < D; ++j) {
        for (int i = 0; i < D; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) cols[j] = sub(cols[j], scale(cols[k], dot(cols[j], cols[k])));
        cols[j] = scale(cols[j], 1.0 / (norm2(cols[j]) + 1e-12));
    }
    Mat Q = zeros_m();
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) Q[i * D + j] = cols[j][i];
    return Q;
}

static Mat solve_ridge(const std::vector<Vec>& X, const std::vector<Vec>& Y, double lam = 0.05) {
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

static double split_r2(const std::vector<Vec>& X, const std::vector<Vec>& Y) {
    int n = (int)X.size(), h = n / 2;
    std::vector<Vec> Xtr(X.begin(), X.begin() + h), Ytr(Y.begin(), Y.begin() + h);
    Mat W = solve_ridge(Xtr, Ytr, 0.05);
    double sr = 0, st = 0;
    for (int i = h; i < n; ++i) {
        sr += mse(matvec(W, X[i]), Y[i]);
        st += mse(zeros_v(), Y[i]);
    }
    return (st > 1e-12) ? (1.0 - sr / st) : -1.0;
}

// Compute holonomy operator H = W_BC * W_AB - W_AC and its dominant right singular vector u_hol!
static std::pair<double, Vec> holonomy_defect(const Mat& W_AB, const Mat& W_BC, const Mat& W_AC) {
    Mat Comp = matmul(W_BC, W_AB);
    Mat H(D * D);
    for (int i = 0; i < D * D; ++i) H[i] = Comp[i] - W_AC[i];
    // Dominant right singular vector of H via power iteration on H^T H
    Mat HtH = zeros_m();
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
            for (int r = 0; r < D; ++r) HtH[i * D + j] += H[r * D + i] * H[r * D + j];
    Vec v(D, 0.0);
    for (int i = 0; i < D; ++i) v[i] = std::sin(1.9 * (i + 1));
    v = scale(v, 1.0 / norm2(v));
    for (int it = 0; it < 40; ++it) {
        Vec w = matvec(HtH, v);
        double nw = norm2(w); if (nw < 1e-12) break;
        v = scale(w, 1.0 / nw);
    }
    double defect = norm2(matvec(H, v));
    return {defect, v};
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18g_results.json";
    const int N_SEEDS = 32;

    int r1_curved_detected = 0;
    double r1_u_hol_cos = 0;
    int r2_flat_fp = 0;
    int r3_noisy_fp = 0;
    double r4_passive_mse = 0, r4_rand_mse = 0, r4_hol_mse = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(18701 + seed * 97);
        std::normal_distribution<double> nd(0.0, 1.0);

        Mat T_AB = random_ortho(rng);
        Mat T_BC = random_ortho(rng);
        Mat T_AC_flat = matmul(T_BC, T_AB); // Exact commuting triangle!

        // Curved triangle: differs ONLY along a single hidden defect direction u_def!
        Vec u_def(D), v_def(D);
        for (int i = 0; i < D; ++i) { u_def[i] = nd(rng); v_def[i] = nd(rng); }
        u_def = scale(u_def, 1.0 / norm2(u_def));
        v_def = scale(v_def, 1.0 / norm2(v_def));
        Mat T_AC_curved = T_AC_flat;
        Mat delta_M = outer(scale(v_def, 1.4), u_def);
        for (int i = 0; i < D * D; ++i) T_AC_curved[i] += delta_M[i];

        auto gen_pairs = [&](const Mat& T, int n, bool noisy_tv = false) {
            std::vector<Vec> X(n, zeros_v()), Y(n, zeros_v());
            for (int i = 0; i < n; ++i) {
                for (int d = 0; d < D; ++d) X[i][d] = nd(rng);
                if (noisy_tv) {
                    for (int d = 0; d < D; ++d) Y[i][d] = nd(rng);
                } else {
                    Y[i] = matvec(T, X[i]);
                    for (int d = 0; d < D; ++d) Y[i][d] += nd(rng) * 0.02;
                }
            }
            return std::make_pair(X, Y);
        };

        auto [Xab, Yab] = gen_pairs(T_AB, 48);
        auto [Xbc, Ybc] = gen_pairs(T_BC, 48);
        auto [Xac_c, Yac_c] = gen_pairs(T_AC_curved, 48);
        auto [Xac_f, Yac_f] = gen_pairs(T_AC_flat, 48);

        Mat W_AB = solve_ridge(Xab, Yab);
        Mat W_BC = solve_ridge(Xbc, Ybc);
        Mat W_AC_c = solve_ridge(Xac_c, Yac_c);
        Mat W_AC_f = solve_ridge(Xac_f, Yac_f);

        bool struct_ok = (split_r2(Xab, Yab) > 0.3 && split_r2(Xbc, Ybc) > 0.3 && split_r2(Xac_c, Yac_c) > 0.3);

        // R1: Curved triangle detected during PURE SILENCE (zero prediction error on each map!)
        auto [def_c, u_hol] = holonomy_defect(W_AB, W_BC, W_AC_c);
        if (struct_ok && def_c > 0.35) r1_curved_detected++;
        r1_u_hol_cos += std::fabs(dot(u_hol, u_def));

        // R2: Flat commuting triangle -> MUST stay quiet!
        auto [def_f, _f] = holonomy_defect(W_AB, W_BC, W_AC_f);
        if (struct_ok && def_f > 0.35) r2_flat_fp++;

        // R3: NoisyTV triangle -> gated by split_r2 -> MUST stay quiet!
        auto [Xn, Yn] = gen_pairs(T_AB, 48, true);
        if (split_r2(Xn, Yn) > 0.3) r3_noisy_fp++;

        // R4: Prospective payoff — suppose the true world on the direct A->C path has
        //     a hidden regime switch (context = +1 uses T_AC_curved, context = -1 uses T_AC_flat).
        //     Testing ONLY 2 probes along u_hol (the holonomy eigenvector discovered in silence!)
        //     vs 2 random unit probes to diagnose which branch is active!
        //     Measure error in estimating the true path-difference vector (T_BC*T_AB - T_AC_active) * u_def:
        {
            // Suppose active regime is curved (needs to detect discrepancy with 2 noisy probes)
            auto eval_probe_dir = [&](const Vec& pdir) {
                // Probe x = 1.5 * pdir, observe true y_direct = T_AC_curved x + noise (std 0.15)
                Vec x = scale(pdir, 1.5);
                Vec y_obs = matvec(T_AC_curved, x);
                for (int d = 0; d < D; ++d) y_obs[d] += nd(rng) * 0.15;
                // Compare against flat prediction vs curved prediction
                double e_flat = mse(matvec(matmul(W_BC, W_AB), x), y_obs);
                double e_curv = mse(matvec(W_AC_c, x), y_obs);
                // If probe clearly discriminates (e_flat > e_curv + 0.01), choose W_AC_c; else fallback to W_BC*W_AB!
                Mat chosen = (e_flat > e_curv + 0.015) ? W_AC_c : matmul(W_BC, W_AB);
                // Score on held-out test along u_def
                Vec xt = scale(u_def, 1.0);
                return mse(matvec(chosen, xt), matvec(T_AC_curved, xt));
            };
            // Passive: assumes flat composition W_BC * W_AB
            r4_passive_mse += mse(matvec(matmul(W_BC, W_AB), u_def), matvec(T_AC_curved, u_def));
            // Random probe direction
            Vec rdir(D); for (int i = 0; i < D; ++i) rdir[i] = nd(rng);
            rdir = scale(rdir, 1.0 / norm2(rdir));
            r4_rand_mse += eval_probe_dir(rdir);
            // Holonomy-guided probe direction (discovered in silence!)
            r4_hol_mse += eval_probe_dir(u_hol);
        }
    }

    r1_u_hol_cos /= N_SEEDS;
    r4_passive_mse /= N_SEEDS; r4_rand_mse /= N_SEEDS; r4_hol_mse /= N_SEEDS;

    std::printf("=== Lab C18-G: Holonomy Curvature Defect Imagination in Pure Silence (n=%d) ===\n", N_SEEDS);
    std::printf("R1 Curved Triangle Detected in Silence: %d/%d | u_hol alignment |cos|=%.4f\n",
                r1_curved_detected, N_SEEDS, r1_u_hol_cos);
    std::printf("R2 Flat Commuting Triangle FP: %d/%d | R3 NoisyTV FP: %d/%d\n",
                r2_flat_fp, N_SEEDS, r3_noisy_fp, N_SEEDS);
    std::printf("R4 Prospective Discrimination MSE: Passive=%.5f | RandProbe=%.5f | HolonomyProbe=%.5f (%.1fx vs Rand)\n",
                r4_passive_mse, r4_rand_mse, r4_hol_mse, r4_rand_mse / (r4_hol_mse + 1e-12));

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"lab\": \"C18-G_holonomy_curvature_imagination\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ",\n"
        << "  \"R1_curved_detected\": " << r1_curved_detected << ", \"R1_u_hol_cos\": " << r1_u_hol_cos << ",\n"
        << "  \"R2_flat_fp\": " << r2_flat_fp << ", \"R3_noisy_fp\": " << r3_noisy_fp << ",\n"
        << "  \"R4_prospective_mse\": {\"Passive\": " << r4_passive_mse
        << ", \"RandProbe\": " << r4_rand_mse << ", \"HolonomyProbe\": " << r4_hol_mse << "}\n"
        << "}\n";
    return 0;
}
