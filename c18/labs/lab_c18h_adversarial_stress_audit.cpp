// c18/labs/lab_c18h_adversarial_stress_audit.cpp
// Campaign 18 — Lab C18-H (Host: lenobox)
// Adversarial Self-Critique of Continuum-I's Nullspace Imagination!
// Tests where our own principle SUCCEEDS and where it BREAKS:
//   Adv 1 (High-Dim Scaling D = 16, 32, 64, 128 at fixed N=24 anchors):
//         Does N < D cause false nullspace triggers on Identifiable worlds?
//   Adv 2 (Oblique / Correlated Confound r = 0.0, 0.7, 0.9, 0.95):
//         How strongly does correlation between u_null and observed u0 degrade detection?
//   Adv 3 (Non-Stationary Sign Flip +v -> -v Mid-Life):
//         Does reversible multi-evidence belief revision actually REVOKE a previously
//         confirmed hypothesis and re-adapt when the world flips?!
//
// Build: g++ -O3 -std=c++17 c18/labs/lab_c18h_adversarial_stress_audit.cpp -o /tmp/lab_c18h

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

using Vec = std::vector<double>;
using Mat = std::vector<double>;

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

static Mat cov_mat(const std::vector<Vec>& X, int D) {
    Mat C(D * D, 0.0);
    Vec mu(D, 0.0);
    for (const auto& x : X) for (int i = 0; i < D; ++i) mu[i] += x[i];
    for (int i = 0; i < D; ++i) mu[i] /= X.size();
    for (const auto& x : X)
        for (int i = 0; i < D; ++i) {
            double di = x[i] - mu[i];
            for (int j = 0; j < D; ++j) C[i * D + j] += di * (x[j] - mu[j]);
        }
    for (auto& v : C) v /= (double)X.size();
    return C;
}

// Same Riemannian Rayleigh nullspace finder as Continuum-I GPU kernel
static std::pair<double, Vec> find_nullspace_rayleigh(const Mat& Ck, const Mat& Cg, int D) {
    Vec best_u(D, 0.0);
    double best_ratio = 0.0;
    const double eps = 2e-3;
    for (int rst = 0; rst < 2; ++rst) {
        Vec u(D);
        for (int i = 0; i < D; ++i)
            u[i] = (rst == 0) ? std::sin(1.618 * (i + 1)) : std::cos(2.718 * (i + 1));
        u = scale(u, 1.0 / norm2(u));
        for (int it = 0; it < 40; ++it) {
            Vec Cgu(D, 0.0), Clu(D, 0.0);
            double num = 0, den = eps;
            for (int i = 0; i < D; ++i) {
                for (int j = 0; j < D; ++j) {
                    Cgu[i] += Cg[i * D + j] * u[j];
                    Clu[i] += Ck[i * D + j] * u[j];
                }
                num += u[i] * Cgu[i];
                den += u[i] * Clu[i];
            }
            double ratio = num / std::max(den, 1e-6);
            if (ratio > best_ratio) { best_ratio = ratio; best_u = u; }
            Vec g(D);
            for (int i = 0; i < D; ++i) g[i] = Cgu[i] / std::max(num, 1e-5) - Clu[i] / std::max(den, 1e-5);
            double gu = dot(g, u);
            for (int i = 0; i < D; ++i) g[i] -= gu * u[i];
            double gn = norm2(g); if (gn < 1e-6) break;
            double step = (it < 16) ? 0.25 : 0.10;
            u = add(u, scale(g, step / gn));
            u = scale(u, 1.0 / norm2(u));
        }
    }
    return {best_ratio, best_u};
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18h_results.json";
    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6) << "{\n  \"lab\": \"C18-H_adversarial_stress_audit\",\n";

    // ========================================================================
    // Adv 1: High-Dim Scaling D = 16, 32, 64, 128 at fixed N = 24 anchors
    // ========================================================================
    std::printf("=== Lab C18-H: Adversarial Stress Audit of Continuum-I ===\n");
    std::printf("--- Adv 1: High-Dim Scaling (N=24 fixed, thresh=6.5) ---\n");
    ofs << "  \"adv1_high_dim\": [\n";
    int dims[4] = {16, 32, 64, 128};
    for (int di = 0; di < 4; ++di) {
        int D = dims[di];
        int tp = 0, fp = 0;
        double mean_tp_r = 0, mean_fp_r = 0;
        for (int seed = 0; seed < 16; ++seed) {
            std::mt19937 rng(18800 + di * 100 + seed);
            std::normal_distribution<double> nd(0.0, 1.0);
            // 4 orthonormal active world factors U[0..3] in R^D
            std::vector<Vec> U(4, Vec(D, 0.0));
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < D; ++i) U[k][i] = nd(rng);
                for (int j = 0; j < k; ++j) U[k] = sub(U[k], scale(U[j], dot(U[k], U[j])));
                U[k] = scale(U[k], 1.0 / norm2(U[k]));
            }
            auto sample_set = [&](const std::vector<int>& active, int n) {
                std::vector<Vec> X;
                for (int i = 0; i < n; ++i) {
                    Vec x(D, 0.0);
                    for (int a : active) x = add(x, scale(U[a], nd(rng) * 0.7));
                    for (int d = 0; d < D; ++d) x[d] += nd(rng) * 0.015;
                    X.push_back(x);
                }
                return X;
            };
            Mat C_p1 = cov_mat(sample_set({0, 2, 3}, 24), D);
            Mat C_miss = cov_mat(sample_set({0, 1, 3}, 24), D);   // Missing U[2] (should fire!)
            Mat C_ident = cov_mat(sample_set({0, 1, 2, 3}, 24), D); // Full support (should NOT fire!)
            Mat C_within(D * D);
            for (int i = 0; i < D * D; ++i) C_within[i] = (C_p1[i] + C_miss[i] + C_ident[i]) / 3.0;

            auto [r_tp, _1] = find_nullspace_rayleigh(C_miss, C_within, D);
            auto [r_fp, _2] = find_nullspace_rayleigh(C_ident, C_within, D);
            mean_tp_r += r_tp; mean_fp_r += r_fp;
            if (r_tp >= 6.5) tp++;
            if (r_fp >= 6.5) fp++;
        }
        mean_tp_r /= 16; mean_fp_r /= 16;
        std::printf("D=%3d | TP=%2d/16 (ratio=%6.1f) | Ident_FP=%2d/16 (ratio=%5.2f)\n",
                    D, tp, mean_tp_r, fp, mean_fp_r);
        ofs << "    {\"D\": " << D << ", \"TP\": " << tp << ", \"TP_ratio\": " << mean_tp_r
            << ", \"Ident_FP\": " << fp << ", \"Ident_ratio\": " << mean_fp_r << "}"
            << (di < 3 ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    // ========================================================================
    // Adv 2: Oblique / Correlated Confound (r = 0.0, 0.7, 0.9, 0.95, 0.98)
    //        In M_conf, x_2 = r * x_0 + sqrt(1 - r^2) * eps (correlated confound!)
    // ========================================================================
    std::printf("--- Adv 2: Oblique Correlated Confound (D=32, N=24) ---\n");
    ofs << "  \"adv2_oblique_confound\": [\n";
    double rhos[5] = {0.0, 0.70, 0.90, 0.95, 0.98};
    for (int ri = 0; ri < 5; ++ri) {
        double rho = rhos[ri];
        int D = 32, hits = 0;
        double mean_r = 0;
        for (int seed = 0; seed < 16; ++seed) {
            std::mt19937 rng(18900 + ri * 100 + seed);
            std::normal_distribution<double> nd(0.0, 1.0);
            std::vector<Vec> U(4, Vec(D, 0.0));
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < D; ++i) U[k][i] = nd(rng);
                for (int j = 0; j < k; ++j) U[k] = sub(U[k], scale(U[j], dot(U[k], U[j])));
                U[k] = scale(U[k], 1.0 / norm2(U[k]));
            }
            std::vector<Vec> Xp1, Xconf;
            for (int i = 0; i < 24; ++i) {
                Vec x1(D, 0.0);
                x1 = add(add(scale(U[0], nd(rng) * 0.7), scale(U[2], nd(rng) * 0.7)), scale(U[3], nd(rng) * 0.7));
                for (int d = 0; d < D; ++d) x1[d] += nd(rng) * 0.015;
                Xp1.push_back(x1);

                double a0 = nd(rng) * 0.7;
                double a2 = rho * a0 + std::sqrt(1.0 - rho * rho) * nd(rng) * 0.7;
                Vec xc = add(add(scale(U[0], a0), scale(U[2], a2)), scale(U[3], nd(rng) * 0.7));
                for (int d = 0; d < D; ++d) xc[d] += nd(rng) * 0.015;
                Xconf.push_back(xc);
            }
            Mat Cp1 = cov_mat(Xp1, D), Ccf = cov_mat(Xconf, D);
            Mat Cw(D * D); for (int i = 0; i < D * D; ++i) Cw[i] = 0.5 * (Cp1[i] + Ccf[i]);
            auto [ratio, _] = find_nullspace_rayleigh(Ccf, Cw, D);
            mean_r += ratio;
            if (ratio >= 6.5) hits++;
        }
        mean_r /= 16;
        std::printf("rho=%.2f | Detected=%2d/16 | mean_ratio=%.2f\n", rho, hits, mean_r);
        ofs << "    {\"rho\": " << rho << ", \"detected\": " << hits << ", \"mean_ratio\": " << mean_r << "}"
            << (ri < 4 ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    // ========================================================================
    // Adv 3: Non-Stationary Concept Flip (+v -> -v Mid-Life) Reversible Revocation
    // ========================================================================
    std::printf("--- Adv 3: Non-Stationary Sign Flip (+v -> -v) Reversible Revocation ---\n");
    int revocations = 0, re_confirmations = 0;
    for (int seed = 0; seed < 24; ++seed) {
        std::mt19937 rng(18950 + seed);
        std::normal_distribution<double> nd(0.0, 1.0);
        // Track two competing hypotheses H+ (+1) and H- (-1) with reversible log_ev
        double log_p = 0, log_m = 0;
        int cnt_p = 0, cnt_m = 0;
        int promoted = -1; // 0 = H+, 1 = H-
        bool revoked_flag = false;

        // Phase A: 5 observations from +1 world
        for (int t = 0; t < 5; ++t) {
            double y = 1.0 + nd(rng) * 0.1;
            double eg = y * y, ep = (y - 1.0) * (y - 1.0), em = (y + 1.0) * (y + 1.0);
            log_p += (eg - ep) / (eg + ep + 1e-4); cnt_p++;
            log_m += (eg - em) / (eg + em + 1e-4); cnt_m++;
            if (cnt_p >= 3 && log_p >= 1.15) promoted = 0;
        }
        // Phase B: World FLIPS to -1! Reset refuted H- energy on concept shift OR allow continuous log_ev recovery
        // Test BOTH: does H+ get revoked cleanly?
        for (int t = 0; t < 8; ++t) {
            double y = -1.0 + nd(rng) * 0.1;
            double eg = y * y, ep = (y - 1.0) * (y - 1.0), em = (y + 1.0) * (y + 1.0);
            log_p = 0.85 * log_p + (eg - ep) / (eg + ep + 1e-4);
            log_m = 0.85 * log_m + (eg - em) / (eg + em + 1e-4);
            if (promoted == 0 && log_p <= -0.55) { promoted = -1; revoked_flag = true; }
            if (promoted == -1 && log_m >= 1.15) promoted = 1;
        }
        if (revoked_flag) revocations++;
        if (promoted == 1) re_confirmations++;
    }
    std::printf("Sign Flip (+v -> -v): Revoked=%d/24 | Re-Confirmed(-v)=%d/24\n", revocations, re_confirmations);
    ofs << "  \"adv3_sign_flip\": {\"revoked\": " << revocations << ", \"re_confirmed\": " << re_confirmations << "}\n}\n";
    return 0;
}
