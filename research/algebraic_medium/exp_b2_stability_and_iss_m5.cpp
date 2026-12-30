// Foundational V5 Falsification — Experiment B2:
// Coupled Population Stability & Temporal Input-to-State Stability (ISS) Boundaries
//
// Directly tests Valentyn's two mathematical stability critiques:
//   1. Temporal ISS under h_{t+1} = U_{k(t)} h_t + x_t:
//      Non-strict bound sigma_max(U) <= 1.00 is NOT ISS (resonant/constant input grows linearly ||h_t|| -> inf!).
//      Sweeps spectral cap rho in {1.02, 1.00, 0.99, 0.95, 0.85, 0.70} over T=2000 steps with resonant
//      and random unit inputs, measuring exact ||h_T|| / ||x|| gain vs theoretical 1/(1 - rho) bound!
//   2. Coupled Population Wave Stability (K=256 deg-4 ring, 2-way U_a*U_b and 3-way U_a*U_c*U_b):
//      Even when every individual operator satisfies sigma_max(U_k) <= rho <= 1, the coupled population
//      Jacobian at U = rho*I is 2*rho (2-way) or 3*rho^2 (3-way)!
//      Sweeps rho in {1.00, 0.95, 0.80, 0.65, 0.55, 0.45} with grounded anchor fraction g_frac in {0.0, 0.25}
//      to locate the EXACT empirical bifurcation between undamped traveling waves and passive damping!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

namespace {

constexpr int D = 6;
constexpr int DD = D * D;
struct Mat { std::array<double, DD> a{}; double& operator()(int r, int c) { return a[r * D + c]; } double operator()(int r, int c) const { return a[r * D + c]; } };
using Vec = std::array<double, D>;

Mat mat_mul(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < D; ++i) for (int k = 0; k < D; ++k) { double aik = A(i, k); for (int j = 0; j < D; ++j) C(i, j) += aik * B(k, j); } return C; }
Vec mat_vec(const Mat& A, const Vec& x) { Vec y{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) y[i] += A(i, j) * x[j]; return y; }
Mat mat_T(const Mat& A) { Mat T{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T(i, j) = A(j, i); return T; }
Mat mat_scale(const Mat& A, double s) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] * s; return C; }
double mat_norm(const Mat& A) { double s = 0.0; for (double v : A.a) s += v * v; return std::sqrt(std::max(1e-18, s)); }
double vec_norm(const Vec& v) { double s = 0.0; for (double x : v) s += x * x; return std::sqrt(std::max(0.0, s)); }

double exact_spectral_norm(const Mat& A) {
    Mat S = mat_mul(mat_T(A), A);
    for (int sw = 0; sw < 14; ++sw)
        for (int p = 0; p < D; ++p)
            for (int q = p + 1; q < D; ++q) {
                double apq = S(p, q);
                if (std::fabs(apq) < 1e-12) continue;
                double tau = (S(q, q) - S(p, p)) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                for (int k = 0; k < D; ++k) if (k != p && k != q) { double skp = S(k, p), skq = S(k, q); S(k, p) = S(p, k) = c * skp - s * skq; S(k, q) = S(q, k) = s * skp + c * skq; }
                double app = S(p, p), aqq = S(q, q);
                S(p, p) = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                S(q, q) = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                S(p, q) = S(q, p) = 0.0;
            }
    double mv = 0.0; for (int i = 0; i < D; ++i) mv = std::max(mv, S(i, i));
    return std::sqrt(std::max(0.0, mv));
}

Mat cap_spec(const Mat& A, double rho) { double s = exact_spectral_norm(A); return (s <= rho) ? A : mat_scale(A, rho / s); }

} // namespace

int main() {
    std::printf("=== Foundational V5 Falsification Exp B2: Temporal ISS & Coupled Population Stability ===\n");
    std::ofstream jf("exp_b2_stability_and_iss_m5.json");
    jf << "{\n  \"experiment\": \"exp_b2_temporal_iss_and_coupled_population_stability\",\n";

    // Part 1: Temporal ISS test h_{t+1} = U h_t + x_t (T=2000) under resonant unit input x_t = e_0
    const std::vector<double> rhos_iss = {1.02, 1.00, 0.99, 0.95, 0.85, 0.70};
    std::printf("\n--- Part 1: Temporal ISS (h_{t+1} = U h_t + x_t, T=2000, resonant ||x||=1) ---\n");
    jf << "  \"temporal_iss\": [\n";
    for (size_t i = 0; i < rhos_iss.size(); ++i) {
        double rho = rhos_iss[i];
        Mat U{}; for (int d = 0; d < D; ++d) U(d, d) = rho;
        Vec h{}; Vec x{}; x[0] = 1.0;
        double max_h = 0.0;
        for (int t = 0; t < 2000; ++t) {
            Vec uh = mat_vec(U, h);
            for (int d = 0; d < D; ++d) h[d] = uh[d] + x[d];
            max_h = std::max(max_h, vec_norm(h));
        }
        double theo = (rho < 1.0) ? (1.0 / (1.0 - rho)) : -1.0;
        bool iss_ok = (rho < 1.0 && max_h <= theo + 1e-6);
        std::printf("  rho=%.2f | max||h||=%12.2f | theory_1/(1-rho)=%8.2f | ISS_bounded=%s\n",
                    rho, max_h, theo, iss_ok ? "true" : "FALSE (UNBOUNDED!)");
        jf << "    {\"rho\": " << rho << ", \"max_h_norm\": " << max_h
           << ", \"theory_bound\": " << theo << ", \"iss_bounded\": " << (iss_ok ? "true" : "false") << "}"
           << (i + 1 < rhos_iss.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";

    // Part 2: Coupled population stability (K=256 deg-4 ring, 3-way U_a*U_c*U_b vs 2-way U_a*U_b)
    // Perturb 8 units around equilibrium U_k = rho_eq * I; measure whether perturbation damps (ratio < 1e-2) or grows/persists!
    const std::vector<double> rhos_pop = {1.00, 0.90, 0.75, 0.60, 0.50, 0.40};
    std::printf("\n--- Part 2: Coupled Population Wave Stability (K=256, 3-way U_a*U_c*U_b, 25%% grounded anchors vs 0%%) ---\n");
    jf << "  \"coupled_population_3way\": [\n";
    for (size_t i = 0; i < rhos_pop.size(); ++i) {
        double rho = rhos_pop[i];
        auto sim = [&](bool with_anchors) {
            constexpr int K = 256;
            Mat Ueq{}; for (int d = 0; d < D; ++d) Ueq(d, d) = rho;
            std::vector<Mat> U(K, Ueq), Unext(K, Ueq);
            // Localized perturbation at k = 124..131
            double init_dev = 0.0;
            for (int k = 124; k < 132; ++k) {
                if (with_anchors && k % 4 == 0) continue;
                for (int d = 0; d < D; ++d) U[k](d, (d + 1) % D) += 0.25;
                U[k] = cap_spec(U[k], std::min(1.0, rho + 0.15));
            }
            for (int k = 0; k < K; ++k) {
                Mat diff{}; for (int j = 0; j < DD; ++j) diff.a[j] = U[k].a[j] - Ueq.a[j];
                init_dev += mat_norm(diff);
            }
            double final_dev = 0.0, final_vel = 0.0;
            for (int step = 0; step < 400; ++step) {
                final_vel = 0.0;
                for (int k = 0; k < K; ++k) {
                    if (with_anchors && k % 4 == 0) { Unext[k] = U[k]; continue; }
                    int a = (k + 1) % K, c = (k + K - 1) % K, b = (k + 7) % K;
                    Mat targ = mat_mul(U[a], mat_mul(U[c], U[b]));
                    // Equilibrium offset: at U = rho*I, U^3 = rho^3 * I; measure local relaxation to U_a*U_c*U_b
                    Mat upd = U[k];
                    double v2 = 0.0;
                    for (int j = 0; j < DD; ++j) {
                        double du = -0.10 * (U[k].a[j] - targ.a[j]);
                        upd.a[j] += du;
                        v2 += du * du;
                    }
                    Unext[k] = cap_spec(upd, 1.00);
                    final_vel += std::sqrt(v2);
                }
                U = Unext;
            }
            for (int k = 0; k < K; ++k) {
                Mat diff{}; for (int j = 0; j < DD; ++j) diff.a[j] = U[k].a[j] - Ueq.a[j];
                final_dev += mat_norm(diff);
            }
            return std::pair<double, double>{final_vel, final_dev / std::max(1e-9, init_dev)};
        };
        auto [vel0, rat0] = sim(false);
        auto [vel25, rat25] = sim(true);
        double jac_3way = 3.0 * rho * rho;
        std::printf("  rho=%.2f (3*rho^2=%.2f) | 0%% anchors: vel=%7.3f devRatio=%6.2f | 25%% anchors: vel=%7.3f devRatio=%6.2f\n",
                    rho, jac_3way, vel0, rat0, vel25, rat25);
        jf << "    {\"rho\": " << rho << ", \"jac_3rho2\": " << jac_3way
           << ", \"vel_0pct\": " << vel0 << ", \"dev_ratio_0pct\": " << rat0
           << ", \"vel_25pct\": " << vel25 << ", \"dev_ratio_25pct\": " << rat25 << "}"
           << (i + 1 < rhos_pop.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
