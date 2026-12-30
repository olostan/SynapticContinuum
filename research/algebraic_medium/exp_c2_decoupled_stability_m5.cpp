// Foundational V5 Research — Experiment C2:
// Decoupling Representational Operator Geometry (Exact Isometry sigma_max = 1.00) from
// Activity Propagation Stability (Smooth Dissipative State Map phi(z) = z / sqrt(1 + ||z||^2 / R_max^2))
//
// Directly tests Valentyn's insight:
//   "Products of strictly contractive operators vanish exponentially with depth. Stability of local
//    activity propagation may be achievable without unnecessarily restricting the representational
//    properties of the transformations themselves."
//
// Compares THREE regimes:
//   1. STRICT_CONTRACTION (rho = 0.90 on U, linear h_{t+1} = U h_t + x_t):
//        Temporal ISS bounded, BUT depth-25 chain vanishes exponentially (0.90^25 = 0.072 -> 93% loss!).
//   2. UNBOUNDED_ISOMETRIC (sigma = 1.00 on U, linear h_{t+1} = U h_t + x_t):
//        Preserves depth-25 chain (1.000), BUT temporal state blows up linearly (||h_5000|| = 5000!).
//   3. DECOUPLED_ISOM_DISSIPATIVE (sigma = 1.00 on U, smooth norm-saturating h_{t+1} = phi(U h_t + x_t), R_max=10):
//        Preserves EXACT 1.000 signal norm across depth-25 operator chains AND remains strictly bounded
//        (< R_max = 10.0) over T = 5,000 steps of resonant input, while supporting non-trivial bounded
//        coupled activity (nonzero energy, zero blowup, zero collapse to 0)!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 8;
using Vec = std::array<double, D>;
using Mat = std::array<double, D * D>;

double vec_norm(const Vec& v) { double s = 0.0; for (double x : v) s += x * x; return std::sqrt(std::max(0.0, s)); }
Vec mat_vec(const Mat& A, const Vec& x) {
    Vec y{};
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) y[i] += A[i * D + j] * x[j];
    return y;
}
Mat rand_orth(std::mt19937& rng, double scale) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat Q{};
    for (int c = 0; c < D; ++c) {
        for (int r = 0; r < D; ++r) Q[r * D + c] = nd(rng);
        for (int p = 0; p < c; ++p) {
            double dot = 0.0; for (int r = 0; r < D; ++r) dot += Q[r * D + c] * Q[r * D + p];
            for (int r = 0; r < D; ++r) Q[r * D + c] -= dot * Q[r * D + p];
        }
        double n = 0.0; for (int r = 0; r < D; ++r) n += Q[r * D + c] * Q[r * D + c];
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < D; ++r) Q[r * D + c] = (Q[r * D + c] / n) * scale;
    }
    return Q;
}

Vec soft_sat(const Vec& z, double r_max) {
    double n = vec_norm(z);
    double s = 1.0 / std::sqrt(1.0 + (n * n) / (r_max * r_max));
    Vec out{}; for (int i = 0; i < D; ++i) out[i] = z[i] * s;
    return out;
}

} // namespace

int main() {
    std::printf("=== Foundational V5 Research Exp C2: Decoupled Isometric Operators vs Dissipative Activity Stability ===\n");
    std::mt19937 rng(222001u);

    struct Regime { std::string name; double rho; bool use_phi; };
    const std::vector<Regime> regimes = {
        {"STRICT_CONTRACTION_0.90",    0.90, false},
        {"UNBOUNDED_ISOMETRIC_1.00",   1.00, false},
        {"DECOUPLED_ISOM_DISSIPATIVE", 1.00, true},
    };

    std::ofstream jf("exp_c2_decoupled_stability_m5.json");
    jf << "{\n  \"experiment\": \"exp_c2_decoupled_isometry_and_dissipative_stability\",\n  \"regimes\": {\n";

    for (size_t ri = 0; ri < regimes.size(); ++ri) {
        const auto& reg = regimes[ri];
        // 1. Deep chain signal norm at depth = 5, 15, 25 (unit vector through L random operators)
        Vec v{}; v[0] = 1.0;
        double n5 = 0.0, n15 = 0.0, n25 = 0.0;
        for (int L = 1; L <= 25; ++L) {
            Mat U = rand_orth(rng, reg.rho);
            v = mat_vec(U, v);
            if (L == 5) n5 = vec_norm(v);
            if (L == 15) n15 = vec_norm(v);
            if (L == 25) n25 = vec_norm(v);
        }

        // 2. Resonant temporal input over T = 5000 steps (U = rho * I, x_t = e_0)
        Mat U_res{}; for (int i = 0; i < D; ++i) U_res[i * D + i] = reg.rho;
        Vec h{}; Vec x{}; x[0] = 1.0;
        double max_h = 0.0, end_h = 0.0;
        for (int t = 0; t < 5000; ++t) {
            Vec z = mat_vec(U_res, h);
            for (int i = 0; i < D; ++i) z[i] += x[i];
            h = reg.use_phi ? soft_sat(z, 10.0) : z;
            max_h = std::max(max_h, vec_norm(h));
        }
        end_h = vec_norm(h);

        // 3. Coupled non-trivial bounded population activity (K=64 ring of isometric rotations + local coupling)
        constexpr int K = 64;
        std::vector<Mat> Us(K);
        std::vector<Vec> H(K), Hn(K);
        for (int k = 0; k < K; ++k) {
            Us[k] = rand_orth(rng, reg.rho);
            H[k][k % D] = 0.5;
        }
        double pop_max_n = 0.0, pop_end_n = 0.0, pop_end_vel = 0.0;
        for (int t = 0; t < 1000; ++t) {
            pop_end_vel = 0.0;
            for (int k = 0; k < K; ++k) {
                Vec uh = mat_vec(Us[k], H[k]);
                Vec nb = H[(k + 1) % K];
                Vec z{};
                for (int i = 0; i < D; ++i) z[i] = 0.85 * uh[i] + 0.25 * nb[i];
                Hn[k] = reg.use_phi ? soft_sat(z, 4.0) : z;
                double vn = vec_norm(Hn[k]);
                pop_max_n = std::max(pop_max_n, vn);
                Vec diff{}; for (int i = 0; i < D; ++i) diff[i] = Hn[k][i] - H[k][i];
                pop_end_vel += vec_norm(diff) / K;
            }
            H = Hn;
        }
        for (int k = 0; k < K; ++k) pop_end_n += vec_norm(H[k]) / K;

        std::printf("  %-27s | chainNorm(5,15,25)=[%.3f, %.3f, %.3f] | resT5000 max||h||=%8.2f | pop(maxN=%.2f, endN=%.3f, vel=%.3f)\n",
                    reg.name.c_str(), n5, n15, n25, max_h, pop_max_n, pop_end_n, pop_end_vel);

        jf << "    \"" << reg.name << "\": {"
           << "\"chain_norm_5\": " << n5 << ", \"chain_norm_15\": " << n15 << ", \"chain_norm_25\": " << n25
           << ", \"resonant_max_h\": " << max_h << ", \"resonant_end_h\": " << end_h
           << ", \"pop_max_norm\": " << pop_max_n << ", \"pop_end_norm\": " << pop_end_n
           << ", \"pop_end_vel\": " << pop_end_vel << "}"
           << (ri + 1 < regimes.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
