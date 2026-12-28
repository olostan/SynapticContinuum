#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

// Campaign 10 Wave 18: I100 — Emergent Multi-Hop Conditional Inquiry Chaining via Commutator J!
// Tests whether a nonlinguistic individual with acquired bilinear operators (u_m, v_m) and
// commutator coupling J can autonomously chain a 2-hop conditional inquiry WITHOUT any
// hand-coded decision tree or planner:
//   - Hop 1: Given ambiguous x_obs, originate q1 to learn s1 in {-1, +1}.
//   - Conditional Branch:
//       * If s1 == -1 (Terminal branch): outcome is ALREADY determined -> EARNED QUIET (0 Hop-2 asks!)
//       * If s1 == +1 (Bifurcating branch): activates Stage-2 operator via commutator J ->
//         originate q2 to learn s2 in {-1, +1} and predict final 2-hop outcome!
// Compares against:
//   1. I100_CONDITIONAL_CHAIN (native 2-hop conditional inquiry via learned operators & J)
//   2. ONE_HOP_ONLY           (stops after Hop 1; misses conditional Stage-2 branch)
//   3. ALWAYS_2HOP_BLIND      (asks Hop 2 even on terminal s1 == -1 -> wastes 100% Hop-2 budget!)
//   4. YOKED_RANDOM_2HOP      (matched ask budget, random views)

namespace {

constexpr int D = 64;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t u64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double u01() { return static_cast<double>(u64() & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL); }
    double normal() {
        double u1 = std::max(1e-12, u01()), u2 = u01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

double dot(const double* a, const double* b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
double norm(const double* a) { return std::sqrt(dot(a, a)); }
void normalize(double* a) { double r = norm(a); if (r > 1e-12) for (int i = 0; i < D; ++i) a[i] /= r; }

void random_orthonormal(Rng& rng, int k, std::vector<std::vector<double>>& B) {
    B.assign(k, std::vector<double>(D, 0.0));
    for (int i = 0; i < k; ++i) {
        for (int d = 0; d < D; ++d) B[i][d] = rng.normal();
        for (int j = 0; j < i; ++j) {
            double c = dot(B[i].data(), B[j].data());
            for (int d = 0; d < D; ++d) B[i][d] -= c * B[j][d];
        }
        normalize(B[i].data());
    }
}

// Extract top singular pair (u, v, sig) of C = (1/N) sum y_i * x_i^T (strictly from raw data, zero labels!)
void top_svd(const std::vector<std::vector<double>>& X,
             const std::vector<std::vector<double>>& Y,
             double u[D], double v[D], double& sig) {
    const int N = static_cast<int>(X.size());
    std::vector<double> C(D * D, 0.0);
    for (int i = 0; i < N; ++i)
        for (int r = 0; r < D; ++r)
            for (int c = 0; c < D; ++c)
                C[r * D + c] += Y[i][r] * X[i][c] / std::max(1, N);
    for (int d = 0; d < D; ++d) v[d] = (d % 2 == 0 ? 1.0 : -0.6);
    normalize(v);
    for (int it = 0; it < 25; ++it) {
        for (int r = 0; r < D; ++r) {
            double s = 0.0;
            for (int c = 0; c < D; ++c) s += C[r * D + c] * v[c];
            u[r] = s;
        }
        sig = norm(u);
        normalize(u);
        for (int c = 0; c < D; ++c) {
            double s = 0.0;
            for (int r = 0; r < D; ++r) s += C[r * D + c] * u[r];
            v[c] = s;
        }
        normalize(v);
    }
}

struct WorldChan6 {
    // 6 views:
    //  0: Hop-1 cue (s1 * B[1])
    //  1: Hop-2 cue (s2 * B[4])
    //  2: Irrelevant (B[6])
    //  3: Irrelevant (B[7])
    //  4: Noisy TV
    //  5: Surface echo of x_obs
    double views[6][D]{};
    int pick(const double q[D]) const {
        int best = 0; double bs = -1e9;
        for (int v = 0; v < 6; ++v) {
            double s = std::fabs(dot(q, views[v]));
            if (s > bs) { bs = s; best = v; }
        }
        return best;
    }
};

struct ArmRes {
    double term_cos = 0.0;     // Cosine on terminal branch (s1 == -1)
    double bif_cos  = 0.0;     // Cosine on bifurcating 2-hop branch (s1 == +1)
    double term_hop2_ask = 0.0;// Unnecessary Hop-2 asks on terminal branch (lower is better!)
    double bif_hop2_ask  = 0.0;// Necessary Hop-2 asks on bifurcating branch (higher is better!)
    double total_asks    = 0.0;// Mean total asks per episode
    double net_utility   = 0.0;// Mean(cos) - 0.12 * total_asks
};

} // namespace

int main() {
    constexpr int N_SEEDS = 32;
    constexpr int N_TR = 240;
    constexpr int N_EV = 40;

    ArmRes R[4]{};

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        Rng rng(18000ULL + static_cast<uint64_t>(seed) * 173ULL);
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 10, B);
        // Geometry:
        //   x_obs = B[0]
        //   Hop-1 cue = s1 * B[1], intermediate state z1 = (s1 > 0 ? +B[2] : -B[2]) + B[0]
        //   Stage-2 law (ONLY active when <z1, +B[2]> > 0, i.e., s1 == +1!):
        //     outcome = -B[3]                 if s1 == -1 (terminal, zero dependence on s2!)
        //     outcome = +0.4*B[3] + s2*B[5]   if s1 == +1 (bifurcating! depends on Hop-2 cue s2 * B[4]!)

        // Passive training experience (zero labels, zero tree!)
        // Stage-1 transitions: (x_obs + s1*B[1]) -> z1
        std::vector<std::vector<double>> X1(N_TR, std::vector<double>(D)), Z1(N_TR, std::vector<double>(D));
        // Stage-2 transitions: (z1 + s2*B[4]) -> outcome
        std::vector<std::vector<double>> X2(N_TR, std::vector<double>(D)), Y2(N_TR, std::vector<double>(D));
        std::vector<std::vector<double>> R2_pos_x, R2_pos_y, R2_neg_x, R2_neg_y;

        for (int i = 0; i < N_TR; ++i) {
            double s1 = (rng.u01() < 0.5) ? 1.0 : -1.0;
            double s2 = (rng.u01() < 0.5) ? 1.0 : -1.0;
            for (int d = 0; d < D; ++d) {
                X1[i][d] = B[0][d] + s1 * B[1][d] + 0.12 * rng.normal() / 8.0;
                Z1[i][d] = s1 * B[2][d] + 0.10 * rng.normal() / 8.0;
                X2[i][d] = Z1[i][d] + s2 * B[4][d] + 0.12 * rng.normal() / 8.0;
                if (s1 > 0.0) Y2[i][d] = 0.4 * B[3][d] + s2 * B[5][d] + 0.08 * rng.normal() / 8.0;
                else          Y2[i][d] = -B[3][d] + 0.08 * rng.normal() / 8.0;
            }
        }

        // Learn Hop-1 bilinear operator (u1, v1) purely from (X1 - B0_mean, Z1)
        double mu_x1[D]{};
        for (int i = 0; i < N_TR; ++i) for (int d = 0; d < D; ++d) mu_x1[d] += X1[i][d] / N_TR;
        std::vector<std::vector<double>> X1c = X1;
        for (int i = 0; i < N_TR; ++i) for (int d = 0; d < D; ++d) X1c[i][d] -= mu_x1[d];
        double u1[D]{}, v1[D]{}, sig1 = 0.0;
        top_svd(X1c, Z1, u1, v1, sig1);

        // Learn Stage-2 base linear map from Z1 -> Y2: (u2_base, v2_base)
        double u2b[D]{}, v2b[D]{}, sig2b = 0.0;
        top_svd(Z1, Y2, u2b, v2b, sig2b);
        // Compute residual R2 = Y2 - sig2b * <v2b, Z1> * u2b
        // Check BOTH signed regimes of <u1, Z1> (>0 vs <0) purely from acquired coordinate phi1 = <u1, Z1>!
        // Measure conditional Stage-2 operator strength sig2_pos (for phi1 > 0) vs sig2_neg (for phi1 < 0)!
        for (int i = 0; i < N_TR; ++i) {
            double phi1 = dot(u1, Z1[i].data());
            double p2b = dot(v2b, Z1[i].data());
            std::vector<double> xc(D), yr(D);
            for (int d = 0; d < D; ++d) {
                xc[d] = X2[i][d] - Z1[i][d];
                yr[d] = Y2[i][d] - sig2b * p2b * u2b[d];
            }
            if (phi1 >= 0.0) { R2_pos_x.push_back(xc); R2_pos_y.push_back(yr); }
            else             { R2_neg_x.push_back(xc); R2_neg_y.push_back(yr); }
        }
        double u2p[D]{}, v2p[D]{}, sig2p = 0.0;
        double u2n[D]{}, v2n[D]{}, sig2n = 0.0;
        top_svd(R2_pos_x, R2_pos_y, u2p, v2p, sig2p);
        top_svd(R2_neg_x, R2_neg_y, u2n, v2n, sig2n);
        // Note: ZERO oracle sign assumption! Whichever sign of phi1 has sig2 > 0.35 triggers Hop 2,
        // and the other sign (sig2 < 0.15) stays QUIET!

        int n_term = 0, n_bif = 0;
        for (int ep = 0; ep < N_EV; ++ep) {
            double s1 = (ep % 2 == 0) ? 1.0 : -1.0;
            double s2 = (rng.u01() < 0.5) ? 1.0 : -1.0;
            double x_obs[D]{}, y_true[D]{};
            for (int d = 0; d < D; ++d) {
                x_obs[d] = B[0][d] + 0.10 * rng.normal() / 8.0;
                y_true[d] = (s1 > 0.0) ? (0.4 * B[3][d] + s2 * B[5][d]) : (-B[3][d]);
            }
            WorldChan6 ch{};
            for (int d = 0; d < D; ++d) {
                ch.views[0][d] = s1 * B[1][d] + 0.08 * rng.normal() / 8.0;
                ch.views[1][d] = s2 * B[4][d] + 0.08 * rng.normal() / 8.0;
                ch.views[2][d] = B[6][d] + 0.08 * rng.normal() / 8.0;
                ch.views[3][d] = B[7][d] + 0.08 * rng.normal() / 8.0;
                ch.views[4][d] = 1.4 * rng.normal() / 8.0;
                ch.views[5][d] = x_obs[d] + 0.05 * rng.normal() / 8.0;
            }
            for (int v = 0; v < 6; ++v) normalize(ch.views[v]);

            // Compute Hop-1 query q1 = unit(v1 - <v1, x_obs> x_obs)
            double q1[D]{};
            double p1x = dot(v1, x_obs);
            for (int d = 0; d < D; ++d) q1[d] = v1[d] - p1x * x_obs[d];
            normalize(q1);

            auto score_pred = [&](const double pred[D]) {
                double np = norm(pred);
                return (np > 1e-9) ? (dot(pred, y_true) / (np * norm(y_true))) : 0.0;
            };

            // --- ARM 0: I100_CONDITIONAL_CHAIN ---
            int vw1 = ch.pick(q1);
            double c1 = dot(v1, ch.views[vw1]);
            double z1_hat[D]{};
            for (int d = 0; d < D; ++d) z1_hat[d] = sig1 * c1 * u1[d];
            double phi1_hat = dot(u1, z1_hat); // internal state after Hop 1!
            double base_p[D]{};
            double p2b_hat = dot(v2b, z1_hat);
            for (int d = 0; d < D; ++d) base_p[d] = sig2b * p2b_hat * u2b[d];

            // Conditional Hop-2 check purely from learned conditional operator strength!
            const double cond_sig2 = (phi1_hat >= 0.0) ? sig2p : sig2n;
            const double* cond_v2  = (phi1_hat >= 0.0) ? v2p   : v2n;
            const double* cond_u2  = (phi1_hat >= 0.0) ? u2p   : u2n;
            double pred0[D]{};
            std::copy(base_p, base_p + D, pred0);
            int asks0 = 1;
            bool asked_h2 = false;
            if (cond_sig2 > 0.30) {
                asked_h2 = true;
                asks0 = 2;
                double q2[D]{};
                double p2x = dot(cond_v2, x_obs);
                for (int d = 0; d < D; ++d) q2[d] = cond_v2[d] - p2x * x_obs[d];
                normalize(q2);
                int vw2 = ch.pick(q2);
                double c2 = dot(cond_v2, ch.views[vw2]);
                for (int d = 0; d < D; ++d) pred0[d] += cond_sig2 * c2 * cond_u2[d];
            }
            double cs0 = score_pred(pred0);

            // --- ARM 1: ONE_HOP_ONLY ---
            double cs1 = score_pred(base_p);
            int asks1 = 1;

            // --- ARM 2: ALWAYS_2HOP_BLIND (asks Hop 2 even on terminal branch!) ---
            const double* strong_v2 = (sig2p >= sig2n) ? v2p : v2n;
            const double* strong_u2 = (sig2p >= sig2n) ? u2p : u2n;
            const double strong_s2  = std::max(sig2p, sig2n);
            int vw2_b = ch.pick(strong_v2);
            double pred2[D]{};
            std::copy(base_p, base_p + D, pred2);
            if (cond_sig2 > 0.30) {
                double c2 = dot(strong_v2, ch.views[vw2_b]);
                for (int d = 0; d < D; ++d) pred2[d] += strong_s2 * c2 * strong_u2[d];
            }
            double cs2 = score_pred(pred2);
            int asks2 = 2;

            // --- ARM 3: YOKED_RANDOM_2HOP (matched ask budget asks0, random views!) ---
            int rvw1 = static_cast<int>(rng.u64() % 6ULL);
            double rc1 = dot(v1, ch.views[rvw1]);
            double rz1[D]{}, pred3[D]{};
            for (int d = 0; d < D; ++d) rz1[d] = sig1 * rc1 * u1[d];
            double rp2b = dot(v2b, rz1);
            for (int d = 0; d < D; ++d) pred3[d] = sig2b * rp2b * u2b[d];
            if (asks0 == 2) {
                int rvw2 = static_cast<int>(rng.u64() % 6ULL);
                double rc2 = dot(strong_v2, ch.views[rvw2]);
                for (int d = 0; d < D; ++d) pred3[d] += strong_s2 * rc2 * strong_u2[d];
            }
            double cs3 = score_pred(pred3);

            double c_arr[4] = {cs0, cs1, cs2, cs3};
            int    a_arr[4] = {asks0, asks1, asks2, asks0};
            bool   h2_arr[4] = {asked_h2, false, true, asked_h2};
            for (int a = 0; a < 4; ++a) {
                if (s1 > 0.0) { R[a].bif_cos += c_arr[a]; R[a].bif_hop2_ask += h2_arr[a] ? 1.0 : 0.0; }
                else          { R[a].term_cos += c_arr[a]; R[a].term_hop2_ask += h2_arr[a] ? 1.0 : 0.0; }
                R[a].total_asks += a_arr[a];
                R[a].net_utility += c_arr[a] - 0.12 * a_arr[a];
            }
            if (s1 > 0.0) ++n_bif; else ++n_term;
        }
    }

    const double inv_half = 1.0 / (N_SEEDS * (N_EV / 2));
    const double inv_all  = 1.0 / (N_SEEDS * N_EV);
    const char* names[4] = {"I100_CONDITIONAL_CHAIN", "ONE_HOP_ONLY", "ALWAYS_2HOP_BLIND", "YOKED_RANDOM_2HOP"};
    std::printf("=== Campaign 10 Wave 18: I100 Emergent 2-Hop Conditional Inquiry Chaining (n=%d, O(64)) ===\n", N_SEEDS);
    std::printf("%-23s | TermCos | BifCos | TermH2Ask | BifH2Ask | MeanAsks | NetUtil\n", "Arm");
    for (int a = 0; a < 4; ++a) {
        R[a].term_cos *= inv_half; R[a].bif_cos *= inv_half;
        R[a].term_hop2_ask *= inv_half; R[a].bif_hop2_ask *= inv_half;
        R[a].total_asks *= inv_all; R[a].net_utility *= inv_all;
        std::printf("%-23s | %+7.3f | %+6.3f | %8.1f%% | %7.1f%% | %8.2f | %+7.4f\n",
                    names[a], R[a].term_cos, R[a].bif_cos, 100.0 * R[a].term_hop2_ask,
                    100.0 * R[a].bif_hop2_ask, R[a].total_asks, R[a].net_utility);
    }

    std::ofstream ofs("docs/campaign10_evidence/wave18_i100_multihop_inquiry.json");
    ofs << "{\n  \"campaign\": \"C10_Wave18_I100_Multihop_Conditional_Inquiry\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": {\n";
    for (int a = 0; a < 4; ++a) {
        ofs << "    \"" << names[a] << "\": {"
            << "\"term_cos\": " << R[a].term_cos
            << ", \"bif_cos\": " << R[a].bif_cos
            << ", \"term_hop2_ask\": " << R[a].term_hop2_ask
            << ", \"bif_hop2_ask\": " << R[a].bif_hop2_ask
            << ", \"mean_asks\": " << R[a].total_asks
            << ", \"net_utility\": " << R[a].net_utility
            << "}" << (a < 3 ? "," : "") << "\n";
    }
    ofs << "  }\n}\n";
    return 0;
}
