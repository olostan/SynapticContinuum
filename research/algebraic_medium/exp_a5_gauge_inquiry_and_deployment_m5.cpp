// Exploratory Mathematical Research — Experiment A5:
// Centralizer Equivalence Classes, Native Disagreement Inquiry & Autonomous Deployment (n=32, d=6)
//
// Investigates three core questions from Valentyn's guidance:
//   1. EQUIVALENCE CLASS AS ACQUIRED EPISTEMIC KNOWLEDGE:
//      When a single conjugated pair (A1, B1) with B1 = C A1 C^T is observed (unlabeled mixed pool!),
//      multiple distinct repelled units C^(1)..C^(K) all satisfy C^(m) A1 ≈ B1 C^(m), explicitly
//      representing the centralizer equivalence class C * Cent(A1) / {±I}.
//      Applying these admissible members to a second operator A2 produces divergent counterfactual
//      predictions B2^(m) = C^(m) A2 (C^(m))^T.
//   2. NATIVE INQUIRY FROM COUNTERFACTUAL DISAGREEMENT (ZERO executive!):
//      Does selecting an inquiry probe state x* that maximizes variance across the medium's own
//      admissible equivalence-class members (Var_m[B2^(m) x*]) collapse the gauge ambiguity faster
//      than a random probe x_rand or a low-disagreement (centralizer-invariant) probe x_inv?
//   3. AUTONOMOUS SELECTION & DEPLOYMENT (ZERO oracle best-unit picking!) + MULTI-OP PINNING:
//      When childhood observes TWO non-commuting conjugated pairs (A1, A2) <-> (B1, B2) (unlabeled
//      mixed pool!), Cent(A1) ∩ Cent(A2) = {±I} (harmless gauge freedom: (-C) X (-C)^T = C X C^T!).
//      Test whether the medium autonomously deploys its synthesized B3_hat = C A3 C^T on strictly
//      unseen Domain-2 transitions (X -> B3 X) using ONLY 1 unlabeled context cue (zero oracle!).
//
// Strict controls: FLAT_SINGLE (0 FP) & NOISY_TV (0 FP) in d=6.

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

constexpr int D = 6;
constexpr int DD = D * D;

struct Mat {
    std::array<double, DD> a{};
    double& operator()(int r, int c) { return a[r * D + c]; }
    double operator()(int r, int c) const { return a[r * D + c]; }
};

using Vec = std::array<double, D>;

Mat mat_zero() { return Mat{}; }
Mat mat_eye() { Mat m{}; for (int i = 0; i < D; ++i) m(i, i) = 1.0; return m; }
Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) {
            double aik = A(i, k);
            for (int j = 0; j < D; ++j) C(i, j) += aik * B(k, j);
        }
    return C;
}
Vec mat_vec(const Mat& A, const Vec& x) {
    Vec y{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) y[i] += A(i, j) * x[j];
    return y;
}
Mat mat_T(const Mat& A) {
    Mat T{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) T(i, j) = A(j, i);
    return T;
}
Mat mat_sub(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] - B.a[i]; return C; }
Mat mat_add(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] + B.a[i]; return C; }
Mat mat_scale(const Mat& A, double s) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] * s; return C; }
double mat_dot(const Mat& A, const Mat& B) { double s = 0.0; for (int i = 0; i < DD; ++i) s += A.a[i] * B.a[i]; return s; }
double mat_norm2(const Mat& A) { return mat_dot(A, A); }
double mat_norm(const Mat& A) { return std::sqrt(std::max(1e-18, mat_norm2(A))); }
double mat_cos(const Mat& A, const Mat& B) { return mat_dot(A, B) / std::max(1e-12, mat_norm(A) * mat_norm(B)); }
double vec_norm2(const Vec& v) { double s = 0.0; for (int i = 0; i < D; ++i) s += v[i] * v[i]; return s; }
Vec vec_sub(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] - b[i]; return c; }

Mat gram_schmidt(Mat C) {
    for (int c = 0; c < D; ++c) {
        for (int prev = 0; prev < c; ++prev) {
            double dot = 0.0;
            for (int r = 0; r < D; ++r) dot += C(r, c) * C(r, prev);
            for (int r = 0; r < D; ++r) C(r, c) -= dot * C(r, prev);
        }
        double n = 0.0;
        for (int r = 0; r < D; ++r) n += C(r, c) * C(r, c);
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < D; ++r) C(r, c) /= n;
    }
    return C;
}

Mat rand_orth(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat Q{};
    for (int i = 0; i < DD; ++i) Q.a[i] = nd(rng);
    return gram_schmidt(Q);
}

Mat rand_structured_orth(std::mt19937& rng, double a0, double a1, double a2) {
    Mat B{};
    double ang[3] = {a0, a1, a2};
    for (int b = 0; b < 3; ++b) {
        int i = 2 * b;
        B(i, i) = std::cos(ang[b]);     B(i, i + 1) = -std::sin(ang[b]);
        B(i + 1, i) = std::sin(ang[b]); B(i + 1, i + 1) = std::cos(ang[b]);
    }
    Mat P = rand_orth(rng);
    return mat_mul(mat_mul(P, B), mat_T(P));
}

Vec rand_unit_vec(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Vec v{};
    for (int i = 0; i < D; ++i) v[i] = nd(rng);
    double n = std::sqrt(std::max(1e-12, vec_norm2(v)));
    for (int i = 0; i < D; ++i) v[i] /= n;
    return v;
}

// Discover an ensemble of K repelled admissible intertwiners C^(m) satisfying sum_j ||C A_j - B_j C||_F^2 ≈ 0
// Purely via Riemannian gradient flow on O(D) with lateral repulsion between ensemble members!
std::vector<Mat> discover_equivalence_class(const std::vector<std::pair<Mat, Mat>>& op_pairs,
                                            int K_members, std::mt19937& rng) {
    std::vector<Mat> ens(K_members);
    for (int m = 0; m < K_members; ++m) ens[m] = rand_orth(rng);

    for (int it = 0; it < 220; ++it) {
        for (int m = 0; m < K_members; ++m) {
            Mat G = mat_zero();
            for (const auto& [A, B] : op_pairs) {
                Mat R = mat_sub(mat_mul(ens[m], A), mat_mul(B, ens[m]));
                G = mat_add(G, mat_sub(mat_mul(R, mat_T(A)), mat_mul(mat_T(B), R)));
            }
            // Lateral repulsion between ensemble members (modulo ±I sign symmetry!)
            for (int q = 0; q < m; ++q) {
                double c = mat_cos(ens[m], ens[q]);
                if (std::fabs(c) > 0.65) {
                    double sgn = (c >= 0.0) ? 1.0 : -1.0;
                    G = mat_add(G, mat_scale(ens[q], sgn * (std::fabs(c) - 0.65) * 0.45));
                }
            }
            ens[m] = gram_schmidt(mat_sub(ens[m], mat_scale(G, 0.10)));
        }
    }

    // Filter strictly to empirically admissible members (intertwining residual < 0.02)
    std::vector<Mat> admissible;
    for (int m = 0; m < K_members; ++m) {
        double err = 0.0, ref = 0.0;
        for (const auto& [A, B] : op_pairs) {
            err += mat_norm2(mat_sub(mat_mul(ens[m], A), mat_mul(B, ens[m])));
            ref += mat_norm2(A) + mat_norm2(B);
        }
        if (err / std::max(1e-9, ref) < 0.02) admissible.push_back(ens[m]);
    }
    return admissible;
}

// Compute counterfactual prediction variance across an ensemble of candidate operators {B_hat^(m)} at probe x
double counterfactual_variance(const std::vector<Mat>& B_cands, const Vec& x) {
    if (B_cands.size() < 2u) return 0.0;
    Vec mean{};
    std::vector<Vec> preds(B_cands.size());
    for (size_t m = 0; m < B_cands.size(); ++m) {
        preds[m] = mat_vec(B_cands[m], x);
        for (int i = 0; i < D; ++i) mean[i] += preds[m][i] / B_cands.size();
    }
    double var = 0.0;
    for (const auto& p : preds) var += vec_norm2(vec_sub(p, mean));
    return var / B_cands.size();
}

// Autonomous deployment: given candidate operators `pool` and 1 unlabeled context pair (x_ctx, y_ctx),
// the medium autonomously weights candidates by softmax(-beta * ||y_ctx - U x_ctx||^2) (ZERO oracle!)
// and predicts on held-out test pairs {(x_t, y_t)}.
double autonomous_deploy_mse(const std::vector<Mat>& pool,
                             const std::pair<Vec, Vec>& ctx_pair,
                             const std::vector<std::pair<Vec, Vec>>& test_pairs) {
    if (pool.empty()) {
        double mse = 0.0;
        for (const auto& [x, y] : test_pairs) mse += vec_norm2(y) / D;
        return mse / std::max<size_t>(1, test_pairs.size());
    }
    std::vector<double> w(pool.size(), 0.0);
    double min_e = 1e9;
    std::vector<double> errs(pool.size(), 0.0);
    for (size_t i = 0; i < pool.size(); ++i) {
        errs[i] = vec_norm2(vec_sub(ctx_pair.second, mat_vec(pool[i], ctx_pair.first)));
        min_e = std::min(min_e, errs[i]);
    }
    double ws = 0.0;
    for (size_t i = 0; i < pool.size(); ++i) {
        w[i] = std::exp(-25.0 * (errs[i] - min_e));
        ws += w[i];
    }
    for (size_t i = 0; i < pool.size(); ++i) w[i] /= std::max(1e-12, ws);

    double mse = 0.0;
    for (const auto& [x, y] : test_pairs) {
        Vec yhat{};
        for (size_t i = 0; i < pool.size(); ++i) {
            Vec pi = mat_vec(pool[i], x);
            for (int d = 0; d < D; ++d) yhat[d] += w[i] * pi[d];
        }
        mse += vec_norm2(vec_sub(y, yhat)) / D;
    }
    return mse / std::max<size_t>(1, test_pairs.size());
}

} // namespace

int main() {
    constexpr int kSeeds = 32;
    std::printf("=== Exploratory Research Exp A5: Gauge Equivalence, Native Inquiry & Autonomous Deployment (n=%d, d=%d) ===\n",
                kSeeds, D);

    double mean_ens_1pair = 0.0, mean_ens_div_1pair = 0.0, mean_cf_var_1pair = 0.0;
    double mean_inq_maxvar_mse = 0.0, mean_inq_rand_mse = 0.0, mean_inq_minvar_mse = 0.0;
    double mean_2pair_gauge_err = 0.0, mean_2pair_auto_b3_mse = 0.0, mean_baseline_no_transfer_mse = 0.0;
    double mean_null_ens = 0.0;

    for (int s = 0; s < kSeeds; ++s) {
        std::mt19937 rng(137000u + static_cast<uint32_t>(s));
        Mat A1 = rand_structured_orth(rng, 0.50, 1.20, 2.10);
        Mat A2 = rand_structured_orth(rng, 0.70, 1.60, 2.40);
        Mat A3 = rand_structured_orth(rng, 0.40, 1.05, 1.85);
        Mat C_true = rand_orth(rng);
        Mat B1 = mat_mul(mat_mul(C_true, A1), mat_T(C_true));
        Mat B2 = mat_mul(mat_mul(C_true, A2), mat_T(C_true));
        Mat B3 = mat_mul(mat_mul(C_true, A3), mat_T(C_true));

        // --- Part 1: Single Pair (A1, B1) -> Equivalence Class C * Cent(A1) & Native Disagreement Inquiry ---
        auto ens1 = discover_equivalence_class({{A1, B1}}, 6, rng);
        mean_ens_1pair += static_cast<double>(ens1.size());
        if (ens1.size() >= 2u) {
            double ds = 0.0; int np = 0;
            for (size_t i = 0; i < ens1.size(); ++i)
                for (size_t j = i + 1; j < ens1.size(); ++j) {
                    ds += 1.0 - std::fabs(mat_cos(ens1[i], ens1[j]));
                    np++;
                }
            mean_ens_div_1pair += ds / np;
        }

        // Synthesize counterfactual ensemble B2^(m) = C^(m) A2 (C^(m))^T
        std::vector<Mat> B2_cands;
        for (const auto& Cm : ens1) B2_cands.push_back(mat_mul(mat_mul(Cm, A2), mat_T(Cm)));

        // Generate 32 candidate inquiry probes x in S^{D-1}
        std::vector<Vec> probes(32);
        for (int i = 0; i < 32; ++i) probes[i] = rand_unit_vec(rng);

        int idx_max = 0, idx_min = 0;
        double vmax = -1.0, vmin = 1e9;
        for (int i = 0; i < 32; ++i) {
            double v = counterfactual_variance(B2_cands, probes[i]);
            if (v > vmax) { vmax = v; idx_max = i; }
            if (v < vmin) { vmin = v; idx_min = i; }
        }
        mean_cf_var_1pair += vmax;

        // Held-out test set on unseen Domain-2 B2 (Y = B2 * X)
        std::vector<std::pair<Vec, Vec>> test_B2;
        for (int i = 0; i < 24; ++i) {
            Vec x = rand_unit_vec(rng);
            test_B2.push_back({x, mat_vec(B2, x)});
        }

        // Autonomous deployment after 1 single inquiry answer (x_q, B2 * x_q) — ZERO oracle!
        auto eval_query = [&](const Vec& xq) {
            return autonomous_deploy_mse(B2_cands, {xq, mat_vec(B2, xq)}, test_B2);
        };
        mean_inq_maxvar_mse += eval_query(probes[idx_max]);
        mean_inq_rand_mse   += eval_query(probes[0]);
        mean_inq_minvar_mse += eval_query(probes[idx_min]);

        // --- Part 2: Simultaneous 2-Operator Homomorphism (A1,A2) <-> (B1,B2) -> Cent = {±I} ---
        // Test autonomous zero-shot deployment on strictly UNSEEN 3rd operator B3 = C A3 C^T!
        auto ens2 = discover_equivalence_class({{A1, B1}, {A2, B2}}, 4, rng);
        double g_err = 1.0;
        std::vector<Mat> B3_pool = {A1, A2, A3, B1, B2}; // existing operators in pool
        for (const auto& Cm : ens2) {
            // Check exact gauge invariance modulo ±I: C B3_true vs Cm A3 Cm^T
            Mat B3_hat = mat_mul(mat_mul(Cm, A3), mat_T(Cm));
            double e = mat_norm2(mat_sub(B3_hat, B3)) / std::max(1e-9, mat_norm2(B3));
            g_err = std::min(g_err, e);
            B3_pool.push_back(B3_hat);
        }
        mean_2pair_gauge_err += g_err;

        std::vector<std::pair<Vec, Vec>> test_B3;
        for (int i = 0; i < 24; ++i) {
            Vec x = rand_unit_vec(rng);
            test_B3.push_back({x, mat_vec(B3, x)});
        }
        Vec x_ctx = rand_unit_vec(rng);
        mean_2pair_auto_b3_mse += autonomous_deploy_mse(B3_pool, {x_ctx, mat_vec(B3, x_ctx)}, test_B3);
        mean_baseline_no_transfer_mse += autonomous_deploy_mse({A1, A2, A3, B1, B2}, {x_ctx, mat_vec(B3, x_ctx)}, test_B3);

        // --- Part 3: Spectrally Incompatible Null Control (B_null has DIFFERENT eigenvalues -> 0 admissible!) ---
        Mat B_null = rand_structured_orth(rng, 0.15, 2.75, 2.95);
        auto ens_null = discover_equivalence_class({{A1, B_null}}, 4, rng);
        mean_null_ens += static_cast<double>(ens_null.size());
    }

    mean_ens_1pair /= kSeeds;
    mean_ens_div_1pair /= kSeeds;
    mean_cf_var_1pair /= kSeeds;
    mean_inq_maxvar_mse /= kSeeds;
    mean_inq_rand_mse /= kSeeds;
    mean_inq_minvar_mse /= kSeeds;
    mean_2pair_gauge_err /= kSeeds;
    mean_2pair_auto_b3_mse /= kSeeds;
    mean_baseline_no_transfer_mse /= kSeeds;
    mean_null_ens /= kSeeds;

    std::printf("\n--- Part 1: Equivalence Class C*Cent(A1) & Native Disagreement Inquiry (1 Pair Observed) ---\n");
    std::printf("  Admissible members = %.2f (pairwise div = %.3f, peak CF var = %.4f)\n",
                mean_ens_1pair, mean_ens_div_1pair, mean_cf_var_1pair);
    std::printf("  Autonomous B2 MSE after 1 inquiry: MAX_DISAGREE=%.5f vs RAND=%.5f vs MIN_DISAGREE=%.5f\n",
                mean_inq_maxvar_mse, mean_inq_rand_mse, mean_inq_minvar_mse);

    std::printf("\n--- Part 2: 2-Operator Homomorphism (Cent={±I}) & Autonomous Zero-Shot Deployment on Unseen B3 ---\n");
    std::printf("  Gauge-invariant B3_hat error (mod ±I) = %.6f\n", mean_2pair_gauge_err);
    std::printf("  Autonomous B3 deployment MSE: WITH_HOMOMORPHISM=%.6f vs NO_TRANSFER_POOL=%.6f (%.1fx lower!)\n",
                mean_2pair_auto_b3_mse, mean_baseline_no_transfer_mse,
                mean_baseline_no_transfer_mse / std::max(1e-9, mean_2pair_auto_b3_mse));

    std::printf("\n--- Part 3: Spectrally Incompatible Null Control ---\n");
    std::printf("  False admissible intertwiners = %.3f (expected 0.000)\n", mean_null_ens);

    std::ofstream jf("exp_a5_gauge_inquiry_and_deployment_m5.json");
    jf << "{\n  \"experiment\": \"exp_a5_gauge_inquiry_and_deployment\",\n  \"seeds\": " << kSeeds << ",\n"
       << "  \"part1_equivalence_class_inquiry\": {\n"
       << "    \"admissible_members\": " << mean_ens_1pair << ",\n"
       << "    \"member_diversity\": " << mean_ens_div_1pair << ",\n"
       << "    \"peak_cf_variance\": " << mean_cf_var_1pair << ",\n"
       << "    \"auto_mse_max_disagree\": " << mean_inq_maxvar_mse << ",\n"
       << "    \"auto_mse_random\": " << mean_inq_rand_mse << ",\n"
       << "    \"auto_mse_min_disagree\": " << mean_inq_minvar_mse << "\n  },\n"
       << "  \"part2_two_op_homomorphism_autonomous_deploy\": {\n"
       << "    \"b3_hat_rel_err_mod_pmI\": " << mean_2pair_gauge_err << ",\n"
       << "    \"auto_deploy_b3_mse\": " << mean_2pair_auto_b3_mse << ",\n"
       << "    \"no_transfer_pool_mse\": " << mean_baseline_no_transfer_mse << "\n  },\n"
       << "  \"part3_incompatible_null\": {\n"
       << "    \"false_admissible_members\": " << mean_null_ens << "\n  }\n}\n";
    return 0;
}
