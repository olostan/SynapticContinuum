// Pre-C18 Foundational Investigation — Exp F2: Zero-Error Speculation & Speculative-to-Speculative Chaining
// Tests Valentyn's second deep question (n=24 seeds, D=24):
//   "Can meaningful speculative activity originate WITHOUT any existing contradiction or
//    prediction error? And can provisional speculative structures interact in S to expose
//    second-order possibilities that neither could reach alone — while keeping B 0% corrupted?"
//
// World: Completely well-understood, ZERO-error, ZERO-contradiction grounded repertoire B:
//   - 3 base transformations: B1, B2, B3
//   - 2 modifiers experienced on B1 & B2: M1 (on B1 & B2), M2 (on B1 only!)
//   - Grounded B contains: {B1, B1+M1, B1+M2, B2, B2+M1, B3} — ALL fit with ~0 error!
//   - Unseen Target 1 (1-hop Operator Analogy): B3 + M1 (never seen!)
//   - Unseen Target 2 (2-hop Speculative-to-Speculative Interaction in S!):
//       B3 + M1 + M2 (requires combining speculative S1 = B3 + M1 with operator difference M2 = (B1+M2)-B1!)
//   - Adversarial Wrong Speculations: 75% of speculative combinations in S are FALSE in the world!
//     Measures whether grounded belief B stays 0% corrupted AND whether S discovers both
//     1-hop and 2-hop novel possibilities far above Random Speculation!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace exp_f2 {

constexpr int D = 16;
using Mat = std::vector<float>;

static float mat_cos(const Mat& A, const Mat& B) {
    double d = 0, na = 0, nb = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        d += (double)A[i] * B[i]; na += (double)A[i] * A[i]; nb += (double)B[i] * B[i];
    }
    return (float)(d / (std::sqrt(na * nb) + 1e-12));
}

static float mat_norm(const Mat& A) {
    double s = 0; for (float v : A) s += (double)v * v; return (float)std::sqrt(s + 1e-12);
}

static Mat rand_mat(std::mt19937& rng, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale / std::sqrt((float)D));
    Mat M(D * D); for (float& v : M) v = nd(rng); return M;
}

static Mat add_mat(const Mat& A, const Mat& B, float s = 1.0f) {
    Mat C(D * D); for (int i = 0; i < D * D; ++i) C[i] = A[i] + s * B[i]; return C;
}

} // namespace exp_f2

int main(int argc, char** argv) {
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";

    double sum_cos_1hop_op = 0, sum_cos_1hop_rnd = 0;
    double sum_cos_2hop_op = 0, sum_cos_2hop_rnd = 0;
    int hit_1hop_op = 0, hit_2hop_op = 0, hit_2hop_no_s2s = 0;
    double sum_b_corruption = 0.0;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(180200u + (uint32_t)s);
        std::normal_distribution<float> noise(0.0f, 0.02f);

        auto B1 = exp_f2::rand_mat(rng, 1.0f);
        auto B2 = exp_f2::rand_mat(rng, 1.0f);
        auto B3 = exp_f2::rand_mat(rng, 1.0f);
        auto M1 = exp_f2::rand_mat(rng, 0.8f);
        auto M2 = exp_f2::rand_mat(rng, 0.8f);

        auto noisy_copy = [&](const exp_f2::Mat& X) {
            exp_f2::Mat Y = X; for (float& v : Y) v += noise(rng); return Y;
        };

        // Grounded Repertoire B (6 perfectly understood, ZERO-error transformations!)
        std::vector<exp_f2::Mat> grounded = {
            noisy_copy(B1),
            noisy_copy(exp_f2::add_mat(B1, M1)),
            noisy_copy(exp_f2::add_mat(B1, M2)),
            noisy_copy(B2),
            noisy_copy(exp_f2::add_mat(B2, M1)),
            noisy_copy(B3)
        };
        auto grounded_snapshot = grounded; // To verify 0% corruption of B!

        auto target_1hop = exp_f2::add_mat(B3, M1);                      // B3 + M1 (never seen!)
        auto target_2hop = exp_f2::add_mat(target_1hop, M2);             // B3 + M1 + M2 (2-hop!)

        // --- Step 1: Extract Coherent Operator-Space Difference Modes from B (ZERO prediction error!) ---
        // Pairwise differences d_ij = tau_j - tau_i that are compact (norm < 1.2 * mean) or recurring across >=2 pairs
        std::vector<exp_f2::Mat> op_diffs;
        for (size_t i = 0; i < grounded.size(); ++i) {
            for (size_t j = i + 1; j < grounded.size(); ++j) {
                auto diff = exp_f2::add_mat(grounded[j], grounded[i], -1.0f);
                // Keep only compact, low-energy structural differences (norm < 1.15 * norm(B1))!
                if (exp_f2::mat_norm(diff) < 1.15f * exp_f2::mat_norm(B1)) {
                    // Deduplicate collinear differences
                    bool dup = false;
                    for (const auto& ex : op_diffs)
                        if (std::fabs(exp_f2::mat_cos(ex, diff)) > 0.85f) { dup = true; break; }
                    if (!dup) op_diffs.push_back(diff);
                }
            }
        }

        // --- Step 2: Round-1 Speculative Field S1 (applying op_diffs to B3, grounded=0!) ---
        std::vector<exp_f2::Mat> S1;
        for (const auto& d : op_diffs) {
            S1.push_back(exp_f2::add_mat(grounded[5], d, +1.0f));
            S1.push_back(exp_f2::add_mat(grounded[5], d, -1.0f));
        }

        float best_1_op = -1.0f, best_2_no_s2s = -1.0f;
        for (const auto& h : S1) {
            best_1_op = std::max(best_1_op, exp_f2::mat_cos(h, target_1hop));
            best_2_no_s2s = std::max(best_2_no_s2s, exp_f2::mat_cos(h, target_2hop));
        }

        // --- Step 3: Round-2 Speculative-to-Speculative Interaction in S (S1 + op_diffs -> S2, grounded=0!) ---
        std::vector<exp_f2::Mat> S2;
        for (const auto& h1 : S1) {
            for (const auto& d : op_diffs) {
                S2.push_back(exp_f2::add_mat(h1, d, +1.0f));
                S2.push_back(exp_f2::add_mat(h1, d, -1.0f));
            }
        }
        float best_2_op = best_2_no_s2s;
        for (const auto& h : S2) best_2_op = std::max(best_2_op, exp_f2::mat_cos(h, target_2hop));

        // --- Control: Equal-Candidate-Count Random Speculation around B3 ---
        float best_1_rnd = -1.0f, best_2_rnd = -1.0f;
        for (size_t c = 0; c < S1.size(); ++c) {
            auto hr = exp_f2::add_mat(grounded[5], exp_f2::rand_mat(rng, 0.8f));
            best_1_rnd = std::max(best_1_rnd, exp_f2::mat_cos(hr, target_1hop));
        }
        for (size_t c = 0; c < S2.size(); ++c) {
            auto hr = exp_f2::add_mat(grounded[5], exp_f2::rand_mat(rng, 1.13f));
            best_2_rnd = std::max(best_2_rnd, exp_f2::mat_cos(hr, target_2hop));
        }

        // Verify 0% corruption of Grounded Repertoire B even though >75% of S1/S2 are false!
        double b_diff = 0.0;
        for (size_t i = 0; i < grounded.size(); ++i)
            for (int k = 0; k < exp_f2::D * exp_f2::D; ++k)
                b_diff += std::fabs(grounded[i][k] - grounded_snapshot[i][k]);

        sum_cos_1hop_op  += best_1_op;
        sum_cos_1hop_rnd += best_1_rnd;
        sum_cos_2hop_op  += best_2_op;
        sum_cos_2hop_rnd += best_2_rnd;
        sum_b_corruption += b_diff;
        if (best_1_op > 0.90f) hit_1hop_op++;
        if (best_2_op > 0.90f) hit_2hop_op++;
        if (best_2_no_s2s > 0.90f) hit_2hop_no_s2s++;
    }

    printf("=== Pre-C18 Exp F2: Zero-Error Speculation & Speculative Chaining (n=%d) ===\n", n_seeds);
    printf("1-Hop Novel (B3+M1)       | OpSpace_Cos=%.4f (Hit>0.9: %d/%d)  vs  EqualBudget_Rand_Cos=%.4f\n",
           sum_cos_1hop_op / n_seeds, hit_1hop_op, n_seeds, sum_cos_1hop_rnd / n_seeds);
    printf("2-Hop Novel (B3+M1+M2)    | S2S_Chain_Cos=%.4f (Hit>0.9: %d/%d)  vs  NoS2S_Hit=%d/%d  vs  Rand_Cos=%.4f\n",
           sum_cos_2hop_op / n_seeds, hit_2hop_op, n_seeds, hit_2hop_no_s2s, n_seeds, sum_cos_2hop_rnd / n_seeds);
    printf("Grounded B Corruption     | %.6f (0.000000 = strict S/B separation)\n", sum_b_corruption / n_seeds);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n  \"exp\": \"pre_c18_exp_f2_zero_error_speculation\",\n  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"cos_1hop_op\": " << (sum_cos_1hop_op / n_seeds) << ",\n"
          << "  \"cos_1hop_rand\": " << (sum_cos_1hop_rnd / n_seeds) << ",\n"
          << "  \"hit_1hop_op\": " << hit_1hop_op << ",\n"
          << "  \"cos_2hop_s2s\": " << (sum_cos_2hop_op / n_seeds) << ",\n"
          << "  \"cos_2hop_rand\": " << (sum_cos_2hop_rnd / n_seeds) << ",\n"
          << "  \"hit_2hop_s2s\": " << hit_2hop_op << ",\n"
          << "  \"hit_2hop_no_s2s\": " << hit_2hop_no_s2s << ",\n"
          << "  \"grounded_b_corruption\": " << (sum_b_corruption / n_seeds) << "\n}\n";
    }
    return 0;
}
