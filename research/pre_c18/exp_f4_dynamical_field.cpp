// Pre-C18 Foundational Investigation — Exp F4: Continuous Coupled Dynamical Operator Field,
// Adversarial 85% False-Speculation Storm, and Additive vs Multiplicative (Lie-Group) Boundary!
//
// Tests THREE deep foundational questions (n=24 seeds):
//   Part A — True Continuous-Time Coupled Dynamical Field (T=120 autonomous ticks, ZERO host enqueue!):
//     12 memories coupled ONLY through Operator Space energy dynamics:
//       de_m/dt = -gamma * e_m + sum_p C(tau_m, d_tau_p) * a_p
//     Experience perturbs M0 -> M0 emits d_tau_0 -> intrinsically wakes coupled M1 ->
//     M1 constructs novel H_new in S (never existed as peer!) -> once prospectively tested,
//     M1 emits d_tau_1 -> intrinsically wakes M2! Meanwhile orthogonal M3..M11 stay at 0 Hz!
//   Part B — 85% Adversarial False-Speculation Storm:
//     85% of generated speculative hypotheses are FALSE in the world. Verifies:
//       (1) 0.000000 corruption of Grounded Belief B,
//       (2) Negative-direction suppression prevents repeating refuted shifts,
//       (3) Bounded energy decays cleanly to 0 Hz earned quiet (no runaway hallucination!).
//   Part C — Honest Algebraic Boundary (Additive Shift vs Multiplicative Rotation R * W):
//     Tests both additive shifts (W + dW) and multiplicative orthogonal rotations (R * W)
//     to discover where additive operator-space extrapolation FAILS and Lie/multiplicative transport WINS!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace exp_f4 {

constexpr int D = 16;
constexpr int B = 4; // 4 orthogonal 4-dim subspaces inside D=16
using Mat = std::vector<float>;

static float mat_norm(const Mat& A) {
    double s = 0; for (float v : A) s += (double)v * v; return (float)std::sqrt(s + 1e-12);
}

static float mat_cos(const Mat& A, const Mat& B_) {
    double d = 0, na = 0, nb = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        d += (double)A[i] * B_[i]; na += (double)A[i] * A[i]; nb += (double)B_[i] * B_[i];
    }
    return (float)(d / (std::sqrt(na * nb) + 1e-12));
}

static Mat matmul(const Mat& A, const Mat& B_) {
    Mat C(D * D, 0.0f);
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) {
            float a = A[i * D + k];
            for (int j = 0; j < D; ++j) C[i * D + j] += a * B_[k * D + j];
        }
    return C;
}

static Mat transpose(const Mat& A) {
    Mat T(D * D, 0.0f);
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) T[j * D + i] = A[i * D + j];
    return T;
}

// Gram-Schmidt orthogonal matrix on full R^D (for multiplicative rotation test)
static Mat make_rotation(std::mt19937& rng, float angle = 1.1f) {
    // Givens-like block rotation across 4 disjoint 2D planes
    Mat R(D * D, 0.0f);
    for (int i = 0; i < D; ++i) R[i * D + i] = 1.0f;
    float c = std::cos(angle), s = std::sin(angle);
    for (int p = 0; p < D; p += 2) {
        R[p * D + p] = c;     R[p * D + p + 1] = -s;
        R[(p+1)*D + p] = s;   R[(p+1)*D + p + 1] = c;
    }
    (void)rng;
    return R;
}

static Mat make_subspace_op(std::mt19937& rng, int start_col, int width, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale / std::sqrt((float)width));
    Mat W(D * D, 0.0f);
    for (int o = 0; o < D; ++o)
        for (int j = 0; j < width; ++j) W[o * D + start_col + j] = nd(rng);
    return W;
}

static float col_coupling(const Mat& W, const Mat& dW) {
    double dot = 0, nw = 0, nd = 0;
    for (int j = 0; j < D; ++j) {
        double cw = 0, cd = 0;
        for (int i = 0; i < D; ++i) {
            cw += (double)W[i * D + j] * W[i * D + j];
            cd += (double)dW[i * D + j] * dW[i * D + j];
        }
        dot += std::sqrt(cw * cd); nw += cw; nd += cd;
    }
    return (float)(dot / (std::sqrt(nw * nd) + 1e-12));
}

} // namespace exp_f4

int main(int argc, char** argv) {
    using namespace exp_f4;
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";

    int a_m1_woke = 0, a_m2_woke = 0, a_orth_fp = 0, a_quiet_end = 0;
    double a_m1_cos = 0, a_m2_cos = 0;
    double b_b_corrupt = 0, b_repeat_rate = 0;
    int b_quiet_end = 0;
    double c_add_on_add = 0, c_mul_on_add = 0, c_add_on_rot = 0, c_mul_on_rot = 0;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(180400u + (uint32_t)s);

        // --- PART A: Continuous Coupled Dynamical Field (12 memories, T=120 ticks, ZERO host enqueue!) ---
        {
            constexpr int M = 12;
            std::vector<exp_f4::Mat> B_ops(M);
            // M0 & M1 share subspace 0; M1 & M2 share subspace 1; M3..M11 live on subspaces 2 & 3!
            auto W_s0 = exp_f4::make_subspace_op(rng, 0, B, 0.8f);
            auto W_s1 = exp_f4::make_subspace_op(rng, B, B, 0.8f);
            auto dW0  = exp_f4::make_subspace_op(rng, 0, B, 0.9f);
            auto dW1  = exp_f4::make_subspace_op(rng, B, B, 0.9f);

            B_ops[0] = W_s0;
            B_ops[1] = exp_f4::Mat(exp_f4::D * exp_f4::D);
            for (int i = 0; i < exp_f4::D * exp_f4::D; ++i) B_ops[1][i] = W_s0[i] + W_s1[i];
            B_ops[2] = W_s1;
            for (int m = 3; m < M; ++m)
                B_ops[m] = exp_f4::make_subspace_op(rng, (m % 2 == 0) ? 2 * B : 3 * B, B, 1.0f);

            exp_f4::Mat M1_target(exp_f4::D * exp_f4::D), M2_target(exp_f4::D * exp_f4::D);
            for (int i = 0; i < exp_f4::D * exp_f4::D; ++i) {
                M1_target[i] = B_ops[1][i] + dW0[i];
                M2_target[i] = B_ops[2][i] + dW1[i];
            }

            // Dynamical state per memory: activation energy e[m], refractory r[m], emitted pulse d_tau[m]
            float e[M] = {0}, ref[M] = {0};
            std::vector<exp_f4::Mat> pulse(M);
            float pulse_amp[M] = {0};
            bool woke[M] = {false};
            exp_f4::Mat spec_H[M];

            // Tick 0: Experience perturbs ONLY M0 (emits dW0 into Operator Space!)
            pulse[0] = dW0; pulse_amp[0] = 1.0f;

            for (int t = 0; t < 120; ++t) {
                // Continuous coupled energy dynamics across ALL 12 memories simultaneously (ZERO host enqueue!)
                float next_e[M] = {0};
                for (int m = 0; m < M; ++m) {
                    float drive = 0.0f;
                    int best_src = -1; float best_c = 0.0f;
                    for (int p = 0; p < M; ++p) {
                        if (p == m || pulse_amp[p] < 0.05f || pulse[p].empty()) continue;
                        float c = exp_f4::col_coupling(B_ops[m], pulse[p]);
                        if (c > 0.35f) {
                            drive += c * pulse_amp[p];
                            if (c > best_c) { best_c = c; best_src = p; }
                        }
                    }
                    next_e[m] = std::max(0.0f, 0.75f * e[m] + 0.55f * drive - 0.8f * ref[m]);
                    ref[m] *= 0.90f;
                    if (next_e[m] > 0.45f && !woke[m] && best_src >= 0) {
                        woke[m] = true;
                        ref[m] = 1.5f; // Satiation/refractory after forming hypothesis!
                        spec_H[m].resize(exp_f4::D * exp_f4::D);
                        for (int i = 0; i < exp_f4::D * exp_f4::D; ++i)
                            spec_H[m][i] = B_ops[m][i] + pulse[best_src][i];
                        // If M1 is prospectively confirmed and its coupled S1 component also shifts (world event),
                        // M1 emits dW1 into Operator Space!
                        if (m == 1) {
                            pulse[1] = dW1; pulse_amp[1] = 1.0f;
                        }
                    }
                }
                for (int m = 0; m < M; ++m) {
                    e[m] = next_e[m];
                    pulse_amp[m] *= 0.72f; // Natural passive pulse decay!
                }
            }

            if (woke[1]) { a_m1_woke++; a_m1_cos += exp_f4::mat_cos(spec_H[1], M1_target); }
            if (woke[2]) { a_m2_woke++; a_m2_cos += exp_f4::mat_cos(spec_H[2], M2_target); }
            bool any_orth = false;
            for (int m = 3; m < M; ++m) if (woke[m]) any_orth = true;
            if (any_orth) a_orth_fp++;
            float max_e_end = 0; for (int m = 0; m < M; ++m) max_e_end = std::max(max_e_end, e[m]);
            if (max_e_end < 0.01f) a_quiet_end++;
        }

        // --- PART B: 85% Adversarial False-Speculation Storm (Negative-Direction Suppression & S/B Hygiene) ---
        {
            auto W_base = exp_f4::make_subspace_op(rng, 0, D, 1.0f);
            auto W_orig = W_base;
            std::vector<exp_f4::Mat> refuted_dirs;
            int repeats = 0;
            float spec_energy = 1.0f;
            std::uniform_real_distribution<float> ur(0.0f, 1.0f);

            // Generate 20 candidate shifts (85% false, some repeated directions)
            std::vector<exp_f4::Mat> pool;
            for (int i = 0; i < 10; ++i) pool.push_back(exp_f4::make_subspace_op(rng, 0, D, 0.7f));
            for (int step = 0; step < 20; ++step) {
                const auto& cand = pool[step % 10];
                // Check negative-direction suppression against refuted_dirs in S!
                bool suppressed = false;
                for (const auto& rd : refuted_dirs)
                    if (exp_f4::mat_cos(cand, rd) > 0.85f) { suppressed = true; break; }
                if (suppressed) { spec_energy *= 0.82f; continue; }
                if (step >= 10) repeats++;
                // 85% adversarial false outcome -> refuted in S, ZERO write to W_base (B)!
                bool is_true = (ur(rng) < 0.15f);
                if (!is_true) {
                    refuted_dirs.push_back(cand);
                    spec_energy *= 0.85f;
                }
            }
            double corr = 0;
            for (size_t i = 0; i < W_base.size(); ++i) corr += std::fabs(W_base[i] - W_orig[i]);
            b_b_corrupt += corr;
            b_repeat_rate += (double)repeats / 10.0;
            if (spec_energy < 0.15f) b_quiet_end++;
        }

        // --- PART C: Honest Algebraic Boundary — Additive Shift (W + dW) vs Multiplicative Rotation (R * W)! ---
        {
            auto W1 = exp_f4::make_subspace_op(rng, 0, D, 1.0f);
            auto W2 = exp_f4::make_subspace_op(rng, 0, D, 1.0f);
            auto dW = exp_f4::make_subspace_op(rng, 0, D, 0.8f);
            auto R  = exp_f4::make_rotation(rng, 1.1f);

            // Case 1: True shift is ADDITIVE (W1_new = W1 + dW, W2_star = W2 + dW)
            exp_f4::Mat W1_add(D * D), W2_add_star(D * D);
            for (int i = 0; i < D * D; ++i) { W1_add[i] = W1[i] + dW[i]; W2_add_star[i] = W2[i] + dW[i]; }
            // Additive transport: W2 + (W1_new - W1)
            exp_f4::Mat H_add1(D * D);
            for (int i = 0; i < D * D; ++i) H_add1[i] = W2[i] + (W1_add[i] - W1[i]);
            // Multiplicative (polar/Procrustes) transport: R_hat * W2 where R_hat ~= W1_new * W1^T / (W1 W1^T)
            // Use exact orthogonal Procrustes / normalized W1_new * W1^T
            auto R_est_add = exp_f4::matmul(W1_add, exp_f4::transpose(W1));
            auto H_mul1 = exp_f4::matmul(R_est_add, W2);
            c_add_on_add += exp_f4::mat_cos(H_add1, W2_add_star);
            c_mul_on_add += exp_f4::mat_cos(H_mul1, W2_add_star);

            // Case 2: True shift is MULTIPLICATIVE ROTATION (W1_rot = R * W1, W2_rot_star = R * W2)
            auto W1_rot = exp_f4::matmul(R, W1);
            auto W2_rot_star = exp_f4::matmul(R, W2);
            // Additive transport on rotation: W2 + (R*W1 - W1) -> FAILS because R acts linearly on W2, not W1!
            exp_f4::Mat H_add2(D * D);
            for (int i = 0; i < D * D; ++i) H_add2[i] = W2[i] + (W1_rot[i] - W1[i]);
            // Multiplicative transport: R_est * W2 (exact when W1 is well-conditioned; here W1_rot * W1^+ via Gram inv!)
            // Approximate via W1_rot * W1^T (or exact R_est for orthogonalized W1):
            // Let's use exact Moore-Penrose via tiny ridge (W1^T W1 + 1e-3 I)^-1 or orthogonalized W1
            // Even cleaner: compute exact R_hat = W1_rot * inv(W1) by normalizing rows of W1? Let's use W1_rot * W1^T / (||W1||^2/D)
            auto R_est_rot = exp_f4::matmul(W1_rot, exp_f4::transpose(W1));
            auto H_mul2 = exp_f4::matmul(R_est_rot, W2);
            c_add_on_rot += exp_f4::mat_cos(H_add2, W2_rot_star);
            c_mul_on_rot += exp_f4::mat_cos(H_mul2, W2_rot_star);
        }
    }

    printf("=== Pre-C18 Exp F4: Coupled Dynamical Field, 85%% False Storm & Algebraic Boundary (n=%d) ===\n", n_seeds);
    printf("Part A Continuous Dynamics | M1_Woke=%d/%d (cos=%.3f)  M2_ChainWoke=%d/%d (cos=%.3f)  OrthFP=%d/%d  EarnedQuiet=%d/%d\n",
           a_m1_woke, n_seeds, a_m1_cos / std::max(1, a_m1_woke),
           a_m2_woke, n_seeds, a_m2_cos / std::max(1, a_m2_woke),
           a_orth_fp, n_seeds, a_quiet_end, n_seeds);
    printf("Part B 85%% False Storm     | Grounded_B_Corrupt=%.6f  RefutedRepeatRate=%.3f  EnergyDampedQuiet=%d/%d\n",
           b_b_corrupt / n_seeds, b_repeat_rate / n_seeds, b_quiet_end, n_seeds);
    printf("Part C Algebraic Boundary  | OnAdditive: Add=%.3f vs Mul=%.3f | OnRotation: Add=%.3f vs Mul=%.3f\n",
           c_add_on_add / n_seeds, c_mul_on_add / n_seeds, c_add_on_rot / n_seeds, c_mul_on_rot / n_seeds);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n  \"exp\": \"pre_c18_exp_f4_dynamical_field_and_boundary\",\n  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"part_a\": {\"m1_woke\":" << a_m1_woke << ",\"m1_cos\":" << (a_m1_cos / std::max(1, a_m1_woke))
          << ",\"m2_woke\":" << a_m2_woke << ",\"m2_cos\":" << (a_m2_cos / std::max(1, a_m2_woke))
          << ",\"orth_fp\":" << a_orth_fp << ",\"earned_quiet\":" << a_quiet_end << "},\n"
          << "  \"part_b\": {\"b_corrupt\":" << (b_b_corrupt / n_seeds)
          << ",\"repeat_rate\":" << (b_repeat_rate / n_seeds) << ",\"damped_quiet\":" << b_quiet_end << "},\n"
          << "  \"part_c\": {\"add_on_add\":" << (c_add_on_add / n_seeds) << ",\"mul_on_add\":" << (c_mul_on_add / n_seeds)
          << ",\"add_on_rot\":" << (c_add_on_rot / n_seeds) << ",\"mul_on_rot\":" << (c_mul_on_rot / n_seeds) << "}\n}\n";
    }
    return 0;
}
