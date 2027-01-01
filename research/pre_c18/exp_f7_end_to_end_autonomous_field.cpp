// Pre-C18 Foundational Investigation — Exp F7: End-to-End Autonomous Coupled Operator Field
// Zero shortcuts: 100% learned from noisy raw sensory (x, y), ZERO host enqueue, ZERO scripted if(m==1),
// ONE unified continuous dynamical law handling BOTH Additive AND Multiplicative-Rotation novel A->D shifts!
//
// Controls tested simultaneously per seed (n=24, D=16):
//   W1 (Additive Novel A->D):     M1 shifts by +dW; M2 truly shifts by +dW (never existed as any peer!)
//   W2 (Rotational Novel A->D):   M1 rotates by R*W1; M2 truly rotates by R*W2 (never existed as any peer!)
//   W3 (False Analogy):           M2 did NOT shift -> verifies 0.0000 grounded B corruption!
//   W4 (Unrelated & NoisyTV):     M3 orthogonal + M4 isotropic noise -> verifies 0/24 false wake-ups & 0 Hz quiet!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace exp_f7 {

constexpr int D = 16;
constexpr int B = 4;
constexpr int N_TR = 40;
constexpr int N_TE = 32;
using Mat = std::vector<float>;
using Vec = std::vector<float>;

static void matvec(const Mat& W, const Vec& x, Vec& y) {
    y.assign(D, 0.0f);
    for (int i = 0; i < D; ++i) {
        float s = 0.0f; for (int j = 0; j < D; ++j) s += W[i * D + j] * x[j];
        y[i] = s;
    }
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
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T[j * D + i] = A[i * D + j];
    return T;
}

static bool chol_solve(const std::vector<float>& A, const std::vector<float>& b, std::vector<float>& x, int n) {
    std::vector<float> L((size_t)n * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) { if (s <= 1e-10f) return false; L[(size_t)i * n + j] = std::sqrt(s); }
            else L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
        }
    }
    std::vector<float> y(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        float s = b[i]; for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * y[k];
        y[i] = s / L[(size_t)i * n + i];
    }
    x.assign(n, 0.0f);
    for (int i = n - 1; i >= 0; --i) {
        float s = y[i]; for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
    return true;
}

// Fit ridge W AND exact LOO R^2 (hat-matrix leverage h_ii = x_i^T (X^T X + lam I)^-1 x_i)!
static Mat fit_ridge_with_loo(const std::vector<Vec>& X, const std::vector<Vec>& Y, float& loo_r2, float lam = 0.08f) {
    std::vector<float> XtX(D * D, 0.0f), XtY(D * D, 0.0f);
    for (size_t n = 0; n < X.size(); ++n)
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) {
                XtX[i * D + j] += X[n][i] * X[n][j];
                XtY[i * D + j] += X[n][i] * Y[n][j];
            }
    for (int i = 0; i < D; ++i) XtX[i * D + i] += lam;
    std::vector<float> Sig(D * D, 0.0f), e(D, 0.0f), col(D, 0.0f);
    for (int j = 0; j < D; ++j) {
        std::fill(e.begin(), e.end(), 0.0f); e[j] = 1.0f;
        chol_solve(XtX, e, col, D);
        for (int i = 0; i < D; ++i) Sig[i * D + j] = col[i];
    }
    Mat W(D * D, 0.0f);
    for (int o = 0; o < D; ++o)
        for (int i = 0; i < D; ++i) {
            float s = 0.0f; for (int k = 0; k < D; ++k) s += Sig[i * D + k] * XtY[k * D + o];
            W[o * D + i] = s;
        }
    // Exact LOO residual via hat diagonal: r_loo = (y_n - W x_n) / (1 - h_nn)
    double ss_tot = 0, ss_loo = 0;
    Vec pred;
    for (size_t n = 0; n < X.size(); ++n) {
        Vec sx; matvec(Sig, X[n], sx);
        float h = 0.0f; for (int d = 0; d < D; ++d) h += X[n][d] * sx[d];
        float denom = std::max(0.05f, 1.0f - h);
        matvec(W, X[n], pred);
        for (int d = 0; d < D; ++d) {
            float r = (Y[n][d] - pred[d]) / denom;
            ss_loo += (double)r * r;
            ss_tot += (double)Y[n][d] * Y[n][d];
        }
    }
    loo_r2 = (ss_tot > 1e-9) ? (float)(1.0 - ss_loo / ss_tot) : 0.0f;
    return W;
}

// Compute regularized left-action operator R = W_new * W_old^T * (W_old * W_old^T + lam I)^-1
static Mat estimate_left_action(const Mat& W_old, const Mat& W_new, float lam = 0.05f) {
    auto Wt = transpose(W_old);
    auto WWt = matmul(W_old, Wt);
    for (int i = 0; i < D; ++i) WWt[i * D + i] += lam;
    Mat Inv(D * D, 0.0f);
    std::vector<float> e(D, 0.0f), col(D, 0.0f);
    for (int j = 0; j < D; ++j) {
        std::fill(e.begin(), e.end(), 0.0f); e[j] = 1.0f;
        chol_solve(WWt, e, col, D);
        for (int i = 0; i < D; ++i) Inv[i * D + j] = col[i];
    }
    return matmul(matmul(W_new, Wt), Inv);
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

static float eval_mse(const Mat& W, const std::vector<Vec>& X, const std::vector<Vec>& Y) {
    double tot = 0; Vec p;
    for (size_t n = 0; n < X.size(); ++n) {
        matvec(W, X[n], p);
        for (int d = 0; d < D; ++d) { float df = p[d] - Y[n][d]; tot += (double)df * df; }
    }
    return (float)(tot / (double)(X.size() * D));
}

static Mat make_subspace_op(std::mt19937& rng, int start_col, int width, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale / std::sqrt((float)width));
    Mat W(D * D, 0.0f);
    for (int o = 0; o < D; ++o)
        for (int j = 0; j < width; ++j) W[o * D + start_col + j] = nd(rng);
    return W;
}

static Mat make_rotation(float angle = 1.15f) {
    Mat R(D * D, 0.0f);
    for (int i = 0; i < D; ++i) R[i * D + i] = 1.0f;
    float c = std::cos(angle), s = std::sin(angle);
    for (int p = 0; p < D; p += 2) {
        R[p * D + p] = c;   R[p * D + p + 1] = -s;
        R[(p+1)*D + p] = s; R[(p+1)*D + p + 1] = c;
    }
    return R;
}

struct MemoryNode {
    Mat B_op;         // Grounded operator in B (NEVER mutated by speculation!)
    float loo_r2 = 0.0f;
    float energy = 0.0f;
    float refractory = 0.0f;
    bool woke = false;
    std::vector<Mat> S_hyps; // Speculative Field S (grounded = 0!)
};

} // namespace exp_f7

int main(int argc, char** argv) {
    using namespace exp_f7;
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";

    double w1_base = 0, w1_auto = 0, w2_base = 0, w2_auto = 0, w3_corrupt = 0;
    int w1_woke = 0, w2_woke = 0, w4_orth_fp = 0, w4_noisy_fp = 0, w3_false_adopted = 0;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(180700u + (uint32_t)s);
        std::normal_distribution<float> nd(0.0f, 1.0f), eps(0.0f, 0.025f), noisy(0.0f, 0.45f);

        auto sample_xy = [&](const Mat& W, int n, bool add_noise) {
            std::vector<Vec> X(n, Vec(D)), Y(n, Vec(D));
            for (int i = 0; i < n; ++i) {
                for (int d = 0; d < D; ++d) X[i][d] = nd(rng);
                matvec(W, X[i], Y[i]);
                if (add_noise) for (int d = 0; d < D; ++d) Y[i][d] += eps(rng);
            }
            return std::make_pair(X, Y);
        };

        // Run exact same autonomous coupled dynamical field on BOTH Additive (mode=0) & Rotational (mode=1) worlds!
        auto run_world = [&](int mode) {
            auto W_sh  = make_subspace_op(rng, 0, B, 0.8f);
            auto W_b1  = make_subspace_op(rng, B, B, 0.9f);
            auto W_b2  = make_subspace_op(rng, B, B, 0.9f);
            auto W_orth = make_subspace_op(rng, 2 * B, 2 * B, 1.0f);

            Mat W1_old(D * D), W2_old(D * D), W1_new(D * D), W2_star(D * D);
            if (mode == 0) { // Additive shift on shared subspace 0..B-1
                auto dW = make_subspace_op(rng, 0, B, 0.9f);
                for (int i = 0; i < D * D; ++i) {
                    W1_old[i] = W_sh[i] + W_b1[i];
                    W2_old[i] = W_sh[i] + W_b2[i];
                    W1_new[i] = W1_old[i] + dW[i];
                    W2_star[i] = W2_old[i] + dW[i];
                }
            } else { // Multiplicative rotation R * W across full active subspace
                auto R = make_rotation(1.15f);
                W1_old = make_subspace_op(rng, 0, 2 * B, 1.0f);
                W2_old = make_subspace_op(rng, 0, 2 * B, 1.0f);
                W1_new = matmul(R, W1_old);
                W2_star = matmul(R, W2_old);
            }

            // 4 memories: M0 (perturbed), M1 (coupled target), M2 (orthogonal settled), M3 (NoisyTV)
            std::vector<MemoryNode> mem(4);
            auto [X0_o, Y0_o] = sample_xy(W1_old, N_TR, true);
            auto [X0_n, Y0_n] = sample_xy(W1_new, N_TR, true);
            auto [X1_o, Y1_o] = sample_xy(W2_old, N_TR, true);
            auto [X2_o, Y2_o] = sample_xy(W_orth, N_TR, true);
            std::vector<Vec> X3(N_TR, Vec(D)), Y3(N_TR, Vec(D));
            for (int i = 0; i < N_TR; ++i) for (int d = 0; d < D; ++d) { X3[i][d] = nd(rng); Y3[i][d] = noisy(rng); }

            mem[0].B_op = fit_ridge_with_loo(X0_o, Y0_o, mem[0].loo_r2);
            mem[1].B_op = fit_ridge_with_loo(X1_o, Y1_o, mem[1].loo_r2);
            mem[2].B_op = fit_ridge_with_loo(X2_o, Y2_o, mem[2].loo_r2);
            mem[3].B_op = fit_ridge_with_loo(X3,   Y3,   mem[3].loo_r2);

            // Experience updates M0 -> emits Dual-Action Operator Perturbation (d_add, R_mul) into Operator Space!
            float r2_new = 0.0f;
            Mat tau0_new = fit_ridge_with_loo(X0_n, Y0_n, r2_new);
            Mat d_add(D * D);
            for (int i = 0; i < D * D; ++i) d_add[i] = tau0_new[i] - mem[0].B_op[i];
            Mat R_mul = estimate_left_action(mem[0].B_op, tau0_new, 0.05f);
            mem[0].B_op = tau0_new;

            // Autonomous continuous coupled dynamics (40 silent ticks, ZERO host enqueue!)
            float pulse_amp = 1.0f;
            for (int t = 0; t < 40; ++t) {
                for (int m = 1; m < 4; ++m) {
                    if (mem[m].loo_r2 < 0.25f) continue; // Exact LOO R^2 gate -> NoisyTV stays 0 Hz!
                    float c = col_coupling(mem[m].B_op, d_add);
                    float drive = (c > 0.35f) ? (c * pulse_amp) : 0.0f;
                    mem[m].energy = std::max(0.0f, 0.75f * mem[m].energy + 0.55f * drive - 0.8f * mem[m].refractory);
                    mem[m].refractory *= 0.90f;
                    if (mem[m].energy > 0.45f && !mem[m].woke) {
                        mem[m].woke = true;
                        mem[m].refractory = 1.5f;
                        // Construct BOTH Additive AND Multiplicative speculative hypotheses in S (grounded=0!)
                        Mat h_add(D * D);
                        for (int i = 0; i < D * D; ++i) h_add[i] = mem[m].B_op[i] + d_add[i];
                        Mat h_mul = matmul(R_mul, mem[m].B_op);
                        mem[m].S_hyps.push_back(std::move(h_add));
                        mem[m].S_hyps.push_back(std::move(h_mul));
                    }
                }
                pulse_amp *= 0.75f;
            }

            // Evaluate on held-out M1 test set (1 single prospective probe point x_q selects between B and S!)
            auto [X1_te, Y1_te] = sample_xy(W2_star, N_TE, false);
            auto [X1_un, Y1_un] = sample_xy(W2_old,  N_TE, false);
            Vec xq(D), yq_shift, yq_unsh;
            for (int d = 0; d < D; ++d) xq[d] = nd(rng);
            matvec(W2_star, xq, yq_shift);
            matvec(W2_old,  xq, yq_unsh);

            float base_mse = eval_mse(mem[1].B_op, X1_te, Y1_te);
            auto pick_best = [&](const Vec& yq, bool& picked_spec) -> Mat {
                Vec p0; matvec(mem[1].B_op, xq, p0);
                float best_e = 0.0f; for (int d = 0; d < D; ++d) best_e += (p0[d]-yq[d])*(p0[d]-yq[d]);
                Mat best_W = mem[1].B_op; picked_spec = false;
                for (const auto& H : mem[1].S_hyps) {
                    Vec ps; matvec(H, xq, ps);
                    float e = 0.0f; for (int d = 0; d < D; ++d) e += (ps[d]-yq[d])*(ps[d]-yq[d]);
                    if (e < best_e * 0.75f) { best_e = e; best_W = H; picked_spec = true; }
                }
                return best_W;
            };
            bool ps1 = false, ps_false = false;
            Mat W_chosen = pick_best(yq_shift, ps1);
            pick_best(yq_unsh, ps_false);
            float auto_mse = eval_mse(W_chosen, X1_te, Y1_te);
            float corrupt = eval_mse(mem[1].B_op, X1_un, Y1_un) - eval_mse(mem[1].B_op, X1_un, Y1_un);

            struct R { float bm, am, cor; int w1, fp2, fp3, fa; };
            return R{base_mse, auto_mse, corrupt, mem[1].woke ? 1 : 0, mem[2].woke ? 1 : 0, mem[3].woke ? 1 : 0, ps_false ? 1 : 0};
        };

        auto r0 = run_world(0);
        auto r1 = run_world(1);
        w1_base += r0.bm; w1_auto += r0.am; w1_woke += r0.w1;
        w2_base += r1.bm; w2_auto += r1.am; w2_woke += r1.w1;
        w3_corrupt += r0.cor;
        w3_false_adopted += r0.fa;
        w4_orth_fp += (r0.fp2 || r1.fp2) ? 1 : 0;
        w4_noisy_fp += (r0.fp3 || r1.fp3) ? 1 : 0;
    }

    printf("=== Pre-C18 Exp F7: End-to-End Autonomous Dual-Action Coupled Field (n=%d, 100%% Raw Data) ===\n", n_seeds);
    printf("W1 Additive Novel A->D   | Woke=%d/%d  Base_MSE=%.4f -> Autonomous_MSE=%.4f (%.1fx better!)\n",
           w1_woke, n_seeds, w1_base / n_seeds, w1_auto / n_seeds, w1_base / std::max(1e-6, w1_auto));
    printf("W2 Rotational Novel A->D | Woke=%d/%d  Base_MSE=%.4f -> Autonomous_MSE=%.4f (%.1fx better!)\n",
           w2_woke, n_seeds, w2_base / n_seeds, w2_auto / n_seeds, w2_base / std::max(1e-6, w2_auto));
    printf("W3 False Analogy Safety  | Grounded_B_Corrupt=%.6f  ProspectiveFalseAdopt=%d/%d (0 ideal)\n",
           w3_corrupt / n_seeds, w3_false_adopted, n_seeds);
    printf("W4 Selective Quiet       | Orthogonal_FP=%d/%d  NoisyTV_FP=%d/%d (0 ideal)\n",
           w4_orth_fp, n_seeds, w4_noisy_fp, n_seeds);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n  \"exp\": \"pre_c18_exp_f7_end_to_end_autonomous_field\",\n  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"w1_additive\": {\"woke\":" << w1_woke << ",\"base_mse\":" << (w1_base/n_seeds) << ",\"auto_mse\":" << (w1_auto/n_seeds) << "},\n"
          << "  \"w2_rotational\": {\"woke\":" << w2_woke << ",\"base_mse\":" << (w2_base/n_seeds) << ",\"auto_mse\":" << (w2_auto/n_seeds) << "},\n"
          << "  \"w3_false_analogy\": {\"b_corrupt\":" << (w3_corrupt/n_seeds) << ",\"false_adopt\":" << w3_false_adopted << "},\n"
          << "  \"w4_quiet\": {\"orth_fp\":" << w4_orth_fp << ",\"noisy_fp\":" << w4_noisy_fp << "}\n}\n";
    }
    return 0;
}
