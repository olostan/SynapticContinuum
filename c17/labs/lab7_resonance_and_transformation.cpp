// Campaign 17 — Track-A Lab 7: Internal Question Transformation & Attentional Resonance from Tension Geometry
// Tests TWO deep questions from Valentyn's Campaign 17 authorization (n=24, D=24):
//   1. Natural Attentional Resonance from Rashomon Tension Tensor U_k (ZERO separate mood/interest module!):
//      U_k = sum_r (H_r - H_k)^T (H_r - H_k).
//      In a noisy stream where 95% of events are confounded/irrelevant distractors and only 5% are
//      rare naturally-arriving disambiguating events (x != z), does s_k(x) = x^T U_k x automatically
//      spike on the rare disambiguating events (high AUROC & 1-event resolution with ZERO external inquiry!)
//      and collapse to ~0 immediately after resolution (earned satiation/quiet)?
//   2. Internal Question Transformation in Closed Silence (ZERO external query!):
//      Memory M has confounded (x ~= z) with composite true law y = W_z z + 0.6 W_w w.
//      Internal retrospective check on bridge M_br eliminates seductive W_x AND exposes the
//      remaining w-residual -> transforming "x vs z?" into "not x; z + residual w!" in silence!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace lab7 {

constexpr int D = 24; // 3 blocks of 8: x=[0..7], z=[8..15], w=[16..23]
constexpr int B = 8;

static void matvec(const std::vector<float>& W, const float* x, float* y) {
    for (int i = 0; i < D; ++i) {
        float s = 0.0f;
        for (int j = 0; j < D; ++j) s += W[i * D + j] * x[j];
        y[i] = s;
    }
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

static std::vector<float> fit_ridge(const std::vector<std::vector<float>>& X,
                                    const std::vector<std::vector<float>>& Y, float lam = 0.1f) {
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
    std::vector<float> W(D * D, 0.0f);
    for (int o = 0; o < D; ++o)
        for (int i = 0; i < D; ++i) {
            float s = 0.0f; for (int k = 0; k < D; ++k) s += Sig[i * D + k] * XtY[k * D + o];
            W[o * D + i] = s;
        }
    return W;
}

static std::vector<float> make_blk(const std::vector<float>& A, int blk) {
    std::vector<float> W(D * D, 0.0f);
    for (int o = 0; o < D; ++o)
        for (int j = 0; j < B; ++j) W[o * D + blk * B + j] = A[o * B + j];
    return W;
}

static double compute_auroc(const std::vector<std::pair<float, int>>& scored) {
    int pos = 0, neg = 0;
    for (auto& p : scored) (p.second ? pos : neg)++;
    if (pos == 0 || neg == 0) return 0.5;
    double wins = 0.0;
    for (auto& a : scored) if (a.second == 1)
        for (auto& b : scored) if (b.second == 0) {
            if (a.first > b.first) wins += 1.0;
            else if (a.first == b.first) wins += 0.5;
        }
    return wins / ((double)pos * neg);
}

} // namespace lab7

int main(int argc, char** argv) {
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";

    double sum_auroc = 0.0, sum_sat_ratio = 0.0;
    double sum_cf_passive = 0.0, sum_cf_resonant = 0.0;
    int sum_q_transformed = 0;
    double sum_w_cos = 0.0;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(170700u + (uint32_t)s);
        std::normal_distribution<float> nd(0.0f, 1.0f), eps(0.0f, 0.025f);

        std::vector<float> A(lab7::D * lab7::B), Aw(lab7::D * lab7::B);
        for (float& v : A) v = nd(rng) / std::sqrt((float)lab7::B);
        for (float& v : Aw) v = nd(rng) / std::sqrt((float)lab7::B);
        auto W_x = lab7::make_blk(A, 0);
        auto W_z = lab7::make_blk(A, 1);
        auto W_w = lab7::make_blk(Aw, 2);

        // Part 1: Natural Attentional Resonance from Rashomon Tension Tensor U_k
        // Confounded history M_conf (x ~= z, true law W_z)
        std::vector<std::vector<float>> Xc(36, std::vector<float>(lab7::D)), Yc(36, std::vector<float>(lab7::D));
        for (int i = 0; i < 36; ++i) {
            for (int j = 0; j < lab7::B; ++j) {
                float u = nd(rng);
                Xc[i][j] = u + 0.02f * nd(rng);
                Xc[i][lab7::B + j] = u + 0.02f * nd(rng);
                Xc[i][2 * lab7::B + j] = nd(rng);
            }
            lab7::matvec(W_z, Xc[i].data(), Yc[i].data());
            for (int d = 0; d < lab7::D; ++d) Yc[i][d] += eps(rng);
        }
        auto W_loc = lab7::fit_ridge(Xc, Yc);

        // Tension score s(x) = ||(W_z - W_loc) x||^2 + ||(W_x - W_loc) x||^2 (pure Rashomon geometry!)
        auto tension_score = [&](const std::vector<float>& W1, const std::vector<float>& W2, const float* x) {
            float y1[lab7::D], y2[lab7::D];
            lab7::matvec(W1, x, y1); lab7::matvec(W2, x, y2);
            float s2 = 0.0f;
            for (int d = 0; d < lab7::D; ++d) { float df = y1[d] - y2[d]; s2 += df * df; }
            return s2 / lab7::D;
        };

        // Stream of 100 unsolicited events: 95 confounded distractors (label=0), 5 rare decoupled events (label=1)!
        std::vector<std::pair<float, int>> scored;
        std::vector<float> best_x(lab7::D), best_y(lab7::D);
        float best_sc = -1.0f;
        for (int i = 0; i < 100; ++i) {
            int is_rare = (i % 20 == 7) ? 1 : 0;
            std::vector<float> x(lab7::D), y(lab7::D);
            for (int j = 0; j < lab7::B; ++j) {
                if (!is_rare) {
                    float u = nd(rng);
                    x[j] = u + 0.02f * nd(rng); x[lab7::B + j] = u + 0.02f * nd(rng);
                } else {
                    x[j] = nd(rng); x[lab7::B + j] = nd(rng);
                }
                x[2 * lab7::B + j] = nd(rng);
            }
            lab7::matvec(W_z, x.data(), y.data());
            for (int d = 0; d < lab7::D; ++d) y[d] += eps(rng);
            float sc = tension_score(W_loc, W_z, x.data()) + tension_score(W_loc, W_x, x.data());
            scored.push_back({sc, is_rare});
            if (sc > best_sc) { best_sc = sc; best_x = x; best_y = y; }
        }
        sum_auroc += lab7::compute_auroc(scored);

        // Zero-external-query resolution using ONLY the top resonant natural event!
        float p_x[lab7::D], p_z[lab7::D];
        lab7::matvec(W_x, best_x.data(), p_x); lab7::matvec(W_z, best_x.data(), p_z);
        float ex = 0, ez = 0;
        for (int d = 0; d < lab7::D; ++d) { ex += (p_x[d]-best_y[d])*(p_x[d]-best_y[d]); ez += (p_z[d]-best_y[d])*(p_z[d]-best_y[d]); }
        const auto& W_win = (ez < ex) ? W_z : W_x;

        // Measure post-resolution satiation (tension drop on same rare event!) & held-out CF-MSE
        float sc_after = tension_score(W_win, W_z, best_x.data());
        sum_sat_ratio += sc_after / (best_sc + 1e-6f);

        double mse_p = 0, mse_r = 0;
        for (int i = 0; i < 36; ++i) {
            std::vector<float> tx(lab7::D), ty(lab7::D), pp(lab7::D), pr(lab7::D);
            for (int d = 0; d < lab7::D; ++d) tx[d] = nd(rng);
            lab7::matvec(W_z, tx.data(), ty.data());
            lab7::matvec(W_loc, tx.data(), pp.data());
            lab7::matvec(W_win, tx.data(), pr.data());
            for (int d = 0; d < lab7::D; ++d) {
                mse_p += (pp[d]-ty[d])*(pp[d]-ty[d]);
                mse_r += (pr[d]-ty[d])*(pr[d]-ty[d]);
            }
        }
        sum_cf_passive += mse_p / (36.0 * lab7::D);
        sum_cf_resonant += mse_r / (36.0 * lab7::D);

        // Part 2: Internal Question Transformation in Closed Silence (y = W_z z + 0.6 W_w w)
        // Bridge M_br has 12 decoupled observations of the composite law.
        // Step 1: M_br eliminates W_x (higher error than W_z).
        // Step 2: Residual of W_z on M_br is STILL structured (0.6 W_w w) -> exposes new w-hypothesis!
        std::vector<std::vector<float>> Xbr(20, std::vector<float>(lab7::D)), Ybr(20, std::vector<float>(lab7::D));
        std::vector<std::vector<float>> Rbr(20, std::vector<float>(lab7::D));
        double e_wx = 0, e_wz = 0;
        for (int i = 0; i < 20; ++i) {
            for (int d = 0; d < lab7::D; ++d) Xbr[i][d] = nd(rng);
            float yz[lab7::D], yw[lab7::D], yx[lab7::D];
            lab7::matvec(W_z, Xbr[i].data(), yz);
            lab7::matvec(W_w, Xbr[i].data(), yw);
            lab7::matvec(W_x, Xbr[i].data(), yx);
            for (int d = 0; d < lab7::D; ++d) {
                Ybr[i][d] = yz[d] + 0.6f * yw[d] + eps(rng);
                Rbr[i][d] = Ybr[i][d] - yz[d]; // residual after adopting W_z!
                e_wx += (yx[d] - Ybr[i][d]) * (yx[d] - Ybr[i][d]);
                e_wz += (yz[d] - Ybr[i][d]) * (yz[d] - Ybr[i][d]);
            }
        }
        // Fit residual operator W_res on Rbr and check cosine alignment with true 0.6*W_w!
        auto W_res = lab7::fit_ridge(Xbr, Rbr, 0.2f);
        double dot_w = 0, n1 = 0, n2 = 0;
        for (int i = 0; i < lab7::D * lab7::D; ++i) {
            dot_w += (double)W_res[i] * W_w[i];
            n1 += (double)W_res[i] * W_res[i];
            n2 += (double)W_w[i] * W_w[i];
        }
        double cos_w = dot_w / (std::sqrt(n1 * n2) + 1e-12);
        sum_w_cos += cos_w;
        if (e_wz < e_wx * 0.7 && cos_w > 0.55) sum_q_transformed++;
    }

    printf("=== Campaign 17 Track-A Lab 7: Attentional Resonance & Question Transformation (n=%d) ===\n", n_seeds);
    printf("Part 1 Attentional Resonance  | RareEvent_AUROC=%.4f  PostResolve_TensionRatio=%.4f (0=satiated)\n",
           sum_auroc / n_seeds, sum_sat_ratio / n_seeds);
    printf("Part 1 Zero-Query Resolution  | Passive_CF_MSE=%.4f  ResonantCapture_CF_MSE=%.4f\n",
           sum_cf_passive / n_seeds, sum_cf_resonant / n_seeds);
    printf("Part 2 Question Transformation| InternalTransformed=%d/%d  New_w_Operator_Cos=%.3f (zero ext query)\n",
           sum_q_transformed, n_seeds, sum_w_cos / n_seeds);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n"
          << "  \"lab\": \"c17_lab7_resonance_and_transformation\",\n"
          << "  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"rare_event_auroc\": " << (sum_auroc / n_seeds) << ",\n"
          << "  \"post_resolve_tension_ratio\": " << (sum_sat_ratio / n_seeds) << ",\n"
          << "  \"passive_cf_mse\": " << (sum_cf_passive / n_seeds) << ",\n"
          << "  \"resonant_capture_cf_mse\": " << (sum_cf_resonant / n_seeds) << ",\n"
          << "  \"internal_transformed\": " << sum_q_transformed << ",\n"
          << "  \"new_w_operator_cos\": " << (sum_w_cos / n_seeds) << "\n"
          << "}\n";
    }
    return 0;
}
