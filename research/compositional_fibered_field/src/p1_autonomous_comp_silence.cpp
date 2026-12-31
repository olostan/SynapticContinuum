// Pre-C15 Probe P1: Autonomous Self-Renewing Compositional Silence With Strict 3-Fold Multiplicity Control!
// NO prescribed 3-stage pipeline! ONE single local law runs repeatedly in silence until 0 units accept a new
// structure (literal 0 Hz earned quiet):
//   - Any unexplained chart k searches single & pairwise compositions (U_b o U_a) from the CURRENT operator pool O.
//   - Uses 3 strictly disjoint anchor folds (Fit / Select / Confirm) + Bonferroni-corrected paired t-test!
//   - Accepting a composition adds it to O, autonomously expanding the adjacent possible for the next silence round!
// Tests: (1) Nested Depth-3 World (D=B o A, E=C o D, F=A o E), (2) NOISY_TV, (3) FLAT, (4) INCOMPAT_NONLINEAR.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

constexpr int D = 16; // compact for fast exact D x D operator composition study across n=16 seeds
constexpr int N_ANC = 48; // 3 strictly disjoint folds of 16: Fit[0..15], Select[16..31], Confirm[32..47]

struct Mat {
    float m[D * D];
    Mat() { for (int i = 0; i < D*D; ++i) m[i] = 0.0f; }
    static Mat eye() { Mat r; for (int i = 0; i < D; ++i) r.m[i*D+i] = 1.0f; return r; }
    void apply(const float* x, float* y) const {
        for (int i = 0; i < D; ++i) {
            float s = 0; for (int j = 0; j < D; ++j) s += m[i*D+j] * x[j];
            y[i] = s;
        }
    }
    static Mat compose(const Mat& B, const Mat& A) {
        Mat C;
        for (int i = 0; i < D; ++i)
            for (int k = 0; k < D; ++k) {
                float bik = B.m[i*D+k];
                for (int j = 0; j < D; ++j) C.m[i*D+j] += bik * A.m[k*D+j];
            }
        return C;
    }
};

static Mat rand_orth_rot(std::mt19937& rng, float scale) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Mat Q;
    for (int c = 0; c < D; ++c) {
        float v[D]; for (int i = 0; i < D; ++i) v[i] = nd(rng);
        for (int p = 0; p < c; ++p) {
            float dp = 0; for (int i = 0; i < D; ++i) dp += v[i]*Q.m[i*D+p];
            for (int i = 0; i < D; ++i) v[i] -= dp*Q.m[i*D+p];
        }
        float n = 0; for (int i = 0; i < D; ++i) n += v[i]*v[i];
        n = std::sqrt(n + 1e-12f);
        for (int i = 0; i < D; ++i) Q.m[i*D+c] = scale * v[i] / n;
    }
    return Q;
}

struct Anchor { float x[D], y[D]; };

struct UnexplainedChart {
    std::vector<Anchor> ancs; // 48 immutable grounded episodes
    bool resolved = false;
    int resolved_round = -1;
    Mat learned_op;
    double pre_mse = 0.0, post_mse = 0.0;
};

static double eval_op_fold(const std::vector<Anchor>& ancs, int a0, int a1, const Mat& op, float beta) {
    double s = 0;
    for (int a = a0; a < a1; ++a) {
        float p[D]; op.apply(ancs[a].x, p);
        for (int i = 0; i < D; ++i) { float d = ancs[a].y[i] - beta * p[i]; s += d * d; }
    }
    return s / ((a1 - a0) * D);
}

// One strictly uniform, unscripted endogenous silence loop with 3-fold split + Bonferroni paired t-test!
struct SilenceRunResult {
    int total_rounds = 0;
    int resolved_count = 0;
    int r_D = -1, r_E = -1, r_F = -1;
    double post_mse_mean = 0.0;
};

static SilenceRunResult run_autonomous_silence(std::vector<Mat> pool, std::vector<UnexplainedChart>& charts) {
    SilenceRunResult res;
    for (int rnd = 1; rnd <= 8; ++rnd) {
        res.total_rounds = rnd;
        int newly_resolved = 0;
        std::vector<Mat> new_ops;

        // Build candidate set from CURRENT pool O: all singles U_a and compositions U_b o U_a
        std::vector<Mat> cands = pool;
        int P = (int)pool.size();
        for (int b = 0; b < P; ++b)
            for (int a = 0; a < P; ++a)
                cands.push_back(Mat::compose(pool[b], pool[a]));
        int N_cand = (int)cands.size();
        // Bonferroni-adjusted critical t-value for 15 DOF (alpha = 0.001 / N_cand -> ~5.0 + 0.4*log(N_cand))
        double t_crit = 4.5 + 0.45 * std::log((double)std::max(1, N_cand));

        for (size_t ci = 0; ci < charts.size(); ++ci) {
            auto& ch = charts[ci];
            if (ch.resolved) continue;
            // Base MSE on Select fold (null prediction y_hat = 0)
            double base_sel = eval_op_fold(ch.ancs, 16, 32, Mat(), 0.0f);
            if (base_sel < 0.01) continue; // already flat!

            int best_idx = -1;
            float best_beta = 0.0f;
            double best_sel = base_sel;

            for (int m = 0; m < N_cand; ++m) {
                // Fit optimal scalar gain beta strictly on Fold 1 (Fit: 0..15)
                double num = 0, den = 1e-8;
                for (int a = 0; a < 16; ++a) {
                    float p[D]; cands[m].apply(ch.ancs[a].x, p);
                    for (int i = 0; i < D; ++i) { num += p[i] * ch.ancs[a].y[i]; den += p[i] * p[i]; }
                }
                float beta = (float)(num / den);
                // Score strictly on Fold 2 (Select: 16..31)
                double sel_mse = eval_op_fold(ch.ancs, 16, 32, cands[m], beta);
                if (sel_mse < best_sel) { best_sel = sel_mse; best_idx = m; best_beta = beta; }
            }

            if (best_idx >= 0 && best_sel < base_sel * 0.70) {
                // STRICT MULTIPLICITY-CONTROLLED CONFIRMATION on untouched Fold 3 (Confirm: 32..47)!
                double diffs[16], mean_d = 0;
                double base_c = 0, new_c = 0;
                for (int a = 32; a < 48; ++a) {
                    float p[D]; cands[best_idx].apply(ch.ancs[a].x, p);
                    double e0 = 0, e1 = 0;
                    for (int i = 0; i < D; ++i) {
                        e0 += ch.ancs[a].y[i] * ch.ancs[a].y[i];
                        float d = ch.ancs[a].y[i] - best_beta * p[i];
                        e1 += d * d;
                    }
                    diffs[a - 32] = (e0 - e1) / D;
                    mean_d += diffs[a - 32];
                    base_c += e0 / D; new_c += e1 / D;
                }
                mean_d /= 16.0;
                double var_d = 0;
                for (int k = 0; k < 16; ++k) var_d += (diffs[k] - mean_d) * (diffs[k] - mean_d);
                var_d /= 15.0;
                double t_stat = mean_d / (std::sqrt(var_d / 16.0) + 1e-9);

                if (t_stat > t_crit && new_c < base_c * 0.65) {
                    ch.resolved = true;
                    ch.resolved_round = rnd;
                    ch.learned_op = cands[best_idx];
                    for (int i = 0; i < D*D; ++i) ch.learned_op.m[i] *= best_beta;
                    ch.post_mse = new_c / 16.0;
                    new_ops.push_back(ch.learned_op);
                    newly_resolved++;
                    res.resolved_count++;
                }
            }
        }
        // Add newly discovered operators to pool O -> autonomously opens new compositional space for next round!
        for (const auto& op : new_ops) pool.push_back(op);
        if (newly_resolved == 0) break; // Earned 0 Hz quiet!
    }
    if (charts.size() >= 3) { res.r_D = charts[0].resolved_round; res.r_E = charts[1].resolved_round; res.r_F = charts[2].resolved_round; }
    double sm = 0;
    for (auto& ch : charts) sm += ch.resolved ? ch.post_mse : ch.pre_mse;
    res.post_mse_mean = sm / charts.size();
    return res;
}

int main() {
    const int N_SEEDS = 16;
    auto run_world = [&](const char* label, int mode) {
        int tot_res = 0, full_3stage = 0, sum_rD = 0, sum_rE = 0, sum_rF = 0, sum_rnds = 0;
        double sum_pre = 0, sum_post = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            std::mt19937 rng(151001u + s * 41u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            // Primitive operators learned from open experience (with slight realistic estimation noise ~0.04!)
            Mat A_true = rand_orth_rot(rng, 0.92f);
            Mat B_true = rand_orth_rot(rng, 0.92f);
            Mat C_true = rand_orth_rot(rng, 0.92f);
            auto noisy_copy = [&](const Mat& M) {
                Mat R = M; for (int i = 0; i < D*D; ++i) R.m[i] += 0.03f * nd(rng); return R;
            };
            std::vector<Mat> pool = {noisy_copy(A_true), noisy_copy(B_true), noisy_copy(C_true)};

            Mat D_true = Mat::compose(B_true, A_true); // Depth 1 composition
            Mat E_true = Mat::compose(C_true, D_true); // Depth 2 composition (requires D!)
            Mat F_true = Mat::compose(A_true, E_true); // Depth 3 composition (requires E!)

            std::vector<UnexplainedChart> charts(3);
            Mat targets[3] = {D_true, E_true, F_true};
            for (int c = 0; c < 3; ++c) {
                charts[c].ancs.resize(N_ANC);
                double pm = 0;
                for (int a = 0; a < N_ANC; ++a) {
                    for (int i = 0; i < D; ++i) charts[c].ancs[a].x[i] = 0.5f * nd(rng);
                    if (mode == 0) { // Nested Depth-3 Compositional World
                        targets[c].apply(charts[c].ancs[a].x, charts[c].ancs[a].y);
                        for (int i = 0; i < D; ++i) charts[c].ancs[a].y[i] += 0.08f * nd(rng);
                    } else if (mode == 1) { // NOISY_TV Null
                        for (int i = 0; i < D; ++i) charts[c].ancs[a].y[i] = 0.5f * nd(rng);
                    } else if (mode == 2) { // FLAT Null
                        for (int i = 0; i < D; ++i) charts[c].ancs[a].y[i] = 0.03f * nd(rng);
                    } else { // INCOMPAT_NONLINEAR (elementwise sin(2x) + x^2, NOT in composition algebra!)
                        for (int i = 0; i < D; ++i) {
                            float xv = charts[c].ancs[a].x[i];
                            charts[c].ancs[a].y[i] = 0.4f * std::sin(2.5f * xv) + 0.3f * (xv * xv - 0.25f) + 0.08f * nd(rng);
                        }
                    }
                    for (int i = 0; i < D; ++i) pm += charts[c].ancs[a].y[i] * charts[c].ancs[a].y[i];
                }
                charts[c].pre_mse = pm / (N_ANC * D);
                sum_pre += charts[c].pre_mse / 3.0;
            }
            auto r = run_autonomous_silence(pool, charts);
            tot_res += r.resolved_count;
            sum_rnds += r.total_rounds;
            sum_post += r.post_mse_mean;
            if (r.r_D == 1 && r.r_E == 2 && r.r_F == 3) full_3stage++;
            if (r.r_D > 0) sum_rD += r.r_D;
            if (r.r_E > 0) sum_rE += r.r_E;
            if (r.r_F > 0) sum_rF += r.r_F;
        }
        std::printf("  %-26s | resolved=%2d/48 | exact_1->2->3=%2d/16 | mean_rnds=%.2f | MSE %.4f -> %.4f\n",
            label, tot_res, full_3stage, (double)sum_rnds/N_SEEDS, sum_pre/N_SEEDS, sum_post/N_SEEDS);
    };
    std::printf("=== Pre-C15 Probe P1: Autonomous Compositional Silence + 3-Fold Bonferroni Control (n=%d) ===\n", N_SEEDS);
    run_world("Nested Depth-3 (D,E,F)", 0);
    run_world("NOISY_TV Null", 1);
    run_world("FLAT Null", 2);
    run_world("INCOMPAT_NONLINEAR Null", 3);
    return 0;
}
