// SO-16 Suite W2C: Endogenous Online Local Plasticity Rule Adaptation ("Grow the Rules", I38/I05/I29).
//
// Tests whether a persistent continuous medium can adapt its OWN local synaptic plasticity rule ONLINE
// from internal experience alone (zero external optimizer like CMA-ES, zero regime ID oracle!) across
// 4 unseen non-stationary regimes in a single continuous lifetime (T = 4,800 ticks):
//   - Era 1 (t=0..1199):    Stationary structured world (Subspace A)
//   - Era 2 (t=1200..2399): High-noise distractor storm on Subspace A (tests noise immunity / protection)
//   - Era 3 (t=2400..3599): Abrupt contingency reversal on Subspace A (tests metaplastic unfreezing!)
//   - Era 4 (t=3600..4799): New orthogonal Subspace B learning + retention of Era-3 Subspace A (stability-plasticity)
//
// Local Endogenous Rule Controller (strictly local signals: local prediction error e_i, local surprise EMA s_i,
// local volatility/CUSUM v_i, and synapse-level Fisher-like precision / eligibility trace omega_ij):
//   - Adapts per-neuron effective learning rate eta_i(t), per-synapse protection gate g_ij(t),
//     and local Hebbian vs predictive-error vs homeostatic rule weights (alpha_pred, alpha_hebb, alpha_decay)
//     purely from endogenous local statistics!
//
// Baselines:
//   1. ENDOGENOUS_META_RULE (ours): Online local metaplastic rule adaptation (precision + volatility unfreezing).
//   2. FIXED_FAST_PLAST: Fixed high learning rate (fast reversal, destroyed by Era-2 noise & Era-4 forgetting).
//   3. FIXED_SLOW_PROTECTED: Fixed low learning rate + constant protection (survives noise, fails Era-3 reversal).
//   4. FIXED_HYBRID_TUNED: Fixed mid-range learning rate + moderate protection.
//   5. ONLINE_FISHER_EWC: Classical online EWC (diagonal Fisher consolidation without volatility unfreezing).
//   6. SHUFFLED_META_CTRL: Causal control — exact same metaplastic gate magnitudes, temporally shuffled!
//
// Compile: g++ -O3 -std=c++20 -pthread src/so16_w2c_endogenous_rule_adaptation.cpp -o /tmp/so16_w2c

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static constexpr int D = 24;          // Full input/output space
static constexpr int D_SUB = 12;      // Subspace A = dims 0..11, Subspace B = dims 12..23
static constexpr int T_ERA = 240;
static constexpr int T_TOTAL = 4 * T_ERA;
static constexpr int N_EVAL = 128;

using Vec = std::vector<double>;
using Mat = std::vector<double>;  // D x D

static inline double dotv(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
static inline double normv(const Vec& a) { return std::sqrt(std::max(0.0, dotv(a, a))); }
static inline double cosv(const Vec& a, const Vec& b) {
    double na = normv(a), nb = normv(b);
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return dotv(a, b) / (na * nb);
}
static inline Vec mv(const Mat& M, const Vec& x) {
    Vec y(D, 0.0);
    for (int i = 0; i < D; ++i) {
        double s = 0.0;
        for (int j = 0; j < D; ++j) s += M[i * D + j] * x[j];
        y[i] = s;
    }
    return y;
}
static inline Mat random_block_ortho(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat M(D * D, 0.0);
    // Block A (0..D_SUB-1) and Block B (D_SUB..D-1) independently orthogonal
    for (int blk = 0; blk < 2; ++blk) {
        int off = blk * D_SUB;
        for (int i = 0; i < D_SUB; ++i) {
            for (int j = 0; j < D_SUB; ++j) M[(off + i) * D + (off + j)] = nd(rng);
            for (int k = 0; k < i; ++k) {
                double dp = 0.0;
                for (int j = 0; j < D_SUB; ++j)
                    dp += M[(off + i) * D + (off + j)] * M[(off + k) * D + (off + j)];
                for (int j = 0; j < D_SUB; ++j)
                    M[(off + i) * D + (off + j)] -= dp * M[(off + k) * D + (off + j)];
            }
            double n = 0.0;
            for (int j = 0; j < D_SUB; ++j) n += M[(off + i) * D + (off + j)] * M[(off + i) * D + (off + j)];
            n = std::sqrt(std::max(n, 1e-12));
            for (int j = 0; j < D_SUB; ++j) M[(off + i) * D + (off + j)] /= n;
        }
    }
    return M;
}
static inline Vec random_subspace_unit(std::mt19937_64& rng, int blk) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Vec v(D, 0.0);
    int off = blk * D_SUB;
    double n2 = 0.0;
    for (int i = 0; i < D_SUB; ++i) {
        v[off + i] = nd(rng);
        n2 += v[off + i] * v[off + i];
    }
    double n = std::sqrt(std::max(n2, 1e-12));
    for (int i = 0; i < D_SUB; ++i) v[off + i] /= n;
    return v;
}

struct StepData {
    Vec x;
    Vec y_obs;  // observed target (noisy in Era 2, reversed in Era 3, subspace B in Era 4)
    int era;
};

struct World {
    Mat W_A1;       // Era 1 & 2 true map on Subspace A
    Mat W_A_rev;    // Era 3 & 4 reversed true map on Subspace A (-W_A1)
    Mat W_B;        // Era 4 true map on Subspace B
    std::vector<StepData> steps;
    std::vector<Vec> evalA_x, evalA_y1, evalA_yrev;
    std::vector<Vec> evalB_x, evalB_y;
};

static World generate_world(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);

    World w;
    Mat W0 = random_block_ortho(rng);
    w.W_A1 = W0;
    w.W_A_rev = W0;
    for (int i = 0; i < D_SUB; ++i)
        for (int j = 0; j < D_SUB; ++j)
            w.W_A_rev[i * D + j] = -W0[i * D + j];
    w.W_B = W0;

    w.steps.resize(T_TOTAL);
    for (int t = 0; t < T_TOTAL; ++t) {
        int era = t / T_ERA;
        StepData& sd = w.steps[t];
        sd.era = era;
        if (era == 0) {
            // Era 1: Clean stationary Subspace A
            sd.x = random_subspace_unit(rng, 0);
            sd.y_obs = mv(w.W_A1, sd.x);
            for (int i = 0; i < D_SUB; ++i) sd.y_obs[i] += 0.05 * nd(rng);
        } else if (era == 1) {
            // Era 2: High-noise distractor storm! 85% of ticks are pure random high-amplitude noise targets,
            // 15% are true Subspace A with heavy noise (genuine stability-plasticity Pareto stress test!)
            sd.x = random_subspace_unit(rng, 0);
            if (ud(rng) < 0.85) {
                sd.y_obs = random_subspace_unit(rng, 0);
                for (int i = 0; i < D_SUB; ++i) sd.y_obs[i] *= 2.2;
            } else {
                sd.y_obs = mv(w.W_A1, sd.x);
                for (int i = 0; i < D_SUB; ++i) sd.y_obs[i] += 0.25 * nd(rng);
            }
        } else if (era == 2) {
            // Era 3: Abrupt STRUCTURED contingency reversal on Subspace A (consistent new truth!)
            // Unlike Era 2's random high-variance noise, Era 3 has CONSISTENT directional prediction error!
            sd.x = random_subspace_unit(rng, 0);
            sd.y_obs = mv(w.W_A_rev, sd.x);
            for (int i = 0; i < D_SUB; ++i) sd.y_obs[i] += 0.05 * nd(rng);
        } else {
            // Era 4: Learn new Subspace B (85% ticks) + rare Subspace A refresh (15% ticks, noisy)
            if (ud(rng) < 0.85) {
                sd.x = random_subspace_unit(rng, 1);
                sd.y_obs = mv(w.W_B, sd.x);
                for (int i = D_SUB; i < D; ++i) sd.y_obs[i] += 0.05 * nd(rng);
            } else {
                sd.x = random_subspace_unit(rng, 0);
                sd.y_obs = random_subspace_unit(rng, 0);  // Distractor interference on A during B learning!
            }
        }
    }

    w.evalA_x.resize(N_EVAL); w.evalA_y1.resize(N_EVAL); w.evalA_yrev.resize(N_EVAL);
    w.evalB_x.resize(N_EVAL); w.evalB_y.resize(N_EVAL);
    for (int i = 0; i < N_EVAL; ++i) {
        w.evalA_x[i] = random_subspace_unit(rng, 0);
        w.evalA_y1[i] = mv(w.W_A1, w.evalA_x[i]);
        w.evalA_yrev[i] = mv(w.W_A_rev, w.evalA_x[i]);
        w.evalB_x[i] = random_subspace_unit(rng, 1);
        w.evalB_y[i] = mv(w.W_B, w.evalB_x[i]);
    }
    return w;
}

enum Arm {
    ENDOGENOUS_META_RULE = 0,
    FIXED_FAST_PLAST = 1,
    FIXED_SLOW_PROTECTED = 2,
    FIXED_HYBRID_TUNED = 3,
    ONLINE_FISHER_EWC = 4,
    SHUFFLED_META_CTRL = 5,
    N_ARMS = 6
};

static const char* arm_name(int a) {
    switch (a) {
        case ENDOGENOUS_META_RULE: return "ENDOGENOUS_META_RULE";
        case FIXED_FAST_PLAST: return "FIXED_FAST_PLAST";
        case FIXED_SLOW_PROTECTED: return "FIXED_SLOW_PROTECTED";
        case FIXED_HYBRID_TUNED: return "FIXED_HYBRID_TUNED";
        case ONLINE_FISHER_EWC: return "ONLINE_FISHER_EWC";
        case SHUFFLED_META_CTRL: return "SHUFFLED_META_CTRL";
        default: return "UNKNOWN";
    }
}

struct RootResult {
    double e1_acc = 0.0;        // Subspace A at end of Era 1
    double e2_noise_acc = 0.0;  // Subspace A survival at end of Era 2 (noise immunity!)
    double e3_rev_acc = 0.0;    // Subspace A reversed at end of Era 3 (metaplastic unfreezing!)
    double e4_newB_acc = 0.0;   // Subspace B acquisition at end of Era 4
    double e4_retA_acc = 0.0;   // Subspace A retention at end of Era 4 (stability-plasticity!)
    double composite = 0.0;     // Mean of all 5 developmental competencies
    double mean_eta_e1 = 0.0, mean_eta_e2 = 0.0, mean_eta_e3 = 0.0, mean_eta_e4 = 0.0;
};

static double eval_cos(const Mat& W, const std::vector<Vec>& X, const std::vector<Vec>& Y) {
    double s = 0.0;
    for (size_t i = 0; i < X.size(); ++i) s += cosv(mv(W, X[i]), Y[i]);
    return s / X.size();
}

static RootResult run_arm(const World& w, int arm, uint64_t seed,
                          const std::vector<double>* ext_eta_trace = nullptr,
                          std::vector<double>* out_eta_trace = nullptr) {
    Mat W(D * D, 0.0);
    Mat W_star(D * D, 0.0);      // Consolidated anchor weights (for EWC / metaplastic protection)
    Mat omega(D * D, 0.0);       // Per-synapse local consolidation / Fisher precision
    Mat g_ema(D * D, 0.0);       // Local signed gradient EMA per synapse (distinguishes structured shift vs zero-mean noise!)
    Mat g_var(D * D, 0.0);       // Local gradient energy EMA per synapse

    if (out_eta_trace) out_eta_trace->resize(T_TOTAL, 0.0);

    RootResult res;
    double eta_sum[4] = {};
    int eta_cnt[4] = {};

    for (int t = 0; t < T_TOTAL; ++t) {
        const StepData& sd = w.steps[t];
        Vec pred = mv(W, sd.x);
        Vec err(D, 0.0);
        for (int i = 0; i < D; ++i) err[i] = sd.y_obs[i] - pred[i];

        double step_eta_avg = 0.0;

        if (arm == FIXED_FAST_PLAST) {
            double eta = 0.25;
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    W[i * D + j] += eta * err[i] * sd.x[j];
            step_eta_avg = eta;
        } else if (arm == FIXED_SLOW_PROTECTED) {
            double eta = 0.03;
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    W[i * D + j] += eta * err[i] * sd.x[j];
            step_eta_avg = eta;
        } else if (arm == FIXED_HYBRID_TUNED) {
            double eta = 0.10;
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    W[i * D + j] += eta * err[i] * sd.x[j];
            step_eta_avg = eta;
        } else if (arm == ONLINE_FISHER_EWC) {
            // Classical Online EWC: diagonal Fisher accumulates monotonically with slow decay,
            // pulling W toward W_star without volatility-driven unfreezing!
            double eta = 0.16;
            double lam_ewc = 1.8;
            for (int i = 0; i < D; ++i) {
                for (int j = 0; j < D; ++j) {
                    int idx = i * D + j;
                    double grad = err[i] * sd.x[j];
                    double pull = lam_ewc * omega[idx] * (W_star[idx] - W[idx]);
                    W[idx] += eta * (grad + pull);
                    // Consolidate when local error is small
                    if (std::abs(err[i]) < 0.20 && std::abs(sd.x[j]) > 0.05) {
                        omega[idx] = std::min(2.0, 0.995 * omega[idx] + 0.08 * sd.x[j] * sd.x[j]);
                        W_star[idx] = 0.98 * W_star[idx] + 0.02 * W[idx];
                    }
                }
            }
            step_eta_avg = eta;
        } else {
            // ENDOGENOUS_META_RULE or SHUFFLED_META_CTRL:
            // Strictly local DENDRITIC-COMPARTMENT gradient coherence per neuron i!
            // Sums g_ema[i,j]^2 and g_var[i,j] across neuron i's active dendritic inputs (100% local to neuron i!):
            //   - Random zero-mean noise storm (Era 2): g_ema_i cancels -> dendritic excess_snr -> 0 (NOISE IMMUNITY)!
            //   - Structured reversal (Era 3) or new subspace (Era 4): g_ema_i aligns coherently across all D_SUB
            //     dendrites -> sqrt(D_SUB) SNR boost -> omega_ij UNFREEZES and eta_i surges!
            double eta_acc = 0.0;
            int active_neurons = 0;
            double alpha_g = 0.10;
            double noise_floor = alpha_g / (2.0 - alpha_g);  // Exact analytical white-noise floor!

            for (int i = 0; i < D; ++i) {
                double ema_sq_sum = 0.0, var_sum = 0.0;
                int act_j = 0;
                for (int j = 0; j < D; ++j) {
                    if (std::abs(sd.x[j]) < 1e-9) continue;
                    int idx = i * D + j;
                    double grad = err[i] * sd.x[j];
                    g_ema[idx] = (1.0 - alpha_g) * g_ema[idx] + alpha_g * grad;
                    g_var[idx] = (1.0 - alpha_g) * g_var[idx] + alpha_g * grad * grad;
                    ema_sq_sum += g_ema[idx] * g_ema[idx];
                    var_sum += g_var[idx];
                    act_j++;
                }
                if (act_j == 0) continue;

                // Dendritic-compartment SNR of neuron i (exact white-noise floor subtracted!)
                double raw_snr = ema_sq_sum / (var_sum + 1e-8);
                double excess_snr = std::max(0.0, (raw_snr - 1.35 * noise_floor) / (1.0 - 1.35 * noise_floor));

                // Local endogenous learning rate & metaplastic unfreezing for neuron i:
                double local_eta = std::min(0.26, 0.002 + 2.8 * excess_snr);
                if (arm == SHUFFLED_META_CTRL && ext_eta_trace != nullptr) {
                    local_eta = (*ext_eta_trace)[t];
                }

                for (int j = 0; j < D; ++j) {
                    if (std::abs(sd.x[j]) < 1e-9) continue;
                    int idx = i * D + j;
                    double grad = err[i] * sd.x[j];
                    if (excess_snr > 0.06) {
                        omega[idx] *= 0.65;
                    } else if (std::abs(err[i]) < 0.22) {
                        omega[idx] = std::min(4.0, omega[idx] + 0.15 * sd.x[j] * sd.x[j]);
                        W_star[idx] = 0.95 * W_star[idx] + 0.05 * W[idx];
                    }
                    double eff_eta = local_eta / (1.0 + 1.2 * omega[idx]);
                    W[idx] += eff_eta * grad;
                }
                eta_acc += local_eta;
                active_neurons++;
            }
            step_eta_avg = (active_neurons > 0) ? (eta_acc / active_neurons) : 0.0;
            if (out_eta_trace) (*out_eta_trace)[t] = step_eta_avg;
        }

        eta_sum[sd.era] += step_eta_avg;
        eta_cnt[sd.era]++;

        if (t == T_ERA - 1) res.e1_acc = eval_cos(W, w.evalA_x, w.evalA_y1);
        if (t == 2 * T_ERA - 1) res.e2_noise_acc = eval_cos(W, w.evalA_x, w.evalA_y1);
        if (t == 3 * T_ERA - 1) res.e3_rev_acc = eval_cos(W, w.evalA_x, w.evalA_yrev);
        if (t == 4 * T_ERA - 1) {
            res.e4_newB_acc = eval_cos(W, w.evalB_x, w.evalB_y);
            res.e4_retA_acc = eval_cos(W, w.evalA_x, w.evalA_yrev);
        }
    }

    res.composite = (res.e1_acc + res.e2_noise_acc + res.e3_rev_acc + res.e4_newB_acc + res.e4_retA_acc) / 5.0;
    res.mean_eta_e1 = eta_sum[0] / std::max(1, eta_cnt[0]);
    res.mean_eta_e2 = eta_sum[1] / std::max(1, eta_cnt[1]);
    res.mean_eta_e3 = eta_sum[2] / std::max(1, eta_cnt[2]);
    res.mean_eta_e4 = eta_sum[3] / std::max(1, eta_cnt[3]);
    return res;
}

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 224601;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--roots") == 0 && i + 1 < argc) n_roots = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed-base") == 0 && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }

    std::vector<RootResult> res[N_ARMS];
    for (int a = 0; a < N_ARMS; ++a) res[a].resize(n_roots);

    for (int r = 0; r < n_roots; ++r) {
        World w = generate_world(seed_base + r);
        std::vector<double> meta_trace;
        res[ENDOGENOUS_META_RULE][r] = run_arm(w, ENDOGENOUS_META_RULE, seed_base + r, nullptr, &meta_trace);
        for (int a = 1; a < N_ARMS; ++a) {
            if (a == SHUFFLED_META_CTRL) {
                std::vector<double> shuf = meta_trace;
                std::mt19937_64 srng(seed_base + r + 99991);
                std::shuffle(shuf.begin(), shuf.end(), srng);
                res[a][r] = run_arm(w, a, seed_base + r, &shuf, nullptr);
            } else {
                res[a][r] = run_arm(w, a, seed_base + r, nullptr, nullptr);
            }
        }
    }

    auto mean_of = [&](int a, auto g) {
        double s = 0.0;
        for (int r = 0; r < n_roots; ++r) s += g(res[a][r]);
        return s / n_roots;
    };

    printf("\n=== SO-16 W2C ENDOGENOUS LOCAL RULE ADAPTATION (n=%d, seed_base=%llu) ===\n",
           n_roots, (unsigned long long)seed_base);
    printf("%-22s | E1_Stn | E2_Nse | E3_Rev | E4_NwB | E4_RtA |  COMP  | eta(E1/E2/E3/E4)\n", "Arm");
    printf("----------------------------------------------------------------------------------------------------\n");
    for (int a = 0; a < N_ARMS; ++a) {
        printf("%-22s | %6.4f | %6.4f | %6.4f | %6.4f | %6.4f | %6.4f | %.3f/%.3f/%.3f/%.3f\n",
               arm_name(a),
               mean_of(a, [](const RootResult& x) { return x.e1_acc; }),
               mean_of(a, [](const RootResult& x) { return x.e2_noise_acc; }),
               mean_of(a, [](const RootResult& x) { return x.e3_rev_acc; }),
               mean_of(a, [](const RootResult& x) { return x.e4_newB_acc; }),
               mean_of(a, [](const RootResult& x) { return x.e4_retA_acc; }),
               mean_of(a, [](const RootResult& x) { return x.composite; }),
               mean_of(a, [](const RootResult& x) { return x.mean_eta_e1; }),
               mean_of(a, [](const RootResult& x) { return x.mean_eta_e2; }),
               mean_of(a, [](const RootResult& x) { return x.mean_eta_e3; }),
               mean_of(a, [](const RootResult& x) { return x.mean_eta_e4; }));
    }

    double comp_meta = mean_of(ENDOGENOUS_META_RULE, [](const RootResult& x) { return x.composite; });
    double best_fixed = std::max({
        mean_of(FIXED_FAST_PLAST, [](const RootResult& x) { return x.composite; }),
        mean_of(FIXED_SLOW_PROTECTED, [](const RootResult& x) { return x.composite; }),
        mean_of(FIXED_HYBRID_TUNED, [](const RootResult& x) { return x.composite; }),
        mean_of(ONLINE_FISHER_EWC, [](const RootResult& x) { return x.composite; }),
    });
    double comp_shuf = mean_of(SHUFFLED_META_CTRL, [](const RootResult& x) { return x.composite; });
    bool h1 = (comp_meta - best_fixed >= 0.05 && comp_meta - comp_shuf >= 0.05);
    printf("\nH-W2C.1 (Endogenous local rule beats all fixed/EWC/shuffled baselines): %s (meta=%.4f vs best_fixed=%.4f, shuf=%.4f)\n",
           h1 ? "PASS" : "FAIL", comp_meta, best_fixed, comp_shuf);

    if (!json_path.empty()) {
        std::ofstream f(json_path);
        f << "{\n  \"suite\": \"SO16_W2C_ENDOGENOUS_LOCAL_RULE_ADAPTATION\",\n";
        f << "  \"roots\": " << n_roots << ",\n  \"seed_base\": " << seed_base << ",\n";
        f << "  \"hypotheses\": {\"H_W2C_1\": " << (h1 ? "true" : "false") << "},\n";
        f << "  \"arms\": {\n";
        for (int a = 0; a < N_ARMS; ++a) {
            f << "    \"" << arm_name(a) << "\": {\n";
            f << "      \"e1_acc\": " << mean_of(a, [](const RootResult& x) { return x.e1_acc; }) << ",\n";
            f << "      \"e2_noise_acc\": " << mean_of(a, [](const RootResult& x) { return x.e2_noise_acc; }) << ",\n";
            f << "      \"e3_rev_acc\": " << mean_of(a, [](const RootResult& x) { return x.e3_rev_acc; }) << ",\n";
            f << "      \"e4_newB_acc\": " << mean_of(a, [](const RootResult& x) { return x.e4_newB_acc; }) << ",\n";
            f << "      \"e4_retA_acc\": " << mean_of(a, [](const RootResult& x) { return x.e4_retA_acc; }) << ",\n";
            f << "      \"composite\": " << mean_of(a, [](const RootResult& x) { return x.composite; }) << ",\n";
            f << "      \"eta_eras\": ["
              << mean_of(a, [](const RootResult& x) { return x.mean_eta_e1; }) << ","
              << mean_of(a, [](const RootResult& x) { return x.mean_eta_e2; }) << ","
              << mean_of(a, [](const RootResult& x) { return x.mean_eta_e3; }) << ","
              << mean_of(a, [](const RootResult& x) { return x.mean_eta_e4; }) << "],\n";
            f << "      \"per_root\": [";
            for (int r = 0; r < n_roots; ++r) {
                const auto& rr = res[a][r];
                f << "{\"seed\":" << (seed_base + r)
                  << ",\"e1_acc\":" << rr.e1_acc
                  << ",\"e2_noise_acc\":" << rr.e2_noise_acc
                  << ",\"e3_rev_acc\":" << rr.e3_rev_acc
                  << ",\"e4_newB_acc\":" << rr.e4_newB_acc
                  << ",\"e4_retA_acc\":" << rr.e4_retA_acc
                  << ",\"composite\":" << rr.composite << "}";
                if (r + 1 < n_roots) f << ",";
            }
            f << "]\n    }" << (a + 1 < N_ARMS ? "," : "") << "\n";
        }
        f << "  }\n}\n";
    }
    return 0;
}
