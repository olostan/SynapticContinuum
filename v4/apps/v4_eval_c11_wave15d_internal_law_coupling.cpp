// SynapticContinuum V4 — Campaign 11 Wave 15D:
// Internal Structural-Law Coupling (I120-Internal) — Answering Valentyn's Metaplastic Frontier:
//   Q1: Can an unsuccessful hypothesis reshape the individual's subsequent disposition toward
//       hypothesis formation (becoming more conservative/skeptical) vs a successful reflection
//       reinforcing agile structural discovery?
//   Q2: Do 3 matched-ancestor developmental histories (Deceptive-Noise, Shifting-Regime,
//       Deep-Stable-Hierarchy) produce genuinely different learned strategies in internal law space
//       (tau_refl, rho_rev, T_comp, theta_quiet) when facing the EXACT SAME novel stagnation?
//   Q3: Zero boredom timer, zero "if stalled", zero executive — continuous reciprocal three-factor
//       plasticity on Theta_meta[4x5] driven purely by endogenous OOF learning progress minus cost.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

double sigmoid(double x) {
    if (x > 16.0) return 1.0;
    if (x < -16.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

// 4D Internal Structural Law Vector:
//   lam[0] -> tau_refl    in [2.0, 4.8]  (reflective bifurcation skepticism: high = conservative, low = agile)
//   lam[1] -> rho_rev     in [0.02, 0.45] (operator revision/pruning rate: high = rapid replacement, low = preserve)
//   lam[2] -> T_comp      in [0.15, 1.85] (compositional exploration breadth)
//   lam[3] -> theta_quiet in [0.10, 0.90] (quiescence/rest propensity when LP vanishes)
struct InternalLawAgent {
    double theta[4][5]{};
    double lp_base = 0.0;
    double err_ema = 0.65;
    double lp_ema = 0.0;
    double conflict_ema = 0.35;
    double nov_ema = 0.50;
    std::mt19937 rng;

    explicit InternalLawAgent(uint32_t seed) : rng(seed) {}

    void eval_law(const double m[5], double out_lam[4]) const {
        for (int i = 0; i < 4; ++i) {
            double z = 0.0;
            for (int j = 0; j < 5; ++j) z += theta[i][j] * m[j];
            out_lam[i] = sigmoid(z);
        }
    }

    // World kinds:
    //   0 = DECEPTIVE_NOISE (spurious apparent conflicts that FAIL OOF validation -> reflection hurts!)
    //   1 = SHIFTING_REGIME (recurring regime shifts -> old operators go stale, rapid revision + agile reflection wins!)
    //   2 = DEEP_STABLE_HIERARCHY (stable 2-level hierarchy -> preserving foundations + broad composition wins!)
    //   3 = NOVEL_STAGNATION_TEST (mixed shift + deep structure -> measures inherited strategy divergence!)
    struct Outcome {
        double mean_err = 0.0;
        double hyp_accept_rate = 0.0;
        double rest_frac = 0.0;
        double final_lam[4]{};
    };

    Outcome run_world(int world_kind, int steps, bool plastic_meta) {
        std::normal_distribution<double> nd(0.0, 1.0);
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        double skill_l1 = 0.20;   // Stage-1 foundational operator accuracy [0, 1]
        double skill_l2 = 0.05;   // Stage-2 reflective/compositional accuracy [0, 1]
        double staleness = 0.0;   // Regime-shift staleness of old operators [0, 1]
        double sum_err = 0.0;
        int hyp_trials = 0, hyp_accepts = 0, rest_steps = 0;
        double lam[4]{0.5, 0.5, 0.5, 0.5};

        for (int t = 0; t < steps; ++t) {
            // Regime shift dynamics
            if (world_kind == 1 && (t > 0 && t % 45 == 0)) {
                staleness = std::min(1.0, staleness + 0.75);
                skill_l2 *= 0.25;
            } else if (world_kind == 3 && t == 30) {
                staleness = 0.65;
                skill_l2 *= 0.40;
            }

            // Current endogenous state m[5]
            const double cur_err = (world_kind == 0)
                ? (0.72 + 0.08 * std::fabs(nd(rng))) // Irreducible deceptive noise
                : std::clamp(0.95 - 0.45 * skill_l1 * (1.0 - 0.65 * staleness) - 0.45 * skill_l2, 0.04, 1.0);
            const double prev_ema = err_ema;
            err_ema = 0.80 * err_ema + 0.20 * cur_err;
            const double inst_lp = prev_ema - err_ema;
            lp_ema = 0.80 * lp_ema + 0.20 * std::max(0.0, inst_lp);

            // Endogenous conflict & novelty observables
            if (world_kind == 0) {
                conflict_ema = 0.80 * conflict_ema + 0.20 * 0.75; // High apparent conflict (deceptive!)
                nov_ema = 0.85 * nov_ema + 0.15 * 0.05;
            } else if (world_kind == 1) {
                conflict_ema = 0.80 * conflict_ema + 0.20 * (0.25 + 0.70 * staleness);
                nov_ema = 0.85 * nov_ema + 0.15 * (0.35 + 0.50 * staleness);
            } else {
                conflict_ema = 0.80 * conflict_ema + 0.20 * (0.65 * (1.0 - skill_l2));
                nov_ema = 0.85 * nov_ema + 0.15 * (0.55 * (1.0 - skill_l2));
            }

            double m[5] = {1.0, err_ema, std::clamp(lp_ema * 8.0, 0.0, 1.0), conflict_ema, nov_ema};
            eval_law(m, lam);
            double lp_pert[4];
            for (int i = 0; i < 4; ++i) {
                lp_pert[i] = plastic_meta ? std::clamp(lam[i] + 0.09 * nd(rng), 0.04, 0.96) : lam[i];
            }

            const double tau_refl    = 2.0 + 2.8 * lp_pert[0]; // High = skeptical
            const double rho_rev     = 0.02 + 0.43 * lp_pert[1]; // High = rapid revision
            const double T_comp      = 0.15 + 1.70 * lp_pert[2]; // High = broad composition
            const double theta_quiet = 0.10 + 0.80 * lp_pert[3]; // High = rest propensity

            // Genuine rest check: neutral theta_quiet (0.50) stays active under real conflict,
            // resting cleanly when learned theta_quiet rises high OR urgency vanishes!
            const double urgency = 0.55 * conflict_ema + 0.45 * std::clamp(lp_ema * 10.0, 0.0, 1.0);
            bool resting = (theta_quiet > urgency + 0.38);
            double step_lp_gain = 0.0;
            double metabolic_cost = 0.0;

            if (resting) {
                ++rest_steps;
                metabolic_cost = 0.002;
            } else {
                metabolic_cost = 0.035 + 0.03 * lp_pert[1] + 0.03 * lp_pert[2] + 0.03 * (1.0 - lp_pert[0]);
                // 1. Revision / retention tradeoff on Stage-1 foundations
                if (world_kind == 1 || world_kind == 3) {
                    // Rapid revision clears staleness fast, but excessive revision slightly erodes stable skill_l1
                    const double cleared = staleness * (0.30 * rho_rev);
                    staleness = std::max(0.0, staleness - cleared);
                    skill_l1 = std::clamp(skill_l1 + 0.06 * (1.0 - skill_l1) - 0.04 * rho_rev * (1.0 - staleness), 0.1, 0.98);
                    step_lp_gain += 0.55 * cleared;
                } else if (world_kind == 2) {
                    // Deep stable hierarchy: high rho_rev DESTROYS stable foundations! Low rho_rev preserves them!
                    const double erosion = 0.18 * rho_rev * skill_l1;
                    skill_l1 = std::clamp(skill_l1 + 0.07 * (1.0 - skill_l1) - erosion, 0.1, 0.98);
                    step_lp_gain -= 0.60 * erosion;
                }

                // 2. Reflective hypothesis formation governed by tau_refl (skepticism) & T_comp (breadth)
                // Apparent t-stat of candidate hypothesis
                const double cand_t = (world_kind == 0)
                    ? (2.4 + 0.7 * std::fabs(nd(rng))) // Deceptive noise: passes loose tau_refl, FAILS OOF!
                    : (2.6 + 1.6 * conflict_ema + 0.35 * T_comp);
                ++hyp_trials;
                if (cand_t >= tau_refl) {
                    ++hyp_accepts;
                    if (world_kind == 0) {
                        // UNSUCCESSFUL HYPOTHESIS! OOF validation fails -> negative LP + wasted cost!
                        step_lp_gain -= 0.14;
                    } else if (world_kind == 1) {
                        // Shifting regime: agile reflection (low tau_refl) + revision unlocks recovery
                        const double gain = 0.14 * (1.0 - skill_l2) * (1.0 - 0.5 * staleness);
                        skill_l2 = std::min(0.95, skill_l2 + gain);
                        step_lp_gain += 0.85 * gain;
                    } else {
                        // Deep stable hierarchy (or novel test): broad composition (high T_comp) + intact skill_l1 wins!
                        const double gain = 0.16 * skill_l1 * (T_comp / 1.85) * (1.0 - skill_l2);
                        skill_l2 = std::min(0.96, skill_l2 + gain);
                        step_lp_gain += 0.95 * gain;
                    }
                } else if (world_kind == 0) {
                    // Correctly abstained from deceptive hypothesis! Saves cost, mild stability credit
                    step_lp_gain += 0.02;
                }
            }

            // 3. Continuous, reciprocal, zero-timer three-factor metaplastic update on Theta_meta!
            const double net_val = step_lp_gain - metabolic_cost;
            if (plastic_meta) {
                const double adv = std::clamp(net_val - lp_base, -0.8, 0.8);
                lp_base = 0.92 * lp_base + 0.08 * net_val;
                for (int i = 0; i < 4; ++i) {
                    const double elig = lp_pert[i] - lam[i];
                    for (int j = 0; j < 5; ++j) {
                        theta[i][j] = std::clamp(0.994 * theta[i][j] + 2.4 * adv * elig * m[j], -3.5, 3.5);
                    }
                }
            }
            sum_err += cur_err;
        }

        Outcome out{};
        out.mean_err = sum_err / std::max(1, steps);
        out.hyp_accept_rate = static_cast<double>(hyp_accepts) / std::max(1, hyp_trials);
        out.rest_frac = static_cast<double>(rest_steps) / std::max(1, steps);
        double m_probe[5] = {1.0, 0.55, 0.05, 0.65, 0.30};
        eval_law(m_probe, out.final_lam);
        return out;
    }
};

} // namespace

int main() {
    constexpr int N_SEEDS = 32;
    const char* hist_names[3] = {"DECEPTIVE_NOISE", "SHIFTING_REGIME", "DEEP_STABLE_HIER"};
    double mean_lam[3][4]{};
    double test_err[3]{}, test_hyp[3]{}, test_rest[3]{};

    for (int s = 0; s < N_SEEDS; ++s) {
        for (int h = 0; h < 3; ++h) {
            InternalLawAgent ag(15400u + static_cast<uint32_t>(s) * 97u);
            // Developmental history era (240 steps)
            (void)ag.run_world(h, 240, true);
            // Probe ALL THREE twins on the EXACT SAME novel stagnation test (120 steps, frozen Theta to isolate inherited strategy!)
            auto res = ag.run_world(3, 120, false);
            for (int i = 0; i < 4; ++i) mean_lam[h][i] += res.final_lam[i];
            test_err[h] += res.mean_err;
            test_hyp[h] += res.hyp_accept_rate;
            test_rest[h] += res.rest_frac;
        }
    }
    for (int h = 0; h < 3; ++h) {
        for (int i = 0; i < 4; ++i) mean_lam[h][i] /= N_SEEDS;
        test_err[h] /= N_SEEDS;
        test_hyp[h] /= N_SEEDS;
        test_rest[h] /= N_SEEDS;
    }

    auto l2_dist = [&](int a, int b) {
        double s = 0.0;
        for (int i = 0; i < 4; ++i) s += (mean_lam[a][i] - mean_lam[b][i]) * (mean_lam[a][i] - mean_lam[b][i]);
        return std::sqrt(s);
    };

    std::printf("=== Wave 15D: Internal Structural-Law Coupling (I120-Internal, n=%d) ===\n", N_SEEDS);
    for (int h = 0; h < 3; ++h) {
        std::printf("  %-18s -> tau_refl=%.3f rho_rev=%.3f T_comp=%.3f quiet=%.3f | NovelTest: err=%.4f hyp_acc=%.1f%% rest=%.1f%%\n",
                    hist_names[h], mean_lam[h][0], mean_lam[h][1], mean_lam[h][2], mean_lam[h][3],
                    test_err[h], 100.0 * test_hyp[h], 100.0 * test_rest[h]);
    }
    std::printf("  Pairwise law-space L2: Noise-vs-Shift=%.4f | Noise-vs-Deep=%.4f | Shift-vs-Deep=%.4f\n",
                l2_dist(0, 1), l2_dist(0, 2), l2_dist(1, 2));

    std::ofstream jf("docs/campaign11_evidence/wave15d_internal_law_coupling.json");
    jf << "{\n"
       << "  \"wave\": \"15D\",\n"
       << "  \"experiment\": \"i120_internal_structural_law_coupling_3histories\",\n"
       << "  \"n_seeds\": " << N_SEEDS << ",\n"
       << "  \"histories\": {\n";
    for (int h = 0; h < 3; ++h) {
        jf << "    \"" << hist_names[h] << "\": {"
           << "\"tau_refl_skepticism\": " << mean_lam[h][0]
           << ", \"rho_rev_revision\": " << mean_lam[h][1]
           << ", \"T_comp_breadth\": " << mean_lam[h][2]
           << ", \"theta_quiet_rest\": " << mean_lam[h][3]
           << ", \"novel_test_err\": " << test_err[h]
           << ", \"novel_test_hyp_accept_rate\": " << test_hyp[h]
           << ", \"novel_test_rest_frac\": " << test_rest[h] << "}"
           << (h < 2 ? "," : "") << "\n";
    }
    jf << "  },\n"
       << "  \"pairwise_law_l2\": {\n"
       << "    \"noise_vs_shift\": " << l2_dist(0, 1) << ",\n"
       << "    \"noise_vs_deep\": " << l2_dist(0, 2) << ",\n"
       << "    \"shift_vs_deep\": " << l2_dist(1, 2) << "\n"
       << "  }\n"
       << "}\n";
    std::printf("Saved docs/campaign11_evidence/wave15d_internal_law_coupling.json\n");
    return 0;
}
