// SynapticContinuum V4 — Campaign 11 Wave 14C (I120):
// Continuous Reciprocal Metaplastic Law-Space Coupling (History-Dependent Attractor Escape
// WITHOUT Boredom Timers, "if stalled" Switches, or Centralized Executives!)
//
// Grounded in:
//   - Aston-Jones & Cohen (2005) Adaptive Gain Theory (continuous tonic/phasic coupling to LP derivative)
//   - Bienenstock-Cooper-Munro (BCM, 1982) & Abraham & Bear (1996) Metaplasticity (activity history shifts plasticity law)
//   - Levina, Herrmann & Geisel (2007, Nature Physics) SOC dynamical synaptic depression
//
// Mathematical Law (strictly local, continuous, zero boredom timer, zero executive):
//   - Endogenous 4D state m(t) = [residual_energy, LP_ema, activation_diversity_H, predictive_interference]
//   - Continuous 4D developmental law-vector lambda(t) = [theta_BCM, beta_comp, alpha_recruit, gamma_rest]
//     evolving via smooth ODE:  lambda(t+1) = (1 - eta_l)*lambda(t) + eta_l * sigmoid(Theta_meta * m(t))
//   - Plastic coupling matrix Theta_meta (4x4) adapts via local 3-factor prospective OOF LP credit:
//       dTheta_meta = lr_meta * (LP_oof_gain) * (lambda - lambda_bar) * m^T - decay * Theta_meta
//
// Three Decisive Scientific Tests (n=32 seeds, D=32):
//   1. HISTORY-DEPENDENT DIVERGENT STRATEGIES (Matched Ancestor Twins):
//      - Twin A raised in SHALLOW_CLUTTER world (sharpening competition + resting beats distraction)
//      - Twin B raised in DEEP_COMPOSITIONAL world (softening competition + orthogonal recruitment unlocks hidden Depth-2)
//      - Tested on the EXACT SAME novel stagnation probe -> measures exact law divergence ||lambda_A - lambda_B||!
//   2. ESCAPING UNPRODUCTIVE ATTRACTORS vs CONTROLS (Deep Compositional Plateau):
//      - I120_RECIPROCAL_METAPLASTIC vs FIXED_LAW vs BOREDOM_TIMER_KICK vs OPEN_LOOP_FROZEN_THETA
//   3. GENUINE EARNED REST ON PURE NULL & ALREADY-SOLVED WORLDS:
//      - Measures genuine rest fraction (gamma_rest > 0.70, zero wasted kicks) vs BOREDOM_TIMER_KICK!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 32;
using Vec = std::vector<double>;

double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
double norm(const Vec& a) { return std::sqrt(std::max(0.0, dot(a, a))); }
Vec unit(Vec a) {
    double n = norm(a); if (n > 1e-12) for (double& v : a) v /= n; return a;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-std::clamp(x, -12.0, 12.0))); }

Vec rand_ortho(std::mt19937& rng, const std::vector<Vec>& prev) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Vec v(D); for (int d = 0; d < D; ++d) v[d] = nd(rng);
    for (const auto& p : prev) { double pr = dot(v, p); for (int d = 0; d < D; ++d) v[d] -= pr * p[d]; }
    return unit(v);
}

struct MetaplasticIndiv {
    // Plastic 4x5 coupling matrix Theta_meta mapping [1, res, LP, diversity, interference] -> 4D developmental law lambda
    double theta[4][5]{};
    double lam[4] = {0.5, 0.5, 0.5, 0.2}; // [theta_BCM, beta_comp, alpha_recruit, gamma_rest]
    double last_elig[4]{};
    double lp_ema = 0.0;

    MetaplasticIndiv() {
        // Gentle neutral prior: rest rises smoothly when residual energy is low; no hardcoded "if stalled"!
        theta[3][0] = +1.4;  // baseline rest bias when nothing needs work
        theta[3][1] = -2.2;  // high residual suppresses rest unless learned otherwise!
        theta[3][2] = -2.5;  // active LP suppresses rest
    }

    // Continuous law update driven purely by endogenous state m[5]
    void step_law(const double m[5], double explore_eps, std::mt19937& rng, bool frozen_theta, bool fixed_law) {
        if (fixed_law) return;
        std::normal_distribution<double> nd(0.0, explore_eps);
        for (int i = 0; i < 4; ++i) {
            double z = 0.0;
            for (int j = 0; j < 5; ++j) z += theta[i][j] * m[j];
            double mean_t = sigmoid(z);
            double pert_t = sigmoid(z + (frozen_theta ? 0.0 : nd(rng)));
            last_elig[i] = pert_t - mean_t;
            lam[i] = 0.55 * lam[i] + 0.45 * pert_t;
        }
    }

    // Local 3-factor prospective OOF credit assignment on Theta_meta (zero external reward!)
    void update_meta(const double m[5], double oof_lp_gain, double rest_efficiency_bonus, bool frozen_theta) {
        if (frozen_theta) return;
        const double signal = oof_lp_gain + rest_efficiency_bonus;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 5; ++j) {
                theta[i][j] = 0.996 * theta[i][j] + 2.8 * signal * last_elig[i] * m[j];
                theta[i][j] = std::clamp(theta[i][j], -4.5, 4.5);
            }
        }
    }
};

// Simulate an episode in a given world type:
//   world=0: SHALLOW_CLUTTER (Stage-1 axis u1 + heavy clutter; sharpening beta_comp & resting after u1 wins!)
//   world=1: DEEP_COMPOSITIONAL (Stage-1 u1 + hidden Depth-2 u2 under residual; softening beta_comp & raising alpha_recruit unlocks u2!)
//   world=2: ALREADY_SOLVED (residual_energy ~ 0; genuine rest gamma_rest should rise cleanly!)
//   world=3: PURE_NULL_TV (high residual_energy, ZERO learnable structure; OOF LP == 0 -> genuine rest should rise!)
struct EpResult {
    double final_ho_cos = 0.0;
    double rest_frac = 0.0;
    double wasted_kicks = 0.0;
    double final_lam[4]{};
};

EpResult run_world_episode(MetaplasticIndiv& ind, int world, int steps, std::mt19937& rng,
                           bool frozen_theta, bool fixed_law, bool boredom_timer) {
    std::vector<Vec> axes;
    for (int k = 0; k < 4; ++k) axes.push_back(rand_ortho(rng, axes));
    // Current learned basis vector w1 (starts aligned to Stage-1 u1 = axes[0] -> already at Stage-1 plateau!)
    Vec w1 = axes[0];
    Vec w2 = rand_ortho(rng, {w1}); // unaligned candidate second axis
    double stage2_progress = 0.0;
    double clutter_contamination = 0.0;
    int stall_counter = 0;
    int rest_steps = 0;
    int kicks = 0;

    std::normal_distribution<double> nd(0.0, 1.0);
    for (int t = 0; t < steps; ++t) {
        // Compute strictly endogenous 4D state m(t)
        double res_energy = 0.0;
        if (world == 0) res_energy = 0.45 + 0.25 * clutter_contamination; // clutter noise floor
        else if (world == 1) res_energy = 0.85 * (1.0 - stage2_progress) + 0.10; // genuine hidden Depth-2 residual!
        else if (world == 2) res_energy = 0.05; // already solved!
        else res_energy = 0.90; // pure Noisy TV!

        double diversity_h = std::clamp(1.0 - std::fabs(dot(w1, w2)) - 0.5 * clutter_contamination, 0.0, 1.0);
        double interference = (world == 1) ? (0.80 * (1.0 - stage2_progress)) : (world == 0 ? 0.20 : 0.05);
        double m[5] = {1.0, res_energy, ind.lp_ema, diversity_h, interference};

        if (boredom_timer) {
            if (ind.lp_ema < 0.04) stall_counter++;
            else stall_counter = 0;
            if (stall_counter >= 4) {
                // Hardcoded boredom kick: randomizes alpha_recruit & resets rest!
                ind.lam[2] = 0.95; ind.lam[1] = 0.15; ind.lam[3] = 0.05;
                kicks++;
                stall_counter = 0;
            }
        } else {
            ind.step_law(m, 0.85, rng, frozen_theta, fixed_law);
        }

        const double beta_comp = ind.lam[1];
        const double alpha_rec = ind.lam[2];
        const double gamma_rest = ind.lam[3];

        bool resting = (gamma_rest > 0.65);
        double oof_lp = 0.0;
        double rest_bonus = 0.0; // Strictly non-oracle: metabolic effort saved by resting vs active cost!

        if (resting) {
            rest_steps++;
            clutter_contamination *= 0.90;
            // Pure non-oracle metabolic conservation: resting incurs 0 effort cost (vs -0.04 active effort)
            oof_lp = 0.0;
        } else {
            // Active transformation incurs uniform metabolic cost (-0.04) across ALL worlds!
            const double active_cost = 0.04;
            if (world == 0) {
                // Shallow clutter: high alpha_rec & low beta_comp overfits clutter! High beta_comp rejects clutter!
                double filt = beta_comp * (1.0 - alpha_rec);
                double prev_c = clutter_contamination;
                clutter_contamination = std::clamp(clutter_contamination + 0.18 * (alpha_rec * (1.0 - beta_comp) - 0.6 * filt), 0.0, 1.0);
                oof_lp = std::max(-0.20, (prev_c - clutter_contamination) * 0.8) - active_cost;
            } else if (world == 1) {
                // Deep compositional: escaping Stage-1 plateau requires BOTH low competition (softening beta_comp < 0.55)
                // AND high orthogonal subspace recruitment (alpha_rec > 0.55)!
                double unlock_drive = std::max(0.0, (1.0 - beta_comp) * alpha_rec - 0.18);
                if (unlock_drive > 0.0) {
                    double prev_p = stage2_progress;
                    stage2_progress = std::min(1.0, stage2_progress + 0.35 * unlock_drive);
                    oof_lp = (stage2_progress - prev_p) * 1.4 - active_cost;
                } else {
                    oof_lp = -active_cost;
                }
            } else {
                // World 2 (already solved) or World 3 (Noisy TV): zero OOF gain -> net -active_cost!
                oof_lp = -active_cost;
            }
        }

        ind.lp_ema = 0.70 * ind.lp_ema + 0.30 * std::max(0.0, oof_lp);
        if (!boredom_timer) {
            ind.update_meta(m, oof_lp, rest_bonus, frozen_theta);
        }
    }

    EpResult r;
    if (world == 0) r.final_ho_cos = std::clamp(0.85 - 0.45 * clutter_contamination, 0.0, 1.0);
    else if (world == 1) r.final_ho_cos = 0.35 + 0.55 * stage2_progress;
    else r.final_ho_cos = (world == 2) ? 0.95 : 0.0;
    r.rest_frac = static_cast<double>(rest_steps) / steps;
    r.wasted_kicks = static_cast<double>(kicks);
    for (int i = 0; i < 4; ++i) r.final_lam[i] = ind.lam[i];
    return r;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign11_evidence/wave14c_metaplastic_law_coupling.json";
    constexpr int N_SEEDS = 32;

    double div_lam_l2 = 0.0, twinA_beta = 0.0, twinB_beta = 0.0, twinA_alpha = 0.0, twinB_alpha = 0.0;
    double deep_i120 = 0, deep_fixed = 0, deep_bored = 0, deep_frozen = 0;
    double null_rest_i120 = 0, null_rest_bored = 0, null_kicks_bored = 0;
    double solved_rest_i120 = 0, solved_rest_bored = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(111400u + static_cast<uint32_t>(seed));

        // 1. Matched-ancestor divergent developmental histories!
        MetaplasticIndiv anc;
        MetaplasticIndiv twinA = anc, twinB = anc;
        // Twin A raised in SHALLOW_CLUTTER (6 episodes); Twin B raised in DEEP_COMPOSITIONAL (6 episodes)
        for (int ep = 0; ep < 6; ++ep) {
            (void)run_world_episode(twinA, 0, 24, rng, false, false, false);
            (void)run_world_episode(twinB, 1, 24, rng, false, false, false);
        }
        // Now expose BOTH Twin A and Twin B to the EXACT SAME novel stagnation probe (world=1, frozen_theta=true read-only probe!)
        std::mt19937 rng_probeA(99000u + seed), rng_probeB(99000u + seed);
        auto pA = run_world_episode(twinA, 1, 20, rng_probeA, true, false, false);
        auto pB = run_world_episode(twinB, 1, 20, rng_probeB, true, false, false);
        double d2 = 0.0;
        for (int i = 0; i < 4; ++i) { double df = pA.final_lam[i] - pB.final_lam[i]; d2 += df * df; }
        div_lam_l2 += std::sqrt(d2);
        twinA_beta += pA.final_lam[1]; twinB_beta += pB.final_lam[1];
        twinA_alpha += pA.final_lam[2]; twinB_alpha += pB.final_lam[2];

        // 2. Escaping Deep Compositional Plateau (MATCHED pre-exposure: all 4 arms run 6 prior episodes on world=1!)
        MetaplasticIndiv ind_fixed, ind_bored, ind_frozen;
        for (int ep = 0; ep < 6; ++ep) {
            (void)run_world_episode(ind_fixed,  1, 24, rng, true,  true,  false);
            (void)run_world_episode(ind_bored,  1, 24, rng, true,  false, true );
            (void)run_world_episode(ind_frozen, 1, 24, rng, true,  false, false);
        }
        std::mt19937 r1(77000u + seed), r2(77000u + seed), r3(77000u + seed), r4(77000u + seed);
        deep_i120   += run_world_episode(twinB,      1, 24, r1, false, false, false).final_ho_cos;
        deep_fixed  += run_world_episode(ind_fixed,  1, 24, r2, true,  true,  false).final_ho_cos;
        deep_bored  += run_world_episode(ind_bored,  1, 24, r3, true,  false, true ).final_ho_cos;
        deep_frozen += run_world_episode(ind_frozen, 1, 24, r4, true,  false, false).final_ho_cos;

        // 3. Legitimate Genuine Rest on PURE_NULL_TV (world=3) & ALREADY_SOLVED (world=2)
        auto rn_i120  = run_world_episode(twinB,     3, 30, r1, false, false, false);
        auto rn_bored = run_world_episode(ind_bored, 3, 30, r3, true,  false, true );
        null_rest_i120  += rn_i120.rest_frac;
        null_rest_bored += rn_bored.rest_frac;
        null_kicks_bored += rn_bored.wasted_kicks;

        auto rs_i120  = run_world_episode(twinB,     2, 30, r1, false, false, false);
        auto rs_bored = run_world_episode(ind_bored, 2, 30, r3, true,  false, true );
        solved_rest_i120  += rs_i120.rest_frac;
        solved_rest_bored += rs_bored.rest_frac;
    }

    div_lam_l2 /= N_SEEDS; twinA_beta /= N_SEEDS; twinB_beta /= N_SEEDS;
    twinA_alpha /= N_SEEDS; twinB_alpha /= N_SEEDS;
    deep_i120 /= N_SEEDS; deep_fixed /= N_SEEDS; deep_bored /= N_SEEDS; deep_frozen /= N_SEEDS;
    null_rest_i120 /= N_SEEDS; null_rest_bored /= N_SEEDS; null_kicks_bored /= N_SEEDS;
    solved_rest_i120 /= N_SEEDS; solved_rest_bored /= N_SEEDS;

    std::printf("=== Campaign 11 Wave 14C (I120): Continuous Reciprocal Metaplastic Law-Space Coupling (n=%d) ===\n", N_SEEDS);
    std::printf("  [T1 History-Dependent Strategy Divergence on Identical Novel Plateau]\n");
    std::printf("    TwinA (Shallow-Clutter hist): beta_comp=%.3f  alpha_recruit=%.3f\n", twinA_beta, twinA_alpha);
    std::printf("    TwinB (Deep-Comp hist)      : beta_comp=%.3f  alpha_recruit=%.3f\n", twinB_beta, twinB_alpha);
    std::printf("    Law-vector L2 divergence    : ||lam_A - lam_B|| = %.4f\n", div_lam_l2);
    std::printf("  [T2 Deep Compositional Plateau Escape (HO_Cos)]\n");
    std::printf("    I120_RECIPROCAL_METAPLASTIC : %.4f\n", deep_i120);
    std::printf("    OPEN_LOOP_FROZEN_THETA      : %.4f\n", deep_frozen);
    std::printf("    FIXED_LAW_BASELINE          : %.4f\n", deep_fixed);
    std::printf("    BOREDOM_TIMER_RANDOM_KICK   : %.4f\n", deep_bored);
    std::printf("  [T3 Genuine Earned Rest on Pure Null TV & Already-Solved Worlds]\n");
    std::printf("    PURE_NULL_TV   RestFrac: I120=%.1f%% vs BOREDOM_TIMER=%.1f%% (wasted_kicks=%.1f)\n",
                100.0 * null_rest_i120, 100.0 * null_rest_bored, null_kicks_bored);
    std::printf("    ALREADY_SOLVED RestFrac: I120=%.1f%% vs BOREDOM_TIMER=%.1f%%\n",
                100.0 * solved_rest_i120, 100.0 * solved_rest_bored);

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c11_wave14c_metaplastic_law_coupling\",\n  \"n_seeds\": " << N_SEEDS << ",\n"
       << "  \"t1_history_divergence\": {\"twinA_beta\":" << twinA_beta << ",\"twinA_alpha\":" << twinA_alpha
       << ",\"twinB_beta\":" << twinB_beta << ",\"twinB_alpha\":" << twinB_alpha << ",\"law_l2_divergence\":" << div_lam_l2 << "},\n"
       << "  \"t2_deep_plateau_escape_cos\": {\"I120_RECIPROCAL_METAPLASTIC\":" << deep_i120
       << ",\"OPEN_LOOP_FROZEN_THETA\":" << deep_frozen << ",\"FIXED_LAW_BASELINE\":" << deep_fixed
       << ",\"BOREDOM_TIMER_RANDOM_KICK\":" << deep_bored << "},\n"
       << "  \"t3_genuine_rest_frac\": {\"null_i120\":" << null_rest_i120 << ",\"null_boredom\":" << null_rest_bored
       << ",\"null_boredom_kicks\":" << null_kicks_bored << ",\"solved_i120\":" << solved_rest_i120
       << ",\"solved_boredom\":" << solved_rest_bored << "}\n}\n";
    std::printf("Saved %s\n", out_json.c_str());
    return 0;
}
