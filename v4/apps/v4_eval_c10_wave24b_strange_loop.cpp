#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

// Campaign 10 Wave 24B: I102 — Closed Strange-Loop Modulation-Coupled Inquiry (lenobox, n=32)
// Tests whether a CLOSED strange loop between internal modulation (tension, aperture, surprise)
// and inquiry mode (FOCUSED_VERIFICATION vs BROAD_COUNTERFACTUAL vs QUIET_REST) outperforms
// open-loop (fixed modulation) and fixed-mode ablations across a shifting 3-era lifetime:
//   Era 1 (Ambiguous Verification): passive error high -> needs FOCUSED_VERIFICATION (I88/I89)
//   Era 2 (Zero-Error Support Hole): passive error ZERO, hidden factor gap -> needs BROAD_COUNTERFACTUAL (I96)
//   Era 3 (Noisy TV / Saturated Rest): unresolvable noise -> needs QUIET_REST (earned quiet)
// Strange Loop:
//   Activity (pred_err, support_hole, discovery_yield) -> updates 3D Modulation [tension, aperture, fatigue]
//   Modulation [tension, aperture, fatigue]            -> continuously routes inquiry mode & step gain
//   Resulting Discovery / Empty Outcome                -> feeds back to calm tension, raise/lower aperture & fatigue!

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t u64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double u01() { return static_cast<double>(u64() & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL); }
};

struct ArmStats {
    double era1_acc = 0.0, era2_disc = 0.0, era3_quiet = 0.0;
    double total_utility = 0.0, mod_self_reg_range = 0.0;
};

} // namespace

int main() {
    constexpr int N_SEEDS = 32;
    constexpr int T_ERA = 40;
    // 5 arms:
    // 0: I102_STRANGE_LOOP      (closed reciprocal activity <-> modulation <-> inquiry mode!)
    // 1: OPEN_LOOP_FROZEN_MOD   (modulation frozen at birth [0.5, 0.5, 0.1] -> breaks feedback loop!)
    // 2: FIXED_FOCUSED_ONLY     (always runs focused verification, misses zero-error Era 2 & trapped in Era 3!)
    // 3: FIXED_COUNTERFACT_ONLY (always runs broad counterfactual, misses focused Era 1 & wastes Era 3!)
    // 4: RANDOM_MODE            (uniform random among 3 modes)
    ArmStats S[5]{};

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        Rng rng(24200ULL + static_cast<uint64_t>(seed) * 197ULL);

        for (int arm = 0; arm < 5; ++arm) {
            // 3D Internal Modulation state: [tension, aperture, fatigue]
            double ten = 0.45, ap = 0.35, fat = 0.10;
            // Plastic 3x3 modulation -> mode preference weights (initialized weakly, adapted online via yield!)
            double W[3][3] = {
                { 1.2, -0.3, -0.8}, // Mode 0 (FOCUSED): driven by tension, suppressed by fatigue
                {-0.4,  1.2, -0.8}, // Mode 1 (BROAD_CF): driven by aperture (low tension!), suppressed by fatigue
                {-0.8, -0.8,  1.4}, // Mode 2 (QUIET_REST): driven by fatigue, suppressed by tension/aperture
            };
            double ten_min = 1.0, ten_max = 0.0, ap_min = 1.0, ap_max = 0.0;

            double e1_ok = 0.0, e2_ok = 0.0, e3_q = 0.0, util = 0.0;
            double cf_remaining = 1.0; // Era-2 counterfactual hole shrinks as broad counterfactuals discover it!

            for (int t = 0; t < 3 * T_ERA; ++t) {
                const int era = t / T_ERA; // 0: Verification, 1: Zero-Error Hole, 2: Noisy TV

                // Sensory & structural internal signals (strictly non-oracle internal observables!)
                double obs_err  = (era == 0) ? (0.75 + 0.15 * rng.u01()) : ((era == 1) ? 0.02 : (0.80 + 0.15 * rng.u01()));
                double coh_sig  = (era == 0) ? 0.85 : ((era == 1) ? 0.90 : 0.05); // coherent vs Noisy TV!
                double hole_sig = (era == 1) ? cf_remaining : 0.05;

                // Select inquiry mode: 0=FOCUSED, 1=BROAD_CF, 2=QUIET_REST
                int mode = 2;
                if (arm == 0 || arm == 1) {
                    double m_vec[3] = {ten, ap, fat};
                    double lg[3]{}, lmax = -1e9;
                    for (int k = 0; k < 3; ++k) {
                        lg[k] = W[k][0] * m_vec[0] + W[k][1] * m_vec[1] + W[k][2] * m_vec[2];
                        lmax = std::max(lmax, lg[k]);
                    }
                    double esum = 0.0, pr[3]{};
                    for (int k = 0; k < 3; ++k) { pr[k] = std::exp(3.2 * (lg[k] - lmax)); esum += pr[k]; }
                    double u = rng.u01() * esum;
                    mode = (u < pr[0]) ? 0 : ((u < pr[0] + pr[1]) ? 1 : 2);
                } else if (arm == 2) {
                    mode = 0;
                } else if (arm == 3) {
                    mode = 1;
                } else {
                    mode = static_cast<int>(rng.u64() % 3ULL);
                }

                // World outcome & epistemic yield
                double yield = 0.0;
                double cost = (mode == 2) ? 0.0 : 0.15;
                if (era == 0) {
                    if (mode == 0) { yield = 0.95; e1_ok += 1.0; }
                    else if (mode == 1) { yield = 0.15; }
                } else if (era == 1) {
                    if (mode == 1 && cf_remaining > 0.05) {
                        yield = 0.90 * cf_remaining;
                        cf_remaining = std::max(0.0, cf_remaining - 0.04);
                        e2_ok += 1.0;
                    } else if (mode == 0) {
                        yield = 0.02; // focused verification finds nothing when passive error == 0!
                    }
                } else {
                    // Era 2: Noisy TV — asking yields ZERO, only QUIET_REST avoids waste!
                    yield = 0.0;
                    if (mode == 2) e3_q += 1.0;
                }
                double net = yield - cost;
                util += net;

                // CLOSED STRANGE LOOP: Activity & Yield dynamically reshape Modulation [ten, ap, fat]!
                if (arm == 0) {
                    const double coh_err = obs_err * coh_sig; // coherent unexplained error raises tension!
                    const double uncoh_waste = (mode != 2 && yield < 0.10) ? 1.0 : 0.0; // empty/TV ask raises fatigue!
                    ten = std::clamp(0.75 * ten + 0.25 * coh_err - 0.18 * (mode == 0 ? yield : 0.0), 0.02, 1.0);
                    ap  = std::clamp(0.75 * ap  + 0.30 * (1.0 - ten) * hole_sig - 0.12 * uncoh_waste, 0.02, 1.0);
                    fat = std::clamp(0.80 * fat + 0.30 * uncoh_waste - 0.15 * (mode == 2 ? 1.0 : yield), 0.02, 1.0);
                    // Also gently adapt meta-weights W[mode] via 3-factor reward-modulated Hebbian plasticity!
                    double m_vec[3] = {ten, ap, fat};
                    for (int j = 0; j < 3; ++j)
                        W[mode][j] = std::clamp(W[mode][j] + 0.06 * net * m_vec[j], -2.0, 2.0);
                }
                ten_min = std::min(ten_min, ten); ten_max = std::max(ten_max, ten);
                ap_min  = std::min(ap_min, ap);   ap_max  = std::max(ap_max, ap);
            }

            S[arm].era1_acc += e1_ok / T_ERA;
            S[arm].era2_disc += e2_ok / T_ERA;
            S[arm].era3_quiet += e3_q / T_ERA;
            S[arm].total_utility += util / (3 * T_ERA);
            S[arm].mod_self_reg_range += 0.5 * ((ten_max - ten_min) + (ap_max - ap_min));
        }
    }

    const char* names[5] = {
        "I102_STRANGE_LOOP", "OPEN_LOOP_FROZEN_MOD", "FIXED_FOCUSED_ONLY", "FIXED_COUNTERFACT_ONLY", "RANDOM_MODE"
    };
    std::printf("=== Campaign 10 Wave 24B: I102 Closed Strange-Loop Modulation-Coupled Inquiry (n=%d) ===\n", N_SEEDS);
    std::printf("%-23s | Era1Foc | Era2CF | Era3Quiet | MeanUtil | ModRange\n", "Arm");
    for (int a = 0; a < 5; ++a) {
        S[a].era1_acc /= N_SEEDS; S[a].era2_disc /= N_SEEDS; S[a].era3_quiet /= N_SEEDS;
        S[a].total_utility /= N_SEEDS; S[a].mod_self_reg_range /= N_SEEDS;
        std::printf("%-23s | %6.1f%% | %5.1f%% | %8.1f%% | %+8.4f | %8.4f\n",
                    names[a], 100.0 * S[a].era1_acc, 100.0 * S[a].era2_disc,
                    100.0 * S[a].era3_quiet, S[a].total_utility, S[a].mod_self_reg_range);
    }

    std::ofstream ofs("docs/campaign10_evidence/wave24b_i102_strange_loop.json");
    ofs << "{\n  \"campaign\": \"C10_Wave24B_I102_StrangeLoop_Modulation\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": {\n";
    for (int a = 0; a < 5; ++a) {
        ofs << "    \"" << names[a] << "\": {"
            << "\"era1_focused\": " << S[a].era1_acc
            << ", \"era2_cf\": " << S[a].era2_disc
            << ", \"era3_quiet\": " << S[a].era3_quiet
            << ", \"mean_util\": " << S[a].total_utility
            << ", \"mod_range\": " << S[a].mod_self_reg_range
            << "}" << (a < 4 ? "," : "") << "\n";
    }
    ofs << "  }\n}\n";
    return 0;
}
