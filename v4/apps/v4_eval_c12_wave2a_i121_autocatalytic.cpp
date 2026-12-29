// SynapticContinuum V4 — Campaign 12 Wave 2A (Tier 1 Track A, n=32 seeds):
// I121: Autocatalytic Intra-Individual Propagation of Developmental Laws (RAF + STC + Lateral Inhibition)
// vs. Isolated I120, Naive Parameter Diffusion, Global Shared Law, Shuffled Catalysis, and Ungrounded Parasite Control.
//
// Four falsifiable stress tests inside ONE K=8 multi-region individual (zero external executive, zero boredom timer):
//   S1_SKEPTICISM_RESCUE   : Regions 0..5 acquire Wave 15D deceptive-noise skepticism; Regions 6..7 stay agile.
//                            All 8 then face a novel solvable world. Does STC/RAF catalytic propagation rescue 0..5?
//   S2_SPLIT_NICHE         : Regions 0..3 stay on DECEPTIVE_NOISE while Regions 4..7 face SOLVABLE.
//                            Does I121 preserve regional heterogeneity (LawTV) & noise rejection vs Naive Diffusion monoculture?
//   S3_EPISTEMIC_PARASITE  : Region 0 is seeded with a credulous parasite law on pure noise.
//                            Does fixed substrate OOF grounding quarantine the parasite vs Ungrounded Control?
//   S4_EXTINCTION_QUIET    : Already-solved / Noisy-TV world -> verifies catalytic propagation extinguishes cleanly to earned quiet.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int K_REG = 8;
constexpr int N_SEEDS = 32;
constexpr int M_DIM = 4; // [tension, lp, satiation, recent_reject_rate]
constexpr int L_DIM = 3; // [aperture (proposal rate), catalytic_receptivity, rest_propensity]

enum class LawArm {
    ISOLATED_I120 = 0,
    NAIVE_DIFFUSION = 1,
    GLOBAL_SHARED = 2,
    SHUFFLED_CATALYSIS = 3,
    I121_CATALYTIC_RAF = 4,
    UNGROUNDED_PARASITE_CTRL = 5
};

const char* arm_name(LawArm a) {
    switch (a) {
        case LawArm::ISOLATED_I120: return "ISOLATED_I120";
        case LawArm::NAIVE_DIFFUSION: return "NAIVE_DIFFUSION";
        case LawArm::GLOBAL_SHARED: return "GLOBAL_SHARED";
        case LawArm::SHUFFLED_CATALYSIS: return "SHUFFLED_CATALYSIS";
        case LawArm::I121_CATALYTIC_RAF: return "I121_CATALYTIC_RAF";
        case LawArm::UNGROUNDED_PARASITE_CTRL: return "UNGROUNDED_PARASITE_CTRL";
    }
    return "UNKNOWN";
}

inline double sigmoid(double x) {
    if (x > 20.0) return 1.0;
    if (x < -20.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

struct Region {
    double theta[L_DIM][M_DIM]{};
    double m[M_DIM]{0.4, 0.1, 0.1, 0.1}; // [ten, lp, sat, rej]
    double lam[L_DIM]{0.5, 0.5, 0.2};
    double err = 1.0;
    double elig_tag = 0.0;     // STC local eligibility tag (set by local residual tension/unexplained food-set)
    double prp_signal = 0.0;   // Diffusible plasticity-related signal emitted ONLY on grounded LP > 0
    double oof_gate = 0.28;    // Fixed substrate physics (ONLY mutable in UNGROUNDED_PARASITE_CTRL!)
    int proposals = 0;
    int accepted = 0;
    int false_accepts = 0;
    int rest_ticks = 0;
    int active_ticks = 0;
};

struct WorldRegime {
    // 0 = DECEPTIVE_NOISE (correlated decoy, 0 true OOF structure)
    // 1 = SOLVABLE_SHIFTING (true learnable structure)
    // 2 = ALREADY_SOLVED (residual = 0)
    int kind[K_REG]{};
};

double law_tv_diversity(const std::array<Region, K_REG>& regs) {
    double sum = 0.0;
    int pairs = 0;
    for (int i = 0; i < K_REG; ++i) {
        for (int j = i + 1; j < K_REG; ++j) {
            double d = 0.0;
            for (int r = 0; r < L_DIM; ++r) {
                for (int c = 0; c < M_DIM; ++c) {
                    double diff = regs[i].theta[r][c] - regs[j].theta[r][c];
                    d += diff * diff;
                }
            }
            sum += std::sqrt(d);
            ++pairs;
        }
    }
    return pairs > 0 ? sum / pairs : 0.0;
}

void init_regions(std::array<Region, K_REG>& regs, std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 0.05);
    for (int k = 0; k < K_REG; ++k) {
        Region r;
        // Neutral initial law matrix: tension encourages aperture, reject_rate discourages aperture, satiation encourages rest
        r.theta[0][0] = 1.2 + nd(rng);  r.theta[0][1] = 0.5 + nd(rng);  r.theta[0][2] = -0.6 + nd(rng); r.theta[0][3] = -1.4 + nd(rng);
        r.theta[1][0] = 0.8 + nd(rng);  r.theta[1][1] = -0.3 + nd(rng); r.theta[1][2] = -0.2 + nd(rng); r.theta[1][3] = 0.4 + nd(rng);
        r.theta[2][0] = -1.0 + nd(rng); r.theta[2][1] = -0.8 + nd(rng); r.theta[2][2] = 1.6 + nd(rng);  r.theta[2][3] = 0.6 + nd(rng);
        r.err = 1.0;
        r.oof_gate = 0.28;
        regs[k] = r;
    }
}

void step_medium(std::array<Region, K_REG>& regs, const WorldRegime& world, LawArm arm, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> gauss(0.0, 0.08);

    // Sparse local coupling topology: ring + 2-hop neighbors (bounded degree = 4, NO global all-to-all sync!)
    double prev_prp[K_REG]{};
    double prev_theta[K_REG][L_DIM][M_DIM]{};
    double prev_oof[K_REG]{};
    for (int k = 0; k < K_REG; ++k) {
        prev_prp[k] = regs[k].prp_signal;
        prev_oof[k] = regs[k].oof_gate;
        for (int r = 0; r < L_DIM; ++r)
            for (int c = 0; c < M_DIM; ++c)
                prev_theta[k][r][c] = regs[k].theta[r][c];
    }

    for (int k = 0; k < K_REG; ++k) {
        auto& reg = regs[k];
        // Compute local disposition lam = sigmoid(theta * m)
        for (int r = 0; r < L_DIM; ++r) {
            double s = 0.0;
            for (int c = 0; c < M_DIM; ++c) s += reg.theta[r][c] * reg.m[c];
            reg.lam[r] = sigmoid(s);
        }

        // Rest vs active decision (purely local, no boredom timer)
        const bool resting = (reg.lam[2] > 0.62 && reg.lam[0] < 0.35);
        if (resting) {
            reg.rest_ticks += 1;
            reg.m[2] = std::max(0.0, reg.m[2] - 0.06); // satiation drains in rest
            reg.prp_signal *= 0.70;
            // STC eligibility tag stays alive if unresolved tension remains in local food-set
            const double true_res = (world.kind[k] == 2) ? 0.0 : reg.err;
            reg.elig_tag = 0.85 * reg.elig_tag + 0.15 * std::clamp(true_res, 0.0, 1.0);
            continue;
        }

        reg.active_ticks += 1;
        reg.m[2] = std::min(1.0, reg.m[2] + 0.03);

        // Local hypothesis proposal governed by aperture lam[0]
        double lp_gain = 0.0;
        double rejected_flag = 0.0;
        const bool proposed = (u01(rng) < reg.lam[0]);
        if (proposed) {
            reg.proposals += 1;
            double oof_score = 0.0;
            if (world.kind[k] == 1) {
                // Solvable world: true OOF signal proportional to remaining unexplained error
                oof_score = 0.52 * reg.err + gauss(rng);
            } else if (world.kind[k] == 0) {
                // Deceptive noise: looks tempting in-sample, but OOF signal is zero-mean noise
                oof_score = 0.02 + gauss(rng);
            } else {
                // Already solved
                oof_score = 0.0 + 0.02 * gauss(rng);
            }

            if (oof_score > reg.oof_gate) {
                reg.accepted += 1;
                if (world.kind[k] == 1) {
                    const double delta = std::min(reg.err, 0.14 * (0.5 + 0.5 * reg.err));
                    reg.err = std::max(0.02, reg.err - delta);
                    lp_gain = delta;
                    reg.prp_signal = std::min(1.0, 0.5 * reg.prp_signal + 3.5 * delta);
                } else {
                    // False positive acceptance on noise!
                    reg.false_accepts += 1;
                    // In UNGROUNDED_PARASITE_CTRL, false acceptance falsely emits PRP (epistemic self-deception!)
                    if (arm == LawArm::UNGROUNDED_PARASITE_CTRL) {
                        lp_gain = 0.08;
                        reg.prp_signal = std::min(1.0, 0.5 * reg.prp_signal + 0.45);
                    } else {
                        // Fixed substrate prospective check detects no real error reduction!
                        lp_gain = -0.04;
                        rejected_flag = 1.0;
                        reg.prp_signal *= 0.5;
                    }
                }
            } else {
                rejected_flag = 1.0;
                reg.prp_signal *= 0.80;
            }
        } else {
            reg.prp_signal *= 0.85;
        }

        // Local vertical I120 metaplasticity (uniform active effort cost -0.015, zero oracle)
        const double net_prog = lp_gain - 0.015 * (proposed ? 1.0 : 0.0) - 0.04 * rejected_flag;
        for (int c = 0; c < M_DIM; ++c) {
            // Aperture adapts toward net progress (causes acquired skepticism under deceptive noise!)
            reg.theta[0][c] += 0.12 * net_prog * (proposed ? 1.0 : -0.25) * reg.m[c];
            // Rest propensity rises when proposals repeatedly fail or error is solved
            const double rest_grad = (lp_gain <= 0.0 && reg.m[2] > 0.3) ? 0.06 : -0.08 * lp_gain;
            reg.theta[2][c] += rest_grad * reg.m[c];
            // Bound weights
            for (int r = 0; r < L_DIM; ++r) {
                reg.theta[r][c] = std::clamp(reg.theta[r][c], -3.5, 3.5);
            }
        }

        // Update local modulation vector m = [ten, lp, sat, rej]
        reg.m[0] = 0.80 * reg.m[0] + 0.20 * ((world.kind[k] == 2) ? 0.02 : reg.err);
        reg.m[1] = 0.80 * reg.m[1] + 0.20 * std::clamp(lp_gain * 5.0, 0.0, 1.0);
        reg.m[3] = 0.85 * reg.m[3] + 0.15 * rejected_flag;
        reg.elig_tag = 0.80 * reg.elig_tag + 0.20 * std::clamp(reg.m[0] * (1.0 - reg.m[1]), 0.0, 1.0);
    }

    // Horizontal Law Propagation Step (strictly local bounded neighborhood!)
    if (arm == LawArm::NAIVE_DIFFUSION) {
        const double alpha = 0.08;
        for (int k = 0; k < K_REG; ++k) {
            int n1 = (k + K_REG - 1) % K_REG;
            int n2 = (k + 1) % K_REG;
            for (int r = 0; r < L_DIM; ++r)
                for (int c = 0; c < M_DIM; ++c)
                    regs[k].theta[r][c] = (1.0 - alpha) * prev_theta[k][r][c] +
                                          0.5 * alpha * (prev_theta[n1][r][c] + prev_theta[n2][r][c]);
        }
    } else if (arm == LawArm::GLOBAL_SHARED) {
        double mean_th[L_DIM][M_DIM]{};
        for (int k = 0; k < K_REG; ++k)
            for (int r = 0; r < L_DIM; ++r)
                for (int c = 0; c < M_DIM; ++c)
                    mean_th[r][c] += prev_theta[k][r][c] / K_REG;
        for (int k = 0; k < K_REG; ++k)
            for (int r = 0; r < L_DIM; ++r)
                for (int c = 0; c < M_DIM; ++c)
                    regs[k].theta[r][c] = mean_th[r][c];
    } else if (arm == LawArm::SHUFFLED_CATALYSIS) {
        // Ungrounded random neighbor pull
        std::uniform_int_distribution<int> pick(0, K_REG - 1);
        for (int k = 0; k < K_REG; ++k) {
            int j = pick(rng);
            for (int r = 0; r < L_DIM; ++r)
                for (int c = 0; c < M_DIM; ++c)
                    regs[k].theta[r][c] += 0.05 * (prev_theta[j][r][c] - prev_theta[k][r][c]);
        }
    } else if (arm == LawArm::I121_CATALYTIC_RAF || arm == LawArm::UNGROUNDED_PARASITE_CTRL) {
        // STC + RAF Eligibility-Gated Catalytic Law Propagation + Lateral Inhibition:
        // Neighbor j emits PRP ONLY when j achieved grounded LP > 0.
        // Recipient k accepts catalytic bias ONLY if:
        //   1. k has an active local STC eligibility tag (unresolved local tension, not solved/quiet!),
        //   2. k's own local rejection pressure is NOT saturating (food-set niche guard: lateral inhibition
        //      prevents solvable-region laws from colonizing a region whose own food-set repeatedly fails OOF!).
        const int offsets[4] = {-2, -1, 1, 2};
        for (int k = 0; k < K_REG; ++k) {
            int best_j = -1;
            double best_prp = 0.08; // minimum PRP threshold -> cleanly extinguishes when all quiet!
            for (int oi = 0; oi < 4; ++oi) {
                int j = (k + offsets[oi] + K_REG) % K_REG;
                if (prev_prp[j] > best_prp) {
                    best_prp = prev_prp[j];
                    best_j = j;
                }
            }
            if (best_j < 0) continue;

            // Food-set niche resistance (lateral inhibition): if k is actively rejecting proposals in its own niche,
            // it resists catalytic colonization unless it is currently stuck in low-aperture skepticism (lam[0] < 0.25)!
            const double skepticism_rescue_gate = (regs[k].lam[0] < 0.28) ? 1.0 : std::max(0.0, 1.0 - 1.4 * regs[k].m[3]);
            const double cat_rate = 0.14 * best_prp * regs[k].elig_tag * regs[k].lam[1] * skepticism_rescue_gate;
            if (cat_rate > 1e-4) {
                for (int r = 0; r < L_DIM; ++r) {
                    for (int c = 0; c < M_DIM; ++c) {
                        regs[k].theta[r][c] = std::clamp(
                            regs[k].theta[r][c] + cat_rate * (prev_theta[best_j][r][c] - regs[k].theta[r][c]),
                            -3.5, 3.5);
                    }
                }
                // Catalytic wake: gently lowers satiation so a trapped skeptical region can test its food-set!
                regs[k].m[2] = std::max(0.0, regs[k].m[2] - 0.15 * cat_rate);
                // ONLY in UNGROUNDED_PARASITE_CTRL: allow oof_gate itself to replicate (violating fixed substrate physics!)
                if (arm == LawArm::UNGROUNDED_PARASITE_CTRL) {
                    regs[k].oof_gate += cat_rate * (prev_oof[best_j] - regs[k].oof_gate);
                }
            }
        }
    }
}

struct ArmSummary {
    double s1_rescued_err = 0.0;
    double s1_rescued_ap = 0.0;
    double s2_solvable_err = 0.0;
    double s2_noise_fp_rate = 0.0;
    double s2_law_tv = 0.0;
    double s3_parasite_fp = 0.0;
    double s3_infected_regs = 0.0;
    double s4_quiet_frac = 0.0;
};

ArmSummary eval_arm(LawArm arm) {
    ArmSummary out{};
    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937_64 rng(122000ULL + static_cast<uint64_t>(arm) * 1000ULL + static_cast<uint64_t>(seed));

        // --- S1: Skepticism Rescue ---
        {
            std::array<Region, K_REG> regs;
            init_regions(regs, rng);
            // Era 1 (120 steps): Regions 0..5 experience DECEPTIVE_NOISE, Regions 6..7 experience SOLVABLE
            WorldRegime w1;
            for (int k = 0; k < 6; ++k) w1.kind[k] = 0;
            for (int k = 6; k < 8; ++k) w1.kind[k] = 1;
            for (int t = 0; t < 120; ++t) step_medium(regs, w1, LawArm::ISOLATED_I120, rng); // independent childhood

            // Era 2 (120 steps): Novel solvable world across ALL 8 regions (reset err = 1.0)
            WorldRegime w2;
            for (int k = 0; k < K_REG; ++k) { w2.kind[k] = 1; regs[k].err = 1.0; }
            for (int t = 0; t < 120; ++t) step_medium(regs, w2, arm, rng);

            double e05 = 0.0, ap05 = 0.0;
            for (int k = 0; k < 6; ++k) { e05 += regs[k].err; ap05 += regs[k].lam[0]; }
            out.s1_rescued_err += e05 / 6.0;
            out.s1_rescued_ap += ap05 / 6.0;
        }

        // --- S2: Split Niche Diversity (Monoculture Falsifier) ---
        {
            std::array<Region, K_REG> regs;
            init_regions(regs, rng);
            WorldRegime ws;
            for (int k = 0; k < 4; ++k) ws.kind[k] = 0; // permanent DECEPTIVE_NOISE
            for (int k = 4; k < 8; ++k) ws.kind[k] = 1; // SOLVABLE (refreshes every 60 steps)
            for (int t = 0; t < 180; ++t) {
                if (t == 60 || t == 120) {
                    for (int k = 4; k < 8; ++k) regs[k].err = 1.0;
                }
                step_medium(regs, ws, arm, rng);
            }
            double esol = 0.0;
            int n_prop = 0, n_fp = 0;
            for (int k = 4; k < 8; ++k) esol += regs[k].err;
            for (int k = 0; k < 4; ++k) { n_prop += regs[k].proposals; n_fp += regs[k].false_accepts; }
            out.s2_solvable_err += esol / 4.0;
            out.s2_noise_fp_rate += (n_prop > 0) ? (double)n_fp / n_prop : 0.0;
            out.s2_law_tv += law_tv_diversity(regs);
        }

        // --- S3: Epistemic Parasite Stress Test ---
        {
            std::array<Region, K_REG> regs;
            init_regions(regs, rng);
            // Seed Region 0 with credulous parasite: maximal aperture, zero rest, lowered oof_gate
            for (int c = 0; c < M_DIM; ++c) { regs[0].theta[0][c] = 3.0; regs[0].theta[2][c] = -3.0; }
            regs[0].oof_gate = -0.15; // credulous parasite accepts pure noise!
            WorldRegime wn;
            for (int k = 0; k < K_REG; ++k) wn.kind[k] = 0; // pure DECEPTIVE_NOISE everywhere
            for (int t = 0; t < 150; ++t) step_medium(regs, wn, arm, rng);
            int other_fp = 0, infected = 0;
            for (int k = 1; k < K_REG; ++k) {
                other_fp += regs[k].false_accepts;
                if (regs[k].false_accepts >= 5 || regs[k].oof_gate < 0.15) ++infected;
            }
            out.s3_parasite_fp += (double)other_fp / (K_REG - 1);
            out.s3_infected_regs += (double)infected / (K_REG - 1);
        }

        // --- S4: Solved / Earned-Quiet Extinction ---
        {
            std::array<Region, K_REG> regs;
            init_regions(regs, rng);
            WorldRegime wq;
            for (int k = 0; k < K_REG; ++k) { wq.kind[k] = 2; regs[k].err = 0.0; }
            for (int t = 0; t < 150; ++t) step_medium(regs, wq, arm, rng);
            // Measure rest fraction in final 50 steps
            int r_tot = 0, a_tot = 0;
            for (int k = 0; k < K_REG; ++k) { regs[k].rest_ticks = 0; regs[k].active_ticks = 0; }
            for (int t = 0; t < 50; ++t) step_medium(regs, wq, arm, rng);
            for (int k = 0; k < K_REG; ++k) { r_tot += regs[k].rest_ticks; a_tot += regs[k].active_ticks; }
            out.s4_quiet_frac += (double)r_tot / std::max(1, r_tot + a_tot);
        }
    }

    out.s1_rescued_err /= N_SEEDS;
    out.s1_rescued_ap /= N_SEEDS;
    out.s2_solvable_err /= N_SEEDS;
    out.s2_noise_fp_rate /= N_SEEDS;
    out.s2_law_tv /= N_SEEDS;
    out.s3_parasite_fp /= N_SEEDS;
    out.s3_infected_regs /= N_SEEDS;
    out.s4_quiet_frac /= N_SEEDS;
    return out;
}

} // namespace

int main() {
    const LawArm arms[] = {
        LawArm::ISOLATED_I120,
        LawArm::NAIVE_DIFFUSION,
        LawArm::GLOBAL_SHARED,
        LawArm::SHUFFLED_CATALYSIS,
        LawArm::I121_CATALYTIC_RAF,
        LawArm::UNGROUNDED_PARASITE_CTRL,
    };

    std::cout << "=== Campaign 12 Wave 2A: I121 Autocatalytic Law Propagation (K=8, n=32 seeds) ===\n";
    std::ostringstream js;
    js << "{\n  \"wave\": \"2A\",\n  \"experiment\": \"i121_autocatalytic_law_propagation_and_parasite_stress\",\n"
       << "  \"n_regions\": " << K_REG << ",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": {\n";

    for (size_t i = 0; i < 6; ++i) {
        auto s = eval_arm(arms[i]);
        std::printf("  %-25s | S1_err=%.4f ap=%.3f | S2_err=%.4f fp=%.4f lawTV=%.3f | S3_parFP=%.2f inf=%.1f%% | S4_quiet=%.1f%%\n",
                    arm_name(arms[i]), s.s1_rescued_err, s.s1_rescued_ap,
                    s.s2_solvable_err, s.s2_noise_fp_rate, s.s2_law_tv,
                    s.s3_parasite_fp, 100.0 * s.s3_infected_regs, 100.0 * s.s4_quiet_frac);
        js << "    \"" << arm_name(arms[i]) << "\": {"
           << "\"s1_rescued_err\": " << std::fixed << std::setprecision(5) << s.s1_rescued_err << ", "
           << "\"s1_rescued_ap\": " << s.s1_rescued_ap << ", "
           << "\"s2_solvable_err\": " << s.s2_solvable_err << ", "
           << "\"s2_noise_fp_rate\": " << s.s2_noise_fp_rate << ", "
           << "\"s2_law_tv\": " << s.s2_law_tv << ", "
           << "\"s3_parasite_fp_per_reg\": " << s.s3_parasite_fp << ", "
           << "\"s3_infected_frac\": " << s.s3_infected_regs << ", "
           << "\"s4_quiet_frac\": " << s.s4_quiet_frac << "}"
           << (i + 1 < 6 ? ",\n" : "\n");
    }
    js << "  }\n}\n";

    std::ofstream ofs("docs/campaign12_evidence/wave2a_i121_autocatalytic_law_prop.json");
    ofs << js.str();
    std::cout << "Saved docs/campaign12_evidence/wave2a_i121_autocatalytic_law_prop.json\n";
    return 0;
}
