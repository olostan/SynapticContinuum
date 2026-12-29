// SynapticContinuum V4 — Campaign 12 Wave 2B (Tier 1 Track A, n=32 seeds):
// I123: Strange-Loop Level-Crossing & Progress-Sensitive Local Thermostat in Closed Endogenous Silence.
//
// Tests whether a finite medium operating on a FROZEN observed archive (ZERO new external observations
// during silence!) can escape periodic glider attractors and unlock genuine multi-stage latent structure
// (Stage 1 -> Stage 2 -> Stage 3) through level-crossing coordinate re-indexing Phi(x) + local
// progress-sensitive thermostat (run-and-tumble exploration aperture), while cleanly settling to
// earned quiet with 0% false positives on FLAT_NULL and NOISY_TV archives.
//
// Competing laws:
//   1. GLIDER_FIXED_LENS      : keeps sweeping with frozen Stage-1 lens (periodic glider, stalls at Stage 1)
//   2. RANDOM_PERTURB_NOISE   : injects random coordinate perturbations (jitter + false alarms on null)
//   3. BOREDOM_TIMER_RESET    : resets exploration on fixed timer (churns on solved/null)
//   4. STRANGE_LOOP_THERMOSTAT: level-crossing Phi-reindexing + local progress-sensitive thermostat (no timer!)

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

constexpr int D = 32;
constexpr int N_ARCH = 192; // Frozen observed archive during closed silence
constexpr int N_SEEDS = 32;
constexpr int T_SILENCE = 240;

enum class LoopArm {
    GLIDER_FIXED_LENS = 0,
    RANDOM_PERTURB_NOISE = 1,
    BOREDOM_TIMER_RESET = 2,
    STRANGE_LOOP_THERMOSTAT = 3
};

const char* arm_name(LoopArm a) {
    switch (a) {
        case LoopArm::GLIDER_FIXED_LENS: return "GLIDER_FIXED_LENS";
        case LoopArm::RANDOM_PERTURB_NOISE: return "RANDOM_PERTURB_NOISE";
        case LoopArm::BOREDOM_TIMER_RESET: return "BOREDOM_TIMER_RESET";
        case LoopArm::STRANGE_LOOP_THERMOSTAT: return "STRANGE_LOOP_THERMOSTAT";
    }
    return "UNKNOWN";
}

enum class WorldType {
    DEEP_3STAGE = 0, // Stage 1 linear, Stage 2 bilinear x0*x1, Stage 3 tertiary x0*x1*x2 (requires Phi^2 lens!)
    FLAT_1STAGE = 1, // Only Stage 1 linear; Stage 2 & 3 are pure noise (falsifier!)
    NOISY_TV    = 2  // Pure isotropic noise (0 stages; falsifier!)
};

struct Archive {
    std::vector<std::array<double, D>> X;
    std::vector<double> Y; // target scalar projection (representing delta projection)
};

Archive make_archive(WorldType wt, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    Archive a;
    a.X.resize(N_ARCH);
    a.Y.resize(N_ARCH);
    for (int i = 0; i < N_ARCH; ++i) {
        for (int d = 0; d < D; ++d) a.X[i][d] = nd(rng);
        double x0 = a.X[i][0];
        double x1 = a.X[i][1];
        double x2 = a.X[i][2];
        double y = 0.15 * nd(rng);
        if (wt == WorldType::DEEP_3STAGE) {
            // Stage 1: linear in x0; Stage 2: bilinear x0*x1; Stage 3: 3-way x0*x1*x2
            y += 1.0 * x0 + 0.95 * (x0 * x1) + 0.85 * (x0 * x1 * x2);
        } else if (wt == WorldType::FLAT_1STAGE) {
            y += 1.0 * x0;
        } else {
            y = 1.0 * nd(rng);
        }
        a.Y[i] = y;
    }
    return a;
}

// Strict contiguous temporal split-half OOF t-statistic for a candidate feature vector f[0..N_ARCH-1]
double oof_feature_tstat(const std::vector<double>& f, const std::vector<double>& r) {
    const int half = N_ARCH / 2;
    // Fit slope on [0..half)
    double mf = 0.0, mr = 0.0;
    for (int i = 0; i < half; ++i) { mf += f[i]; mr += r[i]; }
    mf /= half; mr /= half;
    double num = 0.0, den = 1e-9;
    for (int i = 0; i < half; ++i) { num += (f[i] - mf) * (r[i] - mr); den += (f[i] - mf) * (f[i] - mf); }
    const double beta = num / den;

    // Score strictly out-of-fold on [half..N_ARCH) via reduction in squared error
    std::vector<double> gains(N_ARCH - half);
    double mg = 0.0;
    for (int i = half; i < N_ARCH; ++i) {
        double pred = beta * (f[i] - mf);
        double e0 = r[i] * r[i];
        double e1 = (r[i] - pred) * (r[i] - pred);
        gains[i - half] = e0 - e1;
        mg += gains[i - half];
    }
    mg /= static_cast<double>(gains.size());
    double var = 0.0;
    for (double g : gains) var += (g - mg) * (g - mg);
    var /= std::max(1.0, static_cast<double>(gains.size() - 1));
    const double se = std::sqrt(var / static_cast<double>(gains.size()) + 1e-12);
    return mg / se;
}

// Subtract linear fit of f from residual r
void deflate_residual(const std::vector<double>& f, std::vector<double>& r) {
    double mf = 0.0, mr = 0.0;
    for (int i = 0; i < N_ARCH; ++i) { mf += f[i]; mr += r[i]; }
    mf /= N_ARCH; mr /= N_ARCH;
    double num = 0.0, den = 1e-9;
    for (int i = 0; i < N_ARCH; ++i) { num += (f[i] - mf) * (r[i] - mr); den += (f[i] - mf) * (f[i] - mf); }
    const double beta = num / den;
    for (int i = 0; i < N_ARCH; ++i) r[i] -= beta * (f[i] - mf);
}

double mse_vec(const std::vector<double>& r) {
    double s = 0.0;
    for (double v : r) s += v * v;
    return s / static_cast<double>(r.size());
}

struct RunResult {
    int stages_unlocked = 0;
    int false_unlocks = 0;
    double final_mse = 0.0;
    double init_mse = 0.0;
    double quiet_frac_last60 = 0.0;
    int wasted_sweeps_last60 = 0;
};

RunResult run_trial(LoopArm arm, WorldType wt, uint64_t seed) {
    Archive arch = make_archive(wt, seed);
    std::mt19937_64 rng(seed ^ 0x5A17C12BULL);
    std::vector<double> res = arch.Y;

    RunResult out{};
    out.init_mse = mse_vec(res);

    // Acquired functional coordinate basis Phi: starts with raw linear basis {x_0..x_{D-1}}
    // Level-crossing strange loop appends verified acquired operator outputs Phi_k(x) back into
    // the candidate coordinate pool so higher-order interactions Phi_k(x) * x_d become discoverable!
    std::vector<std::vector<double>> acquired_phi;
    std::vector<int> acquired_depth; // 1, 2, 3

    // Local multidimensional thermostat state (zero global sync, zero boredom timer)
    double explore_depth = 0.0;   // continuous exploratory aperture [0..1]
    double lp_ema = 0.5;          // local learning progress EMA
    double satiation = 0.0;       // builds when scans find nothing
    int no_prog_ticks = 0;
    int scan_cursor = 0;
    const double T_GATE = 3.2;    // Fixed substrate prospective OOF gate (non-plastic!)

    for (int t = 0; t < T_SILENCE; ++t) {
        const bool in_last60 = (t >= T_SILENCE - 60);

        // Rest check
        bool resting = false;
        if (arm == LoopArm::STRANGE_LOOP_THERMOSTAT) {
            if (satiation > 0.85 && lp_ema < 0.05) resting = true;
        } else if (arm == LoopArm::BOREDOM_TIMER_RESET) {
            if (no_prog_ticks > 25) {
                // Forced boredom kick: never rests cleanly!
                satiation = 0.0;
                no_prog_ticks = 0;
            }
        }
        if (resting) {
            if (in_last60) out.quiet_frac_last60 += 1.0 / 60.0;
            continue;
        }
        if (in_last60) out.wasted_sweeps_last60 += 1;

        // Propose one candidate feature based on arm's law
        std::vector<double> cand(N_ARCH, 0.0);
        int cand_depth = 1;

        if (arm == LoopArm::GLIDER_FIXED_LENS) {
            // Fixed Stage-1 linear lens cycling through d = 0..D-1 forever (classic glider!)
            int d = scan_cursor % D;
            scan_cursor++;
            for (int i = 0; i < N_ARCH; ++i) cand[i] = arch.X[i][d];
            cand_depth = 1;
        } else if (arm == LoopArm::RANDOM_PERTURB_NOISE) {
            // Random linear combination (jitter)
            std::normal_distribution<double> nd(0.0, 1.0);
            double w[D];
            for (int d = 0; d < D; ++d) w[d] = nd(rng);
            for (int i = 0; i < N_ARCH; ++i) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += w[d] * arch.X[i][d];
                cand[i] = s;
            }
            cand_depth = 1;
        } else {
            // BOREDOM_TIMER_RESET or STRANGE_LOOP_THERMOSTAT:
            // Level-crossing: if acquired_phi is non-empty AND local thermostat aperture shifted to
            // higher-order re-indexing (run-and-tumble when linear progress plateaus!), combine
            // the latest acquired Phi_k(x) with raw x_d -> unlocks Stage 2 (Phi1 * x_d) and Stage 3 (Phi2 * x_d)!
            bool do_level_cross = (!acquired_phi.empty()) &&
                (arm == LoopArm::BOREDOM_TIMER_RESET ? ((t % 2) == 1) : (explore_depth > 0.35));

            if (!do_level_cross) {
                int d = scan_cursor % D;
                scan_cursor++;
                for (int i = 0; i < N_ARCH; ++i) cand[i] = arch.X[i][d];
                cand_depth = 1;
            } else {
                // Re-index frozen archive through most recently acquired Phi coordinate!
                int phi_idx = static_cast<int>(acquired_phi.size()) - 1;
                int d = scan_cursor % D;
                scan_cursor++;
                for (int i = 0; i < N_ARCH; ++i) cand[i] = acquired_phi[phi_idx][i] * arch.X[i][d];
                cand_depth = acquired_depth[phi_idx] + 1;
            }
        }

        // Strict fixed substrate prospective OOF check
        const double tstat = oof_feature_tstat(cand, res);
        double gate = (arm == LoopArm::RANDOM_PERTURB_NOISE) ? 2.1 : T_GATE;
        if (tstat > gate && acquired_phi.size() < 6) {
            const double mse_before = mse_vec(res);
            deflate_residual(cand, res);
            const double mse_after = mse_vec(res);
            const double gain = std::max(0.0, mse_before - mse_after);

            // Check if this is a genuine stage unlock or a false positive
            int max_true_stage = (wt == WorldType::DEEP_3STAGE) ? 3 : ((wt == WorldType::FLAT_1STAGE) ? 1 : 0);
            if (cand_depth <= max_true_stage && gain > 0.15) {
                out.stages_unlocked = std::max(out.stages_unlocked, cand_depth);
            } else {
                out.false_unlocks += 1;
            }

            // Level-crossing writeback: new acquired transformation becomes a coordinate of Phi!
            acquired_phi.push_back(cand);
            acquired_depth.push_back(cand_depth);
            lp_ema = 0.5 * lp_ema + 0.5 * std::min(1.0, gain);
            satiation = std::max(0.0, satiation - 0.6);
            no_prog_ticks = 0;
            // After a Stage-k breakthrough, reset scan cursor so the new Phi lens scans cleanly from 0
            scan_cursor = 0;
            // Progress-sensitive thermostat: stay in current mode briefly, then tumble to next level once saturated
            explore_depth = (cand_depth >= 1) ? 0.55 : 0.15;
        } else {
            lp_ema *= 0.94;
            no_prog_ticks += 1;
            // Run-and-tumble local thermostat: when Stage-1 linear scan completes a pass with no progress
            // and we have an acquired Phi, raise explore_depth; once higher-order pass also exhausts -> satiate to earned quiet!
            if (arm == LoopArm::STRANGE_LOOP_THERMOSTAT) {
                if (no_prog_ticks >= D && !acquired_phi.empty() && explore_depth < 0.5) {
                    explore_depth = 0.70;
                    no_prog_ticks = 0;
                    scan_cursor = 0;
                } else if (no_prog_ticks >= D + 8) {
                    satiation = std::min(1.0, satiation + 0.12);
                }
            }
        }
    }

    out.final_mse = mse_vec(res);
    return out;
}

} // namespace

int main() {
    const LoopArm arms[] = {
        LoopArm::GLIDER_FIXED_LENS,
        LoopArm::RANDOM_PERTURB_NOISE,
        LoopArm::BOREDOM_TIMER_RESET,
        LoopArm::STRANGE_LOOP_THERMOSTAT,
    };
    const WorldType worlds[] = {WorldType::DEEP_3STAGE, WorldType::FLAT_1STAGE, WorldType::NOISY_TV};
    const char* wnames[] = {"DEEP_3STAGE", "FLAT_1STAGE", "NOISY_TV"};

    std::cout << "=== Campaign 12 Wave 2B: I123 Strange-Loop Level-Crossing & Thermostat (n=32 seeds) ===\n";
    std::ostringstream js;
    js << "{\n  \"wave\": \"2B\",\n  \"experiment\": \"i123_strange_loop_level_crossing_and_thermostat\",\n"
       << "  \"n_seeds\": " << N_SEEDS << ",\n  \"worlds\": {\n";

    for (int wi = 0; wi < 3; ++wi) {
        std::cout << "  --- World: " << wnames[wi] << " ---\n";
        js << "    \"" << wnames[wi] << "\": {\n";
        for (int ai = 0; ai < 4; ++ai) {
            double stg = 0, fp = 0, mse_f = 0, mse_i = 0, qf = 0, ws = 0;
            int hit3 = 0;
            for (int s = 0; s < N_SEEDS; ++s) {
                auto r = run_trial(arms[ai], worlds[wi], 122500ULL + wi * 10000ULL + s * 31ULL);
                stg += r.stages_unlocked;
                if (r.stages_unlocked >= 3) ++hit3;
                fp += r.false_unlocks;
                mse_f += r.final_mse;
                mse_i += r.init_mse;
                qf += r.quiet_frac_last60;
                ws += r.wasted_sweeps_last60;
            }
            stg /= N_SEEDS; fp /= N_SEEDS; mse_f /= N_SEEDS; mse_i /= N_SEEDS; qf /= N_SEEDS; ws /= N_SEEDS;
            std::printf("    %-24s | maxStage=%.2f (3stg=%2d/32) | FP=%.2f | MSE %.3f->%.3f | quiet60=%.1f%% wasted=%.1f\n",
                        arm_name(arms[ai]), stg, hit3, fp, mse_i, mse_f, 100.0 * qf, ws);
            js << "      \"" << arm_name(arms[ai]) << "\": {"
               << "\"mean_max_stage\": " << std::fixed << std::setprecision(4) << stg << ", "
               << "\"stage3_hits\": " << hit3 << ", "
               << "\"mean_false_unlocks\": " << fp << ", "
               << "\"init_mse\": " << mse_i << ", "
               << "\"final_mse\": " << mse_f << ", "
               << "\"quiet_frac_last60\": " << qf << ", "
               << "\"wasted_sweeps_last60\": " << ws << "}"
               << (ai + 1 < 4 ? ",\n" : "\n");
        }
        js << "    }" << (wi + 1 < 3 ? ",\n" : "\n");
    }
    js << "  }\n}\n";

    std::ofstream ofs("docs/campaign12_evidence/wave2b_i123_strange_loop_thermostat.json");
    ofs << js.str();
    std::cout << "Saved docs/campaign12_evidence/wave2b_i123_strange_loop_thermostat.json\n";
    return 0;
}
