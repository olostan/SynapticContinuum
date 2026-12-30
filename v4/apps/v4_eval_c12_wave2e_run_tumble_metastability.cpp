// SynapticContinuum V4 — Campaign 12 Wave 2E (Tier 1 Track A, n=32 seeds):
// I125: Progress-Sensitive Local Run-and-Tumble Thermostat + Coupled Catalytic Metastability
// vs. Fixed Low-Temp (Glider Trap), Fixed High-Noise (Chaos), and Boredom Timer (Destructive Reset).
//
// Tests Issue #128's core dynamical question:
//   "Is it possible to get local convergence while global development remains viable because
//    coupled local dynamics themselves evolve? Can useful, aperiodic, metastable episodes
//    flourish without requiring globally imposed chaos, arbitrary noise, or boredom timers?"
//
// Landscape (K=12 coupled regions, bounded degree d=4, zero global sync):
//   - Each region navigates a continuous 4D functional state x_k on a multi-basin landscape with:
//       * Shallow glider traps (periodic rotation around a false local minimum with 0 real error drop),
//       * Depth-1, Depth-2, and Depth-3 genuine compositional basins (deeper = lower true error),
//       * Plus a pure-solved / zero-opportunity control world (verifying earned quiet & 0 wasted churn).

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

constexpr int K_REG = 12;
constexpr int N_SEEDS = 32;
constexpr int T_STEPS = 400;

enum class DynArm {
    FIXED_LOW_TEMP = 0,
    FIXED_HIGH_NOISE = 1,
    BOREDOM_TIMER_KICK = 2,
    RUN_TUMBLE_LOCAL = 3,
    COUPLED_RUN_TUMBLE_I121 = 4
};

const char* arm_name(DynArm a) {
    switch (a) {
        case DynArm::FIXED_LOW_TEMP: return "FIXED_LOW_TEMP";
        case DynArm::FIXED_HIGH_NOISE: return "FIXED_HIGH_NOISE";
        case DynArm::BOREDOM_TIMER_KICK: return "BOREDOM_TIMER_KICK";
        case DynArm::RUN_TUMBLE_LOCAL: return "RUN_TUMBLE_LOCAL";
        case DynArm::COUPLED_RUN_TUMBLE_I121: return "COUPLED_RUN_TUMBLE_I121";
    }
    return "UNKNOWN";
}

// Multi-basin potential U(x) in 2D with:
//   - Glider trap at (-1.5, 0) with depth -0.25 (plus rotational curl force -> periodic limit cycle!)
//   - Depth-1 basin at (+0.8, +0.8) with depth -0.60
//   - Depth-2 basin at (+2.4, -0.9) with depth -0.95
//   - Depth-3 global basin at (+3.8, +1.2) with depth -1.35 (residual error ~ 0.05)
struct Basin { double cx, cy, depth, inv_w2; };
constexpr Basin kBasins[4] = {
    {-1.5,  0.0, 0.25, 0.9}, // Shallow glider trap
    { 0.8,  0.8, 0.60, 0.8}, // Depth-1
    { 2.4, -0.9, 0.95, 0.7}, // Depth-2
    { 3.8,  1.2, 1.35, 0.7}, // Depth-3 (deepest)
};

double eval_err(double x, double y, bool solved_world) {
    if (solved_world) return 0.04;
    double u = 1.40;
    for (int b = 0; b < 4; ++b) {
        double dx = x - kBasins[b].cx;
        double dy = y - kBasins[b].cy;
        u -= kBasins[b].depth * std::exp(-kBasins[b].inv_w2 * (dx * dx + dy * dy));
    }
    return std::clamp(u, 0.04, 1.50);
}

void eval_grad_and_curl(double x, double y, double& gx, double& gy, bool solved_world) {
    gx = 0.0; gy = 0.0;
    if (solved_world) return;
    for (int b = 0; b < 4; ++b) {
        double dx = x - kBasins[b].cx;
        double dy = y - kBasins[b].cy;
        double e = kBasins[b].depth * std::exp(-kBasins[b].inv_w2 * (dx * dx + dy * dy));
        gx += 2.0 * kBasins[b].inv_w2 * dx * e;
        gy += 2.0 * kBasins[b].inv_w2 * dy * e;
    }
    // Gentle bounding bowl so states stay finite
    gx += 0.025 * x;
    gy += 0.025 * y;
    // Glider rotational curl near (-1.5, 0): makes state keep moving periodically without reducing error!
    double dgx = x - kBasins[0].cx, dgy = y - kBasins[0].cy;
    double cg = std::exp(-1.2 * (dgx * dgx + dgy * dgy));
    gx += -0.45 * dgy * cg;
    gy += +0.45 * dgx * cg;
}

int nearest_basin(double x, double y) {
    int best = 0;
    double bd = 1e9;
    for (int b = 0; b < 4; ++b) {
        double d2 = (x - kBasins[b].cx) * (x - kBasins[b].cx) + (y - kBasins[b].cy) * (y - kBasins[b].cy);
        if (d2 < bd) { bd = d2; best = b; }
    }
    return best;
}

struct RegState {
    double x = -1.3, y = 0.1;
    double err = 1.2;
    double lp_ema = 0.0;
    double tumble_ap = 0.05; // local exploratory aperture
    double prp = 0.0;        // grounded catalytic signal
    int no_prog = 0;
    bool quiet = false;
};

struct ArmRes {
    double final_mean_err = 0.0;
    double depth3_frac = 0.0;
    double glider_trapped_frac = 0.0;
    double local_retention = 0.0;     // fraction of regions that stayed converged once reaching Depth-3
    double solved_quiet_frac = 0.0;   // earned quiet on solved_world control
    double late_energy_cost = 0.0;    // wasted movement in final 80 steps on solved_world
};

ArmRes run_arm(DynArm arm) {
    ArmRes out{};
    for (int seed = 0; seed < N_SEEDS; ++seed) {
        // --- Part A: Rugged Multi-Basin + Glider Trap World ---
        {
            std::mt19937_64 rng(122900ULL + static_cast<uint64_t>(arm) * 1000ULL + static_cast<uint64_t>(seed));
            std::normal_distribution<double> nd(0.0, 1.0);
            std::array<RegState, K_REG> regs;
            for (int k = 0; k < K_REG; ++k) {
                // Start 75% of regions near the glider trap, 25% near Depth-1
                if (k < 9) {
                    regs[k].x = -1.4 + 0.3 * nd(rng);
                    regs[k].y =  0.0 + 0.3 * nd(rng);
                } else {
                    regs[k].x =  0.6 + 0.4 * nd(rng);
                    regs[k].y =  0.6 + 0.4 * nd(rng);
                }
                regs[k].err = eval_err(regs[k].x, regs[k].y, false);
            }

            std::array<bool, K_REG> ever_d3{};
            std::array<double, K_REG> px{}, py{}, pprp{};
            for (int t = 0; t < T_STEPS; ++t) {
                for (int k = 0; k < K_REG; ++k) { px[k] = regs[k].x; py[k] = regs[k].y; pprp[k] = regs[k].prp; }
                for (int k = 0; k < K_REG; ++k) {
                    auto& r = regs[k];
                    double gx, gy;
                    eval_grad_and_curl(r.x, r.y, gx, gy, false);

                    double noise_sd = 0.03;
                    if (arm == DynArm::FIXED_LOW_TEMP) {
                        noise_sd = 0.03;
                    } else if (arm == DynArm::FIXED_HIGH_NOISE) {
                        noise_sd = 0.45;
                    } else if (arm == DynArm::BOREDOM_TIMER_KICK) {
                        noise_sd = 0.03;
                        if (r.no_prog >= 25) {
                            r.x += 1.4 * nd(rng);
                            r.y += 1.4 * nd(rng);
                            r.no_prog = 0;
                        }
                    } else {
                        // RUN_TUMBLE_LOCAL or COUPLED_RUN_TUMBLE_I121:
                        // Local chemotaxis-inspired progress-sensitive persistence:
                        //   - If err is genuinely solved (< 0.12) & no further LP -> earned quiet!
                        //   - If lp_ema > 0.008 -> RUN (low noise, consolidate!)
                        //   - If lp_ema <= 0.008 AND err > 0.20 (unresolved tension!) -> TUMBLE (broaden local aperture!)
                        if (r.err < 0.12 && r.lp_ema < 0.004) {
                            r.quiet = true;
                            noise_sd = 0.0;
                            r.prp *= 0.85;
                            continue;
                        }
                        r.quiet = false;
                        if (r.lp_ema > 0.008) {
                            r.tumble_ap = std::max(0.03, r.tumble_ap * 0.82); // RUN!
                        } else if (r.err > 0.20) {
                            r.tumble_ap = std::min(0.65, r.tumble_ap + 0.035); // TUMBLE!
                        }
                        noise_sd = r.tumble_ap;
                    }

                    // Coupled I121 catalytic guidance from bounded neighbors (d=4, zero global sync!)
                    double cat_dx = 0.0, cat_dy = 0.0;
                    if (arm == DynArm::COUPLED_RUN_TUMBLE_I121 && r.err > 0.18) {
                        const int offs[4] = {-2, -1, 1, 2};
                        int best_j = -1;
                        double best_p = 0.06;
                        for (int oi = 0; oi < 4; ++oi) {
                            int j = (k + offs[oi] + K_REG) % K_REG;
                            if (pprp[j] > best_p) { best_p = pprp[j]; best_j = j; }
                        }
                        if (best_j >= 0) {
                            // Local catalytic pull toward neighbor's productive coordinate region
                            double pull = 0.12 * best_p;
                            cat_dx = pull * (px[best_j] - r.x);
                            cat_dy = pull * (py[best_j] - r.y);
                        }
                    }

                    r.x = std::clamp(r.x - 0.18 * gx + cat_dx + noise_sd * nd(rng), -3.5, 5.5);
                    r.y = std::clamp(r.y - 0.18 * gy + cat_dy + noise_sd * nd(rng), -3.5, 3.5);
                    double new_err = eval_err(r.x, r.y, false);
                    double d_lp = std::max(0.0, r.err - new_err);
                    r.err = new_err;
                    r.lp_ema = 0.82 * r.lp_ema + 0.18 * d_lp;
                    if (d_lp > 0.01) {
                        r.no_prog = 0;
                        r.prp = std::min(1.0, 0.65 * r.prp + 4.5 * d_lp);
                    } else {
                        r.no_prog += 1;
                        r.prp *= 0.88;
                    }
                    if (nearest_basin(r.x, r.y) == 3 && r.err < 0.25) ever_d3[k] = true;
                }
            }

            double me = 0.0;
            int d3_end = 0, gl_end = 0, ever_cnt = 0, ret_cnt = 0;
            for (int k = 0; k < K_REG; ++k) {
                me += regs[k].err;
                int nb = nearest_basin(regs[k].x, regs[k].y);
                if (nb == 3 && regs[k].err < 0.25) ++d3_end;
                if (nb == 0) ++gl_end;
                if (ever_d3[k]) {
                    ++ever_cnt;
                    if (nb == 3 && regs[k].err < 0.25) ++ret_cnt;
                }
            }
            out.final_mean_err += me / K_REG;
            out.depth3_frac += static_cast<double>(d3_end) / K_REG;
            out.glider_trapped_frac += static_cast<double>(gl_end) / K_REG;
            out.local_retention += (ever_cnt > 0) ? (static_cast<double>(ret_cnt) / ever_cnt) : 0.0;
        }

        // --- Part B: Solved World Earned-Quiet Control ---
        {
            std::mt19937_64 rng(122950ULL + static_cast<uint64_t>(arm) * 1000ULL + static_cast<uint64_t>(seed));
            std::normal_distribution<double> nd(0.0, 1.0);
            std::array<RegState, K_REG> regs;
            for (int k = 0; k < K_REG; ++k) { regs[k].err = 0.04; regs[k].lp_ema = 0.0; }
            int q_ticks = 0, tot_ticks = 0;
            double move_cost = 0.0;
            for (int t = 0; t < 200; ++t) {
                bool last80 = (t >= 120);
                for (int k = 0; k < K_REG; ++k) {
                    auto& r = regs[k];
                    double ox = r.x, oy = r.y;
                    if (arm == DynArm::RUN_TUMBLE_LOCAL || arm == DynArm::COUPLED_RUN_TUMBLE_I121) {
                        if (r.err < 0.12 && r.lp_ema < 0.004) {
                            if (last80) { ++q_ticks; ++tot_ticks; }
                            continue;
                        }
                    }
                    double nsd = (arm == DynArm::FIXED_HIGH_NOISE) ? 0.45 : 0.03;
                    if (arm == DynArm::BOREDOM_TIMER_KICK && r.no_prog >= 25) {
                        r.x += 1.4 * nd(rng); r.y += 1.4 * nd(rng); r.no_prog = 0;
                    } else {
                        r.x += nsd * nd(rng); r.y += nsd * nd(rng); r.no_prog += 1;
                    }
                    if (last80) {
                        ++tot_ticks;
                        move_cost += std::hypot(r.x - ox, r.y - oy);
                    }
                }
            }
            out.solved_quiet_frac += static_cast<double>(q_ticks) / std::max(1, tot_ticks);
            out.late_energy_cost += move_cost / (80.0 * K_REG);
        }
    }
    out.final_mean_err /= N_SEEDS;
    out.depth3_frac /= N_SEEDS;
    out.glider_trapped_frac /= N_SEEDS;
    out.local_retention /= N_SEEDS;
    out.solved_quiet_frac /= N_SEEDS;
    out.late_energy_cost /= N_SEEDS;
    return out;
}

} // namespace

int main() {
    const DynArm arms[] = {
        DynArm::FIXED_LOW_TEMP,
        DynArm::FIXED_HIGH_NOISE,
        DynArm::BOREDOM_TIMER_KICK,
        DynArm::RUN_TUMBLE_LOCAL,
        DynArm::COUPLED_RUN_TUMBLE_I121,
    };

    std::cout << "=== Campaign 12 Wave 2E: I125 Run-and-Tumble Local Thermostat & Coupled Metastability (K=12, n=32) ===\n";
    std::ostringstream js;
    js << "{\n  \"wave\": \"2E\",\n  \"experiment\": \"i125_run_tumble_thermostat_and_coupled_metastability\",\n"
       << "  \"n_regions\": " << K_REG << ",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": {\n";

    for (size_t i = 0; i < 5; ++i) {
        auto r = run_arm(arms[i]);
        std::printf("  %-24s | err=%.4f | D3=%5.1f%% | GliderTrap=%5.1f%% | D3_Retain=%5.1f%% | SolvedQuiet=%5.1f%% | Cost=%.4f\n",
                    arm_name(arms[i]), r.final_mean_err, 100.0 * r.depth3_frac, 100.0 * r.glider_trapped_frac,
                    100.0 * r.local_retention, 100.0 * r.solved_quiet_frac, r.late_energy_cost);
        js << "    \"" << arm_name(arms[i]) << "\": {"
           << "\"final_mean_err\": " << std::fixed << std::setprecision(5) << r.final_mean_err << ", "
           << "\"depth3_frac\": " << r.depth3_frac << ", "
           << "\"glider_trapped_frac\": " << r.glider_trapped_frac << ", "
           << "\"local_retention\": " << r.local_retention << ", "
           << "\"solved_quiet_frac\": " << r.solved_quiet_frac << ", "
           << "\"late_energy_cost\": " << r.late_energy_cost << "}"
           << (i + 1 < 5 ? ",\n" : "\n");
    }
    js << "  }\n}\n";

    std::ofstream ofs("docs/campaign12_evidence/wave2e_i125_run_tumble_metastability.json");
    ofs << js.str();
    std::cout << "Saved docs/campaign12_evidence/wave2e_i125_run_tumble_metastability.json\n";
    return 0;
}
