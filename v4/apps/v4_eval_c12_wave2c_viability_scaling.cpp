// SynapticContinuum V4 — Campaign 12 Wave 2C (Tier 1 Track A, n=64 seeds x K={4,8,16,32,64}):
// Scaling Laws of Endogenous Developmental Viability & Sterility Hazard P(sterile before T) vs Region Count K.
//
// Theoretical Hypothesis:
//   When each region independently starts in a severe acquired-skepticism trap with probability p_trap = 0.75:
//   1. ISOLATED_I120    : Trapped regions stay trapped independently -> mean sterility fraction stays ~0.75 for all K.
//   2. NAIVE_DIFFUSION  : Symmetric averaging lets the 75% trapped majority drag down the 25% agile minority ->
//                         collective sterility hazard INCREASES toward 100% as K grows (majority-rule collapse!).
//   3. I121_CATALYTIC   : Asymmetric grounded PRP emission (ONLY on verified LP > 0) + local STC eligibility tag
//                         acts as a one-way ratchet of grounded viability with bounded local degree d=4 (O(K) compute,
//                         zero global sync!): sterile regions emit zero PRP and cannot drag down viable regions,
//                         so global sterility hazard decays EXPONENTIALLY with K (~ p_trap^K)!

#include <algorithm>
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

constexpr int N_SEEDS = 64;
constexpr double P_TRAP = 0.75;
constexpr int T_HORIZON = 200;

enum class ScaleArm { ISOLATED_I120 = 0, NAIVE_DIFFUSION = 1, I121_CATALYTIC_RAF = 2 };

const char* arm_name(ScaleArm a) {
    switch (a) {
        case ScaleArm::ISOLATED_I120: return "ISOLATED_I120";
        case ScaleArm::NAIVE_DIFFUSION: return "NAIVE_DIFFUSION";
        case ScaleArm::I121_CATALYTIC_RAF: return "I121_CATALYTIC_RAF";
    }
    return "UNKNOWN";
}

inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-std::clamp(x, -20.0, 20.0))); }

struct Reg {
    double th_ap = 0.0;   // aperture log-odds (trapped: -3.2 => p_prop ~ 0.039; agile: +0.8 => p_prop ~ 0.69)
    double err = 1.0;
    double prp = 0.0;
    double elig = 0.8;
    int solved_t = -1;
};

struct ScaleMetrics {
    double mean_final_err = 0.0;
    double frac_regions_sterile = 0.0;   // fraction of regions with err > 0.50 at T
    double prob_global_sterile = 0.0;    // P(mean_err > 0.50 at T) across seeds
    double mean_rescue_time = 0.0;       // among rescued seeds, time to cross mean_err < 0.35
    int n_rescued = 0;
};

ScaleMetrics eval_scale(ScaleArm arm, int K) {
    ScaleMetrics out{};
    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937_64 rng(122800ULL + static_cast<uint64_t>(K) * 10000ULL + static_cast<uint64_t>(seed));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::normal_distribution<double> gauss(0.0, 0.08);

        std::vector<Reg> regs(K);
        for (int k = 0; k < K; ++k) {
            bool trapped = (u01(rng) < P_TRAP);
            regs[k].th_ap = trapped ? -3.4 : +0.9;
            regs[k].err = 1.0;
            regs[k].prp = 0.0;
            regs[k].elig = 0.85;
        }

        std::vector<double> prev_th(K), prev_prp(K);
        int rescue_t = -1;

        for (int t = 0; t < T_HORIZON; ++t) {
            for (int k = 0; k < K; ++k) {
                prev_th[k] = regs[k].th_ap;
                prev_prp[k] = regs[k].prp;
            }
            double sum_err = 0.0;
            for (int k = 0; k < K; ++k) {
                auto& r = regs[k];
                double ap = sigmoid(r.th_ap);
                double lp = 0.0;
                if (u01(rng) < ap) {
                    double oof = 0.55 * r.err + gauss(rng);
                    if (oof > 0.28) {
                        double d = std::min(r.err, 0.16 * (0.4 + 0.6 * r.err));
                        r.err = std::max(0.02, r.err - d);
                        lp = d;
                        r.prp = std::min(1.0, 0.55 * r.prp + 4.0 * d);
                        r.th_ap = std::clamp(r.th_ap + 0.55 * d, -4.0, 2.5);
                    } else {
                        r.prp *= 0.75;
                        r.th_ap = std::clamp(r.th_ap - 0.06, -4.0, 2.5);
                    }
                } else {
                    r.prp *= 0.80;
                }
                r.elig = 0.80 * r.elig + 0.20 * std::clamp(r.err, 0.0, 1.0);
                sum_err += r.err;
            }
            if (rescue_t < 0 && (sum_err / K) < 0.35) rescue_t = t;

            // Bounded-degree (d=4) strictly local horizontal coupling (O(K) work, zero global sync!)
            const int offs[4] = {-2, -1, 1, 2};
            if (arm == ScaleArm::NAIVE_DIFFUSION) {
                for (int k = 0; k < K; ++k) {
                    double m_nb = 0.0;
                    for (int oi = 0; oi < 4; ++oi) m_nb += prev_th[(k + offs[oi] + K) % K] * 0.25;
                    regs[k].th_ap = std::clamp(0.88 * prev_th[k] + 0.12 * m_nb, -4.0, 2.5);
                }
            } else if (arm == ScaleArm::I121_CATALYTIC_RAF) {
                for (int k = 0; k < K; ++k) {
                    int best_j = -1;
                    double best_p = 0.06;
                    for (int oi = 0; oi < 4; ++oi) {
                        int j = (k + offs[oi] + K) % K;
                        if (prev_prp[j] > best_p) { best_p = prev_prp[j]; best_j = j; }
                    }
                    if (best_j >= 0 && regs[k].elig > 0.15) {
                        double cat = 0.22 * best_p * regs[k].elig;
                        regs[k].th_ap = std::clamp(regs[k].th_ap + cat * (prev_th[best_j] - regs[k].th_ap), -4.0, 2.5);
                    }
                }
            }
        }

        double mean_e = 0.0;
        int n_st = 0;
        for (int k = 0; k < K; ++k) {
            mean_e += regs[k].err;
            if (regs[k].err > 0.50) ++n_st;
        }
        mean_e /= K;
        out.mean_final_err += mean_e;
        out.frac_regions_sterile += static_cast<double>(n_st) / K;
        if (mean_e > 0.50) out.prob_global_sterile += 1.0;
        if (rescue_t >= 0) {
            out.mean_rescue_time += rescue_t;
            out.n_rescued += 1;
        }
    }
    out.mean_final_err /= N_SEEDS;
    out.frac_regions_sterile /= N_SEEDS;
    out.prob_global_sterile /= N_SEEDS;
    out.mean_rescue_time = (out.n_rescued > 0) ? (out.mean_rescue_time / out.n_rescued) : -1.0;
    return out;
}

} // namespace

int main() {
    const int Ks[] = {4, 8, 16, 32, 64};
    const ScaleArm arms[] = {ScaleArm::ISOLATED_I120, ScaleArm::NAIVE_DIFFUSION, ScaleArm::I121_CATALYTIC_RAF};

    std::cout << "=== Campaign 12 Wave 2C: Viability Scaling Laws P(sterile) vs Region Count K (p_trap=0.75, n=64) ===\n";
    std::ostringstream js;
    js << "{\n  \"wave\": \"2C\",\n  \"experiment\": \"i124_viability_scaling_laws_vs_region_count_K\",\n"
       << "  \"p_trap\": " << P_TRAP << ",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"horizon\": " << T_HORIZON << ",\n  \"results\": {\n";

    for (size_t ki = 0; ki < 5; ++ki) {
        int K = Ks[ki];
        double theory_ptrap_k = std::pow(P_TRAP, K);
        std::printf("  --- K = %2d regions (theoretical p_trap^K = %.4f) ---\n", K, theory_ptrap_k);
        js << "    \"K_" << K << "\": {\"theory_ptrap_K\": " << std::fixed << std::setprecision(5) << theory_ptrap_k << ", \"arms\": {\n";
        for (size_t ai = 0; ai < 3; ++ai) {
            auto m = eval_scale(arms[ai], K);
            std::printf("    %-20s | meanErr=%.4f | regSterile=%.1f%% | P(globalSterile)=%5.1f%% | rescued=%2d/64 (t=%.1f)\n",
                        arm_name(arms[ai]), m.mean_final_err, 100.0 * m.frac_regions_sterile,
                        100.0 * m.prob_global_sterile, m.n_rescued, m.mean_rescue_time);
            js << "      \"" << arm_name(arms[ai]) << "\": {"
               << "\"mean_final_err\": " << m.mean_final_err << ", "
               << "\"frac_regions_sterile\": " << m.frac_regions_sterile << ", "
               << "\"prob_global_sterile\": " << m.prob_global_sterile << ", "
               << "\"n_rescued\": " << m.n_rescued << ", "
               << "\"mean_rescue_time\": " << m.mean_rescue_time << "}"
               << (ai + 1 < 3 ? ",\n" : "\n");
        }
        js << "    }}" << (ki + 1 < 5 ? ",\n" : "\n");
    }
    js << "  }\n}\n";

    std::ofstream ofs("docs/campaign12_evidence/wave2c_viability_scaling_laws.json");
    ofs << js.str();
    std::cout << "Saved docs/campaign12_evidence/wave2c_viability_scaling_laws.json\n";
    return 0;
}
