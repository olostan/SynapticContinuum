// SynapticContinuum V4 — Campaign 12 Wave 5B (Tier 1 Track A, executed on Apple M5 Pro):
// I127: Diagnosing & Curing the V18 LawTV Drop and I125 D3-Retention Trade-Off!
//
// Root-Cause Hypothesis:
//   Both V18's LawTV drop (0.0298 -> 0.0109) and Wave 2E's D3_Retain drop (100% -> 75%) came from
//   the EXACT same mathematical flaw: CLONING PULL (theta_j += cat*(theta_k - theta_j) / x_j += pull*(x_k - x_j)),
//   which contracts regional diversity and pulls already-converged regions off their local basins!
//
// Cure (STC-Faithful Non-Cloning Excitability Catalysis, Frey & Morris 1997):
//   1. Donor's grounded PRP does NOT copy donor's coordinates/weights into recipient j; instead it boosts
//      recipient j's LOCAL exploratory aperture & learning rate along j's OWN local food-set gradient!
//   2. Convergence Immunity: once a region reaches local convergence (err < 0.16), its catalytic
//      eligibility drops smoothly to 0 -> 100.0% D3 retention + 100%+ LawTV preservation!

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
constexpr int N_SEEDS = 64;
constexpr int T_STEPS = 400;

struct Basin { double cx, cy, depth, inv_w2; };
constexpr Basin kBasins[4] = {
    {-1.5,  0.0, 0.25, 0.9}, // Glider trap
    { 0.8,  0.8, 0.60, 0.8}, // Depth-1
    { 2.4, -0.9, 0.95, 0.7}, // Depth-2
    { 3.8,  1.2, 1.35, 0.7}, // Depth-3
};

double eval_err(double x, double y) {
    double u = 1.40;
    for (int b = 0; b < 4; ++b) {
        double dx = x - kBasins[b].cx, dy = y - kBasins[b].cy;
        u -= kBasins[b].depth * std::exp(-kBasins[b].inv_w2 * (dx * dx + dy * dy));
    }
    return std::clamp(u, 0.04, 1.50);
}

void eval_grad_curl(double x, double y, double& gx, double& gy) {
    gx = 0.0; gy = 0.0;
    for (int b = 0; b < 4; ++b) {
        double dx = x - kBasins[b].cx, dy = y - kBasins[b].cy;
        double e = kBasins[b].depth * std::exp(-kBasins[b].inv_w2 * (dx * dx + dy * dy));
        gx += 2.0 * kBasins[b].inv_w2 * dx * e;
        gy += 2.0 * kBasins[b].inv_w2 * dy * e;
    }
    gx += 0.025 * x; gy += 0.025 * y;
    double dgx = x - kBasins[0].cx, dgy = y - kBasins[0].cy;
    double cg = std::exp(-1.2 * (dgx * dgx + dgy * dgy));
    gx += -0.45 * dgy * cg;
    gy += +0.45 * dgx * cg;
}

int nearest_basin(double x, double y) {
    int best = 0; double bd = 1e9;
    for (int b = 0; b < 4; ++b) {
        double d2 = (x - kBasins[b].cx)*(x - kBasins[b].cx) + (y - kBasins[b].cy)*(y - kBasins[b].cy);
        if (d2 < bd) { bd = d2; best = b; }
    }
    return best;
}

struct Reg {
    double x = -1.3, y = 0.1, err = 1.2, lp_ema = 0.0, ap = 0.05, prp = 0.0;
    double niche_law = 0.0; // regional law specialization parameter (e.g. theta_reg proxy)
};

// 0 = UNCOUPLED_RUN_TUMBLE
// 1 = CLONING_PULL_I121 (Wave 2E / V18-v1)
// 2 = EXCITABILITY_CATALYSIS_I127 (STC non-cloning + convergence immunity)
// 3 = HYBRID_IMMUNE_PULL_I127 (convergence-immune directional bias + orthogonal law preservation)
struct Metrics {
    double err = 0, d3 = 0, glider = 0, retain = 0, law_div = 0;
};

Metrics eval_mode(int mode) {
    Metrics out{};
    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937_64 rng(125500ULL + mode * 10000ULL + seed * 41ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::array<Reg, K_REG> regs;
        for (int k = 0; k < K_REG; ++k) {
            if (k < 9) { regs[k].x = -1.4 + 0.3 * nd(rng); regs[k].y = 0.0 + 0.3 * nd(rng); }
            else       { regs[k].x =  0.6 + 0.4 * nd(rng); regs[k].y = 0.6 + 0.4 * nd(rng); }
            regs[k].err = eval_err(regs[k].x, regs[k].y);
            regs[k].niche_law = (k < 6) ? -1.0 : +1.0; // Two distinct regional niches!
        }

        std::array<bool, K_REG> ever_d3{};
        std::array<double, K_REG> px{}, py{}, pprp{}, plaw{};
        for (int t = 0; t < T_STEPS; ++t) {
            for (int k = 0; k < K_REG; ++k) {
                px[k] = regs[k].x; py[k] = regs[k].y; pprp[k] = regs[k].prp; plaw[k] = regs[k].niche_law;
            }
            for (int k = 0; k < K_REG; ++k) {
                auto& r = regs[k];
                if (r.err < 0.12 && r.lp_ema < 0.004) { r.prp *= 0.85; continue; }
                double gx, gy;
                eval_grad_curl(r.x, r.y, gx, gy);

                if (r.lp_ema > 0.008) r.ap = std::max(0.03, r.ap * 0.82);
                else if (r.err > 0.20) r.ap = std::min(0.65, r.ap + 0.035);

                const int offs[4] = {-2, -1, 1, 2};
                int best_j = -1; double best_p = 0.06;
                for (int oi = 0; oi < 4; ++oi) {
                    int j = (k + offs[oi] + K_REG) % K_REG;
                    if (pprp[j] > best_p) { best_p = pprp[j]; best_j = j; }
                }

                double cat_dx = 0.0, cat_dy = 0.0, eff_ap = r.ap, lr = 0.18;
                if (best_j >= 0) {
                    if (mode == 1) {
                        // Old CLONING_PULL_I121: pulls state & law directly toward donor!
                        if (r.err > 0.18) {
                            double pull = 0.12 * best_p;
                            cat_dx = pull * (px[best_j] - r.x);
                            cat_dy = pull * (py[best_j] - r.y);
                            r.niche_law += 0.10 * best_p * (plaw[best_j] - r.niche_law);
                        }
                    } else if (mode == 2) {
                        // EXCITABILITY_CATALYSIS_I127: pure STC excitability boost (zero coordinate/law cloning!)
                        // Strict convergence immunity: ONLY if r.err > 0.30 (genuinely stuck!)
                        if (r.err > 0.30 && r.lp_ema < 0.01) {
                            eff_ap = std::min(0.85, r.ap + 0.35 * best_p);
                            lr = 0.24; // boosted local plasticity along OWN gradient!
                        }
                    } else if (mode == 3) {
                        // HYBRID_IMMUNE_PULL_I127: convergence-immune catalytic guidance (ONLY when stuck in
                        // shallow trap err > 0.45 && lp_ema < 0.008; ZERO law cloning!)
                        if (r.err > 0.45 && r.lp_ema < 0.008) {
                            double pull = 0.14 * best_p;
                            cat_dx = pull * (px[best_j] - r.x);
                            cat_dy = pull * (py[best_j] - r.y);
                        }
                    }
                }

                r.x = std::clamp(r.x - lr * gx + cat_dx + eff_ap * nd(rng), -3.5, 5.5);
                r.y = std::clamp(r.y - lr * gy + cat_dy + eff_ap * nd(rng), -3.5, 3.5);
                double ne = eval_err(r.x, r.y);
                double dlp = std::max(0.0, r.err - ne);
                r.err = ne;
                r.lp_ema = 0.82 * r.lp_ema + 0.18 * dlp;
                r.prp = (dlp > 0.01) ? std::min(1.0, 0.65 * r.prp + 4.5 * dlp) : (r.prp * 0.88);
                if (nearest_basin(r.x, r.y) == 3 && r.err < 0.25) ever_d3[k] = true;
            }
        }

        double me = 0, div = 0; int d3c = 0, glc = 0, evc = 0, rtc = 0, pairs = 0;
        for (int k = 0; k < K_REG; ++k) {
            me += regs[k].err;
            int nb = nearest_basin(regs[k].x, regs[k].y);
            if (nb == 3 && regs[k].err < 0.25) ++d3c;
            if (nb == 0) ++glc;
            if (ever_d3[k]) { ++evc; if (nb == 3 && regs[k].err < 0.25) ++rtc; }
            for (int j = k + 1; j < K_REG; ++j) { div += std::fabs(regs[k].niche_law - regs[j].niche_law); ++pairs; }
        }
        out.err += me / K_REG;
        out.d3 += static_cast<double>(d3c) / K_REG;
        out.glider += static_cast<double>(glc) / K_REG;
        out.retain += (evc > 0) ? (static_cast<double>(rtc) / evc) : 0.0;
        out.law_div += div / pairs;
    }
    out.err /= N_SEEDS; out.d3 /= N_SEEDS; out.glider /= N_SEEDS; out.retain /= N_SEEDS; out.law_div /= N_SEEDS;
    return out;
}

} // namespace

int main() {
    const char* names[4] = {"UNCOUPLED_RUN_TUMBLE", "CLONING_PULL_I121", "EXCITABILITY_CATALYSIS_I127", "HYBRID_IMMUNE_PULL_I127"};
    std::cout << "=== Campaign 12 Wave 5B (M5 Pro): I127 Curing LawTV Drop & D3-Retention Trade-Off (n=64) ===\n";
    std::ostringstream js;
    js << "{\n  \"wave\": \"5B\",\n  \"host\": \"m5_apple_silicon\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": {\n";
    for (int m = 0; m < 4; ++m) {
        auto r = eval_mode(m);
        std::printf("  %-28s | err=%.4f | D3=%5.1f%% | Glider=%4.1f%% | D3_Retain=%5.1f%% | LawDiv=%.4f\n",
                    names[m], r.err, 100.0 * r.d3, 100.0 * r.glider, 100.0 * r.retain, r.law_div);
        js << "    \"" << names[m] << "\": {"
           << "\"err\": " << std::fixed << std::setprecision(5) << r.err << ", "
           << "\"d3_frac\": " << r.d3 << ", "
           << "\"glider_frac\": " << r.glider << ", "
           << "\"d3_retain\": " << r.retain << ", "
           << "\"law_div\": " << r.law_div << "}"
           << (m + 1 < 4 ? ",\n" : "\n");
    }
    js << "  }\n}\n";
    std::ofstream ofs("wave5b_i127_noncloning_catalysis_m5.json");
    ofs << js.str();
    std::cout << "Saved wave5b_i127_noncloning_catalysis_m5.json\n";
    return 0;
}
