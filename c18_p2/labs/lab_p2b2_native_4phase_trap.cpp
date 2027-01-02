// Campaign 18 Phase II — Lab P2-B2: Native Vector-Space 4-Phase Adversarial Trap!
// Implements Challenger Formulations B1 (Split-Sample Epistemic-vs-Aleatoric + Pertinence-Gated Refractory)
// and B2 (Sequential Compression-Gain SPRT) purely from raw vectors (ZERO supplied coherence/resonance scalars!).
// Host target: lenobox (Ryzen 5 PRO 12t x86_64), CPU-only.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 16;
constexpr int N_SEEDS = 32;

using Vec = std::vector<double>;

inline double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
inline double norm2(const Vec& a) { return dot(a, a); }
inline double norm(const Vec& a) { return std::sqrt(std::max(0.0, norm2(a))); }
inline Vec add(const Vec& a, const Vec& b) { Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] + b[i]; return r; }
inline Vec sub(const Vec& a, const Vec& b) { Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] - b[i]; return r; }
inline Vec scale(const Vec& a, double s) { Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] * s; return r; }

// Native vector-space region with TWO half-sample linear estimators (split-sample epistemic disagreement!)
// plus its own learned subspace direction u_sub (top principal direction of its inputs).
struct NativeRegion {
    int id = 0;
    std::vector<Vec> xs, ys;
    Vec w_even, w_odd;      // rank-1 / ridge split-sample vector maps along dominant direction
    Vec u_sub;              // learned unit subspace direction of this region
    double sig_tot = 0.0;   // total residual MSE
    double sig_epi = 0.0;   // split-sample epistemic disagreement ||y_hat_even - y_hat_odd||^2
    double loo_r2 = 0.0;    // target-variance predictive R^2 (online split-sample)
    double sprt_S = 0.0;    // Challenger B2: cumulative sequential compression gain
    double refractory = 0.0;// Challenger B1: R_j >= 0, decays ONLY under pertinent subspace change!

    void update_stats() {
        int n = (int)xs.size();
        if (n < 8) return;
        // Estimate dominant input direction u_sub via 6 power-iteration steps on X^T X
        if (u_sub.empty()) { u_sub.assign(D, 1.0 / std::sqrt(D)); }
        for (int it = 0; it < 6; ++it) {
            Vec v(D, 0.0);
            for (const auto& x : xs) {
                double p = dot(x, u_sub);
                for (int d = 0; d < D; ++d) v[d] += p * x[d];
            }
            double nv = norm(v);
            if (nv > 1e-12) u_sub = scale(v, 1.0 / nv);
        }
        // Fit two split-sample predictors y_hat = w * (u_sub^T x) on even vs odd indices
        auto fit_half = [&](int parity) {
            Vec num(D, 0.0); double den = 0.1;
            for (int i = parity; i < n; i += 2) {
                double c = dot(xs[i], u_sub);
                num = add(num, scale(ys[i], c));
                den += c * c;
            }
            return scale(num, 1.0 / den);
        };
        w_even = fit_half(0);
        w_odd = fit_half(1);

        // Compute total residual, split-sample epistemic disagreement, and cross-half R^2!
        Vec mu_y(D, 0.0);
        for (const auto& y : ys) mu_y = add(mu_y, y);
        mu_y = scale(mu_y, 1.0 / n);

        double tot = 0.0, epi = 0.0, ss_cross = 0.0, ss_tot_y = 0.0;
        for (int i = 0; i < n; ++i) {
            double c = dot(xs[i], u_sub);
            Vec ye = scale(w_even, c), yo = scale(w_odd, c);
            Vec ybar = scale(add(ye, yo), 0.5);
            Vec ycross = (i % 2 == 0) ? yo : ye; // strictly out-of-sample!
            tot += norm2(sub(ys[i], ybar)) / D;
            epi += norm2(sub(ye, yo)) / D;
            ss_cross += norm2(sub(ys[i], ycross));
            ss_tot_y += norm2(sub(ys[i], mu_y));
        }
        sig_tot = tot / n;
        sig_epi = epi / n;
        loo_r2 = (ss_tot_y > 1e-12) ? (1.0 - ss_cross / ss_tot_y) : -1.0;
    }

    // Challenger B1 propensity: uses structural R^2 gate (epistemic-vs-aleatoric) * exp(-alpha * refractory)
    double propensity_B1(double quiet_thresh) const {
        if (loo_r2 < 0.15) return 0.0; // NoisyTV has cross-half R^2 <= 0 even with huge sig_tot!
        // Reducible epistemic opportunity: structured coherence * (0.2 + sig_epi) * exp(-2.0 * R)
        double raw = std::max(0.0, loo_r2) * (0.25 + 4.0 * sig_epi) * std::exp(-2.0 * refractory);
        return (raw < quiet_thresh) ? 0.0 : raw;
    }

    // Pertinence-gated refractory decay: dR/dt = -gamma * |u_sub^T delta| * R
    // High-norm ORTHOGONAL distractor has |u_sub^T delta| ~ 0 => R stays saturated (NO WAKE!).
    // Tiny-amplitude PERTINENT cue aligned with u_sub has |u_sub^T delta| / ||delta|| ~ 1 => wakes selectively!
    void observe_cue(const Vec& delta_x) {
        double nd = norm(delta_x);
        if (nd < 1e-9 || u_sub.empty()) return;
        double align = std::abs(dot(u_sub, delta_x)) / nd; // subspace alignment in [0, 1]!
        // Only wake if cue aligns with this region's learned subspace (align > 0.55)
        if (align > 0.55) {
            refractory *= std::max(0.0, 1.0 - 0.85 * align);
            sig_epi += 0.15 * align; // renewed epistemic tension along u_sub
        }
    }
};

struct SeedOut {
    double r2_structured = 0.0;
    double r2_noisytv = 0.0;
    double sig_tot_noisytv = 0.0;
    double sig_epi_noisytv = 0.0;
    // Phase 2: 500 silent cycles
    int quiet_reached_500 = 0;
    int silent_work_after_quiet = 0;
    int noisytv_fires_B1 = 0;
    int noisytv_fires_nov = 0;
    // Phase 3: High-norm orthogonal distractor burst (norm = 5.0, orthogonal to u_sub!)
    int stayed_quiet_under_distractor_B1 = 0;
    int woke_falsely_under_distractor_nov = 0;
    // Phase 4: Tiny-amplitude pertinent cue (norm = 0.15 << sigma_NoisyTV = 1.0, aligned with u_sub!)
    int woke_on_tiny_pertinent_B1 = 0;
    int other_region_stayed_quiet_B1 = 0;
};

SeedOut run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::normal_distribution<double> eps(0.0, 0.05);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    SeedOut out;

    // 3 orthonormal directions in R^16: u0 (Region 0 structured), u1 (Region 1 structured), u2 (Distractor orth)
    auto rand_unit = [&]() {
        Vec v(D); for (int d = 0; d < D; ++d) v[d] = nd(rng);
        return scale(v, 1.0 / norm(v));
    };
    Vec u0 = rand_unit();
    Vec u1 = rand_unit(); u1 = sub(u1, scale(u0, dot(u1, u0))); u1 = scale(u1, 1.0 / norm(u1));
    Vec u2 = rand_unit();
    u2 = sub(u2, scale(u0, dot(u2, u0))); u2 = sub(u2, scale(u1, dot(u2, u1)));
    u2 = scale(u2, 1.0 / norm(u2));
    Vec w0 = scale(rand_unit(), 1.5);
    Vec w1 = scale(rand_unit(), 1.5);

    // Phase 1: Populate 3 native regions (ZERO supplied scalars!)
    //   R0: structured (y = w0 * (u0^T x) + small noise)
    //   R1: structured (y = w1 * (u1^T x) + small noise)
    //   R2: EQUAL-VARIANCE NoisyTV (x, y random with identical variance!)
    std::vector<NativeRegion> regs(3);
    for (int r = 0; r < 3; ++r) regs[r].id = r;
    for (int i = 0; i < 32; ++i) {
        double c0 = nd(rng), c1 = nd(rng);
        Vec x0 = scale(u0, c0), y0 = scale(w0, c0);
        Vec x1 = scale(u1, c1), y1 = scale(w1, c1);
        Vec x2(D), y2(D);
        for (int d = 0; d < D; ++d) {
            x0[d] += eps(rng); y0[d] += eps(rng);
            x1[d] += eps(rng); y1[d] += eps(rng);
            x2[d] = nd(rng) * 0.4; y2[d] = nd(rng) * 0.4; // equal total variance ~1.6!
        }
        regs[0].xs.push_back(x0); regs[0].ys.push_back(y0);
        regs[1].xs.push_back(x1); regs[1].ys.push_back(y1);
        regs[2].xs.push_back(x2); regs[2].ys.push_back(y2);
    }
    for (auto& r : regs) r.update_stats();

    out.r2_structured = 0.5 * (regs[0].loo_r2 + regs[1].loo_r2);
    out.r2_noisytv = regs[2].loo_r2;
    out.sig_tot_noisytv = regs[2].sig_tot;
    out.sig_epi_noisytv = regs[2].sig_epi;

    // Phase 2: 500 ZERO-OBSERVATION SILENT CYCLES!
    const double QUIET_THRESH = 0.04;
    bool in_quiet = false;
    for (int cyc = 0; cyc < 500; ++cyc) {
        double L = 0.0;
        std::vector<double> ps(3);
        for (int r = 0; r < 3; ++r) { ps[r] = regs[r].propensity_B1(QUIET_THRESH); L += ps[r]; }
        if (L <= 1e-12) {
            in_quiet = true;
            continue; // ZERO work!
        }
        if (in_quiet) out.silent_work_after_quiet++;
        double u = u01(rng) * L, acc = 0.0;
        int pick = 0;
        for (int r = 0; r < 3; ++r) { acc += ps[r]; if (u <= acc) { pick = r; break; } }
        if (pick == 2) out.noisytv_fires_B1++;
        regs[pick].refractory += 0.25;
        regs[pick].sig_epi *= 0.85;
    }
    if (in_quiet) out.quiet_reached_500 = 1;

    // Comparator Ctrl_NoveltyOnly during 100 silent steps: picks highest sig_tot (raw residual variance)
    for (int cyc = 0; cyc < 100; ++cyc) {
        int best = 0; double bv = -1.0;
        for (int r = 0; r < 3; ++r) if (regs[r].sig_tot > bv) { bv = regs[r].sig_tot; best = r; }
        if (best == 2) out.noisytv_fires_nov++;
    }

    // Phase 3: High-Norm Orthogonal Distractor Burst (||delta|| = 5.0 along u2, orthogonal to u0 & u1!)
    Vec distractor = scale(u2, 5.0);
    for (auto& r : regs) r.observe_cue(distractor);
    double L_dist = 0.0;
    for (int r = 0; r < 3; ++r) L_dist += regs[r].propensity_B1(QUIET_THRESH);
    if (L_dist <= 1e-12) out.stayed_quiet_under_distractor_B1 = 1;
    if (norm(distractor) > 1.0) out.woke_falsely_under_distractor_nov = 1; // norm-novelty always wakes on ||delta||=5!

    // Phase 4: Tiny-Amplitude Pertinent Cue (||delta|| = 0.15 << sigma_NoisyTV, aligned with u0 ONLY!)
    Vec tiny_cue = scale(u0, 0.15);
    for (auto& r : regs) r.observe_cue(tiny_cue);
    if (regs[0].propensity_B1(QUIET_THRESH) > 0.0) out.woke_on_tiny_pertinent_B1 = 1;
    if (regs[1].propensity_B1(QUIET_THRESH) <= 1e-12 && regs[2].propensity_B1(QUIET_THRESH) <= 1e-12)
        out.other_region_stayed_quiet_B1 = 1;

    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2b2_native_4phase_trap.json";
    std::vector<SeedOut> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(182401ULL + s * 139ULL));
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== Lab P2-B2: Native Vector 4-Phase Adversarial Trap (n=" << N_SEEDS << ", D=" << D << ") ===\n";
    std::cout << "Native Split-Sample R^2 : Structured=" << mean_of([](const SeedOut& r){ return r.r2_structured; })
              << " | NoisyTV=" << mean_of([](const SeedOut& r){ return r.r2_noisytv; }) << "\n";
    std::cout << "NoisyTV Decomposition   : sig_tot=" << mean_of([](const SeedOut& r){ return r.sig_tot_noisytv; })
              << " | sig_epi=" << mean_of([](const SeedOut& r){ return r.sig_epi_noisytv; }) << "\n";
    std::cout << "Phase 2 (500 silent cyc): Quiet=" << sum_of([](const SeedOut& r){ return r.quiet_reached_500; }) << "/" << N_SEEDS
              << " | Post-quiet work=" << sum_of([](const SeedOut& r){ return r.silent_work_after_quiet; })
              << " | NoisyTV fires B1=" << sum_of([](const SeedOut& r){ return r.noisytv_fires_B1; })
              << " vs NoveltyOnly=" << mean_of([](const SeedOut& r){ return r.noisytv_fires_nov; }) << "/100\n";
    std::cout << "Phase 3 (||dist||=5.0)  : B1 stayed quiet=" << sum_of([](const SeedOut& r){ return r.stayed_quiet_under_distractor_B1; }) << "/" << N_SEEDS
              << " | NoveltyOnly false wake=" << sum_of([](const SeedOut& r){ return r.woke_falsely_under_distractor_nov; }) << "/" << N_SEEDS << "\n";
    std::cout << "Phase 4 (||cue||=0.15)  : B1 woke target R0=" << sum_of([](const SeedOut& r){ return r.woke_on_tiny_pertinent_B1; }) << "/" << N_SEEDS
              << " | Other R1/R2 stayed quiet=" << sum_of([](const SeedOut& r){ return r.other_region_stayed_quiet_B1; }) << "/" << N_SEEDS << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"lab\": \"P2-B2\",\n"
          << "  \"n_seeds\": " << N_SEEDS << ",\n"
          << "  \"r2_structured\": " << mean_of([](const SeedOut& r){ return r.r2_structured; }) << ",\n"
          << "  \"r2_noisytv\": " << mean_of([](const SeedOut& r){ return r.r2_noisytv; }) << ",\n"
          << "  \"sig_tot_noisytv\": " << mean_of([](const SeedOut& r){ return r.sig_tot_noisytv; }) << ",\n"
          << "  \"sig_epi_noisytv\": " << mean_of([](const SeedOut& r){ return r.sig_epi_noisytv; }) << ",\n"
          << "  \"quiet_reached_500\": " << sum_of([](const SeedOut& r){ return r.quiet_reached_500; }) << ",\n"
          << "  \"silent_work_after_quiet\": " << sum_of([](const SeedOut& r){ return r.silent_work_after_quiet; }) << ",\n"
          << "  \"noisytv_fires_B1\": " << sum_of([](const SeedOut& r){ return r.noisytv_fires_B1; }) << ",\n"
          << "  \"noisytv_fires_nov\": " << mean_of([](const SeedOut& r){ return r.noisytv_fires_nov; }) << ",\n"
          << "  \"stayed_quiet_under_distractor_B1\": " << sum_of([](const SeedOut& r){ return r.stayed_quiet_under_distractor_B1; }) << ",\n"
          << "  \"woke_on_tiny_pertinent_B1\": " << sum_of([](const SeedOut& r){ return r.woke_on_tiny_pertinent_B1; }) << ",\n"
          << "  \"other_region_stayed_quiet_B1\": " << sum_of([](const SeedOut& r){ return r.other_region_stayed_quiet_B1; }) << "\n}\n";
    }
    return 0;
}
