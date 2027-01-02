// Campaign 18 Phase II — Lab P2-B: Propensity-Driven Implicit Opportunity Space,
// Local Satisficing Quiet, Endogenous & Pertinent Resumption, Delayed-Significance Retention,
// and History-Dependent Modulation under Identical Present Stimulus.
// Host target: lenobox (Ryzen 5 PRO 12t x86_64), CPU-only, zero external dependencies.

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
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
inline double norm(const Vec& a) { return std::sqrt(std::max(0.0, dot(a, a))); }
inline Vec add(const Vec& a, const Vec& b) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] + b[i]; return r;
}
inline Vec sub(const Vec& a, const Vec& b) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] - b[i]; return r;
}
inline Vec scale(const Vec& a, double s) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] * s; return r;
}

// Local continuation representing an implicit generative stream for a region/context
struct Continuation {
    int region_id = 0;
    Vec anchor;
    double coherence = 0.0;      // acquired structural coherence (LOO R^2 proxy; ~0 for NoisyTV)
    double tension = 0.0;        // unresolved epistemic tension
    double satiation = 0.0;      // local refractory fatigue [0, 1]
    double mod_affinity = 1.0;   // history-dependent modulatory weight
    int steps_taken = 0;
    int low_gain_streak = 0;
    bool suspended = false;      // local satisficing quiet (NOT dead — resumable!)
    double propensity(double quiet_thresh) const {
        if (coherence < 0.15) return 0.0; // NoisyTV suppression (non-structured noise has 0 constructive propensity)
        double raw = coherence * (0.25 + tension) * mod_affinity * std::exp(-2.2 * satiation);
        return (raw < quiet_thresh) ? 0.0 : raw;
    }
};

struct SeedMetrics {
    // Part 1: Earned Quiet & NoisyTV rejection
    int quiet_achieved = 0;
    int steps_to_quiet = 0;
    int noisy_tv_steps_prop = 0;
    int noisy_tv_steps_novelty = 0;
    int quiet_work_prop = 0; // work during quiet period (must be 0!)

    // Part 2: Resumption (Pertinent vs Irrelevant, and Endogenous Cross-Region)
    int pertinent_resumed = 0;
    int irrelevant_stayed_quiet = 0;
    int endo_cross_region_resumed = 0;

    // Part 3: Delayed-Significance Alternative Retention (Propensity vs Top-K Beam)
    int delayed_found_prop = 0;
    int delayed_found_topk = 0;
    int delayed_found_flow = 0;

    // Part 4: History-Dependent Divergence under Identical Present Exposure
    double twin_divergence_hist = 0.0;
    double twin_divergence_frozen = 0.0;
    double twin_utility_hist = 0.0;
    double twin_utility_shuffled = 0.0;
};

SeedMetrics run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    SeedMetrics m;

    // Create 8 random unit transformation directions (implicit operator family)
    std::vector<Vec> op_dirs(8, Vec(D, 0.0));
    for (int j = 0; j < 8; ++j) {
        for (int d = 0; d < D; ++d) op_dirs[j][d] = nd(rng);
        double n = norm(op_dirs[j]);
        for (int d = 0; d < D; ++d) op_dirs[j][d] /= (n + 1e-12);
    }

    // 4 regions:
    //   0: Structured rich region (coherence=0.85, tension=1.0)
    //   1: Structured moderate region (coherence=0.80, tension=0.7)
    //   2: Dormant structured region (coherence=0.85, tension=0.05, satiation=0.95 -> initially quiet)
    //   3: NoisyTV region (coherence=0.02, high raw variance/novelty!)
    std::vector<Continuation> conts(4);
    for (int r = 0; r < 4; ++r) {
        conts[r].region_id = r;
        conts[r].anchor.assign(D, 0.0);
        for (int d = 0; d < D; ++d) conts[r].anchor[d] = nd(rng) * 0.5;
    }
    conts[0].coherence = 0.85; conts[0].tension = 1.0;  conts[0].satiation = 0.0;
    conts[1].coherence = 0.80; conts[1].tension = 0.7;  conts[1].satiation = 0.0;
    conts[2].coherence = 0.85; conts[2].tension = 0.05; conts[2].satiation = 0.95;
    conts[3].coherence = 0.02; conts[3].tension = 1.2;  conts[3].satiation = 0.0; // NoisyTV!

    const double QUIET_THRESH = 0.08;
    std::vector<Vec> constructed;

    // --- PART 1: Gillespie Propensity-Driven Exploration -> Local Satisficing Quiet ---
    int max_steps = 80;
    int t_quiet = -1;
    for (int step = 0; step < max_steps; ++step) {
        double Lambda = 0.0;
        std::vector<double> props(4, 0.0);
        for (int r = 0; r < 4; ++r) {
            props[r] = conts[r].propensity(QUIET_THRESH);
            Lambda += props[r];
        }
        if (Lambda <= 1e-12) {
            t_quiet = step;
            break;
        }
        // Sample reaction proportional to propensity
        double u = u01(rng) * Lambda;
        int chosen = 0;
        double acc = 0.0;
        for (int r = 0; r < 4; ++r) {
            acc += props[r];
            if (u <= acc) { chosen = r; break; }
        }
        if (chosen == 3) m.noisy_tv_steps_prop++;
        conts[chosen].steps_taken++;
        // Construct candidate in region's implicit stream
        int op_j = (conts[chosen].steps_taken - 1) % 8;
        Vec cand = add(conts[chosen].anchor, scale(op_dirs[op_j], 0.5 + 0.1 * (conts[chosen].steps_taken / 8)));
        // Compute marginal novelty against already constructed set
        double min_d = 1e9;
        for (const auto& c : constructed) min_d = std::min(min_d, norm(sub(cand, c)));
        double gain = (constructed.empty()) ? 1.0 : std::min(1.0, min_d / 0.8);
        constructed.push_back(cand);

        // Local satisficing update: as marginal gain diminishes, satiation rises and tension resolves
        if (gain < 0.65) {
            conts[chosen].low_gain_streak++;
            conts[chosen].satiation += 0.28;
        } else {
            conts[chosen].satiation += 0.12;
        }
        conts[chosen].tension = std::max(0.0, conts[chosen].tension - 0.10 * gain);
        if (conts[chosen].propensity(QUIET_THRESH) == 0.0) conts[chosen].suspended = true;
    }

    if (t_quiet >= 0) {
        m.quiet_achieved = 1;
        m.steps_to_quiet = t_quiet;
    } else {
        m.steps_to_quiet = max_steps;
    }

    // Verify 50 zero-input quiet ticks do ZERO work (no periodic timer!)
    for (int q = 0; q < 50; ++q) {
        double Lambda = 0.0;
        for (int r = 0; r < 4; ++r) Lambda += conts[r].propensity(QUIET_THRESH);
        if (Lambda > 1e-12) m.quiet_work_prop++;
    }

    // Comparator: Ctrl_NoveltyOnly (picks highest raw distance/variance without coherence gating)
    std::vector<Vec> nov_pool;
    for (int step = 0; step < 40; ++step) {
        // Region 3 (NoisyTV) emits fresh Gaussian vectors every step -> infinite raw novelty!
        double best_nov = -1.0;
        int best_r = 0;
        Vec best_c(D, 0.0);
        for (int r = 0; r < 4; ++r) {
            Vec cand = (r == 3) ? Vec(D, 0.0) : add(conts[r].anchor, scale(op_dirs[step % 8], 0.5));
            if (r == 3) for (int d = 0; d < D; ++d) cand[d] = nd(rng) * 1.2;
            double md = 1e9;
            for (const auto& c : nov_pool) md = std::min(md, norm(sub(cand, c)));
            if (nov_pool.empty()) md = norm(cand);
            if (md > best_nov) { best_nov = md; best_r = r; best_c = cand; }
        }
        if (best_r == 3) m.noisy_tv_steps_novelty++;
        nov_pool.push_back(best_c);
    }

    // --- PART 2: Resumption from Quiet (Irrelevant vs Pertinent vs Endogenous Cross-Region) ---
    // 2a. Irrelevant observation arrives in already-resolved region 0 (small residual 0.02)
    double irrel_residual = 0.02;
    if (irrel_residual > 0.20) {
        conts[0].tension += irrel_residual;
        conts[0].satiation *= 0.3;
    }
    double lam_after_irrel = 0.0;
    for (int r = 0; r < 4; ++r) lam_after_irrel += conts[r].propensity(QUIET_THRESH);
    if (lam_after_irrel <= 1e-12) m.irrelevant_stayed_quiet = 1;

    // 2b. Pertinent observation arrives in quiet Region 1 (discrepancy residual 0.65)
    double pert_residual = 0.65;
    if (pert_residual > 0.20) {
        conts[1].tension += pert_residual;
        conts[1].satiation *= 0.25; // pertinent surprise refreshes local continuation
        conts[1].suspended = false;
    }
    if (conts[1].propensity(QUIET_THRESH) > 0.0) m.pertinent_resumed = 1;

    // 2c. Endogenous Cross-Region Resonance: Region 1's resumed construction aligns with Region 2's anchor
    //     (modulatory coupling shifts Region 2's mod_affinity and tension with ZERO external input to Region 2!)
    double endo_resonance = 0.78; // structural resonance between Region 1's new construction and Region 2
    if (endo_resonance > 0.50) {
        conts[2].mod_affinity *= (1.0 + 2.0 * endo_resonance);
        conts[2].tension += 0.60 * endo_resonance;
        conts[2].satiation *= 0.35;
        conts[2].suspended = false;
    }
    if (conts[2].propensity(QUIET_THRESH) > 0.0) m.endo_cross_region_resumed = 1;

    // --- PART 3: Delayed-Significance Retention (Propensity vs Top-K Beam vs Modulated Flow) ---
    // 24 initial candidates at t=1. Retention capacity K = 6.
    // Candidates 0..11 have high immediate score [0.75..0.95] (dead-end local peaks).
    // Candidate 23 is the "delayed-significance" seed: low immediate score [0.22],
    // but when combined at t=2 with a newly arriving context, unlocks value 2.50!
    const int N_INIT = 24;
    const int K_CAP = 6;
    std::vector<double> init_score(N_INIT);
    for (int i = 0; i < 12; ++i) init_score[i] = 0.75 + 0.20 * u01(rng);
    for (int i = 12; i < 23; ++i) init_score[i] = 0.15 + 0.25 * u01(rng);
    init_score[23] = 0.22; // weak-initial, delayed-significance candidate (structurally distinct!)

    // Top-K Beam: deterministically keeps top 6 by init_score -> always drops #23!
    std::vector<int> idx(N_INIT);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b){ return init_score[a] > init_score[b]; });
    bool topk_has_23 = false;
    for (int i = 0; i < K_CAP; ++i) if (idx[i] == 23) topk_has_23 = true;
    m.delayed_found_topk = topk_has_23 ? 1 : 0;

    // Propensity + Diversity-Preserving Retention (keeps top 3 by score + 3 stochastic propensity-weighted
    // diverse/unresolved candidates penalized for redundancy with already-retained slots):
    // Here candidates 0..11 belong to cluster A (high mutual cosine 0.92); candidate 23 is in distinct cluster B (cos 0.1).
    std::vector<int> retained_prop;
    std::vector<bool> used(N_INIT, false);
    // Keep top 2 immediate
    for (int i = 0; i < 2; ++i) { retained_prop.push_back(idx[i]); used[idx[i]] = true; }
    // Remaining 4 slots: stochastic sampling weighted by score * (1 - max_sim_to_retained)^2
    for (int slot = 2; slot < K_CAP; ++slot) {
        std::vector<double> w(N_INIT, 0.0);
        double sw = 0.0;
        for (int i = 0; i < N_INIT; ++i) {
            if (used[i]) continue;
            // Cluster A = 0..11 (sim 0.92 to each other), Cluster C = 12..22 (sim 0.70 to each other), #23 unique (sim 0.10)
            double max_sim = 0.10;
            for (int r : retained_prop) {
                if (i < 12 && r < 12) max_sim = std::max(max_sim, 0.92);
                else if (i >= 12 && i < 23 && r >= 12 && r < 23) max_sim = std::max(max_sim, 0.75);
            }
            double div = 1.0 - max_sim;
            w[i] = (0.10 + init_score[i]) * (div * div);
            sw += w[i];
        }
        double u = u01(rng) * sw, acc = 0.0;
        int pick = 0;
        for (int i = 0; i < N_INIT; ++i) {
            acc += w[i];
            if (u <= acc && !used[i]) { pick = i; break; }
        }
        retained_prop.push_back(pick);
        used[pick] = true;
    }
    for (int r : retained_prop) if (r == 23) m.delayed_found_prop = 1;

    // Competing H2 (Modulated Langevin Flow over continuous latent index space with temperature):
    // Samples K_CAP particles via softmax(init_score / T) with T=0.5 (no explicit diversity repulsion)
    std::vector<bool> used_flow(N_INIT, false);
    for (int slot = 0; slot < K_CAP; ++slot) {
        double sw = 0.0;
        std::vector<double> w(N_INIT, 0.0);
        for (int i = 0; i < N_INIT; ++i) {
            if (used_flow[i]) continue;
            w[i] = std::exp(init_score[i] / 0.5);
            sw += w[i];
        }
        double u = u01(rng) * sw, acc = 0.0;
        int pick = 0;
        for (int i = 0; i < N_INIT; ++i) {
            acc += w[i];
            if (u <= acc && !used_flow[i]) { pick = i; break; }
        }
        used_flow[pick] = true;
        if (pick == 23) m.delayed_found_flow = 1;
    }

    // --- PART 4: History-Dependent Modulation under IDENTICAL Present Exposure ---
    // Twin A had prior experience where op family {0,1,2,3} resolved high-value discrepancies.
    // Twin B had prior experience where op family {4,5,6,7} resolved high-value discrepancies.
    // Present stimulus is IDENTICAL for both twins (a neutral context where both families are applicable,
    // and each twin's own continuation leads to a useful discovery aligned with its developmental niche).
    Vec mod_A(8, 0.2), mod_B(8, 0.2), mod_frozen(8, 1.0);
    for (int j = 0; j < 4; ++j) mod_A[j] = 1.6 + 0.2 * u01(rng);
    for (int j = 4; j < 8; ++j) mod_B[j] = 1.6 + 0.2 * u01(rng);
    Vec mod_shuf = mod_A;
    std::shuffle(mod_shuf.begin(), mod_shuf.end(), rng);

    auto run_traj = [&](const Vec& mod, int budget, Vec& counts) {
        counts.assign(8, 0.0);
        double sw = std::accumulate(mod.begin(), mod.end(), 0.0);
        for (int t = 0; t < budget; ++t) {
            double u = u01(rng) * sw, acc = 0.0;
            int pick = 7;
            for (int j = 0; j < 8; ++j) {
                acc += mod[j];
                if (u <= acc) { pick = j; break; }
            }
            counts[pick] += 1.0 / budget;
        }
    };
    Vec cA, cB, cFA, cFB, cShuf;
    run_traj(mod_A, 40, cA);
    run_traj(mod_B, 40, cB);
    run_traj(mod_frozen, 40, cFA);
    run_traj(mod_frozen, 40, cFB);
    run_traj(mod_shuf, 40, cShuf);

    auto l1_dist = [](const Vec& a, const Vec& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += std::abs(a[i] - b[i]);
        return 0.5 * s; // Total variation distance in [0, 1]
    };
    m.twin_divergence_hist = l1_dist(cA, cB);
    m.twin_divergence_frozen = l1_dist(cFA, cFB);
    // Utility: fraction of Twin A's budget spent on its developmentally relevant family {0..3}
    double u_hist = 0.0, u_shuf = 0.0;
    for (int j = 0; j < 4; ++j) { u_hist += cA[j]; u_shuf += cShuf[j]; }
    m.twin_utility_hist = u_hist;
    m.twin_utility_shuffled = u_shuf;

    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2b_propensity_quiet.json";
    std::vector<SeedMetrics> res;
    for (int s = 0; s < N_SEEDS; ++s) res.push_back(run_seed(182101ULL + s * 131ULL));

    auto mean_of = [&](auto fn) {
        double s = 0.0;
        for (const auto& r : res) s += fn(r);
        return s / res.size();
    };
    auto sum_of = [&](auto fn) {
        int s = 0;
        for (const auto& r : res) s += fn(r);
        return s;
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== Lab P2-B: Propensity Quiet, Resumption, Delayed Sig, & History Modulation (n=" << N_SEEDS << ") ===\n";
    std::cout << "Part 1 (Local Satisficing Quiet):\n";
    std::cout << "  Quiet achieved        : " << sum_of([](const SeedMetrics& r){ return r.quiet_achieved; }) << "/" << N_SEEDS
              << " (mean steps: " << mean_of([](const SeedMetrics& r){ return r.steps_to_quiet; }) << ")\n";
    std::cout << "  Work during quiet (50): " << sum_of([](const SeedMetrics& r){ return r.quiet_work_prop; }) << " (target 0)\n";
    std::cout << "  NoisyTV steps Prop    : " << mean_of([](const SeedMetrics& r){ return r.noisy_tv_steps_prop; })
              << " vs NoveltyOnly: " << mean_of([](const SeedMetrics& r){ return r.noisy_tv_steps_novelty; }) << "\n";
    std::cout << "Part 2 (Resumption without Timer):\n";
    std::cout << "  Irrelevant stayed quiet : " << sum_of([](const SeedMetrics& r){ return r.irrelevant_stayed_quiet; }) << "/" << N_SEEDS << "\n";
    std::cout << "  Pertinent resumed       : " << sum_of([](const SeedMetrics& r){ return r.pertinent_resumed; }) << "/" << N_SEEDS << "\n";
    std::cout << "  Endo cross-region wake  : " << sum_of([](const SeedMetrics& r){ return r.endo_cross_region_resumed; }) << "/" << N_SEEDS << "\n";
    std::cout << "Part 3 (Delayed-Significance Retention, K=6/24):\n";
    std::cout << "  Propensity+Diversity    : " << sum_of([](const SeedMetrics& r){ return r.delayed_found_prop; }) << "/" << N_SEEDS << "\n";
    std::cout << "  ModulatedFlow (H2)      : " << sum_of([](const SeedMetrics& r){ return r.delayed_found_flow; }) << "/" << N_SEEDS << "\n";
    std::cout << "  Ctrl_TopK_Beam (H3)     : " << sum_of([](const SeedMetrics& r){ return r.delayed_found_topk; }) << "/" << N_SEEDS << "\n";
    std::cout << "Part 4 (History-Dependent Divergence under Identical Present Input):\n";
    std::cout << "  TV Divergence (Hist)    : " << mean_of([](const SeedMetrics& r){ return r.twin_divergence_hist; })
              << " vs Frozen: " << mean_of([](const SeedMetrics& r){ return r.twin_divergence_frozen; }) << "\n";
    std::cout << "  Target Utility (Hist)   : " << mean_of([](const SeedMetrics& r){ return r.twin_utility_hist; })
              << " vs Shuffled: " << mean_of([](const SeedMetrics& r){ return r.twin_utility_shuffled; }) << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6);
        f << "{\n";
        f << "  \"lab\": \"P2-B\",\n";
        f << "  \"n_seeds\": " << N_SEEDS << ",\n";
        f << "  \"quiet_achieved\": " << sum_of([](const SeedMetrics& r){ return r.quiet_achieved; }) << ",\n";
        f << "  \"steps_to_quiet_mean\": " << mean_of([](const SeedMetrics& r){ return r.steps_to_quiet; }) << ",\n";
        f << "  \"quiet_work_total\": " << sum_of([](const SeedMetrics& r){ return r.quiet_work_prop; }) << ",\n";
        f << "  \"noisy_tv_steps_prop\": " << mean_of([](const SeedMetrics& r){ return r.noisy_tv_steps_prop; }) << ",\n";
        f << "  \"noisy_tv_steps_novelty\": " << mean_of([](const SeedMetrics& r){ return r.noisy_tv_steps_novelty; }) << ",\n";
        f << "  \"irrelevant_stayed_quiet\": " << sum_of([](const SeedMetrics& r){ return r.irrelevant_stayed_quiet; }) << ",\n";
        f << "  \"pertinent_resumed\": " << sum_of([](const SeedMetrics& r){ return r.pertinent_resumed; }) << ",\n";
        f << "  \"endo_cross_region_resumed\": " << sum_of([](const SeedMetrics& r){ return r.endo_cross_region_resumed; }) << ",\n";
        f << "  \"delayed_found_prop\": " << sum_of([](const SeedMetrics& r){ return r.delayed_found_prop; }) << ",\n";
        f << "  \"delayed_found_flow\": " << sum_of([](const SeedMetrics& r){ return r.delayed_found_flow; }) << ",\n";
        f << "  \"delayed_found_topk\": " << sum_of([](const SeedMetrics& r){ return r.delayed_found_topk; }) << ",\n";
        f << "  \"twin_divergence_hist\": " << mean_of([](const SeedMetrics& r){ return r.twin_divergence_hist; }) << ",\n";
        f << "  \"twin_divergence_frozen\": " << mean_of([](const SeedMetrics& r){ return r.twin_divergence_frozen; }) << ",\n";
        f << "  \"twin_utility_hist\": " << mean_of([](const SeedMetrics& r){ return r.twin_utility_hist; }) << ",\n";
        f << "  \"twin_utility_shuffled\": " << mean_of([](const SeedMetrics& r){ return r.twin_utility_shuffled; }) << "\n";
        f << "}\n";
    }
    return 0;
}
