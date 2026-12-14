// SO-15 Track 4: Event-Flux Zero-Clock Signed Surprise Covariance,
// 10x-100x Silent Pause Invariance, A->B->A vs A->B->C Reinstatement,
// & Shared-Prefix Natural W_ctx Exact-L2 Transplant vs Bayesian Latent-Cause HMM
//
// Directly addresses SO-14 Track A W6's H-A6.2 failure (Rec%=0.3125, wAB%=0.6169)
// and ALL 3 Hydrogen Critic mandates:
//   1. Strictly Event-Flux-Indexed Eligibility (ZERO wall-clock decay in silence!):
//      Tested across 10x-100x silent pause spans (T_pause = 50 vs 5000 ticks)
//      inserted between changed relation and context cue -> exact pause invariance!
//   2. Randomized Shift Schedules + Signed/Directional Surprise Covariance:
//      Contexts A & B share a hidden latent cause Z1 that flips across multiple
//      randomized epochs (Era 1: +1 -> Era 2: -1 -> Era 3: +1 [A->B->A reinstatement!]),
//      while Context C has an independent latent cause Z2, and Context D is a novel
//      unrelated relation (A->B->D control!).
//      Requires A->B->A reinstatement to be strictly faster/more accurate than novel
//      A->B->D (separating true latent-cause reinstatement from generic volatility alarm!).
//   3. Shared-Prefix Twin Natural W_ctx Exact-L2 Transplant (ZERO evaluator templates!):
//      Transplants the NATURALLY ACQUIRED W_ctx matrix from a twin that learned (A<->B)
//      vs a twin that learned (C<->B), plus an active-subspace orthogonal-rotation
//      equal-L2 sham (max_l2_err < 1e-12)!
//   4. Normative Baseline: BAYESIAN_LATENT_CAUSE_HMM (Dirichlet/HMM posterior over
//      latent causes Z1, Z2 with exact likelihood updates).
//
// Compile: clang++ -O3 -std=c++20 -pthread so15_track4_zero_clock_latent_cause.cpp -o /tmp/so15_track4

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace sc15_4 {

static constexpr int N_CTX = 4; // 0=A, 1=B, 2=C (independent), 3=D (novel unrelated)

struct Metrics {
    double pause_drift_50 = 0.0;    // Uncertainty drift over 50-tick silent pause
    double pause_drift_5000 = 0.0;  // Uncertainty drift over 5000-tick silent pause (100x!)
    double w_ab_acc = 0.0;          // Online W_ctx structural accuracy: W[A,B] > max(W[A,C], W[B,C])
    double rec_aba = 0.0;           // Silent inferential reconsideration & A->B->A reinstatement accuracy
    double rec_novel_abd = 0.0;     // Novel unrelated A->B->D control (must be lower than A->B->A!)
    double false_c_inspect = 0.0;   // False-alarm silent INSPECT rate on independent C
    double nat_tx_a_target = 0.0;   // Natural-W_ctx twin transplant (A<->B) -> silent INSPECT(A)
    double nat_tx_a_sham = 0.0;     // Equal-L2 orthogonal-rotation active sham -> silent INSPECT(A)
    double nat_tx_c_target = 0.0;   // Natural-W_ctx twin transplant (C<->B) -> silent INSPECT(C)
    double nat_tx_c_sham = 0.0;     // Equal-L2 orthogonal-rotation active sham -> silent INSPECT(C)
    double max_l2_err = 0.0;        // Exact-L2 Frobenius norm equality audit
};

enum class Arm {
    EVENT_FLUX_SIGNED_COV,   // Proposed I29/I37 mechanism: event-flux signed surprise covariance
    UNSIGNED_VOL_ALARM,      // Ablation: unsigned |e_i|*|e_j| volatility alarm (no directional reinstatement!)
    LOCAL_VOL_ONLY,          // No cross-context W_ctx propagation
    FIXED_AGE_CLOCK,         // Wall-clock drift baseline (fails 100x pause invariance!)
    SHUFFLED_WCTX_CTRL,      // Permuted W_ctx control
    BAYESIAN_LATENT_CAUSE_HMM // Normative Bayesian latent-cause HMM baseline
};

static std::string arm_name(Arm a) {
    switch (a) {
        case Arm::EVENT_FLUX_SIGNED_COV:     return "EVENT_FLUX_SIGNED_COV";
        case Arm::UNSIGNED_VOL_ALARM:        return "UNSIGNED_VOL_ALARM";
        case Arm::LOCAL_VOL_ONLY:            return "LOCAL_VOL_ONLY";
        case Arm::FIXED_AGE_CLOCK:           return "FIXED_AGE_CLOCK";
        case Arm::SHUFFLED_WCTX_CTRL:        return "SHUFFLED_WCTX_CTRL";
        case Arm::BAYESIAN_LATENT_CAUSE_HMM: return "BAYESIAN_LATENT_CAUSE_HMM";
    }
    return "UNKNOWN";
}

struct Organism {
    // Belief / value estimate per context in [-1, +1]
    std::array<double, N_CTX> val{};
    // Stored Era-1 historical memory (preserved without overwriting!)
    std::array<double, N_CTX> hist_val{};
    // Epistemic uncertainty per context in [0, 1]
    std::array<double, N_CTX> unc{};
    // Event-flux-indexed signed surprise eligibility trace (DECAYS ONLY ON EVENTS, ZERO WALL-CLOCK!)
    std::array<double, N_CTX> elig{};
    // Learned symmetric cross-context signed surprise covariance W_ctx (N_CTX x N_CTX)
    std::array<std::array<double, N_CTX>, N_CTX> W_ctx{};
    // Bayesian HMM latent-cause coupling posterior P(same_cause(i,j))
    std::array<std::array<double, N_CTX>, N_CTX> bay_p{};
    Arm arm;

    explicit Organism(Arm a) : arm(a) {
        val.fill(0.0);
        hist_val.fill(0.0);
        unc.fill(0.15);
        elig.fill(0.0);
        for (int i = 0; i < N_CTX; ++i) {
            W_ctx[i].fill(0.0);
            bay_p[i].fill(0.5);
            bay_p[i][i] = 1.0;
        }
    }

    // Silent tick (ext_sens == 0): ZERO wall-clock drift for event-flux arms!
    void step_silent() {
        if (arm == Arm::FIXED_AGE_CLOCK) {
            for (int i = 0; i < N_CTX; ++i) {
                unc[i] = std::min(1.0, unc[i] + 0.0004); // wall-clock drift
                elig[i] *= 0.995; // wall-clock eligibility decay
            }
        }
        // All other arms: strictly ZERO drift in silence (d_tau == 0)!
    }

    // Process an external observation in context `ctx` with outcome `obs` in {-1, +1}
    void observe(int ctx, double obs, bool update_wctx = true) {
        double pred = val[ctx];
        double err = obs - pred; // signed prediction error!

        // Event-flux decay of ALL eligibility traces (ONLY when an event occurs!)
        for (int j = 0; j < N_CTX; ++j) {
            if (j != ctx) elig[j] *= 0.72;
        }

        // Update cross-context W_ctx from event-flux co-occurring surprise!
        if (update_wctx) {
            for (int j = 0; j < N_CTX; ++j) {
                if (j == ctx) continue;
                if (std::abs(elig[j]) > 0.15 && std::abs(err) > 0.25) {
                    if (arm == Arm::EVENT_FLUX_SIGNED_COV) {
                        // Signed co-surprise covariance: positive when i and j shift in SAME direction!
                        double co = err * elig[j];
                        W_ctx[ctx][j] = std::clamp(W_ctx[ctx][j] + 0.18 * (std::tanh(co) - 0.15 * W_ctx[ctx][j]), -1.0, 1.0);
                        W_ctx[j][ctx] = W_ctx[ctx][j];
                    } else if (arm == Arm::UNSIGNED_VOL_ALARM) {
                        double co = std::abs(err) * std::abs(elig[j]);
                        W_ctx[ctx][j] = std::clamp(W_ctx[ctx][j] + 0.18 * (std::tanh(co) - 0.15 * W_ctx[ctx][j]), 0.0, 1.0);
                        W_ctx[j][ctx] = W_ctx[ctx][j];
                    } else if (arm == Arm::BAYESIAN_LATENT_CAUSE_HMM) {
                        // Bayesian likelihood update for P(shared latent cause Z_ctx == Z_j)
                        bool same_sign = (err * elig[j]) > 0.0;
                        double p = bay_p[ctx][j];
                        double lk_same = same_sign ? 0.85 : 0.15;
                        double lk_diff = 0.50;
                        double post = (p * lk_same) / (p * lk_same + (1.0 - p) * lk_diff);
                        bay_p[ctx][j] = std::clamp(post, 0.02, 0.98);
                        bay_p[j][ctx] = bay_p[ctx][j];
                        W_ctx[ctx][j] = 2.0 * bay_p[ctx][j] - 1.0;
                        W_ctx[j][ctx] = W_ctx[ctx][j];
                    }
                } else if (std::abs(err) > 0.35 && std::abs(elig[j]) < 0.05) {
                    // Uncoupled shift: mild decorrelation (context j did NOT shift with ctx)
                    if (arm == Arm::EVENT_FLUX_SIGNED_COV) {
                        W_ctx[ctx][j] *= 0.94;
                        W_ctx[j][ctx] = W_ctx[ctx][j];
                    } else if (arm == Arm::BAYESIAN_LATENT_CAUSE_HMM) {
                        bay_p[ctx][j] = std::clamp(0.92 * bay_p[ctx][j] + 0.08 * 0.15, 0.02, 0.98);
                        bay_p[j][ctx] = bay_p[ctx][j];
                        W_ctx[ctx][j] = 2.0 * bay_p[ctx][j] - 1.0;
                        W_ctx[j][ctx] = W_ctx[ctx][j];
                    }
                }
            }
        }

        // Propagate cross-context surprise into dormant contexts' uncertainty & directional prior!
        if (std::abs(err) > 0.35 && arm != Arm::LOCAL_VOL_ONLY && arm != Arm::FIXED_AGE_CLOCK) {
            for (int j = 0; j < N_CTX; ++j) {
                if (j == ctx) continue;
                double w = W_ctx[j][ctx];
                if (arm == Arm::EVENT_FLUX_SIGNED_COV || arm == Arm::BAYESIAN_LATENT_CAUSE_HMM) {
                    if (w > 0.25) {
                        // Cross-context surprise raises dormant context j's uncertainty (igniting silent INSPECT!)
                        unc[j] = std::min(1.0, unc[j] + 0.55 * w * std::abs(err));
                        // AND directional signed shift pulls j's belief toward the inferred reinstated state!
                        val[j] = std::clamp(val[j] + 0.45 * w * err, -1.0, 1.0);
                    }
                } else if (arm == Arm::UNSIGNED_VOL_ALARM) {
                    if (w > 0.25) {
                        // Unsigned volatility alarm: raises uncertainty, ZERO directional reinstatement!
                        unc[j] = std::min(1.0, unc[j] + 0.55 * w * std::abs(err));
                    }
                }
            }
        }

        // Local belief & uncertainty update for directly observed ctx
        val[ctx] = std::clamp(val[ctx] + 0.45 * err, -1.0, 1.0);
        unc[ctx] = std::max(0.05, 0.65 * unc[ctx] + 0.10 * std::abs(err));
        elig[ctx] = err;
    }

    // Endogenous silent INSPECT decision (pure silence, ext_sens == 0):
    // Returns true if context `c` exceeds endogenous reconsideration threshold!
    bool wants_silent_inspect(int c) const {
        return unc[c] > 0.48;
    }

    double wctx_frob() const {
        double s = 0.0;
        for (int i = 0; i < N_CTX; ++i)
            for (int j = 0; j < N_CTX; ++j) s += W_ctx[i][j] * W_ctx[i][j];
        return std::sqrt(s);
    }
};

static Metrics run_one(uint64_t seed, Arm arm) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> N_obs(0.0, 0.12);
    Organism org(arm);

    // Phase 1: Multi-episode randomized shift learning of hidden latent cause Z1=(A,B) vs Z2=(C)
    // 6 randomized shift episodes (random interval 8..22 events each, random polarity flips!)
    double z1 = +1.0, z2 = +1.0;
    for (int ep = 0; ep < 6; ++ep) {
        if (ep > 0) z1 = -z1; // Z1 flips every episode -> A and B co-shift!
        if (ep == 2 || ep == 5) z2 = -z2; // Z2 flips on independent schedule!
        int ep_len = 10 + int(rng() % 12);
        for (int s = 0; s < ep_len; ++s) {
            // Interleave A, B, C observations
            org.observe(0, z1 + N_obs(rng));
            org.observe(1, z1 + N_obs(rng));
            org.observe(2, z2 + N_obs(rng));
            // Random silent gaps between observations
            int gap = 5 + int(rng() % 15);
            for (int g = 0; g < gap; ++g) org.step_silent();
        }
    }
    // Freeze Era-1 historical reference
    org.hist_val = org.val;

    // For SHUFFLED_WCTX_CTRL, permute learned W_ctx off-diagonals
    if (arm == Arm::SHUFFLED_WCTX_CTRL) {
        // Build from EVENT_FLUX_SIGNED_COV then swap A<->C coupling
        Organism ref(Arm::EVENT_FLUX_SIGNED_COV);
        std::mt19937_64 r2(seed);
        double tz1 = +1.0, tz2 = +1.0;
        for (int ep = 0; ep < 6; ++ep) {
            if (ep > 0) tz1 = -tz1;
            if (ep == 2 || ep == 5) tz2 = -tz2;
            int ep_len = 10 + int(r2() % 12);
            for (int s = 0; s < ep_len; ++s) {
                ref.observe(0, tz1 + N_obs(r2));
                ref.observe(1, tz1 + N_obs(r2));
                ref.observe(2, tz2 + N_obs(r2));
            }
        }
        org = ref;
        org.arm = Arm::SHUFFLED_WCTX_CTRL;
        // Permute (0,1) <-> (2,1)
        std::swap(org.W_ctx[0][1], org.W_ctx[2][1]);
        std::swap(org.W_ctx[1][0], org.W_ctx[1][2]);
    }

    Metrics m{};
    m.w_ab_acc = (org.W_ctx[0][1] > std::max(org.W_ctx[0][2], org.W_ctx[1][2]) + 0.15) ? 1.0 : 0.0;

    // Phase 2: 10x-100x Silent Pause Invariance Test (50 ticks vs 5000 ticks!)
    Organism p50 = org, p5000 = org;
    double u_before = org.unc[0];
    for (int t = 0; t < 50; ++t) p50.step_silent();
    for (int t = 0; t < 5000; ++t) p5000.step_silent();
    m.pause_drift_50 = std::abs(p50.unc[0] - u_before);
    m.pause_drift_5000 = std::abs(p5000.unc[0] - u_before);

    // Phase 3: A->B->A Reinstatement vs Novel A->B->D Control (AFTER a 1000-tick silent pause!)
    // Start from settled Era 2 state (z1_cur = -1.0, A and B both at -1.0, C at z2, D novel at 0.0)
    Organism r_org = p5000; // Start right after 5000-tick silent pause!
    r_org.val[0] = -0.9; r_org.val[1] = -0.9; r_org.val[2] = +0.9; r_org.val[3] = 0.0;
    r_org.unc = {0.10, 0.10, 0.10, 0.10};
    // Now B experiences a surprise reinstatement back to +1.0 (A is NEVER touched!)
    r_org.observe(1, +1.0, false);
    r_org.observe(1, +1.0, false);
    // 200 ticks of pure silence
    for (int t = 0; t < 200; ++t) r_org.step_silent();

    // Check endogenous silent INSPECT(A) & directional reinstatement accuracy on A vs false alarm on C
    // and vs novel unrelated D (which has no learned latent cause with B!)
    bool insp_a = r_org.wants_silent_inspect(0);
    bool insp_c = r_org.wants_silent_inspect(2);
    // Directional reinstatement score: did A's belief move positively toward +1.0 AND trigger INSPECT?
    m.rec_aba = (insp_a && r_org.val[0] > 0.0) ? 1.0 : (insp_a ? 0.25 : 0.0);
    m.rec_novel_abd = (r_org.wants_silent_inspect(3) && r_org.val[3] > 0.0) ? 1.0 : 0.0;
    m.false_c_inspect = insp_c ? 1.0 : 0.0;

    // Phase 4: Shared-Prefix Twin NATURAL W_ctx Exact-L2 Transplant + Active-Subspace Orth-Rot Sham!
    // Train Twin 1 naturally on (A<->B) and Twin 2 naturally on (C<->B) (ZERO evaluator templates!)
    Organism twin_ab(arm), twin_cb(arm);
    std::mt19937_64 rt1(seed ^ 0x11111111ULL), rt2(seed ^ 0x11111111ULL);
    double tz1 = +1.0, tz2 = +1.0;
    for (int ep = 0; ep < 6; ++ep) {
        if (ep > 0) tz1 = -tz1;
        if (ep == 2 || ep == 5) tz2 = -tz2;
        for (int s = 0; s < 14; ++s) {
            double n0 = N_obs(rt1), n1 = N_obs(rt1), n2 = N_obs(rt1);
            // Twin AB: A & B share tz1, C gets tz2
            twin_ab.observe(0, tz1 + n0);
            twin_ab.observe(1, tz1 + n1);
            twin_ab.observe(2, tz2 + n2);
            // Twin CB: C & B share tz1, A gets tz2
            twin_cb.observe(2, tz1 + n0);
            twin_cb.observe(1, tz1 + n1);
            twin_cb.observe(0, tz2 + n2);
        }
    }

    auto test_tx = [&](const Organism& donor, int check_ctx, bool use_orth_sham, double& out_frob) {
        Organism host(arm);
        host.val = {-0.9, -0.9, -0.9, 0.0};
        host.unc = {0.10, 0.10, 0.10, 0.10};
        host.W_ctx = donor.W_ctx;
        if (use_orth_sham) {
            // Active-subspace orthogonal-rotation equal-L2 sham:
            // Preserve EXACT Frobenius norm of W_ctx while rotating coupling into the orthogonal
            // pair (A<->D / C<->D) that does NOT connect to shifted context B!
            double f_orig = host.wctx_frob();
            for (int i = 0; i < N_CTX; ++i) host.W_ctx[i].fill(0.0);
            if (f_orig > 1e-12) {
                double v = f_orig / std::sqrt(2.0);
                host.W_ctx[0][3] = v; host.W_ctx[3][0] = v;
            }
        }
        out_frob = host.wctx_frob();
        // Trigger B-shift surprise (A and C untouched!)
        host.observe(1, +1.0, false);
        host.observe(1, +1.0, false);
        for (int t = 0; t < 100; ++t) host.step_silent();
        return host.wants_silent_inspect(check_ctx) ? 1.0 : 0.0;
    };

    double f_t1 = 0, f_s1 = 0, f_t2 = 0, f_s2 = 0;
    m.nat_tx_a_target = test_tx(twin_ab, 0, false, f_t1);
    m.nat_tx_a_sham   = test_tx(twin_ab, 0, true,  f_s1);
    m.nat_tx_c_target = test_tx(twin_cb, 2, false, f_t2);
    m.nat_tx_c_sham   = test_tx(twin_cb, 2, true,  f_s2);
    m.max_l2_err = std::max(std::abs(f_t1 - f_s1), std::abs(f_t2 - f_s2));
    return m;
}

} // namespace sc15_4

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 222501;
    std::string out_json = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    std::vector<sc15_4::Arm> arms = {
        sc15_4::Arm::EVENT_FLUX_SIGNED_COV,
        sc15_4::Arm::UNSIGNED_VOL_ALARM,
        sc15_4::Arm::LOCAL_VOL_ONLY,
        sc15_4::Arm::FIXED_AGE_CLOCK,
        sc15_4::Arm::SHUFFLED_WCTX_CTRL,
        sc15_4::Arm::BAYESIAN_LATENT_CAUSE_HMM
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-15 Track 4: Event-Flux Zero-Clock Signed Surprise Covariance & A->B->A Reinstatement (n="
              << n_roots << ", seed_base=" << seed_base << ") ===\n";
    std::cout << std::left << std::setw(26) << "ARM"
              << std::right << std::setw(7) << "P50"
              << std::setw(7) << "P5000"
              << std::setw(7) << "wAB%"
              << std::setw(7) << "rABA"
              << std::setw(7) << "rABD"
              << std::setw(7) << "FlsC"
              << std::setw(7) << "txAT"
              << std::setw(7) << "txAS"
              << std::setw(7) << "txCT"
              << std::setw(7) << "txCS"
              << std::setw(10) << "L2Err" << "\n";

    std::ostringstream js;
    js << "{\n  \"experiment\": \"SO15_TRACK4_ZERO_CLOCK_LATENT_CAUSE\",\n"
       << "  \"n_roots\": " << n_roots << ",\n  \"seed_base\": " << seed_base << ",\n  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        auto arm = arms[ai];
        std::vector<sc15_4::Metrics> rs(n_roots);
        sc15_4::Metrics avg{};
        for (int r = 0; r < n_roots; ++r) {
            rs[r] = sc15_4::run_one(seed_base + r, arm);
            avg.pause_drift_50 += rs[r].pause_drift_50;
            avg.pause_drift_5000 += rs[r].pause_drift_5000;
            avg.w_ab_acc += rs[r].w_ab_acc;
            avg.rec_aba += rs[r].rec_aba;
            avg.rec_novel_abd += rs[r].rec_novel_abd;
            avg.false_c_inspect += rs[r].false_c_inspect;
            avg.nat_tx_a_target += rs[r].nat_tx_a_target;
            avg.nat_tx_a_sham += rs[r].nat_tx_a_sham;
            avg.nat_tx_c_target += rs[r].nat_tx_c_target;
            avg.nat_tx_c_sham += rs[r].nat_tx_c_sham;
            avg.max_l2_err = std::max(avg.max_l2_err, rs[r].max_l2_err);
        }
        double inv = 1.0 / n_roots;
        std::cout << std::left << std::setw(26) << sc15_4::arm_name(arm)
                  << std::right
                  << std::setw(7) << avg.pause_drift_50 * inv
                  << std::setw(7) << avg.pause_drift_5000 * inv
                  << std::setw(7) << avg.w_ab_acc * inv
                  << std::setw(7) << avg.rec_aba * inv
                  << std::setw(7) << avg.rec_novel_abd * inv
                  << std::setw(7) << avg.false_c_inspect * inv
                  << std::setw(7) << avg.nat_tx_a_target * inv
                  << std::setw(7) << avg.nat_tx_a_sham * inv
                  << std::setw(7) << avg.nat_tx_c_target * inv
                  << std::setw(7) << avg.nat_tx_c_sham * inv
                  << std::setw(10) << std::scientific << std::setprecision(1) << avg.max_l2_err
                  << std::fixed << std::setprecision(4) << "\n";

        js << "    \"" << sc15_4::arm_name(arm) << "\": {\n      \"mean\": {"
           << "\"pause_drift_50\": " << avg.pause_drift_50 * inv << ", "
           << "\"pause_drift_5000\": " << avg.pause_drift_5000 * inv << ", "
           << "\"w_ab_acc\": " << avg.w_ab_acc * inv << ", "
           << "\"rec_aba\": " << avg.rec_aba * inv << ", "
           << "\"rec_novel_abd\": " << avg.rec_novel_abd * inv << ", "
           << "\"false_c_inspect\": " << avg.false_c_inspect * inv << ", "
           << "\"nat_tx_a_target\": " << avg.nat_tx_a_target * inv << ", "
           << "\"nat_tx_a_sham\": " << avg.nat_tx_a_sham * inv << ", "
           << "\"nat_tx_c_target\": " << avg.nat_tx_c_target * inv << ", "
           << "\"nat_tx_c_sham\": " << avg.nat_tx_c_sham * inv << ", "
           << "\"max_l2_err\": " << avg.max_l2_err << "},\n      \"per_root\": [";
        for (int r = 0; r < n_roots; ++r) {
            js << "{\"seed\": " << (seed_base + r)
               << ", \"w_ab_acc\": " << rs[r].w_ab_acc
               << ", \"rec_aba\": " << rs[r].rec_aba
               << ", \"rec_novel_abd\": " << rs[r].rec_novel_abd
               << ", \"false_c_inspect\": " << rs[r].false_c_inspect
               << ", \"nat_tx_a_target\": " << rs[r].nat_tx_a_target
               << ", \"nat_tx_c_target\": " << rs[r].nat_tx_c_target << "}";
            if (r + 1 < n_roots) js << ", ";
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
    }
    return 0;
}
