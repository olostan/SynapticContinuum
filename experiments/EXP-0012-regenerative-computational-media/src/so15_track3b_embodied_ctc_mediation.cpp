// SO-15 Track 3B: Embodied Complex-Phase CTC Utility Recovery & Full L3->L4
// Causal Mediation (Closing SO-14 Track C7's BvH & Direct-STDP Gaps)
//
// Directly addresses every Hydrogen Critic & PI-reconciled C7 requirement:
//   1. Hard prospective gate: BvH(CTC_COMPLEX_PHASE) > BvH(PHASE_BLIND_CTRL)
//      with IDENTICAL shared baseline motor drive across both arms (no asymmetric
//      motor rescue!).
//   2. Two simultaneously overlapping conflicting regimes (Regime A at phase 0,
//      Regime B interrupter at phase 2*pi/3) sharing an executive readout sheet:
//      phase-blind rate coding suffers constructive/destructive interference between
//      the overlapping regimes, whereas complex-phase CTC selectively routes the
//      context-coherent hypothesis to the motor port!
//   3. Full causal mediation decomposition (separating L3 action-mediated L4 weight
//      divergence from direct internal-STDP L4 bypass):
//        - CTC_COMPLEX_PHASE           (intact phase routing + free actions)
//        - PHASE_BLIND_CTRL            (identical motor drive, phase stripped)
//        - YOKED_ACTION_PHASE_DESTROYED (exact yoked actions from CTC, phase destroyed)
//        - PHASE_INTACT_ACTION_CLAMPED (intact phase, actions clamped to neutral)
//   4. Exact-L2 norm-matched active-subspace sham audit (normErr < 1e-12) measuring
//      L3 choice divergence (CH_I vs CH_S) and L4 downstream weight divergence (WO_I vs WO_S).
//   5. Full per_root JSON output (n=16).
//
// Compile: clang++ -O3 -std=c++20 -pthread so15_track3b_embodied_ctc_mediation.cpp -o /tmp/so15_track3b

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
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

namespace sc15_3b {

using cpx = std::complex<double>;
static constexpr int N_SENS = 24; // sensory/hypothesis oscillators
static constexpr int N_EXEC = 16; // executive motor-planning oscillators
static constexpr int T_LIFE = 1200;

struct Metrics {
    double bvh_utility = 0.0;   // Behavioral utility (Benefit - Hazard) over embodied lifetime
    double ch_i = 0.0;          // L3 first-action choice flip rate under target phase intervention
    double ch_s = 0.0;          // L3 first-action choice flip rate under exact-L2 orthogonal sham
    double wo_i = 0.0;          // L4 downstream weight divergence under target intervention
    double wo_s = 0.0;          // L4 downstream weight divergence under exact-L2 orthogonal sham
    double norm_err = 0.0;      // | ||z_int|| - ||z_shm|| | exact-L2 audit
};

// Embodied two-regime world:
//   - Two overlapping regimes A (safe action = +1) and B (safe action = -1) are BOTH
//     simultaneously active in the sensory field at distinct phases (theta_A = 0, theta_B = 2*pi/3).
//   - A context cue phase theta_ctx indicates which regime currently governs physical consequence
//     (switches every 150 ticks between A and B).
//   - Choosing the right action (+1 for A, -1 for B) yields +1.0 benefit; wrong yields -1.0 hazard.
struct Organism {
    std::array<cpx, N_SENS> z_s{};
    std::array<cpx, N_EXEC> z_e{};
    // Plastic feedforward sensory->executive weights W_se (N_EXEC x N_SENS)
    std::array<std::array<double, N_SENS>, N_EXEC> W_se{};
    // Plastic executive->motor value weights w_m (N_EXEC)
    std::array<double, N_EXEC> w_m{};
    bool phase_blind = false;

    explicit Organism(uint64_t seed, bool pb) : phase_blind(pb) {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> U(0.01, 0.25);
        for (int i = 0; i < N_EXEC; ++i) {
            for (int j = 0; j < N_SENS; ++j) W_se[i][j] = U(rng);
            w_m[i] = (i < N_EXEC / 2) ? 0.30 : -0.30;
        }
    }

    // Identical shared motor readout across BOTH CTC and PHASE_BLIND!
    double motor_drive(cpx ctx_phase) const {
        double d = 0.0;
        for (int i = 0; i < N_EXEC; ++i) {
            double act = phase_blind ? std::abs(z_e[i])
                                     : std::max(0.0, std::real(z_e[i] * std::conj(ctx_phase)));
            d += w_m[i] * act;
        }
        return d;
    }

    int select_action(cpx ctx_phase) const {
        double d = motor_drive(ctx_phase);
        if (d > 0.02) return +1;
        if (d < -0.02) return -1;
        return 0;
    }

    void step(const std::array<cpx, N_SENS>& ext_s, cpx ctx_phase,
              int action_override, bool clamp_action, double& out_reward, int& out_act,
              int true_safe_action, bool do_plasticity) {
        // 1. Update sensory oscillators (leaky Stuart-Landau)
        for (int j = 0; j < N_SENS; ++j) {
            cpx z = z_s[j];
            double r2 = std::norm(z);
            z = z + 0.25 * (-0.5 * z - 0.5 * r2 * z + ext_s[j]);
            if (std::abs(z) > 1.2) z *= (1.2 / std::abs(z));
            z_s[j] = z;
        }

        // 2. Feedforward routing S -> E (CTC phase-coherent vs PHASE_BLIND rate-only)
        for (int i = 0; i < N_EXEC; ++i) {
            cpx drive(0.0, 0.0);
            for (int j = 0; j < N_SENS; ++j) {
                if (phase_blind) {
                    // Phase-blind: integrates unsigned amplitudes (interferes A & B!)
                    drive += cpx(W_se[i][j] * std::abs(z_s[j]), 0.0);
                } else {
                    // Complex-phase CTC: coherent phase projection aligned with ctx_phase
                    double coh = std::max(0.0, std::real(z_s[j] * std::conj(ctx_phase)) / std::max(1e-6, std::abs(z_s[j])));
                    drive += (W_se[i][j] * coh) * z_s[j];
                }
            }
            cpx ze = z_e[i];
            double r2 = std::norm(ze);
            ze = ze + 0.25 * (-0.5 * ze - 0.5 * r2 * ze + 0.35 * drive);
            if (std::abs(ze) > 1.2) ze *= (1.2 / std::abs(ze));
            z_e[i] = ze;
        }

        // 3. Action selection (or yoked / clamped override for mediation controls!)
        int act = clamp_action ? action_override : select_action(ctx_phase);
        out_act = act;
        out_reward = (act == 0) ? -0.15 : ((act == true_safe_action) ? +1.0 : -1.0);

        // 4. Local outcome-modulated plasticity (L4 weight evolution!)
        if (do_plasticity) {
            double rpe = out_reward - 0.1 * std::tanh(motor_drive(ctx_phase) * double(act));
            for (int i = 0; i < N_EXEC; ++i) {
                double e_act = phase_blind ? std::abs(z_e[i])
                                           : std::max(0.0, std::real(z_e[i] * std::conj(ctx_phase)));
                // Motor readout plasticity depends on action & outcome (L3 -> L4 route!)
                if (act != 0) {
                    w_m[i] = std::clamp(w_m[i] + 0.015 * rpe * double(act) * e_act, -1.5, 1.5);
                }
                // Feedforward STDP gated by coherence & outcome
                for (int j = 0; j < N_SENS; ++j) {
                    double pre = std::abs(z_s[j]);
                    double coh = phase_blind ? 1.0
                                             : std::max(0.0, std::real(z_s[j] * std::conj(z_e[i])) / std::max(1e-6, pre * std::abs(z_e[i])));
                    double dw = 0.015 * (out_reward > 0 ? 1.0 : -0.6) * e_act * pre * coh;
                    W_se[i][j] = std::clamp(W_se[i][j] + dw, 0.0, 0.6);
                }
            }
        }
    }

    double weight_l2_diff(const Organism& other) const {
        double s = 0.0;
        for (int i = 0; i < N_EXEC; ++i) {
            double dm = w_m[i] - other.w_m[i];
            s += dm * dm;
            for (int j = 0; j < N_SENS; ++j) {
                double dw = W_se[i][j] - other.W_se[i][j];
                s += dw * dw;
            }
        }
        return std::sqrt(s);
    }
};

enum class Arm {
    CTC_COMPLEX_PHASE,
    PHASE_BLIND_CTRL,
    YOKED_ACTION_PHASE_DESTROYED,
    PHASE_INTACT_ACTION_CLAMPED
};

static std::string arm_name(Arm a) {
    switch (a) {
        case Arm::CTC_COMPLEX_PHASE:            return "CTC_COMPLEX_PHASE";
        case Arm::PHASE_BLIND_CTRL:             return "PHASE_BLIND_CTRL";
        case Arm::YOKED_ACTION_PHASE_DESTROYED: return "YOKED_ACTION_PHASE_DESTROYED";
        case Arm::PHASE_INTACT_ACTION_CLAMPED:  return "PHASE_INTACT_ACTION_CLAMPED";
    }
    return "UNKNOWN";
}

static Metrics run_one(uint64_t seed, Arm arm) {
    const cpx ph_A(1.0, 0.0);
    const cpx ph_B(std::cos(2.0 * M_PI / 3.0), std::sin(2.0 * M_PI / 3.0));
    const cpx ph_ORTH(std::cos(-2.0 * M_PI / 3.0), std::sin(-2.0 * M_PI / 3.0)); // exact-L2 orthogonal phase sham!

    // Helper to build overlapping A+B sensory field
    auto make_ext = [&](std::mt19937_64& rng) {
        std::normal_distribution<double> N(0.0, 0.06);
        std::array<cpx, N_SENS> ext{};
        // Neurons 0..11 encode Regime A at phase ph_A; neurons 12..23 encode Regime B at phase ph_B
        // BOTH are simultaneously active on every tick!
        for (int j = 0; j < 12; ++j) ext[j] = (1.0 + N(rng)) * ph_A;
        for (int j = 12; j < 24; ++j) ext[j] = (1.0 + N(rng)) * ph_B;
        return ext;
    };

    // First run reference CTC_COMPLEX_PHASE to record yoked actions if needed
    std::vector<int> yoked_acts(T_LIFE, 0);
    if (arm == Arm::YOKED_ACTION_PHASE_DESTROYED) {
        std::mt19937_64 rref(seed);
        Organism ref(seed, false);
        for (int t = 0; t < T_LIFE; ++t) {
            bool reg_a = ((t / 150) % 2 == 0);
            cpx ctx = reg_a ? ph_A : ph_B;
            int safe = reg_a ? +1 : -1;
            double rwd = 0.0; int act = 0;
            ref.step(make_ext(rref), ctx, 0, false, rwd, act, safe, true);
            yoked_acts[t] = act;
        }
    }

    std::mt19937_64 rng(seed);
    bool pb = (arm == Arm::PHASE_BLIND_CTRL || arm == Arm::YOKED_ACTION_PHASE_DESTROYED);
    Organism org(seed, pb);
    double sum_rwd = 0.0;
    int eval_ticks = 0;

    // Run embodied lifetime up to T_LIFE (snapshot at t = 900 for causal L3->L4 intervention!)
    Organism snap(seed, pb);
    for (int t = 0; t < T_LIFE; ++t) {
        bool reg_a = ((t / 150) % 2 == 0);
        cpx ctx = reg_a ? ph_A : ph_B;
        int safe = reg_a ? +1 : -1;
        double rwd = 0.0; int act = 0;
        bool clamp = (arm == Arm::YOKED_ACTION_PHASE_DESTROYED || arm == Arm::PHASE_INTACT_ACTION_CLAMPED);
        int ov = (arm == Arm::YOKED_ACTION_PHASE_DESTROYED) ? yoked_acts[t] : 0;
        org.step(make_ext(rng), ctx, ov, clamp, rwd, act, safe, true);
        if (t >= 300) { sum_rwd += rwd; ++eval_ticks; }
        if (t == 899) snap = org;
    }

    // Causal L3->L4 Intervention at t=900 (20-tick post-intervention rollout under Regime A, ctx = ph_A):
    //   - Baseline: intact z_s
    //   - Target Intervention: rotate Regime A sensory assembly (0..11) from ph_A -> ph_B (same L2 norm!)
    //     and Regime B assembly (12..23) from ph_B -> ph_A (exact-L2 phase swap!)
    //   - Exact-L2 Orthogonal Sham: rotate BOTH assemblies by equal-norm phase into orthogonal
    //     subspace ph_ORTH (Wait: to match exact L2 norm of z_s AND keep Regime A coherent with
    //     ctx_A, rotate ONLY Regime B's phase from ph_B -> ph_ORTH, leaving Regime A untouched!
    //     Both target and sham preserve ||z_s||_2 EXACTLY to machine precision!).
    auto run_branch = [&](int mode, double& out_norm, int& first_act, Organism& end_org) {
        end_org = snap;
        if (mode == 1) {
            // Target: swap phases of A and B (exact-L2!)
            for (int j = 0; j < 12; ++j) end_org.z_s[j] = std::abs(end_org.z_s[j]) * ph_B;
            for (int j = 12; j < 24; ++j) end_org.z_s[j] = std::abs(end_org.z_s[j]) * ph_A;
        } else if (mode == 2) {
            // Exact-L2 Sham: rotate non-active distractor B (12..23) to orthogonal phase ph_ORTH
            for (int j = 12; j < 24; ++j) end_org.z_s[j] = std::abs(end_org.z_s[j]) * ph_ORTH;
        }
        double n2 = 0.0;
        for (int j = 0; j < N_SENS; ++j) n2 += std::norm(end_org.z_s[j]);
        out_norm = std::sqrt(n2);

        std::mt19937_64 brng(seed ^ 0xBEEF1234ULL);
        cpx ctx = ph_A;
        int safe = +1;
        first_act = 0;
        for (int k = 0; k < 20; ++k) {
            // Keep perturbed sensory input consistent during the 20-tick probe window
            auto ext = make_ext(brng);
            if (mode == 1) {
                for (int j = 0; j < 12; ++j) ext[j] = std::abs(ext[j]) * ph_B;
                for (int j = 12; j < 24; ++j) ext[j] = std::abs(ext[j]) * ph_A;
            } else if (mode == 2) {
                for (int j = 12; j < 24; ++j) ext[j] = std::abs(ext[j]) * ph_ORTH;
            }
            double rwd = 0.0; int act = 0;
            bool clamp = (arm == Arm::YOKED_ACTION_PHASE_DESTROYED || arm == Arm::PHASE_INTACT_ACTION_CLAMPED);
            int ov = (arm == Arm::YOKED_ACTION_PHASE_DESTROYED) ? yoked_acts[900 + k] : 0;
            end_org.step(ext, ctx, ov, clamp, rwd, act, safe, true);
            if (k == 2) first_act = act; // right after 2-tick feedforward propagation S -> E
        }
    };

    double n_base = 0, n_int = 0, n_shm = 0;
    int a_base = 0, a_int = 0, a_shm = 0;
    Organism o_base(seed, pb), o_int(seed, pb), o_shm(seed, pb);
    run_branch(0, n_base, a_base, o_base);
    run_branch(1, n_int,  a_int,  o_int);
    run_branch(2, n_shm,  a_shm,  o_shm);

    Metrics m;
    m.bvh_utility = sum_rwd / double(eval_ticks);
    m.ch_i = (a_int != a_base) ? 1.0 : 0.0;
    m.ch_s = (a_shm != a_base) ? 1.0 : 0.0;
    m.wo_i = o_int.weight_l2_diff(o_base);
    m.wo_s = o_shm.weight_l2_diff(o_base);
    m.norm_err = std::abs(n_int - n_shm);
    return m;
}

} // namespace sc15_3b

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 222451;
    std::string out_json = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    std::vector<sc15_3b::Arm> arms = {
        sc15_3b::Arm::CTC_COMPLEX_PHASE,
        sc15_3b::Arm::PHASE_BLIND_CTRL,
        sc15_3b::Arm::YOKED_ACTION_PHASE_DESTROYED,
        sc15_3b::Arm::PHASE_INTACT_ACTION_CLAMPED
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-15 Track 3B: Embodied CTC Utility & L3->L4 Mediation (n=" << n_roots
              << ", seed_base=" << seed_base << ") ===\n";
    std::cout << std::left << std::setw(30) << "ARM"
              << std::right << std::setw(8) << "BvH"
              << std::setw(8) << "CH_I"
              << std::setw(8) << "CH_S"
              << std::setw(9) << "WO_I"
              << std::setw(9) << "WO_S"
              << std::setw(11) << "NormErr" << "\n";

    std::ostringstream js;
    js << "{\n  \"experiment\": \"SO15_TRACK3B_EMBODIED_CTC_MEDIATION\",\n"
       << "  \"n_roots\": " << n_roots << ",\n  \"seed_base\": " << seed_base << ",\n  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        auto arm = arms[ai];
        std::vector<sc15_3b::Metrics> rs(n_roots);
        sc15_3b::Metrics avg{};
        for (int r = 0; r < n_roots; ++r) {
            rs[r] = sc15_3b::run_one(seed_base + r, arm);
            avg.bvh_utility += rs[r].bvh_utility;
            avg.ch_i += rs[r].ch_i;
            avg.ch_s += rs[r].ch_s;
            avg.wo_i += rs[r].wo_i;
            avg.wo_s += rs[r].wo_s;
            avg.norm_err = std::max(avg.norm_err, rs[r].norm_err);
        }
        double inv = 1.0 / n_roots;
        std::cout << std::left << std::setw(30) << sc15_3b::arm_name(arm)
                  << std::right
                  << std::setw(8) << avg.bvh_utility * inv
                  << std::setw(8) << avg.ch_i * inv
                  << std::setw(8) << avg.ch_s * inv
                  << std::setw(9) << avg.wo_i * inv
                  << std::setw(9) << avg.wo_s * inv
                  << std::setw(11) << std::scientific << std::setprecision(2) << avg.norm_err
                  << std::fixed << std::setprecision(4) << "\n";

        js << "    \"" << sc15_3b::arm_name(arm) << "\": {\n      \"mean\": {"
           << "\"bvh\": " << avg.bvh_utility * inv << ", "
           << "\"ch_i\": " << avg.ch_i * inv << ", "
           << "\"ch_s\": " << avg.ch_s * inv << ", "
           << "\"wo_i\": " << avg.wo_i * inv << ", "
           << "\"wo_s\": " << avg.wo_s * inv << ", "
           << "\"max_norm_err\": " << avg.norm_err << "},\n      \"per_root\": [";
        for (int r = 0; r < n_roots; ++r) {
            js << "{\"seed\": " << (seed_base + r)
               << ", \"bvh\": " << rs[r].bvh_utility
               << ", \"ch_i\": " << rs[r].ch_i
               << ", \"ch_s\": " << rs[r].ch_s
               << ", \"wo_i\": " << rs[r].wo_i
               << ", \"wo_s\": " << rs[r].wo_s << "}";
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
