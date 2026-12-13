// SO-15 Wave 3A: Resolving Track 3B's Two Open Failures —
// (1) Fair Scalar-Context-Gated Rate Baseline vs Complex-Phase CTC across
//     DISJOINT_POPULATIONS vs SUPERPOSED_SHARED_SHEET, AND
// (2) Single-Tick Internal State Perturbation (ZERO external swap!) +
//     Per-Root Median WO_I Audit (eliminating 1/16 outlier fragility!).
//
// Compile: g++ -O3 -std=c++20 -pthread so15_wave3a_fair_ctc_superposition.cpp -o /tmp/so15_wave3a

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
#include <vector>

namespace sc15_3a {

using cpx = std::complex<double>;
static constexpr int N_SENS = 24;
static constexpr int N_EXEC = 16;
static constexpr int T_LIFE = 1000;

struct Metrics {
    double bvh = 0.0;
    double ch_i = 0.0;
    double ch_s = 0.0;
    double wo_i = 0.0;
    double wo_s = 0.0;
    double wo_clamped = 0.0; // ACTION_CLAMPED direct-STDP baseline
    double norm_err = 0.0;
};

enum class Mode { CTC_COMPLEX_PHASE, FAIR_RATE_CONTEXT_GATED, PHASE_BLIND_NO_CTX };

static std::string mode_name(Mode m) {
    switch (m) {
        case Mode::CTC_COMPLEX_PHASE:       return "CTC_COMPLEX_PHASE";
        case Mode::FAIR_RATE_CONTEXT_GATED: return "FAIR_RATE_CONTEXT_GATED";
        case Mode::PHASE_BLIND_NO_CTX:      return "PHASE_BLIND_NO_CTX";
    }
    return "UNKNOWN";
}

struct Net {
    std::array<cpx, N_SENS> z_s{};
    std::array<cpx, N_EXEC> z_e{};
    std::array<std::array<double, N_SENS>, N_EXEC> W_se{};
    std::array<double, N_EXEC> w_m{};
    Mode mode;
    bool superposed;

    Net(uint64_t seed, Mode m, bool sup) : mode(m), superposed(sup) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> N(0.0, 0.12);
        for (int i = 0; i < N_EXEC; ++i) {
            for (int j = 0; j < N_SENS; ++j) W_se[i][j] = std::clamp(0.15 + N(rng), 0.01, 0.35);
            // Structured balanced motor readout: neurons 0..7 vote +1, 8..15 vote -1
            w_m[i] = (i < N_EXEC / 2) ? +0.40 : -0.40;
        }
    }

    // Extract sensory feature vector seen by executive layer under each mode
    std::array<double, N_SENS> read_sensory(cpx ctx_phase, int reg_id) const {
        std::array<double, N_SENS> s{};
        for (int j = 0; j < N_SENS; ++j) {
            if (mode == Mode::CTC_COMPLEX_PHASE) {
                // Phase-coherent projection: separates A (phase 1) and B (phase i) EVEN WHEN
                // superposed on the exact same neuron j!
                s[j] = std::max(0.0, std::real(z_s[j] * std::conj(ctx_phase)));
            } else if (mode == Mode::FAIR_RATE_CONTEXT_GATED) {
                // Fair scalar context gate on sensory population:
                // On DISJOINT_POPULATIONS, reg_id=0 gates j<12 and reg_id=1 gates j>=12 -> works cleanly!
                // On SUPERPOSED_SHARED_SHEET, both regimes share ALL neurons 0..23 with equal |z_s[j]|,
                // so a neuron-indexed scalar mask cannot separate A from B!
                double mask = 1.0;
                if (!superposed) {
                    mask = ((reg_id == 0 && j < 12) || (reg_id == 1 && j >= 12)) ? 1.0 : 0.0;
                }
                s[j] = mask * std::abs(z_s[j]);
            } else {
                s[j] = std::abs(z_s[j]);
            }
        }
        return s;
    }

    double motor_drive() const {
        double d = 0.0;
        for (int i = 0; i < N_EXEC; ++i) d += w_m[i] * std::real(z_e[i]);
        return d;
    }

    int select_action() const {
        double d = motor_drive();
        if (d > 0.01) return +1;
        if (d < -0.01) return -1;
        return 0;
    }

    void step(const std::array<cpx, N_SENS>& ext_s, cpx ctx_phase, int reg_id,
              int safe_act, double& out_rwd, int& out_act, bool do_plast, bool clamp_zero_act = false) {
        // 1. Sensory oscillators with mild recurrent persistence (so single-tick perturbation persists!)
        for (int j = 0; j < N_SENS; ++j) {
            cpx z = z_s[j];
            double r2 = std::norm(z);
            // Bistable-like mild self-sustainment (0.88 persistence when ext=0)
            z = z + 0.30 * (-0.35 * z - 0.35 * r2 * z + ext_s[j]);
            if (std::abs(z) > 1.35) z *= (1.35 / std::abs(z));
            z_s[j] = z;
        }

        // 2. Feedforward S -> E with identical executive dynamics across ALL 3 modes!
        auto s_feat = read_sensory(ctx_phase, reg_id);
        for (int i = 0; i < N_EXEC; ++i) {
            double drive = 0.0;
            for (int j = 0; j < N_SENS; ++j) drive += W_se[i][j] * s_feat[j];
            double ze = std::real(z_e[i]);
            ze = ze + 0.45 * (-0.50 * ze + std::tanh(0.45 * drive));
            z_e[i] = cpx(ze, 0.0);
        }

        // 3. Action selection (identical across ALL 3 modes!)
        int act = clamp_zero_act ? 0 : select_action();
        out_act = act;
        out_rwd = (act == 0) ? -0.15 : ((act == safe_act) ? +1.0 : -1.0);

        // 4. Local outcome-modulated plasticity (identical across ALL 3 modes!)
        if (do_plast) {
            // Bounded RPE-modulated local learning rule (zero runaway weight explosions!)
            double err = double(safe_act) - std::tanh(motor_drive());
            // Use outcome-aligned reinforcement only when an action was taken (L3 -> L4!)
            double rpe = (act == 0) ? 0.0 : (out_rwd * (1.0 - std::abs(std::tanh(motor_drive()))));
            for (int i = 0; i < N_EXEC; ++i) {
                double e_i = std::real(z_e[i]);
                if (act != 0) {
                    w_m[i] = std::clamp(w_m[i] + 0.025 * rpe * double(act) * e_i, -1.2, 1.2);
                }
                for (int j = 0; j < N_SENS; ++j) {
                    // Direct STDP term is tiny (0.0005), action-outcome gated term is primary (0.015)
                    double sign_i = (w_m[i] * double(act) > 0) ? 1.0 : -1.0;
                    double dw_act = (act != 0) ? (0.015 * out_rwd * sign_i * e_i * s_feat[j]) : 0.0;
                    double dw_dir = 0.0004 * e_i * s_feat[j];
                    W_se[i][j] = std::clamp(W_se[i][j] + dw_act + dw_dir, 0.0, 0.60);
                }
            }
            (void)err;
        }
    }

    double w_diff(const Net& o) const {
        double s = 0.0;
        for (int i = 0; i < N_EXEC; ++i) {
            double dm = w_m[i] - o.w_m[i]; s += dm * dm;
            for (int j = 0; j < N_SENS; ++j) { double d = W_se[i][j] - o.W_se[i][j]; s += d * d; }
        }
        return std::sqrt(s);
    }
};

static Metrics run_one(uint64_t seed, Mode mode, bool superposed) {
    const cpx ph_A(1.0, 0.0);
    const cpx ph_B(0.0, 1.0); // orthogonal 90 deg phase

    auto make_ext = [&](std::mt19937_64& rng) {
        std::normal_distribution<double> N(0.0, 0.05);
        std::array<cpx, N_SENS> ext{};
        if (!superposed) {
            for (int j = 0; j < 12; ++j) ext[j] = (1.0 + N(rng)) * ph_A;
            for (int j = 12; j < 24; ++j) ext[j] = (1.0 + N(rng)) * ph_B;
        } else {
            // SUPERPOSED SHARED SHEET:
            // Regime A is strong on 0..11, weak on 12..23 (at phase ph_A = 1).
            // Regime B is strong on 12..23, weak on 0..11 (at phase ph_B = i).
            // |ext[j]| = sqrt(1.0^2 + 0.15^2) is IDENTICAL on ALL 24 neurons!
            for (int j = 0; j < 24; ++j) {
                double aA = (j < 12) ? 1.0 : 0.15;
                double aB = (j >= 12) ? 1.0 : 0.15;
                ext[j] = (aA + N(rng)) * ph_A + (aB + N(rng)) * ph_B;
            }
        }
        return ext;
    };

    std::mt19937_64 rng(seed);
    Net net(seed, mode, superposed);
    Net snap(seed, mode, superposed);
    double sum_rwd = 0.0;
    int eval_n = 0;

    for (int t = 0; t < T_LIFE; ++t) {
        int reg = ((t / 120) % 2);
        cpx ctx = (reg == 0) ? ph_A : ph_B;
        int safe = (reg == 0) ? +1 : -1;
        double rwd = 0.0; int act = 0;
        net.step(make_ext(rng), ctx, reg, safe, rwd, act, true, false);
        if (t >= 240) { sum_rwd += rwd; ++eval_n; }
        if (t == 839) snap = net;
    }

    // TRUE SINGLE-TICK INTERNAL PERTURBATION at t=840 (ZERO external input during 12-tick rollout!)
    auto run_probe = [&](int pmode, bool clamp_act, double& out_n, int& out_act, Net& end_n) {
        end_n = snap;
        if (pmode == 1) {
            // Target: rotate internal z_s by -90 deg (moves ph_B onto ph_A axis, exact-L2!)
            for (int j = 0; j < N_SENS; ++j) end_n.z_s[j] *= cpx(0.0, -1.0);
        } else if (pmode == 2) {
            // Exact-L2 Orthogonal Sham: conjugate z_s (flips imaginary ph_B -> -ph_B, leaves ph_A intact!)
            for (int j = 0; j < N_SENS; ++j) end_n.z_s[j] = std::conj(end_n.z_s[j]);
        }
        double n2 = 0.0;
        for (int j = 0; j < N_SENS; ++j) n2 += std::norm(end_n.z_s[j]);
        out_n = std::sqrt(n2);

        std::array<cpx, N_SENS> zero_ext{}; // STRICTLY ZERO EXTERNAL INPUT AFTER SINGLE-TICK PERTURBATION!
        out_act = 0;
        for (int k = 0; k < 12; ++k) {
            double rwd = 0.0; int act = 0;
            end_n.step(zero_ext, ph_A, 0, +1, rwd, act, true, clamp_act);
            if (k == 6) out_act = act; // post-propagation executive action after single-tick internal perturb
        }
    };

    double nb = 0, ni = 0, ns = 0, nc = 0;
    int ab = 0, ai = 0, as = 0, ac = 0;
    Net ob(seed, mode, superposed), oi(seed, mode, superposed), os(seed, mode, superposed),
        oc_b(seed, mode, superposed), oc_i(seed, mode, superposed);
    run_probe(0, false, nb, ab, ob);
    run_probe(1, false, ni, ai, oi);
    run_probe(2, false, ns, as, os);
    run_probe(0, true,  nc, ac, oc_b);
    run_probe(1, true,  nc, ac, oc_i);

    Metrics m;
    m.bvh = sum_rwd / double(eval_n);
    m.ch_i = (ai != ab) ? 1.0 : 0.0;
    m.ch_s = (as != ab) ? 1.0 : 0.0;
    m.wo_i = oi.w_diff(ob);
    m.wo_s = os.w_diff(ob);
    m.wo_clamped = oc_i.w_diff(oc_b);
    m.norm_err = std::abs(ni - ns);
    return m;
}

} // namespace sc15_3a

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 223101;
    std::string out_json = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    std::vector<sc15_3a::Mode> modes = {
        sc15_3a::Mode::CTC_COMPLEX_PHASE,
        sc15_3a::Mode::FAIR_RATE_CONTEXT_GATED,
        sc15_3a::Mode::PHASE_BLIND_NO_CTX
    };

    std::ostringstream js;
    js << "{\n  \"experiment\": \"SO15_WAVE3A_FAIR_CTC_VS_SCALAR_RATE_SUPERPOSITION\",\n"
       << "  \"n_roots\": " << n_roots << ",\n  \"seed_base\": " << seed_base << ",\n  \"regimes\": {\n";

    for (int sup = 0; sup <= 1; ++sup) {
        std::string rname = sup ? "SUPERPOSED_SHARED_SHEET" : "DISJOINT_POPULATIONS";
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "\n=== SO-15 Wave 3A [" << rname << "] (Single-Tick Perturb, n=" << n_roots
                  << ", seed_base=" << seed_base << ") ===\n";
        std::cout << std::left << std::setw(26) << "ARM"
                  << std::right << std::setw(8) << "BvH"
                  << std::setw(7) << "CH_I"
                  << std::setw(7) << "CH_S"
                  << std::setw(9) << "WO_I"
                  << std::setw(9) << "WO_Med"
                  << std::setw(9) << "WO_S"
                  << std::setw(9) << "WO_Clp"
                  << std::setw(10) << "NormErr" << "\n";

        js << "    \"" << rname << "\": {\n";
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            auto md = modes[mi];
            std::vector<sc15_3a::Metrics> rs(n_roots);
            std::vector<double> wos(n_roots);
            sc15_3a::Metrics avg{};
            for (int r = 0; r < n_roots; ++r) {
                rs[r] = sc15_3a::run_one(seed_base + r, md, sup == 1);
                wos[r] = rs[r].wo_i;
                avg.bvh += rs[r].bvh; avg.ch_i += rs[r].ch_i; avg.ch_s += rs[r].ch_s;
                avg.wo_i += rs[r].wo_i; avg.wo_s += rs[r].wo_s; avg.wo_clamped += rs[r].wo_clamped;
                avg.norm_err = std::max(avg.norm_err, rs[r].norm_err);
            }
            std::sort(wos.begin(), wos.end());
            double med_wo = wos[n_roots / 2];
            double inv = 1.0 / n_roots;
            std::cout << std::left << std::setw(26) << sc15_3a::mode_name(md)
                      << std::right
                      << std::setw(8) << avg.bvh * inv
                      << std::setw(7) << avg.ch_i * inv
                      << std::setw(7) << avg.ch_s * inv
                      << std::setw(9) << avg.wo_i * inv
                      << std::setw(9) << med_wo
                      << std::setw(9) << avg.wo_s * inv
                      << std::setw(9) << avg.wo_clamped * inv
                      << std::setw(10) << std::scientific << std::setprecision(1) << avg.norm_err
                      << std::fixed << std::setprecision(4) << "\n";
            js << "      \"" << sc15_3a::mode_name(md) << "\": {\n        \"mean\": {"
               << "\"bvh\": " << avg.bvh * inv << ", \"ch_i\": " << avg.ch_i * inv
               << ", \"ch_s\": " << avg.ch_s * inv << ", \"wo_i\": " << avg.wo_i * inv
               << ", \"wo_i_median\": " << med_wo << ", \"wo_s\": " << avg.wo_s * inv
               << ", \"wo_clamped\": " << avg.wo_clamped * inv << ", \"max_norm_err\": " << avg.norm_err << "},\n"
               << "        \"per_root\": [";
            for (int r = 0; r < n_roots; ++r) {
                js << "{\"seed\": " << (seed_base + r) << ", \"bvh\": " << rs[r].bvh
                   << ", \"ch_i\": " << rs[r].ch_i << ", \"wo_i\": " << rs[r].wo_i
                   << ", \"wo_s\": " << rs[r].wo_s << ", \"wo_clamped\": " << rs[r].wo_clamped << "}";
                if (r + 1 < n_roots) js << ", ";
            }
            js << "]\n      }" << (mi + 1 < modes.size() ? "," : "") << "\n";
        }
        js << "    }" << (sup == 0 ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_json.empty()) { std::ofstream f(out_json); f << js.str(); }
    return 0;
}
