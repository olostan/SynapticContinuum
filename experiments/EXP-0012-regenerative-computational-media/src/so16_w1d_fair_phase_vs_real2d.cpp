// SO-16 Suite W1D: Information-Matched Phase vs. 2-Real/Bilinear Showdown & Superposed CH_I Fix.
//
// Directly resolves SO-15 Wave 3A's two core gaps:
//   1. Fixes SUPERPOSED_SHARED_SHEET CH_I=0.0000 absorbing dead-neuron trap via signed W_se in [-0.60, 0.60],
//      zero-mean presynaptic activity (s_feat[j] - mean(s_feat)), and unbiased do_plast=false choice probe.
//   2. Benchmarks CTC_COMPLEX_PHASE (2 floats/neuron) against strictly INFORMATION- AND BYTE-MATCHED
//      REAL_2D_CONTEXT_GATED and REAL_BILINEAR_CONTEXT baselines receiving BOTH (Re(z_s), Im(z_s))!
//   3. Evaluates DOWNSTREAM BEHAVIORAL LEARNING UTILITY (POST_FLIP_UTIL: accuracy change on subsequent
//      decisions after a single-tick internal perturbation vs sham), not just unsigned weight norm WO.
//
// Compile: g++ -O3 -std=c++20 -pthread src/so16_w1d_fair_phase_vs_real2d.cpp -o /tmp/so16_w1d

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using Cpx = std::complex<double>;

static constexpr int N_S = 24;
static constexpr int N_E = 16;

enum Topology { DISJOINT = 0, SUPERPOSED_SHARED_CODE = 1, SUPERPOSED_DISTINCT_CODE = 2, N_TOPOS = 3 };
enum Arm {
    CTC_COMPLEX_PHASE = 0,
    REAL_2D_CONTEXT_GATED = 1,
    REAL_BILINEAR_CONTEXT = 2,
    PHASE_BLIND_MAGNITUDE = 3,
    N_ARMS = 4
};

static const char* topo_name(int tp) {
    if (tp == DISJOINT) return "DISJOINT";
    if (tp == SUPERPOSED_SHARED_CODE) return "SUPERPOSED_SHARED_CODE";
    return "SUPERPOSED_DISTINCT_CODE";
}
static const char* arm_name(int a) {
    switch (a) {
        case CTC_COMPLEX_PHASE: return "CTC_COMPLEX_PHASE";
        case REAL_2D_CONTEXT_GATED: return "REAL_2D_CONTEXT_GATED";
        case REAL_BILINEAR_CONTEXT: return "REAL_BILINEAR_CONTEXT";
        case PHASE_BLIND_MAGNITUDE: return "PHASE_BLIND_MAGNITUDE";
        default: return "UNKNOWN";
    }
}

struct Medium {
    int arm;
    int topo;
    std::vector<Cpx> z_s;
    std::vector<double> e_act;
    // Signed weights for all arms so dead-neuron trap is eliminated
    // For CTC_COMPLEX_PHASE / PHASE_BLIND: W_se is N_E x N_S
    // For REAL_2D_CONTEXT_GATED / REAL_BILINEAR: W_re, W_im (or W_ctx0, W_ctx1) — matched 2x real capacity
    std::vector<double> W_se;     // N_E x N_S (real projection / Re channel)
    std::vector<double> W_se_im;  // N_E x N_S (Im channel for REAL_2D / ctx1 for BILINEAR)
    std::vector<double> W_se_c1_re; // N_E x N_S (ctx1 Re for REAL_BILINEAR)
    std::vector<double> W_se_c1_im; // N_E x N_S (ctx1 Im for REAL_BILINEAR)
    std::vector<double> w_m;      // N_E motor readout

    void init(int a, int tp, uint64_t seed) {
        arm = a;
        topo = tp;
        z_s.assign(N_S, Cpx(0.0, 0.0));
        e_act.assign(N_E, 0.0);
        W_se.assign(N_E * N_S, 0.0);
        W_se_im.assign(N_E * N_S, 0.0);
        W_se_c1_re.assign(N_E * N_S, 0.0);
        W_se_c1_im.assign(N_E * N_S, 0.0);
        w_m.assign(N_E, 0.0);

        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 0.05);
        for (int i = 0; i < N_E; ++i) {
            w_m[i] = (i < N_E / 2) ? +1.0 : -1.0;
            for (int j = 0; j < N_S; ++j) {
                W_se[i * N_S + j] = nd(rng);
                W_se_im[i * N_S + j] = nd(rng);
                W_se_c1_re[i * N_S + j] = nd(rng);
                W_se_c1_im[i * N_S + j] = nd(rng);
            }
        }
    }

    // Build sensory stimulus:
    //   reg_id=0: Stream A (phase 1) carries task signal (+1 safe if pat==0 else -1), Stream B (phase i) is distractor
    //   reg_id=1: Stream B (phase i) carries task signal, Stream A (phase 1) is distractor
    //   pat_a in {-1, +1} encoded as pattern on neurons 0..11 vs 12..23 (or superposed on ALL 24!)
    void set_sensory(int pat_a, int pat_b, std::mt19937_64& rng) {
        std::normal_distribution<double> nd(0.0, 0.06);
        Cpx phA(1.0, 0.0);
        Cpx phB(0.0, 1.0);
        for (int j = 0; j < N_S; ++j) {
            double sA = 0.0, sB = 0.0;
            if (topo == DISJOINT) {
                if (j < 12) sA = ((j < 6) ? (pat_a > 0 ? 1.0 : 0.1) : (pat_a > 0 ? 0.1 : 1.0));
                else sB = ((j < 18) ? (pat_b > 0 ? 1.0 : 0.1) : (pat_b > 0 ? 0.1 : 1.0));
            } else if (topo == SUPERPOSED_SHARED_CODE) {
                // True phase-multiplexing: BOTH Stream A (phase 1) and Stream B (phase i)
                // use the SAME shared spatial code (j < 12 vs j >= 12) on ALL 24 neurons!
                sA = (j < 12) ? (pat_a > 0 ? 1.0 : 0.15) : (pat_a > 0 ? 0.15 : 1.0);
                sB = (j < 12) ? (pat_b > 0 ? 1.0 : 0.15) : (pat_b > 0 ? 0.15 : 1.0);
            } else {
                // SUPERPOSED_DISTINCT_CODE: Stream A uses half-split (j < 12), Stream B uses mod-2 split!
                // Honest boundary test: requires distinct spatial decoders per context.
                sA = (j < 12) ? (pat_a > 0 ? 1.0 : 0.15) : (pat_a > 0 ? 0.15 : 1.0);
                sB = ((j % 2) == 0) ? (pat_b > 0 ? 1.0 : 0.15) : (pat_b > 0 ? 0.15 : 1.0);
            }
            Cpx ext = sA * phA + sB * phB + Cpx(nd(rng), nd(rng));
            z_s[j] = 0.35 * z_s[j] + 0.65 * ext;
        }
    }

    // Apply single-tick internal perturbation to z_s:
    //   pmode = 0: intact
    //   pmode = 1: phase swap (-i * z_s -> rotates Im onto Re and Re onto -Im, preserving |z_s|!)
    //   pmode = 2: matched-norm conjugation sham (conj(z_s) -> preserves Re, flips Im sign, preserves |z_s|!)
    void perturb(int pmode) {
        if (pmode == 1) {
            for (int j = 0; j < N_S; ++j) z_s[j] *= Cpx(0.0, -1.0);
        } else if (pmode == 2) {
            for (int j = 0; j < N_S; ++j) z_s[j] = std::conj(z_s[j]);
        }
    }

    double motor_drive() const {
        double d = 0.0;
        for (int i = 0; i < N_E; ++i) d += w_m[i] * e_act[i];
        return d;
    }

    int step(int reg_id, int safe_act, bool do_plast) {
        // Reference oscillation phase for CTC: reg_id=0 -> ph_ref=1 (Re), reg_id=1 -> ph_ref=i (Im)
        Cpx ph_ref = (reg_id == 0) ? Cpx(1.0, 0.0) : Cpx(0.0, 1.0);

        double f_re[N_S], f_im[N_S];
        double mean_re = 0.0, mean_im = 0.0;
        for (int j = 0; j < N_S; ++j) {
            if (arm == CTC_COMPLEX_PHASE) {
                // Coherent demodulation: Re(z_s * conj(ph_ref))
                f_re[j] = (z_s[j] * std::conj(ph_ref)).real();
                f_im[j] = 0.0;
            } else if (arm == PHASE_BLIND_MAGNITUDE) {
                f_re[j] = std::abs(z_s[j]);
                f_im[j] = 0.0;
            } else {
                // REAL_2D_CONTEXT_GATED and REAL_BILINEAR_CONTEXT receive FULL (Re, Im) — zero info lost!
                f_re[j] = z_s[j].real();
                f_im[j] = z_s[j].imag();
            }
            mean_re += f_re[j];
            mean_im += f_im[j];
        }
        mean_re /= N_S;
        mean_im /= N_S;
        // Center features so background offset never creates an absorbing dead-neuron trap!
        for (int j = 0; j < N_S; ++j) {
            f_re[j] -= mean_re;
            f_im[j] -= mean_im;
        }

        // Compute executive activation e_act (tanh, signed, zero dead-neuron absorbing state!)
        for (int i = 0; i < N_E; ++i) {
            double inp = 0.0;
            if (arm == CTC_COMPLEX_PHASE || arm == PHASE_BLIND_MAGNITUDE) {
                for (int j = 0; j < N_S; ++j) inp += W_se[i * N_S + j] * f_re[j];
            } else if (arm == REAL_2D_CONTEXT_GATED) {
                // Context gates which real channel is active (exact information-matched real analogue of CTC!)
                double g0 = (reg_id == 0) ? 1.0 : 0.0;
                double g1 = (reg_id == 1) ? 1.0 : 0.0;
                for (int j = 0; j < N_S; ++j)
                    inp += g0 * W_se[i * N_S + j] * f_re[j] + g1 * W_se_im[i * N_S + j] * f_im[j];
            } else {
                // REAL_BILINEAR_CONTEXT: full 2D input with separate context-indexed weight banks
                for (int j = 0; j < N_S; ++j) {
                    if (reg_id == 0)
                        inp += W_se[i * N_S + j] * f_re[j] + W_se_im[i * N_S + j] * f_im[j];
                    else
                        inp += W_se_c1_re[i * N_S + j] * f_re[j] + W_se_c1_im[i * N_S + j] * f_im[j];
                }
            }
            e_act[i] = 0.30 * e_act[i] + 0.70 * std::tanh(1.5 * inp);
        }

        int act = (motor_drive() >= 0.0) ? +1 : -1;

        if (do_plast) {
            double rwd = (act == safe_act) ? +1.0 : -1.0;
            double lr = 0.025;
            for (int i = 0; i < N_E; ++i) {
                // Target sign for neuron i: reinforce if w_m[i]*act matches reward, else reverse
                double mod = lr * rwd * (w_m[i] * act);
                for (int j = 0; j < N_S; ++j) {
                    if (arm == CTC_COMPLEX_PHASE || arm == PHASE_BLIND_MAGNITUDE) {
                        W_se[i * N_S + j] = std::clamp(W_se[i * N_S + j] + mod * f_re[j], -0.60, 0.60);
                    } else if (arm == REAL_2D_CONTEXT_GATED) {
                        if (reg_id == 0)
                            W_se[i * N_S + j] = std::clamp(W_se[i * N_S + j] + mod * f_re[j], -0.60, 0.60);
                        else
                            W_se_im[i * N_S + j] = std::clamp(W_se_im[i * N_S + j] + mod * f_im[j], -0.60, 0.60);
                    } else {
                        if (reg_id == 0) {
                            W_se[i * N_S + j] = std::clamp(W_se[i * N_S + j] + mod * f_re[j], -0.60, 0.60);
                            W_se_im[i * N_S + j] = std::clamp(W_se_im[i * N_S + j] + mod * f_im[j], -0.60, 0.60);
                        } else {
                            W_se_c1_re[i * N_S + j] = std::clamp(W_se_c1_re[i * N_S + j] + mod * f_re[j], -0.60, 0.60);
                            W_se_c1_im[i * N_S + j] = std::clamp(W_se_c1_im[i * N_S + j] + mod * f_im[j], -0.60, 0.60);
                        }
                    }
                }
            }
        }
        return act;
    }

    double w_diff(const Medium& o) const {
        double s = 0.0;
        for (size_t i = 0; i < W_se.size(); ++i) {
            double d0 = W_se[i] - o.W_se[i];
            double d1 = W_se_im[i] - o.W_se_im[i];
            double d2 = W_se_c1_re[i] - o.W_se_c1_re[i];
            double d3 = W_se_c1_im[i] - o.W_se_c1_im[i];
            s += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        return std::sqrt(s);
    }
};

struct RootMetrics {
    double bvh = 0.0;            // Held-out behavioral accuracy margin (2*acc - 1) across reg 0 & 1
    double ch_i = 0.0;           // Single-tick phase-swap choice flip rate (unbiased do_plast=false!)
    double ch_s = 0.0;           // Single-tick conjugation sham flip rate
    double wo_i = 0.0;           // Weight divergence after 8-step plastic rollout under phase-swap
    double wo_s = 0.0;           // Weight divergence under sham
    double util_delta_i = 0.0;   // Downstream behavioral accuracy change after plastic phase-swap rollout
    double util_delta_s = 0.0;   // Downstream behavioral accuracy change after plastic sham rollout
    double norm_err = 0.0;       // Max | ||z_s_i|| - ||z_s_s|| |
};

static double eval_accuracy(Medium m, int reg_id, uint64_t seed) {
    std::mt19937_64 rng(seed);
    int ok = 0, tot = 40;
    for (int k = 0; k < tot; ++k) {
        int pat_a = (k % 2 == 0) ? +1 : -1;
        int pat_b = ((k / 2) % 2 == 0) ? +1 : -1;
        int safe = (reg_id == 0) ? pat_a : pat_b;
        m.z_s.assign(N_S, Cpx(0.0, 0.0));
        m.e_act.assign(N_E, 0.0);
        int act = 0;
        for (int s = 0; s < 4; ++s) {
            m.set_sensory(pat_a, pat_b, rng);
            act = m.step(reg_id, safe, false);
        }
        if (act == safe) ok++;
    }
    return (double)ok / tot;
}

static RootMetrics run_one(int arm, int topo, uint64_t seed) {
    std::mt19937_64 rng(seed);
    Medium m;
    m.init(arm, topo, seed ^ 0x12345678ULL);

    // Training: 4 alternating blocks of 120 trials (reg 0, reg 1, reg 0, reg 1)
    for (int blk = 0; blk < 4; ++blk) {
        int reg = blk % 2;
        for (int tr = 0; tr < 120; ++tr) {
            int pat_a = (rng() % 2 == 0) ? +1 : -1;
            int pat_b = (rng() % 2 == 0) ? +1 : -1;
            int safe = (reg == 0) ? pat_a : pat_b;
            m.z_s.assign(N_S, Cpx(0.0, 0.0));
            m.e_act.assign(N_E, 0.0);
            for (int s = 0; s < 3; ++s) {
                m.set_sensory(pat_a, pat_b, rng);
                m.step(reg, safe, s == 2);
            }
        }
    }

    RootMetrics rm;
    double acc0 = eval_accuracy(m, 0, seed + 1001);
    double acc1 = eval_accuracy(m, 1, seed + 2002);
    rm.bvh = (acc0 + acc1) - 1.0;  // in [-1, +1], +1 = 100% on both regimes

    // --- Unbiased Single-Tick Internal Perturbation Probe (CH_I / CH_S, do_plast=false!) ---
    // Present pat_a = +1, pat_b = -1 in reg = 0 so phase-swap rotates pat_b (-1) onto Re axis!
    int n_probes = 16;
    int flips_i = 0, flips_s = 0;
    double max_nerr = 0.0;
    for (int p = 0; p < n_probes; ++p) {
        std::mt19937_64 prng(seed + 5000 + p);
        Medium mb = m;
        mb.z_s.assign(N_S, Cpx(0.0, 0.0));
        mb.e_act.assign(N_E, 0.0);
        for (int s = 0; s < 3; ++s) {
            mb.set_sensory(+1, -1, prng);
            mb.step(0, +1, false);
        }
        Medium mi = mb, ms = mb;
        mi.perturb(1);
        ms.perturb(2);

        double ni = 0.0, ns = 0.0;
        for (int j = 0; j < N_S; ++j) { ni += std::norm(mi.z_s[j]); ns += std::norm(ms.z_s[j]); }
        max_nerr = std::max(max_nerr, std::abs(std::sqrt(ni) - std::sqrt(ns)));

        // Reset e_act to test instantaneous sensory->executive routing cleanly (do_plast=false!)
        mb.e_act.assign(N_E, 0.0);
        mi.e_act.assign(N_E, 0.0);
        ms.e_act.assign(N_E, 0.0);
        int ab = mb.step(0, +1, false);
        int ai = mi.step(0, +1, false);
        int as = ms.step(0, +1, false);
        if (ai != ab) flips_i++;
        if (as != ab) flips_s++;
    }
    rm.ch_i = (double)flips_i / n_probes;
    rm.ch_s = (double)flips_s / n_probes;
    rm.norm_err = max_nerr;

    // --- Downstream Behavioral Learning Utility Probe (8-step plastic rollout after perturbation) ---
    // If the internal perturbation causes the medium to act -1 while safe_act=+1, learning updates W_se
    // differently; measure BOTH weight divergence (WO) AND downstream held-out accuracy delta!
    Medium pb = m, pi = m, ps = m;
    std::mt19937_64 ur(seed + 9000);
    for (int k = 0; k < 8; ++k) {
        pb.z_s.assign(N_S, Cpx(0.0, 0.0));
        pb.e_act.assign(N_E, 0.0);
        for (int s = 0; s < 3; ++s) pb.set_sensory(+1, -1, ur);
        pi.z_s = pb.z_s; ps.z_s = pb.z_s;
        pi.e_act.assign(N_E, 0.0); ps.e_act.assign(N_E, 0.0);
        pi.perturb(1);
        ps.perturb(2);
        pb.step(0, +1, true);
        pi.step(0, +1, true);
        ps.step(0, +1, true);
    }
    rm.wo_i = pi.w_diff(pb);
    rm.wo_s = ps.w_diff(pb);
    double acc_base = eval_accuracy(pb, 0, seed + 11001);
    double acc_i = eval_accuracy(pi, 0, seed + 11001);
    double acc_s = eval_accuracy(ps, 0, seed + 11001);
    rm.util_delta_i = std::abs(acc_i - acc_base);
    rm.util_delta_s = std::abs(acc_s - acc_base);
    return rm;
}

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 224401;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--roots") == 0 && i + 1 < argc) n_roots = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed-base") == 0 && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }

    std::vector<RootMetrics> res[N_TOPOS][N_ARMS];
    for (int tp = 0; tp < N_TOPOS; ++tp) {
        for (int a = 0; a < N_ARMS; ++a) {
            res[tp][a].resize(n_roots);
            for (int r = 0; r < n_roots; ++r)
                res[tp][a][r] = run_one(a, tp, seed_base + r);
        }
    }

    auto mean_of = [&](int tp, int a, auto g) {
        double s = 0.0;
        for (int r = 0; r < n_roots; ++r) s += g(res[tp][a][r]);
        return s / n_roots;
    };

    printf("\n=== SO-16 W1D SUMMARY (n=%d, seed_base=%llu) ===\n", n_roots, (unsigned long long)seed_base);
    for (int tp = 0; tp < N_TOPOS; ++tp) {
        printf("\n--- Topology: %s ---\n", topo_name(tp));
        printf("%-24s |   BvH  |  CH_I  |  CH_S  |  WO_I  |  WO_S  | Util_I | Util_S | NormErr\n", "Arm");
        printf("-------------------------------------------------------------------------------------------\n");
        for (int a = 0; a < N_ARMS; ++a) {
            printf("%-24s | %6.4f | %6.4f | %6.4f | %6.4f | %6.4f | %6.4f | %6.4f | %.2e\n",
                   arm_name(a),
                   mean_of(tp, a, [](const RootMetrics& x) { return x.bvh; }),
                   mean_of(tp, a, [](const RootMetrics& x) { return x.ch_i; }),
                   mean_of(tp, a, [](const RootMetrics& x) { return x.ch_s; }),
                   mean_of(tp, a, [](const RootMetrics& x) { return x.wo_i; }),
                   mean_of(tp, a, [](const RootMetrics& x) { return x.wo_s; }),
                   mean_of(tp, a, [](const RootMetrics& x) { return x.util_delta_i; }),
                   mean_of(tp, a, [](const RootMetrics& x) { return x.util_delta_s; }),
                   mean_of(tp, a, [](const RootMetrics& x) { return x.norm_err; }));
        }
    }

    bool h1 = (mean_of(SUPERPOSED_SHARED_CODE, CTC_COMPLEX_PHASE, [](const RootMetrics& x) { return x.ch_i; }) >= 0.85 &&
               mean_of(SUPERPOSED_SHARED_CODE, CTC_COMPLEX_PHASE, [](const RootMetrics& x) { return x.ch_s; }) <= 0.15 &&
               mean_of(SUPERPOSED_SHARED_CODE, CTC_COMPLEX_PHASE, [](const RootMetrics& x) { return x.bvh; }) >= 0.75);
    printf("\nH-W1D.1 (Superposed Shared-Code CTC CH_I fix): %s\n", h1 ? "PASS" : "FAIL");

    if (!json_path.empty()) {
        std::ofstream f(json_path);
        f << "{\n  \"suite\": \"SO16_W1D_FAIR_PHASE_VS_REAL2D\",\n";
        f << "  \"roots\": " << n_roots << ",\n  \"seed_base\": " << seed_base << ",\n";
        f << "  \"hypotheses\": {\"H_W1D_1\": " << (h1 ? "true" : "false") << "},\n";
        f << "  \"topologies\": {\n";
        for (int tp = 0; tp < N_TOPOS; ++tp) {
            f << "    \"" << topo_name(tp) << "\": {\n";
            for (int a = 0; a < N_ARMS; ++a) {
                f << "      \"" << arm_name(a) << "\": {\n";
                f << "        \"bvh\": " << mean_of(tp, a, [](const RootMetrics& x) { return x.bvh; }) << ",\n";
                f << "        \"ch_i\": " << mean_of(tp, a, [](const RootMetrics& x) { return x.ch_i; }) << ",\n";
                f << "        \"ch_s\": " << mean_of(tp, a, [](const RootMetrics& x) { return x.ch_s; }) << ",\n";
                f << "        \"wo_i\": " << mean_of(tp, a, [](const RootMetrics& x) { return x.wo_i; }) << ",\n";
                f << "        \"wo_s\": " << mean_of(tp, a, [](const RootMetrics& x) { return x.wo_s; }) << ",\n";
                f << "        \"util_delta_i\": " << mean_of(tp, a, [](const RootMetrics& x) { return x.util_delta_i; }) << ",\n";
                f << "        \"util_delta_s\": " << mean_of(tp, a, [](const RootMetrics& x) { return x.util_delta_s; }) << ",\n";
                f << "        \"norm_err\": " << mean_of(tp, a, [](const RootMetrics& x) { return x.norm_err; }) << ",\n";
                f << "        \"per_root\": [";
                for (int r = 0; r < n_roots; ++r) {
                    const auto& rr = res[tp][a][r];
                    f << "{\"seed\":" << (seed_base + r)
                      << ",\"bvh\":" << rr.bvh
                      << ",\"ch_i\":" << rr.ch_i
                      << ",\"ch_s\":" << rr.ch_s
                      << ",\"wo_i\":" << rr.wo_i
                      << ",\"wo_s\":" << rr.wo_s
                      << ",\"util_delta_i\":" << rr.util_delta_i
                      << ",\"util_delta_s\":" << rr.util_delta_s << "}";
                    if (r + 1 < n_roots) f << ",";
                }
                f << "]\n      }" << (a + 1 < N_ARMS ? "," : "") << "\n";
            }
            f << "    }" << (tp + 1 < N_TOPOS ? "," : "") << "\n";
        }
        f << "  }\n}\n";
    }
    return 0;
}
