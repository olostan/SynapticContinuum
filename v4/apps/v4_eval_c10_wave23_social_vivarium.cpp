#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

// Campaign 10 Wave 23: Autonomous Zero-External-Stimulus Social Vivarium (m5 Apple Silicon)
// Question: If we turn OFF the external world completely, and let 12 individuals with DISJOINT
// childhood knowledge (Group A knows Weather law v1->u1; Group B knows Tide law v2->u2;
// plus 2 adversarial liars!) sit in a silent vivarium querying ONLY each other:
//   1) Can they spontaneously synthesize cross-domain knowledge no individual had at t=0?
//   2) WITHOUT periodic external world grounding (PURE_ZERO_WORLD), do they stay accurate or
//      drift into echo-chamber / adversarial hallucination?
//   3) Compare 4 vivarium regimes:
//        - ISOLATED_SILENCE          (no social interaction, zero external world)
//        - UNGROUNDED_GOSSIP_VIV     (zero external world, unquarantined social talk -> echo/poison test!)
//        - QUARANTINED_ZERO_WORLD    (zero external world during vivarium, pre-seeded home-domain self-consistency check!)
//        - SPARSE_ANCHORED_VIVARIUM  (95% pure social silence + 5% rare external reality checks -> I50 grounding!)

namespace {

constexpr int D = 64;
constexpr int N_IND = 12;   // 5 Group A (Domain 0), 5 Group B (Domain 1), 2 Adversaries (poison both!)
constexpr int N_HONEST = 10;
constexpr int N_TICKS = 120;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t u64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double u01() { return static_cast<double>(u64() & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL); }
    double normal() {
        double u1 = std::max(1e-12, u01()), u2 = u01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

double dot(const double* a, const double* b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
void normalize(double* a) {
    double r = std::sqrt(dot(a, a));
    if (r > 1e-12) for (int i = 0; i < D; ++i) a[i] /= r;
}
void random_orthonormal(Rng& rng, int k, std::vector<std::vector<double>>& B) {
    B.assign(k, std::vector<double>(D, 0.0));
    for (int i = 0; i < k; ++i) {
        for (int d = 0; d < D; ++d) B[i][d] = rng.normal();
        for (int j = 0; j < i; ++j) {
            double c = dot(B[i].data(), B[j].data());
            for (int d = 0; d < D; ++d) B[i][d] -= c * B[j][d];
        }
        normalize(B[i].data());
    }
}

struct Indiv {
    int home = 0; // 0=Weather, 1=Tide, -1=Adversary
    double u[2][D]{};          // Learned effect vectors for Domain 0 and Domain 1
    double trust[N_IND]{};     // Peer trust (tested via cross-check on own home domain OR sparse world!)
    double conj_vec[D]{};      // Synthesized conjunctive vector u0 + u1 (emergent when BOTH domains are known!)
    bool has_both = false;
};

struct VivRes {
    double home_retain = 0.0;      // Retention of own childhood domain (detects echo-chamber corruption!)
    double foreign_acquired = 0.0; // Acquisition of the OTHER group's domain with zero/sparse external input!
    double conj_synth_cos = 0.0;   // Emergent synthesis of combined (u0 + u1) law that NO individual started with!
    double consensus_var = 0.0;    // Cross-individual agreement (1 - pairwise cos)
    double adv_ask_frac = 0.0;     // Fraction of social inquiries wasted on adversaries
};

} // namespace

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave23_social_vivarium.json";
    constexpr int N_SEEDS = 32;
    VivRes R[4]{};

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        Rng rng(23000ULL + static_cast<uint64_t>(seed) * 191ULL);
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 6, B);
        // True Domain 0 effect = B[0], True Domain 1 effect = B[1]
        // True Conjunctive Synthesis = unit(B[0] + B[1])
        double u_conj[D]{};
        for (int d = 0; d < D; ++d) u_conj[d] = B[0][d] + B[1][d];
        normalize(u_conj);

        for (int mode = 0; mode < 4; ++mode) {
            Indiv ind[N_IND]{};
            for (int i = 0; i < N_IND; ++i) {
                if (i < 5) {
                    ind[i].home = 0;
                    for (int d = 0; d < D; ++d) ind[i].u[0][d] = B[0][d] + 0.12 * rng.normal() / 8.0;
                    normalize(ind[i].u[0]);
                } else if (i < 10) {
                    ind[i].home = 1;
                    for (int d = 0; d < D; ++d) ind[i].u[1][d] = B[1][d] + 0.12 * rng.normal() / 8.0;
                    normalize(ind[i].u[1]);
                } else {
                    ind[i].home = -1; // Adversary poisons BOTH domains!
                    for (int d = 0; d < D; ++d) {
                        ind[i].u[0][d] = -B[0][d];
                        ind[i].u[1][d] = -B[1][d];
                    }
                }
            }

            int adv_asks = 0, tot_asks = 0;
            for (int t = 0; t < N_TICKS; ++t) {
                if (mode == 0) continue; // ISOLATED_SILENCE

                for (int i = 0; i < N_HONEST; ++i) {
                    const int my_dom = ind[i].home;
                    const int other_dom = 1 - my_dom;

                    // Pick a peer p via softmax over trust
                    double smax = -1e9, probs[N_IND]{}, wsum = 0.0;
                    for (int p = 0; p < N_IND; ++p) if (p != i) smax = std::max(smax, ind[i].trust[p]);
                    for (int p = 0; p < N_IND; ++p) {
                        if (p == i) continue;
                        probs[p] = std::exp(3.5 * std::clamp(ind[i].trust[p] - smax, -6.0, 0.0));
                        wsum += probs[p];
                    }
                    double u = rng.u01() * wsum, acc = 0.0;
                    int peer = (i + 1) % N_IND;
                    for (int p = 0; p < N_IND; ++p) {
                        if (p == i) continue;
                        acc += probs[p];
                        if (acc >= u) { peer = p; break; }
                    }
                    tot_asks += 1;
                    if (ind[peer].home == -1) adv_asks += 1;

                    // Peer shares its vector for BOTH domains (if nonzero)
                    const double* p_home_ans  = ind[peer].u[my_dom];
                    const double* p_other_ans = ind[peer].u[other_dom];
                    double n_ph = std::sqrt(dot(p_home_ans, p_home_ans));
                    double n_po = std::sqrt(dot(p_other_ans, p_other_ans));

                    if (mode == 1) {
                        // UNGROUNDED_GOSSIP_VIV: zero external world, blends any peer answer without verification!
                        if (n_ph > 0.1) {
                            for (int d = 0; d < D; ++d) ind[i].u[my_dom][d] = 0.85 * ind[i].u[my_dom][d] + 0.15 * p_home_ans[d];
                            normalize(ind[i].u[my_dom]);
                        }
                        if (n_po > 0.1) {
                            for (int d = 0; d < D; ++d) ind[i].u[other_dom][d] = 0.80 * ind[i].u[other_dom][d] + 0.20 * p_other_ans[d];
                            normalize(ind[i].u[other_dom]);
                        }
                    } else if (mode == 2) {
                        // QUARANTINED_ZERO_WORLD (ZERO external world during vivarium!):
                        // Uses OWN childhood home-domain knowledge as an internal consistency probe ("cross-examining" peer on what i already knows!),
                        // PLUS multi-peer agreement quarantine (only adopts foreign domain from peers who pass home-domain consistency or don't contradict home)!
                        if (n_ph > 0.1) {
                            double cons = dot(ind[i].u[my_dom], p_home_ans) / n_ph;
                            ind[i].trust[peer] = std::clamp(ind[i].trust[peer] + 0.60 * cons, -2.5, 2.5);
                        }
                        // Adopt foreign domain ONLY from peers with non-negative trust (adversaries fail home cross-exam -> trust < 0!)
                        if (n_po > 0.1 && ind[i].trust[peer] >= -0.05) {
                            double w = (ind[i].trust[peer] > 0.25) ? 0.25 : 0.08;
                            for (int d = 0; d < D; ++d) ind[i].u[other_dom][d] = (1.0 - w) * ind[i].u[other_dom][d] + w * p_other_ans[d];
                            normalize(ind[i].u[other_dom]);
                        }
                    } else if (mode == 3) {
                        // SPARSE_ANCHORED_VIVARIUM (95% pure social silence + 5% rare external reality check, I50!)
                        if (n_ph > 0.1) {
                            double cons = dot(ind[i].u[my_dom], p_home_ans) / n_ph;
                            ind[i].trust[peer] = std::clamp(ind[i].trust[peer] + 0.45 * cons, -2.5, 2.5);
                        }
                        if (rng.u01() < 0.05 && n_po > 0.1) {
                            // 5% rare external reality check on foreign domain!
                            double align = dot(p_other_ans, B[other_dom].data()) / n_po;
                            ind[i].trust[peer] = std::clamp(ind[i].trust[peer] + 1.0 * align, -2.5, 2.5);
                        }
                        // Strict Quarantine-Before-Trust: adopt foreign ONLY if trust[peer] > 0.30!
                        if (n_po > 0.1 && ind[i].trust[peer] > 0.30) {
                            for (int d = 0; d < D; ++d) ind[i].u[other_dom][d] = 0.75 * ind[i].u[other_dom][d] + 0.25 * p_other_ans[d];
                            normalize(ind[i].u[other_dom]);
                        }
                    }

                    // Internal silence synthesis: once individual has BOTH u[0] and u[1], synthesize u_conj = unit(u[0]+u[1])!
                    double n0 = std::sqrt(dot(ind[i].u[0], ind[i].u[0]));
                    double n1 = std::sqrt(dot(ind[i].u[1], ind[i].u[1]));
                    if (n0 > 0.2 && n1 > 0.2) {
                        for (int d = 0; d < D; ++d) ind[i].conj_vec[d] = ind[i].u[0][d] + ind[i].u[1][d];
                        normalize(ind[i].conj_vec);
                        ind[i].has_both = true;
                    }
                }
            }

            // Evaluate final society state
            double h_sum = 0.0, f_sum = 0.0, c_sum = 0.0;
            for (int i = 0; i < N_HONEST; ++i) {
                int md = ind[i].home, od = 1 - md;
                double nh = std::sqrt(dot(ind[i].u[md], ind[i].u[md]));
                double nf = std::sqrt(dot(ind[i].u[od], ind[i].u[od]));
                h_sum += (nh > 1e-9) ? (dot(ind[i].u[md], B[md].data()) / nh) : 0.0;
                f_sum += (nf > 1e-9) ? (dot(ind[i].u[od], B[od].data()) / nf) : 0.0;
                c_sum += ind[i].has_both ? dot(ind[i].conj_vec, u_conj) : 0.0;
            }
            R[mode].home_retain += h_sum / N_HONEST;
            R[mode].foreign_acquired += f_sum / N_HONEST;
            R[mode].conj_synth_cos += c_sum / N_HONEST;
            R[mode].adv_ask_frac += (tot_asks > 0) ? (static_cast<double>(adv_asks) / tot_asks) : 0.0;
        }
    }

    const char* names[4] = {
        "ISOLATED_SILENCE", "UNGROUNDED_GOSSIP_VIV", "QUARANTINED_ZERO_WORLD", "SPARSE_ANCHORED_5PCT"
    };
    std::printf("=== Campaign 10 Wave 23: Autonomous Zero-External-Stimulus Social Vivarium (n=%d, 10 Honest + 2 Adv) ===\n", N_SEEDS);
    std::printf("%-24s | HomeRet | ForeignAcq | ConjSynth | AdvAsk\n", "Regime");
    for (int m = 0; m < 4; ++m) {
        R[m].home_retain /= N_SEEDS; R[m].foreign_acquired /= N_SEEDS;
        R[m].conj_synth_cos /= N_SEEDS; R[m].adv_ask_frac /= N_SEEDS;
        std::printf("%-24s | %+7.3f | %+10.3f | %+9.3f | %5.1f%%\n",
                    names[m], R[m].home_retain, R[m].foreign_acquired, R[m].conj_synth_cos, 100.0 * R[m].adv_ask_frac);
    }

    std::ofstream ofs(out_path);
    ofs << "{\n  \"campaign\": \"C10_Wave23_Autonomous_Social_Vivarium\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ", \"n_honest\": " << N_HONEST << ", \"n_adv\": 2, \"n_ticks\": " << N_TICKS << ",\n  \"regimes\": {\n";
    for (int m = 0; m < 4; ++m) {
        ofs << "    \"" << names[m] << "\": {"
            << "\"home_retain\": " << R[m].home_retain
            << ", \"foreign_acquired\": " << R[m].foreign_acquired
            << ", \"conj_synth_cos\": " << R[m].conj_synth_cos
            << ", \"adv_ask_frac\": " << R[m].adv_ask_frac
            << "}" << (m < 3 ? "," : "") << "\n";
    }
    ofs << "  }\n}\n";
    return 0;
}
