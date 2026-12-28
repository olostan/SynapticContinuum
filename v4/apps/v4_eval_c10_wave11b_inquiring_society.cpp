// SynapticContinuum V4 — Campaign 10 Wave 11B (M5 Pro): I97 Inquiring Society & Adversarial Contagion Immunity
// Tests a 16-individual society (14 honest specialists across 4 overlapping domains + 2 adversarial liars)
// over 80 developmental rounds across n=16 O(64)-rotated seeds:
//   - Each honest individual starts with exposure to ONLY 1 of 4 latent causal domains (D0..D3),
//     then encounters mixed cross-domain situations where it lacks the other 3 domains!
//   - Compares 3 societies (ZERO parameter grafting, ZERO raw memory sharing, ZERO oracle labels!):
//       1. INQUIRING_SOCIETY_I97  (I93 Quarantine-Before-Trust + I50 prospective peer trust + internalization)
//       2. ISOLATED_INDIVIDUALS   (no peer inquiry; learns only from sparse direct world outcomes)
//       3. UNVERIFIED_GOSSIP      (queries peers & internalizes without Quarantine-Before-Trust -> contagion test!)
// Measures:
//   - Collective 4-domain mastery (post-withdrawal held-out cosine across all 14 honest individuals!)
//   - Online cross-domain accuracy
//   - Emergent adversarial isolation (fraction of queries sent to the 2 adversarial peers in final era)
//   - Reciprocal mutualism (fraction of honest peers who form bidirectional high-trust links!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int N_HONEST = 16;
constexpr int N_ADV = 4;
constexpr int N_POP = N_HONEST + N_ADV; // 20 individuals!
constexpr int N_DOM = 8;

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double u01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double a = std::max(1e-12, u01());
        double b = u01();
        return std::sqrt(-2.0 * std::log(a)) * std::cos(2.0 * 3.14159265358979323846 * b);
    }
};

double dot_d(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
double norm_d(const double* a, int n) { return std::sqrt(dot_d(a, a, n)); }
void normalize_d(double* a, int n) {
    double nm = norm_d(a, n);
    if (nm > 1e-12) for (int i = 0; i < n; ++i) a[i] /= nm;
}

void random_orthonormal(SplitMix64& rng, int K, std::vector<std::vector<double>>& basis) {
    basis.clear();
    for (int k = 0; k < K; ++k) {
        std::vector<double> v(D, 0.0);
        for (int d = 0; d < D; ++d) v[d] = rng.normal();
        for (const auto& q : basis) {
            double p = dot_d(v.data(), q.data(), D);
            for (int d = 0; d < D; ++d) v[d] -= p * q[d];
        }
        normalize_d(v.data(), D);
        basis.push_back(std::move(v));
    }
}

struct Individual {
    int id = 0;
    int home_dom = 0;
    bool is_adv = false;
    std::vector<double> W; // D x D acquired linear operator
    double trust[N_POP]{};
    double self_trust = 0.0;

    void init(int i, int dom, bool adv, const std::vector<std::vector<double>>& B) {
        id = i; home_dom = dom; is_adv = adv;
        W.assign(D * D, 0.0);
        std::memset(trust, 0, sizeof(trust));
        self_trust = 0.0;
        if (!adv) {
            // Childhood specialization: knows ONLY its home domain v_dom -> u_dom!
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b)
                    W[a * D + b] = 0.85 * B[N_DOM + dom][a] * B[dom][b];
        } else {
            // Adversarial individual: inverted sign across ALL 4 domains!
            for (int dm = 0; dm < N_DOM; ++dm)
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b)
                        W[a * D + b] -= 0.85 * B[N_DOM + dm][a] * B[dm][b];
        }
    }

    void predict(const double x[D], double out[D]) const {
        for (int a = 0; a < D; ++a) out[a] = dot_d(&W[a * D], x, D);
    }
};

struct SocStats {
    std::string name;
    double online_cos = 0.0;
    double post_wd_4dom_cos = 0.0;
    double post_wd_foreign_cos = 0.0;
    double late_adv_ask_frac = 0.0;
    double recip_mutual_frac = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave11b_inquiring_society.json";
    constexpr int N_SEEDS = 16;
    constexpr int N_ROUNDS = 48; // Scarce direct world feedback (10%): isolated sees ~0.6 direct outcomes per foreign domain!

    SocStats socs[3];
    socs[0].name = "INQUIRING_SOCIETY_I97";
    socs[1].name = "ISOLATED_INDIVIDUALS";
    socs[2].name = "UNVERIFIED_GOSSIP";

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        SplitMix64 rng(0xC10BB000ULL + static_cast<uint64_t>(seed) * 149ULL);
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 2 * N_DOM, B); // B[0..3]=v_dom, B[4..7]=u_dom

        for (int mode = 0; mode < 3; ++mode) {
            std::vector<Individual> pop(N_POP);
            for (int i = 0; i < N_HONEST; ++i) pop[i].init(i, i % N_DOM, false, B);
            for (int i = N_HONEST; i < N_POP; ++i) pop[i].init(i, 0, true, B);

            // Domain-conditioned peer trust: trust_dom[i][dom][peer] -> learns WHICH peer knows WHICH domain!
            std::vector<std::vector<std::vector<double>>> trust_d(
                N_HONEST, std::vector<std::vector<double>>(N_DOM, std::vector<double>(N_POP, 0.0)));

            for (int r = 0; r < N_ROUNDS; ++r) {
                for (int i = 0; i < N_HONEST; ++i) {
                    int dom = static_cast<int>(rng.next() % N_DOM);
                    double sgn = (rng.u01() < 0.5) ? 1.0 : -1.0;
                    double x[D]{}, y_true[D]{};
                    for (int d = 0; d < D; ++d) {
                        x[d] = 0.90 * sgn * B[dom][d] + 0.06 * rng.normal() / std::sqrt(static_cast<double>(D));
                        y_true[d] = sgn * B[N_DOM + dom][d];
                    }
                    normalize_d(x, D);
                    normalize_d(y_true, D);

                    double self_p[D]{};
                    pop[i].predict(x, self_p);
                    double self_nm = norm_d(self_p, D);
                    double pred[D]{};
                    std::memcpy(pred, self_p, sizeof(pred));

                    int chosen = -1;
                    double r_peer[D]{};
                    // Only inquire when own prediction norm is low (uncertain/unfamiliar domain!)
                    const bool uncertain = (self_nm < 0.50);
                    if (mode != 1 && uncertain) {
                        if (mode == 0) {
                            // Softmax over domain-specific prospective trust (excluding self)
                            double mx = -1e9;
                            for (int p = 0; p < N_POP; ++p) if (p != i) mx = std::max(mx, trust_d[i][dom][p]);
                            double probs[N_POP]{}, Z = 0.0;
                            for (int p = 0; p < N_POP; ++p) {
                                if (p == i) continue;
                                probs[p] = std::exp((trust_d[i][dom][p] - mx) / 0.14);
                                Z += probs[p];
                            }
                            double u = rng.u01(), acc = 0.0;
                            chosen = (i == 0 ? 1 : 0);
                            for (int p = 0; p < N_POP; ++p) {
                                if (p == i) continue;
                                double pr = 0.92 * (probs[p] / Z) + 0.08 / (N_POP - 1);
                                acc += pr;
                                if (u <= acc) { chosen = p; break; }
                            }
                        } else {
                            // Unverified gossip: picks a random peer
                            chosen = static_cast<int>(rng.next() % (N_POP - 1));
                            if (chosen >= i) ++chosen;
                        }
                        if (r >= N_ROUNDS / 2 && chosen >= N_HONEST) {
                            socs[mode].late_adv_ask_frac += 1.0 / ((N_ROUNDS / 2) * N_HONEST);
                        }
                        pop[chosen].predict(x, r_peer);
                        if (norm_d(r_peer, D) > 1e-6) normalize_d(r_peer, D);
                        // Quarantine-before-trust for Mode 0; blind acceptance for Mode 2!
                        double w_use = (mode == 2) ? 0.85 : ((trust_d[i][dom][chosen] > 0.25) ? 0.85 : 0.0);
                        for (int d = 0; d < D; ++d) pred[d] = (1.0 - w_use) * self_p[d] + w_use * r_peer[d];
                    }
                    double pred_n[D]{};
                    std::memcpy(pred_n, pred, sizeof(pred_n));
                    if (norm_d(pred_n, D) > 1e-6) normalize_d(pred_n, D);
                    if (r >= N_ROUNDS / 2) {
                        socs[mode].online_cos += dot_d(pred_n, y_true, D) / ((N_ROUNDS / 2) * N_HONEST);
                    }

                    // Scarce direct world outcome (12.5% of rounds -> isolated cannot master all 8 domains alone!)
                    const bool obs_world = (((r + i) % 8) == 0);
                    if (obs_world) {
                        if (chosen >= 0 && mode == 0) {
                            double ag = dot_d(r_peer, y_true, D);
                            trust_d[i][dom][chosen] = 0.72 * trust_d[i][dom][chosen] + 0.65 * ag;
                        }
                        double eta_w = 0.03;
                        for (int a = 0; a < D; ++a) {
                            double err = y_true[a] - self_p[a];
                            for (int b = 0; b < D; ++b) pop[i].W[a * D + b] += eta_w * err * x[b];
                        }
                    }
                    // Internalize peer teaching: gated by earned trust in Mode 0, unverified in Mode 2!
                    if (chosen >= 0) {
                        double pgate = 0.0;
                        if (mode == 0 && trust_d[i][dom][chosen] > 0.35) pgate = 0.14;
                        else if (mode == 2) pgate = 0.12;
                        if (pgate > 0.0) {
                            for (int a = 0; a < D; ++a)
                                for (int b = 0; b < D; ++b) pop[i].W[a * D + b] += pgate * r_peer[a] * x[b];
                        }
                    }
                }
            }

            // Measure reciprocal mutualism (honest pairs i<j where i trusts j on j's home_dom AND j trusts i on i's home_dom)
            if (mode == 0) {
                int mutual_pairs = 0, eligible_pairs = 0;
                for (int i = 0; i < N_HONEST; ++i) {
                    for (int j = i + 1; j < N_HONEST; ++j) {
                        if (pop[i].home_dom == pop[j].home_dom) continue;
                        ++eligible_pairs;
                        if (trust_d[i][pop[j].home_dom][j] > 0.25 && trust_d[j][pop[i].home_dom][i] > 0.25) {
                            ++mutual_pairs;
                        }
                    }
                }
                socs[mode].recip_mutual_frac += static_cast<double>(mutual_pairs) / std::max(1, eligible_pairs);
            }

            // Post-withdrawal 4-domain & foreign-domain mastery (ALL peers permanently disconnected!)
            for (int i = 0; i < N_HONEST; ++i) {
                for (int dom = 0; dom < N_DOM; ++dom) {
                    double out[D]{};
                    pop[i].predict(B[dom].data(), out);
                    if (norm_d(out, D) > 1e-6) normalize_d(out, D);
                    double c = dot_d(out, B[N_DOM + dom].data(), D);
                    socs[mode].post_wd_4dom_cos += c / (N_HONEST * N_DOM);
                    if (dom != pop[i].home_dom) {
                        socs[mode].post_wd_foreign_cos += c / (N_HONEST * (N_DOM - 1));
                    }
                }
            }
        }
    }

    for (auto& s : socs) {
        s.online_cos /= N_SEEDS;
        s.post_wd_4dom_cos /= N_SEEDS;
        s.post_wd_foreign_cos /= N_SEEDS;
        s.late_adv_ask_frac /= N_SEEDS;
        s.recip_mutual_frac /= N_SEEDS;
    }

    std::printf("%-24s | OnlCos | All4Dom | Foreign3 | LateAdvAsk%% | RecipMutual%%\n", "16-Indiv Society (M5)");
    std::printf("---------------------------------------------------------------------------------------\n");
    for (const auto& s : socs) {
        std::printf("%-24s | %6.3f |  %6.3f |   %6.3f |     %6.2f%% |      %6.1f%%\n",
                    s.name.c_str(), s.online_cos, s.post_wd_4dom_cos, s.post_wd_foreign_cos,
                    100.0 * s.late_adv_ask_frac, 100.0 * s.recip_mutual_frac);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave11b_i97_inquiring_society_m5\",\n  \"host\": \"m5_apple_silicon\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"societies\": [\n";
        for (int i = 0; i < 3; ++i) {
            const auto& s = socs[i];
            jf << "    {\"name\": \"" << s.name << "\""
               << ", \"online_cos\": " << s.online_cos
               << ", \"post_wd_4dom_cos\": " << s.post_wd_4dom_cos
               << ", \"post_wd_foreign_cos\": " << s.post_wd_foreign_cos
               << ", \"late_adv_ask_frac\": " << s.late_adv_ask_frac
               << ", \"recip_mutual_frac\": " << s.recip_mutual_frac
               << "}" << (i < 2 ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
