#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

// Campaign 10 Wave 16: I99 Quarantined Transitive Referral in a 20-Individual, 8-Domain Inquiring Society
// with Adversarial Sybil Collusion!
// Solves Wave 11B (I97)'s O(N_peers) trust warm-up bottleneck under scarce 12.5% feedback:
//   - Beliefs remain strictly QUARANTINED (w_use = 0 until direct prospective trust T[i,k] > T_self, I50!)
//   - Inquiry ROUTING (whom to ask next) leverages referrals ONLY from already prospectively verified peers j:
//       route_score(i -> k) = T[i,k] + lam_ref * sum_{j: T[i,j] > T_self} w_ij * T[j,k]
//   - Stress-tested against a 4-member SYBIL COLLUSION ring where adversaries mutually endorse each other (+5.0)!

namespace {

constexpr int D = 64;
constexpr int N_IND = 20;
constexpr int N_HONEST = 16; // 2 specialists per domain across 8 domains
constexpr int N_DOM = 8;
constexpr int DEFAULT_N_ROUNDS = 48; // scarce feedback: only 12.5% of rounds yield ground-truth verification!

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

struct Agent {
    int home_dom = 0;
    bool is_adv = false;
    // Per-domain learned effect vector u_hat[8][D] (zero at birth outside home domain!)
    double u_hat[N_DOM][D]{};
    // Direct prospective trust per (peer, domain): T[peer][dom]
    double trust[N_IND][N_DOM]{};
    double self_trust[N_DOM]{};
    int ask_counts[N_IND]{};
};

struct ModeMetrics {
    double online_cos = 0.0;
    double all8_cos = 0.0;
    double foreign_cos = 0.0;
    double expert_ask_frac = 0.0;
    double late_adv_ask_frac = 0.0;
    double recip_mutual_frac = 0.0;
};

} // namespace

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave16_i99_quarantined_referral.json";
    const int N_ROUNDS = (argc > 2) ? std::max(8, std::atoi(argv[2])) : DEFAULT_N_ROUNDS;
    constexpr int N_SEEDS = 16;

    // 5 modes:
    // 0: ISOLATED
    // 1: UNVERIFIED_GOSSIP (no quarantine, uniform peer ask)
    // 2: GOSSIP_WITH_UNVERIFIED_REFERRAL (no quarantine, follows ALL referrals including +5.0 Sybil collusion!)
    // 3: I97_DIRECT_TRUST  (quarantine-before-trust, direct routing only)
    // 4: I99_QUARANTINED_REFERRAL (quarantine-before-trust + verified-only transitive referral + Sybil attack!)
    ModeMetrics M[5]{};

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        Rng rng(16000ULL + static_cast<uint64_t>(seed) * 97ULL);
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 2 * N_DOM, B);
        // Domain d: cue v_d = B[2*d], true effect u_d = B[2*d + 1]

        for (int mode = 0; mode < 5; ++mode) {
            Agent ag[N_IND]{};
            for (int i = 0; i < N_IND; ++i) {
                ag[i].is_adv = (i >= N_HONEST);
                ag[i].home_dom = ag[i].is_adv ? -1 : (i % N_DOM);
                for (int d = 0; d < N_DOM; ++d) {
                    ag[i].self_trust[d] = 0.25;
                    if (!ag[i].is_adv && d == ag[i].home_dom) {
                        for (int k = 0; k < D; ++k) ag[i].u_hat[d][k] = B[2 * d + 1][k] + 0.08 * rng.normal() / 8.0;
                        normalize(ag[i].u_hat[d]);
                        ag[i].self_trust[d] = 0.85;
                    } else if (ag[i].is_adv) {
                        // Adversary gives anti-aligned poison on every domain!
                        for (int k = 0; k < D; ++k) ag[i].u_hat[d][k] = -B[2 * d + 1][k];
                        // Sybil collusion: adversaries endorse each other (+5.0) on every domain!
                        for (int p = N_HONEST; p < N_IND; ++p)
                            if (p != i) ag[i].trust[p][d] = 5.0;
                    }
                }
            }

            double onl_sum = 0.0;
            int onl_cnt = 0;
            int exp_asks = 0, tot_asks = 0, late_adv = 0, late_tot = 0;

            for (int rd = 0; rd < N_ROUNDS; ++rd) {
                // Every honest individual encounters a random domain episode (mostly foreign!)
                for (int i = 0; i < N_HONEST; ++i) {
                    const int dom = static_cast<int>(rng.u64() % N_DOM);
                    const double* u_true = B[2 * dom + 1].data();

                    // Own prediction
                    double pred[D]{};
                    double self_n = std::sqrt(dot(ag[i].u_hat[dom], ag[i].u_hat[dom]));
                    for (int k = 0; k < D; ++k) pred[k] = ag[i].u_hat[dom][k];

                    int chosen_peer = -1;
                    double peer_ans[D]{};
                    if (mode > 0 && dom != ag[i].home_dom) {
                        // Select a peer to query for domain `dom`
                        double scores[N_IND]{};
                        double smax = -1e9;
                        for (int p = 0; p < N_IND; ++p) {
                            if (p == i) { scores[p] = -1e9; continue; }
                            double sc = ag[i].trust[p][dom];
                            if (mode == 2) {
                                // GOSSIP_WITH_UNVERIFIED_REFERRAL: blindly aggregates referrals from ANY peer
                                // (including Sybil adversaries' +5.0 mutual endorsements!)
                                double ref = 0.0;
                                for (int j = 0; j < N_IND; ++j) {
                                    if (j == i || j == p) continue;
                                    ref += std::clamp(ag[j].trust[p][dom], -1.0, 2.0);
                                }
                                sc += 0.85 * ref;
                            } else if (mode == 4) {
                                // I99 Quarantined Transitive Referral:
                                // Aggregate recommendations ONLY from peers j that i has ALREADY prospectively verified
                                // (on ANY domain! i.e. max_d T[i,j,d] > 0.40) so Sybil adversaries are excluded!
                                double ref = 0.0;
                                for (int j = 0; j < N_IND; ++j) {
                                    if (j == i || j == p) continue;
                                    double j_ver = 0.0;
                                    for (int d2 = 0; d2 < N_DOM; ++d2) j_ver = std::max(j_ver, ag[i].trust[j][d2]);
                                    if (j_ver > 0.40) {
                                        double j_rec = ag[j].trust[p][dom];
                                        if (j_rec > 0.30) ref += std::min(1.5, j_ver) * std::min(1.5, j_rec);
                                        else if (j_rec < -0.25) ref += std::min(1.5, j_ver) * std::max(-1.0, j_rec);
                                    }
                                }
                                sc += 0.85 * ref;
                            }
                            scores[p] = sc;
                            if (sc > smax) smax = sc;
                        }
                        // Softmax sampling (beta = 4.0)
                        double wsum = 0.0, probs[N_IND]{};
                        for (int p = 0; p < N_IND; ++p) {
                            if (p == i) continue;
                            probs[p] = std::exp(4.0 * std::clamp(scores[p] - smax, -6.0, 0.0));
                            wsum += probs[p];
                        }
                        double u = rng.u01() * wsum, acc = 0.0;
                        chosen_peer = (i + 1) % N_IND;
                        for (int p = 0; p < N_IND; ++p) {
                            if (p == i) continue;
                            acc += probs[p];
                            if (acc >= u) { chosen_peer = p; break; }
                        }
                        ag[i].ask_counts[chosen_peer] += 1;
                        tot_asks += 1;
                        if (!ag[chosen_peer].is_adv && ag[chosen_peer].home_dom == dom) exp_asks += 1;
                        if (rd >= N_ROUNDS / 2) {
                            late_tot += 1;
                            if (ag[chosen_peer].is_adv) late_adv += 1;
                        }

                        // Peer returns its own nonlinguistic prediction vector (ZERO weight/memory copying!)
                        for (int k = 0; k < D; ++k) peer_ans[k] = ag[chosen_peer].u_hat[dom][k];
                        double pnorm = std::sqrt(dot(peer_ans, peer_ans));

                        // Belief adoption:
                        //   mode 1,2 (UNVERIFIED_GOSSIP / GOSSIP_WITH_REFERRAL): blindly adopts any nonzero peer answer!
                        //   mode 3,4 (QUARANTINE-BEFORE-TRUST): w_use = 0 unless direct T[i,p,dom] > self_trust!
                        if (pnorm > 0.1) {
                            bool adopt = (mode == 1 || mode == 2) || (ag[i].trust[chosen_peer][dom] > ag[i].self_trust[dom]);
                            if (adopt) {
                                double w = (mode == 1 || mode == 2) ? 0.65 : std::clamp(ag[i].trust[chosen_peer][dom] - ag[i].self_trust[dom], 0.25, 0.85);
                                for (int k = 0; k < D; ++k) pred[k] = (1.0 - w) * pred[k] + w * peer_ans[k];
                            }
                        }
                    }

                    // Measure online prediction cosine
                    double pn = std::sqrt(dot(pred, pred));
                    if (pn > 1e-9) onl_sum += dot(pred, u_true) / pn;
                    onl_cnt += 1;

                    // Scarce 12.5% prospective world feedback (I50!)
                    if (rng.u01() < 0.125) {
                        // Direct world update for i
                        for (int k = 0; k < D; ++k)
                            ag[i].u_hat[dom][k] = 0.70 * ag[i].u_hat[dom][k] + 0.30 * u_true[k];
                        normalize(ag[i].u_hat[dom]);
                        ag[i].self_trust[dom] = std::min(0.90, ag[i].self_trust[dom] + 0.08);

                        // Prospective verification of chosen_peer's answer (even while quarantined!)
                        if (chosen_peer >= 0 && mode >= 3) {
                            double pn_p = std::sqrt(dot(peer_ans, peer_ans));
                            double align = (pn_p > 0.1) ? (dot(peer_ans, u_true) / pn_p) : -0.15;
                            ag[i].trust[chosen_peer][dom] = std::clamp(ag[i].trust[chosen_peer][dom] + 0.85 * align, -2.0, 2.5);
                            // If peer proved genuinely accurate, consolidate its verified clue into i's memory!
                            if (align > 0.50) {
                                for (int k = 0; k < D; ++k)
                                    ag[i].u_hat[dom][k] = 0.55 * ag[i].u_hat[dom][k] + 0.45 * peer_ans[k];
                                normalize(ag[i].u_hat[dom]);
                            }
                        }
                    } else if (chosen_peer >= 0 && (mode == 1 || mode == 2)) {
                        // Unverified gossip corrupts internal memory even without world feedback!
                        double pn_p = std::sqrt(dot(peer_ans, peer_ans));
                        if (pn_p > 0.1) {
                            for (int k = 0; k < D; ++k)
                                ag[i].u_hat[dom][k] = 0.75 * ag[i].u_hat[dom][k] + 0.25 * peer_ans[k];
                            normalize(ag[i].u_hat[dom]);
                        }
                    } else if (chosen_peer >= 0 && mode >= 3 && ag[i].trust[chosen_peer][dom] > 0.70) {
                        // Verified trusted expert can teach i even on non-feedback rounds!
                        double pn_p = std::sqrt(dot(peer_ans, peer_ans));
                        if (pn_p > 0.1) {
                            for (int k = 0; k < D; ++k)
                                ag[i].u_hat[dom][k] = 0.80 * ag[i].u_hat[dom][k] + 0.20 * peer_ans[k];
                            normalize(ag[i].u_hat[dom]);
                        }
                    }
                }
            }

            // Evaluate final mastery across all 8 domains and 7 foreign domains
            double a8 = 0.0, f7 = 0.0;
            int c8 = 0, c7 = 0;
            int mutual_pairs = 0, tot_pairs = 0;
            for (int i = 0; i < N_HONEST; ++i) {
                for (int d = 0; d < N_DOM; ++d) {
                    double nrm = std::sqrt(dot(ag[i].u_hat[d], ag[i].u_hat[d]));
                    double cs = (nrm > 1e-9) ? (dot(ag[i].u_hat[d], B[2 * d + 1].data()) / nrm) : 0.0;
                    a8 += cs; ++c8;
                    if (d != ag[i].home_dom) { f7 += cs; ++c7; }
                }
                for (int j = i + 1; j < N_HONEST; ++j) {
                    if (ag[i].home_dom == ag[j].home_dom) continue;
                    ++tot_pairs;
                    if (ag[i].trust[j][ag[j].home_dom] > 0.50 && ag[j].trust[i][ag[i].home_dom] > 0.50)
                        ++mutual_pairs;
                }
            }
            M[mode].online_cos += onl_sum / std::max(1, onl_cnt);
            M[mode].all8_cos += a8 / c8;
            M[mode].foreign_cos += f7 / c7;
            M[mode].expert_ask_frac += (tot_asks > 0) ? (static_cast<double>(exp_asks) / tot_asks) : 0.0;
            M[mode].late_adv_ask_frac += (late_tot > 0) ? (static_cast<double>(late_adv) / late_tot) : 0.0;
            M[mode].recip_mutual_frac += (tot_pairs > 0) ? (static_cast<double>(mutual_pairs) / tot_pairs) : 0.0;
        }
    }

    const char* names[5] = {
        "ISOLATED", "UNVERIFIED_GOSSIP", "GOSSIP_UNVERIFIED_REF", "I97_DIRECT_TRUST", "I99_QUARANTINED_REFERRAL"
    };
    std::printf("=== Campaign 10 Wave 16: I99 Quarantined Transitive Referral (20 Indiv, 8 Dom, 12.5%% FB, Sybil Attack, n=%d, rounds=%d) ===\n", N_SEEDS, N_ROUNDS);
    std::printf("%-25s | OnlCos | All8Cos | Foreign | ExpAsk | LateAdv | RecipMut\n", "Mode");
    for (int m = 0; m < 5; ++m) {
        M[m].online_cos /= N_SEEDS; M[m].all8_cos /= N_SEEDS; M[m].foreign_cos /= N_SEEDS;
        M[m].expert_ask_frac /= N_SEEDS; M[m].late_adv_ask_frac /= N_SEEDS; M[m].recip_mutual_frac /= N_SEEDS;
        std::printf("%-25s | %+6.3f | %+7.3f | %+7.3f | %5.1f%% | %6.1f%% | %7.1f%%\n",
                    names[m], M[m].online_cos, M[m].all8_cos, M[m].foreign_cos,
                    100.0 * M[m].expert_ask_frac, 100.0 * M[m].late_adv_ask_frac, 100.0 * M[m].recip_mutual_frac);
    }

    std::ofstream ofs(out_path);
    ofs << "{\n  \"campaign\": \"C10_Wave16_I99_Quarantined_Referral_Sybil\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ", \"n_rounds\": " << N_ROUNDS << ", \"n_individuals\": " << N_IND
        << ", \"n_domains\": " << N_DOM << ", \"feedback_rate\": 0.125, \"sybil_collusion\": true,\n  \"modes\": {\n";
    for (int m = 0; m < 5; ++m) {
        ofs << "    \"" << names[m] << "\": {"
            << "\"online_cos\": " << M[m].online_cos
            << ", \"all8_cos\": " << M[m].all8_cos
            << ", \"foreign_cos\": " << M[m].foreign_cos
            << ", \"expert_ask_frac\": " << M[m].expert_ask_frac
            << ", \"late_adv_ask_frac\": " << M[m].late_adv_ask_frac
            << ", \"recip_mutual_frac\": " << M[m].recip_mutual_frac
            << "}" << (m < 4 ? "," : "") << "\n";
    }
    ofs << "  }\n}\n";
    return 0;
}
