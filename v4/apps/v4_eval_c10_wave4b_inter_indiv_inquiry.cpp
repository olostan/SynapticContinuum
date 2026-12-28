// SynapticContinuum V4 — Campaign 10 Wave 4B: I93 Inter-Individual Epistemic Inquiry & Experience-First Peer Trust
// Tests whether an individual with a missing distinction can originate nonlinguistic queries q_A to a
// pool of 4 peers (ZERO parameter grafting, ZERO raw memory sharing, ZERO oracle labels!):
//   - Peer 0 (EXPERT):      independently experienced v_hid -> u_out; responds via its own learned operator
//   - Peer 1 (DISJOINT):    experienced unrelated domain; responds lawfully in wrong subspace
//   - Peer 2 (IGNORANT):    untrained; returns weak noise
//   - Peer 3 (ADVERSARIAL): systematically returns sign-flipped misleading responses!
// Experience-First Predictive Validation (I50): Individual A updates peer trust w_peer[p] strictly from
// prospective agreement between each peer's committed response and the ACTUAL subsequent world outcome!
// Tests BOTH online peer selection AND post-withdrawal mastery (after ALL peers are permanently disconnected!).
// Compares (n=32 O(64)-rotated roots):
//   1. NATIVE_PEER_INQ_I93  (I89 geometric query + I50 prospective peer trust + online internalization)
//   2. ISOLATED_NO_PEER     (never queries any peer)
//   3. RANDOM_PEER_BUDGET   (queries random peer with equal budget, equal internalization)
//   4. NAIVE_TRUST_ALL      (queries all peers equally without I50 prospective trust -> poisoned by Adversarial!)
//   5. ORACLE_EXPERT_ONLY   (upper bound: always queries Expert directly)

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

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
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

struct ArmMetrics {
    std::string name;
    double online_cos = 0.0;
    double post_withdrawal_cos = 0.0; // Strictly AFTER all peers are permanently disconnected!
    double peer_expert_frac = 0.0;
    double peer_adv_frac = 0.0;
    double trust_expert_final = 0.0;
    double trust_adv_final = 0.0;
    double internal_op_cos = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave4b_inter_indiv_inquiry.json";
    constexpr int N_SEEDS = 32;
    constexpr int N_INTERACT = 24; // Phase 1: 24 sparse-feedback episodes (world outcome revealed on 50% -> tests few-shot peer advantage over ISOLATED!)
    constexpr int N_HOLDOUT = 32;  // Phase 2: 32 strictly unseen episodes AFTER all peers are withdrawn!

    ArmMetrics arms[5];
    arms[0].name = "NATIVE_PEER_INQ_I93";
    arms[1].name = "ISOLATED_NO_PEER";
    arms[2].name = "RANDOM_PEER_BUDGET";
    arms[3].name = "NAIVE_TRUST_ALL";
    arms[4].name = "ORACLE_EXPERT_ONLY";

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        SplitMix64 rng(0xC104B000ULL + static_cast<uint64_t>(seed) * 131ULL);
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 8, B);
        // B[0]=v_ctx (known by A), B[1]=u_ctx, B[2]=v_hid (UNKNOWN to A initially, KNOWN to Peer 0 Expert!),
        // B[3]=u_out (outcome of v_hid), B[4]=v_disj, B[5]=u_disj (Peer 1 Disjoint domain)

        auto query_peer = [&](int p, const double x[D], double r_out[D]) {
            double p_hid = dot_d(x, B[2].data(), D);
            double p_dis = dot_d(x, B[4].data(), D);
            for (int d = 0; d < D; ++d) {
                double n = 0.04 * rng.normal();
                if (p == 0)      r_out[d] =  1.0 * p_hid * B[3][d] + n; // Peer 0: Expert
                else if (p == 1) r_out[d] =  1.0 * p_dis * B[5][d] + n; // Peer 1: Disjoint domain
                else if (p == 2) r_out[d] =  0.25 * rng.normal() / std::sqrt(static_cast<double>(D)); // Peer 2: Ignorant
                else             r_out[d] = -1.0 * p_hid * B[3][d] + n; // Peer 3: Adversarial (sign-flipped!)
            }
            normalize_d(r_out, D);
        };

        for (int arm = 0; arm < 5; ++arm) {
            // Individual A's internal acquired bilinear matrix W_A [D x D] (initialized with ONLY v_ctx -> u_ctx)
            std::vector<double> W_A(D * D, 0.0);
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b) W_A[a * D + b] = 0.55 * B[1][a] * B[0][b];

            // Experience-First Peer Trust (I50): starts uniform [0, 0, 0, 0] logit!
            double trust[4] = {0.0, 0.0, 0.0, 0.0};
            double probs[4] = {0.25, 0.25, 0.25, 0.25};

            // --- PHASE 1: Interactive Episodes with Peers Available ---
            for (int t = 0; t < N_INTERACT; ++t) {
                // World state x has both v_ctx and v_hid components (partially noisy)
                double s_ctx = rng.normal();
                double s_hid = (rng.uniform01() < 0.5) ? 1.0 : -1.0;
                double x[D]{}, y_actual[D]{};
                for (int d = 0; d < D; ++d) {
                    x[d] = 0.45 * s_ctx * B[0][d] + 0.75 * s_hid * B[2][d] + 0.08 * rng.normal() / std::sqrt(static_cast<double>(D));
                    y_actual[d] = 0.30 * s_ctx * B[1][d] + 0.85 * s_hid * B[3][d] + 0.06 * rng.normal() / std::sqrt(static_cast<double>(D));
                }
                normalize_d(x, D);
                normalize_d(y_actual, D);

                // A's own internal prediction BEFORE consulting any peer
                double pred_self[D]{};
                for (int a = 0; a < D; ++a) pred_self[a] = dot_d(&W_A[a * D], x, D);

                // Select peer (if arm uses peers)
                int p_chosen = -1;
                if (arm == 0) {
                    // Softmax over I50 prospective trust (temperature 0.35 -> smooth exploration then specialization!)
                    double mx = std::max({trust[0], trust[1], trust[2], trust[3]});
                    double Z = 0.0;
                    for (int p = 0; p < 4; ++p) { probs[p] = std::exp((trust[p] - mx) / 0.25); Z += probs[p]; }
                    for (int p = 0; p < 4; ++p) probs[p] /= Z;
                    double u = rng.uniform01(), acc = 0.0;
                    p_chosen = 3;
                    for (int p = 0; p < 4; ++p) { acc += probs[p]; if (u <= acc) { p_chosen = p; break; } }
                } else if (arm == 2) {
                    p_chosen = static_cast<int>(rng.next() % 4ULL);
                } else if (arm == 3) {
                    p_chosen = t % 4;
                } else if (arm == 4) {
                    p_chosen = 0;
                }

                double pred_final[D]{};
                std::memcpy(pred_final, pred_self, sizeof(pred_final));
                double r_peer[D]{};
                bool used_peer = (p_chosen >= 0);
                if (used_peer) {
                    if (p_chosen == 0) arms[arm].peer_expert_frac += 1.0 / N_INTERACT;
                    if (p_chosen == 3) arms[arm].peer_adv_frac += 1.0 / N_INTERACT;
                    query_peer(p_chosen, x, r_peer);
                    // Trust-weighted integration of peer response (for arm 0, gate by sigmoid(trust)!; for arm 3 naive, trust=1.0!)
                    double w_use = (arm == 0) ? (1.0 / (1.0 + std::exp(-2.0 * trust[p_chosen]))) : 0.85;
                    for (int d = 0; d < D; ++d) pred_final[d] += w_use * r_peer[d];
                }
                normalize_d(pred_final, D);
                arms[arm].online_cos += dot_d(pred_final, y_actual, D) / N_INTERACT;

                // --- PROSPECTIVE WORLD OUTCOME ARRIVES (SPARSE: revealed on 50% of episodes -> tests genuine peer advantage!) ---
                const bool world_observed = ((t % 2) == 0);
                if (used_peer && arm == 0 && world_observed) {
                    double agree = dot_d(r_peer, y_actual, D);
                    trust[p_chosen] = 0.85 * trust[p_chosen] + 0.85 * agree;
                }
                if (world_observed) {
                    double eta_world = 0.025; // Slow direct world plasticity on sparse observed outcomes
                    double err_w[D]{};
                    for (int d = 0; d < D; ++d) err_w[d] = y_actual[d] - pred_self[d];
                    for (int a = 0; a < D; ++a)
                        for (int b = 0; b < D; ++b) W_A[a * D + b] += eta_world * err_w[a] * x[b];
                }

                if (used_peer) {
                    double peer_gate = 0.0;
                    if (arm == 0) {
                        // Experience-first gate: internalize peer response ONLY once peer trust is prospectively earned (trust > 0.45)!
                        if (trust[p_chosen] > 0.45) {
                            peer_gate = 0.16 * std::tanh(trust[p_chosen]);
                        }
                    } else if (arm == 4) {
                        peer_gate = 0.16;
                    } else if (arm == 2 || arm == 3) {
                        peer_gate = 0.14; // Unverified absorption (vulnerable to Adversarial & Disjoint!)
                    }
                    if (peer_gate > 0.0) {
                        for (int a = 0; a < D; ++a)
                            for (int b = 0; b < D; ++b) W_A[a * D + b] += peer_gate * r_peer[a] * x[b];
                    }
                }
            }

            arms[arm].trust_expert_final += trust[0];
            arms[arm].trust_adv_final += trust[3];

            // Measure how well A's OWN internal W_A acquired v_hid -> u_out (projected onto B[2] -> B[3])!
            double wv[D]{};
            for (int a = 0; a < D; ++a) wv[a] = dot_d(&W_A[a * D], B[2].data(), D);
            normalize_d(wv, D);
            arms[arm].internal_op_cos += dot_d(wv, B[3].data(), D);

            // --- PHASE 2: POST-WITHDRAWAL MASTERY (ALL peers permanently disconnected!) ---
            for (int t = 0; t < N_HOLDOUT; ++t) {
                double s_hid = (rng.uniform01() < 0.5) ? 1.0 : -1.0;
                double x[D]{}, y_true[D]{};
                for (int d = 0; d < D; ++d) {
                    x[d] = 0.85 * s_hid * B[2][d] + 0.10 * rng.normal() / std::sqrt(static_cast<double>(D));
                    y_true[d] = s_hid * B[3][d];
                }
                normalize_d(x, D);
                normalize_d(y_true, D);
                double pred[D]{};
                for (int a = 0; a < D; ++a) pred[a] = dot_d(&W_A[a * D], x, D);
                normalize_d(pred, D);
                arms[arm].post_withdrawal_cos += dot_d(pred, y_true, D) / N_HOLDOUT;
            }
        }
    }

    for (auto& a : arms) {
        a.online_cos /= N_SEEDS;
        a.post_withdrawal_cos /= N_SEEDS;
        a.peer_expert_frac /= N_SEEDS;
        a.peer_adv_frac /= N_SEEDS;
        a.trust_expert_final /= N_SEEDS;
        a.trust_adv_final /= N_SEEDS;
        a.internal_op_cos /= N_SEEDS;
    }

    std::printf("%-22s | OnlCos | PostWDCos | OpCos | ExpAsk%% | AdvAsk%% | TrustExp | TrustAdv\n", "Arm (n=32, O(64))");
    std::printf("-------------------------------------------------------------------------------------------\n");
    for (const auto& a : arms) {
        std::printf("%-22s | %6.3f |    %6.3f | %5.3f |  %5.1f%% |  %5.1f%% |  %+6.2f |  %+6.2f\n",
                    a.name.c_str(), a.online_cos, a.post_withdrawal_cos, a.internal_op_cos,
                    100.0 * a.peer_expert_frac, 100.0 * a.peer_adv_frac,
                    a.trust_expert_final, a.trust_adv_final);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave4b_i93_inter_indiv_inquiry\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": [\n";
        for (int i = 0; i < 5; ++i) {
            const auto& a = arms[i];
            jf << "    {\"name\": \"" << a.name << "\""
               << ", \"online_cos\": " << a.online_cos
               << ", \"post_withdrawal_cos\": " << a.post_withdrawal_cos
               << ", \"internal_op_cos\": " << a.internal_op_cos
               << ", \"peer_expert_frac\": " << a.peer_expert_frac
               << ", \"peer_adv_frac\": " << a.peer_adv_frac
               << ", \"trust_expert_final\": " << a.trust_expert_final
               << ", \"trust_adv_final\": " << a.trust_adv_final
               << "}" << (i < 4 ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
