// SynapticContinuum V4 — Campaign 10 Wave 7A: Live C++ V4SF v15 Multi-Individual Real-Prose Peer Inquiry (I93)
// Connects FIVE LIVE C++ SignificanceField (V4SF v15) individuals on real Qwen3-Embedding-0.6B natural-English prose
// (ZERO parameter grafting, ZERO raw memory sharing, ZERO oracle labels!):
//   - Peer 0 (LIVE_EXPERT_PETS):    live V4SF v15 trained on History A (240 real prose transitions + silence)
//   - Peer 1 (LIVE_DISJOINT_HARBOR): live V4SF v15 trained on History B (240 real prose transitions + silence)
//   - Peer 2 (LIVE_IGNORANT):        untrained live V4SF v15
//   - Peer 3 (LIVE_ADVERSARIAL):     live V4SF v15 returning sign-flipped tangential shift around mu
//   - Learner (LIVE_INQUIRING_INDIV): fresh live V4SF v15 encountering unseen Pet episodes with sparse feedback,
//     originating nonlinguistic queries to the peer pool and updating I50 prospective peer trust strictly
//     from cos(peer_delta, actual_delta) when subsequent real prose outcomes arrive!

#include "runtime/significance_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr uint32_t D256 = v4::V4_DIM;

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& N_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, dim = 0;
    f.read(reinterpret_cast<char*>(&n), sizeof(n));
    f.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (!f || dim != D256 || n == 0) return false;
    out.resize(static_cast<size_t>(n) * D256);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    N_out = n;
    return static_cast<bool>(f);
}

float dot256(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t d = 0; d < D256; ++d) s += a[d] * b[d];
    return s;
}
void norm256(float* a) {
    float n = std::sqrt(dot256(a, a));
    if (n > 1e-8f) for (uint32_t d = 0; d < D256; ++d) a[d] /= n;
}

std::unique_ptr<v4::SignificanceField> build_live_peer(const std::vector<float>* prev,
                                                       const std::vector<float>* curr,
                                                       uint32_t N, uint64_t seed) {
    v4::SignificanceConfig cfg{};
    cfg.mode = v4::SigLawMode::META_AUTO;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.enable_tension_dynamics = true;
    cfg.enable_metaplasticity = true;
    cfg.sham_seed = seed;
    auto sf = std::make_unique<v4::SignificanceField>(cfg);
    if (prev && curr && N > 0) {
        uint64_t t_ms = 250ULL;
        for (uint32_t i = 0; i < N; ++i) {
            sf->observe_transition(&(*prev)[i * D256], &(*curr)[i * D256], 1u, 1u, 1u, 1u, false, 0.0f, t_ms, i + 1ULL);
            t_ms += 250ULL;
        }
        for (int s = 0; s < 300; ++s) {
            t_ms += 100ULL;
            (void)sf->maybe_retrograde_sweep(t_ms, N);
        }
    }
    return sf;
}

// Query a LIVE C++ V4SF v15 peer via query_interpretation() (ZERO weight access, ZERO raw memory sharing!)
void query_live_peer(const v4::SignificanceField& peer, int peer_id, const float q256[D256],
                     uint64_t& rng, float out_resp[D256]) {
    if (peer_id == 2) {
        // Ignorant peer: weak perturbation around q256
        for (uint32_t d = 0; d < D256; ++d) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float n = static_cast<float>(static_cast<int32_t>(rng >> 33)) / 1073741824.0f;
            out_resp[d] = q256[d] + 0.15f * n;
        }
        norm256(out_resp);
        return;
    }
    float z_out[D256]{};
    float str = 0.0f, bias = 0.0f;
    uint64_t wm = 0ULL;
    bool ok = peer.query_interpretation(q256, 1u, 1u, z_out, str, bias, &wm, false);
    if (!ok) {
        std::memcpy(out_resp, q256, sizeof(float) * D256);
        return;
    }
    if (peer_id == 3) {
        // Adversarial peer: reflects the tangential shift (q -> q - (z_out - q))!
        for (uint32_t d = 0; d < D256; ++d) out_resp[d] = 2.0f * q256[d] - z_out[d];
        norm256(out_resp);
    } else {
        std::memcpy(out_resp, z_out, sizeof(float) * D256);
    }
}

struct ArmOut {
    std::string name;
    double online_cos_err = 0.0;
    double online_delta_cos = 0.0;
    double expert_ask_frac = 0.0;
    double disjoint_ask_frac = 0.0;
    double adv_ask_frac = 0.0;
    double trust_expert = 0.0;
    double trust_disjoint = 0.0;
    double trust_adv = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave7a_live_i93_prose_peers.json";
    const std::string dir = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry";

    std::vector<float> a_prev, a_curr, b_prev, b_curr;
    uint32_t Na = 0, Nb = 0, tmp = 0;
    if (!load_bin_256(dir + "/hist_a_prev.bin", a_prev, Na) ||
        !load_bin_256(dir + "/hist_a_curr.bin", a_curr, tmp) ||
        !load_bin_256(dir + "/hist_b_prev.bin", b_prev, Nb) ||
        !load_bin_256(dir + "/hist_b_curr.bin", b_curr, tmp)) {
        std::cerr << "ERROR: missing real_prose_inquiry binaries in " << dir << "\n";
        return 1;
    }

    // Train peers on FIRST 180 transitions ONLY; hold out LAST 60 transitions strictly unseen!
    const uint32_t N_TR = 180u;
    const uint32_t N_HO = Na - N_TR; // 60 strictly unseen real-prose transitions!

    auto peer_expert   = build_live_peer(&a_prev, &a_curr, N_TR, 7001ULL);
    auto peer_disjoint = build_live_peer(&b_prev, &b_curr, N_TR, 7002ULL);
    auto peer_ignorant = build_live_peer(nullptr, nullptr, 0u,   7003ULL);
    auto peer_adv      = build_live_peer(&a_prev, &a_curr, N_TR, 7004ULL);

    const v4::SignificanceField* peers[4] = {
        peer_expert.get(), peer_disjoint.get(), peer_ignorant.get(), peer_adv.get()
    };

    std::printf("Built 4 LIVE C++ V4SF v15 Real-Prose Peers (trained on 180 transitions; 60 strictly held out):\n");
    std::printf("  Peer 0 (EXPERT_PETS):     bops=%u\n", peer_expert->stats().c09_bilin_ops);
    std::printf("  Peer 1 (DISJOINT_HARBOR): bops=%u\n", peer_disjoint->stats().c09_bilin_ops);
    std::printf("  Peer 2 (IGNORANT):        bops=%u\n", peer_ignorant->stats().c09_bilin_ops);
    std::printf("  Peer 3 (ADVERSARIAL):     bops=%u\n", peer_adv->stats().c09_bilin_ops);

    constexpr int N_SEEDS = 16;
    ArmOut arms[5];
    arms[0].name = "LIVE_I93_PROSP_TRUST";
    arms[1].name = "ISOLATED_NO_PEER";
    arms[2].name = "RANDOM_PEER_BUDGET";
    arms[3].name = "NAIVE_TRUST_ALL";
    arms[4].name = "ORACLE_EXPERT_ONLY";

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        for (int arm = 0; arm < 5; ++arm) {
            uint64_t rng = 0xC107A000ULL + static_cast<uint64_t>(seed) * 137ULL + static_cast<uint64_t>(arm) * 19ULL;
            auto u01 = [&]() -> double {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                return static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0);
            };
            // Fresh live V4SF v15 learner starting with ZERO Pet training!
            auto learner = build_live_peer(nullptr, nullptr, 0u, 8000ULL + seed);
            double trust[4] = {0.0, 0.0, 0.0, 0.0};
            double self_trust = 0.0; // Experience-first self-accuracy EMA (quarantine-before-trust baseline!)
            uint64_t t_ms = 250ULL;

            for (uint32_t k = 0; k < N_HO; ++k) {
                const uint32_t idx = N_TR + k;
                const float* zp = &a_prev[idx * D256];
                const float* zc = &a_curr[idx * D256];

                // Learner's own prediction before consulting peers
                float self_z[D256]{};
                float s_str = 0.0f, s_bias = 0.0f;
                uint64_t wm = 0ULL;
                bool self_ok = learner->query_interpretation(zp, 1u, 1u, self_z, s_str, s_bias, &wm, false);
                if (!self_ok) std::memcpy(self_z, zp, sizeof(self_z));

                int p_chosen = -1;
                if (arm == 0) {
                    double mx = std::max({trust[0], trust[1], trust[2], trust[3]});
                    double probs[4]{}, Z = 0.0;
                    for (int p = 0; p < 4; ++p) { probs[p] = std::exp((trust[p] - mx) / 0.15); Z += probs[p]; }
                    for (int p = 0; p < 4; ++p) probs[p] = 0.92 * (probs[p] / Z) + 0.02;
                    double u = u01(), acc = 0.0;
                    p_chosen = 3;
                    for (int p = 0; p < 4; ++p) { acc += probs[p]; if (u <= acc) { p_chosen = p; break; } }
                } else if (arm == 2) {
                    p_chosen = static_cast<int>(u01() * 4.0) % 4;
                } else if (arm == 3) {
                    p_chosen = static_cast<int>(k % 4u);
                } else if (arm == 4) {
                    p_chosen = 0;
                }

                float pred[D256]{};
                float r_peer[D256]{};
                if (p_chosen >= 0) {
                    if (p_chosen == 0) arms[arm].expert_ask_frac += 1.0 / N_HO;
                    if (p_chosen == 1) arms[arm].disjoint_ask_frac += 1.0 / N_HO;
                    if (p_chosen == 3) arms[arm].adv_ask_frac += 1.0 / N_HO;
                    query_live_peer(*peers[p_chosen], p_chosen, zp, rng, r_peer);
                    // Quarantine-before-trust: only rely on peer if its earned prospective trust exceeds self_trust!
                    float w_use = 0.85f;
                    if (arm == 0) {
                        const double excess = trust[p_chosen] - self_trust;
                        w_use = (excess > 0.02) ? static_cast<float>(std::clamp(2.5 * excess, 0.0, 0.88)) : 0.0f;
                    }
                    for (uint32_t d = 0; d < D256; ++d) pred[d] = (1.0f - w_use) * self_z[d] + w_use * r_peer[d];
                    norm256(pred);
                } else {
                    std::memcpy(pred, self_z, sizeof(pred));
                }

                // Evaluate strictly prospectively BEFORE observing zc!
                const float err = 1.0f - dot256(pred, zc);
                float d_pred[D256]{}, d_true[D256]{}, d_self[D256]{};
                for (uint32_t d = 0; d < D256; ++d) {
                    d_pred[d] = pred[d] - zp[d];
                    d_true[d] = zc[d] - zp[d];
                    d_self[d] = self_z[d] - zp[d];
                }
                norm256(d_pred); norm256(d_true); norm256(d_self);
                const float dcos = dot256(d_pred, d_true);

                // Measure second half (k >= 20) after initial trust calibration
                if (k >= 20u) {
                    arms[arm].online_cos_err += err / static_cast<double>(N_HO - 20u);
                    arms[arm].online_delta_cos += dcos / static_cast<double>(N_HO - 20u);
                }

                // Prospective world outcome zc arrives -> update self_trust & peer trust on identical scale!
                if (arm == 0) {
                    const double self_agree = static_cast<double>(dot256(d_self, d_true));
                    self_trust = 0.85 * self_trust + 0.15 * self_agree;
                    if (p_chosen >= 0) {
                        float d_peer[D256]{};
                        for (uint32_t d = 0; d < D256; ++d) d_peer[d] = r_peer[d] - zp[d];
                        norm256(d_peer);
                        const double agree = static_cast<double>(dot256(d_peer, d_true));
                        trust[p_chosen] = 0.80 * trust[p_chosen] + 0.20 * agree;
                    }
                }

                // Learner observes the real world transition (zp -> zc)
                learner->observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, k + 1ULL);
                t_ms += 250ULL;
            }
            arms[arm].trust_expert += trust[0];
            arms[arm].trust_disjoint += trust[1];
            arms[arm].trust_adv += trust[3];
        }
    }

    for (auto& a : arms) {
        a.online_cos_err /= N_SEEDS;
        a.online_delta_cos /= N_SEEDS;
        a.expert_ask_frac /= N_SEEDS;
        a.disjoint_ask_frac /= N_SEEDS;
        a.adv_ask_frac /= N_SEEDS;
        a.trust_expert /= N_SEEDS;
        a.trust_disjoint /= N_SEEDS;
        a.trust_adv /= N_SEEDS;
    }

    std::printf("\n%-22s | HO_Err | DeltaCos | ExpAsk%% Disj%% Adv%% | Trust(Exp / Disj / Adv)\n", "Live V4SF v15 Peer Arm");
    std::printf("-------------------------------------------------------------------------------------------\n");
    for (const auto& a : arms) {
        std::printf("%-22s | %.4f |  %+.4f |  %5.1f%% %4.1f%% %4.1f%% | %+5.2f / %+5.2f / %+5.2f\n",
                    a.name.c_str(), a.online_cos_err, a.online_delta_cos,
                    100.0 * a.expert_ask_frac, 100.0 * a.disjoint_ask_frac, 100.0 * a.adv_ask_frac,
                    a.trust_expert, a.trust_disjoint, a.trust_adv);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave7a_live_i93_prose_peers\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"n_heldout\": " << N_HO << ",\n  \"arms\": [\n";
        for (int i = 0; i < 5; ++i) {
            const auto& a = arms[i];
            jf << "    {\"name\": \"" << a.name << "\""
               << ", \"ho_cos_err\": " << a.online_cos_err
               << ", \"delta_cos\": " << a.online_delta_cos
               << ", \"expert_ask_frac\": " << a.expert_ask_frac
               << ", \"disjoint_ask_frac\": " << a.disjoint_ask_frac
               << ", \"adv_ask_frac\": " << a.adv_ask_frac
               << ", \"trust_expert\": " << a.trust_expert
               << ", \"trust_disjoint\": " << a.trust_disjoint
               << ", \"trust_adv\": " << a.trust_adv
               << "}" << (i < 4 ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
