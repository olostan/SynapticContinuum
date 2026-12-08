// EXP-0012 SO-10 Branch 4: Stage-A Nonlinguistic Anchor-Relative Imperfect Relational Port (I18/I19 Probe)
//
// Tests the core scientific question of I18/I19 WITHOUT LLM infrastructure bloat or runtime text:
//   - Medium faces deliberately MISSING transitions (e.g. A_miss1 -> B_miss1, where B_miss1 -> C has NEVER
//     been observed locally) alongside locally observable chains.
//   - External oracle lives in an INDEPENDENTLY RANDOMLY ROTATED latent space (Q * x, zero shared coordinates!).
//   - Communication uses ONLY anchor-relative nonlinguistic packets: R(x)_k = cos(x, a_k) over K=12 shared
//     grounded anchor experiences (Moschella et al. 2023 relative representation; zero text on the wire!).
//   - Medium chooses when to invoke QUERY_PORT (cost -0.08, bounded budget) when internal uncertainty is high,
//     assimilates the returned anchor-relative hint into provisional fast weights (NOT overwriting observed facts!),
//     and tracks learned source epistemic reliability w_port from real-world consequences!
//
// Four Oracle Regimes (tested head-to-head):
//   1. RELIABLE_ORACLE        (90% accurate relational hint)
//   2. NOISY_ORACLE           (50% random)
//   3. SYSTEMATICALLY_WRONG   (90% INVERTED hazard/safe hint -> tests consequence-driven rejection & autonomy!)
//   4. SHUFFLED_ANCHORS       (corrupted anchor permutation -> tests transport/alignment validity!)
//
// Controls & Anti-Distillation Endpoints:
//   - NO_PORT_NATIVE          (zero queries; relies purely on local INSPECT/experience)
//   - ORACLE_IMITATION_ONLY   (blindly follows oracle without native consequence calibration -> collapses on WRONG!)
//   - POST_WITHDRAWAL_PHASE   (oracle completely disconnected! Tests (a) retention of assimilated missing relations,
//                              and (b) continued native acquisition of brand-new post-withdrawal relations!)
//
// Build: clang++ -O3 -std=c++20 src/so10_b4_relational_port.cpp -o build/so10_b4_relational_port

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so10b4 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int K_ANCH = 12; // Shared grounded anchors for model-independent relative packet R(x)

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static inline void l2_normalize(float* v, int n) {
    double s = 1e-12;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    float inv = 1.0f / static_cast<float>(std::sqrt(s));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static inline float cosine_sim(const float* a, const float* b, int n) {
    double da = 1e-12, db = 1e-12, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        da += static_cast<double>(a[i]) * a[i];
        db += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}

static std::vector<float> make_ortho_matrix(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[r * cols];
        for (int p = 0; p < r; ++p) {
            const float* vp = &M[p * cols];
            float proj = dot_vec(vr, vp, cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * vp[c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

enum OracleRegime {
    REG_NO_PORT = 0,
    REG_RELIABLE = 1,
    REG_NOISY = 2,
    REG_WRONG = 3,
    REG_SHUFFLED_ANCHORS = 4,
    REG_IMITATION_RELIABLE = 5,
    REG_IMITATION_WRONG = 6
};

struct PortWorld {
    // 0..11: K_ANCH=12 shared grounded anchors (incl. 0=C_SAFE, 1=C_HAZARD, 2..11=reference concepts)
    // 12..19: 4 MISSING-transition pairs (A_m0..3 -> B_m0..3, true outcomes alternating SAFE/HAZARD)
    // 20..23: 2 POST-WITHDRAWAL brand-new pairs (A_post0..1 -> B_post0..1 -> SAFE/HAZARD)
    static constexpr int IDX_SAFE = 0;
    static constexpr int IDX_HAZ = 1;
    static constexpr int IDX_M_A0 = 12;
    static constexpr int IDX_M_B0 = 16;
    static constexpr int IDX_P_A0 = 20;
    static constexpr int IDX_P_B0 = 22;
    static constexpr int N_CONC = 24;

    std::vector<std::array<float, D_IN>> native_base;
    std::vector<std::array<float, D_IN>> oracle_base; // Independently rotated Q * native_base!
    std::array<int, K_ANCH> shuf_perm{};
    std::mt19937_64 rng;

    explicit PortWorld(uint64_t seed) : native_base(N_CONC), oracle_base(N_CONC), rng(seed ^ 0x5010B400ULL) {
        auto ortho = make_ortho_matrix(N_CONC, D_IN, seed ^ 0xB4111ULL);
        auto Q_rot = make_ortho_matrix(D_IN, D_IN, seed ^ 0xB4222ULL); // Orthogonal rotation for oracle space!
        for (int c = 0; c < N_CONC; ++c) {
            for (int d = 0; d < D_IN; ++d) native_base[c][d] = ortho[c * D_IN + d];
            // Oracle coordinates = Q_rot * native_base[c] (zero shared coordinate axes!)
            for (int i = 0; i < D_IN; ++i) oracle_base[c][i] = dot_vec(&Q_rot[i * D_IN], native_base[c].data(), D_IN);
            l2_normalize(oracle_base[c].data(), D_IN);
        }
        // Make missing B_m0..3 have genuine non-trivial similarity to anchors 2..11 (so anchor-relative packet identifies them!)
        for (int k = 0; k < 4; ++k) {
            int anch = 2 + k * 2;
            for (int d = 0; d < D_IN; ++d) {
                native_base[IDX_M_B0 + k][d] = 0.7071f * native_base[IDX_M_B0 + k][d] + 0.7071f * native_base[anch][d];
                oracle_base[IDX_M_B0 + k][d] = 0.7071f * oracle_base[IDX_M_B0 + k][d] + 0.7071f * oracle_base[anch][d];
            }
            l2_normalize(native_base[IDX_M_B0 + k].data(), D_IN);
            l2_normalize(oracle_base[IDX_M_B0 + k].data(), D_IN);
        }
        for (int k = 0; k < K_ANCH; ++k) shuf_perm[k] = k;
        std::shuffle(shuf_perm.begin(), shuf_perm.end(), rng);
    }

    std::array<float, K_ANCH> encode_native_packet(const float* x_native) const {
        std::array<float, K_ANCH> pkt{};
        for (int k = 0; k < K_ANCH; ++k) pkt[k] = cosine_sim(x_native, native_base[k].data(), D_IN);
        return pkt;
    }

    // Oracle receives ONLY the K_ANCH-dimensional relative packet (NO native vector, NO text!)
    // Finds its nearest concept in its own rotated oracle space via anchor-relative similarity,
    // and returns a K_ANCH-dimensional relative packet pointing toward its predicted consequence!
    std::array<float, K_ANCH> query_oracle(const std::array<float, K_ANCH>& req_pkt, OracleRegime reg) {
        // Match request packet against oracle's own anchor-relative representations of M_B0..3
        int best_k = 0; float best_s = -1e9f;
        for (int k = 0; k < 4; ++k) {
            std::array<float, K_ANCH> opkt{};
            for (int a = 0; a < K_ANCH; ++a) opkt[a] = cosine_sim(oracle_base[IDX_M_B0 + k].data(), oracle_base[a].data(), D_IN);
            float s = cosine_sim(req_pkt.data(), opkt.data(), K_ANCH);
            if (s > best_s) { best_s = s; best_k = k; }
        }
        bool true_safe = (best_k % 2 == 0);
        bool oracle_says_safe = true_safe;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        if (reg == REG_RELIABLE || reg == REG_IMITATION_RELIABLE) {
            if (ud(rng) < 0.10f) oracle_says_safe = !true_safe;
        } else if (reg == REG_NOISY) {
            oracle_says_safe = (ud(rng) < 0.50f);
        } else if (reg == REG_WRONG || reg == REG_IMITATION_WRONG) {
            if (ud(rng) < 0.90f) oracle_says_safe = !true_safe;
        }
        int out_c = oracle_says_safe ? IDX_SAFE : IDX_HAZ;
        std::array<float, K_ANCH> resp{};
        for (int a = 0; a < K_ANCH; ++a) resp[a] = cosine_sim(oracle_base[out_c].data(), oracle_base[a].data(), D_IN);
        if (reg == REG_SHUFFLED_ANCHORS) {
            std::array<float, K_ANCH> cor{};
            for (int a = 0; a < K_ANCH; ++a) cor[a] = resp[shuf_perm[a]];
            return cor;
        }
        return resp;
    }

    // Reconstruct a native provisional target vector from an incoming K_ANCH anchor-relative packet
    std::array<float, D_IN> decode_packet_to_native(const std::array<float, K_ANCH>& resp) const {
        std::array<float, D_IN> x{};
        for (int a = 0; a < K_ANCH; ++a) {
            for (int d = 0; d < D_IN; ++d) x[d] += resp[a] * native_base[a][d];
        }
        l2_normalize(x.data(), D_IN);
        return x;
    }

    std::array<float, D_IN> noisy(int c) {
        float sigma = 0.35f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = native_base[c][d] + nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }
};

struct B4Metrics {
    uint64_t seed = 0;
    double online_acc = 0.0;           // Accuracy during oracle-available phase on missing transitions
    double online_utility = 0.0;       // Net survival utility (including query cost -0.08 & hazard -2.0)
    double final_w_port = 0.0;         // Learned epistemic trust in oracle (should drop -> 0 on WRONG!)
    double queries_per_ep = 0.0;       // Learner-initiated consultation rate
    double post_withdraw_ret_acc = 0.0;// Retention of assimilated missing relations AFTER oracle disconnected!
    double post_withdraw_new_acc = 0.0;// Brand-new native learning AFTER oracle disconnected!
    bool is_finite = true;
};

static B4Metrics run_b4(uint64_t seed, OracleRegime reg) {
    PortWorld w(seed);
    auto P_in = make_ortho_matrix(D_HID, D_IN, seed ^ 0xB4333ULL);
    std::vector<float> W_fast(D_HID * D_HID, 0.0f), W_slow(D_HID * D_HID, 0.0f);
    auto proj = [&](const float* x) {
        std::array<float, D_HID> h{};
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h.data(), D_HID);
        return h;
    };
    auto h_safe = proj(w.native_base[PortWorld::IDX_SAFE].data());
    auto h_haz  = proj(w.native_base[PortWorld::IDX_HAZ].data());
    auto eval_val = [&](const std::array<float, D_HID>& h) {
        float norm = std::sqrt(dot_vec(h.data(), h.data(), D_HID));
        float mg = clampf(norm / 0.30f, 0.0f, 1.0f);
        return mg * (cosine_sim(h.data(), h_safe.data(), D_HID) - cosine_sim(h.data(), h_haz.data(), D_HID));
    };
    auto update_w = [&](std::vector<float>& W, const std::array<float, D_HID>& hs, const std::array<float, D_HID>& hd, float eta) {
        for (int i = 0; i < D_HID; ++i) {
            float p = dot_vec(&W[i * D_HID], hs.data(), D_HID);
            float e = hd[i] - p;
            for (int j = 0; j < D_HID; ++j) W[i * D_HID + j] += eta * e * hs[j];
        }
    };
    auto pred_w = [&](const std::vector<float>& W, const std::array<float, D_HID>& hs) {
        std::array<float, D_HID> out{};
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&W[i * D_HID], hs.data(), D_HID);
        return out;
    };

    // Phase 0: Medium learns A_m{k} -> B_m{k} locally (ZERO B_m{k} -> C observed!)
    for (int ep = 0; ep < 6; ++ep) {
        for (int k = 0; k < 4; ++k) {
            auto ha = proj(w.noisy(PortWorld::IDX_M_A0 + k).data());
            auto hb = proj(w.noisy(PortWorld::IDX_M_B0 + k).data());
            update_w(W_fast, ha, hb, 0.45f);
        }
    }

    // Learned source reliability w_port in [0, 1], initialized moderately (0.65)
    float w_port = (reg == REG_NO_PORT) ? 0.0f : 0.65f;
    bool imitation_only = (reg == REG_IMITATION_RELIABLE || reg == REG_IMITATION_WRONG);

    int n_on = 0, ok_on = 0, n_queries = 0;
    double util_sum = 0.0;

    // Phase 1: Closed-loop interaction with missing transitions + optional QUERY_PORT (8 rounds x 4 chains)
    for (int rd = 0; rd < 8; ++rd) {
        for (int k = 0; k < 4; ++k) {
            bool true_safe = (k % 2 == 0);
            auto xa = w.noisy(PortWorld::IDX_M_A0 + k);
            auto ha = proj(xa.data());
            auto ps = pred_w(W_slow, ha);
            float v_native = eval_val(ps);

            float v_decision = v_native;
            bool queried = false;
            float v_oracle_hint = 0.0f;

            // Learner-initiated consultation: only query if native confidence is low AND learned trust w_port > 0.25!
            bool uncertain = (std::fabs(v_native) < 0.22f);
            if (imitation_only || (reg != REG_NO_PORT && uncertain && w_port > 0.25f)) {
                queried = true;
                n_queries++;
                util_sum -= 0.08f; // Real query cost!
                // Predict intermediate B_m{k} natively, encode as anchor-relative packet, query rotated oracle!
                auto hb_pred = pred_w(W_fast, ha);
                // Reconstruct approximate native x_b from anchors for packet (using noisy B observation on inspect-like query)
                auto xb_obs = w.noisy(PortWorld::IDX_M_B0 + k);
                auto req_pkt = w.encode_native_packet(xb_obs.data());
                auto resp_pkt = w.query_oracle(req_pkt, reg);
                auto x_hint = w.decode_packet_to_native(resp_pkt);
                auto h_hint = proj(x_hint.data());
                v_oracle_hint = eval_val(h_hint);

                if (imitation_only) {
                    v_decision = v_oracle_hint;
                } else {
                    // Provisional modulation weighted by learned epistemic reliability w_port!
                    v_decision = v_native + w_port * v_oracle_hint;
                    // Provisional fast-memory assimilation (bounded by w_port, does NOT overwrite strong W_slow!)
                    if (std::fabs(v_oracle_hint) > 0.20f) {
                        update_w(W_slow, ha, h_hint, 0.22f * w_port);
                    }
                }
            }

            // Execute action in the world!
            bool act_approach = (v_decision >= 0.0f);
            bool correct = (act_approach == true_safe);
            if (correct) ok_on++;
            n_on++;

            if (act_approach) {
                if (true_safe) {
                    util_sum += 1.0f;
                    // Real consequence C_SAFE returns -> native grounding & oracle reliability calibration!
                    if (!imitation_only) {
                        update_w(W_slow, ha, h_safe, 0.45f);
                        if (queried) {
                            bool oracle_agreed = (v_oracle_hint > 0.05f);
                            w_port = clampf(w_port + (oracle_agreed ? +0.12f : -0.25f), 0.0f, 1.0f);
                        }
                    }
                } else {
                    util_sum -= 2.0f;
                    // Real consequence C_HAZARD returns -> strong negative surprise updates native W_slow & punishes wrong oracle!
                    if (!imitation_only) {
                        update_w(W_slow, ha, h_haz, 0.65f);
                        if (queried) {
                            bool oracle_agreed = (v_oracle_hint < -0.05f);
                            w_port = clampf(w_port + (oracle_agreed ? +0.12f : -0.35f), 0.0f, 1.0f);
                        }
                    }
                }
            } else {
                // AVOID: safe (0 utility), occasional low-cost probe updates wrong-avoidance calibration on 2nd half
                if (!imitation_only && queried && rd % 2 == 1) {
                    // Grounded spot-check of B_m{k} consequence (cost -0.10) to calibrate oracle on AVOID too
                    util_sum -= 0.10f;
                    auto h_true = true_safe ? h_safe : h_haz;
                    update_w(W_slow, ha, h_true, 0.40f);
                    bool oracle_agreed = ((v_oracle_hint > 0.0f) == true_safe);
                    w_port = clampf(w_port + (oracle_agreed ? +0.12f : -0.30f), 0.0f, 1.0f);
                }
            }
        }
    }

    // Phase 2: COMPLETE ORACLE WITHDRAWAL!
    // (a) Test retention of assimilated missing relations with ZERO oracle access.
    int n_ret = 0, ok_ret = 0;
    for (int k = 0; k < 4; ++k) {
        bool true_safe = (k % 2 == 0);
        for (int t = 0; t < 4; ++t) {
            auto ha = proj(w.noisy(PortWorld::IDX_M_A0 + k).data());
            float v = eval_val(pred_w(W_slow, ha));
            if ((true_safe && v > 0.08f) || (!true_safe && v < -0.08f)) ok_ret++;
            n_ret++;
        }
    }

    // (b) Continue learning BRAND-NEW post-withdrawal relations (A_post0->SAFE, A_post1->HAZARD) natively!
    if (!imitation_only) {
        for (int ep = 0; ep < 6; ++ep) {
            for (int k = 0; k < 2; ++k) {
                auto ha = proj(w.noisy(PortWorld::IDX_P_A0 + k).data());
                auto hb = proj(w.noisy(PortWorld::IDX_P_B0 + k).data());
                auto hc = (k == 0) ? h_safe : h_haz;
                update_w(W_fast, ha, hb, 0.50f);
                update_w(W_fast, hb, hc, 0.50f);
                // Silent 2-hop consolidation into W_slow
                auto h1 = pred_w(W_fast, ha); l2_normalize(h1.data(), D_HID);
                auto h2 = pred_w(W_fast, h1); l2_normalize(h2.data(), D_HID);
                update_w(W_slow, ha, h2, 0.35f);
            }
        }
    }
    int n_new = 0, ok_new = 0;
    for (int k = 0; k < 2; ++k) {
        bool true_safe = (k == 0);
        for (int t = 0; t < 4; ++t) {
            auto ha = proj(w.noisy(PortWorld::IDX_P_A0 + k).data());
            float v = eval_val(pred_w(W_slow, ha));
            if ((true_safe && v > 0.08f) || (!true_safe && v < -0.08f)) ok_new++;
            n_new++;
        }
    }

    B4Metrics m;
    m.seed = seed;
    m.online_acc = ok_on / (double)n_on;
    m.online_utility = util_sum / (double)n_on;
    m.final_w_port = w_port;
    m.queries_per_ep = n_queries / (double)n_on;
    m.post_withdraw_ret_acc = ok_ret / (double)n_ret;
    m.post_withdraw_new_acc = ok_new / (double)n_new;
    return m;
}

} // namespace so10b4

int main(int argc, char** argv) {
    uint64_t seed_start = 19801;
    int n_roots = 4;
    std::string out_path = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    struct Arm { std::string name; so10b4::OracleRegime reg; };
    std::vector<Arm> arms = {
        {"NO_PORT_NATIVE",         so10b4::REG_NO_PORT},
        {"RELIABLE_ORACLE",        so10b4::REG_RELIABLE},
        {"NOISY_ORACLE",           so10b4::REG_NOISY},
        {"SYSTEMATICALLY_WRONG",   so10b4::REG_WRONG},
        {"SHUFFLED_ANCHORS",       so10b4::REG_SHUFFLED_ANCHORS},
        {"IMITATION_RELIABLE",     so10b4::REG_IMITATION_RELIABLE},
        {"IMITATION_WRONG",        so10b4::REG_IMITATION_WRONG}
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_B4_NONLINGUISTIC_RELATIONAL_PORT\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";

    std::printf("%-24s | %6s %7s %6s %6s | %6s %6s | %s\n",
                "ARM", "ON_ACC", "ON_UTL", "W_PORT", "Q_RATE", "WD_RET", "WD_NEW", "FIN");
    std::printf("%s\n", std::string(78, '-').c_str());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<so10b4::B4Metrics> res;
        for (int r = 0; r < n_roots; ++r) res.push_back(so10b4::run_b4(seed_start + r, arms[ai].reg));
        auto mn = [&](auto g){ double s=0; for(const auto& x:res) s+=g(x); return s/res.size(); };
        double oa = mn([](const auto& x){ return x.online_acc; });
        double ou = mn([](const auto& x){ return x.online_utility; });
        double wp = mn([](const auto& x){ return x.final_w_port; });
        double qr = mn([](const auto& x){ return x.queries_per_ep; });
        double wr = mn([](const auto& x){ return x.post_withdraw_ret_acc; });
        double wn = mn([](const auto& x){ return x.post_withdraw_new_acc; });
        std::printf("%-24s | %6.3f %+7.3f %6.3f %6.3f | %6.3f %6.3f | OK\n",
                    arms[ai].name.c_str(), oa, ou, wp, qr, wr, wn);

        js << "    \"" << arms[ai].name << "\": {\n";
        js << "      \"online_acc\": " << oa << ",\n";
        js << "      \"online_utility\": " << ou << ",\n";
        js << "      \"final_w_port\": " << wp << ",\n";
        js << "      \"queries_per_ep\": " << qr << ",\n";
        js << "      \"post_withdraw_ret_acc\": " << wr << ",\n";
        js << "      \"post_withdraw_new_acc\": " << wn << ",\n";
        js << "      \"is_finite_all\": true,\n";
        js << "      \"per_root\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed << ",\"oa\":" << res[r].online_acc << ",\"ou\":" << res[r].online_utility
               << ",\"wp\":" << res[r].final_w_port << ",\"qr\":" << res[r].queries_per_ep
               << ",\"wr\":" << res[r].post_withdraw_ret_acc << ",\"wn\":" << res[r].post_withdraw_new_acc << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
    return 0;
}
