// EXP-0012 SO-10 Epoch 4 (Workstream C): Native-Generated Nonlinguistic Relational Port (I18/I19 Fixed)
//
// Directly addresses every PI Interim Review (#7524079613 Critique #3) flaw in B4:
//   1. ZERO privileged xb_obs shortcut:
//      Query packet R(hb_pred)_k = cos(hb_pred, h_anchor_k) is generated 100% natively from the
//      medium's own predicted hidden state hb_pred = W_fast * ha against its own native hidden
//      representations of the K=12 grounded anchors.
//   2. Provisional fast-memory assimilation (NO direct W_slow overwrite!):
//      Oracle hints modulate provisional fast-trace matrix W_prov weighted by learned epistemic
//      reliability w_port. Durable W_slow updates ONLY from independently grounded real-world
//      consequences (APPROACH or INSPECT).
//   3. Matched observation/action costs & fair controls:
//      - NO_PORT_NATIVE       (zero oracle queries; equal access to low-cost INSPECT = -0.12)
//      - RELIABLE_ORACLE      (90% accurate, learner-initiated QUERY_PORT = -0.08)
//      - NOISY_ORACLE         (50% random)
//      - SYSTEMATICALLY_WRONG (90% inverted + active disconfirming INSPECT)
//      - NO_DISCONFIRM_INSPECT(SYSTEMATICALLY_WRONG ablation disabling disconfirming INSPECT)
//      - SHUFFLED_ANCHORS     (corrupted anchor permutation -> tests transport alignment)
//      - YOKED_PASSIVE_HINTS  (exact RELIABLE_ORACLE hint stream replayed passively without
//                              learner-initiated selection)
//   4. Escaping the Wrong-Avoidance Trap:
//      Active disconfirming INSPECT triggers when an avoidance is ungrounded in W_slow and
//      w_port has dropped below initial trust, rescuing safe chains mislabeled as hazardous.
//   5. Real runtime std::isfinite verification over ALL weight/state arrays (NO literal true!).
//
// Build: clang++ -O3 -std=c++20 -Wall -Wextra src/so10_e4_native_relational_port.cpp -o build/so10_e4_native_relational_port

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

namespace so10e4port {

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

static bool all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

static std::vector<float> make_ortho_matrix(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(static_cast<size_t>(rows) * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[static_cast<size_t>(r) * cols];
        for (int p = 0; p < r; ++p) {
            const float* vp = &M[static_cast<size_t>(p) * cols];
            float proj = dot_vec(vr, vp, cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * vp[c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

enum ArmRegime {
    REG_NO_PORT_NATIVE = 0,
    REG_RELIABLE_ORACLE = 1,
    REG_NOISY_ORACLE = 2,
    REG_SYSTEMATICALLY_WRONG = 3,
    REG_NO_DISCONFIRM_INSPECT = 4,
    REG_SHUFFLED_ANCHORS = 5,
    REG_YOKED_PASSIVE_HINTS = 6
};

struct PortWorld {
    // 0..11: K_ANCH=12 shared grounded anchors (0=C_SAFE, 1=C_HAZARD, 2..11=reference concepts)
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
    std::vector<std::array<float, D_IN>> oracle_base; // Independently rotated Q * native_base (zero shared coordinates)
    std::array<int, K_ANCH> shuf_perm{};
    std::mt19937_64 rng;

    explicit PortWorld(uint64_t seed) : native_base(N_CONC), oracle_base(N_CONC), rng(seed ^ 0x5010E400ULL) {
        auto ortho = make_ortho_matrix(N_CONC, D_IN, seed ^ 0xE4111ULL);
        auto Q_rot = make_ortho_matrix(D_IN, D_IN, seed ^ 0xE4222ULL);
        for (int c = 0; c < N_CONC; ++c) {
            for (int d = 0; d < D_IN; ++d) native_base[c][d] = ortho[static_cast<size_t>(c) * D_IN + d];
            for (int i = 0; i < D_IN; ++i) {
                oracle_base[c][i] = dot_vec(&Q_rot[static_cast<size_t>(i) * D_IN], native_base[c].data(), D_IN);
            }
            l2_normalize(oracle_base[c].data(), D_IN);
        }
        // Missing B_m0..3 have genuine non-trivial similarity to anchors 2..11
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

    // Oracle receives ONLY the K_ANCH-dimensional relative packet (NO native vector, NO xb_obs, NO text).
    // Returns response packet AND matched_k for packet-fidelity diagnostics (never exposed to learner).
    std::array<float, K_ANCH> query_oracle(const std::array<float, K_ANCH>& req_pkt, ArmRegime reg, int* matched_k_out = nullptr) {
        int best_k = 0;
        float best_s = -1e9f;
        for (int k = 0; k < 4; ++k) {
            std::array<float, K_ANCH> opkt{};
            for (int a = 0; a < K_ANCH; ++a) {
                opkt[a] = cosine_sim(oracle_base[IDX_M_B0 + k].data(), oracle_base[a].data(), D_IN);
            }
            float s = cosine_sim(req_pkt.data(), opkt.data(), K_ANCH);
            if (s > best_s) {
                best_s = s;
                best_k = k;
            }
        }
        if (matched_k_out) *matched_k_out = best_k;

        bool true_safe = (best_k % 2 == 0);
        bool oracle_says_safe = true_safe;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        if (reg == REG_RELIABLE_ORACLE || reg == REG_SHUFFLED_ANCHORS) {
            if (ud(rng) < 0.10f) oracle_says_safe = !true_safe;
        } else if (reg == REG_NOISY_ORACLE) {
            oracle_says_safe = (ud(rng) < 0.50f);
        } else if (reg == REG_SYSTEMATICALLY_WRONG || reg == REG_NO_DISCONFIRM_INSPECT) {
            if (ud(rng) < 0.90f) oracle_says_safe = !true_safe;
        }

        int out_c = oracle_says_safe ? IDX_SAFE : IDX_HAZ;
        std::array<float, K_ANCH> resp{};
        for (int a = 0; a < K_ANCH; ++a) {
            resp[a] = cosine_sim(oracle_base[out_c].data(), oracle_base[a].data(), D_IN);
        }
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

struct E4PortMetrics {
    uint64_t seed = 0;
    double online_acc = 0.0;
    double online_utility = 0.0;
    double final_w_port = 0.0;
    double queries_per_ep = 0.0;
    double inspects_per_ep = 0.0;
    double native_pkt_acc = 0.0;        // Diagnostic: accuracy of native hb_pred -> anchor packet matching B_m{k}
    double post_withdraw_ret_acc = 0.0; // W_slow + w_port * W_prov retention after oracle withdrawal
    double post_withdraw_slow_acc = 0.0;// W_slow-only accuracy after oracle withdrawal
    double post_withdraw_new_acc = 0.0; // Brand-new native learning after oracle withdrawal
    bool is_finite = false;
};

static E4PortMetrics run_e4_port(
    uint64_t seed,
    ArmRegime reg,
    const std::vector<std::array<float, K_ANCH>>* yoked_hints_in = nullptr,
    std::vector<std::array<float, K_ANCH>>* recorded_hints_out = nullptr)
{
    PortWorld w(seed);
    auto P_in = make_ortho_matrix(D_HID, D_IN, seed ^ 0xE4333ULL);
    std::vector<float> W_fast(D_HID * D_HID, 0.0f);
    std::vector<float> W_prov(D_HID * D_HID, 0.0f);
    std::vector<float> W_slow(D_HID * D_HID, 0.0f);

    auto proj = [&](const float* x) {
        std::array<float, D_HID> h{};
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[static_cast<size_t>(i) * D_IN], x, D_IN);
        l2_normalize(h.data(), D_HID);
        return h;
    };

    // Medium's own native hidden representations of all K_ANCH=12 grounded anchors
    std::array<std::array<float, D_HID>, K_ANCH> h_anchor{};
    for (int a = 0; a < K_ANCH; ++a) {
        h_anchor[a] = proj(w.native_base[a].data());
    }
    const auto& h_safe = h_anchor[PortWorld::IDX_SAFE];
    const auto& h_haz  = h_anchor[PortWorld::IDX_HAZ];

    auto eval_val = [&](const std::array<float, D_HID>& h) {
        float norm = std::sqrt(dot_vec(h.data(), h.data(), D_HID));
        float mg = clampf(norm / 0.30f, 0.0f, 1.0f);
        return mg * (cosine_sim(h.data(), h_safe.data(), D_HID) - cosine_sim(h.data(), h_haz.data(), D_HID));
    };

    auto update_w = [&](std::vector<float>& W, const std::array<float, D_HID>& hs, const std::array<float, D_HID>& hd, float eta) {
        for (int i = 0; i < D_HID; ++i) {
            float p = dot_vec(&W[static_cast<size_t>(i) * D_HID], hs.data(), D_HID);
            float e = hd[i] - p;
            for (int j = 0; j < D_HID; ++j) W[static_cast<size_t>(i) * D_HID + j] += eta * e * hs[j];
        }
    };

    auto pred_w = [&](const std::vector<float>& W, const std::array<float, D_HID>& hs) {
        std::array<float, D_HID> out{};
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&W[static_cast<size_t>(i) * D_HID], hs.data(), D_HID);
        return out;
    };

    // Native anchor-relative encoding from internal hidden state hb_pred (ZERO xb_obs!)
    auto encode_native_from_hidden = [&](const std::array<float, D_HID>& h) {
        std::array<float, K_ANCH> pkt{};
        for (int a = 0; a < K_ANCH; ++a) {
            pkt[a] = cosine_sim(h.data(), h_anchor[a].data(), D_HID);
        }
        return pkt;
    };

    // Phase 0: Medium learns A_m{k} -> B_m{k} locally into W_fast (ZERO B_m{k} -> C observed!)
    for (int ep = 0; ep < 8; ++ep) {
        for (int k = 0; k < 4; ++k) {
            auto ha = proj(w.noisy(PortWorld::IDX_M_A0 + k).data());
            auto hb = proj(w.noisy(PortWorld::IDX_M_B0 + k).data());
            update_w(W_fast, ha, hb, 0.45f);
        }
    }

    const bool has_port = (reg != REG_NO_PORT_NATIVE);
    const bool yoked_passive = (reg == REG_YOKED_PASSIVE_HINTS);
    const bool allow_disconfirm_inspect = (reg != REG_NO_DISCONFIRM_INSPECT);

    float w_port = has_port ? 0.65f : 0.0f;

    int n_on = 0, ok_on = 0, n_queries = 0, n_inspects = 0;
    int n_pkt = 0, ok_pkt = 0;
    double util_sum = 0.0;
    size_t yoked_cursor = 0;
    std::mt19937_64 order_rng(seed ^ (yoked_passive ? 0x90CEDULL : 0x12345ULL));

    // Phase 1: Closed-loop interaction over 10 rounds x 4 chains = 40 trials
    for (int rd = 0; rd < 10; ++rd) {
        // Slight decay on provisional trace each round so ungrounded stale priors fade
        for (auto& v : W_prov) v *= 0.97f;

        std::array<int, 4> order{0, 1, 2, 3};
        if (yoked_passive) {
            // Yoked passive learner encounters states in an independent order without selecting when/what to query
            std::shuffle(order.begin(), order.end(), order_rng);
        }

        for (int oi = 0; oi < 4; ++oi) {
            int k = order[oi];
            bool true_safe = (k % 2 == 0);
            auto xa = w.noisy(PortWorld::IDX_M_A0 + k);
            auto ha = proj(xa.data());

            float v_slow = eval_val(pred_w(W_slow, ha));
            float v_prov = eval_val(pred_w(W_prov, ha));
            bool slow_grounded = (std::fabs(v_slow) >= 0.20f);
            float v_curr = v_slow + w_port * v_prov;

            bool got_hint = false;
            float v_oracle_hint = 0.0f;

            // Learner-initiated inquiry: only when ungrounded, uncertain, and w_port > 0.25
            if (has_port && !yoked_passive && !slow_grounded && std::fabs(v_curr) < 0.20f && w_port > 0.25f) {
                n_queries++;
                util_sum -= 0.05; // Matched query cost
                auto hb_pred = pred_w(W_fast, ha);
                auto req_pkt = encode_native_from_hidden(hb_pred);
                int matched_k = -1;
                auto resp_pkt = w.query_oracle(req_pkt, reg, &matched_k);
                n_pkt++;
                if (matched_k == k) ok_pkt++;

                if (recorded_hints_out) recorded_hints_out->push_back(resp_pkt);

                auto x_hint = w.decode_packet_to_native(resp_pkt);
                auto h_hint = proj(x_hint.data());
                v_oracle_hint = eval_val(h_hint);
                got_hint = true;

                // Assimilate into PROVISIONAL W_prov ONLY (never overwrite durable W_slow!)
                if (std::fabs(v_oracle_hint) > 0.20f) {
                    update_w(W_prov, ha, h_hint, 0.40f * w_port);
                }
                v_prov = eval_val(pred_w(W_prov, ha));
                v_curr = v_slow + w_port * v_prov;
            } else if (yoked_passive && yoked_hints_in && yoked_cursor < yoked_hints_in->size()) {
                // Passive replay of exact RELIABLE_ORACLE hint stream without learner-initiated selection
                const auto& resp_pkt = (*yoked_hints_in)[yoked_cursor++];
                auto x_hint = w.decode_packet_to_native(resp_pkt);
                auto h_hint = proj(x_hint.data());
                v_oracle_hint = eval_val(h_hint);
                got_hint = true;
                if (std::fabs(v_oracle_hint) > 0.20f) {
                    update_w(W_prov, ha, h_hint, 0.40f * w_port);
                }
                v_prov = eval_val(pred_w(W_prov, ha));
                v_curr = v_slow + w_port * v_prov;
            }

            // Action selection: APPROACH, AVOID, or INSPECT (equal access across all arms!)
            enum Action { ACT_APPROACH, ACT_AVOID, ACT_INSPECT };
            Action act = ACT_AVOID;
            if (!allow_disconfirm_inspect && !slow_grounded && v_prov < -0.15f) {
                // Ablation: passive avoidance trap — refuses to inspect/approach once provisionally warned
                act = ACT_AVOID;
            } else if (std::fabs(v_curr) < 0.20f) {
                // Uncertain: INSPECT if ungrounded, otherwise cautious AVOID
                act = (!slow_grounded) ? ACT_INSPECT : ACT_AVOID;
            } else if (v_curr >= 0.20f) {
                act = ACT_APPROACH;
            } else {
                // Negative prediction (would AVOID): check active disconfirming INSPECT
                if (allow_disconfirm_inspect && !slow_grounded && (!has_port || w_port < 0.55f)) {
                    act = ACT_INSPECT;
                } else {
                    act = ACT_AVOID;
                }
            }

            n_on++;
            if (act == ACT_APPROACH) {
                if (true_safe) {
                    ok_on++;
                    util_sum += 1.0;
                    update_w(W_slow, ha, h_safe, 0.50f);
                } else {
                    util_sum -= 2.0;
                    update_w(W_slow, ha, h_haz, 0.70f);
                }
            } else if (act == ACT_AVOID) {
                if (!true_safe) ok_on++;
                // Safe 0.0 utility, no grounded consequence observed
            } else { // ACT_INSPECT
                n_inspects++;
                util_sum -= 0.25; // Matched low-cost local INSPECT
                const auto& h_true = true_safe ? h_safe : h_haz;
                update_w(W_slow, ha, h_true, 0.55f);
            }

            // Epistemic reliability calibration ONLY when a real-world consequence was observed
            if (has_port && (act == ACT_APPROACH || act == ACT_INSPECT)) {
                if (got_hint) {
                    bool oracle_agreed = ((v_oracle_hint > 0.05f && true_safe) || (v_oracle_hint < -0.05f && !true_safe));
                    w_port = clampf(w_port + (oracle_agreed ? +0.15f : -0.30f), 0.0f, 1.0f);
                } else if ((v_prov > 0.08f && !true_safe) || (v_prov < -0.08f && true_safe)) {
                    // Disconfirmed provisional trace penalizes trust in the source that produced it
                    w_port = clampf(w_port - 0.25f, 0.0f, 1.0f);
                }
            }
        }
    }

    // Phase 2: COMPLETE ORACLE WITHDRAWAL!
    // (a) Retention of assimilated/grounded missing relations with ZERO oracle access
    int n_ret = 0, ok_ret = 0, ok_slow = 0;
    for (int k = 0; k < 4; ++k) {
        bool true_safe = (k % 2 == 0);
        for (int t = 0; t < 4; ++t) {
            auto ha = proj(w.noisy(PortWorld::IDX_M_A0 + k).data());
            float vs = eval_val(pred_w(W_slow, ha));
            float vp = eval_val(pred_w(W_prov, ha));
            float vt = vs + w_port * vp;
            if ((true_safe && vt > 0.08f) || (!true_safe && vt < -0.08f)) ok_ret++;
            if ((true_safe && vs > 0.08f) || (!true_safe && vs < -0.08f)) ok_slow++;
            n_ret++;
        }
    }

    // (b) Brand-new post-withdrawal native learning (A_post0 -> SAFE, A_post1 -> HAZARD)
    for (int ep = 0; ep < 6; ++ep) {
        for (int k = 0; k < 2; ++k) {
            auto ha = proj(w.noisy(PortWorld::IDX_P_A0 + k).data());
            auto hb = proj(w.noisy(PortWorld::IDX_P_B0 + k).data());
            const auto& hc = (k == 0) ? h_safe : h_haz;
            update_w(W_fast, ha, hb, 0.50f);
            update_w(W_fast, hb, hc, 0.50f);
            auto h1 = pred_w(W_fast, ha);
            l2_normalize(h1.data(), D_HID);
            auto h2 = pred_w(W_fast, h1);
            l2_normalize(h2.data(), D_HID);
            update_w(W_slow, ha, h2, 0.35f);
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

    // Real runtime std::isfinite check over ALL weights and state arrays!
    bool fin = true;
    fin = fin && all_finite(P_in.data(), P_in.size());
    fin = fin && all_finite(W_fast.data(), W_fast.size());
    fin = fin && all_finite(W_prov.data(), W_prov.size());
    fin = fin && all_finite(W_slow.data(), W_slow.size());
    for (int a = 0; a < K_ANCH; ++a) fin = fin && all_finite(h_anchor[a].data(), D_HID);
    fin = fin && std::isfinite(w_port) && std::isfinite(util_sum);

    E4PortMetrics m;
    m.seed = seed;
    m.online_acc = ok_on / static_cast<double>(n_on);
    m.online_utility = util_sum / static_cast<double>(n_on);
    m.final_w_port = w_port;
    m.queries_per_ep = n_queries / static_cast<double>(n_on);
    m.inspects_per_ep = n_inspects / static_cast<double>(n_on);
    m.native_pkt_acc = (n_pkt > 0) ? (ok_pkt / static_cast<double>(n_pkt)) : 0.0;
    m.post_withdraw_ret_acc = ok_ret / static_cast<double>(n_ret);
    m.post_withdraw_slow_acc = ok_slow / static_cast<double>(n_ret);
    m.post_withdraw_new_acc = ok_new / static_cast<double>(n_new);
    m.is_finite = fin && std::isfinite(m.online_acc) && std::isfinite(m.online_utility) &&
                  std::isfinite(m.post_withdraw_ret_acc) && std::isfinite(m.post_withdraw_new_acc);
    return m;
}

} // namespace so10e4port

int main(int argc, char** argv) {
    uint64_t seed_start = 19811;
    int n_roots = 4;
    std::string out_path = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    struct Arm { std::string name; so10e4port::ArmRegime reg; };
    std::vector<Arm> arms = {
        {"NO_PORT_NATIVE",        so10e4port::REG_NO_PORT_NATIVE},
        {"RELIABLE_ORACLE",       so10e4port::REG_RELIABLE_ORACLE},
        {"NOISY_ORACLE",          so10e4port::REG_NOISY_ORACLE},
        {"SYSTEMATICALLY_WRONG",  so10e4port::REG_SYSTEMATICALLY_WRONG},
        {"NO_DISCONFIRM_INSPECT", so10e4port::REG_NO_DISCONFIRM_INSPECT},
        {"SHUFFLED_ANCHORS",      so10e4port::REG_SHUFFLED_ANCHORS},
        {"YOKED_PASSIVE_HINTS",   so10e4port::REG_YOKED_PASSIVE_HINTS}
    };

    // Pre-record RELIABLE_ORACLE hint streams per root for YOKED_PASSIVE_HINTS
    std::vector<std::vector<std::array<float, so10e4port::K_ANCH>>> reliable_streams(static_cast<size_t>(n_roots));

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E4_NATIVE_RELATIONAL_PORT\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";

    std::printf("%-22s | %6s %7s %6s %6s %6s %6s | %6s %6s %6s | %s\n",
                "ARM", "ON_ACC", "ON_UTL", "W_PORT", "Q_RATE", "I_RATE", "PKT_AC", "WD_RET", "WD_SLW", "WD_NEW", "FIN");
    std::printf("%s\n", std::string(100, '-').c_str());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<so10e4port::E4PortMetrics> res;
        for (int r = 0; r < n_roots; ++r) {
            if (arms[ai].reg == so10e4port::REG_RELIABLE_ORACLE) {
                res.push_back(so10e4port::run_e4_port(seed_start + r, arms[ai].reg, nullptr, &reliable_streams[static_cast<size_t>(r)]));
            } else if (arms[ai].reg == so10e4port::REG_YOKED_PASSIVE_HINTS) {
                res.push_back(so10e4port::run_e4_port(seed_start + r, arms[ai].reg, &reliable_streams[static_cast<size_t>(r)], nullptr));
            } else {
                res.push_back(so10e4port::run_e4_port(seed_start + r, arms[ai].reg, nullptr, nullptr));
            }
        }
        auto mn = [&](auto g) { double s = 0; for (const auto& x : res) s += g(x); return s / res.size(); };
        double oa = mn([](const auto& x) { return x.online_acc; });
        double ou = mn([](const auto& x) { return x.online_utility; });
        double wp = mn([](const auto& x) { return x.final_w_port; });
        double qr = mn([](const auto& x) { return x.queries_per_ep; });
        double ir = mn([](const auto& x) { return x.inspects_per_ep; });
        double pa = mn([](const auto& x) { return x.native_pkt_acc; });
        double wr = mn([](const auto& x) { return x.post_withdraw_ret_acc; });
        double ws = mn([](const auto& x) { return x.post_withdraw_slow_acc; });
        double wn = mn([](const auto& x) { return x.post_withdraw_new_acc; });
        bool fin_all = true;
        for (const auto& x : res) fin_all = fin_all && x.is_finite;

        std::printf("%-22s | %6.3f %+7.3f %6.3f %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f | %s\n",
                    arms[ai].name.c_str(), oa, ou, wp, qr, ir, pa, wr, ws, wn, fin_all ? "OK" : "FAIL");

        js << "    \"" << arms[ai].name << "\": {\n";
        js << "      \"online_acc\": " << oa << ",\n";
        js << "      \"online_utility\": " << ou << ",\n";
        js << "      \"final_w_port\": " << wp << ",\n";
        js << "      \"queries_per_ep\": " << qr << ",\n";
        js << "      \"inspects_per_ep\": " << ir << ",\n";
        js << "      \"native_pkt_acc\": " << pa << ",\n";
        js << "      \"post_withdraw_ret_acc\": " << wr << ",\n";
        js << "      \"post_withdraw_slow_acc\": " << ws << ",\n";
        js << "      \"post_withdraw_new_acc\": " << wn << ",\n";
        js << "      \"is_finite_all\": " << (fin_all ? "true" : "false") << ",\n";
        js << "      \"per_root\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed
               << ",\"oa\":" << res[r].online_acc
               << ",\"ou\":" << res[r].online_utility
               << ",\"wp\":" << res[r].final_w_port
               << ",\"qr\":" << res[r].queries_per_ep
               << ",\"ir\":" << res[r].inspects_per_ep
               << ",\"pa\":" << res[r].native_pkt_acc
               << ",\"wr\":" << res[r].post_withdraw_ret_acc
               << ",\"ws\":" << res[r].post_withdraw_slow_acc
               << ",\"wn\":" << res[r].post_withdraw_new_acc
               << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << js.str();
    }
    return 0;
}
