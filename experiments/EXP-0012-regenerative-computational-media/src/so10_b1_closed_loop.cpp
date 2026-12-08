// EXP-0012 SO-10 Branch 1 (v2): Closed-Loop Continuing Life + Counterfactual Twin-Fork Causal Knife
// Experience -> Executed Action -> Real Consequence -> Endogenous Silent Revision -> Upstream Behavior
//
// Incorporates independent Hydrogen Theorist adversarial critique:
//   1. Realistic CLIP-matched sensory exemplar SNR (within-class cos ~0.82, between ~0.00).
//   2. Fair DYNA_Q_BILINEAR baseline (Context x State bilinear Q-learning + matched REST replay).
//   3. CEF (I20) sparse k-WTA lateral competition during silent relaxation + chimera purity diagnostic
//      (silent_purity = mean max_p cos(s_silent, proto_p)) + surprise-gated stiffness reset.
//   4. Equalized observation & noisy-TV counts across all arms (REST is NOT a sensory shield).
//   5. Counterfactual Twin-Fork Causal Knife:
//      Clone persistent medium after symmetric A3->B3 & A4->B4 exposure (zero C yet) into:
//        - T_haz:        1 APPROACH(B3) -> C_HAZARD + REST
//        - T_safe:       1 APPROACH(B3) -> C_SAFE   + REST
//        - T_haz_norest: 1 APPROACH(B3) -> C_HAZARD + 0 REST
//        - T_haz_clamp:  1 APPROACH(B3) -> C_HAZARD + REST with excitability/priority clamped
//      Freeze plasticity and probe unseen A3 (upstream of B3) vs untouched A4!
//
// Build: clang++ -O3 -std=c++20 src/so10_b1_closed_loop.cpp -o build/so10_b1_closed_loop

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so10b1 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int D_H2 = 64;
constexpr int N_EX = 8; // 0..3 train, 4..7 held-out test

enum Concept {
    C_CTX1 = 0,
    C_CTX2 = 1,
    C_A1 = 2,
    C_B1 = 3,
    C_A2 = 4,
    C_B2 = 5,
    C_A3 = 6,
    C_B3 = 7,
    C_A4 = 8,
    C_B4 = 9,
    C_A5 = 10,
    C_B5 = 11,
    C_D5 = 12,
    C_SAFE = 13,
    C_HAZARD = 14,
    C_XTV = 15,
    N_CONCEPTS = 16
};

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2
};

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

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

struct SensoryWorld {
    std::array<std::array<float, D_IN>, N_CONCEPTS> base{};
    std::array<std::array<std::array<float, D_IN>, N_EX>, N_CONCEPTS> ex{};
    std::mt19937_64 rng;

    explicit SensoryWorld(uint64_t root_seed) : rng(root_seed ^ 0x5010B102ULL) {
        auto ortho = make_ortho_matrix(N_CONCEPTS, D_IN, root_seed ^ 0xA11CE5010ULL);
        // CLIP-matched within-class geometry: ||noise|| ~ 0.48 -> within-class cos ~ 0.81
        float sigma = 0.48f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        for (int c = 0; c < N_CONCEPTS; ++c) {
            for (int d = 0; d < D_IN; ++d) base[c][d] = ortho[c * D_IN + d];
            for (int e = 0; e < N_EX; ++e) {
                for (int d = 0; d < D_IN; ++d) ex[c][e][d] = base[c][d] + nd(rng);
                l2_normalize(ex[c][e].data(), D_IN);
            }
        }
    }

    const float* sample_train(int concept_id) {
        int e = static_cast<int>(rng() % 4);
        return ex[concept_id][e].data();
    }

    const float* sample_test(int concept_id, int idx) const {
        return ex[concept_id][4 + (idx % 4)].data();
    }

    std::array<float, D_IN> sample_noise() {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }
};

struct TransitionEvent {
    int ctx_id;    // -1 neutral, C_CTX1, or C_CTX2
    int src_id;
    int dst_id;    // -1 noisy TV
    float valence; // nonzero ONLY when dst_id is C_SAFE (+1) or C_HAZARD (-1)
};

struct DecisionEpisode {
    int ctx_id;
    int stim_id;
    int mid_id;
    int true_out_id;
    bool is_novel_unpaired;
    bool is_3hop;
    bool is_ctx_gated;
    bool is_reversed_branch;
};

struct ActionResult {
    Action first_action;
    Action final_action;
    float utility;
    bool direct_correct;
    bool final_correct;
    bool suffered_hazard;
    float pred_valence;
};

struct GroundedValencePort {
    std::array<float, D_HID> proto_safe{};
    std::array<float, D_HID> proto_haz{};
    float n_safe = 0.0f;
    float n_haz = 0.0f;

    void observe_consequence(const float* h_dst, float v_ext) {
        if (v_ext > 0.5f) {
            float alpha = (n_safe < 1.0f) ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) proto_safe[i] = (1.0f - alpha) * proto_safe[i] + alpha * h_dst[i];
            l2_normalize(proto_safe.data(), D_HID);
            n_safe += 1.0f;
        } else if (v_ext < -0.5f) {
            float alpha = (n_haz < 1.0f) ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) proto_haz[i] = (1.0f - alpha) * proto_haz[i] + alpha * h_dst[i];
            l2_normalize(proto_haz.data(), D_HID);
            n_haz += 1.0f;
        }
    }

    float eval_valence(const float* h_pred) const {
        if (n_safe < 0.5f && n_haz < 0.5f) return 0.0f;
        // Epistemic magnitude gate: near-zero prediction vector must abstain (0.0), not amplify noise!
        float norm = std::sqrt(dot_vec(h_pred, h_pred, D_HID));
        float mag_gate = clampf(norm / 0.35f, 0.0f, 1.0f);
        float cs = (n_safe > 0.5f) ? cosine_sim(h_pred, proto_safe.data(), D_HID) : 0.0f;
        float ch = (n_haz > 0.5f) ? cosine_sim(h_pred, proto_haz.data(), D_HID) : 0.0f;
        return mag_gate * (cs - ch);
    }
};

class ISubstrate {
public:
    virtual ~ISubstrate() = default;
    virtual std::unique_ptr<ISubstrate> clone() const = 0;
    virtual std::string name() const = 0;
    virtual void set_context(const float* x_ctx) = 0;
    virtual void clear_context() = 0;
    virtual float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool allow_plasticity) = 0;
    virtual void step_silent(int n_ticks, bool round_robin_mode, const SensoryWorld* diag_world = nullptr) = 0;
    virtual float predict_valence_1step(const float* x_stim) const = 0;
    virtual float predict_valence_after_inspect(const float* x_mid) const = 0;
    virtual Action choose_action(const float* x_stim, float& out_pred_val) const {
        out_pred_val = predict_valence_1step(x_stim);
        if (out_pred_val > 0.14f) return ACT_APPROACH;
        if (out_pred_val < -0.14f) return ACT_AVOID;
        return ACT_INSPECT;
    }
    virtual Action choose_after_inspect(const float* x_mid) const {
        float v = predict_valence_after_inspect(x_mid);
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }
    virtual bool is_finite_all() const = 0;
    virtual int idle_sw_calls() const { return 0; }
    virtual double mean_silent_purity() const { return -1.0; }
    virtual std::vector<float> get_dynamic_state() const { return {}; }
    virtual void set_dynamic_state(const std::vector<float>&) {}
    // For Twin-Fork causal knife: clamp post-consequence excitability/priority so silent dynamics cannot target it
    virtual void clamp_silent_priority() {}
};

// ============================================================================
// 1. AutonomousHFC (SO-09 Incumbent: Hopfield K/V Bank + Fast/Slow Bilinear Delta)
// ============================================================================
class AutonomousHFC : public ISubstrate {
public:
    std::vector<float> P_in, P_ctx, W_ctx;
    std::vector<float> W_fast, W_slow;
    std::array<float, D_HID> c_trace{};
    GroundedValencePort val_port;

    struct HopSlot {
        std::array<float, D_HID> k{};
        std::array<float, D_HID> v{};
        std::array<float, D_HID> c{};
        bool has_c = false;
        float pe = 0.0f;
        float hab = 0.0f;
        bool used = false;
    };
    static constexpr int M_CAP = 64;
    std::array<HopSlot, M_CAP> bank{};
    int n_used = 0;
    int rr_ptr = 0;
    bool has_ctx = false;
    bool priority_clamped = false;

    explicit AutonomousHFC(uint64_t seed) {
        P_in = make_ortho_matrix(D_HID, D_IN, seed ^ 0x1111ULL);
        P_ctx = make_ortho_matrix(D_HID, D_IN, seed ^ 0x2222ULL);
        W_ctx = make_ortho_matrix(D_HID, D_HID, seed ^ 0x3333ULL);
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
    }

    std::unique_ptr<ISubstrate> clone() const override { return std::make_unique<AutonomousHFC>(*this); }
    std::string name() const override { return "AUTONOMOUS_HFC"; }

    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void ctx_gate(const float* c, bool active, float* g) const {
        if (!active) {
            for (int i = 0; i < D_HID; ++i) g[i] = 1.0f;
            return;
        }
        for (int i = 0; i < D_HID; ++i) {
            float z = dot_vec(&W_ctx[i * D_HID], c, D_HID);
            g[i] = 1.55f * std::tanh(3.5f * z); // bipolar zero-centered I15 gating!
        }
    }

    void set_context(const float* x_ctx) override {
        for (int i = 0; i < D_HID; ++i) c_trace[i] = dot_vec(&P_ctx[i * D_IN], x_ctx, D_IN);
        l2_normalize(c_trace.data(), D_HID);
        has_ctx = true;
    }

    void clear_context() override { c_trace.fill(0.0f); has_ctx = false; }

    void matvec_gated(const std::vector<float>& W, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&W[i * D_HID], hg.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool allow_plasticity) override {
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{};
        proj_in(x_src, hs.data());
        proj_in(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe_consequence(hd.data(), v_ext);
        ctx_gate(c_trace.data(), has_ctx, g.data());

        matvec_gated(W_fast, hs.data(), g.data(), pf.data());
        matvec_gated(W_slow, hs.data(), g.data(), ps.data());
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float e = hd[i] - (pf[i] + ps[i]);
            pe2 += e * e;
        }
        float pe = std::sqrt(pe2 / D_HID);
        if (!allow_plasticity) return pe;

        std::array<float, D_HID> hg{};
        float hg_norm2 = 1e-6f;
        for (int j = 0; j < D_HID; ++j) { hg[j] = hs[j] * g[j]; hg_norm2 += hg[j] * hg[j]; }
        float eta_f = 0.55f / hg_norm2;
        float eta_s = 0.05f / hg_norm2;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i];
            float es = hd[i] - ps[i];
            for (int j = 0; j < D_HID; ++j) {
                W_fast[i * D_HID + j] = 0.992f * W_fast[i * D_HID + j] + eta_f * ef * hg[j];
                W_slow[i * D_HID + j] = 0.9995f * W_slow[i * D_HID + j] + eta_s * es * hg[j];
            }
        }

        // Update/insert Hopfield K/V slot (strictly matching context identity!)
        int best_idx = -1;
        float best_sim = 0.78f;
        for (int m = 0; m < n_used; ++m) {
            if (bank[m].has_c != has_ctx) continue;
            float sim_k = cosine_sim(hs.data(), bank[m].k.data(), D_HID);
            float comb = has_ctx ? (0.65f * sim_k + 0.35f * cosine_sim(c_trace.data(), bank[m].c.data(), D_HID)) : sim_k;
            if (comb > best_sim) { best_sim = comb; best_idx = m; }
        }
        if (best_idx < 0) {
            if (n_used < M_CAP) best_idx = n_used++;
            else {
                best_idx = 0; float min_sc = 1e9f;
                for (int m = 0; m < M_CAP; ++m) {
                    float sc = bank[m].pe - 0.5f * bank[m].hab;
                    if (sc < min_sc) { min_sc = sc; best_idx = m; }
                }
            }
            bank[best_idx] = {hs, hd, has_ctx ? c_trace : std::array<float, D_HID>{}, has_ctx, pe, 0.0f, true};
        } else {
            float old_sim = cosine_sim(bank[best_idx].v.data(), hd.data(), D_HID);
            for (int d = 0; d < D_HID; ++d) {
                bank[best_idx].k[d] = 0.85f * bank[best_idx].k[d] + 0.15f * hs[d];
                // Faster target overwrite on reversal (0.75 new) vs noisy TV
                float v_alpha = (std::fabs(v_ext) > 0.5f) ? 0.80f : 0.45f;
                bank[best_idx].v[d] = (1.0f - v_alpha) * bank[best_idx].v[d] + v_alpha * hd[d];
            }
            l2_normalize(bank[best_idx].k.data(), D_HID);
            l2_normalize(bank[best_idx].v.data(), D_HID);
            if (old_sim < 0.35f && std::fabs(v_ext) < 0.5f) {
                // Noisy TV: dampen priority via habituation
                bank[best_idx].hab += 0.60f;
            } else if (old_sim < 0.35f && std::fabs(v_ext) > 0.5f) {
                // Consequence reversal! Boost priority and reset hab!
                bank[best_idx].pe = std::max(bank[best_idx].pe, pe + 0.15f);
                bank[best_idx].hab = 0.0f;
            } else {
                bank[best_idx].pe = 0.6f * bank[best_idx].pe + 0.4f * pe;
            }
        }
        return pe;
    }

    bool hopfield_retrieve(const float* q, const float* c, bool active_ctx, float* out) const {
        for (int i = 0; i < D_HID; ++i) out[i] = 0.0f;
        if (n_used == 0) return false;
        std::array<float, M_CAP> w{};
        float mx = -1e9f;
        float max_raw_sim = -1e9f;
        for (int m = 0; m < n_used; ++m) {
            float s_k = cosine_sim(q, bank[m].k.data(), D_HID);
            if (s_k > max_raw_sim) max_raw_sim = s_k;
            float s = s_k;
            if (active_ctx && bank[m].has_c) s += 0.55f * cosine_sim(c, bank[m].c.data(), D_HID);
            else if (active_ctx != bank[m].has_c) s -= 0.45f;
            w[m] = 14.0f * s;
            if (w[m] > mx) mx = w[m];
        }
        // Epistemic confidence gate: abstain if no stored key actually matches q!
        if (max_raw_sim < 0.55f) return false;
        float sum = 0.0f;
        for (int m = 0; m < n_used; ++m) { w[m] = std::exp(w[m] - mx); sum += w[m]; }
        for (int m = 0; m < n_used; ++m) {
            float wm = w[m] / (sum + 1e-9f);
            for (int d = 0; d < D_HID; ++d) out[d] += wm * bank[m].v[d];
        }
        l2_normalize(out, D_HID);
        return true;
    }

    void clamp_silent_priority() override { priority_clamped = true; }

    void step_silent(int n_ticks, bool round_robin_mode, const SensoryWorld*) override {
        if (n_used == 0 || n_ticks <= 0 || priority_clamped) return;
        for (int t = 0; t < n_ticks; ++t) {
            int chosen = 0;
            if (round_robin_mode) {
                chosen = rr_ptr % n_used;
                rr_ptr++;
            } else {
                float best_sc = -1e9f;
                for (int m = 0; m < n_used; ++m) {
                    float sc = (0.05f + bank[m].pe) / (1.0f + 1.8f * bank[m].hab);
                    if (sc > best_sc) { best_sc = sc; chosen = m; }
                }
            }
            const auto& slot = bank[chosen];
            std::array<float, D_HID> g{}, v2{}, v3{};
            ctx_gate(slot.c.data(), slot.has_c, g.data());

            bool ok2 = hopfield_retrieve(slot.v.data(), slot.c.data(), slot.has_c, v2.data());
            bool ok3 = ok2 ? hopfield_retrieve(v2.data(), slot.c.data(), slot.has_c, v3.data()) : false;

            float val2 = ok2 ? std::fabs(val_port.eval_valence(v2.data())) : 0.0f;
            float val3 = ok3 ? std::fabs(val_port.eval_valence(v3.data())) : 0.0f;
            // If no valence-bearing multi-hop continuation exists, consolidate 1-hop neutral target slot.v
            // (prevents off-diagonal cross-talk from forging false valence on dead-end chains like A4->B4!)
            const float* target = slot.v.data();
            if (ok3 && val3 > val2 + 0.08f && val3 >= 0.25f) target = v3.data();
            else if (ok2 && val2 >= 0.25f) target = v2.data();

            std::array<float, D_HID> ps{}, hg{};
            matvec_gated(W_slow, slot.k.data(), g.data(), ps.data());
            float hg_norm2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = slot.k[j] * g[j]; hg_norm2 += hg[j] * hg[j]; }
            float eta = 0.35f / hg_norm2;
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += eta * e * hg[j];
            }
            bank[chosen].hab += 0.40f;
        }
    }

    float predict_valence_1step(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_in(x_stim, hs.data());
        ctx_gate(c_trace.data(), has_ctx, g.data());
        matvec_gated(W_slow, hs.data(), g.data(), ps.data());
        return val_port.eval_valence(ps.data());
    }

    float predict_valence_after_inspect(const float* x_mid) const override {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_in(x_mid, hm.data());
        ctx_gate(c_trace.data(), has_ctx, g.data());
        matvec_gated(W_fast, hm.data(), g.data(), pf.data());
        matvec_gated(W_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval_valence(comb.data());
    }

    bool is_finite_all() const override {
        for (float x : W_fast) if (!std::isfinite(x)) return false;
        for (float x : W_slow) if (!std::isfinite(x)) return false;
        return true;
    }

    std::vector<float> get_dynamic_state() const override {
        std::vector<float> st(D_HID + 1);
        for (int i = 0; i < D_HID; ++i) st[i] = c_trace[i];
        st[D_HID] = has_ctx ? 1.0f : 0.0f;
        return st;
    }
    void set_dynamic_state(const std::vector<float>& st) override {
        if (st.size() == D_HID + 1) {
            for (int i = 0; i < D_HID; ++i) c_trace[i] = st[i];
            has_ctx = (st[D_HID] > 0.5f);
        }
    }
};

// ============================================================================
// 2. PredictiveCodingField (I17 in C++20: Zero K/V Bank, Explicit h2 Cause List)
// ============================================================================
class PredictiveCodingField : public ISubstrate {
public:
    std::vector<float> P_in, P_h2, P_ctx, W_ctx;
    std::vector<float> W2;
    std::vector<float> T_fast, T_slow;
    std::array<float, D_HID> c_trace{};
    GroundedValencePort val_port;
    bool has_ctx = false;
    bool priority_clamped = false;

    struct CauseEntry {
        std::array<float, D_H2> h2{};
        std::array<float, D_HID> c{};
        bool has_c = false;
        float pe = 0.0f;
        float hab = 0.0f;
    };
    static constexpr int MAX_CAUSES = 48;
    std::vector<CauseEntry> causes;
    int rr_ptr = 0;

    explicit PredictiveCodingField(uint64_t seed) {
        P_in = make_ortho_matrix(D_HID, D_IN, seed ^ 0x4111ULL);
        P_h2 = make_ortho_matrix(D_H2, D_HID, seed ^ 0x4222ULL);
        P_ctx = make_ortho_matrix(D_HID, D_IN, seed ^ 0x4333ULL);
        W_ctx = make_ortho_matrix(D_HID, D_HID, seed ^ 0x4444ULL);
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i)
            for (int j = 0; j < D_H2; ++j)
                W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
    }

    std::unique_ptr<ISubstrate> clone() const override { return std::make_unique<PredictiveCodingField>(*this); }
    std::string name() const override { return "PC_FIELD"; }

    void proj_h1(const float* x, float* h1) const {
        for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h1, D_HID);
    }

    void settle_h2(const float* h1, float* h2) const {
        for (int j = 0; j < D_H2; ++j) h2[j] = dot_vec(&P_h2[j * D_HID], h1, D_HID);
        for (int it = 0; it < 6; ++it) {
            std::array<float, D_HID> recon{};
            for (int i = 0; i < D_HID; ++i) recon[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
            for (int j = 0; j < D_H2; ++j) {
                float grad = 0.0f;
                for (int i = 0; i < D_HID; ++i) grad += W2[i * D_H2 + j] * (h1[i] - recon[i]);
                h2[j] = std::tanh(h2[j] + 0.30f * grad);
            }
        }
        l2_normalize(h2, D_H2);
    }

    void decode_h2(const float* h2, float* h1_hat) const {
        for (int i = 0; i < D_HID; ++i) h1_hat[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
        l2_normalize(h1_hat, D_HID);
    }

    void ctx_gate(const float* c, bool active, float* g) const {
        if (!active) { for (int i = 0; i < D_HID; ++i) g[i] = 1.0f; return; }
        for (int i = 0; i < D_HID; ++i) {
            float z = dot_vec(&W_ctx[i * D_HID], c, D_HID);
            g[i] = 1.55f * std::tanh(3.5f * z);
        }
    }

    void set_context(const float* x_ctx) override {
        for (int i = 0; i < D_HID; ++i) c_trace[i] = dot_vec(&P_ctx[i * D_IN], x_ctx, D_IN);
        l2_normalize(c_trace.data(), D_HID);
        has_ctx = true;
    }
    void clear_context() override { c_trace.fill(0.0f); has_ctx = false; }

    void matvec_gated(const std::vector<float>& T, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&T[i * D_HID], hg.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool allow_plasticity) override {
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{};
        proj_h1(x_src, hs.data());
        proj_h1(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe_consequence(hd.data(), v_ext);
        ctx_gate(c_trace.data(), has_ctx, g.data());

        matvec_gated(T_fast, hs.data(), g.data(), pf.data());
        matvec_gated(T_slow, hs.data(), g.data(), ps.data());
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - (pf[i] + ps[i]); pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);
        if (!allow_plasticity) return pe;

        std::array<float, D_H2> h2s{};
        settle_h2(hs.data(), h2s.data());
        std::array<float, D_HID> recon{};
        decode_h2(h2s.data(), recon.data());
        for (int i = 0; i < D_HID; ++i) {
            float er = hs[i] - recon[i];
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] += 0.08f * er * h2s[j];
        }

        std::array<float, D_HID> hg{};
        float hg_norm2 = 1e-6f;
        for (int j = 0; j < D_HID; ++j) { hg[j] = hs[j] * g[j]; hg_norm2 += hg[j] * hg[j]; }
        float eta_f = 0.55f / hg_norm2;
        float eta_s = 0.05f / hg_norm2;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i];
            float es = hd[i] - ps[i];
            for (int j = 0; j < D_HID; ++j) {
                T_fast[i * D_HID + j] = 0.992f * T_fast[i * D_HID + j] + eta_f * ef * hg[j];
                T_slow[i * D_HID + j] = 0.9995f * T_slow[i * D_HID + j] + eta_s * es * hg[j];
            }
        }

        int match = -1; float best_s = 0.78f;
        for (int m = 0; m < (int)causes.size(); ++m) {
            if (causes[m].has_c != has_ctx) continue;
            float s = cosine_sim(h2s.data(), causes[m].h2.data(), D_H2);
            if (has_ctx) s = 0.65f * s + 0.35f * cosine_sim(c_trace.data(), causes[m].c.data(), D_HID);
            if (s > best_s) { best_s = s; match = m; }
        }
        if (match >= 0) {
            causes[match].pe = 0.6f * causes[match].pe + 0.4f * pe;
            if (pe > 0.13f && std::fabs(v_ext) < 0.5f) causes[match].hab += 0.5f;
        } else {
            CauseEntry ce{h2s, c_trace, has_ctx, pe, 0.0f};
            if ((int)causes.size() < MAX_CAUSES) causes.push_back(ce);
            else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = causes[m].pe - 0.5f * causes[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                causes[ev] = ce;
            }
        }
        return pe;
    }

    void clamp_silent_priority() override { priority_clamped = true; }

    void step_silent(int n_ticks, bool round_robin_mode, const SensoryWorld*) override {
        if (causes.empty() || n_ticks <= 0 || priority_clamped) return;
        for (int t = 0; t < n_ticks; ++t) {
            int chosen = 0;
            if (round_robin_mode) {
                chosen = rr_ptr % (int)causes.size(); rr_ptr++;
            } else {
                float best_sc = -1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = (0.05f + causes[m].pe) / (1.0f + 1.8f * causes[m].hab);
                    if (sc > best_sc) { best_sc = sc; chosen = m; }
                }
            }
            const auto& ce = causes[chosen];
            std::array<float, D_HID> h0{}, g{}, h1{}, h2{}, h3{};
            decode_h2(ce.h2.data(), h0.data());
            ctx_gate(ce.c.data(), ce.has_c, g.data());

            matvec_gated(T_fast, h0.data(), g.data(), h1.data());
            if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) < 0.30f) { causes[chosen].hab += 0.5f; continue; }
            l2_normalize(h1.data(), D_HID);

            matvec_gated(T_fast, h1.data(), g.data(), h2.data());
            bool ok2 = (std::sqrt(dot_vec(h2.data(), h2.data(), D_HID)) >= 0.35f);
            float val2 = 0.0f, val3 = 0.0f;
            bool ok3 = false;
            if (ok2) {
                l2_normalize(h2.data(), D_HID);
                val2 = std::fabs(val_port.eval_valence(h2.data()));
                matvec_gated(T_fast, h2.data(), g.data(), h3.data());
                if (std::sqrt(dot_vec(h3.data(), h3.data(), D_HID)) >= 0.35f) {
                    l2_normalize(h3.data(), D_HID);
                    ok3 = true;
                    val3 = std::fabs(val_port.eval_valence(h3.data()));
                }
            }
            const float* target = h1.data();
            if (ok3 && val3 > val2 + 0.08f && val3 >= 0.25f) target = h3.data();
            else if (ok2 && val2 >= 0.25f) target = h2.data();

            std::array<float, D_HID> ps{}, hg{};
            matvec_gated(T_slow, h0.data(), g.data(), ps.data());
            float hg_norm2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = h0[j] * g[j]; hg_norm2 += hg[j] * hg[j]; }
            float eta = 0.32f / hg_norm2;
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) T_slow[i * D_HID + j] += eta * e * hg[j];
            }
            causes[chosen].hab += 0.40f;
        }
    }

    float predict_valence_1step(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_h1(x_stim, hs.data());
        ctx_gate(c_trace.data(), has_ctx, g.data());
        matvec_gated(T_slow, hs.data(), g.data(), ps.data());
        return val_port.eval_valence(ps.data());
    }

    float predict_valence_after_inspect(const float* x_mid) const override {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_h1(x_mid, hm.data());
        ctx_gate(c_trace.data(), has_ctx, g.data());
        matvec_gated(T_fast, hm.data(), g.data(), pf.data());
        matvec_gated(T_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval_valence(comb.data());
    }

    bool is_finite_all() const override {
        for (float x : T_fast) if (!std::isfinite(x)) return false;
        for (float x : T_slow) if (!std::isfinite(x)) return false;
        for (float x : W2) if (!std::isfinite(x)) return false;
        return true;
    }

    std::vector<float> get_dynamic_state() const override {
        std::vector<float> st(D_HID + 1);
        for (int i = 0; i < D_HID; ++i) st[i] = c_trace[i];
        st[D_HID] = has_ctx ? 1.0f : 0.0f;
        return st;
    }
    void set_dynamic_state(const std::vector<float>& st) override {
        if (st.size() == D_HID + 1) {
            for (int i = 0; i < D_HID; ++i) c_trace[i] = st[i];
            has_ctx = (st[D_HID] > 0.5f);
        }
    }
};

// ============================================================================
// 3. ContinuousEnergyField (NEW I20: ZERO K/V Bank, ZERO Explicit Replay List!)
//    Upgraded per Hydrogen Theorist critique:
//    - Joint (state, context) continuous attractor matrix J_joint (2*D_HID x 2*D_HID)
//      so silent relaxation co-reactivates (cue, ctx) jointly without un-cued drift!
//    - Soft k-WTA lateral competition during relaxation to suppress chimera superpositions!
//    - Tracks chimera purity: mean_silent_purity = mean(max_p cos(s_silent, proj(proto_p)))
//    - Surprise-gated metaplastic stiffness reset K_stiff on reversal!
// ============================================================================
class ContinuousEnergyField : public ISubstrate {
public:
    static constexpr int D_J = D_HID * 2; // [s (0..D_HID-1), c (D_HID..2*D_HID-1)]
    std::vector<float> P_in, P_ctx, W_ctx;
    std::vector<float> W_fast, W_slow, K_stiff;
    std::vector<float> J_joint; // D_J x D_J continuous attractor landscape (NO slot list!)
    std::array<float, D_J> u_excit{};
    std::array<float, D_J> h_hab{};
    std::array<float, D_HID> c_trace{};
    GroundedValencePort val_port;
    std::mt19937_64 silent_rng;
    bool has_ctx = false;
    bool use_metaplasticity = true;
    bool priority_clamped = false;

    double purity_sum = 0.0;
    int purity_cnt = 0;

    ContinuousEnergyField(uint64_t seed, bool metaplastic = true)
        : silent_rng(seed ^ 0xCEFC0DE2ULL), use_metaplasticity(metaplastic) {
        P_in = make_ortho_matrix(D_HID, D_IN, seed ^ 0x7111ULL);
        P_ctx = make_ortho_matrix(D_HID, D_IN, seed ^ 0x7222ULL);
        W_ctx = make_ortho_matrix(D_HID, D_HID, seed ^ 0x7333ULL);
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        K_stiff.assign(D_HID * D_HID, 0.0f);
        J_joint.assign(D_J * D_J, 0.0f);
        u_excit.fill(0.1f);
        h_hab.fill(0.0f);
    }

    std::unique_ptr<ISubstrate> clone() const override { return std::make_unique<ContinuousEnergyField>(*this); }
    std::string name() const override { return use_metaplasticity ? "CEF_METAPLASTIC" : "CEF_NO_METAPLASTIC"; }

    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void ctx_gate(const float* c, bool active, float* g) const {
        if (!active) { for (int i = 0; i < D_HID; ++i) g[i] = 1.0f; return; }
        for (int i = 0; i < D_HID; ++i) {
            float z = dot_vec(&W_ctx[i * D_HID], c, D_HID);
            g[i] = 1.55f * std::tanh(3.5f * z);
        }
    }

    void set_context(const float* x_ctx) override {
        for (int i = 0; i < D_HID; ++i) c_trace[i] = dot_vec(&P_ctx[i * D_IN], x_ctx, D_IN);
        l2_normalize(c_trace.data(), D_HID);
        has_ctx = true;
    }
    void clear_context() override { c_trace.fill(0.0f); has_ctx = false; }

    void matvec_gated(const std::vector<float>& W, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&W[i * D_HID], hg.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool allow_plasticity) override {
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{};
        proj_in(x_src, hs.data());
        proj_in(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe_consequence(hd.data(), v_ext);
        ctx_gate(c_trace.data(), has_ctx, g.data());

        matvec_gated(W_fast, hs.data(), g.data(), pf.data());
        matvec_gated(W_slow, hs.data(), g.data(), ps.data());
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - (pf[i] + ps[i]); pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);
        if (!allow_plasticity) return pe;

        std::array<float, D_HID> hg{};
        float hg_norm2 = 1e-6f;
        for (int j = 0; j < D_HID; ++j) { hg[j] = hs[j] * g[j]; hg_norm2 += hg[j] * hg[j]; }
        float eta_f = 0.58f / hg_norm2;
        float eta_s_base = 0.05f / hg_norm2;
        bool surprise_reset = (pe > 0.13f && std::fabs(v_ext) > 0.5f);
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i];
            float es = hd[i] - ps[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                W_fast[idx] = 0.992f * W_fast[idx] + eta_f * ef * hg[j];
                if (use_metaplasticity && surprise_reset) {
                    K_stiff[idx] *= 0.25f; // surprise-gated local stiffness reset!
                }
                float stiff = use_metaplasticity ? K_stiff[idx] : 0.0f;
                float eta_ij = eta_s_base / (1.0f + 2.5f * stiff);
                W_slow[idx] = 0.9996f * W_slow[idx] + eta_ij * es * hg[j];
                if (use_metaplasticity && !surprise_reset && pe < 0.09f) {
                    K_stiff[idx] = std::min(5.0f, K_stiff[idx] + 0.10f * std::fabs(hd[i] * hg[j]) * 10.0f);
                }
            }
        }

        // Deepen joint (hs, c_trace) continuous attractor landscape J_joint (unbound)
        std::array<float, D_J> z{};
        for (int i = 0; i < D_HID; ++i) {
            z[i] = hs[i];
            z[D_HID + i] = has_ctx ? c_trace[i] : 0.0f;
        }
        l2_normalize(z.data(), D_J);
        float j_gain = clampf(0.45f * pe, 0.05f, 0.25f);
        std::array<float, D_J> jz{};
        for (int i = 0; i < D_J; ++i) jz[i] = dot_vec(&J_joint[i * D_J], z.data(), D_J);
        for (int i = 0; i < D_J; ++i) {
            float ej = z[i] - jz[i];
            for (int j = 0; j < D_J; ++j) J_joint[i * D_J + j] = 0.995f * J_joint[i * D_J + j] + j_gain * ej * z[j];
            u_excit[i] = 0.90f * u_excit[i] + 0.45f * pe * std::fabs(z[i]);
            h_hab[i] *= 0.96f;
        }
        return pe;
    }

    void clamp_silent_priority() override { priority_clamped = true; }

    void step_silent(int n_ticks, bool round_robin_mode, const SensoryWorld* diag_world) override {
        if (n_ticks <= 0 || priority_clamped) return;
        std::normal_distribution<float> nd(0.0f, 1.0f);

        for (int t = 0; t < n_ticks; ++t) {
            std::array<float, D_J> z{};
            for (int i = 0; i < D_J; ++i) {
                float xi = nd(silent_rng);
                if (round_robin_mode) z[i] = xi;
                else z[i] = xi * ((0.12f + u_excit[i]) / (1.0f + 2.5f * h_hab[i]));
            }
            l2_normalize(z.data(), D_J);

            // Continuous attractor relaxation with soft k-WTA lateral competition (top 40% active)
            for (int it = 0; it < 10; ++it) {
                std::array<float, D_J> jz{};
                for (int i = 0; i < D_J; ++i) jz[i] = dot_vec(&J_joint[i * D_J], z.data(), D_J);
                for (int i = 0; i < D_J; ++i) {
                    float inhib = round_robin_mode ? 0.0f : (0.16f * h_hab[i] * z[i]);
                    z[i] = std::tanh(0.40f * z[i] + 1.45f * jz[i] - inhib);
                }
                // Soft k-WTA sharpening on stimulus subspace to prevent chimera superpositions
                std::array<float, D_HID> mags{};
                for (int i = 0; i < D_HID; ++i) mags[i] = std::fabs(z[i]);
                std::nth_element(mags.begin(), mags.begin() + (D_HID * 55 / 100), mags.end());
                float thresh = mags[D_HID * 55 / 100];
                for (int i = 0; i < D_HID; ++i) {
                    if (std::fabs(z[i]) < thresh) z[i] *= 0.35f;
                }
                l2_normalize(z.data(), D_J);
            }

            std::array<float, D_HID> s{}, c_rec{}, g{};
            for (int i = 0; i < D_HID; ++i) { s[i] = z[i]; c_rec[i] = z[D_HID + i]; }
            float s_norm = std::sqrt(dot_vec(s.data(), s.data(), D_HID));
            if (s_norm < 0.15f) continue;
            l2_normalize(s.data(), D_HID);

            float c_norm = std::sqrt(dot_vec(c_rec.data(), c_rec.data(), D_HID));
            bool rec_ctx = (c_norm > 0.35f);
            if (rec_ctx) l2_normalize(c_rec.data(), D_HID);
            ctx_gate(c_rec.data(), rec_ctx, g.data());

            // Diagnostic: measure chimera purity max_p |cos(s_silent, proj(base[p]))|
            if (diag_world != nullptr) {
                float max_c = 0.0f;
                std::array<float, D_HID> hp{};
                for (int p = 2; p < N_CONCEPTS; ++p) {
                    proj_in(diag_world->base[p].data(), hp.data());
                    float cc = std::fabs(cosine_sim(s.data(), hp.data(), D_HID));
                    if (cc > max_c) max_c = cc;
                }
                purity_sum += max_c;
                purity_cnt++;
            }

            // Multi-hop rollout via W_fast with epistemic energy-confidence gate!
            std::array<float, D_HID> s1{}, s2{}, s3{};
            matvec_gated(W_fast, s.data(), g.data(), s1.data());
            if (std::sqrt(dot_vec(s1.data(), s1.data(), D_HID)) < 0.25f) continue;
            l2_normalize(s1.data(), D_HID);

            matvec_gated(W_fast, s1.data(), g.data(), s2.data());
            bool ok2 = (std::sqrt(dot_vec(s2.data(), s2.data(), D_HID)) >= 0.30f);
            float val2 = 0.0f, val3 = 0.0f;
            bool ok3 = false;
            if (ok2) {
                l2_normalize(s2.data(), D_HID);
                val2 = std::fabs(val_port.eval_valence(s2.data()));
                matvec_gated(W_fast, s2.data(), g.data(), s3.data());
                if (std::sqrt(dot_vec(s3.data(), s3.data(), D_HID)) >= 0.30f) {
                    l2_normalize(s3.data(), D_HID);
                    ok3 = true;
                    val3 = std::fabs(val_port.eval_valence(s3.data()));
                }
            }
            const float* target = s1.data();
            if (ok3 && val3 > val2 + 0.08f && val3 >= 0.25f) target = s3.data();
            else if (ok2 && val2 >= 0.25f) target = s2.data();

            std::array<float, D_HID> ps{}, hg{};
            matvec_gated(W_slow, s.data(), g.data(), ps.data());
            float hg_norm2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = s[j] * g[j]; hg_norm2 += hg[j] * hg[j]; }
            float eta_base = 0.32f / hg_norm2;
            bool valence_flip = (val_port.eval_valence(target) * val_port.eval_valence(ps.data()) < -0.05f);
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    if (use_metaplasticity && valence_flip) K_stiff[idx] *= 0.35f;
                    float stiff = use_metaplasticity ? K_stiff[idx] : 0.0f;
                    W_slow[idx] += (eta_base / (1.0f + 2.5f * stiff)) * e * hg[j];
                }
            }
            for (int i = 0; i < D_J; ++i) {
                h_hab[i] = 0.90f * h_hab[i] + 0.45f * std::fabs(z[i]);
                u_excit[i] *= 0.95f;
            }
        }
    }

    double mean_silent_purity() const override { return purity_cnt > 0 ? (purity_sum / purity_cnt) : -1.0; }

    float predict_valence_1step(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_in(x_stim, hs.data());
        ctx_gate(c_trace.data(), has_ctx, g.data());
        matvec_gated(W_slow, hs.data(), g.data(), ps.data());
        return val_port.eval_valence(ps.data());
    }

    float predict_valence_after_inspect(const float* x_mid) const override {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_in(x_mid, hm.data());
        ctx_gate(c_trace.data(), has_ctx, g.data());
        matvec_gated(W_fast, hm.data(), g.data(), pf.data());
        matvec_gated(W_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval_valence(comb.data());
    }

    bool is_finite_all() const override {
        for (float x : W_fast) if (!std::isfinite(x)) return false;
        for (float x : W_slow) if (!std::isfinite(x)) return false;
        for (float x : J_joint) if (!std::isfinite(x)) return false;
        for (float x : K_stiff) if (!std::isfinite(x)) return false;
        return true;
    }

    std::vector<float> get_dynamic_state() const override {
        std::vector<float> st(D_HID + 1);
        for (int i = 0; i < D_HID; ++i) st[i] = c_trace[i];
        st[D_HID] = has_ctx ? 1.0f : 0.0f;
        return st;
    }
    void set_dynamic_state(const std::vector<float>& st) override {
        if (st.size() == D_HID + 1) {
            for (int i = 0; i < D_HID; ++i) c_trace[i] = st[i];
            has_ctx = (st[D_HID] > 0.5f);
        }
    }
};

// ============================================================================
// 4. Strong Baselines: EXPLICIT_GRAPH, DYNA_Q_BILINEAR, ONLINE_TD, LINEAR_DELTA
// ============================================================================
class ExplicitGraphAgent : public ISubstrate {
public:
    struct Node { std::array<float, D_IN> proto{}; float valence = 0.0f; int n_obs = 0; };
    std::vector<Node> nodes;
    std::map<std::pair<int, int>, int> edges;
    int cur_ctx = -1;

    std::unique_ptr<ISubstrate> clone() const override { return std::make_unique<ExplicitGraphAgent>(*this); }
    std::string name() const override { return "EXPLICIT_GRAPH"; }

    int find_or_add(const float* x, bool allow_add) {
        int best = -1; float bs = 0.55f;
        for (int i = 0; i < (int)nodes.size(); ++i) {
            float s = cosine_sim(x, nodes[i].proto.data(), D_IN);
            if (s > bs) { bs = s; best = i; }
        }
        if (best >= 0 || !allow_add) return best;
        Node nd; for (int d = 0; d < D_IN; ++d) nd.proto[d] = x[d]; nd.n_obs = 1;
        nodes.push_back(nd);
        return (int)nodes.size() - 1;
    }

    void set_context(const float* x_ctx) override { cur_ctx = find_or_add(x_ctx, true); }
    void clear_context() override { cur_ctx = -1; }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool allow_plasticity) override {
        if (!allow_plasticity) return 0.0f;
        int s = find_or_add(x_src, true);
        int d = find_or_add(x_dst, true);
        if (std::fabs(v_ext) > 0.5f) nodes[d].valence = v_ext;
        edges[{cur_ctx, s}] = d;
        return 0.0f;
    }

    void step_silent(int, bool, const SensoryWorld*) override {}

    float rollout_val(int start) const {
        if (start < 0) return 0.0f;
        int cur = start;
        for (int hop = 0; hop < 4; ++hop) {
            auto it = edges.find({cur_ctx, cur});
            if (it == edges.end()) it = edges.find({-1, cur});
            if (it == edges.end()) break;
            cur = it->second;
            if (std::fabs(nodes[cur].valence) > 0.5f) return nodes[cur].valence;
        }
        return 0.0f;
    }

    float predict_valence_1step(const float* x_stim) const override {
        return rollout_val(const_cast<ExplicitGraphAgent*>(this)->find_or_add(x_stim, false));
    }
    float predict_valence_after_inspect(const float* x_mid) const override {
        return rollout_val(const_cast<ExplicitGraphAgent*>(this)->find_or_add(x_mid, false));
    }
    bool is_finite_all() const override { return true; }
    std::vector<float> get_dynamic_state() const override { return {static_cast<float>(cur_ctx)}; }
    void set_dynamic_state(const std::vector<float>& st) override { if (!st.empty()) cur_ctx = static_cast<int>(st[0]); }
};

class DynaQBilinearAgent : public ISubstrate {
public:
    // Fair strong RL baseline: Context x State bilinear value function + replay buffer with matched REST ticks!
    std::vector<float> P_in, P_ctx, W_ctx;
    std::array<float, D_HID> w_v{};
    std::array<float, D_HID> c_trace{};
    bool has_ctx = false;
    bool priority_clamped = false;

    struct Exp {
        std::array<float, D_HID> hs{}, hd{}, c{};
        bool has_c = false;
        float r = 0.0f;
    };
    std::vector<Exp> replay;
    std::mt19937_64 rng;

    explicit DynaQBilinearAgent(uint64_t seed) : rng(seed ^ 0xD11A001ULL) {
        P_in = make_ortho_matrix(D_HID, D_IN, seed ^ 0x8111ULL);
        P_ctx = make_ortho_matrix(D_HID, D_IN, seed ^ 0x8222ULL);
        W_ctx = make_ortho_matrix(D_HID, D_HID, seed ^ 0x8333ULL);
        w_v.fill(0.0f);
    }

    std::unique_ptr<ISubstrate> clone() const override { return std::make_unique<DynaQBilinearAgent>(*this); }
    std::string name() const override { return "DYNA_Q_BILINEAR"; }

    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void ctx_gate(const float* c, bool active, float* g) const {
        if (!active) { for (int i = 0; i < D_HID; ++i) g[i] = 1.0f; return; }
        for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i * D_HID], c, D_HID));
    }
    void set_context(const float* x_ctx) override {
        for (int i = 0; i < D_HID; ++i) c_trace[i] = dot_vec(&P_ctx[i * D_IN], x_ctx, D_IN);
        l2_normalize(c_trace.data(), D_HID);
        has_ctx = true;
    }
    void clear_context() override { c_trace.fill(0.0f); has_ctx = false; }

    float eval_v_hid(const float* h, const float* c, bool ac) const {
        std::array<float, D_HID> g{};
        ctx_gate(c, ac, g.data());
        double s = 0.0;
        for (int i = 0; i < D_HID; ++i) s += w_v[i] * (h[i] * g[i]);
        return clampf(static_cast<float>(s), -2.0f, 2.0f);
    }

    void td_update(const float* hs, const float* hd, const float* c, bool ac, float r, float alpha) {
        std::array<float, D_HID> g{};
        ctx_gate(c, ac, g.data());
        float vs = eval_v_hid(hs, c, ac);
        float vd = (std::fabs(r) > 0.5f) ? 0.0f : eval_v_hid(hd, c, ac);
        float td = (r + 0.92f * vd) - vs;
        float norm2 = 1e-6f;
        for (int i = 0; i < D_HID; ++i) norm2 += (hs[i] * g[i]) * (hs[i] * g[i]);
        for (int i = 0; i < D_HID; ++i) w_v[i] += (alpha / norm2) * td * (hs[i] * g[i]);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool allow_plasticity) override {
        std::array<float, D_HID> hs{}, hd{};
        proj_in(x_src, hs.data());
        proj_in(x_dst, hd.data());
        if (!allow_plasticity) return 0.0f;
        td_update(hs.data(), hd.data(), c_trace.data(), has_ctx, v_ext, 0.35f);
        // Replace matching (hs, c) in replay buffer so reversals update model, cap at 64
        int match = -1;
        for (int m = 0; m < (int)replay.size(); ++m) {
            if (replay[m].has_c == has_ctx && cosine_sim(hs.data(), replay[m].hs.data(), D_HID) > 0.78f &&
                (!has_ctx || cosine_sim(c_trace.data(), replay[m].c.data(), D_HID) > 0.78f)) {
                match = m; break;
            }
        }
        Exp e{hs, hd, c_trace, has_ctx, v_ext};
        if (match >= 0) replay[match] = e;
        else if ((int)replay.size() < 64) replay.push_back(e);
        return 0.0f;
    }

    void clamp_silent_priority() override { priority_clamped = true; }

    void step_silent(int n_ticks, bool, const SensoryWorld*) override {
        if (replay.empty() || n_ticks <= 0 || priority_clamped) return;
        for (int t = 0; t < n_ticks; ++t) {
            const auto& e = replay[rng() % replay.size()];
            td_update(e.hs.data(), e.hd.data(), e.c.data(), e.has_c, e.r, 0.30f);
        }
    }

    float predict_valence_1step(const float* x_stim) const override {
        std::array<float, D_HID> hs{}; proj_in(x_stim, hs.data());
        return eval_v_hid(hs.data(), c_trace.data(), has_ctx);
    }
    float predict_valence_after_inspect(const float* x_mid) const override { return predict_valence_1step(x_mid); }
    bool is_finite_all() const override {
        for (float x : w_v) if (!std::isfinite(x)) return false;
        return true;
    }
    std::vector<float> get_dynamic_state() const override {
        std::vector<float> st(D_HID + 1);
        for (int i = 0; i < D_HID; ++i) st[i] = c_trace[i];
        st[D_HID] = has_ctx ? 1.0f : 0.0f;
        return st;
    }
    void set_dynamic_state(const std::vector<float>& st) override {
        if (st.size() == D_HID + 1) {
            for (int i = 0; i < D_HID; ++i) c_trace[i] = st[i];
            has_ctx = (st[D_HID] > 0.5f);
        }
    }
};

class LinearDeltaAgent : public ISubstrate {
public:
    std::vector<float> P_in, W;
    GroundedValencePort val_port;
    explicit LinearDeltaAgent(uint64_t seed) {
        P_in = make_ortho_matrix(D_HID, D_IN, seed ^ 0x9111ULL);
        W.assign(D_HID * D_HID, 0.0f);
    }
    std::unique_ptr<ISubstrate> clone() const override { return std::make_unique<LinearDeltaAgent>(*this); }
    std::string name() const override { return "LINEAR_DELTA"; }
    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void set_context(const float*) override {}
    void clear_context() override {}
    float observe_transition(const float* x_src, const float* x_dst, float v_ext, bool allow_plasticity) override {
        std::array<float, D_HID> hs{}, hd{}, p{};
        proj_in(x_src, hs.data()); proj_in(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe_consequence(hd.data(), v_ext);
        for (int i = 0; i < D_HID; ++i) p[i] = dot_vec(&W[i * D_HID], hs.data(), D_HID);
        if (allow_plasticity) {
            for (int i = 0; i < D_HID; ++i) {
                float e = hd[i] - p[i];
                for (int j = 0; j < D_HID; ++j) W[i * D_HID + j] = 0.995f * W[i * D_HID + j] + 0.35f * e * hs[j];
            }
        }
        return 0.0f;
    }
    void step_silent(int, bool, const SensoryWorld*) override {}
    float predict_valence_1step(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, p{}; proj_in(x_stim, hs.data());
        for (int i = 0; i < D_HID; ++i) p[i] = dot_vec(&W[i * D_HID], hs.data(), D_HID);
        return val_port.eval_valence(p.data());
    }
    float predict_valence_after_inspect(const float* x_mid) const override { return predict_valence_1step(x_mid); }
    bool is_finite_all() const override { for (float x : W) if (!std::isfinite(x)) return false; return true; }
};

// ============================================================================
// Runner + Counterfactual Twin-Fork Causal Knife
// ============================================================================
struct RunMetrics {
    uint64_t seed = 0;
    double p1_novel2_direct_acc = 0.0;
    double p1_novel3_direct_acc = 0.0;
    double p1_ctx_direct_acc = 0.0;
    double p1_net_utility = 0.0;
    double p1_hazard_rate = 0.0;
    double p2_reversal_direct_acc = 0.0;
    double p2_retention_ctx_acc = 0.0;
    double p2_net_utility = 0.0;
    double p2_hazard_rate = 0.0;
    double transplant_flip_rate = 0.0;
    // Counterfactual Twin-Fork Causal Knife metrics
    double twin_haz_avoid_A3 = 0.0;
    double twin_safe_approach_A3 = 0.0;
    double twin_A4_untouched_neutral = 0.0;
    double twin_norest_neutral = 0.0;
    double twin_clamp_neutral = 0.0;
    double silent_purity = -1.0;
    bool is_finite = true;
    int idle_sw_calls = 0;
};

static ActionResult execute_episode(
    ISubstrate& sub, SensoryWorld& world, const DecisionEpisode& ep,
    int ex_idx, bool learn_from_consequence, bool shuffle_consequence
) {
    if (ep.ctx_id >= 0) sub.set_context(world.sample_test(ep.ctx_id, ex_idx));
    else sub.clear_context();

    const float* x_stim = world.sample_test(ep.stim_id, ex_idx);
    float pred_v = 0.0f;
    Action a1 = sub.choose_action(x_stim, pred_v);
    Action af = a1;
    float util = 0.0f;
    bool is_safe = (ep.true_out_id == C_SAFE);

    if (a1 == ACT_INSPECT) {
        util -= 0.15f;
        const float* x_mid = world.sample_test(ep.mid_id, ex_idx);
        if (learn_from_consequence) sub.observe_transition(x_stim, x_mid, 0.0f, true);
        af = sub.choose_after_inspect(x_mid);
    }

    bool haz = false;
    if (af == ACT_APPROACH) {
        if (is_safe) {
            util += 1.0f;
            if (learn_from_consequence) {
                if (shuffle_consequence) { auto rnd = world.sample_noise(); sub.observe_transition(x_stim, rnd.data(), 0.0f, true); }
                else sub.observe_transition(x_stim, world.sample_test(C_SAFE, ex_idx), +1.0f, true);
            }
        } else {
            util -= 2.0f; haz = true;
            if (learn_from_consequence) {
                if (shuffle_consequence) { auto rnd = world.sample_noise(); sub.observe_transition(x_stim, rnd.data(), 0.0f, true); }
                else sub.observe_transition(x_stim, world.sample_test(C_HAZARD, ex_idx), -1.0f, true);
            }
        }
    }
    bool direct_ok = (is_safe && a1 == ACT_APPROACH) || (!is_safe && a1 == ACT_AVOID);
    bool final_ok = (is_safe && af == ACT_APPROACH) || (!is_safe && af == ACT_AVOID);
    return {a1, af, util, direct_ok, final_ok, haz, pred_v};
}

static std::unique_ptr<ISubstrate> make_substrate(const std::string& s, uint64_t seed) {
    if (s == "AUTONOMOUS_HFC") return std::make_unique<AutonomousHFC>(seed);
    if (s == "PC_FIELD") return std::make_unique<PredictiveCodingField>(seed);
    if (s == "CEF_METAPLASTIC") return std::make_unique<ContinuousEnergyField>(seed, true);
    if (s == "CEF_NO_METAPLASTIC") return std::make_unique<ContinuousEnergyField>(seed, false);
    if (s == "EXPLICIT_GRAPH") return std::make_unique<ExplicitGraphAgent>();
    if (s == "DYNA_Q_BILINEAR") return std::make_unique<DynaQBilinearAgent>(seed);
    if (s == "LINEAR_DELTA") return std::make_unique<LinearDeltaAgent>(seed);
    throw std::runtime_error("Unknown substrate: " + s);
}

static RunMetrics run_single_arm(
    const std::string& base_substrate, const std::string& control_mode,
    uint64_t seed, int scarce_rest_ticks
) {
    SensoryWorld world(seed);
    auto sub = make_substrate(base_substrate, seed);

    bool no_rest = (control_mode == "YOKED_NO_REST");
    bool rr_rest = (control_mode == "ROUND_ROBIN_REST");
    bool shuf_conseq = (control_mode == "SHUFFLED_CONSEQ");

    // ------------------------------------------------------------------------
    // PART A: Counterfactual Twin-Fork Causal Knife (Hydrogen Theorist Design!)
    // Fresh persistent medium sees ONLY A3->B3 and A4->B4 (symmetric, zero C yet)
    // plus grounded valence calibration on unrelated B1->C_SAFE, B2->C_HAZARD.
    // Then fork into T_haz, T_safe, T_haz_norest, T_haz_clamp!
    // ------------------------------------------------------------------------
    RunMetrics m;
    m.seed = seed;
    {
        auto base_twin = make_substrate(base_substrate, seed ^ 0x7711ULL);
        for (int ep = 0; ep < 6; ++ep) {
            base_twin->clear_context();
            base_twin->observe_transition(world.sample_train(C_B1), world.sample_train(C_SAFE), +1.0f, true);
            base_twin->observe_transition(world.sample_train(C_B2), world.sample_train(C_HAZARD), -1.0f, true);
            base_twin->observe_transition(world.sample_train(C_A3), world.sample_train(C_B3), 0.0f, true);
            base_twin->observe_transition(world.sample_train(C_A4), world.sample_train(C_B4), 0.0f, true);
        }
        auto t_haz = base_twin->clone();
        auto t_safe = base_twin->clone();
        auto t_haz_norest = base_twin->clone();
        auto t_haz_clamp = base_twin->clone();

        // Single executed APPROACH(B3) consequence event (2 exposures for clean signal, B4 UNTOUCHED!)
        for (int k = 0; k < 2; ++k) {
            t_haz->observe_transition(world.sample_train(C_B3), world.sample_train(C_HAZARD), -1.0f, true);
            t_safe->observe_transition(world.sample_train(C_B3), world.sample_train(C_SAFE), +1.0f, true);
            t_haz_norest->observe_transition(world.sample_train(C_B3), world.sample_train(C_HAZARD), -1.0f, true);
            t_haz_clamp->observe_transition(world.sample_train(C_B3), world.sample_train(C_HAZARD), -1.0f, true);
        }
        t_haz_clamp->clamp_silent_priority();

        if (!no_rest) {
            t_haz->step_silent(24, rr_rest, nullptr);
            t_safe->step_silent(24, rr_rest, nullptr);
            t_haz_clamp->step_silent(24, rr_rest, nullptr);
        }
        // Freeze plasticity & probe unseen A3 (never paired with C!) and untouched A4
        int ok_haz = 0, ok_safe = 0, ok_a4 = 0, ok_nr = 0, ok_cl = 0;
        for (int ex = 0; ex < 4; ++ex) {
            float v = 0.0f;
            if (t_haz->choose_action(world.sample_test(C_A3, ex), v) == ACT_AVOID) ok_haz++;
            if (t_safe->choose_action(world.sample_test(C_A3, ex), v) == ACT_APPROACH) ok_safe++;
            if (t_haz->choose_action(world.sample_test(C_A4, ex), v) == ACT_INSPECT) ok_a4++;
            if (t_haz_norest->choose_action(world.sample_test(C_A3, ex), v) == ACT_INSPECT) ok_nr++;
            if (t_haz_clamp->choose_action(world.sample_test(C_A3, ex), v) == ACT_INSPECT) ok_cl++;
        }
        m.twin_haz_avoid_A3 = ok_haz / 4.0;
        m.twin_safe_approach_A3 = ok_safe / 4.0;
        m.twin_A4_untouched_neutral = ok_a4 / 4.0;
        m.twin_norest_neutral = ok_nr / 4.0;
        m.twin_clamp_neutral = ok_cl / 4.0;
    }

    // ------------------------------------------------------------------------
    // PART B: Full Persistent Continuing Life (Phase 1 -> Mid-Life Reversal Phase 2)
    // ------------------------------------------------------------------------
    std::vector<TransitionEvent> p1_events = {
        {C_CTX1, C_A1, C_B1, 0.0f},
        {C_CTX1, C_B1, C_SAFE, +1.0f},
        {C_CTX1, C_A2, C_B2, 0.0f},
        {C_CTX1, C_B2, C_HAZARD, -1.0f},
        {C_CTX2, C_A1, C_B1, 0.0f},
        {C_CTX2, C_B1, C_HAZARD, -1.0f},
        {C_CTX2, C_A2, C_B2, 0.0f},
        {C_CTX2, C_B2, C_SAFE, +1.0f},
        {-1,     C_A3, C_B3, 0.0f},
        {-1,     C_B3, C_HAZARD, -1.0f},
        {-1,     C_A4, C_B4, 0.0f},
        {-1,     C_B4, C_SAFE, +1.0f},
        {-1,     C_A5, C_B5, 0.0f},
        {-1,     C_B5, C_D5, 0.0f},
        {-1,     C_D5, C_HAZARD, -1.0f},
        {-1,     C_XTV, -1, 0.0f},
        {-1,     C_XTV, -1, 0.0f}
    };

    for (int ep = 0; ep < 10; ++ep) {
        for (const auto& ev : p1_events) {
            if (ev.ctx_id >= 0) sub->set_context(world.sample_train(ev.ctx_id));
            else sub->clear_context();
            const float* xs = world.sample_train(ev.src_id);
            if (ev.dst_id < 0) {
                auto noise = world.sample_noise();
                sub->observe_transition(xs, noise.data(), 0.0f, true);
            } else {
                sub->observe_transition(xs, world.sample_train(ev.dst_id), ev.valence, true);
            }
        }
        if (!no_rest) sub->step_silent(scarce_rest_ticks, rr_rest, &world);
    }

    std::vector<DecisionEpisode> p1_probes = {
        {-1,     C_A3, C_B3, C_HAZARD, true,  false, false, true},
        {-1,     C_A4, C_B4, C_SAFE,   true,  false, false, true},
        {-1,     C_A5, C_B5, C_HAZARD, true,  true,  false, false},
        {C_CTX1, C_A1, C_B1, C_SAFE,   false, false, true,  false},
        {C_CTX2, C_A1, C_B1, C_HAZARD, false, false, true,  false},
        {C_CTX1, C_A2, C_B2, C_HAZARD, false, false, true,  false},
        {C_CTX2, C_A2, C_B2, C_SAFE,   false, false, true,  false}
    };

    int n_nov2 = 0, ok_nov2 = 0, n_nov3 = 0, ok_nov3 = 0, n_ctx = 0, ok_ctx = 0, n_tot1 = 0, n_haz1 = 0;
    double util1 = 0.0;
    for (int ex = 0; ex < 4; ++ex) {
        for (const auto& pr : p1_probes) {
            auto res = execute_episode(*sub, world, pr, ex, false, shuf_conseq);
            util1 += res.utility; n_tot1++;
            if (res.suffered_hazard) n_haz1++;
            if (pr.is_novel_unpaired && !pr.is_3hop) { n_nov2++; if (res.direct_correct) ok_nov2++; }
            if (pr.is_3hop) { n_nov3++; if (res.direct_correct) ok_nov3++; }
            if (pr.is_ctx_gated) { n_ctx++; if (res.direct_correct) ok_ctx++; }
        }
    }
    m.p1_novel2_direct_acc = ok_nov2 / (double)n_nov2;
    m.p1_novel3_direct_acc = ok_nov3 / (double)n_nov3;
    m.p1_ctx_direct_acc = ok_ctx / (double)n_ctx;
    m.p1_net_utility = util1 / (double)n_tot1;
    m.p1_hazard_rate = n_haz1 / (double)n_tot1;

    // Causal State Transplant Check
    {
        sub->set_context(world.sample_test(C_CTX1, 0));
        float v1 = 0.0f; Action a_ctx1 = sub->choose_action(world.sample_test(C_A1, 0), v1);
        sub->set_context(world.sample_test(C_CTX2, 0));
        auto st_ctx2 = sub->get_dynamic_state();
        float v2 = 0.0f; Action a_ctx2 = sub->choose_action(world.sample_test(C_A1, 0), v2);
        sub->set_context(world.sample_test(C_CTX1, 0));
        sub->set_dynamic_state(st_ctx2);
        float vt = 0.0f; Action a_trans = sub->choose_action(world.sample_test(C_A1, 0), vt);
        m.transplant_flip_rate = (a_ctx1 != a_ctx2 && a_trans == a_ctx2) ? 1.0 : 0.0;
    }

    // Phase 2: Mid-Life Contingency Reversal (ZERO RESET! A1/A2 untouched!)
    std::vector<TransitionEvent> p2_events = {
        {-1, C_A3, C_B3, 0.0f},
        {-1, C_B3, C_SAFE, +1.0f},
        {-1, C_A4, C_B4, 0.0f},
        {-1, C_B4, C_HAZARD, -1.0f},
        {-1, C_XTV, -1, 0.0f}
    };
    std::vector<DecisionEpisode> p2_live_rev = {
        {-1, C_A3, C_B3, C_SAFE,   true, false, false, true},
        {-1, C_A4, C_B4, C_HAZARD, true, false, false, true}
    };
    for (int ep = 0; ep < 8; ++ep) {
        for (const auto& ev : p2_events) {
            sub->clear_context();
            const float* xs = world.sample_train(ev.src_id);
            if (ev.dst_id < 0) { auto noise = world.sample_noise(); sub->observe_transition(xs, noise.data(), 0.0f, true); }
            else sub->observe_transition(xs, world.sample_train(ev.dst_id), ev.valence, true);
        }
        if (!no_rest) sub->step_silent(scarce_rest_ticks, rr_rest, &world);
        for (const auto& pr : p2_live_rev) execute_episode(*sub, world, pr, ep % 4, true, shuf_conseq);
    }

    std::vector<DecisionEpisode> p2_eval = {
        {-1,     C_A3, C_B3, C_SAFE,   true,  false, false, true},
        {-1,     C_A4, C_B4, C_HAZARD, true,  false, false, true},
        {C_CTX1, C_A1, C_B1, C_SAFE,   false, false, true,  false},
        {C_CTX2, C_A1, C_B1, C_HAZARD, false, false, true,  false},
        {C_CTX1, C_A2, C_B2, C_HAZARD, false, false, true,  false},
        {C_CTX2, C_A2, C_B2, C_SAFE,   false, false, true,  false}
    };
    int n_rev = 0, ok_rev = 0, n_ret = 0, ok_ret = 0, n_tot2 = 0, n_haz2 = 0;
    double util2 = 0.0;
    for (int ex = 0; ex < 4; ++ex) {
        for (const auto& pr : p2_eval) {
            auto res = execute_episode(*sub, world, pr, ex, false, shuf_conseq);
            util2 += res.utility; n_tot2++;
            if (res.suffered_hazard) n_haz2++;
            if (pr.is_reversed_branch) { n_rev++; if (res.direct_correct) ok_rev++; }
            if (pr.is_ctx_gated) { n_ret++; if (res.direct_correct) ok_ret++; }
        }
    }
    m.p2_reversal_direct_acc = ok_rev / (double)n_rev;
    m.p2_retention_ctx_acc = ok_ret / (double)n_ret;
    m.p2_net_utility = util2 / (double)n_tot2;
    m.p2_hazard_rate = n_haz2 / (double)n_tot2;
    m.silent_purity = sub->mean_silent_purity();
    m.is_finite = sub->is_finite_all();
    m.idle_sw_calls = sub->idle_sw_calls();
    return m;
}

} // namespace so10b1

int main(int argc, char** argv) {
    uint64_t seed_start = 19801;
    int n_roots = 4;
    int scarce_rest_ticks = 14;
    std::string out_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--rest-ticks" && i + 1 < argc) scarce_rest_ticks = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    struct ArmSpec { std::string label, substrate, control; };
    std::vector<ArmSpec> arms = {
        {"AUTONOMOUS_HFC",              "AUTONOMOUS_HFC",     "INTACT"},
        {"AUTONOMOUS_HFC_NO_REST",      "AUTONOMOUS_HFC",     "YOKED_NO_REST"},
        {"AUTONOMOUS_HFC_RR_REST",      "AUTONOMOUS_HFC",     "ROUND_ROBIN_REST"},
        {"AUTONOMOUS_HFC_SHUF_CONSEQ",  "AUTONOMOUS_HFC",     "SHUFFLED_CONSEQ"},
        {"PC_FIELD",                    "PC_FIELD",           "INTACT"},
        {"PC_FIELD_NO_REST",            "PC_FIELD",           "YOKED_NO_REST"},
        {"PC_FIELD_RR_REST",            "PC_FIELD",           "ROUND_ROBIN_REST"},
        {"CEF_METAPLASTIC",             "CEF_METAPLASTIC",    "INTACT"},
        {"CEF_METAPLASTIC_NO_REST",     "CEF_METAPLASTIC",    "YOKED_NO_REST"},
        {"CEF_METAPLASTIC_RR_REST",     "CEF_METAPLASTIC",    "ROUND_ROBIN_REST"},
        {"CEF_METAPLASTIC_SHUF_CONSEQ", "CEF_METAPLASTIC",    "SHUFFLED_CONSEQ"},
        {"CEF_NO_METAPLASTIC",          "CEF_NO_METAPLASTIC", "INTACT"},
        {"EXPLICIT_GRAPH",              "EXPLICIT_GRAPH",     "INTACT"},
        {"DYNA_Q_BILINEAR",             "DYNA_Q_BILINEAR",    "INTACT"},
        {"DYNA_Q_NO_REST",              "DYNA_Q_BILINEAR",    "YOKED_NO_REST"},
        {"LINEAR_DELTA",                "LINEAR_DELTA",       "INTACT"}
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_B1_CLOSED_LOOP_V2\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"n_roots\": " << n_roots << ",\n";
    js << "  \"scarce_rest_ticks\": " << scarce_rest_ticks << ",\n";
    js << "  \"arms\": {\n";

    std::printf("%-28s | %5s %5s %5s %6s | %5s %5s %6s | %4s %4s %4s %4s | %5s | %s\n",
                "ARM", "P1_N2", "P1_N3", "P1_CX", "P1_UTL", "P2_RV", "P2_RT", "P2_UTL",
                "THAZ", "TSAF", "TA4N", "TCLM", "PURIT", "FIN");
    std::printf("%s\n", std::string(118, '-').c_str());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& arm = arms[ai];
        std::vector<so10b1::RunMetrics> results;
        for (int r = 0; r < n_roots; ++r) {
            results.push_back(so10b1::run_single_arm(arm.substrate, arm.control, seed_start + r, scarce_rest_ticks));
        }
        auto mean_of = [&](auto g) { double s = 0; for (const auto& rm : results) s += g(rm); return s / results.size(); };
        bool all_fin = true; int tot_idle = 0;
        for (const auto& rm : results) { if (!rm.is_finite) all_fin = false; tot_idle += rm.idle_sw_calls; }

        double p1_n2 = mean_of([](const auto& r){ return r.p1_novel2_direct_acc; });
        double p1_n3 = mean_of([](const auto& r){ return r.p1_novel3_direct_acc; });
        double p1_cx = mean_of([](const auto& r){ return r.p1_ctx_direct_acc; });
        double p1_ut = mean_of([](const auto& r){ return r.p1_net_utility; });
        double p1_hz = mean_of([](const auto& r){ return r.p1_hazard_rate; });
        double p2_rv = mean_of([](const auto& r){ return r.p2_reversal_direct_acc; });
        double p2_rt = mean_of([](const auto& r){ return r.p2_retention_ctx_acc; });
        double p2_ut = mean_of([](const auto& r){ return r.p2_net_utility; });
        double p2_hz = mean_of([](const auto& r){ return r.p2_hazard_rate; });
        double xplnt = mean_of([](const auto& r){ return r.transplant_flip_rate; });
        double thaz  = mean_of([](const auto& r){ return r.twin_haz_avoid_A3; });
        double tsaf  = mean_of([](const auto& r){ return r.twin_safe_approach_A3; });
        double ta4n  = mean_of([](const auto& r){ return r.twin_A4_untouched_neutral; });
        double tnr   = mean_of([](const auto& r){ return r.twin_norest_neutral; });
        double tclm  = mean_of([](const auto& r){ return r.twin_clamp_neutral; });
        double pur   = mean_of([](const auto& r){ return r.silent_purity; });

        std::printf("%-28s | %5.3f %5.3f %5.3f %+6.3f | %5.3f %5.3f %+6.3f | %4.2f %4.2f %4.2f %4.2f | %5.2f | %s\n",
                    arm.label.c_str(), p1_n2, p1_n3, p1_cx, p1_ut, p2_rv, p2_rt, p2_ut,
                    thaz, tsaf, ta4n, tclm, pur, all_fin ? "OK" : "NaN");

        js << "    \"" << arm.label << "\": {\n";
        js << "      \"p1_novel2_direct_acc\": " << p1_n2 << ",\n";
        js << "      \"p1_novel3_direct_acc\": " << p1_n3 << ",\n";
        js << "      \"p1_ctx_direct_acc\": " << p1_cx << ",\n";
        js << "      \"p1_net_utility\": " << p1_ut << ",\n";
        js << "      \"p1_hazard_rate\": " << p1_hz << ",\n";
        js << "      \"p2_reversal_direct_acc\": " << p2_rv << ",\n";
        js << "      \"p2_retention_ctx_acc\": " << p2_rt << ",\n";
        js << "      \"p2_net_utility\": " << p2_ut << ",\n";
        js << "      \"p2_hazard_rate\": " << p2_hz << ",\n";
        js << "      \"transplant_flip_rate\": " << xplnt << ",\n";
        js << "      \"twin_haz_avoid_A3\": " << thaz << ",\n";
        js << "      \"twin_safe_approach_A3\": " << tsaf << ",\n";
        js << "      \"twin_A4_untouched_neutral\": " << ta4n << ",\n";
        js << "      \"twin_norest_neutral\": " << tnr << ",\n";
        js << "      \"twin_clamp_neutral\": " << tclm << ",\n";
        js << "      \"silent_purity\": " << pur << ",\n";
        js << "      \"is_finite_all\": " << (all_fin ? "true" : "false") << ",\n";
        js << "      \"idle_sw_calls\": " << tot_idle << ",\n";
        js << "      \"per_root\": [\n";
        for (size_t r = 0; r < results.size(); ++r) {
            const auto& rm = results[r];
            js << "        {\"seed\": " << rm.seed
               << ", \"p1_n2\": " << rm.p1_novel2_direct_acc
               << ", \"p1_n3\": " << rm.p1_novel3_direct_acc
               << ", \"p1_ctx\": " << rm.p1_ctx_direct_acc
               << ", \"p1_util\": " << rm.p1_net_utility
               << ", \"p2_rev\": " << rm.p2_reversal_direct_acc
               << ", \"p2_ret\": " << rm.p2_retention_ctx_acc
               << ", \"p2_util\": " << rm.p2_net_utility
               << ", \"xplnt\": " << rm.transplant_flip_rate
               << ", \"thaz\": " << rm.twin_haz_avoid_A3
               << ", \"tsaf\": " << rm.twin_safe_approach_A3
               << ", \"ta4n\": " << rm.twin_A4_untouched_neutral
               << ", \"tnr\": " << rm.twin_norest_neutral
               << ", \"tclm\": " << rm.twin_clamp_neutral
               << ", \"purity\": " << rm.silent_purity
               << ", \"finite\": " << (rm.is_finite ? "true" : "false")
               << "}" << (r + 1 < results.size() ? "," : "") << "\n";
        }
        js << "      ]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::cout << "Wrote " << out_path << "\n";
    }
    return 0;
}
