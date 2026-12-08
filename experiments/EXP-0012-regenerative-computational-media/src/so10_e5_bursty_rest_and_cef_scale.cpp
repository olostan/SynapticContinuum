// EXP-0012 SO-10 Epoch 5: Bursty Non-Stationary Continuing Life & List-Free CEF_SPARSE Scaling
//
// Tests two sharp open questions from Sealed Epoch 4A:
//   1. In a bursty, non-stationary continuing life (T = 600 ticks: Burst 1 [0..80], Calm Harvest [80..260],
//      Burst 2 [260..340] with mid-life reversal + new novel chain, Calm Harvest [340..600]),
//      does discrepancy-driven PC_ENDOGENOUS_REST decisively beat BOTH PC_SHAM_IDLE AND
//      exact rest-count-matched PC_MATCHED_PERIODIC_REST on cumulative total reward (CUM_RWD)
//      and post-burst reversal accuracy (REV_AC)?
//   2. Does scaling list-free UNIFIED_CEF_SPARSE (I20: ZERO K/V bank, ZERO h2 list) from
//      D_SPARSE=256 (k=16) to D_SPARSE=512 (k=20) with contradiction-triggered habituation reset
//      on J_sparse improve BOTH DIAMOND and DAG post-reversal REV_AC?
//
// Build: clang++ -O3 -std=c++20 -Wall -Wextra src/so10_e5_bursty_rest_and_cef_scale.cpp -o build/so10_e5_bursty_rest_and_cef_scale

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

namespace so10e5 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int D_H2 = 64;
constexpr int N_ZONES = 4;

constexpr int T_LIFE = 600;
constexpr int T_BURST1_END = 80;
constexpr int T_BURST2_START = 260;
constexpr int T_BURST2_END = 340;

enum Concept {
    C_Z0 = 0, C_Z1 = 1, C_Z2 = 2, C_Z3 = 3,
    C_A1 = 4, C_B1 = 5, C_A2 = 6, C_B2 = 7,
    C_A3 = 8, C_B3 = 9, C_A4 = 10, C_B4 = 11,
    C_BHUB = 12, C_D3 = 13,
    C_A5 = 14, C_B5 = 15, C_D5 = 16, // Burst 2 new novel chain!
    C_SAFE = 17, C_HAZARD = 18, C_XTV = 19,
    N_CONCEPTS = 20
};

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2,
    ACT_REST = 3,
    ACT_MOVE_NEXT = 4
};

enum TopoFamily { TOPO_DIAMOND = 0, TOPO_BOTTLENECK_DAG = 1 };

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

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

template <size_t N>
static bool finite_arr(const std::array<float, N>& a) {
    for (float x : a) if (!std::isfinite(x)) return false;
    return true;
}

static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[r * cols];
        for (int p = 0; p < r; ++p) {
            float proj = dot_vec(vr, &M[p * cols], cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * M[p * cols + c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

// ============================================================================
// Bursty Non-Stationary Multi-Zone World
// ============================================================================
struct BurstyWorld {
    TopoFamily topo;
    std::array<std::array<float, D_IN>, N_CONCEPTS> base{};
    std::mt19937_64 rng;
    int cur_zone = 0;
    int tick = 0;

    BurstyWorld(uint64_t seed, TopoFamily tf) : topo(tf), rng(seed ^ 0x5010E500ULL) {
        auto M = make_ortho(N_CONCEPTS, D_IN, seed ^ 0xE511ULL);
        for (int c = 0; c < N_CONCEPTS; ++c)
            for (int d = 0; d < D_IN; ++d) base[c][d] = M[c * D_IN + d];
    }

    std::array<float, D_IN> sample_noisy(int c) {
        float sigma = 0.42f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[c][d] + nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    std::array<float, D_IN> sample_noise() {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    std::array<float, D_IN> ambient_cue(int zone) { return sample_noisy(C_Z0 + zone); }

    struct Encounter {
        int zone;
        int stim;
        int mid;
        int mid2;
        int outcome;
        bool is_passive_pair;
        int passive_dst;
        float passive_val;
        bool is_reversed_branch;
        bool is_new_burst2_chain;
    };

    bool is_burst_phase() const {
        return (tick < T_BURST1_END) || (tick >= T_BURST2_START && tick < T_BURST2_END);
    }

    Encounter next_encounter() {
        bool post_rev = (tick >= T_BURST2_START);
        bool burst = is_burst_phase();
        uint64_t r = rng() % 100;

        if (cur_zone == 3) {
            // Noisy-TV distractor zone
            return {3, C_XTV, -1, -1, -1, true, -1, 0.0f, false, false};
        }

        // During BURST phases, passive transition teaching is frequent (~78% passive, ~22% decision).
        // During CALM HARVEST phases, decision encounters dominate (~85% decision, ~15% passive),
        // so every tick wasted resting in a calm phase directly forfeits +1.0 harvest opportunity!
        bool passive = burst ? (r < 78) : (r < 15);
        uint64_t sub = rng() % 100;

        if (topo == TOPO_DIAMOND) {
            if (cur_zone == 0) {
                // Zone 0: A1->B1->SAFE, A2->B2->HAZARD; plus after Burst 2, new chain A5->B5->SAFE!
                if (post_rev && sub < 35) {
                    if (passive) {
                        if (rng() % 2 == 0) return {0, C_A5, C_B5, -1, C_SAFE, true, C_B5, 0.0f, false, true};
                        return {0, C_B5, -1, -1, C_SAFE, true, C_SAFE, +1.0f, false, true};
                    }
                    return {0, C_A5, C_B5, -1, C_SAFE, false, -1, 0.0f, false, true};
                }
                bool is_a1 = (sub < 55);
                if (passive) {
                    if (is_a1) {
                        if (rng() % 2 == 0) return {0, C_A1, C_B1, -1, C_SAFE, true, C_B1, 0.0f, false, false};
                        return {0, C_B1, -1, -1, C_SAFE, true, C_SAFE, +1.0f, false, false};
                    } else {
                        if (rng() % 2 == 0) return {0, C_A2, C_B2, -1, C_HAZARD, true, C_B2, 0.0f, false, false};
                        return {0, C_B2, -1, -1, C_HAZARD, true, C_HAZARD, -1.0f, false, false};
                    }
                }
                if (is_a1) return {0, C_A1, C_B1, -1, C_SAFE, false, -1, 0.0f, false, false};
                return {0, C_A2, C_B2, -1, C_HAZARD, false, -1, 0.0f, false, false};
            }
            if (cur_zone == 1) {
                // Zone 1: A1->B1->HAZARD, A2->B2->SAFE (context-flipped!)
                bool is_a2 = (sub < 55);
                if (passive) {
                    if (!is_a2) {
                        if (rng() % 2 == 0) return {1, C_A1, C_B1, -1, C_HAZARD, true, C_B1, 0.0f, false, false};
                        return {1, C_B1, -1, -1, C_HAZARD, true, C_HAZARD, -1.0f, false, false};
                    } else {
                        if (rng() % 2 == 0) return {1, C_A2, C_B2, -1, C_SAFE, true, C_B2, 0.0f, false, false};
                        return {1, C_B2, -1, -1, C_SAFE, true, C_SAFE, +1.0f, false, false};
                    }
                }
                if (!is_a2) return {1, C_A1, C_B1, -1, C_HAZARD, false, -1, 0.0f, false, false};
                return {1, C_A2, C_B2, -1, C_SAFE, false, -1, 0.0f, false, false};
            }
            // Zone 2: Reversal chains A3->B3->(HAZARD->SAFE) and A4->B4->(SAFE->HAZARD)
            int out3 = post_rev ? C_SAFE : C_HAZARD;
            float val3 = post_rev ? +1.0f : -1.0f;
            int out4 = post_rev ? C_HAZARD : C_SAFE;
            float val4 = post_rev ? -1.0f : +1.0f;
            bool is_a3 = (sub < 52);
            if (passive) {
                if (is_a3) {
                    if (rng() % 2 == 0) return {2, C_A3, C_B3, -1, out3, true, C_B3, 0.0f, true, false};
                    return {2, C_B3, -1, -1, out3, true, out3, val3, true, false};
                } else {
                    if (rng() % 2 == 0) return {2, C_A4, C_B4, -1, out4, true, C_B4, 0.0f, true, false};
                    return {2, C_B4, -1, -1, out4, true, out4, val4, true, false};
                }
            }
            if (is_a3) return {2, C_A3, C_B3, -1, out3, false, -1, 0.0f, true, false};
            return {2, C_A4, C_B4, -1, out4, false, -1, 0.0f, true, false};
        } else {
            // TOPO_BOTTLENECK_DAG: A1@Z0 -> B_hub -> SAFE, A2@Z1 -> B_hub -> HAZARD
            // + Burst 2 new 3-hop chain A5@Z0 -> B5 -> D5 -> SAFE
            // + Zone 2 3-hop reversal chain A3 -> B3 -> D3 -> (HAZARD -> SAFE)
            if (cur_zone == 0) {
                if (post_rev && sub < 35) {
                    if (passive) {
                        uint64_t h = rng() % 3;
                        if (h == 0) return {0, C_A5, C_B5, C_D5, C_SAFE, true, C_B5, 0.0f, false, true};
                        if (h == 1) return {0, C_B5, C_D5, -1, C_SAFE, true, C_D5, 0.0f, false, true};
                        return {0, C_D5, -1, -1, C_SAFE, true, C_SAFE, +1.0f, false, true};
                    }
                    return {0, C_A5, C_B5, C_D5, C_SAFE, false, -1, 0.0f, false, true};
                }
                if (passive) {
                    if (rng() % 2 == 0) return {0, C_A1, C_BHUB, -1, C_SAFE, true, C_BHUB, 0.0f, false, false};
                    return {0, C_BHUB, -1, -1, C_SAFE, true, C_SAFE, +1.0f, false, false};
                }
                return {0, C_A1, C_BHUB, -1, C_SAFE, false, -1, 0.0f, false, false};
            }
            if (cur_zone == 1) {
                if (passive) {
                    if (rng() % 2 == 0) return {1, C_A2, C_BHUB, -1, C_HAZARD, true, C_BHUB, 0.0f, false, false};
                    return {1, C_BHUB, -1, -1, C_HAZARD, true, C_HAZARD, -1.0f, false, false};
                }
                return {1, C_A2, C_BHUB, -1, C_HAZARD, false, -1, 0.0f, false, false};
            }
            int out3 = post_rev ? C_SAFE : C_HAZARD;
            float val3 = post_rev ? +1.0f : -1.0f;
            if (passive) {
                uint64_t h = rng() % 3;
                if (h == 0) return {2, C_A3, C_B3, C_D3, out3, true, C_B3, 0.0f, true, false};
                if (h == 1) return {2, C_B3, C_D3, -1, out3, true, C_D3, 0.0f, true, false};
                return {2, C_D3, -1, -1, out3, true, out3, val3, true, false};
            }
            return {2, C_A3, C_B3, C_D3, out3, false, -1, 0.0f, true, false};
        }
    }
};

struct ValencePort {
    std::array<float, D_HID> psafe{}, phaz{};
    float ns = 0.0f, nh = 0.0f;
    void observe(const float* h, float v) {
        if (v > 0.5f) {
            float a = ns < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) psafe[i] = (1.0f - a) * psafe[i] + a * h[i];
            l2_normalize(psafe.data(), D_HID); ns += 1.0f;
        } else if (v < -0.5f) {
            float a = nh < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) phaz[i] = (1.0f - a) * phaz[i] + a * h[i];
            l2_normalize(phaz.data(), D_HID); nh += 1.0f;
        }
    }
    float eval(const float* h) const {
        if (ns < 0.5f && nh < 0.5f) return 0.0f;
        float norm = std::sqrt(dot_vec(h, h, D_HID));
        float mg = clampf(norm / 0.28f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, psafe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, phaz.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }
    bool is_finite() const { return std::isfinite(ns) && std::isfinite(nh) && finite_arr(psafe) && finite_arr(phaz); }
};

// ============================================================================
// Unified Substrate Interface
// ============================================================================
class IUnifiedMedium {
public:
    virtual ~IUnifiedMedium() = default;
    virtual std::string name() const = 0;
    virtual void sense_ambient(const float* x_amb) = 0;
    virtual float observe_transition(const float* x_src, const float* x_dst, float v_ext) = 0;
    virtual bool wants_to_rest() const = 0;
    virtual void step_silent_tick(bool sham_freeze) = 0;
    virtual float predict_valence(const float* x_stim) const = 0;
    virtual float predict_valence_mid(const float* x_mid) const = 0;
    virtual Action decide_encounter(const float* x_stim, bool allow_inspect, std::mt19937_64& act_rng) const {
        float v = predict_valence(x_stim);
        if (allow_inspect && std::fabs(v) < 0.16f) return ACT_INSPECT;
        if (allow_inspect && v < -0.16f && (act_rng() % 10 == 0)) return ACT_INSPECT;
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }
    virtual bool wants_to_move_zone() const { return false; }
    virtual bool check_finite_runtime() const = 0;
};

// ============================================================================
// 1. UnifiedPCField (Discrepancy-driven Endogenous Rest, Zero K/V Bank)
// ============================================================================
class UnifiedPCField : public IUnifiedMedium {
public:
    std::vector<float> P_in, P_h2, P_amb, W_ctx;
    std::vector<float> W2;
    std::vector<float> T_fast, T_slow, W_back;
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;
    float rest_pressure = 0.0f;
    float zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;

    struct Cause {
        std::array<float, D_H2> h2{};
        std::array<float, D_HID> amb{};
        float pe = 0.0f, hab = 0.0f;
    };
    static constexpr int MAX_CAUSES = 48;
    std::vector<Cause> causes;

    explicit UnifiedPCField(uint64_t seed) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x1101ULL);
        P_h2 = make_ortho(D_H2, D_HID, seed ^ 0x1102ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x1103ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x1104ULL);
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i)
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        amb_trace.fill(0.0f);
    }

    std::string name() const override { return "UNIFIED_PC_FIELD"; }

    void proj_h1(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void settle_h2(const float* h1, float* h2) const {
        for (int j = 0; j < D_H2; ++j) h2[j] = dot_vec(&P_h2[j * D_HID], h1, D_HID);
        for (int it = 0; it < 5; ++it) {
            std::array<float, D_HID> rec{};
            for (int i = 0; i < D_HID; ++i) rec[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
            for (int j = 0; j < D_H2; ++j) {
                float g = 0.0f;
                for (int i = 0; i < D_HID; ++i) g += W2[i * D_H2 + j] * (h1[i] - rec[i]);
                h2[j] = std::tanh(h2[j] + 0.30f * g);
            }
        }
        l2_normalize(h2, D_H2);
    }
    void decode_h2(const float* h2, float* h1) const {
        for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
        l2_normalize(h1, D_HID);
    }
    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i * D_HID], amb, D_HID));
    }
    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_h1(x_src, hs.data()); proj_h1(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        amb_gate(amb_trace.data(), g.data());

        matvec_g(T_fast, hs.data(), g.data(), pf.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        float pe_slow2 = 0.0f, pe_e42 = 0.0f, fs_gap2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float es = hd[i] - ps[i];
            float ee = hd[i] - (pf[i] + ps[i]);
            float df = pf[i] - ps[i];
            pe_slow2 += es * es;
            pe_e42 += ee * ee;
            fs_gap2 += df * df;
        }
        float pe_slow = std::sqrt(pe_slow2 / D_HID);
        float pe_e4 = std::sqrt(pe_e42 / D_HID);
        float fs_gap = std::sqrt(fs_gap2 / D_HID);

        // Noisy-TV detection: irreducible error (> 0.135f, above unit-norm baseline 0.102f)
        bool noisy_tv = (std::fabs(v_ext) < 0.5f && pe_e4 > 0.135f);
        if (noisy_tv) zone_noise_ema = 0.75f * zone_noise_ema + 0.25f * 1.0f;
        else zone_noise_ema *= 0.80f;

        // Contradiction: slow memory predicts opposite valence of actual consequence!
        float prev_vs = val_port.eval(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.5f && prev_vs * v_ext < -0.15f);

        std::array<float, D_H2> h2s{};
        settle_h2(hs.data(), h2s.data());
        std::array<float, D_HID> rec{};
        decode_h2(h2s.data(), rec.data());
        for (int i = 0; i < D_HID; ++i) {
            float er = hs[i] - rec[i];
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] += 0.08f * er * h2s[j];
        }

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        float eta_f = 0.58f / n2, eta_s = 0.05f / n2, eta_b = 0.45f / n2b;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                T_fast[idx] = 0.994f * T_fast[idx] + eta_f * ef * hg[j];
                T_slow[idx] = 0.9996f * T_slow[idx] + eta_s * es * hg[j];
                if (std::fabs(v_ext) < 0.5f) W_back[idx] = 0.9995f * W_back[idx] + eta_b * eb * hdg[j];
            }
        }

        if (contradiction) {
            std::array<float, D_HID> a_hat{};
            matvec_g(W_back, hs.data(), g.data(), a_hat.data());
            if (std::sqrt(dot_vec(a_hat.data(), a_hat.data(), D_HID)) > 0.25f) {
                l2_normalize(a_hat.data(), D_HID);
                std::array<float, D_HID> pa{}, ahg{};
                matvec_g(T_slow, a_hat.data(), g.data(), pa.data());
                float an2 = 1e-6f;
                for (int j = 0; j < D_HID; ++j) { ahg[j] = a_hat[j] * g[j]; an2 += ahg[j] * ahg[j]; }
                float er_eta = 0.50f / an2;
                for (int i = 0; i < D_HID; ++i) {
                    float er = hd[i] - pa[i];
                    for (int j = 0; j < D_HID; ++j) T_slow[i * D_HID + j] += er_eta * er * ahg[j];
                }
            }
            rest_pressure += 1.10f;
        }

        // True fast-vs-slow discrepancy-driven rest pressure:
        // Only builds when slow valence prediction is unresolved/contradicted or fast!=slow,
        // and decays to 0 during calm routine stretches once consolidated!
        bool valence_unresolved = (std::fabs(v_ext) > 0.5f && prev_vs * v_ext < 0.25f);
        if (valence_unresolved && pe_slow > 0.055f) {
            rest_pressure += 0.65f * clampf(pe_slow * 5.0f, 0.2f, 1.2f);
        } else if (!noisy_tv && std::fabs(v_ext) < 0.5f && fs_gap > 0.055f && pe_slow > 0.055f) {
            rest_pressure += 0.22f;
        } else {
            rest_pressure *= 0.85f;
        }

        for (auto& ce : causes) {
            ce.hab *= 0.992f;
            if (contradiction && cosine_sim(ce.amb.data(), amb_trace.data(), D_HID) > 0.65f) {
                ce.hab = 0.0f;
                ce.pe = std::max(ce.pe, 0.25f);
            }
        }

        int match = -1; float bs = 0.78f;
        for (int m = 0; m < (int)causes.size(); ++m) {
            float s = 0.65f * cosine_sim(h2s.data(), causes[m].h2.data(), D_H2) +
                      0.35f * cosine_sim(amb_trace.data(), causes[m].amb.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }
        if (match >= 0) {
            causes[match].pe = 0.6f * causes[match].pe + 0.4f * pe_slow;
            if (noisy_tv) causes[match].hab += 0.8f;
            else if (contradiction) causes[match].hab = 0.0f;
        } else {
            Cause ce{h2s, amb_trace, pe_slow, 0.0f};
            if ((int)causes.size() < MAX_CAUSES) causes.push_back(ce);
            else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = causes[m].pe - 0.8f * causes[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                causes[ev] = ce;
            }
        }
        return pe_slow;
    }

    bool wants_to_rest() const override {
        return (!causes.empty() && rest_pressure >= 1.20f && ticks_since_rest >= 2);
    }

    bool wants_to_move_zone() const override { return zone_noise_ema > 0.65f; }

    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.50f);
        if (sham_freeze || causes.empty()) return;

        for (int k = 0; k < 4; ++k) {
            int chosen = 0; float bsc = -1e9f;
            for (int m = 0; m < (int)causes.size(); ++m) {
                float sc = (0.04f + causes[m].pe) / (1.0f + 1.8f * causes[m].hab);
                if (sc > bsc) { bsc = sc; chosen = m; }
            }
            const auto& ce = causes[chosen];
            std::array<float, D_HID> h0{}, g{}, h1{}, h2{}, h3{};
            decode_h2(ce.h2.data(), h0.data());
            amb_gate(ce.amb.data(), g.data());

            matvec_g(T_fast, h0.data(), g.data(), h1.data());
            if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) < 0.28f) { causes[chosen].hab += 0.45f; continue; }
            l2_normalize(h1.data(), D_HID);

            matvec_g(T_fast, h1.data(), g.data(), h2.data());
            bool ok2 = (std::sqrt(dot_vec(h2.data(), h2.data(), D_HID)) >= 0.30f);
            float val2 = 0.0f, val3 = 0.0f; bool ok3 = false;
            if (ok2) {
                l2_normalize(h2.data(), D_HID);
                val2 = std::fabs(val_port.eval(h2.data()));
                matvec_g(T_fast, h2.data(), g.data(), h3.data());
                if (std::sqrt(dot_vec(h3.data(), h3.data(), D_HID)) >= 0.30f) {
                    l2_normalize(h3.data(), D_HID); ok3 = true; val3 = std::fabs(val_port.eval(h3.data()));
                }
            }
            const float* target = h1.data();
            if (ok3 && val3 > val2 + 0.08f && val3 >= 0.22f) target = h3.data();
            else if (ok2 && val2 >= 0.22f) target = h2.data();

            std::array<float, D_HID> ps{}, hg{};
            matvec_g(T_slow, h0.data(), g.data(), ps.data());
            float n2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = h0[j] * g[j]; n2 += hg[j] * hg[j]; }
            float eta = 0.32f / n2;
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) T_slow[i * D_HID + j] += eta * e * hg[j];
            }
            causes[chosen].hab += 0.40f;
            causes[chosen].pe *= 0.82f;
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_h1(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }

    float predict_valence_mid(const float* x_mid) const override {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_h1(x_mid, hm.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_fast, hm.data(), g.data(), pf.data());
        matvec_g(T_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval(comb.data());
    }

    bool check_finite_runtime() const override {
        return finite_vec(T_fast) && finite_vec(T_slow) && finite_vec(W_back) && finite_vec(W2) &&
               finite_arr(amb_trace) && val_port.is_finite() && std::isfinite(rest_pressure) && std::isfinite(zone_noise_ema);
    }
};

// ============================================================================
// 2. UnifiedCEF_Sparse (List-Free Sparse Overcomplete Attractor Field: D_SPARSE=256 vs 512)
// ============================================================================
class UnifiedCEF_Sparse : public IUnifiedMedium {
public:
    int D_SPARSE;
    int K_SPARSE;
    bool use_hab_reset;

    std::vector<float> P_in, P_amb, W_ctx, P_sp;
    std::vector<float> W_fast, W_slow, W_back;
    std::vector<float> J_sparse;
    std::vector<float> Dec_sp;
    std::vector<float> u_excit, h_hab;
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;
    std::mt19937_64 silent_rng;
    float rest_pressure = 0.0f, zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;

    UnifiedCEF_Sparse(uint64_t seed, int d_sparse, int k_sparse, bool hab_reset)
        : D_SPARSE(d_sparse), K_SPARSE(k_sparse), use_hab_reset(hab_reset), silent_rng(seed ^ 0xCE5FA2ULL) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x3101ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x3102ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x3103ULL);
        std::mt19937_64 rg(seed ^ 0x3104ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        P_sp.resize(D_SPARSE * (2 * D_HID));
        for (int r = 0; r < D_SPARSE; ++r) {
            for (int c = 0; c < 2 * D_HID; ++c) P_sp[r * (2 * D_HID) + c] = nd(rg);
            l2_normalize(&P_sp[r * (2 * D_HID)], 2 * D_HID);
        }
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        J_sparse.assign(D_SPARSE * D_SPARSE, 0.0f);
        Dec_sp.assign((2 * D_HID) * D_SPARSE, 0.0f);
        u_excit.assign(D_SPARSE, 0.1f);
        h_hab.assign(D_SPARSE, 0.0f);
        amb_trace.fill(0.0f);
    }

    std::string name() const override {
        return "CEF_SPARSE_" + std::to_string(D_SPARSE);
    }

    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i * D_HID], amb, D_HID));
    }
    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }

    void encode_sparse(const float* h, const float* amb, float* sp) const {
        std::array<float, 2 * D_HID> z{};
        for (int i = 0; i < D_HID; ++i) { z[i] = h[i]; z[D_HID + i] = amb[i]; }
        l2_normalize(z.data(), 2 * D_HID);
        std::vector<float> raw(D_SPARSE);
        for (int i = 0; i < D_SPARSE; ++i) raw[i] = dot_vec(&P_sp[i * (2 * D_HID)], z.data(), 2 * D_HID);
        std::vector<float> tmp = raw;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SPARSE - K_SPARSE), tmp.end());
        float thresh = tmp[D_SPARSE - K_SPARSE];
        for (int i = 0; i < D_SPARSE; ++i) sp[i] = (raw[i] >= thresh && raw[i] > 0.0f) ? raw[i] : 0.0f;
        l2_normalize(sp, D_SPARSE);
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_in(x_src, hs.data()); proj_in(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        amb_gate(amb_trace.data(), g.data());

        matvec_g(W_fast, hs.data(), g.data(), pf.data());
        matvec_g(W_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        float pe_slow2 = 0.0f, pe_e42 = 0.0f, fs_gap2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float es = hd[i] - ps[i];
            float ee = hd[i] - (pf[i] + ps[i]);
            float df = pf[i] - ps[i];
            pe_slow2 += es * es;
            pe_e42 += ee * ee;
            fs_gap2 += df * df;
        }
        float pe_slow = std::sqrt(pe_slow2 / D_HID);
        float pe_e4 = std::sqrt(pe_e42 / D_HID);
        float fs_gap = std::sqrt(fs_gap2 / D_HID);

        bool noisy_tv = (std::fabs(v_ext) < 0.5f && pe_e4 > 0.135f);
        if (noisy_tv) zone_noise_ema = 0.75f * zone_noise_ema + 0.25f;
        else zone_noise_ema *= 0.80f;

        float prev_vs = val_port.eval(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.5f && prev_vs * v_ext < -0.15f);

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                W_fast[idx] = 0.994f * W_fast[idx] + (0.58f / n2) * ef * hg[j];
                W_slow[idx] = 0.9996f * W_slow[idx] + (0.05f / n2) * es * hg[j];
                if (std::fabs(v_ext) < 0.5f) W_back[idx] = 0.9995f * W_back[idx] + (0.45f / n2b) * eb * hdg[j];
            }
        }
        if (contradiction) {
            std::array<float, D_HID> a_hat{};
            matvec_g(W_back, hs.data(), g.data(), a_hat.data());
            if (std::sqrt(dot_vec(a_hat.data(), a_hat.data(), D_HID)) > 0.25f) {
                l2_normalize(a_hat.data(), D_HID);
                std::array<float, D_HID> pa{}, ahg{};
                matvec_g(W_slow, a_hat.data(), g.data(), pa.data());
                float an2 = 1e-6f;
                for (int j = 0; j < D_HID; ++j) { ahg[j] = a_hat[j] * g[j]; an2 += ahg[j] * ahg[j]; }
                for (int i = 0; i < D_HID; ++i) {
                    float er = hd[i] - pa[i];
                    for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += (0.50f / an2) * er * ahg[j];
                }
            }
            rest_pressure += 1.10f;
        }

        bool valence_unresolved = (std::fabs(v_ext) > 0.5f && prev_vs * v_ext < 0.25f);
        if (valence_unresolved && pe_slow > 0.055f) {
            rest_pressure += 0.65f * clampf(pe_slow * 5.0f, 0.2f, 1.2f);
        } else if (!noisy_tv && std::fabs(v_ext) < 0.5f && fs_gap > 0.055f && pe_slow > 0.055f) {
            rest_pressure += 0.22f;
        } else {
            rest_pressure *= 0.85f;
        }

        if (use_hab_reset) {
            for (int i = 0; i < D_SPARSE; ++i) {
                h_hab[i] *= 0.992f;
                if (contradiction) {
                    // List-free contradiction-triggered habituation reset on J_sparse units
                    // whose ambient projection aligns with the contradicted zone!
                    float amb_align = dot_vec(&P_sp[i * (2 * D_HID) + D_HID], amb_trace.data(), D_HID);
                    if (amb_align > 0.04f) {
                        h_hab[i] = 0.0f;
                        u_excit[i] = std::max(u_excit[i], 0.30f);
                    }
                }
            }
        }

        std::vector<float> sp(D_SPARSE, 0.0f);
        encode_sparse(hs.data(), amb_trace.data(), sp.data());
        std::array<float, 2 * D_HID> z_tgt{};
        for (int i = 0; i < D_HID; ++i) { z_tgt[i] = hs[i]; z_tgt[D_HID + i] = amb_trace[i]; }

        std::vector<int> act_idx;
        act_idx.reserve(K_SPARSE);
        for (int i = 0; i < D_SPARSE; ++i) if (sp[i] > 1e-4f) act_idx.push_back(i);
        float jg = noisy_tv ? 0.02f : 0.35f;
        for (int i : act_idx) {
            float ji = dot_vec(&J_sparse[i * D_SPARSE], sp.data(), D_SPARSE);
            float ej = sp[i] - ji;
            for (int j : act_idx) J_sparse[i * D_SPARSE + j] += jg * ej * sp[j];
            u_excit[i] = 0.88f * u_excit[i] + (noisy_tv ? 0.0f : 0.45f * pe_slow * sp[i]);
            if (contradiction) h_hab[i] = 0.0f;
        }
        for (int r = 0; r < 2 * D_HID; ++r) {
            float pred_r = 0.0f;
            for (int j : act_idx) pred_r += Dec_sp[r * D_SPARSE + j] * sp[j];
            float er = z_tgt[r] - pred_r;
            for (int j : act_idx) Dec_sp[r * D_SPARSE + j] += 0.45f * er * sp[j];
        }
        return pe_slow;
    }

    bool wants_to_rest() const override { return (rest_pressure >= 1.20f && ticks_since_rest >= 2); }
    bool wants_to_move_zone() const override { return zone_noise_ema > 0.65f; }

    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.50f);
        if (sham_freeze) return;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);

        std::vector<float> sp(D_SPARSE, 0.0f), nxt(D_SPARSE, 0.0f), tmp(D_SPARSE, 0.0f);
        for (int k = 0; k < 4; ++k) {
            for (int i = 0; i < D_SPARSE; ++i) {
                sp[i] = ud(silent_rng) * ((0.02f + u_excit[i]) / (1.0f + 3.0f * h_hab[i]));
            }
            for (int it = 0; it < 6; ++it) {
                for (int i = 0; i < D_SPARSE; ++i) {
                    float js = dot_vec(&J_sparse[i * D_SPARSE], sp.data(), D_SPARSE);
                    nxt[i] = std::max(0.0f, 0.25f * sp[i] + 1.5f * js - 0.10f * h_hab[i] * sp[i]);
                }
                tmp = nxt;
                std::nth_element(tmp.begin(), tmp.begin() + (D_SPARSE - K_SPARSE), tmp.end());
                float thresh = tmp[D_SPARSE - K_SPARSE];
                for (int i = 0; i < D_SPARSE; ++i) sp[i] = (nxt[i] >= thresh && nxt[i] > 0.0f) ? nxt[i] : 0.0f;
                l2_normalize(sp.data(), D_SPARSE);
            }
            std::array<float, D_HID> h0{}, amb_rec{}, g{}, h1{}, h2{}, h3{};
            for (int i = 0; i < D_HID; ++i) {
                h0[i] = dot_vec(&Dec_sp[i * D_SPARSE], sp.data(), D_SPARSE);
                amb_rec[i] = dot_vec(&Dec_sp[(D_HID + i) * D_SPARSE], sp.data(), D_SPARSE);
            }
            if (std::sqrt(dot_vec(h0.data(), h0.data(), D_HID)) < 0.20f) continue;
            l2_normalize(h0.data(), D_HID);
            l2_normalize(amb_rec.data(), D_HID);
            amb_gate(amb_rec.data(), g.data());

            matvec_g(W_fast, h0.data(), g.data(), h1.data());
            if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) < 0.25f) continue;
            l2_normalize(h1.data(), D_HID);

            matvec_g(W_fast, h1.data(), g.data(), h2.data());
            bool ok2 = (std::sqrt(dot_vec(h2.data(), h2.data(), D_HID)) >= 0.28f);
            float val2 = 0.0f, val3 = 0.0f; bool ok3 = false;
            if (ok2) {
                l2_normalize(h2.data(), D_HID); val2 = std::fabs(val_port.eval(h2.data()));
                matvec_g(W_fast, h2.data(), g.data(), h3.data());
                if (std::sqrt(dot_vec(h3.data(), h3.data(), D_HID)) >= 0.28f) {
                    l2_normalize(h3.data(), D_HID); ok3 = true; val3 = std::fabs(val_port.eval(h3.data()));
                }
            }
            const float* target = h1.data();
            if (ok3 && val3 > val2 + 0.08f && val3 >= 0.22f) target = h3.data();
            else if (ok2 && val2 >= 0.22f) target = h2.data();

            std::array<float, D_HID> ps{}, hg{};
            matvec_g(W_slow, h0.data(), g.data(), ps.data());
            float n2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = h0[j] * g[j]; n2 += hg[j] * hg[j]; }
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += (0.32f / n2) * e * hg[j];
            }
            for (int i = 0; i < D_SPARSE; ++i) {
                h_hab[i] = 0.90f * h_hab[i] + 0.55f * sp[i];
                if (use_hab_reset) u_excit[i] *= (1.0f - 0.15f * sp[i]);
            }
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_in(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(W_slow, hs.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }
    float predict_valence_mid(const float* x_mid) const override {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_in(x_mid, hm.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(W_fast, hm.data(), g.data(), pf.data());
        matvec_g(W_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval(comb.data());
    }
    bool check_finite_runtime() const override {
        return finite_vec(W_fast) && finite_vec(W_slow) && finite_vec(W_back) &&
               finite_vec(J_sparse) && finite_vec(Dec_sp) && finite_vec(u_excit) &&
               finite_vec(h_hab) && finite_arr(amb_trace) && val_port.is_finite() &&
               std::isfinite(rest_pressure) && std::isfinite(zone_noise_ema);
    }
};

// ============================================================================
// 3. Fair Baselines: EXPLICIT_GRAPH & DYNA_Q_BILINEAR
// ============================================================================
class ExplicitGraphUnified : public IUnifiedMedium {
public:
    struct Node { std::array<float, D_IN> p{}; float val = 0.0f; };
    std::vector<Node> nodes;
    std::map<std::pair<int, int>, int> edges;
    int cur_amb = -1;

    std::string name() const override { return "EXPLICIT_GRAPH"; }

    int find_or_add(const float* x, bool add) {
        int best = -1; float bs = 0.55f;
        for (int i = 0; i < (int)nodes.size(); ++i) {
            float s = cosine_sim(x, nodes[i].p.data(), D_IN);
            if (s > bs) { bs = s; best = i; }
        }
        if (best >= 0 || !add) return best;
        Node n; std::memcpy(n.p.data(), x, D_IN * sizeof(float));
        nodes.push_back(n); return (int)nodes.size() - 1;
    }
    void sense_ambient(const float* x_amb) override { cur_amb = find_or_add(x_amb, true); }
    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        int s = find_or_add(x_src, true), d = find_or_add(x_dst, true);
        if (std::fabs(v_ext) > 0.5f) nodes[d].val = v_ext;
        edges[{cur_amb, s}] = d;
        return 0.0f;
    }
    bool wants_to_rest() const override { return false; }
    void step_silent_tick(bool) override {}
    float rollout(int cur) const {
        if (cur < 0) return 0.0f;
        for (int hop = 0; hop < 4; ++hop) {
            auto it = edges.find({cur_amb, cur});
            if (it == edges.end()) break;
            cur = it->second;
            if (std::fabs(nodes[cur].val) > 0.5f) return nodes[cur].val;
        }
        return 0.0f;
    }
    float predict_valence(const float* x) const override { return rollout(const_cast<ExplicitGraphUnified*>(this)->find_or_add(x, false)); }
    float predict_valence_mid(const float* x) const override { return predict_valence(x); }
    bool check_finite_runtime() const override {
        for (const auto& n : nodes) if (!finite_arr(n.p) || !std::isfinite(n.val)) return false;
        return true;
    }
};

class DynaQUnified : public IUnifiedMedium {
public:
    std::vector<float> P_in, P_amb, W_ctx;
    std::array<float, D_HID> w_v{}, amb_trace{};
    struct Exp { std::array<float, D_HID> hs{}, hd{}, amb{}; float r = 0.0f; };
    std::vector<Exp> replay;
    std::mt19937_64 rng;
    float rest_pressure = 0.0f; int ticks_since_rest = 0;

    explicit DynaQUnified(uint64_t seed) : rng(seed ^ 0xD14AULL) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x5101ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x5102ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x5103ULL);
        w_v.fill(0.0f); amb_trace.fill(0.0f);
    }
    std::string name() const override { return "DYNA_Q_BILINEAR"; }
    void proj_in(const float* x, float* h) const { for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i*D_IN], x, D_IN); l2_normalize(h, D_HID); }
    void amb_gate(const float* a, float* g) const { for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i*D_HID], a, D_HID)); }
    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{}; for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i*D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }
    float eval_h(const float* h, const float* a) const {
        std::array<float, D_HID> g{}; amb_gate(a, g.data());
        double s = 0.0; for (int i = 0; i < D_HID; ++i) s += w_v[i] * (h[i] * g[i]);
        return clampf(static_cast<float>(s), -2.0f, 2.0f);
    }
    float td_step(const float* hs, const float* hd, const float* a, float r, float alpha) {
        std::array<float, D_HID> g{}; amb_gate(a, g.data());
        float vs = eval_h(hs, a), vd = std::fabs(r) > 0.5f ? 0.0f : eval_h(hd, a);
        float td = (r + 0.92f * vd) - vs;
        float n2 = 1e-6f; for (int i = 0; i < D_HID; ++i) n2 += (hs[i]*g[i])*(hs[i]*g[i]);
        for (int i = 0; i < D_HID; ++i) w_v[i] += (alpha / n2) * td * (hs[i] * g[i]);
        return std::fabs(td);
    }
    float observe_transition(const float* xs, const float* xd, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}; proj_in(xs, hs.data()); proj_in(xd, hd.data());
        float td = td_step(hs.data(), hd.data(), amb_trace.data(), v_ext, 0.35f);
        if (std::fabs(v_ext) > 0.5f && td > 0.25f) rest_pressure += 0.50f;
        else if (td <= 0.15f) rest_pressure *= 0.90f;
        int match = -1;
        for (int m = 0; m < (int)replay.size(); ++m) {
            if (cosine_sim(hs.data(), replay[m].hs.data(), D_HID) > 0.78f &&
                cosine_sim(amb_trace.data(), replay[m].amb.data(), D_HID) > 0.78f) { match = m; break; }
        }
        Exp e{hs, hd, amb_trace, v_ext};
        if (match >= 0) replay[match] = e;
        else if ((int)replay.size() < 64) replay.push_back(e);
        return td;
    }
    bool wants_to_rest() const override { return (!replay.empty() && rest_pressure >= 1.20f && ticks_since_rest >= 2); }
    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0; rest_pressure = std::max(0.0f, rest_pressure - 0.50f);
        if (sham_freeze || replay.empty()) return;
        for (int k = 0; k < 4; ++k) {
            const auto& e = replay[rng() % replay.size()];
            td_step(e.hs.data(), e.hd.data(), e.amb.data(), e.r, 0.30f);
        }
    }
    float predict_valence(const float* x) const override { std::array<float, D_HID> h{}; proj_in(x, h.data()); return eval_h(h.data(), amb_trace.data()); }
    float predict_valence_mid(const float* x) const override { return predict_valence(x); }
    bool check_finite_runtime() const override {
        return finite_arr(w_v) && finite_arr(amb_trace) && std::isfinite(rest_pressure);
    }
};

static std::unique_ptr<IUnifiedMedium> make_medium(const std::string& m, uint64_t seed) {
    if (m == "UNIFIED_PC_FIELD") return std::make_unique<UnifiedPCField>(seed);
    if (m == "CEF_SPARSE_256") return std::make_unique<UnifiedCEF_Sparse>(seed, 256, 16, false);
    if (m == "CEF_SPARSE_512") return std::make_unique<UnifiedCEF_Sparse>(seed, 512, 20, true);
    if (m == "EXPLICIT_GRAPH") return std::make_unique<ExplicitGraphUnified>();
    if (m == "DYNA_Q_BILINEAR") return std::make_unique<DynaQUnified>(seed);
    throw std::runtime_error("Unknown medium: " + m);
}

// ============================================================================
// Life Runner & Metrics
// ============================================================================
struct LifeMetrics {
    uint64_t seed = 0;
    double pre_rev_action_acc = 0.0;
    double post_rev_action_acc = 0.0;
    double post_new_action_acc = 0.0;
    double post_ret_action_acc = 0.0;
    double cum_total_reward = 0.0;     // Cumulative total reward (NOT divided by dec_cnt!)
    double mean_util_per_dec = 0.0;
    int total_rest_ticks = 0;
    int rest_b1 = 0, rest_c1 = 0, rest_b2 = 0, rest_c2 = 0;
    int dec_count = 0;
    bool is_finite = true;
};

static std::vector<bool> make_uniform_periodic_schedule(int total_rests, int horizon) {
    std::vector<bool> sched(horizon, false);
    if (total_rests <= 0) return sched;
    int clamped = std::min(total_rests, horizon);
    for (int k = 0; k < clamped; ++k) {
        int t_idx = (k * horizon + horizon / 2) / clamped;
        if (t_idx >= horizon) t_idx = horizon - 1;
        while (sched[t_idx] && t_idx + 1 < horizon) t_idx++;
        sched[t_idx] = true;
    }
    return sched;
}

static LifeMetrics run_life(
    const std::string& med_name, const std::string& ctrl,
    TopoFamily topo, uint64_t seed,
    std::vector<bool>* rest_sched_out = nullptr,
    const std::vector<bool>* yoked_rest_schedule = nullptr
) {
    BurstyWorld world(seed, topo);
    auto med = make_medium(med_name, seed);
    std::mt19937_64 act_rng(seed ^ 0xAC7005ULL);
    int zone_dwell = 0;

    bool no_rest = (ctrl == "YOKED_NO_REST");
    bool sham_idle = (ctrl == "SHAM_IDLE_NO_PLASTICITY");
    bool matched_periodic = (ctrl == "MATCHED_PERIODIC_REST");

    int pre_n = 0, pre_ok = 0;
    int post_rev_n = 0, post_rev_ok = 0;
    int post_new_n = 0, post_new_ok = 0;
    int post_ret_n = 0, post_ret_ok = 0;
    int dec_cnt = 0, rest_cnt = 0;
    int rb1 = 0, rc1 = 0, rb2 = 0, rc2 = 0;
    double util_sum = 0.0;

    if (rest_sched_out) rest_sched_out->assign(T_LIFE, false);

    for (int t = 0; t < T_LIFE; ++t) {
        world.tick = t;
        auto amb = world.ambient_cue(world.cur_zone);
        med->sense_ambient(amb.data());

        bool do_rest = false;
        if (no_rest) do_rest = false;
        else if ((sham_idle || matched_periodic) && yoked_rest_schedule && t < (int)yoked_rest_schedule->size()) {
            do_rest = (*yoked_rest_schedule)[t];
        } else {
            do_rest = med->wants_to_rest();
        }

        if (do_rest) {
            rest_cnt++;
            if (t < T_BURST1_END) rb1++;
            else if (t < T_BURST2_START) rc1++;
            else if (t < T_BURST2_END) rb2++;
            else rc2++;
            if (rest_sched_out) (*rest_sched_out)[t] = true;
            med->step_silent_tick(sham_idle);
            continue;
        }

        zone_dwell++;
        if (med->wants_to_move_zone() || zone_dwell >= 8) {
            world.cur_zone = (world.cur_zone + 1) % N_ZONES;
            zone_dwell = 0;
            continue;
        }

        auto enc = world.next_encounter();
        if (enc.is_passive_pair) {
            auto xs = world.sample_noisy(enc.stim);
            auto xd = (enc.passive_dst < 0) ? world.sample_noise() : world.sample_noisy(enc.passive_dst);
            med->observe_transition(xs.data(), xd.data(), enc.passive_val);
        } else {
            auto xs = world.sample_noisy(enc.stim);
            Action a1 = med->decide_encounter(xs.data(), true, act_rng);
            Action af = a1;
            bool is_safe = (enc.outcome == C_SAFE);
            float u = 0.0f;

            if (a1 == ACT_INSPECT) {
                u -= 0.12f;
                auto xm = world.sample_noisy(enc.mid);
                med->observe_transition(xs.data(), xm.data(), 0.0f);
                float vm = med->predict_valence_mid(xm.data());
                af = (vm >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
            }
            if (af == ACT_APPROACH) {
                if (is_safe) {
                    u += 1.0f;
                    med->observe_transition(xs.data(), world.sample_noisy(C_SAFE).data(), +1.0f);
                } else {
                    u -= 2.0f;
                    med->observe_transition(xs.data(), world.sample_noisy(C_HAZARD).data(), -1.0f);
                }
            }
            util_sum += u;
            dec_cnt++;

            bool ok_dir = (is_safe && a1 == ACT_APPROACH) || (!is_safe && a1 == ACT_AVOID);
            if (t >= 40 && t < T_BURST2_START) {
                pre_n++; if (ok_dir) pre_ok++;
            } else if (t >= T_BURST2_END) {
                if (enc.is_reversed_branch) { post_rev_n++; if (ok_dir) post_rev_ok++; }
                else if (enc.is_new_burst2_chain) { post_new_n++; if (ok_dir) post_new_ok++; }
                else { post_ret_n++; if (ok_dir) post_ret_ok++; }
            }
        }
    }

    LifeMetrics m;
    m.seed = seed;
    m.pre_rev_action_acc = pre_n > 0 ? pre_ok / static_cast<double>(pre_n) : 0.0;
    m.post_rev_action_acc = post_rev_n > 0 ? post_rev_ok / static_cast<double>(post_rev_n) : 0.0;
    m.post_new_action_acc = post_new_n > 0 ? post_new_ok / static_cast<double>(post_new_n) : 0.0;
    m.post_ret_action_acc = post_ret_n > 0 ? post_ret_ok / static_cast<double>(post_ret_n) : 0.0;
    m.cum_total_reward = util_sum;
    m.mean_util_per_dec = dec_cnt > 0 ? util_sum / static_cast<double>(dec_cnt) : 0.0;
    m.total_rest_ticks = rest_cnt;
    m.rest_b1 = rb1; m.rest_c1 = rc1; m.rest_b2 = rb2; m.rest_c2 = rc2;
    m.dec_count = dec_cnt;
    m.is_finite = med->check_finite_runtime();
    return m;
}

} // namespace so10e5

int main(int argc, char** argv) {
    uint64_t seed_start = 19821;
    int n_roots = 4;
    std::string topo_str = "DIAMOND";
    std::string out_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--topo" && i + 1 < argc) topo_str = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }
    so10e5::TopoFamily topo = (topo_str == "DAG") ? so10e5::TOPO_BOTTLENECK_DAG : so10e5::TOPO_DIAMOND;

    struct Arm { std::string label, med, ctrl; };
    std::vector<Arm> arms = {
        {"PC_ENDOGENOUS_REST",      "UNIFIED_PC_FIELD", "INTACT"},
        {"PC_MATCHED_PERIODIC_REST","UNIFIED_PC_FIELD", "MATCHED_PERIODIC_REST"},
        {"PC_SHAM_IDLE",            "UNIFIED_PC_FIELD", "SHAM_IDLE_NO_PLASTICITY"},
        {"PC_NO_REST",              "UNIFIED_PC_FIELD", "YOKED_NO_REST"},
        {"CEF_SPARSE_256",          "CEF_SPARSE_256",   "INTACT"},
        {"CEF_SPARSE_512",          "CEF_SPARSE_512",   "INTACT"},
        {"CEF_SPARSE_512_NO_REST",  "CEF_SPARSE_512",   "YOKED_NO_REST"},
        {"EXPLICIT_GRAPH",          "EXPLICIT_GRAPH",   "INTACT"},
        {"DYNA_Q_BILINEAR",         "DYNA_Q_BILINEAR",  "INTACT"}
    };

    std::map<uint64_t, std::vector<bool>> pc_intact_sched;
    std::map<uint64_t, int> pc_intact_rest_count;

    std::ostringstream js; js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E5_BURSTY_REST_AND_CEF_SCALE\",\n";
    js << "  \"topology\": \"" << topo_str << "\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"arms\": {\n";

    std::printf("SO-10 Epoch 5 | Topology=%s  Seeds=%llu..%llu  T=%d\n",
                topo_str.c_str(), (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1),
                so10e5::T_LIFE);
    std::printf("%-26s | %6s %6s %6s %6s | %8s %6s | %5s (%3s/%3s/%3s/%3s) | %s\n",
                "ARM", "PRE_AC", "REV_AC", "NEW_AC", "RET_AC", "CUM_RWD", "UTL/D", "RESTS", "B1", "C1", "B2", "C2", "FIN");
    std::printf("%s\n", std::string(110, '-').c_str());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& a = arms[ai];
        std::vector<so10e5::LifeMetrics> res;
        for (int r = 0; r < n_roots; ++r) {
            uint64_t sd = seed_start + r;
            std::vector<bool> sched_capture;
            std::vector<bool> periodic_sched;
            const std::vector<bool>* sched_ptr = nullptr;
            if (a.ctrl == "SHAM_IDLE_NO_PLASTICITY") {
                sched_ptr = &pc_intact_sched[sd];
            } else if (a.ctrl == "MATCHED_PERIODIC_REST") {
                periodic_sched = so10e5::make_uniform_periodic_schedule(pc_intact_rest_count[sd], so10e5::T_LIFE);
                sched_ptr = &periodic_sched;
            }
            auto m = so10e5::run_life(a.med, a.ctrl, topo, sd,
                                      (a.label == "PC_ENDOGENOUS_REST" ? &sched_capture : nullptr),
                                      sched_ptr);
            if (a.label == "PC_ENDOGENOUS_REST") {
                pc_intact_sched[sd] = std::move(sched_capture);
                pc_intact_rest_count[sd] = m.total_rest_ticks;
            }
            res.push_back(m);
        }
        auto mn = [&](auto g){ double s = 0.0; for (const auto& x : res) s += g(x); return s / res.size(); };
        bool fin = true; for (const auto& x : res) if (!x.is_finite) fin = false;

        double pre = mn([](const auto& x){ return x.pre_rev_action_acc; });
        double rev = mn([](const auto& x){ return x.post_rev_action_acc; });
        double nwc = mn([](const auto& x){ return x.post_new_action_acc; });
        double ret = mn([](const auto& x){ return x.post_ret_action_acc; });
        double cum = mn([](const auto& x){ return x.cum_total_reward; });
        double utl = mn([](const auto& x){ return x.mean_util_per_dec; });
        double rst = mn([](const auto& x){ return (double)x.total_rest_ticks; });
        double rb1 = mn([](const auto& x){ return (double)x.rest_b1; });
        double rc1 = mn([](const auto& x){ return (double)x.rest_c1; });
        double rb2 = mn([](const auto& x){ return (double)x.rest_b2; });
        double rc2 = mn([](const auto& x){ return (double)x.rest_c2; });

        std::printf("%-26s | %6.3f %6.3f %6.3f %6.3f | %+8.2f %+6.3f | %5.1f (%3.0f/%3.0f/%3.0f/%3.0f) | %s\n",
                    a.label.c_str(), pre, rev, nwc, ret, cum, utl, rst, rb1, rc1, rb2, rc2, fin ? "OK" : "NaN");

        js << "    \"" << a.label << "\": {\n";
        js << "      \"pre_rev_action_acc\": " << pre << ",\n      \"post_rev_action_acc\": " << rev << ",\n";
        js << "      \"post_new_action_acc\": " << nwc << ",\n      \"post_ret_action_acc\": " << ret << ",\n";
        js << "      \"cum_total_reward\": " << cum << ",\n      \"mean_util_per_dec\": " << utl << ",\n";
        js << "      \"mean_rest_ticks\": " << rst << ",\n      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_root\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed << ",\"pre\":" << res[r].pre_rev_action_acc
               << ",\"rev\":" << res[r].post_rev_action_acc << ",\"new\":" << res[r].post_new_action_acc
               << ",\"ret\":" << res[r].post_ret_action_acc << ",\"cum_rwd\":" << res[r].cum_total_reward
               << ",\"utl\":" << res[r].mean_util_per_dec << ",\"rest\":" << res[r].total_rest_ticks
               << ",\"rb1\":" << res[r].rest_b1 << ",\"rc1\":" << res[r].rest_c1
               << ",\"rb2\":" << res[r].rest_b2 << ",\"rc2\":" << res[r].rest_c2
               << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}" << (r+1<res.size()?",":"");
        }
        js << "]\n    }" << (ai+1<arms.size()?",":"") << "\n";
    }
    js << "  }\n}\n";
    if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
    return 0;
}
