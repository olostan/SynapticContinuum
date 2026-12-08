// EXP-0012 SO-10 Epoch 7: Active-Dendrite Multiplicative Context Gating &
// Spontaneous Excitability-Driven Offline Dreaming in a 100% List-Free Continuous Field
//
// Build:
//   clang++ -O3 -std=c++17 -Wall -Wextra src/so10_e7_dendritic_cef_dreaming.cpp -o build/so10_e7_dendritic_cef_dreaming
//
// Usage:
//   ./build/so10_e7_dendritic_cef_dreaming --seed-start 210701 --n-roots 4 --topo ALL
//   ./build/so10_e7_dendritic_cef_dreaming --seed-start 110701 --n-roots 16 --topo ALL --out runs/so10_epoch_7_holdout/e7_dendritic_cef_m5.json

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

namespace so10e7 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int D_H2 = 64;
constexpr int D_SP = 512;
constexpr int K_SP = 20;
constexpr int N_ZONES = 4; // Zones 0,1,2 are task contexts; Zone 3 is Noisy-TV distractor

constexpr int T_LIFE = 600;
constexpr int T_BURST1_END = 80;
constexpr int T_BURST2_START = 260;
constexpr int T_BURST2_END = 340;

enum Concept {
    C_Z0 = 0, C_Z1 = 1, C_Z2 = 2, C_Z3 = 3,
    C_A1 = 4, C_B1 = 5, C_A2 = 6, C_B2 = 7,
    C_A3 = 8, C_B3 = 9, C_A4 = 10, C_B4 = 11,
    C_BHUB = 12, C_D3 = 13,
    C_A5 = 14, C_B5 = 15, C_D5 = 16,
    C_ALAT = 17, C_BLAT = 18, // Latent credit transfer chain (A_lat -> B_lat -> outcome)
    C_SAFE = 19, C_HAZARD = 20, C_XTV = 21,
    N_CONCEPTS = 22
};

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2,
    ACT_REST = 3,
    ACT_MOVE_NEXT = 4
};

enum TopoFamily {
    TOPO_DIAMOND = 0,
    TOPO_DAG = 1,
    TOPO_TRIPLE_FORK = 2
};

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static inline float norm_vec(const float* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    return static_cast<float>(std::sqrt(s));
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
// Multi-Topology Non-Stationary Continuing World
// ============================================================================
struct Epoch7World {
    TopoFamily topo;
    std::array<std::array<float, D_IN>, N_CONCEPTS> base{};
    std::mt19937_64 rng;
    int cur_zone = 0;
    int tick = 0;

    Epoch7World(uint64_t seed, TopoFamily tf) : topo(tf), rng(seed ^ 0x5010E700ULL) {
        auto M = make_ortho(N_CONCEPTS, D_IN, seed ^ 0xE711ULL);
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
            return {3, C_XTV, -1, -1, true, -1, 0.0f, false, false};
        }

        bool passive = burst ? (r < 78) : (r < 15);
        uint64_t sub = rng() % 100;

        if (topo == TOPO_DIAMOND) {
            // Dual-context DIAMOND: identical cues A1, A2 have flipped outcomes in Zone 0 vs Zone 1!
            // Zone 2 has mid-life reversal chains A3, A4.
            if (cur_zone == 0) {
                if (post_rev && sub < 30) {
                    if (passive) {
                        if (rng() % 2 == 0) return {0, C_A5, C_B5, C_SAFE, true, C_B5, 0.0f, false, true};
                        return {0, C_B5, -1, C_SAFE, true, C_SAFE, +1.0f, false, true};
                    }
                    return {0, C_A5, C_B5, C_SAFE, false, -1, 0.0f, false, true};
                }
                bool is_a1 = (sub < 55);
                if (passive) {
                    if (is_a1) {
                        if (rng() % 2 == 0) return {0, C_A1, C_B1, C_SAFE, true, C_B1, 0.0f, false, false};
                        return {0, C_B1, -1, C_SAFE, true, C_SAFE, +1.0f, false, false};
                    } else {
                        if (rng() % 2 == 0) return {0, C_A2, C_B2, C_HAZARD, true, C_B2, 0.0f, false, false};
                        return {0, C_B2, -1, C_HAZARD, true, C_HAZARD, -1.0f, false, false};
                    }
                }
                if (is_a1) return {0, C_A1, C_B1, C_SAFE, false, -1, 0.0f, false, false};
                return {0, C_A2, C_B2, C_HAZARD, false, -1, 0.0f, false, false};
            }
            if (cur_zone == 1) {
                bool is_a2 = (sub < 55);
                if (passive) {
                    if (!is_a2) {
                        if (rng() % 2 == 0) return {1, C_A1, C_B1, C_HAZARD, true, C_B1, 0.0f, false, false};
                        return {1, C_B1, -1, C_HAZARD, true, C_HAZARD, -1.0f, false, false};
                    } else {
                        if (rng() % 2 == 0) return {1, C_A2, C_B2, C_SAFE, true, C_B2, 0.0f, false, false};
                        return {1, C_B2, -1, C_SAFE, true, C_SAFE, +1.0f, false, false};
                    }
                }
                if (!is_a2) return {1, C_A1, C_B1, C_HAZARD, false, -1, 0.0f, false, false};
                return {1, C_A2, C_B2, C_SAFE, false, -1, 0.0f, false, false};
            }
            // Zone 2: Reversal chains A3->B3->(HAZARD->SAFE) and A4->B4->(SAFE->HAZARD)
            int out3 = post_rev ? C_SAFE : C_HAZARD;
            float val3 = post_rev ? +1.0f : -1.0f;
            int out4 = post_rev ? C_HAZARD : C_SAFE;
            float val4 = post_rev ? -1.0f : +1.0f;
            bool is_a3 = (sub < 52);
            if (passive) {
                if (is_a3) {
                    if (rng() % 2 == 0) return {2, C_A3, C_B3, out3, true, C_B3, 0.0f, true, false};
                    return {2, C_B3, -1, out3, true, out3, val3, true, false};
                } else {
                    if (rng() % 2 == 0) return {2, C_A4, C_B4, out4, true, C_B4, 0.0f, true, false};
                    return {2, C_B4, -1, out4, true, out4, val4, true, false};
                }
            }
            if (is_a3) return {2, C_A3, C_B3, out3, false, -1, 0.0f, true, false};
            return {2, C_A4, C_B4, out4, false, -1, 0.0f, true, false};
        } else if (topo == TOPO_DAG) {
            // Multi-hop Bottleneck DAG: A1@Z0->B_hub->SAFE, A2@Z1->B_hub->HAZARD,
            // + Burst 2 3-hop chain A5@Z0->B5->D5->SAFE,
            // + Zone 2 3-hop reversal chain A3->B3->D3->(HAZARD->SAFE)
            if (cur_zone == 0) {
                if (post_rev && sub < 35) {
                    if (passive) {
                        uint64_t h = rng() % 3;
                        if (h == 0) return {0, C_A5, C_B5, C_SAFE, true, C_B5, 0.0f, false, true};
                        if (h == 1) return {0, C_B5, C_D5, C_SAFE, true, C_D5, 0.0f, false, true};
                        return {0, C_D5, -1, C_SAFE, true, C_SAFE, +1.0f, false, true};
                    }
                    return {0, C_A5, C_B5, C_SAFE, false, -1, 0.0f, false, true};
                }
                if (passive) {
                    if (rng() % 2 == 0) return {0, C_A1, C_BHUB, C_SAFE, true, C_BHUB, 0.0f, false, false};
                    return {0, C_BHUB, -1, C_SAFE, true, C_SAFE, +1.0f, false, false};
                }
                return {0, C_A1, C_BHUB, C_SAFE, false, -1, 0.0f, false, false};
            }
            if (cur_zone == 1) {
                if (passive) {
                    if (rng() % 2 == 0) return {1, C_A2, C_BHUB, C_HAZARD, true, C_BHUB, 0.0f, false, false};
                    return {1, C_BHUB, -1, C_HAZARD, true, C_HAZARD, -1.0f, false, false};
                }
                return {1, C_A2, C_BHUB, C_HAZARD, false, -1, 0.0f, false, false};
            }
            int out3 = post_rev ? C_SAFE : C_HAZARD;
            float val3 = post_rev ? +1.0f : -1.0f;
            if (passive) {
                uint64_t h = rng() % 3;
                if (h == 0) return {2, C_A3, C_B3, out3, true, C_B3, 0.0f, true, false};
                if (h == 1) return {2, C_B3, C_D3, out3, true, C_D3, 0.0f, true, false};
                return {2, C_D3, -1, out3, true, out3, val3, true, false};
            }
            return {2, C_A3, C_B3, out3, false, -1, 0.0f, true, false};
        } else {
            // TOPO_TRIPLE_FORK: 3 contexts (Zones 0, 1, 2) with identical cues A1, A2, A3!
            // Pre-reversal:
            //   Zone 0 (C1): A1->SAFE, A2->HAZARD, A3->HAZARD
            //   Zone 1 (C2): A1->HAZARD, A2->SAFE, A3->HAZARD
            //   Zone 2 (C3): A1->HAZARD, A2->HAZARD, A3->SAFE
            // Post-reversal (tick >= T_BURST2_START):
            //   Zone 2 (C3) reverses! A3->HAZARD, A1->SAFE (while Zone 0 & Zone 1 retain!)
            int which = static_cast<int>(sub % 3); // 0->A1, 1->A2, 2->A3
            int stim = (which == 0) ? C_A1 : ((which == 1) ? C_A2 : C_A3);
            int mid  = (which == 0) ? C_B1 : ((which == 1) ? C_B2 : C_B3);
            bool is_safe = false;
            bool is_rev = false;
            if (cur_zone == 0) {
                is_safe = (which == 0);
            } else if (cur_zone == 1) {
                is_safe = (which == 1);
            } else {
                // Zone 2 reverses at T_BURST2_START
                if (!post_rev) {
                    is_safe = (which == 2);
                } else {
                    is_safe = (which == 0);
                }
                if (which == 0 || which == 2) is_rev = true;
            }
            int outc = is_safe ? C_SAFE : C_HAZARD;
            float val = is_safe ? +1.0f : -1.0f;
            if (passive) {
                if (rng() % 2 == 0) return {cur_zone, stim, mid, outc, true, mid, 0.0f, is_rev, false};
                return {cur_zone, mid, -1, outc, true, outc, val, is_rev, false};
            }
            return {cur_zone, stim, mid, outc, false, -1, 0.0f, is_rev, false};
        }
    }
};

// ============================================================================
// ValencePort (used by PC_FIELD)
// ============================================================================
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
    // Probe hooks for representational orthogonality & dream alignment
    virtual void get_representation(const float* x_stim, std::vector<float>& out) const = 0;
    virtual double last_dream_alignment() const { return 0.0; }
    virtual void register_probe_assembly(const float* /*x_stim*/) {}
};

// ============================================================================
// 1. DendriticCEFField (100% List-Free, Buffer-Free, K/V-Free Continuous Field)
//    Supports ablations via mode flags:
//      - DENDRITIC_CEF:         ctx_mode=MULTIPLICATIVE, enable_dream=true,  enable_wback=true
//      - RECURRENT_CEF:         ctx_mode=ADDITIVE,       enable_dream=true,  enable_wback=true
//      - DENDRITIC_CEF_NO_DREAM:ctx_mode=MULTIPLICATIVE, enable_dream=false, enable_wback=true
//      - DENDRITIC_CEF_NO_WBACK:ctx_mode=MULTIPLICATIVE, enable_dream=true,  enable_wback=false
//      - PLAIN_CEF_512:         ctx_mode=NONE,           enable_dream=true,  enable_wback=true
// ============================================================================
enum CtxMode { CTX_NONE = 0, CTX_ADDITIVE = 1, CTX_MULTIPLICATIVE = 2 };

class DendriticCEFField : public IUnifiedMedium {
public:
    std::string label;
    CtxMode ctx_mode;
    bool enable_dream;
    bool enable_wback;

    // Fixed random projections
    std::vector<float> W_in;    // [D_SP x D_IN]
    std::vector<float> P_amb;   // [D_HID x D_IN]
    std::vector<float> W_dend;  // [D_SP x D_HID]

    // Plastic continuous field matrices (100% list-free!)
    std::vector<float> W_lat;   // [D_SP x D_SP] forward transition field
    std::vector<float> W_back;  // [D_SP x D_SP] retrograde associative field [I21]
    std::vector<float> W_attr;  // [D_SP x D_SP] auto-associative attractor field
    std::vector<float> w_val;   // [D_SP] continuous valence readout field

    // Intrinsic excitability, habituation, homeostatic bias, and slow context trace
    std::vector<float> e_exc;   // [D_SP]
    std::vector<float> h_hab;   // [D_SP]
    std::vector<float> b_homeo; // [D_SP]
    std::array<float, D_HID> h_ctx{};

    std::mt19937_64 silent_rng;
    float rest_pressure = 0.0f;
    float zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;

    // Diagnostic-only probe reference bank (NEVER used by the algorithm for compute/replay!)
    std::vector<std::vector<float>> diag_probe_assemblies;
    double dream_align_sum = 0.0;
    int dream_align_cnt = 0;

    DendriticCEFField(std::string lbl, uint64_t seed, CtxMode cm, bool dream, bool wback)
        : label(std::move(lbl)), ctx_mode(cm), enable_dream(dream), enable_wback(wback),
          silent_rng(seed ^ 0xCE7D00ULL) {
        std::mt19937_64 rg(seed ^ 0x7101ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x7102ULL);

        W_dend.resize(D_SP * D_HID);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_HID; ++c) W_dend[i * D_HID + c] = nd(rg);
            l2_normalize(&W_dend[i * D_HID], D_HID);
        }

        W_lat.assign(D_SP * D_SP, 0.0f);
        W_back.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        w_val.assign(D_SP, 0.0f);
        e_exc.assign(D_SP, 0.05f);
        h_hab.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
        h_ctx.fill(0.0f);
    }

    std::string name() const override { return label; }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        float sim = cosine_sim(a.data(), h_ctx.data(), D_HID);
        if (sim < 0.85f) zone_noise_ema *= 0.5f;
        for (int i = 0; i < D_HID; ++i) h_ctx[i] = 0.25f * h_ctx[i] + 0.75f * a[i];
        l2_normalize(h_ctx.data(), D_HID);
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) z[i] = u[i];
        }
        if (norm_vec(z.data(), D_SP) > 1e-8f) l2_normalize(z.data(), D_SP);
    }

    void encode(const float* x, std::vector<float>& z, bool include_excitability) const {
        std::vector<float> u(D_SP, 0.0f);
        const float alpha_dend = 0.98f;
        const float beta_dend = 12.0f;
        const float gamma_rec = 0.14f; // Additive recurrent modulation scale

        for (int i = 0; i < D_SP; ++i) {
            float sx = dot_vec(&W_in[i * D_IN], x, D_IN);
            float ui = sx;
            if (ctx_mode == CTX_MULTIPLICATIVE) {
                float dc = dot_vec(&W_dend[i * D_HID], h_ctx.data(), D_HID);
                float gate = 1.0f + alpha_dend * std::tanh(beta_dend * (dc - 0.06f));
                ui = sx * gate;
            } else if (ctx_mode == CTX_ADDITIVE) {
                float dc = dot_vec(&W_dend[i * D_HID], h_ctx.data(), D_HID);
                ui = sx + gamma_rec * dc;
            }
            if (include_excitability) {
                ui += 0.05f * e_exc[i] + b_homeo[i];
            } else {
                ui += b_homeo[i];
            }
            u[i] = ui;
        }
        kwta_select(u, z, K_SP);
    }

    float eval_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), D_SP), -1.5f, 1.5f);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::vector<float> zs, zd;
        encode(x_src, zs, false);
        encode(x_dst, zd, false);

        std::vector<int> act_s, act_d;
        act_s.reserve(K_SP); act_d.reserve(K_SP);
        for (int i = 0; i < D_SP; ++i) {
            if (zs[i] > 1e-5f) act_s.push_back(i);
            if (zd[i] > 1e-5f) act_d.push_back(i);
        }

        // Homeostatic bias update (keeps k-WTA balanced across D_SP)
        float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
        for (int i = 0; i < D_SP; ++i) {
            float a = (zs[i] > 1e-5f) ? 1.0f : 0.0f;
            b_homeo[i] = clampf(b_homeo[i] + 0.002f * (target_act - a), -0.04f, 0.04f);
        }

        // Forward prediction z_pred = W_lat * zs
        std::vector<float> z_pred(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_lat[i * D_SP];
            for (int j : act_s) s += row[j] * zs[j];
            z_pred[i] = static_cast<float>(s);
        }
        double pe2 = 0.0;
        for (int i = 0; i < D_SP; ++i) {
            double d = zd[i] - z_pred[i];
            pe2 += d * d;
        }
        float pe_lat = static_cast<float>(std::sqrt(pe2)); // ~0 when predicted, ~1.0 when novel/TV
        float pred_norm = norm_vec(z_pred.data(), D_SP);

        bool is_terminal = (std::fabs(v_ext) > 0.5f);
        // Noisy-TV: we have already seen zs before (pred_norm > 0.25), yet prediction error remains irreducible (> 0.85)
        bool noisy_tv = (!is_terminal && pred_norm > 0.25f && pe_lat > 0.85f);
        if (noisy_tv) zone_noise_ema = 0.75f * zone_noise_ema + 0.25f * 1.0f;
        else zone_noise_ema *= 0.75f;

        float prev_v = eval_z(zs);
        bool contradiction = (is_terminal && prev_v * v_ext < -0.15f);

        // Update W_lat (forward)
        float eta_lat = noisy_tv ? 0.10f : 0.55f;
        for (int i = 0; i < D_SP; ++i) {
            float err = zd[i] - z_pred[i];
            if (std::fabs(err) < 1e-6f) continue;
            float* row = &W_lat[i * D_SP];
            for (int j : act_s) {
                row[j] = 0.9994f * row[j] + eta_lat * err * zs[j];
            }
        }

        // Update W_back (retrograde [I21]) on non-terminal transitions
        if (enable_wback && !is_terminal && !noisy_tv) {
            std::vector<float> z_back(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_back[i * D_SP];
                for (int j : act_d) s += row[j] * zd[j];
                z_back[i] = static_cast<float>(s);
            }
            for (int i = 0; i < D_SP; ++i) {
                float err = zs[i] - z_back[i];
                if (std::fabs(err) < 1e-6f) continue;
                float* row = &W_back[i * D_SP];
                for (int j : act_d) {
                    row[j] = 0.9995f * row[j] + 0.50f * err * zd[j];
                }
            }
        }

        // Update W_attr (auto-associative attractor for spontaneous dreaming)
        if (!noisy_tv) {
            for (int i : act_s) {
                float pred_i = 0.0f;
                const float* row = &W_attr[i * D_SP];
                for (int j : act_s) pred_i += row[j] * zs[j];
                float err = zs[i] - pred_i;
                for (int j : act_s) {
                    W_attr[i * D_SP + j] = 0.9996f * W_attr[i * D_SP + j] + 0.42f * err * zs[j];
                }
            }
        }

        // Update w_val (continuous valence field)
        if (is_terminal) {
            float err_v = v_ext - prev_v;
            float eta_v = contradiction ? 0.75f : 0.55f;
            for (int i : act_s) {
                w_val[i] = clampf(w_val[i] + eta_v * err_v * zs[i], -2.0f, 2.0f);
            }
        } else if (!noisy_tv) {
            // Mild awake 1-step TD (offline dreaming handles multi-hop & silent transfer!)
            float vd = eval_z(zd);
            if (std::fabs(vd) > 0.15f) {
                float err_v = 0.92f * vd - prev_v;
                for (int i : act_s) {
                    w_val[i] = clampf(w_val[i] + 0.12f * err_v * zs[i], -2.0f, 2.0f);
                }
            }
        }

        // Excitability & habituation dynamics (list-free!)
        for (int i = 0; i < D_SP; ++i) {
            e_exc[i] = 0.992f * e_exc[i];
            h_hab[i] = 0.992f * h_hab[i];
        }

        if (!noisy_tv) {
            float boost = is_terminal ? (contradiction ? 1.20f : 0.45f * clampf(std::fabs(v_ext - prev_v), 0.1f, 1.0f))
                                      : 0.35f * pe_lat;
            for (int i : act_s) {
                e_exc[i] = clampf(e_exc[i] + boost * zs[i], 0.0f, 2.5f);
                if (contradiction) h_hab[i] = 0.0f;
            }
            // If contradicted, also retrogradely boost excitability of upstream assemblies via W_back!
            if (contradiction && enable_wback) {
                std::vector<float> u_up(D_SP, 0.0f), z_up;
                for (int i = 0; i < D_SP; ++i) {
                    double s = 0.0;
                    const float* row = &W_back[i * D_SP];
                    for (int j : act_s) s += row[j] * zs[j];
                    u_up[i] = static_cast<float>(s);
                }
                kwta_select(u_up, z_up, K_SP);
                for (int i = 0; i < D_SP; ++i) {
                    if (z_up[i] > 1e-5f) {
                        e_exc[i] = clampf(e_exc[i] + 1.10f * z_up[i], 0.0f, 2.5f);
                        h_hab[i] = 0.0f;
                    }
                }
            }
        }

        // Rest pressure
        bool valence_unresolved = (is_terminal && prev_v * v_ext < 0.25f);
        if (contradiction) {
            rest_pressure += 1.15f;
        } else if (valence_unresolved && pe_lat > 0.20f) {
            rest_pressure += 0.65f;
        } else if (!noisy_tv && !is_terminal && pe_lat > 0.35f) {
            rest_pressure += 0.28f;
        } else {
            rest_pressure *= 0.85f;
        }

        return pe_lat;
    }

    bool wants_to_rest() const override {
        return (rest_pressure >= 1.20f && ticks_since_rest >= 2);
    }

    bool wants_to_move_zone() const override {
        return zone_noise_ema > 0.65f;
    }

    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.50f);
        if (sham_freeze || !enable_dream) return;

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> z0(D_SP, 0.0f), nxt(D_SP, 0.0f);

        for (int k = 0; k < 4; ++k) {
            // 1. Spontaneous noisy ignition from single highest-excitability neuron (prevents multi-assembly chimeras!)
            int best_i = 0;
            float best_u = -1.0f;
            for (int i = 0; i < D_SP; ++i) {
                float u_ign = ud(silent_rng) * ((0.02f + e_exc[i]) / (1.0f + 2.5f * h_hab[i]));
                if (u_ign > best_u) { best_u = u_ign; best_i = i; }
            }
            z0.assign(D_SP, 0.0f);
            z0[best_i] = 1.0f;
            // 2. Attractor settling via W_attr + k-WTA
            for (int it = 0; it < 5; ++it) {
                for (int i = 0; i < D_SP; ++i) {
                    float js = dot_vec(&W_attr[i * D_SP], z0.data(), D_SP);
                    nxt[i] = std::max(0.0f, 0.15f * z0[i] + 1.8f * js - 0.08f * h_hab[i] * z0[i]);
                }
                kwta_select(nxt, z0, K_SP);
            }
            if (norm_vec(z0.data(), D_SP) < 0.35f) continue;

            // Measure dream alignment against diagnostic probe assemblies (if registered)
            if (!diag_probe_assemblies.empty()) {
                double best_c = 0.0;
                for (const auto& pa : diag_probe_assemblies) {
                    double c = cosine_sim(z0.data(), pa.data(), D_SP);
                    if (c > best_c) best_c = c;
                }
                dream_align_sum += best_c;
                dream_align_cnt++;
            }

            // 3. Forward cascade through W_lat (up to 3 hops)
            std::vector<float> z1(D_SP, 0.0f), z2(D_SP, 0.0f), z3(D_SP, 0.0f);
            auto fwd_step = [&](const std::vector<float>& src, std::vector<float>& dst) -> bool {
                std::vector<float> raw(D_SP, 0.0f);
                for (int i = 0; i < D_SP; ++i) raw[i] = dot_vec(&W_lat[i * D_SP], src.data(), D_SP);
                if (norm_vec(raw.data(), D_SP) < 0.35f) return false;
                kwta_select(raw, dst, K_SP);
                return norm_vec(dst.data(), D_SP) >= 0.35f;
            };

            bool ok1 = fwd_step(z0, z1);
            bool ok2 = ok1 ? fwd_step(z1, z2) : false;
            bool ok3 = ok2 ? fwd_step(z2, z3) : false;

            // Propagate value backward along the forward cascade (only when target has clear valence)
            if (ok3) {
                float v3 = eval_z(z3);
                if (std::fabs(v3) >= 0.25f) {
                    float v2 = eval_z(z2);
                    float e2 = 0.92f * v3 - v2;
                    for (int i = 0; i < D_SP; ++i) if (z2[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.35f * e2 * z2[i], -2.0f, 2.0f);
                }
            }
            if (ok2) {
                float v2 = eval_z(z2);
                if (std::fabs(v2) >= 0.25f) {
                    float v1 = eval_z(z1);
                    float e1 = 0.92f * v2 - v1;
                    for (int i = 0; i < D_SP; ++i) if (z1[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.35f * e1 * z1[i], -2.0f, 2.0f);
                }
            }
            if (ok1) {
                float v1 = eval_z(z1);
                if (std::fabs(v1) >= 0.25f) {
                    float v0 = eval_z(z0);
                    float e0 = 0.92f * v1 - v0;
                    for (int i = 0; i < D_SP; ++i) if (z0[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.35f * e0 * z0[i], -2.0f, 2.0f);
                }
            }

            // 4. Retrograde reconsolidation pass via W_back [I21]!
            // Bidirectional consistency check: W_lat * z_up must align with z0
            if (enable_wback) {
                std::vector<float> raw_up(D_SP, 0.0f), z_up;
                for (int i = 0; i < D_SP; ++i) raw_up[i] = dot_vec(&W_back[i * D_SP], z0.data(), D_SP);
                if (norm_vec(raw_up.data(), D_SP) >= 0.35f) {
                    kwta_select(raw_up, z_up, K_SP);
                    std::vector<float> fwd_chk(D_SP, 0.0f);
                    for (int i = 0; i < D_SP; ++i) fwd_chk[i] = dot_vec(&W_lat[i * D_SP], z_up.data(), D_SP);
                    float v0 = eval_z(z0);
                    if (std::fabs(v0) >= 0.25f && cosine_sim(fwd_chk.data(), z0.data(), D_SP) >= 0.35f) {
                        float v_up = eval_z(z_up);
                        float e_up = 0.92f * v0 - v_up;
                        for (int i = 0; i < D_SP; ++i) {
                            if (z_up[i] > 1e-5f) {
                                w_val[i] = clampf(w_val[i] + 0.45f * e_up * z_up[i], -2.0f, 2.0f);
                            }
                        }
                        // 2-hop retrograde (e.g. D3 -> B3 -> A3)
                        std::vector<float> raw_up2(D_SP, 0.0f), z_up2;
                        for (int i = 0; i < D_SP; ++i) raw_up2[i] = dot_vec(&W_back[i * D_SP], z_up.data(), D_SP);
                        if (norm_vec(raw_up2.data(), D_SP) >= 0.35f) {
                            kwta_select(raw_up2, z_up2, K_SP);
                            std::vector<float> fwd_chk2(D_SP, 0.0f);
                            for (int i = 0; i < D_SP; ++i) fwd_chk2[i] = dot_vec(&W_lat[i * D_SP], z_up2.data(), D_SP);
                            if (cosine_sim(fwd_chk2.data(), z_up.data(), D_SP) >= 0.35f) {
                                float v_up_new = eval_z(z_up);
                                float v_up2 = eval_z(z_up2);
                                float e_up2 = 0.92f * v_up_new - v_up2;
                                for (int i = 0; i < D_SP; ++i) {
                                    if (z_up2[i] > 1e-5f) {
                                        w_val[i] = clampf(w_val[i] + 0.40f * e_up2 * z_up2[i], -2.0f, 2.0f);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Habituate & slightly cool excitability on dreamed assembly
            for (int i = 0; i < D_SP; ++i) {
                if (z0[i] > 1e-5f) {
                    h_hab[i] = clampf(h_hab[i] + 0.45f * z0[i], 0.0f, 3.0f);
                    e_exc[i] *= (1.0f - 0.18f * z0[i]);
                }
            }
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::vector<float> z;
        encode(x_stim, z, false);
        return eval_z(z);
    }

    float predict_valence_mid(const float* x_mid) const override {
        std::vector<float> z;
        encode(x_mid, z, false);
        return eval_z(z);
    }

    bool check_finite_runtime() const override {
        return finite_vec(W_lat) && finite_vec(W_back) && finite_vec(W_attr) &&
               finite_vec(w_val) && finite_vec(e_exc) && finite_vec(h_hab) &&
               finite_vec(b_homeo) && finite_arr(h_ctx) &&
               std::isfinite(rest_pressure) && std::isfinite(zone_noise_ema);
    }

    void get_representation(const float* x_stim, std::vector<float>& out) const override {
        encode(x_stim, out, false);
    }

    double last_dream_alignment() const override {
        return dream_align_cnt > 0 ? (dream_align_sum / dream_align_cnt) : 0.0;
    }

    void register_probe_assembly(const float* x_stim) override {
        std::vector<float> z;
        encode(x_stim, z, false);
        diag_probe_assemblies.push_back(std::move(z));
    }
};

// ============================================================================
// 2. UnifiedPCField (Strong Comparator from Epoch 5)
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

        bool noisy_tv = (std::fabs(v_ext) < 0.5f && pe_e4 > 0.135f);
        if (noisy_tv) zone_noise_ema = 0.75f * zone_noise_ema + 0.25f * 1.0f;
        else zone_noise_ema *= 0.80f;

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

    void get_representation(const float* x_stim, std::vector<float>& out) const override {
        std::array<float, D_HID> hs{}, g{};
        proj_h1(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        out.resize(D_HID);
        for (int i = 0; i < D_HID; ++i) out[i] = hs[i] * g[i];
        l2_normalize(out.data(), D_HID);
    }
};

// ============================================================================
// 3. DynaQUnified (RL Comparator from Epoch 5)
// ============================================================================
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
    void get_representation(const float* x_stim, std::vector<float>& out) const override {
        std::array<float, D_HID> hs{}, g{}; proj_in(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        out.resize(D_HID);
        for (int i = 0; i < D_HID; ++i) out[i] = hs[i] * g[i];
        l2_normalize(out.data(), D_HID);
    }
};

static std::unique_ptr<IUnifiedMedium> make_medium(const std::string& m, uint64_t seed) {
    if (m == "DENDRITIC_CEF")          return std::make_unique<DendriticCEFField>(m, seed, CTX_MULTIPLICATIVE, true,  true);
    if (m == "RECURRENT_CEF")          return std::make_unique<DendriticCEFField>(m, seed, CTX_ADDITIVE,       true,  true);
    if (m == "DENDRITIC_CEF_NO_DREAM") return std::make_unique<DendriticCEFField>(m, seed, CTX_MULTIPLICATIVE, false, true);
    if (m == "DENDRITIC_CEF_NO_WBACK") return std::make_unique<DendriticCEFField>(m, seed, CTX_MULTIPLICATIVE, true,  false);
    if (m == "PLAIN_CEF_512")          return std::make_unique<DendriticCEFField>(m, seed, CTX_NONE,           true,  true);
    if (m == "UNIFIED_PC_FIELD")       return std::make_unique<UnifiedPCField>(seed);
    if (m == "DYNA_Q_BILINEAR")        return std::make_unique<DynaQUnified>(seed);
    throw std::runtime_error("Unknown medium: " + m);
}

// ============================================================================
// Life Runner + Silent Credit Transfer Probe + Context Orthogonality Probe
// ============================================================================
struct LifeMetrics {
    uint64_t seed = 0;
    double pre_rev_action_acc = 0.0;
    double post_rev_action_acc = 0.0;
    double post_new_action_acc = 0.0;
    double post_ret_action_acc = 0.0;
    double cum_total_reward = 0.0;
    double mean_util_per_dec = 0.0;
    double silent_transfer = 0.0;   // Multi-hop latent credit transfer accuracy after silence
    double ctx_orthog = 0.0;        // 1 - cos(z(A|C1), z(A|C2))
    double dream_align = 0.0;       // Spontaneous reactivation alignment during silence
    int total_rest_ticks = 0;
    int dec_count = 0;
    bool is_finite = true;
};

static LifeMetrics run_life(const std::string& med_name, TopoFamily topo, uint64_t seed) {
    Epoch7World world(seed, topo);
    auto med = make_medium(med_name, seed);
    std::mt19937_64 act_rng(seed ^ 0xAC7007ULL);
    int zone_dwell = 0;

    // Register probe assemblies in Zone 0 & Zone 1 for diagnostic dream alignment
    for (int z = 0; z < 3; ++z) {
        for (int s = 0; s < 4; ++s) med->sense_ambient(world.base[C_Z0 + z].data());
        med->register_probe_assembly(world.base[C_A1].data());
        med->register_probe_assembly(world.base[C_B1].data());
        med->register_probe_assembly(world.base[C_A3].data());
        med->register_probe_assembly(world.base[C_B3].data());
    }

    // Reset ambient to Zone 0
    for (int s = 0; s < 4; ++s) med->sense_ambient(world.base[C_Z0].data());

    int pre_n = 0, pre_ok = 0;
    int post_rev_n = 0, post_rev_ok = 0;
    int post_new_n = 0, post_new_ok = 0;
    int post_ret_n = 0, post_ret_ok = 0;
    int dec_cnt = 0, rest_cnt = 0;
    double util_sum = 0.0;

    // Silent-transfer latent chain:
    //   Phase 1 (during Burst 1): teach A_lat -> B_lat and B_lat -> HAZARD (-1) in Zone 0
    //   Phase 2 (at tick 300, mid-Burst 2): reverse B_lat -> SAFE (+1) WITHOUT showing A_lat,
    //            then allow 10 ticks of silent rest/consolidation, then probe A_lat!
    bool latent_taught = false;
    bool latent_reversed = false;
    double silent_transfer_acc = 0.0;

    for (int t = 0; t < T_LIFE; ++t) {
        world.tick = t;
        auto amb = world.ambient_cue(world.cur_zone);
        med->sense_ambient(amb.data());

        // Inject latent chain A_lat -> B_lat -> HAZARD during Burst 1 (tick 20..35)
        if (!latent_taught && t == 24) {
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base[C_Z0].data());
            for (int rep = 0; rep < 3; ++rep) {
                med->observe_transition(world.sample_noisy(C_ALAT).data(), world.sample_noisy(C_BLAT).data(), 0.0f);
                med->observe_transition(world.sample_noisy(C_BLAT).data(), world.sample_noisy(C_HAZARD).data(), -1.0f);
            }
            latent_taught = true;
            // Restore current zone ambient
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base[C_Z0 + world.cur_zone].data());
        }

        // At tick 300: reverse B_lat -> SAFE (+1) WITHOUT showing A_lat, then let silent rest run, then probe A_lat at tick 325!
        if (!latent_reversed && t == 300) {
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base[C_Z0].data());
            for (int rep = 0; rep < 3; ++rep) {
                med->observe_transition(world.sample_noisy(C_BLAT).data(), world.sample_noisy(C_SAFE).data(), +1.0f);
            }
            latent_reversed = true;
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base[C_Z0 + world.cur_zone].data());
        }
        if (t == 325) {
            // Probe A_lat in Zone 0 without any A_lat rehearsal!
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base[C_Z0].data());
            float v_lat = med->predict_valence(world.base[C_ALAT].data());
            silent_transfer_acc = (v_lat > 0.16f) ? 1.0 : 0.0;
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base[C_Z0 + world.cur_zone].data());
        }

        if (med->wants_to_rest()) {
            rest_cnt++;
            med->step_silent_tick(false);
            continue;
        }

        zone_dwell++;
        if ((med->wants_to_move_zone() && zone_dwell >= 2) || zone_dwell >= 8) {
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
#ifdef DEBUG_E7
            if (med_name == "DENDRITIC_CEF" && seed == 210701 && dec_cnt < 25) {
                std::printf("  [t=%3d z=%d stim=%2d out=%2d] v=%.3f a1=%d af=%d u=%.2f\n",
                            t, world.cur_zone, enc.stim, enc.outcome, med->predict_valence(xs.data()), (int)a1, (int)af, u);
            }
#endif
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

    // Measure CTX_ORTHOG = 1 - cos(z(A1|C1), z(A1|C2))
    std::vector<float> z_c1, z_c2;
    for (int s = 0; s < 5; ++s) med->sense_ambient(world.base[C_Z0].data());
    med->get_representation(world.base[C_A1].data(), z_c1);
    for (int s = 0; s < 5; ++s) med->sense_ambient(world.base[C_Z1].data());
    med->get_representation(world.base[C_A1].data(), z_c2);
    double orthog = 1.0 - static_cast<double>(cosine_sim(z_c1.data(), z_c2.data(), static_cast<int>(z_c1.size())));

    LifeMetrics m;
    m.seed = seed;
    m.pre_rev_action_acc = pre_n > 0 ? pre_ok / static_cast<double>(pre_n) : 0.0;
    m.post_rev_action_acc = post_rev_n > 0 ? post_rev_ok / static_cast<double>(post_rev_n) : 0.0;
    m.post_new_action_acc = post_new_n > 0 ? post_new_ok / static_cast<double>(post_new_n) : 0.0;
    m.post_ret_action_acc = post_ret_n > 0 ? post_ret_ok / static_cast<double>(post_ret_n) : 0.0;
    m.cum_total_reward = util_sum;
    m.mean_util_per_dec = dec_cnt > 0 ? util_sum / static_cast<double>(dec_cnt) : 0.0;
    m.silent_transfer = silent_transfer_acc;
    m.ctx_orthog = orthog;
    m.dream_align = med->last_dream_alignment();
    m.total_rest_ticks = rest_cnt;
    m.dec_count = dec_cnt;
    m.is_finite = med->check_finite_runtime();
    return m;
}

} // namespace so10e7

static void mean_sd(const std::vector<double>& v, double& mean, double& sd) {
    if (v.empty()) { mean = 0.0; sd = 0.0; return; }
    double s = 0.0;
    for (double x : v) s += x;
    mean = s / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    sd = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 210701;
    int n_roots = 4;
    std::string topo_str = "ALL";
    std::string out_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--topo" && i + 1 < argc) topo_str = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    std::vector<std::pair<std::string, so10e7::TopoFamily>> topos;
    if (topo_str == "ALL") {
        topos = {{"DIAMOND", so10e7::TOPO_DIAMOND}, {"DAG", so10e7::TOPO_DAG}, {"TRIPLE_FORK", so10e7::TOPO_TRIPLE_FORK}};
    } else if (topo_str == "DIAMOND") {
        topos = {{"DIAMOND", so10e7::TOPO_DIAMOND}};
    } else if (topo_str == "DAG") {
        topos = {{"DAG", so10e7::TOPO_DAG}};
    } else if (topo_str == "TRIPLE_FORK") {
        topos = {{"TRIPLE_FORK", so10e7::TOPO_TRIPLE_FORK}};
    } else {
        throw std::runtime_error("Unknown --topo: " + topo_str);
    }

    std::vector<std::string> arms = {
        "DENDRITIC_CEF",
        "RECURRENT_CEF",
        "DENDRITIC_CEF_NO_DREAM",
        "DENDRITIC_CEF_NO_WBACK",
        "PLAIN_CEF_512",
        "UNIFIED_PC_FIELD",
        "DYNA_Q_BILINEAR"
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E7_DENDRITIC_CEF_DREAMING\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"topologies\": {\n";

    for (size_t ti = 0; ti < topos.size(); ++ti) {
        const auto& tname = topos[ti].first;
        auto tf = topos[ti].second;

        std::printf("\nSO-10 Epoch 7 | Topology=%s  Seeds=%llu..%llu  T=%d\n",
                    tname.c_str(), (unsigned long long)seed_start,
                    (unsigned long long)(seed_start + n_roots - 1), so10e7::T_LIFE);
        std::printf("%-24s | %6s %6s %6s | %8s | %6s %6s %6s | %5s | %s\n",
                    "ARM", "PRE_AC", "REV_AC", "RET_AC", "CUM_RWD", "SIL_TR", "ORTHOG", "DRM_AL", "RESTS", "FIN");
        std::printf("%s\n", std::string(106, '-').c_str());

        js << "    \"" << tname << "\": {\n      \"arms\": {\n";

        std::map<std::string, std::vector<so10e7::LifeMetrics>> all_res;

        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            std::vector<so10e7::LifeMetrics> res;
            for (int r = 0; r < n_roots; ++r) {
                res.push_back(so10e7::run_life(arm, tf, seed_start + r));
            }
            all_res[arm] = res;

            auto ext = [&](auto fn) {
                std::vector<double> v;
                for (const auto& x : res) v.push_back(fn(x));
                return v;
            };
            double pre_m, pre_s, rev_m, rev_s, ret_m, ret_s, cum_m, cum_s, sil_m, sil_s, ort_m, ort_s, drm_m, drm_s, rst_m, rst_s;
            mean_sd(ext([](const auto& x){ return x.pre_rev_action_acc; }), pre_m, pre_s);
            mean_sd(ext([](const auto& x){ return x.post_rev_action_acc; }), rev_m, rev_s);
            mean_sd(ext([](const auto& x){ return x.post_ret_action_acc; }), ret_m, ret_s);
            mean_sd(ext([](const auto& x){ return x.cum_total_reward; }), cum_m, cum_s);
            mean_sd(ext([](const auto& x){ return x.silent_transfer; }), sil_m, sil_s);
            mean_sd(ext([](const auto& x){ return x.ctx_orthog; }), ort_m, ort_s);
            mean_sd(ext([](const auto& x){ return x.dream_align; }), drm_m, drm_s);
            mean_sd(ext([](const auto& x){ return static_cast<double>(x.total_rest_ticks); }), rst_m, rst_s);

            bool fin = true;
            for (const auto& x : res) if (!x.is_finite) fin = false;

            std::printf("%-24s | %6.3f %6.3f %6.3f | %+8.2f | %6.3f %6.3f %6.3f | %5.1f | %s\n",
                        arm.c_str(), pre_m, rev_m, ret_m, cum_m, sil_m, ort_m, drm_m, rst_m, fin ? "OK" : "NaN");

            js << "        \"" << arm << "\": {\n";
            js << "          \"cum_rwd_mean\": " << cum_m << ", \"cum_rwd_sd\": " << cum_s << ",\n";
            js << "          \"rev_mean\": " << rev_m << ", \"rev_sd\": " << rev_s << ",\n";
            js << "          \"ret_mean\": " << ret_m << ", \"ret_sd\": " << ret_s << ",\n";
            js << "          \"pre_mean\": " << pre_m << ", \"pre_sd\": " << pre_s << ",\n";
            js << "          \"silent_transfer_mean\": " << sil_m << ", \"silent_transfer_sd\": " << sil_s << ",\n";
            js << "          \"ctx_orthog_mean\": " << ort_m << ", \"ctx_orthog_sd\": " << ort_s << ",\n";
            js << "          \"dream_align_mean\": " << drm_m << ", \"dream_align_sd\": " << drm_s << ",\n";
            js << "          \"rest_ticks_mean\": " << rst_m << ", \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
            js << "          \"per_seed\": [";
            for (size_t r = 0; r < res.size(); ++r) {
                js << "{\"seed\":" << res[r].seed
                   << ",\"pre\":" << res[r].pre_rev_action_acc
                   << ",\"rev\":" << res[r].post_rev_action_acc
                   << ",\"ret\":" << res[r].post_ret_action_acc
                   << ",\"cum_rwd\":" << res[r].cum_total_reward
                   << ",\"silent_transfer\":" << res[r].silent_transfer
                   << ",\"ctx_orthog\":" << res[r].ctx_orthog
                   << ",\"dream_align\":" << res[r].dream_align
                   << ",\"rest\":" << res[r].total_rest_ticks
                   << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}"
                   << (r + 1 < res.size() ? "," : "");
            }
            js << "]\n        }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }

        // Paired differences vs DENDRITIC_CEF
        js << "      },\n      \"paired_vs_dendritic_cef\": {\n";
        const auto& base_res = all_res["DENDRITIC_CEF"];
        std::printf("Paired diffs (DENDRITIC_CEF - comparator):\n");
        std::vector<std::string> comps = {"RECURRENT_CEF", "DENDRITIC_CEF_NO_DREAM", "DENDRITIC_CEF_NO_WBACK", "PLAIN_CEF_512", "UNIFIED_PC_FIELD", "DYNA_Q_BILINEAR"};
        for (size_t ci = 0; ci < comps.size(); ++ci) {
            const auto& cname = comps[ci];
            const auto& cres = all_res[cname];
            std::vector<double> d_cum, d_rev, d_sil, d_ort;
            for (int r = 0; r < n_roots; ++r) {
                d_cum.push_back(base_res[r].cum_total_reward - cres[r].cum_total_reward);
                d_rev.push_back(base_res[r].post_rev_action_acc - cres[r].post_rev_action_acc);
                d_sil.push_back(base_res[r].silent_transfer - cres[r].silent_transfer);
                d_ort.push_back(base_res[r].ctx_orthog - cres[r].ctx_orthog);
            }
            double dc_m, dc_s, dr_m, dr_s, ds_m, ds_s, do_m, do_s;
            mean_sd(d_cum, dc_m, dc_s);
            mean_sd(d_rev, dr_m, dr_s);
            mean_sd(d_sil, ds_m, ds_s);
            mean_sd(d_ort, do_m, do_s);
            std::printf("  vs %-22s | dCUM=%+7.2f (sd=%.2f) | dREV=%+6.3f | dSIL=%+6.3f | dORT=%+6.3f\n",
                        cname.c_str(), dc_m, dc_s, dr_m, ds_m, do_m);
            js << "        \"" << cname << "\": {"
               << "\"d_cum_mean\":" << dc_m << ",\"d_cum_sd\":" << dc_s
               << ",\"d_rev_mean\":" << dr_m << ",\"d_rev_sd\":" << dr_s
               << ",\"d_sil_mean\":" << ds_m << ",\"d_sil_sd\":" << ds_s
               << ",\"d_ort_mean\":" << do_m << ",\"d_ort_sd\":" << do_s << "}"
               << (ci + 1 < comps.size() ? "," : "") << "\n";
        }
        js << "      }\n    }" << (ti + 1 < topos.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_path.empty()) {
        std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved JSON to %s\n", out_path.c_str());
    }
    return 0;
}
