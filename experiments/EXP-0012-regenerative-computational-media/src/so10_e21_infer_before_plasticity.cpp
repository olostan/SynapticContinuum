// SO-10 Wave 5 — Epoch 21: Solving Epoch 18's Interference #2 Without Zone Labels
// Two-Timescale Latent-Inference-Before-Plasticity Gating ("Switch Context vs Rewrite Weights")
//
// Environment: Single UNLABELED continuing-life world (T=1200 ticks, ZERO zone labels or flip announcements)
// 1) Recurring HIDDEN REGIME FLIPS (S_t alternates 0 <-> 1 every 50..80 ticks, same sensory cues, flipped contingencies)
// 2) TRUE PERMANENT REVERSAL at t=600 (Regime 1 permanently mutates a subset of cues -> no existing basin fits)
// 3) BRAND-NEW REGIME / NOVEL CONTINGENCY at t=900 (novel cues/contingencies appear)
//
// Arms (all with real std::isfinite runtime checks, ZERO zone labels):
// 1. CEF_INFER_BEFORE_UNLOCK        : List-free active-dendrite CEF + Two-Timescale Inference-Before-Plasticity
// 2. CEF_ALWAYS_UNLOCK              : No inference-first pause — unlocks omega immediately on any PE spike
// 3. CEF_NEVER_UNLOCK               : Always switches latent state, never unlocks omega
// 4. CEF_NO_LATENT_PLASTIC_ONLY     : No latent attractor — relearns every flip from scratch
// 5. UNIFIED_PC_INFER_BEFORE_UNLOCK : Unified PC comparator with two-timescale inference-before-plasticity

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so10e21 {

static constexpr int D_IN = 64;
static constexpr int D_SP = 384;
static constexpr int K_SP = 16;
static constexpr int M_SEG = 2;
static constexpr int D_HID = 48;
static constexpr int D_H2 = 16;
static constexpr int D_LAT = 16;
static constexpr int N_ACTIONS = 2;
static constexpr int T_LIFE = 1200;
static constexpr int T_REVERSAL = 600;
static constexpr int T_NOVEL = 900;

enum Action { ACT_APPROACH = 0, ACT_AVOID = 1 };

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

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

template <size_t N>
static bool finite_arr(const std::array<float, N>& a) {
    for (float x : a) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(static_cast<size_t>(rows) * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[static_cast<size_t>(r) * cols];
        for (int p = 0; p < r; ++p) {
            float proj = dot_vec(vr, &M[static_cast<size_t>(p) * cols], cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * M[static_cast<size_t>(p) * cols + c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

// ============================================================================
// Unlabeled Continuing-Life World (T=1200, ZERO zone labels or flip notices)
// - Cues 0..3: shared across Regime 0 and Regime 1
//   * Regime 0: 0:+, 1:+, 2:-, 3:-
//   * Regime 1 (t < 600): 0:-, 1:-, 2:+, 3:+
//   * Regime 1 (t >= 600): PERMANENT MUTATION of cues 1 & 3 -> 0:-, 1:+, 2:+, 3:-
// - Cues 4..5 (appear at t >= 900): novel contingencies
//   * Regime 0: 4:+, 5:-
//   * Regime 1: 4:-, 5:+
// ============================================================================
struct UnlabeledLifeWorld {
    uint64_t seed = 0;
    std::mt19937_64 rng;
    std::array<std::array<float, D_IN>, 6> cue_proto{};

    int hidden_regime = 0; // S_t in {0, 1}, NEVER exposed to agent
    int ticks_until_flip = 0;
    int first_flip_tick = -1;
    std::vector<int> flip_ticks;
    std::vector<bool> regime_visited{true, false};

    explicit UnlabeledLifeWorld(uint64_t s) : seed(s), rng(s ^ 0xE21A001ULL) {
        auto ortho = make_ortho(6, D_IN, s ^ 0xE21B002ULL);
        for (int c = 0; c < 6; ++c) {
            std::copy_n(&ortho[c * D_IN], D_IN, cue_proto[c].begin());
        }
        std::uniform_int_distribution<int> dur(50, 80);
        hidden_regime = 0;
        ticks_until_flip = dur(rng);
    }

    struct StepObs {
        std::array<float, D_IN> x_obs{};
        int cue_id = 0;
        int optimal_action = ACT_APPROACH;
        int regime = 0;
        bool flipped_now = false;
        bool returning_to_known_regime = false;
    };

    StepObs step(int t) {
        StepObs obs;
        obs.flipped_now = false;
        obs.returning_to_known_regime = false;

        if (t > 0) {
            ticks_until_flip--;
            if (ticks_until_flip <= 0) {
                hidden_regime = 1 - hidden_regime;
                std::uniform_int_distribution<int> dur(50, 80);
                ticks_until_flip = dur(rng);
                obs.flipped_now = true;
                if (first_flip_tick < 0) first_flip_tick = t;
                flip_ticks.push_back(t);
                if (regime_visited[hidden_regime]) {
                    obs.returning_to_known_regime = true;
                }
                regime_visited[hidden_regime] = true;
            }
        }
        // Ensure at t=600 we enter Regime 1 if not already, so t=600..650 immediately tests the permanent reversal
        if (t == T_REVERSAL && hidden_regime != 1) {
            hidden_regime = 1;
            std::uniform_int_distribution<int> dur(55, 75);
            ticks_until_flip = dur(rng);
            obs.flipped_now = true;
            flip_ticks.push_back(t);
            if (regime_visited[1]) obs.returning_to_known_regime = true;
            regime_visited[1] = true;
        }

        int n_cues = (t >= T_NOVEL) ? 6 : 4;
        if (t >= T_NOVEL && (t % 2 == 0)) {
            // Ensure novel cues 4,5 are well-sampled after t=900
            std::uniform_int_distribution<int> cd(4, 5);
            obs.cue_id = cd(rng);
        } else {
            std::uniform_int_distribution<int> cd(0, n_cues - 1);
            obs.cue_id = cd(rng);
        }

        std::normal_distribution<float> nd(0.0f, 0.08f);
        for (int i = 0; i < D_IN; ++i) {
            obs.x_obs[i] = cue_proto[obs.cue_id][i] + nd(rng);
        }
        l2_normalize(obs.x_obs.data(), D_IN);

        bool safe = false;
        if (obs.cue_id < 4) {
            if (hidden_regime == 0) {
                safe = (obs.cue_id == 0 || obs.cue_id == 1);
            } else {
                if (t < T_REVERSAL) {
                    safe = (obs.cue_id == 2 || obs.cue_id == 3);
                } else {
                    // Permanent mutation of cues 1 & 3 in Regime 1: 0:-, 1:+, 2:+, 3:-
                    safe = (obs.cue_id == 1 || obs.cue_id == 2);
                }
            }
        } else {
            // Novel cues 4, 5 at t >= 900
            if (hidden_regime == 0) {
                safe = (obs.cue_id == 4);
            } else {
                safe = (obs.cue_id == 5);
            }
        }

        obs.optimal_action = safe ? ACT_APPROACH : ACT_AVOID;
        obs.regime = hidden_regime;
        return obs;
    }

    static float evaluate_reward(int action, int optimal_action) {
        return (action == optimal_action) ? 1.0f : -1.0f;
    }
};

// ============================================================================
// Base Agent Interface (ZERO zone labels, ZERO flip announcements)
// ============================================================================
class IAgent {
public:
    virtual ~IAgent() = default;
    virtual std::string name() const = 0;
    virtual int act(const float* x_obs) = 0;
    virtual bool observe_outcome(const float* x_obs, int action, float reward) = 0; // returns true if omega unlocked
    virtual std::vector<float> snapshot_weights() const = 0;
    virtual double weight_delta_on_active(const std::vector<float>& w_init, const std::vector<float>& active_mask) const = 0;
    virtual std::vector<float> active_weight_mask() const = 0;
    virtual bool is_finite() const = 0;
};

// ============================================================================
// 1..4: Active-Dendrite Sparse CEF Variants
// ============================================================================
enum class CEFMode {
    INFER_BEFORE_UNLOCK,
    ALWAYS_UNLOCK,
    NEVER_UNLOCK,
    NO_LATENT_PLASTIC_ONLY
};

class DendriticCEFAgent : public IAgent {
public:
    std::string label;
    CEFMode mode;
    std::mt19937_64 rng;

    std::vector<float> W_in;    // [D_SP x D_IN]
    std::vector<float> W_seg;   // [D_SP x M_SEG x D_LAT]
    std::vector<float> W_val;   // [N_ACTIONS x D_SP]
    std::vector<float> omega_val; // [N_ACTIONS x D_SP] in [0, 1]

    std::array<float, D_LAT> h_lat{};
    std::array<float, D_LAT> pole_axis{};
    std::vector<float> W_rec;   // [D_LAT x D_LAT]

    // Two-timescale inference-before-plasticity state (list-free, scalar counters)
    int probe_window = 0;
    int probe_surprises = 0;
    int reversal_unlock_window = 0;

    // Last step cache
    std::vector<float> last_z;
    std::array<float, N_ACTIONS> last_q{};
    float last_v_pred = 0.0f;

    DendriticCEFAgent(std::string lbl, uint64_t seed, CEFMode m)
        : label(std::move(lbl)), mode(m), rng(seed ^ 0xCEF2101ULL) {
        std::mt19937_64 rg(seed ^ 0xCEF2102ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        for (int c = 0; c < D_LAT; ++c) pole_axis[c] = nd(rg);
        l2_normalize(pole_axis.data(), D_LAT);

        W_rec.assign(D_LAT * D_LAT, 0.0f);
        for (int i = 0; i < D_LAT; ++i) {
            for (int j = 0; j < D_LAT; ++j) {
                W_rec[i * D_LAT + j] = 1.25f * pole_axis[i] * pole_axis[j];
            }
        }

        // Initialize dendritic segments: each neuron's active dendrite has a polarity preference
        // (even neurons -> +pole_axis, odd neurons -> -pole_axis) so latent poles gate disjoint sparse ensembles
        W_seg.resize(D_SP * M_SEG * D_LAT);
        for (int i = 0; i < D_SP; ++i) {
            float sign = (i % 2 == 0) ? 1.0f : -1.0f;
            for (int m = 0; m < M_SEG; ++m) {
                float* seg = &W_seg[(i * M_SEG + m) * D_LAT];
                if (m == 0) {
                    for (int c = 0; c < D_LAT; ++c) {
                        seg[c] = 0.90f * sign * pole_axis[c] + 0.10f * nd(rg);
                    }
                } else {
                    for (int c = 0; c < D_LAT; ++c) seg[c] = nd(rg);
                    float proj_p = dot_vec(seg, pole_axis.data(), D_LAT);
                    for (int c = 0; c < D_LAT; ++c) seg[c] -= proj_p * pole_axis[c];
                }
                l2_normalize(seg, D_LAT);
            }
        }

        W_val.assign(N_ACTIONS * D_SP, 0.0f);
        omega_val.assign(N_ACTIONS * D_SP, 0.0f);

        if (mode == CEFMode::NO_LATENT_PLASTIC_ONLY) {
            h_lat.fill(0.0f);
        } else {
            h_lat = pole_axis;
        }
        last_z.assign(D_SP, 0.0f);
    }

    std::string name() const override { return label; }

    void encode(const float* x_obs, const std::array<float, D_LAT>& ctx, std::vector<float>& z_out) const {
        std::vector<float> u_ff(D_SP, 0.0f);
        const float alpha_dend = 2.60f;
        const float beta_dend = 14.0f;
        const float theta_dend = 0.30f;

        for (int i = 0; i < D_SP; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[i * D_IN], x_obs, D_IN));
            float gate = 1.0f;
            if (mode != CEFMode::NO_LATENT_PLASTIC_ONLY) {
                float best_dc = -1e9f;
                for (int m = 0; m < M_SEG; ++m) {
                    float dc = dot_vec(&W_seg[(i * M_SEG + m) * D_LAT], ctx.data(), D_LAT);
                    if (dc > best_dc) best_dc = dc;
                }
                gate = (best_dc > theta_dend)
                           ? (1.0f + alpha_dend * std::tanh(beta_dend * (best_dc - theta_dend)))
                           : 0.02f;
            }
            u_ff[i] = sx * gate;
        }

        std::vector<float> tmp = u_ff;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - K_SP), tmp.end());
        float thresh = tmp[D_SP - K_SP];
        z_out.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            if (u_ff[i] >= thresh && u_ff[i] > 0.0f) z_out[i] = u_ff[i];
        }
        if (norm_vec(z_out.data(), D_SP) > 1e-8f) l2_normalize(z_out.data(), D_SP);
    }

    int act(const float* x_obs) override {
        encode(x_obs, h_lat, last_z);
        for (int a = 0; a < N_ACTIONS; ++a) {
            last_q[a] = dot_vec(&W_val[a * D_SP], last_z.data(), D_SP);
        }
        std::normal_distribution<float> nd(0.0f, 0.015f);
        int chosen = (last_q[0] + nd(rng) >= last_q[1] + nd(rng)) ? ACT_APPROACH : ACT_AVOID;
        last_v_pred = last_q[chosen];
        return chosen;
    }

    bool observe_outcome(const float* x_obs, int action, float reward) override {
        if (probe_window > 0) probe_window--;
        if (probe_window == 0) probe_surprises = 0;
        if (reversal_unlock_window > 0) reversal_unlock_window--;

        float pe = reward - last_v_pred;
        float abs_pe = std::fabs(pe);
        bool confident_contradiction = (std::fabs(last_v_pred) > 0.35f && reward * last_v_pred < -0.15f && abs_pe > 0.75f);

        bool unlocked = false;
        bool pause_plasticity = false;

        if (mode == CEFMode::NO_LATENT_PLASTIC_ONLY) {
            if (confident_contradiction) {
                for (int j = 0; j < D_SP; ++j) {
                    if (last_z[j] > 1e-5f) {
                        omega_val[action * D_SP + j] *= 0.10f;
                        omega_val[(1 - action) * D_SP + j] *= 0.10f;
                    }
                }
                unlocked = true;
            }
        } else if (mode == CEFMode::ALWAYS_UNLOCK) {
            // No inference-first pause: immediately unlocks omega on ANY PE spike!
            if (confident_contradiction) {
                for (int j = 0; j < D_SP; ++j) {
                    if (last_z[j] > 1e-5f) {
                        omega_val[action * D_SP + j] *= 0.10f;
                        omega_val[(1 - action) * D_SP + j] *= 0.10f;
                    }
                }
                unlocked = true;
                for (int c = 0; c < D_LAT; ++c) h_lat[c] = -h_lat[c];
                l2_normalize(h_lat.data(), D_LAT);
            }
        } else if (mode == CEFMode::NEVER_UNLOCK) {
            // Always switches latent state on surprise, NEVER unlocks omega
            if (confident_contradiction) {
                for (int c = 0; c < D_LAT; ++c) h_lat[c] = -h_lat[c];
                l2_normalize(h_lat.data(), D_LAT);
                pause_plasticity = true;
            }
        } else if (mode == CEFMode::INFER_BEFORE_UNLOCK) {
            if (confident_contradiction) {
                std::array<float, D_LAT> h_alt{};
                for (int c = 0; c < D_LAT; ++c) h_alt[c] = -h_lat[c];
                std::vector<float> z_alt;
                encode(x_obs, h_alt, z_alt);
                float v_alt = dot_vec(&W_val[action * D_SP], z_alt.data(), D_SP);
                float pe_alt = std::fabs(reward - v_alt);
                bool alt_resolves = (pe_alt < 0.55f * abs_pe) || (std::fabs(v_alt) < 0.25f && abs_pe > 1.1f);

                if (reversal_unlock_window > 0) {
                    // Already in confirmed true reversal -> unlock omega ONLY on active synapses
                    for (int j = 0; j < D_SP; ++j) {
                        if (last_z[j] > 1e-5f) {
                            omega_val[action * D_SP + j] *= 0.05f;
                            omega_val[(1 - action) * D_SP + j] *= 0.05f;
                        }
                    }
                    unlocked = true;
                    reversal_unlock_window = 24;
                } else if (probe_window == 0 || probe_surprises == 0) {
                    // Step 1: Fast Latent Inference (plasticity PAUSED / omega LOCKED)
                    if (alt_resolves) {
                        h_lat = h_alt;
                    }
                    probe_window = 10;
                    probe_surprises = 1;
                    pause_plasticity = true;
                } else {
                    // Persistent residual surprise across >= 2 ticks under ALL basins -> TRUE WORLD REVERSAL!
                    if (alt_resolves) {
                        // Previous switch was a false match on a partial mutation; revert to prior basin
                        h_lat = h_alt;
                        pause_plasticity = true; // do not corrupt the cue that matches the reverted basin
                    } else {
                        for (int j = 0; j < D_SP; ++j) {
                            if (last_z[j] > 1e-5f) {
                                omega_val[action * D_SP + j] *= 0.05f;
                                omega_val[(1 - action) * D_SP + j] *= 0.05f;
                            }
                        }
                        unlocked = true;
                    }
                    reversal_unlock_window = 24;
                    probe_window = 0;
                    probe_surprises = 0;
                }
            }
        }

        // Recurrent attractor settling when not switching
        if (mode != CEFMode::NO_LATENT_PLASTIC_ONLY && !pause_plasticity) {
            std::array<float, D_LAT> rec{};
            for (int i = 0; i < D_LAT; ++i) rec[i] = dot_vec(&W_rec[i * D_LAT], h_lat.data(), D_LAT);
            for (int i = 0; i < D_LAT; ++i) h_lat[i] = 0.70f * h_lat[i] + 0.30f * rec[i];
            l2_normalize(h_lat.data(), D_LAT);
        }

        // Value weight update using proper delta rule (gated by pause_plasticity & omega_val)
        if (!pause_plasticity) {
            const float lr_base = 0.80f;
            int other = 1 - action;
            float err_a = reward - last_q[action];
            float err_o = -reward - last_q[other];
            for (int j = 0; j < D_SP; ++j) {
                if (last_z[j] > 1e-5f) {
                    float prot_a = omega_val[action * D_SP + j];
                    float prot_o = omega_val[other * D_SP + j];
                    float lr_a = lr_base * (1.0f - 0.97f * prot_a);
                    float lr_o = 0.75f * lr_base * (1.0f - 0.97f * prot_o);

                    W_val[action * D_SP + j] += lr_a * err_a * last_z[j];
                    W_val[other * D_SP + j] += lr_o * err_o * last_z[j];

                    // Consolidate omega when prediction is consistent
                    if (abs_pe < 0.45f) {
                        omega_val[action * D_SP + j] = clampf(
                            omega_val[action * D_SP + j] + 0.40f * last_z[j] * (1.0f - omega_val[action * D_SP + j]),
                            0.0f, 1.0f);
                        omega_val[other * D_SP + j] = clampf(
                            omega_val[other * D_SP + j] + 0.35f * last_z[j] * (1.0f - omega_val[other * D_SP + j]),
                            0.0f, 1.0f);
                    }
                }
            }
        }
        return unlocked;
    }

    std::vector<float> snapshot_weights() const override { return W_val; }

    std::vector<float> active_weight_mask() const override {
        std::vector<float> mask(W_val.size(), 0.0f);
        for (size_t i = 0; i < W_val.size(); ++i) {
            if (std::fabs(W_val[i]) > 0.05f || omega_val[i] > 0.25f) mask[i] = 1.0f;
        }
        return mask;
    }

    double weight_delta_on_active(const std::vector<float>& w_init, const std::vector<float>& active_mask) const override {
        double sq = 0.0;
        for (size_t i = 0; i < W_val.size(); ++i) {
            if (active_mask[i] > 0.5f) {
                double d = static_cast<double>(W_val[i]) - static_cast<double>(w_init[i]);
                sq += d * d;
            }
        }
        return std::sqrt(sq);
    }

    bool is_finite() const override {
        return finite_vec(W_in) && finite_vec(W_seg) && finite_vec(W_val) &&
               finite_vec(omega_val) && finite_vec(W_rec) && finite_arr(h_lat) &&
               std::isfinite(last_v_pred);
    }
};

// ============================================================================
// 5. UNIFIED_PC_INFER_BEFORE_UNLOCK
//    Unified PC comparator with the same two-timescale inference-before-plasticity
// ============================================================================
class UnifiedPCInferBeforeUnlock : public IAgent {
public:
    std::mt19937_64 rng;
    std::vector<float> P_in;   // [D_HID x D_IN]
    std::vector<float> P_h2;   // [D_H2 x D_HID]
    std::vector<float> W2;     // [D_HID x D_H2]
    std::vector<float> W_ctx;  // [D_HID x D_LAT]
    std::vector<float> W_val;  // [N_ACTIONS x D_HID]
    std::vector<float> omega_val; // [N_ACTIONS x D_HID]

    std::array<float, D_LAT> h_lat{};
    std::array<float, D_LAT> pole_axis{};
    int probe_window = 0;
    int probe_surprises = 0;
    int reversal_unlock_window = 0;

    std::array<float, D_HID> last_hg{};
    std::array<float, N_ACTIONS> last_q{};
    float last_v_pred = 0.0f;

    explicit UnifiedPCInferBeforeUnlock(uint64_t seed) : rng(seed ^ 0xBC2101ULL) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0xBC2102ULL);
        P_h2 = make_ortho(D_H2, D_HID, seed ^ 0xBC2103ULL);
        {
            std::mt19937_64 rgc(seed ^ 0xBC2104ULL);
            std::normal_distribution<float> ndc(0.0f, 1.0f);
            W_ctx.resize(D_HID * D_LAT);
            for (int i = 0; i < D_HID; ++i) {
                for (int c = 0; c < D_LAT; ++c) W_ctx[i * D_LAT + c] = ndc(rgc);
                l2_normalize(&W_ctx[i * D_LAT], D_LAT);
            }
        }
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i) {
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        }
        W_val.assign(N_ACTIONS * D_HID, 0.0f);
        omega_val.assign(N_ACTIONS * D_HID, 0.0f);

        std::mt19937_64 rg(seed ^ 0xBC2105ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < D_LAT; ++c) pole_axis[c] = nd(rg);
        l2_normalize(pole_axis.data(), D_LAT);
        h_lat = pole_axis;
        last_hg.fill(0.0f);
    }

    std::string name() const override { return "UNIFIED_PC_INFER_BEFORE_UNLOCK"; }

    void encode_pc(const float* x_obs, const std::array<float, D_LAT>& ctx,
                   std::array<float, D_HID>& hg_out, bool update_w2) {
        std::array<float, D_HID> h1{};
        for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&P_in[i * D_IN], x_obs, D_IN);
        l2_normalize(h1.data(), D_HID);

        std::array<float, D_H2> h2{};
        for (int j = 0; j < D_H2; ++j) h2[j] = dot_vec(&P_h2[j * D_HID], h1.data(), D_HID);
        for (int it = 0; it < 4; ++it) {
            std::array<float, D_HID> rec{};
            for (int i = 0; i < D_HID; ++i) rec[i] = dot_vec(&W2[i * D_H2], h2.data(), D_H2);
            for (int j = 0; j < D_H2; ++j) {
                float g = 0.0f;
                for (int i = 0; i < D_HID; ++i) g += W2[i * D_H2 + j] * (h1[i] - rec[i]);
                h2[j] = std::tanh(h2[j] + 0.25f * g);
            }
        }
        l2_normalize(h2.data(), D_H2);

        for (int i = 0; i < D_HID; ++i) {
            float g = 1.4f * std::tanh(2.5f * dot_vec(&W_ctx[i * D_LAT], ctx.data(), D_LAT));
            hg_out[i] = h1[i] * g;
        }
        l2_normalize(hg_out.data(), D_HID);

        if (update_w2) {
            std::array<float, D_HID> rec{};
            for (int i = 0; i < D_HID; ++i) rec[i] = dot_vec(&W2[i * D_H2], h2.data(), D_H2);
            for (int i = 0; i < D_HID; ++i) {
                float er = h1[i] - rec[i];
                for (int j = 0; j < D_H2; ++j) {
                    W2[i * D_H2 + j] = clampf(0.999f * W2[i * D_H2 + j] + 0.05f * er * h2[j], -3.0f, 3.0f);
                }
            }
        }
    }

    int act(const float* x_obs) override {
        encode_pc(x_obs, h_lat, last_hg, true);
        for (int a = 0; a < N_ACTIONS; ++a) {
            last_q[a] = dot_vec(&W_val[a * D_HID], last_hg.data(), D_HID);
        }
        std::normal_distribution<float> nd(0.0f, 0.015f);
        int chosen = (last_q[0] + nd(rng) >= last_q[1] + nd(rng)) ? ACT_APPROACH : ACT_AVOID;
        last_v_pred = last_q[chosen];
        return chosen;
    }

    bool observe_outcome(const float* x_obs, int action, float reward) override {
        if (probe_window > 0) probe_window--;
        if (probe_window == 0) probe_surprises = 0;
        if (reversal_unlock_window > 0) reversal_unlock_window--;

        float pe = reward - last_v_pred;
        float abs_pe = std::fabs(pe);
        bool confident_contradiction = (std::fabs(last_v_pred) > 0.35f && reward * last_v_pred < -0.15f && abs_pe > 0.75f);

        bool unlocked = false;
        bool pause_plasticity = false;

        if (confident_contradiction) {
            std::array<float, D_LAT> h_alt{};
            for (int c = 0; c < D_LAT; ++c) h_alt[c] = -h_lat[c];
            std::array<float, D_HID> hg_alt{};
            encode_pc(x_obs, h_alt, hg_alt, false);
            float v_alt = dot_vec(&W_val[action * D_HID], hg_alt.data(), D_HID);
            float pe_alt = std::fabs(reward - v_alt);
            bool alt_resolves = (pe_alt < 0.55f * abs_pe) || (std::fabs(v_alt) < 0.25f && abs_pe > 1.1f);

            if (reversal_unlock_window > 0) {
                for (int j = 0; j < D_HID; ++j) {
                    if (std::fabs(last_hg[j]) > 0.05f) {
                        omega_val[action * D_HID + j] *= 0.05f;
                        omega_val[(1 - action) * D_HID + j] *= 0.05f;
                    }
                }
                unlocked = true;
                reversal_unlock_window = 24;
            } else if (probe_window == 0 || probe_surprises == 0) {
                if (alt_resolves) h_lat = h_alt;
                probe_window = 10;
                probe_surprises = 1;
                pause_plasticity = true;
            } else {
                if (alt_resolves) {
                    h_lat = h_alt;
                    pause_plasticity = true;
                } else {
                    for (int j = 0; j < D_HID; ++j) {
                        if (std::fabs(last_hg[j]) > 0.05f) {
                            omega_val[action * D_HID + j] *= 0.05f;
                            omega_val[(1 - action) * D_HID + j] *= 0.05f;
                        }
                    }
                    unlocked = true;
                }
                reversal_unlock_window = 24;
                probe_window = 0;
                probe_surprises = 0;
            }
        }

        if (!pause_plasticity) {
            const float lr_base = 0.65f;
            int other = 1 - action;
            float err_a = reward - last_q[action];
            float err_o = -reward - last_q[other];
            for (int j = 0; j < D_HID; ++j) {
                float act_j = std::fabs(last_hg[j]);
                if (act_j > 1e-4f) {
                    float prot_a = omega_val[action * D_HID + j];
                    float prot_o = omega_val[other * D_HID + j];
                    float lr_a = lr_base * (1.0f - 0.97f * prot_a);
                    float lr_o = 0.75f * lr_base * (1.0f - 0.97f * prot_o);

                    W_val[action * D_HID + j] += lr_a * err_a * last_hg[j];
                    W_val[other * D_HID + j] += lr_o * err_o * last_hg[j];

                    if (abs_pe < 0.45f) {
                        omega_val[action * D_HID + j] = clampf(
                            omega_val[action * D_HID + j] + 0.35f * act_j * (1.0f - omega_val[action * D_HID + j]),
                            0.0f, 1.0f);
                        omega_val[other * D_HID + j] = clampf(
                            omega_val[other * D_HID + j] + 0.30f * act_j * (1.0f - omega_val[other * D_HID + j]),
                            0.0f, 1.0f);
                    }
                }
            }
        }
        return unlocked;
    }

    std::vector<float> snapshot_weights() const override { return W_val; }

    std::vector<float> active_weight_mask() const override {
        std::vector<float> mask(W_val.size(), 0.0f);
        for (size_t i = 0; i < W_val.size(); ++i) {
            if (std::fabs(W_val[i]) > 0.05f || omega_val[i] > 0.25f) mask[i] = 1.0f;
        }
        return mask;
    }

    double weight_delta_on_active(const std::vector<float>& w_init, const std::vector<float>& active_mask) const override {
        double sq = 0.0;
        for (size_t i = 0; i < W_val.size(); ++i) {
            if (active_mask[i] > 0.5f) {
                double d = static_cast<double>(W_val[i]) - static_cast<double>(w_init[i]);
                sq += d * d;
            }
        }
        return std::sqrt(sq);
    }

    bool is_finite() const override {
        return finite_vec(P_in) && finite_vec(P_h2) && finite_vec(W2) &&
               finite_vec(W_ctx) && finite_vec(W_val) && finite_vec(omega_val) &&
               finite_arr(h_lat) && finite_arr(last_hg) &&
               std::isfinite(last_v_pred);
    }
};

// ============================================================================
// Simulation & Metrics
// ============================================================================
struct SeedResult {
    uint64_t seed = 0;
    double regime_flip_zero_shot_recovery = 0.0;
    double true_reversal_adapt_acc = 0.0;
    double novel_contingency_acc = 0.0;
    double overall_acc = 0.0;
    double cum_rwd = 0.0;
    double old_regime_weight_corruption = 0.0;
    double false_unlock_rate = 0.0;
    int n_flips_pre_rev = 0;
    int n_false_unlocks = 0;
    bool all_finite = true;
};

static std::unique_ptr<IAgent> make_agent(int arm_idx, uint64_t seed) {
    switch (arm_idx) {
        case 0: return std::make_unique<DendriticCEFAgent>("CEF_INFER_BEFORE_UNLOCK", seed, CEFMode::INFER_BEFORE_UNLOCK);
        case 1: return std::make_unique<DendriticCEFAgent>("CEF_ALWAYS_UNLOCK", seed, CEFMode::ALWAYS_UNLOCK);
        case 2: return std::make_unique<DendriticCEFAgent>("CEF_NEVER_UNLOCK", seed, CEFMode::NEVER_UNLOCK);
        case 3: return std::make_unique<DendriticCEFAgent>("CEF_NO_LATENT_PLASTIC_ONLY", seed, CEFMode::NO_LATENT_PLASTIC_ONLY);
        default: return std::make_unique<UnifiedPCInferBeforeUnlock>(seed);
    }
}

static SeedResult run_seed(int arm_idx, uint64_t seed) {
    UnlabeledLifeWorld world(seed);
    auto agent = make_agent(arm_idx, seed);

    SeedResult res;
    res.seed = seed;

    std::vector<float> w_reg0_init;
    std::vector<float> mask_reg0;
    bool snapshotted_init = false;
    bool snapshotted_after_flips = false;

    int total_correct = 0;
    double total_rwd = 0.0;

    int rec_trials = 0;
    int rec_correct = 0;

    int rev_trials = 0;
    int rev_correct = 0;

    int nov_trials = 0;
    int nov_correct = 0;

    int dt_since_known_flip = 9999;
    int dt_since_any_flip = 9999;
    bool flip_had_unlock = false;

    for (int t = 0; t < T_LIFE; ++t) {
        // Snapshot Regime 0 weights right before the first flip
        auto obs = world.step(t);

        if (obs.flipped_now && !snapshotted_init) {
            w_reg0_init = agent->snapshot_weights();
            mask_reg0 = agent->active_weight_mask();
            snapshotted_init = true;
        }

        if (obs.flipped_now && t < T_REVERSAL) {
            if (dt_since_any_flip < 9999) {
                res.n_flips_pre_rev++;
                if (flip_had_unlock) res.n_false_unlocks++;
            }
            dt_since_any_flip = 0;
            flip_had_unlock = false;
        } else {
            if (dt_since_any_flip < 9999) dt_since_any_flip++;
        }

        if (obs.returning_to_known_regime && t < T_REVERSAL) {
            dt_since_known_flip = 0;
        } else {
            if (dt_since_known_flip < 9999) dt_since_known_flip++;
        }

        int act_chosen = agent->act(obs.x_obs.data());
        float rwd = UnlabeledLifeWorld::evaluate_reward(act_chosen, obs.optimal_action);
        bool is_correct = (act_chosen == obs.optimal_action);
        bool unlocked = agent->observe_outcome(obs.x_obs.data(), act_chosen, rwd);

        if (unlocked && t < T_REVERSAL && dt_since_any_flip >= 0 && dt_since_any_flip <= 10) {
            flip_had_unlock = true;
        }

        total_correct += (is_correct ? 1 : 0);
        total_rwd += rwd;

        // Measure zero-shot recovery on ticks 2..6 immediately after returning to a previously learned regime
        if (t < T_REVERSAL && dt_since_known_flip >= 2 && dt_since_known_flip <= 6) {
            rec_trials++;
            if (is_correct) rec_correct++;
        }

        // Snapshot weight corruption after pre-reversal flips, right before t=600
        if (t == T_REVERSAL - 1 && snapshotted_init && !snapshotted_after_flips) {
            res.old_regime_weight_corruption = agent->weight_delta_on_active(w_reg0_init, mask_reg0);
            snapshotted_after_flips = true;
        }

        // Measure adaptation accuracy on mutated Regime 1 (t in [600, 900), S_t == 1, after initial 12-tick adaptation)
        if (t >= T_REVERSAL + 12 && t < T_NOVEL && obs.regime == 1) {
            rev_trials++;
            if (is_correct) rev_correct++;
        }

        // Measure novel contingency accuracy (t >= 900 + 12)
        if (t >= T_NOVEL + 12) {
            nov_trials++;
            if (is_correct) nov_correct++;
        }

        if (!agent->is_finite()) {
            res.all_finite = false;
            break;
        }
    }

    if (dt_since_any_flip < 9999) {
        res.n_flips_pre_rev++;
        if (flip_had_unlock) res.n_false_unlocks++;
    }

    res.overall_acc = static_cast<double>(total_correct) / T_LIFE;
    res.cum_rwd = total_rwd;
    res.regime_flip_zero_shot_recovery = (rec_trials > 0) ? (static_cast<double>(rec_correct) / rec_trials) : 0.0;
    res.true_reversal_adapt_acc = (rev_trials > 0) ? (static_cast<double>(rev_correct) / rev_trials) : 0.0;
    res.novel_contingency_acc = (nov_trials > 0) ? (static_cast<double>(nov_correct) / nov_trials) : 0.0;
    res.false_unlock_rate = (res.n_flips_pre_rev > 0) ? (static_cast<double>(res.n_false_unlocks) / res.n_flips_pre_rev) : 0.0;
    return res;
}

struct Stat {
    double mean = 0.0;
    double sd = 0.0;
};

static Stat compute_stat(const std::vector<double>& v) {
    if (v.empty()) return {};
    double m = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double s = 0.0;
    for (double x : v) s += (x - m) * (x - m);
    double sd = (v.size() > 1) ? std::sqrt(s / static_cast<double>(v.size() - 1)) : 0.0;
    return {m, sd};
}

} // namespace so10e21

int main(int argc, char** argv) {
    bool is_holdout = false;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--holdout") is_holdout = true;
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    std::vector<uint64_t> seeds;
    if (is_holdout) {
        for (uint64_t s = 112101ULL; s <= 112116ULL; ++s) seeds.push_back(s);
    } else {
        for (uint64_t s = 212101ULL; s <= 212104ULL; ++s) seeds.push_back(s);
    }

    const std::vector<std::string> arms = {
        "CEF_INFER_BEFORE_UNLOCK",
        "CEF_ALWAYS_UNLOCK",
        "CEF_NEVER_UNLOCK",
        "CEF_NO_LATENT_PLASTIC_ONLY",
        "UNIFIED_PC_INFER_BEFORE_UNLOCK"
    };

    const size_t n_arms = arms.size();
    const size_t n_seeds = seeds.size();
    std::vector<std::vector<so10e21::SeedResult>> all_res(n_arms, std::vector<so10e21::SeedResult>(n_seeds));

    bool global_finite = true;
    for (size_t a = 0; a < n_arms; ++a) {
        for (size_t s = 0; s < n_seeds; ++s) {
            all_res[a][s] = so10e21::run_seed(static_cast<int>(a), seeds[s]);
            if (!all_res[a][s].all_finite) global_finite = false;
        }
    }

    auto extract = [&](size_t a, auto fn) {
        std::vector<double> v;
        v.reserve(n_seeds);
        for (size_t s = 0; s < n_seeds; ++s) v.push_back(fn(all_res[a][s]));
        return so10e21::compute_stat(v);
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-10 Epoch 21: Inference-Before-Plasticity (" << (is_holdout ? "HOLDOUT n=16" : "SMOKE n=4") << ") ===\n";
    std::cout << "Arm                            | FlipRec | RevAcc  | NovAcc  | OverAcc | CumRwd   | WCorrupt | FalseUnl | Finite\n";
    std::cout << "-------------------------------|---------|---------|---------|---------|----------|----------|----------|-------\n";

    for (size_t a = 0; a < n_arms; ++a) {
        auto rf = extract(a, [](const auto& r) { return r.regime_flip_zero_shot_recovery; });
        auto ra = extract(a, [](const auto& r) { return r.true_reversal_adapt_acc; });
        auto na = extract(a, [](const auto& r) { return r.novel_contingency_acc; });
        auto oa = extract(a, [](const auto& r) { return r.overall_acc; });
        auto cr = extract(a, [](const auto& r) { return r.cum_rwd; });
        auto wc = extract(a, [](const auto& r) { return r.old_regime_weight_corruption; });
        auto fu = extract(a, [](const auto& r) { return r.false_unlock_rate; });
        bool af = true;
        for (size_t s = 0; s < n_seeds; ++s) af = af && all_res[a][s].all_finite;

        std::cout << std::left << std::setw(31) << arms[a] << "| "
                  << std::setw(7) << rf.mean << " | "
                  << std::setw(7) << ra.mean << " | "
                  << std::setw(7) << na.mean << " | "
                  << std::setw(7) << oa.mean << " | "
                  << std::setw(8) << cr.mean << " | "
                  << std::setw(8) << wc.mean << " | "
                  << std::setw(8) << fu.mean << " | "
                  << (af ? "YES" : "NO") << "\n";
    }

    auto print_paired = [&](size_t a1, size_t a2, const std::string& lbl) {
        std::vector<double> drf, dra, doa, dcr, dwc, dfu;
        for (size_t s = 0; s < n_seeds; ++s) {
            drf.push_back(all_res[a1][s].regime_flip_zero_shot_recovery - all_res[a2][s].regime_flip_zero_shot_recovery);
            dra.push_back(all_res[a1][s].true_reversal_adapt_acc - all_res[a2][s].true_reversal_adapt_acc);
            doa.push_back(all_res[a1][s].overall_acc - all_res[a2][s].overall_acc);
            dcr.push_back(all_res[a1][s].cum_rwd - all_res[a2][s].cum_rwd);
            dwc.push_back(all_res[a1][s].old_regime_weight_corruption - all_res[a2][s].old_regime_weight_corruption);
            dfu.push_back(all_res[a1][s].false_unlock_rate - all_res[a2][s].false_unlock_rate);
        }
        auto srf = so10e21::compute_stat(drf);
        auto sra = so10e21::compute_stat(dra);
        auto soa = so10e21::compute_stat(doa);
        auto scr = so10e21::compute_stat(dcr);
        auto swc = so10e21::compute_stat(dwc);
        auto sfu = so10e21::compute_stat(dfu);
        std::cout << "PAIRED " << lbl
                  << ": dFlipRec=" << srf.mean << " (sd=" << srf.sd << ")"
                  << ", dRevAcc=" << sra.mean << " (sd=" << sra.sd << ")"
                  << ", dOverAcc=" << soa.mean
                  << ", dCumRwd=" << scr.mean
                  << ", dWCorrupt=" << swc.mean
                  << ", dFalseUnl=" << sfu.mean << "\n";
    };
    std::cout << "\n";
    print_paired(0, 1, "CEF_INFER_BEFORE_UNLOCK - CEF_ALWAYS_UNLOCK");
    print_paired(0, 2, "CEF_INFER_BEFORE_UNLOCK - CEF_NEVER_UNLOCK");
    print_paired(0, 3, "CEF_INFER_BEFORE_UNLOCK - CEF_NO_LATENT_PLASTIC_ONLY");
    print_paired(0, 4, "CEF_INFER_BEFORE_UNLOCK - UNIFIED_PC_INFER_BEFORE_UNLOCK");

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"experiment\": \"so10_epoch_21_infer_before_plasticity\",\n";
        ofs << "  \"mode\": \"" << (is_holdout ? "holdout" : "smoke") << "\",\n";
        ofs << "  \"T\": " << so10e21::T_LIFE << ",\n";
        ofs << "  \"n_seeds\": " << n_seeds << ",\n";
        ofs << "  \"all_finite\": " << (global_finite ? "true" : "false") << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t a = 0; a < n_arms; ++a) {
            auto rf = extract(a, [](const auto& r) { return r.regime_flip_zero_shot_recovery; });
            auto ra = extract(a, [](const auto& r) { return r.true_reversal_adapt_acc; });
            auto na = extract(a, [](const auto& r) { return r.novel_contingency_acc; });
            auto oa = extract(a, [](const auto& r) { return r.overall_acc; });
            auto cr = extract(a, [](const auto& r) { return r.cum_rwd; });
            auto wc = extract(a, [](const auto& r) { return r.old_regime_weight_corruption; });
            auto fu = extract(a, [](const auto& r) { return r.false_unlock_rate; });

            ofs << "    \"" << arms[a] << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"REGIME_FLIP_ZERO_SHOT_RECOVERY\": {\"mean\": " << rf.mean << ", \"sd\": " << rf.sd << "},\n";
            ofs << "        \"TRUE_REVERSAL_ADAPT_ACC\": {\"mean\": " << ra.mean << ", \"sd\": " << ra.sd << "},\n";
            ofs << "        \"NOVEL_CONTINGENCY_ACC\": {\"mean\": " << na.mean << ", \"sd\": " << na.sd << "},\n";
            ofs << "        \"OVERALL_ACC\": {\"mean\": " << oa.mean << ", \"sd\": " << oa.sd << "},\n";
            ofs << "        \"CUM_RWD\": {\"mean\": " << cr.mean << ", \"sd\": " << cr.sd << "},\n";
            ofs << "        \"OLD_REGIME_WEIGHT_CORRUPTION\": {\"mean\": " << wc.mean << ", \"sd\": " << wc.sd << "},\n";
            ofs << "        \"FALSE_UNLOCK_RATE\": {\"mean\": " << fu.mean << ", \"sd\": " << fu.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (size_t i = 0; i < n_seeds; ++i) {
                const auto& r = all_res[a][i];
                ofs << "        {\"seed\": " << r.seed
                    << ", \"REGIME_FLIP_ZERO_SHOT_RECOVERY\": " << r.regime_flip_zero_shot_recovery
                    << ", \"TRUE_REVERSAL_ADAPT_ACC\": " << r.true_reversal_adapt_acc
                    << ", \"NOVEL_CONTINGENCY_ACC\": " << r.novel_contingency_acc
                    << ", \"OVERALL_ACC\": " << r.overall_acc
                    << ", \"CUM_RWD\": " << r.cum_rwd
                    << ", \"OLD_REGIME_WEIGHT_CORRUPTION\": " << r.old_regime_weight_corruption
                    << ", \"FALSE_UNLOCK_RATE\": " << r.false_unlock_rate
                    << ", \"n_flips_pre_rev\": " << r.n_flips_pre_rev
                    << ", \"n_false_unlocks\": " << r.n_false_unlocks
                    << ", \"all_finite\": " << (r.all_finite ? "true" : "false") << "}"
                    << (i + 1 < n_seeds ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (a + 1 < n_arms ? "," : "") << "\n";
        }
        ofs << "  }\n";
        ofs << "}\n";
    }

    if (!global_finite) {
        std::cerr << "ERROR: Non-finite values detected!\n";
        return 1;
    }
    return 0;
}
