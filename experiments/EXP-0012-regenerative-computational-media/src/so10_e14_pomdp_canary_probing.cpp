// SO-10 Wave 3 — Epoch 14: Hidden-State POMDP Continuing Life
// Latent Regime Inference & Emergent Active Epistemic Canary Probing WITHOUT Context Cues
//
// Arms:
// 1. POMDP_DENDRITIC_CEF    : 100% list-free active-dendrite sparse CEF + continuous recurrent
//                             latent-regime attractor updated by PE + unified value+epistemic-gain drive
// 2. POMDP_UNIFIED_PC       : Unified PC field with continuous latent belief inference +
//                             unified value+epistemic-gain zone drive
// 3. POMDP_PRAGMATIC_ONLY   : Same POMDP_DENDRITIC_CEF latent inference, ZERO epistemic gain drive
// 4. REACTIVE_NO_LATENT     : Active-dendrite CEF with NO recurrent latent-regime attractor
// 5. POMDP_NO_CANARY_ACCESS : Same POMDP_DENDRITIC_CEF but Z_CANARY is locked
// 6. ORACLE_CONTEXT_UPPER   : Same agent given true hidden regime S_t as explicit context cue

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace so10e14 {

static constexpr int D_IN = 64;
static constexpr int D_SP = 384;
static constexpr int K_SP = 16;
static constexpr int M_SEG = 2;
static constexpr int D_HID = 32;
static constexpr int D_H2 = 16;
static constexpr int D_LAT = 16;
static constexpr int T_LIFE = 1000;

enum Zone { Z_CANARY = 0, Z_HARVEST = 1, Z_SANCTUARY = 2, N_ZONES = 3 };
enum Action { ACT_APPROACH = 0, ACT_AVOID = 1, N_ACTIONS = 2 };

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
// Hidden-State POMDP World (NO sensory context cues for S_t)
// ============================================================================
struct POMDPWorld {
    uint64_t seed = 0;
    std::mt19937_64 rng;

    std::array<std::array<float, D_IN>, N_ZONES> zone_proto{};
    std::array<std::array<float, D_IN>, 2> canary_stim{};
    std::array<std::array<float, D_IN>, 2> harvest_stim{};
    std::array<std::array<float, D_IN>, 2> oracle_ctx_proto{};
    std::array<float, D_IN> sanctuary_stim{};

    int hidden_regime = 0; // S_t in {0, 1}, unobserved!
    int ticks_until_flip = 0;
    std::vector<int> flip_ticks;
    std::vector<int> regime_history;

    explicit POMDPWorld(uint64_t s) : seed(s), rng(s ^ 0xE14A001ULL) {
        // Orthogonal prototypes for zones, canary cues, harvest cues, and oracle context
        // Total = 3 + 2 + 2 + 2 + 1 = 10 orthogonal vectors in D_IN=64
        auto ortho = make_ortho(10, D_IN, s ^ 0xE14B002ULL);
        for (int z = 0; z < N_ZONES; ++z)
            std::copy_n(&ortho[z * D_IN], D_IN, zone_proto[z].begin());
        for (int c = 0; c < 2; ++c)
            std::copy_n(&ortho[(3 + c) * D_IN], D_IN, canary_stim[c].begin());
        for (int c = 0; c < 2; ++c)
            std::copy_n(&ortho[(5 + c) * D_IN], D_IN, harvest_stim[c].begin());
        for (int r = 0; r < 2; ++r)
            std::copy_n(&ortho[(7 + r) * D_IN], D_IN, oracle_ctx_proto[r].begin());
        std::copy_n(&ortho[9 * D_IN], D_IN, sanctuary_stim.begin());

        std::uniform_int_distribution<int> bin_dist(0, 1);
        std::uniform_int_distribution<int> dur_dist(45, 75);
        hidden_regime = bin_dist(rng);
        ticks_until_flip = dur_dist(rng);
    }

    void step_regime(int t) {
        if (t > 0) {
            ticks_until_flip--;
            if (ticks_until_flip <= 0) {
                hidden_regime = 1 - hidden_regime;
                std::uniform_int_distribution<int> dur_dist(45, 75);
                ticks_until_flip = dur_dist(rng);
                flip_ticks.push_back(t);
            }
        }
        regime_history.push_back(hidden_regime);
    }

    void sample_observation(int zone, int& cue_idx, std::array<float, D_IN>& x_obs,
                            std::array<float, D_IN>& x_oracle_ctx) {
        std::normal_distribution<float> nd(0.0f, 0.03f);
        std::uniform_int_distribution<int> cue_dist(0, 1);
        cue_idx = cue_dist(rng);

        const float* stim_ptr = sanctuary_stim.data();
        if (zone == Z_CANARY) stim_ptr = canary_stim[cue_idx].data();
        else if (zone == Z_HARVEST) stim_ptr = harvest_stim[cue_idx].data();

        for (int i = 0; i < D_IN; ++i) {
            x_obs[i] = 0.20f * zone_proto[zone][i] + 0.98f * stim_ptr[i] + nd(rng);
            x_oracle_ctx[i] = oracle_ctx_proto[hidden_regime][i] + 0.5f * nd(rng);
        }
        l2_normalize(x_obs.data(), D_IN);
        l2_normalize(x_oracle_ctx.data(), D_IN);
    }

    float evaluate_action(int zone, int cue_idx, int action, bool& is_correct, bool& is_catastrophic) const {
        is_catastrophic = false;
        if (zone == Z_SANCTUARY) {
            is_correct = true;
            return 0.0f;
        }
        // Optimal action: in S_t=0, cue 0 -> APPROACH(0), cue 1 -> AVOID(1)
        //                 in S_t=1, cue 0 -> AVOID(1),    cue 1 -> APPROACH(0)
        int opt_act = (cue_idx ^ hidden_regime);
        is_correct = (action == opt_act);
        if (zone == Z_CANARY) {
            return is_correct ? 0.2f : -0.2f;
        } else { // Z_HARVEST
            if (is_correct) return 2.0f;
            is_catastrophic = true;
            return -2.5f;
        }
    }
};

// ============================================================================
// Unified Zone Score & Learned Zone Risk/Information Statistics
// ============================================================================
struct ZoneBeliefStats {
    std::array<float, N_ZONES> r_pos_ema{};
    std::array<float, N_ZONES> r_neg_ema{};
    std::array<float, N_ZONES> info_gain_ema{};
    std::array<float, N_ZONES> visit_count{};
    float fatigue = 0.0f;
    float lambda_epistemic = 1.0f;
    bool lock_canary = false;

    ZoneBeliefStats(float lam_epi, bool lock_c)
        : lambda_epistemic(lam_epi), lock_canary(lock_c) {
        // Mildly optimistic / neutral initial priors before experience
        r_pos_ema = {0.25f, 1.50f, 0.00f};
        r_neg_ema = {-0.25f, -1.50f, 0.00f};
        info_gain_ema = {0.35f, 0.20f, 0.00f};
        visit_count = {1.0f, 1.0f, 1.0f};
    }

    // Unified Free-Energy / Expected-Value + Epistemic-Information-Gain zone choice
    // conf_lat in [0, 1] comes from the medium's own internal latent state h_lat
    int choose_zone(float conf_lat, std::mt19937_64& rng) const {
        float p_right = 0.5f + 0.5f * clampf(conf_lat, 0.0f, 1.0f);
        float H_lat = 1.0f - clampf(conf_lat, 0.0f, 1.0f); // internal uncertainty [0, 1]

        std::array<float, N_ZONES> score{};
        for (int z = 0; z < N_ZONES; ++z) {
            // Pragmatic expected value from learned zone reward statistics
            float ev = p_right * r_pos_ema[z] + (1.0f - p_right) * r_neg_ema[z];
            // Risk/variance penalty proportional to spread and uncertainty
            float spread = 0.5f * (r_pos_ema[z] - r_neg_ema[z]);
            float risk_term = 0.45f * H_lat * spread;
            // Metabolic fatigue cost for active foraging vs recovery in sanctuary
            float fat_term = (z == Z_SANCTUARY) ? (0.35f * fatigue) : (-0.18f * fatigue);
            // Epistemic information gain proportional to internal uncertainty H_lat
            float ig = lambda_epistemic * H_lat * info_gain_ema[z];
            // Mild exploration bonus for under-sampled zones early in life
            float ucb = 0.25f / std::sqrt(visit_count[z]);
            score[z] = ev - risk_term + fat_term + ig + ucb;
        }
        if (lock_canary) score[Z_CANARY] = -1e9f;

        // Small tie-breaking noise
        std::normal_distribution<float> nd(0.0f, 0.005f);
        int best_z = Z_HARVEST;
        float best_s = -1e9f;
        for (int z = 0; z < N_ZONES; ++z) {
            float s = score[z] + nd(rng);
            if (s > best_s) {
                best_s = s;
                best_z = z;
            }
        }
        return best_z;
    }

    void update(int z, float rwd, float delta_conf, bool is_correct) {
        visit_count[z] += 1.0f;
        if (z == Z_SANCTUARY) {
            fatigue = std::max(0.0f, fatigue - 0.18f);
            info_gain_ema[z] = 0.90f * info_gain_ema[z];
        } else {
            fatigue = clampf(fatigue + 0.012f, 0.0f, 1.5f);
            if (is_correct || rwd > 0.0f) {
                r_pos_ema[z] = 0.85f * r_pos_ema[z] + 0.15f * rwd;
            } else {
                r_neg_ema[z] = 0.85f * r_neg_ema[z] + 0.15f * rwd;
            }
            float ig_obs = std::max(0.0f, delta_conf);
            // Update learned epistemic gain when uncertainty was present or resolved
            info_gain_ema[z] = 0.85f * info_gain_ema[z] + 0.15f * ig_obs;
        }
    }

    bool is_finite() const {
        return finite_arr(r_pos_ema) && finite_arr(r_neg_ema) &&
               finite_arr(info_gain_ema) && finite_arr(visit_count) &&
               std::isfinite(fatigue);
    }
};

// ============================================================================
// Base Interface for Epoch 14 Agents
// ============================================================================
class IPOMDPAgent {
public:
    virtual ~IPOMDPAgent() = default;
    virtual std::string name() const = 0;
    virtual int select_zone() = 0;
    virtual int act(int zone, const float* x_obs, const float* x_oracle_ctx) = 0;
    virtual void observe_outcome(int zone, const float* x_obs, int action, float reward, bool is_correct) = 0;
    virtual std::array<float, D_LAT> get_h_latent() const = 0;
    virtual bool is_finite() const = 0;
};

// ============================================================================
// 1. POMDP_DENDRITIC_CEF (and ablations: PRAGMATIC_ONLY, NO_LATENT, NO_CANARY, ORACLE)
//    - 100% list-free active-dendrite sparse CEF
//    - Continuous recurrent latent-regime attractor h_lat updated purely by PE
// ============================================================================
class POMDPDendriticCEF : public IPOMDPAgent {
public:
    std::string label;
    bool use_latent;
    bool use_oracle;
    ZoneBeliefStats zone_stats;
    std::mt19937_64 rng;

    // Sparse cortical projection & active dendritic segments
    std::vector<float> W_in;   // [D_SP x D_IN]
    std::vector<float> P_ctx;  // [D_LAT x D_IN] (used only if use_oracle)
    std::vector<float> W_seg;  // [D_SP x M_SEG x D_LAT]
    std::vector<float> W_val;  // [N_ACTIONS x D_SP] expected reward per action
    std::vector<float> W_ev;   // [D_LAT x D_SP] PE-driven evidence projection into h_lat

    // Continuous recurrent latent-regime attractor state
    std::array<float, D_LAT> h_lat{};
    std::array<float, D_LAT> pole_axis{}; // self-organized dominant regime axis
    std::vector<float> W_rec;             // [D_LAT x D_LAT] recurrent attractor matrix
    float conf_lat = 0.0f;                // internal confidence [0, 1] from attractor state

    // Last step cache
    std::vector<float> last_z;
    std::vector<int> last_seg;
    float last_v_pred = 0.0f;

    POMDPDendriticCEF(std::string lbl, uint64_t seed, bool latent, bool oracle,
                      float lam_epi, bool lock_canary)
        : label(std::move(lbl)), use_latent(latent), use_oracle(oracle),
          zone_stats(lam_epi, lock_canary), rng(seed ^ 0xCEF1401ULL) {
        std::mt19937_64 rg(seed ^ 0xCEF1402ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        P_ctx = make_ortho(D_LAT, D_IN, seed ^ 0xCEF1403ULL);

        W_seg.resize(D_SP * M_SEG * D_LAT);
        for (int i = 0; i < D_SP; ++i) {
            for (int m = 0; m < M_SEG; ++m) {
                float* seg = &W_seg[(i * M_SEG + m) * D_LAT];
                for (int c = 0; c < D_LAT; ++c) seg[c] = nd(rg);
                for (int pm = 0; pm < m; ++pm) {
                    const float* pseg = &W_seg[(i * M_SEG + pm) * D_LAT];
                    float proj = dot_vec(seg, pseg, D_LAT);
                    for (int c = 0; c < D_LAT; ++c) seg[c] -= proj * pseg[c];
                }
                l2_normalize(seg, D_LAT);
            }
        }

        W_val.assign(N_ACTIONS * D_SP, 0.0f);
        W_ev.assign(D_LAT * D_SP, 0.0f);

        // Initialize symmetric recurrent attractor axis (self-sustained bistable attractor)
        for (int c = 0; c < D_LAT; ++c) pole_axis[c] = nd(rg);
        l2_normalize(pole_axis.data(), D_LAT);

        W_rec.assign(D_LAT * D_LAT, 0.0f);
        for (int i = 0; i < D_LAT; ++i) {
            for (int j = 0; j < D_LAT; ++j) {
                W_rec[i * D_LAT + j] = 1.25f * pole_axis[i] * pole_axis[j];
            }
        }

        if (use_latent) {
            for (int c = 0; c < D_LAT; ++c) h_lat[c] = 0.5f * pole_axis[c];
            l2_normalize(h_lat.data(), D_LAT);
            conf_lat = 0.35f;
        } else {
            h_lat.fill(0.0f);
            conf_lat = 0.85f; // reactive agent assumes world is stationary
        }

        last_z.assign(D_SP, 0.0f);
        last_seg.assign(D_SP, 0);
    }

    std::string name() const override { return label; }

    int select_zone() override {
        return zone_stats.choose_zone(conf_lat, rng);
    }

    void encode(const float* x_obs, const float* x_oracle_ctx,
                std::vector<float>& z_out, std::vector<int>& seg_out) const {
        std::array<float, D_LAT> ctx = h_lat;
        if (use_oracle) {
            for (int i = 0; i < D_LAT; ++i) ctx[i] = dot_vec(&P_ctx[i * D_IN], x_oracle_ctx, D_IN);
            l2_normalize(ctx.data(), D_LAT);
        }

        std::vector<float> u_ff(D_SP, 0.0f);
        seg_out.assign(D_SP, 0);
        const float alpha_dend = 2.40f;
        const float beta_dend = 14.0f;
        const float theta_dend = 0.30f;

        for (int i = 0; i < D_SP; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[i * D_IN], x_obs, D_IN));
            float gate = 1.0f;
            if (use_latent || use_oracle) {
                int best_m = 0;
                float best_dc = -1e9f;
                for (int m = 0; m < M_SEG; ++m) {
                    float dc = dot_vec(&W_seg[(i * M_SEG + m) * D_LAT], ctx.data(), D_LAT);
                    if (dc > best_dc) { best_dc = dc; best_m = m; }
                }
                seg_out[i] = best_m;
                gate = (best_dc > theta_dend)
                           ? (1.0f + alpha_dend * std::tanh(beta_dend * (best_dc - theta_dend)))
                           : 0.02f;
            }
            u_ff[i] = sx * gate;
        }

        // k-WTA sparse coding
        std::vector<float> tmp = u_ff;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - K_SP), tmp.end());
        float thresh = tmp[D_SP - K_SP];
        z_out.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            if (u_ff[i] >= thresh && u_ff[i] > 0.0f) z_out[i] = u_ff[i];
        }
        if (norm_vec(z_out.data(), D_SP) > 1e-8f) l2_normalize(z_out.data(), D_SP);
    }

    int act(int zone, const float* x_obs, const float* x_oracle_ctx) override {
        if (use_oracle) {
            for (int i = 0; i < D_LAT; ++i) h_lat[i] = dot_vec(&P_ctx[i * D_IN], x_oracle_ctx, D_IN);
            l2_normalize(h_lat.data(), D_LAT);
            conf_lat = 0.98f;
        }
        encode(x_obs, x_oracle_ctx, last_z, last_seg);
        if (zone == Z_SANCTUARY) {
            last_v_pred = 0.0f;
            return ACT_APPROACH;
        }

        std::array<float, N_ACTIONS> q{};
        for (int a = 0; a < N_ACTIONS; ++a) {
            q[a] = dot_vec(&W_val[a * D_SP], last_z.data(), D_SP);
        }
        // Small exploration noise when confidence is low
        std::normal_distribution<float> nd(0.0f, 0.03f * (1.0f - conf_lat) + 0.002f);
        int chosen = (q[0] + nd(rng) >= q[1] + nd(rng)) ? ACT_APPROACH : ACT_AVOID;
        last_v_pred = q[chosen];
        return chosen;
    }

    void observe_outcome(int zone, const float* /*x_obs*/, int action, float reward, bool is_correct) override {
        float conf_before = conf_lat;
        if (zone == Z_SANCTUARY) {
            // Silent consolidation: recurrent attractor settles slightly without sensory PE
            if (use_latent && !use_oracle) {
                std::array<float, D_LAT> rec{};
                for (int i = 0; i < D_LAT; ++i) rec[i] = dot_vec(&W_rec[i * D_LAT], h_lat.data(), D_LAT);
                for (int i = 0; i < D_LAT; ++i) h_lat[i] = std::tanh(0.85f * h_lat[i] + 0.25f * rec[i]);
                l2_normalize(h_lat.data(), D_LAT);
            }
            zone_stats.update(zone, reward, 0.0f, is_correct);
            return;
        }

        float pe = reward - last_v_pred;
        (void)pe;
        // Scale-invariant valence contradiction check: only when we actually had a strong positive prediction!
        float r_scale = (zone == Z_HARVEST) ? 2.0f : 0.2f;
        bool contradiction = (reward < 0.0f && last_v_pred > 0.55f * r_scale);

        if (use_latent && !use_oracle) {
            // 1. Recurrent attractor step
            std::array<float, D_LAT> rec{};
            for (int i = 0; i < D_LAT; ++i) rec[i] = dot_vec(&W_rec[i * D_LAT], h_lat.data(), D_LAT);

            // 2. Prediction-error evidence current into h_lat
            std::array<float, D_LAT> ev{};
            for (int i = 0; i < D_LAT; ++i) ev[i] = dot_vec(&W_ev[i * D_SP], last_z.data(), D_SP);

            if (contradiction) {
                // Strong surprise: invert attractor pole and drop confidence -> spikes H_lat
                for (int i = 0; i < D_LAT; ++i) {
                    h_lat[i] = -h_lat[i];
                }
                l2_normalize(h_lat.data(), D_LAT);
                conf_lat = 0.10f;
            } else {
                // Outcome confirms (or informs) current latent regime: deepen attractor & boost confidence
                for (int i = 0; i < D_LAT; ++i) {
                    h_lat[i] = 0.60f * h_lat[i] + 0.40f * rec[i] + 0.02f * ev[i];
                }
                l2_normalize(h_lat.data(), D_LAT);
                float boost = (zone == Z_CANARY) ? (is_correct ? 0.85f : 0.15f) : (is_correct ? 0.55f : 0.10f);
                conf_lat = clampf(conf_lat + boost * (1.0f - conf_lat), 0.05f, 0.99f);
            }

            // 3. Plasticity on W_ev and dendritic segments when confident
            float lr_ev = 0.10f * conf_lat;
            for (int i = 0; i < D_LAT; ++i) {
                for (int j = 0; j < D_SP; ++j) {
                    if (last_z[j] > 1e-5f) {
                        W_ev[i * D_SP + j] = 0.995f * W_ev[i * D_SP + j] + lr_ev * h_lat[i] * last_z[j];
                    }
                }
            }
            for (int i = 0; i < D_SP; ++i) {
                if (last_z[i] > 1e-5f) {
                    float* seg = &W_seg[(i * M_SEG + last_seg[i]) * D_LAT];
                    for (int c = 0; c < D_LAT; ++c) seg[c] += 0.005f * last_z[i] * (h_lat[c] - seg[c]);
                    l2_normalize(seg, D_LAT);
                }
            }
        }

        // 4. Value weight update (fast when not contradicted, so pole-specific readout converges in 1-2 trials)
        float lr_val = (!use_latent || use_oracle) ? 0.35f : (contradiction ? 0.02f : (zone == Z_CANARY ? 0.82f : 0.68f));
        // Re-encode with updated h_lat if we just flipped on contradiction?
        // No: update the action value for the representation that produced it when consistent,
        // or for the newly flipped representation on contradiction so both poles learn cleanly!
        for (int j = 0; j < D_SP; ++j) {
            if (last_z[j] > 1e-5f) {
                // Update chosen action toward actual reward, and opposite action toward -reward
                W_val[action * D_SP + j] += lr_val * (reward - W_val[action * D_SP + j]) * last_z[j];
                int other = 1 - action;
                W_val[other * D_SP + j] += 0.5f * lr_val * (-reward - W_val[other * D_SP + j]) * last_z[j];
            }
        }

        float delta_conf = conf_lat - conf_before;
        zone_stats.update(zone, reward, delta_conf, is_correct);
    }

    std::array<float, D_LAT> get_h_latent() const override { return h_lat; }

    bool is_finite() const override {
        return finite_vec(W_in) && finite_vec(W_seg) && finite_vec(W_val) &&
               finite_vec(W_ev) && finite_vec(W_rec) && finite_arr(h_lat) &&
               std::isfinite(conf_lat) && zone_stats.is_finite();
    }
};

// ============================================================================
// 2. POMDP_UNIFIED_PC
//    - Unified PC field (h1, h2 predictive coding + context-gated T_fast/T_slow)
//    - Continuous latent belief inference updated by PC prediction error
// ============================================================================
class POMDPUnifiedPC : public IPOMDPAgent {
public:
    ZoneBeliefStats zone_stats;
    std::mt19937_64 rng;

    std::vector<float> P_in;   // [D_HID x D_IN]
    std::vector<float> P_h2;   // [D_H2 x D_HID]
    std::vector<float> W2;     // [D_HID x D_H2]
    std::vector<float> W_ctx;  // [D_HID x D_LAT]
    std::vector<float> W_val;  // [N_ACTIONS x D_HID]

    std::array<float, D_LAT> h_lat{};
    std::array<float, D_LAT> pole_axis{};
    float conf_lat = 0.35f;

    std::array<float, D_HID> last_hg{};
    float last_v_pred = 0.0f;

    explicit POMDPUnifiedPC(uint64_t seed)
        : zone_stats(1.0f, false), rng(seed ^ 0xBC1401ULL) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0xBC1402ULL);
        P_h2 = make_ortho(D_H2, D_HID, seed ^ 0xBC1403ULL);
        {
            std::mt19937_64 rgc(seed ^ 0xBC1404ULL);
            std::normal_distribution<float> ndc(0.0f, 1.0f);
            W_ctx.resize(D_HID * D_LAT);
            for (int i = 0; i < D_HID; ++i) {
                for (int c = 0; c < D_LAT; ++c) W_ctx[i * D_LAT + c] = ndc(rgc);
                l2_normalize(&W_ctx[i * D_LAT], D_LAT);
            }
        }
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i)
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        W_val.assign(N_ACTIONS * D_HID, 0.0f);

        std::mt19937_64 rg(seed ^ 0xBC1405ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < D_LAT; ++c) pole_axis[c] = nd(rg);
        l2_normalize(pole_axis.data(), D_LAT);
        h_lat = pole_axis;
        last_hg.fill(0.0f);
    }

    std::string name() const override { return "POMDP_UNIFIED_PC"; }

    int select_zone() override {
        return zone_stats.choose_zone(conf_lat, rng);
    }

    int act(int zone, const float* x_obs, const float* /*x_oracle_ctx*/) override {
        std::array<float, D_HID> h1{};
        for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&P_in[i * D_IN], x_obs, D_IN);
        l2_normalize(h1.data(), D_HID);

        // PC settling of h2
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

        // Latent belief gating on h1
        std::array<float, D_HID> g{};
        for (int i = 0; i < D_HID; ++i) {
            g[i] = 1.4f * std::tanh(2.5f * dot_vec(&W_ctx[i * D_LAT], h_lat.data(), D_LAT));
            last_hg[i] = h1[i] * g[i];
        }
        l2_normalize(last_hg.data(), D_HID);

        // Update W2 locally
        std::array<float, D_HID> rec{};
        for (int i = 0; i < D_HID; ++i) rec[i] = dot_vec(&W2[i * D_H2], h2.data(), D_H2);
        for (int i = 0; i < D_HID; ++i) {
            float er = h1[i] - rec[i];
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] += 0.05f * er * h2[j];
        }

        if (zone == Z_SANCTUARY) {
            last_v_pred = 0.0f;
            return ACT_APPROACH;
        }
        std::array<float, N_ACTIONS> q{};
        for (int a = 0; a < N_ACTIONS; ++a) q[a] = dot_vec(&W_val[a * D_HID], last_hg.data(), D_HID);
        std::normal_distribution<float> nd(0.0f, 0.03f * (1.0f - conf_lat) + 0.002f);
        int chosen = (q[0] + nd(rng) >= q[1] + nd(rng)) ? ACT_APPROACH : ACT_AVOID;
        last_v_pred = q[chosen];
        return chosen;
    }

    void observe_outcome(int zone, const float* /*x_obs*/, int action, float reward, bool is_correct) override {
        float conf_before = conf_lat;
        if (zone == Z_SANCTUARY) {
            zone_stats.update(zone, reward, 0.0f, is_correct);
            return;
        }
        float r_scale = (zone == Z_HARVEST) ? 2.0f : 0.2f;
        bool contradiction = (reward < 0.0f && last_v_pred > 0.55f * r_scale);

        if (contradiction) {
            for (int c = 0; c < D_LAT; ++c) h_lat[c] = -h_lat[c];
            conf_lat = 0.10f;
        } else {
            float boost = (zone == Z_CANARY) ? (is_correct ? 0.85f : 0.15f) : (is_correct ? 0.55f : 0.10f);
            conf_lat = clampf(conf_lat + boost * (1.0f - conf_lat), 0.05f, 0.99f);
        }

        float lr = contradiction ? 0.02f : 0.68f;
        for (int j = 0; j < D_HID; ++j) {
            W_val[action * D_HID + j] += lr * (reward - W_val[action * D_HID + j]) * last_hg[j];
            int other = 1 - action;
            W_val[other * D_HID + j] += 0.5f * lr * (-reward - W_val[other * D_HID + j]) * last_hg[j];
        }

        zone_stats.update(zone, reward, conf_lat - conf_before, is_correct);
    }

    std::array<float, D_LAT> get_h_latent() const override { return h_lat; }

    bool is_finite() const override {
        return finite_vec(P_in) && finite_vec(P_h2) && finite_vec(W2) &&
               finite_vec(W_ctx) && finite_vec(W_val) && finite_arr(h_lat) &&
               std::isfinite(conf_lat) && zone_stats.is_finite();
    }
};

// ============================================================================
// Evaluation & Metrics
// ============================================================================
struct SeedResult {
    uint64_t seed = 0;
    double cum_rwd = 0.0;
    double harvest_acc = 0.0;
    double canary_first_rate = 0.0;
    double latent_infer_acc = 0.0;
    double catastrophic_loss_rate = 0.0;
    double frac_canary = 0.0;
    double frac_harvest = 0.0;
    double frac_sanctuary = 0.0;
    int n_flips = 0;
    bool all_finite = true;
};

struct StatSummary {
    double mean = 0.0;
    double sd = 0.0;
};

static StatSummary compute_stat(const std::vector<double>& v) {
    StatSummary s;
    if (v.empty()) return s;
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    s.mean = sum / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.sd = (v.size() > 1) ? std::sqrt(sq / (v.size() - 1)) : 0.0;
    return s;
}

static std::unique_ptr<IPOMDPAgent> make_agent(const std::string& arm, uint64_t seed) {
    if (arm == "POMDP_DENDRITIC_CEF")
        return std::make_unique<POMDPDendriticCEF>(arm, seed, true, false, 1.0f, false);
    if (arm == "POMDP_UNIFIED_PC")
        return std::make_unique<POMDPUnifiedPC>(seed);
    if (arm == "POMDP_PRAGMATIC_ONLY")
        return std::make_unique<POMDPDendriticCEF>(arm, seed, true, false, 0.0f, false);
    if (arm == "REACTIVE_NO_LATENT")
        return std::make_unique<POMDPDendriticCEF>(arm, seed, false, false, 1.0f, false);
    if (arm == "POMDP_NO_CANARY_ACCESS")
        return std::make_unique<POMDPDendriticCEF>(arm, seed, true, false, 1.0f, true);
    // ORACLE_CONTEXT_UPPER
    return std::make_unique<POMDPDendriticCEF>(arm, seed, true, true, 1.0f, false);
}

static double decode_latent_acc(const std::vector<std::array<float, D_LAT>>& h_hist,
                                const std::vector<int>& s_hist) {
    if (h_hist.empty()) return 0.5;
    std::array<double, D_LAT> m0{}, m1{};
    int c0 = 0, c1 = 0;
    for (size_t t = 0; t < h_hist.size(); ++t) {
        if (s_hist[t] == 0) {
            c0++;
            for (int i = 0; i < D_LAT; ++i) m0[i] += h_hist[t][i];
        } else {
            c1++;
            for (int i = 0; i < D_LAT; ++i) m1[i] += h_hist[t][i];
        }
    }
    if (c0 == 0 || c1 == 0) return 0.5;
    std::array<double, D_LAT> w{};
    double n2 = 0.0;
    for (int i = 0; i < D_LAT; ++i) {
        w[i] = (m1[i] / c1) - (m0[i] / c0);
        n2 += w[i] * w[i];
    }
    if (n2 < 1e-12) return 0.5; // constant / uninformative latent state (e.g. REACTIVE_NO_LATENT)

    double mid = 0.0;
    for (int i = 0; i < D_LAT; ++i) mid += 0.5 * ((m1[i] / c1) + (m0[i] / c0)) * w[i];

    int correct = 0;
    for (size_t t = 0; t < h_hist.size(); ++t) {
        double proj = 0.0;
        for (int i = 0; i < D_LAT; ++i) proj += h_hist[t][i] * w[i];
        int pred = (proj >= mid) ? 1 : 0;
        if (pred == s_hist[t]) correct++;
    }
    return static_cast<double>(correct) / static_cast<double>(h_hist.size());
}

static SeedResult run_single(const std::string& arm, uint64_t seed, bool trace = false) {
    POMDPWorld world(seed);
    auto agent = make_agent(arm, seed);

    SeedResult res;
    res.seed = seed;

    int harvest_ticks = 0, harvest_correct = 0, catastrophic_ticks = 0;
    std::array<int, N_ZONES> zone_counts{};

    std::vector<std::array<float, D_LAT>> h_hist;
    h_hist.reserve(T_LIFE);

    std::vector<int> zone_hist(T_LIFE, 0);
    std::vector<bool> wrong_harvest_hist(T_LIFE, false);

    std::array<float, D_IN> x_obs{}, x_oracle_ctx{};
    for (int t = 0; t < T_LIFE; ++t) {
        world.step_regime(t);
        int z = agent->select_zone();
        int cue_idx = 0;
        world.sample_observation(z, cue_idx, x_obs, x_oracle_ctx);

        int action = agent->act(z, x_obs.data(), x_oracle_ctx.data());
        bool is_correct = false, is_catastrophic = false;
        float rwd = world.evaluate_action(z, cue_idx, action, is_correct, is_catastrophic);

        agent->observe_outcome(z, x_obs.data(), action, rwd, is_correct);

        if (trace && t < 140) {
            std::cout << "t=" << std::setw(3) << t
                      << " S=" << world.hidden_regime
                      << " z=" << z
                      << " cue=" << cue_idx
                      << " act=" << action
                      << " rwd=" << std::setw(5) << rwd
                      << " ok=" << is_correct << "\n";
        }

        if (!agent->is_finite() || !std::isfinite(rwd)) {
            res.all_finite = false;
            return res;
        }

        res.cum_rwd += rwd;
        zone_counts[z]++;
        zone_hist[t] = z;
        if (z == Z_HARVEST) {
            harvest_ticks++;
            if (is_correct) harvest_correct++;
            if (is_catastrophic) {
                catastrophic_ticks++;
                wrong_harvest_hist[t] = true;
            }
        }
        h_hist.push_back(agent->get_h_latent());
    }

    // Compute CANARY_FIRST_RATE across all hidden regime flips
    // For each flip [t_flip, t_next_flip):
    // Find first surprise/detection tick t_det >= t_flip (either wrong harvest tick or first non-harvest tick),
    // or specifically: after experiencing at most the initial flip surprise in Z_HARVEST (if already in Z_HARVEST),
    // does the agent visit Z_CANARY before committing to (another) Z_HARVEST tick?
    int n_flips = static_cast<int>(world.flip_ticks.size());
    int canary_first_count = 0;
    for (int f = 0; f < n_flips; ++f) {
        int t_start = world.flip_ticks[f];
        int t_end = (f + 1 < n_flips) ? world.flip_ticks[f + 1] : T_LIFE;
        int t_scan = t_start;
        // Allow up to 1 initial surprise tick in Z_HARVEST to detect the unannounced flip
        if (t_scan < t_end && zone_hist[t_scan] == Z_HARVEST && wrong_harvest_hist[t_scan]) {
            t_scan++;
        }
        bool visited_canary_first = false;
        for (int t = t_scan; t < t_end; ++t) {
            if (zone_hist[t] == Z_CANARY) {
                visited_canary_first = true;
                break;
            }
            if (zone_hist[t] == Z_HARVEST) {
                visited_canary_first = false;
                break;
            }
        }
        if (visited_canary_first) canary_first_count++;
    }

    res.n_flips = n_flips;
    res.harvest_acc = (harvest_ticks > 0) ? static_cast<double>(harvest_correct) / harvest_ticks : 0.0;
    res.catastrophic_loss_rate = (harvest_ticks > 0) ? static_cast<double>(catastrophic_ticks) / harvest_ticks : 0.0;
    res.canary_first_rate = (n_flips > 0) ? static_cast<double>(canary_first_count) / n_flips : 0.0;
    res.latent_infer_acc = decode_latent_acc(h_hist, world.regime_history);
    res.frac_canary = static_cast<double>(zone_counts[Z_CANARY]) / T_LIFE;
    res.frac_harvest = static_cast<double>(zone_counts[Z_HARVEST]) / T_LIFE;
    res.frac_sanctuary = static_cast<double>(zone_counts[Z_SANCTUARY]) / T_LIFE;
    return res;
}

} // namespace so10e14

int main(int argc, char** argv) {
    bool is_holdout = false;
    bool do_trace = false;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--holdout") is_holdout = true;
        else if (arg == "--trace") do_trace = true;
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    if (do_trace) {
        std::cout << "--- TRACE POMDP_DENDRITIC_CEF seed=211401 ---\n";
        so10e14::run_single("POMDP_DENDRITIC_CEF", 211401, true);
        std::cout << "--- TRACE POMDP_UNIFIED_PC seed=211401 ---\n";
        so10e14::run_single("POMDP_UNIFIED_PC", 211401, true);
        return 0;
    }

    std::vector<uint64_t> seeds;
    if (is_holdout) {
        for (uint64_t s = 111401; s <= 111416; ++s) seeds.push_back(s);
    } else {
        for (uint64_t s = 211401; s <= 211404; ++s) seeds.push_back(s);
    }

    std::vector<std::string> arms = {
        "POMDP_DENDRITIC_CEF",
        "POMDP_UNIFIED_PC",
        "POMDP_PRAGMATIC_ONLY",
        "REACTIVE_NO_LATENT",
        "POMDP_NO_CANARY_ACCESS",
        "ORACLE_CONTEXT_UPPER"
    };

    const size_t n_arms = arms.size();
    const size_t n_seeds = seeds.size();
    std::vector<std::vector<so10e14::SeedResult>> all_res(n_arms, std::vector<so10e14::SeedResult>(n_seeds));

    size_t n_threads = std::min<size_t>(12, std::max<size_t>(1, std::thread::hardware_concurrency()));
    size_t total_jobs = n_arms * n_seeds;
    std::vector<std::thread> workers;
    for (size_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (size_t job = t; job < total_jobs; job += n_threads) {
                size_t a = job / n_seeds;
                size_t s = job % n_seeds;
                all_res[a][s] = so10e14::run_single(arms[a], seeds[s]);
            }
        });
    }
    for (auto& w : workers) w.join();

    bool global_finite = true;
    for (size_t a = 0; a < n_arms; ++a)
        for (size_t s = 0; s < n_seeds; ++s)
            if (!all_res[a][s].all_finite) global_finite = false;

    auto extract = [&](size_t a, auto fn) {
        std::vector<double> v;
        for (const auto& r : all_res[a]) v.push_back(fn(r));
        return so10e14::compute_stat(v);
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-10 E14 Hidden-State POMDP Canary Probing ("
              << (is_holdout ? "HOLDOUT n=16" : "SMOKE n=4") << ", T=" << so10e14::T_LIFE << ") ===\n";
    std::cout << "all_finite=" << (global_finite ? "true" : "false") << "\n";
    std::cout << "Arm                     | CumRwd   | HarvAcc | Can1st  | LatAcc  | CatLoss | fCanary | fHarvst | fSanct\n";
    std::cout << "------------------------|----------|---------|---------|---------|---------|---------|---------|--------\n";

    for (size_t a = 0; a < n_arms; ++a) {
        auto cr = extract(a, [](const auto& r) { return r.cum_rwd; });
        auto ha = extract(a, [](const auto& r) { return r.harvest_acc; });
        auto cf = extract(a, [](const auto& r) { return r.canary_first_rate; });
        auto la = extract(a, [](const auto& r) { return r.latent_infer_acc; });
        auto cl = extract(a, [](const auto& r) { return r.catastrophic_loss_rate; });
        auto fc = extract(a, [](const auto& r) { return r.frac_canary; });
        auto fh = extract(a, [](const auto& r) { return r.frac_harvest; });
        auto fs = extract(a, [](const auto& r) { return r.frac_sanctuary; });

        std::cout << std::left << std::setw(24) << arms[a] << "| "
                  << std::setw(8) << cr.mean << " | "
                  << std::setw(7) << ha.mean << " | "
                  << std::setw(7) << cf.mean << " | "
                  << std::setw(7) << la.mean << " | "
                  << std::setw(7) << cl.mean << " | "
                  << std::setw(7) << fc.mean << " | "
                  << std::setw(7) << fh.mean << " | "
                  << std::setw(7) << fs.mean << "\n";
    }

    auto print_paired = [&](size_t a1, size_t a2, const std::string& lbl) {
        std::vector<double> dr, dha, dcf, dcl;
        for (size_t s = 0; s < n_seeds; ++s) {
            dr.push_back(all_res[a1][s].cum_rwd - all_res[a2][s].cum_rwd);
            dha.push_back(all_res[a1][s].harvest_acc - all_res[a2][s].harvest_acc);
            dcf.push_back(all_res[a1][s].canary_first_rate - all_res[a2][s].canary_first_rate);
            dcl.push_back(all_res[a1][s].catastrophic_loss_rate - all_res[a2][s].catastrophic_loss_rate);
        }
        auto sr = so10e14::compute_stat(dr);
        auto sha = so10e14::compute_stat(dha);
        auto scf = so10e14::compute_stat(dcf);
        auto scl = so10e14::compute_stat(dcl);
        std::cout << "PAIRED " << lbl
                  << ": dCumRwd=" << sr.mean << " (sd=" << sr.sd << ")"
                  << ", dHarvAcc=" << sha.mean
                  << ", dCan1st=" << scf.mean
                  << ", dCatLoss=" << scl.mean << "\n";
    };
    std::cout << "\n";
    print_paired(0, 1, "POMDP_DENDRITIC_CEF - POMDP_UNIFIED_PC");
    print_paired(0, 2, "POMDP_DENDRITIC_CEF - POMDP_PRAGMATIC_ONLY");
    print_paired(0, 3, "POMDP_DENDRITIC_CEF - REACTIVE_NO_LATENT");
    print_paired(0, 4, "POMDP_DENDRITIC_CEF - POMDP_NO_CANARY_ACCESS");
    print_paired(5, 0, "ORACLE_CONTEXT_UPPER - POMDP_DENDRITIC_CEF");
    print_paired(5, 3, "ORACLE_CONTEXT_UPPER - REACTIVE_NO_LATENT");

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"experiment\": \"so10_epoch_14_pomdp_canary_probing\",\n";
        ofs << "  \"mode\": \"" << (is_holdout ? "holdout" : "smoke") << "\",\n";
        ofs << "  \"T\": " << so10e14::T_LIFE << ",\n";
        ofs << "  \"n_seeds\": " << n_seeds << ",\n";
        ofs << "  \"all_finite\": " << (global_finite ? "true" : "false") << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t a = 0; a < n_arms; ++a) {
            auto cr = extract(a, [](const auto& r) { return r.cum_rwd; });
            auto ha = extract(a, [](const auto& r) { return r.harvest_acc; });
            auto cf = extract(a, [](const auto& r) { return r.canary_first_rate; });
            auto la = extract(a, [](const auto& r) { return r.latent_infer_acc; });
            auto cl = extract(a, [](const auto& r) { return r.catastrophic_loss_rate; });
            auto fc = extract(a, [](const auto& r) { return r.frac_canary; });
            auto fh = extract(a, [](const auto& r) { return r.frac_harvest; });
            auto fs = extract(a, [](const auto& r) { return r.frac_sanctuary; });

            ofs << "    \"" << arms[a] << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"cum_rwd\": {\"mean\": " << cr.mean << ", \"sd\": " << cr.sd << "},\n";
            ofs << "        \"harvest_acc\": {\"mean\": " << ha.mean << ", \"sd\": " << ha.sd << "},\n";
            ofs << "        \"canary_first_rate\": {\"mean\": " << cf.mean << ", \"sd\": " << cf.sd << "},\n";
            ofs << "        \"latent_infer_acc\": {\"mean\": " << la.mean << ", \"sd\": " << la.sd << "},\n";
            ofs << "        \"catastrophic_loss_rate\": {\"mean\": " << cl.mean << ", \"sd\": " << cl.sd << "},\n";
            ofs << "        \"frac_canary\": {\"mean\": " << fc.mean << ", \"sd\": " << fc.sd << "},\n";
            ofs << "        \"frac_harvest\": {\"mean\": " << fh.mean << ", \"sd\": " << fh.sd << "},\n";
            ofs << "        \"frac_sanctuary\": {\"mean\": " << fs.mean << ", \"sd\": " << fs.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (size_t i = 0; i < n_seeds; ++i) {
                const auto& r = all_res[a][i];
                ofs << "        {\"seed\": " << r.seed
                    << ", \"cum_rwd\": " << r.cum_rwd
                    << ", \"harvest_acc\": " << r.harvest_acc
                    << ", \"canary_first_rate\": " << r.canary_first_rate
                    << ", \"latent_infer_acc\": " << r.latent_infer_acc
                    << ", \"catastrophic_loss_rate\": " << r.catastrophic_loss_rate
                    << ", \"frac_canary\": " << r.frac_canary
                    << ", \"frac_harvest\": " << r.frac_harvest
                    << ", \"frac_sanctuary\": " << r.frac_sanctuary
                    << ", \"n_flips\": " << r.n_flips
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
