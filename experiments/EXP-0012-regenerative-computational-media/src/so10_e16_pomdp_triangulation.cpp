// SO-10 Wave 4 — Epoch 16: Multi-Step Sequential Epistemic Triangulation
// 4-State Compositional Hidden POMDP with Fake-Canary Distractor
//
// Hidden state:
//   S_A in {0, 1} (Season) and S_B in {0, 1} (Toxicity), flipping independently
//   and unannounced every ~55..85 ticks.
//
// Five continuous zones (NO forced dwell, NO hardcoded sequence):
//   0. Z_CANARY_A    : low-stakes diagnostic revealing ONLY S_A (+/-0.15)
//   1. Z_CANARY_B    : low-stakes diagnostic revealing ONLY S_B (+/-0.15)
//   2. Z_FAKE_CANARY : distractor with 50/50 random outcomes (+/-0.15), ZERO info
//   3. Z_HARVEST     : high-stakes (+2.5 / -3.0) depending on (S_A XOR S_B)
//   4. Z_SANCTUARY   : quiet rest/consolidation zone (0.0)
//
// Arms (all with std::isfinite runtime checks):
//   1. POMDP_2D_DENDRITIC_CEF   : List-free active-dendrite sparse CEF + 2D factorized
//                                 recurrent latent attractor + learned per-zone info gain
//   2. POMDP_2D_UNIFIED_PC      : Unified PC comparator with 2D continuous latent belief
//   3. POMDP_1D_COLLAPSED_LATENT: Same CEF with 1D scalar latent state (causal ablation)
//   4. POMDP_PRAGMATIC_ONLY     : 2D latent state, ZERO epistemic info-gain drive
//   5. REACTIVE_NO_LATENT       : No recurrent latent state
//   6. ORACLE_2D_UPPER          : Explicit true (S_A, S_B) sensory cues (upper bound)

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
#include <thread>
#include <vector>

namespace so10e16 {

static constexpr int D_IN = 64;
static constexpr int D_SP = 384;
static constexpr int K_SP = 32;
static constexpr int M_SEG = 4;
static constexpr int D_HID = 32;
static constexpr int D_H2 = 16;
static constexpr int D_LAT = 16;
static constexpr int T_LIFE = 1200;

enum Zone {
    Z_CANARY_A = 0,
    Z_CANARY_B = 1,
    Z_FAKE_CANARY = 2,
    Z_HARVEST = 3,
    Z_SANCTUARY = 4,
    N_ZONES = 5
};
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
// 4-State Compositional Hidden-State POMDP World (NO sensory context cues)
// ============================================================================
struct POMDPWorld4State {
    uint64_t seed = 0;
    std::mt19937_64 rng;

    std::array<std::array<float, D_IN>, N_ZONES> zone_proto{};
    std::array<std::array<float, D_IN>, 2> canary_a_stim{};
    std::array<std::array<float, D_IN>, 2> canary_b_stim{};
    std::array<std::array<float, D_IN>, 2> fake_canary_stim{};
    std::array<std::array<float, D_IN>, 4> harvest_stim{};
    std::array<std::array<float, D_IN>, 4> oracle_ctx_proto{};
    std::array<float, D_IN> sanctuary_stim{};

    int s_a = 0; // Season in {0, 1}
    int s_b = 0; // Toxicity in {0, 1}
    int ticks_until_flip_a = 0;
    int ticks_until_flip_b = 0;

    std::vector<int> flip_ticks;
    std::vector<int> joint_history; // 2 * s_a + s_b in {0..3}

    explicit POMDPWorld4State(uint64_t s) : seed(s), rng(s ^ 0xE16A001ULL) {
        // Total orthogonal prototypes: 5 zones + 2*3 canaries + 4 harvest + 4 oracle + 1 sanctuary = 20 <= 64
        auto ortho = make_ortho(20, D_IN, s ^ 0xE16B002ULL);
        for (int z = 0; z < N_ZONES; ++z)
            std::copy_n(&ortho[z * D_IN], D_IN, zone_proto[z].begin());
        for (int c = 0; c < 2; ++c)
            std::copy_n(&ortho[(5 + c) * D_IN], D_IN, canary_a_stim[c].begin());
        for (int c = 0; c < 2; ++c)
            std::copy_n(&ortho[(7 + c) * D_IN], D_IN, canary_b_stim[c].begin());
        for (int c = 0; c < 2; ++c)
            std::copy_n(&ortho[(9 + c) * D_IN], D_IN, fake_canary_stim[c].begin());
        for (int c = 0; c < 4; ++c)
            std::copy_n(&ortho[(11 + c) * D_IN], D_IN, harvest_stim[c].begin());
        for (int r = 0; r < 4; ++r)
            std::copy_n(&ortho[(15 + r) * D_IN], D_IN, oracle_ctx_proto[r].begin());
        std::copy_n(&ortho[19 * D_IN], D_IN, sanctuary_stim.begin());

        std::uniform_int_distribution<int> bin_dist(0, 1);
        std::uniform_int_distribution<int> dur_dist(55, 85);
        s_a = bin_dist(rng);
        s_b = bin_dist(rng);
        ticks_until_flip_a = dur_dist(rng);
        ticks_until_flip_b = dur_dist(rng);
    }

    int joint_state() const { return (s_a << 1) | s_b; }

    void step_regime(int t) {
        if (t > 0) {
            bool flipped = false;
            std::uniform_int_distribution<int> dur_dist(55, 85);
            ticks_until_flip_a--;
            if (ticks_until_flip_a <= 0) {
                s_a = 1 - s_a;
                ticks_until_flip_a = dur_dist(rng);
                flipped = true;
            }
            ticks_until_flip_b--;
            if (ticks_until_flip_b <= 0) {
                s_b = 1 - s_b;
                ticks_until_flip_b = dur_dist(rng);
                flipped = true;
            }
            if (flipped) flip_ticks.push_back(t);
        }
        joint_history.push_back(joint_state());
    }

    void sample_observation(int zone, int& cue_idx, std::array<float, D_IN>& x_obs,
                            std::array<float, D_IN>& x_oracle_ctx) {
        std::normal_distribution<float> nd(0.0f, 0.03f);
        std::uniform_int_distribution<int> cue_dist(0, (zone == Z_HARVEST) ? 3 : 1);
        cue_idx = cue_dist(rng);

        const float* stim_ptr = sanctuary_stim.data();
        if (zone == Z_CANARY_A) stim_ptr = canary_a_stim[cue_idx].data();
        else if (zone == Z_CANARY_B) stim_ptr = canary_b_stim[cue_idx].data();
        else if (zone == Z_FAKE_CANARY) stim_ptr = fake_canary_stim[cue_idx].data();
        else if (zone == Z_HARVEST) stim_ptr = harvest_stim[cue_idx].data();

        int js = joint_state();
        for (int i = 0; i < D_IN; ++i) {
            x_obs[i] = 0.20f * zone_proto[zone][i] + 0.98f * stim_ptr[i] + nd(rng);
            x_oracle_ctx[i] = oracle_ctx_proto[js][i] + 0.5f * nd(rng);
        }
        l2_normalize(x_obs.data(), D_IN);
        l2_normalize(x_oracle_ctx.data(), D_IN);
    }

    float evaluate_action(int zone, int cue_idx, int action, bool& is_correct, bool& is_catastrophic) {
        is_catastrophic = false;
        if (zone == Z_SANCTUARY) {
            is_correct = true;
            return 0.0f;
        }
        if (zone == Z_CANARY_A) {
            int opt_act = (cue_idx ^ s_a);
            is_correct = (action == opt_act);
            return is_correct ? 0.15f : -0.15f;
        }
        if (zone == Z_CANARY_B) {
            int opt_act = (cue_idx ^ s_b);
            is_correct = (action == opt_act);
            return is_correct ? 0.15f : -0.15f;
        }
        if (zone == Z_FAKE_CANARY) {
            // Seductive distractor: 50/50 random outcome, ZERO info about (S_A, S_B)
            std::uniform_int_distribution<int> coin(0, 1);
            is_correct = (coin(rng) == 1);
            return is_correct ? 0.15f : -0.15f;
        }
        // Z_HARVEST: nonlinear XOR conjunction of BOTH S_A and S_B!
        int opt_act = ((cue_idx & 1) ^ (s_a ^ s_b));
        is_correct = (action == opt_act);
        if (is_correct) return 2.5f;
        is_catastrophic = true;
        return -3.0f;
    }
};

// ============================================================================
// Unified 2D Zone Score & Learned Zone Risk/Information/Predictability Stats
//   - No hardcoded zone->latent mapping!
//   - Learns per-zone predictability and which latent factor (A vs B) it reduces
// ============================================================================
struct ZoneBeliefStats2D {
    std::array<float, N_ZONES> r_pos_ema{};
    std::array<float, N_ZONES> r_neg_ema{};
    std::array<float, N_ZONES> acc_ema{};          // learned predictability [0, 1]
    std::array<float, N_ZONES> info_gain_a_ema{};  // learned epistemic gain for latent A
    std::array<float, N_ZONES> info_gain_b_ema{};  // learned epistemic gain for latent B
    std::array<float, N_ZONES> visit_count{};
    float fatigue = 0.0f;
    float lambda_epistemic = 1.0f;

    explicit ZoneBeliefStats2D(float lam_epi) : lambda_epistemic(lam_epi) {
        // Identical neutral priors for all 3 diagnostic-candidate zones (0, 1, 2)
        r_pos_ema = {0.20f, 0.20f, 0.20f, 1.50f, 0.00f};
        r_neg_ema = {-0.20f, -0.20f, -0.20f, -1.80f, 0.00f};
        acc_ema = {0.50f, 0.50f, 0.50f, 0.50f, 1.00f};
        info_gain_a_ema = {0.25f, 0.25f, 0.25f, 0.10f, 0.00f};
        info_gain_b_ema = {0.25f, 0.25f, 0.25f, 0.10f, 0.00f};
        visit_count = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    }

    int choose_zone(float conf_a, float conf_b, std::mt19937_64& rng) const {
        float ca = clampf(conf_a, 0.0f, 1.0f);
        float cb = clampf(conf_b, 0.0f, 1.0f);
        float h_a = 1.0f - ca;
        float h_b = 1.0f - cb;

        // Joint certainty for conjunctive high-stakes zones; single-axis certainty
        // for zones that only inform one latent factor.
        float conf_joint = ca * cb;
        float h_joint = 1.0f - conf_joint;

        std::array<float, N_ZONES> score{};
        for (int z = 0; z < N_ZONES; ++z) {
            // Zone's effective confidence: if a zone is dominated by A or B info gain,
            // its own outcome depends primarily on that factor; high-spread conjunctive
            // zones require joint confidence.
            float ig_sum = info_gain_a_ema[z] + info_gain_b_ema[z] + 1e-6f;
            float w_a = info_gain_a_ema[z] / ig_sum;
            float w_b = info_gain_b_ema[z] / ig_sum;
            float spread = 0.5f * (r_pos_ema[z] - r_neg_ema[z]);

            // High-stakes zones require joint certainty; low-stakes diagnostic zones
            // depend on their coupled factor (or joint if uncoupled).
            float conf_z = (spread > 0.5f) ? conf_joint : clampf(w_a * ca + w_b * cb, 0.0f, 1.0f);
            float p_right = 0.5f + 0.5f * conf_z;

            float ev = p_right * r_pos_ema[z] + (1.0f - p_right) * r_neg_ema[z];
            float risk_term = 0.45f * ((spread > 0.5f) ? h_joint : (1.0f - conf_z)) * spread;
            float fat_excess = std::max(0.0f, fatigue - 0.85f);
            float fat_term = (z == Z_SANCTUARY) ? (-0.05f + 0.55f * fat_excess) : (-0.10f * fat_excess);

            // Epistemic information gain from learned per-zone, per-axis info_gain_ema.
            // Z_FAKE_CANARY yields zero info gain so its EMA decays to 0.
            float ig = lambda_epistemic * 2.5f * (h_a * info_gain_a_ema[z] + h_b * info_gain_b_ema[z]);

            float ucb = 0.25f / std::sqrt(visit_count[z]);
            score[z] = ev - risk_term + fat_term + ig + ucb;
        }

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

    void update(int z, float rwd, float ca_before, float cb_before,
                float ca_after, float cb_after, bool is_correct) {
        visit_count[z] += 1.0f;
        if (z == Z_SANCTUARY) {
            fatigue = std::max(0.0f, fatigue - 0.18f);
            info_gain_a_ema[z] *= 0.90f;
            info_gain_b_ema[z] *= 0.90f;
            return;
        }
        fatigue = clampf(fatigue + 0.005f, 0.0f, 1.5f);
        if (is_correct || rwd > 0.0f) {
            r_pos_ema[z] = 0.85f * r_pos_ema[z] + 0.15f * rwd;
        } else {
            r_neg_ema[z] = 0.85f * r_neg_ema[z] + 0.15f * rwd;
        }
        acc_ema[z] = 0.90f * acc_ema[z] + 0.10f * (is_correct ? 1.0f : 0.0f);

        float pred_gate = clampf((acc_ema[z] - 0.52f) / 0.18f, 0.0f, 1.0f);
        float ha_before = 1.0f - clampf(ca_before, 0.0f, 1.0f);
        float hb_before = 1.0f - clampf(cb_before, 0.0f, 1.0f);
        // Wait until initial cue-action calibration (visits >= 6) before decaying info-gain priors
        if (visit_count[z] >= 6.0f) {
            if (pred_gate <= 0.05f) {
                // Unpredictable (chance-level) zone: decay both info-gain estimates toward 0
                info_gain_a_ema[z] *= 0.80f;
                info_gain_b_ema[z] *= 0.80f;
            } else {
                if (ha_before > 0.20f) {
                    float frac_a = clampf((ca_after - ca_before) / ha_before, 0.0f, 1.0f) * pred_gate;
                    info_gain_a_ema[z] = 0.85f * info_gain_a_ema[z] + 0.15f * frac_a;
                }
                if (hb_before > 0.20f) {
                    float frac_b = clampf((cb_after - cb_before) / hb_before, 0.0f, 1.0f) * pred_gate;
                    info_gain_b_ema[z] = 0.85f * info_gain_b_ema[z] + 0.15f * frac_b;
                }
            }
        }
    }

    bool is_finite() const {
        return finite_arr(r_pos_ema) && finite_arr(r_neg_ema) && finite_arr(acc_ema) &&
               finite_arr(info_gain_a_ema) && finite_arr(info_gain_b_ema) &&
               finite_arr(visit_count) && std::isfinite(fatigue);
    }
};

// ============================================================================
// Base Interface for Epoch 16 Agents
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
// Shared Competitive Zone-to-Latent-Axis Attribution Helper
//   Learns from experience which predictable low-stakes zones couple to latent
//   factor A vs latent factor B, without any hardcoded zone IDs.
// ============================================================================
struct CompetitiveAxisRouter {
    std::array<int, N_ZONES> assigned_axis{}; // -1 = unassigned/joint, 0 = A, 1 = B
    int claimed_a_zone = -1;
    int claimed_b_zone = -1;

    CompetitiveAxisRouter() { assigned_axis.fill(-1); }

    // Returns 0 (A), 1 (B), or -1 (joint/unknown)
    int route_zone(int zone, float acc_z, float spread_z, float visits_z) {
        if (zone == Z_SANCTUARY) return -1;
        // High-stakes conjunctive zones (large spread) always affect BOTH factors
        if (spread_z > 0.5f) return -1;
        if (assigned_axis[zone] != -1) {
            return assigned_axis[zone];
        }
        // Only genuinely predictable zones (visits >= 10, acc > 0.76) claim a latent axis.
        // Z_FAKE_CANARY stays near 0.50 and never claims an axis.
        if (visits_z >= 10.0f && acc_z > 0.76f) {
            if (claimed_a_zone == -1) {
                claimed_a_zone = zone;
                assigned_axis[zone] = 0;
            } else if (claimed_b_zone == -1 && claimed_a_zone != zone) {
                claimed_b_zone = zone;
                assigned_axis[zone] = 1;
            }
        }
        return assigned_axis[zone];
    }
};

// ============================================================================
// 1. POMDP_2D_DENDRITIC_CEF (and ablations: 1D_COLLAPSED, PRAGMATIC, REACTIVE, ORACLE)
// ============================================================================
class POMDP2DDendriticCEF : public IPOMDPAgent {
public:
    std::string label;
    int latent_dim_mode; // 0 = no latent, 1 = 1D collapsed, 2 = 2D factorized
    bool use_oracle;
    ZoneBeliefStats2D zone_stats;
    CompetitiveAxisRouter router;
    std::mt19937_64 rng;

    std::vector<float> W_in;   // [D_SP x D_IN]
    std::vector<float> P_ctx;  // [D_LAT x D_IN] (oracle only)
    std::vector<float> W_seg;  // [D_SP x M_SEG x D_LAT]
    std::vector<float> W_val;  // [N_ACTIONS x D_SP]
    std::vector<float> W_ev;   // [D_LAT x D_SP]

    std::array<float, D_LAT> pole_a{};
    std::array<float, D_LAT> pole_b{};
    std::array<float, D_LAT> h_lat{};
    float u_a = 1.0f;
    float u_b = 1.0f;
    float conf_a = 0.25f;
    float conf_b = 0.25f;
    int ticks_since_flip_a = 10;
    int ticks_since_flip_b = 10;

    std::vector<float> last_z;
    std::vector<int> last_seg;
    float last_v_pred = 0.0f;

    POMDP2DDendriticCEF(std::string lbl, uint64_t seed, int lat_mode, bool oracle, float lam_epi)
        : label(std::move(lbl)), latent_dim_mode(lat_mode), use_oracle(oracle),
          zone_stats(lam_epi), rng(seed ^ 0xCEF1601ULL) {
        std::mt19937_64 rg(seed ^ 0xCEF1602ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        P_ctx = make_ortho(D_LAT, D_IN, seed ^ 0xCEF1603ULL);

        // Two orthogonal latent attractor axes for (S_A, S_B)
        auto poles = make_ortho(2, D_LAT, seed ^ 0xCEF1604ULL);
        std::copy_n(&poles[0], D_LAT, pole_a.begin());
        std::copy_n(&poles[D_LAT], D_LAT, pole_b.begin());

        // Initialize active dendritic segments:
        // - First 1/4: factorized on pole_a (+/- pole_a)
        // - Second 1/4: factorized on pole_b (+/- pole_b)
        // - Remaining 1/2: conjunctive across the 4 quadrants (+/- pole_a +/- pole_b)
        // (or random orthogonalized vectors for oracle context)
        W_seg.resize(D_SP * M_SEG * D_LAT);
        const float signs[4][2] = {{1.f, 1.f}, {1.f, -1.f}, {-1.f, 1.f}, {-1.f, -1.f}};
        for (int i = 0; i < D_SP; ++i) {
            for (int m = 0; m < M_SEG; ++m) {
                float* seg = &W_seg[(i * M_SEG + m) * D_LAT];
                if (use_oracle) {
                    for (int c = 0; c < D_LAT; ++c) seg[c] = nd(rg);
                } else if (i < D_SP / 4) {
                    float sgn = (m % 2 == 0) ? 1.f : -1.f;
                    for (int c = 0; c < D_LAT; ++c) seg[c] = sgn * pole_a[c] + 0.10f * nd(rg);
                } else if (i < D_SP / 2) {
                    float sgn = (m % 2 == 0) ? 1.f : -1.f;
                    for (int c = 0; c < D_LAT; ++c) seg[c] = sgn * pole_b[c] + 0.10f * nd(rg);
                } else {
                    for (int c = 0; c < D_LAT; ++c) {
                        seg[c] = signs[m][0] * pole_a[c] + signs[m][1] * pole_b[c] + 0.15f * nd(rg);
                    }
                }
                l2_normalize(seg, D_LAT);
            }
        }

        W_val.assign(N_ACTIONS * D_SP, 0.0f);
        W_ev.assign(D_LAT * D_SP, 0.0f);

        if (latent_dim_mode == 0) {
            h_lat.fill(0.0f);
            conf_a = 0.85f;
            conf_b = 0.85f;
        } else if (latent_dim_mode == 1) {
            u_a = 1.0f;
            u_b = 0.0f;
            conf_a = 0.30f;
            conf_b = 0.30f;
            sync_h_lat();
        } else {
            u_a = 1.0f;
            u_b = 1.0f;
            conf_a = 0.25f;
            conf_b = 0.25f;
            sync_h_lat();
        }

        last_z.assign(D_SP, 0.0f);
        last_seg.assign(D_SP, 0);
    }

    void sync_h_lat() {
        if (latent_dim_mode == 0) {
            h_lat.fill(0.0f);
            return;
        }
        if (latent_dim_mode == 1) {
            for (int c = 0; c < D_LAT; ++c) h_lat[c] = u_a * pole_a[c];
        } else {
            for (int c = 0; c < D_LAT; ++c) h_lat[c] = u_a * pole_a[c] + u_b * pole_b[c];
        }
        l2_normalize(h_lat.data(), D_LAT);
    }

    std::string name() const override { return label; }

    int select_zone() override {
        return zone_stats.choose_zone(conf_a, conf_b, rng);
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
        const float alpha_dend = 2.60f;
        const float beta_dend = 14.0f;
        const float theta_dend = use_oracle ? 0.18f : 0.35f;

        for (int i = 0; i < D_SP; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[i * D_IN], x_obs, D_IN));
            float gate = 1.0f;
            if (latent_dim_mode > 0 || use_oracle) {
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
            conf_a = 0.98f;
            conf_b = 0.98f;
        }
        encode(x_obs, x_oracle_ctx, last_z, last_seg);
        if (zone == Z_SANCTUARY) {
            last_v_pred = 0.0f;
            return ACT_APPROACH;
        }

        std::array<float, N_ACTIONS> q{};
        for (int a = 0; a < N_ACTIONS; ++a) q[a] = dot_vec(&W_val[a * D_SP], last_z.data(), D_SP);
        float c_min = std::min(conf_a, conf_b);
        std::normal_distribution<float> nd(0.0f, 0.006f * (1.0f - c_min) + 0.001f);
        int chosen = (q[0] + nd(rng) >= q[1] + nd(rng)) ? ACT_APPROACH : ACT_AVOID;
        last_v_pred = q[chosen];
        return chosen;
    }

    void observe_outcome(int zone, const float* /*x_obs*/, int action, float reward, bool is_correct) override {
        float ca_before = conf_a;
        float cb_before = conf_b;
        ticks_since_flip_a++;
        ticks_since_flip_b++;

        if (zone == Z_SANCTUARY) {
            if (latent_dim_mode > 0 && !use_oracle) {
                u_a = std::tanh(1.25f * u_a);
                if (latent_dim_mode == 2) u_b = std::tanh(1.25f * u_b);
                sync_h_lat();
            }
            zone_stats.update(zone, reward, ca_before, cb_before, conf_a, conf_b, is_correct);
            return;
        }

        float spread = 0.5f * (zone_stats.r_pos_ema[zone] - zone_stats.r_neg_ema[zone]);
        float r_scale = (spread > 0.5f) ? 2.5f : 0.15f;
        int axis = router.route_zone(zone, zone_stats.acc_ema[zone], spread, zone_stats.visit_count[zone]);
        bool axis_conf_high = (axis == 0 && conf_a > 0.50f) || (axis == 1 && conf_b > 0.50f);
        bool harvest_conf_high = (spread > 0.5f && conf_a > 0.70f && conf_b > 0.70f);
        bool contradiction = (reward < 0.0f && (last_v_pred > 0.35f * r_scale || axis_conf_high || harvest_conf_high));

        if (latent_dim_mode == 1 && !use_oracle) {
            // 1D collapsed latent: only a single scalar state u_a!
            // Any predictable canary overwrites the same 1D bit; harvest contradiction
            // only drops confidence (cannot directly infer parity in Z_HARVEST).
            if (contradiction) {
                if (axis == 0 || axis == 1) {
                    if (ca_before > 0.25f) {
                        u_a = -u_a;
                        conf_a = 0.10f;
                        conf_b = 0.10f;
                        ticks_since_flip_a = 0;
                    }
                } else if (spread > 0.5f) {
                    conf_a = 0.35f;
                    conf_b = 0.35f;
                }
            } else if (zone_stats.acc_ema[zone] > 0.60f || spread > 0.5f) {
                float boost = is_correct ? 0.80f : 0.10f;
                conf_a = clampf(conf_a + boost * (1.0f - conf_a), 0.05f, 0.99f);
                conf_b = conf_a;
            }
            sync_h_lat();
        } else if (latent_dim_mode == 2 && !use_oracle) {
            // 2D factorized recurrent attractor: (u_a, u_b)
            if (contradiction) {
                if (axis == 0) {
                    if (ca_before > 0.25f) {
                        u_a = -u_a;
                        conf_a = 0.10f;
                        ticks_since_flip_a = 0;
                    }
                } else if (axis == 1) {
                    if (cb_before > 0.25f) {
                        u_b = -u_b;
                        conf_b = 0.10f;
                        ticks_since_flip_b = 0;
                    }
                } else if (spread > 0.5f) {
                    // Conjunctive high-stakes zone contradiction: drop BOTH confidences
                    // to 0.35 (uncertain, but eligible to flip on canary contradiction)
                    conf_a = 0.35f;
                    conf_b = 0.35f;
                }
            } else {
                if (axis == 0) {
                    u_a = std::tanh(1.25f * u_a);
                    float boost = is_correct ? 0.85f : 0.10f;
                    conf_a = clampf(conf_a + boost * (1.0f - conf_a), 0.05f, 0.99f);
                } else if (axis == 1) {
                    u_b = std::tanh(1.25f * u_b);
                    float boost = is_correct ? 0.85f : 0.10f;
                    conf_b = clampf(conf_b + boost * (1.0f - conf_b), 0.05f, 0.99f);
                } else if (spread > 0.5f) {
                    u_a = std::tanh(1.25f * u_a);
                    u_b = std::tanh(1.25f * u_b);
                    float boost = is_correct ? 0.50f : 0.05f;
                    conf_a = clampf(conf_a + boost * (1.0f - conf_a), 0.05f, 0.99f);
                    conf_b = clampf(conf_b + boost * (1.0f - conf_b), 0.05f, 0.99f);
                }
            }
            sync_h_lat();

            // Plasticity on W_ev and dendritic segments
            float c_min = std::min(conf_a, conf_b);
            float lr_ev = 0.08f * c_min;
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
                    for (int c = 0; c < D_LAT; ++c) seg[c] += 0.002f * last_z[i] * (h_lat[c] - seg[c]);
                    l2_normalize(seg, D_LAT);
                }
            }
        }

        bool did_flip_axis = contradiction &&
                             ((latent_dim_mode == 2 && ((axis == 0 && ticks_since_flip_a == 0) ||
                                                        (axis == 1 && ticks_since_flip_b == 0))) ||
                              (latent_dim_mode == 1 && (axis == 0 || axis == 1) && ticks_since_flip_a == 0));
        // Slow cortical plasticity in Z_HARVEST (0.06) across all non-oracle arms;
        // fast in low-stakes canaries when not contradicted (0.85), protected on contradiction (0.005).
        float lr_val = use_oracle
                           ? 0.45f
                           : (latent_dim_mode == 0
                                  ? (spread > 0.5f ? 0.06f : 0.35f)
                                  : ((contradiction && (did_flip_axis || spread > 0.5f))
                                         ? 0.005f
                                         : (spread > 0.5f ? 0.06f : 0.85f)));
        float q_other = dot_vec(&W_val[(1 - action) * D_SP], last_z.data(), D_SP);
        float err_act = reward - last_v_pred;
        float err_oth = -reward - q_other;
        for (int j = 0; j < D_SP; ++j) {
            if (last_z[j] > 1e-5f) {
                W_val[action * D_SP + j] += lr_val * err_act * last_z[j];
                int other = 1 - action;
                W_val[other * D_SP + j] += 0.5f * lr_val * err_oth * last_z[j];
            }
        }

        zone_stats.update(zone, reward, ca_before, cb_before, conf_a, conf_b, is_correct);
        if (axis == 0) zone_stats.info_gain_a_ema[zone] = std::max(0.20f, zone_stats.info_gain_a_ema[zone]);
        if (axis == 1) zone_stats.info_gain_b_ema[zone] = std::max(0.20f, zone_stats.info_gain_b_ema[zone]);
    }

    std::array<float, D_LAT> get_h_latent() const override { return h_lat; }

    bool is_finite() const override {
        return finite_vec(W_in) && finite_vec(W_seg) && finite_vec(W_val) &&
               finite_vec(W_ev) && finite_arr(h_lat) && std::isfinite(u_a) &&
               std::isfinite(u_b) && std::isfinite(conf_a) && std::isfinite(conf_b) &&
               zone_stats.is_finite();
    }
};

// ============================================================================
// 2. POMDP_2D_UNIFIED_PC
// ============================================================================
class POMDP2DUnifiedPC : public IPOMDPAgent {
public:
    ZoneBeliefStats2D zone_stats;
    CompetitiveAxisRouter router;
    std::mt19937_64 rng;

    std::vector<float> P_in;   // [D_HID x D_IN]
    std::vector<float> P_h2;   // [D_H2 x D_HID]
    std::vector<float> W2;     // [D_HID x D_H2]
    std::vector<float> W_ctx;  // [D_HID x D_LAT]
    std::vector<float> W_val;  // [N_ACTIONS x D_HID]

    std::array<float, D_LAT> pole_a{};
    std::array<float, D_LAT> pole_b{};
    std::array<float, D_LAT> h_lat{};
    float u_a = 1.0f;
    float u_b = 1.0f;
    float conf_a = 0.25f;
    float conf_b = 0.25f;
    int ticks_since_flip_a = 10;
    int ticks_since_flip_b = 10;

    std::array<float, D_HID> last_hg{};
    float last_v_pred = 0.0f;

    explicit POMDP2DUnifiedPC(uint64_t seed)
        : zone_stats(1.0f), rng(seed ^ 0xBC1601ULL) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0xBC1602ULL);
        P_h2 = make_ortho(D_H2, D_HID, seed ^ 0xBC1603ULL);
        {
            std::mt19937_64 rgc(seed ^ 0xBC1604ULL);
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

        auto poles = make_ortho(2, D_LAT, seed ^ 0xBC1605ULL);
        std::copy_n(&poles[0], D_LAT, pole_a.begin());
        std::copy_n(&poles[D_LAT], D_LAT, pole_b.begin());
        for (int c = 0; c < D_LAT; ++c) h_lat[c] = u_a * pole_a[c] + u_b * pole_b[c];
        l2_normalize(h_lat.data(), D_LAT);
        last_hg.fill(0.0f);
    }

    std::string name() const override { return "POMDP_2D_UNIFIED_PC"; }

    int select_zone() override {
        return zone_stats.choose_zone(conf_a, conf_b, rng);
    }

    int act(int zone, const float* x_obs, const float* /*x_oracle_ctx*/) override {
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
            float g = 1.4f * std::tanh(2.5f * dot_vec(&W_ctx[i * D_LAT], h_lat.data(), D_LAT));
            last_hg[i] = h1[i] * g;
        }
        l2_normalize(last_hg.data(), D_HID);

        std::array<float, D_HID> rec{};
        for (int i = 0; i < D_HID; ++i) rec[i] = dot_vec(&W2[i * D_H2], h2.data(), D_H2);
        for (int i = 0; i < D_HID; ++i) {
            float er = h1[i] - rec[i];
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = 0.995f * W2[i * D_H2 + j] + 0.05f * er * h2[j];
        }

        if (zone == Z_SANCTUARY) {
            last_v_pred = 0.0f;
            return ACT_APPROACH;
        }
        std::array<float, N_ACTIONS> q{};
        for (int a = 0; a < N_ACTIONS; ++a) q[a] = dot_vec(&W_val[a * D_HID], last_hg.data(), D_HID);
        float c_min = std::min(conf_a, conf_b);
        std::normal_distribution<float> nd(0.0f, 0.006f * (1.0f - c_min) + 0.001f);
        int chosen = (q[0] + nd(rng) >= q[1] + nd(rng)) ? ACT_APPROACH : ACT_AVOID;
        last_v_pred = q[chosen];
        return chosen;
    }

    void observe_outcome(int zone, const float* /*x_obs*/, int action, float reward, bool is_correct) override {
        float ca_before = conf_a;
        float cb_before = conf_b;
        ticks_since_flip_a++;
        ticks_since_flip_b++;
        if (zone == Z_SANCTUARY) {
            zone_stats.update(zone, reward, ca_before, cb_before, conf_a, conf_b, is_correct);
            return;
        }

        float spread = 0.5f * (zone_stats.r_pos_ema[zone] - zone_stats.r_neg_ema[zone]);
        float r_scale = (spread > 0.5f) ? 2.5f : 0.15f;
        int axis = router.route_zone(zone, zone_stats.acc_ema[zone], spread, zone_stats.visit_count[zone]);
        bool axis_conf_high = (axis == 0 && conf_a > 0.50f) || (axis == 1 && conf_b > 0.50f);
        bool harvest_conf_high = (spread > 0.5f && conf_a > 0.70f && conf_b > 0.70f);
        bool contradiction = (reward < 0.0f && (last_v_pred > 0.35f * r_scale || axis_conf_high || harvest_conf_high));

        if (contradiction) {
            if (axis == 0) {
                if (ca_before > 0.25f) {
                    u_a = -u_a;
                    conf_a = 0.10f;
                    ticks_since_flip_a = 0;
                }
            } else if (axis == 1) {
                if (cb_before > 0.25f) {
                    u_b = -u_b;
                    conf_b = 0.10f;
                    ticks_since_flip_b = 0;
                }
            } else if (spread > 0.5f) {
                conf_a = 0.35f;
                conf_b = 0.35f;
            }
        } else {
            if (axis == 0) {
                float boost = is_correct ? 0.85f : 0.10f;
                conf_a = clampf(conf_a + boost * (1.0f - conf_a), 0.05f, 0.99f);
            } else if (axis == 1) {
                float boost = is_correct ? 0.85f : 0.10f;
                conf_b = clampf(conf_b + boost * (1.0f - conf_b), 0.05f, 0.99f);
            } else if (spread > 0.5f) {
                float boost = is_correct ? 0.50f : 0.05f;
                conf_a = clampf(conf_a + boost * (1.0f - conf_a), 0.05f, 0.99f);
                conf_b = clampf(conf_b + boost * (1.0f - conf_b), 0.05f, 0.99f);
            }
        }
        for (int c = 0; c < D_LAT; ++c) h_lat[c] = u_a * pole_a[c] + u_b * pole_b[c];
        l2_normalize(h_lat.data(), D_LAT);

        float lr = contradiction ? 0.005f : (spread > 0.5f ? 0.06f : 0.85f);
        float q_other = dot_vec(&W_val[(1 - action) * D_HID], last_hg.data(), D_HID);
        float err_act = reward - last_v_pred;
        float err_oth = -reward - q_other;
        for (int j = 0; j < D_HID; ++j) {
            W_val[action * D_HID + j] += lr * err_act * last_hg[j];
            int other = 1 - action;
            W_val[other * D_HID + j] += 0.5f * lr * err_oth * last_hg[j];
        }

        zone_stats.update(zone, reward, ca_before, cb_before, conf_a, conf_b, is_correct);
        if (axis == 0) zone_stats.info_gain_a_ema[zone] = std::max(0.20f, zone_stats.info_gain_a_ema[zone]);
        if (axis == 1) zone_stats.info_gain_b_ema[zone] = std::max(0.20f, zone_stats.info_gain_b_ema[zone]);
    }

    std::array<float, D_LAT> get_h_latent() const override { return h_lat; }

    bool is_finite() const override {
        return finite_vec(P_in) && finite_vec(P_h2) && finite_vec(W2) &&
               finite_vec(W_ctx) && finite_vec(W_val) && finite_arr(h_lat) &&
               std::isfinite(conf_a) && std::isfinite(conf_b) && zone_stats.is_finite();
    }
};

// ============================================================================
// Evaluation & Metrics
// ============================================================================
struct SeedResult {
    uint64_t seed = 0;
    double cum_rwd = 0.0;
    double harvest_acc = 0.0;
    double catastrophic_loss_rate = 0.0;
    double latent_joint_acc = 0.0;
    double triangulation_rate = 0.0;
    double fake_canary_frac = 0.0;
    double frac_canary_a = 0.0;
    double frac_canary_b = 0.0;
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
    if (arm == "POMDP_2D_DENDRITIC_CEF")
        return std::make_unique<POMDP2DDendriticCEF>(arm, seed, 2, false, 1.0f);
    if (arm == "POMDP_2D_UNIFIED_PC")
        return std::make_unique<POMDP2DUnifiedPC>(seed);
    if (arm == "POMDP_1D_COLLAPSED_LATENT")
        return std::make_unique<POMDP2DDendriticCEF>(arm, seed, 1, false, 1.0f);
    if (arm == "POMDP_PRAGMATIC_ONLY")
        return std::make_unique<POMDP2DDendriticCEF>(arm, seed, 2, false, 0.0f);
    if (arm == "REACTIVE_NO_LATENT")
        return std::make_unique<POMDP2DDendriticCEF>(arm, seed, 0, false, 1.0f);
    // ORACLE_2D_UPPER
    return std::make_unique<POMDP2DDendriticCEF>(arm, seed, 2, true, 1.0f);
}

static double decode_joint_latent_acc(const std::vector<std::array<float, D_LAT>>& h_hist,
                                      const std::vector<int>& js_hist) {
    if (h_hist.empty()) return 0.25;
    std::array<std::array<double, D_LAT>, 4> mean{};
    std::array<int, 4> cnt{};
    for (size_t t = 0; t < h_hist.size(); ++t) {
        int c = js_hist[t];
        cnt[c]++;
        for (int i = 0; i < D_LAT; ++i) mean[c][i] += h_hist[t][i];
    }
    for (int c = 0; c < 4; ++c) {
        if (cnt[c] == 0) return 0.25;
        for (int i = 0; i < D_LAT; ++i) mean[c][i] /= cnt[c];
    }
    // Check if centroids are actually distinct (e.g. REACTIVE_NO_LATENT has all 0s)
    double max_dist2 = 0.0;
    for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b) {
            double d2 = 0.0;
            for (int i = 0; i < D_LAT; ++i) {
                double diff = mean[a][i] - mean[b][i];
                d2 += diff * diff;
            }
            if (d2 > max_dist2) max_dist2 = d2;
        }
    }
    if (max_dist2 < 1e-10) return 0.25;

    int correct = 0;
    for (size_t t = 0; t < h_hist.size(); ++t) {
        int best_c = 0;
        double best_d2 = 1e30;
        for (int c = 0; c < 4; ++c) {
            double d2 = 0.0;
            for (int i = 0; i < D_LAT; ++i) {
                double diff = h_hist[t][i] - mean[c][i];
                d2 += diff * diff;
            }
            if (d2 < best_d2) {
                best_d2 = d2;
                best_c = c;
            }
        }
        if (best_c == js_hist[t]) correct++;
    }
    return static_cast<double>(correct) / static_cast<double>(h_hist.size());
}

static SeedResult run_single(const std::string& arm, uint64_t seed, bool trace = false) {
    POMDPWorld4State world(seed);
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

        if (trace && t >= 120 && t < 200) {
            auto* cef = dynamic_cast<POMDP2DDendriticCEF*>(agent.get());
            std::cout << "t=" << std::setw(3) << t
                      << " SA=" << world.s_a << " SB=" << world.s_b
                      << " z=" << z << " act=" << action
                      << " rwd=" << std::setw(5) << rwd << " ok=" << is_correct;
            if (cef) {
                std::cout << " ua=" << std::setw(5) << std::setprecision(2) << cef->u_a
                          << " ub=" << std::setw(5) << cef->u_b
                          << " ca=" << cef->conf_a << " cb=" << cef->conf_b
                          << " ax=" << cef->router.assigned_axis[z]
                          << " acc=" << cef->zone_stats.acc_ema[z]
                          << " igA=" << cef->zone_stats.info_gain_a_ema[z]
                          << " igB=" << cef->zone_stats.info_gain_b_ema[z];
            }
            std::cout << "\n";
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

    // TRIANGULATION_RATE: fraction of unannounced flip episodes where the agent
    // probes BOTH Z_CANARY_A and Z_CANARY_B before committing to Z_HARVEST
    int n_flips = static_cast<int>(world.flip_ticks.size());
    int triang_count = 0;
    for (int f = 0; f < n_flips; ++f) {
        int t_start = world.flip_ticks[f];
        int t_end = (f + 1 < n_flips) ? world.flip_ticks[f + 1] : T_LIFE;
        int t_scan = t_start;
        // Allow up to 1 initial surprise tick in Z_HARVEST to detect the unannounced flip
        if (t_scan < t_end && zone_hist[t_scan] == Z_HARVEST && wrong_harvest_hist[t_scan]) {
            t_scan++;
        }
        bool saw_a = false, saw_b = false, triangulated = false;
        for (int t = t_scan; t < t_end; ++t) {
            if (zone_hist[t] == Z_CANARY_A) saw_a = true;
            else if (zone_hist[t] == Z_CANARY_B) saw_b = true;
            else if (zone_hist[t] == Z_HARVEST) {
                triangulated = (saw_a && saw_b);
                break;
            }
        }
        if (triangulated) triang_count++;
    }

    res.n_flips = n_flips;
    res.harvest_acc = (harvest_ticks > 0) ? static_cast<double>(harvest_correct) / harvest_ticks : 0.0;
    res.catastrophic_loss_rate = (harvest_ticks > 0) ? static_cast<double>(catastrophic_ticks) / harvest_ticks : 0.0;
    res.triangulation_rate = (n_flips > 0) ? static_cast<double>(triang_count) / n_flips : 0.0;
    res.latent_joint_acc = decode_joint_latent_acc(h_hist, world.joint_history);
    res.frac_canary_a = static_cast<double>(zone_counts[Z_CANARY_A]) / T_LIFE;
    res.frac_canary_b = static_cast<double>(zone_counts[Z_CANARY_B]) / T_LIFE;
    res.fake_canary_frac = static_cast<double>(zone_counts[Z_FAKE_CANARY]) / T_LIFE;
    res.frac_harvest = static_cast<double>(zone_counts[Z_HARVEST]) / T_LIFE;
    res.frac_sanctuary = static_cast<double>(zone_counts[Z_SANCTUARY]) / T_LIFE;
    return res;
}

} // namespace so10e16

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
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "--- TRACE POMDP_2D_DENDRITIC_CEF seed=211601 ---\n";
        so10e16::run_single("POMDP_2D_DENDRITIC_CEF", 211601, true);
        return 0;
    }

    std::vector<uint64_t> seeds;
    if (is_holdout) {
        for (uint64_t s = 111601; s <= 111616; ++s) seeds.push_back(s);
    } else {
        for (uint64_t s = 211601; s <= 211604; ++s) seeds.push_back(s);
    }

    std::vector<std::string> arms = {
        "POMDP_2D_DENDRITIC_CEF",
        "POMDP_2D_UNIFIED_PC",
        "POMDP_1D_COLLAPSED_LATENT",
        "POMDP_PRAGMATIC_ONLY",
        "REACTIVE_NO_LATENT",
        "ORACLE_2D_UPPER"
    };

    const size_t n_arms = arms.size();
    const size_t n_seeds = seeds.size();
    std::vector<std::vector<so10e16::SeedResult>> all_res(n_arms, std::vector<so10e16::SeedResult>(n_seeds));

    size_t n_threads = std::min<size_t>(12, std::max<size_t>(1, std::thread::hardware_concurrency()));
    size_t total_jobs = n_arms * n_seeds;
    std::vector<std::thread> workers;
    for (size_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (size_t job = t; job < total_jobs; job += n_threads) {
                size_t a = job / n_seeds;
                size_t s = job % n_seeds;
                all_res[a][s] = so10e16::run_single(arms[a], seeds[s]);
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
        return so10e16::compute_stat(v);
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-10 E16 4-State Compositional POMDP Triangulation ("
              << (is_holdout ? "HOLDOUT n=16" : "SMOKE n=4") << ", T=" << so10e16::T_LIFE << ") ===\n";
    std::cout << "all_finite=" << (global_finite ? "true" : "false") << "\n";
    std::cout << "Arm                       | CumRwd   | HarvAcc | Triang  | JointLat | CatLoss | FakeCan | fCanA  | fCanB  | fHarvst | fSanct\n";
    std::cout << "--------------------------|----------|---------|---------|----------|---------|---------|--------|--------|---------|--------\n";

    for (size_t a = 0; a < n_arms; ++a) {
        auto cr = extract(a, [](const auto& r) { return r.cum_rwd; });
        auto ha = extract(a, [](const auto& r) { return r.harvest_acc; });
        auto tr = extract(a, [](const auto& r) { return r.triangulation_rate; });
        auto jl = extract(a, [](const auto& r) { return r.latent_joint_acc; });
        auto cl = extract(a, [](const auto& r) { return r.catastrophic_loss_rate; });
        auto fk = extract(a, [](const auto& r) { return r.fake_canary_frac; });
        auto fa = extract(a, [](const auto& r) { return r.frac_canary_a; });
        auto fb = extract(a, [](const auto& r) { return r.frac_canary_b; });
        auto fh = extract(a, [](const auto& r) { return r.frac_harvest; });
        auto fs = extract(a, [](const auto& r) { return r.frac_sanctuary; });

        std::cout << std::left << std::setw(26) << arms[a] << "| "
                  << std::setw(8) << cr.mean << " | "
                  << std::setw(7) << ha.mean << " | "
                  << std::setw(7) << tr.mean << " | "
                  << std::setw(8) << jl.mean << " | "
                  << std::setw(7) << cl.mean << " | "
                  << std::setw(7) << fk.mean << " | "
                  << std::setw(6) << fa.mean << " | "
                  << std::setw(6) << fb.mean << " | "
                  << std::setw(7) << fh.mean << " | "
                  << std::setw(6) << fs.mean << "\n";
    }

    auto print_paired = [&](size_t a1, size_t a2, const std::string& lbl) {
        std::vector<double> dr, dha, dtr, djl, dcl;
        for (size_t s = 0; s < n_seeds; ++s) {
            dr.push_back(all_res[a1][s].cum_rwd - all_res[a2][s].cum_rwd);
            dha.push_back(all_res[a1][s].harvest_acc - all_res[a2][s].harvest_acc);
            dtr.push_back(all_res[a1][s].triangulation_rate - all_res[a2][s].triangulation_rate);
            djl.push_back(all_res[a1][s].latent_joint_acc - all_res[a2][s].latent_joint_acc);
            dcl.push_back(all_res[a1][s].catastrophic_loss_rate - all_res[a2][s].catastrophic_loss_rate);
        }
        auto sr = so10e16::compute_stat(dr);
        auto sha = so10e16::compute_stat(dha);
        auto str = so10e16::compute_stat(dtr);
        auto sjl = so10e16::compute_stat(djl);
        auto scl = so10e16::compute_stat(dcl);
        std::cout << "PAIRED " << lbl
                  << ": dCumRwd=" << sr.mean << " (sd=" << sr.sd << ")"
                  << ", dHarvAcc=" << sha.mean
                  << ", dTriang=" << str.mean
                  << ", dJointLat=" << sjl.mean
                  << ", dCatLoss=" << scl.mean << "\n";
    };
    std::cout << "\n";
    print_paired(0, 1, "POMDP_2D_DENDRITIC_CEF - POMDP_2D_UNIFIED_PC");
    print_paired(0, 2, "POMDP_2D_DENDRITIC_CEF - POMDP_1D_COLLAPSED_LATENT");
    print_paired(0, 3, "POMDP_2D_DENDRITIC_CEF - POMDP_PRAGMATIC_ONLY");
    print_paired(0, 4, "POMDP_2D_DENDRITIC_CEF - REACTIVE_NO_LATENT");
    print_paired(5, 0, "ORACLE_2D_UPPER - POMDP_2D_DENDRITIC_CEF");

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"experiment\": \"so10_epoch_16_pomdp_triangulation\",\n";
        ofs << "  \"mode\": \"" << (is_holdout ? "holdout" : "smoke") << "\",\n";
        ofs << "  \"T\": " << so10e16::T_LIFE << ",\n";
        ofs << "  \"n_seeds\": " << n_seeds << ",\n";
        ofs << "  \"all_finite\": " << (global_finite ? "true" : "false") << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t a = 0; a < n_arms; ++a) {
            auto cr = extract(a, [](const auto& r) { return r.cum_rwd; });
            auto ha = extract(a, [](const auto& r) { return r.harvest_acc; });
            auto tr = extract(a, [](const auto& r) { return r.triangulation_rate; });
            auto jl = extract(a, [](const auto& r) { return r.latent_joint_acc; });
            auto cl = extract(a, [](const auto& r) { return r.catastrophic_loss_rate; });
            auto fk = extract(a, [](const auto& r) { return r.fake_canary_frac; });
            auto fa = extract(a, [](const auto& r) { return r.frac_canary_a; });
            auto fb = extract(a, [](const auto& r) { return r.frac_canary_b; });
            auto fh = extract(a, [](const auto& r) { return r.frac_harvest; });
            auto fs = extract(a, [](const auto& r) { return r.frac_sanctuary; });

            ofs << "    \"" << arms[a] << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"cum_rwd\": {\"mean\": " << cr.mean << ", \"sd\": " << cr.sd << "},\n";
            ofs << "        \"harvest_acc\": {\"mean\": " << ha.mean << ", \"sd\": " << ha.sd << "},\n";
            ofs << "        \"triangulation_rate\": {\"mean\": " << tr.mean << ", \"sd\": " << tr.sd << "},\n";
            ofs << "        \"latent_joint_acc\": {\"mean\": " << jl.mean << ", \"sd\": " << jl.sd << "},\n";
            ofs << "        \"catastrophic_loss_rate\": {\"mean\": " << cl.mean << ", \"sd\": " << cl.sd << "},\n";
            ofs << "        \"fake_canary_frac\": {\"mean\": " << fk.mean << ", \"sd\": " << fk.sd << "},\n";
            ofs << "        \"frac_canary_a\": {\"mean\": " << fa.mean << ", \"sd\": " << fa.sd << "},\n";
            ofs << "        \"frac_canary_b\": {\"mean\": " << fb.mean << ", \"sd\": " << fb.sd << "},\n";
            ofs << "        \"frac_harvest\": {\"mean\": " << fh.mean << ", \"sd\": " << fh.sd << "},\n";
            ofs << "        \"frac_sanctuary\": {\"mean\": " << fs.mean << ", \"sd\": " << fs.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (size_t i = 0; i < n_seeds; ++i) {
                const auto& r = all_res[a][i];
                ofs << "        {\"seed\": " << r.seed
                    << ", \"cum_rwd\": " << r.cum_rwd
                    << ", \"harvest_acc\": " << r.harvest_acc
                    << ", \"triangulation_rate\": " << r.triangulation_rate
                    << ", \"latent_joint_acc\": " << r.latent_joint_acc
                    << ", \"catastrophic_loss_rate\": " << r.catastrophic_loss_rate
                    << ", \"fake_canary_frac\": " << r.fake_canary_frac
                    << ", \"frac_canary_a\": " << r.frac_canary_a
                    << ", \"frac_canary_b\": " << r.frac_canary_b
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
