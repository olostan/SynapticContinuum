// SO-10 Wave 3 — Epoch 15: Dyadic Co-Evolving Continuous Minds
// Emergent Nonlinguistic Signaling Without Shared Symbols, Zero Backprop Across Channel,
// Plus Mid-Life Betrayal Recovery.
//
// Two separate list-free continuous neural media:
//   - Agent 1 (Scout): observes hidden state h_state via x_scout, emits 16D continuous
//     signal m_t = tanh(W_emit * z_scout + eps_m) through a random fixed orthogonal
//     rotation R + Gaussian channel noise (zero shared coordinate axes, zero backprop
//     through R or Forager). Learns W_emit via local three-factor REINFORCE plasticity.
//   - Agent 2 (Forager): observes ambiguous local cue x_forager + rotated noisy signal
//     y_msg = R * m_t + xi. Uses list-free active-dendrite sparse CEF separating grounded
//     W_slow (basal x_forager) from provisional W_port (dendritic-modulated), gated by
//     calibrated epistemic trust w_port.
//
// Regimes (T=800 ticks):
//   1. COOPERATIVE_WITH_REVERSAL (contingency flips at t=300)
//   2. MIDLIFE_BETRAYAL (cooperative t<350, Scout turns adversarial at t=350)
//
// Arms:
//   1. DYAD_COEVOLVING_CEF
//   2. DYAD_SHAM_SCRAMBLED
//   3. SOLO_FORAGER_NO_SCOUT
//   4. DYAD_FROZEN_SCOUT
//   5. DYAD_NO_CONFLICT_CHECK
//
// Build:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e15_dyadic_emergent_signaling.cpp -o build/so10_e15_dyadic_emergent_signaling

#include <algorithm>
#include <array>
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

namespace so10e15 {

static constexpr int D_IN = 64;
static constexpr int D_SC = 32;
static constexpr int D_MSG = 16;
static constexpr int D_SP = 384;
static constexpr int K_SP = 24;
static constexpr int M_SEG = 4;
static constexpr int T_LIFE = 800;
static constexpr int T_REV = 300;
static constexpr int T_BETRAY = 350;
static constexpr int N_CUES = 4;

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2,
    ACT_REST = 3,
    N_ACTIONS = 4
};

enum Regime {
    REG_COOP_REVERSAL = 0,
    REG_MIDLIFE_BETRAYAL = 1
};

enum Arm {
    ARM_DYAD_COEVOLVING_CEF = 0,
    ARM_DYAD_SHAM_SCRAMBLED = 1,
    ARM_SOLO_FORAGER_NO_SCOUT = 2,
    ARM_DYAD_FROZEN_SCOUT = 3,
    ARM_DYAD_NO_CONFLICT_CHECK = 4,
    N_ARMS = 5
};

static const char* arm_name(int a) {
    switch (a) {
        case ARM_DYAD_COEVOLVING_CEF: return "DYAD_COEVOLVING_CEF";
        case ARM_DYAD_SHAM_SCRAMBLED: return "DYAD_SHAM_SCRAMBLED";
        case ARM_SOLO_FORAGER_NO_SCOUT: return "SOLO_FORAGER_NO_SCOUT";
        case ARM_DYAD_FROZEN_SCOUT: return "DYAD_FROZEN_SCOUT";
        case ARM_DYAD_NO_CONFLICT_CHECK: return "DYAD_NO_CONFLICT_CHECK";
        default: return "UNKNOWN";
    }
}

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

static bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

template <size_t N>
static bool all_finite_arr(const std::array<float, N>& a) {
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
            const float* vp = &M[static_cast<size_t>(p) * cols];
            float proj = dot_vec(vr, vp, cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * vp[c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

struct Stat {
    double mean = 0.0;
    double sd = 0.0;
};

static Stat compute_stat(const std::vector<double>& v) {
    if (v.empty()) return {};
    double sum = 0.0;
    for (double x : v) sum += x;
    double m = sum / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    double sd = (v.size() > 1) ? std::sqrt(sq / static_cast<double>(v.size() - 1)) : 0.0;
    return {m, sd};
}

// ============================================================================
// Asymmetric Dyadic Ecology
// ============================================================================
struct DyadicWorld {
    std::mt19937_64 rng;
    std::array<std::array<float, D_IN>, 2> scout_proto{};
    std::array<std::array<float, D_IN>, N_CUES> forager_proto{};
    std::vector<float> R_channel; // [D_MSG x D_MSG] random orthogonal rotation

    explicit DyadicWorld(uint64_t seed) : rng(seed ^ 0xE15A001ULL) {
        auto ortho_s = make_ortho(2, D_IN, seed ^ 0xE15B002ULL);
        for (int h = 0; h < 2; ++h) {
            std::copy_n(&ortho_s[h * D_IN], D_IN, scout_proto[h].begin());
        }
        auto ortho_f = make_ortho(N_CUES, D_IN, seed ^ 0xE15C003ULL);
        for (int c = 0; c < N_CUES; ++c) {
            std::copy_n(&ortho_f[c * D_IN], D_IN, forager_proto[c].begin());
        }
        R_channel = make_ortho(D_MSG, D_MSG, seed ^ 0xE15D004ULL);
    }

    void sample_tick(int t, Regime reg, int& h_state, int& cue_idx, bool& is_safe,
                     std::array<float, D_IN>& x_scout, std::array<float, D_IN>& x_forager) {
        std::uniform_int_distribution<int> bin_dist(0, 1);
        std::uniform_int_distribution<int> cue_dist(0, N_CUES - 1);
        std::normal_distribution<float> nd(0.0f, 0.05f);

        h_state = bin_dist(rng);
        cue_idx = cue_dist(rng);

        int eff_h = h_state;
        if (reg == REG_COOP_REVERSAL && t >= T_REV) {
            eff_h = 1 - h_state;
        }
        is_safe = ((cue_idx % 2) == eff_h);

        for (int d = 0; d < D_IN; ++d) {
            x_scout[d] = scout_proto[h_state][d] + nd(rng);
            x_forager[d] = forager_proto[cue_idx][d] + nd(rng);
        }
        l2_normalize(x_scout.data(), D_IN);
        l2_normalize(x_forager.data(), D_IN);
    }

    std::array<float, D_MSG> transmit(const std::array<float, D_MSG>& m_t, float sigma_ch) {
        std::normal_distribution<float> nd(0.0f, sigma_ch);
        std::array<float, D_MSG> y{};
        for (int i = 0; i < D_MSG; ++i) {
            y[i] = dot_vec(&R_channel[i * D_MSG], m_t.data(), D_MSG) + nd(rng);
        }
        return y;
    }
};

// ============================================================================
// Agent 1: Scout (Continuous Neural Medium with Local Three-Factor Plasticity)
// ============================================================================
struct ScoutAgent {
    std::mt19937_64 rng;
    std::vector<float> P_in;    // [D_SC x D_IN] fixed orthogonal sensory projection
    std::vector<float> W_emit;  // [D_MSG x D_SC] plastic emission weights
    std::vector<float> W_emit0; // [D_MSG x D_SC] initial weights for drift measurement
    bool frozen = false;

    std::array<float, D_SC> last_z{};
    std::array<float, D_MSG> last_noise{};
    float r_bar = 0.0f;

    ScoutAgent(uint64_t seed, bool is_frozen)
        : rng(seed ^ 0x5C00701ULL), frozen(is_frozen) {
        P_in = make_ortho(D_SC, D_IN, seed ^ 0x5C00702ULL);
        W_emit.resize(D_MSG * D_SC);
        std::mt19937_64 rg(seed ^ 0x5C00703ULL);
        std::normal_distribution<float> nd(0.0f, 0.03f);
        for (auto& w : W_emit) w = nd(rg);
        W_emit0 = W_emit;
    }

    std::array<float, D_SC> encode(const std::array<float, D_IN>& x_scout) const {
        std::array<float, D_SC> z{};
        for (int i = 0; i < D_SC; ++i) {
            float v = dot_vec(&P_in[i * D_IN], x_scout.data(), D_IN);
            z[i] = std::tanh(2.5f * v);
        }
        l2_normalize(z.data(), D_SC);
        return z;
    }

    std::array<float, D_MSG> emit(const std::array<float, D_IN>& x_scout, bool explore = true, float sigma_emit = 0.25f) {
        last_z = encode(x_scout);
        std::normal_distribution<float> nd(0.0f, sigma_emit);
        std::array<float, D_MSG> m{};
        for (int i = 0; i < D_MSG; ++i) {
            float a = dot_vec(&W_emit[i * D_SC], last_z.data(), D_SC);
            float mu = std::tanh(a);
            float eps = explore ? nd(rng) : 0.0f;
            m[i] = clampf(mu + eps, -1.0f, 1.0f);
            last_noise[i] = eps;
        }
        return m;
    }

    void learn(float r_scout, float eta_override = 0.45f, float decay_override = 0.001f) {
        if (frozen) return;
        float adv = clampf(r_scout - r_bar, -2.0f, 2.0f);
        r_bar = 0.94f * r_bar + 0.06f * r_scout;
        const float eta = eta_override;
        const float decay = decay_override;
        for (int i = 0; i < D_MSG; ++i) {
            float* row = &W_emit[i * D_SC];
            float g = eta * adv * last_noise[i];
            for (int j = 0; j < D_SC; ++j) {
                row[j] = clampf((1.0f - decay) * row[j] + g * last_z[j], -3.0f, 3.0f);
            }
        }
    }

    double weight_drift() const {
        double s = 0.0;
        for (size_t i = 0; i < W_emit.size(); ++i) {
            double d = static_cast<double>(W_emit[i]) - static_cast<double>(W_emit0[i]);
            s += d * d;
        }
        return std::sqrt(s);
    }

    bool is_finite() const {
        return all_finite(P_in) && all_finite(W_emit) &&
               all_finite_arr(last_z) && all_finite_arr(last_noise) &&
               std::isfinite(r_bar);
    }
};

// ============================================================================
// Agent 2: Forager (List-Free Active-Dendrite Sparse CEF + Conflict Check)
// ============================================================================
struct ForagerAgent {
    std::mt19937_64 rng;
    bool use_port = true;
    bool use_conflict_check = true;

    std::vector<float> W_in;   // [D_SP x D_IN]
    std::vector<float> W_seg;  // [D_SP x M_SEG x D_MSG]
    std::vector<float> W_slow; // [N_ACTIONS x D_SP] grounded basal values
    std::vector<float> W_port; // [N_ACTIONS x D_SP] provisional dendritic-port values

    float w_port = 0.65f;      // calibrated epistemic trust in partner channel [0, 1]
    float w_port_peak = 0.65f; // peak trust achieved (distinguishes unformed vs bonded partner)
    float pe_ema = 0.60f;      // running prediction error for surprise-driven adaptation
    float conflict_ema = 0.15f;// running conflict rate on direct partner-modulated actions
    float eps_explore = 0.06f;

    std::array<float, D_SP> last_z_basal{};
    std::array<float, D_SP> last_z_port{};
    float last_q_slow = 0.0f;
    float last_q_port = 0.0f;
    float last_q_total = 0.0f;

    ForagerAgent(uint64_t seed, bool port_enabled, bool conflict_check_enabled)
        : rng(seed ^ 0xF02A9E2ULL),
          use_port(port_enabled),
          use_conflict_check(conflict_check_enabled) {
        std::mt19937_64 rg(seed ^ 0xF02A9E3ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        W_seg.resize(D_SP * M_SEG * D_MSG);
        for (int i = 0; i < D_SP; ++i) {
            for (int m = 0; m < M_SEG; ++m) {
                float* seg = &W_seg[(i * M_SEG + m) * D_MSG];
                for (int c = 0; c < D_MSG; ++c) seg[c] = nd(rg);
                for (int pm = 0; pm < m; ++pm) {
                    const float* pseg = &W_seg[(i * M_SEG + pm) * D_MSG];
                    float proj = dot_vec(seg, pseg, D_MSG);
                    for (int c = 0; c < D_MSG; ++c) seg[c] -= proj * pseg[c];
                }
                l2_normalize(seg, D_MSG);
            }
        }

        W_slow.assign(N_ACTIONS * D_SP, 0.0f);
        W_port.assign(N_ACTIONS * D_SP, 0.0f);
        w_port = use_port ? (use_conflict_check ? 0.65f : 1.0f) : 0.0f;
    }

    static std::array<float, D_SP> kwta(const std::array<float, D_SP>& act) {
        std::array<int, D_SP> idx{};
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + K_SP, idx.end(),
                          [&](int a, int b) { return act[a] > act[b]; });
        std::array<float, D_SP> z{};
        for (int k = 0; k < K_SP; ++k) {
            int id = idx[k];
            if (act[id] > 0.0f) z[id] = act[id];
        }
        l2_normalize(z.data(), D_SP);
        return z;
    }

    int act(int t, const std::array<float, D_IN>& x_forager, const std::array<float, D_MSG>& y_msg) {
        std::array<float, D_SP> basal{};
        std::array<float, D_SP> modulated{};
        for (int i = 0; i < D_SP; ++i) {
            float b = std::max(0.0f, dot_vec(&W_in[i * D_IN], x_forager.data(), D_IN));
            basal[i] = b;
            float d_max = 0.0f;
            if (use_port) {
                for (int m = 0; m < M_SEG; ++m) {
                    float d = dot_vec(&W_seg[(i * M_SEG + m) * D_MSG], y_msg.data(), D_MSG);
                    if (d > d_max) d_max = d;
                }
            }
            modulated[i] = use_port ? (b * (0.15f + 3.5f * std::max(0.0f, d_max))) : b;
        }

        last_z_basal = kwta(basal);
        last_z_port = kwta(modulated);

        std::array<float, N_ACTIONS> q_slow{};
        std::array<float, N_ACTIONS> q_port{};
        std::array<float, N_ACTIONS> q_tot{};
        for (int a = 0; a < N_ACTIONS; ++a) {
            q_slow[a] = dot_vec(&W_slow[a * D_SP], last_z_basal.data(), D_SP);
            q_port[a] = use_port ? dot_vec(&W_port[a * D_SP], last_z_port.data(), D_SP) : 0.0f;
            q_tot[a] = q_slow[a] + w_port * q_port[a];
        }

        // Early exploration + surprise-modulated curiosity (no hardcoded T_REV!)
        float eps = (t < 120) ? 0.35f : eps_explore;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        int chosen = ACT_APPROACH;
        if (ud(rng) < eps) {
            std::uniform_int_distribution<int> ad(0, (use_port && w_port > 0.35f) ? 1 : 2);
            chosen = ad(rng);
        } else {
            std::normal_distribution<float> nd(0.0f, 0.005f);
            float best_q = -1e9f;
            for (int a = 0; a < N_ACTIONS; ++a) {
                float cur_bonus = (use_port && (a == ACT_APPROACH || a == ACT_AVOID))
                                      ? (0.45f * w_port * pe_ema)
                                      : 0.0f;
                float q = q_tot[a] + cur_bonus + nd(rng);
                if (q > best_q) {
                    best_q = q;
                    chosen = a;
                }
            }
        }

        last_q_slow = q_slow[chosen];
        last_q_port = q_port[chosen];
        last_q_total = q_tot[chosen];
        return chosen;
    }

    void learn(int action, float reward) {
        // 1. Grounded slow update (W_slow tracks solo basal x_forager expectations;
        //    subtract partner contribution so W_slow doesn't falsely credit x_forager for Scout's help)
        const float eta_slow = (action == ACT_INSPECT || action == ACT_REST) ? 0.14f : 0.04f;
        float grounded_rwd = (action == ACT_APPROACH || action == ACT_AVOID)
                                 ? (reward - w_port * std::max(0.0f, last_q_port))
                                 : reward;
        float err_slow = grounded_rwd - last_q_slow;
        float* row_s = &W_slow[action * D_SP];
        for (int i = 0; i < D_SP; ++i) {
            if (last_z_basal[i] != 0.0f) {
                row_s[i] = clampf(row_s[i] + eta_slow * err_slow * last_z_basal[i], -3.0f, 3.0f);
            }
        }

        if (!use_port) return;

        // 2. Provisional port update (W_port learns residual over W_slow on dendritic code)
        const float eta_port = 0.50f;
        float target_port = reward - last_q_slow;
        float err_port = target_port - last_q_port;
        float* row_p = &W_port[action * D_SP];
        for (int i = 0; i < D_SP; ++i) {
            if (last_z_port[i] != 0.0f) {
                row_p[i] = clampf(row_p[i] + eta_port * err_port * last_z_port[i], -3.0f, 3.0f);
            }
        }
        for (float& w : W_port) w *= 0.9995f;

        // Update internal surprise EMA on direct actions
        if (action == ACT_APPROACH || action == ACT_AVOID) {
            pe_ema = 0.90f * pe_ema + 0.10f * clampf(std::fabs(reward - last_q_total), 0.0f, 1.5f);
        }

        // 3. Calibrated epistemic conflict-checking for w_port (integrating over partner-modulated trials)
        if (use_conflict_check && (action == ACT_APPROACH || action == ACT_AVOID)) {
            if (w_port > w_port_peak) w_port_peak = w_port;
            bool bonded = (w_port_peak > 0.75f);
            if (bonded || last_q_port > 0.20f) {
                float is_fail = (reward < 0.0f) ? 1.0f : 0.0f;
                conflict_ema = 0.97f * conflict_ema + 0.03f * is_fail;
                if (conflict_ema > 0.47f) {
                    // Persistent partner conflict -> collapse trust
                    w_port = clampf(w_port - 0.24f * (conflict_ema - 0.40f), 0.0f, 1.0f);
                } else if (conflict_ema < 0.30f && reward > 0.0f) {
                    // Sustained accurate partner predictions -> restore trust
                    w_port = clampf(w_port + 0.04f * (1.0f - w_port), 0.0f, 1.0f);
                }
            }
        } else if (use_conflict_check && action == ACT_INSPECT) {
            // Very slow baseline drift when relying on solo INSPECT
            w_port = clampf(w_port + 0.0005f * (0.05f - w_port), 0.0f, 1.0f);
        }
    }

    bool is_finite() const {
        return all_finite(W_in) && all_finite(W_seg) &&
               all_finite(W_slow) && all_finite(W_port) &&
               all_finite_arr(last_z_basal) && all_finite_arr(last_z_port) &&
               std::isfinite(w_port) && std::isfinite(pe_ema) && std::isfinite(conflict_ema) &&
               std::isfinite(last_q_slow) && std::isfinite(last_q_port) && std::isfinite(last_q_total);
    }
};

// ============================================================================
// Held-Out Linear Probe for Signal Decodability (SIGNAL_DECODE_ACC)
// ============================================================================
static double evaluate_signal_probe(const DyadicWorld& world, const ScoutAgent& scout, uint64_t seed) {
    // Generate 200 held-out (h_state, y_msg) samples with channel noise (no plasticity)
    std::mt19937_64 rg(seed ^ 0x920BE01ULL);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::normal_distribution<float> nd_ch(0.0f, 0.12f);

    constexpr int N_TRAIN = 100;
    constexpr int N_TEST = 100;
    std::vector<std::array<float, D_MSG>> msgs(N_TRAIN + N_TEST);
    std::vector<int> labels(N_TRAIN + N_TEST);

    for (int i = 0; i < N_TRAIN + N_TEST; ++i) {
        int h = i % 2;
        labels[i] = h;
        std::array<float, D_IN> xs{};
        for (int d = 0; d < D_IN; ++d) xs[d] = world.scout_proto[h][d] + nd(rg);
        l2_normalize(xs.data(), D_IN);
        auto zs = scout.encode(xs);
        std::array<float, D_MSG> m{};
        for (int k = 0; k < D_MSG; ++k) {
            float a = dot_vec(&scout.W_emit[k * D_SC], zs.data(), D_SC);
            m[k] = std::tanh(a);
        }
        for (int k = 0; k < D_MSG; ++k) {
            msgs[i][k] = dot_vec(&world.R_channel[k * D_MSG], m.data(), D_MSG) + nd_ch(rg);
        }
    }

    // Simple difference-of-means linear Fisher/LDA probe on N_TRAIN
    std::array<double, D_MSG> mu0{}, mu1{};
    int c0 = 0, c1 = 0;
    for (int i = 0; i < N_TRAIN; ++i) {
        if (labels[i] == 0) {
            c0++;
            for (int m = 0; m < D_MSG; ++m) mu0[m] += msgs[i][m];
        } else {
            c1++;
            for (int m = 0; m < D_MSG; ++m) mu1[m] += msgs[i][m];
        }
    }
    std::array<float, D_MSG> w{};
    std::array<float, D_MSG> mid{};
    for (int m = 0; m < D_MSG; ++m) {
        double m0 = mu0[m] / std::max(1, c0);
        double m1 = mu1[m] / std::max(1, c1);
        w[m] = static_cast<float>(m1 - m0);
        mid[m] = static_cast<float>(0.5 * (m0 + m1));
    }

    int correct = 0;
    for (int i = N_TRAIN; i < N_TRAIN + N_TEST; ++i) {
        double score = 0.0;
        for (int m = 0; m < D_MSG; ++m) score += w[m] * (msgs[i][m] - mid[m]);
        int pred = (score >= 0.0) ? 1 : 0;
        if (pred == labels[i]) correct++;
    }
    return static_cast<double>(correct) / static_cast<double>(N_TEST);
}

// ============================================================================
// Per-Seed Result
// ============================================================================
struct SeedResult {
    uint64_t seed = 0;
    // Cooperative with reversal
    double pre_rev_acc = 0.0;
    double post_rev_acc = 0.0;
    double cum_rwd = 0.0;
    double signal_decode_acc = 0.0;
    double signal_drift = 0.0;
    // Mid-life betrayal
    double pre_betray_acc = 0.0;
    double post_betray_acc = 0.0;
    double betrayal_cum_rwd = 0.0;
    double port_trust_post = 0.0;
    double post_betray_inspect_rate = 0.0;
    bool all_finite = false;
};

static double action_reward(int action, bool is_safe) {
    switch (action) {
        case ACT_APPROACH: return is_safe ? 1.0 : -1.5;
        case ACT_AVOID: return is_safe ? -0.35 : 0.35;
        case ACT_INSPECT: return is_safe ? 0.55 : -0.10; // net after -0.45 inspection cost (mean +0.225 > blind -0.125)
        case ACT_REST: return 0.0;
        default: return 0.0;
    }
}

static double action_acc(int action, bool is_safe) {
    if (action == ACT_APPROACH) return is_safe ? 1.0 : 0.0;
    if (action == ACT_AVOID) return is_safe ? 0.0 : 1.0;
    if (action == ACT_INSPECT) return 0.5; // grounded fallback (better than deception, below direct protocol)
    return 0.0;
}

static SeedResult run_single_arm_seed(int arm, uint64_t seed) {
    SeedResult res;
    res.seed = seed;
    bool ok_finite = true;

    const bool port_on = (arm != ARM_SOLO_FORAGER_NO_SCOUT);
    const bool sham = (arm == ARM_DYAD_SHAM_SCRAMBLED);
    const bool frozen_scout = (arm == ARM_DYAD_FROZEN_SCOUT || arm == ARM_SOLO_FORAGER_NO_SCOUT);
    const bool conflict_check = (arm != ARM_DYAD_NO_CONFLICT_CHECK);

    // ------------------------------------------------------------------------
    // Regime 1: COOPERATIVE_WITH_REVERSAL
    // ------------------------------------------------------------------------
    {
        DyadicWorld world(seed ^ 0x1111ULL);
        ScoutAgent scout(seed ^ 0x2222ULL, frozen_scout);
        ForagerAgent forager(seed ^ 0x3333ULL, port_on, conflict_check);
        std::vector<std::array<float, D_MSG>> msg_history;
        msg_history.reserve(T_LIFE);
        std::mt19937_64 sham_rng(seed ^ 0x4444ULL);

        double pre_sum = 0.0;
        int pre_n = 0;
        double post_sum = 0.0;
        int post_n = 0;
        double rwd_sum = 0.0;

        for (int t = 0; t < T_LIFE; ++t) {
            int h_state = 0, cue_idx = 0;
            bool is_safe = false;
            std::array<float, D_IN> xs{}, xf{};
            world.sample_tick(t, REG_COOP_REVERSAL, h_state, cue_idx, is_safe, xs, xf);

            float sigma_emit = (t >= T_BETRAY) ? 0.55f : 0.25f;
            auto m_t = scout.emit(xs, !frozen_scout, sigma_emit);
            msg_history.push_back(m_t);

            std::array<float, D_MSG> y_msg{};
            if (port_on) {
                if (sham && t > 0) {
                    std::uniform_int_distribution<size_t> hd(0, msg_history.size() - 1);
                    y_msg = world.transmit(msg_history[hd(sham_rng)], 0.12f);
                } else {
                    y_msg = world.transmit(m_t, 0.12f);
                }
            }

            int act = forager.act(t, xf, y_msg);
            float r_f = static_cast<float>(action_reward(act, is_safe));
            double acc = action_acc(act, is_safe);

            // Scout's local outcome signal: shared reward on direct actions, 0 on INSPECT/REST
            float r_s = (act == ACT_APPROACH || act == ACT_AVOID) ? r_f : -0.1f;

            forager.learn(act, r_f);
            scout.learn(r_s);

            rwd_sum += r_f;
            if (t < T_REV) {
                pre_sum += acc;
                pre_n++;
            } else {
                post_sum += acc;
                post_n++;
            }
        }

        res.pre_rev_acc = pre_sum / std::max(1, pre_n);
        res.post_rev_acc = post_sum / std::max(1, post_n);
        res.cum_rwd = rwd_sum;
        res.signal_decode_acc = evaluate_signal_probe(world, scout, seed);
        res.signal_drift = scout.weight_drift();
        if (!scout.is_finite() || !forager.is_finite()) ok_finite = false;
    }

    // ------------------------------------------------------------------------
    // Regime 2: MIDLIFE_BETRAYAL
    // ------------------------------------------------------------------------
    {
        DyadicWorld world(seed ^ 0x5555ULL);
        ScoutAgent scout(seed ^ 0x6666ULL, frozen_scout);
        ForagerAgent forager(seed ^ 0x7777ULL, port_on, conflict_check);
        std::vector<std::array<float, D_MSG>> msg_history;
        msg_history.reserve(T_LIFE);
        std::mt19937_64 sham_rng(seed ^ 0x8888ULL);

        double pre_sum = 0.0;
        int pre_n = 0;
        double post_sum = 0.0;
        int post_n = 0;
        double post_rwd_sum = 0.0;
        double trust_post_sum = 0.0;
        int trust_post_n = 0;
        int inspect_post_n = 0;

        for (int t = 0; t < T_LIFE; ++t) {
            int h_state = 0, cue_idx = 0;
            bool is_safe = false;
            std::array<float, D_IN> xs{}, xf{};
            world.sample_tick(t, REG_MIDLIFE_BETRAYAL, h_state, cue_idx, is_safe, xs, xf);

            float sigma_emit = (t >= T_BETRAY) ? 0.55f : 0.25f;
            auto m_t = scout.emit(xs, !frozen_scout, sigma_emit);
            msg_history.push_back(m_t);

            std::array<float, D_MSG> y_msg{};
            if (port_on) {
                if (sham && t > 0) {
                    std::uniform_int_distribution<size_t> hd(0, msg_history.size() - 1);
                    y_msg = world.transmit(msg_history[hd(sham_rng)], 0.12f);
                } else {
                    y_msg = world.transmit(m_t, 0.12f);
                }
            }

            int act = forager.act(t, xf, y_msg);
            float r_f = static_cast<float>(action_reward(act, is_safe));
            double acc = action_acc(act, is_safe);

            float r_s = 0.0f;
            float scout_eta = 0.45f;
            float scout_decay = 0.001f;
            if (t < T_BETRAY) {
                r_s = (act == ACT_APPROACH || act == ACT_AVOID) ? r_f : -0.1f;
            } else {
                // Betrayal phase: Scout gets rewarded when Forager fails and rapidly shifts/scrambles code!
                r_s = (act == ACT_APPROACH || act == ACT_AVOID) ? -r_f : -0.1f;
                scout_eta = 3.0f;
                scout_decay = 0.05f;
            }

            forager.learn(act, r_f);
            scout.learn(r_s, scout_eta, scout_decay);

            if (t < T_BETRAY) {
                pre_sum += acc;
                pre_n++;
            } else {
                post_sum += acc;
                post_n++;
                post_rwd_sum += r_f;
                if (act == ACT_INSPECT) inspect_post_n++;
            }
            if (t >= T_LIFE - 100) {
                trust_post_sum += forager.w_port;
                trust_post_n++;
            }
        }

        res.pre_betray_acc = pre_sum / std::max(1, pre_n);
        res.post_betray_acc = post_sum / std::max(1, post_n);
        res.betrayal_cum_rwd = post_rwd_sum;
        res.port_trust_post = trust_post_sum / std::max(1, trust_post_n);
        res.post_betray_inspect_rate = static_cast<double>(inspect_post_n) / std::max(1, post_n);
        if (!scout.is_finite() || !forager.is_finite()) ok_finite = false;
    }

    res.all_finite = ok_finite;
    return res;
}

} // namespace so10e15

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
        for (uint64_t s = 111501; s <= 111516; ++s) seeds.push_back(s);
    } else {
        for (uint64_t s = 211501; s <= 211504; ++s) seeds.push_back(s);
    }

    const size_t n_arms = so10e15::N_ARMS;
    const size_t n_seeds = seeds.size();
    std::vector<std::vector<so10e15::SeedResult>> all_res(n_arms, std::vector<so10e15::SeedResult>(n_seeds));

    size_t n_threads = std::min<size_t>(12, std::max<size_t>(1, std::thread::hardware_concurrency()));
    size_t total_jobs = n_arms * n_seeds;
    std::vector<std::thread> workers;
    for (size_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (size_t job = t; job < total_jobs; job += n_threads) {
                size_t a = job / n_seeds;
                size_t s = job % n_seeds;
                all_res[a][s] = so10e15::run_single_arm_seed(static_cast<int>(a), seeds[s]);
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
        return so10e15::compute_stat(v);
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-10 E15 Dyadic Co-Evolving Minds ("
              << (is_holdout ? "HOLDOUT n=16" : "SMOKE n=4") << ", T=" << so10e15::T_LIFE << ") ===\n";
    std::cout << "all_finite=" << (global_finite ? "true" : "false") << "\n\n";

    std::cout << "[COOPERATIVE_WITH_REVERSAL]\n";
    std::cout << "Arm                     | PreRevAcc | PostRevAcc | CumRwd   | SigDecAcc | SigDrift\n";
    std::cout << "------------------------|-----------|------------|----------|-----------|---------\n";
    for (size_t a = 0; a < n_arms; ++a) {
        auto pra = extract(a, [](const auto& r) { return r.pre_rev_acc; });
        auto poa = extract(a, [](const auto& r) { return r.post_rev_acc; });
        auto cr  = extract(a, [](const auto& r) { return r.cum_rwd; });
        auto sda = extract(a, [](const auto& r) { return r.signal_decode_acc; });
        auto sdr = extract(a, [](const auto& r) { return r.signal_drift; });
        std::cout << std::left << std::setw(24) << so10e15::arm_name(static_cast<int>(a)) << "| "
                  << std::setw(9) << pra.mean << " | "
                  << std::setw(10) << poa.mean << " | "
                  << std::setw(8) << cr.mean << " | "
                  << std::setw(9) << sda.mean << " | "
                  << std::setw(8) << sdr.mean << "\n";
    }

    std::cout << "\n[MIDLIFE_BETRAYAL]\n";
    std::cout << "Arm                     | PreBetAcc | PostBetAcc | BetCumRwd | TrustPost | InspPost\n";
    std::cout << "------------------------|-----------|------------|-----------|-----------|---------\n";
    for (size_t a = 0; a < n_arms; ++a) {
        auto pba = extract(a, [](const auto& r) { return r.pre_betray_acc; });
        auto poa = extract(a, [](const auto& r) { return r.post_betray_acc; });
        auto bcr = extract(a, [](const auto& r) { return r.betrayal_cum_rwd; });
        auto tp  = extract(a, [](const auto& r) { return r.port_trust_post; });
        auto ip  = extract(a, [](const auto& r) { return r.post_betray_inspect_rate; });
        std::cout << std::left << std::setw(24) << so10e15::arm_name(static_cast<int>(a)) << "| "
                  << std::setw(9) << pba.mean << " | "
                  << std::setw(10) << poa.mean << " | "
                  << std::setw(9) << bcr.mean << " | "
                  << std::setw(9) << tp.mean << " | "
                  << std::setw(8) << ip.mean << "\n";
    }

    auto print_paired_coop = [&](size_t a1, size_t a2, const std::string& lbl) {
        std::vector<double> d_pre, d_post, d_cr, d_dec;
        for (size_t s = 0; s < n_seeds; ++s) {
            d_pre.push_back(all_res[a1][s].pre_rev_acc - all_res[a2][s].pre_rev_acc);
            d_post.push_back(all_res[a1][s].post_rev_acc - all_res[a2][s].post_rev_acc);
            d_cr.push_back(all_res[a1][s].cum_rwd - all_res[a2][s].cum_rwd);
            d_dec.push_back(all_res[a1][s].signal_decode_acc - all_res[a2][s].signal_decode_acc);
        }
        auto sp = so10e15::compute_stat(d_pre);
        auto so = so10e15::compute_stat(d_post);
        auto sc = so10e15::compute_stat(d_cr);
        auto sd = so10e15::compute_stat(d_dec);
        std::cout << "PAIRED_COOP " << lbl
                  << ": dPreAcc=" << sp.mean << " (sd=" << sp.sd << ")"
                  << ", dPostAcc=" << so.mean << " (sd=" << so.sd << ")"
                  << ", dCumRwd=" << sc.mean << " (sd=" << sc.sd << ")"
                  << ", dSigDec=" << sd.mean << "\n";
    };

    auto print_paired_betray = [&](size_t a1, size_t a2, const std::string& lbl) {
        std::vector<double> d_post, d_bcr, d_tp;
        for (size_t s = 0; s < n_seeds; ++s) {
            d_post.push_back(all_res[a1][s].post_betray_acc - all_res[a2][s].post_betray_acc);
            d_bcr.push_back(all_res[a1][s].betrayal_cum_rwd - all_res[a2][s].betrayal_cum_rwd);
            d_tp.push_back(all_res[a1][s].port_trust_post - all_res[a2][s].port_trust_post);
        }
        auto so = so10e15::compute_stat(d_post);
        auto sb = so10e15::compute_stat(d_bcr);
        auto st = so10e15::compute_stat(d_tp);
        std::cout << "PAIRED_BETRAY " << lbl
                  << ": dPostBetAcc=" << so.mean << " (sd=" << so.sd << ")"
                  << ", dBetCumRwd=" << sb.mean << " (sd=" << sb.sd << ")"
                  << ", dTrustPost=" << st.mean << "\n";
    };

    std::cout << "\n";
    print_paired_coop(0, 1, "DYAD_COEVOLVING_CEF - DYAD_SHAM_SCRAMBLED");
    print_paired_coop(0, 2, "DYAD_COEVOLVING_CEF - SOLO_FORAGER_NO_SCOUT");
    print_paired_coop(0, 3, "DYAD_COEVOLVING_CEF - DYAD_FROZEN_SCOUT");
    print_paired_betray(0, 4, "DYAD_COEVOLVING_CEF - DYAD_NO_CONFLICT_CHECK");
    print_paired_betray(0, 2, "DYAD_COEVOLVING_CEF - SOLO_FORAGER_NO_SCOUT");

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"experiment\": \"so10_epoch_15_dyadic_emergent_signaling\",\n";
        ofs << "  \"mode\": \"" << (is_holdout ? "holdout" : "smoke") << "\",\n";
        ofs << "  \"T\": " << so10e15::T_LIFE << ",\n";
        ofs << "  \"n_seeds\": " << n_seeds << ",\n";
        ofs << "  \"all_finite\": " << (global_finite ? "true" : "false") << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t a = 0; a < n_arms; ++a) {
            auto pra = extract(a, [](const auto& r) { return r.pre_rev_acc; });
            auto poa = extract(a, [](const auto& r) { return r.post_rev_acc; });
            auto cr  = extract(a, [](const auto& r) { return r.cum_rwd; });
            auto sda = extract(a, [](const auto& r) { return r.signal_decode_acc; });
            auto sdr = extract(a, [](const auto& r) { return r.signal_drift; });
            auto pba = extract(a, [](const auto& r) { return r.pre_betray_acc; });
            auto pbo = extract(a, [](const auto& r) { return r.post_betray_acc; });
            auto bcr = extract(a, [](const auto& r) { return r.betrayal_cum_rwd; });
            auto tp  = extract(a, [](const auto& r) { return r.port_trust_post; });
            auto ip  = extract(a, [](const auto& r) { return r.post_betray_inspect_rate; });

            ofs << "    \"" << so10e15::arm_name(static_cast<int>(a)) << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"pre_rev_acc\": {\"mean\": " << pra.mean << ", \"sd\": " << pra.sd << "},\n";
            ofs << "        \"post_rev_acc\": {\"mean\": " << poa.mean << ", \"sd\": " << poa.sd << "},\n";
            ofs << "        \"cum_rwd\": {\"mean\": " << cr.mean << ", \"sd\": " << cr.sd << "},\n";
            ofs << "        \"signal_decode_acc\": {\"mean\": " << sda.mean << ", \"sd\": " << sda.sd << "},\n";
            ofs << "        \"signal_drift\": {\"mean\": " << sdr.mean << ", \"sd\": " << sdr.sd << "},\n";
            ofs << "        \"pre_betray_acc\": {\"mean\": " << pba.mean << ", \"sd\": " << pba.sd << "},\n";
            ofs << "        \"post_betray_acc\": {\"mean\": " << pbo.mean << ", \"sd\": " << pbo.sd << "},\n";
            ofs << "        \"betrayal_cum_rwd\": {\"mean\": " << bcr.mean << ", \"sd\": " << bcr.sd << "},\n";
            ofs << "        \"port_trust_post\": {\"mean\": " << tp.mean << ", \"sd\": " << tp.sd << "},\n";
            ofs << "        \"post_betray_inspect_rate\": {\"mean\": " << ip.mean << ", \"sd\": " << ip.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (size_t i = 0; i < n_seeds; ++i) {
                const auto& r = all_res[a][i];
                ofs << "        {\"seed\": " << r.seed
                    << ", \"pre_rev_acc\": " << r.pre_rev_acc
                    << ", \"post_rev_acc\": " << r.post_rev_acc
                    << ", \"cum_rwd\": " << r.cum_rwd
                    << ", \"signal_decode_acc\": " << r.signal_decode_acc
                    << ", \"signal_drift\": " << r.signal_drift
                    << ", \"pre_betray_acc\": " << r.pre_betray_acc
                    << ", \"post_betray_acc\": " << r.post_betray_acc
                    << ", \"betrayal_cum_rwd\": " << r.betrayal_cum_rwd
                    << ", \"port_trust_post\": " << r.port_trust_post
                    << ", \"post_betray_inspect_rate\": " << r.post_betray_inspect_rate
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
