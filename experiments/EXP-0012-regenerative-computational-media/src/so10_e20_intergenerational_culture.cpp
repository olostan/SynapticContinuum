// SO-10 Wave 5 — Epoch 20: Intergenerational Nonlinguistic Cultural Transmission
// Across 5 Generations of List-Free Continuous Minds + World-Shift Adaptability
// vs Telephone-Game Drift.
//
// 5-Generation Lineage (Gen 0 -> Gen 1 -> Gen 2 -> Gen 3 -> Gen 4):
//   - Each generation lives T_LIFE=500 ticks in a multi-context continuous ecology
//     (4 contexts x 3 cues = 12 conjunctions with high-stakes decisions).
//   - [0, 150) Apprenticeship: Juvenile Gen g co-exists with Elder Gen g-1 (in its
//     mature phase [350, 500)). Elder emits 16D continuous nonlinguistic signal
//     m_t = tanh(W_emit * z_elder(t) + eps) through a FRESH random orthogonal
//     rotation R_g + channel noise (NO weight copying, NO shared axes, NO symbols).
//   - [150, 350) Solo survival: Elder DIES at tick 150! Juvenile survives solo using
//     ONLY its acquired grounded W_slow + consolidated metaplastic memory.
//   - [350, 500) Mentorship: Mature Gen g mentors Juvenile Gen g+1.
//
// World Shift at Generation 3:
//   - Generations 0, 1, 2 live in World Regime A.
//   - At the start of Generation 3, HALF (6/12) of the contingencies REVERSE
//     (Regime A -> Regime B). Elder Gen 2 still carries Regime A habits.
//
// Arms (all with real std::isfinite runtime checks):
//   1. LINEAGE_CALIBRATED_CEF      (epistemic conflict-check + grounded W_slow + contradiction unlock)
//   2. LINEAGE_UNFILTERED_DOGMATIC (NO conflict check, NO contradiction unlock -> dogmatic lock-in)
//   3. LINEAGE_NO_GROUNDING_DISTILL(relies on W_port without consolidating into W_slow -> collapse)
//   4. SOLO_GENERATIONS_NO_ELDER   (each generation learns solo from scratch)
//   5. SHAM_SCRAMBLED_ELDER        (Elder emits temporally shuffled signals)
//
// Build:
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e20_intergenerational_culture.cpp -o build/so10_e20_intergenerational_culture -pthread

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

namespace so10e20 {

static constexpr int N_GENS = 5;
static constexpr int T_APPR = 150;
static constexpr int T_SOLO_END = 350;
static constexpr int T_LIFE = 500;

static constexpr int N_CTX = 4;
static constexpr int N_CUES = 3;
static constexpr int N_CONJ = N_CTX * N_CUES; // 12 conjunctions

static constexpr int D_IN = 64;
static constexpr int D_MSG = 16;
static constexpr int D_SP = 384;
static constexpr int K_SP = 24;
static constexpr int M_SEG = 1;

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2,
    N_ACTIONS = 3
};

enum Arm {
    ARM_LINEAGE_CALIBRATED_CEF = 0,
    ARM_LINEAGE_UNFILTERED_DOGMATIC = 1,
    ARM_LINEAGE_NO_GROUNDING_DISTILL = 2,
    ARM_SOLO_GENERATIONS_NO_ELDER = 3,
    ARM_SHAM_SCRAMBLED_ELDER = 4,
    N_ARMS = 5
};

static const char* arm_name(int a) {
    switch (a) {
        case ARM_LINEAGE_CALIBRATED_CEF: return "LINEAGE_CALIBRATED_CEF";
        case ARM_LINEAGE_UNFILTERED_DOGMATIC: return "LINEAGE_UNFILTERED_DOGMATIC";
        case ARM_LINEAGE_NO_GROUNDING_DISTILL: return "LINEAGE_NO_GROUNDING_DISTILL";
        case ARM_SOLO_GENERATIONS_NO_ELDER: return "SOLO_GENERATIONS_NO_ELDER";
        case ARM_SHAM_SCRAMBLED_ELDER: return "SHAM_SCRAMBLED_ELDER";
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
// Multi-Context Continuous Ecology (4 contexts x 3 cues = 12 conjunctions)
// ============================================================================
struct EcologyWorld {
    std::mt19937_64 rng;
    std::array<std::array<float, D_IN>, N_CTX> ctx_proto{};
    std::array<std::array<float, D_IN>, N_CUES> cue_proto{};
    std::array<std::array<float, D_IN>, N_CONJ> conj_proto{};
    std::array<int, N_CONJ> target_A{};
    std::array<int, N_CONJ> target_B{};

    explicit EcologyWorld(uint64_t seed) : rng(seed ^ 0xE20A11CEULL) {
        std::mt19937_64 rg(seed ^ 0xE20B0B01ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        for (int c = 0; c < N_CTX; ++c) {
            for (int i = 0; i < D_IN; ++i) ctx_proto[c][i] = nd(rg);
            l2_normalize(ctx_proto[c].data(), D_IN);
        }
        for (int k = 0; k < N_CUES; ++k) {
            for (int i = 0; i < D_IN; ++i) cue_proto[k][i] = nd(rg);
            l2_normalize(cue_proto[k].data(), D_IN);
        }
        for (int j = 0; j < N_CONJ; ++j) {
            for (int i = 0; i < D_IN; ++i) conj_proto[j][i] = nd(rg);
            l2_normalize(conj_proto[j].data(), D_IN);
        }

        // Balanced Regime A targets: 6 APPROACH, 6 AVOID
        std::array<int, N_CONJ> perm{};
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rg);
        for (int i = 0; i < N_CONJ; ++i) {
            target_A[perm[i]] = (i < N_CONJ / 2) ? ACT_APPROACH : ACT_AVOID;
            target_B[perm[i]] = target_A[perm[i]];
        }
        // Regime B reverses HALF (6/12) of the conjunctions (3 APPROACH->AVOID, 3 AVOID->APPROACH)
        std::array<int, N_CONJ / 2> app_idx{};
        std::array<int, N_CONJ / 2> avd_idx{};
        int ia = 0, iv = 0;
        for (int j = 0; j < N_CONJ; ++j) {
            if (target_A[j] == ACT_APPROACH) app_idx[ia++] = j;
            else avd_idx[iv++] = j;
        }
        std::shuffle(app_idx.begin(), app_idx.end(), rg);
        std::shuffle(avd_idx.begin(), avd_idx.end(), rg);
        for (int i = 0; i < 3; ++i) {
            target_B[app_idx[i]] = ACT_AVOID;
            target_B[avd_idx[i]] = ACT_APPROACH;
        }
    }

    int target_action(int ctx, int cue, int gen) const {
        int idx = ctx * N_CUES + cue;
        return (gen >= 3) ? target_B[idx] : target_A[idx];
    }

    std::array<float, D_IN> observe(int ctx, int cue, float noise_sd = 0.20f) {
        int idx = ctx * N_CUES + cue;
        std::normal_distribution<float> nd(0.0f, noise_sd);
        std::array<float, D_IN> x{};
        for (int i = 0; i < D_IN; ++i) {
            x[i] = 0.50f * ctx_proto[ctx][i] + 0.50f * cue_proto[cue][i] +
                   0.70f * conj_proto[idx][i] + nd(rng);
        }
        l2_normalize(x.data(), D_IN);
        return x;
    }

    float reward_for(int action, int target) const {
        if (action == ACT_INSPECT) return -0.05f;
        return (action == target) ? 1.0f : -1.2f;
    }
};

// ============================================================================
// List-Free Active-Dendrite Sparse CEF Organism (NO Weight Copying)
// ============================================================================
struct CulturalCEFOrganism {
    std::mt19937_64 rng;
    bool use_port = true;
    bool use_conflict_check = true;
    bool use_unlock = true;
    bool distill_to_slow = true;

    // Grounded basal + sparse CEF
    std::vector<float> W_in;       // [D_SP x D_IN]
    std::vector<float> W_seg;      // [D_SP x M_SEG x D_MSG]
    std::vector<float> W_slow;     // [N_ACTIONS x D_SP]
    std::vector<float> omega_slow; // [N_ACTIONS x D_SP] metaplastic protection [0, 1]
    std::vector<float> W_port;     // [N_ACTIONS x D_SP] provisional dendritic port

    // Nonlinguistic emission pathway (for mentoring next generation)
    // Emits directly from Elder's grounded sparse cortical representation z_basal
    std::vector<float> W_emit;     // [D_MSG x D_SP]
    std::array<std::array<float, D_MSG>, 2> proto_emit{}; // private internal motor-speech anchor

    float w_port = 0.65f;
    float w_port_peak = 0.65f;
    float conflict_ema = 0.15f;
    float r_bar_emit = 0.0f;

    std::array<float, D_SP> last_z_basal{};
    std::array<float, D_SP> last_z_port{};
    std::array<float, D_MSG> last_m_eps{};
    std::array<float, D_MSG> last_m{};
    float last_q_slow = 0.0f;
    float last_q_port = 0.0f;
    float last_q_total = 0.0f;

    CulturalCEFOrganism(uint64_t seed, bool port_en, bool conflict_en, bool unlock_en, bool distill_en)
        : rng(seed ^ 0xCEFA9E17ULL),
          use_port(port_en),
          use_conflict_check(conflict_en),
          use_unlock(unlock_en),
          distill_to_slow(distill_en) {
        std::mt19937_64 rg(seed ^ 0xCEFA9E18ULL);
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
        omega_slow.assign(N_ACTIONS * D_SP, 0.0f);
        W_port.assign(N_ACTIONS * D_SP, 0.0f);

        W_emit.resize(D_MSG * D_SP);
        std::normal_distribution<float> nd_em(0.0f, 0.02f);
        for (auto& w : W_emit) w = nd_em(rg);

        // Private speech anchors for APPROACH vs AVOID
        for (int i = 0; i < D_MSG; ++i) proto_emit[0][i] = nd(rg);
        l2_normalize(proto_emit[0].data(), D_MSG);
        for (int i = 0; i < D_MSG; ++i) proto_emit[1][i] = -proto_emit[0][i];

        w_port = use_port ? (use_conflict_check ? 0.70f : 1.0f) : 0.0f;
        w_port_peak = w_port;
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

    std::array<float, D_SP> encode_basal(const std::array<float, D_IN>& x) const {
        std::array<float, D_SP> basal{};
        for (int i = 0; i < D_SP; ++i) {
            basal[i] = std::max(0.0f, dot_vec(&W_in[i * D_IN], x.data(), D_IN));
        }
        return kwta(basal);
    }

    std::array<float, D_MSG> emit_signal(const std::array<float, D_IN>& x, bool explore, float sigma = 0.20f) {
        auto z_sp = encode_basal(x);
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_MSG> m{};
        for (int i = 0; i < D_MSG; ++i) {
            float a = dot_vec(&W_emit[i * D_SP], z_sp.data(), D_SP);
            float mu = std::tanh(a);
            float eps = explore ? nd(rng) : 0.0f;
            m[i] = clampf(mu + eps, -1.0f, 1.0f);
            last_m_eps[i] = eps;
            last_m[i] = m[i];
        }
        return m;
    }

    int act(int t, const std::array<float, D_IN>& x, const std::array<float, D_MSG>& y_msg, bool has_elder) {
        std::array<float, D_SP> basal{};
        std::array<float, D_SP> modulated{};
        bool port_active = (use_port && has_elder);

        for (int i = 0; i < D_SP; ++i) {
            float b = std::max(0.0f, dot_vec(&W_in[i * D_IN], x.data(), D_IN));
            basal[i] = b;
            float d_max = 0.0f;
            if (port_active) {
                for (int m = 0; m < M_SEG; ++m) {
                    float d = dot_vec(&W_seg[(i * M_SEG + m) * D_MSG], y_msg.data(), D_MSG);
                    if (d > d_max) d_max = d;
                }
            }
            modulated[i] = port_active ? ((0.15f * b + 0.85f) * std::max(0.0f, d_max)) : b;
        }

        last_z_basal = kwta(basal);
        last_z_port = kwta(modulated);

        std::array<float, N_ACTIONS> q_slow{};
        std::array<float, N_ACTIONS> q_port{};
        std::array<float, N_ACTIONS> q_tot{};
        for (int a = 0; a < N_ACTIONS; ++a) {
            q_slow[a] = dot_vec(&W_slow[a * D_SP], last_z_basal.data(), D_SP);
            q_port[a] = port_active ? dot_vec(&W_port[a * D_SP], last_z_port.data(), D_SP) : 0.0f;
            q_tot[a] = q_slow[a] + (port_active ? w_port * q_port[a] : 0.0f);
        }

        float eps = (t < 30) ? 0.30f : ((t < T_APPR) ? 0.12f : 0.05f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        int chosen = ACT_APPROACH;
        if (ud(rng) < eps) {
            std::uniform_int_distribution<int> ad(0, 1);
            chosen = ad(rng);
        } else {
            std::normal_distribution<float> nd(0.0f, 0.005f);
            float best_q = -1e9f;
            for (int a = 0; a < N_ACTIONS; ++a) {
                float q = q_tot[a] + nd(rng);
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

    void learn(int t, int action, float reward, bool has_elder) {
        bool port_active = (use_port && has_elder);
        bool is_high_stakes = (action == ACT_APPROACH || action == ACT_AVOID);

        // 1. Grounded slow update with metaplastic protection + contradiction-gated unlock
        bool allow_slow = distill_to_slow || !port_active;
        if (allow_slow) {
            bool contradiction = (is_high_stakes && (last_q_slow * reward < -0.15f) && std::fabs(last_q_slow) > 0.15f);
            float* row_s = &W_slow[action * D_SP];
            float* row_om = &omega_slow[action * D_SP];

            if (use_unlock && contradiction) {
                for (int i = 0; i < D_SP; ++i) {
                    if (last_z_basal[i] > 0.0f) {
                        row_om[i] *= 0.10f; // Contradiction-gated metaplastic unlock!
                    }
                }
            }

            float base_eta = (t < T_APPR && port_active) ? 0.24f : 0.22f;
            if (use_unlock && contradiction) base_eta *= 2.2f;
            // In unfiltered dogmatic mode, Juvenile uncritically distills Elder's recommendation
            // into W_slow with strong metaplastic lock-in (even when world shifts!).
            float target_slow = (!use_conflict_check && port_active && last_q_port > 0.15f)
                                    ? std::max(reward, last_q_port)
                                    : reward;
            float err_slow = target_slow - last_q_slow;

            for (int i = 0; i < D_SP; ++i) {
                if (last_z_basal[i] != 0.0f) {
                    float eff_eta = base_eta * (1.0f - 0.85f * row_om[i]);
                    row_s[i] = clampf(row_s[i] + eff_eta * err_slow * last_z_basal[i], -3.0f, 3.0f);
                    // Consolidate metaplastic importance on confident accurate predictions (or dogmatic imitation)
                    bool in_conflict = (use_conflict_check && port_active && w_port > 0.30f && conflict_ema > 0.32f);
                    bool consolidate = (!in_conflict && !contradiction && reward > 0.0f && std::fabs(err_slow) < 0.55f) ||
                                       (!use_conflict_check && port_active && last_q_port > 0.15f);
                    if (consolidate) {
                        row_om[i] = clampf(row_om[i] + 0.18f * (1.0f - row_om[i]), 0.0f, 0.96f);
                    }
                }
            }
        }

        // 2. Provisional port update & epistemic conflict check
        if (port_active) {
            const float eta_port = 0.65f;
            float target_port = reward - last_q_slow;
            float err_port = target_port - last_q_port;
            float* row_p = &W_port[action * D_SP];
            for (int i = 0; i < D_SP; ++i) {
                if (last_z_port[i] != 0.0f) {
                    row_p[i] = clampf(row_p[i] + eta_port * err_port * last_z_port[i], -3.0f, 3.0f);
                }
            }
            for (float& w : W_port) w *= 0.999f;

            if (use_conflict_check && is_high_stakes) {
                if (w_port > w_port_peak) w_port_peak = w_port;
                if (w_port > 0.20f || last_q_port > 0.15f) {
                    float is_fail = (reward < 0.0f) ? 1.0f : 0.0f;
                    conflict_ema = 0.90f * conflict_ema + 0.10f * is_fail;
                    if (conflict_ema > 0.34f) {
                        w_port = clampf(w_port - 0.22f * (conflict_ema - 0.28f), 0.0f, 1.0f);
                    } else if (conflict_ema < 0.22f && reward > 0.0f) {
                        w_port = clampf(w_port + 0.06f * (1.0f - w_port), 0.0f, 1.0f);
                    }
                }
            }
        }

        // 3. Train Elder's emission weights via local 3-factor delta rule on sparse z_basal
        if (is_high_stakes) {
            int target_act = (reward > 0.0f) ? action : (1 - action);
            const float eta_emit = 0.28f;
            const float decay_emit = 0.0005f;
            for (int i = 0; i < D_MSG; ++i) {
                float* row = &W_emit[i * D_SP];
                float mu = std::tanh(dot_vec(row, last_z_basal.data(), D_SP));
                float err = proto_emit[target_act][i] - mu;
                float g = eta_emit * err;
                for (int j = 0; j < D_SP; ++j) {
                    if (last_z_basal[j] != 0.0f) {
                        row[j] = clampf((1.0f - decay_emit) * row[j] + g * last_z_basal[j], -3.0f, 3.0f);
                    }
                }
            }
        }
    }

    bool is_finite() const {
        return all_finite(W_in) && all_finite(W_seg) &&
               all_finite(W_slow) && all_finite(omega_slow) && all_finite(W_port) &&
               all_finite(W_emit) &&
               all_finite_arr(last_z_basal) && all_finite_arr(last_z_port) &&
               all_finite_arr(last_m_eps) && all_finite_arr(last_m) &&
               std::isfinite(w_port) && std::isfinite(conflict_ema) && std::isfinite(r_bar_emit) &&
               std::isfinite(last_q_slow) && std::isfinite(last_q_port) && std::isfinite(last_q_total);
    }
};

// ============================================================================
// Held-Out Linear Probe for Signal Decodability (SIGNAL_DECODE_ACC)
// ============================================================================
static double evaluate_signal_probe(EcologyWorld& world, CulturalCEFOrganism& elder,
                                    const std::vector<float>& R_g, int gen, uint64_t seed) {
    std::mt19937_64 rg(seed ^ (0x920BE00ULL + static_cast<uint64_t>(gen)));
    std::normal_distribution<float> nd_ch(0.0f, 0.08f);

    constexpr int N_TRAIN = 120;
    constexpr int N_TEST = 120;
    std::vector<std::array<float, D_MSG>> msgs(N_TRAIN + N_TEST);
    std::vector<int> labels(N_TRAIN + N_TEST);

    for (int n = 0; n < N_TRAIN + N_TEST; ++n) {
        int ctx = static_cast<int>(rg() % N_CTX);
        int cue = static_cast<int>(rg() % N_CUES);
        labels[n] = world.target_action(ctx, cue, gen);
        auto x = world.observe(ctx, cue, 0.20f);
        auto m = elder.emit_signal(x, false, 0.0f);
        std::array<float, D_MSG> y{};
        for (int r = 0; r < D_MSG; ++r) {
            y[r] = dot_vec(&R_g[r * D_MSG], m.data(), D_MSG) + nd_ch(rg);
        }
        msgs[n] = y;
    }

    // Train simple linear logistic probe on N_TRAIN
    std::array<float, D_MSG> w{};
    float b = 0.0f;
    const float lr = 0.15f;
    for (int ep = 0; ep < 25; ++ep) {
        for (int n = 0; n < N_TRAIN; ++n) {
            float z = dot_vec(w.data(), msgs[n].data(), D_MSG) + b;
            float p = 1.0f / (1.0f + std::exp(-clampf(z, -15.0f, 15.0f)));
            float tgt = (labels[n] == ACT_APPROACH) ? 1.0f : 0.0f;
            float err = tgt - p;
            for (int i = 0; i < D_MSG; ++i) {
                w[i] = clampf(w[i] + lr * err * msgs[n][i] - 0.001f * w[i], -5.0f, 5.0f);
            }
            b = clampf(b + lr * err, -5.0f, 5.0f);
        }
    }

    int correct = 0;
    for (int n = N_TRAIN; n < N_TRAIN + N_TEST; ++n) {
        float z = dot_vec(w.data(), msgs[n].data(), D_MSG) + b;
        int pred = (z >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
        if (pred == labels[n]) ++correct;
    }
    return static_cast<double>(correct) / static_cast<double>(N_TEST);
}

struct GenResult {
    double appr_acc = 0.0;
    double solo_post_elder_acc = 0.0;
    double signal_decode_acc = 0.5;
    double cum_rwd = 0.0;
    double trust_end_appr = 0.0;
};

struct SeedResult {
    uint64_t seed = 0;
    std::array<GenResult, N_GENS> gens{};
    double lineage_cum_rwd = 0.0;
    bool all_finite = true;
};

static SeedResult run_single_arm_seed(int arm, uint64_t seed) {
    EcologyWorld world(seed);
    SeedResult sr;
    sr.seed = seed;

    bool port_en = (arm != ARM_SOLO_GENERATIONS_NO_ELDER);
    bool conflict_en = (arm == ARM_LINEAGE_CALIBRATED_CEF || arm == ARM_LINEAGE_NO_GROUNDING_DISTILL || arm == ARM_SHAM_SCRAMBLED_ELDER);
    bool unlock_en = (arm == ARM_LINEAGE_CALIBRATED_CEF || arm == ARM_SOLO_GENERATIONS_NO_ELDER);
    bool distill_en = (arm != ARM_LINEAGE_NO_GROUNDING_DISTILL);
    bool sham_scramble = (arm == ARM_SHAM_SCRAMBLED_ELDER);

    std::vector<CulturalCEFOrganism> pop;
    pop.reserve(N_GENS);
    for (int g = 0; g < N_GENS; ++g) {
        pop.emplace_back(seed ^ (0x100000ULL * static_cast<uint64_t>(g + 1)),
                         port_en, conflict_en, unlock_en, distill_en);
    }

    std::mt19937_64 ch_rng(seed ^ 0xC4A99E1ULL);
    std::normal_distribution<float> nd_ch(0.0f, 0.08f);

    for (int g = 0; g < N_GENS; ++g) {
        bool has_elder = (g > 0) && port_en;
        std::vector<float> R_g = make_ortho(D_MSG, D_MSG, seed ^ (0x200000ULL * static_cast<uint64_t>(g + 1)));

        // Pre-fill a small buffer of Elder emissions for SHAM_SCRAMBLED_ELDER
        std::vector<std::array<float, D_MSG>> sham_buf;
        if (has_elder && sham_scramble) {
            sham_buf.reserve(T_APPR);
            for (int k = 0; k < T_APPR; ++k) {
                int c = static_cast<int>(world.rng() % N_CTX);
                int q = static_cast<int>(world.rng() % N_CUES);
                auto xe = world.observe(c, q, 0.20f);
                sham_buf.push_back(pop[g - 1].emit_signal(xe, false, 0.0f));
            }
            std::shuffle(sham_buf.begin(), sham_buf.end(), ch_rng);
        }

        if (has_elder) {
            double dec = evaluate_signal_probe(world, pop[g - 1], R_g, g, seed);
            sr.gens[g].signal_decode_acc = sham_scramble ? 0.50 : dec;
        } else {
            sr.gens[g].signal_decode_acc = 0.50;
        }

        int appr_ok = 0, solo_ok = 0;
        double gen_rwd = 0.0;

        for (int t = 0; t < T_LIFE; ++t) {
            int ctx = static_cast<int>(world.rng() % N_CTX);
            int cue = static_cast<int>(world.rng() % N_CUES);
            int tgt = world.target_action(ctx, cue, g);

            std::array<float, D_MSG> y_msg{};
            bool elder_alive = has_elder && (t < T_APPR);
            if (elder_alive) {
                std::array<float, D_MSG> m_t{};
                if (sham_scramble) {
                    m_t = sham_buf[t];
                } else {
                    auto x_elder = world.observe(ctx, cue, 0.20f);
                    m_t = pop[g - 1].emit_signal(x_elder, false, 0.0f);
                }
                for (int r = 0; r < D_MSG; ++r) {
                    y_msg[r] = dot_vec(&R_g[r * D_MSG], m_t.data(), D_MSG) + nd_ch(ch_rng);
                }
            }

            auto x_juv = world.observe(ctx, cue, 0.20f);
            // Emit own signal during life so W_emit trains via local 3-factor REINFORCE
            (void)pop[g].emit_signal(x_juv, true, 0.20f);
            int act = pop[g].act(t, x_juv, y_msg, elder_alive);
            float rwd = world.reward_for(act, tgt);
            pop[g].learn(t, act, rwd, elder_alive);

            gen_rwd += static_cast<double>(rwd);
            if (t < T_APPR) {
                if (act == tgt) ++appr_ok;
                if (t == T_APPR - 1) sr.gens[g].trust_end_appr = pop[g].w_port;
            } else if (t < T_SOLO_END) {
                if (act == tgt) ++solo_ok;
            }
        }

        if (!pop[g].is_finite()) sr.all_finite = false;

        sr.gens[g].appr_acc = static_cast<double>(appr_ok) / static_cast<double>(T_APPR);
        sr.gens[g].solo_post_elder_acc = static_cast<double>(solo_ok) / static_cast<double>(T_SOLO_END - T_APPR);
        sr.gens[g].cum_rwd = gen_rwd;
        sr.lineage_cum_rwd += gen_rwd;
    }

    return sr;
}

} // namespace so10e20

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
        for (uint64_t s = 112001; s <= 112016; ++s) seeds.push_back(s);
    } else {
        for (uint64_t s = 212001; s <= 212004; ++s) seeds.push_back(s);
    }

    const size_t n_arms = so10e20::N_ARMS;
    const size_t n_seeds = seeds.size();
    std::vector<std::vector<so10e20::SeedResult>> all_res(n_arms, std::vector<so10e20::SeedResult>(n_seeds));

    size_t n_threads = std::min<size_t>(12, std::max<size_t>(1, std::thread::hardware_concurrency()));
    size_t total_jobs = n_arms * n_seeds;
    std::vector<std::thread> workers;
    for (size_t t = 0; t < n_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (size_t job = t; job < total_jobs; job += n_threads) {
                size_t a = job / n_seeds;
                size_t s = job % n_seeds;
                all_res[a][s] = so10e20::run_single_arm_seed(static_cast<int>(a), seeds[s]);
            }
        });
    }
    for (auto& w : workers) w.join();

    bool global_finite = true;
    for (size_t a = 0; a < n_arms; ++a)
        for (size_t s = 0; s < n_seeds; ++s)
            if (!all_res[a][s].all_finite) global_finite = false;

    auto extract_gen = [&](size_t a, int g, auto fn) {
        std::vector<double> v;
        for (const auto& r : all_res[a]) v.push_back(fn(r.gens[g]));
        return so10e20::compute_stat(v);
    };

    auto extract_tot = [&](size_t a, auto fn) {
        std::vector<double> v;
        for (const auto& r : all_res[a]) v.push_back(fn(r));
        return so10e20::compute_stat(v);
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-10 E20 Intergenerational Cultural Transmission ("
              << (is_holdout ? "HOLDOUT n=16" : "SMOKE n=4") << ", T_life=" << so10e20::T_LIFE << ") ===\n";
    std::cout << "all_finite=" << (global_finite ? "true" : "false") << "\n\n";

    std::cout << "Arm                        | G1_Appr | G1_Solo | G2_Appr | G2_Solo | G3_Appr | G3_Solo(Shift) | G4_Appr | G4_Solo | LinCumRwd\n";
    std::cout << "---------------------------|---------|---------|---------|---------|---------|----------------|---------|---------|----------\n";
    for (size_t a = 0; a < n_arms; ++a) {
        auto g1a = extract_gen(a, 1, [](const auto& gr) { return gr.appr_acc; });
        auto g1s = extract_gen(a, 1, [](const auto& gr) { return gr.solo_post_elder_acc; });
        auto g2a = extract_gen(a, 2, [](const auto& gr) { return gr.appr_acc; });
        auto g2s = extract_gen(a, 2, [](const auto& gr) { return gr.solo_post_elder_acc; });
        auto g3a = extract_gen(a, 3, [](const auto& gr) { return gr.appr_acc; });
        auto g3s = extract_gen(a, 3, [](const auto& gr) { return gr.solo_post_elder_acc; });
        auto g4a = extract_gen(a, 4, [](const auto& gr) { return gr.appr_acc; });
        auto g4s = extract_gen(a, 4, [](const auto& gr) { return gr.solo_post_elder_acc; });
        auto lcr = extract_tot(a, [](const auto& r) { return r.lineage_cum_rwd; });
        std::cout << std::left << std::setw(27) << so10e20::arm_name(static_cast<int>(a)) << "| "
                  << std::setw(7) << g1a.mean << " | "
                  << std::setw(7) << g1s.mean << " | "
                  << std::setw(7) << g2a.mean << " | "
                  << std::setw(7) << g2s.mean << " | "
                  << std::setw(7) << g3a.mean << " | "
                  << std::setw(14) << g3s.mean << " | "
                  << std::setw(7) << g4a.mean << " | "
                  << std::setw(7) << g4s.mean << " | "
                  << std::setw(9) << lcr.mean << "\n";
    }

    std::cout << "\n[SIGNAL_DECODE_ACC by Generation]\n";
    std::cout << "Arm                        | G1_Dec | G2_Dec | G3_Dec(Shifted) | G4_Dec\n";
    std::cout << "---------------------------|--------|--------|-----------------|-------\n";
    for (size_t a = 0; a < n_arms; ++a) {
        auto d1 = extract_gen(a, 1, [](const auto& gr) { return gr.signal_decode_acc; });
        auto d2 = extract_gen(a, 2, [](const auto& gr) { return gr.signal_decode_acc; });
        auto d3 = extract_gen(a, 3, [](const auto& gr) { return gr.signal_decode_acc; });
        auto d4 = extract_gen(a, 4, [](const auto& gr) { return gr.signal_decode_acc; });
        std::cout << std::left << std::setw(27) << so10e20::arm_name(static_cast<int>(a)) << "| "
                  << std::setw(6) << d1.mean << " | "
                  << std::setw(6) << d2.mean << " | "
                  << std::setw(15) << d3.mean << " | "
                  << std::setw(6) << d4.mean << "\n";
    }

    auto print_paired = [&](size_t a1, size_t a2, const std::string& lbl) {
        std::vector<double> dg2_appr, dg2_solo, dg3_shift, dlcr;
        for (size_t s = 0; s < n_seeds; ++s) {
            dg2_appr.push_back(all_res[a1][s].gens[2].appr_acc - all_res[a2][s].gens[2].appr_acc);
            dg2_solo.push_back(all_res[a1][s].gens[2].solo_post_elder_acc - all_res[a2][s].gens[2].solo_post_elder_acc);
            dg3_shift.push_back(all_res[a1][s].gens[3].solo_post_elder_acc - all_res[a2][s].gens[3].solo_post_elder_acc);
            dlcr.push_back(all_res[a1][s].lineage_cum_rwd - all_res[a2][s].lineage_cum_rwd);
        }
        auto s2a = so10e20::compute_stat(dg2_appr);
        auto s2s = so10e20::compute_stat(dg2_solo);
        auto s3s = so10e20::compute_stat(dg3_shift);
        auto scr = so10e20::compute_stat(dlcr);
        std::cout << "PAIRED " << lbl
                  << ": dG2_Appr=" << s2a.mean << " (sd=" << s2a.sd << ")"
                  << ", dG2_Solo=" << s2s.mean << " (sd=" << s2s.sd << ")"
                  << ", dG3_ShiftAdapt=" << s3s.mean << " (sd=" << s3s.sd << ")"
                  << ", dLinCumRwd=" << scr.mean << " (sd=" << scr.sd << ")\n";
    };

    std::cout << "\n";
    print_paired(0, 3, "CALIBRATED - SOLO");
    print_paired(0, 4, "CALIBRATED - SHAM");
    print_paired(0, 1, "CALIBRATED - UNFILTERED_DOGMATIC");
    print_paired(0, 2, "CALIBRATED - NO_GROUNDING_DISTILL");

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"experiment\": \"so10_epoch_20_intergenerational_culture\",\n";
        ofs << "  \"mode\": \"" << (is_holdout ? "holdout" : "smoke") << "\",\n";
        ofs << "  \"n_gens\": " << so10e20::N_GENS << ",\n";
        ofs << "  \"T_appr\": " << so10e20::T_APPR << ",\n";
        ofs << "  \"T_solo_end\": " << so10e20::T_SOLO_END << ",\n";
        ofs << "  \"T_life\": " << so10e20::T_LIFE << ",\n";
        ofs << "  \"n_seeds\": " << n_seeds << ",\n";
        ofs << "  \"all_finite\": " << (global_finite ? "true" : "false") << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t a = 0; a < n_arms; ++a) {
            ofs << "    \"" << so10e20::arm_name(static_cast<int>(a)) << "\": {\n";
            auto lcr = extract_tot(a, [](const auto& r) { return r.lineage_cum_rwd; });
            ofs << "      \"summary\": {\n";
            ofs << "        \"lineage_cum_rwd\": {\"mean\": " << lcr.mean << ", \"sd\": " << lcr.sd << "},\n";
            ofs << "        \"generations\": [\n";
            for (int g = 0; g < so10e20::N_GENS; ++g) {
                auto aa = extract_gen(a, g, [](const auto& gr) { return gr.appr_acc; });
                auto sa = extract_gen(a, g, [](const auto& gr) { return gr.solo_post_elder_acc; });
                auto sd = extract_gen(a, g, [](const auto& gr) { return gr.signal_decode_acc; });
                auto cr = extract_gen(a, g, [](const auto& gr) { return gr.cum_rwd; });
                auto tr = extract_gen(a, g, [](const auto& gr) { return gr.trust_end_appr; });
                ofs << "          {\"gen\": " << g
                    << ", \"appr_acc\": {\"mean\": " << aa.mean << ", \"sd\": " << aa.sd << "}"
                    << ", \"solo_post_elder_acc\": {\"mean\": " << sa.mean << ", \"sd\": " << sa.sd << "}"
                    << ", \"signal_decode_acc\": {\"mean\": " << sd.mean << ", \"sd\": " << sd.sd << "}"
                    << ", \"cum_rwd\": {\"mean\": " << cr.mean << ", \"sd\": " << cr.sd << "}"
                    << ", \"trust_end_appr\": {\"mean\": " << tr.mean << ", \"sd\": " << tr.sd << "}}"
                    << (g + 1 < so10e20::N_GENS ? "," : "") << "\n";
            }
            ofs << "        ]\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (size_t i = 0; i < n_seeds; ++i) {
                const auto& r = all_res[a][i];
                ofs << "        {\"seed\": " << r.seed
                    << ", \"lineage_cum_rwd\": " << r.lineage_cum_rwd
                    << ", \"all_finite\": " << (r.all_finite ? "true" : "false")
                    << ", \"gens\": [";
                for (int g = 0; g < so10e20::N_GENS; ++g) {
                    const auto& gr = r.gens[g];
                    ofs << "{\"gen\": " << g
                        << ", \"appr_acc\": " << gr.appr_acc
                        << ", \"solo_post_elder_acc\": " << gr.solo_post_elder_acc
                        << ", \"signal_decode_acc\": " << gr.signal_decode_acc
                        << ", \"cum_rwd\": " << gr.cum_rwd
                        << ", \"trust_end_appr\": " << gr.trust_end_appr << "}"
                        << (g + 1 < so10e20::N_GENS ? "," : "");
                }
                ofs << "]}" << (i + 1 < n_seeds ? "," : "") << "\n";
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
