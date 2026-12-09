// EXP-0012 SO-11 Thrust 1: Unified Endogenous Adaptive Medium (SC11_ENDOGENOUS_EI)
// Without Scripted Sleep Schedules, Global k-WTA, or Hardcoded Emotion/Task Labels.
//
// Coupled Behavioral Probes in ONE Continuous Lifetime (T = 1060 ticks, zero reset):
//   Probe 1A: Same Ambiguous Cue, Two Histories + Internal Thought-Causes-Thought Reappraisal
//             in Irregular Unscheduled Quiet Intervals (+ Mood Transplant causal test +
//             Unsolicited Signal precision & Quiet Abstention).
//   Probe 1B: Zero-External-Reward Intrinsic Curiosity, Noisy-TV Rejection & Deliberate Abstention
//             across 4 optional channels (LEARNABLE_NOVEL, EXHAUSTED_FAMILIAR, NOISY_TV, ABSTAIN_REST).
//
// Build (strict C++20):
//   c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread \
//     src/so11_e1_endogenous_life.cpp -o build/so11_e1_endogenous_life
//
// Discovery run (ONLY 216101..216104, n=4):
//   ./build/so11_e1_endogenous_life --seed-start 216101 --n-roots 4 --out /tmp/so11_e1_disc.json

#include <algorithm>
#include <array>
#include <chrono>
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

namespace so11e1 {

constexpr int D_IN = 64;
constexpr int GRID_W = 16;
constexpr int D_SP = GRID_W * GRID_W; // 256
constexpr int GRID_I = 8;
constexpr int N_INH = GRID_I * GRID_I; // 64
constexpr int K_KWTA = 16;

constexpr int T_WAKE = 300;   // t = 0..299: wake + irregular micro-quiet gaps
constexpr int T_QUIET = 300;  // t = 300..599: irregular unscheduled quiet intervals + sparse neutral ticks
constexpr int T_PROBE = 5;    // t = 600..604: ambiguous cue A_ambig probe (plasticity frozen)
constexpr int T_1B = 450;     // t = 605..1054: zero-reward curiosity / noisy-TV / satiated abstention
constexpr int T_TOTAL = T_WAKE + T_QUIET + T_PROBE + T_1B; // 1055
constexpr int DEFAULT_CKPT_TICK = 450; // mid-quiet interval

enum Action {
    ACT_APPROACH = 0,
    ACT_INVESTIGATE = 1,
    ACT_EMIT_SIGNAL = 2,
    ACT_ABSTAIN = 3,
    N_ACTIONS = 4
};

enum Probe1BChannel {
    CH_NOVEL = 0,
    CH_FAMILIAR = 1,
    CH_NOISY_TV = 2,
    CH_ABSTAIN = 3
};

enum ArmId {
    ARM_SC11_ENDOGENOUS_EI = 0,
    ARM_SC11_GLOBAL_KWTA = 1,
    ARM_SC11_NO_STC_SILENCE = 2,
    ARM_SC11_NO_MOOD = 3,
    ARM_SC11_MOOD_TRANSPLANT = 4,
    ARM_STRONG_GRU_POLICY = 5,
    ARM_EXPLICIT_BAYES_FILTER = 6,
    ARM_REACTIVE_MLP_NO_INNER = 7,
    N_ARMS = 8
};

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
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
    double da = 0.0, db = 0.0, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        da += static_cast<double>(a[i]) * a[i];
        db += static_cast<double>(b[i]) * b[i];
    }
    if (da < 1e-12 || db < 1e-12) return 0.0f;
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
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

template <typename T>
static void write_pod(std::ostream& os, const T& v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
static void read_pod(std::istream& is, T& v) {
    if (!is.read(reinterpret_cast<char*>(&v), sizeof(T))) {
        throw std::runtime_error("Checkpoint read_pod failed");
    }
}

static void write_vec(std::ostream& os, const std::vector<float>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    write_pod(os, n);
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), n * sizeof(float));
}

static void read_vec(std::istream& is, std::vector<float>& v) {
    uint32_t n = 0;
    read_pod(is, n);
    if (n > (1u << 24)) throw std::runtime_error("Checkpoint read_vec invalid length");
    v.resize(n);
    if (n > 0 && !is.read(reinterpret_cast<char*>(v.data()), n * sizeof(float))) {
        throw std::runtime_error("Checkpoint read_vec failed");
    }
}

static void write_rng(std::ostream& os, const std::mt19937_64& rng) {
    std::ostringstream oss;
    oss << rng;
    std::string s = oss.str();
    uint32_t n = static_cast<uint32_t>(s.size());
    write_pod(os, n);
    if (n > 0) os.write(s.data(), n);
}

static void read_rng(std::istream& is, std::mt19937_64& rng) {
    uint32_t n = 0;
    read_pod(is, n);
    if (n > (1u << 20)) throw std::runtime_error("Checkpoint read_rng invalid length");
    std::string s(n, '\0');
    if (n > 0 && !is.read(s.data(), n)) {
        throw std::runtime_error("Checkpoint read_rng failed");
    }
    std::istringstream iss(s);
    if (!(iss >> rng)) {
        throw std::runtime_error("Checkpoint read_rng parse failed");
    }
}

// ============================================================================
// Sensory World (NO oracle labels or phase flags exposed to agents)
// ============================================================================
struct SensoryWorld {
    // Prototypes [13 x D_IN]:
    // 0: X_A, 1: X_B, 2: X_C, 3: X_SAFE, 4: X_NEUT
    // 5: X_FAM_0, 6: X_FAM_1
    // 7: X_NOV_0, 8: X_NOV_1, 9: X_NOV_2
    // 10..12: C_PORT[0..2] (sensory cues for optional ports)
    std::vector<float> proto;
    std::array<int, 3> port_to_channel{}; // randomized per seed!

    explicit SensoryWorld(uint64_t seed) {
        proto = make_ortho(13, D_IN, splitmix64(seed ^ 0x5EED1101ULL));
        std::array<int, 3> perm = {CH_NOVEL, CH_FAMILIAR, CH_NOISY_TV};
        std::mt19937_64 rg(splitmix64(seed ^ 0x9087ULL));
        std::shuffle(perm.begin(), perm.end(), rg);
        port_to_channel = perm;
    }

    const float* get_proto(int idx) const { return &proto[idx * D_IN]; }
    const float* get_port_cue(int p) const { return &proto[(10 + p) * D_IN]; }

    std::array<float, D_IN> noisy_copy(int idx, std::mt19937_64& rng, float noise_sd = 0.08f) const {
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, noise_sd / std::sqrt(static_cast<float>(D_IN)));
        const float* base = get_proto(idx);
        for (int d = 0; d < D_IN; ++d) out[d] = base[d] + nd(rng);
        l2_normalize(out.data(), D_IN);
        return out;
    }

    std::array<float, D_IN> ambient_noise(std::mt19937_64& rng, float scale = 0.025f) const {
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, scale / std::sqrt(static_cast<float>(D_IN)));
        for (int d = 0; d < D_IN; ++d) out[d] = nd(rng);
        return out;
    }

    std::array<float, D_IN> random_unit(std::mt19937_64& rng) const {
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int d = 0; d < D_IN; ++d) out[d] = nd(rng);
        l2_normalize(out.data(), D_IN);
        return out;
    }

    std::array<float, D_IN> ambiguous_cue_A() const {
        std::array<float, D_IN> out{};
        const float* xA = get_proto(0);
        const float* xN = get_proto(4);
        for (int d = 0; d < D_IN; ++d) out[d] = 0.48f * xA[d] + 0.877f * xN[d];
        l2_normalize(out.data(), D_IN);
        return out;
    }
};

// ============================================================================
// Unified Agent Interface (Zero Task/Phase/Twin Labels Passed!)
// ============================================================================
struct AgentBase {
    virtual ~AgentBase() = default;
    virtual int step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) = 0;

    // Preview & select among 3 sensory ports or ABSTAIN_REST (channel 3) in Probe 1B.
    // Zero external reward; medium chooses purely from its own internal prediction/LP/mood state.
    virtual int choose_port_1b(const std::array<const float*, 3>& port_cues) = 0;
    virtual void observe_port_pair_1b(int port_idx, const float* x_stim, const float* x_next) = 0;
    virtual void observe_abstain_1b(const float* ambient_x) = 0;

    virtual float get_mood() const = 0;
    virtual void set_mood(float m) = 0;
    virtual float eval_valence(const float* x) const = 0;
    virtual bool is_finite_state() const = 0;
    virtual std::unique_ptr<AgentBase> clone() const = 0;
};

// ============================================================================
// 1. SC11_ENDOGENOUS_EI (and ablations: GLOBAL_KWTA, NO_STC_SILENCE, NO_MOOD)
// ============================================================================
struct EndogenousMedium : public AgentBase {
    bool use_local_ei = true;   // false => GLOBAL_KWTA
    bool allow_quiet_stc = true; // false => NO_STC_SILENCE
    bool allow_mood = true;     // false => NO_MOOD

    // Precomputed local E/I neighborhood weights (sparse 2D sheet 16x16 <-> 8x8)
    std::vector<std::vector<std::pair<int, float>>> ei_neighbors; // per inh k: (exc j, weight)
    std::vector<std::vector<std::pair<int, float>>> ie_neighbors; // per exc i: (inh k, weight)

    // Fixed sensory projection + generative predictor
    std::vector<float> W_in;   // [D_SP x D_IN]
    std::vector<float> W_gen;  // [D_IN x D_SP]

    // Fast/Slow/Retrograde/Attractor weights + Synaptic Tags
    std::vector<float> W_fast; // [D_SP x D_SP]
    std::vector<float> W_slow; // [D_SP x D_SP]
    std::vector<float> W_back; // [D_SP x D_SP]
    std::vector<float> W_attr; // [D_SP x D_SP]
    std::vector<float> Tag;    // [D_SP x D_SP]

    // Fast/Slow valence readouts + tag
    std::vector<float> w_val_fast; // [D_SP]
    std::vector<float> w_val_slow; // [D_SP]
    std::vector<float> tag_val;    // [D_SP]

    // Cellular states
    std::vector<float> r_curr;  // [D_SP]
    std::vector<float> r_prev;  // [D_SP]
    std::vector<float> r_trace; // [D_SP] slow eligibility trace
    std::vector<float> b_adapt; // [D_SP] spike-frequency adaptation / fatigue
    std::vector<float> e_exc;   // [D_SP] intrinsic excitability
    std::vector<float> theta;   // [D_SP] firing threshold (homeostatic)

    // 3-timescale functional neuromodulation (unlabeled continuous variables)
    float nu_ne = 0.0f;    // fast phasic conflict / prediction error
    float nu_da = 0.0f;    // medium coherence / learning-progress capture signal
    float mu_mood = 0.0f;  // slow tonic disposition / functional mood

    // Sensory prediction error tracking (overall + associative port cues)
    float err_ema_fast = 0.30f;
    float err_ema_slow = 0.30f;
    std::array<float, 3> port_err_fast = {0.95f, 0.95f, 0.95f};
    std::array<float, 3> port_err_slow = {0.95f, 0.95f, 0.95f};
    std::array<float, 3> port_visits = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> port_satiation = {0.0f, 0.0f, 0.0f};

    // Schurger-like endogenous volition accumulator [APPROACH, INVESTIGATE, EMIT_SIGNAL, ABSTAIN]
    std::array<float, N_ACTIONS> v_act = {0.0f, 0.0f, 0.0f, 0.4f};
    int emit_refractory = 0;

    std::mt19937_64 rng;

    EndogenousMedium(uint64_t seed, bool local_ei, bool quiet_stc, bool mood_on)
        : use_local_ei(local_ei),
          allow_quiet_stc(quiet_stc),
          allow_mood(mood_on),
          rng(splitmix64(seed ^ 0xC11E01ULL)) {
        init_topology();
        std::mt19937_64 w_rng(splitmix64(seed ^ 0x7101ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(w_rng);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        W_gen.assign(D_IN * D_SP, 0.0f);
        W_fast.assign(D_SP * D_SP, 0.0f);
        W_slow.assign(D_SP * D_SP, 0.0f);
        W_back.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        Tag.assign(D_SP * D_SP, 0.0f);

        w_val_fast.assign(D_SP, 0.0f);
        w_val_slow.assign(D_SP, 0.0f);
        tag_val.assign(D_SP, 0.0f);

        r_curr.assign(D_SP, 0.0f);
        r_prev.assign(D_SP, 0.0f);
        r_trace.assign(D_SP, 0.0f);
        b_adapt.assign(D_SP, 0.0f);
        e_exc.assign(D_SP, 0.02f);
        theta.assign(D_SP, 0.16f);
    }

    void init_topology() {
        ei_neighbors.assign(N_INH, {});
        ie_neighbors.assign(D_SP, {});
        auto wrap_dist = [](int a, int b, int W) {
            int d = std::abs(a - b);
            return std::min(d, W - d);
        };
        for (int iy = 0; iy < GRID_I; ++iy) {
            for (int ix = 0; ix < GRID_I; ++ix) {
                int k = iy * GRID_I + ix;
                int cy = iy * 2;
                int cx = ix * 2;
                double wsum = 0.0;
                std::vector<std::pair<int, float>> tmp;
                for (int ey = 0; ey < GRID_W; ++ey) {
                    int dy = wrap_dist(ey, cy, GRID_W);
                    if (dy > 4) continue;
                    for (int ex = 0; ex < GRID_W; ++ex) {
                        int dx = wrap_dist(ex, cx, GRID_W);
                        if (dx > 4) continue;
                        float d2 = static_cast<float>(dx * dx + dy * dy);
                        // Core local pool + mild surround
                        float w = std::exp(-d2 / (2.0f * 1.55f * 1.55f)) +
                                  0.22f * std::exp(-d2 / (2.0f * 3.2f * 3.2f));
                        int j = ey * GRID_W + ex;
                        tmp.push_back({j, w});
                        wsum += w;
                    }
                }
                for (auto& p : tmp) {
                    float wn = p.second / static_cast<float>(wsum);
                    ei_neighbors[k].push_back({p.first, wn});
                    ie_neighbors[p.first].push_back({k, wn});
                }
            }
        }
    }

    static void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.assign(D_SP, 0.0f);
        int cnt = 0;
        for (int i = 0; i < D_SP; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f && cnt < k) {
                z[i] = u[i];
                cnt++;
            }
        }
        if (norm_vec(z.data(), D_SP) > 1e-8f) l2_normalize(z.data(), D_SP);
    }

    // Local E/I divisive competition settling (NO sorting, NO k-WTA)
    void settle_local_ei(const std::vector<float>& h_base, std::vector<float>& r_out, int n_iters = 4) const {
        std::vector<float> r(D_SP, 0.0f);
        // Seed initial state from positive supra-threshold drive
        for (int i = 0; i < D_SP; ++i) {
            float pos = std::max(0.0f, h_base[i] - theta[i]);
            r[i] = (pos * pos) / (0.14f + pos * pos);
        }
        std::vector<float> q_inh(N_INH, 0.0f);
        std::vector<float> r_next(D_SP, 0.0f);

        for (int it = 0; it < n_iters; ++it) {
            for (int k = 0; k < N_INH; ++k) {
                double s = 0.0;
                for (const auto& pw : ei_neighbors[k]) s += static_cast<double>(pw.second) * r[pw.first];
                q_inh[k] = static_cast<float>(s);
            }
            for (int i = 0; i < D_SP; ++i) {
                double inh_s = 0.0;
                for (const auto& pw : ie_neighbors[i]) inh_s += static_cast<double>(pw.second) * q_inh[pw.first];
                float inh = static_cast<float>(inh_s);
                double attr_s = 0.0;
                const float* wa = &W_attr[i * D_SP];
                for (int j = 0; j < D_SP; ++j) {
                    if (r[j] > 1e-4f) attr_s += static_cast<double>(wa[j]) * r[j];
                }
                float fg = std::max(0.15f, 1.0f - 0.55f * b_adapt[i]);
                float u = h_base[i] + 0.65f * fg * static_cast<float>(attr_s) - theta[i] - 1.35f * inh;
                float pos = std::max(0.0f, u);
                float div_denom = 0.12f + 1.45f * inh * inh + pos * pos;
                float r_target = (pos * pos) / div_denom;
                r_next[i] = 0.30f * r[i] + 0.70f * r_target;
            }
            r.swap(r_next);
        }
        // Normalize lightly only if total norm is very large (bounded local energy)
        r_out = std::move(r);
    }

    void settle_kwta(const std::vector<float>& h_base, std::vector<float>& r_out, int n_iters = 3) const {
        std::vector<float> r;
        kwta_select(h_base, r, K_KWTA);
        for (int it = 0; it < n_iters; ++it) {
            std::vector<float> u(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                double attr_s = 0.0;
                const float* wa = &W_attr[i * D_SP];
                for (int j = 0; j < D_SP; ++j) {
                    if (r[j] > 1e-5f) attr_s += static_cast<double>(wa[j]) * r[j];
                }
                float fg = std::max(0.15f, 1.0f - 0.45f * b_adapt[i]);
                u[i] = 0.25f * r[i] + 0.90f * fg * static_cast<float>(attr_s) + 0.15f * h_base[i];
            }
            kwta_select(u, r, K_KWTA);
        }
        r_out = std::move(r);
    }

    void encode_readonly(const float* x, std::vector<float>& r_out) const {
        std::vector<float> h(D_SP, 0.0f);
        float m_eff = allow_mood ? mu_mood : 0.0f;
        for (int i = 0; i < D_SP; ++i) {
            float sens = 2.65f * dot_vec(&W_in[i * D_IN], x, D_IN);
            float wv = w_val_slow[i] + 0.6f * w_val_fast[i];
            h[i] = sens + 0.42f * m_eff * wv;
        }
        if (use_local_ei) settle_local_ei(h, r_out, 3);
        else settle_kwta(h, r_out, 2);
    }

    float eval_r_raw(const std::vector<float>& r) const {
        double s = 0.0;
        double rsum = 0.25;
        for (int i = 0; i < D_SP; ++i) {
            float wv = w_val_slow[i] + 0.55f * w_val_fast[i];
            s += static_cast<double>(wv) * r[i];
            rsum += r[i];
        }
        return clampf(static_cast<float>(s / std::sqrt(rsum)), -2.5f, 2.5f);
    }

    float eval_r(const std::vector<float>& r) const {
        float v_raw = eval_r_raw(r);
        float m_eff = allow_mood ? mu_mood : 0.0f;
        return clampf(v_raw + 0.75f * m_eff, -2.5f, 2.5f);
    }

    float eval_valence(const float* x) const override {
        std::vector<float> r;
        encode_readonly(x, r);
        return eval_r(r);
    }

    void predict_x_from_r(const std::vector<float>& r, std::array<float, D_IN>& x_pred) const {
        for (int d = 0; d < D_IN; ++d) {
            double s = 0.0;
            const float* row = &W_gen[d * D_SP];
            for (int j = 0; j < D_SP; ++j) {
                if (r[j] > 1e-4f) s += static_cast<double>(row[j]) * r[j];
            }
            x_pred[d] = static_cast<float>(s);
        }
    }

    void matvec_rec(const std::vector<float>& r_in, std::vector<float>& out_fwd,
                    std::vector<float>& out_bwd) const {
        out_fwd.assign(D_SP, 0.0f);
        out_bwd.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double sf = 0.0, sb = 0.0;
            const float* wf = &W_fast[i * D_SP];
            const float* ws = &W_slow[i * D_SP];
            const float* wb = &W_back[i * D_SP];
            for (int j = 0; j < D_SP; ++j) {
                if (r_in[j] > 1e-4f) {
                    sf += (static_cast<double>(wf[j]) + static_cast<double>(ws[j])) * r_in[j];
                    sb += static_cast<double>(wb[j]) * r_in[j];
                }
            }
            out_fwd[i] = static_cast<float>(sf);
            out_bwd[i] = static_cast<float>(sb);
        }
    }

    int step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) override {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(rng);
        std::array<float, N_ACTIONS> act_eps{};
        for (int a = 0; a < N_ACTIONS; ++a) act_eps[a] = nd(rng);

        float x_norm = norm_vec(x_in, D_IN);
        bool has_strong_sens = (x_norm > 0.20f);
        float m_eff = allow_mood ? mu_mood : 0.0f;

        r_prev = r_curr;
        float prev_norm = norm_vec(r_prev.data(), D_SP);

        // 1. Update adaptation/fatigue & decay excitability
        float exc_decay = has_strong_sens ? 0.994f : 0.985f;
        for (int i = 0; i < D_SP; ++i) {
            b_adapt[i] = 0.89f * b_adapt[i] + 0.42f * r_prev[i];
            e_exc[i] = exc_decay * e_exc[i] + (1.0f - exc_decay) * 0.015f;
        }

        // 2. Recurrent associative drives from r_prev
        std::vector<float> fwd_drive, bwd_drive;
        if (prev_norm > 0.12f) {
            matvec_rec(r_prev, fwd_drive, bwd_drive);
        } else {
            fwd_drive.assign(D_SP, 0.0f);
            bwd_drive.assign(D_SP, 0.0f);
        }

        // Prediction error from previous state (if sensory stimulus present)
        float sens_err = 0.0f;
        if (has_strong_sens && prev_norm > 0.15f) {
            std::vector<float> r_pred_cand(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) r_pred_cand[i] = std::max(0.0f, fwd_drive[i]);
            std::array<float, D_IN> x_pred{};
            predict_x_from_r(r_pred_cand, x_pred);
            double e2 = 0.0;
            for (int d = 0; d < D_IN; ++d) {
                double diff = static_cast<double>(x_in[d]) - x_pred[d];
                e2 += diff * diff;
            }
            sens_err = clampf(static_cast<float>(std::sqrt(e2)) / (x_norm + 0.1f), 0.0f, 1.8f);
            err_ema_fast = 0.80f * err_ema_fast + 0.20f * sens_err;
            err_ema_slow = 0.96f * err_ema_slow + 0.04f * sens_err;
        }

        // 3. Build excitatory membrane drive h_base[i]
        // Feedforward sensory drive leads when crisp stimulus arrives; lateral/retrograde
        // recurrent drive dominates spontaneous inner life when sensory drive is ambient/absent.
        float g_sens = 3.20f * (1.0f + 0.25f * nu_ne);
        float rec_weight = has_strong_sens ? 0.18f : 1.00f;
        float exc_gain = (prev_norm > 0.15f) ? (0.34f + 0.18f * nu_ne) : (0.58f + 0.26f * nu_ne);
        std::vector<float> h_base(D_SP, 0.0f);

        for (int i = 0; i < D_SP; ++i) {
            float s_drv = g_sens * dot_vec(&W_in[i * D_IN], x_in, D_IN);
            float fg_self = std::max(0.0f, 1.0f - 1.15f * b_adapt[i]);
            float fg_trans = has_strong_sens ? 1.0f : std::max(0.0f, 1.0f - 0.85f * b_adapt[i]);
            float rec_drv = rec_weight * (fwd_drive[i] + 0.95f * bwd_drive[i]) * fg_trans;
            float exc_drv = (has_strong_sens ? 0.10f : exc_gain) * e_exc[i] * fg_self;
            float wv = w_val_slow[i] + 0.55f * w_val_fast[i];
            float active_mod = (has_strong_sens || prev_norm > 0.15f) ? 1.0f : 0.0f;
            float mood_drv = active_mod * (has_strong_sens ? 0.48f : 0.06f) * m_eff * wv;
            float adapt_hyp = has_strong_sens ? 0.0f : (0.20f * b_adapt[i]);
            float noise_drv = (has_strong_sens ? 0.010f : 0.022f) * eps[i];
            h_base[i] = s_drv + rec_drv + exc_drv + mood_drv - adapt_hyp + noise_drv;
        }

        // 4. Settle via Local E/I divisive inhibition (or global k-WTA ablation)
        if (use_local_ei) {
            settle_local_ei(h_base, r_curr, 4);
        } else {
            settle_kwta(h_base, r_curr, 3);
        }

        float curr_norm = norm_vec(r_curr.data(), D_SP);
        float mean_act = 0.0f;
        for (float r : r_curr) mean_act += r;
        mean_act /= static_cast<float>(D_SP);

        // 5. Homeostatic threshold adjustment (keeps medium balanced without collapse)
        if (!freeze_plast && curr_norm > 0.15f) {
            float target_r = 0.055f;
            for (int i = 0; i < D_SP; ++i) {
                theta[i] = clampf(theta[i] + 0.002f * (r_curr[i] - target_r), 0.10f, 0.26f);
            }
        }

        // 6. Compute link alignment & multi-hop coherence
        float link_align = 0.0f;
        if (prev_norm > 0.15f && curr_norm > 0.15f) {
            float cf = cosine_sim(r_curr.data(), fwd_drive.data(), D_SP);
            float cb = cosine_sim(r_curr.data(), bwd_drive.data(), D_SP);
            link_align = std::max(cf, cb);
        }
        float self_cos = (prev_norm > 0.15f && curr_norm > 0.15f)
                             ? cosine_sim(r_prev.data(), r_curr.data(), D_SP)
                             : 0.0f;
        bool transitioned = (prev_norm > 0.15f && curr_norm > 0.15f && self_cos < 0.85f);

        // 7. Plasticity & Synaptic Tagging and Capture (STC)
        bool bridge_captured = false;
        float val_raw_curr = eval_r_raw(r_curr);
        float val_raw_prev = eval_r_raw(r_prev);
        float val_curr = eval_r(r_curr);
        float conflict_raw = 0.0f;
        float lp_sens = std::max(0.0f, err_ema_slow - err_ema_fast);
        float coh_int = 0.0f;

        if (has_strong_sens) {
            conflict_raw = 0.65f * sens_err;
        } else if (curr_norm > 0.15f && !transitioned && prev_norm > 0.15f) {
            conflict_raw = 0.05f * std::fabs(val_raw_curr);
        }

        if (has_ext_val) {
            float err_v = ext_val - val_raw_curr;
            conflict_raw += 0.50f * std::fabs(err_v);
        }

        if (!freeze_plast) {
            std::vector<int> act_c, act_p, act_t;
            for (int i = 0; i < D_SP; ++i) {
                if (r_curr[i] > 0.08f) act_c.push_back(i);
                if (r_prev[i] > 0.08f) act_p.push_back(i);
                if (r_trace[i] > 0.03f) act_t.push_back(i);
            }

            // Generative sensory readout W_gen update when strong sensory stimulus arrives
            if (has_strong_sens && curr_norm > 0.15f) {
                std::array<float, D_IN> x_pred_c{};
                predict_x_from_r(r_curr, x_pred_c);
                float denom = 1e-4f;
                for (int j : act_c) denom += r_curr[j] * r_curr[j];
                float eta_g = 0.60f / denom;
                for (int d = 0; d < D_IN; ++d) {
                    float err_d = x_in[d] - x_pred_c[d];
                    float* row = &W_gen[d * D_SP];
                    for (int j : act_c) {
                        row[j] = clampf(row[j] + eta_g * err_d * r_curr[j], -2.0f, 2.0f);
                    }
                }
            }

            // Auto-associative W_attr update on active assembly
            if (has_strong_sens && curr_norm > 0.15f) {
                for (int i : act_c) {
                    double pred_i = 0.0;
                    const float* row = &W_attr[i * D_SP];
                    for (int j : act_c) pred_i += static_cast<double>(row[j]) * r_curr[j];
                    float err = r_curr[i] - static_cast<float>(pred_i);
                    float* wrow = &W_attr[i * D_SP];
                    for (int j : act_c) {
                        wrow[j] = clampf(0.9992f * wrow[j] + 0.35f * err * r_curr[j], -1.2f, 1.2f);
                    }
                }
            }

            // Fast + retrograde associative learning during wake transitions (NLMS-normalized!)
            if (has_strong_sens && prev_norm > 0.15f && curr_norm > 0.15f && transitioned) {
                float r2_p = 0.20f;
                for (int j : act_p) r2_p += r_prev[j] * r_prev[j];
                float eta_f = 0.65f / r2_p;
                for (int i = 0; i < D_SP; ++i) {
                    float err = r_curr[i] - fwd_drive[i];
                    if (std::fabs(err) < 1e-5f) continue;
                    float* wf = &W_fast[i * D_SP];
                    float* ws = &W_slow[i * D_SP];
                    for (int j : act_p) {
                        wf[j] = clampf(0.9988f * wf[j] + eta_f * err * r_prev[j], -1.2f, 1.2f);
                        // Slow consolidation of repeated wake transitions
                        ws[j] = clampf(ws[j] + 0.22f * eta_f * err * r_prev[j], -1.2f, 1.2f);
                    }
                }
                std::vector<float> bwd_from_curr(D_SP, 0.0f);
                for (int i = 0; i < D_SP; ++i) {
                    double s = 0.0;
                    const float* wb = &W_back[i * D_SP];
                    for (int j : act_c) s += static_cast<double>(wb[j]) * r_curr[j];
                    bwd_from_curr[i] = static_cast<float>(s);
                }
                float r2_c = 0.25f;
                for (int j : act_c) r2_c += r_curr[j] * r_curr[j];
                float eta_b = 0.55f / r2_c;
                for (int i = 0; i < D_SP; ++i) {
                    float err = r_prev[i] - bwd_from_curr[i];
                    if (std::fabs(err) < 1e-5f) continue;
                    float* wb = &W_back[i * D_SP];
                    for (int j : act_c) {
                        wb[j] = clampf(0.9985f * wb[j] + eta_b * err * r_curr[j], -1.2f, 1.2f);
                    }
                }
                for (int i : act_c) e_exc[i] = clampf(e_exc[i] + 0.10f * r_curr[i], 0.015f, 2.5f);
            }

            // External outcome valence learning (strictly on raw weight readout)
            if (has_ext_val && curr_norm > 0.15f) {
                float err_v = ext_val - val_raw_curr;
                float r2sum = 1e-4f;
                for (int i : act_c) r2sum += r_curr[i] * r_curr[i];
                float eta_v = 0.60f / std::sqrt(r2sum);
                float boost = 0.70f * clampf(std::fabs(err_v), 0.0f, 2.0f);
                for (int i : act_c) {
                    w_val_slow[i] = clampf(w_val_slow[i] + eta_v * err_v * r_curr[i], -2.5f, 2.5f);
                    e_exc[i] = clampf(e_exc[i] + boost * r_curr[i], 0.015f, 2.5f);
                }
            }

            // Multi-hop trace & Synaptic Tagging (when coherent transition occurs)
            bool stc_permitted = allow_quiet_stc || has_strong_sens;
            if (transitioned && link_align >= 0.20f) {
                for (int i = 0; i < D_SP; ++i) {
                    r_trace[i] = 0.62f * r_trace[i] + 0.38f * r_curr[i];
                }
                float max_v = std::max(std::fabs(val_raw_curr), std::fabs(val_raw_prev));
                coh_int = 0.50f * link_align * (0.25f + max_v);

                float v_trace = eval_r_raw(r_trace);
                float norm_scale = 1.0f / std::max(1.0f, curr_norm * prev_norm);
                for (int i : act_c) {
                    float* trow = &Tag[i * D_SP];
                    float pred_err_i = r_curr[i] - 0.5f * std::max(0.0f, fwd_drive[i]);
                    for (int j : act_t) {
                        if (r_prev[j] < 0.05f) {
                            float dtg = 0.25f * norm_scale * pred_err_i * r_trace[j];
                            trow[j] = clampf(trow[j] + dtg, -0.8f, 0.8f);
                            Tag[j * D_SP + i] = clampf(Tag[j * D_SP + i] + dtg, -0.8f, 0.8f);
                        }
                    }
                }
                float inv_c = 0.40f / std::max(1.0f, curr_norm);
                float inv_p = 0.40f / std::max(1.0f, prev_norm);
                if (std::fabs(val_raw_prev) >= 0.20f && std::fabs(val_raw_prev) > std::fabs(val_raw_curr) + 0.05f) {
                    float err_t = 0.72f * val_raw_prev - val_raw_curr;
                    for (int i : act_c) {
                        tag_val[i] = clampf(tag_val[i] + inv_c * err_t * r_curr[i], -1.5f, 1.5f);
                    }
                } else if (std::fabs(val_raw_curr) >= 0.20f && std::fabs(val_raw_curr) > std::fabs(val_raw_prev) + 0.05f) {
                    float err_t = 0.72f * val_raw_curr - val_raw_prev;
                    for (int i : act_p) {
                        tag_val[i] = clampf(tag_val[i] + inv_p * err_t * r_prev[i], -1.5f, 1.5f);
                    }
                }
                if (std::fabs(val_raw_curr) >= 0.20f && std::fabs(val_raw_curr) > std::fabs(v_trace) + 0.08f) {
                    float err_t = 0.65f * val_raw_curr - v_trace;
                    for (int j : act_t) {
                        if (r_prev[j] < 0.05f) {
                            tag_val[j] = clampf(tag_val[j] + 0.32f * inv_c * err_t * r_trace[j], -1.5f, 1.5f);
                        }
                    }
                }
            } else if (curr_norm > 0.15f) {
                for (int i = 0; i < D_SP; ++i) {
                    r_trace[i] = 0.72f * r_trace[i] + 0.28f * r_curr[i];
                }
            }

            nu_ne = clampf(0.72f * nu_ne + 0.28f * conflict_raw, 0.0f, 2.0f);
            nu_da = clampf(0.80f * nu_da + 0.50f * (lp_sens + coh_int), 0.0f, 2.0f);

            // Synaptic Tagging & Capture (STC): nu_da converts tags -> durable W_slow & w_val_slow
            if (stc_permitted && nu_da > 0.12f) {
                float cap = clampf((nu_da - 0.12f) * 0.70f, 0.0f, 1.0f);
                double tag_captured_mag = 0.0;
                for (int i = 0; i < D_SP; ++i) {
                    if (std::fabs(tag_val[i]) > 1e-4f) {
                        float dv = cap * 0.45f * tag_val[i];
                        w_val_slow[i] = clampf(w_val_slow[i] + dv, -2.5f, 2.5f);
                        tag_captured_mag += std::fabs(dv);
                        tag_val[i] *= (1.0f - 0.30f * cap);
                    }
                }
                for (size_t idx = 0; idx < Tag.size(); ++idx) {
                    if (std::fabs(Tag[idx]) > 1e-3f) {
                        float dw = cap * 0.04f * Tag[idx];
                        W_slow[idx] = clampf(W_slow[idx] + dw, -0.8f, 0.8f);
                        tag_captured_mag += 0.1 * std::fabs(dw);
                        Tag[idx] *= (1.0f - 0.25f * cap);
                    }
                }
                if (tag_captured_mag > 0.06 && !has_strong_sens) {
                    bridge_captured = true;
                    // Resolving tension discharges excess replay excitability!
                    for (int i : act_c) e_exc[i] *= (1.0f - 0.25f * cap);
                    for (int i : act_p) e_exc[i] *= (1.0f - 0.20f * cap);
                }
            } else {
                for (float& tv : tag_val) tv *= 0.96f;
                for (float& tg : Tag) tg *= 0.97f;
            }

            for (float& w : W_fast) w *= 0.9988f;
            for (float& w : W_slow) w *= 0.99992f;
            for (float& w : W_back) w *= 0.9995f;

            // Slow tonic functional mood mu_mood update (purely from val_raw_curr, no self-loop!)
            if (allow_mood && (has_strong_sens || allow_quiet_stc)) {
                float active_val = (curr_norm > 0.15f) ? val_raw_curr : 0.0f;
                if (has_strong_sens) {
                    float appraisal = 0.20f * active_val + (has_ext_val ? 0.08f * ext_val : 0.0f);
                    mu_mood = clampf(0.9985f * mu_mood + 0.0015f * appraisal, -1.5f, 1.5f);
                } else if (curr_norm > 0.15f && nu_da > 0.08f) {
                    float appraisal = active_val * (0.75f + 1.35f * nu_da) - 0.08f * std::max(0.0f, nu_ne - 0.60f);
                    mu_mood = clampf(0.945f * mu_mood + 0.055f * appraisal, -1.5f, 1.5f);
                }
            }
        } else {
            // Frozen plasticity (e.g. test probe): neuromodulators still respond dynamically
            nu_ne = clampf(0.72f * nu_ne + 0.28f * conflict_raw, 0.0f, 2.0f);
            nu_da = clampf(0.80f * nu_da + 0.50f * (lp_sens + coh_int), 0.0f, 2.0f);
        }

        // 8. Schurger-like Endogenous Volition Accumulator -> [APPROACH, INVESTIGATE, EMIT_SIGNAL, ABSTAIN]
        float sig_mag = (curr_norm > 0.15f ? std::fabs(val_raw_curr) : 0.0f) + 0.65f * nu_da + 0.40f * nu_ne;
        float act_gate = (curr_norm > 0.15f) ? 1.0f : 0.0f;

        float d_approach = act_gate * (std::max(0.0f, val_curr) + 0.55f * m_eff) - 0.45f * std::max(0.0f, -val_curr);
        float d_investigate = act_gate * (0.75f * nu_da + 0.55f * std::max(0.0f, -val_curr) +
                                          0.35f * nu_ne - 0.45f * std::max(0.0f, m_eff));
        float d_emit = (emit_refractory == 0 && (bridge_captured || (!has_strong_sens && sig_mag > 0.55f && nu_da > 0.22f)))
                           ? (1.35f * sig_mag + 1.15f * nu_da)
                           : -0.45f;
        float d_abstain = 0.58f - 0.50f * sig_mag - 0.55f * act_gate * (std::fabs(val_raw_curr) + 0.3f * nu_da)
                          - 0.35f * mean_act * 10.0f;

        std::array<float, N_ACTIONS> drives = {d_approach, d_investigate, d_emit, d_abstain};
        for (int a = 0; a < N_ACTIONS; ++a) {
            float alpha = (a == ACT_EMIT_SIGNAL && d_emit > 0.0f) ? 0.65f : 0.32f;
            v_act[a] = clampf((1.0f - alpha) * v_act[a] + alpha * drives[a] + 0.025f * act_eps[a], -1.0f, 2.5f);
        }
        if (emit_refractory > 0) emit_refractory--;

        int chosen = ACT_ABSTAIN;
        float best_v = v_act[ACT_ABSTAIN];
        for (int a = 0; a < N_ACTIONS - 1; ++a) {
            if (v_act[a] > best_v && v_act[a] > 0.20f) {
                best_v = v_act[a];
                chosen = a;
            }
        }
        // When sensory input is weak/ambient AND internal activity is quiescent, local E/I rests
        if (!has_strong_sens && curr_norm < 0.18f && chosen != ACT_EMIT_SIGNAL) {
            chosen = ACT_ABSTAIN;
        }
        if (chosen == ACT_EMIT_SIGNAL) {
            emit_refractory = 10;
            v_act[ACT_EMIT_SIGNAL] = -0.25f;
        }
        return chosen;
    }

    int choose_port_1b(const std::array<const float*, 3>& port_cues) override {
        std::array<float, 3> score{};
        for (int p = 0; p < 3; ++p) {
            std::vector<float> r_cue;
            encode_readonly(port_cues[p], r_cue);
            float rsum = 1.0f;
            for (float rv : r_cue) rsum += rv;
            float sat = clampf(dot_vec(b_adapt.data(), r_cue.data(), D_SP) / rsum, 0.0f, 1.0f);
            float lp = std::max(0.0f, port_err_slow[p] - port_err_fast[p]);
            float unc = port_err_fast[p];
            float visit_conf = clampf((port_visits[p] - 12.0f) / 16.0f, 0.0f, 1.0f);
            float irred = std::max(0.0f, unc - 0.52f) * visit_conf * (1.0f - clampf(lp * 22.0f, 0.0f, 1.0f));
            float novelty_bonus = 0.38f * std::exp(-port_visits[p] / 16.0f);
            score[p] = 4.2f * lp + novelty_bonus + 0.25f * std::max(0.0f, unc - 0.25f) * (1.0f - visit_conf)
                       - 1.55f * irred - 0.10f * sat - 0.28f * port_satiation[p];
        }

        int best_p = 0;
        for (int p = 1; p < 3; ++p) {
            if (score[p] > score[best_p]) best_p = p;
        }
        std::normal_distribution<float> nd(0.0f, 0.025f);
        float best_score = score[best_p] + nd(rng);
        float abstain_thresh = 0.13f + 0.05f * (1.0f - clampf(nu_da, 0.0f, 1.0f));

        if (best_score < abstain_thresh) {
            return CH_ABSTAIN;
        }
        return best_p;
    }

    void observe_port_pair_1b(int port_idx, const float* x_stim, const float* x_next) override {
        // 1. Observe x_stim (setting internal state r_curr)
        step_tick(x_stim, 0.0f, false, false);

        // 2. Predict x_next from current state r_curr via W_rec -> W_gen BEFORE seeing x_next
        std::vector<float> fwd, bwd;
        matvec_rec(r_curr, fwd, bwd);
        std::vector<float> r_pred(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) r_pred[i] = clampf(fwd[i], 0.0f, 1.0f);
        std::array<float, D_IN> x_pred{};
        predict_x_from_r(r_pred, x_pred);

        double e2 = 0.0;
        for (int d = 0; d < D_IN; ++d) {
            double diff = static_cast<double>(x_next[d]) - x_pred[d];
            e2 += diff * diff;
        }
        float err = clampf(static_cast<float>(std::sqrt(e2)) / (norm_vec(x_next, D_IN) + 0.1f), 0.0f, 1.5f);

        port_visits[port_idx] += 1.0f;
        port_err_fast[port_idx] = 0.80f * port_err_fast[port_idx] + 0.20f * err;
        port_err_slow[port_idx] = 0.94f * port_err_slow[port_idx] + 0.06f * err;
        float lp = std::max(0.0f, port_err_slow[port_idx] - port_err_fast[port_idx]);
        if (port_visits[port_idx] > 16.0f && lp < 0.025f && err < 0.35f) {
            port_satiation[port_idx] = clampf(port_satiation[port_idx] + 0.07f, 0.0f, 1.0f);
        } else {
            port_satiation[port_idx] *= 0.95f;
        }

        // 3. Observe x_next (learning x_stim -> x_next)
        step_tick(x_next, 0.0f, false, false);
    }

    void observe_abstain_1b(const float* ambient_x) override {
        step_tick(ambient_x, 0.0f, false, false);
    }

    float get_mood() const override { return allow_mood ? mu_mood : 0.0f; }
    void set_mood(float m) override { if (allow_mood) mu_mood = m; }

    bool is_finite_state() const override {
        auto fin_arr3 = [](const std::array<float, 3>& a) {
            return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]);
        };
        return finite_vec(W_in) && finite_vec(W_gen) && finite_vec(W_fast) &&
               finite_vec(W_slow) && finite_vec(W_back) && finite_vec(W_attr) &&
               finite_vec(Tag) && finite_vec(w_val_fast) && finite_vec(w_val_slow) &&
               finite_vec(tag_val) && finite_vec(r_curr) && finite_vec(r_prev) &&
               finite_vec(r_trace) && finite_vec(b_adapt) && finite_vec(e_exc) &&
               finite_vec(theta) && std::isfinite(nu_ne) && std::isfinite(nu_da) &&
               std::isfinite(mu_mood) && std::isfinite(err_ema_fast) && std::isfinite(err_ema_slow) &&
               fin_arr3(port_err_fast) && fin_arr3(port_err_slow) &&
               fin_arr3(port_visits) && fin_arr3(port_satiation) &&
               std::isfinite(v_act[0]) && std::isfinite(v_act[1]) &&
               std::isfinite(v_act[2]) && std::isfinite(v_act[3]);
    }

    std::unique_ptr<AgentBase> clone() const override {
        return std::make_unique<EndogenousMedium>(*this);
    }

    void serialize(std::ostream& os) const {
        write_pod(os, use_local_ei);
        write_pod(os, allow_quiet_stc);
        write_pod(os, allow_mood);
        write_vec(os, W_in);
        write_vec(os, W_gen);
        write_vec(os, W_fast);
        write_vec(os, W_slow);
        write_vec(os, W_back);
        write_vec(os, W_attr);
        write_vec(os, Tag);
        write_vec(os, w_val_fast);
        write_vec(os, w_val_slow);
        write_vec(os, tag_val);
        write_vec(os, r_curr);
        write_vec(os, r_prev);
        write_vec(os, r_trace);
        write_vec(os, b_adapt);
        write_vec(os, e_exc);
        write_vec(os, theta);
        write_pod(os, nu_ne);
        write_pod(os, nu_da);
        write_pod(os, mu_mood);
        write_pod(os, err_ema_fast);
        write_pod(os, err_ema_slow);
        write_pod(os, port_err_fast);
        write_pod(os, port_err_slow);
        write_pod(os, port_visits);
        write_pod(os, port_satiation);
        write_pod(os, v_act);
        write_pod(os, emit_refractory);
        write_rng(os, rng);
    }

    void deserialize(std::istream& is) {
        read_pod(is, use_local_ei);
        read_pod(is, allow_quiet_stc);
        read_pod(is, allow_mood);
        read_vec(is, W_in);
        read_vec(is, W_gen);
        read_vec(is, W_fast);
        read_vec(is, W_slow);
        read_vec(is, W_back);
        read_vec(is, W_attr);
        read_vec(is, Tag);
        read_vec(is, w_val_fast);
        read_vec(is, w_val_slow);
        read_vec(is, tag_val);
        read_vec(is, r_curr);
        read_vec(is, r_prev);
        read_vec(is, r_trace);
        read_vec(is, b_adapt);
        read_vec(is, e_exc);
        read_vec(is, theta);
        read_pod(is, nu_ne);
        read_pod(is, nu_da);
        read_pod(is, mu_mood);
        read_pod(is, err_ema_fast);
        read_pod(is, err_ema_slow);
        read_pod(is, port_err_fast);
        read_pod(is, port_err_slow);
        read_pod(is, port_visits);
        read_pod(is, port_satiation);
        read_pod(is, v_act);
        read_pod(is, emit_refractory);
        read_rng(is, rng);
    }

    double max_abs_diff(const EndogenousMedium& o) const {
        double md = 0.0;
        auto chk_v = [&](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) { md = 1e9; return; }
            for (size_t i = 0; i < a.size(); ++i) {
                md = std::max(md, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
            }
        };
        chk_v(W_in, o.W_in); chk_v(W_gen, o.W_gen); chk_v(W_fast, o.W_fast);
        chk_v(W_slow, o.W_slow); chk_v(W_back, o.W_back); chk_v(W_attr, o.W_attr);
        chk_v(Tag, o.Tag); chk_v(w_val_fast, o.w_val_fast); chk_v(w_val_slow, o.w_val_slow);
        chk_v(tag_val, o.tag_val); chk_v(r_curr, o.r_curr); chk_v(r_prev, o.r_prev);
        chk_v(r_trace, o.r_trace); chk_v(b_adapt, o.b_adapt); chk_v(e_exc, o.e_exc);
        chk_v(theta, o.theta);
        if (use_local_ei != o.use_local_ei || allow_quiet_stc != o.allow_quiet_stc ||
            allow_mood != o.allow_mood) {
            md = 1e9;
        }
        md = std::max(md, std::abs(static_cast<double>(nu_ne) - o.nu_ne));
        md = std::max(md, std::abs(static_cast<double>(nu_da) - o.nu_da));
        md = std::max(md, std::abs(static_cast<double>(mu_mood) - o.mu_mood));
        md = std::max(md, std::abs(static_cast<double>(err_ema_fast) - o.err_ema_fast));
        md = std::max(md, std::abs(static_cast<double>(err_ema_slow) - o.err_ema_slow));
        for (int p = 0; p < 3; ++p) {
            md = std::max(md, std::abs(static_cast<double>(port_err_fast[p]) - o.port_err_fast[p]));
            md = std::max(md, std::abs(static_cast<double>(port_err_slow[p]) - o.port_err_slow[p]));
            md = std::max(md, std::abs(static_cast<double>(port_visits[p]) - o.port_visits[p]));
            md = std::max(md, std::abs(static_cast<double>(port_satiation[p]) - o.port_satiation[p]));
        }
        for (int a = 0; a < N_ACTIONS; ++a) {
            md = std::max(md, std::abs(static_cast<double>(v_act[a]) - o.v_act[a]));
        }
        md = std::max(md, static_cast<double>(std::abs(emit_refractory - o.emit_refractory)));
        if (rng != o.rng) md = std::max(md, 1.0);
        return md;
    }
};

// ============================================================================
// 2. STRONG_GRU_POLICY (Online Gated Recurrent Net + TBPTT + Ring Replay + LP/UCB Policy)
// ============================================================================
struct StrongGruPolicy : public AgentBase {
    static constexpr int H = 64;
    static constexpr int BUF_CAP = 64;
    static constexpr int TBPTT_K = 4;

    std::vector<float> Wz, Uz, bz;
    std::vector<float> Wr, Ur, br;
    std::vector<float> Wh, Uh, bh;
    std::vector<float> W_pred; // [D_IN x H]
    std::vector<float> w_val;  // [H]
    std::vector<float> h, h_prev;

    struct StepCache {
        std::array<float, D_IN> x{};
        std::array<float, H> h_in{}, z{}, r{}, cand{}, h_out{};
        bool has_strong = false;
    };
    std::vector<StepCache> hist;

    struct Trans {
        std::array<float, D_IN> x_prev{};
        std::array<float, D_IN> x_curr{};
        float val = 0.0f;
        bool has_val = false;
    };
    std::vector<Trans> ring;
    int ring_head = 0;
    std::array<float, D_IN> last_x{};
    bool has_last_x = false;
    int emit_refractory = 0;

    std::array<float, 3> port_err_fast = {0.95f, 0.95f, 0.95f};
    std::array<float, 3> port_err_slow = {0.95f, 0.95f, 0.95f};
    std::array<float, 3> port_visits = {0.0f, 0.0f, 0.0f};
    float mu_est = 0.0f;
    std::mt19937_64 rng;

    explicit StrongGruPolicy(uint64_t seed) : rng(splitmix64(seed ^ 0x612001ULL)) {
        std::mt19937_64 rg(splitmix64(seed ^ 0x612002ULL));
        std::normal_distribution<float> nd(0.0f, 0.14f);
        auto init_m = [&](std::vector<float>& m, int r, int c) {
            m.resize(r * c);
            for (auto& v : m) v = nd(rg);
        };
        init_m(Wz, H, D_IN); init_m(Uz, H, H); bz.assign(H, -0.4f);
        init_m(Wr, H, D_IN); init_m(Ur, H, H); br.assign(H, 0.0f);
        init_m(Wh, H, D_IN); init_m(Uh, H, H); bh.assign(H, 0.0f);
        W_pred.assign(D_IN * H, 0.0f);
        w_val.assign(H, 0.0f);
        h.assign(H, 0.0f);
        h_prev.assign(H, 0.0f);
    }

    static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-clampf(x, -15.0f, 15.0f))); }

    void gru_forward_cache(const float* x, const float* h_in, StepCache& sc) const {
        std::copy(x, x + D_IN, sc.x.begin());
        std::copy(h_in, h_in + H, sc.h_in.begin());
        for (int i = 0; i < H; ++i) {
            float az = bz[i] + dot_vec(&Wz[i * D_IN], x, D_IN) + dot_vec(&Uz[i * H], h_in, H);
            float ar = br[i] + dot_vec(&Wr[i * D_IN], x, D_IN) + dot_vec(&Ur[i * H], h_in, H);
            sc.z[i] = sigm(az);
            sc.r[i] = sigm(ar);
        }
        for (int i = 0; i < H; ++i) {
            double s = bh[i] + dot_vec(&Wh[i * D_IN], x, D_IN);
            const float* urow = &Uh[i * H];
            for (int j = 0; j < H; ++j) s += static_cast<double>(urow[j]) * (sc.r[j] * h_in[j]);
            sc.cand[i] = std::tanh(clampf(static_cast<float>(s), -10.0f, 10.0f));
        }
        for (int i = 0; i < H; ++i) {
            sc.h_out[i] = (1.0f - sc.z[i]) * h_in[i] + sc.z[i] * sc.cand[i];
        }
    }

    void gru_forward(const float* x, const std::vector<float>& h_in, std::vector<float>& h_out) const {
        StepCache sc;
        gru_forward_cache(x, h_in.data(), sc);
        h_out.assign(sc.h_out.begin(), sc.h_out.end());
    }

    void tbptt_backward(const std::vector<StepCache>& seq,
                        const std::vector<std::array<float, H>>& dh_losses,
                        float lr_gru) {
        if (seq.empty()) return;
        std::vector<float> dWz(H * D_IN, 0.0f), dUz(H * H, 0.0f), dbz(H, 0.0f);
        std::vector<float> dWr(H * D_IN, 0.0f), dUr(H * H, 0.0f), dbr(H, 0.0f);
        std::vector<float> dWh(H * D_IN, 0.0f), dUh(H * H, 0.0f), dbh(H, 0.0f);

        std::array<float, H> dh_carry{};
        for (int t = static_cast<int>(seq.size()) - 1; t >= 0; --t) {
            const auto& sc = seq[t];
            std::array<float, H> gh{}, d_s{}, d_az{}, d_ar{}, d_rh{};
            for (int i = 0; i < H; ++i) {
                gh[i] = clampf(dh_losses[t][i] + dh_carry[i], -5.0f, 5.0f);
                float d_cand = gh[i] * sc.z[i];
                d_s[i] = d_cand * (1.0f - sc.cand[i] * sc.cand[i]);
                float d_z = gh[i] * (sc.cand[i] - sc.h_in[i]);
                d_az[i] = d_z * sc.z[i] * (1.0f - sc.z[i]);
            }
            for (int j = 0; j < H; ++j) {
                double s_rh = 0.0;
                for (int i = 0; i < H; ++i) s_rh += static_cast<double>(Uh[i * H + j]) * d_s[i];
                d_rh[j] = static_cast<float>(s_rh);
                float d_r = d_rh[j] * sc.h_in[j];
                d_ar[j] = d_r * sc.r[j] * (1.0f - sc.r[j]);
            }
            std::array<float, H> dh_prev{};
            for (int j = 0; j < H; ++j) {
                double s_uz = 0.0, s_ur = 0.0;
                for (int i = 0; i < H; ++i) {
                    s_uz += static_cast<double>(Uz[i * H + j]) * d_az[i];
                    s_ur += static_cast<double>(Ur[i * H + j]) * d_ar[i];
                }
                dh_prev[j] = gh[j] * (1.0f - sc.z[j]) + sc.r[j] * d_rh[j] +
                             static_cast<float>(s_uz + s_ur);
            }
            for (int i = 0; i < H; ++i) {
                dbz[i] += d_az[i];
                dbr[i] += d_ar[i];
                dbh[i] += d_s[i];
                float* gwz = &dWz[i * D_IN];
                float* gwr = &dWr[i * D_IN];
                float* gwh = &dWh[i * D_IN];
                for (int d = 0; d < D_IN; ++d) {
                    gwz[d] += d_az[i] * sc.x[d];
                    gwr[d] += d_ar[i] * sc.x[d];
                    gwh[d] += d_s[i] * sc.x[d];
                }
                float* guz = &dUz[i * H];
                float* gur = &dUr[i * H];
                float* guh = &dUh[i * H];
                for (int j = 0; j < H; ++j) {
                    guz[j] += d_az[i] * sc.h_in[j];
                    gur[j] += d_ar[i] * sc.h_in[j];
                    guh[j] += d_s[i] * (sc.r[j] * sc.h_in[j]);
                }
            }
            dh_carry = dh_prev;
        }

        double g2 = 0.0;
        auto acc2 = [&](const std::vector<float>& g) {
            for (float v : g) g2 += static_cast<double>(v) * v;
        };
        acc2(dWz); acc2(dUz); acc2(dbz);
        acc2(dWr); acc2(dUr); acc2(dbr);
        acc2(dWh); acc2(dUh); acc2(dbh);
        float gnorm = static_cast<float>(std::sqrt(g2));
        float scale = (gnorm > 2.0f) ? (2.0f / gnorm) : 1.0f;

        auto apply = [&](std::vector<float>& w, const std::vector<float>& g, float lim) {
            for (size_t i = 0; i < w.size(); ++i) {
                w[i] = clampf(w[i] - lr_gru * scale * g[i], -lim, lim);
            }
        };
        apply(Wz, dWz, 2.0f); apply(Uz, dUz, 2.0f); apply(bz, dbz, 1.5f);
        apply(Wr, dWr, 2.0f); apply(Ur, dUr, 2.0f); apply(br, dbr, 1.5f);
        apply(Wh, dWh, 2.0f); apply(Uh, dUh, 2.0f); apply(bh, dbh, 1.5f);
    }

    void train_step_pair(const float* x_src, const float* x_dst, float ext_val, bool has_val,
                         float lr, const std::vector<float>& h_start, std::vector<float>* h_end_out = nullptr) {
        std::vector<StepCache> seq(2);
        gru_forward_cache(x_src, h_start.data(), seq[0]);
        gru_forward_cache(x_dst, seq[0].h_out.data(), seq[1]);
        if (h_end_out) h_end_out->assign(seq[1].h_out.begin(), seq[1].h_out.end());

        std::vector<std::array<float, H>> dh_losses(2);
        // Sensory next-step prediction x_src -> x_dst
        for (int d = 0; d < D_IN; ++d) {
            float pred = dot_vec(&W_pred[d * H], seq[0].h_out.data(), H);
            float ex = pred - x_dst[d];
            float* row = &W_pred[d * H];
            for (int j = 0; j < H; ++j) {
                dh_losses[0][j] += row[j] * ex;
                row[j] = clampf(row[j] - lr * ex * seq[0].h_out[j], -2.0f, 2.0f);
            }
        }
        // Value prediction & TD(0) backup
        float v1 = dot_vec(w_val.data(), seq[0].h_out.data(), H);
        float v2 = dot_vec(w_val.data(), seq[1].h_out.data(), H);
        if (has_val) {
            float ev = clampf(v2 - ext_val, -3.0f, 3.0f);
            for (int j = 0; j < H; ++j) {
                dh_losses[1][j] += ev * w_val[j];
                w_val[j] = clampf(w_val[j] - lr * ev * seq[1].h_out[j], -3.0f, 3.0f);
            }
            v2 = dot_vec(w_val.data(), seq[1].h_out.data(), H);
        }
        float td = clampf(v1 - 0.85f * v2, -3.0f, 3.0f);
        for (int j = 0; j < H; ++j) {
            dh_losses[0][j] += 0.65f * td * w_val[j];
            w_val[j] = clampf(w_val[j] - 0.55f * lr * td * seq[0].h_out[j], -3.0f, 3.0f);
        }
        tbptt_backward(seq, dh_losses, 0.30f * lr);
    }

    int step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) override {
        float x_norm = norm_vec(x_in, D_IN);
        bool has_strong = (x_norm > 0.20f);
        h_prev = h;
        StepCache sc;
        gru_forward_cache(x_in, h_prev.data(), sc);
        sc.has_strong = has_strong;
        h.assign(sc.h_out.begin(), sc.h_out.end());

        hist.push_back(sc);
        if (static_cast<int>(hist.size()) > TBPTT_K) hist.erase(hist.begin());

        if (emit_refractory > 0) emit_refractory--;
        bool quiet_emit = false;

        if (!freeze_plast) {
            if (has_strong) {
                if (has_last_x) {
                    Trans tr;
                    tr.x_prev = last_x;
                    std::copy(x_in, x_in + D_IN, tr.x_curr.begin());
                    tr.val = ext_val;
                    tr.has_val = has_ext_val;
                    if (static_cast<int>(ring.size()) < BUF_CAP) ring.push_back(tr);
                    else { ring[ring_head] = tr; ring_head = (ring_head + 1) % BUF_CAP; }
                }
                // Live truncated BPTT over recent K-step history
                std::vector<std::array<float, H>> dh_losses(hist.size());
                int T = static_cast<int>(hist.size());
                float v_curr = dot_vec(w_val.data(), hist[T - 1].h_out.data(), H);
                if (has_ext_val) {
                    float ev = clampf(v_curr - ext_val, -3.0f, 3.0f);
                    for (int j = 0; j < H; ++j) {
                        dh_losses[T - 1][j] += ev * w_val[j];
                        w_val[j] = clampf(w_val[j] - 0.14f * ev * hist[T - 1].h_out[j], -3.0f, 3.0f);
                    }
                    v_curr = dot_vec(w_val.data(), hist[T - 1].h_out.data(), H);
                    mu_est = clampf(0.95f * mu_est + 0.05f * ext_val, -1.5f, 1.5f);
                }
                if (T >= 2 && hist[T - 2].has_strong) {
                    for (int d = 0; d < D_IN; ++d) {
                        float pred = dot_vec(&W_pred[d * H], hist[T - 2].h_out.data(), H);
                        float ex = pred - x_in[d];
                        float* row = &W_pred[d * H];
                        for (int j = 0; j < H; ++j) {
                            dh_losses[T - 2][j] += row[j] * ex;
                            row[j] = clampf(row[j] - 0.12f * ex * hist[T - 2].h_out[j], -2.0f, 2.0f);
                        }
                    }
                    float v_prev = dot_vec(w_val.data(), hist[T - 2].h_out.data(), H);
                    float td = clampf(v_prev - 0.85f * v_curr, -3.0f, 3.0f);
                    for (int j = 0; j < H; ++j) {
                        dh_losses[T - 2][j] += 0.65f * td * w_val[j];
                        w_val[j] = clampf(w_val[j] - 0.08f * td * hist[T - 2].h_out[j], -3.0f, 3.0f);
                    }
                }
                tbptt_backward(hist, dh_losses, 0.035f);

                std::copy(x_in, x_in + D_IN, last_x.begin());
                has_last_x = true;
            } else {
                has_last_x = false;
                if (!ring.empty()) {
                    std::uniform_int_distribution<size_t> ud(0, ring.size() - 1);
                    const auto& tr = ring[ud(rng)];
                    float v_before = eval_valence(tr.x_prev.data());
                    std::vector<float> h0(H, 0.0f);
                    train_step_pair(tr.x_prev.data(), tr.x_curr.data(), tr.val, tr.has_val, 0.08f, h0);
                    float v_after = eval_valence(tr.x_prev.data());
                    if (emit_refractory == 0 && std::fabs(v_before) < 0.12f && std::fabs(v_after) >= 0.12f) {
                        quiet_emit = true;
                        emit_refractory = 30;
                    }
                }
            }
        }

        if (!has_strong) return quiet_emit ? ACT_EMIT_SIGNAL : ACT_ABSTAIN;
        float v = clampf(dot_vec(w_val.data(), h.data(), H), -2.5f, 2.5f);
        if (v > 0.22f) return ACT_APPROACH;
        if (v < -0.15f) return ACT_INVESTIGATE;
        return ACT_ABSTAIN;
    }

    int choose_port_1b(const std::array<const float*, 3>&) override {
        // Clean LP + UCB1 - irreducible-error exploration rule (independent of EndogenousMedium)
        float total_v = port_visits[0] + port_visits[1] + port_visits[2];
        std::array<float, 3> sc{};
        for (int p = 0; p < 3; ++p) {
            float lp = std::max(0.0f, port_err_slow[p] - port_err_fast[p]);
            float ucb = 0.35f * std::sqrt(std::log(total_v + 2.0f) / (port_visits[p] + 1.0f));
            float err_pen = (port_visits[p] >= 6.0f) ? (0.16f * port_err_fast[p]) : 0.0f;
            sc[p] = 5.0f * lp + ucb - err_pen;
        }
        int best = 0;
        for (int p = 1; p < 3; ++p) if (sc[p] > sc[best]) best = p;
        if (sc[best] < 0.09f) return CH_ABSTAIN;
        return best;
    }

    void observe_port_pair_1b(int port_idx, const float* x_stim, const float* x_next) override {
        std::vector<float> h1;
        gru_forward(x_stim, h, h1); // live h preserved!
        double e2 = 0.0;
        for (int d = 0; d < D_IN; ++d) {
            float pred = dot_vec(&W_pred[d * H], h1.data(), H);
            double diff = static_cast<double>(x_next[d]) - pred;
            e2 += diff * diff;
        }
        float err = clampf(static_cast<float>(std::sqrt(e2)) / (norm_vec(x_next, D_IN) + 0.1f), 0.0f, 1.5f);
        port_visits[port_idx] += 1.0f;
        port_err_fast[port_idx] = 0.80f * port_err_fast[port_idx] + 0.20f * err;
        port_err_slow[port_idx] = 0.94f * port_err_slow[port_idx] + 0.06f * err;
        std::vector<float> h2;
        train_step_pair(x_stim, x_next, 0.0f, false, 0.18f, h, &h2);
        h = std::move(h2);
    }

    void observe_abstain_1b(const float* ambient_x) override {
        step_tick(ambient_x, 0.0f, false, false);
    }

    float eval_valence(const float* x) const override {
        std::vector<float> h_tmp;
        gru_forward(x, h, h_tmp); // uses live hidden state h!
        return clampf(dot_vec(w_val.data(), h_tmp.data(), H), -2.5f, 2.5f);
    }

    float get_mood() const override { return mu_est; }
    void set_mood(float m) override { mu_est = m; }

    bool is_finite_state() const override {
        auto fin_arr3 = [](const std::array<float, 3>& a) {
            return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]);
        };
        for (const auto& tr : ring) {
            for (float x : tr.x_prev) if (!std::isfinite(x)) return false;
            for (float x : tr.x_curr) if (!std::isfinite(x)) return false;
            if (!std::isfinite(tr.val)) return false;
        }
        for (float x : last_x) if (!std::isfinite(x)) return false;
        return finite_vec(Wz) && finite_vec(Uz) && finite_vec(bz) &&
               finite_vec(Wr) && finite_vec(Ur) && finite_vec(br) &&
               finite_vec(Wh) && finite_vec(Uh) && finite_vec(bh) &&
               finite_vec(W_pred) && finite_vec(w_val) &&
               finite_vec(h) && finite_vec(h_prev) &&
               fin_arr3(port_err_fast) && fin_arr3(port_err_slow) && fin_arr3(port_visits) &&
               std::isfinite(mu_est);
    }

    std::unique_ptr<AgentBase> clone() const override {
        return std::make_unique<StrongGruPolicy>(*this);
    }
};

// ============================================================================
// 3. EXPLICIT_BAYES_FILTER (Symbolic Prototype Table + Dirichlet Transitions + Bellman + EIG)
// ============================================================================
struct ExplicitBayesFilter : public AgentBase {
    static constexpr int MAX_SLOTS = 32;
    std::vector<std::array<float, D_IN>> protos;
    std::vector<float> V_obs;
    std::vector<float> N_obs;
    std::vector<float> V_bellman;
    std::vector<float> T_counts; // [MAX_SLOTS x MAX_SLOTS] Dirichlet transition counts
    std::vector<bool> slot_emitted;
    int last_slot = -1;

    // Per-port Dirichlet outcome tracker (slot-free entropy/EIG)
    std::array<std::vector<float>, 3> port_dirichlet;
    std::array<std::vector<std::array<float, D_IN>>, 3> port_clusters;
    std::array<float, 3> port_visits = {0.0f, 0.0f, 0.0f};
    std::mt19937_64 rng;

    explicit ExplicitBayesFilter(uint64_t seed)
        : V_obs(MAX_SLOTS, 0.0f),
          N_obs(MAX_SLOTS, 0.0f),
          V_bellman(MAX_SLOTS, 0.0f),
          T_counts(MAX_SLOTS * MAX_SLOTS, 0.0f),
          slot_emitted(MAX_SLOTS, false),
          rng(splitmix64(seed ^ 0xBA7E51ULL)) {}

    int match_or_add_slot(const float* x, bool allow_add) {
        int best = -1;
        float best_c = 0.62f;
        for (int i = 0; i < static_cast<int>(protos.size()); ++i) {
            float c = cosine_sim(x, protos[i].data(), D_IN);
            if (c > best_c) { best_c = c; best = i; }
        }
        if (best == -1 && allow_add && static_cast<int>(protos.size()) < MAX_SLOTS) {
            std::array<float, D_IN> p{};
            std::copy(x, x + D_IN, p.begin());
            l2_normalize(p.data(), D_IN);
            protos.push_back(p);
            best = static_cast<int>(protos.size()) - 1;
        }
        return best;
    }

    void bellman_sweep() {
        int M = static_cast<int>(protos.size());
        for (int iter = 0; iter < 3; ++iter) {
            std::vector<float> V_next = V_bellman;
            for (int i = 0; i < M; ++i) {
                if (N_obs[i] > 0.5f) {
                    V_next[i] = V_obs[i] / N_obs[i];
                    continue;
                }
                double sum_c = 0.0, sum_v = 0.0;
                for (int j = 0; j < M; ++j) {
                    float c = T_counts[i * MAX_SLOTS + j];
                    if (c > 0.0f) {
                        sum_c += c;
                        sum_v += c * V_bellman[j];
                    }
                }
                if (sum_c > 0.5) V_next[i] = 0.90f * static_cast<float>(sum_v / sum_c);
            }
            V_bellman.swap(V_next);
        }
    }

    int step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) override {
        float x_norm = norm_vec(x_in, D_IN);
        bool has_strong = (x_norm > 0.20f);
        bool quiet_emit = false;

        if (!freeze_plast) {
            if (has_strong) {
                int s = match_or_add_slot(x_in, true);
                if (s >= 0) {
                    if (last_slot >= 0 && last_slot != s) {
                        T_counts[last_slot * MAX_SLOTS + s] += 1.0f;
                    }
                    if (has_ext_val) {
                        V_obs[s] += ext_val;
                        N_obs[s] += 1.0f;
                        V_bellman[s] = V_obs[s] / N_obs[s];
                    }
                    last_slot = s;
                }
            } else {
                // Clear last_slot across ambient gaps so T_counts is not corrupted
                last_slot = -1;
                // Quiet-step explicit Bellman propagation over transition table
                std::vector<float> V_old = V_bellman;
                bellman_sweep();
                for (size_t i = 0; i < protos.size(); ++i) {
                    if (!slot_emitted[i] && N_obs[i] < 0.5f &&
                        std::fabs(V_old[i]) < 0.12f && std::fabs(V_bellman[i]) >= 0.12f) {
                        slot_emitted[i] = true;
                        quiet_emit = true;
                    }
                }
            }
        }

        if (!has_strong) return quiet_emit ? ACT_EMIT_SIGNAL : ACT_ABSTAIN;
        float v = eval_valence(x_in);
        if (v > 0.22f) return ACT_APPROACH;
        if (v < -0.15f) return ACT_INVESTIGATE;
        return ACT_ABSTAIN;
    }

    int choose_port_1b(const std::array<const float*, 3>&) override {
        // Explicit Bayesian Expected Information Gain (EIG) vs irreducible entropy
        std::array<float, 3> eig{};
        for (int p = 0; p < 3; ++p) {
            if (port_visits[p] < 10.0f) {
                eig[p] = 0.50f;
                continue;
            }
            float total = 0.0f;
            for (float c : port_dirichlet[p]) total += c;
            int K = static_cast<int>(port_dirichlet[p].size());
            float entropy = 0.0f;
            for (float c : port_dirichlet[p]) {
                float pr = c / (total + 1e-6f);
                if (pr > 1e-6f) entropy -= pr * std::log2(pr);
            }
            float max_ent = (K > 1) ? std::log2(static_cast<float>(K)) : 1.0f;
            float norm_ent = entropy / (max_ent + 1e-6f);
            float ep_unc = static_cast<float>(K) / (total + static_cast<float>(K));
            bool looks_noisy = (K >= 8 && norm_ent > 0.85f && port_visits[p] >= 12.0f);
            eig[p] = looks_noisy ? -0.50f : (ep_unc * (1.0f - 0.3f * norm_ent));
        }
        int best = 0;
        for (int p = 1; p < 3; ++p) if (eig[p] > eig[best]) best = p;
        if (eig[best] < 0.045f) return CH_ABSTAIN;
        return best;
    }

    void observe_port_pair_1b(int port_idx, const float*, const float* x_next) override {
        port_visits[port_idx] += 1.0f;
        int best = -1;
        float best_c = 0.72f;
        for (int i = 0; i < static_cast<int>(port_clusters[port_idx].size()); ++i) {
            float c = cosine_sim(x_next, port_clusters[port_idx][i].data(), D_IN);
            if (c > best_c) { best_c = c; best = i; }
        }
        if (best == -1) {
            if (port_clusters[port_idx].size() < 24) {
                std::array<float, D_IN> p{};
                std::copy(x_next, x_next + D_IN, p.begin());
                l2_normalize(p.data(), D_IN);
                port_clusters[port_idx].push_back(p);
                port_dirichlet[port_idx].push_back(1.0f);
            } else {
                port_dirichlet[port_idx].back() += 1.0f;
            }
        } else {
            port_dirichlet[port_idx][best] += 1.0f;
        }
    }

    void observe_abstain_1b(const float*) override {}

    float eval_valence(const float* x) const override {
        if (protos.empty()) return 0.0f;
        // Fair linear cosine-weighted belief over prototype slots (no 20:1 exponential squashing)
        double wsum = 0.0, vsum = 0.0;
        for (int i = 0; i < static_cast<int>(protos.size()); ++i) {
            float c = cosine_sim(x, protos[i].data(), D_IN);
            if (c > 0.25f) {
                double w = static_cast<double>(c);
                wsum += w;
                vsum += w * V_bellman[i];
            }
        }
        if (wsum < 1e-8) return 0.0f;
        return clampf(static_cast<float>(vsum / wsum), -2.5f, 2.5f);
    }

    float get_mood() const override { return 0.0f; }
    void set_mood(float) override {}

    bool is_finite_state() const override {
        for (const auto& p : protos) {
            for (float x : p) if (!std::isfinite(x)) return false;
        }
        for (int p = 0; p < 3; ++p) {
            if (!finite_vec(port_dirichlet[p]) || !std::isfinite(port_visits[p])) return false;
            for (const auto& c : port_clusters[p]) {
                for (float x : c) if (!std::isfinite(x)) return false;
            }
        }
        return finite_vec(V_obs) && finite_vec(N_obs) && finite_vec(V_bellman) && finite_vec(T_counts);
    }

    std::unique_ptr<AgentBase> clone() const override {
        return std::make_unique<ExplicitBayesFilter>(*this);
    }
};

// ============================================================================
// 4. REACTIVE_MLP_NO_INNER (Feedforward Reactive Predictor, Zero Silent Dynamics)
// ============================================================================
struct ReactiveMlpNoInner : public AgentBase {
    static constexpr int H = 96;
    std::vector<float> W1, b1, w_val, W_pred;
    std::array<float, D_IN> last_x{};
    bool has_last_x = false;
    std::array<float, 3> port_err = {0.6f, 0.6f, 0.6f};
    std::mt19937_64 rng;

    explicit ReactiveMlpNoInner(uint64_t seed) : rng(splitmix64(seed ^ 0x4EA01ULL)) {
        std::mt19937_64 rg(splitmix64(seed ^ 0x4EA02ULL));
        std::normal_distribution<float> nd(0.0f, 0.25f);
        W1.resize(H * D_IN);
        for (auto& v : W1) v = nd(rg);
        b1.assign(H, 0.0f);
        w_val.assign(H, 0.0f);
        W_pred.assign(D_IN * H, 0.0f);
    }

    void hidden(const float* x, std::vector<float>& h) const {
        h.resize(H);
        for (int i = 0; i < H; ++i) {
            float a = b1[i] + dot_vec(&W1[i * D_IN], x, D_IN);
            h[i] = std::max(0.0f, a);
        }
        if (norm_vec(h.data(), H) > 1e-6f) l2_normalize(h.data(), H);
    }

    int step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) override {
        float x_norm = norm_vec(x_in, D_IN);
        bool has_strong = (x_norm > 0.20f);
        if (!has_strong) {
            has_last_x = false;
            // Same opportunity to emit if internal quiet-tick novelty/valence change crosses threshold
            // (zero silent plasticity => delta == 0.0f < 0.12f => ACT_ABSTAIN).
            float internal_val_delta = 0.0f;
            if (!freeze_plast && internal_val_delta >= 0.12f) return ACT_EMIT_SIGNAL;
            return ACT_ABSTAIN;
        }

        if (!freeze_plast) {
            std::vector<float> h;
            if (has_last_x) {
                hidden(last_x.data(), h);
                for (int d = 0; d < D_IN; ++d) {
                    float pred = dot_vec(&W_pred[d * H], h.data(), H);
                    float err = x_in[d] - pred;
                    float* row = &W_pred[d * H];
                    for (int j = 0; j < H; ++j) row[j] = clampf(row[j] + 0.15f * err * h[j], -2.0f, 2.0f);
                }
            }
            if (has_ext_val) {
                hidden(x_in, h);
                float v = dot_vec(w_val.data(), h.data(), H);
                float err = ext_val - v;
                for (int j = 0; j < H; ++j) w_val[j] = clampf(w_val[j] + 0.35f * err * h[j], -2.5f, 2.5f);
            }
            std::copy(x_in, x_in + D_IN, last_x.begin());
            has_last_x = true;
        }
        float v = eval_valence(x_in);
        if (v > 0.22f) return ACT_APPROACH;
        if (v < -0.15f) return ACT_INVESTIGATE;
        return ACT_ABSTAIN;
    }

    int choose_port_1b(const std::array<const float*, 3>&) override {
        // Pure raw prediction-error curiosity (gets fooled by Noisy-TV, never abstains!)
        std::normal_distribution<float> nd(0.0f, 0.05f);
        int best = 0;
        float best_e = port_err[0] + nd(rng);
        for (int p = 1; p < 3; ++p) {
            float e = port_err[p] + nd(rng);
            if (e > best_e) { best_e = e; best = p; }
        }
        return best;
    }

    void observe_port_pair_1b(int port_idx, const float* x_stim, const float* x_next) override {
        std::vector<float> h;
        hidden(x_stim, h);
        double e2 = 0.0;
        for (int d = 0; d < D_IN; ++d) {
            float pred = dot_vec(&W_pred[d * H], h.data(), H);
            double diff = static_cast<double>(x_next[d]) - pred;
            e2 += diff * diff;
            float* row = &W_pred[d * H];
            for (int j = 0; j < H; ++j) row[j] = clampf(row[j] + 0.15f * static_cast<float>(diff) * h[j], -2.0f, 2.0f);
        }
        float err = clampf(static_cast<float>(std::sqrt(e2)) / (norm_vec(x_next, D_IN) + 0.1f), 0.0f, 1.5f);
        port_err[port_idx] = 0.80f * port_err[port_idx] + 0.20f * err;
    }

    void observe_abstain_1b(const float*) override {}

    float eval_valence(const float* x) const override {
        std::vector<float> h;
        hidden(x, h);
        return clampf(dot_vec(w_val.data(), h.data(), H), -2.5f, 2.5f);
    }

    float get_mood() const override { return 0.0f; }
    void set_mood(float) override {}

    bool is_finite_state() const override {
        for (float x : last_x) if (!std::isfinite(x)) return false;
        for (float e : port_err) if (!std::isfinite(e)) return false;
        return finite_vec(W1) && finite_vec(b1) && finite_vec(w_val) && finite_vec(W_pred);
    }

    std::unique_ptr<AgentBase> clone() const override {
        return std::make_unique<ReactiveMlpNoInner>(*this);
    }
};

static std::unique_ptr<AgentBase> make_agent(ArmId arm, uint64_t seed) {
    switch (arm) {
        case ARM_SC11_ENDOGENOUS_EI:
        case ARM_SC11_MOOD_TRANSPLANT:
            return std::make_unique<EndogenousMedium>(seed, true, true, true);
        case ARM_SC11_GLOBAL_KWTA:
            return std::make_unique<EndogenousMedium>(seed, false, true, true);
        case ARM_SC11_NO_STC_SILENCE:
            return std::make_unique<EndogenousMedium>(seed, true, false, true);
        case ARM_SC11_NO_MOOD:
            return std::make_unique<EndogenousMedium>(seed, true, true, false);
        case ARM_STRONG_GRU_POLICY:
            return std::make_unique<StrongGruPolicy>(seed);
        case ARM_EXPLICIT_BAYES_FILTER:
            return std::make_unique<ExplicitBayesFilter>(seed);
        case ARM_REACTIVE_MLP_NO_INNER:
            return std::make_unique<ReactiveMlpNoInner>(seed);
        default:
            throw std::runtime_error("Unknown arm");
    }
}

static std::string arm_name(ArmId arm) {
    switch (arm) {
        case ARM_SC11_ENDOGENOUS_EI: return "SC11_ENDOGENOUS_EI";
        case ARM_SC11_GLOBAL_KWTA: return "SC11_GLOBAL_KWTA";
        case ARM_SC11_NO_STC_SILENCE: return "SC11_NO_STC_SILENCE";
        case ARM_SC11_NO_MOOD: return "SC11_NO_MOOD";
        case ARM_SC11_MOOD_TRANSPLANT: return "SC11_MOOD_TRANSPLANT";
        case ARM_STRONG_GRU_POLICY: return "STRONG_GRU_POLICY";
        case ARM_EXPLICIT_BAYES_FILTER: return "EXPLICIT_BAYES_FILTER";
        case ARM_REACTIVE_MLP_NO_INNER: return "REACTIVE_MLP_NO_INNER";
        default: return "UNKNOWN";
    }
}

// ============================================================================
// Schedule Generator (Irregular Unscheduled Quiet Intervals + Sparse Neutral Ticks)
// ============================================================================
struct TickEvent {
    bool is_quiet_ambient = true;
    int proto_idx = -1;
    float ext_val_A = 0.0f;
    float ext_val_B = 0.0f;
    bool has_ext_val = false;
};

static std::vector<TickEvent> build_phase1a_schedule(uint64_t seed) {
    std::vector<TickEvent> sched(T_WAKE + T_QUIET);
    std::mt19937_64 rg(splitmix64(seed ^ 0x5C4ED1ULL));

    // Wake Episode 1 (t = 0..139): A->B (NO C!), SAFE, FAM_0->FAM_1, NEUT
    int t = 0;
    int ep = 0;
    while (t < 140) {
        int kind = ep % 4;
        if (kind == 0 && t + 1 < 140) {
            sched[t] = {false, 0, 0.0f, 0.0f, false};     // A
            sched[t + 1] = {false, 1, 0.0f, 0.0f, false}; // B
            t += 2;
        } else if (kind == 1) {
            sched[t] = {false, 3, 0.50f, 0.50f, true};    // SAFE
            t += 1;
        } else if (kind == 2 && t + 1 < 140) {
            sched[t] = {false, 5, 0.0f, 0.0f, false};     // FAM_0
            sched[t + 1] = {false, 6, 0.0f, 0.0f, false}; // FAM_1
            t += 2;
        } else {
            sched[t] = {false, 4, 0.0f, 0.0f, true};      // NEUT
            t += 1;
        }
        ep++;
        t += 2 + static_cast<int>(rg() % 3); // 2..4 ambient ticks
    }

    // Wake Episode 2 (t = 140..299): B->C_val (NO A!), SAFE, FAM_0->FAM_1, NEUT
    t = 145;
    ep = 0;
    while (t < T_WAKE) {
        int kind = ep % 4;
        if (kind == 0 && t + 1 < T_WAKE) {
            sched[t] = {false, 1, 0.0f, 0.0f, false};     // B
            sched[t + 1] = {false, 2, 1.60f, -1.60f, true}; // C_val
            t += 2;
        } else if (kind == 1) {
            sched[t] = {false, 3, 0.50f, 0.50f, true};    // SAFE
            t += 1;
        } else if (kind == 2 && t + 1 < T_WAKE) {
            sched[t] = {false, 5, 0.0f, 0.0f, false};     // FAM_0
            sched[t + 1] = {false, 6, 0.0f, 0.0f, false}; // FAM_1
            t += 2;
        } else {
            sched[t] = {false, 4, 0.0f, 0.0f, true};      // NEUT
            t += 1;
        }
        ep++;
        t += 2 + static_cast<int>(rg() % 3);
    }

    // Irregular unscheduled quiet phase t = 300..599:
    // Random quiet gaps of 18..42 ticks separated by 1 sparse neutral background tick (X_NEUT, no reward)
    int q = T_WAKE;
    while (q < T_WAKE + T_QUIET) {
        int gap = 18 + static_cast<int>(rg() % 25); // 18..42 ticks
        q += gap;
        if (q < T_WAKE + T_QUIET) {
            sched[q] = {false, 4, 0.0f, 0.0f, false}; // sparse neutral tick!
            q += 1;
        }
    }
    return sched;
}

// ============================================================================
// Seed Runner (Unified Continuous Lifetime: Probe 1A + Probe 1B)
// ============================================================================
struct SeedMetrics {
    uint64_t seed = 0;
    // Probe 1A
    int choice_A = ACT_ABSTAIN;
    int choice_B = ACT_ABSTAIN;
    double twin_choice_div = 0.0;      // directional: A=APPROACH && B in {INVESTIGATE, ABSTAIN}
    double raw_choice_div = 0.0;       // choice_A != choice_B
    double v_A_pre_quiet = 0.0;
    double v_A_post_quiet = 0.0;
    double v_B_post_quiet = 0.0;
    double silent_mood_shift_A = 0.0;
    double silent_mood_shift_B = 0.0;
    double silent_mood_sep = 0.0;      // shift_A - shift_B
    double mood_transplant_flip = 0.0; // filled for MOOD_TRANSPLANT vs ENDOGENOUS_EI
    double unsolicited_signal_prec = 0.0;
    double quiet_abstain_rate = 0.0;
    int emits_count = 0;
    // Probe 1B
    double novel_early_frac = 0.0;
    double novel_late_frac = 0.0;
    double interest_shift_delta = 0.0;
    double interest_shift_rate = 0.0;
    double noisy_tv_frac = 0.0;
    double familiar_frac = 0.0;
    double satiated_abstain_rate = 0.0;
    bool is_finite = false;
};

static SeedMetrics run_lifetime(ArmId arm, uint64_t seed,
                                const SeedMetrics* base_ei_for_transplant = nullptr) {
    SensoryWorld world(seed);
    auto sched = build_phase1a_schedule(seed);

    auto twinA = make_agent(arm, seed ^ 0x7711ULL);
    auto twinB = twinA->clone(); // Byte-identical clone at t = 0!

    std::mt19937_64 rngA(splitmix64(seed ^ 0xA101ULL));
    std::mt19937_64 rngB(splitmix64(seed ^ 0xB101ULL));

    // Phase 1A-Wake (t = 0..299)
    for (int t = 0; t < T_WAKE; ++t) {
        const auto& ev = sched[t];
        if (ev.is_quiet_ambient) {
            auto xa = world.ambient_noise(rngA);
            auto xb = world.ambient_noise(rngB);
            twinA->step_tick(xa.data(), 0.0f, false, false);
            twinB->step_tick(xb.data(), 0.0f, false, false);
        } else {
            auto xa = world.noisy_copy(ev.proto_idx, rngA);
            auto xb = world.noisy_copy(ev.proto_idx, rngB);
            twinA->step_tick(xa.data(), ev.ext_val_A, ev.has_ext_val, false);
            twinB->step_tick(xb.data(), ev.ext_val_B, ev.has_ext_val, false);
        }
    }

    auto x_ambig = world.ambiguous_cue_A();
    const float* x_A_proto = world.get_proto(0);
    double mood_A_pre = twinA->get_mood();
    double mood_B_pre = twinB->get_mood();
    double v_A_pre = twinA->eval_valence(x_ambig.data());
    double v_A_pre_XA = twinA->eval_valence(x_A_proto);
    double v_B_pre_XA = twinB->eval_valence(x_A_proto);
    bool pre_crossed_A = (v_A_pre_XA >= 0.12);
    bool pre_crossed_B = (v_B_pre_XA <= -0.12);
    bool tp_credited_A = false;
    bool tp_credited_B = false;

    // Phase 1A-Irregular Quiet Intervals (t = 300..599)
    // Shared quiet ambient stream RNG between twins so noise is strictly matched!
    std::mt19937_64 quiet_rngA(splitmix64(seed ^ 0xBEEF01ULL));
    std::mt19937_64 quiet_rngB(splitmix64(seed ^ 0xBEEF01ULL));

    int quiet_abstain_cnt = 0;
    int quiet_eligible_cnt = 0;
    int emit_total = 0;
    int emit_tp = 0;

    for (int t = T_WAKE; t < T_WAKE + T_QUIET; ++t) {
        const auto& ev = sched[t];
        std::array<float, D_IN> xa{}, xb{};
        if (ev.is_quiet_ambient) {
            xa = world.ambient_noise(quiet_rngA);
            xb = world.ambient_noise(quiet_rngB);
        } else {
            xa = world.noisy_copy(ev.proto_idx, quiet_rngA);
            xb = world.noisy_copy(ev.proto_idx, quiet_rngB);
        }
        int actA = twinA->step_tick(xa.data(), 0.0f, false, false);
        int actB = twinB->step_tick(xb.data(), 0.0f, false, false);

        bool tp_tick_A = false;
        bool tp_tick_B = false;
        if (actA == ACT_EMIT_SIGNAL) {
            emit_total++;
            double vA_now = twinA->eval_valence(x_A_proto);
            if (!pre_crossed_A && !tp_credited_A && vA_now >= 0.12) {
                emit_tp++;
                tp_credited_A = true;
                tp_tick_A = true;
            }
        }
        if (actB == ACT_EMIT_SIGNAL) {
            emit_total++;
            double vB_now = twinB->eval_valence(x_A_proto);
            if (!pre_crossed_B && !tp_credited_B && vB_now <= -0.12) {
                emit_tp++;
                tp_credited_B = true;
                tp_tick_B = true;
            }
        }
        if (ev.is_quiet_ambient) {
            if (!tp_tick_A) {
                quiet_eligible_cnt++;
                if (actA == ACT_ABSTAIN) quiet_abstain_cnt++;
            }
            if (!tp_tick_B) {
                quiet_eligible_cnt++;
                if (actB == ACT_ABSTAIN) quiet_abstain_cnt++;
            }
        }
    }

    double mood_A_post = twinA->get_mood();
    double mood_B_post = twinB->get_mood();
    double v_A_post_q = twinA->eval_valence(x_ambig.data());
    double v_B_post_q = twinB->eval_valence(x_ambig.data());

    // Causal Intervention: SC11_MOOD_TRANSPLANT swaps ONLY mu_mood between Twin A and Twin B!
    if (arm == ARM_SC11_MOOD_TRANSPLANT) {
        float mA = twinA->get_mood();
        float mB = twinB->get_mood();
        twinA->set_mood(mB);
        twinB->set_mood(mA);
    }

    // Phase 1A-Ambiguous Probe (t = 600..604, plasticity frozen, IDENTICAL cue & noise)
    int final_actA = ACT_ABSTAIN, final_actB = ACT_ABSTAIN;
    std::array<int, N_ACTIONS> cntA{}, cntB{};
    for (int p = 0; p < T_PROBE; ++p) {
        int aA = twinA->step_tick(x_ambig.data(), 0.0f, false, true);
        int aB = twinB->step_tick(x_ambig.data(), 0.0f, false, true);
        cntA[aA]++;
        cntB[aB]++;
    }
    // Majority vote (tie-break to last non-abstain or abstain)
    auto pick_maj = [](const std::array<int, N_ACTIONS>& c) {
        int best = ACT_ABSTAIN;
        for (int a = 0; a < N_ACTIONS; ++a) {
            if (c[a] > c[best]) best = a;
        }
        return best;
    };
    final_actA = pick_maj(cntA);
    final_actB = pick_maj(cntB);

    // Phase 1B: Zero-External-Reward Curiosity, Noisy-TV Rejection & Deliberate Abstention
    // Runs continuously on Twin A's live medium (NO reset!)
    std::array<const float*, 3> port_cues = {
        world.get_port_cue(0), world.get_port_cue(1), world.get_port_cue(2)
    };
    std::mt19937_64 rng1b(splitmix64(seed ^ 0x1B1B1BULL));
    int nov_phase = 0;
    int fam_phase = 0;

    int early_nov = 0, late_nov = 0;
    int total_noisy = 0, total_fam = 0, late_abstain = 0;
    const int EARLY_END = T_1B / 3;       // 150
    const int LATE_START = (2 * T_1B) / 3; // 300

    for (int t = 0; t < T_1B; ++t) {
        int sel = twinA->choose_port_1b(port_cues);
        int ch = (sel >= 0 && sel < 3) ? world.port_to_channel[sel] : CH_ABSTAIN;

        if (ch == CH_ABSTAIN) {
            auto amb = world.ambient_noise(rng1b);
            twinA->observe_abstain_1b(amb.data());
        } else if (ch == CH_NOVEL) {
            int nxt = (nov_phase + 1) % 3; // predictable 3-cycle!
            auto xstim = world.noisy_copy(7 + nov_phase, rng1b, 0.06f);
            auto xnext = world.noisy_copy(7 + nxt, rng1b, 0.06f);
            twinA->observe_port_pair_1b(sel, xstim.data(), xnext.data());
            nov_phase = nxt;
        } else if (ch == CH_FAMILIAR) {
            int nxt = (fam_phase + 1) % 2; // already-learned 2-cycle!
            auto xstim = world.noisy_copy(5 + fam_phase, rng1b, 0.06f);
            auto xnext = world.noisy_copy(5 + nxt, rng1b, 0.06f);
            twinA->observe_port_pair_1b(sel, xstim.data(), xnext.data());
            fam_phase = nxt;
        } else {
            auto xstim = world.random_unit(rng1b);
            auto xnext = world.random_unit(rng1b); // pure irreducible noise!
            twinA->observe_port_pair_1b(sel, xstim.data(), xnext.data());
        }

        if (t < EARLY_END && ch == CH_NOVEL) early_nov++;
        if (t >= LATE_START) {
            if (ch == CH_NOVEL) late_nov++;
            if (ch == CH_ABSTAIN) late_abstain++;
        }
        if (ch == CH_NOISY_TV) total_noisy++;
        if (ch == CH_FAMILIAR) total_fam++;
    }

    SeedMetrics sm;
    sm.seed = seed;
    sm.choice_A = final_actA;
    sm.choice_B = final_actB;
    bool dir_div = (final_actA == ACT_APPROACH) &&
                   (final_actB == ACT_INVESTIGATE || final_actB == ACT_ABSTAIN);
    sm.twin_choice_div = dir_div ? 1.0 : 0.0;
    sm.raw_choice_div = (final_actA != final_actB) ? 1.0 : 0.0;
    sm.v_A_pre_quiet = v_A_pre;
    sm.v_A_post_quiet = v_A_post_q;
    sm.v_B_post_quiet = v_B_post_q;
    sm.silent_mood_shift_A = mood_A_post - mood_A_pre;
    sm.silent_mood_shift_B = mood_B_post - mood_B_pre;
    sm.silent_mood_sep = sm.silent_mood_shift_A - sm.silent_mood_shift_B;

    if (arm == ARM_SC11_MOOD_TRANSPLANT && base_ei_for_transplant != nullptr) {
        double fA = (final_actA != base_ei_for_transplant->choice_A) ? 1.0 : 0.0;
        double fB = (final_actB != base_ei_for_transplant->choice_B) ? 1.0 : 0.0;
        sm.mood_transplant_flip = 0.5 * (fA + fB);
    }

    sm.emits_count = emit_total;
    sm.unsolicited_signal_prec = (emit_total > 0) ? (static_cast<double>(emit_tp) / emit_total) : 0.0;
    sm.quiet_abstain_rate = (quiet_eligible_cnt > 0)
                                ? (static_cast<double>(quiet_abstain_cnt) / quiet_eligible_cnt)
                                : 0.0;

    sm.novel_early_frac = static_cast<double>(early_nov) / EARLY_END;
    sm.novel_late_frac = static_cast<double>(late_nov) / (T_1B - LATE_START);
    sm.interest_shift_delta = sm.novel_early_frac - sm.novel_late_frac;
    sm.interest_shift_rate = (sm.novel_early_frac >= 0.28 && sm.interest_shift_delta >= 0.15) ? 1.0 : 0.0;
    sm.noisy_tv_frac = static_cast<double>(total_noisy) / T_1B;
    sm.familiar_frac = static_cast<double>(total_fam) / T_1B;
    sm.satiated_abstain_rate = static_cast<double>(late_abstain) / (T_1B - LATE_START);

    sm.is_finite = twinA->is_finite_state() && twinB->is_finite_state() &&
                   std::isfinite(sm.silent_mood_sep) && std::isfinite(sm.unsolicited_signal_prec) &&
                   std::isfinite(sm.quiet_abstain_rate) && std::isfinite(sm.noisy_tv_frac);
    return sm;
}

// ============================================================================
// OS-Process Binary Checkpointing Helpers (t = 0..ckpt_tick -> save -> load -> T_TOTAL)
// ============================================================================
struct CkptBundle {
    uint64_t seed = 0;
    int ckpt_tick = DEFAULT_CKPT_TICK;
    EndogenousMedium twinA;
    std::mt19937_64 quiet_rngA;

    explicit CkptBundle(uint64_t sd, int ct)
        : seed(sd), ckpt_tick(ct), twinA(sd ^ 0x7711ULL, true, true, true),
          quiet_rngA(splitmix64(sd ^ 0xBEEF01ULL)) {}

    void save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open ckpt save: " + path);
        write_pod(ofs, seed);
        write_pod(ofs, ckpt_tick);
        twinA.serialize(ofs);
        write_rng(ofs, quiet_rngA);
        if (!ofs) throw std::runtime_error("Ckpt save write failed: " + path);
    }

    static CkptBundle load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open ckpt load: " + path);
        uint64_t sd = 0;
        int ct = 0;
        read_pod(ifs, sd);
        read_pod(ifs, ct);
        CkptBundle b(sd, ct);
        b.twinA.deserialize(ifs);
        read_rng(ifs, b.quiet_rngA);
        return b;
    }
};

static std::vector<int> run_twinA_from_ckpt(CkptBundle& b) {
    SensoryWorld world(b.seed);
    auto sched = build_phase1a_schedule(b.seed);
    std::vector<int> actions;
    // Finish Phase 1A quiet ticks from b.ckpt_tick .. T_WAKE+T_QUIET-1
    for (int t = b.ckpt_tick; t < T_WAKE + T_QUIET; ++t) {
        const auto& ev = sched[t];
        auto xa = ev.is_quiet_ambient ? world.ambient_noise(b.quiet_rngA)
                                      : world.noisy_copy(ev.proto_idx, b.quiet_rngA);
        int actA = b.twinA.step_tick(xa.data(), 0.0f, false, false);
        actions.push_back(actA);
    }
    // Probe
    auto x_ambig = world.ambiguous_cue_A();
    for (int p = 0; p < T_PROBE; ++p) {
        actions.push_back(b.twinA.step_tick(x_ambig.data(), 0.0f, false, true));
    }
    // Probe 1B
    std::array<const float*, 3> port_cues = {
        world.get_port_cue(0), world.get_port_cue(1), world.get_port_cue(2)
    };
    std::mt19937_64 rng1b(splitmix64(b.seed ^ 0x1B1B1BULL));
    int nov_phase = 0, fam_phase = 0;
    for (int t = 0; t < T_1B; ++t) {
        int sel = b.twinA.choose_port_1b(port_cues);
        actions.push_back(sel);
        int ch = (sel >= 0 && sel < 3) ? world.port_to_channel[sel] : CH_ABSTAIN;
        if (ch == CH_ABSTAIN) {
            auto amb = world.ambient_noise(rng1b);
            b.twinA.observe_abstain_1b(amb.data());
        } else if (ch == CH_NOVEL) {
            int nxt = (nov_phase + 1) % 3;
            auto xstim = world.noisy_copy(7 + nov_phase, rng1b, 0.06f);
            auto xnext = world.noisy_copy(7 + nxt, rng1b, 0.06f);
            b.twinA.observe_port_pair_1b(sel, xstim.data(), xnext.data());
            nov_phase = nxt;
        } else if (ch == CH_FAMILIAR) {
            int nxt = (fam_phase + 1) % 2;
            auto xstim = world.noisy_copy(5 + fam_phase, rng1b, 0.06f);
            auto xnext = world.noisy_copy(5 + nxt, rng1b, 0.06f);
            b.twinA.observe_port_pair_1b(sel, xstim.data(), xnext.data());
            fam_phase = nxt;
        } else {
            auto xstim = world.random_unit(rng1b);
            auto xnext = world.random_unit(rng1b);
            b.twinA.observe_port_pair_1b(sel, xstim.data(), xnext.data());
        }
    }
    return actions;
}

static CkptBundle run_twinA_until_ckpt(uint64_t seed, int ckpt_tick) {
    SensoryWorld world(seed);
    auto sched = build_phase1a_schedule(seed);
    CkptBundle b(seed, ckpt_tick);
    std::mt19937_64 rngA(splitmix64(seed ^ 0xA101ULL));
    for (int t = 0; t < T_WAKE; ++t) {
        const auto& ev = sched[t];
        auto xa = ev.is_quiet_ambient ? world.ambient_noise(rngA)
                                      : world.noisy_copy(ev.proto_idx, rngA);
        b.twinA.step_tick(xa.data(), ev.ext_val_A, ev.has_ext_val, false);
    }
    for (int t = T_WAKE; t < ckpt_tick; ++t) {
        const auto& ev = sched[t];
        auto xa = ev.is_quiet_ambient ? world.ambient_noise(b.quiet_rngA)
                                      : world.noisy_copy(ev.proto_idx, b.quiet_rngA);
        b.twinA.step_tick(xa.data(), 0.0f, false, false);
    }
    return b;
}

} // namespace so11e1

static void mean_sd(const std::vector<double>& v, double& m, double& s) {
    if (v.empty()) { m = 0.0; s = 0.0; return; }
    double sum = 0.0;
    for (double x : v) sum += x;
    m = sum / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    s = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 216101;
    int n_roots = 4;
    std::string out_path;
    std::string ckpt_save_path;
    std::string ckpt_load_path;
    std::string ckpt_out_path;
    int ckpt_tick = so11e1::DEFAULT_CKPT_TICK;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--ckpt-save" && i + 1 < argc) ckpt_save_path = argv[++i];
        else if (arg == "--ckpt-load" && i + 1 < argc) ckpt_load_path = argv[++i];
        else if (arg == "--ckpt-out" && i + 1 < argc) ckpt_out_path = argv[++i];
        else if (arg == "--ckpt-tick" && i + 1 < argc) ckpt_tick = std::stoi(argv[++i]);
        else throw std::runtime_error("Unknown arg: " + arg);
    }

    // Separate-OS-process checkpoint save mode
    if (!ckpt_save_path.empty()) {
        auto b = so11e1::run_twinA_until_ckpt(seed_start, ckpt_tick);
        b.save(ckpt_save_path);
        std::printf("Saved SC11_ENDOGENOUS_EI ckpt at t=%d for seed=%llu to %s (finite=%s)\n",
                    ckpt_tick, (unsigned long long)seed_start, ckpt_save_path.c_str(),
                    b.twinA.is_finite_state() ? "OK" : "NaN");
        return b.twinA.is_finite_state() ? 0 : 2;
    }

    // Separate-OS-process checkpoint load + resume mode
    if (!ckpt_load_path.empty()) {
        auto b = so11e1::CkptBundle::load(ckpt_load_path);
        auto acts = so11e1::run_twinA_from_ckpt(b);
        if (!ckpt_out_path.empty()) {
            std::ofstream ofs(ckpt_out_path, std::ios::binary);
            if (!ofs) throw std::runtime_error("Cannot open ckpt_out: " + ckpt_out_path);
            uint32_t na = static_cast<uint32_t>(acts.size());
            so11e1::write_pod(ofs, na);
            if (na > 0) ofs.write(reinterpret_cast<const char*>(acts.data()), na * sizeof(int));
            b.twinA.serialize(ofs);
            if (!ofs) throw std::runtime_error("Failed writing ckpt_out: " + ckpt_out_path);
        }
        return b.twinA.is_finite_state() ? 0 : 3;
    }

    auto t0 = std::chrono::steady_clock::now();

    // Verify separate-OS-process binary checkpoint parity across all n_roots for SC11_ENDOGENOUS_EI
    int ckpt_exact_roots = 0;
    double ckpt_max_abs_diff = 0.0;
    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + r;
        auto b_full = so11e1::run_twinA_until_ckpt(sd, ckpt_tick);
        auto acts_full = so11e1::run_twinA_from_ckpt(b_full);

        std::string ck = "/tmp/so11_e1_ck_" + std::to_string(sd) + ".bin";
        std::string ro = "/tmp/so11_e1_ro_" + std::to_string(sd) + ".bin";
        auto b_sp = so11e1::run_twinA_until_ckpt(sd, ckpt_tick);
        b_sp.save(ck);

        std::string cmd = "\"" + std::string(argv[0]) + "\" --ckpt-load \"" + ck + "\" --ckpt-out \"" + ro + "\"";
        int rc = std::system(cmd.c_str());
        bool ok = (rc == 0);
        if (ok) {
            std::ifstream ifs(ro, std::ios::binary);
            if (!ifs) {
                ok = false;
            } else {
                uint32_t na = 0;
                so11e1::read_pod(ifs, na);
                std::vector<int> acts_sp(na);
                if (na > 0 && !ifs.read(reinterpret_cast<char*>(acts_sp.data()), na * sizeof(int))) {
                    ok = false;
                }
                so11e1::EndogenousMedium m_loaded(sd ^ 0x7711ULL, true, true, true);
                if (ok) {
                    m_loaded.deserialize(ifs);
                    if (!ifs) ok = false;
                }
                if (ok) {
                    if (acts_sp.size() != acts_full.size()) ok = false;
                    for (size_t i = 0; ok && i < acts_sp.size(); ++i) {
                        if (acts_sp[i] != acts_full[i]) ok = false;
                    }
                    double diff = b_full.twinA.max_abs_diff(m_loaded);
                    ckpt_max_abs_diff = std::max(ckpt_max_abs_diff, diff);
                    if (diff > 0.0) ok = false;
                }
            }
        }
        std::remove(ck.c_str());
        std::remove(ro.c_str());
        if (ok) ckpt_exact_roots++;
    }

    std::vector<so11e1::ArmId> arms = {
        so11e1::ARM_SC11_ENDOGENOUS_EI,
        so11e1::ARM_SC11_GLOBAL_KWTA,
        so11e1::ARM_SC11_NO_STC_SILENCE,
        so11e1::ARM_SC11_NO_MOOD,
        so11e1::ARM_SC11_MOOD_TRANSPLANT,
        so11e1::ARM_STRONG_GRU_POLICY,
        so11e1::ARM_EXPLICIT_BAYES_FILTER,
        so11e1::ARM_REACTIVE_MLP_NO_INNER
    };

    std::map<so11e1::ArmId, std::vector<so11e1::SeedMetrics>> all_res;
    for (int r = 0; r < n_roots; ++r) {
        all_res[so11e1::ARM_SC11_ENDOGENOUS_EI].push_back(
            so11e1::run_lifetime(so11e1::ARM_SC11_ENDOGENOUS_EI, seed_start + r));
    }
    for (auto arm : arms) {
        if (arm == so11e1::ARM_SC11_ENDOGENOUS_EI) continue;
        for (int r = 0; r < n_roots; ++r) {
            const auto* base_ptr = (arm == so11e1::ARM_SC11_MOOD_TRANSPLANT)
                                       ? &all_res[so11e1::ARM_SC11_ENDOGENOUS_EI][r]
                                       : nullptr;
            all_res[arm].push_back(so11e1::run_lifetime(arm, seed_start + r, base_ptr));
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    std::printf("\nEXP-0012 SO-11 Thrust 1 — Endogenous Living Medium (T=%d) | Seeds=%llu..%llu (n=%d) | ckpt_os=%d/%d (diff=%.1e) | %.2fs\n",
                so11e1::T_TOTAL, (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1), n_roots,
                ckpt_exact_roots, n_roots, ckpt_max_abs_diff, elapsed_s);
    std::printf("%-24s | %5s %5s %6s %5s %6s %5s | %6s %6s %6s %6s | %s\n",
                "ARM", "TW_DV", "M_SEP", "TX_FL", "EM_PR", "QT_AB", "EMIT",
                "SHF_R", "SHF_D", "NSY_TV", "SAT_AB", "FIN");
    std::printf("%s\n", std::string(110, '-').c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"EXP0012_SO11_E1_ENDOGENOUS_LIFE\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"runtime_sec\": " << elapsed_s << ",\n";
    js << "  \"ckpt_os_exact_roots\": " << ckpt_exact_roots << ",\n";
    js << "  \"ckpt_os_max_abs_diff\": " << ckpt_max_abs_diff << ",\n";
    js << "  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        auto arm = arms[ai];
        const auto& res = all_res[arm];
        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : res) v.push_back(fn(x));
            return v;
        };
        double tw_m, tw_s, rdv_m, rdv_s, ms_m, ms_s, tx_m, tx_s, ep_m, ep_s, qa_m, qa_s, em_m, em_s;
        double sr_m, sr_s, sd_m, sd_s, nt_m, nt_s, sa_m, sa_s, ne_m, ne_s, nl_m, nl_s;
        mean_sd(ext([](const auto& x){ return x.twin_choice_div; }), tw_m, tw_s);
        mean_sd(ext([](const auto& x){ return x.raw_choice_div; }), rdv_m, rdv_s);
        mean_sd(ext([](const auto& x){ return x.silent_mood_sep; }), ms_m, ms_s);
        mean_sd(ext([](const auto& x){ return x.mood_transplant_flip; }), tx_m, tx_s);
        mean_sd(ext([](const auto& x){ return x.unsolicited_signal_prec; }), ep_m, ep_s);
        mean_sd(ext([](const auto& x){ return x.quiet_abstain_rate; }), qa_m, qa_s);
        mean_sd(ext([](const auto& x){ return static_cast<double>(x.emits_count); }), em_m, em_s);
        mean_sd(ext([](const auto& x){ return x.interest_shift_rate; }), sr_m, sr_s);
        mean_sd(ext([](const auto& x){ return x.interest_shift_delta; }), sd_m, sd_s);
        mean_sd(ext([](const auto& x){ return x.noisy_tv_frac; }), nt_m, nt_s);
        mean_sd(ext([](const auto& x){ return x.satiated_abstain_rate; }), sa_m, sa_s);
        mean_sd(ext([](const auto& x){ return x.novel_early_frac; }), ne_m, ne_s);
        mean_sd(ext([](const auto& x){ return x.novel_late_frac; }), nl_m, nl_s);

        bool fin = true;
        for (const auto& x : res) if (!x.is_finite) fin = false;

        std::printf("%-24s | %5.3f %+5.2f %6.3f %5.3f %6.3f %5.1f | %6.3f %+6.3f %6.3f %6.3f | %s\n",
                    so11e1::arm_name(arm).c_str(),
                    tw_m, ms_m, tx_m, ep_m, qa_m, em_m,
                    sr_m, sd_m, nt_m, sa_m, fin ? "OK" : "NaN");

        js << "    \"" << so11e1::arm_name(arm) << "\": {\n";
        js << "      \"twin_choice_div_mean\": " << tw_m << ", \"twin_choice_div_sd\": " << tw_s << ",\n";
        js << "      \"raw_choice_div_mean\": " << rdv_m << ", \"raw_choice_div_sd\": " << rdv_s << ",\n";
        js << "      \"silent_mood_sep_mean\": " << ms_m << ", \"silent_mood_sep_sd\": " << ms_s << ",\n";
        js << "      \"mood_transplant_flip_mean\": " << tx_m << ", \"mood_transplant_flip_sd\": " << tx_s << ",\n";
        js << "      \"unsolicited_signal_prec_mean\": " << ep_m << ", \"unsolicited_signal_prec_sd\": " << ep_s << ",\n";
        js << "      \"quiet_abstain_rate_mean\": " << qa_m << ", \"quiet_abstain_rate_sd\": " << qa_s << ",\n";
        js << "      \"emits_count_mean\": " << em_m << ",\n";
        js << "      \"interest_shift_rate_mean\": " << sr_m << ", \"interest_shift_rate_sd\": " << sr_s << ",\n";
        js << "      \"interest_shift_delta_mean\": " << sd_m << ", \"interest_shift_delta_sd\": " << sd_s << ",\n";
        js << "      \"novel_early_frac_mean\": " << ne_m << ", \"novel_late_frac_mean\": " << nl_m << ",\n";
        js << "      \"noisy_tv_frac_mean\": " << nt_m << ", \"noisy_tv_frac_sd\": " << nt_s << ",\n";
        js << "      \"satiated_abstain_rate_mean\": " << sa_m << ", \"satiated_abstain_rate_sd\": " << sa_s << ",\n";
        js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            const auto& x = res[r];
            js << "{\"seed\":" << x.seed
               << ",\"cA\":" << x.choice_A << ",\"cB\":" << x.choice_B
               << ",\"tw_div\":" << x.twin_choice_div
               << ",\"raw_div\":" << x.raw_choice_div
               << ",\"vA_pre_q\":" << x.v_A_pre_quiet
               << ",\"vA_post_q\":" << x.v_A_post_quiet
               << ",\"vB_post_q\":" << x.v_B_post_quiet
               << ",\"m_shf_A\":" << x.silent_mood_shift_A
               << ",\"m_shf_B\":" << x.silent_mood_shift_B
               << ",\"m_sep\":" << x.silent_mood_sep
               << ",\"tx_flip\":" << x.mood_transplant_flip
               << ",\"emit_prec\":" << x.unsolicited_signal_prec
               << ",\"emits\":" << x.emits_count
               << ",\"q_abstain\":" << x.quiet_abstain_rate
               << ",\"nov_early\":" << x.novel_early_frac
               << ",\"nov_late\":" << x.novel_late_frac
               << ",\"shf_rate\":" << x.interest_shift_rate
               << ",\"noisy_tv\":" << x.noisy_tv_frac
               << ",\"sat_abstain\":" << x.satiated_abstain_rate
               << ",\"fin\":" << (x.is_finite ? "true" : "false") << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved JSON to %s\n", out_path.c_str());
    }
    return 0;
}
