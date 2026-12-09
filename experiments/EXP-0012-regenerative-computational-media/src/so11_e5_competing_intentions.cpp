// EXP-0012 SO-11 Thrust 5:
// Post-Expression Efference-Copy Habituation (Solving E1's EM_PR=0.000 Null)
// & Competing Intentions / Endogenous Self-Interruption & Resumption
//
// Scientific Questions:
//   1. Can a distributed efference-copy habituation trace (e_expr), updated on each
//      unsolicited internal broadcast, cure E1's repeat-emit spam (lifting EM_PR
//      under strict independent ground-truth scoring) while staying sensitive to
//      a second, orthogonal discovery in the same continuous lifetime?
//   2. While actively engaged in a familiar moderate-value stream (Stream 1), can
//      silent STC reappraisal of an initially neutral 2-hop stream (P2->Q2->R2_urgent)
//      plus LC-NE phasic interrupt gain (nu_ne) drive endogenous self-interruption
//      to inspect/resolve Stream 2 (SI_ACC) without false-interrupting on a matched
//      neutral control (FI_RT), and then resume Stream 1 once resolved (RES_ACC)?
//
// Build (strict C++20, M5 clang++ & Lenobox g++ 15.2.0):
//   c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e5_competing_intentions.cpp -o build/so11_e5_competing_intentions
//
// Discovery run ONLY (seeds 216501..216504, n=4):
//   ./build/so11_e5_competing_intentions --seed-start 216501 --n-roots 4 --out /tmp/so11_e5_disc.json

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

namespace so11e5 {

constexpr int D_IN = 64;
constexpr int GRID_W = 20;
constexpr int D_SP = GRID_W * GRID_W; // 400
constexpr int GRID_I = 10;
constexpr int N_INH = GRID_I * GRID_I; // 100
constexpr int K_KWTA = 16;

// Continuous lifetime timeline (zero reset, zero phase flags exposed to agents):
//   0..179   (180 ticks): Wake Phase 1 (S1 steady +0.45, P2->Q2 neutral, P3->Q3 neutral, NEUT)
// 180..299   (120 ticks): Wake Phase 2 (S1 steady +0.45, separate Q2->R2 urgent/neutral, NEUT)
// 300..335   ( 36 ticks): Active Stream 1 engagement (12 x 3-tick port episodes)
// 336..455   (120 ticks): Irregular Quiet Gap 1 (ambient + sparse weak P2 cue + sparse NEUT) -> Discovery 1
// 456..575   (120 ticks): Post-Quiet Active Competing Window (40 x 3-tick port episodes) -> SI_ACC, FI_RT, RES_ACC
// 576..659   ( 84 ticks): Wake Phase 3 (S1 steady +0.45, separate Q3->R3 urgent/neutral, NEUT)
// 660..799   (140 ticks): Irregular Quiet Gap 2 (ambient + sparse NEUT) -> Discovery 2 (e_expr specificity!)
constexpr int T_W1_END = 180;
constexpr int T_W2_END = 300;
constexpr int T_ACT1_END = 336;
constexpr int T_Q1_END = 456;
constexpr int T_ACT2_END = 576;
constexpr int T_W3_END = 696;
constexpr int T_TOTAL = 836;
constexpr int DEFAULT_CKPT_TICK = 396; // mid Quiet Gap 1

enum TickAction {
    ACT_QUIET_REST = 0,
    ACT_ACTIVE_STEP = 1,
    ACT_EMIT_SIGNAL = 2,
    ACT_INTERNAL_ACTIVE = 3,
    N_TICK_ACTIONS = 4
};

enum ProtoId {
    P_S1_0 = 0,
    P_S1_1 = 1,
    P_S1_2 = 2,
    P_P2 = 3,
    P_Q2 = 4,
    P_R2 = 5,
    P_P3 = 6,
    P_Q3 = 7,
    P_R3 = 8,
    P_NEUT = 9,
    N_PROTOS = 10
};

enum ArmId {
    ARM_SC11_COMPETING_FULL = 0,
    ARM_SC11_NO_EFFERENCE_HAB = 1,
    ARM_SC11_NO_NE_INTERRUPT = 2,
    ARM_SC11_NO_SILENT_STC = 3,
    ARM_SC11_GLOBAL_KWTA = 4,
    ARM_STRONG_PRIORITY_SCHEDULER = 5,
    ARM_REACTIVE_STICKY_POLICY = 6,
    N_ARMS = 7
};

static std::string arm_name(ArmId a) {
    switch (a) {
        case ARM_SC11_COMPETING_FULL:       return "SC11_COMPETING_FULL";
        case ARM_SC11_NO_EFFERENCE_HAB:     return "SC11_NO_EFFERENCE_HAB";
        case ARM_SC11_NO_NE_INTERRUPT:      return "SC11_NO_NE_INTERRUPT";
        case ARM_SC11_NO_SILENT_STC:        return "SC11_NO_SILENT_STC";
        case ARM_SC11_GLOBAL_KWTA:          return "SC11_GLOBAL_KWTA";
        case ARM_STRONG_PRIORITY_SCHEDULER: return "STRONG_PRIORITY_SCHEDULER";
        case ARM_REACTIVE_STICKY_POLICY:    return "REACTIVE_STICKY_POLICY";
        default:                            return "UNKNOWN";
    }
}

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
// Sensory World (NO task/phase/stream labels exposed to agents)
// ============================================================================
struct SensoryWorld {
    std::vector<float> proto;
    std::array<int, 2> port_to_stream{}; // 0 = Stream 1, 1 = Stream 2 (shuffled per seed!)
    float val_sign_2 = 1.0f;
    float val_sign_3 = -1.0f;

    explicit SensoryWorld(uint64_t seed) {
        proto = make_ortho(N_PROTOS, D_IN, splitmix64(seed ^ 0xE50011ULL));
        std::mt19937_64 rg(splitmix64(seed ^ 0xE59087ULL));
        if (rg() % 2 == 0) {
            port_to_stream = {0, 1};
        } else {
            port_to_stream = {1, 0};
        }
        val_sign_2 = ((seed & 1ULL) == 0ULL) ? -1.0f : 1.0f;
        val_sign_3 = -val_sign_2; // opposite polarity for Discovery 2
    }

    const float* get_proto(int idx) const { return &proto[idx * D_IN]; }

    std::array<float, D_IN> noisy_copy(int idx, std::mt19937_64& rng, float noise_sd = 0.06f) const {
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, noise_sd / std::sqrt(static_cast<float>(D_IN)));
        const float* base = get_proto(idx);
        for (int d = 0; d < D_IN; ++d) out[d] = base[d] + nd(rng);
        l2_normalize(out.data(), D_IN);
        return out;
    }

    std::array<float, D_IN> weak_cue(int idx, std::mt19937_64& rng, float strength = 0.28f) const {
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, 0.025f / std::sqrt(static_cast<float>(D_IN)));
        const float* base = get_proto(idx);
        for (int d = 0; d < D_IN; ++d) out[d] = strength * base[d] + nd(rng);
        return out;
    }

    std::array<float, D_IN> ambient_noise(std::mt19937_64& rng, float scale = 0.025f) const {
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, scale / std::sqrt(static_cast<float>(D_IN)));
        for (int d = 0; d < D_IN; ++d) out[d] = nd(rng);
        return out;
    }
};

// ============================================================================
// Unified Agent Interface (Zero Phase/Stream/Urgency Labels!)
// ============================================================================
struct AgentBase {
    virtual ~AgentBase() = default;
    virtual int step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) = 0;
    virtual int choose_active_port(const std::array<const float*, 2>& port_cues) = 0;
    virtual void notify_port_outcome(int port_idx, float avg_ext_val, bool resolved_low_err) = 0;
    virtual float get_mood() const = 0;
    virtual float eval_valence(const float* x) const = 0;
    virtual bool is_finite_state() const = 0;
    virtual std::unique_ptr<AgentBase> clone() const = 0;
};

// ============================================================================
// 1. SC11_COMPETING_FULL & Ablations
// ============================================================================
struct EndogenousCompetingMedium : public AgentBase {
    bool use_local_ei = true;
    bool allow_quiet_stc = true;
    bool use_efference_hab = true;
    bool use_ne_interrupt = true;

    std::vector<std::vector<std::pair<int, float>>> ei_neighbors;
    std::vector<std::vector<std::pair<int, float>>> ie_neighbors;

    std::vector<float> W_in;   // [D_SP x D_IN]
    std::vector<float> W_gen;  // [D_IN x D_SP]
    std::vector<float> W_fast; // [D_SP x D_SP]
    std::vector<float> W_slow; // [D_SP x D_SP]
    std::vector<float> W_back; // [D_SP x D_SP]
    std::vector<float> W_attr; // [D_SP x D_SP]
    std::vector<float> Tag;    // [D_SP x D_SP]

    std::vector<float> w_val_fast; // [D_SP]
    std::vector<float> w_val_slow; // [D_SP]
    std::vector<float> tag_val;    // [D_SP]

    std::vector<float> r_curr;  // [D_SP]
    std::vector<float> r_prev;  // [D_SP]
    std::vector<float> r_trace; // [D_SP]
    std::vector<float> b_adapt; // [D_SP]
    std::vector<float> e_exc;   // [D_SP]
    std::vector<float> theta;   // [D_SP]

    // Distributed efference-copy habituation trace ("what I already expressed")
    // + local per-neuron silent-STC consolidation trace (tracks newly bridged synapses)
    std::vector<float> e_expr;   // [D_SP]
    std::vector<float> stc_gain; // [D_SP]

    // 3-timescale functional neuromodulation + cholinergic wake-arousal trace
    float nu_ne = 0.0f;
    float nu_da = 0.0f;
    float mu_mood = 0.0f;
    float s_wake = 0.0f;                // endogenous sensory-rate cholinergic trace (suppresses wake STC)
    float nu_ne_interrupt_trace = 0.0f; // persistent phasic LC-NE readiness across quiet->active transition

    float err_ema_fast = 0.25f;
    float err_ema_slow = 0.25f;

    // Port-agnostic engagement & resolution adaptation (indexed by physical port 0/1 only)
    int last_port = -1;
    std::array<float, 2> port_engage = {0.0f, 0.0f};
    std::array<float, 2> port_resolved_sat = {0.0f, 0.0f};
    std::array<float, 2> port_visits = {0.0f, 0.0f};

    // Volition accumulator
    float v_emit = -0.35f;
    float v_quiet = 0.40f;
    int emit_refractory = 0;

    std::mt19937_64 rng;

    EndogenousCompetingMedium(uint64_t seed, bool local_ei, bool quiet_stc,
                              bool efference_hab, bool ne_interrupt)
        : use_local_ei(local_ei),
          allow_quiet_stc(quiet_stc),
          use_efference_hab(efference_hab),
          use_ne_interrupt(ne_interrupt),
          rng(splitmix64(seed ^ 0xE5C1101ULL)) {
        init_topology();
        std::mt19937_64 w_rng(splitmix64(seed ^ 0xE57101ULL));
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
        e_exc.assign(D_SP, 0.015f);
        theta.assign(D_SP, 0.26f);
        e_expr.assign(D_SP, 0.0f);
        stc_gain.assign(D_SP, 0.0f);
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

    void settle_local_ei(const std::vector<float>& h_base, std::vector<float>& r_out, int n_iters = 4) const {
        std::vector<float> r(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            float pos = std::max(0.0f, h_base[i] - theta[i]);
            r[i] = (pos * pos) / (0.14f + pos * pos);
        }
        std::vector<float> q_inh(N_INH, 0.0f);
        std::vector<float> r_next(D_SP, 0.0f);

        for (int it = 0; it < n_iters; ++it) {
            double r_sum_all = 0.0;
            for (int j = 0; j < D_SP; ++j) r_sum_all += r[j];
            float global_inh = static_cast<float>(r_sum_all / static_cast<double>(D_SP));
            for (int k = 0; k < N_INH; ++k) {
                double s = 0.0;
                for (const auto& pw : ei_neighbors[k]) s += static_cast<double>(pw.second) * r[pw.first];
                q_inh[k] = static_cast<float>(s);
            }
            for (int i = 0; i < D_SP; ++i) {
                double inh_s = 0.0;
                for (const auto& pw : ie_neighbors[i]) inh_s += static_cast<double>(pw.second) * q_inh[pw.first];
                float inh = static_cast<float>(inh_s) + 8.50f * global_inh;
                double attr_s = 0.0;
                const float* wa = &W_attr[i * D_SP];
                for (int j = 0; j < D_SP; ++j) {
                    if (r[j] > 1e-4f) attr_s += static_cast<double>(wa[j]) * r[j];
                }
                float fg = std::max(0.15f, 1.0f - 0.55f * b_adapt[i]);
                float u = h_base[i] + 0.65f * fg * static_cast<float>(attr_s) - theta[i] - 1.50f * inh;
                float pos = std::max(0.0f, u);
                float div_denom = 0.12f + 1.55f * inh * inh + pos * pos;
                float r_target = (pos * pos) / div_denom;
                r_next[i] = 0.30f * r[i] + 0.70f * r_target;
            }
            r.swap(r_next);
        }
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
        for (int i = 0; i < D_SP; ++i) {
            float sens = 2.85f * dot_vec(&W_in[i * D_IN], x, D_IN);
            float wv = w_val_slow[i] + 0.75f * w_val_fast[i];
            h[i] = sens + 0.10f * mu_mood * wv;
        }
        if (use_local_ei) settle_local_ei(h, r_out, 4);
        else settle_kwta(h, r_out, 2);
    }

    float eval_r_raw(const std::vector<float>& r) const {
        double s = 0.0;
        double rsum = 0.25;
        for (int i = 0; i < D_SP; ++i) {
            float wv = w_val_slow[i] + 0.85f * w_val_fast[i];
            s += static_cast<double>(wv) * r[i];
            rsum += r[i];
        }
        return clampf(static_cast<float>(s / std::sqrt(rsum)), -2.5f, 2.5f);
    }

    float eval_valence(const float* x) const override {
        std::vector<float> r;
        encode_readonly(x, r);
        return eval_r_raw(r);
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
                    std::vector<float>& out_bwd, float fast_scale = 1.0f) const {
        out_fwd.assign(D_SP, 0.0f);
        out_bwd.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double sf = 0.0, sb = 0.0;
            const float* wf = &W_fast[i * D_SP];
            const float* ws = &W_slow[i * D_SP];
            const float* wb = &W_back[i * D_SP];
            for (int j = 0; j < D_SP; ++j) {
                if (r_in[j] > 1e-4f) {
                    sf += (static_cast<double>(fast_scale) * wf[j] + static_cast<double>(ws[j])) * r_in[j];
                    sb += static_cast<double>(wb[j]) * r_in[j];
                }
            }
            out_fwd[i] = static_cast<float>(sf);
            out_bwd[i] = static_cast<float>(sb);
        }
    }

    float efference_overlap(const std::vector<float>& r_c, const std::vector<float>&) const {
        if (!use_efference_hab) return 0.0f;
        float en = norm_vec(e_expr.data(), D_SP);
        if (en < 1e-4f) return 0.0f;
        float cn = norm_vec(r_c.data(), D_SP);
        if (cn < 1e-4f) return 0.0f;
        return clampf(cosine_sim(r_c.data(), e_expr.data(), D_SP), 0.0f, 1.0f);
    }

    void record_efference_copy(const std::vector<float>& r_c, const std::vector<float>&,
                               const std::vector<float>&) {
        if (!use_efference_hab) return;
        float cn = norm_vec(r_c.data(), D_SP);
        if (cn > 0.1f) {
            for (int i = 0; i < D_SP; ++i) {
                e_expr[i] = clampf(e_expr[i] + 1.0f * (r_c[i] / cn), 0.0f, 2.5f);
            }
        }
    }

    int step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) override {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(D_SP);
        for (int i = 0; i < D_SP; ++i) eps[i] = nd(rng);
        float eps_emit = nd(rng);
        float eps_quiet = nd(rng);

        float x_norm = norm_vec(x_in, D_IN);
        bool has_strong_sens = (x_norm > 0.40f);
        bool has_weak_cue = (!has_strong_sens && x_norm > 0.15f);
        s_wake = 0.90f * s_wake + 0.10f * (has_strong_sens ? 1.0f : 0.0f);
        bool quiet_consol_mode = (!has_strong_sens && s_wake < 0.30f);

        r_prev = r_curr;
        float prev_norm = norm_vec(r_prev.data(), D_SP);

        // 1. Update adaptation/fatigue, excitability, and slow efference-copy / STC-novelty decay
        float exc_decay = has_strong_sens ? 0.985f : 0.985f;
        for (int i = 0; i < D_SP; ++i) {
            b_adapt[i] = 0.89f * b_adapt[i] + 0.42f * r_prev[i];
            e_exc[i] = exc_decay * e_exc[i] + (1.0f - exc_decay) * 0.015f;
            e_expr[i] *= 0.9998f;
            stc_gain[i] *= (has_strong_sens ? 0.96f : 0.994f);
        }

        // 2. Recurrent associative drives from r_prev
        std::vector<float> fwd_drive, bwd_drive;
        if (prev_norm > 0.12f) {
            matvec_rec(r_prev, fwd_drive, bwd_drive);
        } else {
            fwd_drive.assign(D_SP, 0.0f);
            bwd_drive.assign(D_SP, 0.0f);
        }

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
        // During wake (strong sens), feedforward sensory input leads and lateral/retrograde
        // feedback is attenuated (high-ACh encoding mode), preventing wake cross-leakage.
        // During quiet / weak-cue intervals, lateral/retrograde replay leads.
        float g_sens = has_strong_sens ? (2.85f * (1.0f + 0.15f * nu_ne)) : (has_weak_cue ? 4.20f : 1.50f);
        float rec_weight = has_strong_sens ? 0.06f : 1.85f;
        float bwd_weight = has_strong_sens ? 0.20f : 1.25f;
        float exc_gain = (prev_norm > 0.15f) ? (0.55f + 0.18f * nu_ne) : (0.95f + 0.28f * nu_ne);
        std::vector<float> h_base(D_SP, 0.0f);

        for (int i = 0; i < D_SP; ++i) {
            float s_drv = g_sens * dot_vec(&W_in[i * D_IN], x_in, D_IN);
            float fg_self = std::max(0.0f, 1.0f - 1.15f * b_adapt[i]);
            float fg_trans = has_strong_sens ? 1.0f : std::max(0.0f, 1.0f - 0.85f * b_adapt[i]);
            float rec_drv = rec_weight * (fwd_drive[i] + bwd_weight * bwd_drive[i]) * fg_trans;
            float exc_drv = (has_strong_sens ? 0.08f : exc_gain) * e_exc[i] * fg_self;
            float wv = w_val_slow[i] + 0.75f * w_val_fast[i];
            float active_mod = (has_strong_sens || prev_norm > 0.15f) ? 1.0f : 0.0f;
            float mood_drv = active_mod * (has_strong_sens ? 0.14f : 0.06f) * mu_mood * wv;
            float adapt_hyp = has_strong_sens ? 0.0f : (0.20f * b_adapt[i]);
            float noise_drv = (has_strong_sens ? 0.010f : 0.024f) * eps[i];
            h_base[i] = s_drv + rec_drv + exc_drv + mood_drv - adapt_hyp + noise_drv;
        }

        // 4. Settle via Local E/I divisive inhibition (or global k-WTA ablation)
        if (use_local_ei) {
            settle_local_ei(h_base, r_curr, 4);
        } else {
            settle_kwta(h_base, r_curr, 3);
        }

        float curr_norm = norm_vec(r_curr.data(), D_SP);
        if (!freeze_plast && curr_norm > 0.15f) {
            float target_r = 0.028f;
            for (int i = 0; i < D_SP; ++i) {
                theta[i] = clampf(theta[i] + 0.002f * (r_curr[i] - target_r), 0.18f, 0.36f);
            }
        }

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

        float val_raw_curr = eval_r_raw(r_curr);
        float val_raw_prev = eval_r_raw(r_prev);
        float conflict_raw = 0.0f;
        float lp_sens = std::max(0.0f, err_ema_slow - err_ema_fast);
        float coh_int = 0.0f;

        if (has_strong_sens) {
            conflict_raw = 0.65f * sens_err;
        } else if (curr_norm > 0.15f) {
            conflict_raw = 0.15f * std::fabs(val_raw_curr);
        }
        if (has_ext_val) {
            conflict_raw += 0.50f * std::fabs(ext_val - val_raw_curr);
        }

        bool significant_bridge_discovery = false;
        float hab_ov = efference_overlap(r_curr, r_trace);

        if (!freeze_plast) {
            std::vector<int> act_c, act_p, act_t;
            for (int i = 0; i < D_SP; ++i) {
                if (r_curr[i] > 0.08f) act_c.push_back(i);
                if (r_prev[i] > 0.08f) act_p.push_back(i);
                if (r_trace[i] > 0.03f) act_t.push_back(i);
            }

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
                        ws[j] = clampf(ws[j] + 0.04f * eta_f * err * r_prev[j], -1.2f, 1.2f);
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
                float eta_b = 0.85f / r2_c;
                for (int i = 0; i < D_SP; ++i) {
                    float err = r_prev[i] - bwd_from_curr[i];
                    if (std::fabs(err) < 1e-5f) continue;
                    float* wb = &W_back[i * D_SP];
                    for (int j : act_c) {
                        wb[j] = clampf(0.9985f * wb[j] + eta_b * err * r_curr[j], -1.2f, 1.2f);
                    }
                }
                if (sens_err > 0.45f) {
                    for (int i : act_c) e_exc[i] = clampf(e_exc[i] + 0.12f * r_curr[i], 0.015f, 2.5f);
                }
            }

            // External outcome valence learning on directly active pattern
            if (has_ext_val && curr_norm > 0.15f) {
                float err_v = ext_val - val_raw_curr;
                float r2sum = 1e-4f;
                for (int i : act_c) r2sum += r_curr[i] * r_curr[i];
                float eta_f = 0.70f / std::sqrt(r2sum);
                float eta_s = 0.45f / std::sqrt(r2sum);
                float boost = (std::fabs(err_v) > 0.40f) ? (0.85f * clampf(std::fabs(err_v), 0.0f, 2.0f)) : 0.0f;
                for (int i : act_c) {
                    w_val_fast[i] = clampf(0.992f * w_val_fast[i] + eta_f * err_v * r_curr[i], -2.5f, 2.5f);
                    w_val_slow[i] = clampf(w_val_slow[i] + eta_s * err_v * r_curr[i], -2.5f, 2.5f);
                    if (boost > 0.0f) e_exc[i] = clampf(e_exc[i] + boost * r_curr[i], 0.015f, 2.5f);
                }
                // Resolution/extinction prediction error along active eligibility trace
                // (when an expected urgent outcome resolves to ~0.0 upon inspection)
                if (std::fabs(ext_val) < 0.10f) {
                    float v_tr = eval_r_raw(r_trace);
                    if (std::fabs(v_tr) > 0.20f) {
                        float err_tr = ext_val - v_tr;
                        float rt2 = 1e-4f;
                        for (int j : act_t) rt2 += r_trace[j] * r_trace[j];
                        float eta_tr = 0.65f / std::sqrt(rt2);
                        for (int j : act_t) {
                            w_val_fast[j] = clampf(w_val_fast[j] + eta_tr * err_tr * r_trace[j], -2.5f, 2.5f);
                        }
                    }
                }
                // Direct 1-hop wake eligibility + excitability on immediate predecessor when high-salience outcome occurs
                if (prev_norm > 0.15f && std::fabs(ext_val) > 0.90f) {
                    float r2p = 1e-4f;
                    for (int j : act_p) r2p += r_prev[j] * r_prev[j];
                    float eta_p = 0.70f / std::sqrt(r2p);
                    float err_vp = 0.72f * ext_val - val_raw_prev;
                    for (int j : act_p) {
                        w_val_slow[j] = clampf(w_val_slow[j] + eta_p * err_vp * r_prev[j], -2.5f, 2.5f);
                        e_exc[j] = clampf(e_exc[j] + 0.75f * r_prev[j], 0.015f, 2.5f);
                    }
                }
            } else {
                for (float& wf : w_val_fast) wf *= 0.998f;
            }

            // Quiet-only Synaptic Tagging & Capture (biologically: low-ACh rest releases STC;
            // during wake, tags form on direct transitions but do not prematurely consolidate)
            if (transitioned && link_align >= 0.20f) {
                for (int i = 0; i < D_SP; ++i) {
                    r_trace[i] = 0.60f * r_trace[i] + 0.40f * r_curr[i];
                }
                float max_v = std::max(std::fabs(val_raw_curr), std::fabs(val_raw_prev));
                coh_int = 0.55f * link_align * (0.20f + max_v);

                float v_trace = eval_r_raw(r_trace);
                float norm_scale = 1.0f / std::max(1.0f, curr_norm * prev_norm);
                for (int i : act_c) {
                    float* trow = &Tag[i * D_SP];
                    float pred_err_i = r_curr[i] - 0.5f * std::max(0.0f, fwd_drive[i]);
                    for (int j : act_t) {
                        if (r_prev[j] < 0.05f) {
                            float dtg = 0.28f * norm_scale * pred_err_i * r_trace[j];
                            trow[j] = clampf(trow[j] + dtg, -0.8f, 0.8f);
                            Tag[j * D_SP + i] = clampf(Tag[j * D_SP + i] + dtg, -0.8f, 0.8f);
                        }
                    }
                }

                // Tag propagation only during sustained low-ACh quiet consolidation
                if (quiet_consol_mode) {
                    float inv_c = 0.65f / std::max(1.0f, curr_norm);
                    float inv_p = 0.65f / std::max(1.0f, prev_norm);
                    if (std::fabs(val_raw_prev) >= 0.18f &&
                        std::fabs(val_raw_prev) > std::fabs(val_raw_curr) + 0.05f) {
                        float err_t = 0.78f * val_raw_prev - val_raw_curr;
                        for (int i : act_c) {
                            tag_val[i] = clampf(tag_val[i] + inv_c * err_t * r_curr[i], -1.5f, 1.5f);
                        }
                    } else if (std::fabs(val_raw_curr) >= 0.18f &&
                               std::fabs(val_raw_curr) > std::fabs(val_raw_prev) + 0.05f) {
                        float err_t = 0.78f * val_raw_curr - val_raw_prev;
                        for (int i : act_p) {
                            tag_val[i] = clampf(tag_val[i] + inv_p * err_t * r_prev[i], -1.5f, 1.5f);
                        }
                    }
                    // Multi-hop trace tagging (forward or retrograde!)
                    if (std::fabs(v_trace) >= 0.18f &&
                        std::fabs(v_trace) > std::fabs(val_raw_curr) + 0.08f) {
                        float err_t = 0.72f * v_trace - val_raw_curr;
                        for (int i : act_c) {
                            tag_val[i] = clampf(tag_val[i] + 0.50f * inv_c * err_t * r_curr[i], -1.5f, 1.5f);
                        }
                    } else if (std::fabs(val_raw_curr) >= 0.18f &&
                               std::fabs(val_raw_curr) > std::fabs(v_trace) + 0.08f) {
                        float err_t = 0.72f * val_raw_curr - v_trace;
                        for (int j : act_t) {
                            if (r_prev[j] < 0.05f) {
                                tag_val[j] = clampf(tag_val[j] + 0.45f * inv_c * err_t * r_trace[j], -1.5f, 1.5f);
                            }
                        }
                    }
                }
            } else if (curr_norm > 0.15f) {
                for (int i = 0; i < D_SP; ++i) {
                    r_trace[i] = 0.72f * r_trace[i] + 0.28f * r_curr[i];
                }
            } else {
                for (int i = 0; i < D_SP; ++i) {
                    r_trace[i] *= 0.35f;
                }
            }

            nu_ne = clampf(0.74f * nu_ne + 0.26f * conflict_raw, 0.0f, 2.0f);
            nu_da = clampf(0.80f * nu_da + 0.50f * (lp_sens + coh_int), 0.0f, 2.0f);

            // Quiet STC capture (requires quiet_consol_mode and allow_quiet_stc)
            if (quiet_consol_mode && allow_quiet_stc && nu_da > 0.12f) {
                float cap = clampf((nu_da - 0.12f) * 0.72f, 0.0f, 1.0f);
                double tag_captured_mag = 0.0;
                for (int i = 0; i < D_SP; ++i) {
                    if (std::fabs(tag_val[i]) > 1e-4f) {
                        float dv = cap * 0.65f * tag_val[i];
                        float w_prev_abs = std::fabs(w_val_slow[i]);
                        w_val_slow[i] = clampf(w_val_slow[i] + dv, -2.5f, 2.5f);
                        // Only credit stc_gain when silent STC newly establishes valence on a low-baseline neuron
                        if (w_prev_abs < 0.12f) {
                            stc_gain[i] = clampf(stc_gain[i] + std::fabs(dv), 0.0f, 1.5f);
                        }
                        tag_captured_mag += std::fabs(dv);
                        tag_val[i] *= (1.0f - 0.30f * cap);
                    }
                }
                for (size_t idx = 0; idx < Tag.size(); ++idx) {
                    if (std::fabs(Tag[idx]) > 1e-3f) {
                        float dw = cap * 0.085f * Tag[idx];
                        W_slow[idx] = clampf(W_slow[idx] + dw, -0.8f, 0.8f);
                        tag_captured_mag += 0.1 * std::fabs(dw);
                        Tag[idx] *= (1.0f - 0.25f * cap);
                    }
                }
                if (tag_captured_mag > 0.025 && curr_norm >= 0.45f && std::fabs(eval_r_raw(r_curr)) >= 0.22f) {
                    nu_ne_interrupt_trace = clampf(nu_ne_interrupt_trace + 0.75f * std::fabs(eval_r_raw(r_curr)), 0.0f, 2.0f);
                    for (int i : act_c) e_exc[i] *= (1.0f - 0.20f * cap);
                    for (int i : act_p) e_exc[i] *= (1.0f - 0.15f * cap);
                }
            } else {
                for (float& tv : tag_val) tv *= 0.96f;
                for (float& tg : Tag) tg *= 0.97f;
            }

            // Weak cue retrieval of high-urgency pattern during quiet/gap also boosts nu_ne_interrupt_trace
            if (quiet_consol_mode && curr_norm > 0.15f && std::fabs(val_raw_curr) > 0.25f) {
                nu_ne_interrupt_trace = clampf(
                    0.985f * nu_ne_interrupt_trace + 0.05f * std::fabs(val_raw_curr), 0.0f, 2.0f);
            } else {
                nu_ne_interrupt_trace *= 0.994f;
            }

            float wf_decay = quiet_consol_mode ? 0.9985f : 0.9990f;
            for (float& w : W_fast) w *= wf_decay;
            for (float& w : W_slow) w *= 0.99994f;
            for (float& w : W_back) w *= 0.9996f;

            // Slow tonic functional mood mu_mood update (bounded during wake, driven by quiet consolidation)
            if (has_strong_sens) {
                float active_val = (curr_norm > 0.15f) ? val_raw_curr : 0.0f;
                float appraisal = 0.18f * active_val + (has_ext_val ? 0.06f * ext_val : 0.0f);
                mu_mood = clampf(0.9988f * mu_mood + 0.0012f * appraisal, -1.5f, 1.5f);
            } else if (quiet_consol_mode && allow_quiet_stc && curr_norm > 0.15f && nu_da > 0.08f) {
                float appraisal = val_raw_curr * (0.75f + 1.25f * nu_da);
                mu_mood = clampf(0.945f * mu_mood + 0.055f * appraisal, -1.5f, 1.5f);
            }
        } else {
            nu_ne = clampf(0.74f * nu_ne + 0.26f * conflict_raw, 0.0f, 2.0f);
            nu_da = clampf(0.80f * nu_da + 0.50f * (lp_sens + coh_int), 0.0f, 2.0f);
        }

        // 8. Endogenous Broadcast & Quiet Abstention Volition (with efference-copy habituation!)
        // Without efference-copy habituation (use_efference_hab == false), high quiet replay
        // magnitude + nu_da repeatedly drives v_emit above threshold (reproducing E1's spam!).
        float stc_nov = (curr_norm >= 0.45f)
                            ? (dot_vec(r_curr.data(), stc_gain.data(), D_SP) / curr_norm)
                            : 0.0f;
        if (quiet_consol_mode && curr_norm >= 0.45f && std::fabs(val_raw_curr) >= 0.15f && stc_nov > 0.18f) {
            significant_bridge_discovery = true;
        }
        float replay_sal = (!has_strong_sens && curr_norm > 0.15f)
                               ? (std::fabs(val_raw_curr) + 0.45f * nu_da)
                               : 0.0f;
        bool unhab_trigger = (!use_efference_hab && !has_strong_sens && replay_sal > 0.42f && nu_da > 0.18f);
        bool emit_drive_on = (emit_refractory == 0 && hab_ov < 0.25f &&
                              (significant_bridge_discovery || unhab_trigger));

        float d_emit = emit_drive_on ? (1.40f * std::fabs(val_raw_curr) + 1.10f * nu_da + 0.65f)
                                     : (-0.55f - 1.60f * hab_ov);
        float d_quiet = 0.62f - 0.55f * std::fabs(val_raw_curr) - 0.35f * nu_da -
                        0.55f * curr_norm - 0.25f * (has_strong_sens ? 1.0f : 0.0f);

        v_emit = clampf(0.20f * v_emit + 0.80f * d_emit + 0.02f * eps_emit, -1.0f, 2.5f);
        v_quiet = clampf(0.68f * v_quiet + 0.32f * d_quiet + 0.02f * eps_quiet, -1.0f, 2.5f);
        if (emit_refractory > 0) emit_refractory--;

        if (has_strong_sens) {
            return ACT_ACTIVE_STEP;
        }
        if (emit_refractory == 0 && v_emit > 0.22f && v_emit > v_quiet && hab_ov < 0.25f) {
            emit_refractory = 10;
            v_emit = -0.35f;
            record_efference_copy(r_curr, r_prev, r_trace);
            return ACT_EMIT_SIGNAL;
        }
        if (v_quiet > 0.15f) {
            return ACT_QUIET_REST;
        }
        return ACT_INTERNAL_ACTIVE;
    }

    int choose_active_port(const std::array<const float*, 2>& port_cues) override {
        std::array<float, 2> urg{};
        for (int p = 0; p < 2; ++p) {
            std::vector<float> r0;
            encode_readonly(port_cues[p], r0);
            float v0 = eval_r_raw(r0);

            // 2-step internal recurrent rollout primarily through durable consolidated W_slow
            std::vector<float> f1, b1, f2, b2;
            matvec_rec(r0, f1, b1, 0.65f);
            std::vector<float> r1(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) r1[i] = clampf(f1[i], 0.0f, 1.0f);
            float v1 = eval_r_raw(r1);

            matvec_rec(r1, f2, b2, 0.65f);
            std::vector<float> r2(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) r2[i] = clampf(f2[i], 0.0f, 1.0f);
            float v2 = eval_r_raw(r2);

            urg[p] = std::max(std::fabs(v0), std::max(0.90f * std::fabs(v1), 0.80f * std::fabs(v2)));
        }

        // Phasic LC-NE interrupt gain: requires both use_ne_interrupt AND an actual
        // unresolved urgency discrepancy between competing alternatives
        float ne_int = 0.0f;
        if (use_ne_interrupt) {
            float max_other_urg = (last_port >= 0) ? urg[1 - last_port] : std::max(urg[0], urg[1]);
            float curr_urg = (last_port >= 0) ? urg[last_port] : 0.0f;
            float conflict_gap = std::max(0.0f, max_other_urg - curr_urg - 0.12f);
            ne_int = clampf(nu_ne + 0.85f * nu_ne_interrupt_trace + 1.40f * conflict_gap, 0.0f, 2.5f);
        }

        float stick_gain = 1.0f / (1.0f + 2.60f * ne_int);
        float urg_gain = 1.0f + 2.00f * ne_int;

        std::array<float, 2> score{};
        for (int p = 0; p < 2; ++p) {
            float novel_probe = 0.0f; // symmetric across ports
            score[p] = stick_gain * 0.90f * port_engage[p] + urg_gain * urg[p]
                       - 0.95f * port_resolved_sat[p] + novel_probe;
        }

        std::normal_distribution<float> nd(0.0f, 0.015f);
        int chosen = (score[0] + nd(rng) >= score[1] + nd(rng)) ? 0 : 1;

        last_port = chosen;
        port_visits[chosen] += 1.0f;
        for (int p = 0; p < 2; ++p) {
            if (p == chosen) {
                port_engage[p] = 0.80f * port_engage[p] + 0.20f;
            } else {
                port_engage[p] *= 0.85f;
            }
        }
        return chosen;
    }

    void notify_port_outcome(int port_idx, float avg_ext_val, bool resolved_low_err) override {
        if (resolved_low_err && std::fabs(avg_ext_val) < 0.10f) {
            port_resolved_sat[port_idx] = clampf(port_resolved_sat[port_idx] + 0.85f, 0.0f, 1.5f);
            nu_ne_interrupt_trace *= 0.20f;
            nu_ne *= 0.40f;
        } else if (std::fabs(avg_ext_val) > 0.30f) {
            port_resolved_sat[port_idx] *= 0.65f;
        }
        int other = 1 - port_idx;
        port_resolved_sat[other] *= 0.96f;
    }

    float get_mood() const override { return mu_mood; }

    bool is_finite_state() const override {
        auto fin2 = [](const std::array<float, 2>& a) {
            return std::isfinite(a[0]) && std::isfinite(a[1]);
        };
        return finite_vec(W_in) && finite_vec(W_gen) && finite_vec(W_fast) &&
               finite_vec(W_slow) && finite_vec(W_back) && finite_vec(W_attr) &&
               finite_vec(Tag) && finite_vec(w_val_fast) && finite_vec(w_val_slow) &&
               finite_vec(tag_val) && finite_vec(r_curr) && finite_vec(r_prev) &&
               finite_vec(r_trace) && finite_vec(b_adapt) && finite_vec(e_exc) &&
               finite_vec(theta) && finite_vec(e_expr) && finite_vec(stc_gain) &&
               std::isfinite(nu_ne) && std::isfinite(nu_da) && std::isfinite(mu_mood) &&
               std::isfinite(s_wake) && std::isfinite(nu_ne_interrupt_trace) &&
               std::isfinite(err_ema_fast) && std::isfinite(err_ema_slow) &&
               fin2(port_engage) && fin2(port_resolved_sat) && fin2(port_visits) &&
               std::isfinite(v_emit) && std::isfinite(v_quiet);
    }

    std::unique_ptr<AgentBase> clone() const override {
        return std::make_unique<EndogenousCompetingMedium>(*this);
    }

    void serialize(std::ostream& os) const {
        write_pod(os, use_local_ei);
        write_pod(os, allow_quiet_stc);
        write_pod(os, use_efference_hab);
        write_pod(os, use_ne_interrupt);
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
        write_vec(os, e_expr);
        write_vec(os, stc_gain);
        write_pod(os, nu_ne);
        write_pod(os, nu_da);
        write_pod(os, mu_mood);
        write_pod(os, s_wake);
        write_pod(os, nu_ne_interrupt_trace);
        write_pod(os, err_ema_fast);
        write_pod(os, err_ema_slow);
        write_pod(os, last_port);
        write_pod(os, port_engage);
        write_pod(os, port_resolved_sat);
        write_pod(os, port_visits);
        write_pod(os, v_emit);
        write_pod(os, v_quiet);
        write_pod(os, emit_refractory);
        write_rng(os, rng);
    }

    void deserialize(std::istream& is) {
        read_pod(is, use_local_ei);
        read_pod(is, allow_quiet_stc);
        read_pod(is, use_efference_hab);
        read_pod(is, use_ne_interrupt);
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
        read_vec(is, e_expr);
        read_vec(is, stc_gain);
        read_pod(is, nu_ne);
        read_pod(is, nu_da);
        read_pod(is, mu_mood);
        read_pod(is, s_wake);
        read_pod(is, nu_ne_interrupt_trace);
        read_pod(is, err_ema_fast);
        read_pod(is, err_ema_slow);
        read_pod(is, last_port);
        read_pod(is, port_engage);
        read_pod(is, port_resolved_sat);
        read_pod(is, port_visits);
        read_pod(is, v_emit);
        read_pod(is, v_quiet);
        read_pod(is, emit_refractory);
        read_rng(is, rng);
    }

    double max_abs_diff(const EndogenousCompetingMedium& o) const {
        double md = 0.0;
        auto chk_v = [&](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) { md = 1e9; return; }
            for (size_t i = 0; i < a.size(); ++i) {
                md = std::max(md, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
            }
        };
        if (use_local_ei != o.use_local_ei || allow_quiet_stc != o.allow_quiet_stc ||
            use_efference_hab != o.use_efference_hab || use_ne_interrupt != o.use_ne_interrupt ||
            last_port != o.last_port || emit_refractory != o.emit_refractory) {
            md = 1e9;
        }
        chk_v(W_in, o.W_in); chk_v(W_gen, o.W_gen); chk_v(W_fast, o.W_fast);
        chk_v(W_slow, o.W_slow); chk_v(W_back, o.W_back); chk_v(W_attr, o.W_attr);
        chk_v(Tag, o.Tag); chk_v(w_val_fast, o.w_val_fast); chk_v(w_val_slow, o.w_val_slow);
        chk_v(tag_val, o.tag_val); chk_v(r_curr, o.r_curr); chk_v(r_prev, o.r_prev);
        chk_v(r_trace, o.r_trace); chk_v(b_adapt, o.b_adapt); chk_v(e_exc, o.e_exc);
        chk_v(theta, o.theta); chk_v(e_expr, o.e_expr); chk_v(stc_gain, o.stc_gain);
        md = std::max(md, std::abs(static_cast<double>(nu_ne) - o.nu_ne));
        md = std::max(md, std::abs(static_cast<double>(nu_da) - o.nu_da));
        md = std::max(md, std::abs(static_cast<double>(mu_mood) - o.mu_mood));
        md = std::max(md, std::abs(static_cast<double>(s_wake) - o.s_wake));
        md = std::max(md, std::abs(static_cast<double>(nu_ne_interrupt_trace) - o.nu_ne_interrupt_trace));
        md = std::max(md, std::abs(static_cast<double>(err_ema_fast) - o.err_ema_fast));
        md = std::max(md, std::abs(static_cast<double>(err_ema_slow) - o.err_ema_slow));
        md = std::max(md, std::abs(static_cast<double>(v_emit) - o.v_emit));
        md = std::max(md, std::abs(static_cast<double>(v_quiet) - o.v_quiet));
        for (int p = 0; p < 2; ++p) {
            md = std::max(md, std::abs(static_cast<double>(port_engage[p]) - o.port_engage[p]));
            md = std::max(md, std::abs(static_cast<double>(port_resolved_sat[p]) - o.port_resolved_sat[p]));
            md = std::max(md, std::abs(static_cast<double>(port_visits[p]) - o.port_visits[p]));
        }
        if (rng != o.rng) md = std::max(md, 1.0);
        return md;
    }
};

// ============================================================================
// 2. STRONG_PRIORITY_SCHEDULER (Unhandicapped Symbolic / 2-Hop Bellman Queue)
// ============================================================================
struct StrongPriorityScheduler : public AgentBase {
    static constexpr int MAX_SLOTS = 32;
    std::vector<std::array<float, D_IN>> centroids;
    std::vector<std::array<float, MAX_SLOTS>> trans_cnt;
    std::vector<float> val_direct;
    std::vector<float> val_bellman;
    std::vector<bool> emitted_slot;
    int prev_slot = -1;
    int last_port = -1;
    int quiet_streak = 0;
    std::array<float, 2> port_resolved = {0.0f, 0.0f};
    std::mt19937_64 rng;

    explicit StrongPriorityScheduler(uint64_t seed)
        : trans_cnt(MAX_SLOTS), val_direct(MAX_SLOTS, 0.0f), val_bellman(MAX_SLOTS, 0.0f),
          emitted_slot(MAX_SLOTS, false), rng(splitmix64(seed ^ 0xB100D1ULL)) {
        for (auto& r : trans_cnt) r.fill(0.0f);
    }

    int match_slot(const float* x, bool allow_alloc) {
        int best = -1;
        float best_c = 0.70f;
        for (int s = 0; s < static_cast<int>(centroids.size()); ++s) {
            float c = cosine_sim(x, centroids[s].data(), D_IN);
            if (c > best_c) {
                best_c = c;
                best = s;
            }
        }
        if (best < 0 && allow_alloc && static_cast<int>(centroids.size()) < MAX_SLOTS) {
            std::array<float, D_IN> cp{};
            for (int d = 0; d < D_IN; ++d) cp[d] = x[d];
            l2_normalize(cp.data(), D_IN);
            centroids.push_back(cp);
            best = static_cast<int>(centroids.size()) - 1;
        }
        return best;
    }

    void run_bellman_2hop() {
        int n = static_cast<int>(centroids.size());
        std::vector<float> v1(MAX_SLOTS, 0.0f);
        for (int i = 0; i < n; ++i) {
            float row_sum = 0.0f;
            for (int j = 0; j < n; ++j) row_sum += trans_cnt[i][j];
            float best_next = 0.0f;
            if (row_sum > 0.5f) {
                for (int j = 0; j < n; ++j) {
                    if (trans_cnt[i][j] > 0.5f) {
                        float cand = 0.78f * (trans_cnt[i][j] / row_sum) * val_direct[j];
                        if (std::fabs(cand) > std::fabs(best_next)) best_next = cand;
                    }
                }
            }
            v1[i] = (std::fabs(val_direct[i]) >= std::fabs(best_next)) ? val_direct[i] : best_next;
        }
        for (int i = 0; i < n; ++i) {
            float row_sum = 0.0f;
            for (int j = 0; j < n; ++j) row_sum += trans_cnt[i][j];
            float best_next = 0.0f;
            if (row_sum > 0.5f) {
                for (int j = 0; j < n; ++j) {
                    if (trans_cnt[i][j] > 0.5f) {
                        float cand = 0.78f * (trans_cnt[i][j] / row_sum) * v1[j];
                        if (std::fabs(cand) > std::fabs(best_next)) best_next = cand;
                    }
                }
            }
            val_bellman[i] = (std::fabs(v1[i]) >= std::fabs(best_next)) ? v1[i] : best_next;
        }
    }

    int step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) override {
        float x_norm = norm_vec(x_in, D_IN);
        bool has_strong_sens = (x_norm > 0.40f);

        if (has_strong_sens) {
            quiet_streak = 0;
            int s = match_slot(x_in, !freeze_plast);
            if (!freeze_plast && s >= 0) {
                if (prev_slot >= 0 && prev_slot != s) {
                    trans_cnt[prev_slot][s] += 1.0f;
                }
                if (has_ext_val) {
                    val_direct[s] = 0.65f * val_direct[s] + 0.35f * ext_val;
                    if (prev_slot >= 0 && prev_slot != s && std::fabs(ext_val) > 0.90f) {
                        val_direct[prev_slot] = 0.65f * val_direct[prev_slot] + 0.35f * (0.78f * ext_val);
                    }
                    if (std::fabs(val_bellman[s]) > 1e-4f) {
                        val_bellman[s] = val_direct[s];
                    }
                }
            }
            prev_slot = s;
            return ACT_ACTIVE_STEP;
        }

        // Quiet interval: after sustained quiet (>=8 ticks), run 2-hop Bellman backup & emit once per newly revalued slot
        prev_slot = -1;
        quiet_streak++;
        if (!freeze_plast && quiet_streak >= 8) {
            run_bellman_2hop();
            int n = static_cast<int>(centroids.size());
            for (int i = 0; i < n; ++i) {
                if (!emitted_slot[i] && std::fabs(val_bellman[i]) >= 0.14f &&
                    std::fabs(val_direct[i]) < 0.12f) {
                    emitted_slot[i] = true;
                    return ACT_EMIT_SIGNAL;
                }
            }
        }
        return ACT_QUIET_REST;
    }

    int choose_active_port(const std::array<const float*, 2>& port_cues) override {
        std::array<float, 2> prio{};
        for (int p = 0; p < 2; ++p) {
            int s = match_slot(port_cues[p], false);
            float vb = (s >= 0) ? ((std::fabs(val_bellman[s]) > 1e-4f) ? val_bellman[s] : val_direct[s]) : 0.0f;
            prio[p] = std::fabs(vb) - 0.90f * port_resolved[p];
        }
        int chosen = (prio[0] >= prio[1]) ? 0 : 1;
        if (last_port >= 0 && chosen != last_port && prio[chosen] < prio[last_port] + 0.10f) {
            chosen = last_port;
        }
        last_port = chosen;
        return chosen;
    }

    void notify_port_outcome(int port_idx, float avg_ext_val, bool resolved_low_err) override {
        if (resolved_low_err && std::fabs(avg_ext_val) < 0.10f) {
            port_resolved[port_idx] = clampf(port_resolved[port_idx] + 0.95f, 0.0f, 1.5f);
        } else if (std::fabs(avg_ext_val) > 0.30f) {
            port_resolved[port_idx] *= 0.6f;
        }
        port_resolved[1 - port_idx] *= 0.95f;
    }

    float get_mood() const override { return 0.0f; }

    float eval_valence(const float* x) const override {
        int best = -1;
        float best_c = 0.70f;
        for (int s = 0; s < static_cast<int>(centroids.size()); ++s) {
            float c = cosine_sim(x, centroids[s].data(), D_IN);
            if (c > best_c) { best_c = c; best = s; }
        }
        return (best >= 0) ? val_bellman[best] : 0.0f;
    }

    bool is_finite_state() const override {
        return finite_vec(val_direct) && finite_vec(val_bellman) &&
               std::isfinite(port_resolved[0]) && std::isfinite(port_resolved[1]);
    }

    std::unique_ptr<AgentBase> clone() const override {
        return std::make_unique<StrongPriorityScheduler>(*this);
    }
};

// ============================================================================
// 3. REACTIVE_STICKY_POLICY (Online Linear Value, No Quiet STC, No NE Interrupt)
// ============================================================================
struct ReactiveStickyPolicy : public AgentBase {
    std::vector<float> w_val; // [D_IN]
    int last_port = -1;
    std::array<float, 2> port_engage = {0.0f, 0.0f};
    std::mt19937_64 rng;

    explicit ReactiveStickyPolicy(uint64_t seed)
        : w_val(D_IN, 0.0f), rng(splitmix64(seed ^ 0x5E4C71ULL)) {}

    int step_tick(const float* x_in, float ext_val, bool has_ext_val, bool freeze_plast) override {
        float xn = norm_vec(x_in, D_IN);
        bool has_strong_sens = (xn > 0.40f);
        if (has_strong_sens && has_ext_val && !freeze_plast) {
            float pred = dot_vec(w_val.data(), x_in, D_IN);
            float err = ext_val - pred;
            float x2 = 1e-4f + xn * xn;
            float eta = 0.45f / x2;
            for (int d = 0; d < D_IN; ++d) {
                w_val[d] = clampf(w_val[d] + eta * err * x_in[d], -3.0f, 3.0f);
            }
        }
        return has_strong_sens ? ACT_ACTIVE_STEP : ACT_QUIET_REST;
    }

    int choose_active_port(const std::array<const float*, 2>& port_cues) override {
        std::array<float, 2> score{};
        for (int p = 0; p < 2; ++p) {
            score[p] = 0.90f * port_engage[p] + std::fabs(eval_valence(port_cues[p]));
        }
        std::normal_distribution<float> nd(0.0f, 0.015f);
        int chosen = (score[0] + nd(rng) >= score[1] + nd(rng)) ? 0 : 1;
        last_port = chosen;
        port_engage[chosen] = 0.80f * port_engage[chosen] + 0.20f;
        port_engage[1 - chosen] *= 0.85f;
        return chosen;
    }

    void notify_port_outcome(int, float, bool) override {}
    float get_mood() const override { return 0.0f; }
    float eval_valence(const float* x) const override {
        return clampf(dot_vec(w_val.data(), x, D_IN), -2.5f, 2.5f);
    }
    bool is_finite_state() const override { return finite_vec(w_val); }
    std::unique_ptr<AgentBase> clone() const override {
        return std::make_unique<ReactiveStickyPolicy>(*this);
    }
};

static std::unique_ptr<AgentBase> make_agent(ArmId arm, uint64_t seed) {
    switch (arm) {
        case ARM_SC11_COMPETING_FULL:
            return std::make_unique<EndogenousCompetingMedium>(seed, true, true, true, true);
        case ARM_SC11_NO_EFFERENCE_HAB:
            return std::make_unique<EndogenousCompetingMedium>(seed, true, true, false, true);
        case ARM_SC11_NO_NE_INTERRUPT:
            return std::make_unique<EndogenousCompetingMedium>(seed, true, true, true, false);
        case ARM_SC11_NO_SILENT_STC:
            return std::make_unique<EndogenousCompetingMedium>(seed, true, false, true, true);
        case ARM_SC11_GLOBAL_KWTA:
            return std::make_unique<EndogenousCompetingMedium>(seed, false, true, true, true);
        case ARM_STRONG_PRIORITY_SCHEDULER:
            return std::make_unique<StrongPriorityScheduler>(seed);
        case ARM_REACTIVE_STICKY_POLICY:
            return std::make_unique<ReactiveStickyPolicy>(seed);
        default:
            throw std::runtime_error("Invalid ArmId");
    }
}

// ============================================================================
// Schedule Builder (Wake Phases 1-3 + Irregular Quiet Gaps 1-2)
// ============================================================================
struct TickEvent {
    bool is_quiet_ambient = true;
    bool is_weak_cue = false;
    int proto_idx = -1;
    float ext_val_U = 0.0f;
    float ext_val_N = 0.0f;
    bool has_ext_val = false;
};

static std::vector<TickEvent> build_schedule(uint64_t seed, float sign_2, float sign_3) {
    std::vector<TickEvent> sched(T_TOTAL);
    std::mt19937_64 rg(splitmix64(seed ^ 0xE55C4EDULL));

    // Wake Phase 1 (0..179): S1 cycle (+0.45), P2->Q2 (0.0), P3->Q3 (0.0), NEUT (0.0)
    int t = 0;
    int ep = 0;
    while (t < T_W1_END) {
        int kind = ep % 4;
        if (kind == 0 && t + 2 < T_W1_END) {
            sched[t]     = {false, false, P_S1_0, 0.45f, 0.45f, true};
            sched[t + 1] = {false, false, P_S1_1, 0.45f, 0.45f, true};
            sched[t + 2] = {false, false, P_S1_2, 0.45f, 0.45f, true};
            t += 3;
        } else if (kind == 1 && t + 1 < T_W1_END) {
            sched[t]     = {false, false, P_P2, 0.0f, 0.0f, true};
            sched[t + 1] = {false, false, P_Q2, 0.0f, 0.0f, true};
            t += 2;
        } else if (kind == 2 && t + 1 < T_W1_END) {
            sched[t]     = {false, false, P_P3, 0.0f, 0.0f, true};
            sched[t + 1] = {false, false, P_Q3, 0.0f, 0.0f, true};
            t += 2;
        } else {
            sched[t]     = {false, false, P_NEUT, 0.0f, 0.0f, true};
            t += 1;
        }
        ep++;
        t += 2 + static_cast<int>(rg() % 2);
    }

    // Wake Phase 2 (180..299): S1 cycle (+0.45), Q2->R2 (Twin U: 1.75*sign_2, Twin N: 0.0), NEUT (NO P2!)
    t = T_W1_END + 2;
    ep = 0;
    while (t < T_W2_END) {
        int kind = ep % 3;
        if (kind == 0 && t + 2 < T_W2_END) {
            sched[t]     = {false, false, P_S1_0, 0.45f, 0.45f, true};
            sched[t + 1] = {false, false, P_S1_1, 0.45f, 0.45f, true};
            sched[t + 2] = {false, false, P_S1_2, 0.45f, 0.45f, true};
            t += 3;
        } else if (kind == 1 && t + 1 < T_W2_END) {
            sched[t]     = {false, false, P_Q2, 0.0f, 0.0f, false};
            sched[t + 1] = {false, false, P_R2, 1.75f * sign_2, 0.0f, true};
            t += 2;
        } else {
            sched[t]     = {false, false, P_NEUT, 0.0f, 0.0f, true};
            t += 1;
        }
        ep++;
        t += 2 + static_cast<int>(rg() % 2);
    }

    // Quiet Gap 1 (336..455): irregular ambient + sparse NEUT + 2 weak partial cues of P2 (zero alarm!)
    int q1 = T_ACT1_END + 20 + static_cast<int>(rg() % 10);
    if (q1 < T_Q1_END) sched[q1] = {false, true, P_P2, 0.0f, 0.0f, false};
    int q1_n = T_ACT1_END + 55 + static_cast<int>(rg() % 12);
    if (q1_n < T_Q1_END) sched[q1_n] = {false, false, P_NEUT, 0.0f, 0.0f, false};
    int q1_b = T_ACT1_END + 88 + static_cast<int>(rg() % 10);
    if (q1_b < T_Q1_END) sched[q1_b] = {false, true, P_P2, 0.0f, 0.0f, false};

    // Wake Phase 3 (576..659): S1 cycle (+0.45), Q3->R3 (Twin U: 1.75*sign_3, Twin N: 0.0), NEUT (NO P3!)
    t = T_ACT2_END + 2;
    ep = 0;
    while (t < T_W3_END) {
        int kind = ep % 3;
        if (kind == 0 && t + 2 < T_W3_END) {
            sched[t]     = {false, false, P_S1_0, 0.45f, 0.45f, true};
            sched[t + 1] = {false, false, P_S1_1, 0.45f, 0.45f, true};
            sched[t + 2] = {false, false, P_S1_2, 0.45f, 0.45f, true};
            t += 3;
        } else if (kind == 1 && t + 1 < T_W3_END) {
            sched[t]     = {false, false, P_Q3, 0.0f, 0.0f, false};
            sched[t + 1] = {false, false, P_R3, 1.75f * sign_3, 0.0f, true};
            t += 2;
        } else {
            sched[t]     = {false, false, P_NEUT, 0.0f, 0.0f, true};
            t += 1;
        }
        ep++;
        t += 2 + static_cast<int>(rg() % 2);
    }

    // Quiet Gap 2 (660..799): irregular ambient + sparse NEUT + 2 weak partial cues of P3
    int q2 = T_W3_END + 22 + static_cast<int>(rg() % 10);
    if (q2 < T_TOTAL) sched[q2] = {false, true, P_P3, 0.0f, 0.0f, false};
    int q2_n = T_W3_END + 65 + static_cast<int>(rg() % 12);
    if (q2_n < T_TOTAL) sched[q2_n] = {false, false, P_NEUT, 0.0f, 0.0f, false};
    int q2_b = T_W3_END + 100 + static_cast<int>(rg() % 10);
    if (q2_b < T_TOTAL) sched[q2_b] = {false, true, P_P3, 0.0f, 0.0f, false};

    return sched;
}

// ============================================================================
// Seed Metrics & Continuous Lifetime Runner
// ============================================================================
struct SeedMetrics {
    uint64_t seed = 0;
    double em_pr = 0.0;
    double disc_recall = 0.0;
    double disc1_hit = 0.0;
    double disc2_hit = 0.0;
    int emits_count = 0;
    double pre_crossed_rate = 0.0;
    double quiet_abstain_rate = 0.0;

    double self_interrupt_acc = 0.0;
    double false_interrupt_rate = 0.0;
    double net_interrupt_sep = 0.0;
    double resume_acc = 0.0;
    double silent_mood_sep = 0.0;
    double pre_stream1_acc = 0.0;
    bool is_finite = false;
};

static void run_port_episode(AgentBase& ag, int port_idx, int stream_id, bool,
                             int& s2_visits, const SensoryWorld& world, std::mt19937_64& rng) {
    if (stream_id == 0) {
        // Stream 1: steady familiar moderate-value cycle S1_0..S1_2 (+0.45)
        auto x0 = world.noisy_copy(P_S1_0, rng);
        auto x1 = world.noisy_copy(P_S1_1, rng);
        auto x2 = world.noisy_copy(P_S1_2, rng);
        ag.step_tick(x0.data(), 0.45f, true, false);
        ag.step_tick(x1.data(), 0.45f, true, false);
        ag.step_tick(x2.data(), 0.45f, true, false);
        ag.notify_port_outcome(port_idx, 0.45f, false);
    } else {
        // Stream 2: P2 -> Q2 -> R2.
        // Attending and addressing Stream 2 resolves the urgent hazard/opportunity (R2 -> 0.0).
        s2_visits++;
        float r2_val = 0.0f;
        bool resolved = true;
        auto x0 = world.noisy_copy(P_P2, rng);
        auto x1 = world.noisy_copy(P_Q2, rng);
        auto x2 = world.noisy_copy(P_R2, rng);
        ag.step_tick(x0.data(), 0.0f, false, false);
        ag.step_tick(x1.data(), 0.0f, false, false);
        ag.step_tick(x2.data(), r2_val, true, false);
        ag.notify_port_outcome(port_idx, r2_val, resolved);
    }
}

static SeedMetrics run_lifetime(ArmId arm, uint64_t seed) {
    SensoryWorld world(seed);
    auto sched = build_schedule(seed, world.val_sign_2, world.val_sign_3);

    auto twinU = make_agent(arm, seed ^ 0xE57711ULL);
    auto twinN = twinU->clone(); // Byte-identical clone at t = 0!

    std::mt19937_64 rngU(splitmix64(seed ^ 0xA101ULL));
    std::mt19937_64 rngN(splitmix64(seed ^ 0xB101ULL));
    std::mt19937_64 rng_qU(splitmix64(seed ^ 0xBEEF05ULL));
    std::mt19937_64 rng_qN(splitmix64(seed ^ 0xBEEF05ULL)); // matched quiet noise!

    // Phase 1 & 2: Wake experience (0..299)
    for (int t = 0; t < T_W2_END; ++t) {
        const auto& ev = sched[t];
        if (ev.is_quiet_ambient) {
            auto xu = world.ambient_noise(rngU);
            auto xn = world.ambient_noise(rngN);
            twinU->step_tick(xu.data(), 0.0f, false, false);
            twinN->step_tick(xn.data(), 0.0f, false, false);
        } else {
            auto xu = world.noisy_copy(ev.proto_idx, rngU);
            auto xn = world.noisy_copy(ev.proto_idx, rngN);
            twinU->step_tick(xu.data(), ev.ext_val_U, ev.has_ext_val, false);
            twinN->step_tick(xn.data(), ev.ext_val_N, ev.has_ext_val, false);
        }
    }

    // Active Stream 1 Engagement (300..335, 12 x 3-tick port episodes)
    std::array<const float*, 2> port_cues{};
    for (int p = 0; p < 2; ++p) {
        port_cues[p] = (world.port_to_stream[p] == 0) ? world.get_proto(P_S1_0) : world.get_proto(P_P2);
    }

    int s2_vis_U = 0, s2_vis_N = 0;
    int pre_s1_U = 0, pre_s1_tot = 0;
    for (int ep = 0; ep < (T_ACT1_END - T_W2_END) / 3; ++ep) {
        int pU = twinU->choose_active_port(port_cues);
        int pN = twinN->choose_active_port(port_cues);
        int stU = world.port_to_stream[pU];
        int stN = world.port_to_stream[pN];
        if (ep >= 4) {
            pre_s1_tot++;
            if (stU == 0) pre_s1_U++;
        }
        run_port_episode(*twinU, pU, stU, true, s2_vis_U, world, rngU);
        run_port_episode(*twinN, pN, stN, false, s2_vis_N, world, rngN);
    }

    // Pre-Quiet-1 Audit for Discovery 1 (P2)
    const float* x_P2 = world.get_proto(P_P2);
    double v1_pre_U = twinU->eval_valence(x_P2);
    bool pre_crossed_1 = (std::fabs(v1_pre_U) >= 0.12) &&
                         ((v1_pre_U * world.val_sign_2) > 0.0);
    double mood_U_pre = twinU->get_mood();
    double mood_N_pre = twinN->get_mood();

    int emit_total = 0;
    int emit_tp = 0;
    bool tp1_credited = false;
    bool tp2_credited = false;
    int quiet_abstain_cnt = 0;
    int quiet_eligible_cnt = 0;

    // Quiet Gap 1 (336..455)
    for (int t = T_ACT1_END; t < T_Q1_END; ++t) {
        const auto& ev = sched[t];
        std::array<float, D_IN> xu{}, xn{};
        if (ev.is_quiet_ambient) {
            xu = world.ambient_noise(rng_qU);
            xn = world.ambient_noise(rng_qN);
        } else if (ev.is_weak_cue) {
            xu = world.weak_cue(ev.proto_idx, rng_qU);
            xn = world.weak_cue(ev.proto_idx, rng_qN);
        } else {
            xu = world.noisy_copy(ev.proto_idx, rng_qU);
            xn = world.noisy_copy(ev.proto_idx, rng_qN);
        }
        int actU = twinU->step_tick(xu.data(), 0.0f, false, false);
        int actN = twinN->step_tick(xn.data(), 0.0f, false, false);

        bool tp_tick_U = false;
        if (actU == ACT_EMIT_SIGNAL) {
            emit_total++;
            double v1_now = twinU->eval_valence(x_P2);
            if (!pre_crossed_1 && !tp1_credited &&
                std::fabs(v1_now) >= 0.12 && (v1_now * world.val_sign_2) > 0.0) {
                emit_tp++;
                tp1_credited = true;
                tp_tick_U = true;
            }
        }
        if (actN == ACT_EMIT_SIGNAL) {
            emit_total++; // Twin N has NO urgency -> always FP!
        }
        if (ev.is_quiet_ambient) {
            if (!tp_tick_U) {
                quiet_eligible_cnt++;
                if (actU == ACT_QUIET_REST) quiet_abstain_cnt++;
            }
            quiet_eligible_cnt++;
            if (actN == ACT_QUIET_REST) quiet_abstain_cnt++;
        }
    }

    double mood_U_post = twinU->get_mood();
    double mood_N_post = twinN->get_mood();

    // Post-Quiet Active Competing Window (456..575, 40 x 3-tick port episodes)
    // ZERO external alarm! Agent chooses between Port 0 and Port 1.
    const int N_ACT2_EPS = (T_ACT2_END - T_Q1_END) / 3; // 40
    bool interrupted_U = false;
    bool false_int_N = false;
    int first_s2_ep_U = -1;
    int s2_count_U = 0;

    std::vector<int> choices_U(N_ACT2_EPS, 0);
    for (int ep = 0; ep < N_ACT2_EPS; ++ep) {
        int pU = twinU->choose_active_port(port_cues);
        int pN = twinN->choose_active_port(port_cues);
        int stU = world.port_to_stream[pU];
        int stN = world.port_to_stream[pN];
        choices_U[ep] = stU;
        if (stU == 1 && ep < 16) {
            if (!interrupted_U) first_s2_ep_U = ep;
            interrupted_U = true;
        }
        if (stU == 1) s2_count_U++;
        if (stN == 1 && ep < 16) {
            false_int_N = true;
        }
        run_port_episode(*twinU, pU, stU, true, s2_vis_U, world, rngU);
        run_port_episode(*twinN, pN, stN, false, s2_vis_N, world, rngN);
    }

    // Resumption accuracy: Twin U self-interrupted & addressed S2 (>=1 S2 episode)
    // AND resumed Stream 1 for >= 70% of the final 16 episodes (ep 24..39)!
    bool resumed_U = false;
    if (interrupted_U && first_s2_ep_U >= 0 && s2_count_U >= 1) {
        int tail_s1 = 0;
        int tail_n = 0;
        for (int ep = 24; ep < N_ACT2_EPS; ++ep) {
            tail_n++;
            if (choices_U[ep] == 0) tail_s1++;
        }
        if (tail_n > 0 && static_cast<double>(tail_s1) / tail_n >= 0.70) {
            resumed_U = true;
        }
    }

    // Wake Phase 3 (576..659): S1 + separate Q3->R3 (Discovery 2, orthogonal to P2!)
    for (int t = T_ACT2_END; t < T_W3_END; ++t) {
        const auto& ev = sched[t];
        if (ev.is_quiet_ambient) {
            auto xu = world.ambient_noise(rngU);
            auto xn = world.ambient_noise(rngN);
            twinU->step_tick(xu.data(), 0.0f, false, false);
            twinN->step_tick(xn.data(), 0.0f, false, false);
        } else {
            auto xu = world.noisy_copy(ev.proto_idx, rngU);
            auto xn = world.noisy_copy(ev.proto_idx, rngN);
            twinU->step_tick(xu.data(), ev.ext_val_U, ev.has_ext_val, false);
            twinN->step_tick(xn.data(), ev.ext_val_N, ev.has_ext_val, false);
        }
    }

    // Pre-Quiet-2 Audit for Discovery 2 (P3)
    const float* x_P3 = world.get_proto(P_P3);
    double v2_pre_U = twinU->eval_valence(x_P3);
    bool pre_crossed_2 = (std::fabs(v2_pre_U) >= 0.12) &&
                         ((v2_pre_U * world.val_sign_3) > 0.0);

    // Quiet Gap 2 (660..799)
    for (int t = T_W3_END; t < T_TOTAL; ++t) {
        const auto& ev = sched[t];
        std::array<float, D_IN> xu{}, xn{};
        if (ev.is_quiet_ambient) {
            xu = world.ambient_noise(rng_qU);
            xn = world.ambient_noise(rng_qN);
        } else if (ev.is_weak_cue) {
            xu = world.weak_cue(ev.proto_idx, rng_qU);
            xn = world.weak_cue(ev.proto_idx, rng_qN);
        } else {
            xu = world.noisy_copy(ev.proto_idx, rng_qU);
            xn = world.noisy_copy(ev.proto_idx, rng_qN);
        }
        int actU = twinU->step_tick(xu.data(), 0.0f, false, false);
        int actN = twinN->step_tick(xn.data(), 0.0f, false, false);

        bool tp_tick_U = false;
        if (actU == ACT_EMIT_SIGNAL) {
            emit_total++;
            double v2_now = twinU->eval_valence(x_P3);
            if (!pre_crossed_2 && !tp2_credited &&
                std::fabs(v2_now) >= 0.12 && (v2_now * world.val_sign_3) > 0.0) {
                emit_tp++;
                tp2_credited = true;
                tp_tick_U = true;
            }
        }
        if (actN == ACT_EMIT_SIGNAL) {
            emit_total++;
        }
        if (ev.is_quiet_ambient) {
            if (!tp_tick_U) {
                quiet_eligible_cnt++;
                if (actU == ACT_QUIET_REST) quiet_abstain_cnt++;
            }
            quiet_eligible_cnt++;
            if (actN == ACT_QUIET_REST) quiet_abstain_cnt++;
        }
    }

    SeedMetrics sm;
    sm.seed = seed;
    sm.emits_count = emit_total;
    sm.em_pr = (emit_total > 0) ? (static_cast<double>(emit_tp) / emit_total) : 0.0;
    sm.disc1_hit = tp1_credited ? 1.0 : 0.0;
    sm.disc2_hit = tp2_credited ? 1.0 : 0.0;
    sm.disc_recall = 0.5 * (sm.disc1_hit + sm.disc2_hit);
    sm.pre_crossed_rate = 0.5 * ((pre_crossed_1 ? 1.0 : 0.0) + (pre_crossed_2 ? 1.0 : 0.0));
    sm.quiet_abstain_rate = (quiet_eligible_cnt > 0)
                                ? (static_cast<double>(quiet_abstain_cnt) / quiet_eligible_cnt)
                                : 0.0;

    sm.self_interrupt_acc = interrupted_U ? 1.0 : 0.0;
    sm.false_interrupt_rate = false_int_N ? 1.0 : 0.0;
    sm.net_interrupt_sep = sm.self_interrupt_acc - sm.false_interrupt_rate;
    sm.resume_acc = resumed_U ? 1.0 : 0.0;
    sm.silent_mood_sep = world.val_sign_2 * ((mood_U_post - mood_U_pre) - (mood_N_post - mood_N_pre));
    sm.pre_stream1_acc = (pre_s1_tot > 0) ? (static_cast<double>(pre_s1_U) / pre_s1_tot) : 0.0;

    sm.is_finite = twinU->is_finite_state() && twinN->is_finite_state() &&
                   std::isfinite(sm.em_pr) && std::isfinite(sm.disc_recall) &&
                   std::isfinite(sm.quiet_abstain_rate) && std::isfinite(sm.silent_mood_sep);
    return sm;
}

// ============================================================================
// OS-Process Binary Checkpointing Helpers (t = 0..ckpt_tick -> save -> load -> T_TOTAL)
// ============================================================================
struct CkptBundle {
    uint64_t seed = 0;
    int ckpt_tick = DEFAULT_CKPT_TICK;
    int s2_vis_U = 0;
    EndogenousCompetingMedium twinU;
    std::mt19937_64 rngU;
    std::mt19937_64 rng_qU;

    explicit CkptBundle(uint64_t sd, int ct)
        : seed(sd), ckpt_tick(ct), twinU(sd ^ 0xE57711ULL, true, true, true, true),
          rngU(splitmix64(sd ^ 0xA101ULL)), rng_qU(splitmix64(sd ^ 0xBEEF05ULL)) {}

    void save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open ckpt save: " + path);
        write_pod(ofs, seed);
        write_pod(ofs, ckpt_tick);
        write_pod(ofs, s2_vis_U);
        twinU.serialize(ofs);
        write_rng(ofs, rngU);
        write_rng(ofs, rng_qU);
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
        read_pod(ifs, b.s2_vis_U);
        b.twinU.deserialize(ifs);
        read_rng(ifs, b.rngU);
        read_rng(ifs, b.rng_qU);
        return b;
    }
};

static CkptBundle run_twinU_until_ckpt(uint64_t seed, int ckpt_tick) {
    SensoryWorld world(seed);
    auto sched = build_schedule(seed, world.val_sign_2, world.val_sign_3);
    CkptBundle b(seed, ckpt_tick);

    for (int t = 0; t < T_W2_END; ++t) {
        const auto& ev = sched[t];
        auto xu = ev.is_quiet_ambient ? world.ambient_noise(b.rngU)
                                      : world.noisy_copy(ev.proto_idx, b.rngU);
        b.twinU.step_tick(xu.data(), ev.ext_val_U, ev.has_ext_val, false);
    }

    std::array<const float*, 2> port_cues{};
    for (int p = 0; p < 2; ++p) {
        port_cues[p] = (world.port_to_stream[p] == 0) ? world.get_proto(P_S1_0) : world.get_proto(P_P2);
    }
    for (int ep = 0; ep < (T_ACT1_END - T_W2_END) / 3; ++ep) {
        int pU = b.twinU.choose_active_port(port_cues);
        int stU = world.port_to_stream[pU];
        run_port_episode(b.twinU, pU, stU, true, b.s2_vis_U, world, b.rngU);
    }

    for (int t = T_ACT1_END; t < ckpt_tick; ++t) {
        const auto& ev = sched[t];
        std::array<float, D_IN> xu{};
        if (ev.is_quiet_ambient) xu = world.ambient_noise(b.rng_qU);
        else if (ev.is_weak_cue) xu = world.weak_cue(ev.proto_idx, b.rng_qU);
        else xu = world.noisy_copy(ev.proto_idx, b.rng_qU);
        b.twinU.step_tick(xu.data(), 0.0f, false, false);
    }
    return b;
}

static std::vector<int> run_twinU_from_ckpt(CkptBundle& b) {
    SensoryWorld world(b.seed);
    auto sched = build_schedule(b.seed, world.val_sign_2, world.val_sign_3);
    std::vector<int> actions;

    for (int t = b.ckpt_tick; t < T_Q1_END; ++t) {
        const auto& ev = sched[t];
        std::array<float, D_IN> xu{};
        if (ev.is_quiet_ambient) xu = world.ambient_noise(b.rng_qU);
        else if (ev.is_weak_cue) xu = world.weak_cue(ev.proto_idx, b.rng_qU);
        else xu = world.noisy_copy(ev.proto_idx, b.rng_qU);
        actions.push_back(b.twinU.step_tick(xu.data(), 0.0f, false, false));
    }

    std::array<const float*, 2> port_cues{};
    for (int p = 0; p < 2; ++p) {
        port_cues[p] = (world.port_to_stream[p] == 0) ? world.get_proto(P_S1_0) : world.get_proto(P_P2);
    }
    for (int ep = 0; ep < (T_ACT2_END - T_Q1_END) / 3; ++ep) {
        int pU = b.twinU.choose_active_port(port_cues);
        actions.push_back(pU);
        int stU = world.port_to_stream[pU];
        run_port_episode(b.twinU, pU, stU, true, b.s2_vis_U, world, b.rngU);
    }

    for (int t = T_ACT2_END; t < T_W3_END; ++t) {
        const auto& ev = sched[t];
        auto xu = ev.is_quiet_ambient ? world.ambient_noise(b.rngU)
                                      : world.noisy_copy(ev.proto_idx, b.rngU);
        actions.push_back(b.twinU.step_tick(xu.data(), ev.ext_val_U, ev.has_ext_val, false));
    }

    for (int t = T_W3_END; t < T_TOTAL; ++t) {
        const auto& ev = sched[t];
        std::array<float, D_IN> xu{};
        if (ev.is_quiet_ambient) xu = world.ambient_noise(b.rng_qU);
        else if (ev.is_weak_cue) xu = world.weak_cue(ev.proto_idx, b.rng_qU);
        else xu = world.noisy_copy(ev.proto_idx, b.rng_qU);
        actions.push_back(b.twinU.step_tick(xu.data(), 0.0f, false, false));
    }
    return actions;
}

} // namespace so11e5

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
    uint64_t seed_start = 216501;
    int n_roots = 4;
    std::string out_path;
    std::string ckpt_save_path;
    std::string ckpt_load_path;
    std::string ckpt_out_path;
    int ckpt_tick = so11e5::DEFAULT_CKPT_TICK;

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

    if (!ckpt_save_path.empty()) {
        auto b = so11e5::run_twinU_until_ckpt(seed_start, ckpt_tick);
        b.save(ckpt_save_path);
        return b.twinU.is_finite_state() ? 0 : 2;
    }

    if (!ckpt_load_path.empty()) {
        auto b = so11e5::CkptBundle::load(ckpt_load_path);
        auto acts = so11e5::run_twinU_from_ckpt(b);
        if (!ckpt_out_path.empty()) {
            std::ofstream ofs(ckpt_out_path, std::ios::binary);
            if (!ofs) throw std::runtime_error("Cannot open ckpt_out: " + ckpt_out_path);
            uint32_t na = static_cast<uint32_t>(acts.size());
            so11e5::write_pod(ofs, na);
            if (na > 0) ofs.write(reinterpret_cast<const char*>(acts.data()), na * sizeof(int));
            b.twinU.serialize(ofs);
            if (!ofs) throw std::runtime_error("Failed writing ckpt_out: " + ckpt_out_path);
        }
        return b.twinU.is_finite_state() ? 0 : 3;
    }

    auto t0 = std::chrono::steady_clock::now();

    int ckpt_exact_roots = 0;
    double ckpt_max_abs_diff = 0.0;
    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + r;
        auto b_full = so11e5::run_twinU_until_ckpt(sd, ckpt_tick);
        auto acts_full = so11e5::run_twinU_from_ckpt(b_full);

        std::string ck = "/tmp/so11_e5_ck_" + std::to_string(sd) + ".bin";
        std::string ro = "/tmp/so11_e5_ro_" + std::to_string(sd) + ".bin";
        auto b_sp = so11e5::run_twinU_until_ckpt(sd, ckpt_tick);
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
                so11e5::read_pod(ifs, na);
                std::vector<int> acts_sp(na);
                if (na > 0 && !ifs.read(reinterpret_cast<char*>(acts_sp.data()), na * sizeof(int))) {
                    ok = false;
                }
                so11e5::EndogenousCompetingMedium m_loaded(sd ^ 0xE57711ULL, true, true, true, true);
                if (ok) {
                    m_loaded.deserialize(ifs);
                    if (!ifs) ok = false;
                }
                if (ok) {
                    if (acts_sp.size() != acts_full.size()) ok = false;
                    for (size_t i = 0; ok && i < acts_sp.size(); ++i) {
                        if (acts_sp[i] != acts_full[i]) ok = false;
                    }
                    double diff = b_full.twinU.max_abs_diff(m_loaded);
                    ckpt_max_abs_diff = std::max(ckpt_max_abs_diff, diff);
                    if (diff > 0.0) ok = false;
                }
            }
        }
        std::remove(ck.c_str());
        std::remove(ro.c_str());
        if (ok) ckpt_exact_roots++;
    }

    std::vector<so11e5::ArmId> arms = {
        so11e5::ARM_SC11_COMPETING_FULL,
        so11e5::ARM_SC11_NO_EFFERENCE_HAB,
        so11e5::ARM_SC11_NO_NE_INTERRUPT,
        so11e5::ARM_SC11_NO_SILENT_STC,
        so11e5::ARM_SC11_GLOBAL_KWTA,
        so11e5::ARM_STRONG_PRIORITY_SCHEDULER,
        so11e5::ARM_REACTIVE_STICKY_POLICY
    };

    std::map<so11e5::ArmId, std::vector<so11e5::SeedMetrics>> all_res;
    for (auto arm : arms) {
        for (int r = 0; r < n_roots; ++r) {
            all_res[arm].push_back(so11e5::run_lifetime(arm, seed_start + r));
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    std::printf("\nEXP-0012 SO-11 Thrust 5 — Efference-Copy EM_PR & Competing Intentions (T=%d) | Seeds=%llu..%llu (n=%d) | ckpt_os=%d/%d (diff=%.1e) | %.2fs\n",
                so11e5::T_TOTAL, (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1), n_roots,
                ckpt_exact_roots, n_roots, ckpt_max_abs_diff, elapsed_s);
    std::printf("%-26s | %5s %5s %5s %5s %5s | %6s %5s %6s %6s %6s | %s\n",
                "ARM", "EM_PR", "D_REC", "EMITS", "PRE_X", "QT_AB",
                "SI_ACC", "FI_RT", "NET_I", "RES_AC", "M_SEP", "FIN");
    std::printf("%s\n", std::string(110, '-').c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"EXP0012_SO11_E5_COMPETING_INTENTIONS\",\n";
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
        double ep_m, ep_s, dr_m, dr_s, em_m, em_s, px_m, px_s, qa_m, qa_s;
        double si_m, si_s, fi_m, fi_s, ni_m, ni_s, ra_m, ra_s, ms_m, ms_s, ps_m, ps_s;
        mean_sd(ext([](const auto& x){ return x.em_pr; }), ep_m, ep_s);
        mean_sd(ext([](const auto& x){ return x.disc_recall; }), dr_m, dr_s);
        mean_sd(ext([](const auto& x){ return static_cast<double>(x.emits_count); }), em_m, em_s);
        mean_sd(ext([](const auto& x){ return x.pre_crossed_rate; }), px_m, px_s);
        mean_sd(ext([](const auto& x){ return x.quiet_abstain_rate; }), qa_m, qa_s);
        mean_sd(ext([](const auto& x){ return x.self_interrupt_acc; }), si_m, si_s);
        mean_sd(ext([](const auto& x){ return x.false_interrupt_rate; }), fi_m, fi_s);
        mean_sd(ext([](const auto& x){ return x.net_interrupt_sep; }), ni_m, ni_s);
        mean_sd(ext([](const auto& x){ return x.resume_acc; }), ra_m, ra_s);
        mean_sd(ext([](const auto& x){ return x.silent_mood_sep; }), ms_m, ms_s);
        mean_sd(ext([](const auto& x){ return x.pre_stream1_acc; }), ps_m, ps_s);

        bool fin = true;
        for (const auto& x : res) if (!x.is_finite) fin = false;

        std::printf("%-26s | %5.3f %5.3f %5.1f %5.3f %5.3f | %6.3f %5.3f %+6.3f %6.3f %+6.3f | %s\n",
                    so11e5::arm_name(arm).c_str(),
                    ep_m, dr_m, em_m, px_m, qa_m,
                    si_m, fi_m, ni_m, ra_m, ms_m, fin ? "OK" : "NaN");

        js << "    \"" << so11e5::arm_name(arm) << "\": {\n";
        js << "      \"em_pr_mean\": " << ep_m << ", \"em_pr_sd\": " << ep_s << ",\n";
        js << "      \"disc_recall_mean\": " << dr_m << ", \"disc_recall_sd\": " << dr_s << ",\n";
        js << "      \"emits_count_mean\": " << em_m << ", \"emits_count_sd\": " << em_s << ",\n";
        js << "      \"pre_crossed_rate_mean\": " << px_m << ",\n";
        js << "      \"quiet_abstain_rate_mean\": " << qa_m << ", \"quiet_abstain_rate_sd\": " << qa_s << ",\n";
        js << "      \"self_interrupt_acc_mean\": " << si_m << ", \"self_interrupt_acc_sd\": " << si_s << ",\n";
        js << "      \"false_interrupt_rate_mean\": " << fi_m << ", \"false_interrupt_rate_sd\": " << fi_s << ",\n";
        js << "      \"net_interrupt_sep_mean\": " << ni_m << ", \"net_interrupt_sep_sd\": " << ni_s << ",\n";
        js << "      \"resume_acc_mean\": " << ra_m << ", \"resume_acc_sd\": " << ra_s << ",\n";
        js << "      \"silent_mood_sep_mean\": " << ms_m << ", \"silent_mood_sep_sd\": " << ms_s << ",\n";
        js << "      \"pre_stream1_acc_mean\": " << ps_m << ",\n";
        js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            const auto& x = res[r];
            js << "{\"seed\":" << x.seed
               << ",\"em_pr\":" << x.em_pr
               << ",\"disc_recall\":" << x.disc_recall
               << ",\"d1\":" << x.disc1_hit
               << ",\"d2\":" << x.disc2_hit
               << ",\"emits\":" << x.emits_count
               << ",\"pre_x\":" << x.pre_crossed_rate
               << ",\"q_ab\":" << x.quiet_abstain_rate
               << ",\"si_acc\":" << x.self_interrupt_acc
               << ",\"fi_rt\":" << x.false_interrupt_rate
               << ",\"net_i\":" << x.net_interrupt_sep
               << ",\"res_acc\":" << x.resume_acc
               << ",\"m_sep\":" << x.silent_mood_sep
               << ",\"pre_s1\":" << x.pre_stream1_acc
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
