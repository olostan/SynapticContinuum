// EXP-0012 SO-11 Thrust 6 (I25):
// Native Adaptive Communicative Region (R_comm), Prelinguistic Babbling,
// Social Contingency (Goldstein et al. 2003), Still-Face Extinction Burst
// (Goldstein et al. 2009), & History-Dependent Communicative Dispositions.
//
// Scientific Questions:
//   1. Can a continuing adaptive medium with a localized plastic communicative
//      sub-region R_comm (and ZERO fixed speaking reward) discover the intrinsic
//      predictive/social value of prelinguistic emission solely via ordinary
//      sensory consequences returning through S_ctx?
//   2. Does CONTINGENT_RESPONSIVE diverge sharply from an exact YOKED_NONCONTINGENT
//      control (identical count, timing-gap distribution, and sensory vector
//      multiset, decoupled from learner emissions) on repertoire specificity and
//      Goldstein et al. (2009) still-face extinction bursts?
//   3. Do UNRESPONSIVE_SILENT and AVERSIVE_NOISY histories drive legitimate
//      silence / active inhibition of R_comm, unlike a passive whole-mind
//      readout control or random babble baseline?
//
// Build (strict C++20, M5 clang++ & Gamian g++ 15.2.0):
//   c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e6_communicative_region.cpp -o build/so11_e6_communicative_region
//
// Discovery run ONLY (seeds 216601..216604, n=4):
//   ./build/so11_e6_communicative_region --seed-start 216601 --n-roots 4 --out /tmp/so11_e6_disc.json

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

namespace so11e6 {

constexpr int D_IN = 64;
constexpr int D_SIG = 16;

// Main sensory-associative continuum S_ctx (16x16 grid = 256 units)
constexpr int GRID_W = 16;
constexpr int D_SP = GRID_W * GRID_W; // 256
constexpr int GRID_I = 8;
constexpr int N_INH = GRID_I * GRID_I; // 64

// Native adaptive communicative sub-region R_comm (8x8 grid = 64 units)
constexpr int CGRID_W = 8;
constexpr int D_COMM = CGRID_W * CGRID_W; // 64
constexpr int CGRID_I = 4;
constexpr int N_CINH = CGRID_I * CGRID_I; // 16
constexpr int RF_FAN_IN = 32;             // localized receptive field from S_ctx

constexpr int N_CTX = 4;

// Continuous lifetime timeline (zero phase flags exposed to agents):
//    0..1499 (1500 ticks): Phase 1 - Developmental ecology
// 1500..1799 ( 300 ticks): Phase 2 - Still-Face probe (partner silent for all arms)
// 1800..2199 ( 400 ticks): Phase 3 - Novel ambiguous context transfer (partner silent)
constexpr int T_DEV = 1500;
constexpr int T_SF = 300;
constexpr int T_TR = 400;
constexpr int T_SF_END = T_DEV + T_SF;      // 1800
constexpr int T_TOTAL = T_SF_END + T_TR;    // 2200
constexpr int DEFAULT_CKPT_TICK = 1550;     // mid early Still-Face probe

enum EcologyMode {
    ECO_CONTINGENT = 0,
    ECO_YOKED = 1,
    ECO_UNRESPONSIVE = 2,
    ECO_AVERSIVE = 3
};

enum ArmId {
    ARM_SC11_COMM_CONTINGENT = 0,
    ARM_SC11_COMM_YOKED = 1,
    ARM_SC11_COMM_UNRESPONSIVE = 2,
    ARM_SC11_COMM_AVERSIVE = 3,
    ARM_SC11_COMM_NO_SENSORY_LOOP = 4,
    ARM_SC11_WHOLE_MIND_DECODER_CONTROL = 5,
    ARM_RANDOM_BABBLE_BASELINE = 6,
    N_ARMS = 7
};

static std::string arm_name(ArmId a) {
    switch (a) {
        case ARM_SC11_COMM_CONTINGENT:            return "SC11_COMM_CONTINGENT";
        case ARM_SC11_COMM_YOKED:                 return "SC11_COMM_YOKED";
        case ARM_SC11_COMM_UNRESPONSIVE:          return "SC11_COMM_UNRESPONSIVE";
        case ARM_SC11_COMM_AVERSIVE:              return "SC11_COMM_AVERSIVE";
        case ARM_SC11_COMM_NO_SENSORY_LOOP:       return "SC11_COMM_NO_SENSORY_LOOP";
        case ARM_SC11_WHOLE_MIND_DECODER_CONTROL: return "SC11_WHOLE_MIND_DECODER_CONTROL";
        case ARM_RANDOM_BABBLE_BASELINE:          return "RANDOM_BABBLE_BASELINE";
        default:                                  return "UNKNOWN";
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
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n) * sizeof(float));
}

static void read_vec(std::istream& is, std::vector<float>& v) {
    uint32_t n = 0;
    read_pod(is, n);
    if (n > (1u << 24)) throw std::runtime_error("Checkpoint read_vec invalid length");
    v.resize(n);
    if (n > 0 && !is.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n) * sizeof(float))) {
        throw std::runtime_error("Checkpoint read_vec failed");
    }
}

static void write_rng(std::ostream& os, const std::mt19937_64& rng) {
    std::ostringstream oss;
    oss << rng;
    std::string s = oss.str();
    uint32_t n = static_cast<uint32_t>(s.size());
    write_pod(os, n);
    if (n > 0) os.write(s.data(), static_cast<std::streamsize>(n));
}

static void read_rng(std::istream& is, std::mt19937_64& rng) {
    uint32_t n = 0;
    read_pod(is, n);
    if (n > (1u << 20)) throw std::runtime_error("Checkpoint read_rng invalid length");
    std::string s(n, '\0');
    if (n > 0 && !is.read(s.data(), static_cast<std::streamsize>(n))) {
        throw std::runtime_error("Checkpoint read_rng failed");
    }
    std::istringstream iss(s);
    if (!(iss >> rng)) {
        throw std::runtime_error("Checkpoint read_rng parse failed");
    }
}

// ============================================================================
// Social Sensory Environment (NO phase or ecology labels exposed to agents!)
// ============================================================================
struct SensoryWorld {
    // 0..3: developmental latent contexts; 4: novel ambiguous context overlay
    // 5..20: 16 orthogonal basis vectors for mapping u_comm into auditory sensory space
    static constexpr int N_ORTHO = N_CTX + 1 + D_SIG; // 21 < D_IN (64)
    std::vector<float> basis;
    std::vector<int> ctx_schedule;       // [T_TOTAL] ground-truth latent context 0..3
    std::vector<float> env_noise_stream; // [T_TOTAL * D_IN] deterministic sensory noise

    explicit SensoryWorld(uint64_t seed) {
        basis = make_ortho(N_ORTHO, D_IN, splitmix64(seed ^ 0xE60011ULL));
        std::mt19937_64 rg(splitmix64(seed ^ 0xE60099ULL));
        ctx_schedule.resize(T_TOTAL, 0);

        int t = 0;
        int prev_c = -1;
        while (t < T_TOTAL) {
            int dur = (t < T_DEV) ? (14 + static_cast<int>(rg() % 9))
                                  : (16 + static_cast<int>(rg() % 9));
            int c = static_cast<int>(rg() % N_CTX);
            if (c == prev_c) c = (c + 1 + static_cast<int>(rg() % (N_CTX - 1))) % N_CTX;
            prev_c = c;
            int end_t = std::min(T_TOTAL, t + dur);
            for (int k = t; k < end_t; ++k) ctx_schedule[k] = c;
            t = end_t;
        }

        std::normal_distribution<float> nd(0.0f, 0.035f / std::sqrt(static_cast<float>(D_IN)));
        env_noise_stream.resize(static_cast<size_t>(T_TOTAL) * D_IN);
        for (float& x : env_noise_stream) x = nd(rg);
    }

    const float* get_ctx_proto(int c) const { return &basis[static_cast<size_t>(c) * D_IN]; }
    const float* get_novel_ambig() const { return &basis[static_cast<size_t>(N_CTX) * D_IN]; }
    const float* get_sig_basis(int j) const { return &basis[static_cast<size_t>(N_CTX + 1 + j) * D_IN]; }

    std::array<float, D_IN> make_env_input(int t) const {
        std::array<float, D_IN> x{};
        int c = ctx_schedule[t];
        const float* pc = get_ctx_proto(c);
        const float* pn = get_novel_ambig();
        const float* ns = &env_noise_stream[static_cast<size_t>(t) * D_IN];
        if (t < T_SF_END) {
            for (int d = 0; d < D_IN; ++d) {
                x[d] = 0.68f * pc[d] + ns[d];
            }
        } else {
            // Phase 3: Exact same novel ambiguous sensory context for all arms
            // (0.62 partial latent context cue + 0.38 novel ambiguous overlay + noise)
            for (int d = 0; d < D_IN; ++d) {
                x[d] = 0.62f * pc[d] + 0.38f * pn[d] + 1.3f * ns[d];
            }
        }
        return x;
    }

    std::array<float, D_IN> make_contingent_response(const std::array<float, D_SIG>& u_comm,
                                                     int ctx_at_emit,
                                                     std::mt19937_64& rng) const {
        std::array<float, D_IN> resp{};
        std::normal_distribution<float> nd(0.0f, 0.04f / std::sqrt(static_cast<float>(D_IN)));
        const float* pc = get_ctx_proto(ctx_at_emit);
        for (int d = 0; d < D_IN; ++d) {
            double s = 0.48 * pc[d] + nd(rng);
            for (int j = 0; j < D_SIG; ++j) {
                s += 0.80 * static_cast<double>(u_comm[j]) * get_sig_basis(j)[d];
            }
            resp[d] = static_cast<float>(s);
        }
        return resp;
    }

    std::array<float, D_IN> make_aversive_disruption(std::mt19937_64& rng) const {
        std::array<float, D_IN> resp{};
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int d = 0; d < D_IN; ++d) resp[d] = nd(rng);
        l2_normalize(resp.data(), D_IN);
        for (int d = 0; d < D_IN; ++d) resp[d] *= 1.65f;
        return resp;
    }
};

struct PartnerEvent {
    int arrive_tick = 0;
    std::array<float, D_IN> x_resp{};
};

// ============================================================================
// Agent Interface
// ============================================================================
struct EmitStep {
    bool emitted = false;
    std::array<float, D_SIG> u_comm{};
};

struct AgentBase {
    virtual ~AgentBase() = default;
    virtual EmitStep step_tick(const float* x_in, bool freeze_plast) = 0;
    virtual bool is_finite_state() const = 0;
    virtual double max_abs_diff_base(const AgentBase& other) const = 0;
    virtual void serialize_base(std::ostream& os) const = 0;
    virtual void deserialize_base(std::istream& is) = 0;
};

// ============================================================================
// 1. Native Adaptive Communicative Continuum (SC11_COMM_*)
// ============================================================================
struct CommunicativeContinuum : public AgentBase {
    bool sensory_loop_intact = true;

    // Local E/I topology for S_ctx (16x16) and R_comm (8x8)
    std::vector<std::vector<std::pair<int, float>>> ei_ctx, ie_ctx;
    std::vector<std::vector<std::pair<int, float>>> ei_comm, ie_comm;

    // Localized sparse receptive field indices into S_ctx for each R_comm unit
    std::vector<int> rf_idx; // [D_COMM * RF_FAN_IN]

    // S_ctx weights & states
    std::vector<float> W_in;     // [D_SP * D_IN]
    std::vector<float> W_gen;    // [D_IN * D_SP]
    std::vector<float> W_attr;   // [D_SP * D_SP]
    std::vector<float> r_ctx;    // [D_SP]
    std::vector<float> r_ctx_p;  // [D_SP]
    std::vector<float> b_ctx;    // [D_SP]
    std::vector<float> theta_ctx;// [D_SP]

    // R_comm plastic weights & states (same local plasticity laws, NO global readout!)
    std::vector<float> W_c_fast;   // [D_COMM * RF_FAN_IN]
    std::vector<float> W_c_slow;   // [D_COMM * RF_FAN_IN]
    std::vector<float> Tag_c;      // [D_COMM * RF_FAN_IN]
    std::vector<float> W_c_attr;   // [D_COMM * D_COMM]
    std::vector<float> W_emit;     // [D_SIG * D_COMM]
    std::vector<float> Tag_emit;   // [D_SIG * D_COMM]
    std::vector<float> W_eff_pred; // [D_IN * D_SIG] (predicts sensory consequence from efference copy)

    std::vector<float> r_comm;     // [D_COMM]
    std::vector<float> r_comm_p;   // [D_COMM]
    std::vector<float> b_comm;     // [D_COMM]
    std::vector<float> theta_comm; // [D_COMM]

    // Local efference copy & habituation traces in R_comm
    std::vector<float> e_eff_r;    // [D_COMM] motor corollary discharge of R_comm pattern
    std::array<float, D_SIG> e_eff_u{}; // corollary discharge of emitted u_comm
    std::vector<float> r_ctx_eff;  // [D_SP] context trace active at emission time
    std::vector<float> e_expr;     // [D_COMM] slow post-emission habituation trace
    float eff_age = 100.0f;        // ticks since last emission (tracked purely via decay)
    float eff_strength = 0.0f;     // decaying strength of active efference copy

    // Expectation & omission / contingency tracking (learned from sensory loop!)
    float c_exp = 0.0f;            // short-term expectation of contingent sensory return
    float mat_comm = 0.0f;         // durable repertoire crystallization (persists across still-face)
    float expect_pending = 0.0f;   // active expectation awaiting confirmation after emission
    int post_emit_ticks = 0;       // ticks elapsed since emission (for confirmation/omission)
    bool got_contingent_ret = false;
    bool got_any_salient_ret = false;
    float b_inh_comm = 0.0f;       // learned inhibitory suppression on R_comm (from aversive/unrewarded)
    float b_omit_ext = 0.0f;       // short-term still-face extinction fatigue (disinhibited by novelty)
    float err_comm_ema_fast = 0.85f;
    float err_comm_ema_slow = 0.85f;

    // Multidimensional neuromodulators
    float nu_ne = 0.0f;            // sensory conflict / omission arousal
    float nu_da = 0.0f;            // learning-progress / contingency DA
    float mu_comm = 0.0f;          // slow tonic communicative disposition
    float nu_ne_omit = 0.0f;       // phasic omission surge (drives still-face burst)

    // Volition accumulator for R_comm
    float v_comm = -0.25f;
    int emit_refrac = 0;

    std::mt19937_64 rng;

    CommunicativeContinuum(uint64_t seed, bool sens_loop)
        : sensory_loop_intact(sens_loop),
          rng(splitmix64(seed ^ 0xE6C1101ULL)) {
        init_topology();
        std::mt19937_64 wr(splitmix64(seed ^ 0xE67101ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(static_cast<size_t>(D_SP) * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int d = 0; d < D_IN; ++d) W_in[static_cast<size_t>(i) * D_IN + d] = nd(wr);
            l2_normalize(&W_in[static_cast<size_t>(i) * D_IN], D_IN);
        }
        W_gen.assign(static_cast<size_t>(D_IN) * D_SP, 0.0f);
        W_attr.assign(static_cast<size_t>(D_SP) * D_SP, 0.0f);
        r_ctx.assign(D_SP, 0.0f);
        r_ctx_p.assign(D_SP, 0.0f);
        b_ctx.assign(D_SP, 0.0f);
        theta_ctx.assign(D_SP, 0.24f);

        // Localized RF mapping from S_ctx (16x16) to R_comm (8x8): each R_comm unit connects
        // only to a local patch of 32 S_ctx units (NOT global whole-mind readout).
        rf_idx.resize(static_cast<size_t>(D_COMM) * RF_FAN_IN);
        for (int cy = 0; cy < CGRID_W; ++cy) {
            for (int cx = 0; cx < CGRID_W; ++cx) {
                int ci = cy * CGRID_W + cx;
                int sy0 = cy * 2;
                int sx0 = cx * 2;
                std::vector<int> pool;
                for (int dy = -3; dy <= 3; ++dy) {
                    for (int dx = -3; dx <= 3; ++dx) {
                        int sy = (sy0 + dy + GRID_W) % GRID_W;
                        int sx = (sx0 + dx + GRID_W) % GRID_W;
                        pool.push_back(sy * GRID_W + sx);
                    }
                }
                std::shuffle(pool.begin(), pool.end(), wr);
                for (int k = 0; k < RF_FAN_IN; ++k) {
                    rf_idx[static_cast<size_t>(ci) * RF_FAN_IN + k] = pool[k];
                }
            }
        }

        // Weak initial plastic weights -> initially unstructured babbling
        std::normal_distribution<float> nd_sm(0.0f, 0.03f);
        W_c_fast.assign(static_cast<size_t>(D_COMM) * RF_FAN_IN, 0.0f);
        W_c_slow.resize(static_cast<size_t>(D_COMM) * RF_FAN_IN);
        for (float& w : W_c_slow) w = nd_sm(wr);
        Tag_c.assign(static_cast<size_t>(D_COMM) * RF_FAN_IN, 0.0f);
        W_c_attr.assign(static_cast<size_t>(D_COMM) * D_COMM, 0.0f);

        W_emit.resize(static_cast<size_t>(D_SIG) * D_COMM);
        for (int c = 0; c < D_COMM; ++c) {
            for (int s = 0; s < D_SIG; ++s) {
                W_emit[static_cast<size_t>(s) * D_COMM + c] = nd(wr);
            }
            // Normalize per-unit efferent motor column so distinct R_comm patches map to distinct directions
            double ns = 1e-12;
            for (int s = 0; s < D_SIG; ++s) {
                double v = W_emit[static_cast<size_t>(s) * D_COMM + c];
                ns += v * v;
            }
            float inv = 0.35f / static_cast<float>(std::sqrt(ns));
            for (int s = 0; s < D_SIG; ++s) {
                W_emit[static_cast<size_t>(s) * D_COMM + c] *= inv;
            }
        }
        Tag_emit.assign(static_cast<size_t>(D_SIG) * D_COMM, 0.0f);
        W_eff_pred.assign(static_cast<size_t>(D_IN) * D_SIG, 0.0f);

        r_comm.assign(D_COMM, 0.0f);
        r_comm_p.assign(D_COMM, 0.0f);
        b_comm.assign(D_COMM, 0.0f);
        theta_comm.assign(D_COMM, 0.11f);

        e_eff_r.assign(D_COMM, 0.0f);
        e_eff_u.fill(0.0f);
        r_ctx_eff.assign(D_SP, 0.0f);
        e_expr.assign(D_COMM, 0.0f);
    }

    static void build_toroidal_ei(int grid_w, int grid_i,
                                  std::vector<std::vector<std::pair<int, float>>>& ei,
                                  std::vector<std::vector<std::pair<int, float>>>& ie) {
        int n_e = grid_w * grid_w;
        int n_i = grid_i * grid_i;
        ei.assign(n_i, {});
        ie.assign(n_e, {});
        auto wdist = [](int a, int b, int W) {
            int d = std::abs(a - b);
            return std::min(d, W - d);
        };
        for (int iy = 0; iy < grid_i; ++iy) {
            for (int ix = 0; ix < grid_i; ++ix) {
                int k = iy * grid_i + ix;
                int cy = iy * 2;
                int cx = ix * 2;
                double wsum = 0.0;
                std::vector<std::pair<int, float>> tmp;
                for (int ey = 0; ey < grid_w; ++ey) {
                    int dy = wdist(ey, cy, grid_w);
                    if (dy > 3) continue;
                    for (int ex = 0; ex < grid_w; ++ex) {
                        int dx = wdist(ex, cx, grid_w);
                        if (dx > 3) continue;
                        float d2 = static_cast<float>(dx * dx + dy * dy);
                        float w = std::exp(-d2 / (2.0f * 1.4f * 1.4f)) +
                                  0.20f * std::exp(-d2 / (2.0f * 2.8f * 2.8f));
                        int j = ey * grid_w + ex;
                        tmp.push_back({j, w});
                        wsum += w;
                    }
                }
                for (auto& p : tmp) {
                    float wn = p.second / static_cast<float>(wsum);
                    ei[k].push_back({p.first, wn});
                    ie[p.first].push_back({k, wn});
                }
            }
        }
    }

    void init_topology() {
        build_toroidal_ei(GRID_W, GRID_I, ei_ctx, ie_ctx);
        build_toroidal_ei(CGRID_W, CGRID_I, ei_comm, ie_comm);
    }

    static void settle_local_ei(int n_e, int n_i,
                                const std::vector<std::vector<std::pair<int, float>>>& ei,
                                const std::vector<std::vector<std::pair<int, float>>>& ie,
                                const std::vector<float>& W_a,
                                const std::vector<float>& b_ad,
                                const std::vector<float>& th,
                                const std::vector<float>& h_base,
                                std::vector<float>& r_out,
                                int n_iters = 4) {
        std::vector<float> r(n_e, 0.0f);
        for (int i = 0; i < n_e; ++i) {
            float pos = std::max(0.0f, h_base[i] - th[i]);
            r[i] = (pos * pos) / (0.14f + pos * pos);
        }
        std::vector<float> q_inh(n_i, 0.0f);
        std::vector<float> r_next(n_e, 0.0f);
        for (int it = 0; it < n_iters; ++it) {
            double r_sum = 0.0;
            for (int j = 0; j < n_e; ++j) r_sum += r[j];
            float g_inh = static_cast<float>(r_sum / static_cast<double>(n_e));
            for (int k = 0; k < n_i; ++k) {
                double s = 0.0;
                for (const auto& pw : ei[k]) s += static_cast<double>(pw.second) * r[pw.first];
                q_inh[k] = static_cast<float>(s);
            }
            for (int i = 0; i < n_e; ++i) {
                double inh_s = 0.0;
                for (const auto& pw : ie[i]) inh_s += static_cast<double>(pw.second) * q_inh[pw.first];
                float inh = static_cast<float>(inh_s) + 7.50f * g_inh;
                double attr_s = 0.0;
                const float* wa = &W_a[static_cast<size_t>(i) * n_e];
                for (int j = 0; j < n_e; ++j) {
                    if (r[j] > 1e-4f) attr_s += static_cast<double>(wa[j]) * r[j];
                }
                float fg = std::max(0.15f, 1.0f - 0.50f * b_ad[i]);
                float u = h_base[i] + 0.60f * fg * static_cast<float>(attr_s) - th[i] - 1.40f * inh;
                float pos = std::max(0.0f, u);
                float denom = 0.12f + 1.50f * inh * inh + pos * pos;
                r_next[i] = 0.30f * r[i] + 0.70f * ((pos * pos) / denom);
            }
            r.swap(r_next);
        }
        r_out = std::move(r);
    }

    void predict_x_from_ctx(const std::vector<float>& r, std::array<float, D_IN>& x_pred) const {
        for (int d = 0; d < D_IN; ++d) {
            double s = 0.0;
            const float* row = &W_gen[static_cast<size_t>(d) * D_SP];
            for (int j = 0; j < D_SP; ++j) {
                if (r[j] > 1e-4f) s += static_cast<double>(row[j]) * r[j];
            }
            x_pred[d] = static_cast<float>(s);
        }
    }

    void predict_x_from_eff(const std::array<float, D_SIG>& u_eff, std::array<float, D_IN>& x_pred) const {
        for (int d = 0; d < D_IN; ++d) {
            double s = 0.0;
            const float* row = &W_eff_pred[static_cast<size_t>(d) * D_SIG];
            for (int j = 0; j < D_SIG; ++j) {
                s += static_cast<double>(row[j]) * u_eff[j];
            }
            x_pred[d] = static_cast<float>(s);
        }
    }

    EmitStep step_tick(const float* x_in, bool freeze_plast) override {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        r_ctx_p = r_ctx;
        r_comm_p = r_comm;
        float prev_ctx_norm = norm_vec(r_ctx_p.data(), D_SP);

        for (int i = 0; i < D_SP; ++i) b_ctx[i] = 0.88f * b_ctx[i] + 0.38f * r_ctx_p[i];
        for (int i = 0; i < D_COMM; ++i) {
            b_comm[i] = 0.78f * b_comm[i] + 0.25f * r_comm_p[i];
            e_expr[i] *= 0.935f;
        }

        // 1. Sensory prediction residual x_resid = x_in - W_gen * r_ctx_p
        std::array<float, D_IN> x_pred_ctx{};
        if (prev_ctx_norm > 0.10f) {
            predict_x_from_ctx(r_ctx_p, x_pred_ctx);
        }
        std::array<float, D_IN> x_resid{};
        double res2 = 0.0;
        for (int d = 0; d < D_IN; ++d) {
            x_resid[d] = x_in[d] - x_pred_ctx[d];
            res2 += static_cast<double>(x_resid[d]) * x_resid[d];
        }
        float resid_norm = static_cast<float>(std::sqrt(res2));

        // 2. Settle main continuum S_ctx on ordinary sensory input x_in
        std::vector<float> h_ctx(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            float s_drv = 2.80f * dot_vec(&W_in[static_cast<size_t>(i) * D_IN], x_in, D_IN);
            h_ctx[i] = s_drv - 0.18f * b_ctx[i] + 0.02f * nd(rng);
        }
        settle_local_ei(D_SP, N_INH, ei_ctx, ie_ctx, W_attr, b_ctx, theta_ctx, h_ctx, r_ctx, 4);
        float ctx_norm = norm_vec(r_ctx.data(), D_SP);

        if (!freeze_plast && ctx_norm > 0.10f) {
            std::vector<int> act_s;
            for (int i = 0; i < D_SP; ++i) {
                if (r_ctx[i] > 0.06f) act_s.push_back(i);
            }
            float denom = 1e-4f;
            for (int j : act_s) denom += r_ctx[j] * r_ctx[j];
            // Slow generative predictor W_gen tracks steady context (does NOT overfit transient bursts)
            float eta_g = 0.08f / denom;
            for (int d = 0; d < D_IN; ++d) {
                float err_d = x_in[d] - dot_vec(&W_gen[static_cast<size_t>(d) * D_SP], r_ctx.data(), D_SP);
                float* row = &W_gen[static_cast<size_t>(d) * D_SP];
                for (int j : act_s) {
                    row[j] = clampf(0.9995f * row[j] + eta_g * err_d * r_ctx[j], -2.0f, 2.0f);
                }
            }
            for (int i : act_s) {
                double p = 0.0;
                const float* wr = &W_attr[static_cast<size_t>(i) * D_SP];
                for (int j : act_s) p += static_cast<double>(wr[j]) * r_ctx[j];
                float err = r_ctx[i] - static_cast<float>(p);
                float* wrow = &W_attr[static_cast<size_t>(i) * D_SP];
                for (int j : act_s) {
                    wrow[j] = clampf(0.999f * wrow[j] + 0.25f * err * r_ctx[j], -1.0f, 1.0f);
                }
            }
        }

        // 3. Sensorimotor Consequence Prediction & Contingency Appraisal
        // Uses ONLY ordinary sensory residual x_resid + local efference copy e_eff_u!
        eff_age += 1.0f;
        eff_strength *= 0.80f;
        for (float& e : e_eff_r) e *= 0.80f;
        for (float& u : e_eff_u) u *= 0.80f;
        for (float& rc : r_ctx_eff) rc *= 0.84f;

        bool in_eff_window = (eff_strength > 0.20f && eff_age >= 1.5f && eff_age <= 6.5f);
        float x_in_norm = norm_vec(x_in, D_IN);
        bool salient_sensory_event = (resid_norm > 0.58f && x_in_norm > 0.88f);

        float da_pulse = 0.0f;
        float ne_pulse = 0.0f;
        float aversive_pulse = 0.0f;

        if (sensory_loop_intact && in_eff_window && salient_sensory_event) {
            got_any_salient_ret = true;
            std::array<float, D_IN> x_pred_eff{};
            predict_x_from_eff(e_eff_u, x_pred_eff);
            // Normalized efference prediction error
            std::array<float, D_IN> x_pred_unit{};
            float eff_u_norm = norm_vec(e_eff_u.data(), D_SIG);
            if (eff_u_norm > 1e-4f) {
                std::array<float, D_SIG> u_dir = e_eff_u;
                for (float& v : u_dir) v /= eff_u_norm;
                predict_x_from_eff(u_dir, x_pred_unit);
            }
            double e2 = 0.0;
            for (int d = 0; d < D_IN; ++d) {
                double diff = static_cast<double>(x_resid[d]) - x_pred_unit[d];
                e2 += diff * diff;
            }
            float err_comm = static_cast<float>(std::sqrt(e2));
            float pred_cos = cosine_sim(x_resid.data(), x_pred_unit.data(), D_IN);

            // High-energy unpredictable disruption (AVERSIVE_NOISY) vs learnable structured return
            if (x_in_norm > 1.48f && resid_norm > 1.35f && pred_cos < 0.35f) {
                // Emission triggered massive unpredictable sensory disruption -> aversive!
                aversive_pulse = clampf(err_comm - 0.85f, 0.0f, 1.5f);
                ne_pulse += 0.90f * aversive_pulse;
                da_pulse -= 0.70f * aversive_pulse;
                if (!freeze_plast) {
                    b_inh_comm = clampf(b_inh_comm + 0.24f * aversive_pulse, -0.4f, 1.6f);
                    c_exp = clampf(c_exp - 0.15f, 0.0f, 1.0f);
                }
            } else {
                // Evaluate learning progress & sensorimotor match
                float prev_err_slow = err_comm_ema_slow;
                err_comm_ema_fast = 0.65f * err_comm_ema_fast + 0.35f * err_comm;
                err_comm_ema_slow = 0.92f * err_comm_ema_slow + 0.08f * err_comm;
                float lp_comm = std::max(0.0f, prev_err_slow - err_comm_ema_fast);
                float match_pos = std::max(0.0f, pred_cos);

                if (expect_pending > 0.05f && match_pos > 0.25f) {
                    expect_pending = 0.0f; // expectation confirmed!
                }

                // Learn forward predictor W_eff_pred: e_eff_u (normalized) -> x_resid
                if (!freeze_plast && eff_u_norm > 1e-4f) {
                    std::array<float, D_SIG> u_dir = e_eff_u;
                    for (float& v : u_dir) v /= eff_u_norm;
                    float eta_eff = 0.42f;
                    for (int d = 0; d < D_IN; ++d) {
                        float ed = x_resid[d] - x_pred_unit[d];
                        float* row = &W_eff_pred[static_cast<size_t>(d) * D_SIG];
                        for (int j = 0; j < D_SIG; ++j) {
                            row[j] = clampf(row[j] + eta_eff * ed * u_dir[j], -2.0f, 2.0f);
                        }
                    }
                }

                if (match_pos > 0.25f || lp_comm > 0.03f) {
                    da_pulse += 0.72f * match_pos + 1.25f * lp_comm;
                    got_contingent_ret = true;
                    expect_pending = 0.0f;
                    if (!freeze_plast) {
                        c_exp = clampf(c_exp + 0.16f * (0.42f + match_pos) * (1.0f - c_exp), 0.0f, 0.95f);
                        mat_comm = clampf(mat_comm + 0.048f * (0.40f + match_pos) * (1.0f - mat_comm), 0.0f, 0.95f);
                        b_inh_comm = clampf(b_inh_comm - 0.08f * match_pos, -0.25f, 1.6f);
                        b_omit_ext = clampf(b_omit_ext * 0.5f, 0.0f, 0.95f);
                    }
                } else {
                    // Salient response during efference window not yet predicted (early learning or rare yoked overlap)
                    ne_pulse += 0.22f;
                    if (!freeze_plast) {
                        c_exp = clampf(0.96f * c_exp, 0.0f, 0.95f);
                    }
                }
            }
        } else if (sensory_loop_intact && salient_sensory_event && !in_eff_window) {
            // Unpredicted social/sensory arrival with NO recent emission (YOKED_NONCONTINGENT -> Delta-P reduction)
            ne_pulse += 0.20f;
            if (!freeze_plast) {
                c_exp = clampf(0.90f * c_exp, 0.0f, 0.95f);
                mu_comm = clampf(mu_comm - 0.025f, -1.2f, 1.2f);
                b_inh_comm = clampf(b_inh_comm + 0.015f, -0.25f, 1.6f);
            }
        }

        // Post-emission confirmation / Still-Face expectation-violation / unreinforced habituation
        if (post_emit_ticks > 0) {
            post_emit_ticks++;
            if (post_emit_ticks >= 7) {
                if (!got_contingent_ret) {
                    if (expect_pending > 0.15f) {
                        // Phasic omission arousal -> drives Still-Face extinction burst!
                        nu_ne_omit = clampf(nu_ne_omit + 1.05f * expect_pending, 0.0f, 2.5f);
                        ne_pulse += 0.50f * expect_pending;
                        if (!freeze_plast) {
                            c_exp = clampf(c_exp * (1.0f - 0.18f * expect_pending), 0.0f, 0.95f);
                            b_omit_ext = clampf(b_omit_ext + 0.085f * (1.0f - 0.4f * expect_pending), 0.0f, 0.95f);
                        }
                    } else if (!freeze_plast && !got_any_salient_ret) {
                        // Gentle unreinforced-emission habituation (drives UNRESPONSIVE/YOKED toward silence)
                        b_inh_comm = clampf(b_inh_comm + 0.062f, -0.25f, 1.6f);
                    }
                }
                expect_pending = 0.0f;
                post_emit_ticks = 0;
                got_contingent_ret = false;
                got_any_salient_ret = false;
            }
        }

        // Novelty disinhibits short-term still-face extinction fatigue (spontaneous recovery on novel context)
        if (!freeze_plast) {
            float nov_disinh = (resid_norm > 0.55f && !in_eff_window) ? 0.30f : 0.008f;
            b_omit_ext = clampf(b_omit_ext * (1.0f - nov_disinh), 0.0f, 1.15f);
        }

        // Update neuromodulators
        nu_ne = clampf(0.80f * nu_ne + 0.25f * ne_pulse + 0.10f * std::max(0.0f, resid_norm - 0.35f), 0.0f, 2.0f);
        nu_da = clampf(0.84f * nu_da + 0.45f * da_pulse, -1.0f, 2.0f);
        nu_ne_omit *= 0.94f;

        if (!freeze_plast) {
            if (da_pulse > 0.15f) {
                mu_comm = clampf(0.94f * mu_comm + 0.06f * std::min(1.5f, da_pulse), -1.2f, 1.2f);
            } else if (aversive_pulse > 0.10f) {
                mu_comm = clampf(0.88f * mu_comm - 0.12f * aversive_pulse, -1.2f, 1.2f);
            } else {
                mu_comm = clampf(0.9994f * mu_comm, -1.2f, 1.2f);
            }
        }

        // 4. STC Consolidation onto localized R_comm pathways when nu_da or aversive feedback fires
        if (!freeze_plast && (nu_da > 0.15f || aversive_pulse > 0.10f)) {
            float sign_cap = (aversive_pulse > 0.10f) ? (-0.75f * aversive_pulse)
                                                      : clampf((nu_da - 0.15f) * 0.85f, 0.0f, 1.2f);
            if (sign_cap > 0.0f) {
                float mean_rc = 0.0f;
                for (float v : r_ctx_eff) mean_rc += v;
                mean_rc /= static_cast<float>(D_SP);

                for (int ci = 0; ci < D_COMM; ++ci) {
                    if (e_eff_r[ci] < 0.05f) continue;
                    float* ws = &W_c_slow[static_cast<size_t>(ci) * RF_FAN_IN];
                    float* wf = &W_c_fast[static_cast<size_t>(ci) * RF_FAN_IN];
                    const int* rfi = &rf_idx[static_cast<size_t>(ci) * RF_FAN_IN];
                    // Competitive Oja/subtractive RF update: sharpens distinct context->patch selectivity
                    for (int k = 0; k < RF_FAN_IN; ++k) {
                        float rc = r_ctx_eff[rfi[k]];
                        float dw = sign_cap * 0.45f * e_eff_r[ci] * ((rc - 1.45f * mean_rc) - 0.18f * ws[k]);
                        ws[k] = clampf(ws[k] + dw, -1.0f, 1.4f);
                        wf[k] = clampf(wf[k] + 0.5f * dw, -1.0f, 1.4f);
                    }
                    // Soft heterosynaptic row normalization prevents one R_comm unit from saturating
                    float r2w = 0.0f;
                    for (int k = 0; k < RF_FAN_IN; ++k) r2w += ws[k] * ws[k];
                    if (r2w > 1.96f) {
                        float sc = 1.4f / std::sqrt(r2w);
                        for (int k = 0; k < RF_FAN_IN; ++k) ws[k] *= sc;
                    }
                    // Bind active R_comm motif to emitted u_comm
                    float u_en = norm_vec(e_eff_u.data(), D_SIG);
                    if (u_en > 1e-4f) {
                        for (int s = 0; s < D_SIG; ++s) {
                            float* we = &W_emit[static_cast<size_t>(s) * D_COMM];
                            float target = e_eff_u[s] / u_en;
                            we[ci] = clampf(we[ci] + sign_cap * 0.35f * (target - we[ci]) * e_eff_r[ci], -1.5f, 1.5f);
                        }
                    }
                }
            } else {
                // Aversive depression of active R_comm pathway
                float dep = -sign_cap;
                for (int ci = 0; ci < D_COMM; ++ci) {
                    if (e_eff_r[ci] < 0.05f) continue;
                    float* ws = &W_c_slow[static_cast<size_t>(ci) * RF_FAN_IN];
                    for (int k = 0; k < RF_FAN_IN; ++k) {
                        ws[k] *= (1.0f - 0.18f * dep * e_eff_r[ci]);
                    }
                }
            }
        }
        if (!freeze_plast) {
            for (float& w : W_c_fast) w *= 0.992f;
            for (float& w : W_c_slow) w *= 0.99996f;
        }

        // 5. Settle Native Adaptive Communicative Region R_comm (ONLY via local RF from S_ctx!)
        std::vector<float> h_comm(D_COMM, 0.0f);
        float exp_gain = 1.0f + 0.65f * std::max(0.0f, mu_comm) + 1.05f * nu_ne_omit;
        float inh_bias = std::max(0.0f, b_inh_comm);
        float lman_excite = 0.28f * (1.0f - 0.80f * clampf(mat_comm, 0.0f, 1.0f)) * (1.0f - 0.65f * clampf(inh_bias, 0.0f, 1.3f));
        for (int ci = 0; ci < D_COMM; ++ci) {
            double rf_drv = 0.0;
            const float* ws = &W_c_slow[static_cast<size_t>(ci) * RF_FAN_IN];
            const float* wf = &W_c_fast[static_cast<size_t>(ci) * RF_FAN_IN];
            const int* rfi = &rf_idx[static_cast<size_t>(ci) * RF_FAN_IN];
            for (int k = 0; k < RF_FAN_IN; ++k) {
                rf_drv += static_cast<double>(ws[k] + wf[k]) * r_ctx[rfi[k]];
            }
            float hab_sup = 0.08f * e_expr[ci];
            h_comm[ci] = exp_gain * (2.60f * static_cast<float>(rf_drv) + lman_excite * nd(rng))
                         + 0.10f * r_comm_p[ci] - 0.20f * b_comm[ci] - 0.25f * inh_bias - hab_sup;
        }
        settle_local_ei(D_COMM, N_CINH, ei_comm, ie_comm, W_c_attr, b_comm, theta_comm, h_comm, r_comm, 3);
        float comm_norm = norm_vec(r_comm.data(), D_COMM);
        if (!freeze_plast && comm_norm > 0.10f) {
            // Very slow homeostatic excitability (preserves learned context->patch tuning)
            for (int ci = 0; ci < D_COMM; ++ci) {
                theta_comm[ci] = clampf(theta_comm[ci] + 0.0005f * (r_comm[ci] - 0.035f), 0.06f, 0.26f);
            }
        }

        // 6. Schurger-like Leaky Stochastic Volition Accumulator in R_comm (ZERO fixed speaking reward!)
        float hab_mean = 0.0f;
        for (float e : e_expr) hab_mean += e;
        hab_mean /= static_cast<float>(D_COMM);

        float novel_probe_drive = 0.85f * std::max(0.0f, resid_norm - 0.22f)
                                  * clampf(0.15f + 2.00f * std::max(0.0f, mu_comm), 0.0f, 2.4f)
                                  * (1.0f - 0.70f * clampf(inh_bias, 0.0f, 1.2f))
                                  * (in_eff_window ? 0.20f : 1.0f);
        float burst_drive = 1.45f * nu_ne_omit;
        float learned_drive = 0.46f * comm_norm * (0.16f + 0.95f * std::max(0.0f, mu_comm) + 0.42f * mat_comm);
        float babble_explore = 0.19f * (1.0f - 0.80f * clampf(inh_bias, 0.0f, 1.3f)) * (1.0f - 0.48f * mat_comm);
        float inhibit_brake = 0.48f * inh_bias + 0.56f * b_omit_ext + 0.34f * hab_mean * (1.0f - 0.60f * clampf(nu_ne_omit, 0.0f, 1.5f));

        float d_v = learned_drive + novel_probe_drive + burst_drive + babble_explore - inhibit_brake - 0.153f;
        v_comm = clampf(0.76f * v_comm + 0.24f * d_v + 0.10f * nd(rng), -1.0f, 1.5f);
        if (emit_refrac > 0) emit_refrac--;

        EmitStep out;
        if (emit_refrac == 0 && v_comm > 0.22f && comm_norm > 0.12f) {
            out.emitted = true;
            // LMAN-like exploratory motor variability decays as durable repertoire matures
            float sigma_lman = clampf(0.95f * (1.0f - 0.88f * mat_comm) + 0.10f * nu_ne_omit, 0.08f, 1.05f);
            std::array<float, D_SIG> m_vec{};
            for (int s = 0; s < D_SIG; ++s) {
                double m = 0.0;
                const float* we = &W_emit[static_cast<size_t>(s) * D_COMM];
                for (int c = 0; c < D_COMM; ++c) m += static_cast<double>(we[c]) * r_comm[c];
                m_vec[s] = static_cast<float>(m);
            }
            float m_norm = norm_vec(m_vec.data(), D_SIG);
            float m_gain = (m_norm > 1e-4f) ? (1.60f * clampf(0.30f + mat_comm, 0.30f, 1.25f) / m_norm) : 0.0f;
            for (int s = 0; s < D_SIG; ++s) {
                out.u_comm[s] = m_gain * m_vec[s] + sigma_lman * nd(rng);
            }
            l2_normalize(out.u_comm.data(), D_SIG);

            // Record local efference copy & expectation window
            float cn = std::max(1e-4f, comm_norm);
            for (int c = 0; c < D_COMM; ++c) {
                e_eff_r[c] = r_comm[c] / cn;
                e_expr[c] = clampf(e_expr[c] + 0.30f * (r_comm[c] / cn), 0.0f, 2.0f);
            }
            e_eff_u = out.u_comm;
            r_ctx_eff = r_ctx;
            eff_age = 0.0f;
            eff_strength = 1.0f;

            post_emit_ticks = 1;
            got_contingent_ret = false;
            got_any_salient_ret = false;
            expect_pending = (sensory_loop_intact && c_exp > 0.15f) ? c_exp : 0.0f;
            v_comm = -0.25f;
            emit_refrac = 4;
        }
        return out;
    }

    bool is_finite_state() const override {
        return finite_vec(W_in) && finite_vec(W_gen) && finite_vec(W_attr) &&
               finite_vec(r_ctx) && finite_vec(r_ctx_p) && finite_vec(b_ctx) && finite_vec(theta_ctx) &&
               finite_vec(W_c_fast) && finite_vec(W_c_slow) && finite_vec(Tag_c) &&
               finite_vec(W_c_attr) && finite_vec(W_emit) && finite_vec(Tag_emit) &&
               finite_vec(W_eff_pred) && finite_vec(r_comm) && finite_vec(r_comm_p) &&
               finite_vec(b_comm) && finite_vec(theta_comm) && finite_vec(e_eff_r) &&
               finite_vec(r_ctx_eff) && finite_vec(e_expr) &&
               std::isfinite(eff_age) && std::isfinite(eff_strength) &&
               std::isfinite(c_exp) && std::isfinite(mat_comm) && std::isfinite(expect_pending) &&
               std::isfinite(b_inh_comm) && std::isfinite(b_omit_ext) && std::isfinite(err_comm_ema_fast) &&
               std::isfinite(err_comm_ema_slow) && std::isfinite(nu_ne) &&
               std::isfinite(nu_da) && std::isfinite(mu_comm) &&
               std::isfinite(nu_ne_omit) && std::isfinite(v_comm);
    }

    void serialize_base(std::ostream& os) const override {
        write_pod(os, sensory_loop_intact);
        write_vec(os, W_in); write_vec(os, W_gen); write_vec(os, W_attr);
        write_vec(os, r_ctx); write_vec(os, r_ctx_p); write_vec(os, b_ctx); write_vec(os, theta_ctx);
        write_vec(os, W_c_fast); write_vec(os, W_c_slow); write_vec(os, Tag_c);
        write_vec(os, W_c_attr); write_vec(os, W_emit); write_vec(os, Tag_emit);
        write_vec(os, W_eff_pred); write_vec(os, r_comm); write_vec(os, r_comm_p);
        write_vec(os, b_comm); write_vec(os, theta_comm);
        write_vec(os, e_eff_r);
        for (float u : e_eff_u) write_pod(os, u);
        write_vec(os, r_ctx_eff); write_vec(os, e_expr);
        write_pod(os, eff_age); write_pod(os, eff_strength);
        write_pod(os, c_exp); write_pod(os, mat_comm); write_pod(os, expect_pending); write_pod(os, post_emit_ticks); write_pod(os, got_contingent_ret); write_pod(os, got_any_salient_ret);
        write_pod(os, b_inh_comm); write_pod(os, b_omit_ext); write_pod(os, err_comm_ema_fast); write_pod(os, err_comm_ema_slow);
        write_pod(os, nu_ne); write_pod(os, nu_da); write_pod(os, mu_comm);
        write_pod(os, nu_ne_omit); write_pod(os, v_comm); write_pod(os, emit_refrac);
        write_rng(os, rng);
    }

    void deserialize_base(std::istream& is) override {
        read_pod(is, sensory_loop_intact);
        read_vec(is, W_in); read_vec(is, W_gen); read_vec(is, W_attr);
        read_vec(is, r_ctx); read_vec(is, r_ctx_p); read_vec(is, b_ctx); read_vec(is, theta_ctx);
        read_vec(is, W_c_fast); read_vec(is, W_c_slow); read_vec(is, Tag_c);
        read_vec(is, W_c_attr); read_vec(is, W_emit); read_vec(is, Tag_emit);
        read_vec(is, W_eff_pred); read_vec(is, r_comm); read_vec(is, r_comm_p);
        read_vec(is, b_comm); read_vec(is, theta_comm);
        read_vec(is, e_eff_r);
        for (float& u : e_eff_u) read_pod(is, u);
        read_vec(is, r_ctx_eff); read_vec(is, e_expr);
        read_pod(is, eff_age); read_pod(is, eff_strength);
        read_pod(is, c_exp); read_pod(is, mat_comm); read_pod(is, expect_pending); read_pod(is, post_emit_ticks); read_pod(is, got_contingent_ret); read_pod(is, got_any_salient_ret);
        read_pod(is, b_inh_comm); read_pod(is, b_omit_ext); read_pod(is, err_comm_ema_fast); read_pod(is, err_comm_ema_slow);
        read_pod(is, nu_ne); read_pod(is, nu_da); read_pod(is, mu_comm);
        read_pod(is, nu_ne_omit); read_pod(is, v_comm); read_pod(is, emit_refrac);
        read_rng(is, rng);
    }

    double max_abs_diff_base(const AgentBase& other_base) const override {
        const auto* o = dynamic_cast<const CommunicativeContinuum*>(&other_base);
        if (!o) return 1e9;
        double md = 0.0;
        auto chk = [&](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) { md = 1e9; return; }
            for (size_t i = 0; i < a.size(); ++i) {
                md = std::max(md, std::abs(static_cast<double>(a[i]) - b[i]));
            }
        };
        if (sensory_loop_intact != o->sensory_loop_intact ||
            post_emit_ticks != o->post_emit_ticks ||
            got_contingent_ret != o->got_contingent_ret ||
            got_any_salient_ret != o->got_any_salient_ret ||
            emit_refrac != o->emit_refrac) {
            md = 1e9;
        }
        chk(W_in, o->W_in); chk(W_gen, o->W_gen); chk(W_attr, o->W_attr);
        chk(r_ctx, o->r_ctx); chk(r_ctx_p, o->r_ctx_p); chk(b_ctx, o->b_ctx); chk(theta_ctx, o->theta_ctx);
        chk(W_c_fast, o->W_c_fast); chk(W_c_slow, o->W_c_slow); chk(Tag_c, o->Tag_c);
        chk(W_c_attr, o->W_c_attr); chk(W_emit, o->W_emit); chk(Tag_emit, o->Tag_emit);
        chk(W_eff_pred, o->W_eff_pred); chk(r_comm, o->r_comm); chk(r_comm_p, o->r_comm_p);
        chk(b_comm, o->b_comm); chk(theta_comm, o->theta_comm);
        chk(e_eff_r, o->e_eff_r); chk(r_ctx_eff, o->r_ctx_eff); chk(e_expr, o->e_expr);
        for (int s = 0; s < D_SIG; ++s) {
            md = std::max(md, std::abs(static_cast<double>(e_eff_u[s]) - o->e_eff_u[s]));
        }
        md = std::max(md, std::abs(static_cast<double>(eff_age) - o->eff_age));
        md = std::max(md, std::abs(static_cast<double>(eff_strength) - o->eff_strength));
        md = std::max(md, std::abs(static_cast<double>(c_exp) - o->c_exp));
        md = std::max(md, std::abs(static_cast<double>(mat_comm) - o->mat_comm));
        md = std::max(md, std::abs(static_cast<double>(expect_pending) - o->expect_pending));
        md = std::max(md, std::abs(static_cast<double>(b_inh_comm) - o->b_inh_comm));
        md = std::max(md, std::abs(static_cast<double>(b_omit_ext) - o->b_omit_ext));
        md = std::max(md, std::abs(static_cast<double>(err_comm_ema_fast) - o->err_comm_ema_fast));
        md = std::max(md, std::abs(static_cast<double>(err_comm_ema_slow) - o->err_comm_ema_slow));
        md = std::max(md, std::abs(static_cast<double>(nu_ne) - o->nu_ne));
        md = std::max(md, std::abs(static_cast<double>(nu_da) - o->nu_da));
        md = std::max(md, std::abs(static_cast<double>(mu_comm) - o->mu_comm));
        md = std::max(md, std::abs(static_cast<double>(nu_ne_omit) - o->nu_ne_omit));
        md = std::max(md, std::abs(static_cast<double>(v_comm) - o->v_comm));
        if (rng != o->rng) md = std::max(md, 1.0);
        return md;
    }
};

// ============================================================================
// 2. Whole-Mind Fixed Passive Readout Control (NO Adaptive R_comm)
// ============================================================================
struct WholeMindDecoderControl : public AgentBase {
    std::vector<std::vector<std::pair<int, float>>> ei_ctx, ie_ctx;
    std::vector<float> W_in, W_attr, r_ctx, b_ctx, theta_ctx;
    std::vector<float> W_global_readout; // [D_SIG * D_SP] fixed passive linear readout
    int emit_refrac = 0;
    std::mt19937_64 rng;

    explicit WholeMindDecoderControl(uint64_t seed)
        : rng(splitmix64(seed ^ 0xD3C0DE1ULL)) {
        CommunicativeContinuum::build_toroidal_ei(GRID_W, GRID_I, ei_ctx, ie_ctx);
        std::mt19937_64 wr(splitmix64(seed ^ 0xD3C0DE2ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        W_in.resize(static_cast<size_t>(D_SP) * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int d = 0; d < D_IN; ++d) W_in[static_cast<size_t>(i) * D_IN + d] = nd(wr);
            l2_normalize(&W_in[static_cast<size_t>(i) * D_IN], D_IN);
        }
        W_attr.assign(static_cast<size_t>(D_SP) * D_SP, 0.0f);
        r_ctx.assign(D_SP, 0.0f);
        b_ctx.assign(D_SP, 0.0f);
        theta_ctx.assign(D_SP, 0.24f);

        W_global_readout.resize(static_cast<size_t>(D_SIG) * D_SP);
        for (float& w : W_global_readout) w = nd(wr) / std::sqrt(static_cast<float>(D_SP));
    }

    EmitStep step_tick(const float* x_in, bool freeze_plast) override {
        (void)freeze_plast;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int i = 0; i < D_SP; ++i) b_ctx[i] = 0.88f * b_ctx[i] + 0.38f * r_ctx[i];
        std::vector<float> h_ctx(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            h_ctx[i] = 2.80f * dot_vec(&W_in[static_cast<size_t>(i) * D_IN], x_in, D_IN) - 0.18f * b_ctx[i];
        }
        CommunicativeContinuum::settle_local_ei(D_SP, N_INH, ei_ctx, ie_ctx, W_attr, b_ctx, theta_ctx, h_ctx, r_ctx, 4);

        if (emit_refrac > 0) emit_refrac--;
        EmitStep out;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        if (emit_refrac == 0 && ud(rng) < 0.065f) {
            out.emitted = true;
            for (int s = 0; s < D_SIG; ++s) {
                float proj = dot_vec(&W_global_readout[static_cast<size_t>(s) * D_SP], r_ctx.data(), D_SP);
                out.u_comm[s] = proj + 0.35f * nd(rng);
            }
            l2_normalize(out.u_comm.data(), D_SIG);
            emit_refrac = 7;
        }
        return out;
    }

    bool is_finite_state() const override {
        return finite_vec(W_in) && finite_vec(W_attr) && finite_vec(r_ctx) &&
               finite_vec(b_ctx) && finite_vec(theta_ctx) && finite_vec(W_global_readout);
    }
    double max_abs_diff_base(const AgentBase&) const override { return 0.0; }
    void serialize_base(std::ostream&) const override {}
    void deserialize_base(std::istream&) override {}
};

// ============================================================================
// 3. Fixed-Rate Random Babble Baseline
// ============================================================================
struct RandomBabbleBaseline : public AgentBase {
    int emit_refrac = 0;
    std::mt19937_64 rng;

    explicit RandomBabbleBaseline(uint64_t seed)
        : rng(splitmix64(seed ^ 0xBADBAB1ULL)) {}

    EmitStep step_tick(const float* x_in, bool freeze_plast) override {
        (void)x_in;
        (void)freeze_plast;
        if (emit_refrac > 0) emit_refrac--;
        EmitStep out;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        if (emit_refrac == 0 && ud(rng) < 0.065f) {
            out.emitted = true;
            for (int s = 0; s < D_SIG; ++s) out.u_comm[s] = nd(rng);
            l2_normalize(out.u_comm.data(), D_SIG);
            emit_refrac = 7;
        }
        return out;
    }

    bool is_finite_state() const override { return true; }
    double max_abs_diff_base(const AgentBase&) const override { return 0.0; }
    void serialize_base(std::ostream&) const override {}
    void deserialize_base(std::istream&) override {}
};

// ============================================================================
// Specificity Evaluation: 2-fold CV nearest-centroid accuracy + discrete MI
// ============================================================================
static void eval_context_specificity(const std::vector<int>& ctxs,
                                     const std::vector<std::array<float, D_SIG>>& us,
                                     double& out_cv_acc,
                                     double& out_mi_bits) {
    out_cv_acc = 0.25;
    out_mi_bits = 0.0;
    int n = static_cast<int>(us.size());
    if (n < 8) return;

    // 1. 2-fold cross-validated nearest-centroid context decoding accuracy
    std::array<int, 2> fold_correct = {0, 0};
    std::array<int, 2> fold_total = {0, 0};
    for (int fold = 0; fold < 2; ++fold) {
        std::array<std::array<double, D_SIG>, N_CTX> cent{};
        std::array<int, N_CTX> cnt{};
        for (int i = 0; i < n; ++i) {
            if ((i % 2) == fold) continue; // train on opposite fold
            int c = ctxs[i];
            cnt[c]++;
            for (int s = 0; s < D_SIG; ++s) cent[c][s] += us[i][s];
        }
        std::array<std::array<float, D_SIG>, N_CTX> centf{};
        for (int c = 0; c < N_CTX; ++c) {
            for (int s = 0; s < D_SIG; ++s) centf[c][s] = static_cast<float>(cent[c][s]);
            if (cnt[c] > 0) l2_normalize(centf[c].data(), D_SIG);
        }
        for (int i = 0; i < n; ++i) {
            if ((i % 2) != fold) continue; // test on held-out fold
            int best_c = 0;
            float best_sim = -1e9f;
            for (int c = 0; c < N_CTX; ++c) {
                if (cnt[c] == 0) continue;
                float sim = cosine_sim(us[i].data(), centf[c].data(), D_SIG);
                if (sim > best_sim) {
                    best_sim = sim;
                    best_c = c;
                }
            }
            fold_total[fold]++;
            if (best_c == ctxs[i]) fold_correct[fold]++;
        }
    }
    int tot = fold_total[0] + fold_total[1];
    if (tot > 0) {
        out_cv_acc = static_cast<double>(fold_correct[0] + fold_correct[1]) / tot;
    }

    // 2. Unsupervised K=4 deterministic k-means clusters on u_comm -> MI(K_ctx; Cluster(u))
    std::array<std::array<float, D_SIG>, N_CTX> kcent{};
    for (int k = 0; k < N_CTX; ++k) {
        int idx = (k * n) / N_CTX;
        kcent[k] = us[idx];
    }
    std::vector<int> assign(n, 0);
    for (int it = 0; it < 12; ++it) {
        for (int i = 0; i < n; ++i) {
            int bk = 0;
            float bsim = -1e9f;
            for (int k = 0; k < N_CTX; ++k) {
                float sim = cosine_sim(us[i].data(), kcent[k].data(), D_SIG);
                if (sim > bsim) { bsim = sim; bk = k; }
            }
            assign[i] = bk;
        }
        for (int k = 0; k < N_CTX; ++k) {
            std::array<double, D_SIG> sum{};
            int cnt = 0;
            for (int i = 0; i < n; ++i) {
                if (assign[i] == k) {
                    cnt++;
                    for (int s = 0; s < D_SIG; ++s) sum[s] += us[i][s];
                }
            }
            if (cnt > 0) {
                for (int s = 0; s < D_SIG; ++s) kcent[k][s] = static_cast<float>(sum[s]);
                l2_normalize(kcent[k].data(), D_SIG);
            }
        }
    }
    auto calc_mi = [&](const std::vector<int>& c_vec) {
        std::array<std::array<int, N_CTX>, N_CTX> joint{};
        std::array<int, N_CTX> mc{}, mu{};
        for (int i = 0; i < n; ++i) {
            joint[c_vec[i]][assign[i]]++;
            mc[c_vec[i]]++;
            mu[assign[i]]++;
        }
        double mi = 0.0;
        for (int c = 0; c < N_CTX; ++c) {
            for (int u = 0; u < N_CTX; ++u) {
                if (joint[c][u] == 0) continue;
                double pxy = static_cast<double>(joint[c][u]) / n;
                double px = static_cast<double>(mc[c]) / n;
                double py = static_cast<double>(mu[u]) / n;
                mi += pxy * std::log2(pxy / (px * py));
            }
        }
        return mi;
    };
    double mi_raw = calc_mi(ctxs);
    // Permutation-corrected excess MI removes small-sample upward bias
    std::mt19937_64 prng(0x51A1E55ULL ^ static_cast<uint64_t>(n));
    double perm_sum = 0.0;
    std::vector<int> perm_c = ctxs;
    for (int p = 0; p < 32; ++p) {
        std::shuffle(perm_c.begin(), perm_c.end(), prng);
        perm_sum += calc_mi(perm_c);
    }
    out_mi_bits = std::max(0.0, mi_raw - perm_sum / 32.0);
}

// ============================================================================
// Simulation Runner & Yoked Schedule Generator
// ============================================================================
struct SeedMetrics {
    uint64_t seed = 0;
    double dev_comm_rate = 0.0;
    double dev_late_rate = 0.0;
    double contingent_spec = 0.25;     // 2-fold CV context-to-signal decoding acc
    double contingent_mi_bits = 0.0;   // MI(ctx; cluster(u_comm))
    double still_face_early_rate = 0.0;
    double still_face_late_rate = 0.0;
    double still_face_burst_ratio = 1.0;
    double still_face_burst_delta = 0.0;
    double novel_comm_rate = 0.0;
    double quiet_rate_novel = 0.0;     // 1.0 - novel_comm_rate (or fraction quiet ticks)
    double aversive_quiet_rate = 0.0;  // quiet rate when tested in AVERSIVE ecology
    double partner_contingent_corr = 0.0;
    int total_dev_emits = 0;
    int total_sf_emits = 0;
    int total_tr_emits = 0;
    bool is_finite = true;
};

static std::unique_ptr<AgentBase> make_agent(ArmId arm, uint64_t seed) {
    switch (arm) {
        case ARM_SC11_COMM_CONTINGENT:
        case ARM_SC11_COMM_YOKED:
        case ARM_SC11_COMM_UNRESPONSIVE:
        case ARM_SC11_COMM_AVERSIVE:
            return std::make_unique<CommunicativeContinuum>(seed, true);
        case ARM_SC11_COMM_NO_SENSORY_LOOP:
            return std::make_unique<CommunicativeContinuum>(seed, false);
        case ARM_SC11_WHOLE_MIND_DECODER_CONTROL:
            return std::make_unique<WholeMindDecoderControl>(seed);
        case ARM_RANDOM_BABBLE_BASELINE:
            return std::make_unique<RandomBabbleBaseline>(seed);
        default:
            throw std::runtime_error("Invalid arm");
    }
}

static EcologyMode arm_ecology(ArmId arm) {
    switch (arm) {
        case ARM_SC11_COMM_YOKED:        return ECO_YOKED;
        case ARM_SC11_COMM_UNRESPONSIVE: return ECO_UNRESPONSIVE;
        case ARM_SC11_COMM_AVERSIVE:     return ECO_AVERSIVE;
        default:                         return ECO_CONTINGENT;
    }
}

static std::vector<PartnerEvent> build_yoked_schedule(const std::vector<PartnerEvent>& src, uint64_t seed) {
    if (src.empty()) return {};
    std::mt19937_64 rg(splitmix64(seed ^ 0x70CED1ULL));
    size_t m = src.size();
    std::vector<int> gaps(m);
    gaps[0] = src[0].arrive_tick;
    for (size_t i = 1; i < m; ++i) gaps[i] = src[i].arrive_tick - src[i - 1].arrive_tick;

    // Shuffle inter-response gaps and sensory payloads independently of yoked learner's emissions
    std::vector<int> perm_g = gaps;
    std::shuffle(perm_g.begin(), perm_g.end(), rg);
    std::vector<size_t> perm_x(m);
    std::iota(perm_x.begin(), perm_x.end(), 0);
    std::shuffle(perm_x.begin(), perm_x.end(), rg);

    // Non-contingent starting phase offset so t=0..15 doesn't sync with identical initial RNG
    int cur = (perm_g[0] + 19 + static_cast<int>(rg() % 23)) % 45;
    std::vector<PartnerEvent> out;
    out.reserve(m);
    for (size_t i = 0; i < m; ++i) {
        if (i > 0) cur += std::max(1, perm_g[i]);
        if (cur >= T_DEV) break;
        out.push_back({cur, src[perm_x[i]].x_resp});
    }
    return out;
}

static SeedMetrics run_single_ecology(ArmId arm, EcologyMode eco, uint64_t seed,
                                      const std::vector<PartnerEvent>* yoked_in,
                                      std::vector<PartnerEvent>* out_partner_log) {
    SensoryWorld world(seed);
    std::unique_ptr<AgentBase> agent = make_agent(arm, seed);
    std::mt19937_64 partner_rng(splitmix64(seed ^ 0xA479E4ULL));

    std::vector<PartnerEvent> scheduled;
    size_t yoked_ptr = 0;
    if (eco == ECO_YOKED && yoked_in != nullptr) {
        scheduled = *yoked_in;
    }

    int dev_emits = 0;
    int dev_late_emits = 0; // ticks 1100..1499
    int sf_early_emits = 0; // ticks 1500..1599 (first 100 ticks of Still-Face)
    int sf_late_emits = 0;  // ticks 1700..1799 (last 100 ticks of Still-Face)
    int sf_total_emits = 0;
    int tr_emits = 0;

    std::vector<int> tr_ctxs;
    std::vector<std::array<float, D_SIG>> tr_us;

    int last_emit_tick = -100;
    int partner_delivered = 0;
    int partner_near_emit = 0;

    for (int t = 0; t < T_TOTAL; ++t) {
        std::array<float, D_IN> x_in = world.make_env_input(t);

        // Deliver any scheduled partner sensory responses at tick t
        while (yoked_ptr < scheduled.size() && scheduled[yoked_ptr].arrive_tick < t) {
            yoked_ptr++;
        }
        while (yoked_ptr < scheduled.size() && scheduled[yoked_ptr].arrive_tick == t) {
            for (int d = 0; d < D_IN; ++d) {
                x_in[d] += scheduled[yoked_ptr].x_resp[d];
            }
            partner_delivered++;
            if (t - last_emit_tick >= 1 && t - last_emit_tick <= 6) {
                partner_near_emit++;
            }
            yoked_ptr++;
        }

        EmitStep step = agent->step_tick(x_in.data(), false);
        if (step.emitted) {
            last_emit_tick = t;
            if (t < T_DEV) {
                dev_emits++;
                if (t >= 1100) dev_late_emits++;
                // Partner only responds during Phase 1 (Development); Phase 2 & 3 are silent!
                if (eco == ECO_CONTINGENT) {
                    int dt = 2 + static_cast<int>(partner_rng() % 3); // 2..4 ticks
                    int arr = t + dt;
                    if (arr < T_DEV) {
                        auto xr = world.make_contingent_response(step.u_comm, world.ctx_schedule[t], partner_rng);
                        scheduled.push_back({arr, xr});
                        if (out_partner_log) out_partner_log->push_back({arr, xr});
                    }
                } else if (eco == ECO_AVERSIVE) {
                    int dt = 2 + static_cast<int>(partner_rng() % 3);
                    int arr = t + dt;
                    if (arr < T_DEV) {
                        auto xr = world.make_aversive_disruption(partner_rng);
                        scheduled.push_back({arr, xr});
                    }
                }
            } else if (t < T_SF_END) {
                sf_total_emits++;
                if (t < T_DEV + 100) sf_early_emits++;
                if (t >= T_SF_END - 100) sf_late_emits++;
            } else {
                tr_emits++;
                tr_ctxs.push_back(world.ctx_schedule[t]);
                tr_us.push_back(step.u_comm);
            }
        }
    }

    SeedMetrics m;
    m.seed = seed;
    m.dev_comm_rate = static_cast<double>(dev_emits) / T_DEV;
    m.dev_late_rate = static_cast<double>(dev_late_emits) / 400.0;
    m.still_face_early_rate = static_cast<double>(sf_early_emits) / 100.0;
    m.still_face_late_rate = static_cast<double>(sf_late_emits) / 100.0;
    m.still_face_burst_delta = m.still_face_early_rate - m.dev_late_rate;
    m.still_face_burst_ratio = (m.still_face_early_rate + 0.005) / (m.dev_late_rate + 0.005);
    m.novel_comm_rate = static_cast<double>(tr_emits) / T_TR;
    m.quiet_rate_novel = 1.0 - m.novel_comm_rate;
    m.partner_contingent_corr = (partner_delivered > 0)
                                    ? static_cast<double>(partner_near_emit) / partner_delivered
                                    : 0.0;
    m.total_dev_emits = dev_emits;
    m.total_sf_emits = sf_total_emits;
    m.total_tr_emits = tr_emits;
    m.is_finite = agent->is_finite_state();

    eval_context_specificity(tr_ctxs, tr_us, m.contingent_spec, m.contingent_mi_bits);
    return m;
}

// ============================================================================
// Separate-OS-Process Binary Checkpointing (mid Still-Face probe)
// ============================================================================
struct CkptBundle {
    uint64_t seed = 0;
    int ckpt_tick = DEFAULT_CKPT_TICK;
    std::unique_ptr<CommunicativeContinuum> agent;
    std::mt19937_64 partner_rng;
    std::vector<PartnerEvent> pending_events;

    explicit CkptBundle(uint64_t sd, int ct)
        : seed(sd),
          ckpt_tick(ct),
          agent(std::make_unique<CommunicativeContinuum>(sd, true)),
          partner_rng(splitmix64(sd ^ 0xA479E4ULL)) {}

    void save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open ckpt save: " + path);
        write_pod(ofs, seed);
        write_pod(ofs, ckpt_tick);
        agent->serialize_base(ofs);
        write_rng(ofs, partner_rng);
        uint32_t np = static_cast<uint32_t>(pending_events.size());
        write_pod(ofs, np);
        for (const auto& pe : pending_events) {
            write_pod(ofs, pe.arrive_tick);
            for (float v : pe.x_resp) write_pod(ofs, v);
        }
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
        b.agent->deserialize_base(ifs);
        read_rng(ifs, b.partner_rng);
        uint32_t np = 0;
        read_pod(ifs, np);
        if (np > (1u << 16)) throw std::runtime_error("Invalid pending_events count");
        b.pending_events.resize(np);
        for (uint32_t i = 0; i < np; ++i) {
            read_pod(ifs, b.pending_events[i].arrive_tick);
            for (float& v : b.pending_events[i].x_resp) read_pod(ifs, v);
        }
        return b;
    }
};

static CkptBundle run_contingent_until_ckpt(uint64_t seed, int ckpt_tick) {
    SensoryWorld world(seed);
    CkptBundle b(seed, ckpt_tick);
    size_t ptr = 0;
    for (int t = 0; t < ckpt_tick; ++t) {
        std::array<float, D_IN> x_in = world.make_env_input(t);
        while (ptr < b.pending_events.size() && b.pending_events[ptr].arrive_tick < t) ptr++;
        while (ptr < b.pending_events.size() && b.pending_events[ptr].arrive_tick == t) {
            for (int d = 0; d < D_IN; ++d) x_in[d] += b.pending_events[ptr].x_resp[d];
            ptr++;
        }
        EmitStep st = b.agent->step_tick(x_in.data(), false);
        if (st.emitted && t < T_DEV) {
            int dt = 2 + static_cast<int>(b.partner_rng() % 3);
            int arr = t + dt;
            if (arr < T_DEV) {
                b.pending_events.push_back(
                    {arr, world.make_contingent_response(st.u_comm, world.ctx_schedule[t], b.partner_rng)});
            }
        }
    }
    if (ptr > 0) {
        b.pending_events.erase(b.pending_events.begin(), b.pending_events.begin() + static_cast<std::ptrdiff_t>(ptr));
    }
    return b;
}

static std::vector<int> run_contingent_from_ckpt(CkptBundle& b) {
    SensoryWorld world(b.seed);
    std::vector<int> actions;
    size_t ptr = 0;
    for (int t = b.ckpt_tick; t < T_TOTAL; ++t) {
        std::array<float, D_IN> x_in = world.make_env_input(t);
        while (ptr < b.pending_events.size() && b.pending_events[ptr].arrive_tick < t) ptr++;
        while (ptr < b.pending_events.size() && b.pending_events[ptr].arrive_tick == t) {
            for (int d = 0; d < D_IN; ++d) x_in[d] += b.pending_events[ptr].x_resp[d];
            ptr++;
        }
        EmitStep st = b.agent->step_tick(x_in.data(), false);
        actions.push_back(st.emitted ? 1 : 0);
        if (st.emitted && t < T_DEV) {
            int dt = 2 + static_cast<int>(b.partner_rng() % 3);
            int arr = t + dt;
            if (arr < T_DEV) {
                b.pending_events.push_back(
                    {arr, world.make_contingent_response(st.u_comm, world.ctx_schedule[t], b.partner_rng)});
            }
        }
    }
    return actions;
}

} // namespace so11e6

static void mean_sd(const std::vector<double>& v, double& m, double& s) {
    if (v.empty()) { m = 0.0; s = 0.0; return; }
    double sum = 0.0;
    for (double x : v) sum += x;
    m = sum / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    s = v.size() > 1 ? std::sqrt(sq / static_cast<double>(v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 216601;
    int n_roots = 4;
    std::string out_path;
    std::string ckpt_save_path;
    std::string ckpt_load_path;
    std::string ckpt_out_path;
    int ckpt_tick = so11e6::DEFAULT_CKPT_TICK;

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
        auto b = so11e6::run_contingent_until_ckpt(seed_start, ckpt_tick);
        b.save(ckpt_save_path);
        return b.agent->is_finite_state() ? 0 : 2;
    }

    if (!ckpt_load_path.empty()) {
        auto b = so11e6::CkptBundle::load(ckpt_load_path);
        auto acts = so11e6::run_contingent_from_ckpt(b);
        if (!ckpt_out_path.empty()) {
            std::ofstream ofs(ckpt_out_path, std::ios::binary);
            if (!ofs) throw std::runtime_error("Cannot open ckpt_out: " + ckpt_out_path);
            uint32_t na = static_cast<uint32_t>(acts.size());
            so11e6::write_pod(ofs, na);
            if (na > 0) ofs.write(reinterpret_cast<const char*>(acts.data()), static_cast<std::streamsize>(na) * sizeof(int));
            b.agent->serialize_base(ofs);
            if (!ofs) throw std::runtime_error("Failed writing ckpt_out: " + ckpt_out_path);
        }
        return b.agent->is_finite_state() ? 0 : 3;
    }

    auto t0 = std::chrono::steady_clock::now();

    // Separate-OS-process checkpoint verification
    int ckpt_exact_roots = 0;
    double ckpt_max_abs_diff = 0.0;
    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        auto b_full = so11e6::run_contingent_until_ckpt(sd, ckpt_tick);
        auto acts_full = so11e6::run_contingent_from_ckpt(b_full);

        std::string ck = "/tmp/so11_e6_ck_" + std::to_string(sd) + ".bin";
        std::string ro = "/tmp/so11_e6_ro_" + std::to_string(sd) + ".bin";
        auto b_sp = so11e6::run_contingent_until_ckpt(sd, ckpt_tick);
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
                so11e6::read_pod(ifs, na);
                std::vector<int> acts_sp(na);
                if (na > 0 && !ifs.read(reinterpret_cast<char*>(acts_sp.data()), static_cast<std::streamsize>(na) * sizeof(int))) {
                    ok = false;
                }
                so11e6::CommunicativeContinuum m_loaded(sd, true);
                if (ok) {
                    m_loaded.deserialize_base(ifs);
                    if (!ifs) ok = false;
                }
                if (ok) {
                    if (acts_sp.size() != acts_full.size()) ok = false;
                    for (size_t i = 0; ok && i < acts_sp.size(); ++i) {
                        if (acts_sp[i] != acts_full[i]) ok = false;
                    }
                    double diff = b_full.agent->max_abs_diff_base(m_loaded);
                    ckpt_max_abs_diff = std::max(ckpt_max_abs_diff, diff);
                    if (diff > 0.0) ok = false;
                }
            }
        }
        std::remove(ck.c_str());
        std::remove(ro.c_str());
        if (ok) ckpt_exact_roots++;
    }

    std::vector<so11e6::ArmId> arms = {
        so11e6::ARM_SC11_COMM_CONTINGENT,
        so11e6::ARM_SC11_COMM_YOKED,
        so11e6::ARM_SC11_COMM_UNRESPONSIVE,
        so11e6::ARM_SC11_COMM_AVERSIVE,
        so11e6::ARM_SC11_COMM_NO_SENSORY_LOOP,
        so11e6::ARM_SC11_WHOLE_MIND_DECODER_CONTROL,
        so11e6::ARM_RANDOM_BABBLE_BASELINE
    };

    // First run CONTINGENT per seed to capture exact partner responses for YOKED twin
    std::vector<std::vector<so11e6::PartnerEvent>> contingent_logs(n_roots);
    std::map<so11e6::ArmId, std::vector<so11e6::SeedMetrics>> all_res;

    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        auto m_cont = so11e6::run_single_ecology(so11e6::ARM_SC11_COMM_CONTINGENT,
                                                 so11e6::ECO_CONTINGENT, sd,
                                                 nullptr, &contingent_logs[r]);
        // Also measure aversive twin quiet rate for SC11_COMM_CONTINGENT's architecture
        auto m_av_ref = so11e6::run_single_ecology(so11e6::ARM_SC11_COMM_AVERSIVE,
                                                   so11e6::ECO_AVERSIVE, sd, nullptr, nullptr);
        m_cont.aversive_quiet_rate = m_av_ref.quiet_rate_novel;
        all_res[so11e6::ARM_SC11_COMM_CONTINGENT].push_back(m_cont);
    }

    for (auto arm : arms) {
        if (arm == so11e6::ARM_SC11_COMM_CONTINGENT) continue;
        for (int r = 0; r < n_roots; ++r) {
            uint64_t sd = seed_start + static_cast<uint64_t>(r);
            so11e6::EcologyMode eco = so11e6::arm_ecology(arm);
            std::vector<so11e6::PartnerEvent> yoked_sched;
            const std::vector<so11e6::PartnerEvent>* yptr = nullptr;
            if (arm == so11e6::ARM_SC11_COMM_YOKED) {
                yoked_sched = so11e6::build_yoked_schedule(contingent_logs[r], sd);
                yptr = &yoked_sched;
            }
            auto m = so11e6::run_single_ecology(arm, eco, sd, yptr, nullptr);

            // For non-plastic / baseline arms, also evaluate in ECO_AVERSIVE to test disposition adaptation
            if (arm == so11e6::ARM_SC11_WHOLE_MIND_DECODER_CONTROL ||
                arm == so11e6::ARM_RANDOM_BABBLE_BASELINE) {
                auto m_av = so11e6::run_single_ecology(arm, so11e6::ECO_AVERSIVE, sd, nullptr, nullptr);
                m.aversive_quiet_rate = m_av.quiet_rate_novel;
            } else {
                m.aversive_quiet_rate = m.quiet_rate_novel;
            }
            all_res[arm].push_back(m);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    std::printf("\nEXP-0012 SO-11 Thrust 6 (I25) — Adaptive Communicative Region R_comm (T=%d) | Seeds=%llu..%llu (n=%d) | ckpt_os=%d/%d (diff=%.1e) | %.2fs\n",
                so11e6::T_TOTAL, (unsigned long long)seed_start,
                (unsigned long long)(seed_start + static_cast<uint64_t>(n_roots - 1)), n_roots,
                ckpt_exact_roots, n_roots, ckpt_max_abs_diff, elapsed_s);
    std::printf("%-31s | %6s %6s | %6s %5s | %6s %6s %6s | %6s %6s %6s | %s\n",
                "ARM", "DEV_RT", "LATE_R", "SPEC", "MI_B",
                "SF_E", "SF_L", "SF_BST", "NOV_RT", "QT_NOV", "AV_QT", "FIN");
    std::printf("%s\n", std::string(118, '-').c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"EXP0012_SO11_E6_COMMUNICATIVE_REGION\",\n";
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
        double dr_m, dr_s, lr_m, lr_s, sp_m, sp_s, mi_m, mi_s;
        double sfe_m, sfe_s, sfl_m, sfl_s, sfb_m, sfb_s, sfd_m, sfd_s;
        double nr_m, nr_s, qn_m, qn_s, aq_m, aq_s, pc_m, pc_s;

        mean_sd(ext([](const auto& x){ return x.dev_comm_rate; }), dr_m, dr_s);
        mean_sd(ext([](const auto& x){ return x.dev_late_rate; }), lr_m, lr_s);
        mean_sd(ext([](const auto& x){ return x.contingent_spec; }), sp_m, sp_s);
        mean_sd(ext([](const auto& x){ return x.contingent_mi_bits; }), mi_m, mi_s);
        mean_sd(ext([](const auto& x){ return x.still_face_early_rate; }), sfe_m, sfe_s);
        mean_sd(ext([](const auto& x){ return x.still_face_late_rate; }), sfl_m, sfl_s);
        mean_sd(ext([](const auto& x){ return x.still_face_burst_ratio; }), sfb_m, sfb_s);
        mean_sd(ext([](const auto& x){ return x.still_face_burst_delta; }), sfd_m, sfd_s);
        mean_sd(ext([](const auto& x){ return x.novel_comm_rate; }), nr_m, nr_s);
        mean_sd(ext([](const auto& x){ return x.quiet_rate_novel; }), qn_m, qn_s);
        mean_sd(ext([](const auto& x){ return x.aversive_quiet_rate; }), aq_m, aq_s);
        mean_sd(ext([](const auto& x){ return x.partner_contingent_corr; }), pc_m, pc_s);

        bool fin = true;
        for (const auto& x : res) if (!x.is_finite) fin = false;

        std::printf("%-31s | %6.4f %6.4f | %6.3f %5.3f | %6.4f %6.4f %5.2fx | %6.4f %6.4f %6.4f | %s\n",
                    so11e6::arm_name(arm).c_str(),
                    dr_m, lr_m, sp_m, mi_m,
                    sfe_m, sfl_m, sfb_m, nr_m, qn_m, aq_m, fin ? "OK" : "NaN");

        js << "    \"" << so11e6::arm_name(arm) << "\": {\n";
        js << "      \"dev_comm_rate_mean\": " << dr_m << ", \"dev_comm_rate_sd\": " << dr_s << ",\n";
        js << "      \"dev_late_rate_mean\": " << lr_m << ", \"dev_late_rate_sd\": " << lr_s << ",\n";
        js << "      \"contingent_spec_mean\": " << sp_m << ", \"contingent_spec_sd\": " << sp_s << ",\n";
        js << "      \"contingent_mi_bits_mean\": " << mi_m << ", \"contingent_mi_bits_sd\": " << mi_s << ",\n";
        js << "      \"still_face_early_rate_mean\": " << sfe_m << ",\n";
        js << "      \"still_face_late_rate_mean\": " << sfl_m << ",\n";
        js << "      \"still_face_burst_ratio_mean\": " << sfb_m << ", \"still_face_burst_ratio_sd\": " << sfb_s << ",\n";
        js << "      \"still_face_burst_delta_mean\": " << sfd_m << ", \"still_face_burst_delta_sd\": " << sfd_s << ",\n";
        js << "      \"novel_comm_rate_mean\": " << nr_m << ", \"novel_comm_rate_sd\": " << nr_s << ",\n";
        js << "      \"quiet_rate_novel_mean\": " << qn_m << ", \"quiet_rate_novel_sd\": " << qn_s << ",\n";
        js << "      \"aversive_quiet_rate_mean\": " << aq_m << ", \"aversive_quiet_rate_sd\": " << aq_s << ",\n";
        js << "      \"partner_contingent_corr_mean\": " << pc_m << ",\n";
        js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            const auto& x = res[r];
            js << "{\"seed\":" << x.seed
               << ",\"dev_rate\":" << x.dev_comm_rate
               << ",\"dev_late\":" << x.dev_late_rate
               << ",\"spec\":" << x.contingent_spec
               << ",\"mi_bits\":" << x.contingent_mi_bits
               << ",\"sf_early\":" << x.still_face_early_rate
               << ",\"sf_late\":" << x.still_face_late_rate
               << ",\"sf_burst\":" << x.still_face_burst_ratio
               << ",\"sf_delta\":" << x.still_face_burst_delta
               << ",\"novel_rate\":" << x.novel_comm_rate
               << ",\"quiet_novel\":" << x.quiet_rate_novel
               << ",\"av_quiet\":" << x.aversive_quiet_rate
               << ",\"p_corr\":" << x.partner_contingent_corr
               << ",\"dev_n\":" << x.total_dev_emits
               << ",\"sf_n\":" << x.total_sf_emits
               << ",\"tr_n\":" << x.total_tr_emits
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
