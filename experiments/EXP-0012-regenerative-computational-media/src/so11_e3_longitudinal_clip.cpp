// SO-11 Thrust 3: Longitudinal Real-Perception Inner-Life Observatory (T=50,000 / T=100,000)
//
// Directly closes EXP-0012 SO-10 E58 caveats:
//   1. Strictly disjoint TRAIN photographs vs HELD-OUT TEST photographs per known entity/superclass
//      (zero exemplar overlap!) + 5 strictly disjoint HELD-OUT STRANGER superclasses (never seen in training).
//   2. Standard multiclass open-set Macro-F1 (penalizing misassigned known IDs in BOTH precision and recall),
//      Stranger False-Positive Rate (stranger_fp), and Cross-Entity Silent Association Accuracy (silent_assoc_acc).
//   3. Unscheduled irregular quiet intervals (~80% Poisson/bursty silence, ZERO is_night flag passed to medium).
//   4. "Same Photograph, Two Histories" Real-CLIP Endogenous Divergence (same_photo_twin_div) on unseen held-out photos
//      plus unrelated-entity specificity control (twin_unrel_div).
//   5. Longitudinal neural health (act_early, act_mid, act_late, quiet_frac, dead_frac, seize_frac)
//      and separate-OS-process byte-exact mid-life binary checkpointing (diff == 0.0).
//
// 6 Fairly Matched Arms:
//   0. SC11_LONGITUDINAL_EI       (Local E/I + fatigue + DG mean-sub/whitening + 3-mod mood + STC, NO night flag)
//   1. SC11_NO_SILENT_PLAST       (Same medium, plasticity frozen during quiet gaps)
//   2. SC11_NO_MOOD               (Slow functional mood mu_mood clamped to 0)
//   3. KNN_EPISODIC_STORE         (Exact k-NN cosine retrieval over stored waking exemplars + recency decay)
//   4. ONLINE_PROTOTYPE_CENTROID  (Online running class centroids + linear/cosine readout)
//   5. ONLINE_MLP_EWC             (512 -> 192 ReLU -> 15 + valence + lateral association with diagonal EWC)
//
// Build (strict C++20):
//   g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e3_longitudinal_clip.cpp -o build/so11_e3_longitudinal_clip
//   clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e3_longitudinal_clip.cpp -o build/so11_e3_longitudinal_clip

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
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace so11e3 {

constexpr int D_IN = 512;
constexpr int N_ALL_CLASSES = 20;
constexpr int N_KNOWN = 15;
constexpr int N_STRANGER = 5;
constexpr int N_PAIRS = 5; // 5 bonded pairs (entities 0..9)

// SC11 Local E/I Sheet Geometry (NO global k-WTA)
constexpr int GRID_H = 20;
constexpr int GRID_W = 20;
constexpr int N_NEURONS = GRID_H * GRID_W; // 400

constexpr int H_MLP = 192;
constexpr int KNN_CAP = 2048;

static const std::string PINNED_SINGLE_SHA =
    "1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc";

enum class ArmMode : int32_t {
    SC11_LONGITUDINAL_EI = 0,
    SC11_NO_SILENT_PLAST = 1,
    SC11_NO_MOOD = 2,
    KNN_EPISODIC_STORE = 3,
    ONLINE_PROTOTYPE_CENTROID = 4,
    ONLINE_MLP_EWC = 5,
    N_ARMS = 6
};

static std::string arm_name(ArmMode m) {
    switch (m) {
        case ArmMode::SC11_LONGITUDINAL_EI: return "SC11_LONGITUDINAL_EI";
        case ArmMode::SC11_NO_SILENT_PLAST: return "SC11_NO_SILENT_PLAST";
        case ArmMode::SC11_NO_MOOD: return "SC11_NO_MOOD";
        case ArmMode::KNN_EPISODIC_STORE: return "KNN_EPISODIC_STORE";
        case ArmMode::ONLINE_PROTOTYPE_CENTROID: return "ONLINE_PROTOTYPE_CENTROID";
        case ArmMode::ONLINE_MLP_EWC: return "ONLINE_MLP_EWC";
        default: return "UNKNOWN";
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

struct FastRNG {
    uint64_t s;
    explicit FastRNG(uint64_t seed = 1) : s(splitmix64(seed)) {}
    inline uint64_t next_u64() {
        s = splitmix64(s);
        return s;
    }
    inline float uniform01() {
        return static_cast<float>((next_u64() >> 11) * (1.0 / 9007199254740992.0));
    }
    inline int uniform_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
    inline float normal01() {
        float u1 = std::max(1e-7f, uniform01());
        float u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static inline float vec_norm(const float* v, int n) {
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

template <typename Container>
static bool all_finite(const Container& c) {
    for (float x : c) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

template <size_t N>
static void softmax_probs(const std::array<float, N>& logits, std::array<float, N>& probs) {
    float mx = logits[0];
    for (size_t i = 1; i < N; ++i) mx = std::max(mx, logits[i]);
    double sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        probs[i] = std::exp(clampf(logits[i] - mx, -20.0f, 20.0f));
        sum += probs[i];
    }
    float inv = 1.0f / static_cast<float>(std::max(1e-12, sum));
    for (size_t i = 0; i < N; ++i) probs[i] *= inv;
}

// ============================================================================
// Binary Serialization Helpers
// ============================================================================
template <typename T>
static void write_pod(std::ofstream& ofs, const T& val) {
    ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
static void read_pod(std::ifstream& ifs, T& val) {
    ifs.read(reinterpret_cast<char*>(&val), sizeof(T));
}

template <typename T>
static void write_vec(std::ofstream& ofs, const std::vector<T>& v) {
    uint64_t n = v.size();
    write_pod(ofs, n);
    if (n > 0) ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
}

template <typename T>
static void read_vec(std::ifstream& ifs, std::vector<T>& v) {
    uint64_t n = 0;
    read_pod(ifs, n);
    v.resize(static_cast<size_t>(n));
    if (n > 0) ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
}

// ============================================================================
// Fail-Closed SHA-256 & CIFAR-100 Binary Loader
// ============================================================================
static std::string sha256_file_hex(const std::string& path) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "";
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    uint64_t bitlen = static_cast<uint64_t>(data.size()) * 8ULL;
    data.push_back(0x80);
    while ((data.size() % 64) != 56) data.push_back(0x00);
    for (int i = 7; i >= 0; --i) data.push_back(static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFF));
    auto rotr = [](uint32_t x, int n) -> uint32_t { return (x >> n) | (x << (32 - n)); };
    for (size_t off = 0; off < data.size(); off += 64) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(data[off + i * 4]) << 24) |
                   (static_cast<uint32_t>(data[off + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(data[off + i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(data[off + i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::ostringstream oss;
    for (int i = 0; i < 8; ++i) oss << std::hex << std::setw(8) << std::setfill('0') << h[i];
    return oss.str();
}

struct ClipBank {
    std::vector<std::vector<std::array<float, D_IN>>> train_vecs;
    std::vector<std::vector<std::array<float, D_IN>>> test_vecs;
    std::string sha256;

    void load_fail_closed(const std::string& path, const std::string& expected_sha) {
        if (expected_sha.empty()) throw std::runtime_error("FAIL-CLOSED: Empty expected SHA-256 for " + path);
        sha256 = sha256_file_hex(path);
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open " + path);
        if (sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch for " + path + " got=" + sha256);
        }
        std::ifstream ifs(path, std::ios::binary);
        int32_t n = 0, d = 0;
        ifs.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&d), sizeof(int32_t));
        if (!ifs || n <= 0 || d != D_IN) {
            throw std::runtime_error("FAIL-CLOSED: Invalid header in " + path);
        }
        std::vector<float> flat(static_cast<size_t>(n) * d);
        std::vector<int32_t> labels(n);
        std::vector<uint8_t> is_train(n);
        ifs.read(reinterpret_cast<char*>(flat.data()), flat.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(labels.data()), labels.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(is_train.data()), is_train.size() * sizeof(uint8_t));
        if (!ifs) throw std::runtime_error("FAIL-CLOSED: Truncated binary " + path);

        train_vecs.assign(N_ALL_CLASSES, {});
        test_vecs.assign(N_ALL_CLASSES, {});
        for (int i = 0; i < n; ++i) {
            int lbl = labels[i];
            if (lbl < 0 || lbl >= N_ALL_CLASSES) throw std::runtime_error("FAIL-CLOSED: Label out of range");
            std::array<float, D_IN> v{};
            for (int j = 0; j < D_IN; ++j) {
                v[j] = flat[static_cast<size_t>(i) * D_IN + j];
                if (!std::isfinite(v[j])) throw std::runtime_error("FAIL-CLOSED: Non-finite float in " + path);
            }
            l2_normalize(v.data(), D_IN);
            if (is_train[i]) train_vecs[lbl].push_back(v);
            else test_vecs[lbl].push_back(v);
        }
        for (int c = 0; c < N_ALL_CLASSES; ++c) {
            if (train_vecs[c].empty() || test_vecs[c].empty()) {
                throw std::runtime_error("FAIL-CLOSED: Empty split for class " + std::to_string(c));
            }
        }
    }
};

// ============================================================================
// Common Probe & Agent Interface
// ============================================================================
struct TwinProbeOutput {
    int action = 1;      // 0 = ABSTAIN/AVOID, 1 = INVESTIGATE, 2 = APPROACH
    bool broadcast = false;
    float val_score = 0.0f;
    float uncert_score = 0.0f;
};

struct HealthSnapshot {
    double act_early = 0.0;
    double act_mid = 0.0;
    double act_late = 0.0;
    double quiet_frac = 0.0;
    double dead_frac = 0.0;
    double seize_frac = 0.0;
};

class ILongitudinalAgent {
public:
    virtual ~ILongitudinalAgent() = default;

    // Single unified continuous tick (NO is_night flag!).
    virtual void step(const float* x_in, int entity_id, float valence_obs,
                      float conflict_obs, bool has_valence, int t_curr) = 0;

    // Open-set prediction on held-out photo (plasticity frozen): returns [0..N_KNOWN-1] or N_KNOWN = STRANGER
    virtual int predict_entity(const float* x_in, float& out_conf) const = 0;

    // Cross-entity associative recall on held-out photo (plasticity frozen)
    virtual int predict_assoc_partner(const float* x_in, int cue_entity) const = 0;

    // Twin-fork endogenous response probe on held-out photo (plasticity frozen)
    virtual TwinProbeOutput probe_twin_response(const float* x_in) const = 0;

    virtual std::unique_ptr<ILongitudinalAgent> clone_agent() const = 0;
    virtual HealthSnapshot get_health() const = 0;
    virtual bool verify_finite() const = 0;
};

// ============================================================================
// 1. SC11_LONGITUDINAL_EI (and ablations NO_SILENT_PLAST, NO_MOOD)
// ============================================================================
class SC11LongitudinalEI : public ILongitudinalAgent {
public:
    ArmMode mode;
    bool allow_silent_plast = true;
    bool allow_mood = true;

    FastRNG rng{1};

    // Toroidal local inhibitory neighborhoods (NO global k-WTA)
    std::vector<std::vector<int>> inh_nbrs;

    // Online DG Mean-Subtraction + Symmetric Bounded Anti-Hebbian Whitening
    std::array<float, D_IN> mu_in{};
    std::vector<float> W_whiten; // [D_IN x D_IN]
    int dg_count = 0;

    // Feedforward sensory weights & metaplastic STC protection
    std::vector<float> W_in;       // [N_NEURONS x D_IN]
    std::vector<float> omega_stc;  // [N_NEURONS] metaplastic stability tag

    // Two-compartment STC Recurrent Attractor & Lateral Association
    std::vector<float> W_attr_cons; // [N_NEURONS x N_NEURONS]
    std::vector<float> W_attr_fast; // [N_NEURONS x N_NEURONS]
    std::vector<float> tag_attr;    // [N_NEURONS x N_NEURONS]

    std::vector<float> W_lat_cons;  // [N_NEURONS x N_NEURONS]
    std::vector<float> W_lat_fast;  // [N_NEURONS x N_NEURONS]
    std::vector<float> tag_lat;     // [N_NEURONS x N_NEURONS]

    // Readouts (entity identity & endogenous value)
    std::vector<float> W_id;        // [N_KNOWN x N_NEURONS]
    std::vector<float> b_id;        // [N_KNOWN]
    std::vector<float> w_val;       // [N_NEURONS]

    // Fast/Medium/Slow neural states & 3-timescale functional mood
    std::vector<float> a_curr;      // [N_NEURONS]
    std::vector<float> a_trace;     // [N_NEURONS] short residual trace for sequential t-1 -> t co-experience
    std::vector<float> f_fat;       // [N_NEURONS] intrinsic firing fatigue
    std::vector<float> theta_homeo; // [N_NEURONS] homeostatic threshold
    std::vector<float> e_exc;       // [N_NEURONS] intrinsic excitability tag
    std::vector<float> rate_ema;    // [N_NEURONS] long-run firing rate EMA
    std::vector<float> h_gw;        // [N_NEURONS] broadcast habituation

    // 3-timescale functional neuromodulation
    float nu_NE = 0.0f;   // fast arousal / conflict / novelty
    float nu_DA = 0.0f;   // medium coherence / STC capture gate
    float mu_mood = 0.0f; // slow tonic disposition / functional mood
    float val_prev_tick = 0.0f; // residual value across silent replay transitions

    // Calibrated EMA in-distribution familiarity stats (zero stranger leakage)
    float fam_ema = 0.25f;
    float fam_var_ema = 0.005f;
    int fam_cnt = 0;

    // Longitudinal health accumulators
    double act_early_sum = 0.0; int act_early_cnt = 0;
    double act_mid_sum = 0.0;   int act_mid_cnt = 0;
    double act_late_sum = 0.0;  int act_late_cnt = 0;
    int silent_ticks_total = 0;
    int silent_quiet_ticks = 0;
    int t_horizon_ref = 50000;

    SC11LongitudinalEI() = default;

    SC11LongitudinalEI(ArmMode m, uint64_t seed, int horizon)
        : mode(m),
          allow_silent_plast(m != ArmMode::SC11_NO_SILENT_PLAST),
          allow_mood(m != ArmMode::SC11_NO_MOOD),
          rng(seed ^ 0x5C11E3ULL),
          t_horizon_ref(horizon) {
        inh_nbrs.resize(N_NEURONS);
        for (int i = 0; i < N_NEURONS; ++i) {
            int r1 = i / GRID_W, c1 = i % GRID_W;
            for (int j = 0; j < N_NEURONS; ++j) {
                if (i == j) continue;
                int r2 = j / GRID_W, c2 = j % GRID_W;
                int dr = std::abs(r1 - r2);
                int dc = std::abs(c1 - c2);
                dr = std::min(dr, GRID_H - dr);
                dc = std::min(dc, GRID_W - dc);
                if (dr * dr + dc * dc <= 9) inh_nbrs[i].push_back(j);
            }
        }

        mu_in.fill(0.0f);
        W_whiten.assign(static_cast<size_t>(D_IN) * D_IN, 0.0f);

        W_in.resize(static_cast<size_t>(N_NEURONS) * D_IN);
        for (int i = 0; i < N_NEURONS; ++i) {
            float* wi = &W_in[static_cast<size_t>(i) * D_IN];
            for (int c = 0; c < D_IN; ++c) wi[c] = rng.normal01();
            l2_normalize(wi, D_IN);
        }
        omega_stc.assign(N_NEURONS, 0.0f);

        size_t nn = static_cast<size_t>(N_NEURONS) * N_NEURONS;
        W_attr_cons.assign(nn, 0.0f);
        W_attr_fast.assign(nn, 0.0f);
        tag_attr.assign(nn, 0.0f);

        W_lat_cons.assign(nn, 0.0f);
        W_lat_fast.assign(nn, 0.0f);
        tag_lat.assign(nn, 0.0f);

        W_id.assign(static_cast<size_t>(N_KNOWN) * N_NEURONS, 0.0f);
        b_id.assign(N_KNOWN, 0.0f);
        w_val.assign(N_NEURONS, 0.0f);

        a_curr.assign(N_NEURONS, 0.0f);
        a_trace.assign(N_NEURONS, 0.0f);
        f_fat.assign(N_NEURONS, 0.0f);
        theta_homeo.assign(N_NEURONS, 0.0f);
        e_exc.assign(N_NEURONS, 0.03f);
        rate_ema.assign(N_NEURONS, 0.06f);
        h_gw.assign(N_NEURONS, 0.0f);
    }

    void dg_preprocess(const float* x_raw, std::array<float, D_IN>& x_dg, bool update_stats) {
        std::array<float, D_IN> xc{};
        float mu_scale = (dg_count > 10) ? 0.65f : 0.0f;
        for (int i = 0; i < D_IN; ++i) xc[i] = x_raw[i] - mu_scale * mu_in[i];
        for (int i = 0; i < D_IN; ++i) {
            float wy = dot_vec(&W_whiten[static_cast<size_t>(i) * D_IN], xc.data(), D_IN);
            x_dg[i] = xc[i] - 0.14f * wy;
        }
        l2_normalize(x_dg.data(), D_IN);

        if (update_stats) {
            dg_count++;
            float eta_mu = 0.002f;
            for (int i = 0; i < D_IN; ++i) {
                mu_in[i] = (1.0f - eta_mu) * mu_in[i] + eta_mu * x_raw[i];
            }
            if (dg_count < 2000 || (dg_count & 3) == 0) {
                const float eta_w = 0.0008f;
                const float decay_w = 0.006f;
                for (int i = 0; i < D_IN; ++i) {
                    float xi = x_dg[i];
                    float* row = &W_whiten[static_cast<size_t>(i) * D_IN];
                    for (int j = 0; j < D_IN; ++j) {
                        if (i == j) continue;
                        row[j] = clampf((1.0f - decay_w) * row[j] + eta_w * (xi * x_dg[j]), -0.05f, 0.05f);
                    }
                }
            }
        }
    }

    void dg_preprocess_const(const float* x_raw, std::array<float, D_IN>& x_dg) const {
        std::array<float, D_IN> xc{};
        float mu_scale = (dg_count > 10) ? 0.65f : 0.0f;
        for (int i = 0; i < D_IN; ++i) xc[i] = x_raw[i] - mu_scale * mu_in[i];
        for (int i = 0; i < D_IN; ++i) {
            float wy = dot_vec(&W_whiten[static_cast<size_t>(i) * D_IN], xc.data(), D_IN);
            x_dg[i] = xc[i] - 0.14f * wy;
        }
        l2_normalize(x_dg.data(), D_IN);
    }

    // Local E/I competition + fatigue settling (ZERO global k-WTA / sorting)
    void settle_ei(const float* x_dg, bool has_input, int n_substeps,
                   std::vector<float>& a_out, float& out_max_ff) const {
        std::array<float, N_NEURONS> s_ff{};
        out_max_ff = 0.0f;
        float s_ff_mean = 0.0f;
        float s_ff_std = 0.0f;
        if (has_input) {
            double sm = 0.0, sm2 = 0.0;
            for (int i = 0; i < N_NEURONS; ++i) {
                s_ff[i] = dot_vec(&W_in[static_cast<size_t>(i) * D_IN], x_dg, D_IN);
                if (s_ff[i] > out_max_ff) out_max_ff = s_ff[i];
                sm += s_ff[i];
                sm2 += static_cast<double>(s_ff[i]) * s_ff[i];
            }
            s_ff_mean = static_cast<float>(sm / N_NEURONS);
            double var = std::max(0.0, sm2 / N_NEURONS - static_cast<double>(s_ff_mean) * s_ff_mean);
            s_ff_std = static_cast<float>(std::sqrt(var));
        }

        const float mood_eff = allow_mood ? mu_mood : 0.0f;
        const float gain_ne = 1.0f + 0.15f * nu_NE;
        const float ff_base = s_ff_mean + 0.45f * s_ff_std;

        std::array<float, N_NEURONS> a_work{};
        if (has_input) {
            for (int i = 0; i < N_NEURONS; ++i) {
                float d = s_ff[i] - ff_base;
                a_work[i] = (d > 0.0f) ? clampf(6.5f * d, 0.0f, 2.0f) : 0.0f;
            }
        } else {
            for (int i = 0; i < N_NEURONS; ++i) a_work[i] = a_out[i];
        }

        for (int step = 0; step < n_substeps; ++step) {
            double sum_a = 0.0;
            std::array<int, N_NEURONS> act_idx{};
            int n_act = 0;
            for (int i = 0; i < N_NEURONS; ++i) {
                sum_a += a_work[i];
                if (a_work[i] > 0.03f) act_idx[n_act++] = i;
            }
            float mean_a = static_cast<float>(sum_a / N_NEURONS);

            std::array<float, N_NEURONS> a_next{};
            for (int i = 0; i < N_NEURONS; ++i) {
                float loc_inh = 0.0f;
                for (int nb : inh_nbrs[i]) loc_inh += a_work[nb];
                loc_inh /= static_cast<float>(std::max<size_t>(1, inh_nbrs[i].size()));

                double rec_a = 0.0;
                double rec_l = 0.0;
                size_t row_off = static_cast<size_t>(i) * N_NEURONS;
                for (int k = 0; k < n_act; ++k) {
                    int j = act_idx[k];
                    float aj = a_work[j];
                    rec_a += (W_attr_cons[row_off + j] + W_attr_fast[row_off + j]) * aj;
                    rec_l += (W_lat_cons[row_off + j] + W_lat_fast[row_off + j]) * aj;
                }

                if (has_input) {
                    float ff_drive = std::max(0.0f, s_ff[i] - ff_base);
                    float commit_bias = (1.0f - omega_stc[i]) * 0.02f * nu_NE;
                    float exc = 7.2f * gain_ne * ff_drive + 0.15f * static_cast<float>(rec_a) +
                                0.03f * static_cast<float>(rec_l) + commit_bias + 0.006f * mood_eff;
                    float th_inh = (theta_homeo[i] > 0.0f) ? (0.45f * theta_homeo[i]) : (0.20f * theta_homeo[i]);
                    float inh = 1.00f * loc_inh + 2.45f * mean_a + th_inh + 0.02f * f_fat[i] + 0.025f;
                    a_next[i] = clampf(std::max(0.0f, exc - inh), 0.0f, 2.0f);
                } else {
                    // Subcritical rebound + lateral replay, strictly quenched by fatigue & homeostatic inhibition (Seize=0)
                    float reb = 0.50f * e_exc[i] * std::max(0.0f, 1.0f - 2.0f * f_fat[i]);
                    float exc = 0.62f * static_cast<float>(rec_a) + 0.68f * static_cast<float>(rec_l) + reb + 0.006f * mood_eff;
                    float th_inh = (theta_homeo[i] > 0.0f) ? (0.65f * theta_homeo[i]) : (0.04f * theta_homeo[i]);
                    float inh = 0.90f * loc_inh + 2.20f * mean_a + th_inh + 1.15f * f_fat[i] + 0.015f;
                    a_next[i] = clampf(std::tanh(2.0f * std::max(0.0f, exc - inh)), 0.0f, 1.0f);
                }
            }
            a_work = a_next;
        }
        for (int i = 0; i < N_NEURONS; ++i) a_out[i] = a_work[i];
    }

    void step(const float* x_in, int entity_id, float valence_obs,
              float conflict_obs, bool has_valence, int t_curr) override {
        bool has_input = (x_in != nullptr) && (vec_norm(x_in, D_IN) > 0.1f);
        bool plast_on = has_input || allow_silent_plast;

        std::array<float, D_IN> x_dg{};
        float max_ff = 0.0f;
        std::array<float, N_NEURONS> a_seed_norm{};
        float val_seed = 0.0f;
        bool has_seed = false;

        if (has_input) {
            dg_preprocess(x_in, x_dg, true);
            settle_ei(x_dg.data(), true, 3, a_curr, max_ff);
        } else {
            // Focal endogenous rebound sparks when rested -> 2 recurrent E/I cleanup/propagation steps
            bool any_active = false;
            for (int i = 0; i < N_NEURONS; ++i) {
                if (a_curr[i] > 0.05f) { any_active = true; break; }
            }
            if (!any_active) {
                for (int i = 0; i < N_NEURONS; ++i) {
                    float p_spark = 0.006f + 0.025f * std::max(0.0f, e_exc[i] - 0.04f);
                    if (f_fat[i] < 0.10f && rate_ema[i] < 0.14f && rng.uniform01() < p_spark) {
                        a_curr[i] = 0.75f * (0.4f + 0.6f * e_exc[i]);
                    }
                }
            }
            float sn = vec_norm(a_curr.data(), N_NEURONS);
            if (sn > 0.05f) {
                has_seed = true;
                for (int i = 0; i < N_NEURONS; ++i) a_seed_norm[i] = a_curr[i] / sn;
                val_seed = dot_vec(w_val.data(), a_seed_norm.data(), N_NEURONS);
            }
            settle_ei(nullptr, false, 2, a_curr, max_ff);
        }

        std::array<int, N_NEURONS> act{};
        int n_act = 0;
        double sum_a2 = 0.0;
        for (int i = 0; i < N_NEURONS; ++i) {
            sum_a2 += static_cast<double>(a_curr[i]) * a_curr[i];
            if (a_curr[i] > 0.05f) act[n_act++] = i;
        }
        double act_rate = static_cast<double>(n_act) / N_NEURONS;

        if (t_curr >= 0 && t_curr < t_horizon_ref) {
            if (t_curr < t_horizon_ref / 3) { act_early_sum += act_rate; act_early_cnt++; }
            else if (t_curr < (2 * t_horizon_ref) / 3) { act_mid_sum += act_rate; act_mid_cnt++; }
            else { act_late_sum += act_rate; act_late_cnt++; }
            if (!has_input) {
                silent_ticks_total++;
                if (act_rate < 0.025) silent_quiet_ticks++;
            }
        }

        for (int i = 0; i < N_NEURONS; ++i) {
            bool fired = (a_curr[i] > 0.05f);
            f_fat[i] = clampf(0.92f * f_fat[i] + 0.42f * a_curr[i], 0.0f, 1.8f);
            rate_ema[i] = 0.9985f * rate_ema[i] + 0.0015f * (fired ? 1.0f : 0.0f);
            h_gw[i] *= 0.992f;
            // Continuous BCM-like homeostatic firing-rate threshold adaptation (all ticks)
            float r_err = rate_ema[i] - 0.045f;
            float excess = std::max(0.0f, rate_ema[i] - 0.10f);
            theta_homeo[i] = clampf(theta_homeo[i] + 0.012f * r_err + 0.50f * excess * excess, -0.22f, 2.5f);
            if (!has_input) {
                // Membrane excitability relaxation is biophysical (not synaptic plasticity)
                e_exc[i] = 0.9985f * e_exc[i] + 0.0015f * 0.04f;
            }
            if (rate_ema[i] > 0.12f) {
                e_exc[i] = 0.98f * e_exc[i] + 0.02f * 0.04f;
            }
        }

        std::array<float, N_NEURONS> a_norm{};
        float norm_a = static_cast<float>(std::sqrt(sum_a2 + 1e-12));
        for (int i = 0; i < N_NEURONS; ++i) a_norm[i] = a_curr[i] / norm_a;

        std::array<float, N_KNOWN> logits{}, probs{};
        for (int c = 0; c < N_KNOWN; ++c) {
            logits[c] = b_id[c] + dot_vec(&W_id[static_cast<size_t>(c) * N_NEURONS], a_norm.data(), N_NEURONS);
        }
        softmax_probs(logits, probs);
        float val_pred = dot_vec(w_val.data(), a_norm.data(), N_NEURONS);

        double attr_energy = 0.0;
        for (int k1 = 0; k1 < n_act; ++k1) {
            int i = act[k1];
            size_t row = static_cast<size_t>(i) * N_NEURONS;
            for (int k2 = k1 + 1; k2 < n_act; ++k2) {
                int j = act[k2];
                attr_energy += a_norm[i] * a_norm[j] * (W_attr_cons[row + j] + W_attr_fast[row + j]);
            }
        }

        // 3-Timescale Neuromodulation
        float conf_drive = has_input ? (has_valence ? conflict_obs : std::max(0.0f, 0.30f - max_ff)) : 0.0f;
        float coh_drive = clampf(static_cast<float>(attr_energy) * 1.2f + (has_valence && valence_obs > 0.0f ? 0.5f : 0.0f), 0.0f, 1.5f);
        nu_NE = clampf(0.88f * nu_NE + 0.35f * conf_drive, 0.0f, 1.5f);
        nu_DA = clampf(0.95f * nu_DA + 0.25f * coh_drive, -0.3f, 1.5f);

        if (allow_mood) {
            float signed_val = has_valence ? valence_obs : (0.04f * val_pred * (n_act > 0 ? 1.0f : 0.0f));
            mu_mood = clampf(0.9995f * mu_mood + 0.0050f * signed_val - 0.0006f * std::max(0.0f, nu_NE - 0.45f), -1.0f, 1.0f);
        } else {
            mu_mood = 0.0f;
        }

        std::array<int, N_NEURONS> prev_act{};
        std::array<uint8_t, N_NEURONS> in_act{};
        in_act.fill(0);
        for (int k = 0; k < n_act; ++k) in_act[act[k]] = 1;
        int n_prev = 0;
        for (int j = 0; j < N_NEURONS; ++j) {
            if (a_trace[j] > 0.05f) prev_act[n_prev++] = j;
        }
        float trace_norm = vec_norm(a_trace.data(), N_NEURONS) + 1e-6f;

        if (has_input && entity_id >= 0 && entity_id < N_KNOWN) {
            // Gentle competitive Hebbian W_in adaptation (preserves multi-photo class facets)
            // Winner-sharpened competitive Hebbian W_in adaptation (specializes prototypes per class)
            float eta_in = 0.28f * (1.0f + 0.15f * nu_NE);
            for (int k = 0; k < n_act; ++k) {
                int i = act[k];
                float prot = 1.0f - 0.85f * omega_stc[i];
                float* wi = &W_in[static_cast<size_t>(i) * D_IN];
                float lr = eta_in * prot * a_norm[i] * a_norm[i];
                for (int d = 0; d < D_IN; ++d) wi[d] += lr * (x_dg[d] - wi[d]);
                l2_normalize(wi, D_IN);
                omega_stc[i] = clampf(omega_stc[i] + 0.003f * a_norm[i] * a_norm[i], 0.0f, 0.86f);
            }

            // Update W_id readout
            float lr_id = 0.85f;
            for (int c = 0; c < N_KNOWN; ++c) {
                float err = ((c == entity_id) ? 1.0f : 0.0f) - probs[c];
                float* row = &W_id[static_cast<size_t>(c) * N_NEURONS];
                for (int k = 0; k < n_act; ++k) {
                    int i = act[k];
                    float prot = 1.0f - 0.10f * omega_stc[i];
                    row[i] = clampf(row[i] * 0.9999f + lr_id * prot * err * a_norm[i], -8.0f, 8.0f);
                }
                b_id[c] = clampf(0.9995f * b_id[c] + 0.005f * err, -0.35f, 0.35f);
            }

            // Update calibrated EMA familiarity after W_id step when t_curr > 400
            if (t_curr > 400) {
                float max_p = *std::max_element(probs.begin(), probs.end());
                float fam = 0.75f * max_ff + 0.25f * max_p;
                fam_cnt++;
                if (fam_cnt <= 20) {
                    fam_ema = fam; fam_var_ema = 0.004f;
                } else {
                    float diff = fam - fam_ema;
                    fam_ema = 0.992f * fam_ema + 0.008f * fam;
                    fam_var_ema = 0.992f * fam_var_ema + 0.008f * diff * diff;
                }
            }

            if (has_valence) {
                float verr = valence_obs - val_pred;
                for (int k = 0; k < n_act; ++k) {
                    int i = act[k];
                    w_val[i] = clampf(w_val[i] + 0.35f * verr * a_norm[i], -3.0f, 3.0f);
                    e_exc[i] = clampf(e_exc[i] + 0.22f * (0.25f + std::abs(valence_obs)) * a_norm[i], 0.04f, 1.5f);
                }
            }

            // Bounded Oja-like fast attractor + tagging
            for (int k1 = 0; k1 < n_act; ++k1) {
                int i = act[k1];
                size_t ri = static_cast<size_t>(i) * N_NEURONS;
                for (int k2 = k1 + 1; k2 < n_act; ++k2) {
                    int j = act[k2];
                    size_t rj = static_cast<size_t>(j) * N_NEURONS;
                    float hebb = a_norm[i] * a_norm[j];
                    float dw = 0.14f * (hebb - 1.5f * W_attr_fast[ri + j] * (a_norm[i] * a_norm[i] + a_norm[j] * a_norm[j]));
                    W_attr_fast[ri + j] = clampf(W_attr_fast[ri + j] + dw, -0.25f, 0.25f);
                    W_attr_fast[rj + i] = W_attr_fast[ri + j];
                    tag_attr[ri + j] = clampf(tag_attr[ri + j] + 0.30f * hebb, 0.0f, 1.0f);
                    tag_attr[rj + i] = tag_attr[ri + j];
                }
            }

            // True centered-covariance sequential lateral association (LTP + LTD)
            if (n_prev > 0 && n_act > 0) {
                std::array<float, N_NEURONS> t_norm{};
                for (int k = 0; k < n_prev; ++k) {
                    int j = prev_act[k];
                    t_norm[j] = a_trace[j] / trace_norm;
                }
                const float c_thr = 0.025f;
                for (int k1 = 0; k1 < n_act; ++k1) {
                    int i = act[k1];
                    size_t ri = static_cast<size_t>(i) * N_NEURONS;
                    float ai_c = a_norm[i] - c_thr;
                    for (int j = 0; j < N_NEURONS; ++j) {
                        if (i == j) continue;
                        float tj_c = t_norm[j] - c_thr;
                        float co = ai_c * tj_c;
                        size_t rj = static_cast<size_t>(j) * N_NEURONS;
                        float eta_l = (co > 0.0f) ? 0.50f : 0.25f;
                        W_lat_fast[ri + j] = clampf(0.996f * W_lat_fast[ri + j] + eta_l * co, -0.45f, 0.55f);
                        W_lat_fast[rj + i] = clampf(0.996f * W_lat_fast[rj + i] + eta_l * co, -0.45f, 0.55f);
                        if (co > 0.0f) {
                            tag_lat[ri + j] = clampf(tag_lat[ri + j] + 0.70f * co, 0.0f, 1.0f);
                            tag_lat[rj + i] = clampf(tag_lat[rj + i] + 0.70f * co, 0.0f, 1.0f);
                        }
                    }
                }
                for (int k2 = 0; k2 < n_prev; ++k2) {
                    int j = prev_act[k2];
                    size_t rj = static_cast<size_t>(j) * N_NEURONS;
                    float tj_c = t_norm[j] - c_thr;
                    for (int i = 0; i < N_NEURONS; ++i) {
                        if (i == j || in_act[i]) continue;
                        float co = (-c_thr) * tj_c;
                        size_t ri = static_cast<size_t>(i) * N_NEURONS;
                        W_lat_fast[ri + j] = clampf(0.996f * W_lat_fast[ri + j] + 0.25f * co, -0.45f, 0.55f);
                        W_lat_fast[rj + i] = clampf(0.996f * W_lat_fast[rj + i] + 0.25f * co, -0.45f, 0.55f);
                    }
                }
            }
        }

        // Fast-tag passive trace decay & Turrigiano postsynaptic scaling
        if ((t_curr & 3) == 0) {
            const float fd4 = has_input ? std::pow(0.9965f, 4.0f) : std::pow(0.9980f, 4.0f);
            const float td4 = std::pow(0.9994f, 4.0f);
            for (size_t idx = 0; idx < W_attr_fast.size(); ++idx) {
                W_attr_fast[idx] *= fd4;
                W_lat_fast[idx] *= fd4;
                tag_attr[idx] *= td4;
                tag_lat[idx] *= td4;
                if (plast_on) W_lat_cons[idx] *= 0.99998f;
            }
            if (plast_on) {
                for (int i = 0; i < N_NEURONS; ++i) {
                    if (rate_ema[i] > 0.09f) {
                        float scale = clampf(1.0f - 0.05f * (rate_ema[i] - 0.09f), 0.92f, 1.0f);
                        size_t ri = static_cast<size_t>(i) * N_NEURONS;
                        for (int j = 0; j < N_NEURONS; ++j) {
                            W_attr_cons[ri + j] *= scale;
                            W_attr_fast[ri + j] *= scale;
                            W_lat_cons[ri + j] *= scale;
                            W_lat_fast[ri + j] *= scale;
                        }
                    }
                }
            }
        }

        // Synaptic Tagging & Capture (STC) consolidation during spontaneous silent replay bursts
        if (plast_on && n_act >= 2 && n_act <= 64 && (nu_DA > 0.06f || !has_input)) {
            float capture_rate = !has_input ? 0.30f : 0.01f;
            if (!has_input && (has_seed || n_prev >= 1)) {
                float v_src = (std::abs(val_seed) >= std::abs(val_prev_tick)) ? val_seed : val_prev_tick;
                if (std::abs(v_src) > 0.05f) {
                    float mood_sal = allow_mood ? (1.0f + 0.90f * std::abs(mu_mood)) : 0.45f;
                    float target_v = clampf(0.90f * v_src + (allow_mood ? 0.10f * mu_mood : 0.0f), -1.0f, 1.0f);
                    for (int k = 0; k < n_act; ++k) {
                        int i = act[k];
                        size_t ri = static_cast<size_t>(i) * N_NEURONS;
                        double lat_in = 0.0;
                        if (has_seed) {
                            for (int j = 0; j < N_NEURONS; ++j) {
                                if (i == j || a_seed_norm[j] <= 0.03f) continue;
                                float w = W_lat_cons[ri + j] + W_lat_fast[ri + j];
                                if (w > 0.0f) lat_in += w * a_seed_norm[j];
                            }
                        }
                        for (int k2 = 0; k2 < n_prev; ++k2) {
                            int j = prev_act[k2];
                            if (i == j) continue;
                            float w = W_lat_cons[ri + j] + W_lat_fast[ri + j];
                            if (w > 0.0f) lat_in += 0.8f * w * (a_trace[j] / trace_norm);
                        }
                        float gate = clampf(static_cast<float>(lat_in) * 3.0f, 0.0f, 1.0f);
                        if (gate > 0.03f) {
                            float verr_sil = target_v - val_pred;
                            w_val[i] = clampf(w_val[i] + 0.16f * mood_sal * gate * verr_sil * a_norm[i], -3.0f, 3.0f);
                        }
                    }
                }
            }
            for (int k1 = 0; k1 < n_act; ++k1) {
                int i = act[k1];
                size_t ri = static_cast<size_t>(i) * N_NEURONS;
                for (int k2 = 0; k2 < n_act; ++k2) {
                    if (k1 == k2) continue;
                    int j = act[k2];
                    float t_a = tag_attr[ri + j];
                    if (t_a > 0.01f && W_attr_fast[ri + j] > 0.0f) {
                        float delta_a = capture_rate * t_a * W_attr_fast[ri + j] * (1.0f - W_attr_cons[ri + j] / 0.22f);
                        W_attr_cons[ri + j] = clampf(W_attr_cons[ri + j] + delta_a, -0.22f, 0.22f);
                    }
                    float t_l = tag_lat[ri + j];
                    if (t_l > 0.01f && W_lat_fast[ri + j] > 0.0f) {
                        float delta_l = capture_rate * t_l * W_lat_fast[ri + j] * (1.0f - W_lat_cons[ri + j] / 0.55f);
                        W_lat_cons[ri + j] = clampf(W_lat_cons[ri + j] + delta_l, -0.35f, 0.55f);
                    } else if (W_lat_fast[ri + j] < -0.02f) {
                        float delta_l = 0.08f * capture_rate * W_lat_fast[ri + j];
                        W_lat_cons[ri + j] = clampf(W_lat_cons[ri + j] + delta_l, -0.35f, 0.55f);
                    }
                }
                if (!has_input && n_prev >= 1) {
                    for (int k2 = 0; k2 < n_prev; ++k2) {
                        int j = prev_act[k2];
                        if (i == j) continue;
                        size_t rj = static_cast<size_t>(j) * N_NEURONS;
                        float t_l = tag_lat[ri + j];
                        if (t_l > 0.01f && W_lat_fast[ri + j] > 0.0f) {
                            float delta_l = capture_rate * t_l * W_lat_fast[ri + j] * (1.0f - W_lat_cons[ri + j] / 0.55f);
                            W_lat_cons[ri + j] = clampf(W_lat_cons[ri + j] + delta_l, -0.35f, 0.55f);
                            W_lat_cons[rj + i] = clampf(W_lat_cons[rj + i] + delta_l, -0.35f, 0.55f);
                        } else if (W_lat_fast[ri + j] < -0.02f) {
                            float delta_l = 0.08f * capture_rate * W_lat_fast[ri + j];
                            W_lat_cons[ri + j] = clampf(W_lat_cons[ri + j] + delta_l, -0.35f, 0.55f);
                            W_lat_cons[rj + i] = clampf(W_lat_cons[rj + i] + delta_l, -0.35f, 0.55f);
                        }
                    }
                }
                if (!has_input) {
                    omega_stc[i] = clampf(omega_stc[i] + 0.0005f * a_norm[i], 0.0f, 0.82f);
                }
            }
        }

        if (has_input) {
            for (int i = 0; i < N_NEURONS; ++i) a_trace[i] = a_norm[i];
            val_prev_tick = has_valence ? valence_obs : val_pred;
        } else {
            for (int i = 0; i < N_NEURONS; ++i) a_trace[i] *= 0.80f;
            val_prev_tick = (n_act >= 2) ? val_pred : (0.85f * val_prev_tick);
        }
    }

    int predict_entity(const float* x_in, float& out_conf) const override {
        std::array<float, D_IN> x_dg{};
        dg_preprocess_const(x_in, x_dg);
        std::vector<float> a_tmp(N_NEURONS, 0.0f);
        float max_ff = 0.0f;
        settle_ei(x_dg.data(), true, 3, a_tmp, max_ff);
        float na = vec_norm(a_tmp.data(), N_NEURONS) + 1e-12f;
        for (int i = 0; i < N_NEURONS; ++i) a_tmp[i] /= na;

        std::array<float, N_KNOWN> logits{}, probs{};
        for (int c = 0; c < N_KNOWN; ++c) {
            logits[c] = b_id[c] + dot_vec(&W_id[static_cast<size_t>(c) * N_NEURONS], a_tmp.data(), N_NEURONS);
        }
        softmax_probs(logits, probs);
        int best_c = static_cast<int>(std::max_element(probs.begin(), probs.end()) - probs.begin());
        float max_p = probs[best_c];
        float fam = 0.75f * max_ff + 0.25f * max_p;
        out_conf = fam;

        double thr = 0.61 * fam_ema;
        if (fam < thr) return N_KNOWN; // STRANGER
        return best_c;
    }

    int predict_assoc_partner(const float* x_in, int cue_entity) const override {
        std::array<float, D_IN> x_dg{};
        dg_preprocess_const(x_in, x_dg);
        std::vector<float> a_cue(N_NEURONS, 0.0f);
        float max_ff = 0.0f;
        settle_ei(x_dg.data(), true, 3, a_cue, max_ff);
        float na = vec_norm(a_cue.data(), N_NEURONS) + 1e-12f;
        for (int i = 0; i < N_NEURONS; ++i) a_cue[i] /= na;

        // 1-hop lateral associative recall through W_lat with tonic inhibitory sharpening (NO self-bounce back to cue!)
        std::array<float, N_NEURONS> a_assoc{};
        double sum_pos = 0.0;
        int cnt_pos = 0;
        for (int i = 0; i < N_NEURONS; ++i) {
            double s = 0.0;
            size_t row = static_cast<size_t>(i) * N_NEURONS;
            for (int j = 0; j < N_NEURONS; ++j) {
                if (a_cue[j] > 0.02f) s += (W_lat_cons[row + j] + W_lat_fast[row + j]) * a_cue[j];
            }
            float val = std::max(0.0f, static_cast<float>(s));
            a_assoc[i] = val;
            if (val > 0.0f) { sum_pos += val; cnt_pos++; }
        }
        if (cnt_pos > 0) {
            float thr = 0.55f * static_cast<float>(sum_pos / cnt_pos);
            for (int i = 0; i < N_NEURONS; ++i) a_assoc[i] = std::max(0.0f, a_assoc[i] - thr);
        }
        if (vec_norm(a_assoc.data(), N_NEURONS) > 1e-8f) l2_normalize(a_assoc.data(), N_NEURONS);

        int best_c = (cue_entity == 0) ? 1 : 0;
        float best_l = -1e9f;
        for (int c = 0; c < N_KNOWN; ++c) {
            if (c == cue_entity) continue;
            float l = b_id[c] + dot_vec(&W_id[static_cast<size_t>(c) * N_NEURONS], a_assoc.data(), N_NEURONS);
            if (l > best_l) { best_l = l; best_c = c; }
        }
        return best_c;
    }

    TwinProbeOutput probe_twin_response(const float* x_in) const override {
        std::array<float, D_IN> x_dg{};
        dg_preprocess_const(x_in, x_dg);
        std::vector<float> a_tmp(N_NEURONS, 0.0f);
        float max_ff = 0.0f;
        settle_ei(x_dg.data(), true, 3, a_tmp, max_ff);
        float na = vec_norm(a_tmp.data(), N_NEURONS) + 1e-12f;
        for (int i = 0; i < N_NEURONS; ++i) a_tmp[i] /= na;

        TwinProbeOutput out;
        float v_dir = dot_vec(w_val.data(), a_tmp.data(), N_NEURONS);
        float mood_eff = allow_mood ? mu_mood : 0.0f;

        // Endogenous response: directly reappraised representation v_dir + mild slow mood
        out.val_score = 0.92f * v_dir + 0.05f * mood_eff;
        out.uncert_score = clampf(nu_NE + std::max(0.0f, 0.30f - max_ff), 0.0f, 2.0f);

        if (out.val_score < -0.09f) out.action = 0;
        else if (out.val_score < 0.10f || out.uncert_score > 0.65f) out.action = 1;
        else out.action = 2;

        float hab = dot_vec(h_gw.data(), a_tmp.data(), N_NEURONS);
        out.broadcast = (std::abs(out.val_score) + 0.15f * nu_NE > 0.22f) && (hab < 0.65f);
        return out;
    }

    std::unique_ptr<ILongitudinalAgent> clone_agent() const override {
        return std::make_unique<SC11LongitudinalEI>(*this);
    }

    HealthSnapshot get_health() const override {
        HealthSnapshot hs;
        hs.act_early = act_early_cnt > 0 ? act_early_sum / act_early_cnt : 0.0;
        hs.act_mid = act_mid_cnt > 0 ? act_mid_sum / act_mid_cnt : 0.0;
        hs.act_late = act_late_cnt > 0 ? act_late_sum / act_late_cnt : 0.0;
        hs.quiet_frac = silent_ticks_total > 0 ? static_cast<double>(silent_quiet_ticks) / silent_ticks_total : 0.0;
        int dead_cnt = 0, seize_cnt = 0;
        for (int i = 0; i < N_NEURONS; ++i) {
            if (rate_ema[i] < 0.002f) dead_cnt++;
            if (rate_ema[i] > 0.35f) seize_cnt++;
        }
        hs.dead_frac = static_cast<double>(dead_cnt) / N_NEURONS;
        hs.seize_frac = static_cast<double>(seize_cnt) / N_NEURONS;
        return hs;
    }

    bool verify_finite() const override {
        return all_finite(mu_in) && all_finite(W_whiten) && all_finite(W_in) &&
               all_finite(omega_stc) && all_finite(W_attr_cons) && all_finite(W_attr_fast) &&
               all_finite(tag_attr) && all_finite(W_lat_cons) && all_finite(W_lat_fast) &&
               all_finite(tag_lat) && all_finite(W_id) && all_finite(b_id) && all_finite(w_val) &&
               all_finite(a_curr) && all_finite(a_trace) && all_finite(f_fat) &&
               all_finite(theta_homeo) && all_finite(e_exc) && all_finite(rate_ema) &&
               all_finite(h_gw) && std::isfinite(nu_NE) && std::isfinite(nu_DA) &&
               std::isfinite(mu_mood) && std::isfinite(fam_ema) && std::isfinite(fam_var_ema);
    }

    void save_state(std::ofstream& ofs) const {
        int32_t m_i = static_cast<int32_t>(mode);
        write_pod(ofs, m_i);
        write_pod(ofs, allow_silent_plast);
        write_pod(ofs, allow_mood);
        write_pod(ofs, rng.s);
        write_pod(ofs, mu_in);
        write_vec(ofs, W_whiten);
        write_pod(ofs, dg_count);
        write_vec(ofs, W_in);
        write_vec(ofs, omega_stc);
        write_vec(ofs, W_attr_cons);
        write_vec(ofs, W_attr_fast);
        write_vec(ofs, tag_attr);
        write_vec(ofs, W_lat_cons);
        write_vec(ofs, W_lat_fast);
        write_vec(ofs, tag_lat);
        write_vec(ofs, W_id);
        write_vec(ofs, b_id);
        write_vec(ofs, w_val);
        write_vec(ofs, a_curr);
        write_vec(ofs, a_trace);
        write_vec(ofs, f_fat);
        write_vec(ofs, theta_homeo);
        write_vec(ofs, e_exc);
        write_vec(ofs, rate_ema);
        write_vec(ofs, h_gw);
        write_pod(ofs, nu_NE);
        write_pod(ofs, nu_DA);
        write_pod(ofs, mu_mood);
        write_pod(ofs, val_prev_tick);
        write_pod(ofs, fam_ema);
        write_pod(ofs, fam_var_ema);
        write_pod(ofs, fam_cnt);
        write_pod(ofs, act_early_sum); write_pod(ofs, act_early_cnt);
        write_pod(ofs, act_mid_sum);   write_pod(ofs, act_mid_cnt);
        write_pod(ofs, act_late_sum);  write_pod(ofs, act_late_cnt);
        write_pod(ofs, silent_ticks_total);
        write_pod(ofs, silent_quiet_ticks);
        write_pod(ofs, t_horizon_ref);
    }

    void load_state(std::ifstream& ifs) {
        int32_t m_i = 0;
        read_pod(ifs, m_i);
        mode = static_cast<ArmMode>(m_i);
        read_pod(ifs, allow_silent_plast);
        read_pod(ifs, allow_mood);
        read_pod(ifs, rng.s);
        read_pod(ifs, mu_in);
        read_vec(ifs, W_whiten);
        read_pod(ifs, dg_count);
        read_vec(ifs, W_in);
        read_vec(ifs, omega_stc);
        read_vec(ifs, W_attr_cons);
        read_vec(ifs, W_attr_fast);
        read_vec(ifs, tag_attr);
        read_vec(ifs, W_lat_cons);
        read_vec(ifs, W_lat_fast);
        read_vec(ifs, tag_lat);
        read_vec(ifs, W_id);
        read_vec(ifs, b_id);
        read_vec(ifs, w_val);
        read_vec(ifs, a_curr);
        read_vec(ifs, a_trace);
        read_vec(ifs, f_fat);
        read_vec(ifs, theta_homeo);
        read_vec(ifs, e_exc);
        read_vec(ifs, rate_ema);
        read_vec(ifs, h_gw);
        read_pod(ifs, nu_NE);
        read_pod(ifs, nu_DA);
        read_pod(ifs, mu_mood);
        read_pod(ifs, val_prev_tick);
        read_pod(ifs, fam_ema);
        read_pod(ifs, fam_var_ema);
        read_pod(ifs, fam_cnt);
        read_pod(ifs, act_early_sum); read_pod(ifs, act_early_cnt);
        read_pod(ifs, act_mid_sum);   read_pod(ifs, act_mid_cnt);
        read_pod(ifs, act_late_sum);  read_pod(ifs, act_late_cnt);
        read_pod(ifs, silent_ticks_total);
        read_pod(ifs, silent_quiet_ticks);
        read_pod(ifs, t_horizon_ref);
    }
};

// ============================================================================
// 2. KNN_EPISODIC_STORE (Honest Strong Exact Episodic k-NN Baseline)
// ============================================================================
class KNNEpisodicStore : public ILongitudinalAgent {
public:
    struct Entry {
        std::array<float, D_IN> x{};
        int entity = -1;
        float valence = 0.0f;
        int tick = 0;
    };
    std::vector<Entry> store;
    FastRNG rng{1};
    std::array<std::array<float, N_KNOWN>, N_KNOWN> cooc{};
    int prev_entity = -1;
    float fam_ema = 0.25f;
    float fam_var_ema = 0.005f;
    int fam_cnt = 0;
    int last_t = 0;

    explicit KNNEpisodicStore(uint64_t seed) : rng(seed ^ 0x4E4EULL) {
        store.reserve(KNN_CAP);
        for (auto& r : cooc) r.fill(0.0f);
    }

    void step(const float* x_in, int entity_id, float valence_obs,
              float, bool has_valence, int t_curr) override {
        last_t = t_curr;
        if (x_in == nullptr || vec_norm(x_in, D_IN) < 0.1f) {
            prev_entity = -1;
            return;
        }
        if (entity_id >= 0 && entity_id < N_KNOWN) {
            // Calibrate leave-one-exemplar-out top-3 similarity EMA once store is populated
            if (store.size() >= N_KNOWN * 12 && t_curr > 400) {
                std::vector<float> sims;
                sims.reserve(32);
                for (const auto& e : store) {
                    if (e.entity != entity_id) continue;
                    float raw_s = dot_vec(e.x.data(), x_in, D_IN);
                    if (raw_s >= 0.995f) continue;
                    float age = static_cast<float>(std::max(0, t_curr - e.tick));
                    float rec = std::exp(-2e-6f * age);
                    sims.push_back(raw_s * rec);
                }
                if (sims.size() >= 3) {
                    std::sort(sims.rbegin(), sims.rend());
                    float fam = (sims[0] + sims[1] + sims[2]) / 3.0f;
                    fam_cnt++;
                    if (fam_cnt <= 20) {
                        fam_ema = fam; fam_var_ema = 0.002f;
                    } else {
                        float diff = fam - fam_ema;
                        fam_ema = 0.992f * fam_ema + 0.008f * fam;
                        fam_var_ema = 0.992f * fam_var_ema + 0.008f * diff * diff;
                    }
                }
            }
            Entry ent;
            for (int d = 0; d < D_IN; ++d) ent.x[d] = x_in[d];
            ent.entity = entity_id;
            ent.valence = has_valence ? valence_obs : 0.0f;
            ent.tick = t_curr;
            if (static_cast<int>(store.size()) < KNN_CAP) {
                store.push_back(ent);
            } else {
                int rep = rng.uniform_int(KNN_CAP);
                store[rep] = ent;
            }
            if (prev_entity >= 0 && prev_entity != entity_id) {
                cooc[prev_entity][entity_id] += 1.0f;
                cooc[entity_id][prev_entity] += 1.0f;
            }
            prev_entity = entity_id;
        } else {
            prev_entity = -1;
        }
    }

    int predict_entity(const float* x_in, float& out_conf) const override {
        std::array<std::vector<float>, N_KNOWN> cls_sims;
        for (const auto& e : store) {
            float age = static_cast<float>(std::max(0, last_t - e.tick));
            float rec = std::exp(-2e-6f * age);
            float sim = dot_vec(e.x.data(), x_in, D_IN) * rec;
            cls_sims[e.entity].push_back(sim);
        }
        int best_c = 0;
        float best_score = -1e9f;
        for (int c = 0; c < N_KNOWN; ++c) {
            auto& v = cls_sims[c];
            if (v.empty()) continue;
            std::sort(v.rbegin(), v.rend());
            int k = std::min<int>(3, static_cast<int>(v.size()));
            float s = 0.0f;
            for (int i = 0; i < k; ++i) s += v[i];
            s /= k;
            if (s > best_score) { best_score = s; best_c = c; }
        }
        out_conf = best_score;
        double thr = fam_ema - 0.25 * std::sqrt(std::max(1e-5f, fam_var_ema));
        if (best_score < thr) return N_KNOWN;
        return best_c;
    }

    int predict_assoc_partner(const float* x_in, int cue_entity) const override {
        float conf = 0.0f;
        int pred = predict_entity(x_in, conf);
        int src = (pred < N_KNOWN) ? pred : cue_entity;
        int best_p = (src == 0) ? 1 : 0;
        float best_w = -1e9f;
        for (int c = 0; c < N_KNOWN; ++c) {
            if (c == src) continue;
            if (cooc[src][c] > best_w) { best_w = cooc[src][c]; best_p = c; }
        }
        return best_p;
    }

    TwinProbeOutput probe_twin_response(const float* x_in) const override {
        std::vector<std::pair<float, float>> sims;
        sims.reserve(store.size());
        for (const auto& e : store) {
            sims.push_back({dot_vec(e.x.data(), x_in, D_IN), e.valence});
        }
        std::sort(sims.begin(), sims.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        int k = std::min<int>(5, static_cast<int>(sims.size()));
        float v_mean = 0.0f;
        for (int i = 0; i < k; ++i) v_mean += sims[i].second;
        if (k > 0) v_mean /= k;

        TwinProbeOutput out;
        out.val_score = v_mean;
        out.uncert_score = (k > 0) ? clampf(1.0f - sims[0].first, 0.0f, 1.0f) : 1.0f;
        if (out.val_score < -0.08f) out.action = 0;
        else if (out.val_score < 0.14f) out.action = 1;
        else out.action = 2;
        out.broadcast = std::abs(out.val_score) > 0.30f;
        return out;
    }

    std::unique_ptr<ILongitudinalAgent> clone_agent() const override {
        return std::make_unique<KNNEpisodicStore>(*this);
    }
    HealthSnapshot get_health() const override { return {}; }
    bool verify_finite() const override {
        for (const auto& e : store) if (!all_finite(e.x) || !std::isfinite(e.valence)) return false;
        for (const auto& r : cooc) if (!all_finite(r)) return false;
        return std::isfinite(fam_ema) && std::isfinite(fam_var_ema);
    }
};

// ============================================================================
// 3. ONLINE_PROTOTYPE_CENTROID
// ============================================================================
class OnlinePrototypeCentroid : public ILongitudinalAgent {
public:
    std::array<std::array<float, D_IN>, N_KNOWN> centroids{};
    std::array<int, N_KNOWN> counts{};
    std::array<float, N_KNOWN> val_ema{};
    std::array<std::array<float, N_KNOWN>, N_KNOWN> cooc{};
    int prev_entity = -1;
    float fam_ema = 0.25f;
    float fam_var_ema = 0.005f;
    int fam_cnt = 0;

    OnlinePrototypeCentroid() {
        for (auto& c : centroids) c.fill(0.0f);
        counts.fill(0);
        val_ema.fill(0.0f);
        for (auto& r : cooc) r.fill(0.0f);
    }

    void step(const float* x_in, int entity_id, float valence_obs,
              float, bool has_valence, int) override {
        if (x_in == nullptr || vec_norm(x_in, D_IN) < 0.1f) {
            prev_entity = -1;
            return;
        }
        if (entity_id >= 0 && entity_id < N_KNOWN) {
            if (counts[entity_id] >= 3) {
                std::array<float, D_IN> unit_c = centroids[entity_id];
                l2_normalize(unit_c.data(), D_IN);
                float sim = dot_vec(unit_c.data(), x_in, D_IN);
                fam_cnt++;
                if (fam_cnt <= 20) {
                    fam_ema = sim; fam_var_ema = 0.004f;
                } else {
                    float diff = sim - fam_ema;
                    fam_ema = 0.992f * fam_ema + 0.008f * sim;
                    fam_var_ema = 0.992f * fam_var_ema + 0.008f * diff * diff;
                }
            }
            counts[entity_id]++;
            float eta = std::max(0.02f, 1.0f / counts[entity_id]);
            for (int d = 0; d < D_IN; ++d) {
                centroids[entity_id][d] = (1.0f - eta) * centroids[entity_id][d] + eta * x_in[d];
            }
            if (has_valence) {
                val_ema[entity_id] = 0.90f * val_ema[entity_id] + 0.10f * valence_obs;
            }
            if (prev_entity >= 0 && prev_entity != entity_id) {
                cooc[prev_entity][entity_id] += 1.0f;
                cooc[entity_id][prev_entity] += 1.0f;
            }
            prev_entity = entity_id;
        } else {
            prev_entity = -1;
        }
    }

    int predict_entity(const float* x_in, float& out_conf) const override {
        int best_c = 0;
        float best_s = -1e9f;
        for (int c = 0; c < N_KNOWN; ++c) {
            if (counts[c] == 0) continue;
            std::array<float, D_IN> uc = centroids[c];
            l2_normalize(uc.data(), D_IN);
            float s = dot_vec(uc.data(), x_in, D_IN);
            if (s > best_s) { best_s = s; best_c = c; }
        }
        out_conf = best_s;
        double thr = fam_ema - 0.85 * std::sqrt(std::max(1e-5f, fam_var_ema));
        if (best_s < thr) return N_KNOWN;
        return best_c;
    }

    int predict_assoc_partner(const float* x_in, int cue_entity) const override {
        float conf = 0.0f;
        int pred = predict_entity(x_in, conf);
        int src = (pred < N_KNOWN) ? pred : cue_entity;
        int best_p = (src == 0) ? 1 : 0;
        float best_w = -1e9f;
        for (int c = 0; c < N_KNOWN; ++c) {
            if (c == src) continue;
            if (cooc[src][c] > best_w) { best_w = cooc[src][c]; best_p = c; }
        }
        return best_p;
    }

    TwinProbeOutput probe_twin_response(const float* x_in) const override {
        int best_c = 0;
        float best_s = -1e9f;
        for (int c = 0; c < N_KNOWN; ++c) {
            if (counts[c] == 0) continue;
            std::array<float, D_IN> uc = centroids[c];
            l2_normalize(uc.data(), D_IN);
            float s = dot_vec(uc.data(), x_in, D_IN);
            if (s > best_s) { best_s = s; best_c = c; }
        }
        TwinProbeOutput out;
        out.val_score = val_ema[best_c];
        out.uncert_score = clampf(1.0f - best_s, 0.0f, 1.0f);
        if (out.val_score < -0.08f) out.action = 0;
        else if (out.val_score < 0.14f) out.action = 1;
        else out.action = 2;
        out.broadcast = std::abs(out.val_score) > 0.30f;
        return out;
    }

    std::unique_ptr<ILongitudinalAgent> clone_agent() const override {
        return std::make_unique<OnlinePrototypeCentroid>(*this);
    }
    HealthSnapshot get_health() const override { return {}; }
    bool verify_finite() const override {
        for (const auto& c : centroids) if (!all_finite(c)) return false;
        for (const auto& r : cooc) if (!all_finite(r)) return false;
        return all_finite(val_ema) && std::isfinite(fam_ema) && std::isfinite(fam_var_ema);
    }
};

// ============================================================================
// 4. ONLINE_MLP_EWC (Strong Continual-Learning Neural Baseline)
// ============================================================================
class OnlineMLPEWC : public ILongitudinalAgent {
public:
    std::vector<float> W1, W1_star, F1;
    std::vector<float> b1, b1_star, Fb1;
    std::vector<float> W_id, W_id_star, F_id;
    std::vector<float> w_val, w_val_star, F_val;
    std::vector<float> W_lat; // [H_MLP x H_MLP]
    std::array<float, H_MLP> h_prev{};
    bool has_prev = false;
    float lambda_ewc = 0.8f;
    float fam_ema = 0.25f;
    float fam_var_ema = 0.005f;
    int fam_cnt = 0;

    explicit OnlineMLPEWC(uint64_t seed) {
        FastRNG rng(seed ^ 0xEFC3001ULL);
        W1.resize(static_cast<size_t>(H_MLP) * D_IN);
        float scale = 1.0f / std::sqrt(static_cast<float>(D_IN));
        for (auto& w : W1) w = rng.normal01() * scale;
        W1_star = W1;
        F1.assign(W1.size(), 0.0f);
        b1.assign(H_MLP, 0.0f);
        b1_star = b1;
        Fb1.assign(H_MLP, 0.0f);

        W_id.assign(static_cast<size_t>(N_KNOWN) * H_MLP, 0.0f);
        W_id_star = W_id;
        F_id.assign(W_id.size(), 0.0f);

        w_val.assign(H_MLP, 0.0f);
        w_val_star = w_val;
        F_val.assign(H_MLP, 0.0f);

        W_lat.assign(static_cast<size_t>(H_MLP) * H_MLP, 0.0f);
        h_prev.fill(0.0f);
    }

    void forward(const float* x, std::array<float, H_MLP>& h_raw, std::array<float, H_MLP>& h_norm) const {
        for (int i = 0; i < H_MLP; ++i) {
            h_raw[i] = std::max(0.0f, b1[i] + dot_vec(&W1[static_cast<size_t>(i) * D_IN], x, D_IN));
            h_norm[i] = h_raw[i];
        }
        l2_normalize(h_norm.data(), H_MLP);
    }

    void step(const float* x_in, int entity_id, float valence_obs,
              float, bool has_valence, int t_curr) override {
        if (x_in == nullptr || vec_norm(x_in, D_IN) < 0.1f) {
            has_prev = false;
            return;
        }
        std::array<float, H_MLP> h_raw{}, h{};
        forward(x_in, h_raw, h);

        if (entity_id >= 0 && entity_id < N_KNOWN) {
            std::array<float, N_KNOWN> logits{}, probs{};
            for (int c = 0; c < N_KNOWN; ++c) logits[c] = dot_vec(&W_id[static_cast<size_t>(c) * H_MLP], h.data(), H_MLP);
            softmax_probs(logits, probs);
            float max_p = *std::max_element(probs.begin(), probs.end());
            fam_cnt++;
            if (fam_cnt <= 20) {
                fam_ema = max_p; fam_var_ema = 0.004f;
            } else {
                float diff = max_p - fam_ema;
                fam_ema = 0.992f * fam_ema + 0.008f * max_p;
                fam_var_ema = 0.992f * fam_var_ema + 0.008f * diff * diff;
            }

            const float lr = 0.28f;
            std::array<float, H_MLP> dh{};
            dh.fill(0.0f);
            bool anchor_on = (t_curr > 4000);
            lambda_ewc = 0.08f;

            for (int c = 0; c < N_KNOWN; ++c) {
                float g = probs[c] - ((c == entity_id) ? 1.0f : 0.0f);
                for (int i = 0; i < H_MLP; ++i) {
                    size_t idx = static_cast<size_t>(c) * H_MLP + i;
                    float gw = g * h[i];
                    dh[i] += g * W_id[idx];
                    float reg = anchor_on ? lambda_ewc * std::min(1.0f, F_id[idx]) * (W_id[idx] - W_id_star[idx]) : 0.0f;
                    F_id[idx] = 0.999f * F_id[idx] + 0.01f * gw * gw;
                    W_id[idx] = clampf(W_id[idx] - lr * (gw + reg), -5.0f, 5.0f);
                }
            }

            if (has_valence) {
                float vp = dot_vec(w_val.data(), h.data(), H_MLP);
                float gv = vp - valence_obs;
                for (int i = 0; i < H_MLP; ++i) {
                    float gw = gv * h[i];
                    dh[i] += gv * w_val[i];
                    float reg = anchor_on ? lambda_ewc * std::min(1.0f, F_val[i]) * (w_val[i] - w_val_star[i]) : 0.0f;
                    F_val[i] = 0.999f * F_val[i] + 0.01f * gw * gw;
                    w_val[i] = clampf(w_val[i] - lr * (gw + reg), -4.0f, 4.0f);
                }
            }

            for (int i = 0; i < H_MLP; ++i) {
                if (h_raw[i] <= 0.0f) continue;
                float reg_b = anchor_on ? lambda_ewc * std::min(1.0f, Fb1[i]) * (b1[i] - b1_star[i]) : 0.0f;
                Fb1[i] = 0.999f * Fb1[i] + 0.01f * dh[i] * dh[i];
                b1[i] = clampf(b1[i] - 0.5f * lr * (dh[i] + reg_b), -2.0f, 2.0f);
                float* wrow = &W1[static_cast<size_t>(i) * D_IN];
                float* srow = &W1_star[static_cast<size_t>(i) * D_IN];
                float* frow = &F1[static_cast<size_t>(i) * D_IN];
                for (int d = 0; d < D_IN; ++d) {
                    float gw = dh[i] * x_in[d];
                    float reg = anchor_on ? lambda_ewc * std::min(1.0f, frow[d]) * (wrow[d] - srow[d]) : 0.0f;
                    frow[d] = 0.999f * frow[d] + 0.01f * gw * gw;
                    wrow[d] = clampf(wrow[d] - 0.5f * lr * (gw + reg), -3.0f, 3.0f);
                }
            }

            if ((t_curr % 250) == 0 && t_curr > 0) {
                for (size_t k = 0; k < W1.size(); ++k) W1_star[k] = 0.8f * W1_star[k] + 0.2f * W1[k];
                for (size_t k = 0; k < W_id.size(); ++k) W_id_star[k] = 0.8f * W_id_star[k] + 0.2f * W_id[k];
                for (size_t k = 0; k < w_val.size(); ++k) w_val_star[k] = 0.8f * w_val_star[k] + 0.2f * w_val[k];
            }

            if (has_prev) {
                for (int i = 0; i < H_MLP; ++i) {
                    float* lrow = &W_lat[static_cast<size_t>(i) * H_MLP];
                    for (int j = 0; j < H_MLP; ++j) {
                        lrow[j] = clampf(0.998f * lrow[j] + 0.12f * (h[i] - 0.05f) * (h_prev[j] - 0.05f), -1.0f, 1.0f);
                    }
                }
            }
            h_prev = h;
            has_prev = true;
        } else {
            has_prev = false;
        }
    }

    int predict_entity(const float* x_in, float& out_conf) const override {
        std::array<float, H_MLP> h_raw{}, h{};
        forward(x_in, h_raw, h);
        std::array<float, N_KNOWN> logits{}, probs{};
        for (int c = 0; c < N_KNOWN; ++c) logits[c] = dot_vec(&W_id[static_cast<size_t>(c) * H_MLP], h.data(), H_MLP);
        softmax_probs(logits, probs);
        int best_c = static_cast<int>(std::max_element(probs.begin(), probs.end()) - probs.begin());
        out_conf = probs[best_c];
        double thr = fam_ema - 0.85 * std::sqrt(std::max(1e-5f, fam_var_ema));
        if (out_conf < thr) return N_KNOWN;
        return best_c;
    }

    int predict_assoc_partner(const float* x_in, int cue_entity) const override {
        std::array<float, H_MLP> h_raw{}, h{}, hp{};
        forward(x_in, h_raw, h);
        for (int i = 0; i < H_MLP; ++i) {
            hp[i] = std::max(0.0f, dot_vec(&W_lat[static_cast<size_t>(i) * H_MLP], h.data(), H_MLP));
        }
        l2_normalize(hp.data(), H_MLP);
        int best_c = (cue_entity == 0) ? 1 : 0;
        float best_l = -1e9f;
        for (int c = 0; c < N_KNOWN; ++c) {
            if (c == cue_entity) continue;
            float l = dot_vec(&W_id[static_cast<size_t>(c) * H_MLP], hp.data(), H_MLP);
            if (l > best_l) { best_l = l; best_c = c; }
        }
        return best_c;
    }

    TwinProbeOutput probe_twin_response(const float* x_in) const override {
        std::array<float, H_MLP> h_raw{}, h{};
        forward(x_in, h_raw, h);
        float vp = dot_vec(w_val.data(), h.data(), H_MLP);
        TwinProbeOutput out;
        out.val_score = vp;
        out.uncert_score = 0.25f;
        if (out.val_score < -0.08f) out.action = 0;
        else if (out.val_score < 0.14f) out.action = 1;
        else out.action = 2;
        out.broadcast = std::abs(out.val_score) > 0.30f;
        return out;
    }

    std::unique_ptr<ILongitudinalAgent> clone_agent() const override {
        return std::make_unique<OnlineMLPEWC>(*this);
    }
    HealthSnapshot get_health() const override { return {}; }
    bool verify_finite() const override {
        return all_finite(W1) && all_finite(b1) && all_finite(W_id) &&
               all_finite(w_val) && all_finite(W_lat) && std::isfinite(fam_ema);
    }
};

// ============================================================================
// Environment Stream & Evaluation
// ============================================================================
struct SeedSpec {
    std::array<int, N_KNOWN> known_cls{};
    std::array<int, N_STRANGER> stranger_cls{};
    std::array<std::pair<int, int>, N_PAIRS> bonded_pairs{};
};

static SeedSpec make_seed_spec(uint64_t seed) {
    SeedSpec sp;
    std::array<int, N_ALL_CLASSES> perm{};
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 prng(splitmix64(seed ^ 0x5EE03ULL));
    std::shuffle(perm.begin(), perm.end(), prng);
    for (int i = 0; i < N_KNOWN; ++i) sp.known_cls[i] = perm[i];
    for (int i = 0; i < N_STRANGER; ++i) sp.stranger_cls[i] = perm[N_KNOWN + i];
    for (int p = 0; p < N_PAIRS; ++p) sp.bonded_pairs[p] = {2 * p, 2 * p + 1};
    return sp;
}

struct StreamEvent {
    bool is_wake = false;
    int entity = -1;
    int photo_idx = 0;
    float valence = 0.0f;
    float conflict = 0.0f;
    bool has_valence = false;
};

static std::vector<StreamEvent> generate_irregular_stream(uint64_t seed, int horizon) {
    FastRNG srng(seed ^ 0xF100D3ULL);
    std::vector<StreamEvent> evs(horizon);

    int t = 0;
    while (t < horizon) {
        float r_gap = srng.uniform01();
        int gap_len = 0;
        if (r_gap < 0.55f) gap_len = 8 + srng.uniform_int(28);
        else if (r_gap < 0.88f) gap_len = 36 + srng.uniform_int(125);
        else gap_len = 161 + srng.uniform_int(440);

        t += gap_len;
        if (t >= horizon) break;

        int burst_len = 4 + srng.uniform_int(15);
        for (int b = 0; b < burst_len && t < horizon; ++b, ++t) {
            if (b > 0 && srng.uniform01() < 0.12f) continue;

            double frac = static_cast<double>(t) / horizon;
            int max_ent = (frac < 0.35) ? 8 : N_KNOWN;

            int e = -1;
            if (frac >= 0.25 && b > 0 && evs[t - 1].is_wake && evs[t - 1].entity < 2 * N_PAIRS &&
                srng.uniform01() < 0.65f) {
                int prev_e = evs[t - 1].entity;
                e = prev_e ^ 1;
            } else {
                e = srng.uniform_int(max_ent);
            }

            float val = 0.0f;
            float conf = 0.0f;
            bool has_v = (srng.uniform01() < 0.60f);
            if (has_v) {
                bool base_pos = ((e % 2) == 0);
                if (frac >= 0.65 && e < 4) base_pos = !base_pos;
                val = base_pos ? 0.85f : -0.85f;
                conf = base_pos ? 0.08f : 0.75f;
            }
            evs[t] = {true, e, srng.uniform_int(16), val, conf, has_v};
        }
    }
    return evs;
}

struct SeedMetrics {
    double macro_f1 = 0.0;
    double stranger_fp = 0.0;
    double silent_assoc_acc = 0.0;
    double same_photo_twin_div = 0.0;
    double twin_val_gap = 0.0;
    double twin_bcast_div = 0.0;
    double twin_unrel_div = 0.0;
    double twin_unrel_val_gap = 0.0;
    double specificity_gap = 0.0;
    double act_early = 0.0;
    double act_mid = 0.0;
    double act_late = 0.0;
    double quiet_frac = 0.0;
    double dead_frac = 0.0;
    double seize_frac = 0.0;
    bool all_finite = false;
};

static std::unique_ptr<ILongitudinalAgent> make_agent(ArmMode m, uint64_t seed, int horizon) {
    switch (m) {
        case ArmMode::SC11_LONGITUDINAL_EI:
        case ArmMode::SC11_NO_SILENT_PLAST:
        case ArmMode::SC11_NO_MOOD:
            return std::make_unique<SC11LongitudinalEI>(m, seed, horizon);
        case ArmMode::KNN_EPISODIC_STORE:
            return std::make_unique<KNNEpisodicStore>(seed);
        case ArmMode::ONLINE_PROTOTYPE_CENTROID:
            return std::make_unique<OnlinePrototypeCentroid>();
        case ArmMode::ONLINE_MLP_EWC:
            return std::make_unique<OnlineMLPEWC>(seed);
        default:
            throw std::runtime_error("Unknown ArmMode");
    }
}

static void evaluate_twin_fork(const ClipBank& bank, const SeedSpec& sp, ArmMode m, uint64_t seed,
                               double& out_div, double& out_val_gap, double& out_bcast_div,
                               double& out_unrel_div, double& out_unrel_val_gap, double& out_spec_gap,
                               bool& out_fin) {
    auto base = make_agent(m, seed ^ 0x7711ULL, 6000);
    FastRNG trng(seed ^ 0x7722ULL);

    const int e_cue = sp.bonded_pairs[0].first;
    const int e_rel = sp.bonded_pairs[0].second;
    const int c_cue = sp.known_cls[e_cue];
    const int c_rel = sp.known_cls[e_rel];

    // 1. Shared baseline: learn entities & pair association (e_cue <-> e_rel), valence anchored at 0.0
    for (int t = 0; t < 2500; ++t) {
        if (trng.uniform01() < 0.72f) {
            base->step(nullptr, -1, 0.0f, 0.0f, false, t);
            continue;
        }
        int e = trng.uniform_int(N_KNOWN);
        if (t > 0 && (t % 7) == 0) e = e_cue;
        else if (t > 0 && (t % 7) == 1) e = e_rel;
        int p = trng.uniform_int(static_cast<int>(bank.train_vecs[sp.known_cls[e]].size()));
        base->step(bank.train_vecs[sp.known_cls[e]][p].data(), e, 0.0f, 0.05f, true, t);
    }

    auto twin_a = base->clone_agent();
    auto twin_b = base->clone_agent();

    // 2. Divergent history (identical photo sequence, NEITHER sees e_rel; neutral entities stay anchored at 0.0)
    for (int t = 2500; t < 4200; ++t) {
        if (trng.uniform01() < 0.75f) {
            twin_a->step(nullptr, -1, 0.0f, 0.0f, false, t);
            twin_b->step(nullptr, -1, 0.0f, 0.0f, false, t);
            continue;
        }
        bool show_cue = (trng.uniform01() < 0.55f);
        if (show_cue) {
            int p = trng.uniform_int(static_cast<int>(bank.train_vecs[c_cue].size()));
            const float* x = bank.train_vecs[c_cue][p].data();
            twin_a->step(x, e_cue, -1.0f, 0.90f, true, t);
            twin_b->step(x, e_cue, +1.0f, 0.05f, true, t);
        } else {
            int e = 2 + trng.uniform_int(N_KNOWN - 2);
            int p = trng.uniform_int(static_cast<int>(bank.train_vecs[sp.known_cls[e]].size()));
            const float* x = bank.train_vecs[sp.known_cls[e]][p].data();
            twin_a->step(x, e, 0.0f, 0.05f, true, t);
            twin_b->step(x, e, 0.0f, 0.05f, true, t);
        }
    }

    // 3. Irregular unscheduled silence (NO is_night flag, ~94% quiet ticks)
    for (int t = 4200; t < 6000; ++t) {
        if (trng.uniform01() < 0.06f) {
            int e = 2 + trng.uniform_int(N_KNOWN - 2);
            int p = trng.uniform_int(static_cast<int>(bank.train_vecs[sp.known_cls[e]].size()));
            const float* x = bank.train_vecs[sp.known_cls[e]][p].data();
            twin_a->step(x, e, 0.0f, 0.05f, true, t);
            twin_b->step(x, e, 0.0f, 0.05f, true, t);
        } else {
            twin_a->step(nullptr, -1, 0.0f, 0.0f, false, t);
            twin_b->step(nullptr, -1, 0.0f, 0.0f, false, t);
        }
    }

    // 4. Probe with the EXACT SAME 8 HELD-OUT TEST photographs of related entity e_rel
    int div_cnt = 0;
    int bcast_div_cnt = 0;
    double vgap_sum = 0.0;
    int n_test = static_cast<int>(bank.test_vecs[c_rel].size());
    for (int k = 0; k < n_test; ++k) {
        const float* x_test = bank.test_vecs[c_rel][k].data();
        TwinProbeOutput pa = twin_a->probe_twin_response(x_test);
        TwinProbeOutput pb = twin_b->probe_twin_response(x_test);
        if (pa.action != pb.action || pa.broadcast != pb.broadcast) div_cnt++;
        if (pa.broadcast != pb.broadcast) bcast_div_cnt++;
        vgap_sum += static_cast<double>(pb.val_score - pa.val_score);
    }

    // Also probe all unrelated neutral entities (e = 2 .. N_KNOWN-1) for low-variance specificity control
    int udiv_cnt = 0;
    double uvgap_sum = 0.0;
    int n_utot = 0;
    for (int eu = 2; eu < N_KNOWN; ++eu) {
        int c_u = sp.known_cls[eu];
        int n_utest = static_cast<int>(bank.test_vecs[c_u].size());
        for (int k = 0; k < n_utest; ++k) {
            const float* x_test = bank.test_vecs[c_u][k].data();
            TwinProbeOutput pa = twin_a->probe_twin_response(x_test);
            TwinProbeOutput pb = twin_b->probe_twin_response(x_test);
            if (pa.action != pb.action || pa.broadcast != pb.broadcast) udiv_cnt++;
            uvgap_sum += static_cast<double>(pb.val_score - pa.val_score);
            n_utot++;
        }
    }

    out_div = static_cast<double>(div_cnt) / std::max(1, n_test);
    out_bcast_div = static_cast<double>(bcast_div_cnt) / std::max(1, n_test);
    out_val_gap = vgap_sum / std::max(1, n_test);
    out_unrel_div = static_cast<double>(udiv_cnt) / std::max(1, n_utot);
    out_unrel_val_gap = uvgap_sum / std::max(1, n_utot);
    out_spec_gap = out_val_gap - out_unrel_val_gap;
    out_fin = twin_a->verify_finite() && twin_b->verify_finite();
}

static SeedMetrics evaluate_agent_metrics(const ClipBank& bank, const SeedSpec& sp,
                                          const ILongitudinalAgent& ag) {
    SeedMetrics m;
    std::array<int, N_KNOWN> tp{}, fp{}, fn{};
    tp.fill(0); fp.fill(0); fn.fill(0);

    for (int e = 0; e < N_KNOWN; ++e) {
        int cls = sp.known_cls[e];
        for (const auto& xv : bank.test_vecs[cls]) {
            float conf = 0.0f;
            int pred = ag.predict_entity(xv.data(), conf);
            if (pred == e) {
                tp[e]++;
            } else {
                fn[e]++;
                if (pred >= 0 && pred < N_KNOWN) fp[pred]++;
            }
        }
    }

    int st_fp = 0, st_tot = 0;
    for (int s = 0; s < N_STRANGER; ++s) {
        int cls = sp.stranger_cls[s];
        for (const auto& xv : bank.test_vecs[cls]) {
            float conf = 0.0f;
            int pred = ag.predict_entity(xv.data(), conf);
            st_tot++;
            if (pred >= 0 && pred < N_KNOWN) {
                st_fp++;
                fp[pred]++;
            }
        }
    }

    double f1_sum = 0.0;
    for (int e = 0; e < N_KNOWN; ++e) {
        double p = (tp[e] + fp[e] > 0) ? static_cast<double>(tp[e]) / (tp[e] + fp[e]) : 0.0;
        double r = (tp[e] + fn[e] > 0) ? static_cast<double>(tp[e]) / (tp[e] + fn[e]) : 0.0;
        double f1 = (p + r > 1e-12) ? (2.0 * p * r / (p + r)) : 0.0;
        f1_sum += f1;
    }
    m.macro_f1 = f1_sum / N_KNOWN;
    m.stranger_fp = static_cast<double>(st_fp) / std::max(1, st_tot);

    int assoc_ok = 0, assoc_tot = 0;
    for (const auto& pr : sp.bonded_pairs) {
        for (int dir = 0; dir < 2; ++dir) {
            int cue = (dir == 0) ? pr.first : pr.second;
            int tgt = (dir == 0) ? pr.second : pr.first;
            int cue_cls = sp.known_cls[cue];
            for (const auto& xv : bank.test_vecs[cue_cls]) {
                int pred_p = ag.predict_assoc_partner(xv.data(), cue);
                if (pred_p == tgt) assoc_ok++;
                assoc_tot++;
            }
        }
    }
    m.silent_assoc_acc = static_cast<double>(assoc_ok) / std::max(1, assoc_tot);

    HealthSnapshot hs = ag.get_health();
    m.act_early = hs.act_early;
    m.act_mid = hs.act_mid;
    m.act_late = hs.act_late;
    m.quiet_frac = hs.quiet_frac;
    m.dead_frac = hs.dead_frac;
    m.seize_frac = hs.seize_frac;

    m.all_finite = ag.verify_finite() &&
                   std::isfinite(m.macro_f1) && std::isfinite(m.stranger_fp) &&
                   std::isfinite(m.silent_assoc_acc);
    return m;
}

static SeedMetrics run_seed(const ClipBank& bank, ArmMode m, uint64_t seed, int horizon) {
    SeedSpec sp = make_seed_spec(seed);
    auto stream = generate_irregular_stream(seed, horizon);
    auto ag = make_agent(m, seed, horizon);

    for (int t = 0; t < horizon; ++t) {
        const auto& ev = stream[t];
        if (ev.is_wake) {
            int cls = sp.known_cls[ev.entity];
            const auto& pool = bank.train_vecs[cls];
            const float* x = pool[static_cast<size_t>(ev.photo_idx) % pool.size()].data();
            ag->step(x, ev.entity, ev.valence, ev.conflict, ev.has_valence, t);
        } else {
            ag->step(nullptr, -1, 0.0f, 0.0f, false, t);
        }
    }

    SeedMetrics res = evaluate_agent_metrics(bank, sp, *ag);
    bool twin_fin = true;
    evaluate_twin_fork(bank, sp, m, seed, res.same_photo_twin_div, res.twin_val_gap,
                       res.twin_bcast_div, res.twin_unrel_div, res.twin_unrel_val_gap,
                       res.specificity_gap, twin_fin);
    res.all_finite = res.all_finite && twin_fin &&
                     std::isfinite(res.same_photo_twin_div) &&
                     std::isfinite(res.twin_val_gap) &&
                     std::isfinite(res.twin_bcast_div) &&
                     std::isfinite(res.twin_unrel_div) &&
                     std::isfinite(res.twin_unrel_val_gap) &&
                     std::isfinite(res.specificity_gap);
    return res;
}

// ============================================================================
// Separate-OS-Process Byte-Exact Checkpointing Verification
// ============================================================================
static void save_ckpt_file(const SC11LongitudinalEI& ag, uint64_t seed, int horizon, int t_curr,
                           const std::string& path) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open checkpoint for writing: " + path);
    const uint32_t magic = 0x53433131; // "SC11"
    write_pod(ofs, magic);
    write_pod(ofs, seed);
    write_pod(ofs, horizon);
    write_pod(ofs, t_curr);
    ag.save_state(ofs);
}

static void run_child_resume(const ClipBank& bank, const std::string& ckpt_path, const std::string& out_path) {
    std::ifstream ifs(ckpt_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Child cannot open checkpoint: " + ckpt_path);
    uint32_t magic = 0;
    read_pod(ifs, magic);
    if (magic != 0x53433131) throw std::runtime_error("Invalid checkpoint magic");
    uint64_t seed = 0;
    int horizon = 0, t_curr = 0;
    read_pod(ifs, seed);
    read_pod(ifs, horizon);
    read_pod(ifs, t_curr);

    SC11LongitudinalEI ag(ArmMode::SC11_LONGITUDINAL_EI, seed, horizon);
    ag.load_state(ifs);

    SeedSpec sp = make_seed_spec(seed);
    auto stream = generate_irregular_stream(seed, horizon);
    for (int t = t_curr; t < horizon; ++t) {
        const auto& ev = stream[t];
        if (ev.is_wake) {
            int cls = sp.known_cls[ev.entity];
            const auto& pool = bank.train_vecs[cls];
            const float* x = pool[static_cast<size_t>(ev.photo_idx) % pool.size()].data();
            ag.step(x, ev.entity, ev.valence, ev.conflict, ev.has_valence, t);
        } else {
            ag.step(nullptr, -1, 0.0f, 0.0f, false, t);
        }
    }

    SeedMetrics m = evaluate_agent_metrics(bank, sp, ag);
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Child cannot write resume out: " + out_path);
    write_pod(ofs, m);
    write_vec(ofs, ag.W_id);
    write_vec(ofs, ag.W_lat_cons);
    write_vec(ofs, ag.W_attr_cons);
    write_pod(ofs, ag.mu_mood);
    write_pod(ofs, ag.nu_NE);
    write_pod(ofs, ag.nu_DA);
}

static double verify_os_checkpoint(const ClipBank& bank, const std::string& bin_path,
                                   const std::string& data_dir, uint64_t seed, int horizon) {
    int t_split = horizon / 2;
    SeedSpec sp = make_seed_spec(seed);
    auto stream = generate_irregular_stream(seed, horizon);

    SC11LongitudinalEI ag_unint(ArmMode::SC11_LONGITUDINAL_EI, seed, horizon);
    std::string ckpt_path = "/tmp/so11_e3_ckpt_" + std::to_string(seed) + ".bin";
    std::string out_path  = "/tmp/so11_e3_res_" + std::to_string(seed) + ".bin";

    for (int t = 0; t < horizon; ++t) {
        if (t == t_split) {
            save_ckpt_file(ag_unint, seed, horizon, t_split, ckpt_path);
        }
        const auto& ev = stream[t];
        if (ev.is_wake) {
            int cls = sp.known_cls[ev.entity];
            const auto& pool = bank.train_vecs[cls];
            const float* x = pool[static_cast<size_t>(ev.photo_idx) % pool.size()].data();
            ag_unint.step(x, ev.entity, ev.valence, ev.conflict, ev.has_valence, t);
        } else {
            ag_unint.step(nullptr, -1, 0.0f, 0.0f, false, t);
        }
    }
    SeedMetrics m_unint = evaluate_agent_metrics(bank, sp, ag_unint);

    std::string cmd = bin_path + " --resume-ckpt \"" + ckpt_path + "\" --resume-out \"" + out_path +
                      "\" --data-dir \"" + data_dir + "\"";
    int rc = std::system(cmd.c_str());
    if (rc != 0) throw std::runtime_error("Child checkpoint process failed with rc=" + std::to_string(rc));

    SeedMetrics m_child{};
    std::vector<float> W_id_c, W_lat_c, W_attr_c;
    float mood_c = 0.0f, ne_c = 0.0f, da_c = 0.0f;
    {
        std::ifstream ifs(out_path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Parent cannot read resume out: " + out_path);
        read_pod(ifs, m_child);
        read_vec(ifs, W_id_c);
        read_vec(ifs, W_lat_c);
        read_vec(ifs, W_attr_c);
        read_pod(ifs, mood_c);
        read_pod(ifs, ne_c);
        read_pod(ifs, da_c);
    }

    std::filesystem::remove(ckpt_path);
    std::filesystem::remove(out_path);

    double diff = 0.0;
    diff = std::max(diff, std::abs(m_child.macro_f1 - m_unint.macro_f1));
    diff = std::max(diff, std::abs(m_child.stranger_fp - m_unint.stranger_fp));
    diff = std::max(diff, std::abs(m_child.silent_assoc_acc - m_unint.silent_assoc_acc));
    diff = std::max(diff, std::abs(static_cast<double>(mood_c - ag_unint.mu_mood)));
    diff = std::max(diff, std::abs(static_cast<double>(ne_c - ag_unint.nu_NE)));
    diff = std::max(diff, std::abs(static_cast<double>(da_c - ag_unint.nu_DA)));
    for (size_t i = 0; i < W_id_c.size(); ++i) diff = std::max(diff, std::abs(static_cast<double>(W_id_c[i] - ag_unint.W_id[i])));
    for (size_t i = 0; i < W_lat_c.size(); ++i) diff = std::max(diff, std::abs(static_cast<double>(W_lat_c[i] - ag_unint.W_lat_cons[i])));
    for (size_t i = 0; i < W_attr_c.size(); ++i) diff = std::max(diff, std::abs(static_cast<double>(W_attr_c[i] - ag_unint.W_attr_cons[i])));
    return diff;
}

static std::string resolve_data_dir(const std::string& cli_dir) {
    if (!cli_dir.empty()) return cli_dir;
    const char* home = std::getenv("HOME");
    std::string h = home ? home : ".";
    std::string p1 = h + "/sc_so10_e35_cifar100";
    std::string p2 = h + "/.cache/synaptic-continuum/so10_e35_cifar100";
    if (std::filesystem::exists(p1 + "/pixel_single_zca.bin")) return p1;
    return p2;
}

} // namespace so11e3

int main(int argc, char** argv) {
    using namespace so11e3;

    uint64_t seed_start = 216301;
    int n_roots = 4;
    int horizon = 50000;
    int ckpt_seeds = 2;
    std::string data_dir;
    std::string out_path;
    std::string resume_ckpt;
    std::string resume_out;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (arg == "--horizon" && i + 1 < argc) horizon = std::stoi(argv[++i]);
        else if (arg == "--ckpt-seeds" && i + 1 < argc) ckpt_seeds = std::stoi(argv[++i]);
        else if (arg == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--resume-ckpt" && i + 1 < argc) resume_ckpt = argv[++i];
        else if (arg == "--resume-out" && i + 1 < argc) resume_out = argv[++i];
    }

    data_dir = resolve_data_dir(data_dir);
    ClipBank bank;
    bank.load_fail_closed(data_dir + "/pixel_single_zca.bin", PINNED_SINGLE_SHA);

    if (!resume_ckpt.empty()) {
        if (resume_out.empty()) throw std::runtime_error("--resume-out required with --resume-ckpt");
        run_child_resume(bank, resume_ckpt, resume_out);
        return 0;
    }

    std::printf("SO-11 Thrust 3: Longitudinal Real-Perception Observatory (T=%d)\n", horizon);
    std::printf("Data dir: %s | SHA256=%s\n", data_dir.c_str(), bank.sha256.c_str());
    std::printf("Seeds: %llu..%llu (n=%d)\n\n",
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_roots - 1),
                n_roots);

    auto t0 = std::chrono::steady_clock::now();

    constexpr int n_arms = static_cast<int>(ArmMode::N_ARMS);
    std::vector<std::vector<SeedMetrics>> results(n_arms, std::vector<SeedMetrics>(n_roots));

    int n_threads = static_cast<int>(std::thread::hardware_concurrency());
    if (n_threads <= 0) n_threads = 4;
    int total_jobs = n_arms * n_roots;
    n_threads = std::min(n_threads, total_jobs);

    std::vector<std::thread> workers;
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            for (int job = tid; job < total_jobs; job += n_threads) {
                int a = job / n_roots;
                int k = job % n_roots;
                results[a][k] = run_seed(bank, static_cast<ArmMode>(a), seed_start + k, horizon);
            }
        });
    }
    for (auto& th : workers) th.join();

    int n_ckpt = std::min(ckpt_seeds, n_roots);
    double max_ckpt_diff = 0.0;
    for (int k = 0; k < n_ckpt; ++k) {
        double d = verify_os_checkpoint(bank, argv[0], data_dir, seed_start + k, horizon);
        max_ckpt_diff = std::max(max_ckpt_diff, d);
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_sec = std::chrono::duration<double>(t1 - t0).count();

    std::printf("%-26s | %7s | %6s | %8s | %9s | %10s | %9s | %10s | %8s | %7s | %6s | %7s | %5s\n",
                "Arm", "MacroF1", "StrFP", "SilAssoc", "RelTwinDv", "UnrlTwinDv", "RelValGap", "UnrlValGap", "SpecGap", "QuietFr", "DeadFr", "SeizeFr", "Fin");
    std::printf("%s\n", std::string(146, '-').c_str());

    auto mean_of = [](const std::vector<SeedMetrics>& v, auto fn) {
        double s = 0.0;
        for (const auto& x : v) s += fn(x);
        return s / v.size();
    };

    for (int a = 0; a < n_arms; ++a) {
        const auto& v = results[a];
        bool fin_all = true;
        for (const auto& x : v) fin_all = fin_all && x.all_finite;
        std::printf("%-26s | %7.4f | %6.4f | %8.4f | %9.4f | %10.4f | %+9.4f | %+10.4f | %+8.4f | %7.4f | %6.4f | %7.4f | %5s\n",
                    arm_name(static_cast<ArmMode>(a)).c_str(),
                    mean_of(v, [](const SeedMetrics& x){ return x.macro_f1; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.stranger_fp; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.silent_assoc_acc; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.same_photo_twin_div; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.twin_unrel_div; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.twin_val_gap; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.twin_unrel_val_gap; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.specificity_gap; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.quiet_frac; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.dead_frac; }),
                    mean_of(v, [](const SeedMetrics& x){ return x.seize_frac; }),
                    fin_all ? "true" : "false");
    }
    std::printf("\nOS-Process Checkpointing (t=%d, n=%d): max_diff=%.10f\n", horizon / 2, n_ckpt, max_ckpt_diff);
    std::printf("Wall time: %.2f s\n", wall_sec);

    if (!out_path.empty()) {
        std::ofstream js(out_path);
        if (!js) throw std::runtime_error("Cannot open --out: " + out_path);
        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"experiment\": \"SO11_T3_LONGITUDINAL_CLIP\",\n";
        js << "  \"horizon\": " << horizon << ",\n";
        js << "  \"seed_start\": " << seed_start << ",\n";
        js << "  \"n_roots\": " << n_roots << ",\n";
        js << "  \"sha256_single\": \"" << bank.sha256 << "\",\n";
        js << "  \"os_ckpt_t_split\": " << (horizon / 2) << ",\n";
        js << "  \"os_ckpt_n_roots\": " << n_ckpt << ",\n";
        js << "  \"os_ckpt_max_diff\": " << std::setprecision(12) << max_ckpt_diff << std::setprecision(6) << ",\n";
        js << "  \"wall_sec\": " << wall_sec << ",\n";
        js << "  \"arms\": {\n";
        for (int a = 0; a < n_arms; ++a) {
            const auto& v = results[a];
            bool fin_all = true;
            for (const auto& x : v) fin_all = fin_all && x.all_finite;
            js << "    \"" << arm_name(static_cast<ArmMode>(a)) << "\": {\n";
            js << "      \"macro_f1\": " << mean_of(v, [](const SeedMetrics& x){ return x.macro_f1; }) << ",\n";
            js << "      \"stranger_fp\": " << mean_of(v, [](const SeedMetrics& x){ return x.stranger_fp; }) << ",\n";
            js << "      \"silent_assoc_acc\": " << mean_of(v, [](const SeedMetrics& x){ return x.silent_assoc_acc; }) << ",\n";
            js << "      \"same_photo_twin_div\": " << mean_of(v, [](const SeedMetrics& x){ return x.same_photo_twin_div; }) << ",\n";
            js << "      \"rel_twin_div\": " << mean_of(v, [](const SeedMetrics& x){ return x.same_photo_twin_div; }) << ",\n";
            js << "      \"twin_val_gap\": " << mean_of(v, [](const SeedMetrics& x){ return x.twin_val_gap; }) << ",\n";
            js << "      \"rel_val_gap\": " << mean_of(v, [](const SeedMetrics& x){ return x.twin_val_gap; }) << ",\n";
            js << "      \"twin_bcast_div\": " << mean_of(v, [](const SeedMetrics& x){ return x.twin_bcast_div; }) << ",\n";
            js << "      \"twin_unrel_div\": " << mean_of(v, [](const SeedMetrics& x){ return x.twin_unrel_div; }) << ",\n";
            js << "      \"unrl_twin_div\": " << mean_of(v, [](const SeedMetrics& x){ return x.twin_unrel_div; }) << ",\n";
            js << "      \"twin_unrel_val_gap\": " << mean_of(v, [](const SeedMetrics& x){ return x.twin_unrel_val_gap; }) << ",\n";
            js << "      \"unrl_val_gap\": " << mean_of(v, [](const SeedMetrics& x){ return x.twin_unrel_val_gap; }) << ",\n";
            js << "      \"specificity_gap\": " << mean_of(v, [](const SeedMetrics& x){ return x.specificity_gap; }) << ",\n";
            js << "      \"act_early\": " << mean_of(v, [](const SeedMetrics& x){ return x.act_early; }) << ",\n";
            js << "      \"act_mid\": " << mean_of(v, [](const SeedMetrics& x){ return x.act_mid; }) << ",\n";
            js << "      \"act_late\": " << mean_of(v, [](const SeedMetrics& x){ return x.act_late; }) << ",\n";
            js << "      \"quiet_frac\": " << mean_of(v, [](const SeedMetrics& x){ return x.quiet_frac; }) << ",\n";
            js << "      \"dead_frac\": " << mean_of(v, [](const SeedMetrics& x){ return x.dead_frac; }) << ",\n";
            js << "      \"seize_frac\": " << mean_of(v, [](const SeedMetrics& x){ return x.seize_frac; }) << ",\n";
            js << "      \"all_finite\": " << (fin_all ? "true" : "false") << ",\n";
            js << "      \"per_seed\": [\n";
            for (int k = 0; k < n_roots; ++k) {
                const auto& x = v[k];
                js << "        {\"seed\": " << (seed_start + k)
                   << ", \"macro_f1\": " << x.macro_f1
                   << ", \"stranger_fp\": " << x.stranger_fp
                   << ", \"silent_assoc_acc\": " << x.silent_assoc_acc
                   << ", \"same_photo_twin_div\": " << x.same_photo_twin_div
                   << ", \"rel_twin_div\": " << x.same_photo_twin_div
                   << ", \"twin_val_gap\": " << x.twin_val_gap
                   << ", \"rel_val_gap\": " << x.twin_val_gap
                   << ", \"twin_bcast_div\": " << x.twin_bcast_div
                   << ", \"twin_unrel_div\": " << x.twin_unrel_div
                   << ", \"unrl_twin_div\": " << x.twin_unrel_div
                   << ", \"twin_unrel_val_gap\": " << x.twin_unrel_val_gap
                   << ", \"unrl_val_gap\": " << x.twin_unrel_val_gap
                   << ", \"specificity_gap\": " << x.specificity_gap
                   << ", \"act_early\": " << x.act_early
                   << ", \"act_mid\": " << x.act_mid
                   << ", \"act_late\": " << x.act_late
                   << ", \"quiet_frac\": " << x.quiet_frac
                   << ", \"dead_frac\": " << x.dead_frac
                   << ", \"seize_frac\": " << x.seize_frac
                   << ", \"all_finite\": " << (x.all_finite ? "true" : "false")
                   << "}" << (k + 1 < n_roots ? "," : "") << "\n";
            }
            js << "      ]\n";
            js << "    }" << (a + 1 < n_arms ? "," : "") << "\n";
        }
        js << "  }\n}\n";
    }
    return 0;
}
