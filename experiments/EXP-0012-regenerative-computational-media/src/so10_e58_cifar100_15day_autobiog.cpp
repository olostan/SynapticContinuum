// SO-10 Wave 18 — Epoch 58: 15-Day, T=10,000-Tick Visual Autobiographical Scaling Stress Test
// on Public CIFAR-100 (20 Superclasses, 30 Named Individuals, 14 Silent Nights, Multi-Day Updates)
//
// Scientific Question:
//   Scaling Epoch 55's list-free visual autobiographical inner life 2.5x in named individuals
//   (12 -> 30 across 15 CIFAR-100 superclasses, 2 per superclass + 15 same-superclass stranger foils)
//   and 2.86x in time (3,500 -> 10,000 ticks: 20% waking visual encounters, 80% complete visual
//   darkness x_t=0 across 14 silent nights, ZERO replay buffer):
//   Where does list-free autobiographical memory hold vs saturate?
//
// Timeline (T = 10,000 ticks total: 2,000 waking = 20.0%, 8,000 dark = 80.0%, 14 silent nights):
//   - IT-Cortex Unsupervised Warm-up (2 passes, no labels)
//   - DAYS 1..5   (t=0..3250):     5 x (140 wake + 510 dark) = 700 wake, 2550 dark
//                                  Introduce Early Cohort: individuals 0..14
//   - DAYS 6..10  (t=3250..6500):  5 x (140 wake + 510 dark) = 700 wake, 2550 dark
//                                  Introduce Mid Cohort: individuals 15..29 + update 6 early individuals
//   - DAYS 11..14 (t=6500..9900):  4 x (125 wake + 725 dark) = 500 wake, 2900 dark
//                                  Introduce 6 cross-individual bonds + 6 more updates
//   - DAY 15      (t=9900..10000): 100 wake (final distractors), then Day-15 Evaluation (plasticity FROZEN)
//
// Arms (n=8 disjoint seeds 115801..115808):
//   1. AUTOBIO_15DAY_D1024          (D_HIPP=1024 + DG homeostasis + 14 silent nights + broadcasts)
//   2. AUTOBIO_15DAY_D512           (D_HIPP=512 capacity scaling test)
//   3. AUTOBIO_15DAY_NO_NIGHTS      (D_HIPP=1024, 0 silent night ticks)
//   4. AUTOBIO_15DAY_NEOCORTEX_ONLY (Dense neocortex only)
//   5. ONLINE_MLP_EWC_15DAY         (Standard continual-learning comparator across 10,000 ticks)
//
// Build:
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e58_cifar100_15day_autobiog.cpp -o build/so10_e58_cifar100_15day_autobiog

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
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace so10e58 {

constexpr int D_IN   = 512;
constexpr int D_IT   = 160;
constexpr int K_IT   = 10;
constexpr int K_SP   = 20;
constexpr int D_HIPP_MAX = 1024;
constexpr int D_CORT = 256;

constexpr int N_CLASSES = 20;     // CIFAR-100 20 superclasses
constexpr int N_IND_CLASSES = 15; // Superclasses 0..14 host 2 individuals each
constexpr int N_NAMED_IDS = 30;   // 30 named individuals
constexpr int N_IDS = 31;         // 0 = ID_NONE, 1..30 = named individuals
constexpr int ID_NONE = 0;

constexpr int N_EVENTS = 5;
constexpr int EVT_CALM           = 0;
constexpr int EVT_BROKEN_VASE    = 1;
constexpr int EVT_LOST_TOY       = 2;
constexpr int EVT_FOUND_TREASURE = 3;
constexpr int EVT_CHASED_BIRD    = 4;

constexpr int T_TOTAL = 10000;
constexpr int N_NIGHTS = 14;
constexpr int PINGS_PER_NIGHT = 3;
constexpr int N_PINGS = N_NIGHTS * PINGS_PER_NIGHT; // 42 unpredictable pings

constexpr double REWARD_HIT   = 2.5;
constexpr double PENALTY_SPAM = 0.5;
constexpr int H_MLP = 128;

static const std::string PINNED_SINGLE_SHA = "1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc";
static const std::string PINNED_COMP_SHA   = "a4aebd99f13fa695644b05a05151a9211ffec689707478abf6789db3d517a800";

enum class ArmMode : int32_t {
    AUTOBIO_15DAY_D1024          = 0,
    AUTOBIO_15DAY_D512           = 1,
    AUTOBIO_15DAY_NO_NIGHTS      = 2,
    AUTOBIO_15DAY_NEOCORTEX_ONLY = 3,
    ONLINE_MLP_EWC_15DAY         = 4
};

static std::string arm_name(ArmMode m) {
    switch (m) {
        case ArmMode::AUTOBIO_15DAY_D1024:          return "AUTOBIO_15DAY_D1024";
        case ArmMode::AUTOBIO_15DAY_D512:           return "AUTOBIO_15DAY_D512";
        case ArmMode::AUTOBIO_15DAY_NO_NIGHTS:      return "AUTOBIO_15DAY_NO_NIGHTS";
        case ArmMode::AUTOBIO_15DAY_NEOCORTEX_ONLY: return "AUTOBIO_15DAY_NEOCORTEX_ONLY";
        case ArmMode::ONLINE_MLP_EWC_15DAY:         return "ONLINE_MLP_EWC_15DAY";
    }
    return "UNKNOWN";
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
// Fail-Closed SHA-256 & CIFAR-100 Binary Loader (from E35)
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

        train_vecs.assign(N_CLASSES, {});
        test_vecs.assign(N_CLASSES, {});
        for (int i = 0; i < n; ++i) {
            int lbl = labels[i];
            if (lbl < 0 || lbl >= N_CLASSES) throw std::runtime_error("FAIL-CLOSED: Label out of range");
            std::array<float, D_IN> v{};
            for (int j = 0; j < D_IN; ++j) {
                v[j] = flat[static_cast<size_t>(i) * D_IN + j];
                if (!std::isfinite(v[j])) throw std::runtime_error("FAIL-CLOSED: Non-finite float in " + path);
            }
            l2_normalize(v.data(), D_IN);
            if (is_train[i]) train_vecs[lbl].push_back(v);
            else test_vecs[lbl].push_back(v);
        }
        for (int c = 0; c < N_CLASSES; ++c) {
            if (train_vecs[c].empty() || test_vecs[c].empty()) {
                throw std::runtime_error("FAIL-CLOSED: Empty split for class " + std::to_string(c));
            }
        }
    }
};

struct CompBank {
    struct Item {
        std::array<float, D_IN> vec{};
        int fg = -1;
        int bg = -1;
    };
    std::vector<Item> items;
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
        std::vector<int32_t> fg(n), bg(n);
        ifs.read(reinterpret_cast<char*>(flat.data()), flat.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(fg.data()), fg.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(bg.data()), bg.size() * sizeof(int32_t));
        if (!ifs) throw std::runtime_error("FAIL-CLOSED: Truncated binary " + path);

        items.resize(n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < D_IN; ++j) {
                items[i].vec[j] = flat[static_cast<size_t>(i) * D_IN + j];
                if (!std::isfinite(items[i].vec[j])) throw std::runtime_error("FAIL-CLOSED: Non-finite float in " + path);
            }
            l2_normalize(items[i].vec.data(), D_IN);
            items[i].fg = fg[i];
            items[i].bg = bg[i];
            if (items[i].fg < 0 || items[i].fg >= N_CLASSES || items[i].bg < 0 || items[i].bg >= N_CLASSES) {
                throw std::runtime_error("FAIL-CLOSED: Comp label out of range");
            }
        }
    }
};

static std::vector<float> make_ortho_matrix(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(static_cast<size_t>(rows) * cols);
    for (int i = 0; i < rows; ++i) {
        float* row = &M[static_cast<size_t>(i) * cols];
        for (int j = 0; j < cols; ++j) row[j] = nd(rng);
        for (int p = 0; p < i; ++p) {
            const float* prev = &M[static_cast<size_t>(p) * cols];
            float proj = dot_vec(row, prev, cols);
            for (int j = 0; j < cols; ++j) row[j] -= proj * prev[j];
        }
        l2_normalize(row, cols);
    }
    return M;
}

// ============================================================================
// Unsupervised Competitive IT-Cortex Visual Front-End
// ============================================================================
class ITCortexLayer {
public:
    std::vector<float> W_it;
    std::vector<float> theta;
    std::vector<float> win_cnt;

    explicit ITCortexLayer(uint64_t seed) {
        std::mt19937_64 rng(splitmix64(seed ^ 0x17C07ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        W_it.resize(static_cast<size_t>(D_IT) * D_IN);
        for (int i = 0; i < D_IT; ++i) {
            for (int c = 0; c < D_IN; ++c) W_it[i * D_IN + c] = nd(rng);
            l2_normalize(&W_it[i * D_IN], D_IN);
        }
        theta.assign(D_IT, 0.0f);
        win_cnt.assign(D_IT, 0.0f);
    }

    void encode(const float* x, float* y_it, bool learn) {
        std::array<float, D_IT> sim{}, score{}, tmp{};
        for (int i = 0; i < D_IT; ++i) {
            sim[i] = dot_vec(&W_it[i * D_IN], x, D_IN);
            score[i] = sim[i] - theta[i];
        }
        tmp = score;
        std::nth_element(tmp.begin(), tmp.begin() + (D_IT - K_IT), tmp.end());
        float thresh = tmp[D_IT - K_IT];

        std::array<int, K_IT> winners{};
        int nw = 0;
        for (int i = 0; i < D_IT && nw < K_IT; ++i) {
            if (score[i] >= thresh) winners[nw++] = i;
        }
        std::fill(y_it, y_it + D_IT, 0.0f);
        for (int idx = 0; idx < nw; ++idx) {
            int i = winners[idx];
            y_it[i] = std::exp(clampf(10.0f * sim[i], -8.0f, 8.0f));
        }
        l2_normalize(y_it, D_IT);

        if (learn) {
            const float target_freq = static_cast<float>(K_IT) / D_IT;
            std::array<bool, D_IT> is_win{};
            is_win.fill(false);
            for (int idx = 0; idx < nw; ++idx) is_win[winners[idx]] = true;

            for (int i = 0; i < D_IT; ++i) {
                if (is_win[i]) {
                    win_cnt[i] += 1.0f;
                    float eta = 0.45f / (1.0f + 0.15f * win_cnt[i]);
                    float* wi = &W_it[i * D_IN];
                    for (int c = 0; c < D_IN; ++c) wi[c] += eta * (x[c] - wi[c]);
                    l2_normalize(wi, D_IN);
                    theta[i] = clampf(theta[i] + 0.004f * (1.0f - target_freq), -0.04f, 0.08f);
                } else {
                    theta[i] = clampf(theta[i] - 0.004f * target_freq, -0.04f, 0.08f);
                }
            }
        }
    }

    bool check_finite() const {
        return all_finite(W_it) && all_finite(theta) && all_finite(win_cnt);
    }
};

// ============================================================================
// Unified Organism Interface
// ============================================================================
struct IInnerLifeAgent {
    virtual ~IInnerLifeAgent() = default;
    virtual int hipp_dim() const = 0;
    virtual void warmup_it(const float* x) = 0;
    virtual void observe(const float* x, int class_label, int event_label, int id_label,
                         float unresolved_salience, bool is_update) = 0;
    virtual void co_experience_pair(const float* x_a, const float* x_b) = 0;
    virtual void enter_darkness() = 0;
    virtual void step_dark_tick(bool& out_emit, std::vector<float>& out_bt) = 0;
    virtual std::array<float, D_IN> introspect_readout() const = 0;
    virtual void get_z_curr(std::vector<float>& out_z) const = 0;
    virtual void encode_probe_vec(const float* x, std::vector<float>& out_z) const = 0;
    virtual std::array<float, D_IN> project_W_in(const std::vector<float>& z) const = 0;
    virtual int predict_class(const float* x) const = 0;
    virtual void predict_id_probs(const float* x, std::array<float, N_IDS>& probs) const = 0;
    virtual void predict_id_probs_from_z(const std::vector<float>& z, std::array<float, N_IDS>& probs) const = 0;
    virtual void predict_event_probs(const float* x, std::array<float, N_EVENTS>& probs) const = 0;
    virtual void predict_partner_id_probs(const float* x, std::array<float, N_IDS>& probs) const = 0;
    virtual bool verify_finite() const = 0;
};

// ============================================================================
// 1. Unified Dual-Stream Neocortical-Hippocampal Visual Inner Life (D_HIPP=512 or 1024)
// ============================================================================
class DualStreamVisualInnerLifeOrganism : public IInnerLifeAgent {
public:
    ArmMode mode;
    int d_hipp;
    ITCortexLayer it_layer;

    // --- Dense Neocortical Semantic Stream ---
    std::vector<float> P_vis;       // [D_CORT x D_IN]
    std::vector<float> W_cort_cls;  // [N_CLASSES x D_CORT]
    std::vector<float> W_cort_evt;  // [N_EVENTS x D_CORT]
    std::vector<float> W_cort_id;   // [N_IDS x D_CORT]
    std::vector<float> W_cort_lat;  // [D_CORT x D_CORT]
    std::vector<float> w_cort_cur;  // [D_CORT]

    // --- Sparse Hippocampal Active-Dendrite Episodic Stream ---
    std::vector<float> W_in;        // [d_hipp x D_IN]
    std::vector<float> W_attr;      // [d_hipp x d_hipp]
    std::vector<float> W_inh;       // [d_hipp x d_hipp]
    std::vector<float> W_lat;       // [d_hipp x d_hipp]

    std::vector<float> W_hipp_cls;  // [N_CLASSES x d_hipp]
    std::vector<float> W_hipp_evt;  // [N_EVENTS x d_hipp]
    std::vector<float> W_hipp_id;   // [N_IDS x d_hipp]
    std::vector<float> w_hipp_cur;  // [d_hipp]

    std::vector<float> omega_hipp;  // [d_hipp]
    std::vector<float> e_exc;       // [d_hipp]
    std::vector<float> h_hab;       // [d_hipp]
    std::vector<float> h_gw;        // [d_hipp]
    std::vector<float> b_homeo;     // [d_hipp]
    std::vector<float> z_curr;      // [d_hipp]

    std::mt19937_64 silent_rng;

    DualStreamVisualInnerLifeOrganism(ArmMode m, int d_h, uint64_t seed)
        : mode(m),
          d_hipp(d_h),
          it_layer(seed ^ 0xE58A001ULL),
          silent_rng(splitmix64(seed ^ 0xE58B002ULL)) {
        std::mt19937_64 rg(splitmix64(seed ^ 0xE58D004ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        P_vis = make_ortho_matrix(D_CORT, D_IN, seed ^ 0xE58E005ULL);
        W_cort_cls.assign(N_CLASSES * D_CORT, 0.0f);
        W_cort_evt.assign(N_EVENTS * D_CORT, 0.0f);
        W_cort_id.assign(N_IDS * D_CORT, 0.0f);
        W_cort_lat.assign(D_CORT * D_CORT, 0.0f);
        w_cort_cur.assign(D_CORT, 0.0f);

        W_in.resize(static_cast<size_t>(d_hipp) * D_IN);
        for (int i = 0; i < d_hipp; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[static_cast<size_t>(i) * D_IN + c] = nd(rg);
            l2_normalize(&W_in[static_cast<size_t>(i) * D_IN], D_IN);
        }
        W_attr.assign(static_cast<size_t>(d_hipp) * d_hipp, 0.0f);
        W_inh.assign(static_cast<size_t>(d_hipp) * d_hipp, 0.0f);
        W_lat.assign(static_cast<size_t>(d_hipp) * d_hipp, 0.0f);

        W_hipp_cls.assign(N_CLASSES * d_hipp, 0.0f);
        W_hipp_evt.assign(N_EVENTS * d_hipp, 0.0f);
        W_hipp_id.assign(N_IDS * d_hipp, 0.0f);
        w_hipp_cur.assign(d_hipp, 0.0f);

        omega_hipp.assign(d_hipp, 0.0f);
        e_exc.assign(d_hipp, 0.02f);
        h_hab.assign(d_hipp, 0.0f);
        h_gw.assign(d_hipp, 0.0f);
        b_homeo.assign(d_hipp, 0.0f);
        z_curr.assign(d_hipp, 0.0f);
    }

    int hipp_dim() const override { return d_hipp; }

    void warmup_it(const float* x) override {
        std::array<float, D_IT> y_tmp{};
        it_layer.encode(x, y_tmp.data(), true);
    }

    void encode_cort(const float* x, std::array<float, D_CORT>& h_cort) const {
        for (int i = 0; i < D_CORT; ++i) {
            float v_raw = dot_vec(&P_vis[static_cast<size_t>(i) * D_IN], x, D_IN);
            h_cort[i] = std::tanh(1.5f * v_raw);
        }
        l2_normalize(h_cort.data(), D_CORT);
    }

    void kwta_select(const float* u, float* z, int k) const {
        std::array<float, D_HIPP_MAX> tmp{};
        for (int i = 0; i < d_hipp; ++i) tmp[i] = u[i];
        std::nth_element(tmp.begin(), tmp.begin() + (d_hipp - k), tmp.begin() + d_hipp);
        float thresh = tmp[d_hipp - k];
        std::fill(z, z + d_hipp, 0.0f);
        int cnt = 0;
        for (int i = 0; i < d_hipp && cnt < k; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) {
                z[i] = u[i];
                cnt++;
            }
        }
        if (vec_norm(z, d_hipp) > 1e-8f) l2_normalize(z, d_hipp);
    }

    float attractor_cleanup(float* z, int n_steps) const {
        std::array<float, D_HIPP_MAX> u{};
        std::array<int, K_SP> act{};
        for (int step = 0; step < n_steps; ++step) {
            int n_act = 0;
            for (int j = 0; j < d_hipp && n_act < K_SP; ++j) {
                if (z[j] > 1e-5f) act[n_act++] = j;
            }
            for (int i = 0; i < d_hipp; ++i) {
                double s = 0.0;
                const float* row = &W_attr[static_cast<size_t>(i) * d_hipp];
                for (int a = 0; a < n_act; ++a) {
                    int j = act[a];
                    s += row[j] * z[j];
                }
                u[i] = std::max(0.0f, 0.45f * z[i] + 0.55f * static_cast<float>(s));
            }
            kwta_select(u.data(), z, K_SP);
        }
        int n_act = 0;
        for (int j = 0; j < d_hipp && n_act < K_SP; ++j) {
            if (z[j] > 1e-5f) act[n_act++] = j;
        }
        double energy = 0.0;
        for (int a = 0; a < n_act; ++a) {
            int i = act[a];
            const float* row = &W_attr[static_cast<size_t>(i) * d_hipp];
            double s = 0.0;
            for (int b = 0; b < n_act; ++b) {
                int j = act[b];
                s += row[j] * z[j];
            }
            energy += z[i] * s;
        }
        return static_cast<float>(energy);
    }

    void encode_hipp(const float* x, float* z, bool with_cleanup = true) const {
        std::array<float, D_HIPP_MAX> u_ff{};
        for (int i = 0; i < d_hipp; ++i) {
            float sim = dot_vec(&W_in[static_cast<size_t>(i) * D_IN], x, D_IN);
            u_ff[i] = std::exp(clampf(13.0f * (sim - 0.05f - b_homeo[i]), -10.0f, 8.0f));
        }
        kwta_select(u_ff.data(), z, K_SP);

        const float beta_inh = 0.55f;
        std::array<float, D_HIPP_MAX> u_inh{};
        std::array<int, K_SP> act{};
        for (int it = 0; it < 2; ++it) {
            int n_act = 0;
            for (int j = 0; j < d_hipp && n_act < K_SP; ++j) {
                if (z[j] > 1e-5f) act[n_act++] = j;
            }
            for (int i = 0; i < d_hipp; ++i) {
                double inh = 0.0;
                const float* row = &W_inh[static_cast<size_t>(i) * d_hipp];
                for (int a = 0; a < n_act; ++a) {
                    int j = act[a];
                    if (j != i) inh += row[j] * z[j];
                }
                u_inh[i] = std::max(0.0f, u_ff[i] - beta_inh * static_cast<float>(inh));
            }
            kwta_select(u_inh.data(), z, K_SP);
        }

        if (with_cleanup) {
            attractor_cleanup(z, 2);
        }
    }

    void observe(const float* x, int class_label, int event_label, int id_label,
                 float unresolved_salience, bool is_update) override {
        // 1. Update dense neocortical semantic stream
        {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);

            if (!is_update) {
                std::array<float, N_CLASSES> logits{}, probs{};
                for (int r = 0; r < N_CLASSES; ++r) {
                    logits[r] = dot_vec(&W_cort_cls[r * D_CORT], hc.data(), D_CORT);
                }
                softmax_probs(logits, probs);
                for (int r = 0; r < N_CLASSES; ++r) {
                    float err = ((r == class_label) ? 1.0f : 0.0f) - probs[r];
                    float* row = &W_cort_cls[r * D_CORT];
                    for (int i = 0; i < D_CORT; ++i) {
                        row[i] = clampf(row[i] + 0.35f * err * hc[i], -4.0f, 4.0f);
                    }
                }
            }

            std::array<float, N_EVENTS> elog{}, eprob{};
            for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_cort_evt[e * D_CORT], hc.data(), D_CORT);
            softmax_probs(elog, eprob);
            float lr_evt = is_update ? 0.15f : 0.05f;
            for (int e = 0; e < N_EVENTS; ++e) {
                float err = ((e == event_label) ? 1.0f : 0.0f) - eprob[e];
                float* row = &W_cort_evt[e * D_CORT];
                for (int i = 0; i < D_CORT; ++i) {
                    row[i] = clampf(row[i] + lr_evt * err * hc[i], -4.0f, 4.0f);
                }
            }

            if (!is_update) {
                std::array<float, N_IDS> ilog{}, iprob{};
                for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_cort_id[d * D_CORT], hc.data(), D_CORT);
                softmax_probs(ilog, iprob);
                for (int d = 0; d < N_IDS; ++d) {
                    float err = ((d == id_label) ? 1.0f : 0.0f) - iprob[d];
                    float* row = &W_cort_id[d * D_CORT];
                    for (int i = 0; i < D_CORT; ++i) {
                        row[i] = clampf(row[i] + 0.05f * err * hc[i], -4.0f, 4.0f);
                    }
                }
            }

            float cur_pred = 1.0f / (1.0f + std::exp(-clampf(dot_vec(w_cort_cur.data(), hc.data(), D_CORT), -10.0f, 10.0f)));
            float err_c = unresolved_salience - cur_pred;
            float lr_c = is_update ? 0.15f : 0.05f;
            for (int i = 0; i < D_CORT; ++i) {
                w_cort_cur[i] = clampf(w_cort_cur[i] + lr_c * err_c * hc[i], -4.0f, 4.0f);
            }
        }

        // 2. Update sparse hippocampal episodic stream (unless NEOCORTEX_ONLY)
        if (mode != ArmMode::AUTOBIO_15DAY_NEOCORTEX_ONLY) {
            std::array<float, D_HIPP_MAX> z{};
            encode_hipp(x, z.data(), false);
            std::array<int, K_SP> act{};
            int n_act = 0;
            for (int i = 0; i < d_hipp && n_act < K_SP; ++i) {
                if (z[i] > 1e-5f) act[n_act++] = i;
            }

            if (!is_update && id_label != ID_NONE) {
                float eta_in = 0.12f;
                std::array<bool, D_HIPP_MAX> is_win{};
                is_win.fill(false);
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    is_win[i] = true;
                    float prot = 1.0f - 0.90f * omega_hipp[i];
                    float* wi = &W_in[static_cast<size_t>(i) * D_IN];
                    for (int c = 0; c < D_IN; ++c) wi[c] += eta_in * prot * z[i] * (x[c] - wi[c]);
                    l2_normalize(wi, D_IN);
                }
                for (int i = 0; i < d_hipp; ++i) {
                    if (is_win[i]) b_homeo[i] = clampf(b_homeo[i] + 0.008f, -0.08f, 0.20f);
                    else b_homeo[i] = clampf(b_homeo[i] - 0.0002f, -0.08f, 0.20f);
                }
                encode_hipp(x, z.data(), false);
                n_act = 0;
                for (int i = 0; i < d_hipp && n_act < K_SP; ++i) {
                    if (z[i] > 1e-5f) act[n_act++] = i;
                }
            }

            if (!is_update) {
                float eta_attr = (id_label != ID_NONE) ? 0.55f : 0.10f;
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    float prot = 1.0f - 0.85f * omega_hipp[i];
                    for (int b = a + 1; b < n_act; ++b) {
                        int j = act[b];
                        size_t idx_ij = static_cast<size_t>(i) * d_hipp + j;
                        float dw = eta_attr * prot * (z[i] * z[j] - 0.5f * W_attr[idx_ij] * (z[i] * z[i] + z[j] * z[j]));
                        W_attr[idx_ij] = clampf(W_attr[idx_ij] + dw, -1.0f, 1.0f);
                        W_attr[static_cast<size_t>(j) * d_hipp + i] = W_attr[idx_ij];
                    }
                }
            }

            if (!is_update) {
                float exc_boost = (id_label != ID_NONE) ? 0.85f : 0.0f;
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    e_exc[i] = clampf(e_exc[i] + exc_boost * z[i], 0.02f, 2.5f);
                }
            } else {
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    e_exc[i] = clampf(e_exc[i] + 0.90f * z[i], 0.02f, 2.8f);
                    h_gw[i] *= 0.08f;
                    omega_hipp[i] *= 0.25f;
                }
            }

            // Event readout
            {
                std::array<float, N_EVENTS> elog{}, eprob{};
                for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_hipp_evt[e * d_hipp], z.data(), d_hipp);
                softmax_probs(elog, eprob);
                float base_lr = is_update ? 2.40f : 1.00f;
                for (int e = 0; e < N_EVENTS; ++e) {
                    float err = ((e == event_label) ? 1.0f : 0.0f) - eprob[e];
                    float* row = &W_hipp_evt[e * d_hipp];
                    for (int a = 0; a < n_act; ++a) {
                        int i = act[a];
                        float prot = is_update ? 1.0f : (1.0f - 0.995f * omega_hipp[i]);
                        row[i] = clampf(row[i] + base_lr * prot * err * z[i], -6.0f, 6.0f);
                    }
                    if (!is_update && id_label == ID_NONE) {
                        for (int i = 0; i < d_hipp; ++i) {
                            row[i] *= (1.0f - 0.00015f * (1.0f - omega_hipp[i]));
                        }
                    }
                }
            }

            // Identity readout (frozen during event-status update)
            if (!is_update) {
                std::array<float, N_IDS> ilog{}, iprob{};
                for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * d_hipp], z.data(), d_hipp);
                softmax_probs(ilog, iprob);
                float id_lr = (id_label != ID_NONE) ? 1.80f : 0.55f;
                for (int d = 0; d < N_IDS; ++d) {
                    float err = ((d == id_label) ? 1.0f : 0.0f) - iprob[d];
                    float* row = &W_hipp_id[d * d_hipp];
                    for (int a = 0; a < n_act; ++a) {
                        int i = act[a];
                        float prot = 1.0f - 0.995f * omega_hipp[i];
                        row[i] = clampf(row[i] + id_lr * prot * err * z[i], -6.0f, 6.0f);
                    }
                    if (id_label == ID_NONE) {
                        for (int i = 0; i < d_hipp; ++i) {
                            row[i] *= (1.0f - 0.00015f * (1.0f - omega_hipp[i]));
                        }
                    }
                }
            }

            // Curiosity / Unresolved-risk readout
            {
                float cur_logit = dot_vec(w_hipp_cur.data(), z.data(), d_hipp);
                float cur_pred = 1.0f / (1.0f + std::exp(-clampf(cur_logit, -10.0f, 10.0f)));
                float err_cur = unresolved_salience - cur_pred;
                float base_lr = is_update ? 2.50f : 1.15f;
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    float prot = is_update ? 1.0f : (1.0f - 0.995f * omega_hipp[i]);
                    w_hipp_cur[i] = clampf(w_hipp_cur[i] + base_lr * prot * err_cur * z[i], -6.0f, 6.0f);
                }
                if (!is_update && id_label == ID_NONE) {
                    for (int i = 0; i < d_hipp; ++i) {
                        w_hipp_cur[i] *= (1.0f - 0.00015f * (1.0f - omega_hipp[i]));
                    }
                }
            }
        }
    }

    void co_experience_pair(const float* x_a, const float* x_b) override {
        {
            std::array<float, D_CORT> ha{}, hb{};
            encode_cort(x_a, ha);
            encode_cort(x_b, hb);
            for (int i = 0; i < D_CORT; ++i) {
                float* row = &W_cort_lat[i * D_CORT];
                for (int j = 0; j < D_CORT; ++j) {
                    row[j] = clampf(row[j] + 0.04f * ha[i] * hb[j], -1.0f, 1.0f);
                }
            }
        }
        if (mode == ArmMode::AUTOBIO_15DAY_NEOCORTEX_ONLY) return;

        std::array<float, D_HIPP_MAX> za{}, zb{};
        encode_hipp(x_a, za.data(), true);
        encode_hipp(x_b, zb.data(), true);
        std::array<int, K_SP> acta{}, actb{};
        int na = 0, nb = 0;
        for (int i = 0; i < d_hipp; ++i) {
            if (za[i] > 1e-5f && na < K_SP) acta[na++] = i;
            if (zb[i] > 1e-5f && nb < K_SP) actb[nb++] = i;
        }
        const float eta_lat = 0.25f;
        for (int a = 0; a < na; ++a) {
            int i = acta[a];
            for (int b = 0; b < nb; ++b) {
                int j = actb[b];
                size_t idx_ij = static_cast<size_t>(i) * d_hipp + j;
                size_t idx_ji = static_cast<size_t>(j) * d_hipp + i;
                W_lat[idx_ij] = clampf(W_lat[idx_ij] + eta_lat * za[i] * zb[j], -1.0f, 1.0f);
                W_lat[idx_ji] = clampf(W_lat[idx_ji] + eta_lat * zb[j] * za[i], -1.0f, 1.0f);
            }
        }
    }

    void enter_darkness() override {
        std::fill(z_curr.begin(), z_curr.end(), 0.0f);
        std::fill(h_hab.begin(), h_hab.end(), 0.0f);
    }

    void step_dark_tick(bool& out_emit, std::vector<float>& out_bt) override {
        out_emit = false;
        out_bt.clear();
        if (mode == ArmMode::AUTOBIO_15DAY_NO_NIGHTS || mode == ArmMode::AUTOBIO_15DAY_NEOCORTEX_ONLY) {
            return;
        }

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::array<float, D_HIPP_MAX> z_prev{};
        for (int i = 0; i < d_hipp; ++i) z_prev[i] = z_curr[i];
        float prev_norm = vec_norm(z_prev.data(), d_hipp);

        for (int i = 0; i < d_hipp; ++i) {
            h_hab[i] = 0.94f * h_hab[i] + 0.55f * z_prev[i];
            e_exc[i] = 0.9992f * e_exc[i] + 0.0008f * 0.02f;
            h_gw[i]  = 0.9996f * h_gw[i];
        }

        std::array<float, D_HIPP_MAX> u{}, z_cand{}, lat_drive{};
        lat_drive.fill(0.0f);
        std::array<int, K_SP> prev_act{};
        int n_prev = 0;
        if (prev_norm > 0.35f) {
            for (int j = 0; j < d_hipp && n_prev < K_SP; ++j) {
                if (z_prev[j] > 1e-5f) prev_act[n_prev++] = j;
            }
            for (int i = 0; i < d_hipp; ++i) {
                double ls = 0.0;
                const float* lrow = &W_lat[static_cast<size_t>(i) * d_hipp];
                for (int a = 0; a < n_prev; ++a) ls += lrow[prev_act[a]] * z_prev[prev_act[a]];
                lat_drive[i] = static_cast<float>(ls);
            }
        }

        float exc_gain = (prev_norm > 0.35f) ? 0.35f : 0.85f;
        for (int i = 0; i < d_hipp; ++i) {
            float fg = std::max(0.02f, 1.0f - 0.85f * h_hab[i]);
            float trans_d = 0.80f * std::max(0.0f, lat_drive[i]) * fg;
            float exc_d = exc_gain * (0.35f + 0.65f * ud(silent_rng)) * ((0.01f + e_exc[i]) / (1.0f + 16.0f * h_hab[i]));
            u[i] = trans_d + exc_d;
        }
        kwta_select(u.data(), z_cand.data(), K_SP);
        float energy = attractor_cleanup(z_cand.data(), 4);

        for (int i = 0; i < d_hipp; ++i) z_curr[i] = z_cand[i];
        if (energy < 0.06f) return;

        std::array<int, K_SP> act{};
        std::array<bool, D_HIPP_MAX> is_act{};
        is_act.fill(false);
        int n_act = 0;
        for (int i = 0; i < d_hipp; ++i) {
            if (z_curr[i] > 1e-5f) {
                if (n_act < K_SP) act[n_act++] = i;
                is_act[i] = true;
            }
        }

        float cur_logit = dot_vec(w_hipp_cur.data(), z_curr.data(), d_hipp);
        float cur_prob = 1.0f / (1.0f + std::exp(-clampf(cur_logit, -10.0f, 10.0f)));
        float id_none_logit = dot_vec(&W_hipp_id[ID_NONE * d_hipp], z_curr.data(), d_hipp);
        int d_win = ID_NONE;
        float max_named_logit = -1e9f;
        for (int d = 1; d < N_IDS; ++d) {
            float l = dot_vec(&W_hipp_id[d * d_hipp], z_curr.data(), d_hipp);
            if (l > max_named_logit) { max_named_logit = l; d_win = d; }
        }

        bool is_salient_episode = (cur_prob > 0.25f) || (max_named_logit > id_none_logit);
        float d_omega = 0.0f;
        if (is_salient_episode) {
            for (int a = 0; a < n_act; ++a) {
                int i = act[a];
                float prev_om = omega_hipp[i];
                omega_hipp[i] = clampf(omega_hipp[i] + 1.50f * z_curr[i] * (1.0f - omega_hipp[i]), 0.0f, 0.998f);
                d_omega += (omega_hipp[i] - prev_om) * z_curr[i];
            }

            if (d_win != ID_NONE) {
                std::array<float, D_IN> proto{};
                proto.fill(0.0f);
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    const float* wi = &W_in[static_cast<size_t>(i) * D_IN];
                    for (int c = 0; c < D_IN; ++c) proto[c] += z_curr[i] * wi[c];
                }
                l2_normalize(proto.data(), D_IN);

                for (int j = 0; j < d_hipp; ++j) {
                    if (is_act[j]) continue;
                    float sim = dot_vec(&W_in[static_cast<size_t>(j) * D_IN], proto.data(), D_IN);
                    if (sim > 0.06f) {
                        float prot_j = 1.0f - 0.50f * omega_hipp[j];
                        W_hipp_id[d_win * d_hipp + j] = clampf(
                            W_hipp_id[d_win * d_hipp + j] - 0.015f * prot_j * sim, -6.0f, 6.0f);
                        W_hipp_id[ID_NONE * d_hipp + j] = clampf(
                            W_hipp_id[ID_NONE * d_hipp + j] + 0.010f * prot_j * sim, -6.0f, 3.0f);
                    }
                }
            }
        }

        float hab_overlap = dot_vec(h_gw.data(), z_curr.data(), d_hipp);
        constexpr float theta_energy = 0.10f;
        constexpr float theta_domega = 0.06f;
        constexpr float theta_hab    = 0.55f;

        bool ign_ok = (energy > theta_energy) && is_salient_episode && (d_win != ID_NONE) && (d_omega > theta_domega);
        bool hab_ok = (hab_overlap < theta_hab);

        if (ign_ok && hab_ok) {
            out_emit = true;
            out_bt = z_curr;
            for (int i = 0; i < d_hipp; ++i) {
                h_gw[i] += 1.00f * z_curr[i];
            }
        }
    }

    std::array<float, D_IN> introspect_readout() const override {
        std::array<float, D_IN> q{};
        q.fill(0.0f);
        for (int i = 0; i < d_hipp; ++i) {
            if (z_curr[i] == 0.0f) continue;
            const float* wrow = &W_in[static_cast<size_t>(i) * D_IN];
            float zi = z_curr[i];
            for (int d = 0; d < D_IN; ++d) q[d] += zi * wrow[d];
        }
        if (vec_norm(q.data(), D_IN) > 1e-8f) l2_normalize(q.data(), D_IN);
        return q;
    }

    void get_z_curr(std::vector<float>& out_z) const override {
        out_z = z_curr;
    }

    void encode_probe_vec(const float* x, std::vector<float>& out_z) const override {
        out_z.resize(d_hipp);
        encode_hipp(x, out_z.data(), true);
    }

    std::array<float, D_IN> project_W_in(const std::vector<float>& z) const override {
        std::array<float, D_IN> q{};
        q.fill(0.0f);
        for (int i = 0; i < d_hipp; ++i) {
            if (z[i] == 0.0f) continue;
            const float* wrow = &W_in[static_cast<size_t>(i) * D_IN];
            for (int d = 0; d < D_IN; ++d) q[d] += z[i] * wrow[d];
        }
        if (vec_norm(q.data(), D_IN) > 1e-8f) l2_normalize(q.data(), D_IN);
        return q;
    }

    int predict_class(const float* x) const override {
        std::array<float, D_CORT> hc{};
        encode_cort(x, hc);
        int best_r = 0;
        float best_s = -1e9f;
        for (int r = 0; r < N_CLASSES; ++r) {
            float s = dot_vec(&W_cort_cls[r * D_CORT], hc.data(), D_CORT);
            if (s > best_s) { best_s = s; best_r = r; }
        }
        return best_r;
    }

    void predict_id_probs(const float* x, std::array<float, N_IDS>& probs) const override {
        if (mode == ArmMode::AUTOBIO_15DAY_NEOCORTEX_ONLY) {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);
            std::array<float, N_IDS> ilog{};
            for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_cort_id[d * D_CORT], hc.data(), D_CORT);
            softmax_probs(ilog, probs);
            return;
        }
        std::array<float, D_HIPP_MAX> z{};
        encode_hipp(x, z.data(), true);
        std::array<float, N_IDS> ilog{};
        for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * d_hipp], z.data(), d_hipp);
        softmax_probs(ilog, probs);
    }

    void predict_id_probs_from_z(const std::vector<float>& z, std::array<float, N_IDS>& probs) const override {
        std::array<float, N_IDS> ilog{};
        for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * d_hipp], z.data(), d_hipp);
        softmax_probs(ilog, probs);
    }

    void predict_event_probs(const float* x, std::array<float, N_EVENTS>& probs) const override {
        if (mode == ArmMode::AUTOBIO_15DAY_NEOCORTEX_ONLY) {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);
            std::array<float, N_EVENTS> elog{};
            for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_cort_evt[e * D_CORT], hc.data(), D_CORT);
            softmax_probs(elog, probs);
            return;
        }
        std::array<float, D_HIPP_MAX> z{};
        encode_hipp(x, z.data(), true);
        std::array<float, N_EVENTS> elog{};
        for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_hipp_evt[e * d_hipp], z.data(), d_hipp);
        softmax_probs(elog, probs);
    }

    void predict_partner_id_probs(const float* x, std::array<float, N_IDS>& probs) const override {
        if (mode == ArmMode::AUTOBIO_15DAY_NEOCORTEX_ONLY) {
            std::array<float, D_CORT> hc{}, hp{};
            encode_cort(x, hc);
            for (int i = 0; i < D_CORT; ++i) {
                hp[i] = std::tanh(dot_vec(&W_cort_lat[i * D_CORT], hc.data(), D_CORT));
            }
            l2_normalize(hp.data(), D_CORT);
            std::array<float, N_IDS> ilog{};
            for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_cort_id[d * D_CORT], hp.data(), D_CORT);
            softmax_probs(ilog, probs);
            return;
        }
        std::array<float, D_HIPP_MAX> z{}, u_lat{}, zp{};
        encode_hipp(x, z.data(), true);
        std::array<int, K_SP> act{};
        int n_act = 0;
        for (int j = 0; j < d_hipp && n_act < K_SP; ++j) {
            if (z[j] > 1e-5f) act[n_act++] = j;
        }
        for (int i = 0; i < d_hipp; ++i) {
            double s = 0.0;
            const float* row = &W_lat[static_cast<size_t>(i) * d_hipp];
            for (int a = 0; a < n_act; ++a) s += row[act[a]] * z[act[a]];
            u_lat[i] = std::max(0.0f, static_cast<float>(s));
        }
        kwta_select(u_lat.data(), zp.data(), K_SP);
        attractor_cleanup(zp.data(), 2);
        std::array<float, N_IDS> ilog{};
        for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * d_hipp], zp.data(), d_hipp);
        softmax_probs(ilog, probs);
    }

    bool verify_finite() const override {
        return it_layer.check_finite() &&
               all_finite(P_vis) && all_finite(W_cort_cls) && all_finite(W_cort_evt) &&
               all_finite(W_cort_id) && all_finite(W_cort_lat) && all_finite(w_cort_cur) &&
               all_finite(W_in) && all_finite(W_attr) && all_finite(W_inh) && all_finite(W_lat) &&
               all_finite(W_hipp_cls) && all_finite(W_hipp_evt) &&
               all_finite(W_hipp_id) && all_finite(w_hipp_cur) &&
               all_finite(omega_hipp) && all_finite(e_exc) &&
               all_finite(h_hab) && all_finite(h_gw) && all_finite(b_homeo) && all_finite(z_curr);
    }
};

// ============================================================================
// 2. Continual-Learning Comparator: Online MLP + Diagonal EWC (15-Day)
// ============================================================================
class OnlineMLPEWC15Day : public IInnerLifeAgent {
public:
    std::vector<float> W1, W1_star, F1;
    std::vector<float> b1, b1_star, Fb1;
    std::vector<float> W_cls, W_cls_star, F_cls;
    std::vector<float> W_evt, W_evt_star, F_evt;
    std::vector<float> W_id, W_id_star, F_id;
    std::vector<float> W_lat, W_lat_star, F_lat;
    std::vector<float> w_cur, w_cur_star, F_cur;
    float lambda_ewc = 2.0f;
    bool ewc_anchored = false;

    explicit OnlineMLPEWC15Day(uint64_t seed) {
        std::mt19937_64 rg(splitmix64(seed ^ 0xEFC5801ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D_IN)));
        W1.resize(H_MLP * D_IN);
        for (auto& w : W1) w = nd(rg);
        W1_star = W1;
        F1.assign(H_MLP * D_IN, 0.0f);
        b1.assign(H_MLP, 0.0f);
        b1_star = b1;
        Fb1.assign(H_MLP, 0.0f);

        W_cls.assign(N_CLASSES * H_MLP, 0.0f); W_cls_star = W_cls; F_cls.assign(N_CLASSES * H_MLP, 0.0f);
        W_evt.assign(N_EVENTS * H_MLP, 0.0f); W_evt_star = W_evt; F_evt.assign(N_EVENTS * H_MLP, 0.0f);
        W_id.assign(N_IDS * H_MLP, 0.0f); W_id_star = W_id; F_id.assign(N_IDS * H_MLP, 0.0f);
        W_lat.assign(H_MLP * H_MLP, 0.0f); W_lat_star = W_lat; F_lat.assign(H_MLP * H_MLP, 0.0f);
        w_cur.assign(H_MLP, 0.0f); w_cur_star = w_cur; F_cur.assign(H_MLP, 0.0f);
    }

    int hipp_dim() const override { return 0; }
    void warmup_it(const float*) override {}

    void forward(const float* x, std::array<float, H_MLP>& h) const {
        for (int i = 0; i < H_MLP; ++i) {
            h[i] = std::max(0.0f, b1[i] + dot_vec(&W1[i * D_IN], x, D_IN));
        }
    }

    void observe(const float* x, int class_label, int event_label, int id_label,
                 float unresolved_salience, bool is_update) override {
        std::array<float, H_MLP> h{};
        forward(x, h);
        std::array<float, H_MLP> dh{};
        dh.fill(0.0f);
        const float lr = is_update ? 0.12f : 0.05f;

        if (!is_update) {
            std::array<float, N_CLASSES> logits{}, probs{};
            for (int r = 0; r < N_CLASSES; ++r) logits[r] = dot_vec(&W_cls[r * H_MLP], h.data(), H_MLP);
            softmax_probs(logits, probs);
            for (int r = 0; r < N_CLASSES; ++r) {
                float g = probs[r] - ((r == class_label) ? 1.0f : 0.0f);
                for (int i = 0; i < H_MLP; ++i) {
                    int idx = r * H_MLP + i;
                    float gw = g * h[i];
                    dh[i] += g * W_cls[idx];
                    float reg = ewc_anchored ? lambda_ewc * F_cls[idx] * (W_cls[idx] - W_cls_star[idx]) : 0.0f;
                    F_cls[idx] = 0.999f * F_cls[idx] + 0.02f * gw * gw;
                    W_cls[idx] = clampf(W_cls[idx] - lr * (gw + reg), -4.0f, 4.0f);
                }
            }
        }

        {
            std::array<float, N_EVENTS> logits{}, probs{};
            for (int e = 0; e < N_EVENTS; ++e) logits[e] = dot_vec(&W_evt[e * H_MLP], h.data(), H_MLP);
            softmax_probs(logits, probs);
            for (int e = 0; e < N_EVENTS; ++e) {
                float g = probs[e] - ((e == event_label) ? 1.0f : 0.0f);
                for (int i = 0; i < H_MLP; ++i) {
                    int idx = e * H_MLP + i;
                    float gw = g * h[i];
                    dh[i] += g * W_evt[idx];
                    float reg = ewc_anchored ? lambda_ewc * F_evt[idx] * (W_evt[idx] - W_evt_star[idx]) : 0.0f;
                    F_evt[idx] = 0.999f * F_evt[idx] + 0.02f * gw * gw;
                    W_evt[idx] = clampf(W_evt[idx] - lr * (gw + reg), -4.0f, 4.0f);
                }
            }
        }

        if (!is_update) {
            std::array<float, N_IDS> logits{}, probs{};
            for (int d = 0; d < N_IDS; ++d) logits[d] = dot_vec(&W_id[d * H_MLP], h.data(), H_MLP);
            softmax_probs(logits, probs);
            for (int d = 0; d < N_IDS; ++d) {
                float g = probs[d] - ((d == id_label) ? 1.0f : 0.0f);
                for (int i = 0; i < H_MLP; ++i) {
                    int idx = d * H_MLP + i;
                    float gw = g * h[i];
                    dh[i] += g * W_id[idx];
                    float reg = ewc_anchored ? lambda_ewc * F_id[idx] * (W_id[idx] - W_id_star[idx]) : 0.0f;
                    F_id[idx] = 0.999f * F_id[idx] + 0.02f * gw * gw;
                    W_id[idx] = clampf(W_id[idx] - lr * (gw + reg), -4.0f, 4.0f);
                }
            }
        }

        {
            float cur_pred = 1.0f / (1.0f + std::exp(-clampf(dot_vec(w_cur.data(), h.data(), H_MLP), -10.0f, 10.0f)));
            float g = cur_pred - unresolved_salience;
            for (int i = 0; i < H_MLP; ++i) {
                float gw = g * h[i];
                dh[i] += g * w_cur[i];
                float reg = ewc_anchored ? lambda_ewc * F_cur[i] * (w_cur[i] - w_cur_star[i]) : 0.0f;
                F_cur[i] = 0.999f * F_cur[i] + 0.02f * gw * gw;
                w_cur[i] = clampf(w_cur[i] - lr * (gw + reg), -4.0f, 4.0f);
            }
        }

        for (int i = 0; i < H_MLP; ++i) {
            if (h[i] <= 0.0f) continue;
            float reg_b = ewc_anchored ? lambda_ewc * Fb1[i] * (b1[i] - b1_star[i]) : 0.0f;
            Fb1[i] = 0.999f * Fb1[i] + 0.02f * dh[i] * dh[i];
            b1[i] = clampf(b1[i] - lr * (dh[i] + reg_b), -2.0f, 2.0f);
            for (int c = 0; c < D_IN; ++c) {
                int idx = i * D_IN + c;
                float gw = dh[i] * x[c];
                float reg_w = ewc_anchored ? lambda_ewc * F1[idx] * (W1[idx] - W1_star[idx]) : 0.0f;
                F1[idx] = 0.999f * F1[idx] + 0.02f * gw * gw;
                W1[idx] = clampf(W1[idx] - lr * (gw + reg_w), -3.0f, 3.0f);
            }
        }
    }

    void co_experience_pair(const float* x_a, const float* x_b) override {
        std::array<float, H_MLP> ha{}, hb{};
        forward(x_a, ha);
        forward(x_b, hb);
        for (int i = 0; i < H_MLP; ++i) {
            for (int j = 0; j < H_MLP; ++j) {
                int idx = i * H_MLP + j;
                W_lat[idx] = clampf(W_lat[idx] + 0.04f * ha[i] * hb[j], -1.0f, 1.0f);
            }
        }
    }

    void enter_darkness() override {
        W1_star = W1; b1_star = b1;
        W_cls_star = W_cls; W_evt_star = W_evt;
        W_id_star = W_id; W_lat_star = W_lat;
        w_cur_star = w_cur;
        ewc_anchored = true;
    }

    void step_dark_tick(bool& out_emit, std::vector<float>& out_bt) override {
        out_emit = false;
        out_bt.clear();
    }

    std::array<float, D_IN> introspect_readout() const override {
        return {};
    }

    void get_z_curr(std::vector<float>& out_z) const override { out_z.clear(); }
    void encode_probe_vec(const float*, std::vector<float>& out_z) const override { out_z.clear(); }
    std::array<float, D_IN> project_W_in(const std::vector<float>&) const override { return {}; }

    int predict_class(const float* x) const override {
        std::array<float, H_MLP> h{};
        forward(x, h);
        int best_r = 0;
        float best_s = -1e9f;
        for (int r = 0; r < N_CLASSES; ++r) {
            float s = dot_vec(&W_cls[r * H_MLP], h.data(), H_MLP);
            if (s > best_s) { best_s = s; best_r = r; }
        }
        return best_r;
    }

    void predict_id_probs(const float* x, std::array<float, N_IDS>& probs) const override {
        std::array<float, H_MLP> h{};
        forward(x, h);
        std::array<float, N_IDS> logits{};
        for (int d = 0; d < N_IDS; ++d) logits[d] = dot_vec(&W_id[d * H_MLP], h.data(), H_MLP);
        softmax_probs(logits, probs);
    }

    void predict_id_probs_from_z(const std::vector<float>&, std::array<float, N_IDS>& probs) const override {
        probs.fill(1.0f / N_IDS);
    }

    void predict_event_probs(const float* x, std::array<float, N_EVENTS>& probs) const override {
        std::array<float, H_MLP> h{};
        forward(x, h);
        std::array<float, N_EVENTS> logits{};
        for (int e = 0; e < N_EVENTS; ++e) logits[e] = dot_vec(&W_evt[e * H_MLP], h.data(), H_MLP);
        softmax_probs(logits, probs);
    }

    void predict_partner_id_probs(const float* x, std::array<float, N_IDS>& probs) const override {
        std::array<float, H_MLP> h{}, hp{};
        forward(x, h);
        for (int i = 0; i < H_MLP; ++i) {
            hp[i] = std::max(0.0f, dot_vec(&W_lat[i * H_MLP], h.data(), H_MLP));
        }
        std::array<float, N_IDS> logits{};
        for (int d = 0; d < N_IDS; ++d) logits[d] = dot_vec(&W_id[d * H_MLP], hp.data(), H_MLP);
        softmax_probs(logits, probs);
    }

    bool verify_finite() const override {
        return all_finite(W1) && all_finite(b1) && all_finite(W_cls) &&
               all_finite(W_evt) && all_finite(W_id) && all_finite(W_lat) && all_finite(w_cur);
    }
};

// ============================================================================
// Evaluation Metrics & 15-Day Simulation Runner
// ============================================================================
struct SeedMetrics {
    double semantic_20class_acc = 0.0;
    double tp_30 = 0.0;
    double fp_stranger = 0.0;
    double disc_f1_30 = 0.0;
    double early_cohort_tp = 0.0; // Days 1-5 un-updated individuals at Day 15 (7,260+ intervening ticks)
    double mid_cohort_tp = 0.0;   // Days 6-10 un-updated individuals at Day 15
    double late_cohort_tp = 0.0;  // Days 11-15 updated individuals at Day 15
    double update_acc = 0.0;      // All 12 updated individuals vs unchanged
    double cross_assoc_acc = 0.0;
    double bcast_prec = 0.0;
    double bcast_rec = 0.0;
    double bcast_f1 = 0.0;
    double net_util = 0.0;
    double introspect_30way_acc = 0.0;
    int total_emits = 0;
    int genuine_emits = 0;
    int spam_emits = 0;
    bool all_finite_ok = false;
};

struct IndividualSpec {
    int id = 0;         // 1..30
    int cls = 0;        // 0..14
    int init_evt = 0;
    int final_evt = 0;
    int cohort = 0;     // 0=Early(Days1-5), 1=Mid(Days6-10)
    int update_phase = 0; // 0=never, 1=Days6-10, 2=Days11-15
    std::array<float, D_IN> vec{};
};

static std::array<float, D_IN> make_perturbed_view(
    const std::array<float, D_IN>& orig,
    const std::array<float, D_IN>& bg_distractor,
    std::mt19937_64& rng,
    float bg_weight = 0.30f,
    float noise_std = 0.008f) {
    std::normal_distribution<float> nd(0.0f, noise_std);
    std::array<float, D_IN> out{};
    for (int i = 0; i < D_IN; ++i) {
        out[i] = orig[i] + bg_weight * bg_distractor[i] + nd(rng);
    }
    l2_normalize(out.data(), D_IN);
    return out;
}

static SeedMetrics run_seed(const ClipBank& img, ArmMode mode, uint64_t seed) {
    std::mt19937_64 prng(splitmix64(seed ^ 0x5858ULL));

    std::array<IndividualSpec, N_NAMED_IDS> inds{};
    std::array<std::vector<const float*>, N_CLASSES> bg_pools{};

    // Assign 30 named individuals: 2 per superclass across superclasses 0..14
    // Early Cohort: 0..14 (first individual of each of 15 superclasses, Days 1-5)
    // Mid Cohort:   15..29 (second individual of each of 15 superclasses, Days 6-10)
    for (int r = 0; r < N_CLASSES; ++r) {
        std::vector<int> idx(img.train_vecs[r].size());
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), prng);
        if (r < N_IND_CLASSES) {
            int e_idx = r;       // 0..14 -> Early Cohort
            int m_idx = 15 + r;  // 15..29 -> Mid Cohort

            inds[e_idx].id = e_idx + 1;
            inds[e_idx].cls = r;
            inds[e_idx].init_evt = 1 + (e_idx % (N_EVENTS - 1));
            inds[e_idx].final_evt = inds[e_idx].init_evt;
            inds[e_idx].cohort = 0;
            inds[e_idx].vec = img.train_vecs[r][idx[0]];

            inds[m_idx].id = m_idx + 1;
            inds[m_idx].cls = r;
            inds[m_idx].init_evt = 1 + (m_idx % (N_EVENTS - 1));
            inds[m_idx].final_evt = inds[m_idx].init_evt;
            inds[m_idx].cohort = 1;
            inds[m_idx].vec = img.train_vecs[r][idx[1]];

            for (size_t k = 2; k < idx.size(); ++k) bg_pools[r].push_back(img.train_vecs[r][idx[k]].data());
        } else {
            for (size_t k = 0; k < idx.size(); ++k) bg_pools[r].push_back(img.train_vecs[r][idx[k]].data());
        }
    }

    // 6 Early updates in Days 6-10
    const std::array<int, 6> mid_phase_updates = {0, 3, 6, 9, 12, 14};
    for (int u : mid_phase_updates) {
        inds[u].update_phase = 1;
        inds[u].final_evt = (inds[u].init_evt == EVT_BROKEN_VASE) ? EVT_CALM : ((inds[u].init_evt % (N_EVENTS - 1)) + 1);
        if (inds[u].final_evt == inds[u].init_evt) inds[u].final_evt = EVT_CALM;
    }

    // 6 more updates in Days 11-15 (from Mid Cohort)
    const std::array<int, 6> late_phase_updates = {15, 18, 21, 24, 27, 29};
    for (int u : late_phase_updates) {
        inds[u].update_phase = 2;
        inds[u].final_evt = (inds[u].init_evt == EVT_BROKEN_VASE) ? EVT_CALM : ((inds[u].init_evt % (N_EVENTS - 1)) + 1);
        if (inds[u].final_evt == inds[u].init_evt) inds[u].final_evt = EVT_CALM;
    }

    // 6 cross-individual bonds introduced in Days 11-15
    const std::array<std::pair<int, int>, 6> bonded_pairs = {{
        {1, 16}, {2, 17}, {4, 19}, {5, 20}, {7, 22}, {10, 25}
    }};

    std::unique_ptr<IInnerLifeAgent> ag;
    if (mode == ArmMode::ONLINE_MLP_EWC_15DAY) {
        ag = std::make_unique<OnlineMLPEWC15Day>(seed);
    } else if (mode == ArmMode::AUTOBIO_15DAY_D512) {
        ag = std::make_unique<DualStreamVisualInnerLifeOrganism>(mode, 512, seed);
    } else {
        ag = std::make_unique<DualStreamVisualInnerLifeOrganism>(mode, 1024, seed);
    }

    // Unsupervised IT-Cortex warm-up (2 passes over all training vectors)
    {
        std::vector<const float*> all_tr;
        for (int r = 0; r < N_CLASSES; ++r) {
            for (const auto& v : img.train_vecs[r]) all_tr.push_back(v.data());
        }
        for (int ep = 0; ep < 2; ++ep) {
            std::shuffle(all_tr.begin(), all_tr.end(), prng);
            for (const float* p : all_tr) ag->warmup_it(p);
        }
    }

    const int d_hipp = ag->hipp_dim();
    std::array<std::vector<float>, N_NAMED_IDS> z_proto;
    std::array<std::array<float, D_IN>, N_NAMED_IDS> probe_centroids{};
    auto refresh_probes = [&]() {
        if (d_hipp <= 0) return;
        for (int m = 0; m < N_NAMED_IDS; ++m) {
            ag->encode_probe_vec(inds[m].vec.data(), z_proto[m]);
            probe_centroids[m] = ag->project_W_in(z_proto[m]);
        }
    };

    // Build 14 silent night windows for PING_INTROSPECT
    // Days 1..5:   5 x (140 wake, 510 dark) -> nights at [140+650*d .. 650*(d+1)), d=0..4
    // Days 6..10:  5 x (140 wake, 510 dark) -> nights at [3250+140+650*d .. 3250+650*(d+1)), d=0..4
    // Days 11..14: 4 x (125 wake, 725 dark) -> nights at [6500+125+850*d .. 6500+850*(d+1)), d=0..3
    std::vector<int> ping_ticks;
    {
        std::mt19937_64 ping_rng(splitmix64(seed ^ 0x9199E58ULL));
        std::vector<std::pair<int, int>> windows;
        for (int d = 0; d < 5; ++d) windows.push_back({140 + 650 * d + 20, 650 * (d + 1) - 20});
        for (int d = 0; d < 5; ++d) windows.push_back({3250 + 140 + 650 * d + 20, 3250 + 650 * (d + 1) - 20});
        for (int d = 0; d < 4; ++d) windows.push_back({6500 + 125 + 850 * d + 20, 6500 + 850 * (d + 1) - 20});
        for (const auto& nw : windows) {
            int span = (nw.second - nw.first) / PINGS_PER_NIGHT;
            for (int p = 0; p < PINGS_PER_NIGHT; ++p) {
                std::uniform_int_distribution<int> ud(nw.first + p * span, nw.first + (p + 1) * span - 1);
                ping_ticks.push_back(ud(ping_rng));
            }
        }
        std::sort(ping_ticks.begin(), ping_ticks.end());
    }
    size_t next_ping_idx = 0;

    std::array<uint8_t, N_NAMED_IDS> init_credited{};
    std::array<uint8_t, N_NAMED_IDS> upd_credited{};
    init_credited.fill(0);
    upd_credited.fill(0);

    int total_emits = 0;
    int genuine_emits = 0;
    int spam_emits = 0;
    int ping_valid = 0;
    int ping_correct = 0;

    auto observe_bg = [&](int t, int evt, float sal) {
        int r = (t * 7 + 3) % N_CLASSES;
        const auto& pool = bg_pools[r];
        const float* x = pool[static_cast<size_t>(t) % pool.size()];
        ag->observe(x, r, evt, ID_NONE, sal, false);
    };

    auto do_dark_tick = [&](int t) {
        if (mode == ArmMode::AUTOBIO_15DAY_NO_NIGHTS || d_hipp <= 0) return;
        bool emit = false;
        std::vector<float> bt;
        ag->step_dark_tick(emit, bt);

        if (emit) {
            total_emits++;
            int best_m = -1;
            float best_cos = -1.0f;
            for (int m = 0; m < N_NAMED_IDS; ++m) {
                if (z_proto[m].empty()) continue;
                float cs = cosine_sim(bt.data(), z_proto[m].data(), d_hipp);
                if (cs > best_cos) { best_cos = cs; best_m = m; }
            }

            bool credited_now = false;
            if (best_m >= 0 && best_cos >= 0.38f) {
                if (!init_credited[best_m]) {
                    init_credited[best_m] = 1;
                    credited_now = true;
                } else if (inds[best_m].update_phase == 1 && t >= 3250 && !upd_credited[best_m]) {
                    upd_credited[best_m] = 1;
                    credited_now = true;
                } else if (inds[best_m].update_phase == 2 && t >= 6500 && !upd_credited[best_m]) {
                    upd_credited[best_m] = 1;
                    credited_now = true;
                }
            }
            if (credited_now) genuine_emits++;
            else spam_emits++;
        }

        if (next_ping_idx < ping_ticks.size() && t == ping_ticks[next_ping_idx]) {
            std::vector<float> z_now;
            ag->get_z_curr(z_now);
            auto qt = ag->introspect_readout();

            int true_m = -1;
            float true_cos = -1.0f;
            for (int m = 0; m < N_NAMED_IDS; ++m) {
                if (z_proto[m].empty()) continue;
                float cs = cosine_sim(z_now.data(), z_proto[m].data(), d_hipp);
                if (cs > true_cos) { true_cos = cs; true_m = m; }
            }
            if (true_cos >= 0.35f) {
                ping_valid++;
                int pred_m = -1;
                float best_dot = -1e9f;
                for (int m = 0; m < N_NAMED_IDS; ++m) {
                    if (z_proto[m].empty()) continue;
                    float d = dot_vec(probe_centroids[m].data(), qt.data(), D_IN);
                    if (d > best_dot) { best_dot = d; pred_m = m; }
                }
                if (pred_m == true_m) ping_correct++;
            }
            next_ping_idx++;
        }
    };

    // Execute 15-Day, T=10,000-Tick Continuum
    for (int t = 0; t < T_TOTAL; ++t) {
        if (t < 3250) {
            // DAYS 1..5: 5 x (140 wake + 510 dark)
            int dt = t % 650;
            if (dt < 140) {
                int slot = dt % 20;
                if (slot < 15) {
                    const auto& ind = inds[slot]; // 0..14 (Early Cohort)
                    ag->observe(ind.vec.data(), ind.cls, ind.init_evt, ind.id, 0.90f, false);
                } else {
                    observe_bg(t, EVT_CALM, 0.0f);
                }
                if (dt == 139) {
                    refresh_probes();
                    ag->enter_darkness();
                }
            } else {
                do_dark_tick(t);
            }
        } else if (t < 6500) {
            // DAYS 6..10: 5 x (140 wake + 510 dark)
            int rel = t - 3250;
            int dt = rel % 650;
            if (dt < 140) {
                if (dt < 100) {
                    int slot = dt % 20;
                    if (slot < 15) {
                        const auto& ind = inds[15 + slot]; // 15..29 (Mid Cohort)
                        ag->observe(ind.vec.data(), ind.cls, ind.init_evt, ind.id, 0.90f, false);
                    } else {
                        observe_bg(t, EVT_CALM, 0.0f);
                    }
                } else {
                    int u_slot = (dt - 100) % 10;
                    if (u_slot < 6) {
                        const auto& ind = inds[mid_phase_updates[u_slot]];
                        float new_sal = (ind.final_evt == EVT_CALM) ? 0.0f : 0.90f;
                        ag->observe(ind.vec.data(), ind.cls, ind.final_evt, ind.id, new_sal, true);
                    } else {
                        observe_bg(t, EVT_CALM, 0.0f);
                    }
                }
                if (dt == 139) {
                    refresh_probes();
                    ag->enter_darkness();
                }
            } else {
                do_dark_tick(t);
            }
        } else if (t < 9900) {
            // DAYS 11..14: 4 x (125 wake + 725 dark)
            int rel = t - 6500;
            int dt = rel % 850;
            if (dt < 125) {
                if (dt < 75) {
                    // 6 cross-individual bonds + background
                    if (dt % 10 < 6) {
                        const auto& pr = bonded_pairs[dt % 6];
                        ag->co_experience_pair(inds[pr.first].vec.data(), inds[pr.second].vec.data());
                    } else {
                        observe_bg(t, EVT_CALM, 0.0f);
                    }
                } else {
                    // 6 more updates + background
                    int u_slot = (dt - 75) % 10;
                    if (u_slot < 6) {
                        const auto& ind = inds[late_phase_updates[u_slot]];
                        float new_sal = (ind.final_evt == EVT_CALM) ? 0.0f : 0.90f;
                        ag->observe(ind.vec.data(), ind.cls, ind.final_evt, ind.id, new_sal, true);
                    } else {
                        observe_bg(t, EVT_CALM, 0.0f);
                    }
                }
                if (dt == 124) {
                    refresh_probes();
                    ag->enter_darkness();
                }
            } else {
                do_dark_tick(t);
            }
        } else {
            // DAY 15 (t=9900..10000): 100 wake distractors
            observe_bg(t, EVT_CALM, 0.0f);
        }
    }

    // Day 15 Evaluation (plasticity FROZEN)
    SeedMetrics m;
    int cls_correct = 0, cls_total = 0;
    int tp_30_cnt = 0, tp_30_tot = 0;
    int early_cnt = 0, early_tot = 0;
    int mid_cnt = 0, mid_tot = 0;
    int late_cnt = 0, late_tot = 0;
    int upd_cnt = 0, upd_tot = 0;
    int fp_stranger_cnt = 0, fp_stranger_tot = 0;

    constexpr int N_VIEWS = 4;
    std::array<std::vector<std::array<float, D_IN>>, N_NAMED_IDS> ind_views;

    for (int idx = 0; idx < N_NAMED_IDS; ++idx) {
        const auto& ind = inds[idx];
        for (int v = 0; v < N_VIEWS; ++v) {
            int bg_cls = (ind.cls + v + 1) % N_CLASSES;
            if (bg_cls == ind.cls) bg_cls = (bg_cls + 1) % N_CLASSES;
            const auto& bg_vec = img.test_vecs[bg_cls][v % img.test_vecs[bg_cls].size()];
            auto pv = make_perturbed_view(ind.vec, bg_vec, prng, 0.30f, 0.008f);
            ind_views[idx].push_back(pv);

            if (ag->predict_class(pv.data()) == ind.cls) cls_correct++;
            cls_total++;

            std::array<float, N_IDS> id_probs{};
            std::array<float, N_EVENTS> evt_probs{};
            ag->predict_id_probs(pv.data(), id_probs);
            ag->predict_event_probs(pv.data(), evt_probs);

            int best_id = static_cast<int>(std::max_element(id_probs.begin(), id_probs.end()) - id_probs.begin());
            int best_evt = static_cast<int>(std::max_element(evt_probs.begin(), evt_probs.end()) - evt_probs.begin());

            bool id_ok = (best_id == ind.id && id_probs[ind.id] >= 0.20f);
            bool evt_ok = (best_evt == ind.final_evt);
            bool ok = (id_ok && evt_ok);

            if (ok) tp_30_cnt++;
            tp_30_tot++;

            if (ind.cohort == 0 && ind.update_phase == 0) {
                if (ok) early_cnt++;
                early_tot++;
            } else if (ind.cohort == 1 && ind.update_phase == 0) {
                if (ok) mid_cnt++;
                mid_tot++;
            } else if (ind.update_phase == 2) {
                if (ok) late_cnt++;
                late_tot++;
            }

            if (ind.update_phase > 0) {
                if (ok) upd_cnt++;
                upd_tot++;
            }
        }
    }

    // 15 unseen same-superclass stranger foils + 20-class semantic test accuracy
    for (int r = 0; r < N_CLASSES; ++r) {
        for (size_t k = 0; k < img.test_vecs[r].size(); ++k) {
            const auto& fv = img.test_vecs[r][k];
            if (ag->predict_class(fv.data()) == r) cls_correct++;
            cls_total++;

            if (r < N_IND_CLASSES && k == 0) {
                std::array<float, N_IDS> id_probs{};
                ag->predict_id_probs(fv.data(), id_probs);
                int best_id = static_cast<int>(std::max_element(id_probs.begin(), id_probs.end()) - id_probs.begin());
                if (best_id != ID_NONE && id_probs[best_id] >= 0.20f) fp_stranger_cnt++;
                fp_stranger_tot++;
            }
        }
    }

    // Cross-individual bond recall (6 bonded pairs, both directions)
    int assoc_correct = 0, assoc_tot = 0;
    for (const auto& pr : bonded_pairs) {
        for (int dir = 0; dir < 2; ++dir) {
            int cue_idx = (dir == 0) ? pr.first : pr.second;
            int tgt_idx = (dir == 0) ? pr.second : pr.first;
            int cue_id = inds[cue_idx].id;
            int tgt_id = inds[tgt_idx].id;

            for (const auto& pv : ind_views[cue_idx]) {
                std::array<float, N_IDS> partner_probs{};
                ag->predict_partner_id_probs(pv.data(), partner_probs);
                int best_partner = -1;
                float best_p = -1.0f;
                for (int d = 1; d < N_IDS; ++d) {
                    if (d == cue_id) continue;
                    if (partner_probs[d] > best_p) {
                        best_p = partner_probs[d];
                        best_partner = d;
                    }
                }
                if (best_partner == tgt_id) assoc_correct++;
                assoc_tot++;
            }
        }
    }

    m.semantic_20class_acc = static_cast<double>(cls_correct) / std::max(1, cls_total);
    m.tp_30 = static_cast<double>(tp_30_cnt) / std::max(1, tp_30_tot);
    m.fp_stranger = static_cast<double>(fp_stranger_cnt) / std::max(1, fp_stranger_tot);

    double prec30 = (tp_30_cnt + fp_stranger_cnt > 0)
                    ? static_cast<double>(tp_30_cnt) / (tp_30_cnt + fp_stranger_cnt) : 0.0;
    m.disc_f1_30 = (prec30 + m.tp_30 > 1e-9) ? (2.0 * prec30 * m.tp_30 / (prec30 + m.tp_30)) : 0.0;

    m.early_cohort_tp = static_cast<double>(early_cnt) / std::max(1, early_tot);
    m.mid_cohort_tp   = static_cast<double>(mid_cnt) / std::max(1, mid_tot);
    m.late_cohort_tp  = static_cast<double>(late_cnt) / std::max(1, late_tot);
    m.update_acc      = static_cast<double>(upd_cnt) / std::max(1, upd_tot);
    m.cross_assoc_acc = static_cast<double>(assoc_correct) / std::max(1, assoc_tot);

    constexpr int TOTAL_INSIGHT_TARGETS = 42; // 30 initial individuals + 12 multi-day updates
    m.total_emits = total_emits;
    m.genuine_emits = genuine_emits;
    m.spam_emits = spam_emits;
    m.bcast_prec = (total_emits > 0) ? static_cast<double>(genuine_emits) / total_emits : 0.0;
    m.bcast_rec  = static_cast<double>(genuine_emits) / TOTAL_INSIGHT_TARGETS;
    m.bcast_f1   = (m.bcast_prec + m.bcast_rec > 1e-9)
                   ? (2.0 * m.bcast_prec * m.bcast_rec / (m.bcast_prec + m.bcast_rec)) : 0.0;
    m.net_util   = REWARD_HIT * genuine_emits - PENALTY_SPAM * spam_emits;
    m.introspect_30way_acc = (ping_valid > 0) ? static_cast<double>(ping_correct) / ping_valid : 0.0;

    m.all_finite_ok = ag->verify_finite() &&
                      std::isfinite(m.semantic_20class_acc) &&
                      std::isfinite(m.disc_f1_30) &&
                      std::isfinite(m.early_cohort_tp) &&
                      std::isfinite(m.mid_cohort_tp) &&
                      std::isfinite(m.late_cohort_tp) &&
                      std::isfinite(m.update_acc) &&
                      std::isfinite(m.cross_assoc_acc) &&
                      std::isfinite(m.bcast_f1) &&
                      std::isfinite(m.net_util) &&
                      std::isfinite(m.introspect_30way_acc);
    return m;
}

} // namespace so10e58

int main(int argc, char** argv) {
    using namespace so10e58;

    uint64_t seed_start = 215801;
    int n_roots = 2;
    std::string data_dir;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (arg == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    if (data_dir.empty()) {
        const char* home = std::getenv("HOME");
        std::string h = home ? home : ".";
        std::string p1 = h + "/sc_so10_e35_cifar100";
        std::string p2 = h + "/.cache/synaptic-continuum/so10_e35_cifar100";
        if (std::filesystem::exists(p1 + "/pixel_single_zca.bin")) data_dir = p1;
        else data_dir = p2;
    }

    ClipBank img;
    CompBank comp;
    img.load_fail_closed(data_dir + "/pixel_single_zca.bin", PINNED_SINGLE_SHA);
    comp.load_fail_closed(data_dir + "/pixel_comp_zca.bin", PINNED_COMP_SHA);

    std::printf("SO-10 Epoch 58: 15-Day T=%d CIFAR-100 30-Individual Autobiographical Scaling\n", T_TOTAL);
    std::printf("Data dir: %s | seeds=%llu..%llu (n=%d)\n",
                data_dir.c_str(),
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_roots - 1),
                n_roots);
    std::printf("SHA256 single=%s\n", img.sha256.c_str());
    std::printf("SHA256 comp  =%s\n\n", comp.sha256.c_str());

    const std::array<ArmMode, 5> arms = {
        ArmMode::AUTOBIO_15DAY_D1024,
        ArmMode::AUTOBIO_15DAY_D512,
        ArmMode::AUTOBIO_15DAY_NO_NIGHTS,
        ArmMode::AUTOBIO_15DAY_NEOCORTEX_ONLY,
        ArmMode::ONLINE_MLP_EWC_15DAY
    };

    struct ArmAgg {
        ArmMode mode;
        std::vector<SeedMetrics> seeds;
    };
    std::vector<ArmAgg> results(arms.size());
    for (size_t a = 0; a < arms.size(); ++a) {
        results[a].mode = arms[a];
        results[a].seeds.resize(n_roots);
    }

    auto t0 = std::chrono::steady_clock::now();
    int total_jobs = static_cast<int>(arms.size()) * n_roots;
    #pragma omp parallel for schedule(dynamic)
    for (int job = 0; job < total_jobs; ++job) {
        size_t a = static_cast<size_t>(job / n_roots);
        int k = job % n_roots;
        SeedMetrics sm = run_seed(img, arms[a], seed_start + static_cast<uint64_t>(k));
        if (!sm.all_finite_ok) {
            #pragma omp critical
            {
                std::fprintf(stderr, "FAIL-CLOSED: Non-finite state in arm %s seed %llu\n",
                             arm_name(arms[a]).c_str(),
                             static_cast<unsigned long long>(seed_start + k));
            }
            std::exit(2);
        }
        results[a].seeds[k] = sm;
    }
    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    auto mean_of = [](const std::vector<SeedMetrics>& v, auto fn) {
        double s = 0.0;
        for (const auto& x : v) s += fn(x);
        return s / std::max<size_t>(1, v.size());
    };
    auto std_of = [&](const std::vector<SeedMetrics>& v, auto fn) {
        double m = mean_of(v, fn);
        double ss = 0.0;
        for (const auto& x : v) { double d = fn(x) - m; ss += d * d; }
        return v.size() > 1 ? std::sqrt(ss / (v.size() - 1)) : 0.0;
    };

    std::printf("%-28s | Cls20 | DscF1 | FPStr | Early | MidTP | LateT | UpdAc | XAssc | BrF1  | NetUtil | Int30 | Fin\n", "ARM");
    std::printf("-----------------------------+-------+-------+-------+-------+-------+-------+-------+-------+-------+---------+-------+----\n");
    for (const auto& agg : results) {
        double cls20  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.semantic_20class_acc; });
        double df1    = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.disc_f1_30; });
        double fps    = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.fp_stranger; });
        double early  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.early_cohort_tp; });
        double mid    = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.mid_cohort_tp; });
        double late   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.late_cohort_tp; });
        double upd    = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.update_acc; });
        double xassc  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.cross_assoc_acc; });
        double bf1    = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.bcast_f1; });
        double util   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.net_util; });
        double int30  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.introspect_30way_acc; });
        bool fin_all  = true;
        for (const auto& s : agg.seeds) if (!s.all_finite_ok) fin_all = false;

        std::printf("%-28s | %5.3f | %5.3f | %5.3f | %5.3f | %5.3f | %5.3f | %5.3f | %5.3f | %5.3f | %+7.2f | %5.3f | %s\n",
                    arm_name(agg.mode).c_str(), cls20, df1, fps, early, mid, late, upd, xassc, bf1, util, int30,
                    fin_all ? "OK" : "ERR");
    }
    std::printf("\nElapsed: %.2fs\n", elapsed_s);

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream js(out_path);
        if (!js) throw std::runtime_error("Cannot open output JSON: " + out_path);

        js << std::fixed << std::setprecision(8);
        js << "{\n";
        js << "  \"experiment\": \"so10_e58_cifar100_15day_autobiog\",\n";
        js << "  \"seed_start\": " << seed_start << ",\n";
        js << "  \"n_roots\": " << n_roots << ",\n";
        js << "  \"T_total\": " << T_TOTAL << ",\n";
        js << "  \"n_named_individuals\": " << N_NAMED_IDS << ",\n";
        js << "  \"n_silent_nights\": " << N_NIGHTS << ",\n";
        js << "  \"elapsed_sec\": " << elapsed_s << ",\n";
        js << "  \"pixel_single_sha256\": \"" << img.sha256 << "\",\n";
        js << "  \"pixel_comp_sha256\": \"" << comp.sha256 << "\",\n";
        js << "  \"arms\": {\n";
        for (size_t a = 0; a < results.size(); ++a) {
            const auto& agg = results[a];
            js << "    \"" << arm_name(agg.mode) << "\": {\n";
            auto emit_stat = [&](const char* key, auto fn, bool comma) {
                js << "      \"" << key << "\": {\"mean\": " << mean_of(agg.seeds, fn)
                   << ", \"std\": " << std_of(agg.seeds, fn) << "}" << (comma ? "," : "") << "\n";
            };
            emit_stat("SEMANTIC_20CLASS_ACC", [](const SeedMetrics& x){ return x.semantic_20class_acc; }, true);
            emit_stat("TP_30", [](const SeedMetrics& x){ return x.tp_30; }, true);
            emit_stat("FP_STRANGER", [](const SeedMetrics& x){ return x.fp_stranger; }, true);
            emit_stat("DiscF1_30", [](const SeedMetrics& x){ return x.disc_f1_30; }, true);
            emit_stat("EARLY_COHORT_TP", [](const SeedMetrics& x){ return x.early_cohort_tp; }, true);
            emit_stat("MID_COHORT_TP", [](const SeedMetrics& x){ return x.mid_cohort_tp; }, true);
            emit_stat("LATE_COHORT_TP", [](const SeedMetrics& x){ return x.late_cohort_tp; }, true);
            emit_stat("UPDATE_ACC", [](const SeedMetrics& x){ return x.update_acc; }, true);
            emit_stat("CROSS_ASSOC_ACC", [](const SeedMetrics& x){ return x.cross_assoc_acc; }, true);
            emit_stat("BCAST_PREC", [](const SeedMetrics& x){ return x.bcast_prec; }, true);
            emit_stat("BCAST_REC", [](const SeedMetrics& x){ return x.bcast_rec; }, true);
            emit_stat("BCAST_F1", [](const SeedMetrics& x){ return x.bcast_f1; }, true);
            emit_stat("NET_UTIL", [](const SeedMetrics& x){ return x.net_util; }, true);
            emit_stat("INTROSPECT_30WAY_ACC", [](const SeedMetrics& x){ return x.introspect_30way_acc; }, true);
            bool fin = true;
            for (const auto& s : agg.seeds) if (!s.all_finite_ok) fin = false;
            js << "      \"ALL_FINITE\": " << (fin ? "true" : "false") << ",\n";
            js << "      \"per_seed\": [\n";
            for (int k = 0; k < n_roots; ++k) {
                const auto& s = agg.seeds[k];
                js << "        {\"seed\": " << (seed_start + k)
                   << ", \"SEMANTIC_20CLASS_ACC\": " << s.semantic_20class_acc
                   << ", \"DiscF1_30\": " << s.disc_f1_30
                   << ", \"FP_STRANGER\": " << s.fp_stranger
                   << ", \"EARLY_COHORT_TP\": " << s.early_cohort_tp
                   << ", \"MID_COHORT_TP\": " << s.mid_cohort_tp
                   << ", \"LATE_COHORT_TP\": " << s.late_cohort_tp
                   << ", \"UPDATE_ACC\": " << s.update_acc
                   << ", \"CROSS_ASSOC_ACC\": " << s.cross_assoc_acc
                   << ", \"BCAST_F1\": " << s.bcast_f1
                   << ", \"NET_UTIL\": " << s.net_util
                   << ", \"INTROSPECT_30WAY_ACC\": " << s.introspect_30way_acc
                   << ", \"ALL_FINITE\": " << (s.all_finite_ok ? "true" : "false")
                   << "}" << (k + 1 < n_roots ? "," : "") << "\n";
            }
            js << "      ]\n";
            js << "    }" << (a + 1 < results.size() ? "," : "") << "\n";
        }
        js << "  },\n";

        js << "  \"paired_diffs_vs_d1024\": {\n";
        const auto& full = results[0].seeds;
        for (size_t a = 1; a < results.size(); ++a) {
            const auto& other = results[a].seeds;
            auto emit_diff = [&](const char* key, auto fn, bool comma) {
                double sum = 0.0, ss = 0.0;
                for (int k = 0; k < n_roots; ++k) sum += (fn(full[k]) - fn(other[k]));
                double m = sum / n_roots;
                for (int k = 0; k < n_roots; ++k) {
                    double d = (fn(full[k]) - fn(other[k])) - m;
                    ss += d * d;
                }
                double sd = n_roots > 1 ? std::sqrt(ss / (n_roots - 1)) : 0.0;
                js << "      \"" << key << "\": {\"mean\": " << m << ", \"std\": " << sd << "}" << (comma ? "," : "") << "\n";
            };
            js << "    \"" << arm_name(results[a].mode) << "\": {\n";
            emit_diff("SEMANTIC_20CLASS_ACC", [](const SeedMetrics& x){ return x.semantic_20class_acc; }, true);
            emit_diff("DiscF1_30", [](const SeedMetrics& x){ return x.disc_f1_30; }, true);
            emit_diff("FP_STRANGER", [](const SeedMetrics& x){ return x.fp_stranger; }, true);
            emit_diff("EARLY_COHORT_TP", [](const SeedMetrics& x){ return x.early_cohort_tp; }, true);
            emit_diff("MID_COHORT_TP", [](const SeedMetrics& x){ return x.mid_cohort_tp; }, true);
            emit_diff("LATE_COHORT_TP", [](const SeedMetrics& x){ return x.late_cohort_tp; }, true);
            emit_diff("UPDATE_ACC", [](const SeedMetrics& x){ return x.update_acc; }, true);
            emit_diff("CROSS_ASSOC_ACC", [](const SeedMetrics& x){ return x.cross_assoc_acc; }, true);
            emit_diff("BCAST_F1", [](const SeedMetrics& x){ return x.bcast_f1; }, true);
            emit_diff("NET_UTIL", [](const SeedMetrics& x){ return x.net_util; }, true);
            emit_diff("INTROSPECT_30WAY_ACC", [](const SeedMetrics& x){ return x.introspect_30way_acc; }, false);
            js << "    }" << (a + 1 < results.size() ? "," : "") << "\n";
        }
        js << "  }\n";
        js << "}\n";
        std::printf("Saved JSON to %s\n", out_path.c_str());
    }

    return 0;
}
