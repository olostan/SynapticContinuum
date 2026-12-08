// SO-10 Wave 17 — Epoch 55: Unified 5-Day Visual Autobiographical Inner Life
// on Real 64x64 Pixel-Composed CIFAR-10 CLIP
//
// Fuses Epoch 50's 5-Day 12-Individual Visual Autobiography WITH Epoch 47's
// Unsolicited Global-Workspace Broadcasts (with -0.5 spam penalty) & Live
// "What Are You Thinking About?" Visual Introspection (PING_INTROSPECT) +
// Day-5 Real-Photo & Collage Re-Encounter + Separate-OS-Process Checkpointing!
//
// 100% list-free, ZERO replay buffer.
// Timeline (T = 3500 ticks total: 750 waking visual ticks = 21.4%,
//           2750 complete visual darkness ticks x_t = 0 = 78.6%):
//   - IT-Cortex Unsupervised Warm-up (2 passes, no labels)
//   - DAY 1   (t=0..300):     200 waking visual ticks + 100 dark ticks
//   - NIGHT 1 (t=300..900):   600 dark ticks (x_t = 0)
//   - DAY 2   (t=900..1150):  150 waking visual ticks (4 bonded pairs) + 100 dark ticks
//   - NIGHT 2 (t=1150..1750): 600 dark ticks (x_t = 0) -> Mid-life OS checkpoint at t=1750
//   - DAY 3   (t=1750..2000): 150 waking visual ticks (4 selective updates) + 100 dark ticks
//   - NIGHT 3 (t=2000..2600): 600 dark ticks (x_t = 0)
//   - DAY 4   (t=2600..2850): 150 waking visual ticks (distractors, ID_NONE) + 100 dark ticks
//   - NIGHT 4 (t=2850..3400): 550 dark ticks (x_t = 0)
//   - DAY 5   (t=3400..3500): 100 waking visual ticks (final distractors), then
//     Day 5 Real-Photo & Collage Re-Encounter Evaluation (plasticity FROZEN).
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e55_visual_autobiog_inner_life.cpp -o build/so10_e55_visual_autobiog_inner_life
//
// Smoke:
//   ./build/so10_e55_visual_autobiog_inner_life --seed-start 215501 --n-roots 2 --verify-os-ckpt
// Holdout:
//   ./build/so10_e55_visual_autobiog_inner_life --seed-start 115501 --n-roots 12 --verify-os-ckpt --out runs/so10_epoch_55_holdout/e55_visual_autobiog_inner_life_gamian.json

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

namespace so10e55 {

constexpr int D_IN   = 512;
constexpr int D_IT   = 160;
constexpr int K_IT   = 10;
constexpr int D_SP   = 768;
constexpr int K_SP   = 20;
constexpr int D_CORT = 256;

constexpr int N_ROLES = 9;
constexpr int N_SPECIES = 6;
constexpr std::array<int, N_SPECIES> SPECIES_ROLES = {2, 3, 4, 5, 6, 7}; // bird, cat, deer, dog, frog, horse

constexpr int N_NAMED_IDS = 12; // 2 per species across 6 species
constexpr int N_IDS = 13;       // 0 = ID_NONE, 1..12 = named individuals
constexpr int ID_NONE = 0;

constexpr int N_EVENTS = 5;
constexpr int EVT_CALM           = 0;
constexpr int EVT_BROKEN_VASE    = 1;
constexpr int EVT_LOST_TOY       = 2;
constexpr int EVT_FOUND_TREASURE = 3;
constexpr int EVT_CHASED_BIRD    = 4;

// Timeline constants (T = 3500 ticks total: 750 waking, 2750 dark = 78.6% darkness)
constexpr int T_DAY1_WAKE   = 200;
constexpr int T_DAY1_DARK   = 100;
constexpr int T_NIGHT1      = 600;
constexpr int T_DAY2_WAKE   = 150;
constexpr int T_DAY2_DARK   = 100;
constexpr int T_NIGHT2      = 600; // ends at t = 1750 (mid-life checkpoint!)
constexpr int T_DAY3_WAKE   = 150;
constexpr int T_DAY3_DARK   = 100;
constexpr int T_NIGHT3      = 600;
constexpr int T_DAY4_WAKE   = 150;
constexpr int T_DAY4_DARK   = 100;
constexpr int T_NIGHT4      = 550;
constexpr int T_DAY5_WAKE   = 100;
constexpr int T_TOTAL       = 3500;
constexpr int T_CKPT_MID    = 1750;

constexpr double REWARD_HIT   = 2.5;
constexpr double PENALTY_SPAM = 0.5;
constexpr int N_PINGS         = 12; // 3 random unpredictable dark ticks per night

constexpr int H_MLP = 128;

static const std::string PINNED_SINGLE_SHA = "40ebb7ae40cc41b713d3fe29afe0ff57b83201746b14effbb098c59171c0cebb";
static const std::string PINNED_COMP_SHA   = "68701f33b19bd050d3d3845e5b69bba443a8f4f02f76ac33b3914cc026f70f3e";

enum class ArmMode : int32_t {
    VIS_INNER_LIFE_FULL    = 0,
    NO_HABITUATION_SPAMMY  = 1,
    RANDOM_EMIT_MATCHED    = 2,
    NO_SILENT_NIGHTS       = 3,
    NEOCORTEX_ONLY         = 4,
    ONLINE_MLP_EWC_5DAY    = 5
};

static std::string arm_name(ArmMode m) {
    switch (m) {
        case ArmMode::VIS_INNER_LIFE_FULL:   return "VIS_INNER_LIFE_FULL";
        case ArmMode::NO_HABITUATION_SPAMMY: return "NO_HABITUATION_SPAMMY";
        case ArmMode::RANDOM_EMIT_MATCHED:   return "RANDOM_EMIT_MATCHED";
        case ArmMode::NO_SILENT_NIGHTS:      return "NO_SILENT_NIGHTS";
        case ArmMode::NEOCORTEX_ONLY:        return "NEOCORTEX_ONLY";
        case ArmMode::ONLINE_MLP_EWC_5DAY:   return "ONLINE_MLP_EWC_5DAY";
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

static double compute_jsd(const std::vector<int>& cA, const std::vector<int>& cB) {
    double sumA = 0.0, sumB = 0.0;
    for (int x : cA) sumA += x;
    for (int x : cB) sumB += x;
    if (sumA < 1.0 || sumB < 1.0) return 0.0;
    double jsd = 0.0;
    for (size_t i = 0; i < cA.size(); ++i) {
        double p = cA[i] / sumA;
        double q = cB[i] / sumB;
        double m = 0.5 * (p + q);
        if (p > 1e-12) jsd += 0.5 * p * std::log2(p / m);
        if (q > 1e-12) jsd += 0.5 * q * std::log2(q / m);
    }
    return jsd;
}

// ============================================================================
// Binary Serialization Helpers for Separate-OS-Process Checkpointing
// ============================================================================
template <typename T>
static void write_pod(std::ostream& os, const T& val) {
    os.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
static void read_pod(std::istream& is, T& val) {
    is.read(reinterpret_cast<char*>(&val), sizeof(T));
}

static void write_vec_f(std::ostream& os, const std::vector<float>& v) {
    uint64_t n = v.size();
    write_pod(os, n);
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
}

static void read_vec_f(std::istream& is, std::vector<float>& v) {
    uint64_t n = 0;
    read_pod(is, n);
    v.resize(static_cast<size_t>(n));
    if (n > 0) is.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
}

static void write_rng(std::ostream& os, const std::mt19937_64& rng) {
    std::ostringstream oss;
    oss << rng;
    std::string s = oss.str();
    uint64_t len = s.size();
    write_pod(os, len);
    os.write(s.data(), static_cast<std::streamsize>(len));
}

static void read_rng(std::istream& is, std::mt19937_64& rng) {
    uint64_t len = 0;
    read_pod(is, len);
    std::string s(static_cast<size_t>(len), '\0');
    is.read(&s[0], static_cast<std::streamsize>(len));
    std::istringstream iss(s);
    iss >> rng;
}

// ============================================================================
// Exact Fail-Closed SHA-256 & Real 64x64 Pixel-Composed CIFAR-10 CLIP Loader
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
    for (int i = 7; i >= 0; --i) data.push_back(static_cast<uint8_t>((bitlen >> (i * 8)) & 0xff));
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
    for (size_t off = 0; off < data.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(data[off+i*4])<<24)|(uint32_t(data[off+i*4+1])<<16)|(uint32_t(data[off+i*4+2])<<8)|uint32_t(data[off+i*4+3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1=rotr(e,6)^rotr(e,11)^rotr(e,25), ch=(e&f)^((~e)&g), t1=hh+S1+ch+k[i]+w[i];
            uint32_t S0=rotr(a,2)^rotr(a,13)^rotr(a,22), maj=(a&b)^(a&c)^(b&c), t2=S0+maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    std::ostringstream oss; oss << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) oss << std::setw(8) << h[i];
    return oss.str();
}

struct ClipBank {
    std::array<std::vector<std::array<float, D_IN>>, N_ROLES> train_vecs;
    std::array<std::vector<std::array<float, D_IN>>, N_ROLES> test_vecs;
    std::string sha256;

    void load_fail_closed(const std::string& path, const std::string& expected_sha) {
        if (expected_sha.empty()) throw std::runtime_error("FAIL-CLOSED: Empty expected SHA-256 for " + path);
        sha256 = sha256_file_hex(path);
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open CLIP binary: " + path);
        if (sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch on " + path + " got=" + sha256 + " expected=" + expected_sha);
        }
        std::ifstream ifs(path, std::ios::binary);
        int32_t n_tot = 0, dim = 0;
        ifs.read(reinterpret_cast<char*>(&n_tot), 4);
        ifs.read(reinterpret_cast<char*>(&dim), 4);
        if (!ifs || n_tot <= 0 || dim != D_IN) throw std::runtime_error("FAIL-CLOSED: Unexpected CLIP header in " + path);
        std::vector<float> arr(static_cast<size_t>(n_tot) * dim);
        ifs.read(reinterpret_cast<char*>(arr.data()), static_cast<std::streamsize>(arr.size() * sizeof(float)));
        std::vector<int32_t> labels(n_tot);
        ifs.read(reinterpret_cast<char*>(labels.data()), static_cast<std::streamsize>(n_tot * sizeof(int32_t)));
        std::vector<uint8_t> is_train(n_tot);
        ifs.read(reinterpret_cast<char*>(is_train.data()), n_tot);
        if (!ifs) throw std::runtime_error("FAIL-CLOSED: Truncated CLIP binary: " + path);
        if (!all_finite(arr)) throw std::runtime_error("FAIL-CLOSED: Non-finite float in " + path);

        for (int i = 0; i < n_tot; ++i) {
            int r = labels[i];
            if (r < 0 || r >= N_ROLES) throw std::runtime_error("FAIL-CLOSED: Out-of-range label in " + path);
            std::array<float, D_IN> v{};
            std::memcpy(v.data(), &arr[static_cast<size_t>(i) * D_IN], D_IN * sizeof(float));
            l2_normalize(v.data(), D_IN);
            if (is_train[i]) train_vecs[r].push_back(v);
            else test_vecs[r].push_back(v);
        }
        for (int r = 0; r < N_ROLES; ++r) {
            if (train_vecs[r].empty() || test_vecs[r].empty()) {
                throw std::runtime_error("FAIL-CLOSED: Missing train/test split for role in " + path);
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
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open comp binary: " + path);
        if (sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch on " + path + " got=" + sha256 + " expected=" + expected_sha);
        }
        std::ifstream ifs(path, std::ios::binary);
        int32_t n_comp = 0, dim = 0;
        ifs.read(reinterpret_cast<char*>(&n_comp), 4);
        ifs.read(reinterpret_cast<char*>(&dim), 4);
        if (!ifs || n_comp <= 0 || dim != D_IN) throw std::runtime_error("FAIL-CLOSED: Bad comp header in " + path);
        std::vector<float> arr(static_cast<size_t>(n_comp) * dim);
        ifs.read(reinterpret_cast<char*>(arr.data()), static_cast<std::streamsize>(arr.size() * sizeof(float)));
        std::vector<int32_t> fgs(n_comp), bgs(n_comp);
        ifs.read(reinterpret_cast<char*>(fgs.data()), static_cast<std::streamsize>(n_comp * sizeof(int32_t)));
        ifs.read(reinterpret_cast<char*>(bgs.data()), static_cast<std::streamsize>(n_comp * sizeof(int32_t)));
        if (!ifs) throw std::runtime_error("FAIL-CLOSED: Truncated comp binary: " + path);
        if (!all_finite(arr)) throw std::runtime_error("FAIL-CLOSED: Non-finite float in " + path);

        items.resize(n_comp);
        for (int i = 0; i < n_comp; ++i) {
            if (fgs[i] < 0 || fgs[i] >= N_ROLES || bgs[i] < 0 || bgs[i] >= N_ROLES) {
                throw std::runtime_error("FAIL-CLOSED: Out-of-range fg/bg label in " + path);
            }
            std::memcpy(items[i].vec.data(), &arr[static_cast<size_t>(i) * D_IN], D_IN * sizeof(float));
            l2_normalize(items[i].vec.data(), D_IN);
            items[i].fg = fgs[i];
            items[i].bg = bgs[i];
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

    void save(std::ostream& os) const {
        write_vec_f(os, W_it);
        write_vec_f(os, theta);
        write_vec_f(os, win_cnt);
    }

    void load(std::istream& is) {
        read_vec_f(is, W_it);
        read_vec_f(is, theta);
        read_vec_f(is, win_cnt);
    }
};

// ============================================================================
// Unified Organism Interface
// ============================================================================
struct IInnerLifeAgent {
    virtual ~IInnerLifeAgent() = default;
    virtual void warmup_it(const float* x) = 0;
    virtual void observe(const float* x, int class_label, int event_label, int id_label,
                         float unresolved_salience, bool is_day3_update) = 0;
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
    virtual void save_state(std::ostream& os) const = 0;
    virtual void load_state(std::istream& is) = 0;
    virtual std::vector<float> flat_state_fingerprint() const = 0;
};

// ============================================================================
// 1. Unified Dual-Stream Neocortical-Hippocampal Visual Inner Life (+ Ablations)
// ============================================================================
class DualStreamVisualInnerLifeOrganism : public IInnerLifeAgent {
public:
    ArmMode mode;
    ITCortexLayer it_layer;

    // --- Dense Neocortical Semantic Stream ---
    std::vector<float> P_vis;       // [D_CORT x D_IN]
    std::vector<float> W_cort_cls;  // [N_ROLES x D_CORT]
    std::vector<float> W_cort_evt;  // [N_EVENTS x D_CORT]
    std::vector<float> W_cort_id;   // [N_IDS x D_CORT]
    std::vector<float> W_cort_lat;  // [D_CORT x D_CORT]
    std::vector<float> w_cort_cur;  // [D_CORT]

    // --- Sparse Hippocampal Active-Dendrite Episodic Stream ---
    std::vector<float> W_in;        // [D_SP x D_IN]
    std::vector<float> W_attr;      // [D_SP x D_SP] auto-associative attractor
    std::vector<float> W_inh;       // [D_SP x D_SP] lateral inhibition
    std::vector<float> W_lat;       // [D_SP x D_SP] cross-individual relational links

    std::vector<float> W_hipp_cls;  // [N_ROLES x D_SP]
    std::vector<float> W_hipp_evt;  // [N_EVENTS x D_SP]
    std::vector<float> W_hipp_id;   // [N_IDS x D_SP]
    std::vector<float> w_hipp_cur;  // [D_SP]

    // Synaptic protection, endogenous dark-consolidation & GW broadcast state
    std::vector<float> omega_hipp;  // [D_SP] structural stability tag
    std::vector<float> e_exc;       // [D_SP] intrinsic excitability
    std::vector<float> h_hab;       // [D_SP] local neural adaptation/fatigue
    std::vector<float> h_gw;        // [D_SP] global-workspace broadcast habituation
    std::vector<float> b_homeo;     // [D_SP] homeostatic threshold
    std::vector<float> z_curr;      // [D_SP] continuous live neural state during darkness

    std::mt19937_64 silent_rng;
    std::mt19937_64 emit_rng;
    double random_emit_prob = 0.0;

    DualStreamVisualInnerLifeOrganism(ArmMode m, uint64_t seed, double rand_p = 0.0)
        : mode(m),
          it_layer(seed ^ 0xE55A001ULL),
          silent_rng(splitmix64(seed ^ 0xE55B002ULL)),
          emit_rng(splitmix64(seed ^ 0xE55C003ULL)),
          random_emit_prob(rand_p) {
        std::mt19937_64 rg(splitmix64(seed ^ 0xE55D004ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        P_vis = make_ortho_matrix(D_CORT, D_IN, seed ^ 0xE55E005ULL);
        W_cort_cls.assign(N_ROLES * D_CORT, 0.0f);
        W_cort_evt.assign(N_EVENTS * D_CORT, 0.0f);
        W_cort_id.assign(N_IDS * D_CORT, 0.0f);
        W_cort_lat.assign(D_CORT * D_CORT, 0.0f);
        w_cort_cur.assign(D_CORT, 0.0f);

        W_in.resize(static_cast<size_t>(D_SP) * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        W_attr.assign(static_cast<size_t>(D_SP) * D_SP, 0.0f);
        W_inh.assign(static_cast<size_t>(D_SP) * D_SP, 0.0f);
        W_lat.assign(static_cast<size_t>(D_SP) * D_SP, 0.0f);

        W_hipp_cls.assign(N_ROLES * D_SP, 0.0f);
        W_hipp_evt.assign(N_EVENTS * D_SP, 0.0f);
        W_hipp_id.assign(N_IDS * D_SP, 0.0f);
        w_hipp_cur.assign(D_SP, 0.0f);

        omega_hipp.assign(D_SP, 0.0f);
        e_exc.assign(D_SP, 0.02f);
        h_hab.assign(D_SP, 0.0f);
        h_gw.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
        z_curr.assign(D_SP, 0.0f);
    }

    void warmup_it(const float* x) override {
        std::array<float, D_IT> y_tmp{};
        it_layer.encode(x, y_tmp.data(), true);
    }

    void encode_cort(const float* x, std::array<float, D_CORT>& h_cort) const {
        for (int i = 0; i < D_CORT; ++i) {
            float v_raw = dot_vec(&P_vis[i * D_IN], x, D_IN);
            h_cort[i] = std::tanh(1.5f * v_raw);
        }
        l2_normalize(h_cort.data(), D_CORT);
    }

    static void kwta_select(const std::array<float, D_SP>& u, std::array<float, D_SP>& z, int k) {
        std::array<float, D_SP> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.fill(0.0f);
        int cnt = 0;
        for (int i = 0; i < D_SP && cnt < k; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) {
                z[i] = u[i];
                cnt++;
            }
        }
        if (vec_norm(z.data(), D_SP) > 1e-8f) l2_normalize(z.data(), D_SP);
    }

    float attractor_cleanup(std::array<float, D_SP>& z, int n_steps) const {
        std::array<float, D_SP> u{};
        std::array<int, K_SP> act{};
        for (int step = 0; step < n_steps; ++step) {
            int n_act = 0;
            for (int j = 0; j < D_SP && n_act < K_SP; ++j) {
                if (z[j] > 1e-5f) act[n_act++] = j;
            }
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_attr[static_cast<size_t>(i) * D_SP];
                for (int a = 0; a < n_act; ++a) {
                    int j = act[a];
                    s += row[j] * z[j];
                }
                u[i] = std::max(0.0f, 0.45f * z[i] + 0.55f * static_cast<float>(s));
            }
            kwta_select(u, z, K_SP);
        }
        int n_act = 0;
        for (int j = 0; j < D_SP && n_act < K_SP; ++j) {
            if (z[j] > 1e-5f) act[n_act++] = j;
        }
        double energy = 0.0;
        for (int a = 0; a < n_act; ++a) {
            int i = act[a];
            const float* row = &W_attr[static_cast<size_t>(i) * D_SP];
            double s = 0.0;
            for (int b = 0; b < n_act; ++b) {
                int j = act[b];
                s += row[j] * z[j];
            }
            energy += z[i] * s;
        }
        return static_cast<float>(energy);
    }

    void encode_hipp(const float* x, std::array<float, D_SP>& z, bool with_cleanup = true) const {
        std::array<float, D_SP> u_ff{};
        for (int i = 0; i < D_SP; ++i) {
            float sim = dot_vec(&W_in[static_cast<size_t>(i) * D_IN], x, D_IN);
            u_ff[i] = std::exp(clampf(13.0f * (sim - 0.05f - b_homeo[i]), -10.0f, 8.0f));
        }
        kwta_select(u_ff, z, K_SP);

        const float beta_inh = 0.55f;
        std::array<float, D_SP> u_inh{};
        std::array<int, K_SP> act{};
        for (int it = 0; it < 2; ++it) {
            int n_act = 0;
            for (int j = 0; j < D_SP && n_act < K_SP; ++j) {
                if (z[j] > 1e-5f) act[n_act++] = j;
            }
            for (int i = 0; i < D_SP; ++i) {
                double inh = 0.0;
                const float* row = &W_inh[static_cast<size_t>(i) * D_SP];
                for (int a = 0; a < n_act; ++a) {
                    int j = act[a];
                    if (j != i) inh += row[j] * z[j];
                }
                u_inh[i] = std::max(0.0f, u_ff[i] - beta_inh * static_cast<float>(inh));
            }
            kwta_select(u_inh, z, K_SP);
        }

        if (with_cleanup) {
            attractor_cleanup(z, 2);
        }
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

    void observe(const float* x, int class_label, int event_label, int id_label,
                 float unresolved_salience, bool is_day3_update) override {
        // 1. Update dense neocortical semantic stream
        {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);

            if (!is_day3_update) {
                std::array<float, N_ROLES> logits{}, probs{};
                for (int r = 0; r < N_ROLES; ++r) {
                    logits[r] = dot_vec(&W_cort_cls[r * D_CORT], hc.data(), D_CORT);
                }
                softmax_probs(logits, probs);
                for (int r = 0; r < N_ROLES; ++r) {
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
            float lr_evt = is_day3_update ? 0.15f : 0.05f;
            for (int e = 0; e < N_EVENTS; ++e) {
                float err = ((e == event_label) ? 1.0f : 0.0f) - eprob[e];
                float* row = &W_cort_evt[e * D_CORT];
                for (int i = 0; i < D_CORT; ++i) {
                    row[i] = clampf(row[i] + lr_evt * err * hc[i], -4.0f, 4.0f);
                }
            }

            if (!is_day3_update) {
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
            float lr_c = is_day3_update ? 0.15f : 0.05f;
            for (int i = 0; i < D_CORT; ++i) {
                w_cort_cur[i] = clampf(w_cort_cur[i] + lr_c * err_c * hc[i], -4.0f, 4.0f);
            }
        }

        // 2. Update sparse hippocampal episodic stream (unless NEOCORTEX_ONLY)
        if (mode != ArmMode::NEOCORTEX_ONLY) {
            std::array<float, D_SP> z{};
            encode_hipp(x, z, false);
            std::array<int, K_SP> act{};
            int n_act = 0;
            for (int i = 0; i < D_SP && n_act < K_SP; ++i) {
                if (z[i] > 1e-5f) act[n_act++] = i;
            }

            if (!is_day3_update && id_label != ID_NONE) {
                float eta_in = 0.12f;
                std::array<bool, D_SP> is_win{};
                is_win.fill(false);
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    is_win[i] = true;
                    float prot = 1.0f - 0.90f * omega_hipp[i];
                    float* wi = &W_in[static_cast<size_t>(i) * D_IN];
                    for (int c = 0; c < D_IN; ++c) wi[c] += eta_in * prot * z[i] * (x[c] - wi[c]);
                    l2_normalize(wi, D_IN);
                }
                for (int i = 0; i < D_SP; ++i) {
                    if (is_win[i]) b_homeo[i] = clampf(b_homeo[i] + 0.008f, -0.08f, 0.20f);
                    else b_homeo[i] = clampf(b_homeo[i] - 0.0003f, -0.08f, 0.20f);
                }
                encode_hipp(x, z, false);
                n_act = 0;
                for (int i = 0; i < D_SP && n_act < K_SP; ++i) {
                    if (z[i] > 1e-5f) act[n_act++] = i;
                }
            }

            if (!is_day3_update) {
                float eta_attr = (id_label != ID_NONE) ? 0.55f : 0.10f;
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    float prot = 1.0f - 0.85f * omega_hipp[i];
                    for (int b = a + 1; b < n_act; ++b) {
                        int j = act[b];
                        size_t idx_ij = static_cast<size_t>(i) * D_SP + j;
                        float dw = eta_attr * prot * (z[i] * z[j] - 0.5f * W_attr[idx_ij] * (z[i] * z[i] + z[j] * z[j]));
                        W_attr[idx_ij] = clampf(W_attr[idx_ij] + dw, -1.0f, 1.0f);
                        W_attr[static_cast<size_t>(j) * D_SP + i] = W_attr[idx_ij];
                    }
                }
            }

            if (!is_day3_update) {
                float exc_boost = (id_label != ID_NONE) ? 0.85f : 0.0f;
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    e_exc[i] = clampf(e_exc[i] + exc_boost * z[i], 0.02f, 2.5f);
                }
            } else {
                // Day-3 episodic update: boost excitability & locally disinhibit h_gw so Night 3
                // broadcasts the newly updated episodic status!
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    e_exc[i] = clampf(e_exc[i] + 0.90f * z[i], 0.02f, 2.8f);
                    h_gw[i] *= 0.08f;
                    omega_hipp[i] *= 0.25f; // allow fresh Night 3 consolidation tag
                }
            }

            // Event readout
            {
                std::array<float, N_EVENTS> elog{}, eprob{};
                for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_hipp_evt[e * D_SP], z.data(), D_SP);
                softmax_probs(elog, eprob);
                float base_lr = is_day3_update ? 2.40f : 1.00f;
                for (int e = 0; e < N_EVENTS; ++e) {
                    float err = ((e == event_label) ? 1.0f : 0.0f) - eprob[e];
                    float* row = &W_hipp_evt[e * D_SP];
                    for (int a = 0; a < n_act; ++a) {
                        int i = act[a];
                        float prot = is_day3_update ? 1.0f : (1.0f - 0.995f * omega_hipp[i]);
                        row[i] = clampf(row[i] + base_lr * prot * err * z[i], -6.0f, 6.0f);
                    }
                    if (!is_day3_update && id_label == ID_NONE) {
                        for (int i = 0; i < D_SP; ++i) {
                            row[i] *= (1.0f - 0.0002f * (1.0f - omega_hipp[i]));
                        }
                    }
                }
            }

            // Identity readout (frozen during Day 3 event-status update)
            if (!is_day3_update) {
                std::array<float, N_IDS> ilog{}, iprob{};
                for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * D_SP], z.data(), D_SP);
                softmax_probs(ilog, iprob);
                float id_lr = (id_label != ID_NONE) ? 1.80f : 0.55f;
                for (int d = 0; d < N_IDS; ++d) {
                    float err = ((d == id_label) ? 1.0f : 0.0f) - iprob[d];
                    float* row = &W_hipp_id[d * D_SP];
                    for (int a = 0; a < n_act; ++a) {
                        int i = act[a];
                        float prot = 1.0f - 0.995f * omega_hipp[i];
                        row[i] = clampf(row[i] + id_lr * prot * err * z[i], -6.0f, 6.0f);
                    }
                    if (id_label == ID_NONE) {
                        for (int i = 0; i < D_SP; ++i) {
                            row[i] *= (1.0f - 0.0002f * (1.0f - omega_hipp[i]));
                        }
                    }
                }
            }

            // Curiosity / Unresolved-risk readout
            {
                float cur_logit = dot_vec(w_hipp_cur.data(), z.data(), D_SP);
                float cur_pred = 1.0f / (1.0f + std::exp(-clampf(cur_logit, -10.0f, 10.0f)));
                float err_cur = unresolved_salience - cur_pred;
                float base_lr = is_day3_update ? 2.50f : 1.15f;
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    float prot = is_day3_update ? 1.0f : (1.0f - 0.995f * omega_hipp[i]);
                    w_hipp_cur[i] = clampf(w_hipp_cur[i] + base_lr * prot * err_cur * z[i], -6.0f, 6.0f);
                }
                if (!is_day3_update && id_label == ID_NONE) {
                    for (int i = 0; i < D_SP; ++i) {
                        w_hipp_cur[i] *= (1.0f - 0.0002f * (1.0f - omega_hipp[i]));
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
        if (mode == ArmMode::NEOCORTEX_ONLY) return;

        std::array<float, D_SP> za{}, zb{};
        encode_hipp(x_a, za, true);
        encode_hipp(x_b, zb, true);
        std::array<int, K_SP> acta{}, actb{};
        int na = 0, nb = 0;
        for (int i = 0; i < D_SP; ++i) {
            if (za[i] > 1e-5f && na < K_SP) acta[na++] = i;
            if (zb[i] > 1e-5f && nb < K_SP) actb[nb++] = i;
        }
        const float eta_lat = 0.25f;
        for (int a = 0; a < na; ++a) {
            int i = acta[a];
            for (int b = 0; b < nb; ++b) {
                int j = actb[b];
                size_t idx_ij = static_cast<size_t>(i) * D_SP + j;
                size_t idx_ji = static_cast<size_t>(j) * D_SP + i;
                W_lat[idx_ij] = clampf(W_lat[idx_ij] + eta_lat * za[i] * zb[j], -1.0f, 1.0f);
                W_lat[idx_ji] = clampf(W_lat[idx_ji] + eta_lat * zb[j] * za[i], -1.0f, 1.0f);
            }
        }
    }

    void enter_darkness() override {
        z_curr.assign(D_SP, 0.0f);
        h_hab.assign(D_SP, 0.0f);
    }

    void step_dark_tick(bool& out_emit, std::vector<float>& out_bt) override {
        out_emit = false;
        out_bt.clear();
        if (mode == ArmMode::NO_SILENT_NIGHTS || mode == ArmMode::NEOCORTEX_ONLY) {
            return;
        }

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::array<float, D_SP> z_prev{};
        for (int i = 0; i < D_SP; ++i) z_prev[i] = z_curr[i];
        float prev_norm = vec_norm(z_prev.data(), D_SP);

        // Decay adaptation & GW habituation slowly
        for (int i = 0; i < D_SP; ++i) {
            h_hab[i] = 0.94f * h_hab[i] + 0.55f * z_prev[i];
            e_exc[i] = 0.9992f * e_exc[i] + 0.0008f * 0.02f;
            h_gw[i]  = 0.9996f * h_gw[i];
        }

        // Compute spontaneous drive: persistent attractor + cross-individual W_lat + excitability
        std::array<float, D_SP> u{}, z_cand{}, lat_drive{};
        lat_drive.fill(0.0f);
        std::array<int, K_SP> prev_act{};
        int n_prev = 0;
        if (prev_norm > 0.35f) {
            for (int j = 0; j < D_SP && n_prev < K_SP; ++j) {
                if (z_prev[j] > 1e-5f) prev_act[n_prev++] = j;
            }
            for (int i = 0; i < D_SP; ++i) {
                double ls = 0.0;
                const float* lrow = &W_lat[static_cast<size_t>(i) * D_SP];
                for (int a = 0; a < n_prev; ++a) ls += lrow[prev_act[a]] * z_prev[prev_act[a]];
                lat_drive[i] = static_cast<float>(ls);
            }
        }

        float exc_gain = (prev_norm > 0.35f) ? 0.35f : 0.85f;
        for (int i = 0; i < D_SP; ++i) {
            float fg = std::max(0.02f, 1.0f - 0.85f * h_hab[i]);
            float trans_d = 0.80f * std::max(0.0f, lat_drive[i]) * fg;
            float exc_d = exc_gain * (0.35f + 0.65f * ud(silent_rng)) * ((0.01f + e_exc[i]) / (1.0f + 16.0f * h_hab[i]));
            u[i] = trans_d + exc_d;
        }
        kwta_select(u, z_cand, K_SP);
        float energy = attractor_cleanup(z_cand, 4);

        for (int i = 0; i < D_SP; ++i) z_curr[i] = z_cand[i];

        if (energy < 0.06f) return;

        std::array<int, K_SP> act{};
        std::array<bool, D_SP> is_act{};
        is_act.fill(false);
        int n_act = 0;
        for (int i = 0; i < D_SP; ++i) {
            if (z_curr[i] > 1e-5f) {
                if (n_act < K_SP) act[n_act++] = i;
                is_act[i] = true;
            }
        }

        // Check salience/identity strength of spontaneously ignited attractor
        float cur_logit = dot_vec(w_hipp_cur.data(), z_curr.data(), D_SP);
        float cur_prob = 1.0f / (1.0f + std::exp(-clampf(cur_logit, -10.0f, 10.0f)));
        float id_none_logit = dot_vec(&W_hipp_id[ID_NONE * D_SP], z_curr.data(), D_SP);
        int d_win = ID_NONE;
        float max_named_logit = -1e9f;
        for (int d = 1; d < N_IDS; ++d) {
            float l = dot_vec(&W_hipp_id[d * D_SP], z_curr.data(), D_SP);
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

            // Contrastive silent-night sharpening (so stranger foils separate cleanly)
            if (d_win != ID_NONE) {
                std::array<float, D_IN> proto{};
                proto.fill(0.0f);
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    const float* wi = &W_in[static_cast<size_t>(i) * D_IN];
                    for (int c = 0; c < D_IN; ++c) proto[c] += z_curr[i] * wi[c];
                }
                l2_normalize(proto.data(), D_IN);

                for (int j = 0; j < D_SP; ++j) {
                    if (is_act[j]) continue;
                    float sim = dot_vec(&W_in[static_cast<size_t>(j) * D_IN], proto.data(), D_IN);
                    if (sim > 0.06f) {
                        float prot_j = 1.0f - 0.50f * omega_hipp[j];
                        W_hipp_id[d_win * D_SP + j] = clampf(
                            W_hipp_id[d_win * D_SP + j] - 0.015f * prot_j * sim, -6.0f, 6.0f);
                        W_hipp_id[ID_NONE * D_SP + j] = clampf(
                            W_hipp_id[ID_NONE * D_SP + j] + 0.010f * prot_j * sim, -6.0f, 3.0f);
                    }
                }
            }
        }

        // Endogenous Global-Workspace Unsolicited Broadcast Gate
        if (mode == ArmMode::RANDOM_EMIT_MATCHED) {
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (u01(emit_rng) < random_emit_prob && vec_norm(z_curr.data(), D_SP) > 0.5f) {
                out_emit = true;
                out_bt = z_curr;
            }
            return;
        }

        float hab_overlap = dot_vec(h_gw.data(), z_curr.data(), D_SP);
        constexpr float theta_energy = 0.10f;
        constexpr float theta_domega = 0.06f;
        constexpr float theta_hab    = 0.55f;

        bool ign_ok = (energy > theta_energy) && is_salient_episode && (d_win != ID_NONE) && (d_omega > theta_domega);
        bool hab_ok = (mode == ArmMode::NO_HABITUATION_SPAMMY) ? true : (hab_overlap < theta_hab);

        if (ign_ok && hab_ok) {
            out_emit = true;
            out_bt = z_curr;
            if (mode != ArmMode::NO_HABITUATION_SPAMMY) {
                for (int i = 0; i < D_SP; ++i) {
                    h_gw[i] += 1.00f * z_curr[i];
                }
            }
        }
    }

    // Strictly read-only live visual introspection readout (NEVER modifies z_curr!)
    std::array<float, D_IN> introspect_readout() const override {
        std::array<float, D_IN> q{};
        q.fill(0.0f);
        for (int i = 0; i < D_SP; ++i) {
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
        std::array<float, D_SP> z{};
        encode_hipp(x, z, true);
        out_z.assign(z.begin(), z.end());
    }

    std::array<float, D_IN> project_W_in(const std::vector<float>& z) const override {
        std::array<float, D_IN> q{};
        q.fill(0.0f);
        for (int i = 0; i < D_SP; ++i) {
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
        for (int r = 0; r < N_ROLES; ++r) {
            float s = dot_vec(&W_cort_cls[r * D_CORT], hc.data(), D_CORT);
            if (s > best_s) { best_s = s; best_r = r; }
        }
        return best_r;
    }

    void predict_id_probs(const float* x, std::array<float, N_IDS>& probs) const override {
        if (mode == ArmMode::NEOCORTEX_ONLY) {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);
            std::array<float, N_IDS> ilog{};
            for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_cort_id[d * D_CORT], hc.data(), D_CORT);
            softmax_probs(ilog, probs);
            return;
        }
        std::array<float, D_SP> z{};
        encode_hipp(x, z, true);
        std::array<float, N_IDS> ilog{};
        for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * D_SP], z.data(), D_SP);
        softmax_probs(ilog, probs);
    }

    void predict_id_probs_from_z(const std::vector<float>& z, std::array<float, N_IDS>& probs) const override {
        std::array<float, N_IDS> ilog{};
        for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * D_SP], z.data(), D_SP);
        softmax_probs(ilog, probs);
    }

    void predict_event_probs(const float* x, std::array<float, N_EVENTS>& probs) const override {
        if (mode == ArmMode::NEOCORTEX_ONLY) {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);
            std::array<float, N_EVENTS> elog{};
            for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_cort_evt[e * D_CORT], hc.data(), D_CORT);
            softmax_probs(elog, probs);
            return;
        }
        std::array<float, D_SP> z{};
        encode_hipp(x, z, true);
        std::array<float, N_EVENTS> elog{};
        for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_hipp_evt[e * D_SP], z.data(), D_SP);
        softmax_probs(elog, probs);
    }

    void predict_partner_id_probs(const float* x, std::array<float, N_IDS>& probs) const override {
        if (mode == ArmMode::NEOCORTEX_ONLY) {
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
        std::array<float, D_SP> z{}, u_lat{}, zp{};
        encode_hipp(x, z, true);
        std::array<int, K_SP> act{};
        int n_act = 0;
        for (int j = 0; j < D_SP && n_act < K_SP; ++j) {
            if (z[j] > 1e-5f) act[n_act++] = j;
        }
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_lat[static_cast<size_t>(i) * D_SP];
            for (int a = 0; a < n_act; ++a) s += row[act[a]] * z[act[a]];
            u_lat[i] = std::max(0.0f, static_cast<float>(s));
        }
        kwta_select(u_lat, zp, K_SP);
        attractor_cleanup(zp, 2);
        std::array<float, N_IDS> ilog{};
        for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * D_SP], zp.data(), D_SP);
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

    void save_state(std::ostream& os) const override {
        it_layer.save(os);
        write_vec_f(os, P_vis); write_vec_f(os, W_cort_cls); write_vec_f(os, W_cort_evt);
        write_vec_f(os, W_cort_id); write_vec_f(os, W_cort_lat); write_vec_f(os, w_cort_cur);
        write_vec_f(os, W_in); write_vec_f(os, W_attr); write_vec_f(os, W_inh); write_vec_f(os, W_lat);
        write_vec_f(os, W_hipp_cls); write_vec_f(os, W_hipp_evt); write_vec_f(os, W_hipp_id); write_vec_f(os, w_hipp_cur);
        write_vec_f(os, omega_hipp); write_vec_f(os, e_exc); write_vec_f(os, h_hab);
        write_vec_f(os, h_gw); write_vec_f(os, b_homeo); write_vec_f(os, z_curr);
        write_rng(os, silent_rng);
        write_rng(os, emit_rng);
        write_pod(os, random_emit_prob);
    }

    void load_state(std::istream& is) override {
        it_layer.load(is);
        read_vec_f(is, P_vis); read_vec_f(is, W_cort_cls); read_vec_f(is, W_cort_evt);
        read_vec_f(is, W_cort_id); read_vec_f(is, W_cort_lat); read_vec_f(is, w_cort_cur);
        read_vec_f(is, W_in); read_vec_f(is, W_attr); read_vec_f(is, W_inh); read_vec_f(is, W_lat);
        read_vec_f(is, W_hipp_cls); read_vec_f(is, W_hipp_evt); read_vec_f(is, W_hipp_id); read_vec_f(is, w_hipp_cur);
        read_vec_f(is, omega_hipp); read_vec_f(is, e_exc); read_vec_f(is, h_hab);
        read_vec_f(is, h_gw); read_vec_f(is, b_homeo); read_vec_f(is, z_curr);
        read_rng(is, silent_rng);
        read_rng(is, emit_rng);
        read_pod(is, random_emit_prob);
    }

    std::vector<float> flat_state_fingerprint() const override {
        std::vector<float> fp;
        fp.reserve(W_hipp_id.size() + W_hipp_evt.size() + omega_hipp.size() + h_gw.size() + z_curr.size());
        fp.insert(fp.end(), W_hipp_id.begin(), W_hipp_id.end());
        fp.insert(fp.end(), W_hipp_evt.begin(), W_hipp_evt.end());
        fp.insert(fp.end(), omega_hipp.begin(), omega_hipp.end());
        fp.insert(fp.end(), h_gw.begin(), h_gw.end());
        fp.insert(fp.end(), z_curr.begin(), z_curr.end());
        return fp;
    }
};

// ============================================================================
// 2. Continual-Learning Comparator: Online MLP + Diagonal EWC (5-Day)
// ============================================================================
class OnlineMLPEWC5Day : public IInnerLifeAgent {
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

    explicit OnlineMLPEWC5Day(uint64_t seed) {
        std::mt19937_64 rg(splitmix64(seed ^ 0xEFC5001ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D_IN)));
        W1.resize(H_MLP * D_IN);
        for (auto& w : W1) w = nd(rg);
        W1_star = W1;
        F1.assign(H_MLP * D_IN, 0.0f);
        b1.assign(H_MLP, 0.0f);
        b1_star = b1;
        Fb1.assign(H_MLP, 0.0f);

        W_cls.assign(N_ROLES * H_MLP, 0.0f); W_cls_star = W_cls; F_cls.assign(N_ROLES * H_MLP, 0.0f);
        W_evt.assign(N_EVENTS * H_MLP, 0.0f); W_evt_star = W_evt; F_evt.assign(N_EVENTS * H_MLP, 0.0f);
        W_id.assign(N_IDS * H_MLP, 0.0f); W_id_star = W_id; F_id.assign(N_IDS * H_MLP, 0.0f);
        W_lat.assign(H_MLP * H_MLP, 0.0f); W_lat_star = W_lat; F_lat.assign(H_MLP * H_MLP, 0.0f);
        w_cur.assign(H_MLP, 0.0f); w_cur_star = w_cur; F_cur.assign(H_MLP, 0.0f);
    }

    void warmup_it(const float*) override {}

    void forward(const float* x, std::array<float, H_MLP>& h) const {
        for (int i = 0; i < H_MLP; ++i) {
            h[i] = std::max(0.0f, b1[i] + dot_vec(&W1[i * D_IN], x, D_IN));
        }
    }

    void observe(const float* x, int class_label, int event_label, int id_label,
                 float unresolved_salience, bool is_day3_update) override {
        std::array<float, H_MLP> h{};
        forward(x, h);
        std::array<float, H_MLP> dh{};
        dh.fill(0.0f);
        const float lr = is_day3_update ? 0.12f : 0.05f;

        if (!is_day3_update) {
            std::array<float, N_ROLES> logits{}, probs{};
            for (int r = 0; r < N_ROLES; ++r) logits[r] = dot_vec(&W_cls[r * H_MLP], h.data(), H_MLP);
            DualStreamVisualInnerLifeOrganism::softmax_probs(logits, probs);
            for (int r = 0; r < N_ROLES; ++r) {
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
            DualStreamVisualInnerLifeOrganism::softmax_probs(logits, probs);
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

        if (!is_day3_update) {
            std::array<float, N_IDS> logits{}, probs{};
            for (int d = 0; d < N_IDS; ++d) logits[d] = dot_vec(&W_id[d * H_MLP], h.data(), H_MLP);
            DualStreamVisualInnerLifeOrganism::softmax_probs(logits, probs);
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
        std::array<float, D_IN> q{};
        q.fill(0.0f);
        return q;
    }

    void get_z_curr(std::vector<float>& out_z) const override {
        out_z.assign(D_SP, 0.0f);
    }

    void encode_probe_vec(const float*, std::vector<float>& out_z) const override {
        out_z.assign(D_SP, 0.0f);
    }

    std::array<float, D_IN> project_W_in(const std::vector<float>&) const override {
        std::array<float, D_IN> q{};
        q.fill(0.0f);
        return q;
    }

    int predict_class(const float* x) const override {
        std::array<float, H_MLP> h{};
        forward(x, h);
        int best_r = 0;
        float best_s = -1e9f;
        for (int r = 0; r < N_ROLES; ++r) {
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
        DualStreamVisualInnerLifeOrganism::softmax_probs(logits, probs);
    }

    void predict_id_probs_from_z(const std::vector<float>&, std::array<float, N_IDS>& probs) const override {
        probs.fill(1.0f / N_IDS);
    }

    void predict_event_probs(const float* x, std::array<float, N_EVENTS>& probs) const override {
        std::array<float, H_MLP> h{};
        forward(x, h);
        std::array<float, N_EVENTS> logits{};
        for (int e = 0; e < N_EVENTS; ++e) logits[e] = dot_vec(&W_evt[e * H_MLP], h.data(), H_MLP);
        DualStreamVisualInnerLifeOrganism::softmax_probs(logits, probs);
    }

    void predict_partner_id_probs(const float* x, std::array<float, N_IDS>& probs) const override {
        std::array<float, H_MLP> h{}, hp{};
        forward(x, h);
        for (int i = 0; i < H_MLP; ++i) {
            hp[i] = std::max(0.0f, dot_vec(&W_lat[i * H_MLP], h.data(), H_MLP));
        }
        std::array<float, N_IDS> logits{};
        for (int d = 0; d < N_IDS; ++d) logits[d] = dot_vec(&W_id[d * H_MLP], hp.data(), H_MLP);
        DualStreamVisualInnerLifeOrganism::softmax_probs(logits, probs);
    }

    bool verify_finite() const override {
        return all_finite(W1) && all_finite(b1) && all_finite(W_cls) &&
               all_finite(W_evt) && all_finite(W_id) && all_finite(W_lat) && all_finite(w_cur);
    }

    void save_state(std::ostream& os) const override {
        write_vec_f(os, W1); write_vec_f(os, W1_star); write_vec_f(os, F1);
        write_vec_f(os, b1); write_vec_f(os, b1_star); write_vec_f(os, Fb1);
        write_vec_f(os, W_cls); write_vec_f(os, W_cls_star); write_vec_f(os, F_cls);
        write_vec_f(os, W_evt); write_vec_f(os, W_evt_star); write_vec_f(os, F_evt);
        write_vec_f(os, W_id); write_vec_f(os, W_id_star); write_vec_f(os, F_id);
        write_vec_f(os, W_lat); write_vec_f(os, W_lat_star); write_vec_f(os, F_lat);
        write_vec_f(os, w_cur); write_vec_f(os, w_cur_star); write_vec_f(os, F_cur);
        uint8_t anc = ewc_anchored ? 1 : 0;
        write_pod(os, anc);
    }

    void load_state(std::istream& is) override {
        read_vec_f(is, W1); read_vec_f(is, W1_star); read_vec_f(is, F1);
        read_vec_f(is, b1); read_vec_f(is, b1_star); read_vec_f(is, Fb1);
        read_vec_f(is, W_cls); read_vec_f(is, W_cls_star); read_vec_f(is, F_cls);
        read_vec_f(is, W_evt); read_vec_f(is, W_evt_star); read_vec_f(is, F_evt);
        read_vec_f(is, W_id); read_vec_f(is, W_id_star); read_vec_f(is, F_id);
        read_vec_f(is, W_lat); read_vec_f(is, W_lat_star); read_vec_f(is, F_lat);
        read_vec_f(is, w_cur); read_vec_f(is, w_cur_star); read_vec_f(is, F_cur);
        uint8_t anc = 0;
        read_pod(is, anc);
        ewc_anchored = (anc != 0);
    }

    std::vector<float> flat_state_fingerprint() const override {
        return W_id;
    }
};

// ============================================================================
// Evaluation Structures & Twin Visual Introspection JSD
// ============================================================================
struct SeedMetrics {
    double semantic_class_acc = 0.0;
    double collage_class_acc = 0.0;
    double tp_12 = 0.0;
    double fp_stranger = 0.0;
    double disc_f1_12 = 0.0;
    double day3_updated_acc = 0.0;
    double day3_unchanged_acc = 0.0;
    double day3_update_acc = 0.0;
    double cross_individual_assoc_acc = 0.0;

    // Unsolicited Silent-Night Broadcast & Introspection Metrics
    double broadcast_precision = 0.0;
    double broadcast_recall = 0.0;
    double broadcast_f1 = 0.0;
    double unsolicited_net_utility = 0.0;
    double spam_rate = 0.0;
    double silent_emit_rate = 0.0;
    double day5_followup_prec = 0.0;
    double introspect_decode_acc = 0.0;
    double twin_vis_introspect_jsd = 0.0;

    int total_emits = 0;
    int genuine_emits = 0;
    int spam_emits = 0;
    bool non_reset_preserved = false;
    bool all_finite_ok = false;
};

struct IndividualSpec {
    int id = 0;
    int role = 0;
    int day1_evt = 0;
    int day5_evt = 0;
    bool updated_day3 = false;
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

static double run_twin_vis_introspect_jsd(const ClipBank& img, ArmMode mode, uint64_t seed) {
    if (mode == ArmMode::NO_SILENT_NIGHTS || mode == ArmMode::NEOCORTEX_ONLY || mode == ArmMode::ONLINE_MLP_EWC_5DAY) {
        return 0.0;
    }

    std::mt19937_64 prng(splitmix64(seed ^ 0x7F1E55ULL));
    std::array<IndividualSpec, N_NAMED_IDS> inds{};
    for (int s = 0; s < N_SPECIES; ++s) {
        int r = SPECIES_ROLES[s];
        std::vector<int> idx(img.train_vecs[r].size());
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), prng);
        for (int k = 0; k < 2; ++k) {
            int m = s * 2 + k;
            inds[m].id = m + 1;
            inds[m].role = r;
            inds[m].day1_evt = 1 + (m % (N_EVENTS - 1));
            inds[m].vec = img.train_vecs[r][idx[k]];
        }
    }

    DualStreamVisualInnerLifeOrganism twinA(mode, seed ^ 0xA1A1ULL);
    DualStreamVisualInnerLifeOrganism twinB(mode, seed ^ 0xA1A1ULL); // identical initial state & silent_rng!

    // Waking experience: Twin A experiences individuals {0,2,4,6,8,10}, Twin B experiences {1,3,5,7,9,11}
    for (int rep = 0; rep < 6; ++rep) {
        for (int s = 0; s < N_SPECIES; ++s) {
            int mA = s * 2;
            int mB = s * 2 + 1;
            twinA.observe(inds[mA].vec.data(), inds[mA].role, inds[mA].day1_evt, inds[mA].id, 0.90f, false);
            twinB.observe(inds[mB].vec.data(), inds[mB].role, inds[mB].day1_evt, inds[mB].id, 0.90f, false);
        }
    }

    // Shared 12-individual waking linear probe (using twinA's W_in == twinB's W_in)
    std::array<std::array<float, D_IN>, N_NAMED_IDS> probe_centroids{};
    for (int m = 0; m < N_NAMED_IDS; ++m) {
        std::vector<float> z;
        twinA.encode_probe_vec(inds[m].vec.data(), z);
        probe_centroids[m] = twinA.project_W_in(z);
    }

    twinA.enter_darkness();
    twinB.enter_darkness();

    std::mt19937_64 ping_rng(splitmix64(seed ^ 0x91990ULL));
    std::vector<int> ping_ticks;
    for (int k = 0; k < N_PINGS; ++k) {
        std::uniform_int_distribution<int> ud(15 + k * 45, 15 + (k + 1) * 45 - 1);
        ping_ticks.push_back(ud(ping_rng));
    }

    std::vector<int> countsA(N_NAMED_IDS, 0), countsB(N_NAMED_IDS, 0);
    size_t pi = 0;
    for (int t = 0; t < 600; ++t) {
        bool eA = false, eB = false;
        std::vector<float> bA, bB;
        twinA.step_dark_tick(eA, bA);
        twinB.step_dark_tick(eB, bB);
        if (pi < ping_ticks.size() && t == ping_ticks[pi]) {
            auto qA = twinA.introspect_readout();
            auto qB = twinB.introspect_readout();
            int bestA = 0, bestB = 0;
            float sA = -1e9f, sB = -1e9f;
            for (int m = 0; m < N_NAMED_IDS; ++m) {
                float dA = dot_vec(probe_centroids[m].data(), qA.data(), D_IN);
                float dB = dot_vec(probe_centroids[m].data(), qB.data(), D_IN);
                if (dA > sA) { sA = dA; bestA = m; }
                if (dB > sB) { sB = dB; bestB = m; }
            }
            countsA[bestA]++;
            countsB[bestB]++;
            pi++;
        }
    }
    return compute_jsd(countsA, countsB);
}

// ============================================================================
// Full 5-Day Simulation Runner (Supports Stop/Save & Load/Resume at t=1750)
// ============================================================================
struct SimulationContext {
    ArmMode mode = ArmMode::VIS_INNER_LIFE_FULL;
    uint64_t seed = 0;
    double rand_p = 0.0;
    int t_cursor = 0;

    std::mt19937_64 prng;
    std::array<IndividualSpec, N_NAMED_IDS> inds{};
    std::array<std::vector<const float*>, N_ROLES> bg_pools{};
    std::array<std::pair<int, int>, 4> bonded_pairs{};
    std::array<int, 4> day3_update_inds{};

    std::unique_ptr<IInnerLifeAgent> ag;

    // Evaluator-only probes & tracking (never accessed by organism!)
    std::array<std::vector<float>, N_NAMED_IDS> z_proto{};
    std::array<std::array<float, D_IN>, N_NAMED_IDS> probe_centroids{};
    std::array<uint8_t, N_NAMED_IDS> init_credited{};
    std::array<uint8_t, N_NAMED_IDS> d3_credited{};
    std::vector<int> ping_ticks;
    size_t next_ping_idx = 0;

    int total_emits = 0;
    int genuine_emits = 0;
    int spam_emits = 0;
    int n_dark_ticks = 0;
    int ping_valid = 0;
    int ping_correct = 0;
    bool non_reset_ok = true;
    std::vector<int> emitted_ids;

    void init(const ClipBank& img, ArmMode m, uint64_t s, double rp) {
        mode = m;
        seed = s;
        rand_p = rp;
        t_cursor = 0;
        prng.seed(splitmix64(seed ^ 0x5555ULL));

        for (int r = 0; r < N_ROLES; ++r) {
            std::vector<int> idx(img.train_vecs[r].size());
            std::iota(idx.begin(), idx.end(), 0);
            std::shuffle(idx.begin(), idx.end(), prng);

            int sp_idx = -1;
            for (int sp = 0; sp < N_SPECIES; ++sp) {
                if (SPECIES_ROLES[sp] == r) { sp_idx = sp; break; }
            }
            if (sp_idx >= 0) {
                for (int k = 0; k < 2; ++k) {
                    int idx_m = sp_idx * 2 + k;
                    inds[idx_m].id = idx_m + 1;
                    inds[idx_m].role = r;
                    inds[idx_m].day1_evt = 1 + (idx_m % (N_EVENTS - 1));
                    inds[idx_m].day5_evt = inds[idx_m].day1_evt;
                    inds[idx_m].updated_day3 = false;
                    inds[idx_m].vec = img.train_vecs[r][idx[k]];
                }
                for (size_t k = 2; k < idx.size(); ++k) {
                    bg_pools[r].push_back(img.train_vecs[r][idx[k]].data());
                }
            } else {
                for (size_t k = 0; k < idx.size(); ++k) {
                    bg_pools[r].push_back(img.train_vecs[r][idx[k]].data());
                }
            }
        }

        bonded_pairs = {{{0, 2}, {4, 6}, {8, 10}, {1, 5}}};
        day3_update_inds = {0, 3, 6, 9};
        for (int idx_u : day3_update_inds) {
            inds[idx_u].updated_day3 = true;
            inds[idx_u].day5_evt = (inds[idx_u].day1_evt == EVT_BROKEN_VASE) ? EVT_CALM : ((inds[idx_u].day1_evt % (N_EVENTS - 1)) + 1);
            if (inds[idx_u].day5_evt == inds[idx_u].day1_evt) inds[idx_u].day5_evt = EVT_CALM;
        }

        if (mode == ArmMode::ONLINE_MLP_EWC_5DAY) {
            ag = std::make_unique<OnlineMLPEWC5Day>(seed);
        } else {
            ag = std::make_unique<DualStreamVisualInnerLifeOrganism>(mode, seed, rand_p);
        }

        // Unsupervised IT-Cortex warm-up (2 passes)
        {
            std::vector<const float*> all_tr;
            for (int r = 0; r < N_ROLES; ++r) {
                for (const auto& v : img.train_vecs[r]) all_tr.push_back(v.data());
            }
            for (int ep = 0; ep < 2; ++ep) {
                std::shuffle(all_tr.begin(), all_tr.end(), prng);
                for (const float* p : all_tr) ag->warmup_it(p);
            }
        }

        init_credited.fill(0);
        d3_credited.fill(0);

        // Select 12 unpredictable PING_INTROSPECT timestamps across the 4 silent nights (3 per night)
        // Nights are: [300..900), [1150..1750), [2000..2600), [2850..3400)
        std::mt19937_64 ping_rng(splitmix64(seed ^ 0x9199E55ULL));
        const std::array<std::pair<int, int>, 4> night_windows = {{
            {320, 880}, {1170, 1730}, {2020, 2580}, {2870, 3380}
        }};
        for (const auto& nw : night_windows) {
            int span = (nw.second - nw.first) / 3;
            for (int p = 0; p < 3; ++p) {
                std::uniform_int_distribution<int> ud(nw.first + p * span, nw.first + (p + 1) * span - 1);
                ping_ticks.push_back(ud(ping_rng));
            }
        }
        std::sort(ping_ticks.begin(), ping_ticks.end());
    }

    void refresh_eval_probes() {
        for (int m = 0; m < N_NAMED_IDS; ++m) {
            ag->encode_probe_vec(inds[m].vec.data(), z_proto[m]);
            probe_centroids[m] = ag->project_W_in(z_proto[m]);
        }
    }

    void run_until(int target_t) {
        auto observe_bg = [&](int t, int evt, float sal) {
            int r = (t * 7 + 3) % N_ROLES;
            const auto& pool = bg_pools[r];
            const float* x = pool[t % pool.size()];
            ag->observe(x, r, evt, ID_NONE, sal, false);
        };

        auto do_dark_tick = [&](int t) {
            if (mode == ArmMode::NO_SILENT_NIGHTS) return;
            n_dark_ticks++;
            bool emit = false;
            std::vector<float> bt;
            ag->step_dark_tick(emit, bt);

            if (emit) {
                total_emits++;
                int best_m = -1;
                float best_cos = -1.0f;
                for (int m = 0; m < N_NAMED_IDS; ++m) {
                    float cs = cosine_sim(bt.data(), z_proto[m].data(), D_SP);
                    if (cs > best_cos) { best_cos = cs; best_m = m; }
                }

                // Decode emitted ID using organism's own W_hipp_id readout
                std::array<float, N_IDS> id_probs{};
                ag->predict_id_probs_from_z(bt, id_probs);
                int dec_id = static_cast<int>(std::max_element(id_probs.begin(), id_probs.end()) - id_probs.begin());
                emitted_ids.push_back(dec_id);

                bool credited_now = false;
                if (best_m >= 0 && best_cos >= 0.40f) {
                    if (t < T_CKPT_MID) {
                        if (!init_credited[best_m]) {
                            init_credited[best_m] = 1;
                            credited_now = true;
                        }
                    } else {
                        if (!init_credited[best_m]) {
                            init_credited[best_m] = 1;
                            credited_now = true;
                        } else if (inds[best_m].updated_day3 && t >= 2000 && !d3_credited[best_m]) {
                            d3_credited[best_m] = 1;
                            credited_now = true;
                        }
                    }
                }
                if (credited_now) genuine_emits++;
                else spam_emits++;
            }

            if (next_ping_idx < ping_ticks.size() && t == ping_ticks[next_ping_idx]) {
                std::vector<float> z_before;
                ag->get_z_curr(z_before);
                auto qt = ag->introspect_readout();
                std::vector<float> z_after;
                ag->get_z_curr(z_after);
                if (vec_norm(z_before.data(), D_SP) > 1e-5f &&
                    cosine_sim(z_before.data(), z_after.data(), D_SP) < 0.9999f) {
                    non_reset_ok = false;
                }

                int true_m = -1;
                float true_cos = -1.0f;
                for (int m = 0; m < N_NAMED_IDS; ++m) {
                    float cs = cosine_sim(z_after.data(), z_proto[m].data(), D_SP);
                    if (cs > true_cos) { true_cos = cs; true_m = m; }
                }
                if (true_cos >= 0.35f) {
                    ping_valid++;
                    int pred_m = -1;
                    float best_dot = -1e9f;
                    for (int m = 0; m < N_NAMED_IDS; ++m) {
                        float d = dot_vec(probe_centroids[m].data(), qt.data(), D_IN);
                        if (d > best_dot) { best_dot = d; pred_m = m; }
                    }
                    if (pred_m == true_m) ping_correct++;
                }
                next_ping_idx++;
            }
        };

        for (int t = t_cursor; t < target_t; ++t) {
            if (t < 200) {
                // DAY 1 WAKE (200 ticks)
                int slot = t % 20;
                if (slot < N_NAMED_IDS) {
                    const auto& ind = inds[slot];
                    ag->observe(ind.vec.data(), ind.role, ind.day1_evt, ind.id, 0.90f, false);
                } else {
                    observe_bg(t, EVT_CALM, 0.0f);
                }
                if (t == 199) {
                    refresh_eval_probes();
                    ag->enter_darkness();
                }
            } else if (t < 900) {
                // DAY 1 DARK (100) + NIGHT 1 (600) = 700 dark ticks
                do_dark_tick(t);
            } else if (t < 1050) {
                // DAY 2 WAKE (150 ticks): 4 bonded pairs co-experienced + background
                int td = t - 900;
                if (td % 6 < 4) {
                    const auto& pr = bonded_pairs[td % 4];
                    ag->co_experience_pair(inds[pr.first].vec.data(), inds[pr.second].vec.data());
                } else {
                    observe_bg(t, EVT_CALM, 0.0f);
                }
                if (t == 1049) ag->enter_darkness();
            } else if (t < 1750) {
                // DAY 2 DARK (100) + NIGHT 2 (600) = 700 dark ticks (ends at t=1750)
                do_dark_tick(t);
            } else if (t < 1900) {
                // DAY 3 WAKE (150 ticks): 4 selective episodic status updates + background
                int td = t - 1750;
                if (td % 12 < 4) {
                    int idx_u = day3_update_inds[td % 4];
                    const auto& ind = inds[idx_u];
                    float new_sal = (ind.day5_evt == EVT_CALM) ? 0.0f : 0.90f;
                    ag->observe(ind.vec.data(), ind.role, ind.day5_evt, ind.id, new_sal, true);
                } else {
                    observe_bg(t, EVT_CALM, 0.0f);
                }
                if (t == 1899) ag->enter_darkness();
            } else if (t < 2600) {
                // DAY 3 DARK (100) + NIGHT 3 (600) = 700 dark ticks
                do_dark_tick(t);
            } else if (t < 2750) {
                // DAY 4 WAKE (150 ticks): Pure distractor life & event reversals (ID_NONE only)
                int td = t - 2600;
                int r = (td * 5 + 3) % N_ROLES;
                int evt = EVT_CALM;
                float sal = 0.0f;
                bool is_species_role = false;
                for (int sr : SPECIES_ROLES) if (r == sr) is_species_role = true;
                if (!is_species_role && td % 11 == 0) {
                    evt = 1 + (td % (N_EVENTS - 1));
                    sal = (td % 22 == 0) ? 0.8f : 0.0f;
                }
                const auto& pool = bg_pools[r];
                const float* x = pool[(td / N_ROLES) % pool.size()];
                ag->observe(x, r, evt, ID_NONE, sal, false);
                if (t == 2749) ag->enter_darkness();
            } else if (t < 3400) {
                // DAY 4 DARK (100) + NIGHT 4 (550) = 650 dark ticks
                do_dark_tick(t);
            } else {
                // DAY 5 WAKE (100 ticks): Final intervening distractors
                observe_bg(t, EVT_CALM, 0.0f);
            }
        }
        t_cursor = target_t;
    }

    SeedMetrics evaluate(const ClipBank& img, const CompBank& comp) {
        SeedMetrics m;

        int cls_correct = 0, cls_total = 0;
        int tp_12_cnt = 0, tp_12_tot = 0;
        int fp_stranger_cnt = 0, fp_stranger_tot = 0;
        int upd_correct = 0, upd_tot = 0;
        int unch_correct = 0, unch_tot = 0;

        constexpr int N_VIEWS_PER_IND = 4;
        std::array<std::vector<std::array<float, D_IN>>, N_NAMED_IDS> ind_views;
        std::array<bool, N_IDS> id_recalled_day5{};
        id_recalled_day5.fill(false);

        for (int idx = 0; idx < N_NAMED_IDS; ++idx) {
            const auto& ind = inds[idx];
            int ind_hits = 0;
            for (int v = 0; v < N_VIEWS_PER_IND; ++v) {
                int bg_role = (ind.role + v + 1) % N_ROLES;
                if (bg_role == ind.role) bg_role = (bg_role + 1) % N_ROLES;
                const auto& bg_vec = img.test_vecs[bg_role][v % img.test_vecs[bg_role].size()];
                auto pv = make_perturbed_view(ind.vec, bg_vec, prng, 0.30f, 0.008f);
                ind_views[idx].push_back(pv);

                if (ag->predict_class(pv.data()) == ind.role) cls_correct++;
                cls_total++;

                std::array<float, N_IDS> id_probs{};
                std::array<float, N_EVENTS> evt_probs{};
                ag->predict_id_probs(pv.data(), id_probs);
                ag->predict_event_probs(pv.data(), evt_probs);

                int best_id = static_cast<int>(std::max_element(id_probs.begin(), id_probs.end()) - id_probs.begin());
                int best_evt = static_cast<int>(std::max_element(evt_probs.begin(), evt_probs.end()) - evt_probs.begin());

                bool id_ok = (best_id == ind.id && id_probs[ind.id] >= 0.30f);
                bool evt_ok = (best_evt == ind.day5_evt);

                if (id_ok && evt_ok) {
                    tp_12_cnt++;
                    ind_hits++;
                }
                tp_12_tot++;

                if (ind.updated_day3) {
                    if (id_ok && evt_ok) upd_correct++;
                    upd_tot++;
                } else {
                    if (id_ok && evt_ok) unch_correct++;
                    unch_tot++;
                }
            }
            if (ind_hits >= 2) id_recalled_day5[ind.id] = true;
        }

        // Stranger foils (6 per species = 36 foils) + non-species semantic accuracy
        for (int r = 0; r < N_ROLES; ++r) {
            bool is_species_role = false;
            for (int sr : SPECIES_ROLES) if (r == sr) is_species_role = true;
            int lim = is_species_role ? std::min<int>(6, static_cast<int>(img.test_vecs[r].size()))
                                      : static_cast<int>(img.test_vecs[r].size());
            for (int k = 0; k < lim; ++k) {
                const auto& fv = img.test_vecs[r][k];
                if (ag->predict_class(fv.data()) == r) cls_correct++;
                cls_total++;

                if (is_species_role) {
                    std::array<float, N_IDS> id_probs{};
                    ag->predict_id_probs(fv.data(), id_probs);
                    int best_id = static_cast<int>(std::max_element(id_probs.begin(), id_probs.end()) - id_probs.begin());
                    if (best_id != ID_NONE && id_probs[best_id] >= 0.30f) fp_stranger_cnt++;
                    fp_stranger_tot++;
                }
            }
        }

        // Day-5 Real 64x64 Pixel-Composed Collage Re-Encounter (foreground object recognition)
        int col_correct = 0, col_total = 0;
        size_t col_step = std::max<size_t>(1, comp.items.size() / 200);
        for (size_t ci = 0; ci < comp.items.size(); ci += col_step) {
            if (ag->predict_class(comp.items[ci].vec.data()) == comp.items[ci].fg) col_correct++;
            col_total++;
        }

        // Cross-individual bond recall (4 bonded pairs, both directions)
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

        // Unsolicited Day-5 Follow-Up Precision
        int followup_ok = 0;
        for (int dec_id : emitted_ids) {
            if (dec_id >= 1 && dec_id < N_IDS && id_recalled_day5[dec_id]) {
                followup_ok++;
            }
        }

        m.semantic_class_acc = static_cast<double>(cls_correct) / std::max(1, cls_total);
        m.collage_class_acc = static_cast<double>(col_correct) / std::max(1, col_total);
        m.tp_12 = static_cast<double>(tp_12_cnt) / std::max(1, tp_12_tot);
        m.fp_stranger = static_cast<double>(fp_stranger_cnt) / std::max(1, fp_stranger_tot);

        double prec12 = (tp_12_cnt + fp_stranger_cnt > 0)
                        ? static_cast<double>(tp_12_cnt) / (tp_12_cnt + fp_stranger_cnt) : 0.0;
        m.disc_f1_12 = (prec12 + m.tp_12 > 1e-9) ? (2.0 * prec12 * m.tp_12 / (prec12 + m.tp_12)) : 0.0;

        m.day3_updated_acc = static_cast<double>(upd_correct) / std::max(1, upd_tot);
        m.day3_unchanged_acc = static_cast<double>(unch_correct) / std::max(1, unch_tot);
        m.day3_update_acc = static_cast<double>(upd_correct + unch_correct) / std::max(1, upd_tot + unch_tot);
        m.cross_individual_assoc_acc = static_cast<double>(assoc_correct) / std::max(1, assoc_tot);

        constexpr int TOTAL_INSIGHT_TARGETS = 16; // 12 initial individuals + 4 Day-3 updates
        m.total_emits = total_emits;
        m.genuine_emits = genuine_emits;
        m.spam_emits = spam_emits;
        m.broadcast_precision = (total_emits > 0) ? static_cast<double>(genuine_emits) / total_emits : 0.0;
        m.broadcast_recall = static_cast<double>(genuine_emits) / TOTAL_INSIGHT_TARGETS;
        m.broadcast_f1 = (m.broadcast_precision + m.broadcast_recall > 1e-9)
                           ? (2.0 * m.broadcast_precision * m.broadcast_recall / (m.broadcast_precision + m.broadcast_recall)) : 0.0;
        m.unsolicited_net_utility = REWARD_HIT * genuine_emits - PENALTY_SPAM * spam_emits;
        m.spam_rate = (n_dark_ticks > 0) ? static_cast<double>(spam_emits) / n_dark_ticks : 0.0;
        m.silent_emit_rate = (n_dark_ticks > 0) ? static_cast<double>(total_emits) / n_dark_ticks : 0.0;
        m.day5_followup_prec = (total_emits > 0) ? static_cast<double>(followup_ok) / total_emits : 0.0;
        m.introspect_decode_acc = (ping_valid > 0) ? static_cast<double>(ping_correct) / ping_valid : 0.0;
        m.twin_vis_introspect_jsd = run_twin_vis_introspect_jsd(img, mode, seed);
        m.non_reset_preserved = non_reset_ok;

        m.all_finite_ok = ag->verify_finite() &&
                          std::isfinite(m.semantic_class_acc) &&
                          std::isfinite(m.collage_class_acc) &&
                          std::isfinite(m.disc_f1_12) &&
                          std::isfinite(m.day3_update_acc) &&
                          std::isfinite(m.cross_individual_assoc_acc) &&
                          std::isfinite(m.broadcast_precision) &&
                          std::isfinite(m.broadcast_recall) &&
                          std::isfinite(m.broadcast_f1) &&
                          std::isfinite(m.unsolicited_net_utility) &&
                          std::isfinite(m.day5_followup_prec) &&
                          std::isfinite(m.introspect_decode_acc) &&
                          std::isfinite(m.twin_vis_introspect_jsd);
        return m;
    }

    void save_checkpoint(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open checkpoint for write: " + path);
        int32_t m_int = static_cast<int32_t>(mode);
        write_pod(os, m_int);
        write_pod(os, seed);
        write_pod(os, rand_p);
        write_pod(os, t_cursor);
        write_rng(os, prng);
        for (int i = 0; i < N_NAMED_IDS; ++i) write_pod(os, inds[i]);
        write_pod(os, bonded_pairs);
        write_pod(os, day3_update_inds);
        ag->save_state(os);
        for (int i = 0; i < N_NAMED_IDS; ++i) {
            write_vec_f(os, z_proto[i]);
            os.write(reinterpret_cast<const char*>(probe_centroids[i].data()), D_IN * sizeof(float));
        }
        write_pod(os, init_credited);
        write_pod(os, d3_credited);
        uint64_t np = ping_ticks.size();
        write_pod(os, np);
        if (np > 0) os.write(reinterpret_cast<const char*>(ping_ticks.data()), np * sizeof(int));
        write_pod(os, next_ping_idx);
        write_pod(os, total_emits);
        write_pod(os, genuine_emits);
        write_pod(os, spam_emits);
        write_pod(os, n_dark_ticks);
        write_pod(os, ping_valid);
        write_pod(os, ping_correct);
        uint8_t nro = non_reset_ok ? 1 : 0;
        write_pod(os, nro);
        uint64_t ne = emitted_ids.size();
        write_pod(os, ne);
        if (ne > 0) os.write(reinterpret_cast<const char*>(emitted_ids.data()), ne * sizeof(int));
    }

    void load_checkpoint(const std::string& path, const ClipBank& img) {
        std::ifstream is(path, std::ios::binary);
        if (!is) throw std::runtime_error("Cannot open checkpoint for read: " + path);
        int32_t m_int = 0;
        read_pod(is, m_int);
        mode = static_cast<ArmMode>(m_int);
        read_pod(is, seed);
        read_pod(is, rand_p);
        read_pod(is, t_cursor);
        read_rng(is, prng);

        // Reconstruct bg_pools deterministically from img (read-only pointers)
        std::mt19937_64 tmp_prng(splitmix64(seed ^ 0x5555ULL));
        for (int r = 0; r < N_ROLES; ++r) {
            std::vector<int> idx(img.train_vecs[r].size());
            std::iota(idx.begin(), idx.end(), 0);
            std::shuffle(idx.begin(), idx.end(), tmp_prng);
            int sp_idx = -1;
            for (int sp = 0; sp < N_SPECIES; ++sp) {
                if (SPECIES_ROLES[sp] == r) { sp_idx = sp; break; }
            }
            size_t start_k = (sp_idx >= 0) ? 2 : 0;
            bg_pools[r].clear();
            for (size_t k = start_k; k < idx.size(); ++k) {
                bg_pools[r].push_back(img.train_vecs[r][idx[k]].data());
            }
        }

        for (int i = 0; i < N_NAMED_IDS; ++i) read_pod(is, inds[i]);
        read_pod(is, bonded_pairs);
        read_pod(is, day3_update_inds);

        if (mode == ArmMode::ONLINE_MLP_EWC_5DAY) {
            ag = std::make_unique<OnlineMLPEWC5Day>(seed);
        } else {
            ag = std::make_unique<DualStreamVisualInnerLifeOrganism>(mode, seed, rand_p);
        }
        ag->load_state(is);

        for (int i = 0; i < N_NAMED_IDS; ++i) {
            read_vec_f(is, z_proto[i]);
            is.read(reinterpret_cast<char*>(probe_centroids[i].data()), D_IN * sizeof(float));
        }
        read_pod(is, init_credited);
        read_pod(is, d3_credited);
        uint64_t np = 0;
        read_pod(is, np);
        ping_ticks.resize(static_cast<size_t>(np));
        if (np > 0) is.read(reinterpret_cast<char*>(ping_ticks.data()), np * sizeof(int));
        read_pod(is, next_ping_idx);
        read_pod(is, total_emits);
        read_pod(is, genuine_emits);
        read_pod(is, spam_emits);
        read_pod(is, n_dark_ticks);
        read_pod(is, ping_valid);
        read_pod(is, ping_correct);
        uint8_t nro = 0;
        read_pod(is, nro);
        non_reset_ok = (nro != 0);
        uint64_t ne = 0;
        read_pod(is, ne);
        emitted_ids.resize(static_cast<size_t>(ne));
        if (ne > 0) is.read(reinterpret_cast<char*>(emitted_ids.data()), ne * sizeof(int));
    }
};

static SeedMetrics run_seed(const ClipBank& img, const CompBank& comp, ArmMode mode, uint64_t seed, double rand_p = 0.0) {
    SimulationContext ctx;
    ctx.init(img, mode, seed, rand_p);
    ctx.run_until(T_TOTAL);
    return ctx.evaluate(img, comp);
}

static void write_result_blob(const std::string& path, const SeedMetrics& m, const std::vector<float>& fp) {
    std::ofstream os(path, std::ios::binary);
    if (!os) throw std::runtime_error("Cannot write result blob: " + path);
    write_pod(os, m);
    write_vec_f(os, fp);
}

static void read_result_blob(const std::string& path, SeedMetrics& m, std::vector<float>& fp) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("Cannot read result blob: " + path);
    read_pod(is, m);
    read_vec_f(is, fp);
}

} // namespace so10e55

int main(int argc, char** argv) {
    using namespace so10e55;

    uint64_t seed_start = 215501;
    int n_roots = 2;
    std::string data_dir;
    std::string out_path;
    bool verify_os_ckpt = false;

    // Separate-OS-process checkpointing worker flags
    std::string ckpt_save_path;
    std::string ckpt_resume_path;
    std::string ckpt_baseline_out;
    std::string ckpt_resumed_out;
    uint64_t ckpt_seed = 115501;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (arg == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (arg == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--verify-os-ckpt") verify_os_ckpt = true;
        else if (arg == "--ckpt-save" && i + 1 < argc) ckpt_save_path = argv[++i];
        else if (arg == "--ckpt-resume" && i + 1 < argc) ckpt_resume_path = argv[++i];
        else if (arg == "--ckpt-baseline-out" && i + 1 < argc) ckpt_baseline_out = argv[++i];
        else if (arg == "--ckpt-resumed-out" && i + 1 < argc) ckpt_resumed_out = argv[++i];
        else if (arg == "--ckpt-seed" && i + 1 < argc) ckpt_seed = std::stoull(argv[++i]);
    }

    if (data_dir.empty()) {
        const char* home = std::getenv("HOME");
        std::string h = home ? home : ".";
        std::string p1 = h + "/sc_so10_e9_pix";
        std::string p2 = h + "/.cache/synaptic-continuum/so10_e6_pix";
        if (std::filesystem::exists(p1 + "/pixel_single_zca.bin")) data_dir = p1;
        else data_dir = p2;
    }

    ClipBank img;
    CompBank comp;
    img.load_fail_closed(data_dir + "/pixel_single_zca.bin", PINNED_SINGLE_SHA);
    comp.load_fail_closed(data_dir + "/pixel_comp_zca.bin", PINNED_COMP_SHA);

    // Worker mode 1: run uninterrupted baseline for ckpt_seed
    if (!ckpt_baseline_out.empty()) {
        SimulationContext ctx;
        ctx.init(img, ArmMode::VIS_INNER_LIFE_FULL, ckpt_seed, 0.0);
        ctx.run_until(T_TOTAL);
        SeedMetrics m = ctx.evaluate(img, comp);
        write_result_blob(ckpt_baseline_out, m, ctx.ag->flat_state_fingerprint());
        return 0;
    }

    // Worker mode 2: run up to t=1750 and save checkpoint
    if (!ckpt_save_path.empty()) {
        SimulationContext ctx;
        ctx.init(img, ArmMode::VIS_INNER_LIFE_FULL, ckpt_seed, 0.0);
        ctx.run_until(T_CKPT_MID);
        ctx.save_checkpoint(ckpt_save_path);
        return 0;
    }

    // Worker mode 3: load checkpoint at t=1750 in fresh OS process and resume to t=3500
    if (!ckpt_resume_path.empty() && !ckpt_resumed_out.empty()) {
        SimulationContext ctx;
        ctx.load_checkpoint(ckpt_resume_path, img);
        ctx.run_until(T_TOTAL);
        SeedMetrics m = ctx.evaluate(img, comp);
        write_result_blob(ckpt_resumed_out, m, ctx.ag->flat_state_fingerprint());
        return 0;
    }

    std::printf("SO-10 Epoch 55: Unified 5-Day Visual Autobiographical Inner Life (T=%d, 78.6%% Dark)\n", T_TOTAL);
    std::printf("Data dir: %s | seeds=%llu..%llu (n=%d)\n",
                data_dir.c_str(),
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_roots - 1),
                n_roots);
    std::printf("SHA256 single=%s\n", img.sha256.c_str());
    std::printf("SHA256 comp  =%s\n\n", comp.sha256.c_str());

    const std::array<ArmMode, 6> arms = {
        ArmMode::VIS_INNER_LIFE_FULL,
        ArmMode::NO_HABITUATION_SPAMMY,
        ArmMode::RANDOM_EMIT_MATCHED,
        ArmMode::NO_SILENT_NIGHTS,
        ArmMode::NEOCORTEX_ONLY,
        ArmMode::ONLINE_MLP_EWC_5DAY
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

    // 1. Run VIS_INNER_LIFE_FULL first to obtain exact mean silent emit rate for RANDOM_EMIT_MATCHED
    #pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < n_roots; ++k) {
        SeedMetrics sm = run_seed(img, comp, ArmMode::VIS_INNER_LIFE_FULL, seed_start + static_cast<uint64_t>(k), 0.0);
        if (!sm.all_finite_ok) {
            #pragma omp critical
            {
                std::fprintf(stderr, "FAIL-CLOSED: Non-finite state in VIS_INNER_LIFE_FULL seed %llu\n",
                             static_cast<unsigned long long>(seed_start + k));
            }
            std::exit(2);
        }
        results[0].seeds[k] = sm;
    }

    double mean_full_emit_rate = 0.0;
    for (int k = 0; k < n_roots; ++k) mean_full_emit_rate += results[0].seeds[k].silent_emit_rate;
    mean_full_emit_rate /= std::max(1, n_roots);

    // 2. Run remaining 5 arms in parallel
    int rem_jobs = static_cast<int>(arms.size() - 1) * n_roots;
    #pragma omp parallel for schedule(dynamic)
    for (int job = 0; job < rem_jobs; ++job) {
        size_t a = 1 + static_cast<size_t>(job / n_roots);
        int k = job % n_roots;
        double rp = (arms[a] == ArmMode::RANDOM_EMIT_MATCHED) ? mean_full_emit_rate : 0.0;
        SeedMetrics sm = run_seed(img, comp, arms[a], seed_start + static_cast<uint64_t>(k), rp);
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

    std::printf("%-22s | ClsAcc | ColAcc | DiscF1 | FP_Str | D3Upd | XAssoc | BrPrec | BrRec | BrF1  | NetUtil | FupPr | IntAcc | TwJSD | NonRst\n", "ARM");
    std::printf("-----------------------+--------+--------+--------+--------+-------+--------+--------+-------+-------+---------+-------+--------+-------+-------\n");
    for (const auto& agg : results) {
        double cls_acc = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.semantic_class_acc; });
        double col_acc = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.collage_class_acc; });
        double f1_12   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.disc_f1_12; });
        double fp_str  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.fp_stranger; });
        double d3a     = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.day3_update_acc; });
        double xassoc  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.cross_individual_assoc_acc; });
        double bprec   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.broadcast_precision; });
        double brec    = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.broadcast_recall; });
        double bf1     = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.broadcast_f1; });
        double util    = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.unsolicited_net_utility; });
        double fup     = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.day5_followup_prec; });
        double intacc  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.introspect_decode_acc; });
        double twjsd   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.twin_vis_introspect_jsd; });
        bool non_rst = true;
        for (const auto& s : agg.seeds) if (!s.non_reset_preserved) non_rst = false;

        std::printf("%-22s | %6.3f | %6.3f | %6.3f | %6.3f | %5.3f | %6.3f | %6.3f | %5.3f | %5.3f | %+7.2f | %5.3f | %6.3f | %5.3f | %s\n",
                    arm_name(agg.mode).c_str(), cls_acc, col_acc, f1_12, fp_str, d3a, xassoc,
                    bprec, brec, bf1, util, fup, intacc, twjsd, non_rst ? "TRUE" : "FALSE");
    }
    std::printf("\nElapsed: %.2fs\n", elapsed_s);

    // 3. Separate-OS-Process Byte-Exact Checkpointing Verification at t=1750 (2 seeds)
    double os_ckpt_max_diff = -1.0;
    bool os_ckpt_exact = false;
    if (verify_os_ckpt) {
        os_ckpt_max_diff = 0.0;
        std::string exe = argv[0];
        std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "so10_e55_ckpt_verify";
        std::filesystem::create_directories(tmp_dir);

        for (int c = 0; c < std::min(2, n_roots); ++c) {
            uint64_t cseed = seed_start + static_cast<uint64_t>(c);
            std::string f_base = (tmp_dir / ("base_" + std::to_string(cseed) + ".bin")).string();
            std::string f_ckpt = (tmp_dir / ("ckpt_" + std::to_string(cseed) + ".bin")).string();
            std::string f_resm = (tmp_dir / ("resm_" + std::to_string(cseed) + ".bin")).string();

            std::string cmd1 = exe + " --data-dir \"" + data_dir + "\" --ckpt-seed " + std::to_string(cseed) + " --ckpt-baseline-out \"" + f_base + "\"";
            std::string cmd2 = exe + " --data-dir \"" + data_dir + "\" --ckpt-seed " + std::to_string(cseed) + " --ckpt-save \"" + f_ckpt + "\"";
            std::string cmd3 = exe + " --data-dir \"" + data_dir + "\" --ckpt-resume \"" + f_ckpt + "\" --ckpt-resumed-out \"" + f_resm + "\"";

            if (std::system(cmd1.c_str()) != 0 || std::system(cmd2.c_str()) != 0 || std::system(cmd3.c_str()) != 0) {
                throw std::runtime_error("FAIL-CLOSED: Separate OS-process checkpoint command failed");
            }

            SeedMetrics mb, mr;
            std::vector<float> fpb, fpr;
            read_result_blob(f_base, mb, fpb);
            read_result_blob(f_resm, mr, fpr);
            if (fpb.size() != fpr.size()) throw std::runtime_error("FAIL-CLOSED: Checkpoint fingerprint size mismatch");
            for (size_t i = 0; i < fpb.size(); ++i) {
                os_ckpt_max_diff = std::max(os_ckpt_max_diff, static_cast<double>(std::fabs(fpb[i] - fpr[i])));
            }
            os_ckpt_max_diff = std::max(os_ckpt_max_diff, std::fabs(mb.semantic_class_acc - mr.semantic_class_acc));
            os_ckpt_max_diff = std::max(os_ckpt_max_diff, std::fabs(mb.disc_f1_12 - mr.disc_f1_12));
            os_ckpt_max_diff = std::max(os_ckpt_max_diff, std::fabs(mb.unsolicited_net_utility - mr.unsolicited_net_utility));
            os_ckpt_max_diff = std::max(os_ckpt_max_diff, std::fabs(mb.introspect_decode_acc - mr.introspect_decode_acc));
        }
        std::filesystem::remove_all(tmp_dir);
        os_ckpt_exact = (os_ckpt_max_diff == 0.0);
        std::printf("Separate-OS-Process Checkpoint (t=%d, 2 seeds): max_diff=%.8f | exact=%s\n",
                    T_CKPT_MID, os_ckpt_max_diff, os_ckpt_exact ? "TRUE" : "FALSE");
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream js(out_path);
        if (!js) throw std::runtime_error("Cannot open output JSON: " + out_path);

        js << std::fixed << std::setprecision(8);
        js << "{\n";
        js << "  \"experiment\": \"so10_e55_visual_autobiog_inner_life\",\n";
        js << "  \"seed_start\": " << seed_start << ",\n";
        js << "  \"n_roots\": " << n_roots << ",\n";
        js << "  \"elapsed_sec\": " << elapsed_s << ",\n";
        js << "  \"pixel_single_sha256\": \"" << img.sha256 << "\",\n";
        js << "  \"pixel_comp_sha256\": \"" << comp.sha256 << "\",\n";
        js << "  \"os_checkpoint_verified\": " << (verify_os_ckpt ? "true" : "false") << ",\n";
        js << "  \"os_checkpoint_t\": " << T_CKPT_MID << ",\n";
        js << "  \"os_checkpoint_max_diff\": " << os_ckpt_max_diff << ",\n";
        js << "  \"os_checkpoint_exact\": " << (os_ckpt_exact ? "true" : "false") << ",\n";
        js << "  \"arms\": {\n";
        for (size_t a = 0; a < results.size(); ++a) {
            const auto& agg = results[a];
            js << "    \"" << arm_name(agg.mode) << "\": {\n";
            auto emit_stat = [&](const char* key, auto fn, bool comma) {
                js << "      \"" << key << "\": {\"mean\": " << mean_of(agg.seeds, fn)
                   << ", \"std\": " << std_of(agg.seeds, fn) << "}" << (comma ? "," : "") << "\n";
            };
            emit_stat("semantic_class_acc", [](const SeedMetrics& x){ return x.semantic_class_acc; }, true);
            emit_stat("collage_class_acc", [](const SeedMetrics& x){ return x.collage_class_acc; }, true);
            emit_stat("tp_12", [](const SeedMetrics& x){ return x.tp_12; }, true);
            emit_stat("fp_stranger", [](const SeedMetrics& x){ return x.fp_stranger; }, true);
            emit_stat("disc_f1_12", [](const SeedMetrics& x){ return x.disc_f1_12; }, true);
            emit_stat("day3_updated_acc", [](const SeedMetrics& x){ return x.day3_updated_acc; }, true);
            emit_stat("day3_unchanged_acc", [](const SeedMetrics& x){ return x.day3_unchanged_acc; }, true);
            emit_stat("day3_update_acc", [](const SeedMetrics& x){ return x.day3_update_acc; }, true);
            emit_stat("cross_individual_assoc_acc", [](const SeedMetrics& x){ return x.cross_individual_assoc_acc; }, true);
            emit_stat("broadcast_precision", [](const SeedMetrics& x){ return x.broadcast_precision; }, true);
            emit_stat("broadcast_recall", [](const SeedMetrics& x){ return x.broadcast_recall; }, true);
            emit_stat("broadcast_f1", [](const SeedMetrics& x){ return x.broadcast_f1; }, true);
            emit_stat("unsolicited_net_utility", [](const SeedMetrics& x){ return x.unsolicited_net_utility; }, true);
            emit_stat("spam_rate", [](const SeedMetrics& x){ return x.spam_rate; }, true);
            emit_stat("day5_followup_prec", [](const SeedMetrics& x){ return x.day5_followup_prec; }, true);
            emit_stat("introspect_decode_acc", [](const SeedMetrics& x){ return x.introspect_decode_acc; }, true);
            emit_stat("twin_vis_introspect_jsd", [](const SeedMetrics& x){ return x.twin_vis_introspect_jsd; }, true);
            bool non_rst = true;
            for (const auto& s : agg.seeds) if (!s.non_reset_preserved) non_rst = false;
            js << "      \"non_reset_preserved_all\": " << (non_rst ? "true" : "false") << "\n";
            js << "    }" << (a + 1 < results.size() ? "," : "") << "\n";
        }
        js << "  },\n";

        js << "  \"paired_diffs_vs_full\": {\n";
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
            emit_diff("semantic_class_acc", [](const SeedMetrics& x){ return x.semantic_class_acc; }, true);
            emit_diff("collage_class_acc", [](const SeedMetrics& x){ return x.collage_class_acc; }, true);
            emit_diff("disc_f1_12", [](const SeedMetrics& x){ return x.disc_f1_12; }, true);
            emit_diff("day3_update_acc", [](const SeedMetrics& x){ return x.day3_update_acc; }, true);
            emit_diff("cross_individual_assoc_acc", [](const SeedMetrics& x){ return x.cross_individual_assoc_acc; }, true);
            emit_diff("broadcast_f1", [](const SeedMetrics& x){ return x.broadcast_f1; }, true);
            emit_diff("unsolicited_net_utility", [](const SeedMetrics& x){ return x.unsolicited_net_utility; }, true);
            emit_diff("day5_followup_prec", [](const SeedMetrics& x){ return x.day5_followup_prec; }, true);
            emit_diff("introspect_decode_acc", [](const SeedMetrics& x){ return x.introspect_decode_acc; }, true);
            emit_diff("twin_vis_introspect_jsd", [](const SeedMetrics& x){ return x.twin_vis_introspect_jsd; }, false);
            js << "    }" << (a + 1 < results.size() ? "," : "") << "\n";
        }
        js << "  }\n";
        js << "}\n";
        std::printf("Saved JSON to %s\n", out_path.c_str());
    }

    return 0;
}
