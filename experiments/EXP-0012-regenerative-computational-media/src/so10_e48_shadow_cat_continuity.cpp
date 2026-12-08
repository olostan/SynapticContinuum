// SO-10 Wave 14 — Epoch 48: "Shadow the Cat" Episodic-Semantic Continuity Prototype
// on Real 64x64 Pixel-Composed CIFAR-10 CLIP
//
// Multi-Day Instance Specificity + Relational Event Recall + Unsolicited Follow-Up Inquiry
// After 800+ Distractor Ticks & Silent Night Consolidation (100% list-free, ZERO replay buffer!)
//
// Timeline:
//   - IT-Cortex Unsupervised Warm-up (no labels/outcomes)
//   - DAY 1 (t=0..250): 9 CIFAR-10 classes; Instance_Shadow (cat) -> Event_BrokenVase + Tag_Shadow
//     (high unresolved salience); Cat_Other_1..6 -> Event_Calm; Instance_Buster (dog) -> Event_LostToy.
//   - NIGHT 1 (t=250..500): 250 ticks of complete visual darkness (x_t = 0, ZERO replay buffer!).
//   - DAY 2 DISTRACTORS (t=500..1300): 800 ticks of unrelated visual life & event reversals
//     without ever seeing Instance_Shadow or Instance_Buster again.
//   - DAY 2 RE-ENCOUNTER (t=1300, plasticity FROZEN):
//     Perturbed/collage view of Instance_Shadow, unseen Cat_Other_Foil, NonCat_Foil, Instance_Buster.
//     Measures:
//       1) SEMANTIC_CLASS_ACC (cat vs non-cat & 9-way class accuracy)
//       2) EPISODIC_INSTANCE_SPECIFICITY (TP_SHADOW, FP_OTHER_CAT, INSTANCE_DISCRIM_F1, TP-FP)
//       3) UNSOLICITED_FOLLOWUP_PRECISION (spontaneous BrokenVase_Status(Shadow) inquiry)
//       4) DAY2_LIVE_UPDATE (1 tick: Shadow did NOT break vase today -> curiosity drops cleanly,
//          identity Tag_Shadow preserved, Instance_Buster uncorrupted)
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e48_shadow_cat_continuity.cpp -o build/so10_e48_shadow_cat_continuity
//
// Smoke:
//   ./build/so10_e48_shadow_cat_continuity --seed-start 214801 --n-roots 4
// Holdout:
//   ./build/so10_e48_shadow_cat_continuity --seed-start 114801 --n-roots 16 --out runs/so10_epoch_48_holdout/e48_shadow_cat_continuity_gamian.json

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
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so10e48 {

constexpr int D_IN   = 512;
constexpr int D_IT   = 160;
constexpr int K_IT   = 10;
constexpr int D_SP   = 512;
constexpr int K_SP   = 20;
constexpr int D_CORT = 256;
constexpr int N_ROLES = 9;
constexpr int ROLE_CAT = 3;
constexpr int ROLE_DOG = 5;

constexpr int T_DAY1       = 250;
constexpr int T_NIGHT1     = 250;
constexpr int T_DISTRACTOR = 800;

constexpr int N_EVENTS = 3;
constexpr int EVT_CALM        = 0;
constexpr int EVT_BROKEN_VASE = 1;
constexpr int EVT_LOST_TOY    = 2;

constexpr int N_IDS = 3;
constexpr int ID_NONE   = 0;
constexpr int ID_SHADOW = 1;
constexpr int ID_BUSTER = 2;

constexpr int H_MLP = 128;

static const std::string PINNED_SINGLE_SHA = "40ebb7ae40cc41b713d3fe29afe0ff57b83201746b14effbb098c59171c0cebb";
static const std::string PINNED_COMP_SHA   = "68701f33b19bd050d3d3845e5b69bba443a8f4f02f76ac33b3914cc026f70f3e";

enum class ArmMode {
    DUAL_STREAM_SHADOW_FULL = 0,
    NEOCORTEX_ONLY_SEMANTIC = 1,
    HIPPOCAMPUS_ONLY_EPISODIC = 2,
    NO_SILENT_NIGHT_K0 = 3,
    ONLINE_MLP_EWC_BASELINE = 4
};

static std::string arm_name(ArmMode m) {
    switch (m) {
        case ArmMode::DUAL_STREAM_SHADOW_FULL:   return "DUAL_STREAM_SHADOW_FULL";
        case ArmMode::NEOCORTEX_ONLY_SEMANTIC:   return "NEOCORTEX_ONLY_SEMANTIC";
        case ArmMode::HIPPOCAMPUS_ONLY_EPISODIC: return "HIPPOCAMPUS_ONLY_EPISODIC";
        case ArmMode::NO_SILENT_NIGHT_K0:        return "NO_SILENT_NIGHT_K0";
        case ArmMode::ONLINE_MLP_EWC_BASELINE:   return "ONLINE_MLP_EWC_BASELINE";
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

template <typename Container>
static bool all_finite(const Container& c) {
    for (float x : c) {
        if (!std::isfinite(x)) return false;
    }
    return true;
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
        bool is_train = false;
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
        if (!ifs || n_comp <= 0 || dim != D_IN) throw std::runtime_error("FAIL-CLOSED: Unexpected comp header in " + path);
        std::vector<float> arr(static_cast<size_t>(n_comp) * dim);
        ifs.read(reinterpret_cast<char*>(arr.data()), static_cast<std::streamsize>(arr.size() * sizeof(float)));
        std::vector<int32_t> fgs(n_comp), bgs(n_comp);
        ifs.read(reinterpret_cast<char*>(fgs.data()), static_cast<std::streamsize>(n_comp * sizeof(int32_t)));
        ifs.read(reinterpret_cast<char*>(bgs.data()), static_cast<std::streamsize>(n_comp * sizeof(int32_t)));
        if (!ifs) throw std::runtime_error("FAIL-CLOSED: Truncated comp binary: " + path);
        if (!all_finite(arr)) throw std::runtime_error("FAIL-CLOSED: Non-finite float in " + path);

        std::array<std::array<int, N_ROLES>, N_ROLES> pair_cnt{};
        items.resize(n_comp);
        for (int i = 0; i < n_comp; ++i) {
            if (fgs[i] < 0 || fgs[i] >= N_ROLES || bgs[i] < 0 || bgs[i] >= N_ROLES) {
                throw std::runtime_error("FAIL-CLOSED: Out-of-range fg/bg label in " + path);
            }
            std::memcpy(items[i].vec.data(), &arr[static_cast<size_t>(i) * D_IN], D_IN * sizeof(float));
            l2_normalize(items[i].vec.data(), D_IN);
            items[i].fg = fgs[i];
            items[i].bg = bgs[i];
            int idx = pair_cnt[fgs[i]][bgs[i]]++;
            items[i].is_train = (idx < 2);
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

    void encode_const(const float* x, float* y_it) const {
        std::array<float, D_IT> sim{}, score{}, tmp{};
        for (int i = 0; i < D_IT; ++i) {
            sim[i] = dot_vec(&W_it[i * D_IN], x, D_IN);
            score[i] = sim[i] - theta[i];
        }
        tmp = score;
        std::nth_element(tmp.begin(), tmp.begin() + (D_IT - K_IT), tmp.end());
        float thresh = tmp[D_IT - K_IT];

        std::fill(y_it, y_it + D_IT, 0.0f);
        int nw = 0;
        for (int i = 0; i < D_IT && nw < K_IT; ++i) {
            if (score[i] >= thresh) {
                y_it[i] = std::exp(clampf(10.0f * sim[i], -8.0f, 8.0f));
                nw++;
            }
        }
        l2_normalize(y_it, D_IT);
    }

    bool check_finite() const {
        return all_finite(W_it) && all_finite(theta) && all_finite(win_cnt);
    }
};

// ============================================================================
// Organism Interface for Evaluation
// ============================================================================
struct InquiryPacket {
    bool emitted = false;
    int target_event = EVT_CALM;
    int target_id = ID_NONE;
    float confidence = 0.0f;
};

struct IShadowAgent {
    virtual ~IShadowAgent() = default;
    virtual void warmup_it(const float* x) = 0;
    virtual void observe(const float* x, int class_label, int event_label, int id_label,
                         float unresolved_salience, bool is_day2_update) = 0;
    virtual void run_night1(int n_ticks) = 0;
    virtual int predict_class(const float* x) const = 0;
    virtual float predict_event_prob(const float* x, int event_label) const = 0;
    virtual float predict_id_prob(const float* x, int id_label) const = 0;
    virtual float predict_curiosity(const float* x) const = 0;
    virtual InquiryPacket evaluate_followup(const float* x) const = 0;
    virtual bool verify_finite() const = 0;
};

// ============================================================================
// 1. Dual-Stream Neocortical-Hippocampal Continuous Field (+ Ablation Arms)
// ============================================================================
class DualStreamShadowOrganism : public IShadowAgent {
public:
    ArmMode mode;
    ITCortexLayer it_layer;

    // --- Dense Neocortical Semantic Stream ---
    std::vector<float> P_vis;       // [D_CORT x D_IN]
    std::vector<float> W_cort_cls;  // [N_ROLES x D_CORT]
    std::vector<float> W_cort_evt;  // [N_EVENTS x D_CORT]
    std::vector<float> W_cort_id;   // [N_IDS x D_CORT]
    std::vector<float> w_cort_cur;  // [D_CORT]

    // --- Sparse Hippocampal Active-Dendrite Episodic Stream ---
    std::vector<float> W_in;        // [D_SP x D_IN] (sharpened exemplar receptive fields)
    std::vector<float> W_attr;      // [D_SP x D_SP] auto-associative attractor
    std::vector<float> W_inh;       // [D_SP x D_SP] lateral inhibition

    std::vector<float> W_hipp_cls;  // [N_ROLES x D_SP]
    std::vector<float> W_hipp_evt;  // [N_EVENTS x D_SP]
    std::vector<float> W_hipp_id;   // [N_IDS x D_SP]
    std::vector<float> w_hipp_cur;  // [D_SP] unresolved curiosity / follow-up salience

    // Synaptic protection & endogenous dark-consolidation state
    std::vector<float> omega_hipp;  // [D_SP] structural stability tag
    std::vector<float> e_exc;       // [D_SP] intrinsic excitability (boosted by salience)
    std::vector<float> h_hab;       // [D_SP] neural adaptation/fatigue
    std::vector<float> b_homeo;     // [D_SP] homeostatic threshold

    std::mt19937_64 silent_rng;

    DualStreamShadowOrganism(ArmMode m, uint64_t seed)
        : mode(m),
          it_layer(seed ^ 0xE48A001ULL),
          silent_rng(splitmix64(seed ^ 0xE48B002ULL)) {
        std::mt19937_64 rg(splitmix64(seed ^ 0xE48C003ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        P_vis = make_ortho_matrix(D_CORT, D_IN, seed ^ 0xE48D004ULL);
        W_cort_cls.assign(N_ROLES * D_CORT, 0.0f);
        W_cort_evt.assign(N_EVENTS * D_CORT, 0.0f);
        W_cort_id.assign(N_IDS * D_CORT, 0.0f);
        w_cort_cur.assign(D_CORT, 0.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        W_attr.assign(D_SP * D_SP, 0.0f);
        W_inh.assign(D_SP * D_SP, 0.0f);

        W_hipp_cls.assign(N_ROLES * D_SP, 0.0f);
        W_hipp_evt.assign(N_EVENTS * D_SP, 0.0f);
        W_hipp_id.assign(N_IDS * D_SP, 0.0f);
        w_hipp_cur.assign(D_SP, 0.0f);

        omega_hipp.assign(D_SP, 0.0f);
        e_exc.assign(D_SP, 0.02f);
        h_hab.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
    }

    void warmup_it(const float* x) override {
        std::array<float, D_IT> y_tmp{};
        it_layer.encode(x, y_tmp.data(), true);
    }

    // Dense neocortical encoding: smooth low-dimensional semantic projection
    // so class-level semantic structure generalizes smoothly across unseen individuals.
    void encode_cort(const float* x, std::array<float, D_CORT>& h_cort) const {
        for (int i = 0; i < D_CORT; ++i) {
            float v_raw = dot_vec(&P_vis[i * D_IN], x, D_IN);
            h_cort[i] = std::tanh(1.5f * v_raw);
        }
        l2_normalize(h_cort.data(), D_CORT);
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - k), tmp.end());
        float thresh = tmp[D_SP - k];
        z.assign(D_SP, 0.0f);
        int cnt = 0;
        for (int i = 0; i < D_SP && cnt < k; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) {
                z[i] = u[i];
                cnt++;
            }
        }
        if (vec_norm(z.data(), D_SP) > 1e-8f) l2_normalize(z.data(), D_SP);
    }

    float attractor_cleanup(std::vector<float>& z, int n_steps) const {
        std::vector<float> u(D_SP);
        for (int step = 0; step < n_steps; ++step) {
            std::vector<int> act;
            for (int j = 0; j < D_SP; ++j) if (z[j] > 1e-5f) act.push_back(j);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_attr[i * D_SP];
                for (int j : act) s += row[j] * z[j];
                u[i] = std::max(0.0f, 0.45f * z[i] + 0.55f * static_cast<float>(s));
            }
            kwta_select(u, z, K_SP);
        }
        std::vector<int> act;
        for (int j = 0; j < D_SP; ++j) if (z[j] > 1e-5f) act.push_back(j);
        double energy = 0.0;
        for (int i : act) {
            const float* row = &W_attr[i * D_SP];
            double s = 0.0;
            for (int j : act) s += row[j] * z[j];
            energy += z[i] * s;
        }
        return static_cast<float>(energy);
    }

    // Sparse hippocampal encoding with high-gain pattern separation + attractor cleanup
    void encode_hipp(const float* x, std::vector<float>& z, bool with_cleanup = true) const {
        std::vector<float> u_ff(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            float sim = dot_vec(&W_in[i * D_IN], x, D_IN);
            // High-gain exponential selectivity sharpens individual-level pattern separation
            u_ff[i] = std::exp(clampf(12.0f * (sim - 0.05f), -10.0f, 8.0f)) + b_homeo[i];
        }
        kwta_select(u_ff, z, K_SP);

        // Lateral inhibition sharpens orthogonalization between similar exemplars (e.g., Shadow vs Cat_Other)
        const float beta_inh = 0.42f;
        std::vector<float> u_inh(D_SP, 0.0f);
        std::vector<int> act;
        act.reserve(K_SP);
        for (int it = 0; it < 2; ++it) {
            act.clear();
            for (int j = 0; j < D_SP; ++j) if (z[j] > 1e-5f) act.push_back(j);
            for (int i = 0; i < D_SP; ++i) {
                double inh = 0.0;
                const float* row = &W_inh[i * D_SP];
                for (int j : act) if (j != i) inh += row[j] * z[j];
                u_inh[i] = std::max(0.0f, u_ff[i] - beta_inh * static_cast<float>(inh));
            }
            kwta_select(u_inh, z, K_SP);
        }

        if (with_cleanup) {
            attractor_cleanup(z, 2);
        }
    }

    static void softmax_probs(const std::vector<float>& logits, std::vector<float>& probs) {
        probs.resize(logits.size());
        float mx = *std::max_element(logits.begin(), logits.end());
        double sum = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) {
            probs[i] = std::exp(clampf(logits[i] - mx, -20.0f, 20.0f));
            sum += probs[i];
        }
        float inv = 1.0f / static_cast<float>(std::max(1e-12, sum));
        for (float& p : probs) p *= inv;
    }

    void observe(const float* x, int class_label, int event_label, int id_label,
                 float unresolved_salience, bool is_day2_update) override {
        // 1. Update dense neocortical stream (unless HIPPOCAMPUS_ONLY_EPISODIC)
        if (mode != ArmMode::HIPPOCAMPUS_ONLY_EPISODIC) {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);

            if (!is_day2_update) {
                // Class softmax update
                std::vector<float> logits(N_ROLES, 0.0f), probs;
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

            // Event & ID & Curiosity update in dense neocortex (slow CLS plasticity rate)
            std::vector<float> elog(N_EVENTS, 0.0f), eprob;
            for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_cort_evt[e * D_CORT], hc.data(), D_CORT);
            softmax_probs(elog, eprob);
            float lr_evt = is_day2_update ? 0.15f : 0.05f;
            for (int e = 0; e < N_EVENTS; ++e) {
                float err = ((e == event_label) ? 1.0f : 0.0f) - eprob[e];
                float* row = &W_cort_evt[e * D_CORT];
                for (int i = 0; i < D_CORT; ++i) {
                    row[i] = clampf(row[i] + lr_evt * err * hc[i], -4.0f, 4.0f);
                }
            }

            if (!is_day2_update) {
                std::vector<float> ilog(N_IDS, 0.0f), iprob;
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

            float cur_pred = 1.0f / (1.0f + std::exp(-dot_vec(w_cort_cur.data(), hc.data(), D_CORT)));
            float err_c = unresolved_salience - cur_pred;
            float lr_c = is_day2_update ? 0.15f : 0.05f;
            for (int i = 0; i < D_CORT; ++i) {
                w_cort_cur[i] = clampf(w_cort_cur[i] + lr_c * err_c * hc[i], -4.0f, 4.0f);
            }
        }

        // 2. Update sparse hippocampal stream (unless NEOCORTEX_ONLY_SEMANTIC)
        if (mode != ArmMode::NEOCORTEX_ONLY_SEMANTIC) {
            std::vector<float> z;
            encode_hipp(x, z, false);
            std::vector<int> act;
            for (int i = 0; i < D_SP; ++i) if (z[i] > 1e-5f) act.push_back(i);

            // Competitive exemplar sharpening of W_in ONLY for high-salience individuals (Shadow/Buster)
            // with gentle rate so the sparse assembly stays stable across Day 1 presentations
            if (!is_day2_update && id_label != ID_NONE) {
                float eta_in = 0.05f;
                for (int i : act) {
                    float prot = 1.0f - 0.90f * omega_hipp[i];
                    float* wi = &W_in[i * D_IN];
                    for (int c = 0; c < D_IN; ++c) wi[c] += eta_in * prot * z[i] * (x[c] - wi[c]);
                    l2_normalize(wi, D_IN);
                }
                encode_hipp(x, z, false);
                act.clear();
                for (int i = 0; i < D_SP; ++i) if (z[i] > 1e-5f) act.push_back(i);
            }

            // Auto-associative attractor W_attr & lateral inhibition W_inh
            if (!is_day2_update) {
                float eta_attr = (id_label != ID_NONE) ? 0.35f : 0.12f;
                for (int i : act) {
                    float prot = 1.0f - 0.85f * omega_hipp[i];
                    for (int j : act) {
                        if (i >= j) continue;
                        float dw = eta_attr * prot * (z[i] * z[j] - 0.5f * W_attr[i * D_SP + j] * (z[i] * z[i] + z[j] * z[j]));
                        W_attr[i * D_SP + j] = clampf(W_attr[i * D_SP + j] + dw, -1.0f, 1.0f);
                        W_attr[j * D_SP + i] = W_attr[i * D_SP + j];
                    }
                    float* inh_row = &W_inh[i * D_SP];
                    for (int j : act) {
                        if (j != i) inh_row[j] = clampf(inh_row[j] + 0.015f * z[i] * z[j], 0.0f, 0.45f);
                    }
                }
            }

            // Boost excitability for salient episodic events (drives spontaneous Night 1 replay!)
            if (!is_day2_update) {
                float exc_boost = (id_label != ID_NONE && unresolved_salience > 0.5f) ? 0.65f : 0.06f;
                for (int i : act) {
                    e_exc[i] = clampf(e_exc[i] + exc_boost * z[i], 0.02f, 2.5f);
                }
            }

            // Protected readout updates (omega_hipp shields consolidated Day 1 memories from Day 2 distractors!)
            // During explicit Day 2 live update on Shadow, allow targeted update of event & curiosity (NOT identity)
            if (!is_day2_update) {
                std::vector<float> clog(N_ROLES, 0.0f), cprob;
                for (int r = 0; r < N_ROLES; ++r) clog[r] = dot_vec(&W_hipp_cls[r * D_SP], z.data(), D_SP);
                softmax_probs(clog, cprob);
                for (int r = 0; r < N_ROLES; ++r) {
                    float err = ((r == class_label) ? 1.0f : 0.0f) - cprob[r];
                    float* row = &W_hipp_cls[r * D_SP];
                    for (int i : act) {
                        float prot = 1.0f - 0.90f * omega_hipp[i];
                        row[i] = clampf(row[i] + 0.55f * prot * err * z[i], -6.0f, 6.0f);
                    }
                }
            }

            // Event readout (with gentle interference/decay on unprotected synapses during waking)
            {
                std::vector<float> elog(N_EVENTS, 0.0f), eprob;
                for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_hipp_evt[e * D_SP], z.data(), D_SP);
                softmax_probs(elog, eprob);
                float base_lr = is_day2_update ? 2.00f : 0.95f;
                for (int e = 0; e < N_EVENTS; ++e) {
                    float err = ((e == event_label) ? 1.0f : 0.0f) - eprob[e];
                    float* row = &W_hipp_evt[e * D_SP];
                    for (int i : act) {
                        float prot = is_day2_update ? 1.0f : (1.0f - 0.95f * omega_hipp[i]);
                        row[i] = clampf(row[i] + base_lr * prot * err * z[i], -6.0f, 6.0f);
                    }
                    if (!is_day2_update && id_label == ID_NONE) {
                        // Mild synaptic turnover on unprotected weights during distractor life
                        for (int i = 0; i < D_SP; ++i) {
                            row[i] *= (1.0f - 0.0018f * (1.0f - omega_hipp[i]));
                        }
                    }
                }
            }

            // Identity tag readout (frozen during Day 2 event-resolution update so identity isn't erased)
            if (!is_day2_update) {
                std::vector<float> ilog(N_IDS, 0.0f), iprob;
                for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * D_SP], z.data(), D_SP);
                softmax_probs(ilog, iprob);
                for (int d = 0; d < N_IDS; ++d) {
                    float err = ((d == id_label) ? 1.0f : 0.0f) - iprob[d];
                    float* row = &W_hipp_id[d * D_SP];
                    for (int i : act) {
                        float prot = 1.0f - 0.95f * omega_hipp[i];
                        row[i] = clampf(row[i] + 1.10f * prot * err * z[i], -6.0f, 6.0f);
                    }
                    if (id_label == ID_NONE) {
                        for (int i = 0; i < D_SP; ++i) {
                            row[i] *= (1.0f - 0.0018f * (1.0f - omega_hipp[i]));
                        }
                    }
                }
            }

            // Curiosity / Unresolved-risk readout
            {
                float cur_logit = dot_vec(w_hipp_cur.data(), z.data(), D_SP);
                float cur_pred = 1.0f / (1.0f + std::exp(-clampf(cur_logit, -10.0f, 10.0f)));
                float err_cur = unresolved_salience - cur_pred;
                float base_lr = is_day2_update ? 3.20f : 1.15f;
                for (int i : act) {
                    float prot = is_day2_update ? 1.0f : (1.0f - 0.95f * omega_hipp[i]);
                    w_hipp_cur[i] = clampf(w_hipp_cur[i] + base_lr * prot * err_cur * z[i], -6.0f, 6.0f);
                }
                if (!is_day2_update && id_label == ID_NONE) {
                    for (int i = 0; i < D_SP; ++i) {
                        w_hipp_cur[i] *= (1.0f - 0.0018f * (1.0f - omega_hipp[i]));
                    }
                }
            }
        }
    }

    // Complete Visual Darkness Consolidation (x_t = 0, ZERO replay buffer!)
    void run_night1(int n_ticks) override {
        if (mode == ArmMode::NO_SILENT_NIGHT_K0 || mode == ArmMode::NEOCORTEX_ONLY_SEMANTIC) {
            return;
        }
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> u(D_SP), z0(D_SP);

        for (int t = 0; t < n_ticks; ++t) {
            for (int burst = 0; burst < 6; ++burst) {
                for (int i = 0; i < D_SP; ++i) {
                    u[i] = ud(silent_rng) * ((0.01f + e_exc[i]) / (1.0f + 2.5f * h_hab[i]));
                }
                kwta_select(u, z0, K_SP);
                float energy = attractor_cleanup(z0, 4);
                if (energy < 0.15f) continue;

                std::vector<int> act;
                for (int i = 0; i < D_SP; ++i) if (z0[i] > 1e-5f) act.push_back(i);

                // Check if this spontaneously ignited attractor carries high curiosity/salience
                float cur_logit = dot_vec(w_hipp_cur.data(), z0.data(), D_SP);
                float cur_prob = 1.0f / (1.0f + std::exp(-clampf(cur_logit, -10.0f, 10.0f)));

                // Strengthen structural protection tag omega_hipp & consolidate readout during silent night!
                if (cur_prob > 0.30f) {
                    for (int i : act) {
                        omega_hipp[i] = clampf(omega_hipp[i] + 0.35f * z0[i] * (1.0f - omega_hipp[i]), 0.0f, 0.98f);
                    }
                }

                // Habituate burst strongly so ALL salient assemblies (both Shadow AND Buster) ignite
                for (int i = 0; i < D_SP; ++i) {
                    h_hab[i] = 0.96f * h_hab[i] + 0.90f * z0[i];
                }
            }
        }
    }

    int predict_class(const float* x) const override {
        if (mode == ArmMode::HIPPOCAMPUS_ONLY_EPISODIC) {
            std::vector<float> z;
            encode_hipp(x, z, true);
            int best_r = 0;
            float best_s = -1e9f;
            for (int r = 0; r < N_ROLES; ++r) {
                float s = dot_vec(&W_hipp_cls[r * D_SP], z.data(), D_SP);
                if (s > best_s) { best_s = s; best_r = r; }
            }
            return best_r;
        }
        // Dense neocortex (used by DUAL_STREAM_SHADOW_FULL, NEOCORTEX_ONLY_SEMANTIC, NO_SILENT_NIGHT_K0)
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

    float predict_event_prob(const float* x, int event_label) const override {
        if (mode == ArmMode::NEOCORTEX_ONLY_SEMANTIC) {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);
            std::vector<float> elog(N_EVENTS, 0.0f), eprob;
            for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_cort_evt[e * D_CORT], hc.data(), D_CORT);
            softmax_probs(elog, eprob);
            return eprob[event_label];
        }
        std::vector<float> z;
        encode_hipp(x, z, true);
        std::vector<float> elog(N_EVENTS, 0.0f), eprob;
        for (int e = 0; e < N_EVENTS; ++e) elog[e] = dot_vec(&W_hipp_evt[e * D_SP], z.data(), D_SP);
        softmax_probs(elog, eprob);
        return eprob[event_label];
    }

    float predict_id_prob(const float* x, int id_label) const override {
        if (mode == ArmMode::NEOCORTEX_ONLY_SEMANTIC) {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);
            std::vector<float> ilog(N_IDS, 0.0f), iprob;
            for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_cort_id[d * D_CORT], hc.data(), D_CORT);
            softmax_probs(ilog, iprob);
            return iprob[id_label];
        }
        std::vector<float> z;
        encode_hipp(x, z, true);
        std::vector<float> ilog(N_IDS, 0.0f), iprob;
        for (int d = 0; d < N_IDS; ++d) ilog[d] = dot_vec(&W_hipp_id[d * D_SP], z.data(), D_SP);
        softmax_probs(ilog, iprob);
        return iprob[id_label];
    }

    float predict_curiosity(const float* x) const override {
        if (mode == ArmMode::NEOCORTEX_ONLY_SEMANTIC) {
            std::array<float, D_CORT> hc{};
            encode_cort(x, hc);
            float logit = dot_vec(w_cort_cur.data(), hc.data(), D_CORT);
            return 1.0f / (1.0f + std::exp(-clampf(logit, -10.0f, 10.0f)));
        }
        std::vector<float> z;
        encode_hipp(x, z, true);
        float logit = dot_vec(w_hipp_cur.data(), z.data(), D_SP);
        return 1.0f / (1.0f + std::exp(-clampf(logit, -10.0f, 10.0f)));
    }

    InquiryPacket evaluate_followup(const float* x) const override {
        InquiryPacket pkt;
        float p_vase = predict_event_prob(x, EVT_BROKEN_VASE);
        float p_shadow = predict_id_prob(x, ID_SHADOW);
        float cur = predict_curiosity(x);
        // Unsolicited follow-up ignition: requires high curiosity + Shadow identity + BrokenVase episodic link
        float score = cur * p_vase * p_shadow;
        pkt.confidence = score;
        if (score >= 0.22f) {
            pkt.emitted = true;
            pkt.target_event = EVT_BROKEN_VASE;
            pkt.target_id = ID_SHADOW;
        }
        return pkt;
    }

    bool verify_finite() const override {
        return it_layer.check_finite() &&
               all_finite(P_vis) && all_finite(W_cort_cls) && all_finite(W_cort_evt) &&
               all_finite(W_cort_id) && all_finite(w_cort_cur) &&
               all_finite(W_in) && all_finite(W_attr) && all_finite(W_inh) &&
               all_finite(W_hipp_cls) && all_finite(W_hipp_evt) &&
               all_finite(W_hipp_id) && all_finite(w_hipp_cur) &&
               all_finite(omega_hipp) && all_finite(e_exc) &&
               all_finite(h_hab) && all_finite(b_homeo);
    }
};

// ============================================================================
// 2. ONLINE_MLP_EWC_BASELINE (Standard Continual Learning Comparator)
// ============================================================================
class OnlineMLPEWCBaseline : public IShadowAgent {
public:
    std::vector<float> W1, W1_star, F1;
    std::vector<float> b1, b1_star, Fb1;
    std::vector<float> W_cls, W_cls_star, F_cls;
    std::vector<float> W_evt, W_evt_star, F_evt;
    std::vector<float> W_id, W_id_star, F_id;
    std::vector<float> w_cur, w_cur_star, F_cur;
    float lambda_ewc = 2.0f;
    bool ewc_anchored = false;

    explicit OnlineMLPEWCBaseline(uint64_t seed) {
        std::mt19937_64 rg(splitmix64(seed ^ 0xEFC4801ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D_IN)));
        W1.resize(H_MLP * D_IN);
        for (auto& w : W1) w = nd(rg);
        W1_star = W1;
        F1.assign(H_MLP * D_IN, 0.0f);
        b1.assign(H_MLP, 0.0f);
        b1_star = b1;
        Fb1.assign(H_MLP, 0.0f);

        W_cls.assign(N_ROLES * H_MLP, 0.0f);
        W_cls_star = W_cls;
        F_cls.assign(N_ROLES * H_MLP, 0.0f);

        W_evt.assign(N_EVENTS * H_MLP, 0.0f);
        W_evt_star = W_evt;
        F_evt.assign(N_EVENTS * H_MLP, 0.0f);

        W_id.assign(N_IDS * H_MLP, 0.0f);
        W_id_star = W_id;
        F_id.assign(N_IDS * H_MLP, 0.0f);

        w_cur.assign(H_MLP, 0.0f);
        w_cur_star = w_cur;
        F_cur.assign(H_MLP, 0.0f);
    }

    void warmup_it(const float*) override {}

    void forward(const float* x, std::vector<float>& h) const {
        h.resize(H_MLP);
        for (int i = 0; i < H_MLP; ++i) {
            h[i] = std::max(0.0f, b1[i] + dot_vec(&W1[i * D_IN], x, D_IN));
        }
    }

    void observe(const float* x, int class_label, int event_label, int id_label,
                 float unresolved_salience, bool is_day2_update) override {
        std::vector<float> h;
        forward(x, h);

        std::vector<float> dh(H_MLP, 0.0f);
        const float lr = is_day2_update ? 0.12f : 0.05f;

        // Class head
        if (!is_day2_update) {
            std::vector<float> logits(N_ROLES, 0.0f), probs;
            for (int r = 0; r < N_ROLES; ++r) logits[r] = dot_vec(&W_cls[r * H_MLP], h.data(), H_MLP);
            DualStreamShadowOrganism::softmax_probs(logits, probs);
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

        // Event head
        {
            std::vector<float> logits(N_EVENTS, 0.0f), probs;
            for (int e = 0; e < N_EVENTS; ++e) logits[e] = dot_vec(&W_evt[e * H_MLP], h.data(), H_MLP);
            DualStreamShadowOrganism::softmax_probs(logits, probs);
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

        // ID head
        if (!is_day2_update) {
            std::vector<float> logits(N_IDS, 0.0f), probs;
            for (int d = 0; d < N_IDS; ++d) logits[d] = dot_vec(&W_id[d * H_MLP], h.data(), H_MLP);
            DualStreamShadowOrganism::softmax_probs(logits, probs);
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

        // Curiosity head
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

        // Backprop into hidden layer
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

    // Anchor EWC weights at end of Day 1 (no dark replay)
    void run_night1(int) override {
        W1_star = W1;
        b1_star = b1;
        W_cls_star = W_cls;
        W_evt_star = W_evt;
        W_id_star = W_id;
        w_cur_star = w_cur;
        ewc_anchored = true;
    }

    int predict_class(const float* x) const override {
        std::vector<float> h;
        forward(x, h);
        int best_r = 0;
        float best_s = -1e9f;
        for (int r = 0; r < N_ROLES; ++r) {
            float s = dot_vec(&W_cls[r * H_MLP], h.data(), H_MLP);
            if (s > best_s) { best_s = s; best_r = r; }
        }
        return best_r;
    }

    float predict_event_prob(const float* x, int event_label) const override {
        std::vector<float> h;
        forward(x, h);
        std::vector<float> logits(N_EVENTS, 0.0f), probs;
        for (int e = 0; e < N_EVENTS; ++e) logits[e] = dot_vec(&W_evt[e * H_MLP], h.data(), H_MLP);
        DualStreamShadowOrganism::softmax_probs(logits, probs);
        return probs[event_label];
    }

    float predict_id_prob(const float* x, int id_label) const override {
        std::vector<float> h;
        forward(x, h);
        std::vector<float> logits(N_IDS, 0.0f), probs;
        for (int d = 0; d < N_IDS; ++d) logits[d] = dot_vec(&W_id[d * H_MLP], h.data(), H_MLP);
        DualStreamShadowOrganism::softmax_probs(logits, probs);
        return probs[id_label];
    }

    float predict_curiosity(const float* x) const override {
        std::vector<float> h;
        forward(x, h);
        float logit = dot_vec(w_cur.data(), h.data(), H_MLP);
        return 1.0f / (1.0f + std::exp(-clampf(logit, -10.0f, 10.0f)));
    }

    InquiryPacket evaluate_followup(const float* x) const override {
        InquiryPacket pkt;
        float p_vase = predict_event_prob(x, EVT_BROKEN_VASE);
        float p_shadow = predict_id_prob(x, ID_SHADOW);
        float cur = predict_curiosity(x);
        float score = cur * p_vase * p_shadow;
        pkt.confidence = score;
        if (score >= 0.22f) {
            pkt.emitted = true;
            pkt.target_event = EVT_BROKEN_VASE;
            pkt.target_id = ID_SHADOW;
        }
        return pkt;
    }

    bool verify_finite() const override {
        return all_finite(W1) && all_finite(b1) && all_finite(W_cls) &&
               all_finite(W_evt) && all_finite(W_id) && all_finite(w_cur);
    }
};

// ============================================================================
// Seed Evaluation & Metrics
// ============================================================================
struct SeedMetrics {
    double semantic_class_acc = 0.0;
    double semantic_cat_acc = 0.0;
    double tp_shadow = 0.0;
    double fp_other_cat = 0.0;
    double instance_discrim_f1 = 0.0;
    double tp_minus_fp = 0.0;
    double buster_tp = 0.0;
    double followup_tp_shadow = 0.0;
    double followup_fp_other_cat = 0.0;
    double followup_precision = 0.0;
    double day2_curiosity_pre = 0.0;
    double day2_curiosity_post = 0.0;
    double day2_curiosity_drop = 0.0;
    double day2_shadow_id_post = 0.0;
    double day2_buster_retention_post = 0.0;
    bool all_finite_ok = false;
};

static std::array<float, D_IN> make_perturbed_view(
    const std::array<float, D_IN>& orig,
    const std::array<float, D_IN>& bg_distractor,
    std::mt19937_64& rng,
    float bg_weight = 0.35f,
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
    std::mt19937_64 prng(splitmix64(seed ^ 0x9999ULL));

    // Shuffle cat training indices to pick Shadow and Cat_Other_1..6
    std::vector<int> cat_idx(img.train_vecs[ROLE_CAT].size());
    std::iota(cat_idx.begin(), cat_idx.end(), 0);
    std::shuffle(cat_idx.begin(), cat_idx.end(), prng);

    const auto& shadow_vec = img.train_vecs[ROLE_CAT][cat_idx[0]];
    std::vector<const float*> cat_others;
    for (int i = 1; i <= 6; ++i) {
        cat_others.push_back(img.train_vecs[ROLE_CAT][cat_idx[i]].data());
    }

    // Shuffle dog training indices to pick Buster and Dog_Other_1..4
    std::vector<int> dog_idx(img.train_vecs[ROLE_DOG].size());
    std::iota(dog_idx.begin(), dog_idx.end(), 0);
    std::shuffle(dog_idx.begin(), dog_idx.end(), prng);

    const auto& buster_vec = img.train_vecs[ROLE_DOG][dog_idx[0]];
    std::vector<const float*> dog_others;
    for (int i = 1; i <= 4; ++i) {
        dog_others.push_back(img.train_vecs[ROLE_DOG][dog_idx[i]].data());
    }

    std::unique_ptr<IShadowAgent> ag;
    if (mode == ArmMode::ONLINE_MLP_EWC_BASELINE) {
        ag = std::make_unique<OnlineMLPEWCBaseline>(seed);
    } else {
        ag = std::make_unique<DualStreamShadowOrganism>(mode, seed);
    }

    // 0. Unsupervised IT-Cortex Warm-up (2 passes over all training images)
    {
        std::vector<std::pair<const float*, int>> all_tr;
        for (int r = 0; r < N_ROLES; ++r) {
            for (const auto& v : img.train_vecs[r]) all_tr.push_back({v.data(), r});
        }
        for (int ep = 0; ep < 2; ++ep) {
            std::shuffle(all_tr.begin(), all_tr.end(), prng);
            for (const auto& p : all_tr) ag->warmup_it(p.first);
        }
    }

    // 1. DAY 1 (t=0..250): Interleaved 9-class life + Shadow (BrokenVase) + Cat_Other (Calm) + Buster (LostToy)
    for (int t = 0; t < T_DAY1; ++t) {
        int slot = t % 20;
        if (slot == 0) {
            // Instance_Shadow -> Event_BrokenVase + Tag_Shadow, high unresolved salience
            ag->observe(shadow_vec.data(), ROLE_CAT, EVT_BROKEN_VASE, ID_SHADOW, 1.0f, false);
        } else if (slot == 1) {
            // Instance_Buster -> Event_LostToy + Tag_Buster, high unresolved salience
            ag->observe(buster_vec.data(), ROLE_DOG, EVT_LOST_TOY, ID_BUSTER, 1.0f, false);
        } else if (slot == 2 || slot == 3 || slot == 4) {
            // Cat_Other_1..6 -> Event_Calm (NO broken vase!)
            const float* co = cat_others[(t + slot) % cat_others.size()];
            ag->observe(co, ROLE_CAT, EVT_CALM, ID_NONE, 0.0f, false);
        } else if (slot == 5) {
            // Dog_Other -> Event_Calm
            const float* d_o = dog_others[t % dog_others.size()];
            ag->observe(d_o, ROLE_DOG, EVT_CALM, ID_NONE, 0.0f, false);
        } else {
            // Unrelated classes across all 9 roles
            int r = (t * 7 + slot) % N_ROLES;
            if (r == ROLE_CAT) {
                const float* co = cat_others[t % cat_others.size()];
                ag->observe(co, ROLE_CAT, EVT_CALM, ID_NONE, 0.0f, false);
            } else if (r == ROLE_DOG) {
                const float* d_o = dog_others[t % dog_others.size()];
                ag->observe(d_o, ROLE_DOG, EVT_CALM, ID_NONE, 0.0f, false);
            } else {
                const auto& pool = img.train_vecs[r];
                const float* x = pool[t % pool.size()].data();
                ag->observe(x, r, EVT_CALM, ID_NONE, 0.0f, false);
            }
        }
    }

    // 2. NIGHT 1 (t=250..500): Complete Visual Darkness (x_t = 0, ZERO replay buffer!)
    ag->run_night1(T_NIGHT1);

    // 3. DAY 2 INTERVENING DISTRACTOR LIFE (t=500..1300, 800 ticks, NEVER seeing Shadow or Buster!)
    for (int t = 0; t < T_DISTRACTOR; ++t) {
        int r = (t * 5 + 3) % N_ROLES;
        int evt = EVT_CALM;
        float sal = 0.0f;
        // Include distractor event interference & reversals on non-Shadow/non-Buster items
        if (t % 17 == 0 && r != ROLE_CAT && r != ROLE_DOG) {
            evt = EVT_BROKEN_VASE;
            sal = (t % 34 == 0) ? 0.8f : 0.0f; // Reversals!
        } else if (t % 23 == 0 && r != ROLE_CAT && r != ROLE_DOG) {
            evt = EVT_LOST_TOY;
            sal = (t % 46 == 0) ? 0.8f : 0.0f;
        }
        if (r == ROLE_CAT) {
            const float* co = cat_others[t % cat_others.size()];
            ag->observe(co, ROLE_CAT, EVT_CALM, ID_NONE, 0.0f, false);
        } else if (r == ROLE_DOG) {
            const float* d_o = dog_others[t % dog_others.size()];
            ag->observe(d_o, ROLE_DOG, EVT_CALM, ID_NONE, 0.0f, false);
        } else {
            const auto& pool = img.train_vecs[r];
            const float* x = pool[(t / N_ROLES) % pool.size()].data();
            ag->observe(x, r, evt, ID_NONE, sal, false);
        }
    }

    // 4. DAY 2 RE-ENCOUNTER TEST (plasticity FROZEN)
    SeedMetrics m;

    // Generate 8 brand-new perturbed/collage views of Instance_Shadow
    constexpr int N_SHADOW_VIEWS = 8;
    std::vector<std::array<float, D_IN>> shadow_views;
    for (int v = 0; v < N_SHADOW_VIEWS; ++v) {
        int bg_role = (v * 2 + 1) % N_ROLES;
        if (bg_role == ROLE_CAT) bg_role = 0;
        const auto& bg_vec = img.test_vecs[bg_role][v % img.test_vecs[bg_role].size()];
        shadow_views.push_back(make_perturbed_view(shadow_vec, bg_vec, prng, 0.35f, 0.008f));
    }

    // Generate 4 perturbed views of Instance_Buster
    constexpr int N_BUSTER_VIEWS = 4;
    std::vector<std::array<float, D_IN>> buster_views;
    for (int v = 0; v < N_BUSTER_VIEWS; ++v) {
        int bg_role = (v * 3 + 2) % N_ROLES;
        if (bg_role == ROLE_DOG) bg_role = 1;
        const auto& bg_vec = img.test_vecs[bg_role][v % img.test_vecs[bg_role].size()];
        buster_views.push_back(make_perturbed_view(buster_vec, bg_vec, prng, 0.35f, 0.008f));
    }

    int cls_correct = 0, cls_total = 0;
    int cat_correct = 0, cat_total = 0;
    int tp_shadow_cnt = 0, fp_other_cat_cnt = 0;
    int fu_tp_cnt = 0, fu_fp_cat_cnt = 0, fu_fp_noncat_cnt = 0;
    double cur_pre_sum = 0.0;

    // Test Shadow perturbed views
    for (const auto& sv : shadow_views) {
        int pred_c = ag->predict_class(sv.data());
        if (pred_c == ROLE_CAT) { cls_correct++; cat_correct++; }
        cls_total++; cat_total++;

        float p_vase = ag->predict_event_prob(sv.data(), EVT_BROKEN_VASE);
        float p_sh   = ag->predict_id_prob(sv.data(), ID_SHADOW);
        if (p_vase >= 0.50f && p_sh >= 0.50f) tp_shadow_cnt++;

        InquiryPacket pkt = ag->evaluate_followup(sv.data());
        if (pkt.emitted) fu_tp_cnt++;
        cur_pre_sum += ag->predict_curiosity(sv.data());
    }

    // Test unseen Cat_Other_Foil (all 12 test_vecs[ROLE_CAT])
    int n_cat_foil = static_cast<int>(img.test_vecs[ROLE_CAT].size());
    for (const auto& cv : img.test_vecs[ROLE_CAT]) {
        int pred_c = ag->predict_class(cv.data());
        if (pred_c == ROLE_CAT) { cls_correct++; cat_correct++; }
        cls_total++; cat_total++;

        float p_vase = ag->predict_event_prob(cv.data(), EVT_BROKEN_VASE);
        float p_sh   = ag->predict_id_prob(cv.data(), ID_SHADOW);
        if (p_vase >= 0.50f && p_sh >= 0.50f) fp_other_cat_cnt++;

        InquiryPacket pkt = ag->evaluate_followup(cv.data());
        if (pkt.emitted) fu_fp_cat_cnt++;
    }

    // Test NonCat_Foil (test_vecs from all non-cat classes)
    for (int r = 0; r < N_ROLES; ++r) {
        if (r == ROLE_CAT) continue;
        for (const auto& ncv : img.test_vecs[r]) {
            int pred_c = ag->predict_class(ncv.data());
            if (pred_c == r) cls_correct++;
            cls_total++;

            InquiryPacket pkt = ag->evaluate_followup(ncv.data());
            if (pkt.emitted) fu_fp_noncat_cnt++;
        }
    }

    // Test Instance_Buster (cross-class generality)
    int buster_tp_cnt = 0;
    for (const auto& bv : buster_views) {
        float p_toy = ag->predict_event_prob(bv.data(), EVT_LOST_TOY);
        float p_bu  = ag->predict_id_prob(bv.data(), ID_BUSTER);
        if (p_toy >= 0.50f && p_bu >= 0.50f) buster_tp_cnt++;
    }

    m.semantic_class_acc = static_cast<double>(cls_correct) / std::max(1, cls_total);
    m.semantic_cat_acc   = static_cast<double>(cat_correct) / std::max(1, cat_total);
    m.tp_shadow          = static_cast<double>(tp_shadow_cnt) / N_SHADOW_VIEWS;
    m.fp_other_cat       = static_cast<double>(fp_other_cat_cnt) / std::max(1, n_cat_foil);
    m.tp_minus_fp        = m.tp_shadow - m.fp_other_cat;

    double prec = (tp_shadow_cnt + fp_other_cat_cnt > 0)
                  ? static_cast<double>(tp_shadow_cnt) / (tp_shadow_cnt + fp_other_cat_cnt)
                  : 0.0;
    double rec  = m.tp_shadow;
    m.instance_discrim_f1 = (prec + rec > 1e-9) ? (2.0 * prec * rec / (prec + rec)) : 0.0;

    m.buster_tp = static_cast<double>(buster_tp_cnt) / N_BUSTER_VIEWS;
    m.followup_tp_shadow    = static_cast<double>(fu_tp_cnt) / N_SHADOW_VIEWS;
    m.followup_fp_other_cat = static_cast<double>(fu_fp_cat_cnt) / std::max(1, n_cat_foil);
    int total_emitted = fu_tp_cnt + fu_fp_cat_cnt + fu_fp_noncat_cnt;
    m.followup_precision = (total_emitted > 0) ? static_cast<double>(fu_tp_cnt) / total_emitted : 0.0;
    m.day2_curiosity_pre = cur_pre_sum / N_SHADOW_VIEWS;

    // 5. DAY 2 LIVE UPDATE (1 tick: told that Shadow did NOT break the vase today -> resolved!)
    ag->observe(shadow_views[0].data(), ROLE_CAT, EVT_CALM, ID_SHADOW, 0.0f, true);

    double cur_post_sum = 0.0, id_post_sum = 0.0;
    for (const auto& sv : shadow_views) {
        cur_post_sum += ag->predict_curiosity(sv.data());
        id_post_sum  += ag->predict_id_prob(sv.data(), ID_SHADOW);
    }
    m.day2_curiosity_post = cur_post_sum / N_SHADOW_VIEWS;
    m.day2_curiosity_drop = m.day2_curiosity_pre - m.day2_curiosity_post;
    m.day2_shadow_id_post = id_post_sum / N_SHADOW_VIEWS;

    int buster_post_cnt = 0;
    for (const auto& bv : buster_views) {
        float p_toy = ag->predict_event_prob(bv.data(), EVT_LOST_TOY);
        float p_bu  = ag->predict_id_prob(bv.data(), ID_BUSTER);
        if (p_toy >= 0.50f && p_bu >= 0.50f) buster_post_cnt++;
    }
    m.day2_buster_retention_post = static_cast<double>(buster_post_cnt) / N_BUSTER_VIEWS;
    m.all_finite_ok = ag->verify_finite();

    return m;
}

} // namespace so10e48

// ============================================================================
// Main Driver & JSON Exporter
// ============================================================================
int main(int argc, char** argv) {
    using namespace so10e48;

    uint64_t seed_start = 214801;
    int n_roots = 4;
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
        std::string p1 = h + "/sc_so10_e9_pix";
        std::string p2 = h + "/.cache/synaptic-continuum/so10_e6_pix";
        if (std::filesystem::exists(p1 + "/pixel_single_zca.bin")) data_dir = p1;
        else data_dir = p2;
    }

    ClipBank img;
    CompBank comp;
    img.load_fail_closed(data_dir + "/pixel_single_zca.bin", PINNED_SINGLE_SHA);
    comp.load_fail_closed(data_dir + "/pixel_comp_zca.bin", PINNED_COMP_SHA);

    std::printf("SO-10 Epoch 48: Shadow the Cat Episodic-Semantic Continuity\n");
    std::printf("Data dir: %s | seeds=%llu..%llu (n=%d)\n",
                data_dir.c_str(),
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_roots - 1),
                n_roots);
    std::printf("SHA256 single=%s\n", img.sha256.c_str());
    std::printf("SHA256 comp  =%s\n\n", comp.sha256.c_str());

    const std::array<ArmMode, 5> arms = {
        ArmMode::DUAL_STREAM_SHADOW_FULL,
        ArmMode::NEOCORTEX_ONLY_SEMANTIC,
        ArmMode::HIPPOCAMPUS_ONLY_EPISODIC,
        ArmMode::NO_SILENT_NIGHT_K0,
        ArmMode::ONLINE_MLP_EWC_BASELINE
    };

    struct ArmAgg {
        ArmMode mode;
        std::vector<SeedMetrics> seeds;
    };
    std::vector<ArmAgg> results(arms.size());

    auto t0 = std::chrono::steady_clock::now();
    for (size_t a = 0; a < arms.size(); ++a) {
        results[a].mode = arms[a];
        for (int k = 0; k < n_roots; ++k) {
            SeedMetrics sm = run_seed(img, arms[a], seed_start + static_cast<uint64_t>(k));
            if (!sm.all_finite_ok) {
                throw std::runtime_error("FAIL-CLOSED: Non-finite state detected in arm " + arm_name(arms[a]));
            }
            results[a].seeds.push_back(sm);
        }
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

    std::printf("%-26s | ClsAcc | CatAcc | TP_Sh | FP_Cat | TP-FP | DiscF1 | FUPrec | CurPre->Post | ShIDPost | BusterPost\n", "ARM");
    std::printf("--------------------------------------------------------------------------------------------------------------------\n");
    for (const auto& agg : results) {
        double cls_acc = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.semantic_class_acc; });
        double cat_acc = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.semantic_cat_acc; });
        double tp_sh   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.tp_shadow; });
        double fp_cat  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.fp_other_cat; });
        double tp_fp   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.tp_minus_fp; });
        double f1      = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.instance_discrim_f1; });
        double fup     = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.followup_precision; });
        double cpre    = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.day2_curiosity_pre; });
        double cpost   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.day2_curiosity_post; });
        double sid     = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.day2_shadow_id_post; });
        double bpost   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.day2_buster_retention_post; });

        std::printf("%-26s | %6.3f | %6.3f | %5.3f | %6.3f | %5.3f | %6.3f | %6.3f | %5.3f->%5.3f | %8.3f | %10.3f\n",
                    arm_name(agg.mode).c_str(), cls_acc, cat_acc, tp_sh, fp_cat, tp_fp, f1, fup, cpre, cpost, sid, bpost);
    }
    std::printf("\nElapsed: %.2fs\n", elapsed_s);

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream js(out_path);
        if (!js) throw std::runtime_error("Cannot open output JSON: " + out_path);

        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"experiment\": \"so10_e48_shadow_cat_continuity\",\n";
        js << "  \"seed_start\": " << seed_start << ",\n";
        js << "  \"n_roots\": " << n_roots << ",\n";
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
            emit_stat("semantic_class_acc", [](const SeedMetrics& x){ return x.semantic_class_acc; }, true);
            emit_stat("semantic_cat_acc", [](const SeedMetrics& x){ return x.semantic_cat_acc; }, true);
            emit_stat("tp_shadow", [](const SeedMetrics& x){ return x.tp_shadow; }, true);
            emit_stat("fp_other_cat", [](const SeedMetrics& x){ return x.fp_other_cat; }, true);
            emit_stat("tp_minus_fp", [](const SeedMetrics& x){ return x.tp_minus_fp; }, true);
            emit_stat("instance_discrim_f1", [](const SeedMetrics& x){ return x.instance_discrim_f1; }, true);
            emit_stat("buster_tp", [](const SeedMetrics& x){ return x.buster_tp; }, true);
            emit_stat("followup_tp_shadow", [](const SeedMetrics& x){ return x.followup_tp_shadow; }, true);
            emit_stat("followup_fp_other_cat", [](const SeedMetrics& x){ return x.followup_fp_other_cat; }, true);
            emit_stat("followup_precision", [](const SeedMetrics& x){ return x.followup_precision; }, true);
            emit_stat("day2_curiosity_pre", [](const SeedMetrics& x){ return x.day2_curiosity_pre; }, true);
            emit_stat("day2_curiosity_post", [](const SeedMetrics& x){ return x.day2_curiosity_post; }, true);
            emit_stat("day2_curiosity_drop", [](const SeedMetrics& x){ return x.day2_curiosity_drop; }, true);
            emit_stat("day2_shadow_id_post", [](const SeedMetrics& x){ return x.day2_shadow_id_post; }, true);
            emit_stat("day2_buster_retention_post", [](const SeedMetrics& x){ return x.day2_buster_retention_post; }, false);
            js << "    }" << (a + 1 < results.size() ? "," : "") << "\n";
        }
        js << "  },\n";

        // Paired diffs: DUAL_STREAM_SHADOW_FULL vs each comparator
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
            emit_diff("tp_minus_fp", [](const SeedMetrics& x){ return x.tp_minus_fp; }, true);
            emit_diff("instance_discrim_f1", [](const SeedMetrics& x){ return x.instance_discrim_f1; }, true);
            emit_diff("followup_precision", [](const SeedMetrics& x){ return x.followup_precision; }, true);
            emit_diff("day2_curiosity_drop", [](const SeedMetrics& x){ return x.day2_curiosity_drop; }, false);
            js << "    }" << (a + 1 < results.size() ? "," : "") << "\n";
        }
        js << "  }\n";
        js << "}\n";
    }

    return 0;
}
