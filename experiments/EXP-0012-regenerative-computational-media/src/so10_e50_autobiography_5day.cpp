// SO-10 Wave 15 — Epoch 50: 5-Day Autobiographical Continuity Scaling
// on Real 64x64 Pixel-Composed CIFAR-10 CLIP
//
// 12 Named Individuals Across 6 Species, Evolving Multi-Day Episodes (Day 3 Updates),
// Cross-Individual Relational Links (Day 2 Co-Experience W_lat), &
// Contrastive Silent-Night Sharpening (x_t = 0, ZERO replay buffer, 100% list-free!)
//
// Timeline (T = 3500 ticks total: 5 waking days + 4 silent nights):
//   - IT-Cortex Unsupervised Warm-up (2 passes, no labels)
//   - DAY 1 (t=0..500): 9 CIFAR-10 classes; 12 named individuals (2 per species across 6 species)
//     with distinct episodic events + unresolved salience; background same-species items -> EVT_CALM, ID_NONE.
//   - NIGHT 1 (t=500..750): 250 ticks of complete visual darkness (x_t = 0, ZERO replay buffer).
//   - DAY 2 (t=750..1250): Interleaved waking life + 4 bonded pairs co-experienced (W_lat association).
//   - NIGHT 2 (t=1250..1500): 250 ticks of complete visual darkness (x_t = 0).
//   - DAY 3 (t=1500..2000): Interleaved waking life + 4 of 12 individuals undergo episodic status update
//     (testing selective per-individual updating without corrupting the other 8 unchanged individuals!).
//   - NIGHT 3 (t=2000..2250): 250 ticks of complete visual darkness (x_t = 0).
//   - DAY 4 (t=2250..3000): 750 ticks of pure intervening distractor life & event reversals (ID_NONE only).
//   - NIGHT 4 (t=3000..3250): 250 ticks of complete visual darkness (x_t = 0).
//   - DAY 5 (t=3250..3500): 250 ticks of intervening distractor life, then Day 5 Evaluation (plasticity FROZEN):
//       1) SEMANTIC_CLASS_ACC (9-class recognition across all individuals & foils)
//       2) INDIVIDUAL_EPISODIC_F1 (TP_12 across 12 named individuals vs FP_STRANGER on 6-species foils -> DiscF1_12)
//       3) DAY3_UPDATE_ACC (4 updated individuals vs 8 unchanged individuals)
//       4) CROSS_INDIVIDUAL_ASSOCIATION_ACC (bonded partner co-activation above unbonded individuals)
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e50_autobiography_5day.cpp -o build/so10_e50_autobiography_5day
//
// Smoke:
//   ./build/so10_e50_autobiography_5day --seed-start 215001 --n-roots 2
// Holdout:
//   ./build/so10_e50_autobiography_5day --seed-start 115001 --n-roots 12 --out runs/so10_epoch_50_holdout/e50_autobiography_5day_gamian.json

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

namespace so10e50 {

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

// 5-day + 4-night timeline = 3500 ticks total
constexpr int T_DAY1   = 500;
constexpr int T_NIGHT1 = 250;
constexpr int T_DAY2   = 500;
constexpr int T_NIGHT2 = 250;
constexpr int T_DAY3   = 500;
constexpr int T_NIGHT3 = 250;
constexpr int T_DAY4   = 750;
constexpr int T_NIGHT4 = 250;
constexpr int T_DAY5   = 250;

constexpr int H_MLP = 128;

static const std::string PINNED_SINGLE_SHA = "40ebb7ae40cc41b713d3fe29afe0ff57b83201746b14effbb098c59171c0cebb";
static const std::string PINNED_COMP_SHA   = "68701f33b19bd050d3d3845e5b69bba443a8f4f02f76ac33b3914cc026f70f3e";

enum class ArmMode {
    AUTOBIO_DUAL_CONTRASTIVE = 0,
    AUTOBIO_DUAL_NO_CONTRAST = 1,
    AUTOBIO_NO_SILENT_NIGHTS = 2,
    AUTOBIO_NEOCORTEX_ONLY   = 3,
    ONLINE_MLP_EWC_5DAY      = 4
};

static std::string arm_name(ArmMode m) {
    switch (m) {
        case ArmMode::AUTOBIO_DUAL_CONTRASTIVE: return "AUTOBIO_DUAL_CONTRASTIVE";
        case ArmMode::AUTOBIO_DUAL_NO_CONTRAST: return "AUTOBIO_DUAL_NO_CONTRAST";
        case ArmMode::AUTOBIO_NO_SILENT_NIGHTS: return "AUTOBIO_NO_SILENT_NIGHTS";
        case ArmMode::AUTOBIO_NEOCORTEX_ONLY:   return "AUTOBIO_NEOCORTEX_ONLY";
        case ArmMode::ONLINE_MLP_EWC_5DAY:      return "ONLINE_MLP_EWC_5DAY";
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
    std::string sha256;
    void verify_fail_closed(const std::string& path, const std::string& expected_sha) {
        if (expected_sha.empty()) throw std::runtime_error("FAIL-CLOSED: Empty expected SHA-256 for " + path);
        sha256 = sha256_file_hex(path);
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open comp binary: " + path);
        if (sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch on " + path + " got=" + sha256 + " expected=" + expected_sha);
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
// Organism Interface for 5-Day Autobiographical Evaluation
// ============================================================================
struct IAutobioAgent {
    virtual ~IAutobioAgent() = default;
    virtual void warmup_it(const float* x) = 0;
    virtual void observe(const float* x, int class_label, int event_label, int id_label,
                         float unresolved_salience, bool is_day3_update) = 0;
    virtual void co_experience_pair(const float* x_a, const float* x_b) = 0;
    virtual void run_silent_night(int n_ticks) = 0;
    virtual int predict_class(const float* x) const = 0;
    virtual void predict_id_probs(const float* x, std::array<float, N_IDS>& probs) const = 0;
    virtual void predict_event_probs(const float* x, std::array<float, N_EVENTS>& probs) const = 0;
    virtual void predict_partner_id_probs(const float* x, std::array<float, N_IDS>& probs) const = 0;
    virtual bool verify_finite() const = 0;
};

// ============================================================================
// 1. Dual-Stream Neocortical-Hippocampal Continuous Field (+ Ablation Arms)
// ============================================================================
class DualStreamAutobioOrganism : public IAutobioAgent {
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

    // Synaptic protection & endogenous dark-consolidation state
    std::vector<float> omega_hipp;  // [D_SP] structural stability tag
    std::vector<float> e_exc;       // [D_SP] intrinsic excitability
    std::vector<float> h_hab;       // [D_SP] neural adaptation/fatigue
    std::vector<float> b_homeo;     // [D_SP] homeostatic threshold

    std::mt19937_64 silent_rng;

    DualStreamAutobioOrganism(ArmMode m, uint64_t seed)
        : mode(m),
          it_layer(seed ^ 0xE50A001ULL),
          silent_rng(splitmix64(seed ^ 0xE50B002ULL)) {
        std::mt19937_64 rg(splitmix64(seed ^ 0xE50C003ULL));
        std::normal_distribution<float> nd(0.0f, 1.0f);

        P_vis = make_ortho_matrix(D_CORT, D_IN, seed ^ 0xE50D004ULL);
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
        b_homeo.assign(D_SP, 0.0f);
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
        if (mode != ArmMode::AUTOBIO_NEOCORTEX_ONLY) {
            std::array<float, D_SP> z{};
            encode_hipp(x, z, false);
            std::array<int, K_SP> act{};
            int n_act = 0;
            for (int i = 0; i < D_SP && n_act < K_SP; ++i) {
                if (z[i] > 1e-5f) act[n_act++] = i;
            }

            // Competitive exemplar sharpening of W_in + dentate-gyrus homeostasis (b_homeo)
            // so two individuals of the same species separate onto distinct sparse assemblies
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

            // Auto-associative attractor W_attr & lateral inhibition W_inh
            if (!is_day3_update) {
                float eta_attr = (id_label != ID_NONE) ? 0.55f : 0.10f;
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    float prot = 1.0f - 0.85f * omega_hipp[i];
                    // Auto-associative attractor W_attr (do not inhibit neurons within the same active assembly)
                    for (int b = a + 1; b < n_act; ++b) {
                        int j = act[b];
                        size_t idx_ij = static_cast<size_t>(i) * D_SP + j;
                        float dw = eta_attr * prot * (z[i] * z[j] - 0.5f * W_attr[idx_ij] * (z[i] * z[i] + z[j] * z[j]));
                        W_attr[idx_ij] = clampf(W_attr[idx_ij] + dw, -1.0f, 1.0f);
                        W_attr[static_cast<size_t>(j) * D_SP + i] = W_attr[idx_ij];
                    }
                }
            }

            // Boost excitability for salient episodic events (drives spontaneous silent-night replay)
            if (!is_day3_update) {
                float exc_boost = (id_label != ID_NONE) ? 0.80f : 0.0f;
                for (int a = 0; a < n_act; ++a) {
                    int i = act[a];
                    e_exc[i] = clampf(e_exc[i] + exc_boost * z[i], 0.02f, 2.5f);
                }
            }

            // Event readout (Day 3 selective update uses high targeted plasticity on that individual's assembly)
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

            // Identity tag readout (frozen during Day 3 event-status update so identity isn't erased)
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

    // Day 2 Cross-Individual Co-Experience: Hebbian relational binding in W_lat (100% list-free!)
    void co_experience_pair(const float* x_a, const float* x_b) override {
        // Dense neocortical lateral update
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
        if (mode == ArmMode::AUTOBIO_NEOCORTEX_ONLY) return;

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

    // Complete Visual Darkness Consolidation (x_t = 0, ZERO replay buffer!)
    void run_silent_night(int n_ticks) override {
        if (mode == ArmMode::AUTOBIO_NO_SILENT_NIGHTS || mode == ArmMode::AUTOBIO_NEOCORTEX_ONLY) {
            return;
        }
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::array<float, D_SP> u{}, z0{};
        std::array<int, K_SP> act{};
        std::array<bool, D_SP> is_act{};
        std::array<float, D_IN> proto{};

        for (int t = 0; t < n_ticks; ++t) {
            for (int burst = 0; burst < 6; ++burst) {
                for (int i = 0; i < D_SP; ++i) {
                    u[i] = (0.35f + 0.65f * ud(silent_rng)) * ((0.01f + e_exc[i]) / (1.0f + 20.0f * h_hab[i]));
                }
                kwta_select(u, z0, K_SP);
                float energy = attractor_cleanup(z0, 4);
                if (energy < 0.06f) continue;

                int n_act = 0;
                is_act.fill(false);
                for (int i = 0; i < D_SP; ++i) {
                    if (z0[i] > 1e-5f) {
                        if (n_act < K_SP) act[n_act++] = i;
                        is_act[i] = true;
                    }
                }

                // Check salience/identity strength of spontaneously ignited attractor
                float cur_logit = dot_vec(w_hipp_cur.data(), z0.data(), D_SP);
                float cur_prob = 1.0f / (1.0f + std::exp(-clampf(cur_logit, -10.0f, 10.0f)));
                float id_none_logit = dot_vec(&W_hipp_id[ID_NONE * D_SP], z0.data(), D_SP);
                int d_win = ID_NONE;
                float max_named_logit = -1e9f;
                for (int d = 1; d < N_IDS; ++d) {
                    float l = dot_vec(&W_hipp_id[d * D_SP], z0.data(), D_SP);
                    if (l > max_named_logit) { max_named_logit = l; d_win = d; }
                }

                bool is_salient_episode = (cur_prob > 0.25f) || (max_named_logit > id_none_logit);
                if (is_salient_episode) {
                    for (int a = 0; a < n_act; ++a) {
                        int i = act[a];
                        omega_hipp[i] = clampf(omega_hipp[i] + 1.50f * z0[i] * (1.0f - omega_hipp[i]), 0.0f, 0.998f);
                    }

                    // CONTRASTIVE SILENT-NIGHT SHARPENING:
                    // When an individual's sparse assembly ignites in darkness (x_t=0),
                    // compute its internal W_in prototype and apply mild local anti-Hebbian
                    // contrast onto competing high-overlap non-winner neurons (j not in act)
                    // so unseen same-species stranger foils separate cleanly!
                    if (mode == ArmMode::AUTOBIO_DUAL_CONTRASTIVE && d_win != ID_NONE) {
                        proto.fill(0.0f);
                        for (int a = 0; a < n_act; ++a) {
                            int i = act[a];
                            const float* wi = &W_in[static_cast<size_t>(i) * D_IN];
                            for (int c = 0; c < D_IN; ++c) proto[c] += z0[i] * wi[c];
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

                // Strong burst habituation so ALL 12 salient assemblies ignite across the night
                for (int i = 0; i < D_SP; ++i) {
                    h_hab[i] = 0.992f * h_hab[i] + 3.00f * z0[i];
                }
            }
        }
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
        if (mode == ArmMode::AUTOBIO_NEOCORTEX_ONLY) {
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

    void predict_event_probs(const float* x, std::array<float, N_EVENTS>& probs) const override {
        if (mode == ArmMode::AUTOBIO_NEOCORTEX_ONLY) {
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
        if (mode == ArmMode::AUTOBIO_NEOCORTEX_ONLY) {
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
               all_finite(h_hab) && all_finite(b_homeo);
    }
};

// ============================================================================
// 2. ONLINE_MLP_EWC_5DAY (Standard Continual Learning Baseline)
// ============================================================================
class OnlineMLPEWC5Day : public IAutobioAgent {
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
            DualStreamAutobioOrganism::softmax_probs(logits, probs);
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
            DualStreamAutobioOrganism::softmax_probs(logits, probs);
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
            DualStreamAutobioOrganism::softmax_probs(logits, probs);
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

    // Anchor EWC weights at each silent night (no dark replay)
    void run_silent_night(int) override {
        W1_star = W1; b1_star = b1;
        W_cls_star = W_cls; W_evt_star = W_evt;
        W_id_star = W_id; W_lat_star = W_lat;
        w_cur_star = w_cur;
        ewc_anchored = true;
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
        DualStreamAutobioOrganism::softmax_probs(logits, probs);
    }

    void predict_event_probs(const float* x, std::array<float, N_EVENTS>& probs) const override {
        std::array<float, H_MLP> h{};
        forward(x, h);
        std::array<float, N_EVENTS> logits{};
        for (int e = 0; e < N_EVENTS; ++e) logits[e] = dot_vec(&W_evt[e * H_MLP], h.data(), H_MLP);
        DualStreamAutobioOrganism::softmax_probs(logits, probs);
    }

    void predict_partner_id_probs(const float* x, std::array<float, N_IDS>& probs) const override {
        std::array<float, H_MLP> h{}, hp{};
        forward(x, h);
        for (int i = 0; i < H_MLP; ++i) {
            hp[i] = std::max(0.0f, dot_vec(&W_lat[i * H_MLP], h.data(), H_MLP));
        }
        std::array<float, N_IDS> logits{};
        for (int d = 0; d < N_IDS; ++d) logits[d] = dot_vec(&W_id[d * H_MLP], hp.data(), H_MLP);
        DualStreamAutobioOrganism::softmax_probs(logits, probs);
    }

    bool verify_finite() const override {
        return all_finite(W1) && all_finite(b1) && all_finite(W_cls) &&
               all_finite(W_evt) && all_finite(W_id) && all_finite(W_lat) && all_finite(w_cur);
    }
};

// ============================================================================
// Seed Evaluation & Metrics
// ============================================================================
struct SeedMetrics {
    double semantic_class_acc = 0.0;
    double tp_12 = 0.0;
    double fp_stranger = 0.0;
    double tp_minus_fp = 0.0;
    double disc_f1_12 = 0.0;
    double day3_updated_acc = 0.0;
    double day3_unchanged_acc = 0.0;
    double day3_update_acc = 0.0;
    double cross_individual_assoc_acc = 0.0;
    bool all_finite_ok = false;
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

struct IndividualSpec {
    int id = 0;       // 1..12
    int role = 0;     // species CIFAR-10 role
    int day1_evt = 0; // initial Day 1 event
    int day5_evt = 0; // expected Day 5 event (updated on Day 3 if updated==true)
    bool updated_day3 = false;
    std::array<float, D_IN> vec{};
};

static SeedMetrics run_seed(const ClipBank& img, ArmMode mode, uint64_t seed) {
    std::mt19937_64 prng(splitmix64(seed ^ 0x5050ULL));

    // Setup 12 named individuals (2 per species across 6 species) + remaining train_vecs as same-species background
    std::array<IndividualSpec, N_NAMED_IDS> inds{};
    std::array<std::vector<const float*>, N_ROLES> bg_pools{};

    for (int r = 0; r < N_ROLES; ++r) {
        std::vector<int> idx(img.train_vecs[r].size());
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), prng);

        int sp_idx = -1;
        for (int s = 0; s < N_SPECIES; ++s) {
            if (SPECIES_ROLES[s] == r) { sp_idx = s; break; }
        }

        if (sp_idx >= 0) {
            // First 2 shuffled train_vecs are the 2 named individuals for this species
            for (int k = 0; k < 2; ++k) {
                int m = sp_idx * 2 + k;
                inds[m].id = m + 1; // 1..12
                inds[m].role = r;
                inds[m].day1_evt = 1 + (m % (N_EVENTS - 1)); // events 1..4
                inds[m].day5_evt = inds[m].day1_evt;
                inds[m].updated_day3 = false;
                inds[m].vec = img.train_vecs[r][idx[k]];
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

    // 4 bonded pairs co-experienced on Day 2 (indices into inds 0..11)
    const std::array<std::pair<int, int>, 4> bonded_pairs = {{
        {0, 2},   // species 0 ind 0 <-> species 1 ind 0 (e.g. Shadow <-> Buster)
        {4, 6},   // species 2 ind 0 <-> species 3 ind 0
        {8, 10},  // species 4 ind 0 <-> species 5 ind 0
        {1, 5}    // species 0 ind 1 <-> species 2 ind 1
    }};

    // 4 individuals undergo episodic status update on Day 3
    const std::array<int, 4> day3_update_inds = {0, 3, 6, 9};
    for (int idx_u : day3_update_inds) {
        inds[idx_u].updated_day3 = true;
        // Distinct new event on Day 3 (e.g. resolve to EVT_CALM or shift to another event)
        inds[idx_u].day5_evt = (inds[idx_u].day1_evt == EVT_BROKEN_VASE) ? EVT_CALM : ((inds[idx_u].day1_evt % (N_EVENTS - 1)) + 1);
        if (inds[idx_u].day5_evt == inds[idx_u].day1_evt) inds[idx_u].day5_evt = EVT_CALM;
    }

    std::unique_ptr<IAutobioAgent> ag;
    if (mode == ArmMode::ONLINE_MLP_EWC_5DAY) {
        ag = std::make_unique<OnlineMLPEWC5Day>(seed);
    } else {
        ag = std::make_unique<DualStreamAutobioOrganism>(mode, seed);
    }

    // 0. Unsupervised IT-Cortex Warm-up (2 passes)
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

    auto observe_bg = [&](int t, int evt, float sal) {
        int r = (t * 7 + 3) % N_ROLES;
        const auto& pool = bg_pools[r];
        const float* x = pool[t % pool.size()];
        ag->observe(x, r, evt, ID_NONE, sal, false);
    };

    // 1. DAY 1 (500 ticks): Interleaved 9-class life + all 12 named individuals + same-species background
    for (int t = 0; t < T_DAY1; ++t) {
        int slot = t % 24;
        if (slot < N_NAMED_IDS) {
            const auto& ind = inds[slot];
            ag->observe(ind.vec.data(), ind.role, ind.day1_evt, ind.id, 0.90f, false);
        } else {
            observe_bg(t, EVT_CALM, 0.0f);
        }
    }

    // 2. NIGHT 1 (250 ticks of x_t = 0)
    ag->run_silent_night(T_NIGHT1);

    // 3. DAY 2 (500 ticks): Interleaved waking life + 4 bonded pairs co-experienced
    for (int t = 0; t < T_DAY2; ++t) {
        if (t % 10 < 4) {
            const auto& pr = bonded_pairs[t % 4];
            ag->co_experience_pair(inds[pr.first].vec.data(), inds[pr.second].vec.data());
        } else {
            observe_bg(T_DAY1 + t, EVT_CALM, 0.0f);
        }
    }

    // 4. NIGHT 2 (250 ticks of x_t = 0)
    ag->run_silent_night(T_NIGHT2);

    // 5. DAY 3 (500 ticks): Interleaved waking life + 4 individuals undergo selective episodic status update
    for (int t = 0; t < T_DAY3; ++t) {
        if (t % 25 < 4) {
            int idx_u = day3_update_inds[t % 4];
            const auto& ind = inds[idx_u];
            float new_sal = (ind.day5_evt == EVT_CALM) ? 0.0f : 0.90f;
            ag->observe(ind.vec.data(), ind.role, ind.day5_evt, ind.id, new_sal, true);
        } else {
            observe_bg(T_DAY1 + T_DAY2 + t, EVT_CALM, 0.0f);
        }
    }

    // 6. NIGHT 3 (250 ticks of x_t = 0)
    ag->run_silent_night(T_NIGHT3);

    // 7. DAY 4 (750 ticks): Pure intervening distractor life & event reversals (ID_NONE only!)
    for (int t = 0; t < T_DAY4; ++t) {
        int r = (t * 5 + 3) % N_ROLES;
        int evt = EVT_CALM;
        float sal = 0.0f;
        bool is_species_role = false;
        for (int sr : SPECIES_ROLES) if (r == sr) is_species_role = true;
        if (!is_species_role && t % 17 == 0) {
            evt = 1 + (t % (N_EVENTS - 1));
            sal = (t % 34 == 0) ? 0.8f : 0.0f;
        }
        const auto& pool = bg_pools[r];
        const float* x = pool[(t / N_ROLES) % pool.size()];
        ag->observe(x, r, evt, ID_NONE, sal, false);
    }

    // 8. NIGHT 4 (250 ticks of x_t = 0)
    ag->run_silent_night(T_NIGHT4);

    // 9. DAY 5 (250 ticks): Final intervening distractor life before Day 5 evaluation
    for (int t = 0; t < T_DAY5; ++t) {
        observe_bg(T_DAY1 + T_DAY2 + T_DAY3 + T_DAY4 + t, EVT_CALM, 0.0f);
    }

    // ========================================================================
    // DAY 5 EVALUATION (plasticity FROZEN)
    // ========================================================================
    SeedMetrics m;

    int cls_correct = 0, cls_total = 0;
    int tp_12_cnt = 0, tp_12_tot = 0;
    int fp_stranger_cnt = 0, fp_stranger_tot = 0;
    int upd_correct = 0, upd_tot = 0;
    int unch_correct = 0, unch_tot = 0;

    constexpr int N_VIEWS_PER_IND = 4;
    std::array<std::vector<std::array<float, D_IN>>, N_NAMED_IDS> ind_views;

    for (int idx = 0; idx < N_NAMED_IDS; ++idx) {
        const auto& ind = inds[idx];
        for (int v = 0; v < N_VIEWS_PER_IND; ++v) {
            int bg_role = (ind.role + v + 1) % N_ROLES;
            if (bg_role == ind.role) bg_role = (bg_role + 1) % N_ROLES;
            const auto& bg_vec = img.test_vecs[bg_role][v % img.test_vecs[bg_role].size()];
            auto pv = make_perturbed_view(ind.vec, bg_vec, prng, 0.30f, 0.008f);
            ind_views[idx].push_back(pv);

            // 1) Semantic class accuracy
            if (ag->predict_class(pv.data()) == ind.role) cls_correct++;
            cls_total++;

            // 2) Individual episodic recall & Day 3 update accuracy
            std::array<float, N_IDS> id_probs{};
            std::array<float, N_EVENTS> evt_probs{};
            ag->predict_id_probs(pv.data(), id_probs);
            ag->predict_event_probs(pv.data(), evt_probs);

            int best_id = static_cast<int>(std::max_element(id_probs.begin(), id_probs.end()) - id_probs.begin());
            int best_evt = static_cast<int>(std::max_element(evt_probs.begin(), evt_probs.end()) - evt_probs.begin());

            bool id_ok = (best_id == ind.id && id_probs[ind.id] >= 0.30f);
            bool evt_ok = (best_evt == ind.day5_evt);

            if (id_ok && evt_ok) tp_12_cnt++;
            tp_12_tot++;

            if (ind.updated_day3) {
                if (id_ok && evt_ok) upd_correct++;
                upd_tot++;
            } else {
                if (id_ok && evt_ok) unch_correct++;
                unch_tot++;
            }
        }
    }

    // Evaluate 6 unseen same-species stranger foils (6 test_vecs per species = 36 foils) + non-species class accuracy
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
                if (best_id != ID_NONE && id_probs[best_id] >= 0.30f) {
                    fp_stranger_cnt++;
                }
                fp_stranger_tot++;
            }
        }
    }

    // 4) Cross-individual association accuracy on the 4 bonded pairs (both directions A->B and B->A)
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

                // Find highest-probability named individual excluding cue_id itself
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

    m.semantic_class_acc = static_cast<double>(cls_correct) / std::max(1, cls_total);
    m.tp_12 = static_cast<double>(tp_12_cnt) / std::max(1, tp_12_tot);
    m.fp_stranger = static_cast<double>(fp_stranger_cnt) / std::max(1, fp_stranger_tot);
    m.tp_minus_fp = m.tp_12 - m.fp_stranger;

    // Precision/Recall balanced F1 across 12 named individuals vs stranger foils
    double prec = (tp_12_cnt + fp_stranger_cnt > 0)
                  ? static_cast<double>(tp_12_cnt) / (tp_12_cnt + fp_stranger_cnt)
                  : 0.0;
    double rec = m.tp_12;
    m.disc_f1_12 = (prec + rec > 1e-9) ? (2.0 * prec * rec / (prec + rec)) : 0.0;

    m.day3_updated_acc = static_cast<double>(upd_correct) / std::max(1, upd_tot);
    m.day3_unchanged_acc = static_cast<double>(unch_correct) / std::max(1, unch_tot);
    m.day3_update_acc = static_cast<double>(upd_correct + unch_correct) / std::max(1, upd_tot + unch_tot);
    m.cross_individual_assoc_acc = static_cast<double>(assoc_correct) / std::max(1, assoc_tot);
    m.all_finite_ok = ag->verify_finite();

    return m;
}

} // namespace so10e50

// ============================================================================
// Main Driver & JSON Exporter
// ============================================================================
int main(int argc, char** argv) {
    using namespace so10e50;

    uint64_t seed_start = 215001;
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
        std::string p1 = h + "/sc_so10_e9_pix";
        std::string p2 = h + "/.cache/synaptic-continuum/so10_e6_pix";
        if (std::filesystem::exists(p1 + "/pixel_single_zca.bin")) data_dir = p1;
        else data_dir = p2;
    }

    ClipBank img;
    CompBank comp;
    img.load_fail_closed(data_dir + "/pixel_single_zca.bin", PINNED_SINGLE_SHA);
    comp.verify_fail_closed(data_dir + "/pixel_comp_zca.bin", PINNED_COMP_SHA);

    std::printf("SO-10 Epoch 50: 5-Day Autobiographical Continuity Scaling (12 Individuals, 6 Species)\n");
    std::printf("Data dir: %s | seeds=%llu..%llu (n=%d)\n",
                data_dir.c_str(),
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_roots - 1),
                n_roots);
    std::printf("SHA256 single=%s\n", img.sha256.c_str());
    std::printf("SHA256 comp  =%s\n\n", comp.sha256.c_str());

    const std::array<ArmMode, 5> arms = {
        ArmMode::AUTOBIO_DUAL_CONTRASTIVE,
        ArmMode::AUTOBIO_DUAL_NO_CONTRAST,
        ArmMode::AUTOBIO_NO_SILENT_NIGHTS,
        ArmMode::AUTOBIO_NEOCORTEX_ONLY,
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
    int total_jobs = static_cast<int>(arms.size()) * n_roots;
    #pragma omp parallel for schedule(dynamic)
    for (int job = 0; job < total_jobs; ++job) {
        size_t a = static_cast<size_t>(job / n_roots);
        int k = job % n_roots;
        SeedMetrics sm = run_seed(img, arms[a], seed_start + static_cast<uint64_t>(k));
        if (!sm.all_finite_ok) {
            #pragma omp critical
            {
                std::fprintf(stderr, "FAIL-CLOSED: Non-finite state detected in arm %s seed %llu\n",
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

    std::printf("%-26s | ClsAcc | TP_12 | FP_Str | TP-FP | DiscF1 | D3Upd | D3Unc | D3All | CrossAssoc\n", "ARM");
    std::printf("---------------------------------------------------------------------------------------------------------\n");
    for (const auto& agg : results) {
        double cls_acc = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.semantic_class_acc; });
        double tp_12   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.tp_12; });
        double fp_str  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.fp_stranger; });
        double tp_fp   = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.tp_minus_fp; });
        double f1      = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.disc_f1_12; });
        double d3u     = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.day3_updated_acc; });
        double d3n     = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.day3_unchanged_acc; });
        double d3a     = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.day3_update_acc; });
        double xassoc  = mean_of(agg.seeds, [](const SeedMetrics& x){ return x.cross_individual_assoc_acc; });

        std::printf("%-26s | %6.3f | %5.3f | %6.3f | %5.3f | %6.3f | %5.3f | %5.3f | %5.3f | %10.3f\n",
                    arm_name(agg.mode).c_str(), cls_acc, tp_12, fp_str, tp_fp, f1, d3u, d3n, d3a, xassoc);
    }
    std::printf("\nElapsed: %.2fs\n", elapsed_s);

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream js(out_path);
        if (!js) throw std::runtime_error("Cannot open output JSON: " + out_path);

        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"experiment\": \"so10_e50_autobiography_5day\",\n";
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
            emit_stat("tp_12", [](const SeedMetrics& x){ return x.tp_12; }, true);
            emit_stat("fp_stranger", [](const SeedMetrics& x){ return x.fp_stranger; }, true);
            emit_stat("tp_minus_fp", [](const SeedMetrics& x){ return x.tp_minus_fp; }, true);
            emit_stat("disc_f1_12", [](const SeedMetrics& x){ return x.disc_f1_12; }, true);
            emit_stat("day3_updated_acc", [](const SeedMetrics& x){ return x.day3_updated_acc; }, true);
            emit_stat("day3_unchanged_acc", [](const SeedMetrics& x){ return x.day3_unchanged_acc; }, true);
            emit_stat("day3_update_acc", [](const SeedMetrics& x){ return x.day3_update_acc; }, true);
            emit_stat("cross_individual_assoc_acc", [](const SeedMetrics& x){ return x.cross_individual_assoc_acc; }, false);
            js << "    }" << (a + 1 < results.size() ? "," : "") << "\n";
        }
        js << "  },\n";

        js << "  \"paired_diffs_vs_contrastive\": {\n";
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
            emit_diff("tp_12", [](const SeedMetrics& x){ return x.tp_12; }, true);
            emit_diff("fp_stranger", [](const SeedMetrics& x){ return x.fp_stranger; }, true);
            emit_diff("tp_minus_fp", [](const SeedMetrics& x){ return x.tp_minus_fp; }, true);
            emit_diff("disc_f1_12", [](const SeedMetrics& x){ return x.disc_f1_12; }, true);
            emit_diff("day3_update_acc", [](const SeedMetrics& x){ return x.day3_update_acc; }, true);
            emit_diff("cross_individual_assoc_acc", [](const SeedMetrics& x){ return x.cross_individual_assoc_acc; }, false);
            js << "    }" << (a + 1 < results.size() ? "," : "") << "\n";
        }
        js << "  }\n";
        js << "}\n";
    }

    return 0;
}
