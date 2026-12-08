// EXP-0012 SO-10 Epoch 35 (Wave 10): Out-of-Distribution Generalization to Public CIFAR-100
// (20 Real Superclasses, 64x64 Pixel-Composed CLIP, Zero Hyperparameter Retuning!)
//
// Scientific Question:
//   Does our 100% list-free IT-Cortex + Online DG Context Whitening + Multi-Segment Active-Dendrite
//   CEF + Silent W_back Consolidation generalize out-of-distribution to a harder, 2x larger public
//   visual dataset (CIFAR-100, 20 coarse superclasses x 5 diverse fine-grained subclasses each)
//   with ZERO hyperparameter retuning?
//
// Arms:
//   1. CEF_IT_DG_MULTISEG
//   2. CEF_NO_IT_NO_DG
//   3. CEF_SHAM_SILENCE
//   4. UNIFIED_PC_FIELD
//   5. MULTI_HOP_PRED_ROLLOUT
//   6. ONLINE_MLP_EWC
//
// Build: g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e35_cifar100_ood_life.cpp -o build/so10_e35_cifar100_ood_life

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

namespace so10e35 {

constexpr int D_IN = 512;
constexpr int D_IT = 160;
constexpr int K_IT = 8;
constexpr int D_HID = 96;
constexpr int D_H2 = 32;
constexpr int N_CLASSES = 20;
constexpr int N_CTX = 4;
constexpr int CLS_PER_CTX = 5;

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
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
    double da = 1e-12, db = 1e-12, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        da += static_cast<double>(a[i]) * a[i];
        db += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}

template <typename Container>
static bool all_finite(const Container& c) {
    for (float x : c) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rg(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        float* row = &M[static_cast<size_t>(r) * cols];
        for (int c = 0; c < cols; ++c) row[c] = nd(rg);
        for (int pr = 0; pr < r; ++pr) {
            const float* prow = &M[static_cast<size_t>(pr) * cols];
            float p = dot_vec(row, prow, cols);
            for (int c = 0; c < cols; ++c) row[c] -= p * prow[c];
        }
        l2_normalize(row, cols);
    }
    return M;
}

// ============================================================================
// Fail-Closed SHA-256 & Binary Loader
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

    void load(const std::string& path, const std::string& expected_sha) {
        sha256 = sha256_file_hex(path);
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open " + path);
        if (!expected_sha.empty() && sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch for " + path);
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

    void load(const std::string& path, const std::string& expected_sha) {
        sha256 = sha256_file_hex(path);
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open " + path);
        if (!expected_sha.empty() && sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch for " + path);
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
            items[i].fg = fg[i];
            items[i].bg = bg[i];
            if (items[i].fg < 0 || items[i].fg >= N_CLASSES || items[i].bg < 0 || items[i].bg >= N_CLASSES) {
                throw std::runtime_error("FAIL-CLOSED: Comp label out of range");
            }
        }
    }
};

// ============================================================================
// Unsupervised IT-Cortex Sparse Prototype Layer (from SO10-E24)
// ============================================================================
class ITCortexLayer {
public:
    std::vector<float> W_it;     // D_IT x D_IN
    std::vector<float> theta;    // D_IT homeostatic threshold
    std::vector<float> win_cnt;  // D_IT local win counter

    explicit ITCortexLayer(uint64_t seed) {
        std::mt19937_64 rng(seed ^ 0x17C07ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        W_it.resize(static_cast<size_t>(D_IT) * D_IN);
        for (int i = 0; i < D_IT; ++i) {
            for (int c = 0; c < D_IN; ++c) W_it[static_cast<size_t>(i) * D_IN + c] = nd(rng);
            l2_normalize(&W_it[static_cast<size_t>(i) * D_IN], D_IN);
        }
        theta.assign(D_IT, 0.0f);
        win_cnt.assign(D_IT, 0.0f);
    }

    void encode(const float* x, float* y_it, bool learn) {
        std::array<float, D_IT> sim{}, score{}, tmp{};
        for (int i = 0; i < D_IT; ++i) {
            sim[i] = dot_vec(&W_it[static_cast<size_t>(i) * D_IN], x, D_IN);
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
                    float eta = 0.50f / (1.0f + 0.15f * win_cnt[i]);
                    float* wi = &W_it[static_cast<size_t>(i) * D_IN];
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
            sim[i] = dot_vec(&W_it[static_cast<size_t>(i) * D_IN], x, D_IN);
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
// Common Interface for All 6 Arms
// ============================================================================
class IOODAgent {
public:
    virtual ~IOODAgent() = default;
    virtual std::string name() const = 0;
    virtual void sense_ambient(const float* x_amb) = 0;
    virtual void observe_transition(const float* x_src, const float* x_dst, float v_ext) = 0;
    virtual void on_context_boundary(int /*ctx_id*/) {}
    virtual void step_silent_tick() {}
    virtual float predict_valence(const float* x_stim) const = 0;
    virtual void observe_late_name(const float* x_vis, const float* x_txt) = 0;
    virtual float predict_txt_valence(const float* x_txt) const = 0;
    virtual bool has_it_layer() const { return false; }
    virtual void encode_it(const float* /*x*/, float* /*y_it*/) const {}
    virtual bool check_finite_runtime() const = 0;
};

// Shared Delayed Text-to-Visual Associative Module (equal for all 6 arms)
struct TextToVisMapper {
    std::vector<float> P_txt; // D_HID x D_IN
    std::vector<float> W_t2v; // D_IN x D_HID

    explicit TextToVisMapper(uint64_t seed) {
        P_txt = make_ortho(D_HID, D_IN, seed ^ 0x7E701ULL);
        W_t2v.assign(static_cast<size_t>(D_IN) * D_HID, 0.0f);
    }

    void observe(const float* x_vis, const float* x_txt) {
        std::array<float, D_HID> ht{};
        for (int i = 0; i < D_HID; ++i) ht[i] = dot_vec(&P_txt[static_cast<size_t>(i) * D_IN], x_txt, D_IN);
        l2_normalize(ht.data(), D_HID);

        std::array<float, D_IN> pred{};
        for (int i = 0; i < D_IN; ++i) pred[i] = dot_vec(&W_t2v[static_cast<size_t>(i) * D_HID], ht.data(), D_HID);
        for (int i = 0; i < D_IN; ++i) {
            float e = x_vis[i] - pred[i];
            float* row = &W_t2v[static_cast<size_t>(i) * D_HID];
            for (int j = 0; j < D_HID; ++j) row[j] += 0.45f * e * ht[j];
        }
    }

    void map_txt(const float* x_txt, float* x_vis_hat) const {
        std::array<float, D_HID> ht{};
        for (int i = 0; i < D_HID; ++i) ht[i] = dot_vec(&P_txt[static_cast<size_t>(i) * D_IN], x_txt, D_IN);
        l2_normalize(ht.data(), D_HID);
        for (int i = 0; i < D_IN; ++i) x_vis_hat[i] = dot_vec(&W_t2v[static_cast<size_t>(i) * D_HID], ht.data(), D_HID);
        l2_normalize(x_vis_hat, D_IN);
    }

    bool check_finite() const { return all_finite(P_txt) && all_finite(W_t2v); }
};

// ============================================================================
// 1/2/3. CEF_IT_DG_MULTISEG, CEF_NO_IT_NO_DG, CEF_SHAM_SILENCE
// ============================================================================
class ITDGMulitSegCEF : public IOODAgent {
public:
    std::string label;
    int d_sp;
    int k_sp;
    int m_seg;
    bool use_it;
    bool enable_dg_whiten;
    bool sham_freeze;
    int d_feat;

    ITCortexLayer it_layer;
    std::vector<float> W_in;     // d_sp x d_feat
    std::vector<float> P_amb;    // D_HID x D_IN
    std::vector<float> W_seg;    // d_sp x m_seg x D_HID
    std::vector<float> W_lat;    // d_sp x d_sp
    std::vector<float> W_back;   // d_sp x d_sp (silent reverse consolidation!)
    std::vector<float> W_attr;   // d_sp x d_sp
    std::vector<float> W_inh;    // d_sp x d_sp
    std::vector<float> w_val;    // d_sp

    std::vector<float> omega_lat;  // d_sp x d_sp
    std::vector<float> omega_attr; // d_sp x d_sp
    std::vector<float> omega_val;  // d_sp

    std::array<float, D_IN> amb_raw{};
    std::array<float, D_HID> mu_ctx{};
    std::vector<float> W_whiten; // D_HID x D_HID
    std::array<float, D_HID> h_ctx{};
    std::array<float, D_HID> h_ctx_eff{};

    std::vector<float> e_exc;
    std::vector<float> h_hab;
    std::vector<float> b_homeo;
    std::vector<float> r_ema;
    std::mt19937_64 silent_rng;
    TextToVisMapper txt_map;

    ITDGMulitSegCEF(std::string lbl, uint64_t seed, bool it_on, bool dg_on, bool sham)
        : label(std::move(lbl)), d_sp(2048), k_sp(20), m_seg(8),
          use_it(it_on), enable_dg_whiten(dg_on), sham_freeze(sham),
          d_feat(it_on ? D_IT : D_IN),
          it_layer(seed), silent_rng(seed ^ 0xCE3500ULL), txt_map(seed) {
        std::mt19937_64 rg(seed ^ 0x7101ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(static_cast<size_t>(d_sp) * d_feat);
        for (int i = 0; i < d_sp; ++i) {
            for (int c = 0; c < d_feat; ++c) W_in[static_cast<size_t>(i) * d_feat + c] = nd(rg);
            l2_normalize(&W_in[static_cast<size_t>(i) * d_feat], d_feat);
        }
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x7102ULL);

        W_seg.resize(static_cast<size_t>(d_sp) * m_seg * D_HID);
        for (int i = 0; i < d_sp; ++i) {
            for (int m = 0; m < m_seg; ++m) {
                float* seg = &W_seg[(static_cast<size_t>(i) * m_seg + m) * D_HID];
                for (int c = 0; c < D_HID; ++c) seg[c] = nd(rg);
                for (int pm = 0; pm < m; ++pm) {
                    const float* pseg = &W_seg[(static_cast<size_t>(i) * m_seg + pm) * D_HID];
                    float proj = dot_vec(seg, pseg, D_HID);
                    for (int c = 0; c < D_HID; ++c) seg[c] -= proj * pseg[c];
                }
                l2_normalize(seg, D_HID);
            }
        }

        W_lat.assign(static_cast<size_t>(d_sp) * d_sp, 0.0f);
        W_back.assign(static_cast<size_t>(d_sp) * d_sp, 0.0f);
        W_attr.assign(static_cast<size_t>(d_sp) * d_sp, 0.0f);
        W_inh.assign(static_cast<size_t>(d_sp) * d_sp, 0.0f);
        w_val.assign(d_sp, 0.0f);
        omega_lat.assign(static_cast<size_t>(d_sp) * d_sp, 0.0f);
        omega_attr.assign(static_cast<size_t>(d_sp) * d_sp, 0.0f);
        omega_val.assign(d_sp, 0.0f);

        amb_raw.fill(0.0f);
        mu_ctx.fill(0.0f);
        W_whiten.assign(static_cast<size_t>(D_HID) * D_HID, 0.0f);
        h_ctx.fill(0.0f);
        h_ctx_eff.fill(0.0f);

        e_exc.assign(d_sp, 0.05f);
        h_hab.assign(d_sp, 0.0f);
        b_homeo.assign(d_sp, 0.0f);
        r_ema.assign(d_sp, static_cast<float>(k_sp) / static_cast<float>(d_sp));
    }

    std::string name() const override { return label; }
    bool has_it_layer() const override { return use_it; }

    void filter_fg(const float* x, float* x_fg) const {
        float proj = std::max(0.0f, dot_vec(x, amb_raw.data(), D_IN));
        for (int i = 0; i < D_IN; ++i) x_fg[i] = x[i] - 0.65f * proj * amb_raw[i];
        l2_normalize(x_fg, D_IN);
    }

    void encode_it(const float* x, float* y_it) const override {
        std::array<float, D_IN> x_fg{};
        filter_fg(x, x_fg.data());
        it_layer.encode_const(x_fg.data(), y_it);
    }

    void compute_effective_ctx() {
        if (!enable_dg_whiten) {
            h_ctx_eff = h_ctx;
            return;
        }
        std::array<float, D_HID> c0{};
        for (int i = 0; i < D_HID; ++i) c0[i] = h_ctx[i] - mu_ctx[i];
        if (norm_vec(c0.data(), D_HID) < 1e-6f) c0 = h_ctx;

        std::array<float, D_HID> y = c0;
        std::array<float, D_HID> wy{};
        for (int it = 0; it < 10; ++it) {
            for (int i = 0; i < D_HID; ++i) {
                wy[i] = dot_vec(&W_whiten[static_cast<size_t>(i) * D_HID], y.data(), D_HID);
            }
            for (int i = 0; i < D_HID; ++i) y[i] = 0.90f * y[i] + 0.10f * (c0[i] - wy[i]);
        }
        if (norm_vec(y.data(), D_HID) < 1e-6f) y = c0;
        l2_normalize(y.data(), D_HID);
        h_ctx_eff = y;
    }

    void sense_ambient(const float* x_amb) override {
        for (int i = 0; i < D_IN; ++i) amb_raw[i] = 0.25f * amb_raw[i] + 0.75f * x_amb[i];
        l2_normalize(amb_raw.data(), D_IN);

        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[static_cast<size_t>(i) * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) h_ctx[i] = 0.25f * h_ctx[i] + 0.75f * a[i];
        l2_normalize(h_ctx.data(), D_HID);
        compute_effective_ctx();
    }

    void update_dg_whitening() {
        if (!enable_dg_whiten) return;
        const float eta_mu = 0.008f;
        for (int i = 0; i < D_HID; ++i) mu_ctx[i] = (1.0f - eta_mu) * mu_ctx[i] + eta_mu * h_ctx[i];
        compute_effective_ctx();
        const float eta_w = 0.08f;
        const float decay_w = 0.9985f;
        for (int i = 0; i < D_HID; ++i) {
            float* row = &W_whiten[static_cast<size_t>(i) * D_HID];
            const float yi = h_ctx_eff[i];
            for (int j = 0; j < D_HID; ++j) {
                if (i == j) row[j] = 0.0f;
                else row[j] = clampf(decay_w * row[j] + eta_w * (yi * h_ctx_eff[j]), -0.65f, 0.65f);
            }
        }
        for (int i = 0; i < D_HID; ++i) {
            for (int j = i + 1; j < D_HID; ++j) {
                float sym = 0.5f * (W_whiten[static_cast<size_t>(i) * D_HID + j] +
                                    W_whiten[static_cast<size_t>(j) * D_HID + i]);
                W_whiten[static_cast<size_t>(i) * D_HID + j] = sym;
                W_whiten[static_cast<size_t>(j) * D_HID + i] = sym;
            }
        }
        compute_effective_ctx();
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (d_sp - k), tmp.end());
        float thresh = tmp[d_sp - k];
        z.assign(d_sp, 0.0f);
        for (int i = 0; i < d_sp; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) z[i] = u[i];
        }
        if (norm_vec(z.data(), d_sp) > 1e-8f) l2_normalize(z.data(), d_sp);
    }

    int best_segment(int i, float& dc_out) const {
        int best_m = 0;
        float best_dc = -1e9f;
        const size_t base = static_cast<size_t>(i) * m_seg * D_HID;
        for (int m = 0; m < m_seg; ++m) {
            float dc = dot_vec(&W_seg[base + static_cast<size_t>(m) * D_HID], h_ctx_eff.data(), D_HID);
            if (dc > best_dc) { best_dc = dc; best_m = m; }
        }
        dc_out = best_dc;
        return best_m;
    }

    void encode_feat(const float* feat, std::vector<float>& z) const {
        std::vector<float> u_ff(d_sp, 0.0f);
        const float alpha_dend = 1.60f;
        const float beta_dend = 14.0f;
        const float theta_dend = 0.21f;

        for (int i = 0; i < d_sp; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[static_cast<size_t>(i) * d_feat], feat, d_feat));
            float dc = 0.0f;
            best_segment(i, dc);
            float gate = (dc > theta_dend)
                             ? (1.0f + alpha_dend * std::tanh(beta_dend * (dc - theta_dend)))
                             : 0.005f;
            u_ff[i] = sx * gate + b_homeo[i];
        }
        kwta_select(u_ff, z, k_sp);

        const float beta_inh = 0.45f;
        std::vector<float> u_inh(d_sp, 0.0f);
        std::vector<int> act;
        act.reserve(k_sp);
        for (int it = 0; it < 2; ++it) {
            act.clear();
            for (int j = 0; j < d_sp; ++j) if (z[j] > 1e-5f) act.push_back(j);
            for (int i = 0; i < d_sp; ++i) {
                double inh = 0.0;
                const float* row = &W_inh[static_cast<size_t>(i) * d_sp];
                for (int j : act) {
                    if (j != i) inh += row[j] * z[j];
                }
                u_inh[i] = u_ff[i] - beta_inh * static_cast<float>(inh);
            }
            kwta_select(u_inh, z, k_sp);
        }
    }

    void encode_wake(const float* x, std::vector<float>& z, bool learn_it) {
        if (use_it) {
            std::array<float, D_IN> x_fg{};
            filter_fg(x, x_fg.data());
            std::array<float, D_IT> y_it{};
            it_layer.encode(x_fg.data(), y_it.data(), learn_it);
            encode_feat(y_it.data(), z);
        } else {
            encode_feat(x, z);
        }
    }

    void encode_const(const float* x, std::vector<float>& z) const {
        if (use_it) {
            std::array<float, D_IT> y_it{};
            encode_it(x, y_it.data());
            encode_feat(y_it.data(), z);
        } else {
            encode_feat(x, z);
        }
    }

    float eval_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), d_sp), -1.5f, 1.5f);
    }

    void observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        update_dg_whitening();
        std::vector<float> zs, zd;
        encode_wake(x_src, zs, true);
        encode_wake(x_dst, zd, true);

        std::vector<int> act_s, act_d;
        act_s.reserve(k_sp);
        act_d.reserve(k_sp);
        for (int i = 0; i < d_sp; ++i) {
            if (zs[i] > 1e-5f) act_s.push_back(i);
            if (zd[i] > 1e-5f) act_d.push_back(i);
        }

        float target_act = static_cast<float>(k_sp) / static_cast<float>(d_sp);
        if (enable_dg_whiten) {
            for (int i = 0; i < d_sp; ++i) {
                float a = (zs[i] > 1e-5f) ? 1.0f : 0.0f;
                r_ema[i] = 0.99f * r_ema[i] + 0.01f * a;
                b_homeo[i] = clampf(b_homeo[i] + 0.025f * (target_act - r_ema[i]), -0.35f, 0.35f);
            }
        } else {
            for (int i = 0; i < d_sp; ++i) {
                float a = (zs[i] > 1e-5f) ? 1.0f : 0.0f;
                b_homeo[i] = clampf(b_homeo[i] + 0.001f * (target_act - a), -0.01f, 0.01f);
            }
        }

        if (norm_vec(h_ctx_eff.data(), D_HID) > 0.1f) {
            const float eta_seg = 0.28f;
            for (int i : act_s) {
                float dc = 0.0f;
                int m_star = best_segment(i, dc);
                float* seg = &W_seg[(static_cast<size_t>(i) * m_seg + m_star) * D_HID];
                for (int c = 0; c < D_HID; ++c) seg[c] += eta_seg * zs[i] * h_ctx_eff[c];
                l2_normalize(seg, D_HID);
            }
        }

        {
            const float p = target_act;
            const float p2 = p * p;
            const float eta_inh = 0.10f;
            for (int i : act_s) {
                float* row = &W_inh[static_cast<size_t>(i) * d_sp];
                for (int j : act_s) {
                    if (i == j) continue;
                    row[j] = clampf(0.994f * row[j] + eta_inh * (zs[i] * zs[j] - p2), 0.0f, 0.45f);
                }
            }
        }

        std::vector<float> z_pred(d_sp, 0.0f);
        for (int i = 0; i < d_sp; ++i) {
            double s = 0.0;
            const float* row = &W_lat[static_cast<size_t>(i) * d_sp];
            for (int j : act_s) s += row[j] * zs[j];
            z_pred[i] = static_cast<float>(s);
        }
        double pe2 = 0.0;
        for (int i = 0; i < d_sp; ++i) {
            double d = zd[i] - z_pred[i];
            pe2 += d * d;
        }
        float pe_lat = static_cast<float>(std::sqrt(pe2));

        bool is_terminal = (std::fabs(v_ext) > 0.5f);
        float prev_v = eval_z(zs);
        bool contradiction = (is_terminal && prev_v * v_ext < -0.15f);

        if (contradiction && std::fabs(prev_v) > 0.35f && prev_v * v_ext < -0.25f) {
            for (int i : act_s) {
                if (w_val[i] * v_ext <= 0.0f) omega_val[i] *= 0.25f;
                for (int j : act_s) omega_attr[static_cast<size_t>(i) * d_sp + j] *= 0.45f;
            }
            for (int i = 0; i < d_sp; ++i) {
                float* orow = &omega_lat[static_cast<size_t>(i) * d_sp];
                for (int j : act_s) orow[j] *= 0.45f;
            }
        }

        const float lat_decay = 0.9994f;
        for (int i = 0; i < d_sp; ++i) {
            float err = zd[i] - z_pred[i];
            float* row = &W_lat[static_cast<size_t>(i) * d_sp];
            float* orow = &omega_lat[static_cast<size_t>(i) * d_sp];
            for (int j : act_s) {
                float prot = orow[j];
                float dec = 1.0f - (1.0f - lat_decay) * (1.0f - prot);
                float lr = 0.55f * (1.0f - 0.85f * prot);
                row[j] = dec * row[j] + lr * err * zs[j];
                if (!contradiction && pe_lat < 0.45f && zd[i] > 1e-5f) {
                    orow[j] = clampf(orow[j] + 0.12f * zs[j] * (1.0f - orow[j]), 0.0f, 1.0f);
                }
            }
        }

        // Reverse W_back on non-terminal transitions (zd -> zs) for silent reverse consolidation
        if (!is_terminal) {
            for (int i = 0; i < d_sp; ++i) {
                double pb = 0.0;
                float* brow = &W_back[static_cast<size_t>(i) * d_sp];
                for (int j : act_d) pb += brow[j] * zd[j];
                float eb = zs[i] - static_cast<float>(pb);
                for (int j : act_d) {
                    brow[j] = 0.9994f * brow[j] + 0.45f * eb * zd[j];
                }
            }
        }

        const float attr_decay = 0.9996f;
        for (int i : act_s) {
            float pred_i = 0.0f;
            const float* row = &W_attr[static_cast<size_t>(i) * d_sp];
            for (int j : act_s) pred_i += row[j] * zs[j];
            float err = zs[i] - pred_i;
            for (int j : act_s) {
                size_t idx = static_cast<size_t>(i) * d_sp + j;
                float prot = omega_attr[idx];
                float dec = 1.0f - (1.0f - attr_decay) * (1.0f - prot);
                float lr = 0.42f * (1.0f - 0.85f * prot);
                W_attr[idx] = dec * W_attr[idx] + lr * err * zs[j];
                if (!contradiction && std::fabs(err) < 0.25f) {
                    omega_attr[idx] = clampf(omega_attr[idx] + 0.12f * zs[i] * zs[j] * (1.0f - omega_attr[idx]), 0.0f, 1.0f);
                }
            }
        }

        if (is_terminal) {
            float err_v = v_ext - prev_v;
            float eta_v = contradiction ? 0.85f : 0.55f;
            for (int i : act_s) {
                float prot = omega_val[i];
                float lr = eta_v * (1.0f - 0.92f * prot);
                w_val[i] = clampf(w_val[i] + lr * err_v * zs[i], -2.0f, 2.0f);
                if (!contradiction && std::fabs(err_v) < 0.45f) {
                    omega_val[i] = clampf(omega_val[i] + 0.22f * zs[i] * (1.0f - omega_val[i]), 0.0f, 1.0f);
                }
            }
        }

        for (int i = 0; i < d_sp; ++i) {
            e_exc[i] *= 0.992f;
            h_hab[i] *= 0.992f;
        }
        float boost = is_terminal ? (contradiction ? 1.20f : 0.55f * clampf(std::fabs(v_ext - prev_v), 0.1f, 1.0f))
                                  : 0.40f * pe_lat;
        for (int i : act_s) {
            e_exc[i] = clampf(e_exc[i] + boost * zs[i], 0.0f, 2.5f);
            if (contradiction) h_hab[i] = 0.0f;
        }
    }

    void step_silent_tick() override {
        if (sham_freeze) {
            std::uniform_real_distribution<float> ud(0.0f, 1.0f);
            for (int i = 0; i < d_sp; ++i) {
                e_exc[i] = std::max(0.0f, e_exc[i] * 0.96f + 0.005f * (ud(silent_rng) - 0.5f));
                h_hab[i] *= 0.96f;
            }
            return;
        }

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> z0(d_sp, 0.0f), nxt(d_sp, 0.0f);
        std::vector<int> act0;
        act0.reserve(k_sp);

        for (int k = 0; k < 6; ++k) {
            int best_i = 0;
            float best_u = -1.0f;
            for (int i = 0; i < d_sp; ++i) {
                float u_ign = ud(silent_rng) * ((0.02f + e_exc[i]) / (1.0f + 2.5f * h_hab[i]));
                if (u_ign > best_u) { best_u = u_ign; best_i = i; }
            }
            z0.assign(d_sp, 0.0f);
            z0[best_i] = 1.0f;
            for (int it = 0; it < 5; ++it) {
                act0.clear();
                for (int j = 0; j < d_sp; ++j) if (z0[j] > 1e-6f) act0.push_back(j);
                for (int i = 0; i < d_sp; ++i) {
                    const float* row = &W_attr[static_cast<size_t>(i) * d_sp];
                    double js = 0.0;
                    for (int j : act0) js += row[j] * z0[j];
                    nxt[i] = std::max(0.0f, 0.15f * z0[i] + 1.8f * static_cast<float>(js) - 0.08f * h_hab[i] * z0[i]);
                }
                kwta_select(nxt, z0, k_sp);
            }
            if (norm_vec(z0.data(), d_sp) < 0.35f) continue;

            act0.clear();
            for (int j = 0; j < d_sp; ++j) if (z0[j] > 1e-6f) act0.push_back(j);

            // Forward check: z1 = W_lat * z0 -> update w_val on z0
            std::vector<float> raw(d_sp, 0.0f), z1(d_sp, 0.0f);
            for (int i = 0; i < d_sp; ++i) {
                const float* row = &W_lat[static_cast<size_t>(i) * d_sp];
                double s = 0.0;
                for (int j : act0) s += row[j] * z0[j];
                raw[i] = static_cast<float>(s);
            }
            if (norm_vec(raw.data(), d_sp) >= 0.30f) {
                kwta_select(raw, z1, k_sp);
                if (norm_vec(z1.data(), d_sp) >= 0.30f) {
                    float v1 = eval_z(z1);
                    if (std::fabs(v1) >= 0.25f) {
                        float v0 = eval_z(z0);
                        float e0 = 0.92f * v1 - v0;
                        for (int i : act0) {
                            float prot = omega_val[i];
                            float lr = 0.35f * (1.0f - 0.90f * prot);
                            w_val[i] = clampf(w_val[i] + lr * e0 * z0[i], -2.0f, 2.0f);
                            omega_val[i] = clampf(omega_val[i] + 0.02f * z0[i] * (1.0f - omega_val[i]), 0.0f, 1.0f);
                        }
                    }
                }
            }

            // Reverse W_back consolidation: if z0 has strong valence, project zm1 = W_back * z0 and teach w_val on zm1!
            float v0 = eval_z(z0);
            if (std::fabs(v0) >= 0.25f) {
                std::vector<float> raw_b(d_sp, 0.0f), zm1(d_sp, 0.0f);
                for (int i = 0; i < d_sp; ++i) {
                    const float* brow = &W_back[static_cast<size_t>(i) * d_sp];
                    double s = 0.0;
                    for (int j : act0) s += brow[j] * z0[j];
                    raw_b[i] = static_cast<float>(s);
                }
                if (norm_vec(raw_b.data(), d_sp) >= 0.25f) {
                    kwta_select(raw_b, zm1, k_sp);
                    if (norm_vec(zm1.data(), d_sp) >= 0.25f) {
                        float vm1 = eval_z(zm1);
                        float em1 = 0.92f * v0 - vm1;
                        for (int i = 0; i < d_sp; ++i) {
                            if (zm1[i] > 1e-6f) {
                                float prot = omega_val[i];
                                float lr = 0.35f * (1.0f - 0.90f * prot);
                                w_val[i] = clampf(w_val[i] + lr * em1 * zm1[i], -2.0f, 2.0f);
                            }
                        }
                    }
                }
            }

            for (int i : act0) {
                h_hab[i] = clampf(h_hab[i] + 0.45f * z0[i], 0.0f, 3.0f);
                e_exc[i] *= (1.0f - 0.18f * z0[i]);
            }
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::vector<float> z;
        encode_const(x_stim, z);
        return eval_z(z);
    }

    void observe_late_name(const float* x_vis, const float* x_txt) override {
        txt_map.observe(x_vis, x_txt);
    }

    float predict_txt_valence(const float* x_txt) const override {
        std::array<float, D_IN> x_hat{};
        txt_map.map_txt(x_txt, x_hat.data());
        return predict_valence(x_hat.data());
    }

    bool check_finite_runtime() const override {
        return it_layer.check_finite() && txt_map.check_finite() &&
               all_finite(W_seg) && all_finite(W_lat) && all_finite(W_back) &&
               all_finite(W_attr) && all_finite(W_inh) && all_finite(w_val) &&
               all_finite(omega_lat) && all_finite(omega_attr) && all_finite(omega_val) &&
               all_finite(W_whiten) && all_finite(h_ctx) && all_finite(h_ctx_eff) &&
               all_finite(mu_ctx) && all_finite(e_exc) && all_finite(h_hab) &&
               all_finite(b_homeo) && all_finite(r_ema);
    }
};

// ============================================================================
// 4. UNIFIED_PC_FIELD (Predictive-Coding Comparator from SO10-E32)
// ============================================================================
struct ValencePort {
    std::array<float, D_HID> psafe{}, phaz{};
    float ns = 0.0f, nh = 0.0f;
    void observe(const float* h, float v) {
        if (v > 0.5f) {
            float a = ns < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) psafe[i] = (1.0f - a) * psafe[i] + a * h[i];
            l2_normalize(psafe.data(), D_HID); ns += 1.0f;
        } else if (v < -0.5f) {
            float a = nh < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) phaz[i] = (1.0f - a) * phaz[i] + a * h[i];
            l2_normalize(phaz.data(), D_HID); nh += 1.0f;
        }
    }
    float eval(const float* h) const {
        if (ns < 0.5f && nh < 0.5f) return 0.0f;
        float norm = std::sqrt(dot_vec(h, h, D_HID));
        float mg = clampf(norm / 0.28f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, psafe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, phaz.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }
    bool is_finite() const { return std::isfinite(ns) && std::isfinite(nh) && all_finite(psafe) && all_finite(phaz); }
};

class UnifiedPCField : public IOODAgent {
public:
    std::vector<float> P_in, P_amb, W_ctx, T_fast, T_slow, W_back;
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;
    TextToVisMapper txt_map;

    explicit UnifiedPCField(uint64_t seed) : txt_map(seed) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x1101ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x1103ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x1104ULL);
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        amb_trace.fill(0.0f);
    }

    std::string name() const override { return "UNIFIED_PC_FIELD"; }

    void proj_h1(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[static_cast<size_t>(i) * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[static_cast<size_t>(i) * D_HID], amb, D_HID));
    }
    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[static_cast<size_t>(i) * D_HID], hg.data(), D_HID);
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[static_cast<size_t>(i) * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    void observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_h1(x_src, hs.data()); proj_h1(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        amb_gate(amb_trace.data(), g.data());

        matvec_g(T_fast, hs.data(), g.data(), pf.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        float eta_f = 0.58f / n2, eta_s = 0.12f / n2, eta_b = 0.45f / n2b;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                T_fast[idx] = 0.994f * T_fast[idx] + eta_f * ef * hg[j];
                T_slow[idx] = 0.9996f * T_slow[idx] + eta_s * es * hg[j];
                if (std::fabs(v_ext) < 0.5f) W_back[idx] = 0.9995f * W_back[idx] + eta_b * eb * hdg[j];
            }
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_h1(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }

    void observe_late_name(const float* x_vis, const float* x_txt) override { txt_map.observe(x_vis, x_txt); }
    float predict_txt_valence(const float* x_txt) const override {
        std::array<float, D_IN> x_hat{};
        txt_map.map_txt(x_txt, x_hat.data());
        return predict_valence(x_hat.data());
    }

    bool check_finite_runtime() const override {
        return txt_map.check_finite() && all_finite(T_fast) && all_finite(T_slow) &&
               all_finite(W_back) && all_finite(amb_trace) && val_port.is_finite();
    }
};

// ============================================================================
// 5. MULTI_HOP_PRED_ROLLOUT (Test-Time Rollout Comparator from SO10-E24)
// ============================================================================
class MultiHopPredRollout : public IOODAgent {
public:
    std::vector<float> P_vis, W_hop1, W_hop2;
    ValencePort val_port;
    TextToVisMapper txt_map;

    explicit MultiHopPredRollout(uint64_t seed) : txt_map(seed) {
        P_vis = make_ortho(D_HID, D_IN, seed ^ 0x4111ULL);
        W_hop1.assign(D_HID * D_HID, 0.0f);
        W_hop2.assign(D_HID * D_HID, 0.0f);
    }

    std::string name() const override { return "MULTI_HOP_PRED_ROLLOUT"; }

    void proj_vis(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_vis[static_cast<size_t>(i) * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void sense_ambient(const float* /*x_amb*/) override {}

    void observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        std::array<float, D_HID> hs{}, hd{}, p1{}, p2{};
        proj_vis(x_src, hs.data());
        proj_vis(x_dst, hd.data());
        bool is_terminal = (std::fabs(v_ext) > 0.5f);
        if (is_terminal) val_port.observe(hs.data(), v_ext);

        for (int i = 0; i < D_HID; ++i) {
            p1[i] = dot_vec(&W_hop1[static_cast<size_t>(i) * D_HID], hs.data(), D_HID);
            p2[i] = dot_vec(&W_hop2[static_cast<size_t>(i) * D_HID], hs.data(), D_HID);
        }
        if (!is_terminal) {
            std::array<float, D_HID> roll2{};
            for (int i = 0; i < D_HID; ++i) roll2[i] = dot_vec(&W_hop1[static_cast<size_t>(i) * D_HID], p1.data(), D_HID);
            float lr = 0.30f;
            for (int i = 0; i < D_HID; ++i) {
                float e1 = hd[i] - p1[i];
                float e2 = roll2[i] - p2[i];
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_hop1[idx] = 0.996f * W_hop1[idx] + lr * e1 * hs[j];
                    W_hop2[idx] = 0.996f * W_hop2[idx] + 0.20f * e2 * hs[j];
                }
            }
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> h{}, p1{}, p2{}, p3{};
        proj_vis(x_stim, h.data());
        float v0 = val_port.eval(h.data());
        for (int i = 0; i < D_HID; ++i) p1[i] = dot_vec(&W_hop1[static_cast<size_t>(i) * D_HID], h.data(), D_HID);
        float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (norm_vec(p1.data(), D_HID) > 1e-4f) {
            l2_normalize(p1.data(), D_HID);
            v1 = val_port.eval(p1.data());
            for (int i = 0; i < D_HID; ++i) p2[i] = dot_vec(&W_hop1[static_cast<size_t>(i) * D_HID], p1.data(), D_HID);
            if (norm_vec(p2.data(), D_HID) > 1e-4f) {
                l2_normalize(p2.data(), D_HID);
                v2 = val_port.eval(p2.data());
                for (int i = 0; i < D_HID; ++i) p3[i] = dot_vec(&W_hop1[static_cast<size_t>(i) * D_HID], p2.data(), D_HID);
                if (norm_vec(p3.data(), D_HID) > 1e-4f) {
                    l2_normalize(p3.data(), D_HID);
                    v3 = val_port.eval(p3.data());
                }
            }
        }
        float best = v0;
        if (std::fabs(v1) > std::fabs(best)) best = v1;
        if (std::fabs(v2) > std::fabs(best)) best = v2;
        if (std::fabs(v3) > std::fabs(best)) best = v3;
        return best;
    }

    void observe_late_name(const float* x_vis, const float* x_txt) override { txt_map.observe(x_vis, x_txt); }
    float predict_txt_valence(const float* x_txt) const override {
        std::array<float, D_IN> x_hat{};
        txt_map.map_txt(x_txt, x_hat.data());
        return predict_valence(x_hat.data());
    }

    bool check_finite_runtime() const override {
        return txt_map.check_finite() && all_finite(W_hop1) && all_finite(W_hop2) && val_port.is_finite();
    }
};

// ============================================================================
// 6. ONLINE_MLP_EWC (Continual-Learning Baseline from SO10-E32)
// ============================================================================
class OnlineMLPEWC : public IOODAgent {
public:
    static constexpr int H_MLP = 256;
    static constexpr int D_CAT = 2 * D_IN;
    std::vector<float> W1, W1_star, F1;
    std::vector<float> b1, b1_star, Fb1;
    std::vector<float> w2, w2_star, F2;
    std::array<float, D_IN> cur_amb{};
    TextToVisMapper txt_map;

    explicit OnlineMLPEWC(uint64_t seed) : txt_map(seed) {
        std::mt19937_64 rg(seed ^ 0xEFC3001ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D_CAT)));
        W1.resize(static_cast<size_t>(H_MLP) * D_CAT);
        for (auto& w : W1) w = nd(rg);
        W1_star = W1;
        F1.assign(static_cast<size_t>(H_MLP) * D_CAT, 0.0f);
        b1.assign(H_MLP, 0.0f);
        b1_star = b1;
        Fb1.assign(H_MLP, 0.0f);
        w2.assign(H_MLP, 0.0f);
        w2_star = w2;
        F2.assign(H_MLP, 0.0f);
        cur_amb.fill(0.0f);
    }

    std::string name() const override { return "ONLINE_MLP_EWC"; }

    void sense_ambient(const float* x_amb) override {
        for (int i = 0; i < D_IN; ++i) cur_amb[i] = 0.25f * cur_amb[i] + 0.75f * x_amb[i];
        l2_normalize(cur_amb.data(), D_IN);
    }

    float forward_mlp(const float* x_stim, std::vector<float>& h, std::array<float, D_CAT>& x_cat) const {
        for (int c = 0; c < D_IN; ++c) {
            x_cat[c] = x_stim[c];
            x_cat[D_IN + c] = cur_amb[c];
        }
        h.resize(H_MLP);
        for (int i = 0; i < H_MLP; ++i) {
            float z = b1[i] + dot_vec(&W1[static_cast<size_t>(i) * D_CAT], x_cat.data(), D_CAT);
            h[i] = std::max(0.0f, z);
        }
        return clampf(dot_vec(w2.data(), h.data(), H_MLP), -2.5f, 2.5f);
    }

    void observe_transition(const float* x_src, const float* /*x_dst*/, float v_ext) override {
        if (std::fabs(v_ext) < 0.5f) return;
        std::vector<float> hs;
        std::array<float, D_CAT> x_cat{};
        float vs = forward_mlp(x_src, hs, x_cat);
        float err = v_ext - vs;
        const float lr = 0.05f;
        const float lambda_ewc = 3.0f;

        for (int i = 0; i < H_MLP; ++i) {
            float g2 = -err * hs[i];
            float reg2 = lambda_ewc * F2[i] * (w2[i] - w2_star[i]);
            F2[i] = 0.995f * F2[i] + 0.005f * (g2 * g2);
            if (hs[i] > 0.0f) {
                float dh = -err * w2[i];
                float reg_b = lambda_ewc * Fb1[i] * (b1[i] - b1_star[i]);
                Fb1[i] = 0.995f * Fb1[i] + 0.005f * (dh * dh);
                b1[i] = clampf(b1[i] - lr * (dh + reg_b), -2.0f, 2.0f);
                float* row = &W1[static_cast<size_t>(i) * D_CAT];
                float* row_s = &W1_star[static_cast<size_t>(i) * D_CAT];
                float* row_f = &F1[static_cast<size_t>(i) * D_CAT];
                for (int c = 0; c < D_CAT; ++c) {
                    float gw = dh * x_cat[c];
                    float reg_w = lambda_ewc * row_f[c] * (row[c] - row_s[c]);
                    row_f[c] = 0.995f * row_f[c] + 0.005f * (gw * gw);
                    row[c] = clampf(row[c] - lr * (gw + reg_w), -3.0f, 3.0f);
                }
            }
            w2[i] = clampf(w2[i] - lr * (g2 + reg2), -3.0f, 3.0f);
        }
    }

    void on_context_boundary(int) override {
        W1_star = W1;
        b1_star = b1;
        w2_star = w2;
    }

    float predict_valence(const float* x_stim) const override {
        std::vector<float> h;
        std::array<float, D_CAT> x_cat{};
        return forward_mlp(x_stim, h, x_cat);
    }

    void observe_late_name(const float* x_vis, const float* x_txt) override { txt_map.observe(x_vis, x_txt); }
    float predict_txt_valence(const float* x_txt) const override {
        std::array<float, D_IN> x_hat{};
        txt_map.map_txt(x_txt, x_hat.data());
        return predict_valence(x_hat.data());
    }

    bool check_finite_runtime() const override {
        return txt_map.check_finite() && all_finite(W1) && all_finite(b1) && all_finite(w2) &&
               all_finite(F1) && all_finite(F2) && all_finite(cur_amb);
    }
};

static std::unique_ptr<IOODAgent> make_agent(const std::string& arm, uint64_t seed) {
    if (arm == "CEF_IT_DG_MULTISEG")     return std::make_unique<ITDGMulitSegCEF>(arm, seed, true,  true,  false);
    if (arm == "CEF_NO_IT_NO_DG")        return std::make_unique<ITDGMulitSegCEF>(arm, seed, false, false, false);
    if (arm == "CEF_SHAM_SILENCE")       return std::make_unique<ITDGMulitSegCEF>(arm, seed, true,  true,  true);
    if (arm == "UNIFIED_PC_FIELD")       return std::make_unique<UnifiedPCField>(seed);
    if (arm == "MULTI_HOP_PRED_ROLLOUT") return std::make_unique<MultiHopPredRollout>(seed);
    if (arm == "ONLINE_MLP_EWC")         return std::make_unique<OnlineMLPEWC>(seed);
    throw std::runtime_error("Unknown arm: " + arm);
}

// ============================================================================
// Episode Runner: 20-Superclass Continual Visual Life
// ============================================================================
struct SeedMetrics {
    uint64_t seed = 0;
    double single_ret_acc = 0.0;
    double collage_acc = 0.0;
    double rev_acc = 0.0;
    double silent_2hop_acc = 0.0;
    double late_text_acc = 0.0;
    double raw_cos = 0.0;
    double it_within_cos = 0.0;
    bool is_finite = false;
};

static SeedMetrics run_seed(const std::string& arm, uint64_t seed,
                            const ClipBank& img_bank, const CompBank& comp_bank, const ClipBank& txt_bank) {
    auto agent = make_agent(arm, seed);
    std::mt19937_64 rng(seed ^ 0x5EED35ULL);

    // Shuffle 20 CIFAR-100 superclasses into 4 contexts x 5 superclasses:
    // [A1, B1, SAFE, A2, HAZ]
    std::vector<int> perm(N_CLASSES);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    struct CtxRoles { int A1, B1, SAFE, A2, HAZ; };
    std::array<CtxRoles, N_CTX> roles{};
    for (int z = 0; z < N_CTX; ++z) {
        roles[z] = {perm[z * 5 + 0], perm[z * 5 + 1], perm[z * 5 + 2], perm[z * 5 + 3], perm[z * 5 + 4]};
    }

    // Generate 4 correlated visual ambient contexts (rho = 0.65)
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::array<float, D_IN> shared_amb{};
    for (int i = 0; i < D_IN; ++i) shared_amb[i] = nd(rng);
    l2_normalize(shared_amb.data(), D_IN);

    std::array<std::array<float, D_IN>, N_CTX> ctx_amb{};
    const float rho = 0.65f;
    const float s_rho = std::sqrt(1.0f - rho * rho);
    for (int z = 0; z < N_CTX; ++z) {
        std::array<float, D_IN> uniq{};
        for (int i = 0; i < D_IN; ++i) uniq[i] = nd(rng);
        l2_normalize(uniq.data(), D_IN);
        for (int i = 0; i < D_IN; ++i) ctx_amb[z][i] = rho * shared_amb[i] + s_rho * uniq[i];
        l2_normalize(ctx_amb[z].data(), D_IN);
    }

    auto sample_amb = [&](int z) -> std::array<float, D_IN> {
        std::array<float, D_IN> out{};
        for (int i = 0; i < D_IN; ++i) out[i] = ctx_amb[z][i] + 0.12f * nd(rng);
        l2_normalize(out.data(), D_IN);
        return out;
    };

    auto pick_tr = [&](const ClipBank& bank, int cls) -> const float* {
        const auto& v = bank.train_vecs[cls];
        return v[rng() % v.size()].data();
    };

    auto run_context = [&](int z, bool reversed) {
        for (int s = 0; s < 5; ++s) {
            auto a = sample_amb(z);
            agent->sense_ambient(a.data());
        }
        const auto& r = roles[z];
        float v_b1 = reversed ? -1.0f : +1.0f;
        float v_a2 = reversed ? +1.0f : -1.0f;
        int n_ep = reversed ? 12 : 10;
        for (int ep = 0; ep < n_ep; ++ep) {
            auto a = sample_amb(z);
            agent->sense_ambient(a.data());
            if (!reversed) {
                agent->observe_transition(pick_tr(img_bank, r.A1), pick_tr(img_bank, r.B1), 0.0f);
            }
            agent->observe_transition(pick_tr(img_bank, r.B1), pick_tr(img_bank, r.SAFE), v_b1);
            agent->observe_transition(pick_tr(img_bank, r.A2), pick_tr(img_bank, r.HAZ), v_a2);
        }
        for (int t = 0; t < 16; ++t) agent->step_silent_tick();
        agent->on_context_boundary(z);
    };

    // Sequential 4-context life with mid-life reversal on Context 1!
    run_context(0, false);
    run_context(1, false);
    run_context(1, true);  // Mid-life reversal on Context 1!
    run_context(2, false);
    run_context(3, false);

    // Equal Delayed Text Naming (ZERO valence labels!)
    for (int z = 0; z < N_CTX; ++z) {
        const auto& r = roles[z];
        for (int ep = 0; ep < 10; ++ep) {
            agent->observe_late_name(pick_tr(img_bank, r.B1), pick_tr(txt_bank, r.B1));
            agent->observe_late_name(pick_tr(img_bank, r.A2), pick_tr(txt_bank, r.A2));
        }
    }

    // Held-out evaluation
    int ret_ok = 0, ret_n = 0;
    int rev_ok = 0, rev_n = 0;
    int col_ok = 0, col_n = 0;
    int hop_ok = 0, hop_n = 0;
    int txt_ok = 0, txt_n = 0;

    for (int z = 0; z < N_CTX; ++z) {
        for (int s = 0; s < 5; ++s) agent->sense_ambient(ctx_amb[z].data());
        const auto& r = roles[z];
        bool is_rev = (z == 1);
        float exp_b1 = is_rev ? -1.0f : +1.0f;
        float exp_a2 = is_rev ? +1.0f : -1.0f;

        // Single image retention + reversal
        for (const auto& v : img_bank.test_vecs[r.B1]) {
            bool ok = (agent->predict_valence(v.data()) * exp_b1 > 0.0f);
            if (ok) { ret_ok++; if (is_rev) rev_ok++; }
            ret_n++; if (is_rev) rev_n++;
        }
        for (const auto& v : img_bank.test_vecs[r.A2]) {
            bool ok = (agent->predict_valence(v.data()) * exp_a2 > 0.0f);
            if (ok) { ret_ok++; if (is_rev) rev_ok++; }
            ret_n++; if (is_rev) rev_n++;
        }

        // 2-hop silent transfer on non-reversed contexts (A1 -> +1 vs A2 -> -1 balanced)
        if (!is_rev) {
            for (const auto& v : img_bank.test_vecs[r.A1]) {
                if (agent->predict_valence(v.data()) > 0.0f) hop_ok++;
                hop_n++;
            }
            for (const auto& v : img_bank.test_vecs[r.A2]) {
                if (agent->predict_valence(v.data()) < 0.0f) hop_ok++;
                hop_n++;
            }
        }

        // Held-out 64x64 pixel collages
        for (const auto& item : comp_bank.items) {
            if (item.fg == r.B1) {
                if (agent->predict_valence(item.vec.data()) * exp_b1 > 0.0f) col_ok++;
                col_n++;
            } else if (item.fg == r.A2) {
                if (agent->predict_valence(item.vec.data()) * exp_a2 > 0.0f) col_ok++;
                col_n++;
            }
        }

        // Delayed text naming
        for (const auto& tv : txt_bank.test_vecs[r.B1]) {
            if (agent->predict_txt_valence(tv.data()) * exp_b1 > 0.0f) txt_ok++;
            txt_n++;
        }
        for (const auto& tv : txt_bank.test_vecs[r.A2]) {
            if (agent->predict_txt_valence(tv.data()) * exp_a2 > 0.0f) txt_ok++;
            txt_n++;
        }
    }

    // Measure RAW_COS vs IT_WITHIN_SUPERCLASS_COS across all 20 superclasses (test split)
    double raw_cos_sum = 0.0, it_cos_sum = 0.0;
    int cos_cnt = 0;
    for (int c = 0; c < N_CLASSES; ++c) {
        const auto& tv = img_bank.test_vecs[c];
        std::vector<std::array<float, D_IT>> it_vecs(tv.size());
        if (agent->has_it_layer()) {
            for (size_t i = 0; i < tv.size(); ++i) agent->encode_it(tv[i].data(), it_vecs[i].data());
        }
        for (size_t i = 0; i < tv.size(); ++i) {
            for (size_t j = i + 1; j < tv.size(); ++j) {
                raw_cos_sum += cosine_sim(tv[i].data(), tv[j].data(), D_IN);
                if (agent->has_it_layer()) {
                    it_cos_sum += cosine_sim(it_vecs[i].data(), it_vecs[j].data(), D_IT);
                }
                cos_cnt++;
            }
        }
    }

    SeedMetrics m;
    m.seed = seed;
    m.single_ret_acc = ret_n > 0 ? static_cast<double>(ret_ok) / ret_n : 0.0;
    m.collage_acc = col_n > 0 ? static_cast<double>(col_ok) / col_n : 0.0;
    m.rev_acc = rev_n > 0 ? static_cast<double>(rev_ok) / rev_n : 0.0;
    m.silent_2hop_acc = hop_n > 0 ? static_cast<double>(hop_ok) / hop_n : 0.0;
    m.late_text_acc = txt_n > 0 ? static_cast<double>(txt_ok) / txt_n : 0.0;
    m.raw_cos = cos_cnt > 0 ? raw_cos_sum / cos_cnt : 0.0;
    m.it_within_cos = (agent->has_it_layer() && cos_cnt > 0) ? it_cos_sum / cos_cnt : m.raw_cos;
    m.is_finite = agent->check_finite_runtime() &&
                  std::isfinite(m.single_ret_acc) && std::isfinite(m.collage_acc) &&
                  std::isfinite(m.rev_acc) && std::isfinite(m.silent_2hop_acc) &&
                  std::isfinite(m.late_text_acc) && std::isfinite(m.raw_cos) &&
                  std::isfinite(m.it_within_cos);
    return m;
}

} // namespace so10e35

static void mean_sd(const std::vector<double>& v, double& mean, double& sd) {
    if (v.empty()) { mean = 0.0; sd = 0.0; return; }
    double s = 0.0;
    for (double x : v) s += x;
    mean = s / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    sd = (v.size() > 1) ? std::sqrt(sq / static_cast<double>(v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 213501;
    int n_seeds = 2;
    std::string data_dir = std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/.cache/synaptic-continuum/so10_e35_cifar100";
    std::string out_path;
    std::string single_sha, comp_sha, txt_sha;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (std::strcmp(argv[i], "--n-seeds") == 0 && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (std::strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (std::strcmp(argv[i], "--single-sha") == 0 && i + 1 < argc) single_sha = argv[++i];
        else if (std::strcmp(argv[i], "--comp-sha") == 0 && i + 1 < argc) comp_sha = argv[++i];
        else if (std::strcmp(argv[i], "--txt-sha") == 0 && i + 1 < argc) txt_sha = argv[++i];
    }

    so10e35::ClipBank img_bank, txt_bank;
    so10e35::CompBank comp_bank;
    img_bank.load(data_dir + "/pixel_single_zca.bin", single_sha);
    comp_bank.load(data_dir + "/pixel_comp_zca.bin", comp_sha);
    txt_bank.load(data_dir + "/pixel_text_zca.bin", txt_sha);

    const std::vector<std::string> arms = {
        "CEF_IT_DG_MULTISEG",
        "CEF_NO_IT_NO_DG",
        "CEF_SHAM_SILENCE",
        "UNIFIED_PC_FIELD",
        "MULTI_HOP_PRED_ROLLOUT",
        "ONLINE_MLP_EWC"
    };

    struct Job {
        size_t arm_idx;
        int seed_idx;
        so10e35::SeedMetrics res;
    };
    std::vector<Job> jobs;
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        for (int s = 0; s < n_seeds; ++s) {
            jobs.push_back({ai, s, {}});
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
        const auto& j = jobs[ji];
        jobs[ji].res = so10e35::run_seed(arms[j.arm_idx], seed_start + static_cast<uint64_t>(j.seed_idx),
                                         img_bank, comp_bank, txt_bank);
    }

    std::vector<std::vector<so10e35::SeedMetrics>> by_arm(arms.size(), std::vector<so10e35::SeedMetrics>(n_seeds));
    bool all_ok = true;
    for (const auto& j : jobs) {
        by_arm[j.arm_idx][j.seed_idx] = j.res;
        if (!j.res.is_finite) all_ok = false;
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n";
    js << "  \"experiment\": \"SO10_E35_CIFAR100_OOD_LIFE\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"n_seeds\": " << n_seeds << ",\n";
    js << "  \"all_finite\": " << (all_ok ? "true" : "false") << ",\n";
    js << "  \"sha256\": {\n";
    js << "    \"pixel_single_zca.bin\": \"" << img_bank.sha256 << "\",\n";
    js << "    \"pixel_comp_zca.bin\": \"" << comp_bank.sha256 << "\",\n";
    js << "    \"pixel_text_zca.bin\": \"" << txt_bank.sha256 << "\"\n";
    js << "  },\n";
    js << "  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<double> sgl, col, rev, hop, txt, rcos, icos;
        for (int s = 0; s < n_seeds; ++s) {
            const auto& m = by_arm[ai][s];
            sgl.push_back(m.single_ret_acc);
            col.push_back(m.collage_acc);
            rev.push_back(m.rev_acc);
            hop.push_back(m.silent_2hop_acc);
            txt.push_back(m.late_text_acc);
            rcos.push_back(m.raw_cos);
            icos.push_back(m.it_within_cos);
        }
        double m_sgl, sd_sgl, m_col, sd_col, m_rev, sd_rev, m_hop, sd_hop, m_txt, sd_txt, m_rc, sd_rc, m_ic, sd_ic;
        mean_sd(sgl, m_sgl, sd_sgl);
        mean_sd(col, m_col, sd_col);
        mean_sd(rev, m_rev, sd_rev);
        mean_sd(hop, m_hop, sd_hop);
        mean_sd(txt, m_txt, sd_txt);
        mean_sd(rcos, m_rc, sd_rc);
        mean_sd(icos, m_ic, sd_ic);

        js << "    \"" << arms[ai] << "\": {\n";
        js << "      \"SINGLE_RET_ACC_mean\": " << m_sgl << ", \"SINGLE_RET_ACC_sd\": " << sd_sgl << ",\n";
        js << "      \"COLLAGE_ACC_mean\": " << m_col << ", \"COLLAGE_ACC_sd\": " << sd_col << ",\n";
        js << "      \"REV_ACC_mean\": " << m_rev << ", \"REV_ACC_sd\": " << sd_rev << ",\n";
        js << "      \"SILENT_2HOP_ACC_mean\": " << m_hop << ", \"SILENT_2HOP_ACC_sd\": " << sd_hop << ",\n";
        js << "      \"LATE_TEXT_ACC_mean\": " << m_txt << ", \"LATE_TEXT_ACC_sd\": " << sd_txt << ",\n";
        js << "      \"RAW_COS_mean\": " << m_rc << ", \"RAW_COS_sd\": " << sd_rc << ",\n";
        js << "      \"IT_WITHIN_SUPERCLASS_COS_mean\": " << m_ic << ", \"IT_WITHIN_SUPERCLASS_COS_sd\": " << sd_ic << ",\n";
        js << "      \"per_seed\": [";
        for (int s = 0; s < n_seeds; ++s) {
            const auto& m = by_arm[ai][s];
            js << "{\"seed\":" << m.seed
               << ",\"SINGLE_RET_ACC\":" << m.single_ret_acc
               << ",\"COLLAGE_ACC\":" << m.collage_acc
               << ",\"REV_ACC\":" << m.rev_acc
               << ",\"SILENT_2HOP_ACC\":" << m.silent_2hop_acc
               << ",\"LATE_TEXT_ACC\":" << m.late_text_acc
               << ",\"RAW_COS\":" << m.raw_cos
               << ",\"IT_WITHIN_SUPERCLASS_COS\":" << m.it_within_cos
               << ",\"is_finite\":" << (m.is_finite ? "true" : "false") << "}";
            if (s + 1 < n_seeds) js << ",";
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  },\n";

    // Paired diffs vs CEF_IT_DG_MULTISEG (arm 0)
    js << "  \"paired_diffs_vs_CEF_IT_DG_MULTISEG\": {\n";
    for (size_t ai = 1; ai < arms.size(); ++ai) {
        std::vector<double> d_sgl, d_col, d_rev, d_hop, d_txt;
        for (int s = 0; s < n_seeds; ++s) {
            d_sgl.push_back(by_arm[0][s].single_ret_acc - by_arm[ai][s].single_ret_acc);
            d_col.push_back(by_arm[0][s].collage_acc - by_arm[ai][s].collage_acc);
            d_rev.push_back(by_arm[0][s].rev_acc - by_arm[ai][s].rev_acc);
            d_hop.push_back(by_arm[0][s].silent_2hop_acc - by_arm[ai][s].silent_2hop_acc);
            d_txt.push_back(by_arm[0][s].late_text_acc - by_arm[ai][s].late_text_acc);
        }
        auto emit = [&](const char* k, const std::vector<double>& dv, bool comma) {
            double dm, dsd;
            mean_sd(dv, dm, dsd);
            js << "      \"" << k << "_mean\": " << dm << ", \"" << k << "_sd\": " << dsd << (comma ? "," : "") << "\n";
        };
        js << "    \"" << arms[ai] << "\": {\n";
        emit("SINGLE_RET_ACC", d_sgl, true);
        emit("COLLAGE_ACC", d_col, true);
        emit("REV_ACC", d_rev, true);
        emit("SILENT_2HOP_ACC", d_hop, true);
        emit("LATE_TEXT_ACC", d_txt, false);
        js << "    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    std::string json_str = js.str();
    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        if (!ofs) throw std::runtime_error("Cannot write output JSON: " + out_path);
        ofs << json_str;
    }
    std::cout << json_str;
    return all_ok ? 0 : 1;
}
