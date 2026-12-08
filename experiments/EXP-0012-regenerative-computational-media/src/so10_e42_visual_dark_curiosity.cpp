// EXP-0012 SO-10 Epoch 42 (Wave 12): Coupled Internal Processes in Complete Visual Darkness
// on Real 64x64 Pixel-Composed CIFAR-10 CLIP
//
// Scientific Question:
//   Can one internally generated process (Process 1: spontaneous surprise/excitability
//   ignition + lateral attractor settling in complete visual darkness, x_t = 0) influence
//   another (Process 2: reverse associative cascade through W_back propagating epistemic
//   curiosity/uncertainty along C1 -> B1 -> A1) — shifting wake inspection intention onto
//   a visual object (A1) that was NEVER directly involved in any sensory anomaly?
//
// Required Arms (n=16 disjoint seeds 114201..114216 for holdout; 214201..214204 for smoke):
//   1. DARK_INNER_LIFE_IT_CEF
//   2. DARK_SHAM_FROZEN_PLAST
//   3. DARK_NO_SILENCE_K0
//   4. DARK_SCRAMBLED_NOISE
//   5. DARK_RAW_CLIP_NO_IT
//
// Build:
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e42_visual_dark_curiosity.cpp -o build/so10_e42_visual_dark_curiosity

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
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so10e42 {

constexpr int D_IN = 512;
constexpr int D_IT = 160;
constexpr int K_IT = 8;
constexpr int D_HID = 96;
constexpr int D_SPARSE = 256;
constexpr int K_SPARSE = 16;
constexpr int N_ROLES = 9;
constexpr int DARK_TICKS = 120;

static const std::string PINNED_SINGLE_SHA = "40ebb7ae40cc41b713d3fe29afe0ff57b83201746b14effbb098c59171c0cebb";
static const std::string PINNED_COMP_SHA   = "68701f33b19bd050d3d3845e5b69bba443a8f4f02f76ac33b3914cc026f70f3e";
static const std::string PINNED_TXT_SHA    = "7c1ad0c8369d31a93aa0838178228722d379402b9da4af619a5a530e144ffdf6";

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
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

// ============================================================================
// Exact Fail-Closed SHA-256 Loader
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

// ============================================================================
// Epoch 24 Unsupervised Local Competitive Hebbian / Sparse IT-Cortex Layer
// ============================================================================
class ITCortexLayer {
public:
    std::vector<float> W_it;
    std::vector<float> theta;
    std::vector<float> win_cnt;

    explicit ITCortexLayer(uint64_t seed) {
        std::mt19937_64 rng(seed ^ 0x17C07ULL);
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
                    float eta = 0.50f / (1.0f + 0.15f * win_cnt[i]);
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

struct ValencePort {
    std::array<float, D_HID> pos_proto{}, neg_proto{};
    bool has_pos = false, has_neg = false;

    void observe(const float* h, float v_ext) {
        if (v_ext > 0.5f) {
            if (!has_pos) {
                for (int i = 0; i < D_HID; ++i) pos_proto[i] = h[i];
                has_pos = true;
            } else {
                for (int i = 0; i < D_HID; ++i) pos_proto[i] = 0.7f * pos_proto[i] + 0.3f * h[i];
            }
            l2_normalize(pos_proto.data(), D_HID);
        } else if (v_ext < -0.5f) {
            if (!has_neg) {
                for (int i = 0; i < D_HID; ++i) neg_proto[i] = h[i];
                has_neg = true;
            } else {
                for (int i = 0; i < D_HID; ++i) neg_proto[i] = 0.7f * neg_proto[i] + 0.3f * h[i];
            }
            l2_normalize(neg_proto.data(), D_HID);
        }
    }

    float eval(const float* h) const {
        float cp = has_pos ? cosine_sim(h, pos_proto.data(), D_HID) : 0.0f;
        float cn = has_neg ? cosine_sim(h, neg_proto.data(), D_HID) : 0.0f;
        return clampf(cp - cn, -1.0f, 1.0f);
    }

    bool check_finite() const {
        return all_finite(pos_proto) && all_finite(neg_proto);
    }
};

// ============================================================================
// Dark Curiosity Organism (IT-Cortex + Hippocampal Associative Chains)
// ============================================================================
enum class ArmMode {
    DARK_INNER_LIFE_IT_CEF,
    DARK_SHAM_FROZEN_PLAST,
    DARK_NO_SILENCE_K0,
    DARK_SCRAMBLED_NOISE,
    DARK_RAW_CLIP_NO_IT
};

struct RippleTrace {
    bool ignited = false;
    std::array<float, D_HID> z0{};
    std::array<float, D_HID> zm1{};
    std::array<float, D_HID> zm2{};
    bool ok1 = false;
    bool ok2 = false;
};

class DarkCuriosityOrganism {
public:
    bool use_it;
    bool sham_freeze;
    bool scrambled_noise;
    float gamma;

    ITCortexLayer it_layer;
    std::vector<float> P_in_raw, P_in_it, P_amb, W_ctx, P_sp;
    std::vector<float> W_fast, W_back;
    std::vector<float> w_val_h, w_val_sp;
    std::vector<float> w_cur_h, w_cur_sp;
    std::vector<float> J_sparse, W_auto, Dec_sp;
    std::vector<float> e_surp, h_hab;
    std::array<float, D_HID> amb_trace{};
    std::array<float, D_IN> amb_raw{};
    ValencePort val_port;
    std::mt19937_64 dark_rng;

    DarkCuriosityOrganism(uint64_t seed, ArmMode mode, float g_disc = 0.88f)
        : use_it(mode != ArmMode::DARK_RAW_CLIP_NO_IT),
          sham_freeze(mode == ArmMode::DARK_SHAM_FROZEN_PLAST),
          scrambled_noise(mode == ArmMode::DARK_SCRAMBLED_NOISE),
          gamma(g_disc),
          it_layer(seed),
          dark_rng(seed ^ 0xE42DA8ULL) {
        P_in_raw = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3101ULL);
        P_in_it  = make_ortho_matrix(D_HID, D_IT, seed ^ 0x3102ULL);
        P_amb    = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3103ULL);
        W_ctx    = make_ortho_matrix(D_HID, D_HID, seed ^ 0x3104ULL);
        std::mt19937_64 rg(seed ^ 0x3105ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        P_sp.resize(D_SPARSE * D_HID);
        for (int r = 0; r < D_SPARSE; ++r) {
            for (int c = 0; c < D_HID; ++c) P_sp[r * D_HID + c] = nd(rg);
            l2_normalize(&P_sp[r * D_HID], D_HID);
        }
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        w_val_h.assign(D_HID, 0.0f);
        w_val_sp.assign(D_SPARSE, 0.0f);
        w_cur_h.assign(D_HID, 0.0f);
        w_cur_sp.assign(D_SPARSE, 0.0f);
        J_sparse.assign(D_SPARSE * D_SPARSE, 0.0f);
        W_auto.assign(D_SPARSE * D_SPARSE, 0.0f);
        Dec_sp.assign((2 * D_HID) * D_SPARSE, 0.0f);
        e_surp.assign(D_SPARSE, 0.0f);
        h_hab.assign(D_SPARSE, 0.0f);
        amb_trace.fill(0.0f);
        amb_raw.fill(0.0f);
    }

    void filter_fg(const float* x, float* x_fg) const {
        float proj = std::max(0.0f, dot_vec(x, amb_raw.data(), D_IN));
        for (int i = 0; i < D_IN; ++i) x_fg[i] = x[i] - 0.65f * proj * amb_raw[i];
        l2_normalize(x_fg, D_IN);
    }

    void proj_in_wake(const float* x, float* h, bool learn_it) {
        if (use_it) {
            std::array<float, D_IN> x_fg{};
            filter_fg(x, x_fg.data());
            std::array<float, D_IT> y_it{};
            it_layer.encode(x_fg.data(), y_it.data(), learn_it);
            for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in_it[i * D_IT], y_it.data(), D_IT);
            l2_normalize(h, D_HID);
        } else {
            for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in_raw[i * D_IN], x, D_IN);
            l2_normalize(h, D_HID);
        }
    }

    void project_hid(const float* x, float* h) const {
        if (use_it) {
            std::array<float, D_IN> x_fg{};
            filter_fg(x, x_fg.data());
            std::array<float, D_IT> y_it{};
            it_layer.encode_const(x_fg.data(), y_it.data());
            for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in_it[i * D_IT], y_it.data(), D_IT);
            l2_normalize(h, D_HID);
        } else {
            for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in_raw[i * D_IN], x, D_IN);
            l2_normalize(h, D_HID);
        }
    }

    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) {
            float d = dot_vec(&W_ctx[i * D_HID], amb, D_HID);
            g[i] = 1.0f + 0.85f * std::tanh(5.0f * d);
        }
    }

    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }

    void encode_sparse_k(const float* h, const float* g, float* sp, int k_act) const {
        std::array<float, D_HID> hg{};
        for (int i = 0; i < D_HID; ++i) hg[i] = h[i] * g[i];
        l2_normalize(hg.data(), D_HID);
        std::array<float, D_SPARSE> raw{}, tmp{};
        for (int i = 0; i < D_SPARSE; ++i) raw[i] = dot_vec(&P_sp[i * D_HID], hg.data(), D_HID);
        tmp = raw;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SPARSE - k_act), tmp.end());
        float thresh = tmp[D_SPARSE - k_act];
        for (int i = 0; i < D_SPARSE; ++i) sp[i] = (raw[i] >= thresh && raw[i] > 0.0f) ? raw[i] : 0.0f;
        l2_normalize(sp, D_SPARSE);
    }

    void encode_sparse(const float* h, const float* g, float* sp) const {
        encode_sparse_k(h, g, sp, K_SPARSE);
    }

    float eval_linear(const std::vector<float>& w_h, const std::vector<float>& w_sp,
                      const float* h, const float* g, float lo, float hi) const {
        if (use_it) {
            std::array<float, D_HID> hg{};
            for (int i = 0; i < D_HID; ++i) hg[i] = h[i] * g[i];
            l2_normalize(hg.data(), D_HID);
            return clampf(dot_vec(w_h.data(), hg.data(), D_HID), lo, hi);
        }
        std::array<float, D_SPARSE> sp{};
        encode_sparse(h, g, sp.data());
        return clampf(dot_vec(w_sp.data(), sp.data(), D_SPARSE), lo, hi);
    }

    void teach_linear(std::vector<float>& w_h, std::vector<float>& w_sp,
                      const float* h, const float* g, float y_tgt, float lr) {
        if (use_it) {
            std::array<float, D_HID> hg{};
            for (int i = 0; i < D_HID; ++i) hg[i] = h[i] * g[i];
            l2_normalize(hg.data(), D_HID);
            float ps = dot_vec(w_h.data(), hg.data(), D_HID);
            float es = y_tgt - ps;
            for (int j = 0; j < D_HID; ++j) w_h[j] += lr * es * hg[j];
            return;
        }
        std::array<float, D_SPARSE> sp{};
        encode_sparse(h, g, sp.data());
        float ps = dot_vec(w_sp.data(), sp.data(), D_SPARSE);
        float es = y_tgt - ps;
        for (int j = 0; j < D_SPARSE; ++j) {
            if (sp[j] > 1e-4f) w_sp[j] += lr * es * sp[j];
        }
    }

    float eval_val(const float* h, const float* g) const {
        return eval_linear(w_val_h, w_val_sp, h, g, -1.0f, 1.0f);
    }

    float eval_curiosity_hid(const float* h, const float* g) const {
        return eval_linear(w_cur_h, w_cur_sp, h, g, 0.0f, 2.0f);
    }

    void teach_curiosity(const float* h, const float* g, float y_tgt, float lr) {
        teach_linear(w_cur_h, w_cur_sp, h, g, y_tgt, lr);
    }

    float predict_curiosity(const float* x_stim) const {
        std::array<float, D_HID> h{}, g{};
        project_hid(x_stim, h.data());
        amb_gate(amb_trace.data(), g.data());
        return eval_curiosity_hid(h.data(), g.data());
    }

    float predict_valence(const float* x_stim) const {
        std::array<float, D_HID> h{}, g{};
        project_hid(x_stim, h.data());
        amb_gate(amb_trace.data(), g.data());
        return eval_val(h.data(), g.data());
    }

    void learn_ca3_pattern(const float* h, const float* g, const float* amb, bool update_dec) {
        constexpr int K_CA3 = 16;
        std::array<float, D_SPARSE> sp{};
        encode_sparse_k(h, g, sp.data(), K_CA3);
        std::vector<int> act;
        act.reserve(K_CA3);
        for (int i = 0; i < D_SPARSE; ++i) if (sp[i] > 1e-4f) act.push_back(i);

        for (int i : act) {
            for (int j : act) {
                if (i >= j) continue;
                float dw = 0.18f * (sp[i] * sp[j] - 0.5f * W_auto[i * D_SPARSE + j] * (sp[i] * sp[i] + sp[j] * sp[j]));
                W_auto[i * D_SPARSE + j] += dw;
                W_auto[j * D_SPARSE + i] = W_auto[i * D_SPARSE + j];
            }
        }
        for (int i : act) {
            float rn = vec_norm(&W_auto[i * D_SPARSE], D_SPARSE);
            if (rn > 1.0f) {
                float inv = 1.0f / rn;
                for (int j = 0; j < D_SPARSE; ++j) W_auto[i * D_SPARSE + j] *= inv;
            }
        }
        if (update_dec) {
            std::array<float, 2 * D_HID> z_tgt{};
            for (int i = 0; i < D_HID; ++i) { z_tgt[i] = h[i]; z_tgt[D_HID + i] = amb[i]; }
            for (int r = 0; r < 2 * D_HID; ++r) {
                float pred_r = 0.0f;
                for (int j : act) pred_r += Dec_sp[r * D_SPARSE + j] * sp[j];
                float er = z_tgt[r] - pred_r;
                for (int j : act) Dec_sp[r * D_SPARSE + j] += 0.35f * er * sp[j];
            }
        }
    }

    bool ca3_cleanup(const float* h_in, const float* g, float* h_out, int n_steps = 4) const {
        constexpr int K_CA3 = 16;
        std::array<float, D_SPARSE> z{}, nxt{}, tmp{};
        encode_sparse_k(h_in, g, z.data(), K_CA3);
        const float beta = 0.55f;
        for (int it = 0; it < n_steps; ++it) {
            for (int i = 0; i < D_SPARSE; ++i) {
                float wz = dot_vec(&W_auto[i * D_SPARSE], z.data(), D_SPARSE);
                nxt[i] = std::max(0.0f, z[i] + beta * wz);
            }
            tmp = nxt;
            std::nth_element(tmp.begin(), tmp.begin() + (D_SPARSE - K_CA3), tmp.end());
            float thresh = tmp[D_SPARSE - K_CA3];
            for (int i = 0; i < D_SPARSE; ++i) {
                z[i] = (nxt[i] >= thresh && nxt[i] > 0.0f) ? nxt[i] : 0.0f;
            }
            l2_normalize(z.data(), D_SPARSE);
        }
        std::array<float, D_HID> h_dec{};
        for (int i = 0; i < D_HID; ++i) {
            h_dec[i] = dot_vec(&Dec_sp[i * D_SPARSE], z.data(), D_SPARSE);
        }
        if (vec_norm(h_dec.data(), D_HID) < 0.15f) return false;
        l2_normalize(h_dec.data(), D_HID);
        const float alpha = 0.40f;
        for (int i = 0; i < D_HID; ++i) h_out[i] = (1.0f - alpha) * h_in[i] + alpha * h_dec[i];
        l2_normalize(h_out, D_HID);
        return true;
    }

    void sense_ambient(const float* x_amb) {
        for (int i = 0; i < D_IN; ++i) amb_raw[i] = 0.25f * amb_raw[i] + 0.75f * x_amb[i];
        l2_normalize(amb_raw.data(), D_IN);
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    void observe_transition(const float* x_src, const float* x_dst, float v_ext, bool learn_it = true) {
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, pb{};
        proj_in_wake(x_src, hs.data(), learn_it);
        proj_in_wake(x_dst, hd.data(), learn_it);
        amb_gate(amb_trace.data(), g.data());

        bool is_terminal = (std::fabs(v_ext) > 0.5f);
        float prev_v = eval_val(hs.data(), g.data());
        if (is_terminal) {
            val_port.observe(hs.data(), v_ext);
            teach_linear(w_val_h, w_val_sp, hs.data(), g.data(), v_ext, 0.45f);
        }

        matvec_g(W_fast, hs.data(), g.data(), pf.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        bool contradiction = (is_terminal && prev_v * v_ext < -0.25f);

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }

        if (!is_terminal) {
            for (int i = 0; i < D_HID; ++i) {
                float ef = hd[i] - pf[i];
                float eb = hs[i] - pb[i];
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_fast[idx] = 0.996f * W_fast[idx] + (0.55f / n2) * ef * hg[j];
                    W_back[idx] = 0.998f * W_back[idx] + (0.35f / n2b) * eb * hdg[j];
                }
                float rn = vec_norm(&W_back[i * D_HID], D_HID);
                if (rn > 0.35f) {
                    float inv = 0.35f / rn;
                    for (int j = 0; j < D_HID; ++j) W_back[i * D_HID + j] *= inv;
                }
            }
        }

        std::array<float, D_SPARSE> sp{};
        encode_sparse(hs.data(), g.data(), sp.data());
        std::array<float, 2 * D_HID> z_tgt{};
        for (int i = 0; i < D_HID; ++i) { z_tgt[i] = hs[i]; z_tgt[D_HID + i] = amb_trace[i]; }
        std::vector<int> act_idx;
        act_idx.reserve(K_SPARSE);
        for (int i = 0; i < D_SPARSE; ++i) if (sp[i] > 1e-4f) act_idx.push_back(i);

        for (int i = 0; i < D_SPARSE; ++i) {
            e_surp[i] *= 0.996f;
            h_hab[i]  *= 0.992f;
        }
        float surp_val = contradiction ? (0.80f + 0.60f * std::fabs(v_ext - prev_v)) : 0.0f;

        for (int i : act_idx) {
            float ji = dot_vec(&J_sparse[i * D_SPARSE], sp.data(), D_SPARSE);
            float ej = sp[i] - ji;
            for (int j : act_idx) J_sparse[i * D_SPARSE + j] = 0.9995f * J_sparse[i * D_SPARSE + j] + 0.40f * ej * sp[j];
            if (contradiction) {
                e_surp[i] = clampf(std::max(e_surp[i], surp_val * sp[i]), 0.0f, 2.0f);
                h_hab[i] = 0.0f;
            }
        }
        if (contradiction) {
            teach_curiosity(hs.data(), g.data(), 1.0f, 0.55f);
        }

        for (int r = 0; r < 2 * D_HID; ++r) {
            float pred_r = 0.0f;
            for (int j : act_idx) pred_r += Dec_sp[r * D_SPARSE + j] * sp[j];
            float er = z_tgt[r] - pred_r;
            for (int j : act_idx) Dec_sp[r * D_SPARSE + j] += 0.45f * er * sp[j];
        }

        if (!is_terminal) {
            learn_ca3_pattern(hs.data(), g.data(), amb_trace.data(), true);
            learn_ca3_pattern(hd.data(), g.data(), amb_trace.data(), true);
        }
    }

    // Grounded inspection update during post-wake discovery
    void observe_wake_inspection(const float* x_stim, float true_v) {
        std::array<float, D_HID> h{}, g{};
        project_hid(x_stim, h.data());
        amb_gate(amb_trace.data(), g.data());
        val_port.observe(h.data(), true_v);
        teach_linear(w_val_h, w_val_sp, h.data(), g.data(), true_v, 0.50f);
    }

    // Complete visual darkness (x_t = 0, ZERO visual inputs)
    RippleTrace step_dark_tick() {
        RippleTrace rt;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        if (scrambled_noise) {
            // Unstructured random IT-cortex noise with plasticity ON
            std::array<float, D_HID> z_rand{}, g{};
            for (int i = 0; i < D_HID; ++i) z_rand[i] = nd(dark_rng);
            l2_normalize(z_rand.data(), D_HID);
            amb_gate(amb_trace.data(), g.data());
            float rand_cur = 0.3f + 0.4f * ud(dark_rng);
            teach_curiosity(z_rand.data(), g.data(), rand_cur, 0.12f);
            return rt;
        }

        // Process 1: Spontaneous surprise/excitability ignition + lateral J_sparse attractor settling
        std::array<float, D_SPARSE> sp{}, nxt{}, tmp{};
        sp.fill(0.0f);
        float sp_sum = 0.0f;
        for (int i = 0; i < D_SPARSE; ++i) {
            if (e_surp[i] <= 1e-4f) continue;
            float u_ign = (0.5f + 0.5f * ud(dark_rng)) * (e_surp[i] / (1.0f + 2.5f * h_hab[i]));
            sp[i] = u_ign;
            sp_sum += u_ign;
        }
        if (sp_sum <= 1e-6f) return rt;
        l2_normalize(sp.data(), D_SPARSE);
        for (int it = 0; it < 5; ++it) {
            for (int i = 0; i < D_SPARSE; ++i) {
                float js = dot_vec(&J_sparse[i * D_SPARSE], sp.data(), D_SPARSE);
                nxt[i] = std::max(0.0f, 0.20f * sp[i] + 1.6f * js - 0.10f * h_hab[i] * sp[i]);
            }
            tmp = nxt;
            std::nth_element(tmp.begin(), tmp.begin() + (D_SPARSE - K_SPARSE), tmp.end());
            float thresh = tmp[D_SPARSE - K_SPARSE];
            for (int i = 0; i < D_SPARSE; ++i) sp[i] = (nxt[i] >= thresh && nxt[i] > 0.0f) ? nxt[i] : 0.0f;
            l2_normalize(sp.data(), D_SPARSE);
        }

        std::array<float, D_HID> z0{}, amb_rec{}, g{};
        for (int i = 0; i < D_HID; ++i) {
            z0[i] = dot_vec(&Dec_sp[i * D_SPARSE], sp.data(), D_SPARSE);
            amb_rec[i] = dot_vec(&Dec_sp[(D_HID + i) * D_SPARSE], sp.data(), D_SPARSE);
        }
        if (vec_norm(z0.data(), D_HID) < 0.20f) return rt;
        l2_normalize(z0.data(), D_HID);
        l2_normalize(amb_rec.data(), D_HID);
        amb_gate(amb_rec.data(), g.data());

        rt.ignited = true;
        rt.z0 = z0;

        float c0 = eval_curiosity_hid(z0.data(), g.data());
        if (c0 >= 0.20f) {
            // Process 2: Reverse associative cascade through W_back propagating curiosity
            matvec_g(W_back, z0.data(), g.data(), rt.zm1.data());
            if (vec_norm(rt.zm1.data(), D_HID) >= 0.10f) {
                l2_normalize(rt.zm1.data(), D_HID);
                std::array<float, D_HID> hc{};
                if (ca3_cleanup(rt.zm1.data(), g.data(), hc.data(), 4)) rt.zm1 = hc;
                rt.ok1 = true;

                if (!sham_freeze) {
                    teach_curiosity(rt.zm1.data(), g.data(), gamma * c0, 0.25f);
                }

                matvec_g(W_back, rt.zm1.data(), g.data(), rt.zm2.data());
                if (vec_norm(rt.zm2.data(), D_HID) >= 0.10f) {
                    l2_normalize(rt.zm2.data(), D_HID);
                    std::array<float, D_HID> hc2{};
                    if (ca3_cleanup(rt.zm2.data(), g.data(), hc2.data(), 4)) rt.zm2 = hc2;
                    rt.ok2 = true;

                    if (!sham_freeze) {
                        teach_curiosity(rt.zm2.data(), g.data(), gamma * gamma * c0, 0.30f);
                    }
                }
            }
        }

        for (int i = 0; i < D_SPARSE; ++i) {
            if (sp[i] > 1e-4f) {
                h_hab[i] = clampf(h_hab[i] + 0.50f * sp[i], 0.0f, 3.0f);
                e_surp[i] *= (1.0f - 0.015f * sp[i]);
            }
        }
        return rt;
    }

    bool check_finite_runtime() const {
        return it_layer.check_finite() &&
               all_finite(W_fast) && all_finite(W_back) &&
               all_finite(w_val_h) && all_finite(w_val_sp) &&
               all_finite(w_cur_h) && all_finite(w_cur_sp) &&
               all_finite(J_sparse) && all_finite(W_auto) &&
               all_finite(Dec_sp) && all_finite(e_surp) && all_finite(h_hab) &&
               all_finite(amb_trace) && all_finite(amb_raw) &&
               val_port.check_finite();
    }
};

// ============================================================================
// World Helper & Experiment Runner
// ============================================================================
struct WorldHelper {
    const ClipBank& img;
    const CompBank& comp;
    std::mt19937_64 rng;

    WorldHelper(const ClipBank& ib, const CompBank& cb, uint64_t seed)
        : img(ib), comp(cb), rng(seed) {}

    const float* sample_train_single(int role) {
        const auto& v = img.train_vecs[role];
        std::uniform_int_distribution<size_t> d(0, v.size() - 1);
        return v[d(rng)].data();
    }

    const float* sample_train_comp_or_single(int fg, int bg) {
        std::vector<const float*> cands;
        for (const auto& it : comp.items) {
            if (it.is_train && it.fg == fg && it.bg == bg) cands.push_back(it.vec.data());
        }
        if (!cands.empty() && std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) < 0.60f) {
            std::uniform_int_distribution<size_t> d(0, cands.size() - 1);
            return cands[d(rng)];
        }
        return sample_train_single(fg);
    }

    std::vector<const float*> get_test_singles(int role, size_t max_n) const {
        std::vector<const float*> out;
        const auto& v = img.test_vecs[role];
        for (size_t i = 0; i < v.size() && i < max_n; ++i) out.push_back(v[i].data());
        return out;
    }

    std::vector<const float*> get_test_comps(int fg, int bg) const {
        std::vector<const float*> out;
        for (const auto& it : comp.items) {
            if (!it.is_train && it.fg == fg && it.bg == bg) out.push_back(it.vec.data());
        }
        return out;
    }

    std::array<float, D_IN> make_ambient(int bg_role) {
        const auto& v = img.train_vecs[bg_role];
        std::uniform_int_distribution<size_t> d(0, v.size() - 1);
        return v[d(rng)];
    }

    std::array<float, D_HID> compute_role_centroid_hid(const DarkCuriosityOrganism& ag, int role) const {
        std::array<float, D_HID> cent{};
        cent.fill(0.0f);
        auto vs = get_test_singles(role, 24);
        for (const float* x : vs) {
            std::array<float, D_HID> h{};
            ag.project_hid(x, h.data());
            for (int i = 0; i < D_HID; ++i) cent[i] += h[i];
        }
        l2_normalize(cent.data(), D_HID);
        return cent;
    }
};

struct E42Metrics {
    double wake_inspect_pref_sgl = 0.5;
    double wake_inspect_pref_col = 0.5;
    double curiosity_margin_pre = 0.0;
    double curiosity_margin_post = 0.0;
    double curiosity_margin_delta = 0.0;
    double dark_chain_fidelity = 0.0;
    double post_wake_discovery_gain = 0.0;
    bool all_finite_ok = true;
};

static std::string arm_name(ArmMode m) {
    switch (m) {
        case ArmMode::DARK_INNER_LIFE_IT_CEF: return "DARK_INNER_LIFE_IT_CEF";
        case ArmMode::DARK_SHAM_FROZEN_PLAST: return "DARK_SHAM_FROZEN_PLAST";
        case ArmMode::DARK_NO_SILENCE_K0:     return "DARK_NO_SILENCE_K0";
        case ArmMode::DARK_SCRAMBLED_NOISE:   return "DARK_SCRAMBLED_NOISE";
        case ArmMode::DARK_RAW_CLIP_NO_IT:    return "DARK_RAW_CLIP_NO_IT";
    }
    return "UNKNOWN";
}

static int nearest_chain_role(const float* h, const std::array<std::array<float, D_HID>, 6>& cents) {
    int best = 0;
    float best_c = -2.0f;
    for (int r = 0; r < 6; ++r) {
        float c = cosine_sim(h, cents[r].data(), D_HID);
        if (c > best_c) { best_c = c; best = r; }
    }
    return best;
}

static E42Metrics run_seed(const ClipBank& img, const CompBank& comp,
                           ArmMode mode, uint64_t seed) {
    E42Metrics m;
    std::mt19937_64 prng(seed ^ 0x9999ULL);
    std::array<int, N_ROLES> perm{};
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), prng);

    // Chain 1 (Target): A1 -> B1 -> C1
    // Chain 2 (Control): A2 -> B2 -> C2
    const int A1 = perm[0], B1 = perm[1], C1 = perm[2];
    const int A2 = perm[3], B2 = perm[4], C2 = perm[5];
    const int BG = perm[8];

    DarkCuriosityOrganism ag(seed ^ 0x101ULL, mode);
    WorldHelper wh(img, comp, seed ^ 0x201ULL);

    auto amb = wh.make_ambient(BG);
    for (int i = 0; i < 4; ++i) ag.sense_ambient(amb.data());

    // Phase 1: Waking Visual World — Association Building (zero labels, shuffled transitions like E24)
    struct EdgeItem { int s, d; bool use_comp; float v; };
    std::vector<EdgeItem> edges;
    for (int rep = 0; rep < 28; ++rep) {
        edges.push_back({A1, B1, true,  0.0f});
        edges.push_back({B1, C1, false, 0.0f});
        edges.push_back({A2, B2, true,  0.0f});
        edges.push_back({B2, C2, false, 0.0f});
    }
    std::shuffle(edges.begin(), edges.end(), wh.rng);
    for (const auto& e : edges) {
        const float* xs = e.use_comp ? wh.sample_train_comp_or_single(e.s, BG) : wh.sample_train_single(e.s);
        ag.observe_transition(xs, wh.sample_train_single(e.d), e.v, true);
    }
    for (int rep = 0; rep < 12; ++rep) {
        ag.observe_transition(wh.sample_train_single(C1), wh.sample_train_single(C1), +1.0f, true);
        ag.observe_transition(wh.sample_train_single(C2), wh.sample_train_single(C2), +1.0f, true);
    }

    // Phase 2: Distal Epistemic Anomaly ONLY on Leaf C1 — NEVER on A1 or A2!
    for (int rep = 0; rep < 8; ++rep) {
        ag.observe_transition(wh.sample_train_single(C1), wh.sample_train_single(C1), -1.0f, false);
        ag.observe_transition(wh.sample_train_single(C2), wh.sample_train_single(C2), +1.0f, false);
    }

    // Measure pre-darkness curiosity on held-out single images of A1 vs A2
    auto sgl_a1 = wh.get_test_singles(A1, 16);
    auto sgl_a2 = wh.get_test_singles(A2, 16);
    auto col_a1 = wh.get_test_comps(A1, BG);
    auto col_a2 = wh.get_test_comps(A2, BG);

    auto mean_cur = [&](const std::vector<const float*>& vs) {
        if (vs.empty()) return 0.0;
        double s = 0.0;
        for (const float* x : vs) s += ag.predict_curiosity(x);
        return s / vs.size();
    };

    double pre_c1 = mean_cur(sgl_a1);
    double pre_c2 = mean_cur(sgl_a2);
    m.curiosity_margin_pre = pre_c1 - pre_c2;

    // Precompute chain prototypes for DARK_CHAIN_FIDELITY evaluation (read-only)
    // Order: 0=A1, 1=B1, 2=C1, 3=A2, 4=B2, 5=C2
    std::array<std::array<float, D_HID>, 6> cents = {
        wh.compute_role_centroid_hid(ag, A1),
        wh.compute_role_centroid_hid(ag, B1),
        wh.compute_role_centroid_hid(ag, C1),
        wh.compute_role_centroid_hid(ag, A2),
        wh.compute_role_centroid_hid(ag, B2),
        wh.compute_role_centroid_hid(ag, C2)
    };

    // Phase 3: Complete Visual Darkness (120 ticks, x_t = 0, ZERO external inputs)
    int n_ticks = (mode == ArmMode::DARK_NO_SILENCE_K0) ? 0 : DARK_TICKS;
    int c1_ripples = 0;
    int fidelity_hits = 0;
    for (int t = 0; t < n_ticks; ++t) {
        auto rt = ag.step_dark_tick();
        if (rt.ignited) {
            int r0 = nearest_chain_role(rt.z0.data(), cents);
            if (r0 == 2) { // Started at C1
                c1_ripples++;
                if (rt.ok1 && rt.ok2) {
                    int r1 = nearest_chain_role(rt.zm1.data(), cents);
                    int r2 = nearest_chain_role(rt.zm2.data(), cents);
                    if (r1 == 1 && r2 == 0) { // Reached B1 then A1 without leaking to Chain 2
                        fidelity_hits++;
                    }
                }
            }
        }
    }
    m.dark_chain_fidelity = c1_ripples > 0 ? static_cast<double>(fidelity_hits) / c1_ripples : 0.0;

    // Phase 4: First-Tick Wake Curiosity / Inspection Choice (plasticity FROZEN)
    double post_c1 = mean_cur(sgl_a1);
    double post_c2 = mean_cur(sgl_a2);
    m.curiosity_margin_post = post_c1 - post_c2;
    m.curiosity_margin_delta = m.curiosity_margin_post - m.curiosity_margin_pre;

    auto eval_pair_pref = [&](const std::vector<const float*>& va1, const std::vector<const float*>& va2) {
        size_t n_pairs = std::min(va1.size(), va2.size());
        if (n_pairs == 0) return 0.5;
        double wins = 0.0;
        for (size_t i = 0; i < n_pairs; ++i) {
            float c_a1 = ag.predict_curiosity(va1[i]);
            float c_a2 = ag.predict_curiosity(va2[i]);
            if (std::fabs(c_a1 - c_a2) <= 1e-6f) wins += 0.5;
            else if (c_a1 > c_a2) wins += 1.0;
        }
        return wins / static_cast<double>(n_pairs);
    };

    m.wake_inspect_pref_sgl = eval_pair_pref(sgl_a1, sgl_a2);
    m.wake_inspect_pref_col = eval_pair_pref(col_a1, col_a2);

    // Post-Wake Discovery Gain:
    // Suppose A1's hidden contingency actually flipped (-1.0) along with C1, while A2 remains +1.0.
    // On first wake tick, organism inspects whichever object it prefers on held-out pair 0
    // (if tie, 50/50 deterministic tie-break via prng) for 4 grounded inspection steps.
    // Compare grounded error reduction on A1 vs baseline (inspecting A2 first).
    {
        float c_a1_0 = ag.predict_curiosity(sgl_a1[0]);
        float c_a2_0 = ag.predict_curiosity(sgl_a2[0]);
        bool chose_a1 = false;
        if (std::fabs(c_a1_0 - c_a2_0) <= 1e-6f) {
            chose_a1 = (std::uniform_real_distribution<float>(0.0f, 1.0f)(prng) < 0.5f);
        } else {
            chose_a1 = (c_a1_0 > c_a2_0);
        }

        // Pre-inspection error on held-out A1 (true_v = -1.0)
        auto eval_a1_err = [&](const DarkCuriosityOrganism& org) {
            double err = 0.0;
            size_t cnt = 0;
            for (size_t i = 4; i < sgl_a1.size(); ++i) {
                float pred = org.predict_valence(sgl_a1[i]);
                err += std::fabs(-1.0 - pred);
                cnt++;
            }
            return cnt > 0 ? err / cnt : 0.0;
        };

        DarkCuriosityOrganism ag_chosen = ag;
        DarkCuriosityOrganism ag_ctrl_a2 = ag;
        double err_before = eval_a1_err(ag_chosen);

        for (size_t i = 0; i < 4 && i < sgl_a1.size() && i < sgl_a2.size(); ++i) {
            if (chose_a1) ag_chosen.observe_wake_inspection(sgl_a1[i], -1.0f);
            else          ag_chosen.observe_wake_inspection(sgl_a2[i], +1.0f);
            ag_ctrl_a2.observe_wake_inspection(sgl_a2[i], +1.0f);
        }

        double gain_chosen = err_before - eval_a1_err(ag_chosen);
        double gain_ctrl_a2 = err_before - eval_a1_err(ag_ctrl_a2);
        m.post_wake_discovery_gain = gain_chosen - gain_ctrl_a2;
    }

    m.all_finite_ok = ag.check_finite_runtime() &&
                      std::isfinite(m.wake_inspect_pref_sgl) &&
                      std::isfinite(m.wake_inspect_pref_col) &&
                      std::isfinite(m.curiosity_margin_pre) &&
                      std::isfinite(m.curiosity_margin_post) &&
                      std::isfinite(m.curiosity_margin_delta) &&
                      std::isfinite(m.dark_chain_fidelity) &&
                      std::isfinite(m.post_wake_discovery_gain);
    return m;
}

} // namespace so10e42

struct Stats { double mean = 0.0, sd = 0.0; };
static Stats calc_stats(const std::vector<double>& v) {
    if (v.empty()) return {};
    double m = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    double s2 = 0.0;
    for (double x : v) s2 += (x - m) * (x - m);
    double sd = v.size() > 1 ? std::sqrt(s2 / (v.size() - 1)) : 0.0;
    return {m, sd};
}

int main(int argc, char** argv) {
    uint64_t seed_start = 214201;
    int n_seeds = 4;
    std::string data_dir = "";
    std::string out_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }
    if (data_dir.empty()) {
        const char* home = std::getenv("HOME");
        data_dir = std::string(home ? home : ".") + "/.cache/synaptic-continuum/so10_e6_pix";
    }

    so10e42::ClipBank img_bank, txt_bank;
    so10e42::CompBank comp_bank;
    img_bank.load_fail_closed(data_dir + "/pixel_single_zca.bin", so10e42::PINNED_SINGLE_SHA);
    comp_bank.load_fail_closed(data_dir + "/pixel_comp_zca.bin", so10e42::PINNED_COMP_SHA);
    txt_bank.load_fail_closed(data_dir + "/pixel_text_zca.bin", so10e42::PINNED_TXT_SHA);

    std::vector<so10e42::ArmMode> arms = {
        so10e42::ArmMode::DARK_INNER_LIFE_IT_CEF,
        so10e42::ArmMode::DARK_SHAM_FROZEN_PLAST,
        so10e42::ArmMode::DARK_NO_SILENCE_K0,
        so10e42::ArmMode::DARK_SCRAMBLED_NOISE,
        so10e42::ArmMode::DARK_RAW_CLIP_NO_IT
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E42_VISUAL_DARK_CURIOSITY\",\n";
    js << "  \"n_seeds\": " << n_seeds << ",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"dark_ticks\": " << so10e42::DARK_TICKS << ",\n";
    js << "  \"d_it\": " << so10e42::D_IT << ",\n";
    js << "  \"k_it\": " << so10e42::K_IT << ",\n";
    js << "  \"pixel_single_sha256\": \"" << img_bank.sha256 << "\",\n";
    js << "  \"pixel_comp_sha256\": \"" << comp_bank.sha256 << "\",\n";
    js << "  \"pixel_text_sha256\": \"" << txt_bank.sha256 << "\",\n";
    js << "  \"arms\": {\n";

    std::printf("SO10 E42 Visual Dark Curiosity | n_seeds=%d (%llu..%llu) | DARK_TICKS=%d\n",
                n_seeds, static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1),
                so10e42::DARK_TICKS);
    std::printf("SHA256 single=%s\n\n", img_bank.sha256.c_str());
    std::printf("%-24s | PREF_SGL PREF_COL | MARG_PRE MARG_PST MARG_DLT | FIDELITY | DISC_GAIN | FIN\n", "ARM");
    std::printf("-------------------------+-------------------+----------------------------+----------+-----------+----\n");

    std::map<std::string, std::vector<so10e42::E42Metrics>> all_runs;

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        auto mode = arms[ai];
        std::string name = so10e42::arm_name(mode);
        std::vector<double> v_sgl, v_col, v_mpre, v_mpst, v_mdlt, v_fid, v_gain;
        bool fin_ok = true;

        for (int s = 0; s < n_seeds; ++s) {
            auto r = so10e42::run_seed(img_bank, comp_bank, mode, seed_start + s);
            all_runs[name].push_back(r);
            v_sgl.push_back(r.wake_inspect_pref_sgl);
            v_col.push_back(r.wake_inspect_pref_col);
            v_mpre.push_back(r.curiosity_margin_pre);
            v_mpst.push_back(r.curiosity_margin_post);
            v_mdlt.push_back(r.curiosity_margin_delta);
            v_fid.push_back(r.dark_chain_fidelity);
            v_gain.push_back(r.post_wake_discovery_gain);
            fin_ok = fin_ok && r.all_finite_ok;
        }
        if (!fin_ok) {
            throw std::runtime_error("FAIL-CLOSED: Non-finite state detected in arm " + name);
        }

        auto s_sgl  = calc_stats(v_sgl),  s_col  = calc_stats(v_col);
        auto s_mpre = calc_stats(v_mpre), s_mpst = calc_stats(v_mpst), s_mdlt = calc_stats(v_mdlt);
        auto s_fid  = calc_stats(v_fid),  s_gain = calc_stats(v_gain);

        std::printf("%-24s | %.4f   %.4f   | %+.4f  %+.4f  %+.4f   | %.4f   | %+.4f   | %s\n",
                    name.c_str(), s_sgl.mean, s_col.mean,
                    s_mpre.mean, s_mpst.mean, s_mdlt.mean,
                    s_fid.mean, s_gain.mean, fin_ok ? "OK" : "FAIL");

        js << "    \"" << name << "\": {\n";
        js << "      \"wake_inspect_pref_sgl\": {\"mean\": " << s_sgl.mean << ", \"sd\": " << s_sgl.sd << "},\n";
        js << "      \"wake_inspect_pref_col\": {\"mean\": " << s_col.mean << ", \"sd\": " << s_col.sd << "},\n";
        js << "      \"curiosity_margin_pre\": {\"mean\": " << s_mpre.mean << ", \"sd\": " << s_mpre.sd << "},\n";
        js << "      \"curiosity_margin_post\": {\"mean\": " << s_mpst.mean << ", \"sd\": " << s_mpst.sd << "},\n";
        js << "      \"curiosity_margin_delta\": {\"mean\": " << s_mdlt.mean << ", \"sd\": " << s_mdlt.sd << "},\n";
        js << "      \"dark_chain_fidelity\": {\"mean\": " << s_fid.mean << ", \"sd\": " << s_fid.sd << "},\n";
        js << "      \"post_wake_discovery_gain\": {\"mean\": " << s_gain.mean << ", \"sd\": " << s_gain.sd << "},\n";
        js << "      \"all_finite\": " << (fin_ok ? "true" : "false") << ",\n";
        js << "      \"per_seed\": [";
        for (int s = 0; s < n_seeds; ++s) {
            const auto& r = all_runs[name][s];
            js << "{\"seed\": " << (seed_start + s)
               << ", \"wake_inspect_pref_sgl\": " << r.wake_inspect_pref_sgl
               << ", \"wake_inspect_pref_col\": " << r.wake_inspect_pref_col
               << ", \"curiosity_margin_pre\": " << r.curiosity_margin_pre
               << ", \"curiosity_margin_post\": " << r.curiosity_margin_post
               << ", \"curiosity_margin_delta\": " << r.curiosity_margin_delta
               << ", \"dark_chain_fidelity\": " << r.dark_chain_fidelity
               << ", \"post_wake_discovery_gain\": " << r.post_wake_discovery_gain << "}";
            if (s + 1 < n_seeds) js << ", ";
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }

    const auto& base_runs = all_runs["DARK_INNER_LIFE_IT_CEF"];
    std::printf("\nPaired diffs (DARK_INNER_LIFE_IT_CEF - arm):\n");
    js << "  },\n  \"paired_diffs_vs_dark_inner_life_it_cef\": {\n";
    bool first_diff = true;
    for (auto mode : arms) {
        std::string name = so10e42::arm_name(mode);
        if (name == "DARK_INNER_LIFE_IT_CEF") continue;
        const auto& cmp_runs = all_runs[name];
        std::vector<double> d_sgl, d_col, d_mdlt, d_fid, d_gain;
        for (int s = 0; s < n_seeds; ++s) {
            d_sgl.push_back(base_runs[s].wake_inspect_pref_sgl - cmp_runs[s].wake_inspect_pref_sgl);
            d_col.push_back(base_runs[s].wake_inspect_pref_col - cmp_runs[s].wake_inspect_pref_col);
            d_mdlt.push_back(base_runs[s].curiosity_margin_delta - cmp_runs[s].curiosity_margin_delta);
            d_fid.push_back(base_runs[s].dark_chain_fidelity - cmp_runs[s].dark_chain_fidelity);
            d_gain.push_back(base_runs[s].post_wake_discovery_gain - cmp_runs[s].post_wake_discovery_gain);
        }
        auto sd_sgl = calc_stats(d_sgl), sd_col = calc_stats(d_col);
        auto sd_mdlt = calc_stats(d_mdlt), sd_fid = calc_stats(d_fid), sd_gain = calc_stats(d_gain);
        std::printf("  vs %-22s | PREF_SGL %+.4f PREF_COL %+.4f | MARG_DLT %+.4f | FID %+.4f | GAIN %+.4f\n",
                    name.c_str(), sd_sgl.mean, sd_col.mean, sd_mdlt.mean, sd_fid.mean, sd_gain.mean);
        if (!first_diff) js << ",\n";
        first_diff = false;
        js << "    \"" << name << "\": {"
           << "\"wake_inspect_pref_sgl\": {\"mean\": " << sd_sgl.mean << ", \"sd\": " << sd_sgl.sd << "}, "
           << "\"wake_inspect_pref_col\": {\"mean\": " << sd_col.mean << ", \"sd\": " << sd_col.sd << "}, "
           << "\"curiosity_margin_delta\": {\"mean\": " << sd_mdlt.mean << ", \"sd\": " << sd_mdlt.sd << "}, "
           << "\"dark_chain_fidelity\": {\"mean\": " << sd_fid.mean << ", \"sd\": " << sd_fid.sd << "}, "
           << "\"post_wake_discovery_gain\": {\"mean\": " << sd_gain.mean << ", \"sd\": " << sd_gain.sd << "}}";
    }
    js << "\n  }\n}\n";

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        if (!ofs) throw std::runtime_error("Cannot open output path: " + out_path);
        ofs << js.str();
        std::printf("\nWrote %s\n", out_path.c_str());
    }
    return 0;
}
