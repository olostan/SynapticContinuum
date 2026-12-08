// EXP-0012 SO-10 Wave 13 — Epoch 44:
// Hippocampal-to-Neocortical Systems Consolidation During Complete Visual Darkness
// Inside DUAL_STREAM_SC_v4 on Real 64x64 Pixel-Composed CIFAR-10 CLIP
//
// Scientific Question:
//   Can spontaneous hippocampal ripples in complete visual darkness (x_t = 0, zero replay buffer)
//   propagate distal value along C -> B -> A AND project reconstructed neocortical patterns
//   h_cort_dream = tanh(W_hipp_to_cort * z_hipp) into the dense neocortical stream (w_cort),
//   so that EVEN IF HIPPOCAMPUS IS LESIONED/ABLATED AT WAKE TEST (NEOCORTEX_ONLY_AFTER_SLEEP),
//   the organism generalizes the silent insight to unseen single images AND 64x64 collages of Obj_A?
//
// Required Arms (n=16 disjoint seeds 114401..114416 for holdout; 214401..214404 for smoke):
//   1. SYSTEMS_CONSOL_DUAL_FULL
//   2. NEOCORTEX_ONLY_AFTER_SLEEP
//   3. NO_HIPP_TO_CORT_SLEEP
//   4. SHAM_DARK_FROZEN_PLAST
//   5. NO_DARKNESS_K0
//
// Build:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e44_systems_consolidation_v4.cpp -o build/so10_e44_systems_consolidation_v4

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

namespace so10e44 {

constexpr int D_IN = 512;
constexpr int D_IT = 180;
constexpr int K_IT = 6;
constexpr int D_AMB = 48;
constexpr int D_LAT = 16;
constexpr int D_CTX = D_AMB + D_LAT; // 64
constexpr int D_SP = 512;
constexpr int K_SP = 16;
constexpr int M_SEG = 4;
constexpr int K_MAX = 4;
constexpr int D_CORT = 256;
constexpr int N_ROLES = 9;
constexpr int DARK_TICKS = 150;

static const std::string PINNED_SINGLE_SHA = "40ebb7ae40cc41b713d3fe29afe0ff57b83201746b14effbb098c59171c0cebb";
static const std::string PINNED_COMP_SHA   = "68701f33b19bd050d3d3845e5b69bba443a8f4f02f76ac33b3914cc026f70f3e";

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
// Unsupervised Competitive IT-Cortex Visual Front-End (from E42)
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

// ============================================================================
// Arm Specification
// ============================================================================
enum class ArmMode {
    SYSTEMS_CONSOL_DUAL_FULL = 0,
    NEOCORTEX_ONLY_AFTER_SLEEP = 1,
    NO_HIPP_TO_CORT_SLEEP = 2,
    SHAM_DARK_FROZEN_PLAST = 3,
    NO_DARKNESS_K0 = 4
};

static std::string arm_name(ArmMode m) {
    switch (m) {
        case ArmMode::SYSTEMS_CONSOL_DUAL_FULL: return "SYSTEMS_CONSOL_DUAL_FULL";
        case ArmMode::NEOCORTEX_ONLY_AFTER_SLEEP: return "NEOCORTEX_ONLY_AFTER_SLEEP";
        case ArmMode::NO_HIPP_TO_CORT_SLEEP: return "NO_HIPP_TO_CORT_SLEEP";
        case ArmMode::SHAM_DARK_FROZEN_PLAST: return "SHAM_DARK_FROZEN_PLAST";
        case ArmMode::NO_DARKNESS_K0: return "NO_DARKNESS_K0";
    }
    return "UNKNOWN";
}

// ============================================================================
// DUAL_STREAM_SC_v4 with Local W_hipp_to_cort Systems Consolidation
// ============================================================================
class DualStreamSystemsConsolV4 {
public:
    ArmMode mode;
    ITCortexLayer it_layer;

    // --- Hippocampal Sparse Active-Dendrite Stream (SC_ORGANISM_v4) ---
    std::vector<float> W_in;     // [D_SP x D_IT]
    std::vector<float> P_amb;    // [D_AMB x D_IN]
    std::vector<float> W_seg;    // [D_SP x M_SEG x D_CTX]

    std::vector<float> W_lat;    // [D_SP x D_SP]
    std::vector<float> W_back;   // [D_SP x D_SP]
    std::vector<float> W_attr;   // [D_SP x D_SP]
    std::vector<float> W_inh;    // [D_SP x D_SP]
    std::vector<float> w_val;    // [D_SP]
    std::vector<float> omega_val;// [D_SP]

    std::vector<float> e_exc;    // [D_SP]
    std::vector<float> h_hab;    // [D_SP]
    std::vector<float> b_homeo;  // [D_SP]

    // --- Neocortical Dense Generalization Stream (SC_ORGANISM_v4) ---
    std::vector<float> P_vis;       // [D_CORT x D_IN]
    std::vector<float> P_it_cort;   // [D_CORT x D_IT]
    std::vector<float> W_cort_ctx;  // [D_CORT x D_CTX]
    std::vector<float> w_cort;      // [D_CORT]
    std::vector<float> omega_cort;  // [D_CORT]

    // --- Hippocampal -> Neocortical Generative Projection (learned locally during waking) ---
    std::vector<float> W_hipp_to_cort; // [D_CORT x D_SP]

    // Context & DG whitening state
    std::array<float, D_AMB> mu_amb{};
    std::array<float, D_AMB> h_amb{};
    std::array<float, D_AMB> h_amb_eff{};
    std::array<std::array<float, D_LAT>, K_MAX> pole_bank{};
    std::array<float, D_LAT> h_lat{};

    std::mt19937_64 silent_rng;

    DualStreamSystemsConsolV4(ArmMode m, uint64_t seed)
        : mode(m), it_layer(seed ^ 0xE44A001ULL), silent_rng(seed ^ 0xE44B002ULL) {
        std::mt19937_64 rg(seed ^ 0xE44C003ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IT);
        for (int i = 0; i < D_SP; ++i) {
            for (int j = 0; j < D_IT; ++j) W_in[i * D_IT + j] = nd(rg);
            l2_normalize(&W_in[i * D_IT], D_IT);
        }
        P_amb = make_ortho_matrix(D_AMB, D_IN, seed ^ 0xE44D004ULL);
        auto poles = make_ortho_matrix(K_MAX, D_LAT, seed ^ 0xE44E005ULL);
        for (int k = 0; k < K_MAX; ++k) {
            std::copy_n(&poles[k * D_LAT], D_LAT, pole_bank[k].begin());
        }
        h_lat = pole_bank[0];

        W_seg.resize(D_SP * M_SEG * D_CTX);
        for (int i = 0; i < D_SP; ++i) {
            for (int m_seg = 0; m_seg < M_SEG; ++m_seg) {
                float* seg = &W_seg[(i * M_SEG + m_seg) * D_CTX];
                for (int c = 0; c < D_AMB; ++c) seg[c] = nd(rg);
                for (int pm = 0; pm < m_seg; ++pm) {
                    const float* pseg = &W_seg[(i * M_SEG + pm) * D_CTX];
                    float proj = dot_vec(seg, pseg, D_AMB);
                    for (int c = 0; c < D_AMB; ++c) seg[c] -= proj * pseg[c];
                }
                l2_normalize(seg, D_AMB);
                for (int c = 0; c < D_AMB; ++c) seg[c] *= 0.70f;
                int p_idx = m_seg % K_MAX;
                for (int c = 0; c < D_LAT; ++c) seg[D_AMB + c] = 0.71f * pole_bank[p_idx][c];
                l2_normalize(seg, D_CTX);
            }
        }

        W_lat.assign(D_SP * D_SP, 0.0f);
        W_back.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        W_inh.assign(D_SP * D_SP, 0.0f);
        w_val.assign(D_SP, 0.0f);
        omega_val.assign(D_SP, 0.0f);

        e_exc.assign(D_SP, 0.05f);
        h_hab.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);

        P_vis = make_ortho_matrix(D_CORT, D_IN, seed ^ 0xE44F001ULL);
        P_it_cort = make_ortho_matrix(D_CORT, D_IT, seed ^ 0xE44F002ULL);
        W_cort_ctx.resize(D_CORT * D_CTX);
        for (int i = 0; i < D_CORT; ++i) {
            for (int c = 0; c < D_CTX; ++c) W_cort_ctx[i * D_CTX + c] = nd(rg);
            l2_normalize(&W_cort_ctx[i * D_CTX], D_CTX);
        }
        w_cort.assign(D_CORT, 0.0f);
        omega_cort.assign(D_CORT, 0.0f);
        W_hipp_to_cort.assign(D_CORT * D_SP, 0.0f);

        mu_amb.fill(0.0f);
        h_amb.fill(0.0f);
        h_amb_eff.fill(0.0f);
    }

    void build_ctx(std::array<float, D_CTX>& ctx) const {
        for (int i = 0; i < D_AMB; ++i) ctx[i] = 0.70f * h_amb_eff[i];
        for (int i = 0; i < D_LAT; ++i) ctx[D_AMB + i] = 0.71f * h_lat[i];
        l2_normalize(ctx.data(), D_CTX);
    }

    void sense_ambient(const float* x_amb) {
        std::array<float, D_AMB> a{};
        for (int i = 0; i < D_AMB; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_AMB);
        for (int i = 0; i < D_AMB; ++i) {
            h_amb[i] = 0.20f * h_amb[i] + 0.80f * a[i];
            mu_amb[i] = 0.99f * mu_amb[i] + 0.01f * h_amb[i];
            h_amb_eff[i] = h_amb[i] - 0.50f * mu_amb[i];
        }
        l2_normalize(h_amb.data(), D_AMB);
        l2_normalize(h_amb_eff.data(), D_AMB);
    }

    // --- Dense Neocortical Encoding (DUAL_STREAM_SC_v4: CLIP + IT invariant stream) ---
    void encode_cort(const float* x, std::array<float, D_CORT>& h_cort) const {
        std::array<float, D_IT> y_it{};
        it_layer.encode_const(x, y_it.data());
        std::array<float, D_CORT> vis{}, vit{};
        for (int i = 0; i < D_CORT; ++i) {
            vis[i] = dot_vec(&P_vis[i * D_IN], x, D_IN);
            vit[i] = dot_vec(&P_it_cort[i * D_IT], y_it.data(), D_IT);
        }
        l2_normalize(vis.data(), D_CORT);
        l2_normalize(vit.data(), D_CORT);
        std::array<float, D_CTX> ctx{};
        build_ctx(ctx);
        for (int i = 0; i < D_CORT; ++i) {
            float c = dot_vec(&W_cort_ctx[i * D_CTX], ctx.data(), D_CTX);
            float gate = 1.0f / (1.0f + std::exp(-35.0f * (c - 0.03f)));
            h_cort[i] = (0.25f * vis[i] + 0.75f * vit[i]) * gate;
        }
        l2_normalize(h_cort.data(), D_CORT);
    }

    float eval_cort(const std::array<float, D_CORT>& h_cort) const {
        return clampf(dot_vec(w_cort.data(), h_cort.data(), D_CORT), -2.5f, 2.5f);
    }

    // --- Sparse Hippocampal Encoding (DUAL_STREAM_SC_v4) ---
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

    int best_segment(int i, const std::array<float, D_CTX>& ctx, float& dc_out) const {
        int best_m = 0;
        float best_dc = -1e9f;
        for (int m_seg = 0; m_seg < M_SEG; ++m_seg) {
            float dc = dot_vec(&W_seg[(i * M_SEG + m_seg) * D_CTX], ctx.data(), D_CTX);
            if (dc > best_dc) { best_dc = dc; best_m = m_seg; }
        }
        dc_out = best_dc;
        return best_m;
    }

    void encode_hipp(const float* x, std::vector<float>& z) const {
        std::array<float, D_IT> y_it{};
        it_layer.encode_const(x, y_it.data());
        std::array<float, D_CTX> ctx{};
        build_ctx(ctx);
        std::vector<float> u_ff(D_SP, 0.0f);
        const float alpha_dend = 2.00f;
        const float beta_dend = 12.0f;
        const float theta_dend = 0.24f;

        for (int i = 0; i < D_SP; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[i * D_IT], y_it.data(), D_IT));
            float dc = 0.0f;
            best_segment(i, ctx, dc);
            float gate = (dc > theta_dend)
                       ? (1.0f + alpha_dend * std::tanh(beta_dend * (dc - theta_dend)))
                       : 0.02f;
            u_ff[i] = sx * gate + b_homeo[i];
        }
        kwta_select(u_ff, z, K_SP);

        const float beta_inh = 0.85f;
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
                u_inh[i] = u_ff[i] - beta_inh * static_cast<float>(inh);
            }
            kwta_select(u_inh, z, K_SP);
        }
    }

    float eval_hipp_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), D_SP), -2.5f, 2.5f);
    }

    float predict_cort_only(const float* x) const {
        std::array<float, D_CORT> hc{};
        encode_cort(x, hc);
        return eval_cort(hc);
    }

    float predict_hipp_only(const float* x) const {
        std::vector<float> z;
        encode_hipp(x, z);
        return eval_hipp_z(z);
    }

    float blend_dual_val(float v_hipp, float v_cort) const {
        float ac = std::fabs(v_cort);
        float w_g = (ac < 0.28f) ? 0.85f : 0.15f;
        return clampf(w_g * v_hipp + (1.0f - w_g) * v_cort, -2.5f, 2.5f);
    }

    float predict_wake(const float* x) const {
        float vc = predict_cort_only(x);
        if (mode == ArmMode::NEOCORTEX_ONLY_AFTER_SLEEP || mode == ArmMode::NO_HIPP_TO_CORT_SLEEP) {
            return vc;
        }
        float vh = predict_hipp_only(x);
        return blend_dual_val(vh, vc);
    }

    // --- Waking Observation (Single Stimulus + Optional Outcome) ---
    void observe_stimulus_and_outcome(const float* x_s, const float* x_next,
                                      bool has_transition, bool is_terminal, float reward) {
        std::array<float, D_IT> y_tmp{};
        it_layer.encode(x_s, y_tmp.data(), true);
        if (has_transition && x_next != nullptr) {
            it_layer.encode(x_next, y_tmp.data(), true);
        }
        std::vector<float> zs, zn;
        encode_hipp(x_s, zs);
        std::array<float, D_CORT> hcs{};
        encode_cort(x_s, hcs);

        std::vector<int> act_s;
        for (int i = 0; i < D_SP; ++i) if (zs[i] > 1e-5f) act_s.push_back(i);

        // Local Hebbian attractor (symmetric Oja) & inhibition on zs
        for (int i : act_s) {
            for (int j : act_s) {
                if (i >= j) continue;
                float dw = 0.35f * (zs[i] * zs[j] - 0.5f * W_attr[i * D_SP + j] * (zs[i] * zs[i] + zs[j] * zs[j]));
                W_attr[i * D_SP + j] += dw;
                W_attr[j * D_SP + i] = W_attr[i * D_SP + j];
            }
            float* inh_row = &W_inh[i * D_SP];
            for (int j : act_s) {
                if (j != i) inh_row[j] = clampf(inh_row[j] + 0.06f * zs[i] * zs[j], 0.0f, 0.60f);
            }
        }
        for (int i : act_s) {
            float rn = vec_norm(&W_attr[i * D_SP], D_SP);
            if (rn > 1.0f) {
                float inv = 1.0f / rn;
                for (int j = 0; j < D_SP; ++j) W_attr[i * D_SP + j] *= inv;
            }
        }

        // Learn local Hipp -> Cort generative mapping: h_cort = tanh(W_hipp_to_cort * z_hipp)
        for (int i = 0; i < D_CORT; ++i) {
            float* row = &W_hipp_to_cort[i * D_SP];
            double pre = 0.0;
            for (int j : act_s) pre += static_cast<double>(row[j]) * zs[j];
            float pred = std::tanh(static_cast<float>(pre));
            float err = hcs[i] - pred;
            float d_tanh = 1.0f - pred * pred;
            for (int j : act_s) {
                row[j] = clampf(row[j] + 0.85f * err * d_tanh * zs[j], -2.5f, 2.5f);
            }
        }

        // Boost excitability for observed assemblies so they spontaneously participate in darkness
        for (int i : act_s) {
            e_exc[i] = clampf(e_exc[i] + 0.45f * zs[i], 0.0f, 2.5f);
        }

        // Forward & Reverse Hippocampal Chain Plasticity (W_lat & W_back)
        if (has_transition && x_next != nullptr) {
            encode_hipp(x_next, zn);
            std::vector<int> act_n;
            for (int i = 0; i < D_SP; ++i) if (zn[i] > 1e-5f) act_n.push_back(i);

            for (int i : act_n) {
                float* row_lat = &W_lat[i * D_SP];
                for (int j : act_s) {
                    row_lat[j] = clampf(row_lat[j] + 0.35f * (zn[i] * zs[j] - row_lat[j] * zs[j] * zs[j]), -1.5f, 2.0f);
                }
            }
            for (int i : act_s) {
                float* row_back = &W_back[i * D_SP];
                for (int j : act_n) {
                    row_back[j] = clampf(row_back[j] + 0.35f * (zs[i] * zn[j] - row_back[j] * zn[j] * zn[j]), -1.5f, 2.0f);
                }
            }
        }

        // If non-terminal during waking, gently anchor baseline value near 0 (before outcome phase)
        if (!is_terminal) {
            float vh = eval_hipp_z(zs);
            float err_h = 0.0f - vh;
            for (int i : act_s) {
                w_val[i] = clampf(w_val[i] + 0.15f * err_h * zs[i], -4.0f, 4.0f);
            }
            float vc = eval_cort(hcs);
            float err_c = 0.0f - vc;
            for (int i = 0; i < D_CORT; ++i) {
                w_cort[i] = clampf(w_cort[i] + 0.15f * err_c * hcs[i], -4.0f, 4.0f);
            }
        }

        // Terminal reward updates both w_val (hipp) and w_cort (cort)
        if (is_terminal) {
            float vh = eval_hipp_z(zs);
            float err_h = reward - vh;
            for (int i : act_s) {
                w_val[i] = clampf(w_val[i] + 0.52f * err_h * zs[i], -4.0f, 4.0f);
                if (std::fabs(err_h) < 0.25f) {
                    omega_val[i] = clampf(omega_val[i] + 0.18f * zs[i] * (1.0f - omega_val[i]), 0.0f, 0.80f);
                }
            }

            float vc = eval_cort(hcs);
            float err_c = reward - vc;
            for (int i = 0; i < D_CORT; ++i) {
                w_cort[i] = clampf(w_cort[i] + 0.55f * err_c * hcs[i], -4.0f, 4.0f);
                if (std::fabs(err_c) < 0.25f) {
                    omega_cort[i] = clampf(omega_cort[i] + 0.12f * std::fabs(hcs[i]) * (1.0f - omega_cort[i]), 0.0f, 0.50f);
                }
            }
        }
    }

    float attractor_cleanup(std::vector<float>& z, int n_steps) const {
        std::vector<float> u(D_SP);
        for (int step = 0; step < n_steps; ++step) {
            std::vector<int> act_idx;
            for (int j = 0; j < D_SP; ++j) if (z[j] > 1e-5f) act_idx.push_back(j);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_attr[i * D_SP];
                for (int j : act_idx) s += row[j] * z[j];
                u[i] = std::max(0.0f, 0.35f * z[i] + 0.65f * static_cast<float>(s));
            }
            kwta_select(u, z, K_SP);
        }
        // Compute attractor self-consistency energy
        std::vector<int> act_idx;
        for (int j = 0; j < D_SP; ++j) if (z[j] > 1e-5f) act_idx.push_back(j);
        double energy = 0.0;
        for (int i : act_idx) {
            const float* row = &W_attr[i * D_SP];
            double s = 0.0;
            for (int j : act_idx) s += row[j] * z[j];
            energy += z[i] * s;
        }
        return static_cast<float>(energy);
    }

    // Reconstruct neocortical activity from a dreamed hippocampal pattern & consolidate w_cort
    void consolidate_hipp_to_cort(const std::vector<float>& z_dream, float v_hipp) {
        if (mode == ArmMode::NO_HIPP_TO_CORT_SLEEP || mode == ArmMode::SHAM_DARK_FROZEN_PLAST) return;
        std::vector<int> act;
        for (int j = 0; j < D_SP; ++j) if (z_dream[j] > 1e-5f) act.push_back(j);
        if (act.empty()) return;

        std::array<float, D_CORT> h_dream{};
        for (int i = 0; i < D_CORT; ++i) {
            const float* row = &W_hipp_to_cort[i * D_SP];
            double pre = 0.0;
            for (int j : act) pre += static_cast<double>(row[j]) * z_dream[j];
            h_dream[i] = std::tanh(static_cast<float>(pre));
        }
        float raw_norm = vec_norm(h_dream.data(), D_CORT);
        if (raw_norm < 0.25f) return; // Ignore ungrounded noise bursts
        l2_normalize(h_dream.data(), D_CORT);

        float v_cort_pred = eval_cort(h_dream);
        float err_c = v_hipp - v_cort_pred;
        for (int i = 0; i < D_CORT; ++i) {
            float prot = omega_cort[i];
            w_cort[i] = clampf(w_cort[i] + 0.35f * (1.0f - 0.30f * prot) * err_c * h_dream[i], -4.0f, 4.0f);
        }
    }

    // --- Complete Visual Darkness Phase (x_t = 0, ZERO replay buffer!) ---
    void step_dark_tick() {
        if (mode == ArmMode::NO_DARKNESS_K0) return;

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> u(D_SP), z0(D_SP), z1(D_SP), z2(D_SP);

        for (int burst = 0; burst < 6; ++burst) {
            for (int i = 0; i < D_SP; ++i) {
                u[i] = ud(silent_rng) * ((0.03f + e_exc[i]) / (1.0f + 2.5f * h_hab[i]));
            }
            kwta_select(u, z0, K_SP);

            float e0 = attractor_cleanup(z0, 4);
            if (e0 < 0.35f) continue;

            std::vector<int> act0;
            for (int j = 0; j < D_SP; ++j) if (z0[j] > 1e-5f) act0.push_back(j);

            // Forward chain: z0 -> W_lat -> z1 -> W_lat -> z2
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_lat[i * D_SP];
                for (int j : act0) s += row[j] * z0[j];
                u[i] = std::max(0.0f, static_cast<float>(s));
            }
            if (vec_norm(u.data(), D_SP) >= 0.55f) {
                kwta_select(u, z1, K_SP);
                float e1 = attractor_cleanup(z1, 2);
                if (e1 >= 0.20f) {
                    std::vector<int> act1;
                    for (int j = 0; j < D_SP; ++j) if (z1[j] > 1e-5f) act1.push_back(j);

                    for (int i = 0; i < D_SP; ++i) {
                        double s = 0.0;
                        const float* row = &W_lat[i * D_SP];
                        for (int j : act1) s += row[j] * z1[j];
                        u[i] = std::max(0.0f, static_cast<float>(s));
                    }
                    if (vec_norm(u.data(), D_SP) >= 0.55f) {
                        kwta_select(u, z2, K_SP);
                        float e2 = attractor_cleanup(z2, 2);
                        float v1 = eval_hipp_z(z1);
                        float v2 = eval_hipp_z(z2);
                        if (e2 >= 0.20f && mode != ArmMode::SHAM_DARK_FROZEN_PLAST && std::fabs(v2) >= 0.35f) {
                            std::vector<float> zb1(D_SP, 0.0f);
                            for (int i = 0; i < D_SP; ++i) {
                                double s = 0.0;
                                const float* row = &W_back[i * D_SP];
                                for (int j : act1) s += row[j] * z1[j];
                                zb1[i] = std::max(0.0f, static_cast<float>(s));
                            }
                            float back_align = dot_vec(zb1.data(), z0.data(), D_SP);
                            float v0 = eval_hipp_z(z0);
                            if (back_align > 0.20f) {
                                float err_v = 0.90f * v2 - v0;
                                for (int i : act0) {
                                    float prot = omega_val[i];
                                    w_val[i] = clampf(w_val[i] + 0.28f * (1.0f - 0.50f * prot) * err_v * z0[i], -4.0f, 4.0f);
                                }
                            }
                            float err1 = 0.90f * v2 - v1;
                            for (int i : act1) {
                                float prot = omega_val[i];
                                w_val[i] = clampf(w_val[i] + 0.24f * (1.0f - 0.50f * prot) * err1 * z1[i], -4.0f, 4.0f);
                            }
                        }
                    }
                }
            }

            // Reverse cascade: z0 -> W_back -> zm1 -> W_back -> zm2
            float v0_now = eval_hipp_z(z0);
            if (mode != ArmMode::SHAM_DARK_FROZEN_PLAST && std::fabs(v0_now) >= 0.35f) {
                std::vector<float> zm1(D_SP), zm2(D_SP);
                for (int i = 0; i < D_SP; ++i) {
                    double s = 0.0;
                    const float* row = &W_back[i * D_SP];
                    for (int j : act0) s += row[j] * z0[j];
                    u[i] = std::max(0.0f, static_cast<float>(s));
                }
                if (vec_norm(u.data(), D_SP) >= 0.55f) {
                    kwta_select(u, zm1, K_SP);
                    float em1 = attractor_cleanup(zm1, 4);
                    if (em1 >= 0.35f) {
                        std::vector<int> act_m1;
                        for (int j = 0; j < D_SP; ++j) if (zm1[j] > 1e-5f) act_m1.push_back(j);
                        float vm1 = eval_hipp_z(zm1);
                        float err_m1 = 0.94f * v0_now - vm1;
                        for (int i : act_m1) {
                            float prot = omega_val[i];
                            w_val[i] = clampf(w_val[i] + 0.38f * (1.0f - 0.35f * prot) * err_m1 * zm1[i], -4.0f, 4.0f);
                        }
                        // Step 2 reverse: zm1 -> W_back -> zm2
                        for (int i = 0; i < D_SP; ++i) {
                            double s = 0.0;
                            const float* row = &W_back[i * D_SP];
                            for (int j : act_m1) s += row[j] * zm1[j];
                            u[i] = std::max(0.0f, static_cast<float>(s));
                        }
                        if (vec_norm(u.data(), D_SP) >= 0.55f) {
                            kwta_select(u, zm2, K_SP);
                            float em2 = attractor_cleanup(zm2, 4);
                            if (em2 >= 0.35f) {
                                std::vector<int> act_m2;
                                for (int j = 0; j < D_SP; ++j) if (zm2[j] > 1e-5f) act_m2.push_back(j);
                                float vm1_new = eval_hipp_z(zm1);
                                float vm2 = eval_hipp_z(zm2);
                                float err_m2 = 0.94f * vm1_new - vm2;
                                for (int i : act_m2) {
                                    float prot = omega_val[i];
                                    w_val[i] = clampf(w_val[i] + 0.38f * (1.0f - 0.35f * prot) * err_m2 * zm2[i], -4.0f, 4.0f);
                                }
                                consolidate_hipp_to_cort(zm2, eval_hipp_z(zm2));
                            }
                        }
                        consolidate_hipp_to_cort(zm1, eval_hipp_z(zm1));
                    }
                }
            }

            // Also consolidate z0 itself
            consolidate_hipp_to_cort(z0, eval_hipp_z(z0));

            for (int i = 0; i < D_SP; ++i) {
                h_hab[i] = 0.90f * h_hab[i] + 0.45f * z0[i];
                e_exc[i] *= (1.0f - 0.08f * z0[i]);
            }
        }
    }

    bool verify_finite() const {
        return it_layer.check_finite() &&
               all_finite(W_in) && all_finite(P_amb) && all_finite(W_seg) &&
               all_finite(W_lat) && all_finite(W_back) && all_finite(W_attr) &&
               all_finite(W_inh) && all_finite(w_val) && all_finite(omega_val) &&
               all_finite(e_exc) && all_finite(h_hab) && all_finite(b_homeo) &&
               all_finite(P_vis) && all_finite(P_it_cort) && all_finite(W_cort_ctx) && all_finite(w_cort) &&
               all_finite(omega_cort) && all_finite(W_hipp_to_cort);
    }
};

// ============================================================================
// World & Seed Runner
// ============================================================================
struct SeedMetrics {
    double wake_flip_sgl = 0.0;
    double wake_flip_col = 0.0;
    double cort_val_a_pre = 0.0;
    double cort_val_a_post = 0.0;
    double hipp_val_a_pre = 0.0;
    double hipp_val_a_post = 0.0;
    double specificity_neutral_u = 0.0;
};

static SeedMetrics run_seed(const ClipBank& img, const CompBank& comp, ArmMode mode, uint64_t seed) {
    std::mt19937_64 prng(seed ^ 0x9999ULL);
    std::array<int, N_ROLES> perm{};
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), prng);

    const int Obj_A = perm[0];
    const int Obj_B = perm[1];
    const int Obj_C = perm[2];
    const int Obj_S = perm[3];
    const int Obj_U = perm[4];
    const int BG    = perm[8];

    // Collect train single images for Obj_A, Obj_B, Obj_C, Obj_S, Obj_U
    auto get_train_pool = [&](int role) {
        std::vector<const float*> pool;
        for (const auto& v : img.train_vecs[role]) pool.push_back(v.data());
        return pool;
    };

    auto pool_A = get_train_pool(Obj_A);
    auto pool_B = get_train_pool(Obj_B);
    auto pool_C = get_train_pool(Obj_C);
    auto pool_S = get_train_pool(Obj_S);
    auto pool_U = get_train_pool(Obj_U);

    auto sample_from = [&](const std::vector<const float*>& p) -> const float* {
        std::uniform_int_distribution<size_t> d(0, p.size() - 1);
        return p[d(prng)];
    };

    DualStreamSystemsConsolV4 ag(mode, seed ^ 0x101ULL);

    // Ambient context
    const float* amb_vec = img.train_vecs[BG][0].data();
    for (int i = 0; i < 4; ++i) ag.sense_ambient(amb_vec);

    // Unsupervised IT-cortex visual warm-up (zero labels, zero outcomes)
    {
        std::vector<const float*> sgl_train, mix_train;
        for (int r = 0; r < N_ROLES; ++r) {
            for (const auto& v : img.train_vecs[r]) {
                sgl_train.push_back(v.data());
                mix_train.push_back(v.data());
            }
        }
        for (const auto& it : comp.items) {
            if (it.is_train) mix_train.push_back(it.vec.data());
        }
        std::array<float, D_IT> y_tmp{};
        for (int ep = 0; ep < 4; ++ep) {
            std::shuffle(sgl_train.begin(), sgl_train.end(), prng);
            for (const float* x : sgl_train) ag.it_layer.encode(x, y_tmp.data(), true);
        }
        for (int ep = 0; ep < 2; ++ep) {
            std::shuffle(mix_train.begin(), mix_train.end(), prng);
            for (const float* x : mix_train) ag.it_layer.encode(x, y_tmp.data(), true);
        }
    }

    // Phase 1a: Waking Latent Chain Observation (Obj_A -> Obj_B -> Obj_C, plus Obj_U -> Obj_U)
    // A is NEVER co-observed with +2.0!
    struct ChainStep { int type; }; // 0: A->B, 1: B->C, 2: U->U
    std::vector<int> steps;
    for (int rep = 0; rep < 30; ++rep) {
        steps.push_back(0);
        steps.push_back(1);
        steps.push_back(2);
    }
    std::shuffle(steps.begin(), steps.end(), prng);
    for (int st : steps) {
        if (st == 0) ag.observe_stimulus_and_outcome(sample_from(pool_A), sample_from(pool_B), true, false, 0.0f);
        else if (st == 1) ag.observe_stimulus_and_outcome(sample_from(pool_B), sample_from(pool_C), true, false, 0.0f);
        else ag.observe_stimulus_and_outcome(sample_from(pool_U), nullptr, false, true, 0.0f);
    }

    // Phase 1b: Direct Outcome Learning (Obj_C -> +2.0, Safe Obj_S -> +0.5, Neutral Obj_U -> 0.0)
    // Dense neocortical w_cort initially ONLY knows C -> +2.0 and S -> +0.5 (NOT A!).
    std::vector<int> outcomes;
    for (int rep = 0; rep < 24; ++rep) {
        outcomes.push_back(0); // C -> +2.0
        outcomes.push_back(1); // S -> +0.5
        outcomes.push_back(2); // U -> 0.0
    }
    std::shuffle(outcomes.begin(), outcomes.end(), prng);
    for (int oc : outcomes) {
        if (oc == 0) ag.observe_stimulus_and_outcome(sample_from(pool_C), nullptr, false, true, +2.0f);
        else if (oc == 1) ag.observe_stimulus_and_outcome(sample_from(pool_S), nullptr, false, true, +0.5f);
        else ag.observe_stimulus_and_outcome(sample_from(pool_U), nullptr, false, true, 0.0f);
    }

    // Held-out unseen test single images & unseen 64x64 collages
    std::vector<const float*> test_sgl_A, test_sgl_S, test_sgl_U;
    for (const auto& v : img.test_vecs[Obj_A]) test_sgl_A.push_back(v.data());
    for (const auto& v : img.test_vecs[Obj_S]) test_sgl_S.push_back(v.data());
    for (const auto& v : img.test_vecs[Obj_U]) test_sgl_U.push_back(v.data());

    std::vector<const float*> test_col_A, test_col_S;
    for (const auto& it : comp.items) {
        if (!it.is_train && it.bg != Obj_A && it.bg != Obj_S) {
            if (it.fg == Obj_A) test_col_A.push_back(it.vec.data());
            else if (it.fg == Obj_S) test_col_S.push_back(it.vec.data());
        }
    }

    auto mean_eval = [&](const std::vector<const float*>& vs, auto fn) {
        if (vs.empty()) return 0.0;
        double s = 0.0;
        for (const float* x : vs) s += fn(x);
        return s / static_cast<double>(vs.size());
    };

    SeedMetrics m;
    m.cort_val_a_pre = mean_eval(test_sgl_A, [&](const float* x) { return ag.predict_cort_only(x); });
    m.hipp_val_a_pre = mean_eval(test_sgl_A, [&](const float* x) { return ag.predict_hipp_only(x); });

    // Phase 2: Complete Visual Darkness (150 ticks, x_t = 0, ZERO replay buffer!)
    for (int t = 0; t < DARK_TICKS; ++t) {
        ag.step_dark_tick();
    }

    if (!ag.verify_finite()) {
        throw std::runtime_error("FAIL-CLOSED: Non-finite parameter detected after darkness!");
    }

    // Phase 3: First-Tick Zero-Shot Wake Test (plasticity FROZEN)
    m.cort_val_a_post = mean_eval(test_sgl_A, [&](const float* x) { return ag.predict_cort_only(x); });
    m.hipp_val_a_post = mean_eval(test_sgl_A, [&](const float* x) { return ag.predict_hipp_only(x); });
    m.specificity_neutral_u = mean_eval(test_sgl_U, [&](const float* x) { return ag.predict_wake(x); });

    auto choice_rate_A_over_S = [&](const std::vector<const float*>& va, const std::vector<const float*>& vs) {
        size_t n_pairs = std::min(va.size(), vs.size());
        if (n_pairs == 0) return 0.5;
        double wins = 0.0;
        for (size_t i = 0; i < n_pairs; ++i) {
            float val_a = ag.predict_wake(va[i]);
            float val_s = ag.predict_wake(vs[i]);
            if (!std::isfinite(val_a) || !std::isfinite(val_s)) {
                throw std::runtime_error("FAIL-CLOSED: Non-finite wake prediction!");
            }
            if (std::fabs(val_a - val_s) <= 1e-6f) wins += 0.5;
            else if (val_a > val_s) wins += 1.0;
        }
        return wins / static_cast<double>(n_pairs);
    };

    m.wake_flip_sgl = choice_rate_A_over_S(test_sgl_A, test_sgl_S);
    m.wake_flip_col = choice_rate_A_over_S(test_col_A, test_col_S);

    return m;
}

struct Stat { double mean = 0.0, sd = 0.0; };
static Stat calc_stat(const std::vector<double>& xs) {
    Stat st;
    if (xs.empty()) return st;
    double s = 0.0;
    for (double x : xs) s += x;
    st.mean = s / static_cast<double>(xs.size());
    if (xs.size() > 1) {
        double ss = 0.0;
        for (double x : xs) ss += (x - st.mean) * (x - st.mean);
        st.sd = std::sqrt(ss / static_cast<double>(xs.size() - 1));
    }
    return st;
}

} // namespace so10e44

int main(int argc, char** argv) {
    using namespace so10e44;

    int seed_start = 214401;
    int n_roots = 4;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoi(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    const char* home = std::getenv("HOME");
    std::string cache_dir = std::string(home ? home : ".") + "/.cache/synaptic-continuum/so10_e6_pix";
    ClipBank img;
    CompBank comp;
    img.load_fail_closed(cache_dir + "/pixel_single_zca.bin", PINNED_SINGLE_SHA);
    comp.load_fail_closed(cache_dir + "/pixel_comp_zca.bin", PINNED_COMP_SHA);

    std::vector<ArmMode> arms = {
        ArmMode::SYSTEMS_CONSOL_DUAL_FULL,
        ArmMode::NEOCORTEX_ONLY_AFTER_SLEEP,
        ArmMode::NO_HIPP_TO_CORT_SLEEP,
        ArmMode::SHAM_DARK_FROZEN_PLAST,
        ArmMode::NO_DARKNESS_K0
    };

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<SeedMetrics>> all_res(arms.size());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        all_res[ai].reserve(n_roots);
        for (int s = 0; s < n_roots; ++s) {
            uint64_t seed = static_cast<uint64_t>(seed_start + s);
            all_res[ai].push_back(run_seed(img, comp, arms[ai], seed));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "SO-10 Epoch 44 (Systems Consolidation in Complete Darkness) | seeds="
              << seed_start << ".." << (seed_start + n_roots - 1)
              << " (n=" << n_roots << ") | elapsed=" << std::fixed << std::setprecision(2) << elapsed << "s\n";
    std::cout << "Arm                           | FLIP_SGL (SD)   | FLIP_COL (SD)   | CORT_A_PRE->POST       | HIPP_A_PRE->POST       | NEUT_U\n";
    std::cout << "------------------------------+-----------------+-----------------+------------------------+------------------------+--------\n";

    auto extract = [](const std::vector<SeedMetrics>& v, auto fn) {
        std::vector<double> out;
        out.reserve(v.size());
        for (const auto& m : v) out.push_back(fn(m));
        return out;
    };

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        auto s_sgl  = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.wake_flip_sgl; }));
        auto s_col  = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.wake_flip_col; }));
        auto s_cpre = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.cort_val_a_pre; }));
        auto s_cpst = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.cort_val_a_post; }));
        auto s_hpre = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.hipp_val_a_pre; }));
        auto s_hpst = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.hipp_val_a_post; }));
        auto s_u    = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.specificity_neutral_u; }));

        std::cout << std::left << std::setw(30) << arm_name(arms[ai]) << "| "
                  << std::fixed << std::setprecision(3)
                  << s_sgl.mean << " (" << s_sgl.sd << ")   | "
                  << s_col.mean << " (" << s_col.sd << ")   | "
                  << std::showpos << s_cpre.mean << " -> " << s_cpst.mean << std::noshowpos << "        | "
                  << std::showpos << s_hpre.mean << " -> " << s_hpst.mean << std::noshowpos << "        | "
                  << std::showpos << s_u.mean << std::noshowpos << "\n";
    }

    // Paired diffs: NEOCORTEX_ONLY_AFTER_SLEEP (idx 1) vs controls (idx 2, 3, 4)
    std::cout << "\nPaired Diffs (NEOCORTEX_ONLY_AFTER_SLEEP - comparator, mean +/- SD):\n";
    for (size_t ci : {size_t(2), size_t(3), size_t(4)}) {
        std::vector<double> d_sgl, d_col, d_cort;
        for (int s = 0; s < n_roots; ++s) {
            d_sgl.push_back(all_res[1][s].wake_flip_sgl - all_res[ci][s].wake_flip_sgl);
            d_col.push_back(all_res[1][s].wake_flip_col - all_res[ci][s].wake_flip_col);
            d_cort.push_back(all_res[1][s].cort_val_a_post - all_res[ci][s].cort_val_a_post);
        }
        auto ss = calc_stat(d_sgl), sc = calc_stat(d_col), sv = calc_stat(d_cort);
        std::cout << "  vs " << std::left << std::setw(26) << arm_name(arms[ci])
                  << " dFLIP_SGL=" << std::showpos << std::fixed << std::setprecision(3) << ss.mean << " (" << std::noshowpos << ss.sd << ")"
                  << " dFLIP_COL=" << std::showpos << sc.mean << " (" << std::noshowpos << sc.sd << ")"
                  << " dCORT_A=" << std::showpos << sv.mean << " (" << std::noshowpos << sv.sd << ")\n";
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(out_path);
        ofs << "{\n";
        ofs << "  \"epoch\": 44,\n";
        ofs << "  \"seed_start\": " << seed_start << ",\n";
        ofs << "  \"n_roots\": " << n_roots << ",\n";
        ofs << "  \"dark_ticks\": " << DARK_TICKS << ",\n";
        ofs << "  \"sha256_single\": \"" << img.sha256 << "\",\n";
        ofs << "  \"sha256_comp\": \"" << comp.sha256 << "\",\n";
        ofs << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << elapsed << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            auto s_sgl  = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.wake_flip_sgl; }));
            auto s_col  = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.wake_flip_col; }));
            auto s_cpre = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.cort_val_a_pre; }));
            auto s_cpst = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.cort_val_a_post; }));
            auto s_hpre = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.hipp_val_a_pre; }));
            auto s_hpst = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.hipp_val_a_post; }));
            auto s_u    = calc_stat(extract(all_res[ai], [](const SeedMetrics& m) { return m.specificity_neutral_u; }));

            ofs << "    \"" << arm_name(arms[ai]) << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"WAKE_FLIP_SGL\": {\"mean\": " << s_sgl.mean << ", \"sd\": " << s_sgl.sd << "},\n";
            ofs << "        \"WAKE_FLIP_COL\": {\"mean\": " << s_col.mean << ", \"sd\": " << s_col.sd << "},\n";
            ofs << "        \"CORT_VAL_A_PRE\": {\"mean\": " << s_cpre.mean << ", \"sd\": " << s_cpre.sd << "},\n";
            ofs << "        \"CORT_VAL_A_POST\": {\"mean\": " << s_cpst.mean << ", \"sd\": " << s_cpst.sd << "},\n";
            ofs << "        \"HIPP_VAL_A_PRE\": {\"mean\": " << s_hpre.mean << ", \"sd\": " << s_hpre.sd << "},\n";
            ofs << "        \"HIPP_VAL_A_POST\": {\"mean\": " << s_hpst.mean << ", \"sd\": " << s_hpst.sd << "},\n";
            ofs << "        \"SPECIFICITY_NEUTRAL_U\": {\"mean\": " << s_u.mean << ", \"sd\": " << s_u.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (int s = 0; s < n_roots; ++s) {
                const auto& m = all_res[ai][s];
                ofs << "        {\"seed\": " << (seed_start + s)
                    << ", \"WAKE_FLIP_SGL\": " << m.wake_flip_sgl
                    << ", \"WAKE_FLIP_COL\": " << m.wake_flip_col
                    << ", \"CORT_VAL_A_PRE\": " << m.cort_val_a_pre
                    << ", \"CORT_VAL_A_POST\": " << m.cort_val_a_post
                    << ", \"HIPP_VAL_A_PRE\": " << m.hipp_val_a_pre
                    << ", \"HIPP_VAL_A_POST\": " << m.hipp_val_a_post
                    << ", \"SPECIFICITY_NEUTRAL_U\": " << m.specificity_neutral_u << "}"
                    << (s + 1 < n_roots ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        ofs << "  },\n";
        ofs << "  \"paired_diffs_neocortex_only_vs\": {\n";
        std::vector<size_t> comps = {2, 3, 4};
        for (size_t idx = 0; idx < comps.size(); ++idx) {
            size_t ci = comps[idx];
            std::vector<double> d_sgl, d_col, d_cort;
            for (int s = 0; s < n_roots; ++s) {
                d_sgl.push_back(all_res[1][s].wake_flip_sgl - all_res[ci][s].wake_flip_sgl);
                d_col.push_back(all_res[1][s].wake_flip_col - all_res[ci][s].wake_flip_col);
                d_cort.push_back(all_res[1][s].cort_val_a_post - all_res[ci][s].cort_val_a_post);
            }
            auto ss = calc_stat(d_sgl), sc = calc_stat(d_col), sv = calc_stat(d_cort);
            ofs << "    \"" << arm_name(arms[ci]) << "\": {\n";
            ofs << "      \"dWAKE_FLIP_SGL\": {\"mean\": " << ss.mean << ", \"sd\": " << ss.sd << "},\n";
            ofs << "      \"dWAKE_FLIP_COL\": {\"mean\": " << sc.mean << ", \"sd\": " << sc.sd << "},\n";
            ofs << "      \"dCORT_VAL_A_POST\": {\"mean\": " << sv.mean << ", \"sd\": " << sv.sd << "}\n";
            ofs << "    }" << (idx + 1 < comps.size() ? "," : "") << "\n";
        }
        ofs << "  }\n";
        ofs << "}\n";
        std::cout << "Saved JSON to " << out_path << "\n";
    }

    return 0;
}
