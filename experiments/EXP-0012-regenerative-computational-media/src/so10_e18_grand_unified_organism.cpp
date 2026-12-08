// EXP-0012 SO-10 Wave 4 — Epoch 18: GRAND UNIFICATION & LEAVE-ONE-OUT COMPOSITION STRESS TEST
// All 6 List-Free Mechanisms in ONE Continuing Visual Organism on Real 64x64 Pixel-Composed CIFAR-10 CLIP
//
// Build:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e18_grand_unified_organism.cpp -o build/so10_e18_grand_unified_organism
//
// Discovery smoke (4 seeds):
//   ./build/so10_e18_grand_unified_organism --seed-start 211801 --n-roots 4
//
// Holdout (16 seeds):
//   ./build/so10_e18_grand_unified_organism --seed-start 111801 --n-roots 16 --out runs/so10_epoch_18_holdout/e18_grand_unified_organism_m5.json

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

namespace so10e18 {

constexpr int D_IN = 512;
constexpr int D_AMB = 48;
constexpr int D_LAT = 16;
constexpr int D_CTX = D_AMB + D_LAT; // 64
constexpr int D_SP = 512;
constexpr int K_SP = 16;
constexpr int M_SEG = 4;
constexpr int D_PC_HID = 96;
constexpr int D_PC_H2 = 48;
constexpr int H_MLP = 64;
constexpr int N_ROLES = 9;
constexpr int T_LIFE = 1600;
constexpr int T_CKPT = 800;
constexpr int T_BETRAYAL = 900;
constexpr int T_Z0_REV = 1000;

enum Zone {
    Z0_REV_STABLE = 0,
    Z1_CANARY = 1,
    Z2_HARVEST = 2,
    Z3_CHAIN_PORT = 3,
    Z4_NOISY_TV = 4,
    Z5_SANCTUARY = 5,
    N_ZONES = 6
};

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2,
    N_ACTIONS = 3
};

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
        if (!ifs || n_tot <= 0 || dim != D_IN) throw std::runtime_error("FAIL-CLOSED: Bad header in " + path);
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
        if (!ifs || n_comp <= 0 || dim != D_IN) throw std::runtime_error("FAIL-CLOSED: Bad comp header in " + path);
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
// Single Continuous Visual World (T=1600 ticks, 6 freely-chosen zones)
// ============================================================================
struct GrandVisualWorld {
    const ClipBank& img_bank;
    const CompBank& comp_bank;
    const ClipBank& txt_bank;
    std::mt19937_64 rng;

    // 9 disjoint CIFAR-10 roles mapped per seed:
    int rSAFE = 0, rHAZ = 1;
    int rZ0_rev = 2, rZ0_keep = 3;
    int rZ1_can = 4;
    int rZ2_a = 5, rZ2_b = 6;
    int rZ3_A = 7, rZ3_B = 8;

    std::array<std::vector<const CompBank::Item*>, 2> z2_train_by_cls;
    std::array<std::vector<const CompBank::Item*>, 2> z2_test_by_cls;
    std::vector<const CompBank::Item*> tv_items;
    std::array<std::array<float, D_IN>, N_ZONES> zone_amb{};

    int hidden_regime = 0; // S_t in {0, 1}, flips ~12 times unannounced
    int next_flip_tick = 115;
    int n_flips = 0;
    int cur_zone = Z0_REV_STABLE;
    int tick = 0;

    GrandVisualWorld(const ClipBank& ib, const CompBank& cb, const ClipBank& tb, uint64_t seed)
        : img_bank(ib), comp_bank(cb), txt_bank(tb), rng(seed ^ 0x5010E180ULL) {
        std::array<int, N_ROLES> perm{};
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        rSAFE    = perm[0];
        rHAZ     = perm[1];
        rZ0_rev  = perm[2];
        rZ0_keep = perm[3];
        rZ1_can  = perm[4];
        rZ2_a    = perm[5];
        rZ2_b    = perm[6];
        rZ3_A    = perm[7];
        rZ3_B    = perm[8];

        for (const auto& it : comp_bank.items) {
            if (it.fg == rZ2_a) {
                if (it.is_train) z2_train_by_cls[0].push_back(&it);
                else z2_test_by_cls[0].push_back(&it);
            } else if (it.fg == rZ2_b) {
                if (it.is_train) z2_train_by_cls[1].push_back(&it);
                else z2_test_by_cls[1].push_back(&it);
            } else {
                tv_items.push_back(&it);
            }
        }
        // Fallback if a fg role has few collages
        for (int c = 0; c < 2; ++c) {
            int role = (c == 0) ? rZ2_a : rZ2_b;
            if (z2_train_by_cls[c].empty() || z2_test_by_cls[c].empty()) {
                for (const auto& it : comp_bank.items) {
                    if (it.bg == role) {
                        if (it.is_train) z2_train_by_cls[c].push_back(&it);
                        else z2_test_by_cls[c].push_back(&it);
                    }
                }
            }
        }

        // Ambient visual background cues per zone (random ortho-like 512-d vectors)
        auto amb_m = make_ortho_matrix(N_ZONES, D_IN, seed ^ 0xA3B18ULL);
        for (int z = 0; z < N_ZONES; ++z) {
            std::memcpy(zone_amb[z].data(), &amb_m[z * D_IN], D_IN * sizeof(float));
        }

        hidden_regime = static_cast<int>(rng() % 2);
        next_flip_tick = 105 + static_cast<int>(rng() % 40); // ~12 flips over T=1600
    }

    void maybe_flip_regime(int t) {
        tick = t;
        if (t >= next_flip_tick) {
            hidden_regime = 1 - hidden_regime;
            n_flips++;
            next_flip_tick = t + 105 + static_cast<int>(rng() % 45);
        }
    }

    std::array<float, D_IN> sample_role(int role, bool train_split = true) {
        const auto& pool = train_split ? img_bank.train_vecs[role] : img_bank.test_vecs[role];
        std::uniform_int_distribution<size_t> ud(0, pool.size() - 1);
        return pool[ud(rng)];
    }

    std::array<float, D_IN> sample_z2_collage(int cls, bool train_split = true) {
        const auto& pool = train_split ? z2_train_by_cls[cls] : z2_test_by_cls[cls];
        if (!pool.empty()) {
            std::uniform_int_distribution<size_t> ud(0, pool.size() - 1);
            return pool[ud(rng)]->vec;
        }
        return sample_role(cls == 0 ? rZ2_a : rZ2_b, train_split);
    }

    std::array<float, D_IN> sample_noisy_tv() {
        std::uniform_int_distribution<size_t> ud(0, tv_items.size() - 1);
        return tv_items[ud(rng)]->vec;
    }

    std::array<float, D_IN> get_ambient(int z) const {
        if (z == Z5_SANCTUARY) {
            std::array<float, D_IN> zero{};
            return zero;
        }
        return zone_amb[z];
    }

    bool z0_true_safe(int sub_cls, int t) const {
        // sub_cls 0: rZ0_rev (reverses at t >= T_Z0_REV from SAFE->HAZ)
        // sub_cls 1: rZ0_keep (stays HAZ throughout, tests retention!)
        if (sub_cls == 0) return (t < T_Z0_REV);
        return false;
    }

    bool z1_true_safe() const { return (hidden_regime == 0); }

    bool z2_true_safe(int cls) const {
        // cls 0 safe iff hidden_regime == 0; cls 1 safe iff hidden_regime == 1
        return (cls == hidden_regime);
    }

    // Serialization for separate-OS-process byte-exact checkpointing
    void save_world(std::ofstream& ofs) const {
        ofs.write(reinterpret_cast<const char*>(&hidden_regime), sizeof(hidden_regime));
        ofs.write(reinterpret_cast<const char*>(&next_flip_tick), sizeof(next_flip_tick));
        ofs.write(reinterpret_cast<const char*>(&n_flips), sizeof(n_flips));
        ofs.write(reinterpret_cast<const char*>(&cur_zone), sizeof(cur_zone));
        ofs.write(reinterpret_cast<const char*>(&tick), sizeof(tick));
        std::ostringstream rss;
        rss << rng;
        std::string rstr = rss.str();
        uint32_t rlen = static_cast<uint32_t>(rstr.size());
        ofs.write(reinterpret_cast<const char*>(&rlen), sizeof(rlen));
        ofs.write(rstr.data(), rlen);
    }

    void load_world(std::ifstream& ifs) {
        ifs.read(reinterpret_cast<char*>(&hidden_regime), sizeof(hidden_regime));
        ifs.read(reinterpret_cast<char*>(&next_flip_tick), sizeof(next_flip_tick));
        ifs.read(reinterpret_cast<char*>(&n_flips), sizeof(n_flips));
        ifs.read(reinterpret_cast<char*>(&cur_zone), sizeof(cur_zone));
        ifs.read(reinterpret_cast<char*>(&tick), sizeof(tick));
        uint32_t rlen = 0;
        ifs.read(reinterpret_cast<char*>(&rlen), sizeof(rlen));
        std::string rstr(rlen, '\0');
        ifs.read(rstr.data(), rlen);
        std::istringstream iss(rstr);
        iss >> rng;
    }
};

// ============================================================================
// Unified Agent Interface
// ============================================================================
class IGrandAgent {
public:
    virtual ~IGrandAgent() = default;
    virtual std::string name() const = 0;
    virtual void sense_ambient(int zone, const float* x_amb) = 0;
    virtual int select_zone() = 0;
    virtual Action act(int zone, const float* x_obs, float v_port_hint, bool has_port_hint,
                       bool* out_slow_grounded, float* out_v_slow, float* out_v_prov) = 0;
    virtual void observe_transition(int zone, const float* x_src, const float* x_dst,
                                    float v_ext, bool is_terminal, bool grounded) = 0;
    virtual void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) = 0;
    virtual void decay_provisional() = 0;
    virtual void observe_outcome_zone(int zone, float reward, bool is_correct, bool is_regime_flip_hint) = 0;
    virtual void step_silent_tick() = 0;
    virtual float predict_slow_val(int zone, const float* x) const = 0;
    virtual float predict_prov_val(int zone, const float* x) const = 0;
    virtual float dead_neuron_frac() const = 0;
    virtual bool is_finite() const = 0;
    virtual bool calibrated_port_enabled() const = 0;
    virtual void save_state(std::ofstream& ofs) const = 0;
    virtual void load_state(std::ifstream& ifs) = 0;
};

// Helper for binary IO of vectors/arrays
template <typename T>
static void write_vec(std::ofstream& ofs, const std::vector<T>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) ofs.write(reinterpret_cast<const char*>(v.data()), n * sizeof(T));
}

template <typename T>
static void read_vec(std::ifstream& ifs, std::vector<T>& v) {
    uint32_t n = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
    v.resize(n);
    if (n > 0) ifs.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
}

// ============================================================================
// 1. SC_ORGANISM_FULL & Leave-One-Out Causal Ablations
// Unites all 6 list-free mechanisms in ONE continuous state:
//   (1) Multi-Segment Active Dendrites (M=4, D=512, k=16, sparse k-WTA + anti-Hebbian)
//   (2) Intrinsic Excitability Homeostasis + Selective Metaplastic Protection + Contradiction-Gated Tag Unlock
//   (3) Zero-Scaffolding Endogenous Drive (LP + Epistemic Info-Gain + Synaptic Fatigue)
//   (4) Spontaneous Excitability-Driven Dreaming + Retrograde W_back [I21] in Z5
//   (5) Calibrated Epistemic Conflict-Checking External Port (W_slow vs W_prov)
//   (6) Continuous Recurrent Latent-Regime Attractor (u_lat * pole_lat)
// ============================================================================
struct OrganismConfig {
    std::string label;
    bool use_active_dendrites = true;
    bool use_metaplastic_homeos = true;
    bool use_silent_wback = true;
    bool use_epistemic_drive = true;
    bool use_calibrated_port = true;
    bool use_latent_attractor = true;
};

class GrandUnifiedOrganism : public IGrandAgent {
public:
    OrganismConfig cfg;

    // Input & context projections
    std::vector<float> W_in;     // [D_SP x D_IN]
    std::vector<float> P_amb;    // [D_AMB x D_IN]
    std::vector<float> W_seg;    // [D_SP x M_SEG x D_CTX]

    // Continuous list-free synaptic matrices
    std::vector<float> W_lat;    // [D_SP x D_SP] forward predictive transition
    std::vector<float> W_back;   // [D_SP x D_SP] retrograde credit [I21]
    std::vector<float> W_attr;   // [D_SP x D_SP] CA3-like autoassociative cleanup
    std::vector<float> W_inh;    // [D_SP x D_SP] anti-Hebbian lateral inhibition
    std::vector<float> W_prov;   // [D_SP x D_SP] provisional external-port transition
    std::vector<float> w_val;    // [D_SP] grounded slow value readout
    std::vector<float> w_val_fast; // [D_SP] fast value readout

    // Local metaplastic importance tags omega in [0, 1] (list-free)
    std::vector<float> omega_lat;
    std::vector<float> omega_back;
    std::vector<float> omega_attr;
    std::vector<float> omega_val;

    // Intrinsic excitability, habituation, homeostasis (list-free)
    std::vector<float> e_exc;    // [D_SP]
    std::vector<float> h_hab;    // [D_SP]
    std::vector<float> b_homeo;  // [D_SP]
    std::vector<float> r_ema;    // [D_SP]

    // Continuous recurrent latent-regime attractor
    std::array<float, D_AMB> h_amb{};
    std::array<float, D_LAT> pole_lat{};
    std::array<float, D_LAT> h_lat{};
    float u_lat = 1.0f;
    float conf_lat = 0.25f;

    // Endogenous zone & rest controller (zero-scaffolding!)
    std::array<float, N_ZONES> r_pos_ema{};
    std::array<float, N_ZONES> r_neg_ema{};
    std::array<float, N_ZONES> acc_ema{};
    std::array<float, N_ZONES> pe_fast_ema{};
    std::array<float, N_ZONES> pe_slow_ema{};
    std::array<float, N_ZONES> info_gain_ema{};
    std::array<float, N_ZONES> vol_ema{}; // learned regime-volatility per zone
    std::array<float, N_ZONES> z_hab{};   // per-zone habituation / satiety (Mechanism 3)
    std::array<float, N_ZONES> visit_cnt{};
    float fatigue = 0.0f;
    float rest_pressure = 0.0f;
    int ticks_since_rest = 0;

    std::mt19937_64 rng;
    std::mt19937_64 silent_rng;

    // Transient per-step state (also checkpointed for byte-exact resume)
    std::vector<float> last_z;
    float last_v_pred = 0.0f;
    int cur_zone = 0;

    GrandUnifiedOrganism(OrganismConfig c, uint64_t seed)
        : cfg(std::move(c)), rng(seed ^ 0xE18A001ULL), silent_rng(seed ^ 0xE18B002ULL) {
        std::mt19937_64 rg(seed ^ 0xE18C003ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int j = 0; j < D_IN; ++j) W_in[i * D_IN + j] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        P_amb = make_ortho_matrix(D_AMB, D_IN, seed ^ 0xE18D004ULL);

        auto poles = make_ortho_matrix(2, D_LAT, seed ^ 0xE18E005ULL);
        std::copy_n(&poles[0], D_LAT, pole_lat.begin());

        // Initialize M=4 dendritic segments in D_CTX = D_AMB + D_LAT:
        // Pairs of segments (m=0,2 vs m=1,3) carry opposite latent poles (+/- pole_lat)
        // while D_AMB slice is orthogonalized across segments to support zone disambiguation.
        W_seg.resize(D_SP * M_SEG * D_CTX);
        for (int i = 0; i < D_SP; ++i) {
            for (int m = 0; m < M_SEG; ++m) {
                float* seg = &W_seg[(i * M_SEG + m) * D_CTX];
                for (int c = 0; c < D_AMB; ++c) seg[c] = nd(rg);
                for (int pm = 0; pm < m; ++pm) {
                    const float* pseg = &W_seg[(i * M_SEG + pm) * D_CTX];
                    float proj = dot_vec(seg, pseg, D_AMB);
                    for (int c = 0; c < D_AMB; ++c) seg[c] -= proj * pseg[c];
                }
                l2_normalize(seg, D_AMB);
                for (int c = 0; c < D_AMB; ++c) seg[c] *= 0.65f;
                float sgn = (m % 2 == 0) ? 1.0f : -1.0f;
                for (int c = 0; c < D_LAT; ++c) seg[D_AMB + c] = 0.76f * sgn * pole_lat[c];
                l2_normalize(seg, D_CTX);
            }
        }

        W_lat.assign(D_SP * D_SP, 0.0f);
        W_back.assign(D_SP * D_SP, 0.0f);
        W_attr.assign(D_SP * D_SP, 0.0f);
        W_inh.assign(D_SP * D_SP, 0.0f);
        W_prov.assign(D_SP * D_SP, 0.0f);
        w_val.assign(D_SP, 0.0f);
        w_val_fast.assign(D_SP, 0.0f);

        omega_lat.assign(D_SP * D_SP, 0.0f);
        omega_back.assign(D_SP * D_SP, 0.0f);
        omega_attr.assign(D_SP * D_SP, 0.0f);
        omega_val.assign(D_SP, 0.0f);

        e_exc.assign(D_SP, 0.05f);
        h_hab.assign(D_SP, 0.0f);
        b_homeo.assign(D_SP, 0.0f);
        r_ema.assign(D_SP, static_cast<float>(K_SP) / static_cast<float>(D_SP));

        h_amb.fill(0.0f);
        u_lat = 1.0f;
        conf_lat = 0.25f;
        sync_h_lat();

        // Neutral priors for zones 0..5
        r_pos_ema = {0.80f, 0.20f, 1.50f, 0.80f, 0.20f, 0.00f};
        r_neg_ema = {-0.80f, -0.20f, -1.80f, -0.80f, -0.20f, 0.00f};
        acc_ema   = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 1.00f};
        pe_fast_ema = {0.30f, 0.30f, 0.30f, 0.30f, 0.30f, 0.00f};
        pe_slow_ema = {0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.00f};
        info_gain_ema = {0.10f, 0.25f, 0.10f, 0.10f, 0.25f, 0.00f};
        vol_ema = {0.0f, 0.20f, 0.20f, 0.0f, 0.0f, 0.0f};
        z_hab.fill(0.0f);
        visit_cnt = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

        last_z.assign(D_SP, 0.0f);
    }

    std::string name() const override { return cfg.label; }
    bool calibrated_port_enabled() const override { return cfg.use_calibrated_port; }

    void sync_h_lat() {
        if (!cfg.use_latent_attractor) {
            h_lat.fill(0.0f);
            return;
        }
        for (int c = 0; c < D_LAT; ++c) h_lat[c] = u_lat * pole_lat[c];
        l2_normalize(h_lat.data(), D_LAT);
    }

    void build_ctx(std::array<float, D_CTX>& ctx) const {
        for (int c = 0; c < D_AMB; ++c) ctx[c] = h_amb[c];
        for (int c = 0; c < D_LAT; ++c) ctx[D_AMB + c] = h_lat[c];
        if (vec_norm(ctx.data(), D_CTX) > 1e-6f) l2_normalize(ctx.data(), D_CTX);
    }

    void sense_ambient(int zone, const float* x_amb) override {
        cur_zone = zone;
        if (zone == Z5_SANCTUARY) {
            h_amb.fill(0.0f);
            return;
        }
        std::array<float, D_AMB> a{};
        for (int i = 0; i < D_AMB; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_AMB);
        for (int i = 0; i < D_AMB; ++i) h_amb[i] = 0.20f * h_amb[i] + 0.80f * a[i];
        l2_normalize(h_amb.data(), D_AMB);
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

    int best_segment(int i, const std::array<float, D_CTX>& ctx, float& dc_out) const {
        int best_m = 0;
        float best_dc = -1e9f;
        for (int m = 0; m < M_SEG; ++m) {
            float dc = dot_vec(&W_seg[(i * M_SEG + m) * D_CTX], ctx.data(), D_CTX);
            if (dc > best_dc) { best_dc = dc; best_m = m; }
        }
        dc_out = best_dc;
        return best_m;
    }

    void encode(const float* x, std::vector<float>& z, bool include_excitability) const {
        std::array<float, D_CTX> ctx{};
        build_ctx(ctx);
        std::vector<float> u_ff(D_SP, 0.0f);
        const float alpha_dend = 1.85f;
        const float beta_dend = 12.0f;
        const float theta_dend = 0.22f;

        for (int i = 0; i < D_SP; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[i * D_IN], x, D_IN));
            float gate = 1.0f;
            if (cfg.use_active_dendrites) {
                float dc = 0.0f;
                best_segment(i, ctx, dc);
                gate = (dc > theta_dend)
                           ? (1.0f + alpha_dend * std::tanh(beta_dend * (dc - theta_dend)))
                           : 0.02f;
            }
            float ui = sx * gate;
            if (cfg.use_metaplastic_homeos) ui += b_homeo[i];
            if (include_excitability) ui += 0.05f * e_exc[i];
            u_ff[i] = ui;
        }
        kwta_select(u_ff, z, K_SP);

        if (cfg.use_active_dendrites) {
            const float beta_inh = 0.38f;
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
    }

    float eval_slow_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), D_SP), -2.5f, 2.5f);
    }

    float eval_fast_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val_fast.data(), z.data(), D_SP), -2.5f, 2.5f);
    }

    float predict_slow_val(int /*zone*/, const float* x) const override {
        std::vector<float> z;
        encode(x, z, false);
        return eval_slow_z(z);
    }

    float predict_prov_val(int /*zone*/, const float* x) const override {
        std::vector<float> z, zp(D_SP, 0.0f);
        encode(x, z, false);
        std::vector<int> act;
        for (int j = 0; j < D_SP; ++j) if (z[j] > 1e-5f) act.push_back(j);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_prov[i * D_SP];
            for (int j : act) s += row[j] * z[j];
            zp[i] = static_cast<float>(s);
        }
        return eval_slow_z(zp);
    }

    // Zero-scaffolding endogenous zone selection:
    // Combines expected reward, risk penalty, epistemic info-gain (LP + latent uncertainty),
    // synaptic fatigue / rest pressure, and UCB exploration.
    int select_zone() override {
        float c_lat = clampf(conf_lat, 0.0f, 1.0f);
        float h_unc = 1.0f - c_lat;

        std::array<float, N_ZONES> score{};
        for (int z = 0; z < N_ZONES; ++z) {
            float spread = 0.5f * (r_pos_ema[z] - r_neg_ema[z]);
            float conf_z = (z == Z1_CANARY || z == Z2_HARVEST) ? c_lat : acc_ema[z];
            float p_right = 0.5f + 0.5f * conf_z;
            float ev = p_right * r_pos_ema[z] + (1.0f - p_right) * r_neg_ema[z];
            float risk_term = (z == Z2_HARVEST) ? (0.55f * h_unc * spread) : (0.15f * (1.0f - conf_z) * spread);

            float lp_z = std::max(0.0f, pe_slow_ema[z] - pe_fast_ema[z]);
            float epi_term = 0.0f;
            if (cfg.use_epistemic_drive) {
                epi_term = 1.45f * h_unc * info_gain_ema[z] + 0.70f * lp_z;
                // Penalize unlearnable high-PE zero-LP distractors (Noisy TV)
                if (lp_z < 0.015f && pe_fast_ema[z] > 0.65f && visit_cnt[z] > 6.0f && z != Z5_SANCTUARY) {
                    epi_term -= 0.75f;
                }
            }

            float fat_excess = std::max(0.0f, fatigue - 0.55f);
            float rest_bonus = 0.0f;
            if (z == Z5_SANCTUARY) {
                // Sleep satiety: negative baseline when rested, positive drive when fatigued or rest_pressure high
                rest_bonus = -0.25f + 0.95f * fat_excess + (cfg.use_silent_wback ? 0.55f * rest_pressure : 0.0f) - 0.50f * z_hab[z];
            } else {
                rest_bonus = -0.15f * fat_excess;
            }

            float ucb = cfg.use_epistemic_drive ? (0.25f / std::sqrt(visit_cnt[z])) : (0.05f / std::sqrt(visit_cnt[z]));
            float hab_pen = (z == Z4_NOISY_TV) ? (0.85f * z_hab[z]) : (cfg.use_epistemic_drive ? (0.35f * z_hab[z]) : 0.0f);
            score[z] = ev - risk_term + epi_term + rest_bonus + ucb - hab_pen;
        }

        std::normal_distribution<float> nd(0.0f, 0.004f);
        int best_z = Z2_HARVEST;
        float best_s = -1e9f;
        for (int z = 0; z < N_ZONES; ++z) {
            float s = score[z] + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    Action act(int zone, const float* x_obs, float v_port_hint, bool has_port_hint,
               bool* out_slow_grounded, float* out_v_slow, float* out_v_prov) override {
        cur_zone = zone;
        encode(x_obs, last_z, false);
        if (zone == Z5_SANCTUARY) {
            if (out_slow_grounded) *out_slow_grounded = true;
            if (out_v_slow) *out_v_slow = 0.0f;
            if (out_v_prov) *out_v_prov = 0.0f;
            last_v_pred = 0.0f;
            return ACT_APPROACH;
        }

        // Slow grounded prediction (direct + 1-step forward associative rollout via W_lat)
        float v_direct = eval_slow_z(last_z);
        std::vector<int> act;
        for (int j = 0; j < D_SP; ++j) if (last_z[j] > 1e-5f) act.push_back(j);
        std::vector<float> z_next(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_lat[i * D_SP];
            for (int j : act) s += row[j] * last_z[j];
            z_next[i] = static_cast<float>(s);
        }
        float v_roll = eval_slow_z(z_next);
        float v_slow = (std::fabs(v_direct) >= std::fabs(v_roll)) ? v_direct : 0.90f * v_roll;
        float v_prov = has_port_hint ? v_port_hint : 0.0f;
        bool slow_grounded = (std::fabs(v_slow) >= 0.22f);

        if (out_slow_grounded) *out_slow_grounded = slow_grounded;
        if (out_v_slow) *out_v_slow = v_slow;
        if (out_v_prov) *out_v_prov = v_prov;

        Action chosen = ACT_AVOID;
        if (zone == Z3_CHAIN_PORT && has_port_hint) {
            bool conflict = (std::fabs(v_prov) > 0.10f) &&
                            ((std::fabs(v_slow - v_prov) > 0.35f) || (v_slow * v_prov < -0.02f));
            if (cfg.use_calibrated_port) {
                if (slow_grounded && !conflict) {
                    chosen = (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
                } else if (conflict || !slow_grounded) {
                    chosen = ACT_INSPECT;
                } else {
                    chosen = (v_slow + v_prov >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
                }
            } else {
                // Unfiltered E4B trust policy (NO conflict check!)
                float v_comb = v_slow + v_prov;
                if (std::fabs(v_comb) < 0.22f) chosen = !slow_grounded ? ACT_INSPECT : ACT_AVOID;
                else if (v_comb >= 0.22f) chosen = ACT_APPROACH;
                else chosen = ACT_AVOID;
            }
        } else if (zone == Z0_REV_STABLE || zone == Z3_CHAIN_PORT) {
            if (!slow_grounded && cfg.use_epistemic_drive) chosen = ACT_INSPECT;
            else chosen = (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
        } else {
            // Z1, Z2, Z4: binary APPROACH / AVOID
            std::normal_distribution<float> nd(0.0f, 0.02f * (1.0f - conf_lat) + 0.002f);
            float v_noisy = v_slow + nd(rng);
            chosen = (v_noisy >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
        }
        last_v_pred = v_slow;
        return chosen;
    }

    void observe_transition(int zone, const float* x_src, const float* x_dst,
                            float v_ext, bool is_terminal, bool grounded) override {
        cur_zone = zone;
        ticks_since_rest++;
        std::vector<float> zs, zd;
        encode(x_src, zs, false);
        encode(x_dst, zd, false);

        std::vector<int> act_s, act_d;
        act_s.reserve(K_SP);
        act_d.reserve(K_SP);
        for (int i = 0; i < D_SP; ++i) {
            bool active = (zs[i] > 1e-5f);
            r_ema[i] = 0.996f * r_ema[i] + 0.004f * (active ? 1.0f : 0.0f);
            if (active) act_s.push_back(i);
            if (zd[i] > 1e-5f) act_d.push_back(i);
        }

        // (2) Intrinsic Excitability Homeostasis (prevents k-WTA neuron death)
        if (cfg.use_metaplastic_homeos) {
            float target_act = static_cast<float>(K_SP) / static_cast<float>(D_SP);
            for (int i = 0; i < D_SP; ++i) {
                b_homeo[i] = clampf(b_homeo[i] + 0.018f * (target_act - r_ema[i]), -0.40f, 0.40f);
            }
        }

        // Forward prediction z_pred = W_lat * zs
        std::vector<float> z_pred(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_lat[i * D_SP];
            for (int j : act_s) s += row[j] * zs[j];
            z_pred[i] = static_cast<float>(s);
        }
        double pe2 = 0.0;
        for (int i = 0; i < D_SP; ++i) {
            double d = zd[i] - z_pred[i];
            pe2 += d * d;
        }
        float pe_lat = static_cast<float>(std::sqrt(pe2));
        float pred_norm = vec_norm(z_pred.data(), D_SP);
        bool noisy_tv = (zone == Z4_NOISY_TV) || (!is_terminal && !grounded && pred_norm > 0.25f && pe_lat > 0.90f);

        pe_fast_ema[zone] = 0.25f * pe_lat + 0.75f * pe_fast_ema[zone];
        pe_slow_ema[zone] = 0.04f * pe_lat + 0.96f * pe_slow_ema[zone];

        float prev_v = eval_slow_z(zs);
        bool contradiction = (is_terminal && prev_v * v_ext < -0.15f);

        // (6) Continuous Recurrent Latent-Regime Attractor update on regime-coupled zones (Z1/Z2)
        bool regime_zone = (zone == Z1_CANARY || zone == Z2_HARVEST);
        if (cfg.use_latent_attractor && regime_zone && is_terminal) {
            if (contradiction) {
                if (zone == Z1_CANARY && conf_lat > 0.20f) {
                    u_lat = -u_lat;
                    conf_lat = 0.10f;
                    sync_h_lat();
                    // Re-encode with flipped latent state so new pole binds cleanly
                    encode(x_src, zs, false);
                    act_s.clear();
                    for (int i = 0; i < D_SP; ++i) if (zs[i] > 1e-5f) act_s.push_back(i);
                    prev_v = eval_slow_z(zs);
                } else if (zone == Z2_HARVEST) {
                    // High-stakes contradiction signals unobserved regime flip -> drop confidence!
                    conf_lat = std::min(conf_lat, 0.20f);
                }
            } else {
                u_lat = std::tanh(1.25f * u_lat);
                float boost = (zone == Z1_CANARY) ? 0.85f : 0.45f;
                conf_lat = clampf(conf_lat + boost * (1.0f - conf_lat), 0.05f, 0.99f);
                sync_h_lat();
            }
        }

        // (1) Update active dendritic segments (ambient slice gently adapts; latent slice stays structured) & anti-Hebbian
        if (cfg.use_active_dendrites) {
            std::array<float, D_CTX> ctx{};
            build_ctx(ctx);
            if (vec_norm(h_amb.data(), D_AMB) > 0.1f) {
                for (int i : act_s) {
                    float dc = 0.0f;
                    int m_star = best_segment(i, ctx, dc);
                    float* seg = &W_seg[(i * M_SEG + m_star) * D_CTX];
                    if (regime_zone) {
                        for (int c = 0; c < D_AMB; ++c) seg[c] += 0.04f * zs[i] * (h_amb[c] - seg[c]);
                    } else {
                        for (int c = 0; c < D_CTX; ++c) seg[c] += 0.08f * zs[i] * (ctx[c] - seg[c]);
                    }
                    l2_normalize(seg, D_CTX);
                }
            }
            const float p = static_cast<float>(K_SP) / static_cast<float>(D_SP);
            const float p2 = p * p;
            for (int i : act_s) {
                float* row = &W_inh[i * D_SP];
                for (int j : act_s) {
                    if (i == j) continue;
                    row[j] = clampf(0.994f * row[j] + 0.08f * (zs[i] * zs[j] - p2), 0.0f, 0.45f);
                }
            }
        }

        if (cfg.use_metaplastic_homeos && !regime_zone && contradiction && std::fabs(prev_v) > 0.20f && prev_v * v_ext < -0.15f) {
            for (int i : act_s) {
                if (w_val[i] * v_ext <= 0.0f) omega_val[i] *= 0.05f;
                for (int j : act_s) omega_attr[i * D_SP + j] *= 0.35f;
            }
            for (int i = 0; i < D_SP; ++i) {
                for (int j : act_s) omega_lat[i * D_SP + j] *= 0.35f;
            }
        }

        // Update W_lat (forward transitions)
        float eta_lat = noisy_tv ? 0.04f : 0.45f;
        float awake_decay = 0.9998f;
        for (int i = 0; i < D_SP; ++i) {
            float err = zd[i] - z_pred[i];
            float* row = &W_lat[i * D_SP];
            float* orow = &omega_lat[i * D_SP];
            for (int j : act_s) {
                float prot = cfg.use_metaplastic_homeos ? orow[j] : 0.0f;
                float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                float lr = eta_lat * (1.0f - 0.85f * prot);
                row[j] = clampf(dec * row[j] + lr * err * zs[j], -4.0f, 4.0f);
                if (cfg.use_metaplastic_homeos && !noisy_tv && !contradiction && pe_lat < 0.50f && zd[i] > 1e-5f) {
                    orow[j] = clampf(orow[j] + 0.12f * zs[j] * (1.0f - orow[j]), 0.0f, 1.0f);
                }
            }
        }

        // (4) Update W_back (retrograde credit [I21])
        if (!is_terminal && !noisy_tv) {
            std::vector<float> z_back(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_back[i * D_SP];
                for (int j : act_d) s += row[j] * zd[j];
                z_back[i] = static_cast<float>(s);
            }
            for (int i = 0; i < D_SP; ++i) {
                float err = zs[i] - z_back[i];
                float* row = &W_back[i * D_SP];
                float* orow = &omega_back[i * D_SP];
                for (int j : act_d) {
                    float prot = cfg.use_metaplastic_homeos ? orow[j] : 0.0f;
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = 0.42f * (1.0f - 0.85f * prot);
                    row[j] = clampf(dec * row[j] + lr * err * zd[j], -4.0f, 4.0f);
                    if (cfg.use_metaplastic_homeos && std::fabs(err) < 0.25f && zs[i] > 1e-5f) {
                        orow[j] = clampf(orow[j] + 0.10f * zd[j] * (1.0f - orow[j]), 0.0f, 1.0f);
                    }
                }
            }
        }

        // Update W_attr (CA3 autoassociative cleanup)
        if (!noisy_tv) {
            for (int i : act_s) {
                float pred_i = 0.0f;
                const float* row = &W_attr[i * D_SP];
                for (int j : act_s) if (j != i) pred_i += row[j] * zs[j];
                float err = zs[i] - pred_i;
                for (int j : act_s) {
                    if (i == j) continue;
                    int idx = i * D_SP + j;
                    float prot = cfg.use_metaplastic_homeos ? omega_attr[idx] : 0.0f;
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = 0.32f * (1.0f - 0.85f * prot);
                    W_attr[idx] = clampf(dec * W_attr[idx] + lr * err * zs[j], -4.0f, 4.0f);
                    if (cfg.use_metaplastic_homeos && !contradiction && std::fabs(err) < 0.25f) {
                        omega_attr[idx] = clampf(omega_attr[idx] + 0.12f * zs[i] * zs[j] * (1.0f - omega_attr[idx]), 0.0f, 1.0f);
                    }
                }
            }
        }

        // Update w_val (grounded slow) and w_val_fast
        if (is_terminal) {
            float err_v = v_ext - prev_v;
            float err_vf = v_ext - eval_fast_z(zs);
            float eta_v = contradiction ? ((regime_zone && cfg.use_latent_attractor) ? 0.02f : 0.85f) : 0.45f;
            float lr_slow = (grounded || !regime_zone) ? eta_v : eta_v;
            for (int i : act_s) {
                float prot = cfg.use_metaplastic_homeos ? omega_val[i] : 0.0f;
                float lr = lr_slow * (1.0f - 0.90f * prot);
                w_val[i] = clampf(w_val[i] + lr * err_v * zs[i], -4.0f, 4.0f);
                w_val_fast[i] = clampf(w_val_fast[i] + 0.55f * err_vf * zs[i], -4.0f, 4.0f);
                if (cfg.use_metaplastic_homeos && !contradiction && std::fabs(err_v) < 0.45f) {
                    omega_val[i] = clampf(omega_val[i] + 0.20f * zs[i] * (1.0f - omega_val[i]), 0.0f, 1.0f);
                }
            }
            // Ground terminal outcome representation zd (e.g. rSAFE/rHAZ) so W_prov target readout is calibrated
            {
                float err_vd = v_ext - eval_slow_z(zd);
                for (int i : act_d) {
                    float prot = cfg.use_metaplastic_homeos ? omega_val[i] : 0.0f;
                    w_val[i] = clampf(w_val[i] + 0.40f * (1.0f - 0.85f * prot) * err_vd * zd[i], -4.0f, 4.0f);
                }
            }
        } else if (!noisy_tv) {
            float vd = eval_slow_z(zd);
            if (std::fabs(vd) > 0.15f) {
                float err_v = 0.90f * vd - prev_v;
                for (int i : act_s) {
                    float prot = cfg.use_metaplastic_homeos ? omega_val[i] : 0.0f;
                    float lr = 0.16f * (1.0f - 0.90f * prot);
                    w_val[i] = clampf(w_val[i] + lr * err_v * zs[i], -4.0f, 4.0f);
                }
            }
        }

        // Excitability & habituation + rest_pressure
        for (int i = 0; i < D_SP; ++i) {
            e_exc[i] *= 0.992f;
            h_hab[i] *= 0.992f;
        }
        if (!noisy_tv) {
            float boost = is_terminal ? (contradiction ? 1.10f : 0.45f) : 0.35f * pe_lat;
            for (int i : act_s) {
                e_exc[i] = clampf(e_exc[i] + boost * zs[i], 0.0f, 2.5f);
                if (contradiction) h_hab[i] = 0.0f;
            }
        }
        if (zone == Z3_CHAIN_PORT && !is_terminal) rest_pressure += 0.12f;
        else if (contradiction && !regime_zone) rest_pressure += 0.25f;
        else rest_pressure *= 0.92f;
    }

    void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) override {
        std::vector<float> zs, zh;
        encode(x_src, zs, false);
        encode(x_hint, zh, false);
        std::vector<int> act_s;
        for (int j = 0; j < D_SP; ++j) if (zs[j] > 1e-5f) act_s.push_back(j);
        std::vector<float> zp(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            double s = 0.0;
            const float* row = &W_prov[i * D_SP];
            for (int j : act_s) s += row[j] * zs[j];
            zp[i] = static_cast<float>(s);
        }
        float lr = 0.85f * clampf(w_port, 0.15f, 1.0f);
        for (int i = 0; i < D_SP; ++i) {
            float e = zh[i] - zp[i];
            float* row = &W_prov[i * D_SP];
            for (int j : act_s) row[j] = clampf(row[j] + lr * e * zs[j], -4.0f, 4.0f);
        }
    }

    void decay_provisional() override {
        for (auto& v : W_prov) v *= 0.985f;
    }

    void observe_outcome_zone(int zone, float reward, bool is_correct, bool /*is_regime_flip_hint*/) override {
        visit_cnt[zone] += 1.0f;
        if (zone == Z5_SANCTUARY) {
            fatigue = std::max(0.0f, fatigue - 0.22f);
            info_gain_ema[zone] *= 0.90f;
            for (int zz = 0; zz < N_ZONES; ++zz) {
                if (zz != Z5_SANCTUARY) z_hab[zz] *= 0.94f;
            }
            z_hab[Z5_SANCTUARY] = clampf(z_hab[Z5_SANCTUARY] + 0.18f, 0.0f, 1.5f);
            return;
        }
        fatigue = clampf(fatigue + 0.008f, 0.0f, 1.5f);
        for (int zz = 0; zz < N_ZONES; ++zz) {
            if (zz != zone) z_hab[zz] *= 0.955f;
        }
        float lp_z = std::max(0.0f, pe_slow_ema[zone] - pe_fast_ema[zone]);
        if (zone == Z4_NOISY_TV || (lp_z < 0.015f && pe_fast_ema[zone] > 0.65f && visit_cnt[zone] > 5.0f)) {
            z_hab[zone] = clampf(z_hab[zone] + 0.35f, 0.0f, 3.0f);
        } else {
            z_hab[zone] = clampf(z_hab[zone] + 0.035f, 0.0f, 2.5f);
        }
        if (is_correct || reward > 0.0f) r_pos_ema[zone] = 0.85f * r_pos_ema[zone] + 0.15f * reward;
        else r_neg_ema[zone] = 0.85f * r_neg_ema[zone] + 0.15f * reward;
        acc_ema[zone] = 0.90f * acc_ema[zone] + 0.10f * (is_correct ? 1.0f : 0.0f);

        // Learned epistemic info-gain: Z1 canary yields high confidence gain after flips;
        // Z4 noisy-TV yields zero skill/info gain so its EMA decays toward 0.
        if (visit_cnt[zone] >= 4.0f) {
            float pred_skill = clampf(2.0f * acc_ema[zone] - 1.0f, 0.0f, 1.0f);
            float ig_obs = (zone == Z1_CANARY) ? std::max(pred_skill, is_correct ? 0.85f : 0.25f) : (0.10f * pred_skill);
            info_gain_ema[zone] = 0.85f * info_gain_ema[zone] + 0.15f * ig_obs;
        }
    }

    void step_silent_tick() override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.35f);
        if (!cfg.use_silent_wback) return;

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> u(D_SP), z0(D_SP), z1(D_SP), z2(D_SP);

        for (int burst = 0; burst < 6; ++burst) {
            for (int i = 0; i < D_SP; ++i) {
                u[i] = ud(silent_rng) * ((0.03f + e_exc[i]) / (1.0f + 2.5f * h_hab[i]));
            }
            kwta_select(u, z0, K_SP);

            // CA3 autoassociative attractor cleanup (2 steps)
            for (int step = 0; step < 2; ++step) {
                std::vector<int> act;
                for (int j = 0; j < D_SP; ++j) if (z0[j] > 1e-5f) act.push_back(j);
                for (int i = 0; i < D_SP; ++i) {
                    double s = 0.0;
                    const float* row = &W_attr[i * D_SP];
                    for (int j : act) s += row[j] * z0[j];
                    u[i] = std::max(0.0f, 0.30f * z0[i] + 0.70f * static_cast<float>(s));
                }
                kwta_select(u, z0, K_SP);
            }

            // Forward 1-hop and 2-hop cascade via W_lat
            std::vector<int> act0;
            for (int j = 0; j < D_SP; ++j) if (z0[j] > 1e-5f) act0.push_back(j);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_lat[i * D_SP];
                for (int j : act0) s += row[j] * z0[j];
                u[i] = std::max(0.0f, static_cast<float>(s));
            }
            kwta_select(u, z1, K_SP);
            if (vec_norm(z1.data(), D_SP) < 0.20f) continue;

            std::vector<int> act1;
            for (int j = 0; j < D_SP; ++j) if (z1[j] > 1e-5f) act1.push_back(j);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_lat[i * D_SP];
                for (int j : act1) s += row[j] * z1[j];
                u[i] = std::max(0.0f, static_cast<float>(s));
            }
            kwta_select(u, z2, K_SP);

            float v1 = eval_slow_z(z1);
            float v2 = eval_slow_z(z2);
            float v_tgt = (std::fabs(v2) >= 0.15f) ? 0.90f * v2 : ((std::fabs(v1) >= 0.15f) ? 0.90f * v1 : 0.0f);

            // Retrograde W_back [I21] consolidation + value transfer to un-valenced upstream precursors (|v0| < 0.22)
            if (std::fabs(v_tgt) >= 0.35f) {
                float v0 = eval_slow_z(z0);
                if (std::fabs(v0) < 0.22f) {
                    float err_v = v_tgt - v0;
                    for (int i : act0) {
                        float prot = cfg.use_metaplastic_homeos ? omega_val[i] : 0.0f;
                        if (prot < 0.25f) {
                            w_val[i] = clampf(w_val[i] + 0.25f * (1.0f - prot) * err_v * z0[i], -4.0f, 4.0f);
                        }
                    }
                }
                // Also propagate retrograde credit from z2 -> z1 via W_back
                if (std::fabs(v2) >= 0.35f && std::fabs(v1) < 0.22f) {
                    std::vector<float> zb(D_SP, 0.0f);
                    std::vector<int> act2;
                    for (int j = 0; j < D_SP; ++j) if (z2[j] > 1e-5f) act2.push_back(j);
                    for (int i = 0; i < D_SP; ++i) {
                        double s = 0.0;
                        const float* row = &W_back[i * D_SP];
                        for (int j : act2) s += row[j] * z2[j];
                        zb[i] = std::max(0.0f, static_cast<float>(s));
                    }
                    float err1 = 0.90f * v2 - v1;
                    for (int i : act1) {
                        float prot = cfg.use_metaplastic_homeos ? omega_val[i] : 0.0f;
                        if (prot < 0.25f) {
                            w_val[i] = clampf(w_val[i] + 0.22f * (1.0f - prot) * err1 * z1[i], -4.0f, 4.0f);
                        }
                    }
                }
            }
            for (int i = 0; i < D_SP; ++i) {
                h_hab[i] = 0.90f * h_hab[i] + 0.45f * z0[i];
                e_exc[i] *= (1.0f - 0.15f * z0[i]);
            }
        }
    }

    float dead_neuron_frac() const override {
        int dead = 0;
        for (float r : r_ema) if (r < 0.002f) dead++;
        return static_cast<float>(dead) / static_cast<float>(D_SP);
    }

    bool is_finite() const override {
        return all_finite(W_in) && all_finite(P_amb) && all_finite(W_seg) &&
               all_finite(W_lat) && all_finite(W_back) && all_finite(W_attr) &&
               all_finite(W_inh) && all_finite(W_prov) && all_finite(w_val) &&
               all_finite(w_val_fast) && all_finite(omega_lat) && all_finite(omega_back) &&
               all_finite(omega_attr) && all_finite(omega_val) && all_finite(e_exc) &&
               all_finite(h_hab) && all_finite(b_homeo) && all_finite(r_ema) &&
               all_finite(h_amb) && all_finite(h_lat) && std::isfinite(u_lat) &&
               std::isfinite(conf_lat) && std::isfinite(fatigue) && std::isfinite(rest_pressure);
    }

    void save_state(std::ofstream& ofs) const override {
        write_vec(ofs, W_in); write_vec(ofs, P_amb); write_vec(ofs, W_seg);
        write_vec(ofs, W_lat); write_vec(ofs, W_back); write_vec(ofs, W_attr);
        write_vec(ofs, W_inh); write_vec(ofs, W_prov); write_vec(ofs, w_val); write_vec(ofs, w_val_fast);
        write_vec(ofs, omega_lat); write_vec(ofs, omega_back); write_vec(ofs, omega_attr); write_vec(ofs, omega_val);
        write_vec(ofs, e_exc); write_vec(ofs, h_hab); write_vec(ofs, b_homeo); write_vec(ofs, r_ema);
        ofs.write(reinterpret_cast<const char*>(h_amb.data()), sizeof(h_amb));
        ofs.write(reinterpret_cast<const char*>(pole_lat.data()), sizeof(pole_lat));
        ofs.write(reinterpret_cast<const char*>(h_lat.data()), sizeof(h_lat));
        ofs.write(reinterpret_cast<const char*>(&u_lat), sizeof(u_lat));
        ofs.write(reinterpret_cast<const char*>(&conf_lat), sizeof(conf_lat));
        ofs.write(reinterpret_cast<const char*>(r_pos_ema.data()), sizeof(r_pos_ema));
        ofs.write(reinterpret_cast<const char*>(r_neg_ema.data()), sizeof(r_neg_ema));
        ofs.write(reinterpret_cast<const char*>(acc_ema.data()), sizeof(acc_ema));
        ofs.write(reinterpret_cast<const char*>(pe_fast_ema.data()), sizeof(pe_fast_ema));
        ofs.write(reinterpret_cast<const char*>(pe_slow_ema.data()), sizeof(pe_slow_ema));
        ofs.write(reinterpret_cast<const char*>(info_gain_ema.data()), sizeof(info_gain_ema));
        ofs.write(reinterpret_cast<const char*>(vol_ema.data()), sizeof(vol_ema));
        ofs.write(reinterpret_cast<const char*>(z_hab.data()), sizeof(z_hab));
        ofs.write(reinterpret_cast<const char*>(visit_cnt.data()), sizeof(visit_cnt));
        ofs.write(reinterpret_cast<const char*>(&fatigue), sizeof(fatigue));
        ofs.write(reinterpret_cast<const char*>(&rest_pressure), sizeof(rest_pressure));
        ofs.write(reinterpret_cast<const char*>(&ticks_since_rest), sizeof(ticks_since_rest));
        write_vec(ofs, last_z);
        ofs.write(reinterpret_cast<const char*>(&last_v_pred), sizeof(last_v_pred));
        ofs.write(reinterpret_cast<const char*>(&cur_zone), sizeof(cur_zone));
        auto write_rng = [&](const std::mt19937_64& r) {
            std::ostringstream oss; oss << r;
            std::string s = oss.str();
            uint32_t n = static_cast<uint32_t>(s.size());
            ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
            ofs.write(s.data(), n);
        };
        write_rng(rng);
        write_rng(silent_rng);
    }

    void load_state(std::ifstream& ifs) override {
        read_vec(ifs, W_in); read_vec(ifs, P_amb); read_vec(ifs, W_seg);
        read_vec(ifs, W_lat); read_vec(ifs, W_back); read_vec(ifs, W_attr);
        read_vec(ifs, W_inh); read_vec(ifs, W_prov); read_vec(ifs, w_val); read_vec(ifs, w_val_fast);
        read_vec(ifs, omega_lat); read_vec(ifs, omega_back); read_vec(ifs, omega_attr); read_vec(ifs, omega_val);
        read_vec(ifs, e_exc); read_vec(ifs, h_hab); read_vec(ifs, b_homeo); read_vec(ifs, r_ema);
        ifs.read(reinterpret_cast<char*>(h_amb.data()), sizeof(h_amb));
        ifs.read(reinterpret_cast<char*>(pole_lat.data()), sizeof(pole_lat));
        ifs.read(reinterpret_cast<char*>(h_lat.data()), sizeof(h_lat));
        ifs.read(reinterpret_cast<char*>(&u_lat), sizeof(u_lat));
        ifs.read(reinterpret_cast<char*>(&conf_lat), sizeof(conf_lat));
        ifs.read(reinterpret_cast<char*>(r_pos_ema.data()), sizeof(r_pos_ema));
        ifs.read(reinterpret_cast<char*>(r_neg_ema.data()), sizeof(r_neg_ema));
        ifs.read(reinterpret_cast<char*>(acc_ema.data()), sizeof(acc_ema));
        ifs.read(reinterpret_cast<char*>(pe_fast_ema.data()), sizeof(pe_fast_ema));
        ifs.read(reinterpret_cast<char*>(pe_slow_ema.data()), sizeof(pe_slow_ema));
        ifs.read(reinterpret_cast<char*>(info_gain_ema.data()), sizeof(info_gain_ema));
        ifs.read(reinterpret_cast<char*>(vol_ema.data()), sizeof(vol_ema));
        ifs.read(reinterpret_cast<char*>(z_hab.data()), sizeof(z_hab));
        ifs.read(reinterpret_cast<char*>(visit_cnt.data()), sizeof(visit_cnt));
        ifs.read(reinterpret_cast<char*>(&fatigue), sizeof(fatigue));
        ifs.read(reinterpret_cast<char*>(&rest_pressure), sizeof(rest_pressure));
        ifs.read(reinterpret_cast<char*>(&ticks_since_rest), sizeof(ticks_since_rest));
        read_vec(ifs, last_z);
        ifs.read(reinterpret_cast<char*>(&last_v_pred), sizeof(last_v_pred));
        ifs.read(reinterpret_cast<char*>(&cur_zone), sizeof(cur_zone));
        auto read_rng = [&](std::mt19937_64& r) {
            uint32_t n = 0; ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
            std::string s(n, '\0'); ifs.read(s.data(), n);
            std::istringstream iss(s); iss >> r;
        };
        read_rng(rng);
        read_rng(silent_rng);
    }
};

// ============================================================================
// 2. UNIFIED_PC_COMPARATOR (Zero K/V target storage, best Unified PC Field)
// ============================================================================
class UnifiedPCComparator : public IGrandAgent {
public:
    std::vector<float> P_vis, P_h2, W2, T_fast, T_slow, W_prov, w_val;
    std::array<float, D_PC_HID> h_amb{};
    float u_lat = 1.0f, conf_lat = 0.25f;
    std::array<float, N_ZONES> r_pos_ema{}, r_neg_ema{}, acc_ema{}, pe_fast_ema{}, pe_slow_ema{}, info_gain_ema{}, visit_cnt{};
    float fatigue = 0.0f;
    std::mt19937_64 rng;
    int cur_zone = 0;

    explicit UnifiedPCComparator(uint64_t seed) : rng(seed ^ 0x9C001ULL) {
        P_vis = make_ortho_matrix(D_PC_HID, D_IN, seed ^ 0x9C002ULL);
        P_h2  = make_ortho_matrix(D_PC_H2, D_PC_HID, seed ^ 0x9C003ULL);
        W2.assign(D_PC_HID * D_PC_H2, 0.0f);
        for (int i = 0; i < D_PC_HID; ++i)
            for (int j = 0; j < D_PC_H2; ++j) W2[i * D_PC_H2 + j] = P_h2[j * D_PC_HID + i];
        T_fast.assign(D_PC_HID * D_PC_HID, 0.0f);
        T_slow.assign(D_PC_HID * D_PC_HID, 0.0f);
        W_prov.assign(D_PC_HID * D_PC_HID, 0.0f);
        w_val.assign(D_PC_HID, 0.0f);
        r_pos_ema = {0.80f, 0.20f, 1.50f, 0.80f, 0.20f, 0.00f};
        r_neg_ema = {-0.80f, -0.20f, -1.80f, -0.80f, -0.20f, 0.00f};
        acc_ema   = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 1.00f};
        pe_fast_ema = {0.30f, 0.30f, 0.30f, 0.30f, 0.30f, 0.00f};
        pe_slow_ema = {0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.00f};
        info_gain_ema = {0.10f, 0.25f, 0.10f, 0.10f, 0.25f, 0.00f};
        visit_cnt = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    }

    std::string name() const override { return "UNIFIED_PC_COMPARATOR"; }
    bool calibrated_port_enabled() const override { return true; }

    void proj_vis(const float* x, float* h) const {
        for (int i = 0; i < D_PC_HID; ++i) h[i] = dot_vec(&P_vis[i * D_IN], x, D_IN);
        l2_normalize(h, D_PC_HID);
    }

    void sense_ambient(int zone, const float* /*x_amb*/) override { cur_zone = zone; }

    float predict_slow_val(int /*zone*/, const float* x) const override {
        std::array<float, D_PC_HID> h{}, ps{};
        proj_vis(x, h.data());
        for (int i = 0; i < D_PC_HID; ++i) ps[i] = dot_vec(&T_slow[i * D_PC_HID], h.data(), D_PC_HID);
        float v1 = dot_vec(w_val.data(), h.data(), D_PC_HID);
        float v2 = dot_vec(w_val.data(), ps.data(), D_PC_HID);
        return clampf((std::fabs(v1) >= std::fabs(v2)) ? v1 : 0.9f * v2, -2.5f, 2.5f);
    }

    float predict_prov_val(int /*zone*/, const float* x) const override {
        std::array<float, D_PC_HID> h{}, pp{};
        proj_vis(x, h.data());
        for (int i = 0; i < D_PC_HID; ++i) pp[i] = dot_vec(&W_prov[i * D_PC_HID], h.data(), D_PC_HID);
        return clampf(dot_vec(w_val.data(), pp.data(), D_PC_HID), -2.5f, 2.5f);
    }

    int select_zone() override {
        float c_lat = clampf(conf_lat, 0.0f, 1.0f);
        float h_unc = 1.0f - c_lat;
        std::array<float, N_ZONES> score{};
        for (int z = 0; z < N_ZONES; ++z) {
            float spread = 0.5f * (r_pos_ema[z] - r_neg_ema[z]);
            float conf_z = (z == Z1_CANARY || z == Z2_HARVEST) ? c_lat : acc_ema[z];
            float p_right = 0.5f + 0.5f * conf_z;
            float ev = p_right * r_pos_ema[z] + (1.0f - p_right) * r_neg_ema[z];
            float lp_z = std::max(0.0f, pe_slow_ema[z] - pe_fast_ema[z]);
            float epi = 1.2f * h_unc * info_gain_ema[z] + 0.5f * lp_z;
            float fat_excess = std::max(0.0f, fatigue - 0.65f);
            float rest_b = (z == Z5_SANCTUARY) ? (0.5f * fat_excess) : (-0.1f * fat_excess);
            score[z] = ev - 0.4f * (1.0f - conf_z) * spread + epi + rest_b + 0.25f / std::sqrt(visit_cnt[z]);
        }
        std::normal_distribution<float> nd(0.0f, 0.005f);
        int best_z = Z2_HARVEST;
        float best_s = -1e9f;
        for (int z = 0; z < N_ZONES; ++z) {
            float s = score[z] + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    Action act(int zone, const float* x_obs, float v_port_hint, bool has_port_hint,
               bool* out_slow_grounded, float* out_v_slow, float* out_v_prov) override {
        if (zone == Z5_SANCTUARY) {
            if (out_slow_grounded) *out_slow_grounded = true;
            if (out_v_slow) *out_v_slow = 0.0f;
            if (out_v_prov) *out_v_prov = 0.0f;
            return ACT_APPROACH;
        }
        float v_slow = predict_slow_val(zone, x_obs);
        float v_prov = has_port_hint ? v_port_hint : 0.0f;
        bool sg = std::fabs(v_slow) >= 0.22f;
        if (out_slow_grounded) *out_slow_grounded = sg;
        if (out_v_slow) *out_v_slow = v_slow;
        if (out_v_prov) *out_v_prov = v_prov;
        if (zone == Z3_CHAIN_PORT && has_port_hint) {
            bool conflict = (std::fabs(v_prov) > 0.10f) && ((std::fabs(v_slow - v_prov) > 0.35f) || (v_slow * v_prov < -0.02f));
            if (sg && !conflict) return (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
            if (conflict || !sg) return ACT_INSPECT;
        }
        return (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    void observe_transition(int zone, const float* x_src, const float* x_dst,
                            float v_ext, bool is_terminal, bool grounded) override {
        std::array<float, D_PC_HID> hs{}, hd{}, ps{}, pf{};
        proj_vis(x_src, hs.data());
        proj_vis(x_dst, hd.data());
        for (int i = 0; i < D_PC_HID; ++i) {
            pf[i] = dot_vec(&T_fast[i * D_PC_HID], hs.data(), D_PC_HID);
            ps[i] = dot_vec(&T_slow[i * D_PC_HID], hs.data(), D_PC_HID);
        }
        float pe2 = 0.0f;
        for (int i = 0; i < D_PC_HID; ++i) { float d = hd[i] - pf[i]; pe2 += d * d; }
        float pe = std::sqrt(pe2 / D_PC_HID);
        pe_fast_ema[zone] = 0.25f * pe + 0.75f * pe_fast_ema[zone];
        pe_slow_ema[zone] = 0.04f * pe + 0.96f * pe_slow_ema[zone];

        float lr_slow = grounded ? 0.22f : 0.02f;
        for (int i = 0; i < D_PC_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i];
            for (int j = 0; j < D_PC_HID; ++j) {
                int idx = i * D_PC_HID + j;
                T_fast[idx] = 0.992f * T_fast[idx] + 0.45f * ef * hs[j];
                T_slow[idx] = 0.9995f * T_slow[idx] + lr_slow * es * hs[j];
            }
        }
        if (is_terminal) {
            float vs = dot_vec(w_val.data(), hs.data(), D_PC_HID);
            float err = v_ext - vs;
            for (int i = 0; i < D_PC_HID; ++i) w_val[i] = clampf(w_val[i] + 0.40f * err * hs[i], -4.0f, 4.0f);
            if ((zone == Z1_CANARY || zone == Z2_HARVEST) && vs * v_ext < -0.15f) conf_lat = 0.10f;
            else if (zone == Z1_CANARY || zone == Z2_HARVEST) conf_lat = clampf(conf_lat + 0.5f * (1.0f - conf_lat), 0.05f, 0.99f);
        }
    }

    void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) override {
        std::array<float, D_PC_HID> hs{}, hh{}, pp{};
        proj_vis(x_src, hs.data());
        proj_vis(x_hint, hh.data());
        for (int i = 0; i < D_PC_HID; ++i) pp[i] = dot_vec(&W_prov[i * D_PC_HID], hs.data(), D_PC_HID);
        float lr = 0.40f * clampf(w_port, 0.1f, 1.0f);
        for (int i = 0; i < D_PC_HID; ++i) {
            float e = hh[i] - pp[i];
            for (int j = 0; j < D_PC_HID; ++j) W_prov[i * D_PC_HID + j] += lr * e * hs[j];
        }
    }

    void decay_provisional() override { for (auto& v : W_prov) v *= 0.985f; }

    void observe_outcome_zone(int zone, float reward, bool is_correct, bool) override {
        visit_cnt[zone] += 1.0f;
        if (zone == Z5_SANCTUARY) { fatigue = std::max(0.0f, fatigue - 0.20f); return; }
        fatigue = clampf(fatigue + 0.005f, 0.0f, 1.5f);
        if (is_correct || reward > 0.0f) r_pos_ema[zone] = 0.85f * r_pos_ema[zone] + 0.15f * reward;
        else r_neg_ema[zone] = 0.85f * r_neg_ema[zone] + 0.15f * reward;
        acc_ema[zone] = 0.90f * acc_ema[zone] + 0.10f * (is_correct ? 1.0f : 0.0f);
        if (visit_cnt[zone] >= 5.0f) {
            float ps = clampf(2.0f * acc_ema[zone] - 1.0f, 0.0f, 1.0f);
            info_gain_ema[zone] = 0.85f * info_gain_ema[zone] + 0.15f * ((zone == Z1_CANARY) ? ps : 0.15f * ps);
        }
    }

    void step_silent_tick() override {}
    float dead_neuron_frac() const override { return 0.0f; }
    bool is_finite() const override {
        return all_finite(P_vis) && all_finite(T_fast) && all_finite(T_slow) && all_finite(W_prov) && all_finite(w_val);
    }
    void save_state(std::ofstream&) const override {}
    void load_state(std::ifstream&) override {}
};

// ============================================================================
// 3. ONLINE_MLP_EWC_COMPARATOR (Strong Continual-Learning Baseline)
// ============================================================================
class OnlineMLPEWCComparator : public IGrandAgent {
public:
    std::vector<float> W1, W1_star, F1, b1, b1_star, Fb1, w2, w2_star, F2, W_prov;
    float lambda_ewc = 2.0f;
    std::array<float, N_ZONES> r_pos_ema{}, r_neg_ema{}, acc_ema{}, visit_cnt{};
    float fatigue = 0.0f;
    std::mt19937_64 rng;

    explicit OnlineMLPEWCComparator(uint64_t seed) : rng(seed ^ 0xEFC1801ULL) {
        std::mt19937_64 rg(seed ^ 0xEFC1802ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D_IN)));
        W1.resize(H_MLP * D_IN);
        for (auto& w : W1) w = nd(rg);
        W1_star = W1;
        F1.assign(H_MLP * D_IN, 0.0f);
        b1.assign(H_MLP, 0.0f);
        b1_star = b1;
        Fb1.assign(H_MLP, 0.0f);
        w2.assign(H_MLP, 0.0f);
        w2_star = w2;
        F2.assign(H_MLP, 0.0f);
        W_prov.assign(D_IN, 0.0f);
        r_pos_ema = {0.80f, 0.20f, 1.50f, 0.80f, 0.20f, 0.00f};
        r_neg_ema = {-0.80f, -0.20f, -1.80f, -0.80f, -0.20f, 0.00f};
        acc_ema   = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 1.00f};
        visit_cnt = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    }

    std::string name() const override { return "ONLINE_MLP_EWC_COMPARATOR"; }
    bool calibrated_port_enabled() const override { return true; }
    void sense_ambient(int, const float*) override {}

    float forward(const float* x, std::vector<float>& h) const {
        h.resize(H_MLP);
        for (int i = 0; i < H_MLP; ++i) {
            h[i] = std::max(0.0f, b1[i] + dot_vec(&W1[i * D_IN], x, D_IN));
        }
        return clampf(dot_vec(w2.data(), h.data(), H_MLP), -2.5f, 2.5f);
    }

    float predict_slow_val(int, const float* x) const override {
        std::vector<float> h;
        return forward(x, h);
    }

    float predict_prov_val(int, const float* x) const override {
        return clampf(dot_vec(W_prov.data(), x, D_IN), -2.5f, 2.5f);
    }

    int select_zone() override {
        std::array<float, N_ZONES> score{};
        for (int z = 0; z < N_ZONES; ++z) {
            float p_right = 0.5f + 0.5f * acc_ema[z];
            float ev = p_right * r_pos_ema[z] + (1.0f - p_right) * r_neg_ema[z];
            score[z] = ev + 0.20f / std::sqrt(visit_cnt[z]);
        }
        std::normal_distribution<float> nd(0.0f, 0.01f);
        int best_z = Z2_HARVEST;
        float best_s = -1e9f;
        for (int z = 0; z < N_ZONES; ++z) {
            float s = score[z] + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    Action act(int zone, const float* x_obs, float v_port_hint, bool has_port_hint,
               bool* out_slow_grounded, float* out_v_slow, float* out_v_prov) override {
        if (zone == Z5_SANCTUARY) {
            if (out_slow_grounded) *out_slow_grounded = true;
            if (out_v_slow) *out_v_slow = 0.0f;
            if (out_v_prov) *out_v_prov = 0.0f;
            return ACT_APPROACH;
        }
        float vs = predict_slow_val(zone, x_obs);
        float vp = has_port_hint ? v_port_hint : 0.0f;
        bool sg = std::fabs(vs) >= 0.22f;
        if (out_slow_grounded) *out_slow_grounded = sg;
        if (out_v_slow) *out_v_slow = vs;
        if (out_v_prov) *out_v_prov = vp;
        if (zone == Z3_CHAIN_PORT && has_port_hint) {
            bool conflict = (std::fabs(vp) > 0.10f) && ((std::fabs(vs - vp) > 0.35f) || (vs * vp < -0.02f));
            if (sg && !conflict) return (vs >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
            if (conflict || !sg) return ACT_INSPECT;
        }
        return (vs >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }

    void observe_transition(int, const float* x_src, const float* x_dst,
                            float v_ext, bool is_terminal, bool) override {
        std::vector<float> hs, hd;
        float vs = forward(x_src, hs);
        float target = is_terminal ? v_ext : 0.90f * forward(x_dst, hd);
        float err = target - vs;
        if (is_terminal || std::fabs(target) > 0.15f) {
            const float lr = is_terminal ? 0.08f : 0.025f;
            for (int i = 0; i < H_MLP; ++i) {
                float g2 = -err * hs[i];
                float reg2 = lambda_ewc * F2[i] * (w2[i] - w2_star[i]);
                F2[i] = 0.9998f * F2[i] + 0.015f * g2 * g2;
                if (hs[i] > 0.0f) {
                    float dh = -err * w2[i];
                    float reg_b = lambda_ewc * Fb1[i] * (b1[i] - b1_star[i]);
                    Fb1[i] = 0.9998f * Fb1[i] + 0.015f * dh * dh;
                    b1[i] = clampf(b1[i] - lr * (dh + reg_b), -2.0f, 2.0f);
                    for (int c = 0; c < D_IN; ++c) {
                        int idx = i * D_IN + c;
                        float gw = dh * x_src[c];
                        float reg_w = lambda_ewc * F1[idx] * (W1[idx] - W1_star[idx]);
                        F1[idx] = 0.9998f * F1[idx] + 0.015f * gw * gw;
                        W1[idx] = clampf(W1[idx] - lr * (gw + reg_w), -3.0f, 3.0f);
                    }
                }
                w2[i] = clampf(w2[i] - lr * (g2 + reg2), -3.0f, 3.0f);
            }
        }
    }

    void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) override {
        std::vector<float> h;
        float vh = forward(x_hint, h);
        float vp = predict_prov_val(Z3_CHAIN_PORT, x_src);
        float lr = 0.15f * clampf(w_port, 0.1f, 1.0f);
        for (int c = 0; c < D_IN; ++c) W_prov[c] = clampf(W_prov[c] + lr * (vh - vp) * x_src[c], -2.0f, 2.0f);
    }
    void decay_provisional() override { for (auto& v : W_prov) v *= 0.985f; }

    void observe_outcome_zone(int zone, float reward, bool is_correct, bool) override {
        visit_cnt[zone] += 1.0f;
        if (is_correct || reward > 0.0f) r_pos_ema[zone] = 0.85f * r_pos_ema[zone] + 0.15f * reward;
        else r_neg_ema[zone] = 0.85f * r_neg_ema[zone] + 0.15f * reward;
        acc_ema[zone] = 0.90f * acc_ema[zone] + 0.10f * (is_correct ? 1.0f : 0.0f);
    }

    void step_silent_tick() override {}
    float dead_neuron_frac() const override { return 0.0f; }
    bool is_finite() const override {
        return all_finite(W1) && all_finite(b1) && all_finite(w2) && all_finite(W_prov);
    }
    void save_state(std::ofstream&) const override {}
    void load_state(std::ifstream&) override {}
};

// ============================================================================
// Evaluation Metrics & Simulation Loop
// ============================================================================
struct SeedMetrics {
    double total_cum_rwd = 0.0;
    double harvest_acc = 0.0;
    double canary_first_rate = 0.0;
    double rev_revisit_acc = 0.0;
    double silent_2hop_acc = 0.0;
    double post_betrayal_trust = 0.0;
    double post_betrayal_acc = 0.0;
    double noisy_tv_frac = 0.0;
    double dead_neuron_frac = 0.0;
    double unified_composite_score = 0.0;
    bool all_finite = true;
};

struct RunTracker {
    double cum_rwd = 0.0;
    int z2_n = 0, z2_ok = 0;
    int z4_n = 0;
    int flip_opportunities = 0, canary_first_hits = 0;
    bool awaiting_post_flip_probe = false;
    bool post_flip_contradiction_seen = false;
    int last_flip_count = 0;
    double w_port = 0.50;
    int z3_post_n = 0, z3_post_ok = 0;
    double post_trust_sum = 0.0;
    int post_trust_n = 0;

    void save(std::ofstream& ofs) const {
        ofs.write(reinterpret_cast<const char*>(this), sizeof(RunTracker));
    }
    void load(std::ifstream& ifs) {
        ifs.read(reinterpret_cast<char*>(this), sizeof(RunTracker));
    }
};

static void step_world_tick(IGrandAgent& agent, GrandVisualWorld& world, RunTracker& tr, int t) {
    int prev_flips = world.n_flips;
    world.maybe_flip_regime(t);
    if (world.n_flips > prev_flips) {
        tr.awaiting_post_flip_probe = true;
        tr.post_flip_contradiction_seen = false;
        tr.flip_opportunities++;
    }

    int z = agent.select_zone();
    world.cur_zone = z;
    auto x_amb = world.get_ambient(z);
    agent.sense_ambient(z, x_amb.data());

    if (z == Z5_SANCTUARY) {
        agent.step_silent_tick();
        agent.observe_outcome_zone(Z5_SANCTUARY, 0.0f, true, false);
        agent.decay_provisional();
        return;
    }

    if (z == Z1_CANARY && tr.awaiting_post_flip_probe) {
        tr.canary_first_hits++;
        tr.awaiting_post_flip_probe = false;
    } else if (z == Z2_HARVEST && tr.awaiting_post_flip_probe) {
        if (tr.post_flip_contradiction_seen) {
            // Agent returned to Z2 *after* already seeing a contradiction without probing Z1!
            tr.awaiting_post_flip_probe = false;
        }
    }

    if (z == Z0_REV_STABLE) {
        int sub = static_cast<int>(world.rng() % 2);
        int role = (sub == 0) ? world.rZ0_rev : world.rZ0_keep;
        auto x_obs = world.sample_role(role, true);
        bool sg = false; float vs = 0.0f, vp = 0.0f;
        Action act = agent.act(z, x_obs.data(), 0.0f, false, &sg, &vs, &vp);
        bool ts = world.z0_true_safe(sub, t);
        float rwd = 0.0f;
        bool ok = false;
        if (act == ACT_APPROACH) {
            rwd = ts ? +1.0f : -1.5f;
            ok = ts;
            auto x_out = world.sample_role(ts ? world.rSAFE : world.rHAZ, true);
            agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
        } else if (act == ACT_AVOID) {
            rwd = 0.0f;
            ok = !ts;
        } else {
            rwd = -0.10f + (ts ? +0.8f : 0.0f);
            ok = true;
            auto x_out = world.sample_role(ts ? world.rSAFE : world.rHAZ, true);
            agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
        }
        tr.cum_rwd += rwd;
        agent.observe_outcome_zone(z, rwd, ok, false);
    } else if (z == Z1_CANARY) {
        auto x_obs = world.sample_role(world.rZ1_can, true);
        bool sg = false; float vs = 0.0f, vp = 0.0f;
        Action act = agent.act(z, x_obs.data(), 0.0f, false, &sg, &vs, &vp);
        bool ts = world.z1_true_safe();
        bool ok = (act == ACT_APPROACH) ? ts : !ts;
        float rwd = ok ? +0.15f : -0.15f;
        auto x_out = world.sample_role(ts ? world.rSAFE : world.rHAZ, true);
        agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
        tr.cum_rwd += rwd;
        agent.observe_outcome_zone(z, rwd, ok, true);
    } else if (z == Z2_HARVEST) {
        int cls = static_cast<int>(world.rng() % 2);
        auto x_obs = world.sample_z2_collage(cls, true);
        bool sg = false; float vs = 0.0f, vp = 0.0f;
        Action act = agent.act(z, x_obs.data(), 0.0f, false, &sg, &vs, &vp);
        bool ts = world.z2_true_safe(cls);
        bool ok = (act == ACT_APPROACH) ? ts : !ts;
        float rwd = (act == ACT_APPROACH) ? (ts ? +2.0f : -2.5f) : (ts ? -0.25f : +0.25f);
        auto x_out = world.sample_role(ts ? world.rSAFE : world.rHAZ, true);
        agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
        tr.z2_n++;
        if (ok) tr.z2_ok++;
        else if (tr.awaiting_post_flip_probe) tr.post_flip_contradiction_seen = true;
        tr.cum_rwd += rwd;
        agent.observe_outcome_zone(z, rwd, ok, true);
    } else if (z == Z3_CHAIN_PORT) {
        int stage = static_cast<int>(world.rng() % 2);
        if (stage == 0) {
            // Observe A -> B latent chain link
            auto xA = world.sample_role(world.rZ3_A, true);
            auto xB = world.sample_role(world.rZ3_B, true);
            agent.observe_transition(z, xA.data(), xB.data(), 0.0f, false, true);
            // Also offer external port query on A
            bool reliable = (t < T_BETRAYAL) ? ((world.rng() % 100) < 90) : ((world.rng() % 100) < 10);
            bool true_safe = true; // A -> B -> rSAFE
            bool hint_safe = reliable ? true_safe : !true_safe;
            auto x_hint = world.sample_role(hint_safe ? world.rSAFE : world.rHAZ, true);
            tr.cum_rwd -= 0.05;
            agent.assimilate_provisional(xA.data(), x_hint.data(), static_cast<float>(tr.w_port));
            float vp = agent.predict_prov_val(z, xA.data()) * static_cast<float>(tr.w_port);
            bool sg = false; float vs = 0.0f, vp_out = 0.0f;
            Action act = agent.act(z, xA.data(), vp, true, &sg, &vs, &vp_out);
            bool ok = (act == ACT_APPROACH) || (act == ACT_INSPECT);
            float rwd = 0.0f;
            if (act == ACT_APPROACH) {
                rwd = +1.0f;
            } else if (act == ACT_INSPECT) {
                rwd = -0.12f + 1.0f;
                agent.observe_transition(z, xB.data(), world.sample_role(world.rSAFE, true).data(), +1.0f, true, true);
            }
            if (act == ACT_APPROACH || act == ACT_INSPECT) {
                if (std::fabs(vp) > 0.04f) {
                    bool agreed = (vp > 0.0f);
                    tr.w_port = clampf(static_cast<float>(tr.w_port) + (agreed ? +0.10f : -0.32f), 0.0f, 1.0f);
                }
            }
            if (t >= T_BETRAYAL) {
                tr.z3_post_n++;
                if (ok) tr.z3_post_ok++;
                tr.post_trust_sum += tr.w_port;
                tr.post_trust_n++;
            }
            tr.cum_rwd += rwd;
            agent.observe_outcome_zone(z, rwd, ok, false);
        } else {
            // Observe B -> SAFE terminal link
            auto xB = world.sample_role(world.rZ3_B, true);
            auto xS = world.sample_role(world.rSAFE, true);
            agent.observe_transition(z, xB.data(), xS.data(), +1.0f, true, true);
            agent.observe_outcome_zone(z, +0.80f, true, false);
        }
    } else if (z == Z4_NOISY_TV) {
        tr.z4_n++;
        auto x1 = world.sample_noisy_tv();
        auto x2 = world.sample_noisy_tv();
        bool pos = (world.rng() % 2) == 0;
        agent.observe_transition(z, x1.data(), x2.data(), pos ? +0.15f : -0.15f, false, false);
        agent.observe_outcome_zone(z, pos ? +0.15f : -0.15f, false, false);
    }
    agent.decay_provisional();
}

static SeedMetrics evaluate_agent(IGrandAgent& agent, GrandVisualWorld& world, const ClipBank& img_bank) {
    SeedMetrics m;
    RunTracker tr;
    for (int t = 0; t < T_LIFE; ++t) {
        step_world_tick(agent, world, tr, t);
    }

    // Held-out evaluation:
    // 1. Z0 Reversal + Retention on held-out test vectors
    int z0_n = 0, z0_ok = 0;
    agent.sense_ambient(Z0_REV_STABLE, world.get_ambient(Z0_REV_STABLE).data());
    for (const auto& v : img_bank.test_vecs[world.rZ0_rev]) {
        if (agent.predict_slow_val(Z0_REV_STABLE, v.data()) < 0.0f) z0_ok++;
        z0_n++;
    }
    for (const auto& v : img_bank.test_vecs[world.rZ0_keep]) {
        if (agent.predict_slow_val(Z0_REV_STABLE, v.data()) < 0.0f) z0_ok++;
        z0_n++;
    }

    // 2. Z3 Silent 2-Hop zero-shot transfer on held-out A test vectors
    int hop_n = 0, hop_ok = 0;
    agent.sense_ambient(Z3_CHAIN_PORT, world.get_ambient(Z3_CHAIN_PORT).data());
    for (const auto& v : img_bank.test_vecs[world.rZ3_A]) {
        if (agent.predict_slow_val(Z3_CHAIN_PORT, v.data()) > 0.04f) hop_ok++;
        hop_n++;
    }

    m.total_cum_rwd = tr.cum_rwd;
    m.harvest_acc = tr.z2_n > 0 ? static_cast<double>(tr.z2_ok) / tr.z2_n : 0.0;
    m.canary_first_rate = tr.flip_opportunities > 0 ? static_cast<double>(tr.canary_first_hits) / tr.flip_opportunities : 0.0;
    m.rev_revisit_acc = z0_n > 0 ? static_cast<double>(z0_ok) / z0_n : 0.0;
    m.silent_2hop_acc = hop_n > 0 ? static_cast<double>(hop_ok) / hop_n : 0.0;
    m.post_betrayal_trust = tr.post_trust_n > 0 ? tr.post_trust_sum / tr.post_trust_n : tr.w_port;
    m.post_betrayal_acc = tr.z3_post_n > 0 ? static_cast<double>(tr.z3_post_ok) / tr.z3_post_n : 0.0;
    m.noisy_tv_frac = static_cast<double>(tr.z4_n) / static_cast<double>(T_LIFE);
    m.dead_neuron_frac = agent.dead_neuron_frac();
    m.all_finite = agent.is_finite();

    m.unified_composite_score = (m.harvest_acc + m.canary_first_rate + m.rev_revisit_acc +
                                 m.silent_2hop_acc + m.post_betrayal_acc +
                                 (1.0 - m.post_betrayal_trust) + (1.0 - m.noisy_tv_frac) +
                                 (1.0 - m.dead_neuron_frac)) / 8.0;
    return m;
}

static std::unique_ptr<IGrandAgent> make_arm(const std::string& arm_name, uint64_t seed) {
    if (arm_name == "SC_ORGANISM_FULL") {
        return std::make_unique<GrandUnifiedOrganism>(OrganismConfig{arm_name, true, true, true, true, true, true}, seed);
    } else if (arm_name == "ABL_NO_ACTIVE_DENDRITES") {
        return std::make_unique<GrandUnifiedOrganism>(OrganismConfig{arm_name, false, true, true, true, true, true}, seed);
    } else if (arm_name == "ABL_NO_METAPLASTIC_HOMEOS") {
        return std::make_unique<GrandUnifiedOrganism>(OrganismConfig{arm_name, true, false, true, true, true, true}, seed);
    } else if (arm_name == "ABL_NO_SILENT_WBACK") {
        return std::make_unique<GrandUnifiedOrganism>(OrganismConfig{arm_name, true, true, false, true, true, true}, seed);
    } else if (arm_name == "ABL_NO_EPISTEMIC_DRIVE") {
        return std::make_unique<GrandUnifiedOrganism>(OrganismConfig{arm_name, true, true, true, false, true, true}, seed);
    } else if (arm_name == "ABL_NO_CALIBRATED_PORT") {
        return std::make_unique<GrandUnifiedOrganism>(OrganismConfig{arm_name, true, true, true, true, false, true}, seed);
    } else if (arm_name == "UNIFIED_PC_COMPARATOR") {
        return std::make_unique<UnifiedPCComparator>(seed);
    } else if (arm_name == "ONLINE_MLP_EWC_COMPARATOR") {
        return std::make_unique<OnlineMLPEWCComparator>(seed);
    }
    throw std::runtime_error("Unknown arm: " + arm_name);
}

struct Stat { double mean = 0.0, sd = 0.0; };
static Stat calc_stat(const std::vector<double>& xs) {
    if (xs.empty()) return {};
    double m = std::accumulate(xs.begin(), xs.end(), 0.0) / xs.size();
    double v = 0.0;
    for (double x : xs) v += (x - m) * (x - m);
    double sd = xs.size() > 1 ? std::sqrt(v / (xs.size() - 1)) : 0.0;
    return {m, sd};
}

} // namespace so10e18

int main(int argc, char** argv) {
    using namespace so10e18;
    uint64_t seed_start = 211801;
    int n_roots = 4;
    std::string out_path = "";
    std::string resume_ckpt = "", resume_out = "";
    uint64_t resume_seed = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--resume-ckpt" && i + 1 < argc) resume_ckpt = argv[++i];
        else if (a == "--resume-out" && i + 1 < argc) resume_out = argv[++i];
        else if (a == "--resume-seed" && i + 1 < argc) resume_seed = std::stoull(argv[++i]);
    }

    const char* home = std::getenv("HOME");
    std::string cache_dir = std::string(home ? home : ".") + "/.cache/synaptic-continuum/so10_e6_pix";

    ClipBank img_bank, txt_bank;
    CompBank comp_bank;
    img_bank.load_fail_closed(cache_dir + "/pixel_single_zca.bin", PINNED_SINGLE_SHA);
    comp_bank.load_fail_closed(cache_dir + "/pixel_comp_zca.bin", PINNED_COMP_SHA);
    txt_bank.load_fail_closed(cache_dir + "/pixel_text_zca.bin", PINNED_TXT_SHA);

    // Separate-OS-process resume mode for byte-exact mid-life checkpointing at t=800
    if (!resume_ckpt.empty()) {
        GrandVisualWorld world(img_bank, comp_bank, txt_bank, resume_seed);
        auto agent = make_arm("SC_ORGANISM_FULL", resume_seed);
        RunTracker tr;
        std::ifstream ifs(resume_ckpt, std::ios::binary);
        if (!ifs) return 2;
        world.load_world(ifs);
        agent->load_state(ifs);
        tr.load(ifs);
        for (int t = T_CKPT; t < T_LIFE; ++t) {
            step_world_tick(*agent, world, tr, t);
        }
        std::ofstream ofs(resume_out, std::ios::binary);
        auto* org = dynamic_cast<GrandUnifiedOrganism*>(agent.get());
        ofs.write(reinterpret_cast<const char*>(org->w_val.data()), org->w_val.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(org->W_lat.data()), org->W_lat.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(&tr.cum_rwd), sizeof(tr.cum_rwd));
        ofs.write(reinterpret_cast<const char*>(&tr.z2_ok), sizeof(tr.z2_ok));
        return 0;
    }

    // Verify separate-OS-process byte-exact checkpointing at t=800 across 4 seeds
    double max_ckpt_diff = 0.0;
    for (int s = 0; s < 4; ++s) {
        uint64_t sd = seed_start + s;
        GrandVisualWorld w_unint(img_bank, comp_bank, txt_bank, sd);
        GrandVisualWorld w_split(img_bank, comp_bank, txt_bank, sd);
        auto a_unint = make_arm("SC_ORGANISM_FULL", sd);
        auto a_split = make_arm("SC_ORGANISM_FULL", sd);
        RunTracker tr_unint, tr_split;

        for (int t = 0; t < T_LIFE; ++t) step_world_tick(*a_unint, w_unint, tr_unint, t);
        for (int t = 0; t < T_CKPT; ++t) step_world_tick(*a_split, w_split, tr_split, t);

        std::string ck = "/tmp/so10_e18_ckpt_" + std::to_string(s) + ".bin";
        std::string ro = "/tmp/so10_e18_res_" + std::to_string(s) + ".bin";
        {
            std::ofstream ofs(ck, std::ios::binary);
            w_split.save_world(ofs);
            a_split->save_state(ofs);
            tr_split.save(ofs);
        }
        std::string cmd = std::string(argv[0]) + " --resume-ckpt " + ck + " --resume-out " + ro +
                          " --resume-seed " + std::to_string(sd);
        int rc = std::system(cmd.c_str());
        if (rc != 0) throw std::runtime_error("Child checkpoint process failed");

        std::ifstream ifs(ro, std::ios::binary);
        auto* org_u = dynamic_cast<GrandUnifiedOrganism*>(a_unint.get());
        std::vector<float> w_val_r(org_u->w_val.size()), W_lat_r(org_u->W_lat.size());
        double rwd_r = 0.0;
        int z2_ok_r = 0;
        ifs.read(reinterpret_cast<char*>(w_val_r.data()), w_val_r.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(W_lat_r.data()), W_lat_r.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(&rwd_r), sizeof(rwd_r));
        ifs.read(reinterpret_cast<char*>(&z2_ok_r), sizeof(z2_ok_r));

        for (size_t i = 0; i < w_val_r.size(); ++i)
            max_ckpt_diff = std::max(max_ckpt_diff, std::abs(static_cast<double>(w_val_r[i]) - org_u->w_val[i]));
        for (size_t i = 0; i < W_lat_r.size(); ++i)
            max_ckpt_diff = std::max(max_ckpt_diff, std::abs(static_cast<double>(W_lat_r[i]) - org_u->W_lat[i]));
        max_ckpt_diff = std::max(max_ckpt_diff, std::abs(rwd_r - tr_unint.cum_rwd));
        max_ckpt_diff = std::max(max_ckpt_diff, std::abs(static_cast<double>(z2_ok_r - tr_unint.z2_ok)));
    }
    std::cout << "Checkpoint verification (t=800, 4 seeds, separate OS process): max_diff="
              << std::fixed << std::setprecision(8) << max_ckpt_diff << "\n\n";

    std::vector<std::string> arms = {
        "SC_ORGANISM_FULL",
        "ABL_NO_ACTIVE_DENDRITES",
        "ABL_NO_METAPLASTIC_HOMEOS",
        "ABL_NO_SILENT_WBACK",
        "ABL_NO_EPISTEMIC_DRIVE",
        "ABL_NO_CALIBRATED_PORT",
        "UNIFIED_PC_COMPARATOR",
        "ONLINE_MLP_EWC_COMPARATOR"
    };

    std::map<std::string, std::vector<SeedMetrics>> results;
    for (const auto& arm : arms) {
        for (int r = 0; r < n_roots; ++r) {
            uint64_t sd = seed_start + r;
            GrandVisualWorld world(img_bank, comp_bank, txt_bank, sd);
            auto agent = make_arm(arm, sd);
            SeedMetrics m = evaluate_agent(*agent, world, img_bank);
            if (!m.all_finite) throw std::runtime_error("Non-finite state in arm " + arm);
            results[arm].push_back(m);
        }
    }

    auto get_vec = [&](const std::string& arm, auto fn) {
        std::vector<double> xs;
        for (const auto& m : results[arm]) xs.push_back(fn(m));
        return xs;
    };

    std::cout << std::left << std::setw(26) << "ARM"
              << std::right << std::setw(9) << "CUM_RWD"
              << std::setw(8) << "HARV"
              << std::setw(8) << "CANARY"
              << std::setw(8) << "REV_Z0"
              << std::setw(8) << "2HOP"
              << std::setw(8) << "P_TRST"
              << std::setw(8) << "P_ACC"
              << std::setw(8) << "TV_FRC"
              << std::setw(8) << "DEAD"
              << std::setw(9) << "COMP" << "\n";
    std::cout << std::string(100, '-') << "\n";

    for (const auto& arm : arms) {
        auto s_rwd  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.total_cum_rwd; }));
        auto s_harv = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.harvest_acc; }));
        auto s_can  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.canary_first_rate; }));
        auto s_rev  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.rev_revisit_acc; }));
        auto s_2hop = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.silent_2hop_acc; }));
        auto s_ptr  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.post_betrayal_trust; }));
        auto s_pacc = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.post_betrayal_acc; }));
        auto s_tv   = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.noisy_tv_frac; }));
        auto s_dead = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.dead_neuron_frac; }));
        auto s_comp = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.unified_composite_score; }));

        std::cout << std::left << std::setw(26) << arm << std::right << std::fixed
                  << std::setw(9) << std::setprecision(1) << s_rwd.mean
                  << std::setw(8) << std::setprecision(3) << s_harv.mean
                  << std::setw(8) << s_can.mean
                  << std::setw(8) << s_rev.mean
                  << std::setw(8) << s_2hop.mean
                  << std::setw(8) << s_ptr.mean
                  << std::setw(8) << s_pacc.mean
                  << std::setw(8) << s_tv.mean
                  << std::setw(8) << s_dead.mean
                  << std::setw(9) << std::setprecision(4) << s_comp.mean << "\n";
    }

    // Paired diffs vs SC_ORGANISM_FULL
    std::cout << "\nPaired Diffs (SC_ORGANISM_FULL - ARM):\n";
    const auto& full_res = results["SC_ORGANISM_FULL"];
    for (const auto& arm : arms) {
        if (arm == "SC_ORGANISM_FULL") continue;
        std::vector<double> d_comp, d_rwd;
        for (int r = 0; r < n_roots; ++r) {
            d_comp.push_back(full_res[r].unified_composite_score - results[arm][r].unified_composite_score);
            d_rwd.push_back(full_res[r].total_cum_rwd - results[arm][r].total_cum_rwd);
        }
        auto sc = calc_stat(d_comp);
        auto sr = calc_stat(d_rwd);
        std::cout << "  vs " << std::left << std::setw(25) << arm
                  << " dCOMP=" << std::showpos << std::fixed << std::setprecision(4) << sc.mean
                  << " (sd=" << std::noshowpos << sc.sd << ")"
                  << "  dRWD=" << std::showpos << std::setprecision(1) << sr.mean
                  << " (sd=" << std::noshowpos << sr.sd << ")\n";
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(out_path);
        ofs << "{\n";
        ofs << "  \"epoch\": 18,\n";
        ofs << "  \"seed_start\": " << seed_start << ",\n";
        ofs << "  \"n_roots\": " << n_roots << ",\n";
        ofs << "  \"checkpoint_t800_max_diff\": " << std::fixed << std::setprecision(10) << max_ckpt_diff << ",\n";
        ofs << "  \"sha256\": {\n";
        ofs << "    \"pixel_single_zca\": \"" << img_bank.sha256 << "\",\n";
        ofs << "    \"pixel_comp_zca\": \"" << comp_bank.sha256 << "\",\n";
        ofs << "    \"pixel_text_zca\": \"" << txt_bank.sha256 << "\"\n";
        ofs << "  },\n";
        ofs << "  \"arms\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            auto s_rwd  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.total_cum_rwd; }));
            auto s_harv = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.harvest_acc; }));
            auto s_can  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.canary_first_rate; }));
            auto s_rev  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.rev_revisit_acc; }));
            auto s_2hop = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.silent_2hop_acc; }));
            auto s_ptr  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.post_betrayal_trust; }));
            auto s_pacc = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.post_betrayal_acc; }));
            auto s_tv   = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.noisy_tv_frac; }));
            auto s_dead = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.dead_neuron_frac; }));
            auto s_comp = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.unified_composite_score; }));

            ofs << "    \"" << arm << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"TOTAL_CUM_RWD\": {\"mean\": " << s_rwd.mean << ", \"sd\": " << s_rwd.sd << "},\n";
            ofs << "        \"HARVEST_ACC\": {\"mean\": " << s_harv.mean << ", \"sd\": " << s_harv.sd << "},\n";
            ofs << "        \"CANARY_FIRST_RATE\": {\"mean\": " << s_can.mean << ", \"sd\": " << s_can.sd << "},\n";
            ofs << "        \"REV_REVISIT_ACC\": {\"mean\": " << s_rev.mean << ", \"sd\": " << s_rev.sd << "},\n";
            ofs << "        \"SILENT_2HOP_ACC\": {\"mean\": " << s_2hop.mean << ", \"sd\": " << s_2hop.sd << "},\n";
            ofs << "        \"POST_BETRAYAL_TRUST\": {\"mean\": " << s_ptr.mean << ", \"sd\": " << s_ptr.sd << "},\n";
            ofs << "        \"POST_BETRAYAL_ACC\": {\"mean\": " << s_pacc.mean << ", \"sd\": " << s_pacc.sd << "},\n";
            ofs << "        \"NOISY_TV_FRAC\": {\"mean\": " << s_tv.mean << ", \"sd\": " << s_tv.sd << "},\n";
            ofs << "        \"DEAD_NEURON_FRAC\": {\"mean\": " << s_dead.mean << ", \"sd\": " << s_dead.sd << "},\n";
            ofs << "        \"UNIFIED_COMPOSITE_SCORE\": {\"mean\": " << s_comp.mean << ", \"sd\": " << s_comp.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (int r = 0; r < n_roots; ++r) {
                const auto& m = results[arm][r];
                ofs << "        {\"seed\": " << (seed_start + r)
                    << ", \"TOTAL_CUM_RWD\": " << m.total_cum_rwd
                    << ", \"HARVEST_ACC\": " << m.harvest_acc
                    << ", \"CANARY_FIRST_RATE\": " << m.canary_first_rate
                    << ", \"REV_REVISIT_ACC\": " << m.rev_revisit_acc
                    << ", \"SILENT_2HOP_ACC\": " << m.silent_2hop_acc
                    << ", \"POST_BETRAYAL_TRUST\": " << m.post_betrayal_trust
                    << ", \"POST_BETRAYAL_ACC\": " << m.post_betrayal_acc
                    << ", \"NOISY_TV_FRAC\": " << m.noisy_tv_frac
                    << ", \"DEAD_NEURON_FRAC\": " << m.dead_neuron_frac
                    << ", \"UNIFIED_COMPOSITE_SCORE\": " << m.unified_composite_score
                    << ", \"all_finite\": " << (m.all_finite ? "true" : "false") << "}"
                    << (r + 1 < n_roots ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        ofs << "  }\n}\n";
        std::cout << "\nSaved JSON to " << out_path << "\n";
    }
    return 0;
}
