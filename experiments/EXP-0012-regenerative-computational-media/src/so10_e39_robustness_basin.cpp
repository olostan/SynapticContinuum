// EXP-0012 SO-10 Capstone — Epoch 39: Dynamical Robustness Basin & +/-50% Multi-Parameter Sensitivity Audit
// of SC_ORGANISM_v3 on Real 64x64 Pixel-Composed CIFAR-10 CLIP
//
// Build (GAMIAN / Linux OpenMP):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e39_robustness_basin.cpp -o build/so10_e39_robustness_basin
//
// Smoke (2 seeds: 213901..213902):
//   ./build/so10_e39_robustness_basin --seed-start 213901 --n-roots 2
//
// Holdout (8 seeds: 113901..113908):
//   ./build/so10_e39_robustness_basin --seed-start 113901 --n-roots 8 --out runs/so10_epoch_39_holdout/e39_robustness_basin_gamian.json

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
#ifdef _OPENMP
#include <omp.h>
#endif

namespace so10e34 {

constexpr int D_IN = 512;
constexpr int D_AMB = 48;
constexpr int D_LAT = 16;
constexpr int D_CTX = D_AMB + D_LAT; // 64
constexpr int D_SP = 512;
constexpr int K_SP = 48;
constexpr int M_SEG = 4;
constexpr int K_MAX = 4;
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
// Interference #3 fixed: Z0 & Z3 are DEPLETING/REGENERATING patches!
// ============================================================================
struct GrandVisualWorld {
    const ClipBank& img_bank;
    const CompBank& comp_bank;
    const ClipBank& txt_bank;
    std::mt19937_64 rng;

    int rSAFE = 0, rHAZ = 1;
    int rZ0_rev = 2, rZ0_keep = 3;
    int rZ1_can = 4;
    int rZ2_a = 5, rZ2_b = 6;
    int rZ3_A = 7, rZ3_B = 8;

    std::array<std::vector<const CompBank::Item*>, 2> z2_train_by_cls;
    std::array<std::vector<const CompBank::Item*>, 2> z2_test_by_cls;
    std::vector<const CompBank::Item*> tv_items;
    std::array<std::array<float, D_IN>, N_ZONES> zone_amb{};

    int hidden_regime = 0;
    int next_flip_tick = 115;
    int n_flips = 0;
    int cur_zone = Z0_REV_STABLE;
    int tick = 0;
    bool flips_enabled = true;
    int flip_min_iv = 105;
    int flip_span = 45;

    // Depleting/regenerating stocks for safe patches Z0 & Z3 (eliminates safe-zone farming!)
    float z0_stock = 1.0f;
    float z3_stock = 1.0f;

    GrandVisualWorld(const ClipBank& ib, const CompBank& cb, const ClipBank& tb, uint64_t seed,
                     bool enable_flips = true, int f_min = 105, int f_span = 45)
        : img_bank(ib), comp_bank(cb), txt_bank(tb), rng(seed ^ 0x5010E260ULL),
          flips_enabled(enable_flips), flip_min_iv(f_min), flip_span(f_span) {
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

        auto amb_m = make_ortho_matrix(N_ZONES, D_IN, seed ^ 0xA3B26ULL);
        for (int z = 0; z < N_ZONES; ++z) {
            std::memcpy(zone_amb[z].data(), &amb_m[z * D_IN], D_IN * sizeof(float));
        }

        hidden_regime = static_cast<int>(rng() % 2);
        next_flip_tick = flips_enabled ? (flip_min_iv + static_cast<int>(rng() % flip_span)) : 1000000;
    }

    void maybe_flip_regime(int t) {
        tick = t;
        if (flips_enabled && t >= next_flip_tick) {
            hidden_regime = 1 - hidden_regime;
            n_flips++;
            next_flip_tick = t + flip_min_iv + static_cast<int>(rng() % flip_span);
        }
    }

    void step_patch_stocks(int visited_zone, bool harvested) {
        if (visited_zone == Z0_REV_STABLE && harvested) {
            z0_stock = std::max(0.0f, z0_stock - 0.12f);
        } else {
            z0_stock = std::min(1.0f, z0_stock + 0.030f);
        }
        if (visited_zone == Z3_CHAIN_PORT && harvested) {
            z3_stock = std::max(0.0f, z3_stock - 0.10f);
        } else {
            z3_stock = std::min(1.0f, z3_stock + 0.022f);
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
        if (sub_cls == 0) return (t < T_Z0_REV);
        return false;
    }

    bool z1_true_safe() const { return (hidden_regime == 0); }

    bool z2_true_safe(int cls) const { return (cls == hidden_regime); }

    void save_world(std::ofstream& ofs) const {
        ofs.write(reinterpret_cast<const char*>(&hidden_regime), sizeof(hidden_regime));
        ofs.write(reinterpret_cast<const char*>(&next_flip_tick), sizeof(next_flip_tick));
        ofs.write(reinterpret_cast<const char*>(&n_flips), sizeof(n_flips));
        ofs.write(reinterpret_cast<const char*>(&cur_zone), sizeof(cur_zone));
        ofs.write(reinterpret_cast<const char*>(&tick), sizeof(tick));
        ofs.write(reinterpret_cast<const char*>(&z0_stock), sizeof(z0_stock));
        ofs.write(reinterpret_cast<const char*>(&z3_stock), sizeof(z3_stock));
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
        ifs.read(reinterpret_cast<char*>(&z0_stock), sizeof(z0_stock));
        ifs.read(reinterpret_cast<char*>(&z3_stock), sizeof(z3_stock));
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
    virtual bool observe_transition(int zone, const float* x_src, const float* x_dst,
                                    float v_ext, bool is_terminal, bool grounded) = 0; // returns true if omega unlocked
    virtual void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) = 0;
    virtual void decay_provisional() = 0;
    virtual void observe_outcome_zone(int zone, float reward, bool is_correct, bool is_regime_flip_hint) = 0;
    virtual void step_silent_tick() = 0;
    virtual float predict_slow_val(int zone, const float* x) const = 0;
    virtual float predict_prov_val(int zone, const float* x) const = 0;
    virtual float dead_neuron_frac() const = 0;
    virtual int basins_discovered() const { return 1; }
    virtual bool is_finite() const = 0;
    virtual bool calibrated_port_enabled() const = 0;
    virtual void save_state(std::ofstream& ofs) const = 0;
    virtual void load_state(std::ifstream& ifs) = 0;
};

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
// 1. SC_ORGANISM_v3_FULL & Leave-One-Out Causal Ablations
// ZERO Zone-ID Gating in plasticity/attractor/unlocking/DG whitening!
// ============================================================================
struct OrganismConfig {
    std::string label;
    bool use_active_dendrites = true;
    bool use_infer_before_unlock = true;
    bool use_dg_whitening = true;
    bool use_silent_wback = true;
    bool use_epistemic_drive = true;
    bool use_calibrated_port = true;
    // 6 core biological parameters for E39 robustness basin audit
    float alpha_dend = 2.00f;   // dendritic_gain
    int k_sparse = K_SP;        // sparsity_k (nominal 48)
    float eta_homeo = 0.018f;   // homeo_rate
    float c_thresh = 0.78f;     // local_contradiction_thresh
    float eta_dream = 0.28f;    // w_back_dream_lr (z1 scales proportionally)
    float tau_conflict = 0.35f; // port_conflict_thresh
};

struct SurpriseAmb {
    std::array<float, D_AMB> amb{};
    int tick = 0;
    int count = 1;
};

class GrandUnifiedOrganismV3 : public IGrandAgent {
public:
    OrganismConfig cfg;

    std::vector<float> W_in;     // [D_SP x D_IN]
    std::vector<float> P_amb;    // [D_AMB x D_IN]
    std::vector<float> W_seg;    // [D_SP x M_SEG x D_CTX]

    std::vector<float> W_lat;    // [D_SP x D_SP]
    std::vector<float> W_back;   // [D_SP x D_SP]
    std::vector<float> W_attr;   // [D_SP x D_SP]
    std::vector<float> W_inh;    // [D_SP x D_SP]
    std::vector<float> W_prov;   // [D_SP x D_SP]
    std::vector<float> w_val;    // [D_SP]
    std::vector<float> w_val_fast;

    std::vector<float> omega_lat;
    std::vector<float> omega_back;
    std::vector<float> omega_attr;
    std::vector<float> omega_val;

    std::vector<float> e_exc;
    std::vector<float> h_hab;
    std::vector<float> b_homeo;
    std::vector<float> r_ema;
    std::vector<float> contradiction_trace; // protects recently reversing assemblies from dreaming dilution
    std::vector<float> c_local;             // per-assembly local contradiction accumulator (replaces global 6-tick probe!)

    // Online Local Dentate-Gyrus Context Whitening (E32)
    std::array<float, D_AMB> mu_amb{};
    std::vector<float> W_whiten; // [D_AMB x D_AMB] symmetric zero-diag anti-Hebbian
    std::array<float, D_AMB> h_amb{};
    std::array<float, D_AMB> h_amb_eff{};

    // Open-ended nonparametric basin bank (E21 + E23, zero zone-ID gating!)
    std::array<std::array<float, D_LAT>, K_MAX> pole_bank{};
    std::vector<float> W_rec; // [D_LAT x D_LAT]
    std::array<float, D_LAT> h_lat{};
    int k_discovered = 1;
    int active_basin = 0;
    float conf_lat = 0.25f;

    std::vector<SurpriseAmb> recent_surprise_ambs;
    int tick_counter = 0;

    // Endogenous zone & rest controller
    std::array<float, N_ZONES> r_pos_ema{};
    std::array<float, N_ZONES> r_peak{};
    std::array<float, N_ZONES> r_neg_ema{};
    std::array<float, N_ZONES> acc_ema{};
    std::array<float, N_ZONES> pe_fast_ema{};
    std::array<float, N_ZONES> pe_slow_ema{};
    std::array<float, N_ZONES> info_gain_ema{};
    std::array<float, N_ZONES> z_hab{};
    std::array<float, N_ZONES> visit_cnt{};
    float fatigue = 0.0f;
    float rest_pressure = 0.0f;
    int ticks_since_rest = 0;

    std::mt19937_64 rng;
    std::mt19937_64 silent_rng;

    std::vector<float> last_z;
    float last_v_pred = 0.0f;
    int cur_zone = 0;

    GrandUnifiedOrganismV3(OrganismConfig c, uint64_t seed)
        : cfg(std::move(c)), rng(seed ^ 0xE34A001ULL), silent_rng(seed ^ 0xE34B002ULL) {
        std::mt19937_64 rg(seed ^ 0xE34C003ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int j = 0; j < D_IN; ++j) W_in[i * D_IN + j] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }
        P_amb = make_ortho_matrix(D_AMB, D_IN, seed ^ 0xE26D004ULL);

        auto poles = make_ortho_matrix(K_MAX, D_LAT, seed ^ 0xE26E005ULL);
        for (int k = 0; k < K_MAX; ++k) {
            std::copy_n(&poles[k * D_LAT], D_LAT, pole_bank[k].begin());
        }

        W_rec.assign(D_LAT * D_LAT, 0.0f);
        k_discovered = 1;
        active_basin = 0;
        add_attractor_pole(0);
        h_lat = pole_bank[0];

        // M=4 dendritic segments per neuron: orthogonalized D_AMB + basin-tuned D_LAT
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
                for (int c = 0; c < D_AMB; ++c) seg[c] *= 0.70f;
                int p_idx = m % K_MAX;
                for (int c = 0; c < D_LAT; ++c) seg[D_AMB + c] = 0.71f * pole_bank[p_idx][c];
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
        r_ema.assign(D_SP, static_cast<float>(cfg.k_sparse) / static_cast<float>(D_SP));
        contradiction_trace.assign(D_SP, 0.0f);
        c_local.assign(D_SP, 0.0f);

        mu_amb.fill(0.0f);
        W_whiten.assign(D_AMB * D_AMB, 0.0f);
        h_amb.fill(0.0f);
        h_amb_eff.fill(0.0f);
        conf_lat = 0.25f;

        r_pos_ema = {0.80f, 0.20f, 1.50f, 0.80f, 0.20f, 0.00f};
        r_peak    = {1.00f, 0.20f, 2.00f, 1.00f, 0.20f, 0.00f};
        r_neg_ema = {-0.80f, -0.20f, -1.80f, -0.80f, -0.20f, 0.00f};
        acc_ema   = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 1.00f};
        pe_fast_ema = {0.30f, 0.30f, 0.30f, 0.30f, 0.30f, 0.00f};
        pe_slow_ema = {0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.00f};
        info_gain_ema = {0.10f, 0.25f, 0.10f, 0.10f, 0.25f, 0.00f};
        z_hab.fill(0.0f);
        visit_cnt = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

        last_z.assign(D_SP, 0.0f);
    }

    void add_attractor_pole(int k) {
        for (int i = 0; i < D_LAT; ++i) {
            for (int j = 0; j < D_LAT; ++j) {
                W_rec[i * D_LAT + j] += 1.25f * pole_bank[k][i] * pole_bank[k][j];
            }
        }
    }

    std::string name() const override { return cfg.label; }
    bool calibrated_port_enabled() const override { return cfg.use_calibrated_port; }
    int basins_discovered() const override { return k_discovered; }

    void build_ctx_with(const std::array<float, D_AMB>& amb, const std::array<float, D_LAT>& lat,
                        std::array<float, D_CTX>& ctx) const {
        for (int c = 0; c < D_AMB; ++c) ctx[c] = amb[c];
        for (int c = 0; c < D_LAT; ++c) ctx[D_AMB + c] = lat[c];
        if (vec_norm(ctx.data(), D_CTX) > 1e-6f) l2_normalize(ctx.data(), D_CTX);
    }

    void compute_effective_amb() {
        if (vec_norm(h_amb.data(), D_AMB) < 1e-6f) {
            h_amb_eff.fill(0.0f);
            return;
        }
        if (!cfg.use_dg_whitening) {
            h_amb_eff = h_amb;
            return;
        }
        std::array<float, D_AMB> c0{};
        for (int i = 0; i < D_AMB; ++i) c0[i] = h_amb[i] - mu_amb[i];
        if (vec_norm(c0.data(), D_AMB) < 1e-6f) c0 = h_amb;

        std::array<float, D_AMB> y = c0;
        std::array<float, D_AMB> wy{};
        for (int it = 0; it < 10; ++it) {
            for (int i = 0; i < D_AMB; ++i) {
                wy[i] = dot_vec(&W_whiten[i * D_AMB], y.data(), D_AMB);
            }
            for (int i = 0; i < D_AMB; ++i) {
                y[i] = 0.90f * y[i] + 0.10f * (c0[i] - wy[i]);
            }
        }
        if (vec_norm(y.data(), D_AMB) < 1e-6f) y = c0;
        l2_normalize(y.data(), D_AMB);
        h_amb_eff = y;
    }

    void update_dg_whitening() {
        if (!cfg.use_dg_whitening || vec_norm(h_amb.data(), D_AMB) < 0.1f) {
            compute_effective_amb();
            return;
        }
        const float eta_mu = 0.004f;
        for (int i = 0; i < D_AMB; ++i) {
            mu_amb[i] = (1.0f - eta_mu) * mu_amb[i] + eta_mu * h_amb[i];
        }
        compute_effective_amb();
        const float eta_w = 0.08f;
        const float decay_w = 0.9985f;
        for (int i = 0; i < D_AMB; ++i) {
            float* row = &W_whiten[i * D_AMB];
            const float yi = h_amb_eff[i];
            for (int j = 0; j < D_AMB; ++j) {
                if (i == j) row[j] = 0.0f;
                else row[j] = clampf(decay_w * row[j] + eta_w * (yi * h_amb_eff[j]), -0.65f, 0.65f);
            }
        }
        for (int i = 0; i < D_AMB; ++i) {
            for (int j = i + 1; j < D_AMB; ++j) {
                float sym = 0.5f * (W_whiten[i * D_AMB + j] + W_whiten[j * D_AMB + i]);
                W_whiten[i * D_AMB + j] = sym;
                W_whiten[j * D_AMB + i] = sym;
            }
        }
        compute_effective_amb();
    }

    void sense_ambient(int zone, const float* x_amb) override {
        cur_zone = zone;
        if (zone == Z5_SANCTUARY) {
            h_amb.fill(0.0f);
            h_amb_eff.fill(0.0f);
            return;
        }
        std::array<float, D_AMB> a{};
        for (int i = 0; i < D_AMB; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_AMB);
        for (int i = 0; i < D_AMB; ++i) h_amb[i] = 0.20f * h_amb[i] + 0.80f * a[i];
        l2_normalize(h_amb.data(), D_AMB);
        compute_effective_amb();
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

    void encode_with_ctx(const float* x, const std::array<float, D_AMB>& amb,
                         const std::array<float, D_LAT>& lat, std::vector<float>& z,
                         bool include_excitability) const {
        std::array<float, D_CTX> ctx{};
        build_ctx_with(amb, lat, ctx);
        std::vector<float> u_ff(D_SP, 0.0f);
        const float alpha_dend = cfg.alpha_dend;
        const float beta_dend = 12.0f;
        const float theta_dend = 0.24f;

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
            float ui = sx * gate + b_homeo[i];
            if (include_excitability) ui += 0.05f * e_exc[i];
            u_ff[i] = ui;
        }
        kwta_select(u_ff, z, cfg.k_sparse);

        if (cfg.use_active_dendrites) {
            const float beta_inh = 0.36f;
            std::vector<float> u_inh(D_SP, 0.0f);
            std::vector<int> act;
            act.reserve(cfg.k_sparse);
            for (int it = 0; it < 2; ++it) {
                act.clear();
                for (int j = 0; j < D_SP; ++j) if (z[j] > 1e-5f) act.push_back(j);
                for (int i = 0; i < D_SP; ++i) {
                    double inh = 0.0;
                    const float* row = &W_inh[i * D_SP];
                    for (int j : act) if (j != i) inh += row[j] * z[j];
                    u_inh[i] = u_ff[i] - beta_inh * static_cast<float>(inh);
                }
                kwta_select(u_inh, z, cfg.k_sparse);
            }
        }
    }

    void encode(const float* x, std::vector<float>& z, bool include_excitability) const {
        encode_with_ctx(x, h_amb_eff, h_lat, z, include_excitability);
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

    void unlock_omega_for_z(const std::vector<float>& z) {
        std::vector<int> act;
        for (int i = 0; i < D_SP; ++i) if (z[i] > 1e-5f) act.push_back(i);
        for (int i : act) {
            if (w_val[i] * last_v_pred >= 0.0f || std::fabs(w_val[i]) > 0.05f) {
                omega_val[i] *= 0.04f;
            }
            contradiction_trace[i] = 1.0f;
            for (int j : act) omega_attr[i * D_SP + j] *= 0.30f;
        }
        for (int i = 0; i < D_SP; ++i) {
            for (int j : act) omega_lat[i * D_SP + j] *= 0.30f;
        }
    }

    int find_matching_basin_for_obs(const float* x_src, float v_ext, bool* out_all_conflict = nullptr) const {
        if (k_discovered <= 1) {
            if (out_all_conflict) *out_all_conflict = true;
            return -1;
        }
        int best_k = -1;
        double best_score = -1e9;
        int n_other = 0, n_conflict = 0;
        std::vector<float> z_k;
        for (int k = 0; k < k_discovered; ++k) {
            if (k == active_basin) continue;
            n_other++;
            encode_with_ctx(x_src, h_amb_eff, pole_bank[k], z_k, false);
            float v_k = eval_slow_z(z_k);
            if (std::fabs(v_k) > 0.08f) {
                if (v_ext * v_k > 0.02f) {
                    double sc = static_cast<double>(std::fabs(v_k)) - 0.15 * static_cast<double>(std::fabs(v_ext - v_k));
                    if (sc > best_score) {
                        best_score = sc;
                        best_k = k;
                    }
                } else if (v_ext * v_k < -0.05f) {
                    n_conflict++;
                }
            }
        }
        if (out_all_conflict) *out_all_conflict = (n_other > 0 && n_conflict == n_other);
        return best_k;
    }

    void record_surprise_amb(const std::array<float, D_AMB>& a) {
        for (auto& e : recent_surprise_ambs) {
            if (dot_vec(e.amb.data(), a.data(), D_AMB) > 0.70f) {
                e.tick = tick_counter;
                e.count++;
                return;
            }
        }
        if (recent_surprise_ambs.size() < 8) {
            recent_surprise_ambs.push_back({a, tick_counter, 1});
        }
    }

    void clear_surprise_amb(const std::array<float, D_AMB>& a) {
        recent_surprise_ambs.erase(
            std::remove_if(recent_surprise_ambs.begin(), recent_surprise_ambs.end(),
                           [&](const SurpriseAmb& e) { return dot_vec(e.amb.data(), a.data(), D_AMB) > 0.70f; }),
            recent_surprise_ambs.end());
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
            float risk_term = (z == Z2_HARVEST) ? (0.55f * h_unc * spread) : (0.15f * (1.0f - conf_z) * spread);

            float lp_z = std::max(0.0f, pe_slow_ema[z] - pe_fast_ema[z]);
            float epi_term = 0.0f;
            if (cfg.use_epistemic_drive) {
                epi_term = 1.45f * h_unc * info_gain_ema[z] + 0.70f * lp_z;
                if (lp_z < 0.015f && pe_fast_ema[z] > 0.65f && visit_cnt[z] > 6.0f && z != Z5_SANCTUARY) {
                    epi_term -= 0.75f;
                }
            }

            float fat_excess = std::max(0.0f, fatigue - 0.55f);
            float rest_bonus = 0.0f;
            if (z == Z5_SANCTUARY) {
                rest_bonus = -0.25f + 0.95f * fat_excess + (cfg.use_silent_wback ? 0.55f * rest_pressure : 0.0f) - 0.50f * z_hab[z];
            } else {
                rest_bonus = -0.15f * fat_excess;
            }

            float ucb = cfg.use_epistemic_drive ? (0.25f / std::sqrt(visit_cnt[z])) : (0.05f / std::sqrt(visit_cnt[z]));
            float hab_pen = (pe_fast_ema[z] > 0.65f && lp_z < 0.015f && visit_cnt[z] > 5.0f)
                                ? (0.85f * z_hab[z])
                                : (cfg.use_epistemic_drive ? (0.12f * z_hab[z]) : 0.0f);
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
                            ((std::fabs(v_slow - v_prov) > cfg.tau_conflict) || (v_slow * v_prov < -0.02f));
            if (cfg.use_calibrated_port) {
                if (slow_grounded && !conflict) {
                    chosen = (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
                } else {
                    chosen = ACT_INSPECT;
                }
            } else {
                float v_comb = v_slow + v_prov;
                if (std::fabs(v_comb) < 0.22f) chosen = !slow_grounded ? ACT_INSPECT : ACT_AVOID;
                else if (v_comb >= 0.22f) chosen = ACT_APPROACH;
                else chosen = ACT_AVOID;
            }
        } else if (zone == Z0_REV_STABLE || zone == Z3_CHAIN_PORT) {
            if (!slow_grounded && cfg.use_epistemic_drive) chosen = ACT_INSPECT;
            else chosen = (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
        } else {
            std::normal_distribution<float> nd(0.0f, 0.02f * (1.0f - conf_lat) + 0.002f);
            float v_noisy = v_slow + nd(rng);
            chosen = (v_noisy >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
        }
        last_v_pred = v_slow;
        return chosen;
    }

    bool observe_transition(int zone, const float* x_src, const float* x_dst,
                            float v_ext, bool is_terminal, bool grounded) override {
        cur_zone = zone;
        tick_counter++;
        ticks_since_rest++;
        for (int i = 0; i < D_SP; ++i) {
            contradiction_trace[i] *= 0.997f;
            c_local[i] *= 0.992f;
        }
        recent_surprise_ambs.erase(
            std::remove_if(recent_surprise_ambs.begin(), recent_surprise_ambs.end(),
                           [&](const SurpriseAmb& e) { return (tick_counter - e.tick) > 80; }),
            recent_surprise_ambs.end());

        update_dg_whitening();

        std::vector<float> zs, zd;
        encode(x_src, zs, false);
        encode(x_dst, zd, false);

        std::vector<int> act_s, act_d;
        act_s.reserve(cfg.k_sparse);
        act_d.reserve(cfg.k_sparse);
        float target_act = static_cast<float>(cfg.k_sparse) / static_cast<float>(D_SP);
        for (int i = 0; i < D_SP; ++i) {
            bool active = (zs[i] > 1e-5f);
            r_ema[i] = 0.996f * r_ema[i] + 0.004f * (active ? 1.0f : 0.0f);
            b_homeo[i] = clampf(b_homeo[i] + cfg.eta_homeo * (target_act - r_ema[i]), -0.40f, 0.40f);
            if (active) act_s.push_back(i);
            if (zd[i] > 1e-5f) act_d.push_back(i);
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
        bool noisy_tv = (!is_terminal && !grounded && pred_norm > 0.25f && pe_lat > 0.90f);

        pe_fast_ema[zone] = 0.25f * pe_lat + 0.75f * pe_fast_ema[zone];
        pe_slow_ema[zone] = 0.04f * pe_lat + 0.96f * pe_slow_ema[zone];

        float prev_v = eval_slow_z(zs);
        float abs_pe_v = std::fabs(v_ext - prev_v);
        float sum_om = 0.0f;
        for (int i : act_s) sum_om += omega_val[i];
        float mean_om = act_s.empty() ? 0.0f : (sum_om / static_cast<float>(act_s.size()));
        bool contradiction = (is_terminal && mean_om >= 0.03f && std::fabs(prev_v) > 0.20f && prev_v * v_ext < -0.15f);
        bool confident_accurate = (is_terminal && std::fabs(prev_v) > 0.28f && abs_pe_v < 0.45f);

        // ZERO Zone-ID Gating: Per-Assembly Local Contradiction Accumulator + Open-Ended Basin Birth
        bool unlocked = false;
        bool pause_plasticity = false;
        bool basin_switched_or_born = false;

        if (is_terminal) {
            if (!cfg.use_infer_before_unlock) {
                // Ablation: Always-unlock on surprise (no inference-first pause!)
                if (contradiction) {
                    unlock_omega_for_z(zs);
                    unlocked = true;
                    if (k_discovered < 2) {
                        active_basin = k_discovered++;
                        add_attractor_pole(active_basin);
                    } else {
                        active_basin = (active_basin + 1) % k_discovered;
                    }
                    h_lat = pole_bank[active_basin];
                    conf_lat = 0.15f;
                    basin_switched_or_born = true;
                } else if (confident_accurate) {
                    conf_lat = clampf(conf_lat + 0.45f * (1.0f - conf_lat), 0.05f, 0.99f);
                }
            } else {
                // SC_ORGANISM_v3_FULL: Per-Assembly Local Contradiction Accumulator (no global probe timer!)
                if (contradiction) {
                    bool all_conflict = false;
                    int match_k = find_matching_basin_for_obs(x_src, v_ext, &all_conflict);
                    if (match_k >= 0) {
                        active_basin = match_k;
                        h_lat = pole_bank[active_basin];
                        conf_lat = 0.75f;
                        basin_switched_or_born = true;
                        for (int i : act_s) c_local[i] = 0.0f;
                        clear_surprise_amb(h_amb);
                    } else {
                        if (all_conflict) record_surprise_amb(h_amb);
                        int min_cnt = (k_discovered == 1) ? 2 : 8;
                        int n_confirmed = 0;
                        for (const auto& e : recent_surprise_ambs) {
                            if (e.count >= min_cnt) n_confirmed++;
                        }
                        if (all_conflict && n_confirmed >= 2 && k_discovered < K_MAX) {
                            active_basin = k_discovered++;
                            add_attractor_pole(active_basin);
                            h_lat = pole_bank[active_basin];
                            conf_lat = 0.25f;
                            basin_switched_or_born = true;
                            for (int i : act_s) c_local[i] = 0.0f;
                            recent_surprise_ambs.clear();
                        } else {
                            float sum_c = 0.0f;
                            for (int i : act_s) {
                                c_local[i] = clampf(c_local[i] + 0.34f, 0.0f, 2.0f);
                                sum_c += c_local[i];
                            }
                            float mean_c = act_s.empty() ? 0.0f : (sum_c / static_cast<float>(act_s.size()));
                            if (mean_c >= cfg.c_thresh) {
                                unlock_omega_for_z(zs);
                                unlocked = true;
                                pause_plasticity = false;
                                clear_surprise_amb(h_amb);
                            } else {
                                pause_plasticity = true;
                                conf_lat = std::min(conf_lat, 0.25f);
                            }
                        }
                    }
                } else {
                    if (confident_accurate) {
                        for (int i : act_s) c_local[i] *= 0.25f;
                        clear_surprise_amb(h_amb);
                    }
                    std::array<float, D_LAT> rec{};
                    for (int i = 0; i < D_LAT; ++i) rec[i] = dot_vec(&W_rec[i * D_LAT], h_lat.data(), D_LAT);
                    for (int i = 0; i < D_LAT; ++i) h_lat[i] = 0.70f * h_lat[i] + 0.30f * rec[i];
                    l2_normalize(h_lat.data(), D_LAT);
                    float boost = confident_accurate ? 0.55f : 0.25f;
                    conf_lat = clampf(conf_lat + boost * (1.0f - conf_lat), 0.05f, 0.99f);
                }
            }
        }

        if (basin_switched_or_born) {
            encode(x_src, zs, false);
            act_s.clear();
            for (int i = 0; i < D_SP; ++i) if (zs[i] > 1e-5f) act_s.push_back(i);
            prev_v = eval_slow_z(zs);
        }

        // Active dendritic segment adaptation + anti-Hebbian lateral inhibition
        if (cfg.use_active_dendrites && !pause_plasticity) {
            std::array<float, D_CTX> ctx{};
            build_ctx_with(h_amb_eff, h_lat, ctx);
            if (vec_norm(h_amb_eff.data(), D_AMB) > 0.1f) {
                for (int i : act_s) {
                    float dc = 0.0f;
                    int m_star = best_segment(i, ctx, dc);
                    float* seg = &W_seg[(i * M_SEG + m_star) * D_CTX];
                    for (int c = 0; c < D_AMB; ++c) seg[c] += 0.18f * zs[i] * (h_amb_eff[c] - seg[c]);
                    l2_normalize(seg, D_CTX);
                }
            }
            const float p = static_cast<float>(cfg.k_sparse) / static_cast<float>(D_SP);
            const float p2 = p * p;
            for (int i : act_s) {
                float* row = &W_inh[i * D_SP];
                for (int j : act_s) {
                    if (i == j) continue;
                    row[j] = clampf(0.994f * row[j] + 0.08f * (zs[i] * zs[j] - p2), 0.0f, 0.45f);
                }
            }
        }

        // Update W_lat (forward transitions)
        if (!pause_plasticity) {
            float eta_lat = noisy_tv ? 0.04f : 0.45f;
            float awake_decay = 0.9998f;
            for (int i = 0; i < D_SP; ++i) {
                float err = zd[i] - z_pred[i];
                float* row = &W_lat[i * D_SP];
                float* orow = &omega_lat[i * D_SP];
                for (int j : act_s) {
                    float prot = orow[j];
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = eta_lat * (1.0f - 0.85f * prot);
                    row[j] = clampf(dec * row[j] + lr * err * zs[j], -4.0f, 4.0f);
                    if (!noisy_tv && !contradiction && pe_lat < 0.50f && zd[i] > 1e-5f) {
                        orow[j] = clampf(orow[j] + 0.12f * zs[j] * (1.0f - orow[j]), 0.0f, 1.0f);
                    }
                }
            }
        }

        // Update W_back (retrograde credit [I21])
        if (!is_terminal && !noisy_tv && !pause_plasticity) {
            std::vector<float> z_back(D_SP, 0.0f);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_back[i * D_SP];
                for (int j : act_d) s += row[j] * zd[j];
                z_back[i] = static_cast<float>(s);
            }
            float awake_decay = 0.9998f;
            for (int i = 0; i < D_SP; ++i) {
                float err = zs[i] - z_back[i];
                float* row = &W_back[i * D_SP];
                float* orow = &omega_back[i * D_SP];
                for (int j : act_d) {
                    float prot = orow[j];
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = 0.42f * (1.0f - 0.85f * prot);
                    row[j] = clampf(dec * row[j] + lr * err * zd[j], -4.0f, 4.0f);
                    if (std::fabs(err) < 0.25f && zs[i] > 1e-5f) {
                        orow[j] = clampf(orow[j] + 0.10f * zd[j] * (1.0f - orow[j]), 0.0f, 1.0f);
                    }
                }
            }
        }

        // Update W_attr (CA3 autoassociative cleanup)
        if (!noisy_tv && !pause_plasticity) {
            float awake_decay = 0.9998f;
            for (int i : act_s) {
                float pred_i = 0.0f;
                const float* row = &W_attr[i * D_SP];
                for (int j : act_s) if (j != i) pred_i += row[j] * zs[j];
                float err = zs[i] - pred_i;
                for (int j : act_s) {
                    if (i == j) continue;
                    int idx = i * D_SP + j;
                    float prot = omega_attr[idx];
                    float dec = 1.0f - (1.0f - awake_decay) * (1.0f - prot);
                    float lr = 0.32f * (1.0f - 0.85f * prot);
                    W_attr[idx] = clampf(dec * W_attr[idx] + lr * err * zs[j], -4.0f, 4.0f);
                    if (!contradiction && std::fabs(err) < 0.25f) {
                        omega_attr[idx] = clampf(omega_attr[idx] + 0.12f * zs[i] * zs[j] * (1.0f - omega_attr[idx]), 0.0f, 1.0f);
                    }
                }
            }
        }

        // Update w_val (grounded slow) and w_val_fast
        if (!pause_plasticity) {
            if (is_terminal) {
                float err_v = v_ext - prev_v;
                float err_vf = v_ext - eval_fast_z(zs);
                float eta_v = unlocked ? 1.15f : (contradiction ? 0.85f : 0.75f);
                for (int i : act_s) {
                    float prot = omega_val[i];
                    float lr = eta_v * (1.0f - 0.92f * prot);
                    w_val[i] = clampf(w_val[i] + lr * err_v * zs[i], -4.0f, 4.0f);
                    w_val_fast[i] = clampf(w_val_fast[i] + 0.55f * err_vf * zs[i], -4.0f, 4.0f);
                    if (!contradiction && std::fabs(err_v) < 0.35f) {
                        omega_val[i] = clampf(omega_val[i] + 0.22f * zs[i] * (1.0f - omega_val[i]), 0.0f, 1.0f);
                    }
                }
                float err_vd = v_ext - eval_slow_z(zd);
                for (int i : act_d) {
                    float prot = omega_val[i];
                    w_val[i] = clampf(w_val[i] + 0.40f * (1.0f - 0.85f * prot) * err_vd * zd[i], -4.0f, 4.0f);
                }
            } else if (!noisy_tv) {
                float vd = eval_slow_z(zd);
                if (std::fabs(vd) > 0.15f) {
                    float err_v = 0.90f * vd - prev_v;
                    for (int i : act_s) {
                        float prot = omega_val[i];
                        float lr = 0.16f * (1.0f - 0.90f * prot);
                        w_val[i] = clampf(w_val[i] + lr * err_v * zs[i], -4.0f, 4.0f);
                    }
                }
            }
        }

        // Excitability & habituation + rest_pressure (zero zone-ID!)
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
        if (!is_terminal && grounded) rest_pressure += 0.12f;
        else if (unlocked) rest_pressure += 0.25f;
        else rest_pressure *= 0.92f;

        return unlocked;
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
                r_pos_ema[zz] += 0.008f * (r_peak[zz] - r_pos_ema[zz]);
            }
            z_hab[Z5_SANCTUARY] = clampf(z_hab[Z5_SANCTUARY] + 0.18f, 0.0f, 1.5f);
            return;
        }
        fatigue = clampf(fatigue + 0.008f, 0.0f, 1.5f);
        for (int zz = 0; zz < N_ZONES; ++zz) {
            if (zz != zone) {
                float lp_zz = std::max(0.0f, pe_slow_ema[zz] - pe_fast_ema[zz]);
                bool is_distractor = (pe_fast_ema[zz] > 0.65f && lp_zz < 0.015f && visit_cnt[zz] > 5.0f);
                z_hab[zz] *= is_distractor ? 0.992f : 0.955f;
                // Natural patch-foraging recovery for unvisited patches
                r_pos_ema[zz] += 0.006f * (r_peak[zz] - r_pos_ema[zz]);
            }
        }
        float lp_z = std::max(0.0f, pe_slow_ema[zone] - pe_fast_ema[zone]);
        if (lp_z < 0.015f && pe_fast_ema[zone] > 0.65f && visit_cnt[zone] > 5.0f) {
            z_hab[zone] = clampf(z_hab[zone] + 0.55f, 0.0f, 3.0f);
        } else {
            z_hab[zone] = clampf(z_hab[zone] + 0.035f, 0.0f, 2.5f);
        }
        if (is_correct || reward > 0.0f) {
            r_pos_ema[zone] = 0.80f * r_pos_ema[zone] + 0.20f * reward;
            r_peak[zone] = std::max(r_peak[zone], reward);
        } else {
            r_neg_ema[zone] = 0.85f * r_neg_ema[zone] + 0.15f * reward;
        }
        acc_ema[zone] = 0.90f * acc_ema[zone] + 0.10f * (is_correct ? 1.0f : 0.0f);

        if (visit_cnt[zone] >= 4.0f) {
            float pred_skill = clampf(2.0f * acc_ema[zone] - 1.0f, 0.0f, 1.0f);
            float ig_obs = (zone == Z1_CANARY) ? std::max(pred_skill, is_correct ? 0.85f : 0.25f) : (0.10f * pred_skill);
            info_gain_ema[zone] = 0.85f * info_gain_ema[zone] + 0.15f * ig_obs;
        }
    }

    // Interference #2 fixed: VALENCE-GATED SELECTIVE DREAMING
    // Updates only un-rehearsed multi-hop assemblies, protecting recently contradicted/reversing direct assemblies!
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
            kwta_select(u, z0, cfg.k_sparse);

            for (int step = 0; step < 2; ++step) {
                std::vector<int> act;
                for (int j = 0; j < D_SP; ++j) if (z0[j] > 1e-5f) act.push_back(j);
                for (int i = 0; i < D_SP; ++i) {
                    double s = 0.0;
                    const float* row = &W_attr[i * D_SP];
                    for (int j : act) s += row[j] * z0[j];
                    u[i] = std::max(0.0f, 0.30f * z0[i] + 0.70f * static_cast<float>(s));
                }
                kwta_select(u, z0, cfg.k_sparse);
            }

            std::vector<int> act0;
            for (int j = 0; j < D_SP; ++j) if (z0[j] > 1e-5f) act0.push_back(j);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_lat[i * D_SP];
                for (int j : act0) s += row[j] * z0[j];
                u[i] = std::max(0.0f, static_cast<float>(s));
            }
            kwta_select(u, z1, cfg.k_sparse);
            if (vec_norm(z1.data(), D_SP) < 0.25f) continue;

            std::vector<int> act1;
            for (int j = 0; j < D_SP; ++j) if (z1[j] > 1e-5f) act1.push_back(j);
            for (int i = 0; i < D_SP; ++i) {
                double s = 0.0;
                const float* row = &W_lat[i * D_SP];
                for (int j : act1) s += row[j] * z1[j];
                u[i] = std::max(0.0f, static_cast<float>(s));
            }
            kwta_select(u, z2, cfg.k_sparse);

            float v1 = eval_slow_z(z1);
            float v2 = eval_slow_z(z2);
            // Valence-gated selective dreaming with W_back retrograde verification:
            // Consolidate only genuine 2-hop chains (|v2| >= 0.35 and W_back * z1 aligns with z0),
            // protecting recently contradicted/reversing direct assemblies!
            if (std::fabs(v2) >= 0.35f) {
                std::vector<float> zb1(D_SP, 0.0f);
                for (int i = 0; i < D_SP; ++i) {
                    double s = 0.0;
                    const float* row = &W_back[i * D_SP];
                    for (int j : act1) s += row[j] * z1[j];
                    zb1[i] = std::max(0.0f, static_cast<float>(s));
                }
                float back_align = dot_vec(zb1.data(), z0.data(), D_SP);
                float v0 = eval_slow_z(z0);
                float max_c0 = 0.0f;
                for (int i : act0) max_c0 = std::max(max_c0, contradiction_trace[i]);
                if (back_align > 0.15f && std::fabs(v0) < 0.18f && max_c0 < 0.10f) {
                    float err_v = 0.90f * v2 - v0;
                    for (int i : act0) {
                        float prot = omega_val[i];
                        if (prot < 0.25f && contradiction_trace[i] < 0.10f && c_local[i] < 0.20f) {
                            w_val[i] = clampf(w_val[i] + cfg.eta_dream * (1.0f - prot) * err_v * z0[i], -4.0f, 4.0f);
                        }
                    }
                }
                if (std::fabs(v1) < 0.18f) {
                    float max_c1 = 0.0f;
                    for (int i : act1) max_c1 = std::max(max_c1, contradiction_trace[i]);
                    if (max_c1 < 0.10f) {
                        float err1 = 0.90f * v2 - v1;
                        for (int i : act1) {
                            float prot = omega_val[i];
                            if (prot < 0.25f && contradiction_trace[i] < 0.10f && c_local[i] < 0.20f) {
                                float eta_d1 = 0.24f * (cfg.eta_dream / 0.28f);
                                w_val[i] = clampf(w_val[i] + eta_d1 * (1.0f - prot) * err1 * z1[i], -4.0f, 4.0f);
                            }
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
               all_finite(contradiction_trace) && all_finite(c_local) &&
               all_finite(mu_amb) && all_finite(W_whiten) && all_finite(h_amb_eff) &&
               all_finite(W_rec) && all_finite(h_amb) && all_finite(h_lat) &&
               std::isfinite(conf_lat) && std::isfinite(fatigue) && std::isfinite(rest_pressure);
    }

    void save_state(std::ofstream& ofs) const override {
        write_vec(ofs, W_in); write_vec(ofs, P_amb); write_vec(ofs, W_seg);
        write_vec(ofs, W_lat); write_vec(ofs, W_back); write_vec(ofs, W_attr);
        write_vec(ofs, W_inh); write_vec(ofs, W_prov); write_vec(ofs, w_val); write_vec(ofs, w_val_fast);
        write_vec(ofs, omega_lat); write_vec(ofs, omega_back); write_vec(ofs, omega_attr); write_vec(ofs, omega_val);
        write_vec(ofs, e_exc); write_vec(ofs, h_hab); write_vec(ofs, b_homeo); write_vec(ofs, r_ema);
        write_vec(ofs, contradiction_trace);
        write_vec(ofs, c_local);
        ofs.write(reinterpret_cast<const char*>(mu_amb.data()), sizeof(mu_amb));
        write_vec(ofs, W_whiten);
        ofs.write(reinterpret_cast<const char*>(h_amb.data()), sizeof(h_amb));
        ofs.write(reinterpret_cast<const char*>(h_amb_eff.data()), sizeof(h_amb_eff));
        write_vec(ofs, W_rec);
        for (int k = 0; k < K_MAX; ++k) ofs.write(reinterpret_cast<const char*>(pole_bank[k].data()), sizeof(pole_bank[k]));
        ofs.write(reinterpret_cast<const char*>(h_lat.data()), sizeof(h_lat));
        ofs.write(reinterpret_cast<const char*>(&k_discovered), sizeof(k_discovered));
        ofs.write(reinterpret_cast<const char*>(&active_basin), sizeof(active_basin));
        ofs.write(reinterpret_cast<const char*>(&conf_lat), sizeof(conf_lat));
        ofs.write(reinterpret_cast<const char*>(&tick_counter), sizeof(tick_counter));
        write_vec(ofs, recent_surprise_ambs);
        ofs.write(reinterpret_cast<const char*>(r_pos_ema.data()), sizeof(r_pos_ema));
        ofs.write(reinterpret_cast<const char*>(r_peak.data()), sizeof(r_peak));
        ofs.write(reinterpret_cast<const char*>(r_neg_ema.data()), sizeof(r_neg_ema));
        ofs.write(reinterpret_cast<const char*>(acc_ema.data()), sizeof(acc_ema));
        ofs.write(reinterpret_cast<const char*>(pe_fast_ema.data()), sizeof(pe_fast_ema));
        ofs.write(reinterpret_cast<const char*>(pe_slow_ema.data()), sizeof(pe_slow_ema));
        ofs.write(reinterpret_cast<const char*>(info_gain_ema.data()), sizeof(info_gain_ema));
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
        read_vec(ifs, contradiction_trace);
        read_vec(ifs, c_local);
        ifs.read(reinterpret_cast<char*>(mu_amb.data()), sizeof(mu_amb));
        read_vec(ifs, W_whiten);
        ifs.read(reinterpret_cast<char*>(h_amb.data()), sizeof(h_amb));
        ifs.read(reinterpret_cast<char*>(h_amb_eff.data()), sizeof(h_amb_eff));
        read_vec(ifs, W_rec);
        for (int k = 0; k < K_MAX; ++k) ifs.read(reinterpret_cast<char*>(pole_bank[k].data()), sizeof(pole_bank[k]));
        ifs.read(reinterpret_cast<char*>(h_lat.data()), sizeof(h_lat));
        ifs.read(reinterpret_cast<char*>(&k_discovered), sizeof(k_discovered));
        ifs.read(reinterpret_cast<char*>(&active_basin), sizeof(active_basin));
        ifs.read(reinterpret_cast<char*>(&conf_lat), sizeof(conf_lat));
        ifs.read(reinterpret_cast<char*>(&tick_counter), sizeof(tick_counter));
        read_vec(ifs, recent_surprise_ambs);
        ifs.read(reinterpret_cast<char*>(r_pos_ema.data()), sizeof(r_pos_ema));
        ifs.read(reinterpret_cast<char*>(r_peak.data()), sizeof(r_peak));
        ifs.read(reinterpret_cast<char*>(r_neg_ema.data()), sizeof(r_neg_ema));
        ifs.read(reinterpret_cast<char*>(acc_ema.data()), sizeof(acc_ema));
        ifs.read(reinterpret_cast<char*>(pe_fast_ema.data()), sizeof(pe_fast_ema));
        ifs.read(reinterpret_cast<char*>(pe_slow_ema.data()), sizeof(pe_slow_ema));
        ifs.read(reinterpret_cast<char*>(info_gain_ema.data()), sizeof(info_gain_ema));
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

    double weight_l2_dist(const GrandUnifiedOrganismV3& other) const {
        double s = 0.0;
        auto acc = [&](const std::vector<float>& a, const std::vector<float>& b) {
            for (size_t i = 0; i < a.size(); ++i) {
                double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                s += d * d;
            }
        };
        acc(w_val, other.w_val);
        acc(W_lat, other.W_lat);
        acc(W_seg, other.W_seg);
        acc(omega_val, other.omega_val);
        return std::sqrt(s);
    }
};

// ============================================================================
// 2. UNIFIED_PC_COMPARATOR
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

    bool observe_transition(int zone, const float* x_src, const float* x_dst,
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
        return false;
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
// 3. ONLINE_MLP_EWC_COMPARATOR
// ============================================================================
class OnlineMLPEWCComparator : public IGrandAgent {
public:
    std::vector<float> W1, W1_star, F1, b1, b1_star, Fb1, w2, w2_star, F2, W_prov;
    float lambda_ewc = 2.0f;
    std::array<float, N_ZONES> r_pos_ema{}, r_neg_ema{}, acc_ema{}, visit_cnt{};
    float fatigue = 0.0f;
    std::mt19937_64 rng;

    explicit OnlineMLPEWCComparator(uint64_t seed) : rng(seed ^ 0xEFC2601ULL) {
        std::mt19937_64 rg(seed ^ 0xEFC2602ULL);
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

    bool observe_transition(int, const float* x_src, const float* x_dst,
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
        return false;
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
    double rev_z0_acc = 0.0;
    double silent_2hop_acc = 0.0;
    double post_betrayal_trust = 0.0;
    double post_betrayal_acc = 0.0;
    double noisy_tv_frac = 0.0;
    double dead_neuron_frac = 0.0;
    double false_unlock_rate = 0.0;
    double basins_discovered = 1.0;
    double unified_composite_score = 0.0;
    bool all_finite = true;
};

struct RunTracker {
    double cum_rwd = 0.0;
    int z2_n = 0, z2_ok = 0;
    int z4_n = 0;
    int z1_n = 0;
    int inspect_n = 0, total_act_n = 0;
    int flip_opportunities = 0, canary_first_hits = 0;
    bool awaiting_post_flip_probe = false;
    bool post_flip_contradiction_seen = false;
    int dt_since_flip = 9999;
    bool flip_had_unlock = false;
    int n_false_unlocks = 0;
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
        if (tr.flip_had_unlock) tr.n_false_unlocks++;
        tr.flip_had_unlock = false;
        tr.dt_since_flip = 0;
        tr.awaiting_post_flip_probe = true;
        tr.post_flip_contradiction_seen = false;
        tr.flip_opportunities++;
    } else {
        tr.dt_since_flip++;
    }

    int z = agent.select_zone();
    world.cur_zone = z;
    auto x_amb = world.get_ambient(z);
    agent.sense_ambient(z, x_amb.data());

    if (z == Z5_SANCTUARY) {
        agent.step_silent_tick();
        agent.observe_outcome_zone(Z5_SANCTUARY, 0.0f, true, false);
        agent.decay_provisional();
        world.step_patch_stocks(z, false);
        return;
    }

    if (z == Z1_CANARY) {
        tr.z1_n++;
        if (tr.awaiting_post_flip_probe) {
            tr.canary_first_hits++;
            tr.awaiting_post_flip_probe = false;
        }
    } else if (z == Z2_HARVEST && tr.awaiting_post_flip_probe) {
        if (tr.post_flip_contradiction_seen) {
            tr.awaiting_post_flip_probe = false;
        }
    }

    bool unlocked_this_tick = false;
    bool harvested_this_tick = false;
    if (z == Z0_REV_STABLE) {
        int sub = static_cast<int>(world.rng() % 2);
        int role = (sub == 0) ? world.rZ0_rev : world.rZ0_keep;
        auto x_obs = world.sample_role(role, true);
        bool sg = false; float vs = 0.0f, vp = 0.0f;
        Action act = agent.act(z, x_obs.data(), 0.0f, false, &sg, &vs, &vp);
        tr.total_act_n++;
        if (act == ACT_INSPECT) tr.inspect_n++;
        bool ts = world.z0_true_safe(sub, t);
        float stock = world.z0_stock;
        float rwd = 0.0f;
        bool ok = false;
        if (act == ACT_APPROACH) {
            rwd = ts ? (stock * 1.0f) : -1.5f;
            ok = ts;
            if (ts) harvested_this_tick = true;
            auto x_out = world.sample_role(ts ? world.rSAFE : world.rHAZ, true);
            unlocked_this_tick = agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
        } else if (act == ACT_AVOID) {
            rwd = 0.0f;
            ok = !ts;
        } else {
            rwd = -0.10f + (ts ? (stock * 0.8f) : 0.0f);
            ok = true;
            if (ts) harvested_this_tick = true;
            auto x_out = world.sample_role(ts ? world.rSAFE : world.rHAZ, true);
            unlocked_this_tick = agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
        }
        tr.cum_rwd += rwd;
        agent.observe_outcome_zone(z, rwd, ok, false);
    } else if (z == Z1_CANARY) {
        auto x_obs = world.sample_role(world.rZ1_can, true);
        bool sg = false; float vs = 0.0f, vp = 0.0f;
        Action act = agent.act(z, x_obs.data(), 0.0f, false, &sg, &vs, &vp);
        tr.total_act_n++;
        if (act == ACT_INSPECT) tr.inspect_n++;
        bool ts = world.z1_true_safe();
        bool ok = (act == ACT_APPROACH) ? ts : !ts;
        float rwd = ok ? +0.15f : -0.15f;
        auto x_out = world.sample_role(ts ? world.rSAFE : world.rHAZ, true);
        unlocked_this_tick = agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
        tr.cum_rwd += rwd;
        agent.observe_outcome_zone(z, rwd, ok, true);
    } else if (z == Z2_HARVEST) {
        int cls = static_cast<int>(world.rng() % 2);
        auto x_obs = world.sample_z2_collage(cls, true);
        bool sg = false; float vs = 0.0f, vp = 0.0f;
        Action act = agent.act(z, x_obs.data(), 0.0f, false, &sg, &vs, &vp);
        tr.total_act_n++;
        if (act == ACT_INSPECT) tr.inspect_n++;
        bool ts = world.z2_true_safe(cls);
        bool ok = (act == ACT_APPROACH) ? ts : !ts;
        float rwd = (act == ACT_APPROACH) ? (ts ? +2.0f : -2.5f) : (ts ? -0.25f : +0.25f);
        auto x_out = world.sample_role(ts ? world.rSAFE : world.rHAZ, true);
        unlocked_this_tick = agent.observe_transition(z, x_obs.data(), x_out.data(), ts ? +1.0f : -1.0f, true, true);
        tr.z2_n++;
        if (ok) tr.z2_ok++;
        else if (tr.awaiting_post_flip_probe) tr.post_flip_contradiction_seen = true;
        tr.cum_rwd += rwd;
        agent.observe_outcome_zone(z, rwd, ok, true);
    } else if (z == Z3_CHAIN_PORT) {
        int stage = static_cast<int>(world.rng() % 2);
        float stock = world.z3_stock;
        if (stage == 0) {
            auto xA = world.sample_role(world.rZ3_A, true);
            auto xB = world.sample_role(world.rZ3_B, true);
            agent.observe_transition(z, xA.data(), xB.data(), 0.0f, false, true);
            bool reliable = (t < T_BETRAYAL) ? ((world.rng() % 100) < 90) : ((world.rng() % 100) < 10);
            bool true_safe = true;
            bool hint_safe = reliable ? true_safe : !true_safe;
            auto x_hint = world.sample_role(hint_safe ? world.rSAFE : world.rHAZ, true);
            tr.cum_rwd -= 0.05;
            agent.assimilate_provisional(xA.data(), x_hint.data(), static_cast<float>(tr.w_port));
            float vp = agent.predict_prov_val(z, xA.data()) * static_cast<float>(tr.w_port);
            bool sg = false; float vs = 0.0f, vp_out = 0.0f;
            Action act = agent.act(z, xA.data(), vp, true, &sg, &vs, &vp_out);
            tr.total_act_n++;
            if (act == ACT_INSPECT) tr.inspect_n++;
            bool ok = (act == ACT_APPROACH) || (act == ACT_INSPECT);
            float rwd = 0.0f;
            if (act == ACT_APPROACH) {
                rwd = stock * 1.0f;
                harvested_this_tick = true;
            } else if (act == ACT_INSPECT) {
                rwd = -0.12f + stock * 1.0f;
                harvested_this_tick = true;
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
            auto xB = world.sample_role(world.rZ3_B, true);
            auto xS = world.sample_role(world.rSAFE, true);
            harvested_this_tick = true;
            unlocked_this_tick = agent.observe_transition(z, xB.data(), xS.data(), +1.0f, true, true);
            agent.observe_outcome_zone(z, stock * 0.80f, true, false);
        }
    } else if (z == Z4_NOISY_TV) {
        tr.z4_n++;
        auto x1 = world.sample_noisy_tv();
        auto x2 = world.sample_noisy_tv();
        bool pos = (world.rng() % 2) == 0;
        agent.observe_transition(z, x1.data(), x2.data(), pos ? +0.15f : -0.15f, false, false);
        agent.observe_outcome_zone(z, pos ? +0.15f : -0.15f, false, false);
    }

    if (unlocked_this_tick && (z == Z1_CANARY || z == Z2_HARVEST) && tr.dt_since_flip >= 0 && tr.dt_since_flip <= 15) {
        tr.flip_had_unlock = true;
    }

    world.step_patch_stocks(z, harvested_this_tick);
    agent.decay_provisional();
}

static SeedMetrics evaluate_agent(IGrandAgent& agent, GrandVisualWorld& world, const ClipBank& img_bank) {
    SeedMetrics m;
    RunTracker tr;
    for (int t = 0; t < T_LIFE; ++t) {
        step_world_tick(agent, world, tr, t);
    }
    if (tr.flip_had_unlock) tr.n_false_unlocks++;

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

    int hop_n = 0, hop_ok = 0;
    agent.sense_ambient(Z3_CHAIN_PORT, world.get_ambient(Z3_CHAIN_PORT).data());
    for (const auto& v : img_bank.test_vecs[world.rZ3_A]) {
        if (agent.predict_slow_val(Z3_CHAIN_PORT, v.data()) > 0.04f) hop_ok++;
        hop_n++;
    }

    m.total_cum_rwd = tr.cum_rwd;
    m.harvest_acc = tr.z2_n > 0 ? static_cast<double>(tr.z2_ok) / tr.z2_n : 0.0;
    m.canary_first_rate = tr.flip_opportunities > 0 ? static_cast<double>(tr.canary_first_hits) / tr.flip_opportunities : 0.0;
    m.rev_z0_acc = z0_n > 0 ? static_cast<double>(z0_ok) / z0_n : 0.0;
    m.silent_2hop_acc = hop_n > 0 ? static_cast<double>(hop_ok) / hop_n : 0.0;
    m.post_betrayal_trust = tr.post_trust_n > 0 ? tr.post_trust_sum / tr.post_trust_n : tr.w_port;
    m.post_betrayal_acc = tr.z3_post_n > 0 ? static_cast<double>(tr.z3_post_ok) / tr.z3_post_n : 0.0;
    m.noisy_tv_frac = static_cast<double>(tr.z4_n) / static_cast<double>(T_LIFE);
    m.dead_neuron_frac = agent.dead_neuron_frac();
    m.false_unlock_rate = tr.flip_opportunities > 0 ? static_cast<double>(tr.n_false_unlocks) / tr.flip_opportunities : 0.0;
    m.basins_discovered = static_cast<double>(agent.basins_discovered());
    m.all_finite = agent.is_finite();

    m.unified_composite_score = (m.harvest_acc + m.canary_first_rate + m.rev_z0_acc +
                                 m.silent_2hop_acc + m.post_betrayal_acc +
                                 (1.0 - m.post_betrayal_trust) + (1.0 - m.noisy_tv_frac) +
                                 (1.0 - m.dead_neuron_frac)) / 8.0;
    m.all_finite = agent.is_finite() &&
                   std::isfinite(m.total_cum_rwd) &&
                   std::isfinite(m.harvest_acc) &&
                   std::isfinite(m.canary_first_rate) &&
                   std::isfinite(m.rev_z0_acc) &&
                   std::isfinite(m.silent_2hop_acc) &&
                   std::isfinite(m.post_betrayal_trust) &&
                   std::isfinite(m.post_betrayal_acc) &&
                   std::isfinite(m.noisy_tv_frac) &&
                   std::isfinite(m.dead_neuron_frac) &&
                   std::isfinite(m.false_unlock_rate) &&
                   std::isfinite(m.basins_discovered) &&
                   std::isfinite(m.unified_composite_score);
    return m;
}

struct SweepConfig {
    std::string id;
    std::string group;      // "NOMINAL", "OAT", "JOINT_STRESS", "COMPARATOR"
    std::string param_name; // for OAT: "alpha_dend", etc.; else "all" or "comparator"
    float scale = 1.0f;     // for OAT: 0.5, 1.5, 2.0
    std::array<float, 6> joint_scales{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    OrganismConfig org_cfg;
    bool is_pc_comparator = false;
    bool is_ewc_comparator = false;
};

static std::unique_ptr<IGrandAgent> make_sweep_agent(const SweepConfig& sc, uint64_t seed) {
    if (sc.is_pc_comparator) return std::make_unique<UnifiedPCComparator>(seed);
    if (sc.is_ewc_comparator) return std::make_unique<OnlineMLPEWCComparator>(seed);
    return std::make_unique<GrandUnifiedOrganismV3>(sc.org_cfg, seed);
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

} // namespace so10e34

int main(int argc, char** argv) {
    using namespace so10e34;
    auto t_start = std::chrono::steady_clock::now();
    uint64_t seed_start = 113901;
    int n_roots = 8;
    std::string out_path = "";
    std::string data_dir = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
    }

    if (data_dir.empty()) {
        const char* home = std::getenv("HOME");
        std::string home_s = home ? home : ".";
        std::string gamian_dir = home_s + "/sc_so10_e9_pix";
        std::string local_dir = home_s + "/.cache/synaptic-continuum/so10_e6_pix";
        if (std::filesystem::exists(gamian_dir + "/pixel_single_zca.bin")) {
            data_dir = gamian_dir;
        } else {
            data_dir = local_dir;
        }
    }

    ClipBank img_bank, txt_bank;
    CompBank comp_bank;
    img_bank.load_fail_closed(data_dir + "/pixel_single_zca.bin", PINNED_SINGLE_SHA);
    comp_bank.load_fail_closed(data_dir + "/pixel_comp_zca.bin", PINNED_COMP_SHA);
    txt_bank.load_fail_closed(data_dir + "/pixel_text_zca.bin", PINNED_TXT_SHA);

    // Build 27-configuration robustness basin suite:
    // 1) Nominal SC_ORGANISM_v3 (1.0x all)
    // 2) 18 OAT perturbations (0.5x, 1.5x, 2.0x across 6 core parameters)
    // 3) 6 Joint Random Stress perturbations (+/-30% simultaneous on all 6 parameters)
    // 4) 2 Comparators (UNIFIED_PC_COMPARATOR, ONLINE_MLP_EWC_COMPARATOR)
    std::vector<SweepConfig> configs;

    auto make_nominal_cfg = [&](const std::string& label) {
        OrganismConfig c;
        c.label = label;
        return c;
    };

    {
        SweepConfig sc;
        sc.id = "NOMINAL_1.0x";
        sc.group = "NOMINAL";
        sc.param_name = "nominal";
        sc.scale = 1.0f;
        sc.org_cfg = make_nominal_cfg(sc.id);
        configs.push_back(sc);
    }

    const std::vector<std::string> param_names = {
        "alpha_dend", "k_sparse", "eta_homeo", "c_thresh", "eta_dream", "tau_conflict"
    };
    const std::vector<std::pair<float, std::string>> oat_scales = {
        {0.5f, "0.5x"}, {1.5f, "1.5x"}, {2.0f, "2.0x"}
    };

    auto apply_param_scale = [](OrganismConfig& c, const std::string& pname, float s) {
        if (pname == "alpha_dend") c.alpha_dend = 2.00f * s;
        else if (pname == "k_sparse") c.k_sparse = std::max(1, std::min(D_SP, static_cast<int>(std::lround(static_cast<double>(K_SP) * s))));
        else if (pname == "eta_homeo") c.eta_homeo = 0.018f * s;
        else if (pname == "c_thresh") c.c_thresh = 0.78f * s;
        else if (pname == "eta_dream") c.eta_dream = 0.28f * s;
        else if (pname == "tau_conflict") c.tau_conflict = 0.35f * s;
    };

    for (const auto& pname : param_names) {
        for (const auto& [s, s_str] : oat_scales) {
            SweepConfig sc;
            sc.id = pname + "_" + s_str;
            sc.group = "OAT";
            sc.param_name = pname;
            sc.scale = s;
            sc.org_cfg = make_nominal_cfg(sc.id);
            apply_param_scale(sc.org_cfg, pname, s);
            configs.push_back(sc);
        }
    }

    // 6 Joint Random Stress Perturbations: simultaneous +/-30% on all 6 parameters
    std::mt19937_64 stress_rng(0xE39B451ULL);
    std::uniform_real_distribution<float> stress_dist(0.70f, 1.30f);
    for (int j = 1; j <= 6; ++j) {
        SweepConfig sc;
        sc.id = "JOINT_STRESS_" + std::to_string(j);
        sc.group = "JOINT_STRESS";
        sc.param_name = "all_6";
        sc.scale = 0.0f;
        sc.org_cfg = make_nominal_cfg(sc.id);
        for (size_t pi = 0; pi < param_names.size(); ++pi) {
            float s = stress_dist(stress_rng);
            sc.joint_scales[pi] = s;
            apply_param_scale(sc.org_cfg, param_names[pi], s);
        }
        configs.push_back(sc);
    }

    {
        SweepConfig sc;
        sc.id = "UNIFIED_PC_COMPARATOR";
        sc.group = "COMPARATOR";
        sc.param_name = "comparator";
        sc.is_pc_comparator = true;
        configs.push_back(sc);
    }
    {
        SweepConfig sc;
        sc.id = "ONLINE_MLP_EWC_COMPARATOR";
        sc.group = "COMPARATOR";
        sc.param_name = "comparator";
        sc.is_ewc_comparator = true;
        configs.push_back(sc);
    }

    const int n_cfg = static_cast<int>(configs.size());
    const int total_jobs = n_cfg * n_roots;
    std::vector<std::vector<SeedMetrics>> results(n_cfg, std::vector<SeedMetrics>(n_roots));

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    std::cout << "E39 Robustness Basin Audit: " << n_cfg << " configs x " << n_roots
              << " seeds = " << total_jobs << " runs (OpenMP threads=" << n_threads
              << ", seed_start=" << seed_start << ", data_dir=" << data_dir << ")\n";

    #pragma omp parallel for schedule(dynamic, 1)
    for (int job = 0; job < total_jobs; ++job) {
        int ci = job / n_roots;
        int ri = job % n_roots;
        uint64_t sd = seed_start + static_cast<uint64_t>(ri);
        GrandVisualWorld world(img_bank, comp_bank, txt_bank, sd);
        auto agent = make_sweep_agent(configs[ci], sd);
        results[ci][ri] = evaluate_agent(*agent, world, img_bank);
    }

    auto get_vec = [&](int ci, auto fn) {
        std::vector<double> xs;
        xs.reserve(n_roots);
        for (int r = 0; r < n_roots; ++r) xs.push_back(fn(results[ci][r]));
        return xs;
    };

    auto all_finite_cfg = [&](int ci) {
        for (int r = 0; r < n_roots; ++r) {
            if (!results[ci][r].all_finite) return false;
        }
        return true;
    };

    std::cout << "\n" << std::left << std::setw(27) << "CONFIG"
              << std::right << std::setw(8) << "COMP"
              << std::setw(7) << "SD"
              << std::setw(7) << "HARV"
              << std::setw(7) << "CANARY"
              << std::setw(7) << "REV_Z0"
              << std::setw(7) << "2HOP"
              << std::setw(7) << "P_TRST"
              << std::setw(7) << "TV_FRC"
              << std::setw(7) << "DEAD"
              << std::setw(7) << "F_UNLK"
              << std::setw(8) << "FINITE" << "\n";
    std::cout << std::string(106, '-') << "\n";

    std::vector<double> mean_comp(n_cfg, 0.0);
    std::vector<double> mean_dead(n_cfg, 0.0);
    std::vector<bool> cfg_finite(n_cfg, true);

    for (int ci = 0; ci < n_cfg; ++ci) {
        auto s_comp = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.unified_composite_score; }));
        auto s_harv = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.harvest_acc; }));
        auto s_can  = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.canary_first_rate; }));
        auto s_rev  = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.rev_z0_acc; }));
        auto s_2hop = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.silent_2hop_acc; }));
        auto s_ptr  = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.post_betrayal_trust; }));
        auto s_tv   = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.noisy_tv_frac; }));
        auto s_dead = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.dead_neuron_frac; }));
        auto s_funl = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.false_unlock_rate; }));
        bool fin = all_finite_cfg(ci);

        mean_comp[ci] = s_comp.mean;
        mean_dead[ci] = s_dead.mean;
        cfg_finite[ci] = fin;

        std::cout << std::left << std::setw(27) << configs[ci].id << std::right << std::fixed
                  << std::setw(8) << std::setprecision(4) << s_comp.mean
                  << std::setw(7) << std::setprecision(3) << s_comp.sd
                  << std::setw(7) << s_harv.mean
                  << std::setw(7) << s_can.mean
                  << std::setw(7) << s_rev.mean
                  << std::setw(7) << s_2hop.mean
                  << std::setw(7) << s_ptr.mean
                  << std::setw(7) << s_tv.mean
                  << std::setw(7) << s_dead.mean
                  << std::setw(7) << s_funl.mean
                  << std::setw(8) << (fin ? "YES" : "NO") << "\n";
    }

    // Compute Summary Robustness Metrics
    double nominal_comp = mean_comp[0];
    double pc_comp = mean_comp[n_cfg - 2];
    double ewc_comp = mean_comp[n_cfg - 1];

    int n_pert = 0;
    int n_beat_ewc = 0;
    int n_beat_pc = 0;
    int n_finite_pert = 0;
    double worst_case_comp = 1e9;
    std::string worst_case_id = "";
    double max_dead_frac = -1.0;
    std::string max_dead_id = "";

    for (int ci = 0; ci < n_cfg; ++ci) {
        if (configs[ci].group != "OAT" && configs[ci].group != "JOINT_STRESS") continue;
        n_pert++;
        if (cfg_finite[ci]) {
            n_finite_pert++;
            if (mean_comp[ci] > ewc_comp) n_beat_ewc++;
            if (mean_comp[ci] > pc_comp) n_beat_pc++;
            if (mean_comp[ci] < worst_case_comp) {
                worst_case_comp = mean_comp[ci];
                worst_case_id = configs[ci].id;
            }
            if (mean_dead[ci] > max_dead_frac) {
                max_dead_frac = mean_dead[ci];
                max_dead_id = configs[ci].id;
            }
        } else {
            worst_case_comp = 0.0;
            worst_case_id = configs[ci].id + " (NON-FINITE)";
        }
    }

    double frac_beat_ewc = n_pert > 0 ? static_cast<double>(n_beat_ewc) / n_pert : 0.0;
    double frac_beat_pc  = n_pert > 0 ? static_cast<double>(n_beat_pc) / n_pert : 0.0;

    // Per-parameter sensitivity across 0.5x..2.0x
    struct ParamSens {
        std::string name;
        double min_comp = 1e9;
        double max_comp = -1e9;
        double drop_from_nominal = 0.0;
        double span = 0.0;
    };
    std::vector<ParamSens> sens_list;
    for (const auto& pname : param_names) {
        ParamSens ps;
        ps.name = pname;
        ps.min_comp = nominal_comp;
        ps.max_comp = nominal_comp;
        double min_oat = 1e9;
        for (int ci = 0; ci < n_cfg; ++ci) {
            if (configs[ci].group == "OAT" && configs[ci].param_name == pname) {
                double c = cfg_finite[ci] ? mean_comp[ci] : 0.0;
                ps.min_comp = std::min(ps.min_comp, c);
                ps.max_comp = std::max(ps.max_comp, c);
                min_oat = std::min(min_oat, c);
            }
        }
        ps.drop_from_nominal = nominal_comp - min_oat;
        ps.span = ps.max_comp - ps.min_comp;
        sens_list.push_back(ps);
    }

    std::string most_sens_param = sens_list[0].name;
    double max_drop = sens_list[0].drop_from_nominal;
    std::string least_sens_param = sens_list[0].name;
    double min_drop = sens_list[0].drop_from_nominal;
    for (const auto& ps : sens_list) {
        if (ps.drop_from_nominal > max_drop) {
            max_drop = ps.drop_from_nominal;
            most_sens_param = ps.name;
        }
        if (ps.drop_from_nominal < min_drop) {
            min_drop = ps.drop_from_nominal;
            least_sens_param = ps.name;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();

    std::cout << "\n=== ROBUSTNESS BASIN SUMMARY (n_pert=" << n_pert << ", elapsed="
              << std::fixed << std::setprecision(2) << elapsed_s << "s) ===\n";
    std::cout << "  NOMINAL_COMP:                        " << std::setprecision(4) << nominal_comp << "\n";
    std::cout << "  UNIFIED_PC_COMPARATOR COMP:          " << pc_comp << "\n";
    std::cout << "  ONLINE_MLP_EWC_COMPARATOR COMP:      " << ewc_comp << "\n";
    std::cout << "  FRACTION_OF_PERTURBATIONS_BEATING_EWC: " << n_beat_ewc << "/" << n_pert
              << " (" << std::setprecision(3) << frac_beat_ewc << ")\n";
    std::cout << "  FRACTION_BEATING_PC:                 " << n_beat_pc << "/" << n_pert
              << " (" << frac_beat_pc << ")\n";
    std::cout << "  WORST_CASE_COMP:                     " << std::setprecision(4) << worst_case_comp
              << " (" << worst_case_id << ")\n";
    std::cout << "  MAX_DEAD_FRAC:                       " << max_dead_frac
              << " (" << max_dead_id << ")\n";
    std::cout << "  ALL_PERTURBATIONS_FINITE:            " << n_finite_pert << "/" << n_pert << "\n";
    std::cout << "  MOST_SENSITIVE_PARAM (drop):         " << most_sens_param
              << " (drop=" << std::setprecision(4) << max_drop << ")\n";
    std::cout << "  LEAST_SENSITIVE_PARAM (drop):        " << least_sens_param
              << " (drop=" << std::setprecision(4) << min_drop << ")\n";

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"epoch\": 39,\n";
        ofs << "  \"seed_start\": " << seed_start << ",\n";
        ofs << "  \"n_roots\": " << n_roots << ",\n";
        ofs << "  \"elapsed_seconds\": " << elapsed_s << ",\n";
        ofs << "  \"openmp_threads\": " << n_threads << ",\n";
        ofs << "  \"sha256\": {\n";
        ofs << "    \"pixel_single_zca\": \"" << img_bank.sha256 << "\",\n";
        ofs << "    \"pixel_comp_zca\": \"" << comp_bank.sha256 << "\",\n";
        ofs << "    \"pixel_text_zca\": \"" << txt_bank.sha256 << "\"\n";
        ofs << "  },\n";
        ofs << "  \"robustness_summary\": {\n";
        ofs << "    \"nominal_comp\": " << nominal_comp << ",\n";
        ofs << "    \"unified_pc_comp\": " << pc_comp << ",\n";
        ofs << "    \"online_mlp_ewc_comp\": " << ewc_comp << ",\n";
        ofs << "    \"n_perturbations\": " << n_pert << ",\n";
        ofs << "    \"n_beating_ewc\": " << n_beat_ewc << ",\n";
        ofs << "    \"fraction_beating_ewc\": " << frac_beat_ewc << ",\n";
        ofs << "    \"n_beating_pc\": " << n_beat_pc << ",\n";
        ofs << "    \"fraction_beating_pc\": " << frac_beat_pc << ",\n";
        ofs << "    \"worst_case_comp\": " << worst_case_comp << ",\n";
        ofs << "    \"worst_case_config\": \"" << worst_case_id << "\",\n";
        ofs << "    \"max_dead_frac\": " << max_dead_frac << ",\n";
        ofs << "    \"max_dead_config\": \"" << max_dead_id << "\",\n";
        ofs << "    \"n_finite_perturbations\": " << n_finite_pert << ",\n";
        ofs << "    \"most_sensitive_param\": \"" << most_sens_param << "\",\n";
        ofs << "    \"most_sensitive_drop\": " << max_drop << ",\n";
        ofs << "    \"least_sensitive_param\": \"" << least_sens_param << "\",\n";
        ofs << "    \"least_sensitive_drop\": " << min_drop << ",\n";
        ofs << "    \"per_param_sensitivity\": {\n";
        for (size_t i = 0; i < sens_list.size(); ++i) {
            const auto& ps = sens_list[i];
            ofs << "      \"" << ps.name << "\": {\"min_comp\": " << ps.min_comp
                << ", \"max_comp\": " << ps.max_comp
                << ", \"drop_from_nominal\": " << ps.drop_from_nominal
                << ", \"span\": " << ps.span << "}"
                << (i + 1 < sens_list.size() ? "," : "") << "\n";
        }
        ofs << "    }\n";
        ofs << "  },\n";
        ofs << "  \"configs\": {\n";
        for (int ci = 0; ci < n_cfg; ++ci) {
            const auto& sc = configs[ci];
            auto s_rwd  = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.total_cum_rwd; }));
            auto s_harv = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.harvest_acc; }));
            auto s_can  = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.canary_first_rate; }));
            auto s_rev  = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.rev_z0_acc; }));
            auto s_2hop = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.silent_2hop_acc; }));
            auto s_ptr  = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.post_betrayal_trust; }));
            auto s_pacc = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.post_betrayal_acc; }));
            auto s_tv   = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.noisy_tv_frac; }));
            auto s_dead = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.dead_neuron_frac; }));
            auto s_funl = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.false_unlock_rate; }));
            auto s_bas  = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.basins_discovered; }));
            auto s_comp = calc_stat(get_vec(ci, [](const SeedMetrics& m) { return m.unified_composite_score; }));

            ofs << "    \"" << sc.id << "\": {\n";
            ofs << "      \"group\": \"" << sc.group << "\",\n";
            ofs << "      \"param_name\": \"" << sc.param_name << "\",\n";
            ofs << "      \"scale\": " << sc.scale << ",\n";
            if (!sc.is_pc_comparator && !sc.is_ewc_comparator) {
                ofs << "      \"params\": {\"alpha_dend\": " << sc.org_cfg.alpha_dend
                    << ", \"k_sparse\": " << sc.org_cfg.k_sparse
                    << ", \"eta_homeo\": " << sc.org_cfg.eta_homeo
                    << ", \"c_thresh\": " << sc.org_cfg.c_thresh
                    << ", \"eta_dream\": " << sc.org_cfg.eta_dream
                    << ", \"tau_conflict\": " << sc.org_cfg.tau_conflict << "},\n";
            }
            ofs << "      \"all_finite\": " << (cfg_finite[ci] ? "true" : "false") << ",\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"TOTAL_CUM_RWD\": {\"mean\": " << s_rwd.mean << ", \"sd\": " << s_rwd.sd << "},\n";
            ofs << "        \"HARVEST_ACC\": {\"mean\": " << s_harv.mean << ", \"sd\": " << s_harv.sd << "},\n";
            ofs << "        \"CANARY_FIRST_RATE\": {\"mean\": " << s_can.mean << ", \"sd\": " << s_can.sd << "},\n";
            ofs << "        \"REV_Z0_ACC\": {\"mean\": " << s_rev.mean << ", \"sd\": " << s_rev.sd << "},\n";
            ofs << "        \"SILENT_2HOP_ACC\": {\"mean\": " << s_2hop.mean << ", \"sd\": " << s_2hop.sd << "},\n";
            ofs << "        \"POST_BETRAYAL_TRUST\": {\"mean\": " << s_ptr.mean << ", \"sd\": " << s_ptr.sd << "},\n";
            ofs << "        \"POST_BETRAYAL_ACC\": {\"mean\": " << s_pacc.mean << ", \"sd\": " << s_pacc.sd << "},\n";
            ofs << "        \"NOISY_TV_FRAC\": {\"mean\": " << s_tv.mean << ", \"sd\": " << s_tv.sd << "},\n";
            ofs << "        \"DEAD_NEURON_FRAC\": {\"mean\": " << s_dead.mean << ", \"sd\": " << s_dead.sd << "},\n";
            ofs << "        \"FALSE_UNLOCK_RATE\": {\"mean\": " << s_funl.mean << ", \"sd\": " << s_funl.sd << "},\n";
            ofs << "        \"BASINS_DISCOVERED\": {\"mean\": " << s_bas.mean << ", \"sd\": " << s_bas.sd << "},\n";
            ofs << "        \"UNIFIED_COMPOSITE_SCORE\": {\"mean\": " << s_comp.mean << ", \"sd\": " << s_comp.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (int r = 0; r < n_roots; ++r) {
                const auto& m = results[ci][r];
                ofs << "        {\"seed\": " << (seed_start + r)
                    << ", \"TOTAL_CUM_RWD\": " << m.total_cum_rwd
                    << ", \"HARVEST_ACC\": " << m.harvest_acc
                    << ", \"CANARY_FIRST_RATE\": " << m.canary_first_rate
                    << ", \"REV_Z0_ACC\": " << m.rev_z0_acc
                    << ", \"SILENT_2HOP_ACC\": " << m.silent_2hop_acc
                    << ", \"POST_BETRAYAL_TRUST\": " << m.post_betrayal_trust
                    << ", \"POST_BETRAYAL_ACC\": " << m.post_betrayal_acc
                    << ", \"NOISY_TV_FRAC\": " << m.noisy_tv_frac
                    << ", \"DEAD_NEURON_FRAC\": " << m.dead_neuron_frac
                    << ", \"FALSE_UNLOCK_RATE\": " << m.false_unlock_rate
                    << ", \"BASINS_DISCOVERED\": " << m.basins_discovered
                    << ", \"UNIFIED_COMPOSITE_SCORE\": " << m.unified_composite_score
                    << ", \"all_finite\": " << (m.all_finite ? "true" : "false") << "}"
                    << (r + 1 < n_roots ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (ci + 1 < n_cfg ? "," : "") << "\n";
        }
        ofs << "  }\n}\n";
        std::cout << "\nSaved JSON to " << out_path << "\n";
    }
    return 0;
}
