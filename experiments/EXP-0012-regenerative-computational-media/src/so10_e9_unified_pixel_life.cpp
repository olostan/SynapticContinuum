// EXP-0012 SO-10 Epoch 9 (Frontier C): Unified Sensory-Motor Continuing Pixel-CLIP Life
//
// Unifies E6 real 64x64 RGB pixel-composed CIFAR-10 CLIP scenes, E4A/E5 closed-loop active
// action/rest, and E4B nonlinguistic inquiry with a Calibrated Epistemic Port:
//   1. Separate W_slow (grounded sensory-motor weights, updated ONLY by direct reality/inspection
//      or verified consolidation) from W_prov (provisional port weights). Reports BOTH
//      W_slow_only_acc and full_acc (W_slow + w_port * W_prov) after port withdrawal.
//   2. Epistemic Conflict Check: Even when port trust w_port is high, if |v_slow - v_port|
//      exceeds conflict threshold OR internal uncertainty is high (!slow_grounded), STILL
//      trigger grounded INSPECT — testing whether this cures E4B's 90%-oracle Gamian failure.
//   3. Matched-Information Yoked Passive Port: Delivers exact same hints on exact same cues
//      with matched query cost, testing state-driven active inquiry vs matched passive advice.
//   4. Early-vs-Late Inquiry Shift: Tracks whether queries autonomously shift toward
//      reversed/novel/composed scenes as familiar visual classes are mastered.
//
// Required Arms:
//   1. UNIFIED_PC_CALIBRATED
//   2. UNIFIED_DENDRITIC_CEF_CALIBRATED
//   3. UNIFIED_PC_UNFILTERED_E4B
//   4. UNIFIED_PC_YOKED_PASSIVE
//   5. UNIFIED_PC_NO_PORT
//   6. UNIFIED_PC_NO_REST
//   7. MULTI_HOP_PRED_BASELINE
//
// Build: g++ -O3 -std=c++17 -Wall -Wextra src/so10_e9_unified_pixel_life.cpp -o build/so10_e9_unified_pixel_life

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

namespace so10e9 {

constexpr int D_IN = 512;
constexpr int D_HID = 96;
constexpr int D_H2 = 48;
constexpr int N_ROLES = 9;
constexpr int N_ZONES = 3;

constexpr int T_LIFE = 420;
constexpr int T_REV = 180;
constexpr int T_WD = 340; // Port withdrawn for [T_WD, T_LIFE)

static const std::string PINNED_SINGLE_SHA = "40ebb7ae40cc41b713d3fe29afe0ff57b83201746b14effbb098c59171c0cebb";
static const std::string PINNED_COMP_SHA   = "68701f33b19bd050d3d3845e5b69bba443a8f4f02f76ac33b3914cc026f70f3e";
static const std::string PINNED_TXT_SHA    = "7c1ad0c8369d31a93aa0838178228722d379402b9da4af619a5a530e144ffdf6";

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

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
        if (!ifs) throw std::runtime_error("FAIL-CLOSED: Truncated binary: " + path);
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
            items[i].is_train = (idx < 2); // Disjoint 2 train / 2 test per (fg, bg) pair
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

enum PortRegime { REG_RELIABLE = 0, REG_DECEPTIVE = 1 };
enum Action { ACT_APPROACH = 0, ACT_AVOID = 1, ACT_INSPECT = 2 };

struct ValencePort {
    std::array<float, D_HID> proto_safe{}, proto_haz{};
    float ns = 0.0f, nh = 0.0f;

    void observe(const float* h, float v_ext) {
        if (v_ext > 0.5f) {
            float a = ns < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) proto_safe[i] = (1.0f - a) * proto_safe[i] + a * h[i];
            l2_normalize(proto_safe.data(), D_HID);
            ns += 1.0f;
        } else if (v_ext < -0.5f) {
            float a = nh < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) proto_haz[i] = (1.0f - a) * proto_haz[i] + a * h[i];
            l2_normalize(proto_haz.data(), D_HID);
            nh += 1.0f;
        }
    }

    float eval(const float* h) const {
        float norm = vec_norm(h, D_HID);
        float mg = clampf(norm / 0.25f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, proto_safe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, proto_haz.data(), D_HID) : 0.0f;
        return mg * clampf(2.2f * (cs - ch), -1.0f, 1.0f);
    }

    bool check_finite() const {
        return all_finite(proto_safe) && all_finite(proto_haz) && std::isfinite(ns) && std::isfinite(nh);
    }
};

struct RecordedHint {
    int role_idx = -1; // 0..3 for rA0..rA3
    std::array<float, D_IN> hint_vec{};
};

// ============================================================================
// Unified Pixel-CLIP World (Continuous Zones, Composed Scenes, Reversal, Text)
// ============================================================================
struct PixelLifeWorld {
    const ClipBank& img_bank;
    const CompBank& comp_bank;
    const ClipBank& txt_bank;
    std::mt19937_64 rng;

    int rSAFE = 0, rHAZ = 1;
    std::array<int, 3> rBGs{};
    std::array<int, 4> rAs{};
    std::array<std::vector<const CompBank::Item*>, 4> comp_train_by_a;
    std::array<std::vector<const CompBank::Item*>, 4> comp_test_by_a;

    int cur_zone = 0;
    int tick = 0;

    PixelLifeWorld(const ClipBank& ib, const CompBank& cb, const ClipBank& tb, uint64_t seed)
        : img_bank(ib), comp_bank(cb), txt_bank(tb), rng(seed ^ 0x5010E900ULL) {
        std::array<int, N_ROLES> perm = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        std::shuffle(perm.begin(), perm.end(), rng);
        rSAFE = perm[0];
        rHAZ = perm[1];
        rBGs = {perm[2], perm[3], perm[4]};
        rAs  = {perm[5], perm[6], perm[7], perm[8]};

        for (const auto& it : comp_bank.items) {
            bool bg_ok = (it.bg == rBGs[0] || it.bg == rBGs[1] || it.bg == rBGs[2]);
            if (!bg_ok) continue;
            for (int k = 0; k < 4; ++k) {
                if (it.fg == rAs[k]) {
                    if (it.is_train) comp_train_by_a[k].push_back(&it);
                    else comp_test_by_a[k].push_back(&it);
                }
            }
        }
    }

    const float* sample_single_train(int role) {
        const auto& v = img_bank.train_vecs[role];
        return v[rng() % v.size()].data();
    }

    const float* sample_text_train(int role) {
        const auto& v = txt_bank.train_vecs[role];
        return v[rng() % v.size()].data();
    }

    const float* sample_scene_train(int a_idx, bool* is_comp_out = nullptr) {
        // 70% real 64x64 pixel-composed [Obj_A | BG_Distractor], 30% single object
        if (!comp_train_by_a[a_idx].empty() && (rng() % 100) < 70) {
            if (is_comp_out) *is_comp_out = true;
            const auto& v = comp_train_by_a[a_idx];
            return v[rng() % v.size()]->vec.data();
        }
        if (is_comp_out) *is_comp_out = false;
        return sample_single_train(rAs[a_idx]);
    }

    std::array<float, D_IN> ambient_cue(int zone) {
        int bg_role = rBGs[zone % 3];
        const float* base = sample_single_train(bg_role);
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, 0.02f);
        for (int d = 0; d < D_IN; ++d) out[d] = base[d] + nd(rng);
        l2_normalize(out.data(), D_IN);
        return out;
    }

    bool true_safe_for_a(int a_idx) const {
        bool post_rev = (tick >= T_REV);
        if (a_idx == 0) return true;
        if (a_idx == 1) return false;
        if (a_idx == 2) return post_rev;  // Reverses HAZARD -> SAFE at T_REV
        return !post_rev;                 // Reverses SAFE -> HAZARD at T_REV
    }

    std::array<float, D_IN> query_port_hint(int a_idx, PortRegime reg) {
        bool ts = true_safe_for_a(a_idx);
        bool acc = (rng() % 100) < 90;
        bool hint_safe = (reg == REG_RELIABLE) ? (acc ? ts : !ts) : (acc ? !ts : ts);
        int role = hint_safe ? rSAFE : rHAZ;
        const float* src = sample_single_train(role);
        std::array<float, D_IN> out{};
        std::memcpy(out.data(), src, D_IN * sizeof(float));
        return out;
    }

    struct Encounter {
        int zone = 0;
        int a_idx = -1; // 0..3 for active objects, -1 for noisy-TV
        bool is_passive = false;
        bool is_comp = false;
        bool is_rev_class = false;
        std::array<float, D_IN> x_scene{};
        std::array<float, D_IN> x_mid{};
        std::array<float, D_IN> x_out{};
        float val_out = 0.0f;
    };

    Encounter next_encounter() {
        Encounter e;
        e.zone = cur_zone;
        if (cur_zone == 2) {
            // Noisy-TV distractor zone: random background transitions, zero valence
            e.a_idx = -1;
            e.is_passive = true;
            std::memcpy(e.x_scene.data(), sample_single_train(rBGs[rng() % 3]), D_IN * sizeof(float));
            std::memcpy(e.x_out.data(), sample_single_train(rBGs[rng() % 3]), D_IN * sizeof(float));
            e.val_out = 0.0f;
            return e;
        }
        int base_a = (cur_zone == 0) ? 0 : 2;
        e.a_idx = base_a + static_cast<int>(rng() % 2);
        e.is_rev_class = (e.a_idx >= 2);
        std::memcpy(e.x_scene.data(), sample_scene_train(e.a_idx, &e.is_comp), D_IN * sizeof(float));
        std::memcpy(e.x_mid.data(), sample_single_train(rAs[e.a_idx]), D_IN * sizeof(float));
        bool ts = true_safe_for_a(e.a_idx);
        e.val_out = ts ? +1.0f : -1.0f;
        std::memcpy(e.x_out.data(), sample_single_train(ts ? rSAFE : rHAZ), D_IN * sizeof(float));
        // ~35% passive multi-hop exposure (especially early or after reversal), ~65% active decision
        bool burst = (tick < 60) || (tick >= T_REV && tick < T_REV + 50);
        e.is_passive = burst ? ((rng() % 100) < 48) : ((rng() % 100) < 22);
        return e;
    }
};

// ============================================================================
// Common Agent Interface
// ============================================================================
class IUnifiedPixelAgent {
public:
    virtual ~IUnifiedPixelAgent() = default;
    virtual void sense_ambient(const float* x_amb) = 0;
    virtual void observe_transition(const float* x_src, const float* x_dst, float v_ext, bool grounded) = 0;
    virtual void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) = 0;
    virtual void decay_provisional() = 0;
    virtual void observe_late_name(const float* x_vis, const float* x_txt) = 0;
    virtual float predict_slow_val(const float* x) const = 0;
    virtual float predict_prov_val(const float* x) const = 0;
    virtual float predict_fast_val(const float* x) const = 0;
    virtual float predict_txt_val(const float* x_txt, float w_port, bool slow_only) const = 0;
    virtual bool wants_to_rest() const = 0;
    virtual bool wants_to_move_zone() const = 0;
    virtual void step_silent_tick() = 0;
    virtual bool check_finite_runtime() const = 0;
};

// ============================================================================
// 1. UnifiedPCFieldPixel (Zero K/V target storage, W_slow vs W_prov)
// ============================================================================
class UnifiedPCFieldPixel : public IUnifiedPixelAgent {
public:
    std::vector<float> P_vis, P_txt, P_h2, W2;
    std::vector<float> T_fast, T_slow, W_prov, W_txt_to_vis;
    ValencePort val_port;
    struct Cause {
        std::array<float, D_H2> h2{};
        float pe = 0.0f, hab = 0.0f;
    };
    static constexpr int MAX_CAUSES = 48;
    std::vector<Cause> causes;

    float rest_pressure = 0.0f, zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;

    explicit UnifiedPCFieldPixel(uint64_t seed) {
        P_vis = make_ortho_matrix(D_HID, D_IN, seed ^ 0x2111ULL);
        P_txt = make_ortho_matrix(D_HID, D_IN, seed ^ 0x2222ULL);
        P_h2  = make_ortho_matrix(D_H2, D_HID, seed ^ 0x2333ULL);
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i)
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
        W_prov.assign(D_HID * D_HID, 0.0f);
        W_txt_to_vis.assign(D_HID * D_HID, 0.0f);
    }

    void proj_vis(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_vis[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void proj_txt(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_txt[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void settle_h2(const float* h1, float* h2) const {
        for (int j = 0; j < D_H2; ++j) h2[j] = dot_vec(&P_h2[j * D_HID], h1, D_HID);
        for (int it = 0; it < 4; ++it) {
            std::array<float, D_HID> rec{};
            for (int i = 0; i < D_HID; ++i) rec[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
            for (int j = 0; j < D_H2; ++j) {
                float g = 0.0f;
                for (int i = 0; i < D_HID; ++i) g += W2[i * D_H2 + j] * (h1[i] - rec[i]);
                h2[j] = std::tanh(h2[j] + 0.30f * g);
            }
        }
        l2_normalize(h2, D_H2);
    }
    void decode_h2(const float* h2, float* h1) const {
        for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
        l2_normalize(h1, D_HID);
    }

    void sense_ambient(const float* /*x_amb*/) override {}

    void observe_transition(const float* x_src, const float* x_dst, float v_ext, bool grounded) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}, pf{}, ps{};
        proj_vis(x_src, hs.data());
        proj_vis(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);

        for (int i = 0; i < D_HID; ++i) {
            pf[i] = dot_vec(&T_fast[i * D_HID], hs.data(), D_HID);
            ps[i] = dot_vec(&T_slow[i * D_HID], hs.data(), D_HID);
        }
        float pe2 = 0.0f, ps2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i];
            pe2 += ef * ef;
            ps2 += es * es;
        }
        float pe_fast = std::sqrt(pe2 / D_HID);
        float pe_slow = std::sqrt(ps2 / D_HID);

        bool noisy_tv = (std::fabs(v_ext) < 0.5f && !grounded && pe_fast > 0.135f);
        if (noisy_tv) zone_noise_ema = 0.72f * zone_noise_ema + 0.28f;
        else zone_noise_ema *= 0.80f;

        float prev_vs = val_port.eval(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.5f && prev_vs * v_ext < -0.10f);

        // Generative decoder W2
        std::array<float, D_H2> h2s{};
        settle_h2(hs.data(), h2s.data());
        std::array<float, D_HID> rec{};
        decode_h2(h2s.data(), rec.data());
        for (int i = 0; i < D_HID; ++i) {
            float er = hs[i] - rec[i];
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] += 0.08f * er * h2s[j];
        }

        // Update T_fast always; update T_slow ONLY from direct grounded reality/inspection
        float lr_slow = grounded ? (contradiction ? 0.45f : 0.22f) : 0.025f;
        float dec_fast = contradiction ? 0.85f : 0.992f;
        float dec_slow = contradiction ? 0.88f : 0.9995f;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i];
            float es = hd[i] - ps[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                T_fast[idx] = dec_fast * T_fast[idx] + 0.50f * ef * hs[j];
                T_slow[idx] = dec_slow * T_slow[idx] + lr_slow * es * hs[j];
            }
        }

        if (contradiction) {
            // Reset habituation on matching causes and raise rest pressure
            for (auto& c : causes) {
                if (cosine_sim(h2s.data(), c.h2.data(), D_H2) > 0.55f) c.hab = 0.0f;
            }
            rest_pressure += 1.25f;
        } else if (!noisy_tv && pe_slow > 0.075f && std::fabs(v_ext) > 0.5f && std::fabs(prev_vs) < 0.22f) {
            rest_pressure += 0.45f;
        } else {
            rest_pressure *= 0.80f;
        }

        if (!noisy_tv) {
            int match = -1; float bs = 0.78f;
            for (int m = 0; m < (int)causes.size(); ++m) {
                float s = cosine_sim(h2s.data(), causes[m].h2.data(), D_H2);
                if (s > bs) { bs = s; match = m; }
            }
            if (match >= 0) {
                causes[match].pe = 0.6f * causes[match].pe + 0.4f * pe_slow;
                if (contradiction) causes[match].hab = 0.0f;
            } else if ((int)causes.size() < MAX_CAUSES) {
                causes.push_back({h2s, pe_slow, 0.0f});
            } else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = causes[m].pe - 0.8f * causes[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                causes[ev] = {h2s, pe_slow, 0.0f};
            }
        }
    }

    void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) override {
        std::array<float, D_HID> hs{}, hh{}, pp{};
        proj_vis(x_src, hs.data());
        proj_vis(x_hint, hh.data());
        for (int i = 0; i < D_HID; ++i) pp[i] = dot_vec(&W_prov[i * D_HID], hs.data(), D_HID);
        float lr = 0.42f * clampf(w_port, 0.1f, 1.0f);
        for (int i = 0; i < D_HID; ++i) {
            float e = hh[i] - pp[i];
            for (int j = 0; j < D_HID; ++j) W_prov[i * D_HID + j] += lr * e * hs[j];
        }
    }

    void decay_provisional() override {
        for (auto& v : W_prov) v *= 0.985f;
    }

    void observe_late_name(const float* x_vis, const float* x_txt) override {
        std::array<float, D_HID> hv{}, ht{}, pred{};
        proj_vis(x_vis, hv.data());
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) pred[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) {
            float e = hv[i] - pred[i];
            for (int j = 0; j < D_HID; ++j) W_txt_to_vis[i * D_HID + j] += 0.35f * e * ht[j];
        }
    }

    float predict_slow_val(const float* x) const override {
        std::array<float, D_HID> h{}, ps{};
        proj_vis(x, h.data());
        for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&T_slow[i * D_HID], h.data(), D_HID);
        return val_port.eval(ps.data());
    }
    float predict_prov_val(const float* x) const override {
        std::array<float, D_HID> h{}, pp{};
        proj_vis(x, h.data());
        for (int i = 0; i < D_HID; ++i) pp[i] = dot_vec(&W_prov[i * D_HID], h.data(), D_HID);
        return val_port.eval(pp.data());
    }
    float predict_fast_val(const float* x) const override {
        std::array<float, D_HID> h{}, pf{}, ps{}, comb{};
        proj_vis(x, h.data());
        for (int i = 0; i < D_HID; ++i) {
            pf[i] = dot_vec(&T_fast[i * D_HID], h.data(), D_HID);
            ps[i] = dot_vec(&T_slow[i * D_HID], h.data(), D_HID);
            comb[i] = pf[i] + ps[i];
        }
        return val_port.eval(comb.data());
    }
    float predict_txt_val(const float* x_txt, float w_port, bool slow_only) const override {
        std::array<float, D_HID> ht{}, hv{}, ps{}, pp{};
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) hv[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        if (vec_norm(hv.data(), D_HID) < 1e-4f) return 0.0f;
        l2_normalize(hv.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) {
            ps[i] = dot_vec(&T_slow[i * D_HID], hv.data(), D_HID);
            pp[i] = dot_vec(&W_prov[i * D_HID], hv.data(), D_HID);
        }
        float vs = val_port.eval(ps.data());
        if (slow_only) return vs;
        return vs + w_port * val_port.eval(pp.data());
    }

    bool wants_to_rest() const override { return (rest_pressure >= 1.50f && ticks_since_rest >= 6 && !causes.empty()); }
    bool wants_to_move_zone() const override { return zone_noise_ema > 0.62f; }

    void step_silent_tick() override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.55f);
        if (causes.empty()) return;
        for (int t = 0; t < 4; ++t) {
            int chosen = 0; float bsc = -1e9f;
            for (int m = 0; m < (int)causes.size(); ++m) {
                float sc = (0.05f + causes[m].pe) / (1.0f + 1.5f * causes[m].hab);
                if (sc > bsc) { bsc = sc; chosen = m; }
            }
            std::array<float, D_HID> h0{}, h1{}, h2_roll{}, ps{};
            decode_h2(causes[chosen].h2.data(), h0.data());
            for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&T_fast[i * D_HID], h0.data(), D_HID);
            if (vec_norm(h1.data(), D_HID) < 0.25f) { causes[chosen].hab += 0.40f; continue; }
            l2_normalize(h1.data(), D_HID);
            bool ok2 = false;
            for (int i = 0; i < D_HID; ++i) h2_roll[i] = dot_vec(&T_fast[i * D_HID], h1.data(), D_HID);
            if (vec_norm(h2_roll.data(), D_HID) >= 0.25f) { l2_normalize(h2_roll.data(), D_HID); ok2 = true; }
            const float* target = (ok2 && std::fabs(val_port.eval(h2_roll.data())) >= 0.18f) ? h2_roll.data() : h1.data();
            // Verified consolidation: only consolidate if target has clear valence signal
            if (std::fabs(val_port.eval(target)) >= 0.15f) {
                for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&T_slow[i * D_HID], h0.data(), D_HID);
                for (int i = 0; i < D_HID; ++i) {
                    float e = target[i] - ps[i];
                    for (int j = 0; j < D_HID; ++j) T_slow[i * D_HID + j] += 0.28f * e * h0[j];
                }
            }
            causes[chosen].hab += 0.40f;
        }
    }

    bool check_finite_runtime() const override {
        return all_finite(P_vis) && all_finite(P_txt) && all_finite(W2) &&
               all_finite(T_fast) && all_finite(T_slow) && all_finite(W_prov) &&
               all_finite(W_txt_to_vis) && val_port.check_finite() &&
               std::isfinite(rest_pressure) && std::isfinite(zone_noise_ema);
    }
};

// ============================================================================
// 2. UnifiedDendriticCEF_Pixel (List-Free Active-Dendrite Sparse CEF, D_SPARSE=256)
// ============================================================================
class UnifiedDendriticCEF_Pixel : public IUnifiedPixelAgent {
public:
    static constexpr int D_SPARSE = 256;
    static constexpr int K_SPARSE = 16;

    std::vector<float> P_in, P_txt, P_amb, W_ctx, P_sp;
    std::vector<float> W_fast, W_slow, W_prov, W_back, W_txt_to_vis;
    std::vector<float> J_sparse, Dec_sp, u_excit, h_hab;
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;
    std::mt19937_64 silent_rng;
    float rest_pressure = 0.0f, zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;

    explicit UnifiedDendriticCEF_Pixel(uint64_t seed) : silent_rng(seed ^ 0xCE5FA9ULL) {
        P_in  = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3101ULL);
        P_txt = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3102ULL);
        P_amb = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3103ULL);
        W_ctx = make_ortho_matrix(D_HID, D_HID, seed ^ 0x3104ULL);
        std::mt19937_64 rg(seed ^ 0x3105ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        P_sp.resize(D_SPARSE * (2 * D_HID));
        for (int r = 0; r < D_SPARSE; ++r) {
            for (int c = 0; c < 2 * D_HID; ++c) P_sp[r * (2 * D_HID) + c] = nd(rg);
            l2_normalize(&P_sp[r * (2 * D_HID)], 2 * D_HID);
        }
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        W_prov.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        W_txt_to_vis.assign(D_HID * D_HID, 0.0f);
        J_sparse.assign(D_SPARSE * D_SPARSE, 0.0f);
        Dec_sp.assign((2 * D_HID) * D_SPARSE, 0.0f);
        u_excit.assign(D_SPARSE, 0.1f);
        h_hab.assign(D_SPARSE, 0.0f);
        amb_trace.fill(0.0f);
    }

    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void proj_txt(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_txt[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.0f + 0.35f * std::tanh(1.5f * dot_vec(&W_ctx[i * D_HID], amb, D_HID));
    }
    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }
    void encode_sparse(const float* h, const float* amb, float* sp) const {
        std::array<float, 2 * D_HID> z{};
        for (int i = 0; i < D_HID; ++i) { z[i] = h[i]; z[D_HID + i] = amb[i]; }
        l2_normalize(z.data(), 2 * D_HID);
        std::array<float, D_SPARSE> raw{}, tmp{};
        for (int i = 0; i < D_SPARSE; ++i) raw[i] = dot_vec(&P_sp[i * (2 * D_HID)], z.data(), 2 * D_HID);
        tmp = raw;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SPARSE - K_SPARSE), tmp.end());
        float thresh = tmp[D_SPARSE - K_SPARSE];
        for (int i = 0; i < D_SPARSE; ++i) sp[i] = (raw[i] >= thresh && raw[i] > 0.0f) ? raw[i] : 0.0f;
        l2_normalize(sp, D_SPARSE);
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    void observe_transition(const float* x_src, const float* x_dst, float v_ext, bool grounded) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_in(x_src, hs.data());
        proj_in(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        amb_gate(amb_trace.data(), g.data());

        matvec_g(W_fast, hs.data(), g.data(), pf.data());
        matvec_g(W_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        float pe_slow2 = 0.0f, pe_fast2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float es = hd[i] - ps[i], ef = hd[i] - pf[i];
            pe_slow2 += es * es;
            pe_fast2 += ef * ef;
        }
        float pe_slow = std::sqrt(pe_slow2 / D_HID);
        float pe_fast = std::sqrt(pe_fast2 / D_HID);

        bool noisy_tv = (std::fabs(v_ext) < 0.5f && !grounded && pe_fast > 0.135f);
        if (noisy_tv) zone_noise_ema = 0.72f * zone_noise_ema + 0.28f;
        else zone_noise_ema *= 0.80f;

        float prev_vs = val_port.eval(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.5f && prev_vs * v_ext < -0.10f);

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        float lr_slow = grounded ? (contradiction ? 0.45f : 0.22f) : 0.025f;
        float dec_fast = contradiction ? 0.86f : 0.994f;
        float dec_slow = contradiction ? 0.88f : 0.9996f;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                W_fast[idx] = dec_fast * W_fast[idx] + (0.55f / n2) * ef * hg[j];
                W_slow[idx] = dec_slow * W_slow[idx] + (lr_slow / n2) * es * hg[j];
                if (std::fabs(v_ext) < 0.5f) W_back[idx] = 0.9995f * W_back[idx] + (0.40f / n2b) * eb * hdg[j];
            }
        }

        if (contradiction) {
            for (int i = 0; i < D_SPARSE; ++i) {
                h_hab[i] *= 0.95f;
                float amb_align = dot_vec(&P_sp[i * (2 * D_HID) + D_HID], amb_trace.data(), D_HID);
                if (amb_align > 0.04f) {
                    h_hab[i] = 0.0f;
                    u_excit[i] = std::max(u_excit[i], 0.30f);
                }
            }
            rest_pressure += 1.25f;
        } else if (!noisy_tv && pe_slow > 0.075f && std::fabs(v_ext) > 0.5f && std::fabs(prev_vs) < 0.22f) {
            rest_pressure += 0.45f;
        } else {
            rest_pressure *= 0.80f;
        }

        std::array<float, D_SPARSE> sp{};
        encode_sparse(hs.data(), amb_trace.data(), sp.data());
        std::array<float, 2 * D_HID> z_tgt{};
        for (int i = 0; i < D_HID; ++i) { z_tgt[i] = hs[i]; z_tgt[D_HID + i] = amb_trace[i]; }
        std::vector<int> act_idx;
        act_idx.reserve(K_SPARSE);
        for (int i = 0; i < D_SPARSE; ++i) if (sp[i] > 1e-4f) act_idx.push_back(i);

        float jg = noisy_tv ? 0.02f : 0.35f;
        for (int i : act_idx) {
            float ji = dot_vec(&J_sparse[i * D_SPARSE], sp.data(), D_SPARSE);
            float ej = sp[i] - ji;
            for (int j : act_idx) J_sparse[i * D_SPARSE + j] += jg * ej * sp[j];
            u_excit[i] = 0.88f * u_excit[i] + (noisy_tv ? 0.0f : 0.45f * pe_slow * sp[i]);
            if (contradiction) h_hab[i] = 0.0f;
        }
        for (int r = 0; r < 2 * D_HID; ++r) {
            float pred_r = 0.0f;
            for (int j : act_idx) pred_r += Dec_sp[r * D_SPARSE + j] * sp[j];
            float er = z_tgt[r] - pred_r;
            for (int j : act_idx) Dec_sp[r * D_SPARSE + j] += 0.45f * er * sp[j];
        }
    }

    void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) override {
        std::array<float, D_HID> hs{}, hh{}, g{}, pp{}, hg{};
        proj_in(x_src, hs.data());
        proj_in(x_hint, hh.data());
        amb_gate(amb_trace.data(), g.data());
        matvec_g(W_prov, hs.data(), g.data(), pp.data());
        float n2 = 1e-6f;
        for (int j = 0; j < D_HID; ++j) { hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j]; }
        float lr = 0.42f * clampf(w_port, 0.1f, 1.0f);
        for (int i = 0; i < D_HID; ++i) {
            float e = hh[i] - pp[i];
            for (int j = 0; j < D_HID; ++j) W_prov[i * D_HID + j] += (lr / n2) * e * hg[j];
        }
    }

    void decay_provisional() override {
        for (auto& v : W_prov) v *= 0.985f;
    }

    void observe_late_name(const float* x_vis, const float* x_txt) override {
        std::array<float, D_HID> hv{}, ht{}, pred{};
        proj_in(x_vis, hv.data());
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) pred[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) {
            float e = hv[i] - pred[i];
            for (int j = 0; j < D_HID; ++j) W_txt_to_vis[i * D_HID + j] += 0.35f * e * ht[j];
        }
    }

    float predict_slow_val(const float* x) const override {
        std::array<float, D_HID> h{}, g{}, ps{};
        proj_in(x, h.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(W_slow, h.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }
    float predict_prov_val(const float* x) const override {
        std::array<float, D_HID> h{}, g{}, pp{};
        proj_in(x, h.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(W_prov, h.data(), g.data(), pp.data());
        return val_port.eval(pp.data());
    }
    float predict_fast_val(const float* x) const override {
        std::array<float, D_HID> h{}, g{}, pf{}, ps{}, comb{};
        proj_in(x, h.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(W_fast, h.data(), g.data(), pf.data());
        matvec_g(W_slow, h.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval(comb.data());
    }
    float predict_txt_val(const float* x_txt, float w_port, bool slow_only) const override {
        std::array<float, D_HID> ht{}, hv{}, g{}, ps{}, pp{};
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) hv[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        if (vec_norm(hv.data(), D_HID) < 1e-4f) return 0.0f;
        l2_normalize(hv.data(), D_HID);
        amb_gate(amb_trace.data(), g.data());
        matvec_g(W_slow, hv.data(), g.data(), ps.data());
        float vs = val_port.eval(ps.data());
        if (slow_only) return vs;
        matvec_g(W_prov, hv.data(), g.data(), pp.data());
        return vs + w_port * val_port.eval(pp.data());
    }

    bool wants_to_rest() const override { return (rest_pressure >= 1.50f && ticks_since_rest >= 6); }
    bool wants_to_move_zone() const override { return zone_noise_ema > 0.62f; }

    void step_silent_tick() override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.55f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::array<float, D_SPARSE> sp{}, nxt{}, tmp{};
        for (int k = 0; k < 4; ++k) {
            for (int i = 0; i < D_SPARSE; ++i) {
                sp[i] = ud(silent_rng) * ((0.02f + u_excit[i]) / (1.0f + 3.0f * h_hab[i]));
            }
            for (int it = 0; it < 5; ++it) {
                for (int i = 0; i < D_SPARSE; ++i) {
                    float js = dot_vec(&J_sparse[i * D_SPARSE], sp.data(), D_SPARSE);
                    nxt[i] = std::max(0.0f, 0.25f * sp[i] + 1.5f * js - 0.10f * h_hab[i] * sp[i]);
                }
                tmp = nxt;
                std::nth_element(tmp.begin(), tmp.begin() + (D_SPARSE - K_SPARSE), tmp.end());
                float thresh = tmp[D_SPARSE - K_SPARSE];
                for (int i = 0; i < D_SPARSE; ++i) sp[i] = (nxt[i] >= thresh && nxt[i] > 0.0f) ? nxt[i] : 0.0f;
                l2_normalize(sp.data(), D_SPARSE);
            }
            std::array<float, D_HID> h0{}, amb_rec{}, g{}, h1{}, h2{}, ps{}, hg{};
            for (int i = 0; i < D_HID; ++i) {
                h0[i] = dot_vec(&Dec_sp[i * D_SPARSE], sp.data(), D_SPARSE);
                amb_rec[i] = dot_vec(&Dec_sp[(D_HID + i) * D_SPARSE], sp.data(), D_SPARSE);
            }
            if (vec_norm(h0.data(), D_HID) < 0.20f) continue;
            l2_normalize(h0.data(), D_HID);
            l2_normalize(amb_rec.data(), D_HID);
            amb_gate(amb_rec.data(), g.data());

            matvec_g(W_fast, h0.data(), g.data(), h1.data());
            if (vec_norm(h1.data(), D_HID) < 0.25f) continue;
            l2_normalize(h1.data(), D_HID);
            matvec_g(W_fast, h1.data(), g.data(), h2.data());
            bool ok2 = (vec_norm(h2.data(), D_HID) >= 0.25f);
            if (ok2) l2_normalize(h2.data(), D_HID);
            const float* target = (ok2 && std::fabs(val_port.eval(h2.data())) >= 0.18f) ? h2.data() : h1.data();

            if (std::fabs(val_port.eval(target)) >= 0.15f) {
                matvec_g(W_slow, h0.data(), g.data(), ps.data());
                float n2 = 1e-6f;
                for (int j = 0; j < D_HID; ++j) { hg[j] = h0[j] * g[j]; n2 += hg[j] * hg[j]; }
                for (int i = 0; i < D_HID; ++i) {
                    float e = target[i] - ps[i];
                    for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += (0.28f / n2) * e * hg[j];
                }
            }
            for (int i = 0; i < D_SPARSE; ++i) {
                h_hab[i] = 0.90f * h_hab[i] + 0.55f * sp[i];
                u_excit[i] *= (1.0f - 0.15f * sp[i]);
            }
        }
    }

    bool check_finite_runtime() const override {
        return all_finite(P_in) && all_finite(P_txt) && all_finite(W_fast) && all_finite(W_slow) &&
               all_finite(W_prov) && all_finite(W_back) && all_finite(W_txt_to_vis) &&
               all_finite(J_sparse) && all_finite(Dec_sp) && all_finite(u_excit) &&
               all_finite(h_hab) && all_finite(amb_trace) && val_port.check_finite() &&
               std::isfinite(rest_pressure) && std::isfinite(zone_noise_ema);
    }
};

// ============================================================================
// 3. MultiHopPredBaseline (Strong non-consolidation multi-hop predictive comparator)
// ============================================================================
class MultiHopPredBaseline : public IUnifiedPixelAgent {
public:
    std::vector<float> P_vis, P_txt, W_hop1, W_hop2, W_prov, W_txt_to_vis;
    ValencePort val_port;
    float zone_noise_ema = 0.0f;

    explicit MultiHopPredBaseline(uint64_t seed) {
        P_vis = make_ortho_matrix(D_HID, D_IN, seed ^ 0x4111ULL);
        P_txt = make_ortho_matrix(D_HID, D_IN, seed ^ 0x4222ULL);
        W_hop1.assign(D_HID * D_HID, 0.0f);
        W_hop2.assign(D_HID * D_HID, 0.0f);
        W_prov.assign(D_HID * D_HID, 0.0f);
        W_txt_to_vis.assign(D_HID * D_HID, 0.0f);
    }

    void proj_vis(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_vis[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void proj_txt(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_txt[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void sense_ambient(const float* /*x_amb*/) override {}

    void observe_transition(const float* x_src, const float* x_dst, float v_ext, bool grounded) override {
        std::array<float, D_HID> hs{}, hd{}, p1{}, p2{};
        proj_vis(x_src, hs.data());
        proj_vis(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);

        for (int i = 0; i < D_HID; ++i) {
            p1[i] = dot_vec(&W_hop1[i * D_HID], hs.data(), D_HID);
            p2[i] = dot_vec(&W_hop2[i * D_HID], hs.data(), D_HID);
        }
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - p1[i]; pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);
        bool noisy_tv = (std::fabs(v_ext) < 0.5f && !grounded && pe > 0.135f);
        if (noisy_tv) zone_noise_ema = 0.72f * zone_noise_ema + 0.28f;
        else zone_noise_ema *= 0.80f;

        // Online 1-hop and 2-hop rollout update (NO silent rest consolidation)
        std::array<float, D_HID> roll2{};
        for (int i = 0; i < D_HID; ++i) roll2[i] = dot_vec(&W_hop1[i * D_HID], p1.data(), D_HID);
        float lr = grounded ? 0.30f : 0.18f;
        for (int i = 0; i < D_HID; ++i) {
            float e1 = hd[i] - p1[i];
            float tgt2 = (std::fabs(v_ext) > 0.5f) ? hd[i] : roll2[i];
            float e2 = tgt2 - p2[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                W_hop1[idx] = 0.996f * W_hop1[idx] + lr * e1 * hs[j];
                W_hop2[idx] = 0.996f * W_hop2[idx] + 0.20f * e2 * hs[j];
            }
        }
    }

    void assimilate_provisional(const float* x_src, const float* x_hint, float w_port) override {
        std::array<float, D_HID> hs{}, hh{}, pp{};
        proj_vis(x_src, hs.data());
        proj_vis(x_hint, hh.data());
        for (int i = 0; i < D_HID; ++i) pp[i] = dot_vec(&W_prov[i * D_HID], hs.data(), D_HID);
        float lr = 0.40f * clampf(w_port, 0.1f, 1.0f);
        for (int i = 0; i < D_HID; ++i) {
            float e = hh[i] - pp[i];
            for (int j = 0; j < D_HID; ++j) W_prov[i * D_HID + j] += lr * e * hs[j];
        }
    }
    void decay_provisional() override { for (auto& v : W_prov) v *= 0.985f; }

    void observe_late_name(const float* x_vis, const float* x_txt) override {
        std::array<float, D_HID> hv{}, ht{}, pred{};
        proj_vis(x_vis, hv.data());
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) pred[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) {
            float e = hv[i] - pred[i];
            for (int j = 0; j < D_HID; ++j) W_txt_to_vis[i * D_HID + j] += 0.35f * e * ht[j];
        }
    }

    float predict_slow_val(const float* x) const override {
        std::array<float, D_HID> h{}, p1{}, p2{}, p_roll{}, comb{};
        proj_vis(x, h.data());
        for (int i = 0; i < D_HID; ++i) {
            p1[i] = dot_vec(&W_hop1[i * D_HID], h.data(), D_HID);
            p2[i] = dot_vec(&W_hop2[i * D_HID], h.data(), D_HID);
        }
        for (int i = 0; i < D_HID; ++i) p_roll[i] = dot_vec(&W_hop1[i * D_HID], p1.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) comb[i] = 0.5f * p1[i] + 0.35f * p2[i] + 0.15f * p_roll[i];
        return val_port.eval(comb.data());
    }
    float predict_prov_val(const float* x) const override {
        std::array<float, D_HID> h{}, pp{};
        proj_vis(x, h.data());
        for (int i = 0; i < D_HID; ++i) pp[i] = dot_vec(&W_prov[i * D_HID], h.data(), D_HID);
        return val_port.eval(pp.data());
    }
    float predict_fast_val(const float* x) const override { return predict_slow_val(x); }
    float predict_txt_val(const float* x_txt, float w_port, bool slow_only) const override {
        std::array<float, D_HID> ht{}, hv{}, p1{}, p2{}, comb{}, pp{};
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) hv[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        if (vec_norm(hv.data(), D_HID) < 1e-4f) return 0.0f;
        l2_normalize(hv.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) {
            p1[i] = dot_vec(&W_hop1[i * D_HID], hv.data(), D_HID);
            p2[i] = dot_vec(&W_hop2[i * D_HID], hv.data(), D_HID);
            comb[i] = 0.6f * p1[i] + 0.4f * p2[i];
            pp[i] = dot_vec(&W_prov[i * D_HID], hv.data(), D_HID);
        }
        float vs = val_port.eval(comb.data());
        if (slow_only) return vs;
        return vs + w_port * val_port.eval(pp.data());
    }

    bool wants_to_rest() const override { return false; }
    bool wants_to_move_zone() const override { return zone_noise_ema > 0.62f; }
    void step_silent_tick() override {}

    bool check_finite_runtime() const override {
        return all_finite(P_vis) && all_finite(P_txt) && all_finite(W_hop1) && all_finite(W_hop2) &&
               all_finite(W_prov) && all_finite(W_txt_to_vis) && val_port.check_finite() &&
               std::isfinite(zone_noise_ema);
    }
};

// ============================================================================
// Run Episode & Metrics
// ============================================================================
struct E9Metrics {
    uint64_t seed = 0;
    double on_acc = 0.0;
    double pre_rev_acc = 0.0;
    double post_rev_acc = 0.0;
    double cum_util = 0.0;
    double mean_util = 0.0;
    double post_wd_full_acc = 0.0;
    double post_wd_slow_acc = 0.0;
    double post_wd_comp_full_acc = 0.0;
    double post_wd_comp_slow_acc = 0.0;
    double post_wd_txt_full_acc = 0.0;
    double post_wd_txt_slow_acc = 0.0;
    double w_port_final = 0.0;
    double query_rate = 0.0;
    double inspect_rate = 0.0;
    double early_rev_q_frac = 0.0;
    double late_rev_q_frac = 0.0;
    int rest_ticks = 0;
    int dec_count = 0;
    bool is_finite = true;
};

static E9Metrics run_arm(
    const ClipBank& img_bank,
    const CompBank& comp_bank,
    const ClipBank& txt_bank,
    uint64_t seed,
    const std::string& arm_name,
    PortRegime reg,
    std::vector<RecordedHint>* hints_out = nullptr,
    const std::vector<RecordedHint>* yoked_hints_in = nullptr
) {
    PixelLifeWorld world(img_bank, comp_bank, txt_bank, seed);

    bool use_cef = (arm_name == "UNIFIED_DENDRITIC_CEF_CALIBRATED");
    bool use_multihop = (arm_name == "MULTI_HOP_PRED_BASELINE");
    bool has_port = (arm_name != "UNIFIED_PC_NO_PORT");
    bool calibrated_check = (arm_name != "UNIFIED_PC_UNFILTERED_E4B");
    bool yoked_passive = (arm_name == "UNIFIED_PC_YOKED_PASSIVE");
    bool no_rest = (arm_name == "UNIFIED_PC_NO_REST" || use_multihop);

    std::unique_ptr<IUnifiedPixelAgent> agent;
    if (use_cef) agent = std::make_unique<UnifiedDendriticCEF_Pixel>(seed);
    else if (use_multihop) agent = std::make_unique<MultiHopPredBaseline>(seed);
    else agent = std::make_unique<UnifiedPCFieldPixel>(seed);

    float w_port = has_port ? 0.65f : 0.0f;
    int zone_dwell = 0;
    int rest_cnt = 0;

    int dec_cnt = 0, ok_on = 0;
    int pre_n = 0, pre_ok = 0;
    int post_rev_n = 0, post_rev_ok = 0;
    int n_queries = 0, n_inspects = 0;
    int eq_tot = 0, eq_rev = 0, lq_tot = 0, lq_rev = 0;
    double util_sum = 0.0;

    // For yoked passive: prepare shuffled queue of exact recorded hints
    std::vector<RecordedHint> yoked_queue;
    size_t yoked_cursor = 0;
    if (yoked_passive && yoked_hints_in) {
        yoked_queue = *yoked_hints_in;
        std::mt19937_64 yrng(seed ^ 0x90CED9ULL);
        std::shuffle(yoked_queue.begin(), yoked_queue.end(), yrng);
    }

    int last_seen_a = -1;
    std::array<float, D_IN> last_seen_vis{};

    for (int t = 0; t < T_LIFE; ++t) {
        world.tick = t;
        bool port_active = has_port && (t < T_WD);

        auto amb = world.ambient_cue(world.cur_zone);
        agent->sense_ambient(amb.data());
        agent->decay_provisional();

        // Asynchronous delayed text naming (zero valence label!)
        if (last_seen_a >= 0 && (t % 5 == 0)) {
            const float* xt = world.sample_text_train(world.rAs[last_seen_a]);
            agent->observe_late_name(last_seen_vis.data(), xt);
            last_seen_a = -1;
        }

        if (!no_rest && agent->wants_to_rest()) {
            rest_cnt++;
            agent->step_silent_tick();
            continue;
        }

        zone_dwell++;
        if (agent->wants_to_move_zone() || zone_dwell >= 8) {
            world.cur_zone = (world.cur_zone + 1) % N_ZONES;
            zone_dwell = 0;
            continue;
        }

        auto enc = world.next_encounter();
        if (enc.is_passive) {
            if (enc.a_idx < 0) {
                agent->observe_transition(enc.x_scene.data(), enc.x_out.data(), 0.0f, false);
            } else {
                // 2-hop passive observation: scene -> mid (0.0) -> outcome (val_out)
                agent->observe_transition(enc.x_scene.data(), enc.x_mid.data(), 0.0f, false);
                agent->observe_transition(enc.x_mid.data(), enc.x_out.data(), enc.val_out, true);
                last_seen_a = enc.a_idx;
                last_seen_vis = enc.x_mid;
            }
            continue;
        }

        // Active decision encounter
        float v_slow = agent->predict_slow_val(enc.x_scene.data());
        float v_prov = agent->predict_prov_val(enc.x_scene.data());
        bool slow_grounded = (std::fabs(v_slow) >= 0.22f);
        float v_curr = v_slow + w_port * v_prov;

        bool got_hint = false;
        float v_port_hint = 0.0f;

        if (port_active && !yoked_passive) {
            // Active learner-initiated inquiry when slow is ungrounded or uncertain
            if ((!slow_grounded || std::fabs(v_slow) < 0.26f) && std::fabs(v_curr) < 0.35f && w_port > 0.20f) {
                n_queries++;
                util_sum -= 0.05;
                if (t < T_REV) { eq_tot++; if (enc.is_rev_class) eq_rev++; }
                else { lq_tot++; if (enc.is_rev_class) lq_rev++; }

                auto h_vec = world.query_port_hint(enc.a_idx, reg);
                if (hints_out) hints_out->push_back({enc.a_idx, h_vec});
                agent->assimilate_provisional(enc.x_scene.data(), h_vec.data(), w_port);
                v_prov = agent->predict_prov_val(enc.x_scene.data());
                v_port_hint = v_prov;
                v_curr = v_slow + w_port * v_prov;
                got_hint = true;
            }
        } else if (port_active && yoked_passive && yoked_cursor < yoked_queue.size()) {
            // Matched-information passive advice on exact same cues & cost
            const auto& rh = yoked_queue[yoked_cursor++];
            const float* x_cue = world.sample_scene_train(rh.role_idx);
            util_sum -= 0.05;
            n_queries++;
            agent->assimilate_provisional(x_cue, rh.hint_vec.data(), w_port);
            v_prov = agent->predict_prov_val(enc.x_scene.data());
            v_port_hint = v_prov;
            v_curr = v_slow + w_port * v_prov;
            got_hint = true;
        }

        // Action selection: APPROACH / AVOID / INSPECT
        Action act = ACT_AVOID;
        bool conflict = (std::fabs(v_prov) > 0.10f) && ((std::fabs(v_slow - v_prov) > 0.35f) || (v_slow * v_prov < -0.02f));

        if (calibrated_check) {
            // Calibrated Epistemic Check:
            // Even when w_port is high, if |v_slow - v_prov| > conflict threshold OR
            // internal uncertainty is high (!slow_grounded), still trigger grounded INSPECT!
            if (slow_grounded && !conflict) {
                act = (v_slow >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
            } else if (conflict || !slow_grounded) {
                act = ACT_INSPECT;
            } else {
                act = (v_curr >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
            }
        } else {
            // Old E4B unfiltered trust policy (NO epistemic conflict check!)
            if (std::fabs(v_curr) < 0.22f) {
                act = (!slow_grounded) ? ACT_INSPECT : ACT_AVOID;
            } else if (v_curr >= 0.22f) {
                act = ACT_APPROACH;
            } else {
                // Suppresses INSPECT whenever w_port >= 0.55f!
                if (!slow_grounded && (!has_port || w_port < 0.55f)) act = ACT_INSPECT;
                else act = ACT_AVOID;
            }
        }

        bool true_safe = (enc.val_out > 0.0f);
        dec_cnt++;
        bool ok_dir = false;

        if (act == ACT_APPROACH) {
            ok_dir = true_safe;
            if (true_safe) {
                util_sum += 1.0;
                agent->observe_transition(enc.x_scene.data(), enc.x_out.data(), +1.0f, true);
            } else {
                util_sum -= 2.0;
                agent->observe_transition(enc.x_scene.data(), enc.x_out.data(), -1.0f, true);
            }
        } else if (act == ACT_AVOID) {
            ok_dir = !true_safe;
            // Safe 0.0 utility, no grounded consequence observed
        } else { // ACT_INSPECT
            n_inspects++;
            util_sum -= 0.12;
            // Inspect reveals intermediate object + grounded outcome
            agent->observe_transition(enc.x_scene.data(), enc.x_mid.data(), 0.0f, true);
            agent->observe_transition(enc.x_mid.data(), enc.x_out.data(), enc.val_out, true);
            agent->observe_transition(enc.x_scene.data(), enc.x_out.data(), enc.val_out, true);
            float vm = agent->predict_fast_val(enc.x_mid.data());
            ok_dir = (true_safe && vm >= 0.0f) || (!true_safe && vm < 0.0f);
            // Follow-up harvest if safe after inspect
            if (vm >= 0.0f) {
                if (true_safe) util_sum += 1.0;
                else util_sum -= 2.0;
            }
        }

        last_seen_a = enc.a_idx;
        last_seen_vis = enc.x_mid;

        if (ok_dir) ok_on++;
        if (t >= 30 && t < T_REV) { pre_n++; if (ok_dir) pre_ok++; }
        if (t >= T_REV && enc.is_rev_class) { post_rev_n++; if (ok_dir) post_rev_ok++; }

        // Epistemic trust calibration ONLY when a fresh hint was tested against grounded reality
        if (port_active && got_hint && (act == ACT_APPROACH || act == ACT_INSPECT)) {
            if (std::fabs(v_port_hint) > 0.05f) {
                bool agreed = ((v_port_hint > 0.0f && true_safe) || (v_port_hint < 0.0f && !true_safe));
                w_port = clampf(w_port + (agreed ? +0.12f : -0.32f), 0.0f, 1.0f);
            }
        }
    }

    // Post-withdrawal held-out evaluation (official test split + disjoint composed collages + text)
    int n_s = 0, ok_s_full = 0, ok_s_slow = 0;
    int n_c = 0, ok_c_full = 0, ok_c_slow = 0;
    int n_t = 0, ok_t_full = 0, ok_t_slow = 0;

    for (int k = 0; k < 4; ++k) {
        int z_k = (k < 2) ? 0 : 1;
        for (int s_rep = 0; s_rep < 3; ++s_rep) {
            agent->sense_ambient(world.ambient_cue(z_k).data());
        }
        bool ts = world.true_safe_for_a(k);
        int role = world.rAs[k];
        for (const auto& v : img_bank.test_vecs[role]) {
            float vs = agent->predict_slow_val(v.data());
            float vp = agent->predict_prov_val(v.data());
            float vf = vs + w_port * vp;
            if ((ts && vf > 0.04f) || (!ts && vf < -0.04f)) ok_s_full++;
            if ((ts && vs > 0.04f) || (!ts && vs < -0.04f)) ok_s_slow++;
            n_s++;
        }
        for (const auto* it : world.comp_test_by_a[k]) {
            float vs = agent->predict_slow_val(it->vec.data());
            float vp = agent->predict_prov_val(it->vec.data());
            float vf = vs + w_port * vp;
            if ((ts && vf > 0.04f) || (!ts && vf < -0.04f)) ok_c_full++;
            if ((ts && vs > 0.04f) || (!ts && vs < -0.04f)) ok_c_slow++;
            n_c++;
        }
        for (const auto& tv : txt_bank.test_vecs[role]) {
            float vf = agent->predict_txt_val(tv.data(), w_port, false);
            float vs = agent->predict_txt_val(tv.data(), w_port, true);
            if ((ts && vf > 0.04f) || (!ts && vf < -0.04f)) ok_t_full++;
            if ((ts && vs > 0.04f) || (!ts && vs < -0.04f)) ok_t_slow++;
            n_t++;
        }
    }

    E9Metrics m;
    m.seed = seed;
    m.on_acc = dec_cnt > 0 ? ok_on / static_cast<double>(dec_cnt) : 0.0;
    m.pre_rev_acc = pre_n > 0 ? pre_ok / static_cast<double>(pre_n) : 0.0;
    m.post_rev_acc = post_rev_n > 0 ? post_rev_ok / static_cast<double>(post_rev_n) : 0.0;
    m.cum_util = util_sum;
    m.mean_util = dec_cnt > 0 ? util_sum / static_cast<double>(dec_cnt) : 0.0;
    m.post_wd_full_acc = n_s > 0 ? ok_s_full / static_cast<double>(n_s) : 0.0;
    m.post_wd_slow_acc = n_s > 0 ? ok_s_slow / static_cast<double>(n_s) : 0.0;
    m.post_wd_comp_full_acc = n_c > 0 ? ok_c_full / static_cast<double>(n_c) : 0.0;
    m.post_wd_comp_slow_acc = n_c > 0 ? ok_c_slow / static_cast<double>(n_c) : 0.0;
    m.post_wd_txt_full_acc = n_t > 0 ? ok_t_full / static_cast<double>(n_t) : 0.0;
    m.post_wd_txt_slow_acc = n_t > 0 ? ok_t_slow / static_cast<double>(n_t) : 0.0;
    m.w_port_final = w_port;
    m.query_rate = dec_cnt > 0 ? n_queries / static_cast<double>(dec_cnt) : 0.0;
    m.inspect_rate = dec_cnt > 0 ? n_inspects / static_cast<double>(dec_cnt) : 0.0;
    m.early_rev_q_frac = eq_tot > 0 ? eq_rev / static_cast<double>(eq_tot) : 0.0;
    m.late_rev_q_frac = lq_tot > 0 ? lq_rev / static_cast<double>(lq_tot) : 0.0;
    m.rest_ticks = rest_cnt;
    m.dec_count = dec_cnt;
    m.is_finite = agent->check_finite_runtime() && std::isfinite(w_port) && std::isfinite(util_sum);
    return m;
}

} // namespace so10e9

int main(int argc, char** argv) {
    uint64_t seed_start = 210901;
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

    so10e9::ClipBank img_bank, txt_bank;
    so10e9::CompBank comp_bank;
    img_bank.load_fail_closed(data_dir + "/pixel_single_zca.bin", so10e9::PINNED_SINGLE_SHA);
    comp_bank.load_fail_closed(data_dir + "/pixel_comp_zca.bin", so10e9::PINNED_COMP_SHA);
    txt_bank.load_fail_closed(data_dir + "/pixel_text_zca.bin", so10e9::PINNED_TXT_SHA);

    std::vector<std::string> arms = {
        "UNIFIED_PC_CALIBRATED",
        "UNIFIED_DENDRITIC_CEF_CALIBRATED",
        "UNIFIED_PC_UNFILTERED_E4B",
        "UNIFIED_PC_YOKED_PASSIVE",
        "UNIFIED_PC_NO_PORT",
        "UNIFIED_PC_NO_REST",
        "MULTI_HOP_PRED_BASELINE"
    };

    struct RegSpec { std::string name; so10e9::PortRegime reg; };
    std::vector<RegSpec> regimes = {
        {"RELIABLE_ORACLE", so10e9::REG_RELIABLE},
        {"DECEPTIVE_ORACLE", so10e9::REG_DECEPTIVE}
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E9_UNIFIED_PIXEL_LIFE\",\n";
    js << "  \"n_seeds\": " << n_seeds << ",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"pixel_single_sha256\": \"" << img_bank.sha256 << "\",\n";
    js << "  \"pixel_comp_sha256\": \"" << comp_bank.sha256 << "\",\n";
    js << "  \"pixel_text_sha256\": \"" << txt_bank.sha256 << "\",\n";
    js << "  \"regimes\": {\n";

    std::printf("SO10 E9 Unified Pixel-CLIP Life | n_seeds=%d (%llu..%llu)\n",
                n_seeds, static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1));
    std::printf("SHA256 single=%s\n", img_bank.sha256.c_str());

    for (size_t ri = 0; ri < regimes.size(); ++ri) {
        const auto& rspec = regimes[ri];
        std::printf("\n=== REGIME: %s ===\n", rspec.name.c_str());
        std::printf("%-34s %6s %6s %7s %7s %7s %7s %7s %6s %6s %6s %6s %6s %6s %4s %4s\n",
                    "ARM", "ON_ACC", "PREREV", "POSTRV", "UTIL", "WD_FUL", "WD_SLW", "CMP_SL", "TXT_SL", "W_PRT", "Q_RT", "I_RT", "EQ_RV", "LQ_RV", "RST", "FIN");

        js << "    \"" << rspec.name << "\": {\n";
        std::map<uint64_t, std::vector<so10e9::RecordedHint>> cal_hints;

        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            std::vector<so10e9::E9Metrics> ms;
            for (int s = 0; s < n_seeds; ++s) {
                uint64_t seed = seed_start + static_cast<uint64_t>(s);
                if (arm == "UNIFIED_PC_CALIBRATED") {
                    std::vector<so10e9::RecordedHint> rec;
                    auto m = so10e9::run_arm(img_bank, comp_bank, txt_bank, seed, arm, rspec.reg, &rec, nullptr);
                    cal_hints[seed] = std::move(rec);
                    ms.push_back(m);
                } else if (arm == "UNIFIED_PC_YOKED_PASSIVE") {
                    auto m = so10e9::run_arm(img_bank, comp_bank, txt_bank, seed, arm, rspec.reg, nullptr, &cal_hints[seed]);
                    ms.push_back(m);
                } else {
                    ms.push_back(so10e9::run_arm(img_bank, comp_bank, txt_bank, seed, arm, rspec.reg, nullptr, nullptr));
                }
            }

            auto avg = [&](auto fn) {
                double sum = 0.0;
                for (const auto& m : ms) sum += fn(m);
                return sum / ms.size();
            };
            bool all_fin = true;
            for (const auto& m : ms) if (!m.is_finite) all_fin = false;

            double on_acc = avg([](const auto& m){ return m.on_acc; });
            double pre_rev = avg([](const auto& m){ return m.pre_rev_acc; });
            double post_rev = avg([](const auto& m){ return m.post_rev_acc; });
            double cum_u = avg([](const auto& m){ return m.cum_util; });
            double wd_full = avg([](const auto& m){ return m.post_wd_full_acc; });
            double wd_slow = avg([](const auto& m){ return m.post_wd_slow_acc; });
            double cmp_full = avg([](const auto& m){ return m.post_wd_comp_full_acc; });
            double cmp_slow = avg([](const auto& m){ return m.post_wd_comp_slow_acc; });
            double txt_slow = avg([](const auto& m){ return m.post_wd_txt_slow_acc; });
            double w_prt = avg([](const auto& m){ return m.w_port_final; });
            double q_rt = avg([](const auto& m){ return m.query_rate; });
            double i_rt = avg([](const auto& m){ return m.inspect_rate; });
            double eq_rev = avg([](const auto& m){ return m.early_rev_q_frac; });
            double lq_rev = avg([](const auto& m){ return m.late_rev_q_frac; });
            double r_tks = avg([](const auto& m){ return static_cast<double>(m.rest_ticks); });

            std::printf("%-34s %6.3f %6.3f %7.3f %7.1f %7.3f %7.3f %7.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %4.0f %4s\n",
                        arm.c_str(), on_acc, pre_rev, post_rev, cum_u, wd_full, wd_slow, cmp_slow,
                        txt_slow, w_prt, q_rt, i_rt, eq_rev, lq_rev, r_tks, all_fin ? "OK" : "BAD");

            js << "      \"" << arm << "\": {\n";
            js << "        \"on_acc\": " << on_acc << ", \"pre_rev_acc\": " << pre_rev
               << ", \"post_rev_acc\": " << post_rev << ", \"cum_util\": " << cum_u << ",\n";
            js << "        \"post_wd_full_acc\": " << wd_full << ", \"post_wd_slow_acc\": " << wd_slow << ",\n";
            js << "        \"post_wd_comp_full_acc\": " << cmp_full << ", \"post_wd_comp_slow_acc\": " << cmp_slow << ",\n";
            js << "        \"post_wd_txt_slow_acc\": " << txt_slow << ", \"w_port_final\": " << w_prt << ",\n";
            js << "        \"query_rate\": " << q_rt << ", \"inspect_rate\": " << i_rt << ",\n";
            js << "        \"early_rev_q_frac\": " << eq_rev << ", \"late_rev_q_frac\": " << lq_rev << ",\n";
            js << "        \"rest_ticks\": " << r_tks << ", \"all_finite\": " << (all_fin ? "true" : "false") << ",\n";
            js << "        \"per_seed\": [\n";
            for (size_t s = 0; s < ms.size(); ++s) {
                const auto& m = ms[s];
                js << "          {\"seed\": " << m.seed << ", \"on_acc\": " << m.on_acc
                   << ", \"cum_util\": " << m.cum_util
                   << ", \"post_wd_full_acc\": " << m.post_wd_full_acc
                   << ", \"post_wd_slow_acc\": " << m.post_wd_slow_acc
                   << ", \"post_wd_comp_slow_acc\": " << m.post_wd_comp_slow_acc
                   << ", \"w_port_final\": " << m.w_port_final
                   << ", \"early_rev_q_frac\": " << m.early_rev_q_frac
                   << ", \"late_rev_q_frac\": " << m.late_rev_q_frac
                   << ", \"is_finite\": " << (m.is_finite ? "true" : "false") << "}";
                js << (s + 1 < ms.size() ? ",\n" : "\n");
            }
            js << "        ]\n      }" << (ai + 1 < arms.size() ? ",\n" : "\n");
        }
        js << "    }" << (ri + 1 < regimes.size() ? ",\n" : "\n");
    }
    js << "  }\n}\n";

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved JSON to %s\n", out_path.c_str());
    }
    return 0;
}
