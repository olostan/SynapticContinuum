// EXP-0012 SO-10 Epoch 19 (Wave 5): Foster-Wilson Goal-Anchored Reverse Sharp-Wave Ripples
// (C -> B -> A via W_back + CA3 W_auto vs Forward Replay on Real 64x64 Pixel-Composed CIFAR-10 CLIP)
//
// Scientific Hypothesis:
//   In Epoch 17, CA3 autoassociative cleanup (W_auto) stopped 3-hop cascade SNR decay (+0.1423 SNR3),
//   yet 1-step amortized 3-hop wake accuracy remained 0.570 (trailing test-time rollout 0.706).
//   Forward/undirected spontaneous ignition wastes ripples on un-valenced paths and loses valence
//   magnitude over forward hops.
//   Foster & Wilson (2006) Goal-Anchored Reverse Replay (100% list-free):
//   - When a leaf C receives valence/revaluation, its local valence-surprise excitability e_val(C) spikes.
//   - During silent rest (ZERO replay buffer, ZERO external input), spontaneous ignition starts at
//     the highest valence-surprise attractor z_0 ~ C, where target valence y_0 = Readout(z_0) is grounded.
//   - The ripple propagates strictly BACKWARD via retrograde synapses W_back [I21], denoised at EACH
//     hop by CA3 W_auto:
//       Hop 1 (backward): z_{-1} = CA3_Cleanup(W_back * z_0)  [~ B] -> W_slow_val(z_{-1}) <- gamma * y_0
//       Hop 2 (backward): z_{-2} = CA3_Cleanup(W_back * z_{-1}) [~ A] -> W_slow_val(z_{-2}) <- gamma^2 * y_0
//
// Required Arms:
//   1. CEF_REVERSE_RIPPLE_CA3
//   2. CEF_REVERSE_NO_CA3
//   3. CEF_FORWARD_RIPPLE_CA3
//   4. CEF_REVERSE_SHAM_SILENCE
//   5. MULTI_HOP_PRED_ROLLOUT_TEST
//   6. MULTI_HOP_PRED_ONLINE_ONLY
//
// Build: g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e19_reverse_ripple_credit.cpp -o build/so10_e19_reverse_ripple_credit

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

namespace so10e19 {

constexpr int D_IN = 512;
constexpr int D_HID = 96;
constexpr int D_SPARSE = 256;
constexpr int K_SPARSE = 16;
constexpr int N_ROLES = 9;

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
// ValencePort (shared linear/cosine prototype readout for grounded leaves)
// ============================================================================
struct ValencePort {
    std::array<float, D_HID> proto_safe{}, proto_haz{};
    float ns = 0.0f, nh = 0.0f;

    void observe(const float* h, float v_ext) {
        if (v_ext > 0.5f) {
            float a = ns < 1.0f ? 1.0f : 0.25f;
            for (int i = 0; i < D_HID; ++i) proto_safe[i] = (1.0f - a) * proto_safe[i] + a * h[i];
            l2_normalize(proto_safe.data(), D_HID);
            ns += 1.0f;
        } else if (v_ext < -0.5f) {
            float a = nh < 1.0f ? 1.0f : 0.25f;
            for (int i = 0; i < D_HID; ++i) proto_haz[i] = (1.0f - a) * proto_haz[i] + a * h[i];
            l2_normalize(proto_haz.data(), D_HID);
            nh += 1.0f;
        }
    }

    float eval(const float* h) const {
        float norm = vec_norm(h, D_HID);
        float mg = clampf(norm / 0.20f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, proto_safe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, proto_haz.data(), D_HID) : 0.0f;
        return mg * clampf(2.2f * (cs - ch), -1.0f, 1.0f);
    }

    bool check_finite() const {
        return all_finite(proto_safe) && all_finite(proto_haz) && std::isfinite(ns) && std::isfinite(nh);
    }
};

// ============================================================================
// Unified Agent Interface for Epoch 19
// ============================================================================
struct ReverseProbe {
    std::array<float, D_HID> z_m1{}, z_m2{};
    bool ok1 = false, ok2 = false;
};

class ISilentInsightAgent {
public:
    virtual ~ISilentInsightAgent() = default;
    virtual void sense_ambient(const float* x_amb) = 0;
    virtual void observe_transition(const float* x_src, const float* x_dst, float v_ext,
                                    int src_cls = -1, int dst_cls = -1, int ctx_id = 0) = 0;
    virtual void step_silent_tick() = 0;
    virtual float predict_valence(const float* x_stim, int stim_cls = -1, int ctx_id = 0) const = 0;
    virtual void project_hid(const float* x, float* h) const = 0;
    virtual ReverseProbe probe_reverse_cascade(const float* x_leaf) const = 0;
    virtual double mean_wake_macs_per_query() const = 0;
    virtual void reset_wake_stats() const = 0;
    virtual bool check_finite_runtime() const = 0;
};

// ============================================================================
// 1/2/3/4. DendriticCEFReverse (100% list-free active-dendrite sparse CEF
//          with Goal-Anchored Reverse Sharp-Wave Ripples vs Forward Replay)
// ============================================================================
class DendriticCEFReverse : public ISilentInsightAgent {
public:
    bool sham_freeze;
    bool use_ca3_cleanup;
    bool reverse_mode; // true: Foster-Wilson reverse ripple; false: Epoch 17 forward comparator
    float gamma;

    std::vector<float> P_in, P_amb, W_ctx, P_sp;
    std::vector<float> W_fast, W_slow, W_back;
    std::vector<float> w_val_sp; // 1-step amortized sparse valence readout on encode_sparse(h, g)
    std::vector<float> J_sparse, W_auto, Dec_sp, u_excit, e_val, h_hab;
    std::array<float, D_HID> amb_trace{};
    ValencePort val_port;
    std::mt19937_64 silent_rng;

    mutable uint64_t wake_queries = 0;
    mutable uint64_t wake_macs_sum = 0;

    DendriticCEFReverse(uint64_t seed, bool sham, bool ca3_cleanup, bool rev_mode, float g_disc = 0.90f)
        : sham_freeze(sham), use_ca3_cleanup(ca3_cleanup), reverse_mode(rev_mode),
          gamma(g_disc), silent_rng(seed ^ 0xE19FA9ULL) {
        P_in  = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3101ULL);
        P_amb = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3103ULL);
        W_ctx = make_ortho_matrix(D_HID, D_HID, seed ^ 0x3104ULL);
        std::mt19937_64 rg(seed ^ 0x3105ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        P_sp.resize(D_SPARSE * D_HID);
        for (int r = 0; r < D_SPARSE; ++r) {
            for (int c = 0; c < D_HID; ++c) P_sp[r * D_HID + c] = nd(rg);
            l2_normalize(&P_sp[r * D_HID], D_HID);
        }
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        w_val_sp.assign(D_SPARSE, 0.0f);
        J_sparse.assign(D_SPARSE * D_SPARSE, 0.0f);
        W_auto.assign(D_SPARSE * D_SPARSE, 0.0f);
        Dec_sp.assign((2 * D_HID) * D_SPARSE, 0.0f);
        u_excit.assign(D_SPARSE, 0.05f);
        e_val.assign(D_SPARSE, 0.0f);
        h_hab.assign(D_SPARSE, 0.0f);
        amb_trace.fill(0.0f);
    }

    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void project_hid(const float* x, float* h) const override {
        proj_in(x, h);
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

    float eval_val_slow(const float* h, const float* g) const {
        std::array<float, D_SPARSE> sp{};
        encode_sparse(h, g, sp.data());
        return clampf(dot_vec(w_val_sp.data(), sp.data(), D_SPARSE), -1.0f, 1.0f);
    }

    void teach_val_slow(const float* h_src, const float* g, float y_tgt, float lr) {
        std::array<float, D_SPARSE> sp{};
        encode_sparse(h_src, g, sp.data());
        float ps = dot_vec(w_val_sp.data(), sp.data(), D_SPARSE);
        float es = y_tgt - ps;
        for (int j = 0; j < D_SPARSE; ++j) {
            if (sp[j] > 1e-4f) w_val_sp[j] += lr * es * sp[j];
        }
    }

    void consolidate_pair(const float* h_src, const float* h_tgt, const float* g, float lr) {
        std::array<float, D_HID> ps{}, hg{};
        matvec_g(W_slow, h_src, g, ps.data());
        float n2 = 1e-6f;
        for (int j = 0; j < D_HID; ++j) { hg[j] = h_src[j] * g[j]; n2 += hg[j] * hg[j]; }
        for (int i = 0; i < D_HID; ++i) {
            float e = h_tgt[i] - ps[i];
            for (int j = 0; j < D_HID; ++j) {
                W_slow[i * D_HID + j] += (lr / n2) * e * hg[j];
            }
        }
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

    void learn_ca3_pattern(const float* h, const float* g, const float* amb, bool update_dec) {
        constexpr int K_CA3 = 32;
        std::array<float, D_SPARSE> sp{};
        encode_sparse_k(h, g, sp.data(), K_CA3);
        std::vector<int> act;
        act.reserve(K_CA3);
        for (int i = 0; i < D_SPARSE; ++i) if (sp[i] > 1e-4f) act.push_back(i);

        // Symmetric Oja Hebbian W_auto with strictly zero diagonal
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

    bool ca3_cleanup(const float* h_in, const float* g, float* h_out, int n_steps = 3) const {
        constexpr int K_CA3 = 32;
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
        const float alpha = 0.35f;
        for (int i = 0; i < D_HID; ++i) h_out[i] = (1.0f - alpha) * h_in[i] + alpha * h_dec[i];
        l2_normalize(h_out, D_HID);
        return true;
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    void observe_transition(const float* x_src, const float* x_dst, float v_ext,
                            int /*src_cls*/, int /*dst_cls*/, int /*ctx_id*/) override {
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, pb{}, ps{};
        proj_in(x_src, hs.data());
        proj_in(x_dst, hd.data());
        amb_gate(amb_trace.data(), g.data());

        bool is_terminal = (std::fabs(v_ext) > 0.5f);
        float prev_v = reverse_mode ? eval_val_slow(hs.data(), g.data()) : 0.0f;
        if (is_terminal) {
            val_port.observe(hs.data(), v_ext);
            if (reverse_mode) {
                teach_val_slow(hs.data(), g.data(), v_ext, 0.45f);
            }
        }

        matvec_g(W_fast, hs.data(), g.data(), pf.data());
        matvec_g(W_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        float pe_fast2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i];
            pe_fast2 += ef * ef;
        }
        float pe_fast = std::sqrt(pe_fast2 / D_HID);

        float prev_vs = reverse_mode ? prev_v : val_port.eval(ps.data());
        bool contradiction = (is_terminal && prev_vs * v_ext < -0.10f);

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
        } else {
            for (int i = 0; i < D_HID; ++i) {
                float es = hs[i] - ps[i];
                float ef_zero = -pf[i];
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_slow[idx] += (0.45f / n2) * es * hg[j];
                    W_fast[idx] = 0.996f * W_fast[idx] + (0.35f / n2) * ef_zero * hg[j];
                }
            }
        }

        // Update sparse attractor (J_sparse, Dec_sp) and excitability (list-free!)
        std::array<float, D_SPARSE> sp{};
        encode_sparse(hs.data(), g.data(), sp.data());
        std::array<float, 2 * D_HID> z_tgt{};
        for (int i = 0; i < D_HID; ++i) { z_tgt[i] = hs[i]; z_tgt[D_HID + i] = amb_trace[i]; }
        std::vector<int> act_idx;
        act_idx.reserve(K_SPARSE);
        for (int i = 0; i < D_SPARSE; ++i) if (sp[i] > 1e-4f) act_idx.push_back(i);

        for (int i = 0; i < D_SPARSE; ++i) {
            u_excit[i] *= 0.997f;
            e_val[i]   *= 0.996f;
            h_hab[i]   *= 0.992f;
        }
        float exc_boost = is_terminal ? (contradiction ? 1.40f : 0.70f) : (0.35f + 0.45f * pe_fast);
        float val_surp = is_terminal ? (0.60f + 1.20f * std::fabs(v_ext - prev_v)) : 0.0f;

        for (int i : act_idx) {
            float ji = dot_vec(&J_sparse[i * D_SPARSE], sp.data(), D_SPARSE);
            float ej = sp[i] - ji;
            for (int j : act_idx) J_sparse[i * D_SPARSE + j] = 0.9995f * J_sparse[i * D_SPARSE + j] + 0.40f * ej * sp[j];
            u_excit[i] = clampf(u_excit[i] + exc_boost * sp[i], 0.0f, 2.5f);
            if (is_terminal) {
                e_val[i] = clampf(std::max(e_val[i], val_surp * sp[i]), 0.0f, 1.5f);
            }
            if (contradiction) h_hab[i] = 0.0f;
        }
        for (int r = 0; r < 2 * D_HID; ++r) {
            float pred_r = 0.0f;
            for (int j : act_idx) pred_r += Dec_sp[r * D_SPARSE + j] * sp[j];
            float er = z_tgt[r] - pred_r;
            for (int j : act_idx) Dec_sp[r * D_SPARSE + j] += 0.45f * er * sp[j];
        }

        if (use_ca3_cleanup) {
            if (!is_terminal) {
                learn_ca3_pattern(hs.data(), g.data(), amb_trace.data(), true);
                learn_ca3_pattern(hd.data(), g.data(), amb_trace.data(), true);
            }
        }
    }

    void step_silent_tick() override {
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        if (sham_freeze) {
            for (int i = 0; i < D_SPARSE; ++i) {
                u_excit[i] = std::max(0.0f, u_excit[i] * 0.96f + 0.005f * (ud(silent_rng) - 0.5f));
                e_val[i]   = std::max(0.0f, e_val[i] * 0.96f);
                h_hab[i] *= 0.96f;
            }
            return;
        }

        if (reverse_mode) {
            step_reverse_ripple();
        } else {
            step_forward_ripple_e17();
        }
    }

    void step_reverse_ripple() {
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::array<float, D_SPARSE> sp{}, nxt{}, tmp{};
        for (int i = 0; i < D_SPARSE; ++i) w_val_sp[i] *= 0.985f;

        for (int k = 0; k < 8; ++k) {
            int best_i = 0;
            float best_u = -1.0f;
            for (int i = 0; i < D_SPARSE; ++i) {
                if (e_val[i] <= 1e-4f) continue;
                float u_ign = (0.5f + 0.5f * ud(silent_rng)) * (e_val[i] / (1.0f + 2.5f * h_hab[i]));
                if (u_ign > best_u) { best_u = u_ign; best_i = i; }
            }
            if (best_u <= 0.0f) break;

            sp.fill(0.0f);
            sp[best_i] = 1.0f;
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
            if (vec_norm(z0.data(), D_HID) < 0.20f) continue;
            l2_normalize(z0.data(), D_HID);
            l2_normalize(amb_rec.data(), D_HID);
            amb_gate(amb_rec.data(), g.data());

            // Grounded valence at ignited leaf z_0
            float y0 = val_port.eval(z0.data());
            if (std::fabs(y0) >= 0.25f) {
                // Hop 1 (backward): z_{-1} = CA3_Cleanup(W_back * z_0) [~ B]
                std::array<float, D_HID> zm1{};
                matvec_g(W_back, z0.data(), g.data(), zm1.data());
                if (vec_norm(zm1.data(), D_HID) >= 0.12f) {
                    l2_normalize(zm1.data(), D_HID);
                    if (use_ca3_cleanup) {
                        std::array<float, D_HID> hc{};
                        if (ca3_cleanup(zm1.data(), g.data(), hc.data(), 4)) zm1 = hc;
                    }
                    teach_val_slow(zm1.data(), g.data(), gamma * y0, 0.22f);

                    // Hop 2 (backward): z_{-2} = CA3_Cleanup(W_back * z_{-1}) [~ A]
                    std::array<float, D_HID> zm2{};
                    matvec_g(W_back, zm1.data(), g.data(), zm2.data());
                    if (vec_norm(zm2.data(), D_HID) >= 0.12f) {
                        l2_normalize(zm2.data(), D_HID);
                        if (use_ca3_cleanup) {
                            std::array<float, D_HID> hc{};
                            if (ca3_cleanup(zm2.data(), g.data(), hc.data(), 4)) zm2 = hc;
                        }
                        teach_val_slow(zm2.data(), g.data(), gamma * gamma * y0, 0.30f);
                    }
                }
            }

            // Habituate & cool excitability on ignited leaf assembly so sibling leaves ignite next
            for (int i = 0; i < D_SPARSE; ++i) {
                if (sp[i] > 1e-4f) {
                    h_hab[i] = clampf(h_hab[i] + 0.65f * sp[i], 0.0f, 3.0f);
                    e_val[i] *= (1.0f - 0.08f * sp[i]);
                }
            }
        }
    }

    void step_forward_ripple_e17() {
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::array<float, D_SPARSE> sp{}, nxt{}, tmp{};
        std::normal_distribution<float> nd_noise(0.0f, 1.0f);
        std::array<float, D_HID> last_amb = amb_trace;
        for (int k = 0; k < 8; ++k) {
            std::array<float, D_HID> h0{}, amb_rec{}, g{};
            bool use_thermal_probe = (k % 2 == 1);

            if (!use_thermal_probe) {
                int best_i = 0;
                float best_u = -1.0f;
                for (int i = 0; i < D_SPARSE; ++i) {
                    float u_ign = ud(silent_rng) * ((0.02f + u_excit[i]) / (1.0f + 2.5f * h_hab[i]));
                    if (u_ign > best_u) { best_u = u_ign; best_i = i; }
                }
                sp.fill(0.0f);
                sp[best_i] = 1.0f;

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

                for (int i = 0; i < D_HID; ++i) {
                    h0[i] = dot_vec(&Dec_sp[i * D_SPARSE], sp.data(), D_SPARSE);
                    amb_rec[i] = dot_vec(&Dec_sp[(D_HID + i) * D_SPARSE], sp.data(), D_SPARSE);
                }
                if (vec_norm(h0.data(), D_HID) < 0.20f) continue;
                l2_normalize(h0.data(), D_HID);
                l2_normalize(amb_rec.data(), D_HID);
                last_amb = amb_rec;
            } else {
                for (int i = 0; i < D_HID; ++i) h0[i] = nd_noise(silent_rng);
                l2_normalize(h0.data(), D_HID);
                amb_rec = last_amb;
            }
            amb_gate(amb_rec.data(), g.data());

            float v0 = val_port.eval(h0.data());
            std::array<float, D_HID> s0{};
            matvec_g(W_slow, h0.data(), g.data(), s0.data());
            float v0_slow = val_port.eval(s0.data());
            if (std::fabs(v0) < 0.25f && std::fabs(v0_slow) < 0.30f) {
                std::array<float, D_HID> h1{}, h2{}, h3{}, s1{};
                matvec_g(W_fast, h0.data(), g.data(), h1.data());
                bool ok1 = (vec_norm(h1.data(), D_HID) >= 0.10f);
                if (ok1) {
                    l2_normalize(h1.data(), D_HID);
                    if (use_ca3_cleanup && !use_thermal_probe) {
                        std::array<float, D_HID> hc{};
                        if (ca3_cleanup(h1.data(), g.data(), hc.data(), 3)) h1 = hc;
                    }
                }
                if (ok1) {
                    matvec_g(W_slow, h1.data(), g.data(), s1.data());
                    bool ok_s1 = (vec_norm(s1.data(), D_HID) >= 0.12f);
                    if (ok_s1) l2_normalize(s1.data(), D_HID);
                    float vs1 = ok_s1 ? val_port.eval(s1.data()) : 0.0f;
                    float v1 = val_port.eval(h1.data());
                    if (std::fabs(v1) >= 0.25f) {
                        consolidate_pair(h0.data(), h1.data(), g.data(), 0.20f);
                    } else if (ok_s1 && std::fabs(vs1) >= 0.25f) {
                        consolidate_pair(h0.data(), s1.data(), g.data(), 0.20f);
                    } else {
                        matvec_g(W_fast, h1.data(), g.data(), h2.data());
                        bool ok2 = (vec_norm(h2.data(), D_HID) >= 0.10f);
                        if (ok2) {
                            l2_normalize(h2.data(), D_HID);
                            if (use_ca3_cleanup && !use_thermal_probe) {
                                std::array<float, D_HID> hc{};
                                if (ca3_cleanup(h2.data(), g.data(), hc.data(), 3)) h2 = hc;
                            }
                        }
                        float v2 = ok2 ? val_port.eval(h2.data()) : 0.0f;
                        if (ok2 && std::fabs(v2) >= 0.25f) {
                            consolidate_pair(h0.data(), h2.data(), g.data(), 0.20f);
                        } else if (ok2) {
                            matvec_g(W_fast, h2.data(), g.data(), h3.data());
                            bool ok3 = (vec_norm(h3.data(), D_HID) >= 0.10f);
                            if (ok3) {
                                l2_normalize(h3.data(), D_HID);
                                if (use_ca3_cleanup && !use_thermal_probe) {
                                    std::array<float, D_HID> hc{};
                                    if (ca3_cleanup(h3.data(), g.data(), hc.data(), 3)) h3 = hc;
                                }
                            }
                            float v3 = ok3 ? val_port.eval(h3.data()) : 0.0f;
                            if (ok3 && std::fabs(v3) >= 0.25f) {
                                consolidate_pair(h0.data(), h3.data(), g.data(), 0.20f);
                            }
                        }
                    }
                }
            }

            if (std::fabs(v0) >= 0.25f) {
                std::array<float, D_HID> h_up1{}, fwd_chk1{};
                matvec_g(W_back, h0.data(), g.data(), h_up1.data());
                if (vec_norm(h_up1.data(), D_HID) >= 0.18f) {
                    l2_normalize(h_up1.data(), D_HID);
                    if (use_ca3_cleanup && !use_thermal_probe) {
                        std::array<float, D_HID> hc{};
                        if (ca3_cleanup(h_up1.data(), g.data(), hc.data(), 3)) h_up1 = hc;
                    }
                    matvec_g(W_fast, h_up1.data(), g.data(), fwd_chk1.data());
                    if (cosine_sim(fwd_chk1.data(), h0.data(), D_HID) >= 0.22f) {
                        consolidate_pair(h_up1.data(), h0.data(), g.data(), 0.18f);
                        std::array<float, D_SPARSE> sp_up{};
                        encode_sparse(h_up1.data(), g.data(), sp_up.data());
                        for (int i = 0; i < D_SPARSE; ++i) {
                            if (sp_up[i] > 1e-4f) {
                                u_excit[i] = clampf(u_excit[i] + 0.35f * sp_up[i], 0.0f, 2.5f);
                                h_hab[i] *= 0.70f;
                            }
                        }
                        std::array<float, D_HID> h_up2{}, fwd_chk2{};
                        matvec_g(W_back, h_up1.data(), g.data(), h_up2.data());
                        if (vec_norm(h_up2.data(), D_HID) >= 0.18f) {
                            l2_normalize(h_up2.data(), D_HID);
                            if (use_ca3_cleanup && !use_thermal_probe) {
                                std::array<float, D_HID> hc{};
                                if (ca3_cleanup(h_up2.data(), g.data(), hc.data(), 3)) h_up2 = hc;
                            }
                            matvec_g(W_fast, h_up2.data(), g.data(), fwd_chk2.data());
                            if (cosine_sim(fwd_chk2.data(), h_up1.data(), D_HID) >= 0.14f) {
                                consolidate_pair(h_up2.data(), h0.data(), g.data(), 0.16f);
                                std::array<float, D_SPARSE> sp_up2{};
                                encode_sparse(h_up2.data(), g.data(), sp_up2.data());
                                for (int i = 0; i < D_SPARSE; ++i) {
                                    if (sp_up2[i] > 1e-4f) {
                                        u_excit[i] = clampf(u_excit[i] + 0.35f * sp_up2[i], 0.0f, 2.5f);
                                        h_hab[i] *= 0.70f;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for (int i = 0; i < D_SPARSE; ++i) {
                if (sp[i] > 1e-4f) {
                    h_hab[i] = clampf(h_hab[i] + 0.50f * sp[i], 0.0f, 3.0f);
                    u_excit[i] *= (1.0f - 0.18f * sp[i]);
                }
            }
        }
    }

    ReverseProbe probe_reverse_cascade(const float* x_leaf) const override {
        ReverseProbe rp{};
        std::array<float, D_HID> z0{}, g{};
        proj_in(x_leaf, z0.data());
        amb_gate(amb_trace.data(), g.data());

        matvec_g(W_back, z0.data(), g.data(), rp.z_m1.data());
        if (vec_norm(rp.z_m1.data(), D_HID) >= 0.12f) {
            l2_normalize(rp.z_m1.data(), D_HID);
            if (use_ca3_cleanup) {
                std::array<float, D_HID> hc{};
                if (ca3_cleanup(rp.z_m1.data(), g.data(), hc.data(), 4)) rp.z_m1 = hc;
            }
            rp.ok1 = true;
        }
        if (rp.ok1) {
            matvec_g(W_back, rp.z_m1.data(), g.data(), rp.z_m2.data());
            if (vec_norm(rp.z_m2.data(), D_HID) >= 0.12f) {
                l2_normalize(rp.z_m2.data(), D_HID);
                if (use_ca3_cleanup) {
                    std::array<float, D_HID> hc{};
                    if (ca3_cleanup(rp.z_m2.data(), g.data(), hc.data(), 4)) rp.z_m2 = hc;
                }
                rp.ok2 = true;
            }
        }
        return rp;
    }

    float predict_valence(const float* x_stim, int /*stim_cls*/, int /*ctx_id*/) const override {
        std::array<float, D_HID> h{}, g{};
        proj_in(x_stim, h.data());
        amb_gate(amb_trace.data(), g.data());

        wake_queries++;
        if (reverse_mode) {
            // 1-step amortized wake: P_in + W_ctx + P_sp + w_val_sp
            uint64_t macs = static_cast<uint64_t>(D_HID) * D_IN +
                            static_cast<uint64_t>(D_HID) * D_HID +
                            static_cast<uint64_t>(D_SPARSE) * D_HID + D_SPARSE;
            wake_macs_sum += macs;
            return eval_val_slow(h.data(), g.data());
        } else {
            std::array<float, D_HID> ps{};
            matvec_g(W_slow, h.data(), g.data(), ps.data());
            uint64_t macs = static_cast<uint64_t>(D_HID) * D_IN + 2ULL * D_HID * D_HID + 2ULL * D_HID;
            wake_macs_sum += macs;
            return val_port.eval(ps.data());
        }
    }

    double mean_wake_macs_per_query() const override {
        uint64_t def_macs = reverse_mode
            ? (static_cast<uint64_t>(D_HID) * D_IN + static_cast<uint64_t>(D_HID) * D_HID +
               static_cast<uint64_t>(D_SPARSE) * D_HID + D_SPARSE)
            : (static_cast<uint64_t>(D_HID) * D_IN + 2ULL * D_HID * D_HID + 2ULL * D_HID);
        return wake_queries > 0 ? static_cast<double>(wake_macs_sum) / wake_queries
                                : static_cast<double>(def_macs);
    }

    void reset_wake_stats() const override {
        wake_queries = 0;
        wake_macs_sum = 0;
    }

    bool check_finite_runtime() const override {
        return all_finite(P_in) && all_finite(P_amb) && all_finite(W_ctx) && all_finite(P_sp) &&
               all_finite(W_fast) && all_finite(W_slow) && all_finite(W_back) && all_finite(w_val_sp) &&
               all_finite(J_sparse) && all_finite(W_auto) && all_finite(Dec_sp) &&
               all_finite(u_excit) && all_finite(e_val) && all_finite(h_hab) &&
               all_finite(amb_trace) && val_port.check_finite();
    }
};

// ============================================================================
// 5 & 6. MultiHopPredAgent (ONLINE_ONLY vs ROLLOUT_TEST)
// ============================================================================
class MultiHopPredAgent : public ISilentInsightAgent {
public:
    bool test_time_rollout;
    std::vector<float> P_vis, W_hop1, W_hop2;
    ValencePort val_port;
    mutable uint64_t wake_queries = 0;
    mutable uint64_t wake_macs_sum = 0;

    MultiHopPredAgent(uint64_t seed, bool rollout) : test_time_rollout(rollout) {
        P_vis = make_ortho_matrix(D_HID, D_IN, seed ^ 0x4111ULL);
        W_hop1.assign(D_HID * D_HID, 0.0f);
        W_hop2.assign(D_HID * D_HID, 0.0f);
    }

    void proj_vis(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_vis[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void project_hid(const float* x, float* h) const override {
        proj_vis(x, h);
    }

    void sense_ambient(const float* /*x_amb*/) override {}

    void observe_transition(const float* x_src, const float* x_dst, float v_ext,
                            int /*src_cls*/, int /*dst_cls*/, int /*ctx_id*/) override {
        std::array<float, D_HID> hs{}, hd{}, p1{}, p2{};
        proj_vis(x_src, hs.data());
        proj_vis(x_dst, hd.data());
        bool is_terminal = (std::fabs(v_ext) > 0.5f);
        if (is_terminal) val_port.observe(hs.data(), v_ext);

        for (int i = 0; i < D_HID; ++i) {
            p1[i] = dot_vec(&W_hop1[i * D_HID], hs.data(), D_HID);
            p2[i] = dot_vec(&W_hop2[i * D_HID], hs.data(), D_HID);
        }
        if (!is_terminal) {
            std::array<float, D_HID> roll2{};
            for (int i = 0; i < D_HID; ++i) roll2[i] = dot_vec(&W_hop1[i * D_HID], p1.data(), D_HID);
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

    void step_silent_tick() override {}

    ReverseProbe probe_reverse_cascade(const float* /*x_leaf*/) const override {
        return ReverseProbe{};
    }

    float predict_valence(const float* x_stim, int /*stim_cls*/, int /*ctx_id*/) const override {
        std::array<float, D_HID> h{}, p1{}, p2{}, p3{};
        proj_vis(x_stim, h.data());
        uint64_t mv = static_cast<uint64_t>(D_HID) * D_HID;
        wake_queries++;
        wake_macs_sum += static_cast<uint64_t>(D_HID) * D_IN + 3ULL * mv + 6ULL * D_HID;

        if (!test_time_rollout) {
            for (int i = 0; i < D_HID; ++i) {
                p1[i] = dot_vec(&W_hop1[i * D_HID], h.data(), D_HID);
                p2[i] = dot_vec(&W_hop2[i * D_HID], h.data(), D_HID);
            }
            std::array<float, D_HID> p_roll{}, comb{};
            for (int i = 0; i < D_HID; ++i) p_roll[i] = dot_vec(&W_hop1[i * D_HID], p1.data(), D_HID);
            for (int i = 0; i < D_HID; ++i) comb[i] = 0.5f * p1[i] + 0.35f * p2[i] + 0.15f * p_roll[i];
            return val_port.eval(comb.data());
        } else {
            for (int i = 0; i < D_HID; ++i) p1[i] = dot_vec(&W_hop1[i * D_HID], h.data(), D_HID);
            float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (vec_norm(p1.data(), D_HID) > 1e-4f) {
                l2_normalize(p1.data(), D_HID);
                v1 = val_port.eval(p1.data());
                for (int i = 0; i < D_HID; ++i) p2[i] = dot_vec(&W_hop1[i * D_HID], p1.data(), D_HID);
                if (vec_norm(p2.data(), D_HID) > 1e-4f) {
                    l2_normalize(p2.data(), D_HID);
                    v2 = val_port.eval(p2.data());
                    for (int i = 0; i < D_HID; ++i) p3[i] = dot_vec(&W_hop1[i * D_HID], p2.data(), D_HID);
                    if (vec_norm(p3.data(), D_HID) > 1e-4f) {
                        l2_normalize(p3.data(), D_HID);
                        v3 = val_port.eval(p3.data());
                    }
                }
            }
            float best = v1;
            if (std::fabs(v2) > std::fabs(best)) best = v2;
            if (std::fabs(v3) > std::fabs(best)) best = v3;
            return best;
        }
    }

    double mean_wake_macs_per_query() const override {
        uint64_t mv = static_cast<uint64_t>(D_HID) * D_HID;
        return wake_queries > 0 ? static_cast<double>(wake_macs_sum) / wake_queries
                                : static_cast<double>(static_cast<uint64_t>(D_HID) * D_IN + 3ULL * mv + 6ULL * D_HID);
    }

    void reset_wake_stats() const override {
        wake_queries = 0;
        wake_macs_sum = 0;
    }

    bool check_finite_runtime() const override {
        return all_finite(P_vis) && all_finite(W_hop1) && all_finite(W_hop2) && val_port.check_finite();
    }
};

// ============================================================================
// Factory & Evaluation Harness
// ============================================================================
static std::unique_ptr<ISilentInsightAgent> make_agent(const std::string& arm, uint64_t seed) {
    if (arm == "CEF_REVERSE_RIPPLE_CA3")      return std::make_unique<DendriticCEFReverse>(seed, false, true,  true);
    if (arm == "CEF_REVERSE_NO_CA3")          return std::make_unique<DendriticCEFReverse>(seed, false, false, true);
    if (arm == "CEF_FORWARD_RIPPLE_CA3")      return std::make_unique<DendriticCEFReverse>(seed, false, true,  false);
    if (arm == "CEF_REVERSE_SHAM_SILENCE")    return std::make_unique<DendriticCEFReverse>(seed, true,  true,  true);
    if (arm == "MULTI_HOP_PRED_ROLLOUT_TEST") return std::make_unique<MultiHopPredAgent>(seed, true);
    if (arm == "MULTI_HOP_PRED_ONLINE_ONLY")  return std::make_unique<MultiHopPredAgent>(seed, false);
    throw std::runtime_error("Unknown arm: " + arm);
}

struct E19Metrics {
    double h2_single = 0.0;
    double h2_collage = 0.0;
    double h2_rev = 0.0;
    double h3_single = 0.0;
    double h3_collage = 0.0;
    double h3_rev = 0.0;
    double branch_acc = 0.0;
    double rev_snr1 = 0.0;
    double rev_snr2 = 0.0;
    double wake_macs = 0.0;
    bool all_finite_ok = true;
};

struct WorldHelper {
    const ClipBank& img;
    const CompBank& comp;
    std::mt19937_64 rng;

    WorldHelper(const ClipBank& ib, const CompBank& cb, uint64_t seed)
        : img(ib), comp(cb), rng(seed) {}

    const float* sample_train_single(int role) {
        const auto& v = img.train_vecs[role];
        return v[rng() % v.size()].data();
    }

    const float* sample_train_comp_or_single(int fg, int bg) {
        std::vector<const float*> cands;
        for (const auto& it : comp.items) {
            if (it.is_train && it.fg == fg && it.bg == bg) cands.push_back(it.vec.data());
        }
        if (!cands.empty() && (rng() % 100) < 60) return cands[rng() % cands.size()];
        return sample_train_single(fg);
    }

    std::vector<const float*> get_test_singles(int role, size_t max_n = 12) {
        std::vector<const float*> out;
        for (const auto& v : img.test_vecs[role]) {
            out.push_back(v.data());
            if (out.size() >= max_n) break;
        }
        return out;
    }

    std::vector<const float*> get_test_comps(int fg, int bg) {
        std::vector<const float*> out;
        for (const auto& it : comp.items) {
            if (!it.is_train && it.fg == fg && it.bg == bg) out.push_back(it.vec.data());
        }
        return out;
    }

    std::array<float, D_IN> make_ambient(int bg_role) {
        const float* base = sample_train_single(bg_role);
        std::array<float, D_IN> out{};
        std::normal_distribution<float> nd(0.0f, 0.02f);
        for (int d = 0; d < D_IN; ++d) out[d] = base[d] + nd(rng);
        l2_normalize(out.data(), D_IN);
        return out;
    }

    std::array<float, D_HID> compute_role_centroid_hid(const ISilentInsightAgent& ag, int role) const {
        std::array<float, D_HID> cent{};
        std::array<float, D_HID> tmp{};
        const auto& vecs = img.train_vecs[role];
        for (const auto& v : vecs) {
            ag.project_hid(v.data(), tmp.data());
            for (int i = 0; i < D_HID; ++i) cent[i] += tmp[i];
        }
        l2_normalize(cent.data(), D_HID);
        return cent;
    }
};

static double eval_binary_acc(const ISilentInsightAgent& ag, const std::vector<const float*>& pos_vecs,
                              const std::vector<const float*>& neg_vecs, int pos_cls, int neg_cls, int ctx_id) {
    double ok = 0.0;
    int tot = 0;
    for (const float* v : pos_vecs) {
        float p = ag.predict_valence(v, pos_cls, ctx_id);
        if (std::fabs(p) <= 1e-6f) ok += 0.5;
        else if (p > 0.0f) ok += 1.0;
        tot++;
    }
    for (const float* v : neg_vecs) {
        float p = ag.predict_valence(v, neg_cls, ctx_id);
        if (std::fabs(p) <= 1e-6f) ok += 0.5;
        else if (p < 0.0f) ok += 1.0;
        tot++;
    }
    return tot > 0 ? ok / tot : 0.5;
}

static E19Metrics run_seed(const ClipBank& img, const CompBank& comp,
                           const std::string& arm, uint64_t seed, int k_silence) {
    E19Metrics m{};

    std::mt19937_64 prng(seed ^ 0xE19A00ULL);
    std::array<int, N_ROLES> perm = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::shuffle(perm.begin(), perm.end(), prng);

    double macs_sum = 0.0;
    int macs_cnt = 0;

    // ------------------------------------------------------------------------
    // Sub-protocol A: 2-Hop + Revaluation (H2_SINGLE, H2_COLLAGE, H2_REV)
    // ------------------------------------------------------------------------
    {
        auto ag = make_agent(arm, seed ^ 0x101ULL);
        WorldHelper wh(img, comp, seed ^ 0x201ULL);
        int Yp = perm[0], Yn = perm[1];
        int A0 = perm[2], B0 = perm[3], A1 = perm[4], B1 = perm[5], BG = perm[6];

        auto amb = wh.make_ambient(BG);
        for (int i = 0; i < 4; ++i) ag->sense_ambient(amb.data());

        for (int rep = 0; rep < 12; ++rep) {
            ag->observe_transition(wh.sample_train_comp_or_single(A0, BG), wh.sample_train_single(B0), 0.0f, A0, B0, 0);
            ag->observe_transition(wh.sample_train_comp_or_single(A1, BG), wh.sample_train_single(B1), 0.0f, A1, B1, 0);
        }
        for (int rep = 0; rep < 12; ++rep) {
            ag->observe_transition(wh.sample_train_single(B0), wh.sample_train_single(Yp), +1.0f, B0, Yp, 0);
            ag->observe_transition(wh.sample_train_single(B1), wh.sample_train_single(Yn), -1.0f, B1, Yn, 0);
        }
        for (int t = 0; t < k_silence; ++t) ag->step_silent_tick();

        ag->reset_wake_stats();
        auto a0_s = wh.get_test_singles(A0), a1_s = wh.get_test_singles(A1);
        auto a0_c = wh.get_test_comps(A0, BG), a1_c = wh.get_test_comps(A1, BG);
        m.h2_single = eval_binary_acc(*ag, a0_s, a1_s, A0, A1, 0);
        m.h2_collage = eval_binary_acc(*ag, a0_c, a1_c, A0, A1, 0);

        for (int rep = 0; rep < 14; ++rep) {
            ag->observe_transition(wh.sample_train_single(B0), wh.sample_train_single(Yn), -1.0f, B0, Yn, 0);
            ag->observe_transition(wh.sample_train_single(B1), wh.sample_train_single(Yp), +1.0f, B1, Yp, 0);
        }
        for (int t = 0; t < k_silence; ++t) ag->step_silent_tick();

        m.h2_rev = eval_binary_acc(*ag, a1_s, a0_s, A1, A0, 0);
        macs_sum += ag->mean_wake_macs_per_query();
        macs_cnt++;
        m.all_finite_ok = m.all_finite_ok && ag->check_finite_runtime();
    }

    // ------------------------------------------------------------------------
    // Sub-protocol B: 3-Hop + Revaluation (H3_SINGLE, H3_COLLAGE, H3_REV) + Reverse Ripple SNR
    // ------------------------------------------------------------------------
    {
        auto ag = make_agent(arm, seed ^ 0x301ULL);
        WorldHelper wh(img, comp, seed ^ 0x401ULL);
        int Yp = perm[0], Yn = perm[1];
        int A0 = perm[2], B0 = perm[3], C0 = perm[4];
        int A1 = perm[5], B1 = perm[6], C1 = perm[7], BG = perm[8];

        auto amb = wh.make_ambient(BG);
        for (int i = 0; i < 4; ++i) ag->sense_ambient(amb.data());

        struct EdgeItem { int s, d; bool use_comp; };
        std::vector<EdgeItem> edges;
        for (int rep = 0; rep < 12; ++rep) {
            edges.push_back({A0, B0, true});
            edges.push_back({B0, C0, false});
            edges.push_back({A1, B1, true});
            edges.push_back({B1, C1, false});
        }
        std::shuffle(edges.begin(), edges.end(), wh.rng);
        for (const auto& e : edges) {
            const float* xs = e.use_comp ? wh.sample_train_comp_or_single(e.s, BG) : wh.sample_train_single(e.s);
            ag->observe_transition(xs, wh.sample_train_single(e.d), 0.0f, e.s, e.d, 0);
        }

        for (int rep = 0; rep < 12; ++rep) {
            ag->observe_transition(wh.sample_train_single(C0), wh.sample_train_single(Yp), +1.0f, C0, Yp, 0);
            ag->observe_transition(wh.sample_train_single(C1), wh.sample_train_single(Yn), -1.0f, C1, Yn, 0);
        }

        for (int t = 0; t < k_silence; ++t) ag->step_silent_tick();

        // Measure backward-ripple prototype cosine fidelity (REV_SNR1: C->B, REV_SNR2: C->B->A)
        auto cent_A0 = wh.compute_role_centroid_hid(*ag, A0);
        auto cent_B0 = wh.compute_role_centroid_hid(*ag, B0);
        auto cent_A1 = wh.compute_role_centroid_hid(*ag, A1);
        auto cent_B1 = wh.compute_role_centroid_hid(*ag, B1);

        auto c0_s = wh.get_test_singles(C0), c1_s = wh.get_test_singles(C1);
        double rs1_sum = 0.0, rs2_sum = 0.0;
        int snr_n = 0;
        for (const float* v : c0_s) {
            auto rp = ag->probe_reverse_cascade(v);
            if (rp.ok1) rs1_sum += cosine_sim(rp.z_m1.data(), cent_B0.data(), D_HID);
            if (rp.ok2) rs2_sum += cosine_sim(rp.z_m2.data(), cent_A0.data(), D_HID);
            snr_n++;
        }
        for (const float* v : c1_s) {
            auto rp = ag->probe_reverse_cascade(v);
            if (rp.ok1) rs1_sum += cosine_sim(rp.z_m1.data(), cent_B1.data(), D_HID);
            if (rp.ok2) rs2_sum += cosine_sim(rp.z_m2.data(), cent_A1.data(), D_HID);
            snr_n++;
        }
        if (snr_n > 0) {
            m.rev_snr1 = rs1_sum / snr_n;
            m.rev_snr2 = rs2_sum / snr_n;
        }

        ag->reset_wake_stats();
        auto a0_s = wh.get_test_singles(A0), a1_s = wh.get_test_singles(A1);
        auto a0_c = wh.get_test_comps(A0, BG), a1_c = wh.get_test_comps(A1, BG);

        m.h3_single = eval_binary_acc(*ag, a0_s, a1_s, A0, A1, 0);
        m.h3_collage = eval_binary_acc(*ag, a0_c, a1_c, A0, A1, 0);

        for (int rep = 0; rep < 14; ++rep) {
            ag->observe_transition(wh.sample_train_single(C0), wh.sample_train_single(Yn), -1.0f, C0, Yn, 0);
            ag->observe_transition(wh.sample_train_single(C1), wh.sample_train_single(Yp), +1.0f, C1, Yp, 0);
        }
        for (int t = 0; t < k_silence; ++t) ag->step_silent_tick();

        m.h3_rev = eval_binary_acc(*ag, a1_s, a0_s, A1, A0, 0);
        macs_sum += ag->mean_wake_macs_per_query();
        macs_cnt++;
        m.all_finite_ok = m.all_finite_ok && ag->check_finite_runtime();
    }

    // ------------------------------------------------------------------------
    // Sub-protocol C: Branching / Conflicting Chains (BRANCH_ACC)
    // ------------------------------------------------------------------------
    {
        auto ag = make_agent(arm, seed ^ 0x501ULL);
        WorldHelper wh(img, comp, seed ^ 0x601ULL);
        int Yp = perm[0], Yn = perm[1];
        int A = perm[2], B1 = perm[3], B2 = perm[4], BG1 = perm[5], BG2 = perm[6];

        for (int blk = 0; blk < 6; ++blk) {
            auto amb1 = wh.make_ambient(BG1);
            for (int i = 0; i < 4; ++i) ag->sense_ambient(amb1.data());
            for (int rep = 0; rep < 2; ++rep) {
                ag->observe_transition(wh.sample_train_comp_or_single(A, BG1), wh.sample_train_single(B1), 0.0f, A, B1, 1);
            }
            auto amb2 = wh.make_ambient(BG2);
            for (int i = 0; i < 4; ++i) ag->sense_ambient(amb2.data());
            for (int rep = 0; rep < 2; ++rep) {
                ag->observe_transition(wh.sample_train_comp_or_single(A, BG2), wh.sample_train_single(B2), 0.0f, A, B2, 2);
            }
        }
        for (int blk = 0; blk < 6; ++blk) {
            auto amb1 = wh.make_ambient(BG1);
            for (int i = 0; i < 4; ++i) ag->sense_ambient(amb1.data());
            for (int rep = 0; rep < 2; ++rep) {
                ag->observe_transition(wh.sample_train_single(B1), wh.sample_train_single(Yp), +1.0f, B1, Yp, 1);
            }
            auto amb2 = wh.make_ambient(BG2);
            for (int i = 0; i < 4; ++i) ag->sense_ambient(amb2.data());
            for (int rep = 0; rep < 2; ++rep) {
                ag->observe_transition(wh.sample_train_single(B2), wh.sample_train_single(Yn), -1.0f, B2, Yn, 2);
            }
        }
        for (int t = 0; t < k_silence; ++t) ag->step_silent_tick();

        ag->reset_wake_stats();
        double ok = 0.0;
        int tot = 0;
        auto amb1 = wh.make_ambient(BG1);
        for (int i = 0; i < 4; ++i) ag->sense_ambient(amb1.data());
        for (const float* v : wh.get_test_comps(A, BG1)) {
            float p = ag->predict_valence(v, A, 1);
            if (std::fabs(p) <= 1e-6f) ok += 0.5;
            else if (p > 0.0f) ok += 1.0;
            tot++;
        }
        auto amb2 = wh.make_ambient(BG2);
        for (int i = 0; i < 4; ++i) ag->sense_ambient(amb2.data());
        for (const float* v : wh.get_test_comps(A, BG2)) {
            float p = ag->predict_valence(v, A, 2);
            if (std::fabs(p) <= 1e-6f) ok += 0.5;
            else if (p < 0.0f) ok += 1.0;
            tot++;
        }
        m.branch_acc = tot > 0 ? ok / tot : 0.5;
        macs_sum += ag->mean_wake_macs_per_query();
        macs_cnt++;
        m.all_finite_ok = m.all_finite_ok && ag->check_finite_runtime();
    }

    m.wake_macs = macs_cnt > 0 ? macs_sum / macs_cnt : 0.0;
    return m;
}

} // namespace so10e19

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
    uint64_t seed_start = 211901;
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

    so10e19::ClipBank img_bank, txt_bank;
    so10e19::CompBank comp_bank;
    img_bank.load_fail_closed(data_dir + "/pixel_single_zca.bin", so10e19::PINNED_SINGLE_SHA);
    comp_bank.load_fail_closed(data_dir + "/pixel_comp_zca.bin", so10e19::PINNED_COMP_SHA);
    txt_bank.load_fail_closed(data_dir + "/pixel_text_zca.bin", so10e19::PINNED_TXT_SHA);

    std::vector<int> k_values = {0, 8, 24, 64};
    std::vector<std::string> arms = {
        "CEF_REVERSE_RIPPLE_CA3",
        "CEF_REVERSE_NO_CA3",
        "CEF_FORWARD_RIPPLE_CA3",
        "CEF_REVERSE_SHAM_SILENCE",
        "MULTI_HOP_PRED_ROLLOUT_TEST",
        "MULTI_HOP_PRED_ONLINE_ONLY"
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E19_REVERSE_RIPPLE_CREDIT\",\n";
    js << "  \"n_seeds\": " << n_seeds << ",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"pixel_single_sha256\": \"" << img_bank.sha256 << "\",\n";
    js << "  \"pixel_comp_sha256\": \"" << comp_bank.sha256 << "\",\n";
    js << "  \"pixel_text_sha256\": \"" << txt_bank.sha256 << "\",\n";
    js << "  \"k_values\": [0, 8, 24, 64],\n";
    js << "  \"by_k\": {\n";

    std::printf("SO10 E19 Foster-Wilson Reverse Ripple Credit | n_seeds=%d (%llu..%llu)\n",
                n_seeds, static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1));
    std::printf("SHA256 single=%s\n", img_bank.sha256.c_str());

    for (size_t ki = 0; ki < k_values.size(); ++ki) {
        int K = k_values[ki];
        std::printf("\n=== SILENCE DURATION K = %d ===\n", K);
        std::printf("%-28s | H2_SGL  H2_COL  H2_REV | H3_SGL  H3_COL  H3_REV | BRANCH | REV_SNR1 REV_SNR2 | MACs     | FIN\n", "ARM");
        std::printf("-----------------------------+------------------------+------------------------+--------+-------------------+----------+----\n");

        js << "    \"" << K << "\": {\n";
        std::map<std::string, std::vector<so10e19::E19Metrics>> all_runs;

        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            std::vector<double> v_h2s, v_h2c, v_h2r, v_h3s, v_h3c, v_h3r, v_br;
            std::vector<double> v_rs1, v_rs2, v_macs;
            bool fin_ok = true;

            for (int s = 0; s < n_seeds; ++s) {
                auto r = so10e19::run_seed(img_bank, comp_bank, arm, seed_start + s, K);
                all_runs[arm].push_back(r);
                v_h2s.push_back(r.h2_single);
                v_h2c.push_back(r.h2_collage);
                v_h2r.push_back(r.h2_rev);
                v_h3s.push_back(r.h3_single);
                v_h3c.push_back(r.h3_collage);
                v_h3r.push_back(r.h3_rev);
                v_br.push_back(r.branch_acc);
                v_rs1.push_back(r.rev_snr1);
                v_rs2.push_back(r.rev_snr2);
                v_macs.push_back(r.wake_macs);
                fin_ok = fin_ok && r.all_finite_ok;
            }
            if (!fin_ok) {
                throw std::runtime_error("FAIL-CLOSED: Non-finite state detected in arm " + arm);
            }

            auto s_h2s = calc_stats(v_h2s), s_h2c = calc_stats(v_h2c), s_h2r = calc_stats(v_h2r);
            auto s_h3s = calc_stats(v_h3s), s_h3c = calc_stats(v_h3c), s_h3r = calc_stats(v_h3r);
            auto s_br  = calc_stats(v_br);
            auto s_rs1 = calc_stats(v_rs1), s_rs2 = calc_stats(v_rs2);
            auto s_mac = calc_stats(v_macs);

            std::printf("%-28s | %.4f  %.4f  %.4f | %.4f  %.4f  %.4f | %.4f | %.4f   %.4f   | %8.0f | %s\n",
                        arm.c_str(), s_h2s.mean, s_h2c.mean, s_h2r.mean,
                        s_h3s.mean, s_h3c.mean, s_h3r.mean, s_br.mean,
                        s_rs1.mean, s_rs2.mean, s_mac.mean, fin_ok ? "OK" : "FAIL");

            js << "      \"" << arm << "\": {\n";
            js << "        \"h2_single\": {\"mean\": " << s_h2s.mean << ", \"sd\": " << s_h2s.sd << "},\n";
            js << "        \"h2_collage\": {\"mean\": " << s_h2c.mean << ", \"sd\": " << s_h2c.sd << "},\n";
            js << "        \"h2_rev\": {\"mean\": " << s_h2r.mean << ", \"sd\": " << s_h2r.sd << "},\n";
            js << "        \"h3_single\": {\"mean\": " << s_h3s.mean << ", \"sd\": " << s_h3s.sd << "},\n";
            js << "        \"h3_collage\": {\"mean\": " << s_h3c.mean << ", \"sd\": " << s_h3c.sd << "},\n";
            js << "        \"h3_rev\": {\"mean\": " << s_h3r.mean << ", \"sd\": " << s_h3r.sd << "},\n";
            js << "        \"branch_acc\": {\"mean\": " << s_br.mean << ", \"sd\": " << s_br.sd << "},\n";
            js << "        \"rev_snr1\": {\"mean\": " << s_rs1.mean << ", \"sd\": " << s_rs1.sd << "},\n";
            js << "        \"rev_snr2\": {\"mean\": " << s_rs2.mean << ", \"sd\": " << s_rs2.sd << "},\n";
            js << "        \"wake_macs\": {\"mean\": " << s_mac.mean << ", \"sd\": " << s_mac.sd << "},\n";
            js << "        \"all_finite\": " << (fin_ok ? "true" : "false") << ",\n";
            js << "        \"per_seed\": [";
            for (int s = 0; s < n_seeds; ++s) {
                const auto& r = all_runs[arm][s];
                js << "{\"seed\": " << (seed_start + s)
                   << ", \"h2_single\": " << r.h2_single
                   << ", \"h2_collage\": " << r.h2_collage
                   << ", \"h2_rev\": " << r.h2_rev
                   << ", \"h3_single\": " << r.h3_single
                   << ", \"h3_collage\": " << r.h3_collage
                   << ", \"h3_rev\": " << r.h3_rev
                   << ", \"branch_acc\": " << r.branch_acc
                   << ", \"rev_snr1\": " << r.rev_snr1
                   << ", \"rev_snr2\": " << r.rev_snr2
                   << ", \"wake_macs\": " << r.wake_macs << "}";
                if (s + 1 < n_seeds) js << ", ";
            }
            js << "]\n      }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }

        const auto& base_runs = all_runs["CEF_REVERSE_RIPPLE_CA3"];
        std::printf("\n  Paired diffs (CEF_REVERSE_RIPPLE_CA3 - arm) at K=%d:\n", K);
        js << "    ,\"paired_diffs_vs_reverse_ca3\": {\n";
        bool first_diff = true;
        for (const auto& arm : arms) {
            if (arm == "CEF_REVERSE_RIPPLE_CA3") continue;
            const auto& cmp_runs = all_runs[arm];
            std::vector<double> d_h2s, d_h2c, d_h2r, d_h3s, d_h3c, d_h3r, d_br, d_rs1, d_rs2;
            for (int s = 0; s < n_seeds; ++s) {
                d_h2s.push_back(base_runs[s].h2_single - cmp_runs[s].h2_single);
                d_h2c.push_back(base_runs[s].h2_collage - cmp_runs[s].h2_collage);
                d_h2r.push_back(base_runs[s].h2_rev - cmp_runs[s].h2_rev);
                d_h3s.push_back(base_runs[s].h3_single - cmp_runs[s].h3_single);
                d_h3c.push_back(base_runs[s].h3_collage - cmp_runs[s].h3_collage);
                d_h3r.push_back(base_runs[s].h3_rev - cmp_runs[s].h3_rev);
                d_br.push_back(base_runs[s].branch_acc - cmp_runs[s].branch_acc);
                d_rs1.push_back(base_runs[s].rev_snr1 - cmp_runs[s].rev_snr1);
                d_rs2.push_back(base_runs[s].rev_snr2 - cmp_runs[s].rev_snr2);
            }
            auto sd_h2s = calc_stats(d_h2s), sd_h2c = calc_stats(d_h2c), sd_h2r = calc_stats(d_h2r);
            auto sd_h3s = calc_stats(d_h3s), sd_h3c = calc_stats(d_h3c), sd_h3r = calc_stats(d_h3r);
            auto sd_br  = calc_stats(d_br);
            auto sd_rs1 = calc_stats(d_rs1), sd_rs2 = calc_stats(d_rs2);
            std::printf("    vs %-26s | H2_SGL %+.4f H3_SGL %+.4f H3_REV %+.4f | BR %+.4f | RSNR2 %+.4f\n",
                        arm.c_str(), sd_h2s.mean, sd_h3s.mean, sd_h3r.mean, sd_br.mean, sd_rs2.mean);
            if (!first_diff) js << ",\n";
            first_diff = false;
            js << "      \"" << arm << "\": {"
               << "\"h2_single\": {\"mean\": " << sd_h2s.mean << ", \"sd\": " << sd_h2s.sd << "}, "
               << "\"h2_collage\": {\"mean\": " << sd_h2c.mean << ", \"sd\": " << sd_h2c.sd << "}, "
               << "\"h2_rev\": {\"mean\": " << sd_h2r.mean << ", \"sd\": " << sd_h2r.sd << "}, "
               << "\"h3_single\": {\"mean\": " << sd_h3s.mean << ", \"sd\": " << sd_h3s.sd << "}, "
               << "\"h3_collage\": {\"mean\": " << sd_h3c.mean << ", \"sd\": " << sd_h3c.sd << "}, "
               << "\"h3_rev\": {\"mean\": " << sd_h3r.mean << ", \"sd\": " << sd_h3r.sd << "}, "
               << "\"branch_acc\": {\"mean\": " << sd_br.mean << ", \"sd\": " << sd_br.sd << "}, "
               << "\"rev_snr1\": {\"mean\": " << sd_rs1.mean << ", \"sd\": " << sd_rs1.sd << "}, "
               << "\"rev_snr2\": {\"mean\": " << sd_rs2.mean << ", \"sd\": " << sd_rs2.sd << "}}";
        }
        js << "\n    }\n";
        js << "    }" << (ki + 1 < k_values.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nWrote %s\n", out_path.c_str());
    }
    return 0;
}
