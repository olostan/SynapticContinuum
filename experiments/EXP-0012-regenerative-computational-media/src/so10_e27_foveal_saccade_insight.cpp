// EXP-0012 SO-10 Epoch 27 (Wave 7): Active Foveal Saccadic Attention on Real 64x64 RGB
// Multi-Object CIFAR-10 Collages: Cracking the 75%-BG Collage Ceiling via Uncertainty-Driven
// Foveal Glimpses (ZERO Foreground Position Oracle!)
//
// Scientific Hypothesis:
//   In Epoch 24, unsupervised local IT-cortex + list-free CEF + W_back cracked 1-step silent
//   3-hop insight on single objects (H3_SGL=0.7083), but cluttered multi-object pixel collages
//   collapsed toward chance (IT_COL_SINGLE_COS=0.049, H3_COL=0.500).
//   Real living visual organisms do NOT passively encode a cluttered scene in one global glance;
//   when global IT-cortex sharpness / valence confidence is low, they execute ACTIVE FOVEAL
//   SACCADES across spatial crops of the 64x64 RGB image (TL, TR, BL, BR — foreground placed at
//   a RANDOM quadrant with ZERO position oracle), bind the highest-salience/sharpness IT glimpse,
//   and predict 2-hop & 3-hop zero-shot valence (including after revaluation!).
//
// Required Arms:
//   1. ACTIVE_FOVEAL_IT_CEF_1STEP
//   2. ACTIVE_FOVEAL_IT_HYBRID_S1_S2
//   3. GLOBAL_ONLY_IT_CEF
//   4. RANDOM_GLIMPSE_IT_CEF
//   5. ACTIVE_FOVEAL_SHAM_SILENCE
//   6. MULTI_HOP_PRED_ROLLOUT_GLOBAL
//   7. MULTI_HOP_PRED_ROLLOUT_FOVEAL
//
// Build: g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e27_foveal_saccade_insight.cpp -o build/so10_e27_foveal_saccade_insight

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

namespace so10e27 {

constexpr int D_IN = 512;
constexpr int D_IT = 160;
constexpr int K_IT = 8;
constexpr int D_HID = 96;
constexpr int D_SPARSE = 256;
constexpr int K_SPARSE = 16;
constexpr int N_ROLES = 9;
constexpr int N_VIEWS = 5;  // 0: global 64x64, 1..4: TL/TR/BL/BR 36x36

static const std::string PINNED_SINGLE_SHA = "10cb0641cda808d84d2dedbfafba7688c6640d596e10239ce5ceb65d18848ea4";
static const std::string PINNED_COMP_SHA   = "4d0b8badba99007ddaa6c41d401bac8295af55d38db6b742a460062ffedf96b1";
static const std::string PINNED_TXT_SHA    = "7c1ad0c8369d31a93aa0838178228722d379402b9da4af619a5a530e144ffdf6";

enum class SaccadeMode {
    GLOBAL_ONLY,
    RANDOM_GLIMPSE,
    ACTIVE_FOVEAL
};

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
        ifs.read(reinterpret_cast<char*>(&n_tot), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
        if (dim != D_IN || n_tot <= 0) throw std::runtime_error("Invalid binary header in " + path);
        std::vector<float> buf(static_cast<size_t>(n_tot) * D_IN);
        std::vector<int32_t> labels(n_tot);
        std::vector<uint8_t> is_tr(n_tot);
        ifs.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(labels.data()), labels.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(is_tr.data()), is_tr.size() * sizeof(uint8_t));
        if (!ifs || !all_finite(buf)) throw std::runtime_error("Corrupt CLIP data in " + path);
        for (int i = 0; i < n_tot; ++i) {
            int lbl = labels[i];
            if (lbl < 0 || lbl >= N_ROLES) throw std::runtime_error("Label out of range in " + path);
            std::array<float, D_IN> v{};
            std::memcpy(v.data(), &buf[static_cast<size_t>(i) * D_IN], D_IN * sizeof(float));
            l2_normalize(v.data(), D_IN);
            if (is_tr[i]) train_vecs[lbl].push_back(v);
            else test_vecs[lbl].push_back(v);
        }
    }
};

struct GlimpseCompBank {
    struct Item {
        std::array<std::array<float, D_IN>, N_VIEWS> views;  // 0: global, 1..4: TL/TR/BL/BR
        int fg = -1;
        int bg = -1;
        int fg_quadrant = -1;  // Strictly for post-hoc FOREGROUND_LOCK_RATE evaluation; NEVER passed to agents!
    };
    std::vector<Item> items;
    std::string sha256;

    void load_fail_closed(const std::string& path, const std::string& expected_sha) {
        if (expected_sha.empty()) throw std::runtime_error("FAIL-CLOSED: Empty expected SHA-256 for " + path);
        sha256 = sha256_file_hex(path);
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open glimpse comp binary: " + path);
        if (sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch on " + path + " got=" + sha256 + " expected=" + expected_sha);
        }
        std::ifstream ifs(path, std::ios::binary);
        int32_t n_comp = 0, n_views = 0, dim = 0;
        ifs.read(reinterpret_cast<char*>(&n_comp), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&n_views), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
        if (n_comp <= 0 || n_views != N_VIEWS || dim != D_IN) {
            throw std::runtime_error("Invalid glimpse comp header in " + path);
        }
        std::vector<float> buf(static_cast<size_t>(n_comp) * N_VIEWS * D_IN);
        std::vector<int32_t> fgs(n_comp), bgs(n_comp), quads(n_comp);
        ifs.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(fgs.data()), fgs.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(bgs.data()), bgs.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(quads.data()), quads.size() * sizeof(int32_t));
        if (!ifs || !all_finite(buf)) throw std::runtime_error("Corrupt glimpse comp data in " + path);
        items.resize(n_comp);
        for (int i = 0; i < n_comp; ++i) {
            items[i].fg = fgs[i];
            items[i].bg = bgs[i];
            items[i].fg_quadrant = quads[i];
            if (items[i].fg_quadrant < 0 || items[i].fg_quadrant >= 4) {
                throw std::runtime_error("Invalid fg_quadrant in " + path);
            }
            for (int v = 0; v < N_VIEWS; ++v) {
                size_t off = (static_cast<size_t>(i) * N_VIEWS + v) * D_IN;
                std::memcpy(items[i].views[v].data(), &buf[off], D_IN * sizeof(float));
                l2_normalize(items[i].views[v].data(), D_IN);
            }
        }
    }
};

static std::vector<float> make_ortho_matrix(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) M[r * cols + c] = nd(rng);
        for (int p = 0; p < r; ++p) {
            float dp = dot_vec(&M[r * cols], &M[p * cols], cols);
            for (int c = 0; c < cols; ++c) M[r * cols + c] -= dp * M[p * cols + c];
        }
        l2_normalize(&M[r * cols], cols);
    }
    return M;
}

// ============================================================================
// Unsupervised Local Competitive Hebbian / Sparse SOM-like IT-Cortex Layer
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
            if (score[i] >= thresh) {
                winners[nw++] = i;
            }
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
                    for (int c = 0; c < D_IN; ++c) {
                        wi[c] += eta * (x[c] - wi[c]);
                    }
                    l2_normalize(wi, D_IN);
                    theta[i] = clampf(theta[i] + 0.004f * (1.0f - target_freq), -0.04f, 0.08f);
                } else {
                    theta[i] = clampf(theta[i] - 0.004f * target_freq, -0.04f, 0.08f);
                }
            }
        }
    }

    // Returns IT-cortex prototype sharpness over LEARNED units (win_cnt >= 1.0f)
    float encode_const_with_sharpness(const float* x, float* y_it) const {
        std::array<float, D_IT> sim{}, score{}, tmp{};
        std::vector<float> learned_sims;
        learned_sims.reserve(D_IT);
        for (int i = 0; i < D_IT; ++i) {
            sim[i] = dot_vec(&W_it[i * D_IN], x, D_IN);
            score[i] = sim[i] - theta[i];
            if (win_cnt[i] >= 1.0f) learned_sims.push_back(sim[i]);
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
        if (learned_sims.empty()) return 0.0f;
        return *std::max_element(learned_sims.begin(), learned_sims.end());
    }

    bool check_finite() const {
        return all_finite(W_it) && all_finite(theta) && all_finite(win_cnt);
    }
};

// ============================================================================
// ValencePort
// ============================================================================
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
// Saccade Result & Agent Interface
// ============================================================================
struct GlimpseDecision {
    float valence = 0.0f;
    int selected_quadrant = -1;  // 0..3 if a quadrant glimpse was bound, -1 if global only
    int saccades_used = 0;       // 0 if stopped at global, 1 for random, 4 for active scan
    std::array<float, D_IT> bound_it{};
};

class ISaccadeInsightAgent {
public:
    virtual ~ISaccadeInsightAgent() = default;
    virtual void sense_ambient(const float* x_amb) = 0;
    virtual void observe_transition(const float* x_src, const float* x_dst, float v_ext) = 0;
    virtual void step_silent_tick() = 0;
    virtual float predict_single(const float* x_stim) const = 0;
    virtual GlimpseDecision predict_collage(const std::array<std::array<float, D_IN>, N_VIEWS>& views,
                                            std::mt19937_64& eval_rng) const = 0;
    virtual void encode_it(const float* x, float* y_it) const = 0;
    virtual bool has_it_layer() const = 0;
    virtual bool check_finite_runtime() const = 0;
};

// ============================================================================
// IT-Cortex + Hippocampal Dendritic CEF + Active Foveal Saccade Agent
// ============================================================================
class FovealITDendriticCEF : public ISaccadeInsightAgent {
public:
    bool sham_freeze;
    bool hybrid_s1_s2;
    SaccadeMode saccade_mode;
    float gamma;
    float s1_conf_thresh;

    ITCortexLayer it_layer;
    std::vector<float> P_in_it, P_amb, W_ctx, P_sp;
    std::vector<float> W_fast, W_slow, W_back;
    std::vector<float> w_val_h;
    std::vector<float> J_sparse, W_auto, Dec_sp, u_excit, e_val, h_hab;
    std::array<float, D_HID> amb_trace{};
    std::array<float, D_IN> amb_raw{};
    ValencePort val_port;
    std::mt19937_64 silent_rng;

    FovealITDendriticCEF(uint64_t seed, bool sham, bool hybrid, SaccadeMode mode,
                         float g_disc = 0.90f, float conf_th = 0.35f)
        : sham_freeze(sham), hybrid_s1_s2(hybrid), saccade_mode(mode),
          gamma(g_disc), s1_conf_thresh(conf_th),
          it_layer(seed), silent_rng(seed ^ 0xE27FA9ULL) {
        P_in_it = make_ortho_matrix(D_HID, D_IT, seed ^ 0x3102ULL);
        P_amb   = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3103ULL);
        W_ctx   = make_ortho_matrix(D_HID, D_HID, seed ^ 0x3104ULL);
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
        w_val_h.assign(D_HID, 0.0f);
        J_sparse.assign(D_SPARSE * D_SPARSE, 0.0f);
        W_auto.assign(D_SPARSE * D_SPARSE, 0.0f);
        Dec_sp.assign((2 * D_HID) * D_SPARSE, 0.0f);
        u_excit.assign(D_SPARSE, 0.05f);
        e_val.assign(D_SPARSE, 0.0f);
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
        std::array<float, D_IN> x_fg{};
        filter_fg(x, x_fg.data());
        std::array<float, D_IT> y_it{};
        it_layer.encode(x_fg.data(), y_it.data(), learn_it);
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in_it[i * D_IT], y_it.data(), D_IT);
        l2_normalize(h, D_HID);
    }

    float proj_in_with_it(const float* x, float* h, float* y_it_out) const {
        std::array<float, D_IN> x_fg{};
        filter_fg(x, x_fg.data());
        float sharp = it_layer.encode_const_with_sharpness(x_fg.data(), y_it_out);
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in_it[i * D_IT], y_it_out, D_IT);
        l2_normalize(h, D_HID);
        return sharp;
    }

    void proj_in(const float* x, float* h) const {
        std::array<float, D_IT> y_it{};
        proj_in_with_it(x, h, y_it.data());
    }

    void encode_it(const float* x, float* y_it) const override {
        std::array<float, D_IN> x_fg{};
        filter_fg(x, x_fg.data());
        it_layer.encode_const_with_sharpness(x_fg.data(), y_it);
    }

    bool has_it_layer() const override { return true; }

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
        std::array<float, D_HID> hg{};
        for (int i = 0; i < D_HID; ++i) hg[i] = h[i] * g[i];
        l2_normalize(hg.data(), D_HID);
        return clampf(dot_vec(w_val_h.data(), hg.data(), D_HID), -1.0f, 1.0f);
    }

    void teach_val_slow(const float* h_src, const float* g, float y_tgt, float lr) {
        std::array<float, D_HID> hg{};
        for (int i = 0; i < D_HID; ++i) hg[i] = h_src[i] * g[i];
        l2_normalize(hg.data(), D_HID);
        float ps = dot_vec(w_val_h.data(), hg.data(), D_HID);
        float es = y_tgt - ps;
        for (int j = 0; j < D_HID; ++j) w_val_h[j] += lr * es * hg[j];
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
            for (int i = 0; i < D_SPARSE; ++i) z[i] = (nxt[i] >= thresh && nxt[i] > 0.0f) ? nxt[i] : 0.0f;
            l2_normalize(z.data(), D_SPARSE);
        }
        for (int i = 0; i < D_HID; ++i) h_out[i] = dot_vec(&Dec_sp[i * D_SPARSE], z.data(), D_SPARSE);
        if (vec_norm(h_out, D_HID) < 0.12f) return false;
        l2_normalize(h_out, D_HID);
        return true;
    }

    void sense_ambient(const float* x_amb) override {
        for (int i = 0; i < D_IN; ++i) amb_raw[i] = 0.85f * amb_raw[i] + 0.15f * x_amb[i];
        l2_normalize(amb_raw.data(), D_IN);

        std::array<float, D_HID> ha{};
        for (int i = 0; i < D_HID; ++i) ha[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(ha.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.7f * amb_trace[i] + 0.3f * ha[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    void observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        std::array<float, D_HID> hs{}, hd{}, g{}, pred_f{}, pred_b{}, pf{};
        proj_in_wake(x_src, hs.data(), true);
        proj_in_wake(x_dst, hd.data(), true);
        amb_gate(amb_trace.data(), g.data());

        float prev_v = eval_val_slow(hs.data(), g.data());
        bool is_terminal = (std::fabs(v_ext) > 0.5f);
        if (is_terminal) {
            val_port.observe(hs.data(), v_ext);
            teach_val_slow(hs.data(), g.data(), v_ext, 0.25f);
        }

        float v_next = is_terminal ? v_ext : eval_val_slow(hd.data(), g.data());
        float td_err = (gamma * v_next) - prev_v;
        float mod = 1.0f + 1.8f * std::min(1.0f, std::fabs(td_err));

        if (!is_terminal) {
            matvec_g(W_fast, hs.data(), g.data(), pred_f.data());
            matvec_g(W_back, hd.data(), g.data(), pred_b.data());
            float lr_f = 0.36f * mod;
            float lr_b = 0.44f * mod;
            for (int i = 0; i < D_HID; ++i) {
                float ef = hd[i] - pred_f[i];
                float eb = hs[i] - pred_b[i];
                float hgi = g[i];
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_fast[idx] = 0.996f * W_fast[idx] + lr_f * ef * (hs[j] * hgi);
                    W_back[idx] = 0.996f * W_back[idx] + lr_b * eb * (hd[j] * hgi);
                }
            }
            for (int i = 0; i < D_HID; ++i) {
                float nf = vec_norm(&W_fast[i * D_HID], D_HID);
                if (nf > 1.25f) {
                    float inv = 1.25f / nf;
                    for (int j = 0; j < D_HID; ++j) W_fast[i * D_HID + j] *= inv;
                }
                float nb = vec_norm(&W_back[i * D_HID], D_HID);
                if (nb > 1.25f) {
                    float inv = 1.25f / nb;
                    for (int j = 0; j < D_HID; ++j) W_back[i * D_HID + j] *= inv;
                }
            }
        }

        matvec_g(W_slow, hs.data(), g.data(), pf.data());
        for (int i = 0; i < D_HID; ++i) {
            float es = hd[i] - pf[i];
            for (int j = 0; j < D_HID; ++j) {
                W_slow[i * D_HID + j] = 0.999f * W_slow[i * D_HID + j] + 0.015f * es * (hs[j] * g[j]);
            }
        }

        learn_ca3_pattern(hs.data(), g.data(), amb_trace.data(), true);
        learn_ca3_pattern(hd.data(), g.data(), amb_trace.data(), true);

        std::array<float, D_SPARSE> sp_s{}, sp_d{};
        encode_sparse(hs.data(), g.data(), sp_s.data());
        encode_sparse(hd.data(), g.data(), sp_d.data());

        for (int i = 0; i < D_SPARSE; ++i) {
            if (sp_d[i] <= 1e-4f) continue;
            for (int j = 0; j < D_SPARSE; ++j) {
                if (sp_s[j] <= 1e-4f) continue;
                J_sparse[i * D_SPARSE + j] += 0.25f * sp_d[i] * sp_s[j];
            }
        }
        for (int i = 0; i < D_SPARSE; ++i) {
            float rn = vec_norm(&J_sparse[i * D_SPARSE], D_SPARSE);
            if (rn > 1.1f) {
                float inv = 1.1f / rn;
                for (int j = 0; j < D_SPARSE; ++j) J_sparse[i * D_SPARSE + j] *= inv;
            }
        }

        float sal = is_terminal ? 1.0f : (0.15f + 0.85f * std::min(1.0f, std::fabs(td_err)));
        for (int i = 0; i < D_SPARSE; ++i) {
            if (sp_s[i] > 1e-4f) e_val[i] = std::max(e_val[i], sal * sp_s[i]);
            if (sp_d[i] > 1e-4f) e_val[i] = std::max(e_val[i], sal * sp_d[i]);
            u_excit[i] = clampf(u_excit[i] + 0.2f * sal * (sp_s[i] + sp_d[i]), 0.0f, 1.5f);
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

        std::array<float, D_SPARSE> sp{}, nxt{}, tmp{};
        for (int i = 0; i < D_HID; ++i) w_val_h[i] *= 0.988f;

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

            float y0 = val_port.eval(z0.data());
            if (std::fabs(y0) >= 0.25f) {
                std::array<float, D_HID> zm1{};
                matvec_g(W_back, z0.data(), g.data(), zm1.data());
                if (vec_norm(zm1.data(), D_HID) >= 0.12f) {
                    l2_normalize(zm1.data(), D_HID);
                    std::array<float, D_HID> hc{};
                    if (ca3_cleanup(zm1.data(), g.data(), hc.data(), 4)) zm1 = hc;
                    teach_val_slow(zm1.data(), g.data(), gamma * y0, 0.22f);

                    std::array<float, D_HID> zm2{};
                    matvec_g(W_back, zm1.data(), g.data(), zm2.data());
                    if (vec_norm(zm2.data(), D_HID) >= 0.12f) {
                        l2_normalize(zm2.data(), D_HID);
                        std::array<float, D_HID> hc2{};
                        if (ca3_cleanup(zm2.data(), g.data(), hc2.data(), 4)) zm2 = hc2;
                        teach_val_slow(zm2.data(), g.data(), gamma * gamma * y0, 0.30f);
                    }
                }
            }

            for (int i = 0; i < D_SPARSE; ++i) {
                if (sp[i] > 1e-4f) {
                    h_hab[i] = clampf(h_hab[i] + 0.65f * sp[i], 0.0f, 3.0f);
                    e_val[i] *= (1.0f - 0.08f * sp[i]);
                }
            }
        }
    }

    float eval_hid_valence(const float* h, const float* g) const {
        float v_s1 = eval_val_slow(h, g);
        if (!hybrid_s1_s2 || std::fabs(v_s1) >= s1_conf_thresh) return v_s1;

        float best = v_s1;
        std::array<float, D_HID> h1{}, h2{};
        matvec_g(W_fast, h, g, h1.data());
        if (vec_norm(h1.data(), D_HID) >= 0.10f) {
            l2_normalize(h1.data(), D_HID);
            std::array<float, D_HID> hc{};
            if (ca3_cleanup(h1.data(), g, hc.data(), 3)) h1 = hc;
            float v1 = val_port.eval(h1.data());
            if (std::fabs(v1) > std::fabs(best)) best = v1;

            if (std::fabs(v1) < s1_conf_thresh) {
                matvec_g(W_fast, h1.data(), g, h2.data());
                if (vec_norm(h2.data(), D_HID) >= 0.10f) {
                    l2_normalize(h2.data(), D_HID);
                    std::array<float, D_HID> hc2{};
                    if (ca3_cleanup(h2.data(), g, hc2.data(), 3)) h2 = hc2;
                    float v2 = val_port.eval(h2.data());
                    if (std::fabs(v2) > std::fabs(best)) best = v2;
                }
            }
        }
        return best;
    }

    float predict_single(const float* x_stim) const override {
        std::array<float, D_HID> h{}, g{};
        proj_in(x_stim, h.data());
        amb_gate(amb_trace.data(), g.data());
        return eval_hid_valence(h.data(), g.data());
    }

    GlimpseDecision predict_collage(const std::array<std::array<float, D_IN>, N_VIEWS>& views,
                                    std::mt19937_64& eval_rng) const override {
        GlimpseDecision dec{};
        std::array<float, D_HID> h0{}, g{};
        amb_gate(amb_trace.data(), g.data());
        float sharp0 = proj_in_with_it(views[0].data(), h0.data(), dec.bound_it.data());
        float v0 = eval_hid_valence(h0.data(), g.data());

        if (saccade_mode == SaccadeMode::GLOBAL_ONLY) {
            dec.valence = v0;
            dec.selected_quadrant = -1;
            dec.saccades_used = 0;
            return dec;
        }

        if (saccade_mode == SaccadeMode::RANDOM_GLIMPSE) {
            int q = static_cast<int>(eval_rng() % 4ULL);
            std::array<float, D_HID> hq{};
            proj_in_with_it(views[1 + q].data(), hq.data(), dec.bound_it.data());
            dec.valence = eval_hid_valence(hq.data(), g.data());
            dec.selected_quadrant = q;
            dec.saccades_used = 1;
            return dec;
        }

        // ACTIVE_FOVEAL: check global confidence/sharpness; if low, saccade across the 4 quadrants!
        // Note: Zero foreground position oracle — purely unsupervised IT-sharpness + ambient novelty + internal valence!
        float fg_sal0 = 1.0f - clampf(dot_vec(views[0].data(), amb_raw.data(), D_IN), 0.0f, 1.0f);
        if (std::fabs(v0) >= s1_conf_thresh && sharp0 >= 0.45f && fg_sal0 >= 0.85f) {
            dec.valence = v0;
            dec.selected_quadrant = -1;
            dec.saccades_used = 0;
            return dec;
        }

        int best_q = 0;
        float best_score = -1e9f;
        float best_val = v0;
        std::array<float, D_IT> best_it{};

        for (int q = 0; q < 4; ++q) {
            const float* xq = views[1 + q].data();
            std::array<float, D_HID> hq{};
            std::array<float, D_IT> yq{};
            float sharp_q = proj_in_with_it(xq, hq.data(), yq.data());
            float vq = eval_hid_valence(hq.data(), g.data());
            float fg_sal_q = 1.0f - clampf(dot_vec(xq, amb_raw.data(), D_IN), 0.0f, 1.0f);
            float score_q = 2.50f * fg_sal_q + 0.50f * sharp_q;
            if (score_q > best_score) {
                best_score = score_q;
                best_q = q;
                best_val = vq;
                best_it = yq;
            }
        }

        dec.valence = best_val;
        dec.selected_quadrant = best_q;
        dec.saccades_used = 4;
        dec.bound_it = best_it;
        return dec;
    }

    bool check_finite_runtime() const override {
        return it_layer.check_finite() &&
               all_finite(P_in_it) && all_finite(P_amb) &&
               all_finite(W_ctx) && all_finite(P_sp) &&
               all_finite(W_fast) && all_finite(W_slow) && all_finite(W_back) &&
               all_finite(w_val_h) &&
               all_finite(J_sparse) && all_finite(W_auto) && all_finite(Dec_sp) &&
               all_finite(u_excit) && all_finite(e_val) && all_finite(h_hab) &&
               all_finite(amb_trace) && all_finite(amb_raw) && val_port.check_finite();
    }
};

// ============================================================================
// MultiHopPredAgent (Global vs Foveal Rollout Comparators)
// ============================================================================
class MultiHopPredAgent : public ISaccadeInsightAgent {
public:
    SaccadeMode saccade_mode;
    std::vector<float> P_vis, W_hop1, W_hop2;
    std::array<float, D_IN> amb_raw{};
    ValencePort val_port;

    MultiHopPredAgent(uint64_t seed, SaccadeMode mode) : saccade_mode(mode) {
        P_vis = make_ortho_matrix(D_HID, D_IN, seed ^ 0x4111ULL);
        W_hop1.assign(D_HID * D_HID, 0.0f);
        W_hop2.assign(D_HID * D_HID, 0.0f);
        amb_raw.fill(0.0f);
    }

    void proj_vis(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_vis[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void encode_it(const float* /*x*/, float* y_it) const override { std::fill(y_it, y_it + D_IT, 0.0f); }
    bool has_it_layer() const override { return false; }

    void sense_ambient(const float* x_amb) override {
        for (int i = 0; i < D_IN; ++i) amb_raw[i] = 0.85f * amb_raw[i] + 0.15f * x_amb[i];
        l2_normalize(amb_raw.data(), D_IN);
    }

    void observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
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

    float predict_single(const float* x_stim) const override {
        std::array<float, D_HID> h{}, p1{}, p2{}, p3{};
        proj_vis(x_stim, h.data());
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

    GlimpseDecision predict_collage(const std::array<std::array<float, D_IN>, N_VIEWS>& views,
                                    std::mt19937_64& /*eval_rng*/) const override {
        GlimpseDecision dec{};
        float v0 = predict_single(views[0].data());
        if (saccade_mode == SaccadeMode::GLOBAL_ONLY) {
            dec.valence = v0;
            dec.selected_quadrant = -1;
            dec.saccades_used = 0;
            return dec;
        }
        int best_q = 0;
        float best_score = -1e9f;
        float best_val = v0;
        for (int q = 0; q < 4; ++q) {
            const float* xq = views[1 + q].data();
            float vq = predict_single(xq);
            float fg_sal_q = 1.0f - clampf(dot_vec(xq, amb_raw.data(), D_IN), 0.0f, 1.0f);
            float score_q = 0.55f * fg_sal_q + 0.50f * std::fabs(vq);
            if (score_q > best_score) {
                best_score = score_q;
                best_q = q;
                best_val = vq;
            }
        }
        dec.valence = best_val;
        dec.selected_quadrant = best_q;
        dec.saccades_used = 4;
        return dec;
    }

    bool check_finite_runtime() const override {
        return all_finite(P_vis) && all_finite(W_hop1) && all_finite(W_hop2) &&
               all_finite(amb_raw) && val_port.check_finite();
    }
};

static std::unique_ptr<ISaccadeInsightAgent> make_agent(const std::string& arm, uint64_t seed) {
    if (arm == "ACTIVE_FOVEAL_IT_CEF_1STEP")    return std::make_unique<FovealITDendriticCEF>(seed, false, false, SaccadeMode::ACTIVE_FOVEAL);
    if (arm == "ACTIVE_FOVEAL_IT_HYBRID_S1_S2") return std::make_unique<FovealITDendriticCEF>(seed, false, true,  SaccadeMode::ACTIVE_FOVEAL);
    if (arm == "GLOBAL_ONLY_IT_CEF")            return std::make_unique<FovealITDendriticCEF>(seed, false, false, SaccadeMode::GLOBAL_ONLY);
    if (arm == "RANDOM_GLIMPSE_IT_CEF")         return std::make_unique<FovealITDendriticCEF>(seed, false, false, SaccadeMode::RANDOM_GLIMPSE);
    if (arm == "ACTIVE_FOVEAL_SHAM_SILENCE")    return std::make_unique<FovealITDendriticCEF>(seed, true,  false, SaccadeMode::ACTIVE_FOVEAL);
    if (arm == "MULTI_HOP_PRED_ROLLOUT_GLOBAL") return std::make_unique<MultiHopPredAgent>(seed, SaccadeMode::GLOBAL_ONLY);
    if (arm == "MULTI_HOP_PRED_ROLLOUT_FOVEAL") return std::make_unique<MultiHopPredAgent>(seed, SaccadeMode::ACTIVE_FOVEAL);
    throw std::runtime_error("Unknown arm: " + arm);
}

// ============================================================================
// Metrics & World Helper
// ============================================================================
struct E27Metrics {
    double h2_single = 0.0;
    double h2_collage = 0.0;
    double h2_rev_col = 0.0;
    double h3_single = 0.0;
    double h3_collage = 0.0;
    double h3_rev_col = 0.0;
    double fg_lock_rate = 0.0;
    double mean_saccades = 0.0;
    double it_global_col_cos = 0.0;
    double it_foveal_col_cos = 0.0;
    bool all_finite_ok = true;
};

struct WorldHelper {
    const ClipBank& img;
    const GlimpseCompBank& comp;
    std::mt19937_64 rng;

    WorldHelper(const ClipBank& ib, const GlimpseCompBank& cb, uint64_t seed)
        : img(ib), comp(cb), rng(seed) {}

    const float* sample_train_single(int role) {
        const auto& v = img.train_vecs[role];
        std::uniform_int_distribution<size_t> d(0, v.size() - 1);
        return v[d(rng)].data();
    }

    std::vector<const float*> get_test_singles(int role, int max_n = 24) const {
        std::vector<const float*> out;
        const auto& v = img.test_vecs[role];
        for (int i = 0; i < static_cast<int>(v.size()) && i < max_n; ++i) out.push_back(v[i].data());
        return out;
    }

    std::vector<const GlimpseCompBank::Item*> get_test_comps(int fg, int bg) const {
        std::vector<const GlimpseCompBank::Item*> out;
        for (const auto& it : comp.items) {
            if (it.fg == fg && it.bg == bg) out.push_back(&it);
        }
        return out;
    }

    std::array<float, D_IN> make_ambient(int bg_role) {
        const auto& v = img.train_vecs[bg_role];
        std::uniform_int_distribution<size_t> d(0, v.size() - 1);
        return v[d(rng)];
    }
};

static double eval_single_acc(const ISaccadeInsightAgent& ag,
                              const std::vector<const float*>& pos_vecs,
                              const std::vector<const float*>& neg_vecs) {
    double ok = 0.0;
    int tot = 0;
    for (const float* v : pos_vecs) {
        float p = ag.predict_single(v);
        if (std::fabs(p) <= 1e-6f) ok += 0.5;
        else if (p > 0.0f) ok += 1.0;
        tot++;
    }
    for (const float* v : neg_vecs) {
        float p = ag.predict_single(v);
        if (std::fabs(p) <= 1e-6f) ok += 0.5;
        else if (p < 0.0f) ok += 1.0;
        tot++;
    }
    return tot > 0 ? ok / tot : 0.5;
}

static double eval_collage_acc(const ISaccadeInsightAgent& ag,
                               const std::vector<const GlimpseCompBank::Item*>& pos_items,
                               const std::vector<const GlimpseCompBank::Item*>& neg_items,
                               std::mt19937_64& eval_rng,
                               double& lock_sum, int& lock_n,
                               double& sac_sum, int& sac_n) {
    double ok = 0.0;
    int tot = 0;
    for (const auto* it : pos_items) {
        auto dec = ag.predict_collage(it->views, eval_rng);
        if (std::fabs(dec.valence) <= 1e-6f) ok += 0.5;
        else if (dec.valence > 0.0f) ok += 1.0;
        tot++;
        if (dec.selected_quadrant >= 0) {
            if (dec.selected_quadrant == it->fg_quadrant) lock_sum += 1.0;
            lock_n++;
        }
        sac_sum += dec.saccades_used;
        sac_n++;
    }
    for (const auto* it : neg_items) {
        auto dec = ag.predict_collage(it->views, eval_rng);
        if (std::fabs(dec.valence) <= 1e-6f) ok += 0.5;
        else if (dec.valence < 0.0f) ok += 1.0;
        tot++;
        if (dec.selected_quadrant >= 0) {
            if (dec.selected_quadrant == it->fg_quadrant) lock_sum += 1.0;
            lock_n++;
        }
        sac_sum += dec.saccades_used;
        sac_n++;
    }
    return tot > 0 ? ok / tot : 0.5;
}

static void measure_collage_it_cosine(const ISaccadeInsightAgent& ag,
                                      const WorldHelper& wh,
                                      int A0, int A1, int BG,
                                      std::mt19937_64& eval_rng,
                                      double& it_global_cos, double& it_foveal_cos) {
    if (!ag.has_it_layer()) {
        it_global_cos = 0.0;
        it_foveal_cos = 0.0;
        return;
    }
    double g_sum = 0.0, f_sum = 0.0;
    int cnt = 0;
    for (int role : {A0, A1}) {
        auto cols = wh.get_test_comps(role, BG);
        auto sgls = wh.get_test_singles(role, 8);
        for (const auto* it : cols) {
            std::array<float, D_IT> ig{};
            ag.encode_it(it->views[0].data(), ig.data());
            auto dec = ag.predict_collage(it->views, eval_rng);
            for (const float* s : sgls) {
                std::array<float, D_IT> is{};
                ag.encode_it(s, is.data());
                g_sum += cosine_sim(ig.data(), is.data(), D_IT);
                f_sum += cosine_sim(dec.bound_it.data(), is.data(), D_IT);
                cnt++;
            }
        }
    }
    it_global_cos = cnt > 0 ? g_sum / cnt : 0.0;
    it_foveal_cos = cnt > 0 ? f_sum / cnt : 0.0;
}

static E27Metrics run_seed(const ClipBank& img, const GlimpseCompBank& comp,
                           const std::string& arm, uint64_t seed, int k_silence) {
    E27Metrics m;
    std::mt19937_64 prng(seed ^ 0x9999ULL);
    std::array<int, N_ROLES> perm{};
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), prng);

    double lock_sum = 0.0, sac_sum = 0.0;
    int lock_n = 0, sac_n = 0;

    // Sub-protocol A: 2-Hop + Revaluation on Collages
    {
        auto ag = make_agent(arm, seed ^ 0x101ULL);
        WorldHelper wh(img, comp, seed ^ 0x201ULL);
        std::mt19937_64 eval_rng(seed ^ 0x701ULL);
        int Yp = perm[0], Yn = perm[1];
        int A0 = perm[2], B0 = perm[3];
        int A1 = perm[4], B1 = perm[5], BG = perm[8];

        for (int i = 0; i < 8; ++i) ag->sense_ambient(wh.make_ambient(BG).data());

        for (int rep = 0; rep < 12; ++rep) {
            ag->observe_transition(wh.sample_train_single(A0), wh.sample_train_single(B0), 0.0f);
            ag->observe_transition(wh.sample_train_single(A1), wh.sample_train_single(B1), 0.0f);
        }
        for (int rep = 0; rep < 12; ++rep) {
            ag->observe_transition(wh.sample_train_single(B0), wh.sample_train_single(Yp), +1.0f);
            ag->observe_transition(wh.sample_train_single(B1), wh.sample_train_single(Yn), -1.0f);
        }
        for (int t = 0; t < k_silence; ++t) ag->step_silent_tick();

        auto a0_s = wh.get_test_singles(A0), a1_s = wh.get_test_singles(A1);
        auto a0_c = wh.get_test_comps(A0, BG), a1_c = wh.get_test_comps(A1, BG);
        m.h2_single = eval_single_acc(*ag, a0_s, a1_s);
        m.h2_collage = eval_collage_acc(*ag, a0_c, a1_c, eval_rng, lock_sum, lock_n, sac_sum, sac_n);

        for (int rep = 0; rep < 14; ++rep) {
            ag->observe_transition(wh.sample_train_single(B0), wh.sample_train_single(Yn), -1.0f);
            ag->observe_transition(wh.sample_train_single(B1), wh.sample_train_single(Yp), +1.0f);
        }
        for (int t = 0; t < k_silence; ++t) ag->step_silent_tick();

        m.h2_rev_col = eval_collage_acc(*ag, a1_c, a0_c, eval_rng, lock_sum, lock_n, sac_sum, sac_n);
        m.all_finite_ok = m.all_finite_ok && ag->check_finite_runtime();
    }

    // Sub-protocol B: 3-Hop + Revaluation on Collages + IT Foveal vs Global Cosine
    {
        auto ag = make_agent(arm, seed ^ 0x301ULL);
        WorldHelper wh(img, comp, seed ^ 0x401ULL);
        std::mt19937_64 eval_rng(seed ^ 0x801ULL);
        int Yp = perm[0], Yn = perm[1];
        int A0 = perm[2], B0 = perm[3], C0 = perm[4];
        int A1 = perm[5], B1 = perm[6], C1 = perm[7], BG = perm[8];

        for (int i = 0; i < 8; ++i) ag->sense_ambient(wh.make_ambient(BG).data());

        struct EdgeItem { int s, d; };
        std::vector<EdgeItem> edges;
        for (int rep = 0; rep < 12; ++rep) {
            edges.push_back({A0, B0});
            edges.push_back({B0, C0});
            edges.push_back({A1, B1});
            edges.push_back({B1, C1});
        }
        std::shuffle(edges.begin(), edges.end(), wh.rng);
        for (const auto& e : edges) {
            ag->observe_transition(wh.sample_train_single(e.s), wh.sample_train_single(e.d), 0.0f);
        }

        for (int rep = 0; rep < 12; ++rep) {
            ag->observe_transition(wh.sample_train_single(C0), wh.sample_train_single(Yp), +1.0f);
            ag->observe_transition(wh.sample_train_single(C1), wh.sample_train_single(Yn), -1.0f);
        }
        for (int t = 0; t < k_silence; ++t) ag->step_silent_tick();

        measure_collage_it_cosine(*ag, wh, A0, A1, BG, eval_rng, m.it_global_col_cos, m.it_foveal_col_cos);

        auto a0_s = wh.get_test_singles(A0), a1_s = wh.get_test_singles(A1);
        auto a0_c = wh.get_test_comps(A0, BG), a1_c = wh.get_test_comps(A1, BG);
        m.h3_single = eval_single_acc(*ag, a0_s, a1_s);
        m.h3_collage = eval_collage_acc(*ag, a0_c, a1_c, eval_rng, lock_sum, lock_n, sac_sum, sac_n);

        for (int rep = 0; rep < 14; ++rep) {
            ag->observe_transition(wh.sample_train_single(C0), wh.sample_train_single(Yn), -1.0f);
            ag->observe_transition(wh.sample_train_single(C1), wh.sample_train_single(Yp), +1.0f);
        }
        for (int t = 0; t < k_silence; ++t) ag->step_silent_tick();

        m.h3_rev_col = eval_collage_acc(*ag, a1_c, a0_c, eval_rng, lock_sum, lock_n, sac_sum, sac_n);
        m.all_finite_ok = m.all_finite_ok && ag->check_finite_runtime();
    }

    m.fg_lock_rate = lock_n > 0 ? lock_sum / lock_n : 0.0;
    m.mean_saccades = sac_n > 0 ? sac_sum / sac_n : 0.0;
    m.all_finite_ok = m.all_finite_ok &&
                      std::isfinite(m.h2_single) && std::isfinite(m.h2_collage) && std::isfinite(m.h2_rev_col) &&
                      std::isfinite(m.h3_single) && std::isfinite(m.h3_collage) && std::isfinite(m.h3_rev_col) &&
                      std::isfinite(m.fg_lock_rate) && std::isfinite(m.mean_saccades) &&
                      std::isfinite(m.it_global_col_cos) && std::isfinite(m.it_foveal_col_cos);
    return m;
}

struct Stats { double mean = 0.0, sd = 0.0; };
static Stats calc_stats(const std::vector<double>& v) {
    Stats st;
    if (v.empty()) return st;
    double sum = 0.0;
    for (double x : v) sum += x;
    st.mean = sum / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - st.mean) * (x - st.mean);
    st.sd = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
    return st;
}

}  // namespace so10e27

int main(int argc, char** argv) {
    std::string data_dir = std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") +
                           "/.cache/synaptic-continuum/so10_e27_glimpse";
    std::string out_json;
    int n_seeds = 4;
    uint64_t seed_start = 212701;
    int K = 64;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--k" && i + 1 < argc) K = std::stoi(argv[++i]);
    }

    so10e27::ClipBank img_bank;
    so10e27::GlimpseCompBank comp_bank;
    so10e27::ClipBank txt_bank;
    img_bank.load_fail_closed(data_dir + "/glimpse_single_zca.bin", so10e27::PINNED_SINGLE_SHA);
    comp_bank.load_fail_closed(data_dir + "/glimpse_comp_zca.bin", so10e27::PINNED_COMP_SHA);
    txt_bank.load_fail_closed(data_dir + "/glimpse_text_zca.bin", so10e27::PINNED_TXT_SHA);

    std::vector<std::string> arms = {
        "ACTIVE_FOVEAL_IT_CEF_1STEP",
        "ACTIVE_FOVEAL_IT_HYBRID_S1_S2",
        "GLOBAL_ONLY_IT_CEF",
        "RANDOM_GLIMPSE_IT_CEF",
        "ACTIVE_FOVEAL_SHAM_SILENCE",
        "MULTI_HOP_PRED_ROLLOUT_GLOBAL",
        "MULTI_HOP_PRED_ROLLOUT_FOVEAL"
    };

    std::map<std::string, std::vector<so10e27::E27Metrics>> all_res;
    bool global_finite_ok = true;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "EXP-0012 SO-10 Epoch 27 (Active Foveal Saccadic Attention on 64x64 Random-Quadrant Collages)\n";
    std::cout << "n_seeds=" << n_seeds << " seed_start=" << seed_start << " K=" << K << "\n";
    std::cout << "------------------------------------------------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(31) << "Arm"
              << std::setw(9)  << "H2_COL"
              << std::setw(9)  << "H3_COL"
              << std::setw(9)  << "H2_R_COL"
              << std::setw(9)  << "H3_R_COL"
              << std::setw(9)  << "H2_SGL"
              << std::setw(9)  << "H3_SGL"
              << std::setw(9)  << "FG_LOCK"
              << std::setw(9)  << "IT_FOV"
              << std::setw(9)  << "IT_GLB"
              << "SACC\n";

    for (const auto& arm : arms) {
        auto& vec = all_res[arm];
        std::vector<double> h2c, h3c, h2rc, h3rc, h2s, h3s, lock, itf, itg, sac;
        for (int s = 0; s < n_seeds; ++s) {
            auto r = so10e27::run_seed(img_bank, comp_bank, arm, seed_start + s, K);
            global_finite_ok = global_finite_ok && r.all_finite_ok;
            vec.push_back(r);
            h2c.push_back(r.h2_collage);
            h3c.push_back(r.h3_collage);
            h2rc.push_back(r.h2_rev_col);
            h3rc.push_back(r.h3_rev_col);
            h2s.push_back(r.h2_single);
            h3s.push_back(r.h3_single);
            lock.push_back(r.fg_lock_rate);
            itf.push_back(r.it_foveal_col_cos);
            itg.push_back(r.it_global_col_cos);
            sac.push_back(r.mean_saccades);
        }
        std::cout << std::left << std::setw(31) << arm
                  << std::setw(9) << so10e27::calc_stats(h2c).mean
                  << std::setw(9) << so10e27::calc_stats(h3c).mean
                  << std::setw(9) << so10e27::calc_stats(h2rc).mean
                  << std::setw(9) << so10e27::calc_stats(h3rc).mean
                  << std::setw(9) << so10e27::calc_stats(h2s).mean
                  << std::setw(9) << so10e27::calc_stats(h3s).mean
                  << std::setw(9) << so10e27::calc_stats(lock).mean
                  << std::setw(9) << so10e27::calc_stats(itf).mean
                  << std::setw(9) << so10e27::calc_stats(itg).mean
                  << so10e27::calc_stats(sac).mean << "\n";
    }

    auto paired_diff = [&](const std::string& a, const std::string& b, auto fn) {
        std::vector<double> d;
        for (int i = 0; i < n_seeds; ++i) d.push_back(fn(all_res[a][i]) - fn(all_res[b][i]));
        return so10e27::calc_stats(d);
    };

    const std::string base = "ACTIVE_FOVEAL_IT_CEF_1STEP";
    std::vector<std::string> comps = {
        "GLOBAL_ONLY_IT_CEF",
        "RANDOM_GLIMPSE_IT_CEF",
        "ACTIVE_FOVEAL_SHAM_SILENCE",
        "MULTI_HOP_PRED_ROLLOUT_GLOBAL",
        "MULTI_HOP_PRED_ROLLOUT_FOVEAL"
    };
    std::cout << "\nPaired diffs (ACTIVE_FOVEAL_IT_CEF_1STEP - comparator):\n";
    for (const auto& c : comps) {
        auto d2 = paired_diff(base, c, [](const auto& m) { return m.h2_collage; });
        auto d3 = paired_diff(base, c, [](const auto& m) { return m.h3_collage; });
        auto d3r = paired_diff(base, c, [](const auto& m) { return m.h3_rev_col; });
        std::cout << "  vs " << std::left << std::setw(30) << c
                  << " dH2_COL=" << d2.mean << " (sd " << d2.sd << ")"
                  << " dH3_COL=" << d3.mean << " (sd " << d3.sd << ")"
                  << " dH3_REV_COL=" << d3r.mean << " (sd " << d3r.sd << ")\n";
    }
    std::cout << "ALL_FINITE_OK=" << (global_finite_ok ? "true" : "false") << "\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n";
        jf << "  \"experiment\": \"EXP-0012_SO10_EPOCH_27_FOVEAL_SACCADE\",\n";
        jf << "  \"n_seeds\": " << n_seeds << ",\n";
        jf << "  \"seed_start\": " << seed_start << ",\n";
        jf << "  \"K\": " << K << ",\n";
        jf << "  \"all_finite_ok\": " << (global_finite_ok ? "true" : "false") << ",\n";
        jf << "  \"sha256\": {\n";
        jf << "    \"glimpse_single_zca.bin\": \"" << img_bank.sha256 << "\",\n";
        jf << "    \"glimpse_comp_zca.bin\": \"" << comp_bank.sha256 << "\",\n";
        jf << "    \"glimpse_text_zca.bin\": \"" << txt_bank.sha256 << "\"\n";
        jf << "  },\n";
        jf << "  \"summary\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            const auto& vec = all_res[arm];
            auto emit_stat = [&](const char* key, auto fn, bool comma) {
                std::vector<double> xs;
                for (const auto& r : vec) xs.push_back(fn(r));
                auto st = so10e27::calc_stats(xs);
                jf << "      \"" << key << "\": {\"mean\": " << st.mean << ", \"sd\": " << st.sd << "}" << (comma ? "," : "") << "\n";
            };
            jf << "    \"" << arm << "\": {\n";
            emit_stat("H2_COL", [](const auto& r){ return r.h2_collage; }, true);
            emit_stat("H3_COL", [](const auto& r){ return r.h3_collage; }, true);
            emit_stat("H2_REV_COL", [](const auto& r){ return r.h2_rev_col; }, true);
            emit_stat("H3_REV_COL", [](const auto& r){ return r.h3_rev_col; }, true);
            emit_stat("H2_SGL", [](const auto& r){ return r.h2_single; }, true);
            emit_stat("H3_SGL", [](const auto& r){ return r.h3_single; }, true);
            emit_stat("FOREGROUND_LOCK_RATE", [](const auto& r){ return r.fg_lock_rate; }, true);
            emit_stat("IT_FOVEAL_COL_COS", [](const auto& r){ return r.it_foveal_col_cos; }, true);
            emit_stat("IT_GLOBAL_COL_COS", [](const auto& r){ return r.it_global_col_cos; }, true);
            emit_stat("MEAN_SACCADES", [](const auto& r){ return r.mean_saccades; }, false);
            jf << "    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        jf << "  },\n";
        jf << "  \"paired_diffs_vs_active_foveal_1step\": {\n";
        for (size_t ci = 0; ci < comps.size(); ++ci) {
            const auto& c = comps[ci];
            auto d2 = paired_diff(base, c, [](const auto& m) { return m.h2_collage; });
            auto d3 = paired_diff(base, c, [](const auto& m) { return m.h3_collage; });
            auto d2r = paired_diff(base, c, [](const auto& m) { return m.h2_rev_col; });
            auto d3r = paired_diff(base, c, [](const auto& m) { return m.h3_rev_col; });
            jf << "    \"" << c << "\": {"
               << "\"dH2_COL\": {\"mean\": " << d2.mean << ", \"sd\": " << d2.sd << "}, "
               << "\"dH3_COL\": {\"mean\": " << d3.mean << ", \"sd\": " << d3.sd << "}, "
               << "\"dH2_REV_COL\": {\"mean\": " << d2r.mean << ", \"sd\": " << d2r.sd << "}, "
               << "\"dH3_REV_COL\": {\"mean\": " << d3r.mean << ", \"sd\": " << d3r.sd << "}"
               << "}" << (ci + 1 < comps.size() ? "," : "") << "\n";
        }
        jf << "  },\n";
        jf << "  \"per_seed\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            const auto& vec = all_res[arm];
            jf << "    \"" << arm << "\": [\n";
            for (int s = 0; s < n_seeds; ++s) {
                const auto& r = vec[s];
                jf << "      {\"seed\": " << (seed_start + s)
                   << ", \"H2_COL\": " << r.h2_collage
                   << ", \"H3_COL\": " << r.h3_collage
                   << ", \"H2_REV_COL\": " << r.h2_rev_col
                   << ", \"H3_REV_COL\": " << r.h3_rev_col
                   << ", \"H2_SGL\": " << r.h2_single
                   << ", \"H3_SGL\": " << r.h3_single
                   << ", \"FG_LOCK\": " << r.fg_lock_rate
                   << ", \"IT_FOV_COS\": " << r.it_foveal_col_cos
                   << ", \"IT_GLB_COS\": " << r.it_global_col_cos
                   << ", \"SACC\": " << r.mean_saccades
                   << "}" << (s + 1 < n_seeds ? "," : "") << "\n";
            }
            jf << "    ]" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        jf << "  }\n";
        jf << "}\n";
    }

    if (!global_finite_ok) {
        std::cerr << "ERROR: Non-finite values detected!\n";
        return 2;
    }
    return 0;
}
