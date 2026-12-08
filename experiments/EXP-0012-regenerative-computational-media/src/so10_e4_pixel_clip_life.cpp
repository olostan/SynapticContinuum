// EXP-0012 SO-10 Epoch 4 (Workstream B): Real Pixel-Composed Multi-Object CIFAR-10 CLIP Continuing Stream
//
// Directly addresses every flaw identified in PI Interim Review (#7524079613 Critique #2):
//   1. Loads REAL 64x64 pixel-composed RGB collages encoded through pinned CLIP
//      (pixel_single_zca.bin, pixel_comp_zca.bin, pixel_text_zca.bin) with fail-closed SHA-256 verification.
//   2. ZERO `is_salient_event` oracle flag: continuous visual stream with repeating/slowly-drifting
//      background frames; salient transitions detected purely endogenously via frame-change &
//      ambient-background novelty.
//   3. Continuous stream with ZERO per-pair trace resets: leaky eligibility trace naturally bridges
//      variable lags (dt in {1, 2, 3}) and decays across inter-episode background intervals.
//   4. Temporal-order-only control `SHUF_ORDER_KEEP_VALENCE`: reverses transition order while keeping
//      the exact same external valence events `v_ext` (fixing B2's confound where `SHUF_LAG` dropped valence).
//   5. True ZERO K/V target storage in `UNIFIED_PC_FIELD` (stores only compressed `h2` causes + `T_fast`/`T_slow`).
//   6. Equal delayed-naming visual-text co-occurrence exposure for `EXPLICIT_GRAPH_EQUAL` and
//      `CONTINUOUS_LINEAR_EQUAL`, plus multi-exemplar mean prototype `ENCODER_ONLY_NN`.
//   7. Real runtime `std::isfinite` verification across all weight/state arrays (no literal `true`).
//
// Build: clang++ -O3 -std=c++20 -Wall -Wextra src/so10_e4_pixel_clip_life.cpp -o build/so10_e4_pixel_clip_life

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
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so10e4 {

constexpr int D_IN = 512;
constexpr int D_HID = 96;
constexpr int D_H2 = 48;
constexpr int N_ROLES = 9;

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

static std::string extract_manifest_sha(const std::string& manifest_text, const std::string& filename) {
    size_t pos = manifest_text.find("\"" + filename + "\"");
    if (pos == std::string::npos) return "";
    size_t sha_key = manifest_text.find("\"sha256\"", pos);
    if (sha_key == std::string::npos) return "";
    size_t colon = manifest_text.find(':', sha_key);
    size_t q1 = manifest_text.find('"', colon + 1);
    size_t q2 = manifest_text.find('"', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos || q2 <= q1 + 1) return "";
    return manifest_text.substr(q1 + 1, q2 - q1 - 1);
}

struct ClipBank {
    std::array<std::vector<std::array<float, D_IN>>, N_ROLES> train_vecs;
    std::array<std::vector<std::array<float, D_IN>>, N_ROLES> test_vecs;
    std::string sha256;

    void load_fail_closed(const std::string& path, const std::string& expected_sha) {
        if (expected_sha.empty()) {
            throw std::runtime_error("FAIL-CLOSED: Empty expected SHA-256 for " + path);
        }
        sha256 = sha256_file_hex(path);
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open CLIP binary: " + path);
        if (sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch on " + path + " got=" + sha256 + " expected=" + expected_sha);
        }
        std::ifstream ifs(path, std::ios::binary);
        int32_t n_tot = 0, dim = 0;
        ifs.read(reinterpret_cast<char*>(&n_tot), 4);
        ifs.read(reinterpret_cast<char*>(&dim), 4);
        if (!ifs || n_tot <= 0 || dim != D_IN) {
            throw std::runtime_error("FAIL-CLOSED: Unexpected CLIP header in " + path);
        }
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
    };
    std::vector<Item> items;
    std::string sha256;

    void load_fail_closed(const std::string& path, const std::string& expected_sha) {
        if (expected_sha.empty()) {
            throw std::runtime_error("FAIL-CLOSED: Empty expected SHA-256 for " + path);
        }
        sha256 = sha256_file_hex(path);
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open compositional CLIP binary: " + path);
        if (sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch on " + path + " got=" + sha256 + " expected=" + expected_sha);
        }
        std::ifstream ifs(path, std::ios::binary);
        int32_t n_comp = 0, dim = 0;
        ifs.read(reinterpret_cast<char*>(&n_comp), 4);
        ifs.read(reinterpret_cast<char*>(&dim), 4);
        if (!ifs || n_comp <= 0 || dim != D_IN) {
            throw std::runtime_error("FAIL-CLOSED: Unexpected compositional header in " + path);
        }
        std::vector<float> arr(static_cast<size_t>(n_comp) * dim);
        ifs.read(reinterpret_cast<char*>(arr.data()), static_cast<std::streamsize>(arr.size() * sizeof(float)));
        std::vector<int32_t> fgs(n_comp), bgs(n_comp);
        ifs.read(reinterpret_cast<char*>(fgs.data()), static_cast<std::streamsize>(n_comp * sizeof(int32_t)));
        ifs.read(reinterpret_cast<char*>(bgs.data()), static_cast<std::streamsize>(n_comp * sizeof(int32_t)));
        if (!ifs) throw std::runtime_error("FAIL-CLOSED: Truncated compositional binary: " + path);
        if (!all_finite(arr)) throw std::runtime_error("FAIL-CLOSED: Non-finite float in " + path);

        items.resize(n_comp);
        for (int i = 0; i < n_comp; ++i) {
            if (fgs[i] < 0 || fgs[i] >= N_ROLES || bgs[i] < 0 || bgs[i] >= N_ROLES) {
                throw std::runtime_error("FAIL-CLOSED: Out-of-range fg/bg label in " + path);
            }
            std::memcpy(items[i].vec.data(), &arr[static_cast<size_t>(i) * D_IN], D_IN * sizeof(float));
            l2_normalize(items[i].vec.data(), D_IN);
            items[i].fg = fgs[i];
            items[i].bg = bgs[i];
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

// Endogenous visual salience detector (ZERO oracle is_salient_event flag!)
// Tracks ambient background EMA h_bg and previous frame h_prev.
// A frame is salient when it departs sharply from BOTH the ambient background AND the previous frame.
struct EndogenousSalience {
    std::array<float, D_HID> h_bg{};
    std::array<float, D_HID> h_prev{};
    bool initialized = false;

    bool detect_and_update(const float* h_cur) {
        if (!initialized) {
            std::memcpy(h_bg.data(), h_cur, D_HID * sizeof(float));
            std::memcpy(h_prev.data(), h_cur, D_HID * sizeof(float));
            initialized = true;
            return false;
        }
        float bg_nov = 1.0f - cosine_sim(h_cur, h_bg.data(), D_HID);
        float frame_chg = 1.0f - cosine_sim(h_cur, h_prev.data(), D_HID);
        bool salient = (bg_nov > 0.32f && frame_chg > 0.22f);

        // Ambient background adapts rapidly during non-salient/drifting frames, very slowly on salient spikes
        float alpha_bg = salient ? 0.01f : 0.25f;
        for (int i = 0; i < D_HID; ++i) {
            h_bg[i] = (1.0f - alpha_bg) * h_bg[i] + alpha_bg * h_cur[i];
        }
        l2_normalize(h_bg.data(), D_HID);
        std::memcpy(h_prev.data(), h_cur, D_HID * sizeof(float));
        return salient;
    }

    bool check_finite() const {
        return all_finite(h_bg) && all_finite(h_prev);
    }
};

// Base valence port shared by continuous substrates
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
        float mg = clampf(norm / 0.28f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, proto_safe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, proto_haz.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }

    bool check_finite() const {
        return all_finite(proto_safe) && all_finite(proto_haz) && std::isfinite(ns) && std::isfinite(nh);
    }
};

// 1. UNIFIED_PC_FIELD: True ZERO K/V target storage!
// Stores ONLY compressed h2 causes (D_H2=48) + continuous T_fast/T_slow + generative decoder W2.
struct UnifiedPCFieldClip {
    std::vector<float> P_vis, P_txt, P_h2, W2;
    std::vector<float> T_fast, T_slow, W_txt_to_vis;
    std::array<float, D_HID> e_trace{};
    EndogenousSalience salience;
    ValencePort val_port;

    struct Cause {
        std::array<float, D_H2> h2{};
        float pe = 0.0f, hab = 0.0f;
    };
    static constexpr int MAX_CAUSES = 48;
    std::vector<Cause> causes;

    explicit UnifiedPCFieldClip(uint64_t seed) {
        P_vis = make_ortho_matrix(D_HID, D_IN, seed ^ 0x2111ULL);
        P_txt = make_ortho_matrix(D_HID, D_IN, seed ^ 0x2222ULL);
        P_h2 = make_ortho_matrix(D_H2, D_HID, seed ^ 0x2333ULL);
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i)
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
        W_txt_to_vis.assign(D_HID * D_HID, 0.0f);
        e_trace.fill(0.0f);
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
        for (int it = 0; it < 5; ++it) {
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

    void step_visual_frame(const float* x_vis, float v_ext) {
        std::array<float, D_HID> h_cur{};
        proj_vis(x_vis, h_cur.data());
        bool is_salient = salience.detect_and_update(h_cur.data());

        if (std::fabs(v_ext) > 0.5f) val_port.observe(h_cur.data(), v_ext);

        float tr_norm = vec_norm(e_trace.data(), D_HID);
        if (is_salient && tr_norm > 0.22f) {
            std::array<float, D_HID> hs = e_trace;
            l2_normalize(hs.data(), D_HID);
            std::array<float, D_HID> pf{}, ps{};
            for (int i = 0; i < D_HID; ++i) {
                pf[i] = dot_vec(&T_fast[i * D_HID], hs.data(), D_HID);
                ps[i] = dot_vec(&T_slow[i * D_HID], hs.data(), D_HID);
            }
            float pe2 = 0.0f;
            for (int i = 0; i < D_HID; ++i) { float e = h_cur[i] - (pf[i] + ps[i]); pe2 += e * e; }
            float pe = std::sqrt(pe2 / D_HID);

            // Train generative decoder W2 on hs <-> h2s
            std::array<float, D_H2> h2s{};
            settle_h2(hs.data(), h2s.data());
            std::array<float, D_HID> rec{};
            decode_h2(h2s.data(), rec.data());
            for (int i = 0; i < D_HID; ++i) {
                float er = hs[i] - rec[i];
                for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] += 0.08f * er * h2s[j];
            }

            // Update T_fast and T_slow
            for (int i = 0; i < D_HID; ++i) {
                float ef = h_cur[i] - pf[i];
                float es = h_cur[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) {
                    T_fast[i * D_HID + j] = 0.992f * T_fast[i * D_HID + j] + 0.50f * ef * hs[j];
                    T_slow[i * D_HID + j] = 0.9995f * T_slow[i * D_HID + j] + 0.04f * es * hs[j];
                }
            }

            // Store ONLY compressed h2 cause (ZERO K/V target storage!)
            int match = -1; float bs = 0.78f;
            for (int m = 0; m < (int)causes.size(); ++m) {
                float s = cosine_sim(h2s.data(), causes[m].h2.data(), D_H2);
                if (s > bs) { bs = s; match = m; }
            }
            if (match >= 0) {
                causes[match].pe = 0.6f * causes[match].pe + 0.4f * pe;
            } else if ((int)causes.size() < MAX_CAUSES) {
                causes.push_back({h2s, pe, 0.0f});
            } else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = causes[m].pe - 0.8f * causes[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                causes[ev] = {h2s, pe, 0.0f};
            }
        }

        if (is_salient) {
            e_trace = h_cur;
        } else {
            for (int i = 0; i < D_HID; ++i) e_trace[i] *= 0.70f;
        }
    }

    void step_silent(int n_ticks) {
        if (causes.empty() || n_ticks <= 0) return;
        for (int t = 0; t < n_ticks; ++t) {
            int chosen = 0; float bsc = -1e9f;
            for (int m = 0; m < (int)causes.size(); ++m) {
                float sc = (0.05f + causes[m].pe) / (1.0f + 1.5f * causes[m].hab);
                if (sc > bsc) { bsc = sc; chosen = m; }
            }
            std::array<float, D_HID> h0{}, h1{}, h2_roll{};
            decode_h2(causes[chosen].h2.data(), h0.data());
            for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&T_fast[i * D_HID], h0.data(), D_HID);
            if (vec_norm(h1.data(), D_HID) < 0.25f) {
                causes[chosen].hab += 0.40f;
                continue;
            }
            l2_normalize(h1.data(), D_HID);
            bool ok2 = false;
            for (int i = 0; i < D_HID; ++i) h2_roll[i] = dot_vec(&T_fast[i * D_HID], h1.data(), D_HID);
            if (vec_norm(h2_roll.data(), D_HID) >= 0.25f) {
                l2_normalize(h2_roll.data(), D_HID);
                ok2 = true;
            }
            const float* target = (ok2 && std::fabs(val_port.eval(h2_roll.data())) >= 0.20f) ? h2_roll.data() : h1.data();
            std::array<float, D_HID> ps{};
            for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&T_slow[i * D_HID], h0.data(), D_HID);
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) T_slow[i * D_HID + j] += 0.30f * e * h0[j];
            }
            causes[chosen].hab += 0.40f;
        }
    }

    void observe_late_name(const float* x_vis, const float* x_txt) {
        std::array<float, D_HID> hv{}, ht{}, pred{};
        proj_vis(x_vis, hv.data());
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) pred[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) {
            float e = hv[i] - pred[i];
            for (int j = 0; j < D_HID; ++j) W_txt_to_vis[i * D_HID + j] += 0.45f * e * ht[j];
        }
    }

    float predict_vis_valence(const float* x_vis) const {
        std::array<float, D_HID> hs{}, ps{};
        proj_vis(x_vis, hs.data());
        for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&T_slow[i * D_HID], hs.data(), D_HID);
        return val_port.eval(ps.data());
    }

    float predict_txt_valence(const float* x_txt) const {
        std::array<float, D_HID> ht{}, hv_hat{}, ps{};
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) hv_hat[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        l2_normalize(hv_hat.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&T_slow[i * D_HID], hv_hat.data(), D_HID);
        return val_port.eval(ps.data());
    }

    bool check_finite() const {
        if (!all_finite(P_vis) || !all_finite(P_txt) || !all_finite(P_h2) || !all_finite(W2)) return false;
        if (!all_finite(T_fast) || !all_finite(T_slow) || !all_finite(W_txt_to_vis) || !all_finite(e_trace)) return false;
        if (!salience.check_finite() || !val_port.check_finite()) return false;
        for (const auto& c : causes) {
            if (!all_finite(c.h2) || !std::isfinite(c.pe) || !std::isfinite(c.hab)) return false;
        }
        return true;
    }
};

// 2. UNIFIED_HFC: Hopfield fast-weight bank + W_fast/W_slow + endogenous salience + continuous stream
struct UnifiedHFCClip {
    bool use_trace = true;
    std::vector<float> P_vis, P_txt;
    std::vector<float> W_fast, W_slow, W_txt_to_vis;
    std::array<float, D_HID> e_trace{};
    EndogenousSalience salience;
    ValencePort val_port;

    struct Slot { std::array<float, D_HID> k{}, v{}; float pe = 0.0f, hab = 0.0f; };
    std::vector<Slot> bank;

    UnifiedHFCClip(uint64_t seed, bool trace) : use_trace(trace) {
        P_vis = make_ortho_matrix(D_HID, D_IN, seed ^ 0x2111ULL);
        P_txt = make_ortho_matrix(D_HID, D_IN, seed ^ 0x2222ULL);
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        W_txt_to_vis.assign(D_HID * D_HID, 0.0f);
        e_trace.fill(0.0f);
    }

    void proj_vis(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_vis[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void proj_txt(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_txt[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void step_visual_frame(const float* x_vis, float v_ext) {
        std::array<float, D_HID> h_cur{};
        proj_vis(x_vis, h_cur.data());
        bool is_salient = salience.detect_and_update(h_cur.data());

        if (std::fabs(v_ext) > 0.5f) val_port.observe(h_cur.data(), v_ext);

        float tr_norm = vec_norm(e_trace.data(), D_HID);
        if (is_salient && tr_norm > 0.22f) {
            std::array<float, D_HID> hs = e_trace;
            l2_normalize(hs.data(), D_HID);
            std::array<float, D_HID> pf{}, ps{};
            for (int i = 0; i < D_HID; ++i) {
                pf[i] = dot_vec(&W_fast[i * D_HID], hs.data(), D_HID);
                ps[i] = dot_vec(&W_slow[i * D_HID], hs.data(), D_HID);
            }
            float pe2 = 0.0f;
            for (int i = 0; i < D_HID; ++i) { float e = h_cur[i] - (pf[i] + ps[i]); pe2 += e * e; }
            float pe = std::sqrt(pe2 / D_HID);

            for (int i = 0; i < D_HID; ++i) {
                float ef = h_cur[i] - pf[i];
                float es = h_cur[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) {
                    W_fast[i * D_HID + j] = 0.992f * W_fast[i * D_HID + j] + 0.50f * ef * hs[j];
                    W_slow[i * D_HID + j] = 0.9995f * W_slow[i * D_HID + j] + 0.04f * es * hs[j];
                }
            }
            int match = -1; float bs = 0.78f;
            for (int m = 0; m < (int)bank.size(); ++m) {
                float s = cosine_sim(hs.data(), bank[m].k.data(), D_HID);
                if (s > bs) { bs = s; match = m; }
            }
            if (match >= 0) {
                for (int d = 0; d < D_HID; ++d) {
                    bank[match].k[d] = 0.85f * bank[match].k[d] + 0.15f * hs[d];
                    bank[match].v[d] = 0.50f * bank[match].v[d] + 0.50f * h_cur[d];
                }
                l2_normalize(bank[match].k.data(), D_HID);
                l2_normalize(bank[match].v.data(), D_HID);
                bank[match].pe = 0.6f * bank[match].pe + 0.4f * pe;
            } else if ((int)bank.size() < 48) {
                bank.push_back({hs, h_cur, pe, 0.0f});
            }
        }

        if (is_salient) {
            e_trace = h_cur;
        } else {
            if (use_trace) {
                for (int i = 0; i < D_HID; ++i) e_trace[i] *= 0.70f;
            } else {
                e_trace.fill(0.0f);
            }
        }
    }

    bool hop_get(const float* q, float* out) const {
        for (int i = 0; i < D_HID; ++i) out[i] = 0.0f;
        if (bank.empty()) return false;
        std::vector<float> w(bank.size());
        float mx = -1e9f, mraw = -1e9f;
        for (size_t m = 0; m < bank.size(); ++m) {
            float s = cosine_sim(q, bank[m].k.data(), D_HID);
            if (s > mraw) mraw = s;
            w[m] = 14.0f * s; if (w[m] > mx) mx = w[m];
        }
        if (mraw < 0.55f) return false;
        float sum = 0.0f;
        for (size_t m = 0; m < bank.size(); ++m) { w[m] = std::exp(w[m] - mx); sum += w[m]; }
        for (size_t m = 0; m < bank.size(); ++m) {
            float wm = w[m] / (sum + 1e-9f);
            for (int d = 0; d < D_HID; ++d) out[d] += wm * bank[m].v[d];
        }
        l2_normalize(out, D_HID);
        return true;
    }

    void step_silent(int n_ticks) {
        if (bank.empty() || n_ticks <= 0) return;
        for (int t = 0; t < n_ticks; ++t) {
            int chosen = 0; float bsc = -1e9f;
            for (int m = 0; m < (int)bank.size(); ++m) {
                float sc = (0.05f + bank[m].pe) / (1.0f + 1.5f * bank[m].hab);
                if (sc > bsc) { bsc = sc; chosen = m; }
            }
            const auto& sl = bank[chosen];
            std::array<float, D_HID> v2{};
            bool ok2 = hop_get(sl.v.data(), v2.data());
            const float* target = (ok2 && std::fabs(val_port.eval(v2.data())) >= 0.20f) ? v2.data() : sl.v.data();
            std::array<float, D_HID> ps{};
            for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], sl.k.data(), D_HID);
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += 0.30f * e * sl.k[j];
            }
            bank[chosen].hab += 0.40f;
        }
    }

    void observe_late_name(const float* x_vis, const float* x_txt) {
        std::array<float, D_HID> hv{}, ht{}, pred{};
        proj_vis(x_vis, hv.data());
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) pred[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) {
            float e = hv[i] - pred[i];
            for (int j = 0; j < D_HID; ++j) W_txt_to_vis[i * D_HID + j] += 0.45f * e * ht[j];
        }
    }

    float predict_vis_valence(const float* x_vis) const {
        std::array<float, D_HID> hs{}, ps{};
        proj_vis(x_vis, hs.data());
        for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], hs.data(), D_HID);
        return val_port.eval(ps.data());
    }

    float predict_txt_valence(const float* x_txt) const {
        std::array<float, D_HID> ht{}, hv_hat{}, ps{};
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) hv_hat[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        l2_normalize(hv_hat.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], hv_hat.data(), D_HID);
        return val_port.eval(ps.data());
    }

    bool check_finite() const {
        if (!all_finite(P_vis) || !all_finite(P_txt)) return false;
        if (!all_finite(W_fast) || !all_finite(W_slow) || !all_finite(W_txt_to_vis) || !all_finite(e_trace)) return false;
        if (!salience.check_finite() || !val_port.check_finite()) return false;
        for (const auto& sl : bank) {
            if (!all_finite(sl.k) || !all_finite(sl.v) || !std::isfinite(sl.pe) || !std::isfinite(sl.hab)) return false;
        }
        return true;
    }
};

// 3. CONTINUOUS_LINEAR_EQUAL: Fair single-timescale continuous linear associative baseline
// Gets identical endogenous salience, leaky trace, and delayed-naming exposure, WITHOUT silent multi-hop consolidation.
struct ContinuousLinearEqual {
    std::vector<float> P_vis, P_txt;
    std::vector<float> W_vis, W_txt_to_vis;
    std::array<float, D_HID> e_trace{};
    EndogenousSalience salience;
    ValencePort val_port;

    explicit ContinuousLinearEqual(uint64_t seed) {
        P_vis = make_ortho_matrix(D_HID, D_IN, seed ^ 0x2111ULL);
        P_txt = make_ortho_matrix(D_HID, D_IN, seed ^ 0x2222ULL);
        W_vis.assign(D_HID * D_HID, 0.0f);
        W_txt_to_vis.assign(D_HID * D_HID, 0.0f);
        e_trace.fill(0.0f);
    }

    void proj_vis(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_vis[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void proj_txt(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_txt[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void step_visual_frame(const float* x_vis, float v_ext) {
        std::array<float, D_HID> h_cur{};
        proj_vis(x_vis, h_cur.data());
        bool is_salient = salience.detect_and_update(h_cur.data());

        if (std::fabs(v_ext) > 0.5f) val_port.observe(h_cur.data(), v_ext);

        float tr_norm = vec_norm(e_trace.data(), D_HID);
        if (is_salient && tr_norm > 0.22f) {
            std::array<float, D_HID> hs = e_trace;
            l2_normalize(hs.data(), D_HID);
            std::array<float, D_HID> pred{};
            for (int i = 0; i < D_HID; ++i) pred[i] = dot_vec(&W_vis[i * D_HID], hs.data(), D_HID);
            for (int i = 0; i < D_HID; ++i) {
                float e = h_cur[i] - pred[i];
                for (int j = 0; j < D_HID; ++j) W_vis[i * D_HID + j] = 0.996f * W_vis[i * D_HID + j] + 0.35f * e * hs[j];
            }
        }

        if (is_salient) e_trace = h_cur;
        else for (int i = 0; i < D_HID; ++i) e_trace[i] *= 0.70f;
    }

    void observe_late_name(const float* x_vis, const float* x_txt) {
        std::array<float, D_HID> hv{}, ht{}, pred{};
        proj_vis(x_vis, hv.data());
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) pred[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) {
            float e = hv[i] - pred[i];
            for (int j = 0; j < D_HID; ++j) W_txt_to_vis[i * D_HID + j] += 0.45f * e * ht[j];
        }
    }

    float predict_vis_valence(const float* x_vis) const {
        std::array<float, D_HID> hs{}, p1{};
        proj_vis(x_vis, hs.data());
        for (int i = 0; i < D_HID; ++i) p1[i] = dot_vec(&W_vis[i * D_HID], hs.data(), D_HID);
        return val_port.eval(p1.data());
    }

    float predict_txt_valence(const float* x_txt) const {
        std::array<float, D_HID> ht{}, hv_hat{}, p1{};
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) hv_hat[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        l2_normalize(hv_hat.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) p1[i] = dot_vec(&W_vis[i * D_HID], hv_hat.data(), D_HID);
        return val_port.eval(p1.data());
    }

    bool check_finite() const {
        return all_finite(P_vis) && all_finite(P_txt) && all_finite(W_vis) &&
               all_finite(W_txt_to_vis) && all_finite(e_trace) &&
               salience.check_finite() && val_port.check_finite();
    }
};

// 4. EXPLICIT_GRAPH_EQUAL: Discrete prototype graph with endogenous salience, trace-bridged edges,
//    AND equal delayed-naming visual-text co-occurrence prototype linking!
struct ExplicitGraphEqual {
    struct Node { std::array<float, D_IN> p{}; float val = 0.0f; };
    struct TextNode { std::array<float, D_IN> p{}; int vis_node = -1; };
    std::vector<Node> nodes;
    std::vector<TextNode> txt_nodes;
    std::map<int, int> edges;

    std::array<float, D_IN> x_bg{}, x_prev{}, x_trace{};
    bool init = false;
    int last_salient = -1;
    int trace_age = 99;

    int find_or_add_vis(const float* x, bool add) {
        int best = -1; float bs = add ? 0.45f : 0.25f;
        for (int i = 0; i < (int)nodes.size(); ++i) {
            float s = cosine_sim(x, nodes[i].p.data(), D_IN);
            if (s > bs) { bs = s; best = i; }
        }
        if (best >= 0) {
            if (add) {
                for (int d = 0; d < D_IN; ++d) nodes[best].p[d] = 0.85f * nodes[best].p[d] + 0.15f * x[d];
                l2_normalize(nodes[best].p.data(), D_IN);
            }
            return best;
        }
        if (!add) return -1;
        Node n; std::memcpy(n.p.data(), x, D_IN * sizeof(float));
        nodes.push_back(n);
        return (int)nodes.size() - 1;
    }

    int find_or_add_txt(const float* xt, bool add, int vis_target) {
        int best = -1; float bs = add ? 0.45f : 0.25f;
        for (int i = 0; i < (int)txt_nodes.size(); ++i) {
            float s = cosine_sim(xt, txt_nodes[i].p.data(), D_IN);
            if (s > bs) { bs = s; best = i; }
        }
        if (best >= 0) {
            if (add) {
                for (int d = 0; d < D_IN; ++d) txt_nodes[best].p[d] = 0.85f * txt_nodes[best].p[d] + 0.15f * xt[d];
                l2_normalize(txt_nodes[best].p.data(), D_IN);
                if (vis_target >= 0) txt_nodes[best].vis_node = vis_target;
            }
            return best;
        }
        if (!add) return -1;
        TextNode tn; std::memcpy(tn.p.data(), xt, D_IN * sizeof(float));
        tn.vis_node = vis_target;
        txt_nodes.push_back(tn);
        return (int)txt_nodes.size() - 1;
    }

    void step_visual_frame(const float* x, float v_ext) {
        if (!init) {
            std::memcpy(x_bg.data(), x, D_IN * sizeof(float));
            std::memcpy(x_prev.data(), x, D_IN * sizeof(float));
            init = true;
            return;
        }
        float bg_nov = 1.0f - cosine_sim(x, x_bg.data(), D_IN);
        float frame_chg = 1.0f - cosine_sim(x, x_prev.data(), D_IN);
        bool salient = (bg_nov > 0.32f && frame_chg > 0.22f);
        float alpha_bg = salient ? 0.01f : 0.25f;
        for (int d = 0; d < D_IN; ++d) x_bg[d] = (1.0f - alpha_bg) * x_bg[d] + alpha_bg * x[d];
        l2_normalize(x_bg.data(), D_IN);
        std::memcpy(x_prev.data(), x, D_IN * sizeof(float));

        if (!salient) {
            trace_age++;
            return;
        }
        int cur = find_or_add_vis(x, true);
        if (std::fabs(v_ext) > 0.5f) nodes[cur].val = v_ext;
        if (last_salient >= 0 && trace_age <= 4) edges[last_salient] = cur;
        last_salient = cur;
        trace_age = 0;
    }

    void observe_late_name(const float* x_vis, const float* x_txt) {
        int vn = find_or_add_vis(x_vis, false);
        if (vn >= 0) find_or_add_txt(x_txt, true, vn);
    }

    float predict_from_node(int cur) const {
        if (cur < 0) return 0.0f;
        for (int hop = 0; hop < 3; ++hop) {
            auto it = edges.find(cur);
            if (it == edges.end()) break;
            cur = it->second;
            if (std::fabs(nodes[cur].val) > 0.5f) return nodes[cur].val;
        }
        return 0.0f;
    }

    float predict_vis_valence(const float* x) {
        return predict_from_node(find_or_add_vis(x, false));
    }

    float predict_txt_valence(const float* xt) {
        int ti = find_or_add_txt(xt, false, -1);
        if (ti < 0) return 0.0f;
        return predict_from_node(txt_nodes[ti].vis_node);
    }

    bool check_finite() const {
        if (!all_finite(x_bg) || !all_finite(x_prev) || !all_finite(x_trace)) return false;
        for (const auto& n : nodes) if (!all_finite(n.p) || !std::isfinite(n.val)) return false;
        for (const auto& t : txt_nodes) if (!all_finite(t.p)) return false;
        return true;
    }
};

struct E4B2Metrics {
    uint64_t seed = 0;
    double async_2hop_acc = 0.0;
    double pixel_comp_scene_acc = 0.0;
    double late_naming_txt_acc = 0.0;
    bool is_finite = false;
};

static E4B2Metrics run_e4_b2(
    const ClipBank& img_bank,
    const CompBank& comp_bank,
    const ClipBank& txt_bank,
    uint64_t seed,
    const std::string& mode
) {
    std::mt19937_64 rng(seed ^ 0x5010E4B2ULL);
    std::array<int, N_ROLES> perm = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::shuffle(perm.begin(), perm.end(), rng);
    int rA1 = perm[0], rB1 = perm[1], rSAFE = perm[2];
    int rA2 = perm[3], rB2 = perm[4], rHAZ  = perm[5];
    int rBG1 = perm[6], rBG2 = perm[7], rBG3 = perm[8];
    int bgs[3] = {rBG1, rBG2, rBG3};

    auto pick_tr = [&](const ClipBank& cb, int r) -> const float* {
        return cb.train_vecs[r][rng() % cb.train_vecs[r].size()].data();
    };

    bool is_pc = (mode == "UNIFIED_PC_FIELD" || mode == "UNIFIED_PC_FIELD_NO_REST");
    bool is_hfc = (mode == "UNIFIED_HFC" || mode == "UNIFIED_HFC_NO_REST" ||
                   mode == "UNIFIED_HFC_NO_TRACE" || mode == "UNIFIED_HFC_SHUF_ORDER_KEEP_VALENCE");
    bool is_lin = (mode == "CONTINUOUS_LINEAR_EQUAL");
    bool is_graph = (mode == "EXPLICIT_GRAPH_EQUAL");
    bool is_enc_nn = (mode == "ENCODER_ONLY_NN");

    bool no_rest = (mode == "UNIFIED_PC_FIELD_NO_REST" || mode == "UNIFIED_HFC_NO_REST");
    bool no_trace = (mode == "UNIFIED_HFC_NO_TRACE");
    bool shuf_order = (mode == "UNIFIED_HFC_SHUF_ORDER_KEEP_VALENCE");

    UnifiedPCFieldClip pc(seed);
    UnifiedHFCClip hfc(seed, !no_trace);
    ContinuousLinearEqual lin(seed);
    ExplicitGraphEqual graph;

    auto send_frame = [&](const float* x, float v) {
        if (is_pc) pc.step_visual_frame(x, v);
        else if (is_hfc) hfc.step_visual_frame(x, v);
        else if (is_lin) lin.step_visual_frame(x, v);
        else if (is_graph) graph.step_visual_frame(x, v);
    };

    // Continuous drifting ambient background generator (repeating/slowly-drifting frames)
    std::array<float, D_IN> bg_cur{}, bg_tgt{};
    std::memcpy(bg_cur.data(), pick_tr(img_bank, bgs[0]), D_IN * sizeof(float));
    std::memcpy(bg_tgt.data(), pick_tr(img_bank, bgs[1]), D_IN * sizeof(float));
    int bg_step_cnt = 0;

    auto emit_bg_frames = [&](int count) {
        for (int k = 0; k < count; ++k) {
            for (int d = 0; d < D_IN; ++d) bg_cur[d] = 0.94f * bg_cur[d] + 0.06f * bg_tgt[d];
            l2_normalize(bg_cur.data(), D_IN);
            send_frame(bg_cur.data(), 0.0f);
            bg_step_cnt++;
            if (bg_step_cnt % 18 == 0) {
                std::memcpy(bg_tgt.data(), pick_tr(img_bank, bgs[rng() % 3]), D_IN * sizeof(float));
            }
        }
    };

    // Warm up endogenous ambient background for 5 ticks (NO reset_stream!)
    emit_bg_frames(5);

    // Phase 1: Continuous Asynchronous Variable-Lag Visual Stream (ZERO text, ZERO oracle salience, ZERO trace reset!)
    struct PairDef { int s, d; float vs, vd; };
    std::vector<PairDef> pairs;
    if (!shuf_order) {
        pairs = {
            {rA1, rB1, 0.0f, 0.0f}, {rB1, rSAFE, 0.0f, +1.0f},
            {rA2, rB2, 0.0f, 0.0f}, {rB2, rHAZ,  0.0f, -1.0f}
        };
    } else {
        // Temporal-order-only control: reverse transition order while KEEPING exact same valence events!
        pairs = {
            {rSAFE, rB1, +1.0f, 0.0f}, {rB1, rA1, 0.0f, 0.0f},
            {rHAZ,  rB2, -1.0f, 0.0f}, {rB2, rA2, 0.0f, 0.0f}
        };
    }

    for (int ep = 0; ep < 14; ++ep) {
        for (const auto& p : pairs) {
            const float* xs = pick_tr(img_bank, p.s);
            const float* xd = pick_tr(img_bank, p.d);
            send_frame(xs, p.vs);
            int lag = 1 + static_cast<int>(rng() % 3); // Variable lag 1..3 drifting BG frames
            emit_bg_frames(lag);
            send_frame(xd, p.vd);
            emit_bg_frames(6); // Natural inter-episode background gap (no reset_stream!)
        }
        if (!no_rest) {
            if (is_pc) pc.step_silent(12);
            else if (is_hfc) hfc.step_silent(12);
        }
    }

    // Phase 2: Equal Delayed Naming (visual-text co-occurrence for A1, A2 ONLY, ZERO consequence labels!)
    if (!is_enc_nn) {
        for (int ep = 0; ep < 10; ++ep) {
            const float* xv1 = pick_tr(img_bank, rA1);
            const float* xt1 = pick_tr(txt_bank, rA1);
            const float* xv2 = pick_tr(img_bank, rA2);
            const float* xt2 = pick_tr(txt_bank, rA2);
            if (is_pc) { pc.observe_late_name(xv1, xt1); pc.observe_late_name(xv2, xt2); }
            else if (is_hfc) { hfc.observe_late_name(xv1, xt1); hfc.observe_late_name(xv2, xt2); }
            else if (is_lin) { lin.observe_late_name(xv1, xt1); lin.observe_late_name(xv2, xt2); }
            else if (is_graph) { graph.observe_late_name(xv1, xt1); graph.observe_late_name(xv2, xt2); }
        }
    }

    // Multi-exemplar mean prototypes for ENCODER_ONLY_NN
    std::array<float, D_IN> img_proto_safe{}, img_proto_haz{};
    std::array<float, D_IN> txt_proto_safe{}, txt_proto_haz{};
    for (const auto& v : img_bank.train_vecs[rSAFE]) for (int d = 0; d < D_IN; ++d) img_proto_safe[d] += v[d];
    for (const auto& v : img_bank.train_vecs[rHAZ])  for (int d = 0; d < D_IN; ++d) img_proto_haz[d]  += v[d];
    for (const auto& v : txt_bank.train_vecs[rSAFE]) for (int d = 0; d < D_IN; ++d) txt_proto_safe[d] += v[d];
    for (const auto& v : txt_bank.train_vecs[rHAZ])  for (int d = 0; d < D_IN; ++d) txt_proto_haz[d]  += v[d];
    l2_normalize(img_proto_safe.data(), D_IN);
    l2_normalize(img_proto_haz.data(), D_IN);
    l2_normalize(txt_proto_safe.data(), D_IN);
    l2_normalize(txt_proto_haz.data(), D_IN);

    auto eval_vis = [&](const float* x) -> float {
        if (is_enc_nn) return cosine_sim(x, img_proto_safe.data(), D_IN) - cosine_sim(x, img_proto_haz.data(), D_IN);
        if (is_pc) return pc.predict_vis_valence(x);
        if (is_hfc) return hfc.predict_vis_valence(x);
        if (is_lin) return lin.predict_vis_valence(x);
        return graph.predict_vis_valence(x);
    };

    auto eval_txt = [&](const float* xt) -> float {
        if (is_enc_nn) return cosine_sim(xt, txt_proto_safe.data(), D_IN) - cosine_sim(xt, txt_proto_haz.data(), D_IN);
        if (is_pc) return pc.predict_txt_valence(xt);
        if (is_hfc) return hfc.predict_txt_valence(xt);
        if (is_lin) return lin.predict_txt_valence(xt);
        return graph.predict_txt_valence(xt);
    };

    // Held-Out Evaluation (official test split + REAL pixel-composed collages!)
    E4B2Metrics m;
    m.seed = seed;
    int n_a = 0, ok_a = 0, n_c = 0, ok_c = 0, n_t = 0, ok_t = 0;

    int n_te = std::min((int)img_bank.test_vecs[rA1].size(), (int)img_bank.test_vecs[rA2].size());
    for (int i = 0; i < n_te; ++i) {
        const float* x1 = img_bank.test_vecs[rA1][i].data();
        const float* x2 = img_bank.test_vecs[rA2][i].data();
        if (eval_vis(x1) > 0.08f) ok_a++;
        if (eval_vis(x2) < -0.08f) ok_a++;
        n_a += 2;

        const float* t1 = txt_bank.test_vecs[rA1][i % txt_bank.test_vecs[rA1].size()].data();
        const float* t2 = txt_bank.test_vecs[rA2][i % txt_bank.test_vecs[rA2].size()].data();
        if (eval_txt(t1) > 0.08f) ok_t++;
        if (eval_txt(t2) < -0.08f) ok_t++;
        n_t += 2;
    }

    // Real 64x64 pixel-composed multi-object collages from pixel_comp_zca.bin
    for (const auto& item : comp_bank.items) {
        bool bg_match = (item.bg == rBG1 || item.bg == rBG2 || item.bg == rBG3);
        if (!bg_match) continue;
        if (item.fg == rA1) {
            if (eval_vis(item.vec.data()) > 0.08f) ok_c++;
            n_c++;
        } else if (item.fg == rA2) {
            if (eval_vis(item.vec.data()) < -0.08f) ok_c++;
            n_c++;
        }
    }

    if (n_a == 0 || n_c == 0 || n_t == 0) {
        throw std::runtime_error("FAIL-CLOSED: Zero evaluation items");
    }

    m.async_2hop_acc = ok_a / static_cast<double>(n_a);
    m.pixel_comp_scene_acc = ok_c / static_cast<double>(n_c);
    m.late_naming_txt_acc = ok_t / static_cast<double>(n_t);

    if (is_pc) m.is_finite = pc.check_finite();
    else if (is_hfc) m.is_finite = hfc.check_finite();
    else if (is_lin) m.is_finite = lin.check_finite();
    else if (is_graph) m.is_finite = graph.check_finite();
    else m.is_finite = all_finite(img_proto_safe) && all_finite(img_proto_haz) &&
                       all_finite(txt_proto_safe) && all_finite(txt_proto_haz);

    return m;
}

} // namespace so10e4

int main(int argc, char** argv) {
    uint64_t seed_start = 19811;
    int n_roots = 4;
    const char* home_env = std::getenv("HOME");
    std::string home = home_env ? std::string(home_env) : ".";
    std::string data_dir = home + "/sc-so10-pixel-clip";
    std::string single_bin, comp_bin, txt_bin, manifest_path;
    std::string single_sha = so10e4::PINNED_SINGLE_SHA;
    std::string comp_sha   = so10e4::PINNED_COMP_SHA;
    std::string txt_sha    = so10e4::PINNED_TXT_SHA;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--single-bin" && i + 1 < argc) single_bin = argv[++i];
        else if (a == "--comp-bin" && i + 1 < argc) comp_bin = argv[++i];
        else if (a == "--txt-bin" && i + 1 < argc) txt_bin = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
        else if (a == "--single-sha" && i + 1 < argc) single_sha = argv[++i];
        else if (a == "--comp-sha" && i + 1 < argc) comp_sha = argv[++i];
        else if (a == "--txt-sha" && i + 1 < argc) txt_sha = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    if (single_bin.empty()) single_bin = data_dir + "/pixel_single_zca.bin";
    if (comp_bin.empty()) comp_bin = data_dir + "/pixel_comp_zca.bin";
    if (txt_bin.empty()) txt_bin = data_dir + "/pixel_text_zca.bin";
    if (manifest_path.empty()) manifest_path = data_dir + "/manifest.json";

    if (single_sha.empty() || comp_sha.empty() || txt_sha.empty()) {
        std::ifstream mfs(manifest_path);
        if (!mfs) {
            std::cerr << "FAIL-CLOSED: Cannot open manifest " << manifest_path
                      << " and no explicit --single-sha/--comp-sha/--txt-sha given.\n";
            return 2;
        }
        std::string mtxt((std::istreambuf_iterator<char>(mfs)), std::istreambuf_iterator<char>());
        if (single_sha.empty()) single_sha = so10e4::extract_manifest_sha(mtxt, "pixel_single_zca.bin");
        if (comp_sha.empty()) comp_sha = so10e4::extract_manifest_sha(mtxt, "pixel_comp_zca.bin");
        if (txt_sha.empty()) txt_sha = so10e4::extract_manifest_sha(mtxt, "pixel_text_zca.bin");
    }

    so10e4::ClipBank img_bank, txt_bank;
    so10e4::CompBank comp_bank;
    img_bank.load_fail_closed(single_bin, single_sha);
    comp_bank.load_fail_closed(comp_bin, comp_sha);
    txt_bank.load_fail_closed(txt_bin, txt_sha);

    std::vector<std::string> arms = {
        "UNIFIED_PC_FIELD",
        "UNIFIED_PC_FIELD_NO_REST",
        "UNIFIED_HFC",
        "UNIFIED_HFC_NO_REST",
        "UNIFIED_HFC_NO_TRACE",
        "UNIFIED_HFC_SHUF_ORDER_KEEP_VALENCE",
        "EXPLICIT_GRAPH_EQUAL",
        "CONTINUOUS_LINEAR_EQUAL",
        "ENCODER_ONLY_NN"
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E4_PIXEL_CLIP_LIFE\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"pixel_single_sha256\": \"" << img_bank.sha256 << "\",\n";
    js << "  \"pixel_comp_sha256\": \"" << comp_bank.sha256 << "\",\n";
    js << "  \"pixel_text_sha256\": \"" << txt_bank.sha256 << "\",\n";
    js << "  \"arms\": {\n";

    std::printf("SHA256 single=%s\n", img_bank.sha256.c_str());
    std::printf("SHA256 comp  =%s\n", comp_bank.sha256.c_str());
    std::printf("SHA256 text  =%s\n\n", txt_bank.sha256.c_str());
    std::printf("%-36s | %8s %8s %8s | %s\n", "ARM", "ASYNC_2H", "PIX_COMP", "LATE_TXT", "FIN");
    std::printf("%s\n", std::string(72, '-').c_str());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<so10e4::E4B2Metrics> res;
        bool fin_all = true;
        for (int r = 0; r < n_roots; ++r) {
            auto m = so10e4::run_e4_b2(img_bank, comp_bank, txt_bank, seed_start + r, arms[ai]);
            fin_all = fin_all && m.is_finite;
            res.push_back(m);
        }
        auto mn = [&](auto g) { double s = 0.0; for (const auto& x : res) s += g(x); return s / res.size(); };
        double a2 = mn([](const auto& x) { return x.async_2hop_acc; });
        double pc = mn([](const auto& x) { return x.pixel_comp_scene_acc; });
        double lt = mn([](const auto& x) { return x.late_naming_txt_acc; });
        std::printf("%-36s | %8.3f %8.3f %8.3f | %s\n", arms[ai].c_str(), a2, pc, lt, fin_all ? "OK" : "FAIL");

        js << "    \"" << arms[ai] << "\": {\n";
        js << "      \"async_2hop_acc\": " << a2 << ",\n";
        js << "      \"pixel_comp_scene_acc\": " << pc << ",\n";
        js << "      \"late_naming_txt_acc\": " << lt << ",\n";
        js << "      \"is_finite_all\": " << (fin_all ? "true" : "false") << ",\n";
        js << "      \"per_root\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed
               << ",\"async_2h\":" << res[r].async_2hop_acc
               << ",\"pix_comp\":" << res[r].pixel_comp_scene_acc
               << ",\"late_txt\":" << res[r].late_naming_txt_acc
               << ",\"finite\":" << (res[r].is_finite ? "true" : "false") << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << js.str();
    }
    return 0;
}
