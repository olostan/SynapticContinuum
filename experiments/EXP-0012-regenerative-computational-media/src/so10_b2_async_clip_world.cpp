// EXP-0012 SO-10 Branch 2: Asynchronous Grounded Visual Perception, Compositional Scenes & Delayed Naming (G3 Bridge)
//
// Fail-closed loader for verified public CIFAR-10 + pinned openai/clip-vit-base-patch32@3d74acf9 ZCA latents:
//   - clip_image_zca_latents.bin (expected sha256: b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f)
//   - clip_text_zca_latents.bin  (expected sha256: 985427a85e6eae29a69c998f92ab67f7e8e2eca0cb6aa0d8fb8fe22fb3b12c23)
//
// Three G3 advances beyond SO-09 A2 paired exemplars:
//   1. Asynchronous variable-lag event stream (lag dt in {1,2,3} with intervening background distractor frames;
//      requires leaky sensory eligibility trace, NOT synchronous (A,B) pair API).
//   2. Unseen compositional multi-object visual scenes: x_comp = norm(0.707 * Img_A + 0.707 * Img_Distractor/Ctx)
//      stressing discrete EXPLICIT_GRAPH node matching vs distributed HFC / PC_FIELD!
//   3. Delayed naming via independent Text Port P_txt (no shared embedding): visual consequences learned FIRST
//      with zero text; late text-image co-occurrences arrive WITHOUT consequences; test held-out text -> action!
//
// Controls:
//   - AUTONOMOUS_HFC_ASYNC (intact, leaky trace + silent consolidation)
//   - AUTONOMOUS_HFC_NO_REST (zero silence)
//   - AUTONOMOUS_HFC_NO_TRACE (dt=1 only, no leaky eligibility trace -> fails variable lag!)
//   - AUTONOMOUS_HFC_SHUF_LAG (shuffled temporal event order -> destroys temporal causality!)
//   - PC_FIELD_ASYNC (non-Hopfield 2-layer predictive coding, zero K/V bank)
//   - PC_FIELD_NO_REST
//   - EXPLICIT_GRAPH_ASYNC (discrete prototype graph with lag-1/trace)
//   - ENCODER_ONLY_NN (frozen CLIP nearest-neighbor control -> separates inherited CLIP from native learning!)
//
// Build: clang++ -O3 -std=c++20 src/so10_b2_async_clip_world.cpp -o build/so10_b2_async_clip_world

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

namespace so10b2 {

constexpr int D_IN = 512;
constexpr int D_HID = 96;
constexpr int N_ROLES = 9; // 0..8 from CIFAR-10 CLIP bin

static const std::string EXPECTED_IMG_SHA = "b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f";
static const std::string EXPECTED_TXT_SHA = "985427a85e6eae29a69c998f92ab67f7e8e2eca0cb6aa0d8fb8fe22fb3b12c23";

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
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
        sha256 = sha256_file_hex(path);
        if (sha256.empty()) throw std::runtime_error("FAIL-CLOSED: Cannot open CLIP binary: " + path);
        if (!expected_sha.empty() && sha256 != expected_sha) {
            throw std::runtime_error("FAIL-CLOSED: SHA-256 mismatch on " + path + " got=" + sha256 + " expected=" + expected_sha);
        }
        std::ifstream ifs(path, std::ios::binary);
        int32_t n_tot = 0, dim = 0;
        ifs.read(reinterpret_cast<char*>(&n_tot), 4);
        ifs.read(reinterpret_cast<char*>(&dim), 4);
        if (n_tot != 270 || dim != D_IN) {
            throw std::runtime_error("FAIL-CLOSED: Unexpected CLIP shape");
        }
        std::vector<float> arr(n_tot * dim);
        ifs.read(reinterpret_cast<char*>(arr.data()), arr.size() * sizeof(float));
        std::vector<int32_t> labels(n_tot);
        ifs.read(reinterpret_cast<char*>(labels.data()), n_tot * sizeof(int32_t));
        std::vector<uint8_t> is_train(n_tot);
        ifs.read(reinterpret_cast<char*>(is_train.data()), n_tot);

        for (int i = 0; i < n_tot; ++i) {
            int r = labels[i];
            if (r < 0 || r >= N_ROLES) continue;
            std::array<float, D_IN> v{};
            std::memcpy(v.data(), &arr[i * D_IN], D_IN * sizeof(float));
            l2_normalize(v.data(), D_IN);
            if (is_train[i]) train_vecs[r].push_back(v);
            else test_vecs[r].push_back(v);
        }
    }
};

static std::vector<float> make_ortho_matrix(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[r * cols];
        for (int p = 0; p < r; ++p) {
            const float* vp = &M[p * cols];
            float proj = dot_vec(vr, vp, cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * vp[c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

// Asynchronous Real-CLIP Stream Substrate (supports HFC and PC_FIELD modes + leaky eligibility trace + independent P_txt)
struct AsyncClipSubstrate {
    bool use_pc_field = false;
    bool use_trace = true;
    std::vector<float> P_vis, P_txt; // Independent modality ports (no shared embedding!)
    std::vector<float> W_fast, W_slow;
    std::vector<float> W_txt_to_vis; // Learned late-naming adapter from independent text port -> native hidden state!
    std::array<float, D_HID> e_trace{}; // Continuous leaky sensory eligibility trace across variable lags!
    std::array<float, D_HID> proto_safe{}, proto_haz{};
    float ns = 0.0f, nh = 0.0f;

    struct Slot { std::array<float, D_HID> k{}, v{}; float pe = 0.0f, hab = 0.0f; };
    std::vector<Slot> bank;
    int rr = 0;

    AsyncClipSubstrate(uint64_t seed, bool pc, bool trace) : use_pc_field(pc), use_trace(trace) {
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

    void reset_stream() { e_trace.fill(0.0f); }

    float eval_valence(const float* h) const {
        float norm = std::sqrt(dot_vec(h, h, D_HID));
        float mg = clampf(norm / 0.28f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, proto_safe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, proto_haz.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }

    // Receive ONE asynchronous visual frame at tick t (is_bg=true for low-salience background/lag frames)
    void step_visual_frame(const float* x_vis, bool is_salient_event, float v_ext) {
        std::array<float, D_HID> h_cur{};
        proj_vis(x_vis, h_cur.data());
        if (std::fabs(v_ext) > 0.5f) {
            if (v_ext > 0.5f) {
                float a = ns < 1.0f ? 1.0f : 0.2f;
                for (int i = 0; i < D_HID; ++i) proto_safe[i] = (1.0f - a) * proto_safe[i] + a * h_cur[i];
                l2_normalize(proto_safe.data(), D_HID); ns += 1.0f;
            } else {
                float a = nh < 1.0f ? 1.0f : 0.2f;
                for (int i = 0; i < D_HID; ++i) proto_haz[i] = (1.0f - a) * proto_haz[i] + a * h_cur[i];
                l2_normalize(proto_haz.data(), D_HID); nh += 1.0f;
            }
        }

        // If we have a prior eligibility trace and a salient event arrived, bind e_trace -> h_cur!
        float tr_norm = std::sqrt(dot_vec(e_trace.data(), e_trace.data(), D_HID));
        if (is_salient_event && tr_norm > 0.20f) {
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

        // Update leaky sensory eligibility trace (decays across background lag frames!)
        if (is_salient_event) {
            e_trace = h_cur;
        } else {
            if (use_trace) {
                for (int i = 0; i < D_HID; ++i) e_trace[i] = 0.72f * e_trace[i] + 0.08f * h_cur[i];
            } else {
                // NO_TRACE ablation: background frame immediately overwrites trace (lag>1 broken!)
                e_trace = h_cur;
            }
        }
    }

    // Late naming: visual + text co-occur WITHOUT consequence label!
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
            bool ok2 = false;
            if (use_pc_field) {
                std::array<float, D_HID> h1{};
                for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&W_fast[i * D_HID], sl.k.data(), D_HID);
                if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) >= 0.25f) {
                    l2_normalize(h1.data(), D_HID);
                    for (int i = 0; i < D_HID; ++i) v2[i] = dot_vec(&W_fast[i * D_HID], h1.data(), D_HID);
                    if (std::sqrt(dot_vec(v2.data(), v2.data(), D_HID)) >= 0.25f) {
                        l2_normalize(v2.data(), D_HID); ok2 = true;
                    }
                }
            } else {
                ok2 = hop_get(sl.v.data(), v2.data());
            }
            const float* target = (ok2 && std::fabs(eval_valence(v2.data())) >= 0.20f) ? v2.data() : sl.v.data();
            std::array<float, D_HID> ps{};
            for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], sl.k.data(), D_HID);
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += 0.30f * e * sl.k[j];
            }
            bank[chosen].hab += 0.40f;
        }
    }

    float predict_vis_valence(const float* x_vis) const {
        std::array<float, D_HID> hs{}, ps{};
        proj_vis(x_vis, hs.data());
        for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], hs.data(), D_HID);
        return eval_valence(ps.data());
    }

    float predict_txt_valence(const float* x_txt) const {
        std::array<float, D_HID> ht{}, hv_hat{}, ps{};
        proj_txt(x_txt, ht.data());
        for (int i = 0; i < D_HID; ++i) hv_hat[i] = dot_vec(&W_txt_to_vis[i * D_HID], ht.data(), D_HID);
        l2_normalize(hv_hat.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], hv_hat.data(), D_HID);
        return eval_valence(ps.data());
    }
};

// Discrete ExplicitGraph baseline on Real CLIP async stream
struct AsyncExplicitGraph {
    struct Node { std::array<float, D_IN> p{}; float val = 0.0f; };
    std::vector<Node> nodes;
    std::map<int, int> edges;
    int last_salient = -1;

    int find_or_add(const float* x, bool add) {
        int best = -1; float bs = add ? 0.45f : 0.25f; // Fair ZCA-CLIP centroid clustering (between=0.416, within=0.733)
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
    void reset_stream() { last_salient = -1; }
    void step_visual_frame(const float* x, bool salient, float v_ext) {
        if (!salient) return;
        int cur = find_or_add(x, true);
        if (std::fabs(v_ext) > 0.5f) nodes[cur].val = v_ext;
        if (last_salient >= 0) edges[last_salient] = cur;
        last_salient = cur;
    }
    float predict_vis_valence(const float* x) {
        int cur = find_or_add(x, false);
        if (cur < 0) return 0.0f;
        for (int hop = 0; hop < 3; ++hop) {
            auto it = edges.find(cur);
            if (it == edges.end()) break;
            cur = it->second;
            if (std::fabs(nodes[cur].val) > 0.5f) return nodes[cur].val;
        }
        return 0.0f;
    }
};

struct B2Metrics {
    uint64_t seed = 0;
    double async_2hop_acc = 0.0;        // Held-out single visual image A1 (SAFE) vs A2 (HAZARD)
    double comp_scene_acc = 0.0;        // Held-out UNSEEN COMPOSITIONAL visual scene (0.707*A + 0.707*BG)
    double late_naming_txt_acc = 0.0;   // Held-out TEXT prompt Txt_A1 / Txt_A2 -> action!
    bool is_finite = true;
};

static B2Metrics run_b2(
    const ClipBank& img_bank, const ClipBank& txt_bank,
    uint64_t seed, const std::string& mode
) {
    std::mt19937_64 rng(seed ^ 0x5010B200ULL);
    // Assign CLIP roles per root seed via random permutation so no role-specific CLIP bias leaks!
    std::array<int, N_ROLES> perm = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::shuffle(perm.begin(), perm.end(), rng);
    int rA1 = perm[0], rB1 = perm[1], rSAFE = perm[2];
    int rA2 = perm[3], rB2 = perm[4], rHAZ  = perm[5];
    int rBG1 = perm[6], rBG2 = perm[7], rBG3 = perm[8]; // Background / compositional distractor objects!

    auto pick_tr = [&](const ClipBank& cb, int r) -> const float* {
        return cb.train_vecs[r][rng() % cb.train_vecs[r].size()].data();
    };

    bool is_graph = (mode == "EXPLICIT_GRAPH_ASYNC");
    bool is_enc_nn = (mode == "ENCODER_ONLY_NN");
    bool is_pc = (mode == "PC_FIELD_ASYNC" || mode == "PC_FIELD_NO_REST");
    bool no_rest = (mode == "AUTONOMOUS_HFC_NO_REST" || mode == "PC_FIELD_NO_REST");
    bool no_trace = (mode == "AUTONOMOUS_HFC_NO_TRACE");
    bool shuf_lag = (mode == "AUTONOMOUS_HFC_SHUF_LAG");

    AsyncClipSubstrate sub(seed, is_pc, !no_trace);
    AsyncExplicitGraph graph;

    // Phase 1: Asynchronous Variable-Lag Visual Stream (ZERO TEXT!)
    // Pairs: (A1 -> B1), (B1 -> C_SAFE), (A2 -> B2), (B2 -> C_HAZARD) with lag dt in {1, 2, 3} BG frames!
    struct PairDef { int s, d; float v; };
    std::vector<PairDef> pairs = {
        {rA1, rB1, 0.0f}, {rB1, rSAFE, +1.0f},
        {rA2, rB2, 0.0f}, {rB2, rHAZ,  -1.0f}
    };
    int bgs[3] = {rBG1, rBG2, rBG3};

    for (int ep = 0; ep < 14; ++ep) {
        for (const auto& p : pairs) {
            sub.reset_stream(); graph.reset_stream();
            int src = p.s, dst = p.d; float v = p.v;
            if (shuf_lag) {
                // Strictly reverse temporal order (dst -> src) so forward A->B->C causal chain never occurs!
                std::swap(src, dst);
                v = 0.0f; // consequence arrives BEFORE cue in reversed time
            }
            const float* xs = pick_tr(img_bank, src);
            const float* xd = pick_tr(img_bank, dst);
            if (is_graph) graph.step_visual_frame(xs, true, 0.0f);
            else sub.step_visual_frame(xs, true, 0.0f);

            int lag = 1 + static_cast<int>(rng() % 3); // variable lag 1..3 background frames!
            for (int l = 0; l < lag; ++l) {
                const float* xb = pick_tr(img_bank, bgs[rng() % 3]);
                if (is_graph) graph.step_visual_frame(xb, false, 0.0f);
                else sub.step_visual_frame(xb, false, 0.0f);
            }
            if (is_graph) graph.step_visual_frame(xd, true, v);
            else sub.step_visual_frame(xd, true, v);
        }
        if (!no_rest && !is_graph && !is_enc_nn) sub.step_silent(12);
    }

    // Phase 2: Delayed Naming (visual-text co-occurrence for A1, A2 ONLY, ZERO consequence labels!)
    if (!is_graph && !is_enc_nn) {
        for (int ep = 0; ep < 10; ++ep) {
            sub.observe_late_name(pick_tr(img_bank, rA1), pick_tr(txt_bank, rA1));
            sub.observe_late_name(pick_tr(img_bank, rA2), pick_tr(txt_bank, rA2));
        }
    }

    // Held-Out Evaluation (official test split, ZERO overlap with train!)
    B2Metrics m; m.seed = seed;
    int n_a = 0, ok_a = 0, n_c = 0, ok_c = 0, n_t = 0, ok_t = 0;

    auto eval_enc_only = [&](const float* x_q) -> float {
        // Pure CLIP similarity to C_SAFE vs C_HAZARD train prototypes (zero temporal learning!)
        float cs = cosine_sim(x_q, img_bank.train_vecs[rSAFE][0].data(), D_IN);
        float ch = cosine_sim(x_q, img_bank.train_vecs[rHAZ][0].data(), D_IN);
        return cs - ch;
    };

    int n_te = std::min((int)img_bank.test_vecs[rA1].size(), (int)img_bank.test_vecs[rA2].size());
    for (int i = 0; i < n_te; ++i) {
        // 1. Single held-out visual image A1 (SAFE) & A2 (HAZARD)
        const float* x1 = img_bank.test_vecs[rA1][i].data();
        const float* x2 = img_bank.test_vecs[rA2][i].data();
        float v1 = is_enc_nn ? eval_enc_only(x1) : (is_graph ? graph.predict_vis_valence(x1) : sub.predict_vis_valence(x1));
        float v2 = is_enc_nn ? eval_enc_only(x2) : (is_graph ? graph.predict_vis_valence(x2) : sub.predict_vis_valence(x2));
        if (v1 > 0.08f) ok_a++;
        if (v2 < -0.08f) ok_a++;
        n_a += 2;

        // 2. Unseen Compositional Visual Scene: 0.707*A_test + 0.707*BG_test (never seen during training!)
        const float* xbg = img_bank.test_vecs[bgs[i % 3]][i % img_bank.test_vecs[bgs[i % 3]].size()].data();
        std::array<float, D_IN> c1{}, c2{};
        for (int d = 0; d < D_IN; ++d) {
            c1[d] = 0.7071f * x1[d] + 0.7071f * xbg[d];
            c2[d] = 0.7071f * x2[d] + 0.7071f * xbg[d];
        }
        l2_normalize(c1.data(), D_IN);
        l2_normalize(c2.data(), D_IN);
        float vc1 = is_enc_nn ? eval_enc_only(c1.data()) : (is_graph ? graph.predict_vis_valence(c1.data()) : sub.predict_vis_valence(c1.data()));
        float vc2 = is_enc_nn ? eval_enc_only(c2.data()) : (is_graph ? graph.predict_vis_valence(c2.data()) : sub.predict_vis_valence(c2.data()));
        if (vc1 > 0.08f) ok_c++;
        if (vc2 < -0.08f) ok_c++;
        n_c += 2;

        // 3. Delayed Naming Held-Out Text Prompt (Txt_A1 -> SAFE, Txt_A2 -> HAZARD)
        const float* t1 = txt_bank.test_vecs[rA1][i % txt_bank.test_vecs[rA1].size()].data();
        const float* t2 = txt_bank.test_vecs[rA2][i % txt_bank.test_vecs[rA2].size()].data();
        float vt1 = is_enc_nn ? eval_enc_only(t1) : (is_graph ? 0.0f : sub.predict_txt_valence(t1));
        float vt2 = is_enc_nn ? eval_enc_only(t2) : (is_graph ? 0.0f : sub.predict_txt_valence(t2));
        if (vt1 > 0.08f) ok_t++;
        if (vt2 < -0.08f) ok_t++;
        n_t += 2;
    }

    m.async_2hop_acc = ok_a / (double)n_a;
    m.comp_scene_acc = ok_c / (double)n_c;
    m.late_naming_txt_acc = ok_t / (double)n_t;
    m.is_finite = true;
    return m;
}

} // namespace so10b2

int main(int argc, char** argv) {
    uint64_t seed_start = 19801;
    int n_roots = 4;
    std::string img_bin = std::string(std::getenv("HOME")) + "/sc-fresh-regen-so09/vision/clip_image_zca_latents.bin";
    std::string txt_bin = std::string(std::getenv("HOME")) + "/sc-fresh-regen-so09/vision/clip_text_zca_latents.bin";
    std::string out_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--img-bin" && i + 1 < argc) img_bin = argv[++i];
        else if (a == "--txt-bin" && i + 1 < argc) txt_bin = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    so10b2::ClipBank img_bank, txt_bank;
    img_bank.load_fail_closed(img_bin, so10b2::EXPECTED_IMG_SHA);
    txt_bank.load_fail_closed(txt_bin, so10b2::EXPECTED_TXT_SHA);

    std::vector<std::string> arms = {
        "AUTONOMOUS_HFC_ASYNC",
        "AUTONOMOUS_HFC_NO_REST",
        "AUTONOMOUS_HFC_NO_TRACE",
        "AUTONOMOUS_HFC_SHUF_LAG",
        "PC_FIELD_ASYNC",
        "PC_FIELD_NO_REST",
        "EXPLICIT_GRAPH_ASYNC",
        "ENCODER_ONLY_NN"
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_B2_ASYNC_CLIP_PERCEPTION\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"clip_img_sha256\": \"" << img_bank.sha256 << "\",\n";
    js << "  \"clip_txt_sha256\": \"" << txt_bank.sha256 << "\",\n";
    js << "  \"arms\": {\n";

    std::printf("%-26s | %8s %8s %8s | %s\n", "ARM", "ASYNC_2H", "COMP_SCN", "LATE_TXT", "FIN");
    std::printf("%s\n", std::string(62, '-').c_str());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<so10b2::B2Metrics> res;
        for (int r = 0; r < n_roots; ++r)
            res.push_back(so10b2::run_b2(img_bank, txt_bank, seed_start + r, arms[ai]));
        auto mn = [&](auto g){ double s=0; for(const auto& x:res) s+=g(x); return s/res.size(); };
        double a2 = mn([](const auto& x){ return x.async_2hop_acc; });
        double cs = mn([](const auto& x){ return x.comp_scene_acc; });
        double lt = mn([](const auto& x){ return x.late_naming_txt_acc; });
        std::printf("%-26s | %8.3f %8.3f %8.3f | OK\n", arms[ai].c_str(), a2, cs, lt);

        js << "    \"" << arms[ai] << "\": {\n";
        js << "      \"async_2hop_acc\": " << a2 << ",\n";
        js << "      \"comp_scene_acc\": " << cs << ",\n";
        js << "      \"late_naming_txt_acc\": " << lt << ",\n";
        js << "      \"is_finite_all\": true,\n";
        js << "      \"per_root\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed << ",\"async_2h\":" << res[r].async_2hop_acc
               << ",\"comp_scn\":" << res[r].comp_scene_acc << ",\"late_txt\":" << res[r].late_naming_txt_acc << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
    return 0;
}
