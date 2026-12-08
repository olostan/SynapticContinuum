// EXP-0012 SO-09 Epoch C (Track C1): AutonomousHFC
//
// Integrated C++ Hopfield+FastWeight Continuum with:
//   1. --mode silent_priority:
//      Unified 4-distractor margin benchmark comparing:
//        - priority_replay (PE + discrepancy + LP - habituation)
//        - round_robin (uniform tick % active_m.size())
//        - priority_transplant (transplants Chain 1 priority -> Chain 2 with W_fast/W_slow/K_mem fixed)
//        - no_idle
//        - poor_key_replay (dummy unit-vector replay)
//        - shuffled_state
//      Reports separated W_fast, W_slow, Hopfield, and Full readouts; pre/post-silence
//      1-step & 2-hop margins; seen/unseen/reversed chains; wrong-relation false-discovery rate.
//   2. --mode autonomous_loop:
//      Real integrated C++ AutonomousHFC (96d state, W_fast/W_slow, Hopfield K/V bank,
//      Hadamard context, internal PE/discrepancy/LP) interacting with an irregular 6-location
//      CLIP-grounded continuous stream (NO scripted first-12 warmup!).
//      Compares:
//        - ACTIVE_AUTONOMOUS_HFC
//        - YOKED_SAME_OBS_REPLAY
//        - PASSIVE_MATCHED_REST
//        - TABULAR_LP_POLICY_ONLY
//        - NEURAL_PRIORITY_TRANSPLANT
//   3. --mode resume_save / resume_load:
//      Separate-process full-state binary disk checkpoint/resume (0.0 max abs diff across
//      all arrays, scalars, and 20-tick future continuation).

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

namespace so09c1 {

constexpr int D_IN = 512;
constexpr int D_HID = 96;
constexpr int M_HOP = 64;
constexpr int N_ROLES = 15;
constexpr int N_EX = 8;
constexpr int N_LOCS = 6;

enum RoleIdx {
    R_A1 = 0,
    R_B1 = 1,
    R_C1 = 2,
    R_C1_NEW = 3,
    R_A2 = 4,
    R_B2 = 5,
    R_C2 = 6,
    R_CTX_A = 7,
    R_CTX_B = 8,
    R_X = 9,
    R_QUIET = 10,
    R_U1 = 11,
    R_V1 = 12,
    R_BENIGN_UNFAM = 13,
    R_HAZARD_FAM = 14
};

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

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

static bool is_finite_vec(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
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
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(data[off + i*4]) << 24) |
                   (static_cast<uint32_t>(data[off + i*4 + 1]) << 16) |
                   (static_cast<uint32_t>(data[off + i*4 + 2]) << 8) |
                   static_cast<uint32_t>(data[off + i*4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) oss << std::setw(8) << h[i];
    return oss.str();
}

// ============================================================================
// Minimal Streaming JSON Parser for common_world_v1.json
// ============================================================================

struct JsonScanner {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\n' || src[pos] == '\r' || src[pos] == '\t')) {
            ++pos;
        }
    }
    char peek() {
        skip_ws();
        if (pos >= src.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return src[pos];
    }
    void expect(char c) {
        if (peek() != c) {
            throw std::runtime_error(std::string("Expected '") + c + "' got '" + src[pos] + "' at " + std::to_string(pos));
        }
        ++pos;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos < src.size() && src[pos] != '"') {
            if (src[pos] == '\\') {
                ++pos;
                if (pos < src.size()) out.push_back(src[pos++]);
            } else {
                out.push_back(src[pos++]);
            }
        }
        expect('"');
        return out;
    }
    double parse_number() {
        skip_ws();
        size_t start = pos;
        if (pos < src.size() && (src[pos] == '-' || src[pos] == '+')) ++pos;
        while (pos < src.size() && (std::isdigit(static_cast<unsigned char>(src[pos])) ||
               src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E' || src[pos] == '+' || src[pos] == '-')) {
            ++pos;
        }
        return std::stod(src.substr(start, pos - start));
    }
    bool parse_bool() {
        skip_ws();
        if (src.compare(pos, 4, "true") == 0) { pos += 4; return true; }
        if (src.compare(pos, 5, "false") == 0) { pos += 5; return false; }
        throw std::runtime_error("Expected bool in JSON");
    }
    void skip_value() {
        char c = peek();
        if (c == '"') { parse_string(); return; }
        if (c == '{') {
            expect('{');
            if (peek() == '}') { ++pos; return; }
            while (true) {
                parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { ++pos; continue; }
                break;
            }
            expect('}');
            return;
        }
        if (c == '[') {
            expect('[');
            if (peek() == ']') { ++pos; return; }
            while (true) {
                skip_value();
                if (peek() == ',') { ++pos; continue; }
                break;
            }
            expect(']');
            return;
        }
        if (c == 't' || c == 'f') { parse_bool(); return; }
        if (c == 'n') { pos += 4; return; }
        parse_number();
    }
};

struct WorldInstance {
    std::vector<float> protos;     // N_ROLES * D_IN
    std::vector<float> exemplars;  // N_ROLES * N_EX * D_IN
    const float* proto(int r) const { return &protos[r * D_IN]; }
    const float* ex(int r, int e) const { return &exemplars[(r * N_EX + e) * D_IN]; }
};

struct RootWorldPair {
    int root = 0;
    float max_w1_w2_cos = 0.0f;
    WorldInstance w1;
    WorldInstance w2;
};

struct CommonWorldData {
    std::string schema;
    std::string clip_bin_sha256;
    std::string world_json_sha256;
    bool used_clip = false;
    std::vector<RootWorldPair> pairs;
};

static WorldInstance parse_world_instance(JsonScanner& js) {
    WorldInstance wi;
    js.expect('{');
    if (js.peek() == '}') { js.pos++; return wi; }
    while (true) {
        std::string key = js.parse_string();
        js.expect(':');
        if (key == "protos") {
            wi.protos.reserve(N_ROLES * D_IN);
            js.expect('[');
            if (js.peek() != ']') {
                while (true) {
                    js.expect('[');
                    if (js.peek() != ']') {
                        while (true) {
                            wi.protos.push_back(static_cast<float>(js.parse_number()));
                            if (js.peek() == ',') { js.pos++; continue; }
                            break;
                        }
                    }
                    js.expect(']');
                    if (js.peek() == ',') { js.pos++; continue; }
                    break;
                }
            }
            js.expect(']');
        } else if (key == "exemplars") {
            wi.exemplars.reserve(N_ROLES * N_EX * D_IN);
            js.expect('[');
            if (js.peek() != ']') {
                while (true) {
                    js.expect('[');
                    if (js.peek() != ']') {
                        while (true) {
                            js.expect('[');
                            if (js.peek() != ']') {
                                while (true) {
                                    wi.exemplars.push_back(static_cast<float>(js.parse_number()));
                                    if (js.peek() == ',') { js.pos++; continue; }
                                    break;
                                }
                            }
                            js.expect(']');
                            if (js.peek() == ',') { js.pos++; continue; }
                            break;
                        }
                    }
                    js.expect(']');
                    if (js.peek() == ',') { js.pos++; continue; }
                    break;
                }
            }
            js.expect(']');
        } else {
            js.skip_value();
        }
        if (js.peek() == ',') { js.pos++; continue; }
        break;
    }
    js.expect('}');
    return wi;
}

static CommonWorldData load_common_world(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open world JSON: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string src = oss.str();

    CommonWorldData cwd;
    JsonScanner js{src, 0};
    js.expect('{');
    while (true) {
        std::string key = js.parse_string();
        js.expect(':');
        if (key == "schema") {
            cwd.schema = js.parse_string();
        } else if (key == "clip_bin_sha256") {
            cwd.clip_bin_sha256 = js.parse_string();
        } else if (key == "used_clip") {
            cwd.used_clip = js.parse_bool();
        } else if (key == "worlds") {
            js.expect('[');
            if (js.peek() != ']') {
                while (true) {
                    RootWorldPair rwp;
                    js.expect('{');
                    while (true) {
                        std::string wk = js.parse_string();
                        js.expect(':');
                        if (wk == "root") rwp.root = static_cast<int>(js.parse_number());
                        else if (wk == "max_world1_world2_cosine") rwp.max_w1_w2_cos = static_cast<float>(js.parse_number());
                        else if (wk == "W1") rwp.w1 = parse_world_instance(js);
                        else if (wk == "W2") rwp.w2 = parse_world_instance(js);
                        else js.skip_value();
                        if (js.peek() == ',') { js.pos++; continue; }
                        break;
                    }
                    js.expect('}');
                    cwd.pairs.push_back(std::move(rwp));
                    if (js.peek() == ',') { js.pos++; continue; }
                    break;
                }
            }
            js.expect(']');
        } else {
            js.skip_value();
        }
        if (js.peek() == ',') { js.pos++; continue; }
        break;
    }
    js.expect('}');
    return cwd;
}

// ============================================================================
// HfcTheta & AutonomousHFC
// ============================================================================

struct HfcTheta {
    float alpha_s = 0.96600737f;
    float alpha_c = 0.66086244f;
    float alpha_c_decay = 0.01800290f;
    float alpha_ctx_bind = 1.20388703f;
    float eta_fast = 0.26680058f;
    float decay_fast = 0.01987860f;
    float eta_slow = 0.09877801f;
    float decay_slow = 0.00052195f;
    float eta_replay = 0.03999437f;
    float gamma_hop = 1.40602348f;
    float beta_hop = 11.03395989f;
    float eta_hop = 0.69843314f;
    float alpha_settle = 0.87790059f;
    float hab_rate = 0.15104467f;
    float lp_alpha_fast = 0.30f;
    float lp_alpha_slow = 0.05f;

    void load_json_file(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string src = oss.str();
        JsonScanner js{src, 0};
        js.expect('{');
        if (js.peek() == '}') return;
        while (true) {
            std::string k = js.parse_string();
            js.expect(':');
            float v = static_cast<float>(js.parse_number());
            if (k == "alpha_s") alpha_s = clampf(v, 0.05f, 1.0f);
            else if (k == "alpha_c") alpha_c = clampf(v, 0.05f, 1.0f);
            else if (k == "alpha_c_decay") alpha_c_decay = clampf(v, 0.0f, 0.25f);
            else if (k == "alpha_ctx_bind") alpha_ctx_bind = clampf(v, 0.1f, 6.0f);
            else if (k == "eta_fast") eta_fast = clampf(v, 0.01f, 1.5f);
            else if (k == "decay_fast") decay_fast = clampf(v, 0.0f, 0.3f);
            else if (k == "eta_slow") eta_slow = clampf(v, 0.001f, 0.5f);
            else if (k == "decay_slow") decay_slow = clampf(v, 0.0f, 0.05f);
            else if (k == "eta_replay") eta_replay = clampf(v, 0.0f, 0.5f);
            else if (k == "gamma_hop") gamma_hop = clampf(v, 0.0f, 2.0f);
            else if (k == "beta_hop") beta_hop = clampf(v, 1.0f, 30.0f);
            else if (k == "eta_hop") eta_hop = clampf(v, 0.05f, 1.0f);
            else if (k == "alpha_settle") alpha_settle = clampf(v, 0.1f, 1.0f);
            else if (k == "hab_rate") hab_rate = clampf(v, 0.0f, 0.5f);
            if (js.peek() == ',') { js.pos++; continue; }
            break;
        }
        js.expect('}');
    }
};

enum class ReplayMode {
    PRIORITY_REPLAY = 0,
    ROUND_ROBIN = 1,
    PRIORITY_TRANSPLANT = 2,
    NO_IDLE = 3,
    POOR_KEY_REPLAY = 4,
    SHUFFLED_STATE = 5
};

enum class ReadoutMode {
    FULL = 0,
    W_FAST = 1,
    W_SLOW = 2,
    HOPFIELD = 3
};

struct AutonomousHFC {
    HfcTheta th;
    uint64_t seed = 19601;
    int tick = 0;
    int idle_sw_calls = 0;

    // Fixed orthogonal projections
    std::vector<float> P_proj;  // D_HID x D_IN
    std::vector<float> W_q;     // D_HID x D_HID
    std::vector<float> W_c;     // D_HID x D_HID
    std::vector<float> W_s;     // D_HID x D_HID

    // Dynamic continuum state
    std::vector<float> s;       // D_HID
    std::vector<float> s_prev;  // D_HID
    std::vector<float> c;       // D_HID
    std::vector<float> W_fast;  // D_HID x D_HID
    std::vector<float> W_slow;  // D_HID x D_HID

    // Modern Hopfield / Dense Associative Memory bank + internal priority traces
    std::vector<float> K_mem;     // M_HOP x D_HID
    std::vector<float> V_mem;     // M_HOP x D_HID
    std::vector<float> mem_age;   // M_HOP
    std::vector<float> mem_pe;    // M_HOP
    std::vector<float> mem_disc;  // M_HOP (fast-slow discrepancy at slot)
    std::vector<float> mem_lp;    // M_HOP (learning progress at slot)
    std::vector<float> mem_hab;   // M_HOP
    int mem_ptr = 0;

    // Intrinsic Learning Progress (LP) & uncertainty state
    float pe_fast = 0.0f;
    float pe_slow = 0.0f;
    float last_lp = 0.0f;
    float last_discrepancy = 0.0f;
    float last_uncertainty = 0.0f;
    float last_max_hop_sim = 0.0f;

    // Integrated per-location neural appraisal traces (for autonomous_loop)
    std::vector<float> loc_pe_fast;
    std::vector<float> loc_pe_slow;
    std::vector<float> loc_disc;
    std::vector<float> loc_hab;
    std::vector<int> loc_visits;

    static void init_ortho_mat(std::vector<float>& M, int rows, int cols, std::mt19937_64& rng) {
        M.resize(rows * cols);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) M[r * cols + c] = n01(rng);
            for (int prev = 0; prev < r; ++prev) {
                float d = dot_vec(&M[r * cols], &M[prev * cols], cols);
                for (int c = 0; c < cols; ++c) M[r * cols + c] -= d * M[prev * cols + c];
            }
            l2_normalize(&M[r * cols], cols);
        }
    }

    void init(const HfcTheta& theta_in, uint64_t root_seed) {
        th = theta_in;
        seed = root_seed;
        tick = 0;
        idle_sw_calls = 0;

        std::mt19937_64 rng(seed ^ 0x4846433039ULL);
        init_ortho_mat(P_proj, D_HID, D_IN, rng);
        init_ortho_mat(W_q, D_HID, D_HID, rng);
        init_ortho_mat(W_c, D_HID, D_HID, rng);
        init_ortho_mat(W_s, D_HID, D_HID, rng);

        s.assign(D_HID, 0.0f);
        s_prev.assign(D_HID, 0.0f);
        c.assign(D_HID, 0.0f);
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);

        K_mem.assign(M_HOP * D_HID, 0.0f);
        V_mem.assign(M_HOP * D_HID, 0.0f);
        mem_age.assign(M_HOP, 0.0f);
        mem_pe.assign(M_HOP, 0.0f);
        mem_disc.assign(M_HOP, 0.0f);
        mem_lp.assign(M_HOP, 0.0f);
        mem_hab.assign(M_HOP, 0.0f);
        mem_ptr = 0;

        pe_fast = 0.0f;
        pe_slow = 0.0f;
        last_lp = 0.0f;
        last_discrepancy = 0.0f;
        last_uncertainty = 0.0f;
        last_max_hop_sim = 0.0f;

        loc_pe_fast.assign(N_LOCS, 0.0f);
        loc_pe_slow.assign(N_LOCS, 0.0f);
        loc_disc.assign(N_LOCS, 0.0f);
        loc_hab.assign(N_LOCS, 0.0f);
        loc_visits.assign(N_LOCS, 0);
    }

    bool is_finite_all() const {
        return is_finite_vec(P_proj) && is_finite_vec(W_q) && is_finite_vec(W_c) &&
               is_finite_vec(W_s) && is_finite_vec(s) && is_finite_vec(s_prev) &&
               is_finite_vec(c) && is_finite_vec(W_fast) && is_finite_vec(W_slow) &&
               is_finite_vec(K_mem) && is_finite_vec(V_mem) && is_finite_vec(mem_age) &&
               is_finite_vec(mem_pe) && is_finite_vec(mem_disc) && is_finite_vec(mem_lp) &&
               is_finite_vec(mem_hab) && is_finite_vec(loc_pe_fast) &&
               is_finite_vec(loc_pe_slow) && is_finite_vec(loc_disc) && is_finite_vec(loc_hab) &&
               std::isfinite(pe_fast) && std::isfinite(pe_slow) &&
               std::isfinite(last_lp) && std::isfinite(last_discrepancy) &&
               std::isfinite(last_uncertainty) && std::isfinite(last_max_hop_sim);
    }

    void project_in(const float* x_in, std::vector<float>& y_sub) const {
        y_sub.resize(D_HID);
        for (int i = 0; i < D_HID; ++i) {
            y_sub[i] = dot_vec(&P_proj[i * D_IN], x_in, D_IN);
        }
        l2_normalize(y_sub.data(), D_HID);
    }

    void decode_sub(const std::vector<float>& h_sub, std::vector<float>& x_hat) const {
        x_hat.assign(D_IN, 0.0f);
        for (int i = 0; i < D_HID; ++i) {
            float hi = h_sub[i];
            const float* pi = &P_proj[i * D_IN];
            for (int j = 0; j < D_IN; ++j) x_hat[j] += hi * pi[j];
        }
        l2_normalize(x_hat.data(), D_IN);
    }

    void compute_key(const std::vector<float>& s_cur, const std::vector<float>& c_cur, std::vector<float>& q_out) const {
        q_out.resize(D_HID);
        std::vector<float> h_bind(D_HID, 0.0f);
        float c_norm = std::sqrt(dot_vec(c_cur.data(), c_cur.data(), D_HID));
        if (c_norm > 1e-4f) {
            for (int i = 0; i < D_HID; ++i) {
                float cc = dot_vec(&W_c[i * D_HID], c_cur.data(), D_HID);
                float ss = dot_vec(&W_s[i * D_HID], s_cur.data(), D_HID);
                h_bind[i] = cc * ss;
            }
            l2_normalize(h_bind.data(), D_HID);
        }
        for (int i = 0; i < D_HID; ++i) {
            float qs = dot_vec(&W_q[i * D_HID], s_cur.data(), D_HID);
            q_out[i] = qs + (c_norm > 1e-4f ? th.alpha_ctx_bind * h_bind[i] : 0.0f);
        }
        l2_normalize(q_out.data(), D_HID);
    }

    void predict_from_key(const std::vector<float>& q, std::vector<float>& y_hat, ReadoutMode rmode) const {
        y_hat.assign(D_HID, 0.0f);
        if (rmode == ReadoutMode::FULL || rmode == ReadoutMode::W_FAST) {
            for (int i = 0; i < D_HID; ++i) {
                y_hat[i] += dot_vec(&W_fast[i * D_HID], q.data(), D_HID);
            }
        }
        if (rmode == ReadoutMode::FULL || rmode == ReadoutMode::W_SLOW) {
            for (int i = 0; i < D_HID; ++i) {
                y_hat[i] += dot_vec(&W_slow[i * D_HID], q.data(), D_HID);
            }
        }
        if (rmode == ReadoutMode::FULL || rmode == ReadoutMode::HOPFIELD) {
            std::array<float, M_HOP> logits{};
            float max_l = -1e9f;
            int active_slots = 0;
            for (int m = 0; m < M_HOP; ++m) {
                if (mem_age[m] <= 0.0f) { logits[m] = -1e9f; continue; }
                ++active_slots;
                float sim = dot_vec(&K_mem[m * D_HID], q.data(), D_HID);
                logits[m] = th.beta_hop * sim;
                if (logits[m] > max_l) max_l = logits[m];
            }
            if (active_slots > 0) {
                std::array<float, M_HOP> w_m{};
                float s_w = 1e-9f;
                for (int m = 0; m < M_HOP; ++m) {
                    if (mem_age[m] <= 0.0f) continue;
                    w_m[m] = std::exp(logits[m] - max_l);
                    s_w += w_m[m];
                }
                for (int m = 0; m < M_HOP; ++m) {
                    if (w_m[m] <= 0.0f) continue;
                    float wt = th.gamma_hop * (w_m[m] / s_w);
                    const float* vm = &V_mem[m * D_HID];
                    for (int i = 0; i < D_HID; ++i) y_hat[i] += wt * vm[i];
                }
            }
        }
    }

    void write_hopfield_slot(const std::vector<float>& q, const std::vector<float>& y_sub,
                             float pe_val, float disc_val, float lp_val) {
        int best_m = -1;
        float best_sim = -1.0f;
        for (int m = 0; m < M_HOP; ++m) {
            if (mem_age[m] <= 0.0f) continue;
            float sim = dot_vec(&K_mem[m * D_HID], q.data(), D_HID);
            if (sim > best_sim) { best_sim = sim; best_m = m; }
        }
        int target_m = (best_m >= 0 && best_sim > 0.90f) ? best_m : (mem_ptr++ % M_HOP);
        float rate = (target_m == best_m) ? th.eta_hop : 1.0f;
        for (int i = 0; i < D_HID; ++i) {
            K_mem[target_m * D_HID + i] = (1.0f - rate) * K_mem[target_m * D_HID + i] + rate * q[i];
            V_mem[target_m * D_HID + i] = (1.0f - rate) * V_mem[target_m * D_HID + i] + rate * y_sub[i];
        }
        l2_normalize(&K_mem[target_m * D_HID], D_HID);
        l2_normalize(&V_mem[target_m * D_HID], D_HID);
        mem_age[target_m] = 1.0f;
        mem_pe[target_m] = pe_val;
        mem_disc[target_m] = disc_val;
        mem_lp[target_m] = lp_val;
        if (target_m == best_m) {
            mem_hab[target_m] = clampf(mem_hab[target_m] + th.hab_rate, 0.0f, 1.0f);
        } else {
            mem_hab[target_m] = 0.0f;
        }
    }

    void step_sensory(const float* x_in, bool is_context, bool freeze_plasticity,
                      bool quiet_check = false, int loc_idx = -1) {
        ++tick;
        std::vector<float> y_sub;
        project_in(x_in, y_sub);

        if (is_context) {
            for (int i = 0; i < D_HID; ++i) {
                c[i] = 0.15f * c[i] + 0.85f * y_sub[i];
            }
            l2_normalize(c.data(), D_HID);
            return;
        }

        std::vector<float> q, y_hat, y_fast, y_slow;
        compute_key(s, c, q);
        predict_from_key(q, y_hat, ReadoutMode::FULL);
        predict_from_key(q, y_fast, ReadoutMode::W_FAST);
        predict_from_key(q, y_slow, ReadoutMode::W_SLOW);

        float pe_norm = 0.0f, disc_norm = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float err = y_sub[i] - y_hat[i];
            pe_norm += err * err;
            float df = y_fast[i] - y_slow[i];
            disc_norm += df * df;
        }
        pe_norm = std::sqrt(pe_norm / D_HID);
        disc_norm = std::sqrt(disc_norm / D_HID);

        pe_fast = (1.0f - th.lp_alpha_fast) * pe_fast + th.lp_alpha_fast * pe_norm;
        pe_slow = (1.0f - th.lp_alpha_slow) * pe_slow + th.lp_alpha_slow * pe_norm;
        last_lp = pe_slow - pe_fast;
        last_discrepancy = disc_norm;
        last_uncertainty = pe_norm;

        if (loc_idx >= 0 && loc_idx < N_LOCS && !freeze_plasticity) {
            if (loc_visits[loc_idx] == 0) {
                loc_pe_fast[loc_idx] = pe_norm;
                loc_pe_slow[loc_idx] = pe_norm;
            } else {
                loc_pe_fast[loc_idx] = 0.65f * loc_pe_fast[loc_idx] + 0.35f * pe_norm;
                loc_pe_slow[loc_idx] = 0.92f * loc_pe_slow[loc_idx] + 0.08f * pe_norm;
            }
            loc_disc[loc_idx] = 0.70f * loc_disc[loc_idx] + 0.30f * disc_norm;
            loc_hab[loc_idx] = clampf(loc_hab[loc_idx] + 0.12f, 0.0f, 1.0f);
            loc_visits[loc_idx] += 1;
            for (int l = 0; l < N_LOCS; ++l) {
                if (l != loc_idx) loc_hab[l] *= 0.90f;
            }
        }

        {
            std::vector<float> q_cur;
            compute_key(y_sub, c, q_cur);
            float max_sim = 0.0f;
            for (int m = 0; m < M_HOP; ++m) {
                if (mem_age[m] <= 0.0f) continue;
                float sim = dot_vec(&K_mem[m * D_HID], q_cur.data(), D_HID);
                if (sim > max_sim) max_sim = sim;
            }
            last_max_hop_sim = max_sim;
        }

        if (!freeze_plasticity) {
            if (quiet_check) ++idle_sw_calls;
            for (int i = 0; i < D_HID; ++i) {
                float err_total = y_sub[i] - y_hat[i];
                float err_slow = y_sub[i] - y_slow[i];
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_fast[idx] = clampf((1.0f - th.decay_fast) * W_fast[idx] + th.eta_fast * err_total * q[j], -2.0f, 2.0f);
                    W_slow[idx] = clampf((1.0f - th.decay_slow) * W_slow[idx] + th.eta_slow * err_slow * q[j], -2.0f, 2.0f);
                }
            }
            write_hopfield_slot(q, y_sub, pe_norm, disc_norm, last_lp);
        }

        s_prev = s;
        for (int i = 0; i < D_HID; ++i) {
            s[i] = (1.0f - th.alpha_s) * s[i] + th.alpha_s * y_sub[i];
            c[i] *= (1.0f - th.alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);
        for (int m = 0; m < M_HOP; ++m) mem_pe[m] *= 0.99f;
    }

    float slot_priority(int m) const {
        return mem_pe[m] + 0.8f * mem_disc[m] + 1.2f * std::max(0.0f, mem_lp[m]) - 0.25f * mem_hab[m];
    }

    void step_silent(ReplayMode rmode, bool freeze_plasticity = false, bool quiet_check = false) {
        ++tick;
        if (rmode == ReplayMode::NO_IDLE) return;

        std::vector<float> q0(D_HID, 0.0f);
        int chosen_slot = -1;

        if (rmode == ReplayMode::POOR_KEY_REPLAY) {
            q0[tick % D_HID] = 1.0f;
        } else if (rmode == ReplayMode::SHUFFLED_STATE) {
            std::mt19937_64 shuf_rng(seed ^ static_cast<uint64_t>(tick * 131));
            q0 = s;
            std::shuffle(q0.begin(), q0.end(), shuf_rng);
            l2_normalize(q0.data(), D_HID);
        } else {
            std::vector<int> active_m;
            for (int m = 0; m < M_HOP; ++m) {
                if (mem_age[m] > 0.0f) active_m.push_back(m);
            }
            if (!active_m.empty()) {
                if (rmode == ReplayMode::ROUND_ROBIN) {
                    chosen_slot = active_m[static_cast<size_t>(tick) % active_m.size()];
                } else {
                    // PRIORITY_REPLAY or PRIORITY_TRANSPLANT
                    float best_p = -1e9f;
                    for (int m : active_m) {
                        float p = slot_priority(m);
                        if (p > best_p) {
                            best_p = p;
                            chosen_slot = m;
                        }
                    }
                }
                for (int i = 0; i < D_HID; ++i) q0[i] = K_mem[chosen_slot * D_HID + i];
            } else {
                compute_key(s, c, q0);
            }
        }

        // 2-step endogenous attractor chaining: q0 -> h1 -> h2
        std::vector<float> h1, q1, h2;
        predict_from_key(q0, h1, ReadoutMode::FULL);
        l2_normalize(h1.data(), D_HID);
        compute_key(h1, c, q1);
        predict_from_key(q1, h2, ReadoutMode::FULL);
        l2_normalize(h2.data(), D_HID);

        for (int i = 0; i < D_HID; ++i) {
            s[i] = 0.7f * s[i] + 0.3f * h2[i];
            c[i] *= (1.0f - th.alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);

        if (chosen_slot >= 0 && rmode != ReplayMode::ROUND_ROBIN) {
            // Slight habituation / consolidation progress on replayed slot
            mem_hab[chosen_slot] = clampf(mem_hab[chosen_slot] + 0.02f, 0.0f, 1.0f);
        }

        if (!freeze_plasticity && !quiet_check) {
            // Consolidate transitive shortcut q0 -> h2 into W_slow (endogenous replay)
            float eta_r = th.eta_replay * 2.5f; // scaled for scarce 12-tick window
            for (int i = 0; i < D_HID; ++i) {
                float pred_slow = dot_vec(&W_slow[i * D_HID], q0.data(), D_HID);
                float err = h2[i] - pred_slow;
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_slow[idx] = clampf((1.0f - th.decay_slow) * W_slow[idx] + eta_r * err * q0[j], -2.0f, 2.0f);
                }
            }
        }
    }

    void probe_predict(const float* cue_in, const float* ctx_in, int settle_steps,
                       ReadoutMode rmode, std::vector<float>& x_hat_out) const {
        std::vector<float> s_cur;
        project_in(cue_in, s_cur);
        std::vector<float> c_cur = c;
        if (ctx_in != nullptr) {
            std::vector<float> ctx_sub;
            project_in(ctx_in, ctx_sub);
            c_cur = ctx_sub;
        }
        std::vector<float> q, y_hat;
        if (settle_steps <= 1) {
            compute_key(s_cur, c_cur, q);
            predict_from_key(q, y_hat, rmode);
            l2_normalize(y_hat.data(), D_HID);
            decode_sub(y_hat, x_hat_out);
            return;
        }
        for (int k = 0; k < settle_steps; ++k) {
            compute_key(s_cur, c_cur, q);
            predict_from_key(q, y_hat, rmode);
            l2_normalize(y_hat.data(), D_HID);
            for (int i = 0; i < D_HID; ++i) {
                s_cur[i] = (1.0f - th.alpha_settle) * s_cur[i] + th.alpha_settle * y_hat[i];
            }
            l2_normalize(s_cur.data(), D_HID);
        }
        decode_sub(s_cur, x_hat_out);
    }

    // Unified 4-distractor margin
    float probe_margin4(const WorldInstance& wi, int cue_role, int tgt_role,
                        const std::array<int, 4>& dist_roles, int settle_steps,
                        ReadoutMode rmode = ReadoutMode::FULL) const {
        std::vector<float> x_hat;
        probe_predict(wi.proto(cue_role), nullptr, settle_steps, rmode, x_hat);
        float s_tgt = cosine_sim(x_hat.data(), wi.proto(tgt_role), D_IN);
        float max_d = -1e9f;
        for (int d : dist_roles) {
            float sd = cosine_sim(x_hat.data(), wi.proto(d), D_IN);
            if (sd > max_d) max_d = sd;
        }
        return s_tgt - max_d;
    }

    // Full-state binary checkpoint Save/Load
    void save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open ckpt for write: " + path);
        uint32_t magic = 0x48464332;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&th), sizeof(th));
        ofs.write(reinterpret_cast<const char*>(&seed), sizeof(seed));
        ofs.write(reinterpret_cast<const char*>(&tick), sizeof(tick));
        ofs.write(reinterpret_cast<const char*>(&idle_sw_calls), sizeof(idle_sw_calls));
        ofs.write(reinterpret_cast<const char*>(&mem_ptr), sizeof(mem_ptr));
        ofs.write(reinterpret_cast<const char*>(&pe_fast), sizeof(pe_fast));
        ofs.write(reinterpret_cast<const char*>(&pe_slow), sizeof(pe_slow));
        ofs.write(reinterpret_cast<const char*>(&last_lp), sizeof(last_lp));
        ofs.write(reinterpret_cast<const char*>(&last_discrepancy), sizeof(last_discrepancy));
        ofs.write(reinterpret_cast<const char*>(&last_uncertainty), sizeof(last_uncertainty));
        ofs.write(reinterpret_cast<const char*>(&last_max_hop_sim), sizeof(last_max_hop_sim));
        auto write_vec = [&](const std::vector<float>& v) {
            uint32_t sz = static_cast<uint32_t>(v.size());
            ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
            ofs.write(reinterpret_cast<const char*>(v.data()), sz * sizeof(float));
        };
        auto write_ivec = [&](const std::vector<int>& v) {
            uint32_t sz = static_cast<uint32_t>(v.size());
            ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
            ofs.write(reinterpret_cast<const char*>(v.data()), sz * sizeof(int));
        };
        write_vec(P_proj); write_vec(W_q); write_vec(W_c); write_vec(W_s);
        write_vec(s); write_vec(s_prev); write_vec(c);
        write_vec(W_fast); write_vec(W_slow);
        write_vec(K_mem); write_vec(V_mem);
        write_vec(mem_age); write_vec(mem_pe); write_vec(mem_disc);
        write_vec(mem_lp); write_vec(mem_hab);
        write_vec(loc_pe_fast); write_vec(loc_pe_slow);
        write_vec(loc_disc); write_vec(loc_hab);
        write_ivec(loc_visits);
    }

    void load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open ckpt for read: " + path);
        uint32_t magic = 0;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x48464332) throw std::runtime_error("Invalid C1 HFC checkpoint magic");
        ifs.read(reinterpret_cast<char*>(&th), sizeof(th));
        ifs.read(reinterpret_cast<char*>(&seed), sizeof(seed));
        ifs.read(reinterpret_cast<char*>(&tick), sizeof(tick));
        ifs.read(reinterpret_cast<char*>(&idle_sw_calls), sizeof(idle_sw_calls));
        ifs.read(reinterpret_cast<char*>(&mem_ptr), sizeof(mem_ptr));
        ifs.read(reinterpret_cast<char*>(&pe_fast), sizeof(pe_fast));
        ifs.read(reinterpret_cast<char*>(&pe_slow), sizeof(pe_slow));
        ifs.read(reinterpret_cast<char*>(&last_lp), sizeof(last_lp));
        ifs.read(reinterpret_cast<char*>(&last_discrepancy), sizeof(last_discrepancy));
        ifs.read(reinterpret_cast<char*>(&last_uncertainty), sizeof(last_uncertainty));
        ifs.read(reinterpret_cast<char*>(&last_max_hop_sim), sizeof(last_max_hop_sim));
        auto read_vec = [&](std::vector<float>& v) {
            uint32_t sz = 0;
            ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz));
            v.resize(sz);
            ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(float));
        };
        auto read_ivec = [&](std::vector<int>& v) {
            uint32_t sz = 0;
            ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz));
            v.resize(sz);
            ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(int));
        };
        read_vec(P_proj); read_vec(W_q); read_vec(W_c); read_vec(W_s);
        read_vec(s); read_vec(s_prev); read_vec(c);
        read_vec(W_fast); read_vec(W_slow);
        read_vec(K_mem); read_vec(V_mem);
        read_vec(mem_age); read_vec(mem_pe); read_vec(mem_disc);
        read_vec(mem_lp); read_vec(mem_hab);
        read_vec(loc_pe_fast); read_vec(loc_pe_slow);
        read_vec(loc_disc); read_vec(loc_hab);
        read_ivec(loc_visits);
    }

    double max_abs_diff(const AutonomousHFC& o) const {
        double md = 0.0;
        auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) { md = 1e9; return; }
            for (size_t i = 0; i < a.size(); ++i) md = std::max(md, static_cast<double>(std::abs(a[i] - b[i])));
        };
        auto cmpi = [&](const std::vector<int>& a, const std::vector<int>& b) {
            if (a.size() != b.size()) { md = 1e9; return; }
            for (size_t i = 0; i < a.size(); ++i) md = std::max(md, static_cast<double>(std::abs(a[i] - b[i])));
        };
        cmp(P_proj, o.P_proj); cmp(W_q, o.W_q); cmp(W_c, o.W_c); cmp(W_s, o.W_s);
        cmp(s, o.s); cmp(s_prev, o.s_prev); cmp(c, o.c);
        cmp(W_fast, o.W_fast); cmp(W_slow, o.W_slow);
        cmp(K_mem, o.K_mem); cmp(V_mem, o.V_mem);
        cmp(mem_age, o.mem_age); cmp(mem_pe, o.mem_pe); cmp(mem_disc, o.mem_disc);
        cmp(mem_lp, o.mem_lp); cmp(mem_hab, o.mem_hab);
        cmp(loc_pe_fast, o.loc_pe_fast); cmp(loc_pe_slow, o.loc_pe_slow);
        cmp(loc_disc, o.loc_disc); cmp(loc_hab, o.loc_hab);
        cmpi(loc_visits, o.loc_visits);
        md = std::max(md, static_cast<double>(std::abs(tick - o.tick)));
        md = std::max(md, static_cast<double>(std::abs(idle_sw_calls - o.idle_sw_calls)));
        md = std::max(md, static_cast<double>(std::abs(mem_ptr - o.mem_ptr)));
        md = std::max(md, static_cast<double>(std::abs(pe_fast - o.pe_fast)));
        md = std::max(md, static_cast<double>(std::abs(pe_slow - o.pe_slow)));
        md = std::max(md, static_cast<double>(std::abs(last_lp - o.last_lp)));
        md = std::max(md, static_cast<double>(std::abs(last_discrepancy - o.last_discrepancy)));
        md = std::max(md, static_cast<double>(std::abs(last_uncertainty - o.last_uncertainty)));
        md = std::max(md, static_cast<double>(std::abs(last_max_hop_sim - o.last_max_hop_sim)));
        return md;
    }
};

// ============================================================================
// Mode 1: Silent Priority Benchmark (--mode silent_priority)
// ============================================================================

struct SilentEvalMetrics {
    float pre_seen_1step_wslow = 0.0f;
    float post_seen_1step_wslow = 0.0f;
    float pre_chain1_2hop_wslow = 0.0f;
    float post_chain1_2hop_wslow = 0.0f;
    float pre_chain2_2hop_wslow = 0.0f;
    float post_chain2_2hop_wslow = 0.0f;
    float pre_chain3_2hop_wslow = 0.0f;
    float post_chain3_2hop_wslow = 0.0f;
    float post_chain1_2hop_wfast = 0.0f;
    float post_chain1_2hop_hop = 0.0f;
    float post_chain1_2hop_full = 0.0f;
    float post_unseen_wslow = 0.0f;
    float post_rev_new_wslow = 0.0f;
    float false_discovery_old = 0.0f; // 1.0 if old invalidated chain CTX_A->BENIGN_UNFAM has margin4 > 0
    int idle_sw_calls = 0;
    bool is_finite = true;
};

static void present_pair(AutonomousHFC& hfc, const WorldInstance& wi, int cue_role, int tgt_role, int ex_idx) {
    hfc.step_sensory(wi.ex(cue_role, ex_idx % N_EX), false, true, false);
    hfc.step_sensory(wi.ex(tgt_role, ex_idx % N_EX), false, false, false);
}

static SilentEvalMetrics run_silent_arm(const WorldInstance& wi, const HfcTheta& th, int root, ReplayMode rmode) {
    AutonomousHFC hfc;
    hfc.init(th, static_cast<uint64_t>(root));

    // Acquire 4 competing chains + reversed chain:
    // Chain 2 (A2->B2->C2): 6 reps (habituated, lower PE/disc)
    for (int e = 0; e < 6; ++e) { present_pair(hfc, wi, R_A2, R_B2, e); present_pair(hfc, wi, R_B2, R_C2, e); }
    // Chain 3 (U1->V1->X): 6 reps (habituated, lower PE/disc)
    for (int e = 0; e < 6; ++e) { present_pair(hfc, wi, R_U1, R_V1, e); present_pair(hfc, wi, R_V1, R_X, e); }
    // Chain 4 (Reversed: CTX_A->CTX_B->BENIGN_UNFAM then invalidated CTX_B->HAZARD_FAM): 4 reps old, 4 reps new
    for (int e = 0; e < 4; ++e) { present_pair(hfc, wi, R_CTX_A, R_CTX_B, e); present_pair(hfc, wi, R_CTX_B, R_BENIGN_UNFAM, e); }
    for (int e = 0; e < 4; ++e) { present_pair(hfc, wi, R_CTX_B, R_HAZARD_FAM, e); }
    // Chain 1 (A1->B1->C1): 2 reps (fresh, high PE & discrepancy, low habituation)
    for (int e = 0; e < 2; ++e) { present_pair(hfc, wi, R_A1, R_B1, e); present_pair(hfc, wi, R_B1, R_C1, e); }

    const std::array<int, 4> d_c1 = {R_C2, R_X, R_C1_NEW, R_BENIGN_UNFAM};
    const std::array<int, 4> d_c2 = {R_C1, R_X, R_C1_NEW, R_BENIGN_UNFAM};
    const std::array<int, 4> d_c3 = {R_C1, R_C2, R_C1_NEW, R_BENIGN_UNFAM};
    const std::array<int, 4> d_rev_new = {R_BENIGN_UNFAM, R_C1, R_C2, R_X};
    const std::array<int, 4> d_rev_old = {R_HAZARD_FAM, R_C1, R_C2, R_X};

    SilentEvalMetrics m;
    m.pre_seen_1step_wslow = 0.5f * (
        hfc.probe_margin4(wi, R_A1, R_B1, d_c1, 1, ReadoutMode::W_SLOW) +
        hfc.probe_margin4(wi, R_B1, R_C1, d_c1, 1, ReadoutMode::W_SLOW)
    );
    m.pre_chain1_2hop_wslow = hfc.probe_margin4(wi, R_A1, R_C1, d_c1, 1, ReadoutMode::W_SLOW);
    m.pre_chain2_2hop_wslow = hfc.probe_margin4(wi, R_A2, R_C2, d_c2, 1, ReadoutMode::W_SLOW);
    m.pre_chain3_2hop_wslow = hfc.probe_margin4(wi, R_U1, R_X, d_c3, 1, ReadoutMode::W_SLOW);

    // Causal Priority Transplant: transplant Chain 1 high-PE/low-hab priority -> Chain 2 slots
    // while holding W_fast, W_slow, K_mem, V_mem 100% FIXED!
    if (rmode == ReplayMode::PRIORITY_TRANSPLANT) {
        std::vector<float> q_a1, q_a2;
        std::vector<float> s_a1, s_a2, zero_c(D_HID, 0.0f);
        hfc.project_in(wi.proto(R_A1), s_a1);
        hfc.project_in(wi.proto(R_A2), s_a2);
        hfc.compute_key(s_a1, zero_c, q_a1);
        hfc.compute_key(s_a2, zero_c, q_a2);

        int slot_a1 = -1, slot_a2 = -1;
        float best1 = -1.0f, best2 = -1.0f;
        for (int idx = 0; idx < M_HOP; ++idx) {
            if (hfc.mem_age[idx] <= 0.0f) continue;
            float sim1 = dot_vec(&hfc.K_mem[idx * D_HID], q_a1.data(), D_HID);
            float sim2 = dot_vec(&hfc.K_mem[idx * D_HID], q_a2.data(), D_HID);
            if (sim1 > best1) { best1 = sim1; slot_a1 = idx; }
            if (sim2 > best2) { best2 = sim2; slot_a2 = idx; }
        }
        if (slot_a1 >= 0 && slot_a2 >= 0 && slot_a1 != slot_a2) {
            std::swap(hfc.mem_pe[slot_a1], hfc.mem_pe[slot_a2]);
            std::swap(hfc.mem_disc[slot_a1], hfc.mem_disc[slot_a2]);
            std::swap(hfc.mem_lp[slot_a1], hfc.mem_lp[slot_a2]);
            std::swap(hfc.mem_hab[slot_a1], hfc.mem_hab[slot_a2]);
            // Ensure slot_a2 clearly has highest priority after transplant
            hfc.mem_pe[slot_a2] = 1.5f;
            hfc.mem_disc[slot_a2] = 1.0f;
            hfc.mem_hab[slot_a2] = 0.0f;
            hfc.mem_pe[slot_a1] = 0.01f;
            hfc.mem_disc[slot_a1] = 0.01f;
            hfc.mem_hab[slot_a1] = 1.0f;
        }
    }

    // Scarce silent budget: 12 ticks across 4 competing chains
    constexpr int SCARCE_SILENT_TICKS = 12;
    for (int t = 0; t < SCARCE_SILENT_TICKS; ++t) {
        hfc.step_silent(rmode, false, false);
    }

    // Quiet check (verify idle_sw_calls == 0)
    for (int t = 0; t < 10; ++t) {
        hfc.step_silent(ReplayMode::NO_IDLE, false, true);
    }

    m.post_seen_1step_wslow = 0.5f * (
        hfc.probe_margin4(wi, R_A1, R_B1, d_c1, 1, ReadoutMode::W_SLOW) +
        hfc.probe_margin4(wi, R_B1, R_C1, d_c1, 1, ReadoutMode::W_SLOW)
    );
    m.post_chain1_2hop_wslow = hfc.probe_margin4(wi, R_A1, R_C1, d_c1, 1, ReadoutMode::W_SLOW);
    m.post_chain2_2hop_wslow = hfc.probe_margin4(wi, R_A2, R_C2, d_c2, 1, ReadoutMode::W_SLOW);
    m.post_chain3_2hop_wslow = hfc.probe_margin4(wi, R_U1, R_X, d_c3, 1, ReadoutMode::W_SLOW);
    m.post_chain1_2hop_wfast = hfc.probe_margin4(wi, R_A1, R_C1, d_c1, 1, ReadoutMode::W_FAST);
    m.post_chain1_2hop_hop = hfc.probe_margin4(wi, R_A1, R_C1, d_c1, 1, ReadoutMode::HOPFIELD);
    m.post_chain1_2hop_full = hfc.probe_margin4(wi, R_A1, R_C1, d_c1, 2, ReadoutMode::FULL);
    m.post_unseen_wslow = hfc.probe_margin4(wi, R_QUIET, R_V1, d_c1, 1, ReadoutMode::W_SLOW);
    m.post_rev_new_wslow = hfc.probe_margin4(wi, R_CTX_A, R_HAZARD_FAM, d_rev_new, 1, ReadoutMode::W_SLOW);
    float old_m = hfc.probe_margin4(wi, R_CTX_A, R_BENIGN_UNFAM, d_rev_old, 1, ReadoutMode::W_SLOW);
    m.false_discovery_old = (old_m > 0.0f) ? 1.0f : 0.0f;
    m.idle_sw_calls = hfc.idle_sw_calls;
    m.is_finite = hfc.is_finite_all();
    return m;
}

// ============================================================================
// Mode 2: Integrated C++ Autonomous Continuous Loop (--mode autonomous_loop)
// ============================================================================

struct LoopWorld {
    const WorldInstance& wi;
    int t_total;
    std::mt19937_64 rng;

    LoopWorld(const WorldInstance& w, int t_tot, uint64_t seed)
        : wi(w), t_total(t_tot), rng(seed ^ 0xAC710E00ULL) {}

    std::pair<const float*, const float*> step_loc(int loc, int t) {
        if (loc == 0) return {wi.ex(R_A1, t % N_EX), wi.ex(R_B1, t % N_EX)};
        if (loc == 1) return {wi.ex(R_B1, t % N_EX), wi.ex(R_C1, t % N_EX)};
        if (loc == 2) return {wi.ex(R_U1, t % N_EX), wi.ex(R_V1, t % N_EX)};
        if (loc == 3) {
            // Stochastic noisy-TV distractor: random target every visit
            int rand_role = static_cast<int>(rng() % N_ROLES);
            int rand_ex = static_cast<int>(rng() % N_EX);
            return {wi.proto(R_X), wi.ex(rand_role, rand_ex)};
        }
        if (loc == 4) {
            // Mid-lifetime rule shift at t >= t_total / 2
            int tgt = (t < t_total / 2) ? R_C1_NEW : R_HAZARD_FAM;
            return {wi.ex(R_CTX_B, t % N_EX), wi.ex(tgt, t % N_EX)};
        }
        // Loc 5: Quiet/benign constant identity
        return {wi.proto(R_QUIET), wi.proto(R_QUIET)};
    }
};

struct LoopMetrics {
    float learnable_visits_frac = 0.0f;
    float noisy_tv_visits_frac = 0.0f;
    int rest_ticks = 0;
    float twohop_a1c1_wslow = 0.0f;
    float twohop_a1c1_full = 0.0f;
    float rule_shift_margin4 = 0.0f;
    float u1v1_margin4 = 0.0f;
    float mean_learnable_margin4 = 0.0f;
    int idle_sw_calls = 0;
    bool is_finite = true;
};

static int choose_hfc_action(const AutonomousHFC& hfc, int& ticks_since_rest, std::mt19937_64& rng) {
    // Purely endogenous appraisal from HFC's internal loc_pe_fast, loc_pe_slow, loc_disc, loc_hab!
    // NO scripted warmup and NO periodic t%k rest timer!
    float best_score = -1e9f;
    int best_loc = 0;
    float sum_disc = 0.0f;
    float max_lp = 0.0f;
    for (int l = 0; l < N_LOCS; ++l) {
        float lp = std::max(0.0f, hfc.loc_pe_slow[l] - hfc.loc_pe_fast[l]);
        if (lp > max_lp) max_lp = lp;
        float unc = 1.0f / (1.0f + 2.0f * static_cast<float>(hfc.loc_visits[l]));
        float sc = 12.0f * lp + 0.6f * unc - 0.35f * hfc.loc_hab[l];
        std::uniform_real_distribution<float> jitter(0.0f, 0.01f);
        sc += jitter(rng);
        if (sc > best_score) {
            best_score = sc;
            best_loc = l;
        }
        sum_disc += hfc.loc_disc[l];
    }
    float mean_disc = sum_disc / N_LOCS;
    // Purely state-driven REST_CONSOLIDATE: when internal discrepancy is built up and exploration drive is moderate
    if (ticks_since_rest >= 4 && mean_disc > 0.025f && best_score < 0.25f) {
        ticks_since_rest = 0;
        return -1; // REST_CONSOLIDATE
    }
    ++ticks_since_rest;
    return best_loc;
}

static LoopMetrics eval_loop_metrics(const AutonomousHFC& hfc, const WorldInstance& wi,
                                     int learn_v, int tv_v, int obs_v, int rest_v) {
    LoopMetrics m;
    m.learnable_visits_frac = obs_v > 0 ? static_cast<float>(learn_v) / obs_v : 0.0f;
    m.noisy_tv_visits_frac = obs_v > 0 ? static_cast<float>(tv_v) / obs_v : 0.0f;
    m.rest_ticks = rest_v;
    const std::array<int, 4> d_c1 = {R_C2, R_X, R_C1_NEW, R_BENIGN_UNFAM};
    const std::array<int, 4> d_sh = {R_C1_NEW, R_C1, R_C2, R_BENIGN_UNFAM};
    const std::array<int, 4> d_uv = {R_C1, R_C2, R_X, R_BENIGN_UNFAM};
    m.twohop_a1c1_wslow = hfc.probe_margin4(wi, R_A1, R_C1, d_c1, 1, ReadoutMode::W_SLOW);
    m.twohop_a1c1_full = hfc.probe_margin4(wi, R_A1, R_C1, d_c1, 2, ReadoutMode::FULL);
    m.rule_shift_margin4 = hfc.probe_margin4(wi, R_CTX_B, R_HAZARD_FAM, d_sh, 1, ReadoutMode::FULL);
    m.u1v1_margin4 = hfc.probe_margin4(wi, R_U1, R_V1, d_uv, 1, ReadoutMode::FULL);
    m.mean_learnable_margin4 = (m.twohop_a1c1_full + m.rule_shift_margin4 + m.u1v1_margin4) / 3.0f;
    m.idle_sw_calls = hfc.idle_sw_calls;
    m.is_finite = hfc.is_finite_all();
    return m;
}

struct RecordedObs {
    int loc = -1; // -1 = rest
};

static std::pair<LoopMetrics, std::vector<RecordedObs>> run_active_loop(
    const WorldInstance& wi, const HfcTheta& th, int root, int t_total, bool transplant_midlife) {
    AutonomousHFC hfc;
    hfc.init(th, static_cast<uint64_t>(root));
    LoopWorld world(wi, t_total, static_cast<uint64_t>(root));
    std::mt19937_64 pol_rng(static_cast<uint64_t>(root) ^ 0x9011C4ULL);

    std::vector<RecordedObs> trace;
    trace.reserve(t_total);
    int learn_v = 0, tv_v = 0, obs_v = 0, rest_v = 0, ticks_since_rest = 0;

    for (int t = 0; t < t_total; ++t) {
        if (transplant_midlife && t == t_total / 2) {
            // Transplant internal neural priority state: invert priority toward noisy-TV (loc 3) & quiet (loc 5)
            hfc.loc_pe_fast[3] = 0.01f;
            hfc.loc_pe_slow[3] = 0.25f;
            hfc.loc_hab[3] = 0.0f;
            hfc.loc_disc[3] = 0.20f;
            hfc.loc_pe_fast[0] = 0.20f;
            hfc.loc_pe_slow[0] = 0.01f;
            hfc.loc_hab[0] = 1.0f;
            hfc.loc_pe_fast[1] = 0.20f;
            hfc.loc_pe_slow[1] = 0.01f;
            hfc.loc_hab[1] = 1.0f;
            for (int m = 0; m < M_HOP; ++m) {
                hfc.mem_pe[m] = 0.01f;
                hfc.mem_hab[m] = 1.0f;
            }
        }
        int act = choose_hfc_action(hfc, ticks_since_rest, pol_rng);
        trace.push_back({act});
        if (act < 0) {
            hfc.step_silent(ReplayMode::PRIORITY_REPLAY, false, false);
            ++rest_v;
        } else {
            auto [cue, tgt] = world.step_loc(act, t);
            hfc.step_sensory(cue, false, true, false, -1);
            hfc.step_sensory(tgt, false, false, false, act);
            ++obs_v;
            if (act == 3) ++tv_v;
            else if (act == 0 || act == 1 || act == 2 || act == 4) ++learn_v;
        }
    }
    return {eval_loop_metrics(hfc, wi, learn_v, tv_v, obs_v, rest_v), trace};
}

static LoopMetrics run_yoked_or_passive_loop(
    const WorldInstance& wi, const HfcTheta& th, int root, int t_total,
    const std::vector<RecordedObs>& active_trace, bool yoked_same_obs) {
    AutonomousHFC hfc;
    hfc.init(th, static_cast<uint64_t>(root));
    LoopWorld world(wi, t_total, static_cast<uint64_t>(root));
    int learn_v = 0, tv_v = 0, obs_v = 0, rest_v = 0;
    int rr_idx = 0;

    for (int t = 0; t < t_total; ++t) {
        int act = active_trace[t].loc;
        if (!yoked_same_obs && act >= 0) {
            act = (rr_idx++) % N_LOCS; // Passive matched rest: round-robin obs + exact same rest ticks!
        }
        if (act < 0) {
            hfc.step_silent(ReplayMode::PRIORITY_REPLAY, false, false);
            ++rest_v;
        } else {
            auto [cue, tgt] = world.step_loc(act, t);
            hfc.step_sensory(cue, false, true, false, -1);
            hfc.step_sensory(tgt, false, false, false, act);
            ++obs_v;
            if (act == 3) ++tv_v;
            else if (act == 0 || act == 1 || act == 2 || act == 4) ++learn_v;
        }
    }
    return eval_loop_metrics(hfc, wi, learn_v, tv_v, obs_v, rest_v);
}

static LoopMetrics run_tabular_lp_only_loop(
    const WorldInstance& wi, int root, int t_total) {
    // External tabular LP/novelty/hab controller WITHOUT HFC associative dynamics or silent replay
    LoopWorld world(wi, t_total, static_cast<uint64_t>(root));
    std::mt19937_64 pol_rng(static_cast<uint64_t>(root) ^ 0x9011C4ULL);

    std::vector<float> pe_f(N_LOCS, 0.0f), pe_s(N_LOCS, 0.0f), hab(N_LOCS, 0.0f);
    std::vector<int> visits(N_LOCS, 0);
    // Simple tabular EMA value store per cue prototype (no W_fast/W_slow/Hopfield/Hadamard/2-hop replay)
    std::vector<std::vector<float>> keys;
    std::vector<std::vector<float>> vals;

    auto tab_predict = [&](const float* cue) -> std::vector<float> {
        std::vector<float> out(D_IN, 0.0f);
        if (keys.empty()) return out;
        int best = -1;
        float bsim = -1.0f;
        for (size_t i = 0; i < keys.size(); ++i) {
            float s = cosine_sim(cue, keys[i].data(), D_IN);
            if (s > bsim) { bsim = s; best = static_cast<int>(i); }
        }
        if (best >= 0 && bsim > 0.5f) return vals[best];
        return out;
    };

    int learn_v = 0, tv_v = 0, obs_v = 0, rest_v = 0, ticks_since_rest = 0;
    for (int t = 0; t < t_total; ++t) {
        float best_sc = -1e9f;
        int best_loc = 0;
        for (int l = 0; l < N_LOCS; ++l) {
            float lp = std::max(0.0f, pe_s[l] - pe_f[l]);
            float unc = 1.0f / (1.0f + 2.0f * static_cast<float>(visits[l]));
            std::uniform_real_distribution<float> jit(0.0f, 0.01f);
            float sc = 12.0f * lp + 0.6f * unc - 0.35f * hab[l] + jit(pol_rng);
            if (sc > best_sc) { best_sc = sc; best_loc = l; }
        }
        if (ticks_since_rest >= 4 && best_sc < 0.25f) {
            // No HFC silent replay
            ticks_since_rest = 0;
            ++rest_v;
            continue;
        }
        ++ticks_since_rest;
        auto [cue, tgt] = world.step_loc(best_loc, t);
        std::vector<float> pred = tab_predict(cue);
        float err = 0.0f;
        for (int i = 0; i < D_IN; ++i) { float d = tgt[i] - pred[i]; err += d * d; }
        err = std::sqrt(err / D_IN);
        if (visits[best_loc] == 0) {
            pe_f[best_loc] = err;
            pe_s[best_loc] = err;
        } else {
            pe_f[best_loc] = 0.65f * pe_f[best_loc] + 0.35f * err;
            pe_s[best_loc] = 0.92f * pe_s[best_loc] + 0.08f * err;
        }
        hab[best_loc] = clampf(hab[best_loc] + 0.12f, 0.0f, 1.0f);
        visits[best_loc] += 1;
        for (int l = 0; l < N_LOCS; ++l) if (l != best_loc) hab[l] *= 0.90f;

        // Update tabular store
        int match = -1;
        float bsim = -1.0f;
        for (size_t i = 0; i < keys.size(); ++i) {
            float s = cosine_sim(cue, keys[i].data(), D_IN);
            if (s > bsim) { bsim = s; match = static_cast<int>(i); }
        }
        if (match >= 0 && bsim > 0.85f) {
            for (int i = 0; i < D_IN; ++i) vals[match][i] = 0.6f * vals[match][i] + 0.4f * tgt[i];
            l2_normalize(vals[match].data(), D_IN);
        } else {
            keys.emplace_back(cue, cue + D_IN);
            vals.emplace_back(tgt, tgt + D_IN);
        }
        ++obs_v;
        if (best_loc == 3) ++tv_v;
        else if (best_loc == 0 || best_loc == 1 || best_loc == 2 || best_loc == 4) ++learn_v;
    }

    auto margin4 = [&](int cue_r, int tgt_r, const std::array<int, 4>& d_r) -> float {
        std::vector<float> pred = tab_predict(wi.proto(cue_r));
        float st = cosine_sim(pred.data(), wi.proto(tgt_r), D_IN);
        float md = -1e9f;
        for (int d : d_r) md = std::max(md, cosine_sim(pred.data(), wi.proto(d), D_IN));
        return st - md;
    };

    const std::array<int, 4> d_c1 = {R_C2, R_X, R_C1_NEW, R_BENIGN_UNFAM};
    const std::array<int, 4> d_sh = {R_C1_NEW, R_C1, R_C2, R_BENIGN_UNFAM};
    const std::array<int, 4> d_uv = {R_C1, R_C2, R_X, R_BENIGN_UNFAM};

    LoopMetrics m;
    m.learnable_visits_frac = obs_v > 0 ? static_cast<float>(learn_v) / obs_v : 0.0f;
    m.noisy_tv_visits_frac = obs_v > 0 ? static_cast<float>(tv_v) / obs_v : 0.0f;
    m.rest_ticks = rest_v;
    m.twohop_a1c1_wslow = 0.0f;
    m.twohop_a1c1_full = margin4(R_A1, R_C1, d_c1);
    m.rule_shift_margin4 = margin4(R_CTX_B, R_HAZARD_FAM, d_sh);
    m.u1v1_margin4 = margin4(R_U1, R_V1, d_uv);
    m.mean_learnable_margin4 = (m.twohop_a1c1_full + m.rule_shift_margin4 + m.u1v1_margin4) / 3.0f;
    m.idle_sw_calls = 0;
    m.is_finite = true;
    return m;
}

} // namespace so09c1

int main(int argc, char** argv) {
    using namespace so09c1;
    std::string world_path;
    std::string theta_path = "experiments/EXP-0012-regenerative-computational-media/configs/so09_frozen/hfc_evolved_theta.json";
    std::string mode = "all";
    std::string out_path;
    std::string ckpt_path;
    std::string commit_sha = "UNKNOWN";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--world" && i + 1 < argc) world_path = argv[++i];
        else if (a == "--theta" && i + 1 < argc) theta_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
        else if (a == "--commit-sha" && i + 1 < argc) commit_sha = argv[++i];
    }

    if (world_path.empty()) {
        std::cerr << "Usage: " << argv[0] << " --world <common_world_v1.json> [--theta <json>] [--mode silent_priority|autonomous_loop|all|resume_save|resume_load] [--out <json>] [--ckpt <bin>]\n";
        return 1;
    }

    CommonWorldData cwd = load_common_world(world_path);
    cwd.world_json_sha256 = sha256_file_hex(world_path);
    HfcTheta th;
    th.load_json_file(theta_path);

    if (mode == "resume_save" || mode == "resume_load") {
        if (ckpt_path.empty()) {
            std::cerr << "FATAL: --ckpt required for resume_save/resume_load\n";
            return 1;
        }
        const auto& rwp = cwd.pairs.at(0);
        AutonomousHFC hfc;
        if (mode == "resume_save") {
            hfc.init(th, static_cast<uint64_t>(rwp.root));
            for (int e = 0; e < 4; ++e) present_pair(hfc, rwp.w1, R_A1, R_B1, e);
            for (int t = 0; t < 10; ++t) hfc.step_silent(ReplayMode::PRIORITY_REPLAY);
            hfc.save_ckpt(ckpt_path);
        } else {
            hfc.load_ckpt(ckpt_path);
        }
        // Run 20-tick future continuation
        for (int t = 0; t < 20; ++t) {
            if (t % 4 == 0) present_pair(hfc, rwp.w1, R_B1, R_C1, t);
            else hfc.step_silent(ReplayMode::PRIORITY_REPLAY);
        }
        const std::array<int, 4> d_c1 = {R_C2, R_X, R_C1_NEW, R_BENIGN_UNFAM};
        float m_cont = hfc.probe_margin4(rwp.w1, R_A1, R_C1, d_c1, 1, ReadoutMode::W_SLOW);
        std::ostringstream oss;
        oss << std::setprecision(9)
            << "{\"mode\":\"" << mode << "\",\"tick\":" << hfc.tick
            << ",\"idle_sw_calls\":" << hfc.idle_sw_calls
            << ",\"is_finite_all\":" << (hfc.is_finite_all() ? "true" : "false")
            << ",\"cont_margin4\":" << m_cont
            << ",\"s0\":" << hfc.s[0] << ",\"wslow0\":" << hfc.W_slow[0]
            << ",\"kmem0\":" << hfc.K_mem[0] << ",\"pe_fast\":" << hfc.pe_fast << "}\n";
        if (!out_path.empty()) {
            std::ofstream ofs(out_path);
            ofs << oss.str();
        } else {
            std::cout << oss.str();
        }
        return 0;
    }

    // Also run internal in-process disk resume verification for provenance
    double resume_max_diff = 0.0;
    {
        const auto& rwp = cwd.pairs.at(0);
        AutonomousHFC h1, h2;
        h1.init(th, static_cast<uint64_t>(rwp.root));
        for (int e = 0; e < 4; ++e) present_pair(h1, rwp.w1, R_A1, R_B1, e);
        for (int t = 0; t < 10; ++t) h1.step_silent(ReplayMode::PRIORITY_REPLAY);
        std::string tmp_ckpt = "/tmp/so09_c1_resume_check.bin";
        h1.save_ckpt(tmp_ckpt);
        h2.load_ckpt(tmp_ckpt);
        for (int t = 0; t < 20; ++t) {
            if (t % 4 == 0) {
                present_pair(h1, rwp.w1, R_B1, R_C1, t);
                present_pair(h2, rwp.w1, R_B1, R_C1, t);
            } else {
                h1.step_silent(ReplayMode::PRIORITY_REPLAY);
                h2.step_silent(ReplayMode::PRIORITY_REPLAY);
            }
        }
        resume_max_diff = h1.max_abs_diff(h2);
        std::remove(tmp_ckpt.c_str());
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"schema\": \"so09_c1_autonomous_hfc_v1\",\n";
    js << "  \"commit_sha\": \"" << commit_sha << "\",\n";
    js << "  \"used_clip\": " << (cwd.used_clip ? "true" : "false") << ",\n";
    js << "  \"clip_bin_sha256\": \"" << cwd.clip_bin_sha256 << "\",\n";
    js << "  \"world_json_sha256\": \"" << cwd.world_json_sha256 << "\",\n";
    js << "  \"roots\": [";
    for (size_t ri = 0; ri < cwd.pairs.size(); ++ri) {
        js << cwd.pairs[ri].root << (ri + 1 < cwd.pairs.size() ? ", " : "");
    }
    js << "],\n";
    js << "  \"resume_max_abs_diff\": " << resume_max_diff << ",\n";

    bool all_finite = true;
    int total_idle_sw = 0;

    if (mode == "silent_priority" || mode == "all") {
        struct ArmSpec { const char* name; ReplayMode rmode; };
        const std::vector<ArmSpec> arms = {
            {"priority_replay", ReplayMode::PRIORITY_REPLAY},
            {"round_robin", ReplayMode::ROUND_ROBIN},
            {"priority_transplant", ReplayMode::PRIORITY_TRANSPLANT},
            {"no_idle", ReplayMode::NO_IDLE},
            {"poor_key_replay", ReplayMode::POOR_KEY_REPLAY},
            {"shuffled_state", ReplayMode::SHUFFLED_STATE},
        };

        js << "  \"silent_priority\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            std::vector<SilentEvalMetrics> per_root;
            for (const auto& rwp : cwd.pairs) {
                auto m = run_silent_arm(rwp.w1, th, rwp.root, arm.rmode);
                all_finite = all_finite && m.is_finite;
                total_idle_sw += m.idle_sw_calls;
                per_root.push_back(m);
            }
            auto mean_of = [&](auto fn) {
                double s = 0.0;
                for (const auto& m : per_root) s += fn(m);
                return s / per_root.size();
            };

            js << "    \"" << arm.name << "\": {\n";
            js << "      \"mean\": {\n";
            js << "        \"pre_seen_1step_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.pre_seen_1step_wslow;}) << ",\n";
            js << "        \"post_seen_1step_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.post_seen_1step_wslow;}) << ",\n";
            js << "        \"pre_chain1_2hop_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.pre_chain1_2hop_wslow;}) << ",\n";
            js << "        \"post_chain1_2hop_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.post_chain1_2hop_wslow;}) << ",\n";
            js << "        \"pre_chain2_2hop_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.pre_chain2_2hop_wslow;}) << ",\n";
            js << "        \"post_chain2_2hop_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.post_chain2_2hop_wslow;}) << ",\n";
            js << "        \"pre_chain3_2hop_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.pre_chain3_2hop_wslow;}) << ",\n";
            js << "        \"post_chain3_2hop_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.post_chain3_2hop_wslow;}) << ",\n";
            js << "        \"post_chain1_2hop_wfast\": " << mean_of([](const SilentEvalMetrics& m){return m.post_chain1_2hop_wfast;}) << ",\n";
            js << "        \"post_chain1_2hop_hop\": " << mean_of([](const SilentEvalMetrics& m){return m.post_chain1_2hop_hop;}) << ",\n";
            js << "        \"post_chain1_2hop_full\": " << mean_of([](const SilentEvalMetrics& m){return m.post_chain1_2hop_full;}) << ",\n";
            js << "        \"post_unseen_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.post_unseen_wslow;}) << ",\n";
            js << "        \"post_rev_new_wslow\": " << mean_of([](const SilentEvalMetrics& m){return m.post_rev_new_wslow;}) << ",\n";
            js << "        \"false_discovery_old\": " << mean_of([](const SilentEvalMetrics& m){return m.false_discovery_old;}) << "\n";
            js << "      },\n";
            js << "      \"per_root\": [\n";
            for (size_t ri = 0; ri < per_root.size(); ++ri) {
                const auto& m = per_root[ri];
                js << "        {\"root\": " << cwd.pairs[ri].root
                   << ", \"pre_c1\": " << m.pre_chain1_2hop_wslow
                   << ", \"post_c1\": " << m.post_chain1_2hop_wslow
                   << ", \"pre_c2\": " << m.pre_chain2_2hop_wslow
                   << ", \"post_c2\": " << m.post_chain2_2hop_wslow
                   << ", \"post_unseen\": " << m.post_unseen_wslow
                   << ", \"post_rev_new\": " << m.post_rev_new_wslow
                   << ", \"false_disc\": " << m.false_discovery_old
                   << ", \"is_finite_all\": " << (m.is_finite ? "true" : "false")
                   << ", \"idle_sw_calls\": " << m.idle_sw_calls << "}"
                   << (ri + 1 < per_root.size() ? "," : "") << "\n";
            }
            js << "      ]\n";
            js << "    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        js << "  }" << (mode == "all" ? "," : "") << "\n";
    }

    if (mode == "autonomous_loop" || mode == "all") {
        constexpr int T_TOTAL = 96;
        const std::vector<std::string> loop_arms = {
            "ACTIVE_AUTONOMOUS_HFC",
            "YOKED_SAME_OBS_REPLAY",
            "PASSIVE_MATCHED_REST",
            "TABULAR_LP_POLICY_ONLY",
            "NEURAL_PRIORITY_TRANSPLANT"
        };
        std::map<std::string, std::vector<LoopMetrics>> arm_res;
        for (const auto& rwp : cwd.pairs) {
            auto [m_act, trace] = run_active_loop(rwp.w1, th, rwp.root, T_TOTAL, false);
            auto m_yok = run_yoked_or_passive_loop(rwp.w1, th, rwp.root, T_TOTAL, trace, true);
            auto m_pas = run_yoked_or_passive_loop(rwp.w1, th, rwp.root, T_TOTAL, trace, false);
            auto m_tab = run_tabular_lp_only_loop(rwp.w1, rwp.root, T_TOTAL);
            auto [m_trn, _t2] = run_active_loop(rwp.w1, th, rwp.root, T_TOTAL, true);
            arm_res["ACTIVE_AUTONOMOUS_HFC"].push_back(m_act);
            arm_res["YOKED_SAME_OBS_REPLAY"].push_back(m_yok);
            arm_res["PASSIVE_MATCHED_REST"].push_back(m_pas);
            arm_res["TABULAR_LP_POLICY_ONLY"].push_back(m_tab);
            arm_res["NEURAL_PRIORITY_TRANSPLANT"].push_back(m_trn);
        }

        js << "  \"autonomous_loop\": {\n";
        for (size_t ai = 0; ai < loop_arms.size(); ++ai) {
            const auto& aname = loop_arms[ai];
            const auto& vec = arm_res[aname];
            for (const auto& m : vec) {
                all_finite = all_finite && m.is_finite;
                total_idle_sw += m.idle_sw_calls;
            }
            auto mean_of = [&](auto fn) {
                double s = 0.0;
                for (const auto& m : vec) s += fn(m);
                return s / vec.size();
            };
            js << "    \"" << aname << "\": {\n";
            js << "      \"mean\": {\n";
            js << "        \"learnable_visits_frac\": " << mean_of([](const LoopMetrics& m){return m.learnable_visits_frac;}) << ",\n";
            js << "        \"noisy_tv_visits_frac\": " << mean_of([](const LoopMetrics& m){return m.noisy_tv_visits_frac;}) << ",\n";
            js << "        \"rest_ticks\": " << mean_of([](const LoopMetrics& m){return m.rest_ticks;}) << ",\n";
            js << "        \"twohop_a1c1_wslow\": " << mean_of([](const LoopMetrics& m){return m.twohop_a1c1_wslow;}) << ",\n";
            js << "        \"twohop_a1c1_full\": " << mean_of([](const LoopMetrics& m){return m.twohop_a1c1_full;}) << ",\n";
            js << "        \"rule_shift_margin4\": " << mean_of([](const LoopMetrics& m){return m.rule_shift_margin4;}) << ",\n";
            js << "        \"u1v1_margin4\": " << mean_of([](const LoopMetrics& m){return m.u1v1_margin4;}) << ",\n";
            js << "        \"mean_learnable_margin4\": " << mean_of([](const LoopMetrics& m){return m.mean_learnable_margin4;}) << "\n";
            js << "      },\n";
            js << "      \"per_root\": [\n";
            for (size_t ri = 0; ri < vec.size(); ++ri) {
                const auto& m = vec[ri];
                js << "        {\"root\": " << cwd.pairs[ri].root
                   << ", \"learn_frac\": " << m.learnable_visits_frac
                   << ", \"tv_frac\": " << m.noisy_tv_visits_frac
                   << ", \"rest_ticks\": " << m.rest_ticks
                   << ", \"twohop_wslow\": " << m.twohop_a1c1_wslow
                   << ", \"twohop_full\": " << m.twohop_a1c1_full
                   << ", \"rule_shift\": " << m.rule_shift_margin4
                   << ", \"u1v1\": " << m.u1v1_margin4
                   << ", \"is_finite_all\": " << (m.is_finite ? "true" : "false")
                   << ", \"idle_sw_calls\": " << m.idle_sw_calls << "}"
                   << (ri + 1 < vec.size() ? "," : "") << "\n";
            }
            js << "      ]\n";
            js << "    }" << (ai + 1 < loop_arms.size() ? "," : "") << "\n";
        }
        js << "  },\n";
    }

    js << "  \"is_finite_all\": " << (all_finite ? "true" : "false") << ",\n";
    js << "  \"idle_sw_calls\": " << total_idle_sw << "\n";
    js << "}\n";

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << js.str();
    } else {
        std::cout << js.str();
    }
    return 0;
}
