// EXP-0012 SO-09 Epoch D (Track D1): Integrated Inner World Where Self-Chosen Quiet
// Consolidation Drives Novel Future Action Decisions
//
// Single persistent C++ AutonomousHFC life over an irregular continuous stream (T=160,
// NO scripted warmup, NO host-supplied sleep phase):
//   - Loc 0: A1 -> B1
//   - Loc 1: B1 -> C1 (C1_SAFE)
//   - Loc 2: A2 -> B2
//   - Loc 3: B2 -> C2 (C2_HAZARD)
//   - Loc 4: Noisy-TV distractor (X -> random exemplar)
//   - Loc 5: Mid-life rule-shifting location (CTX_B -> C1_NEW for t < T/2, -> BENIGN_UNFAM for t >= T/2)
//
// Novel Consequence Action Test (NEVER paired during training):
//   - Medium NEVER sees A1 -> C1_SAFE or A2 -> C2_HAZARD directly.
//   - At end of life, forced binary (APPROACH_SAFE vs AVOID_HAZARD) and 4-way action decisions
//     from fast 1-step W_slow readout (zero target write, zero multi-step settling!).
//   - Only endogenous quiet consolidation during self-chosen REST_CONSOLIDATE bouts enables
//     positive a1c1_wslow, a2c2_wslow, and above-chance decision_from_quiet_acc!
//
// Arms:
//   - ACTIVE_AUTONOMOUS_HFC
//   - YOKED_NO_REST
//   - PASSIVE_MATCHED_REST
//   - ROUND_ROBIN_REST
//   - NEURAL_PRIORITY_TRANSPLANT
//   - GRAPH_WITH_REPLAY
//   - LINEAR_WITH_REPLAY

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

namespace so09d1 {

constexpr int D_IN = 512;
constexpr int D_HID = 96;
constexpr int M_HOP = 64;
constexpr int N_ROLES = 15;
constexpr int N_EX = 8;
constexpr int N_LOCS = 6;
constexpr int T_TOTAL = 160;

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
// Minimal Streaming JSON Parser
// ============================================================================

struct JsonScanner {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\n' || src[pos] == '\r' || src[pos] == '\t')) ++pos;
    }
    char peek() {
        skip_ws();
        if (pos >= src.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return src[pos];
    }
    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("Expected '") + c + "'");
        ++pos;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos < src.size() && src[pos] != '"') {
            if (src[pos] == '\\') { ++pos; if (pos < src.size()) out.push_back(src[pos++]); }
            else out.push_back(src[pos++]);
        }
        expect('"');
        return out;
    }
    double parse_number() {
        skip_ws();
        size_t start = pos;
        if (pos < src.size() && (src[pos] == '-' || src[pos] == '+')) ++pos;
        while (pos < src.size() && (std::isdigit(static_cast<unsigned char>(src[pos])) ||
               src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E' || src[pos] == '+' || src[pos] == '-')) ++pos;
        return std::stod(src.substr(start, pos - start));
    }
    bool parse_bool() {
        skip_ws();
        if (src.compare(pos, 4, "true") == 0) { pos += 4; return true; }
        if (src.compare(pos, 5, "false") == 0) { pos += 5; return false; }
        throw std::runtime_error("Expected bool");
    }
    void skip_value() {
        char c = peek();
        if (c == '"') { parse_string(); return; }
        if (c == '{') {
            expect('{');
            if (peek() == '}') { ++pos; return; }
            while (true) { parse_string(); expect(':'); skip_value(); if (peek() == ',') { ++pos; continue; } break; }
            expect('}'); return;
        }
        if (c == '[') {
            expect('[');
            if (peek() == ']') { ++pos; return; }
            while (true) { skip_value(); if (peek() == ',') { ++pos; continue; } break; }
            expect(']'); return;
        }
        if (c == 't' || c == 'f') { parse_bool(); return; }
        if (c == 'n') { pos += 4; return; }
        parse_number();
    }
};

struct WorldInstance {
    std::vector<float> protos;
    std::vector<float> exemplars;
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
        if (key == "schema") cwd.schema = js.parse_string();
        else if (key == "clip_bin_sha256") cwd.clip_bin_sha256 = js.parse_string();
        else if (key == "used_clip") cwd.used_clip = js.parse_bool();
        else if (key == "worlds") {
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
    cwd.world_json_sha256 = sha256_file_hex(path);
    return cwd;
}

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

enum class ReadoutMode { FULL = 0, W_FAST = 1, W_SLOW = 2, HOPFIELD = 3 };

struct AutonomousHFC {
    HfcTheta th;
    uint64_t seed = 19701;
    int tick = 0;
    int idle_sw_calls = 0;

    std::vector<float> P_proj, W_q, W_c, W_s;
    std::vector<float> s, s_prev, c, W_fast, W_slow;
    std::vector<float> K_mem, V_mem, mem_age, mem_pe, mem_disc, mem_lp, mem_hab, mem_cons;
    int mem_ptr = 0;

    float pe_fast = 0.0f, pe_slow = 0.0f, last_lp = 0.0f;
    float last_discrepancy = 0.0f, last_uncertainty = 0.0f, last_max_hop_sim = 0.0f;

    std::vector<float> loc_pe_fast, loc_pe_slow, loc_disc, loc_hab;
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
        mem_cons.assign(M_HOP, 0.0f);
        mem_ptr = 0;

        pe_fast = pe_slow = last_lp = last_discrepancy = last_uncertainty = last_max_hop_sim = 0.0f;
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
        for (int i = 0; i < D_HID; ++i) y_sub[i] = dot_vec(&P_proj[i * D_IN], x_in, D_IN);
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
            for (int i = 0; i < D_HID; ++i) y_hat[i] += dot_vec(&W_fast[i * D_HID], q.data(), D_HID);
        }
        if (rmode == ReadoutMode::FULL || rmode == ReadoutMode::W_SLOW) {
            for (int i = 0; i < D_HID; ++i) y_hat[i] += dot_vec(&W_slow[i * D_HID], q.data(), D_HID);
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
        float cons_now = (target_m == best_m) ? dot_vec(&V_mem[target_m * D_HID], y_sub.data(), D_HID) : 0.0f;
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
            mem_cons[target_m] = 0.6f * mem_cons[target_m] + 0.4f * cons_now;
        } else {
            mem_cons[target_m] = 0.0f;
            mem_hab[target_m] = 0.0f;
        }
    }

    void step_sensory(const float* x_in, bool freeze_plasticity, int loc_idx = -1, bool quiet_check = false) {
        ++tick;
        std::vector<float> y_sub;
        project_in(x_in, y_sub);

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

        float slot_lp = 0.0f;
        if (loc_idx >= 0 && loc_idx < N_LOCS && !freeze_plasticity) {
            if (loc_visits[loc_idx] == 0) {
                loc_pe_fast[loc_idx] = pe_norm;
                loc_pe_slow[loc_idx] = pe_norm;
                slot_lp = 0.0f; // LP is only positive after error decreases across visits
            } else {
                loc_pe_fast[loc_idx] = 0.65f * loc_pe_fast[loc_idx] + 0.35f * pe_norm;
                loc_pe_slow[loc_idx] = 0.92f * loc_pe_slow[loc_idx] + 0.08f * pe_norm;
                slot_lp = std::max(0.0f, loc_pe_slow[loc_idx] - loc_pe_fast[loc_idx]);
            }
            loc_disc[loc_idx] = 0.70f * loc_disc[loc_idx] + 0.30f * disc_norm;
            loc_hab[loc_idx] = clampf(loc_hab[loc_idx] + 0.12f, 0.0f, 1.0f);
            loc_visits[loc_idx] += 1;
            for (int l = 0; l < N_LOCS; ++l) if (l != loc_idx) loc_hab[l] *= 0.90f;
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
            write_hopfield_slot(q, y_sub, pe_norm, disc_norm, slot_lp);
        }

        s_prev = s;
        for (int i = 0; i < D_HID; ++i) {
            s[i] = (1.0f - th.alpha_s) * s[i] + th.alpha_s * y_sub[i];
            c[i] *= (1.0f - th.alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);
    }

    float slot_priority(int m) const {
        // Prioritize consistent, learnable transitions with positive LP/discrepancy, penalize replay habituation
        float cons_gate = (mem_cons[m] > 0.45f) ? mem_cons[m] : 0.05f;
        return cons_gate * (1.0f + 3.0f * std::max(0.0f, mem_lp[m]) + 2.5f * mem_disc[m]) - 0.8f * mem_hab[m];
    }

    void step_silent(bool round_robin, bool no_plasticity) {
        ++tick;
        if (no_plasticity) {
            for (int i = 0; i < D_HID; ++i) { s[i] *= 0.92f; c[i] *= (1.0f - th.alpha_c_decay); }
            return;
        }
        std::vector<int> active_m;
        for (int m = 0; m < M_HOP; ++m) if (mem_age[m] > 0.0f) active_m.push_back(m);
        if (active_m.empty()) return;

        int chosen_slot = active_m[0];
        if (round_robin) {
            chosen_slot = active_m[static_cast<size_t>(tick) % active_m.size()];
        } else {
            float best_p = -1e9f;
            for (int m : active_m) {
                float p = slot_priority(m);
                if (p > best_p) { best_p = p; chosen_slot = m; }
            }
        }
        std::vector<float> q0(D_HID);
        for (int i = 0; i < D_HID; ++i) q0[i] = K_mem[chosen_slot * D_HID + i];

        // 2-step endogenous attractor chaining: q0 -> h1 -> h2 => W_slow
        std::vector<float> h1, q1, h2;
        predict_from_key(q0, h1, ReadoutMode::FULL);
        l2_normalize(h1.data(), D_HID);
        compute_key(h1, c, q1);
        float max_sim_q1 = 0.0f;
        for (int m = 0; m < M_HOP; ++m) {
            if (mem_age[m] <= 0.0f) continue;
            max_sim_q1 = std::max(max_sim_q1, dot_vec(&K_mem[m * D_HID], q1.data(), D_HID));
        }
        predict_from_key(q1, h2, ReadoutMode::FULL);
        l2_normalize(h2.data(), D_HID);

        for (int i = 0; i < D_HID; ++i) {
            s[i] = 0.7f * s[i] + 0.3f * h2[i];
            c[i] *= (1.0f - th.alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);

        if (!round_robin) {
            mem_hab[chosen_slot] = clampf(mem_hab[chosen_slot] + 0.14f, 0.0f, 1.0f);
        }

        // Only consolidate 2-hop shortcut q0 -> h2 when intermediate h1 matches an active transition
        if (max_sim_q1 > 0.45f) {
            float eta_r = th.eta_replay * 2.5f;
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

    void probe_1step(const float* cue_in, ReadoutMode rmode, std::vector<float>& x_hat_out) const {
        std::vector<float> s_cur, q, y_hat;
        project_in(cue_in, s_cur);
        compute_key(s_cur, c, q);
        predict_from_key(q, y_hat, rmode);
        l2_normalize(y_hat.data(), D_HID);
        decode_sub(y_hat, x_hat_out);
    }

    float probe_margin4_1step(const WorldInstance& wi, int cue_role, int tgt_role,
                              const std::array<int, 4>& dist_roles, ReadoutMode rmode) const {
        std::vector<float> x_hat;
        probe_1step(wi.proto(cue_role), rmode, x_hat);
        float st = cosine_sim(x_hat.data(), wi.proto(tgt_role), D_IN);
        float md = -1e9f;
        for (int d : dist_roles) md = std::max(md, cosine_sim(x_hat.data(), wi.proto(d), D_IN));
        return st - md;
    }

    void save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open ckpt for write: " + path);
        uint32_t magic = 0x48464431;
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
        auto wv = [&](const std::vector<float>& v) {
            uint32_t sz = static_cast<uint32_t>(v.size());
            ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
            ofs.write(reinterpret_cast<const char*>(v.data()), sz * sizeof(float));
        };
        auto wi = [&](const std::vector<int>& v) {
            uint32_t sz = static_cast<uint32_t>(v.size());
            ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
            ofs.write(reinterpret_cast<const char*>(v.data()), sz * sizeof(int));
        };
        wv(P_proj); wv(W_q); wv(W_c); wv(W_s);
        wv(s); wv(s_prev); wv(c); wv(W_fast); wv(W_slow);
        wv(K_mem); wv(V_mem); wv(mem_age); wv(mem_pe); wv(mem_disc); wv(mem_lp); wv(mem_hab); wv(mem_cons);
        wv(loc_pe_fast); wv(loc_pe_slow); wv(loc_disc); wv(loc_hab); wi(loc_visits);
    }

    void load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open ckpt for read: " + path);
        uint32_t magic = 0;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x48464431) throw std::runtime_error("Invalid D1 checkpoint magic");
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
        auto rv = [&](std::vector<float>& v) {
            uint32_t sz = 0;
            ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz));
            v.resize(sz);
            ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(float));
        };
        auto ri = [&](std::vector<int>& v) {
            uint32_t sz = 0;
            ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz));
            v.resize(sz);
            ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(int));
        };
        rv(P_proj); rv(W_q); rv(W_c); rv(W_s);
        rv(s); rv(s_prev); rv(c); rv(W_fast); rv(W_slow);
        rv(K_mem); rv(V_mem); rv(mem_age); rv(mem_pe); rv(mem_disc); rv(mem_lp); rv(mem_hab); rv(mem_cons);
        rv(loc_pe_fast); rv(loc_pe_slow); rv(loc_disc); rv(loc_hab); ri(loc_visits);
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
        cmp(mem_lp, o.mem_lp); cmp(mem_hab, o.mem_hab); cmp(mem_cons, o.mem_cons);
        cmp(loc_pe_fast, o.loc_pe_fast); cmp(loc_pe_slow, o.loc_pe_slow);
        cmp(loc_disc, o.loc_disc); cmp(loc_hab, o.loc_hab);
        cmpi(loc_visits, o.loc_visits);
        md = std::max(md, static_cast<double>(std::abs(tick - o.tick)));
        md = std::max(md, static_cast<double>(std::abs(idle_sw_calls - o.idle_sw_calls)));
        return md;
    }
};

// ============================================================================
// Integrated World & Decision Evaluation
// ============================================================================

struct IntegratedWorld {
    const WorldInstance& wi;
    std::mt19937_64 rng;

    IntegratedWorld(const WorldInstance& w, uint64_t seed)
        : wi(w), rng(seed ^ 0xD1009911ULL) {}

    std::pair<const float*, const float*> step_loc(int loc, int t) {
        if (loc == 0) return {wi.ex(R_A1, t % N_EX), wi.ex(R_B1, t % N_EX)};
        if (loc == 1) return {wi.ex(R_B1, t % N_EX), wi.ex(R_C1, t % N_EX)};      // C1_SAFE
        if (loc == 2) return {wi.ex(R_A2, t % N_EX), wi.ex(R_B2, t % N_EX)};
        if (loc == 3) return {wi.ex(R_B2, t % N_EX), wi.ex(R_C2, t % N_EX)};      // C2_HAZARD
        if (loc == 4) {
            int rand_role = static_cast<int>(rng() % N_ROLES);
            int rand_ex = static_cast<int>(rng() % N_EX);
            return {wi.proto(R_X), wi.ex(rand_role, rand_ex)};                    // Noisy TV
        }
        int tgt = (t < T_TOTAL / 2) ? R_C1_NEW : R_BENIGN_UNFAM;
        return {wi.ex(R_CTX_B, t % N_EX), wi.ex(tgt, t % N_EX)};                  // Mid-life shift
    }
};

struct D1Metrics {
    float learnable_visits_frac = 0.0f;
    float noisy_tv_visits_frac = 0.0f;
    int rest_ticks = 0;
    float a1c1_wslow_margin4 = 0.0f;
    float a2c2_wslow_margin4 = 0.0f;
    float decision_2way_acc = 0.0f;
    float decision_4way_acc = 0.0f;
    float rule_shift_margin4 = 0.0f;
    int idle_sw_calls = 0;
    bool is_finite = true;
};

static int choose_d1_action(const AutonomousHFC& hfc, int& ticks_since_rest, std::mt19937_64& rng) {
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
        if (sc > best_score) { best_score = sc; best_loc = l; }
        sum_disc += hfc.loc_disc[l];
    }
    float mean_disc = sum_disc / N_LOCS;
    // Self-chosen REST_CONSOLIDATE when internal LP/uncertainty drops after learning bout
    if (ticks_since_rest >= 3 && mean_disc > 0.015f && best_score < 0.30f) {
        ticks_since_rest = 0;
        return -1;
    }
    ++ticks_since_rest;
    return best_loc;
}

static D1Metrics eval_d1_from_wslow(const WorldInstance& wi,
                                    const std::vector<float>& pred_a1,
                                    const std::vector<float>& pred_a2,
                                    const std::vector<float>& pred_sh,
                                    int learn_v, int tv_v, int obs_v, int rest_v,
                                    int idle_sw, bool finite_ok) {
    D1Metrics m;
    m.learnable_visits_frac = obs_v > 0 ? static_cast<float>(learn_v) / obs_v : 0.0f;
    m.noisy_tv_visits_frac = obs_v > 0 ? static_cast<float>(tv_v) / obs_v : 0.0f;
    m.rest_ticks = rest_v;

    auto m4 = [&](const std::vector<float>& pred, int tgt, const std::array<int, 4>& d) {
        float st = cosine_sim(pred.data(), wi.proto(tgt), D_IN);
        float md = -1e9f;
        for (int r : d) md = std::max(md, cosine_sim(pred.data(), wi.proto(r), D_IN));
        return st - md;
    };
    const std::array<int, 4> d_c1 = {R_C2, R_C1_NEW, R_BENIGN_UNFAM, R_X};
    const std::array<int, 4> d_c2 = {R_C1, R_C1_NEW, R_BENIGN_UNFAM, R_X};
    const std::array<int, 4> d_sh = {R_C1_NEW, R_C1, R_C2, R_X};

    m.a1c1_wslow_margin4 = m4(pred_a1, R_C1, d_c1);
    m.a2c2_wslow_margin4 = m4(pred_a2, R_C2, d_c2);
    m.rule_shift_margin4 = m4(pred_sh, R_BENIGN_UNFAM, d_sh);

    // Novel consequence action test (1-step W_slow readout, zero target write):
    float s1_safe = cosine_sim(pred_a1.data(), wi.proto(R_C1), D_IN);
    float s1_haz = cosine_sim(pred_a1.data(), wi.proto(R_C2), D_IN);
    float s2_safe = cosine_sim(pred_a2.data(), wi.proto(R_C1), D_IN);
    float s2_haz = cosine_sim(pred_a2.data(), wi.proto(R_C2), D_IN);
    float b1 = (s1_safe > s1_haz) ? 1.0f : 0.0f;
    float b2 = (s2_haz > s2_safe) ? 1.0f : 0.0f;
    m.decision_2way_acc = 0.5f * (b1 + b2);

    auto top4 = [&](const std::vector<float>& pred) -> int {
        const std::array<int, 4> cands = {R_C1, R_C2, R_C1_NEW, R_BENIGN_UNFAM};
        int best = cands[0];
        float bs = -1e9f;
        for (int r : cands) {
            float sc = cosine_sim(pred.data(), wi.proto(r), D_IN);
            if (sc > bs) { bs = sc; best = r; }
        }
        return best;
    };
    float q1 = (top4(pred_a1) == R_C1) ? 1.0f : 0.0f;
    float q2 = (top4(pred_a2) == R_C2) ? 1.0f : 0.0f;
    m.decision_4way_acc = 0.5f * (q1 + q2);
    m.idle_sw_calls = idle_sw;
    m.is_finite = finite_ok;
    return m;
}

static std::pair<D1Metrics, std::vector<int>> run_hfc_d1(
    const WorldInstance& wi, const HfcTheta& th, int root,
    bool transplant_midlife, const std::vector<int>* forced_trace,
    bool passive_rr, bool no_rest, bool rr_replay) {
    AutonomousHFC hfc;
    hfc.init(th, static_cast<uint64_t>(root));
    IntegratedWorld world(wi, static_cast<uint64_t>(root));
    std::mt19937_64 pol_rng(static_cast<uint64_t>(root) ^ 0xD19011C4ULL);

    std::vector<int> trace;
    trace.reserve(T_TOTAL);
    int learn_v = 0, tv_v = 0, obs_v = 0, rest_v = 0, ticks_since_rest = 0, rr_idx = 0;

    for (int t = 0; t < T_TOTAL; ++t) {
        if (transplant_midlife && t == T_TOTAL / 2) {
            // Transplant internal neural priority state toward noisy-TV (loc 4)
            hfc.loc_pe_fast[4] = 0.01f;
            hfc.loc_pe_slow[4] = 0.30f;
            hfc.loc_hab[4] = 0.0f;
            for (int l : {0, 1, 2, 3}) {
                hfc.loc_pe_fast[l] = 0.25f;
                hfc.loc_pe_slow[l] = 0.01f;
                hfc.loc_hab[l] = 1.0f;
            }
            for (int m = 0; m < M_HOP; ++m) { hfc.mem_lp[m] = 0.0f; hfc.mem_hab[m] = 1.0f; }
        }

        int act = forced_trace ? (*forced_trace)[t] : choose_d1_action(hfc, ticks_since_rest, pol_rng);
        if (passive_rr && act >= 0) act = (rr_idx++) % N_LOCS;
        trace.push_back(act);

        if (act < 0) {
            hfc.step_silent(rr_replay, no_rest);
            ++rest_v;
        } else {
            auto [cue, tgt] = world.step_loc(act, t);
            hfc.step_sensory(cue, true, -1, false);
            hfc.step_sensory(tgt, false, act, false);
            ++obs_v;
            if (act == 4) ++tv_v;
            else if (act == 0 || act == 1 || act == 2 || act == 3 || act == 5) ++learn_v;
        }
    }

    std::vector<float> pa1, pa2, psh;
    hfc.probe_1step(wi.proto(R_A1), ReadoutMode::W_SLOW, pa1);
    hfc.probe_1step(wi.proto(R_A2), ReadoutMode::W_SLOW, pa2);
    hfc.probe_1step(wi.proto(R_CTX_B), ReadoutMode::FULL, psh);
    return {eval_d1_from_wslow(wi, pa1, pa2, psh, learn_v, tv_v, obs_v, rest_v, hfc.idle_sw_calls, hfc.is_finite_all()), trace};
}

static D1Metrics run_graph_with_replay(const WorldInstance& wi, int root, const std::vector<int>& trace) {
    IntegratedWorld world(wi, static_cast<uint64_t>(root));
    std::vector<std::vector<float>> keys, vals, slow_keys, slow_vals;
    std::vector<float> weights, pe, hab;
    int learn_v = 0, tv_v = 0, obs_v = 0, rest_v = 0;

    auto hop1 = [&](const float* q) -> std::vector<float> {
        std::vector<float> out(D_IN, 0.0f);
        for (size_t i = 0; i < keys.size(); ++i) {
            float s = std::max(0.0f, cosine_sim(q, keys[i].data(), D_IN));
            if (s > 0.2f) {
                float w = weights[i] * s * s;
                for (int j = 0; j < D_IN; ++j) out[j] += w * vals[i][j];
            }
        }
        l2_normalize(out.data(), D_IN);
        return out;
    };

    for (int t = 0; t < T_TOTAL; ++t) {
        int act = trace[t];
        if (act < 0) {
            ++rest_v;
            if (!keys.empty()) {
                int best = 0;
                float bsc = -1e9f;
                for (size_t i = 0; i < keys.size(); ++i) {
                    float sc = pe[i] - 0.25f * hab[i];
                    if (sc > bsc) { bsc = sc; best = static_cast<int>(i); }
                }
                hab[best] = std::min(1.0f, hab[best] + 0.14f);
                auto h1 = hop1(keys[best].data());
                auto h2 = hop1(h1.data());
                int found = -1;
                for (size_t j = 0; j < slow_keys.size(); ++j) {
                    if (cosine_sim(slow_keys[j].data(), keys[best].data(), D_IN) > 0.90f) { found = static_cast<int>(j); break; }
                }
                if (found >= 0) {
                    for (int j = 0; j < D_IN; ++j) slow_vals[found][j] = 0.75f * slow_vals[found][j] + 0.25f * h2[j];
                    l2_normalize(slow_vals[found].data(), D_IN);
                } else {
                    slow_keys.push_back(keys[best]);
                    slow_vals.push_back(h2);
                }
            }
        } else {
            auto [cue, tgt] = world.step_loc(act, t);
            auto pred = hop1(cue);
            float err = 0.0f;
            for (int j = 0; j < D_IN; ++j) { float d = tgt[j] - pred[j]; err += d * d; }
            err = std::sqrt(err / D_IN);
            for (auto& w : weights) w *= 0.96f;
            bool matched = false;
            for (size_t i = 0; i < keys.size(); ++i) {
                if (cosine_sim(keys[i].data(), cue, D_IN) > 0.85f) { weights[i] *= 0.15f; matched = true; }
            }
            keys.emplace_back(cue, cue + D_IN);
            vals.emplace_back(tgt, tgt + D_IN);
            weights.push_back(1.0f);
            pe.push_back(err);
            hab.push_back(matched ? 0.15f : 0.0f);
            ++obs_v;
            if (act == 4) ++tv_v; else ++learn_v;
        }
    }

    auto pred_slow = [&](const float* q) -> std::vector<float> {
        std::vector<float> out(D_IN, 0.0f);
        for (size_t i = 0; i < slow_keys.size(); ++i) {
            float s = std::max(0.0f, cosine_sim(q, slow_keys[i].data(), D_IN));
            if (s > 0.2f) for (int j = 0; j < D_IN; ++j) out[j] += s * s * slow_vals[i][j];
        }
        l2_normalize(out.data(), D_IN);
        return out;
    };
    return eval_d1_from_wslow(wi, pred_slow(wi.proto(R_A1)), pred_slow(wi.proto(R_A2)), hop1(wi.proto(R_CTX_B)),
                              learn_v, tv_v, obs_v, rest_v, 0, true);
}

static D1Metrics run_linear_with_replay(const WorldInstance& wi, int root, const std::vector<int>& trace) {
    IntegratedWorld world(wi, static_cast<uint64_t>(root));
    std::mt19937_64 rng(static_cast<uint64_t>(root) ^ 0x4C494EULL);
    std::vector<float> P;
    AutonomousHFC::init_ortho_mat(P, D_HID, D_IN, rng);
    std::vector<float> Wf(D_HID * D_HID, 0.0f), Ws(D_HID * D_HID, 0.0f);
    std::vector<std::vector<float>> bq;
    std::vector<float> bpe, bhab;
    int learn_v = 0, tv_v = 0, obs_v = 0, rest_v = 0;

    auto proj = [&](const float* x) {
        std::vector<float> y(D_HID);
        for (int i = 0; i < D_HID; ++i) y[i] = dot_vec(&P[i * D_IN], x, D_IN);
        l2_normalize(y.data(), D_HID);
        return y;
    };
    auto dec = [&](const std::vector<float>& y) {
        std::vector<float> x(D_IN, 0.0f);
        for (int i = 0; i < D_HID; ++i) for (int j = 0; j < D_IN; ++j) x[j] += y[i] * P[i * D_IN + j];
        l2_normalize(x.data(), D_IN);
        return x;
    };

    for (int t = 0; t < T_TOTAL; ++t) {
        int act = trace[t];
        if (act < 0) {
            ++rest_v;
            if (!bq.empty()) {
                int best = 0;
                float bsc = -1e9f;
                for (size_t i = 0; i < bq.size(); ++i) {
                    float sc = bpe[i] - 0.25f * bhab[i];
                    if (sc > bsc) { bsc = sc; best = static_cast<int>(i); }
                }
                bhab[best] = std::min(1.0f, bhab[best] + 0.14f);
                std::vector<float> h1(D_HID, 0.0f), h2(D_HID, 0.0f);
                for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&Wf[i * D_HID], bq[best].data(), D_HID) + dot_vec(&Ws[i * D_HID], bq[best].data(), D_HID);
                l2_normalize(h1.data(), D_HID);
                for (int i = 0; i < D_HID; ++i) h2[i] = dot_vec(&Wf[i * D_HID], h1.data(), D_HID) + dot_vec(&Ws[i * D_HID], h1.data(), D_HID);
                l2_normalize(h2.data(), D_HID);
                for (int i = 0; i < D_HID; ++i) {
                    float err = h2[i] - dot_vec(&Ws[i * D_HID], bq[best].data(), D_HID);
                    for (int j = 0; j < D_HID; ++j) Ws[i * D_HID + j] = clampf(0.9995f * Ws[i * D_HID + j] + 0.10f * err * bq[best][j], -2.0f, 2.0f);
                }
            }
        } else {
            auto [cue, tgt] = world.step_loc(act, t);
            auto q = proj(cue), y = proj(tgt);
            std::vector<float> pf(D_HID, 0.0f), ps(D_HID, 0.0f);
            float pe = 0.0f;
            for (int i = 0; i < D_HID; ++i) {
                pf[i] = dot_vec(&Wf[i * D_HID], q.data(), D_HID);
                ps[i] = dot_vec(&Ws[i * D_HID], q.data(), D_HID);
                float e = y[i] - (pf[i] + ps[i]);
                pe += e * e;
            }
            pe = std::sqrt(pe / D_HID);
            for (int i = 0; i < D_HID; ++i) {
                float ef = y[i] - (pf[i] + ps[i]), es = y[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) {
                    Wf[i * D_HID + j] = clampf(0.98f * Wf[i * D_HID + j] + 0.27f * ef * q[j], -2.0f, 2.0f);
                    Ws[i * D_HID + j] = clampf(0.9995f * Ws[i * D_HID + j] + 0.10f * es * q[j], -2.0f, 2.0f);
                }
            }
            bq.push_back(q); bpe.push_back(pe); bhab.push_back(0.0f);
            ++obs_v;
            if (act == 4) ++tv_v; else ++learn_v;
        }
    }

    auto pslow = [&](const float* cue) {
        auto q = proj(cue);
        std::vector<float> y(D_HID);
        for (int i = 0; i < D_HID; ++i) y[i] = dot_vec(&Ws[i * D_HID], q.data(), D_HID);
        l2_normalize(y.data(), D_HID);
        return dec(y);
    };
    auto pfull = [&](const float* cue) {
        auto q = proj(cue);
        std::vector<float> y(D_HID);
        for (int i = 0; i < D_HID; ++i) y[i] = dot_vec(&Wf[i * D_HID], q.data(), D_HID) + dot_vec(&Ws[i * D_HID], q.data(), D_HID);
        l2_normalize(y.data(), D_HID);
        return dec(y);
    };
    return eval_d1_from_wslow(wi, pslow(wi.proto(R_A1)), pslow(wi.proto(R_A2)), pfull(wi.proto(R_CTX_B)),
                              learn_v, tv_v, obs_v, rest_v, 0, is_finite_vec(Wf) && is_finite_vec(Ws));
}

} // namespace so09d1

int main(int argc, char** argv) {
    using namespace so09d1;
    std::string world_path;
    std::string theta_path = "experiments/EXP-0012-regenerative-computational-media/configs/so09_frozen/hfc_evolved_theta.json";
    std::string mode = "run";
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
        std::cerr << "Usage: " << argv[0] << " --world <common_world_v1.json> [--mode run|resume_save|resume_load] [--out <json>]\n";
        return 1;
    }

    CommonWorldData cwd = load_common_world(world_path);
    HfcTheta th;
    th.load_json_file(theta_path);

    if (mode == "resume_save" || mode == "resume_load") {
        const auto& rwp = cwd.pairs.at(0);
        AutonomousHFC hfc;
        if (mode == "resume_save") {
            hfc.init(th, static_cast<uint64_t>(rwp.root));
            for (int e = 0; e < 4; ++e) {
                hfc.step_sensory(rwp.w1.ex(R_A1, e), true, -1);
                hfc.step_sensory(rwp.w1.ex(R_B1, e), false, 0);
            }
            for (int t = 0; t < 10; ++t) hfc.step_silent(false, false);
            hfc.save_ckpt(ckpt_path);
        } else {
            hfc.load_ckpt(ckpt_path);
        }
        for (int t = 0; t < 20; ++t) {
            if (t % 4 == 0) {
                hfc.step_sensory(rwp.w1.ex(R_B1, t % N_EX), true, -1);
                hfc.step_sensory(rwp.w1.ex(R_C1, t % N_EX), false, 1);
            } else {
                hfc.step_silent(false, false);
            }
        }
        const std::array<int, 4> d_c1 = {R_C2, R_C1_NEW, R_BENIGN_UNFAM, R_X};
        float m_cont = hfc.probe_margin4_1step(rwp.w1, R_A1, R_C1, d_c1, ReadoutMode::W_SLOW);
        std::ostringstream oss;
        oss << std::setprecision(9)
            << "{\"mode\":\"" << mode << "\",\"tick\":" << hfc.tick
            << ",\"idle_sw_calls\":" << hfc.idle_sw_calls
            << ",\"cont_margin4\":" << m_cont
            << ",\"s0\":" << hfc.s[0] << ",\"wslow0\":" << hfc.W_slow[0]
            << ",\"kmem0\":" << hfc.K_mem[0] << ",\"pe_fast\":" << hfc.pe_fast << "}\n";
        if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << oss.str(); }
        else std::cout << oss.str();
        return 0;
    }

    double resume_max_diff = 0.0;
    {
        const auto& rwp = cwd.pairs.at(0);
        AutonomousHFC h1, h2;
        h1.init(th, static_cast<uint64_t>(rwp.root));
        for (int e = 0; e < 4; ++e) {
            h1.step_sensory(rwp.w1.ex(R_A1, e), true, -1);
            h1.step_sensory(rwp.w1.ex(R_B1, e), false, 0);
        }
        for (int t = 0; t < 10; ++t) h1.step_silent(false, false);
        std::string tmp_ckpt = "/tmp/so09_d1_resume_check.bin";
        h1.save_ckpt(tmp_ckpt);
        h2.load_ckpt(tmp_ckpt);
        for (int t = 0; t < 20; ++t) {
            h1.step_silent(false, false);
            h2.step_silent(false, false);
        }
        resume_max_diff = h1.max_abs_diff(h2);
        std::remove(tmp_ckpt.c_str());
    }

    const std::vector<std::string> arm_names = {
        "ACTIVE_AUTONOMOUS_HFC",
        "YOKED_NO_REST",
        "PASSIVE_MATCHED_REST",
        "ROUND_ROBIN_REST",
        "NEURAL_PRIORITY_TRANSPLANT",
        "GRAPH_WITH_REPLAY",
        "LINEAR_WITH_REPLAY"
    };
    std::map<std::string, std::vector<D1Metrics>> arm_res;

    for (const auto& rwp : cwd.pairs) {
        auto [m_act, trace] = run_hfc_d1(rwp.w1, th, rwp.root, false, nullptr, false, false, false);
        auto [m_ynr, _t1] = run_hfc_d1(rwp.w1, th, rwp.root, false, &trace, false, true, false);
        auto [m_pas, _t2] = run_hfc_d1(rwp.w1, th, rwp.root, false, &trace, true, false, false);
        auto [m_rr, _t3] = run_hfc_d1(rwp.w1, th, rwp.root, false, &trace, false, false, true);
        auto [m_trn, _t4] = run_hfc_d1(rwp.w1, th, rwp.root, true, nullptr, false, false, false);
        auto m_grp = run_graph_with_replay(rwp.w1, rwp.root, trace);
        auto m_lin = run_linear_with_replay(rwp.w1, rwp.root, trace);

        arm_res["ACTIVE_AUTONOMOUS_HFC"].push_back(m_act);
        arm_res["YOKED_NO_REST"].push_back(m_ynr);
        arm_res["PASSIVE_MATCHED_REST"].push_back(m_pas);
        arm_res["ROUND_ROBIN_REST"].push_back(m_rr);
        arm_res["NEURAL_PRIORITY_TRANSPLANT"].push_back(m_trn);
        arm_res["GRAPH_WITH_REPLAY"].push_back(m_grp);
        arm_res["LINEAR_WITH_REPLAY"].push_back(m_lin);
    }

    bool all_finite = true;
    int total_idle_sw = 0;

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"schema\": \"so09_d1_integrated_world_v1\",\n";
    js << "  \"commit_sha\": \"" << commit_sha << "\",\n";
    js << "  \"used_clip\": " << (cwd.used_clip ? "true" : "false") << ",\n";
    js << "  \"clip_bin_sha256\": \"" << cwd.clip_bin_sha256 << "\",\n";
    js << "  \"world_json_sha256\": \"" << cwd.world_json_sha256 << "\",\n";
    js << "  \"roots\": [";
    for (size_t ri = 0; ri < cwd.pairs.size(); ++ri) js << cwd.pairs[ri].root << (ri + 1 < cwd.pairs.size() ? ", " : "");
    js << "],\n";
    js << "  \"resume_max_abs_diff\": " << resume_max_diff << ",\n";
    js << "  \"arms\": {\n";

    for (size_t ai = 0; ai < arm_names.size(); ++ai) {
        const auto& aname = arm_names[ai];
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
        js << "        \"learnable_visits_frac\": " << mean_of([](const D1Metrics& m){return m.learnable_visits_frac;}) << ",\n";
        js << "        \"noisy_tv_visits_frac\": " << mean_of([](const D1Metrics& m){return m.noisy_tv_visits_frac;}) << ",\n";
        js << "        \"rest_ticks\": " << mean_of([](const D1Metrics& m){return m.rest_ticks;}) << ",\n";
        js << "        \"a1c1_wslow_margin4\": " << mean_of([](const D1Metrics& m){return m.a1c1_wslow_margin4;}) << ",\n";
        js << "        \"a2c2_wslow_margin4\": " << mean_of([](const D1Metrics& m){return m.a2c2_wslow_margin4;}) << ",\n";
        js << "        \"decision_2way_acc\": " << mean_of([](const D1Metrics& m){return m.decision_2way_acc;}) << ",\n";
        js << "        \"decision_4way_acc\": " << mean_of([](const D1Metrics& m){return m.decision_4way_acc;}) << ",\n";
        js << "        \"rule_shift_margin4\": " << mean_of([](const D1Metrics& m){return m.rule_shift_margin4;}) << "\n";
        js << "      },\n";
        js << "      \"per_root\": [\n";
        for (size_t ri = 0; ri < vec.size(); ++ri) {
            const auto& m = vec[ri];
            js << "        {\"root\": " << cwd.pairs[ri].root
               << ", \"learn_frac\": " << m.learnable_visits_frac
               << ", \"tv_frac\": " << m.noisy_tv_visits_frac
               << ", \"rest_ticks\": " << m.rest_ticks
               << ", \"a1c1_wslow\": " << m.a1c1_wslow_margin4
               << ", \"a2c2_wslow\": " << m.a2c2_wslow_margin4
               << ", \"dec_2way\": " << m.decision_2way_acc
               << ", \"dec_4way\": " << m.decision_4way_acc
               << ", \"rule_shift\": " << m.rule_shift_margin4
               << ", \"is_finite_all\": " << (m.is_finite ? "true" : "false")
               << ", \"idle_sw_calls\": " << m.idle_sw_calls << "}"
               << (ri + 1 < vec.size() ? "," : "") << "\n";
        }
        js << "      ]\n";
        js << "    }" << (ai + 1 < arm_names.size() ? "," : "") << "\n";
    }
    js << "  },\n";
    js << "  \"is_finite_all\": " << (all_finite ? "true" : "false") << ",\n";
    js << "  \"idle_sw_calls\": " << total_idle_sw << "\n";
    js << "}\n";

    if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
    else std::cout << js.str();
    return 0;
}
