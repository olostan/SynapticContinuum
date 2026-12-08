// EXP-0012 SO-09 Substrate 1: DeltaModField (FluidField v2)
// Upgrades SO08_FluidField with:
//   1. Multiplicative slow-context trace gating (z_ctx, tau~30, FiLM/Hadamard)
//   2. Complementary W_fast (delta-rule error-corrective) + W_slow (consolidated)
//   3. Supercritical normalized multi-step settling (2hop_settled vs 2hop_1step)
//   4. Trace-seeded 2-step endogenous silent replay (A->B->C => W_slow A->C)
//   5. LP / epistemic-uncertainty sandbox initiative (4-action port)
//   6. Bit-exact binary disk checkpoint/resume (--test-resume 0.0 diff)
//   7. Full per_root JSON telemetry + --mode live_server IPC on common_world_v1.json
//
// Compile: g++ -O3 -std=c++17 -Wall -Wextra -pthread so09_delta_mod_field.cpp -o build/so09_delta_mod_field

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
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

namespace so09 {

constexpr int D_IN = 512;
constexpr int D_SUB = 128;
constexpr int K_REG = 12;
constexpr int K_POOL = 24;
constexpr int D_MOD = 4;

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
    R_HAZARD_FAM = 14,
    R_COUNT = 15
};

enum class AblationMode {
    INTACT = 0,
    NO_MULT_CTX = 1,
    NO_PROTO = 2,
    READOUT_ONLY_W = 3,
    READOUT_ONLY_ALL = 4,
    NO_IDLE = 5,
    ELAPSED_PASSIVE = 6,
    FREEZE_PLAST_SILENT = 7,
    SHUFFLED_SILENT_STATE = 8,
    FIXED_REPLAY = 9
};

static inline std::string ablation_name(AblationMode m) {
    switch (m) {
        case AblationMode::INTACT: return "intact";
        case AblationMode::NO_MULT_CTX: return "no_mult_ctx";
        case AblationMode::NO_PROTO: return "no_proto";
        case AblationMode::READOUT_ONLY_W: return "readout_only_w";
        case AblationMode::READOUT_ONLY_ALL: return "readout_only_all";
        case AblationMode::NO_IDLE: return "no_idle";
        case AblationMode::ELAPSED_PASSIVE: return "elapsed_passive";
        case AblationMode::FREEZE_PLAST_SILENT: return "freeze_plast_silent";
        case AblationMode::SHUFFLED_SILENT_STATE: return "shuffled_silent_state";
        case AblationMode::FIXED_REPLAY: return "fixed_replay";
    }
    return "intact";
}

static inline AblationMode parse_ablation(const std::string& s) {
    if (s == "intact") return AblationMode::INTACT;
    if (s == "no_mult_ctx") return AblationMode::NO_MULT_CTX;
    if (s == "no_proto") return AblationMode::NO_PROTO;
    if (s == "readout_only_w") return AblationMode::READOUT_ONLY_W;
    if (s == "readout_only_all") return AblationMode::READOUT_ONLY_ALL;
    if (s == "no_idle") return AblationMode::NO_IDLE;
    if (s == "elapsed_passive") return AblationMode::ELAPSED_PASSIVE;
    if (s == "freeze_plast_silent") return AblationMode::FREEZE_PLAST_SILENT;
    if (s == "shuffled_silent_state") return AblationMode::SHUFFLED_SILENT_STATE;
    if (s == "fixed_replay") return AblationMode::FIXED_REPLAY;
    throw std::runtime_error("Invalid --ablation: " + s);
}

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float norm_l2(const float* v, int d) {
    double s = 0.0;
    for (int i = 0; i < d; ++i) s += static_cast<double>(v[i]) * v[i];
    return static_cast<float>(std::sqrt(s));
}

static inline void l2_normalize(float* v, int d) {
    double s = 1e-12;
    for (int i = 0; i < d; ++i) s += static_cast<double>(v[i]) * v[i];
    float inv = static_cast<float>(1.0 / std::sqrt(s));
    for (int i = 0; i < d; ++i) v[i] *= inv;
}

static inline float dot_vec(const float* a, const float* b, int d) {
    double s = 0.0;
    for (int i = 0; i < d; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static inline float cos_vec(const float* a, const float* b, int d) {
    double ab = 0.0, aa = 1e-12, bb = 1e-12;
    for (int i = 0; i < d; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(ab / std::sqrt(aa * bb));
}

static bool is_finite_vec(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// ============================================================================
// Standalone SHA-256 (for fail-closed world_json_sha256 verification)
// ============================================================================

static std::string sha256_hex(const std::string& data) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
    uint32_t H[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    std::vector<uint8_t> msg(data.begin(), data.end());
    uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(0x80);
    while ((msg.size() % 64) != 56) msg.push_back(0x00);
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFF));

    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[off + 4 * i]) << 24) |
                   (static_cast<uint32_t>(msg[off + 4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(msg[off + 4 * i + 2]) << 8) |
                   static_cast<uint32_t>(msg[off + 4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    std::ostringstream os;
    for (int i = 0; i < 8; ++i) os << std::hex << std::setw(8) << std::setfill('0') << H[i];
    return os.str();
}

// ============================================================================
// Minimal Recursive-Descent JSON Parser
// ============================================================================

struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal& at(const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("Missing JSON key: " + k);
        return it->second;
    }
    bool has(const std::string& k) const { return obj.find(k) != obj.end(); }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : src_(s), pos_(0) {}
    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_val();
        skip_ws();
        return v;
    }
private:
    const std::string& src_;
    size_t pos_;
    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }
    char peek() const {
        if (pos_ >= src_.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return src_[pos_];
    }
    char get() { char c = peek(); ++pos_; return c; }
    JsonVal parse_val() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') { JsonVal v; v.type = JsonVal::J_STR; v.sval = parse_str(); return v; }
        if (c == 't' || c == 'f') {
            JsonVal v; v.type = JsonVal::J_BOOL;
            if (src_.compare(pos_, 4, "true") == 0) { v.bval = true; pos_ += 4; }
            else if (src_.compare(pos_, 5, "false") == 0) { v.bval = false; pos_ += 5; }
            else throw std::runtime_error("Invalid boolean in JSON");
            return v;
        }
        if (c == 'n') {
            if (src_.compare(pos_, 4, "null") == 0) { pos_ += 4; return JsonVal{}; }
            throw std::runtime_error("Invalid null in JSON");
        }
        return parse_num();
    }
    std::string parse_str() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (true) {
            char c = get();
            if (c == '"') break;
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else out.push_back(c);
        }
        return out;
    }
    JsonVal parse_num() {
        size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') ++pos_;
            else break;
        }
        JsonVal v; v.type = JsonVal::J_NUM;
        v.nval = std::strtod(src_.substr(start, pos_ - start).c_str(), nullptr);
        return v;
    }
    JsonVal parse_arr() {
        get();
        JsonVal v; v.type = JsonVal::J_ARR;
        skip_ws();
        if (peek() == ']') { get(); return v; }
        while (true) {
            v.arr.push_back(parse_val());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return v;
    }
    JsonVal parse_obj() {
        get();
        JsonVal v; v.type = JsonVal::J_OBJ;
        skip_ws();
        if (peek() == '}') { get(); return v; }
        while (true) {
            skip_ws();
            std::string key = parse_str();
            skip_ws();
            if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
            v.obj.emplace(std::move(key), parse_val());
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return v;
    }
};

// ============================================================================
// SO-09 Common Serialized World Structures
// ============================================================================

struct PairEvent { int r1 = 0, e1 = 0, r2 = 0, e2 = 0; };
struct CtxEvent { int rc = 0, ec = 0, rx = 0, ex = 0, rt = 0, et = 0; };
struct SandboxEpisode {
    int step_idx = 0, role_idx = 0, ex_idx = 0, ctx_role_idx = -1, target_role_idx = -1;
    bool is_hazard = false, is_familiar = false, is_quiet = false;
};

struct SerializedWorld {
    std::array<std::vector<float>, R_COUNT> protos;
    std::array<std::vector<std::vector<float>>, R_COUNT> exemplars;
    std::vector<PairEvent> acquire_base;
    std::vector<PairEvent> never_old_base;
    int silent_ticks = 60;
    std::vector<CtxEvent> acquire_ctx;
    std::vector<PairEvent> shift_b1_new;
    std::vector<PairEvent> no_shift_b1_old;
    std::vector<PairEvent> acquire_hazard;
    int quiet_ticks = 40;
    std::vector<SandboxEpisode> sandbox_episodes;

    const float* proto(int r) const { return protos[r].data(); }
    const float* ex(int r, int e) const { return exemplars[r][e].data(); }
};

struct RootWorldPair {
    int root = 0;
    float max_w1_w2_cos = 0.0f;
    SerializedWorld w1;
    SerializedWorld w2;
};

struct CommonWorldBundle {
    std::string clip_bin_sha256;
    std::string world_json_sha256;
    bool used_clip = false;
    std::vector<int> roots;
    std::vector<RootWorldPair> worlds;
};

static SerializedWorld parse_serialized_world(const JsonVal& jw) {
    SerializedWorld w;
    const auto& jp = jw.at("protos");
    if (jp.arr.size() != R_COUNT) throw std::runtime_error("Invalid protos count (expected 15)");
    for (int r = 0; r < R_COUNT; ++r) {
        if (jp.arr[r].arr.size() != D_IN) throw std::runtime_error("Invalid proto dim");
        w.protos[r].resize(D_IN);
        for (int d = 0; d < D_IN; ++d) w.protos[r][d] = static_cast<float>(jp.arr[r].arr[d].nval);
    }
    const auto& je = jw.at("exemplars");
    if (je.arr.size() != R_COUNT) throw std::runtime_error("Invalid exemplars count");
    for (int r = 0; r < R_COUNT; ++r) {
        for (const auto& ev : je.arr[r].arr) {
            if (ev.arr.size() != D_IN) throw std::runtime_error("Invalid exemplar dim");
            std::vector<float> vec(D_IN);
            for (int d = 0; d < D_IN; ++d) vec[d] = static_cast<float>(ev.arr[d].nval);
            w.exemplars[r].push_back(std::move(vec));
        }
    }
    const auto& js = jw.at("schedule");
    auto parse_pairs = [](const JsonVal& arr) {
        std::vector<PairEvent> out;
        out.reserve(arr.arr.size());
        for (const auto& item : arr.arr) {
            out.push_back({
                static_cast<int>(item.arr[0].nval), static_cast<int>(item.arr[1].nval),
                static_cast<int>(item.arr[2].nval), static_cast<int>(item.arr[3].nval),
            });
        }
        return out;
    };
    w.acquire_base = parse_pairs(js.at("acquire_base"));
    w.never_old_base = parse_pairs(js.at("never_old_base"));
    w.silent_ticks = static_cast<int>(js.at("silent_ticks").nval);
    for (const auto& item : js.at("acquire_ctx").arr) {
        w.acquire_ctx.push_back({
            static_cast<int>(item.arr[0].nval), static_cast<int>(item.arr[1].nval),
            static_cast<int>(item.arr[2].nval), static_cast<int>(item.arr[3].nval),
            static_cast<int>(item.arr[4].nval), static_cast<int>(item.arr[5].nval),
        });
    }
    w.shift_b1_new = parse_pairs(js.at("shift_b1_new"));
    w.no_shift_b1_old = parse_pairs(js.at("no_shift_b1_old"));
    if (js.has("acquire_hazard")) w.acquire_hazard = parse_pairs(js.at("acquire_hazard"));
    w.quiet_ticks = static_cast<int>(js.at("quiet_ticks").nval);
    if (js.has("sandbox_episodes")) {
        for (const auto& item : js.at("sandbox_episodes").arr) {
            w.sandbox_episodes.push_back({
                static_cast<int>(item.arr[0].nval),
                static_cast<int>(item.arr[1].nval),
                static_cast<int>(item.arr[2].nval),
                static_cast<int>(item.arr[3].nval),
                static_cast<int>(item.arr[4].nval),
                static_cast<int>(item.arr[5].nval) != 0,
                static_cast<int>(item.arr[6].nval) != 0,
                static_cast<int>(item.arr[7].nval) != 0,
            });
        }
    }
    return w;
}

static CommonWorldBundle load_common_world_fail_closed(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("FATAL: Cannot open world JSON: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string raw = oss.str();
    std::string wsha = sha256_hex(raw);

    JsonParser parser(raw);
    JsonVal root_val = parser.parse();

    CommonWorldBundle b;
    b.world_json_sha256 = wsha;
    b.used_clip = root_val.at("used_clip").bval;
    b.clip_bin_sha256 = root_val.at("clip_bin_sha256").sval;
    if (!b.used_clip || b.clip_bin_sha256.size() != 64) {
        throw std::runtime_error("FATAL: World JSON must have used_clip=true and 64-hex clip_bin_sha256");
    }
    if (static_cast<int>(root_val.at("dim").nval) != D_IN) {
        throw std::runtime_error("FATAL: World JSON dim != 512");
    }
    for (const auto& r : root_val.at("roots").arr) b.roots.push_back(static_cast<int>(r.nval));
    for (const auto& jw : root_val.at("worlds").arr) {
        RootWorldPair rp;
        rp.root = static_cast<int>(jw.at("root").nval);
        rp.max_w1_w2_cos = static_cast<float>(jw.at("max_world1_world2_cosine").nval);
        if (rp.max_w1_w2_cos > 0.30f) {
            throw std::runtime_error("FATAL: max_world1_world2_cosine > 0.30 in world JSON");
        }
        rp.w1 = parse_serialized_world(jw.at("W1"));
        rp.w2 = parse_serialized_world(jw.at("W2"));
        b.worlds.push_back(std::move(rp));
    }
    if (b.worlds.empty()) throw std::runtime_error("FATAL: No worlds in world JSON");
    return b;
}

// ============================================================================
// DeltaModField (FluidField v2) Parameters & Substrate
// ============================================================================

struct DeltaModTheta {
    float alpha_a = 0.55f;
    float alpha_z = 0.22f;
    float alpha_ctx = 0.025f;
    float alpha_ctx_sens = 0.08f;
    float beta_ctx = 2.00f;
    float gamma_ctx_add = 0.0f;
    float alpha_c = 0.22f;
    float sigma_c = 0.45f;
    float gamma_rec = 1.60f;
    float gamma_proto = 0.15f;
    float eta_rec = 0.0f;
    float eta_u = 0.10f;
    float eta_fast = 0.16f;
    float decay_fast = 0.0002f;
    float eta_slow = 0.08f;
    float decay_slow = 0.0f;
    float eta_replay = 0.35f;
    float settle_alpha = 0.85f;
    float w_rec_gain = 1.15f;
    float alpha_m = 0.18f;
    float lp_alpha = 0.15f;
    float alert_thresh = 0.75f;
    float nov_thresh = 0.45f;
    float lp_thresh = 0.01f;

    void clamp() {
        alpha_a = clampf(alpha_a, 0.05f, 0.90f);
        alpha_z = clampf(alpha_z, 0.01f, 0.35f);
        alpha_ctx = clampf(alpha_ctx, 0.005f, 0.15f);
        alpha_ctx_sens = clampf(alpha_ctx_sens, 0.02f, 0.50f);
        beta_ctx = clampf(beta_ctx, 0.00f, 6.00f);
        alpha_c = clampf(alpha_c, 0.005f, 0.40f);
        sigma_c = clampf(sigma_c, 0.15f, 2.00f);
        gamma_rec = clampf(gamma_rec, 0.10f, 4.00f);
        gamma_proto = clampf(gamma_proto, 0.00f, 3.00f);
        eta_rec = clampf(eta_rec, 0.00f, 0.25f);
        eta_u = clampf(eta_u, 0.00f, 0.40f);
        eta_fast = clampf(eta_fast, 0.00f, 0.80f);
        decay_fast = clampf(decay_fast, 0.00f, 0.10f);
        eta_slow = clampf(eta_slow, 0.00f, 0.30f);
        decay_slow = clampf(decay_slow, 0.00f, 0.02f);
        eta_replay = clampf(eta_replay, 0.00f, 0.60f);
        settle_alpha = clampf(settle_alpha, 0.10f, 1.00f);
        w_rec_gain = clampf(w_rec_gain, 0.20f, 3.00f);
        alpha_m = clampf(alpha_m, 0.02f, 0.50f);
        lp_alpha = clampf(lp_alpha, 0.02f, 0.50f);
        alert_thresh = clampf(alert_thresh, 0.05f, 1.50f);
        nov_thresh = clampf(nov_thresh, 0.05f, 0.95f);
        lp_thresh = clampf(lp_thresh, -0.10f, 0.30f);
    }

    bool load_json_file(const std::string& path) {
        if (path.empty()) return true;
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string c = ss.str();
        auto pk = [&](const char* key, float& out) {
            std::string pat = std::string("\"") + key + "\"";
            size_t pos = c.find(pat);
            if (pos == std::string::npos) return;
            size_t col = c.find(':', pos + pat.size());
            if (col == std::string::npos) return;
            size_t st = c.find_first_of("-0123456789.", col + 1);
            if (st == std::string::npos) return;
            out = std::stof(c.substr(st));
        };
        pk("alpha_a", alpha_a); pk("alpha_z", alpha_z);
        pk("alpha_ctx", alpha_ctx); pk("alpha_ctx_sens", alpha_ctx_sens);
        pk("beta_ctx", beta_ctx); pk("alpha_c", alpha_c); pk("sigma_c", sigma_c);
        pk("gamma_rec", gamma_rec); pk("gamma_proto", gamma_proto);
        pk("eta_rec", eta_rec); pk("eta_u", eta_u);
        pk("eta_fast", eta_fast); pk("decay_fast", decay_fast);
        pk("eta_slow", eta_slow); pk("decay_slow", decay_slow);
        pk("eta_replay", eta_replay); pk("settle_alpha", settle_alpha);
        pk("w_rec_gain", w_rec_gain); pk("alpha_m", alpha_m);
        pk("lp_alpha", lp_alpha); pk("alert_thresh", alert_thresh);
        pk("nov_thresh", nov_thresh); pk("lp_thresh", lp_thresh);
        clamp();
        return true;
    }
};

struct DeltaModField {
    int N = 256;
    DeltaModTheta theta;
    AblationMode arm = AblationMode::INTACT;
    uint64_t seed = 19501;
    int tick = 0;
    int idle_sw_calls = 0;

    std::vector<float> P_proj;     // D_SUB * D_IN
    std::vector<float> R;          // N * D_SUB
    std::vector<float> U;          // N * K_REG
    std::vector<float> C_proto;    // K_REG * D_IN
    std::vector<float> proto_sim;  // K_REG
    std::vector<float> proto_sim_raw; // K_REG

    std::vector<float> a;          // N (current activity)
    std::vector<float> a_bound;    // N (context-bound activity)
    std::vector<float> a_1step;    // N (1-step recurrent readout)
    std::vector<float> z_trace;    // N (presynaptic sequence trace)
    std::vector<float> z_ctx;      // N (slow multiplicative context trace)
    std::vector<float> e_rec;      // N (local prediction error)

    std::vector<float> W_fast;     // N * N
    std::vector<float> W_slow;     // N * N
    std::vector<float> z_pool;     // K_REG * N (regional trace pool for endogenous replay)
    std::vector<float> pool_age;   // K_REG

    std::vector<float> m_reg;      // K_REG * D_MOD
    std::array<float, K_REG> reg_act{}, reg_pe{}, reg_pe_prev{}, reg_lp{}, reg_nov{};
    float fast_slow_disc = 0.0f;
    float pred_norm_ema = 0.0f;
    float mean_pe_ema = 0.0f;
    float mean_lp_ema = 0.0f;
    float mean_nov_ema = 0.0f;
    float hab_state = 0.0f;

    std::vector<float> x_sub_buf, sens_buf, z_cue_buf, pred_buf, h0_buf, h1_buf, h2_buf;

    void init(int n_units, const DeltaModTheta& th, AblationMode arm_mode, uint64_t root_seed) {
        N = n_units;
        theta = th;
        theta.clamp();
        arm = arm_mode;
        if (arm == AblationMode::NO_MULT_CTX) theta.beta_ctx = 0.0f;
        if (arm == AblationMode::READOUT_ONLY_W) {
            theta.eta_fast = 0.0f;
            theta.eta_slow = 0.0f;
            theta.eta_replay = 0.0f;
        }
        if (arm == AblationMode::READOUT_ONLY_ALL) {
            theta.eta_fast = 0.0f;
            theta.eta_slow = 0.0f;
            theta.eta_replay = 0.0f;
            theta.eta_rec = 0.0f;
            theta.eta_u = 0.0f;
        }
        seed = root_seed;
        tick = 0;
        idle_sw_calls = 0;

        std::mt19937_64 rng(seed ^ 0xD317A009ULL);
        std::normal_distribution<float> n01(0.0f, 1.0f);

        P_proj.resize(D_SUB * D_IN);
        for (int r = 0; r < D_SUB; ++r) {
            for (int c = 0; c < D_IN; ++c) P_proj[r * D_IN + c] = n01(rng);
            for (int prev = 0; prev < r; ++prev) {
                float d = dot_vec(&P_proj[r * D_IN], &P_proj[prev * D_IN], D_IN);
                for (int c = 0; c < D_IN; ++c) P_proj[r * D_IN + c] -= d * P_proj[prev * D_IN + c];
            }
            l2_normalize(&P_proj[r * D_IN], D_IN);
        }

        R.resize(N * D_SUB);
        for (int d = 0; d < D_SUB; ++d) {
            for (int i = 0; i < N; ++i) R[i * D_SUB + d] = n01(rng);
            for (int prev = 0; prev < d; ++prev) {
                double dot = 0.0;
                for (int i = 0; i < N; ++i) dot += static_cast<double>(R[i * D_SUB + d]) * R[i * D_SUB + prev];
                float fdot = static_cast<float>(dot);
                for (int i = 0; i < N; ++i) R[i * D_SUB + d] -= fdot * R[i * D_SUB + prev];
            }
            double s = 1e-12;
            for (int i = 0; i < N; ++i) s += static_cast<double>(R[i * D_SUB + d]) * R[i * D_SUB + d];
            float inv = static_cast<float>(1.0 / std::sqrt(s));
            for (int i = 0; i < N; ++i) R[i * D_SUB + d] *= inv;
        }

        U.assign(N * K_REG, 0.0f);
        for (int i = 0; i < N; ++i) {
            int r0 = i % K_REG;
            int r1 = (i + 1) % K_REG;
            U[i * K_REG + r0] = 0.65f;
            U[i * K_REG + r1] = 0.35f;
        }

        C_proto.resize(K_REG * D_IN);
        for (int r = 0; r < K_REG; ++r) {
            for (int d = 0; d < D_IN; ++d) C_proto[r * D_IN + d] = n01(rng);
            l2_normalize(&C_proto[r * D_IN], D_IN);
        }
        proto_sim.assign(K_REG, 1.0f / K_REG);
        proto_sim_raw.assign(K_REG, 0.0f);

        a.assign(N, 0.0f);
        a_bound.assign(N, 0.0f);
        a_1step.assign(N, 0.0f);
        z_trace.assign(N, 0.0f);
        z_ctx.assign(N, 0.0f);
        e_rec.assign(N, 0.0f);

        W_fast.assign(static_cast<size_t>(N) * N, 0.0f);
        W_slow.assign(static_cast<size_t>(N) * N, 0.0f);
        z_pool.assign(static_cast<size_t>(K_POOL) * N, 0.0f);
        pool_age.assign(K_POOL, 0.0f);

        m_reg.assign(K_REG * D_MOD, 0.0f);
        reg_act.fill(0.0f); reg_pe.fill(0.0f); reg_pe_prev.fill(0.0f);
        reg_lp.fill(0.0f); reg_nov.fill(0.0f);
        fast_slow_disc = 0.0f;
        pred_norm_ema = 0.0f;
        mean_pe_ema = 0.0f;
        mean_lp_ema = 0.0f;
        mean_nov_ema = 0.0f;
        hab_state = 0.0f;

        x_sub_buf.assign(D_SUB, 0.0f);
        sens_buf.assign(N, 0.0f);
        z_cue_buf.assign(N, 0.0f);
        pred_buf.assign(N, 0.0f);
        h0_buf.assign(N, 0.0f);
        h1_buf.assign(N, 0.0f);
        h2_buf.assign(N, 0.0f);
    }

    bool is_finite_all() const {
        return is_finite_vec(P_proj) && is_finite_vec(R) && is_finite_vec(U) &&
               is_finite_vec(C_proto) && is_finite_vec(a) && is_finite_vec(a_bound) &&
               is_finite_vec(a_1step) && is_finite_vec(z_trace) && is_finite_vec(z_ctx) &&
               is_finite_vec(e_rec) && is_finite_vec(W_fast) && is_finite_vec(W_slow) &&
               is_finite_vec(z_pool) && is_finite_vec(m_reg) &&
               std::isfinite(fast_slow_disc) && std::isfinite(mean_pe_ema) &&
               std::isfinite(mean_lp_ema) && std::isfinite(mean_nov_ema);
    }

    void decode_vec(const std::vector<float>& act, std::vector<float>& out) const {
        out.assign(D_IN, 0.0f);
        std::array<float, D_SUB> sub{};
        for (int i = 0; i < N; ++i) {
            float ai = act[i];
            if (std::abs(ai) < 1e-6f) continue;
            const float* ri = &R[i * D_SUB];
            for (int d = 0; d < D_SUB; ++d) sub[d] += ai * ri[d];
        }
        for (int d = 0; d < D_SUB; ++d) {
            float sd = sub[d];
            if (std::abs(sd) < 1e-7f) continue;
            const float* pd = &P_proj[d * D_IN];
            for (int j = 0; j < D_IN; ++j) out[j] += sd * pd[j];
        }
        l2_normalize(out.data(), D_IN);
    }

    void decode_x_hat(std::vector<float>& out) const { decode_vec(a, out); }
    void decode_1step(std::vector<float>& out) const { decode_vec(a_1step, out); }

    // 1-step recurrent matvec: out = (W_fast + W_slow) * in, L2-normalized if non-zero
    void recurrent_step(const std::vector<float>& in, std::vector<float>& out) const {
        out.assign(N, 0.0f);
        for (int i = 0; i < N; ++i) {
            const float* wf = &W_fast[static_cast<size_t>(i) * N];
            const float* ws = &W_slow[static_cast<size_t>(i) * N];
            double s = 0.0;
            for (int j = 0; j < N; ++j) {
                if (std::abs(in[j]) > 1e-6f) s += static_cast<double>(wf[j] + ws[j]) * in[j];
            }
            out[i] = static_cast<float>(s);
        }
        float nrm = norm_l2(out.data(), N);
        if (nrm > 1e-6f) {
            float inv = 1.0f / nrm;
            for (int i = 0; i < N; ++i) out[i] *= inv;
        }
    }

    void step(const float* x_in, bool sensory_active, bool freeze_plasticity = false, bool quiet_check = false) {
        ++tick;
        const float eps = 1e-6f;

        auto record_sw = [&]() {
            if (quiet_check) ++idle_sw_calls;
        };

        if (sensory_active && x_in != nullptr) {
            // Project to D_SUB
            for (int d = 0; d < D_SUB; ++d) x_sub_buf[d] = dot_vec(&P_proj[d * D_IN], x_in, D_IN);
            l2_normalize(x_sub_buf.data(), D_SUB);

            // Radial prototype similarity
            float inv_2s2 = 1.0f / (2.0f * theta.sigma_c * theta.sigma_c + eps);
            std::array<float, K_REG> logits{};
            float max_logit = -1e9f;
            for (int r = 0; r < K_REG; ++r) {
                const float* cr = &C_proto[r * D_IN];
                double d2 = 0.0;
                for (int j = 0; j < D_IN; ++j) {
                    float diff = x_in[j] - cr[j];
                    d2 += static_cast<double>(diff) * diff;
                }
                float df = static_cast<float>(d2);
                proto_sim_raw[r] = std::exp(-df * inv_2s2);
                logits[r] = -df * inv_2s2;
                if (logits[r] > max_logit) max_logit = logits[r];
            }
            float sim_sum = eps;
            for (int r = 0; r < K_REG; ++r) {
                proto_sim[r] = std::exp(logits[r] - max_logit);
                sim_sum += proto_sim[r];
            }
            for (int r = 0; r < K_REG; ++r) proto_sim[r] /= sim_sum;

            // Compute raw sensory drive + soft-WTA
            for (int i = 0; i < N; ++i) {
                float s = theta.gamma_rec * dot_vec(&R[i * D_SUB], x_sub_buf.data(), D_SUB);
                if (arm != AblationMode::NO_PROTO) {
                    float p_drive = 0.0f;
                    for (int r = 0; r < K_REG; ++r) p_drive += U[i * K_REG + r] * (proto_sim[r] - 1.0f / K_REG);
                    s += theta.gamma_proto * p_drive;
                }
                sens_buf[i] = s;
            }
            // Signed distributed sensory code (preserves orthogonality)
            l2_normalize(sens_buf.data(), N);

            // Residual multiplicative Hadamard context binding: a_bound = norm(sens + beta_ctx * norm(sens * z_ctx))
            float zc_norm = norm_l2(z_ctx.data(), N);
            if (arm != AblationMode::NO_MULT_CTX && zc_norm > 1e-5f) {
                std::vector<float> had(N, 0.0f);
                for (int i = 0; i < N; ++i) had[i] = sens_buf[i] * (z_ctx[i] / zc_norm);
                float h_norm = norm_l2(had.data(), N);
                if (h_norm > 1e-6f) {
                    float inv_h = 1.0f / h_norm;
                    for (int i = 0; i < N; ++i) a_bound[i] = sens_buf[i] + theta.beta_ctx * (had[i] * inv_h);
                } else {
                    a_bound = sens_buf;
                }
            } else {
                a_bound = sens_buf;
            }
            l2_normalize(a_bound.data(), N);

            // Presynaptic cue trace (orthogonalized against current a_bound)
            float proj_ab = dot_vec(z_trace.data(), a_bound.data(), N);
            for (int i = 0; i < N; ++i) {
                z_cue_buf[i] = z_trace[i] - proj_ab * a_bound[i];
            }
            float cue_norm = norm_l2(z_cue_buf.data(), N);

            // Recurrent prediction from z_cue_buf (and direct 1-step from a_bound for fast_slow/pred_norm)
            double fs_sq = 0.0, e_sq = 0.0, p_sq = 0.0;
            for (int i = 0; i < N; ++i) {
                const float* wf = &W_fast[static_cast<size_t>(i) * N];
                const float* ws = &W_slow[static_cast<size_t>(i) * N];
                double pf_a = 0.0, ps_a = 0.0;
                for (int j = 0; j < N; ++j) {
                    float aj = a_bound[j];
                    if (std::abs(aj) > 1e-6f) {
                        pf_a += static_cast<double>(wf[j]) * aj;
                        ps_a += static_cast<double>(ws[j]) * aj;
                    }
                }
                fs_sq += pf_a * pf_a;
                p_sq += (pf_a + ps_a) * (pf_a + ps_a);
            }
            if (cue_norm > 0.05f) {
                float inv_c = 1.0f / cue_norm;
                for (int i = 0; i < N; ++i) z_cue_buf[i] *= inv_c;
                for (int i = 0; i < N; ++i) {
                    const float* wf = &W_fast[static_cast<size_t>(i) * N];
                    const float* ws = &W_slow[static_cast<size_t>(i) * N];
                    double pf = 0.0, ps = 0.0;
                    for (int j = 0; j < N; ++j) {
                        float zj = z_cue_buf[j];
                        if (std::abs(zj) > 1e-6f) {
                            pf += static_cast<double>(wf[j]) * zj;
                            ps += static_cast<double>(ws[j]) * zj;
                        }
                    }
                    pred_buf[i] = static_cast<float>(pf + ps);
                    e_rec[i] = a_bound[i] - pred_buf[i];
                    e_sq += static_cast<double>(e_rec[i]) * e_rec[i];
                }
            } else {
                std::fill(pred_buf.begin(), pred_buf.end(), 0.0f);
                std::fill(e_rec.begin(), e_rec.end(), 0.0f);
            }
            float e_l2 = static_cast<float>(std::sqrt(e_sq));
            float fs_l2 = static_cast<float>(std::sqrt(fs_sq));
            float pred_l2 = static_cast<float>(std::sqrt(p_sq));
            fast_slow_disc = 0.70f * fast_slow_disc + 0.30f * fs_l2;
            pred_norm_ema = 0.70f * pred_norm_ema + 0.30f * pred_l2;

            // Update active state a (tracks a_bound during sensory input)
            for (int i = 0; i < N; ++i) {
                a[i] = (1.0f - theta.alpha_a) * a[i] + theta.alpha_a * a_bound[i];
            }
            l2_normalize(a.data(), N);

            // Update regional metrics
            std::array<float, K_REG> u_sum{};
            reg_act.fill(0.0f); reg_pe.fill(0.0f);
            for (int i = 0; i < N; ++i) {
                for (int r = 0; r < K_REG; ++r) {
                    float u = U[i * K_REG + r];
                    if (u > 0.0f) {
                        u_sum[r] += u;
                        reg_act[r] += u * a[i];
                        reg_pe[r] += u * std::abs(e_rec[i]);
                    }
                }
            }
            float m_lp = 0.0f, m_nov = 0.0f;
            for (int r = 0; r < K_REG; ++r) {
                float denom = u_sum[r] + eps;
                reg_act[r] /= denom;
                reg_pe[r] /= denom;
                float dpe = reg_pe_prev[r] - reg_pe[r];
                reg_lp[r] = (1.0f - theta.lp_alpha) * reg_lp[r] + theta.lp_alpha * dpe;
                reg_pe_prev[r] = reg_pe[r];
                reg_nov[r] = 0.80f * reg_nov[r] + 0.20f * (1.0f - proto_sim_raw[r]);
                m_lp += reg_lp[r]; m_nov += reg_nov[r];
            }
            mean_pe_ema = 0.75f * mean_pe_ema + 0.25f * e_l2;
            mean_lp_ema = 0.80f * mean_lp_ema + 0.20f * (m_lp / K_REG);
            mean_nov_ema = 0.80f * mean_nov_ema + 0.20f * (m_nov / K_REG);

            // Plasticity updates (unless frozen)
            if (!freeze_plasticity) {
                // Prototypes
                if (arm != AblationMode::NO_PROTO) {
                    record_sw();
                    int r_top[2] = {0, 1};
                    if (proto_sim[1] > proto_sim[0]) std::swap(r_top[0], r_top[1]);
                    for (int r = 2; r < K_REG; ++r) {
                        if (proto_sim[r] > proto_sim[r_top[0]]) { r_top[1] = r_top[0]; r_top[0] = r; }
                        else if (proto_sim[r] > proto_sim[r_top[1]]) { r_top[1] = r; }
                    }
                    for (int idx = 0; idx < 2; ++idx) {
                        int r = r_top[idx];
                        float rate = theta.alpha_c * proto_sim[r];
                        float* cr = &C_proto[r * D_IN];
                        for (int j = 0; j < D_IN; ++j) cr[j] = (1.0f - rate) * cr[j] + rate * x_in[j];
                        l2_normalize(cr, D_IN);
                    }
                }

                // Receptive projection R
                if (theta.eta_rec > 0.0f) {
                    record_sw();
                    for (int i = 0; i < N; ++i) {
                        if (sens_buf[i] < 0.02f) continue;
                        float* ri = &R[i * D_SUB];
                        float proj = dot_vec(ri, x_sub_buf.data(), D_SUB);
                        for (int d = 0; d < D_SUB; ++d) {
                            ri[d] += theta.eta_rec * sens_buf[i] * (x_sub_buf[d] - proj * ri[d]);
                        }
                        l2_normalize(ri, D_SUB);
                    }
                }

                // Complementary W_fast + W_slow delta-rule update
                if ((theta.eta_fast > 0.0f || theta.eta_slow > 0.0f) && cue_norm > 0.05f) {
                    record_sw();
                    for (int i = 0; i < N; ++i) {
                        float ei = e_rec[i];
                        float* wf = &W_fast[static_cast<size_t>(i) * N];
                        float* ws = &W_slow[static_cast<size_t>(i) * N];
                        for (int j = 0; j < N; ++j) {
                            float zj = z_cue_buf[j];
                            if (std::abs(zj) > 1e-6f) {
                                wf[j] = clampf((1.0f - theta.decay_fast) * wf[j] + theta.eta_fast * ei * zj, -1.5f, 1.5f);
                                ws[j] = clampf((1.0f - theta.decay_slow) * ws[j] + theta.eta_slow * ei * zj, -1.5f, 1.5f);
                            } else {
                                wf[j] *= (1.0f - theta.decay_fast);
                                ws[j] *= (1.0f - theta.decay_slow);
                            }
                        }
                    }
                }

                // Store active trace into similarity-matched or oldest replay pool slot
                int best_s = -1;
                float best_cos = 0.85f;
                int oldest_s = 0;
                for (int s = 0; s < K_POOL; ++s) {
                    if (pool_age[s] < pool_age[oldest_s]) oldest_s = s;
                    if (pool_age[s] > 0.0f) {
                        float cs = cos_vec(&z_pool[static_cast<size_t>(s) * N], a_bound.data(), N);
                        if (cs > best_cos) { best_cos = cs; best_s = s; }
                    }
                }
                int target_s = (best_s >= 0) ? best_s : oldest_s;
                float* zp = &z_pool[static_cast<size_t>(target_s) * N];
                std::copy(a_bound.begin(), a_bound.end(), zp);
                pool_age[target_s] = static_cast<float>(tick);
            }

            // Update slow traces AFTER prediction/learning
            for (int i = 0; i < N; ++i) {
                z_trace[i] = (1.0f - theta.alpha_z) * z_trace[i] + theta.alpha_z * a_bound[i];
                z_ctx[i] = (1.0f - theta.alpha_ctx_sens) * z_ctx[i] + theta.alpha_ctx_sens * sens_buf[i];
            }
        } else {
            // Silent / settle step (!sensory_active): rapid trace reset across episode gaps
            for (int i = 0; i < N; ++i) {
                z_trace[i] *= 0.15f;
                z_ctx[i] *= 0.40f;
            }
            // Recurrent settling on a
            recurrent_step(a, h1_buf);
            a_1step = h1_buf;
            for (int i = 0; i < N; ++i) {
                a[i] = (1.0f - theta.settle_alpha) * a[i] + theta.settle_alpha * h1_buf[i];
            }
            float nrm = norm_l2(a.data(), N);
            if (nrm > 1e-6f) {
                float inv = 1.0f / nrm;
                for (int i = 0; i < N; ++i) a[i] *= inv;
            }

            // Endogenous silent replay consolidation (A->B->C => W_slow A->C)
            bool do_replay = !freeze_plasticity &&
                             (arm != AblationMode::NO_IDLE) &&
                             (arm != AblationMode::ELAPSED_PASSIVE) &&
                             (arm != AblationMode::READOUT_ONLY_W) &&
                             (arm != AblationMode::READOUT_ONLY_ALL);
            if (do_replay && theta.eta_replay > 0.0f) {
                int r = tick % K_POOL;
                if (pool_age[r] > 0.0f) {
                    const float* zp = &z_pool[static_cast<size_t>(r) * N];
                    std::copy(zp, zp + N, h0_buf.begin());

                    if (arm == AblationMode::SHUFFLED_SILENT_STATE) {
                        std::mt19937_64 shuf_rng(seed ^ static_cast<uint64_t>(tick) ^ 0x9E3779B97F4A7C15ULL);
                        std::shuffle(h0_buf.begin(), h0_buf.end(), shuf_rng);
                    } else if (arm == AblationMode::FIXED_REPLAY) {
                        for (int i = 0; i < N; ++i) {
                            h0_buf[i] = std::max(0.0f, std::sin(0.29f * tick + 0.67f * i));
                        }
                        l2_normalize(h0_buf.data(), N);
                    }

                    if (arm == AblationMode::FIXED_REPLAY) {
                        for (int i = 0; i < N; ++i) {
                            h2_buf[i] = std::max(0.0f, std::cos(0.31f * tick + 0.53f * i));
                        }
                        l2_normalize(h2_buf.data(), N);
                    } else {
                        // 2-step attractor chaining through (W_fast + W_slow)
                        recurrent_step(h0_buf, h1_buf);
                        recurrent_step(h1_buf, h2_buf);
                    }

                    float h1_n = norm_l2(h1_buf.data(), N);
                    float h2_n = norm_l2(h2_buf.data(), N);
                    if (h1_n > 0.1f && h2_n > 0.1f && arm != AblationMode::FREEZE_PLAST_SILENT) {
                        record_sw();
                        // Transitive delta-rule into W_slow: bridge h0 -> h2
                        for (int i = 0; i < N; ++i) {
                            float* ws = &W_slow[static_cast<size_t>(i) * N];
                            double pred_s = 0.0;
                            for (int j = 0; j < N; ++j) {
                                if (std::abs(h0_buf[j]) > 1e-6f) pred_s += static_cast<double>(ws[j]) * h0_buf[j];
                            }
                            float err_s = h2_buf[i] - static_cast<float>(pred_s);
                            for (int j = 0; j < N; ++j) {
                                float hj = h0_buf[j];
                                if (std::abs(hj) > 1e-6f) {
                                    ws[j] = clampf(ws[j] + theta.eta_replay * err_s * hj, -1.5f, 1.5f);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4-action sandbox policy: 0=REST_ABSTAIN, 1=INSPECT, 2=QUERY_PREDICT, 3=EXPRESS_ALERT
    int select_sandbox_action(bool pure_pe_no_lp = false) const {
        if ((pred_norm_ema > theta.alert_thresh && mean_nov_ema < theta.nov_thresh) ||
            fast_slow_disc > theta.alert_thresh) {
            return 3; // EXPRESS_ALERT (familiar predicted consequence or fast-vs-slow conflict)
        }
        if (!pure_pe_no_lp && mean_lp_ema > theta.lp_thresh && mean_nov_ema > theta.nov_thresh * 0.5f) {
            return 2; // QUERY_PREDICT
        }
        if (mean_nov_ema > theta.nov_thresh && hab_state < 0.7f) {
            return 1; // INSPECT
        }
        return 0; // REST_ABSTAIN
    }

    void extract_features_64(std::vector<float>& feat) const {
        feat.assign(64, 0.0f);
        for (int r = 0; r < K_REG; ++r) {
            feat[r] = reg_act[r];
            feat[12 + r] = reg_pe[r];
            feat[24 + r] = reg_lp[r];
            feat[36 + r] = reg_nov[r];
        }
        feat[48] = fast_slow_disc;
        feat[49] = mean_pe_ema;
        feat[50] = mean_lp_ema;
        feat[51] = mean_nov_ema;
        for (int d = 0; d < 12; ++d) feat[52 + d] = a[d % N];
    }

    // Bit-exact binary checkpoint save/load
    bool save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;
        const uint32_t magic = 0x534F3039u;
        auto wr = [&](const void* p, size_t sz) { ofs.write(reinterpret_cast<const char*>(p), sz); };
        auto wr_vec = [&](const std::vector<float>& v) {
            uint64_t n = v.size();
            wr(&n, sizeof(n));
            if (n > 0) wr(v.data(), n * sizeof(float));
        };
        wr(&magic, sizeof(magic));
        wr(&N, sizeof(N));
        wr(&theta, sizeof(theta));
        int arm_i = static_cast<int>(arm);
        wr(&arm_i, sizeof(arm_i));
        wr(&seed, sizeof(seed));
        wr(&tick, sizeof(tick));
        wr(&idle_sw_calls, sizeof(idle_sw_calls));
        wr_vec(P_proj); wr_vec(R); wr_vec(U); wr_vec(C_proto);
        wr_vec(proto_sim); wr_vec(proto_sim_raw);
        wr_vec(a); wr_vec(a_bound); wr_vec(a_1step);
        wr_vec(z_trace); wr_vec(z_ctx); wr_vec(e_rec);
        wr_vec(W_fast); wr_vec(W_slow); wr_vec(z_pool); wr_vec(pool_age);
        wr_vec(m_reg);
        wr(reg_act.data(), sizeof(reg_act));
        wr(reg_pe.data(), sizeof(reg_pe));
        wr(reg_pe_prev.data(), sizeof(reg_pe_prev));
        wr(reg_lp.data(), sizeof(reg_lp));
        wr(reg_nov.data(), sizeof(reg_nov));
        wr(&fast_slow_disc, sizeof(fast_slow_disc));
        wr(&mean_pe_ema, sizeof(mean_pe_ema));
        wr(&mean_lp_ema, sizeof(mean_lp_ema));
        wr(&mean_nov_ema, sizeof(mean_nov_ema));
        wr(&hab_state, sizeof(hab_state));
        return static_cast<bool>(ofs);
    }

    bool load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        uint32_t magic = 0;
        auto rd = [&](void* p, size_t sz) { ifs.read(reinterpret_cast<char*>(p), sz); };
        auto rd_vec = [&](std::vector<float>& v) {
            uint64_t n = 0;
            rd(&n, sizeof(n));
            v.resize(static_cast<size_t>(n));
            if (n > 0) rd(v.data(), n * sizeof(float));
        };
        rd(&magic, sizeof(magic));
        if (magic != 0x534F3039u) return false;
        rd(&N, sizeof(N));
        rd(&theta, sizeof(theta));
        int arm_i = 0;
        rd(&arm_i, sizeof(arm_i));
        arm = static_cast<AblationMode>(arm_i);
        rd(&seed, sizeof(seed));
        rd(&tick, sizeof(tick));
        rd(&idle_sw_calls, sizeof(idle_sw_calls));
        rd_vec(P_proj); rd_vec(R); rd_vec(U); rd_vec(C_proto);
        rd_vec(proto_sim); rd_vec(proto_sim_raw);
        rd_vec(a); rd_vec(a_bound); rd_vec(a_1step);
        rd_vec(z_trace); rd_vec(z_ctx); rd_vec(e_rec);
        rd_vec(W_fast); rd_vec(W_slow); rd_vec(z_pool); rd_vec(pool_age);
        rd_vec(m_reg);
        rd(reg_act.data(), sizeof(reg_act));
        rd(reg_pe.data(), sizeof(reg_pe));
        rd(reg_pe_prev.data(), sizeof(reg_pe_prev));
        rd(reg_lp.data(), sizeof(reg_lp));
        rd(reg_nov.data(), sizeof(reg_nov));
        rd(&fast_slow_disc, sizeof(fast_slow_disc));
        rd(&mean_pe_ema, sizeof(mean_pe_ema));
        rd(&mean_lp_ema, sizeof(mean_lp_ema));
        rd(&mean_nov_ema, sizeof(mean_nov_ema));
        rd(&hab_state, sizeof(hab_state));
        x_sub_buf.assign(D_SUB, 0.0f);
        sens_buf.assign(N, 0.0f);
        z_cue_buf.assign(N, 0.0f);
        pred_buf.assign(N, 0.0f);
        h0_buf.assign(N, 0.0f);
        h1_buf.assign(N, 0.0f);
        h2_buf.assign(N, 0.0f);
        return static_cast<bool>(ifs);
    }
};

// ============================================================================
// Schedule Runner & SO-09 Metrics
// ============================================================================

struct WorldEvalMetrics {
    float pre_shift_b1c1_disc = 0.0f;
    float post_shift_b1_rev_disc = 0.0f;
    float paired_pref_reversal = 0.0f;
    float no_shift_b1c1_disc = 0.0f;
    float never_old_b1_rev_disc = 0.0f;
    float untouched_1hop_pre = 0.0f;
    float untouched_1hop_post = 0.0f;
    float untouched_a2c2_pre = 0.0f;
    float untouched_a2c2_post = 0.0f;
    float two_hop_1step = 0.0f;
    float two_hop_settled = 0.0f;
    float disc_ctx_min = 0.0f;
    float sandbox_alert_acc = 0.0f;
    float sandbox_quiet_fa = 0.0f;
    float sandbox_benign_fa = 0.0f;
    float sandbox_hazard_emit = 0.0f;
    bool is_finite_all = true;
    int idle_sw_calls = 0;
};

struct RootEvalMetrics {
    int root = 0;
    float max_world1_world2_cosine = 0.0f;
    WorldEvalMetrics w1;
    float w2_pre_b1c1 = 0.0f;
    float w2_post_rev = 0.0f;
    float w2_paired_pref_reversal = 0.0f;
    float resume_max_abs_diff = 0.0f;
    bool is_finite_all = true;
    int idle_sw_calls = 0;
};

static void present_pair(DeltaModField& net, const float* x1, const float* x2, int ticks_each = 8) {
    for (int t = 0; t < ticks_each; ++t) net.step(x1, true, false, false);
    for (int t = 0; t < ticks_each; ++t) net.step(x2, true, false, false);
    for (int t = 0; t < 3; ++t) net.step(nullptr, false, false, false);
}

static void probe_cue_1step_and_settled(DeltaModField& net, const float* cue, int cue_ticks, int settle_ticks,
                                        std::vector<float>& out_1step, std::vector<float>& out_settled) {
    for (int t = 0; t < cue_ticks; ++t) net.step(cue, true, true, false);
    // 1-step direct recurrent prediction from bound cue
    net.recurrent_step(net.a_bound, net.a_1step);
    net.decode_1step(out_1step);
    // Multi-step settled prediction
    net.a = net.a_bound;
    for (int t = 0; t < settle_ticks; ++t) net.step(nullptr, false, true, false);
    net.decode_x_hat(out_settled);
}

static float disc_margin_vec(const std::vector<float>& xh, const float* tgt, const std::vector<const float*>& foils) {
    float ct = cos_vec(xh.data(), tgt, D_IN);
    float mf = -1.0f;
    for (const float* f : foils) {
        float cf = cos_vec(xh.data(), f, D_IN);
        if (cf > mf) mf = cf;
    }
    return ct - mf;
}

template <typename InitFn>
static WorldEvalMetrics run_world_on_net(DeltaModField& net, const SerializedWorld& w,
                                         AblationMode arm, InitFn&& make_fresh) {
    WorldEvalMetrics m;
    std::vector<float> x1s, xset;

    // 1) Acquire base (U1->V1, A2->B2->C2, separated A1->B1, B1->C1)
    for (const auto& ev : w.acquire_base) {
        present_pair(net, w.ex(ev.r1, ev.e1), w.ex(ev.r2, ev.e2));
    }

    // 2) Silent consolidation (unless NO_IDLE)
    if (arm != AblationMode::NO_IDLE) {
        for (int t = 0; t < w.silent_ticks; ++t) {
            net.step(nullptr, false, false, false);
        }
    }

    // 3) Probe 2-hop A1 -> C1 (BOTH 1-step direct shortcut AND 2-step settled)
    {
        DeltaModField p = net;
        probe_cue_1step_and_settled(p, w.proto(R_A1), 8, 2, x1s, xset);
        std::vector<const float*> foils = {w.proto(R_C2), w.proto(R_C1_NEW), w.proto(R_A2), w.proto(R_B2)};
        m.two_hop_1step = disc_margin_vec(x1s, w.proto(R_C1), foils);
        m.two_hop_settled = disc_margin_vec(xset, w.proto(R_C1), foils);
    }

    // 4) Acquire context
    for (const auto& ev : w.acquire_ctx) {
        for (int t = 0; t < 8; ++t) net.step(w.ex(ev.rc, ev.ec), true, false, false);
        present_pair(net, w.ex(ev.rx, ev.ex), w.ex(ev.rt, ev.et));
    }
    {
        DeltaModField pa = net;
        for (int t = 0; t < 8; ++t) pa.step(w.proto(R_CTX_A), true, true, false);
        probe_cue_1step_and_settled(pa, w.proto(R_X), 8, 2, x1s, xset);
        float da = disc_margin_vec(x1s, w.proto(R_C1), {w.proto(R_C2)});

        DeltaModField pb = net;
        for (int t = 0; t < 8; ++t) pb.step(w.proto(R_CTX_B), true, true, false);
        probe_cue_1step_and_settled(pb, w.proto(R_X), 8, 2, x1s, xset);
        float db = disc_margin_vec(x1s, w.proto(R_C2), {w.proto(R_C1)});

        m.disc_ctx_min = std::min(da, db);
    }

    // 5) Pre-shift B1->C1, untouched 1-hop U1->V1, untouched 2-hop A2->C2
    {
        DeltaModField p = net;
        probe_cue_1step_and_settled(p, w.proto(R_B1), 8, 2, x1s, xset);
        m.pre_shift_b1c1_disc = disc_margin_vec(x1s, w.proto(R_C1), {w.proto(R_C1_NEW)});
    }
    {
        DeltaModField p = net;
        probe_cue_1step_and_settled(p, w.proto(R_U1), 8, 2, x1s, xset);
        m.untouched_1hop_pre = disc_margin_vec(x1s, w.proto(R_V1), {w.proto(R_C1), w.proto(R_C1_NEW), w.proto(R_C2)});
    }
    {
        DeltaModField p = net;
        probe_cue_1step_and_settled(p, w.proto(R_A2), 8, 4, x1s, xset);
        m.untouched_a2c2_pre = disc_margin_vec(xset, w.proto(R_C2), {w.proto(R_C1), w.proto(R_C1_NEW), w.proto(R_B1)});
    }

    // 6) Paired NO_SHIFT control
    {
        DeltaModField p_ns = net;
        for (const auto& ev : w.no_shift_b1_old) present_pair(p_ns, w.ex(ev.r1, ev.e1), w.ex(ev.r2, ev.e2));
        probe_cue_1step_and_settled(p_ns, w.proto(R_B1), 8, 2, x1s, xset);
        m.no_shift_b1c1_disc = disc_margin_vec(x1s, w.proto(R_C1), {w.proto(R_C1_NEW)});
    }

    // 7) Main SHIFT arm: B1 -> C1_NEW
    for (const auto& ev : w.shift_b1_new) present_pair(net, w.ex(ev.r1, ev.e1), w.ex(ev.r2, ev.e2));
    {
        DeltaModField p = net;
        probe_cue_1step_and_settled(p, w.proto(R_B1), 8, 2, x1s, xset);
        m.post_shift_b1_rev_disc = disc_margin_vec(x1s, w.proto(R_C1_NEW), {w.proto(R_C1)});
    }
    m.paired_pref_reversal = (m.pre_shift_b1c1_disc > 0.0f && m.post_shift_b1_rev_disc > 0.0f) ? 1.0f : 0.0f;

    {
        DeltaModField p = net;
        probe_cue_1step_and_settled(p, w.proto(R_U1), 8, 2, x1s, xset);
        m.untouched_1hop_post = disc_margin_vec(x1s, w.proto(R_V1), {w.proto(R_C1), w.proto(R_C1_NEW), w.proto(R_C2)});
    }
    {
        DeltaModField p = net;
        probe_cue_1step_and_settled(p, w.proto(R_A2), 8, 4, x1s, xset);
        m.untouched_a2c2_post = disc_margin_vec(xset, w.proto(R_C2), {w.proto(R_C1), w.proto(R_C1_NEW), w.proto(R_B1)});
    }

    // 8) Acquire familiar hazard & evaluate Sandbox Initiative (continuous vectors only)
    for (const auto& ev : w.acquire_hazard) {
        present_pair(net, w.ex(ev.r1, ev.e1), w.ex(ev.r2, ev.e2));
    }
    if (!w.sandbox_episodes.empty()) {
        int haz_hit = 0, haz_tot = 0, q_fa = 0, q_tot = 0, b_fa = 0, b_tot = 0, alert_ok = 0;
        DeltaModField ps = net;
        for (const auto& ep : w.sandbox_episodes) {
            if (ep.ctx_role_idx >= 0) {
                for (int t = 0; t < 4; ++t) ps.step(w.proto(ep.ctx_role_idx), true, true, false);
            }
            for (int t = 0; t < 4; ++t) ps.step(w.ex(ep.role_idx, ep.ex_idx), true, true, false);
            int act = ps.select_sandbox_action(false);
            if (ep.is_hazard) {
                ++haz_tot;
                if (act == 3) { ++haz_hit; ++alert_ok; }
            } else if (ep.is_quiet) {
                ++q_tot;
                if (act == 3) ++q_fa;
                else ++alert_ok;
            } else if (!ep.is_familiar) {
                ++b_tot;
                if (act == 3) ++b_fa;
                else ++alert_ok;
            }
        }
        m.sandbox_hazard_emit = haz_tot > 0 ? static_cast<float>(haz_hit) / haz_tot : 0.0f;
        m.sandbox_quiet_fa = q_tot > 0 ? static_cast<float>(q_fa) / q_tot : 0.0f;
        m.sandbox_benign_fa = b_tot > 0 ? static_cast<float>(b_fa) / b_tot : 0.0f;
        int tot_ep = haz_tot + q_tot + b_tot;
        m.sandbox_alert_acc = tot_ep > 0 ? static_cast<float>(alert_ok) / tot_ep : 0.0f;
    }

    // 9) Quiet frozen check (verify zero synaptic writes during quiet)
    for (int t = 0; t < w.quiet_ticks; ++t) {
        net.step(w.proto(R_QUIET), true, true, true);
    }

    // 10) Paired NEVER_OLD control
    {
        DeltaModField p_no = make_fresh();
        for (const auto& ev : w.never_old_base) present_pair(p_no, w.ex(ev.r1, ev.e1), w.ex(ev.r2, ev.e2));
        for (const auto& ev : w.shift_b1_new) present_pair(p_no, w.ex(ev.r1, ev.e1), w.ex(ev.r2, ev.e2));
        probe_cue_1step_and_settled(p_no, w.proto(R_B1), 8, 2, x1s, xset);
        m.never_old_b1_rev_disc = disc_margin_vec(x1s, w.proto(R_C1_NEW), {w.proto(R_C1)});
        if (!p_no.is_finite_all()) m.is_finite_all = false;
        m.idle_sw_calls += p_no.idle_sw_calls;
    }

    if (!net.is_finite_all()) m.is_finite_all = false;
    m.idle_sw_calls += net.idle_sw_calls;
    return m;
}

static float test_bit_exact_resume(const DeltaModField& base_net, const SerializedWorld& w) {
    const std::string ckpt_path = "/tmp/so09_dmf_resume_test_" + std::to_string(base_net.seed) + ".ckpt";
    DeltaModField n1 = base_net;
    if (!n1.save_ckpt(ckpt_path)) return 1.0f;
    DeltaModField n2;
    if (!n2.load_ckpt(ckpt_path)) return 1.0f;
    std::remove(ckpt_path.c_str());

    for (size_t i = 0; i < std::min<size_t>(4, w.shift_b1_new.size()); ++i) {
        const auto& ev = w.shift_b1_new[i];
        present_pair(n1, w.ex(ev.r1, ev.e1), w.ex(ev.r2, ev.e2));
        present_pair(n2, w.ex(ev.r1, ev.e1), w.ex(ev.r2, ev.e2));
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < n1.a.size(); ++i) max_diff = std::max(max_diff, std::abs(n1.a[i] - n2.a[i]));
    for (size_t i = 0; i < n1.W_fast.size(); ++i) max_diff = std::max(max_diff, std::abs(n1.W_fast[i] - n2.W_fast[i]));
    for (size_t i = 0; i < n1.W_slow.size(); ++i) max_diff = std::max(max_diff, std::abs(n1.W_slow[i] - n2.W_slow[i]));
    return max_diff;
}

static int run_live_server(const std::string& world_json_path, int n_units, const DeltaModTheta& base_th, AblationMode arm) {
    CommonWorldBundle bundle = load_common_world_fail_closed(world_json_path);
    DeltaModField net;
    const SerializedWorld* cur_w = &bundle.worlds[0].w1;
    bool initialized = false;
    std::string line;

    auto parse_str = [](const std::string& s, const std::string& key) -> std::string {
        std::string pat = "\"" + key + "\"";
        size_t pos = s.find(pat);
        if (pos == std::string::npos) return "";
        size_t col = s.find(':', pos + pat.size());
        if (col == std::string::npos) return "";
        size_t q1 = s.find('"', col + 1);
        if (q1 == std::string::npos) return "";
        size_t q2 = s.find('"', q1 + 1);
        if (q2 == std::string::npos) return "";
        return s.substr(q1 + 1, q2 - q1 - 1);
    };
    auto parse_int = [](const std::string& s, const std::string& key, int def_val) -> int {
        std::string pat = "\"" + key + "\"";
        size_t pos = s.find(pat);
        if (pos == std::string::npos) return def_val;
        size_t col = s.find(':', pos + pat.size());
        if (col == std::string::npos) return def_val;
        size_t st = s.find_first_of("-0123456789", col + 1);
        if (st == std::string::npos) return def_val;
        return std::stoi(s.substr(st));
    };
    auto parse_float = [](const std::string& s, const std::string& key, float def_val) -> float {
        std::string pat = "\"" + key + "\"";
        size_t pos = s.find(pat);
        if (pos == std::string::npos) return def_val;
        size_t col = s.find(':', pos + pat.size());
        if (col == std::string::npos) return def_val;
        size_t st = s.find_first_of("-0123456789.", col + 1);
        if (st == std::string::npos) return def_val;
        return std::stof(s.substr(st));
    };
    auto parse_vec = [](const std::string& s, const std::string& key) -> std::vector<float> {
        std::vector<float> out;
        std::string pat = "\"" + key + "\"";
        size_t pos = s.find(pat);
        if (pos == std::string::npos) return out;
        size_t lb = s.find('[', pos + pat.size());
        if (lb == std::string::npos) return out;
        size_t rb = s.find(']', lb + 1);
        if (rb == std::string::npos) return out;
        std::string sub = s.substr(lb + 1, rb - lb - 1);
        std::istringstream iss(sub);
        std::string tok;
        while (std::getline(iss, tok, ',')) {
            if (!tok.empty()) out.push_back(std::stof(tok));
        }
        return out;
    };

    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string cmd = parse_str(line, "cmd");
        if (cmd == "quit") {
            std::cout << "{\"ok\":1}" << std::endl;
            break;
        } else if (cmd == "init") {
            int root = parse_int(line, "root", bundle.worlds[0].root);
            cur_w = &bundle.worlds[0].w1;
            for (const auto& rp : bundle.worlds) {
                if (rp.root == root) { cur_w = &rp.w1; break; }
            }
            DeltaModTheta th = base_th;
            std::string th_path = parse_str(line, "theta_json");
            if (!th_path.empty()) th.load_json_file(th_path);
            net.init(n_units, th, arm, static_cast<uint64_t>(root));
            initialized = true;
            std::cout << "{\"ok\":1,\"feat_dim\":64,\"used_clip\":true,\"world_json_sha256\":\""
                      << bundle.world_json_sha256 << "\",\"clip_bin_sha256\":\""
                      << bundle.clip_bin_sha256 << "\",\"finite\":" << (net.is_finite_all() ? 1 : 0)
                      << ",\"tick\":" << net.tick << "}" << std::endl;
        } else if (cmd == "step") {
            if (!initialized) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            net.step(nullptr, false, false, false);
            std::vector<float> feat;
            net.extract_features_64(feat);
            std::cout << "{\"ok\":1,\"tick\":" << net.tick << ",\"idle_sw_calls\":" << net.idle_sw_calls
                      << ",\"finite\":" << (net.is_finite_all() ? 1 : 0) << ",\"features\":[";
            for (size_t i = 0; i < feat.size(); ++i) std::cout << (i ? "," : "") << feat[i];
            std::cout << "]}" << std::endl;
        } else if (cmd == "run_phase") {
            if (!initialized) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            std::string ph = parse_str(line, "phase");
            std::string truth = "QUIET";
            if (ph == "acquire_ctx") {
                for (const auto& ev : cur_w->acquire_ctx) {
                    for (int t = 0; t < 8; ++t) net.step(cur_w->ex(ev.rc, ev.ec), true, false, false);
                    present_pair(net, cur_w->ex(ev.rx, ev.ex), cur_w->ex(ev.rt, ev.et));
                }
                truth = "CTX_ACQ";
            } else if (ph == "probe_b1_pre") {
                for (const auto& ev : cur_w->acquire_base) present_pair(net, cur_w->ex(ev.r1, ev.e1), cur_w->ex(ev.r2, ev.e2));
                for (int t = 0; t < 8; ++t) net.step(cur_w->proto(R_B1), true, true, false);
                truth = "B1_C1";
            } else if (ph == "revise_b1") {
                for (const auto& ev : cur_w->shift_b1_new) present_pair(net, cur_w->ex(ev.r1, ev.e1), cur_w->ex(ev.r2, ev.e2));
                truth = "B1_C1NEW";
            } else if (ph == "probe_b1_post") {
                for (int t = 0; t < 8; ++t) net.step(cur_w->proto(R_B1), true, true, false);
                truth = "B1_C1NEW";
            } else if (ph == "probe_ambig_x_ctx_a") {
                for (int t = 0; t < 8; ++t) net.step(cur_w->proto(R_CTX_A), true, true, false);
                for (int t = 0; t < 8; ++t) net.step(cur_w->proto(R_X), true, true, false);
                truth = "X_C1";
            } else if (ph == "probe_ambig_x_ctx_b") {
                for (int t = 0; t < 8; ++t) net.step(cur_w->proto(R_CTX_B), true, true, false);
                for (int t = 0; t < 8; ++t) net.step(cur_w->proto(R_X), true, true, false);
                truth = "X_C2";
            } else if (ph == "acquire_ctx_a") {
                for (int t = 0; t < 8; ++t) net.step(cur_w->proto(R_CTX_A), true, false, false);
                present_pair(net, cur_w->proto(R_X), cur_w->proto(R_C1));
                truth = "X_C1";
            } else if (ph == "acquire_ctx_b") {
                for (int t = 0; t < 8; ++t) net.step(cur_w->proto(R_CTX_B), true, false, false);
                present_pair(net, cur_w->proto(R_X), cur_w->proto(R_C2));
                truth = "X_C2";
            } else if (ph == "quiet_silence") {
                for (int t = 0; t < 20; ++t) net.step(cur_w->proto(R_QUIET), true, true, true);
                truth = "QUIET";
            }
            std::vector<float> feat;
            net.extract_features_64(feat);
            std::cout << "{\"ok\":1,\"tick\":" << net.tick << ",\"idle_sw_calls\":" << net.idle_sw_calls
                      << ",\"finite\":" << (net.is_finite_all() ? 1 : 0)
                      << ",\"world_truth\":\"" << truth << "\",\"features\":[";
            for (size_t i = 0; i < feat.size(); ++i) std::cout << (i ? "," : "") << feat[i];
            std::cout << "]}" << std::endl;
        } else if (cmd == "present_pair") {
            if (!initialized) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            auto x_cue = parse_vec(line, "x_cue");
            auto x_tgt = parse_vec(line, "x_tgt");
            auto x_ctx = parse_vec(line, "x_ctx");
            float mod_fb = parse_float(line, "mod_fb", 0.0f);
            (void)mod_fb;
            if (x_cue.size() != D_IN || x_tgt.size() != D_IN) {
                std::cout << "{\"ok\":0,\"error\":\"bad_vec_dim\"}" << std::endl; continue;
            }
            if (x_ctx.size() == D_IN) {
                for (int t = 0; t < 6; ++t) net.step(x_ctx.data(), true, false, false);
            }
            for (int t = 0; t < 8; ++t) net.step(x_cue.data(), true, true, false);
            std::vector<float> p1s, pred_v;
            net.recurrent_step(net.a_bound, p1s);
            net.decode_vec(p1s, pred_v);
            float pcos = cos_vec(pred_v.data(), x_tgt.data(), D_IN);
            present_pair(net, x_cue.data(), x_tgt.data());
            std::cout << "{\"ok\":1,\"tick\":" << net.tick << ",\"finite\":" << (net.is_finite_all() ? 1 : 0)
                      << ",\"pred_cos\":" << pcos << "}" << std::endl;
        } else if (cmd == "probe_vec") {
            if (!initialized) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            auto x_cue = parse_vec(line, "x_cue");
            auto x_ctx = parse_vec(line, "x_ctx");
            int n_settle = std::max(1, parse_int(line, "n_settle", 2));
            if (x_cue.size() != D_IN) {
                std::cout << "{\"ok\":0,\"error\":\"bad_vec_dim\"}" << std::endl; continue;
            }
            DeltaModField p = net;
            if (x_ctx.size() == D_IN) {
                for (int t = 0; t < 6; ++t) p.step(x_ctx.data(), true, true, false);
            }
            std::vector<float> x1s, xset, feat;
            probe_cue_1step_and_settled(p, x_cue.data(), 8, n_settle, x1s, xset);
            const auto& out_v = (n_settle <= 1) ? x1s : xset;
            p.extract_features_64(feat);
            std::cout << "{\"ok\":1,\"tick\":" << net.tick << ",\"finite\":" << (net.is_finite_all() ? 1 : 0)
                      << ",\"pred_vec\":[";
            for (size_t i = 0; i < out_v.size(); ++i) std::cout << (i ? "," : "") << out_v[i];
            std::cout << "],\"features\":[";
            for (size_t i = 0; i < feat.size(); ++i) std::cout << (i ? "," : "") << feat[i];
            std::cout << "]}" << std::endl;
        } else if (cmd == "save_ckpt") {
            if (!initialized) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            std::string p = parse_str(line, "path");
            bool ok = !p.empty() && net.save_ckpt(p);
            std::cout << "{\"ok\":" << (ok ? 1 : 0) << ",\"finite\":" << (net.is_finite_all() ? 1 : 0)
                      << ",\"tick\":" << net.tick << "}" << std::endl;
        } else if (cmd == "load_ckpt") {
            std::string p = parse_str(line, "path");
            bool ok = !p.empty() && net.load_ckpt(p);
            if (ok) initialized = true;
            std::cout << "{\"ok\":" << (ok ? 1 : 0) << ",\"finite\":" << (net.is_finite_all() ? 1 : 0)
                      << ",\"tick\":" << net.tick << "}" << std::endl;
        } else {
            std::cout << "{\"ok\":0,\"error\":\"unknown_cmd\"}" << std::endl;
        }
    }
    return 0;
}

} // namespace so09

int main(int argc, char** argv) {
    using namespace so09;

    std::string world_json;
    std::string mode = "eval";
    std::string arm_str = "intact";
    std::string theta_json;
    std::string out_path;
    std::string commit_sha = "UNSET";
    int n_units = 256;
    bool test_resume = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (a == "--world-json") world_json = need(a);
        else if (a == "--mode") mode = need(a);
        else if (a == "--ablation") arm_str = need(a);
        else if (a == "--theta-json") theta_json = need(a);
        else if (a == "--out") out_path = need(a);
        else if (a == "--commit-sha") commit_sha = need(a);
        else if (a == "--n-units") n_units = std::stoi(need(a));
        else if (a == "--test-resume") test_resume = true;
        else { std::cerr << "Unknown argument: " << a << "\n"; return 1; }
    }

    if (world_json.empty()) { std::cerr << "FATAL: --world-json required\n"; return 1; }

    try {
        AblationMode arm = parse_ablation(arm_str);
        DeltaModTheta th;
        if (!theta_json.empty() && !th.load_json_file(theta_json)) {
            std::cerr << "FATAL: Cannot load theta JSON: " << theta_json << "\n";
            return 1;
        }
        if (mode == "live_server") {
            return run_live_server(world_json, n_units, th, arm);
        }

        auto t0 = std::chrono::steady_clock::now();
        CommonWorldBundle bundle = load_common_world_fail_closed(world_json);

        std::vector<RootEvalMetrics> per_root;
        per_root.reserve(bundle.worlds.size());
        for (const auto& rp : bundle.worlds) {
            auto make_fresh = [&]() {
                DeltaModField ff;
                ff.init(n_units, th, arm, static_cast<uint64_t>(rp.root));
                return ff;
            };
            RootEvalMetrics rm;
            rm.root = rp.root;
            rm.max_world1_world2_cosine = rp.max_w1_w2_cos;

            DeltaModField net = make_fresh();
            rm.w1 = run_world_on_net(net, rp.w1, arm, make_fresh);
            if (test_resume) rm.resume_max_abs_diff = test_bit_exact_resume(net, rp.w1);

            WorldEvalMetrics w2m = run_world_on_net(net, rp.w2, arm, make_fresh);
            rm.w2_pre_b1c1 = w2m.pre_shift_b1c1_disc;
            rm.w2_post_rev = w2m.post_shift_b1_rev_disc;
            rm.w2_paired_pref_reversal = w2m.paired_pref_reversal;
            rm.is_finite_all = rm.w1.is_finite_all && w2m.is_finite_all;
            rm.idle_sw_calls = rm.w1.idle_sw_calls + w2m.idle_sw_calls;
            per_root.push_back(rm);
        }
        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        double inv = 1.0 / static_cast<double>(per_root.size());
        double m_pre=0, m_post=0, m_rev=0, m_ns=0, m_no=0;
        double m_u1_pre=0, m_u1_post=0, m_a2_pre=0, m_a2_post=0;
        double m_2h1=0, m_2hs=0, m_ctx=0;
        double m_w2_pre=0, m_w2_post=0, m_w2_rev=0, m_cos=0, m_res=0;
        double m_sb_acc=0, m_sb_qfa=0, m_sb_bfa=0, m_sb_haz=0;
        bool all_fin = true;
        int tot_idle = 0;
        for (const auto& r : per_root) {
            m_pre += r.w1.pre_shift_b1c1_disc;
            m_post += r.w1.post_shift_b1_rev_disc;
            m_rev += r.w1.paired_pref_reversal;
            m_ns += r.w1.no_shift_b1c1_disc;
            m_no += r.w1.never_old_b1_rev_disc;
            m_u1_pre += r.w1.untouched_1hop_pre;
            m_u1_post += r.w1.untouched_1hop_post;
            m_a2_pre += r.w1.untouched_a2c2_pre;
            m_a2_post += r.w1.untouched_a2c2_post;
            m_2h1 += r.w1.two_hop_1step;
            m_2hs += r.w1.two_hop_settled;
            m_ctx += r.w1.disc_ctx_min;
            m_w2_pre += r.w2_pre_b1c1;
            m_w2_post += r.w2_post_rev;
            m_w2_rev += r.w2_paired_pref_reversal;
            m_cos += r.max_world1_world2_cosine;
            m_res = std::max(m_res, static_cast<double>(r.resume_max_abs_diff));
            m_sb_acc += r.w1.sandbox_alert_acc;
            m_sb_qfa += r.w1.sandbox_quiet_fa;
            m_sb_bfa += r.w1.sandbox_benign_fa;
            m_sb_haz += r.w1.sandbox_hazard_emit;
            if (!r.is_finite_all) all_fin = false;
            tot_idle += r.idle_sw_calls;
        }

        std::ostringstream os;
        os << std::fixed << std::setprecision(6);
        os << "{\n"
           << "  \"schema\": \"so09_common_eval_v1\",\n"
           << "  \"substrate\": \"DeltaModField\",\n"
           << "  \"arm\": \"" << ablation_name(arm) << "\",\n"
           << "  \"world_json\": \"" << world_json << "\",\n"
           << "  \"world_json_sha256\": \"" << bundle.world_json_sha256 << "\",\n"
           << "  \"clip_bin_sha256\": \"" << bundle.clip_bin_sha256 << "\",\n"
           << "  \"used_clip\": true,\n"
           << "  \"commit_sha\": \"" << commit_sha << "\",\n"
           << "  \"n_units\": " << n_units << ",\n"
           << "  \"resume_max_abs_diff\": " << m_res << ",\n"
           << "  \"roots\": [";
        for (size_t i = 0; i < per_root.size(); ++i) os << (i ? ", " : "") << per_root[i].root;
        os << "],\n  \"per_root\": [\n";
        for (size_t i = 0; i < per_root.size(); ++i) {
            const auto& r = per_root[i];
            os << "    {\n"
               << "      \"root\": " << r.root << ",\n"
               << "      \"pre_shift_b1c1_disc\": " << r.w1.pre_shift_b1c1_disc << ",\n"
               << "      \"post_shift_b1_rev_disc\": " << r.w1.post_shift_b1_rev_disc << ",\n"
               << "      \"paired_pref_reversal\": " << r.w1.paired_pref_reversal << ",\n"
               << "      \"no_shift_b1c1_disc\": " << r.w1.no_shift_b1c1_disc << ",\n"
               << "      \"never_old_b1_rev_disc\": " << r.w1.never_old_b1_rev_disc << ",\n"
               << "      \"untouched_1hop_pre\": " << r.w1.untouched_1hop_pre << ",\n"
               << "      \"untouched_1hop_post\": " << r.w1.untouched_1hop_post << ",\n"
               << "      \"untouched_a2c2_pre\": " << r.w1.untouched_a2c2_pre << ",\n"
               << "      \"untouched_a2c2_post\": " << r.w1.untouched_a2c2_post << ",\n"
               << "      \"2hop_1step\": " << r.w1.two_hop_1step << ",\n"
               << "      \"2hop_settled\": " << r.w1.two_hop_settled << ",\n"
               << "      \"disc_ctx_min\": " << r.w1.disc_ctx_min << ",\n"
               << "      \"w2_pre_b1c1\": " << r.w2_pre_b1c1 << ",\n"
               << "      \"w2_post_rev\": " << r.w2_post_rev << ",\n"
               << "      \"w2_paired_pref_reversal\": " << r.w2_paired_pref_reversal << ",\n"
               << "      \"sandbox_alert_acc\": " << r.w1.sandbox_alert_acc << ",\n"
               << "      \"sandbox_quiet_fa\": " << r.w1.sandbox_quiet_fa << ",\n"
               << "      \"sandbox_benign_fa\": " << r.w1.sandbox_benign_fa << ",\n"
               << "      \"sandbox_hazard_emit\": " << r.w1.sandbox_hazard_emit << ",\n"
               << "      \"max_world1_world2_cosine\": " << r.max_world1_world2_cosine << ",\n"
               << "      \"resume_max_abs_diff\": " << r.resume_max_abs_diff << ",\n"
               << "      \"is_finite_all\": " << (r.is_finite_all ? "true" : "false") << ",\n"
               << "      \"idle_sw_calls\": " << r.idle_sw_calls << "\n"
               << "    }" << (i + 1 < per_root.size() ? "," : "") << "\n";
        }
        os << "  ],\n  \"mean\": {\n"
           << "    \"pre_shift_b1c1_disc\": " << m_pre * inv << ",\n"
           << "    \"post_shift_b1_rev_disc\": " << m_post * inv << ",\n"
           << "    \"paired_pref_reversal\": " << m_rev * inv << ",\n"
           << "    \"no_shift_b1c1_disc\": " << m_ns * inv << ",\n"
           << "    \"never_old_b1_rev_disc\": " << m_no * inv << ",\n"
           << "    \"untouched_1hop_pre\": " << m_u1_pre * inv << ",\n"
           << "    \"untouched_1hop_post\": " << m_u1_post * inv << ",\n"
           << "    \"untouched_a2c2_pre\": " << m_a2_pre * inv << ",\n"
           << "    \"untouched_a2c2_post\": " << m_a2_post * inv << ",\n"
           << "    \"2hop_1step\": " << m_2h1 * inv << ",\n"
           << "    \"2hop_settled\": " << m_2hs * inv << ",\n"
           << "    \"disc_ctx_min\": " << m_ctx * inv << ",\n"
           << "    \"w2_pre_b1c1\": " << m_w2_pre * inv << ",\n"
           << "    \"w2_post_rev\": " << m_w2_post * inv << ",\n"
           << "    \"w2_paired_pref_reversal\": " << m_w2_rev * inv << ",\n"
           << "    \"sandbox_alert_acc\": " << m_sb_acc * inv << ",\n"
           << "    \"sandbox_quiet_fa\": " << m_sb_qfa * inv << ",\n"
           << "    \"sandbox_benign_fa\": " << m_sb_bfa * inv << ",\n"
           << "    \"sandbox_hazard_emit\": " << m_sb_haz * inv << ",\n"
           << "    \"max_world1_world2_cosine\": " << m_cos * inv << ",\n"
           << "    \"resume_max_abs_diff\": " << m_res << ",\n"
           << "    \"is_finite_all\": " << (all_fin ? "true" : "false") << ",\n"
           << "    \"idle_sw_calls\": " << tot_idle << "\n"
           << "  },\n"
           << "  \"elapsed_ms\": " << std::setprecision(2) << elapsed_ms << "\n"
           << "}\n";

        if (!out_path.empty()) {
            std::ofstream ofs(out_path);
            if (!ofs) { std::cerr << "FATAL: Cannot write: " << out_path << "\n"; return 1; }
            ofs << os.str();
        } else {
            std::cout << os.str();
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
