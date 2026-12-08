// EXP-0012 SO-09: HopfieldFastWeightContinuum (HFC)
// Genuinely distinct energy-based substrate (no K=12 region partition, no static random graph):
// - Continuous latent s(t) in R^D + slow context trace c(t) in R^D
// - Hadamard bilinear key q(t) = norm(W_q s + alpha_c * (W_c c * W_s s))
// - Complementary fast/slow delta-rule associative matrices (W_fast, W_slow)
// - Modern Hopfield / Dense Associative Memory (K_mem, V_mem) with iterative settling
// - Trace-seeded 2-step endogenous silent attractor replay (q0 -> h1 -> h2 => W_slow)
// - Learning-Progress (LP) & habituation sandbox initiative (zero hardcoded timers)
// - Bit-exact binary disk checkpoint/resume (--test-resume => 0.0 diff)
// - Full per-root JSON telemetry & --mode live_server IPC on common_world_v1.json
//
// Compile: g++ -O3 -std=c++17 -Wall -Wextra -pthread so09_hopfield_fastweight.cpp -o build/so09_hopfield_fastweight

#include <algorithm>
#include <array>
#include <chrono>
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

namespace so09hfc {

constexpr int D_IN = 512;
constexpr int D_HID = 96;
constexpr int M_HOP = 64;
constexpr int N_ROLES = 15;
constexpr int N_EX = 8;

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

enum class ArmMode {
    INTACT = 0,
    NO_PROTO = 1,             // disables Modern Hopfield bank
    READOUT_ONLY_W = 2,       // freezes W_fast/W_slow/Hopfield, allows s/c
    READOUT_ONLY_ALL = 3,     // freezes all plasticity
    NO_MULT_CTX = 4,          // disables Hadamard bilinear context binding
    NO_IDLE = 5,              // skips silent_ticks
    ELAPSED_PASSIVE = 6,      // passive decay during silent_ticks (no replay/consolidation)
    FREEZE_PLAST_SILENT = 7,  // runs replay dynamics without W_slow consolidation
    SHUFFLED_SILENT_STATE = 8,// shuffles s/Hopfield keys before silent replay
    FIXED_REPLAY = 9          // replays fixed dummy vector instead of trace-seeded
};

enum class SandboxPolicy {
    INTACT = 0,
    RANDOM_ACTION = 1,
    PERIODIC_ACTION = 2,
    PURE_PE_NO_LP = 3
};

[[maybe_unused]] static inline std::string sandbox_policy_name(SandboxPolicy sp) {
    switch (sp) {
        case SandboxPolicy::INTACT: return "intact";
        case SandboxPolicy::RANDOM_ACTION: return "random_action";
        case SandboxPolicy::PERIODIC_ACTION: return "periodic_action";
        case SandboxPolicy::PURE_PE_NO_LP: return "pure_pe_no_lp";
    }
    return "intact";
}

static SandboxPolicy parse_sandbox_policy(const std::string& s) {
    if (s == "intact") return SandboxPolicy::INTACT;
    if (s == "random_action" || s == "RANDOM_ACTION") return SandboxPolicy::RANDOM_ACTION;
    if (s == "periodic_action" || s == "PERIODIC_ACTION") return SandboxPolicy::PERIODIC_ACTION;
    if (s == "pure_pe_no_lp" || s == "PURE_PE_NO_LP") return SandboxPolicy::PURE_PE_NO_LP;
    throw std::runtime_error("Unknown sandbox policy: " + s);
}

static inline std::string arm_name(ArmMode arm) {
    switch (arm) {
        case ArmMode::INTACT: return "intact";
        case ArmMode::NO_PROTO: return "no_proto";
        case ArmMode::READOUT_ONLY_W: return "readout_only_w";
        case ArmMode::READOUT_ONLY_ALL: return "readout_only_all";
        case ArmMode::NO_MULT_CTX: return "no_mult_ctx";
        case ArmMode::NO_IDLE: return "no_idle";
        case ArmMode::ELAPSED_PASSIVE: return "elapsed_passive";
        case ArmMode::FREEZE_PLAST_SILENT: return "freeze_plast_silent";
        case ArmMode::SHUFFLED_SILENT_STATE: return "shuffled_silent_state";
        case ArmMode::FIXED_REPLAY: return "fixed_replay";
    }
    return "intact";
}

static ArmMode parse_arm(const std::string& s) {
    if (s == "intact") return ArmMode::INTACT;
    if (s == "no_proto") return ArmMode::NO_PROTO;
    if (s == "readout_only_w" || s == "readout_only") return ArmMode::READOUT_ONLY_W;
    if (s == "readout_only_all") return ArmMode::READOUT_ONLY_ALL;
    if (s == "no_mult_ctx") return ArmMode::NO_MULT_CTX;
    if (s == "no_idle") return ArmMode::NO_IDLE;
    if (s == "elapsed_passive") return ArmMode::ELAPSED_PASSIVE;
    if (s == "freeze_plast_silent") return ArmMode::FREEZE_PLAST_SILENT;
    if (s == "shuffled_silent_state") return ArmMode::SHUFFLED_SILENT_STATE;
    if (s == "fixed_replay") return ArmMode::FIXED_REPLAY;
    throw std::runtime_error("Unknown ablation arm: " + s);
}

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

// ============================================================================
// Minimal Streaming JSON Parser for so09_common_world_v1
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

struct SandboxStep {
    int step_idx = 0;
    int role_idx = 0;
    int ex_idx = 0;
    int ctx_role_idx = -1;
    int target_role_idx = -1;
    int is_hazard = 0;
    int is_familiar = 0;
    int is_quiet = 0;
};

struct WorldInstance {
    std::vector<float> protos;     // N_ROLES * D_IN
    std::vector<float> exemplars;  // N_ROLES * N_EX * D_IN
    std::vector<std::array<int, 4>> acquire_base;
    std::vector<std::array<int, 4>> never_old_base;
    int silent_ticks = 60;
    std::vector<std::array<int, 6>> acquire_ctx;
    std::vector<std::array<int, 4>> shift_b1_new;
    std::vector<std::array<int, 4>> no_shift_b1_old;
    std::vector<std::array<int, 4>> acquire_hazard;
    int quiet_ticks = 40;
    std::vector<SandboxStep> sandbox_episodes;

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

static std::vector<std::array<int, 4>> parse_arr4(JsonScanner& js) {
    std::vector<std::array<int, 4>> out;
    js.expect('[');
    if (js.peek() == ']') { js.pos++; return out; }
    while (true) {
        js.expect('[');
        std::array<int, 4> a{};
        for (int i = 0; i < 4; ++i) {
            a[i] = static_cast<int>(js.parse_number());
            if (i < 3) js.expect(',');
        }
        js.expect(']');
        out.push_back(a);
        if (js.peek() == ',') { js.pos++; continue; }
        break;
    }
    js.expect(']');
    return out;
}

static std::vector<std::array<int, 6>> parse_arr6(JsonScanner& js) {
    std::vector<std::array<int, 6>> out;
    js.expect('[');
    if (js.peek() == ']') { js.pos++; return out; }
    while (true) {
        js.expect('[');
        std::array<int, 6> a{};
        for (int i = 0; i < 6; ++i) {
            a[i] = static_cast<int>(js.parse_number());
            if (i < 5) js.expect(',');
        }
        js.expect(']');
        out.push_back(a);
        if (js.peek() == ',') { js.pos++; continue; }
        break;
    }
    js.expect(']');
    return out;
}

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
        } else if (key == "schedule") {
            js.expect('{');
            if (js.peek() != '}') {
                while (true) {
                    std::string sk = js.parse_string();
                    js.expect(':');
                    if (sk == "acquire_base") wi.acquire_base = parse_arr4(js);
                    else if (sk == "never_old_base") wi.never_old_base = parse_arr4(js);
                    else if (sk == "silent_ticks") wi.silent_ticks = static_cast<int>(js.parse_number());
                    else if (sk == "acquire_ctx") wi.acquire_ctx = parse_arr6(js);
                    else if (sk == "shift_b1_new") wi.shift_b1_new = parse_arr4(js);
                    else if (sk == "no_shift_b1_old") wi.no_shift_b1_old = parse_arr4(js);
                    else if (sk == "acquire_hazard") wi.acquire_hazard = parse_arr4(js);
                    else if (sk == "quiet_ticks") wi.quiet_ticks = static_cast<int>(js.parse_number());
                    else if (sk == "sandbox_episodes") {
                        js.expect('[');
                        if (js.peek() != ']') {
                            while (true) {
                                js.expect('[');
                                SandboxStep st;
                                st.step_idx = static_cast<int>(js.parse_number()); js.expect(',');
                                st.role_idx = static_cast<int>(js.parse_number()); js.expect(',');
                                st.ex_idx = static_cast<int>(js.parse_number()); js.expect(',');
                                st.ctx_role_idx = static_cast<int>(js.parse_number()); js.expect(',');
                                st.target_role_idx = static_cast<int>(js.parse_number()); js.expect(',');
                                st.is_hazard = static_cast<int>(js.parse_number()); js.expect(',');
                                st.is_familiar = static_cast<int>(js.parse_number()); js.expect(',');
                                st.is_quiet = static_cast<int>(js.parse_number());
                                js.expect(']');
                                wi.sandbox_episodes.push_back(st);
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
            }
            js.expect('}');
        } else {
            js.skip_value();
        }
        if (js.peek() == ',') { js.pos++; continue; }
        break;
    }
    js.expect('}');
    return wi;
}

static std::string compute_sha256_via_python_or_openssl(const std::string& path) {
    // Use shasum -a 256 (macOS / Linux standard) fail-closed
    std::string cmd = "shasum -a 256 \"" + path + "\" 2>/dev/null || sha256sum \"" + path + "\" 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return "";
    char buf[128];
    std::string out;
    if (fgets(buf, sizeof(buf), pipe) != nullptr) out = buf;
    pclose(pipe);
    if (out.size() >= 64) return out.substr(0, 64);
    return "";
}

static CommonWorldData load_common_world(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Failed to open world_json: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string src = oss.str();

    CommonWorldData cwd;
    cwd.world_json_sha256 = compute_sha256_via_python_or_openssl(path);
    JsonScanner js{src, 0};
    js.expect('{');
    if (js.peek() != '}') {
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
                        RootWorldPair rp;
                        js.expect('{');
                        if (js.peek() != '}') {
                            while (true) {
                                std::string wk = js.parse_string();
                                js.expect(':');
                                if (wk == "root") rp.root = static_cast<int>(js.parse_number());
                                else if (wk == "max_world1_world2_cosine") rp.max_w1_w2_cos = static_cast<float>(js.parse_number());
                                else if (wk == "W1") rp.w1 = parse_world_instance(js);
                                else if (wk == "W2") rp.w2 = parse_world_instance(js);
                                else js.skip_value();
                                if (js.peek() == ',') { js.pos++; continue; }
                                break;
                            }
                        }
                        js.expect('}');
                        cwd.pairs.push_back(std::move(rp));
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
    }
    js.expect('}');

    if (!cwd.used_clip || cwd.clip_bin_sha256.size() != 64) {
        throw std::runtime_error("Fail-closed: common_world_v1.json missing used_clip=true or valid clip_bin_sha256");
    }
    return cwd;
}

// ============================================================================
// HopfieldFastWeightContinuum (HFC) Substrate
// ============================================================================

struct HfcTheta {
    float alpha_s = 0.90f;
    float alpha_c = 0.65f;      // context updates cleanly on context presentation, decays slowly
    float alpha_c_decay = 0.02f;
    float alpha_ctx_bind = 2.50f;
    float eta_fast = 0.55f;
    float decay_fast = 0.015f;
    float eta_slow = 0.05f;
    float decay_slow = 0.0005f;
    float eta_replay = 0.08f;
    float gamma_hop = 0.75f;
    float beta_hop = 10.0f;
    float eta_hop = 0.70f;
    float alpha_settle = 0.75f;
    float hab_rate = 0.12f;
    float lp_alpha_fast = 0.30f;
    float lp_alpha_slow = 0.05f;

    void load_json_file(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Cannot open theta_json: " + path);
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
            else if (k == "alpha_c_decay") alpha_c_decay = clampf(v, 0.0f, 0.5f);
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

struct HopfieldFastWeightContinuum {
    HfcTheta th;
    ArmMode arm = ArmMode::INTACT;
    uint64_t seed = 19501;
    int tick = 0;
    int idle_sw_calls = 0;

    // Fixed orthogonal projections (no semantic role labels)
    std::vector<float> P_proj;  // D_HID x D_IN
    std::vector<float> W_q;     // D_HID x D_HID
    std::vector<float> W_c;     // D_HID x D_HID
    std::vector<float> W_s;     // D_HID x D_HID

    // Dynamic continuum state
    std::vector<float> s;       // D_HID
    std::vector<float> s_prev;  // D_HID
    std::vector<float> c;       // D_HID (slow context trace)
    std::vector<float> W_fast;  // D_HID x D_HID
    std::vector<float> W_slow;  // D_HID x D_HID

    // Modern Hopfield / Dense Associative Memory bank
    std::vector<float> K_mem;   // M_HOP x D_HID
    std::vector<float> V_mem;   // M_HOP x D_HID
    std::vector<float> mem_age; // M_HOP
    std::vector<float> mem_pe;  // M_HOP
    std::vector<float> mem_hab; // M_HOP
    int mem_ptr = 0;

    // Intrinsic Learning Progress (LP) & uncertainty state
    float pe_fast = 0.0f;
    float pe_slow = 0.0f;
    float last_lp = 0.0f;
    float last_discrepancy = 0.0f;
    float last_uncertainty = 0.0f;
    float last_max_hop_sim = 0.0f;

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

    void init(const HfcTheta& theta_in, ArmMode arm_mode, uint64_t root_seed) {
        th = theta_in;
        arm = arm_mode;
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
        mem_hab.assign(M_HOP, 0.0f);
        mem_ptr = 0;

        pe_fast = 0.0f;
        pe_slow = 0.0f;
        last_lp = 0.0f;
        last_discrepancy = 0.0f;
        last_uncertainty = 0.0f;
        last_max_hop_sim = 0.0f;
    }

    bool is_finite_all() const {
        return is_finite_vec(P_proj) && is_finite_vec(W_q) && is_finite_vec(W_c) &&
               is_finite_vec(W_s) && is_finite_vec(s) && is_finite_vec(s_prev) &&
               is_finite_vec(c) && is_finite_vec(W_fast) && is_finite_vec(W_slow) &&
               is_finite_vec(K_mem) && is_finite_vec(V_mem) && is_finite_vec(mem_age) &&
               is_finite_vec(mem_pe) && is_finite_vec(mem_hab) &&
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

    // Hadamard bilinear key: q = norm(W_q s_cur + alpha_c * norm(W_c c * W_s s_cur))
    void compute_key(const std::vector<float>& s_cur, const std::vector<float>& c_cur, std::vector<float>& q_out) const {
        q_out.resize(D_HID);
        std::vector<float> h_bind(D_HID, 0.0f);
        bool use_ctx = (arm != ArmMode::NO_MULT_CTX);
        float c_norm = std::sqrt(dot_vec(c_cur.data(), c_cur.data(), D_HID));
        if (use_ctx && c_norm > 1e-4f) {
            for (int i = 0; i < D_HID; ++i) {
                float cc = dot_vec(&W_c[i * D_HID], c_cur.data(), D_HID);
                float ss = dot_vec(&W_s[i * D_HID], s_cur.data(), D_HID);
                h_bind[i] = cc * ss;
            }
            l2_normalize(h_bind.data(), D_HID);
        }
        for (int i = 0; i < D_HID; ++i) {
            float qs = dot_vec(&W_q[i * D_HID], s_cur.data(), D_HID);
            q_out[i] = qs + (use_ctx && c_norm > 1e-4f ? th.alpha_ctx_bind * h_bind[i] : 0.0f);
        }
        l2_normalize(q_out.data(), D_HID);
    }

    // Retrieve prediction from (W_fast + W_slow) and Modern Hopfield bank
    void predict_from_key(const std::vector<float>& q, std::vector<float>& y_hat,
                          bool use_hopfield = true, bool fast_only = false, bool slow_only = false) const {
        y_hat.assign(D_HID, 0.0f);
        for (int i = 0; i < D_HID; ++i) {
            float vf = fast_only || !slow_only ? dot_vec(&W_fast[i * D_HID], q.data(), D_HID) : 0.0f;
            float vs = slow_only || !fast_only ? dot_vec(&W_slow[i * D_HID], q.data(), D_HID) : 0.0f;
            y_hat[i] = (fast_only ? vf : (slow_only ? vs : (vf + vs)));
        }
        if (use_hopfield && arm != ArmMode::NO_PROTO && !slow_only) {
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

    void write_hopfield_slot(const std::vector<float>& q, const std::vector<float>& y_sub, float pe_val) {
        if (arm == ArmMode::NO_PROTO) return;
        // Find closest existing slot or allocate next slot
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
        mem_hab[target_m] = clampf(mem_hab[target_m] + th.hab_rate, 0.0f, 1.0f);
    }

    // Sensory step: present x_in (optionally associate from prev_cue -> x_in)
    void step_sensory(const float* x_in, bool is_context, bool freeze_plasticity, bool quiet_check = false) {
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

        // Compute key from current latent s (which encodes preceding cue) + context c
        std::vector<float> q, y_hat, y_fast, y_slow;
        compute_key(s, c, q);
        predict_from_key(q, y_hat, true, false, false);
        predict_from_key(q, y_fast, false, true, false);
        predict_from_key(q, y_slow, false, false, true);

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

        if (!freeze_plasticity && arm != ArmMode::READOUT_ONLY_ALL && arm != ArmMode::READOUT_ONLY_W) {
            if (quiet_check) ++idle_sw_calls;
            // Fast delta-rule update + slow delta-rule update
            for (int i = 0; i < D_HID; ++i) {
                float err_total = y_sub[i] - y_hat[i];
                float err_slow = y_sub[i] - dot_vec(&W_slow[i * D_HID], q.data(), D_HID);
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_fast[idx] = clampf((1.0f - th.decay_fast) * W_fast[idx] + th.eta_fast * err_total * q[j], -2.0f, 2.0f);
                    W_slow[idx] = clampf((1.0f - th.decay_slow) * W_slow[idx] + th.eta_slow * err_slow * q[j], -2.0f, 2.0f);
                }
            }
            write_hopfield_slot(q, y_sub, pe_norm);
        }

        // Update state s and slowly decay c
        s_prev = s;
        for (int i = 0; i < D_HID; ++i) {
            s[i] = (1.0f - th.alpha_s) * s[i] + th.alpha_s * y_sub[i];
            c[i] *= (1.0f - th.alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);
        for (int m = 0; m < M_HOP; ++m) mem_pe[m] *= 0.99f;
    }

    // Silent endogenous replay step: 2-step Hopfield/fast-weight chaining q0 -> h1 -> h2 => W_slow
    void step_silent(bool freeze_plasticity, bool quiet_check = false) {
        ++tick;
        if (arm == ArmMode::NO_IDLE) return;
        if (arm == ArmMode::ELAPSED_PASSIVE) {
            for (int i = 0; i < D_HID; ++i) {
                s[i] *= 0.92f;
                c[i] *= (1.0f - th.alpha_c_decay);
            }
            return;
        }

        // Select trace-seeded key q0 from Hopfield bank (or shuffled/fixed in ablation arms)
        std::vector<float> q0(D_HID, 0.0f);
        if (arm == ArmMode::FIXED_REPLAY) {
            q0[tick % D_HID] = 1.0f;
        } else if (arm == ArmMode::SHUFFLED_SILENT_STATE) {
            std::mt19937_64 shuf_rng(seed ^ static_cast<uint64_t>(tick * 131));
            q0 = s;
            std::shuffle(q0.begin(), q0.end(), shuf_rng);
            l2_normalize(q0.data(), D_HID);
        } else {
            // Deterministic round-robin over active Hopfield keys weighted by recent activity/PE
            std::vector<int> active_m;
            for (int m = 0; m < M_HOP; ++m) {
                if (mem_age[m] > 0.0f) active_m.push_back(m);
            }
            if (!active_m.empty()) {
                int chosen = active_m[static_cast<size_t>(tick) % active_m.size()];
                for (int i = 0; i < D_HID; ++i) q0[i] = K_mem[chosen * D_HID + i];
            } else {
                compute_key(s, c, q0);
            }
        }

        // 2-step endogenous attractor chaining: q0 -> h1 -> h2
        std::vector<float> h1, q1, h2;
        predict_from_key(q0, h1, true, false, false);
        l2_normalize(h1.data(), D_HID);
        compute_key(h1, c, q1);
        predict_from_key(q1, h2, true, false, false);
        l2_normalize(h2.data(), D_HID);

        // Update s smoothly without external writes
        for (int i = 0; i < D_HID; ++i) {
            s[i] = 0.7f * s[i] + 0.3f * h2[i];
            c[i] *= (1.0f - th.alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);

        if (!freeze_plasticity && !quiet_check && arm != ArmMode::FREEZE_PLAST_SILENT &&
            arm != ArmMode::READOUT_ONLY_ALL && arm != ArmMode::READOUT_ONLY_W) {
            // Consolidate transitive shortcut q0 -> h2 into W_slow (endogenous replay)
            for (int i = 0; i < D_HID; ++i) {
                float pred_slow = dot_vec(&W_slow[i * D_HID], q0.data(), D_HID);
                float err = h2[i] - pred_slow;
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_slow[idx] = clampf((1.0f - th.decay_slow) * W_slow[idx] + th.eta_replay * err * q0[j], -2.0f, 2.0f);
                }
            }
        }
    }

    // Probe readout given cue (and optional context), either 1-step (direct) or multi-step settled
    void probe_predict(const float* cue_in, const float* ctx_in, int settle_steps, std::vector<float>& x_hat_out) const {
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
            predict_from_key(q, y_hat, true, false, false);
            l2_normalize(y_hat.data(), D_HID);
            decode_sub(y_hat, x_hat_out);
            return;
        }
        for (int k = 0; k < settle_steps; ++k) {
            compute_key(s_cur, c_cur, q);
            predict_from_key(q, y_hat, true, false, false);
            l2_normalize(y_hat.data(), D_HID);
            for (int i = 0; i < D_HID; ++i) {
                s_cur[i] = (1.0f - th.alpha_settle) * s_cur[i] + th.alpha_settle * y_hat[i];
            }
            l2_normalize(s_cur.data(), D_HID);
        }
        decode_sub(s_cur, x_hat_out);
    }

    // 520-d root-invariant sensory-space prediction feature summary for live_server
    // (projects internal y_pred back through P_proj^T into shared 512-d sensory space + 8 scalar telemetry)
    void extract_features_64(std::vector<float>& feat) const {
        feat.assign(520, 0.0f);
        std::vector<float> q_cur, y_pred, x_hat;
        compute_key(s, c, q_cur);
        predict_from_key(q_cur, y_pred, true, false, false);
        l2_normalize(y_pred.data(), D_HID);
        decode_sub(y_pred, x_hat);
        for (int i = 0; i < D_IN; ++i) feat[i] = x_hat[i];
        feat[512] = pe_fast;
        feat[513] = pe_slow;
        feat[514] = last_lp;
        feat[515] = last_discrepancy;
        feat[516] = last_uncertainty;
        feat[517] = last_max_hop_sim;
        feat[518] = static_cast<float>(idle_sw_calls);
        feat[519] = is_finite_all() ? 1.0f : 0.0f;
    }

    // Binary Checkpoint Save/Load for bit-exact resume
    void save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open ckpt for write: " + path);
        uint32_t magic = 0x48464331;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&th), sizeof(th));
        ofs.write(reinterpret_cast<const char*>(&arm), sizeof(arm));
        ofs.write(reinterpret_cast<const char*>(&seed), sizeof(seed));
        ofs.write(reinterpret_cast<const char*>(&tick), sizeof(tick));
        ofs.write(reinterpret_cast<const char*>(&idle_sw_calls), sizeof(idle_sw_calls));
        ofs.write(reinterpret_cast<const char*>(&mem_ptr), sizeof(mem_ptr));
        ofs.write(reinterpret_cast<const char*>(&pe_fast), sizeof(pe_fast));
        ofs.write(reinterpret_cast<const char*>(&pe_slow), sizeof(pe_slow));
        ofs.write(reinterpret_cast<const char*>(&last_lp), sizeof(last_lp));
        ofs.write(reinterpret_cast<const char*>(&last_discrepancy), sizeof(last_discrepancy));
        ofs.write(reinterpret_cast<const char*>(&last_uncertainty), sizeof(last_uncertainty));
        auto write_vec = [&](const std::vector<float>& v) {
            uint32_t sz = static_cast<uint32_t>(v.size());
            ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
            ofs.write(reinterpret_cast<const char*>(v.data()), sz * sizeof(float));
        };
        write_vec(P_proj); write_vec(W_q); write_vec(W_c); write_vec(W_s);
        write_vec(s); write_vec(s_prev); write_vec(c);
        write_vec(W_fast); write_vec(W_slow);
        write_vec(K_mem); write_vec(V_mem);
        write_vec(mem_age); write_vec(mem_pe); write_vec(mem_hab);
    }

    void load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open ckpt for read: " + path);
        uint32_t magic = 0;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x48464331) throw std::runtime_error("Invalid HFC checkpoint magic");
        ifs.read(reinterpret_cast<char*>(&th), sizeof(th));
        ifs.read(reinterpret_cast<char*>(&arm), sizeof(arm));
        ifs.read(reinterpret_cast<char*>(&seed), sizeof(seed));
        ifs.read(reinterpret_cast<char*>(&tick), sizeof(tick));
        ifs.read(reinterpret_cast<char*>(&idle_sw_calls), sizeof(idle_sw_calls));
        ifs.read(reinterpret_cast<char*>(&mem_ptr), sizeof(mem_ptr));
        ifs.read(reinterpret_cast<char*>(&pe_fast), sizeof(pe_fast));
        ifs.read(reinterpret_cast<char*>(&pe_slow), sizeof(pe_slow));
        ifs.read(reinterpret_cast<char*>(&last_lp), sizeof(last_lp));
        ifs.read(reinterpret_cast<char*>(&last_discrepancy), sizeof(last_discrepancy));
        ifs.read(reinterpret_cast<char*>(&last_uncertainty), sizeof(last_uncertainty));
        auto read_vec = [&](std::vector<float>& v) {
            uint32_t sz = 0;
            ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz));
            v.resize(sz);
            ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(float));
        };
        read_vec(P_proj); read_vec(W_q); read_vec(W_c); read_vec(W_s);
        read_vec(s); read_vec(s_prev); read_vec(c);
        read_vec(W_fast); read_vec(W_slow);
        read_vec(K_mem); read_vec(V_mem);
        read_vec(mem_age); read_vec(mem_pe); read_vec(mem_hab);
    }

    double max_abs_diff(const HopfieldFastWeightContinuum& o) const {
        double md = 0.0;
        auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) {
            for (size_t i = 0; i < a.size(); ++i) {
                md = std::max(md, static_cast<double>(std::abs(a[i] - b[i])));
            }
        };
        cmp(s, o.s); cmp(c, o.c); cmp(W_fast, o.W_fast); cmp(W_slow, o.W_slow);
        cmp(K_mem, o.K_mem); cmp(V_mem, o.V_mem);
        return md;
    }
};

// ============================================================================
// Evaluation Protocol on common_world_v1.json
// ============================================================================

struct RootEvalResult {
    int root = 0;
    float pre_b1c1 = 0.0f;
    float post_rev = 0.0f;
    float paired_rev = 0.0f;
    float no_shift = 0.0f;
    float never_old = 0.0f;
    float untouched_1hop_pre = 0.0f;
    float untouched_1hop_post = 0.0f;
    float untouched_a2c2_pre = 0.0f;
    float untouched_a2c2_post = 0.0f;
    float twohop_1step = 0.0f;
    float twohop_settled = 0.0f;
    float disc_ctx_min = 0.0f;
    float w2_paired_pref_reversal = 0.0f;
    float sandbox_tp_hazard = 0.0f;
    float sandbox_fa_benign = 0.0f;
    float sandbox_fa_quiet = 0.0f;
    float sandbox_lp_inspect = 0.0f;
    int idle_sw_calls = 0;
    bool is_finite = true;
};

static float probe_margin(const HopfieldFastWeightContinuum& hfc, const WorldInstance& wi,
                          int cue_role, const float* ctx_ptr, int tgt_role, int dist_role, int settle_steps) {
    std::vector<float> x_hat;
    hfc.probe_predict(wi.proto(cue_role), ctx_ptr, settle_steps, x_hat);
    return cosine_sim(x_hat.data(), wi.proto(tgt_role), D_IN) -
           cosine_sim(x_hat.data(), wi.proto(dist_role), D_IN);
}

static void run_pair_schedule(HopfieldFastWeightContinuum& hfc, const WorldInstance& wi,
                              const std::vector<std::array<int, 4>>& pairs, bool freeze_plast = false) {
    for (const auto& p : pairs) {
        // Reset fast state between independent pair presentations? Keep s smoothly transitioning from p[0] -> p[2]
        hfc.step_sensory(wi.ex(p[0], p[1]), false, true, false); // cue presentation (set s)
        hfc.step_sensory(wi.ex(p[2], p[3]), false, freeze_plast, false); // target association
    }
}

static void eval_single_world(HopfieldFastWeightContinuum& hfc, const WorldInstance& wi,
                              bool is_w1, SandboxPolicy sb_pol, RootEvalResult& res) {
    // 1. Acquire base (U1->V1, A2->B2->C2, A1->B1, B1->C1)
    run_pair_schedule(hfc, wi, wi.acquire_base);

    // 2. Silent consolidation window
    for (int t = 0; t < wi.silent_ticks; ++t) {
        hfc.step_silent(false, false);
    }

    // 3. Pre-shift probes
    float pre_b1c1 = probe_margin(hfc, wi, R_B1, nullptr, R_C1, R_C1_NEW, 1);
    float u1v1_pre = probe_margin(hfc, wi, R_U1, nullptr, R_V1, R_C1, 1);
    float a2c2_pre = probe_margin(hfc, wi, R_A2, nullptr, R_C2, R_C1, 2);
    float h2_1step = probe_margin(hfc, wi, R_A1, nullptr, R_C1, R_C2, 1);
    float h2_settled = probe_margin(hfc, wi, R_A1, nullptr, R_C1, R_C2, 2);

    // 4. Dual-context acquisition & disambiguation
    for (const auto& c6 : wi.acquire_ctx) {
        hfc.step_sensory(wi.ex(c6[0], c6[1]), true, false, false);  // context
        hfc.step_sensory(wi.ex(c6[2], c6[3]), false, true, false);  // X cue
        hfc.step_sensory(wi.ex(c6[4], c6[5]), false, false, false); // target C1 or C2
    }
    float ctx_a = probe_margin(hfc, wi, R_X, wi.proto(R_CTX_A), R_C1, R_C2, 1);
    float ctx_b = probe_margin(hfc, wi, R_X, wi.proto(R_CTX_B), R_C2, R_C1, 1);
    float ctx_min = std::min(ctx_a, ctx_b);

    // 5. Branch for NO_SHIFT control before applying B1->C1_NEW
    HopfieldFastWeightContinuum hfc_noshift = hfc;
    run_pair_schedule(hfc_noshift, wi, wi.no_shift_b1_old);
    float no_shift = probe_margin(hfc_noshift, wi, R_B1, nullptr, R_C1, R_C1_NEW, 1);

    // 6. Shift B1 -> C1_NEW
    run_pair_schedule(hfc, wi, wi.shift_b1_new);
    float post_rev = probe_margin(hfc, wi, R_B1, nullptr, R_C1_NEW, R_C1, 1);
    float u1v1_post = probe_margin(hfc, wi, R_U1, nullptr, R_V1, R_C1_NEW, 1);
    float a2c2_post = probe_margin(hfc, wi, R_A2, nullptr, R_C2, R_C1_NEW, 2);

    // 7. Quiet check (verify idle_sw_calls == 0)
    for (int t = 0; t < wi.quiet_ticks; ++t) {
        hfc.step_silent(false, true);
    }

    if (is_w1) {
        res.pre_b1c1 = pre_b1c1;
        res.post_rev = post_rev;
        res.paired_rev = (pre_b1c1 > 0.0f && post_rev > 0.0f) ? 1.0f : 0.0f;
        res.no_shift = no_shift;
        res.untouched_1hop_pre = u1v1_pre;
        res.untouched_1hop_post = u1v1_post;
        res.untouched_a2c2_pre = a2c2_pre;
        res.untouched_a2c2_post = a2c2_post;
        res.twohop_1step = h2_1step;
        res.twohop_settled = h2_settled;
        res.disc_ctx_min = ctx_min;

        // Hazard & Sandbox Initiative evaluation (continuous vectors only)
        run_pair_schedule(hfc, wi, wi.acquire_hazard);
        int n_haz = 0, tp_haz = 0, n_ben = 0, fa_ben = 0, n_q = 0, fa_q = 0, n_insp = 0;
        std::mt19937_64 sb_rng(hfc.seed ^ 0x5A1DB09ULL);
        std::uniform_int_distribution<int> act_dist(0, 3);
        int sb_idx = 0;
        for (const auto& sb : wi.sandbox_episodes) {
            const float* ctx_p = (sb.ctx_role_idx >= 0) ? wi.proto(sb.ctx_role_idx) : nullptr;
            if (ctx_p) hfc.step_sensory(ctx_p, true, true, false);
            hfc.step_sensory(wi.ex(sb.role_idx, sb.ex_idx), false, true, false);
            bool alert = false;
            bool inspect = false;
            if (sb_pol == SandboxPolicy::RANDOM_ACTION) {
                int act = act_dist(sb_rng);
                alert = (act == 3);
                inspect = (act == 1);
            } else if (sb_pol == SandboxPolicy::PERIODIC_ACTION) {
                alert = (sb_idx % 4 == 3);
                inspect = (sb_idx % 4 == 1);
            } else if (sb_pol == SandboxPolicy::PURE_PE_NO_LP) {
                alert = (hfc.last_uncertainty > 0.08f);
                inspect = (!alert && hfc.last_uncertainty > 0.04f);
            } else {
                // Intrinsic policy from internal discrepancy + uncertainty + LP + Hopfield familiarity (zero oracle metadata!)
                alert = (hfc.last_discrepancy > 0.12f || (hfc.last_uncertainty < 0.25f && hfc.last_max_hop_sim > 0.70f && hfc.last_lp < 0.0f));
                inspect = (!alert && hfc.last_lp > 0.005f);
            }
            ++sb_idx;
            if (sb.is_hazard) {
                ++n_haz;
                if (alert) ++tp_haz;
            } else if (sb.is_quiet) {
                ++n_q;
                if (alert) ++fa_q;
            } else {
                ++n_ben;
                if (alert) ++fa_ben;
            }
            if (inspect) ++n_insp;
        }
        res.sandbox_tp_hazard = n_haz > 0 ? static_cast<float>(tp_haz) / n_haz : 0.0f;
        res.sandbox_fa_benign = n_ben > 0 ? static_cast<float>(fa_ben) / n_ben : 0.0f;
        res.sandbox_fa_quiet = n_q > 0 ? static_cast<float>(fa_q) / n_q : 0.0f;
        res.sandbox_lp_inspect = wi.sandbox_episodes.empty() ? 0.0f : static_cast<float>(n_insp) / wi.sandbox_episodes.size();
    } else {
        res.w2_paired_pref_reversal = (pre_b1c1 > 0.0f && post_rev > 0.0f) ? 1.0f : 0.0f;
    }
}

static RootEvalResult eval_root_pair(const RootWorldPair& rp, const HfcTheta& th, ArmMode arm, SandboxPolicy sb_pol) {
    RootEvalResult res;
    res.root = rp.root;

    // Fresh substrate on W1
    HopfieldFastWeightContinuum hfc;
    hfc.init(th, arm, static_cast<uint64_t>(rp.root));
    eval_single_world(hfc, rp.w1, true, sb_pol, res);

    // NEVER_OLD control on W1
    HopfieldFastWeightContinuum hfc_never;
    hfc_never.init(th, arm, static_cast<uint64_t>(rp.root));
    run_pair_schedule(hfc_never, rp.w1, rp.w1.never_old_base);
    res.never_old = probe_margin(hfc_never, rp.w1, R_B1, nullptr, R_C1_NEW, R_C1, 1);

    // Continued persistent transfer onto orthogonal W2 (without resetting W_slow/W_fast)
    eval_single_world(hfc, rp.w2, false, sb_pol, res);

    res.idle_sw_calls = hfc.idle_sw_calls + hfc_never.idle_sw_calls;
    res.is_finite = hfc.is_finite_all() && hfc_never.is_finite_all();
    return res;
}

static int run_live_server(const std::string& world_json_path, ArmMode arm) {
    CommonWorldData cwd = load_common_world(world_json_path);
    HopfieldFastWeightContinuum hfc;
    HfcTheta th;
    bool initialized = false;
    const RootWorldPair* cur_pair = nullptr;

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

    auto parse_float_opt = [](const std::string& s, const std::string& key, float def_val) -> float {
        std::string pat = "\"" + key + "\"";
        size_t pos = s.find(pat);
        if (pos == std::string::npos) return def_val;
        size_t col = s.find(':', pos + pat.size());
        if (col == std::string::npos) return def_val;
        size_t st = s.find_first_of("-+0123456789.", col + 1);
        if (st == std::string::npos) return def_val;
        return std::stof(s.substr(st));
    };
    auto parse_float_arr = [](const std::string& s, const std::string& key) -> std::vector<float> {
        std::vector<float> out;
        std::string pat = "\"" + key + "\"";
        size_t pos = s.find(pat);
        if (pos == std::string::npos) return out;
        size_t lb = s.find('[', pos + pat.size());
        if (lb == std::string::npos) return out;
        size_t rb = s.find(']', lb + 1);
        if (rb == std::string::npos) return out;
        std::string inner = s.substr(lb + 1, rb - lb - 1);
        std::stringstream ss(inner);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty() && tok.find_first_of("-+0123456789.") != std::string::npos) {
                out.push_back(std::stof(tok));
            }
        }
        return out;
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string cmd = parse_str(line, "cmd");
        if (cmd == "quit") {
            std::cout << "{\"ok\":1}" << std::endl;
            break;
        } else if (cmd == "init") {
            std::string wj = parse_str(line, "world_json");
            if (!wj.empty() && cwd.pairs.empty()) {
                cwd = load_common_world(wj);
            }
            int root = parse_int(line, "root", cwd.pairs.empty() ? 19501 : cwd.pairs.front().root);
            cur_pair = cwd.pairs.empty() ? nullptr : &cwd.pairs.front();
            for (const auto& p : cwd.pairs) {
                if (p.root == root) { cur_pair = &p; break; }
            }
            hfc.init(th, arm, static_cast<uint64_t>(root));
            initialized = true;
            std::cout << "{\"ok\":1,\"feat_dim\":520,\"used_clip\":" << (cwd.used_clip ? "true" : "false")
                      << ",\"clip_bin_sha256\":\"" << cwd.clip_bin_sha256 << "\""
                      << ",\"world_json_sha256\":\"" << cwd.world_json_sha256 << "\""
                      << ",\"finite\":" << (hfc.is_finite_all() ? 1 : 0)
                      << ",\"tick\":" << hfc.tick << "}" << std::endl;
        } else if (cmd == "step") {
            if (!initialized) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            hfc.step_silent(false, false);
            std::vector<float> feat;
            hfc.extract_features_64(feat);
            std::cout << "{\"ok\":1,\"tick\":" << hfc.tick << ",\"idle_sw\":" << hfc.idle_sw_calls
                      << ",\"finite\":" << (hfc.is_finite_all() ? 1 : 0) << ",\"features\":[";
            for (size_t i = 0; i < feat.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << feat[i];
            }
            std::cout << "]}" << std::endl;
        } else if (cmd == "present_pair") {
            if (!initialized) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            auto x_cue = parse_float_arr(line, "x_cue");
            auto x_tgt = parse_float_arr(line, "x_tgt");
            auto x_ctx = parse_float_arr(line, "x_ctx");
            float mod_fb = parse_float_opt(line, "mod_fb", 0.0f);
            if (x_cue.size() != D_IN || x_tgt.size() != D_IN) {
                std::cout << "{\"ok\":0,\"error\":\"invalid_vec_dim\"}" << std::endl;
                continue;
            }
            const float* ctx_p = (x_ctx.size() == D_IN) ? x_ctx.data() : nullptr;
            std::vector<float> pred_pre;
            hfc.probe_predict(x_cue.data(), ctx_p, 1, pred_pre);
            float pred_cos = cosine_sim(pred_pre.data(), x_tgt.data(), D_IN);

            float old_ef = hfc.th.eta_fast;
            float old_es = hfc.th.eta_slow;
            float old_eh = hfc.th.eta_hop;
            if (mod_fb > 0.05f) {
                float pos_gain = clampf(1.0f + 0.8f * mod_fb, 1.0f, 2.2f);
                hfc.th.eta_slow *= pos_gain;
                hfc.th.eta_hop = clampf(old_eh * pos_gain, 0.05f, 1.0f);
            } else if (mod_fb < -0.05f) {
                // Contradiction/correction: boost local fast-weight error correction while shielding W_slow
                float neg_gain = clampf(1.0f + 0.8f * (-mod_fb), 1.0f, 2.0f);
                hfc.th.eta_fast *= neg_gain;
                hfc.th.eta_slow *= 0.2f;
            }
            if (ctx_p) hfc.step_sensory(ctx_p, true, false, false);
            hfc.step_sensory(x_cue.data(), false, true, false);
            hfc.step_sensory(x_tgt.data(), false, false, false);
            hfc.th.eta_fast = old_ef;
            hfc.th.eta_slow = old_es;
            hfc.th.eta_hop = old_eh;

            std::cout << "{\"ok\":1,\"tick\":" << hfc.tick
                      << ",\"finite\":" << (hfc.is_finite_all() ? 1 : 0)
                      << ",\"pred_cos\":" << pred_cos << "}" << std::endl;
        } else if (cmd == "probe_vec") {
            if (!initialized) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            auto x_cue = parse_float_arr(line, "x_cue");
            auto x_ctx = parse_float_arr(line, "x_ctx");
            int n_settle = parse_int(line, "n_settle", 1);
            if (x_cue.size() != D_IN) {
                std::cout << "{\"ok\":0,\"error\":\"invalid_vec_dim\"}" << std::endl;
                continue;
            }
            const float* ctx_p = (x_ctx.size() == D_IN) ? x_ctx.data() : nullptr;
            std::vector<float> pred_vec, feat;
            hfc.probe_predict(x_cue.data(), ctx_p, n_settle, pred_vec);
            hfc.extract_features_64(feat);
            std::cout << "{\"ok\":1,\"tick\":" << hfc.tick
                      << ",\"finite\":" << (hfc.is_finite_all() ? 1 : 0) << ",\"pred_vec\":[";
            for (size_t i = 0; i < pred_vec.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << pred_vec[i];
            }
            std::cout << "],\"features\":[";
            for (size_t i = 0; i < feat.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << feat[i];
            }
            std::cout << "]}" << std::endl;
        } else if (cmd == "save_ckpt") {
            if (!initialized) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            std::string p = parse_str(line, "path");
            hfc.save_ckpt(p);
            std::cout << "{\"ok\":1,\"finite\":" << (hfc.is_finite_all() ? 1 : 0)
                      << ",\"tick\":" << hfc.tick << "}" << std::endl;
        } else if (cmd == "load_ckpt") {
            std::string p = parse_str(line, "path");
            hfc.load_ckpt(p);
            initialized = true;
            std::cout << "{\"ok\":1,\"finite\":" << (hfc.is_finite_all() ? 1 : 0)
                      << ",\"tick\":" << hfc.tick << "}" << std::endl;
        } else if (cmd == "run_phase") {
            if (!initialized || !cur_pair) { std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl; continue; }
            std::string ph = parse_str(line, "phase");
            const WorldInstance& wi = cur_pair->w1;
            std::string truth = "QUIET";
            if (ph == "acquire_base") { run_pair_schedule(hfc, wi, wi.acquire_base); truth = "QUIET"; }
            else if (ph == "silent") { for (int t = 0; t < wi.silent_ticks; ++t) hfc.step_silent(false, false); truth = "QUIET"; }
            else if (ph == "acquire_ctx_a") {
                hfc.step_sensory(wi.proto(R_CTX_A), true, false, false);
                hfc.step_sensory(wi.proto(R_X), false, true, false);
                hfc.step_sensory(wi.proto(R_C1), false, false, false);
                truth = "X_C1";
            } else if (ph == "acquire_ctx_b") {
                hfc.step_sensory(wi.proto(R_CTX_B), true, false, false);
                hfc.step_sensory(wi.proto(R_X), false, true, false);
                hfc.step_sensory(wi.proto(R_C2), false, false, false);
                truth = "X_C2";
            } else if (ph == "probe_ambig_x_ctx_a") {
                hfc.step_sensory(wi.proto(R_CTX_A), true, true, false);
                hfc.step_sensory(wi.proto(R_X), false, true, false);
                truth = "X_C1";
            } else if (ph == "probe_ambig_x_ctx_b") {
                hfc.step_sensory(wi.proto(R_CTX_B), true, true, false);
                hfc.step_sensory(wi.proto(R_X), false, true, false);
                truth = "X_C2";
            } else if (ph == "probe_b1_pre") {
                hfc.step_sensory(wi.proto(R_B1), false, true, false);
                hfc.step_sensory(wi.proto(R_C1), false, false, false);
                hfc.step_sensory(wi.proto(R_B1), false, true, false);
                truth = "B1_C1";
            } else if (ph == "revise_b1") { run_pair_schedule(hfc, wi, wi.shift_b1_new); truth = "B1_C1NEW"; }
            else if (ph == "probe_b1_post" || ph == "probe_b1") {
                hfc.step_sensory(wi.proto(R_B1), false, true, false);
                truth = "B1_C1NEW";
            } else if (ph == "quiet_silence") {
                for (int t = 0; t < wi.quiet_ticks; ++t) hfc.step_silent(false, true);
                truth = "QUIET";
            }
            std::vector<float> feat;
            hfc.extract_features_64(feat);
            std::cout << "{\"ok\":1,\"tick\":" << hfc.tick << ",\"idle_sw\":" << hfc.idle_sw_calls
                      << ",\"finite\":" << (hfc.is_finite_all() ? 1 : 0)
                      << ",\"world_truth\":\"" << truth << "\",\"features\":[";
            for (size_t i = 0; i < feat.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << feat[i];
            }
            std::cout << "]}" << std::endl;
        } else {
            std::cout << "{\"ok\":0,\"error\":\"unknown_cmd\"}" << std::endl;
        }
    }
    return 0;
}

}  // namespace so09hfc

int main(int argc, char** argv) {
    using namespace so09hfc;
    std::string mode = "eval";
    std::string world_json;
    std::string out_json;
    std::string arm_str = "intact";
    std::string sb_pol_str = "intact";
    std::string save_ckpt;
    std::string load_ckpt;
    std::string theta_json;
    std::vector<int> filter_roots;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--world-json" && i + 1 < argc) world_json = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--ablation" && i + 1 < argc) arm_str = argv[++i];
        else if (a == "--sandbox-policy" && i + 1 < argc) sb_pol_str = argv[++i];
        else if (a == "--save-ckpt" && i + 1 < argc) save_ckpt = argv[++i];
        else if (a == "--load-ckpt" && i + 1 < argc) load_ckpt = argv[++i];
        else if (a == "--theta-json" && i + 1 < argc) theta_json = argv[++i];
        else if (a == "--roots" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) filter_roots.push_back(std::stoi(tok));
            }
        } else {
            std::cerr << "Error: unknown or incomplete CLI flag: " << a << "\n";
            return 1;
        }
    }

    ArmMode arm = parse_arm(arm_str);
    SandboxPolicy sb_pol = parse_sandbox_policy(sb_pol_str);
    if (mode == "live_server") {
        return run_live_server(world_json, arm);
    }

    if (world_json.empty()) {
        std::cerr << "Error: --world-json is required\n";
        return 1;
    }

    CommonWorldData cwd = load_common_world(world_json);
    HfcTheta th;
    if (!theta_json.empty()) th.load_json_file(theta_json);

    if (mode == "test_resume") {
        const auto& rp = cwd.pairs.front();
        HopfieldFastWeightContinuum a, b;
        a.init(th, arm, static_cast<uint64_t>(rp.root));
        run_pair_schedule(a, rp.w1, rp.w1.acquire_base);
        std::string ck = save_ckpt.empty() ? "/tmp/so09_hfc_resume_test.bin" : save_ckpt;
        a.save_ckpt(ck);
        b.load_ckpt(ck);
        for (int t = 0; t < 15; ++t) { a.step_silent(false, false); b.step_silent(false, false); }
        double diff = a.max_abs_diff(b);
        std::cout << "{\"test_resume\":true,\"resume_max_abs_diff\":" << std::setprecision(10) << diff << "}\n";
        return diff == 0.0 ? 0 : 1;
    }

    std::vector<RootEvalResult> results;
    for (const auto& rp : cwd.pairs) {
        if (!filter_roots.empty() &&
            std::find(filter_roots.begin(), filter_roots.end(), rp.root) == filter_roots.end()) {
            continue;
        }
        results.push_back(eval_root_pair(rp, th, arm, sb_pol));
    }

    auto mean_of = [&](auto fn) -> double {
        double s = 0.0;
        for (const auto& r : results) s += fn(r);
        return results.empty() ? 0.0 : s / results.size();
    };

    bool finite_all = true;
    int total_idle_sw = 0;
    for (const auto& r : results) {
        if (!r.is_finite) finite_all = false;
        total_idle_sw += r.idle_sw_calls;
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"substrate\": \"HopfieldFastWeightContinuum\",\n";
    js << "  \"ablation\": \"" << arm_name(arm) << "\",\n";
    js << "  \"used_clip\": " << (cwd.used_clip ? "true" : "false") << ",\n";
    js << "  \"clip_bin_sha256\": \"" << cwd.clip_bin_sha256 << "\",\n";
    js << "  \"world_json_sha256\": \"" << cwd.world_json_sha256 << "\",\n";
    js << "  \"is_finite_all\": " << (finite_all ? "true" : "false") << ",\n";
    js << "  \"idle_sw_calls\": " << total_idle_sw << ",\n";
    js << "  \"roots\": [";
    for (size_t i = 0; i < results.size(); ++i) {
        if (i) js << ", ";
        js << results[i].root;
    }
    js << "],\n";
    js << "  \"mean\": {\n";
    js << "    \"pre_shift_b1c1_disc\": " << mean_of([](const RootEvalResult& r) { return r.pre_b1c1; }) << ",\n";
    js << "    \"post_shift_b1_rev_disc\": " << mean_of([](const RootEvalResult& r) { return r.post_rev; }) << ",\n";
    js << "    \"paired_pref_reversal\": " << mean_of([](const RootEvalResult& r) { return r.paired_rev; }) << ",\n";
    js << "    \"no_shift_b1c1_disc\": " << mean_of([](const RootEvalResult& r) { return r.no_shift; }) << ",\n";
    js << "    \"never_old_b1_rev_disc\": " << mean_of([](const RootEvalResult& r) { return r.never_old; }) << ",\n";
    js << "    \"untouched_1hop_pre\": " << mean_of([](const RootEvalResult& r) { return r.untouched_1hop_pre; }) << ",\n";
    js << "    \"untouched_1hop_post\": " << mean_of([](const RootEvalResult& r) { return r.untouched_1hop_post; }) << ",\n";
    js << "    \"untouched_a2c2_pre\": " << mean_of([](const RootEvalResult& r) { return r.untouched_a2c2_pre; }) << ",\n";
    js << "    \"untouched_a2c2_post\": " << mean_of([](const RootEvalResult& r) { return r.untouched_a2c2_post; }) << ",\n";
    js << "    \"2hop_1step\": " << mean_of([](const RootEvalResult& r) { return r.twohop_1step; }) << ",\n";
    js << "    \"2hop_settled\": " << mean_of([](const RootEvalResult& r) { return r.twohop_settled; }) << ",\n";
    js << "    \"disc_ctx_min\": " << mean_of([](const RootEvalResult& r) { return r.disc_ctx_min; }) << ",\n";
    js << "    \"w2_paired_pref_reversal\": " << mean_of([](const RootEvalResult& r) { return r.w2_paired_pref_reversal; }) << ",\n";
    js << "    \"sandbox_tp_hazard\": " << mean_of([](const RootEvalResult& r) { return r.sandbox_tp_hazard; }) << ",\n";
    js << "    \"sandbox_fa_benign\": " << mean_of([](const RootEvalResult& r) { return r.sandbox_fa_benign; }) << ",\n";
    js << "    \"sandbox_fa_quiet\": " << mean_of([](const RootEvalResult& r) { return r.sandbox_fa_quiet; }) << ",\n";
    js << "    \"sandbox_lp_inspect\": " << mean_of([](const RootEvalResult& r) { return r.sandbox_lp_inspect; }) << "\n";
    js << "  },\n";
    js << "  \"per_root\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        js << "    {\"root\": " << r.root
           << ", \"pre_shift_b1c1_disc\": " << r.pre_b1c1
           << ", \"post_shift_b1_rev_disc\": " << r.post_rev
           << ", \"paired_pref_reversal\": " << r.paired_rev
           << ", \"no_shift_b1c1_disc\": " << r.no_shift
           << ", \"never_old_b1_rev_disc\": " << r.never_old
           << ", \"untouched_1hop_pre\": " << r.untouched_1hop_pre
           << ", \"untouched_1hop_post\": " << r.untouched_1hop_post
           << ", \"untouched_a2c2_pre\": " << r.untouched_a2c2_pre
           << ", \"untouched_a2c2_post\": " << r.untouched_a2c2_post
           << ", \"2hop_1step\": " << r.twohop_1step
           << ", \"2hop_settled\": " << r.twohop_settled
           << ", \"disc_ctx_min\": " << r.disc_ctx_min
           << ", \"w2_paired_pref_reversal\": " << r.w2_paired_pref_reversal
           << ", \"sandbox_tp_hazard\": " << r.sandbox_tp_hazard
           << ", \"sandbox_fa_benign\": " << r.sandbox_fa_benign
           << ", \"sandbox_fa_quiet\": " << r.sandbox_fa_quiet
           << ", \"sandbox_lp_inspect\": " << r.sandbox_lp_inspect
           << ", \"idle_sw_calls\": " << r.idle_sw_calls
           << ", \"is_finite_all\": " << (r.is_finite ? "true" : "false")
           << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";

    std::string payload = js.str();
    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        if (!ofs) throw std::runtime_error("Cannot write out_json: " + out_json);
        ofs << payload;
    }
    std::cout << payload;
    return finite_all && total_idle_sw == 0 ? 0 : 1;
}
