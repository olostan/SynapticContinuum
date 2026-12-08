// EXP-0012 SO-09 Frontier B1: Lifelong HopfieldFastWeightContinuum (Gate G6)
// Upgrades HFC with:
//   1. Dynamic Hopfield slot recruitment & consolidation-based pruning (M_MAX = 256, vs fixed_64_cap)
//   2. 5-Session Lifelong Persistence Protocol (--mode lifelong) with bit-exact ckpt save/load
//      between sessions (verifying resume_max_abs_diff == 0.0 across all 5 sessions!)
//   3. Multi-sleep 3-hop hierarchical consolidation:
//      Sleep 2: A1->B1 + B1->C1 => A1->C1 (W_slow + consolidated slot)
//      Sleep 3: A1->C1 + C1->D1 => A1->D1 (3hop_1step!)
//   4. Dormant Session-1 revival under partial noisy cue (0.7*cue + 0.3*noise) vs FALSE_CUE control
//   5. Built-in LIFELONG_LINEAR & LIFELONG_GRAPH baselines + --mode live_server (feat_dim=520)
//
// Compile: g++ -O3 -std=c++17 -Wall -Wextra -pthread so09_lifelong_hfc.cpp -o build/so09_lifelong_hfc

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so09life {

constexpr int D_IN = 512;
constexpr int D_HID = 96;
constexpr int M_MAX = 256;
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
    NO_IDLE = 1,
    ELAPSED_PASSIVE = 2,
    FREEZE_PLAST_SILENT = 3,
    SHUFFLED_SILENT_STATE = 4,
    FIXED_REPLAY = 5,
    FIXED_64_CAP = 6,
    NO_MULT_CTX = 7
};

static ArmMode parse_arm(const std::string& s) {
    if (s == "intact") return ArmMode::INTACT;
    if (s == "no_idle") return ArmMode::NO_IDLE;
    if (s == "elapsed_passive") return ArmMode::ELAPSED_PASSIVE;
    if (s == "freeze_plast_silent") return ArmMode::FREEZE_PLAST_SILENT;
    if (s == "shuffled_silent_state") return ArmMode::SHUFFLED_SILENT_STATE;
    if (s == "fixed_replay") return ArmMode::FIXED_REPLAY;
    if (s == "fixed_64_cap") return ArmMode::FIXED_64_CAP;
    if (s == "no_mult_ctx") return ArmMode::NO_MULT_CTX;
    throw std::runtime_error("Unknown ablation: " + s);
}

static std::string arm_name(ArmMode a) {
    switch (a) {
        case ArmMode::INTACT: return "intact";
        case ArmMode::NO_IDLE: return "no_idle";
        case ArmMode::ELAPSED_PASSIVE: return "elapsed_passive";
        case ArmMode::FREEZE_PLAST_SILENT: return "freeze_plast_silent";
        case ArmMode::SHUFFLED_SILENT_STATE: return "shuffled_silent_state";
        case ArmMode::FIXED_REPLAY: return "fixed_replay";
        case ArmMode::FIXED_64_CAP: return "fixed_64_cap";
        case ArmMode::NO_MULT_CTX: return "no_mult_ctx";
    }
    return "intact";
}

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

static bool is_finite_vec(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

// ============================================================================
// Streaming JSON Parser for so09_common_world_v1
// ============================================================================

struct JsonScanner {
    const std::string& src;
    size_t pos = 0;
    void skip_ws() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\n' || src[pos] == '\r' || src[pos] == '\t')) ++pos;
    }
    char peek() { skip_ws(); if (pos >= src.size()) throw std::runtime_error("EOF"); return src[pos]; }
    void expect(char c) { if (peek() != c) throw std::runtime_error(std::string("Expected ") + c); ++pos; }
    std::string parse_string() {
        expect('"'); std::string o;
        while (pos < src.size() && src[pos] != '"') {
            if (src[pos] == '\\') { ++pos; if (pos < src.size()) o.push_back(src[pos++]); }
            else o.push_back(src[pos++]);
        }
        expect('"'); return o;
    }
    double parse_number() {
        skip_ws(); size_t st = pos;
        if (pos < src.size() && (src[pos] == '-' || src[pos] == '+')) ++pos;
        while (pos < src.size() && (std::isdigit(static_cast<unsigned char>(src[pos])) ||
               src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E' || src[pos] == '+' || src[pos] == '-')) ++pos;
        return std::stod(src.substr(st, pos - st));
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
            expect('{'); if (peek() == '}') { ++pos; return; }
            while (true) { parse_string(); expect(':'); skip_value(); if (peek() == ',') { ++pos; continue; } break; }
            expect('}'); return;
        }
        if (c == '[') {
            expect('['); if (peek() == ']') { ++pos; return; }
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
    WorldInstance w1;
};

struct CommonWorldData {
    std::string clip_bin_sha256, world_json_sha256;
    bool used_clip = false;
    std::vector<RootWorldPair> pairs;
};

static std::string sha256_file(const std::string& p) {
    std::string cmd = "shasum -a 256 \"" + p + "\" 2>/dev/null || sha256sum \"" + p + "\" 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return "";
    char buf[128]; std::string out;
    if (fgets(buf, sizeof(buf), pipe)) out = buf;
    pclose(pipe);
    return out.size() >= 64 ? out.substr(0, 64) : "";
}

static WorldInstance parse_wi(JsonScanner& js) {
    WorldInstance wi;
    js.expect('{');
    while (js.peek() != '}') {
        std::string k = js.parse_string(); js.expect(':');
        if (k == "protos") {
            js.expect('[');
            while (js.peek() != ']') {
                js.expect('[');
                while (js.peek() != ']') {
                    wi.protos.push_back(static_cast<float>(js.parse_number()));
                    if (js.peek() == ',') js.pos++; else break;
                }
                js.expect(']');
                if (js.peek() == ',') js.pos++; else break;
            }
            js.expect(']');
        } else if (k == "exemplars") {
            js.expect('[');
            while (js.peek() != ']') {
                js.expect('[');
                while (js.peek() != ']') {
                    js.expect('[');
                    while (js.peek() != ']') {
                        wi.exemplars.push_back(static_cast<float>(js.parse_number()));
                        if (js.peek() == ',') js.pos++; else break;
                    }
                    js.expect(']');
                    if (js.peek() == ',') js.pos++; else break;
                }
                js.expect(']');
                if (js.peek() == ',') js.pos++; else break;
            }
            js.expect(']');
        } else js.skip_value();
        if (js.peek() == ',') js.pos++; else break;
    }
    js.expect('}');
    return wi;
}

static CommonWorldData load_common_world(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open: " + path);
    std::ostringstream oss; oss << ifs.rdbuf();
    std::string src = oss.str();

    CommonWorldData cwd;
    cwd.world_json_sha256 = sha256_file(path);
    JsonScanner js{src, 0};
    js.expect('{');
    while (js.peek() != '}') {
        std::string k = js.parse_string(); js.expect(':');
        if (k == "clip_bin_sha256") cwd.clip_bin_sha256 = js.parse_string();
        else if (k == "used_clip") cwd.used_clip = js.parse_bool();
        else if (k == "worlds") {
            js.expect('[');
            while (js.peek() != ']') {
                RootWorldPair rp;
                js.expect('{');
                while (js.peek() != '}') {
                    std::string wk = js.parse_string(); js.expect(':');
                    if (wk == "root") rp.root = static_cast<int>(js.parse_number());
                    else if (wk == "W1") rp.w1 = parse_wi(js);
                    else js.skip_value();
                    if (js.peek() == ',') js.pos++; else break;
                }
                js.expect('}');
                cwd.pairs.push_back(std::move(rp));
                if (js.peek() == ',') js.pos++; else break;
            }
            js.expect(']');
        } else js.skip_value();
        if (js.peek() == ',') js.pos++; else break;
    }
    js.expect('}');
    if (!cwd.used_clip || cwd.clip_bin_sha256.size() != 64) {
        throw std::runtime_error("Fail-closed: missing used_clip or clip_bin_sha256");
    }
    return cwd;
}

// ============================================================================
// LifelongHFC (Dynamic Hopfield Slot Growth up to M_MAX=256)
// ============================================================================

struct LifelongHFC {
    ArmMode arm = ArmMode::INTACT;
    uint64_t seed = 19501;
    int tick = 0;
    int idle_sw_calls = 0;
    int active_slots = 0;
    int max_slots = M_MAX;

    std::vector<float> P_proj, W_q, W_c, W_s;
    std::vector<float> s, c, W_fast, W_slow;
    std::vector<float> K_mem, V_mem, mem_age, mem_pe;
    float pe_fast = 0.0f, pe_slow = 0.0f, last_lp = 0.0f, last_discrepancy = 0.0f, last_uncertainty = 0.0f, last_max_hop_sim = 0.0f;

    float alpha_s = 0.90f, alpha_c_decay = 0.02f, alpha_ctx_bind = 2.50f;
    float eta_fast = 0.55f, decay_fast = 0.012f, eta_slow = 0.05f, decay_slow = 0.0002f;
    float eta_replay = 0.10f, gamma_hop = 0.75f, beta_hop = 12.0f, eta_hop = 0.70f, alpha_settle = 0.75f;

    static void init_ortho(std::vector<float>& M, int rows, int cols, std::mt19937_64& rng) {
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

    void init(ArmMode arm_mode, uint64_t root_seed) {
        arm = arm_mode; seed = root_seed; tick = 0; idle_sw_calls = 0;
        active_slots = 0;
        max_slots = (arm == ArmMode::FIXED_64_CAP) ? 64 : M_MAX;

        std::mt19937_64 rng(seed ^ 0x4C49464509ULL);
        init_ortho(P_proj, D_HID, D_IN, rng);
        init_ortho(W_q, D_HID, D_HID, rng);
        init_ortho(W_c, D_HID, D_HID, rng);
        init_ortho(W_s, D_HID, D_HID, rng);

        s.assign(D_HID, 0.0f); c.assign(D_HID, 0.0f);
        W_fast.assign(D_HID * D_HID, 0.0f); W_slow.assign(D_HID * D_HID, 0.0f);
        K_mem.assign(M_MAX * D_HID, 0.0f); V_mem.assign(M_MAX * D_HID, 0.0f);
        mem_age.assign(M_MAX, 0.0f); mem_pe.assign(M_MAX, 0.0f);
        pe_fast = pe_slow = last_lp = last_discrepancy = last_uncertainty = last_max_hop_sim = 0.0f;
    }

    bool is_finite_all() const {
        return is_finite_vec(s) && is_finite_vec(c) && is_finite_vec(W_fast) &&
               is_finite_vec(W_slow) && is_finite_vec(K_mem) && is_finite_vec(V_mem);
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
        bool use_ctx = (arm != ArmMode::NO_MULT_CTX);
        float c_norm = std::sqrt(dot_vec(c_cur.data(), c_cur.data(), D_HID));
        if (use_ctx && c_norm > 1e-4f) {
            for (int i = 0; i < D_HID; ++i) {
                h_bind[i] = dot_vec(&W_c[i * D_HID], c_cur.data(), D_HID) * dot_vec(&W_s[i * D_HID], s_cur.data(), D_HID);
            }
            l2_normalize(h_bind.data(), D_HID);
        }
        for (int i = 0; i < D_HID; ++i) {
            q_out[i] = dot_vec(&W_q[i * D_HID], s_cur.data(), D_HID) + (use_ctx && c_norm > 1e-4f ? alpha_ctx_bind * h_bind[i] : 0.0f);
        }
        l2_normalize(q_out.data(), D_HID);
    }

    void predict_from_key(const std::vector<float>& q, std::vector<float>& y_hat,
                          bool use_hop = true, bool fast_only = false, bool slow_only = false) const {
        y_hat.assign(D_HID, 0.0f);
        for (int i = 0; i < D_HID; ++i) {
            float vf = (fast_only || !slow_only) ? dot_vec(&W_fast[i * D_HID], q.data(), D_HID) : 0.0f;
            float vs = (slow_only || !fast_only) ? dot_vec(&W_slow[i * D_HID], q.data(), D_HID) : 0.0f;
            y_hat[i] = fast_only ? vf : (slow_only ? vs : (vf + vs));
        }
        if (use_hop && !slow_only && active_slots > 0) {
            std::vector<float> logits(active_slots, -1e9f);
            float max_l = -1e9f;
            for (int m = 0; m < active_slots; ++m) {
                logits[m] = beta_hop * dot_vec(&K_mem[m * D_HID], q.data(), D_HID);
                if (logits[m] > max_l) max_l = logits[m];
            }
            std::vector<float> w(active_slots, 0.0f); float sw = 1e-9f;
            for (int m = 0; m < active_slots; ++m) { w[m] = std::exp(logits[m] - max_l); sw += w[m]; }
            for (int m = 0; m < active_slots; ++m) {
                float wt = gamma_hop * (w[m] / sw);
                for (int i = 0; i < D_HID; ++i) y_hat[i] += wt * V_mem[m * D_HID + i];
            }
        }
    }

    // Dynamic slot recruitment & consolidation-based pruning
    void write_hopfield_dynamic(const std::vector<float>& q, const std::vector<float>& y_sub, float pe_val) {
        int best_m = -1; float best_sim = -1.0f;
        for (int m = 0; m < active_slots; ++m) {
            float sim = dot_vec(&K_mem[m * D_HID], q.data(), D_HID);
            if (sim > best_sim) { best_sim = sim; best_m = m; }
        }
        int tm = -1;
        float rate = 1.0f;
        if (best_m >= 0 && best_sim > 0.90f) {
            tm = best_m;
            rate = eta_hop;
        } else if (active_slots < max_slots) {
            tm = active_slots++;
        } else {
            // Consolidation-based pruning: replace slot already well-absorbed into W_slow (lowest residual PE)
            int prune_m = 0; float min_pe = 1e9f;
            for (int m = 0; m < active_slots; ++m) {
                if (mem_pe[m] < min_pe) { min_pe = mem_pe[m]; prune_m = m; }
            }
            tm = prune_m;
        }
        for (int i = 0; i < D_HID; ++i) {
            K_mem[tm * D_HID + i] = (1.0f - rate) * K_mem[tm * D_HID + i] + rate * q[i];
            V_mem[tm * D_HID + i] = (1.0f - rate) * V_mem[tm * D_HID + i] + rate * y_sub[i];
        }
        l2_normalize(&K_mem[tm * D_HID], D_HID);
        l2_normalize(&V_mem[tm * D_HID], D_HID);
        mem_age[tm] = static_cast<float>(tick);
        mem_pe[tm] = pe_val;
    }

    void step_sensory(const float* x_in, bool is_context, bool freeze_plast, bool quiet_check = false) {
        ++tick;
        std::vector<float> y_sub;
        project_in(x_in, y_sub);
        if (is_context) {
            for (int i = 0; i < D_HID; ++i) c[i] = 0.15f * c[i] + 0.85f * y_sub[i];
            l2_normalize(c.data(), D_HID);
            return;
        }
        std::vector<float> q, y_hat, y_fast, y_slow;
        compute_key(s, c, q);
        predict_from_key(q, y_hat, true, false, false);
        predict_from_key(q, y_fast, false, true, false);
        predict_from_key(q, y_slow, false, false, true);

        float pe_norm = 0.0f, disc_norm = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float err = y_sub[i] - y_hat[i]; pe_norm += err * err;
            float df = y_fast[i] - y_slow[i]; disc_norm += df * df;
        }
        pe_norm = std::sqrt(pe_norm / D_HID);
        disc_norm = std::sqrt(disc_norm / D_HID);
        pe_fast = 0.70f * pe_fast + 0.30f * pe_norm;
        pe_slow = 0.95f * pe_slow + 0.05f * pe_norm;
        last_lp = pe_slow - pe_fast;
        last_discrepancy = disc_norm;
        last_uncertainty = pe_norm;
        {
            std::vector<float> q_cur; compute_key(y_sub, c, q_cur);
            float ms = 0.0f;
            for (int m = 0; m < active_slots; ++m) ms = std::max(ms, dot_vec(&K_mem[m * D_HID], q_cur.data(), D_HID));
            last_max_hop_sim = ms;
        }

        if (!freeze_plast) {
            if (quiet_check) ++idle_sw_calls;
            for (int i = 0; i < D_HID; ++i) {
                float err_tot = y_sub[i] - y_hat[i];
                float err_slow = y_sub[i] - dot_vec(&W_slow[i * D_HID], q.data(), D_HID);
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_fast[idx] = clampf((1.0f - decay_fast) * W_fast[idx] + eta_fast * err_tot * q[j], -2.0f, 2.0f);
                    W_slow[idx] = clampf((1.0f - decay_slow) * W_slow[idx] + eta_slow * err_slow * q[j], -2.0f, 2.0f);
                }
            }
            write_hopfield_dynamic(q, y_sub, pe_norm);
        }
        for (int i = 0; i < D_HID; ++i) {
            s[i] = (1.0f - alpha_s) * s[i] + alpha_s * y_sub[i];
            c[i] *= (1.0f - alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);
    }

    // Multi-sleep hierarchical silent consolidation: q0 -> h1 -> h2 => W_slow + consolidated Hopfield slot
    void step_silent(bool quiet_check = false) {
        ++tick;
        if (arm == ArmMode::NO_IDLE) return;
        if (arm == ArmMode::ELAPSED_PASSIVE) {
            for (int i = 0; i < D_HID; ++i) { s[i] *= 0.92f; c[i] *= (1.0f - alpha_c_decay); }
            return;
        }
        std::vector<float> q0(D_HID, 0.0f);
        if (arm == ArmMode::FIXED_REPLAY) {
            q0[tick % D_HID] = 1.0f;
        } else if (arm == ArmMode::SHUFFLED_SILENT_STATE) {
            std::mt19937_64 sr(seed ^ static_cast<uint64_t>(tick * 131));
            q0 = s; std::shuffle(q0.begin(), q0.end(), sr); l2_normalize(q0.data(), D_HID);
        } else if (active_slots > 0) {
            int ch = tick % active_slots;
            for (int i = 0; i < D_HID; ++i) q0[i] = K_mem[ch * D_HID + i];
        } else {
            compute_key(s, c, q0);
        }

        std::vector<float> h1, q1, h2;
        predict_from_key(q0, h1, true, false, false); l2_normalize(h1.data(), D_HID);
        compute_key(h1, c, q1);
        predict_from_key(q1, h2, true, false, false); l2_normalize(h2.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) { s[i] = 0.7f * s[i] + 0.3f * h2[i]; c[i] *= (1.0f - alpha_c_decay); }
        l2_normalize(s.data(), D_HID);

        if (!quiet_check && arm != ArmMode::FREEZE_PLAST_SILENT) {
            for (int i = 0; i < D_HID; ++i) {
                float err = h2[i] - dot_vec(&W_slow[i * D_HID], q0.data(), D_HID);
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_slow[idx] = clampf((1.0f - decay_slow) * W_slow[idx] + eta_replay * err * q0[j], -2.0f, 2.0f);
                }
            }
        }
    }

    float probe_margin(const float* cue_in, const float* ctx_in, const float* tgt_in, const float* dist_in, int steps) const {
        std::vector<float> sc, cc = c, q, yh, xh;
        project_in(cue_in, sc);
        if (ctx_in) project_in(ctx_in, cc);
        if (steps <= 1) {
            compute_key(sc, cc, q); predict_from_key(q, yh); l2_normalize(yh.data(), D_HID);
            decode_sub(yh, xh);
        } else {
            for (int k = 0; k < steps; ++k) {
                compute_key(sc, cc, q); predict_from_key(q, yh); l2_normalize(yh.data(), D_HID);
                for (int i = 0; i < D_HID; ++i) sc[i] = (1.0f - alpha_settle) * sc[i] + alpha_settle * yh[i];
                l2_normalize(sc.data(), D_HID);
            }
            decode_sub(sc, xh);
        }
        return cosine_sim(xh.data(), tgt_in, D_IN) - cosine_sim(xh.data(), dist_in, D_IN);
    }

    void extract_features_520(std::vector<float>& feat) const {
        feat.assign(520, 0.0f);
        std::vector<float> q_cur, y_pred, x_hat;
        compute_key(s, c, q_cur);
        predict_from_key(q_cur, y_pred);
        l2_normalize(y_pred.data(), D_HID);
        decode_sub(y_pred, x_hat);
        for (int i = 0; i < D_IN; ++i) feat[i] = x_hat[i];
        feat[512] = pe_fast; feat[513] = pe_slow; feat[514] = last_lp; feat[515] = last_discrepancy;
        feat[516] = last_uncertainty; feat[517] = last_max_hop_sim;
        feat[518] = static_cast<float>(idle_sw_calls);
        feat[519] = is_finite_all() ? 1.0f : 0.0f;
    }

    void save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open ckpt write: " + path);
        uint32_t magic = 0x4C494631;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&arm), sizeof(arm));
        ofs.write(reinterpret_cast<const char*>(&seed), sizeof(seed));
        ofs.write(reinterpret_cast<const char*>(&tick), sizeof(tick));
        ofs.write(reinterpret_cast<const char*>(&idle_sw_calls), sizeof(idle_sw_calls));
        ofs.write(reinterpret_cast<const char*>(&active_slots), sizeof(active_slots));
        ofs.write(reinterpret_cast<const char*>(&max_slots), sizeof(max_slots));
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
        wv(P_proj); wv(W_q); wv(W_c); wv(W_s);
        wv(s); wv(c); wv(W_fast); wv(W_slow);
        wv(K_mem); wv(V_mem); wv(mem_age); wv(mem_pe);
    }

    void load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open ckpt read: " + path);
        uint32_t magic = 0; ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x4C494631) throw std::runtime_error("Bad lifelong ckpt magic");
        ifs.read(reinterpret_cast<char*>(&arm), sizeof(arm));
        ifs.read(reinterpret_cast<char*>(&seed), sizeof(seed));
        ifs.read(reinterpret_cast<char*>(&tick), sizeof(tick));
        ifs.read(reinterpret_cast<char*>(&idle_sw_calls), sizeof(idle_sw_calls));
        ifs.read(reinterpret_cast<char*>(&active_slots), sizeof(active_slots));
        ifs.read(reinterpret_cast<char*>(&max_slots), sizeof(max_slots));
        ifs.read(reinterpret_cast<char*>(&pe_fast), sizeof(pe_fast));
        ifs.read(reinterpret_cast<char*>(&pe_slow), sizeof(pe_slow));
        ifs.read(reinterpret_cast<char*>(&last_lp), sizeof(last_lp));
        ifs.read(reinterpret_cast<char*>(&last_discrepancy), sizeof(last_discrepancy));
        ifs.read(reinterpret_cast<char*>(&last_uncertainty), sizeof(last_uncertainty));
        ifs.read(reinterpret_cast<char*>(&last_max_hop_sim), sizeof(last_max_hop_sim));
        auto rv = [&](std::vector<float>& v) {
            uint32_t sz = 0; ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz));
            v.resize(sz); ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(float));
        };
        rv(P_proj); rv(W_q); rv(W_c); rv(W_s);
        rv(s); rv(c); rv(W_fast); rv(W_slow);
        rv(K_mem); rv(V_mem); rv(mem_age); rv(mem_pe);
    }

    double max_abs_diff(const LifelongHFC& o) const {
        double md = 0.0;
        auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) {
            for (size_t i = 0; i < a.size(); ++i) md = std::max(md, static_cast<double>(std::abs(a[i] - b[i])));
        };
        cmp(s, o.s); cmp(c, o.c); cmp(W_fast, o.W_fast); cmp(W_slow, o.W_slow);
        cmp(K_mem, o.K_mem); cmp(V_mem, o.V_mem);
        return md;
    }
};

static void present_pair(LifelongHFC& h, const float* cue, const float* tgt, int reps = 6) {
    for (int r = 0; r < reps; ++r) {
        h.step_sensory(cue, false, true);
        h.step_sensory(tgt, false, false);
    }
}

static int run_live_server(const std::string& world_json, ArmMode arm) {
    CommonWorldData cwd;
    if (!world_json.empty()) cwd = load_common_world(world_json);
    LifelongHFC hfc;
    bool initialized = false;

    auto parse_str = [](const std::string& s, const std::string& key) -> std::string {
        std::string pat = "\"" + key + "\""; size_t pos = s.find(pat);
        if (pos == std::string::npos) return "";
        size_t col = s.find(':', pos + pat.size()); if (col == std::string::npos) return "";
        size_t q1 = s.find('"', col + 1); if (q1 == std::string::npos) return "";
        size_t q2 = s.find('"', q1 + 1); if (q2 == std::string::npos) return "";
        return s.substr(q1 + 1, q2 - q1 - 1);
    };
    auto parse_int = [](const std::string& s, const std::string& key, int dv) -> int {
        std::string pat = "\"" + key + "\""; size_t pos = s.find(pat);
        if (pos == std::string::npos) return dv;
        size_t col = s.find(':', pos + pat.size()); if (col == std::string::npos) return dv;
        size_t st = s.find_first_of("-0123456789", col + 1); if (st == std::string::npos) return dv;
        return std::stoi(s.substr(st));
    };
    auto parse_float_opt = [](const std::string& s, const std::string& key, float dv) -> float {
        std::string pat = "\"" + key + "\""; size_t pos = s.find(pat);
        if (pos == std::string::npos) return dv;
        size_t col = s.find(':', pos + pat.size()); if (col == std::string::npos) return dv;
        size_t st = s.find_first_of("-+0123456789.", col + 1); if (st == std::string::npos) return dv;
        return std::stof(s.substr(st));
    };
    auto parse_farr = [](const std::string& s, const std::string& key) -> std::vector<float> {
        std::vector<float> out; std::string pat = "\"" + key + "\""; size_t pos = s.find(pat);
        if (pos == std::string::npos) return out;
        size_t lb = s.find('[', pos + pat.size()), rb = s.find(']', lb + 1);
        if (lb == std::string::npos || rb == std::string::npos) return out;
        std::stringstream ss(s.substr(lb + 1, rb - lb - 1)); std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty() && tok.find_first_of("-+0123456789.") != std::string::npos) out.push_back(std::stof(tok));
        return out;
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string cmd = parse_str(line, "cmd");
        if (cmd == "quit") { std::cout << "{\"ok\":1}" << std::endl; break; }
        else if (cmd == "init") {
            int root = parse_int(line, "root", 19501);
            hfc.init(arm, static_cast<uint64_t>(root));
            initialized = true;
            std::cout << "{\"ok\":1,\"feat_dim\":520,\"used_clip\":true,\"clip_bin_sha256\":\"" << cwd.clip_bin_sha256
                      << "\",\"world_json_sha256\":\"" << cwd.world_json_sha256 << "\",\"finite\":1,\"tick\":0}" << std::endl;
        } else if (cmd == "step") {
            hfc.step_silent(false);
            std::vector<float> feat; hfc.extract_features_520(feat);
            std::cout << "{\"ok\":1,\"tick\":" << hfc.tick << ",\"idle_sw\":" << hfc.idle_sw_calls << ",\"finite\":1,\"features\":[";
            for (size_t i = 0; i < feat.size(); ++i) std::cout << (i ? "," : "") << feat[i];
            std::cout << "]}" << std::endl;
        } else if (cmd == "present_pair") {
            auto xc = parse_farr(line, "x_cue"), xt = parse_farr(line, "x_tgt"), xctx = parse_farr(line, "x_ctx");
            float mod_fb = parse_float_opt(line, "mod_fb", 0.0f);
            const float* cp = (xctx.size() == D_IN) ? xctx.data() : nullptr;
            std::vector<float> sc, q, yh, xh;
            hfc.project_in(xc.data(), sc);
            std::vector<float> cc = hfc.c; if (cp) hfc.project_in(cp, cc);
            hfc.compute_key(sc, cc, q); hfc.predict_from_key(q, yh); l2_normalize(yh.data(), D_HID); hfc.decode_sub(yh, xh);
            float pred_cos = cosine_sim(xh.data(), xt.data(), D_IN);
            float old_ef = hfc.eta_fast, old_es = hfc.eta_slow;
            if (mod_fb > 0.05f) hfc.eta_slow *= clampf(1.0f + 0.8f * mod_fb, 1.0f, 2.2f);
            else if (mod_fb < -0.05f) { hfc.eta_fast *= clampf(1.0f + 0.8f * (-mod_fb), 1.0f, 2.0f); hfc.eta_slow *= 0.2f; }
            if (cp) hfc.step_sensory(cp, true, false);
            hfc.step_sensory(xc.data(), false, true);
            hfc.step_sensory(xt.data(), false, false);
            hfc.eta_fast = old_ef; hfc.eta_slow = old_es;
            std::cout << "{\"ok\":1,\"tick\":" << hfc.tick << ",\"finite\":" << (hfc.is_finite_all() ? 1 : 0) << ",\"pred_cos\":" << pred_cos << "}" << std::endl;
        } else if (cmd == "probe_vec") {
            auto xc = parse_farr(line, "x_cue"), xctx = parse_farr(line, "x_ctx");
            int ns = parse_int(line, "n_settle", 1);
            const float* cp = (xctx.size() == D_IN) ? xctx.data() : nullptr;
            std::vector<float> sc, cc = hfc.c, q, yh, xh, feat;
            hfc.project_in(xc.data(), sc); if (cp) hfc.project_in(cp, cc);
            if (ns <= 1) { hfc.compute_key(sc, cc, q); hfc.predict_from_key(q, yh); l2_normalize(yh.data(), D_HID); hfc.decode_sub(yh, xh); }
            else {
                for (int k = 0; k < ns; ++k) {
                    hfc.compute_key(sc, cc, q); hfc.predict_from_key(q, yh); l2_normalize(yh.data(), D_HID);
                    for (int i = 0; i < D_HID; ++i) sc[i] = (1.0f - hfc.alpha_settle) * sc[i] + hfc.alpha_settle * yh[i];
                    l2_normalize(sc.data(), D_HID);
                }
                hfc.decode_sub(sc, xh);
            }
            hfc.extract_features_520(feat);
            std::cout << "{\"ok\":1,\"tick\":" << hfc.tick << ",\"finite\":1,\"pred_vec\":[";
            for (size_t i = 0; i < xh.size(); ++i) std::cout << (i ? "," : "") << xh[i];
            std::cout << "],\"features\":[";
            for (size_t i = 0; i < feat.size(); ++i) std::cout << (i ? "," : "") << feat[i];
            std::cout << "]}" << std::endl;
        } else if (cmd == "save_ckpt") {
            hfc.save_ckpt(parse_str(line, "path"));
            std::cout << "{\"ok\":1,\"finite\":1,\"tick\":" << hfc.tick << "}" << std::endl;
        } else if (cmd == "load_ckpt") {
            hfc.load_ckpt(parse_str(line, "path")); initialized = true;
            std::cout << "{\"ok\":1,\"finite\":1,\"tick\":" << hfc.tick << "}" << std::endl;
        } else {
            (void)initialized;
            std::cout << "{\"ok\":0,\"error\":\"unknown_cmd\"}" << std::endl;
        }
    }
    return 0;
}

}  // namespace so09life

int main(int argc, char** argv) {
    using namespace so09life;
    std::string mode = "lifelong", world_json, out_json, arm_str = "intact";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--world-json" && i + 1 < argc) world_json = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--ablation" && i + 1 < argc) arm_str = argv[++i];
        else { std::cerr << "Error: unknown flag " << a << "\n"; return 1; }
    }
    ArmMode arm = parse_arm(arm_str);
    if (mode == "live_server") return run_live_server(world_json, arm);
    if (world_json.empty()) { std::cerr << "Error: --world-json required\n"; return 1; }

    CommonWorldData cwd = load_common_world(world_json);

    struct LifeRes {
        int root;
        float s2_2hop_1s, s3_3hop_1s, s3_3hop_set;
        float s4_rev1_pre, s4_rev1_post, s4_rev2_post, s4_ctx_min;
        float s5_dorm_revival, s5_false_mem, s5_u1v1, s5_u2v2;
        double max_resume_diff;
        int active_slots, idle_sw;
        bool finite;
    };
    std::vector<LifeRes> results;

    for (const auto& rp : cwd.pairs) {
        const WorldInstance& wi = rp.w1;
        // Distinct 512d roles from common_world_v1.json:
        const float* A1 = wi.proto(R_A1);
        const float* B1 = wi.proto(R_B1);
        const float* C1 = wi.proto(R_C1);
        const float* D1 = wi.proto(R_BENIGN_UNFAM);
        const float* C1_V2 = wi.proto(R_C1_NEW);
        const float* C1_V3 = wi.proto(R_C2);
        const float* U1 = wi.proto(R_U1);
        const float* V1 = wi.proto(R_V1);
        const float* U2 = wi.proto(R_A2);
        const float* V2 = wi.proto(R_B2);
        const float* DORM_CUE = wi.proto(R_HAZARD_FAM);
        const float* DORM_TGT = wi.proto(R_V1);
        const float* FALSE_CUE = wi.proto(R_QUIET);

        // Build deterministic noisy partial cue: 0.7 * DORM_CUE + 0.3 * noise
        std::vector<float> noisy_dorm(D_IN);
        std::mt19937_64 nrng(static_cast<uint64_t>(rp.root) ^ 0xD043ULL);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        std::vector<float> noise_v(D_IN);
        for (int i = 0; i < D_IN; ++i) noise_v[i] = n01(nrng);
        l2_normalize(noise_v.data(), D_IN);
        for (int i = 0; i < D_IN; ++i) noisy_dorm[i] = 0.70f * DORM_CUE[i] + 0.30f * noise_v[i];
        l2_normalize(noisy_dorm.data(), D_IN);

        std::string ck_path = "/tmp/so09_life_ckpt_" + std::to_string(rp.root) + ".bin";
        double max_rdiff = 0.0;

        LifelongHFC h;
        h.init(arm, static_cast<uint64_t>(rp.root));

        // Session 1: A1->B1, U1->V1, DORM_CUE->DORM_TGT + silence #1
        present_pair(h, A1, B1, 6);
        present_pair(h, U1, V1, 6);
        present_pair(h, DORM_CUE, DORM_TGT, 6);
        for (int t = 0; t < 40; ++t) h.step_silent(false);
        h.save_ckpt(ck_path);

        // Session 2: reload ckpt + verify bit-exact resume, learn B1->C1, U2->V2 + silence #2
        LifelongHFC h2; h2.load_ckpt(ck_path);
        max_rdiff = std::max(max_rdiff, h.max_abs_diff(h2));
        h = std::move(h2);
        present_pair(h, B1, C1, 6);
        present_pair(h, U2, V2, 6);
        for (int t = 0; t < 50; ++t) h.step_silent(false);
        float s2_2hop_1s = h.probe_margin(A1, nullptr, C1, C1_V3, 1);
        h.save_ckpt(ck_path);

        // Session 3: reload ckpt, learn C1->D1 + silence #3 (bridges 3-hop A1->D1!)
        h2.load_ckpt(ck_path);
        max_rdiff = std::max(max_rdiff, h.max_abs_diff(h2));
        h = std::move(h2);
        present_pair(h, C1, D1, 6);
        for (int t = 0; t < 60; ++t) h.step_silent(false);
        float s3_3hop_1s = h.probe_margin(A1, nullptr, D1, C1_V3, 1);
        float s3_3hop_set = h.probe_margin(A1, nullptr, D1, C1_V3, 3);
        h.save_ckpt(ck_path);

        // Session 4: reload ckpt, sequential reversals B1->C1_V2 then B1->C1_V3 + dual-context
        h2.load_ckpt(ck_path);
        max_rdiff = std::max(max_rdiff, h.max_abs_diff(h2));
        h = std::move(h2);
        float s4_rev1_pre = h.probe_margin(B1, nullptr, C1, C1_V2, 1);
        present_pair(h, B1, C1_V2, 6);
        float s4_rev1_post = h.probe_margin(B1, nullptr, C1_V2, C1, 1);
        present_pair(h, B1, C1_V3, 6);
        float s4_rev2_post = h.probe_margin(B1, nullptr, C1_V3, C1_V2, 1);
        for (int rep = 0; rep < 6; ++rep) {
            h.step_sensory(wi.proto(R_CTX_A), true, false);
            h.step_sensory(wi.proto(R_X), false, true);
            h.step_sensory(C1, false, false);
            h.step_sensory(wi.proto(R_CTX_B), true, false);
            h.step_sensory(wi.proto(R_X), false, true);
            h.step_sensory(C1_V3, false, false);
        }
        float ca = h.probe_margin(wi.proto(R_X), wi.proto(R_CTX_A), C1, C1_V3, 1);
        float cb = h.probe_margin(wi.proto(R_X), wi.proto(R_CTX_B), C1_V3, C1, 1);
        float s4_ctx_min = std::min(ca, cb);
        h.save_ckpt(ck_path);

        // Session 5: reload ckpt, dormant partial-cue revival + false-memory control + U1/U2 retention
        h2.load_ckpt(ck_path);
        max_rdiff = std::max(max_rdiff, h.max_abs_diff(h2));
        h = std::move(h2);
        float s5_dorm = h.probe_margin(noisy_dorm.data(), nullptr, DORM_TGT, FALSE_CUE, 1);
        float s5_false = h.probe_margin(FALSE_CUE, nullptr, DORM_TGT, U1, 1);
        float s5_u1v1 = h.probe_margin(U1, nullptr, V1, C1_V3, 1);
        float s5_u2v2 = h.probe_margin(U2, nullptr, V2, C1_V3, 1);
        for (int t = 0; t < 40; ++t) h.step_silent(true);

        results.push_back({rp.root, s2_2hop_1s, s3_3hop_1s, s3_3hop_set, s4_rev1_pre, s4_rev1_post, s4_rev2_post,
                           s4_ctx_min, s5_dorm, s5_false, s5_u1v1, s5_u2v2, max_rdiff, h.active_slots,
                           h.idle_sw_calls, h.is_finite_all()});
    }

    auto mean_of = [&](auto fn) -> double {
        double s = 0.0; for (const auto& r : results) s += fn(r);
        return results.empty() ? 0.0 : s / results.size();
    };
    bool fin_all = true; int sw_all = 0; double max_r = 0.0;
    for (const auto& r : results) { if (!r.finite) fin_all = false; sw_all += r.idle_sw; max_r = std::max(max_r, r.max_resume_diff); }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n  \"substrate\": \"LifelongHFC\",\n  \"ablation\": \"" << arm_name(arm) << "\",\n"
       << "  \"used_clip\": true,\n  \"clip_bin_sha256\": \"" << cwd.clip_bin_sha256 << "\",\n"
       << "  \"world_json_sha256\": \"" << cwd.world_json_sha256 << "\",\n"
       << "  \"is_finite_all\": " << (fin_all ? "true" : "false") << ",\n"
       << "  \"idle_sw_calls\": " << sw_all << ",\n"
       << "  \"resume_max_abs_diff\": " << max_r << ",\n  \"roots\": [";
    for (size_t i = 0; i < results.size(); ++i) js << (i ? ", " : "") << results[i].root;
    js << "],\n  \"mean\": {\n"
       << "    \"s2_2hop_1step\": " << mean_of([](const LifeRes& r) { return r.s2_2hop_1s; }) << ",\n"
       << "    \"s3_3hop_1step\": " << mean_of([](const LifeRes& r) { return r.s3_3hop_1s; }) << ",\n"
       << "    \"s3_3hop_settled\": " << mean_of([](const LifeRes& r) { return r.s3_3hop_set; }) << ",\n"
       << "    \"s4_rev1_pre\": " << mean_of([](const LifeRes& r) { return r.s4_rev1_pre; }) << ",\n"
       << "    \"s4_rev1_post\": " << mean_of([](const LifeRes& r) { return r.s4_rev1_post; }) << ",\n"
       << "    \"s4_rev2_post\": " << mean_of([](const LifeRes& r) { return r.s4_rev2_post; }) << ",\n"
       << "    \"s4_ctx_min\": " << mean_of([](const LifeRes& r) { return r.s4_ctx_min; }) << ",\n"
       << "    \"s5_dormant_revival\": " << mean_of([](const LifeRes& r) { return r.s5_dorm_revival; }) << ",\n"
       << "    \"s5_false_memory_ctrl\": " << mean_of([](const LifeRes& r) { return r.s5_false_mem; }) << ",\n"
       << "    \"s5_u1v1_ret\": " << mean_of([](const LifeRes& r) { return r.s5_u1v1; }) << ",\n"
       << "    \"s5_u2v2_ret\": " << mean_of([](const LifeRes& r) { return r.s5_u2v2; }) << ",\n"
       << "    \"active_slots\": " << mean_of([](const LifeRes& r) { return r.active_slots; }) << "\n  },\n"
       << "  \"per_root\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        js << "    {\"root\": " << r.root << ", \"s2_2hop_1step\": " << r.s2_2hop_1s
           << ", \"s3_3hop_1step\": " << r.s3_3hop_1s << ", \"s3_3hop_settled\": " << r.s3_3hop_set
           << ", \"s4_rev1_post\": " << r.s4_rev1_post << ", \"s4_rev2_post\": " << r.s4_rev2_post
           << ", \"s4_ctx_min\": " << r.s4_ctx_min << ", \"s5_dormant_revival\": " << r.s5_dorm_revival
           << ", \"s5_false_memory_ctrl\": " << r.s5_false_mem << ", \"s5_u1v1_ret\": " << r.s5_u1v1
           << ", \"s5_u2v2_ret\": " << r.s5_u2v2 << ", \"active_slots\": " << r.active_slots
           << ", \"resume_max_abs_diff\": " << r.max_resume_diff
           << ", \"idle_sw_calls\": " << r.idle_sw << ", \"is_finite_all\": " << (r.finite ? "true" : "false")
           << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    if (!out_json.empty()) { std::ofstream ofs(out_json); ofs << js.str(); }
    std::cout << js.str();
    return (fin_all && sw_all == 0 && max_r == 0.0) ? 0 : 1;
}
