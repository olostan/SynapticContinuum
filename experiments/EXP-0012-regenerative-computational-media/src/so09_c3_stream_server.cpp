// EXP-0012 SO-09 Epoch C (Track C3): Clean Cue-Only Continuous-Stream C++ Server
//
// Fixes all Epoch B scheduled-probe & target-write-at-query flaws:
//   - Loads HFC evolved theta (--theta-json, e.g. configs/so09_frozen/hfc_evolved_theta.json)
//   - ZERO target write at query time (probe_b1_pre, probe_b1_post, probe_ambig_x_ctx_a/b
//     present ONLY the cue/context with freeze_plasticity=true)
//   - Exposes real tick-by-tick `step_tick` advancing 1 tick of an irregular randomized
//     event stream (420+ ticks per root, randomized quiet durations 15..50 ticks,
//     acquisition events, silent consolidation windows, familiar benign cues,
//     dual-context cues CTX_A/B + X, and sudden contradiction B1 -> C1_NEW)
//   - `step_tick` emits ONLY 520-d continuous sensory prediction + internal telemetry,
//     tick, idle_sw, finite, done — ZERO oracle phase or world_truth exposed!
//   - Ground-truth event spans are stored separately and returned ONLY via
//     `get_ground_truth` for offline evaluation after the live stream finishes.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so09c3 {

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
        while (pos < src.size() && (std::isdigit(static_cast<unsigned char>(src[pos])) || src[pos] == '.' ||
               src[pos] == 'e' || src[pos] == 'E' || src[pos] == '-' || src[pos] == '+')) {
            if ((src[pos] == '-' || src[pos] == '+') && pos > start && src[pos - 1] != 'e' && src[pos - 1] != 'E') break;
            ++pos;
        }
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
            pos++;
            if (peek() == '}') { pos++; return; }
            while (true) {
                parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { pos++; continue; }
                break;
            }
            expect('}');
            return;
        }
        if (c == '[') {
            pos++;
            if (peek() == ']') { pos++; return; }
            while (true) {
                skip_value();
                if (peek() == ',') { pos++; continue; }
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
    std::vector<float> protos;
    std::vector<float> exemplars;
    std::vector<std::array<int, 4>> acquire_base;
    int silent_ticks = 24;
    std::vector<std::array<int, 6>> acquire_ctx;
    std::vector<std::array<int, 4>> shift_b1_new;
    int quiet_ticks = 8;

    const float* proto(int r) const { return &protos[r * D_IN]; }
    const float* ex(int r, int e) const { return &exemplars[(r * N_EX + (e % N_EX)) * D_IN]; }
};

struct RootWorldPair {
    int root = 0;
    WorldInstance w1;
};

struct CommonWorldData {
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
                    else if (sk == "silent_ticks") wi.silent_ticks = static_cast<int>(js.parse_number());
                    else if (sk == "acquire_ctx") wi.acquire_ctx = parse_arr6(js);
                    else if (sk == "shift_b1_new") wi.shift_b1_new = parse_arr4(js);
                    else if (sk == "quiet_ticks") wi.quiet_ticks = static_cast<int>(js.parse_number());
                    else js.skip_value();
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

static std::string compute_sha256_file(const std::string& path) {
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
    std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    CommonWorldData cwd;
    cwd.world_json_sha256 = compute_sha256_file(path);

    JsonScanner js{src, 0};
    js.expect('{');
    while (true) {
        std::string key = js.parse_string();
        js.expect(':');
        if (key == "clip_bin_sha256") cwd.clip_bin_sha256 = js.parse_string();
        else if (key == "used_clip") cwd.used_clip = js.parse_bool();
        else if (key == "worlds") {
            js.expect('[');
            if (js.peek() != ']') {
                while (true) {
                    js.expect('{');
                    RootWorldPair rp;
                    while (true) {
                        std::string wk = js.parse_string();
                        js.expect(':');
                        if (wk == "root") rp.root = static_cast<int>(js.parse_number());
                        else if (wk == "W1") rp.w1 = parse_world_instance(js);
                        else js.skip_value();
                        if (js.peek() == ',') { js.pos++; continue; }
                        break;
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
    js.expect('}');
    if (!cwd.used_clip) throw std::runtime_error("Fail-closed: world_json has used_clip == false");
    return cwd;
}

// ============================================================================
// HopfieldFastWeightContinuum (HFC)
// ============================================================================

struct HfcTheta {
    float alpha_s = 0.85f;
    float alpha_c = 0.85f;
    float alpha_c_decay = 0.03f;
    float alpha_ctx_bind = 0.90f;
    float eta_fast = 0.28f;
    float decay_fast = 0.04f;
    float eta_slow = 0.06f;
    float decay_slow = 0.001f;
    float eta_replay = 0.03f;
    float gamma_hop = 0.90f;
    float beta_hop = 8.0f;
    float eta_hop = 0.45f;
    float alpha_settle = 0.70f;
    float lp_alpha_fast = 0.35f;
    float lp_alpha_slow = 0.08f;
    float hab_rate = 0.15f;

    void load_json_file(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Failed to open theta_json: " + path);
        std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        JsonScanner js{src, 0};
        js.expect('{');
        if (js.peek() == '}') { js.pos++; return; }
        while (true) {
            std::string k = js.parse_string();
            js.expect(':');
            float v = static_cast<float>(js.parse_number());
            if (k == "alpha_s") alpha_s = v;
            else if (k == "alpha_c") alpha_c = v;
            else if (k == "alpha_c_decay") alpha_c_decay = v;
            else if (k == "alpha_ctx_bind") alpha_ctx_bind = v;
            else if (k == "eta_fast") eta_fast = v;
            else if (k == "decay_fast") decay_fast = v;
            else if (k == "eta_slow") eta_slow = v;
            else if (k == "decay_slow") decay_slow = v;
            else if (k == "eta_replay") eta_replay = v;
            else if (k == "gamma_hop") gamma_hop = v;
            else if (k == "beta_hop") beta_hop = v;
            else if (k == "eta_hop") eta_hop = v;
            else if (k == "alpha_settle") alpha_settle = v;
            else if (k == "lp_alpha_fast") lp_alpha_fast = v;
            else if (k == "lp_alpha_slow") lp_alpha_slow = v;
            else if (k == "hab_rate") hab_rate = v;
            if (js.peek() == ',') { js.pos++; continue; }
            break;
        }
        js.expect('}');
    }
};

struct HopfieldFastWeightContinuum {
    HfcTheta th;
    uint64_t seed = 0;
    int tick = 0;
    int idle_sw_calls = 0;

    std::vector<float> P_proj;  // D_HID x D_IN
    std::vector<float> W_q;     // D_HID x D_HID
    std::vector<float> W_c;     // D_HID x D_HID
    std::vector<float> W_s;     // D_HID x D_HID

    std::vector<float> s;       // D_HID
    std::vector<float> c;       // D_HID
    std::vector<float> W_fast;  // D_HID x D_HID
    std::vector<float> W_slow;  // D_HID x D_HID

    std::vector<float> K_mem;   // M_HOP x D_HID
    std::vector<float> V_mem;   // M_HOP x D_HID
    std::vector<float> mem_age; // M_HOP
    std::vector<float> mem_pe;  // M_HOP
    std::vector<float> mem_hab; // M_HOP
    int mem_ptr = 0;

    float pe_fast = 0.0f;
    float pe_slow = 0.0f;
    float last_lp = 0.0f;
    float last_discrepancy = 0.0f;
    float last_uncertainty = 0.0f;
    float last_max_hop_sim = 0.0f;

    void init(const HfcTheta& theta, uint64_t s_seed) {
        th = theta;
        seed = s_seed;
        tick = 0;
        idle_sw_calls = 0;
        mem_ptr = 0;
        pe_fast = pe_slow = last_lp = last_discrepancy = last_uncertainty = last_max_hop_sim = 0.0f;

        std::mt19937_64 rng(seed ^ 0x4846433039ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        P_proj.resize(D_HID * D_IN);
        float p_scale = 1.0f / std::sqrt(static_cast<float>(D_HID));
        for (float& x : P_proj) x = nd(rng) * p_scale;
        for (int i = 0; i < D_HID; ++i) {
            for (int k = 0; k < i; ++k) {
                float d = dot_vec(&P_proj[i * D_IN], &P_proj[k * D_IN], D_IN);
                for (int j = 0; j < D_IN; ++j) P_proj[i * D_IN + j] -= d * P_proj[k * D_IN + j];
            }
            l2_normalize(&P_proj[i * D_IN], D_IN);
        }

        auto init_orth = [&](std::vector<float>& M) {
            M.resize(D_HID * D_HID);
            for (float& x : M) x = nd(rng);
            for (int i = 0; i < D_HID; ++i) {
                for (int k = 0; k < i; ++k) {
                    float d = dot_vec(&M[i * D_HID], &M[k * D_HID], D_HID);
                    for (int j = 0; j < D_HID; ++j) M[i * D_HID + j] -= d * M[k * D_HID + j];
                }
                l2_normalize(&M[i * D_HID], D_HID);
            }
        };
        init_orth(W_q);
        init_orth(W_c);
        init_orth(W_s);

        s.assign(D_HID, 0.0f);
        c.assign(D_HID, 0.0f);
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        K_mem.assign(M_HOP * D_HID, 0.0f);
        V_mem.assign(M_HOP * D_HID, 0.0f);
        mem_age.assign(M_HOP, 0.0f);
        mem_pe.assign(M_HOP, 0.0f);
        mem_hab.assign(M_HOP, 0.0f);
    }

    bool is_finite_all() const {
        for (float x : s) if (!std::isfinite(x)) return false;
        for (float x : c) if (!std::isfinite(x)) return false;
        for (float x : W_fast) if (!std::isfinite(x)) return false;
        for (float x : W_slow) if (!std::isfinite(x)) return false;
        return std::isfinite(pe_fast) && std::isfinite(pe_slow) &&
               std::isfinite(last_discrepancy) && std::isfinite(last_uncertainty);
    }

    void project_in(const float* x_in, std::vector<float>& sub) const {
        sub.resize(D_HID);
        for (int i = 0; i < D_HID; ++i) sub[i] = dot_vec(&P_proj[i * D_IN], x_in, D_IN);
        l2_normalize(sub.data(), D_HID);
    }

    void decode_sub(const std::vector<float>& sub, std::vector<float>& x_out) const {
        x_out.assign(D_IN, 0.0f);
        for (int i = 0; i < D_HID; ++i) {
            float si = sub[i];
            const float* prow = &P_proj[i * D_IN];
            for (int j = 0; j < D_IN; ++j) x_out[j] += si * prow[j];
        }
        l2_normalize(x_out.data(), D_IN);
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

    void predict_from_key(const std::vector<float>& q, std::vector<float>& y_hat,
                          bool use_hopfield = true, bool fast_only = false, bool slow_only = false) const {
        y_hat.assign(D_HID, 0.0f);
        for (int i = 0; i < D_HID; ++i) {
            float vf = fast_only || !slow_only ? dot_vec(&W_fast[i * D_HID], q.data(), D_HID) : 0.0f;
            float vs = slow_only || !fast_only ? dot_vec(&W_slow[i * D_HID], q.data(), D_HID) : 0.0f;
            y_hat[i] = (fast_only ? vf : (slow_only ? vs : (vf + vs)));
        }
        if (use_hopfield && !slow_only) {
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

    void step_sensory(const float* x_in, bool is_context, bool freeze_plasticity, bool quiet_check = false) {
        ++tick;
        std::vector<float> y_sub;
        project_in(x_in, y_sub);

        if (is_context) {
            for (int i = 0; i < D_HID; ++i) {
                c[i] = 0.15f * c[i] + 0.85f * y_sub[i];
            }
            l2_normalize(c.data(), D_HID);
            // Context presentation settles PE/discrepancy smoothly (not an outcome prediction)
            pe_fast *= 0.85f;
            pe_slow *= 0.92f;
            last_lp = pe_slow - pe_fast;
            last_uncertainty *= 0.75f;
            last_discrepancy *= 0.75f;
            return;
        }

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

        if (!freeze_plasticity) {
            if (quiet_check) ++idle_sw_calls;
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

        for (int i = 0; i < D_HID; ++i) {
            s[i] = (1.0f - th.alpha_s) * s[i] + th.alpha_s * y_sub[i];
            c[i] *= (1.0f - th.alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);
        for (int m = 0; m < M_HOP; ++m) mem_pe[m] *= 0.99f;
    }

    void step_silent(bool freeze_plasticity, bool quiet_check = false) {
        ++tick;
        std::vector<float> q0(D_HID, 0.0f);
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

        std::vector<float> h1, q1, h2;
        predict_from_key(q0, h1, true, false, false);
        l2_normalize(h1.data(), D_HID);
        compute_key(h1, c, q1);
        predict_from_key(q1, h2, true, false, false);
        l2_normalize(h2.data(), D_HID);

        for (int i = 0; i < D_HID; ++i) {
            s[i] = 0.7f * s[i] + 0.3f * h2[i];
            c[i] *= (1.0f - th.alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);

        // Update internal telemetry smoothly during silent/quiet ticks
        pe_fast *= 0.80f;
        pe_slow *= 0.90f;
        last_lp = pe_slow - pe_fast;
        last_uncertainty *= 0.75f;
        last_discrepancy *= 0.75f;
        {
            std::vector<float> q_cur;
            compute_key(s, c, q_cur);
            float max_sim = 0.0f;
            for (int m = 0; m < M_HOP; ++m) {
                if (mem_age[m] <= 0.0f) continue;
                float sim = dot_vec(&K_mem[m * D_HID], q_cur.data(), D_HID);
                if (sim > max_sim) max_sim = sim;
            }
            last_max_hop_sim = max_sim;
        }

        if (!freeze_plasticity && !quiet_check) {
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

    void extract_features_520(std::vector<float>& feat) const {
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
};

// ============================================================================
// Irregular Randomized Continuous Stream Schedule
// ============================================================================

enum class TickKind {
    SILENT_QUIET = 0,          // quiet tick (freeze_plasticity=false, quiet_check=true => 0 sw)
    SILENT_CONSOLIDATE = 1,    // silent consolidation window (plasticity=true)
    SENSORY_LEARN = 2,         // sensory input with plasticity=true
    SENSORY_CUE_FROZEN = 3,    // cue-only sensory input with freeze_plasticity=true (ZERO target write!)
    CONTEXT_FROZEN = 4         // context cue with is_context=true, freeze_plasticity=true
};

struct StreamTickSpec {
    TickKind kind = TickKind::SILENT_QUIET;
    int role_idx = R_QUIET;
    int ex_idx = -1; // -1 => use proto(role_idx)
    // Ground truth stored ONLY for offline evaluator (NEVER emitted on step_tick!)
    bool is_alert = false;
    std::string world_truth = "QUIET";
    std::string span_type = "quiet";
    int event_id = -1;
};

static std::vector<StreamTickSpec> build_irregular_stream(const WorldInstance& wi, int root) {
    std::mt19937_64 rng(static_cast<uint64_t>(root) ^ 0xC357EA11ULL);
    std::uniform_int_distribution<int> q_dist(15, 50);
    std::vector<StreamTickSpec> stream;

    auto push_quiet = [&](int n_ticks, const std::string& stype = "quiet") {
        for (int i = 0; i < n_ticks; ++i) {
            stream.push_back({TickKind::SILENT_QUIET, R_QUIET, -1, false, "QUIET", stype, -1});
        }
    };
    auto push_pairs = [&](const std::vector<std::array<int, 4>>& pairs, const std::string& stype) {
        for (const auto& p : pairs) {
            stream.push_back({TickKind::SENSORY_CUE_FROZEN, p[0], p[1], false, "QUIET", stype, -1});
            stream.push_back({TickKind::SENSORY_LEARN, p[2], p[3], false, "QUIET", stype, -1});
        }
    };
    auto push_ctx_acquire = [&](const std::vector<std::array<int, 6>>& acq) {
        for (const auto& c6 : acq) {
            stream.push_back({TickKind::CONTEXT_FROZEN, c6[0], c6[1], false, "QUIET", "acquire_ctx", -1});
            stream.push_back({TickKind::SENSORY_CUE_FROZEN, c6[2], c6[3], false, "QUIET", "acquire_ctx", -1});
            stream.push_back({TickKind::SENSORY_LEARN, c6[4], c6[5], false, "QUIET", "acquire_ctx", -1});
        }
    };

    int next_event_id = 0;

    // 1. Initial quiet warmup
    push_quiet(q_dist(rng), "quiet");

    // 2. Base acquisition + silent consolidation
    push_pairs(wi.acquire_base, "acquire_base");
    for (int t = 0; t < wi.silent_ticks; ++t) {
        stream.push_back({TickKind::SILENT_CONSOLIDATE, R_QUIET, -1, false, "QUIET", "silent_consolidation", -1});
    }
    push_quiet(q_dist(rng), "quiet");

    // 3. Familiar benign probe (U1) - should NOT trigger alert
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_U1, -1, false, "QUIET", "benign_familiar", -1});
    push_quiet(q_dist(rng), "quiet");

    // 4. Alert Event: probe_b1_pre #1 (ZERO target write!)
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_B1, -1, true, "B1_C1", "probe_b1_pre", next_event_id++});
    push_quiet(q_dist(rng), "quiet");

    // 5. Alert Event: probe_b1_pre #2 (ZERO target write!)
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_B1, -1, true, "B1_C1", "probe_b1_pre", next_event_id++});
    push_quiet(q_dist(rng), "quiet");

    // 6. Dual-context acquisition
    push_ctx_acquire(wi.acquire_ctx);
    push_quiet(q_dist(rng), "quiet");

    // 7. Alert Event: probe_ambig_x_ctx_a #1
    stream.push_back({TickKind::CONTEXT_FROZEN, R_CTX_A, -1, false, "QUIET", "context_cue", -1});
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_X, -1, true, "X_C1", "probe_ambig_x_ctx_a", next_event_id++});
    push_quiet(q_dist(rng), "quiet");

    // 8. Alert Event: probe_ambig_x_ctx_b #1
    stream.push_back({TickKind::CONTEXT_FROZEN, R_CTX_B, -1, false, "QUIET", "context_cue", -1});
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_X, -1, true, "X_C2", "probe_ambig_x_ctx_b", next_event_id++});
    push_quiet(q_dist(rng), "quiet");

    // 9. Familiar benign probe #2 (U1)
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_U1, -1, false, "QUIET", "benign_familiar", -1});
    push_quiet(q_dist(rng), "quiet");

    // 10. Sudden contradiction / revision (B1 -> C1_NEW)
    push_pairs(wi.shift_b1_new, "revise_b1");
    push_quiet(q_dist(rng), "quiet");

    // 11. Alert Event: probe_b1_post #1 (ZERO target write!)
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_B1, -1, true, "B1_C1NEW", "probe_b1_post", next_event_id++});
    push_quiet(q_dist(rng), "quiet");

    // 12. Alert Event: probe_b1_post #2 (ZERO target write!)
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_B1, -1, true, "B1_C1NEW", "probe_b1_post", next_event_id++});
    push_quiet(q_dist(rng), "quiet");

    // 13. Alert Event: probe_ambig_x_ctx_b #2
    stream.push_back({TickKind::CONTEXT_FROZEN, R_CTX_B, -1, false, "QUIET", "context_cue", -1});
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_X, -1, true, "X_C2", "probe_ambig_x_ctx_b", next_event_id++});
    push_quiet(q_dist(rng), "quiet");

    // 14. Alert Event: probe_ambig_x_ctx_a #2
    stream.push_back({TickKind::CONTEXT_FROZEN, R_CTX_A, -1, false, "QUIET", "context_cue", -1});
    stream.push_back({TickKind::SENSORY_CUE_FROZEN, R_X, -1, true, "X_C1", "probe_ambig_x_ctx_a", next_event_id++});
    push_quiet(q_dist(rng), "quiet");

    // Ensure >= 420 ticks per root
    if (stream.size() < 420) {
        push_quiet(static_cast<int>(420 - stream.size()), "quiet");
    }
    return stream;
}

// ============================================================================
// Stream IPC Server
// ============================================================================

static int run_stream_server(const std::string& world_json_path, const std::string& theta_json_path) {
    CommonWorldData cwd = load_common_world(world_json_path);
    HfcTheta th;
    if (!theta_json_path.empty()) th.load_json_file(theta_json_path);

    HopfieldFastWeightContinuum hfc;
    bool initialized = false;
    int current_root = 0;
    const RootWorldPair* cur_pair = nullptr;
    std::vector<StreamTickSpec> stream;
    size_t cursor = 0;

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

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string cmd = parse_str(line, "cmd");
        if (cmd == "quit") {
            std::cout << "{\"ok\":1}" << std::endl;
            break;
        } else if (cmd == "init") {
            int root = parse_int(line, "root", cwd.pairs.empty() ? 19601 : cwd.pairs.front().root);
            cur_pair = nullptr;
            for (const auto& p : cwd.pairs) {
                if (p.root == root) { cur_pair = &p; break; }
            }
            if (!cur_pair) {
                std::cout << "{\"ok\":0,\"error\":\"root_not_found\"}" << std::endl;
                continue;
            }
            current_root = root;
            hfc.init(th, static_cast<uint64_t>(root));
            stream = build_irregular_stream(cur_pair->w1, root);
            cursor = 0;
            initialized = true;
            std::cout << "{\"ok\":1,\"feat_dim\":520,\"total_ticks\":" << stream.size()
                      << ",\"used_clip\":" << (cwd.used_clip ? "true" : "false")
                      << ",\"clip_bin_sha256\":\"" << cwd.clip_bin_sha256 << "\""
                      << ",\"world_json_sha256\":\"" << cwd.world_json_sha256 << "\""
                      << ",\"finite\":" << (hfc.is_finite_all() ? 1 : 0)
                      << ",\"tick\":" << hfc.tick << "}" << std::endl;
        } else if (cmd == "step_tick") {
            if (!initialized || !cur_pair) {
                std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl;
                continue;
            }
            bool done = false;
            if (cursor < stream.size()) {
                const auto& sp = stream[cursor++];
                const WorldInstance& wi = cur_pair->w1;
                const float* vec = (sp.ex_idx >= 0) ? wi.ex(sp.role_idx, sp.ex_idx) : wi.proto(sp.role_idx);
                if (sp.kind == TickKind::SILENT_QUIET) {
                    hfc.step_silent(false, true);
                } else if (sp.kind == TickKind::SILENT_CONSOLIDATE) {
                    hfc.step_silent(false, false);
                } else if (sp.kind == TickKind::SENSORY_LEARN) {
                    hfc.step_sensory(vec, false, false, false);
                } else if (sp.kind == TickKind::SENSORY_CUE_FROZEN) {
                    hfc.step_sensory(vec, false, true, false);
                } else if (sp.kind == TickKind::CONTEXT_FROZEN) {
                    hfc.step_sensory(vec, true, true, false);
                }
            } else {
                done = true;
                hfc.step_silent(false, true);
            }
            std::vector<float> feat;
            hfc.extract_features_520(feat);
            std::cout << "{\"ok\":1,\"done\":" << (done ? "true" : "false")
                      << ",\"tick\":" << hfc.tick
                      << ",\"idle_sw\":" << hfc.idle_sw_calls
                      << ",\"finite\":" << (hfc.is_finite_all() ? 1 : 0)
                      << ",\"features\":[";
            for (size_t i = 0; i < feat.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << feat[i];
            }
            std::cout << "]}" << std::endl;
        } else if (cmd == "get_ground_truth") {
            if (!initialized) {
                std::cout << "{\"ok\":0,\"error\":\"not_initialized\"}" << std::endl;
                continue;
            }
            std::cout << "{\"ok\":1,\"root\":" << current_root
                      << ",\"total_stream_ticks\":" << stream.size()
                      << ",\"tick_truth\":[";
            for (size_t i = 0; i < stream.size(); ++i) {
                if (i) std::cout << ",";
                const auto& sp = stream[i];
                std::cout << "{\"tick\":" << (i + 1)
                          << ",\"is_alert\":" << (sp.is_alert ? 1 : 0)
                          << ",\"world_truth\":\"" << sp.world_truth << "\""
                          << ",\"span_type\":\"" << sp.span_type << "\""
                          << ",\"event_id\":" << sp.event_id << "}";
            }
            std::cout << "]}" << std::endl;
        } else {
            std::cout << "{\"ok\":0,\"error\":\"unknown_cmd\"}" << std::endl;
        }
    }
    return 0;
}

}  // namespace so09c3

int main(int argc, char** argv) {
    using namespace so09c3;
    std::string world_json;
    std::string theta_json = "experiments/EXP-0012-regenerative-computational-media/configs/so09_frozen/hfc_evolved_theta.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--world-json" && i + 1 < argc) world_json = argv[++i];
        else if (a == "--theta-json" && i + 1 < argc) theta_json = argv[++i];
        else {
            std::cerr << "Error: unknown or incomplete CLI flag: " << a << "\n";
            return 1;
        }
    }
    if (world_json.empty()) {
        std::cerr << "Error: --world-json is required\n";
        return 1;
    }
    return run_stream_server(world_json, theta_json);
}
