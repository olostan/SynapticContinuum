// EXP-0012 SO-09: Multimodal HopfieldFastWeightContinuum (I08 / Gate G3)
// Three independent sensory projection ports:
//   - P_vis: D_HID x 512 (Vision)
//   - P_aud: D_HID x 64  (Audio)
//   - P_txt: D_HID x 512 (Text)
// No universal shared embedding assumption. Tests cross-modal silent bridging
// Vis(A1)->Aud(B1) + Aud(B1)->Txt(C1) => Vis(A1)->Txt(C1) (xmodal_2hop_1step),
// cross-modal dual-context, cross-modal reversal, and late-naming grounding.
//
// Compile: g++ -O3 -std=c++17 -Wall -Wextra -pthread so09_multimodal_hfc.cpp -o build/so09_multimodal_hfc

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

namespace so09mm {

constexpr int D_VIS = 512;
constexpr int D_AUD = 64;
constexpr int D_TXT = 512;
constexpr int D_HID = 96;
constexpr int M_HOP = 64;
constexpr int N_EX = 8;

enum class ArmMode {
    INTACT = 0,
    NO_IDLE = 1,
    ELAPSED_PASSIVE = 2,
    FREEZE_PLAST_SILENT = 3,
    SHUFFLED_SILENT_STATE = 4,
    FIXED_REPLAY = 5,
    NO_MULT_CTX = 6,
    NO_PROTO = 7,
    READOUT_ONLY_W = 8
};

static ArmMode parse_arm(const std::string& s) {
    if (s == "intact") return ArmMode::INTACT;
    if (s == "no_idle") return ArmMode::NO_IDLE;
    if (s == "elapsed_passive") return ArmMode::ELAPSED_PASSIVE;
    if (s == "freeze_plast_silent") return ArmMode::FREEZE_PLAST_SILENT;
    if (s == "shuffled_silent_state") return ArmMode::SHUFFLED_SILENT_STATE;
    if (s == "fixed_replay") return ArmMode::FIXED_REPLAY;
    if (s == "no_mult_ctx") return ArmMode::NO_MULT_CTX;
    if (s == "no_proto") return ArmMode::NO_PROTO;
    if (s == "readout_only_w") return ArmMode::READOUT_ONLY_W;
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
        case ArmMode::NO_MULT_CTX: return "no_mult_ctx";
        case ArmMode::NO_PROTO: return "no_proto";
        case ArmMode::READOUT_ONLY_W: return "readout_only_w";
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
// Streaming JSON Parser for so09_multimodal_world_v1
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

struct MMWorld {
    int root = 0;
    std::vector<float> vis_protos, vis_exs; // 6*512, 6*8*512
    std::vector<float> aud_protos, aud_exs; // 4*64,  4*8*64
    std::vector<float> txt_protos, txt_exs; // 4*512, 4*8*512
    std::vector<std::array<int, 6>> block1_vis_aud, block2_aud_txt, rev_pairs, late_vis_pairs, late_name_pairs;
    std::vector<std::array<int, 9>> ctx_pairs;
    int silent_ticks = 60;
    int quiet_ticks = 40;

    const float* proto(int m, int r) const {
        if (m == 0) return &vis_protos[r * D_VIS];
        if (m == 1) return &aud_protos[r * D_AUD];
        return &txt_protos[r * D_TXT];
    }
    const float* ex(int m, int r, int e) const {
        if (m == 0) return &vis_exs[(r * N_EX + e) * D_VIS];
        if (m == 1) return &aud_exs[(r * N_EX + e) * D_AUD];
        return &txt_exs[(r * N_EX + e) * D_TXT];
    }
    static int mod_dim(int m) { return m == 1 ? D_AUD : D_VIS; }
};

struct MMDataset {
    std::string vision_sha, audio_sha, text_sha, world_sha;
    bool used_mm = false;
    std::vector<MMWorld> worlds;
};

static std::vector<float> parse_mat2d(JsonScanner& js) {
    std::vector<float> out;
    js.expect('[');
    if (js.peek() != ']') {
        while (true) {
            js.expect('[');
            if (js.peek() != ']') {
                while (true) {
                    out.push_back(static_cast<float>(js.parse_number()));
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
    return out;
}

static std::vector<float> parse_mat3d(JsonScanner& js) {
    std::vector<float> out;
    js.expect('[');
    if (js.peek() != ']') {
        while (true) {
            auto sub = parse_mat2d(js);
            out.insert(out.end(), sub.begin(), sub.end());
            if (js.peek() == ',') { js.pos++; continue; }
            break;
        }
    }
    js.expect(']');
    return out;
}

template <size_t K>
static std::vector<std::array<int, K>> parse_arrk(JsonScanner& js) {
    std::vector<std::array<int, K>> out;
    js.expect('[');
    if (js.peek() != ']') {
        while (true) {
            js.expect('[');
            std::array<int, K> a{};
            for (size_t i = 0; i < K; ++i) {
                a[i] = static_cast<int>(js.parse_number());
                if (i + 1 < K) js.expect(',');
            }
            js.expect(']');
            out.push_back(a);
            if (js.peek() == ',') { js.pos++; continue; }
            break;
        }
    }
    js.expect(']');
    return out;
}

static std::string sha256_file(const std::string& p) {
    std::string cmd = "shasum -a 256 \"" + p + "\" 2>/dev/null || sha256sum \"" + p + "\" 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return "";
    char buf[128]; std::string out;
    if (fgets(buf, sizeof(buf), pipe)) out = buf;
    pclose(pipe);
    return out.size() >= 64 ? out.substr(0, 64) : "";
}

static MMDataset load_mm_world(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open: " + path);
    std::ostringstream oss; oss << ifs.rdbuf();
    std::string src = oss.str();

    MMDataset ds;
    ds.world_sha = sha256_file(path);
    JsonScanner js{src, 0};
    js.expect('{');
    while (js.peek() != '}') {
        std::string k = js.parse_string(); js.expect(':');
        if (k == "used_multimodal_cache") ds.used_mm = js.parse_bool();
        else if (k == "vision_bin_sha256") ds.vision_sha = js.parse_string();
        else if (k == "audio_bin_sha256") ds.audio_sha = js.parse_string();
        else if (k == "text_bin_sha256") ds.text_sha = js.parse_string();
        else if (k == "worlds") {
            js.expect('[');
            while (js.peek() != ']') {
                MMWorld w;
                js.expect('{');
                while (js.peek() != '}') {
                    std::string wk = js.parse_string(); js.expect(':');
                    if (wk == "root") w.root = static_cast<int>(js.parse_number());
                    else if (wk == "vis_protos") w.vis_protos = parse_mat2d(js);
                    else if (wk == "vis_exemplars") w.vis_exs = parse_mat3d(js);
                    else if (wk == "aud_protos") w.aud_protos = parse_mat2d(js);
                    else if (wk == "aud_exemplars") w.aud_exs = parse_mat3d(js);
                    else if (wk == "txt_protos") w.txt_protos = parse_mat2d(js);
                    else if (wk == "txt_exemplars") w.txt_exs = parse_mat3d(js);
                    else if (wk == "schedule") {
                        js.expect('{');
                        while (js.peek() != '}') {
                            std::string sk = js.parse_string(); js.expect(':');
                            if (sk == "block1_vis_aud") w.block1_vis_aud = parse_arrk<6>(js);
                            else if (sk == "block2_aud_txt") w.block2_aud_txt = parse_arrk<6>(js);
                            else if (sk == "ctx_pairs") w.ctx_pairs = parse_arrk<9>(js);
                            else if (sk == "rev_pairs") w.rev_pairs = parse_arrk<6>(js);
                            else if (sk == "late_vis_pairs") w.late_vis_pairs = parse_arrk<6>(js);
                            else if (sk == "late_name_pairs") w.late_name_pairs = parse_arrk<6>(js);
                            else if (sk == "silent_ticks") w.silent_ticks = static_cast<int>(js.parse_number());
                            else if (sk == "quiet_ticks") w.quiet_ticks = static_cast<int>(js.parse_number());
                            else js.skip_value();
                            if (js.peek() == ',') js.pos++; else break;
                        }
                        js.expect('}');
                    } else js.skip_value();
                    if (js.peek() == ',') js.pos++; else break;
                }
                js.expect('}');
                ds.worlds.push_back(std::move(w));
                if (js.peek() == ',') js.pos++; else break;
            }
            js.expect(']');
        } else js.skip_value();
        if (js.peek() == ',') js.pos++; else break;
    }
    js.expect('}');
    if (!ds.used_mm || ds.vision_sha.size() != 64 || ds.audio_sha.size() != 64 || ds.text_sha.size() != 64) {
        throw std::runtime_error("Fail-closed: multimodal cache provenance incomplete");
    }
    return ds;
}

// ============================================================================
// Multimodal HopfieldFastWeightContinuum
// ============================================================================

struct MultimodalHFC {
    ArmMode arm = ArmMode::INTACT;
    uint64_t seed = 19501;
    int tick = 0;
    int idle_sw_calls = 0;

    // Three separate modality projection ports (no shared embedding assumption!)
    std::vector<float> P_vis; // D_HID x 512
    std::vector<float> P_aud; // D_HID x 64
    std::vector<float> P_txt; // D_HID x 512
    std::vector<float> W_q, W_c, W_s; // D_HID x D_HID

    std::vector<float> s, c, W_fast, W_slow;
    std::vector<float> K_mem, V_mem, mem_age;
    int mem_ptr = 0;

    float alpha_s = 0.90f, alpha_c_decay = 0.02f, alpha_ctx_bind = 2.50f;
    float eta_fast = 0.55f, decay_fast = 0.015f, eta_slow = 0.05f, decay_slow = 0.0005f;
    float eta_replay = 0.08f, gamma_hop = 0.75f, beta_hop = 10.0f, eta_hop = 0.70f, alpha_settle = 0.75f;

    static void init_ortho(std::vector<float>& M, int rows, int cols, std::mt19937_64& rng) {
        M.resize(rows * cols);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        // If rows > cols (e.g. 96 x 64 for Audio), we normalize rows cleanly after GS up to min(rows,cols)
        int orth_lim = std::min(rows, cols);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) M[r * cols + c] = n01(rng);
            for (int prev = 0; prev < std::min(r, orth_lim - 1); ++prev) {
                float d = dot_vec(&M[r * cols], &M[prev * cols], cols);
                for (int c = 0; c < cols; ++c) M[r * cols + c] -= d * M[prev * cols + c];
            }
            l2_normalize(&M[r * cols], cols);
        }
    }

    void init(ArmMode arm_mode, uint64_t root_seed) {
        arm = arm_mode; seed = root_seed; tick = 0; idle_sw_calls = 0; mem_ptr = 0;
        std::mt19937_64 rng(seed ^ 0x30D47C09ULL);
        init_ortho(P_vis, D_HID, D_VIS, rng);
        init_ortho(P_aud, D_HID, D_AUD, rng);
        init_ortho(P_txt, D_HID, D_TXT, rng);
        init_ortho(W_q, D_HID, D_HID, rng);
        init_ortho(W_c, D_HID, D_HID, rng);
        init_ortho(W_s, D_HID, D_HID, rng);

        s.assign(D_HID, 0.0f); c.assign(D_HID, 0.0f);
        W_fast.assign(D_HID * D_HID, 0.0f); W_slow.assign(D_HID * D_HID, 0.0f);
        K_mem.assign(M_HOP * D_HID, 0.0f); V_mem.assign(M_HOP * D_HID, 0.0f);
        mem_age.assign(M_HOP, 0.0f);
    }

    bool is_finite_all() const {
        return is_finite_vec(s) && is_finite_vec(c) && is_finite_vec(W_fast) &&
               is_finite_vec(W_slow) && is_finite_vec(K_mem) && is_finite_vec(V_mem);
    }

    void project_mod(int m, const float* x_in, std::vector<float>& y_sub) const {
        int d = MMWorld::mod_dim(m);
        const float* P = (m == 0) ? P_vis.data() : (m == 1 ? P_aud.data() : P_txt.data());
        y_sub.resize(D_HID);
        for (int i = 0; i < D_HID; ++i) y_sub[i] = dot_vec(&P[i * d], x_in, d);
        l2_normalize(y_sub.data(), D_HID);
    }

    void decode_mod(int m, const std::vector<float>& h_sub, std::vector<float>& x_out) const {
        int d = MMWorld::mod_dim(m);
        const float* P = (m == 0) ? P_vis.data() : (m == 1 ? P_aud.data() : P_txt.data());
        x_out.assign(d, 0.0f);
        for (int i = 0; i < D_HID; ++i) {
            float hi = h_sub[i];
            const float* pi = &P[i * d];
            for (int j = 0; j < d; ++j) x_out[j] += hi * pi[j];
        }
        l2_normalize(x_out.data(), d);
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

    void predict_from_key(const std::vector<float>& q, std::vector<float>& y_hat) const {
        y_hat.assign(D_HID, 0.0f);
        for (int i = 0; i < D_HID; ++i) {
            y_hat[i] = dot_vec(&W_fast[i * D_HID], q.data(), D_HID) + dot_vec(&W_slow[i * D_HID], q.data(), D_HID);
        }
        if (arm != ArmMode::NO_PROTO) {
            std::array<float, M_HOP> logits{}; float max_l = -1e9f; int active = 0;
            for (int m = 0; m < M_HOP; ++m) {
                if (mem_age[m] <= 0.0f) { logits[m] = -1e9f; continue; }
                ++active;
                logits[m] = beta_hop * dot_vec(&K_mem[m * D_HID], q.data(), D_HID);
                if (logits[m] > max_l) max_l = logits[m];
            }
            if (active > 0) {
                std::array<float, M_HOP> w{}; float sw = 1e-9f;
                for (int m = 0; m < M_HOP; ++m) if (mem_age[m] > 0.0f) { w[m] = std::exp(logits[m] - max_l); sw += w[m]; }
                for (int m = 0; m < M_HOP; ++m) {
                    if (w[m] <= 0.0f) continue;
                    float wt = gamma_hop * (w[m] / sw);
                    for (int i = 0; i < D_HID; ++i) y_hat[i] += wt * V_mem[m * D_HID + i];
                }
            }
        }
    }

    void step_sensory(int mod_id, const float* x_in, bool is_context, bool freeze_plast, bool quiet_check = false) {
        ++tick;
        std::vector<float> y_sub;
        project_mod(mod_id, x_in, y_sub);
        if (is_context) {
            for (int i = 0; i < D_HID; ++i) c[i] = 0.15f * c[i] + 0.85f * y_sub[i];
            l2_normalize(c.data(), D_HID);
            return;
        }
        std::vector<float> q, y_hat;
        compute_key(s, c, q);
        predict_from_key(q, y_hat);
        if (!freeze_plast && arm != ArmMode::READOUT_ONLY_W) {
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
            if (arm != ArmMode::NO_PROTO) {
                int best_m = -1; float best_sim = -1.0f;
                for (int m = 0; m < M_HOP; ++m) {
                    if (mem_age[m] <= 0.0f) continue;
                    float sim = dot_vec(&K_mem[m * D_HID], q.data(), D_HID);
                    if (sim > best_sim) { best_sim = sim; best_m = m; }
                }
                int tm = (best_m >= 0 && best_sim > 0.90f) ? best_m : (mem_ptr++ % M_HOP);
                float rate = (tm == best_m) ? eta_hop : 1.0f;
                for (int i = 0; i < D_HID; ++i) {
                    K_mem[tm * D_HID + i] = (1.0f - rate) * K_mem[tm * D_HID + i] + rate * q[i];
                    V_mem[tm * D_HID + i] = (1.0f - rate) * V_mem[tm * D_HID + i] + rate * y_sub[i];
                }
                l2_normalize(&K_mem[tm * D_HID], D_HID);
                l2_normalize(&V_mem[tm * D_HID], D_HID);
                mem_age[tm] = 1.0f;
            }
        }
        for (int i = 0; i < D_HID; ++i) {
            s[i] = (1.0f - alpha_s) * s[i] + alpha_s * y_sub[i];
            c[i] *= (1.0f - alpha_c_decay);
        }
        l2_normalize(s.data(), D_HID);
    }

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
        } else {
            std::vector<int> act;
            for (int m = 0; m < M_HOP; ++m) if (mem_age[m] > 0.0f) act.push_back(m);
            if (!act.empty()) {
                int ch = act[static_cast<size_t>(tick) % act.size()];
                for (int i = 0; i < D_HID; ++i) q0[i] = K_mem[ch * D_HID + i];
            } else compute_key(s, c, q0);
        }
        std::vector<float> h1, q1, h2;
        predict_from_key(q0, h1); l2_normalize(h1.data(), D_HID);
        compute_key(h1, c, q1);
        predict_from_key(q1, h2); l2_normalize(h2.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) { s[i] = 0.7f * s[i] + 0.3f * h2[i]; c[i] *= (1.0f - alpha_c_decay); }
        l2_normalize(s.data(), D_HID);
        if (!quiet_check && arm != ArmMode::FREEZE_PLAST_SILENT && arm != ArmMode::READOUT_ONLY_W) {
            for (int i = 0; i < D_HID; ++i) {
                float err = h2[i] - dot_vec(&W_slow[i * D_HID], q0.data(), D_HID);
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_slow[idx] = clampf((1.0f - decay_slow) * W_slow[idx] + eta_replay * err * q0[j], -2.0f, 2.0f);
                }
            }
        }
    }

    float probe_margin(int src_m, const float* src_vec, int ctx_m, const float* ctx_vec,
                       int tgt_m, const float* tgt_vec, const float* dist_vec, int steps) const {
        std::vector<float> sc, cc = c, q, yh, xh;
        project_mod(src_m, src_vec, sc);
        if (ctx_vec) project_mod(ctx_m, ctx_vec, cc);
        if (steps <= 1) {
            compute_key(sc, cc, q); predict_from_key(q, yh); l2_normalize(yh.data(), D_HID);
            decode_mod(tgt_m, yh, xh);
        } else {
            for (int k = 0; k < steps; ++k) {
                compute_key(sc, cc, q); predict_from_key(q, yh); l2_normalize(yh.data(), D_HID);
                for (int i = 0; i < D_HID; ++i) sc[i] = (1.0f - alpha_settle) * sc[i] + alpha_settle * yh[i];
                l2_normalize(sc.data(), D_HID);
            }
            decode_mod(tgt_m, sc, xh);
        }
        int td = MMWorld::mod_dim(tgt_m);
        return cosine_sim(xh.data(), tgt_vec, td) - cosine_sim(xh.data(), dist_vec, td);
    }
};

}  // namespace so09mm

int main(int argc, char** argv) {
    using namespace so09mm;
    std::string world_json, out_json, arm_str = "intact";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--world-json" && i + 1 < argc) world_json = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--ablation" && i + 1 < argc) arm_str = argv[++i];
        else { std::cerr << "Error: unknown flag " << a << "\n"; return 1; }
    }
    if (world_json.empty()) { std::cerr << "Error: --world-json required\n"; return 1; }

    ArmMode arm = parse_arm(arm_str);
    MMDataset ds = load_mm_world(world_json);

    struct Res {
        int root; float x2_1s, x2_set, u1v1, rev_pre, rev_post, paired_rev, ctx_min, late_1s, late_set;
        int idle_sw; bool finite;
    };
    std::vector<Res> results;
    for (const auto& w : ds.worlds) {
        MultimodalHFC hfc;
        hfc.init(arm, static_cast<uint64_t>(w.root));
        for (const auto& p : w.block1_vis_aud) {
            hfc.step_sensory(p[0], w.ex(p[0], p[1], p[2]), false, true);
            hfc.step_sensory(p[3], w.ex(p[3], p[4], p[5]), false, false);
        }
        for (const auto& p : w.block2_aud_txt) {
            hfc.step_sensory(p[0], w.ex(p[0], p[1], p[2]), false, true);
            hfc.step_sensory(p[3], w.ex(p[3], p[4], p[5]), false, false);
        }
        for (int t = 0; t < w.silent_ticks; ++t) hfc.step_silent(false);

        float x2_1s = hfc.probe_margin(0, w.proto(0, 0), 0, nullptr, 2, w.proto(2, 0), w.proto(2, 2), 1);
        float x2_set = hfc.probe_margin(0, w.proto(0, 0), 0, nullptr, 2, w.proto(2, 0), w.proto(2, 2), 2);
        float rev_pre = hfc.probe_margin(1, w.proto(1, 0), 0, nullptr, 2, w.proto(2, 0), w.proto(2, 1), 1);

        for (const auto& c9 : w.ctx_pairs) {
            hfc.step_sensory(c9[0], w.ex(c9[0], c9[1], c9[2]), true, false);
            hfc.step_sensory(c9[3], w.ex(c9[3], c9[4], c9[5]), false, true);
            hfc.step_sensory(c9[6], w.ex(c9[6], c9[7], c9[8]), false, false);
        }
        float ca = hfc.probe_margin(0, w.proto(0, 2), 1, w.proto(1, 2), 2, w.proto(2, 0), w.proto(2, 2), 1);
        float cb = hfc.probe_margin(0, w.proto(0, 2), 1, w.proto(1, 3), 2, w.proto(2, 2), w.proto(2, 0), 1);
        float ctx_min = std::min(ca, cb);

        for (const auto& p : w.rev_pairs) {
            hfc.step_sensory(p[0], w.ex(p[0], p[1], p[2]), false, true);
            hfc.step_sensory(p[3], w.ex(p[3], p[4], p[5]), false, false);
        }
        float rev_post = hfc.probe_margin(1, w.proto(1, 0), 0, nullptr, 2, w.proto(2, 1), w.proto(2, 0), 1);
        float u1v1 = hfc.probe_margin(0, w.proto(0, 1), 0, nullptr, 1, w.proto(1, 1), w.proto(1, 0), 1);

        // Late-naming grounding: Vis(L1)->Vis(OUT1) first, then Txt(NAME1)->Vis(L1), then silent window
        for (const auto& p : w.late_vis_pairs) {
            hfc.step_sensory(p[0], w.ex(p[0], p[1], p[2]), false, true);
            hfc.step_sensory(p[3], w.ex(p[3], p[4], p[5]), false, false);
        }
        for (const auto& p : w.late_name_pairs) {
            hfc.step_sensory(p[0], w.ex(p[0], p[1], p[2]), false, true);
            hfc.step_sensory(p[3], w.ex(p[3], p[4], p[5]), false, false);
        }
        for (int t = 0; t < w.silent_ticks; ++t) hfc.step_silent(false);
        float late_1s = hfc.probe_margin(2, w.proto(2, 3), 0, nullptr, 0, w.proto(0, 4), w.proto(0, 5), 1);
        float late_set = hfc.probe_margin(2, w.proto(2, 3), 0, nullptr, 0, w.proto(0, 4), w.proto(0, 5), 2);

        for (int t = 0; t < w.quiet_ticks; ++t) hfc.step_silent(true);
        results.push_back({w.root, x2_1s, x2_set, u1v1, rev_pre, rev_post,
                           (rev_pre > 0.0f && rev_post > 0.0f) ? 1.0f : 0.0f, ctx_min, late_1s, late_set,
                           hfc.idle_sw_calls, hfc.is_finite_all()});
    }

    auto mean_of = [&](auto fn) -> double {
        double s = 0.0; for (const auto& r : results) s += fn(r);
        return results.empty() ? 0.0 : s / results.size();
    };
    bool fin_all = true; int sw_all = 0;
    for (const auto& r : results) { if (!r.finite) fin_all = false; sw_all += r.idle_sw; }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n  \"substrate\": \"MultimodalHFC\",\n  \"ablation\": \"" << arm_name(arm) << "\",\n"
       << "  \"used_multimodal_cache\": true,\n"
       << "  \"vision_bin_sha256\": \"" << ds.vision_sha << "\",\n"
       << "  \"audio_bin_sha256\": \"" << ds.audio_sha << "\",\n"
       << "  \"text_bin_sha256\": \"" << ds.text_sha << "\",\n"
       << "  \"world_json_sha256\": \"" << ds.world_sha << "\",\n"
       << "  \"is_finite_all\": " << (fin_all ? "true" : "false") << ",\n"
       << "  \"idle_sw_calls\": " << sw_all << ",\n  \"roots\": [";
    for (size_t i = 0; i < results.size(); ++i) js << (i ? ", " : "") << results[i].root;
    js << "],\n  \"mean\": {\n"
       << "    \"xmodal_2hop_1step\": " << mean_of([](const Res& r) { return r.x2_1s; }) << ",\n"
       << "    \"xmodal_2hop_settled\": " << mean_of([](const Res& r) { return r.x2_set; }) << ",\n"
       << "    \"xmodal_u1v1_post\": " << mean_of([](const Res& r) { return r.u1v1; }) << ",\n"
       << "    \"xmodal_rev_pre\": " << mean_of([](const Res& r) { return r.rev_pre; }) << ",\n"
       << "    \"xmodal_rev_post\": " << mean_of([](const Res& r) { return r.rev_post; }) << ",\n"
       << "    \"xmodal_paired_rev\": " << mean_of([](const Res& r) { return r.paired_rev; }) << ",\n"
       << "    \"xmodal_ctx_min\": " << mean_of([](const Res& r) { return r.ctx_min; }) << ",\n"
       << "    \"late_naming_1step\": " << mean_of([](const Res& r) { return r.late_1s; }) << ",\n"
       << "    \"late_naming_settled\": " << mean_of([](const Res& r) { return r.late_set; }) << "\n  },\n"
       << "  \"per_root\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        js << "    {\"root\": " << r.root << ", \"xmodal_2hop_1step\": " << r.x2_1s
           << ", \"xmodal_2hop_settled\": " << r.x2_set << ", \"xmodal_u1v1_post\": " << r.u1v1
           << ", \"xmodal_paired_rev\": " << r.paired_rev << ", \"xmodal_ctx_min\": " << r.ctx_min
           << ", \"late_naming_1step\": " << r.late_1s << ", \"late_naming_settled\": " << r.late_set
           << ", \"idle_sw_calls\": " << r.idle_sw << ", \"is_finite_all\": " << (r.finite ? "true" : "false")
           << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    if (!out_json.empty()) { std::ofstream ofs(out_json); ofs << js.str(); }
    std::cout << js.str();
    return (fin_all && sw_all == 0) ? 0 : 1;
}
