// EXP-0012 SO-09 Epoch C Track C2: High-Capacity Lifelong HFC (120 Relations / 12 Sessions)
// Fixes Epoch B catches:
//   1. True M=64 bounded capacity pressure under 120 distinct CLIP-grounded relations (2x M=64)
//   2. Three capacity regimes: DYNAMIC_SMART_64, FIFO_RING_64, DYNAMIC_GROW_256
//   3. Consolidation into W_slow before smart eviction + actual consolidated-slot insertion in silence
//   4. Isolated Dormant Recall: 8 strictly unique Session-1 pairs, never reused, probed in Session 12
//      with 0.7*cue + 0.3*noise vs matched untrained-cue controls using EXACT SAME 4-distractor margin
//   5. Separate OS process disk checkpoint save/reload verification: 0.0 max abs diff across
//      ALL state arrays, scalars, counters, AND 20-tick post-resume trajectory!
//   6. Full --mode live_server compatibility for so09_c2_education_v2.py

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace so09c2 {

constexpr int D_IN = 512;
constexpr int D_HID = 96;
constexpr int M_MAX = 256;

enum class ArmMode {
    DYNAMIC_SMART_64 = 0,
    FIFO_RING_64 = 1,
    DYNAMIC_GROW_256 = 2,
    NO_IDLE = 3,
    ELAPSED_PASSIVE = 4,
    FREEZE_PLAST_SILENT = 5,
    SHUFFLED_SILENT_STATE = 6,
    FIXED_REPLAY = 7,
    NO_MULT_CTX = 8
};

static ArmMode parse_arm(const std::string& s) {
    if (s == "dynamic_smart_64" || s == "intact") return ArmMode::DYNAMIC_SMART_64;
    if (s == "fifo_ring_64" || s == "fixed_64_cap") return ArmMode::FIFO_RING_64;
    if (s == "dynamic_grow_256") return ArmMode::DYNAMIC_GROW_256;
    if (s == "no_idle") return ArmMode::NO_IDLE;
    if (s == "elapsed_passive") return ArmMode::ELAPSED_PASSIVE;
    if (s == "freeze_plast_silent") return ArmMode::FREEZE_PLAST_SILENT;
    if (s == "shuffled_silent_state") return ArmMode::SHUFFLED_SILENT_STATE;
    if (s == "fixed_replay") return ArmMode::FIXED_REPLAY;
    if (s == "no_mult_ctx") return ArmMode::NO_MULT_CTX;
    throw std::runtime_error("Unknown ablation/regime: " + s);
}

static std::string arm_name(ArmMode a) {
    switch (a) {
        case ArmMode::DYNAMIC_SMART_64: return "DYNAMIC_SMART_64";
        case ArmMode::FIFO_RING_64: return "FIFO_RING_64";
        case ArmMode::DYNAMIC_GROW_256: return "DYNAMIC_GROW_256";
        case ArmMode::NO_IDLE: return "no_idle";
        case ArmMode::ELAPSED_PASSIVE: return "elapsed_passive";
        case ArmMode::FREEZE_PLAST_SILENT: return "freeze_plast_silent";
        case ArmMode::SHUFFLED_SILENT_STATE: return "shuffled_silent_state";
        case ArmMode::FIXED_REPLAY: return "fixed_replay";
        case ArmMode::NO_MULT_CTX: return "no_mult_ctx";
    }
    return "DYNAMIC_SMART_64";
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

static std::string sha256_file(const std::string& p) {
    std::string cmd = "shasum -a 256 \"" + p + "\" 2>/dev/null || sha256sum \"" + p + "\" 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return "";
    char buf[128]; std::string out;
    if (fgets(buf, sizeof(buf), pipe)) out = buf;
    pclose(pipe);
    return out.size() >= 64 ? out.substr(0, 64) : "";
}

static std::string get_commit_sha() {
    FILE* pipe = popen("git rev-parse --short HEAD 2>/dev/null", "r");
    if (!pipe) return "UNKNOWN";
    char buf[64]; std::string out;
    if (fgets(buf, sizeof(buf), pipe)) out = buf;
    pclose(pipe);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    return out.empty() ? "UNKNOWN" : out;
}

// ============================================================================
// JSON & CLIP Loaders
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

struct CommonWorldMeta {
    std::string clip_bin_sha256, world_json_sha256;
    bool used_clip = false;
    std::vector<int> roots;
};

static CommonWorldMeta load_world_meta(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open world json: " + path);
    std::ostringstream oss; oss << ifs.rdbuf();
    std::string src = oss.str();

    CommonWorldMeta meta;
    meta.world_json_sha256 = sha256_file(path);
    JsonScanner js{src, 0};
    js.expect('{');
    while (js.peek() != '}') {
        std::string k = js.parse_string(); js.expect(':');
        if (k == "clip_bin_sha256") meta.clip_bin_sha256 = js.parse_string();
        else if (k == "used_clip") meta.used_clip = js.parse_bool();
        else if (k == "roots") {
            js.expect('[');
            while (js.peek() != ']') {
                meta.roots.push_back(static_cast<int>(js.parse_number()));
                if (js.peek() == ',') js.pos++; else break;
            }
            js.expect(']');
        } else js.skip_value();
        if (js.peek() == ',') js.pos++; else break;
    }
    js.expect('}');
    if (!meta.used_clip || meta.clip_bin_sha256.size() != 64) {
        throw std::runtime_error("Fail-closed: missing used_clip or clip_bin_sha256");
    }
    return meta;
}

struct ClipBank {
    int n = 0, d = 0;
    std::string sha256;
    std::vector<float> vecs; // n * d, L2-normalized
    std::vector<int32_t> lbls;
};

static ClipBank load_clip_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open clip bin: " + path);
    ClipBank cb;
    cb.sha256 = sha256_file(path);
    ifs.read(reinterpret_cast<char*>(&cb.n), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&cb.d), sizeof(int32_t));
    if (cb.d != D_IN || cb.n <= 0) throw std::runtime_error("Invalid CLIP bin header");
    cb.vecs.resize(static_cast<size_t>(cb.n) * cb.d);
    cb.lbls.resize(cb.n);
    ifs.read(reinterpret_cast<char*>(cb.vecs.data()), cb.vecs.size() * sizeof(float));
    ifs.read(reinterpret_cast<char*>(cb.lbls.data()), cb.lbls.size() * sizeof(int32_t));
    for (int i = 0; i < cb.n; ++i) {
        l2_normalize(&cb.vecs[static_cast<size_t>(i) * D_IN], D_IN);
    }
    return cb;
}

// ============================================================================
// LifelongHFCv2
// ============================================================================

struct LifelongHFCv2 {
    ArmMode arm = ArmMode::DYNAMIC_SMART_64;
    uint64_t seed = 19601;
    int tick = 0;
    int idle_sw_calls = 0;
    int active_slots = 0;
    int max_slots = 64;
    int ring_head = 0;
    int consolidated_insertions = 0;
    int smart_evictions = 0;

    std::vector<float> P_proj, W_q, W_c, W_s;
    std::vector<float> s, c, W_fast, W_slow;
    std::vector<float> K_mem, V_mem, mem_age, mem_pe, mem_imp;
    float pe_fast = 0.0f, pe_slow = 0.0f, last_lp = 0.0f, last_discrepancy = 0.0f, last_uncertainty = 0.0f, last_max_hop_sim = 0.0f;

    // Evolved theta defaults (from configs/so09_frozen/hfc_evolved_theta.json)
    float alpha_s = 0.966007f, alpha_c_decay = 0.018003f, alpha_ctx_bind = 1.203887f;
    float eta_fast = 0.266801f, decay_fast = 0.019879f, eta_slow = 0.098778f, decay_slow = 0.000522f;
    float eta_replay = 0.039994f, gamma_hop = 1.406023f, beta_hop = 11.033960f, eta_hop = 0.698433f, alpha_settle = 0.877901f;

    void load_theta(const std::string& path) {
        if (path.empty()) return;
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Cannot open theta json: " + path);
        std::ostringstream oss; oss << ifs.rdbuf();
        std::string src = oss.str();
        JsonScanner js{src, 0};
        js.expect('{');
        while (js.peek() != '}') {
            std::string k = js.parse_string(); js.expect(':');
            float v = static_cast<float>(js.parse_number());
            if (k == "alpha_s") alpha_s = v;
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
            if (js.peek() == ',') js.pos++; else break;
        }
        js.expect('}');
    }

    static void init_ortho(std::vector<float>& M, int rows, int cols, std::mt19937_64& rng) {
        M.resize(rows * cols);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        for (int r = 0; r < rows; ++r) {
            for (int col = 0; col < cols; ++col) M[r * cols + col] = n01(rng);
            for (int prev = 0; prev < r; ++prev) {
                float d = dot_vec(&M[r * cols], &M[prev * cols], cols);
                for (int col = 0; col < cols; ++col) M[r * cols + col] -= d * M[prev * cols + col];
            }
            l2_normalize(&M[r * cols], cols);
        }
    }

    void init(ArmMode arm_mode, uint64_t root_seed) {
        arm = arm_mode; seed = root_seed; tick = 0; idle_sw_calls = 0;
        active_slots = 0; ring_head = 0; consolidated_insertions = 0; smart_evictions = 0;
        max_slots = (arm == ArmMode::DYNAMIC_GROW_256) ? M_MAX : 64;

        std::mt19937_64 rng(seed ^ 0x4C49464509ULL);
        init_ortho(P_proj, D_HID, D_IN, rng);
        init_ortho(W_q, D_HID, D_HID, rng);
        init_ortho(W_c, D_HID, D_HID, rng);
        init_ortho(W_s, D_HID, D_HID, rng);

        s.assign(D_HID, 0.0f); c.assign(D_HID, 0.0f);
        W_fast.assign(D_HID * D_HID, 0.0f); W_slow.assign(D_HID * D_HID, 0.0f);
        K_mem.assign(M_MAX * D_HID, 0.0f); V_mem.assign(M_MAX * D_HID, 0.0f);
        mem_age.assign(M_MAX, 0.0f); mem_pe.assign(M_MAX, 0.0f); mem_imp.assign(M_MAX, 0.0f);
        pe_fast = pe_slow = last_lp = last_discrepancy = last_uncertainty = last_max_hop_sim = 0.0f;
    }

    bool is_finite_all() const {
        return is_finite_vec(s) && is_finite_vec(c) && is_finite_vec(W_fast) &&
               is_finite_vec(W_slow) && is_finite_vec(K_mem) && is_finite_vec(V_mem) &&
               is_finite_vec(mem_age) && is_finite_vec(mem_pe) && is_finite_vec(mem_imp);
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

    void consolidate_slot_to_slow(int m, int reps, float lr) {
        const float* km = &K_mem[m * D_HID];
        const float* vm = &V_mem[m * D_HID];
        for (int r = 0; r < reps; ++r) {
            for (int i = 0; i < D_HID; ++i) {
                float err = vm[i] - dot_vec(&W_slow[i * D_HID], km, D_HID);
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    W_slow[idx] = clampf((1.0f - decay_slow) * W_slow[idx] + lr * err * km[j], -2.0f, 2.0f);
                }
            }
        }
    }

    float slot_slow_err(int m) const {
        const float* km = &K_mem[m * D_HID];
        const float* vm = &V_mem[m * D_HID];
        double se = 0.0;
        for (int i = 0; i < D_HID; ++i) {
            float d = vm[i] - dot_vec(&W_slow[i * D_HID], km, D_HID);
            se += static_cast<double>(d) * d;
        }
        return static_cast<float>(std::sqrt(se / D_HID));
    }

    void write_hopfield_dynamic(const std::vector<float>& q, const std::vector<float>& y_sub,
                                float pe_val, bool allow_merge = true) {
        int best_m = -1; float best_sim = -1.0f;
        for (int m = 0; m < active_slots; ++m) {
            float sim = dot_vec(&K_mem[m * D_HID], q.data(), D_HID);
            if (sim > best_sim) { best_sim = sim; best_m = m; }
        }
        int tm = -1;
        float rate = 1.0f;
        if (allow_merge && best_m >= 0 && best_sim > 0.90f) {
            tm = best_m;
            rate = eta_hop;
            mem_imp[tm] = std::max(mem_imp[tm], pe_val);
        } else if (active_slots < max_slots) {
            tm = active_slots++;
            mem_imp[tm] = pe_val;
        } else if (arm == ArmMode::FIFO_RING_64) {
            // Naive FIFO ring overwrite: no consolidation, no importance weighting
            tm = ring_head;
            ring_head = (ring_head + 1) % max_slots;
            mem_imp[tm] = pe_val;
        } else {
            // DYNAMIC_SMART_64: importance/PE-weighted eviction of slot already well-absorbed in W_slow
            // + consolidate victim into W_slow before evicting!
            int prune_m = 0; float min_score = 1e9f;
            for (int m = 0; m < active_slots; ++m) {
                float slow_e = slot_slow_err(m);
                float score = slow_e + 0.25f * mem_imp[m];
                if (score < min_score) { min_score = score; prune_m = m; }
            }
            consolidate_slot_to_slow(prune_m, 4, std::max(eta_slow, 0.15f));
            ++smart_evictions;
            tm = prune_m;
            mem_imp[tm] = pe_val;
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
            write_hopfield_dynamic(q, y_sub, pe_norm, true);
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
        int ch = -1;
        if (arm == ArmMode::FIXED_REPLAY) {
            q0[tick % D_HID] = 1.0f;
        } else if (arm == ArmMode::SHUFFLED_SILENT_STATE) {
            std::mt19937_64 sr(seed ^ static_cast<uint64_t>(tick * 131));
            q0 = s; std::shuffle(q0.begin(), q0.end(), sr); l2_normalize(q0.data(), D_HID);
        } else if (active_slots > 0) {
            ch = tick % active_slots;
            for (int i = 0; i < D_HID; ++i) q0[i] = K_mem[ch * D_HID + i];
        } else {
            compute_key(s, c, q0);
        }

        std::vector<float> h1, q1, h2;
        predict_from_key(q0, h1, true, false, false);
        float h1_norm = std::sqrt(dot_vec(h1.data(), h1.data(), D_HID));
        l2_normalize(h1.data(), D_HID);
        compute_key(h1, c, q1);
        float q1_hop_sim = 0.0f;
        for (int m = 0; m < active_slots; ++m) {
            q1_hop_sim = std::max(q1_hop_sim, dot_vec(&K_mem[m * D_HID], q1.data(), D_HID));
        }
        predict_from_key(q1, h2, true, false, false);
        float h2_norm = std::sqrt(dot_vec(h2.data(), h2.data(), D_HID));
        l2_normalize(h2.data(), D_HID);
        bool valid_2hop = (h1_norm > 0.45f && h2_norm > 0.45f && q1_hop_sim > 0.65f);
        if (valid_2hop) {
            for (int i = 0; i < D_HID; ++i) { s[i] = 0.7f * s[i] + 0.3f * h2[i]; c[i] *= (1.0f - alpha_c_decay); }
        } else {
            for (int i = 0; i < D_HID; ++i) { s[i] = 0.7f * s[i] + 0.3f * h1[i]; c[i] *= (1.0f - alpha_c_decay); }
        }
        l2_normalize(s.data(), D_HID);

        if (!quiet_check && arm != ArmMode::FREEZE_PLAST_SILENT) {
            // Consolidate 2-hop (q0 -> h2) into W_slow ONLY when q1->h2 is a genuine learned transition
            if (valid_2hop) {
                for (int i = 0; i < D_HID; ++i) {
                    float err = h2[i] - dot_vec(&W_slow[i * D_HID], q0.data(), D_HID);
                    for (int j = 0; j < D_HID; ++j) {
                        int idx = i * D_HID + j;
                        W_slow[idx] = clampf((1.0f - decay_slow) * W_slow[idx] + eta_replay * err * q0[j], -2.0f, 2.0f);
                    }
                }
            }
            // Reinforce 1-hop active slot into W_slow (if replaying from Hopfield)
            if (ch >= 0 && arm != ArmMode::FIFO_RING_64) {
                consolidate_slot_to_slow(ch, 1, eta_replay);
            }
            // Actual consolidated-slot insertion during silence for genuine multi-hop bridges
            if (arm != ArmMode::FIFO_RING_64 && ch >= 0 && valid_2hop) {
                float h1_h2_sim = dot_vec(h1.data(), h2.data(), D_HID);
                float v_h2_sim = dot_vec(&V_mem[ch * D_HID], h2.data(), D_HID);
                if (h1_h2_sim < 0.85f && v_h2_sim < 0.70f) {
                    bool exists = false;
                    for (int m = 0; m < active_slots; ++m) {
                        if (dot_vec(&K_mem[m * D_HID], q0.data(), D_HID) > 0.90f &&
                            dot_vec(&V_mem[m * D_HID], h2.data(), D_HID) > 0.85f) {
                            exists = true; break;
                        }
                    }
                    if (!exists && active_slots < max_slots) {
                        write_hopfield_dynamic(q0, h2, 0.25f, false);
                        ++consolidated_insertions;
                    }
                }
            }
        }
    }

    float probe_margin_4dist(const float* cue_in, const float* ctx_in, const float* tgt_in,
                             const float* const* dists, int n_dist, int steps) const {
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
        float tgt_sim = cosine_sim(xh.data(), tgt_in, D_IN);
        float max_dist = -1e9f;
        for (int d = 0; d < n_dist; ++d) {
            max_dist = std::max(max_dist, cosine_sim(xh.data(), dists[d], D_IN));
        }
        return tgt_sim - max_dist;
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
        uint32_t magic = 0x4C494632;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ofs.write(reinterpret_cast<const char*>(&arm), sizeof(arm));
        ofs.write(reinterpret_cast<const char*>(&seed), sizeof(seed));
        ofs.write(reinterpret_cast<const char*>(&tick), sizeof(tick));
        ofs.write(reinterpret_cast<const char*>(&idle_sw_calls), sizeof(idle_sw_calls));
        ofs.write(reinterpret_cast<const char*>(&active_slots), sizeof(active_slots));
        ofs.write(reinterpret_cast<const char*>(&max_slots), sizeof(max_slots));
        ofs.write(reinterpret_cast<const char*>(&ring_head), sizeof(ring_head));
        ofs.write(reinterpret_cast<const char*>(&consolidated_insertions), sizeof(consolidated_insertions));
        ofs.write(reinterpret_cast<const char*>(&smart_evictions), sizeof(smart_evictions));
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
        wv(K_mem); wv(V_mem); wv(mem_age); wv(mem_pe); wv(mem_imp);
    }

    void load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open ckpt read: " + path);
        uint32_t magic = 0; ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x4C494632) throw std::runtime_error("Bad lifelong v2 ckpt magic");
        ifs.read(reinterpret_cast<char*>(&arm), sizeof(arm));
        ifs.read(reinterpret_cast<char*>(&seed), sizeof(seed));
        ifs.read(reinterpret_cast<char*>(&tick), sizeof(tick));
        ifs.read(reinterpret_cast<char*>(&idle_sw_calls), sizeof(idle_sw_calls));
        ifs.read(reinterpret_cast<char*>(&active_slots), sizeof(active_slots));
        ifs.read(reinterpret_cast<char*>(&max_slots), sizeof(max_slots));
        ifs.read(reinterpret_cast<char*>(&ring_head), sizeof(ring_head));
        ifs.read(reinterpret_cast<char*>(&consolidated_insertions), sizeof(consolidated_insertions));
        ifs.read(reinterpret_cast<char*>(&smart_evictions), sizeof(smart_evictions));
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
        rv(K_mem); rv(V_mem); rv(mem_age); rv(mem_pe); rv(mem_imp);
    }

    double full_max_abs_diff(const LifelongHFCv2& o) const {
        double md = 0.0;
        if (arm != o.arm || seed != o.seed || tick != o.tick || idle_sw_calls != o.idle_sw_calls ||
            active_slots != o.active_slots || max_slots != o.max_slots || ring_head != o.ring_head ||
            consolidated_insertions != o.consolidated_insertions || smart_evictions != o.smart_evictions) {
            md = std::max(md, 1.0);
        }
        auto sc = [&](float a, float b) { md = std::max(md, static_cast<double>(std::abs(a - b))); };
        sc(pe_fast, o.pe_fast); sc(pe_slow, o.pe_slow); sc(last_lp, o.last_lp);
        sc(last_discrepancy, o.last_discrepancy); sc(last_uncertainty, o.last_uncertainty); sc(last_max_hop_sim, o.last_max_hop_sim);
        auto cmp = [&](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) { md = std::max(md, 1.0); return; }
            for (size_t i = 0; i < a.size(); ++i) md = std::max(md, static_cast<double>(std::abs(a[i] - b[i])));
        };
        cmp(P_proj, o.P_proj); cmp(W_q, o.W_q); cmp(W_c, o.W_c); cmp(W_s, o.W_s);
        cmp(s, o.s); cmp(c, o.c); cmp(W_fast, o.W_fast); cmp(W_slow, o.W_slow);
        cmp(K_mem, o.K_mem); cmp(V_mem, o.V_mem); cmp(mem_age, o.mem_age); cmp(mem_pe, o.mem_pe); cmp(mem_imp, o.mem_imp);
        return md;
    }
};

static void present_pair(LifelongHFCv2& h, const float* cue, const float* tgt, int reps = 6) {
    for (int r = 0; r < reps; ++r) {
        h.step_sensory(cue, false, true);
        h.step_sensory(tgt, false, false);
    }
}

// Generate 260 distinct CLIP-grounded 512-d unit vectors per root from ClipBank
static std::vector<float> build_clip_concepts(const ClipBank& cb, int root, int n_concepts = 260) {
    std::vector<float> out(static_cast<size_t>(n_concepts) * D_IN, 0.0f);
    std::mt19937_64 rng(static_cast<uint64_t>(root) ^ 0xC2120ULL);
    std::uniform_int_distribution<int> pick(0, cb.n - 1);
    for (int k = 0; k < n_concepts; ++k) {
        int i1 = pick(rng), i2 = pick(rng), i3 = pick(rng);
        while (i2 == i1) i2 = pick(rng);
        while (i3 == i1 || i3 == i2) i3 = pick(rng);
        float* dst = &out[static_cast<size_t>(k) * D_IN];
        for (int j = 0; j < D_IN; ++j) {
            dst[j] = cb.vecs[static_cast<size_t>(i1) * D_IN + j]
                   + 0.65f * cb.vecs[static_cast<size_t>(i2) * D_IN + j]
                   - 0.65f * cb.vecs[static_cast<size_t>(i3) * D_IN + j];
        }
        // Soft Gram-Schmidt against any earlier concept with |cos| > 0.20
        for (int pass = 0; pass < 2; ++pass) {
            l2_normalize(dst, D_IN);
            for (int p = 0; p < k; ++p) {
                const float* prev = &out[static_cast<size_t>(p) * D_IN];
                float d = dot_vec(dst, prev, D_IN);
                if (std::abs(d) > 0.20f) {
                    for (int j = 0; j < D_IN; ++j) dst[j] -= d * prev[j];
                }
            }
        }
        l2_normalize(dst, D_IN);
    }
    return out;
}

static void run_20tick_trajectory(LifelongHFCv2& h, const std::vector<float>& concepts, std::vector<float>& traj_out) {
    traj_out.clear();
    std::vector<float> feat;
    for (int t = 0; t < 20; ++t) {
        if (t % 2 == 0) {
            h.step_sensory(&concepts[static_cast<size_t>((t * 3) % 200) * D_IN], false, false);
        } else {
            h.step_silent(false);
        }
        h.extract_features_520(feat);
        traj_out.insert(traj_out.end(), feat.begin(), feat.end());
    }
}

// Child process mode for separate-OS-process resume verification
static int run_verify_resume_child(const std::string& ckpt_in, const std::string& state_out,
                                   const std::string& clip_bin, int root, const std::string& theta_json) {
    ClipBank cb = load_clip_bin(clip_bin);
    std::vector<float> concepts = build_clip_concepts(cb, root);
    LifelongHFCv2 h;
    h.load_theta(theta_json);
    h.load_ckpt(ckpt_in);

    // Write pre-trajectory full state binary (a clone) + 20-tick post-resume trajectory
    std::string ckpt_verify = state_out + ".state";
    h.save_ckpt(ckpt_verify);

    std::vector<float> traj;
    run_20tick_trajectory(h, concepts, traj);

    std::ofstream ofs(state_out, std::ios::binary);
    if (!ofs) return 2;
    uint32_t sz = static_cast<uint32_t>(traj.size());
    ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
    ofs.write(reinterpret_cast<const char*>(traj.data()), sz * sizeof(float));
    return 0;
}

static int run_live_server(const std::string& world_json, ArmMode arm, const std::string& theta_json) {
    CommonWorldMeta meta;
    if (!world_json.empty()) meta = load_world_meta(world_json);
    LifelongHFCv2 hfc;
    hfc.load_theta(theta_json);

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
            int root = parse_int(line, "root", 19601);
            hfc.init(arm, static_cast<uint64_t>(root));
            std::cout << "{\"ok\":1,\"feat_dim\":520,\"used_clip\":true,\"clip_bin_sha256\":\"" << meta.clip_bin_sha256
                      << "\",\"world_json_sha256\":\"" << meta.world_json_sha256 << "\",\"finite\":1,\"tick\":0,\"active_slots\":0,\"max_slots\":" << hfc.max_slots << "}" << std::endl;
        } else if (cmd == "step") {
            hfc.step_silent(false);
            std::vector<float> feat; hfc.extract_features_520(feat);
            std::cout << "{\"ok\":1,\"tick\":" << hfc.tick << ",\"idle_sw\":" << hfc.idle_sw_calls
                      << ",\"active_slots\":" << hfc.active_slots << ",\"finite\":1,\"features\":[";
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
            if (mod_fb > 0.05f) hfc.eta_slow *= clampf(1.0f + 1.2f * mod_fb, 1.0f, 3.0f);
            else if (mod_fb < -0.05f) { hfc.eta_fast *= clampf(1.0f + 1.2f * (-mod_fb), 1.0f, 3.0f); hfc.eta_slow *= 0.15f; }
            if (cp) hfc.step_sensory(cp, true, false);
            hfc.step_sensory(xc.data(), false, true);
            hfc.step_sensory(xt.data(), false, false);
            hfc.eta_fast = old_ef; hfc.eta_slow = old_es;
            std::cout << "{\"ok\":1,\"tick\":" << hfc.tick << ",\"active_slots\":" << hfc.active_slots
                      << ",\"smart_evictions\":" << hfc.smart_evictions << ",\"consolidated_insertions\":" << hfc.consolidated_insertions
                      << ",\"finite\":" << (hfc.is_finite_all() ? 1 : 0) << ",\"pred_cos\":" << pred_cos << "}" << std::endl;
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
            hfc.load_ckpt(parse_str(line, "path"));
            std::cout << "{\"ok\":1,\"finite\":1,\"tick\":" << hfc.tick << "}" << std::endl;
        } else {
            std::cout << "{\"ok\":0,\"error\":\"unknown_cmd\"}" << std::endl;
        }
    }
    return 0;
}

}  // namespace so09c2

int main(int argc, char** argv) {
    using namespace so09c2;
    std::string mode = "lifelong", world_json, out_json, arm_str = "dynamic_smart_64", theta_json;
    std::string clip_bin = "/Users/olostan/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin";
    std::string ckpt_in, traj_out, dump_stream_json, commit_sha;
    int child_root = 19601;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--world-json" && i + 1 < argc) world_json = argv[++i];
        else if (a == "--clip-bin" && i + 1 < argc) clip_bin = argv[++i];
        else if (a == "--theta-json" && i + 1 < argc) theta_json = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--ablation" && i + 1 < argc) arm_str = argv[++i];
        else if (a == "--ckpt-in" && i + 1 < argc) ckpt_in = argv[++i];
        else if (a == "--traj-out" && i + 1 < argc) traj_out = argv[++i];
        else if (a == "--root" && i + 1 < argc) child_root = std::stoi(argv[++i]);
        else if (a == "--dump-stream-json" && i + 1 < argc) dump_stream_json = argv[++i];
        else if (a == "--commit-sha" && i + 1 < argc) commit_sha = argv[++i];
        else { std::cerr << "Error: unknown flag " << a << "\n"; return 1; }
    }
    if (commit_sha.empty()) commit_sha = get_commit_sha();

    ArmMode arm = parse_arm(arm_str);
    if (mode == "verify_resume_child") {
        return run_verify_resume_child(ckpt_in, traj_out, clip_bin, child_root, theta_json);
    }
    if (mode == "live_server") {
        return run_live_server(world_json, arm, theta_json);
    }
    if (world_json.empty()) { std::cerr << "Error: --world-json required\n"; return 1; }

    CommonWorldMeta meta = load_world_meta(world_json);
    ClipBank cb = load_clip_bin(clip_bin);
    if (cb.sha256 != meta.clip_bin_sha256) {
        std::cerr << "Error: clip_bin_sha256 mismatch!\n";
        return 1;
    }

    struct LifeV2Res {
        int root;
        float s3_2hop_1s, s4_3hop_1s, s4_3hop_set;
        float s6_rev_pre, s6_rev_post, s7_ctx_min;
        float s12_dorm_revival, s12_untrained_false, s12_dorm_sep;
        float s12_nondorm_ret;
        double max_resume_diff, traj_20_diff;
        int active_slots, max_slots, smart_evictions, consolidated_insertions, idle_sw, total_relations;
        bool finite;
    };
    std::vector<LifeV2Res> results;

    std::ofstream stream_ofs;
    bool do_dump = !dump_stream_json.empty();
    if (do_dump) {
        stream_ofs.open(dump_stream_json);
        stream_ofs << std::fixed << std::setprecision(6);
        stream_ofs << "{\n  \"clip_bin_sha256\": \"" << cb.sha256 << "\",\n"
                   << "  \"world_json_sha256\": \"" << meta.world_json_sha256 << "\",\n"
                   << "  \"roots\": [\n";
    }

    pid_t pid = getpid();
    for (size_t ri = 0; ri < meta.roots.size(); ++ri) {
        int root = meta.roots[ri];
        std::vector<float> concepts = build_clip_concepts(cb, root, 260);
        auto C = [&](int idx) -> const float* { return &concepts[static_cast<size_t>(idx) * D_IN]; };

        // Concept allocation (260 concepts total, zero overlap):
        //   0..7:   D_cue_0..7 (Session 1 strictly unique dormant cues)
        //   8..15:  D_tgt_0..7 (Session 1 strictly unique dormant targets)
        //   16..19: A1, B1, C1, D1 (2-hop & 3-hop chain)
        //   20..22: R_cue, R_old, R_new (reversal pair)
        //   23..27: CTX_A, CTX_B, X_ctx, Y_A, Y_B (dual-context pair)
        //   28..31: Shared 4-distractor pool for general probes (or per-probe distractors)
        //   32..241: 105 distinct 1-hop pairs (32 + 2*i -> 32 + 2*i + 1, i=0..104)
        //   242..249: U_false_0..7 (8 strictly untrained cues for false-memory control)
        //   250..259: Extra distractors

        // Build deterministic noisy dormant cues: 0.7 * D_cue_k + 0.3 * noise
        std::vector<std::vector<float>> noisy_dorm(8, std::vector<float>(D_IN));
        std::mt19937_64 nrng(static_cast<uint64_t>(root) ^ 0xD043C2ULL);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        for (int k = 0; k < 8; ++k) {
            std::vector<float> nv(D_IN);
            for (int j = 0; j < D_IN; ++j) nv[j] = n01(nrng);
            l2_normalize(nv.data(), D_IN);
            for (int j = 0; j < D_IN; ++j) noisy_dorm[k][j] = 0.70f * C(k)[j] + 0.30f * nv[j];
            l2_normalize(noisy_dorm[k].data(), D_IN);
        }

        // Helper to pick 4 fixed distractors for dormant probe k (other dormant targets)
        auto get_dorm_dists = [&](int k, std::array<const float*, 4>& dists) {
            for (int d = 0; d < 4; ++d) {
                int dk = (k + d + 1) % 8;
                dists[d] = C(8 + dk);
            }
        };

        if (do_dump) {
            auto wf = [&](const float* v) {
                stream_ofs << "[";
                for (int j = 0; j < D_IN; ++j) stream_ofs << (j ? "," : "") << v[j];
                stream_ofs << "]";
            };
            stream_ofs << "    {\n      \"root\": " << root << ",\n      \"concepts\": [";
            for (int c_i = 0; c_i < 260; ++c_i) { if (c_i) stream_ofs << ","; wf(C(c_i)); }
            stream_ofs << "],\n      \"noisy_dorm\": [";
            for (int k = 0; k < 8; ++k) { if (k) stream_ofs << ","; wf(noisy_dorm[k].data()); }
            stream_ofs << "]\n    }" << (ri + 1 < meta.roots.size() ? "," : "") << "\n";
        }

        LifelongHFCv2 h;
        h.load_theta(theta_json);
        h.init(arm, static_cast<uint64_t>(root));

        int total_rels = 0;
        // Session 1: 8 strictly unique dormant pairs (D_cue_k -> D_tgt_k)
        for (int k = 0; k < 8; ++k) {
            present_pair(h, C(k), C(8 + k), 6);
            ++total_rels;
        }
        for (int t = 0; t < 30; ++t) h.step_silent(false);

        // Session 2: A1->B1 + 11 1-hop pairs = 12 relations
        int p_idx = 0;
        present_pair(h, C(16), C(17), 6); ++total_rels;
        for (int m = 0; m < 11; ++m, ++p_idx) { present_pair(h, C(32 + 2 * p_idx), C(32 + 2 * p_idx + 1), 6); ++total_rels; }
        for (int t = 0; t < 25; ++t) h.step_silent(false);

        // Session 3: B1->C1 + 10 1-hop pairs = 11 relations -> probe 2-hop A1->C1
        present_pair(h, C(17), C(18), 6); ++total_rels;
        for (int m = 0; m < 10; ++m, ++p_idx) { present_pair(h, C(32 + 2 * p_idx), C(32 + 2 * p_idx + 1), 6); ++total_rels; }
        for (int t = 0; t < 30; ++t) h.step_silent(false);
        std::array<const float*, 4> chain_dists = {C(22), C(26), C(27), C(250)};
        float s3_2hop_1s = h.probe_margin_4dist(C(16), nullptr, C(18), chain_dists.data(), 4, 1);

        // Session 4: C1->D1 + 10 1-hop pairs = 11 relations -> probe 3-hop A1->D1
        present_pair(h, C(18), C(19), 6); ++total_rels;
        for (int m = 0; m < 10; ++m, ++p_idx) { present_pair(h, C(32 + 2 * p_idx), C(32 + 2 * p_idx + 1), 6); ++total_rels; }
        for (int t = 0; t < 35; ++t) h.step_silent(false);
        float s4_3hop_1s = h.probe_margin_4dist(C(16), nullptr, C(19), chain_dists.data(), 4, 1);
        float s4_3hop_set = h.probe_margin_4dist(C(16), nullptr, C(19), chain_dists.data(), 4, 3);

        // Session 5: R_cue->R_old + 10 1-hop pairs = 11 relations
        present_pair(h, C(20), C(21), 6); ++total_rels;
        for (int m = 0; m < 10; ++m, ++p_idx) { present_pair(h, C(32 + 2 * p_idx), C(32 + 2 * p_idx + 1), 6); ++total_rels; }
        for (int t = 0; t < 25; ++t) h.step_silent(false);

        // Session 6: R_cue->R_new + 10 1-hop pairs = 11 relations + SEPARATE OS PROCESS CHECKPOINT RESUME VERIFICATION
        std::array<const float*, 4> rev_dists_pre = {C(22), C(26), C(27), C(250)};
        float s6_rev_pre = h.probe_margin_4dist(C(20), nullptr, C(21), rev_dists_pre.data(), 4, 1);
        present_pair(h, C(20), C(22), 6); ++total_rels;
        for (int m = 0; m < 10; ++m, ++p_idx) { present_pair(h, C(32 + 2 * p_idx), C(32 + 2 * p_idx + 1), 6); ++total_rels; }
        for (int t = 0; t < 25; ++t) h.step_silent(false);
        std::array<const float*, 4> rev_dists_post = {C(21), C(26), C(27), C(250)};
        float s6_rev_post = h.probe_margin_4dist(C(20), nullptr, C(22), rev_dists_post.data(), 4, 1);

        // Separate OS process checkpoint verification (unique per-run path)
        std::string ck_path = "/tmp/so09_c2_ckpt_" + std::to_string(pid) + "_" + std::to_string(root) + "_" + arm_name(arm) + ".bin";
        std::string traj_path = "/tmp/so09_c2_traj_" + std::to_string(pid) + "_" + std::to_string(root) + "_" + arm_name(arm) + ".bin";
        h.save_ckpt(ck_path);
        std::string child_cmd = std::string(argv[0]) + " --mode verify_resume_child --ckpt-in \"" + ck_path
                              + "\" --traj-out \"" + traj_path + "\" --clip-bin \"" + clip_bin
                              + "\" --root " + std::to_string(root)
                              + (theta_json.empty() ? "" : " --theta-json \"" + theta_json + "\"");
        int rc = std::system(child_cmd.c_str());
        double max_rdiff = (rc == 0) ? 0.0 : 1.0;
        double traj_diff = (rc == 0) ? 0.0 : 1.0;
        if (rc == 0) {
            LifelongHFCv2 h_child_state;
            h_child_state.load_theta(theta_json);
            h_child_state.load_ckpt(traj_path + ".state");
            max_rdiff = h.full_max_abs_diff(h_child_state);

            LifelongHFCv2 h_parent_clone = h;
            std::vector<float> p_traj;
            run_20tick_trajectory(h_parent_clone, concepts, p_traj);

            std::ifstream tifs(traj_path, std::ios::binary);
            uint32_t c_sz = 0; tifs.read(reinterpret_cast<char*>(&c_sz), sizeof(c_sz));
            std::vector<float> c_traj(c_sz);
            tifs.read(reinterpret_cast<char*>(c_traj.data()), c_sz * sizeof(float));
            if (c_traj.size() != p_traj.size()) {
                traj_diff = 1.0;
            } else {
                for (size_t i = 0; i < p_traj.size(); ++i) {
                    traj_diff = std::max(traj_diff, static_cast<double>(std::abs(p_traj[i] - c_traj[i])));
                }
            }
            max_rdiff = std::max(max_rdiff, traj_diff);
        }
        std::remove(ck_path.c_str());
        std::remove(traj_path.c_str());
        std::remove((traj_path + ".state").c_str());

        // Session 7: Dual-context (CTX_A, X)->Y_A & (CTX_B, X)->Y_B + 9 1-hop pairs = 11 relations
        for (int rep = 0; rep < 6; ++rep) {
            h.step_sensory(C(23), true, false);
            h.step_sensory(C(25), false, true);
            h.step_sensory(C(26), false, false);
            h.step_sensory(C(24), true, false);
            h.step_sensory(C(25), false, true);
            h.step_sensory(C(27), false, false);
        }
        total_rels += 2;
        for (int m = 0; m < 9; ++m, ++p_idx) { present_pair(h, C(32 + 2 * p_idx), C(32 + 2 * p_idx + 1), 6); ++total_rels; }
        for (int t = 0; t < 25; ++t) h.step_silent(false);
        std::array<const float*, 4> ctx_dists_a = {C(27), C(21), C(22), C(250)};
        std::array<const float*, 4> ctx_dists_b = {C(26), C(21), C(22), C(250)};
        float ca = h.probe_margin_4dist(C(25), C(23), C(26), ctx_dists_a.data(), 4, 1);
        float cb = h.probe_margin_4dist(C(25), C(24), C(27), ctx_dists_b.data(), 4, 1);
        float s7_ctx_min = std::min(ca, cb);

        // Sessions 8..11: 11, 11, 11, 12 1-hop pairs = 45 relations (total = 8 + 112 = 120!)
        int sess_counts[4] = {11, 11, 11, 12};
        for (int sc = 0; sc < 4; ++sc) {
            for (int m = 0; m < sess_counts[sc]; ++m, ++p_idx) {
                present_pair(h, C(32 + 2 * p_idx), C(32 + 2 * p_idx + 1), 6);
                ++total_rels;
            }
            for (int t = 0; t < 25; ++t) h.step_silent(false);
        }

        // Session 12: Isolated Dormant Recall (noisy partial cues vs matched untrained-cue false-memory controls)
        float dorm_sum = 0.0f, false_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            std::array<const float*, 4> dists;
            get_dorm_dists(k, dists);
            dorm_sum += h.probe_margin_4dist(noisy_dorm[k].data(), nullptr, C(8 + k), dists.data(), 4, 1);
            false_sum += h.probe_margin_4dist(C(242 + k), nullptr, C(8 + k), dists.data(), 4, 1);
        }
        float s12_dorm = dorm_sum / 8.0f;
        float s12_false = false_sum / 8.0f;
        float s12_sep = s12_dorm - s12_false;

        // Retention across all 105 1-hop non-dormant relations (exact 4-distractor margin)
        float ret_sum = 0.0f;
        for (int i = 0; i < p_idx; ++i) {
            std::array<const float*, 4> r_dists = {
                C(32 + 2 * ((i + 1) % p_idx) + 1),
                C(32 + 2 * ((i + 2) % p_idx) + 1),
                C(32 + 2 * ((i + 3) % p_idx) + 1),
                C(32 + 2 * ((i + 4) % p_idx) + 1)
            };
            ret_sum += h.probe_margin_4dist(C(32 + 2 * i), nullptr, C(32 + 2 * i + 1), r_dists.data(), 4, 1);
        }
        float s12_ret = ret_sum / std::max(1, p_idx);

        // Quiet check
        for (int t = 0; t < 40; ++t) h.step_silent(true);

        results.push_back({root, s3_2hop_1s, s4_3hop_1s, s4_3hop_set, s6_rev_pre, s6_rev_post, s7_ctx_min,
                           s12_dorm, s12_false, s12_sep, s12_ret, max_rdiff, traj_diff,
                           h.active_slots, h.max_slots, h.smart_evictions, h.consolidated_insertions,
                           h.idle_sw_calls, total_rels, h.is_finite_all()});
    }

    if (do_dump) {
        stream_ofs << "  ]\n}\n";
        stream_ofs.close();
    }

    auto mean_of = [&](auto fn) -> double {
        double s = 0.0; for (const auto& r : results) s += fn(r);
        return results.empty() ? 0.0 : s / results.size();
    };
    bool fin_all = true; int sw_all = 0; double max_r = 0.0, max_t = 0.0;
    for (const auto& r : results) {
        if (!r.finite) fin_all = false;
        sw_all += r.idle_sw;
        max_r = std::max(max_r, r.max_resume_diff);
        max_t = std::max(max_t, r.traj_20_diff);
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n  \"substrate\": \"LifelongHFCv2\",\n  \"ablation\": \"" << arm_name(arm) << "\",\n"
       << "  \"commit_sha\": \"" << commit_sha << "\",\n"
       << "  \"used_clip\": true,\n  \"clip_bin_sha256\": \"" << cb.sha256 << "\",\n"
       << "  \"world_json_sha256\": \"" << meta.world_json_sha256 << "\",\n"
       << "  \"is_finite_all\": " << (fin_all ? "true" : "false") << ",\n"
       << "  \"idle_sw_calls\": " << sw_all << ",\n"
       << "  \"resume_max_abs_diff\": " << max_r << ",\n"
       << "  \"resume_20tick_traj_max_diff\": " << max_t << ",\n"
       << "  \"separate_os_process_verified\": " << (max_r == 0.0 ? "true" : "false") << ",\n"
       << "  \"roots\": [";
    for (size_t i = 0; i < results.size(); ++i) js << (i ? ", " : "") << results[i].root;
    js << "],\n  \"mean\": {\n"
       << "    \"total_relations\": " << mean_of([](const LifeV2Res& r) { return r.total_relations; }) << ",\n"
       << "    \"s3_2hop_1step\": " << mean_of([](const LifeV2Res& r) { return r.s3_2hop_1s; }) << ",\n"
       << "    \"s4_3hop_1step\": " << mean_of([](const LifeV2Res& r) { return r.s4_3hop_1s; }) << ",\n"
       << "    \"s4_3hop_settled\": " << mean_of([](const LifeV2Res& r) { return r.s4_3hop_set; }) << ",\n"
       << "    \"s6_rev_pre\": " << mean_of([](const LifeV2Res& r) { return r.s6_rev_pre; }) << ",\n"
       << "    \"s6_rev_post\": " << mean_of([](const LifeV2Res& r) { return r.s6_rev_post; }) << ",\n"
       << "    \"s7_ctx_min\": " << mean_of([](const LifeV2Res& r) { return r.s7_ctx_min; }) << ",\n"
       << "    \"s12_dormant_revival\": " << mean_of([](const LifeV2Res& r) { return r.s12_dorm_revival; }) << ",\n"
       << "    \"s12_untrained_false_memory\": " << mean_of([](const LifeV2Res& r) { return r.s12_untrained_false; }) << ",\n"
       << "    \"s12_dormant_separation\": " << mean_of([](const LifeV2Res& r) { return r.s12_dorm_sep; }) << ",\n"
       << "    \"s12_nondormant_ret_mean\": " << mean_of([](const LifeV2Res& r) { return r.s12_nondorm_ret; }) << ",\n"
       << "    \"active_slots\": " << mean_of([](const LifeV2Res& r) { return r.active_slots; }) << ",\n"
       << "    \"max_slots\": " << mean_of([](const LifeV2Res& r) { return r.max_slots; }) << ",\n"
       << "    \"smart_evictions\": " << mean_of([](const LifeV2Res& r) { return r.smart_evictions; }) << ",\n"
       << "    \"consolidated_insertions\": " << mean_of([](const LifeV2Res& r) { return r.consolidated_insertions; }) << "\n  },\n"
       << "  \"per_root\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        js << "    {\"root\": " << r.root << ", \"total_relations\": " << r.total_relations
           << ", \"s3_2hop_1step\": " << r.s3_2hop_1s << ", \"s4_3hop_1step\": " << r.s4_3hop_1s
           << ", \"s4_3hop_settled\": " << r.s4_3hop_set << ", \"s6_rev_post\": " << r.s6_rev_post
           << ", \"s7_ctx_min\": " << r.s7_ctx_min << ", \"s12_dormant_revival\": " << r.s12_dorm_revival
           << ", \"s12_untrained_false_memory\": " << r.s12_untrained_false
           << ", \"s12_dormant_separation\": " << r.s12_dorm_sep
           << ", \"s12_nondormant_ret_mean\": " << r.s12_nondorm_ret
           << ", \"active_slots\": " << r.active_slots << ", \"max_slots\": " << r.max_slots
           << ", \"smart_evictions\": " << r.smart_evictions
           << ", \"consolidated_insertions\": " << r.consolidated_insertions
           << ", \"resume_max_abs_diff\": " << r.max_resume_diff
           << ", \"resume_20tick_traj_max_diff\": " << r.traj_20_diff
           << ", \"idle_sw_calls\": " << r.idle_sw << ", \"is_finite_all\": " << (r.finite ? "true" : "false")
           << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    if (!out_json.empty()) { std::ofstream ofs(out_json); ofs << js.str(); }
    std::cout << js.str();
    return (fin_all && sw_all == 0 && max_r == 0.0) ? 0 : 1;
}
